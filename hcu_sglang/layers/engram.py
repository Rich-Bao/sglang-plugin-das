import ctypes
import inspect
from functools import cache

from sglang.srt.distributed.device_communicators.cuda_wrapper import find_loaded_library

from hcu_sglang.utils.detection import is_hcu


@cache
def _load_hcu_engram_hash_op():
    try:
        from lightop.engram import engram_hash_ids_hcu
    except (ImportError, AttributeError, OSError):
        return None, False
    try:
        block = inspect.signature(engram_hash_ids_hcu).parameters.get("block")
    except (TypeError, ValueError):
        block = None
    return engram_hash_ids_hcu, block is not None and block.kind in (
        inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY
    )


def _fused_hash(input_ids, positions, *, mode, history, token_map, multipliers,
                primes, offsets, pad_id, num_real, block=1, row=None, starts=None,
                image_token_id=None, mm_pad_shift=None):
    from sglang.srt.environ import envs
    from sglang.kernels.ops.embeddings.engram_hash import MODE_EXTEND, MODE_VERIFY

    if not (is_hcu() and envs.SGLANG_HCU_OPT_ENGRAM_HASH_IDS.get()
            and input_ids.is_cuda and mode in (MODE_EXTEND, MODE_VERIFY)
            and multipliers.shape == (2, 4) and primes.shape == (2, 3, 8)):
        return None
    op, supports_block = _load_hcu_engram_hash_op()
    if op is None or (mode == MODE_VERIFY and not supports_block):
        return None
    tensors = (input_ids, positions, history)
    if mode == MODE_EXTEND:
        if row is None or starts is None:
            return None
        tensors += (row, starts)
    if not all(t.is_contiguous() for t in tensors):
        return None
    kwargs = {"block": block} if mode == MODE_VERIFY else {}
    return op(input_ids, positions, history, row, starts, token_map, multipliers,
              primes, offsets, num_real, pad_id, image_token_id, mm_pad_shift, **kwargs)


def around_hash_ids(original, input_ids, positions, *, mode, history, token_map,
                    multipliers, primes, offsets, pad_id, num_real, req_slots=None,
                    block=1, row=None, starts=None, image_token_id=None,
                    mm_pad_shift=None):
    from sglang.srt.environ import envs
    from sglang.kernels.ops.embeddings.engram_hash import MODE_EXTEND, MODE_VERIFY

    result = None
    if is_hcu() and envs.SGLANG_HCU_OPT_ENGRAM_HASH_IDS.get() and mode in (MODE_EXTEND, MODE_VERIFY):
        result = _fused_hash(
            input_ids, positions, mode=mode,
            history=history[req_slots] if req_slots is not None else history,
            token_map=token_map, multipliers=multipliers, primes=primes,
            offsets=offsets, pad_id=pad_id, num_real=num_real, block=block,
            row=row, starts=starts, image_token_id=image_token_id,
            mm_pad_shift=mm_pad_shift,
        )
    if result is not None:
        return result
    return original(input_ids, positions, mode=mode, history=history,
                    token_map=token_map, multipliers=multipliers, primes=primes,
                    offsets=offsets, pad_id=pad_id, num_real=num_real,
                    req_slots=req_slots, block=block, row=row, starts=starts,
                    image_token_id=image_token_id, mm_pad_shift=mm_pad_shift)


def around_torch_hash_ids(original, hasher, input_ids, positions, kmode, history,
                          num_real, block, row, starts):
    from sglang.srt.managers.schedule_batch import MM_PAD_SHIFT_VALUE

    result = _fused_hash(
        input_ids, positions, mode=kmode, history=history,
        token_map=hasher.token_map, multipliers=hasher.multipliers,
        primes=hasher.primes, offsets=hasher.offsets, pad_id=hasher.pad_id,
        num_real=num_real, block=block, row=row, starts=starts,
        image_token_id=hasher.image_token_id, mm_pad_shift=MM_PAD_SHIFT_VALUE,
    ) if hasher.max_ngram_size == 4 else None
    if result is not None:
        return result
    return original(hasher, input_ids, positions, kmode, history, num_real,
                    block, row, starts)


@cache
def _host_pointer_runtime():
    path = find_loaded_library("libgalaxyhip") or find_loaded_library("libamdhip64")
    if path is None:
        raise RuntimeError("HIP runtime is not loaded in the current process")
    lib = ctypes.CDLL(path)
    lib.hipHostGetDevicePointer.restype = ctypes.c_int
    lib.hipHostGetDevicePointer.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_void_p,
        ctypes.c_uint,
    ]
    return lib


def around_registered_device_ptr(original_fn, host_ptr):
    if not is_hcu():
        return original_fn(host_ptr)
    device_ptr = ctypes.c_void_p()
    err = _host_pointer_runtime().hipHostGetDevicePointer(
        ctypes.byref(device_ptr), ctypes.c_void_p(host_ptr), 0
    )
    if err != 0 or not device_ptr.value:
        raise RuntimeError(f"hipHostGetDevicePointer failed: {err}")
    return device_ptr.value


def around_engram_gate(original_fn, x, kv, q_weight, k_weight, eps, clamp_value):
    import torch
    from sglang.srt.environ import envs

    if (
        is_hcu() and envs.SGLANG_HCU_OPT_ENGRAM_GATE.get() and x.is_cuda
        and x.ndim == 3 and kv.shape == (x.shape[0], (x.shape[1] + 1) * x.shape[2])
        and x.dtype == kv.dtype and x.dtype in (torch.bfloat16, torch.float32)
        and q_weight.shape == k_weight.shape == x.shape[1:]
        and q_weight.dtype in (torch.bfloat16, torch.float32)
        and k_weight.dtype in (torch.bfloat16, torch.float32)
        and all(t.device == x.device and t.is_contiguous() for t in (kv, q_weight, k_weight))
        and x.is_contiguous()
    ):
        from sglang.kernels.ops.embeddings.engram_gate import fused_engram_gate

        return fused_engram_gate(x, kv, q_weight, k_weight, eps, clamp_value)
    return original_fn(x, kv, q_weight, k_weight, eps, clamp_value)


def register_hooks():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register("sglang.srt.layers.engram.engram_hash_ids",
                          around_hash_ids, HookType.AROUND)
    HookRegistry.register("sglang.srt.layers.engram.EngramHasher._torch_hash_ids",
                          around_torch_hash_ids, HookType.AROUND)

    HookRegistry.register(
        "sglang.srt.layers.engram._registered_device_ptr",
        around_registered_device_ptr,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.layers.engram.engram_gate", around_engram_gate, HookType.AROUND
    )
