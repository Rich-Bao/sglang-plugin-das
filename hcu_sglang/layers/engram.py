import ctypes
from functools import cache

from sglang.srt.distributed.device_communicators.cuda_wrapper import find_loaded_library

from hcu_sglang.utils.detection import is_hcu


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

    HookRegistry.register(
        "sglang.srt.layers.engram._registered_device_ptr",
        around_registered_device_ptr,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.layers.engram.engram_gate", around_engram_gate, HookType.AROUND
    )
