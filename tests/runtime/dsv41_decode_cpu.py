from __future__ import annotations

import ast
from collections import namedtuple
from contextlib import contextmanager
from functools import lru_cache
import importlib.util
import inspect
import math
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace as S
from unittest.mock import Mock, patch
import unittest

import msgspec
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def selected(path, names, **namespace):
    tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
    nodes = [n for n in tree.body if getattr(n, "name", None) in names]
    if len(nodes) != len(names):
        raise AssertionError((path, names))
    ns = dict(torch=torch, msgspec=msgspec, **namespace)
    module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), *nodes], type_ignores=[])
    ast.fix_missing_locations(module)
    exec(compile(module, path, "exec"), ns)
    return S(**ns)


def methods(path, owner, names, **namespace):
    tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
    cls = next(n for n in tree.body if getattr(n, "name", None) == owner)
    selected_nodes = [n for n in cls.body if getattr(n, "name", None) in names]
    if len(selected_nodes) != len(names):
        raise AssertionError((owner, names))
    cls.body = selected_nodes
    cls.bases = []
    ns = dict(torch=torch, **namespace)
    module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), cls], type_ignores=[])
    ast.fix_missing_locations(module)
    exec(compile(module, str(path), "exec"), ns)
    return ns[owner]


@contextmanager
def modules(**items):
    with patch.dict(sys.modules, items):
        yield


F = selected("hcu_sglang/layers/fused_rms_quant.py", ["Int8PerTokenInput", "Int8QuantizedInput"])


def flashmla_module(fnuz=False):
    fp8 = ModuleType("sglang.kernels.ops.quantization.fp8_kernel")
    fp8.is_fp8_fnuz = lambda: fnuz
    path = ROOT / "hcu_sglang/layers/attention/debug_flash_mla_adapter.py"
    spec = importlib.util.spec_from_file_location("flashmla_decode_under_test", path)
    module = importlib.util.module_from_spec(spec)
    with modules(**{fp8.__name__: fp8}):
        spec.loader.exec_module(module)
    return module


def flashmla_reference(q, caches, sink=None, value_dim=512):
    if q.ndim == 3:
        q = q.unsqueeze(1)
    keys, masks = [], []
    for cache, indices, lengths in caches:
        indices = indices.reshape(*q.shape[:2], -1).long()
        keys.append(cache.reshape(-1, 512)[indices.clamp_min(0)].double())
        masks.append((indices >= 0) & (
            torch.arange(indices.shape[-1]) < lengths.reshape(*q.shape[:2], 1)
        ))
    keys = torch.cat(keys, dim=-2)
    valid = torch.cat(masks, dim=-1)
    keys = keys.masked_fill(~valid.unsqueeze(-1), 0)
    scores = torch.matmul(q.double(), keys.transpose(-1, -2)) / math.sqrt(512)
    scores = scores.masked_fill(~valid.unsqueeze(-2), -torch.inf)
    if sink is not None:
        scores = torch.cat((scores, sink.double().reshape(1, 1, -1, 1).expand(*scores.shape[:-1], 1)), dim=-1)
    probs = scores.softmax(-1)[..., :keys.shape[-2]]
    probs = probs.masked_fill(~valid.unsqueeze(-2), 0)
    return torch.matmul(probs, keys[..., :value_dim]).to(q.dtype)


def flashmla_pack(module, values):
    pages, width = values.shape[:2]
    values = values.reshape(pages, width, 512)
    nope = values[..., :448].to(module._FP8_DTYPE)
    rope = values[..., 448:].bfloat16()
    scale = torch.full((pages, width, 8), 127, dtype=torch.uint8)
    data = torch.cat((nope.view(torch.uint8), rope.view(torch.uint8)), dim=-1)
    packed = torch.cat((data.reshape(pages, -1), scale.reshape(pages, -1)), dim=-1)
    decoded = torch.cat((nope.bfloat16(), rope), dim=-1)
    return packed.reshape(pages, width, 1, 584), decoded


class DecodeContracts(unittest.TestCase):
    def test_flashmla_bf16_gather_to_real_torch_consumer(self):
        module = flashmla_module()
        selection = S(SGLANG_HACK_FLASHMLA_BACKEND=S(get=lambda: "torch"))
        cls = methods("hcu_sglang/models/deepseek/current_v4/hcu_backend/backend.py", "DeepseekV4AttnBackend",
                      ["_forward_flash_mla_decode", "_build_flash_mla_input_dict", "_call_flash_mla_with_kvcache"],
                      _get_logical_forward_mode=lambda b: b, _is_hcu=True, envs=selection,
                      flash_mla_with_kvcache_entrypoint=lambda **kwargs: module.around_flash_mla_with_kvcache_entrypoint(
                          Mock(side_effect=AssertionError("original must not run on HCU")), **kwargs))
        obj = cls()
        obj.head_dim_v = 512
        obj.softmax_scale = 512 ** -.5
        obj._dsv4_bf16_flashmla_decode = True
        obj._use_dsv4_bf16_gather_dedup = Mock(return_value=False)
        obj._try_prepare_dsv4_w4a8_bf16_inputs = Mock(return_value=None)
        generator = torch.Generator().manual_seed(64)
        gathered = (torch.randn(96, 128, 1, 512, generator=generator) * .125).bfloat16()
        gathered[0, 0] = torch.nan
        indices = torch.tensor([[[-1, 129, 1]], [[257, 0, 0]]], dtype=torch.int32)
        lengths = torch.tensor([3, 1], dtype=torch.int32)
        obj._prepare_dsv4_bf16_flashmla_inputs = Mock(return_value=(gathered, indices, lengths, None, None, None))
        q = (torch.randn(2, 4, 512, generator=generator) * .125).bfloat16()
        sink = torch.randn(4, generator=generator)
        detection = ModuleType("hcu_sglang.utils.detection")
        detection.is_hcu = lambda: True
        environ = ModuleType("sglang.srt.environ")
        environ.envs = selection
        for name in ("decode", "target_verify", "draft_extend_v2"):
            with self.subTest(mode=name), modules(**{detection.__name__: detection, environ.__name__: environ}):
                mode = S(**{f"is_{kind}": lambda kind=kind: kind == name for kind in ("decode", "target_verify", "draft_extend_v2")})
                actual = obj._forward_flash_mla_decode(q=q, swa_k_cache=torch.zeros(1, 256, 584, dtype=torch.uint8),
                    swa_page_indices=indices[:, 0], swa_topk_lengths=lengths, flashmla_metadata=None,
                    attn_sink=sink, extra_k_cache=None, extra_indices=None, extra_topk_lengths=None,
                    compress_ratio=0, layer_id=0, forward_batch=mode)
                expected = flashmla_reference(q, [(gathered, indices, lengths)], sink).squeeze(1)
                torch.testing.assert_close(actual, expected, rtol=.008, atol=.001)
                self.assertTrue(torch.isfinite(actual).all())

    def test_flashmla_bf16_packed_and_mixed_caches(self):
        generator = torch.Generator().manual_seed(155)
        values = (torch.randn(2, 4, 512, generator=generator) * .25).bfloat16()
        q = (torch.randn(2, 2, 3, 512, generator=generator) * .25).bfloat16()
        ids = torch.tensor([[[1, -1, 5], [7, 1, 0]], [[2, 5, 0], [1, 2, 0]]], dtype=torch.int32)
        lengths = torch.tensor([[3, 2], [0, 1]], dtype=torch.int32)
        extra_ids = torch.tensor([[[2, 7], [3, -1]], [[1, 5], [6, 2]]], dtype=torch.int32)
        extra_lengths = torch.tensor([[1, 2], [0, 2]], dtype=torch.int32)
        for fnuz in (False, True):
            module = flashmla_module(fnuz)
            packed, decoded = flashmla_pack(module, values)
            decoded[0, 0] = torch.nan
            packed_bytes = packed.reshape(2, -1)
            packed_bytes[0, :576] = 255
            for main_packed, extra_packed in ((False, False), (True, True), (False, True), (True, False)):
                for sink in (None, torch.tensor([-.2, .1, 1.])):
                    for value_dim in (448, 512):
                        with self.subTest(fnuz=fnuz, main=main_packed, extra=extra_packed, sink=sink is not None, value_dim=value_dim):
                            main = packed if main_packed else decoded
                            extra = packed if extra_packed else decoded.unsqueeze(2)
                            actual, aux = module.flash_mla_with_kvcache_entrypoint(backend="torch", q=q, k_cache=main,
                                indices=ids, topk_length=lengths, extra_k_cache=extra,
                                extra_indices_in_kvcache=extra_ids, extra_topk_length=extra_lengths,
                                attn_sink=sink, head_dim_v=value_dim, softmax_scale=512 ** -.5)
                            expected = flashmla_reference(q, [(decoded, ids, lengths), (decoded, extra_ids, extra_lengths)], sink, value_dim)
                            torch.testing.assert_close(actual, expected, rtol=.008, atol=.001)
                            self.assertIsNone(aux)

    def test_flashmla_bf16_multiple_tiles_masked_and_live_nan(self):
        module = flashmla_module()
        values = torch.full((2, 64, 1, 512), .25, dtype=torch.bfloat16)
        values[0, 0] = torch.nan
        q = torch.full((1, 4, 512), .125, dtype=torch.bfloat16)
        ids = torch.full((1, 130), -1, dtype=torch.int32)
        ids[0, 65] = 65
        lengths = torch.tensor([66], dtype=torch.int32)
        for sink in (None, torch.zeros(4)):
            actual = module.flash_mla_with_kvcache_entrypoint(backend="torch", q=q, k_cache=values,
                indices=ids, topk_length=lengths, attn_sink=sink, head_dim_v=512, softmax_scale=512 ** -.5)[0]
            expected = flashmla_reference(q, [(values, ids, lengths)], sink)
            torch.testing.assert_close(actual, expected, rtol=.008, atol=.001)
        ids.fill_(0)
        actual = module.flash_mla_with_kvcache_entrypoint(backend="torch", q=q, k_cache=values,
            indices=ids, topk_length=torch.ones_like(lengths), head_dim_v=512, softmax_scale=512 ** -.5)[0]
        self.assertTrue(torch.isnan(actual).all())

    def test_flashmla_rejects_invalid_bf16_layout(self):
        module = flashmla_module()
        for shape in ((2, 4, 511), (2, 4, 2, 512), (8, 512)):
            with self.subTest(shape=shape), self.assertRaisesRegex(ValueError, "BF16.*KV"):
                module.flash_mla_with_kvcache_entrypoint(backend="torch", q=torch.zeros(1, 2, 512, dtype=torch.bfloat16),
                    k_cache=torch.zeros(shape, dtype=torch.bfloat16), indices=torch.ones(1, 2, dtype=torch.int32),
                    topk_length=torch.ones(1, dtype=torch.int32), head_dim_v=512, softmax_scale=512 ** -.5)

    def test_masked_moe_uses_ll_weights_and_pads_second_operand(self):
        combine = namedtuple("Combine", "hidden_states topk_ids topk_weights")
        n = selected("hcu_sglang/layers/moe/deepep_w4a8.py", ["run_masked_moe_core", "_pad_intermediate"], DeepEPLLCombineInput=combine)
        x = torch.ones(2, 4, 8, dtype=torch.int8)
        scales = torch.ones(2, 4, 1)
        counts = torch.tensor([2, 0], dtype=torch.int32)
        packet = (x, scales, torch.tensor([[0, -1]]), torch.tensor([[1., 0.]]), counts, 12)
        layer = S(moe_runner_config=S(activation="silu", swiglu_limit=None),
                  w13_weight=object(), w2_weight=object(), w13_weight_low_latency=object(),
                  w2_weight_low_latency=object(), w13_weight_scale=torch.ones(2, 8, 1),
                  w2_weight_scale=torch.ones(2, 8, 1), w4a8_ll_padded_intermediate_size=8)
        calls = []

        def gemm(a, b, out, mask, expected):
            calls.append((a, b))
            self.assertIs(mask, counts)
            self.assertEqual(expected, 4)
            out.fill_(3)

        q = torch.full((2, 4, 4), 2, dtype=torch.int8)
        qs = torch.ones(2, 4, 1)
        act = Mock(return_value=(q, qs))
        deep = ModuleType("deepgemm")
        deep.m_grouped_w4a8_gemm_nt_masked_hipc = gemm
        light = ModuleType("lightop")
        light.fuse_silu_mul_clamp_quant_ep = Mock(return_value=(q, qs))
        activation = ModuleType("lightop.activation")
        activation.fuse_silu_mul_quant_ep = act
        with modules(deepgemm=deep, lightop=light, **{"lightop.activation": activation}):
            out = n.run_masked_moe_core(layer, packet)
            self.assertEqual(len(calls), 2)
            self.assertIs(calls[0][1][0], layer.w13_weight_low_latency)
            self.assertIs(calls[1][1][0], layer.w2_weight_low_latency)
            self.assertIs(calls[1][0][1], qs)
            torch.testing.assert_close(calls[1][0][0][..., :4], q)
            self.assertEqual(calls[1][0][0][..., 4:].count_nonzero(), 0)
            self.assertEqual(out.hidden_states.dtype, torch.bfloat16)
            self.assertIs(act.call_args.kwargs["tokens_per_expert"], counts)
            self.assertEqual(act.call_args.kwargs["expect_m"], 4)
            layer.moe_runner_config.swiglu_limit = 7.
            n.run_masked_moe_core(layer, packet)
            self.assertEqual(light.fuse_silu_mul_clamp_quant_ep.call_args.kwargs["limit"], 7.)
            for bad in (scales.double(), torch.ones(2, 4, 2)):
                with self.assertRaises((ValueError, RuntimeError)):
                    n.run_masked_moe_core(layer, (x, bad, *packet[2:]))
            with self.assertRaises(ValueError):
                n.run_masked_moe_core(layer, (*packet[:4], counts.long(), 4))
            with self.assertRaisesRegex(ValueError, "exceeds"):
                n._pad_intermediate((q, qs), 3)

    def test_grouped_cpu_matches_independent_integer_reference(self):
        q = selected("hcu_sglang/layers/quantization/channelwise_int8.py", ["_grouped"])
        torch.manual_seed(52)
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            x = torch.randn(5, 2, 32).to(dtype)
            w = torch.randint(-127, 128, (16, 32), dtype=torch.int8)
            s = torch.rand(16, 1) * .01
            absmax = x.float().abs().amax(-1, keepdim=True).clamp_min(1e-10)
            v = x.float() * (127 / absmax)
            integers = torch.where(v < 0, -(v.abs() + .5).floor(), (v + .5).floor()).int()
            ref = torch.stack([((integers[:, g] @ w[g * 8:(g + 1) * 8].int().t()).float()
                               * (absmax[:, g] / 127) * s[g * 8:(g + 1) * 8].t()).to(dtype)
                              for g in range(2)], 1)
            torch.testing.assert_close(q._grouped(x, w, s, 2, 8), ref, rtol=0, atol=0)
            self.assertEqual(q._grouped(x[:0], w, s, 2, 8).shape, (0, 2, 8))
            with self.assertRaises(ValueError):
                q._grouped(x, w.float(), s, 2, 8)

    def test_prequantized_wo_b_does_not_quantize_again(self):
        calls = []

        def mm(x, w, scale_a, scale_b, out_dtype, bias=None):
            calls.append(x)
            y = (x.int() @ w.int()).float() * scale_a * scale_b.t()
            return y.to(out_dtype) if bias is None else (y + bias).to(out_dtype)

        n = selected("hcu_sglang/layers/quantization/compressed_int8.py", ["apply_weights"],
                     Int8QuantizedInput=F.Int8QuantizedInput, _use_fused_rms_quant=False,
                     _use_fused_silu_mul_quant=False, per_token_quant_int8=Mock(side_effect=AssertionError("double quantization")),
                     ops=S(blaslt_scaled_mm=mm))
        q = torch.tensor([[2, -3, 4, 0]], dtype=torch.int8)
        scale = torch.tensor([[.1]])
        layer = S(weight=torch.tensor([[1, 2], [3, 4], [-1, 0], [2, -2]], dtype=torch.int8), weight_scale=torch.tensor([[.2], [.3]]))
        scheme = S(w8a8_strategy=3, supports_int8_quantized_input=True, supports_prequantized_input=True)
        out = n.apply_weights(scheme, layer, F.Int8QuantizedInput(q, scale, torch.bfloat16), None)
        torch.testing.assert_close(out, torch.tensor([[-.22, -.24]], dtype=torch.bfloat16))
        self.assertIs(calls[0], q)
        scheme.supports_int8_quantized_input = False
        with self.assertRaises(TypeError):
            n.apply_weights(scheme, layer, F.Int8QuantizedInput(q, scale, torch.bfloat16), None)

    def test_packed_projection_reuses_rope_quant_and_fuses_output(self):
        q = torch.ones(2, 8, 32, dtype=torch.int8)
        xs = torch.ones(2, 8, 1)
        w = torch.ones(64, 32, dtype=torch.int8)
        ws = torch.ones(64, 1)
        backend = S(gemm=Mock(side_effect=lambda q, w, raw, plan: raw.fill_(4)))
        n = selected("hcu_sglang/layers/quantization/dsv41_int8_service.py", ["_project_packed"],
                     _role=lambda *a: "wo_a", _packed_projection_plan=lambda *a: (w, 17, 32, 8, False),
                     _load=lambda: backend, _quantize_pitched=Mock(side_effect=AssertionError("double quantization")))
        quant = ModuleType("lightop.quant")
        quant.scale_per_token_quant_int8 = Mock(return_value=(None, q, xs))
        with modules(**{"lightop.quant": quant}):
            out = n._project_packed(torch.zeros(2, 8, 32, dtype=torch.bfloat16), w, ws, 8, 8,
                                    input_quant_args=(q, xs), quantize_output=True)
        self.assertIs(out[1], q)
        self.assertIs(backend.gemm.call_args.args[0], q)
        self.assertFalse(quant.scale_per_token_quant_int8.call_args.kwargs["materialize_output"])

    def test_compressed_method_bridge_reaches_real_scheme(self):
        quant_calls = []
        scheme_impl = selected("hcu_sglang/layers/quantization/compressed_int8.py", ["apply_weights"],
                               Int8QuantizedInput=F.Int8QuantizedInput, _use_fused_rms_quant=False,
                               _use_fused_silu_mul_quant=False,
                               per_token_quant_int8=Mock(side_effect=AssertionError("double quantization")),
                               ops=S(blaslt_scaled_mm=lambda q, w, **kw: quant_calls.append((q, kw)) or q.float()))
        bridge = selected("hcu_sglang/layers/quantization/compressed_int8.py", ["around_linear_apply"],
                          is_hcu=lambda: True, inspect=inspect)
        q = torch.ones(2, 4, dtype=torch.int8)
        scale = torch.full((2, 1), .2)
        scheme = S(w8a8_strategy=3, supports_prequantized_input=True, supports_int8_quantized_input=True)
        scheme.apply_weights = lambda **kw: scheme_impl.apply_weights(scheme, **kw)
        scheme._apply_weights_supported_kwargs = {"layer", "x", "bias", "input_quant_args"}
        layer = S(scheme=scheme, weight=torch.ones(4, 4, dtype=torch.int8), weight_scale=torch.ones(4, 1))
        original = Mock(return_value="baseline")
        bridge.around_linear_apply(original, S(), layer, F.Int8QuantizedInput(q, scale, torch.bfloat16), input_quant_args=(q, scale))
        self.assertIs(quant_calls[0][0], q)
        original.assert_not_called()
        self.assertEqual(bridge.around_linear_apply(original, S(), layer, q.float()), "baseline")
        scheme._apply_weights_supported_kwargs = {"layer", "x", "bias"}
        with self.assertRaisesRegex(TypeError, "input_quant_args"):
            bridge.around_linear_apply(original, S(), layer, q.float(), input_quant_args=(q, scale))

    def test_cold_capture_probe_does_not_cache_missing_indexer(self):
        n = selected("hcu_sglang/models/deepseek/current_v4/hcu_backend/dsv41_sparse.py",
                     ["_indexer_prep_op", "_load_indexer_prep_op"], lru_cache=lru_cache)
        module = ModuleType("lightop.attention")
        module.dsv41_indexer_rope_fake_quant = object()
        with patch.object(torch.cuda, "is_current_stream_capturing", return_value=True):
            self.assertIsNone(n._indexer_prep_op())
        self.assertEqual(n._load_indexer_prep_op.cache_info().currsize, 0)
        with modules(**{"lightop.attention": module}), patch.object(torch.cuda, "is_current_stream_capturing", return_value=False):
            self.assertIs(n._indexer_prep_op(), module.dsv41_indexer_rope_fake_quant)
        with patch.object(torch.cuda, "is_current_stream_capturing", return_value=True):
            self.assertIs(n._indexer_prep_op(), module.dsv41_indexer_rope_fake_quant)

    def test_gather_model_family_and_decode_modes(self):
        path = "hcu_sglang/models/deepseek/current_v4/hcu_backend/backend.py"
        n = selected(path, ["_dsv4_bf16_gather_model_family"])
        w = dict(type="int", num_bits=4, strategy="channel", symmetric=True, dynamic=False)
        a = dict(type="int", num_bits=8, strategy="token", symmetric=True, dynamic=True)
        config = dict(quant_method="compressed-tensors", config_groups={"moe": dict(targets=["Linear:.*experts.*"], weights=w, input_activations=a)})
        self.assertEqual(n._dsv4_bf16_gather_model_family(config), "w4a8")
        self.assertEqual(n._dsv4_bf16_gather_model_family(None), "original")
        cls = methods(path, "DeepseekV4AttnBackend", ["_get_dsv4_bf16_flashmla_workspace", "_use_dsv4_bf16_gather_dedup"],
                      _get_logical_forward_mode=lambda b: b)
        obj = cls()
        obj.device = "cpu"
        obj._dsv4_compact_gather_enabled = False
        first = obj._get_dsv4_bf16_flashmla_workspace("swa", 3, 8)
        second = obj._get_dsv4_bf16_flashmla_workspace("swa", 3, 8)
        self.assertNotEqual(first[0].data_ptr(), second[0].data_ptr())
        obj._dsv4_bf16_gather_dedup = True
        obj._dsv4_bf16_gather_dedup_max_queries = 8
        for verify, draft, expected in ((False, False, False), (True, False, True), (False, True, True)):
            mode = S(is_target_verify=lambda: verify, is_draft_extend_v2=lambda: draft)
            self.assertEqual(obj._use_dsv4_bf16_gather_dedup(mode, 5), expected)
            self.assertFalse(obj._use_dsv4_bf16_gather_dedup(mode, 9))

    def test_mega_gate_mapping_keeps_padding_sentinel(self):
        remap = lambda ids, info: info.mapping[ids]
        n = selected("hcu_sglang/layers/moe/topk_source.py", ["_hcu_mega_gate_remap_ids"], topk_ids_logical_to_physical=remap)
        ids = torch.tensor([[0, 2], [-1, -1], [1, 0]])
        valid = torch.tensor([True, False, True])
        info = S(ep_dispatch_algorithm="static", mapping=torch.tensor([2, 0, 1]))
        actual = n._hcu_mega_gate_remap_ids(ids, info, valid)
        torch.testing.assert_close(actual, torch.tensor([[2, 1], [-1, -1], [0, 2]]))

    def test_column_and_row_callers_consume_the_operands(self):
        column = selected("hcu_sglang/layers/current_linear.py", ["column_forward"],
                          Int8PerTokenInput=F.Int8PerTokenInput, _is_hcu=True, _use_fused_rms_quant=False)
        x = torch.randn(2, 8)
        q = torch.ones(2, 8, dtype=torch.int8)
        scale = torch.ones(2, 1)
        method = S(supports_prequantized_input=True, apply=Mock(return_value=x))
        layer = S(bias=None, skip_bias_add=False, quant_method=method, gather_output=False)
        out, _ = column.column_forward(layer, F.Int8PerTokenInput(x, q, scale))
        self.assertIs(out, x)
        self.assertIs(method.apply.call_args.args[1], x)
        self.assertIs(method.apply.call_args.kwargs["input_quant_args"][0], q)
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            column.column_forward(layer, F.Int8PerTokenInput(x, q, scale), input_quant_args=(q, scale))

        @contextmanager
        def symmetric(*args, **kwargs):
            yield None

        group = S(all_reduce=Mock(side_effect=lambda t: t * 2))
        forward = S(sp_active=False)
        N = S(get_group_rank_size=lambda g: (0, 2), get_forward=lambda: forward,
              use_symmetric_memory=symmetric, get_parallel=lambda: S(tp_group=group),
              is_allocation_symmetric=lambda: False, should_skip_mlp_all_reduce=lambda: False)
        row = selected("hcu_sglang/layers/row_fusion.py", ["forward"], N=N, Int8QuantizedInput=F.Int8QuantizedInput)
        method.apply.reset_mock()
        row_layer = S(tp_group=group, input_is_parallel=True, bias=None, skip_bias_add=False,
                      quant_method=method, use_dp_attention_reduce=False, reduce_results=True,
                      use_decode_attn_tp=False, parallel_group="tp")
        operand = F.Int8QuantizedInput(q, scale, torch.float32)
        out, _ = row.forward(row_layer, operand)
        self.assertIs(method.apply.call_args.args[1], operand)
        torch.testing.assert_close(out, x * 2)
        group.all_reduce.assert_called_once()
        forward.sp_active = True
        with self.assertRaisesRegex(ValueError, "without SP"):
            row.forward(row_layer, operand)

    def test_bf16_gather_only_runs_on_decode_family(self):
        cls = methods("hcu_sglang/models/deepseek/current_v4/hcu_backend/backend.py", "DeepseekV4AttnBackend",
                      ["_forward_flash_mla_decode"], _get_logical_forward_mode=lambda b: b)
        obj = cls()
        obj._dsv4_bf16_flashmla_decode = True
        obj._try_prepare_dsv4_w4a8_bf16_inputs = Mock(return_value=None)
        obj._prepare_dsv4_bf16_flashmla_inputs = Mock(return_value=(None,) * 6)
        obj._use_dsv4_bf16_gather_dedup = Mock(return_value=True)
        obj._build_flash_mla_input_dict = Mock(return_value={})
        obj._call_flash_mla_with_kvcache = Mock(return_value=torch.zeros(2, 1, 4, 8))
        for mode in ("prefill", "idle", "decode", "verify", "draft"):
            obj._prepare_dsv4_bf16_flashmla_inputs.reset_mock()
            batch = S(is_decode=lambda: mode == "decode", is_target_verify=lambda: mode == "verify",
                      is_draft_extend_v2=lambda: mode == "draft")
            out = obj._forward_flash_mla_decode(q=torch.zeros(2, 4, 8), swa_k_cache=torch.zeros(2, 256, 584, dtype=torch.uint8),
                  swa_page_indices=torch.zeros(2, 128, dtype=torch.int32), swa_topk_lengths=torch.ones(2, dtype=torch.int32),
                  flashmla_metadata=None, attn_sink=None, extra_k_cache=None, extra_indices=None, extra_topk_lengths=None,
                  compress_ratio=0, layer_id=0, forward_batch=batch)
            self.assertEqual(obj._prepare_dsv4_bf16_flashmla_inputs.call_count, int(mode in ("decode", "verify", "draft")))
            self.assertEqual(out.shape, (2, 4, 8))

    def test_mhc_norm_handoff_and_fallback_materialize_once(self):
        path = "hcu_sglang/models/deepseek/current_v4/execution/fused_mhc.py"
        fused = Mock(return_value=((torch.ones(2, 8, dtype=torch.int8), torch.ones(2, 1)), torch.ones(2, 8)))
        n = selected(path, ["norm_can_host_sinkhorn", "norm_hosting_sinkhorn", "norm_hosting_sinkhorn_operand"],
                     _is_hip=False, _is_hcu=True, Int8PerTokenInput=F.Int8PerTokenInput, rmsnorm_per_token_int8_with_sinkhorn=fused)
        norm = Mock(return_value=torch.zeros(2, 8))
        norm.weight = torch.ones(32)
        norm.variance_size_override = None
        norm.cast_x_before_out_mul = False
        norm.variance_epsilon = 1e-6
        coefficients = S(materialized=False, materialize=Mock())
        x = torch.ones(2, 32)
        out, operand = n.norm_hosting_sinkhorn_operand(norm, x, coefficients, int8=True)
        self.assertIs(operand.x, out)
        coefficients.materialize.assert_not_called()
        coefficients.materialized = True
        n.norm_hosting_sinkhorn_operand(norm, x, coefficients, int8=True)
        coefficients.materialize.assert_called_once()
        norm.assert_called_once_with(x)

    def test_hcu_norm_callers_ignore_framework_hip_facade(self):
        call = Mock(return_value=("normalized", "quantized"))
        cls = methods("hcu_sglang/models/deepseek/current_v4/execution/core.py", "DeepseekV4DecoderLayerBase", ["_input_norm"],
                      _is_hip=False, _is_hcu=True, _hip=S(input_norm=call), _fused_rmsnorm_fp8_quant=None)
        x = torch.zeros(1, 32)
        self.assertEqual(cls()._input_norm(x), ("normalized", "quantized"))
        call.assert_called_once()
        qcall = Mock(return_value=(x, "operand"))
        attn = methods("hcu_sglang/models/deepseek/current_v4/attention.py", "MQALayer", ["_normalize_q_lora"],
                       _is_hip=False, _is_hcu=True, _hip=S(q_norm_for_wq_b=qcall))
        self.assertEqual(attn()._normalize_q_lora(x)[1], "operand")
        qcall.assert_called_once()

    def test_pitched_quant_uses_physical_hip_compiler(self):
        launch = Mock()
        class Kernel:
            def __getitem__(self, grid):
                return launch
        quant = S(_per_token_quant_int8=Kernel(), _is_hip=False)
        package = ModuleType("sglang.kernels.ops.quantization")
        package.int8_kernel = quant
        impl = selected("hcu_sglang/layers/quantization/dsv41_int8_service.py", ["_quantize_pitched"],
                        triton=S(next_power_of_2=lambda n: 1 << (n - 1).bit_length()))
        with modules(**{"sglang.kernels.ops.quantization": package}), patch.object(torch.version, "hip", "test"):
            q, scale = impl._quantize_pitched(torch.ones(2, 8, 32), 64)
        self.assertTrue(launch.call_args.kwargs["IS_HIP"])
        self.assertEqual(q.stride(), (512, 64, 1))
        self.assertEqual(scale.shape, (2, 8, 1))

    def test_wo_fusion_skips_separate_inverse_rope_in_main_and_draft(self):
        for path, cls, method in (
            ("hcu_sglang/models/deepseek/current_v4/attention.py", "MQALayer", "forward"),
            ("hcu_sglang/models/deepseek/current_v4/dspark.py", "DSparkAttention", "forward"),
        ):
            tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
            owner = next(n for n in tree.body if getattr(n, "name", None) == cls)
            fn = next(n for n in owner.body if getattr(n, "name", None) == method)
            calls = [n for n in ast.walk(fn) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                     and n.func.attr == "grouped" and getattr(n.func.value, "id", None) == "channelwise_int8"]
            self.assertEqual(len(calls), 1)
            self.assertEqual({k.arg for k in calls[0].keywords}, {"input_quant_args", "quantize_output"})


if __name__ == "__main__":
    unittest.main()
