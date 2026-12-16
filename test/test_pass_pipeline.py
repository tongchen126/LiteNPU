#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Phase 4 WP2 tests: explicit lowering pass pipeline, context/diagnostics, metadata, MF-02/07/11."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError
import json
import unittest

import numpy as np

from litenpu.common import (
    DType,
    HWFeature,
    HardwareConfig,
    IO_PREPACK_CH_PAD_NHWC,
    LayerFlags,
    OpType,
    QuantScheme,
)
from litenpu.compiler import GoldenTileEmulator
from litenpu.compiler import lowering_passes as lp
from litenpu.compiler.frontend_onnx import evaluate_graph_ir
from litenpu.compiler.ir import (
    GraphIR,
    LayerIR,
    SOURCE_OP_INDEX_NONE,
    TensorIR,
)
from litenpu.compiler.lowering import (
    LoweredProgram,
    lower_graph_ir,
    lower_graph_ir_with_diagnostics,
)
from litenpu.compiler.lowering_context import (
    LoweringContext,
    LoweringIR,
    PassDiagnosticRecord,
    PassDiagnostics,
    make_lowering_ir,
)
from litenpu.compiler.plan_builder import (
    build_v6_plan_from_graph_ir,
    serialize_v6_plan,
)
from litenpu.compiler.passes import (
    arena_plan,
    concat_slice,
    entry_binding,
    fallback_diagnostics,
    layout_normalize,
    pad_elimination,
    pipeline,
    program_emit,
    transpose,
    weight_plan,
)
from litenpu.compiler.passes.arena_plan import (
    plan_static_arena,
    span_bytes,
    tile_blocked_span_bytes,
)


# Manual Synthetic GraphIR Builders ----------------------------------------------------------------

def _cfg(features=HWFeature.CORE_BASE, **kwargs) -> HardwareConfig:
    base = dict(
        features                 = features,
        tile_m                   = 16,
        tile_n                   = 16,
        tile_k                   = 16,
        simd_k                   = 8,
        lanes_n                  = 8,
        dma_bus_width            = 128,
    )
    base.update(kwargs)
    return HardwareConfig(**base)


def _serialize_v6_graph(graph: GraphIR, lowered: LoweredProgram):
    result = serialize_v6_plan(build_v6_plan_from_graph_ir(graph, lowered))
    return result.parsed, result.pkg_bytes


def _linear_arrays(out_c: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    n = out_c
    return rng, dict(
        w_zp_s8            = np.zeros((n,), dtype=np.int8),
        w_zp_raw           = np.zeros((n,), dtype=np.uint8),
        raw_bias_i32       = np.zeros((n,), dtype=np.int32),
        effective_bias_i32 = np.zeros((n,), dtype=np.int32),
        mult_i32           = np.full((n,), 1 << 30, dtype=np.int32),
        rshift_u8          = np.full((n,), 30, dtype=np.uint8),
    )


def _gemm_graph(
    *,
    k: int = 24,
    n: int = 12,
    hidden: int = 24,
    in_zp: int = -4,
    features=HWFeature.CORE_BASE,
    name: str = "gemm_graph",
) -> GraphIR:
    rng = np.random.default_rng(k * 100 + n)
    in_t = TensorIR(
        name="X", shape_nhwc=(1, 1, k), dtype=DType.INT8,
        scale=np.array(0.1, dtype=np.float32), zero_point=in_zp,
        logical_shape=(1, k),
    )
    tensors = {"X": in_t}
    layers = []
    prev_name = "X"
    prev_c = k
    prev_zp = in_zp
    dims = [hidden, n] if hidden > 0 else [n]
    for idx, out_c in enumerate(dims):
        out_name = "Y" if idx == len(dims) - 1 else f"H{idx}"
        out_zp = 0
        tensors[out_name] = TensorIR(
            name=out_name, shape_nhwc=(1, 1, out_c), dtype=DType.INT8,
            scale=np.array(0.1, dtype=np.float32), zero_point=out_zp,
            logical_shape=(1, out_c),
        )
        _, arrs = _linear_arrays(out_c, seed=idx + 1)
        w = rng.integers(-6, 6, size=(out_c, prev_c), dtype=np.int8)
        layers.append(LayerIR(
            name=f"gemm_{idx}",
            op_type=OpType.GEMM,
            inputs=[prev_name],
            output=out_name,
            in_dtype=DType.INT8,
            w_dtype=DType.INT8,
            out_dtype=DType.INT8,
            quant_scheme=QuantScheme.PER_CHANNEL_SYM,
            in_h=1, in_w=1, in_c=prev_c,
            out_h=1, out_w=1, out_c=out_c,
            in_zp=prev_zp, out_zp=out_zp,
            in1_scale=0.1, out_scale=0.1,
            weights_nhwc_i8=w,
            **arrs,
        ))
        prev_name = out_name
        prev_c = out_c
        prev_zp = out_zp
    out_name = prev_name
    return GraphIR(
        name=name,
        tensors=tensors,
        layers=layers,
        input_name="X",
        output_name=out_name,
        input_nchw_shape=(1, k),
        output_onnx_shape=(1, n),
        input_scale=0.1, input_zp=in_zp,
        output_scale=0.1, output_zp=0,
        input_dtype=DType.INT8, output_dtype=DType.INT8,
        input_names=["X"], output_names=[out_name],
        onnx_input_names=["X"], onnx_output_names=[out_name],
        input_onnx_shapes=[(1, k)], output_onnx_shapes=[(1, n)],
        input_is_float=True, output_is_float=True,
    )


def _conv_layer(
    name: str,
    in_name: str,
    out_name: str,
    *,
    in_h: int = 4, in_w: int = 4, in_c: int = 3,
    out_h: int = 4, out_w: int = 4, out_c: int = 16,
    in_zp: int = -4,
    seed: int = 1,
) -> LayerIR:
    rng = np.random.default_rng(seed)
    _, arrs = _linear_arrays(out_c, seed=seed)
    w = rng.integers(-5, 5, size=(out_c, 9 * in_c), dtype=np.int8)
    return LayerIR(
        name=name,
        op_type=OpType.CONV2D,
        inputs=[in_name],
        output=out_name,
        in_dtype=DType.INT8,
        w_dtype=DType.INT8,
        out_dtype=DType.INT8,
        quant_scheme=QuantScheme.PER_CHANNEL_SYM,
        in_h=in_h, in_w=in_w, in_c=in_c,
        out_h=out_h, out_w=out_w, out_c=out_c,
        kernel_shape=(3, 3),
        strides=(1, 1),
        dilations=(1, 1),
        pads=(1, 1, 1, 1),
        group=1,
        in_zp=in_zp, out_zp=0,
        in1_scale=0.03, out_scale=0.03,
        weights_nhwc_i8=w,
        **arrs,
    )


def _mf02_graph() -> GraphIR:
    in_t = TensorIR(
        name="X", shape_nhwc=(4, 4, 3), dtype=DType.INT8,
        scale=np.array(0.03, dtype=np.float32), zero_point=-4,
        orig_nchw_shape=(1, 3, 4, 4), logical_shape=(1, 3, 4, 4),
    )
    conv = _conv_layer("c0", "X", "conv_o", seed=3)
    lut = LayerIR(
        name="lut0",
        op_type=OpType.LUT_ACT,
        inputs=["X"],
        output="Z",
        in_dtype=DType.INT8,
        out_dtype=DType.INT8,
        quant_scheme=QuantScheme.PER_TENSOR_AFFINE,
        in_h=4, in_w=4, in_c=3,
        out_h=4, out_w=4, out_c=3,
        in_zp=-4, out_zp=-4,
        in1_scale=0.03, out_scale=0.03,
        lut_bytes=bytes(range(256)),
    )
    tensors = {
        "X": in_t,
        "conv_o": TensorIR(
            name="conv_o", shape_nhwc=(4, 4, 16), dtype=DType.INT8,
            scale=np.array(0.03, dtype=np.float32), zero_point=0,
            orig_nchw_shape=(1, 16, 4, 4), logical_shape=(1, 16, 4, 4),
        ),
        "Z": TensorIR(
            name="Z", shape_nhwc=(4, 4, 3), dtype=DType.INT8,
            scale=np.array(0.03, dtype=np.float32), zero_point=-4,
            orig_nchw_shape=(1, 3, 4, 4), logical_shape=(1, 3, 4, 4),
        ),
    }
    return GraphIR(
        name="mf02_graph",
        tensors=tensors,
        layers=[conv, lut],
        input_name="X",
        output_name="conv_o",
        input_nchw_shape=(1, 3, 4, 4),
        output_onnx_shape=(1, 16, 4, 4),
        input_scale=0.03, input_zp=-4,
        output_scale=0.03, output_zp=0,
        input_dtype=DType.INT8, output_dtype=DType.INT8,
        input_names=["X"], output_names=["conv_o", "Z"],
        onnx_input_names=["X"], onnx_output_names=["conv_o", "Z"],
        input_onnx_shapes=[(1, 3, 4, 4)],
        output_onnx_shapes=[(1, 16, 4, 4), (1, 3, 4, 4)],
        input_is_float=True, output_is_float=True,
    )


def _gap_gemm_graph() -> GraphIR:
    """M=1 GLOBAL_AVGPOOL2D (C=12 unaligned) -> direct GEMM (K=12) graph."""
    in_t = TensorIR(
        name="X", shape_nhwc=(4, 4, 12), dtype=DType.INT8,
        scale=np.array(0.03, dtype=np.float32), zero_point=-2,
        orig_nchw_shape=(1, 12, 4, 4), logical_shape=(1, 12, 4, 4),
    )
    gap_t = TensorIR(
        name="gap_o", shape_nhwc=(1, 1, 12), dtype=DType.INT8,
        scale=np.array(0.035, dtype=np.float32), zero_point=0,
        logical_shape=(1, 1, 12),
    )
    out_t = TensorIR(
        name="Y", shape_nhwc=(1, 1, 8), dtype=DType.INT8,
        scale=np.array(0.04, dtype=np.float32), zero_point=0,
        logical_shape=(1, 8),
    )
    gap = LayerIR(
        name="gap",
        op_type=OpType.GLOBAL_AVGPOOL2D,
        inputs=["X"],
        output="gap_o",
        in_dtype=DType.INT8,
        w_dtype=DType.INT8,
        out_dtype=DType.INT8,
        quant_scheme=QuantScheme.PER_TENSOR_AFFINE,
        in_h=4, in_w=4, in_c=12,
        out_h=1, out_w=1, out_c=12,
        kernel_shape=(4, 4),
        strides=(1, 1),
        in_zp=-2, out_zp=0,
        in1_scale=0.03, out_scale=0.035,
    )
    _, arrs = _linear_arrays(8, seed=7)
    rng = np.random.default_rng(8)
    gemm = LayerIR(
        name="head",
        op_type=OpType.GEMM,
        inputs=["gap_o"],
        output="Y",
        in_dtype=DType.INT8,
        w_dtype=DType.INT8,
        out_dtype=DType.INT8,
        quant_scheme=QuantScheme.PER_CHANNEL_SYM,
        in_h=1, in_w=1, in_c=12,
        out_h=1, out_w=1, out_c=8,
        in_zp=0, out_zp=0,
        in1_scale=0.035, out_scale=0.04,
        weights_nhwc_i8=rng.integers(-4, 4, size=(8, 12), dtype=np.int8),
        **arrs,
    )
    return GraphIR(
        name="gap_gemm",
        tensors={"X": in_t, "gap_o": gap_t, "Y": out_t},
        layers=[gap, gemm],
        input_name="X",
        output_name="Y",
        input_nchw_shape=(1, 12, 4, 4),
        output_onnx_shape=(1, 8),
        input_scale=0.03, input_zp=-2,
        output_scale=0.04, output_zp=0,
        input_dtype=DType.INT8, output_dtype=DType.INT8,
        input_names=["X"], output_names=["Y"],
        onnx_input_names=["X"], onnx_output_names=["Y"],
        input_onnx_shapes=[(1, 12, 4, 4)], output_onnx_shapes=[(1, 8)],
        input_is_float=True, output_is_float=True,
    )


class PassPipelineFoundationTest(unittest.TestCase):
    def test_context_isolation_repeated_and_concurrent_determinism(self):
        graph = _gemm_graph(k=24, n=12, hidden=24)
        cfg = _cfg(HWFeature.CORE_BASE)
        ctx = LoweringContext.create(cfg)
        self.assertEqual(ctx.diagnostics.records, ())
        self.assertTrue(ctx.has_feature(HWFeature.CORE_BASE))
        self.assertFalse(ctx.has_feature(HWFeature.SPATIAL2D))
        with self.assertRaises(FrozenInstanceError):
            ctx.allow_pad64 = False  # type: ignore[misc]

        diag = PassDiagnosticRecord(pass_name="probe", input_count=1, output_count=1)
        ctx2 = ctx.with_diagnostic(diag)
        self.assertEqual(ctx.diagnostics.records, ())
        self.assertEqual(len(ctx2.diagnostics.records), 1)
        self.assertEqual(ctx2.diagnostics.to_dict()["schema_version"], 1)

        first, first_diag = lower_graph_ir_with_diagnostics(graph, hw_config=cfg)
        second, second_diag = lower_graph_ir_with_diagnostics(graph, hw_config=cfg)
        self.assertIsInstance(first, LoweredProgram)
        self.assertEqual(first.weights_blob, second.weights_blob)
        self.assertEqual(first.epilogue_blob, second.epilogue_blob)
        self.assertEqual([d.pack() for d in first.layer_descs], [d.pack() for d in second.layer_descs])
        self.assertEqual(first.layer_names, second.layer_names)
        self.assertEqual(first.layer_source_op_indices, second.layer_source_op_indices)
        self.assertEqual(first.pass_diagnostics_to_dict(), second.pass_diagnostics_to_dict())
        self.assertEqual(first_diag.to_json(), second_diag.to_json())
        # Passes must not mutate GraphIR/LayerIR inputs.
        self.assertTrue(all(ly.source_op_index == SOURCE_OP_INDEX_NONE for ly in graph.layers))

        def _compile_once():
            prog, diags = lower_graph_ir_with_diagnostics(graph, hw_config=cfg)
            return prog.weights_blob, [d.pack() for d in prog.layer_descs], diags.to_json()

        with ThreadPoolExecutor(max_workers=2) as pool:
            r0, r1 = list(pool.map(lambda _i: _compile_once(), (0, 1)))
        self.assertEqual(r0, r1)

    def test_pass_protocol_pipeline_order_and_immutable_ir(self):
        required = (
            "entry_binding",
            "layout_normalize",
            "pad_elimination",
            "concat_slice",
            "transpose",
            "weight_plan",
            "arena_plan",
            "fallback_diagnostics",
        )
        order = pipeline.LOWERING_PASS_ORDER
        for name in required:
            self.assertIn(name, order)
        self.assertLess(order.index("entry_binding"), order.index("layout_normalize"))
        self.assertLess(order.index("layout_normalize"), order.index("pad_elimination"))
        self.assertLess(order.index("pad_elimination"), order.index("concat_slice"))
        self.assertLess(order.index("concat_slice"), order.index("transpose"))
        self.assertLess(order.index("transpose"), order.index("weight_plan"))
        self.assertLess(order.index("weight_plan"), order.index("arena_plan"))
        self.assertLess(order.index("arena_plan"), order.index("program_emit"))
        self.assertLess(order.index("program_emit"), order.index("fallback_diagnostics"))
        stages = pipeline.get_lowering_pipeline()
        self.assertEqual(tuple(s.name for s in stages), order)
        pass_modules = (
            entry_binding, layout_normalize, pad_elimination, concat_slice,
            transpose, weight_plan, arena_plan, program_emit, fallback_diagnostics,
        )
        for mod in pass_modules:
            self.assertTrue(callable(mod.apply), mod.__name__)
            self.assertTrue(callable(mod.run), mod.__name__)

        # Protocol accepts both (ir, diag) and (ir, diag, ctx).
        ctx0 = LoweringContext.create(_cfg())
        seen = []

        def stage2(value, ctx):
            seen.append(("two", value))
            return value + 1, PassDiagnosticRecord(pass_name="s2", input_count=1, output_count=1)

        def stage3(value, ctx):
            seen.append(("three", value))
            return value * 2, PassDiagnosticRecord(pass_name="s3", input_count=1, output_count=1), ctx

        stages_custom = (
            pipeline.PassStage("s2", stage2),
            pipeline.PassStage("s3", stage3),
        )
        out, diags, ctx_out = pipeline.run_pipeline(stages_custom, 1, ctx0)
        self.assertEqual(out, 4)
        self.assertEqual(seen, [("two", 1), ("three", 2)])
        self.assertEqual(diags.pass_names, ("s2", "s3"))
        self.assertEqual(ctx_out.diagnostics.pass_names, ("s2", "s3"))
        with self.assertRaises(TypeError):
            pipeline.normalize_pass_outcome((1, "not-a-diagnostic"), ctx0)

        graph = _gemm_graph(hidden=0, n=12)
        ir_direct = make_lowering_ir(
            graph_name="g",
            layers=tuple(graph.layers),
            tensors=dict(graph.tensors),
            input_names=tuple(graph.input_names),
            output_names=tuple(graph.output_names),
        )
        with self.assertRaises(TypeError):
            ir_direct.tensors["X"] = ir_direct.tensors["X"]  # type: ignore[index]
        with self.assertRaises(FrozenInstanceError):
            ir_direct.layers = ()  # type: ignore[misc]

        diag = PassDiagnosticRecord(pass_name="probe", input_count=1, output_count=1)
        d = PassDiagnostics(records=(diag,))
        text = d.to_json()
        parsed = json.loads(text)
        self.assertEqual(parsed["schema_version"], 1)
        self.assertNotIn("ratio", text.lower())

    def test_metadata_ranges_names_and_provenance_policies(self):
        graph = _gemm_graph(k=24, n=12, hidden=24)
        cfg = _cfg(HWFeature.CORE_BASE)
        lowered, diags = lower_graph_ir_with_diagnostics(graph, hw_config=cfg)
        self.assertEqual(len(lowered.effective_layers), len(lowered.layer_descs))
        self.assertEqual(len(lowered.effective_layers), len(lowered.layer_names))
        self.assertEqual(len(lowered.layer_input_names), len(lowered.layer_descs))
        self.assertEqual(len(lowered.layer_output_names), len(lowered.layer_descs))
        self.assertEqual(len(lowered.layer_weight_ranges), len(lowered.layer_descs))
        self.assertEqual(len(lowered.layer_epilogue_ranges), len(lowered.layer_descs))
        self.assertEqual(lowered.layer_source_op_indices, (0, 1))
        self.assertEqual([ly.source_op_index for ly in lowered.effective_layers], [0, 1])
        self.assertEqual(lowered.source_op_count, 2)
        self.assertIn("original_graphir_ordinal", lowered.source_op_provenance_policy)
        for idx, ly in enumerate(lowered.effective_layers):
            self.assertEqual(lowered.layer_input_names[idx], tuple(ly.inputs))
            self.assertEqual(lowered.layer_output_names[idx], ly.output)
            self.assertEqual(lowered.layer_names[idx], ly.name)
            self.assertEqual(lowered.layer_descs[idx].op_type, int(ly.op_type))
        self.assertEqual(sum(length for _, length in lowered.layer_weight_ranges), len(lowered.weights_blob))
        self.assertEqual(sum(length for _, length in lowered.layer_epilogue_ranges), len(lowered.epilogue_blob))
        last_w = 0
        last_e = 0
        for (w_off, w_len), (e_off, e_len) in zip(lowered.layer_weight_ranges, lowered.layer_epilogue_ranges):
            self.assertGreaterEqual(w_off, 0)
            self.assertGreaterEqual(e_off, 0)
            self.assertGreaterEqual(w_len, 0)
            self.assertGreaterEqual(e_len, 0)
            self.assertLessEqual(w_off + w_len, len(lowered.weights_blob))
            self.assertLessEqual(e_off + e_len, len(lowered.epilogue_blob))
            self.assertEqual(w_off, last_w)
            self.assertEqual(e_off, last_e)
            last_w = w_off + w_len
            last_e = e_off + e_len
        self.assertIsInstance(lowered.entry_prepack_specs, dict)
        self.assertEqual(lowered.pass_diagnostics_to_dict()["schema_version"], 1)

        # lower_graph_ir keeps returning LoweredProgram.
        plain = lower_graph_ir(graph, hw_config=cfg)
        self.assertIsInstance(plain, LoweredProgram)
        self.assertEqual(plain.weights_blob, lowered.weights_blob)
        self.assertEqual([d.pack() for d in plain.layer_descs], [d.pack() for d in lowered.layer_descs])

        # Post-LUT fusion keeps producer provenance; consumed LUT ordinal is recorded via count.
        fused_graph = _gemm_graph(k=16, n=12, hidden=0, features=HWFeature.CNN)
        lut = LayerIR(
            name="lut_after",
            op_type=OpType.LUT_ACT,
            inputs=["Y"],
            output="Y2",
            in_dtype=DType.INT8, out_dtype=DType.INT8,
            quant_scheme=QuantScheme.PER_TENSOR_AFFINE,
            in_h=1, in_w=1, in_c=12, out_h=1, out_w=1, out_c=12,
            in_zp=0, out_zp=0, in1_scale=0.1, out_scale=0.1,
            lut_bytes=bytes(range(256)),
        )
        fused_graph.layers.append(lut)
        fused_graph.tensors["Y2"] = TensorIR(
            name="Y2", shape_nhwc=(1, 1, 12), dtype=DType.INT8,
            scale=np.array(0.1, dtype=np.float32), zero_point=0,
            logical_shape=(1, 12),
        )
        fused_graph.output_name = "Y2"
        fused_graph.output_names = ["Y2"]
        fused_graph.output_onnx_names = ["Y2"]
        fused_graph.output_onnx_shape = (1, 12)
        fused_graph.output_onnx_shapes = [(1, 12)]
        fused_lowered, fused_diags = lower_graph_ir_with_diagnostics(
            fused_graph, hw_config=_cfg(HWFeature.CNN)
        )
        self.assertEqual(len(fused_lowered.effective_layers), 1)
        self.assertEqual(fused_lowered.layer_names, ["gemm_0"])
        self.assertEqual(fused_lowered.layer_source_op_indices, (0,))
        self.assertEqual(fused_lowered.source_op_count, 2)
        self.assertEqual(fused_lowered.effective_layers[0].source_op_index, 0)
        entry_rec = fused_diags.by_name("entry_binding")
        self.assertIsNotNone(entry_rec)
        self.assertIn("fused_lut_pairs=1", entry_rec.notes)

    def test_provenance_through_conv_transpose_decomposition(self):
        cfg = _cfg(HWFeature.CNN)
        in_t = TensorIR(
            name="X", shape_nhwc=(2, 2, 1), dtype=DType.INT8,
            scale=np.array(0.03, dtype=np.float32), zero_point=0,
            orig_nchw_shape=(1, 1, 2, 2), logical_shape=(1, 1, 2, 2),
        )
        out_t = TensorIR(
            name="Y", shape_nhwc=(4, 4, 1), dtype=DType.INT8,
            scale=np.array(0.03, dtype=np.float32), zero_point=0,
            orig_nchw_shape=(1, 1, 4, 4), logical_shape=(1, 1, 4, 4),
        )
        _, arrs = _linear_arrays(1, seed=11)
        deconv = LayerIR(
            name="deconv",
            op_type=OpType.CONV_TRANSPOSE2D,
            inputs=["X"],
            output="Y",
            in_dtype=DType.INT8,
            w_dtype=DType.INT8,
            out_dtype=DType.INT8,
            quant_scheme=QuantScheme.PER_TENSOR_AFFINE,
            in_h=2, in_w=2, in_c=1,
            out_h=4, out_w=4, out_c=1,
            kernel_shape=(3, 3),
            strides=(2, 2),
            dilations=(1, 1),
            pads=(0, 0, 0, 0),
            group=1,
            in_zp=0, out_zp=0,
            in1_scale=0.03, out_scale=0.03,
            weights_nhwc_i8=np.arange(9, dtype=np.int8).reshape(1, 9),
            **arrs,
        )
        graph = GraphIR(
            name="deconv_graph",
            tensors={"X": in_t, "Y": out_t},
            layers=[deconv],
            input_name="X",
            output_name="Y",
            input_nchw_shape=(1, 1, 2, 2),
            output_onnx_shape=(1, 1, 4, 4),
            input_scale=0.03, input_zp=0,
            output_scale=0.03, output_zp=0,
            input_dtype=DType.INT8, output_dtype=DType.INT8,
            input_names=["X"], output_names=["Y"],
            onnx_input_names=["X"], onnx_output_names=["Y"],
            input_onnx_shapes=[(1, 1, 2, 2)],
            output_onnx_shapes=[(1, 1, 4, 4)],
            input_is_float=True, output_is_float=True,
        )
        lowered, diags = lower_graph_ir_with_diagnostics(graph, hw_config=cfg)
        self.assertEqual(lowered.layer_names, ["deconv_subconv", "deconv_interleave"])
        self.assertEqual(lowered.layer_source_op_indices, (0, 0))
        self.assertEqual(lowered.source_op_count, 1)
        self.assertEqual(lowered.effective_layers[0].source_op_index, 0)
        self.assertEqual(lowered.effective_layers[1].source_op_index, 0)
        self.assertEqual(sum(length for _, length in lowered.layer_weight_ranges), len(lowered.weights_blob))
        self.assertEqual(sum(length for _, length in lowered.layer_epilogue_ranges), len(lowered.epilogue_blob))
        self.assertIn("decomposed_conv_transpose=1", diags.by_name("entry_binding").notes)


class EntryPrepackAndPadEliminationTest(unittest.TestCase):
    def test_mf02_canonical_prepack_eliminates_cpu_entry_pad(self):
        graph = _mf02_graph()
        cfg = _cfg(HWFeature.CNN)
        lowered, diags = lower_graph_ir_with_diagnostics(graph, hw_config=cfg)
        self.assertNotIn("entry_ch_align_pad", lowered.layer_names)
        self.assertIn("X", lowered.entry_prepack_specs)
        spec = lowered.entry_prepack_specs["X"]
        self.assertEqual(spec.logical_channels, 3)
        self.assertEqual(spec.padded_channels, 16)
        self.assertEqual(spec.logical_bytes, 4 * 4 * 3)
        self.assertEqual(spec.row_stride_bytes, 16)
        self.assertEqual(spec.pad_value, (-4) & 0xFF)
        in_bind = next(b for b in lowered.io_bindings if int(b.direction) == 0)
        self.assertEqual(int(in_bind.prepack_kind), IO_PREPACK_CH_PAD_NHWC)
        self.assertEqual(int(in_bind.prepack_pad_value), (-4) & 0xFF)
        self.assertEqual(int(in_bind.byte_size), 4 * 4 * 3)
        self.assertEqual(int(in_bind.row_stride_bytes), 16)
        descs = {nm: d for nm, d in zip(lowered.layer_names, lowered.layer_descs)}
        self.assertEqual(int(descs["c0"].in_c), 16)
        self.assertEqual(int(descs["lut0"].in_c), 3)
        self.assertTrue(int(descs["lut0"].flags) & int(LayerFlags.STRIDED_IN))
        pad_rec = diags.by_name("pad_elimination")
        self.assertIsNotNone(pad_rec)
        self.assertIn("prepack_strided_roots=1", pad_rec.notes)
        self.assertIn("legacy_entry_pad_layers=0", pad_rec.notes)
        self.assertEqual(pad_rec.fallback_count, 0)

        # Legacy fallback only when the prepacked row stride cannot serve a consumer safely.
        unsafe_cfg = _cfg(HWFeature.CNN, tile_k=32)
        ctx = LoweringContext.create(unsafe_cfg)
        ir0, _d0, ctx = pipeline.run_pass(entry_binding.apply, graph, ctx)
        ir1, _d1, ctx = pipeline.run_pass(pipeline.get_lowering_pipeline()[1].apply, ir0, ctx)
        ir2, pad_diag, _ctx2 = pipeline.run_pass(pad_elimination.apply, ir1, ctx)
        self.assertEqual(ir2.layers[0].op_type, OpType.PAD)
        self.assertEqual(ir2.layers[0].source_op_index, SOURCE_OP_INDEX_NONE)
        self.assertEqual(ir2.layer_source_op_indices, (SOURCE_OP_INDEX_NONE, 0, 1))
        self.assertEqual(pad_diag.fallback_count, 1)
        self.assertEqual(pad_diag.reason_counts, (("legacy_entry_pad", 1),))
        self.assertEqual(dict(ir2.entry_prepack_specs), {})

    def test_mf02_compat_wrappers_and_direct_prepack_pass(self):
        self.assertIs(lp._insert_spatial2d_entry_pad_if_needed, pad_elimination.insert_spatial2d_entry_pad_if_needed)
        self.assertIs(lp._linear_needs_pointwise, weight_plan.linear_needs_pointwise)
        self.assertIs(lp._compute_strided_roots, weight_plan.compute_strided_roots)
        self.assertIs(lp._plan_static_arena, plan_static_arena)
        # Predicate wrapper parity with compiled geometry helper.
        for cols in (0, 1, 15, 16, 17, 512, 1024):
            for strided in (False, True):
                for pad64 in (False, True):
                    self.assertEqual(
                        lp._tensor_root_stride(cols, 16, strided, pad64),
                        lp._tensor_root_stride(cols, 16, strided, pad64),
                    )
                    self.assertEqual(
                        lp._tensor_root_stride(cols, 16, strided, pad64),
                        LoweringContext.create(_cfg()).geometry.tensor_root_stride(cols, strided, pad64),
                    )
        conv = _conv_layer("c0", "X", "conv_o", seed=5)
        gemm = LayerIR(
            name="g0", op_type=OpType.GEMM, inputs=["X"], output="g_o",
            in_dtype=DType.INT8, w_dtype=DType.INT8, out_dtype=DType.INT8,
            in_h=1, in_w=1, in_c=3, out_h=1, out_w=1, out_c=16,
            weights_nhwc_i8=np.zeros((16, 3), dtype=np.int8),
            w_zp_raw=np.zeros((16,), dtype=np.uint8),
            w_zp_s8=np.zeros((16,), dtype=np.int8),
            effective_bias_i32=np.zeros((16,), dtype=np.int32),
            mult_i32=np.full((16,), 1 << 30, dtype=np.int32),
            rshift_u8=np.full((16,), 30, dtype=np.uint8),
        )
        tensors = {
            "X": TensorIR(name="X", shape_nhwc=(4, 4, 3), dtype=DType.INT8, zero_point=-4,
                          orig_nchw_shape=(1, 3, 4, 4), logical_shape=(1, 3, 4, 4)),
            "conv_o": TensorIR(name="conv_o", shape_nhwc=(4, 4, 16)),
            "g_o": TensorIR(name="g_o", shape_nhwc=(1, 1, 16)),
        }
        layers, tensors_out, specs = lp._insert_spatial2d_entry_pad_if_needed(
            [conv, gemm], tensors, ["X"], _cfg(HWFeature.CNN)
        )
        self.assertEqual(len(layers), 2)
        self.assertTrue(all(ly.op_type != OpType.PAD for ly in layers))
        self.assertEqual(tensors_out["X"].shape_nhwc, (4, 4, 16))
        self.assertIn("X", specs)
        self.assertEqual(specs["X"].padded_channels, 16)
        self.assertEqual(int(layers[0].in_c), 16)
        self.assertEqual(int(layers[1].in_c), 16)


class Mf07StridedRootsAndMf11ArenaTest(unittest.TestCase):
    def test_mf07_predicates_allow_global_pool_and_m1_roots(self):
        layers = []
        tensors = {}
        hw = _cfg(HWFeature.CNN)
        # GLOBAL_AVGPOOL2D producer -> M=1 strided root (C=12 -> stride 16) even though h*w == 1.
        tensors["gap_o"] = TensorIR(name="gap_o", shape_nhwc=(1, 1, 12), dtype=DType.INT8, zero_point=0)
        gap = LayerIR(
            name="gap", op_type=OpType.GLOBAL_AVGPOOL2D, inputs=["X"], output="gap_o",
            in_h=4, in_w=4, in_c=12, out_h=1, out_w=1, out_c=12,
            kernel_shape=(4, 4), strides=(1, 1),
        )
        # M=1 GEMM producer with unaligned N=24 -> stride 32.
        tensors["m1_o"] = TensorIR(name="m1_o", shape_nhwc=(1, 1, 24), dtype=DType.INT8, zero_point=0)
        m1_prod = LayerIR(
            name="m1_prod", op_type=OpType.GEMM, inputs=["X"], output="m1_o",
            in_h=1, in_w=1, in_c=16, out_h=1, out_w=1, out_c=24,
        )
        tensors["Y"] = TensorIR(name="Y", shape_nhwc=(1, 1, 8), dtype=DType.INT8, zero_point=0)
        head = LayerIR(
            name="head", op_type=OpType.GEMM, inputs=["gap_o"], output="Y",
            in_h=1, in_w=1, in_c=12, out_h=1, out_w=1, out_c=8,
        )
        layers = [gap, m1_prod, head]
        roots = weight_plan.compute_strided_roots(
            layers, tensors, ["X"], ["Y"], hw, {}, set(),
        )
        self.assertIn("gap_o", roots)
        self.assertIn("m1_o", roots)
        self.assertNotIn("Y", roots)

        # M=1 unaligned-K GEMM/1x1-Conv avoids the pad_2d/im2col prepass; M>1 does not.
        m1_head = LayerIR(
            name="m1_head", op_type=OpType.GEMM, inputs=["X"], output="Y",
            in_h=1, in_w=1, in_c=24, out_h=1, out_w=1, out_c=12,
        )
        self.assertFalse(weight_plan.conv_or_gemm_needs_im2col(m1_head, False, _cfg(HWFeature.CORE_BASE)))
        m2_head = LayerIR(
            name="m2_head", op_type=OpType.GEMM, inputs=["X"], output="Y",
            in_h=1, in_w=2, in_c=24, out_h=1, out_w=2, out_c=12,
        )
        self.assertTrue(weight_plan.conv_or_gemm_needs_im2col(m2_head, False, _cfg(HWFeature.CORE_BASE)))
        self.assertFalse(weight_plan.conv_or_gemm_needs_im2col(m2_head, True, _cfg(HWFeature.CORE_BASE)))
        aligned = LayerIR(
            name="aligned", op_type=OpType.GEMM, inputs=["X"], output="Y",
            in_h=1, in_w=2, in_c=32, out_h=1, out_w=2, out_c=12,
        )
        self.assertFalse(weight_plan.conv_or_gemm_needs_im2col(aligned, False, _cfg(HWFeature.CORE_BASE)))

    def test_mf07_global_pool_m1_lowering_parity_bounds(self):
        graph = _gap_gemm_graph()
        cfg = _cfg(HWFeature.CNN)
        lowered, diags = lower_graph_ir_with_diagnostics(graph, hw_config=cfg)
        self.assertEqual(lowered.layer_names, ["gap", "head"])
        gap_desc, head_desc = lowered.layer_descs
        self.assertTrue(int(gap_desc.flags) & int(LayerFlags.STRIDED_OUT))
        self.assertFalse(int(head_desc.flags) & int(LayerFlags.IM2COL_NEEDED))
        self.assertFalse(int(head_desc.flags) & int(LayerFlags.SPATIAL_IM2COL))
        self.assertEqual(lowered.scratch_bytes, 0)
        self.assertEqual(lowered.scratch_offset, 0)
        gap_alloc = lowered.arena_plan["gap_o"]
        self.assertEqual(gap_alloc.size_bytes, 64)
        self.assertLess(gap_alloc.size_bytes, 16 * 16)
        self.assertIn("strided_roots=", " ".join(diags.by_name("weight_plan").notes))
        # Emulator executes the tight arena without bounds errors.
        parsed, pkg = _serialize_v6_graph(graph, lowered)
        self.assertEqual(parsed.plan_header.total_arena_bytes, lowered.arena_bytes)
        emu = GoldenTileEmulator(pkg, hw_config=cfg)
        out = emu.run(np.zeros(graph.input_tensor.nbytes, dtype=np.int8))
        self.assertEqual(out.shape, (1, 1, 8))

    def test_mf07_m1_k_tail_neutral_nonzero_in_zp_parity(self):
        graph = _gemm_graph(k=24, n=12, hidden=24, in_zp=-4)
        cfg = _cfg(HWFeature.CORE_BASE)
        lowered, _diags = lower_graph_ir_with_diagnostics(graph, hw_config=cfg)
        self.assertEqual(lowered.scratch_bytes, 0)
        self.assertFalse(any(
            int(d.flags) & int(LayerFlags.IM2COL_NEEDED) for d in lowered.layer_descs
        ))
        _parsed, pkg = _serialize_v6_graph(graph, lowered)
        emu = GoldenTileEmulator(pkg, hw_config=cfg)
        for seed in (1, 2):
            rng = np.random.default_rng(seed)
            q_in = rng.integers(-128, 128, size=24, dtype=np.int8)
            x_fp = ((q_in.astype(np.float32) - float(graph.input_zp)) * graph.input_scale).reshape(1, 24)
            _, env = evaluate_graph_ir(graph, x_fp, return_intermediates=True)
            ref = np.asarray(env[graph.output_name], dtype=np.int8).reshape(-1)
            got = np.asarray(emu.run(q_in), dtype=np.int8).reshape(-1)
            self.assertTrue(np.array_equal(ref, got))

    def test_mf11_effective_rows_arena_and_emulator_bounds(self):
        graph = _gemm_graph(k=24, n=12, hidden=24)
        cfg = _cfg(HWFeature.CORE_BASE)
        lowered, diags = lower_graph_ir_with_diagnostics(graph, hw_config=cfg)
        self.assertEqual(len(lowered.layer_descs), 2)
        for desc in lowered.layer_descs:
            self.assertFalse(int(desc.flags) & int(LayerFlags.IM2COL_NEEDED))
        self.assertEqual(lowered.scratch_bytes, 0)
        # Two M=1 GEMMs: input/mid/output each need one 64B block, not 16x16 tile padding.
        self.assertEqual(lowered.arena_bytes, 128)
        self.assertLessEqual(lowered.arena_plan["X"].size_bytes, 64)
        self.assertLessEqual(lowered.arena_plan["H0"].size_bytes, 64)
        self.assertLessEqual(lowered.arena_plan["Y"].size_bytes, 64)
        for tname, alloc in lowered.arena_plan.items():
            self.assertLessEqual(alloc.end_offset, lowered.arena_bytes, tname)
        parsed, pkg = _serialize_v6_graph(graph, lowered)
        self.assertEqual(parsed.plan_header.total_arena_bytes, 128)
        emu = GoldenTileEmulator(pkg, hw_config=cfg)
        out = emu.run(np.zeros(graph.input_tensor.nbytes, dtype=np.int8))
        self.assertEqual(out.shape, (1, 1, 12))
        # Arena span helper sanity: single-row ignores stride; multi-row uses true stride + tail.
        self.assertEqual(span_bytes(1, 576, 12), 12)
        self.assertEqual(span_bytes(3, 576, 12), 2 * 576 + 12)
        self.assertEqual(tile_blocked_span_bytes(36, 32, 16, 16), 5 * 256 + 4 * 16)
        weight_rec = diags.by_name("weight_plan")
        self.assertIsNotNone(weight_rec)
        self.assertIn("im2col_prepass_layers=0", weight_rec.notes)

    def test_fallback_diagnostics_and_pass_diagnostics_no_ratios(self):
        graph = _gemm_graph(k=24, n=12, hidden=24)
        cfg = _cfg(HWFeature.CORE_BASE)
        lowered, diags = lower_graph_ir_with_diagnostics(graph, hw_config=cfg)
        self.assertEqual(
            diags.pass_names,
            (
                "entry_binding", "layout_normalize", "pad_elimination", "concat_slice",
                "transpose", "weight_plan", "arena_plan", "program_emit", "fallback_diagnostics",
            ),
        )
        rec = diags.by_name("fallback_diagnostics")
        self.assertIsNotNone(rec)
        self.assertEqual(rec.fallback_count, 0)
        self.assertEqual(rec.reason_counts, (("hw_accelerated", 2),))
        payload = diags.to_dict()
        text = json.dumps(payload, sort_keys=True, allow_nan=False)
        self.assertNotIn("ratio", text.lower())

        def _assert_no_ratio_keys(obj):
            if isinstance(obj, dict):
                for k, v in obj.items():
                    self.assertNotIn("ratio", str(k).lower())
                    _assert_no_ratio_keys(v)
            elif isinstance(obj, (list, tuple)):
                for item in obj:
                    _assert_no_ratio_keys(item)

        _assert_no_ratio_keys(payload)
        self.assertEqual([r.pass_name for r in lowered.pass_diagnostics], list(diags.pass_names))
        self.assertIsInstance(lowered.pipeline_diagnostics, PassDiagnostics)
        self.assertEqual(lowered.pass_diagnostics_to_dict(), payload)


if __name__ == "__main__":
    unittest.main()
