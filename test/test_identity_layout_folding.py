#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Compiler identity-layout folding tests (Point 3 / E1 segmentation reduction).

Verifies that provably zero-work identity `FLATTEN_RESHAPE` activation views are folded
into adjacent `COMPUTE_HW` descriptors so contiguous hardware steps coalesce into one HW
segment, while real layout transforms (padded-row compaction) and cross-slot entry/output
reshapes remain explicit layout steps with 0-ULP emulator parity.
"""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from litenpu.common import (  # noqa: E402
    DType,
    HWFeature,
    HardwareConfig,
    LayerFlags,
    OpType,
    QuantScheme,
)
from litenpu.compiler import plan_schema as ps
from litenpu.compiler.emulator import GoldenTileEmulator
from litenpu.compiler.frontend_onnx import evaluate_graph_ir
from litenpu.compiler.ir import GraphIR, LayerIR, TensorIR
from litenpu.compiler.lowering import lower_graph_ir_with_diagnostics
from litenpu.compiler.plan_builder import build_v6_plan_from_graph_ir, serialize_v6_plan
from test.harness.mock_plan_runtime import run_mock_plan


def _cfg(features=HWFeature.CORE_BASE) -> HardwareConfig:
    return HardwareConfig(
        features=features,
        tile_m=16,
        tile_n=16,
        tile_k=16,
        simd_k=8,
        lanes_n=8,
        dma_bus_width=128,
    )


def _linear_arrays(n: int) -> dict[str, np.ndarray]:
    return dict(
        w_zp_s8=np.zeros(n, dtype=np.int8),
        w_zp_raw=np.zeros(n, dtype=np.uint8),
        raw_bias_i32=np.zeros(n, dtype=np.int32),
        effective_bias_i32=np.zeros(n, dtype=np.int32),
        mult_i32=np.full(n, 1 << 30, dtype=np.int32),
        rshift_u8=np.full(n, 30, dtype=np.uint8),
    )


def _gemm_layer(
    name: str,
    inputs: list[str],
    output: str,
    in_shape: tuple[int, int, int],
    out_shape: tuple[int, int, int],
    *,
    in_zp: int = -4,
    seed: int = 1,
) -> LayerIR:
    rng = np.random.default_rng(seed)
    in_c = int(in_shape[2])
    out_c = int(out_shape[2])
    return LayerIR(
        name=name,
        op_type=OpType.GEMM,
        inputs=list(inputs),
        output=output,
        in_dtype=DType.INT8,
        w_dtype=DType.INT8,
        out_dtype=DType.INT8,
        quant_scheme=QuantScheme.PER_CHANNEL_SYM,
        in_h=int(in_shape[0]),
        in_w=int(in_shape[1]),
        in_c=in_c,
        out_h=int(out_shape[0]),
        out_w=int(out_shape[1]),
        out_c=out_c,
        in_zp=int(in_zp),
        out_zp=0,
        in1_scale=0.1,
        out_scale=0.1,
        weights_nhwc_i8=rng.integers(-4, 4, size=(out_c, in_c), dtype=np.int8),
        **_linear_arrays(out_c),
    )


def _flatten_layer(
    name: str,
    in_name: str,
    out_name: str,
    in_shape: tuple[int, int, int],
    out_shape: tuple[int, int, int],
) -> LayerIR:
    return LayerIR(
        name=name,
        op_type=OpType.FLATTEN_RESHAPE,
        inputs=[in_name],
        output=out_name,
        in_dtype=DType.INT8,
        out_dtype=DType.INT8,
        quant_scheme=QuantScheme.PER_TENSOR_AFFINE,
        in_h=int(in_shape[0]),
        in_w=int(in_shape[1]),
        in_c=int(in_shape[2]),
        out_h=int(out_shape[0]),
        out_w=int(out_shape[1]),
        out_c=int(out_shape[2]),
        in_zp=0,
        out_zp=0,
        in1_scale=0.1,
        out_scale=0.1,
    )


def _tensor(name: str, shape: tuple[int, int, int], *, zp: int = 0) -> TensorIR:
    return TensorIR(
        name=name,
        shape_nhwc=shape,
        dtype=DType.INT8,
        quant_scheme=QuantScheme.PER_TENSOR_AFFINE,
        scale=np.array(0.1, dtype=np.float32),
        zero_point=int(zp),
        logical_shape=shape,
    )


def _graph(
    name: str,
    tensors: dict[str, TensorIR],
    layers: list[LayerIR],
    in_shape: tuple[int, int, int],
    out_shape: tuple[int, int, int],
) -> GraphIR:
    in_shape = (int(in_shape[0]), int(in_shape[1]), int(in_shape[2]))
    out_shape = (int(out_shape[0]), int(out_shape[1]), int(out_shape[2]))
    return GraphIR(
        name=name,
        tensors=tensors,
        layers=layers,
        input_name="X",
        output_name="Y",
        input_nchw_shape=(1, in_shape[0], in_shape[1], in_shape[2]),
        output_onnx_shape=out_shape,
        input_scale=0.1,
        input_zp=-4,
        output_scale=0.1,
        output_zp=0,
        input_dtype=DType.INT8,
        output_dtype=DType.INT8,
        input_names=["X"],
        output_names=["Y"],
        onnx_input_names=["X"],
        onnx_output_names=["Y"],
        input_onnx_shapes=[(1, in_shape[0], in_shape[1], in_shape[2])],
        output_onnx_shapes=[out_shape],
        input_is_float=True,
        output_is_float=True,
    )


def _compile_graph(graph: GraphIR, cfg: HardwareConfig, *, fold_identity_layout: bool = True):
    lowered, diags = lower_graph_ir_with_diagnostics(
        graph,
        hw_config=cfg,
        fold_identity_layout=fold_identity_layout,
    )
    built = build_v6_plan_from_graph_ir(graph, lowered)
    serialized = serialize_v6_plan(built)
    return lowered, diags, built, serialized


def _assert_emulator_0ulp(testcase: unittest.TestCase, graph: GraphIR, cfg: HardwareConfig, pkg: bytes, nbytes: int):
    rng = np.random.default_rng(20261217)
    q_in = rng.integers(-128, 128, size=int(nbytes), dtype=np.int8)
    emu = GoldenTileEmulator(pkg, hw_config=cfg)
    got = np.asarray(emu.run(q_in), dtype=np.int8).reshape(-1)
    in_t = graph.tensors[graph.input_names[0]]
    x_fp = ((q_in.astype(np.float32) - float(graph.input_zp)) * float(graph.input_scale))
    x_fp = x_fp.reshape(tuple(in_t.shape_nhwc))
    _, env = evaluate_graph_ir(graph, x_fp, return_intermediates=True)
    ref = np.asarray(env[graph.output_name], dtype=np.int8).reshape(-1)
    testcase.assertTrue(np.array_equal(got, ref), f"0-ULP mismatch: {got[:16]} vs {ref[:16]}")
    mock = run_mock_plan(pkg, q_in, hw_config=cfg, force_serial=True)
    mock_got = np.asarray(mock.output, dtype=np.int8).reshape(-1)
    testcase.assertTrue(
        np.array_equal(mock_got, ref),
        f"mockplan 0-ULP mismatch: {mock_got[:16]} vs {ref[:16]}",
    )
    return got


class IdentityLayoutFoldingTest(unittest.TestCase):
    def _assert_folded_single_hw_segment(self, lowered, diags, built, serialized, testcase):
        arena_rec = diags.by_name("arena_plan")
        testcase.assertIsNotNone(arena_rec)
        testcase.assertIn("folded_identity_layout_layers=1", arena_rec.notes)
        plan = serialized.parsed
        norm = built.normalized_layout
        testcase.assertEqual(len(plan.steps), len(lowered.layer_descs))
        testcase.assertEqual(len(norm.steps), len(lowered.layer_descs))
        testcase.assertEqual(
            [int(step.kind) for step in plan.steps],
            [int(ps.StepKind.COMPUTE_HW)] * len(plan.steps),
        )
        template_end = 0
        for idx, step in enumerate(plan.steps):
            testcase.assertGreater(int(step.template_size), 0)
            testcase.assertEqual(int(step.template_offset), template_end)
            template_end += int(step.template_size)
            if idx > 0:
                testcase.assertIn(idx - 1, tuple(int(w) for w in step.waits_on))
        testcase.assertEqual(template_end, len(plan.templates))
        ps.validate_plan(plan)

    def test_shape_changing_dense_reshape_folds_between_gemm_and_norm(self):
        cfg = _cfg(HWFeature.FULL)
        g0 = _gemm_layer("g0", ["X"], "H0", (1, 1, 32), (1, 1, 32), seed=11)
        flat = _flatten_layer("fl", "H0", "flat", (1, 1, 32), (1, 2, 16))
        norm = LayerIR(
            name="ln",
            op_type=OpType.LAYERNORM,
            inputs=["flat"],
            output="Y",
            in_dtype=DType.INT8,
            out_dtype=DType.INT8,
            quant_scheme=QuantScheme.PER_TENSOR_AFFINE,
            in_h=1,
            in_w=2,
            in_c=16,
            out_h=1,
            out_w=2,
            out_c=16,
            in_zp=0,
            out_zp=0,
            in1_scale=0.1,
            out_scale=0.1,
            norm_gamma=np.linspace(1.0, 2.0, 16, dtype=np.float64),
            norm_beta=np.zeros(16, dtype=np.float64),
        )
        graph = _graph(
            "fold_dense",
            {
                "X": _tensor("X", (1, 1, 32), zp=-4),
                "H0": _tensor("H0", (1, 1, 32)),
                "flat": _tensor("flat", (1, 2, 16)),
                "Y": _tensor("Y", (1, 2, 16)),
            },
            [g0, flat, norm],
            (1, 1, 32),
            (1, 2, 16),
        )
        lowered, diags, built, serialized = _compile_graph(graph, cfg)
        self.assertEqual(lowered.layer_names, ["g0", "ln"])
        self._assert_folded_single_hw_segment(lowered, diags, built, serialized, self)
        _assert_emulator_0ulp(self, graph, cfg, serialized.pkg_bytes, 32)

    def test_same_matrix_reshape_between_gemms_folds_despite_tile_blocked_root(self):
        cfg = _cfg(HWFeature.CORE_BASE)
        g0 = _gemm_layer("g0", ["X"], "H0", (2, 1, 16), (2, 1, 16), seed=7)
        flat = _flatten_layer("fl", "H0", "flat", (2, 1, 16), (1, 2, 16))
        g1 = _gemm_layer("g1", ["flat"], "Y", (1, 2, 16), (1, 2, 16), in_zp=0, seed=8)
        graph = _graph(
            "fold_same_matrix",
            {
                "X": _tensor("X", (2, 1, 16), zp=-4),
                "H0": _tensor("H0", (2, 1, 16)),
                "flat": _tensor("flat", (1, 2, 16)),
                "Y": _tensor("Y", (1, 2, 16)),
            },
            [g0, flat, g1],
            (2, 1, 16),
            (1, 2, 16),
        )
        lowered, diags, built, serialized = _compile_graph(graph, cfg)
        self.assertEqual(lowered.layer_names, ["g0", "g1"])
        self._assert_folded_single_hw_segment(lowered, diags, built, serialized, self)
        _assert_emulator_0ulp(self, graph, cfg, serialized.pkg_bytes, 32)

    def test_non_dense_padded_row_reshape_remains_explicit_layout_step(self):
        cfg = _cfg(HWFeature.CORE_BASE)
        g0 = _gemm_layer("g0", ["X"], "H0", (2, 1, 16), (2, 1, 24), seed=9)
        flat = _flatten_layer("fl", "H0", "flat", (2, 1, 24), (1, 1, 48))
        g1 = _gemm_layer("g1", ["flat"], "Y", (1, 1, 48), (1, 1, 16), in_zp=0, seed=10)
        graph = _graph(
            "keep_padded_reshape",
            {
                "X": _tensor("X", (2, 1, 16), zp=-4),
                "H0": _tensor("H0", (2, 1, 24)),
                "flat": _tensor("flat", (1, 1, 48)),
                "Y": _tensor("Y", (1, 1, 16)),
            },
            [g0, flat, g1],
            (2, 1, 16),
            (1, 1, 16),
        )
        lowered, diags, built, serialized = _compile_graph(graph, cfg)
        self.assertEqual(lowered.layer_names, ["g0", "fl", "g1"])
        arena_rec = diags.by_name("arena_plan")
        self.assertIn("folded_identity_layout_layers=0", arena_rec.notes)
        plan = serialized.parsed
        self.assertEqual(
            [int(s.kind) for s in plan.steps],
            [
                int(ps.StepKind.COMPUTE_HW),
                int(ps.StepKind.COPY_STRIDED),
                int(ps.StepKind.COMPUTE_HW),
            ],
        )
        cut = built.normalized_layout.steps[1]
        self.assertEqual((cut.in_row_stride_bytes, cut.out_row_stride_bytes), (32, 48))
        self.assertEqual(
            int(cut.op_record.layer_flags) & int(LayerFlags.IN_PLACE_ALIAS),
            0,
        )
        ps.validate_plan(plan)
        _assert_emulator_0ulp(self, graph, cfg, serialized.pkg_bytes, 32)

    def test_padded_row_reshape_compaction_flag_cleared_with_onchip_geometry(self):
        cfg = _cfg(HWFeature.CORE_BASE)
        cfg = HardwareConfig(
            features=cfg.features,
            tile_m=cfg.tile_m,
            tile_n=cfg.tile_n,
            tile_k=cfg.tile_k,
            simd_k=cfg.simd_k,
            lanes_n=cfg.lanes_n,
            dma_bus_width=cfg.dma_bus_width,
            onchip_arena_bytes=64 * 1024,
        )
        g0 = _gemm_layer("g0", ["X"], "H0", (2, 1, 16), (2, 1, 24), seed=9)
        flat = _flatten_layer("fl", "H0", "flat", (2, 1, 24), (1, 1, 48))
        g1 = _gemm_layer("g1", ["flat"], "Y", (1, 1, 48), (1, 1, 16), in_zp=0, seed=10)
        graph = _graph(
            "padded_reshape_onchip_geometry",
            {
                "X": _tensor("X", (2, 1, 16), zp=-4),
                "H0": _tensor("H0", (2, 1, 24)),
                "flat": _tensor("flat", (1, 1, 48)),
                "Y": _tensor("Y", (1, 1, 16)),
            },
            [g0, flat, g1],
            (2, 1, 16),
            (1, 1, 16),
        )
        lowered, _diags, built, serialized = _compile_graph(graph, cfg)
        self.assertEqual(lowered.layer_names, ["g0", "fl", "g1"])
        cut = built.normalized_layout.steps[1]
        self.assertEqual(
            int(cut.op_record.layer_flags) & int(LayerFlags.IN_PLACE_ALIAS),
            0,
        )
        self.assertEqual((cut.in_row_stride_bytes, cut.out_row_stride_bytes), (32, 48))
        ps.validate_plan(serialized.parsed.plan)
        _assert_emulator_0ulp(self, graph, cfg, serialized.pkg_bytes, 32)

    def test_alias_chain_of_dense_reshapes_all_fold(self):
        cfg = _cfg(HWFeature.CORE_BASE)
        g0 = _gemm_layer("g0", ["X"], "H0", (2, 1, 16), (2, 1, 16), seed=17)
        f1 = _flatten_layer("f1", "H0", "flat1", (2, 1, 16), (1, 1, 32))
        f2 = _flatten_layer("f2", "flat1", "flat2", (1, 1, 32), (1, 2, 16))
        g1 = _gemm_layer("g1", ["flat2"], "Y", (1, 2, 16), (1, 2, 16), in_zp=0, seed=18)
        graph = _graph(
            "alias_chain_fold",
            {
                "X": _tensor("X", (2, 1, 16), zp=-4),
                "H0": _tensor("H0", (2, 1, 16)),
                "flat1": _tensor("flat1", (1, 1, 32)),
                "flat2": _tensor("flat2", (1, 2, 16)),
                "Y": _tensor("Y", (1, 2, 16)),
            },
            [g0, f1, f2, g1],
            (2, 1, 16),
            (1, 2, 16),
        )
        lowered, diags, built, serialized = _compile_graph(graph, cfg)
        self.assertEqual(lowered.layer_names, ["g0", "g1"])
        arena_rec = diags.by_name("arena_plan")
        self.assertIn("folded_identity_layout_layers=2", arena_rec.notes)
        self.assertEqual(
            [int(s.kind) for s in serialized.parsed.steps],
            [int(ps.StepKind.COMPUTE_HW), int(ps.StepKind.COMPUTE_HW)],
        )
        _assert_emulator_0ulp(self, graph, cfg, serialized.pkg_bytes, 32)

    def test_io_rooted_alias_chain_is_not_folded(self):
        cfg = _cfg(HWFeature.CORE_BASE)
        e1 = _flatten_layer("e1", "X", "flat1", (2, 1, 16), (1, 1, 32))
        e2 = _flatten_layer("e2", "flat1", "flat2", (1, 1, 32), (1, 2, 16))
        g = _gemm_layer("g", ["flat2"], "Y", (1, 2, 16), (1, 2, 16), in_zp=0, seed=19)
        graph = _graph(
            "io_rooted_alias_chain",
            {
                "X": _tensor("X", (2, 1, 16), zp=-4),
                "flat1": _tensor("flat1", (1, 1, 32)),
                "flat2": _tensor("flat2", (1, 2, 16)),
                "Y": _tensor("Y", (1, 2, 16)),
            },
            [e1, e2, g],
            (2, 1, 16),
            (1, 2, 16),
        )
        lowered, diags, built, serialized = _compile_graph(graph, cfg)
        self.assertEqual(lowered.layer_names, ["e1", "e2", "g"])
        arena_rec = diags.by_name("arena_plan")
        self.assertIn("folded_identity_layout_layers=0", arena_rec.notes)
        self.assertEqual(
            [int(s.kind) for s in serialized.parsed.steps],
            [
                int(ps.StepKind.COPY_STRIDED),
                int(ps.StepKind.COPY_STRIDED),
                int(ps.StepKind.COMPUTE_HW),
            ],
        )
        _assert_emulator_0ulp(self, graph, cfg, serialized.pkg_bytes, 32)

    def test_grouped_conv_alias_chain_reshape_stays_explicit(self):
        cfg = _cfg(HWFeature.FULL)
        rng = np.random.default_rng(5)
        out_c = 16
        arrs = dict(
            w_zp_s8=np.zeros(out_c, dtype=np.int8),
            w_zp_raw=np.zeros(out_c, dtype=np.uint8),
            raw_bias_i32=np.zeros(out_c, dtype=np.int32),
            effective_bias_i32=np.zeros(out_c, dtype=np.int32),
            mult_i32=np.full(out_c, 1 << 30, dtype=np.int32),
            rshift_u8=np.full(out_c, 30, dtype=np.uint8),
        )
        conv = LayerIR(
            name="conv",
            op_type=OpType.CONV2D,
            inputs=["X"],
            output="H0",
            in_dtype=DType.INT8,
            w_dtype=DType.INT8,
            out_dtype=DType.INT8,
            quant_scheme=QuantScheme.PER_CHANNEL_SYM,
            in_h=2, in_w=2, in_c=16,
            out_h=2, out_w=2, out_c=16,
            kernel_shape=(3, 3),
            strides=(1, 1),
            dilations=(1, 1),
            pads=(1, 1, 1, 1),
            group=2,
            in_zp=0, out_zp=0,
            in1_scale=0.1, out_scale=0.1,
            weights_nhwc_i8=rng.integers(-4, 4, size=(out_c, 9 * 8), dtype=np.int8),
            **arrs,
        )
        f0 = _flatten_layer("f0", "H0", "alias0", (2, 2, 16), (2, 2, 16))
        flat = _flatten_layer("fl", "alias0", "flat", (2, 2, 16), (1, 1, 64))
        g1 = _gemm_layer("g1", ["flat"], "Y", (1, 1, 64), (1, 1, 16), in_zp=0, seed=2)
        graph = _graph(
            "grouped_alias_chain_guard",
            {
                "X": _tensor("X", (2, 2, 16), zp=0),
                "H0": _tensor("H0", (2, 2, 16)),
                "alias0": _tensor("alias0", (2, 2, 16)),
                "flat": _tensor("flat", (1, 1, 64)),
                "Y": _tensor("Y", (1, 1, 16)),
            },
            [conv, f0, flat, g1],
            (2, 2, 16),
            (1, 1, 16),
        )
        lowered, diags, built, serialized = _compile_graph(graph, cfg)
        self.assertEqual(lowered.layer_names, ["conv", "f0", "fl", "g1"])
        arena_rec = diags.by_name("arena_plan")
        self.assertIn("folded_identity_layout_layers=0", arena_rec.notes)
        self.assertEqual(
            [int(s.kind) for s in serialized.parsed.steps],
            [
                int(ps.StepKind.COMPUTE_HW),
                int(ps.StepKind.COPY_STRIDED),
                int(ps.StepKind.COPY_STRIDED),
                int(ps.StepKind.COMPUTE_HW),
            ],
        )
        # Grouped-conv per-group alignment proof keeps both explicit steps non-folded.
        self.assertEqual(
            int(built.normalized_layout.steps[1].op_record.layer_flags)
            & int(LayerFlags.IN_PLACE_ALIAS),
            0,
        )
        ps.validate_plan(serialized.parsed.plan)

    def test_entry_and_output_reshapes_crossing_io_slots_stay_explicit(self):
        cfg = _cfg(HWFeature.CORE_BASE)
        # Entry reshape: graph input slot 0 -> arena slot 4 is a real copy.
        entry_flat = _flatten_layer("fl_in", "X", "flat", (4, 4, 2), (1, 1, 32))
        g0 = _gemm_layer("g0", ["flat"], "Y", (1, 1, 32), (1, 1, 16), in_zp=0, seed=12)
        entry_graph = _graph(
            "entry_reshape",
            {
                "X": _tensor("X", (4, 4, 2), zp=-4),
                "flat": _tensor("flat", (1, 1, 32)),
                "Y": _tensor("Y", (1, 1, 16)),
            },
            [entry_flat, g0],
            (4, 4, 2),
            (1, 1, 16),
        )
        lowered, diags, built, serialized = _compile_graph(entry_graph, cfg)
        self.assertEqual(lowered.layer_names, ["fl_in", "g0"])
        self.assertEqual(
            [int(s.kind) for s in serialized.parsed.steps],
            [int(ps.StepKind.COPY_STRIDED), int(ps.StepKind.COMPUTE_HW)],
        )
        _assert_emulator_0ulp(self, entry_graph, cfg, serialized.pkg_bytes, 32)

        # Output reshape: arena slot 4 -> output slot 5 is a real copy.
        g1 = _gemm_layer("g1", ["X"], "H0", (1, 1, 16), (1, 1, 16), seed=13)
        out_flat = _flatten_layer("fl_out", "H0", "Y", (1, 1, 16), (2, 1, 8))
        out_graph = _graph(
            "output_reshape",
            {
                "X": _tensor("X", (1, 1, 16), zp=-4),
                "H0": _tensor("H0", (1, 1, 16)),
                "Y": _tensor("Y", (2, 1, 8)),
            },
            [g1, out_flat],
            (1, 1, 16),
            (2, 1, 8),
        )
        lowered, diags, built, serialized = _compile_graph(out_graph, cfg)
        self.assertEqual(lowered.layer_names, ["g1", "fl_out"])
        self.assertEqual(
            [int(s.kind) for s in serialized.parsed.steps],
            [int(ps.StepKind.COMPUTE_HW), int(ps.StepKind.COPY_STRIDED)],
        )
        _assert_emulator_0ulp(self, out_graph, cfg, serialized.pkg_bytes, 16)

    def test_fold_can_be_disabled_to_retain_explicit_layout_step(self):
        cfg = _cfg(HWFeature.CORE_BASE)
        g0 = _gemm_layer("g0", ["X"], "H0", (2, 1, 16), (2, 1, 16), seed=14)
        flat = _flatten_layer("fl", "H0", "flat", (2, 1, 16), (1, 2, 16))
        g1 = _gemm_layer("g1", ["flat"], "Y", (1, 2, 16), (1, 2, 16), in_zp=0, seed=15)
        graph = _graph(
            "fold_disabled",
            {
                "X": _tensor("X", (2, 1, 16), zp=-4),
                "H0": _tensor("H0", (2, 1, 16)),
                "flat": _tensor("flat", (1, 2, 16)),
                "Y": _tensor("Y", (1, 2, 16)),
            },
            [g0, flat, g1],
            (2, 1, 16),
            (1, 2, 16),
        )
        lowered, diags, built, serialized = _compile_graph(
            graph, cfg, fold_identity_layout=False
        )
        self.assertEqual(lowered.layer_names, ["g0", "fl", "g1"])
        self.assertEqual(
            [int(s.kind) for s in serialized.parsed.steps],
            [
                int(ps.StepKind.COMPUTE_HW),
                int(ps.StepKind.COPY_STRIDED),
                int(ps.StepKind.COMPUTE_HW),
            ],
        )


if __name__ == "__main__":
    unittest.main()
