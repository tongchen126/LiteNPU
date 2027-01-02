#
# This file is part of LiteNPU.
#
# Copyright (c) 2027 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Phase 1 Tasks 1.1 & 1.2 unit tests: TILE_BLOCKED passthrough chains & value-driven ONCHIP placement.

Covers:
  1. Task 1.1 positive chains (M=32 aligned, M=35 partial tail, INT8 & UINT8, DDR & ONCHIP):
     - `GEMM0 -> GEMM1 -> ELEMWISE_ADD(h0, h1) -> standalone LUT_ACT -> ELEMWISE_ADD -> GEMM2`
     - `GEMM0 -> GEMM1 -> ELEMWISE_ADD(h0, h1) -> FUSED_LUT(GELU) -> GEMM2`
     - `GEMM_a -> standalone LUT_ACT(Sigmoid) -> ELEMWISE_MUL -> ELEMWISE_MUL(GEMM_b) -> GEMM_c` (SwiGLU)
     Verifies:
       * All internal roots in the passthrough equivalence class become `TILE_BLOCKED`.
       * Zero `LayoutKind.TILED_BLOCKED (2)` tensors, zero extra copy descriptors.
       * `ELEMWISE_ADD/MUL` and `LUT_ACT` emit 1D contiguous `[1, tb_alloc_bytes]` descriptors.
       * Freestanding C99 `litenpu_plan_validator` accepts every package with 0 errors.
       * Bit-exact **0-ULP** parity across `GoldenTileEmulator`, C `MockPlanRuntime`, and row-major baseline.
  2. Task 1.1 negative / safety fallback cases:
     - `cols % tile_n != 0` falls back to row-major (critical 0-ULP zero-K-padding invariant).
     - `broadcast_in2=True` falls back to row-major.
     - One input branch external IO falls back cleanly to row-major (all-or-nothing equivalence closure).
     - `M == 1` stays row-major.
     - Missing `HWFeature.POINTWISE` rejects passthrough TB while keeping direct INT8 GEMM->GEMM TB.
     - Isolated non-linear chain with no linear producer or direct GEMM consumer stays row-major.
  3. Task 1.2 value-driven ONCHIP placement (`saved_offchip_bytes / alloc_bytes`):
     - High-density tensor beats low-density larger tensor under tight ONCHIP budget.
     - Dense unpadded tensor beats heavily padded tensor of same reuse under tight ONCHIP budget.
     - Staged graph-IO shadow priority accounts for COPY_2D overhead (`max(0, reads_saved - copy_bytes)`).
     - Deterministic tie-breaking (`-saved_offchip_bytes`, `birth`, `root_name`).
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from litenpu.common import (  # noqa: E402
    DType,
    HWFeature,
    HWOpMode,
    HardwareConfig,
    LayerFlags,
    OpType,
    align_up,
    get_build_dir,
)
from litenpu.compiler import packer  # noqa: E402
from litenpu.compiler import plan_schema as ps  # noqa: E402
from litenpu.compiler.emulator import GoldenTileEmulator  # noqa: E402
from litenpu.compiler.ir import LayerIR, TensorIR  # noqa: E402
from litenpu.compiler.passes.activation_placement import (  # noqa: E402
    ActivationPlacementPolicy,
    PlacementTier,
    evaluate_internal_tile_blocked_roots,
    plan_activation_placement,
    tile_blocked_alloc_bytes,
)
from test.harness import mock_plan_runtime as mpr  # noqa: E402
from test.test_l2_2b_onchip_staging_emitter import (  # noqa: E402
    _compile_c99_validator_probe,
    _decode_desc_fields,
    _run_c99_validator,
    _step_descriptors,
)


_BUILD_DIR = Path(get_build_dir("verify", "phase1_tile_blocked_and_onchip"))


def _hw_cfg(*, onchip_kb: int = 128, features: HWFeature = HWFeature.FULL) -> HardwareConfig:
    return HardwareConfig(
        tile_m=32,
        tile_n=32,
        tile_k=32,
        simd_k=16,
        lanes_n=16,
        dma_bus_width=256,
        features=features,
        onchip_arena_bytes=int(onchip_kb) * 1024,
    )


def _scalar_init(name: str, val: float | int, np_dtype: np.dtype) -> onnx.TensorProto:
    return numpy_helper.from_array(np.array(val, dtype=np_dtype), name=name)


def _make_int8_samples(rows: int, cols: int, seed: int) -> list[np.ndarray]:
    rng = np.random.default_rng(int(seed))
    x_uni = rng.integers(-48, 49, size=(int(rows), int(cols)), dtype=np.int8)
    pat = np.array([-128, 127, 0, -1, 1, -64, 63, -127], dtype=np.int8)
    total = int(rows) * int(cols)
    x_bnd = pat[np.arange(total) % len(pat)].reshape(int(rows), int(cols)).copy()
    return [x_uni, x_bnd]


def _make_uint8_samples(rows: int, cols: int, seed: int) -> list[np.ndarray]:
    rng = np.random.default_rng(int(seed))
    x_uni = rng.integers(80, 176, size=(int(rows), int(cols)), dtype=np.uint8)
    pat = np.array([0, 255, 128, 127, 129, 64, 192, 1], dtype=np.uint8)
    total = int(rows) * int(cols)
    x_bnd = pat[np.arange(total) % len(pat)].reshape(int(rows), int(cols)).copy()
    return [x_uni, x_bnd]


def _add_qdq_matmul(
    nodes: list[onnx.NodeProto],
    inits: list[onnx.TensorProto],
    *,
    prefix: str,
    in_name: str,
    in_scale: str,
    in_zp: str,
    out_name: str,
    out_scale: str,
    out_zp: str,
    k_c: int,
    n_c: int,
    rng: np.random.Generator,
) -> None:
    w_name = f"{prefix}_w"
    w_sc = f"{prefix}_w_sc"
    w_zp = f"{prefix}_w_zp"
    inits.extend([
        numpy_helper.from_array(rng.integers(-24, 25, size=(int(k_c), int(n_c)), dtype=np.int8), name=w_name),
        _scalar_init(w_sc, 0.02, np.float32),
        _scalar_init(w_zp, 0, np.int8),
    ])
    nodes.extend([
        helper.make_node("DequantizeLinear", [in_name, in_scale, in_zp], [f"{prefix}_in_dq"]),
        helper.make_node("DequantizeLinear", [w_name, w_sc, w_zp], [f"{prefix}_w_dq"]),
        helper.make_node("MatMul", [f"{prefix}_in_dq", f"{prefix}_w_dq"], [f"{prefix}_mm"], name=f"{prefix}_mm_node"),
        helper.make_node("QuantizeLinear", [f"{prefix}_mm", out_scale, out_zp], [out_name]),
    ])


def _build_gemm_add_standalone_lut_gemm_onnx(
    *,
    m_rows: int = 32,
    cols: int = 64,
    uint8_act: bool = False,
    seed: int = 101,
) -> onnx.ModelProto:
    """Build internal `GEMM0 -> GEMM1 -> Add(h0, h1) -> Gelu(add1) -> Add(add1, gelu1) -> GEMM2`.

    Because `add1` feeds both `Gelu` and the second `Add`, `Gelu` cannot fuse into the first
    `Add` and remains a standalone `OpType.LUT_ACT` step between two `OpType.ELEMWISE_ADD` steps.
    """
    rng = np.random.default_rng(int(seed))
    act_tp = TensorProto.UINT8 if uint8_act else TensorProto.INT8
    act_np = np.uint8 if uint8_act else np.int8
    zp_val = 123 if uint8_act else -5

    inits: list[onnx.TensorProto] = [
        _scalar_init("s_act", 0.05, np.float32),
        _scalar_init("s_add", 0.08, np.float32),
        _scalar_init("s_lut", 0.06, np.float32),
        _scalar_init("zp_a", zp_val, act_np),
        _scalar_init("zp_b", (zp_val + 7) & 0xFF if uint8_act else 7, act_np),
    ]
    nodes: list[onnx.NodeProto] = []

    _add_qdq_matmul(
        nodes, inits, prefix="g0", in_name="X", in_scale="s_act", in_zp="zp_a",
        out_name="h0", out_scale="s_act", out_zp="zp_a", k_c=cols, n_c=cols, rng=rng,
    )
    _add_qdq_matmul(
        nodes, inits, prefix="g1", in_name="h0", in_scale="s_act", in_zp="zp_a",
        out_name="h1", out_scale="s_act", out_zp="zp_b", k_c=cols, n_c=cols, rng=rng,
    )
    # Add1(h0, h1) -> add1
    nodes.extend([
        helper.make_node("DequantizeLinear", ["h0", "s_act", "zp_a"], ["h0_dq_add"]),
        helper.make_node("DequantizeLinear", ["h1", "s_act", "zp_b"], ["h1_dq_add"]),
        helper.make_node("Add", ["h0_dq_add", "h1_dq_add"], ["add1_fp"]),
        helper.make_node("QuantizeLinear", ["add1_fp", "s_add", "zp_a"], ["add1"]),
    ])
    # Standalone LUT_ACT: Gelu(add1) -> gelu1 (cannot fuse because add1 also feeds Add2)
    nodes.extend([
        helper.make_node("DequantizeLinear", ["add1", "s_add", "zp_a"], ["add1_dq_lut"]),
        helper.make_node("Gelu", ["add1_dq_lut"], ["gelu1_fp"]),
        helper.make_node("QuantizeLinear", ["gelu1_fp", "s_lut", "zp_b"], ["gelu1"]),
    ])
    # Add2(add1, gelu1) -> add2
    nodes.extend([
        helper.make_node("DequantizeLinear", ["add1", "s_add", "zp_a"], ["add1_dq_add2"]),
        helper.make_node("DequantizeLinear", ["gelu1", "s_lut", "zp_b"], ["gelu1_dq_add2"]),
        helper.make_node("Add", ["add1_dq_add2", "gelu1_dq_add2"], ["add2_fp"]),
        helper.make_node("QuantizeLinear", ["add2_fp", "s_add", "zp_a"], ["add2"]),
    ])
    _add_qdq_matmul(
        nodes, inits, prefix="g2", in_name="add2", in_scale="s_add", in_zp="zp_a",
        out_name="Y", out_scale="s_act", out_zp="zp_a", k_c=cols, n_c=cols, rng=rng,
    )

    return helper.make_model(
        helper.make_graph(
            nodes,
            f"gemm_add_lut_gemm_m{m_rows}_c{cols}",
            [helper.make_tensor_value_info("X", act_tp, [int(m_rows), int(cols)])],
            [helper.make_tensor_value_info("Y", act_tp, [int(m_rows), int(cols)])],
            inits,
        ),
        opset_imports=[helper.make_opsetid("", 21)],
        ir_version=10,
    )


def _build_gemm_add_fused_lut_gemm_onnx(
    *,
    m_rows: int = 32,
    cols: int = 64,
    seed: int = 109,
) -> onnx.ModelProto:
    """Build internal `GEMM0 -> GEMM1 -> Add(h0, h1) -> Gelu(fused) -> GEMM2`."""
    rng = np.random.default_rng(int(seed))
    inits: list[onnx.TensorProto] = [
        _scalar_init("s_act", 0.05, np.float32),
        _scalar_init("s_add", 0.08, np.float32),
        _scalar_init("zp_0", 0, np.int8),
        _scalar_init("zp_p", 9, np.int8),
    ]
    nodes: list[onnx.NodeProto] = []
    _add_qdq_matmul(
        nodes, inits, prefix="g0", in_name="X", in_scale="s_act", in_zp="zp_0",
        out_name="h0", out_scale="s_act", out_zp="zp_0", k_c=cols, n_c=cols, rng=rng,
    )
    _add_qdq_matmul(
        nodes, inits, prefix="g1", in_name="h0", in_scale="s_act", in_zp="zp_0",
        out_name="h1", out_scale="s_act", out_zp="zp_p", k_c=cols, n_c=cols, rng=rng,
    )
    nodes.extend([
        helper.make_node("DequantizeLinear", ["h0", "s_act", "zp_0"], ["h0_dq"]),
        helper.make_node("DequantizeLinear", ["h1", "s_act", "zp_p"], ["h1_dq"]),
        helper.make_node("Add", ["h0_dq", "h1_dq"], ["add_fp"]),
        helper.make_node("QuantizeLinear", ["add_fp", "s_add", "zp_0"], ["add_q"]),
        helper.make_node("DequantizeLinear", ["add_q", "s_add", "zp_0"], ["add_dq"]),
        helper.make_node("Gelu", ["add_dq"], ["gelu_fp"]),
        helper.make_node("QuantizeLinear", ["gelu_fp", "s_act", "zp_p"], ["gelu_q"]),
    ])
    _add_qdq_matmul(
        nodes, inits, prefix="g2", in_name="gelu_q", in_scale="s_act", in_zp="zp_p",
        out_name="Y", out_scale="s_act", out_zp="zp_0", k_c=cols, n_c=cols, rng=rng,
    )
    return helper.make_model(
        helper.make_graph(
            nodes,
            f"gemm_add_fused_lut_gemm_m{m_rows}_c{cols}",
            [helper.make_tensor_value_info("X", TensorProto.INT8, [int(m_rows), int(cols)])],
            [helper.make_tensor_value_info("Y", TensorProto.INT8, [int(m_rows), int(cols)])],
            inits,
        ),
        opset_imports=[helper.make_opsetid("", 21)],
        ir_version=10,
    )


def _build_gemm_lut_mul_gemm_onnx(
    *,
    m_rows: int = 32,
    cols: int = 64,
    seed: int = 123,
) -> onnx.ModelProto:
    """Build SwiGLU-style `GEMM_a -> Sigmoid(standalone LUT_ACT) -> Mul(a, sig) -> Mul(silu, GEMM_b) -> GEMM_c`."""
    rng = np.random.default_rng(int(seed))
    inits: list[onnx.TensorProto] = [
        _scalar_init("s_act", 0.05, np.float32),
        _scalar_init("s_sig", 1.0 / 128.0, np.float32),
        _scalar_init("zp_0", 0, np.int8),
        _scalar_init("zp_sig", -128, np.int8),
    ]
    nodes: list[onnx.NodeProto] = []
    _add_qdq_matmul(
        nodes, inits, prefix="ga", in_name="X", in_scale="s_act", in_zp="zp_0",
        out_name="a_q", out_scale="s_act", out_zp="zp_0", k_c=cols, n_c=cols, rng=rng,
    )
    _add_qdq_matmul(
        nodes, inits, prefix="gb", in_name="X", in_scale="s_act", in_zp="zp_0",
        out_name="b_q", out_scale="s_act", out_zp="zp_0", k_c=cols, n_c=cols, rng=rng,
    )
    nodes.extend([
        helper.make_node("DequantizeLinear", ["a_q", "s_act", "zp_0"], ["a_dq_act"]),
        helper.make_node("Tanh", ["a_dq_act"], ["act_fp"]),
        helper.make_node("QuantizeLinear", ["act_fp", "s_sig", "zp_sig"], ["sig_q"]),
        helper.make_node("DequantizeLinear", ["a_q", "s_act", "zp_0"], ["a_dq_mul1"]),
        helper.make_node("DequantizeLinear", ["sig_q", "s_sig", "zp_sig"], ["sig_dq_mul1"]),
        helper.make_node("Mul", ["a_dq_mul1", "sig_dq_mul1"], ["silu_fp"]),
        helper.make_node("QuantizeLinear", ["silu_fp", "s_act", "zp_0"], ["silu_q"]),
        helper.make_node("DequantizeLinear", ["silu_q", "s_act", "zp_0"], ["silu_dq_mul2"]),
        helper.make_node("DequantizeLinear", ["b_q", "s_act", "zp_0"], ["b_dq_mul2"]),
        helper.make_node("Mul", ["silu_dq_mul2", "b_dq_mul2"], ["sw_fp"]),
        helper.make_node("QuantizeLinear", ["sw_fp", "s_act", "zp_0"], ["sw_q"]),
    ])
    _add_qdq_matmul(
        nodes, inits, prefix="gc", in_name="sw_q", in_scale="s_act", in_zp="zp_0",
        out_name="Y", out_scale="s_act", out_zp="zp_0", k_c=cols, n_c=cols, rng=rng,
    )
    return helper.make_model(
        helper.make_graph(
            nodes,
            f"gemm_lut_mul_gemm_m{m_rows}_c{cols}",
            [helper.make_tensor_value_info("X", TensorProto.INT8, [int(m_rows), int(cols)])],
            [helper.make_tensor_value_info("Y", TensorProto.INT8, [int(m_rows), int(cols)])],
            inits,
        ),
        opset_imports=[helper.make_opsetid("", 21)],
        ir_version=10,
    )


def _build_external_residual_add_onnx(
    *,
    m_rows: int = 32,
    cols: int = 64,
    seed: int = 131,
) -> onnx.ModelProto:
    """Build `Add(X, GEMM1(X)) -> Gelu -> GEMM2` where one Add input is external graph input `X`."""
    rng = np.random.default_rng(int(seed))
    inits: list[onnx.TensorProto] = [
        _scalar_init("s_act", 0.05, np.float32),
        _scalar_init("zp_0", 0, np.int8),
    ]
    nodes: list[onnx.NodeProto] = []
    _add_qdq_matmul(
        nodes, inits, prefix="g1", in_name="X", in_scale="s_act", in_zp="zp_0",
        out_name="h1", out_scale="s_act", out_zp="zp_0", k_c=cols, n_c=cols, rng=rng,
    )
    nodes.extend([
        helper.make_node("DequantizeLinear", ["X", "s_act", "zp_0"], ["x_dq_add"]),
        helper.make_node("DequantizeLinear", ["h1", "s_act", "zp_0"], ["h1_dq_add"]),
        helper.make_node("Add", ["x_dq_add", "h1_dq_add"], ["add_fp"]),
        helper.make_node("QuantizeLinear", ["add_fp", "s_act", "zp_0"], ["add_q"]),
        helper.make_node("DequantizeLinear", ["add_q", "s_act", "zp_0"], ["add_dq"]),
        helper.make_node("Gelu", ["add_dq"], ["gelu_fp"]),
        helper.make_node("QuantizeLinear", ["gelu_fp", "s_act", "zp_0"], ["gelu_q"]),
    ])
    _add_qdq_matmul(
        nodes, inits, prefix="g2", in_name="gelu_q", in_scale="s_act", in_zp="zp_0",
        out_name="Y", out_scale="s_act", out_zp="zp_0", k_c=cols, n_c=cols, rng=rng,
    )
    return helper.make_model(
        helper.make_graph(
            nodes,
            "external_residual_add",
            [helper.make_tensor_value_info("X", TensorProto.INT8, [int(m_rows), int(cols)])],
            [helper.make_tensor_value_info("Y", TensorProto.INT8, [int(m_rows), int(cols)])],
            inits,
        ),
        opset_imports=[helper.make_opsetid("", 21)],
        ir_version=10,
    )


def _tensor_ir(name: str, m_rows: int, cols: int, dtype: DType = DType.INT8) -> TensorIR:
    return TensorIR(
        name=name,
        shape_nhwc=(1, int(m_rows), int(cols)),
        dtype=dtype,
        scale=np.asarray([0.05], dtype=np.float32),
        zero_point=0,
    )


def _gemm_layer(
    name: str,
    inp: str,
    out: str,
    m_rows: int,
    k_cols: int,
    n_cols: int,
    *,
    w_dtype: DType = DType.INT8,
) -> LayerIR:
    return LayerIR(
        name=name,
        op_type=OpType.GEMM,
        inputs=[inp],
        output=out,
        in_h=1,
        in_w=int(m_rows),
        in_c=int(k_cols),
        out_h=1,
        out_w=int(m_rows),
        out_c=int(n_cols),
        in_dtype=DType.INT8,
        w_dtype=w_dtype,
        out_dtype=DType.INT8,
    )


def _elemwise_layer(
    name: str,
    op_type: OpType,
    in1: str,
    in2: str,
    out: str,
    m_rows: int,
    cols: int,
    *,
    broadcast_in2: bool = False,
) -> LayerIR:
    return LayerIR(
        name=name,
        op_type=op_type,
        inputs=[in1, in2],
        output=out,
        in_h=1,
        in_w=int(m_rows),
        in_c=int(cols),
        out_h=1,
        out_w=int(m_rows),
        out_c=int(cols),
        in_dtype=DType.INT8,
        in2_dtype=DType.INT8,
        out_dtype=DType.INT8,
        broadcast_in2=bool(broadcast_in2),
    )


def _lut_layer(name: str, inp: str, out: str, m_rows: int, cols: int) -> LayerIR:
    return LayerIR(
        name=name,
        op_type=OpType.LUT_ACT,
        inputs=[inp],
        output=out,
        in_h=1,
        in_w=int(m_rows),
        in_c=int(cols),
        out_h=1,
        out_w=int(m_rows),
        out_c=int(cols),
        in_dtype=DType.INT8,
        out_dtype=DType.INT8,
        lut_bytes=bytes(range(256)),
    )


class TestPhase1TileBlockedPassthrough(unittest.TestCase):
    """Task 1.1: TILE_BLOCKED propagation across ELEMWISE_ADD/MUL and LUT_ACT."""

    _validator_bin: Path | None = None

    @classmethod
    def setUpClass(cls) -> None:
        _BUILD_DIR.mkdir(parents=True, exist_ok=True)
        cls._validator_bin = _compile_c99_validator_probe()

    def _compile_and_verify_0ulp(
        self,
        model: onnx.ModelProto,
        samples: list[np.ndarray],
        *,
        cfg: HardwareConfig,
        expect_tb_ops: set[OpType],
        expect_min_tb_roots: int,
        tag: str,
    ) -> object:
        pol_tb = ActivationPlacementPolicy(
            enable_graph_io_staging=False,
            enable_output_staging=False,
            enable_tile_blocked_internal=True,
        )
        res_tb = packer.compile_onnx_to_package(
            model,
            hw_config=cfg,
            internal_tile_blocked="auto",
            placement_policy=pol_tb,
        )
        res_rm = packer.compile_onnx_to_package(
            model,
            hw_config=cfg,
            internal_tile_blocked="off",
        )

        # 1. Placement & LayoutKind invariants.
        norm = res_tb.normalized_layout
        placement = norm.activation_placement
        self.assertIsNotNone(placement)
        self.assertGreaterEqual(len(placement.tile_blocked_roots), expect_min_tb_roots)
        self.assertEqual(len(norm.staging_copy_specs), 0)
        for tensor in norm.tensors:
            self.assertNotEqual(int(tensor.layout_kind), int(ps.LayoutKind.TILED_BLOCKED))

        # 2. Verify expected pointwise ops carry TILE_BLOCKED_IN & TILE_BLOCKED_OUT and emit 1D contiguous descriptors.
        seen_tb_ops: set[OpType] = set()
        for s_idx, step in enumerate(norm.steps):
            op = OpType(int(step.op_type))
            fl = int(step.layer_desc.flags)
            if op in (OpType.ELEMWISE_ADD, OpType.ELEMWISE_MUL, OpType.LUT_ACT):
                if (fl & int(LayerFlags.TILE_BLOCKED_IN)) and (fl & int(LayerFlags.TILE_BLOCKED_OUT)):
                    seen_tb_ops.add(op)
                    descs = _step_descriptors(res_tb.parsed, s_idx)
                    self.assertEqual(len(descs), 1, f"{tag}: expected 1 contiguous 1D desc for TB {op.name}")
                    flds = _decode_desc_fields(descs[0])
                    m_rows = int(step.layer_desc.out_h) * int(step.layer_desc.out_w)
                    expected_tot = tile_blocked_alloc_bytes(m_rows, int(step.layer_desc.out_c), cfg.tile_m, cfg.tile_k)
                    self.assertEqual(int(flds["stream_rows"]), 1)
                    self.assertEqual(int(flds["k_len"]), expected_tot)
                    self.assertEqual(int(flds["in_row_stride"]), expected_tot)
                    self.assertEqual(int(flds["out_row_stride"]), expected_tot)
                    if op in (OpType.ELEMWISE_ADD, OpType.ELEMWISE_MUL):
                        self.assertEqual(int(descs[0].in2_stride), expected_tot)
        self.assertTrue(
            expect_tb_ops.issubset(seen_tb_ops),
            f"{tag}: expected TB ops {expect_tb_ops}, got {seen_tb_ops}",
        )

        # 3. Real freestanding C99 validator must accept with 0 errors.
        slot4_oc = bool(placement.uses_onchip_slot4)
        c_out = _run_c99_validator(
            self._validator_bin,
            res_tb.pkg_bytes,
            cfg,
            parsed=res_tb.parsed,
            slot4_onchip=slot4_oc,
            check_desc_config=True,
            admission_check=True,
            apply_check=True,
        )
        self.assertEqual(int(c_out["load_rc"]), int(ps.LP_ERR_OK), f"{tag}: C99 load failed: {c_out}")
        self.assertEqual(int(c_out["diag_code"]), int(ps.LP_ERR_OK), f"{tag}: C99 diag failed: {c_out}")
        self.assertEqual(int(c_out["admission_rc"]), int(ps.LP_ERR_OK), f"{tag}: C99 admission failed: {c_out}")
        self.assertEqual(int(c_out["apply_rc"]), int(ps.LP_ERR_OK), f"{tag}: C99 apply failed: {c_out}")

        # 4. 0-ULP parity across GoldenTileEmulator (TB vs row-major) and C MockPlanRuntime.
        emu_tb = GoldenTileEmulator(res_tb.pkg_bytes, hw_config=cfg)
        emu_rm = GoldenTileEmulator(res_rm.pkg_bytes, hw_config=cfg)
        rt_tb = mpr.MockPlanRuntime(res_tb.pkg_bytes, hw_config=cfg)
        rt_rm = mpr.MockPlanRuntime(res_rm.pkg_bytes, hw_config=cfg)
        for s_idx, x_in in enumerate(samples):
            y_rm = np.asarray(emu_rm.run(x_in)).reshape(-1)
            y_emu_tb = np.asarray(emu_tb.run(x_in)).reshape(-1)
            y_mock_rm = np.asarray(rt_rm.run(x_in).output).reshape(-1)
            y_mock_tb = np.asarray(rt_tb.run(x_in).output).reshape(-1)
            max_ulp_emu = int(np.max(np.abs(y_emu_tb.astype(np.int32) - y_rm.astype(np.int32))))
            max_ulp_mock = int(np.max(np.abs(y_mock_tb.astype(np.int32) - y_rm.astype(np.int32))))
            max_ulp_mrm = int(np.max(np.abs(y_mock_rm.astype(np.int32) - y_rm.astype(np.int32))))
            self.assertEqual(max_ulp_emu, 0, f"{tag} sample {s_idx}: emulator TB vs row-major ULP={max_ulp_emu}")
            self.assertEqual(max_ulp_mock, 0, f"{tag} sample {s_idx}: mockplan TB vs row-major ULP={max_ulp_mock}")
            self.assertEqual(max_ulp_mrm, 0, f"{tag} sample {s_idx}: mockplan rm vs emu rm ULP={max_ulp_mrm}")
        return res_tb

    def test_m32_gemm_add_standalone_lut_add_gemm_int8_onchip_0ulp(self) -> None:
        cfg = _hw_cfg(onchip_kb=128)
        model = _build_gemm_add_standalone_lut_gemm_onnx(m_rows=32, cols=64, uint8_act=False, seed=201)
        samples = _make_int8_samples(32, 64, seed=202)
        self._compile_and_verify_0ulp(
            model, samples, cfg=cfg,
            expect_tb_ops={OpType.ELEMWISE_ADD, OpType.LUT_ACT},
            expect_min_tb_roots=5,
            tag="m32_add_standalone_lut_int8_onchip",
        )

    def test_m32_gemm_add_standalone_lut_add_gemm_ddr_only_0ulp(self) -> None:
        cfg = _hw_cfg(onchip_kb=0)
        model = _build_gemm_add_standalone_lut_gemm_onnx(m_rows=32, cols=64, uint8_act=False, seed=203)
        samples = _make_int8_samples(32, 64, seed=204)
        self._compile_and_verify_0ulp(
            model, samples, cfg=cfg,
            expect_tb_ops={OpType.ELEMWISE_ADD, OpType.LUT_ACT},
            expect_min_tb_roots=5,
            tag="m32_add_standalone_lut_int8_ddr",
        )

    def test_m32_gemm_add_fused_lut_gemm_0ulp(self) -> None:
        cfg = _hw_cfg(onchip_kb=128)
        model = _build_gemm_add_fused_lut_gemm_onnx(m_rows=32, cols=64, seed=205)
        samples = _make_int8_samples(32, 64, seed=206)
        self._compile_and_verify_0ulp(
            model, samples, cfg=cfg,
            expect_tb_ops={OpType.ELEMWISE_ADD},
            expect_min_tb_roots=3,
            tag="m32_add_fused_lut_int8",
        )

    def test_m32_gemm_lut_mul_gemm_swiglu_0ulp(self) -> None:
        cfg = _hw_cfg(onchip_kb=128)
        model = _build_gemm_lut_mul_gemm_onnx(m_rows=32, cols=64, seed=207)
        samples = _make_int8_samples(32, 64, seed=208)
        self._compile_and_verify_0ulp(
            model, samples, cfg=cfg,
            expect_tb_ops={OpType.LUT_ACT, OpType.ELEMWISE_MUL},
            expect_min_tb_roots=5,
            tag="m32_swiglu_lut_mul_int8",
        )

    def test_m64_multi_mtile_elemwise_and_lut_0ulp(self) -> None:
        cfg = _hw_cfg(onchip_kb=128)
        model_add = _build_gemm_add_standalone_lut_gemm_onnx(m_rows=64, cols=64, uint8_act=False, seed=209)
        samples = _make_int8_samples(64, 64, seed=210)
        self._compile_and_verify_0ulp(
            model_add, samples, cfg=cfg,
            expect_tb_ops={OpType.ELEMWISE_ADD, OpType.LUT_ACT},
            expect_min_tb_roots=5,
            tag="m64_add_lut_int8",
        )
        model_mul = _build_gemm_lut_mul_gemm_onnx(m_rows=64, cols=64, seed=211)
        self._compile_and_verify_0ulp(
            model_mul, samples, cfg=cfg,
            expect_tb_ops={OpType.LUT_ACT, OpType.ELEMWISE_MUL},
            expect_min_tb_roots=5,
            tag="m64_swiglu_int8",
        )

    def test_negative_unaligned_m_falls_back_to_row_major_0ulp(self) -> None:
        """M=35 (35 % 32 != 0) falls back to row-major on passthrough chains (zero M-padding waste & 0-ULP)."""
        cfg = _hw_cfg(onchip_kb=128)
        model = _build_gemm_add_standalone_lut_gemm_onnx(m_rows=35, cols=64, uint8_act=False, seed=219)
        pol = ActivationPlacementPolicy(
            enable_graph_io_staging=False, enable_output_staging=False, enable_tile_blocked_internal=True,
        )
        res = packer.compile_onnx_to_package(
            model, hw_config=cfg, internal_tile_blocked="auto", placement_policy=pol,
        )
        placement = res.normalized_layout.activation_placement
        self.assertEqual(len(placement.tile_blocked_roots), 0)
        internal_reasons = {
            dec.reason for r, dec in placement.tile_blocked_decisions.items()
            if r not in ("X", "Y")
        }
        self.assertIn("passthrough_unaligned_m", internal_reasons)

        samples = _make_int8_samples(35, 64, seed=218)
        emu = GoldenTileEmulator(res.pkg_bytes, hw_config=cfg)
        mock_rt = mpr.MockPlanRuntime(res.pkg_bytes, hw_config=cfg)
        for x in samples:
            y_e = np.asarray(emu.run(x)).reshape(-1)
            y_m = np.asarray(mock_rt.run(x).output).reshape(-1)
            self.assertEqual(int(np.max(np.abs(y_e.astype(np.int32) - y_m.astype(np.int32)))), 0)

    def test_m32_uint8_asym_zp_add_lut_0ulp(self) -> None:
        cfg = _hw_cfg(onchip_kb=128)
        model = _build_gemm_add_standalone_lut_gemm_onnx(m_rows=32, cols=64, uint8_act=True, seed=212)
        samples = _make_uint8_samples(32, 64, seed=213)
        self._compile_and_verify_0ulp(
            model, samples, cfg=cfg,
            expect_tb_ops={OpType.ELEMWISE_ADD, OpType.LUT_ACT},
            expect_min_tb_roots=5,
            tag="m32_uint8_asym_add_lut",
        )

    def test_negative_unaligned_cols_falls_back_to_row_major_0ulp(self) -> None:
        """cols=48 (48 % 32 != 0) MUST fall back to row-major across passthrough class (0-ULP invariant)."""
        cfg = _hw_cfg(onchip_kb=128)
        model = _build_gemm_add_standalone_lut_gemm_onnx(m_rows=32, cols=48, uint8_act=False, seed=220)
        pol = ActivationPlacementPolicy(
            enable_graph_io_staging=False, enable_output_staging=False, enable_tile_blocked_internal=True,
        )
        res = packer.compile_onnx_to_package(
            model, hw_config=cfg, internal_tile_blocked="auto", placement_policy=pol,
        )
        placement = res.normalized_layout.activation_placement
        self.assertEqual(len(placement.tile_blocked_roots), 0)
        internal_reasons = {
            dec.reason for r, dec in placement.tile_blocked_decisions.items()
            if r not in ("X", "Y")
        }
        self.assertIn("passthrough_unaligned_cols", internal_reasons)

        samples = _make_int8_samples(32, 48, seed=221)
        emu = GoldenTileEmulator(res.pkg_bytes, hw_config=cfg)
        mock_rt = mpr.MockPlanRuntime(res.pkg_bytes, hw_config=cfg)
        for x in samples:
            y_e = np.asarray(emu.run(x)).reshape(-1)
            y_m = np.asarray(mock_rt.run(x).output).reshape(-1)
            self.assertEqual(int(np.max(np.abs(y_e.astype(np.int32) - y_m.astype(np.int32)))), 0)

    def test_negative_external_io_branch_all_or_nothing_closure(self) -> None:
        """If one input of ELEMWISE_ADD is external IO, the entire equivalence class stays row-major."""
        cfg = _hw_cfg(onchip_kb=128)
        model = _build_external_residual_add_onnx(m_rows=32, cols=64, seed=222)
        pol = ActivationPlacementPolicy(
            enable_graph_io_staging=False, enable_output_staging=False, enable_tile_blocked_internal=True,
        )
        res = packer.compile_onnx_to_package(
            model, hw_config=cfg, internal_tile_blocked="auto", placement_policy=pol,
        )
        placement = res.normalized_layout.activation_placement
        self.assertEqual(len(placement.tile_blocked_roots), 0)

        samples = _make_int8_samples(32, 64, seed=223)
        emu = GoldenTileEmulator(res.pkg_bytes, hw_config=cfg)
        mock_rt = mpr.MockPlanRuntime(res.pkg_bytes, hw_config=cfg)
        for x in samples:
            y_e = np.asarray(emu.run(x)).reshape(-1)
            y_m = np.asarray(mock_rt.run(x).output).reshape(-1)
            self.assertEqual(int(np.max(np.abs(y_e.astype(np.int32) - y_m.astype(np.int32)))), 0)

    def test_negative_broadcast_in2_falls_back_to_row_major(self) -> None:
        """ELEMWISE_ADD/MUL with broadcast_in2=True is excluded from passthrough TB closure."""
        cfg = _hw_cfg(onchip_kb=128)
        m_rows, cols = 32, 64
        tensors = {
            "X": _tensor_ir("X", m_rows, cols),
            "h0": _tensor_ir("h0", m_rows, cols),
            "bias_vec": _tensor_ir("bias_vec", 1, cols),
            "h1": _tensor_ir("h1", m_rows, cols),
            "Y": _tensor_ir("Y", m_rows, cols),
        }
        layers = [
            _gemm_layer("g0", "X", "h0", m_rows, cols, cols),
            _elemwise_layer("add_bcast", OpType.ELEMWISE_ADD, "h0", "bias_vec", "h1", m_rows, cols, broadcast_in2=True),
            _gemm_layer("g1", "h1", "Y", m_rows, cols, cols),
        ]
        decs = evaluate_internal_tile_blocked_roots(
            layers, tensors, ["X", "bias_vec"], ["Y"], cfg, {}, set(), enabled=True,
        )
        self.assertFalse(decs["h0"].eligible)
        self.assertFalse(decs["h1"].eligible)

    def test_negative_m1_stays_row_major(self) -> None:
        """M=1 stays row-major even when cols % 32 == 0 across passthrough chains."""
        cfg = _hw_cfg(onchip_kb=128)
        model = _build_gemm_lut_mul_gemm_onnx(m_rows=1, cols=64, seed=224)
        pol = ActivationPlacementPolicy(
            enable_graph_io_staging=False, enable_output_staging=False, enable_tile_blocked_internal=True,
        )
        res = packer.compile_onnx_to_package(
            model, hw_config=cfg, internal_tile_blocked="auto", placement_policy=pol,
        )
        self.assertEqual(len(res.normalized_layout.activation_placement.tile_blocked_roots), 0)

    def test_negative_missing_pointwise_feature_rejects_passthrough_only(self) -> None:
        """CORE_BASE (no POINTWISE) rejects passthrough TB but preserves direct INT8 GEMM->GEMM TB."""
        cfg_base = _hw_cfg(onchip_kb=128, features=HWFeature.CORE_BASE)
        m_rows, cols = 32, 64
        tensors = {
            "X": _tensor_ir("X", m_rows, cols),
            "h_direct": _tensor_ir("h_direct", m_rows, cols),
            "h_pre_lut": _tensor_ir("h_pre_lut", m_rows, cols),
            "h_post_lut": _tensor_ir("h_post_lut", m_rows, cols),
            "Y": _tensor_ir("Y", m_rows, cols),
        }
        layers = [
            _gemm_layer("g0", "X", "h_direct", m_rows, cols, cols),
            _gemm_layer("g1", "h_direct", "h_pre_lut", m_rows, cols, cols),
            _lut_layer("lut1", "h_pre_lut", "h_post_lut", m_rows, cols),
            _gemm_layer("g2", "h_post_lut", "Y", m_rows, cols, cols),
        ]
        decs = evaluate_internal_tile_blocked_roots(
            layers, tensors, ["X"], ["Y"], cfg_base, {}, set(), enabled=True,
        )
        self.assertTrue(decs["h_direct"].eligible)
        self.assertFalse(decs["h_pre_lut"].eligible)
        self.assertFalse(decs["h_post_lut"].eligible)
        self.assertEqual(decs["h_pre_lut"].reason, "missing_pointwise_feature")

    def test_negative_isolated_non_linear_chain_stays_row_major(self) -> None:
        """A passthrough chain with neither linear producer nor direct GEMM consumer stays row-major."""
        cfg = _hw_cfg(onchip_kb=128)
        m_rows, cols = 32, 64
        tensors = {
            "X": _tensor_ir("X", m_rows, cols),
            "n0": _tensor_ir("n0", m_rows, cols),
            "l0": _tensor_ir("l0", m_rows, cols),
            "Y": _tensor_ir("Y", m_rows, cols),
        }
        layers = [
            LayerIR(
                name="rms0", op_type=OpType.RMSNORM, inputs=["X"], output="n0",
                in_h=1, in_w=m_rows, in_c=cols, out_h=1, out_w=m_rows, out_c=cols,
                in_dtype=DType.INT8, out_dtype=DType.INT8,
            ),
            _lut_layer("lut0", "n0", "l0", m_rows, cols),
            LayerIR(
                name="rms1", op_type=OpType.RMSNORM, inputs=["l0"], output="Y",
                in_h=1, in_w=m_rows, in_c=cols, out_h=1, out_w=m_rows, out_c=cols,
                in_dtype=DType.INT8, out_dtype=DType.INT8,
            ),
        ]
        decs = evaluate_internal_tile_blocked_roots(
            layers, tensors, ["X"], ["Y"], cfg, {}, set(), enabled=True,
        )
        self.assertFalse(decs["n0"].eligible)
        self.assertFalse(decs["l0"].eligible)


class TestPhase1ValueDrivenOnchipPlacement(unittest.TestCase):
    """Task 1.2: Value-driven ONCHIP placement prioritized by `saved_offchip_bytes / alloc_bytes`."""

    def test_high_value_density_beats_low_density_larger_tensor(self) -> None:
        """Under tight ONCHIP budget, high `saved_offchip_bytes / alloc_bytes` wins over low-density tensor.

        Both `t_low` and `t_high` overlap in liveness (produced before either is consumed):
          - `t_low`:  [M=32, C=256] (8192 B), produced by GEMM(N=256 -> 8 n_tiles) and consumed by
            LUT_ACT (1x read) -> true saved = write(8192) + read(8192) = 16384 B -> density = 2.0x.
            (Under the old buggy heuristic, producer GEMM's n_tiles=8 inflated `t_low`'s score to 9.0x!)
          - `t_high`: [M=32, C=64] (2048 B), produced by GEMM(N=64 -> 2 n_tiles) and consumed by
            GEMM(N=256 -> 8 n_tiles) -> true saved = write(2048) + 8*read(2048) = 18432 B -> density = 9.0x!
        With budget = 8192 B (fits either `t_low` alone OR `t_high` alone, NOT both since 8192+2048 > 8192),
        `t_high` MUST win ONCHIP placement!
        """
        cfg = _hw_cfg(onchip_kb=8)  # 8192 B budget
        m_rows = 32
        tensors = {
            "X": _tensor_ir("X", m_rows, 64),
            "t_low": _tensor_ir("t_low", m_rows, 256),
            "t_high": _tensor_ir("t_high", m_rows, 64),
            "y_low": _tensor_ir("y_low", m_rows, 256),
            "y_high": _tensor_ir("y_high", m_rows, 256),
        }
        layers = [
            _gemm_layer("prod_low", "X", "t_low", m_rows, 64, 256),
            _gemm_layer("prod_high", "X", "t_high", m_rows, 64, 64),
            _lut_layer("cons_low", "t_low", "y_low", m_rows, 256),
            _gemm_layer("cons_high", "t_high", "y_high", m_rows, 64, 256),
        ]
        pol = ActivationPlacementPolicy(enable_graph_io_staging=False, enable_output_staging=False)
        plan = plan_activation_placement(
            layers, tensors, ["X"], ["y_low", "y_high"], cfg, policy=pol,
        )
        self.assertEqual(plan.root_decision("t_high").placement_tier, PlacementTier.ONCHIP_SCRATCHPAD)
        self.assertEqual(plan.root_decision("t_low").placement_tier, PlacementTier.DDR_ARENA)

    def test_dense_unpadded_tensor_beats_heavily_padded_tensor_same_reuse(self) -> None:
        """Dense tensor (`M=32`) beats heavily M-padded TB tensor (`M=33 -> 64 rows`) with identical reuse."""
        cfg = _hw_cfg(onchip_kb=4)  # 4096 B budget
        # t_padded: M=33, C=64 -> TB alloc = 2*2*32*32 = 4096 B, logical bytes = 33*64 = 2112 B
        # Wait: for TB, both producer and consumer transfer the full TB blocks, so test row-major padded vs dense!
        # Use tile_blocked disabled so t_padded has C=33 (padded to 64 B/row -> alloc=2048 B, logical=33*32=1056)
        # vs t_dense with C=64 (dense 64 B/row -> alloc=2048 B, read/write full 64 B/row, higher consumer reuse).
        # Even cleaner: t_padded has C=64 with pad64 (+64B -> stride=128B, alloc=4096B, actual read/write=2048B/pass)
        # vs t_dense has C=96 (no pad64 -> stride=96B, alloc=3072B, actual read/write=3072B/pass)!
        m_rows = 32
        tensors = {
            "X": _tensor_ir("X", m_rows, 64),
            "t_pad64": _tensor_ir("t_pad64", m_rows, 64),
            "t_dense": _tensor_ir("t_dense", m_rows, 96),
            "y1": _tensor_ir("y1", m_rows, 64),
            "y2": _tensor_ir("y2", m_rows, 64),
        }
        layers = [
            _gemm_layer("prod_pad", "X", "t_pad64", m_rows, 64, 64),
            _gemm_layer("prod_dense", "X", "t_dense", m_rows, 64, 96),
            _gemm_layer("cons_pad", "t_pad64", "y1", m_rows, 64, 64),
            _gemm_layer("cons_dense", "t_dense", "y2", m_rows, 96, 64),
        ]
        pol = ActivationPlacementPolicy(
            enable_graph_io_staging=False,
            enable_output_staging=False,
            enable_tile_blocked_internal=False,
        )
        # t_pad64 has pad64 -> alloc = 32 * 128 = 4096 B, saved = 3 * (32*64) = 6144 B -> ratio = 1.5x
        # t_dense has no pad64 -> alloc = 32 * 96 = 3072 B, saved = 3 * (32*96) = 9216 B -> ratio = 3.0x
        # Budget = 4096 B fits either one, NOT both (4096 + 3072 > 4096). t_dense MUST win!
        plan = plan_activation_placement(
            layers, tensors, ["X"], ["y1", "y2"], cfg,
            pad64_roots={"t_pad64"},
            policy=pol,
        )
        self.assertEqual(plan.root_decision("t_dense").placement_tier, PlacementTier.ONCHIP_SCRATCHPAD)
        self.assertEqual(plan.root_decision("t_pad64").placement_tier, PlacementTier.DDR_ARENA)

    def test_internal_root_beats_low_net_savings_staged_io_shadow(self) -> None:
        """Staged graph-IO shadow priority accounts for COPY_2D transfer cost (`reads_saved - copy_bytes`)."""
        cfg = _hw_cfg(onchip_kb=2)  # 2048 B budget
        m_rows = 32
        # X: [32, 64] = 2048 B, consumed by g0 (N=64 -> reuse_factor=2).
        #   estimated_ddr_reads_saved_bytes = (2-1)*2048 = 2048; estimated_copy_ddr_bytes = 2048
        #   -> net saved = max(0, 2048 - 2048) = 0 B!
        # h0: [32, 64] = 2048 B, internal root produced by g0 and consumed by g1 (N=128 -> 4 n_tiles).
        #   -> saved = write(2048) + 4*read(2048) = 10240 B -> density = 5.0x!
        # Note: X's shadow live interval is [1, 1] and h0's is [1, 2], so they overlap at step 1!
        # Budget = 2048 B fits only one -> h0 MUST win ONCHIP over X's staged shadow!
        tensors = {
            "X": _tensor_ir("X", m_rows, 64),
            "h0": _tensor_ir("h0", m_rows, 64),
            "Y": _tensor_ir("Y", m_rows, 128),
        }
        layers = [
            _gemm_layer("g0", "X", "h0", m_rows, 64, 64),
            _gemm_layer("g1", "h0", "Y", m_rows, 64, 128),
        ]
        pol = ActivationPlacementPolicy(
            enable_graph_io_staging=True,
            enable_output_staging=False,
            enable_tile_blocked_internal=False,
        )
        plan = plan_activation_placement(
            layers, tensors, ["X"], ["Y"], cfg, policy=pol,
        )
        self.assertEqual(plan.root_decision("h0").placement_tier, PlacementTier.ONCHIP_SCRATCHPAD)
        self.assertFalse(plan.is_root_staged_onchip("X"))

    def test_deterministic_tie_breaking(self) -> None:
        """Equal density ties break deterministically by `(-saved_offchip_bytes, birth, root_name)`."""
        cfg = _hw_cfg(onchip_kb=4)  # 4096 B budget
        m_rows = 32
        # Two overlapping internal roots with identical density (3.0x: write + 2*read):
        #   t_small: [32, 32] = 1024 B, saved = 3072 B -> density = 3.0x
        #   t_large: [32, 128] = 4096 B, saved = 12288 B -> density = 3.0x
        # Budget = 4096 B fits only one -> tie-breaker `-saved_offchip_bytes` picks `t_large`!
        tensors = {
            "X": _tensor_ir("X", m_rows, 64),
            "t_small": _tensor_ir("t_small", m_rows, 32),
            "t_large": _tensor_ir("t_large", m_rows, 128),
            "y1": _tensor_ir("y1", m_rows, 64),
            "y2": _tensor_ir("y2", m_rows, 64),
        }
        layers = [
            _gemm_layer("p_small", "X", "t_small", m_rows, 64, 32),
            _gemm_layer("p_large", "X", "t_large", m_rows, 64, 128),
            _gemm_layer("c_small", "t_small", "y1", m_rows, 32, 64),
            _gemm_layer("c_large", "t_large", "y2", m_rows, 128, 64),
        ]
        pol = ActivationPlacementPolicy(
            enable_graph_io_staging=False,
            enable_output_staging=False,
            enable_tile_blocked_internal=False,
        )
        plan = plan_activation_placement(
            layers, tensors, ["X"], ["y1", "y2"], cfg, policy=pol,
        )
        self.assertEqual(plan.root_decision("t_large").placement_tier, PlacementTier.ONCHIP_SCRATCHPAD)
        self.assertEqual(plan.root_decision("t_small").placement_tier, PlacementTier.DDR_ARENA)


if __name__ == "__main__":
    unittest.main()
