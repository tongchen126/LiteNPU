#!/usr/bin/env python3
#
# This file is part of LiteNPU.
#
# Copyright (c) 2027 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Phase 0 Fine-Grained Memory/Bandwidth Observability & Workload Baseline CLI.

Board-agnostic measurement tool with zero functional changes to compiler, runtime,
or RTL. Generates structured JSON (`baseline_report.json`) and Markdown
(`baseline_report.md`) reports covering:

  1. Compiler descriptor profile across 3 representative workload classes
     (M=1 decode, M=32/M=128 prefill, mixed ONNX zoo + synthetic residual/LUT chains):
       - Total `HWTileDesc` count and breakdown by `HWOpMode`;
       - Non-coalesced small strided descriptor count & percentage
         (`row_bytes < 128` and `num_rows > 1` and `row_stride != row_bytes`,
         checking both input and output strides);
       - `evaluate_internal_tile_blocked_roots()` eligible vs rejected root counts
         grouped by rejection `reason`;
       - ONCHIP arena bytes used, `onchip_budget_bytes`, and per-root
         `saved_offchip_bytes / alloc_bytes` summary.
  2. Small-tile (<2000-cycle) RTL stall decomposition probe (`migen.sim`):
       - Back-to-back GEMM tiles over realistic AXI write-response latency
         (20–40 cycles BVALID) breaking down ACT/W read wait cycles,
         `WAIT_WR_DONE` writeback drain cycles, and compute cycles;
       - >32-descriptor `CommandRing` boundary fetch bubble probe.
  3. Cross-island & live FPGA hardware baseline summary:
       - Live `npu://` device inspection via `litenpu_diag`;
       - `llama.cpp` baseline summary + optional quick live `llama-bench` sanity run;
       - `onnx-llm` cross-island + H2C/C2H + prefill/decode baseline summary;
       - Optional live `onnx` `bench/run_hw_test.py` probe on `FULL` bitstream.

Usage:
  source env.sh
  python3 bench/phase0_mem_baseline.py --out-dir "$LITENPU_BUILD_DIR/phase0_baseline"
"""

from __future__ import annotations

import argparse
from collections import Counter, deque
import ctypes
import datetime
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

# Ensure repository root is importable when invoked as a standalone script.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from litenpu.bench.models.trainers import (  # noqa: E402
    append_qdq,
    append_trained_proj_or_matmul_nbits,
    calibrate_asymmetric_int8,
    gelu_fp32,
    rmsnorm_fp32,
    sigmoid_fp32,
)
from litenpu.bench.models.zoo import build_or_load_real_model  # noqa: E402
from litenpu.common import (  # noqa: E402
    ChannelEpilogue,
    DMAOpSubMode,
    DType,
    DescOpcode,
    HWFeature,
    HWOpMode,
    HWTileDesc,
    HardwareConfig,
    OpType,
    align_up,
    get_build_dir,
    load_hw_config_from_dir,
    quantize_multiplier,
    requantize_int32,
    serialize_hw_config_manifest,
)
from litenpu.compiler import _hw_desc_contract_gen as hwd  # noqa: E402
from litenpu.compiler import operators as op_reg  # noqa: E402
from litenpu.compiler.lowering import pack_weights_nhwc_to_tiles  # noqa: E402
from litenpu.compiler.packer import compile_onnx_to_package  # noqa: E402
from litenpu.compiler.passes.activation_placement import (  # noqa: E402
    ActivationPlacementPlan,
    ActivationPlacementPolicy,
    ActivationRole,
    PlacementTier,
)
from litenpu.compiler.passes.concat_slice import (  # noqa: E402
    build_alias_map,
    resolve_alias_root,
)


SMALL_STRIDED_ROW_BYTES_THRESHOLD = 128
RTL_SIM_CYCLE_CAP = 2000


def _rel_display_path(path: Path) -> str:
    """Return a repo-relative path string when under repo root, else basename/env-safe form."""
    try:
        return path.resolve().relative_to(_REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return path.name


def _sanitize_external_model_ref(raw_path: str, gguf_dir: Path | None = None) -> str:
    """Format a model reference without leaking hardcoded workspace/home absolute paths."""
    p = Path(raw_path)
    try:
        return p.resolve().relative_to(_REPO_ROOT.resolve()).as_posix()
    except ValueError:
        pass
    if gguf_dir is not None:
        try:
            rel = p.resolve().relative_to(gguf_dir.resolve()).as_posix()
            return f"$LITENPU_GGUF_DIR/{rel}"
        except ValueError:
            pass
    return f"$LITENPU_GGUF_DIR/{p.name}"


def _default_hw_config() -> HardwareConfig:
    """Default 256-bit 32x32x32 FULL + 128 KiB ONCHIP baseline HardwareConfig."""
    return HardwareConfig(
        tile_m=32,
        tile_n=32,
        tile_k=32,
        simd_k=16,
        lanes_n=16,
        dma_bus_width=256,
        features=HWFeature.FULL,
        onchip_arena_bytes=128 * 1024,
    )


# --------------------------------------------------------------------------------------------------
# Section A: Synthetic & Zoo ONNX Workload Builders + Compiler Descriptor Profiler
# --------------------------------------------------------------------------------------------------

def _build_mlp_onnx(
    *,
    name: str,
    m_rows: int,
    d_in: int = 256,
    d_mid: int = 512,
    d_out: int = 256,
    w4: bool = False,
    seed: int = 11,
) -> onnx.ModelProto:
    """Build a calibrated 2-layer QDQ MLP `[1, M, d_in] -> d_mid -> d_out` (INT8 or W4A8)."""
    rng = np.random.default_rng(seed)
    x_cal = rng.normal(0.0, 0.8, size=(max(8, m_rows), d_in)).astype(np.float32)
    w1 = (rng.normal(0.0, 1.0 / math.sqrt(d_in), size=(d_in, d_mid))).astype(np.float32)
    w2 = (rng.normal(0.0, 1.0 / math.sqrt(d_mid), size=(d_mid, d_out))).astype(np.float32)
    h1 = x_cal @ w1
    y = h1 @ w2

    wb = 4 if w4 else 8
    ns: list[onnx.NodeProto] = []
    ins: list[onnx.TensorProto] = []

    x_q = append_qdq(ns, ins, "X", "in0", *calibrate_asymmetric_int8(x_cal, symmetric=True))
    sc1, _ = calibrate_asymmetric_int8(h1, symmetric=True)
    h1_q = append_trained_proj_or_matmul_nbits(
        ns, ins, "fc1", x_q, w1, None, w_bits=wb, block_size=32, out_sc=sc1
    )
    sc2, zp2 = calibrate_asymmetric_int8(y, symmetric=True)
    y_q = append_trained_proj_or_matmul_nbits(
        ns, ins, "fc2", h1_q, w2, None, w_bits=wb, block_size=32, out_sc=sc2, out_zp=zp2
    )
    ns.append(helper.make_node("Identity", [y_q], ["Y"]))

    opsets = [helper.make_opsetid("", 21)] + ([helper.make_opsetid("com.microsoft", 1)] if w4 else [])
    return helper.make_model(
        helper.make_graph(
            ns,
            name,
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, m_rows, d_in])],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, m_rows, d_out])],
            ins,
        ),
        opset_imports=opsets,
        ir_version=10,
    )


def _build_tf_swiglu_block_onnx(
    *,
    name: str,
    m_rows: int,
    d_model: int = 256,
    d_ffn: int = 512,
    w4: bool = False,
    seed: int = 23,
) -> onnx.ModelProto:
    """Build RMSNorm -> SwiGLU (gate+up -> Sigmoid -> Mul -> Mul -> down) + Residual Add."""
    rng = np.random.default_rng(seed)
    x_cal = rng.normal(0.0, 0.7, size=(max(8, m_rows), d_model)).astype(np.float32)
    rms_g = np.ones((d_model,), dtype=np.float32)
    w_gate = rng.normal(0.0, 1.0 / math.sqrt(d_model), size=(d_model, d_ffn)).astype(np.float32)
    w_up = rng.normal(0.0, 1.0 / math.sqrt(d_model), size=(d_model, d_ffn)).astype(np.float32)
    w_dn = rng.normal(0.0, 1.0 / math.sqrt(d_ffn), size=(d_ffn, d_model)).astype(np.float32)

    n1 = rmsnorm_fp32(x_cal, rms_g)
    g = n1 @ w_gate
    gsig = sigmoid_fp32(g)
    silu = g * gsig
    u = n1 @ w_up
    sw = silu * u
    dn = sw @ w_dn
    r_out = x_cal + dn

    wb = 4 if w4 else 8
    ns: list[onnx.NodeProto] = []
    ins: list[onnx.TensorProto] = [numpy_helper.from_array(rms_g, "rms_g")]

    cur = append_qdq(ns, ins, "X", "in0", *calibrate_asymmetric_int8(x_cal, symmetric=True))
    ns.append(helper.make_node("SimplifiedLayerNormalization", [cur, "rms_g"], ["rms_r"], axis=-1, epsilon=1e-5))
    n1_q = append_qdq(ns, ins, "rms_r", "n1", *calibrate_asymmetric_int8(n1, symmetric=True))

    g_q = append_trained_proj_or_matmul_nbits(
        ns, ins, "gate", n1_q, w_gate, None, w_bits=wb, block_size=32,
        out_sc=calibrate_asymmetric_int8(g, symmetric=True)[0],
    )
    ns.append(helper.make_node("Sigmoid", [g_q], ["gsig_r"]))
    gsig_q = append_qdq(ns, ins, "gsig_r", "gsig", 1.0 / 128.0, -128)
    ns.append(helper.make_node("Mul", [g_q, gsig_q], ["silu_r"]))
    silu_q = append_qdq(ns, ins, "silu_r", "silu", *calibrate_asymmetric_int8(silu))

    u_q = append_trained_proj_or_matmul_nbits(
        ns, ins, "up", n1_q, w_up, None, w_bits=wb, block_size=32,
        out_sc=calibrate_asymmetric_int8(u, symmetric=True)[0],
    )
    ns.append(helper.make_node("Mul", [silu_q, u_q], ["sw_r"]))
    sw_q = append_qdq(ns, ins, "sw_r", "sw", *calibrate_asymmetric_int8(sw, symmetric=True))

    dn_q = append_trained_proj_or_matmul_nbits(
        ns, ins, "down", sw_q, w_dn, None, w_bits=wb, block_size=32,
        out_sc=calibrate_asymmetric_int8(dn, symmetric=True)[0],
    )
    ns.append(helper.make_node("Add", [cur, dn_q], ["res_r"]))
    res_q = append_qdq(ns, ins, "res_r", "res", *calibrate_asymmetric_int8(r_out, symmetric=True))
    ns.append(helper.make_node("Identity", [res_q], ["Y"]))

    opsets = [helper.make_opsetid("", 21)] + ([helper.make_opsetid("com.microsoft", 1)] if w4 else [])
    return helper.make_model(
        helper.make_graph(
            ns,
            name,
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, m_rows, d_model])],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, m_rows, d_model])],
            ins,
        ),
        opset_imports=opsets,
        ir_version=10,
    )


def _build_gemm_add_lut_gemm_onnx(
    *,
    name: str = "synth_m32_gemm_add_lut_gemm",
    m_rows: int = 32,
    d_model: int = 256,
    seed: int = 37,
) -> onnx.ModelProto:
    """Build synthetic `GEMM -> ELEMWISE_ADD(residual) -> LUT_ACT(GELU) -> GEMM` at M=32."""
    rng = np.random.default_rng(seed)
    x_cal = rng.normal(0.0, 0.7, size=(m_rows, d_model)).astype(np.float32)
    w1 = rng.normal(0.0, 1.0 / math.sqrt(d_model), size=(d_model, d_model)).astype(np.float32)
    w2 = rng.normal(0.0, 1.0 / math.sqrt(d_model), size=(d_model, d_model)).astype(np.float32)

    h1 = x_cal @ w1
    add1 = x_cal + h1
    act1 = gelu_fp32(add1)
    y = act1 @ w2

    ns: list[onnx.NodeProto] = []
    ins: list[onnx.TensorProto] = []

    x_q = append_qdq(ns, ins, "X", "in0", *calibrate_asymmetric_int8(x_cal, symmetric=True))
    h1_q = append_trained_proj_or_matmul_nbits(
        ns, ins, "gemm1", x_q, w1, None, w_bits=8,
        out_sc=calibrate_asymmetric_int8(h1, symmetric=True)[0],
    )
    ns.append(helper.make_node("Add", [x_q, h1_q], ["add_r"]))
    add_q = append_qdq(ns, ins, "add_r", "add1", *calibrate_asymmetric_int8(add1, symmetric=True))
    ns.append(helper.make_node("Gelu", [add_q], ["gelu_r"]))
    gelu_q = append_qdq(ns, ins, "gelu_r", "gelu1", *calibrate_asymmetric_int8(act1))
    sc_y, zp_y = calibrate_asymmetric_int8(y, symmetric=True)
    y_q = append_trained_proj_or_matmul_nbits(
        ns, ins, "gemm2", gelu_q, w2, None, w_bits=8, out_sc=sc_y, out_zp=zp_y,
    )
    ns.append(helper.make_node("Identity", [y_q], ["Y"]))

    return helper.make_model(
        helper.make_graph(
            ns,
            name,
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, m_rows, d_model])],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, m_rows, d_model])],
            ins,
        ),
        opset_imports=[helper.make_opsetid("", 21)],
        ir_version=10,
    )


def _build_gemm_mul_lut_gemm_onnx(
    *,
    name: str = "synth_m32_gemm_lut_mul_gemm",
    m_rows: int = 32,
    d_model: int = 256,
    seed: int = 41,
) -> onnx.ModelProto:
    """Build synthetic `GEMM_a -> LUT_ACT(Sigmoid) -> ELEMWISE_MUL(GEMM_b) -> GEMM_c` at M=32."""
    rng = np.random.default_rng(seed)
    x_cal = rng.normal(0.0, 0.7, size=(m_rows, d_model)).astype(np.float32)
    wa = rng.normal(0.0, 1.0 / math.sqrt(d_model), size=(d_model, d_model)).astype(np.float32)
    wb = rng.normal(0.0, 1.0 / math.sqrt(d_model), size=(d_model, d_model)).astype(np.float32)
    wc = rng.normal(0.0, 1.0 / math.sqrt(d_model), size=(d_model, d_model)).astype(np.float32)

    a = x_cal @ wa
    sig = sigmoid_fp32(a)
    b = x_cal @ wb
    mul = sig * b
    y = mul @ wc

    ns: list[onnx.NodeProto] = []
    ins: list[onnx.TensorProto] = []

    x_q = append_qdq(ns, ins, "X", "in0", *calibrate_asymmetric_int8(x_cal, symmetric=True))
    a_q = append_trained_proj_or_matmul_nbits(
        ns, ins, "gemm_a", x_q, wa, None, w_bits=8,
        out_sc=calibrate_asymmetric_int8(a, symmetric=True)[0],
    )
    ns.append(helper.make_node("Sigmoid", [a_q], ["sig_r"]))
    sig_q = append_qdq(ns, ins, "sig_r", "sig1", 1.0 / 128.0, -128)
    b_q = append_trained_proj_or_matmul_nbits(
        ns, ins, "gemm_b", x_q, wb, None, w_bits=8,
        out_sc=calibrate_asymmetric_int8(b, symmetric=True)[0],
    )
    ns.append(helper.make_node("Mul", [sig_q, b_q], ["mul_r"]))
    mul_q = append_qdq(ns, ins, "mul_r", "mul1", *calibrate_asymmetric_int8(mul, symmetric=True))
    sc_y, zp_y = calibrate_asymmetric_int8(y, symmetric=True)
    y_q = append_trained_proj_or_matmul_nbits(
        ns, ins, "gemm_c", mul_q, wc, None, w_bits=8, out_sc=sc_y, out_zp=zp_y,
    )
    ns.append(helper.make_node("Identity", [y_q], ["Y"]))

    return helper.make_model(
        helper.make_graph(
            ns,
            name,
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, m_rows, d_model])],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, m_rows, d_model])],
            ins,
        ),
        opset_imports=[helper.make_opsetid("", 21)],
        ir_version=10,
    )


def _is_small_strided_transfer(num_rows: int, row_bytes: int, row_stride: int) -> bool:
    """Return True iff transfer is non-coalesced small strided (`row_bytes < 128`, `num_rows > 1`, `stride != row_bytes`)."""
    return (
        int(row_bytes) > 0
        and int(row_bytes) < SMALL_STRIDED_ROW_BYTES_THRESHOLD
        and int(num_rows) > 1
        and int(row_stride) != int(row_bytes)
    )


def _classify_descriptor_striding(
    raw_desc: bytes,
    hw_cfg: HardwareConfig,
) -> dict[str, Any]:
    """Decode one 64-byte `HWTileDesc` via generated contract helpers and classify strided I/O."""
    words = hwd.unpack_hwd_words(raw_desc)
    desc_opcode = hwd.extract_bitfield("addr_space_cfg", "opcode", words[15])
    if desc_opcode != int(DescOpcode.TILE):
        op_label = DescOpcode(desc_opcode).name if desc_opcode in (0, 1, 2) else f"OPCODE_{desc_opcode}"
        return {
            "is_tile_desc": False,
            "op_mode": op_label,
            "in_small_strided": False,
            "out_small_strided": False,
            "any_small_strided": False,
            "tile_blocked_in": False,
            "tile_blocked_out": False,
        }

    op_code = hwd.extract_bitfield("flags", "op_mode", words[0])
    try:
        op_mode_enum = HWOpMode(op_code)
        op_name = op_mode_enum.name
    except ValueError:
        op_mode_enum = None
        op_name = f"OP_MODE_{op_code}"

    m_valid = hwd.extract_bitfield("flags", "m_valid", words[0])
    accum_out = hwd.extract_bitfield("flags", "accum_out", words[0])
    out_dtype = hwd.extract_bitfield("flags", "out_dtype", words[0])
    spatial_im2col = hwd.extract_bitfield("flags", "spatial_im2col", words[0])
    modifier = hwd.extract_bitfield("flags", "modifier", words[0])
    tile_blocked_in = bool(hwd.extract_bitfield("quant_cfg", "tile_blocked_in", words[8]))
    in_stride = int(words[5])
    out_stride = int(words[6])
    k_len = int(words[7])
    in2_stride = int(words[10])
    stream_rows = hwd.extract_bitfield("spatial_cfg", "in_w_or_rows", words[11])

    in_small = False
    out_small = False
    tb_out = False

    if op_mode_enum in (HWOpMode.GEMM, HWOpMode.BMM_DYN):
        num_rows = m_valid if m_valid > 0 else int(hw_cfg.tile_m)
        if not spatial_im2col:
            in_row_bytes = int(hw_cfg.tile_k)
            eff_in_stride = in_row_bytes if tile_blocked_in else in_stride
            in_small = _is_small_strided_transfer(num_rows, in_row_bytes, eff_in_stride)
        if accum_out:
            elem_b = 4 if out_dtype == int(DType.INT32) else 1
            out_row_bytes = int(hw_cfg.tile_n) * elem_b
            out_small = _is_small_strided_transfer(num_rows, out_row_bytes, out_stride)
            tb_out = (num_rows > 1) and (out_stride == out_row_bytes)
    elif op_mode_enum in (HWOpMode.ELEMWISE_ADD, HWOpMode.ELEMWISE_MUL):
        num_rows = max(1, int(stream_rows))
        row_bytes = k_len
        in_small = _is_small_strided_transfer(num_rows, row_bytes, in_stride)
        if not modifier and in2_stride > 0:
            in_small = in_small or _is_small_strided_transfer(num_rows, row_bytes, in2_stride)
        out_small = _is_small_strided_transfer(num_rows, row_bytes, out_stride)
    elif op_mode_enum in (
        HWOpMode.LUT_ACT,
        HWOpMode.DMA_2D_OP,
        HWOpMode.LAYERNORM,
        HWOpMode.RMSNORM,
        HWOpMode.ROW_SOFTMAX,
    ):
        num_rows = max(1, int(stream_rows))
        row_bytes = k_len
        if op_mode_enum == HWOpMode.DMA_2D_OP:
            submode = hwd.extract_bitfield("window_cfg", "aux", words[12])
            if submode == int(DMAOpSubMode.FILL_CONST):
                in_small = False
            else:
                in_small = _is_small_strided_transfer(num_rows, row_bytes, in_stride)
        else:
            in_small = _is_small_strided_transfer(num_rows, row_bytes, in_stride)
        out_small = _is_small_strided_transfer(num_rows, row_bytes, out_stride)
    elif op_mode_enum == HWOpMode.TRANSPOSE_2D:
        num_rows = m_valid if m_valid > 0 else int(hw_cfg.tile_m)
        if not modifier:
            in_small = _is_small_strided_transfer(num_rows, int(hw_cfg.tile_n), in_stride)
            out_small = _is_small_strided_transfer(int(hw_cfg.tile_n), num_rows, out_stride)
        else:
            rows_sw = max(1, int(stream_rows))
            in_small = _is_small_strided_transfer(rows_sw, k_len, in_stride)
            out_small = _is_small_strided_transfer(rows_sw, k_len, out_stride)
    elif op_mode_enum in (HWOpMode.DW_CONV, HWOpMode.MAXPOOL, HWOpMode.AVGPOOL):
        num_rows = m_valid if m_valid > 0 else int(hw_cfg.tile_m)
        if accum_out:
            out_small = _is_small_strided_transfer(num_rows, int(hw_cfg.tile_n), out_stride)

    return {
        "is_tile_desc": True,
        "op_mode": op_name,
        "in_small_strided": bool(in_small),
        "out_small_strided": bool(out_small),
        "any_small_strided": bool(in_small or out_small),
        "tile_blocked_in": bool(tile_blocked_in),
        "tile_blocked_out": bool(tb_out),
    }


def _compute_onchip_value_summary(
    compiled: Any,
    plan: ActivationPlacementPlan,
    hw_cfg: HardwareConfig,
) -> dict[str, Any]:
    """Compute ONCHIP usage and per-root `saved_offchip_bytes / alloc_bytes` value metrics."""
    alias_parent, _reshaped = build_alias_map(list(compiled.graph_ir.layers))
    tn = int(hw_cfg.tile_n)

    # Count logical read-pass reuse per root from GraphIR layers.
    reuse_reads_by_root: dict[str, int] = {}
    consumer_ops_by_root: dict[str, list[str]] = {}
    for ly in compiled.graph_ir.layers:
        meta = op_reg.op_metadata(ly.op_type.name)
        if meta is not None and str(meta["category"]) == "metadata" and bool(meta["boundary_passthrough"]):
            continue
        is_lin = meta is not None and str(meta["category"]) == "linear" and bool(meta["hw_capable"])
        if is_lin:
            groups = max(1, int(ly.group)) if ly.op_type == OpType.CONV2D else 1
            c_out_g = max(1, int(ly.out_c) // groups)
            n_tiles = max(1, align_up(c_out_g, tn) // tn)
            read_passes = n_tiles
        else:
            read_passes = 1
        for inp in ly.inputs:
            rname = resolve_alias_root(alias_parent, inp)
            reuse_reads_by_root[rname] = reuse_reads_by_root.get(rname, 0) + read_passes
            consumer_ops_by_root.setdefault(rname, []).append(ly.op_type.name)

    root_rows: list[dict[str, Any]] = []
    for rname, dec in sorted(plan.roots.items()):
        alloc_b = int(dec.size_bytes)
        reuse_r = int(reuse_reads_by_root.get(rname, 0))
        if dec.role == ActivationRole.INTERNAL:
            if dec.pure_hw and alloc_b > 0:
                saved_b = (1 + reuse_r) * alloc_b
            else:
                saved_b = 0
        elif dec.rd_switch_cost is not None:
            saved_b = int(dec.rd_switch_cost.estimated_ddr_reads_saved_bytes)
        else:
            saved_b = 0

        ratio = round(saved_b / alloc_b, 3) if alloc_b > 0 else 0.0
        root_rows.append({
            "root_name": rname,
            "role": dec.role.value,
            "placement_tier": dec.placement_tier.value,
            "alloc_bytes": alloc_b,
            "reuse_reads": reuse_r,
            "saved_offchip_bytes": saved_b,
            "saved_per_alloc_ratio": ratio,
            "pure_hw": bool(dec.pure_hw),
            "is_tile_blocked": bool(dec.is_tile_blocked),
            "is_staged_to_onchip": bool(dec.is_staged_to_onchip),
            "reason": dec.reason,
            "consumer_ops": consumer_ops_by_root.get(rname, []),
        })

    root_rows.sort(key=lambda r: (-r["saved_per_alloc_ratio"], -r["saved_offchip_bytes"], r["root_name"]))

    onchip_roots = [r for r in root_rows if r["placement_tier"] == PlacementTier.ONCHIP_SCRATCHPAD.value or r["is_staged_to_onchip"]]
    ddr_internal_candidates = [
        r for r in root_rows
        if r["role"] == ActivationRole.INTERNAL.value
        and r["placement_tier"] != PlacementTier.ONCHIP_SCRATCHPAD.value
        and r["pure_hw"]
    ]

    budget_b = int(plan.onchip_budget_bytes)
    used_b = int(plan.total_onchip_bytes)
    util_pct = round(100.0 * used_b / budget_b, 2) if budget_b > 0 else 0.0

    return {
        "onchip_used_bytes": used_b,
        "onchip_budget_bytes": budget_b,
        "onchip_utilization_pct": util_pct,
        "ddr_arena_bytes": int(plan.total_arena_ddr_bytes),
        "staging_copy_count": len(plan.staging_copies),
        "onchip_root_count": len(onchip_roots),
        "ddr_internal_pure_hw_root_count": len(ddr_internal_candidates),
        "total_saved_offchip_bytes_onchip": sum(r["saved_offchip_bytes"] for r in onchip_roots),
        "avg_onchip_value_ratio": (
            round(sum(r["saved_per_alloc_ratio"] for r in onchip_roots) / len(onchip_roots), 3)
            if onchip_roots else 0.0
        ),
        "max_ddr_candidate_value_ratio": (
            max(r["saved_per_alloc_ratio"] for r in ddr_internal_candidates)
            if ddr_internal_candidates else 0.0
        ),
        "top_roots": root_rows[:12],
    }


def _profile_single_workload(
    workload_id: str,
    workload_class: str,
    description: str,
    onnx_model: str | Path | onnx.ModelProto,
    hw_cfg: HardwareConfig,
) -> dict[str, Any]:
    """Compile one workload and collect descriptor, TILE_BLOCKED, and ONCHIP metrics."""
    model_arg: str | onnx.ModelProto = str(onnx_model) if isinstance(onnx_model, Path) else onnx_model
    t0 = time.perf_counter()
    compiled = compile_onnx_to_package(model_arg, hw_config=hw_cfg)
    compile_s = round(time.perf_counter() - t0, 3)

    placement_plan = compiled.normalized_layout.activation_placement
    if placement_plan is None:
        compiled_with_plan = compile_onnx_to_package(
            model_arg,
            hw_config=hw_cfg,
            placement_policy=ActivationPlacementPolicy(
                enable_graph_io_staging=False,
                enable_tile_blocked_internal=True,
            ),
        )
        placement_plan = compiled_with_plan.normalized_layout.activation_placement
    assert placement_plan is not None

    templates = bytes(compiled.plan.templates)
    desc_bytes = int(hwd.HWD_BYTES)
    n_desc = len(templates) // desc_bytes

    op_mode_counts: Counter[str] = Counter()
    small_strided_by_op: Counter[str] = Counter()
    tile_desc_count = 0
    in_small_cnt = 0
    out_small_cnt = 0
    any_small_cnt = 0
    tb_in_cnt = 0
    tb_out_cnt = 0

    for i in range(n_desc):
        raw = templates[i * desc_bytes : (i + 1) * desc_bytes]
        info = _classify_descriptor_striding(raw, hw_cfg)
        op_mode_counts[info["op_mode"]] += 1
        if info["is_tile_desc"]:
            tile_desc_count += 1
            if info["in_small_strided"]:
                in_small_cnt += 1
            if info["out_small_strided"]:
                out_small_cnt += 1
            if info["any_small_strided"]:
                any_small_cnt += 1
                small_strided_by_op[info["op_mode"]] += 1
            if info["tile_blocked_in"]:
                tb_in_cnt += 1
            if info["tile_blocked_out"]:
                tb_out_cnt += 1

    # TILE_BLOCKED root decision breakdown directly from `evaluate_internal_tile_blocked_roots()`.
    tb_decisions = placement_plan.tile_blocked_decisions
    tb_eligible = 0
    tb_rejected = 0
    tb_rejection_reasons: Counter[str] = Counter()
    tb_rejected_internal_reasons: Counter[str] = Counter()
    tb_broken_details: list[dict[str, Any]] = []
    for rname, dec in sorted(tb_decisions.items()):
        if dec.eligible:
            tb_eligible += 1
        else:
            tb_rejected += 1
            tb_rejection_reasons[dec.reason] += 1
            if dec.role == ActivationRole.INTERNAL:
                tb_rejected_internal_reasons[dec.reason] += 1
                tb_broken_details.append({
                    "root": rname,
                    "reason": dec.reason,
                    "m_rows": int(dec.m_rows),
                    "cols": int(dec.cols),
                    "producer": dec.producer_layer,
                    "consumers": list(dec.consumer_layers),
                })

    onchip_summary = _compute_onchip_value_summary(compiled, placement_plan, hw_cfg)

    denom = max(1, tile_desc_count)
    return {
        "workload_id": workload_id,
        "workload_class": workload_class,
        "description": description,
        "compile_s": compile_s,
        "step_count": int(compiled.plan_stats.step_count),
        "hw_steps": sum(1 for st in compiled.plan.steps if int(st.kind) == 0),
        "cpu_steps": sum(1 for st in compiled.plan.steps if int(st.kind) != 0),
        "total_descriptors": n_desc,
        "tile_descriptors": tile_desc_count,
        "op_mode_counts": dict(sorted(op_mode_counts.items())),
        "small_strided": {
            "in_small_strided_count": in_small_cnt,
            "out_small_strided_count": out_small_cnt,
            "any_small_strided_count": any_small_cnt,
            "any_small_strided_pct": round(100.0 * any_small_cnt / denom, 2),
            "in_small_strided_pct": round(100.0 * in_small_cnt / denom, 2),
            "out_small_strided_pct": round(100.0 * out_small_cnt / denom, 2),
            "by_op_mode": dict(sorted(small_strided_by_op.items())),
            "tile_blocked_in_descs": tb_in_cnt,
            "tile_blocked_out_descs": tb_out_cnt,
        },
        "tile_blocked_roots": {
            "total_evaluated": tb_eligible + tb_rejected,
            "eligible_count": tb_eligible,
            "rejected_count": tb_rejected,
            "rejection_reasons_all": dict(sorted(tb_rejection_reasons.items())),
            "rejection_reasons_internal": dict(sorted(tb_rejected_internal_reasons.items())),
            "internal_rejected_samples": tb_broken_details[:8],
        },
        "onchip": onchip_summary,
    }


def run_compiler_profile(hw_cfg: HardwareConfig, cache_dir: Path) -> dict[str, Any]:
    """Run Section A compiler descriptor profile across all 3 workload classes."""
    workloads: list[tuple[str, str, str, str | Path | onnx.ModelProto]] = [
        # Class 1: M=1 Decode (bandwidth-bound)
        (
            "decode_m1_mlp_int8",
            "class1_m1_decode",
            "M=1 Decode 2-layer MLP (256->512->256, INT8)",
            _build_mlp_onnx(name="decode_m1_mlp_int8", m_rows=1, w4=False, seed=11),
        ),
        (
            "decode_m1_mlp_w4a8",
            "class1_m1_decode",
            "M=1 Decode 2-layer MLP (256->512->256, W4A8 g=32)",
            _build_mlp_onnx(name="decode_m1_mlp_w4a8", m_rows=1, w4=True, seed=12),
        ),
        (
            "decode_m1_tf_ffn_int8",
            "class1_m1_decode",
            "M=1 Decode Transformer FFN (RMSNorm + SwiGLU + Residual Add, INT8)",
            _build_tf_swiglu_block_onnx(name="decode_m1_tf_ffn_int8", m_rows=1, w4=False, seed=13),
        ),
        # Class 2: M=32 & M=128 Prefill (compute / weight-reuse boundary)
        (
            "prefill_m32_mlp_int8",
            "class2_prefill",
            "M=32 Prefill 2-layer MLP (256->512->256, pure GEMM->GEMM)",
            _build_mlp_onnx(name="prefill_m32_mlp_int8", m_rows=32, w4=False, seed=21),
        ),
        (
            "prefill_m128_mlp_int8",
            "class2_prefill",
            "M=128 Prefill 2-layer MLP (256->512->256, pure GEMM->GEMM)",
            _build_mlp_onnx(name="prefill_m128_mlp_int8", m_rows=128, w4=False, seed=22),
        ),
        (
            "prefill_m32_tf_ffn_int8",
            "class2_prefill",
            "M=32 Prefill Transformer FFN (RMSNorm + SwiGLU + Residual Add)",
            _build_tf_swiglu_block_onnx(name="prefill_m32_tf_ffn_int8", m_rows=32, w4=False, seed=23),
        ),
        (
            "prefill_m128_tf_ffn_int8",
            "class2_prefill",
            "M=128 Prefill Transformer FFN (RMSNorm + SwiGLU + Residual Add)",
            _build_tf_swiglu_block_onnx(name="prefill_m128_tf_ffn_int8", m_rows=128, w4=False, seed=24),
        ),
        # Class 3: Mixed ONNX (ELEMWISE_ADD/MUL, LUT_ACT, RMSNORM/LAYERNORM, TRANSPOSE_2D)
        (
            "synth_m32_gemm_add_lut_gemm",
            "class3_mixed_onnx",
            "Synthetic M=32 GEMM -> ELEMWISE_ADD(residual) -> LUT_ACT(GELU) -> GEMM",
            _build_gemm_add_lut_gemm_onnx(m_rows=32, d_model=256, seed=31),
        ),
        (
            "synth_m32_gemm_lut_mul_gemm",
            "class3_mixed_onnx",
            "Synthetic M=32 GEMM -> LUT_ACT(Sigmoid) -> ELEMWISE_MUL -> GEMM",
            _build_gemm_mul_lut_gemm_onnx(m_rows=32, d_model=256, seed=32),
        ),
    ]

    for zoo_id in (
        "l2_resnet8_cifar_int8",
        "l2_mobilenetv2_int8",
        "l3_tinyllm_int8",
        "l3_vit_patch_int8",
    ):
        art = build_or_load_real_model(zoo_id, cache_dir=cache_dir)
        workloads.append((zoo_id, "class3_mixed_onnx", art.description, art.onnx_path))

    results: list[dict[str, Any]] = []
    agg_tb_internal: Counter[str] = Counter()
    agg_tb_all: Counter[str] = Counter()
    tot_descs = 0
    tot_small_strided = 0

    for wid, wcls, wdesc, model_obj in workloads:
        rec = _profile_single_workload(wid, wcls, wdesc, model_obj, hw_cfg)
        results.append(rec)
        tot_descs += rec["tile_descriptors"]
        tot_small_strided += rec["small_strided"]["any_small_strided_count"]
        for k, v in rec["tile_blocked_roots"]["rejection_reasons_internal"].items():
            agg_tb_internal[k] += v
        for k, v in rec["tile_blocked_roots"]["rejection_reasons_all"].items():
            agg_tb_all[k] += v

    return {
        "hw_config": {
            "tile_m": hw_cfg.tile_m,
            "tile_n": hw_cfg.tile_n,
            "tile_k": hw_cfg.tile_k,
            "simd_k": hw_cfg.simd_k,
            "lanes_n": hw_cfg.lanes_n,
            "dma_bus_width": hw_cfg.dma_bus_width,
            "features": serialize_hw_config_manifest(hw_cfg)["features"],
            "onchip_arena_bytes": hw_cfg.onchip_arena_bytes,
        },
        "small_strided_rule": f"row_bytes < {SMALL_STRIDED_ROW_BYTES_THRESHOLD} and num_rows > 1 and row_stride != row_bytes",
        "summary": {
            "workload_count": len(results),
            "total_tile_descriptors": tot_descs,
            "total_small_strided_descriptors": tot_small_strided,
            "overall_small_strided_pct": round(100.0 * tot_small_strided / max(1, tot_descs), 2),
            "aggregate_tb_rejection_reasons_all": dict(sorted(agg_tb_all.items())),
            "aggregate_tb_rejection_reasons_internal": dict(sorted(agg_tb_internal.items())),
        },
        "workloads": results,
    }


# --------------------------------------------------------------------------------------------------
# Section B: Small-Tile (<2000-cycle) RTL Stall Decomposition Probe
# --------------------------------------------------------------------------------------------------

def _run_axi_rtl_stall_probe(
    *,
    case_name: str,
    cfg: HardwareConfig,
    n_tiles: int,
    k_len: int,
    read_latency: int,
    write_b_latency: int,
    cmdq_depth: int = 32,
    leading_nop_descs: int = 0,
) -> dict[str, Any]:
    """Run a strictly bounded (<2000-cycle) Migen RTL stall-decomposition probe over AXI4."""
    from migen import Module, Signal, passive, run_simulation
    from litex.soc.interconnect.axi import AXIInterface
    from litenpu.core.engine import TileEngine
    from litenpu.frontend.dma import TensorDMA

    t0 = time.perf_counter()
    tm, tn, tk, sk = int(cfg.tile_m), int(cfg.tile_n), int(cfg.tile_k), int(cfg.simd_k)
    dma_bytes = int(cfg.dma_bus_width) // 8
    total_descs = int(leading_nop_descs) + int(n_tiles)
    rng = np.random.default_rng(701 + total_descs + write_b_latency)

    mem = bytearray(0x40000)
    act_off = 0x01000
    w_off = 0x08000
    epi_off = 0x10000
    out_off = 0x14000
    ring_off = 0x20000

    x_all = rng.integers(-32, 32, size=(n_tiles, tm, k_len), dtype=np.int8)
    w_i8 = rng.integers(-16, 16, size=(tn, k_len), dtype=np.int8)
    b_i32 = rng.integers(-128, 128, size=(tn,), dtype=np.int32)
    w_packed, _, _ = pack_weights_nhwc_to_tiles(w_i8, tn, tk, sk)
    mult_arr, rsh_arr = quantize_multiplier(np.full((tn,), 0.015, dtype=np.float64))

    w_bytes = w_packed.tobytes()
    epi_bytes = b"".join(
        ChannelEpilogue(int(b_i32[c]), int(mult_arr[c]), int(rsh_arr[c])).pack() for c in range(tn)
    )
    epi_bytes += b"\x00" * (align_up(len(epi_bytes), dma_bytes) - len(epi_bytes))

    mem[act_off : act_off + x_all.nbytes] = x_all.tobytes()
    mem[w_off : w_off + len(w_bytes)] = w_bytes
    mem[epi_off : epi_off + len(epi_bytes)] = epi_bytes

    flags_w = int(hwd.pack_field_word("flags", {
        "accum_init": 1,
        "accum_out": 1,
        "per_channel": 1,
        "op_mode": int(HWOpMode.GEMM),
        "in_dtype": int(DType.INT8),
        "w_dtype": int(DType.INT8),
        "m_valid": 0,
        "out_dtype": int(DType.INT8),
        "fused_lut": 0,
        "asym_w_zp": 0,
        "modifier": 0,
        "spatial_im2col": 0,
    }))
    quant_w = int(hwd.pack_field_word("quant_cfg", {
        "out_zp": 0,
        "clamp_min": (-128) & 0xFF,
        "clamp_max": 127,
        "reuse_epi": 0,
        "sp_cache_reset": 0,
        "tile_blocked_in": 0,
        "reuse_lut": 0,
    }))
    quant_w_reuse = int(hwd.pack_field_word("quant_cfg", {
        "out_zp": 0,
        "clamp_min": (-128) & 0xFF,
        "clamp_max": 127,
        "reuse_epi": 1,
        "sp_cache_reset": 0,
        "tile_blocked_in": 0,
        "reuse_lut": 0,
    }))

    nop_raw = hwd.pack_hwd_bytes(hwd.make_nop_fence_words(irq_fence=0))
    for i in range(leading_nop_descs):
        mem[ring_off + i * 64 : ring_off + (i + 1) * 64] = nop_raw

    exp_tiles: list[np.ndarray] = []
    for t in range(n_tiles):
        acc = x_all[t].astype(np.int32) @ w_i8.astype(np.int32).T
        exp_tiles.append(requantize_int32(acc, b_i32, mult_arr, rsh_arr, zp_out=0))
        hd = HWTileDesc(
            flags=flags_w,
            in_base=act_off + t * (tm * k_len),
            weight_base=w_off,
            epi_base=epi_off,
            out_base=out_off + t * (tm * tn),
            in_row_stride=k_len,
            out_row_stride=tn,
            k_len=k_len,
            quant_cfg=quant_w if t == 0 else quant_w_reuse,
        )
        idx = leading_nop_descs + t
        mem[ring_off + idx * 64 : ring_off + (idx + 1) * 64] = hd.pack()

    class _ProbeTop(Module):
        def __init__(self) -> None:
            self.m_axi = AXIInterface(data_width=cfg.dma_bus_width, address_width=32, id_width=1)
            self.submodules.engine = TileEngine(cfg, cmdq_depth=cmdq_depth)
            self.submodules.dma = TensorDMA(
                mode="axi",
                m_axi=self.m_axi,
                data_width=cfg.dma_bus_width,
                phys_addr_bits=32,
                fifo_depth=32,
            )
            self.comb += self.dma.connect_engine(self.engine)
            # Combinational observability probes (zero RTL modification).
            self.p_wait_wr = Signal()
            self.p_compute = Signal()
            self.p_ld_rd = Signal()
            self.comb += [
                self.p_wait_wr.eq(self.engine.cp_fsm.ongoing("WAIT_WR_DONE")),
                self.p_compute.eq(
                    self.engine.cp_fsm.ongoing("COMPUTE") | self.engine.cp_fsm.ongoing("DRAIN_OUT")
                ),
                self.p_ld_rd.eq(
                    self.engine.ld_fsm.ongoing("LOAD_ACT")
                    | self.engine.ld_fsm.ongoing("LOAD_W")
                    | self.engine.ld_fsm.ongoing("LOAD_EPI")
                ),
            ]

    dut = _ProbeTop()

    @passive
    def axi_slave_model():
        """Minimal AXI4 slave memory model with configurable read & write-BVALID latencies."""
        cyc = 0
        rd_q: deque[dict[str, Any]] = deque()
        aw_q: deque[dict[str, Any]] = deque()
        w_active: dict[str, Any] | None = None
        b_q: deque[dict[str, Any]] = deque()
        r_active: dict[str, Any] | None = None

        while True:
            ar_ready = 1 if len(rd_q) < 16 else 0
            aw_ready = 1 if len(aw_q) < 16 else 0
            w_ready = 1 if (w_active is not None or len(aw_q) > 0) else 0
            yield dut.m_axi.ar.ready.eq(ar_ready)
            yield dut.m_axi.aw.ready.eq(aw_ready)
            yield dut.m_axi.w.ready.eq(w_ready)

            if r_active is None and rd_q and rd_q[0]["ready_cyc"] <= cyc:
                r_active = rd_q.popleft()
            if r_active is not None:
                addr = r_active["addr"] + r_active["beat"] * dma_bytes
                word = int.from_bytes(mem[addr : addr + dma_bytes], "little")
                is_last = 1 if r_active["beat"] == r_active["len"] else 0
                yield dut.m_axi.r.valid.eq(1)
                yield dut.m_axi.r.data.eq(word)
                yield dut.m_axi.r.last.eq(is_last)
                yield dut.m_axi.r.resp.eq(0)
                yield dut.m_axi.r.id.eq(r_active["id"])
            else:
                yield dut.m_axi.r.valid.eq(0)
                yield dut.m_axi.r.last.eq(0)

            if b_q and b_q[0]["ready_cyc"] <= cyc:
                yield dut.m_axi.b.valid.eq(1)
                yield dut.m_axi.b.resp.eq(0)
                yield dut.m_axi.b.id.eq(b_q[0]["id"])
            else:
                yield dut.m_axi.b.valid.eq(0)

            yield

            if ar_ready and int((yield dut.m_axi.ar.valid)):
                rd_q.append({
                    "addr": int((yield dut.m_axi.ar.addr)),
                    "len": int((yield dut.m_axi.ar.len)),
                    "id": int((yield dut.m_axi.ar.id)),
                    "beat": 0,
                    "ready_cyc": cyc + read_latency,
                })

            if r_active is not None and int((yield dut.m_axi.r.ready)):
                if r_active["beat"] == r_active["len"]:
                    r_active = None
                else:
                    r_active["beat"] += 1

            if aw_ready and int((yield dut.m_axi.aw.valid)):
                aw_q.append({
                    "addr": int((yield dut.m_axi.aw.addr)),
                    "len": int((yield dut.m_axi.aw.len)),
                    "id": int((yield dut.m_axi.aw.id)),
                    "beat": 0,
                })

            if w_ready and int((yield dut.m_axi.w.valid)):
                if w_active is None:
                    w_active = aw_q.popleft()
                addr = w_active["addr"] + w_active["beat"] * dma_bytes
                wdata = int((yield dut.m_axi.w.data)).to_bytes(dma_bytes, "little")
                wstrb = int((yield dut.m_axi.w.strb))
                for b_i in range(dma_bytes):
                    if (wstrb >> b_i) & 1:
                        mem[addr + b_i] = wdata[b_i]
                w_last = int((yield dut.m_axi.w.last))
                w_active["beat"] += 1
                if w_last:
                    b_q.append({
                        "id": w_active["id"],
                        "ready_cyc": cyc + write_b_latency,
                    })
                    w_active = None

            if b_q and b_q[0]["ready_cyc"] <= cyc and int((yield dut.m_axi.b.ready)):
                b_q.popleft()

            cyc += 1

    # Cycle-by-cycle stall decomposition monitor.
    counters = {
        "total_cmdq_cycles": 0,
        "cmd_ring_fetch_cycles": 0,
        "cmd_ring_initial_fetch_cycles": 0,
        "cmd_ring_boundary_refill_cycles": 0,
        "cmd_ring_fetch_episodes": 0,
        "wait_wr_done_cycles": 0,
        "wait_wr_done_b_pending_cycles": 0,
        "act_w_epi_rd_wait_cycles": 0,
        "act_w_epi_rd_transfer_cycles": 0,
        "compute_drain_active_cycles": 0,
        "inter_tile_dispatch_cycles": 0,
        "other_cycles": 0,
    }
    has_kpf = hasattr(dut.engine, "k_prefetch")

    @passive
    def stall_monitor():
        prev_fetch = 0
        seen_any_desc_done = False
        while True:
            qb = int((yield dut.engine.cmd_ring.busy))
            if qb:
                counters["total_cmdq_cycles"] += 1
                qf = int((yield dut.engine.cmd_ring.fetching))
                rptr = int((yield dut.engine.cmd_ring.rptr))
                if rptr > 0:
                    seen_any_desc_done = True
                if qf and not prev_fetch:
                    counters["cmd_ring_fetch_episodes"] += 1
                prev_fetch = qf

                in_wait_wr = int((yield dut.p_wait_wr))
                in_compute = int((yield dut.p_compute))
                in_ld_rd = int((yield dut.p_ld_rd))
                eng_busy = int((yield dut.engine.status.fields.busy))
                rd_valid = int((yield dut.engine.rd_data.valid))
                b_pend = int((yield dut.dma.backend.b_pending))
                kpf_wait = int((yield dut.engine.k_prefetch.rd_wait)) if has_kpf else 0

                if qf:
                    counters["cmd_ring_fetch_cycles"] += 1
                    if seen_any_desc_done:
                        counters["cmd_ring_boundary_refill_cycles"] += 1
                    else:
                        counters["cmd_ring_initial_fetch_cycles"] += 1
                elif in_wait_wr:
                    counters["wait_wr_done_cycles"] += 1
                    if b_pend > 0:
                        counters["wait_wr_done_b_pending_cycles"] += 1
                elif in_compute:
                    counters["compute_drain_active_cycles"] += 1
                elif in_ld_rd or kpf_wait:
                    if not rd_valid:
                        counters["act_w_epi_rd_wait_cycles"] += 1
                    else:
                        counters["act_w_epi_rd_transfer_cycles"] += 1
                elif not eng_busy:
                    counters["inter_tile_dispatch_cycles"] += 1
                else:
                    counters["other_cycles"] += 1
            else:
                prev_fetch = 0
            yield

    sim_meta: dict[str, Any] = {}

    def tb():
        yield dut.engine.cmdq_ring_base_i.eq(ring_off)
        yield dut.engine.cmdq_ring_order_i.eq(10)
        yield dut.engine.cmdq_wptr_i.eq(total_descs)
        yield
        yield

        sim_cyc = 0
        while sim_cyc < RTL_SIM_CYCLE_CAP:
            rptr = int((yield dut.engine.cmd_ring.rptr))
            qb = int((yield dut.engine.cmd_ring.busy))
            err = int((yield dut.engine.cmd_ring.err))
            if err:
                sim_meta["error"] = f"cmd_ring_err_at_rptr_{rptr}"
                break
            if rptr == total_descs and not qb:
                break
            yield
            sim_cyc += 1

        sim_meta["sim_cycles"] = sim_cyc
        sim_meta["timed_out"] = sim_cyc >= RTL_SIM_CYCLE_CAP
        sim_meta["hw_batch_cycles"] = int((yield dut.engine.cmd_ring.batch_cycles))
        sim_meta["hw_batch_stall_cycles"] = int((yield dut.engine.cmd_ring.batch_stall_cycles))
        sim_meta["rptr_final"] = int((yield dut.engine.cmd_ring.rptr))

    run_simulation(dut, [tb(), axi_slave_model(), stall_monitor()])
    wall_s = round(time.perf_counter() - t0, 3)

    # Verify 0-ULP output match across all simulated tiles.
    max_abs_err = 0
    for t in range(n_tiles):
        got_t = np.frombuffer(
            mem[out_off + t * (tm * tn) : out_off + (t + 1) * (tm * tn)], dtype=np.int8
        ).reshape(tm, tn)
        diff = int(np.max(np.abs(got_t.astype(np.int32) - exp_tiles[t].astype(np.int32))))
        max_abs_err = max(max_abs_err, diff)

    tot = max(1, counters["total_cmdq_cycles"])
    hw_cyc = max(1, int(sim_meta.get("hw_batch_cycles", 0)))
    hw_stall = int(sim_meta.get("hw_batch_stall_cycles", 0))

    return {
        "case_name": case_name,
        "geometry": f"{tm}x{tn}x{tk} (simd_k={sk}, lanes_n={cfg.lanes_n}, bus={cfg.dma_bus_width}b)",
        "total_descs": total_descs,
        "leading_nop_descs": leading_nop_descs,
        "n_tiles": n_tiles,
        "k_len": k_len,
        "cmdq_depth": cmdq_depth,
        "axi_read_latency": read_latency,
        "axi_write_b_latency": write_b_latency,
        "wall_s": wall_s,
        "sim_cycles": sim_meta.get("sim_cycles", 0),
        "timed_out": bool(sim_meta.get("timed_out", False)),
        "zero_ulp_pass": (max_abs_err == 0) and (not sim_meta.get("timed_out", False)) and ("error" not in sim_meta),
        "max_abs_err": max_abs_err,
        "hw_batch_cycles": int(sim_meta.get("hw_batch_cycles", 0)),
        "hw_batch_stall_cycles": hw_stall,
        "hw_stall_pct": round(100.0 * hw_stall / hw_cyc, 2),
        "cycles": counters,
        "shares_pct": {
            "act_w_epi_rd_wait_pct": round(100.0 * counters["act_w_epi_rd_wait_cycles"] / tot, 2),
            "act_w_epi_rd_transfer_pct": round(100.0 * counters["act_w_epi_rd_transfer_cycles"] / tot, 2),
            "wait_wr_done_pct": round(100.0 * counters["wait_wr_done_cycles"] / tot, 2),
            "cmd_ring_fetch_total_pct": round(100.0 * counters["cmd_ring_fetch_cycles"] / tot, 2),
            "cmd_ring_boundary_refill_pct": round(100.0 * counters["cmd_ring_boundary_refill_cycles"] / tot, 2),
            "compute_drain_active_pct": round(100.0 * counters["compute_drain_active_cycles"] / tot, 2),
            "inter_tile_dispatch_pct": round(100.0 * counters["inter_tile_dispatch_cycles"] / tot, 2),
        },
    }


def _run_cmdring_boundary_probe(
    *,
    case_name: str = "cmdring_36desc_boundary_fetch",
    total_descs: int = 36,
    cmdq_depth: int = 32,
    dma_bus_width: int = 256,
    read_latency: int = 12,
    tile_exec_cycles: int = 20,
) -> dict[str, Any]:
    """Run a fast (<2s) real `CommandRing` + `TensorDMAAXI` >32-descriptor boundary fetch probe."""
    from migen import Module, Signal, passive, run_simulation
    from litex.soc.interconnect.axi import AXIInterface
    from litenpu.core.cmd_ring import CommandRing
    from litenpu.frontend.dma import TensorDMA

    t0 = time.perf_counter()
    dma_bytes = dma_bus_width // 8
    mem = bytearray(0x10000)
    ring_off = 0x1000

    # Populate 36 valid TILE descriptors in circular ring memory.
    base_tile = HWTileDesc(
        flags=int(hwd.pack_field_word("flags", {
            "accum_init": 1, "accum_out": 1, "per_channel": 1, "op_mode": int(HWOpMode.GEMM),
        })),
        k_len=32,
        in_row_stride=32,
        out_row_stride=32,
    ).pack()
    for i in range(total_descs):
        mem[ring_off + i * 64 : ring_off + (i + 1) * 64] = base_tile

    class _CmdRingTop(Module):
        def __init__(self) -> None:
            self.m_axi = AXIInterface(data_width=dma_bus_width, address_width=32, id_width=1)
            self.submodules.cmd_ring = CommandRing(
                dma_bus_width=dma_bus_width,
                ring_depth=cmdq_depth,
                phys_addr_width=32,
            )
            self.submodules.dma = TensorDMA(
                mode="axi",
                m_axi=self.m_axi,
                data_width=dma_bus_width,
                phys_addr_bits=32,
                fifo_depth=32,
            )
            self.comb += [
                self.cmd_ring.rd_cmd.connect(self.dma.rd_cmd),
                self.dma.rd_data.connect(self.cmd_ring.rd_data),
                self.cmd_ring.dma_draining.eq(self.dma.draining),
                self.cmd_ring.dma_err_in.eq(self.dma.dma_err),
                self.cmd_ring.wr_done.eq(1),
            ]
            # Stub tile busy timer modelling a fixed-latency TileEngine execution per descriptor.
            self.tile_rem = Signal(16)
            self.comb += self.cmd_ring.engine_busy.eq(self.tile_rem != 0)
            self.sync += [
                If(self.cmd_ring.tile_start,
                    self.tile_rem.eq(tile_exec_cycles),
                ).Elif(self.tile_rem != 0,
                    self.tile_rem.eq(self.tile_rem - 1),
                )
            ]

    from migen import If  # local import to keep module top lightweight
    dut = _CmdRingTop()

    @passive
    def axi_rd_slave():
        cyc = 0
        rd_q: deque[dict[str, Any]] = deque()
        r_active: dict[str, Any] | None = None
        while True:
            ar_ready = 1 if len(rd_q) < 16 else 0
            yield dut.m_axi.ar.ready.eq(ar_ready)
            yield dut.m_axi.aw.ready.eq(1)
            yield dut.m_axi.w.ready.eq(1)
            yield dut.m_axi.b.valid.eq(0)

            if r_active is None and rd_q and rd_q[0]["ready_cyc"] <= cyc:
                r_active = rd_q.popleft()
            if r_active is not None:
                addr = r_active["addr"] + r_active["beat"] * dma_bytes
                word = int.from_bytes(mem[addr : addr + dma_bytes], "little")
                yield dut.m_axi.r.valid.eq(1)
                yield dut.m_axi.r.data.eq(word)
                yield dut.m_axi.r.last.eq(1 if r_active["beat"] == r_active["len"] else 0)
                yield dut.m_axi.r.resp.eq(0)
                yield dut.m_axi.r.id.eq(r_active["id"])
            else:
                yield dut.m_axi.r.valid.eq(0)
                yield dut.m_axi.r.last.eq(0)

            yield

            if ar_ready and int((yield dut.m_axi.ar.valid)):
                rd_q.append({
                    "addr": int((yield dut.m_axi.ar.addr)),
                    "len": int((yield dut.m_axi.ar.len)),
                    "id": int((yield dut.m_axi.ar.id)),
                    "beat": 0,
                    "ready_cyc": cyc + read_latency,
                })
            if r_active is not None and int((yield dut.m_axi.r.ready)):
                if r_active["beat"] == r_active["len"]:
                    r_active = None
                else:
                    r_active["beat"] += 1
            cyc += 1

    counters = {
        "total_cmdq_cycles": 0,
        "cmd_ring_fetch_cycles": 0,
        "cmd_ring_initial_fetch_cycles": 0,
        "cmd_ring_boundary_refill_cycles": 0,
        "cmd_ring_fetch_episodes": 0,
        "wait_wr_done_cycles": 0,
        "wait_wr_done_b_pending_cycles": 0,
        "act_w_epi_rd_wait_cycles": 0,
        "act_w_epi_rd_transfer_cycles": 0,
        "compute_drain_active_cycles": 0,
        "inter_tile_dispatch_cycles": 0,
        "other_cycles": 0,
    }

    @passive
    def monitor():
        prev_fetch = 0
        seen_done = False
        while True:
            if int((yield dut.cmd_ring.busy)):
                counters["total_cmdq_cycles"] += 1
                qf = int((yield dut.cmd_ring.fetching))
                rptr = int((yield dut.cmd_ring.rptr))
                if rptr > 0:
                    seen_done = True
                if qf and not prev_fetch:
                    counters["cmd_ring_fetch_episodes"] += 1
                prev_fetch = qf
                if qf:
                    counters["cmd_ring_fetch_cycles"] += 1
                    if seen_done:
                        counters["cmd_ring_boundary_refill_cycles"] += 1
                    else:
                        counters["cmd_ring_initial_fetch_cycles"] += 1
                elif int((yield dut.cmd_ring.engine_busy)):
                    counters["compute_drain_active_cycles"] += 1
                else:
                    counters["inter_tile_dispatch_cycles"] += 1
            else:
                prev_fetch = 0
            yield

    sim_meta: dict[str, Any] = {}

    def tb():
        yield dut.cmd_ring.ring_base.eq(ring_off)
        yield dut.cmd_ring.ring_order.eq(10)
        yield dut.cmd_ring.wptr.eq(total_descs)
        yield
        yield
        sim_cyc = 0
        while sim_cyc < RTL_SIM_CYCLE_CAP:
            rptr = int((yield dut.cmd_ring.rptr))
            qb = int((yield dut.cmd_ring.busy))
            if int((yield dut.cmd_ring.err)):
                sim_meta["error"] = f"cmd_ring_err_at_rptr_{rptr}"
                break
            if rptr == total_descs and not qb:
                break
            yield
            sim_cyc += 1
        sim_meta["sim_cycles"] = sim_cyc
        sim_meta["timed_out"] = sim_cyc >= RTL_SIM_CYCLE_CAP
        sim_meta["hw_batch_cycles"] = int((yield dut.cmd_ring.batch_cycles))
        sim_meta["hw_batch_stall_cycles"] = int((yield dut.cmd_ring.batch_stall_cycles))

    run_simulation(dut, [tb(), axi_rd_slave(), monitor()])
    wall_s = round(time.perf_counter() - t0, 3)
    tot = max(1, counters["total_cmdq_cycles"])
    hw_cyc = max(1, int(sim_meta.get("hw_batch_cycles", 0)))
    hw_stall = int(sim_meta.get("hw_batch_stall_cycles", 0))

    return {
        "case_name": case_name,
        "geometry": f"CommandRing(depth={cmdq_depth}, bus={dma_bus_width}b, stub_tile={tile_exec_cycles}cyc)",
        "total_descs": total_descs,
        "leading_nop_descs": 0,
        "n_tiles": total_descs,
        "k_len": 32,
        "cmdq_depth": cmdq_depth,
        "axi_read_latency": read_latency,
        "axi_write_b_latency": 0,
        "wall_s": wall_s,
        "sim_cycles": sim_meta.get("sim_cycles", 0),
        "timed_out": bool(sim_meta.get("timed_out", False)),
        "zero_ulp_pass": (not sim_meta.get("timed_out", False)) and ("error" not in sim_meta),
        "max_abs_err": 0,
        "hw_batch_cycles": int(sim_meta.get("hw_batch_cycles", 0)),
        "hw_batch_stall_cycles": hw_stall,
        "hw_stall_pct": round(100.0 * hw_stall / hw_cyc, 2),
        "cycles": counters,
        "shares_pct": {
            "act_w_epi_rd_wait_pct": 0.0,
            "act_w_epi_rd_transfer_pct": 0.0,
            "wait_wr_done_pct": 0.0,
            "cmd_ring_fetch_total_pct": round(100.0 * counters["cmd_ring_fetch_cycles"] / tot, 2),
            "cmd_ring_boundary_refill_pct": round(100.0 * counters["cmd_ring_boundary_refill_cycles"] / tot, 2),
            "compute_drain_active_pct": round(100.0 * counters["compute_drain_active_cycles"] / tot, 2),
            "inter_tile_dispatch_pct": round(100.0 * counters["inter_tile_dispatch_cycles"] / tot, 2),
        },
    }


def run_rtl_stall_probes() -> dict[str, Any]:
    """Run strictly bounded (<2000-cycle) RTL stall decomposition probes."""
    t0 = time.perf_counter()
    cfg = HardwareConfig(
        tile_m=1, tile_n=16, tile_k=16, simd_k=8, lanes_n=2, dma_bus_width=128,
        features=HWFeature.CORE_BASE, cmdq_fifo_depth=32,
    )
    cases = [
        _run_axi_rtl_stall_probe(
            case_name="gemm_2tile_bvalid20",
            cfg=cfg,
            n_tiles=2,
            k_len=16,
            read_latency=12,
            write_b_latency=20,
            cmdq_depth=32,
        ),
        _run_axi_rtl_stall_probe(
            case_name="gemm_2tile_bvalid35",
            cfg=cfg,
            n_tiles=2,
            k_len=16,
            read_latency=12,
            write_b_latency=35,
            cmdq_depth=32,
        ),
        _run_cmdring_boundary_probe(
            case_name="cmdring_36desc_boundary_fetch",
            total_descs=36,
            cmdq_depth=32,
            dma_bus_width=256,
            read_latency=12,
            tile_exec_cycles=20,
        ),
    ]
    return {
        "cycle_cap": RTL_SIM_CYCLE_CAP,
        "total_wall_s": round(time.perf_counter() - t0, 3),
        "all_zero_ulp_pass": all(c["zero_ulp_pass"] for c in cases),
        "cases": cases,
    }


# --------------------------------------------------------------------------------------------------
# Section C: Live FPGA Device Inspection & Baseline Summaries
# --------------------------------------------------------------------------------------------------

def _find_diag_binary(build_root: Path, explicit: Path | None) -> Path | None:
    if explicit is not None and explicit.is_file():
        return explicit
    candidates = [
        build_root / "demo_pcie_mig_xcku5p_16_2_FULL_220M" / "litenpu_diag",
        build_root / "driver_prod" / "litenpu_diag",
        build_root / "driver" / "litenpu_diag",
    ]
    for c in candidates:
        if c.is_file():
            return c
    for found in sorted(build_root.glob("**/litenpu_diag")):
        if found.is_file() and os.access(found, os.X_OK):
            return found
    return None


def _inspect_live_device(build_root: Path, explicit_diag: Path | None) -> dict[str, Any]:
    """Run `litenpu_diag` and parse structured live `npu://` device metadata."""
    diag_bin = _find_diag_binary(build_root, explicit_diag)
    if diag_bin is None:
        return {"available": False, "reason": "litenpu_diag binary not found under build dir"}
    try:
        proc = subprocess.run(
            [str(diag_bin)],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except Exception as exc:
        return {"available": False, "diag_bin": _rel_display_path(diag_bin), "reason": str(exc)}

    out = proc.stdout or ""
    parsed: dict[str, Any] = {
        "available": proc.returncode == 0,
        "diag_bin": _rel_display_path(diag_bin),
        "returncode": proc.returncode,
    }
    for line in out.splitlines():
        if line.startswith("[DIAG] DEVICE:"):
            parsed["device_line"] = line
            for key in ("uri", "name", "cores", "abi", "npu_clk_hz", "sys_clk_hz"):
                m = re.search(rf"\b{key}=([^\s]+)", line)
                if m:
                    parsed[key] = m.group(1)
        elif line.startswith("[DIAG] MEMORY:"):
            parsed["memory_line"] = line
            m = re.search(r"mem_total_bytes=(\d+)", line)
            if m:
                parsed["mem_total_bytes"] = int(m.group(1))
        elif line.startswith("[DIAG] DATAPATH:"):
            parsed["datapath_line"] = line
            m = re.search(r"onchip_total_bytes=(\d+)", line)
            if m:
                parsed["onchip_total_bytes"] = int(m.group(1))
            m = re.search(r"tile=([^\s]+)", line)
            if m:
                parsed["tile_shape"] = m.group(1)
        elif line.startswith("[DIAG] FEATURES:"):
            parsed["features_line"] = line
            m = re.search(r"all=(0x[0-9a-fA-F]+)\s+\[([^\]]+)\]", line)
            if m:
                parsed["feature_mask_hex"] = m.group(1)
                parsed["features"] = m.group(2).split()
        elif line.startswith("[DIAG] STATS:"):
            parsed["stats_line"] = line
            for key in ("submitted", "completed", "failed", "watchdog_resets", "hw_cycles", "stall_cycles"):
                m = re.search(rf"\b{key}=(\d+)", line)
                if m:
                    parsed[f"stats_{key}"] = int(m.group(1))
        elif line.startswith("[MEMTEST]"):
            parsed["memtest_line"] = line
    return parsed


def _summarize_llamacpp_saved(results_json: Path, gguf_dir: Path | None) -> dict[str, Any]:
    """Summarize existing `final_post_r2_results.json` llama.cpp FPGA baseline."""
    if not results_json.is_file():
        return {"available": False, "path": _rel_display_path(results_json)}
    data = json.loads(results_json.read_text(encoding="utf-8"))
    bench_map = data.get("step2_llama_bench", {})
    rows: list[dict[str, Any]] = []
    for tag, entry in bench_map.items():
        if not isinstance(entry, dict):
            continue
        cmd = entry.get("cmd", [])
        model_ref = _sanitize_external_model_ref(cmd[2], gguf_dir) if len(cmd) > 2 else ""
        rows.append({
            "tag": tag,
            "model_ref": model_ref,
            "pp512_tok_s": entry.get("pp512_ts"),
            "tg64_tok_s": entry.get("tg64_ts"),
            "stall_ratio0_pct": round(100.0 * float(entry.get("stall_ratio0", 0.0)), 2),
            "stall_ratio1_pct": round(100.0 * float(entry.get("stall_ratio1", 0.0)), 2),
            "h2c_mb": entry.get("h2c_mb"),
            "c2h_mb": entry.get("c2h_mb"),
            "failed_jobs": entry.get("failed_jobs", 0),
            "completed_jobs": entry.get("completed_jobs", 0),
        })
    return {
        "available": True,
        "source_json": _rel_display_path(results_json),
        "timestamp_utc": data.get("timestamp_utc"),
        "hardware": data.get("hardware", {}),
        "models": rows,
    }


def _discover_gguf_models(gguf_dir: Path | None, build_root: Path) -> list[Path]:
    """Locate local GGUF models via `--gguf-dir`, `$LITENPU_GGUF_DIR`, or build dir."""
    roots: list[Path] = []
    if gguf_dir is not None and gguf_dir.is_dir():
        roots.append(gguf_dir)
    env_dir = os.environ.get("LITENPU_GGUF_DIR", "").strip()
    if env_dir:
        p = Path(env_dir)
        if p.is_dir() and p not in roots:
            roots.append(p)
    for rel in ("llamacpp_gguf", "llm_models", "models"):
        cand = build_root / rel
        if cand.is_dir() and cand not in roots:
            roots.append(cand)
    found: list[Path] = []
    seen: set[str] = set()
    for root in roots:
        for f in sorted(root.glob("*.gguf")):
            key = f.name.lower()
            if key not in seen:
                seen.add(key)
                found.append(f)
    return found


def _run_live_llama_bench_sanity(
    *,
    build_root: Path,
    gguf_dir: Path | None,
    model_patterns: list[str],
    reps: int = 1,
) -> dict[str, Any]:
    """Run a quick live `llama-bench` sanity verification on 1–2 local GGUF models."""
    ll_dir = _REPO_ROOT / "software" / "llamacpp"
    if str(ll_dir) not in sys.path:
        sys.path.insert(0, str(ll_dir))
    try:
        import launcher  # type: ignore
    except Exception as exc:
        return {"ran": False, "reason": f"failed to import software/llamacpp/launcher.py: {exc}"}

    try:
        art = launcher.discover_artifacts()
    except Exception as exc:
        return {"ran": False, "reason": f"discover_artifacts failed: {exc}"}

    llama_bench_bin = art.llama_bin_dir / "llama-bench" if art.llama_bin_dir else None
    if llama_bench_bin is None or not llama_bench_bin.is_file():
        cand = build_root / "llama.cpp" / "build" / "bin" / "llama-bench"
        llama_bench_bin = cand if cand.is_file() else None
    if llama_bench_bin is None:
        return {"ran": False, "reason": "llama-bench binary not found"}

    ggufs = _discover_gguf_models(gguf_dir, build_root)
    if not ggufs:
        return {
            "ran": False,
            "reason": "no GGUF models found (pass --gguf-dir or set LITENPU_GGUF_DIR)",
        }

    selected: list[Path] = []
    for pat in model_patterns:
        pat_l = pat.lower()
        for g in ggufs:
            if pat_l in g.name.lower() and g not in selected:
                selected.append(g)
                break
    if not selected:
        selected = ggufs[:2]

    lib = launcher._load_monitor_library(art.driver_so)
    if lib is None:
        return {"ran": False, "reason": "failed to load litenpu monitor library"}

    def _query_npu() -> dict[str, int]:
        h = ctypes.c_void_p()
        rc = lib.litenpu_monitor_open(b"npu://0", ctypes.byref(h))
        if rc != 0:
            raise RuntimeError(f"litenpu_monitor_open rc={rc}")
        snap = launcher.LitenpuMonitorSnapshot()
        rc = lib.litenpu_monitor_query(h, ctypes.byref(snap))
        lib.litenpu_monitor_close(h)
        if rc != 0:
            raise RuntimeError(f"litenpu_monitor_query rc={rc}")
        return {
            "h2c_bytes": int(snap.h2c_bytes),
            "c2h_bytes": int(snap.c2h_bytes),
            "completed_jobs": int(snap.completed_jobs),
            "failed_jobs": int(snap.failed_jobs),
            "watchdog_resets": int(snap.watchdog_resets),
            "busy0": int(snap.cores[0].busy_cycles),
            "stall0": int(snap.cores[0].stall_cycles),
            "busy1": int(snap.cores[1].busy_cycles),
            "stall1": int(snap.cores[1].stall_cycles),
        }

    # Build runtime env matching software/llamacpp/launcher.py (`GGML_BACKEND_PATH` = plugin .so).
    env = os.environ.copy()
    ld_entries = [p for p in (art.driver_so.parent if art.driver_so else None, art.plugin_so.parent if art.plugin_so else None, art.llama_bin_dir) if p is not None]
    env["LD_LIBRARY_PATH"] = launcher._merge_ld_library_path(ld_entries, env.get("LD_LIBRARY_PATH"))
    if art.plugin_so is not None:
        env["GGML_BACKEND_PATH"] = str(art.plugin_so)
    env["LITENPU_HW_URI"] = "npu://0"

    runs: list[dict[str, Any]] = []
    for gpath in selected:
        before = _query_npu()
        cmd = [
            str(llama_bench_bin),
            "-m", str(gpath),
            "-ngl", "99",
            "-nkvo", "1",
            "-p", "512",
            "-n", "64",
            "-r", str(reps),
            "-o", "json",
        ]
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=180, check=False)
        wall_s = round(time.perf_counter() - t0, 3)
        after = _query_npu()

        b0 = after["busy0"] - before["busy0"]
        s0 = after["stall0"] - before["stall0"]
        b1 = after["busy1"] - before["busy1"]
        s1 = after["stall1"] - before["stall1"]

        pp512_ts = None
        tg64_ts = None
        backends_str = ""
        if proc.returncode == 0 and proc.stdout.strip():
            try:
                jrows = json.loads(proc.stdout)
                for r in jrows:
                    if not backends_str and r.get("backends"):
                        backends_str = str(r.get("backends"))
                    if int(r.get("n_prompt", 0)) == 512 and int(r.get("n_gen", 0)) == 0:
                        pp512_ts = round(float(r.get("avg_ts", 0.0)), 2)
                    elif int(r.get("n_prompt", 0)) == 0 and int(r.get("n_gen", 0)) == 64:
                        tg64_ts = round(float(r.get("avg_ts", 0.0)), 2)
            except json.JSONDecodeError:
                pass

        runs.append({
            "model_name": gpath.name,
            "model_ref": _sanitize_external_model_ref(str(gpath), gguf_dir),
            "backends": backends_str,
            "rc": proc.returncode,
            "wall_s": wall_s,
            "reps": reps,
            "pp512_tok_s": pp512_ts,
            "tg64_tok_s": tg64_ts,
            "stall_ratio0_pct": round(100.0 * s0 / b0, 2) if b0 > 0 else 0.0,
            "stall_ratio1_pct": round(100.0 * s1 / b1, 2) if b1 > 0 else 0.0,
            "h2c_mb": round((after["h2c_bytes"] - before["h2c_bytes"]) / 1e6, 2),
            "c2h_mb": round((after["c2h_bytes"] - before["c2h_bytes"]) / 1e6, 2),
            "completed_jobs": after["completed_jobs"] - before["completed_jobs"],
            "failed_jobs": after["failed_jobs"] - before["failed_jobs"],
            "watchdog_resets": after["watchdog_resets"] - before["watchdog_resets"],
        })

    return {
        "ran": True,
        "llama_bench_bin": _rel_display_path(llama_bench_bin),
        "runs": runs,
    }


def _summarize_onnx_llm_baseline(results_json: Path, llm_models_dir: Path) -> dict[str, Any]:
    """Summarize `onnx-llm` cross-island count, H2C/C2H, and prefill/decode tok/s."""
    if not results_json.is_file():
        return {"available": False, "path": _rel_display_path(results_json)}
    data = json.loads(results_json.read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []
    for entry in data.get("results", []):
        bundle = entry.get("bundle", {})
        bundle_dir_rel = str(bundle.get("bundle_dir", ""))
        bdir = _REPO_ROOT / bundle_dir_rel if bundle_dir_rel else None
        if bdir is not None and not bdir.is_dir():
            bdir = llm_models_dir / Path(bundle_dir_rel).name

        sharded_islands = None
        pkg_file_count = None
        if bdir is not None and (bdir / "llm_manifest.json").is_file():
            mf = json.loads((bdir / "llm_manifest.json").read_text(encoding="utf-8"))
            sharded_islands = mf.get("sharded_islands")
            if (bdir / "pkgs").is_dir():
                pkg_file_count = len(list((bdir / "pkgs").glob("*.pkg.bin")))

        hs = entry.get("health_start", {}).get("hw_telemetry", {})
        he = entry.get("health_end", {}).get("hw_telemetry", {})
        dh2c_mb = round((he["h2c_bytes"] - hs["h2c_bytes"]) / 1e6, 2) if ("h2c_bytes" in hs and "h2c_bytes" in he) else None
        dc2h_mb = round((he["c2h_bytes"] - hs["c2h_bytes"]) / 1e6, 2) if ("c2h_bytes" in hs and "c2h_bytes" in he) else None
        d_hw_cyc = (he.get("total_hw_cycles", 0) - hs.get("total_hw_cycles", 0)) if (hs and he) else 0
        d_st_cyc = (he.get("total_stall_cycles", 0) - hs.get("total_stall_cycles", 0)) if (hs and he) else 0
        stall_pct = round(100.0 * d_st_cyc / d_hw_cyc, 2) if d_hw_cyc > 0 else None

        pf_rows = entry.get("prefill", {}).get("rows", [])
        dc_rows = entry.get("decode", {}).get("rows", [])
        pf_map = {f"p{r.get('target')}": round(float(r.get("effective_tok_per_s", 0.0)), 2) for r in pf_rows}
        dc_map = {f"t{r.get('max_tokens')}": round(float(r.get("effective_e2e_tok_per_s", 0.0)), 2) for r in dc_rows}

        rows.append({
            "model": entry.get("model"),
            "architecture": bundle.get("architecture"),
            "num_layers": bundle.get("llm_config", {}).get("num_hidden_layers"),
            "cross_island_count": sharded_islands,
            "pkg_file_count": pkg_file_count,
            "total_hw_steps": bundle.get("total_hw_steps"),
            "total_cpu_fallback_steps": bundle.get("total_cpu_fallback_steps"),
            "max_onchip_arena_used_bytes": bundle.get("max_onchip_arena_used_bytes"),
            "suite_delta_h2c_mb": dh2c_mb,
            "suite_delta_c2h_mb": dc2h_mb,
            "suite_stall_pct": stall_pct,
            "prefill_tok_s": pf_map,
            "decode_tok_s": dc_map,
        })
    return {
        "available": True,
        "source_json": _rel_display_path(results_json),
        "generated": data.get("generated"),
        "models": rows,
    }


def _run_live_onnx_hw_baseline(
    *,
    build_root: Path,
    full_hw_dir: Path,
    out_dir: Path,
    cache_dir: Path,
    model_ids: list[str],
    live_device: dict[str, Any],
    reload_full_bitstream: bool,
    restore_bitstream: Path | None,
    bdf: str | None = None,
    cable: str | None = None,
) -> dict[str, Any]:
    """Optionally run live `bench/run_hw_test.py` + `litenpu_demo` ONNX baseline on `FULL` bitstream."""
    full_bit = full_hw_dir / "fpga.bit"
    result: dict[str, Any] = {
        "full_hw_dir": _rel_display_path(full_hw_dir),
        "full_bitstream_exists": full_bit.is_file(),
        "reloaded_to_full": False,
        "restored_bitstream": None,
        "runs": [],
    }
    if not full_bit.is_file():
        result["note"] = "FULL bitstream directory not found; skipped live ONNX run_hw_test."
        return result

    live_feats = set(live_device.get("features", []))
    has_full_loaded = {"CORE_BASE", "POINTWISE", "SPATIAL2D", "TRANSFORMER", "LOWBIT"}.issubset(live_feats)

    reload_script = _REPO_ROOT / "deploy" / "pcie_reload.sh"

    def _reload_cmd(bit_path: Path) -> list[str]:
        c = ["bash", str(reload_script), "--bitstream", str(bit_path)]
        if bdf:
            c.extend(["--bdf", str(bdf)])
        if cable:
            c.extend(["--cable", str(cable)])
        return c

    if not has_full_loaded and not reload_full_bitstream:
        result["note"] = (
            f"Currently loaded bitstream features={sorted(live_feats)} (not FULL); "
            "pass --reload-full-bitstream (and --bdf if multiple endpoints) to switch via "
            "deploy/pcie_reload.sh and benchmark live ONNX zoo models."
        )
        return result

    if not has_full_loaded and reload_full_bitstream:
        t0 = time.perf_counter()
        proc = subprocess.run(
            _reload_cmd(full_bit),
            capture_output=True,
            text=True,
            timeout=90,
            check=False,
        )
        result["reload_to_full_rc"] = proc.returncode
        result["reload_to_full_s"] = round(time.perf_counter() - t0, 2)
        if proc.returncode != 0:
            result["note"] = f"pcie_reload.sh to FULL failed rc={proc.returncode}: {(proc.stderr or proc.stdout)[-400:]}"
            return result
        result["reloaded_to_full"] = True

    demo_bin_cands = [
        full_hw_dir / "litenpu_demo",
        build_root / "driver_prod" / "litenpu_demo",
    ]
    demo_bin = next((p for p in demo_bin_cands if p.is_file() and os.access(p, os.X_OK)), None)

    try:
        for mid in model_ids:
            art = build_or_load_real_model(mid, cache_dir=cache_dir)
            work_sub = out_dir / f"live_onnx_{mid}"
            work_sub.mkdir(parents=True, exist_ok=True)
            out_json = work_sub / "hw_test_result.json"
            cmd = [
                sys.executable,
                str(_REPO_ROOT / "bench" / "run_hw_test.py"),
                "--onnx", str(art.onnx_path),
                "--hw-dir", str(full_hw_dir),
                "--work-dir", str(work_sub),
                "--uri", "npu://",
                "--samples", "8",
                "--out-json", str(out_json),
            ]
            t0 = time.perf_counter()
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120, check=False)
            wall_s = round(time.perf_counter() - t0, 3)
            run_rec: dict[str, Any] = {
                "model_id": mid,
                "run_hw_test_rc": proc.returncode,
                "run_hw_test_wall_s": wall_s,
            }
            if out_json.is_file():
                jdata = json.loads(out_json.read_text(encoding="utf-8"))
                run_rec["preflight_passed"] = bool(jdata.get("passed", False))
                run_rec["checked_bytes"] = int(jdata.get("checked_bytes", 0))
                run_rec["mismatches"] = int(jdata.get("mismatches", 0))
            else:
                run_rec["tail_output"] = (proc.stdout + "\n" + proc.stderr)[-400:]

            # Run live silicon 0-ULP + GOPS inference via deploy/pcie_linux/run_onnx.py if available.
            run_onnx_script = _REPO_ROOT / "deploy" / "pcie_linux" / "run_onnx.py"
            if demo_bin is not None and run_onnx_script.is_file() and proc.returncode == 0:
                t1 = time.perf_counter()
                d_proc = subprocess.run(
                    [
                        sys.executable,
                        str(run_onnx_script),
                        "--onnx", str(art.onnx_path),
                        "--csr-csv", str(full_hw_dir / "csr.csv"),
                        "--bin-dir", str(demo_bin.parent),
                        "--work-dir", str(work_sub / "run_onnx"),
                        "--uri", "npu://",
                        "--samples", "4",
                        "--iters", "20",
                        "--warmup", "2",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=90,
                    check=False,
                )
                demo_out = (d_proc.stdout or "") + "\n" + (d_proc.stderr or "")
                perf_lines = [
                    ln.strip()
                    for ln in demo_out.splitlines()
                    if "[NPU-PERF]" in ln or "PASS" in ln or "0-ULP" in ln or "max_ulp" in ln
                ]
                run_rec["live_demo"] = {
                    "rc": d_proc.returncode,
                    "wall_s": round(time.perf_counter() - t1, 3),
                    "perf_lines": perf_lines[-6:],
                }
            result["runs"].append(run_rec)
    finally:
        if result["reloaded_to_full"] and restore_bitstream is not None and restore_bitstream.is_file():
            t0 = time.perf_counter()
            proc_r = subprocess.run(
                _reload_cmd(restore_bitstream),
                capture_output=True,
                text=True,
                timeout=90,
                check=False,
            )
            result["restored_bitstream"] = {
                "bitstream": _rel_display_path(restore_bitstream),
                "rc": proc_r.returncode,
                "wall_s": round(time.perf_counter() - t0, 2),
            }

    return result


# --------------------------------------------------------------------------------------------------
# Markdown Report Formatter
# --------------------------------------------------------------------------------------------------

def format_markdown_report(report: dict[str, Any]) -> str:
    """Format the full Phase 0 baseline JSON report into concise, readable Markdown."""
    lines: list[str] = []
    lines.append("# Phase 0 Memory & Bandwidth Observability Baseline Report")
    lines.append("")
    lines.append(f"- Generated (UTC): `{report['timestamp_utc']}`")
    lines.append(f"- Tool: `bench/phase0_mem_baseline.py`")
    lines.append("")

    # Section A
    comp = report.get("compiler_profile")
    if comp:
        hwc = comp["hw_config"]
        lines.append("## 1. Compiler Descriptor Profile")
        lines.append("")
        lines.append(
            f"- Target `HardwareConfig`: tile=`{hwc['tile_m']}x{hwc['tile_n']}x{hwc['tile_k']}`, "
            f"PE=`{hwc['simd_k']}x{hwc['lanes_n']}`, DMA=`{hwc['dma_bus_width']}-bit`, "
            f"features=`{hwc['features']}`, ONCHIP=`{hwc['onchip_arena_bytes'] // 1024} KiB`"
        )
        lines.append(f"- Small strided criterion: `{comp['small_strided_rule']}`")
        lines.append(
            f"- Aggregate across {comp['summary']['workload_count']} workloads: "
            f"**{comp['summary']['total_small_strided_descriptors']} / {comp['summary']['total_tile_descriptors']}** "
            f"(**{comp['summary']['overall_small_strided_pct']}%**) non-coalesced small strided descriptors."
        )
        lines.append("")
        lines.append("| Workload | Class | Tile Descs | Small Strided (In / Out / Any %) | TB Eligible / Rej (Internal Rej Reasons) | ONCHIP Used / Budget | Avg ONCHIP Saved/Alloc |")
        lines.append("|---|---|---:|---:|---|---:|---:|")
        for w in comp["workloads"]:
            ss = w["small_strided"]
            tb = w["tile_blocked_roots"]
            oc = w["onchip"]
            ireasons = ", ".join(f"{k}:{v}" for k, v in tb["rejection_reasons_internal"].items()) or "-"
            lines.append(
                f"| `{w['workload_id']}` | {w['workload_class']} | {w['tile_descriptors']} | "
                f"{ss['in_small_strided_count']} / {ss['out_small_strided_count']} / **{ss['any_small_strided_pct']}%** | "
                f"{tb['eligible_count']} / {tb['rejected_count']} ({ireasons}) | "
                f"{oc['onchip_used_bytes']} / {oc['onchip_budget_bytes']} B ({oc['onchip_utilization_pct']}%) | "
                f"{oc['avg_onchip_value_ratio']}x |"
            )
        lines.append("")
        lines.append("### Aggregate `evaluate_internal_tile_blocked_roots()` Rejection Reasons")
        lines.append("")
        lines.append("- **Internal roots**: " + ", ".join(
            f"`{k}`={v}" for k, v in comp["summary"]["aggregate_tb_rejection_reasons_internal"].items()
        ))
        lines.append("- **All roots (incl. external IO)**: " + ", ".join(
            f"`{k}`={v}" for k, v in comp["summary"]["aggregate_tb_rejection_reasons_all"].items()
        ))
        lines.append("")

    # Section B
    rtl = report.get("rtl_stall_probe")
    if rtl:
        lines.append("## 2. Small-Tile (<2000-cycle) RTL Stall Decomposition Probe")
        lines.append("")
        lines.append(f"- Total sim wall time: `{rtl['total_wall_s']} s` | All 0-ULP pass: `{rtl['all_zero_ulp_pass']}`")
        lines.append("")
        lines.append("| Case | Tiles | AXI Rd/B Lat | Total Cyc | HW Stall% | ACT/W/EPI Rd Wait | `WAIT_WR_DONE` (B-pend) | CmdRing Fetch (Boundary Refill) | Compute/Drain | Dispatch |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for c in rtl["cases"]:
            cy = c["cycles"]
            sh = c["shares_pct"]
            lines.append(
                f"| `{c['case_name']}` | {c['n_tiles']} | {c['axi_read_latency']}/{c['axi_write_b_latency']} | "
                f"{cy['total_cmdq_cycles']} | {c['hw_stall_pct']}% | "
                f"{cy['act_w_epi_rd_wait_cycles']} ({sh['act_w_epi_rd_wait_pct']}%) | "
                f"{cy['wait_wr_done_cycles']} ({sh['wait_wr_done_pct']}%, B={cy['wait_wr_done_b_pending_cycles']}) | "
                f"{cy['cmd_ring_fetch_cycles']} ({sh['cmd_ring_fetch_total_pct']}%, refill={cy['cmd_ring_boundary_refill_cycles']} / {sh['cmd_ring_boundary_refill_pct']}%) | "
                f"{cy['compute_drain_active_cycles']} ({sh['compute_drain_active_pct']}%) | "
                f"{cy['inter_tile_dispatch_cycles']} ({sh['inter_tile_dispatch_pct']}%) |"
            )
        lines.append("")

    # Section C
    hw = report.get("hardware_baseline")
    if hw:
        lines.append("## 3. Cross-Island & Live FPGA Hardware Baseline")
        lines.append("")
        dev = hw.get("live_device_initial", {})
        if dev.get("available"):
            lines.append(
                f"- Live device (`litenpu_diag`): cores=`{dev.get('cores')}`, "
                f"npu_clk_hz=`{dev.get('npu_clk_hz')}`, tile=`{dev.get('tile_shape')}`, "
                f"onchip_total_bytes=`{dev.get('onchip_total_bytes')}`, "
                f"features=`{dev.get('features')}`, memtest=`{dev.get('memtest_line', '')}`"
            )
        else:
            lines.append(f"- Live device: unavailable (`{dev.get('reason', 'unknown')}`)")

        dev_final = hw.get("live_device_final", {})
        if dev_final.get("available"):
            lines.append(
                f"- Bitstream left loaded: features=`{dev_final.get('features')}`, "
                f"onchip_total_bytes=`{dev_final.get('onchip_total_bytes')}`, "
                f"npu_clk_hz=`{dev_final.get('npu_clk_hz')}`"
            )
        lines.append("")

        # Live llama-bench sanity
        live_ll = hw.get("llamacpp_live_sanity", {})
        if live_ll.get("ran"):
            lines.append("### 3.1 Live `llama-bench` Sanity Verification")
            lines.append("")
            lines.append("| Model | Backend | pp512 (tok/s) | tg64 (tok/s) | Stall0% / Stall1% | H2C MB | C2H MB | Failed Jobs |")
            lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
            for r in live_ll.get("runs", []):
                lines.append(
                    f"| `{r['model_name']}` | `{r.get('backends', '')}` | {r['pp512_tok_s']} | {r['tg64_tok_s']} | "
                    f"{r['stall_ratio0_pct']}% / {r['stall_ratio1_pct']}% | "
                    f"{r['h2c_mb']} | {r['c2h_mb']} | {r['failed_jobs']} |"
                )
            lines.append("")

        # Saved llama.cpp baseline
        saved_ll = hw.get("llamacpp_saved_baseline", {})
        if saved_ll.get("available"):
            lines.append(f"### 3.2 Archived `llama.cpp` Baseline (`{saved_ll.get('source_json')}`)")
            lines.append("")
            lines.append("| Tag | pp512 (tok/s) | tg64 (tok/s) | Stall0% | H2C MB | C2H MB | Failed Jobs |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|")
            for r in saved_ll.get("models", []):
                lines.append(
                    f"| `{r['tag']}` | {r['pp512_tok_s']} | {r['tg64_tok_s']} | "
                    f"{r['stall_ratio0_pct']}% | {r['h2c_mb']} | {r['c2h_mb']} | {r['failed_jobs']} |"
                )
            lines.append("")

        # ONNX-LLM baseline
        ollm = hw.get("onnx_llm_baseline", {})
        if ollm.get("available"):
            lines.append(f"### 3.3 `onnx-llm` Cross-Island Baseline (`{ollm.get('source_json')}`)")
            lines.append("")
            lines.append("| Model | Layers | Cross-Islands | HW Steps | ONCHIP Used | Suite H2C / C2H MB | Stall% | Prefill (p64/p256) | Decode (t64) |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
            for m in ollm.get("models", []):
                p64 = m["prefill_tok_s"].get("p64", "-")
                p256 = m["prefill_tok_s"].get("p256", "-")
                t64 = m["decode_tok_s"].get("t64", "-")
                lines.append(
                    f"| `{m['model']}` | {m['num_layers']} | {m['cross_island_count']} | "
                    f"{m['total_hw_steps']} | {m['max_onchip_arena_used_bytes']} B | "
                    f"{m['suite_delta_h2c_mb']} / {m['suite_delta_c2h_mb']} | {m['suite_stall_pct']}% | "
                    f"{p64} / {p256} | {t64} |"
                )
            lines.append("")

        # Live ONNX run_hw_test
        onnx_live = hw.get("onnx_live_baseline", {})
        if onnx_live:
            lines.append("### 3.4 Live ONNX (`bench/run_hw_test.py` + `litenpu_demo`) Probe")
            lines.append("")
            if onnx_live.get("runs"):
                for r in onnx_live["runs"]:
                    line = (
                        f"- `{r['model_id']}`: preflight_rc=`{r.get('run_hw_test_rc')}`, "
                        f"passed=`{r.get('preflight_passed')}`, wall=`{r.get('run_hw_test_wall_s')}s`"
                    )
                    ld = r.get("live_demo")
                    if ld:
                        line += f", live_demo_rc=`{ld.get('rc')}`"
                        if ld.get("perf_lines"):
                            line += f" | `{' ; '.join(ld['perf_lines'])}`"
                    lines.append(line)
            elif onnx_live.get("note"):
                lines.append(f"- {onnx_live['note']}")
            if onnx_live.get("restored_bitstream"):
                rb = onnx_live["restored_bitstream"]
                lines.append(f"- Restored bitstream: `{rb['bitstream']}` (rc=`{rb['rc']}`, {rb['wall_s']}s)")
            lines.append("")

    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------------------------------
# CLI Entry Point
# --------------------------------------------------------------------------------------------------

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    build_root = get_build_dir()
    p = argparse.ArgumentParser(
        description="Phase 0 Fine-Grained Memory/Bandwidth Observability & Workload Baseline CLI."
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=build_root / "phase0_baseline",
        help="Output directory for baseline_report.json and baseline_report.md (default: $LITENPU_BUILD_DIR/phase0_baseline).",
    )
    p.add_argument(
        "--hw-dir",
        type=Path,
        default=None,
        help="Optional LiteX build directory to load HardwareConfig from (default: 256-bit 32x32x32 FULL 128 KiB ONCHIP).",
    )
    p.add_argument("--skip-compiler", action="store_true", help="Skip Section A compiler descriptor profile.")
    p.add_argument("--skip-rtl", action="store_true", help="Skip Section B small-tile RTL stall probe.")
    p.add_argument("--skip-hw", action="store_true", help="Skip Section C live FPGA & saved hardware baseline.")
    p.add_argument("--diag-bin", type=Path, default=None, help="Optional explicit path to litenpu_diag binary.")
    p.add_argument("--gguf-dir", type=Path, default=None, help="Optional directory containing local GGUF models (or set LITENPU_GGUF_DIR).")
    p.add_argument(
        "--live-llama-models",
        nargs="*",
        default=["qwen3-0.6b", "llama-3.2-1b"],
        help="Filename substrings of 1-2 GGUF models to sanity-benchmark live via llama-bench.",
    )
    p.add_argument("--llama-reps", type=int, default=1, help="Repetitions for live llama-bench sanity check (default: 1).")
    p.add_argument("--skip-live-llama", action="store_true", help="Skip live llama-bench invocation (still summarizes saved JSON).")
    p.add_argument(
        "--llamacpp-results",
        type=Path,
        default=build_root / "llamacpp_verify" / "final_post_r2_results.json",
        help="Path to archived llama.cpp benchmark results JSON.",
    )
    p.add_argument(
        "--onnx-llm-results",
        type=Path,
        default=build_root / "llm_benchmark" / "final" / "all_models.json",
        help="Path to archived onnx-llm benchmark results JSON.",
    )
    p.add_argument(
        "--llm-models-dir",
        type=Path,
        default=build_root / "llm_models",
        help="Directory containing onnx-llm bundles (llm_manifest.json).",
    )
    p.add_argument(
        "--full-hw-dir",
        type=Path,
        default=build_root / "demo_pcie_mig_xcku5p_16_2_FULL_220M",
        help="Directory containing FULL-feature fpga.bit + csr.csv for optional live ONNX probe.",
    )
    p.add_argument(
        "--reload-full-bitstream",
        action="store_true",
        help="Temporarily load --full-hw-dir/fpga.bit via deploy/pcie_reload.sh to run live ONNX zoo tests.",
    )
    p.add_argument(
        "--restore-bitstream",
        type=Path,
        default=None,
        help="Optional bitstream (.bit) to restore via deploy/pcie_reload.sh after --reload-full-bitstream.",
    )
    p.add_argument(
        "--bdf",
        type=str,
        default=None,
        help="Optional PCIe BDF (e.g. 0000:07:00.0) passed to deploy/pcie_reload.sh when reloading.",
    )
    p.add_argument(
        "--cable",
        type=str,
        default=None,
        help="Optional JTAG cable name passed to deploy/pcie_reload.sh when reloading.",
    )
    p.add_argument(
        "--onnx-live-models",
        nargs="*",
        default=["l2_resnet8_cifar_int8", "l3_vit_patch_int8"],
        help="Zoo model IDs for optional live bench/run_hw_test.py probe.",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    build_root = get_build_dir()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = build_root / "bench_cache"

    if args.hw_dir is not None:
        hw_cfg = load_hw_config_from_dir(args.hw_dir)
    else:
        hw_cfg = _default_hw_config()

    report: dict[str, Any] = {
        "schema_version": 1,
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }

    if not args.skip_compiler:
        print("[Phase 0] Running Section A: Compiler descriptor profile...", flush=True)
        report["compiler_profile"] = run_compiler_profile(hw_cfg, cache_dir=cache_dir)

    if not args.skip_rtl:
        print("[Phase 0] Running Section B: Small-tile (<2000-cycle) RTL stall decomposition probe...", flush=True)
        report["rtl_stall_probe"] = run_rtl_stall_probes()

    if not args.skip_hw:
        print("[Phase 0] Running Section C: Live FPGA & cross-island baseline summary...", flush=True)
        live_init = _inspect_live_device(build_root, args.diag_bin)
        saved_ll = _summarize_llamacpp_saved(args.llamacpp_results, args.gguf_dir)
        live_ll = (
            {"ran": False, "reason": "skipped via --skip-live-llama"}
            if args.skip_live_llama
            else _run_live_llama_bench_sanity(
                build_root=build_root,
                gguf_dir=args.gguf_dir,
                model_patterns=list(args.live_llama_models),
                reps=int(args.llama_reps),
            )
        )
        onnx_llm = _summarize_onnx_llm_baseline(args.onnx_llm_results, args.llm_models_dir)
        onnx_live = _run_live_onnx_hw_baseline(
            build_root=build_root,
            full_hw_dir=args.full_hw_dir,
            out_dir=out_dir,
            cache_dir=cache_dir,
            model_ids=list(args.onnx_live_models),
            live_device=live_init,
            reload_full_bitstream=bool(args.reload_full_bitstream),
            restore_bitstream=args.restore_bitstream,
            bdf=args.bdf,
            cable=args.cable,
        )
        live_final = _inspect_live_device(build_root, args.diag_bin)
        report["hardware_baseline"] = {
            "live_device_initial": live_init,
            "llamacpp_saved_baseline": saved_ll,
            "llamacpp_live_sanity": live_ll,
            "onnx_llm_baseline": onnx_llm,
            "onnx_live_baseline": onnx_live,
            "live_device_final": live_final,
        }

    json_path = out_dir / "baseline_report.json"
    md_path = out_dir / "baseline_report.md"
    json_path.write_text(json.dumps(report, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    md_path.write_text(format_markdown_report(report), encoding="utf-8")
    print(f"[Phase 0] Wrote {_rel_display_path(json_path)} and {_rel_display_path(md_path)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
