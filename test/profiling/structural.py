#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Compile + structural / runner-plan profiler for lowered LiteNPU packages.

This module answers *what will the compiler and runtime do* for a model without
running slow RTL simulation:

* compiles ONNX with the public :func:`litenpu.compiler.compile_onnx_to_package` API,
* emits per-layer op/dtype/shape/padding/flags/quant metadata,
* classifies every layer as ``hw`` / ``hybrid`` / ``cpu`` / ``alias`` and records
  actionable fallback reasons,
* mirrors the C runner's execution-plan segmentation (``pure_hw_single_seg``,
  ``num_steps``, coalesced HW segments, hybrid/CPU steps, estimated tile descriptors),
* reports canonical compiler logical vs padded ops and padding ratio.

The lowering and op-count formulas are reused from the public compiler package.
Runner-plan mirroring follows the split runner owner modules' semantics
(lifecycle/introspection in ``driver/common/litenpu_runner.c``; synchronous/async/batch
execution and template/signature paths in ``litenpu_runner_async.c``/
``litenpu_runner_templates.c``).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any

from litenpu.common import (
    DType,
    HWFeature,
    HardwareConfig,
    LAYER_SPACE_IN2_ONCHIP,
    LAYER_SPACE_IN_ONCHIP,
    LAYER_SPACE_OUT_ONCHIP,
    LayerDesc,
    LayerFlags,
    OpType,
    QuantScheme,
    IO_DIR_INPUT,
    IO_DIR_STATE_INOUT,
    IO_PREPACK_NONE,
    IO_PREPACK_KIND_NAMES,
    dtype_element_bytes,
    io_binding_logical_channels,
    io_binding_logical_rows,
    io_binding_requires_prepack,
    io_binding_storage_bytes,
    SUBFLAG_IN2_UINT8,
    SUBFLAG_PRE_LUT_UINT8,
    TRANSPOSE_SUBOP_MAT2D,
    TRANSPOSE_SUBOP_SWAP_MID,
    ActType,
    anti_conflict_row_stride,
    align_up,
)
from litenpu.compiler import (
    CompiledPackage,
    compile_onnx_to_package,
    compute_layer_ops,
)
from litenpu.compiler.ir import GraphIR, LayerIR, TensorIR

from test.profiling.catalog import ModelEntry, resolve_onnx_path


# Constants ---------------------------------------------------------------------------------------

_FLAG_BITS: tuple[tuple[int, str], ...] = (
    (int(LayerFlags.HW_ACCELERATED), "HW_ACCELERATED"),
    (int(LayerFlags.PER_CHANNEL_REQ), "PER_CHANNEL_REQ"),
    (int(LayerFlags.IM2COL_NEEDED), "IM2COL_NEEDED"),
    (int(LayerFlags.IN_PLACE_ALIAS), "IN_PLACE_ALIAS"),
    (int(LayerFlags.FUSED_LUT), "FUSED_LUT"),
    (int(LayerFlags.STRIDED_IN), "STRIDED_IN"),
    (int(LayerFlags.STRIDED_OUT), "STRIDED_OUT"),
    (int(LayerFlags.BROADCAST_IN2), "BROADCAST_IN2"),
    (int(LayerFlags.ASYM_WEIGHT_ZP), "ASYM_WEIGHT_ZP"),
    (int(LayerFlags.GROUP_QUANT), "GROUP_QUANT"),
    (int(LayerFlags.TRANSPOSE_B), "TRANSPOSE_B"),
    (int(LayerFlags.SPATIAL_IM2COL), "SPATIAL_IM2COL"),
    (int(LayerFlags.PAD64_IN), "PAD64_IN"),
    (int(LayerFlags.PAD64_OUT), "PAD64_OUT"),
    (int(LayerFlags.TILE_BLOCKED_IN), "TILE_BLOCKED_IN"),
    (int(LayerFlags.TILE_BLOCKED_OUT), "TILE_BLOCKED_OUT"),
)

#: Ops with no Tile Engine hardware implementation in the current compiler lowering.
CPU_ONLY_OPS = frozenset({
    OpType.CONV_TRANSPOSE2D,
    OpType.ARGMAX,
    OpType.RESIZE_BILINEAR,
    OpType.DEPTH_TO_SPACE,
    OpType.GROUPNORM,
    OpType.REDUCE_OP,
    OpType.WHERE_SELECT,
    OpType.PRELU,
})

#: Glue / boundary ops tracked separately from compute fallbacks.
BOUNDARY_OP_TYPES = frozenset({
    OpType.FLATTEN_RESHAPE,
    OpType.PAD,
    OpType.QUANTIZE_INPUT,
    OpType.DEQUANTIZE_OUTPUT,
})

_COMPACT_OPS = frozenset({
    OpType.GEMM,
    OpType.CONV2D,
    OpType.DEPTHWISE_CONV2D,
    OpType.MAXPOOL2D,
    OpType.AVGPOOL2D,
    OpType.GLOBAL_AVGPOOL2D,
    OpType.GLOBAL_MAXPOOL2D,
    OpType.BATCHED_MATMUL,
    OpType.LAYERNORM,
    OpType.RMSNORM,
    OpType.SOFTMAX,
    OpType.GATHER,
})


# Small helpers -----------------------------------------------------------------------------------

def _dtype_name(code: int) -> str:
    try:
        return DType(int(code)).name
    except ValueError:
        return f"UNKNOWN({int(code)})"


def _op_name(code: int) -> str:
    try:
        return OpType(int(code)).name
    except ValueError:
        return f"OP_{int(code):02x}"


def _act_name(code: int) -> str:
    try:
        return ActType(int(code)).name
    except ValueError:
        return f"ACT_{int(code):02x}"


def _flag_names(flags_raw: int) -> list[str]:
    return [name for bit, name in _FLAG_BITS if (int(flags_raw) & bit) != 0]


def _quant_scheme_name(code: int) -> str:
    try:
        return QuantScheme(int(code)).name
    except ValueError:
        return f"QUANT_{int(code)}"


def _desc_meta(desc: LayerDesc) -> dict[str, Any]:
    """Decode common per-layer descriptor metadata used by several profilers."""
    flags = int(desc.flags)
    op = OpType(int(desc.op_type))
    w_dtype = _dtype_name(desc.w_dtype)
    is_w4 = int(desc.w_dtype) in (int(DType.INT4), int(DType.UINT4))
    is_uint4 = int(desc.w_dtype) == int(DType.UINT4)
    group_quant = bool(flags & int(LayerFlags.GROUP_QUANT))
    group_size = (1 << (int(desc.reserved1) & 0x0F)) if group_quant else 0
    if op in (OpType.CONV2D, OpType.DEPTHWISE_CONV2D, OpType.MAXPOOL2D, OpType.AVGPOOL2D, OpType.CONV_TRANSPOSE2D):
        kh, kw, sh, sw = desc.unpack_kernel()
    else:
        kh = kw = 0
        sh = sw = 1
    pads_raw = int(desc.pads_packed)
    pads = [
        (pads_raw >> 24) & 0xFF,
        (pads_raw >> 16) & 0xFF,
        (pads_raw >> 8) & 0xFF,
        pads_raw & 0xFF,
    ]
    dilations = [
        (int(desc.reserved0) >> 4) & 0x0F,
        int(desc.reserved0) & 0x0F,
    ]
    if dilations == [0, 0]:
        dilations = [1, 1]
    groups = int(desc.aux_u16) if (op == OpType.CONV2D and int(desc.aux_u16) > 1) else 1
    pre_dt_code = int(desc.out_dtype_code)
    if flags & int(LayerFlags.FUSED_LUT):
        pre_dt_code = int(DType.UINT8) if (int(desc.reserved5) & int(SUBFLAG_PRE_LUT_UINT8)) else int(DType.INT8)
    return {
        "op": op,
        "op_name": op.name,
        "flags": flags,
        "flag_names": _flag_names(flags),
        "in_dtype": _dtype_name(desc.in_dtype),
        "w_dtype": w_dtype,
        "out_dtype": _dtype_name(desc.out_dtype_code),
        "pre_lut_dtype": _dtype_name(pre_dt_code) if (flags & int(LayerFlags.FUSED_LUT)) else None,
        "quant_scheme": _quant_scheme_name(desc.quant_scheme_code),
        "quant_scheme_code": int(desc.quant_scheme_code),
        "is_w4": is_w4,
        "is_uint4": is_uint4,
        "group_quant": group_quant,
        "group_size": group_size,
        "asym_weight_zp": bool(flags & int(LayerFlags.ASYM_WEIGHT_ZP)),
        "per_channel": bool(flags & int(LayerFlags.PER_CHANNEL_REQ)),
        "fused_lut": bool(flags & int(LayerFlags.FUSED_LUT)),
        "spatial_im2col": bool(flags & int(LayerFlags.SPATIAL_IM2COL)),
        "im2col_needed": bool(flags & int(LayerFlags.IM2COL_NEEDED)),
        "kernel": [int(kh), int(kw), int(sh), int(sw)] if kh or kw else None,
        "pads": pads,
        "dilations": dilations,
        "group": groups,
        "in_onchip": (int(desc.out_dtype) & int(LAYER_SPACE_IN_ONCHIP)) != 0,
        "in2_onchip": (int(desc.out_dtype) & int(LAYER_SPACE_IN2_ONCHIP)) != 0,
        "out_onchip": (int(desc.out_dtype) & int(LAYER_SPACE_OUT_ONCHIP)) != 0,
        "in2_dtype": "UINT8" if (int(desc.reserved5) & int(SUBFLAG_IN2_UINT8)) else "INT8",
        "pre_lut_dtype_code": pre_dt_code,
    }


def _is_noop_alias(desc: LayerDesc) -> bool:
    op = int(desc.op_type)
    if op == int(OpType.NOP):
        return True
    return (
        op == int(OpType.FLATTEN_RESHAPE) and
        (int(desc.flags) & int(LayerFlags.IN_PLACE_ALIAS)) != 0 and
        bool(int(desc.out_dtype) & int(LAYER_SPACE_IN_ONCHIP)) ==
        bool(int(desc.out_dtype) & int(LAYER_SPACE_OUT_ONCHIP)) and
        int(desc.in_arena_off) == int(desc.out_arena_off)
    )


# Runner Plan Mirror (driver/common/litenpu_runner*.c split modules) ------------------------------

def _bmm_dims(desc: LayerDesc) -> tuple[int, int]:
    aux_b = int(desc.aux_u16)
    batch = aux_b if aux_b > 0 else 1
    m_per = (
        int(desc.in_w)
        if (batch > 1 and int(desc.in_h) == batch and int(desc.out_h) == batch)
        else (int(desc.out_h) * int(desc.out_w))
    )
    return batch, m_per


def _transpose_dims(desc: LayerDesc) -> tuple[int, int, int] | None:
    subop = int(desc.reserved0)
    if subop == int(TRANSPOSE_SUBOP_MAT2D):
        m_rows = int(desc.out_c)
        n_cols = int(desc.in_c)
        aux_b = int(desc.aux_u16)
        in_tot = int(desc.in_h) * int(desc.in_w)
        out_tot = int(desc.out_h) * int(desc.out_w)
        if m_rows <= 0 or n_cols <= 0:
            return None
        batch = 1
        if aux_b > 1:
            batch = aux_b
        elif (in_tot >= m_rows and out_tot >= n_cols and
              in_tot % m_rows == 0 and out_tot % n_cols == 0 and
              in_tot // m_rows == out_tot // n_cols):
            batch = in_tot // m_rows
        if ((in_tot != m_rows and in_tot != batch * m_rows) or
                (out_tot != n_cols and out_tot != batch * n_cols)):
            return None
        return batch, m_rows, n_cols
    if subop == int(TRANSPOSE_SUBOP_SWAP_MID):
        ch = int(desc.in_c)
        d1 = int(desc.out_w)
        d2 = int(desc.in_w)
        aux_b = int(desc.aux_u16)
        if ch <= 0 or ch != int(desc.out_c) or d1 <= 0 or d2 <= 0:
            return None
        batch = 1
        if int(desc.in_h) == d1 and int(desc.out_h) == d2:
            batch = aux_b if aux_b > 0 else 1
        elif (int(desc.in_h) % d1 == 0 and int(desc.out_h) % d2 == 0 and
              int(desc.in_h) // d1 == int(desc.out_h) // d2 and int(desc.in_h) // d1 > 0):
            batch = int(desc.in_h) // d1
        else:
            return None
        return batch, d1 * d2, d1 * d2
    return None


def _norm_total_rows(desc: LayerDesc) -> int:
    base_m = int(desc.out_h) * int(desc.out_w)
    is_causal = (int(desc.op_type) == int(OpType.SOFTMAX)) and ((int(desc.reserved0) & 1) != 0)
    aux_b = int(desc.aux_u16)
    batch = aux_b if ((not is_causal) and aux_b > 1 and int(desc.m_padded) != base_m) else 1
    return base_m * batch


def _runner_total_out_rows(desc: LayerDesc) -> int:
    op = int(desc.op_type)
    if op == int(OpType.BATCHED_MATMUL):
        b, m = _bmm_dims(desc)
        return b * m
    if op == int(OpType.TRANSPOSE_2D):
        dims = _transpose_dims(desc)
        if dims is not None:
            return dims[0] * dims[2]
    if op in (int(OpType.LAYERNORM), int(OpType.RMSNORM), int(OpType.SOFTMAX)):
        return _norm_total_rows(desc)
    return int(desc.out_h) * int(desc.out_w)


def _runner_total_in_rows(desc: LayerDesc) -> int:
    op = int(desc.op_type)
    if op == int(OpType.BATCHED_MATMUL):
        b, m = _bmm_dims(desc)
        return b * m
    if op == int(OpType.TRANSPOSE_2D):
        dims = _transpose_dims(desc)
        if dims is not None:
            return dims[0] * dims[1]
    if op in (int(OpType.LAYERNORM), int(OpType.RMSNORM), int(OpType.SOFTMAX)):
        return _norm_total_rows(desc)
    return int(desc.in_h) * int(desc.in_w)


def _runner_dst_stride(desc: LayerDesc, cfg: HardwareConfig) -> int:
    tn = max(int(cfg.tile_n), 1)
    base = align_up(int(desc.out_c), tn) if (int(desc.flags) & int(LayerFlags.STRIDED_OUT)) else int(desc.out_c)
    if int(desc.flags) & int(LayerFlags.PAD64_OUT):
        return anti_conflict_row_stride(base)
    return base


def _runner_hw_out_stride(desc: LayerDesc, cfg: HardwareConfig) -> int:
    tm = max(int(cfg.tile_m), 1)
    dma_bytes = max(int(cfg.dma_bus_width // 8), 1)
    dst_str = _runner_dst_stride(desc, cfg)
    out_rows = _runner_total_out_rows(desc)
    str_out = bool(
        int(desc.flags) & int(
            LayerFlags.STRIDED_OUT | LayerFlags.PAD64_OUT | LayerFlags.TILE_BLOCKED_OUT
        )
    )
    op = int(desc.op_type)
    if op in (
        int(OpType.GEMM), int(OpType.CONV2D), int(OpType.BATCHED_MATMUL),
        int(OpType.DEPTHWISE_CONV2D), int(OpType.MAXPOOL2D), int(OpType.AVGPOOL2D),
        int(OpType.GLOBAL_AVGPOOL2D), int(OpType.GLOBAL_MAXPOOL2D),
    ):
        return dst_str if (int(desc.flags) & int(LayerFlags.PAD64_OUT)) else int(desc.n_padded)
    if op == int(OpType.TRANSPOSE_2D):
        if int(desc.reserved0) == int(TRANSPOSE_SUBOP_MAT2D):
            min_s = align_up(int(desc.out_c), tm)
            return dst_str if (str_out and dst_str >= min_s and (dst_str % dma_bytes) == 0) else min_s
        return dst_str
    if op in (
        int(OpType.LAYERNORM), int(OpType.RMSNORM), int(OpType.SOFTMAX), int(OpType.GATHER),
    ):
        ch_ref = int(desc.out_c) if op == int(OpType.GATHER) else int(desc.in_c)
        row_b = align_up(ch_ref, dma_bytes)
        if (int(desc.flags) & int(LayerFlags.STRIDED_OUT | LayerFlags.PAD64_OUT)) == 0 and \
                int(desc.n_padded) >= row_b and (int(desc.n_padded) % dma_bytes) == 0:
            return int(desc.n_padded)
        return dst_str if out_rows > 1 else row_b
    return dst_str


def _runner_layer_needs_compact(desc: LayerDesc, cfg: HardwareConfig) -> bool:
    out_rows = _runner_total_out_rows(desc)
    str_out = bool(
        int(desc.flags) & int(
            LayerFlags.STRIDED_OUT | LayerFlags.PAD64_OUT | LayerFlags.TILE_BLOCKED_OUT
        )
    )
    op = int(desc.op_type)
    if op in (int(OpType.GEMM), int(OpType.CONV2D)):
        groups = int(desc.aux_u16) if (op == int(OpType.CONV2D) and int(desc.aux_u16) > 1) else 1
        c_out_g = int(desc.out_c) // max(groups, 1)
        n_pad_g = int(desc.n_padded) // max(groups, 1)
        if groups > 1 and n_pad_g > c_out_g:
            return True
    if op in {int(o) for o in _COMPACT_OPS} or (
        op == int(OpType.TRANSPOSE_2D) and int(desc.reserved0) == int(TRANSPOSE_SUBOP_MAT2D)
    ):
        hw_str = _runner_hw_out_stride(desc, cfg)
        if (not str_out) and hw_str > int(desc.out_c) and out_rows > 1:
            return True
    return False


def _estimate_layer_descs(desc: LayerDesc, cfg: HardwareConfig) -> int:
    tm = max(int(cfg.tile_m), 1)
    tn = max(int(cfg.tile_n), 1)
    m_log = int(desc.out_h) * int(desc.out_w)
    if m_log == 0 or m_log > int(desc.m_padded):
        m_log = int(desc.m_padded)
    op = int(desc.op_type)
    if op in (int(OpType.GEMM), int(OpType.CONV2D), int(OpType.DEPTHWISE_CONV2D),
              int(OpType.MAXPOOL2D), int(OpType.AVGPOOL2D),
              int(OpType.GLOBAL_AVGPOOL2D), int(OpType.GLOBAL_MAXPOOL2D)):
        mt = (m_log + tm - 1) // tm
        nt = (int(desc.n_padded) + tn - 1) // tn
        return mt * nt if (mt > 0 and nt > 0) else 1
    if op == int(OpType.BATCHED_MATMUL):
        batch, m_per = _bmm_dims(desc)
        mt = (m_per + tm - 1) // tm
        nt = (int(desc.n_padded) + tn - 1) // tn
        return batch * mt * nt if (batch * mt * nt > 0) else 1
    if op == int(OpType.TRANSPOSE_2D):
        dims = _transpose_dims(desc)
        if dims is not None:
            batch, in_rows, out_rows = dims
            if int(desc.reserved0) == int(TRANSPOSE_SUBOP_MAT2D):
                mt = (int(desc.out_c) + tm - 1) // tm
                nt = (int(desc.in_c) + tn - 1) // tn
                return batch * mt * nt
            d1, d2 = int(desc.out_w), int(desc.in_w)
            return batch * min(d1, d2)
        return 1
    if op == int(OpType.PAD):
        return 2
    if op in (int(OpType.LAYERNORM), int(OpType.RMSNORM), int(OpType.SOFTMAX)):
        return 4
    return 2


def compute_runner_plan(layer_descs: list[LayerDesc], hw_config: HardwareConfig) -> dict[str, Any]:
    """Mirror ``driver/common/litenpu_runner*.c`` layer kinds and step coalescing."""
    kinds: list[str] = []
    hw_layers = 0
    cpu_layers = 0
    alias_layers = 0
    hybrid_layers = 0
    est_descs = 0
    for desc in layer_descs:
        if _is_noop_alias(desc):
            kinds.append("noop")
            alias_layers += 1
            continue
        if int(desc.flags) & int(LayerFlags.HW_ACCELERATED):
            hw_layers += 1
            op = int(desc.op_type)
            pre_cpu = (op in (int(OpType.GEMM), int(OpType.CONV2D)) and
                       bool(int(desc.flags) & int(LayerFlags.IM2COL_NEEDED)))
            post_cpu = _runner_layer_needs_compact(desc, hw_config)
            if pre_cpu or post_cpu:
                kinds.append("hybrid_hw")
                hybrid_layers += 1
            else:
                kinds.append("pure_hw")
            est_descs += _estimate_layer_descs(desc, hw_config)
        else:
            kinds.append("cpu")
            cpu_layers += 1

    steps: list[dict[str, Any]] = []
    scan = 0
    n = len(layer_descs)
    while scan < n:
        kind = kinds[scan]
        if kind == "noop":
            scan += 1
            continue
        if kind == "pure_hw":
            seg_start = scan
            seg_end = scan
            seg_layers = 0
            seg_descs = 0
            while scan < n and kinds[scan] in ("pure_hw", "noop"):
                if kinds[scan] == "pure_hw":
                    seg_end = scan
                    seg_layers += 1
                    seg_descs += _estimate_layer_descs(layer_descs[scan], hw_config)
                scan += 1
            steps.append({
                "step_index": len(steps),
                "kind": "hw_baked_seg",
                "start_layer": seg_start,
                "end_layer": seg_end,
                "layer_count": seg_layers,
                "estimated_tile_descriptors": seg_descs,
            })
        elif kind == "hybrid_hw":
            steps.append({
                "step_index": len(steps),
                "kind": "hybrid_layer",
                "start_layer": scan,
                "end_layer": scan,
                "layer_count": 1,
                "estimated_tile_descriptors": _estimate_layer_descs(layer_descs[scan], hw_config),
            })
            scan += 1
        else:
            steps.append({
                "step_index": len(steps),
                "kind": "cpu_layer",
                "start_layer": scan,
                "end_layer": scan,
                "layer_count": 1,
                "estimated_tile_descriptors": 0,
            })
            scan += 1

    hw_segment_steps = sum(1 for s in steps if s["kind"] == "hw_baked_seg")
    hybrid_steps = sum(1 for s in steps if s["kind"] == "hybrid_layer")
    cpu_steps = sum(1 for s in steps if s["kind"] == "cpu_layer")
    pure_hw_single_seg = (
        cpu_layers == 0 and
        len(steps) == 1 and
        steps[0]["kind"] == "hw_baked_seg"
    )
    return {
        "layer_kinds": kinds,
        "hw_layers": hw_layers,
        "pure_hw_layers": hw_layers - hybrid_layers,
        "cpu_fallback_layers": cpu_layers,
        "hybrid_layers": hybrid_layers,
        "alias_layers": alias_layers,
        "steps": steps,
        "num_steps": len(steps),
        "hw_segments": hw_segment_steps,
        "hybrid_steps": hybrid_steps,
        "cpu_steps": cpu_steps,
        "hw_submission_estimate": hw_segment_steps + hybrid_steps,
        "estimated_total_tile_descriptors": est_descs,
        "pure_hw_single_seg": pure_hw_single_seg,
        "note": (
            "Runner plan mirrors the split driver/common/litenpu_runner*.c owner modules "
            "with default enable_hw_baking=true; "
            "hybrid steps are GEMM/CONV2D IM2COL_NEEDED prepasses or HW post-compact passes."
        ),
    }


# Layer Feature Requirement / Fallback Reason Analysis --------------------------------------------

def _layer_requires_features(desc: LayerDesc, meta: dict[str, Any]) -> set[HWFeature]:
    """Infer feature bits needed by this layer's op/dtype combination (lowering-aligned)."""
    op = meta["op"]
    feats: set[HWFeature] = set()
    in_u8 = int(desc.in_dtype) == int(DType.UINT8)
    w_u8 = int(desc.w_dtype) == int(DType.UINT8)
    out_u8 = int(desc.out_dtype_code) == int(DType.UINT8)
    pre_u8 = int(meta["pre_lut_dtype_code"]) == int(DType.UINT8)
    fused_lut = meta["fused_lut"]
    asym_wzp = meta["asym_weight_zp"]
    is_w4 = meta["is_w4"]
    in2_u8 = meta["in2_dtype"] == "UINT8"

    if op in (OpType.GEMM, OpType.CONV2D):
        if is_w4:
            feats.add(HWFeature.LOWBIT)
        needs_pw = in_u8 or w_u8 or pre_u8 or fused_lut or ((not is_w4) and asym_wzp)
        if needs_pw:
            feats.add(HWFeature.POINTWISE)
        if op == OpType.CONV2D:
            # spatial_im2col path (non-1x1/spatial conv) needs SPATIAL2D; if not
            # available lowering may still accelerate as GEMM + CPU im2col if stride
            # constraints allow. HW flag presence tells us which path was selected.
            if meta["spatial_im2col"]:
                feats.add(HWFeature.SPATIAL2D)
            elif meta["im2col_needed"]:
                # CPU im2col prepass path (hybrid), still requires CORE_BASE only.
                pass
            else:
                # 1x1 or direct GEMM path; CORE_BASE.
                pass
    elif op == OpType.DEPTHWISE_CONV2D:
        feats.add(HWFeature.SPATIAL2D)
        if in_u8 or pre_u8 or asym_wzp or fused_lut:
            feats.add(HWFeature.POINTWISE)
    elif op in (
        OpType.MAXPOOL2D, OpType.AVGPOOL2D, OpType.GLOBAL_AVGPOOL2D, OpType.GLOBAL_MAXPOOL2D,
    ):
        feats.add(HWFeature.SPATIAL2D)
        if in_u8 or pre_u8 or fused_lut:
            feats.add(HWFeature.POINTWISE)
    elif op == OpType.BATCHED_MATMUL:
        feats.add(HWFeature.TRANSFORMER)
        if in_u8 or in2_u8 or pre_u8 or fused_lut:
            feats.add(HWFeature.POINTWISE)
    elif op == OpType.TRANSPOSE_2D:
        if int(desc.reserved0) == int(TRANSPOSE_SUBOP_MAT2D):
            feats.add(HWFeature.TRANSFORMER)
            if in_u8 or out_u8:
                feats.add(HWFeature.POINTWISE)
        else:
            feats.add(HWFeature.POINTWISE)
    elif op in (OpType.LAYERNORM, OpType.RMSNORM, OpType.SOFTMAX):
        feats.add(HWFeature.TRANSFORMER)
        if in_u8 or pre_u8 or fused_lut:
            feats.add(HWFeature.POINTWISE)
    elif op in (
        OpType.ELEMWISE_ADD, OpType.ELEMWISE_MUL, OpType.LUT_ACT, OpType.CONCAT,
        OpType.SLICE, OpType.PAD, OpType.RESIZE_NEAREST, OpType.GATHER,
    ):
        feats.add(HWFeature.POINTWISE)
    return feats


def _inserted_entry_pad_kind(name: str, desc: LayerDesc) -> str | None:
    if name.startswith("entry_ch_align_pad"):
        return "entry_channel_align_pad"
    if name.startswith("entry_tf_stride_pad"):
        return "entry_transformer_stride_pad"
    if int(desc.op_type) == int(OpType.PAD) and int(desc.out_c) > int(desc.in_c):
        return "channel_pad"
    return None


def _conv_im2col_uses_pad2d_fastpath(desc: LayerDesc, meta: dict[str, Any]) -> bool:
    """Mirror ``litenpu_cpu_im2col_nhwc`` pad_2d fast path (1x1, unit stride/dilation, no pads)."""
    kernel = meta.get("kernel")
    if kernel != [1, 1, 1, 1]:
        return False
    if meta.get("dilations") != [1, 1]:
        return False
    if int(desc.pads_packed) != 0:
        return False
    return int(desc.out_h) == int(desc.in_h) and int(desc.out_w) == int(desc.in_w)


def _classify_layer(
    desc: LayerDesc,
    name: str,
    ir_layer: LayerIR | None,
    cfg: HardwareConfig,
) -> tuple[str, list[str], list[str], dict[str, Any]]:
    """Return ``(execution_class, fallback_reasons, hybrid_reasons, meta)``."""
    meta = _desc_meta(desc)
    op = meta["op"]
    flags = meta["flags"]
    noop_alias = _is_noop_alias(desc)
    fallback_reasons: list[str] = []
    hybrid_reasons: list[str] = []

    if noop_alias:
        return "alias", [], [], meta

    be_hw = bool(flags & int(LayerFlags.HW_ACCELERATED))
    if be_hw:
        if op in (OpType.GEMM, OpType.CONV2D) and (flags & int(LayerFlags.IM2COL_NEEDED)):
            if op == OpType.GEMM:
                # runner_exec_hybrid_layer() uses litenpu_cpu_pad_2d for GEMM prepass.
                hybrid_reasons.append("pad_2d_cpu_prepass")
            elif _conv_im2col_uses_pad2d_fastpath(desc, meta):
                # 1x1/unit-stride/no-pad CONV takes litenpu_cpu_im2col_nhwc()'s pad_2d fast path.
                hybrid_reasons.append("pad_2d_cpu_prepass")
            else:
                hybrid_reasons.append("im2col_materialize_patch_buffer")
        if _runner_layer_needs_compact(desc, cfg):
            hybrid_reasons.append("compact_rows_cpu_postpass")
        if hybrid_reasons:
            meta["reason_provenance"] = "inferred_from_package_layer_fields_and_runner_mirror"
        return ("hybrid" if hybrid_reasons else "hw"), fallback_reasons, hybrid_reasons, meta

    # Non-HW layer -------------------------------------------------------------------------------
    if op == OpType.FLATTEN_RESHAPE:
        fallback_reasons.append("flatten_reshape_cpu_copy")
    elif name.startswith("entry_ch_align_pad") or (
        op == OpType.PAD and int(desc.out_c) > int(desc.in_c)
    ):
        fallback_reasons.append("channel_pad_requires_cpu_fallback")
        if name.startswith("entry_ch_align_pad"):
            fallback_reasons.append("entry_channel_align_pad")
    elif name.startswith("entry_tf_stride_pad"):
        fallback_reasons.append("entry_transformer_stride_pad")
    elif op in CPU_ONLY_OPS:
        fallback_reasons.append(f"op_not_hw_implemented:{op.name}")
    elif op == OpType.NOP:
        fallback_reasons.append("nop_cpu")
    else:
        req_feats = _layer_requires_features(desc, meta)
        missing = sorted(
            [f for f in req_feats if (int(cfg.features) & int(f)) == 0 and int(f) != 0],
            key=lambda f: int(f),
        )
        for feat in missing:
            fallback_reasons.append(f"missing_feature:{HWFeature.format_expr(HWFeature(int(feat)))}")
        if not missing:
            fallback_reasons.append(f"hw_constraints_not_met:{op.name}")
            if op == OpType.PAD:
                if int(desc.aux_u16) != 0:
                    fallback_reasons.append("spatial_pad_alignment_or_channel_constraint")
                else:
                    fallback_reasons.append("spatial_pad_stride_or_alignment_constraint")
        # PAD channel pad can also coexist with missing POINTWISE; preserve both clues.
        pad_kind = _inserted_entry_pad_kind(name, desc)
        if pad_kind and op == OpType.PAD and "channel_pad_requires_cpu_fallback" not in fallback_reasons:
            fallback_reasons.append("channel_pad_requires_cpu_fallback")
    if not fallback_reasons:
        fallback_reasons.append("cpu_fallback_unknown_reason")
    if fallback_reasons or hybrid_reasons:
        meta["reason_provenance"] = "inferred_from_package_layer_fields_and_runner_mirror"
    return "cpu", fallback_reasons, hybrid_reasons, meta


# Main Structural Profile -------------------------------------------------------------------------

def compile_entry(
    entry: ModelEntry,
    hw_config: HardwareConfig,
    *,
    output_pkg_path: str | Path | None = None,
    output_meta_json_path: str | Path | None = None,
    auto_materialize: bool = True,
    cache_dir: str | Path | None = None,
) -> tuple[CompiledPackage, float, Path]:
    onnx_path = resolve_onnx_path(entry, auto_materialize=auto_materialize, cache_dir=cache_dir)
    t0 = time.perf_counter()
    compiled = compile_onnx_to_package(
        str(onnx_path),
        hw_config=hw_config,
        output_pkg_path=str(output_pkg_path) if output_pkg_path else None,
        output_meta_json_path=str(output_meta_json_path) if output_meta_json_path else None,
    )
    elapsed = time.perf_counter() - t0
    return compiled, elapsed, onnx_path


def _tensor_shape_info(t: TensorIR | None) -> dict[str, Any] | None:
    if t is None:
        return None
    return {
        "name": t.name,
        "shape_nhwc": [int(v) for v in t.shape_nhwc],
        "logical_shape": [int(v) for v in t.logical_shape] if t.logical_shape is not None else None,
        "orig_nchw_shape": [int(v) for v in t.orig_nchw_shape] if t.orig_nchw_shape is not None else None,
        "dtype": t.dtype.name,
        "quant_scheme": t.quant_scheme.name,
        "zero_point": int(t.zero_point),
        "scale": float(np_scale(t.scale)),
        "nbytes": int(t.nbytes),
    }


def np_scale(scale: Any) -> float:
    try:
        arr = scale if hasattr(scale, "reshape") else None
        if arr is not None:
            flat = arr.reshape(-1)
            return float(flat[0]) if flat.size else 1.0
        return float(scale)
    except Exception:
        return 1.0


def _layer_ops(desc: LayerDesc, cfg: HardwareConfig) -> dict[str, int]:
    ops = compute_layer_ops([desc], tile_m=int(cfg.tile_m))
    return {k: int(v) for k, v in ops.items()}


def profile_structure(
    compiled: CompiledPackage,
    hw_config: HardwareConfig,
    *,
    entry: ModelEntry | None = None,
    compile_elapsed_s: float | None = None,
    onnx_path: Path | str | None = None,
    config_desc: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the ``compile``, ``layers`` and ``ir_trace`` sections of a profile."""
    graph_ir: GraphIR = compiled.graph_ir
    lowered = compiled.lowered
    hdr = compiled.header
    descs = list(lowered.layer_descs)
    names = list(lowered.layer_names)
    # `layout_normalize_full` is authoritative for the final canonical descriptor
    # flags/geometry (e.g. `FLATTEN_RESHAPE` `IN_PLACE_ALIAS` is re-proven against the
    # final tensor descriptors after lowering's conservative pre-normalization estimate).
    # Mirror the emitted plan descriptors here so structural/runner-plan metrics match
    # what the runtime actually executes instead of stale lowering hints.
    normalized = getattr(compiled, "normalized_layout", None)
    normalized_steps = tuple(getattr(normalized, "steps", ()) or ())
    if normalized_steps and len(normalized_steps) == len(descs):
        descs = [step.layer_desc for step in normalized_steps]
        names = [str(step.name) for step in normalized_steps]

    ir_by_name: dict[str, LayerIR] = {}
    for ly in graph_ir.layers:
        ir_by_name.setdefault(ly.name, ly)
    ir_names = {ly.name for ly in graph_ir.layers}
    lowered_names = set(names)

    plan = compute_runner_plan(descs, hw_config)
    kinds = plan["layer_kinds"]
    layers: list[dict[str, Any]] = []
    all_fallback_counts: Counter[str] = Counter()
    all_hybrid_counts: Counter[str] = Counter()
    op_counts_lowered: Counter[str] = Counter()
    quant_schemes: Counter[str] = Counter()
    boundary_ops: list[dict[str, Any]] = []
    weight_quant_summary = {
        "w4_layers": 0,
        "int4_weight_layers": 0,
        "uint4_weight_layers": 0,
        "uint8_weight_layers": 0,
        "int8_weight_layers": 0,
        "group_quant_layers": 0,
        "group_sizes": [],
        "asym_weight_zp_layers": 0,
        "per_channel_layers": 0,
        "fused_lut_layers": 0,
        "spatial_im2col_layers": 0,
        "im2col_needed_layers": 0,
        "cpu_only_op_layers": 0,
    }
    group_sizes_set: set[int] = set()
    op_counts_ir: Counter[str] = Counter(ly.op_type.name for ly in graph_ir.layers)

    for idx, (desc, name, kind) in enumerate(zip(descs, names, kinds)):
        ir_layer = ir_by_name.get(name)
        in_t = graph_ir.tensors.get(ir_layer.inputs[0]) if (ir_layer and ir_layer.inputs) else None
        out_t = graph_ir.tensors.get(ir_layer.output) if ir_layer else None
        exec_cls, fb_reasons, hyb_reasons, meta = _classify_layer(desc, name, ir_layer, hw_config)
        op_name = meta["op_name"]
        op_counts_lowered[op_name] += 1
        quant_schemes[meta["quant_scheme"]] += 1
        for r in fb_reasons:
            all_fallback_counts[r] += 1
        for r in hyb_reasons:
            all_hybrid_counts[r] += 1

        # Keep the canonical runner-plan kind (noop/hybrid/cpu/pure_hw) as an extra column.
        ops = _layer_ops(desc, hw_config)
        logical_ops = int(ops.get("logical_ops_per_inf", 0))
        padded_ops = int(ops.get("padded_ops_per_inf", 0))
        layer_ratio = (padded_ops / logical_ops) if logical_ops > 0 else None

        is_boundary = (
            name.startswith("entry_ch_align_pad") or
            name.startswith("entry_tf_stride_pad") or
            meta["op"] in BOUNDARY_OP_TYPES
        )

        if meta["is_w4"]:
            weight_quant_summary["w4_layers"] += 1
            if int(desc.w_dtype) == int(DType.INT4):
                weight_quant_summary["int4_weight_layers"] += 1
            if int(desc.w_dtype) == int(DType.UINT4):
                weight_quant_summary["uint4_weight_layers"] += 1
        elif int(desc.w_dtype) == int(DType.UINT8):
            weight_quant_summary["uint8_weight_layers"] += 1
        elif int(desc.w_dtype) == int(DType.INT8):
            weight_quant_summary["int8_weight_layers"] += 1
        if meta["group_quant"]:
            weight_quant_summary["group_quant_layers"] += 1
            group_sizes_set.add(meta["group_size"])
        if meta["asym_weight_zp"]:
            weight_quant_summary["asym_weight_zp_layers"] += 1
        if meta["per_channel"]:
            weight_quant_summary["per_channel_layers"] += 1
        if meta["fused_lut"]:
            weight_quant_summary["fused_lut_layers"] += 1
        if meta["spatial_im2col"]:
            weight_quant_summary["spatial_im2col_layers"] += 1
        if meta["im2col_needed"]:
            weight_quant_summary["im2col_needed_layers"] += 1
        if meta["op"] in CPU_ONLY_OPS:
            weight_quant_summary["cpu_only_op_layers"] += 1

        layer_rec: dict[str, Any] = {
            "index": idx,
            "name": name,
            "op": op_name,
            "op_type": int(desc.op_type),
            "act_type": _act_name(desc.act_type),
            "execution_class": exec_cls,
            "runner_layer_kind": kind,
            "is_hw_accelerated": bool(meta["flags"] & int(LayerFlags.HW_ACCELERATED)),
            "is_boundary_op": bool(is_boundary),
            "fallback_reasons": fb_reasons,
            "hybrid_reasons": hyb_reasons,
            "reasons": fb_reasons + hyb_reasons,
            "reason_provenance": meta.get("reason_provenance"),
            "flags": list(meta["flag_names"]),
            "flags_raw": int(meta["flags"]),
            "in_dtype": meta["in_dtype"],
            "w_dtype": meta["w_dtype"],
            "out_dtype": meta["out_dtype"],
            "pre_lut_dtype": meta["pre_lut_dtype"],
            "quant_scheme": meta["quant_scheme"],
            "quant_scheme_code": meta["quant_scheme_code"],
            "weight_quant": {
                "is_w4": meta["is_w4"],
                "is_uint4": meta["is_uint4"],
                "group_quant": meta["group_quant"],
                "group_size": meta["group_size"],
                "asym_weight_zp": meta["asym_weight_zp"],
                "per_channel": meta["per_channel"],
                "in_onchip": meta["in_onchip"],
                "in2_onchip": meta["in2_onchip"],
                "out_onchip": meta["out_onchip"],
            },
            "in_c": int(desc.in_c),
            "out_c": int(desc.out_c),
            "in_h": int(desc.in_h),
            "in_w": int(desc.in_w),
            "out_h": int(desc.out_h),
            "out_w": int(desc.out_w),
            "input_shape_nhwc": [int(desc.in_h), int(desc.in_w), int(desc.in_c)],
            "output_shape_nhwc": [int(desc.out_h), int(desc.out_w), int(desc.out_c)],
            "m_pad": int(desc.m_padded),
            "n_pad": int(desc.n_padded),
            "k_pad": int(desc.k_padded),
            "m_padded": int(desc.m_padded),
            "n_padded": int(desc.n_padded),
            "k_padded": int(desc.k_padded),
            "kernel": meta["kernel"],
            "pads": meta["pads"],
            "dilations": meta["dilations"],
            "group": meta["group"],
            "in_arena_off": int(desc.in_arena_off),
            "in2_arena_off": int(desc.in2_arena_off),
            "out_arena_off": int(desc.out_arena_off),
            "weight_pkg_off": int(desc.weight_pkg_off),
            "epilogue_pkg_off": int(desc.epilogue_pkg_off),
            "in_zp": int(desc.in_zp),
            "out_zp": int(desc.out_zp),
            "clamp_min": int(desc.clamp_min),
            "clamp_max": int(desc.clamp_max),
            "fused_lut": meta["fused_lut"],
            "spatial_im2col": meta["spatial_im2col"],
            "im2col_needed": meta["im2col_needed"],
            "in_place_alias": bool(meta["flags"] & int(LayerFlags.IN_PLACE_ALIAS)),
            "layout": {
                "strided_in": bool(meta["flags"] & int(LayerFlags.STRIDED_IN)),
                "strided_out": bool(meta["flags"] & int(LayerFlags.STRIDED_OUT)),
                "pad64_in": bool(meta["flags"] & int(LayerFlags.PAD64_IN)),
                "pad64_out": bool(meta["flags"] & int(LayerFlags.PAD64_OUT)),
                "tile_blocked_in": bool(meta["flags"] & int(LayerFlags.TILE_BLOCKED_IN)),
                "tile_blocked_out": bool(meta["flags"] & int(LayerFlags.TILE_BLOCKED_OUT)),
                "broadcast_in2": bool(meta["flags"] & int(LayerFlags.BROADCAST_IN2)),
                "transpose_b": bool(meta["flags"] & int(LayerFlags.TRANSPOSE_B)),
                "in_onchip": meta["in_onchip"],
                "in2_onchip": meta["in2_onchip"],
                "out_onchip": meta["out_onchip"],
            },
            "logical_ops": logical_ops,
            "padded_ops": padded_ops,
            "padded_ratio": layer_ratio,
            "pad_ops": {
                "logical_macs_per_inf": int(ops.get("logical_macs_per_inf", 0)),
                "padded_macs_per_inf": int(ops.get("padded_macs_per_inf", 0)),
                "logical_pw_ops": int((logical_ops - 2 * int(ops.get("logical_macs_per_inf", 0)))),
                "padded_pw_ops": int((padded_ops - 2 * int(ops.get("padded_macs_per_inf", 0)))),
            },
            "ir_present": bool(ir_layer is not None),
            "ir_inputs": list(ir_layer.inputs) if ir_layer else None,
            "ir_output": ir_layer.output if ir_layer else None,
            "ir_input_shapes": [
                _tensor_shape_info(graph_ir.tensors.get(inp)) for inp in (ir_layer.inputs if ir_layer else [])
            ],
            "ir_output_shape": _tensor_shape_info(out_t),
            "ir_input_shapes_nhwc": [
                [int(v) for v in graph_ir.tensors[inp].shape_nhwc]
                for inp in (ir_layer.inputs if ir_layer else [])
                if inp in graph_ir.tensors
            ],
            "ir_output_shape_nhwc": [int(v) for v in out_t.shape_nhwc] if out_t is not None else None,
            "in_scale": float(ir_layer.in1_scale) if ir_layer else None,
            "out_scale": float(ir_layer.out_scale) if ir_layer else None,
        }
        layers.append(layer_rec)

        if is_boundary:
            boundary_ops.append({
                "index": idx,
                "name": name,
                "op": op_name,
                "execution_class": exec_cls,
                "reasons": fb_reasons + hyb_reasons,
            })

    model_ops = compute_layer_ops(descs, tile_m=int(hw_config.tile_m))
    logical_ops = int(model_ops["logical_ops_per_inf"])
    padded_ops = int(model_ops["padded_ops_per_inf"])
    padding_ratio = (padded_ops / logical_ops) if logical_ops > 0 else None

    io_bindings_dicts: list[dict[str, Any]] = []
    input_prepack_bindings: list[dict[str, Any]] = []
    for b in compiled.io_bindings:
        ndim = max(1, min(4, int(b.ndim)))
        shape = [int(b.shape0), int(b.shape1), int(b.shape2), int(b.shape3)][:ndim]
        prepack_kind = int(getattr(b, "prepack_kind", IO_PREPACK_NONE))
        prepack_req = io_binding_requires_prepack(b)
        storage_b = io_binding_storage_bytes(b) if prepack_req else int(b.byte_size)
        elem_b = dtype_element_bytes(int(b.dtype))
        logical_ch = int(io_binding_logical_channels(b))
        padded_ch = int(getattr(b, "row_stride_bytes", 0) // elem_b) if elem_b > 0 else 0
        rec = {
            "name": b.name,
            "direction": int(b.direction),
            "dtype": _dtype_name(b.dtype),
            "dtype_code": int(b.dtype),
            "zp": int(b.zp),
            "scale": float(b.scale),
            "ndim": ndim,
            "shape": shape,
            "layout": {0: "RAW", 1: "NCHW", 2: "NCL"}.get(int(b.layout), f"LAYOUT_{int(b.layout)}"),
            "layout_code": int(b.layout),
            "arena_offset": int(b.arena_offset),
            "byte_size": int(b.byte_size),
            "row_stride_bytes": int(b.row_stride_bytes),
            "prepack_kind": prepack_kind,
            "prepack_kind_name": IO_PREPACK_KIND_NAMES.get(prepack_kind, f"PREPACK_{prepack_kind}"),
            "prepack_pad_value": int(getattr(b, "prepack_pad_value", 0)) & 0xFF,
            "prepack_flags": int(getattr(b, "prepack_flags", 0)) & 0xFF,
            "storage_bytes": int(storage_b),
            "logical_channels": logical_ch,
            "logical_rows": int(io_binding_logical_rows(b)),
            "padded_channels": padded_ch,
            "channel_expansion": round(float(padded_ch) / float(logical_ch), 6) if logical_ch > 0 and padded_ch else None,
        }
        io_bindings_dicts.append(rec)
        if int(b.direction) in (int(IO_DIR_INPUT), int(IO_DIR_STATE_INOUT)) and prepack_req:
            input_prepack_bindings.append({
                "name": b.name,
                "prepack_kind": prepack_kind,
                "prepack_kind_name": IO_PREPACK_KIND_NAMES.get(prepack_kind, f"PREPACK_{prepack_kind}"),
                "prepack_pad_value": rec["prepack_pad_value"],
                "logical_channels": logical_ch,
                "padded_channels": padded_ch,
                "channel_expansion": rec["channel_expansion"],
                "logical_bytes": int(b.byte_size),
                "storage_bytes": int(storage_b),
                "row_stride_bytes": int(b.row_stride_bytes),
                "logical_shape": shape,
                "layout": rec["layout"],
                "logical_rows": rec["logical_rows"],
            })

    primary_in_rec = next(
        (r for r in io_bindings_dicts if r["direction"] in (int(IO_DIR_INPUT), int(IO_DIR_STATE_INOUT))),
        None,
    )
    input_storage_bytes = int(primary_in_rec["storage_bytes"]) if primary_in_rec else int(hdr.input_bytes)
    input_prepack_summary = {
        "required": bool(input_prepack_bindings),
        "bindings": input_prepack_bindings,
        "input_storage_bytes": input_storage_bytes,
        "input_logical_bytes": int(primary_in_rec["byte_size"]) if primary_in_rec else int(hdr.input_bytes),
        "note": (
            "v6 input prepack (LCP2 IO records): runtime/session/emulator prepack logical input rows into "
            "padded internal arena rows (trailing channels filled with input zero-point). No graph CPU PAD layer."
        ) if input_prepack_bindings else "No input prepack required (logical bytes == internal storage).",
    }

    inserted_layers = [n for n in names if n not in ir_names]
    removed_ir_layers = [ly.name for ly in graph_ir.layers if ly.name not in lowered_names]
    ir_trace = {
        "graph_name": graph_ir.name,
        "num_ir_layers": len(graph_ir.layers),
        "num_lowered_layers": len(descs),
        "num_ir_tensors": len(graph_ir.tensors),
        "op_counts_ir": dict(sorted(op_counts_ir.items())),
        "op_counts_lowered": dict(sorted(op_counts_lowered.items())),
        "inserted_layers": inserted_layers,
        "fused_or_removed_ir_layers": removed_ir_layers,
        "input_names": list(lowered.input_names) if lowered.input_names else [graph_ir.input_name],
        "output_names": list(lowered.output_names) if lowered.output_names else [graph_ir.output_name],
        "input_nchw_shape": [int(v) for v in lowered.input_nchw_shape],
        "output_shape": [int(v) for v in lowered.output_shape],
        "input_is_float": list(graph_ir.input_is_floats or [graph_ir.input_is_float]),
        "output_is_float": list(graph_ir.output_is_floats or [graph_ir.output_is_float]),
        "input_dtype": DType(int(lowered.input_dtype)).name,
        "output_dtype": DType(int(lowered.output_dtype)).name,
        "input_scale": float(lowered.input_scale),
        "input_zp": int(lowered.input_zp),
        "output_scale": float(lowered.output_scale),
        "output_zp": int(lowered.output_zp),
        "num_io_bindings": len(compiled.io_bindings),
        "num_inputs": sum(1 for b in compiled.io_bindings if int(b.direction) in (0, 2)),
        "num_outputs": sum(1 for b in compiled.io_bindings if int(b.direction) in (1, 2)),
        "io_bindings": io_bindings_dicts,
        "input_prepack": input_prepack_summary,
    }

    compile_summary: dict[str, Any] = {
        "status": "ok",
        "elapsed_s": round(float(compile_elapsed_s), 6) if compile_elapsed_s is not None else None,
        "pkg_bytes": len(compiled.pkg_bytes),
        "num_layers": int(hdr.num_layers),
        "hw_layers": int(plan["hw_layers"]),
        "pure_hw_layers": int(plan["pure_hw_layers"]),
        "hybrid_layers": int(plan["hybrid_layers"]),
        "cpu_fallback_layers": int(plan["cpu_fallback_layers"]),
        "alias_layers": int(plan["alias_layers"]),
        "num_steps": int(plan["num_steps"]),
        "hw_segments": int(plan["hw_segments"]),
        "hybrid_steps": int(plan["hybrid_steps"]),
        "cpu_steps": int(plan["cpu_steps"]),
        "hw_submission_estimate": int(plan["hw_submission_estimate"]),
        "estimated_total_tile_descriptors": int(plan["estimated_total_tile_descriptors"]),
        "pure_hw_single_seg": bool(plan["pure_hw_single_seg"]),
        "steps": plan["steps"],
        "logical_macs_per_inf": int(model_ops["logical_macs_per_inf"]),
        "padded_macs_per_inf": int(model_ops["padded_macs_per_inf"]),
        "logical_ops_per_inf": logical_ops,
        "padded_ops_per_inf": padded_ops,
        "padded_ratio": padding_ratio,
        "logical_w4_macs_per_inf": int(model_ops["logical_w4_macs_per_inf"]),
        "padded_w4_macs_per_inf": int(model_ops["padded_w4_macs_per_inf"]),
        "arena_bytes": int(lowered.arena_bytes),
        "scratch_offset": int(lowered.scratch_offset),
        "scratch_bytes": int(lowered.scratch_bytes),
        "onchip_bytes_used": int(lowered.onchip_bytes_used),
        "required_onchip_kb": int(lowered.required_onchip_kb),
        "weights_bytes": int(hdr.weights_bytes),
        "epilogue_bytes": int(hdr.epilogue_bytes),
        "input_bytes": int(hdr.input_bytes),
        "input_storage_bytes": int(input_storage_bytes),
        "input_prepack_required": bool(input_prepack_bindings),
        "input_prepack": input_prepack_summary,
        "output_bytes": int(hdr.output_bytes),
        "input_offset": int(hdr.input_offset),
        "output_offset": int(hdr.output_offset),
        "weights_offset": int(hdr.weights_offset),
        "epilogue_offset": int(hdr.epilogue_offset),
        "required_features": HWFeature.format_expr(lowered.required_features),
        "required_feature_mask": int(lowered.required_features),
        "config_feature_mask": int(hw_config.feature_mask),
        "features": hw_config.features_expr,
        "input_dtype": DType(int(lowered.input_dtype)).name,
        "output_dtype": DType(int(lowered.output_dtype)).name,
        "input_nchw_shape": [int(v) for v in lowered.input_nchw_shape],
        "output_shape": [int(v) for v in lowered.output_shape],
        "input_scale": float(lowered.input_scale),
        "input_zp": int(lowered.input_zp),
        "output_scale": float(lowered.output_scale),
        "output_zp": int(lowered.output_zp),
        "num_inputs": ir_trace["num_inputs"],
        "num_outputs": ir_trace["num_outputs"],
        "num_io_bindings": len(compiled.io_bindings),
        "op_counts_lowered": dict(sorted(op_counts_lowered.items())),
        "quant_schemes": dict(sorted(quant_schemes.items())),
        "weight_quant": {
            **weight_quant_summary,
            "group_sizes": sorted(group_sizes_set),
        },
        "boundary_ops": boundary_ops,
        "cpu_fallback_reasons": dict(sorted(all_fallback_counts.items())),
        "hybrid_reasons": dict(sorted(all_hybrid_counts.items())),
        "io_bindings": io_bindings_dicts,
    }

    return {
        "compile": compile_summary,
        "layers": layers,
        "ir_trace": ir_trace,
    }


__all__ = [
    "CPU_ONLY_OPS",
    "BOUNDARY_OP_TYPES",
    "compile_entry",
    "compute_runner_plan",
    "profile_structure",
]
