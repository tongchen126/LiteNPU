#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Deterministic compiler diagnostics, padded-op statistics, and constraint metadata (Phase 4).

This module bridges ``LoweredProgram``/``GraphIR``/``HardwareConfig`` to the schema-v1
``CompileDiagnostics`` contract in :mod:`litenpu.compiler.diagnostics`:

  * :func:`build_compile_diagnostics` builds deterministic per-layer/wholegraph execution
    classification, fallback reason codes, operation counts, padded-op stats, pass diagnostics,
    and MF-04/05/06/09/10/12 metadata-only constraint records.
  * :func:`compute_padded_op_stats` splits logical, effective-row, N-K padded, full tile-padded,
    and raw-ONNX counts (counts only; derived ratios are in-memory helpers only and never
    serialized).
  * :func:`write_diagnostics_json` writes deterministic schema-v1 JSON (sorted keys, no NaN/Inf,
    and derived ratio keys are rejected on load by ``CompileDiagnostics.from_dict``).
  * :class:`StrictHWError` / :func:`strict_hw_violations` implement ``--strict-hw`` rejection
    without silent CPU downgrade.

No RTL/feature implementation lives here; MF-04/05/06/09/10/12 records are metadata/diagnostics
only and never claim H1/H2/H3 hardware capabilities.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
from typing import Any, Iterable, Mapping

from litenpu.common import (
    DType,
    HWFeature,
    HardwareConfig,
    LayerFlags,
    LOWBIT_GROUP_SIZES,
    OpType,
    TRANSPOSE_SUBOP_MAT2D,
    TRANSPOSE_SUBOP_SWAP_MID,
    align_up,
)
from litenpu.compiler import capabilities
from litenpu.compiler import geometry
from litenpu.compiler.diagnostics import (
    CompileDiagnostics,
    ExecutionClass,
    LayerDiagnostic,
    SCHEMA_VERSION,
    validate_diagnostics,
)


STRICT_HW_EXIT_CODE = 2
COMPILE_ERROR_EXIT_CODE = 2

_MAC_OPS = frozenset({
    OpType.GEMM,
    OpType.CONV2D,
    OpType.DEPTHWISE_CONV2D,
    OpType.BATCHED_MATMUL,
    OpType.CONV_TRANSPOSE2D,
})
_NORM_OPS = frozenset({OpType.LAYERNORM, OpType.RMSNORM, OpType.SOFTMAX})
_POINTWISE_SIMPLE_OPS = frozenset({
    OpType.MAXPOOL2D,
    OpType.AVGPOOL2D,
    OpType.GLOBAL_AVGPOOL2D,
    OpType.GLOBAL_MAXPOOL2D,
    OpType.ELEMWISE_ADD,
    OpType.ELEMWISE_MUL,
    OpType.LUT_ACT,
})
_METADATA_CPU_OPS = frozenset({
    OpType.NOP,
    OpType.FLATTEN_RESHAPE,
})


# Helpers ------------------------------------------------------------------------------------------

def _coerce_hw_config(lowered: Any, hw_config: Any) -> HardwareConfig:
    cfg = hw_config
    if cfg is None:
        cfg = getattr(lowered, "hw_config", None)
    if cfg is None:
        cfg = HardwareConfig()
    if isinstance(cfg, geometry.GeometryRules):
        cfg = cfg.to_hw_config()
    if not isinstance(cfg, HardwareConfig):
        raise TypeError(f"hw_config must be HardwareConfig or GeometryRules, got {type(cfg).__name__}.")
    geometry.validate_geometry(cfg)
    return cfg


def _op_type_of(item: Any, fallback: Any = None) -> OpType | None:
    raw = getattr(item, "op_type", fallback)
    if raw is None:
        return None
    if isinstance(raw, OpType):
        return raw
    try:
        return OpType(int(raw))
    except (TypeError, ValueError):
        return None


def _op_name_of(item: Any, fallback: Any = None) -> str:
    op = _op_type_of(item, fallback)
    if op is not None:
        return op.name
    raw = getattr(item, "op_type", fallback)
    return "" if raw is None else str(raw)


def _effective_layers(lowered: Any) -> tuple[Any, ...]:
    return tuple(getattr(lowered, "effective_layers", ()) or ())


def _layer_descs(lowered: Any) -> tuple[Any, ...]:
    return tuple(getattr(lowered, "layer_descs", ()) or ())


def _layer_names(lowered: Any, count: int) -> tuple[str, ...]:
    names = tuple(getattr(lowered, "layer_names", ()) or ())
    if len(names) >= count:
        return names[:count]
    out = list(names)
    for idx in range(len(out), count):
        out.append(f"layer_{idx}")
    return tuple(out)


def _source_op_indices(lowered: Any, layers: tuple[Any, ...]) -> tuple[int, ...]:
    precomputed = tuple(getattr(lowered, "layer_source_op_indices", ()) or ())
    if len(precomputed) >= len(layers):
        return tuple(int(v) for v in precomputed[:len(layers)])
    out = []
    for idx, layer in enumerate(layers):
        src = getattr(layer, "source_op_index", 0xFFFF)
        try:
            out.append(int(src))
        except (TypeError, ValueError):
            out.append(0xFFFF)
    return tuple(out)


def _desc_flag(desc: Any | None, flag: LayerFlags) -> bool:
    if desc is None:
        return False
    try:
        return bool(int(getattr(desc, "flags", 0)) & int(flag))
    except (TypeError, ValueError):
        return False


def _int_attr(obj: Any, name: str, default: int = 0) -> int:
    try:
        val = getattr(obj, name, default)
        if val is None:
            return int(default)
        return int(val)
    except (TypeError, ValueError):
        return int(default)


def _pair_attr(obj: Any, name: str, default: tuple[int, int]) -> tuple[int, int]:
    val = getattr(obj, name, default)
    try:
        items = tuple(int(v) for v in val)
        if len(items) >= 2:
            return items[0], items[1]
    except (TypeError, ValueError):
        pass
    return default


def _layer_kernel(layer: Any, desc: Any | None = None) -> tuple[int, int]:
    kh, kw = _pair_attr(layer, "kernel_shape", (1, 1))
    if kh <= 0 or kw <= 0:
        if desc is not None and hasattr(desc, "unpack_kernel"):
            try:
                ukh, ukw, _, _ = desc.unpack_kernel()
                kh = max(1, int(ukh))
                kw = max(1, int(ukw))
            except Exception:
                pass
    return max(1, kh), max(1, kw)


def _layer_group(layer: Any) -> int:
    return max(1, _int_attr(layer, "group", 1))


def _logical_dims(layer: Any, desc: Any | None, hw_config: HardwareConfig, *, is_hw: bool) -> dict[str, int]:
    """Return logical/effective/padded M/N/K dimensions for one lowered layer."""
    op = _op_type_of(layer, getattr(desc, "op_type", None))
    out_h = max(0, _int_attr(layer, "out_h", 1))
    out_w = max(0, _int_attr(layer, "out_w", 1))
    out_c = max(0, _int_attr(layer, "out_c", 1))
    in_h = max(0, _int_attr(layer, "in_h", 1))
    in_w = max(0, _int_attr(layer, "in_w", 1))
    in_c = max(0, _int_attr(layer, "in_c", 1))
    kh, kw = _layer_kernel(layer, desc)

    m_log = out_h * out_w
    n_log = out_c
    k_log = in_c
    batch = 1
    if op == OpType.CONV2D:
        groups = _layer_group(layer)
        c_in_g = max(1, in_c // groups) if in_c > 0 else 1
        k_log = kh * kw * c_in_g
    elif op == OpType.DEPTHWISE_CONV2D:
        k_log = kh * kw
    elif op == OpType.BATCHED_MATMUL:
        batch = max(1, _int_attr(layer, "batch_count", 1))
        m_per = (
            in_w
            if (batch > 1 and in_h == batch and out_h == batch)
            else (out_h * out_w)
        )
        m_log = batch * max(1, m_per)
        k_log = in_c
    elif op == OpType.CONV_TRANSPOSE2D:
        groups = _layer_group(layer)
        c_in_g = max(1, in_c // groups) if in_c > 0 else 1
        if not bool(getattr(layer, "deconv_interleave", False)):
            k_log = kh * kw * c_in_g
        else:
            k_log = in_c
    m_eff = m_log
    if is_hw and desc is not None:
        m_pad = max(m_eff, _int_attr(desc, "m_padded", m_eff))
        n_pad = max(n_log, _int_attr(desc, "n_padded", n_log))
        k_desc = _int_attr(desc, "k_padded", k_log)
        # Depthwise lowering packs `k_padded = align_up(kh*kw, tile_k)` but RTL/accounting
        # executes only `kh*kw` tap MACs per output element (matches `compute_layer_ops`).
        k_pad = max(k_log, k_desc) if op != OpType.DEPTHWISE_CONV2D else k_log
    else:
        m_pad = m_eff
        n_pad = n_log
        k_pad = k_log
    return {
        "m_logical": int(m_log),
        "m_effective": int(m_eff),
        "m_padded": int(m_pad),
        "n_logical": int(n_log),
        "n_padded": int(n_pad),
        "k_logical": int(k_log),
        "k_padded": int(k_pad),
        "batch": int(batch),
    }


def _op_counts(
    layer: Any,
    desc: Any | None,
    hw_config: HardwareConfig,
    geo: geometry.GeometryRules,
    *,
    is_hw: bool,
) -> dict[str, int]:
    """Compute logical/effective-row/N-K padded/full padded MAC+OP counts for one layer."""
    op = _op_type_of(layer, getattr(desc, "op_type", None))
    dims = _logical_dims(layer, desc, hw_config, is_hw=is_hw)
    m_log, m_eff, m_pad = dims["m_logical"], dims["m_effective"], dims["m_padded"]
    n_log, n_pad = dims["n_logical"], dims["n_padded"]
    k_log, k_pad = dims["k_logical"], dims["k_padded"]

    macs_logical = 0
    macs_eff = 0
    macs_nk = 0
    macs_pad = 0
    pw_ops = 0
    kind = "pointwise"

    if op in _MAC_OPS:
        kind = "mac"
        macs_logical = int(m_log) * int(n_log) * int(k_log)
        macs_eff = int(m_eff) * int(n_log) * int(k_log)
        macs_nk = int(m_eff) * int(n_pad) * int(k_pad)
        macs_pad = int(m_pad) * int(n_pad) * int(k_pad)
    elif op in _NORM_OPS:
        kind = "norm"
        out_h = max(0, _int_attr(layer, "out_h", 1))
        out_w = max(0, _int_attr(layer, "out_w", 1))
        base_m = out_h * out_w
        is_causal = (op == OpType.SOFTMAX) and bool(getattr(layer, "causal_mask", False))
        aux_u16 = _int_attr(desc, "aux_u16", 0) if desc is not None else 0
        desc_m = _int_attr(desc, "m_padded", base_m) if desc is not None else base_m
        batch = aux_u16 if ((not is_causal) and aux_u16 > 1 and desc_m != base_m) else 1
        mult_ops = 4 if op == OpType.LAYERNORM else 3
        pw_ops = int(mult_ops) * int(base_m) * int(batch) * int(n_log)
    elif op == OpType.TRANSPOSE_2D:
        kind = "pointwise"
        subop = _int_attr(layer, "transpose_subop", int(TRANSPOSE_SUBOP_MAT2D))
        if desc is not None and not hasattr(layer, "transpose_subop"):
            subop = _int_attr(desc, "reserved0", int(TRANSPOSE_SUBOP_MAT2D))
        out_h = max(0, _int_attr(layer, "out_h", 1))
        out_w = max(0, _int_attr(layer, "out_w", 1))
        out_c = max(0, _int_attr(layer, "out_c", 1))
        in_h = max(0, _int_attr(layer, "in_h", 1))
        in_w = max(0, _int_attr(layer, "in_w", 1))
        in_c = max(0, _int_attr(layer, "in_c", 1))
        if subop == int(TRANSPOSE_SUBOP_MAT2D):
            m_rows = out_c
            n_cols = in_c
            in_tot = in_h * in_w
            batch = max(1, _int_attr(layer, "batch_count", 1))
            if batch <= 1:
                batch = max(1, in_tot // max(1, m_rows))
            pw_ops = int(batch) * int(m_rows) * int(n_cols)
        else:
            pw_ops = int(out_h * out_w * out_c)
    elif op in _POINTWISE_SIMPLE_OPS:
        kind = "pointwise"
        out_h = max(0, _int_attr(layer, "out_h", 1))
        out_w = max(0, _int_attr(layer, "out_w", 1))
        out_c = max(0, _int_attr(layer, "out_c", 1))
        pw_ops = int(out_h * out_w * out_c)
    else:
        kind = "data"
        if op in _METADATA_CPU_OPS:
            if op == OpType.NOP:
                pw_ops = 0
            else:
                out_h = max(0, _int_attr(layer, "out_h", 1))
                out_w = max(0, _int_attr(layer, "out_w", 1))
                out_c = max(0, _int_attr(layer, "out_c", 1))
                pw_ops = int(out_h * out_w * out_c)
        elif op == OpType.ARGMAX:
            in_h = max(0, _int_attr(layer, "in_h", 1))
            in_w = max(0, _int_attr(layer, "in_w", 1))
            in_c = max(0, _int_attr(layer, "in_c", 1))
            pw_ops = int(in_h * in_w * in_c)
        else:
            out_h = max(0, _int_attr(layer, "out_h", 1))
            out_w = max(0, _int_attr(layer, "out_w", 1))
            out_c = max(0, _int_attr(layer, "out_c", 1))
            pw_ops = int(out_h * out_w * out_c)

    ops_scale = 2
    return {
        "kind":                           kind,
        "m_logical":                      int(m_log),
        "m_effective":                    int(m_eff),
        "m_padded":                       int(m_pad),
        "n_logical":                      int(n_log),
        "n_padded":                       int(n_pad),
        "k_logical":                      int(k_log),
        "k_padded":                       int(k_pad),
        "logical_macs":                   int(macs_logical),
        "logical_ops":                    int(ops_scale * macs_logical + pw_ops),
        "effective_row_macs":             int(macs_eff),
        "effective_row_ops":              int(ops_scale * macs_eff + pw_ops),
        "nk_padded_macs":                 int(macs_nk),
        "nk_padded_ops":                  int(ops_scale * macs_nk + pw_ops),
        "padded_macs":                    int(macs_pad),
        "padded_ops":                     int(ops_scale * macs_pad + pw_ops),
    }


def _raw_onnx_layer_count(layer: Any) -> dict[str, int]:
    """Compute raw ONNX logical MAC/OP counts from a GraphIR layer's original shapes."""
    op = _op_type_of(layer)
    out_h = max(0, _int_attr(layer, "out_h", 1))
    out_w = max(0, _int_attr(layer, "out_w", 1))
    out_c = max(0, _int_attr(layer, "out_c", 1))
    in_h = max(0, _int_attr(layer, "in_h", 1))
    in_w = max(0, _int_attr(layer, "in_w", 1))
    in_c = max(0, _int_attr(layer, "in_c", 1))
    kh, kw = _layer_kernel(layer)
    macs = 0
    ops = 0

    if op in _MAC_OPS:
        if op == OpType.GEMM:
            macs = int(out_h * out_w * out_c * in_c)
        elif op in (OpType.CONV2D, OpType.CONV_TRANSPOSE2D):
            groups = _layer_group(layer)
            c_in_g = max(1, in_c // groups) if in_c > 0 else 1
            macs = int(out_h * out_w * out_c * kh * kw * c_in_g)
        elif op == OpType.DEPTHWISE_CONV2D:
            macs = int(out_h * out_w * out_c * kh * kw)
        elif op == OpType.BATCHED_MATMUL:
            batch = max(1, _int_attr(layer, "batch_count", 1))
            m_per = (
                in_w
                if (batch > 1 and in_h == batch and out_h == batch)
                else (out_h * out_w)
            )
            macs = int(batch * max(1, m_per) * out_c * in_c)
        ops = 2 * macs
    elif op in _NORM_OPS:
        base_m = out_h * out_w
        is_causal = (op == OpType.SOFTMAX) and bool(getattr(layer, "causal_mask", False))
        batch = 1 if is_causal else max(1, _int_attr(layer, "batch_count", 1))
        mult_ops = 4 if op == OpType.LAYERNORM else 3
        ops = int(mult_ops * base_m * batch * out_c)
    elif op == OpType.TRANSPOSE_2D:
        subop = _int_attr(layer, "transpose_subop", int(TRANSPOSE_SUBOP_MAT2D))
        if subop == int(TRANSPOSE_SUBOP_MAT2D):
            m_rows = out_c
            n_cols = in_c
            in_tot = in_h * in_w
            batch = max(1, _int_attr(layer, "batch_count", 1))
            if batch <= 1:
                batch = max(1, in_tot // max(1, m_rows))
            ops = int(batch * m_rows * n_cols)
        else:
            ops = int(out_h * out_w * out_c)
    elif op in _POINTWISE_SIMPLE_OPS:
        ops = int(out_h * out_w * out_c)
    elif op == OpType.ARGMAX:
        ops = int(in_h * in_w * in_c)
    elif op == OpType.NOP:
        ops = 0
    else:
        ops = int(out_h * out_w * out_c)
    return {"raw_onnx_macs": int(macs), "raw_onnx_ops": int(ops)}


# Padded-op Statistics -----------------------------------------------------------------------------

def compute_padded_op_stats(
    graph_ir: Any,
    lowered: Any,
    hw_config: HardwareConfig | geometry.GeometryRules | None = None,
) -> dict[str, Any]:
    """Compute deterministic counts-only padded-op statistics for a lowered program.

    Metrics (per layer and totals; ratios are derived in memory only, never serialized here):

      * ``logical_*``: lowered-layer logical math ops/MACs from effective layer shapes.
      * ``effective_row_*``: math ops/MACs using effective rows ``m_eff`` (actual rows written,
        e.g. M=1 decode = 1 row) with logical N/K.
      * ``nk_padded_*``: effective rows multiplied by tile-padded N/K (isolates N/K tile padding
        without M-row tile padding; MF-09/MF-10 effective-row view).
      * ``padded_*``: full tile-padded ``m_padded * n_padded * k_padded`` HW compute accounting
        (CPU-fallback layers use logical/effective counts since no tile computation occurs).
      * ``raw_onnx_*``: raw original GraphIR logical op counts before lowering transformations
        (entry prepack channel expansion, decomposition, fusion; MF-09 raw metric).
    """
    cfg = _coerce_hw_config(lowered, hw_config)
    geo = geometry.geometry_for_hw(cfg)
    layers = _effective_layers(lowered)
    descs = _layer_descs(lowered)
    names = _layer_names(lowered, max(len(layers), len(descs)))
    src_indices = _source_op_indices(lowered, layers)

    raw_layers: list[dict[str, Any]] = []
    raw_by_src: dict[int, dict[str, int]] = {}
    graph_layers = tuple(getattr(graph_ir, "layers", ()) or ()) if graph_ir is not None else ()
    for idx, glayer in enumerate(graph_layers):
        gname = str(getattr(glayer, "name", f"raw_layer_{idx}"))
        raw_counts = _raw_onnx_layer_count(glayer)
        src_idx = getattr(glayer, "source_op_index", idx)
        try:
            src_idx_int = int(src_idx)
        except (TypeError, ValueError):
            src_idx_int = idx
        raw_layers.append({
            "source_op_index":    int(idx),
            "layer_name":         gname,
            "op_type":            _op_name_of(glayer),
            "raw_onnx_macs":      int(raw_counts["raw_onnx_macs"]),
            "raw_onnx_ops":       int(raw_counts["raw_onnx_ops"]),
        })
        raw_by_src[int(idx)] = raw_counts

    attributed_sources: set[int] = set()
    layer_records: list[dict[str, Any]] = []
    totals = {
        "logical_macs":          0,
        "logical_ops":           0,
        "effective_row_macs":    0,
        "effective_row_ops":     0,
        "nk_padded_macs":        0,
        "nk_padded_ops":         0,
        "padded_macs":           0,
        "padded_ops":            0,
        "raw_onnx_macs":         0,
        "raw_onnx_ops":          0,
    }

    for idx in range(len(layers)):
        layer = layers[idx]
        desc = descs[idx] if idx < len(descs) else None
        name = names[idx] if idx < len(names) else f"layer_{idx}"
        is_hw = _desc_flag(desc, LayerFlags.HW_ACCELERATED)
        counts = _op_counts(layer, desc, cfg, geo, is_hw=is_hw)
        src_idx = src_indices[idx] if idx < len(src_indices) else 0xFFFF
        raw_counts = None
        if src_idx in raw_by_src and src_idx not in attributed_sources:
            raw_counts = raw_by_src[src_idx]
            attributed_sources.add(src_idx)
        raw_macs = int(raw_counts["raw_onnx_macs"]) if raw_counts else 0
        raw_ops = int(raw_counts["raw_onnx_ops"]) if raw_counts else 0
        rec = {
            "layer_index":           int(idx),
            "layer_name":            str(name),
            "op_type":               _op_name_of(layer, getattr(desc, "op_type", None)),
            "source_op_index":       int(src_idx),
            "hw_accelerated":        bool(is_hw),
            "kind":                  str(counts["kind"]),
            "m_logical":             int(counts["m_logical"]),
            "m_effective":           int(counts["m_effective"]),
            "m_padded":              int(counts["m_padded"]),
            "n_logical":             int(counts["n_logical"]),
            "n_padded":              int(counts["n_padded"]),
            "k_logical":             int(counts["k_logical"]),
            "k_padded":              int(counts["k_padded"]),
            "logical_macs":          int(counts["logical_macs"]),
            "logical_ops":           int(counts["logical_ops"]),
            "effective_row_macs":    int(counts["effective_row_macs"]),
            "effective_row_ops":     int(counts["effective_row_ops"]),
            "nk_padded_macs":        int(counts["nk_padded_macs"]),
            "nk_padded_ops":         int(counts["nk_padded_ops"]),
            "padded_macs":           int(counts["padded_macs"]),
            "padded_ops":            int(counts["padded_ops"]),
            "raw_onnx_macs":         raw_macs,
            "raw_onnx_ops":          raw_ops,
        }
        layer_records.append(rec)
        for key in (
            "logical_macs", "logical_ops", "effective_row_macs", "effective_row_ops",
            "nk_padded_macs", "nk_padded_ops", "padded_macs", "padded_ops",
        ):
            totals[key] += int(rec[key])

    raw_total_macs = sum(int(r["raw_onnx_macs"]) for r in raw_layers)
    raw_total_ops = sum(int(r["raw_onnx_ops"]) for r in raw_layers)
    totals["raw_onnx_macs"] = int(raw_total_macs)
    totals["raw_onnx_ops"] = int(raw_total_ops)

    return {
        "schema_version":       SCHEMA_VERSION,
        "counts_only":          True,
        **totals,
        "layers":               layer_records,
        "raw_onnx_layers":      raw_layers,
    }


def derive_padded_op_ratios(stats: Mapping[str, Any]) -> dict[str, float]:
    """Derive in-memory ratios from counts-only padded stats (never serialized)."""
    def _ratio(num: Any, den: Any) -> float:
        try:
            n = float(num)
            d = float(den)
        except (TypeError, ValueError):
            return 0.0
        if not math.isfinite(n) or not math.isfinite(d) or d <= 0.0:
            return 0.0
        return n / d

    logical = stats.get("logical_ops", 0)
    eff = stats.get("effective_row_ops", 0)
    nk = stats.get("nk_padded_ops", 0)
    padded = stats.get("padded_ops", 0)
    raw = stats.get("raw_onnx_ops", 0)
    return {
        "effective_ratio":            _ratio(eff, logical),
        "nk_padded_ratio":            _ratio(nk, logical),
        "padded_ratio":               _ratio(padded, logical),
        "padded_to_effective_ratio":  _ratio(padded, eff),
        "raw_onnx_padded_ratio":      _ratio(padded, raw),
    }


# Constraint Metadata (MF-04/05/06/09/10/12 + NormReduce) ------------------------------------------

@dataclass(frozen=True)
class ConstraintRecord:
    """Deterministic metadata/diagnostics-only constraint record (no RTL/feature claim)."""
    code: str
    scope: str
    phase: str
    note: str
    layer_index: int | None = None
    layer_name: str = ""
    op_type: str = ""
    metadata_only: bool = True
    details: tuple[tuple[str, str], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "code":          str(self.code),
            "scope":         str(self.scope),
            "phase":         str(self.phase),
            "note":          str(self.note),
            "layer_index":   None if self.layer_index is None else int(self.layer_index),
            "layer_name":    str(self.layer_name),
            "op_type":       str(self.op_type),
            "metadata_only": bool(self.metadata_only),
            "details":       {str(k): str(v) for k, v in sorted(self.details, key=lambda kv: str(kv[0]))},
        }


def build_constraint_records(
    graph_ir: Any,
    lowered: Any,
    hw_config: HardwareConfig | geometry.GeometryRules | None = None,
) -> tuple[ConstraintRecord, ...]:
    """Build deterministic MF-04/05/06/09/10/12/NormReduce metadata-only constraint records."""
    cfg = _coerce_hw_config(lowered, hw_config)
    geo = geometry.geometry_for_hw(cfg)
    layers = _effective_layers(lowered)
    descs = _layer_descs(lowered)
    names = _layer_names(lowered, max(len(layers), len(descs)))
    stats = compute_padded_op_stats(graph_ir, lowered, hw_config=cfg)
    stat_layers = stats.get("layers", [])
    dma_bytes = int(geo.dma_bytes)
    tile_m, tile_n, tile_k = int(geo.tile_m), int(geo.tile_n), int(geo.tile_k)
    records: list[ConstraintRecord] = []

    def _add(
        code: str,
        *,
        scope: str = "layer",
        phase: str = "",
        note: str,
        layer_index: int | None = None,
        layer_name: str = "",
        op_type: str = "",
        details: Iterable[tuple[str, Any]] = (),
    ) -> None:
        records.append(ConstraintRecord(
            code=str(code),
            scope=str(scope),
            phase=str(phase),
            note=str(note),
            layer_index=layer_index,
            layer_name=str(layer_name),
            op_type=str(op_type),
            metadata_only=True,
            details=tuple((str(k), str(v)) for k, v in sorted(details, key=lambda kv: str(kv[0]))),
        ))

    for idx in range(len(layers)):
        layer = layers[idx]
        desc = descs[idx] if idx < len(descs) else None
        name = names[idx] if idx < len(names) else f"layer_{idx}"
        op = _op_type_of(layer, getattr(desc, "op_type", None))
        op_nm = op.name if op is not None else str(getattr(layer, "op_type", ""))
        stat = stat_layers[idx] if idx < len(stat_layers) else {}
        is_hw = bool(stat.get("hw_accelerated", _desc_flag(desc, LayerFlags.HW_ACCELERATED)))
        w_dtype = getattr(layer, "w_dtype", None)
        is_w4 = w_dtype in (DType.INT4, DType.UINT4)
        group_size = _int_attr(layer, "group_size", 0)
        in_c = max(0, _int_attr(layer, "in_c", 1))
        out_c = max(0, _int_attr(layer, "out_c", 1))

        # MF-04: group_size < tile_k / non-multiple (metadata/constraint only; no sub-tile RTL).
        if group_size > 0 and (group_size < tile_k or (group_size % tile_k) != 0):
            _add(
                "MF04_GROUP_SIZE_TILE_K",
                phase="MF-04",
                note=(
                    "W4 GROUP_QUANT group_size below tile_k / non-multiple requires a future "
                    "sub-tile capability (outside current H1-H3 scope); current compiler rejects or "
                    "falls back explicitly (metadata only)."
                ),
                layer_index=idx,
                layer_name=name,
                op_type=op_nm,
                details=(("group_size", group_size), ("tile_k", tile_k)),
            )

        # MF-05: sub-DMA-word SWAP_MID constraint (byte-masked DMA H1 future; no claim).
        if op == OpType.TRANSPOSE_2D:
            subop = _int_attr(layer, "transpose_subop", int(TRANSPOSE_SUBOP_MAT2D))
            if subop == int(TRANSPOSE_SUBOP_SWAP_MID) and ((in_c % dma_bytes) != 0 or not is_hw):
                _add(
                    "MF05_SWAP_MID_PARTIAL_WORD",
                    phase="MF-05",
                    note=(
                        "SWAP_MID with sub-DMA-word rows is not byte-masked by current RTL; "
                        "requires future H1 byte-masked DMA2D or explicit CPU fallback (diagnostic only)."
                    ),
                    layer_index=idx,
                    layer_name=name,
                    op_type=op_nm,
                    details=(
                        ("in_c", in_c),
                        ("dma_bytes", dma_bytes),
                        ("hw_accelerated", is_hw),
                        ("transpose_subop", subop),
                    ),
                )

        # MF-06: partial-word CONCAT/SLICE/PAD constraint metadata.
        if op in (OpType.CONCAT, OpType.SLICE, OpType.PAD):
            partial = not is_hw
            op_tag = op.name
            if op == OpType.CONCAT:
                axis = _int_attr(layer, "concat_axis", 2)
                aux_offset = _int_attr(layer, "aux_offset", 0)
                partial = partial or (axis == 2 and (
                    (aux_offset % dma_bytes) != 0 or
                    (in_c % dma_bytes) != 0 or
                    (out_c % dma_bytes) != 0
                ))
                details = (
                    ("axis", axis), ("aux_offset", aux_offset),
                    ("in_c", in_c), ("out_c", out_c), ("dma_bytes", dma_bytes),
                    ("hw_accelerated", is_hw),
                )
            elif op == OpType.SLICE:
                starts = tuple(getattr(layer, "slice_starts", (0, 0, 0)) or (0, 0, 0))
                c0 = int(starts[2]) if len(starts) > 2 else 0
                partial = partial or (
                    (c0 % dma_bytes) != 0 or (out_c % dma_bytes) != 0 or (in_c % dma_bytes) != 0
                )
                details = (
                    ("slice_c0", c0), ("in_c", in_c), ("out_c", out_c),
                    ("dma_bytes", dma_bytes), ("hw_accelerated", is_hw),
                )
            else:
                pad_channels = tuple(getattr(layer, "pad_channels", (0, 0)) or (0, 0))
                partial = partial or pad_channels != (0, 0) or (out_c % dma_bytes) != 0 or (in_c % dma_bytes) != 0
                details = (
                    ("in_c", in_c), ("out_c", out_c),
                    ("dma_bytes", dma_bytes), ("pad_channels", pad_channels),
                    ("hw_accelerated", is_hw),
                )
            code = f"MF06_PARTIAL_WORD_{op_tag}" if partial else f"MF06_DMA2D_{op_tag}_CONSTRAINT"
            note = (
                "Potential partial-word DMA2D transfer; current RTL requires DMA-word "
                "alignment or explicit CPU fallback; byte-masked DMA is a future H1 capability "
                "(metadata only)."
                if partial else
                "DMA2D op is DMA-word aligned for current hardware; partial-word byte-masked DMA "
                "remains a future H1 capability (metadata only)."
            )
            _add(
                code,
                phase="MF-06",
                note=note,
                layer_index=idx,
                layer_name=name,
                op_type=op_nm,
                details=tuple(details) + (("partial_word", int(partial)),),
            )

        # MF-09: M/N/K tile tail padding (future H2 tail masks; report effective rows/N-K).
        if op in _MAC_OPS and is_hw and stat:
            m_tail = int(stat.get("m_effective", 0)) < int(stat.get("m_padded", 0))
            n_tail = int(stat.get("n_logical", 0)) < int(stat.get("n_padded", 0))
            k_tail = int(stat.get("k_logical", 0)) < int(stat.get("k_padded", 0))
            if m_tail or n_tail or k_tail:
                _add(
                    "MF09_TILE_TAIL_PADDING",
                    phase="MF-09",
                    note=(
                        "Unaligned M/N/K tile tails are tile-padded in current HW execution; "
                        "tail masks require future H2 capability. Counts-only diagnostics report "
                        "effective-row/N-K/raw-ONNX views (metadata only)."
                    ),
                    layer_index=idx,
                    layer_name=name,
                    op_type=op_nm,
                    details=(
                        ("m_logical", stat.get("m_logical", 0)),
                        ("m_effective", stat.get("m_effective", 0)),
                        ("m_padded", stat.get("m_padded", 0)),
                        ("m_tail", int(m_tail)),
                        ("n_logical", stat.get("n_logical", 0)),
                        ("n_padded", stat.get("n_padded", 0)),
                        ("n_tail", int(n_tail)),
                        ("k_logical", stat.get("k_logical", 0)),
                        ("k_padded", stat.get("k_padded", 0)),
                        ("k_tail", int(k_tail)),
                        ("tile_m", tile_m), ("tile_n", tile_n), ("tile_k", tile_k),
                    ),
                )

        # MF-10: small-M fixed tile_m / W4 weight reload distortion (future H2 reuse).
        if is_w4 and op in _MAC_OPS and is_hw and stat:
            m_eff = int(stat.get("m_effective", 0))
            m_pad = int(stat.get("m_padded", 0))
            if m_eff > 0 and m_eff <= tile_m and (m_pad > m_eff or m_eff < tile_m):
                _add(
                    "MF10_W4_SMALL_M_TILE_PADDING",
                    phase="MF-10",
                    note=(
                        "Small-M W4 tiles reload packed weights per M tile and M-pad effective rows; "
                        "weight reuse/adaptive small-M tile requires future H2 capability (metadata only)."
                    ),
                    layer_index=idx,
                    layer_name=name,
                    op_type=op_nm,
                    details=(
                        ("m_logical", stat.get("m_logical", 0)),
                        ("m_effective", m_eff),
                        ("m_padded", m_pad),
                        ("tile_m", tile_m),
                        ("w_dtype", getattr(w_dtype, "name", str(w_dtype))),
                    ),
                )

        # MF-12: W4 group header overhead (future H2 metadata decoupling/reuse).
        if is_w4 and group_size > 0:
            n_pad = max(1, int(stat.get("n_padded", out_c or 1)))
            k_pad = max(1, int(stat.get("k_padded", 1)))
            n_tiles = (n_pad + tile_n - 1) // tile_n
            header_bytes = int(align_up(2 * tile_n, dma_bytes))
            group_count = (k_pad + group_size - 1) // group_size
            _add(
                "MF12_W4_GROUP_HEADER_OVERHEAD",
                phase="MF-12",
                note=(
                    "W4 GROUP_QUANT headers add metadata traffic per N/K tile; header decoupling/"
                    "reuse requires future H2 capability (metadata only)."
                ),
                layer_index=idx,
                layer_name=name,
                op_type=op_nm,
                details=(
                    ("group_size", group_size),
                    ("group_count", group_count),
                    ("header_bytes_per_ntile", header_bytes),
                    ("n_tiles", n_tiles),
                    ("tile_n", tile_n),
                    ("tile_k", tile_k),
                    ("hw_accelerated", is_hw),
                ),
            )

        # NormReduce constraints (MF-13 / future H3 metadata note; fused LUT unsupported).
        if op in _NORM_OPS:
            row_bytes = int(align_up(in_c, dma_bytes))
            _add(
                "NORM_REDUCE_CONSTRAINT",
                phase="MF-13",
                note=(
                    "NormReduceEngine row reductions are serial per row; multi-row/pipelined "
                    "reductions are a future H3 capability. Fused LUT is unsupported on NormReduce ops "
                    "(metadata only; no H3 claim)."
                ),
                layer_index=idx,
                layer_name=name,
                op_type=op_nm,
                details=(
                    ("in_c", in_c),
                    ("row_bytes", row_bytes),
                    ("dma_bytes", dma_bytes),
                    ("norm_max_row_bytes", int(cfg.norm_max_row_bytes)),
                    ("fused_lut", int(bool(getattr(layer, "fused_lut", False)))),
                    ("causal_mask", int(bool(getattr(layer, "causal_mask", False)))),
                    ("hw_accelerated", is_hw),
                ),
            )

    # Plan-level metadata-only marker: never claim H1-H3 capability bits.
    hw_layers = sum(1 for s in stat_layers if s.get("hw_accelerated"))
    cpu_layers = max(0, len(layers) - hw_layers)
    _add(
        "PLAN_METADATA_ONLY_H1_H3",
        scope="plan",
        phase="Phase4",
        note=(
            "H1/H2/H3 RTL enabler capabilities are not implemented or claimed in Phase 4; "
            "all MF constraint records are metadata/diagnostics only."
        ),
        details=(
            ("h1_claimed", 0),
            ("h2_claimed", 0),
            ("h3_claimed", 0),
            ("hw_layers", hw_layers),
            ("cpu_layers", cpu_layers),
        ),
    )
    if cpu_layers > 0:
        _add(
            "PLAN_HAS_CPU_FALLBACK",
            scope="plan",
            phase="Phase4",
            note="Graph contains CPU-fallback/non-HW layers; strict-hw rejects without silent downgrade.",
            details=(("cpu_layers", cpu_layers), ("total_layers", len(layers))),
        )
    return tuple(records)


def build_constraints_summary(
    graph_ir: Any,
    lowered: Any,
    hw_config: HardwareConfig | geometry.GeometryRules | None = None,
) -> dict[str, Any]:
    """Build deterministic counts/list/flags summary of metadata-only constraint records."""
    cfg = _coerce_hw_config(lowered, hw_config)
    records = build_constraint_records(graph_ir, lowered, hw_config=cfg)
    counts: dict[str, int] = {}
    for rec in records:
        counts[rec.code] = counts.get(rec.code, 0) + 1
    violation_list: list[dict[str, Any]] = []
    if graph_ir is not None:
        violation_list = [
            v.to_dict() for v in capabilities.graph_feature_violations(graph_ir, cfg)
        ]
    return {
        "schema_version":           SCHEMA_VERSION,
        "metadata_only":            True,
        "feature_claims":           {"h1": False, "h2": False, "h3": False},
        "records":                  [rec.to_dict() for rec in records],
        "counts":                   {k: int(counts[k]) for k in sorted(counts)},
        "capability_violations":    violation_list,
    }


# Pass Diagnostics / Layer Classification ----------------------------------------------------------

def _pass_diagnostics_dict(lowered: Any) -> dict[str, Any] | None:
    if lowered is None:
        return None
    to_dict_fn = getattr(lowered, "pass_diagnostics_to_dict", None)
    if callable(to_dict_fn):
        try:
            data = to_dict_fn()
            if isinstance(data, Mapping):
                return dict(data)
        except Exception:
            pass
    records = tuple(getattr(lowered, "pass_diagnostics", ()) or ())
    if not records and not hasattr(lowered, "pass_diagnostics"):
        return None
    passes: list[dict[str, Any]] = []
    for rec in records:
        if hasattr(rec, "to_dict"):
            passes.append(dict(rec.to_dict()))
        elif isinstance(rec, Mapping):
            passes.append(dict(rec))
    return {"schema_version": 1, "passes": passes, "pass_count": len(passes)}


def _classify_layer(
    layer: Any,
    desc: Any | None,
    hw_config: HardwareConfig,
    *,
    layer_index: int,
) -> dict[str, Any]:
    """Classify one lowered layer as pure HW / hybrid / CPU fallback with explicit reason codes."""
    op = _op_type_of(layer, getattr(desc, "op_type", None))
    op_nm = op.name if op is not None else _op_name_of(layer, getattr(desc, "op_type", ""))
    is_hw = _desc_flag(desc, LayerFlags.HW_ACCELERATED)
    has_im2col = _desc_flag(desc, LayerFlags.IM2COL_NEEDED)
    if is_hw:
        if has_im2col:
            return {
                "exec_class":          ExecutionClass.HYBRID.value,
                "reason_code":         "hw_with_im2col_prepass",
                "reason":              f"{op_nm} hardware layer requires CPU im2col/pad_2d prepass.",
                "fallback_reason":     "im2col_prepass",
                "steps":               2,
                "hw_submissions":      1,
                "pure_hw_single_seg":  False,
            }
        return {
            "exec_class":          ExecutionClass.PURE_HW.value,
            "reason_code":         "hw_accelerated",
            "reason":              f"{op_nm} executes as a single TileEngine hardware segment.",
            "fallback_reason":     None,
            "steps":               1,
            "hw_submissions":      1,
            "pure_hw_single_seg":  True,
        }

    # Non-HW layer: derive deterministic fallback reason from capability rules.
    if op is not None and op in _METADATA_CPU_OPS:
        return {
            "exec_class":          ExecutionClass.CPU_FALLBACK.value,
            "reason_code":         "cpu_metadata_op",
            "reason":              f"{op_nm} is a CPU metadata/zero-copy layout operation with no hardware path.",
            "fallback_reason":     "cpu_metadata_op",
            "steps":               1,
            "hw_submissions":      0,
            "pure_hw_single_seg":  False,
        }

    violations: tuple[Any, ...] = ()
    if layer is not None:
        try:
            violations = capabilities.layer_feature_violations(layer, hw_config, layer_index=layer_index)
        except Exception:
            violations = ()

    op_cap = capabilities.OPERATOR_CAPABILITIES.get(op) if op is not None else None
    if op_cap is not None and not op_cap.hw_capable:
        note = op_cap.note or f"{op_nm} has no direct TileEngine hardware path."
        return {
            "exec_class":          ExecutionClass.CPU_FALLBACK.value,
            "reason_code":         "cpu_only_op",
            "reason":              note,
            "fallback_reason":     "cpu_only_op",
            "steps":               1,
            "hw_submissions":      0,
            "pure_hw_single_seg":  False,
        }

    # Priority: missing feature -> unsupported dtype -> group/geometry/modifier -> generic predicate.
    chosen = None
    for constraint in (
        "UNSUPPORTED_GEOMETRY",
        "missing_hw_feature",
        "dtype_not_supported",
        "UNSUPPORTED_GROUP_SIZE",
        "unsupported_modifier_combination",
        "required_feature_query",
        "hw_constraints_not_met",
        "cpu_only_op",
    ):
        for violation in violations:
            if violation.constraint == constraint:
                chosen = violation
                break
        if chosen is not None:
            break
    if chosen is None and violations:
        chosen = violations[0]

    if chosen is not None:
        if chosen.constraint == "missing_hw_feature":
            reason_code = chosen.detail or f"missing_hw_feature:{op_nm}"
            if not reason_code.startswith("missing_hw_feature"):
                reason_code = f"missing_hw_feature:{reason_code}"
        elif chosen.constraint == "dtype_not_supported":
            reason_code = chosen.detail or f"unsupported_dtype:{op_nm}"
            if not reason_code.startswith("unsupported_dtype"):
                reason_code = f"unsupported_dtype:{reason_code}"
        elif chosen.constraint == "UNSUPPORTED_GROUP_SIZE":
            reason_code = f"unsupported_group_size:{op_nm}"
        elif chosen.constraint == "unsupported_modifier_combination":
            reason_code = f"unsupported_op_combination:{op_nm}"
        elif chosen.constraint == "UNSUPPORTED_GEOMETRY":
            reason_code = f"unsupported_geometry:{op_nm}"
        elif chosen.constraint == "hw_constraints_not_met":
            reason_code = chosen.detail or f"hw_constraints_not_met:{op_nm}"
        else:
            reason_code = chosen.detail or chosen.code
        return {
            "exec_class":          ExecutionClass.CPU_FALLBACK.value,
            "reason_code":         str(reason_code),
            "reason":              str(chosen.message),
            "fallback_reason":     str(reason_code),
            "steps":               1,
            "hw_submissions":      0,
            "pure_hw_single_seg":  False,
        }

    return {
        "exec_class":          ExecutionClass.CPU_FALLBACK.value,
        "reason_code":         f"hw_constraints_not_met:{op_nm}",
        "reason":              f"{op_nm} hardware capability features are present but geometry/layout constraints were not met.",
        "fallback_reason":     f"hw_constraints_not_met:{op_nm}",
        "steps":               1,
        "hw_submissions":      0,
        "pure_hw_single_seg":  False,
    }


def _structured_code_for_reason(reason_code: str) -> str:
    code = str(reason_code or "")
    if code.startswith("missing_hw_feature") or code.startswith("unsupported_geometry"):
        return capabilities.ERROR_CODE_HW_CAPS_MISMATCH
    if code.startswith("unsupported_dtype"):
        return capabilities.ERROR_CODE_UNSUPPORTED_DTYPE
    if code.startswith("unsupported_group_size"):
        return capabilities.ERROR_CODE_HW_CAPS_MISMATCH
    return capabilities.ERROR_CODE_UNSUPPORTED_OP


class StrictHWError(RuntimeError):
    """Deterministic strict-hardware rejection with attached schema-v1 diagnostics."""

    def __init__(
        self,
        diagnostics: CompileDiagnostics,
        violations: Iterable[Mapping[str, Any]],
        *,
        message: str | None = None,
    ) -> None:
        self.diagnostics = diagnostics
        self.violations = tuple(dict(v) for v in violations)
        first = self.violations[0] if self.violations else {}
        self.code = str(first.get("structured_code", first.get("code", "STRICT_HW_VIOLATION")))
        self.structured_code = self.code
        self.reason_code = str(first.get("reason_code", self.code))
        if message is None:
            parts = []
            for v in self.violations[:8]:
                parts.append(
                    f"layer {v.get('layer_index')} '{v.get('layer_name', '')}' "
                    f"({v.get('op_type', '')}): {v.get('exec_class', '')} "
                    f"reason_code={v.get('reason_code', '')} "
                    f"[{v.get('structured_code', '')}]"
                )
            if len(self.violations) > 8:
                parts.append(f"... (+{len(self.violations) - 8} more violation(s))")
            message = "strict-hw rejected non-pure-HW/unsupported compilation: " + "; ".join(parts)
        super().__init__(message)


def strict_hw_violations(
    diagnostics: CompileDiagnostics | Mapping[str, Any],
    *,
    graph_ir: Any = None,
    hw_config: HardwareConfig | None = None,
) -> list[dict[str, Any]]:
    """Return deterministic strict-hardware violations for diagnostics (empty when pure HW)."""
    diag = validate_diagnostics(diagnostics)
    violations: list[dict[str, Any]] = []
    seen: set[tuple[Any, str, str]] = set()

    for layer in diag.layers:
        if layer.exec_class == ExecutionClass.PURE_HW.value and bool(layer.pure_hw_single_seg):
            continue
        reason_code = layer.reason_code or "non_pure_hw"
        violation = {
            "layer_index":     int(layer.layer_index),
            "layer_name":      str(layer.layer_name),
            "op_type":         str(layer.op_type),
            "exec_class":      str(layer.exec_class),
            "reason_code":     str(reason_code),
            "structured_code": _structured_code_for_reason(reason_code),
            "reason":          str(layer.reason),
            "fallback_reason": None if layer.fallback_reason is None else str(layer.fallback_reason),
        }
        key = (violation["layer_index"], violation["reason_code"], violation["exec_class"])
        if key not in seen:
            seen.add(key)
            violations.append(violation)

    if graph_ir is not None and hw_config is not None:
        for v in capabilities.graph_feature_violations(graph_ir, hw_config):
            key = (v.layer_index, v.detail or v.constraint or v.code, v.constraint or v.code)
            already = any(
                item.get("layer_index") == v.layer_index and
                item.get("structured_code") == v.code
                for item in violations
            )
            if already or key in seen:
                continue
            seen.add(key)
            reason_code = v.detail or v.constraint or v.code
            if v.constraint == "missing_hw_feature" and not reason_code.startswith("missing_hw_feature"):
                reason_code = f"missing_hw_feature:{reason_code}"
            if v.constraint == "dtype_not_supported" and not reason_code.startswith("unsupported_dtype"):
                reason_code = f"unsupported_dtype:{reason_code}"
            violations.append({
                "layer_index":     None if v.layer_index is None else int(v.layer_index),
                "layer_name":      str(v.layer_name),
                "op_type":         str(v.op_type),
                "exec_class":      ExecutionClass.UNSUPPORTED.value,
                "reason_code":     str(reason_code),
                "structured_code": str(v.code),
                "reason":          str(v.message),
                "fallback_reason": str(reason_code),
            })
    return violations


# Top-Level Builder / Serialization ----------------------------------------------------------------

def build_compile_diagnostics(
    graph_ir: Any,
    lowered: Any,
    hw_config: HardwareConfig | geometry.GeometryRules | None = None,
    strict_hw: bool = False,
) -> CompileDiagnostics:
    """Build deterministic schema-v1 diagnostics from GraphIR + LoweredProgram + target config.

    Raises :class:`StrictHWError` (with attached diagnostics) when ``strict_hw=True`` and any
    layer is CPU fallback/hybrid/non-HW or required features/geometry/dtype/op are unsupported.
    """
    cfg = _coerce_hw_config(lowered, hw_config)
    layers = _effective_layers(lowered)
    descs = _layer_descs(lowered)
    count = len(layers) if layers else len(descs)
    names = _layer_names(lowered, count)
    src_indices = _source_op_indices(lowered, layers)

    padded_stats = compute_padded_op_stats(graph_ir, lowered, hw_config=cfg)
    stat_layers = padded_stats.get("layers", [])
    constraints = build_constraints_summary(graph_ir, lowered, hw_config=cfg)
    pass_diagnostics = _pass_diagnostics_dict(lowered)

    layer_diags: list[LayerDiagnostic] = []
    for idx in range(count):
        layer = layers[idx] if idx < len(layers) else None
        desc = descs[idx] if idx < len(descs) else None
        stat = stat_layers[idx] if idx < len(stat_layers) else {}
        name = names[idx] if idx < len(names) else f"layer_{idx}"
        op = _op_type_of(layer, getattr(desc, "op_type", None))
        op_nm = op.name if op is not None else _op_name_of(layer, getattr(desc, "op_type", ""))
        cls = _classify_layer(layer, desc, cfg, layer_index=idx)
        src_idx = src_indices[idx] if idx < len(src_indices) else 0xFFFF
        layer_diags.append(LayerDiagnostic(
            layer_name=name,
            layer_index=idx,
            op_type=op_nm,
            exec_class=cls["exec_class"],
            reason_code=cls["reason_code"],
            reason=cls["reason"],
            fallback_reason=cls["fallback_reason"],
            logical_ops=stat.get("logical_ops", 0),
            effective_ops=stat.get("effective_row_ops", 0),
            padded_ops=stat.get("padded_ops", 0),
            steps=cls["steps"],
            hw_submissions=cls["hw_submissions"],
            pure_hw_single_seg=cls["pure_hw_single_seg"],
            raw_onnx_ops=stat.get("raw_onnx_ops", 0),
            nk_padded_ops=stat.get("nk_padded_ops", 0),
            source_op_index=None if int(src_idx) == 0xFFFF else int(src_idx),
        ))

    graph_name = ""
    if graph_ir is not None:
        graph_name = str(getattr(graph_ir, "name", "") or "")
    if not graph_name:
        graph_name = str(getattr(lowered, "graph_name", "") or "")

    diag = CompileDiagnostics(
        schema_version=SCHEMA_VERSION,
        graph_name=graph_name,
        layers=layer_diags,
        pure_hw_single_seg=False,
        padded_op_stats=padded_stats,
        constraints=constraints,
        pass_diagnostics=pass_diagnostics,
        strict_hw_violations=None,
    )
    violations = strict_hw_violations(diag, graph_ir=graph_ir, hw_config=cfg)
    if strict_hw:
        if violations:
            diag.strict_hw_violations = violations
            diag.validate()
            raise StrictHWError(diag, violations)
        diag.strict_hw_violations = []
    diag.validate()
    return diag


def diagnostics_to_json(
    diagnostics: CompileDiagnostics | Mapping[str, Any],
    *,
    indent: int | None = 2,
) -> str:
    """Serialize validated diagnostics to deterministic schema-v1 JSON (no derived ratios)."""
    diag = validate_diagnostics(diagnostics)
    data = diag.to_dict()
    # Defensive ratio-key guard on the serialized tree before dumping.
    text = json.dumps(data, indent=indent, sort_keys=True, allow_nan=False)
    if '"effective_ratio"' in text or '_ratio"' in text:
        raise ValueError("Derived ratio keys must never be serialized in compile diagnostics JSON.")
    return text


def write_diagnostics_json(
    diagnostics: CompileDiagnostics | Mapping[str, Any] | str | os.PathLike[str],
    path: CompileDiagnostics | Mapping[str, Any] | str | os.PathLike[str],
) -> str:
    """Write deterministic validated diagnostics JSON to `path` and return the path string.

    Accepts `(diagnostics, path)` (preferred) and the swapped `(path, diagnostics)` order.
    """
    if isinstance(diagnostics, (str, os.PathLike)) and isinstance(path, (CompileDiagnostics, Mapping)):
        diagnostics, path = path, diagnostics
    if isinstance(diagnostics, (str, os.PathLike)):
        raise TypeError("write_diagnostics_json expects diagnostics or mapping as the first argument.")
    out_path = os.fspath(path)
    text = diagnostics_to_json(diagnostics)
    parent = os.path.dirname(os.path.abspath(out_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(text)
        if not text.endswith("\n"):
            f.write("\n")
    return out_path


__all__ = [
    "STRICT_HW_EXIT_CODE",
    "COMPILE_ERROR_EXIT_CODE",
    "ConstraintRecord",
    "StrictHWError",
    "compute_padded_op_stats",
    "derive_padded_op_ratios",
    "build_constraint_records",
    "build_constraints_summary",
    "strict_hw_violations",
    "build_compile_diagnostics",
    "diagnostics_to_json",
    "write_diagnostics_json",
]
