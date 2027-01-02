#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Single source of truth for activation placement, ONCHIP staging, and internal tile-blocked roots.

Implements ADR-0026 (Stage PF1 WP L2.1):

  * :class:`ActivationPlacementPlan` governs activation storage placement across external
    host-visible DDR slots (``slot 0`` INPUT / ``slot 5`` OUTPUT), internal ONCHIP scratchpad
    (``slot 4``, ``AddrSpaceID.ONCHIP = 7``), and optional DDR arena sibling (``slot 6``,
    ``AddrSpaceID.ARENA = 2``) under strict single-space-per-slot invariants.
  * Models ``frontend/dma.py::TensorDMA`` ``rd_target_match`` ONCHIP<->DDR switching drain cost:
    graph-IO ONCHIP staging defaults ON only when ``M > 1``, ``aligned_bytes <= onchip_budget``,
    and at least one pure-HW GEMM/Conv consumer reuses the activation across multiple N-tiles
    or multi-consumer fan-out (e.g. ``gate_proj + up_proj``). ``M == 1`` defaults OFF unless
    explicitly opted in via :class:`ActivationPlacementPolicy`.
  * Graph-IO ONCHIP staging (``RW-4.1``) emits strictly 1 single contiguous row-major
    ``DMA_2D_OP / COPY_2D`` step per staged root (reusing existing ``DATA_MOVE`` operators
    verified via :mod:`litenpu.compiler.operators`, zero host copy/pointer, zero
    ``OP_SET_BASE``). ``K/TK`` scatter ``COPY_2D`` reblocking on DDR graph-IO is unconditionally
    rejected.
  * External graph-IO always stays ``slot 0`` / ``slot 5`` row-major ``HOST_VISIBLE`` (never
    ONCHIP, never tile-blocked). ``STATE_INOUT`` roots are never staged to ONCHIP.
  * ``LayoutKind.TILED_BLOCKED`` (``2``) is never emitted or accepted.
  * Internal tile-blocked activation roots (``RW-3.1``) are strictly limited to internal
    pure-HW producer -> pure-HW consumer roots (``M > 1``, ``LayerFlags.TILE_BLOCKED_OUT ->
    TILE_BLOCKED_IN`` paired with ``RAW``/``ONCHIP`` + span/offset, 0 extra copy descriptors).

No module-level mutable state, no hand-maintained operator/ONNX metadata mirrors, and no
dynamic registration/callback dispatch are used.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum, IntEnum
from typing import Any, Iterable, Mapping, Sequence

from litenpu.common import (
    LITENPU_ALIGN_BYTES,
    PAD_MODE_CONSTANT,
    TRANSPOSE_SUBOP_MAT2D,
    AddrSpaceID,
    DType,
    HWFeature,
    HardwareConfig,
    LayerFlags,
    OpType,
    align_up,
    dtype_element_bytes,
)
from litenpu.compiler import operators
from litenpu.compiler import plan_schema as ps
from litenpu.compiler.capabilities import (
    bmm_can_hw,
    bmm_dims,
    conv_can_use_spatial_im2col,
    conv_or_gemm_needs_im2col,
    gather_can_hw,
    is_direct_hw_gemm_consumer,
    linear_needs_pointwise,
    norm_or_softmax_can_hw,
    spatial_dw_or_pool_can_hw,
    tensor_root_stride,
)
from litenpu.compiler.ir import LayerIR, TensorIR
from litenpu.compiler.lowering_context import (
    ArenaAllocation,
    as_name_tuple,
    freeze_mapping,
)
from litenpu.compiler.passes.concat_slice import resolve_alias_root
from litenpu.compiler.passes.transpose import transpose_can_hw


_DMA2D_MAX_ROWS = 65535
_STAGING_SHADOW_IN_PREFIX = "__litenpu_onchip_in_"
_STAGING_SHADOW_OUT_PREFIX = "__litenpu_onchip_out_"


# Errors & Closed Enumerations ---------------------------------------------------------------------

class ActivationPlacementError(ValueError):
    """Raised when a placement request or plan violates an ADR-0026 contract invariant."""

    def __init__(self, message: str, *, code: str = "INVALID_PLACEMENT") -> None:
        super().__init__(str(message))
        self.code = str(code)


class PlacementBufferSlot(IntEnum):
    """Canonical v6 buffer slot indices governed by :class:`ActivationPlacementPlan`."""
    INPUT = 0
    WEIGHTS = 1
    EPILOGUE = 2
    PARAMS = 3
    ARENA = 4
    OUTPUT = 5
    ARENA_DDR = 6


class ActivationRole(str, Enum):
    """Logical graph role of an activation root."""
    GRAPH_INPUT = "graph_input"
    GRAPH_OUTPUT = "graph_output"
    STATE_INOUT = "state_inout"
    INTERNAL = "internal"


class PlacementTier(str, Enum):
    """Physical memory tier assigned to an activation root."""
    HOST_VISIBLE_DDR = "host_visible_ddr"
    DDR_ARENA = "ddr_arena"
    ONCHIP_SCRATCHPAD = "onchip_scratchpad"


class StagingDirection(str, Enum):
    """Direction of a single contiguous row-major DMA_2D_OP/COPY_2D staging step."""
    COPY_IN = "copy_in"
    COPY_OUT = "copy_out"


class StagingStepOpChoice(str, Enum):
    """Existing ``DATA_MOVE`` operator choice for standalone pure-HW ``COPY_2D`` staging steps."""
    SLICE = "slice"
    CONCAT = "concat"

    def to_op_type(self) -> OpType:
        """Resolve choice to canonical :class:`OpType` and verify against ``spec/ops.json``."""
        op = OpType.SLICE if self == StagingStepOpChoice.SLICE else OpType.CONCAT
        meta = operators.op_metadata(op.name)
        if (
            meta is None
            or not bool(meta["hw_capable"])
            or str(meta["liveness_family"]) != "DATA_MOVE"
        ):
            raise ActivationPlacementError(
                f"Staging step op {op.name!r} is not a hardware-capable DATA_MOVE operator.",
                code="INVALID_STAGING_COPY_OP",
            )
        return op


# Operator Metadata Query Helpers (Sole Source: compiler/operators.py) -----------------------------

def _is_linear_hw_op(op_type: OpType) -> bool:
    """Return True for hardware-capable linear GEMM/Conv2D ops via generated spec metadata."""
    meta = operators.op_metadata(op_type.name)
    return bool(
        meta is not None
        and str(meta["category"]) == "linear"
        and bool(meta["hw_capable"])
    )


def _is_metadata_passthrough_op(op_type: OpType) -> bool:
    """Return True for zero-compute metadata passthrough ops (e.g. flatten/reshape, nop)."""
    meta = operators.op_metadata(op_type.name)
    return bool(
        meta is not None
        and str(meta["category"]) == "metadata"
        and bool(meta["boundary_passthrough"])
    )


def _is_approved_staging_copy_op(op_type: OpType) -> bool:
    """Return True iff ``op_type`` is an ADR-0026 approved ``DATA_MOVE`` 2D copy operator."""
    meta = operators.op_metadata(op_type.name)
    if meta is None or not bool(meta["hw_capable"]):
        return False
    if str(meta["liveness_family"]) != "DATA_MOVE" or str(meta["category"]) != "dma":
        return False
    return op_type in (OpType.SLICE, OpType.CONCAT)


# Effective-Row Access Span & Pure-HW Classification Helpers ---------------------------------------

def span_bytes(num_rows: int, row_stride: int, row_bytes: int) -> int:
    """Return exact byte span `(rows-1)*stride + row_bytes` for `rows` logical rows (0 if empty)."""
    rows = int(num_rows)
    stride = int(row_stride)
    tail = int(row_bytes)
    if rows <= 0 or tail <= 0:
        return 0
    if rows == 1:
        return tail
    return (rows - 1) * stride + tail


def tile_blocked_span_bytes(rows: int, width: int, tile_m: int, tile_k: int) -> int:
    """Return exact `[ceil(M/TM), ceil(K/TK), TM, TK]` block span for `rows` logical rows."""
    rows = int(rows)
    width = int(width)
    tm = int(tile_m)
    tk = int(tile_k)
    if rows <= 0 or width <= 0 or tm <= 0 or tk <= 0:
        return 0
    m_tiles = (rows + tm - 1) // tm
    n_tiles = width // tk
    if n_tiles <= 0:
        return 0
    tail_m = rows - (m_tiles - 1) * tm
    num_tiles = m_tiles * n_tiles
    return (num_tiles - 1) * tm * tk + tail_m * tk


def tile_blocked_alloc_bytes(rows: int, width: int, tile_m: int, tile_k: int) -> int:
    """Return full padded `[ceil(M/TM), ceil(K/TK), TM, TK]` allocation bytes.

    Matches ``layout_normalize._tile_blocked_bytes_for`` and the v6 descriptor
    contract ``tile_blocked_in_span = TM * k_len`` so partial tail tiles
    (``rows % TM != 0``) never overlap adjacent arena/ONCHIP allocations.
    When ``rows % TM == 0`` (e.g., ``m32``), equals :func:`tile_blocked_span_bytes`.
    """
    rows_i = int(rows)
    width_i = int(width)
    tm = int(tile_m)
    tk = int(tile_k)
    if rows_i <= 0 or width_i <= 0 or tm <= 0 or tk <= 0:
        return 0
    m_tiles = (rows_i + tm - 1) // tm
    n_tiles = (width_i + tk - 1) // tk
    if m_tiles <= 0 or n_tiles <= 0:
        return 0
    return m_tiles * n_tiles * tm * tk


def classify_layer_hw_io(
    layer: LayerIR,
    alias_parent: dict[str, str],
    strided_roots: set[str],
    pad64_roots: set[str],
    tile_blocked_roots: set[str],
    hw_config: HardwareConfig,
) -> tuple[bool, bool, float]:
    """Return `(inputs_pure_hw, output_pure_hw, traffic_weight)` for On-Chip Scratchpad eligibility."""
    tm, tn, tk    = hw_config.tile_m, hw_config.tile_n, hw_config.tile_k
    dma_bytes     = hw_config.dma_bus_width // 8
    has_pointwise = HWFeature.POINTWISE in hw_config.features
    has_spatial2d = HWFeature.SPATIAL2D in hw_config.features
    has_lowbit    = HWFeature.LOWBIT in hw_config.features

    if _is_metadata_passthrough_op(layer.op_type):
        return True, True, 0.0
    if layer.op_type in (OpType.CONV_TRANSPOSE2D, OpType.ARGMAX):
        return False, False, 1.0

    r_in1     = resolve_alias_root(alias_parent, layer.inputs[0])
    r_out     = resolve_alias_root(alias_parent, layer.output)
    in1_str   = r_in1 in strided_roots
    in1_p64   = r_in1 in pad64_roots
    in1_tb    = r_in1 in tile_blocked_roots
    out_str   = r_out in strided_roots
    out_p64   = r_out in pad64_roots
    out_tb    = r_out in tile_blocked_roots
    out_any_s = out_str or out_p64 or out_tb
    s1_s      = tensor_root_stride(layer.in_c, tn, in1_str, in1_p64)
    dst_s     = tensor_root_stride(layer.out_c, tn, out_str, out_p64)
    m_rows    = layer.out_h * layer.out_w

    if _is_linear_hw_op(layer.op_type):
        is_w4    = layer.w_dtype in (DType.INT4, DType.UINT4)
        needs_pw = linear_needs_pointwise(layer)
        can_hw   = ((not is_w4) or has_lowbit) and ((not needs_pw) or has_pointwise)
        if not can_hw:
            return False, False, 1.0
        groups       = max(1, int(layer.group)) if layer.op_type == OpType.CONV2D else 1
        c_out_g      = layer.out_c // groups
        n_pad_g      = align_up(c_out_g, tn)
        n_padded     = groups * n_pad_g
        use_sp       = conv_can_use_spatial_im2col(layer, in1_str, hw_config, in1_p64, in1_tb)
        needs_im2col = (not use_sp) and conv_or_gemm_needs_im2col(layer, in1_str, hw_config, in1_p64, in1_tb)
        needs_comp   = (groups > 1 and n_pad_g > c_out_g) or ((not out_any_s) and n_padded > layer.out_c and m_rows > 1)
        n_tiles      = max(1, n_padded // tn)
        return (not needs_im2col), (not needs_comp), float(n_tiles)

    if layer.op_type in (
        OpType.DEPTHWISE_CONV2D,
        OpType.MAXPOOL2D,
        OpType.AVGPOOL2D,
        OpType.GLOBAL_AVGPOOL2D,
        OpType.GLOBAL_MAXPOOL2D,
    ):
        if in1_tb or out_tb:
            return False, False, 1.0
        can_hw = has_spatial2d and spatial_dw_or_pool_can_hw(layer, in1_str, hw_config, in1_p64)
        if not can_hw:
            return False, False, 1.0
        n_padded   = align_up(layer.out_c, tn)
        needs_comp = (not out_any_s) and n_padded > layer.out_c and m_rows > 1
        return True, (not needs_comp), 1.2

    if layer.op_type in (OpType.ELEMWISE_ADD, OpType.ELEMWISE_MUL):
        r_in2   = resolve_alias_root(alias_parent, layer.inputs[1])
        in2_str = r_in2 in strided_roots
        in2_p64 = r_in2 in pad64_roots
        in2_tb  = r_in2 in tile_blocked_roots
        if not has_pointwise:
            return False, False, 1.0
        if in1_tb or in2_tb or out_tb:
            tb_bytes = tile_blocked_alloc_bytes(m_rows, layer.out_c, tm, tk)
            can_tb = (
                in1_tb and in2_tb and out_tb and
                (not layer.broadcast_in2) and
                (tn == tk) and
                (layer.out_c > 0) and
                (layer.out_c % tn == 0) and
                (tb_bytes > 0) and
                (tb_bytes % dma_bytes == 0)
            )
            return can_tb, can_tb, (1.5 if can_tb else 1.0)
        s2_s     = tensor_root_stride(layer.in_c, tn, in2_str, in2_p64)
        can_flat = (
            not layer.broadcast_in2 and
            not in1_str and not in2_str and not out_str and
            not in1_p64 and not in2_p64 and not out_p64
        )
        row_b      = align_up(layer.out_c, dma_bytes)
        can_row_hw = (
            (s1_s % dma_bytes == 0) and
            (layer.broadcast_in2 or (s2_s % dma_bytes == 0)) and
            (dst_s % dma_bytes == 0) and
            row_b <= s1_s and
            (layer.broadcast_in2 or row_b <= s2_s) and
            row_b <= dst_s
        )
        can_hw = can_row_hw or can_flat
        return can_hw, can_hw, 1.5

    if layer.op_type == OpType.LUT_ACT:
        if not has_pointwise:
            return False, False, 1.0
        if in1_tb or out_tb:
            tb_bytes = tile_blocked_alloc_bytes(m_rows, layer.out_c, tm, tk)
            can_tb = (
                in1_tb and out_tb and
                (tn == tk) and
                (layer.out_c > 0) and
                (layer.out_c % tn == 0) and
                (tb_bytes > 0) and
                (tb_bytes % dma_bytes == 0)
            )
            return can_tb, can_tb, 1.0
        can_flat = (not in1_str) and (not out_str) and (not in1_p64) and (not out_p64)
        row_b    = align_up(layer.out_c, dma_bytes)
        can_row  = (s1_s % dma_bytes == 0) and (dst_s % dma_bytes == 0) and row_b <= s1_s and row_b <= dst_s
        can_hw   = can_row or can_flat
        return can_hw, can_hw, 1.0

    if layer.op_type == OpType.CONCAT:
        if in1_tb or out_tb or not has_pointwise:
            return False, False, 1.0
        if layer.concat_axis == 0:
            can_hw = (
                ((layer.aux_offset * layer.out_w * dst_s) % dma_bytes == 0) and
                (
                    (s1_s == dst_s == layer.in_c and ((layer.in_h * layer.in_w * layer.in_c) % dma_bytes == 0)) or
                    ((s1_s % dma_bytes == 0) and (dst_s % dma_bytes == 0) and align_up(layer.in_c, dma_bytes) <= dst_s)
                )
            )
        elif layer.concat_axis == 1:
            can_hw = (
                layer.in_h <= _DMA2D_MAX_ROWS and s1_s == layer.in_c and dst_s == layer.out_c and
                ((layer.aux_offset * dst_s) % dma_bytes == 0) and
                ((layer.in_w * s1_s) % dma_bytes == 0) and
                ((layer.out_w * dst_s) % dma_bytes == 0)
            )
        else:
            can_hw = (
                (layer.aux_offset % dma_bytes == 0) and (s1_s % dma_bytes == 0) and (dst_s % dma_bytes == 0) and
                (
                    (layer.in_c % dma_bytes == 0) or
                    ((out_str or out_p64) and (layer.aux_offset + layer.in_c == layer.out_c) and
                     (layer.aux_offset + align_up(layer.in_c, dma_bytes) <= dst_s))
                )
            )
        return can_hw, can_hw, 1.0

    if layer.op_type == OpType.SLICE:
        if in1_tb or out_tb or not has_pointwise:
            return False, False, 1.0
        h0, w0, c0 = layer.slice_starts
        hs, ws, cs = layer.slice_steps
        can_hw     = False
        if (hs, ws, cs) == (1, 1, 1):
            if c0 == 0 and layer.out_c == layer.in_c and s1_s == dst_s:
                can_hw = (layer.out_h <= _DMA2D_MAX_ROWS) and ((s1_s % dma_bytes) == 0)
            elif h0 == 0 and w0 == 0 and layer.out_h == layer.in_h and layer.out_w == layer.in_w:
                row_b  = align_up(layer.out_c, dma_bytes)
                can_hw = (
                    (c0 % dma_bytes == 0) and (s1_s % dma_bytes == 0) and (dst_s % dma_bytes == 0) and
                    ((layer.out_c % dma_bytes == 0) or ((out_str or out_p64) and (c0 + row_b <= s1_s) and (row_b <= dst_s)))
                )
        return can_hw, can_hw, 1.0

    if layer.op_type == OpType.PAD:
        if in1_tb or out_tb or not has_pointwise or layer.pad_mode != PAD_MODE_CONSTANT:
            return False, False, 1.0
        pc0, pc1 = layer.pad_channels
        can_hw   = (pc0 == 0 and pc1 == 0 and layer.out_h <= _DMA2D_MAX_ROWS and s1_s == dst_s and (s1_s % dma_bytes) == 0)
        return can_hw, can_hw, 1.0

    if layer.op_type == OpType.RESIZE_NEAREST:
        if in1_tb or out_tb or not has_pointwise:
            return False, False, 1.0
        sh, sw = layer.resize_scales
        can_hw = (
            1 <= sh <= 15 and 1 <= sw <= 15 and layer.in_h <= _DMA2D_MAX_ROWS and layer.in_w <= _DMA2D_MAX_ROWS and
            s1_s == dst_s and (s1_s % dma_bytes) == 0 and s1_s <= int(hw_config.resize_max_pixel_bytes)
        )
        return can_hw, can_hw, 1.0

    if layer.op_type == OpType.GATHER:
        if in1_tb or out_tb or (len(layer.inputs) > 1 and resolve_alias_root(alias_parent, layer.inputs[1]) in tile_blocked_roots):
            return False, False, 1.0
        can_hw = gather_can_hw(layer, in1_str, out_str, hw_config, in1_p64, out_p64)
        if not can_hw:
            return False, False, 1.0
        row_b      = align_up(layer.out_c, dma_bytes)
        hw_out_s   = dst_s if (out_str or out_p64) else (align_up(layer.out_c, max(tn, dma_bytes)) if m_rows > 1 else row_b)
        needs_comp = (not out_any_s) and hw_out_s > layer.out_c and m_rows > 1
        return True, (not needs_comp), 1.2

    if layer.op_type == OpType.BATCHED_MATMUL:
        r_in2                                      = resolve_alias_root(alias_parent, layer.inputs[1])
        batch, m_per, tot_m, b_cols, _, b_tot_rows = bmm_dims(layer)
        in2_str                                    = (
            (r_in2 in strided_roots) or
            (b_tot_rows == 1 and align_up(b_cols, tn) > b_cols and (align_up(b_cols, tn) % dma_bytes) == 0)
        )
        in2_p64 = r_in2 in pad64_roots
        if in1_tb or (r_in2 in tile_blocked_roots) or out_tb:
            return False, False, 1.0
        can_hw = bmm_can_hw(layer, in1_str, in2_str, hw_config, in1_p64, in2_p64)
        if not can_hw:
            return False, False, 1.0
        n_padded   = align_up(layer.out_c, tn)
        needs_comp = (not out_any_s) and n_padded > layer.out_c and tot_m > 1
        return True, (not needs_comp), float(max(1, n_padded // tn))

    if layer.op_type == OpType.TRANSPOSE_2D:
        if in1_tb or out_tb:
            return False, False, 1.0
        can_hw = transpose_can_hw(layer, in1_str, out_str, hw_config, in1_p64, out_p64)
        if not can_hw:
            return False, False, 1.0
        if layer.transpose_subop == TRANSPOSE_SUBOP_MAT2D:
            m_r      = layer.out_c
            hw_out_s = (
                dst_s
                if ((out_str or out_p64) and dst_s >= align_up(m_r, tm) and (dst_s % dma_bytes) == 0)
                else align_up(m_r, tm)
            )
            tot_out    = max(1, int(layer.batch_count)) * layer.in_c
            needs_comp = (not out_any_s) and hw_out_s > m_r and tot_out > 1
            return True, (not needs_comp), 1.3
        return True, True, 1.2

    if layer.op_type in (OpType.LAYERNORM, OpType.RMSNORM, OpType.SOFTMAX):
        if in1_tb or out_tb:
            return False, False, 1.0
        can_hw = norm_or_softmax_can_hw(layer, in1_str, out_str, hw_config, in1_p64, out_p64)
        if not can_hw:
            return False, False, 1.0
        row_b      = align_up(layer.in_c, dma_bytes)
        hw_out_s   = dst_s if (out_str or out_p64) else (align_up(layer.out_c, max(tn, dma_bytes)) if m_rows > 1 else row_b)
        needs_comp = (not out_any_s) and hw_out_s > layer.out_c and m_rows > 1
        return True, (not needs_comp), 1.3

    return False, False, 1.0


def pack_liveness_pool(
    roots: list[str],
    birth: dict[str, int],
    death: dict[str, int],
    root_size: dict[str, int],
    inplace_parent: dict[str, str],
    onchip: bool = False,
    capacity_limit: int | None = None,
) -> tuple[dict[str, ArenaAllocation], int]:
    """Pack `roots` into `[0 .. arena_top)` (optionally bounded by `capacity_limit`) with liveness reuse."""
    space_id = int(AddrSpaceID.ONCHIP if onchip else AddrSpaceID.ARENA)

    def _coalesce_free(blocks: list[tuple[int, int]]) -> list[tuple[int, int]]:
        if not blocks:
            return []
        blocks = sorted(blocks, key=lambda b: b[0])
        merged = [blocks[0]]
        for off, sz in blocks[1:]:
            prev_off, prev_sz = merged[-1]
            if prev_off + prev_sz == off:
                merged[-1] = (prev_off, prev_sz + sz)
            else:
                merged.append((off, sz))
        return merged

    if capacity_limit is not None:
        placed: dict[str, ArenaAllocation] = {}
        raw_intervals: list[tuple[int, int, int, int]] = []

        def _eff_span(r: str) -> tuple[int, int]:
            b_s, d_s = birth[r], death[r]
            for child, par in inplace_parent.items():
                cur = par
                while cur in inplace_parent:
                    cur = inplace_parent[cur]
                if cur == r:
                    d_s = max(d_s, death[child])
            return b_s, d_s

        for rname in roots:
            if rname in inplace_parent:
                continue
            req_sz = root_size[rname]
            if req_sz > capacity_limit:
                continue
            b_s, d_s = _eff_span(rname)
            overlaps = sorted(
                (off, end)
                for off, end, fb, ld in raw_intervals
                if not (ld < b_s or d_s < fb)
            )
            cand_off = 0
            for ov_off, ov_end in overlaps:
                if cand_off + req_sz <= ov_off:
                    break
                if ov_end > cand_off:
                    cand_off = ov_end
            if cand_off + req_sz <= capacity_limit:
                raw_intervals.append((cand_off, cand_off + req_sz, b_s, d_s))
                placed[rname] = ArenaAllocation(
                    name       = rname,
                    offset     = cand_off,
                    size_bytes = req_sz,
                    first_step = birth[rname],
                    last_step  = death[rname],
                    onchip     = onchip,
                    space_id   = space_id,
                )

        for rname in roots:
            if rname not in inplace_parent:
                continue
            par = rname
            while par in inplace_parent:
                par = inplace_parent[par]
            if par in placed:
                placed[rname] = ArenaAllocation(
                    name       = rname,
                    offset     = placed[par].offset,
                    size_bytes = root_size[rname],
                    first_step = birth[rname],
                    last_step  = death[rname],
                    onchip     = onchip,
                    space_id   = space_id,
                )

        max_end = max((a.offset + a.size_bytes for a in placed.values()), default=0)
        return placed, max_end

    eff_death = dict(death)
    for child, par in inplace_parent.items():
        if child in roots and par in roots:
            cur = par
            while cur in inplace_parent and inplace_parent[cur] in roots:
                cur = inplace_parent[cur]
            eff_death[cur] = max(eff_death.get(cur, 0), death[child])

    primary_roots = [r for r in roots if not (r in inplace_parent and inplace_parent[r] in roots)]

    def _alloc_time_sweep(order: list[str]) -> tuple[int, dict[str, tuple[int, int]]]:
        active: list[tuple[int, int, int]] = []
        free_blocks: list[tuple[int, int]] = []
        arena_top = 0
        alloc_map: dict[str, tuple[int, int]] = {}
        cur_step = -1
        for rname in order:
            b_step = birth[rname]
            if b_step > cur_step:
                cur_step   = b_step
                still_live = []
                for raw_off, sz, l_step in active:
                    if l_step < cur_step:
                        free_blocks.append((raw_off, sz))
                    else:
                        still_live.append((raw_off, sz, l_step))
                active      = still_live
                free_blocks = _coalesce_free(free_blocks)
            req_sz = root_size[rname]
            chosen_idx = -1
            for i, (f_off, f_sz) in enumerate(free_blocks):
                if f_sz >= req_sz:
                    chosen_idx = i
                    break
            if chosen_idx >= 0:
                f_off, f_sz = free_blocks.pop(chosen_idx)
                alloc_off = f_off
                if f_sz > req_sz:
                    free_blocks.append((f_off + req_sz, f_sz - req_sz))
                    free_blocks = _coalesce_free(free_blocks)
            else:
                alloc_off = arena_top
                arena_top += req_sz
            alloc_map[rname] = (alloc_off, req_sz)
            active.append((alloc_off, req_sz, eff_death[rname]))
        return arena_top, alloc_map

    def _alloc_interval_overlap(order: list[str]) -> tuple[int, dict[str, tuple[int, int]]]:
        placed_iv: list[tuple[int, int, int, int]] = []
        alloc_map: dict[str, tuple[int, int]] = {}
        top = 0
        for rname in order:
            req_sz = root_size[rname]
            b_step = birth[rname]
            d_step = eff_death[rname]
            overlaps = sorted(
                (off_a, end_a)
                for off_a, end_a, b_a, d_a in placed_iv
                if not (d_a < b_step or d_step < b_a)
            )
            alloc_off = 0
            for ov_off, ov_end in overlaps:
                if alloc_off + req_sz <= ov_off:
                    break
                if ov_end > alloc_off:
                    alloc_off = ov_end
            placed_iv.append((alloc_off, alloc_off + req_sz, b_step, d_step))
            alloc_map[rname] = (alloc_off, req_sz)
            if alloc_off + req_sz > top:
                top = alloc_off + req_sz
        return top, alloc_map

    order_time_sweep = sorted(primary_roots, key=lambda r: (birth[r], -root_size[r]))
    candidates: list[tuple[int, dict[str, tuple[int, int]]]] = [
        _alloc_time_sweep(order_time_sweep)
    ]
    pinned_inputs = [r for r in primary_roots if birth[r] == 0]
    remaining = [r for r in primary_roots if birth[r] != 0]
    order_keys = (
        lambda r: (birth[r], -root_size[r], r),
        lambda r: (-eff_death[r], -root_size[r], birth[r], r),
        lambda r: (birth[r], root_size[r], r),
        lambda r: (eff_death[r], -root_size[r], birth[r], r),
        lambda r: (-root_size[r], birth[r], r),
        lambda r: (root_size[r], birth[r], r),
        lambda r: (-(eff_death[r] - birth[r]), -root_size[r], birth[r], r),
        lambda r: (birth[r] + eff_death[r], -root_size[r], r),
    )
    for key_fn in order_keys:
        order = sorted(pinned_inputs, key=lambda r: (birth[r], -root_size[r], r))
        order.extend(sorted(remaining, key=key_fn))
        candidates.append(_alloc_interval_overlap(order))

    best_top = candidates[0][0]
    best_alloc = candidates[0][1]
    for cand_top, cand_alloc in candidates[1:]:
        if cand_top < best_top:
            best_top = cand_top
            best_alloc = cand_alloc
    arena_top = best_top

    allocs: dict[str, ArenaAllocation] = {}
    for rname in primary_roots:
        alloc_off, req_sz = best_alloc[rname]
        allocs[rname] = ArenaAllocation(
            name       = rname,
            offset     = alloc_off,
            size_bytes = req_sz,
            first_step = birth[rname],
            last_step  = death[rname],
            onchip     = onchip,
            space_id   = space_id,
        )

    for rname in roots:
        if rname in allocs:
            continue
        par = rname
        while par in inplace_parent and inplace_parent[par] in roots:
            par = inplace_parent[par]
        allocs[rname] = ArenaAllocation(
            name       = rname,
            offset     = allocs[par].offset,
            size_bytes = root_size[rname],
            first_step = birth[rname],
            last_step  = death[rname],
            onchip     = onchip,
            space_id   = space_id,
        )

    return allocs, arena_top


# Policy & Cost-Model Dataclasses ------------------------------------------------------------------

@dataclass(frozen=True)
class ActivationPlacementPolicy:
    """Immutable policy controlling :class:`ActivationPlacementPlan` (ADR-0026)."""
    enable_graph_io_staging: bool = True
    allow_m1_io_staging: bool = False
    enable_output_staging: bool = True
    min_reuse_factor: int = 2
    enable_internal_onchip: bool = True
    enable_tile_blocked_internal: bool = True
    allow_slot6_ddr_sibling: bool = True
    max_onchip_budget_bytes: int | None = None
    rd_switch_drain_cycles: int = 32
    ddr_beat_cost_cycles: int = 2
    staging_copy_op: StagingStepOpChoice = StagingStepOpChoice.SLICE
    require_net_cycle_gain_for_m1_opt_in: bool = False
    tile_blocked_require_aligned_m: bool = False
    tile_blocked_require_aligned_k: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.min_reuse_factor, bool) or int(self.min_reuse_factor) < 1:
            raise ActivationPlacementError(
                f"min_reuse_factor must be >= 1, got {self.min_reuse_factor!r}.",
                code="INVALID_POLICY",
            )
        if self.max_onchip_budget_bytes is not None:
            if isinstance(self.max_onchip_budget_bytes, bool) or int(self.max_onchip_budget_bytes) < 0:
                raise ActivationPlacementError(
                    f"max_onchip_budget_bytes must be >= 0 or None, got {self.max_onchip_budget_bytes!r}.",
                    code="INVALID_POLICY",
                )
        if isinstance(self.rd_switch_drain_cycles, bool) or int(self.rd_switch_drain_cycles) < 0:
            raise ActivationPlacementError(
                f"rd_switch_drain_cycles must be >= 0, got {self.rd_switch_drain_cycles!r}.",
                code="INVALID_POLICY",
            )
        if isinstance(self.ddr_beat_cost_cycles, bool) or int(self.ddr_beat_cost_cycles) < 1:
            raise ActivationPlacementError(
                f"ddr_beat_cost_cycles must be >= 1, got {self.ddr_beat_cost_cycles!r}.",
                code="INVALID_POLICY",
            )
        if not isinstance(self.staging_copy_op, StagingStepOpChoice):
            raise ActivationPlacementError(
                f"staging_copy_op must be StagingStepOpChoice, got {self.staging_copy_op!r}.",
                code="INVALID_POLICY",
            )


@dataclass(frozen=True)
class RdTargetSwitchCost:
    """Explicit ``TensorDMA`` ``rd_target_match`` ONCHIP<->DDR switching drain cost estimate."""
    root_name: str
    direction: StagingDirection
    m_rows: int
    k_cols: int
    elem_bytes: int
    tensor_bytes: int
    aligned_bytes: int
    reuse_factor: int
    consumer_count: int
    gemm_conv_consumer_count: int
    estimated_ddr_reads_saved_bytes: int
    estimated_copy_ddr_bytes: int
    estimated_switch_events: int
    estimated_drain_cycles: int
    estimated_ddr_cycles_saved: int
    net_cycle_benefit: int
    m1_gated: bool
    eligible: bool
    reason: str


@dataclass(frozen=True)
class StagingCopySpec:
    """Normative single-step contiguous row-major ``DMA_2D_OP / COPY_2D`` staging specification."""
    root_name: str
    staged_tensor_name: str
    direction: StagingDirection
    step_op_type: OpType
    liveness_family: str
    src_slot: int
    dst_slot: int
    src_space_id: int
    dst_space_id: int
    src_layout_kind: int
    dst_layout_kind: int
    src_offset_bytes: int
    dst_offset_bytes: int
    num_rows: int
    row_bytes: int
    src_row_stride_bytes: int
    dst_row_stride_bytes: int
    total_bytes: int
    aligned_bytes: int
    copy_descriptors: int = 1
    contiguous_row_major: bool = True
    uses_op_set_base: bool = False
    requires_host_copy: bool = False
    requires_host_pointer: bool = False
    producer_layer_name: str | None = None
    consumer_layer_names: tuple[str, ...] = ()
    first_step: int = 0
    last_step: int = 0

    def __post_init__(self) -> None:
        validate_staging_copy_spec(self)

    @property
    def onchip_offset_bytes(self) -> int:
        if self.direction == StagingDirection.COPY_IN:
            return int(self.dst_offset_bytes)
        return int(self.src_offset_bytes)

    def with_external_offset(self, external_offset_bytes: int) -> "StagingCopySpec":
        """Return a validated copy synchronized to the frozen external IO slot offset."""
        off = int(external_offset_bytes)
        if self.direction == StagingDirection.COPY_IN:
            return replace(self, src_offset_bytes=off)
        return replace(self, dst_offset_bytes=off)


@dataclass(frozen=True)
class TileBlockedRootDecision:
    """``RW-3.1`` internal pure-HW producer -> consumer tile-blocked activation root decision."""
    root_name: str
    role: ActivationRole
    eligible: bool
    reason: str
    m_rows: int
    cols: int
    producer_layer: str | None
    consumer_layers: tuple[str, ...]
    producer_layer_flag: int = 0
    consumer_layer_flag: int = 0
    descriptor_layout_kind: int = int(ps.LayoutKind.RAW)
    extra_copy_descriptors: int = 0
    span_bytes: int = 0
    tile_m: int = 0
    tile_n: int = 0
    tile_k: int = 0
    row_bytes: int = 0
    row_stride_bytes: int = 0

    def __post_init__(self) -> None:
        validate_tile_blocked_decision(self)

    @property
    def is_rw32_row_contiguous(self) -> bool:
        """Return True iff physical tile-block rows satisfy ``row_stride == row_bytes`` for RW-3.2."""
        return bool(
            self.eligible
            and self.extra_copy_descriptors == 0
            and self.row_bytes > 0
            and self.row_stride_bytes == self.row_bytes
        )


@dataclass(frozen=True)
class RootPlacementDecision:
    """Canonical placement decision for one activation root."""
    root_name: str
    role: ActivationRole
    placement_tier: PlacementTier
    buffer_slot: int
    space_id: int
    layout_kind: int
    offset_bytes: int
    size_bytes: int
    first_step: int
    last_step: int
    host_visible: bool
    pure_hw: bool
    uses_op_set_base: bool
    reason: str
    staging_copy: StagingCopySpec | None = None
    rd_switch_cost: RdTargetSwitchCost | None = None
    tile_blocked: TileBlockedRootDecision | None = None
    inplace_parent: str | None = None

    def __post_init__(self) -> None:
        _validate_root_placement_decision(self)

    @property
    def is_onchip(self) -> bool:
        return self.placement_tier == PlacementTier.ONCHIP_SCRATCHPAD

    @property
    def is_staged_to_onchip(self) -> bool:
        return self.staging_copy is not None

    @property
    def is_tile_blocked(self) -> bool:
        return self.tile_blocked is not None and self.tile_blocked.eligible

    @property
    def active_slot(self) -> int:
        if self.staging_copy is not None:
            return int(PlacementBufferSlot.ARENA)
        return int(self.buffer_slot)

    @property
    def active_space_id(self) -> int:
        if self.staging_copy is not None:
            return int(AddrSpaceID.ONCHIP)
        return int(self.space_id)

    @property
    def active_offset_bytes(self) -> int:
        if self.staging_copy is not None:
            return int(self.staging_copy.onchip_offset_bytes)
        return int(self.offset_bytes)


@dataclass(frozen=True)
class BufferSlotSummary:
    """Single-space accounting summary for arena buffer slots (slot 4 and optional slot 6)."""
    slot: int
    role: str
    space_id: int
    onchip: bool
    size_bytes: int
    root_names: tuple[str, ...]
    staged_shadow_names: tuple[str, ...] = ()


@dataclass(frozen=True)
class ActivationPlacementPlan:
    """Immutable Single Source of Truth for activation placement and ONCHIP staging (ADR-0026)."""
    policy: ActivationPlacementPolicy
    onchip_budget_bytes: int
    total_onchip_bytes: int
    total_arena_ddr_bytes: int
    scratch_offset_bytes: int
    scratch_bytes: int
    uses_onchip_slot4: bool
    uses_slot6_ddr_sibling: bool
    slot_count: int
    roots: Mapping[str, RootPlacementDecision]
    tensor_allocations: Mapping[str, ArenaAllocation]
    staging_copies: tuple[StagingCopySpec, ...]
    staged_allocations: Mapping[str, ArenaAllocation]
    tile_blocked_roots: frozenset[str]
    tile_blocked_decisions: Mapping[str, TileBlockedRootDecision]
    rd_switch_costs: Mapping[str, RdTargetSwitchCost]
    slot_summaries: Mapping[int, BufferSlotSummary]
    state_inout_roots: frozenset[str]
    diagnostics_notes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        validate_placement_plan(self)

    def root_decision(self, root_name: str) -> RootPlacementDecision | None:
        return self.roots.get(str(root_name))

    def staging_copy_for_root(self, root_name: str) -> StagingCopySpec | None:
        dec = self.roots.get(str(root_name))
        return None if dec is None else dec.staging_copy

    def staging_copies_in(self) -> tuple[StagingCopySpec, ...]:
        return tuple(c for c in self.staging_copies if c.direction == StagingDirection.COPY_IN)

    def staging_copies_out(self) -> tuple[StagingCopySpec, ...]:
        return tuple(c for c in self.staging_copies if c.direction == StagingDirection.COPY_OUT)

    def is_root_onchip(self, root_name: str) -> bool:
        dec = self.roots.get(str(root_name))
        return bool(dec is not None and dec.is_onchip)

    def is_root_staged_onchip(self, root_name: str) -> bool:
        dec = self.roots.get(str(root_name))
        return bool(dec is not None and dec.is_staged_to_onchip)

    def is_root_tile_blocked(self, root_name: str) -> bool:
        return str(root_name) in self.tile_blocked_roots

    def arena_ddr_slot(self) -> int:
        """Return ``6`` when mixed-slot DDR sibling is active, else canonical ``4``."""
        return (
            int(PlacementBufferSlot.ARENA_DDR)
            if self.uses_slot6_ddr_sibling
            else int(PlacementBufferSlot.ARENA)
        )

    def to_arena_tuple(self) -> tuple[dict[str, ArenaAllocation], int, int, int, int]:
        """Return backward-compatible ``plan_static_arena`` 5-tuple."""
        return (
            dict(self.tensor_allocations),
            int(self.total_arena_ddr_bytes),
            int(self.scratch_offset_bytes),
            int(self.scratch_bytes),
            int(self.total_onchip_bytes),
        )

    def to_summary_dict(self) -> dict[str, Any]:
        """Return deterministic JSON-serializable summary of placement decisions."""
        return {
            "onchip_budget_bytes": int(self.onchip_budget_bytes),
            "total_onchip_bytes": int(self.total_onchip_bytes),
            "total_arena_ddr_bytes": int(self.total_arena_ddr_bytes),
            "scratch_offset_bytes": int(self.scratch_offset_bytes),
            "scratch_bytes": int(self.scratch_bytes),
            "uses_onchip_slot4": bool(self.uses_onchip_slot4),
            "uses_slot6_ddr_sibling": bool(self.uses_slot6_ddr_sibling),
            "slot_count": int(self.slot_count),
            "staged_root_names": [c.root_name for c in self.staging_copies],
            "staging_copy_count": len(self.staging_copies),
            "tile_blocked_roots": sorted(self.tile_blocked_roots),
            "state_inout_roots": sorted(self.state_inout_roots),
            "notes": list(self.diagnostics_notes),
        }


# Explicit Invariant Validators --------------------------------------------------------------------

def effective_onchip_budget(hw_config: HardwareConfig, policy: ActivationPlacementPolicy) -> int:
    """Return effective ONCHIP byte budget bounded by hardware capacity and policy cap."""
    hw_cap = max(0, int(hw_config.onchip_arena_bytes))
    if policy.max_onchip_budget_bytes is None:
        return hw_cap
    return min(hw_cap, max(0, int(policy.max_onchip_budget_bytes)))


def reject_scatter_copy2d_request(
    *,
    root_name: str,
    copy_descriptors: int,
    k_cols: int = 0,
    tile_k: int = 0,
    contiguous_row_major: bool = True,
) -> None:
    """Reject any ``K/TK`` scatter ``COPY_2D`` reblocking or multi-descriptor staging request."""
    if not contiguous_row_major:
        raise ActivationPlacementError(
            f"Root '{root_name}': non-contiguous or scatter COPY_2D reblocking is forbidden "
            "(ADR-0026 requires strictly 1 contiguous row-major COPY_2D).",
            code="SCATTER_COPY2D_FORBIDDEN",
        )
    if isinstance(copy_descriptors, bool) or int(copy_descriptors) != 1:
        extra = ""
        if k_cols > 0 and tile_k > 0:
            extra = f" (K={k_cols}, TK={tile_k}, K/TK={k_cols // tile_k})"
        raise ActivationPlacementError(
            f"Root '{root_name}': graph-IO ONCHIP staging forbids copy_descriptors="
            f"{copy_descriptors}{extra}; strictly 1 contiguous row-major COPY_2D is allowed.",
            code="SCATTER_COPY2D_FORBIDDEN",
        )


def validate_external_io_view(
    *,
    name: str,
    role: ActivationRole,
    buffer_slot: int,
    space_id: int,
    layout_kind: int,
    tile_blocked: bool = False,
    host_visible: bool = True,
) -> None:
    """Validate that an external graph-IO or ``STATE_INOUT`` view upholds ADR-0026 invariants."""
    if int(layout_kind) == int(ps.LayoutKind.TILED_BLOCKED):
        raise ActivationPlacementError(
            f"External tensor '{name}' uses forbidden LayoutKind.TILED_BLOCKED (2).",
            code="LAYOUT_KIND_TILED_BLOCKED_FORBIDDEN",
        )
    if role == ActivationRole.INTERNAL:
        return
    if tile_blocked:
        raise ActivationPlacementError(
            f"External {role.value} tensor '{name}' cannot be bound as a tile-blocked view "
            "(ADR-0026 restricts tile-blocked roots to internal pure-HW producer->consumer roots).",
            code="EXTERNAL_IO_TILE_BLOCKED_FORBIDDEN",
        )
    is_onchip_req = (
        int(space_id) == int(AddrSpaceID.ONCHIP)
        or int(layout_kind) == int(ps.LayoutKind.ONCHIP)
        or int(buffer_slot) == int(PlacementBufferSlot.ARENA)
    )
    if is_onchip_req:
        if role == ActivationRole.STATE_INOUT:
            raise ActivationPlacementError(
                f"STATE_INOUT tensor '{name}' is forbidden from ONCHIP placement/staging.",
                code="STATE_INOUT_ONCHIP_FORBIDDEN",
            )
        raise ActivationPlacementError(
            f"External {role.value} tensor '{name}' must remain DDR host-visible "
            "(slot 0 INPUT / slot 5 OUTPUT), never ONCHIP.",
            code="EXTERNAL_IO_ONCHIP_FORBIDDEN",
        )
    if not host_visible:
        raise ActivationPlacementError(
            f"External {role.value} tensor '{name}' must remain host-visible.",
            code="EXTERNAL_IO_HOST_VISIBLE_REQUIRED",
        )
    if role == ActivationRole.GRAPH_INPUT:
        if int(buffer_slot) != int(PlacementBufferSlot.INPUT) or int(space_id) != int(AddrSpaceID.INPUT):
            raise ActivationPlacementError(
                f"Graph input '{name}' must use slot 0 / AddrSpaceID.INPUT (got slot={buffer_slot}, space={space_id}).",
                code="INVALID_BUFFER_SLOT",
            )
    elif role == ActivationRole.GRAPH_OUTPUT:
        if int(buffer_slot) != int(PlacementBufferSlot.OUTPUT) or int(space_id) != int(AddrSpaceID.OUTPUT):
            raise ActivationPlacementError(
                f"Graph output '{name}' must use slot 5 / AddrSpaceID.OUTPUT (got slot={buffer_slot}, space={space_id}).",
                code="INVALID_BUFFER_SLOT",
            )
    elif role == ActivationRole.STATE_INOUT:
        if int(buffer_slot) not in (int(PlacementBufferSlot.INPUT), int(PlacementBufferSlot.OUTPUT)):
            raise ActivationPlacementError(
                f"STATE_INOUT tensor '{name}' must use host-visible IO slot 0 or 5 (got slot={buffer_slot}).",
                code="INVALID_BUFFER_SLOT",
            )
        if int(space_id) not in (int(AddrSpaceID.INPUT), int(AddrSpaceID.OUTPUT)):
            raise ActivationPlacementError(
                f"STATE_INOUT tensor '{name}' must use host-visible IO space INPUT/OUTPUT (got space={space_id}).",
                code="INVALID_BUFFER_SLOT",
            )
    if int(layout_kind) != int(ps.LayoutKind.RAW):
        raise ActivationPlacementError(
            f"External {role.value} tensor '{name}' must use row-major LayoutKind.RAW (got {layout_kind}).",
            code="INVALID_EXTERNAL_LAYOUT",
        )


def validate_staging_copy_spec(
    spec: StagingCopySpec,
    *,
    dma_bytes: int | None = None,
) -> None:
    """Validate all ADR-0026 invariants on a :class:`StagingCopySpec`."""
    reject_scatter_copy2d_request(
        root_name=spec.root_name,
        copy_descriptors=spec.copy_descriptors,
        contiguous_row_major=spec.contiguous_row_major,
    )
    if int(spec.src_layout_kind) == int(ps.LayoutKind.TILED_BLOCKED) or int(spec.dst_layout_kind) == int(ps.LayoutKind.TILED_BLOCKED):
        raise ActivationPlacementError(
            f"Staging copy for '{spec.root_name}' uses forbidden LayoutKind.TILED_BLOCKED (2).",
            code="LAYOUT_KIND_TILED_BLOCKED_FORBIDDEN",
        )
    if spec.uses_op_set_base:
        raise ActivationPlacementError(
            f"Staging copy for '{spec.root_name}' forbids OP_SET_BASE on ONCHIP space 7.",
            code="OP_SET_BASE_ONCHIP_FORBIDDEN",
        )
    if spec.requires_host_copy or spec.requires_host_pointer:
        raise ActivationPlacementError(
            f"Staging copy for '{spec.root_name}' must be pure-HW with zero host copy/pointer.",
            code="HOST_COPY_FORBIDDEN",
        )
    if not isinstance(spec.step_op_type, OpType) or not _is_approved_staging_copy_op(spec.step_op_type):
        raise ActivationPlacementError(
            f"Staging copy for '{spec.root_name}' must reuse an approved DATA_MOVE 2D copy op, "
            f"got {spec.step_op_type!r}.",
            code="INVALID_STAGING_COPY_OP",
        )
    if str(spec.liveness_family) != "DATA_MOVE":
        raise ActivationPlacementError(
            f"Staging copy for '{spec.root_name}' must have liveness_family='DATA_MOVE', "
            f"got {spec.liveness_family!r}.",
            code="INVALID_STAGING_COPY_OP",
        )
    if spec.num_rows <= 0 or spec.num_rows > _DMA2D_MAX_ROWS:
        raise ActivationPlacementError(
            f"Staging copy for '{spec.root_name}' num_rows={spec.num_rows} outside [1..{_DMA2D_MAX_ROWS}].",
            code="INVALID_COPY2D_GEOMETRY",
        )
    if spec.row_bytes <= 0:
        raise ActivationPlacementError(
            f"Staging copy for '{spec.root_name}' row_bytes must be > 0, got {spec.row_bytes}.",
            code="INVALID_COPY2D_GEOMETRY",
        )
    if spec.src_row_stride_bytes != spec.row_bytes or spec.dst_row_stride_bytes != spec.row_bytes:
        raise ActivationPlacementError(
            f"Staging copy for '{spec.root_name}' must be contiguous row-major "
            f"(src_stride={spec.src_row_stride_bytes}, dst_stride={spec.dst_row_stride_bytes}, "
            f"row_bytes={spec.row_bytes}); strided/scatter reblocking is forbidden.",
            code="SCATTER_COPY2D_FORBIDDEN",
        )
    if spec.total_bytes != spec.num_rows * spec.row_bytes:
        raise ActivationPlacementError(
            f"Staging copy for '{spec.root_name}' total_bytes={spec.total_bytes} != "
            f"num_rows*row_bytes={spec.num_rows * spec.row_bytes}.",
            code="INVALID_COPY2D_GEOMETRY",
        )
    if spec.aligned_bytes < spec.total_bytes or (spec.aligned_bytes % LITENPU_ALIGN_BYTES) != 0:
        raise ActivationPlacementError(
            f"Staging copy for '{spec.root_name}' aligned_bytes={spec.aligned_bytes} must be "
            f"64B-aligned and >= total_bytes={spec.total_bytes}.",
            code="INVALID_COPY2D_GEOMETRY",
        )
    if dma_bytes is not None and int(dma_bytes) > 0:
        if (spec.row_bytes % int(dma_bytes)) != 0:
            raise ActivationPlacementError(
                f"Staging copy for '{spec.root_name}' row_bytes={spec.row_bytes} is not aligned "
                f"to dma_bytes={dma_bytes}.",
                code="UNALIGNED_COPY2D",
            )
    if spec.src_offset_bytes < 0 or spec.dst_offset_bytes < 0:
        raise ActivationPlacementError(
            f"Staging copy for '{spec.root_name}' offsets must be non-negative.",
            code="INVALID_COPY2D_GEOMETRY",
        )
    if spec.direction == StagingDirection.COPY_IN:
        if (
            int(spec.src_slot) != int(PlacementBufferSlot.INPUT)
            or int(spec.src_space_id) != int(AddrSpaceID.INPUT)
            or int(spec.src_layout_kind) != int(ps.LayoutKind.RAW)
        ):
            raise ActivationPlacementError(
                f"COPY_IN for '{spec.root_name}' must read DDR slot 0 / INPUT / RAW.",
                code="INVALID_BUFFER_SLOT",
            )
        if (
            int(spec.dst_slot) != int(PlacementBufferSlot.ARENA)
            or int(spec.dst_space_id) != int(AddrSpaceID.ONCHIP)
            or int(spec.dst_layout_kind) != int(ps.LayoutKind.ONCHIP)
        ):
            raise ActivationPlacementError(
                f"COPY_IN for '{spec.root_name}' must write ONCHIP slot 4 / ONCHIP / ONCHIP.",
                code="INVALID_BUFFER_SLOT",
            )
        if (spec.dst_offset_bytes % LITENPU_ALIGN_BYTES) != 0:
            raise ActivationPlacementError(
                f"COPY_IN for '{spec.root_name}' ONCHIP offset {spec.dst_offset_bytes} is not 64B-aligned.",
                code="INVALID_COPY2D_GEOMETRY",
            )
        if len(spec.consumer_layer_names) < 1:
            raise ActivationPlacementError(
                f"COPY_IN for '{spec.root_name}' must feed at least one pure-HW consumer layer.",
                code="INVALID_STAGING_CONSUMERS",
            )
    elif spec.direction == StagingDirection.COPY_OUT:
        if (
            int(spec.src_slot) != int(PlacementBufferSlot.ARENA)
            or int(spec.src_space_id) != int(AddrSpaceID.ONCHIP)
            or int(spec.src_layout_kind) != int(ps.LayoutKind.ONCHIP)
        ):
            raise ActivationPlacementError(
                f"COPY_OUT for '{spec.root_name}' must read ONCHIP slot 4 / ONCHIP / ONCHIP.",
                code="INVALID_BUFFER_SLOT",
            )
        if (
            int(spec.dst_slot) != int(PlacementBufferSlot.OUTPUT)
            or int(spec.dst_space_id) != int(AddrSpaceID.OUTPUT)
            or int(spec.dst_layout_kind) != int(ps.LayoutKind.RAW)
        ):
            raise ActivationPlacementError(
                f"COPY_OUT for '{spec.root_name}' must write DDR slot 5 / OUTPUT / RAW.",
                code="INVALID_BUFFER_SLOT",
            )
        if (spec.src_offset_bytes % LITENPU_ALIGN_BYTES) != 0:
            raise ActivationPlacementError(
                f"COPY_OUT for '{spec.root_name}' ONCHIP offset {spec.src_offset_bytes} is not 64B-aligned.",
                code="INVALID_COPY2D_GEOMETRY",
            )
        if not spec.producer_layer_name:
            raise ActivationPlacementError(
                f"COPY_OUT for '{spec.root_name}' requires a pure-HW producer layer.",
                code="INVALID_STAGING_PRODUCER",
            )
    else:
        raise ActivationPlacementError(
            f"Unknown staging direction {spec.direction!r}.",
            code="INVALID_PLACEMENT",
        )


def validate_tile_blocked_decision(decision: TileBlockedRootDecision) -> None:
    """Validate ADR-0026 ``RW-3.1`` internal-only tile-blocked activation root invariants."""
    if int(decision.descriptor_layout_kind) == int(ps.LayoutKind.TILED_BLOCKED):
        raise ActivationPlacementError(
            f"Root '{decision.root_name}': LayoutKind.TILED_BLOCKED (2) is forbidden "
            "(use LayerFlags.TILE_BLOCKED_OUT/IN with RAW or ONCHIP layout kind).",
            code="LAYOUT_KIND_TILED_BLOCKED_FORBIDDEN",
        )
    if int(decision.extra_copy_descriptors) != 0:
        raise ActivationPlacementError(
            f"Root '{decision.root_name}': internal tile-blocked roots require 0 extra copy "
            f"descriptors (got {decision.extra_copy_descriptors}).",
            code="SCATTER_COPY2D_FORBIDDEN",
        )
    if decision.eligible:
        if decision.role != ActivationRole.INTERNAL:
            raise ActivationPlacementError(
                f"External {decision.role.value} root '{decision.root_name}' cannot be tile-blocked.",
                code="EXTERNAL_IO_TILE_BLOCKED_FORBIDDEN",
            )
        if decision.m_rows <= 1:
            raise ActivationPlacementError(
                f"Root '{decision.root_name}': tile-blocked layout requires M > 1 (got M={decision.m_rows}).",
                code="INTERNAL_TILE_BLOCKED_INVALID",
            )
        if not decision.producer_layer or not decision.consumer_layers:
            raise ActivationPlacementError(
                f"Root '{decision.root_name}': tile-blocked root requires pure-HW producer and consumers.",
                code="INTERNAL_TILE_BLOCKED_INVALID",
            )
        if (
            int(decision.producer_layer_flag) != int(LayerFlags.TILE_BLOCKED_OUT)
            or int(decision.consumer_layer_flag) != int(LayerFlags.TILE_BLOCKED_IN)
        ):
            raise ActivationPlacementError(
                f"Root '{decision.root_name}': tile-blocked root must encode "
                "LayerFlags.TILE_BLOCKED_OUT -> LayerFlags.TILE_BLOCKED_IN.",
                code="INTERNAL_TILE_BLOCKED_INVALID",
            )
        if int(decision.descriptor_layout_kind) not in (int(ps.LayoutKind.RAW), int(ps.LayoutKind.ONCHIP)):
            raise ActivationPlacementError(
                f"Root '{decision.root_name}': tile-blocked descriptor_layout_kind must be RAW or ONCHIP "
                f"(got {decision.descriptor_layout_kind}).",
                code="INTERNAL_TILE_BLOCKED_INVALID",
            )
        if (decision.tile_n > 0 or decision.tile_k > 0) and (
            decision.tile_n <= 0 or decision.tile_k <= 0 or decision.tile_n != decision.tile_k
        ):
            raise ActivationPlacementError(
                f"Root '{decision.root_name}': tile-blocked root requires tile_n == tile_k > 0 "
                f"(got tile_n={decision.tile_n}, tile_k={decision.tile_k}).",
                code="INTERNAL_TILE_BLOCKED_INVALID",
            )
        if (decision.row_bytes > 0 or decision.row_stride_bytes > 0) and (
            decision.row_bytes <= 0 or decision.row_stride_bytes != decision.row_bytes
        ):
            raise ActivationPlacementError(
                f"Root '{decision.root_name}': tile-blocked root requires physically contiguous "
                f"rows row_stride_bytes == row_bytes for RW-3.2 coalescing "
                f"(got row_bytes={decision.row_bytes}, row_stride_bytes={decision.row_stride_bytes}).",
                code="INTERNAL_TILE_BLOCKED_INVALID",
            )


def _validate_root_placement_decision(dec: RootPlacementDecision) -> None:
    if int(dec.layout_kind) == int(ps.LayoutKind.TILED_BLOCKED):
        raise ActivationPlacementError(
            f"Root '{dec.root_name}' uses forbidden LayoutKind.TILED_BLOCKED (2).",
            code="LAYOUT_KIND_TILED_BLOCKED_FORBIDDEN",
        )
    if dec.role in (ActivationRole.GRAPH_INPUT, ActivationRole.GRAPH_OUTPUT, ActivationRole.STATE_INOUT):
        if dec.placement_tier != PlacementTier.HOST_VISIBLE_DDR:
            code = (
                "STATE_INOUT_ONCHIP_FORBIDDEN"
                if dec.role == ActivationRole.STATE_INOUT
                else "EXTERNAL_IO_ONCHIP_FORBIDDEN"
            )
            raise ActivationPlacementError(
                f"External {dec.role.value} root '{dec.root_name}' must use HOST_VISIBLE_DDR tier "
                f"(got {dec.placement_tier.value}).",
                code=code,
            )
        validate_external_io_view(
            name=dec.root_name,
            role=dec.role,
            buffer_slot=dec.buffer_slot,
            space_id=dec.space_id,
            layout_kind=dec.layout_kind,
            tile_blocked=dec.is_tile_blocked,
            host_visible=dec.host_visible,
        )
        if dec.role == ActivationRole.STATE_INOUT and dec.staging_copy is not None:
            raise ActivationPlacementError(
                f"STATE_INOUT root '{dec.root_name}' cannot be staged to ONCHIP.",
                code="STATE_INOUT_ONCHIP_FORBIDDEN",
            )
        if dec.staging_copy is not None:
            expected_dir = (
                StagingDirection.COPY_IN
                if dec.role == ActivationRole.GRAPH_INPUT
                else StagingDirection.COPY_OUT
            )
            if dec.staging_copy.direction != expected_dir:
                raise ActivationPlacementError(
                    f"Root '{dec.root_name}' ({dec.role.value}) has mismatched staging direction "
                    f"{dec.staging_copy.direction.value}.",
                    code="INVALID_PLACEMENT",
                )
    else:
        if dec.staging_copy is not None:
            raise ActivationPlacementError(
                f"Internal root '{dec.root_name}' should not carry a graph-IO StagingCopySpec.",
                code="INVALID_PLACEMENT",
            )
        if dec.placement_tier == PlacementTier.ONCHIP_SCRATCHPAD:
            if (
                int(dec.buffer_slot) != int(PlacementBufferSlot.ARENA)
                or int(dec.space_id) != int(AddrSpaceID.ONCHIP)
                or int(dec.layout_kind) != int(ps.LayoutKind.ONCHIP)
            ):
                raise ActivationPlacementError(
                    f"Internal ONCHIP root '{dec.root_name}' must use slot 4 / AddrSpaceID.ONCHIP / LayoutKind.ONCHIP.",
                    code="INVALID_BUFFER_SLOT",
                )
            if dec.host_visible:
                raise ActivationPlacementError(
                    f"Internal ONCHIP root '{dec.root_name}' cannot be host_visible.",
                    code="HOST_COPY_FORBIDDEN",
                )
            if dec.uses_op_set_base:
                raise ActivationPlacementError(
                    f"Internal ONCHIP root '{dec.root_name}' forbids OP_SET_BASE.",
                    code="OP_SET_BASE_ONCHIP_FORBIDDEN",
                )
        elif dec.placement_tier == PlacementTier.DDR_ARENA:
            if int(dec.buffer_slot) not in (int(PlacementBufferSlot.ARENA), int(PlacementBufferSlot.ARENA_DDR)):
                raise ActivationPlacementError(
                    f"Internal DDR root '{dec.root_name}' must use slot 4 or 6 (got {dec.buffer_slot}).",
                    code="INVALID_BUFFER_SLOT",
                )
            if int(dec.space_id) != int(AddrSpaceID.ARENA):
                raise ActivationPlacementError(
                    f"Internal DDR root '{dec.root_name}' must use AddrSpaceID.ARENA (got {dec.space_id}).",
                    code="INVALID_BUFFER_SLOT",
                )
            if int(dec.layout_kind) not in (int(ps.LayoutKind.RAW), int(ps.LayoutKind.PADDED_ROW)):
                raise ActivationPlacementError(
                    f"Internal DDR root '{dec.root_name}' must use RAW or PADDED_ROW (got {dec.layout_kind}).",
                    code="INVALID_PLACEMENT",
                )
        else:
            raise ActivationPlacementError(
                f"Internal root '{dec.root_name}' cannot use tier {dec.placement_tier.value}.",
                code="INVALID_PLACEMENT",
            )


def validate_placement_plan(plan: ActivationPlacementPlan) -> None:
    """Enforce all cross-plan ADR-0026 invariants on :class:`ActivationPlacementPlan`."""
    if plan.onchip_budget_bytes < 0 or plan.total_onchip_bytes < 0:
        raise ActivationPlacementError(
            f"ONCHIP bytes must be non-negative (used={plan.total_onchip_bytes}, budget={plan.onchip_budget_bytes}).",
            code="ONCHIP_CAPACITY_EXCEEDED",
        )
    if plan.total_onchip_bytes > plan.onchip_budget_bytes:
        raise ActivationPlacementError(
            f"total_onchip_bytes ({plan.total_onchip_bytes}) exceeds onchip_budget_bytes ({plan.onchip_budget_bytes}).",
            code="ONCHIP_CAPACITY_EXCEEDED",
        )
    if plan.uses_slot6_ddr_sibling and not plan.uses_onchip_slot4:
        raise ActivationPlacementError(
            "Slot 6 DDR arena sibling is only valid when slot 4 carries ONCHIP.",
            code="INVALID_BUFFER_SLOT",
        )
    expected_slots = 7 if plan.uses_slot6_ddr_sibling else 6
    if int(plan.slot_count) != expected_slots:
        raise ActivationPlacementError(
            f"slot_count ({plan.slot_count}) must equal {expected_slots}.",
            code="INVALID_BUFFER_SLOT",
        )

    # Single-space per slot invariant & no TILED_BLOCKED layout kind.
    slot_spaces: dict[int, set[int]] = {}
    seen_copy_keys: set[tuple[str, StagingDirection]] = set()
    onchip_intervals: list[tuple[int, int, int, int, str]] = []
    chain_spans: dict[str, tuple[int, int, int, int]] = {}

    for rname, dec in plan.roots.items():
        _validate_root_placement_decision(dec)
        slot_spaces.setdefault(int(dec.buffer_slot), set()).add(int(dec.space_id))
        if rname in plan.state_inout_roots:
            if dec.role != ActivationRole.STATE_INOUT or dec.is_onchip or dec.is_staged_to_onchip or dec.is_tile_blocked:
                raise ActivationPlacementError(
                    f"STATE_INOUT root '{rname}' must remain host-visible DDR without ONCHIP staging or tile-blocking.",
                    code="STATE_INOUT_ONCHIP_FORBIDDEN",
                )
        if dec.is_onchip:
            if not plan.uses_onchip_slot4:
                raise ActivationPlacementError(
                    f"ONCHIP root '{rname}' present while uses_onchip_slot4 is False.",
                    code="INVALID_BUFFER_SLOT",
                )
            # Collapse in-place residual chains onto chain root before overlap checking.
            chain_root = rname
            seen_chain: set[str] = {chain_root}
            while True:
                cur_dec = plan.roots.get(chain_root)
                if cur_dec is None or cur_dec.inplace_parent is None:
                    break
                par = cur_dec.inplace_parent
                par_dec = plan.roots.get(par)
                if par_dec is None or not par_dec.is_onchip or par in seen_chain:
                    break
                seen_chain.add(par)
                chain_root = par
            end_off = int(dec.offset_bytes) + int(dec.size_bytes)
            if end_off > plan.total_onchip_bytes or end_off > plan.onchip_budget_bytes:
                raise ActivationPlacementError(
                    f"ONCHIP root '{rname}' [{dec.offset_bytes}, {end_off}) exceeds ONCHIP budget.",
                    code="ONCHIP_CAPACITY_EXCEEDED",
                )
            if chain_root in chain_spans:
                c_off, c_end, c_b, c_d = chain_spans[chain_root]
                chain_spans[chain_root] = (
                    c_off,
                    max(c_end, end_off),
                    min(c_b, int(dec.first_step)),
                    max(c_d, int(dec.last_step)),
                )
            else:
                chain_spans[chain_root] = (
                    int(dec.offset_bytes),
                    end_off,
                    int(dec.first_step),
                    int(dec.last_step),
                )
        elif dec.role == ActivationRole.INTERNAL:
            if plan.uses_onchip_slot4 and int(dec.buffer_slot) == int(PlacementBufferSlot.ARENA):
                raise ActivationPlacementError(
                    f"DDR internal root '{rname}' cannot share ONCHIP slot 4; must use slot 6.",
                    code="INVALID_BUFFER_SLOT",
                )
            if not plan.uses_slot6_ddr_sibling and int(dec.buffer_slot) == int(PlacementBufferSlot.ARENA_DDR):
                raise ActivationPlacementError(
                    f"DDR internal root '{rname}' uses slot 6 while uses_slot6_ddr_sibling is False.",
                    code="INVALID_BUFFER_SLOT",
                )

    for chain_root, (off, end_off, fb, ld) in sorted(chain_spans.items()):
        onchip_intervals.append((off, end_off, fb, ld, chain_root))

    for spec in plan.staging_copies:
        validate_staging_copy_spec(spec)
        if spec.root_name in plan.state_inout_roots:
            raise ActivationPlacementError(
                f"STATE_INOUT root '{spec.root_name}' cannot appear in staging_copies.",
                code="STATE_INOUT_ONCHIP_FORBIDDEN",
            )
        copy_key = (spec.root_name, spec.direction)
        if copy_key in seen_copy_keys:
            raise ActivationPlacementError(
                f"Duplicate staging copy for '{spec.root_name}' ({spec.direction.value}); "
                "strictly 1 contiguous COPY_2D per staged root is allowed.",
                code="SCATTER_COPY2D_FORBIDDEN",
            )
        seen_copy_keys.add(copy_key)
        if not plan.uses_onchip_slot4:
            raise ActivationPlacementError(
                f"Staging copy for '{spec.root_name}' requires uses_onchip_slot4=True.",
                code="INVALID_BUFFER_SLOT",
            )
        slot_spaces.setdefault(int(spec.src_slot), set()).add(int(spec.src_space_id))
        slot_spaces.setdefault(int(spec.dst_slot), set()).add(int(spec.dst_space_id))
        oc_off = spec.onchip_offset_bytes
        oc_end = oc_off + int(spec.aligned_bytes)
        if oc_end > plan.total_onchip_bytes or oc_end > plan.onchip_budget_bytes:
            raise ActivationPlacementError(
                f"Staged shadow '{spec.staged_tensor_name}' [{oc_off}, {oc_end}) exceeds ONCHIP budget.",
                code="ONCHIP_CAPACITY_EXCEEDED",
            )
        onchip_intervals.append((oc_off, oc_end, int(spec.first_step), int(spec.last_step), spec.staged_tensor_name))

    # Enforce strict single-space-per-slot across all slots.
    for slot_id, spaces in sorted(slot_spaces.items()):
        if len(spaces) > 1:
            raise ActivationPlacementError(
                f"Buffer slot {slot_id} mixes multiple address spaces {sorted(spaces)}.",
                code="INVALID_BUFFER_SLOT",
            )

    # Enforce non-overlapping live intervals inside ONCHIP slot 4.
    n_iv = len(onchip_intervals)
    for i in range(n_iv):
        off_a, end_a, fb_a, ld_a, name_a = onchip_intervals[i]
        for j in range(i + 1, n_iv):
            off_b, end_b, fb_b, ld_b, name_b = onchip_intervals[j]
            time_overlaps = not (ld_a < fb_b or ld_b < fb_a)
            byte_overlaps = not (end_a <= off_b or end_b <= off_a)
            if time_overlaps and byte_overlaps:
                raise ActivationPlacementError(
                    f"ONCHIP live interval overlap between '{name_a}' [{off_a},{end_a})@[{fb_a},{ld_a}] "
                    f"and '{name_b}' [{off_b},{end_b})@[{fb_b},{ld_b}].",
                    code="ONCHIP_OVERLAP",
                )

    # Validate RW-3.1 internal tile-blocked roots consistency.
    for rname in sorted(plan.tile_blocked_roots):
        dec = plan.roots.get(rname)
        if dec is not None and dec.role != ActivationRole.INTERNAL:
            raise ActivationPlacementError(
                f"External {dec.role.value} root '{rname}' is forbidden in tile_blocked_roots.",
                code="EXTERNAL_IO_TILE_BLOCKED_FORBIDDEN",
            )
        tb_dec = plan.tile_blocked_decisions.get(rname)
        if tb_dec is None or not tb_dec.eligible:
            raise ActivationPlacementError(
                f"Root '{rname}' listed in tile_blocked_roots without eligible TileBlockedRootDecision.",
                code="INTERNAL_TILE_BLOCKED_INVALID",
            )
    for tb_dec in plan.tile_blocked_decisions.values():
        validate_tile_blocked_decision(tb_dec)


# RW-3.1 Internal Tile-Blocked Eligibility Planner -------------------------------------------------

def _is_tb_passthrough_layer(layer: LayerIR) -> bool:
    """Return True for pure-HW pointwise ops eligible to pass through TILE_BLOCKED layout."""
    if layer.op_type == OpType.LUT_ACT:
        return len(layer.inputs) == 1
    if layer.op_type in (OpType.ELEMWISE_ADD, OpType.ELEMWISE_MUL):
        return len(layer.inputs) == 2 and (not bool(layer.broadcast_in2))
    return False


def _estimate_layer_offchip_io_bytes(
    layer: LayerIR,
    alias_dict: Mapping[str, str],
    tensors: Mapping[str, TensorIR],
    tb_roots: set[str],
    hw_config: HardwareConfig,
    *,
    out_ok: bool,
) -> tuple[int, list[tuple[str, int]]]:
    """Return ``(producer_write_bytes, [(input_root, consumer_read_bytes), ...])`` for ONCHIP value."""
    if _is_metadata_passthrough_op(layer.op_type):
        return 0, []

    tm, tn, tk = int(hw_config.tile_m), int(hw_config.tile_n), int(hw_config.tile_k)
    dma_bytes = max(1, int(hw_config.dma_bus_width) // 8)

    r_out = resolve_alias_root(alias_dict, layer.output)
    out_t = tensors.get(layer.output)
    eb_out = max(1, int(dtype_element_bytes(int(out_t.dtype)))) if out_t is not None else 1
    m_rows = max(1, int(layer.out_h) * int(layer.out_w))
    in_rows = max(1, int(layer.in_h) * int(layer.in_w))

    # 1. Producer write bytes saved if `r_out` resides in ONCHIP.
    if r_out in tb_roots:
        write_bytes = tile_blocked_alloc_bytes(m_rows, align_up(int(layer.out_c), tn), tm, tn)
    elif _is_linear_hw_op(layer.op_type):
        groups = max(1, int(layer.group)) if layer.op_type == OpType.CONV2D else 1
        c_out_g = max(1, int(layer.out_c) // groups)
        n_pad_tot = groups * align_up(c_out_g, tn)
        write_bytes = m_rows * n_pad_tot * eb_out
    elif layer.op_type == OpType.BATCHED_MATMUL:
        _batch, _m_per, tot_m, _b_cols, _, _b_tot_rows = bmm_dims(layer)
        write_bytes = max(1, tot_m) * align_up(int(layer.out_c), tn) * eb_out
    elif layer.op_type == OpType.TRANSPOSE_2D:
        batch = max(1, int(layer.batch_count))
        if layer.transpose_subop == TRANSPOSE_SUBOP_MAT2D:
            write_bytes = batch * max(1, int(layer.in_c)) * align_up(int(layer.out_c), tm) * eb_out
        else:
            write_bytes = batch * max(1, int(layer.out_w) * int(layer.in_w)) * align_up(int(layer.in_c), dma_bytes) * eb_out
    elif out_ok:
        write_bytes = m_rows * align_up(int(layer.out_c) * eb_out, dma_bytes)
    else:
        write_bytes = int(out_t.nbytes) if out_t is not None else (m_rows * int(layer.out_c) * eb_out)

    # 2. Consumer read bytes saved per input port if `r_in` resides in ONCHIP.
    read_entries: list[tuple[str, int]] = []
    for port_idx, inp in enumerate(layer.inputs):
        r_in = resolve_alias_root(alias_dict, inp)
        in_t = tensors.get(inp)
        eb_in = max(1, int(dtype_element_bytes(int(in_t.dtype)))) if in_t is not None else 1
        if _is_linear_hw_op(layer.op_type) and port_idx == 0:
            groups = max(1, int(layer.group)) if layer.op_type == OpType.CONV2D else 1
            c_out_g = max(1, int(layer.out_c) // groups)
            n_tiles = max(1, align_up(c_out_g, tn) // tn)
            if r_in in tb_roots:
                one_pass = tile_blocked_alloc_bytes(in_rows, align_up(int(layer.in_c), tk), tm, tk)
            else:
                in_row_b = align_up(int(layer.in_c), tk) * eb_in
                one_pass = in_rows * in_row_b
            read_bytes = n_tiles * one_pass
        elif layer.op_type == OpType.BATCHED_MATMUL:
            _batch, m_per, tot_m, b_cols, _, b_tot_rows = bmm_dims(layer)
            if port_idx == 0:
                n_tiles = max(1, align_up(int(layer.out_c), tn) // tn)
                read_bytes = n_tiles * max(1, tot_m) * align_up(int(layer.in_c), tk) * eb_in
            else:
                m_tiles_per = max(1, (max(1, m_per) + tm - 1) // tm)
                b_row_b = align_up(max(1, b_cols), tk if layer.transpose_b else tn) * eb_in
                read_bytes = m_tiles_per * max(1, b_tot_rows) * b_row_b
        elif layer.op_type in (OpType.ELEMWISE_ADD, OpType.ELEMWISE_MUL):
            if port_idx == 1 and layer.broadcast_in2:
                read_bytes = align_up(int(layer.in_c) * eb_in, dma_bytes)
            elif r_in in tb_roots:
                read_bytes = tile_blocked_alloc_bytes(in_rows, align_up(int(layer.in_c), tk), tm, tk)
            else:
                read_bytes = in_rows * align_up(int(layer.in_c) * eb_in, dma_bytes)
        elif layer.op_type == OpType.LUT_ACT:
            if r_in in tb_roots:
                read_bytes = tile_blocked_alloc_bytes(in_rows, align_up(int(layer.in_c), tk), tm, tk)
            else:
                read_bytes = in_rows * align_up(int(layer.in_c) * eb_in, dma_bytes)
        elif layer.op_type in (
            OpType.DEPTHWISE_CONV2D,
            OpType.MAXPOOL2D,
            OpType.AVGPOOL2D,
            OpType.GLOBAL_AVGPOOL2D,
            OpType.GLOBAL_MAXPOOL2D,
            OpType.LAYERNORM,
            OpType.RMSNORM,
            OpType.SOFTMAX,
            OpType.CONCAT,
            OpType.SLICE,
            OpType.PAD,
            OpType.RESIZE_NEAREST,
        ):
            read_bytes = in_rows * align_up(int(layer.in_c) * eb_in, dma_bytes)
        else:
            read_bytes = int(in_t.nbytes) if in_t is not None else (in_rows * int(layer.in_c) * eb_in)
        read_entries.append((r_in, max(0, int(read_bytes))))

    return max(0, int(write_bytes)), read_entries


def evaluate_internal_tile_blocked_roots(
    layers: Sequence[LayerIR],
    tensors: Mapping[str, TensorIR],
    input_name: str | list[str] | tuple[str, ...],
    output_name: str | list[str] | tuple[str, ...],
    hw_config: HardwareConfig,
    alias_parent: Mapping[str, str],
    reshaped_roots: set[str] | frozenset[str],
    *,
    enabled: bool = True,
    state_inout_roots: Iterable[str] = (),
    require_aligned_m: bool = False,
    require_aligned_k: bool = False,
) -> dict[str, TileBlockedRootDecision]:
    """Evaluate ``RW-3.1`` tile-blocked eligibility for every produced root (ADR-0026 §3).

    Propagates ``TILE_BLOCKED`` across connected equivalence classes of internal roots linked
    by pure-HW passthrough ops (non-broadcast ``ELEMWISE_ADD`` / ``ELEMWISE_MUL``, ``LUT_ACT``)
    with all-or-nothing closure and strict ``cols % tile_n == 0`` zero-K-padding invariant.
    """
    alias_dict = dict(alias_parent)
    in_roots = {resolve_alias_root(alias_dict, n) for n in as_name_tuple(input_name)}
    out_roots = {resolve_alias_root(alias_dict, n) for n in as_name_tuple(output_name)}
    state_roots = {resolve_alias_root(alias_dict, n) for n in state_inout_roots}
    io_roots = in_roots | out_roots | state_roots
    has_lowbit = HWFeature.LOWBIT in hw_config.features
    has_pw = HWFeature.POINTWISE in hw_config.features
    tm, tn, tk = int(hw_config.tile_m), int(hw_config.tile_n), int(hw_config.tile_k)
    dma_bytes = max(1, int(hw_config.dma_bus_width) // 8)

    producers_by_root: dict[str, list[LayerIR]] = {}
    consumers_by_root: dict[str, list[tuple[LayerIR, int]]] = {}
    passthrough_layers: list[LayerIR] = []
    for ly in layers:
        if ly.op_type == OpType.FLATTEN_RESHAPE:
            continue
        producers_by_root.setdefault(resolve_alias_root(alias_dict, ly.output), []).append(ly)
        for port_idx, inp in enumerate(ly.inputs):
            consumers_by_root.setdefault(resolve_alias_root(alias_dict, inp), []).append((ly, port_idx))
        if _is_tb_passthrough_layer(ly):
            passthrough_layers.append(ly)

    all_roots = sorted(set(producers_by_root) | io_roots)
    all_roots_set = set(all_roots)
    uf_universe = sorted(all_roots_set | set(consumers_by_root))

    # Build connected equivalence classes across passthrough ops using Union-Find.
    uf_parent: dict[str, str] = {r: r for r in uf_universe}

    def _uf_find(x: str) -> str:
        while uf_parent[x] != x:
            uf_parent[x] = uf_parent[uf_parent[x]]
            x = uf_parent[x]
        return x

    def _uf_union(a: str, b: str) -> None:
        ra, rb = _uf_find(a), _uf_find(b)
        if ra != rb:
            if ra < rb:
                uf_parent[rb] = ra
            else:
                uf_parent[ra] = rb

    for ly in passthrough_layers:
        touched = [resolve_alias_root(alias_dict, inp) for inp in ly.inputs]
        touched.append(resolve_alias_root(alias_dict, ly.output))
        first_r = touched[0]
        for other_r in touched[1:]:
            _uf_union(first_r, other_r)

    comp_roots_map: dict[str, list[str]] = {}
    for r in uf_universe:
        comp_roots_map.setdefault(_uf_find(r), []).append(r)

    comp_pt_layers_map: dict[str, list[LayerIR]] = {}
    for ly in passthrough_layers:
        comp_id = _uf_find(resolve_alias_root(alias_dict, ly.output))
        comp_pt_layers_map.setdefault(comp_id, []).append(ly)

    def _root_role(rname: str) -> ActivationRole:
        if rname in state_roots:
            return ActivationRole.STATE_INOUT
        if rname in in_roots:
            return ActivationRole.GRAPH_INPUT
        if rname in out_roots:
            return ActivationRole.GRAPH_OUTPUT
        return ActivationRole.INTERNAL

    def _root_meta(rname: str) -> tuple[ActivationRole, list[LayerIR], list[tuple[LayerIR, int]], str | None, tuple[str, ...], TensorIR | None, int, int]:
        role = _root_role(rname)
        prods = producers_by_root.get(rname, [])
        cons_list = consumers_by_root.get(rname, [])
        prod_name = prods[0].name if len(prods) == 1 else None
        cons_names = tuple(c.name for c, _ in cons_list)
        sample_t = tensors.get(prods[0].output) if prods else tensors.get(rname)
        if sample_t is not None:
            h, w, c = sample_t.shape_nhwc
            m_rows, cols = int(h) * int(w), int(c)
        else:
            m_rows, cols = 0, 0
        return role, prods, cons_list, prod_name, cons_names, sample_t, m_rows, cols

    def _make_ineligible(
        rname: str,
        role: ActivationRole,
        m_rows: int,
        cols: int,
        prod_name: str | None,
        cons_names: tuple[str, ...],
        reason: str,
    ) -> TileBlockedRootDecision:
        return TileBlockedRootDecision(
            root_name=rname,
            role=role,
            eligible=False,
            reason=reason,
            m_rows=m_rows,
            cols=cols,
            producer_layer=prod_name,
            consumer_layers=cons_names,
            producer_layer_flag=0,
            consumer_layer_flag=0,
            descriptor_layout_kind=int(ps.LayoutKind.RAW),
            extra_copy_descriptors=0,
            span_bytes=0,
        )

    def _linear_producer_rejection(prod: LayerIR) -> str | None:
        if not _is_linear_hw_op(prod.op_type):
            return "non_linear_producer"
        if prod.w_dtype in (DType.INT4, DType.UINT4) and not has_lowbit:
            return "missing_lowbit_feature"
        if linear_needs_pointwise(prod) and not has_pw:
            return "missing_pointwise_feature"
        if max(1, int(prod.group)) != 1:
            return "grouped_conv_unsupported"
        return None

    decisions: dict[str, TileBlockedRootDecision] = {}

    for comp_id in sorted(comp_roots_map):
        comp_roots = sorted(comp_roots_map[comp_id])
        comp_pt_layers = comp_pt_layers_map.get(comp_id, [])

        # Fast path: single-root component with no passthrough ops touching it preserves
        # exact legacy single-root checks & rejection reasons.
        if not comp_pt_layers:
            for rname in comp_roots:
                if rname not in all_roots_set:
                    continue
                role, prods, cons_list, prod_name, cons_names, sample_t, m_rows, cols = _root_meta(rname)
                if role != ActivationRole.INTERNAL:
                    decisions[rname] = _make_ineligible(rname, role, m_rows, cols, prod_name, cons_names, "external_io_root_forbidden")
                    continue
                if not enabled:
                    decisions[rname] = _make_ineligible(rname, role, m_rows, cols, prod_name, cons_names, "tile_blocked_disabled")
                    continue
                if tn != tk:
                    decisions[rname] = _make_ineligible(rname, role, m_rows, cols, prod_name, cons_names, "tile_n_ne_tile_k")
                    continue
                if rname in reshaped_roots:
                    decisions[rname] = _make_ineligible(rname, role, m_rows, cols, prod_name, cons_names, "reshaped_root")
                    continue
                if len(prods) != 1:
                    decisions[rname] = _make_ineligible(rname, role, m_rows, cols, prod_name, cons_names, "non_single_producer")
                    continue
                prod = prods[0]
                lin_rej = _linear_producer_rejection(prod)
                if lin_rej is not None:
                    decisions[rname] = _make_ineligible(rname, role, m_rows, cols, prod_name, cons_names, lin_rej)
                    continue
                if sample_t is None or sample_t.dtype not in (DType.INT8, DType.UINT8):
                    decisions[rname] = _make_ineligible(rname, role, m_rows, cols, prod_name, cons_names, "unsupported_dtype")
                    continue
                if cols <= 0:
                    decisions[rname] = _make_ineligible(rname, role, m_rows, cols, prod_name, cons_names, "empty_tensor")
                    continue
                if m_rows <= 1:
                    decisions[rname] = _make_ineligible(rname, role, m_rows, cols, prod_name, cons_names, "m_eq_1_stays_row_major")
                    continue
                if require_aligned_m and (m_rows % tm) != 0:
                    decisions[rname] = _make_ineligible(rname, role, m_rows, cols, prod_name, cons_names, "unaligned_m_tile")
                    continue
                if require_aligned_k and (cols % tn) != 0:
                    decisions[rname] = _make_ineligible(rname, role, m_rows, cols, prod_name, cons_names, "unaligned_k_tile")
                    continue
                if not cons_list:
                    decisions[rname] = _make_ineligible(rname, role, m_rows, cols, prod_name, cons_names, "no_consumers")
                    continue
                if not all(port_idx == 0 and is_direct_hw_gemm_consumer(cons, hw_config) for cons, port_idx in cons_list):
                    decisions[rname] = _make_ineligible(rname, role, m_rows, cols, prod_name, cons_names, "non_direct_hw_gemm_consumer")
                    continue

                n_pad = align_up(cols, tn)
                tb_span = tile_blocked_alloc_bytes(m_rows, n_pad, tm, tk)
                decisions[rname] = TileBlockedRootDecision(
                    root_name=rname,
                    role=ActivationRole.INTERNAL,
                    eligible=True,
                    reason="eligible_internal_pure_hw_producer_consumer",
                    m_rows=m_rows,
                    cols=cols,
                    producer_layer=prod.name,
                    consumer_layers=cons_names,
                    producer_layer_flag=int(LayerFlags.TILE_BLOCKED_OUT),
                    consumer_layer_flag=int(LayerFlags.TILE_BLOCKED_IN),
                    descriptor_layout_kind=int(ps.LayoutKind.RAW),
                    extra_copy_descriptors=0,
                    span_bytes=tb_span,
                    tile_m=tm,
                    tile_n=tn,
                    tile_k=tk,
                    row_bytes=tn,
                    row_stride_bytes=tn,
                )
            continue

        # Multi-root (or self-passthrough) equivalence class linked by pure-HW passthrough ops.
        pt_layer_ids = {id(ly) for ly in comp_pt_layers}
        meta_by_root = {rname: _root_meta(rname) for rname in comp_roots}
        root_own_reason: dict[str, str] = {}
        class_failure: str | None = None

        if not enabled:
            class_failure = "tile_blocked_disabled"
        elif tn != tk:
            class_failure = "tile_n_ne_tile_k"
        elif not has_pw:
            class_failure = "missing_pointwise_feature"

        class_shape: tuple[int, int] | None = None
        has_linear_producer = False
        has_direct_gemm_consumer = False

        for rname in comp_roots:
            role, prods, cons_list, _prod_name, _cons_names, sample_t, m_rows, cols = meta_by_root[rname]
            rej: str | None = None
            if role != ActivationRole.INTERNAL:
                rej = "external_io_root_forbidden"
            elif rname in reshaped_roots:
                rej = "reshaped_root"
            elif len(prods) != 1:
                rej = "non_single_producer"
            elif sample_t is None or sample_t.dtype not in (DType.INT8, DType.UINT8):
                rej = "unsupported_dtype"
            elif cols <= 0:
                rej = "empty_tensor"
            elif m_rows <= 1:
                rej = "m_eq_1_stays_row_major"
            elif (cols % tn) != 0:
                rej = "passthrough_unaligned_cols"
            elif (m_rows % tm) != 0:
                rej = "passthrough_unaligned_m"
            else:
                tb_span = tile_blocked_alloc_bytes(m_rows, cols, tm, tk)
                if tb_span <= 0 or (tb_span % dma_bytes) != 0:
                    rej = "passthrough_unaligned_dma_span"
                else:
                    if class_shape is None:
                        class_shape = (m_rows, cols)
                    elif class_shape != (m_rows, cols):
                        rej = "passthrough_shape_mismatch"

            if rej is None:
                prod = prods[0]
                if id(prod) in pt_layer_ids:
                    pass
                else:
                    lin_rej = _linear_producer_rejection(prod)
                    if lin_rej is not None:
                        rej = lin_rej
                    else:
                        has_linear_producer = True

            if rej is None:
                if not cons_list:
                    rej = "no_consumers"
                else:
                    for cons, port_idx in cons_list:
                        if id(cons) in pt_layer_ids:
                            continue
                        if port_idx == 0 and is_direct_hw_gemm_consumer(cons, hw_config):
                            has_direct_gemm_consumer = True
                            continue
                        rej = "non_direct_hw_gemm_consumer"
                        break

            if rej is not None:
                root_own_reason[rname] = rej
                if class_failure is None:
                    class_failure = rej

        if class_failure is None and class_shape is not None:
            exp_m, exp_c = class_shape
            for ly in comp_pt_layers:
                if (
                    int(ly.in_h) * int(ly.in_w) != exp_m
                    or int(ly.out_h) * int(ly.out_w) != exp_m
                    or int(ly.in_c) != exp_c
                    or int(ly.out_c) != exp_c
                ):
                    class_failure = "passthrough_shape_mismatch"
                    break
                if ly.in_dtype not in (DType.INT8, DType.UINT8) or ly.out_dtype not in (DType.INT8, DType.UINT8):
                    class_failure = "unsupported_dtype"
                    break
                if ly.op_type in (OpType.ELEMWISE_ADD, OpType.ELEMWISE_MUL):
                    if ly.in2_dtype not in (DType.INT8, DType.UINT8):
                        class_failure = "unsupported_dtype"
                        break
                    if bool(ly.broadcast_in2):
                        class_failure = "passthrough_broadcast_in2"
                        break
                if ly.fused_lut and ly.pre_lut_dtype is not None and ly.pre_lut_dtype not in (DType.INT8, DType.UINT8):
                    class_failure = "unsupported_dtype"
                    break

        if class_failure is None and not (has_linear_producer or has_direct_gemm_consumer):
            class_failure = "passthrough_no_linear_or_gemm_anchor"

        if class_failure is not None:
            for rname in comp_roots:
                if rname not in all_roots_set:
                    continue
                role, _prods, _cons_list, prod_name, cons_names, _sample_t, m_rows, cols = meta_by_root[rname]
                if role != ActivationRole.INTERNAL:
                    reason = "external_io_root_forbidden"
                else:
                    reason = root_own_reason.get(rname, class_failure)
                decisions[rname] = _make_ineligible(rname, role, m_rows, cols, prod_name, cons_names, reason)
            continue

        assert class_shape is not None
        tb_span = tile_blocked_alloc_bytes(class_shape[0], class_shape[1], tm, tk)
        for rname in comp_roots:
            if rname not in all_roots_set:
                continue
            _role, prods, _cons_list, _prod_name, cons_names, _sample_t, m_rows, cols = meta_by_root[rname]
            decisions[rname] = TileBlockedRootDecision(
                root_name=rname,
                role=ActivationRole.INTERNAL,
                eligible=True,
                reason="eligible_internal_pure_hw_passthrough_chain",
                m_rows=m_rows,
                cols=cols,
                producer_layer=prods[0].name,
                consumer_layers=cons_names,
                producer_layer_flag=int(LayerFlags.TILE_BLOCKED_OUT),
                consumer_layer_flag=int(LayerFlags.TILE_BLOCKED_IN),
                descriptor_layout_kind=int(ps.LayoutKind.RAW),
                extra_copy_descriptors=0,
                span_bytes=tb_span,
                tile_m=tm,
                tile_n=tn,
                tile_k=tk,
                row_bytes=tn,
                row_stride_bytes=tn,
            )

    return decisions


def select_internal_tile_blocked_roots(
    layers: Sequence[LayerIR],
    tensors: Mapping[str, TensorIR],
    input_name: str | list[str] | tuple[str, ...],
    output_name: str | list[str] | tuple[str, ...],
    hw_config: HardwareConfig,
    alias_parent: Mapping[str, str],
    reshaped_roots: set[str] | frozenset[str],
    *,
    enabled: bool = True,
    state_inout_roots: Iterable[str] = (),
    require_aligned_m: bool = False,
    require_aligned_k: bool = False,
) -> set[str]:
    """Return the set of internal roots eligible for ``RW-3.1`` tile-blocked layout."""
    decisions = evaluate_internal_tile_blocked_roots(
        layers,
        tensors,
        input_name,
        output_name,
        hw_config,
        alias_parent,
        reshaped_roots,
        enabled=enabled,
        state_inout_roots=state_inout_roots,
        require_aligned_m=require_aligned_m,
        require_aligned_k=require_aligned_k,
    )
    return {rname for rname, dec in decisions.items() if dec.eligible}


# TensorDMA `rd_target_match` Switching Drain Cost Model -------------------------------------------

def evaluate_rd_target_switch_cost(
    *,
    root_name: str,
    direction: StagingDirection,
    m_rows: int,
    k_cols: int,
    elem_bytes: int,
    row_stride_bytes: int,
    consumer_layers: Sequence[LayerIR],
    hw_config: HardwareConfig,
    policy: ActivationPlacementPolicy,
    all_consumers_pure_hw: bool,
    producer_pure_hw: bool = True,
    is_state_inout: bool = False,
    is_passthrough_io: bool = False,
    dtype_supported: bool = True,
) -> RdTargetSwitchCost:
    """Evaluate graph-IO ONCHIP staging profitability under ``TensorDMA`` ``rd_target_match``."""
    dma_bytes = max(1, int(hw_config.dma_bus_width) // 8)
    tm, tn, tk = int(hw_config.tile_m), int(hw_config.tile_n), int(hw_config.tile_k)
    m_i = max(0, int(m_rows))
    k_i = max(0, int(k_cols))
    eb_i = max(1, int(elem_bytes))
    row_bytes = max(0, int(row_stride_bytes))
    tensor_bytes = m_i * row_bytes
    aligned_bytes = align_up(tensor_bytes, LITENPU_ALIGN_BYTES) if tensor_bytes > 0 else 0
    onchip_budget = effective_onchip_budget(hw_config, policy)

    consumer_count = 0
    gemm_conv_consumer_count = 0
    reuse_factor = 0
    switch_events = 0

    for ly in consumer_layers:
        if _is_metadata_passthrough_op(ly.op_type):
            continue
        consumer_count += 1
        if _is_linear_hw_op(ly.op_type):
            gemm_conv_consumer_count += 1
            groups = max(1, int(ly.group)) if ly.op_type == OpType.CONV2D else 1
            c_out_g = max(1, int(ly.out_c) // groups)
            n_tiles = max(1, align_up(c_out_g, tn) // tn)
            ly_m = max(1, int(ly.out_h) * int(ly.out_w))
            m_tiles = max(1, (ly_m + tm - 1) // tm)
            if ly.op_type == OpType.CONV2D:
                k_eff = int(ly.kernel_shape[0]) * int(ly.kernel_shape[1]) * max(1, int(ly.in_c) // groups)
            else:
                k_eff = max(1, int(ly.in_c))
            k_tiles = max(1, align_up(k_eff, tk) // tk)
            reuse_factor += n_tiles
            switch_events += 2 * m_tiles * n_tiles * k_tiles
        else:
            reuse_factor += 1

    if direction == StagingDirection.COPY_IN:
        ddr_reads_saved_bytes = max(0, (reuse_factor - 1) * tensor_bytes)
    else:
        ddr_reads_saved_bytes = max(0, reuse_factor * tensor_bytes)
    copy_ddr_bytes = tensor_bytes
    ddr_cycles_saved = (ddr_reads_saved_bytes // dma_bytes) * int(policy.ddr_beat_cost_cycles)
    drain_cycles = switch_events * int(policy.rd_switch_drain_cycles)
    net_cycle_benefit = ddr_cycles_saved - drain_cycles

    m1_gated = False
    eligible = False
    reason = "ineligible"

    if is_state_inout:
        reason = "state_inout_host_visible_only"
    elif is_passthrough_io:
        reason = "passthrough_io_root"
    elif direction == StagingDirection.COPY_IN and not policy.enable_graph_io_staging:
        reason = "graph_io_staging_disabled"
    elif direction == StagingDirection.COPY_OUT and not policy.enable_output_staging:
        reason = "output_staging_disabled"
    elif onchip_budget <= 0:
        reason = "onchip_disabled"
    elif HWFeature.POINTWISE not in hw_config.features:
        reason = "pointwise_required_for_copy2d"
    elif not dtype_supported:
        reason = "unsupported_staging_dtype"
    elif m_i <= 0 or row_bytes <= 0:
        reason = "empty_tensor"
    elif m_i > _DMA2D_MAX_ROWS or (row_bytes % dma_bytes) != 0:
        reason = "unaligned_or_oversized_copy2d"
    elif aligned_bytes > onchip_budget:
        reason = "exceeds_onchip_budget"
    elif direction == StagingDirection.COPY_OUT and not producer_pure_hw:
        reason = "hybrid_cpu_producer"
    elif consumer_count == 0:
        reason = "no_consumers"
    elif not all_consumers_pure_hw:
        reason = "hybrid_cpu_consumer"
    elif gemm_conv_consumer_count < 1:
        reason = "no_pure_hw_gemm_conv_consumer"
    elif direction == StagingDirection.COPY_IN and reuse_factor < int(policy.min_reuse_factor):
        reason = "insufficient_reuse"
    elif direction == StagingDirection.COPY_OUT and reuse_factor < 1:
        reason = "insufficient_reuse"
    elif m_i <= 1:
        if not policy.allow_m1_io_staging:
            m1_gated = True
            reason = "gated_m1_rd_target_match"
        elif policy.require_net_cycle_gain_for_m1_opt_in and net_cycle_benefit <= 0:
            m1_gated = True
            reason = "gated_m1_net_cost_negative"
        else:
            eligible = True
            reason = "eligible_m1_policy_opt_in"
    else:
        eligible = True
        reason = "eligible_m_gt_1_fanout" if consumer_count > 1 else "eligible_m_gt_1_reused"

    return RdTargetSwitchCost(
        root_name=str(root_name),
        direction=direction,
        m_rows=m_i,
        k_cols=k_i,
        elem_bytes=eb_i,
        tensor_bytes=tensor_bytes,
        aligned_bytes=aligned_bytes,
        reuse_factor=reuse_factor,
        consumer_count=consumer_count,
        gemm_conv_consumer_count=gemm_conv_consumer_count,
        estimated_ddr_reads_saved_bytes=ddr_reads_saved_bytes,
        estimated_copy_ddr_bytes=copy_ddr_bytes,
        estimated_switch_events=switch_events,
        estimated_drain_cycles=drain_cycles,
        estimated_ddr_cycles_saved=ddr_cycles_saved,
        net_cycle_benefit=net_cycle_benefit,
        m1_gated=m1_gated,
        eligible=eligible,
        reason=reason,
    )


# Unified Single-Source-of-Truth Activation Placement Planner --------------------------------------

def _unique_shadow_name(prefix: str, root_name: str, existing: set[str]) -> str:
    cand = f"{prefix}{root_name}"
    if cand not in existing:
        existing.add(cand)
        return cand
    idx = 1
    while True:
        alt = f"{cand}_{idx}"
        if alt not in existing:
            existing.add(alt)
            return alt
        idx += 1


def plan_activation_placement(
    layers: Sequence[LayerIR],
    tensors: Mapping[str, TensorIR],
    input_name: str | list[str] | tuple[str, ...],
    output_name: str | list[str] | tuple[str, ...],
    hw_config: HardwareConfig,
    alias_parent: Mapping[str, str] | None = None,
    strided_roots: set[str] | frozenset[str] | None = None,
    pad64_roots: set[str] | frozenset[str] | None = None,
    tile_blocked_roots: set[str] | frozenset[str] | None = None,
    reshaped_roots: set[str] | frozenset[str] | None = None,
    *,
    state_inout_roots: Iterable[str] = (),
    state_inout_pairs: Sequence[tuple[str, str]] = (),
    policy: ActivationPlacementPolicy | None = None,
) -> ActivationPlacementPlan:
    """Build the immutable, validated :class:`ActivationPlacementPlan` for a lowered graph."""
    pol = ActivationPlacementPolicy() if policy is None else policy
    if not isinstance(pol, ActivationPlacementPolicy):
        raise ActivationPlacementError(
            f"policy must be ActivationPlacementPolicy, got {type(pol).__name__}.",
            code="INVALID_POLICY",
        )

    layer_list = list(layers)
    alias_dict = {} if alias_parent is None else dict(alias_parent)
    s_roots = set() if strided_roots is None else set(strided_roots)
    p64_roots = set() if pad64_roots is None else set(pad64_roots)
    rsh_roots = set() if reshaped_roots is None else set(reshaped_roots)

    in_names = as_name_tuple(input_name)
    out_names = as_name_tuple(output_name)
    in_roots = {resolve_alias_root(alias_dict, n) for n in in_names}
    out_roots = {resolve_alias_root(alias_dict, n) for n in out_names}

    state_root_set: set[str] = {resolve_alias_root(alias_dict, n) for n in state_inout_roots}
    for s_in, s_out in state_inout_pairs:
        state_root_set.add(resolve_alias_root(alias_dict, s_in))
        state_root_set.add(resolve_alias_root(alias_dict, s_out))

    io_roots = in_roots | out_roots | state_root_set

    # Evaluate / validate RW-3.1 internal tile-blocked roots.
    tb_decisions = evaluate_internal_tile_blocked_roots(
        layer_list,
        tensors,
        in_names,
        out_names,
        hw_config,
        alias_dict,
        rsh_roots,
        enabled=pol.enable_tile_blocked_internal,
        state_inout_roots=state_root_set,
        require_aligned_m=pol.tile_blocked_require_aligned_m,
        require_aligned_k=pol.tile_blocked_require_aligned_k,
    )
    if tile_blocked_roots is None:
        tb_roots = {r for r, dec in tb_decisions.items() if dec.eligible}
    else:
        tb_roots = set(tile_blocked_roots)
        for rname in sorted(tb_roots):
            if rname in io_roots:
                raise ActivationPlacementError(
                    f"External graph-IO or STATE_INOUT root '{rname}' cannot be tile-blocked.",
                    code="EXTERNAL_IO_TILE_BLOCKED_FORBIDDEN",
                )
        if tb_roots and not pol.enable_tile_blocked_internal:
            raise ActivationPlacementError(
                f"Caller supplied tile_blocked_roots={sorted(tb_roots)} while "
                "policy.enable_tile_blocked_internal=False.",
                code="INTERNAL_TILE_BLOCKED_DISABLED",
            )
        for rname in sorted(tb_roots):
            dec = tb_decisions.get(rname)
            if dec is None or not dec.eligible:
                reason = "unknown_root" if dec is None else dec.reason
                raise ActivationPlacementError(
                    f"Root '{rname}' is ineligible for RW-3.1 internal tile-blocked layout ({reason}).",
                    code="INTERNAL_TILE_BLOCKED_INVALID",
                )
        # Keep decisions aligned with caller-supplied internal tile_blocked_roots subset.
        for rname, dec in list(tb_decisions.items()):
            if dec.eligible and rname not in tb_roots:
                tb_decisions[rname] = TileBlockedRootDecision(
                    root_name=rname,
                    role=dec.role,
                    eligible=False,
                    reason="disabled_by_caller_tile_blocked_set",
                    m_rows=dec.m_rows,
                    cols=dec.cols,
                    producer_layer=dec.producer_layer,
                    consumer_layers=dec.consumer_layers,
                    producer_layer_flag=0,
                    consumer_layer_flag=0,
                    descriptor_layout_kind=int(ps.LayoutKind.RAW),
                    extra_copy_descriptors=0,
                    span_bytes=0,
                )

    tm, tn, tk = int(hw_config.tile_m), int(hw_config.tile_n), int(hw_config.tile_k)
    dma_bytes = max(1, int(hw_config.dma_bus_width) // 8)
    num_layers = len(layer_list)

    root_size: dict[str, int] = {}
    birth: dict[str, int] = {}
    death: dict[str, int] = {}
    root_primary_tensor: dict[str, str] = {}
    root_consumers: dict[str, list[tuple[int, LayerIR]]] = {}
    root_producers: dict[str, list[tuple[int, LayerIR]]] = {}

    for in_n in in_names:
        in_r = resolve_alias_root(alias_dict, in_n)
        root_primary_tensor.setdefault(in_r, in_n)
        root_size[in_r] = max(
            root_size.get(in_r, 0),
            align_up(tensors[in_n].nbytes, LITENPU_ALIGN_BYTES),
        )
        birth[in_r] = 0
        death[in_r] = max(death.get(in_r, 0), 0)

    max_scratch_bytes = 0

    for idx, layer in enumerate(layer_list):
        step = idx + 1
        for inp in layer.inputs:
            r_in = resolve_alias_root(alias_dict, inp)
            root_primary_tensor.setdefault(r_in, inp)
            death[r_in] = max(death.get(r_in, step), step)
            if not _is_metadata_passthrough_op(layer.op_type):
                root_consumers.setdefault(r_in, []).append((step, layer))

        r_out = resolve_alias_root(alias_dict, layer.output)
        root_primary_tensor.setdefault(r_out, layer.output)
        if r_out not in birth:
            birth[r_out] = step
        death[r_out] = max(death.get(r_out, step), step)
        if not _is_metadata_passthrough_op(layer.op_type):
            root_producers.setdefault(r_out, []).append((step, layer))

        m_rows            = layer.out_h * layer.out_w
        in_rows           = layer.in_h * layer.in_w
        out_is_strided    = r_out in s_roots
        out_is_p64        = r_out in p64_roots
        out_is_tb         = r_out in tb_roots
        dst_stride        = tensor_root_stride(layer.out_c, tn, out_is_strided, out_is_p64)
        logical_out_bytes = int(tensors[layer.output].nbytes)

        if _is_linear_hw_op(layer.op_type):
            r_in          = resolve_alias_root(alias_dict, layer.inputs[0])
            in_is_strided = r_in in s_roots
            in_is_p64     = r_in in p64_roots
            in_is_tb      = r_in in tb_roots
            src_s         = tensor_root_stride(layer.in_c, tn, in_is_strided, in_is_p64)
            is_w4_lin     = layer.w_dtype in (DType.INT4, DType.UINT4)
            needs_pw_lin  = linear_needs_pointwise(layer)
            can_hw_lin = (
                ((not is_w4_lin) or (HWFeature.LOWBIT in hw_config.features)) and
                ((not needs_pw_lin) or (HWFeature.POINTWISE in hw_config.features))
            )
            groups    = max(1, int(layer.group)) if layer.op_type == OpType.CONV2D else 1
            c_in_g    = layer.in_c // groups
            c_out_g   = layer.out_c // groups
            n_pad_g   = align_up(c_out_g, tn)
            n_pad_tot = groups * n_pad_g

            if not can_hw_lin:
                if out_is_tb:
                    out_span = tile_blocked_alloc_bytes(m_rows, n_pad_tot, tm, tn)
                elif (out_is_strided or out_is_p64) and dst_stride > layer.out_c:
                    out_span = m_rows * dst_stride
                else:
                    out_span = span_bytes(m_rows, dst_stride, layer.out_c)
                req_out  = align_up(max(logical_out_bytes, out_span), LITENPU_ALIGN_BYTES)
                in_span  = span_bytes(in_rows, src_s, layer.in_c)
                in_req   = align_up(in_span, LITENPU_ALIGN_BYTES)
                root_size[r_in] = max(root_size.get(r_in, 0), in_req)
            else:
                use_sp_im2col = conv_can_use_spatial_im2col(layer, in_is_strided, hw_config, in_is_p64, in_is_tb)
                if use_sp_im2col:
                    k_pad = layer.kernel_shape[0] * layer.kernel_shape[1] * align_up(c_in_g, tk)
                else:
                    k_logical = (
                        layer.kernel_shape[0] * layer.kernel_shape[1] * c_in_g
                        if layer.op_type == OpType.CONV2D else layer.in_c
                    )
                    k_pad = align_up(k_logical, tk)

                if out_is_tb:
                    out_span = tile_blocked_alloc_bytes(m_rows, n_pad_tot, tm, tn)
                elif out_is_p64:
                    out_span = span_bytes(m_rows, dst_stride, n_pad_tot)
                else:
                    out_span = span_bytes(m_rows, n_pad_tot, n_pad_tot)
                req_out = align_up(max(logical_out_bytes, out_span), LITENPU_ALIGN_BYTES)

                needs_im2col = (not use_sp_im2col) and conv_or_gemm_needs_im2col(
                    layer, in_is_strided, hw_config, in_is_p64, in_is_tb
                )
                if needs_im2col:
                    m_pad = align_up(m_rows, tm)
                    group_scratch = m_pad * k_pad
                    scratch_span  = align_up(groups * group_scratch, LITENPU_ALIGN_BYTES)
                    max_scratch_bytes = max(max_scratch_bytes, scratch_span)
                    in_req            = align_up(in_rows * src_s, LITENPU_ALIGN_BYTES)
                    root_size[r_in]   = max(root_size.get(r_in, 0), in_req)
                elif use_sp_im2col:
                    in_req          = align_up(in_rows * src_s, LITENPU_ALIGN_BYTES)
                    root_size[r_in] = max(root_size.get(r_in, 0), in_req)
                elif in_is_tb:
                    in_span         = tile_blocked_alloc_bytes(in_rows, k_pad, tm, tk)
                    in_req          = align_up(in_span, LITENPU_ALIGN_BYTES)
                    root_size[r_in] = max(root_size.get(r_in, 0), in_req)
                else:
                    in_span = max(
                        m_rows * src_s,
                        span_bytes(m_rows, src_s, k_pad),
                    ) if m_rows > 0 else 0
                    in_req          = align_up(in_span, LITENPU_ALIGN_BYTES)
                    root_size[r_in] = max(root_size.get(r_in, 0), in_req)
        elif layer.op_type in (
            OpType.DEPTHWISE_CONV2D,
            OpType.MAXPOOL2D,
            OpType.AVGPOOL2D,
            OpType.GLOBAL_AVGPOOL2D,
            OpType.GLOBAL_MAXPOOL2D,
        ):
            r_in      = resolve_alias_root(alias_dict, layer.inputs[0])
            in_is_str = r_in in s_roots
            in_is_p64 = r_in in p64_roots
            if spatial_dw_or_pool_can_hw(layer, in_is_str, hw_config, in_is_p64):
                n_pad   = align_up(layer.out_c, tn)
                out_s   = dst_stride if out_is_p64 else n_pad
                hw_span = span_bytes(m_rows, out_s, n_pad)
                req_out = align_up(max(logical_out_bytes, hw_span), LITENPU_ALIGN_BYTES)
                src_s   = tensor_root_stride(layer.in_c, tn, in_is_str, in_is_p64)
                in_req  = align_up(in_rows * src_s, LITENPU_ALIGN_BYTES)
                root_size[r_in] = max(root_size.get(r_in, 0), in_req)
            else:
                out_span = span_bytes(m_rows, dst_stride, layer.out_c)
                req_out  = align_up(max(logical_out_bytes, out_span), LITENPU_ALIGN_BYTES)
                src_s    = tensor_root_stride(layer.in_c, tn, in_is_str, in_is_p64)
                in_req   = align_up(span_bytes(in_rows, src_s, layer.in_c), LITENPU_ALIGN_BYTES)
                root_size[r_in] = max(root_size.get(r_in, 0), in_req)
        elif layer.op_type == OpType.BATCHED_MATMUL:
            r_in1                                      = resolve_alias_root(alias_dict, layer.inputs[0])
            r_in2                                      = resolve_alias_root(alias_dict, layer.inputs[1])
            batch, m_per, tot_m, b_cols, _, b_tot_rows = bmm_dims(layer)
            in1_strided                                = r_in1 in s_roots
            in1_p64                                    = r_in1 in p64_roots
            in2_strided                                = (
                (r_in2 in s_roots) or
                (b_tot_rows == 1 and align_up(b_cols, tn) > b_cols and (align_up(b_cols, tn) % dma_bytes) == 0)
            )
            in2_p64 = r_in2 in p64_roots
            s1_s    = tensor_root_stride(layer.in_c, tn, in1_strided, in1_p64)
            s2_s    = tensor_root_stride(b_cols, tn, in2_strided, in2_p64)
            if bmm_can_hw(layer, in1_strided, in2_strided, hw_config, in1_p64, in2_p64):
                k_pad            = align_up(layer.in_c, tk)
                n_pad            = align_up(layer.out_c, tn)
                b_tail           = k_pad if layer.transpose_b else n_pad
                b_rows_per       = layer.out_c if layer.transpose_b else layer.in_c
                b_rows_pad       = n_pad if layer.transpose_b else k_pad
                b_hw_rows        = (
                    max(b_tot_rows, b_tot_rows - b_rows_per + b_rows_pad)
                    if b_tot_rows > 0 else 0
                )
                in1_span         = ((tot_m - 1) * s1_s + k_pad) if tot_m > 0 else 0
                in2_span         = ((b_hw_rows - 1) * s2_s + b_tail) if b_hw_rows > 0 else 0
                if out_is_p64:
                    out_span = span_bytes(tot_m, dst_stride, n_pad)
                else:
                    out_span = span_bytes(tot_m, n_pad, n_pad)
                in1_req          = align_up(in1_span, LITENPU_ALIGN_BYTES)
                in2_req          = align_up(in2_span, LITENPU_ALIGN_BYTES)
                req_out          = align_up(max(logical_out_bytes, out_span), LITENPU_ALIGN_BYTES)
                root_size[r_in1] = max(root_size.get(r_in1, 0), in1_req)
                root_size[r_in2] = max(root_size.get(r_in2, 0), in2_req)
            else:
                in1_span         = span_bytes(tot_m, s1_s, layer.in_c)
                in2_span         = span_bytes(b_tot_rows, s2_s, b_cols)
                root_size[r_in1] = max(root_size.get(r_in1, 0), align_up(in1_span, LITENPU_ALIGN_BYTES))
                root_size[r_in2] = max(root_size.get(r_in2, 0), align_up(in2_span, LITENPU_ALIGN_BYTES))
                if (out_is_strided or out_is_p64) and dst_stride > layer.out_c:
                    out_span = tot_m * dst_stride
                else:
                    out_span = span_bytes(tot_m, dst_stride, layer.out_c)
                req_out          = align_up(max(logical_out_bytes, out_span), LITENPU_ALIGN_BYTES)
        elif layer.op_type == OpType.TRANSPOSE_2D:
            r_in1       = resolve_alias_root(alias_dict, layer.inputs[0])
            in1_strided = r_in1 in s_roots
            in1_p64     = r_in1 in p64_roots
            s1_s        = tensor_root_stride(layer.in_c, tn, in1_strided, in1_p64)
            batch       = max(1, int(layer.batch_count))
            if transpose_can_hw(layer, in1_strided, out_is_strided, hw_config, in1_p64, out_is_p64):
                if layer.transpose_subop == TRANSPOSE_SUBOP_MAT2D:
                    m_r, n_c  = layer.out_c, layer.in_c
                    out_any_s = out_is_strided or out_is_p64
                    hw_out_s  = (
                        dst_stride
                        if (out_any_s and dst_stride >= align_up(m_r, tm) and (dst_stride % dma_bytes) == 0)
                        else align_up(m_r, tm)
                    )
                    tot_out_rows     = batch * n_c
                    out_span         = span_bytes(tot_out_rows, hw_out_s, align_up(m_r, tm))
                    in_tot_rows      = batch * m_r
                    in1_span         = ((in_tot_rows - 1) * s1_s + align_up(n_c, tn)) if in_tot_rows > 0 else 0
                    req_out          = align_up(max(logical_out_bytes, out_span), LITENPU_ALIGN_BYTES)
                    root_size[r_in1] = max(root_size.get(r_in1, 0), align_up(in1_span, LITENPU_ALIGN_BYTES))
                else:
                    d1, d2           = layer.out_w, layer.in_w
                    row_b            = align_up(layer.in_c, dma_bytes)
                    tot_in_rows      = batch * d1 * d2
                    tot_out_rows     = batch * d2 * d1
                    in1_span         = span_bytes(tot_in_rows, s1_s, row_b)
                    out_span         = span_bytes(tot_out_rows, dst_stride, row_b)
                    req_out          = align_up(max(logical_out_bytes, out_span), LITENPU_ALIGN_BYTES)
                    root_size[r_in1] = max(root_size.get(r_in1, 0), align_up(in1_span, LITENPU_ALIGN_BYTES))
            else:
                if layer.transpose_subop == TRANSPOSE_SUBOP_MAT2D:
                    m_r, n_c     = layer.out_c, layer.in_c
                    tot_out_rows = batch * n_c
                    in_tot_rows  = batch * m_r
                    in1_span     = span_bytes(in_tot_rows, s1_s, n_c)
                    root_size[r_in1] = max(root_size.get(r_in1, 0), align_up(in1_span, LITENPU_ALIGN_BYTES))
                    if (out_is_strided or out_is_p64) and dst_stride > m_r:
                        out_span = tot_out_rows * dst_stride
                    else:
                        out_span = span_bytes(tot_out_rows, dst_stride, m_r)
                else:
                    ch       = layer.in_c
                    d1, d2   = layer.out_w, layer.in_w
                    tot_rows = batch * d1 * d2
                    in1_span = span_bytes(tot_rows, s1_s, ch)
                    root_size[r_in1] = max(root_size.get(r_in1, 0), align_up(in1_span, LITENPU_ALIGN_BYTES))
                    if (out_is_strided or out_is_p64) and dst_stride > ch:
                        out_span = tot_rows * dst_stride
                    else:
                        out_span = span_bytes(tot_rows, dst_stride, ch)
                req_out = align_up(max(logical_out_bytes, out_span), LITENPU_ALIGN_BYTES)
        elif layer.op_type in (OpType.LAYERNORM, OpType.RMSNORM, OpType.SOFTMAX):
            r_in1       = resolve_alias_root(alias_dict, layer.inputs[0])
            in1_strided = r_in1 in s_roots
            in1_p64     = r_in1 in p64_roots
            s1_s        = tensor_root_stride(layer.in_c, tn, in1_strided, in1_p64)
            row_b_in    = align_up(layer.in_c, dma_bytes)
            if norm_or_softmax_can_hw(layer, in1_strided, out_is_strided, hw_config, in1_p64, out_is_p64):
                hw_out_s = (
                    dst_stride
                    if (out_is_strided or out_is_p64)
                    else (align_up(layer.out_c, max(tn, dma_bytes)) if m_rows > 1 else row_b_in)
                )
                hw_span = span_bytes(m_rows, hw_out_s, row_b_in)
                if (out_is_strided or out_is_p64) and dst_stride > layer.out_c:
                    emu_span = m_rows * dst_stride
                else:
                    emu_span = span_bytes(m_rows, dst_stride, layer.out_c)
                in1_span         = span_bytes(m_rows, s1_s, row_b_in)
                req_out          = align_up(max(logical_out_bytes, hw_span, emu_span), LITENPU_ALIGN_BYTES)
                root_size[r_in1] = max(root_size.get(r_in1, 0), align_up(in1_span, LITENPU_ALIGN_BYTES))
            else:
                if (out_is_strided or out_is_p64) and dst_stride > layer.out_c:
                    out_span = m_rows * dst_stride
                else:
                    out_span = span_bytes(m_rows, dst_stride, layer.out_c)
                in1_span         = span_bytes(m_rows, s1_s, layer.in_c)
                req_out          = align_up(max(logical_out_bytes, out_span), LITENPU_ALIGN_BYTES)
                root_size[r_in1] = max(root_size.get(r_in1, 0), align_up(in1_span, LITENPU_ALIGN_BYTES))
        elif layer.op_type == OpType.GATHER:
            r_in1       = resolve_alias_root(alias_dict, layer.inputs[0])
            in1_strided = r_in1 in s_roots
            in1_p64     = r_in1 in p64_roots
            can_hw_g    = gather_can_hw(layer, in1_strided, out_is_strided, hw_config, in1_p64, out_is_p64)
            row_b       = align_up(layer.out_c, dma_bytes)
            idx_req     = align_up(align_up(m_rows * 4, dma_bytes) if can_hw_g else (m_rows * 4), LITENPU_ALIGN_BYTES)
            if layer.weights_nhwc_i8 is not None:
                root_size[r_in1] = max(root_size.get(r_in1, 0), idx_req)
            else:
                s1_s     = tensor_root_stride(layer.in_c, tn, in1_strided, in1_p64)
                v_rows   = max(1, layer.vocab_rows if layer.vocab_rows > 0 else (layer.in_h * layer.in_w))
                src_tail = row_b if can_hw_g else layer.out_c
                tbl_span = max(
                    (v_rows - 1) * s1_s + src_tail if v_rows > 0 else 0,
                    span_bytes(v_rows, s1_s, layer.out_c),
                )
                tbl_req = align_up(tbl_span, LITENPU_ALIGN_BYTES)
                root_size[r_in1] = max(root_size.get(r_in1, 0), tbl_req)
                if len(layer.inputs) > 1:
                    r_in2            = resolve_alias_root(alias_dict, layer.inputs[1])
                    root_size[r_in2] = max(root_size.get(r_in2, 0), idx_req)
            if can_hw_g:
                hw_out_s = (
                    dst_stride
                    if (out_is_strided or out_is_p64)
                    else (align_up(layer.out_c, max(tn, dma_bytes)) if m_rows > 1 else row_b)
                )
                hw_span = span_bytes(m_rows, hw_out_s, row_b)
                if (out_is_strided or out_is_p64) and dst_stride > layer.out_c:
                    emu_span = m_rows * dst_stride
                else:
                    emu_span = span_bytes(m_rows, dst_stride, layer.out_c)
                req_out = align_up(max(logical_out_bytes, hw_span, emu_span), LITENPU_ALIGN_BYTES)
            else:
                if (out_is_strided or out_is_p64) and dst_stride > layer.out_c:
                    out_span = m_rows * dst_stride
                else:
                    out_span = span_bytes(m_rows, dst_stride, layer.out_c)
                req_out = align_up(max(logical_out_bytes, out_span), LITENPU_ALIGN_BYTES)
        elif layer.op_type in (OpType.ELEMWISE_ADD, OpType.ELEMWISE_MUL, OpType.LUT_ACT):
            r_in1 = resolve_alias_root(alias_dict, layer.inputs[0])
            in1_tb_l = r_in1 in tb_roots
            if out_is_tb:
                out_span = tile_blocked_alloc_bytes(m_rows, align_up(layer.out_c, tn), tm, tn)
            elif (out_is_strided or out_is_p64) and dst_stride > layer.out_c:
                out_span = m_rows * dst_stride
            else:
                out_span = span_bytes(m_rows, dst_stride, layer.out_c)
            req_out = align_up(max(logical_out_bytes, out_span), LITENPU_ALIGN_BYTES)
            if in1_tb_l:
                in1_span = tile_blocked_alloc_bytes(in_rows, align_up(layer.in_c, tk), tm, tk)
                root_size[r_in1] = max(root_size.get(r_in1, 0), align_up(in1_span, LITENPU_ALIGN_BYTES))
            if layer.op_type in (OpType.ELEMWISE_ADD, OpType.ELEMWISE_MUL) and len(layer.inputs) >= 2:
                r_in2 = resolve_alias_root(alias_dict, layer.inputs[1])
                if r_in2 in tb_roots:
                    in2_span = tile_blocked_alloc_bytes(in_rows, align_up(layer.in_c, tk), tm, tk)
                    root_size[r_in2] = max(root_size.get(r_in2, 0), align_up(in2_span, LITENPU_ALIGN_BYTES))
        else:
            if (out_is_strided or out_is_p64) and dst_stride > layer.out_c:
                out_span = m_rows * dst_stride
            else:
                out_span = span_bytes(m_rows, dst_stride, layer.out_c)
            req_out = align_up(max(logical_out_bytes, out_span), LITENPU_ALIGN_BYTES)

        root_size[r_out] = max(root_size.get(r_out, 0), req_out)

    for out_n in out_names:
        out_r = resolve_alias_root(alias_dict, out_n)
        root_primary_tensor.setdefault(out_r, out_n)
        if out_r not in birth:
            birth[out_r] = 0
        if out_r not in root_size:
            root_size[out_r] = align_up(tensors[out_n].nbytes, LITENPU_ALIGN_BYTES)
        death[out_r] = num_layers + 1

    # Classify per-layer pure-HW IO eligibility, accurate off-chip byte savings, and safe in-place reuse.
    root_pure_hw: dict[str, bool] = {r: (r not in io_roots) for r in birth}
    root_all_consumers_pure_hw: dict[str, bool] = {r: True for r in birth}
    root_all_producers_pure_hw: dict[str, bool] = {r: True for r in birth}
    root_saved_bytes: dict[str, float] = {r: 0.0 for r in birth}
    inplace_cand: dict[str, str] = {}
    prod_count: dict[str, int] = {}

    for ly in layer_list:
        if ly.op_type == OpType.FLATTEN_RESHAPE:
            continue
        r_o = resolve_alias_root(alias_dict, ly.output)
        prod_count[r_o] = prod_count.get(r_o, 0) + 1

    for idx, ly in enumerate(layer_list):
        step = idx + 1
        in_ok, out_ok, _weight = classify_layer_hw_io(
            ly, alias_dict, s_roots, p64_roots, tb_roots, hw_config
        )
        r_o = resolve_alias_root(alias_dict, ly.output)
        if not out_ok:
            root_pure_hw[r_o] = False
            root_all_producers_pure_hw[r_o] = False

        prod_write_b, cons_read_entries = _estimate_layer_offchip_io_bytes(
            ly, alias_dict, tensors, tb_roots, hw_config, out_ok=out_ok
        )
        root_saved_bytes[r_o] = root_saved_bytes.get(r_o, 0.0) + float(prod_write_b)

        for inp in ly.inputs:
            r_i = resolve_alias_root(alias_dict, inp)
            if not in_ok:
                root_pure_hw[r_i] = False
                root_all_consumers_pure_hw[r_i] = False
        for r_i, read_b in cons_read_entries:
            root_saved_bytes[r_i] = root_saved_bytes.get(r_i, 0.0) + float(read_b)

        if (
            ly.op_type == OpType.ELEMWISE_ADD and
            not ly.broadcast_in2 and
            in_ok and out_ok and
            prod_count.get(r_o, 0) == 1
        ):
            r_in1 = resolve_alias_root(alias_dict, ly.inputs[0])
            r_in2 = resolve_alias_root(alias_dict, ly.inputs[1])
            s1_st = tensor_root_stride(ly.in_c, tn, r_in1 in s_roots, r_in1 in p64_roots)
            ds_st = tensor_root_stride(ly.out_c, tn, r_o in s_roots, r_o in p64_roots)
            if (
                r_in1 not in io_roots and
                r_in1 not in (r_in2, r_o) and
                r_o not in io_roots and
                r_in1 not in rsh_roots and r_o not in rsh_roots and
                r_in1 not in tb_roots and r_o not in tb_roots and
                birth.get(r_o) == step and
                death.get(r_in1) == step and
                s1_st == ds_st and
                root_size.get(r_in1) == root_size.get(r_o)
            ):
                inplace_cand[r_o] = r_in1

    io_names = set(in_names) | set(out_names)
    arena_slot4_roots: set[str] = set()
    for ly in layer_list:
        for nm in (*ly.inputs, ly.output):
            if nm in io_names:
                continue
            arena_slot4_roots.add(resolve_alias_root(alias_dict, nm))

    # Evaluate RW-4.1 graph-IO ONCHIP staging eligibility under TensorDMA `rd_target_match`.
    onchip_budget = effective_onchip_budget(hw_config, pol)
    rd_switch_costs: dict[str, RdTargetSwitchCost] = {}
    staging_candidates: dict[str, dict[str, Any]] = {}
    used_shadow_names: set[str] = set(tensors) | set(birth)

    def _eval_io_staging_candidate(rname: str, direction: StagingDirection) -> None:
        t_name = root_primary_tensor.get(rname, rname)
        t_ir = tensors.get(t_name)
        if t_ir is None:
            return
        h, w, c = t_ir.shape_nhwc
        tensor_m_rows = int(h) * int(w)
        k_cols = int(c)
        dtype_ok = t_ir.dtype in (DType.INT8, DType.UINT8)
        eb = max(1, int(dtype_element_bytes(int(t_ir.dtype)))) if dtype_ok else 1
        row_stride_elems = tensor_root_stride(k_cols, tn, rname in s_roots, rname in p64_roots)
        row_stride_b = int(row_stride_elems) * eb

        cons_entries = root_consumers.get(rname, [])
        prod_entries = root_producers.get(rname, [])
        cons_layers = [ly for _, ly in cons_entries]

        effective_m = tensor_m_rows
        if rname in rsh_roots:
            lin_ms = [int(ly.in_h) * int(ly.in_w) for ly in cons_layers if _is_linear_hw_op(ly.op_type)]
            if lin_ms:
                effective_m = min(effective_m, min(lin_ms))

        is_passthrough = (rname in in_roots) and (rname in out_roots)
        is_state = rname in state_root_set
        all_cons_hw = root_all_consumers_pure_hw.get(rname, True)
        prod_hw = (
            len(prod_entries) == 1
            and root_all_producers_pure_hw.get(rname, False)
        )

        cost = evaluate_rd_target_switch_cost(
            root_name=rname,
            direction=direction,
            m_rows=effective_m,
            k_cols=k_cols,
            elem_bytes=eb,
            row_stride_bytes=row_stride_b,
            consumer_layers=cons_layers,
            hw_config=hw_config,
            policy=pol,
            all_consumers_pure_hw=all_cons_hw,
            producer_pure_hw=prod_hw,
            is_state_inout=is_state,
            is_passthrough_io=is_passthrough,
            dtype_supported=dtype_ok,
        )
        rd_switch_costs[rname] = cost
        if not cost.eligible:
            return

        prefix = _STAGING_SHADOW_IN_PREFIX if direction == StagingDirection.COPY_IN else _STAGING_SHADOW_OUT_PREFIX
        shadow_name = _unique_shadow_name(prefix, rname, used_shadow_names)
        if direction == StagingDirection.COPY_IN:
            first_step = min(step for step, _ in cons_entries)
            last_step = max(step for step, _ in cons_entries)
            prod_name = None
        else:
            prod_step, prod_ly = prod_entries[0]
            first_step = prod_step
            last_step = max(prod_step, max((step for step, _ in cons_entries), default=prod_step))
            prod_name = prod_ly.name

        staging_candidates[shadow_name] = {
            "root_name": rname,
            "shadow_name": shadow_name,
            "direction": direction,
            "num_rows": tensor_m_rows,
            "row_bytes": row_stride_b,
            "total_bytes": tensor_m_rows * row_stride_b,
            "aligned_bytes": cost.aligned_bytes,
            "first_step": first_step,
            "last_step": last_step,
            "producer_layer_name": prod_name,
            "consumer_layer_names": tuple(ly.name for _, ly in cons_entries),
            "saved_offchip_bytes": float(
                max(0, int(cost.estimated_ddr_reads_saved_bytes) - int(cost.estimated_copy_ddr_bytes))
            ),
        }

    for rname in sorted(in_roots):
        _eval_io_staging_candidate(rname, StagingDirection.COPY_IN)
    for rname in sorted(out_roots - in_roots):
        _eval_io_staging_candidate(rname, StagingDirection.COPY_OUT)

    # Pack internal ONCHIP roots + eligible staged graph-IO shadows into bounded ONCHIP slot 4.
    onchip_internal_allocs: dict[str, ArenaAllocation] = {}
    staged_shadow_allocs: dict[str, ArenaAllocation] = {}
    onchip_bytes_used = 0
    slot6_fallback_applied = False

    if onchip_budget > 0:
        pool_birth = dict(birth)
        pool_death = dict(death)
        pool_size = dict(root_size)
        pool_saved_bytes = dict(root_saved_bytes)

        internal_eligible = [
            r for r in birth
            if pol.enable_internal_onchip and root_pure_hw.get(r, False) and root_size[r] <= onchip_budget
        ]
        onchip_inplace = {
            ch: par for ch, par in inplace_cand.items()
            if ch in internal_eligible and par in internal_eligible
        }

        staged_keys: list[str] = []
        for sname, meta in sorted(staging_candidates.items()):
            pool_birth[sname] = int(meta["first_step"])
            pool_death[sname] = int(meta["last_step"])
            pool_size[sname] = int(meta["aligned_bytes"])
            pool_saved_bytes[sname] = float(meta["saved_offchip_bytes"])
            staged_keys.append(sname)

        combined_eligible = list(internal_eligible) + staged_keys
        eligible_sorted = sorted(
            combined_eligible,
            key=lambda r: (
                -pool_saved_bytes.get(r, 0.0) / float(max(64, pool_size[r])),
                -pool_saved_bytes.get(r, 0.0),
                pool_birth[r],
                r,
            ),
        )
        candidate_onchip_allocs, _raw_onchip_end = pack_liveness_pool(
            eligible_sorted,
            birth          = pool_birth,
            death          = pool_death,
            root_size      = pool_size,
            inplace_parent = onchip_inplace,
            onchip         = True,
            capacity_limit = onchip_budget,
        )
        onchip_internal_allocs = {
            r: alloc for r, alloc in candidate_onchip_allocs.items()
            if r in arena_slot4_roots
        }
        staged_shadow_allocs = {
            sname: alloc for sname, alloc in candidate_onchip_allocs.items()
            if sname in staging_candidates
        }

        # Check single-space slot 4 / optional slot 6 constraint before committing ONCHIP.
        has_any_onchip = bool(onchip_internal_allocs or staged_shadow_allocs)
        internal_ddr_roots = [r for r in arena_slot4_roots if r not in onchip_internal_allocs]
        needs_slot6 = bool(has_any_onchip and (bool(internal_ddr_roots) or max_scratch_bytes > 0))
        if needs_slot6 and not pol.allow_slot6_ddr_sibling:
            onchip_internal_allocs = {}
            staged_shadow_allocs = {}
            slot6_fallback_applied = True

        if onchip_internal_allocs or staged_shadow_allocs:
            onchip_end = max(
                (
                    int(a.offset) + int(a.size_bytes)
                    for a in (*onchip_internal_allocs.values(), *staged_shadow_allocs.values())
                ),
                default=0,
            )
            onchip_bytes_used = align_up(onchip_end, LITENPU_ALIGN_BYTES)

    # Pack remaining DDR roots (all graph-IO external roots + non-ONCHIP internal roots).
    ddr_roots = [r for r in birth if r not in onchip_internal_allocs]
    ddr_inplace = {
        ch: par for ch, par in inplace_cand.items()
        if ch in ddr_roots and par in ddr_roots
    }
    ddr_allocs, arena_top = pack_liveness_pool(
        ddr_roots,
        birth          = birth,
        death          = death,
        root_size      = root_size,
        inplace_parent = ddr_inplace,
        onchip         = False,
        capacity_limit = None,
    )

    scratch_offset = arena_top if max_scratch_bytes > 0 else 0
    total_arena_bytes = align_up(max(LITENPU_ALIGN_BYTES, arena_top + max_scratch_bytes), LITENPU_ALIGN_BYTES)

    uses_onchip_slot4 = onchip_bytes_used > 0
    internal_ddr_slot_roots = sorted(r for r in arena_slot4_roots if r not in onchip_internal_allocs)
    uses_slot6_ddr_sibling = bool(
        uses_onchip_slot4 and (bool(internal_ddr_slot_roots) or max_scratch_bytes > 0)
    )
    slot_count = 7 if uses_slot6_ddr_sibling else 6
    ddr_internal_slot = (
        int(PlacementBufferSlot.ARENA_DDR)
        if uses_slot6_ddr_sibling
        else int(PlacementBufferSlot.ARENA)
    )

    # Build validated StagingCopySpec records for placed staged graph-IO shadows.
    step_op_type = pol.staging_copy_op.to_op_type()
    liveness_fam = str(operators.liveness_family_for_op(step_op_type.name) or "DATA_MOVE")
    staging_copy_by_root: dict[str, StagingCopySpec] = {}
    staging_copies_list: list[StagingCopySpec] = []

    for sname, s_alloc in sorted(staged_shadow_allocs.items()):
        meta = staging_candidates[sname]
        rname = str(meta["root_name"])
        direction: StagingDirection = meta["direction"]
        ext_off = int(ddr_allocs[rname].offset) if rname in ddr_allocs else 0
        if direction == StagingDirection.COPY_IN:
            spec = StagingCopySpec(
                root_name=rname,
                staged_tensor_name=sname,
                direction=StagingDirection.COPY_IN,
                step_op_type=step_op_type,
                liveness_family=liveness_fam,
                src_slot=int(PlacementBufferSlot.INPUT),
                dst_slot=int(PlacementBufferSlot.ARENA),
                src_space_id=int(AddrSpaceID.INPUT),
                dst_space_id=int(AddrSpaceID.ONCHIP),
                src_layout_kind=int(ps.LayoutKind.RAW),
                dst_layout_kind=int(ps.LayoutKind.ONCHIP),
                src_offset_bytes=ext_off,
                dst_offset_bytes=int(s_alloc.offset),
                num_rows=int(meta["num_rows"]),
                row_bytes=int(meta["row_bytes"]),
                src_row_stride_bytes=int(meta["row_bytes"]),
                dst_row_stride_bytes=int(meta["row_bytes"]),
                total_bytes=int(meta["total_bytes"]),
                aligned_bytes=int(meta["aligned_bytes"]),
                copy_descriptors=1,
                contiguous_row_major=True,
                uses_op_set_base=False,
                requires_host_copy=False,
                requires_host_pointer=False,
                producer_layer_name=None,
                consumer_layer_names=tuple(meta["consumer_layer_names"]),
                first_step=int(meta["first_step"]),
                last_step=int(meta["last_step"]),
            )
        else:
            spec = StagingCopySpec(
                root_name=rname,
                staged_tensor_name=sname,
                direction=StagingDirection.COPY_OUT,
                step_op_type=step_op_type,
                liveness_family=liveness_fam,
                src_slot=int(PlacementBufferSlot.ARENA),
                dst_slot=int(PlacementBufferSlot.OUTPUT),
                src_space_id=int(AddrSpaceID.ONCHIP),
                dst_space_id=int(AddrSpaceID.OUTPUT),
                src_layout_kind=int(ps.LayoutKind.ONCHIP),
                dst_layout_kind=int(ps.LayoutKind.RAW),
                src_offset_bytes=int(s_alloc.offset),
                dst_offset_bytes=ext_off,
                num_rows=int(meta["num_rows"]),
                row_bytes=int(meta["row_bytes"]),
                src_row_stride_bytes=int(meta["row_bytes"]),
                dst_row_stride_bytes=int(meta["row_bytes"]),
                total_bytes=int(meta["total_bytes"]),
                aligned_bytes=int(meta["aligned_bytes"]),
                copy_descriptors=1,
                contiguous_row_major=True,
                uses_op_set_base=False,
                requires_host_copy=False,
                requires_host_pointer=False,
                producer_layer_name=meta["producer_layer_name"],
                consumer_layer_names=tuple(meta["consumer_layer_names"]),
                first_step=int(meta["first_step"]),
                last_step=int(meta["last_step"]),
            )
        validate_staging_copy_spec(spec, dma_bytes=dma_bytes)
        staging_copy_by_root[rname] = spec
        staging_copies_list.append(spec)

    staging_copies_list.sort(
        key=lambda c: (0 if c.direction == StagingDirection.COPY_IN else 1, c.first_step, c.root_name)
    )

    # Synchronize TileBlockedRootDecision descriptor_layout_kind with actual ONCHIP vs RAW tier
    # (never emitting LayoutKind.TILED_BLOCKED = 2).
    final_tb_decisions: dict[str, TileBlockedRootDecision] = {}
    for rname, tb_dec in sorted(tb_decisions.items()):
        if tb_dec.eligible:
            desc_lk = (
                int(ps.LayoutKind.ONCHIP)
                if rname in onchip_internal_allocs
                else int(ps.LayoutKind.RAW)
            )
            final_tb_decisions[rname] = TileBlockedRootDecision(
                root_name=tb_dec.root_name,
                role=tb_dec.role,
                eligible=True,
                reason=tb_dec.reason,
                m_rows=tb_dec.m_rows,
                cols=tb_dec.cols,
                producer_layer=tb_dec.producer_layer,
                consumer_layers=tb_dec.consumer_layers,
                producer_layer_flag=tb_dec.producer_layer_flag,
                consumer_layer_flag=tb_dec.consumer_layer_flag,
                descriptor_layout_kind=desc_lk,
                extra_copy_descriptors=0,
                span_bytes=tb_dec.span_bytes,
                tile_m=tb_dec.tile_m,
                tile_n=tb_dec.tile_n,
                tile_k=tb_dec.tile_k,
                row_bytes=tb_dec.row_bytes,
                row_stride_bytes=tb_dec.row_stride_bytes,
            )
        else:
            final_tb_decisions[rname] = tb_dec

    # Build canonical per-root decisions and backward-compatible per-tensor allocations.
    root_allocs = {**ddr_allocs, **onchip_internal_allocs}
    root_decisions: dict[str, RootPlacementDecision] = {}
    for rname in sorted(root_allocs):
        ra = root_allocs[rname]
        tb_dec = final_tb_decisions.get(rname)
        cost = rd_switch_costs.get(rname)
        staged = staging_copy_by_root.get(rname)

        if rname in state_root_set:
            role = ActivationRole.STATE_INOUT
            slot = int(PlacementBufferSlot.INPUT if rname in in_roots else PlacementBufferSlot.OUTPUT)
            space_id = int(AddrSpaceID.INPUT if rname in in_roots else AddrSpaceID.OUTPUT)
            root_decisions[rname] = RootPlacementDecision(
                root_name=rname,
                role=role,
                placement_tier=PlacementTier.HOST_VISIBLE_DDR,
                buffer_slot=slot,
                space_id=space_id,
                layout_kind=int(ps.LayoutKind.RAW),
                offset_bytes=int(ra.offset),
                size_bytes=int(ra.size_bytes),
                first_step=int(ra.first_step),
                last_step=int(ra.last_step),
                host_visible=True,
                pure_hw=False,
                uses_op_set_base=False,
                reason="state_inout_host_visible_only",
                staging_copy=None,
                rd_switch_cost=cost,
                tile_blocked=tb_dec,
                inplace_parent=None,
            )
        elif rname in in_roots:
            if staged is not None:
                reason = "staged_copy_in_to_onchip_slot4"
            elif slot6_fallback_applied and cost is not None and cost.eligible:
                reason = "slot6_disabled_mixed_fallback_to_ddr"
            elif cost is not None and cost.eligible:
                reason = "onchip_pool_capacity_exhausted"
            elif cost is not None:
                reason = cost.reason
            else:
                reason = "external_graph_input_ddr"
            root_decisions[rname] = RootPlacementDecision(
                root_name=rname,
                role=ActivationRole.GRAPH_INPUT,
                placement_tier=PlacementTier.HOST_VISIBLE_DDR,
                buffer_slot=int(PlacementBufferSlot.INPUT),
                space_id=int(AddrSpaceID.INPUT),
                layout_kind=int(ps.LayoutKind.RAW),
                offset_bytes=int(ra.offset),
                size_bytes=int(ra.size_bytes),
                first_step=int(ra.first_step),
                last_step=int(ra.last_step),
                host_visible=True,
                pure_hw=bool(root_all_consumers_pure_hw.get(rname, False)),
                uses_op_set_base=False,
                reason=reason,
                staging_copy=staged,
                rd_switch_cost=cost,
                tile_blocked=tb_dec,
                inplace_parent=None,
            )
        elif rname in out_roots:
            if staged is not None:
                reason = "staged_copy_out_from_onchip_slot4"
            elif slot6_fallback_applied and cost is not None and cost.eligible:
                reason = "slot6_disabled_mixed_fallback_to_ddr"
            elif cost is not None and cost.eligible:
                reason = "onchip_pool_capacity_exhausted"
            elif cost is not None:
                reason = cost.reason
            else:
                reason = "external_graph_output_ddr"
            root_decisions[rname] = RootPlacementDecision(
                root_name=rname,
                role=ActivationRole.GRAPH_OUTPUT,
                placement_tier=PlacementTier.HOST_VISIBLE_DDR,
                buffer_slot=int(PlacementBufferSlot.OUTPUT),
                space_id=int(AddrSpaceID.OUTPUT),
                layout_kind=int(ps.LayoutKind.RAW),
                offset_bytes=int(ra.offset),
                size_bytes=int(ra.size_bytes),
                first_step=int(ra.first_step),
                last_step=int(ra.last_step),
                host_visible=True,
                pure_hw=bool(root_all_producers_pure_hw.get(rname, False)),
                uses_op_set_base=False,
                reason=reason,
                staging_copy=staged,
                rd_switch_cost=cost,
                tile_blocked=tb_dec,
                inplace_parent=None,
            )
        else:
            is_oc = rname in onchip_internal_allocs
            if is_oc:
                tier = PlacementTier.ONCHIP_SCRATCHPAD
                slot = int(PlacementBufferSlot.ARENA)
                space_id = int(AddrSpaceID.ONCHIP)
                lk = int(ps.LayoutKind.ONCHIP)
                reason = "internal_pure_hw_onchip"
            else:
                tier = PlacementTier.DDR_ARENA
                slot = ddr_internal_slot
                space_id = int(AddrSpaceID.ARENA)
                if rname in tb_roots:
                    lk = int(ps.LayoutKind.RAW)
                elif (rname in s_roots) or (rname in p64_roots):
                    lk = int(ps.LayoutKind.PADDED_ROW)
                else:
                    lk = int(ps.LayoutKind.RAW)
                if slot6_fallback_applied:
                    reason = "slot6_disabled_mixed_fallback_to_ddr"
                elif onchip_budget <= 0 or not pol.enable_internal_onchip:
                    reason = "onchip_disabled"
                elif not root_pure_hw.get(rname, False):
                    reason = "non_pure_hw_internal_ddr"
                elif root_size.get(rname, 0) > onchip_budget:
                    reason = "exceeds_onchip_budget"
                else:
                    reason = "onchip_pool_capacity_exhausted"
            root_decisions[rname] = RootPlacementDecision(
                root_name=rname,
                role=ActivationRole.INTERNAL,
                placement_tier=tier,
                buffer_slot=slot,
                space_id=space_id,
                layout_kind=lk,
                offset_bytes=int(ra.offset),
                size_bytes=int(ra.size_bytes),
                first_step=int(ra.first_step),
                last_step=int(ra.last_step),
                host_visible=False,
                pure_hw=bool(root_pure_hw.get(rname, False)),
                uses_op_set_base=False,
                reason=reason,
                staging_copy=None,
                rd_switch_cost=None,
                tile_blocked=tb_dec,
                inplace_parent=inplace_cand.get(rname),
            )

    all_allocs: dict[str, ArenaAllocation] = {}
    for tname in tensors:
        r = resolve_alias_root(alias_dict, tname)
        if r in root_allocs:
            ra = root_allocs[r]
            all_allocs[tname] = ArenaAllocation(
                name       = tname,
                offset     = ra.offset,
                size_bytes = ra.size_bytes,
                first_step = ra.first_step,
                last_step  = ra.last_step,
                onchip     = ra.onchip,
                space_id   = ra.space_id,
            )

    slot_summaries: dict[int, BufferSlotSummary] = {}
    if uses_onchip_slot4:
        slot_summaries[int(PlacementBufferSlot.ARENA)] = BufferSlotSummary(
            slot=int(PlacementBufferSlot.ARENA),
            role="arena",
            space_id=int(AddrSpaceID.ONCHIP),
            onchip=True,
            size_bytes=int(onchip_bytes_used),
            root_names=tuple(sorted(onchip_internal_allocs)),
            staged_shadow_names=tuple(sorted(staged_shadow_allocs)),
        )
        if uses_slot6_ddr_sibling:
            slot_summaries[int(PlacementBufferSlot.ARENA_DDR)] = BufferSlotSummary(
                slot=int(PlacementBufferSlot.ARENA_DDR),
                role="arena_ddr",
                space_id=int(AddrSpaceID.ARENA),
                onchip=False,
                size_bytes=int(total_arena_bytes),
                root_names=tuple(internal_ddr_slot_roots),
                staged_shadow_names=(),
            )
    else:
        slot_summaries[int(PlacementBufferSlot.ARENA)] = BufferSlotSummary(
            slot=int(PlacementBufferSlot.ARENA),
            role="arena",
            space_id=int(AddrSpaceID.ARENA),
            onchip=False,
            size_bytes=int(total_arena_bytes),
            root_names=tuple(internal_ddr_slot_roots),
            staged_shadow_names=(),
        )

    notes = (
        f"onchip_budget_bytes={onchip_budget}",
        f"total_onchip_bytes={onchip_bytes_used}",
        f"total_arena_ddr_bytes={total_arena_bytes}",
        f"slot_count={slot_count}",
        f"staging_copies={len(staging_copies_list)}",
        f"tile_blocked_roots={len(tb_roots)}",
        f"state_inout_roots={len(state_root_set)}",
    )

    return ActivationPlacementPlan(
        policy=pol,
        onchip_budget_bytes=int(onchip_budget),
        total_onchip_bytes=int(onchip_bytes_used),
        total_arena_ddr_bytes=int(total_arena_bytes),
        scratch_offset_bytes=int(scratch_offset),
        scratch_bytes=int(max_scratch_bytes),
        uses_onchip_slot4=bool(uses_onchip_slot4),
        uses_slot6_ddr_sibling=bool(uses_slot6_ddr_sibling),
        slot_count=int(slot_count),
        roots=freeze_mapping(root_decisions),
        tensor_allocations=freeze_mapping(all_allocs),
        staging_copies=tuple(staging_copies_list),
        staged_allocations=freeze_mapping(staged_shadow_allocs),
        tile_blocked_roots=frozenset(tb_roots),
        tile_blocked_decisions=freeze_mapping(final_tb_decisions),
        rd_switch_costs=freeze_mapping(rd_switch_costs),
        slot_summaries=freeze_mapping(slot_summaries),
        state_inout_roots=frozenset(state_root_set),
        diagnostics_notes=notes,
    )


__all__ = [
    "ActivationPlacementError",
    "ActivationPlacementPlan",
    "ActivationPlacementPolicy",
    "ActivationRole",
    "BufferSlotSummary",
    "PlacementBufferSlot",
    "PlacementTier",
    "RdTargetSwitchCost",
    "RootPlacementDecision",
    "StagingCopySpec",
    "StagingDirection",
    "StagingStepOpChoice",
    "TileBlockedRootDecision",
    "classify_layer_hw_io",
    "effective_onchip_budget",
    "evaluate_internal_tile_blocked_roots",
    "evaluate_rd_target_switch_cost",
    "pack_liveness_pool",
    "plan_activation_placement",
    "reject_scatter_copy2d_request",
    "select_internal_tile_blocked_roots",
    "span_bytes",
    "tile_blocked_alloc_bytes",
    "tile_blocked_span_bytes",
    "validate_external_io_view",
    "validate_placement_plan",
    "validate_staging_copy_spec",
    "validate_tile_blocked_decision",
]
