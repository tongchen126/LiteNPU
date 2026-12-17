#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Arena planning pass: static liveness arena + on-chip scratchpad allocation (MF-11)."""

from __future__ import annotations

from dataclasses import replace

from litenpu.common import (
    LITENPU_ALIGN_BYTES,
    PAD_MODE_CONSTANT,
    TRANSPOSE_SUBOP_MAT2D,
    AddrSpaceID,
    DType,
    HWFeature,
    HardwareConfig,
    OpType,
    align_up,
)
from litenpu.compiler.ir import LayerIR, TensorIR
from litenpu.compiler.lowering_context import (
    ArenaAllocation,
    LoweringContext,
    LoweringIR,
    PassDiagnosticRecord,
    as_name_tuple,
    freeze_mapping,
    make_pass_diagnostic,
)
from litenpu.compiler.passes.concat_slice import resolve_alias_root
from litenpu.compiler.passes.transpose import transpose_can_hw
from litenpu.compiler.passes.weight_plan import (
    bmm_can_hw,
    bmm_dims,
    conv_can_use_spatial_im2col,
    conv_or_gemm_needs_im2col,
    gather_can_hw,
    linear_needs_pointwise,
    norm_or_softmax_can_hw,
    spatial_dw_or_pool_can_hw,
    tensor_root_stride,
)


# Effective-Row Access Span Helpers (MF-11) --------------------------------------------------------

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


# Hardware / CPU Eligibility for On-Chip Scratchpad ------------------------------------------------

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

    if layer.op_type == OpType.FLATTEN_RESHAPE:
        return True, True, 0.0
    if layer.op_type == OpType.NOP:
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
    pre_dt    = layer.pre_lut_dtype if (layer.fused_lut and layer.pre_lut_dtype is not None) else layer.out_dtype

    if layer.op_type in (OpType.CONV2D, OpType.GEMM):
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
        if in1_tb or in2_tb or out_tb or not has_pointwise:
            return False, False, 1.0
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
        if in1_tb or out_tb or not has_pointwise:
            return False, False, 1.0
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
                layer.in_h <= 65535 and s1_s == layer.in_c and dst_s == layer.out_c and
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
                can_hw = (layer.out_h <= 65535) and ((s1_s % dma_bytes) == 0)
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
        can_hw   = (pc0 == 0 and pc1 == 0 and layer.out_h <= 65535 and s1_s == dst_s and (s1_s % dma_bytes) == 0)
        return can_hw, can_hw, 1.0

    if layer.op_type == OpType.RESIZE_NEAREST:
        if in1_tb or out_tb or not has_pointwise:
            return False, False, 1.0
        sh, sw = layer.resize_scales
        can_hw = (
            1 <= sh <= 15 and 1 <= sw <= 15 and layer.in_h <= 65535 and layer.in_w <= 65535 and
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
        # Priority greedy packing for bounded On-Chip Scratchpad (`roots` already ordered by priority).
        placed: dict[str, ArenaAllocation] = {}
        raw_intervals: list[tuple[int, int, int, int]] = []  # (off, end, first_step, last_step)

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
            # Collect overlapping already-placed byte intervals `[off, end)`.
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

        # Propagate in-place residual children whose chain root was placed in the pool.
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

    # Unbounded DDR Arena liveness packer: deterministic time-sweep first-fit plus interval-aware
    # order candidates selecting the minimum arena top (avoids fragmentation regressions from
    # effective-row size reductions without changing pass semantics).
    eff_death = dict(death)
    for child, par in inplace_parent.items():
        if child in roots and par in roots:
            cur = par
            while cur in inplace_parent and inplace_parent[cur] in roots:
                cur = inplace_parent[cur]
            eff_death[cur] = max(eff_death.get(cur, 0), death[child])

    primary_roots = [r for r in roots if not (r in inplace_parent and inplace_parent[r] in roots)]

    def _alloc_time_sweep(order: list[str]) -> tuple[int, dict[str, tuple[int, int]]]:
        active: list[tuple[int, int, int]] = []  # (raw_off, sz, eff_last_step)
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
        # Offline placement: place each root at the lowest offset that does not overlap any
        # already-placed root whose inclusive lifetime interval intersects `[birth, eff_death]`.
        placed: list[tuple[int, int, int, int]] = []  # (off, end, birth, eff_death)
        alloc_map: dict[str, tuple[int, int]] = {}
        top = 0
        for rname in order:
            req_sz = root_size[rname]
            b_step = birth[rname]
            d_step = eff_death[rname]
            overlaps = sorted(
                (off_a, end_a)
                for off_a, end_a, b_a, d_a in placed
                if not (d_a < b_step or d_step < b_a)
            )
            alloc_off = 0
            for ov_off, ov_end in overlaps:
                if alloc_off + req_sz <= ov_off:
                    break
                if ov_end > alloc_off:
                    alloc_off = ov_end
            placed.append((alloc_off, alloc_off + req_sz, b_step, d_step))
            alloc_map[rname] = (alloc_off, req_sz)
            if alloc_off + req_sz > top:
                top = alloc_off + req_sz
        return top, alloc_map

    # Candidate orderings (candidate 0 preserves the historical birth-order first-fit layout on
    # ties so unchanged arenas stay byte-for-byte compatible).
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


# Static Liveness Arena Allocator (MF-11: effective rows x true row stride) ------------------------

def plan_static_arena(
    layers: list[LayerIR],
    tensors: dict[str, TensorIR],
    input_name: str | list[str] | tuple[str, ...],
    output_name: str | list[str] | tuple[str, ...],
    hw_config: HardwareConfig,
    alias_parent: dict[str, str],
    strided_roots: set[str],
    pad64_roots: set[str] | None = None,
    tile_blocked_roots: set[str] | None = None,
    reshaped_roots: set[str] | None = None,
) -> tuple[dict[str, ArenaAllocation], int, int, int, int]:
    """Compute non-overlapping 64B-aligned static offsets across DDR Arena + On-Chip Scratchpad.

    MF-11 contract: every layer allocation is sized from logical/effective rows (`out_h*out_w`,
    `tot_m`, batch-transpose rows) times the true physical row stride, plus the exact row tail
    actually written/read by hardware and the software emulator. Padded `m_pad * n_pad` arenas are
    only reserved where the layout truly stores padded tile blocks (`TILE_BLOCKED_*`) or scratch
    (`IM2COL_NEEDED` scratch materialization).
    """
    tm, tn, tk = hw_config.tile_m, hw_config.tile_n, hw_config.tile_k
    dma_bytes  = hw_config.dma_bus_width // 8
    num_layers = len(layers)
    p64_roots  = set() if pad64_roots is None        else pad64_roots
    tb_roots   = set() if tile_blocked_roots is None else tile_blocked_roots
    rsh_roots  = set() if reshaped_roots is None     else reshaped_roots

    root_size: dict[str, int] = {}
    birth: dict[str, int]     = {}
    death: dict[str, int]     = {}

    in_names  = as_name_tuple(input_name)
    out_names = as_name_tuple(output_name)
    in_roots  = {resolve_alias_root(alias_parent, n) for n in in_names}
    out_roots = {resolve_alias_root(alias_parent, n) for n in out_names}
    io_roots  = in_roots | out_roots

    for in_n in in_names:
        in_r            = resolve_alias_root(alias_parent, in_n)
        root_size[in_r] = max(
            root_size.get(in_r, 0),
            align_up(tensors[in_n].nbytes, LITENPU_ALIGN_BYTES),
        )
        birth[in_r] = 0
        death[in_r] = max(death.get(in_r, 0), 0)

    max_scratch_bytes = 0

    for idx, layer in enumerate(layers):
        step = idx + 1
        for inp in layer.inputs:
            r_in        = resolve_alias_root(alias_parent, inp)
            death[r_in] = max(death.get(r_in, step), step)

        r_out = resolve_alias_root(alias_parent, layer.output)
        if r_out not in birth:
            birth[r_out] = step
        death[r_out] = max(death.get(r_out, step), step)

        m_rows            = layer.out_h * layer.out_w
        in_rows           = layer.in_h * layer.in_w
        out_is_strided    = r_out in strided_roots
        out_is_p64        = r_out in p64_roots
        out_is_tb         = r_out in tb_roots
        dst_stride        = tensor_root_stride(layer.out_c, tn, out_is_strided, out_is_p64)
        logical_out_bytes = int(tensors[layer.output].nbytes)

        if layer.op_type in (OpType.CONV2D, OpType.GEMM):
            r_in          = resolve_alias_root(alias_parent, layer.inputs[0])
            in_is_strided = r_in in strided_roots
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
                    out_span = tile_blocked_span_bytes(m_rows, n_pad_tot, tm, tn)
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
                    out_span = tile_blocked_span_bytes(m_rows, n_pad_tot, tm, tn)
                elif out_is_p64:
                    out_span = span_bytes(m_rows, dst_stride, n_pad_tot)
                else:
                    out_span = span_bytes(m_rows, n_pad_tot, n_pad_tot)
                # Emulator/hardware also may materialize a padded/dense row for strided roots;
                # `out_span` already uses the true hardware row width (`n_pad_tot`).
                req_out = align_up(max(logical_out_bytes, out_span), LITENPU_ALIGN_BYTES)

                needs_im2col = (not use_sp_im2col) and conv_or_gemm_needs_im2col(
                    layer, in_is_strided, hw_config, in_is_p64, in_is_tb
                )
                if needs_im2col:
                    m_pad = align_up(m_rows, tm)
                    # Scratch materialization (`materialize_hw_input_buffer` / C CPU im2col)
                    # writes one dense `[m_pad, k_pad]` buffer per channel group at
                    # `in2_arena_off + g * m_pad * k_pad` (plan emitter / emulator contract).
                    group_scratch = m_pad * k_pad
                    scratch_span  = align_up(groups * group_scratch, LITENPU_ALIGN_BYTES)
                    max_scratch_bytes = max(max_scratch_bytes, scratch_span)
                    in_req            = align_up(in_rows * src_s, LITENPU_ALIGN_BYTES)
                    root_size[r_in]   = max(root_size.get(r_in, 0), in_req)
                elif use_sp_im2col:
                    in_req          = align_up(in_rows * src_s, LITENPU_ALIGN_BYTES)
                    root_size[r_in] = max(root_size.get(r_in, 0), in_req)
                elif in_is_tb:
                    in_span         = tile_blocked_span_bytes(in_rows, k_pad, tm, tk)
                    in_req          = align_up(in_span, LITENPU_ALIGN_BYTES)
                    root_size[r_in] = max(root_size.get(r_in, 0), in_req)
                else:
                    # Direct row-major read of `m_rows` logical rows with stride `src_s` and
                    # `k_pad` bytes per row; single-row M=1 may overread the neutral K tail.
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
            r_in      = resolve_alias_root(alias_parent, layer.inputs[0])
            in_is_str = r_in in strided_roots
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
            r_in1                                      = resolve_alias_root(alias_parent, layer.inputs[0])
            r_in2                                      = resolve_alias_root(alias_parent, layer.inputs[1])
            batch, m_per, tot_m, b_cols, _, b_tot_rows = bmm_dims(layer)
            in1_strided                                = r_in1 in strided_roots
            in1_p64                                    = r_in1 in p64_roots
            in2_strided                                = (
                (r_in2 in strided_roots) or
                (b_tot_rows == 1 and align_up(b_cols, tn) > b_cols and (align_up(b_cols, tn) % dma_bytes) == 0)
            )
            in2_p64 = r_in2 in p64_roots
            s1_s    = tensor_root_stride(layer.in_c, tn, in1_strided, in1_p64)
            s2_s    = tensor_root_stride(b_cols, tn, in2_strided, in2_p64)
            if bmm_can_hw(layer, in1_strided, in2_strided, hw_config, in1_p64, in2_p64):
                k_pad            = align_up(layer.in_c, tk)
                n_pad            = align_up(layer.out_c, tn)
                b_tail           = k_pad if layer.transpose_b else n_pad
                in1_span         = ((tot_m - 1) * s1_s + k_pad) if tot_m > 0 else 0
                in2_span         = ((b_tot_rows - 1) * s2_s + b_tail) if b_tot_rows > 0 else 0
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
            r_in1       = resolve_alias_root(alias_parent, layer.inputs[0])
            in1_strided = r_in1 in strided_roots
            in1_p64     = r_in1 in p64_roots
            s1_s        = tensor_root_stride(layer.in_c, tn, in1_strided, in1_p64)
            batch       = max(1, int(layer.batch_count))
            if transpose_can_hw(layer, in1_strided, out_is_strided, hw_config, in1_p64, out_is_p64):
                if layer.transpose_subop == TRANSPOSE_SUBOP_MAT2D:
                    m_r, n_c = layer.out_c, layer.in_c
                    out_any_s = out_is_strided or out_is_p64
                    hw_out_s = (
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
                    m_r, n_c = layer.out_c, layer.in_c
                    tot_out_rows = batch * n_c
                    in_tot_rows  = batch * m_r
                    in1_span     = span_bytes(in_tot_rows, s1_s, n_c)
                    root_size[r_in1] = max(root_size.get(r_in1, 0), align_up(in1_span, LITENPU_ALIGN_BYTES))
                    if (out_is_strided or out_is_p64) and dst_stride > m_r:
                        out_span = tot_out_rows * dst_stride
                    else:
                        out_span = span_bytes(tot_out_rows, dst_stride, m_r)
                else:
                    ch = layer.in_c
                    d1, d2 = layer.out_w, layer.in_w
                    tot_rows = batch * d1 * d2
                    in1_span = span_bytes(tot_rows, s1_s, ch)
                    root_size[r_in1] = max(root_size.get(r_in1, 0), align_up(in1_span, LITENPU_ALIGN_BYTES))
                    if (out_is_strided or out_is_p64) and dst_stride > ch:
                        out_span = tot_rows * dst_stride
                    else:
                        out_span = span_bytes(tot_rows, dst_stride, ch)
                req_out = align_up(max(logical_out_bytes, out_span), LITENPU_ALIGN_BYTES)
        elif layer.op_type in (OpType.LAYERNORM, OpType.RMSNORM, OpType.SOFTMAX):
            r_in1       = resolve_alias_root(alias_parent, layer.inputs[0])
            in1_strided = r_in1 in strided_roots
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
            r_in1       = resolve_alias_root(alias_parent, layer.inputs[0])
            in1_strided = r_in1 in strided_roots
            in1_p64     = r_in1 in p64_roots
            can_hw_g    = gather_can_hw(layer, in1_strided, out_is_strided, hw_config, in1_p64, out_is_p64)
            row_b       = align_up(layer.out_c, dma_bytes)
            idx_req     = align_up(align_up(m_rows * 4, dma_bytes) if can_hw_g else (m_rows * 4), LITENPU_ALIGN_BYTES)
            if layer.weights_nhwc_i8 is not None:
                root_size[r_in1] = max(root_size.get(r_in1, 0), idx_req)
            else:
                s1_s    = tensor_root_stride(layer.in_c, tn, in1_strided, in1_p64)
                v_rows  = max(1, layer.vocab_rows if layer.vocab_rows > 0 else (layer.in_h * layer.in_w))
                src_tail = row_b if can_hw_g else layer.out_c
                tbl_span = max(
                    (v_rows - 1) * s1_s + src_tail if v_rows > 0 else 0,
                    span_bytes(v_rows, s1_s, layer.out_c),
                )
                tbl_req = align_up(tbl_span, LITENPU_ALIGN_BYTES)
                root_size[r_in1] = max(root_size.get(r_in1, 0), tbl_req)
                if len(layer.inputs) > 1:
                    r_in2            = resolve_alias_root(alias_parent, layer.inputs[1])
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
        else:
            if (out_is_strided or out_is_p64) and dst_stride > layer.out_c:
                out_span = m_rows * dst_stride
            else:
                out_span = span_bytes(m_rows, dst_stride, layer.out_c)
            req_out = align_up(max(logical_out_bytes, out_span), LITENPU_ALIGN_BYTES)

        root_size[r_out] = max(root_size.get(r_out, 0), req_out)

    for out_n in out_names:
        out_r = resolve_alias_root(alias_parent, out_n)
        if out_r not in birth:
            birth[out_r] = 0
        if out_r not in root_size:
            root_size[out_r] = align_up(tensors[out_n].nbytes, LITENPU_ALIGN_BYTES)
        death[out_r] = num_layers + 1

    # Analyze pure-HW eligibility, traffic score, and safe in-place residual `ElemwiseAdd` reuse.
    root_pure_hw: dict[str, bool]   = {r: (r not in io_roots) for r in birth}
    root_traffic: dict[str, float]  = {r: 0.0 for r in birth}
    inplace_cand: dict[str, str]    = {}
    prod_count: dict[str, int]      = {}

    for ly in layers:
        if ly.op_type == OpType.FLATTEN_RESHAPE:
            continue
        r_o = resolve_alias_root(alias_parent, ly.output)
        prod_count[r_o] = prod_count.get(r_o, 0) + 1

    for idx, ly in enumerate(layers):
        step = idx + 1
        in_ok, out_ok, weight = classify_layer_hw_io(
            ly, alias_parent, strided_roots, p64_roots, tb_roots, hw_config
        )
        r_o = resolve_alias_root(alias_parent, ly.output)
        if not out_ok:
            root_pure_hw[r_o] = False
        root_traffic[r_o] = root_traffic.get(r_o, 0.0) + float(root_size.get(r_o, 64)) * weight

        for inp in ly.inputs:
            r_i = resolve_alias_root(alias_parent, inp)
            if not in_ok:
                root_pure_hw[r_i] = False
            root_traffic[r_i] = root_traffic.get(r_i, 0.0) + float(root_size.get(r_i, 64)) * weight

        # In-place residual `ElemwiseAdd` streamlining: overwrite dying main branch `r_in1` in place!
        if (
            ly.op_type == OpType.ELEMWISE_ADD and
            not ly.broadcast_in2 and
            in_ok and out_ok and
            prod_count.get(r_o, 0) == 1
        ):
            r_in1 = resolve_alias_root(alias_parent, ly.inputs[0])
            r_in2 = resolve_alias_root(alias_parent, ly.inputs[1])
            s1_st = tensor_root_stride(ly.in_c, tn, r_in1 in strided_roots, r_in1 in p64_roots)
            ds_st = tensor_root_stride(ly.out_c, tn, r_o in strided_roots, r_o in p64_roots)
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

    onchip_cap                        = int(hw_config.onchip_arena_bytes)
    onchip_allocs: dict[str, ArenaAllocation] = {}
    onchip_bytes_used                 = 0

    # All intermediate activations live in canonical buffer slot 4 (`BUFFER_SLOT_ARENA`) when
    # homogeneous, or in a split pair of pure single-space slots when the graph mixes ONCHIP
    # and DDR arena roots:
    #   * slot 4 (owner ARENA) carries the pure-HW ONCHIP subset (`layout_kind == ONCHIP`),
    #     mapped by the v6 runtime to one per-core ONCHIP BO (space 7);
    #   * slot 6 (`BUFFER_SLOT_ARENA_DDR`, owner ARENA) carries every remaining
    #     non-pure / CPU-fallback / capacity-excluded root plus the host-visible IM2COL
    #     scratch region in DDR (space 2).
    # Each slot therefore remains single-space, preserving the v6 layout/runtime contract
    # while restoring main-level partial ONCHIP placement.  Collect the exact roots that
    # layout_normalize places in slot 4 (layer inputs/outputs excluding graph IO bindings,
    # resolved through flatten/slice aliases) and commit the eligible subset.
    io_names = set(in_names) | set(out_names)
    arena_slot4_roots: set[str] = set()
    for ly in layers:
        for nm in (*ly.inputs, ly.output):
            if nm in io_names:
                continue
            arena_slot4_roots.add(resolve_alias_root(alias_parent, nm))

    if onchip_cap > 0:
        # Pure-HW TILE_BLOCKED roots preserve their physical tile-blocked semantics through
        # OpRecord layer flags/offsets and may carry the ONCHIP storage layout in slot 4 (v6
        # descriptors still never emit the rejected TILED_BLOCKED layout kind).
        eligible = [
            r for r in birth
            if root_pure_hw.get(r, False) and root_size[r] <= onchip_cap
        ]
        # Keep in-place child paired with its parent only when both are pure-HW eligible.
        onchip_inplace = {
            ch: par for ch, par in inplace_cand.items()
            if ch in eligible and par in eligible
        }
        eligible_sorted = sorted(
            eligible,
            key=lambda r: (
                -root_traffic.get(r, 0.0) / float(max(64, root_size[r])),
                birth[r],
                r,
            ),
        )
        candidate_onchip_allocs, _raw_onchip_end = pack_liveness_pool(
            eligible_sorted,
            birth          = birth,
            death          = death,
            root_size      = root_size,
            inplace_parent = onchip_inplace,
            onchip         = True,
            capacity_limit = onchip_cap,
        )
        # Commit only genuine slot-4 roots; non-pure / CPU-fallback / capacity-excluded
        # roots remain in DDR for the mixed-slot layout (or the homogeneous all-DDR slot).
        onchip_allocs = {
            r: alloc for r, alloc in candidate_onchip_allocs.items()
            if r in arena_slot4_roots
        }
        if onchip_allocs:
            onchip_end = max(
                (int(a.offset) + int(a.size_bytes) for a in onchip_allocs.values()),
                default=0,
            )
            onchip_bytes_used = align_up(onchip_end, LITENPU_ALIGN_BYTES)

    ddr_roots = [r for r in birth if r not in onchip_allocs]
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

    root_allocs = {**ddr_allocs, **onchip_allocs}
    all_allocs: dict[str, ArenaAllocation] = {}
    for tname in tensors:
        r = resolve_alias_root(alias_parent, tname)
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

    scratch_offset    = arena_top if max_scratch_bytes > 0 else 0
    total_arena_bytes = align_up(max(LITENPU_ALIGN_BYTES, arena_top + max_scratch_bytes), LITENPU_ALIGN_BYTES)
    return all_allocs, total_arena_bytes, scratch_offset, max_scratch_bytes, onchip_bytes_used


def apply(ir: LoweringIR, ctx: LoweringContext) -> tuple[LoweringIR, PassDiagnosticRecord]:
    """Plan DDR arena / on-chip scratchpad layouts with effective-row spacing (MF-11)."""
    if not isinstance(ir, LoweringIR):
        raise TypeError(f"arena_plan expects LoweringIR, got {type(ir).__name__}.")

    # Fold provably zero-work identity reshape views (same dense contiguous arena root,
    # non-IO activation tensors) into adjacent hardware descriptors before arena planning.
    # Real layout compaction/cross-slot reshapes remain explicit layout steps.
    from litenpu.compiler.layout_normalize import foldable_identity_reshape_layers

    layers_in    = list(ir.layers)
    tensors      = ir.tensor_copy()
    alias_parent = dict(ir.alias_parent)
    if getattr(ctx, "fold_identity_layout", True):
        folded_idx = foldable_identity_reshape_layers(
            layers_in,
            tensors,
            input_names       = ir.input_names,
            output_names      = ir.output_names,
            alias_parent      = alias_parent,
            strided_roots     = set(ir.strided_roots),
            pad64_roots       = set(ir.pad64_roots),
            tile_blocked_roots= set(ir.tile_blocked_roots),
            hw_config         = ctx.hw_config,
        )
    else:
        folded_idx = ()
    if folded_idx:
        folded_set = set(folded_idx)
        layers = [ly for i, ly in enumerate(layers_in) if i not in folded_set]
        old_src = tuple(int(x) for x in ir.layer_source_op_indices)
        if len(old_src) == len(layers_in):
            layer_source_op_indices = tuple(
                old_src[i] for i in range(len(layers_in)) if i not in folded_set
            )
        else:
            layer_source_op_indices = tuple(
                int(getattr(ly, "source_op_index", 0xFFFF)) for ly in layers
            )
        ir = replace(
            ir,
            layers                  = tuple(layers),
            layer_source_op_indices = layer_source_op_indices,
        )
        folded_names = tuple(str(layers_in[i].name) for i in folded_idx)
    else:
        layers = layers_in
        folded_names = ()
    arena_plan, arena_bytes, scratch_offset, scratch_bytes, onchip_bytes_used = plan_static_arena(
        layers, tensors, ir.input_names, ir.output_names, ctx.hw_config,
        alias_parent, set(ir.strided_roots),
        pad64_roots        = set(ir.pad64_roots),
        tile_blocked_roots = set(ir.tile_blocked_roots),
        reshaped_roots     = set(ir.reshaped_roots),
    )
    new_ir = replace(
        ir,
        arena_plan        = freeze_mapping(arena_plan),
        arena_bytes       = int(arena_bytes),
        scratch_offset    = int(scratch_offset),
        scratch_bytes     = int(scratch_bytes),
        onchip_bytes_used = int(onchip_bytes_used),
    )
    diag = make_pass_diagnostic(
        "arena_plan",
        input_layers   = layers_in,
        output_layers  = ir.layers,
        input_tensors  = ir.tensors,
        output_tensors = ir.tensors,
        notes          = (
            f"arena_bytes={arena_bytes}",
            f"scratch_bytes={scratch_bytes}",
            f"onchip_bytes_used={onchip_bytes_used}",
            f"arena_roots={len(arena_plan)}",
            f"folded_identity_layout_layers={len(folded_names)}",
        ),
        metadata       = (
            ("arena_bytes", str(arena_bytes)),
            ("scratch_offset", str(scratch_offset)),
            ("scratch_bytes", str(scratch_bytes)),
            ("onchip_bytes_used", str(onchip_bytes_used)),
            ("folded_identity_layers", ",".join(folded_names)),
        ),
    )
    return new_ir, diag


run = apply


__all__ = [
    "apply",
    "classify_layer_hw_io",
    "pack_liveness_pool",
    "plan_static_arena",
    "run",
    "span_bytes",
    "tile_blocked_span_bytes",
]
