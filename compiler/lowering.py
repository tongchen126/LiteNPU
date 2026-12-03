#
# This file is part of LiteXNN.
#
# Copyright (c) 2026 LiteXNN Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Tile padding, canonical weight packing, and static liveness arena planner (Unit U2)."""

from dataclasses import dataclass

import numpy as np

from litexnn.common import (
    LITEXNN_ALIGN_BYTES,
    ActType,
    ChannelEpilogue,
    DType,
    HardwareConfig,
    LayerDesc,
    LayerFlags,
    OpType,
    QuantScheme,
    align_up,
    quantize_multiplier,
)
from litexnn.compiler.ir import GraphIR, LayerIR

# Weight Packing Helpers ---------------------------------------------------------------------------

def pack_weights_nhwc_to_tiles(
    weights_nhwc_i8: np.ndarray,
    tile_n: int,
    tile_k: int,
    simd_k: int,
) -> tuple[np.ndarray, int, int]:
    """Pad `(N, K)` INT8 weights to `(N_padded, K_padded)` and pack for burst DMA.

    Canonical LiteXNN packed weight layout:
        shape = `(N_padded // tile_n, K_padded // simd_k, tile_n, simd_k)`, `dtype = int8`

    Invariants:
      1. `W_packed[nt, ks, nl, s] == W_padded[nt * tile_n + nl, ks * simd_k + s]`.
      2. For any output tile `nt`, `W_packed[nt]` occupies `K_padded * tile_n` contiguous bytes,
         enabling a single linear DMA read across the entire `K_padded` reduction.
      3. Within each `k_step`, `LANES_N` consecutive `nl` slices (`LANES_N * simd_k` bytes) feed
         all `LANES_N` parallel PEs in 1 cycle, and the packed binary layout is independent of
         `LANES_N` for any `LANES_N` dividing `tile_n`.
    """
    if weights_nhwc_i8.ndim != 2 or weights_nhwc_i8.dtype != np.int8:
        raise ValueError(
            f"Expected 2D int8 weights `[N, K]`, got shape={weights_nhwc_i8.shape}, dtype={weights_nhwc_i8.dtype}."
        )
    n_orig, k_orig = weights_nhwc_i8.shape
    n_padded = align_up(n_orig, tile_n)
    k_padded = align_up(k_orig, tile_k)

    w_padded = np.zeros((n_padded, k_padded), dtype=np.int8)
    w_padded[:n_orig, :k_orig] = weights_nhwc_i8

    w_packed = np.ascontiguousarray(
        w_padded.reshape(n_padded // tile_n, tile_n, k_padded // simd_k, simd_k).transpose(0, 2, 1, 3)
    )
    return w_packed, n_padded, k_padded


def unpack_weights_from_tiles(
    w_packed_i8: np.ndarray,
    n_padded: int,
    k_padded: int,
    tile_n: int,
    simd_k: int,
) -> np.ndarray:
    """Inverse of `pack_weights_nhwc_to_tiles`, returning `(n_padded, k_padded)` `int8`."""
    reshaped = w_packed_i8.reshape(n_padded // tile_n, k_padded // simd_k, tile_n, simd_k)
    return np.ascontiguousarray(reshaped.transpose(0, 2, 1, 3).reshape(n_padded, k_padded))


# Static Liveness Arena Allocator ------------------------------------------------------------------

@dataclass(frozen=True)
class ArenaAllocation:
    """Static byte interval `[offset, offset + size_bytes)` assigned to a tensor in DDR arena."""
    name:        str
    offset:      int
    size_bytes:  int
    first_step:  int
    last_step:   int


@dataclass
class LoweredProgram:
    """Lowered schedule, packed blobs, and static arena plan ready for serialization."""
    graph_name:       str
    hw_config:        HardwareConfig
    layer_descs:      list[LayerDesc]
    layer_names:      list[str]
    weights_blob:     bytes
    epilogue_blob:    bytes
    arena_bytes:      int
    arena_plan:       dict[str, ArenaAllocation]
    scratch_offset:   int
    scratch_bytes:    int
    input_offset:     int
    input_bytes:      int
    output_offset:    int
    output_bytes:     int
    input_zp:         int
    output_zp:        int
    input_scale:      float
    output_scale:     float
    input_nchw_shape: tuple[int, ...]
    output_shape:     tuple[int, ...]


def _plan_static_arena(
    graph_ir: GraphIR,
    hw_config: HardwareConfig,
) -> tuple[dict[str, ArenaAllocation], int, int, int]:
    """Compute non-overlapping 64B-aligned static offsets for all tensors + shared im2col scratch.

    Guarantees:
      - Zero-copy `FLATTEN_RESHAPE` aliases share the exact offset of their source tensor, and
        the root storage buffer's liveness span extends across all aliases' consumers.
      - HW-accelerated layer output buffers reserve `align_up(m_padded * n_padded, 64)` bytes so
        full `[TM, TN]` Tile Engine writes never overflow adjacent live tensors.
      - Direct-input HW-accelerated layers (`not needs_im2col_or_pad`) reserve at least
        `align_up(m_padded * k_padded, 64)` bytes on their input root buffer so C runtime bounds
        validation and `GoldenTileEmulator` padded views remain strictly within arena bounds when
        M-tail zero-pad `im2col` is elided via hardware `m_valid`.
      - Simultaneously live root buffers never overlap in `[offset, offset + size_bytes)`.
    """
    tm, tn, tk = hw_config.tile_m, hw_config.tile_n, hw_config.tile_k
    num_layers = len(graph_ir.layers)

    # Identify zero-copy in-place aliases (`FLATTEN_RESHAPE` when not conflicting with final output).
    alias_parent: dict[str, str] = {}
    for layer in graph_ir.layers:
        if layer.op_type == OpType.FLATTEN_RESHAPE:
            src = layer.inputs[0]
            dst = layer.output
            # Always safe to alias in-place because NHWC memory order is identical.
            alias_parent[dst] = alias_parent.get(src, src)

    def _root(tname: str) -> str:
        while tname in alias_parent:
            tname = alias_parent[tname]
        return tname

    # Compute required allocation size per root buffer and liveness intervals `[birth, death]`.
    # Step 0 = before layer 0 (model input ready); Step i+1 = layer i executes; Step L+1 = model exit.
    root_size: dict[str, int] = {}
    birth: dict[str, int] = {}
    death: dict[str, int] = {}

    in_root = _root(graph_ir.input_name)
    root_size[in_root] = align_up(graph_ir.input_tensor.nbytes, LITEXNN_ALIGN_BYTES)
    birth[in_root] = 0
    death[in_root] = 0

    max_scratch_bytes = 0

    for idx, layer in enumerate(graph_ir.layers):
        step = idx + 1
        for inp in layer.inputs:
            r_in = _root(inp)
            death[r_in] = max(death.get(r_in, step), step)

        r_out = _root(layer.output)
        if r_out not in birth:
            birth[r_out] = step
        death[r_out] = max(death.get(r_out, step), step)

        logical_out_bytes = graph_ir.tensors[layer.output].nbytes
        if layer.op_type in (OpType.CONV2D, OpType.GEMM):
            m_logical = layer.out_h * layer.out_w
            k_logical = (
                layer.kernel_shape[0] * layer.kernel_shape[1] * layer.in_c
                if layer.op_type == OpType.CONV2D else layer.in_c
            )
            m_pad = align_up(m_logical, tm)
            n_pad = align_up(layer.out_c, tn)
            k_pad = align_up(k_logical, tk)
            req_out = align_up(m_pad * n_pad, LITEXNN_ALIGN_BYTES)

            needs_im2col_or_pad = (
                (layer.op_type == OpType.CONV2D and (
                    layer.kernel_shape != (1, 1) or
                    layer.strides != (1, 1) or
                    layer.pads != (0, 0, 0, 0)
                )) or
                (k_logical != k_pad)
            )
            if needs_im2col_or_pad:
                max_scratch_bytes = max(max_scratch_bytes, align_up(m_pad * k_pad, LITEXNN_ALIGN_BYTES))
            else:
                r_in = _root(layer.inputs[0])
                root_size[r_in] = max(root_size.get(r_in, 0), align_up(m_pad * k_pad, LITEXNN_ALIGN_BYTES))
        else:
            req_out = align_up(logical_out_bytes, LITEXNN_ALIGN_BYTES)

        root_size[r_out] = max(root_size.get(r_out, 0), req_out)

    out_root = _root(graph_ir.output_name)
    death[out_root] = num_layers + 1

    # Greedy first-fit-by-offset static arena allocator over sorted liveness intervals.
    active: list[ArenaAllocation] = []
    free_blocks: list[tuple[int, int]] = []  # (offset, size)
    arena_top = 0
    root_allocs: dict[str, ArenaAllocation] = {}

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

    roots_by_birth = sorted(birth.keys(), key=lambda r: (birth[r], -root_size[r]))
    cur_step = -1
    for rname in roots_by_birth:
        b_step = birth[rname]
        if b_step > cur_step:
            cur_step = b_step
            still_live: list[ArenaAllocation] = []
            for alloc in active:
                # Reclaim buffers whose last consumer completed strictly before `cur_step`.
                if alloc.last_step < cur_step:
                    free_blocks.append((alloc.offset, alloc.size_bytes))
                else:
                    still_live.append(alloc)
            active = still_live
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

        alloc = ArenaAllocation(
            name       = rname,
            offset     = alloc_off,
            size_bytes = req_sz,
            first_step = birth[rname],
            last_step  = death[rname],
        )
        root_allocs[rname] = alloc
        active.append(alloc)

    # Expand aliases so every TensorIR name maps to its concrete ArenaAllocation.
    all_allocs: dict[str, ArenaAllocation] = {}
    for tname in graph_ir.tensors:
        r = _root(tname)
        if r in root_allocs:
            ra = root_allocs[r]
            all_allocs[tname] = ArenaAllocation(
                name       = tname,
                offset     = ra.offset,
                size_bytes = ra.size_bytes,
                first_step = ra.first_step,
                last_step  = ra.last_step,
            )

    scratch_offset = arena_top if max_scratch_bytes > 0 else 0
    total_arena_bytes = align_up(arena_top + max_scratch_bytes, LITEXNN_ALIGN_BYTES)
    return all_allocs, total_arena_bytes, scratch_offset, max_scratch_bytes


# GraphIR -> LoweredProgram ------------------------------------------------------------------------

def lower_graph_ir(
    graph_ir: GraphIR,
    hw_config: HardwareConfig = HardwareConfig(),
) -> LoweredProgram:
    """Lower canonical `GraphIR` into tile-aligned `LayerDesc`s, packed weights, and epilogue tables."""
    hw_config.validate()
    tm, tn, tk, sk = hw_config.tile_m, hw_config.tile_n, hw_config.tile_k, hw_config.simd_k

    arena_plan, arena_bytes, scratch_offset, scratch_bytes = _plan_static_arena(graph_ir, hw_config)

    weights_chunks: list[bytes] = []
    weights_cursor = 0
    epilogue_chunks: list[bytes] = []
    epilogue_cursor = 0

    layer_descs: list[LayerDesc] = []
    layer_names: list[str] = []

    for layer in graph_ir.layers:
        in_off = arena_plan[layer.inputs[0]].offset
        out_off = arena_plan[layer.output].offset
        out_dtype_field = (int(layer.quant_scheme) << 8) | int(layer.out_dtype)

        if layer.op_type in (OpType.CONV2D, OpType.GEMM):
            w_packed, n_padded, k_padded = pack_weights_nhwc_to_tiles(
                layer.weights_nhwc_i8,
                tile_n = tn,
                tile_k = tk,
                simd_k = sk,
            )
            m_logical = layer.out_h * layer.out_w
            k_logical = layer.weights_nhwc_i8.shape[1]
            m_padded = align_up(m_logical, tm)

            needs_im2col = (
                (layer.op_type == OpType.CONV2D and (
                    layer.kernel_shape != (1, 1) or
                    layer.strides != (1, 1) or
                    layer.pads != (0, 0, 0, 0)
                )) or
                (k_logical != k_padded)
            )

            flags = LayerFlags.HW_ACCELERATED | LayerFlags.PER_CHANNEL_REQ
            if needs_im2col:
                flags |= LayerFlags.IM2COL_NEEDED

            # Append 64B-aligned packed weights blob.
            w_raw_bytes = w_packed.tobytes()
            w_pad_len = align_up(len(w_raw_bytes), LITEXNN_ALIGN_BYTES) - len(w_raw_bytes)
            w_pkg_off = weights_cursor
            weights_chunks.append(w_raw_bytes + b"\x00" * w_pad_len)
            weights_cursor += len(w_raw_bytes) + w_pad_len

            # Build `n_padded` ChannelEpilogue records (padded channels get zero bias/mult/shift),
            # 64B-aligned per layer.
            eff_b = np.zeros((n_padded,), dtype=np.int32)
            mult  = np.zeros((n_padded,), dtype=np.int32)
            rsh   = np.zeros((n_padded,), dtype=np.uint8)
            eff_b[:layer.out_c] = np.broadcast_to(layer.effective_bias_i32, (layer.out_c,))
            mult[:layer.out_c]  = np.broadcast_to(layer.mult_i32, (layer.out_c,))
            rsh[:layer.out_c]   = np.broadcast_to(layer.rshift_u8, (layer.out_c,))

            epi_records = b"".join(
                ChannelEpilogue(
                    effective_bias = int(eff_b[c]),
                    mult           = int(mult[c]),
                    rshift         = int(rsh[c]),
                ).pack()
                for c in range(n_padded)
            )
            epi_pad_len = align_up(len(epi_records), LITEXNN_ALIGN_BYTES) - len(epi_records)
            epi_pkg_off = epilogue_cursor
            epilogue_chunks.append(epi_records + b"\x00" * epi_pad_len)
            epilogue_cursor += len(epi_records) + epi_pad_len

            kh, kw = layer.kernel_shape
            sh, sw = layer.strides
            pt, pl, pb, pr = layer.pads

            desc = LayerDesc(
                op_type          = int(layer.op_type),
                act_type         = int(layer.act_type),
                in_dtype         = int(layer.in_dtype),
                w_dtype          = int(layer.w_dtype),
                out_dtype        = out_dtype_field,
                flags            = int(flags),
                in_h             = layer.in_h,
                in_w             = layer.in_w,
                in_c             = layer.in_c,
                out_h            = layer.out_h,
                out_w            = layer.out_w,
                out_c            = layer.out_c,
                m_padded         = m_padded,
                n_padded         = n_padded,
                k_padded         = k_padded,
                kernel_packed    = LayerDesc.pack_kernel(kh, kw, sh, sw),
                in_arena_off     = in_off,
                in2_arena_off    = scratch_offset if needs_im2col else 0,
                out_arena_off    = out_off,
                weight_pkg_off   = w_pkg_off,
                epilogue_pkg_off = epi_pkg_off,
                pads_packed      = LayerDesc.pack_pads(pt, pl, pb, pr),
                clamp_min        = layer.clamp_min,
                clamp_max        = layer.clamp_max,
                in_zp            = layer.in_zp,
                out_zp           = layer.out_zp,
            )

        elif layer.op_type in (OpType.MAXPOOL2D, OpType.AVGPOOL2D, OpType.GLOBAL_AVGPOOL2D):
            kh, kw = layer.kernel_shape
            sh, sw = layer.strides
            pt, pl, pb, pr = layer.pads

            epi_pkg_off = 0
            pool_needs_requant = (
                layer.op_type in (OpType.AVGPOOL2D, OpType.GLOBAL_AVGPOOL2D) or
                layer.in_zp != layer.out_zp or
                not np.isclose(layer.in1_scale, layer.out_scale)
            )
            if pool_needs_requant:
                denom = (kh * kw) if layer.op_type in (OpType.AVGPOOL2D, OpType.GLOBAL_AVGPOOL2D) else 1
                m_s, r_s = quantize_multiplier((layer.in1_scale / layer.out_scale) / float(denom))
                rec = ChannelEpilogue(
                    effective_bias = int(-denom * layer.in_zp),
                    mult           = int(m_s),
                    rshift         = int(r_s),
                ).pack()
                epi_pad = align_up(len(rec), LITEXNN_ALIGN_BYTES) - len(rec)
                epi_pkg_off = epilogue_cursor
                epilogue_chunks.append(rec + b"\x00" * epi_pad)
                epilogue_cursor += len(rec) + epi_pad

            # GlobalAvgPool kernel may exceed 4-bit nibble in `kernel_packed` if H > 15; when
            # `op_type == GLOBAL_AVGPOOL2D`, runtime uses `(in_h, in_w)` directly.
            k_pack = 0 if layer.op_type == OpType.GLOBAL_AVGPOOL2D else LayerDesc.pack_kernel(kh, kw, sh, sw)

            desc = LayerDesc(
                op_type          = int(layer.op_type),
                act_type         = int(layer.act_type),
                in_dtype         = int(layer.in_dtype),
                w_dtype          = int(DType.INT8),
                out_dtype        = out_dtype_field,
                flags            = int(LayerFlags.NONE),
                in_h             = layer.in_h,
                in_w             = layer.in_w,
                in_c             = layer.in_c,
                out_h            = layer.out_h,
                out_w            = layer.out_w,
                out_c            = layer.out_c,
                m_padded         = layer.out_h * layer.out_w,
                n_padded         = layer.out_c,
                k_padded         = layer.in_c,
                kernel_packed    = k_pack,
                in_arena_off     = in_off,
                in2_arena_off    = 0,
                out_arena_off    = out_off,
                weight_pkg_off   = 0,
                epilogue_pkg_off = epi_pkg_off,
                pads_packed      = LayerDesc.pack_pads(pt, pl, pb, pr),
                clamp_min        = layer.clamp_min,
                clamp_max        = layer.clamp_max,
                in_zp            = layer.in_zp,
                out_zp           = layer.out_zp,
                reserved0        = 1 if pool_needs_requant else 0,
            )

        elif layer.op_type == OpType.FLATTEN_RESHAPE:
            flags = LayerFlags.IN_PLACE_ALIAS if in_off == out_off else LayerFlags.NONE
            desc = LayerDesc(
                op_type       = int(OpType.FLATTEN_RESHAPE),
                act_type      = int(ActType.NONE),
                in_dtype      = int(layer.in_dtype),
                w_dtype       = int(DType.INT8),
                out_dtype     = out_dtype_field,
                flags         = int(flags),
                in_h          = layer.in_h,
                in_w          = layer.in_w,
                in_c          = layer.in_c,
                out_h         = layer.out_h,
                out_w         = layer.out_w,
                out_c         = layer.out_c,
                m_padded      = layer.out_h * layer.out_w,
                n_padded      = layer.out_c,
                k_padded      = layer.in_c,
                in_arena_off  = in_off,
                out_arena_off = out_off,
                in_zp         = layer.in_zp,
                out_zp        = layer.out_zp,
            )

        elif layer.op_type == OpType.ELEMWISE_ADD:
            in2_off = arena_plan[layer.inputs[1]].offset
            # Store 2 ChannelEpilogue records: [0] for input 1 (-in1_zp, m1, r1), [1] for input 2 (-in2_zp, m2, r2).
            rec0 = ChannelEpilogue(
                effective_bias = int(-layer.in_zp),
                mult           = int(layer.mult_i32[0]),
                rshift         = int(layer.rshift_u8[0]),
            ).pack()
            rec1 = ChannelEpilogue(
                effective_bias = int(-layer.in2_zp),
                mult           = int(layer.mult_i32[1]),
                rshift         = int(layer.rshift_u8[1]),
            ).pack()
            raw_epi = rec0 + rec1
            epi_pad = align_up(len(raw_epi), LITEXNN_ALIGN_BYTES) - len(raw_epi)
            epi_pkg_off = epilogue_cursor
            epilogue_chunks.append(raw_epi + b"\x00" * epi_pad)
            epilogue_cursor += len(raw_epi) + epi_pad

            desc = LayerDesc(
                op_type          = int(OpType.ELEMWISE_ADD),
                act_type         = int(layer.act_type),
                in_dtype         = int(layer.in_dtype),
                w_dtype          = int(DType.INT8),
                out_dtype        = out_dtype_field,
                flags            = int(LayerFlags.NONE),
                in_h             = layer.in_h,
                in_w             = layer.in_w,
                in_c             = layer.in_c,
                out_h            = layer.out_h,
                out_w            = layer.out_w,
                out_c            = layer.out_c,
                m_padded         = layer.out_h * layer.out_w,
                n_padded         = layer.out_c,
                k_padded         = layer.in_c,
                in_arena_off     = in_off,
                in2_arena_off    = in2_off,
                out_arena_off    = out_off,
                epilogue_pkg_off = epi_pkg_off,
                clamp_min        = layer.clamp_min,
                clamp_max        = layer.clamp_max,
                in_zp            = layer.in_zp,
                out_zp           = layer.out_zp,
                reserved0        = layer.in2_zp & 0xFF,
            )

        elif layer.op_type == OpType.ARGMAX:
            desc = LayerDesc(
                op_type       = int(OpType.ARGMAX),
                act_type      = int(ActType.NONE),
                in_dtype      = int(layer.in_dtype),
                w_dtype       = int(DType.INT8),
                out_dtype     = out_dtype_field,
                flags         = int(LayerFlags.NONE),
                in_h          = layer.in_h,
                in_w          = layer.in_w,
                in_c          = layer.in_c,
                out_h         = layer.out_h,
                out_w         = layer.out_w,
                out_c         = 1,
                m_padded      = layer.in_h * layer.in_w,
                n_padded      = 1,
                k_padded      = layer.in_c,
                in_arena_off  = in_off,
                out_arena_off = out_off,
            )

        else:
            raise ValueError(f"Cannot lower unsupported OpType {layer.op_type}.")

        layer_descs.append(desc)
        layer_names.append(layer.name)

    return LoweredProgram(
        graph_name       = graph_ir.name,
        hw_config        = hw_config,
        layer_descs      = layer_descs,
        layer_names      = layer_names,
        weights_blob     = b"".join(weights_chunks),
        epilogue_blob    = b"".join(epilogue_chunks),
        arena_bytes      = arena_bytes,
        arena_plan       = arena_plan,
        scratch_offset   = scratch_offset,
        scratch_bytes    = scratch_bytes,
        input_offset     = arena_plan[graph_ir.input_name].offset,
        input_bytes      = graph_ir.input_tensor.nbytes,
        output_offset    = arena_plan[graph_ir.output_name].offset,
        output_bytes     = graph_ir.output_tensor.nbytes,
        input_zp         = graph_ir.input_zp,
        output_zp        = graph_ir.output_zp,
        input_scale      = graph_ir.input_scale,
        output_scale     = graph_ir.output_scale,
        input_nchw_shape = graph_ir.input_nchw_shape,
        output_shape     = graph_ir.output_onnx_shape,
    )
