#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Entry pad-elimination / canonical prepack binding pass (MF-02)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from litenpu.common import (
    DType,
    HWFeature,
    HardwareConfig,
    OpType,
    align_up,
)
from litenpu.compiler.ir import LayerIR, SOURCE_OP_INDEX_NONE, TensorIR
from litenpu.compiler.lowering_context import (
    EntryPrepackSpec,
    LoweringContext,
    LoweringIR,
    PassDiagnosticRecord,
    as_name_tuple,
    freeze_mapping,
    make_pass_diagnostic,
)
from litenpu.compiler.passes.weight_plan import linear_needs_pointwise


# Canonical IO Prepack Entry Alignment -------------------------------------------------------------

_STRIDED_ENTRY_CONSUMER_OPS = frozenset({
    OpType.CONV2D,
    OpType.DEPTHWISE_CONV2D,
    OpType.GEMM,
    OpType.MAXPOOL2D,
    OpType.AVGPOOL2D,
    OpType.GLOBAL_AVGPOOL2D,
    OpType.GLOBAL_MAXPOOL2D,
    OpType.LUT_ACT,
    OpType.ELEMWISE_ADD,
    OpType.ELEMWISE_MUL,
    OpType.CONCAT,
    OpType.SLICE,
    OpType.PAD,
    OpType.RESIZE_NEAREST,
    OpType.LAYERNORM,
    OpType.RMSNORM,
    OpType.SOFTMAX,
    OpType.TRANSPOSE_2D,
})


def _can_read_strided_entry(
    ly: LayerIR,
    in_name: str,
    logical_c: int,
    padded_c: int,
    tile_n: int,
    dma_bytes: int,
) -> bool:
    """Return True when `ly` can consume canonical prepacked rows as logical channels with strided rows.

    The prepacked input row stride is `padded_c`; a logical consumer's descriptor computes
    `align_up(layer.in_c, tile_n)` from its logical `in_c`, so this is only safe when that equals
    `padded_c` and is DMA aligned.
    """
    if not ly.inputs or ly.inputs[0] != in_name:
        return False
    if ly.op_type not in _STRIDED_ENTRY_CONSUMER_OPS:
        return False
    if int(ly.in_c) != int(logical_c):
        return False
    if padded_c != align_up(int(logical_c), tile_n):
        return False
    if (padded_c % max(1, dma_bytes)) != 0:
        return False
    return True


def insert_spatial2d_entry_pad_if_needed(
    layers: list[LayerIR],
    tensors: dict[str, TensorIR],
    input_name: str | list[str] | tuple[str, ...],
    hw_config: HardwareConfig,
) -> tuple[list[LayerIR], dict[str, TensorIR], dict[str, EntryPrepackSpec]]:
    """Align unaligned entry tensors consumed by spatial/linear HW ops.

    MF-02 canonical behavior: when every consumer of the entry tensor can read the padded entry
    layout directly (padded-aware spatial/1x1-linear consumers whose weights are extended, or
    logical consumers addressable with `align_up(C, tile_n)` strided rows), no CPU `PAD` layer is
    inserted; an :class:`EntryPrepackSpec` + canonical IO prepack binding is returned instead.

    If a consumer cannot read the prepacked layout safely, fall back deterministically to the
    legacy graph-inserted channel `PAD` layer (observed in pass diagnostics).
    """
    if HWFeature.SPATIAL2D not in hw_config.features:
        return list(layers), dict(tensors), {}

    dma_bytes = hw_config.dma_bus_width // 8
    tk, tn    = hw_config.tile_k, hw_config.tile_n
    cur_layers  = list(layers)
    cur_tensors = dict(tensors)
    prepack_specs: dict[str, EntryPrepackSpec] = {}

    for in_name in as_name_tuple(input_name):
        t_in             = cur_tensors[in_name]
        in_h, in_w, in_c = t_in.shape_nhwc
        if (in_c % max(dma_bytes, tk, tn)) == 0 or (in_h * in_w) <= 1:
            continue

        c_aligned = align_up(in_c, max(dma_bytes, tk, tn))

        def _wants_spatial2d_on_entry(ly: LayerIR, _in_n: str = in_name, _c_al: int = c_aligned, _ih: int = in_h, _iw: int = in_w) -> bool:
            if not ly.inputs or ly.inputs[0] != _in_n:
                return False
            if ly.group_size > 0:
                return False
            if ly.w_dtype in (DType.INT4, DType.UINT4) and HWFeature.LOWBIT not in hw_config.features:
                return False
            if linear_needs_pointwise(ly) and HWFeature.POINTWISE not in hw_config.features:
                return False
            kh, kw       = ly.kernel_shape
            sh, sw       = ly.strides
            dh, dw       = ly.dilations
            pt, pl, _, _ = ly.pads
            if ly.op_type == OpType.CONV2D and ly.group == 1:
                is_spatial = (kh, kw) != (1, 1) or (sh, sw) != (1, 1) or ly.pads != (0, 0, 0, 0) or (dh, dw) != (1, 1)
                return (
                    is_spatial and
                    1 <= kh <= 31 and 1 <= kw <= 31 and
                    1 <= sh <= 31 and 1 <= sw <= 31 and
                    1 <= dh <= 15 and 1 <= dw <= 15 and
                    pt <= 255 and pl <= 255 and
                    _ih <= 65535 and _iw <= 65535 and ly.out_w <= 65535 and
                    (kh * kw * _c_al) <= 65535
                )
            return False

        def _can_consume_padded_gemm(ly: LayerIR, _in_n: str = in_name) -> bool:
            """Single-row constant/GEMM consumers can read the padded entry rows with zero-point weights."""
            if not ly.inputs or len(ly.inputs) != 1 or ly.inputs[0] != _in_n:
                return False
            if ly.op_type != OpType.GEMM or ly.group_size != 0:
                return False
            if ly.weights_nhwc_i8 is None or ly.weights_nhwc_i8.ndim != 2:
                return False
            if ly.in_h != 1 or ly.in_w != 1 or ly.out_h != 1 or ly.out_w != 1:
                return False
            return ly.w_dtype in (DType.INT8, DType.UINT8, DType.INT4, DType.UINT4)

        entry_consumers = [ly for ly in cur_layers if in_name in ly.inputs]
        matching_convs  = [ly for ly in entry_consumers if _wants_spatial2d_on_entry(ly)]
        if not matching_convs:
            continue
        matching_entries = [
            ly for ly in entry_consumers
            if (_wants_spatial2d_on_entry(ly) and ly.op_type == OpType.CONV2D and ly.group == 1 and ly.inputs[0] == in_name)
            or _can_consume_padded_gemm(ly)
        ]
        matching_ids = {id(ly) for ly in matching_entries}
        safe_strided = [
            ly for ly in entry_consumers
            if id(ly) not in matching_ids and _can_read_strided_entry(ly, in_name, in_c, c_aligned, tn, dma_bytes)
        ]
        safe_ids = {id(ly) for ly in safe_strided}

        # MF-02: canonical prepack is sound when every consumer either reads padded rows directly
        # (weights extended below) or reads logical channels from strided rows of the prepacked
        # input; otherwise keep the legacy graph-inserted CPU PAD fallback.
        can_prepack = (
            len(matching_entries) > 0 and
            len(matching_ids) + len(safe_ids) == len(entry_consumers) and
            all(
                (id(ly) in matching_ids) or (id(ly) in safe_ids)
                for ly in entry_consumers
            ) and
            t_in.dtype in (DType.INT8, DType.UINT8)
        )

        if can_prepack:
            elem_bytes = max(1, (int(t_in.dtype.bitwidth) + 7) // 8)
            pad_value  = int(t_in.zero_point) & 0xFF
            logical_bytes    = int(in_h) * int(in_w) * int(in_c) * elem_bytes
            row_stride_bytes = int(c_aligned) * elem_bytes
            prepack_specs[in_name] = EntryPrepackSpec(
                logical_channels = int(in_c),
                padded_channels  = int(c_aligned),
                pad_value        = int(pad_value),
                logical_bytes    = int(logical_bytes),
                row_stride_bytes = int(row_stride_bytes),
            )
            cur_tensors[in_name] = replace(
                t_in,
                shape_nhwc = (in_h, in_w, c_aligned),
            )

            def _zp_col_for_layer(ly: LayerIR) -> np.ndarray | None:
                if ly.w_dtype == DType.INT4:
                    if ly.w_zp_s8 is not None:
                        return np.broadcast_to(ly.w_zp_s8, (ly.out_c,)).astype(np.int8)
                    return None
                if ly.w_dtype == DType.UINT4:
                    if ly.w_zp_raw is not None:
                        return np.broadcast_to(ly.w_zp_raw, (ly.out_c,)).astype(np.int8)
                    return np.full((ly.out_c,), 8, dtype=np.int8)
                if ly.w_zp_raw is not None:
                    return np.broadcast_to(ly.w_zp_raw, (ly.out_c,)).view(np.int8)
                if ly.w_dtype == DType.UINT8:
                    return np.full((ly.out_c,), np.uint8(128).view(np.int8), dtype=np.int8)
                return None

            new_layers: list[LayerIR] = []
            for ly in cur_layers:
                if id(ly) in matching_ids and _wants_spatial2d_on_entry(ly) and ly.op_type == OpType.CONV2D and ly.group == 1:
                    kh, kw = ly.kernel_shape
                    w_4d   = ly.weights_nhwc_i8.reshape(ly.out_c, kh, kw, in_c)
                    w_ext  = np.zeros((ly.out_c, kh, kw, c_aligned), dtype=np.int8)
                    zp_c   = _zp_col_for_layer(ly)
                    if zp_c is not None:
                        w_ext[:, :, :, in_c:] = zp_c[:, None, None, None]
                    w_ext[:, :, :, :in_c] = w_4d
                    new_layers.append(replace(
                        ly,
                        in_c            = c_aligned,
                        weights_nhwc_i8 = np.ascontiguousarray(w_ext.reshape(ly.out_c, kh * kw * c_aligned)),
                    ))
                elif id(ly) in matching_ids and _can_consume_padded_gemm(ly):
                    w_2d  = np.asarray(ly.weights_nhwc_i8, dtype=np.int8).reshape(ly.out_c, in_c)
                    w_ext = np.zeros((ly.out_c, c_aligned), dtype=np.int8)
                    zp_c  = _zp_col_for_layer(ly)
                    if zp_c is not None:
                        w_ext[:, in_c:] = zp_c[:, None]
                    w_ext[:, :in_c] = w_2d
                    new_layers.append(replace(
                        ly,
                        in_c            = c_aligned,
                        weights_nhwc_i8 = np.ascontiguousarray(w_ext),
                    ))
                else:
                    new_layers.append(ly)
            cur_layers = new_layers
            continue

        # Legacy fallback: graph-inserted channel PAD layer (CPU fallback) for unsafe multi-consumer entries.
        pad_name = f"{in_name}__ch_pad16"
        cur_tensors[pad_name] = TensorIR(
            name            = pad_name,
            shape_nhwc      = (in_h, in_w, c_aligned),
            dtype           = t_in.dtype,
            quant_scheme    = t_in.quant_scheme,
            scale           = t_in.scale.copy(),
            zero_point      = int(t_in.zero_point),
            orig_nchw_shape = (1, c_aligned, in_h, in_w),
        )

        pad_layer = LayerIR(
            name         = f"entry_ch_align_pad_{in_name}" if len(as_name_tuple(input_name)) > 1 else "entry_ch_align_pad",
            op_type      = OpType.PAD,
            inputs       = [in_name],
            output       = pad_name,
            in_dtype     = t_in.dtype,
            out_dtype    = t_in.dtype,
            quant_scheme = t_in.quant_scheme,
            in_h         = in_h,
            in_w         = in_w,
            in_c         = in_c,
            out_h        = in_h,
            out_w        = in_w,
            out_c        = c_aligned,
            pads         = (0, 0, 0, 0),
            pad_channels = (0, c_aligned - in_c),
            aux_offset   = 0,
            pad_value    = int(t_in.zero_point) & 0xFF,
            in_zp        = int(t_in.zero_point),
            out_zp       = int(t_in.zero_point),
            in1_scale    = float(t_in.scale.reshape(-1)[0]),
            out_scale    = float(t_in.scale.reshape(-1)[0]),
            source_op_index = SOURCE_OP_INDEX_NONE,
        )

        new_layers: list[LayerIR] = [pad_layer]
        for ly in cur_layers:
            if id(ly) in matching_ids and _wants_spatial2d_on_entry(ly) and ly.op_type == OpType.CONV2D and ly.group == 1:
                kh, kw = ly.kernel_shape
                w_4d   = ly.weights_nhwc_i8.reshape(ly.out_c, kh, kw, in_c)
                w_ext  = np.zeros((ly.out_c, kh, kw, c_aligned), dtype=np.int8)
                if ly.w_dtype == DType.INT4:
                    if ly.w_zp_s8 is not None:
                        zp_c                  = np.broadcast_to(ly.w_zp_s8, (ly.out_c,)).astype(np.int8)
                        w_ext[:, :, :, in_c:] = zp_c[:, None, None, None]
                elif ly.w_dtype == DType.UINT4:
                    if ly.w_zp_raw is not None:
                        zp_c                  = np.broadcast_to(ly.w_zp_raw, (ly.out_c,)).astype(np.int8)
                        w_ext[:, :, :, in_c:] = zp_c[:, None, None, None]
                    else:
                        w_ext[:, :, :, in_c:] = np.int8(8)
                elif ly.w_zp_raw is not None:
                    zp_c                  = np.broadcast_to(ly.w_zp_raw, (ly.out_c,)).view(np.int8)
                    w_ext[:, :, :, in_c:] = zp_c[:, None, None, None]
                elif ly.w_dtype == DType.UINT8:
                    w_ext[:, :, :, in_c:] = np.uint8(128).view(np.int8)
                w_ext[:, :, :, :in_c] = w_4d
                new_layers.append(replace(
                    ly,
                    inputs          = [pad_name, *ly.inputs[1:]],
                    in_c            = c_aligned,
                    weights_nhwc_i8 = np.ascontiguousarray(w_ext.reshape(ly.out_c, kh * kw * c_aligned)),
                ))
            else:
                new_layers.append(ly)
        cur_layers = new_layers

    return cur_layers, cur_tensors, prepack_specs


def apply(ir: LoweringIR, ctx: LoweringContext) -> tuple[LoweringIR, PassDiagnosticRecord]:
    """Eliminate unnecessary CPU entry PADs via canonical IO prepack bindings and record diagnostics."""
    if not isinstance(ir, LoweringIR):
        raise TypeError(f"pad_elimination expects LoweringIR, got {type(ir).__name__}.")

    layers_in = list(ir.layers)
    tensors_in = ir.tensor_copy()
    layers_out, tensors_out, prepack_specs = insert_spatial2d_entry_pad_if_needed(
        layers_in, tensors_in, ir.input_names, ctx.hw_config
    )

    old_names = {ly.name for ly in layers_in}
    inserted_pads = [
        ly for ly in layers_out
        if ly.op_type == OpType.PAD and ly.name not in old_names
    ]
    prepack_roots: set[str] = set()
    for in_name, spec in prepack_specs.items():
        consumers = [ly for ly in layers_out if in_name in ly.inputs]
        logical_c = int(getattr(spec, "logical_channels"))
        padded_c = int(getattr(spec, "padded_channels"))
        needs_strided = False
        for ly in consumers:
            if int(ly.in_c) == padded_c and ly.inputs and ly.inputs[0] == in_name:
                continue
            if int(ly.in_c) == logical_c:
                if align_up(logical_c, ctx.tile_n) != padded_c:
                    raise ValueError(
                        f"Prepacked entry '{in_name}' padded_c={padded_c} cannot be consumed by "
                        f"layer '{ly.name}' with logical in_c={logical_c} and tile_n={ctx.tile_n}."
                    )
                needs_strided = True
                continue
            raise ValueError(
                f"Prepacked entry '{in_name}' has unexpected consumer '{ly.name}' "
                f"(in_c={ly.in_c}, padded_c={padded_c})."
            )
        if needs_strided:
            prepack_roots.add(in_name)

    new_ir = replace(
        ir,
        layers                  = tuple(layers_out),
        tensors                 = freeze_mapping(tensors_out),
        entry_prepack_specs     = freeze_mapping(prepack_specs),
        prepacked_input_roots   = frozenset(set(ir.prepacked_input_roots) | prepack_roots),
        layer_source_op_indices = tuple(int(ly.source_op_index) for ly in layers_out),
    )
    reason_counts = (
        (("legacy_entry_pad", len(inserted_pads)),) if inserted_pads else ()
    )
    diag = make_pass_diagnostic(
        "pad_elimination",
        input_layers   = ir.layers,
        output_layers  = layers_out,
        input_tensors  = ir.tensors,
        output_tensors = tensors_out,
        fallback_count = len(inserted_pads),
        reason_counts  = reason_counts,
        notes          = (
            f"prepack_bindings={len(prepack_specs)}",
            f"prepack_strided_roots={len(prepack_roots)}",
            f"legacy_entry_pad_layers={len(inserted_pads)}",
        ),
        metadata       = (
            ("prepack_tensors", ",".join(sorted(prepack_specs))),
        ),
    )
    return new_ir, diag


run = apply


__all__ = [
    "apply",
    "insert_spatial2d_entry_pad_if_needed",
    "run",
]
