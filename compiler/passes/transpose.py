#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Transpose / transformer-entry layout pass and `TRANSPOSE_2D` capability predicate."""

from __future__ import annotations

from dataclasses import replace

from litenpu.common import (
    TRANSPOSE_SUBOP_MAT2D,
    DType,
    HWFeature,
    HardwareConfig,
    OpType,
    align_up,
)
from litenpu.compiler.capabilities import transpose_can_hw
from litenpu.compiler.ir import LayerIR, SOURCE_OP_INDEX_NONE, TensorIR
from litenpu.compiler.lowering_context import (
    LoweringContext,
    LoweringIR,
    PassDiagnosticRecord,
    as_name_tuple,
    make_lowering_ir,
    make_pass_diagnostic,
)


def insert_transformer_entry_stride_pad_if_needed(
    layers: list[LayerIR],
    tensors: dict[str, TensorIR],
    input_name: str | list[str] | tuple[str, ...],
    output_name: str | list[str] | tuple[str, ...],
    hw_config: HardwareConfig,
) -> tuple[list[LayerIR], dict[str, TensorIR]]:
    """Scatter unaligned multi-row entry tensors to `STRIDED_OUT` when consumed by `TRANSFORMER` HW ops."""
    if HWFeature.TRANSFORMER not in hw_config.features:
        return list(layers), dict(tensors)

    dma_bytes    = hw_config.dma_bus_width // 8
    tm, tn, tk   = hw_config.tile_m, hw_config.tile_n, hw_config.tile_k
    has_pw       = HWFeature.POINTWISE in hw_config.features
    max_norm_rb  = int(hw_config.norm_max_row_bytes)
    out_name_set = set(as_name_tuple(output_name))
    cur_layers   = list(layers)
    cur_tensors  = dict(tensors)

    for in_name in as_name_tuple(input_name):
        if in_name in out_name_set:
            continue
        t_in             = cur_tensors[in_name]
        in_h, in_w, in_c = t_in.shape_nhwc
        s_aligned        = align_up(in_c, tn)
        if (
            (in_h * in_w) <= 1 or
            s_aligned <= in_c or
            (s_aligned % dma_bytes) != 0 or
            t_in.dtype not in hw_config.supported_dtypes
        ):
            continue

        def _unlocks_tf_hw(
            ly: LayerIR,
            _in_n: str = in_name,
            _in_c: int = in_c,
            _s_al: int = s_aligned,
        ) -> bool:
            if _in_n not in ly.inputs:
                return False
            if ly.op_type in (OpType.LAYERNORM, OpType.RMSNORM, OpType.SOFTMAX):
                rb = align_up(_in_c, dma_bytes)
                return (
                    not ly.fused_lut and
                    1 <= _in_c <= max_norm_rb and
                    rb <= max_norm_rb and
                    _s_al >= rb and
                    ly.out_dtype in hw_config.supported_dtypes
                )
            if ly.op_type == OpType.BATCHED_MATMUL:
                pre_dt = ly.pre_lut_dtype if (ly.fused_lut and ly.pre_lut_dtype is not None) else ly.out_dtype
                if (ly.fused_lut or ly.in_dtype == DType.UINT8 or ly.in2_dtype == DType.UINT8 or pre_dt == DType.UINT8) and not has_pw:
                    return False
                need_align = align_up(_in_c, tk) if (ly.inputs[0] == _in_n or ly.transpose_b) else align_up(_in_c, tn)
                return _s_al >= need_align
            if ly.op_type == OpType.TRANSPOSE_2D and ly.transpose_subop == TRANSPOSE_SUBOP_MAT2D:
                return (
                    not ly.fused_lut and
                    tm >= dma_bytes and (tm % dma_bytes) == 0 and
                    tn >= dma_bytes and (tn % dma_bytes) == 0 and
                    ly.out_dtype in hw_config.supported_dtypes
                )
            return False

        if not any(_unlocks_tf_hw(ly) for ly in cur_layers):
            continue

        pad_name = f"{in_name}__tf_strided"
        cur_tensors[pad_name] = TensorIR(
            name          = pad_name,
            shape_nhwc    = (in_h, in_w, in_c),
            dtype         = t_in.dtype,
            quant_scheme  = t_in.quant_scheme,
            scale         = t_in.scale.copy(),
            zero_point    = int(t_in.zero_point),
            logical_shape = t_in.logical_shape,
        )
        pad_layer = LayerIR(
            name         = f"entry_tf_stride_pad_{in_name}" if len(as_name_tuple(input_name)) > 1 else "entry_tf_stride_pad",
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
            out_c        = in_c,
            pads         = (0, 0, 0, 0),
            pad_channels = (0, 0),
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
            if _unlocks_tf_hw(ly):
                new_layers.append(replace(
                    ly,
                    inputs=[pad_name if inp == in_name else inp for inp in ly.inputs],
                ))
            else:
                new_layers.append(ly)
        cur_layers = new_layers

    return cur_layers, cur_tensors


def apply(ir: LoweringIR, ctx: LoweringContext) -> tuple[LoweringIR, PassDiagnosticRecord]:
    """Insert transformer entry stride-pad layers and record transpose layout diagnostics."""
    if not isinstance(ir, LoweringIR):
        raise TypeError(f"transpose expects LoweringIR, got {type(ir).__name__}.")

    layers_in = list(ir.layers)
    tensors_in = ir.tensor_copy()
    layers_out, tensors_out = insert_transformer_entry_stride_pad_if_needed(
        layers_in, tensors_in, ir.input_names, ir.output_names, ctx.hw_config
    )
    inserted_pad = len(layers_out) - len(layers_in)
    transpose_layers = sum(1 for ly in layers_out if ly.op_type == OpType.TRANSPOSE_2D)

    new_ir = make_lowering_ir(
        graph_name              = ir.graph_name,
        layers                  = layers_out,
        tensors                 = tensors_out,
        input_names             = ir.input_names,
        output_names            = ir.output_names,
        entry_prepack_specs     = ir.entry_prepack_specs,
        prepacked_input_roots   = ir.prepacked_input_roots,
        alias_parent            = ir.alias_parent,
        reshaped_roots          = ir.reshaped_roots,
        strided_roots           = ir.strided_roots,
        tile_blocked_roots      = ir.tile_blocked_roots,
        pad64_roots             = ir.pad64_roots,
        arena_plan              = ir.arena_plan,
        arena_bytes             = ir.arena_bytes,
        scratch_offset          = ir.scratch_offset,
        scratch_bytes           = ir.scratch_bytes,
        onchip_bytes_used       = ir.onchip_bytes_used,
        layer_source_op_indices = tuple(int(ly.source_op_index) for ly in layers_out),
        source_op_count         = ir.source_op_count,
        input_name              = ir.input_name,
        output_name             = ir.output_name,
        input_binding_names     = ir.input_binding_names,
        output_binding_names    = ir.output_binding_names,
        input_nchw_shape        = ir.input_nchw_shape,
        output_shape            = ir.output_shape,
        input_scale             = ir.input_scale,
        input_zp                = ir.input_zp,
        output_scale            = ir.output_scale,
        output_zp               = ir.output_zp,
        input_dtype             = ir.input_dtype,
        output_dtype            = ir.output_dtype,
        input_bytes             = ir.input_bytes,
        output_bytes            = ir.output_bytes,
    )
    diag = make_pass_diagnostic(
        "transpose",
        input_layers   = ir.layers,
        output_layers  = layers_out,
        input_tensors  = ir.tensors,
        output_tensors = tensors_out,
        fallback_count = max(0, inserted_pad),
        reason_counts  = (("transformer_entry_stride_pad", max(0, inserted_pad)),) if inserted_pad else (),
        notes          = (
            f"transpose_layers={transpose_layers}",
            f"inserted_pad_layers={inserted_pad}",
        ),
    )
    return new_ir, diag


run = apply


__all__ = [
    "apply",
    "insert_transformer_entry_stride_pad_if_needed",
    "run",
    "transpose_can_hw",
]
