#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Entry-binding pass: GraphIR canonicalization, provenance, and IO metadata binding."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from litenpu.common import DType, HWFeature, HardwareConfig, OpType, _from_s8_for_dtype
from litenpu.compiler.ir import GraphIR, LayerIR, SOURCE_OP_INDEX_NONE, TensorIR
from litenpu.compiler.lowering_context import (
    LoweringContext,
    LoweringIR,
    PassDiagnosticRecord,
    as_name_tuple,
    make_lowering_ir,
    make_pass_diagnostic,
)


_FUSABLE_PRE_OPS = (
    OpType.CONV2D,
    OpType.DEPTHWISE_CONV2D,
    OpType.CONV_TRANSPOSE2D,
    OpType.GEMM,
    OpType.BATCHED_MATMUL,
    OpType.ELEMWISE_ADD,
    OpType.ELEMWISE_MUL,
)

_SPATIAL_POOL_OPS = (
    OpType.MAXPOOL2D,
    OpType.AVGPOOL2D,
    OpType.GLOBAL_AVGPOOL2D,
    OpType.GLOBAL_MAXPOOL2D,
)


# Post-LUT Fusion & ConvTranspose Decomposition ----------------------------------------------------

def fuse_post_lut_layers(
    layers: list[LayerIR],
    output_name: str | list[str] | tuple[str, ...],
    hw_config: HardwareConfig,
) -> list[LayerIR]:
    """Fuse single-consumer `LUT_ACT` onto preceding `CONV2D` / `DW` / `GEMM` / `ADD` / `MUL` (and HW `POOL`)."""
    # Do not fuse post-LUT when POINTWISE hardware is disabled; let both execute on CPU fallback.
    if HWFeature.POINTWISE not in hw_config.features:
        return list(layers)

    has_sp2d   = HWFeature.SPATIAL2D in hw_config.features
    use_counts: dict[str, int] = {}
    for ly in layers:
        for inp in ly.inputs:
            use_counts[inp] = use_counts.get(inp, 0) + 1
    for out_n in as_name_tuple(output_name):
        use_counts[out_n] = use_counts.get(out_n, 0) + 1

    fused: list[LayerIR] = []
    idx                  = 0
    n                    = len(layers)
    while idx < n:
        cur          = layers[idx]
        can_fuse_cur = cur.op_type in _FUSABLE_PRE_OPS
        if (not can_fuse_cur) and has_sp2d and cur.op_type in _SPATIAL_POOL_OPS:
            kh, kw       = cur.kernel_shape
            sh, sw       = cur.strides
            dh, dw       = cur.dilations
            pt, pl, _, _ = cur.pads
            dma_b        = hw_config.dma_bus_width // 8
            c_ok         = (cur.in_c >= hw_config.tile_n and (cur.in_c % dma_b) == 0)
            win_ok       = (
                cur.op_type in (OpType.GLOBAL_AVGPOOL2D, OpType.GLOBAL_MAXPOOL2D) or
                (1 <= kh <= 31 and 1 <= kw <= 31 and 1 <= sh <= 31 and 1 <= sw <= 31 and
                 1 <= dh <= 15 and 1 <= dw <= 15 and pt <= 255 and pl <= 255)
            )
            can_fuse_cur = c_ok and win_ok and cur.in_h <= 65535 and cur.in_w <= 65535 and cur.out_w <= 65535

        if (
            idx + 1 < n and
            can_fuse_cur and
            not cur.fused_lut and
            use_counts.get(cur.output, 0) == 1 and
            layers[idx + 1].op_type == OpType.LUT_ACT and
            layers[idx + 1].inputs[0] == cur.output
        ):
            nxt    = layers[idx + 1]
            merged = replace(
                cur,
                output        = nxt.output,
                pre_lut_dtype = cur.out_dtype,
                out_dtype     = nxt.out_dtype,
                quant_scheme  = nxt.quant_scheme,
                lut_bytes     = nxt.lut_bytes,
                fused_lut     = True,
            )
            fused.append(merged)
            idx += 2
            continue
        fused.append(cur)
        idx += 1
    return fused


def decompose_conv_transpose_layers(
    layers: list[LayerIR],
    tensors: dict[str, TensorIR],
) -> tuple[list[LayerIR], dict[str, TensorIR]]:
    """Lower eligible `CONV_TRANSPOSE2D` (`dh==1, dw==1, group==1`) into HW `CONV2D` + sub-pixel interleave."""
    out_layers: list[LayerIR] = []
    out_tensors               = dict(tensors)

    for ly in layers:
        if ly.op_type != OpType.CONV_TRANSPOSE2D:
            out_layers.append(ly)
            continue

        kh, kw                     = ly.kernel_shape
        sh, sw                     = ly.strides
        dh, dw                     = ly.dilations
        pad_t, pad_l, pad_b, pad_r = ly.pads
        sub_kh                     = (kh + sh - 1) // sh
        sub_kw                     = (kw + sw - 1) // sw
        sub_out_c                  = ly.out_c * sh * sw

        can_decompose = (
            ly.w_dtype in (DType.INT8, DType.UINT8, DType.INT4, DType.UINT4) and
            (ly.group_size == 0 or (ly.in_c % ly.group_size) == 0) and
            (dh, dw) == (1, 1) and
            ly.group == 1 and
            1 <= sh <= 15 and
            1 <= sw <= 15 and
            1 <= sub_kh <= 31 and
            1 <= sub_kw <= 31 and
            sub_out_c <= 65535
        )
        if not can_decompose:
            out_layers.append(ly)
            continue

        src_prov = int(getattr(ly, "source_op_index", SOURCE_OP_INDEX_NONE))

        if sh == 1 and sw == 1:
            w_4d   = ly.weights_nhwc_i8.reshape(ly.out_c, kh, kw, ly.in_c)
            w_flip = np.ascontiguousarray(w_4d[:, ::-1, ::-1, :]).reshape(ly.out_c, kh * kw * ly.in_c)
            eff_pt = kh - 1 - pad_t
            eff_pl = kw - 1 - pad_l
            eff_pb = ly.out_h - ly.in_h + kh - 1 - eff_pt
            eff_pr = ly.out_w - ly.in_w + kw - 1 - eff_pl
            if min(eff_pt, eff_pl, eff_pb, eff_pr) >= 0 and max(eff_pt, eff_pl, eff_pb, eff_pr) <= 255:
                gm_flip = ly.g_mult_u16
                gz_flip = ly.g_wzp_s8
                sc_flip = ly.w_scales_ng
                zp_flip = ly.w_zp_ng
                if ly.group_size > 0:
                    g_per_tap = ly.in_c // ly.group_size

                    def _flip_tap_grid(arr: np.ndarray | None) -> np.ndarray | None:
                        if arr is None:
                            return None
                        return np.ascontiguousarray(
                            arr.reshape(ly.out_c, kh, kw, g_per_tap)[:, ::-1, ::-1, :]
                        ).reshape(ly.out_c, -1)

                    gm_flip = _flip_tap_grid(gm_flip)
                    gz_flip = _flip_tap_grid(gz_flip)
                    sc_flip = _flip_tap_grid(sc_flip)
                    zp_flip = _flip_tap_grid(zp_flip)

                out_layers.append(replace(
                    ly,
                    op_type         = OpType.CONV2D,
                    pads            = (eff_pt, eff_pl, eff_pb, eff_pr),
                    weights_nhwc_i8 = w_flip,
                    g_mult_u16      = gm_flip,
                    g_wzp_s8        = gz_flip,
                    w_scales_ng     = sc_flip,
                    w_zp_ng         = zp_flip,
                ))
                continue
            out_layers.append(ly)
            continue

        if pad_t > 255 or pad_l > 255 or (sub_kh - 1) > 255 or (sub_kw - 1) > 255:
            out_layers.append(ly)
            continue

        c_in       = ly.in_c
        is_w4      = ly.w_dtype in (DType.INT4, DType.UINT4)
        is_u4      = (ly.w_dtype == DType.UINT4)
        zx_s       = (int(ly.in_zp) - 128) if ly.in_dtype == DType.UINT8 else int(ly.in_zp)
        w_orig     = ly.weights_nhwc_i8.reshape(ly.out_c, kh, kw, c_in)
        wzp_raw_oc = (
            np.broadcast_to(ly.w_zp_raw, (ly.out_c,)).astype(np.uint8)
            if ly.w_zp_raw is not None
            else np.full(
                (ly.out_c,),
                128 if ly.w_dtype == DType.UINT8 else (8 if is_u4 else 0),
                dtype=np.uint8,
            )
        )
        wzp_s8_oc = (
            np.broadcast_to(ly.w_zp_s8, (ly.out_c,)).astype(np.int8)
            if ly.w_zp_s8 is not None
            else np.zeros((ly.out_c,), dtype=np.int8)
        )
        eff_b_oc    = np.broadcast_to(ly.effective_bias_i32, (ly.out_c,)).astype(np.int64)
        mult_oc     = np.broadcast_to(ly.mult_i32, (ly.out_c,)).astype(np.int32)
        rsh_oc      = np.broadcast_to(ly.rshift_u8, (ly.out_c,)).astype(np.uint8)
        mult_sub    = np.tile(mult_oc, sh * sw)
        rsh_sub     = np.tile(rsh_oc, sh * sw)
        wzp_raw_sub = np.tile(wzp_raw_oc, sh * sw)
        wzp_s8_sub  = np.tile(wzp_s8_oc, sh * sw)

        gm_sub_2d: np.ndarray | None = None
        gz_sub_2d: np.ndarray | None = None
        sc_sub_2d: np.ndarray | None = None
        zp_sub_2d: np.ndarray | None = None

        if ly.group_size > 0:
            gsz       = int(ly.group_size)
            g_per_tap = c_in // gsz
            gm_orig   = ly.g_mult_u16.reshape(ly.out_c, kh, kw, g_per_tap)
            gz_orig   = (
                ly.g_wzp_s8.reshape(ly.out_c, kh, kw, g_per_tap)
                if ly.g_wzp_s8 is not None
                else np.zeros((ly.out_c, kh, kw, g_per_tap), dtype=np.int8)
            )
            orig_w_s   = (w_orig.astype(np.int32) - 8) if is_u4 else w_orig.astype(np.int32)
            orig_w_blk = orig_w_s.reshape(ly.out_c, kh, kw, g_per_tap, gsz)
            orig_weighted_sum = (
                (orig_w_blk - gz_orig.astype(np.int32)[..., None]).astype(np.int64).sum(axis=-1) *
                gm_orig.astype(np.int64)
            ).sum(axis=(1, 2, 3))
            b_int_oc = eff_b_oc + np.int64(zx_s) * orig_weighted_sum

            w_sub  = np.full((sh * sw, ly.out_c, sub_kh, sub_kw, c_in), 8 if is_u4 else 0, dtype=np.int8)
            gm_sub = np.zeros((sh * sw, ly.out_c, sub_kh, sub_kw, g_per_tap), dtype=np.uint16)
            gz_sub = np.zeros((sh * sw, ly.out_c, sub_kh, sub_kw, g_per_tap), dtype=np.int8)
            sc_sub = (
                np.zeros((sh * sw, ly.out_c, sub_kh, sub_kw, g_per_tap), dtype=np.float32)
                if ly.w_scales_ng is not None else None
            )
            zp_sub = (
                np.full(
                    (sh * sw, ly.out_c, sub_kh, sub_kw, g_per_tap),
                    8 if is_u4 else 0,
                    dtype=(np.uint8 if is_u4 else np.int8),
                )
                if ly.w_zp_ng is not None else None
            )
            sc_orig = ly.w_scales_ng.reshape(ly.out_c, kh, kw, g_per_tap) if sc_sub is not None else None
            zp_orig = ly.w_zp_ng.reshape(ly.out_c, kh, kw, g_per_tap)     if zp_sub is not None else None

            for kh_i in range(kh):
                ph, qh = kh_i % sh, kh_i // sh
                uh     = sub_kh - 1 - qh
                for kw_i in range(kw):
                    pw, qw                     = kw_i % sw, kw_i // sw
                    uw                         = sub_kw - 1 - qw
                    p_idx                      = ph * sw + pw
                    w_sub[p_idx, :, uh, uw, :]  = w_orig[:, kh_i, kw_i, :]
                    gm_sub[p_idx, :, uh, uw, :] = gm_orig[:, kh_i, kw_i, :]
                    gz_sub[p_idx, :, uh, uw, :] = gz_orig[:, kh_i, kw_i, :]
                    if sc_sub is not None and sc_orig is not None:
                        sc_sub[p_idx, :, uh, uw, :] = sc_orig[:, kh_i, kw_i, :]
                    if zp_sub is not None and zp_orig is not None:
                        zp_sub[p_idx, :, uh, uw, :] = zp_orig[:, kh_i, kw_i, :]

            w_sub_2d  = np.ascontiguousarray(w_sub.reshape(sub_out_c, sub_kh * sub_kw * c_in))
            gm_sub_2d = np.ascontiguousarray(gm_sub.reshape(sub_out_c, -1))
            gz_sub_2d = np.ascontiguousarray(gz_sub.reshape(sub_out_c, -1))
            if sc_sub is not None:
                sc_sub_2d = np.ascontiguousarray(sc_sub.reshape(sub_out_c, -1))
            if zp_sub is not None:
                zp_sub_2d = np.ascontiguousarray(zp_sub.reshape(sub_out_c, -1))

            sub_w_s   = (w_sub_2d.astype(np.int32) - 8) if is_u4 else w_sub_2d.astype(np.int32)
            sub_w_blk = sub_w_s.reshape(sub_out_c, -1, gsz)
            sub_weighted_sum = (
                (sub_w_blk - gz_sub_2d.astype(np.int32)[..., None]).astype(np.int64).sum(axis=-1) *
                gm_sub_2d.astype(np.int64)
            ).sum(axis=1)
            b_int_sub = np.tile(b_int_oc, sh * sw)
            eff_b_sub = np.clip(b_int_sub - np.int64(zx_s) * sub_weighted_sum, -2147483648, 2147483647).astype(np.int32)
            raw_b_sub = np.zeros((sub_out_c,), dtype=np.int32)
        else:
            fill_oc = (
                (wzp_raw_oc.astype(np.int8) if is_u4 else wzp_s8_oc.astype(np.int8))
                if is_w4
                else wzp_raw_oc.view(np.int8)
            )
            w_sub = np.empty((sh * sw, ly.out_c, sub_kh, sub_kw, c_in), dtype=np.int8)
            for p in range(sh * sw):
                w_sub[p] = fill_oc[:, None, None, None]

            for kh_i in range(kh):
                ph, qh = kh_i % sh, kh_i // sh
                uh     = sub_kh - 1 - qh
                for kw_i in range(kw):
                    pw, qw                            = kw_i % sw, kw_i // sw
                    uw                                = sub_kw - 1 - qw
                    w_sub[ph * sw + pw, :, uh, uw, :] = w_orig[:, kh_i, kw_i, :]

            w_sub_2d = np.ascontiguousarray(w_sub.reshape(sub_out_c, sub_kh * sub_kw * c_in))
            if is_w4:
                orig_s        = (w_orig.reshape(ly.out_c, -1).astype(np.int32) - 8) if is_u4 else w_orig.reshape(ly.out_c, -1).astype(np.int32)
                orig_diff_sum = (orig_s - wzp_s8_oc.astype(np.int32)[:, None]).astype(np.int64).sum(axis=1)
                b_int_oc      = eff_b_oc + np.int64(zx_s) * orig_diff_sum
                w_sub_s       = (w_sub_2d.astype(np.int32) - 8) if is_u4 else w_sub_2d.astype(np.int32)
                w_diff_sum    = (w_sub_s - wzp_s8_sub.astype(np.int32)[:, None]).astype(np.int64).sum(axis=1)
                eff_b_sub     = np.clip(np.tile(b_int_oc, sh * sw) - np.int64(zx_s) * w_diff_sum, -2147483648, 2147483647).astype(np.int32)
                raw_b_sub     = np.zeros((sub_out_c,), dtype=np.int32)
            else:
                b_int_oc = (
                    np.broadcast_to(ly.raw_bias_i32, (ly.out_c,)).astype(np.int64)
                    if ly.raw_bias_i32 is not None
                    else np.zeros((ly.out_c,), dtype=np.int64)
                )
                raw_b_sub  = np.tile(b_int_oc.astype(np.int32), sh * sw)
                w_sub_s8   = (w_sub_2d.view(np.uint8).astype(np.int32) - 128) if ly.w_dtype == DType.UINT8 else w_sub_2d.astype(np.int32)
                w_diff_sum = (w_sub_s8 - wzp_s8_sub.astype(np.int32)[:, None]).astype(np.int64).sum(axis=1)
                eff_b_sub  = (raw_b_sub.astype(np.int64) - np.int64(zx_s) * w_diff_sum).astype(np.int32)

        sub_h      = ly.in_h + sub_kh - 1
        sub_w      = ly.in_w + sub_kw - 1
        mid_name   = f"{ly.output}__deconv_sub_{len(out_tensors)}"
        t_orig_out = out_tensors[ly.output]
        out_tensors[mid_name] = TensorIR(
            name         = mid_name,
            shape_nhwc   = (sub_h, sub_w, sub_out_c),
            dtype        = ly.out_dtype,
            quant_scheme = ly.quant_scheme,
            scale        = t_orig_out.scale.copy(),
            zero_point   = int(t_orig_out.zero_point),
        )

        interleave_fill_zp = int(t_orig_out.zero_point)
        if np.any(b_int_oc != 0) and (
            (ly.out_h + pad_t) > (sub_h * sh) or (ly.out_w + pad_l) > (sub_w * sw)
        ):
            del out_tensors[mid_name]
            out_layers.append(ly)
            continue
        if ly.fused_lut and ly.lut_bytes is not None:
            pre_zp_idx         = ly.out_zp & 0xFF
            interleave_fill_zp = _from_s8_for_dtype(int(ly.lut_bytes[pre_zp_idx]), int(ly.out_dtype))

        sub_conv = LayerIR(
            name               = f"{ly.name}_subconv",
            op_type            = OpType.CONV2D,
            inputs             = [ly.inputs[0]],
            output             = mid_name,
            act_type           = ly.act_type,
            in_dtype           = ly.in_dtype,
            w_dtype            = ly.w_dtype,
            out_dtype          = ly.out_dtype,
            quant_scheme       = ly.quant_scheme,
            in_h               = ly.in_h,
            in_w               = ly.in_w,
            in_c               = c_in,
            out_h              = sub_h,
            out_w              = sub_w,
            out_c              = sub_out_c,
            kernel_shape       = (sub_kh, sub_kw),
            strides            = (1, 1),
            dilations          = (1, 1),
            pads               = (sub_kh - 1, sub_kw - 1, sub_kh - 1, sub_kw - 1),
            group              = 1,
            in_zp              = ly.in_zp,
            out_zp             = ly.out_zp,
            clamp_min          = ly.clamp_min,
            clamp_max          = ly.clamp_max,
            weights_nhwc_i8    = w_sub_2d,
            w_zp_s8            = wzp_s8_sub,
            w_zp_raw           = wzp_raw_sub,
            raw_bias_i32       = raw_b_sub,
            effective_bias_i32 = eff_b_sub,
            mult_i32           = mult_sub,
            rshift_u8          = rsh_sub,
            lut_bytes          = ly.lut_bytes,
            fused_lut          = ly.fused_lut,
            pre_lut_dtype      = ly.pre_lut_dtype,
            in1_scale          = ly.in1_scale,
            out_scale          = ly.out_scale,
            group_size         = ly.group_size,
            w_scales_ng        = sc_sub_2d,
            w_zp_ng            = zp_sub_2d,
            g_mult_u16         = gm_sub_2d,
            g_wzp_s8           = gz_sub_2d,
            source_op_index    = src_prov,
        )
        interleave = LayerIR(
            name              = f"{ly.name}_interleave",
            op_type           = OpType.CONV_TRANSPOSE2D,
            inputs            = [mid_name],
            output            = ly.output,
            in_dtype          = ly.out_dtype,
            out_dtype         = ly.out_dtype,
            quant_scheme      = ly.quant_scheme,
            in_h              = sub_h,
            in_w              = sub_w,
            in_c              = sub_out_c,
            out_h             = ly.out_h,
            out_w             = ly.out_w,
            out_c             = ly.out_c,
            strides           = (sh, sw),
            pads              = (pad_t, pad_l, 0, 0),
            in_zp             = interleave_fill_zp,
            out_zp            = interleave_fill_zp,
            deconv_interleave = True,
            in1_scale         = ly.out_scale,
            out_scale         = ly.out_scale,
            source_op_index   = src_prov,
        )
        out_layers.append(sub_conv)
        out_layers.append(interleave)

    return out_layers, out_tensors


# Pass Entry Point ---------------------------------------------------------------------------------

def apply(graph_ir: GraphIR, ctx: LoweringContext) -> tuple[LoweringIR, PassDiagnosticRecord, LoweringContext]:
    """Bind `GraphIR` into an immutable `LoweringIR` with provenance and canonical graph rewrites."""
    if not isinstance(graph_ir, GraphIR):
        raise TypeError(f"entry_binding expects GraphIR, got {type(graph_ir).__name__}.")

    orig_layers: list[LayerIR] = []
    for idx, ly in enumerate(graph_ir.layers):
        prov = int(getattr(ly, "source_op_index", SOURCE_OP_INDEX_NONE))
        if prov == SOURCE_OP_INDEX_NONE:
            prov = idx
        orig_layers.append(replace(ly, source_op_index=int(prov)))

    input_names  = tuple(graph_ir.input_names or [graph_ir.input_name])
    output_names = tuple(graph_ir.output_names or [graph_ir.output_name])

    layers_after: list[LayerIR] = list(orig_layers)
    if ctx.has_feature(HWFeature.POINTWISE):
        layers_after = fuse_post_lut_layers(layers_after, output_names, ctx.hw_config)
    fused_count = len(orig_layers) - len(layers_after)

    layers_after, tensors_eff = decompose_conv_transpose_layers(layers_after, graph_ir.tensors)
    decomposed_count = len(layers_after) - (len(orig_layers) - fused_count)

    ir = make_lowering_ir(
        graph_name             = graph_ir.name,
        layers                 = layers_after,
        tensors                = tensors_eff,
        input_names            = input_names,
        output_names           = output_names,
        entry_prepack_specs    = {},
        prepacked_input_roots  = frozenset(),
        alias_parent           = {},
        reshaped_roots         = frozenset(),
        strided_roots          = frozenset(),
        tile_blocked_roots     = frozenset(),
        pad64_roots            = frozenset(),
        arena_plan             = {},
        layer_source_op_indices= tuple(int(ly.source_op_index) for ly in layers_after),
        source_op_count        = len(graph_ir.layers),
        input_name             = str(graph_ir.input_name),
        output_name            = str(graph_ir.output_name),
        input_binding_names    = tuple(graph_ir.input_binding_names),
        output_binding_names   = tuple(graph_ir.output_binding_names),
        input_nchw_shape       = tuple(graph_ir.input_nchw_shape),
        output_shape           = tuple(graph_ir.output_onnx_shape),
        input_scale            = float(graph_ir.input_scale),
        input_zp               = int(graph_ir.input_zp),
        output_scale           = float(graph_ir.output_scale),
        output_zp              = int(graph_ir.output_zp),
        input_dtype            = DType(int(graph_ir.input_dtype)),
        output_dtype           = DType(int(graph_ir.output_dtype)),
        input_bytes            = int(graph_ir.input_tensor.nbytes),
        output_bytes           = int(graph_ir.output_tensor.nbytes),
    )

    diag = make_pass_diagnostic(
        "entry_binding",
        input_layers   = graph_ir.layers,
        output_layers  = layers_after,
        input_tensors  = graph_ir.tensors,
        output_tensors = tensors_eff,
        notes          = (
            f"fused_lut_pairs={fused_count}",
            f"decomposed_conv_transpose={max(0, decomposed_count)}",
        ),
    )
    new_ctx = ctx.with_provenance(
        tuple((ly.name, int(ly.source_op_index)) for ly in layers_after),
        source_op_count=len(graph_ir.layers),
    )
    return ir, diag, new_ctx


run = apply


__all__ = [
    "apply",
    "decompose_conv_transpose_layers",
    "fuse_post_lut_layers",
    "run",
]
