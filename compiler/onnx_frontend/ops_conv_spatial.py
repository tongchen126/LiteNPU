#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""ONNX frontend handlers for Conv, ConvTranspose, Pool, Reshape/Flatten, Concat, Slice, Pad, Resize."""

import numpy as np
import onnx

from litenpu.common import (
    D2S_FLAG_CRD,
    D2S_FLAG_S2D,
    PAD_MODE_CONSTANT,
    PAD_MODE_EDGE,
    PAD_MODE_REFLECT,
    RESIZE_COORD_ALIGN_CORNERS,
    RESIZE_COORD_ASYMMETRIC,
    RESIZE_COORD_HALF_PIXEL,
    RESIZE_MODE_BILINEAR,
    TRANSPOSE_SUBOP_MAT2D,
    ActType,
    DType,
    OpType,
    QuantScheme,
)
from litenpu.compiler.ir import LayerIR, TensorIR
from litenpu.compiler.onnx_frontend.context import OnnxFrontendContext
from litenpu.compiler.onnx_frontend.utils import (
    _compute_clamp_bounds_for_dtype,
    _dtype_from_np,
    _get_attr,
    _np_dtype_for,
    _onnx_shape_to_nhwc,
    _scalar_zp,
    _seq_logical_to_nhwc,
    build_lut_256,
)


def _ensure_ncl_as_nhwc(ctx: OnnxFrontendContext, t_in: TensorIR, expected_c: int | None = None) -> tuple[TensorIR, bool]:
    """Ensure a 3D NCL `[1, C, L]` tensor is stored as NHWC `(1, L, C)` with `orig_nchw_shape=(1, C, 1, L)`."""
    if t_in.orig_nchw_shape is not None:
        is_1d = (t_in.logical_shape is not None and len(t_in.logical_shape) == 3)
        return t_in, is_1d
    log_s = t_in.logical_shape
    if log_s is not None and len(log_s) == 3 and int(log_s[0]) == 1:
        c_dim, l_dim = int(log_s[1]), int(log_s[2])
        if expected_c is None or c_dim == expected_c:
            in_sc = float(t_in.scale.reshape(-1)[0])
            in_zp = int(t_in.zero_point)
            tr_name = f"{t_in.name}__ncl_to_nlc_{len(ctx.tensors)}"
            t_nlc = TensorIR(
                name            = tr_name,
                shape_nhwc      = (1, l_dim, c_dim),
                dtype           = t_in.dtype,
                quant_scheme    = t_in.quant_scheme,
                scale           = t_in.scale.copy(),
                zero_point      = in_zp,
                orig_nchw_shape = (1, c_dim, 1, l_dim),
                logical_shape   = (1, c_dim, l_dim),
            )
            ctx.tensors[tr_name] = t_nlc
            ctx.layers.append(LayerIR(
                name            = f"ncl_to_nlc_{len(ctx.layers)}",
                op_type         = OpType.TRANSPOSE_2D,
                inputs          = [t_in.name],
                output          = tr_name,
                in_dtype        = t_in.dtype,
                out_dtype       = t_in.dtype,
                quant_scheme    = t_in.quant_scheme,
                in_h            = 1,
                in_w            = c_dim,
                in_c            = l_dim,
                out_h           = 1,
                out_w           = l_dim,
                out_c           = c_dim,
                in_zp           = in_zp,
                out_zp          = in_zp,
                transpose_subop = TRANSPOSE_SUBOP_MAT2D,
                batch_count     = 1,
                in1_scale       = in_sc,
                out_scale       = in_sc,
            ))
            return t_nlc, True
    return t_in, False


def handle_conv_node(ctx: OnnxFrontendContext, node: onnx.NodeProto) -> None:
    """Lower `Conv` or `QLinearConv` (2D NCHW or 1D NCL) into `OpType.CONV2D` or `OpType.DEPTHWISE_CONV2D`."""
    op = node.op_type
    ctx.consumed_nodes.add(id(node))
    t_in_raw = ctx.tensors[ctx.alias_to_ir[node.input[0]]]

    if op == "Conv":
        w_oihw, sc_oihw, zp_oihw, w_dtype, w_hint_bsz = ctx.extract_weight_full(node.input[1])
        b_name = node.input[2] if len(node.input) > 2 and node.input[2] else None
    else:
        w_name = node.input[3]
        if w_name not in ctx.consts:
            raise ValueError(f"QLinearConv '{node.name}' expects constant weight '{w_name}'.")
        w_oihw                   = np.asarray(ctx.consts[w_name])
        w_dtype                  = _dtype_from_np(w_oihw.dtype)
        w_scale_raw, w_zp_raw, _ = ctx.get_qparams(node.input[4], node.input[5], w_name)
        if w_oihw.ndim == 3:
            b_sh = (w_oihw.shape[0], 1, 1) if w_scale_raw.size == w_oihw.shape[0] else (1, 1, 1)
        else:
            b_sh = (w_oihw.shape[0], 1, 1, 1) if w_scale_raw.size == w_oihw.shape[0] else (1, 1, 1, 1)
        sc_oihw                  = np.broadcast_to(w_scale_raw.reshape(b_sh), w_oihw.shape).astype(np.float32)
        zp_oihw                  = np.broadcast_to(w_zp_raw.reshape(b_sh), w_oihw.shape)
        w_hint_bsz               = 0
        b_name                   = node.input[8] if len(node.input) > 8 and node.input[8] else None

    is_1d = (w_oihw.ndim == 3)
    if is_1d:
        w_oihw  = w_oihw[:, :, None, :]
        sc_oihw = sc_oihw[:, :, None, :]
        zp_oihw = zp_oihw[:, :, None, :]

    group = int(_get_attr(node, "group", 1))
    out_c, w_ic, kh, kw = (int(d) for d in w_oihw.shape)
    if is_1d:
        t_in, _ = _ensure_ncl_as_nhwc(ctx, t_in_raw, w_ic * group)
    else:
        t_in = t_in_raw
    in_h, in_w, in_c = t_in.shape_nhwc
    in_scale_f       = float(t_in.scale.reshape(-1)[0])
    in_zp            = int(t_in.zero_point)

    if group <= 0 or (in_c % group) != 0:
        raise ValueError(f"Invalid Conv group={group} for in_c={in_c} on '{node.name}'.")
    if w_ic * group != in_c or (out_c % group) != 0:
        raise ValueError(
            f"Conv channel/group mismatch: in_c={in_c}, out_c={out_c}, group={group}, w_ic={w_ic}."
        )

    dil_attr = [int(d) for d in _get_attr(node, "dilations", [1] if is_1d else [1, 1])]
    dh, dw   = (1, dil_attr[0]) if len(dil_attr) == 1 else (dil_attr[0], dil_attr[1])
    if not (1 <= dh <= 15 and 1 <= dw <= 15):
        raise ValueError(f"Conv dilations {(dh, dw)} out of supported range [1..15].")

    strides_attr = [int(s) for s in _get_attr(node, "strides", [1] if is_1d else [1, 1])]
    sh, sw       = (1, strides_attr[0]) if len(strides_attr) == 1 else (strides_attr[0], strides_attr[1])
    pads_attr    = [int(p) for p in _get_attr(node, "pads", [0, 0] if is_1d else [0, 0, 0, 0])]
    if len(pads_attr) == 2:
        pad_t, pad_l, pad_b, pad_r = 0, pads_attr[0], 0, pads_attr[1]
    else:
        pad_t, pad_l, pad_b, pad_r = pads_attr[0], pads_attr[1], pads_attr[2], pads_attr[3]

    eff_kh = dh * (kh - 1) + 1
    eff_kw = dw * (kw - 1) + 1
    out_h  = (in_h + pad_t + pad_b - eff_kh) // sh + 1
    out_w  = (in_w + pad_l + pad_r - eff_kw) // sw + 1

    w_nhwc  = np.ascontiguousarray(w_oihw.transpose(0, 2, 3, 1)).reshape(out_c, kh * kw * w_ic)
    sc_nhwc = np.ascontiguousarray(sc_oihw.transpose(0, 2, 3, 1)).reshape(out_c, kh * kw * w_ic)
    zp_nhwc = np.ascontiguousarray(zp_oihw.transpose(0, 2, 3, 1)).reshape(out_c, kh * kw * w_ic)

    out_log_hint = (1, out_c, out_w) if is_1d else (1, out_c, out_h, out_w)
    if op == "Conv":
        t_out, act_type, clip_fp, direct_nl = ctx.consume_output_qdq_and_activation(
            node.output[0],
            orig_nchw_hint     = (1, out_c, out_h, out_w),
            fallback_nhwc      = (out_h, out_w, out_c),
            logical_shape_hint = out_log_hint,
        )
    else:
        q_out                          = node.output[0]
        out_sc_arr, out_zp_arr, out_dt = ctx.get_qparams(node.input[6], node.input[7], q_out)
        t_out = ctx.register_q_output(
            q_out, out_dt, float(out_sc_arr.reshape(-1)[0]),
            _scalar_zp(out_zp_arr, q_out), (out_h, out_w, out_c), (1, out_c, out_h, out_w),
            logical_shape_hint=out_log_hint,
        )
        act_type, clip_fp, direct_nl = ActType.NONE, None, None

    out_scale_f          = float(t_out.scale.reshape(-1)[0])
    out_zp               = int(t_out.zero_point)
    clamp_min, clamp_max = _compute_clamp_bounds_for_dtype(t_out.dtype, act_type, out_scale_f, out_zp, clip_fp)
    qp                   = ctx.build_w4_or_w8_conv_params(
        op_label    = "Conv",
        node_name   = node.name or "",
        in_dtype    = t_in.dtype,
        in_scale_f  = in_scale_f,
        in_zp       = in_zp,
        w_nhwc      = w_nhwc,
        sc_nhwc     = sc_nhwc,
        zp_nhwc     = zp_nhwc,
        w_dtype     = w_dtype,
        w_hint_bsz  = w_hint_bsz,
        b_name      = b_name,
        out_c       = out_c,
        group       = group,
        out_scale_f = out_scale_f,
    )

    ir_conv_op = (
        OpType.DEPTHWISE_CONV2D
        if (group > 1 and group == in_c and out_c == in_c and w_dtype in (DType.INT8, DType.UINT8))
        else OpType.CONV2D
    )
    ctx.layers.append(LayerIR(
        name               = node.name or f"conv_{len(ctx.layers)}",
        op_type            = ir_conv_op,
        inputs             = [t_in.name],
        output             = t_out.name,
        act_type           = act_type,
        in_dtype           = t_in.dtype,
        w_dtype            = w_dtype,
        out_dtype          = t_out.dtype,
        quant_scheme       = qp["q_scheme"],
        in_h               = in_h,
        in_w               = in_w,
        in_c               = in_c,
        out_h              = out_h,
        out_w              = out_w,
        out_c              = out_c,
        kernel_shape       = (kh, kw),
        strides            = (sh, sw),
        dilations          = (dh, dw),
        pads               = (pad_t, pad_l, pad_b, pad_r),
        group              = group,
        in_zp              = in_zp,
        out_zp             = out_zp,
        clamp_min          = clamp_min,
        clamp_max          = clamp_max,
        weights_nhwc_i8    = qp["w_bytes_i8"],
        w_zp_s8            = qp["w_zp_s8"],
        w_zp_raw           = qp["w_zp_u8"],
        raw_bias_i32       = qp["raw_bias_i32"],
        effective_bias_i32 = qp["eff_bias_i32"],
        mult_i32           = qp["mult_i32"],
        rshift_u8          = qp["rshift_u8"],
        in1_scale          = in_scale_f,
        out_scale          = out_scale_f,
        group_size         = qp["group_size"],
        w_scales_ng        = qp["w_scales_ng"],
        w_zp_ng            = qp["w_zp_ng"],
        g_mult_u16         = qp["g_mult_u16"],
        g_wzp_s8           = qp["g_wzp_s8"],
        raw_bias_fp32      = qp["bias_fp32"],
    ))
    ctx.emit_post_direct_lut_if_needed(t_out, direct_nl, (1, out_c, out_h, out_w))


def handle_conv_transpose_node(ctx: OnnxFrontendContext, node: onnx.NodeProto) -> None:
    """Lower `ConvTranspose` or `QLinearConvTranspose` (2D or 1D) into `OpType.CONV_TRANSPOSE2D`."""
    op = node.op_type
    ctx.consumed_nodes.add(id(node))
    t_in_raw = ctx.tensors[ctx.alias_to_ir[node.input[0]]]

    if op == "ConvTranspose":
        w_iohw, sc_iohw, zp_iohw, w_dtype, w_hint_bsz = ctx.extract_weight_full(node.input[1])
        b_name = node.input[2] if len(node.input) > 2 and node.input[2] else None
    else:
        w_name = node.input[3]
        if w_name not in ctx.consts:
            raise ValueError(f"QLinearConvTranspose '{node.name}' expects constant weight '{w_name}'.")
        w_iohw                   = np.asarray(ctx.consts[w_name])
        w_dtype                  = _dtype_from_np(w_iohw.dtype)
        w_scale_raw, w_zp_raw, _ = ctx.get_qparams(node.input[4], node.input[5], w_name)
        if w_scale_raw.size == w_iohw.shape[1]:
            b_sh = (1, w_iohw.shape[1], 1) if w_iohw.ndim == 3 else (1, w_iohw.shape[1], 1, 1)
        elif w_scale_raw.size == w_iohw.shape[0]:
            b_sh = (w_iohw.shape[0], 1, 1) if w_iohw.ndim == 3 else (w_iohw.shape[0], 1, 1, 1)
        else:
            b_sh = (1, 1, 1) if w_iohw.ndim == 3 else (1, 1, 1, 1)
        sc_iohw    = np.broadcast_to(w_scale_raw.reshape(b_sh), w_iohw.shape).astype(np.float32)
        zp_iohw    = np.broadcast_to(w_zp_raw.reshape(b_sh), w_iohw.shape)
        w_hint_bsz = 0
        b_name     = node.input[8] if len(node.input) > 8 and node.input[8] else None

    is_1d = (w_iohw.ndim == 3)
    if is_1d:
        w_iohw  = w_iohw[:, :, None, :]
        sc_iohw = sc_iohw[:, :, None, :]
        zp_iohw = zp_iohw[:, :, None, :]

    group = int(_get_attr(node, "group", 1))
    w_in_c, w_oc_g, kh, kw = (int(d) for d in w_iohw.shape)
    if is_1d:
        t_in, _ = _ensure_ncl_as_nhwc(ctx, t_in_raw, w_in_c)
    else:
        t_in = t_in_raw
    in_h, in_w, in_c = t_in.shape_nhwc
    in_scale_f       = float(t_in.scale.reshape(-1)[0])
    in_zp            = int(t_in.zero_point)

    if group <= 0 or (in_c % group) != 0:
        raise ValueError(f"Invalid ConvTranspose group={group} for in_c={in_c} on '{node.name}'.")
    if w_in_c != in_c:
        raise ValueError(
            f"ConvTranspose channel mismatch: input in_c={in_c}, weight dim0={w_in_c}."
        )
    out_c  = w_oc_g * group
    c_in_g = in_c // group

    dil_attr = [int(d) for d in _get_attr(node, "dilations", [1] if is_1d else [1, 1])]
    dh, dw   = (1, dil_attr[0]) if len(dil_attr) == 1 else (dil_attr[0], dil_attr[1])
    if not (1 <= dh <= 15 and 1 <= dw <= 15):
        raise ValueError(f"ConvTranspose dilations {(dh, dw)} out of supported range [1..15].")

    strides_attr = [int(s) for s in _get_attr(node, "strides", [1] if is_1d else [1, 1])]
    sh, sw       = (1, strides_attr[0]) if len(strides_attr) == 1 else (strides_attr[0], strides_attr[1])
    pads_attr    = [int(p) for p in _get_attr(node, "pads", [0, 0] if is_1d else [0, 0, 0, 0])]
    if len(pads_attr) == 2:
        pad_t, pad_l, pad_b, pad_r = 0, pads_attr[0], 0, pads_attr[1]
    else:
        pad_t, pad_l, pad_b, pad_r = pads_attr[0], pads_attr[1], pads_attr[2], pads_attr[3]
    out_pad_attr   = [int(o) for o in _get_attr(node, "output_padding", [0] if is_1d else [0, 0])]
    opad_h, opad_w = (0, out_pad_attr[0]) if len(out_pad_attr) == 1 else (out_pad_attr[0], out_pad_attr[1])
    out_shape_attr = _get_attr(node, "output_shape", None)

    eff_kh = dh * (kh - 1) + 1
    eff_kw = dw * (kw - 1) + 1
    if out_shape_attr is not None and len(out_shape_attr) >= (1 if is_1d else 2):
        if is_1d:
            out_h, out_w = 1, int(out_shape_attr[-1])
        else:
            out_h, out_w = int(out_shape_attr[-2]), int(out_shape_attr[-1])
    else:
        out_h = sh * (in_h - 1) + opad_h + eff_kh - pad_t - pad_b
        out_w = sw * (in_w - 1) + opad_w + eff_kw - pad_l - pad_r

    w_nhwc = np.ascontiguousarray(
        w_iohw.reshape(group, c_in_g, w_oc_g, kh, kw).transpose(0, 2, 3, 4, 1)
    ).reshape(out_c, kh * kw * c_in_g)
    sc_nhwc = np.ascontiguousarray(
        sc_iohw.reshape(group, c_in_g, w_oc_g, kh, kw).transpose(0, 2, 3, 4, 1)
    ).reshape(out_c, kh * kw * c_in_g)
    zp_nhwc = np.ascontiguousarray(
        zp_iohw.reshape(group, c_in_g, w_oc_g, kh, kw).transpose(0, 2, 3, 4, 1)
    ).reshape(out_c, kh * kw * c_in_g)

    out_log_hint = (1, out_c, out_w) if is_1d else (1, out_c, out_h, out_w)
    if op == "ConvTranspose":
        t_out, act_type, clip_fp, direct_nl = ctx.consume_output_qdq_and_activation(
            node.output[0],
            orig_nchw_hint     = (1, out_c, out_h, out_w),
            fallback_nhwc      = (out_h, out_w, out_c),
            logical_shape_hint = out_log_hint,
        )
    else:
        q_out                          = node.output[0]
        out_sc_arr, out_zp_arr, out_dt = ctx.get_qparams(node.input[6], node.input[7], q_out)
        t_out = ctx.register_q_output(
            q_out, out_dt, float(out_sc_arr.reshape(-1)[0]),
            _scalar_zp(out_zp_arr, q_out), (out_h, out_w, out_c), (1, out_c, out_h, out_w),
            logical_shape_hint=out_log_hint,
        )
        act_type, clip_fp, direct_nl = ActType.NONE, None, None

    out_scale_f          = float(t_out.scale.reshape(-1)[0])
    out_zp               = int(t_out.zero_point)
    clamp_min, clamp_max = _compute_clamp_bounds_for_dtype(t_out.dtype, act_type, out_scale_f, out_zp, clip_fp)
    qp                   = ctx.build_w4_or_w8_conv_params(
        op_label    = "ConvTranspose",
        node_name   = node.name or "",
        in_dtype    = t_in.dtype,
        in_scale_f  = in_scale_f,
        in_zp       = in_zp,
        w_nhwc      = w_nhwc,
        sc_nhwc     = sc_nhwc,
        zp_nhwc     = zp_nhwc,
        w_dtype     = w_dtype,
        w_hint_bsz  = w_hint_bsz,
        b_name      = b_name,
        out_c       = out_c,
        group       = group,
        out_scale_f = out_scale_f,
    )

    ctx.layers.append(LayerIR(
        name               = node.name or f"deconv_{len(ctx.layers)}",
        op_type            = OpType.CONV_TRANSPOSE2D,
        inputs             = [t_in.name],
        output             = t_out.name,
        act_type           = act_type,
        in_dtype           = t_in.dtype,
        w_dtype            = w_dtype,
        out_dtype          = t_out.dtype,
        quant_scheme       = qp["q_scheme"],
        in_h               = in_h,
        in_w               = in_w,
        in_c               = in_c,
        out_h              = out_h,
        out_w              = out_w,
        out_c              = out_c,
        kernel_shape       = (kh, kw),
        strides            = (sh, sw),
        dilations          = (dh, dw),
        pads               = (pad_t, pad_l, pad_b, pad_r),
        output_padding     = (opad_h, opad_w),
        group              = group,
        in_zp              = in_zp,
        out_zp             = out_zp,
        clamp_min          = clamp_min,
        clamp_max          = clamp_max,
        weights_nhwc_i8    = qp["w_bytes_i8"],
        w_zp_s8            = qp["w_zp_s8"],
        w_zp_raw           = qp["w_zp_u8"],
        raw_bias_i32       = qp["raw_bias_i32"],
        effective_bias_i32 = qp["eff_bias_i32"],
        mult_i32           = qp["mult_i32"],
        rshift_u8          = qp["rshift_u8"],
        in1_scale          = in_scale_f,
        out_scale          = out_scale_f,
        group_size         = qp["group_size"],
        w_scales_ng        = qp["w_scales_ng"],
        w_zp_ng            = qp["w_zp_ng"],
        g_mult_u16         = qp["g_mult_u16"],
        g_wzp_s8           = qp["g_wzp_s8"],
        raw_bias_fp32      = qp["bias_fp32"],
    ))
    ctx.emit_post_direct_lut_if_needed(t_out, direct_nl, (1, out_c, out_h, out_w))


def handle_pool_node(ctx: OnnxFrontendContext, node: onnx.NodeProto) -> None:
    """Lower `MaxPool`, `AveragePool`, `GlobalAveragePool`, `GlobalMaxPool`, and QLinear variants."""
    op = node.op_type
    ctx.consumed_nodes.add(id(node))
    t_in_raw          = ctx.ensure_row_major_tensor(ctx.tensors[ctx.alias_to_ir[node.input[0]]])
    t_in, is_1d       = _ensure_ncl_as_nhwc(ctx, t_in_raw)
    in_h, in_w, in_c  = t_in.shape_nhwc
    in_scale_f        = float(t_in.scale.reshape(-1)[0])
    in_zp             = int(t_in.zero_point)
    count_include_pad = True

    if op in ("GlobalAveragePool", "QLinearGlobalAveragePool", "GlobalMaxPool"):
        kh, kw                     = in_h, in_w
        sh, sw                     = 1, 1
        dh, dw                     = 1, 1
        pad_t, pad_l, pad_b, pad_r = 0, 0, 0, 0
        out_h, out_w               = 1, 1
        ir_op                      = OpType.GLOBAL_MAXPOOL2D if op == "GlobalMaxPool" else OpType.GLOBAL_AVGPOOL2D
    else:
        if int(_get_attr(node, "ceil_mode", 0)) != 0:
            raise ValueError(f"{op} '{node.name}' with ceil_mode=1 is unsupported.")
        k_attr = [int(v) for v in _get_attr(node, "kernel_shape", [2] if is_1d else [2, 2])]
        is_1d  = is_1d or (len(k_attr) == 1)
        s_attr = [int(v) for v in _get_attr(node, "strides", [1] if len(k_attr) == 1 else [1, 1])]
        p_attr = [int(v) for v in _get_attr(node, "pads", [0, 0] if len(k_attr) == 1 else [0, 0, 0, 0])]
        d_attr = [int(v) for v in _get_attr(node, "dilations", [1] if len(k_attr) == 1 else [1, 1])]

        kh, kw = (1, k_attr[0]) if len(k_attr) == 1 else (k_attr[0], k_attr[1])
        sh, sw = (1, s_attr[0]) if len(s_attr) == 1 else (s_attr[0], s_attr[1])
        dh, dw = (1, d_attr[0]) if len(d_attr) == 1 else (d_attr[0], d_attr[1])
        if len(p_attr) == 2:
            pad_t, pad_l, pad_b, pad_r = 0, p_attr[0], 0, p_attr[1]
        else:
            pad_t, pad_l, pad_b, pad_r = p_attr[0], p_attr[1], p_attr[2], p_attr[3]

        eff_kh = dh * (kh - 1) + 1
        eff_kw = dw * (kw - 1) + 1
        out_h  = (in_h + pad_t + pad_b - eff_kh) // sh + 1
        out_w  = (in_w + pad_l + pad_r - eff_kw) // sw + 1
        if op in ("AveragePool", "QLinearAveragePool"):
            if (dh, dw) != (1, 1):
                raise ValueError(f"AveragePool '{node.name}' dilations={d_attr} unsupported.")
            ir_op             = OpType.AVGPOOL2D
            count_include_pad = bool(int(_get_attr(node, "count_include_pad", 0))) or (
                (pad_t, pad_l, pad_b, pad_r) == (0, 0, 0, 0)
            )
        else:
            ir_op = OpType.MAXPOOL2D

    raw_out      = node.output[0]
    out_log_hint = (1, in_c, out_w) if is_1d else (1, in_c, out_h, out_w)
    if op in ("QLinearAveragePool", "QLinearGlobalAveragePool"):
        out_sc_arr, out_zp_arr, out_dt = ctx.get_qparams(node.input[3], node.input[4], raw_out)
        t_out = ctx.register_q_output(
            raw_out, out_dt, float(out_sc_arr.reshape(-1)[0]),
            _scalar_zp(out_zp_arr, raw_out), (out_h, out_w, in_c), (1, in_c, out_h, out_w),
            logical_shape_hint=out_log_hint,
        )
        act_type, clip_fp = ActType.NONE, None
    else:
        t_out, act_type, clip_fp = ctx.consume_optional_passthrough_qdq(
            raw_out, t_in, (out_h, out_w, in_c), (1, in_c, out_h, out_w),
            logical_shape_hint=out_log_hint,
        )

    out_scale_f          = float(t_out.scale.reshape(-1)[0])
    out_zp               = int(t_out.zero_point)
    clamp_min, clamp_max = _compute_clamp_bounds_for_dtype(t_out.dtype, act_type, out_scale_f, out_zp, clip_fp)

    ctx.layers.append(LayerIR(
        name              = node.name or f"pool_{len(ctx.layers)}",
        op_type           = ir_op,
        inputs            = [t_in.name],
        output            = t_out.name,
        act_type          = act_type,
        in_dtype          = t_in.dtype,
        out_dtype         = t_out.dtype,
        quant_scheme      = t_out.quant_scheme,
        in_h              = in_h,
        in_w              = in_w,
        in_c              = in_c,
        out_h             = out_h,
        out_w             = out_w,
        out_c             = in_c,
        kernel_shape      = (kh, kw),
        strides           = (sh, sw),
        dilations         = (dh, dw),
        pads              = (pad_t, pad_l, pad_b, pad_r),
        count_include_pad = count_include_pad,
        in_zp             = in_zp,
        out_zp            = out_zp,
        clamp_min         = clamp_min,
        clamp_max         = clamp_max,
        in1_scale         = in_scale_f,
        out_scale         = out_scale_f,
    ))


def handle_reshape_family_node(ctx: OnnxFrontendContext, node: onnx.NodeProto) -> None:
    """Lower `Flatten`, `Reshape`, `Squeeze`, or `Unsqueeze` into `OpType.FLATTEN_RESHAPE`."""
    op = node.op_type
    ctx.consumed_nodes.add(id(node))
    t_in             = ctx.tensors[ctx.alias_to_ir[node.input[0]]]
    in_h, in_w, in_c = t_in.shape_nhwc
    total_elems      = in_h * in_w * in_c
    in_log           = t_in.logical_shape or (t_in.orig_nchw_shape if t_in.orig_nchw_shape else t_in.shape_nhwc)

    raw_out = node.output[0]
    if raw_out in ctx.shapes:
        target_dims = tuple(int(d) for d in ctx.shapes[raw_out])
    elif op == "Flatten":
        ax          = int(_get_attr(node, "axis", 1))
        nax         = ax + len(in_log) if ax < 0 else ax
        d0          = int(np.prod(in_log[:nax])) if nax > 0 else 1
        d1          = int(np.prod(in_log[nax:])) if nax < len(in_log) else 1
        target_dims = (d0, d1)
    elif op == "Reshape":
        shape_arr = ctx.consts.get(node.input[1])
        if shape_arr is None:
            raise ValueError(f"Reshape '{node.name}' requires static shape input.")
        allowzero     = int(_get_attr(node, "allowzero", 0))
        raw_dims      = [int(d) for d in shape_arr.reshape(-1)]
        resolved_dims: list[int] = []
        for idx_d, d in enumerate(raw_dims):
            if d == 0 and allowzero == 0 and idx_d < len(in_log):
                resolved_dims.append(int(in_log[idx_d]))
            else:
                resolved_dims.append(d)
        if -1 in resolved_dims:
            known         = int(np.prod([d for d in resolved_dims if d > 0]))
            resolved_dims = [total_elems // known if d == -1 else d for d in resolved_dims]
        target_dims = tuple(resolved_dims)
    elif op == "Squeeze":
        if len(node.input) > 1 and node.input[1] and node.input[1] in ctx.consts:
            sq_axes     = {int(a) + len(in_log) if int(a) < 0 else int(a) for a in ctx.consts[node.input[1]].reshape(-1)}
            target_dims = tuple(d for idx_d, d in enumerate(in_log) if not (idx_d in sq_axes and d == 1))
        elif _get_attr(node, "axes", None) is not None:
            sq_axes     = {int(a) + len(in_log) if int(a) < 0 else int(a) for a in _get_attr(node, "axes")}
            target_dims = tuple(d for idx_d, d in enumerate(in_log) if not (idx_d in sq_axes and d == 1))
        else:
            target_dims = tuple(d for d in in_log if d != 1) or (1,)
    else:
        if len(node.input) > 1 and node.input[1] and node.input[1] in ctx.consts:
            us_axes = [int(a) for a in ctx.consts[node.input[1]].reshape(-1)]
        else:
            us_axes = [int(a) for a in _get_attr(node, "axes", [0])]
        out_rk      = len(in_log) + len(us_axes)
        us_norm     = {a + out_rk if a < 0 else a for a in us_axes}
        it_in       = iter(in_log)
        target_dims = tuple(1 if i in us_norm else int(next(it_in)) for i in range(out_rk))

    if int(np.prod(target_dims)) != total_elems:
        raise ValueError(
            f"{op} '{node.name}' element count mismatch: input {in_log} ({total_elems}) vs target {target_dims}."
        )

    new_nchw_flat_cs = False
    if t_in.nchw_flattened_cs:
        if len(target_dims) == 4 and target_dims[0] == 1 and target_dims[1] == in_c and (target_dims[2] * target_dims[3]) == in_w:
            out_nhwc       = (target_dims[2], target_dims[3], in_c)
            preserved_nchw: tuple[int, int, int, int] | None = target_dims
        else:
            t_in             = ctx.ensure_row_major_tensor(t_in)
            in_h, in_w, in_c = t_in.shape_nhwc
            out_nhwc         = _seq_logical_to_nhwc(target_dims)
            preserved_nchw   = None
    elif t_in.orig_nchw_shape is not None:
        _, orig_c, orig_h, orig_w = t_in.orig_nchw_shape
        if len(target_dims) <= 2 and (len(target_dims) == 1 or target_dims[0] == 1):
            out_nhwc       = (1, 1, total_elems)
            preserved_nchw = t_in.orig_nchw_shape
        elif (
            (len(target_dims) == 3 and target_dims == (1, orig_c, orig_h * orig_w)) or
            (len(target_dims) == 2 and target_dims == (orig_c, orig_h * orig_w))
        ):
            if orig_h == 1 and len(target_dims) == 3:
                out_nhwc       = (1, orig_w, orig_c)
                preserved_nchw = (1, orig_c, 1, orig_w)
            else:
                out_nhwc         = (1, orig_h * orig_w, orig_c)
                preserved_nchw   = None
                new_nchw_flat_cs = True
        elif len(target_dims) == 4 and target_dims[0] == 1 and target_dims[1] == orig_c:
            out_nhwc       = (target_dims[2], target_dims[3], orig_c)
            preserved_nchw = target_dims
        elif orig_h == 1 and orig_w == 1:
            out_nhwc       = _seq_logical_to_nhwc(target_dims)
            preserved_nchw = None
        else:
            raise ValueError(
                f"Unsupported {op} '{node.name}' from NCHW tensor {t_in.orig_nchw_shape} to {target_dims}."
            )
    else:
        out_nhwc       = _seq_logical_to_nhwc(target_dims)
        preserved_nchw = None

    t_final, act_type, clip_fp = ctx.consume_optional_passthrough_qdq(
        raw_out, t_in, out_nhwc, preserved_nchw, logical_shape_hint=target_dims,
    )
    t_final.orig_nchw_shape   = preserved_nchw
    t_final.logical_shape     = target_dims
    t_final.nchw_flattened_cs = new_nchw_flat_cs
    t_op_out, post_lut        = ctx.split_rescaled_layout_output(t_in, t_final, act_type, clip_fp)
    t_op_out.orig_nchw_shape   = preserved_nchw
    t_op_out.logical_shape     = target_dims
    t_op_out.nchw_flattened_cs = new_nchw_flat_cs

    lname = node.name or f"flatten_{len(ctx.layers)}"
    ctx.layers.append(LayerIR(
        name         = lname,
        op_type      = OpType.FLATTEN_RESHAPE,
        inputs       = [t_in.name],
        output       = t_op_out.name,
        in_dtype     = t_in.dtype,
        out_dtype    = t_op_out.dtype,
        quant_scheme = t_op_out.quant_scheme,
        in_h         = in_h,
        in_w         = in_w,
        in_c         = in_c,
        out_h        = out_nhwc[0],
        out_w        = out_nhwc[1],
        out_c        = out_nhwc[2],
        in_zp        = int(t_in.zero_point),
        out_zp       = int(t_op_out.zero_point),
        in1_scale    = float(t_in.scale.reshape(-1)[0]),
        out_scale    = float(t_op_out.scale.reshape(-1)[0]),
    ))
    ctx.emit_trailing_rescale_lut(lname, t_op_out, post_lut)


def handle_concat_node(ctx: OnnxFrontendContext, node: onnx.NodeProto) -> None:
    """Lower `Concat` or `QLinearConcat` into per-branch `OpType.CONCAT` descriptors."""
    op = node.op_type
    ctx.consumed_nodes.add(id(node))
    axis_raw   = int(_get_attr(node, "axis", 1))
    raw_inputs = [node.input[i] for i in range(2, len(node.input), 3)] if op == "QLinearConcat" else [inp for inp in node.input if inp]
    if not raw_inputs:
        raise ValueError(f"Concat '{node.name}' has no inputs.")

    dyn_ref: TensorIR | None = None
    for rinp in raw_inputs:
        if rinp in ctx.alias_to_ir:
            dyn_ref = ctx.ensure_row_major_tensor(ctx.tensors[ctx.alias_to_ir[rinp]])
            break
    if dyn_ref is None:
        raise ValueError(f"Concat '{node.name}' requires at least one dynamic activation input.")

    in_tensors: list[TensorIR] = []
    for rinp in raw_inputs:
        if rinp in ctx.alias_to_ir:
            in_tensors.append(ctx.ensure_row_major_tensor(ctx.tensors[ctx.alias_to_ir[rinp]]))
        elif ctx.is_const_expr(rinp):
            c_sh = ctx.const_expr_shape(rinp)
            if dyn_ref.orig_nchw_shape is not None and len(c_sh) == 4:
                c_nhwc, c_orig = _onnx_shape_to_nhwc(c_sh, nchw_4d=True)
            else:
                c_nhwc, c_orig = _seq_logical_to_nhwc(c_sh), None
            in_tensors.append(ctx.materialize_const_tensor(rinp, c_nhwc, c_sh, c_orig, dyn_ref.dtype))
        else:
            raise ValueError(f"Unresolved Concat input '{rinp}' on '{node.name}'.")

    t0 = dyn_ref
    is_ncl_3d = (t0.orig_nchw_shape is not None and t0.logical_shape is not None and len(t0.logical_shape) == 3)
    if is_ncl_3d:
        rank      = 3
        norm_axis = axis_raw + rank if axis_raw < 0 else axis_raw
        if norm_axis == 1:
            nhwc_axis = 2
        elif norm_axis == 2:
            nhwc_axis = 1
        else:
            raise ValueError(f"Unsupported 3D NCL Concat axis={axis_raw} on '{node.name}'.")
    elif t0.orig_nchw_shape is not None:
        rank      = 4
        norm_axis = axis_raw + rank if axis_raw < 0 else axis_raw
        if norm_axis == 1:
            nhwc_axis = 2
        elif norm_axis == 2:
            nhwc_axis = 0
        elif norm_axis == 3:
            nhwc_axis = 1
        else:
            raise ValueError(f"Unsupported 4D NCHW Concat axis={axis_raw} on '{node.name}'.")
    else:
        in_log0   = t0.logical_shape or t0.shape_nhwc
        rank      = len(in_log0)
        norm_axis = axis_raw + rank if axis_raw < 0 else axis_raw
        if rank == 2:
            if norm_axis == 1:
                nhwc_axis = 2
            elif norm_axis == 0 and t0.shape_nhwc[0] == 1:
                nhwc_axis = 1
            else:
                raise ValueError(f"Unsupported 2D Concat axis={axis_raw} on '{node.name}'.")
        elif rank == 3:
            if norm_axis in (0, 1, 2):
                nhwc_axis = norm_axis
            else:
                raise ValueError(f"Unsupported 3D Concat axis={axis_raw} on '{node.name}'.")
        elif rank == 4 and in_log0[0] == 1:
            if norm_axis in (1, 2, 3):
                nhwc_axis = norm_axis - 1
            else:
                raise ValueError(f"Unsupported 4D sequence Concat axis={axis_raw} on '{node.name}'.")
        else:
            raise ValueError(f"Unsupported Concat rank={rank} axis={axis_raw} on '{node.name}'.")

    out_dims            = list(in_tensors[0].shape_nhwc)
    out_dims[nhwc_axis] = sum(t.shape_nhwc[nhwc_axis] for t in in_tensors)
    out_nhwc            = (int(out_dims[0]), int(out_dims[1]), int(out_dims[2]))
    orig_nchw           = (1, out_nhwc[2], out_nhwc[0], out_nhwc[1]) if t0.orig_nchw_shape is not None else None
    if is_ncl_3d:
        out_log_c: tuple[int, ...] = (1, out_nhwc[2], out_nhwc[1])
    elif orig_nchw is not None:
        out_log_c = orig_nchw
    else:
        base_log            = list(in_tensors[0].logical_shape or in_tensors[0].shape_nhwc)
        base_log[norm_axis] = sum(int((t.logical_shape or t.shape_nhwc)[norm_axis]) for t in in_tensors)
        out_log_c           = tuple(base_log)

    raw_out = node.output[0]
    if op == "QLinearConcat":
        out_sc_arr, out_zp_arr, out_dt = ctx.get_qparams(node.input[0], node.input[1], raw_out)
        t_out = ctx.register_q_output(
            raw_out, out_dt, float(out_sc_arr.reshape(-1)[0]),
            _scalar_zp(out_zp_arr, raw_out), out_nhwc, orig_nchw, logical_shape_hint=out_log_c,
        )
        act_type, clip_fp = ActType.NONE, None
    else:
        t_out, act_type, clip_fp = ctx.consume_optional_passthrough_qdq(
            raw_out, t0, out_nhwc, orig_nchw, logical_shape_hint=out_log_c,
        )

    out_sc     = float(t_out.scale.reshape(-1)[0])
    out_zp     = int(t_out.zero_point)
    cmin, cmax = _compute_clamp_bounds_for_dtype(t_out.dtype, act_type, out_sc, out_zp, clip_fp)

    running_off = 0
    for b_idx, tb in enumerate(in_tensors):
        bh, bw, bc = tb.shape_nhwc
        b_sc       = float(tb.scale.reshape(-1)[0])
        b_zp       = int(tb.zero_point)
        needs_lut  = (
            tb.dtype != t_out.dtype or
            b_zp != out_zp or
            not np.isclose(b_sc, out_sc, rtol=1e-5, atol=1e-7) or
            act_type != ActType.NONE
        )
        lut = (
            build_lut_256(lambda x: x, tb.dtype, b_sc, b_zp, t_out.dtype, out_sc, out_zp, cmin, cmax)
            if needs_lut else None
        )
        ctx.layers.append(LayerIR(
            name         = f"{node.name or 'concat'}_b{b_idx}",
            op_type      = OpType.CONCAT,
            inputs       = [tb.name],
            output       = t_out.name,
            act_type     = act_type,
            in_dtype     = tb.dtype,
            out_dtype    = t_out.dtype,
            quant_scheme = t_out.quant_scheme,
            in_h         = bh,
            in_w         = bw,
            in_c         = bc,
            out_h        = out_nhwc[0],
            out_w        = out_nhwc[1],
            out_c        = out_nhwc[2],
            in_zp        = b_zp,
            out_zp       = out_zp,
            clamp_min    = cmin,
            clamp_max    = cmax,
            lut_bytes    = lut,
            fused_lut    = needs_lut,
            concat_axis  = nhwc_axis,
            aux_offset   = running_off,
            in1_scale    = b_sc,
            out_scale    = out_sc,
        ))
        running_off += tb.shape_nhwc[nhwc_axis]


def _extract_static_gather_table(
    ctx: OnnxFrontendContext,
    tbl_name: str,
    axis_raw: int,
    node_name: str,
) -> tuple[np.ndarray, np.ndarray | None, float | None, int | None, DType | None, int]:
    """Extract a 2D `[vocab_rows, emb_dim]` static embedding table (`fp64` + optional exact `int8/uint8` QDQ)."""
    exact_q: np.ndarray | None = None
    exact_sc: float | None     = None
    exact_zp: int | None       = None
    exact_dt: DType | None     = None

    if tbl_name in ctx.consts and ctx.consts[tbl_name].dtype in (np.int8, np.uint8):
        q_raw   = np.asarray(ctx.consts[tbl_name])
        rk      = q_raw.ndim
        nax     = axis_raw + rk if axis_raw < 0 else axis_raw
        if rk == 2 and nax == 0:
            exact_q = q_raw
        elif rk == 3 and q_raw.shape[0] == 1 and nax == 1:
            exact_q = q_raw[0]
        else:
            raise ValueError(f"Unsupported static Gather axis={axis_raw} on table shape {q_raw.shape} ('{node_name}').")
        exact_dt = _dtype_from_np(exact_q.dtype)
        return exact_q.astype(np.float64), exact_q, None, None, exact_dt, rk

    if tbl_name in ctx.producer and ctx.producer[tbl_name].op_type == "DequantizeLinear":
        dq_p = ctx.producer[tbl_name]
        if dq_p.input[0] in ctx.consts and ctx.consts[dq_p.input[0]].dtype in (np.int8, np.uint8):
            sc_a, zp_a, q_dt = ctx.get_qparams(
                dq_p.input[1], dq_p.input[2] if len(dq_p.input) > 2 else None, dq_p.input[0]
            )
            if sc_a.size == 1 and zp_a.size == 1 and int(_get_attr(dq_p, "block_size", 0)) == 0:
                q_raw = np.asarray(ctx.consts[dq_p.input[0]])
                rk    = q_raw.ndim
                nax   = axis_raw + rk if axis_raw < 0 else axis_raw
                if rk == 2 and nax == 0:
                    exact_q  = q_raw
                    exact_sc = float(sc_a.reshape(-1)[0])
                    exact_zp = _scalar_zp(zp_a, dq_p.name or tbl_name)
                    exact_dt = q_dt
                elif rk == 3 and q_raw.shape[0] == 1 and nax == 1:
                    exact_q  = q_raw[0]
                    exact_sc = float(sc_a.reshape(-1)[0])
                    exact_zp = _scalar_zp(zp_a, dq_p.name or tbl_name)
                    exact_dt = q_dt

    fp_raw = ctx.eval_const_fp(tbl_name)
    rk     = fp_raw.ndim
    nax    = axis_raw + rk if axis_raw < 0 else axis_raw
    if rk == 2 and nax == 0:
        fp_2d = fp_raw
    elif rk == 3 and fp_raw.shape[0] == 1 and nax == 1:
        fp_2d = fp_raw[0]
    else:
        raise ValueError(f"Unsupported static Gather axis={axis_raw} on table shape {fp_raw.shape} ('{node_name}').")
    return fp_2d, exact_q, exact_sc, exact_zp, exact_dt, rk


def _handle_gather_rows_node(ctx: OnnxFrontendContext, node: onnx.NodeProto) -> bool:
    """Lower embedding/row-lookup `Gather` into `OpType.GATHER` (returns False for uniform `SLICE` cases)."""
    tbl_name = node.input[0]
    idx_name = node.input[1]
    g_ax     = int(_get_attr(node, "axis", 0))
    raw_out  = node.output[0]

    # Case 1: Static weight / embedding table (`W_dq` or `W_q`).
    if tbl_name not in ctx.alias_to_ir:
        if not ctx.is_const_expr(tbl_name):
            raise ValueError(f"Unresolved Gather table input '{tbl_name}' on '{node.name}'.")
        ctx.consumed_nodes.add(id(node))
        fp_2d, exact_q, exact_sc, exact_zp, exact_dt, tbl_rk = _extract_static_gather_table(
            ctx, tbl_name, g_ax, node.name or "Gather"
        )
        vocab_rows, emb_dim = int(fp_2d.shape[0]), int(fp_2d.shape[1])

        if idx_name not in ctx.alias_to_ir:
            raise ValueError(f"Static-table Gather '{node.name}' expects dynamic indices in '{idx_name}'.")
        t_idx = ctx.ensure_row_major_tensor(ctx.tensors[ctx.alias_to_ir[idx_name]])
        if t_idx.dtype != DType.INT32:
            raise ValueError(f"Gather '{node.name}' expects INT32/INT64 indices, got {t_idx.dtype.name}.")

        idx_log  = tuple(t_idx.logical_shape or (t_idx.num_elements,))
        out_log  = (*idx_log, emb_dim) if tbl_rk == 2 else (1, *idx_log, emb_dim)
        out_nhwc = _seq_logical_to_nhwc(out_log)

        out_cons = ctx.consumers.get(raw_out, [])
        if any(c.op_type == "QuantizeLinear" for c in out_cons) or (
            len(out_cons) == 1 and out_cons[0].op_type in ("Relu", "Clip")
        ):
            t_out, act_type, clip_fp, direct_nl = ctx.consume_output_qdq_and_activation(
                raw_out, orig_nchw_hint=None, fallback_nhwc=out_nhwc, logical_shape_hint=out_log,
            )
            out_sc     = float(t_out.scale.reshape(-1)[0])
            out_zp     = int(t_out.zero_point)
            cmin, cmax = _compute_clamp_bounds_for_dtype(t_out.dtype, act_type, out_sc, out_zp, clip_fp)
            if (
                exact_q is not None and exact_sc is not None and exact_zp is not None and
                exact_dt == t_out.dtype and act_type == ActType.NONE and clip_fp is None and
                exact_zp == out_zp and np.isclose(exact_sc, out_sc)
            ):
                tbl_q_2d = np.ascontiguousarray(exact_q)
            else:
                tbl_q_2d = np.clip(
                    np.rint(fp_2d / float(out_sc)) + int(out_zp), cmin, cmax
                ).astype(_np_dtype_for(t_out.dtype))
        elif exact_q is not None and exact_dt is not None:
            direct_nl = None
            dq_nodes  = [c for c in out_cons if c.op_type == "DequantizeLinear"]
            for dqn in dq_nodes:
                ctx.consumed_nodes.add(id(dqn))
            if exact_sc is not None and exact_zp is not None:
                out_sc, out_zp = exact_sc, exact_zp
            elif dq_nodes:
                sc_a, zp_a, _ = ctx.get_qparams(
                    dq_nodes[0].input[1],
                    dq_nodes[0].input[2] if len(dq_nodes[0].input) > 2 else None,
                    raw_out,
                )
                out_sc = float(sc_a.reshape(-1)[0])
                out_zp = _scalar_zp(zp_a, dq_nodes[0].name or raw_out)
            else:
                out_sc = 1.0
                out_zp = 128 if exact_dt == DType.UINT8 else 0
            dq_out = dq_nodes[0].output[0] if dq_nodes else raw_out
            sch    = QuantScheme.PER_TENSOR_SYM if (exact_dt == DType.INT8 and out_zp == 0) else QuantScheme.PER_TENSOR_AFFINE
            t_out  = TensorIR(
                name          = raw_out,
                shape_nhwc    = out_nhwc,
                dtype         = exact_dt,
                quant_scheme  = sch,
                scale         = np.array(out_sc, dtype=np.float32),
                zero_point    = out_zp,
                logical_shape = out_log,
                onnx_q_name   = raw_out,
                onnx_dq_name  = dq_out,
            )
            ctx.tensors[raw_out]     = t_out
            ctx.alias_to_ir[raw_out] = raw_out
            for dqn in dq_nodes:
                ctx.alias_to_ir[dqn.output[0]] = raw_out
            tbl_q_2d = np.ascontiguousarray(exact_q)
        else:
            raise ValueError(f"Float static Gather '{node.name}' requires trailing QuantizeLinear.")

        ctx.layers.append(LayerIR(
            name            = node.name or f"gather_emb_{len(ctx.layers)}",
            op_type         = OpType.GATHER,
            inputs          = [t_idx.name],
            output          = t_out.name,
            in_dtype        = DType.INT32,
            w_dtype         = t_out.dtype,
            out_dtype       = t_out.dtype,
            quant_scheme    = t_out.quant_scheme,
            in_h            = t_idx.shape_nhwc[0],
            in_w            = t_idx.shape_nhwc[1],
            in_c            = t_idx.shape_nhwc[2],
            out_h           = out_nhwc[0],
            out_w           = out_nhwc[1],
            out_c           = emb_dim,
            in_zp           = 0,
            out_zp          = int(t_out.zero_point),
            weights_nhwc_i8 = np.ascontiguousarray(tbl_q_2d.view(np.int8)),
            vocab_rows      = vocab_rows,
            in1_scale       = 1.0,
            out_scale       = float(t_out.scale.reshape(-1)[0]),
        ))
        ctx.emit_post_direct_lut_if_needed(t_out, direct_nl, None)
        return True

    # Case 2: Dynamic activation table in `ctx.alias_to_ir` with dynamic indices OR non-uniform constant indices.
    t_tbl = ctx.ensure_row_major_tensor(ctx.tensors[ctx.alias_to_ir[tbl_name]])
    if t_tbl.orig_nchw_shape is not None:
        return False
    in_log = tuple(t_tbl.logical_shape or t_tbl.shape_nhwc)
    rk     = len(in_log)
    nax_g  = g_ax + rk if g_ax < 0 else g_ax
    is_row_axis = (rk == 2 and nax_g == 0) or (rk == 3 and int(in_log[0]) == 1 and nax_g == 1)

    dyn_idx = idx_name in ctx.alias_to_ir
    const_nonuniform: np.ndarray | None = None
    if not dyn_idx:
        if idx_name not in ctx.consts:
            return False
        idx_arr  = np.asarray(ctx.consts[idx_name], dtype=np.int64)
        dim_g    = int(in_log[nax_g])
        idx_flat = [int(v + dim_g if v < 0 else v) for v in idx_arr.reshape(-1)]
        is_uniform = (
            len(idx_flat) == 1 or
            (
                len(idx_flat) > 1 and
                (idx_flat[1] - idx_flat[0]) > 0 and
                all((idx_flat[i] - idx_flat[i - 1]) == (idx_flat[1] - idx_flat[0]) for i in range(1, len(idx_flat)))
            )
        )
        if is_uniform:
            return False
        if not is_row_axis:
            raise ValueError(f"Non-uniform Gather on non-row axis={g_ax} shape={in_log} is unsupported ('{node.name}').")
        if any(v < 0 or v >= dim_g for v in idx_flat):
            raise ValueError(f"Gather constant index out of bounds [0, {dim_g}) on '{node.name}'.")
        const_nonuniform = np.asarray(idx_flat, dtype=np.int32)
        idx_log          = tuple(int(d) for d in idx_arr.shape)
    else:
        if not is_row_axis:
            raise ValueError(f"Dynamic-index Gather '{node.name}' only supports leading row axis (shape={in_log}, axis={g_ax}).")
        t_idx = ctx.ensure_row_major_tensor(ctx.tensors[ctx.alias_to_ir[idx_name]])
        if t_idx.dtype != DType.INT32:
            raise ValueError(f"Gather '{node.name}' expects INT32/INT64 indices, got {t_idx.dtype.name}.")
        idx_log = tuple(t_idx.logical_shape or (t_idx.num_elements,))

    ctx.consumed_nodes.add(id(node))
    vocab_rows = t_tbl.shape_nhwc[0] * t_tbl.shape_nhwc[1]
    emb_dim    = t_tbl.shape_nhwc[2]
    out_log    = (*idx_log, emb_dim) if rk == 2 else (1, *idx_log, emb_dim)
    out_nhwc   = _seq_logical_to_nhwc(out_log) if out_log else (1, 1, emb_dim)

    t_final, act_type, clip_fp = ctx.consume_optional_passthrough_qdq(
        raw_out, t_tbl, out_nhwc, None, logical_shape_hint=out_log or (emb_dim,),
    )
    t_op_out, post_lut = ctx.split_rescaled_layout_output(t_tbl, t_final, act_type, clip_fp)
    lname              = node.name or f"gather_{len(ctx.layers)}"
    ctx.layers.append(LayerIR(
        name               = lname,
        op_type            = OpType.GATHER,
        inputs             = [t_tbl.name, t_idx.name] if dyn_idx else [t_tbl.name],
        output             = t_op_out.name,
        in_dtype           = t_tbl.dtype,
        in2_dtype          = DType.INT32,
        out_dtype          = t_op_out.dtype,
        quant_scheme       = t_op_out.quant_scheme,
        in_h               = t_tbl.shape_nhwc[0],
        in_w               = t_tbl.shape_nhwc[1],
        in_c               = emb_dim,
        out_h              = out_nhwc[0],
        out_w              = out_nhwc[1],
        out_c              = emb_dim,
        in_zp              = int(t_tbl.zero_point),
        out_zp             = int(t_op_out.zero_point),
        vocab_rows         = vocab_rows,
        gather_indices_i32 = const_nonuniform,
        in1_scale          = float(t_tbl.scale.reshape(-1)[0]),
        out_scale          = float(t_op_out.scale.reshape(-1)[0]),
    ))
    ctx.emit_trailing_rescale_lut(lname, t_op_out, post_lut)
    return True


def handle_slice_or_gather_node(ctx: OnnxFrontendContext, node: onnx.NodeProto) -> None:
    """Lower `Slice` or `Gather` into `OpType.GATHER` (embedding / dynamic / non-uniform) or `OpType.SLICE`."""
    op = node.op_type
    if op == "Gather" and _handle_gather_rows_node(ctx, node):
        return
    ctx.consumed_nodes.add(id(node))
    t_in             = ctx.ensure_row_major_tensor(ctx.tensors[ctx.alias_to_ir[node.input[0]]])
    in_h, in_w, in_c = t_in.shape_nhwc

    is_ncl_3d = (t_in.orig_nchw_shape is not None and t_in.logical_shape is not None and len(t_in.logical_shape) == 3)
    if is_ncl_3d:
        rank     = 3
        log_dims = [1, in_c, in_w]
    elif t_in.orig_nchw_shape is not None:
        rank     = 4
        log_dims = [1, in_c, in_h, in_w]
    else:
        in_log_s = t_in.logical_shape or t_in.shape_nhwc
        rank     = len(in_log_s)
        log_dims = [int(d) for d in in_log_s]

    drop_gather_axis: int | None = None
    if op == "Gather":
        if node.input[1] not in ctx.consts:
            raise ValueError(f"Gather '{node.name}' requires constant indices.")
        idx_arr  = np.asarray(ctx.consts[node.input[1]], dtype=np.int64)
        g_ax     = int(_get_attr(node, "axis", 0))
        nax_g    = g_ax + rank if g_ax < 0 else g_ax
        dim_g    = log_dims[nax_g]
        idx_flat = [int(v + dim_g if v < 0 else v) for v in idx_arr.reshape(-1)]
        if idx_arr.ndim == 0:
            drop_gather_axis = nax_g
        if len(idx_flat) == 1:
            starts_raw, ends_raw, axes_raw, steps_raw = [idx_flat[0]], [idx_flat[0] + 1], [nax_g], [1]
        elif len(idx_flat) > 1:
            step_g = idx_flat[1] - idx_flat[0]
            if step_g <= 0 or any((idx_flat[i] - idx_flat[i - 1]) != step_g for i in range(1, len(idx_flat))):
                raise ValueError(f"Non-uniform Gather indices {idx_flat} are unsupported on '{node.name}'.")
            starts_raw = [idx_flat[0]]
            ends_raw   = [idx_flat[-1] + 1]
            axes_raw   = [nax_g]
            steps_raw  = [step_g]
        else:
            raise ValueError(f"Empty Gather indices on '{node.name}'.")
    elif len(node.input) >= 3:
        starts_raw = [int(v) for v in ctx.consts[node.input[1]].reshape(-1)]
        ends_raw   = [int(v) for v in ctx.consts[node.input[2]].reshape(-1)]
        axes_raw   = (
            [int(v) for v in ctx.consts[node.input[3]].reshape(-1)]
            if len(node.input) > 3 and node.input[3] else list(range(len(starts_raw)))
        )
        steps_raw = (
            [int(v) for v in ctx.consts[node.input[4]].reshape(-1)]
            if len(node.input) > 4 and node.input[4] else [1] * len(starts_raw)
        )
    else:
        starts_raw = [int(v) for v in _get_attr(node, "starts", [])]
        ends_raw   = [int(v) for v in _get_attr(node, "ends", [])]
        axes_raw   = [int(v) for v in _get_attr(node, "axes", list(range(len(starts_raw))))]
        steps_raw  = [1] * len(starts_raw)

    s_map = {a: (0, log_dims[a], 1) for a in range(rank)}
    for st, en, ax, sp in zip(starts_raw, ends_raw, axes_raw, steps_raw):
        nax = ax + rank if ax < 0 else ax
        if sp <= 0:
            raise ValueError(f"Negative/zero Slice step {sp} is unsupported on '{node.name}'.")
        dim_len    = log_dims[nax]
        st_n       = st + dim_len if st < 0 else st
        en_n       = en + dim_len if en < 0 else en
        st_c       = max(0, min(st_n, dim_len))
        en_c       = max(0, min(en_n, dim_len))
        s_map[nax] = (st_c, en_c, sp)

    if is_ncl_3d:
        h0, h1, hs = 0, 1, 1
        c0, c1, cs = s_map[1]
        w0, w1, ws = s_map[2]
    elif t_in.orig_nchw_shape is not None:
        c0, c1, cs = s_map[1]
        h0, h1, hs = s_map[2]
        w0, w1, ws = s_map[3]
    elif rank == 2:
        if log_dims[0] == 1:
            h0, h1, hs = 0, 1, 1
            w0, w1, ws = 0, 1, 1
            c0, c1, cs = s_map[1]
        else:
            h0, h1, hs = 0, 1, 1
            w0, w1, ws = s_map[0]
            c0, c1, cs = s_map[1]
    elif rank == 3:
        h0, h1, hs = s_map[0]
        w0, w1, ws = s_map[1]
        c0, c1, cs = s_map[2]
    elif rank == 4 and log_dims[0] == 1 and s_map[0] == (0, 1, 1):
        h0, h1, hs = s_map[1]
        w0, w1, ws = s_map[2]
        c0, c1, cs = s_map[3]
    else:
        raise ValueError(f"Unsupported {op} rank={rank} on shape {log_dims} (node '{node.name}').")

    out_h        = max(0, (h1 - h0 + hs - 1) // hs)
    out_w        = max(0, (w1 - w0 + ws - 1) // ws)
    out_c        = max(0, (c1 - c0 + cs - 1) // cs)
    out_nhwc     = (out_h, out_w, out_c)
    orig_nchw    = (1, out_c, out_h, out_w) if (t_in.orig_nchw_shape is not None and drop_gather_axis is None) else None
    out_log_dims = [max(0, (s_map[a][1] - s_map[a][0] + s_map[a][2] - 1) // s_map[a][2]) for a in range(rank)]
    if drop_gather_axis is not None:
        out_log_dims.pop(drop_gather_axis)
    out_log_sl = tuple(out_log_dims) if out_log_dims else (1,)

    t_final, act_type, clip_fp = ctx.consume_optional_passthrough_qdq(
        node.output[0], t_in, out_nhwc, orig_nchw, logical_shape_hint=out_log_sl,
    )
    t_op_out, post_lut = ctx.split_rescaled_layout_output(t_in, t_final, act_type, clip_fp)
    lname              = node.name or f"slice_{len(ctx.layers)}"
    ctx.layers.append(LayerIR(
        name         = lname,
        op_type      = OpType.SLICE,
        inputs       = [t_in.name],
        output       = t_op_out.name,
        in_dtype     = t_in.dtype,
        out_dtype    = t_op_out.dtype,
        quant_scheme = t_op_out.quant_scheme,
        in_h         = in_h,
        in_w         = in_w,
        in_c         = in_c,
        out_h        = out_h,
        out_w        = out_w,
        out_c        = out_c,
        in_zp        = int(t_in.zero_point),
        out_zp       = int(t_op_out.zero_point),
        aux_offset   = c0,
        slice_starts = (h0, w0, c0),
        slice_steps  = (hs, ws, cs),
        in1_scale    = float(t_in.scale.reshape(-1)[0]),
        out_scale    = float(t_op_out.scale.reshape(-1)[0]),
    ))
    ctx.emit_trailing_rescale_lut(lname, t_op_out, post_lut)


def handle_split_node(ctx: OnnxFrontendContext, node: onnx.NodeProto) -> None:
    """Lower multi-output `Split` into per-output `OpType.SLICE` layers."""
    ctx.consumed_nodes.add(id(node))
    t_in             = ctx.ensure_row_major_tensor(ctx.tensors[ctx.alias_to_ir[node.input[0]]])
    in_h, in_w, in_c = t_in.shape_nhwc
    is_ncl_3d        = (t_in.orig_nchw_shape is not None and t_in.logical_shape is not None and len(t_in.logical_shape) == 3)
    in_log_sp        = (
        (1, in_c, in_w)
        if is_ncl_3d
        else (t_in.orig_nchw_shape if t_in.orig_nchw_shape is not None else (t_in.logical_shape or t_in.shape_nhwc))
    )
    rank_sp          = len(in_log_sp)
    axis_sp          = int(_get_attr(node, "axis", 0))
    nax_sp           = axis_sp + rank_sp if axis_sp < 0 else axis_sp
    dim_sp           = int(in_log_sp[nax_sp])
    out_names_sp     = [o for o in node.output if o]
    num_outs_sp      = len(out_names_sp)
    if len(node.input) > 1 and node.input[1] and node.input[1] in ctx.consts:
        split_sizes = [int(v) for v in ctx.consts[node.input[1]].reshape(-1)]
    elif _get_attr(node, "split", None) is not None:
        split_sizes = [int(v) for v in _get_attr(node, "split")]
    else:
        num_outputs_attr = int(_get_attr(node, "num_outputs", num_outs_sp))
        chunk_sp         = (dim_sp + num_outputs_attr - 1) // num_outputs_attr
        split_sizes      = [min(chunk_sp, max(0, dim_sp - i * chunk_sp)) for i in range(num_outs_sp)]

    cur_off = 0
    for idx_sp, (out_sp, sz_sp) in enumerate(zip(out_names_sp, split_sizes)):
        s_map         = {a: (0, int(in_log_sp[a])) for a in range(rank_sp)}
        s_map[nax_sp] = (cur_off, cur_off + sz_sp)
        cur_off      += sz_sp
        if is_ncl_3d:
            h0, h1 = 0, 1
            c0, c1 = s_map[1]
            w0, w1 = s_map[2]
        elif t_in.orig_nchw_shape is not None:
            c0, c1 = s_map[1]
            h0, h1 = s_map[2]
            w0, w1 = s_map[3]
        elif rank_sp == 2:
            h0, h1 = 0, 1
            w0, w1 = (0, 1) if in_log_sp[0] == 1 else s_map[0]
            c0, c1 = s_map[1]
        elif rank_sp == 3:
            h0, h1 = s_map[0]
            w0, w1 = s_map[1]
            c0, c1 = s_map[2]
        elif rank_sp == 4 and in_log_sp[0] == 1 and s_map[0] == (0, 1):
            h0, h1 = s_map[1]
            w0, w1 = s_map[2]
            c0, c1 = s_map[3]
        else:
            raise ValueError(f"Unsupported Split rank={rank_sp} axis={axis_sp} on '{node.name}'.")

        oh_s, ow_s, oc_s       = h1 - h0, w1 - w0, c1 - c0
        out_nhwc_s             = (oh_s, ow_s, oc_s)
        orig_nchw_s            = (1, oc_s, oh_s, ow_s) if t_in.orig_nchw_shape is not None else None
        out_log_s              = list(in_log_sp)
        out_log_s[nax_sp]      = sz_sp
        t_fin_s, act_s, clip_s = ctx.consume_optional_passthrough_qdq(
            out_sp, t_in, out_nhwc_s, orig_nchw_s, logical_shape_hint=tuple(out_log_s),
        )
        t_op_s, post_lut_s = ctx.split_rescaled_layout_output(t_in, t_fin_s, act_s, clip_s)
        lname_s            = f"{node.name or 'split'}_{idx_sp}"
        ctx.layers.append(LayerIR(
            name         = lname_s,
            op_type      = OpType.SLICE,
            inputs       = [t_in.name],
            output       = t_op_s.name,
            in_dtype     = t_in.dtype,
            out_dtype    = t_op_s.dtype,
            quant_scheme = t_op_s.quant_scheme,
            in_h         = in_h,
            in_w         = in_w,
            in_c         = in_c,
            out_h        = oh_s,
            out_w        = ow_s,
            out_c        = oc_s,
            in_zp        = int(t_in.zero_point),
            out_zp       = int(t_op_s.zero_point),
            aux_offset   = c0,
            slice_starts = (h0, w0, c0),
            slice_steps  = (1, 1, 1),
            in1_scale    = float(t_in.scale.reshape(-1)[0]),
            out_scale    = float(t_op_s.scale.reshape(-1)[0]),
        ))
        ctx.emit_trailing_rescale_lut(lname_s, t_op_s, post_lut_s)


def handle_pad_node(ctx: OnnxFrontendContext, node: onnx.NodeProto) -> None:
    """Lower constant `Pad` into `OpType.PAD`."""
    ctx.consumed_nodes.add(id(node))
    mode_attr = _get_attr(node, "mode", "constant")
    if isinstance(mode_attr, bytes):
        mode_attr = mode_attr.decode("utf-8")
    mode_str = str(mode_attr).lower()
    if mode_str == "constant":
        pad_mode = PAD_MODE_CONSTANT
    elif mode_str == "edge":
        pad_mode = PAD_MODE_EDGE
    elif mode_str == "reflect":
        pad_mode = PAD_MODE_REFLECT
    else:
        raise ValueError(f"Unsupported Pad mode '{mode_attr}' on '{node.name}'.")

    t_in             = ctx.ensure_row_major_tensor(ctx.tensors[ctx.alias_to_ir[node.input[0]]])
    in_h, in_w, in_c = t_in.shape_nhwc
    in_sc            = float(t_in.scale.reshape(-1)[0])
    in_zp            = int(t_in.zero_point)
    is_ncl_3d = (t_in.orig_nchw_shape is not None and t_in.logical_shape is not None and len(t_in.logical_shape) == 3)
    in_log_p  = (
        (1, in_c, in_w)
        if is_ncl_3d
        else (t_in.orig_nchw_shape if t_in.orig_nchw_shape is not None else (t_in.logical_shape or t_in.shape_nhwc))
    )
    rank      = len(in_log_p)

    if len(node.input) >= 2 and node.input[1]:
        pads_raw = [int(v) for v in ctx.consts[node.input[1]].reshape(-1)]
    else:
        pads_raw = [int(v) for v in _get_attr(node, "pads", [0] * (2 * rank))]

    if len(node.input) >= 4 and node.input[3]:
        axes_p    = [int(v) for v in ctx.consts[node.input[3]].reshape(-1)]
        full_pads = [0] * (2 * rank)
        for idx_a, ax in enumerate(axes_p):
            nax                   = ax + rank if ax < 0 else ax
            full_pads[nax]        = pads_raw[idx_a]
            full_pads[rank + nax] = pads_raw[len(axes_p) + idx_a]
        pads_raw = full_pads

    if is_ncl_3d:
        pad_c0, pad_w0 = pads_raw[1], pads_raw[2]
        pad_c1, pad_w1 = pads_raw[4], pads_raw[5]
        pad_h0 = pad_h1 = 0
    elif t_in.orig_nchw_shape is not None:
        pad_c0, pad_h0, pad_w0 = pads_raw[1], pads_raw[2], pads_raw[3]
        pad_c1, pad_h1, pad_w1 = pads_raw[5], pads_raw[6], pads_raw[7]
    elif rank == 2:
        pad_c0, pad_c1                 = pads_raw[1], pads_raw[3]
        pad_h0 = pad_w0 = pad_h1 = pad_w1 = 0
    elif rank == 3:
        pad_h0, pad_w0, pad_c0 = pads_raw[0], pads_raw[1], pads_raw[2]
        pad_h1, pad_w1, pad_c1 = pads_raw[3], pads_raw[4], pads_raw[5]
    elif rank == 4 and in_log_p[0] == 1 and pads_raw[0] == 0 and pads_raw[4] == 0:
        pad_h0, pad_w0, pad_c0 = pads_raw[1], pads_raw[2], pads_raw[3]
        pad_h1, pad_w1, pad_c1 = pads_raw[5], pads_raw[6], pads_raw[7]
    else:
        raise ValueError(f"Unsupported Pad rank={rank} pads={pads_raw} on '{node.name}'.")

    pad_byte = in_zp & 0xFF
    if len(node.input) >= 3 and node.input[2]:
        cval_name = node.input[2]
        cval_arr  = ctx.consts.get(cval_name)
        if cval_arr is not None and not np.issubdtype(cval_arr.dtype, np.floating):
            pad_byte = int(cval_arr.reshape(-1)[0]) & 0xFF
        elif ctx.is_const_expr(cval_name):
            fp_pad     = float(ctx.eval_const_fp(cval_name).reshape(-1)[0])
            qmin, qmax = t_in.dtype.qmin_qmax
            q_pad      = int(np.clip(np.rint(fp_pad / in_sc) + in_zp, qmin, qmax))
            pad_byte   = q_pad & 0xFF

    out_h     = in_h + pad_h0 + pad_h1
    out_w     = in_w + pad_w0 + pad_w1
    out_c     = in_c + pad_c0 + pad_c1
    out_nhwc  = (out_h, out_w, out_c)
    orig_nchw = (1, out_c, out_h, out_w) if t_in.orig_nchw_shape is not None else None
    out_log_p = (
        (1, out_c, out_w)
        if is_ncl_3d
        else (
            orig_nchw
            if orig_nchw is not None
            else tuple(int(in_log_p[i]) + pads_raw[i] + pads_raw[rank + i] for i in range(rank))
        )
    )

    t_final, act_type, clip_fp = ctx.consume_optional_passthrough_qdq(
        node.output[0], t_in, out_nhwc, orig_nchw, logical_shape_hint=out_log_p,
    )
    t_op_out, post_lut = ctx.split_rescaled_layout_output(t_in, t_final, act_type, clip_fp)
    lname              = node.name or f"pad_{len(ctx.layers)}"
    ctx.layers.append(LayerIR(
        name         = lname,
        op_type      = OpType.PAD,
        inputs       = [t_in.name],
        output       = t_op_out.name,
        in_dtype     = t_in.dtype,
        out_dtype    = t_op_out.dtype,
        quant_scheme = t_op_out.quant_scheme,
        in_h         = in_h,
        in_w         = in_w,
        in_c         = in_c,
        out_h        = out_h,
        out_w        = out_w,
        out_c        = out_c,
        pads         = (pad_h0, pad_w0, pad_h1, pad_w1),
        pad_channels = (pad_c0, pad_c1),
        aux_offset   = pad_c0,
        pad_value    = pad_byte,
        pad_mode     = pad_mode,
        in_zp        = in_zp,
        out_zp       = int(t_op_out.zero_point),
        in1_scale    = in_sc,
        out_scale    = float(t_op_out.scale.reshape(-1)[0]),
    ))
    ctx.emit_trailing_rescale_lut(lname, t_op_out, post_lut)


def handle_resize_node(ctx: OnnxFrontendContext, node: onnx.NodeProto) -> None:
    """Lower `Resize` / `Upsample` (`nearest` integer-scale -> `RESIZE_NEAREST`; `linear`/non-int -> `RESIZE_BILINEAR`)."""
    op = node.op_type
    ctx.consumed_nodes.add(id(node))
    mode_attr = _get_attr(node, "mode", "nearest")
    if isinstance(mode_attr, bytes):
        mode_attr = mode_attr.decode("utf-8")
    mode_str = str(mode_attr).lower()
    if mode_str not in ("nearest", "linear", "bilinear"):
        raise ValueError(f"Resize '{node.name}' mode='{mode_attr}' unsupported.")

    ctm_attr = _get_attr(node, "coordinate_transformation_mode", "half_pixel")
    if isinstance(ctm_attr, bytes):
        ctm_attr = ctm_attr.decode("utf-8")
    ctm_str = str(ctm_attr).lower()
    if ctm_str == "align_corners":
        coord_mode = RESIZE_COORD_ALIGN_CORNERS
    elif ctm_str == "asymmetric":
        coord_mode = RESIZE_COORD_ASYMMETRIC
    else:
        coord_mode = RESIZE_COORD_HALF_PIXEL

    t_in_raw         = ctx.ensure_row_major_tensor(ctx.tensors[ctx.alias_to_ir[node.input[0]]])
    t_in, is_1d      = _ensure_ncl_as_nhwc(ctx, t_in_raw)
    in_h, in_w, in_c = t_in.shape_nhwc

    out_h = out_w = 0
    if op == "Upsample":
        sc_arr = ctx.consts.get(node.input[1]) if len(node.input) > 1 else np.asarray(_get_attr(node, "scales", [1, 1, 1, 1]))
        sc_f   = [float(v) for v in np.asarray(sc_arr).reshape(-1)]
        sc_h   = 1.0 if len(sc_f) == 3 else sc_f[-2]
        sc_w   = sc_f[-1]
        out_h  = max(1, int(round(in_h * sc_h))) if len(sc_f) != 3 else in_h
        out_w  = max(1, int(round(in_w * sc_w)))
    else:
        if len(node.input) >= 4 and node.input[3] and node.input[3] in ctx.consts:
            sz_arr = [int(v) for v in ctx.consts[node.input[3]].reshape(-1)]
            out_h  = in_h if len(sz_arr) == 3 else int(sz_arr[-2])
            out_w  = int(sz_arr[-1])
        elif len(node.input) >= 3 and node.input[2] and node.input[2] in ctx.consts:
            sc_arr = [float(v) for v in ctx.consts[node.input[2]].reshape(-1)]
            if len(sc_arr) == 3:
                out_h = in_h
                out_w = max(1, int(round(in_w * sc_arr[-1])))
            elif len(sc_arr) >= 2:
                out_h = max(1, int(round(in_h * sc_arr[-2])))
                out_w = max(1, int(round(in_w * sc_arr[-1])))
        elif len(node.input) == 2 and node.input[1] in ctx.consts:
            sc_arr = [float(v) for v in ctx.consts[node.input[1]].reshape(-1)]
            if len(sc_arr) == 3:
                out_h = in_h
                out_w = max(1, int(round(in_w * sc_arr[-1])))
            else:
                out_h = max(1, int(round(in_h * sc_arr[-2])))
                out_w = max(1, int(round(in_w * sc_arr[-1])))

    if out_h <= 0 or out_w <= 0:
        raise ValueError(f"Invalid Resize target dims ({out_h}, {out_w}) on '{node.name}'.")

    out_nhwc     = (out_h, out_w, in_c)
    out_log_hint = (1, in_c, out_w) if is_1d else (1, in_c, out_h, out_w)
    is_int_nearest = (
        mode_str == "nearest" and
        out_h >= in_h and out_w >= in_w and
        (out_h % in_h) == 0 and (out_w % in_w) == 0
    )

    if is_int_nearest:
        sh, sw = out_h // in_h, out_w // in_w
        t_final, act_type, clip_fp = ctx.consume_optional_passthrough_qdq(
            node.output[0], t_in, out_nhwc, (1, in_c, out_h, out_w), logical_shape_hint=out_log_hint,
        )
        t_op_out, post_lut = ctx.split_rescaled_layout_output(t_in, t_final, act_type, clip_fp)
        lname              = node.name or f"resize_{len(ctx.layers)}"
        ctx.layers.append(LayerIR(
            name          = lname,
            op_type       = OpType.RESIZE_NEAREST,
            inputs        = [t_in.name],
            output        = t_op_out.name,
            in_dtype      = t_in.dtype,
            out_dtype     = t_op_out.dtype,
            quant_scheme  = t_op_out.quant_scheme,
            in_h          = in_h,
            in_w          = in_w,
            in_c          = in_c,
            out_h         = out_h,
            out_w         = out_w,
            out_c         = in_c,
            resize_scales = (sh, sw),
            in_zp         = int(t_in.zero_point),
            out_zp        = int(t_op_out.zero_point),
            in1_scale     = float(t_in.scale.reshape(-1)[0]),
            out_scale     = float(t_op_out.scale.reshape(-1)[0]),
        ))
        ctx.emit_trailing_rescale_lut(lname, t_op_out, post_lut)
        return

    # Bilinear (`mode="linear"`/`"bilinear"`) or non-integer-scale `nearest` -> `OpType.RESIZE_BILINEAR`.
    t_out, act_type, clip_fp = ctx.consume_optional_passthrough_qdq(
        node.output[0], t_in, out_nhwc, (1, in_c, out_h, out_w), logical_shape_hint=out_log_hint,
    )
    out_sc     = float(t_out.scale.reshape(-1)[0])
    out_zp     = int(t_out.zero_point)
    cmin, cmax = _compute_clamp_bounds_for_dtype(t_out.dtype, act_type, out_sc, out_zp, clip_fp)
    rmode      = (RESIZE_MODE_BILINEAR | coord_mode) if mode_str in ("linear", "bilinear") else coord_mode
    ctx.layers.append(LayerIR(
        name         = node.name or f"resize_bilinear_{len(ctx.layers)}",
        op_type      = OpType.RESIZE_BILINEAR,
        inputs       = [t_in.name],
        output       = t_out.name,
        act_type     = act_type,
        in_dtype     = t_in.dtype,
        out_dtype    = t_out.dtype,
        quant_scheme = t_out.quant_scheme,
        in_h         = in_h,
        in_w         = in_w,
        in_c         = in_c,
        out_h        = out_h,
        out_w        = out_w,
        out_c        = in_c,
        in_zp        = int(t_in.zero_point),
        out_zp       = out_zp,
        clamp_min    = cmin,
        clamp_max    = cmax,
        resize_mode  = rmode,
        in1_scale    = float(t_in.scale.reshape(-1)[0]),
        out_scale    = out_sc,
    ))


def handle_depth_to_space_node(ctx: OnnxFrontendContext, node: onnx.NodeProto) -> None:
    """Lower `DepthToSpace` (`DCR` / `CRD`) and `SpaceToDepth` into `OpType.DEPTH_TO_SPACE`."""
    op = node.op_type
    ctx.consumed_nodes.add(id(node))
    t_in             = ctx.ensure_row_major_tensor(ctx.tensors[ctx.alias_to_ir[node.input[0]]])
    in_h, in_w, in_c = t_in.shape_nhwc
    bs               = int(_get_attr(node, "blocksize", 1))
    if bs <= 0:
        raise ValueError(f"{op} '{node.name}' invalid blocksize={bs}.")

    if op == "SpaceToDepth":
        if (in_h % bs) != 0 or (in_w % bs) != 0:
            raise ValueError(f"SpaceToDepth '{node.name}' spatial ({in_h}, {in_w}) not divisible by {bs}.")
        out_h, out_w, out_c = in_h // bs, in_w // bs, in_c * bs * bs
        d2s_flags = D2S_FLAG_S2D
    else:
        if (in_c % (bs * bs)) != 0:
            raise ValueError(f"DepthToSpace '{node.name}' in_c={in_c} not divisible by {bs*bs}.")
        out_h, out_w, out_c = in_h * bs, in_w * bs, in_c // (bs * bs)
        mode_attr = _get_attr(node, "mode", "DCR")
        if isinstance(mode_attr, bytes):
            mode_attr = mode_attr.decode("utf-8")
        d2s_flags = D2S_FLAG_CRD if str(mode_attr).upper() == "CRD" else 0

    out_nhwc  = (out_h, out_w, out_c)
    orig_nchw = (1, out_c, out_h, out_w) if t_in.orig_nchw_shape is not None else None
    t_final, act_type, clip_fp = ctx.consume_optional_passthrough_qdq(
        node.output[0], t_in, out_nhwc, orig_nchw, logical_shape_hint=orig_nchw or (1, out_h, out_w, out_c),
    )
    t_op_out, post_lut = ctx.split_rescaled_layout_output(t_in, t_final, act_type, clip_fp)
    lname              = node.name or f"d2s_{len(ctx.layers)}"
    ctx.layers.append(LayerIR(
        name         = lname,
        op_type      = OpType.DEPTH_TO_SPACE,
        inputs       = [t_in.name],
        output       = t_op_out.name,
        in_dtype     = t_in.dtype,
        out_dtype    = t_op_out.dtype,
        quant_scheme = t_op_out.quant_scheme,
        in_h         = in_h,
        in_w         = in_w,
        in_c         = in_c,
        out_h        = out_h,
        out_w        = out_w,
        out_c        = out_c,
        group        = bs,
        aux_offset   = d2s_flags,
        in_zp        = int(t_in.zero_point),
        out_zp       = int(t_op_out.zero_point),
        in1_scale    = float(t_in.scale.reshape(-1)[0]),
        out_scale    = float(t_op_out.scale.reshape(-1)[0]),
    ))
    ctx.emit_trailing_rescale_lut(lname, t_op_out, post_lut)


def handle_expand_or_tile_node(ctx: OnnxFrontendContext, node: onnx.NodeProto) -> None:
    """Lower `Expand` / `Tile` into `FLATTEN_RESHAPE` + `CONCAT` replications."""
    op = node.op_type
    ctx.consumed_nodes.add(id(node))
    t_in             = ctx.ensure_row_major_tensor(ctx.tensors[ctx.alias_to_ir[node.input[0]]])
    in_h, in_w, in_c = t_in.shape_nhwc
    is_ncl_3d        = (t_in.orig_nchw_shape is not None and t_in.logical_shape is not None and len(t_in.logical_shape) == 3)
    in_log           = (
        (1, in_c, in_w) if is_ncl_3d
        else (t_in.orig_nchw_shape if t_in.orig_nchw_shape is not None else (t_in.logical_shape or t_in.shape_nhwc))
    )

    if op == "Expand":
        if node.input[1] not in ctx.consts:
            raise ValueError(f"Expand '{node.name}' requires constant shape.")
        req_sh   = tuple(int(v) for v in ctx.consts[node.input[1]].reshape(-1))
        out_log  = tuple(int(d) for d in np.broadcast_shapes(in_log, req_sh))
        pad_len  = len(out_log) - len(in_log)
        in_pad   = (1,) * pad_len + tuple(int(d) for d in in_log)
        repeats  = [out_log[i] // in_pad[i] if in_pad[i] == 1 else 1 for i in range(len(out_log))]
        if any(in_pad[i] != out_log[i] and in_pad[i] != 1 for i in range(len(out_log))):
            raise ValueError(f"Incompatible Expand shapes {in_log} vs {req_sh} on '{node.name}'.")
    else:
        if node.input[1] not in ctx.consts:
            raise ValueError(f"Tile '{node.name}' requires constant repeats.")
        repeats  = [int(v) for v in ctx.consts[node.input[1]].reshape(-1)]
        if len(repeats) != len(in_log):
            raise ValueError(f"Tile '{node.name}' repeats len={len(repeats)} != rank={len(in_log)}.")
        out_log  = tuple(int(in_log[i]) * repeats[i] for i in range(len(in_log)))

    if t_in.orig_nchw_shape is not None and not is_ncl_3d:
        if len(out_log) != 4 or out_log[0] != 1:
            raise ValueError(f"{op} '{node.name}' NCHW output shape {out_log} unsupported.")
        out_nhwc  = (int(out_log[2]), int(out_log[3]), int(out_log[1]))
        orig_nchw = (1, out_nhwc[2], out_nhwc[0], out_nhwc[1])
        ax_map    = {1: 2, 2: 0, 3: 1}
        rep_pairs = [(ax_map[i], repeats[i]) for i in (1, 2, 3) if repeats[i] > 1]
    elif is_ncl_3d:
        if len(out_log) != 3 or out_log[0] != 1:
            raise ValueError(f"{op} '{node.name}' NCL output shape {out_log} unsupported.")
        out_nhwc  = (1, int(out_log[2]), int(out_log[1]))
        orig_nchw = (1, out_nhwc[2], 1, out_nhwc[1])
        ax_map    = {1: 2, 2: 1}
        rep_pairs = [(ax_map[i], repeats[i]) for i in (1, 2) if repeats[i] > 1]
    else:
        out_nhwc  = _seq_logical_to_nhwc(out_log)
        orig_nchw = None
        rk        = len(out_log)
        if rk == 1:
            rep_pairs = [(2, repeats[0])] if repeats[0] > 1 else []
        elif rk == 2:
            if out_log[0] == 1:
                rep_pairs = [(2, repeats[1])] if repeats[1] > 1 else []
            else:
                rep_pairs = [(ax, repeats[i]) for i, ax in ((0, 1), (1, 2)) if repeats[i] > 1]
        elif rk == 3:
            rep_pairs = [(i, repeats[i]) for i in (0, 1, 2) if repeats[i] > 1]
        elif rk == 4 and out_log[0] == 1:
            rep_pairs = [(i - 1, repeats[i]) for i in (1, 2, 3) if repeats[i] > 1]
        else:
            raise ValueError(f"Unsupported {op} rank={rk} shape={out_log} on '{node.name}'.")

    t_final, act_type, clip_fp = ctx.consume_optional_passthrough_qdq(
        node.output[0], t_in, out_nhwc, orig_nchw, logical_shape_hint=out_log,
    )
    t_op_out, post_lut = ctx.split_rescaled_layout_output(t_in, t_final, act_type, clip_fp)

    if not rep_pairs:
        lname = node.name or f"{op.lower()}_alias_{len(ctx.layers)}"
        ctx.layers.append(LayerIR(
            name=lname, op_type=OpType.FLATTEN_RESHAPE, inputs=[t_in.name], output=t_op_out.name,
            in_dtype=t_in.dtype, out_dtype=t_op_out.dtype, quant_scheme=t_op_out.quant_scheme,
            in_h=in_h, in_w=in_w, in_c=in_c, out_h=out_nhwc[0], out_w=out_nhwc[1], out_c=out_nhwc[2],
            in_zp=int(t_in.zero_point), out_zp=int(t_op_out.zero_point),
            in1_scale=float(t_in.scale.reshape(-1)[0]), out_scale=float(t_op_out.scale.reshape(-1)[0]),
        ))
        ctx.emit_trailing_rescale_lut(lname, t_op_out, post_lut)
        return

    t_cur = t_in
    cur_dims = list(t_cur.shape_nhwc)
    for step_idx, (nhwc_ax, rep) in enumerate(rep_pairs):
        is_last = (step_idx == len(rep_pairs) - 1)
        next_dims = list(cur_dims)
        next_dims[nhwc_ax] *= rep
        if is_last:
            step_out_name = t_op_out.name
        else:
            step_out_name = f"{t_op_out.name}__{op.lower()}_{step_idx}_{len(ctx.tensors)}"
            ctx.tensors[step_out_name] = TensorIR(
                name=step_out_name, shape_nhwc=(next_dims[0], next_dims[1], next_dims[2]),
                dtype=t_cur.dtype, quant_scheme=t_cur.quant_scheme, scale=t_cur.scale.copy(),
                zero_point=int(t_cur.zero_point),
            )
        ch_step = cur_dims[nhwc_ax]
        for b_i in range(rep):
            ctx.layers.append(LayerIR(
                name         = f"{node.name or op.lower()}_s{step_idx}_b{b_i}",
                op_type      = OpType.CONCAT,
                inputs       = [t_cur.name],
                output       = step_out_name,
                in_dtype     = t_cur.dtype,
                out_dtype    = t_cur.dtype,
                quant_scheme = t_cur.quant_scheme,
                in_h         = cur_dims[0],
                in_w         = cur_dims[1],
                in_c         = cur_dims[2],
                out_h        = next_dims[0],
                out_w        = next_dims[1],
                out_c        = next_dims[2],
                in_zp        = int(t_cur.zero_point),
                out_zp       = int(t_cur.zero_point),
                concat_axis  = nhwc_ax,
                aux_offset   = b_i * ch_step,
                in1_scale    = float(t_cur.scale.reshape(-1)[0]),
                out_scale    = float(t_cur.scale.reshape(-1)[0]),
            ))
        if not is_last:
            t_cur    = ctx.tensors[step_out_name]
            cur_dims = next_dims

    ctx.emit_trailing_rescale_lut(node.name or op.lower(), t_op_out, post_lut)
