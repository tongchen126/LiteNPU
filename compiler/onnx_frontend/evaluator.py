#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Reference NHWC IR evaluator (`evaluate_graph_ir`) for Unit U1 bit-exact verification."""

import numpy as np

from litenpu.common import (
    D2S_FLAG_CRD,
    D2S_FLAG_S2D,
    PAD_MODE_EDGE,
    PAD_MODE_REFLECT,
    TRANSPOSE_SUBOP_MAT2D,
    TRANSPOSE_SUBOP_SWAP_MID,
    ActType,
    DType,
    OpType,
    compute_norm_epilogue_params,
    compute_softmax_lut_quantized,
    eval_layernorm_rows_from_params,
    eval_rmsnorm_rows_from_params,
    eval_w4_gemm_from_params,
    eval_w4_group_gemm_from_params,
    quantize_multiplier,
    requantize_int32,
)
from litenpu.compiler.ir import GraphIR, TensorIR
from litenpu.compiler.onnx_frontend.utils import (
    _np_dtype_for,
    dequantize_output,
    eval_depth_to_space,
    eval_groupnorm_integer,
    eval_prelu_integer,
    eval_reduce_integer,
    eval_resize_bilinear_q16,
    eval_where_bytes,
    quantize_input_nchw_to_nhwc,
)


# Reference NHWC IR Evaluator ----------------------------------------------------------------------

def _im2col_nhwc_ref(
    x_nhwc: np.ndarray,
    kh: int,
    kw: int,
    sh: int,
    sw: int,
    pads: tuple[int, int, int, int],
    pad_val: int,
    dilations: tuple[int, int] = (1, 1),
) -> np.ndarray:
    """Reference NHWC im2col producing `[out_h * out_w, kh * kw * c]` in `[kh, kw, ic]` order."""
    in_h, in_w, in_c           = x_nhwc.shape
    pad_t, pad_l, pad_b, pad_r = pads
    dh, dw                     = dilations
    eff_kh                     = dh * (kh - 1) + 1
    eff_kw                     = dw * (kw - 1) + 1
    out_h                      = (in_h + pad_t + pad_b - eff_kh) // sh + 1
    out_w                      = (in_w + pad_l + pad_r - eff_kw) // sw + 1

    if pad_t or pad_l or pad_b or pad_r:
        x_pad = np.pad(
            x_nhwc,
            ((pad_t, pad_b), (pad_l, pad_r), (0, 0)),
            mode            = "constant",
            constant_values = x_nhwc.dtype.type(pad_val),
        )
    else:
        x_pad = x_nhwc

    s_h, s_w, s_c = x_pad.strides
    patches = np.lib.stride_tricks.as_strided(
        x_pad,
        shape   = (out_h, out_w, kh, kw, in_c),
        strides = (s_h * sh, s_w * sw, s_h * dh, s_w * dw, s_c),
    )
    return np.ascontiguousarray(patches).reshape(out_h * out_w, kh * kw * in_c)


def _eval_linear_hw_exact(
    x_mat: np.ndarray,
    in_dtype: DType,
    w_bytes_i8: np.ndarray,
    w_dtype: DType,
    w_zp_s8: np.ndarray | None,
    eff_bias_i32: np.ndarray,
    mult_i32: np.ndarray,
    rshift_u8: np.ndarray,
    out_dtype: DType,
    out_zp: int,
    clamp_min: int,
    clamp_max: int,
) -> np.ndarray:
    """Exact hardware integer dot-product + D1 `row_sum_x` + `RequantEpilogue` reference."""
    x_s8 = (x_mat.view(np.uint8).astype(np.int32) - 128) if in_dtype == DType.UINT8 else x_mat.astype(np.int32)
    w_s8 = (w_bytes_i8.view(np.uint8).astype(np.int32) - 128) if w_dtype == DType.UINT8 else w_bytes_i8.astype(np.int32)
    acc  = (x_s8 @ w_s8.T).astype(np.int32)
    if w_zp_s8 is not None and np.any(w_zp_s8 != 0):
        row_sum = x_s8.sum(axis=1, keepdims=True).astype(np.int32)
        acc     = (acc - row_sum * w_zp_s8.astype(np.int32)[None, :]).astype(np.int32)
    return requantize_int32(
        acc_i32            = acc,
        effective_bias_i32 = eff_bias_i32[None, :],
        mult_i32           = mult_i32[None, :],
        total_rshift_u8    = rshift_u8[None, :],
        zp_out             = out_zp,
        clamp_min          = clamp_min,
        clamp_max          = clamp_max,
        out_dtype          = _np_dtype_for(out_dtype),
    )


def _eval_w4_or_w8_slice(
    x_2d: np.ndarray,
    layer,
    sl: slice,
    eff_b_all: np.ndarray,
    mult_all: np.ndarray,
    rsh_all: np.ndarray,
    pre_dt: DType,
    out_np_dt: np.dtype,
) -> np.ndarray:
    """Evaluate one `(M, K) @ (N_slice, K)^T` group for 4-bit or 8-bit linear/conv layers."""
    if layer.w_dtype in (DType.INT4, DType.UINT4):
        w_sl = layer.weights_nhwc_i8[sl].astype(np.uint8 if layer.w_dtype == DType.UINT4 else np.int8)
        if layer.group_size > 0:
            yg = eval_w4_group_gemm_from_params(
                x_mk         = x_2d,
                w_nk         = w_sl,
                eff_bias_i32 = eff_b_all[sl],
                mult_i32     = mult_all[sl],
                rshift_u8    = rsh_all[sl],
                g_mult_u16   = layer.g_mult_u16[sl],
                g_wzp_s8     = layer.g_wzp_s8[sl] if layer.g_wzp_s8 is not None else None,
                group_size   = layer.group_size,
                out_zp       = layer.out_zp,
                clamp_min    = layer.clamp_min,
                clamp_max    = layer.clamp_max,
                in_dtype     = layer.in_dtype,
                w_dtype      = layer.w_dtype,
                out_dtype    = pre_dt,
                lut_bytes    = layer.lut_bytes if layer.fused_lut else None,
            )
        else:
            yg = eval_w4_gemm_from_params(
                x_mk         = x_2d,
                w_nk         = w_sl,
                eff_bias_i32 = eff_b_all[sl],
                mult_i32     = mult_all[sl],
                rshift_u8    = rsh_all[sl],
                out_zp       = layer.out_zp,
                clamp_min    = layer.clamp_min,
                clamp_max    = layer.clamp_max,
                in_dtype     = layer.in_dtype,
                w_dtype      = layer.w_dtype,
                out_dtype    = pre_dt,
                wzp_s8       = layer.w_zp_s8[sl] if layer.w_zp_s8 is not None else 0,
                lut_bytes    = layer.lut_bytes if layer.fused_lut else None,
            )
        return yg.view(out_np_dt)

    yg = _eval_linear_hw_exact(
        x_2d,
        layer.in_dtype,
        layer.weights_nhwc_i8[sl],
        layer.w_dtype,
        layer.w_zp_s8[sl] if layer.w_zp_s8 is not None else None,
        eff_b_all[sl],
        mult_all[sl],
        rsh_all[sl],
        pre_dt,
        layer.out_zp,
        layer.clamp_min,
        layer.clamp_max,
    )
    if layer.fused_lut and layer.lut_bytes is not None:
        lut_arr = np.frombuffer(layer.lut_bytes, dtype=np.uint8)
        yg      = lut_arr[yg.view(np.uint8)].view(out_np_dt)
    return yg.view(out_np_dt)


def _format_ir_output(
    q_final: np.ndarray,
    t_out: TensorIR,
    out_shape: tuple[int, ...],
    out_is_float: bool,
) -> np.ndarray:
    """De-transpose / dequantize a single `TensorIR` output to its ONNX shape."""
    out_is_ncl_3d  = len(out_shape) == 3 and t_out.orig_nchw_shape is not None
    out_is_nchw_4d = len(out_shape) == 4 and t_out.orig_nchw_shape is not None
    if out_is_float:
        fp_final = dequantize_output(
            q_final, float(t_out.scale.reshape(-1)[0]), int(t_out.zero_point),
        )
        if out_is_nchw_4d:
            return fp_final.transpose(2, 0, 1)[None, ...]
        if out_is_ncl_3d:
            return np.ascontiguousarray(fp_final.transpose(0, 2, 1))
        return fp_final.reshape(out_shape)
    if out_is_nchw_4d and q_final.ndim == 3:
        return np.ascontiguousarray(q_final.transpose(2, 0, 1)[None, ...])
    if out_is_ncl_3d and q_final.ndim == 3:
        return np.ascontiguousarray(q_final.transpose(0, 2, 1))
    return q_final.reshape(out_shape)


def _evaluate_graph_ir_env(
    graph_ir: GraphIR,
    raw_inputs: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """Execute `GraphIR` over named inputs and return the full tensor environment."""
    env: dict[str, np.ndarray] = {}
    in_b_names = graph_ir.input_binding_names
    for idx, in_name in enumerate(graph_ir.input_names):
        if in_name in raw_inputs:
            in_val = raw_inputs[in_name]
        elif idx < len(in_b_names) and in_b_names[idx] in raw_inputs:
            in_val = raw_inputs[in_b_names[idx]]
        else:
            raise KeyError(f"Missing required graph input '{in_name}'.")
        t_in       = graph_ir.tensors[in_name]
        if isinstance(graph_ir.input_onnx_shapes, dict):
            in_shape = graph_ir.input_onnx_shapes.get(in_name, t_in.logical_shape or t_in.shape_nhwc)
        elif idx < len(graph_ir.input_onnx_shapes):
            in_shape = graph_ir.input_onnx_shapes[idx]
        else:
            in_shape = t_in.logical_shape or t_in.shape_nhwc
        is_ncl_3d  = (t_in.orig_nchw_shape is not None and len(in_shape) == 3)
        is_nchw_4d = (t_in.orig_nchw_shape is not None and not is_ncl_3d)
        q_in       = quantize_input_nchw_to_nhwc(
            in_val,
            float(t_in.scale.reshape(-1)[0]),
            int(t_in.zero_point),
            t_in.dtype,
            nchw   = is_nchw_4d,
            ncl_3d = is_ncl_3d,
        ).reshape(t_in.shape_nhwc)
        env[in_name] = q_in

    for layer in graph_ir.layers:
        x         = env[layer.inputs[0]]
        out_np_dt = _np_dtype_for(layer.out_dtype)

        if layer.op_type in (OpType.CONV2D, OpType.DEPTHWISE_CONV2D):
            kh, kw    = layer.kernel_shape
            sh, sw    = layer.strides
            groups    = layer.in_c if layer.op_type == OpType.DEPTHWISE_CONV2D else max(1, int(layer.group))
            c_in_g    = layer.in_c // groups
            c_out_g   = layer.out_c // groups
            pre_dt    = layer.pre_lut_dtype if (layer.fused_lut and layer.pre_lut_dtype is not None) else layer.out_dtype
            eff_b_all = np.broadcast_to(layer.effective_bias_i32, (layer.out_c,))
            mult_all  = np.broadcast_to(layer.mult_i32, (layer.out_c,))
            rsh_all   = np.broadcast_to(layer.rshift_u8, (layer.out_c,))
            y_groups  = []
            for g in range(groups):
                xg   = x[:, :, g * c_in_g:(g + 1) * c_in_g]
                cols = _im2col_nhwc_ref(xg, kh, kw, sh, sw, layer.pads, layer.in_zp, layer.dilations)
                sl   = slice(g * c_out_g, (g + 1) * c_out_g)
                y_groups.append(_eval_w4_or_w8_slice(cols, layer, sl, eff_b_all, mult_all, rsh_all, pre_dt, out_np_dt))
            y_2d = np.concatenate(y_groups, axis=1) if groups > 1 else y_groups[0]
            env[layer.output] = y_2d.reshape(layer.out_h, layer.out_w, layer.out_c)

        elif layer.op_type == OpType.CONV_TRANSPOSE2D:
            kh, kw             = layer.kernel_shape
            sh, sw             = layer.strides
            dh, dw             = layer.dilations
            pad_t, pad_l, _, _ = layer.pads
            groups             = max(1, int(layer.group))
            c_in_g             = layer.in_c // groups
            c_out_g            = layer.out_c // groups
            k_per_oc           = kh * kw * c_in_g
            pre_dt             = layer.pre_lut_dtype if (layer.fused_lut and layer.pre_lut_dtype is not None) else layer.out_dtype
            zx_s8              = (int(layer.in_zp) - 128) if layer.in_dtype == DType.UINT8 else int(layer.in_zp)
            x_s8               = (x.view(np.uint8).astype(np.int32) - 128) if layer.in_dtype == DType.UINT8 else x.astype(np.int32)
            if layer.w_dtype == DType.UINT4:
                w_s8 = layer.weights_nhwc_i8.astype(np.int32) - 8
            elif layer.w_dtype == DType.UINT8:
                w_s8 = layer.weights_nhwc_i8.view(np.uint8).astype(np.int32) - 128
            else:
                w_s8 = layer.weights_nhwc_i8.astype(np.int32)

            if layer.group_size > 0 and layer.g_mult_u16 is not None:
                gz_all = (
                    layer.g_wzp_s8.astype(np.int32)
                    if layer.g_wzp_s8 is not None
                    else np.zeros_like(layer.g_mult_u16, dtype=np.int32)
                )
                gm_all        = layer.g_mult_u16.astype(np.int32)
                w_weighted_2d = np.empty((layer.out_c, k_per_oc), dtype=np.int32)
                for k_col in range(k_per_oc):
                    g_col                  = (k_col % k_per_oc) // layer.group_size
                    w_weighted_2d[:, k_col] = (w_s8[:, k_col] - gz_all[:, g_col]) * gm_all[:, g_col]
                w_diff = w_weighted_2d.reshape(groups, c_out_g, kh, kw, c_in_g)
            else:
                wzp = (
                    np.broadcast_to(layer.w_zp_s8.astype(np.int32), (layer.out_c,))
                    if layer.w_zp_s8 is not None else np.zeros((layer.out_c,), dtype=np.int32)
                )
                w_diff = (w_s8 - wzp[:, None]).reshape(groups, c_out_g, kh, kw, c_in_g)
            w_diff_sum_all = w_diff.sum(axis=(2, 3, 4))

            acc_full = np.empty((layer.out_h, layer.out_w, groups, c_out_g), dtype=np.int32)
            acc_full[:, :, :, :] = (zx_s8 * w_diff_sum_all)[None, None, :, :]

            x_zero_centered = x_s8.reshape(layer.in_h, layer.in_w, groups, c_in_g) - zx_s8
            for kh_i in range(kh):
                for kw_i in range(kw):
                    for ih in range(layer.in_h):
                        oh = ih * sh + kh_i * dh - pad_t
                        if oh < 0 or oh >= layer.out_h:
                            continue
                        for iw in range(layer.in_w):
                            ow = iw * sw + kw_i * dw - pad_l
                            if ow < 0 or ow >= layer.out_w:
                                continue
                            contrib = np.einsum(
                                "gc,goc->go",
                                x_zero_centered[ih, iw],
                                w_diff[:, :, kh_i, kw_i, :],
                                dtype = np.int32,
                            )
                            acc_full[oh, ow] = (acc_full[oh, ow] + contrib).astype(np.int32)

            acc_2d = acc_full.reshape(layer.out_h * layer.out_w, layer.out_c)
            eff_b  = np.broadcast_to(layer.effective_bias_i32, (layer.out_c,))
            mult   = np.broadcast_to(layer.mult_i32, (layer.out_c,))
            rsh    = np.broadcast_to(layer.rshift_u8, (layer.out_c,))
            y_pre  = requantize_int32(
                acc_2d,
                eff_b[None, :],
                mult[None, :],
                rsh[None, :],
                zp_out    = layer.out_zp,
                clamp_min = layer.clamp_min,
                clamp_max = layer.clamp_max,
                out_dtype = _np_dtype_for(pre_dt),
            )
            if layer.fused_lut and layer.lut_bytes is not None:
                lut_arr = np.frombuffer(layer.lut_bytes, dtype=np.uint8)
                y_2d    = lut_arr[y_pre.view(np.uint8)].view(out_np_dt)
            else:
                y_2d = y_pre.view(out_np_dt)
            env[layer.output] = y_2d.reshape(layer.out_h, layer.out_w, layer.out_c)

        elif layer.op_type == OpType.GEMM:
            m_rows    = layer.in_h * layer.in_w
            req_elems = m_rows * layer.in_c
            x_2d      = x.reshape(-1)[:req_elems].reshape(m_rows, layer.in_c)
            pre_dt    = layer.pre_lut_dtype if (layer.fused_lut and layer.pre_lut_dtype is not None) else layer.out_dtype
            eff_b     = np.broadcast_to(layer.effective_bias_i32, (layer.out_c,))
            mult      = np.broadcast_to(layer.mult_i32, (layer.out_c,))
            rsh       = np.broadcast_to(layer.rshift_u8, (layer.out_c,))
            y_2d      = _eval_w4_or_w8_slice(
                x_2d, layer, slice(0, layer.out_c), eff_b, mult, rsh, pre_dt, out_np_dt
            )
            env[layer.output] = y_2d.reshape(layer.out_h, layer.out_w, layer.out_c)

        elif layer.op_type == OpType.BATCHED_MATMUL:
            x1_t  = x.view(_np_dtype_for(layer.in_dtype))
            x2_t  = env[layer.inputs[1]].view(_np_dtype_for(layer.in2_dtype))
            batch = max(1, int(layer.batch_count))
            m_per = (
                layer.in_w
                if (batch > 1 and layer.in_h == batch and layer.out_h == batch)
                else (layer.out_h * layer.out_w)
            )
            k_cols    = layer.in_c
            n_cols    = layer.out_c
            kv_rep    = max(1, int(layer.kv_head_repeat))
            b_batches = 1 if layer.broadcast_in2 else max(1, batch // kv_rep)

            a_mat = x1_t.reshape(batch, m_per, k_cols).astype(np.int32) - np.int32(layer.in_zp)
            if layer.transpose_b:
                b_raw = x2_t.reshape(b_batches, n_cols, k_cols).astype(np.int32) - np.int32(layer.in2_zp)
                b_mat = np.swapaxes(b_raw, -1, -2)
            else:
                b_mat = x2_t.reshape(b_batches, k_cols, n_cols).astype(np.int32) - np.int32(layer.in2_zp)
            if not layer.broadcast_in2 and kv_rep > 1:
                b_mat = np.repeat(b_mat, kv_rep, axis=0)

            dots = np.matmul(a_mat, b_mat).astype(np.int32).reshape(batch * m_per, n_cols)
            raw_b = (
                np.broadcast_to(layer.raw_bias_i32, (n_cols,))
                if layer.raw_bias_i32 is not None
                else np.zeros((n_cols,), dtype=np.int32)
            )
            mult   = np.broadcast_to(layer.mult_i32, (n_cols,))
            rsh    = np.broadcast_to(layer.rshift_u8, (n_cols,))
            pre_dt = layer.pre_lut_dtype if (layer.fused_lut and layer.pre_lut_dtype is not None) else layer.out_dtype
            y_bmm  = requantize_int32(
                acc_i32            = dots,
                effective_bias_i32 = raw_b[None, :],
                mult_i32           = mult[None, :],
                total_rshift_u8    = rsh[None, :],
                zp_out             = layer.out_zp,
                clamp_min          = layer.clamp_min,
                clamp_max          = layer.clamp_max,
                out_dtype          = _np_dtype_for(pre_dt),
            )
            if layer.fused_lut and layer.lut_bytes is not None:
                lut_arr = np.frombuffer(layer.lut_bytes, dtype=np.uint8)
                y_bmm   = lut_arr[y_bmm.view(np.uint8)].view(out_np_dt)
            env[layer.output] = y_bmm.reshape(layer.out_h, layer.out_w, layer.out_c)

        elif layer.op_type == OpType.TRANSPOSE_2D:
            batch = max(1, int(layer.batch_count))
            if layer.transpose_subop == TRANSPOSE_SUBOP_MAT2D:
                m_rows = layer.out_c
                n_cols = layer.in_c
                x_3d   = x.reshape(batch, m_rows, n_cols)
                y_tr   = np.ascontiguousarray(x_3d.transpose(0, 2, 1))
                env[layer.output] = y_tr.view(out_np_dt).reshape(layer.out_h, layer.out_w, layer.out_c)
            elif layer.transpose_subop == TRANSPOSE_SUBOP_SWAP_MID:
                d1   = layer.swap_d1 if layer.swap_d1 > 1 else layer.out_w
                d2   = layer.swap_d2 if layer.swap_d2 > 1 else layer.in_w
                ch   = layer.in_c
                x_4d = x.reshape(batch, d1, d2, ch)
                y_tr = np.ascontiguousarray(x_4d.transpose(0, 2, 1, 3))
                env[layer.output] = y_tr.view(out_np_dt).reshape(layer.out_h, layer.out_w, layer.out_c)
            else:
                raise ValueError(f"Unsupported TRANSPOSE_2D subop={layer.transpose_subop} on '{layer.name}'.")

        elif layer.op_type in (OpType.LAYERNORM, OpType.RMSNORM):
            is_rms = (layer.op_type == OpType.RMSNORM)
            pre_dt = layer.pre_lut_dtype if (layer.fused_lut and layer.pre_lut_dtype is not None) else layer.out_dtype
            if layer.gamma_q16 is not None:
                eps_q16 = layer.eps_q16
                g_q16   = layer.gamma_q16
                b_q16   = layer.beta_q16 if layer.beta_q16 is not None else 0
            else:
                eps_v = layer.norm_eps if layer.norm_eps != 1e-5 else layer.eps
                eps_q16, g_q16, b_q16 = compute_norm_epilogue_params(
                    in_scale     = layer.in1_scale,
                    out_scale    = layer.out_scale,
                    eps          = eps_v,
                    gamma        = layer.norm_gamma,
                    beta         = None if is_rms else layer.norm_beta,
                    num_channels = layer.in_c,
                )
            if is_rms:
                y_norm = eval_rmsnorm_rows_from_params(
                    x         = x.view(_np_dtype_for(layer.in_dtype)),
                    in_zp     = layer.in_zp,
                    eps_q16   = eps_q16,
                    gamma_q16 = g_q16,
                    out_zp    = layer.out_zp,
                    clamp_min = layer.clamp_min,
                    clamp_max = layer.clamp_max,
                    out_dtype = _np_dtype_for(pre_dt),
                )
            else:
                y_norm = eval_layernorm_rows_from_params(
                    x         = x.view(_np_dtype_for(layer.in_dtype)),
                    in_zp     = layer.in_zp,
                    eps_q16   = eps_q16,
                    gamma_q16 = g_q16,
                    beta_q16  = b_q16,
                    out_zp    = layer.out_zp,
                    clamp_min = layer.clamp_min,
                    clamp_max = layer.clamp_max,
                    out_dtype = _np_dtype_for(pre_dt),
                )
            if layer.fused_lut and layer.lut_bytes is not None:
                lut_arr = np.frombuffer(layer.lut_bytes, dtype=np.uint8)
                y_norm  = lut_arr[y_norm.view(np.uint8)].view(out_np_dt)
            env[layer.output] = y_norm.reshape(layer.out_h, layer.out_w, layer.out_c)

        elif layer.op_type in (OpType.MAXPOOL2D, OpType.GLOBAL_MAXPOOL2D):
            if layer.op_type == OpType.GLOBAL_MAXPOOL2D:
                out = x.reshape(layer.in_h * layer.in_w, layer.in_c).max(axis=0).reshape(1, 1, layer.out_c)
            else:
                kh, kw                     = layer.kernel_shape
                sh, sw                     = layer.strides
                dh, dw                     = layer.dilations
                pad_t, pad_l, pad_b, pad_r = layer.pads
                qmin_pad                   = np.uint8(0) if x.dtype == np.uint8 else np.int8(-128)
                x_pad = (
                    np.pad(x, ((pad_t, pad_b), (pad_l, pad_r), (0, 0)), mode="constant", constant_values=qmin_pad)
                    if (pad_t or pad_l or pad_b or pad_r) else x
                )
                out = np.empty((layer.out_h, layer.out_w, layer.out_c), dtype=x.dtype)
                for oh in range(layer.out_h):
                    hs = oh * sh
                    for ow in range(layer.out_w):
                        ws = ow * sw
                        out[oh, ow] = x_pad[hs:hs + kh * dh:dh, ws:ws + kw * dw:dw, :].max(axis=(0, 1))
            pre_dt    = layer.pre_lut_dtype if (layer.fused_lut and layer.pre_lut_dtype is not None) else layer.out_dtype
            pre_np_dt = _np_dtype_for(pre_dt)
            if (
                layer.in_zp != layer.out_zp or
                layer.in_dtype != pre_dt or
                not np.isclose(layer.in1_scale, layer.out_scale)
            ):
                m_s, r_s = quantize_multiplier(layer.in1_scale / layer.out_scale)
                out = requantize_int32(
                    out.astype(np.int32),
                    np.int32(-layer.in_zp),
                    m_s,
                    r_s,
                    zp_out    = layer.out_zp,
                    clamp_min = layer.clamp_min,
                    clamp_max = layer.clamp_max,
                    out_dtype = pre_np_dt,
                )
            else:
                out = np.clip(out.astype(np.int32), layer.clamp_min, layer.clamp_max).astype(pre_np_dt)
            if layer.fused_lut and layer.lut_bytes is not None:
                lut_arr = np.frombuffer(layer.lut_bytes, dtype=np.uint8)
                out     = lut_arr[out.view(np.uint8)].view(out_np_dt)
            env[layer.output] = out.reshape(layer.out_h, layer.out_w, layer.out_c)

        elif layer.op_type in (OpType.AVGPOOL2D, OpType.GLOBAL_AVGPOOL2D):
            kh, kw                     = layer.kernel_shape
            sh, sw                     = layer.strides
            pad_t, pad_l, pad_b, pad_r = layer.pads
            denom                      = kh * kw
            m_s, r_s                   = quantize_multiplier((layer.in1_scale / layer.out_scale) / float(denom))
            if layer.count_include_pad or (pad_t, pad_l, pad_b, pad_r) == (0, 0, 0, 0):
                x_pad = (
                    np.pad(x, ((pad_t, pad_b), (pad_l, pad_r), (0, 0)), mode="constant", constant_values=x.dtype.type(layer.in_zp))
                    if (pad_t or pad_l or pad_b or pad_r) else x
                )
                sums = np.empty((layer.out_h, layer.out_w, layer.out_c), dtype=np.int32)
                for oh in range(layer.out_h):
                    hs = oh * sh
                    for ow in range(layer.out_w):
                        ws = ow * sw
                        sums[oh, ow] = x_pad[hs:hs + kh, ws:ws + kw, :].astype(np.int32).sum(axis=(0, 1))
                env[layer.output] = requantize_int32(
                    sums,
                    np.int32(-denom * layer.in_zp),
                    m_s,
                    r_s,
                    zp_out    = layer.out_zp,
                    clamp_min = layer.clamp_min,
                    clamp_max = layer.clamp_max,
                    out_dtype = out_np_dt,
                )
            else:
                out   = np.empty((layer.out_h, layer.out_w, layer.out_c), dtype=out_np_dt)
                eff_b = int(-denom * layer.in_zp)
                for oh in range(layer.out_h):
                    ih0 = max(0, oh * sh - pad_t)
                    ih1 = min(layer.in_h, oh * sh - pad_t + kh)
                    for ow in range(layer.out_w):
                        iw0   = max(0, ow * sw - pad_l)
                        iw1   = min(layer.in_w, ow * sw - pad_l + kw)
                        win   = x[ih0:ih1, iw0:iw1, :].astype(np.int32)
                        vcnt  = max(1, (ih1 - ih0) * (iw1 - iw0))
                        s_val = win.sum(axis=(0, 1))
                        if vcnt == denom:
                            adj = s_val
                        else:
                            diff     = s_val - vcnt * int(layer.in_zp)
                            num_sc   = diff.astype(np.int64) * np.int64(denom)
                            adj_diff = np.where(
                                num_sc >= 0,
                                (num_sc + (vcnt // 2)) // vcnt,
                                -((-num_sc + (vcnt // 2)) // vcnt),
                            ).astype(np.int32)
                            adj = adj_diff - eff_b
                        out[oh, ow] = requantize_int32(
                            adj, np.int32(eff_b), m_s, r_s,
                            zp_out    = layer.out_zp,
                            clamp_min = layer.clamp_min,
                            clamp_max = layer.clamp_max,
                            out_dtype = out_np_dt,
                        )
                env[layer.output] = out

        elif layer.op_type == OpType.FLATTEN_RESHAPE:
            env[layer.output] = np.ascontiguousarray(x).reshape(layer.out_h, layer.out_w, layer.out_c)

        elif layer.op_type == OpType.ELEMWISE_ADD:
            x2     = env[layer.inputs[1]]
            d1     = x.astype(np.int64) - np.int64(layer.in_zp)
            d2     = x2.astype(np.int64) - np.int64(layer.in2_zp)
            m1, m2 = np.int64(layer.mult_i32[0]), np.int64(layer.mult_i32[1])
            r1, r2 = int(layer.rshift_u8[0]), int(layer.rshift_u8[1])
            s1     = ((d1 * m1 + (1 << (r1 - 1) if r1 > 0 else 0)) >> r1)
            s2     = ((d2 * m2 + (1 << (r2 - 1) if r2 > 0 else 0)) >> r2)
            env[layer.output] = np.clip(s1 + s2 + np.int64(layer.out_zp), layer.clamp_min, layer.clamp_max).astype(out_np_dt)

        elif layer.op_type == OpType.ELEMWISE_MUL:
            x2   = env[layer.inputs[1]]
            prod = (x.astype(np.int32) - np.int32(layer.in_zp)) * (x2.astype(np.int32) - np.int32(layer.in2_zp))
            env[layer.output] = requantize_int32(
                prod,
                np.int32(0),
                layer.mult_i32[0],
                layer.rshift_u8[0],
                zp_out    = layer.out_zp,
                clamp_min = layer.clamp_min,
                clamp_max = layer.clamp_max,
                out_dtype = out_np_dt,
            )

        elif layer.op_type == OpType.LUT_ACT:
            lut_arr = np.frombuffer(layer.lut_bytes, dtype=np.uint8)
            mapped  = lut_arr[x.view(np.uint8)]
            env[layer.output] = mapped.view(out_np_dt).reshape(layer.out_h, layer.out_w, layer.out_c)

        elif layer.op_type == OpType.CONCAT:
            if layer.output not in env:
                env[layer.output] = np.zeros((layer.out_h, layer.out_w, layer.out_c), dtype=out_np_dt)
            dst_arr = env[layer.output]
            if layer.lut_bytes is not None:
                lut_arr = np.frombuffer(layer.lut_bytes, dtype=np.uint8)
                piece   = lut_arr[x.view(np.uint8)].view(out_np_dt)
            else:
                piece = x.view(out_np_dt)
            off = layer.aux_offset
            if layer.concat_axis == 0:
                dst_arr[off:off + layer.in_h, :, :] = piece
            elif layer.concat_axis == 1:
                dst_arr[:, off:off + layer.in_w, :] = piece
            else:
                dst_arr[:, :, off:off + layer.in_c] = piece

        elif layer.op_type == OpType.SLICE:
            h0, w0, c0 = layer.slice_starts
            hs, ws, cs = layer.slice_steps
            h1         = h0 + layer.out_h * hs
            w1         = w0 + layer.out_w * ws
            c1         = c0 + layer.out_c * cs
            env[layer.output] = np.ascontiguousarray(x[h0:h1:hs, w0:w1:ws, c0:c1:cs]).view(out_np_dt)

        elif layer.op_type == OpType.PAD:
            pt, pl, pb, pr = layer.pads
            pc0, pc1       = layer.pad_channels
            x_typed        = x.view(out_np_dt)
            if layer.pad_mode == PAD_MODE_EDGE:
                y_sp = np.pad(x_typed, ((pt, pb), (pl, pr), (0, 0)), mode="edge")
                if pc0 or pc1:
                    pad_val = np.uint8(layer.pad_value).view(out_np_dt)
                    y_sp    = np.pad(y_sp, ((0, 0), (0, 0), (pc0, pc1)), mode="constant", constant_values=pad_val)
                env[layer.output] = y_sp
            elif layer.pad_mode == PAD_MODE_REFLECT:
                y_sp = np.pad(x_typed, ((pt, pb), (pl, pr), (0, 0)), mode="reflect")
                if pc0 or pc1:
                    pad_val = np.uint8(layer.pad_value).view(out_np_dt)
                    y_sp    = np.pad(y_sp, ((0, 0), (0, 0), (pc0, pc1)), mode="constant", constant_values=pad_val)
                env[layer.output] = y_sp
            else:
                pad_val        = np.uint8(layer.pad_value).view(out_np_dt)
                env[layer.output] = np.pad(
                    x_typed,
                    ((pt, pb), (pl, pr), (pc0, pc1)),
                    mode            = "constant",
                    constant_values = pad_val,
                )

        elif layer.op_type == OpType.RESIZE_NEAREST:
            sh, sw = layer.resize_scales
            env[layer.output] = np.ascontiguousarray(
                np.repeat(np.repeat(x, sh, axis=0), sw, axis=1)
            ).view(out_np_dt)

        elif layer.op_type == OpType.RESIZE_BILINEAR:
            needs_req = (
                layer.in_zp != layer.out_zp or
                layer.in_dtype != layer.out_dtype or
                not np.isclose(layer.in1_scale, layer.out_scale) or
                layer.act_type != ActType.NONE
            )
            m_s, r_s = quantize_multiplier(float(layer.in1_scale) / float(layer.out_scale)) if needs_req else (0, 0)
            env[layer.output] = eval_resize_bilinear_q16(
                x.view(_np_dtype_for(layer.in_dtype)),
                out_h       = layer.out_h,
                out_w       = layer.out_w,
                resize_mode = layer.resize_mode,
                in_zp       = layer.in_zp,
                out_zp      = layer.out_zp,
                clamp_min   = layer.clamp_min,
                clamp_max   = layer.clamp_max,
                out_dtype   = out_np_dt,
                requant     = needs_req,
                mult_i32    = int(m_s),
                rshift_u8   = int(r_s),
            )

        elif layer.op_type == OpType.DEPTH_TO_SPACE:
            d2s_flags = int(layer.aux_offset)
            env[layer.output] = eval_depth_to_space(
                x,
                blocksize = int(layer.group),
                is_crd    = bool(d2s_flags & D2S_FLAG_CRD),
                is_s2d    = bool(d2s_flags & D2S_FLAG_S2D),
            ).view(out_np_dt)

        elif layer.op_type == OpType.GROUPNORM:
            if layer.gamma_q16 is not None:
                eps_q16   = int(layer.eps_q16)
                gamma_q16 = np.asarray(layer.gamma_q16, dtype=np.int32)
                beta_q16  = np.asarray(layer.beta_q16, dtype=np.int32) if layer.beta_q16 is not None else np.zeros((layer.out_c,), dtype=np.int32)
            else:
                eps_v = layer.norm_eps if layer.norm_eps != 1e-5 else layer.eps
                eps_q16, gamma_q16, beta_q16 = compute_norm_epilogue_params(
                    in_scale     = layer.in1_scale,
                    out_scale    = layer.out_scale,
                    eps          = eps_v,
                    gamma        = layer.norm_gamma,
                    beta         = layer.norm_beta,
                    num_channels = layer.out_c,
                )
            env[layer.output] = eval_groupnorm_integer(
                x.view(_np_dtype_for(layer.in_dtype)),
                num_groups = max(1, int(layer.group)),
                in_zp      = layer.in_zp,
                eps_q16    = eps_q16,
                gamma_q16  = gamma_q16,
                beta_q16   = beta_q16,
                out_zp     = layer.out_zp,
                clamp_min  = layer.clamp_min,
                clamp_max  = layer.clamp_max,
                out_dtype  = out_np_dt,
            )

        elif layer.op_type == OpType.REDUCE_OP:
            m_s = int(layer.mult_i32.reshape(-1)[0])  if layer.mult_i32 is not None  else (1 << 30)
            r_s = int(layer.rshift_u8.reshape(-1)[0]) if layer.rshift_u8 is not None else 30
            env[layer.output] = eval_reduce_integer(
                x.view(_np_dtype_for(layer.in_dtype)),
                reduce_mode = int(layer.reduce_mode),
                axis_mask   = int(layer.reduce_axis_mask),
                in_zp       = layer.in_zp,
                mult_i32    = m_s,
                rshift_u8   = r_s,
                out_zp      = layer.out_zp,
                clamp_min   = layer.clamp_min,
                clamp_max   = layer.clamp_max,
                out_dtype   = out_np_dt,
            ).reshape(layer.out_h, layer.out_w, layer.out_c)

        elif layer.op_type == OpType.WHERE_SELECT:
            x_is_sc = bool(layer.where_scalar_flags & 1)
            y_is_sc = bool(layer.where_scalar_flags & 2)
            ptr_idx = 1
            if not x_is_sc:
                x_val = env[layer.inputs[ptr_idx]]
                ptr_idx += 1
            else:
                x_val = int(layer.where_x_scalar)
            if not y_is_sc:
                y_val = env[layer.inputs[ptr_idx]]
                ptr_idx += 1
            else:
                y_val = int(layer.where_y_scalar)
            env[layer.output] = eval_where_bytes(
                x, x_val, y_val,
                (layer.out_h, layer.out_w, layer.out_c),
                x_lut = layer.where_x_lut,
                y_lut = layer.where_y_lut,
            ).view(out_np_dt)

        elif layer.op_type == OpType.PRELU:
            assert layer.prelu_slopes_q16 is not None
            m_pos = int(layer.mult_i32.reshape(-1)[0])
            r_pos = int(layer.rshift_u8.reshape(-1)[0])
            env[layer.output] = eval_prelu_integer(
                x.view(_np_dtype_for(layer.in_dtype)),
                in_zp      = layer.in_zp,
                slopes_q16 = layer.prelu_slopes_q16,
                pos_mult   = m_pos,
                pos_rshift = r_pos,
                out_zp     = layer.out_zp,
                clamp_min  = layer.clamp_min,
                clamp_max  = layer.clamp_max,
                out_dtype  = out_np_dt,
            )

        elif layer.op_type == OpType.GATHER:
            if layer.weights_nhwc_i8 is not None:
                tbl_2d  = layer.weights_nhwc_i8.view(out_np_dt)
                idx_vec = x.astype(np.int64, copy=False).reshape(-1)
            elif layer.gather_indices_i32 is not None:
                tbl_2d  = x.view(out_np_dt).reshape(-1, layer.out_c)
                idx_vec = np.asarray(layer.gather_indices_i32, dtype=np.int64).reshape(-1)
            else:
                tbl_2d  = x.view(out_np_dt).reshape(-1, layer.out_c)
                idx_vec = env[layer.inputs[1]].astype(np.int64, copy=False).reshape(-1)
            v_lim = int(layer.vocab_rows) if int(layer.vocab_rows) > 0 else int(tbl_2d.shape[0])
            if np.any(idx_vec < 0) or np.any(idx_vec >= v_lim):
                raise ValueError(f"GATHER index out of bounds [0, {v_lim}) on layer '{layer.name}'.")
            gathered = np.ascontiguousarray(tbl_2d[idx_vec])
            env[layer.output] = gathered.reshape(layer.out_h, layer.out_w, layer.out_c)

        elif layer.op_type == OpType.SOFTMAX:
            pre_dt = layer.pre_lut_dtype if (layer.fused_lut and layer.pre_lut_dtype is not None) else layer.out_dtype
            y_sm   = compute_softmax_lut_quantized(
                x.view(_np_dtype_for(layer.in_dtype)),
                in_scale          = layer.in1_scale,
                out_scale         = layer.out_scale,
                out_zp            = layer.out_zp,
                clamp_min         = layer.clamp_min,
                clamp_max         = layer.clamp_max,
                out_dtype         = _np_dtype_for(pre_dt),
                causal_mask       = bool(layer.causal_mask),
                causal_base       = max(1, int(layer.causal_base)),
                seq_rows_per_head = max(1, int(layer.out_w)),
            )
            if layer.fused_lut and layer.lut_bytes is not None:
                lut_arr = np.frombuffer(layer.lut_bytes, dtype=np.uint8)
                y_sm    = lut_arr[y_sm.view(np.uint8)].view(out_np_dt)
            env[layer.output] = y_sm.reshape(layer.out_h, layer.out_w, layer.out_c)

        elif layer.op_type == OpType.ARGMAX:
            x_2d   = x.view(_np_dtype_for(layer.in_dtype)).reshape(layer.in_h * layer.in_w, layer.in_c)
            am_idx = x_2d.argmax(axis=1)
            if layer.out_dtype == DType.INT32:
                out_am = am_idx.astype(np.int32)
            elif layer.out_dtype == DType.UINT8:
                out_am = np.minimum(am_idx, 255).astype(np.uint8)
            else:
                out_am = np.minimum(am_idx, 127).astype(np.int8)
            env[layer.output] = out_am.reshape(layer.out_h, layer.out_w, 1)

        else:
            raise ValueError(f"Unsupported LayerIR op_type={layer.op_type}.")

    return env


def evaluate_graph_ir(
    graph_ir: GraphIR,
    x_input: np.ndarray,
    return_intermediates: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[str, np.ndarray]]:
    """Execute `GraphIR` using exact integer hardware math for U1 verification against ORT."""
    env    = _evaluate_graph_ir_env(graph_ir, {graph_ir.input_name: x_input})
    result = _format_ir_output(
        env[graph_ir.output_name],
        graph_ir.output_tensor,
        graph_ir.output_onnx_shape,
        graph_ir.output_is_float,
    )
    if return_intermediates:
        return result, env
    return result


def evaluate_graph_ir_multi(
    graph_ir: GraphIR,
    inputs: dict[str, np.ndarray] | list[np.ndarray] | tuple[np.ndarray, ...],
    return_intermediates: bool = False,
) -> dict[str, np.ndarray] | tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Execute multi-input/multi-output `GraphIR` and return named outputs."""
    if isinstance(inputs, dict):
        in_map = inputs
    else:
        if len(inputs) != len(graph_ir.input_names):
            raise ValueError(
                f"Expected {len(graph_ir.input_names)} positional inputs, got {len(inputs)}."
            )
        in_map = {n: arr for n, arr in zip(graph_ir.input_names, inputs)}

    env        = _evaluate_graph_ir_env(graph_ir, in_map)
    out_keys   = graph_ir.output_binding_names
    outputs    = {}
    for idx, (out_n, out_key) in enumerate(zip(graph_ir.output_names, out_keys)):
        t_out = graph_ir.tensors[out_n]
        if isinstance(graph_ir.output_onnx_shapes, dict):
            o_shape = graph_ir.output_onnx_shapes.get(out_n, t_out.logical_shape or t_out.shape_nhwc)
        elif idx < len(graph_ir.output_onnx_shapes):
            o_shape = graph_ir.output_onnx_shapes[idx]
        else:
            o_shape = t_out.logical_shape or t_out.shape_nhwc
        if isinstance(graph_ir.output_is_floats, dict):
            o_flt = graph_ir.output_is_floats.get(out_n, graph_ir.output_is_float)
        elif idx < len(graph_ir.output_is_floats):
            o_flt = graph_ir.output_is_floats[idx]
        else:
            o_flt = graph_ir.output_is_float
        outputs[out_key] = _format_ir_output(env[out_n], t_out, o_shape, o_flt)
    if return_intermediates:
        return outputs, env
    return outputs
