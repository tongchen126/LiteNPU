#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""ONNX frontend handlers for `Gemm`, `MatMul`, `QLinearMatMul`, `BMM`, and `MatMulNBits` (`W4A8`)."""

import numpy as np
import onnx

from litenpu.common import (
    LOWBIT_GROUP_SIZES,
    ActType,
    DType,
    OpType,
    QuantScheme,
    compute_group_quant_params,
    compute_w4_per_channel_params,
    quantize_multiplier,
    unpack_int4_nibbles,
)
from litenpu.compiler.ir import LayerIR
from litenpu.compiler.onnx_frontend.context import OnnxFrontendContext
from litenpu.compiler.onnx_frontend.utils import (
    _compute_clamp_bounds_for_dtype,
    _dtype_from_np,
    _get_attr,
    _scalar_zp,
)


def handle_gemm_or_matmul_node(ctx: OnnxFrontendContext, node: onnx.NodeProto) -> None:
    """Lower `Gemm`, `MatMul`, or `QLinearMatMul` into `OpType.GEMM` or `OpType.BATCHED_MATMUL`."""
    op = node.op_type
    ctx.consumed_nodes.add(id(node))

    is_static_rhs = (
        (node.input[3] in ctx.consts)
        if op == "QLinearMatMul"
        else (ctx.is_const_expr(node.input[1]) and not ctx.is_const_expr(node.input[0]))
    )

    if not is_static_rhs:
        # Dynamic activation x activation `OpType.BATCHED_MATMUL` (`A @ B` or `A @ B^T`).
        bmm_scale_factor = 1.0
        if op == "QLinearMatMul":
            a_key        = node.input[0]
            b_key        = node.input[3]
            trans_b_flag = b_key in ctx.folded_rhs_transpose
        else:
            a_key        = node.input[0]
            b_key        = node.input[1]
            trans_b_flag = False
            if op == "Gemm":
                alpha_g = float(_get_attr(node, "alpha", 1.0))
                if int(_get_attr(node, "transA", 0)) != 0 or alpha_g <= 0.0:
                    raise ValueError(f"Unsupported dynamic Gemm '{node.name}' attributes.")
                bmm_scale_factor *= alpha_g
                trans_b_flag      = (int(_get_attr(node, "transB", 0)) == 1)

        t_a = ctx.ensure_row_major_tensor(ctx.tensors[ctx.alias_to_ir[a_key]])
        if b_key in ctx.folded_rhs_transpose:
            t_b          = ctx.ensure_row_major_tensor(ctx.tensors[ctx.folded_rhs_transpose[b_key]])
            trans_b_flag = not trans_b_flag
        else:
            t_b = ctx.ensure_row_major_tensor(ctx.tensors[ctx.alias_to_ir[b_key]])

        a_log = t_a.logical_shape or t_a.shape_nhwc
        b_log = t_b.logical_shape or t_b.shape_nhwc
        if len(a_log) == 1:
            batch_a, m_per, k_a = 1, 1, int(a_log[0])
        else:
            batch_a = int(np.prod(a_log[:-2])) if len(a_log) > 2 else 1
            m_per   = int(a_log[-2])
            k_a     = int(a_log[-1])

        if len(b_log) < 2:
            raise ValueError(f"Dynamic {op} '{node.name}' RHS must be >= 2D, got {b_log}.")
        batch_b = int(np.prod(b_log[:-2])) if len(b_log) > 2 else 1
        if trans_b_flag:
            n_cols, k_b = int(b_log[-2]), int(b_log[-1])
        else:
            k_b, n_cols = int(b_log[-2]), int(b_log[-1])

        if k_a != k_b:
            raise ValueError(
                f"Dynamic {op} '{node.name}' K mismatch: A={a_log} (K={k_a}) vs B={b_log} "
                f"(transpose_b={trans_b_flag}, K={k_b})."
            )
        if batch_a == batch_b:
            batch_cnt      = batch_a
            bcast_b        = False
            kv_head_repeat = 1
        elif batch_b == 1 and batch_a > 1:
            batch_cnt      = batch_a
            bcast_b        = True
            kv_head_repeat = 1
        elif batch_b > 1 and (batch_a % batch_b) == 0:
            batch_cnt      = batch_a
            bcast_b        = False
            kv_head_repeat = batch_a // batch_b
        else:
            raise ValueError(
                f"Unsupported batch broadcast in {op} '{node.name}': batch_a={batch_a} vs batch_b={batch_b}."
            )

        out_log = (*a_log[:-1], n_cols) if len(a_log) >= 2 else (1, n_cols)
        if batch_cnt > 1:
            in_h_bmm, in_w_bmm = batch_cnt, m_per
            out_nhwc_bmm       = (batch_cnt, m_per, n_cols)
        else:
            out_nhwc_bmm       = (1, 1, n_cols) if (m_per == 1 and len(out_log) <= 2) else (1, m_per, n_cols)
            in_h_bmm, in_w_bmm = out_nhwc_bmm[0], out_nhwc_bmm[1]

        raw_out_bmm = node.output[0]
        if op != "QLinearMatMul" and raw_out_bmm not in ctx.graph_out_names:
            bmm_cons = ctx.consumers.get(raw_out_bmm, [])
            if len(bmm_cons) == 1 and bmm_cons[0].op_type in ("Mul", "Div"):
                sc_n = bmm_cons[0]
                if sc_n.op_type == "Mul":
                    other_s = sc_n.input[1] if sc_n.input[0] == raw_out_bmm else sc_n.input[0]
                    sv      = ctx.scalar_const_val(other_s)
                    sc_mul  = sv if (sv is not None and sv > 0.0) else None
                else:
                    sv     = ctx.scalar_const_val(sc_n.input[1]) if sc_n.input[0] == raw_out_bmm else None
                    sc_mul = (1.0 / sv) if (sv is not None and sv > 0.0) else None
                if sc_mul is not None and any(
                    c.op_type in ("QuantizeLinear", "Relu", "Clip") for c in ctx.consumers.get(sc_n.output[0], [])
                ):
                    ctx.eval_const_fp(sc_n.input[1] if sc_n.input[0] == raw_out_bmm else sc_n.input[0])
                    ctx.consumed_nodes.add(id(sc_n))
                    bmm_scale_factor *= sc_mul
                    raw_out_bmm       = sc_n.output[0]

        if op == "QLinearMatMul":
            q_out                          = node.output[0]
            out_sc_arr, out_zp_arr, out_dt = ctx.get_qparams(node.input[6], node.input[7], q_out)
            t_out = ctx.register_q_output(
                q_out, out_dt, float(out_sc_arr.reshape(-1)[0]),
                _scalar_zp(out_zp_arr, q_out), out_nhwc_bmm, None, logical_shape_hint=out_log,
            )
            act_type, clip_fp, direct_nl = ActType.NONE, None, None
        else:
            t_out, act_type, clip_fp, direct_nl = ctx.consume_output_qdq_and_activation(
                raw_out_bmm,
                orig_nchw_hint     = None,
                fallback_nhwc      = out_nhwc_bmm,
                logical_shape_hint = out_log,
            )

        s_a          = float(t_a.scale.reshape(-1)[0])
        s_b          = float(t_b.scale.reshape(-1)[0]) * float(bmm_scale_factor)
        s_y          = float(t_out.scale.reshape(-1)[0])
        out_zp       = int(t_out.zero_point)
        cmin, cmax   = _compute_clamp_bounds_for_dtype(t_out.dtype, act_type, s_y, out_zp, clip_fp)
        m_bmm, r_bmm = quantize_multiplier(np.array([(s_a * s_b) / s_y], dtype=np.float64))

        ctx.layers.append(LayerIR(
            name               = node.name or f"bmm_{len(ctx.layers)}",
            op_type            = OpType.BATCHED_MATMUL,
            inputs             = [t_a.name, t_b.name],
            output             = t_out.name,
            act_type           = act_type,
            in_dtype           = t_a.dtype,
            in2_dtype          = t_b.dtype,
            w_dtype            = t_b.dtype,
            out_dtype          = t_out.dtype,
            quant_scheme       = t_out.quant_scheme,
            in_h               = in_h_bmm,
            in_w               = in_w_bmm,
            in_c               = k_a,
            out_h              = out_nhwc_bmm[0],
            out_w              = out_nhwc_bmm[1],
            out_c              = n_cols,
            in_zp              = int(t_a.zero_point),
            in2_zp             = int(t_b.zero_point),
            out_zp             = out_zp,
            clamp_min          = cmin,
            clamp_max          = cmax,
            raw_bias_i32       = np.zeros((1,), dtype=np.int32),
            effective_bias_i32 = np.zeros((1,), dtype=np.int32),
            mult_i32           = m_bmm.astype(np.int32),
            rshift_u8          = r_bmm.astype(np.uint8),
            broadcast_in2      = bcast_b,
            transpose_b        = trans_b_flag,
            batch_count        = batch_cnt,
            kv_head_repeat     = kv_head_repeat,
            attn_scale         = float(bmm_scale_factor),
            in1_scale          = s_a,
            in2_scale          = s_b,
            out_scale          = s_y,
        ))
        ctx.emit_post_direct_lut_if_needed(t_out, direct_nl, None)
        return

    # Static-RHS `OpType.GEMM` (W8A8 or W4A8).
    t_in              = ctx.ensure_row_major_tensor(ctx.tensors[ctx.alias_to_ir[node.input[0]]])
    in_h, in_w, in_c  = t_in.shape_nhwc
    m_rows            = in_h * in_w
    k_in              = in_c
    in_scale_f        = float(t_in.scale.reshape(-1)[0])
    in_zp             = int(t_in.zero_point)

    if op == "QLinearMatMul":
        w_name = node.input[3]
        if w_name not in ctx.consts:
            raise ValueError(f"QLinearMatMul '{node.name}' expects static weight '{w_name}'.")
        w_raw                    = np.asarray(ctx.consts[w_name])
        w_dtype                  = _dtype_from_np(w_raw.dtype)
        w_scale_raw, w_zp_raw, _ = ctx.get_qparams(node.input[4], node.input[5], w_name)
        sc_bsh                   = (1, w_raw.shape[-1]) if w_scale_raw.size == w_raw.shape[-1] else (1, 1)
        sc_raw_full              = np.broadcast_to(w_scale_raw.reshape(sc_bsh), w_raw.shape[-2:]).astype(np.float32)
        zp_raw_full              = np.broadcast_to(w_zp_raw.reshape(sc_bsh), w_raw.shape[-2:])
        w_hint_bsz               = 0
        beta                     = 1.0
        trans_b                  = 0
    else:
        w_raw, sc_raw_full, zp_raw_full, w_dtype, w_hint_bsz = ctx.extract_weight_full(node.input[1])
        if op == "Gemm":
            alpha   = float(_get_attr(node, "alpha", 1.0))
            beta    = float(_get_attr(node, "beta", 1.0))
            trans_a = int(_get_attr(node, "transA", 0))
            trans_b = int(_get_attr(node, "transB", 0))
            if trans_a != 0 or alpha <= 0.0:
                raise ValueError(f"Gemm '{node.name}' with transA={trans_a}, alpha={alpha} is unsupported.")
            in_scale_f *= alpha
        else:
            beta    = 1.0
            trans_b = 0

    if w_raw.ndim == 3 and w_raw.shape[0] == 1:
        w_raw = w_raw[0]
        if sc_raw_full.ndim == 3:
            sc_raw_full = sc_raw_full[0]
        if zp_raw_full.ndim == 3:
            zp_raw_full = zp_raw_full[0]
    if w_raw.ndim != 2:
        raise ValueError(f"{op} '{node.name}' expects 2D weight matrix, got shape {w_raw.shape}.")
    w_nk  = np.ascontiguousarray(w_raw)       if trans_b == 1 else np.ascontiguousarray(w_raw.T)
    sc_nk = np.ascontiguousarray(sc_raw_full) if trans_b == 1 else np.ascontiguousarray(sc_raw_full.T)
    zp_nk = np.ascontiguousarray(zp_raw_full) if trans_b == 1 else np.ascontiguousarray(zp_raw_full.T)

    out_c, w_k = int(w_nk.shape[0]), int(w_nk.shape[1])
    if m_rows == 1 and w_k != k_in and (in_h * in_w * in_c) == w_k:
        k_in = w_k
    if w_k != k_in:
        raise ValueError(f"{op} '{node.name}' K mismatch: input has {k_in}, weight has {w_k}.")

    grp_sz_gemm                    = 0
    w_scales_ng: np.ndarray | None = None
    w_zp_ng: np.ndarray | None     = None
    if w_dtype in (DType.INT4, DType.UINT4):
        grp_sz_gemm, w_scales_ng, w_zp_ng = ctx.resolve_nk_quant_params(
            sc_nk, zp_nk, w_hint_bsz, node.name or op
        )

    if m_rows == 1 and t_in.orig_nchw_shape is not None:
        _, orig_c, orig_h, orig_w = t_in.orig_nchw_shape
        if orig_c * orig_h * orig_w == k_in and orig_c > 1 and (orig_h > 1 or orig_w > 1):
            if grp_sz_gemm > 0:
                t_in             = ctx.materialize_nchw_flat_for_group_gemm(t_in, k_in)
                in_h, in_w, in_c = t_in.shape_nhwc
            else:
                w_nk = np.ascontiguousarray(
                    w_nk.reshape(out_c, orig_c, orig_h, orig_w).transpose(0, 2, 3, 1).reshape(out_c, k_in)
                )

    b_name          = node.input[2] if (op == "Gemm" and len(node.input) > 2 and node.input[2] and beta != 0.0) else None
    raw_out_tensor  = node.output[0]
    fused_bias_name = b_name
    if op == "MatMul" and raw_out_tensor not in ctx.graph_out_names:
        mm_cons = ctx.consumers.get(raw_out_tensor, [])
        if len(mm_cons) == 1 and mm_cons[0].op_type == "Add":
            add_node  = mm_cons[0]
            other_inp = add_node.input[1] if add_node.input[0] == raw_out_tensor else add_node.input[0]
            if ctx.is_channel_affine_const(other_inp, out_c):
                ctx.consumed_nodes.add(id(add_node))
                fused_bias_name = other_inp
                raw_out_tensor  = add_node.output[0]

    in_log            = t_in.logical_shape or t_in.shape_nhwc
    out_log           = (*in_log[:-1], out_c) if len(in_log) >= 2 else (1, out_c)
    fallback_out_nhwc = (in_h, in_w, out_c) if (m_rows > 1 or len(out_log) >= 3) else (1, 1, out_c)
    if op == "QLinearMatMul":
        q_out                          = node.output[0]
        out_sc_arr, out_zp_arr, out_dt = ctx.get_qparams(node.input[6], node.input[7], q_out)
        t_out = ctx.register_q_output(
            q_out, out_dt, float(out_sc_arr.reshape(-1)[0]),
            _scalar_zp(out_zp_arr, q_out), fallback_out_nhwc, None, logical_shape_hint=out_log,
        )
        act_type, clip_fp, direct_nl = ActType.NONE, None, None
    else:
        t_out, act_type, clip_fp, direct_nl = ctx.consume_output_qdq_and_activation(
            raw_out_tensor,
            orig_nchw_hint     = None,
            fallback_nhwc      = fallback_out_nhwc,
            logical_shape_hint = out_log,
        )

    out_scale_f          = float(t_out.scale.reshape(-1)[0])
    out_zp               = int(t_out.zero_point)
    clamp_min, clamp_max = _compute_clamp_bounds_for_dtype(t_out.dtype, act_type, out_scale_f, out_zp, clip_fp)

    g_mult_u16_gemm: np.ndarray | None = None
    g_wzp_s8_gemm: np.ndarray | None   = None
    bias_fp32_gemm: np.ndarray | None  = None

    if w_dtype in (DType.INT4, DType.UINT4):
        assert w_scales_ng is not None and w_zp_ng is not None
        is_u4          = (w_dtype == DType.UINT4)
        bias_fp32_gemm = ctx.extract_bias_fp32(
            fused_bias_name, out_c, in_scale_f, w_scales_ng if grp_sz_gemm == 0 else None
        )
        if op == "Gemm" and bias_fp32_gemm is not None and not np.isclose(beta, 1.0):
            bias_fp32_gemm = (bias_fp32_gemm.astype(np.float64) * float(beta)).astype(np.float32)
        w_bytes_i8   = np.ascontiguousarray(w_nk.astype(np.int8))
        raw_bias_i32 = np.zeros((out_c,), dtype=np.int32)
        if grp_sz_gemm > 0:
            q_scheme = QuantScheme.GROUP_SYM
            eff_bias_i32, mult_i32, rshift_u8, g_mult_u16_gemm, g_wzp_s8_gemm = compute_group_quant_params(
                weights_nk  = w_nk,
                in_scale    = in_scale_f,
                in_zp       = in_zp,
                in_dtype    = t_in.dtype,
                w_scales_ng = w_scales_ng,
                out_scale   = out_scale_f,
                group_size  = grp_sz_gemm,
                w_zp_ng     = w_zp_ng,
                bias_fp32   = bias_fp32_gemm,
                is_uint4    = is_u4,
                tile_k      = 16,
            )
            w_zp_s8 = np.zeros((out_c,), dtype=np.int8)
            w_zp_u8 = np.full((out_c,), 8 if is_u4 else 0, dtype=np.uint8)
        else:
            eff_bias_i32, mult_i32, rshift_u8, w_zp_s8 = compute_w4_per_channel_params(
                weights_nk = w_nk,
                in_scale   = in_scale_f,
                in_zp      = in_zp,
                in_dtype   = t_in.dtype,
                w_scales   = w_scales_ng,
                out_scale  = out_scale_f,
                w_zp_raw   = w_zp_ng,
                bias_fp32  = bias_fp32_gemm,
                is_uint4   = is_u4,
            )
            w_zp_u8   = (w_zp_ng.astype(np.int16) & 0x0F).astype(np.uint8)
            per_ch_4b = (np.unique(w_scales_ng).size > 1) or (np.unique(w_zp_s8).size > 1)
            q_scheme  = (
                QuantScheme.PER_CHANNEL_SYM
                if per_ch_4b
                else (QuantScheme.PER_TENSOR_SYM if np.all(w_zp_s8 == 0) else QuantScheme.PER_TENSOR_AFFINE)
            )
    else:
        if not (np.allclose(sc_nk, sc_nk[:, :1]) and np.all(zp_nk == zp_nk[:, :1])):
            raise ValueError(f"Unsupported non-per-channel 8-bit {op} weight scale on '{node.name}'.")
        w_scale_1d   = sc_nk[:, 0].astype(np.float32)
        w_zp_1d      = zp_nk[:, 0]
        raw_bias_i32 = ctx.extract_bias(fused_bias_name, in_scale_f, w_scale_1d, out_c)
        if op == "Gemm" and not np.isclose(beta, 1.0) and b_name is not None:
            raw_bias_i32 = np.rint(raw_bias_i32.astype(np.float64) * beta).astype(np.int32)
        w_bytes_i8, w_zp_s8, w_zp_u8, eff_bias_i32, mult_i32, rshift_u8, q_scheme = ctx.compute_linear_epilogue(
            t_in.dtype, in_scale_f, in_zp, w_nk, w_dtype, w_scale_1d, w_zp_1d,
            raw_bias_i32, out_c, out_scale_f,
        )

    ctx.layers.append(LayerIR(
        name               = node.name or f"gemm_{len(ctx.layers)}",
        op_type            = OpType.GEMM,
        inputs             = [t_in.name],
        output             = t_out.name,
        act_type           = act_type,
        in_dtype           = t_in.dtype,
        w_dtype            = w_dtype,
        out_dtype          = t_out.dtype,
        quant_scheme       = q_scheme,
        in_h               = in_h,
        in_w               = in_w,
        in_c               = k_in,
        out_h              = t_out.shape_nhwc[0],
        out_w              = t_out.shape_nhwc[1],
        out_c              = out_c,
        in_zp              = in_zp,
        out_zp             = out_zp,
        clamp_min          = clamp_min,
        clamp_max          = clamp_max,
        weights_nhwc_i8    = w_bytes_i8,
        w_zp_s8            = w_zp_s8,
        w_zp_raw           = w_zp_u8,
        raw_bias_i32       = raw_bias_i32,
        effective_bias_i32 = eff_bias_i32,
        mult_i32           = mult_i32,
        rshift_u8          = rshift_u8,
        in1_scale          = in_scale_f,
        out_scale          = out_scale_f,
        group_size         = grp_sz_gemm,
        w_scales_ng        = w_scales_ng,
        w_zp_ng            = w_zp_ng,
        g_mult_u16         = g_mult_u16_gemm,
        g_wzp_s8           = g_wzp_s8_gemm,
        raw_bias_fp32      = bias_fp32_gemm,
    ))
    ctx.emit_post_direct_lut_if_needed(t_out, direct_nl, None)


def handle_matmul_nbits_node(ctx: OnnxFrontendContext, node: onnx.NodeProto) -> None:
    """Lower ONNX Runtime `MatMulNBits` (`bits=4`) into `OpType.GEMM` (`QuantScheme.GROUP_SYM`)."""
    ctx.consumed_nodes.add(id(node))
    t_in             = ctx.ensure_row_major_tensor(ctx.tensors[ctx.alias_to_ir[node.input[0]]])
    in_h, in_w, in_c = t_in.shape_nhwc
    m_rows           = in_h * in_w
    in_scale_f       = float(t_in.scale.reshape(-1)[0])
    in_zp            = int(t_in.zero_point)

    bits = int(_get_attr(node, "bits", 4))
    if bits != 4:
        raise ValueError(f"MatMulNBits '{node.name}' only supports bits=4, got bits={bits}.")
    block_size = int(_get_attr(node, "block_size", 32))
    if block_size not in LOWBIT_GROUP_SIZES:
        raise ValueError(
            f"MatMulNBits '{node.name}' block_size={block_size} unsupported; "
            f"expected one of {LOWBIT_GROUP_SIZES}."
        )

    k_attr = int(_get_attr(node, "K", in_c))
    out_c  = int(_get_attr(node, "N"))
    k_in   = k_attr if (m_rows == 1 and k_attr != in_c and (in_h * in_w * in_c) == k_attr) else in_c
    if k_attr != k_in:
        raise ValueError(f"MatMulNBits '{node.name}' K mismatch: input has {k_in}, K attr is {k_attr}.")

    if m_rows == 1 and t_in.orig_nchw_shape is not None:
        _, orig_c, orig_h, orig_w = t_in.orig_nchw_shape
        if orig_c * orig_h * orig_w == k_in and orig_c > 1 and (orig_h > 1 or orig_w > 1):
            t_in             = ctx.materialize_nchw_flat_for_group_gemm(t_in, k_in)
            in_h, in_w, in_c = t_in.shape_nhwc

    n_blocks  = (k_in + block_size - 1) // block_size
    blob_size = block_size // 2
    if node.input[1] not in ctx.consts or node.input[2] not in ctx.consts:
        raise ValueError(f"MatMulNBits '{node.name}' requires static B and scales initializers.")
    b_packed  = np.asarray(ctx.consts[node.input[1]], dtype=np.uint8).reshape(out_c, n_blocks * blob_size)
    w_nk_u4   = unpack_int4_nibbles(b_packed, count=k_in, is_uint4=True)
    raw_sc_nb = np.asarray(ctx.consts[node.input[2]], dtype=np.float32)
    if raw_sc_nb.size == out_c * n_blocks:
        w_scales_nb = raw_sc_nb.reshape(out_c, n_blocks)
    elif raw_sc_nb.size in (1, out_c):
        w_scales_nb = np.broadcast_to(raw_sc_nb.reshape(-1, 1), (out_c, n_blocks)).copy()
    else:
        raise ValueError(
            f"MatMulNBits '{node.name}' scales size={raw_sc_nb.size} incompatible with "
            f"(N={out_c}, n_blocks={n_blocks})."
        )

    if len(node.input) > 3 and node.input[3]:
        zp_name_nb = node.input[3]
        if zp_name_nb not in ctx.consts:
            raise ValueError(f"MatMulNBits '{node.name}' zero_points '{zp_name_nb}' must be constant.")
        zp_c, zp_4b_dt = ctx.coerce_q_const(ctx.consts[zp_name_nb], ctx.elem_types.get(zp_name_nb))
        if zp_4b_dt is not None:
            w_zp_nb = zp_c.astype(np.uint8).reshape(out_c, n_blocks)
        else:
            zp_u8          = np.asarray(zp_c, dtype=np.uint8)
            packed_zp_cols = (n_blocks + 1) // 2
            if zp_u8.size == out_c * packed_zp_cols:
                w_zp_nb = unpack_int4_nibbles(
                    zp_u8.reshape(out_c, packed_zp_cols), count=n_blocks, is_uint4=True
                )
            elif zp_u8.size == out_c * n_blocks:
                w_zp_nb = zp_u8.reshape(out_c, n_blocks)
            else:
                raise ValueError(
                    f"MatMulNBits '{node.name}' zero_points size={zp_u8.size} incompatible with "
                    f"(N={out_c}, n_blocks={n_blocks})."
                )
    else:
        w_zp_nb = np.full((out_c, n_blocks), 8, dtype=np.uint8)

    if len(node.input) > 4 and node.input[4]:
        g_idx_arr = np.asarray(ctx.consts[node.input[4]], dtype=np.int64).reshape(-1)[:k_in]
        if not np.array_equal(g_idx_arr, np.arange(k_in, dtype=np.int64) // block_size):
            raise ValueError(f"MatMulNBits '{node.name}' non-contiguous g_idx permutation is unsupported.")

    fused_bias_nb = node.input[5] if (len(node.input) > 5 and node.input[5]) else None
    raw_out_nb    = node.output[0]
    if fused_bias_nb is None and raw_out_nb not in ctx.graph_out_names:
        nb_cons = ctx.consumers.get(raw_out_nb, [])
        if len(nb_cons) == 1 and nb_cons[0].op_type == "Add":
            add_n     = nb_cons[0]
            other_inp = add_n.input[1] if add_n.input[0] == raw_out_nb else add_n.input[0]
            if ctx.is_channel_affine_const(other_inp, out_c):
                ctx.consumed_nodes.add(id(add_n))
                fused_bias_nb = other_inp
                raw_out_nb    = add_n.output[0]

    bias_fp32_nb      = ctx.extract_bias_fp32(fused_bias_nb, out_c)
    in_log            = t_in.logical_shape or t_in.shape_nhwc
    out_log           = (*in_log[:-1], out_c) if len(in_log) >= 2 else (1, out_c)
    fallback_out_nhwc = (in_h, in_w, out_c) if (m_rows > 1 or len(out_log) >= 3) else (1, 1, out_c)
    t_out, act_type, clip_fp, direct_nl = ctx.consume_output_qdq_and_activation(
        raw_out_nb,
        orig_nchw_hint     = None,
        fallback_nhwc      = fallback_out_nhwc,
        logical_shape_hint = out_log,
    )
    out_scale_f          = float(t_out.scale.reshape(-1)[0])
    out_zp               = int(t_out.zero_point)
    clamp_min, clamp_max = _compute_clamp_bounds_for_dtype(t_out.dtype, act_type, out_scale_f, out_zp, clip_fp)

    eff_bias_nb, mult_nb, rshift_nb, g_mult_nb, g_wzp_nb = compute_group_quant_params(
        weights_nk  = w_nk_u4,
        in_scale    = in_scale_f,
        in_zp       = in_zp,
        in_dtype    = t_in.dtype,
        w_scales_ng = w_scales_nb,
        out_scale   = out_scale_f,
        group_size  = block_size,
        w_zp_ng     = w_zp_nb,
        bias_fp32   = bias_fp32_nb,
        is_uint4    = True,
        tile_k      = 16,
    )
    ctx.layers.append(LayerIR(
        name               = node.name or f"mmnbits_{len(ctx.layers)}",
        op_type            = OpType.GEMM,
        inputs             = [t_in.name],
        output             = t_out.name,
        act_type           = act_type,
        in_dtype           = t_in.dtype,
        w_dtype            = DType.UINT4,
        out_dtype          = t_out.dtype,
        quant_scheme       = QuantScheme.GROUP_SYM,
        in_h               = in_h,
        in_w               = in_w,
        in_c               = k_in,
        out_h              = t_out.shape_nhwc[0],
        out_w              = t_out.shape_nhwc[1],
        out_c              = out_c,
        in_zp              = in_zp,
        out_zp             = out_zp,
        clamp_min          = clamp_min,
        clamp_max          = clamp_max,
        weights_nhwc_i8    = np.ascontiguousarray(w_nk_u4.astype(np.int8)),
        w_zp_s8            = np.zeros((out_c,), dtype=np.int8),
        w_zp_raw           = np.full((out_c,), 8, dtype=np.uint8),
        raw_bias_i32       = np.zeros((out_c,), dtype=np.int32),
        effective_bias_i32 = eff_bias_nb,
        mult_i32           = mult_nb,
        rshift_u8          = rshift_nb,
        in1_scale          = in_scale_f,
        out_scale          = out_scale_f,
        group_size         = block_size,
        w_scales_ng        = w_scales_nb,
        w_zp_ng            = w_zp_nb,
        g_mult_u16         = g_mult_nb,
        g_wzp_s8           = g_wzp_nb,
        raw_bias_fp32      = bias_fp32_nb,
    ))
    ctx.emit_post_direct_lut_if_needed(t_out, direct_nl, None)
