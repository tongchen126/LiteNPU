#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""ONNX frontend handlers for LayerNorm, RMSNorm, ReduceMean, Pow, Transpose, Softmax, and ArgMax."""

import math

import numpy as np
import onnx

from litenpu.common import (
    REDUCE_MODE_MAX,
    REDUCE_MODE_MEAN,
    REDUCE_MODE_MIN,
    REDUCE_MODE_SUM,
    TRANSPOSE_SUBOP_MAT2D,
    TRANSPOSE_SUBOP_SWAP_MID,
    ActType,
    DType,
    OpType,
    QuantScheme,
    compute_norm_epilogue_params,
    quantize_multiplier,
)
from litenpu.compiler.ir import LayerIR, TensorIR
from litenpu.compiler.onnx_frontend.context import OnnxFrontendContext
from litenpu.compiler.onnx_frontend.ops_conv_spatial import _ensure_ncl_as_nhwc
from litenpu.compiler.onnx_frontend.utils import (
    _NONLINEAR_OPS,
    _compute_clamp_bounds_for_dtype,
    _get_attr,
    _scalar_zp,
    _seq_logical_to_nhwc,
    build_lut_256,
)


# Decomposed LayerNorm & RMSNorm Subgraph Matchers -------------------------------------------------

def try_match_decomposed_layernorm(
    ctx: OnnxFrontendContext,
    mean1_node: onnx.NodeProto,
    t_src: TensorIR,
) -> tuple[float, np.ndarray | None, np.ndarray | None, str, set[int]] | None:
    """Match `ReduceMean(-1) -> Sub -> Pow(2)/Mul -> ReduceMean(-1) -> Add(eps) -> Sqrt -> Div [-> Mul(gamma)] [-> Add(beta)]`."""
    in_log = t_src.logical_shape or (t_src.orig_nchw_shape if t_src.orig_nchw_shape else t_src.shape_nhwc)
    if t_src.orig_nchw_shape is not None and (t_src.shape_nhwc[0] * t_src.shape_nhwc[1]) > 1:
        return None
    rank = len(in_log)
    ch   = t_src.shape_nhwc[2]
    if not ctx.reduce_mean_is_last_axis(mean1_node, rank):
        return None

    r_m1 = ctx.get_logical_consumers(mean1_node.output[0])
    if r_m1 is None or len(r_m1[0]) != 1 or r_m1[0][0].op_type != "Sub":
        return None
    sub_node = r_m1[0][0]
    if ctx.canonical_val(sub_node.input[0]) != t_src.name or ctx.canonical_val(sub_node.input[1]) != ctx.canonical_val(mean1_node.output[0]):
        return None

    diff_canon = ctx.canonical_val(sub_node.output[0])
    r_diff     = ctx.get_logical_consumers(sub_node.output[0])
    if r_diff is None or len(r_diff[0]) != 2:
        return None

    sq_node: onnx.NodeProto | None   = None
    norm_node: onnx.NodeProto | None = None
    for cn in r_diff[0]:
        if cn.op_type == "Pow":
            pv = ctx.scalar_const_val(cn.input[1])
            if pv is not None and math.isclose(pv, 2.0, rel_tol=1e-4):
                sq_node = cn
        elif cn.op_type == "Mul" and ctx.canonical_val(cn.input[0]) == diff_canon and ctx.canonical_val(cn.input[1]) == diff_canon:
            sq_node = cn
        elif cn.op_type in ("Div", "Mul"):
            norm_node = cn
    if sq_node is None or norm_node is None:
        return None

    r_sq = ctx.get_logical_consumers(sq_node.output[0])
    if r_sq is None or len(r_sq[0]) != 1 or not ctx.reduce_mean_is_last_axis(r_sq[0][0], rank):
        return None
    mean2_node = r_sq[0][0]

    r_m2 = ctx.get_logical_consumers(mean2_node.output[0])
    if r_m2 is None or len(r_m2[0]) != 1:
        return None
    eps_val    = 1e-5
    comp_nodes = [mean1_node, sub_node, sq_node, mean2_node]

    cur_after_var = r_m2[0][0]
    if cur_after_var.op_type == "Add":
        m2_can  = ctx.canonical_val(mean2_node.output[0])
        eps_inp = cur_after_var.input[1] if ctx.canonical_val(cur_after_var.input[0]) == m2_can else cur_after_var.input[0]
        ev      = ctx.scalar_const_val(eps_inp)
        if ev is None or ev < 0.0 or ev > 1.0:
            return None
        eps_val = ev
        comp_nodes.append(cur_after_var)
        r_add = ctx.get_logical_consumers(cur_after_var.output[0])
        if r_add is None or len(r_add[0]) != 1:
            return None
        std_stage = r_add[0][0]
    else:
        eps_val   = 0.0
        std_stage = cur_after_var

    if std_stage.op_type == "Sqrt" or (
        std_stage.op_type == "Pow" and (ctx.scalar_const_val(std_stage.input[1]) or 0.0) == 0.5
    ):
        comp_nodes.append(std_stage)
        r_std = ctx.get_logical_consumers(std_stage.output[0])
        if r_std is None or len(r_std[0]) != 1:
            return None
        if id(r_std[0][0]) == id(norm_node) and norm_node.op_type == "Div":
            if ctx.canonical_val(norm_node.input[0]) != diff_canon:
                return None
            comp_nodes.append(norm_node)
        elif r_std[0][0].op_type in ("Reciprocal", "Div") and norm_node.op_type == "Mul":
            rec_n = r_std[0][0]
            if rec_n.op_type == "Div":
                one_v = ctx.scalar_const_val(rec_n.input[0])
                if one_v is None or not math.isclose(one_v, 1.0, rel_tol=1e-4):
                    return None
            r_rec = ctx.get_logical_consumers(rec_n.output[0])
            if r_rec is None or len(r_rec[0]) != 1 or id(r_rec[0][0]) != id(norm_node):
                return None
            comp_nodes.extend([rec_n, norm_node])
        else:
            return None
    elif std_stage.op_type == "Pow" and math.isclose(ctx.scalar_const_val(std_stage.input[1]) or 0.0, -0.5, rel_tol=1e-4):
        r_rsq = ctx.get_logical_consumers(std_stage.output[0])
        if r_rsq is None or len(r_rsq[0]) != 1 or id(r_rsq[0][0]) != id(norm_node) or norm_node.op_type != "Mul":
            return None
        comp_nodes.extend([std_stage, norm_node])
    else:
        return None

    tail_node              = norm_node
    gamma_name: str | None = None
    beta_name: str | None  = None

    r_post1 = ctx.get_logical_consumers(tail_node.output[0])
    if r_post1 is not None and len(r_post1[0]) == 1 and r_post1[0][0].op_type == "Mul":
        cand_mg = r_post1[0][0]
        t_can   = ctx.canonical_val(tail_node.output[0])
        g_inp   = cand_mg.input[1] if ctx.canonical_val(cand_mg.input[0]) == t_can else cand_mg.input[0]
        if ctx.is_channel_affine_const(g_inp, ch):
            gamma_name = g_inp
            comp_nodes.append(cand_mg)
            tail_node = cand_mg

    r_post2 = ctx.get_logical_consumers(tail_node.output[0])
    if r_post2 is not None and len(r_post2[0]) == 1 and r_post2[0][0].op_type == "Add":
        cand_ab = r_post2[0][0]
        t_can   = ctx.canonical_val(tail_node.output[0])
        b_inp   = cand_ab.input[1] if ctx.canonical_val(cand_ab.input[0]) == t_can else cand_ab.input[0]
        if ctx.is_channel_affine_const(b_inp, ch) and any(
            c.op_type in ("QuantizeLinear", "Relu", "Clip", *_NONLINEAR_OPS) for c in ctx.consumers.get(cand_ab.output[0], [])
        ):
            beta_name = b_inp
            comp_nodes.append(cand_ab)
            tail_node = cand_ab

    if not any(c.op_type in ("QuantizeLinear", "Relu", "Clip", *_NONLINEAR_OPS) for c in ctx.consumers.get(tail_node.output[0], [])):
        return None

    comp_ids = {id(n) for n in comp_nodes}
    all_ids  = set(comp_ids)
    for cn in comp_nodes:
        if id(cn) == id(tail_node):
            continue
        lr = ctx.get_logical_consumers(cn.output[0])
        if lr is None or not all(id(u) in comp_ids for u in lr[0]):
            return None
        for bn in lr[1]:
            all_ids.add(id(bn))

    gamma_arr = ctx.eval_const_fp(gamma_name) if gamma_name is not None else None
    beta_arr  = ctx.eval_const_fp(beta_name)  if beta_name is not None else None
    return eps_val, gamma_arr, beta_arr, tail_node.output[0], all_ids


def try_match_decomposed_rmsnorm(
    ctx: OnnxFrontendContext,
    sq_node: onnx.NodeProto,
    t_src: TensorIR,
) -> tuple[float, np.ndarray | None, str, set[int]] | None:
    """Match `Pow(x, 2)/Mul(x, x) -> ReduceMean(-1) [-> Add(eps)] -> Sqrt/Pow(-0.5) -> Div/Mul [-> Mul(gamma)]`."""
    in_log = t_src.logical_shape or (t_src.orig_nchw_shape if t_src.orig_nchw_shape else t_src.shape_nhwc)
    if t_src.orig_nchw_shape is not None and (t_src.shape_nhwc[0] * t_src.shape_nhwc[1]) > 1:
        return None
    rank = len(in_log)
    ch   = t_src.shape_nhwc[2]

    if sq_node.op_type == "Pow":
        pv = ctx.scalar_const_val(sq_node.input[1])
        if pv is None or not math.isclose(pv, 2.0, rel_tol=1e-4) or ctx.canonical_val(sq_node.input[0]) != t_src.name:
            return None
    elif sq_node.op_type == "Mul":
        if ctx.canonical_val(sq_node.input[0]) != t_src.name or ctx.canonical_val(sq_node.input[1]) != t_src.name:
            return None
    else:
        return None

    r_sq = ctx.get_logical_consumers(sq_node.output[0])
    if r_sq is None or len(r_sq[0]) != 1 or not ctx.reduce_mean_is_last_axis(r_sq[0][0], rank):
        return None
    mean_node = r_sq[0][0]

    r_m = ctx.get_logical_consumers(mean_node.output[0])
    if r_m is None or len(r_m[0]) != 1:
        return None

    comp_nodes    = [sq_node, mean_node]
    eps_val       = 1e-5
    cur_after_m   = r_m[0][0]
    if cur_after_m.op_type == "Add":
        m_can   = ctx.canonical_val(mean_node.output[0])
        eps_inp = cur_after_m.input[1] if ctx.canonical_val(cur_after_m.input[0]) == m_can else cur_after_m.input[0]
        ev      = ctx.scalar_const_val(eps_inp)
        if ev is None or ev < 0.0 or ev > 1.0:
            return None
        eps_val = ev
        comp_nodes.append(cur_after_m)
        r_add = ctx.get_logical_consumers(cur_after_m.output[0])
        if r_add is None or len(r_add[0]) != 1:
            return None
        rms_stage = r_add[0][0]
    else:
        eps_val   = 0.0
        rms_stage = cur_after_m

    norm_node: onnx.NodeProto | None = None
    if rms_stage.op_type == "Sqrt" or (
        rms_stage.op_type == "Pow" and (ctx.scalar_const_val(rms_stage.input[1]) or 0.0) == 0.5
    ):
        comp_nodes.append(rms_stage)
        r_rms = ctx.get_logical_consumers(rms_stage.output[0])
        if r_rms is None or len(r_rms[0]) != 1:
            return None
        cand_n = r_rms[0][0]
        if cand_n.op_type == "Div" and ctx.canonical_val(cand_n.input[0]) == t_src.name:
            norm_node = cand_n
            comp_nodes.append(norm_node)
        elif cand_n.op_type in ("Reciprocal", "Div"):
            if cand_n.op_type == "Div":
                one_v = ctx.scalar_const_val(cand_n.input[0])
                if one_v is None or not math.isclose(one_v, 1.0, rel_tol=1e-4):
                    return None
            r_rec = ctx.get_logical_consumers(cand_n.output[0])
            if r_rec is None or len(r_rec[0]) != 1 or r_rec[0][0].op_type != "Mul":
                return None
            mul_n   = r_rec[0][0]
            rec_can = ctx.canonical_val(cand_n.output[0])
            other_x = mul_n.input[1] if ctx.canonical_val(mul_n.input[0]) == rec_can else mul_n.input[0]
            if ctx.canonical_val(other_x) != t_src.name:
                return None
            norm_node = mul_n
            comp_nodes.extend([cand_n, norm_node])
    elif rms_stage.op_type == "Pow" and math.isclose(ctx.scalar_const_val(rms_stage.input[1]) or 0.0, -0.5, rel_tol=1e-4):
        r_rsq = ctx.get_logical_consumers(rms_stage.output[0])
        if r_rsq is None or len(r_rsq[0]) != 1 or r_rsq[0][0].op_type != "Mul":
            return None
        mul_n   = r_rsq[0][0]
        rsq_can = ctx.canonical_val(rms_stage.output[0])
        other_x = mul_n.input[1] if ctx.canonical_val(mul_n.input[0]) == rsq_can else mul_n.input[0]
        if ctx.canonical_val(other_x) != t_src.name:
            return None
        norm_node = mul_n
        comp_nodes.extend([rms_stage, norm_node])

    if norm_node is None:
        return None

    tail_node              = norm_node
    gamma_name: str | None = None
    r_post                 = ctx.get_logical_consumers(tail_node.output[0])
    if r_post is not None and len(r_post[0]) == 1 and r_post[0][0].op_type == "Mul":
        cand_mg = r_post[0][0]
        t_can   = ctx.canonical_val(tail_node.output[0])
        g_inp   = cand_mg.input[1] if ctx.canonical_val(cand_mg.input[0]) == t_can else cand_mg.input[0]
        if ctx.is_channel_affine_const(g_inp, ch):
            gamma_name = g_inp
            comp_nodes.append(cand_mg)
            tail_node = cand_mg

    if not any(c.op_type in ("QuantizeLinear", "Relu", "Clip", *_NONLINEAR_OPS) for c in ctx.consumers.get(tail_node.output[0], [])):
        return None

    comp_ids = {id(n) for n in comp_nodes}
    all_ids  = set(comp_ids)
    for cn in comp_nodes:
        if id(cn) == id(tail_node):
            continue
        lr = ctx.get_logical_consumers(cn.output[0])
        if lr is None or not all(id(u) in comp_ids for u in lr[0]):
            return None
        for bn in lr[1]:
            all_ids.add(id(bn))

    gamma_arr = ctx.eval_const_fp(gamma_name) if gamma_name is not None else None
    return eps_val, gamma_arr, tail_node.output[0], all_ids


def emit_norm_layer(
    ctx: OnnxFrontendContext,
    *,
    lname: str,
    is_rms: bool,
    t_src: TensorIR,
    eps_val: float,
    gamma_arr: np.ndarray | None,
    beta_arr: np.ndarray | None,
    raw_out_name: str,
) -> None:
    """Emit a canonical `OpType.LAYERNORM` or `OpType.RMSNORM` `LayerIR`."""
    in_h, in_w, in_c = t_src.shape_nhwc
    in_sc            = float(t_src.scale.reshape(-1)[0])
    in_zp            = int(t_src.zero_point)
    in_log           = t_src.logical_shape or (in_h, in_w, in_c)

    t_out, act_type, clip_fp, direct_nl = ctx.consume_output_qdq_and_activation(
        raw_out_name,
        orig_nchw_hint     = t_src.orig_nchw_shape,
        fallback_nhwc      = t_src.shape_nhwc,
        logical_shape_hint = in_log,
    )
    out_sc     = float(t_out.scale.reshape(-1)[0])
    out_zp     = int(t_out.zero_point)
    cmin, cmax = _compute_clamp_bounds_for_dtype(t_out.dtype, act_type, out_sc, out_zp, clip_fp)

    eps_q16, gamma_q16, beta_q16 = compute_norm_epilogue_params(
        in_scale     = in_sc,
        out_scale    = out_sc,
        eps          = eps_val,
        gamma        = gamma_arr,
        beta         = None if is_rms else beta_arr,
        num_channels = in_c,
    )
    g_fp = (
        np.broadcast_to(np.asarray(gamma_arr, dtype=np.float32).reshape(-1), (in_c,)).copy()
        if gamma_arr is not None else np.ones((in_c,), dtype=np.float32)
    )
    b_fp = (
        None if is_rms else (
            np.broadcast_to(np.asarray(beta_arr, dtype=np.float32).reshape(-1), (in_c,)).copy()
            if beta_arr is not None else np.zeros((in_c,), dtype=np.float32)
        )
    )
    batch_cnt = int(np.prod(in_log[:-2])) if len(in_log) >= 4 else (int(in_log[0]) if len(in_log) == 3 else 1)

    ctx.layers.append(LayerIR(
        name         = lname,
        op_type      = OpType.RMSNORM if is_rms else OpType.LAYERNORM,
        inputs       = [t_src.name],
        output       = t_out.name,
        act_type     = act_type,
        in_dtype     = t_src.dtype,
        out_dtype    = t_out.dtype,
        quant_scheme = t_out.quant_scheme,
        in_h         = in_h,
        in_w         = in_w,
        in_c         = in_c,
        out_h        = in_h,
        out_w        = in_w,
        out_c        = in_c,
        in_zp        = in_zp,
        out_zp       = out_zp,
        clamp_min    = cmin,
        clamp_max    = cmax,
        in1_scale    = in_sc,
        out_scale    = out_sc,
        batch_count  = batch_cnt,
        eps          = float(eps_val),
        norm_eps     = float(eps_val),
        norm_gamma   = g_fp,
        norm_beta    = b_fp,
        eps_q16      = int(eps_q16),
        gamma_q16    = gamma_q16,
        beta_q16     = None if is_rms else beta_q16,
    ))
    ctx.emit_post_direct_lut_if_needed(t_out, direct_nl, t_src.orig_nchw_shape)


# Node Handlers ------------------------------------------------------------------------------------

def handle_norm_node(ctx: OnnxFrontendContext, node: onnx.NodeProto) -> None:
    """Lower fused `LayerNormalization`, `SimplifiedLayerNormalization`, or `RMSNormalization`."""
    op = node.op_type
    ctx.consumed_nodes.add(id(node))
    t_in      = ctx.ensure_row_major_tensor(ctx.tensors[ctx.alias_to_ir[node.input[0]]])
    in_log    = t_in.logical_shape or (t_in.orig_nchw_shape if t_in.orig_nchw_shape else t_in.shape_nhwc)
    rank      = len(in_log)
    axis_attr = int(_get_attr(node, "axis", -1))
    norm_axis = axis_attr + rank if axis_attr < 0 else axis_attr
    if norm_axis != (rank - 1) or (
        t_in.orig_nchw_shape is not None and (t_in.shape_nhwc[0] * t_in.shape_nhwc[1]) > 1
    ):
        raise ValueError(
            f"{op} '{node.name}' only supports normalizing the last channel axis "
            f"(got axis={axis_attr} on shape {in_log})."
        )
    eps_val   = float(_get_attr(node, "epsilon", 1e-5))
    gamma_arr = ctx.eval_const_fp(node.input[1]) if len(node.input) > 1 and node.input[1] else None
    is_rms    = op in ("SimplifiedLayerNormalization", "RMSNormalization")
    beta_arr  = (
        ctx.eval_const_fp(node.input[2])
        if (not is_rms and len(node.input) > 2 and node.input[2])
        else None
    )
    emit_norm_layer(
        ctx,
        lname        = node.name or f"{'rmsnorm' if is_rms else 'layernorm'}_{len(ctx.layers)}",
        is_rms       = is_rms,
        t_src        = t_in,
        eps_val      = eps_val,
        gamma_arr    = gamma_arr,
        beta_arr     = beta_arr,
        raw_out_name = node.output[0],
    )


def handle_groupnorm_node(ctx: OnnxFrontendContext, node: onnx.NodeProto) -> None:
    """Lower `GroupNormalization` or `InstanceNormalization` into `OpType.GROUPNORM` (100% pure integer)."""
    op = node.op_type
    ctx.consumed_nodes.add(id(node))
    t_in_raw         = ctx.ensure_row_major_tensor(ctx.tensors[ctx.alias_to_ir[node.input[0]]])
    t_in, _          = _ensure_ncl_as_nhwc(ctx, t_in_raw)
    in_h, in_w, in_c = t_in.shape_nhwc
    in_sc            = float(t_in.scale.reshape(-1)[0])
    in_zp            = int(t_in.zero_point)
    eps_val          = float(_get_attr(node, "epsilon", 1e-5))

    if op == "InstanceNormalization":
        num_groups = in_c
    else:
        num_groups = int(_get_attr(node, "num_groups", 1))
        if num_groups <= 0 or (in_c % num_groups) != 0:
            raise ValueError(f"GroupNormalization '{node.name}' invalid num_groups={num_groups} for C={in_c}.")

    # ONNX GroupNormalization used 1-D (num_groups,) scale/bias in opset 18-20 and switched
    # to per-channel 1-D (C,) in opset >= 21; InstanceNormalization always uses 1-D (C,).
    if op == "GroupNormalization" and ctx.opset_version < 21:
        exp_shape = (num_groups,)
        expand_rep = in_c // num_groups
    else:
        exp_shape = (in_c,)
        expand_rep = 1

    def _resolve_gn_param(inp_idx: int, param_label: str, default_fill: float) -> np.ndarray:
        if len(node.input) <= inp_idx or not node.input[inp_idx]:
            return np.full((in_c,), default_fill, dtype=np.float64)
        arr = np.asarray(ctx.eval_const_fp(node.input[inp_idx]), dtype=np.float64)
        if arr.ndim != 1 or arr.shape != exp_shape:
            raise ValueError(
                f"{op} '{node.name}' (opset {ctx.opset_version}) requires 1-D {param_label} "
                f"with shape {exp_shape}, got shape {arr.shape}."
            )
        return np.repeat(arr, expand_rep) if expand_rep > 1 else arr.copy()

    gamma_c = _resolve_gn_param(1, "scale", 1.0)
    beta_c  = _resolve_gn_param(2, "bias",  0.0)

    out_cons = ctx.consumers.get(node.output[0], [])
    if any(c.op_type in ("QuantizeLinear", "Relu", "Clip", *_NONLINEAR_OPS) for c in out_cons):
        t_out, act_type, clip_fp, direct_nl = ctx.consume_output_qdq_and_activation(
            node.output[0],
            orig_nchw_hint     = t_in.orig_nchw_shape,
            fallback_nhwc      = t_in.shape_nhwc,
            logical_shape_hint = t_in.logical_shape,
        )
    else:
        t_out, act_type, clip_fp = ctx.consume_optional_passthrough_qdq(
            node.output[0],
            t_in,
            t_in.shape_nhwc,
            t_in.orig_nchw_shape,
            logical_shape_hint = t_in.logical_shape,
        )
        direct_nl = None

    out_sc     = float(t_out.scale.reshape(-1)[0])
    out_zp     = int(t_out.zero_point)
    cmin, cmax = _compute_clamp_bounds_for_dtype(t_out.dtype, act_type, out_sc, out_zp, clip_fp)
    eps_q16, gamma_q16, beta_q16 = compute_norm_epilogue_params(
        in_scale     = in_sc,
        out_scale    = out_sc,
        eps          = eps_val,
        gamma        = gamma_c,
        beta         = beta_c,
        num_channels = in_c,
    )
    ctx.layers.append(LayerIR(
        name         = node.name or f"groupnorm_{len(ctx.layers)}",
        op_type      = OpType.GROUPNORM,
        inputs       = [t_in.name],
        output       = t_out.name,
        act_type     = act_type,
        in_dtype     = t_in.dtype,
        out_dtype    = t_out.dtype,
        quant_scheme = t_out.quant_scheme,
        in_h         = in_h,
        in_w         = in_w,
        in_c         = in_c,
        out_h        = in_h,
        out_w        = in_w,
        out_c        = in_c,
        group        = num_groups,
        in_zp        = in_zp,
        out_zp       = out_zp,
        clamp_min    = cmin,
        clamp_max    = cmax,
        in1_scale    = in_sc,
        out_scale    = out_sc,
        eps          = float(eps_val),
        norm_eps     = float(eps_val),
        norm_gamma   = gamma_c.astype(np.float32),
        norm_beta    = beta_c.astype(np.float32),
        eps_q16      = int(eps_q16),
        gamma_q16    = gamma_q16,
        beta_q16     = beta_q16,
    ))
    ctx.emit_post_direct_lut_if_needed(t_out, direct_nl, t_in.orig_nchw_shape)


def handle_reduce_node(ctx: OnnxFrontendContext, node: onnx.NodeProto) -> None:
    """Lower `ReduceMean` / `ReduceMax` / `ReduceMin` / `ReduceSum` (LayerNorm, GAP/GMP, or `REDUCE_OP`)."""
    op   = node.op_type
    t_in = ctx.ensure_row_major_tensor(ctx.tensors[ctx.alias_to_ir[node.input[0]]])
    if op == "ReduceMean":
        ln_match = try_match_decomposed_layernorm(ctx, node, t_in)
        if ln_match is not None:
            eps_val, gamma_arr, beta_arr, tail_out, sub_ids = ln_match
            ctx.consumed_nodes.update(sub_ids)
            emit_norm_layer(
                ctx,
                lname        = node.name or f"layernorm_{len(ctx.layers)}",
                is_rms       = False,
                t_src        = t_in,
                eps_val      = eps_val,
                gamma_arr    = gamma_arr,
                beta_arr     = beta_arr,
                raw_out_name = tail_out,
            )
            return

    ctx.consumed_nodes.add(id(node))
    in_h, in_w, in_c = t_in.shape_nhwc
    in_sc            = float(t_in.scale.reshape(-1)[0])
    in_zp            = int(t_in.zero_point)
    is_ncl_3d        = (t_in.orig_nchw_shape is not None and t_in.logical_shape is not None and len(t_in.logical_shape) == 3)
    in_log           = (
        (1, in_c, in_w) if is_ncl_3d
        else (t_in.orig_nchw_shape if t_in.orig_nchw_shape is not None else (t_in.logical_shape or t_in.shape_nhwc))
    )
    rank             = len(in_log)
    keepdims         = int(_get_attr(node, "keepdims", 1))
    noop_empty       = int(_get_attr(node, "noop_with_empty_axes", 0))

    if len(node.input) > 1 and node.input[1] and node.input[1] in ctx.consts:
        raw_axes = [int(a) for a in ctx.consts[node.input[1]].reshape(-1)]
        rm_axes  = sorted((a + rank if a < 0 else a) for a in raw_axes)
    else:
        axes_a = _get_attr(node, "axes", None)
        if axes_a is None:
            rm_axes = [] if noop_empty else list(range(rank))
        else:
            rm_axes = sorted((int(a) + rank if int(a) < 0 else int(a)) for a in axes_a)

    # Map ONNX axes -> NHWC axis mask (bit 0 = H, bit 1 = W, bit 2 = C).
    axis_mask = 0
    if is_ncl_3d:
        for ax in rm_axes:
            if ax == 1:
                axis_mask |= 4
            elif ax == 2:
                axis_mask |= 2
            elif ax == 0 and in_log[0] == 1:
                pass
            else:
                raise ValueError(f"Unsupported 3D NCL {op} axis={ax} on shape {in_log} ('{node.name}').")
    elif t_in.orig_nchw_shape is not None:
        for ax in rm_axes:
            if ax == 1:
                axis_mask |= 4
            elif ax == 2:
                axis_mask |= 1
            elif ax == 3:
                axis_mask |= 2
            elif ax == 0 and in_log[0] == 1:
                pass
            else:
                raise ValueError(f"Unsupported NCHW {op} axis={ax} on shape {in_log} ('{node.name}').")
    else:
        for ax in rm_axes:
            if rank == 1:
                if ax == 0:
                    axis_mask |= 4
            elif rank == 2:
                if in_log[0] == 1:
                    if ax == 1:
                        axis_mask |= 4
                else:
                    if ax == 0:
                        axis_mask |= 2
                    elif ax == 1:
                        axis_mask |= 4
            elif rank == 3:
                if ax in (0, 1, 2):
                    axis_mask |= (1 << ax)
            elif rank == 4 and in_log[0] == 1:
                if ax in (1, 2, 3):
                    axis_mask |= (1 << (ax - 1))
            else:
                raise ValueError(f"Unsupported {op} rank={rank} axis={ax} on shape {in_log} ('{node.name}').")

    out_h    = 1 if (axis_mask & 1) else in_h
    out_w    = 1 if (axis_mask & 2) else in_w
    out_c    = 1 if (axis_mask & 4) else in_c
    out_nhwc = (out_h, out_w, out_c)

    if is_ncl_3d:
        orig_hint = (1, out_c, 1, out_w) if keepdims else None
        out_log   = (1, out_c, out_w) if keepdims else tuple(
            int(in_log[i]) for i in range(rank) if i not in rm_axes
        ) or (1,)
    elif t_in.orig_nchw_shape is not None:
        orig_hint = (1, out_c, out_h, out_w) if keepdims else None
        out_log   = (1, out_c, out_h, out_w) if keepdims else tuple(
            int(in_log[i]) for i in range(rank) if i not in rm_axes
        ) or (1,)
    else:
        orig_hint = None
        if keepdims:
            out_log = tuple(1 if i in rm_axes else int(in_log[i]) for i in range(rank))
        else:
            out_log = tuple(int(in_log[i]) for i in range(rank) if i not in rm_axes) or (1,)

    t_out, act_type, clip_fp = ctx.consume_optional_passthrough_qdq(
        node.output[0], t_in, out_nhwc, orig_hint, logical_shape_hint=out_log,
    )
    out_sc     = float(t_out.scale.reshape(-1)[0])
    out_zp     = int(t_out.zero_point)
    cmin, cmax = _compute_clamp_bounds_for_dtype(t_out.dtype, act_type, out_sc, out_zp, clip_fp)

    # Fast HW path for spatial GAP (`ReduceMean`) and spatial GMP (`ReduceMax`) when reducing H,W (not C).
    is_spatial_gap_or_gmp = (
        (axis_mask == 3) or
        (axis_mask == 2 and in_h == 1 and out_c == in_c)
    )
    if op == "ReduceMean" and is_spatial_gap_or_gmp:
        kh, kw = (in_h, in_w) if axis_mask == 3 else (1, in_w)
        ctx.layers.append(LayerIR(
            name              = node.name or f"mean_pool_{len(ctx.layers)}",
            op_type           = OpType.GLOBAL_AVGPOOL2D,
            inputs            = [t_in.name],
            output            = t_out.name,
            act_type          = act_type,
            in_dtype          = t_in.dtype,
            out_dtype         = t_out.dtype,
            quant_scheme      = t_out.quant_scheme,
            in_h              = in_h,
            in_w              = in_w,
            in_c              = in_c,
            out_h             = 1,
            out_w             = 1,
            out_c             = in_c,
            kernel_shape      = (kh, kw),
            strides           = (1, 1),
            dilations         = (1, 1),
            pads              = (0, 0, 0, 0),
            count_include_pad = True,
            in_zp             = in_zp,
            out_zp            = out_zp,
            clamp_min         = cmin,
            clamp_max         = cmax,
            in1_scale         = in_sc,
            out_scale         = out_sc,
        ))
        return

    if op == "ReduceMax" and is_spatial_gap_or_gmp and in_h >= 1 and in_w >= 1 and axis_mask == 3:
        ctx.layers.append(LayerIR(
            name         = node.name or f"max_pool_{len(ctx.layers)}",
            op_type      = OpType.GLOBAL_MAXPOOL2D,
            inputs       = [t_in.name],
            output       = t_out.name,
            act_type     = act_type,
            in_dtype     = t_in.dtype,
            out_dtype    = t_out.dtype,
            quant_scheme = t_out.quant_scheme,
            in_h         = in_h,
            in_w         = in_w,
            in_c         = in_c,
            out_h        = 1,
            out_w        = 1,
            out_c        = in_c,
            kernel_shape = (in_h, in_w),
            strides      = (1, 1),
            dilations    = (1, 1),
            pads         = (0, 0, 0, 0),
            in_zp        = in_zp,
            out_zp       = out_zp,
            clamp_min    = cmin,
            clamp_max    = cmax,
            in1_scale    = in_sc,
            out_scale    = out_sc,
        ))
        return

    mode_map = {
        "ReduceMean": REDUCE_MODE_MEAN,
        "ReduceMax":  REDUCE_MODE_MAX,
        "ReduceMin":  REDUCE_MODE_MIN,
        "ReduceSum":  REDUCE_MODE_SUM,
    }
    rmode = mode_map[op]
    count = (in_h if (axis_mask & 1) else 1) * (in_w if (axis_mask & 2) else 1) * (in_c if (axis_mask & 4) else 1)
    if rmode == REDUCE_MODE_MEAN:
        denom    = max(1, count)
        m_s, r_s = quantize_multiplier(np.array([(in_sc / out_sc) / float(denom)], dtype=np.float64))
        eff_b    = -denom * in_zp
    elif rmode == REDUCE_MODE_SUM:
        m_s, r_s = quantize_multiplier(np.array([in_sc / out_sc], dtype=np.float64))
        eff_b    = -count * in_zp
    else:
        m_s, r_s = quantize_multiplier(np.array([in_sc / out_sc], dtype=np.float64))
        eff_b    = -in_zp

    ctx.layers.append(LayerIR(
        name               = node.name or f"reduce_{len(ctx.layers)}",
        op_type            = OpType.REDUCE_OP,
        inputs             = [t_in.name],
        output             = t_out.name,
        act_type           = act_type,
        in_dtype           = t_in.dtype,
        out_dtype          = t_out.dtype,
        quant_scheme       = t_out.quant_scheme,
        in_h               = in_h,
        in_w               = in_w,
        in_c               = in_c,
        out_h              = out_h,
        out_w              = out_w,
        out_c              = out_c,
        in_zp              = in_zp,
        out_zp             = out_zp,
        clamp_min          = cmin,
        clamp_max          = cmax,
        effective_bias_i32 = np.array([eff_b], dtype=np.int32),
        mult_i32           = m_s.astype(np.int32),
        rshift_u8          = r_s.astype(np.uint8),
        reduce_mode        = rmode,
        reduce_axis_mask   = axis_mask,
        in1_scale          = in_sc,
        out_scale          = out_sc,
    ))


handle_reduce_mean_node = handle_reduce_node


def handle_pow_node(ctx: OnnxFrontendContext, node: onnx.NodeProto) -> None:
    """Lower decomposed RMSNorm anchored at `Pow(x, 2)` or standalone scalar `Pow` via 256B LUT."""
    t_in      = ctx.ensure_row_major_tensor(ctx.tensors[ctx.alias_to_ir[node.input[0]]])
    rms_match = try_match_decomposed_rmsnorm(ctx, node, t_in)
    if rms_match is not None:
        eps_val, gamma_arr, tail_out, sub_ids = rms_match
        ctx.consumed_nodes.update(sub_ids)
        emit_norm_layer(
            ctx,
            lname        = node.name or f"rmsnorm_{len(ctx.layers)}",
            is_rms       = True,
            t_src        = t_in,
            eps_val      = eps_val,
            gamma_arr    = gamma_arr,
            beta_arr     = None,
            raw_out_name = tail_out,
        )
        return

    p_val = ctx.scalar_const_val(node.input[1]) if len(node.input) > 1 else None
    if p_val is None:
        raise ValueError(f"Unsupported non-scalar Pow on node '{node.name}'.")
    ctx.consumed_nodes.add(id(node))
    in_h, in_w, in_c         = t_in.shape_nhwc
    in_sc                    = float(t_in.scale.reshape(-1)[0])
    in_zp                    = int(t_in.zero_point)
    t_out, act_type, clip_fp, _ = ctx.consume_output_qdq_and_activation(
        node.output[0], t_in.orig_nchw_shape, t_in.shape_nhwc, logical_shape_hint=t_in.logical_shape,
    )
    out_sc     = float(t_out.scale.reshape(-1)[0])
    out_zp     = int(t_out.zero_point)
    cmin, cmax = _compute_clamp_bounds_for_dtype(t_out.dtype, act_type, out_sc, out_zp, clip_fp)
    lut        = build_lut_256(lambda x, pv=p_val: np.power(x, pv), t_in.dtype, in_sc, in_zp, t_out.dtype, out_sc, out_zp, cmin, cmax)
    ctx.layers.append(LayerIR(
        name         = node.name or f"pow_lut_{len(ctx.layers)}",
        op_type      = OpType.LUT_ACT,
        inputs       = [t_in.name],
        output       = t_out.name,
        in_dtype     = t_in.dtype,
        out_dtype    = t_out.dtype,
        quant_scheme = t_out.quant_scheme,
        in_h         = in_h,
        in_w         = in_w,
        in_c         = in_c,
        out_h        = in_h,
        out_w        = in_w,
        out_c        = in_c,
        in_zp        = in_zp,
        out_zp       = out_zp,
        clamp_min    = t_out.dtype.qmin_qmax[0],
        clamp_max    = t_out.dtype.qmin_qmax[1],
        lut_bytes    = lut,
        in1_scale    = in_sc,
        out_scale    = out_sc,
    ))


def handle_transpose_node(ctx: OnnxFrontendContext, node: onnx.NodeProto) -> None:
    """Lower `Transpose` (zero-copy NCHW/NHWC aliases, RHS MatMul fold, `MAT2D`, `SWAP_MID`)."""
    ctx.consumed_nodes.add(id(node))
    t_in_raw  = ctx.tensors[ctx.alias_to_ir[node.input[0]]]
    raw_out   = node.output[0]
    perm_attr = _get_attr(node, "perm", None)

    def _try_fold_into_matmul_rhs(src_ir_t: TensorIR, trans_out_name: str) -> bool:
        if trans_out_name in ctx.graph_out_names:
            return False
        c_list = ctx.consumers.get(trans_out_name, [])
        if len(c_list) != 1:
            return False
        c0 = c_list[0]
        if c0.op_type == "MatMul" and c0.input[1] == trans_out_name and c0.input[0] != trans_out_name:
            ctx.folded_rhs_transpose[trans_out_name] = src_ir_t.name
            return True
        if c0.op_type == "QLinearMatMul" and c0.input[3] == trans_out_name and c0.input[0] != trans_out_name:
            ctx.folded_rhs_transpose[trans_out_name] = src_ir_t.name
            return True
        if c0.op_type == "DequantizeLinear" and c0.output[0] not in ctx.graph_out_names:
            dq_c = ctx.consumers.get(c0.output[0], [])
            if len(dq_c) == 1 and dq_c[0].op_type == "MatMul" and dq_c[0].input[1] == c0.output[0] and dq_c[0].input[0] != c0.output[0]:
                ctx.consumed_nodes.add(id(c0))
                ctx.folded_rhs_transpose[c0.output[0]] = src_ir_t.name
                return True
        if c0.op_type == "QuantizeLinear" and c0.output[0] not in ctx.graph_out_names:
            q_out_t = c0.output[0]
            q_cons  = ctx.consumers.get(q_out_t, [])
            if len(q_cons) == 1 and q_cons[0].op_type == "DequantizeLinear" and q_cons[0].output[0] not in ctx.graph_out_names:
                dq_n    = q_cons[0]
                dq_cons = ctx.consumers.get(dq_n.output[0], [])
                if len(dq_cons) == 1 and dq_cons[0].op_type == "MatMul" and dq_cons[0].input[1] == dq_n.output[0] and dq_cons[0].input[0] != dq_n.output[0]:
                    ctx.consumed_nodes.add(id(c0))
                    ctx.consumed_nodes.add(id(dq_n))
                    sc_a, zp_a, dt_a = ctx.get_qparams(c0.input[1], c0.input[2] if len(c0.input) > 2 else None, q_out_t)
                    out_sc_t = float(sc_a.reshape(-1)[0])
                    out_zp_t = _scalar_zp(zp_a, q_out_t)
                    in_sc_t  = float(src_ir_t.scale.reshape(-1)[0])
                    in_zp_t  = int(src_ir_t.zero_point)
                    if dt_a != src_ir_t.dtype or out_zp_t != in_zp_t or not np.isclose(in_sc_t, out_sc_t, rtol=1e-5, atol=1e-7):
                        resc_name = f"{q_out_t}__bmm_rhs_resc"
                        out_sch   = QuantScheme.PER_TENSOR_SYM if (dt_a == DType.INT8 and out_zp_t == 0) else QuantScheme.PER_TENSOR_AFFINE
                        t_resc    = TensorIR(
                            name          = resc_name,
                            shape_nhwc    = src_ir_t.shape_nhwc,
                            dtype         = dt_a,
                            quant_scheme  = out_sch,
                            scale         = np.array(out_sc_t, dtype=np.float32),
                            zero_point    = out_zp_t,
                            logical_shape = src_ir_t.logical_shape,
                        )
                        ctx.tensors[resc_name] = t_resc
                        lut_r          = build_lut_256(lambda x: x, src_ir_t.dtype, in_sc_t, in_zp_t, dt_a, out_sc_t, out_zp_t)
                        sh, sw, sc_c   = src_ir_t.shape_nhwc
                        ctx.layers.append(LayerIR(
                            name         = f"{node.name or 'trans'}_rhs_lut",
                            op_type      = OpType.LUT_ACT,
                            inputs       = [src_ir_t.name],
                            output       = resc_name,
                            in_dtype     = src_ir_t.dtype,
                            out_dtype    = dt_a,
                            quant_scheme = out_sch,
                            in_h         = sh,
                            in_w         = sw,
                            in_c         = sc_c,
                            out_h        = sh,
                            out_w        = sw,
                            out_c        = sc_c,
                            in_zp        = in_zp_t,
                            out_zp       = out_zp_t,
                            clamp_min    = dt_a.qmin_qmax[0],
                            clamp_max    = dt_a.qmin_qmax[1],
                            lut_bytes    = lut_r,
                            in1_scale    = in_sc_t,
                            out_scale    = out_sc_t,
                        ))
                        ctx.folded_rhs_transpose[dq_n.output[0]] = resc_name
                    else:
                        ctx.folded_rhs_transpose[dq_n.output[0]] = src_ir_t.name
                    return True
        return False

    if t_in_raw.nchw_flattened_cs:
        in_rk_cs = len(t_in_raw.logical_shape) if t_in_raw.logical_shape is not None else 3
        perm     = [int(p) for p in perm_attr] if perm_attr is not None else list(reversed(range(in_rk_cs)))
        if (in_rk_cs == 3 and perm == [0, 2, 1]) or (in_rk_cs == 2 and perm == [1, 0]):
            _, s_len, c_len            = t_in_raw.shape_nhwc
            out_nhwc                   = (1, s_len, c_len)
            out_log                    = (1, s_len, c_len) if in_rk_cs == 3 else (s_len, c_len)
            t_final, act_type, clip_fp = ctx.consume_optional_passthrough_qdq(
                raw_out, t_in_raw, out_nhwc, None, logical_shape_hint=out_log,
            )
            t_final.nchw_flattened_cs  = False
            t_op_out, post_lut         = ctx.split_rescaled_layout_output(t_in_raw, t_final, act_type, clip_fp)
            t_op_out.nchw_flattened_cs = False
            lname                      = node.name or f"vit_patch_alias_{len(ctx.layers)}"
            ctx.layers.append(LayerIR(
                name         = lname,
                op_type      = OpType.FLATTEN_RESHAPE,
                inputs       = [t_in_raw.name],
                output       = t_op_out.name,
                in_dtype     = t_in_raw.dtype,
                out_dtype    = t_op_out.dtype,
                quant_scheme = t_op_out.quant_scheme,
                in_h         = 1,
                in_w         = s_len,
                in_c         = c_len,
                out_h        = 1,
                out_w        = s_len,
                out_c        = c_len,
                in_zp        = int(t_in_raw.zero_point),
                out_zp       = int(t_op_out.zero_point),
                in1_scale    = float(t_in_raw.scale.reshape(-1)[0]),
                out_scale    = float(t_op_out.scale.reshape(-1)[0]),
            ))
            ctx.emit_trailing_rescale_lut(lname, t_op_out, post_lut)
            return

    t_in             = ctx.ensure_row_major_tensor(t_in_raw)
    in_h, in_w, in_c = t_in.shape_nhwc

    if t_in.orig_nchw_shape is not None:
        _, orig_c, orig_h, orig_w = t_in.orig_nchw_shape
        perm = [int(p) for p in perm_attr] if perm_attr is not None else [3, 2, 1, 0]
        if perm == [0, 2, 3, 1]:
            out_nhwc                   = (orig_h, orig_w, orig_c)
            out_log                    = (1, orig_h, orig_w, orig_c)
            t_final, act_type, clip_fp = ctx.consume_optional_passthrough_qdq(
                raw_out, t_in, out_nhwc, None, logical_shape_hint=out_log,
            )
            t_op_out, post_lut = ctx.split_rescaled_layout_output(t_in, t_final, act_type, clip_fp)
            lname              = node.name or f"nchw_to_nhwc_alias_{len(ctx.layers)}"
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
                out_h        = orig_h,
                out_w        = orig_w,
                out_c        = orig_c,
                in_zp        = int(t_in.zero_point),
                out_zp       = int(t_op_out.zero_point),
                in1_scale    = float(t_in.scale.reshape(-1)[0]),
                out_scale    = float(t_op_out.scale.reshape(-1)[0]),
            ))
            ctx.emit_trailing_rescale_lut(lname, t_op_out, post_lut)
            return
        if perm == [0, 1, 3, 2]:
            out_nhwc                   = (orig_w, orig_h, orig_c)
            orig_hint                  = (1, orig_c, orig_w, orig_h)
            t_final, act_type, clip_fp = ctx.consume_optional_passthrough_qdq(raw_out, t_in, out_nhwc, orig_hint)
            t_op_out, post_lut         = ctx.split_rescaled_layout_output(t_in, t_final, act_type, clip_fp)
            lname                      = node.name or f"transpose_hw_{len(ctx.layers)}"
            ctx.layers.append(LayerIR(
                name            = lname,
                op_type         = OpType.TRANSPOSE_2D,
                inputs          = [t_in.name],
                output          = t_op_out.name,
                in_dtype        = t_in.dtype,
                out_dtype       = t_op_out.dtype,
                quant_scheme    = t_op_out.quant_scheme,
                in_h            = orig_h,
                in_w            = orig_w,
                in_c            = orig_c,
                out_h           = orig_w,
                out_w           = orig_h,
                out_c           = orig_c,
                in_zp           = int(t_in.zero_point),
                out_zp          = int(t_op_out.zero_point),
                transpose_subop = TRANSPOSE_SUBOP_SWAP_MID,
                batch_count     = 1,
                swap_d1         = orig_h,
                swap_d2         = orig_w,
                in1_scale       = float(t_in.scale.reshape(-1)[0]),
                out_scale       = float(t_op_out.scale.reshape(-1)[0]),
            ))
            ctx.emit_trailing_rescale_lut(lname, t_op_out, post_lut)
            return
        raise ValueError(f"Unsupported Transpose perm={perm} on 4D NCHW tensor {t_in.orig_nchw_shape}.")

    in_log  = t_in.logical_shape or t_in.shape_nhwc
    rank    = len(in_log)
    perm    = [int(p) for p in perm_attr] if perm_attr is not None else list(reversed(range(rank)))
    out_log = tuple(int(in_log[p]) for p in perm)

    if perm == list(range(rank)):
        out_nhwc                   = _seq_logical_to_nhwc(out_log)
        t_final, act_type, clip_fp = ctx.consume_optional_passthrough_qdq(
            raw_out, t_in, out_nhwc, None, logical_shape_hint=out_log,
        )
        t_op_out, post_lut = ctx.split_rescaled_layout_output(t_in, t_final, act_type, clip_fp)
        lname              = node.name or f"transpose_id_{len(ctx.layers)}"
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

    elif rank >= 2 and perm == (list(range(rank - 2)) + [rank - 1, rank - 2]):
        if _try_fold_into_matmul_rhs(t_in, raw_out):
            return

        batch_cnt = int(np.prod(in_log[:-2])) if rank > 2 else 1
        m_dim     = int(in_log[-2])
        n_dim     = int(in_log[-1])
        out_nhwc  = _seq_logical_to_nhwc(out_log)
        in_h_t    = batch_cnt if batch_cnt > 1 else 1
        in_w_t    = m_dim
        out_h_t   = batch_cnt if batch_cnt > 1 else 1
        out_w_t   = n_dim
        if out_nhwc != (out_h_t, out_w_t, m_dim):
            out_h_t, out_w_t = out_nhwc[0], out_nhwc[1]

        t_final, act_type, clip_fp = ctx.consume_optional_passthrough_qdq(
            raw_out, t_in, out_nhwc, None, logical_shape_hint=out_log,
        )
        t_op_out, post_lut = ctx.split_rescaled_layout_output(t_in, t_final, act_type, clip_fp)
        lname              = node.name or f"transpose_mat2d_{len(ctx.layers)}"
        ctx.layers.append(LayerIR(
            name            = lname,
            op_type         = OpType.TRANSPOSE_2D,
            inputs          = [t_in.name],
            output          = t_op_out.name,
            in_dtype        = t_in.dtype,
            out_dtype       = t_op_out.dtype,
            quant_scheme    = t_op_out.quant_scheme,
            in_h            = in_h_t,
            in_w            = in_w_t,
            in_c            = n_dim,
            out_h           = out_h_t,
            out_w           = out_w_t,
            out_c           = m_dim,
            in_zp           = int(t_in.zero_point),
            out_zp          = int(t_op_out.zero_point),
            transpose_subop = TRANSPOSE_SUBOP_MAT2D,
            batch_count     = batch_cnt,
            in1_scale       = float(t_in.scale.reshape(-1)[0]),
            out_scale       = float(t_op_out.scale.reshape(-1)[0]),
        ))
        ctx.emit_trailing_rescale_lut(lname, t_op_out, post_lut)

    elif rank == 4 and perm == [0, 2, 1, 3]:
        b_dim, d1_dim, d2_dim, c_dim = (int(x) for x in in_log)
        out_nhwc                     = (b_dim * d2_dim, d1_dim, c_dim)
        t_final, act_type, clip_fp   = ctx.consume_optional_passthrough_qdq(
            raw_out, t_in, out_nhwc, None, logical_shape_hint=out_log,
        )
        t_op_out, post_lut = ctx.split_rescaled_layout_output(t_in, t_final, act_type, clip_fp)
        lname              = node.name or f"transpose_swapmid_{len(ctx.layers)}"
        ctx.layers.append(LayerIR(
            name            = lname,
            op_type         = OpType.TRANSPOSE_2D,
            inputs          = [t_in.name],
            output          = t_op_out.name,
            in_dtype        = t_in.dtype,
            out_dtype       = t_op_out.dtype,
            quant_scheme    = t_op_out.quant_scheme,
            in_h            = b_dim * d1_dim,
            in_w            = d2_dim,
            in_c            = c_dim,
            out_h           = b_dim * d2_dim,
            out_w           = d1_dim,
            out_c           = c_dim,
            in_zp           = int(t_in.zero_point),
            out_zp          = int(t_op_out.zero_point),
            transpose_subop = TRANSPOSE_SUBOP_SWAP_MID,
            batch_count     = b_dim,
            swap_d1         = d1_dim,
            swap_d2         = d2_dim,
            in1_scale       = float(t_in.scale.reshape(-1)[0]),
            out_scale       = float(t_op_out.scale.reshape(-1)[0]),
        ))
        ctx.emit_trailing_rescale_lut(lname, t_op_out, post_lut)

    elif rank == 4 and perm == [0, 2, 3, 1]:
        b_dim, d1_dim, d2_dim, d3_dim = (int(x) for x in in_log)
        mid_k_name                    = f"{raw_out}__swapmid_{len(ctx.tensors)}"
        t_mid_k                       = TensorIR(
            name          = mid_k_name,
            shape_nhwc    = (b_dim * d2_dim, d1_dim, d3_dim),
            dtype         = t_in.dtype,
            quant_scheme  = t_in.quant_scheme,
            scale         = t_in.scale.copy(),
            zero_point    = int(t_in.zero_point),
            logical_shape = (b_dim, d2_dim, d1_dim, d3_dim),
        )
        if _try_fold_into_matmul_rhs(t_mid_k, raw_out):
            ctx.tensors[mid_k_name] = t_mid_k
            ctx.layers.append(LayerIR(
                name            = f"{node.name or 'transpose'}_swapmid",
                op_type         = OpType.TRANSPOSE_2D,
                inputs          = [t_in.name],
                output          = mid_k_name,
                in_dtype        = t_in.dtype,
                out_dtype       = t_in.dtype,
                quant_scheme    = t_in.quant_scheme,
                in_h            = b_dim * d1_dim,
                in_w            = d2_dim,
                in_c            = d3_dim,
                out_h           = b_dim * d2_dim,
                out_w           = d1_dim,
                out_c           = d3_dim,
                in_zp           = int(t_in.zero_point),
                out_zp          = int(t_in.zero_point),
                transpose_subop = TRANSPOSE_SUBOP_SWAP_MID,
                batch_count     = b_dim,
                swap_d1         = d1_dim,
                swap_d2         = d2_dim,
                in1_scale       = float(t_in.scale.reshape(-1)[0]),
                out_scale       = float(t_in.scale.reshape(-1)[0]),
            ))
            return

        n_flat    = d2_dim * d3_dim
        v_in_name = f"{raw_out}__vin_{len(ctx.tensors)}"
        ctx.tensors[v_in_name] = TensorIR(
            name=v_in_name, shape_nhwc=(b_dim, d1_dim, n_flat), dtype=t_in.dtype,
            quant_scheme=t_in.quant_scheme, scale=t_in.scale.copy(), zero_point=int(t_in.zero_point),
            logical_shape=(b_dim, d1_dim, n_flat),
        )
        ctx.layers.append(LayerIR(
            name=f"{node.name or 'trans'}_vin", op_type=OpType.FLATTEN_RESHAPE,
            inputs=[t_in.name], output=v_in_name, in_dtype=t_in.dtype, out_dtype=t_in.dtype,
            quant_scheme=t_in.quant_scheme, in_h=in_h, in_w=in_w, in_c=in_c,
            out_h=b_dim, out_w=d1_dim, out_c=n_flat, in_zp=int(t_in.zero_point), out_zp=int(t_in.zero_point),
        ))
        v_tr_name = f"{raw_out}__vtr_{len(ctx.tensors)}"
        ctx.tensors[v_tr_name] = TensorIR(
            name=v_tr_name, shape_nhwc=(b_dim, n_flat, d1_dim), dtype=t_in.dtype,
            quant_scheme=t_in.quant_scheme, scale=t_in.scale.copy(), zero_point=int(t_in.zero_point),
            logical_shape=(b_dim, n_flat, d1_dim),
        )
        ctx.layers.append(LayerIR(
            name=node.name or f"transpose_0231_{len(ctx.layers)}", op_type=OpType.TRANSPOSE_2D,
            inputs=[v_in_name], output=v_tr_name, in_dtype=t_in.dtype, out_dtype=t_in.dtype,
            quant_scheme=t_in.quant_scheme, in_h=b_dim, in_w=d1_dim, in_c=n_flat,
            out_h=b_dim, out_w=n_flat, out_c=d1_dim, in_zp=int(t_in.zero_point), out_zp=int(t_in.zero_point),
            transpose_subop=TRANSPOSE_SUBOP_MAT2D, batch_count=b_dim,
            in1_scale=float(t_in.scale.reshape(-1)[0]), out_scale=float(t_in.scale.reshape(-1)[0]),
        ))
        out_nhwc                   = (b_dim * d2_dim, d3_dim, d1_dim)
        t_final, act_type, clip_fp = ctx.consume_optional_passthrough_qdq(
            raw_out, ctx.tensors[v_tr_name], out_nhwc, None, logical_shape_hint=out_log,
        )
        t_op_out, post_lut = ctx.split_rescaled_layout_output(ctx.tensors[v_tr_name], t_final, act_type, clip_fp)
        lname              = f"{node.name or 'trans'}_vout"
        ctx.layers.append(LayerIR(
            name=lname, op_type=OpType.FLATTEN_RESHAPE, inputs=[v_tr_name], output=t_op_out.name,
            in_dtype=t_in.dtype, out_dtype=t_op_out.dtype, quant_scheme=t_op_out.quant_scheme,
            in_h=b_dim, in_w=n_flat, in_c=d1_dim, out_h=out_nhwc[0], out_w=out_nhwc[1], out_c=out_nhwc[2],
            in_zp=int(t_in.zero_point), out_zp=int(t_op_out.zero_point),
        ))
        ctx.emit_trailing_rescale_lut(lname, t_op_out, post_lut)

    elif rank == 4 and perm == [0, 3, 1, 2]:
        b_dim, d1_dim, d2_dim, c_dim = (int(x) for x in in_log)
        lres_c                       = ctx.get_logical_consumers(raw_out)
        spatial_4d_ops               = {"Conv", "QLinearConv", "ConvTranspose", "QLinearConvTranspose", "MaxPool", "AveragePool", "GlobalAveragePool", "Resize", "Upsample"}
        if b_dim == 1 and lres_c is not None and lres_c[0] and all(u.op_type in spatial_4d_ops for u in lres_c[0]):
            out_nhwc                   = (d1_dim, d2_dim, c_dim)
            orig_hint                  = (1, c_dim, d1_dim, d2_dim)
            t_final, act_type, clip_fp = ctx.consume_optional_passthrough_qdq(raw_out, t_in, out_nhwc, orig_hint)
            t_op_out, post_lut         = ctx.split_rescaled_layout_output(t_in, t_final, act_type, clip_fp)
            lname                      = node.name or f"nhwc_to_nchw_alias_{len(ctx.layers)}"
            ctx.layers.append(LayerIR(
                name=lname, op_type=OpType.FLATTEN_RESHAPE, inputs=[t_in.name], output=t_op_out.name,
                in_dtype=t_in.dtype, out_dtype=t_op_out.dtype, quant_scheme=t_op_out.quant_scheme,
                in_h=in_h, in_w=in_w, in_c=in_c, out_h=d1_dim, out_w=d2_dim, out_c=c_dim,
                in_zp=int(t_in.zero_point), out_zp=int(t_op_out.zero_point),
            ))
            ctx.emit_trailing_rescale_lut(lname, t_op_out, post_lut)
            return

        m_flat    = d1_dim * d2_dim
        v_in_name = f"{raw_out}__vin_{len(ctx.tensors)}"
        ctx.tensors[v_in_name] = TensorIR(
            name=v_in_name, shape_nhwc=(b_dim, m_flat, c_dim), dtype=t_in.dtype,
            quant_scheme=t_in.quant_scheme, scale=t_in.scale.copy(), zero_point=int(t_in.zero_point),
            logical_shape=(b_dim, m_flat, c_dim),
        )
        ctx.layers.append(LayerIR(
            name=f"{node.name or 'trans'}_vin", op_type=OpType.FLATTEN_RESHAPE,
            inputs=[t_in.name], output=v_in_name, in_dtype=t_in.dtype, out_dtype=t_in.dtype,
            quant_scheme=t_in.quant_scheme, in_h=in_h, in_w=in_w, in_c=in_c,
            out_h=b_dim, out_w=m_flat, out_c=c_dim, in_zp=int(t_in.zero_point), out_zp=int(t_in.zero_point),
        ))
        v_tr_name = f"{raw_out}__vtr_{len(ctx.tensors)}"
        ctx.tensors[v_tr_name] = TensorIR(
            name=v_tr_name, shape_nhwc=(b_dim, c_dim, m_flat), dtype=t_in.dtype,
            quant_scheme=t_in.quant_scheme, scale=t_in.scale.copy(), zero_point=int(t_in.zero_point),
            logical_shape=(b_dim, c_dim, m_flat),
        )
        ctx.layers.append(LayerIR(
            name=node.name or f"transpose_0312_{len(ctx.layers)}", op_type=OpType.TRANSPOSE_2D,
            inputs=[v_in_name], output=v_tr_name, in_dtype=t_in.dtype, out_dtype=t_in.dtype,
            quant_scheme=t_in.quant_scheme, in_h=b_dim, in_w=m_flat, in_c=c_dim,
            out_h=b_dim, out_w=c_dim, out_c=m_flat, in_zp=int(t_in.zero_point), out_zp=int(t_in.zero_point),
            transpose_subop=TRANSPOSE_SUBOP_MAT2D, batch_count=b_dim,
            in1_scale=float(t_in.scale.reshape(-1)[0]), out_scale=float(t_in.scale.reshape(-1)[0]),
        ))
        out_nhwc                   = (b_dim * c_dim, d1_dim, d2_dim)
        t_final, act_type, clip_fp = ctx.consume_optional_passthrough_qdq(
            raw_out, ctx.tensors[v_tr_name], out_nhwc, None, logical_shape_hint=out_log,
        )
        t_op_out, post_lut = ctx.split_rescaled_layout_output(ctx.tensors[v_tr_name], t_final, act_type, clip_fp)
        lname              = f"{node.name or 'trans'}_vout"
        ctx.layers.append(LayerIR(
            name=lname, op_type=OpType.FLATTEN_RESHAPE, inputs=[v_tr_name], output=t_op_out.name,
            in_dtype=t_in.dtype, out_dtype=t_op_out.dtype, quant_scheme=t_op_out.quant_scheme,
            in_h=b_dim, in_w=c_dim, in_c=m_flat, out_h=out_nhwc[0], out_w=out_nhwc[1], out_c=out_nhwc[2],
            in_zp=int(t_in.zero_point), out_zp=int(t_op_out.zero_point),
        ))
        ctx.emit_trailing_rescale_lut(lname, t_op_out, post_lut)

    else:
        raise ValueError(f"Unsupported Transpose perm={perm} on shape {in_log} (node '{node.name}').")


def emit_softmax_layer(
    ctx: OnnxFrontendContext,
    node: onnx.NodeProto,
    t_in: TensorIR,
    *,
    causal_mask: bool = False,
    causal_base: int = 1,
) -> None:
    """Emit a quantized row-wise `OpType.SOFTMAX` layer (standard or `CAUSAL_ROW_INC` masked)."""
    in_h, in_w, in_c = t_in.shape_nhwc
    in_sc            = float(t_in.scale.reshape(-1)[0])
    in_zp            = int(t_in.zero_point)
    in_log_sm        = t_in.orig_nchw_shape if t_in.orig_nchw_shape is not None else (t_in.logical_shape or t_in.shape_nhwc)
    rank_sm          = len(in_log_sm)
    default_sm_axis  = -1 if ctx.opset_version >= 13 else 1
    axis_sm          = int(_get_attr(node, "axis", default_sm_axis))
    norm_sm          = axis_sm + rank_sm if axis_sm < 0 else axis_sm
    if t_in.orig_nchw_shape is not None:
        if norm_sm != 1 and not (in_h == 1 and in_w == 1 and norm_sm == (rank_sm - 1)):
            raise ValueError(f"Softmax '{node.name}' unsupported axis={axis_sm} on NCHW shape {in_log_sm}.")
    elif norm_sm != (rank_sm - 1):
        raise ValueError(
            f"Softmax '{node.name}' only supports last axis (got axis={axis_sm} on shape {in_log_sm})."
        )
    batch_cnt_sm = int(np.prod(in_log_sm[:-2])) if (t_in.orig_nchw_shape is None and rank_sm >= 4) else (
        int(in_log_sm[0]) if (t_in.orig_nchw_shape is None and rank_sm == 3) else 1
    )

    raw_out  = node.output[0]
    out_cons = ctx.consumers.get(raw_out, [])
    if any(c.op_type == "QuantizeLinear" for c in out_cons):
        t_out, act_type, clip_fp, _ = ctx.consume_output_qdq_and_activation(
            raw_out,
            orig_nchw_hint     = t_in.orig_nchw_shape,
            fallback_nhwc      = t_in.shape_nhwc,
            logical_shape_hint = t_in.logical_shape,
        )
        out_sc     = float(t_out.scale.reshape(-1)[0])
        out_zp     = int(t_out.zero_point)
        cmin, cmax = _compute_clamp_bounds_for_dtype(t_out.dtype, act_type, out_sc, out_zp, clip_fp)
    else:
        out_dt     = DType.UINT8 if t_in.dtype == DType.UINT8 else DType.INT8
        out_sc     = 1.0 / 256.0
        out_zp     = 0 if out_dt == DType.UINT8 else -128
        cmin, cmax = out_dt.qmin_qmax
        t_out      = TensorIR(
            name            = raw_out,
            shape_nhwc      = t_in.shape_nhwc,
            dtype           = out_dt,
            quant_scheme    = QuantScheme.PER_TENSOR_AFFINE,
            scale           = np.array(out_sc, dtype=np.float32),
            zero_point      = out_zp,
            orig_nchw_shape = t_in.orig_nchw_shape,
            logical_shape   = t_in.logical_shape,
            onnx_q_name     = raw_out,
            onnx_dq_name    = raw_out,
        )
        ctx.tensors[raw_out]     = t_out
        ctx.alias_to_ir[raw_out] = raw_out

    ctx.layers.append(LayerIR(
        name         = node.name or f"softmax_{len(ctx.layers)}",
        op_type      = OpType.SOFTMAX,
        inputs       = [t_in.name],
        output       = t_out.name,
        in_dtype     = t_in.dtype,
        out_dtype    = t_out.dtype,
        quant_scheme = t_out.quant_scheme,
        in_h         = in_h,
        in_w         = in_w,
        in_c         = in_c,
        out_h        = in_h,
        out_w        = in_w,
        out_c        = in_c,
        in_zp        = in_zp,
        out_zp       = out_zp,
        clamp_min    = cmin,
        clamp_max    = cmax,
        in1_scale    = in_sc,
        out_scale    = out_sc,
        batch_count  = batch_cnt_sm,
        causal_mask  = bool(causal_mask),
        causal_base  = max(1, int(causal_base)),
    ))


def handle_softmax_node(ctx: OnnxFrontendContext, node: onnx.NodeProto) -> None:
    """Lower row-wise `Softmax` into `OpType.SOFTMAX`."""
    ctx.consumed_nodes.add(id(node))
    t_in   = ctx.ensure_row_major_tensor(ctx.tensors[ctx.alias_to_ir[node.input[0]]])
    c_attr = bool(int(_get_attr(node, "causal", 0)))
    b_attr = int(_get_attr(node, "causal_base", 1))
    emit_softmax_layer(ctx, node, t_in, causal_mask=c_attr, causal_base=b_attr)


def handle_argmax_node(ctx: OnnxFrontendContext, node: onnx.NodeProto) -> None:
    """Lower channel-axis `ArgMax` into `OpType.ARGMAX`."""
    ctx.consumed_nodes.add(id(node))
    t_in_raw         = ctx.ensure_row_major_tensor(ctx.tensors[ctx.alias_to_ir[node.input[0]]])
    t_in, _          = _ensure_ncl_as_nhwc(ctx, t_in_raw)
    in_h, in_w, in_c = t_in.shape_nhwc
    in_log_am        = t_in.orig_nchw_shape if t_in.orig_nchw_shape is not None else (t_in.logical_shape or t_in.shape_nhwc)
    rank             = len(in_log_am)
    axis_attr        = int(_get_attr(node, "axis", 0))
    norm_axis        = axis_attr + rank if axis_attr < 0 else axis_attr
    expected_axis    = 1 if t_in.orig_nchw_shape is not None else (rank - 1)
    if norm_axis != expected_axis:
        raise ValueError(
            f"ArgMax '{node.name}' only supports channel axis={expected_axis} "
            f"(got axis={axis_attr} on shape {in_log_am})."
        )
    raw_out   = node.output[0]
    keepdims  = int(_get_attr(node, "keepdims", 1))
    orig_nchw = (1, 1, in_h, in_w) if (t_in.orig_nchw_shape is not None and keepdims != 0) else None
    if orig_nchw is not None:
        out_log_am: tuple[int, ...] = orig_nchw
    elif keepdims != 0:
        out_log_am = (*in_log_am[:-1], 1) if t_in.orig_nchw_shape is None else (1, 1, in_h, in_w)
    else:
        out_log_am = in_log_am[:-1] if t_in.orig_nchw_shape is None else (1, in_h, in_w)
    out_dt_am = DType.INT32 if in_c > 128 else DType.INT8
    t_out = TensorIR(
        name            = raw_out,
        shape_nhwc      = (in_h, in_w, 1),
        dtype           = out_dt_am,
        quant_scheme    = QuantScheme.NONE,
        scale           = np.array(1.0, dtype=np.float32),
        zero_point      = 0,
        orig_nchw_shape = orig_nchw,
        logical_shape   = out_log_am,
        onnx_q_name     = raw_out,
        onnx_dq_name    = raw_out,
    )
    ctx.tensors[raw_out]     = t_out
    ctx.alias_to_ir[raw_out] = raw_out
    ctx.layers.append(LayerIR(
        name      = node.name or f"argmax_{len(ctx.layers)}",
        op_type   = OpType.ARGMAX,
        inputs    = [t_in.name],
        output    = t_out.name,
        in_dtype  = t_in.dtype,
        out_dtype = out_dt_am,
        in_h      = in_h,
        in_w      = in_w,
        in_c      = in_c,
        out_h     = in_h,
        out_w     = in_w,
        out_c     = 1,
    ))
