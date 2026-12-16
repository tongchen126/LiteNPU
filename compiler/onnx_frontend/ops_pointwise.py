#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""ONNX frontend handlers for decomposed GELU, nonlinear LUTs, Relu/Clip, and elementwise arithmetic."""

import math

import numpy as np
import onnx

from onnx import TensorProto

from litenpu.common import ActType, DType, OpType, QuantScheme, quantize_multiplier
from litenpu.compiler.ir import LayerIR, TensorIR
from litenpu.compiler.onnx_frontend.context import OnnxFrontendContext
from litenpu.compiler.onnx_frontend.ops_conv_spatial import _ensure_ncl_as_nhwc
from litenpu.compiler.onnx_frontend.ops_transformer import (
    emit_norm_layer,
    emit_softmax_layer,
    try_match_decomposed_rmsnorm,
)
from litenpu.compiler.onnx_frontend.utils import (
    _compute_clamp_bounds_for_dtype,
    _get_attr,
    _make_nonlinear_fn,
    _onnx_shape_to_nhwc,
    _scalar_zp,
    _seq_logical_to_nhwc,
    build_lut_256,
)


# Decomposed Erf-GELU & Tanh-GELU Subgraph Scanner & LUT Evaluator ---------------------------------

def _match_gelu_tail(
    ctx: OnnxFrontendContext,
    gate_node: onnx.NodeProto,
    x_canon: str,
    init_compute: list[onnx.NodeProto],
) -> tuple[onnx.NodeProto, set[int]] | None:
    res1 = ctx.get_logical_consumers(gate_node.output[0])
    if res1 is None or len(res1[0]) != 1 or res1[0][0].op_type != "Add":
        return None
    add1_node = res1[0][0]
    other_a1  = add1_node.input[1] if ctx.canonical_val(add1_node.input[0]) == ctx.canonical_val(gate_node.output[0]) else add1_node.input[0]
    c_one     = ctx.scalar_const_val(other_a1)
    if c_one is None or not math.isclose(c_one, 1.0, rel_tol=1e-2, abs_tol=1e-2):
        return None

    res2 = ctx.get_logical_consumers(add1_node.output[0])
    if res2 is None or len(res2[0]) != 1 or res2[0][0].op_type != "Mul":
        return None
    mul1_node  = res2[0][0]
    add1_canon = ctx.canonical_val(add1_node.output[0])
    other_m1   = mul1_node.input[1] if ctx.canonical_val(mul1_node.input[0]) == add1_canon else mul1_node.input[0]

    comp_nodes                     = list(init_compute) + [gate_node, add1_node, mul1_node]
    tail_node: onnx.NodeProto | None = None

    if ctx.canonical_val(other_m1) == x_canon:
        res3 = ctx.get_logical_consumers(mul1_node.output[0])
        if res3 is None or len(res3[0]) != 1 or res3[0][0].op_type != "Mul":
            return None
        mul2_node = res3[0][0]
        m1_canon  = ctx.canonical_val(mul1_node.output[0])
        other_m2  = mul2_node.input[1] if ctx.canonical_val(mul2_node.input[0]) == m1_canon else mul2_node.input[0]
        c_half    = ctx.scalar_const_val(other_m2)
        if c_half is None or not math.isclose(c_half, 0.5, rel_tol=1e-2, abs_tol=1e-2):
            return None
        comp_nodes.append(mul2_node)
        tail_node = mul2_node
    else:
        c_half_m1 = ctx.scalar_const_val(other_m1)
        if c_half_m1 is not None and math.isclose(c_half_m1, 0.5, rel_tol=1e-2, abs_tol=1e-2):
            res3 = ctx.get_logical_consumers(mul1_node.output[0])
            if res3 is None or len(res3[0]) != 1 or res3[0][0].op_type != "Mul":
                return None
            mul2_node = res3[0][0]
            m1_canon  = ctx.canonical_val(mul1_node.output[0])
            other_m2  = mul2_node.input[1] if ctx.canonical_val(mul2_node.input[0]) == m1_canon else mul2_node.input[0]
            if ctx.canonical_val(other_m2) != x_canon:
                return None
            comp_nodes.append(mul2_node)
            tail_node = mul2_node
        else:
            h_src, _ = ctx.strip_qdq_back(other_m1)
            h_node   = ctx.producer.get(h_src)
            if h_node is None or h_node.op_type != "Mul":
                return None
            if ctx.canonical_val(h_node.input[0]) == x_canon:
                c_h = ctx.scalar_const_val(h_node.input[1])
            elif ctx.canonical_val(h_node.input[1]) == x_canon:
                c_h = ctx.scalar_const_val(h_node.input[0])
            else:
                return None
            if c_h is None or not math.isclose(c_h, 0.5, rel_tol=1e-2, abs_tol=1e-2):
                return None
            comp_nodes.append(h_node)
            tail_node = mul1_node

    assert tail_node is not None
    tail_cons = ctx.consumers.get(tail_node.output[0], [])
    if not any(c.op_type == "QuantizeLinear" for c in tail_cons):
        return None

    comp_id_set = {id(n) for n in comp_nodes}
    all_id_set  = set(comp_id_set)
    for cn in comp_nodes:
        if id(cn) == id(tail_node):
            continue
        lres = ctx.get_logical_consumers(cn.output[0])
        if lres is None:
            return None
        c_users, b_nodes = lres
        if not all(id(u) in comp_id_set for u in c_users):
            return None
        for bn in b_nodes:
            all_id_set.add(id(bn))
    return tail_node, all_id_set


def scan_decomposed_gelu_subgraphs(
    ctx: OnnxFrontendContext,
) -> dict[int, tuple[str, onnx.NodeProto, set[int]]]:
    """Pre-scan decomposed `Erf`-GELU and `Tanh`-approx GELU subgraphs anchored at `Erf` / `Tanh`."""
    gelu_subgraphs_by_entry: dict[int, tuple[str, onnx.NodeProto, set[int]]] = {}

    for cand_g in ctx.nodes:
        if id(cand_g) in ctx.consumed_nodes:
            continue
        if cand_g.op_type == "Erf":
            s_t, _  = ctx.strip_qdq_back(cand_g.input[0])
            sc_node = ctx.producer.get(s_t)
            if sc_node is None or sc_node.op_type not in ("Div", "Mul"):
                continue
            x_in_t: str | None = None
            if sc_node.op_type == "Div":
                d_v = ctx.scalar_const_val(sc_node.input[1])
                if d_v is not None and math.isclose(d_v, math.sqrt(2.0), rel_tol=1e-2, abs_tol=1e-2):
                    x_in_t = sc_node.input[0]
            else:
                v0, v1  = ctx.scalar_const_val(sc_node.input[0]), ctx.scalar_const_val(sc_node.input[1])
                inv_sq2 = 1.0 / math.sqrt(2.0)
                if v1 is not None and math.isclose(v1, inv_sq2, rel_tol=1e-2, abs_tol=1e-2):
                    x_in_t = sc_node.input[0]
                elif v0 is not None and math.isclose(v0, inv_sq2, rel_tol=1e-2, abs_tol=1e-2):
                    x_in_t = sc_node.input[1]
            if x_in_t is None:
                continue
            m_tail = _match_gelu_tail(ctx, cand_g, ctx.canonical_val(x_in_t), [sc_node])
            if m_tail is not None:
                tail_n, sub_ids = m_tail
                first_n         = next(n for n in ctx.nodes if id(n) in sub_ids)
                gelu_subgraphs_by_entry[id(first_n)] = (x_in_t, tail_n, sub_ids)

        elif cand_g.op_type == "Tanh":
            m_t, _ = ctx.strip_qdq_back(cand_g.input[0])
            k_mul  = ctx.producer.get(m_t)
            if k_mul is None or k_mul.op_type != "Mul":
                continue
            k_const  = math.sqrt(2.0 / math.pi)
            kv0, kv1 = ctx.scalar_const_val(k_mul.input[0]), ctx.scalar_const_val(k_mul.input[1])
            if kv1 is not None and math.isclose(kv1, k_const, rel_tol=2e-2, abs_tol=2e-2):
                inner_add_t = k_mul.input[0]
            elif kv0 is not None and math.isclose(kv0, k_const, rel_tol=2e-2, abs_tol=2e-2):
                inner_add_t = k_mul.input[1]
            else:
                continue
            ia_t, _ = ctx.strip_qdq_back(inner_add_t)
            ia_node = ctx.producer.get(ia_t)
            if ia_node is None or ia_node.op_type != "Add":
                continue
            matched_cubic: tuple[str, list[onnx.NodeProto]] | None = None
            for b_x, b_cub in ((ia_node.input[0], ia_node.input[1]), (ia_node.input[1], ia_node.input[0])):
                cm_t, _ = ctx.strip_qdq_back(b_cub)
                cm_node = ctx.producer.get(cm_t)
                if cm_node is None or cm_node.op_type != "Mul":
                    continue
                cv0, cv1 = ctx.scalar_const_val(cm_node.input[0]), ctx.scalar_const_val(cm_node.input[1])
                if cv1 is not None and math.isclose(cv1, 0.044715, rel_tol=5e-2, abs_tol=5e-3):
                    pow_t = cm_node.input[0]
                elif cv0 is not None and math.isclose(cv0, 0.044715, rel_tol=5e-2, abs_tol=5e-3):
                    pow_t = cm_node.input[1]
                else:
                    continue
                p_t, _ = ctx.strip_qdq_back(pow_t)
                p_node = ctx.producer.get(p_t)
                if p_node is None:
                    continue
                x_can_c = ctx.canonical_val(b_x)
                if p_node.op_type == "Pow":
                    pv = ctx.scalar_const_val(p_node.input[1])
                    if pv is not None and math.isclose(pv, 3.0, rel_tol=1e-3) and ctx.canonical_val(p_node.input[0]) == x_can_c:
                        matched_cubic = (b_x, [p_node, cm_node, ia_node, k_mul])
                        break
                elif p_node.op_type == "Mul":
                    for m_sq, m_x in ((p_node.input[0], p_node.input[1]), (p_node.input[1], p_node.input[0])):
                        if ctx.canonical_val(m_x) != x_can_c:
                            continue
                        sq_t, _ = ctx.strip_qdq_back(m_sq)
                        sq_n    = ctx.producer.get(sq_t)
                        if sq_n is not None and sq_n.op_type == "Mul" and ctx.canonical_val(sq_n.input[0]) == x_can_c and ctx.canonical_val(sq_n.input[1]) == x_can_c:
                            matched_cubic = (b_x, [sq_n, p_node, cm_node, ia_node, k_mul])
                            break
                    if matched_cubic is not None:
                        break
            if matched_cubic is None:
                continue
            x_in_t, init_c = matched_cubic
            m_tail         = _match_gelu_tail(ctx, cand_g, ctx.canonical_val(x_in_t), init_c)
            if m_tail is not None:
                tail_n, sub_ids = m_tail
                first_n         = next(n for n in ctx.nodes if id(n) in sub_ids)
                gelu_subgraphs_by_entry[id(first_n)] = (x_in_t, tail_n, sub_ids)

    return gelu_subgraphs_by_entry


def _eval_unary_subgraph_lut(
    ctx: OnnxFrontendContext,
    t_src: TensorIR,
    tail_node: onnx.NodeProto,
    sub_ids: set[int],
    out_scale: float,
    out_zp: int,
    clamp_min: int,
    clamp_max: int,
) -> bytes:
    """Simulate a matched unary QDQ subgraph in IEEE-754 float32 over all 256 byte values."""
    raw  = np.arange(256, dtype=np.uint8)
    q_in = raw.astype(np.float32) if t_src.dtype == DType.UINT8 else raw.view(np.int8).astype(np.float32)
    x_fp = ((q_in - np.float32(t_src.zero_point)) * np.float32(t_src.scale.reshape(-1)[0])).astype(np.float32)

    sub_nodes = [n for n in ctx.nodes if id(n) in sub_ids]
    val_env: dict[str, np.ndarray] = {}
    for t_alias, ir_target in ctx.alias_to_ir.items():
        if ir_target == t_src.name:
            if t_alias == t_src.onnx_q_name and t_src.onnx_q_name != t_src.onnx_dq_name:
                val_env[t_alias] = q_in.copy()
            else:
                val_env[t_alias] = x_fp.copy()
    val_env[t_src.name] = x_fp.copy()

    def _get_vec(inp_name: str) -> np.ndarray:
        if inp_name in val_env:
            return val_env[inp_name]
        if ctx.alias_to_ir.get(inp_name) == t_src.name:
            return x_fp
        return np.float32(ctx.eval_const_fp(inp_name).reshape(-1)[0])

    erf_f32 = np.vectorize(math.erf, otypes=[np.float32])
    for sn in sub_nodes:
        sop  = sn.op_type
        sout = sn.output[0]
        if sop == "QuantizeLinear":
            sc_a, zp_a, dt_a = ctx.get_qparams(sn.input[1], sn.input[2] if len(sn.input) > 2 else None, sout)
            sc_v   = np.float32(sc_a.reshape(-1)[0])
            zp_v   = np.float32(_scalar_zp(zp_a, sout))
            q0, q1 = dt_a.qmin_qmax
            val_env[sout] = np.clip(np.rint(_get_vec(sn.input[0]) / sc_v) + zp_v, q0, q1).astype(np.float32)
        elif sop == "DequantizeLinear":
            sc_a, zp_a, _ = ctx.get_qparams(sn.input[1], sn.input[2] if len(sn.input) > 2 else None, sn.input[0])
            sc_v          = np.float32(sc_a.reshape(-1)[0])
            zp_v          = np.float32(_scalar_zp(zp_a, sout))
            q_vec         = val_env.get(sn.input[0], q_in)
            val_env[sout] = ((q_vec - zp_v) * sc_v).astype(np.float32)
        elif sop == "Identity":
            val_env[sout] = _get_vec(sn.input[0])
        elif sop == "Erf":
            val_env[sout] = erf_f32(_get_vec(sn.input[0])).astype(np.float32)
        elif sop == "Tanh":
            val_env[sout] = np.tanh(_get_vec(sn.input[0])).astype(np.float32)
        elif sop == "Add":
            val_env[sout] = (_get_vec(sn.input[0]) + _get_vec(sn.input[1])).astype(np.float32)
        elif sop == "Sub":
            val_env[sout] = (_get_vec(sn.input[0]) - _get_vec(sn.input[1])).astype(np.float32)
        elif sop == "Mul":
            val_env[sout] = (_get_vec(sn.input[0]) * _get_vec(sn.input[1])).astype(np.float32)
        elif sop == "Div":
            val_env[sout] = (_get_vec(sn.input[0]) / _get_vec(sn.input[1])).astype(np.float32)
        elif sop == "Pow":
            val_env[sout] = np.power(_get_vec(sn.input[0]), _get_vec(sn.input[1])).astype(np.float32)
        else:
            raise ValueError(f"Unexpected op '{sop}' in unary GELU subgraph.")

    y_fp  = val_env[tail_node.output[0]]
    q_out = np.clip(np.rint(y_fp / np.float32(out_scale)) + int(out_zp), clamp_min, clamp_max).astype(np.int32)
    return (q_out & 0xFF).astype(np.uint8).tobytes()


def emit_matched_gelu_subgraph(
    ctx: OnnxFrontendContext,
    node: onnx.NodeProto,
    entry: tuple[str, onnx.NodeProto, set[int]],
) -> None:
    """Emit a single 256B `OpType.LUT_ACT` layer replacing a decomposed GELU subgraph."""
    x_in_name, tail_node, sub_ids = entry
    ctx.consumed_nodes.update(sub_ids)
    t_in             = ctx.ensure_row_major_tensor(ctx.tensors[ctx.alias_to_ir[x_in_name]])
    in_h, in_w, in_c = t_in.shape_nhwc
    in_sc            = float(t_in.scale.reshape(-1)[0])
    in_zp            = int(t_in.zero_point)
    t_out, act_type, clip_fp, _ = ctx.consume_output_qdq_and_activation(
        tail_node.output[0],
        orig_nchw_hint     = t_in.orig_nchw_shape,
        fallback_nhwc      = t_in.shape_nhwc,
        logical_shape_hint = t_in.logical_shape,
    )
    out_sc     = float(t_out.scale.reshape(-1)[0])
    out_zp     = int(t_out.zero_point)
    cmin, cmax = _compute_clamp_bounds_for_dtype(t_out.dtype, act_type, out_sc, out_zp, clip_fp)
    lut        = _eval_unary_subgraph_lut(ctx, t_in, tail_node, sub_ids, out_sc, out_zp, cmin, cmax)
    ctx.layers.append(LayerIR(
        name         = node.name or f"gelu_lut_{len(ctx.layers)}",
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


# Pointwise Nonlinear, Elementwise Arithmetic & Passthrough Handlers -------------------------------

def handle_nonlinear_or_clip_node(ctx: OnnxFrontendContext, node: onnx.NodeProto) -> None:
    """Lower nonlinear activations, `Relu`, `Clip`, and composite `SiLU`/`HardSwish` into `LUT_ACT`."""
    op = node.op_type
    ctx.consumed_nodes.add(id(node))
    t_in             = ctx.ensure_row_major_tensor(ctx.tensors[ctx.alias_to_ir[node.input[0]]])
    in_h, in_w, in_c = t_in.shape_nhwc
    in_sc            = float(t_in.scale.reshape(-1)[0])
    in_zp            = int(t_in.zero_point)
    composite_mul_node: onnx.NodeProto | None                                   = None
    post_nl_reshape: tuple[tuple[int, int, int], tuple[int, ...], str] | None   = None

    if op in ("QLinearSigmoid", "QLinearLeakyRelu"):
        q_out                          = node.output[0]
        out_sc_arr, out_zp_arr, out_dt = ctx.get_qparams(node.input[3], node.input[4], q_out)
        t_out = ctx.register_q_output(
            q_out, out_dt, float(out_sc_arr.reshape(-1)[0]),
            _scalar_zp(out_zp_arr, q_out), t_in.shape_nhwc, t_in.orig_nchw_shape,
            logical_shape_hint=t_in.logical_shape,
        )
        base_fn = (
            (lambda x: 1.0 / (1.0 + np.exp(-np.clip(x, -80.0, 80.0))))
            if op == "QLinearSigmoid"
            else (lambda x, a=float(_get_attr(node, "alpha", 0.01)): np.where(x >= 0.0, x, a * x))
        )
        lut = build_lut_256(
            base_fn, t_in.dtype, in_sc, in_zp, t_out.dtype,
            float(t_out.scale.reshape(-1)[0]), int(t_out.zero_point),
        )
    else:
        raw_out  = node.output[0]
        raw_cons = ctx.consumers.get(raw_out, [])
        mid_q_params: tuple[float, int, DType] | None = None

        if op in ("Sigmoid", "HardSigmoid") and raw_out not in ctx.graph_out_names:
            if len(raw_cons) == 1 and raw_cons[0].op_type == "Mul":
                cand_mul  = raw_cons[0]
                other_inp = cand_mul.input[1] if cand_mul.input[0] == raw_out else cand_mul.input[0]
                if ctx.alias_to_ir.get(other_inp) == t_in.name:
                    composite_mul_node = cand_mul
            elif len(raw_cons) == 1 and raw_cons[0].op_type == "QuantizeLinear":
                q_mid      = raw_cons[0]
                q_mid_cons = ctx.consumers.get(q_mid.output[0], [])
                if (
                    q_mid.output[0] not in ctx.graph_out_names and
                    len(q_mid_cons) == 1 and
                    q_mid_cons[0].op_type == "DequantizeLinear"
                ):
                    dq_mid      = q_mid_cons[0]
                    dq_mid_cons = ctx.consumers.get(dq_mid.output[0], [])
                    if (
                        dq_mid.output[0] not in ctx.graph_out_names and
                        len(dq_mid_cons) == 1 and
                        dq_mid_cons[0].op_type == "Mul"
                    ):
                        cand_mul  = dq_mid_cons[0]
                        other_inp = cand_mul.input[1] if cand_mul.input[0] == dq_mid.output[0] else cand_mul.input[0]
                        if ctx.alias_to_ir.get(other_inp) == t_in.name:
                            composite_mul_node = cand_mul
                            m_sc_arr, m_zp_arr, m_dt = ctx.get_qparams(
                                q_mid.input[1],
                                q_mid.input[2] if len(q_mid.input) > 2 else None,
                                q_mid.output[0],
                            )
                            mid_q_params = (float(m_sc_arr.reshape(-1)[0]), _scalar_zp(m_zp_arr, q_mid.output[0]), m_dt)
                            ctx.consumed_nodes.add(id(q_mid))
                            ctx.consumed_nodes.add(id(dq_mid))

        if composite_mul_node is not None:
            ctx.consumed_nodes.add(id(composite_mul_node))
            gate_fn = _make_nonlinear_fn(node)
            t_out, act_type, clip_fp, _ = ctx.consume_output_qdq_and_activation(
                composite_mul_node.output[0],
                orig_nchw_hint     = t_in.orig_nchw_shape,
                fallback_nhwc      = t_in.shape_nhwc,
                logical_shape_hint = t_in.logical_shape,
            )
            out_sc     = float(t_out.scale.reshape(-1)[0])
            out_zp     = int(t_out.zero_point)
            cmin, cmax = _compute_clamp_bounds_for_dtype(t_out.dtype, act_type, out_sc, out_zp, clip_fp)
            if mid_q_params is not None:
                m_sc, m_zp, m_dt = mid_q_params
                m_qmin, m_qmax   = m_dt.qmin_qmax

                def _comp_fn(x, gf=gate_fn, msc=m_sc, mzp=m_zp, mq0=m_qmin, mq1=m_qmax):
                    g_q = np.clip(np.rint(gf(x) / msc) + mzp, mq0, mq1)
                    return x * ((g_q - mzp) * msc)
            else:
                def _comp_fn(x, gf=gate_fn):
                    return x * gf(x)

            lut = build_lut_256(_comp_fn, t_in.dtype, in_sc, in_zp, t_out.dtype, out_sc, out_zp, cmin, cmax)
        elif op in ("Relu", "Clip"):
            if op == "Relu":
                base_fn = lambda x: np.maximum(x, 0.0)
            else:
                lo_v    = float(ctx.eval_const_fp(node.input[1]).reshape(-1)[0]) if len(node.input) > 1 and ctx.is_const_expr(node.input[1]) else -np.inf
                hi_v    = float(ctx.eval_const_fp(node.input[2]).reshape(-1)[0]) if len(node.input) > 2 and ctx.is_const_expr(node.input[2]) else np.inf
                base_fn = lambda x, lo=lo_v, hi=hi_v: np.clip(x, lo, hi)
            t_out, act_type, clip_fp = ctx.consume_optional_passthrough_qdq(
                raw_out, t_in, t_in.shape_nhwc, t_in.orig_nchw_shape, logical_shape_hint=t_in.logical_shape,
            )
            out_sc     = float(t_out.scale.reshape(-1)[0])
            out_zp     = int(t_out.zero_point)
            cmin, cmax = _compute_clamp_bounds_for_dtype(t_out.dtype, act_type, out_sc, out_zp, clip_fp)
            lut        = build_lut_256(base_fn, t_in.dtype, in_sc, in_zp, t_out.dtype, out_sc, out_zp, cmin, cmax)
        else:
            base_fn = _make_nonlinear_fn(node)
            if any(c.op_type == "QuantizeLinear" for c in raw_cons) or (
                len(raw_cons) == 1 and raw_cons[0].op_type in ("Relu", "Clip")
            ):
                t_out, act_type, clip_fp, _ = ctx.consume_output_qdq_and_activation(
                    raw_out,
                    orig_nchw_hint     = t_in.orig_nchw_shape,
                    fallback_nhwc      = t_in.shape_nhwc,
                    logical_shape_hint = t_in.logical_shape,
                )
                out_sc     = float(t_out.scale.reshape(-1)[0])
                out_zp     = int(t_out.zero_point)
                cmin, cmax = _compute_clamp_bounds_for_dtype(t_out.dtype, act_type, out_sc, out_zp, clip_fp)
            elif (
                t_in.orig_nchw_shape is None and
                raw_out not in ctx.graph_out_names and
                len(raw_cons) == 1 and
                raw_cons[0].op_type in ("Reshape", "Flatten", "Squeeze", "Unsqueeze") and
                raw_cons[0].output[0] in ctx.shapes and
                any(c.op_type == "QuantizeLinear" for c in ctx.consumers.get(raw_cons[0].output[0], []))
            ):
                r_post = raw_cons[0]
                ctx.consumed_nodes.add(id(r_post))
                r_log                       = tuple(int(d) for d in ctx.shapes[r_post.output[0]])
                r_nhwc                      = _seq_logical_to_nhwc(r_log)
                t_r_out, act_type, clip_fp, _ = ctx.consume_output_qdq_and_activation(
                    r_post.output[0],
                    orig_nchw_hint     = None,
                    fallback_nhwc      = r_nhwc,
                    logical_shape_hint = r_log,
                )
                out_sc         = float(t_r_out.scale.reshape(-1)[0])
                out_zp         = int(t_r_out.zero_point)
                cmin, cmax     = _compute_clamp_bounds_for_dtype(t_r_out.dtype, act_type, out_sc, out_zp, clip_fp)
                pre_r_lut_name = f"{raw_out}__lut_q_{len(ctx.tensors)}"
                t_out          = TensorIR(
                    name          = pre_r_lut_name,
                    shape_nhwc    = t_in.shape_nhwc,
                    dtype         = t_r_out.dtype,
                    quant_scheme  = t_r_out.quant_scheme,
                    scale         = t_r_out.scale.copy(),
                    zero_point    = out_zp,
                    logical_shape = t_in.logical_shape,
                )
                ctx.tensors[pre_r_lut_name] = t_out
                post_nl_reshape             = (r_nhwc, r_log, t_r_out.name)
            else:
                raw_codes  = np.arange(256, dtype=np.uint8)
                q_probe    = raw_codes.astype(np.float64) if t_in.dtype == DType.UINT8 else raw_codes.view(np.int8).astype(np.float64)
                y_probe    = np.asarray(base_fn((q_probe - float(in_zp)) * float(in_sc)), dtype=np.float64)
                y_lo, y_hi = min(0.0, float(np.min(y_probe))), max(0.0, float(np.max(y_probe)))
                out_dt     = t_in.dtype
                cmin, cmax = out_dt.qmin_qmax
                out_sc     = max((y_hi - y_lo) / 255.0, 1e-6)
                out_zp     = int(np.clip(round(-y_lo / out_sc) + cmin, cmin, cmax))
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
            lut = build_lut_256(base_fn, t_in.dtype, in_sc, in_zp, t_out.dtype, out_sc, out_zp, cmin, cmax)

    ctx.layers.append(LayerIR(
        name         = node.name or f"lut_{len(ctx.layers)}",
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
        out_zp       = int(t_out.zero_point),
        clamp_min    = t_out.dtype.qmin_qmax[0],
        clamp_max    = t_out.dtype.qmin_qmax[1],
        lut_bytes    = lut,
        in1_scale    = in_sc,
        out_scale    = float(t_out.scale.reshape(-1)[0]),
    ))
    if op not in ("QLinearSigmoid", "QLinearLeakyRelu") and composite_mul_node is None and op not in ("Relu", "Clip") and post_nl_reshape is not None:
        r_nhwc, _, r_out_name = post_nl_reshape
        ctx.layers.append(LayerIR(
            name         = f"{node.name or 'lut'}_post_reshape",
            op_type      = OpType.FLATTEN_RESHAPE,
            inputs       = [t_out.name],
            output       = r_out_name,
            in_dtype     = t_out.dtype,
            out_dtype    = t_out.dtype,
            quant_scheme = t_out.quant_scheme,
            in_h         = in_h,
            in_w         = in_w,
            in_c         = in_c,
            out_h        = r_nhwc[0],
            out_w        = r_nhwc[1],
            out_c        = r_nhwc[2],
            in_zp        = int(t_out.zero_point),
            out_zp       = int(t_out.zero_point),
            in1_scale    = float(t_out.scale.reshape(-1)[0]),
            out_scale    = float(t_out.scale.reshape(-1)[0]),
        ))


def _try_match_causal_mask_add_to_softmax(ctx: OnnxFrontendContext, node: onnx.NodeProto) -> bool:
    """Fold `Add(scores, causal_neg_inf_mask) -> Softmax(axis=-1)` into causal `OpType.SOFTMAX`."""
    if node.op_type != "Add" or not (ctx.is_const_expr(node.input[0]) ^ ctx.is_const_expr(node.input[1])):
        return False
    lhs_const      = ctx.is_const_expr(node.input[0])
    const_inp_name = node.input[0] if lhs_const else node.input[1]
    dyn_name       = node.input[1] if lhs_const else node.input[0]
    if dyn_name not in ctx.alias_to_ir:
        return False

    res = ctx.get_logical_consumers(node.output[0])
    if res is None or len(res[0]) != 1 or res[0][0].op_type != "Softmax":
        return False
    sm_node, bridges = res[0][0], res[1]

    t_scores = ctx.ensure_row_major_tensor(ctx.tensors[ctx.alias_to_ir[dyn_name]])
    if t_scores.orig_nchw_shape is not None:
        return False
    in_log = tuple(t_scores.logical_shape or t_scores.shape_nhwc)
    if len(in_log) < 2:
        return False
    s_q, s_kv = int(in_log[-2]), int(in_log[-1])
    if s_q < 1 or s_kv < 1:
        return False

    c_arr = ctx.peek_const_fp(const_inp_name)
    try:
        mask_b = np.broadcast_to(c_arr, in_log)
    except ValueError:
        return False

    mask_3d    = mask_b.reshape(-1, s_q, s_kv)
    is_zero    = np.abs(mask_3d) <= 1e-5
    is_neg_inf = mask_3d <= -10.0
    if not np.all(is_zero | is_neg_inf) or not np.any(is_neg_inf):
        return False

    row0_z = is_zero[0, 0]
    c_base = int(np.count_nonzero(row0_z))
    if c_base < 1 or c_base > s_kv or not np.all(row0_z[:c_base]) or np.any(row0_z[c_base:]):
        return False

    for r in range(s_q):
        rv = min(s_kv, c_base + r)
        if not np.all(is_zero[:, r, :rv]) or not np.all(is_neg_inf[:, r, rv:]):
            return False

    ctx.consumed_nodes.add(id(node))
    ctx.mark_const_expr_consumed(const_inp_name)
    for br in bridges:
        ctx.consumed_nodes.add(id(br))
    ctx.consumed_nodes.add(id(sm_node))
    emit_softmax_layer(ctx, sm_node, t_scores, causal_mask=True, causal_base=c_base)
    return True


def handle_elemwise_arith_node(ctx: OnnxFrontendContext, node: onnx.NodeProto) -> None:
    """Lower `Add`, `Mul`, `Sub`, `Div`, `QLinearAdd`, and `QLinearMul`."""
    op = node.op_type
    if op == "Add" and _try_match_causal_mask_add_to_softmax(ctx, node):
        return
    if (
        op == "Mul" and
        not ctx.is_const_expr(node.input[0]) and
        not ctx.is_const_expr(node.input[1]) and
        ctx.alias_to_ir.get(node.input[0]) == ctx.alias_to_ir.get(node.input[1]) and
        node.input[0] in ctx.alias_to_ir
    ):
        t_cand_rms = ctx.ensure_row_major_tensor(ctx.tensors[ctx.alias_to_ir[node.input[0]]])
        rms_m      = try_match_decomposed_rmsnorm(ctx, node, t_cand_rms)
        if rms_m is not None:
            eps_val, gamma_arr, tail_out, sub_ids = rms_m
            ctx.consumed_nodes.update(sub_ids)
            emit_norm_layer(
                ctx,
                lname        = node.name or f"rmsnorm_{len(ctx.layers)}",
                is_rms       = True,
                t_src        = t_cand_rms,
                eps_val      = eps_val,
                gamma_arr    = gamma_arr,
                beta_arr     = None,
                raw_out_name = tail_out,
            )
            return

    ctx.consumed_nodes.add(id(node))

    neg1 = False
    neg2 = False
    if op in ("Add", "Mul", "Sub", "Div") and (
        ctx.is_const_expr(node.input[0]) ^ ctx.is_const_expr(node.input[1])
    ):
        lhs_const      = ctx.is_const_expr(node.input[0])
        const_inp_name = node.input[0] if lhs_const else node.input[1]
        c_arr          = ctx.eval_const_fp(const_inp_name)
        dyn_name       = node.input[1] if lhs_const else node.input[0]
        if c_arr.size == 1:
            c_val                       = float(c_arr.reshape(-1)[0])
            t_in                        = ctx.ensure_row_major_tensor(ctx.tensors[ctx.alias_to_ir[dyn_name]])
            in_h, in_w, in_c            = t_in.shape_nhwc
            in_sc                       = float(t_in.scale.reshape(-1)[0])
            in_zp                       = int(t_in.zero_point)
            t_out, act_type, clip_fp, _ = ctx.consume_output_qdq_and_activation(
                node.output[0], t_in.orig_nchw_shape, t_in.shape_nhwc, logical_shape_hint=t_in.logical_shape,
            )
            out_sc     = float(t_out.scale.reshape(-1)[0])
            out_zp     = int(t_out.zero_point)
            cmin, cmax = _compute_clamp_bounds_for_dtype(t_out.dtype, act_type, out_sc, out_zp, clip_fp)
            if op == "Add":
                s_fn = lambda x, cv=c_val: x + cv
            elif op == "Mul":
                s_fn = lambda x, cv=c_val: x * cv
            elif op == "Sub":
                s_fn = (lambda x, cv=c_val: cv - x) if lhs_const else (lambda x, cv=c_val: x - cv)
            else:
                s_fn = (lambda x, cv=c_val: cv / x) if lhs_const else (lambda x, cv=c_val: x / cv)
            lut = build_lut_256(s_fn, t_in.dtype, in_sc, in_zp, t_out.dtype, out_sc, out_zp, cmin, cmax)
            ctx.layers.append(LayerIR(
                name         = node.name or f"scalar_lut_{len(ctx.layers)}",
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
            return

        if op in ("Add", "Mul", "Sub"):
            t_in_dyn = ctx.ensure_row_major_tensor(ctx.tensors[ctx.alias_to_ir[dyn_name]])
            in_c_dyn = t_in_dyn.shape_nhwc[2]
            sub_negate_const = (op == "Sub" and not lhs_const)
            if t_in_dyn.orig_nchw_shape is None and c_arr.size == in_c_dyn and c_arr.shape[-1] == in_c_dyn:
                t_c = ctx.materialize_const_tensor(
                    const_inp_name, (1, 1, in_c_dyn), (1, 1, in_c_dyn), None, t_in_dyn.dtype, negate=sub_negate_const,
                )
            elif t_in_dyn.orig_nchw_shape is not None and c_arr.size == in_c_dyn and (
                c_arr.ndim == 1 or (c_arr.ndim == 4 and c_arr.shape == (1, in_c_dyn, 1, 1))
            ):
                t_c = ctx.materialize_const_tensor(
                    const_inp_name, (1, 1, in_c_dyn), (1, in_c_dyn, 1, 1), None, t_in_dyn.dtype, negate=sub_negate_const,
                )
            else:
                t_c = ctx.materialize_const_tensor(
                    const_inp_name, t_in_dyn.shape_nhwc, t_in_dyn.logical_shape, t_in_dyn.orig_nchw_shape,
                    t_in_dyn.dtype, negate=sub_negate_const,
                )
            if op == "Sub" and lhs_const:
                t_in1, t_in2 = t_c, t_in_dyn
                neg2 = True
            else:
                t_in1, t_in2 = t_in_dyn, t_c
            is_mul = (op == "Mul")
        else:
            raise ValueError(f"Unsupported non-scalar '{op}' on node '{node.name}'.")
    else:
        if op not in ("Add", "Mul", "Sub", "QLinearAdd", "QLinearMul"):
            raise ValueError(f"Unsupported non-scalar '{op}' on node '{node.name}'.")

        if op in ("QLinearAdd", "QLinearMul"):
            t_in1                          = ctx.ensure_row_major_tensor(ctx.tensors[ctx.alias_to_ir[node.input[0]]])
            t_in2                          = ctx.ensure_row_major_tensor(ctx.tensors[ctx.alias_to_ir[node.input[3]]])
            q_out                          = node.output[0]
            out_sc_arr, out_zp_arr, out_dt = ctx.get_qparams(node.input[6], node.input[7], q_out)
            is_mul                         = (op == "QLinearMul")
        else:
            t_in1  = ctx.ensure_row_major_tensor(ctx.tensors[ctx.alias_to_ir[node.input[0]]])
            t_in2  = ctx.ensure_row_major_tensor(ctx.tensors[ctx.alias_to_ir[node.input[1]]])
            is_mul = (op == "Mul")
            neg2   = (op == "Sub")

    bcast_in2                                                             = False
    post_elem_reshape: tuple[tuple[int, int, int], tuple[int, ...] | None] | None = None
    if t_in1.shape_nhwc != t_in2.shape_nhwc:
        if t_in2.shape_nhwc[:2] == (1, 1) and t_in2.shape_nhwc[2] == t_in1.shape_nhwc[2]:
            bcast_in2 = True
        elif t_in1.shape_nhwc[:2] == (1, 1) and t_in1.shape_nhwc[2] == t_in2.shape_nhwc[2]:
            t_in1, t_in2 = t_in2, t_in1
            neg1, neg2   = neg2, neg1
            bcast_in2    = True
        elif (
            t_in1.orig_nchw_shape is None and
            t_in2.orig_nchw_shape is None and
            t_in2.shape_nhwc[0] == 1 and
            t_in1.shape_nhwc[0] > 1 and
            t_in1.shape_nhwc[1:] == t_in2.shape_nhwc[1:] and
            (t_in1.shape_nhwc[1] * t_in1.shape_nhwc[2]) <= 65535
        ):
            h_b         = t_in1.shape_nhwc[0]
            flat_c      = t_in1.shape_nhwc[1] * t_in1.shape_nhwc[2]
            orig_target = (t_in1.shape_nhwc, t_in1.logical_shape)
            v1_name     = f"{t_in1.name}__hb1_{len(ctx.tensors)}"
            v2_name     = f"{t_in2.name}__hb2_{len(ctx.tensors)}"
            ctx.tensors[v1_name] = TensorIR(
                name=v1_name, shape_nhwc=(1, h_b, flat_c), dtype=t_in1.dtype,
                quant_scheme=t_in1.quant_scheme, scale=t_in1.scale.copy(), zero_point=int(t_in1.zero_point),
                logical_shape=(1, h_b, flat_c),
            )
            ctx.tensors[v2_name] = TensorIR(
                name=v2_name, shape_nhwc=(1, 1, flat_c), dtype=t_in2.dtype,
                quant_scheme=t_in2.quant_scheme, scale=t_in2.scale.copy(), zero_point=int(t_in2.zero_point),
                logical_shape=(1, 1, flat_c),
            )
            ctx.layers.append(LayerIR(
                name=f"{node.name or 'elem'}_hb_in1", op_type=OpType.FLATTEN_RESHAPE,
                inputs=[t_in1.name], output=v1_name, in_dtype=t_in1.dtype, out_dtype=t_in1.dtype,
                quant_scheme=t_in1.quant_scheme, in_h=t_in1.shape_nhwc[0], in_w=t_in1.shape_nhwc[1], in_c=t_in1.shape_nhwc[2],
                out_h=1, out_w=h_b, out_c=flat_c, in_zp=int(t_in1.zero_point), out_zp=int(t_in1.zero_point),
            ))
            ctx.layers.append(LayerIR(
                name=f"{node.name or 'elem'}_hb_in2", op_type=OpType.FLATTEN_RESHAPE,
                inputs=[t_in2.name], output=v2_name, in_dtype=t_in2.dtype, out_dtype=t_in2.dtype,
                quant_scheme=t_in2.quant_scheme, in_h=t_in2.shape_nhwc[0], in_w=t_in2.shape_nhwc[1], in_c=t_in2.shape_nhwc[2],
                out_h=1, out_w=1, out_c=flat_c, in_zp=int(t_in2.zero_point), out_zp=int(t_in2.zero_point),
            ))
            t_in1, t_in2      = ctx.tensors[v1_name], ctx.tensors[v2_name]
            bcast_in2         = True
            post_elem_reshape = orig_target
        else:
            raise ValueError(
                f"Elementwise {op} '{node.name}' shape mismatch: {t_in1.shape_nhwc} vs {t_in2.shape_nhwc}."
            )

    in_h, in_w, in_c = t_in1.shape_nhwc
    if op in ("QLinearAdd", "QLinearMul"):
        t_out = ctx.register_q_output(
            q_out, out_dt, float(out_sc_arr.reshape(-1)[0]),
            _scalar_zp(out_zp_arr, q_out), t_in1.shape_nhwc, t_in1.orig_nchw_shape,
            logical_shape_hint=t_in1.logical_shape,
        )
        act_type, clip_fp, direct_nl = ActType.NONE, None, None
    else:
        t_out, act_type, clip_fp, direct_nl = ctx.consume_output_qdq_and_activation(
            node.output[0],
            orig_nchw_hint     = t_in1.orig_nchw_shape,
            fallback_nhwc      = t_in1.shape_nhwc,
            logical_shape_hint = t_in1.logical_shape,
        )

    elem_out_name = t_out.name
    if post_elem_reshape is not None:
        orig_nhwc_r, orig_log_r = post_elem_reshape
        pre_r_name              = f"{t_out.name}__hb_flat_{len(ctx.tensors)}"
        ctx.tensors[pre_r_name] = TensorIR(
            name=pre_r_name, shape_nhwc=t_in1.shape_nhwc, dtype=t_out.dtype,
            quant_scheme=t_out.quant_scheme, scale=t_out.scale.copy(), zero_point=int(t_out.zero_point),
            logical_shape=t_in1.logical_shape,
        )
        t_out.shape_nhwc    = orig_nhwc_r
        t_out.logical_shape = orig_log_r
        elem_out_name       = pre_r_name

    s1                   = float(t_in1.scale.reshape(-1)[0])
    s2                   = float(t_in2.scale.reshape(-1)[0])
    sy                   = float(t_out.scale.reshape(-1)[0])
    out_zp               = int(t_out.zero_point)
    clamp_min, clamp_max = _compute_clamp_bounds_for_dtype(t_out.dtype, act_type, sy, out_zp, clip_fp)

    if is_mul:
        m_mul, r_mul = quantize_multiplier(np.array([(s1 * s2) / sy], dtype=np.float64))
        ctx.layers.append(LayerIR(
            name               = node.name or f"mul_{len(ctx.layers)}",
            op_type            = OpType.ELEMWISE_MUL,
            inputs             = [t_in1.name, t_in2.name],
            output             = elem_out_name,
            act_type           = act_type,
            in_dtype           = t_in1.dtype,
            in2_dtype          = t_in2.dtype,
            w_dtype            = t_in2.dtype,
            out_dtype          = t_out.dtype,
            quant_scheme       = t_out.quant_scheme,
            in_h               = in_h,
            in_w               = in_w,
            in_c               = in_c,
            out_h              = in_h,
            out_w              = in_w,
            out_c              = in_c,
            in_zp              = int(t_in1.zero_point),
            in2_zp             = int(t_in2.zero_point),
            out_zp             = out_zp,
            clamp_min          = clamp_min,
            clamp_max          = clamp_max,
            effective_bias_i32 = np.zeros((1,), dtype=np.int32),
            mult_i32           = m_mul,
            rshift_u8          = r_mul,
            broadcast_in2      = bcast_in2,
            in1_scale          = s1,
            in2_scale          = s2,
            out_scale          = sy,
        ))
    else:
        m_add, r_add = quantize_multiplier(np.array([s1 / sy, s2 / sy], dtype=np.float64))
        if neg1:
            m_add[0] = -m_add[0]
        if neg2:
            m_add[1] = -m_add[1]
        ctx.layers.append(LayerIR(
            name               = node.name or f"add_{len(ctx.layers)}",
            op_type            = OpType.ELEMWISE_ADD,
            inputs             = [t_in1.name, t_in2.name],
            output             = elem_out_name,
            act_type           = act_type,
            in_dtype           = t_in1.dtype,
            in2_dtype          = t_in2.dtype,
            w_dtype            = t_in2.dtype,
            out_dtype          = t_out.dtype,
            quant_scheme       = t_out.quant_scheme,
            in_h               = in_h,
            in_w               = in_w,
            in_c               = in_c,
            out_h              = in_h,
            out_w              = in_w,
            out_c              = in_c,
            in_zp              = int(t_in1.zero_point),
            in2_zp             = int(t_in2.zero_point),
            out_zp             = out_zp,
            clamp_min          = clamp_min,
            clamp_max          = clamp_max,
            effective_bias_i32 = np.zeros((2,), dtype=np.int32),
            mult_i32           = m_add,
            rshift_u8          = r_add,
            broadcast_in2      = bcast_in2,
            in1_scale          = -s1 if neg1 else s1,
            in2_scale          = -s2 if neg2 else s2,
            out_scale          = sy,
        ))

    if post_elem_reshape is not None:
        ctx.layers.append(LayerIR(
            name=f"{node.name or 'elem'}_hb_out", op_type=OpType.FLATTEN_RESHAPE,
            inputs=[elem_out_name], output=t_out.name, in_dtype=t_out.dtype, out_dtype=t_out.dtype,
            quant_scheme=t_out.quant_scheme, in_h=in_h, in_w=in_w, in_c=in_c,
            out_h=t_out.shape_nhwc[0], out_w=t_out.shape_nhwc[1], out_c=t_out.shape_nhwc[2],
            in_zp=out_zp, out_zp=out_zp,
        ))
    ctx.emit_post_direct_lut_if_needed(t_out, direct_nl, t_in1.orig_nchw_shape)


def handle_identity_or_dropout_node(ctx: OnnxFrontendContext, node: onnx.NodeProto) -> None:
    """Propagate IR tensor alias across `Identity`, `Dropout`, or integer index `Cast`."""
    if node.op_type == "Cast":
        src_ir = ctx.alias_to_ir.get(node.input[0])
        to_dt  = int(_get_attr(node, "to", 0))
        if src_ir is None or ctx.tensors[src_ir].dtype != DType.INT32 or to_dt not in (TensorProto.INT32, TensorProto.INT64):
            raise ValueError(f"Unsupported dynamic Cast to={to_dt} on '{node.name}'.")
    ctx.consumed_nodes.add(id(node))
    src_ir = ctx.alias_to_ir[node.input[0]]
    for out in node.output:
        if out:
            ctx.alias_to_ir[out] = src_ir


def handle_standalone_quantize_node(ctx: OnnxFrontendContext, node: onnx.NodeProto) -> None:
    """Lower standalone rescaling `QuantizeLinear` into `OpType.LUT_ACT`."""
    ctx.consumed_nodes.add(id(node))
    t_in             = ctx.ensure_row_major_tensor(ctx.tensors[ctx.alias_to_ir[node.input[0]]])
    in_h, in_w, in_c = t_in.shape_nhwc
    in_sc            = float(t_in.scale.reshape(-1)[0])
    in_zp            = int(t_in.zero_point)
    q_out            = node.output[0]
    out_sc_arr, out_zp_arr, out_dt = ctx.get_qparams(
        node.input[1], node.input[2] if len(node.input) > 2 else None, q_out,
    )
    out_sc = float(out_sc_arr.reshape(-1)[0])
    out_zp = _scalar_zp(out_zp_arr, q_out)
    t_out  = ctx.register_q_output(
        q_out, out_dt, out_sc, out_zp, t_in.shape_nhwc, t_in.orig_nchw_shape,
        logical_shape_hint=t_in.logical_shape,
    )
    lut = build_lut_256(lambda x: x, t_in.dtype, in_sc, in_zp, out_dt, out_sc, out_zp)
    ctx.layers.append(LayerIR(
        name         = node.name or f"rescale_lut_{len(ctx.layers)}",
        op_type      = OpType.LUT_ACT,
        inputs       = [t_in.name],
        output       = t_out.name,
        in_dtype     = t_in.dtype,
        out_dtype    = out_dt,
        quant_scheme = t_out.quant_scheme,
        in_h         = in_h,
        in_w         = in_w,
        in_c         = in_c,
        out_h        = in_h,
        out_w        = in_w,
        out_c        = in_c,
        in_zp        = in_zp,
        out_zp       = out_zp,
        clamp_min    = out_dt.qmin_qmax[0],
        clamp_max    = out_dt.qmin_qmax[1],
        lut_bytes    = lut,
        in1_scale    = in_sc,
        out_scale    = out_sc,
    ))


def handle_prelu_node(ctx: OnnxFrontendContext, node: onnx.NodeProto) -> None:
    """Lower `PRelu`: scalar slope -> 256B `LUT_ACT`; per-channel slope -> `OpType.PRELU` (Q16)."""
    ctx.consumed_nodes.add(id(node))
    t_in             = ctx.ensure_row_major_tensor(ctx.tensors[ctx.alias_to_ir[node.input[0]]])
    in_h, in_w, in_c = t_in.shape_nhwc
    in_sc            = float(t_in.scale.reshape(-1)[0])
    in_zp            = int(t_in.zero_point)

    if not ctx.is_const_expr(node.input[1]):
        raise ValueError(f"PRelu '{node.name}' requires static constant slope.")
    slope_fp = ctx.eval_const_fp(node.input[1]).astype(np.float64)

    t_out, act_type, clip_fp, _ = ctx.consume_output_qdq_and_activation(
        node.output[0], t_in.orig_nchw_shape, t_in.shape_nhwc, logical_shape_hint=t_in.logical_shape,
    ) if any(c.op_type in ("QuantizeLinear", "Relu", "Clip") for c in ctx.consumers.get(node.output[0], [])) else (
        *ctx.consume_optional_passthrough_qdq(
            node.output[0], t_in, t_in.shape_nhwc, t_in.orig_nchw_shape, logical_shape_hint=t_in.logical_shape,
        ), None
    )
    out_sc     = float(t_out.scale.reshape(-1)[0])
    out_zp     = int(t_out.zero_point)
    cmin, cmax = _compute_clamp_bounds_for_dtype(t_out.dtype, act_type, out_sc, out_zp, clip_fp)

    flat_s = slope_fp.reshape(-1)
    if flat_s.size == 1 or np.allclose(flat_s, flat_s[0]):
        alpha = float(flat_s[0])
        lut   = build_lut_256(
            lambda x, a=alpha: np.where(x >= 0.0, x, a * x),
            t_in.dtype, in_sc, in_zp, t_out.dtype, out_sc, out_zp, cmin, cmax,
        )
        ctx.layers.append(LayerIR(
            name         = node.name or f"prelu_lut_{len(ctx.layers)}",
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
        return

    if flat_s.size == in_c:
        slope_1d = flat_s
    else:
        raise ValueError(f"PRelu '{node.name}' slope size={flat_s.size} incompatible with channels={in_c}.")

    slopes_q16 = np.clip(np.rint(slope_1d * 65536.0), -2147483648, 2147483647).astype(np.int32)
    m_pos, r_pos = quantize_multiplier(np.array([in_sc / out_sc], dtype=np.float64))
    ctx.layers.append(LayerIR(
        name               = node.name or f"prelu_{len(ctx.layers)}",
        op_type            = OpType.PRELU,
        inputs             = [t_in.name],
        output             = t_out.name,
        act_type           = act_type,
        in_dtype           = t_in.dtype,
        out_dtype          = t_out.dtype,
        quant_scheme       = t_out.quant_scheme,
        in_h               = in_h,
        in_w               = in_w,
        in_c               = in_c,
        out_h              = in_h,
        out_w              = in_w,
        out_c              = in_c,
        in_zp              = in_zp,
        out_zp             = out_zp,
        clamp_min          = cmin,
        clamp_max          = cmax,
        effective_bias_i32 = np.array([-in_zp], dtype=np.int32),
        mult_i32           = m_pos.astype(np.int32),
        rshift_u8          = r_pos.astype(np.uint8),
        prelu_slopes_q16   = slopes_q16,
        in1_scale          = in_sc,
        out_scale          = out_sc,
    ))


def handle_batchnorm_node(ctx: OnnxFrontendContext, node: onnx.NodeProto) -> None:
    """Fold `BatchNormalization` into per-channel `ELEMWISE_MUL + ELEMWISE_ADD` (or `LUT_ACT` if scalar/1ch)."""
    ctx.consumed_nodes.add(id(node))
    t_in_raw         = ctx.ensure_row_major_tensor(ctx.tensors[ctx.alias_to_ir[node.input[0]]])
    gamma            = ctx.eval_const_fp(node.input[1]).astype(np.float64).reshape(-1)
    t_in, _          = _ensure_ncl_as_nhwc(ctx, t_in_raw, expected_c=int(gamma.size))
    in_h, in_w, in_c = t_in.shape_nhwc
    in_sc            = float(t_in.scale.reshape(-1)[0])
    in_zp            = int(t_in.zero_point)
    eps_val          = float(_get_attr(node, "epsilon", 1e-5))

    beta  = ctx.eval_const_fp(node.input[2]).astype(np.float64).reshape(-1)
    mean  = ctx.eval_const_fp(node.input[3]).astype(np.float64).reshape(-1)
    var   = ctx.eval_const_fp(node.input[4]).astype(np.float64).reshape(-1)

    inv_std   = 1.0 / np.sqrt(np.maximum(var, 0.0) + eps_val)
    eff_scale = gamma * inv_std
    eff_bias  = beta - mean * eff_scale

    t_out, act_type, clip_fp, direct_nl = ctx.consume_output_qdq_and_activation(
        node.output[0], t_in.orig_nchw_shape, t_in.shape_nhwc, logical_shape_hint=t_in.logical_shape,
    ) if any(c.op_type in ("QuantizeLinear", "Relu", "Clip") for c in ctx.consumers.get(node.output[0], [])) else (
        *ctx.consume_optional_passthrough_qdq(
            node.output[0], t_in, t_in.shape_nhwc, t_in.orig_nchw_shape, logical_shape_hint=t_in.logical_shape,
        ), None
    )
    out_sc     = float(t_out.scale.reshape(-1)[0])
    out_zp     = int(t_out.zero_point)
    cmin, cmax = _compute_clamp_bounds_for_dtype(t_out.dtype, act_type, out_sc, out_zp, clip_fp)

    if in_c == 1 or (np.allclose(eff_scale, eff_scale[0]) and np.allclose(eff_bias, eff_bias[0])):
        a_s = float(eff_scale[0])
        b_s = float(eff_bias[0])
        lut = build_lut_256(
            lambda x, a=a_s, b=b_s: x * a + b,
            t_in.dtype, in_sc, in_zp, t_out.dtype, out_sc, out_zp, cmin, cmax,
        )
        ctx.layers.append(LayerIR(
            name         = node.name or f"bn_lut_{len(ctx.layers)}",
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
        ctx.emit_post_direct_lut_if_needed(t_out, direct_nl, t_in.orig_nchw_shape)
        return

    b_name_base = node.name or f"bn_{len(ctx.layers)}"
    t_scale = ctx.materialize_fp_array_tensor(
        f"{b_name_base}_sc", eff_scale, (1, 1, in_c), (1, in_c, 1, 1) if t_in.orig_nchw_shape else (1, 1, in_c), None, t_in.dtype,
    )
    t_bias = ctx.materialize_fp_array_tensor(
        f"{b_name_base}_bi", eff_bias, (1, 1, in_c), (1, in_c, 1, 1) if t_in.orig_nchw_shape else (1, 1, in_c), None, t_in.dtype,
    )
    sc_w     = float(t_scale.scale.reshape(-1)[0])
    zp_w     = int(t_scale.zero_point)
    in_q0, in_q1 = t_in.dtype.qmin_qmax
    w_q0, w_q1   = t_scale.dtype.qmin_qmax
    x_abs_max    = max(abs(in_q0 - in_zp), abs(in_q1 - in_zp)) * in_sc
    w_abs_max    = max(abs(w_q0 - zp_w), abs(w_q1 - zp_w)) * sc_w
    s_mid        = max((x_abs_max * w_abs_max) / 127.0, 1e-8)

    mid_name = f"{t_out.name}__bn_mul_{len(ctx.tensors)}"
    t_mid    = TensorIR(
        name            = mid_name,
        shape_nhwc      = t_in.shape_nhwc,
        dtype           = DType.INT8,
        quant_scheme    = QuantScheme.PER_TENSOR_SYM,
        scale           = np.array(s_mid, dtype=np.float32),
        zero_point      = 0,
        orig_nchw_shape = t_in.orig_nchw_shape,
        logical_shape   = t_in.logical_shape,
    )
    ctx.tensors[mid_name] = t_mid
    m_mul, r_mul = quantize_multiplier(np.array([(in_sc * sc_w) / s_mid], dtype=np.float64))
    ctx.layers.append(LayerIR(
        name               = f"{b_name_base}_mul",
        op_type            = OpType.ELEMWISE_MUL,
        inputs             = [t_in.name, t_scale.name],
        output             = mid_name,
        act_type           = ActType.NONE,
        in_dtype           = t_in.dtype,
        in2_dtype          = t_scale.dtype,
        w_dtype            = t_scale.dtype,
        out_dtype          = DType.INT8,
        quant_scheme       = QuantScheme.PER_TENSOR_SYM,
        in_h               = in_h,
        in_w               = in_w,
        in_c               = in_c,
        out_h              = in_h,
        out_w              = in_w,
        out_c              = in_c,
        in_zp              = in_zp,
        in2_zp             = zp_w,
        out_zp             = 0,
        clamp_min          = -128,
        clamp_max          = 127,
        effective_bias_i32 = np.zeros((1,), dtype=np.int32),
        mult_i32           = m_mul,
        rshift_u8          = r_mul,
        broadcast_in2      = True,
        in1_scale          = in_sc,
        in2_scale          = sc_w,
        out_scale          = s_mid,
    ))

    s_b = float(t_bias.scale.reshape(-1)[0])
    m_add, r_add = quantize_multiplier(np.array([s_mid / out_sc, s_b / out_sc], dtype=np.float64))
    ctx.layers.append(LayerIR(
        name               = f"{b_name_base}_add",
        op_type            = OpType.ELEMWISE_ADD,
        inputs             = [mid_name, t_bias.name],
        output             = t_out.name,
        act_type           = act_type,
        in_dtype           = DType.INT8,
        in2_dtype          = t_bias.dtype,
        w_dtype            = t_bias.dtype,
        out_dtype          = t_out.dtype,
        quant_scheme       = t_out.quant_scheme,
        in_h               = in_h,
        in_w               = in_w,
        in_c               = in_c,
        out_h              = in_h,
        out_w              = in_w,
        out_c              = in_c,
        in_zp              = 0,
        in2_zp             = int(t_bias.zero_point),
        out_zp             = out_zp,
        clamp_min          = cmin,
        clamp_max          = cmax,
        effective_bias_i32 = np.zeros((2,), dtype=np.int32),
        mult_i32           = m_add,
        rshift_u8          = r_add,
        broadcast_in2      = True,
        in1_scale          = s_mid,
        in2_scale          = s_b,
        out_scale          = out_sc,
    ))
    ctx.emit_post_direct_lut_if_needed(t_out, direct_nl, t_in.orig_nchw_shape)


def _where_bcast_code(src_nhwc: tuple[int, int, int], out_nhwc: tuple[int, int, int]) -> int:
    """Encode broadcast mode for `WHERE_SELECT`: 0=full [M,C], 1=[1,1,C], 2=[M,1], 3=[1,1,1]."""
    sh, sw, sc = src_nhwc
    oh, ow, oc = out_nhwc
    if (sh, sw, sc) == (oh, ow, oc):
        return 0
    if (sh, sw, sc) == (1, 1, 1):
        return 3
    if (sh, sw) == (1, 1) and sc == oc:
        return 1
    if (sh, sw) == (oh, ow) and sc == 1:
        return 2
    raise ValueError(f"Unsupported Where broadcast from {src_nhwc} to {out_nhwc}.")


def handle_where_node(ctx: OnnxFrontendContext, node: onnx.NodeProto) -> None:
    """Lower `Where(condition, X, Y)` into `OpType.WHERE_SELECT` (`HW_ACCELERATED = 0`)."""
    ctx.consumed_nodes.add(id(node))
    cond_name, x_name, y_name = node.input[0], node.input[1], node.input[2]

    # Resolve condition tensor into arena (materialize if static constant).
    if cond_name in ctx.alias_to_ir:
        t_cond = ctx.ensure_row_major_tensor(ctx.tensors[ctx.alias_to_ir[cond_name]])
    elif ctx.is_const_expr(cond_name):
        c_bool = (ctx.eval_const_fp(cond_name) != 0).astype(np.float64)
        c_sh   = c_bool.shape or (1,)
        c_nhwc, c_orig = _onnx_shape_to_nhwc(c_sh, nchw_4d=(len(c_sh) == 4 and c_sh[0] == 1))
        t_cond = ctx.materialize_fp_array_tensor(
            f"{cond_name}_bool", c_bool, c_nhwc, c_sh, c_orig, DType.UINT8,
        )
    else:
        raise ValueError(f"Unresolved Where condition '{cond_name}' on '{node.name}'.")

    def _resolve_val_operand(name: str, ref_hint: TensorIR | None) -> tuple[TensorIR | None, float | None]:
        if name in ctx.alias_to_ir:
            return ctx.ensure_row_major_tensor(ctx.tensors[ctx.alias_to_ir[name]]), None
        if ctx.is_const_expr(name):
            arr = ctx.eval_const_fp(name)
            if arr.size == 1:
                return None, float(arr.reshape(-1)[0])
            c_sh = arr.shape
            use_nchw = (ref_hint is not None and ref_hint.orig_nchw_shape is not None and len(c_sh) == 4)
            c_nhwc, c_orig = _onnx_shape_to_nhwc(c_sh, nchw_4d=use_nchw)
            t_m = ctx.materialize_const_tensor(
                name, c_nhwc, c_sh, c_orig, ref_hint.dtype if ref_hint is not None else DType.INT8,
            )
            return t_m, None
        raise ValueError(f"Unresolved Where operand '{name}' on '{node.name}'.")

    t_x_pre = ctx.tensors[ctx.alias_to_ir[x_name]] if x_name in ctx.alias_to_ir else None
    t_y_pre = ctx.tensors[ctx.alias_to_ir[y_name]] if y_name in ctx.alias_to_ir else None
    t_x, x_scalar_fp = _resolve_val_operand(x_name, t_y_pre or t_cond)
    t_y, y_scalar_fp = _resolve_val_operand(y_name, t_x or t_cond)

    active_ts = [t for t in (t_x, t_y, t_cond) if t is not None]
    out_h = max(t.shape_nhwc[0] for t in active_ts)
    out_w = max(t.shape_nhwc[1] for t in active_ts)
    out_c = max(t.shape_nhwc[2] for t in active_ts)
    out_nhwc = (out_h, out_w, out_c)

    t_ref = t_x if t_x is not None else (t_y if t_y is not None else t_cond)
    orig_nchw = (1, out_c, out_h, out_w) if t_ref.orig_nchw_shape is not None else None
    out_log   = orig_nchw or (1, out_h, out_w, out_c) if orig_nchw is not None else (1, out_h, out_w, out_c)
    if t_ref.logical_shape is not None and orig_nchw is None:
        out_log = tuple(
            max(int((t.logical_shape or t.shape_nhwc)[i]) if i < len(t.logical_shape or t.shape_nhwc) else 1 for t in active_ts)
            for i in range(max(len(t.logical_shape or t.shape_nhwc) for t in active_ts))
        )

    t_out, act_type, clip_fp = ctx.consume_optional_passthrough_qdq(
        node.output[0], t_ref, out_nhwc, orig_nchw, logical_shape_hint=out_log,
    )
    out_sc     = float(t_out.scale.reshape(-1)[0])
    out_zp     = int(t_out.zero_point)
    cmin, cmax = _compute_clamp_bounds_for_dtype(t_out.dtype, act_type, out_sc, out_zp, clip_fp)

    scalar_flags = 0
    x_scalar_b   = 0
    y_scalar_b   = 0
    x_lut: bytes | None = None
    y_lut: bytes | None = None
    in_list = [t_cond.name]

    if x_scalar_fp is not None:
        scalar_flags |= 1
        x_q = int(np.clip(np.rint(x_scalar_fp / out_sc) + out_zp, cmin, cmax))
        x_scalar_b = x_q & 0xFF
        x_bcast = 3
    else:
        assert t_x is not None
        in_list.append(t_x.name)
        x_bcast = _where_bcast_code(t_x.shape_nhwc, out_nhwc)
        x_sc = float(t_x.scale.reshape(-1)[0])
        if t_x.dtype != t_out.dtype or int(t_x.zero_point) != out_zp or not np.isclose(x_sc, out_sc) or act_type != ActType.NONE:
            x_lut = build_lut_256(lambda v: v, t_x.dtype, x_sc, int(t_x.zero_point), t_out.dtype, out_sc, out_zp, cmin, cmax)

    if y_scalar_fp is not None:
        scalar_flags |= 2
        y_q = int(np.clip(np.rint(y_scalar_fp / out_sc) + out_zp, cmin, cmax))
        y_scalar_b = y_q & 0xFF
        y_bcast = 3
    else:
        assert t_y is not None
        in_list.append(t_y.name)
        y_bcast = _where_bcast_code(t_y.shape_nhwc, out_nhwc)
        y_sc = float(t_y.scale.reshape(-1)[0])
        if t_y.dtype != t_out.dtype or int(t_y.zero_point) != out_zp or not np.isclose(y_sc, out_sc) or act_type != ActType.NONE:
            y_lut = build_lut_256(lambda v: v, t_y.dtype, y_sc, int(t_y.zero_point), t_out.dtype, out_sc, out_zp, cmin, cmax)

    if t_cond.dtype == DType.INT32:
        scalar_flags |= 4
    cond_bcast = _where_bcast_code(t_cond.shape_nhwc, out_nhwc)
    bcast_mask = cond_bcast | (x_bcast << 2) | (y_bcast << 4)

    ctx.layers.append(LayerIR(
        name               = node.name or f"where_{len(ctx.layers)}",
        op_type            = OpType.WHERE_SELECT,
        inputs             = in_list,
        output             = t_out.name,
        act_type           = act_type,
        in_dtype           = t_cond.dtype,
        in2_dtype          = t_x.dtype if t_x is not None else t_out.dtype,
        w_dtype            = t_y.dtype if t_y is not None else t_out.dtype,
        out_dtype          = t_out.dtype,
        quant_scheme       = t_out.quant_scheme,
        in_h               = t_cond.shape_nhwc[0],
        in_w               = t_cond.shape_nhwc[1],
        in_c               = t_cond.shape_nhwc[2],
        out_h              = out_h,
        out_w              = out_w,
        out_c              = out_c,
        in_zp              = int(t_cond.zero_point),
        out_zp             = out_zp,
        clamp_min          = cmin,
        clamp_max          = cmax,
        where_scalar_flags = scalar_flags,
        where_x_scalar     = x_scalar_b,
        where_y_scalar     = y_scalar_b,
        where_bcast_mask   = bcast_mask,
        where_x_lut        = x_lut,
        where_y_lut        = y_lut,
        in1_scale          = float(t_ref.scale.reshape(-1)[0]),
        out_scale          = out_sc,
    ))
