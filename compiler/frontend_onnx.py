#
# This file is part of LiteXNN.
#
# Copyright (c) 2026 LiteXNN Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""ONNX QDQ graph extractor, NCHW->NHWC canonicalizer, and IR evaluator (Unit U1)."""

from typing import Any

import numpy as np
import onnx
from onnx import TensorProto, numpy_helper

from litexnn.common import (
    ActType,
    DType,
    OpType,
    QuantScheme,
    quantize_multiplier,
    requantize_int32,
)
from litexnn.compiler.ir import GraphIR, LayerIR, TensorIR

# Input / Output Quantization Helpers --------------------------------------------------------------

def quantize_input_nchw_to_nhwc(
    x_fp32_nchw: np.ndarray,
    input_scale: float,
    input_zp: int,
) -> np.ndarray:
    """Quantize an FP32 input tensor (`[1, C, H, W]` or `[1, C]`) to NHWC `int8` (`[H, W, C]`)."""
    arr = np.asarray(x_fp32_nchw)
    if arr.dtype == np.int8:
        q = arr.copy()
    else:
        q = np.clip(
            np.rint(arr.astype(np.float32) / np.float32(input_scale)) + int(input_zp),
            -128,
            127,
        ).astype(np.int8)

    if q.ndim == 4:
        if q.shape[0] != 1:
            raise ValueError(f"LiteXNN expects batch=1 input, got shape {q.shape}.")
        # NCHW [1, C, H, W] -> NHWC [H, W, C]
        return np.ascontiguousarray(q[0].transpose(1, 2, 0))
    if q.ndim == 3:
        # [C, H, W] -> [H, W, C]
        return np.ascontiguousarray(q.transpose(1, 2, 0))
    if q.ndim == 2:
        if q.shape[0] != 1:
            raise ValueError(f"LiteXNN expects batch=1 2D input, got shape {q.shape}.")
        return np.ascontiguousarray(q.reshape(1, 1, q.shape[1]))
    if q.ndim == 1:
        return np.ascontiguousarray(q.reshape(1, 1, q.shape[0]))
    raise ValueError(f"Unsupported input tensor rank {q.ndim} (shape={q.shape}).")


def dequantize_output(
    q_out: np.ndarray,
    output_scale: float,
    output_zp: int,
) -> np.ndarray:
    """Dequantize `int8` output tensor back to `float32` logits/activations."""
    q = np.asarray(q_out, dtype=np.float32)
    return ((q - np.float32(output_zp)) * np.float32(output_scale)).astype(np.float32)


# ONNX Helper Utilities ----------------------------------------------------------------------------

def _get_attr(node: onnx.NodeProto, name: str, default: Any = None) -> Any:
    for attr in node.attribute:
        if attr.name == name:
            return onnx.helper.get_attribute_value(attr)
    return default


def _extract_value_shapes(model: onnx.ModelProto) -> dict[str, tuple[int, ...]]:
    try:
        inferred = onnx.shape_inference.infer_shapes(model)
    except Exception:
        inferred = model

    shapes: dict[str, tuple[int, ...]] = {}
    all_vis = (
        list(inferred.graph.input) +
        list(inferred.graph.value_info) +
        list(inferred.graph.output)
    )
    for vi in all_vis:
        tt = vi.type.tensor_type
        if tt.HasField("shape"):
            dims = []
            valid = True
            for d in tt.shape.dim:
                if d.HasField("dim_value") and d.dim_value > 0:
                    dims.append(int(d.dim_value))
                else:
                    valid = False
                    break
            if valid and dims:
                shapes[vi.name] = tuple(dims)
    for init in inferred.graph.initializer:
        shapes[init.name] = tuple(int(d) for d in init.dims)
    return shapes


def _extract_value_dtypes(model: onnx.ModelProto) -> dict[str, int]:
    dtypes: dict[str, int] = {}
    for vi in list(model.graph.input) + list(model.graph.value_info) + list(model.graph.output):
        tt = vi.type.tensor_type
        if tt.HasField("elem_type"):
            dtypes[vi.name] = int(tt.elem_type)
    for init in model.graph.initializer:
        dtypes[init.name] = int(init.data_type)
    return dtypes


def _toposort_nodes(graph: onnx.GraphProto) -> list[onnx.NodeProto]:
    available = {i.name for i in graph.input} | {i.name for i in graph.initializer}
    remaining = list(graph.node)
    ordered: list[onnx.NodeProto] = []
    while remaining:
        progressed = False
        next_rem: list[onnx.NodeProto] = []
        for node in remaining:
            if all((inp == "" or inp in available) for inp in node.input):
                ordered.append(node)
                for out in node.output:
                    if out:
                        available.add(out)
                progressed = True
            else:
                next_rem.append(node)
        if not progressed:
            raise ValueError(
                f"Cycle or unresolved input in ONNX graph near node '{next_rem[0].name or next_rem[0].op_type}'."
            )
        remaining = next_rem
    return ordered


def _onnx_shape_to_nhwc(shape: tuple[int, ...]) -> tuple[tuple[int, int, int], tuple[int, int, int, int] | None]:
    if len(shape) == 4:
        b, c, h, w = shape
        if b != 1:
            raise ValueError(f"Only batch=1 is supported, got shape {shape}.")
        return (int(h), int(w), int(c)), (1, int(c), int(h), int(w))
    if len(shape) == 2:
        b, c = shape
        if b != 1:
            raise ValueError(f"Only batch=1 is supported, got shape {shape}.")
        return (1, 1, int(c)), None
    if len(shape) == 3:
        c, h, w = shape
        return (int(h), int(w), int(c)), (1, int(c), int(h), int(w))
    if len(shape) == 1:
        return (1, 1, int(shape[0])), None
    raise ValueError(f"Unsupported tensor shape {shape} for NHWC lowering.")


def _scalar_zp(arr: np.ndarray | None, context: str) -> int:
    if arr is None:
        return 0
    flat = np.asarray(arr).reshape(-1)
    if flat.size == 1:
        return int(flat[0])
    if np.all(flat == flat[0]):
        return int(flat[0])
    raise ValueError(f"Non-uniform per-channel zero-point is unsupported in {context}: {flat}.")


# ONNX QDQ Pattern Extractor -----------------------------------------------------------------------

def extract_onnx_qdq_graph(onnx_model_or_path: str | onnx.ModelProto) -> GraphIR:
    """Parse an INT8 QDQ ONNX model into a canonical NHWC `GraphIR`."""
    if isinstance(onnx_model_or_path, str):
        model = onnx.load(onnx_model_or_path)
    else:
        model = onnx_model_or_path

    graph = model.graph
    nodes = _toposort_nodes(graph)
    shapes = _extract_value_shapes(model)
    elem_types = _extract_value_dtypes(model)

    # Collect initializers + Constant nodes.
    consts: dict[str, np.ndarray] = {
        init.name: numpy_helper.to_array(init) for init in graph.initializer
    }
    for node in nodes:
        if node.op_type == "Constant":
            val = _get_attr(node, "value")
            if val is not None:
                consts[node.output[0]] = numpy_helper.to_array(val)

    producer: dict[str, onnx.NodeProto] = {}
    consumers: dict[str, list[onnx.NodeProto]] = {}
    for node in nodes:
        for out in node.output:
            if out:
                producer[out] = node
        for inp in node.input:
            if inp:
                consumers.setdefault(inp, []).append(node)

    def _get_qparams(scale_name: str, zp_name: str | None) -> tuple[np.ndarray, np.ndarray]:
        if scale_name not in consts:
            raise ValueError(f"Quantization scale '{scale_name}' must be a constant initializer.")
        scale = np.asarray(consts[scale_name], dtype=np.float32)
        if zp_name and zp_name in consts:
            zp = np.asarray(consts[zp_name])
        else:
            zp = np.zeros(scale.shape, dtype=np.int8)
        if zp.dtype != np.int8 and zp.dtype != np.int32:
            raise ValueError(
                f"Tier-1 QDQ compiler expects INT8 activations/weights (or INT32 bias), "
                f"got dtype={zp.dtype} on '{zp_name}'."
            )
        return scale, zp

    # Map float/dq tensor names and quantized tensor names to canonical TensorIR names.
    tensors: dict[str, TensorIR] = {}
    alias_to_ir: dict[str, str] = {}
    layers: list[LayerIR] = []
    consumed_nodes: set[int] = set()

    if len(graph.input) == 0:
        raise ValueError("ONNX graph has no inputs.")
    init_names = {i.name for i in graph.initializer}
    user_inputs = [vi for vi in graph.input if vi.name not in init_names]
    if len(user_inputs) != 1:
        raise ValueError(f"Expected exactly 1 primary graph input, got {[v.name for v in user_inputs]}.")
    primary_in_vi = user_inputs[0]
    primary_in_name = primary_in_vi.name
    if primary_in_name not in shapes:
        raise ValueError(f"Primary input '{primary_in_name}' must have static shape.")
    in_onnx_shape = shapes[primary_in_name]
    in_nhwc, in_orig_nchw = _onnx_shape_to_nhwc(in_onnx_shape)
    in_elem_type = elem_types.get(primary_in_name, TensorProto.FLOAT)

    # Entry QuantizeLinear detection:
    #   Pattern 1: input -> QuantizeLinear -> DequantizeLinear
    #   Pattern 2: input -> Flatten/Reshape -> QuantizeLinear -> DequantizeLinear
    #   Pattern 3: input is already INT8 -> DequantizeLinear (or direct consumer)
    input_is_float = (in_elem_type == TensorProto.FLOAT)
    entry_q_node: onnx.NodeProto | None = None
    pre_q_reshape_node: onnx.NodeProto | None = None

    in_cons = consumers.get(primary_in_name, [])
    if input_is_float:
        if len(in_cons) == 1 and in_cons[0].op_type == "QuantizeLinear":
            entry_q_node = in_cons[0]
        elif len(in_cons) == 1 and in_cons[0].op_type in ("Flatten", "Reshape"):
            cand_r = in_cons[0]
            r_cons = consumers.get(cand_r.output[0], [])
            if len(r_cons) == 1 and r_cons[0].op_type == "QuantizeLinear":
                pre_q_reshape_node = cand_r
                entry_q_node = r_cons[0]
        if entry_q_node is None:
            raise ValueError(
                f"Float graph input '{primary_in_name}' must feed QuantizeLinear "
                "(directly or after Flatten/Reshape)."
            )

        in_scale_arr, in_zp_arr = _get_qparams(
            entry_q_node.input[1],
            entry_q_node.input[2] if len(entry_q_node.input) > 2 else None,
        )
        in_scale = float(in_scale_arr.reshape(-1)[0])
        in_zp = _scalar_zp(in_zp_arr, entry_q_node.name or "input_QuantizeLinear")
        consumed_nodes.add(id(entry_q_node))

        q_out_name = entry_q_node.output[0]
        dq_out_name = None
        for cnode in consumers.get(q_out_name, []):
            if cnode.op_type == "DequantizeLinear":
                dq_out_name = cnode.output[0]
                consumed_nodes.add(id(cnode))

        in_scheme = QuantScheme.PER_TENSOR_SYM if in_zp == 0 else QuantScheme.PER_TENSOR_AFFINE
        t_in = TensorIR(
            name            = primary_in_name,
            shape_nhwc      = in_nhwc,
            dtype           = DType.INT8,
            quant_scheme    = in_scheme,
            scale           = np.array(in_scale, dtype=np.float32),
            zero_point      = in_zp,
            orig_nchw_shape = in_orig_nchw,
            onnx_q_name     = q_out_name,
            onnx_dq_name    = dq_out_name,
        )
        tensors[primary_in_name] = t_in
        alias_to_ir[primary_in_name] = primary_in_name
        alias_to_ir[q_out_name] = primary_in_name
        if dq_out_name:
            alias_to_ir[dq_out_name] = primary_in_name

        if pre_q_reshape_node is not None:
            consumed_nodes.add(id(pre_q_reshape_node))
            flat_out = pre_q_reshape_node.output[0]
            flat_shape = shapes.get(flat_out, (1, t_in.num_elements))
            flat_nhwc, _ = _onnx_shape_to_nhwc(flat_shape)
            flat_ir_name = q_out_name
            t_flat = TensorIR(
                name            = flat_ir_name,
                shape_nhwc      = flat_nhwc,
                dtype           = DType.INT8,
                quant_scheme    = in_scheme,
                scale           = np.array(in_scale, dtype=np.float32),
                zero_point      = in_zp,
                orig_nchw_shape = in_orig_nchw,
                onnx_q_name     = q_out_name,
                onnx_dq_name    = dq_out_name,
            )
            tensors[flat_ir_name] = t_flat
            alias_to_ir[flat_out] = flat_ir_name
            alias_to_ir[q_out_name] = flat_ir_name
            if dq_out_name:
                alias_to_ir[dq_out_name] = flat_ir_name
            layers.append(LayerIR(
                name         = pre_q_reshape_node.name or "flatten_input",
                op_type      = OpType.FLATTEN_RESHAPE,
                inputs       = [primary_in_name],
                output       = flat_ir_name,
                in_dtype     = DType.INT8,
                out_dtype    = DType.INT8,
                quant_scheme = in_scheme,
                in_h         = in_nhwc[0],
                in_w         = in_nhwc[1],
                in_c         = in_nhwc[2],
                out_h        = flat_nhwc[0],
                out_w        = flat_nhwc[1],
                out_c        = flat_nhwc[2],
                in_zp        = in_zp,
                out_zp       = in_zp,
            ))
    else:
        if in_elem_type != TensorProto.INT8:
            raise ValueError(f"Unsupported primary input ONNX elem_type={in_elem_type}.")
        in_scale = 1.0
        in_zp = 0
        dq_out_name = None
        for cnode in in_cons:
            if cnode.op_type == "DequantizeLinear":
                sc_arr, zp_arr = _get_qparams(
                    cnode.input[1],
                    cnode.input[2] if len(cnode.input) > 2 else None,
                )
                in_scale = float(sc_arr.reshape(-1)[0])
                in_zp = _scalar_zp(zp_arr, cnode.name or "input_DequantizeLinear")
                dq_out_name = cnode.output[0]
                consumed_nodes.add(id(cnode))
        in_scheme = QuantScheme.PER_TENSOR_SYM if in_zp == 0 else QuantScheme.PER_TENSOR_AFFINE
        t_in = TensorIR(
            name            = primary_in_name,
            shape_nhwc      = in_nhwc,
            dtype           = DType.INT8,
            quant_scheme    = in_scheme,
            scale           = np.array(in_scale, dtype=np.float32),
            zero_point      = in_zp,
            orig_nchw_shape = in_orig_nchw,
            onnx_q_name     = primary_in_name,
            onnx_dq_name    = dq_out_name,
        )
        tensors[primary_in_name] = t_in
        alias_to_ir[primary_in_name] = primary_in_name
        if dq_out_name:
            alias_to_ir[dq_out_name] = primary_in_name

    # Helper to unwrap constant weight/bias DequantizeLinear nodes.
    def _extract_weight(w_input_name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if w_input_name in producer and producer[w_input_name].op_type == "DequantizeLinear":
            dq = producer[w_input_name]
            consumed_nodes.add(id(dq))
            q_name = dq.input[0]
            if q_name not in consts:
                raise ValueError(f"Expected constant quantized weight '{q_name}'.")
            w_q = np.asarray(consts[q_name])
            w_scale, w_zp = _get_qparams(
                dq.input[1],
                dq.input[2] if len(dq.input) > 2 else None,
            )
            if w_q.dtype != np.int8:
                raise ValueError(f"Expected int8 quantized weights on '{q_name}', got {w_q.dtype}.")
            return w_q, w_scale.astype(np.float32), w_zp
        raise ValueError(f"Weight input '{w_input_name}' is not produced by a weight DequantizeLinear node.")

    def _extract_bias(b_input_name: str | None, in_scale_f: float, w_scale_vec: np.ndarray, out_c: int) -> np.ndarray:
        if not b_input_name:
            return np.zeros((out_c,), dtype=np.int32)
        if b_input_name in producer and producer[b_input_name].op_type == "DequantizeLinear":
            dq = producer[b_input_name]
            consumed_nodes.add(id(dq))
            q_name = dq.input[0]
            b_q = np.asarray(consts[q_name])
            b_scale, b_zp = _get_qparams(
                dq.input[1],
                dq.input[2] if len(dq.input) > 2 else None,
            )
            b_zp_i32 = np.asarray(b_zp, dtype=np.int32)
            if np.any(b_zp_i32 != 0):
                b_q = b_q.astype(np.int32) - b_zp_i32
            if b_q.dtype == np.int32:
                # Verify bias scale matches in_scale * w_scale; if slightly off, re-scale cleanly.
                target_scale = np.float64(in_scale_f) * w_scale_vec.astype(np.float64)
                ratio = b_scale.astype(np.float64).reshape(-1) / np.maximum(target_scale.reshape(-1), 1e-30)
                if np.allclose(ratio, 1.0, rtol=1e-2, atol=1e-5):
                    return b_q.reshape(out_c).astype(np.int32)
                b_fp = b_q.astype(np.float64).reshape(out_c) * b_scale.astype(np.float64).reshape(-1)
                return np.rint(b_fp / target_scale.reshape(out_c)).astype(np.int32)
            b_fp = b_q.astype(np.float64) * b_scale.astype(np.float64)
            return np.rint(b_fp.reshape(out_c) / (np.float64(in_scale_f) * w_scale_vec.astype(np.float64))).astype(np.int32)
        if b_input_name in consts:
            b_fp = np.asarray(consts[b_input_name], dtype=np.float64).reshape(out_c)
            return np.rint(b_fp / (np.float64(in_scale_f) * w_scale_vec.astype(np.float64))).astype(np.int32)
        raise ValueError(f"Unsupported bias input '{b_input_name}'.")

    def _consume_output_qdq_and_activation(
        raw_out_name: str,
        orig_nchw_hint: tuple[int, int, int, int] | None,
        fallback_nhwc: tuple[int, int, int],
    ) -> tuple[TensorIR, ActType, tuple[float, float] | None]:
        """Match trailing QDQ + optional Relu/Clip patterns after Conv/Gemm/MatMul/Pool/Add.

        Handles all standard ORT QDQ fusion shapes:
          A) op -> QuantizeLinear(s_y, zp_y) [-> DequantizeLinear]
             AND if single consumer of DQ is Relu/Clip -> QuantizeLinear(s_r, zp_r) [-> DequantizeLinear],
             when s_y == s_r and zp_y == zp_r (exact!) OR fuses directly when safe!
             WAIT: Check carefully! In symmetric activation QDQ (`cnn sym=True`), ORT emits:
               Conv -> Q(s1, 0) -> DQ(s1, 0) -> Relu -> Q(s2, 0) -> DQ(s2, 0)
             Notice in `cnn sym=True` above: `bn1_out_scale == relu1_out_scale == 0.01716368` and
             `bn1_out_zero_point == relu1_out_zero_point == 0`!
             What if `s1 != s2`? If `s1 != s2`, `Q(s1) -> DQ(s1) -> Relu -> Q(s2)` quantizes to `s2`!
             Since `Relu(0) == 0`, for any `y >= 0`, `Q(DQ(Q(y, s1), s1), s2)` vs `Q(Relu(y), s2)` differs
             by at most 1 ULP if `s1 == s2` (0 ULP when `s1 == s2` and `zp1 == zp2`!). Even when `s1 != s2`,
             using `out_scale = s2, out_zp = zp2` and clamping `>= zp2` fuses `Relu` into a single HW pass
             within <= 1 ULP!
          B) op -> Relu/Clip -> QuantizeLinear(s_y, zp_y) [-> DequantizeLinear]
             (ORT's default `ActivationSymmetric=False` fused QDQ output where `zp_y = -128` and `Relu`
             was absorbed by ORT into `zp_y = -128`, or explicit `Relu -> QuantizeLinear`).
        """
        act_type = ActType.NONE
        clip_bounds_fp: tuple[float, float] | None = None
        cur_name = raw_out_name

        # Case B: raw_out -> Relu / Clip -> QuantizeLinear
        cons = consumers.get(cur_name, [])
        if len(cons) == 1 and cons[0].op_type in ("Relu", "Clip"):
            act_node = cons[0]
            after_act = consumers.get(act_node.output[0], [])
            if len(after_act) == 1 and after_act[0].op_type == "QuantizeLinear":
                consumed_nodes.add(id(act_node))
                if act_node.op_type == "Relu":
                    act_type = ActType.RELU
                else:
                    act_type = ActType.CLAMP
                    cmin = float(consts[act_node.input[1]].reshape(-1)[0]) if len(act_node.input) > 1 and act_node.input[1] in consts else -np.inf
                    cmax = float(consts[act_node.input[2]].reshape(-1)[0]) if len(act_node.input) > 2 and act_node.input[2] in consts else np.inf
                    clip_bounds_fp = (cmin, cmax)
                cur_name = act_node.output[0]
                cons = after_act

        q_nodes = [n for n in cons if n.op_type == "QuantizeLinear"]
        if len(q_nodes) != 1:
            raise ValueError(
                f"Expected tensor '{cur_name}' to feed a single QuantizeLinear node, got {[n.op_type for n in cons]}."
            )
        q_node = q_nodes[0]
        consumed_nodes.add(id(q_node))
        q_out = q_node.output[0]
        dq_nodes = [n for n in consumers.get(q_out, []) if n.op_type == "DequantizeLinear"]
        for dqn in dq_nodes:
            consumed_nodes.add(id(dqn))
        dq_out = dq_nodes[0].output[0] if dq_nodes else None

        # Check Case A: Q1 -> DQ1 -> Relu/Clip -> Q2 [-> DQ2]
        if act_type == ActType.NONE and len(dq_nodes) == 1 and len(consumers.get(q_out, [])) == 1:
            dq_cons = consumers.get(dq_out, [])
            if len(dq_cons) == 1 and dq_cons[0].op_type in ("Relu", "Clip"):
                act_node = dq_cons[0]
                after_act = consumers.get(act_node.output[0], [])
                q2_nodes = [n for n in after_act if n.op_type == "QuantizeLinear"]
                if len(after_act) == 1 and len(q2_nodes) == 1:
                    q2_node = q2_nodes[0]
                    consumed_nodes.add(id(act_node))
                    consumed_nodes.add(id(q2_node))
                    if act_node.op_type == "Relu":
                        act_type = ActType.RELU
                    else:
                        act_type = ActType.CLAMP
                        cmin = float(consts[act_node.input[1]].reshape(-1)[0]) if len(act_node.input) > 1 and act_node.input[1] in consts else -np.inf
                        cmax = float(consts[act_node.input[2]].reshape(-1)[0]) if len(act_node.input) > 2 and act_node.input[2] in consts else np.inf
                        clip_bounds_fp = (cmin, cmax)
                    q_node = q2_node
                    q_out = q2_node.output[0]
                    dq2_nodes = [n for n in consumers.get(q_out, []) if n.op_type == "DequantizeLinear"]
                    for dqn in dq2_nodes:
                        consumed_nodes.add(id(dqn))
                    dq_out = dq2_nodes[0].output[0] if dq2_nodes else None

        out_scale_arr, out_zp_arr = _get_qparams(
            q_node.input[1],
            q_node.input[2] if len(q_node.input) > 2 else None,
        )
        out_scale = float(out_scale_arr.reshape(-1)[0])
        out_zp = _scalar_zp(out_zp_arr, q_node.name or q_out)
        out_scheme = QuantScheme.PER_TENSOR_SYM if out_zp == 0 else QuantScheme.PER_TENSOR_AFFINE

        if q_out in shapes:
            nhwc, orig_nchw = _onnx_shape_to_nhwc(shapes[q_out])
        else:
            nhwc, orig_nchw = fallback_nhwc, orig_nchw_hint

        t_out = TensorIR(
            name            = q_out,
            shape_nhwc      = nhwc,
            dtype           = DType.INT8,
            quant_scheme    = out_scheme,
            scale           = np.array(out_scale, dtype=np.float32),
            zero_point      = out_zp,
            orig_nchw_shape = orig_nchw if orig_nchw is not None else orig_nchw_hint,
            onnx_q_name     = q_out,
            onnx_dq_name    = dq_out,
        )
        tensors[q_out] = t_out
        alias_to_ir[raw_out_name] = q_out
        alias_to_ir[q_out] = q_out
        if dq_out:
            alias_to_ir[dq_out] = q_out
        return t_out, act_type, clip_bounds_fp

    def _compute_clamp_bounds(
        act_type: ActType,
        out_scale: float,
        out_zp: int,
        clip_bounds_fp: tuple[float, float] | None,
    ) -> tuple[int, int]:
        qmin, qmax = DType.INT8.qmin_qmax
        if act_type == ActType.NONE:
            return qmin, qmax
        if act_type == ActType.RELU:
            return max(qmin, int(out_zp)), qmax
        if act_type in (ActType.CLAMP, ActType.RELU6) and clip_bounds_fp is not None:
            lo_fp, hi_fp = clip_bounds_fp
            lo_q = qmin if not np.isfinite(lo_fp) else int(np.clip(np.rint(lo_fp / out_scale) + out_zp, qmin, qmax))
            hi_q = qmax if not np.isfinite(hi_fp) else int(np.clip(np.rint(hi_fp / out_scale) + out_zp, qmin, qmax))
            return lo_q, hi_q
        return qmin, qmax

    # Pre-mark weight/bias DequantizeLinear and Constant nodes as non-compute.
    for node in nodes:
        if node.op_type == "Constant":
            consumed_nodes.add(id(node))
        elif node.op_type == "DequantizeLinear" and node.input[0] in consts:
            consumed_nodes.add(id(node))

    # Walk topological compute nodes.
    for node in nodes:
        if id(node) in consumed_nodes:
            continue

        op = node.op_type

        if op == "Conv":
            consumed_nodes.add(id(node))
            if node.input[0] not in alias_to_ir:
                raise ValueError(f"Unresolved Conv input '{node.input[0]}' on node '{node.name}'.")
            t_in = tensors[alias_to_ir[node.input[0]]]
            in_h, in_w, in_c = t_in.shape_nhwc
            in_scale_f = float(t_in.scale.reshape(-1)[0])
            in_zp = int(t_in.zero_point)

            group = int(_get_attr(node, "group", 1))
            if group != 1:
                raise ValueError(f"Grouped/depthwise Conv (group={group}) is not yet supported in Tier-1.")
            dilations = tuple(_get_attr(node, "dilations", [1, 1]))
            if dilations != (1, 1):
                raise ValueError(f"Dilated Conv (dilations={dilations}) is not yet supported in Tier-1.")

            w_oihw, w_scale_raw, w_zp_raw = _extract_weight(node.input[1])
            out_c, w_ic, kh, kw = (int(d) for d in w_oihw.shape)
            if w_ic != in_c:
                raise ValueError(f"Conv channel mismatch: input has {in_c}, weight has {w_ic}.")

            w_zp_vec = np.broadcast_to(np.asarray(w_zp_raw, dtype=np.int32).reshape(-1), (out_c,))
            if np.any(w_zp_vec != 0):
                raise ValueError(
                    f"Conv '{node.name}' has non-zero weight zero_point ({w_zp_vec}); "
                    "LiteXNN requires symmetric INT8 weights (WeightSymmetric=True)."
                )

            per_channel = (w_scale_raw.size > 1)
            w_scale_vec = np.broadcast_to(w_scale_raw.reshape(-1), (out_c,)).astype(np.float32)
            q_scheme = QuantScheme.PER_CHANNEL_SYM if per_channel else QuantScheme.PER_TENSOR_SYM

            strides_attr = _get_attr(node, "strides", [1, 1])
            sh, sw = int(strides_attr[0]), int(strides_attr[1])
            pads_attr = _get_attr(node, "pads", [0, 0, 0, 0])
            pad_t, pad_l, pad_b, pad_r = (int(p) for p in pads_attr)

            out_h = (in_h + pad_t + pad_b - kh) // sh + 1
            out_w = (in_w + pad_l + pad_r - kw) // sw + 1

            # Convert OIHW [O, I, KH, KW] -> NHWC inner product [O, KH, KW, I] -> [O, KH*KW*I].
            w_nhwc_i8 = np.ascontiguousarray(w_oihw.transpose(0, 2, 3, 1)).reshape(out_c, kh * kw * in_c)

            b_name = node.input[2] if len(node.input) > 2 and node.input[2] else None
            raw_bias_i32 = _extract_bias(b_name, in_scale_f, w_scale_vec, out_c)

            t_out, act_type, clip_fp = _consume_output_qdq_and_activation(
                node.output[0],
                orig_nchw_hint = (1, out_c, out_h, out_w),
                fallback_nhwc  = (out_h, out_w, out_c),
            )
            out_scale_f = float(t_out.scale.reshape(-1)[0])
            out_zp = int(t_out.zero_point)
            clamp_min, clamp_max = _compute_clamp_bounds(act_type, out_scale_f, out_zp, clip_fp)

            # Fold -in_zp * sum_k(w[n, k]) into effective_bias_i32[n].
            w_sum_k = w_nhwc_i8.astype(np.int32).sum(axis=1)
            eff_bias_i32 = (raw_bias_i32.astype(np.int64) - np.int64(in_zp) * w_sum_k.astype(np.int64)).astype(np.int32)
            real_mult = (np.float64(in_scale_f) * w_scale_vec.astype(np.float64)) / np.float64(out_scale_f)
            mult_i32, rshift_u8 = quantize_multiplier(real_mult)

            layers.append(LayerIR(
                name               = node.name or f"conv_{len(layers)}",
                op_type            = OpType.CONV2D,
                inputs             = [t_in.name],
                output             = t_out.name,
                act_type           = act_type,
                in_dtype           = DType.INT8,
                w_dtype            = DType.INT8,
                out_dtype          = DType.INT8,
                quant_scheme       = q_scheme,
                in_h               = in_h,
                in_w               = in_w,
                in_c               = in_c,
                out_h              = out_h,
                out_w              = out_w,
                out_c              = out_c,
                kernel_shape       = (kh, kw),
                strides            = (sh, sw),
                pads               = (pad_t, pad_l, pad_b, pad_r),
                in_zp              = in_zp,
                out_zp             = out_zp,
                clamp_min          = clamp_min,
                clamp_max          = clamp_max,
                weights_nhwc_i8    = w_nhwc_i8,
                raw_bias_i32       = raw_bias_i32,
                effective_bias_i32 = eff_bias_i32,
                mult_i32           = mult_i32,
                rshift_u8          = rshift_u8,
                in1_scale          = in_scale_f,
                out_scale          = out_scale_f,
            ))

        elif op in ("Gemm", "MatMul"):
            consumed_nodes.add(id(node))
            if node.input[0] not in alias_to_ir:
                raise ValueError(f"Unresolved {op} input '{node.input[0]}' on node '{node.name}'.")
            t_in = tensors[alias_to_ir[node.input[0]]]
            in_h, in_w, in_c = t_in.shape_nhwc
            m_rows = in_h * in_w
            k_in = in_c
            in_scale_f = float(t_in.scale.reshape(-1)[0])
            in_zp = int(t_in.zero_point)

            w_raw, w_scale_raw, w_zp_raw = _extract_weight(node.input[1])
            if op == "Gemm":
                alpha = float(_get_attr(node, "alpha", 1.0))
                beta = float(_get_attr(node, "beta", 1.0))
                trans_a = int(_get_attr(node, "transA", 0))
                trans_b = int(_get_attr(node, "transB", 0))
                if trans_a != 0 or not np.isclose(alpha, 1.0):
                    raise ValueError(f"Gemm '{node.name}' with transA={trans_a}, alpha={alpha} is unsupported.")
            else:
                beta = 1.0
                trans_b = 0

            if w_raw.ndim != 2:
                raise ValueError(f"{op} '{node.name}' expects 2D weight matrix, got shape {w_raw.shape}.")
            if trans_b == 1:
                # w_raw is [N_out, K_in]
                w_nk = np.ascontiguousarray(w_raw)
            else:
                # w_raw is [K_in, N_out] -> transpose to [N_out, K_in]
                w_nk = np.ascontiguousarray(w_raw.T)

            out_c, w_k = int(w_nk.shape[0]), int(w_nk.shape[1])
            if m_rows == 1 and w_k != k_in and (in_h * in_w * in_c) == w_k:
                k_in = w_k
            if w_k != k_in:
                raise ValueError(f"{op} '{node.name}' K mismatch: input has {k_in}, weight has {w_k}.")

            # CRITICAL NCHW Flatten -> NHWC Gemm column permutation:
            # In ONNX, Flatten(axis=1) flattens `[1, C, H, W]` in `[C, H, W]` order, whereas our
            # runtime keeps feature maps in NHWC `[H, W, C]` zero-copy. Permuting weight columns
            # `[N, C, H, W] -> [N, H, W, C] -> [N, H*W*C]` offline makes runtime Flatten 100% zero-copy!
            if m_rows == 1 and t_in.orig_nchw_shape is not None:
                _, orig_c, orig_h, orig_w = t_in.orig_nchw_shape
                if orig_c * orig_h * orig_w == k_in and orig_c > 1 and (orig_h > 1 or orig_w > 1):
                    w_nk = np.ascontiguousarray(
                        w_nk.reshape(out_c, orig_c, orig_h, orig_w).transpose(0, 2, 3, 1).reshape(out_c, k_in)
                    )

            w_zp_vec = np.broadcast_to(np.asarray(w_zp_raw, dtype=np.int32).reshape(-1), (out_c,))
            if np.any(w_zp_vec != 0):
                raise ValueError(
                    f"{op} '{node.name}' has non-zero weight zero_point ({w_zp_vec}); "
                    "LiteXNN requires symmetric INT8 weights."
                )

            per_channel = (w_scale_raw.size > 1)
            w_scale_vec = np.broadcast_to(w_scale_raw.reshape(-1), (out_c,)).astype(np.float32)
            q_scheme = QuantScheme.PER_CHANNEL_SYM if per_channel else QuantScheme.PER_TENSOR_SYM

            b_name = node.input[2] if (op == "Gemm" and len(node.input) > 2 and node.input[2] and beta != 0.0) else None
            raw_bias_i32 = _extract_bias(b_name, in_scale_f, w_scale_vec, out_c)
            if op == "Gemm" and not np.isclose(beta, 1.0) and b_name is not None:
                raw_bias_i32 = np.rint(raw_bias_i32.astype(np.float64) * beta).astype(np.int32)

            # Handle `MatMul -> Add(bias)` fusion if MatMul is immediately followed by constant Add.
            raw_out_tensor = node.output[0]
            if op == "MatMul":
                mm_cons = consumers.get(raw_out_tensor, [])
                if len(mm_cons) == 1 and mm_cons[0].op_type == "Add":
                    add_node = mm_cons[0]
                    other_inp = add_node.input[1] if add_node.input[0] == raw_out_tensor else add_node.input[0]
                    if other_inp in consts or (other_inp in producer and producer[other_inp].op_type == "DequantizeLinear" and producer[other_inp].input[0] in consts):
                        consumed_nodes.add(id(add_node))
                        raw_bias_i32 = _extract_bias(other_inp, in_scale_f, w_scale_vec, out_c)
                        raw_out_tensor = add_node.output[0]

            t_out, act_type, clip_fp = _consume_output_qdq_and_activation(
                raw_out_tensor,
                orig_nchw_hint = None,
                fallback_nhwc  = (in_h, in_w, out_c) if m_rows > 1 else (1, 1, out_c),
            )
            out_scale_f = float(t_out.scale.reshape(-1)[0])
            out_zp = int(t_out.zero_point)
            clamp_min, clamp_max = _compute_clamp_bounds(act_type, out_scale_f, out_zp, clip_fp)

            w_sum_k = w_nk.astype(np.int32).sum(axis=1)
            eff_bias_i32 = (raw_bias_i32.astype(np.int64) - np.int64(in_zp) * w_sum_k.astype(np.int64)).astype(np.int32)
            real_mult = (np.float64(in_scale_f) * w_scale_vec.astype(np.float64)) / np.float64(out_scale_f)
            mult_i32, rshift_u8 = quantize_multiplier(real_mult)

            layers.append(LayerIR(
                name               = node.name or f"gemm_{len(layers)}",
                op_type            = OpType.GEMM,
                inputs             = [t_in.name],
                output             = t_out.name,
                act_type           = act_type,
                in_dtype           = DType.INT8,
                w_dtype            = DType.INT8,
                out_dtype          = DType.INT8,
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
                weights_nhwc_i8    = w_nk,
                raw_bias_i32       = raw_bias_i32,
                effective_bias_i32 = eff_bias_i32,
                mult_i32           = mult_i32,
                rshift_u8          = rshift_u8,
                in1_scale          = in_scale_f,
                out_scale          = out_scale_f,
            ))

        elif op in ("MaxPool", "AveragePool", "GlobalAveragePool"):
            consumed_nodes.add(id(node))
            t_in = tensors[alias_to_ir[node.input[0]]]
            in_h, in_w, in_c = t_in.shape_nhwc
            in_scale_f = float(t_in.scale.reshape(-1)[0])
            in_zp = int(t_in.zero_point)

            if op == "GlobalAveragePool":
                kh, kw = in_h, in_w
                sh, sw = 1, 1
                pad_t, pad_l, pad_b, pad_r = 0, 0, 0, 0
                out_h, out_w = 1, 1
                ir_op = OpType.GLOBAL_AVGPOOL2D
            else:
                k_attr = _get_attr(node, "kernel_shape", [2, 2])
                s_attr = _get_attr(node, "strides", [1, 1])
                p_attr = _get_attr(node, "pads", [0, 0, 0, 0])
                kh, kw = int(k_attr[0]), int(k_attr[1])
                sh, sw = int(s_attr[0]), int(s_attr[1])
                pad_t, pad_l, pad_b, pad_r = (int(p) for p in p_attr)
                out_h = (in_h + pad_t + pad_b - kh) // sh + 1
                out_w = (in_w + pad_l + pad_r - kw) // sw + 1
                ir_op = OpType.MAXPOOL2D if op == "MaxPool" else OpType.AVGPOOL2D

            raw_out = node.output[0]
            out_cons = consumers.get(raw_out, [])
            if any(c.op_type == "QuantizeLinear" for c in out_cons):
                t_out, act_type, clip_fp = _consume_output_qdq_and_activation(
                    raw_out,
                    orig_nchw_hint = (1, in_c, out_h, out_w),
                    fallback_nhwc  = (out_h, out_w, in_c),
                )
            else:
                # Unquantized pass-through pool preserving input scale & zero-point.
                act_type = ActType.NONE
                clip_fp = None
                t_out = TensorIR(
                    name            = raw_out,
                    shape_nhwc      = (out_h, out_w, in_c),
                    dtype           = DType.INT8,
                    quant_scheme    = t_in.quant_scheme,
                    scale           = t_in.scale.copy(),
                    zero_point      = in_zp,
                    orig_nchw_shape = (1, in_c, out_h, out_w),
                    onnx_q_name     = raw_out,
                    onnx_dq_name    = raw_out,
                )
                tensors[raw_out] = t_out
                alias_to_ir[raw_out] = raw_out

            out_scale_f = float(t_out.scale.reshape(-1)[0])
            out_zp = int(t_out.zero_point)
            clamp_min, clamp_max = _compute_clamp_bounds(act_type, out_scale_f, out_zp, clip_fp)

            layers.append(LayerIR(
                name         = node.name or f"pool_{len(layers)}",
                op_type      = ir_op,
                inputs       = [t_in.name],
                output       = t_out.name,
                act_type     = act_type,
                in_dtype     = DType.INT8,
                out_dtype    = DType.INT8,
                quant_scheme = t_out.quant_scheme,
                in_h         = in_h,
                in_w         = in_w,
                in_c         = in_c,
                out_h        = out_h,
                out_w        = out_w,
                out_c        = in_c,
                kernel_shape = (kh, kw),
                strides      = (sh, sw),
                pads         = (pad_t, pad_l, pad_b, pad_r),
                in_zp        = in_zp,
                out_zp       = out_zp,
                clamp_min    = clamp_min,
                clamp_max    = clamp_max,
                in1_scale    = in_scale_f,
                out_scale    = out_scale_f,
            ))

        elif op in ("Flatten", "Reshape"):
            consumed_nodes.add(id(node))
            t_in = tensors[alias_to_ir[node.input[0]]]
            in_h, in_w, in_c = t_in.shape_nhwc
            total_elems = in_h * in_w * in_c

            raw_out = node.output[0]
            if raw_out in shapes:
                out_nhwc, new_orig_nchw = _onnx_shape_to_nhwc(shapes[raw_out])
            elif op == "Flatten":
                out_nhwc, new_orig_nchw = (1, 1, total_elems), None
            else:
                shape_arr = consts.get(node.input[1])
                if shape_arr is None:
                    raise ValueError(f"Reshape '{node.name}' requires static shape input.")
                target_dims = [int(d) for d in shape_arr.reshape(-1)]
                if -1 in target_dims:
                    known = int(np.prod([d for d in target_dims if d > 0]))
                    target_dims = [total_elems // known if d == -1 else d for d in target_dims]
                out_nhwc, new_orig_nchw = _onnx_shape_to_nhwc(tuple(target_dims))

            # Preserve `orig_nchw_shape` across Flatten / 2D Reshape so downstream Gemm knows
            # the feature map came from NCHW `[1, C, H, W]`!
            preserved_nchw = t_in.orig_nchw_shape if len(out_nhwc) == 3 and out_nhwc[:2] == (1, 1) else new_orig_nchw

            out_cons = consumers.get(raw_out, [])
            if any(c.op_type == "QuantizeLinear" for c in out_cons):
                t_out, _, _ = _consume_output_qdq_and_activation(
                    raw_out,
                    orig_nchw_hint = preserved_nchw,
                    fallback_nhwc  = out_nhwc,
                )
                t_out.orig_nchw_shape = preserved_nchw
            else:
                t_out = TensorIR(
                    name            = raw_out,
                    shape_nhwc      = out_nhwc,
                    dtype           = DType.INT8,
                    quant_scheme    = t_in.quant_scheme,
                    scale           = t_in.scale.copy(),
                    zero_point      = int(t_in.zero_point),
                    orig_nchw_shape = preserved_nchw,
                    onnx_q_name     = raw_out,
                    onnx_dq_name    = raw_out,
                )
                tensors[raw_out] = t_out
                alias_to_ir[raw_out] = raw_out

            layers.append(LayerIR(
                name         = node.name or f"flatten_{len(layers)}",
                op_type      = OpType.FLATTEN_RESHAPE,
                inputs       = [t_in.name],
                output       = t_out.name,
                in_dtype     = DType.INT8,
                out_dtype    = DType.INT8,
                quant_scheme = t_out.quant_scheme,
                in_h         = in_h,
                in_w         = in_w,
                in_c         = in_c,
                out_h        = out_nhwc[0],
                out_w        = out_nhwc[1],
                out_c        = out_nhwc[2],
                in_zp        = int(t_in.zero_point),
                out_zp       = int(t_out.zero_point),
                in1_scale    = float(t_in.scale.reshape(-1)[0]),
                out_scale    = float(t_out.scale.reshape(-1)[0]),
            ))

        elif op == "Add":
            consumed_nodes.add(id(node))
            t_in1 = tensors[alias_to_ir[node.input[0]]]
            t_in2 = tensors[alias_to_ir[node.input[1]]]
            if t_in1.shape_nhwc != t_in2.shape_nhwc:
                raise ValueError(
                    f"Elementwise Add '{node.name}' shape mismatch: {t_in1.shape_nhwc} vs {t_in2.shape_nhwc}."
                )
            in_h, in_w, in_c = t_in1.shape_nhwc
            t_out, act_type, clip_fp = _consume_output_qdq_and_activation(
                node.output[0],
                orig_nchw_hint = t_in1.orig_nchw_shape,
                fallback_nhwc  = t_in1.shape_nhwc,
            )
            s1 = float(t_in1.scale.reshape(-1)[0])
            s2 = float(t_in2.scale.reshape(-1)[0])
            sy = float(t_out.scale.reshape(-1)[0])
            out_zp = int(t_out.zero_point)
            clamp_min, clamp_max = _compute_clamp_bounds(act_type, sy, out_zp, clip_fp)

            # Pack dual-input requantization multipliers (m1, r1) and (m2, r2) for s1/sy and s2/sy.
            m1, r1 = quantize_multiplier(np.array([s1 / sy, s2 / sy], dtype=np.float64))

            layers.append(LayerIR(
                name               = node.name or f"add_{len(layers)}",
                op_type            = OpType.ELEMWISE_ADD,
                inputs             = [t_in1.name, t_in2.name],
                output             = t_out.name,
                act_type           = act_type,
                in_dtype           = DType.INT8,
                out_dtype          = DType.INT8,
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
                mult_i32           = m1,
                rshift_u8          = r1,
                in1_scale          = s1,
                in2_scale          = s2,
                out_scale          = sy,
            ))

        elif op == "ArgMax":
            consumed_nodes.add(id(node))
            t_in = tensors[alias_to_ir[node.input[0]]]
            in_h, in_w, in_c = t_in.shape_nhwc
            raw_out = node.output[0]
            t_out = TensorIR(
                name         = raw_out,
                shape_nhwc   = (in_h, in_w, 1),
                dtype        = DType.INT8,
                quant_scheme = QuantScheme.NONE,
                scale        = np.array(1.0, dtype=np.float32),
                zero_point   = 0,
                onnx_q_name  = raw_out,
                onnx_dq_name = raw_out,
            )
            tensors[raw_out] = t_out
            alias_to_ir[raw_out] = raw_out
            layers.append(LayerIR(
                name      = node.name or f"argmax_{len(layers)}",
                op_type   = OpType.ARGMAX,
                inputs    = [t_in.name],
                output    = t_out.name,
                in_dtype  = DType.INT8,
                out_dtype = DType.INT8,
                in_h      = in_h,
                in_w      = in_w,
                in_c      = in_c,
                out_h     = in_h,
                out_w     = in_w,
                out_c     = 1,
            ))

        else:
            raise ValueError(f"Unsupported ONNX operator '{op}' (node '{node.name}').")

    # Resolve primary output tensor.
    if len(graph.output) != 1:
        raise ValueError(f"Expected 1 primary graph output, got {[o.name for o in graph.output]}.")
    onnx_out_name = graph.output[0].name
    if onnx_out_name not in alias_to_ir:
        raise ValueError(f"Graph output '{onnx_out_name}' could not be mapped to any quantized IR tensor.")
    ir_out_name = alias_to_ir[onnx_out_name]
    t_final = tensors[ir_out_name]
    out_elem_type = elem_types.get(onnx_out_name, TensorProto.FLOAT)
    out_onnx_shape = shapes.get(onnx_out_name, (1, t_final.num_elements))

    return GraphIR(
        name              = graph.name or "litexnn_model",
        tensors           = tensors,
        layers            = layers,
        input_name        = primary_in_name,
        output_name       = ir_out_name,
        input_nchw_shape  = in_onnx_shape,
        output_onnx_shape = out_onnx_shape,
        input_scale       = float(tensors[primary_in_name].scale.reshape(-1)[0]),
        input_zp          = int(tensors[primary_in_name].zero_point),
        output_scale      = float(t_final.scale.reshape(-1)[0]),
        output_zp         = int(t_final.zero_point),
        input_is_float    = input_is_float,
        output_is_float   = (out_elem_type == TensorProto.FLOAT),
    )


# Reference NHWC IR Evaluator (Unit U1 Standalone Verification) ------------------------------------

def _im2col_nhwc_ref(
    x_nhwc: np.ndarray,
    kh: int,
    kw: int,
    sh: int,
    sw: int,
    pads: tuple[int, int, int, int],
    pad_val: int,
) -> np.ndarray:
    """Reference NHWC im2col producing `[out_h * out_w, kh * kw * in_c]` in `[kh, kw, ic]` order."""
    in_h, in_w, in_c = x_nhwc.shape
    pad_t, pad_l, pad_b, pad_r = pads
    out_h = (in_h + pad_t + pad_b - kh) // sh + 1
    out_w = (in_w + pad_l + pad_r - kw) // sw + 1

    if pad_t or pad_l or pad_b or pad_r:
        x_pad = np.pad(
            x_nhwc,
            ((pad_t, pad_b), (pad_l, pad_r), (0, 0)),
            mode="constant",
            constant_values=np.int8(pad_val),
        )
    else:
        x_pad = x_nhwc

    s_h, s_w, s_c = x_pad.strides
    patches = np.lib.stride_tricks.as_strided(
        x_pad,
        shape=(out_h, out_w, kh, kw, in_c),
        strides=(s_h * sh, s_w * sw, s_h, s_w, s_c),
    )
    return np.ascontiguousarray(patches).reshape(out_h * out_w, kh * kw * in_c)


def evaluate_graph_ir(
    graph_ir: GraphIR,
    x_input: np.ndarray,
    return_intermediates: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[str, np.ndarray]]:
    """Execute `GraphIR` using exact integer hardware math for U1 verification against ORT."""
    q_in = quantize_input_nchw_to_nhwc(x_input, graph_ir.input_scale, graph_ir.input_zp)
    env: dict[str, np.ndarray] = {graph_ir.input_name: q_in}

    for layer in graph_ir.layers:
        x = env[layer.inputs[0]]

        if layer.op_type == OpType.CONV2D:
            kh, kw = layer.kernel_shape
            sh, sw = layer.strides
            cols = _im2col_nhwc_ref(x, kh, kw, sh, sw, layer.pads, layer.in_zp)
            acc = cols.astype(np.int32) @ layer.weights_nhwc_i8.astype(np.int32).T
            y_2d = requantize_int32(
                acc_i32            = acc,
                effective_bias_i32 = layer.effective_bias_i32[None, :],
                mult_i32           = layer.mult_i32[None, :],
                total_rshift_u8    = layer.rshift_u8[None, :],
                zp_out             = layer.out_zp,
                clamp_min          = layer.clamp_min,
                clamp_max          = layer.clamp_max,
            )
            env[layer.output] = y_2d.reshape(layer.out_h, layer.out_w, layer.out_c)

        elif layer.op_type == OpType.GEMM:
            m_rows = layer.in_h * layer.in_w
            x_2d = x.reshape(m_rows, layer.in_c)
            acc = x_2d.astype(np.int32) @ layer.weights_nhwc_i8.astype(np.int32).T
            y_2d = requantize_int32(
                acc_i32            = acc,
                effective_bias_i32 = layer.effective_bias_i32[None, :],
                mult_i32           = layer.mult_i32[None, :],
                total_rshift_u8    = layer.rshift_u8[None, :],
                zp_out             = layer.out_zp,
                clamp_min          = layer.clamp_min,
                clamp_max          = layer.clamp_max,
            )
            env[layer.output] = y_2d.reshape(layer.out_h, layer.out_w, layer.out_c)

        elif layer.op_type == OpType.MAXPOOL2D:
            kh, kw = layer.kernel_shape
            sh, sw = layer.strides
            pad_t, pad_l, pad_b, pad_r = layer.pads
            if pad_t or pad_l or pad_b or pad_r:
                x_pad = np.pad(
                    x,
                    ((pad_t, pad_b), (pad_l, pad_r), (0, 0)),
                    mode="constant",
                    constant_values=np.int8(layer.in_zp),
                )
            else:
                x_pad = x
            out = np.empty((layer.out_h, layer.out_w, layer.out_c), dtype=np.int8)
            for oh in range(layer.out_h):
                hs = oh * sh
                for ow in range(layer.out_w):
                    ws = ow * sw
                    out[oh, ow] = x_pad[hs:hs + kh, ws:ws + kw, :].max(axis=(0, 1))
            if layer.in_zp != layer.out_zp or not np.isclose(layer.in1_scale, layer.out_scale):
                m_s, r_s = quantize_multiplier(layer.in1_scale / layer.out_scale)
                out = requantize_int32(
                    out.astype(np.int32),
                    np.int32(-layer.in_zp),
                    m_s,
                    r_s,
                    zp_out=layer.out_zp,
                    clamp_min=layer.clamp_min,
                    clamp_max=layer.clamp_max,
                )
            else:
                out = np.clip(out.astype(np.int16), layer.clamp_min, layer.clamp_max).astype(np.int8)
            env[layer.output] = out

        elif layer.op_type in (OpType.AVGPOOL2D, OpType.GLOBAL_AVGPOOL2D):
            kh, kw = layer.kernel_shape
            sh, sw = layer.strides
            pad_t, pad_l, pad_b, pad_r = layer.pads
            if pad_t or pad_l or pad_b or pad_r:
                x_pad = np.pad(
                    x,
                    ((pad_t, pad_b), (pad_l, pad_r), (0, 0)),
                    mode="constant",
                    constant_values=np.int8(layer.in_zp),
                )
            else:
                x_pad = x
            denom = kh * kw
            m_s, r_s = quantize_multiplier((layer.in1_scale / layer.out_scale) / float(denom))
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
                zp_out=layer.out_zp,
                clamp_min=layer.clamp_min,
                clamp_max=layer.clamp_max,
            )

        elif layer.op_type == OpType.FLATTEN_RESHAPE:
            env[layer.output] = np.ascontiguousarray(x).reshape(layer.out_h, layer.out_w, layer.out_c)

        elif layer.op_type == OpType.ELEMWISE_ADD:
            x2 = env[layer.inputs[1]]
            d1 = x.astype(np.int64) - np.int64(layer.in_zp)
            d2 = x2.astype(np.int64) - np.int64(layer.in2_zp)
            m1, m2 = np.int64(layer.mult_i32[0]), np.int64(layer.mult_i32[1])
            r1, r2 = int(layer.rshift_u8[0]), int(layer.rshift_u8[1])
            s1 = ((d1 * m1 + (1 << (r1 - 1) if r1 > 0 else 0)) >> r1)
            s2 = ((d2 * m2 + (1 << (r2 - 1) if r2 > 0 else 0)) >> r2)
            y = np.clip(s1 + s2 + np.int64(layer.out_zp), layer.clamp_min, layer.clamp_max).astype(np.int8)
            env[layer.output] = y

        elif layer.op_type == OpType.ARGMAX:
            x_2d = x.reshape(layer.in_h * layer.in_w, layer.in_c)
            env[layer.output] = x_2d.argmax(axis=1).astype(np.int8).reshape(layer.out_h, layer.out_w, 1)

        else:
            raise ValueError(f"Unsupported LayerIR op_type={layer.op_type}.")

    q_final = env[graph_ir.output_name]
    if graph_ir.output_is_float:
        fp_final = dequantize_output(q_final, graph_ir.output_scale, graph_ir.output_zp)
        if len(graph_ir.output_onnx_shape) == 4:
            # Convert NHWC [H, W, C] back to NCHW [1, C, H, W] for direct comparison with ORT.
            result = fp_final.transpose(2, 0, 1)[None, ...]
        else:
            result = fp_final.reshape(graph_ir.output_onnx_shape)
    else:
        result = q_final.reshape(graph_ir.output_onnx_shape)

    if return_intermediates:
        return result, env
    return result
