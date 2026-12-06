#
# This file is part of LiteXNN.
#
# Copyright (c) 2026 LiteXNN Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""ONNX QDQ / QLinear graph extractor, NCHW->NHWC canonicalizer, and IR evaluator (Unit U1)."""

import math
from typing import Any, Callable

import numpy as np
import onnx
from onnx import TensorProto, numpy_helper

from litexnn.common import (
    LOWBIT_GROUP_SIZES,
    TRANSPOSE_SUBOP_MAT2D,
    TRANSPOSE_SUBOP_SWAP_MID,
    ActType,
    DType,
    OpType,
    QuantScheme,
    align_up,
    compute_group_quant_params,
    compute_norm_epilogue_params,
    compute_softmax_lut_quantized,
    compute_w4_per_channel_params,
    eval_layernorm_rows_from_params,
    eval_rmsnorm_rows_from_params,
    eval_w4_gemm_from_params,
    eval_w4_group_gemm_from_params,
    quantize_multiplier,
    requantize_int32,
    unpack_int4_nibbles,
)
from litexnn.compiler.ir import GraphIR, LayerIR, TensorIR

# Input / Output Quantization Helpers --------------------------------------------------------------

def _np_dtype_for(dt: DType) -> np.dtype:
    return np.dtype(np.uint8 if dt == DType.UINT8 else np.int8)


def _dtype_from_np(np_dt: np.dtype) -> DType:
    if np_dt == np.uint8:
        return DType.UINT8
    if np_dt == np.int8:
        return DType.INT8
    raise ValueError(f"Unsupported quantized numpy dtype: {np_dt}")


def _dtype_from_onnx_elem(elem_type: int) -> DType:
    if elem_type == TensorProto.UINT8:
        return DType.UINT8
    if elem_type == TensorProto.INT8:
        return DType.INT8
    raise ValueError(f"Unsupported quantized ONNX elem_type={elem_type}.")


def quantize_input_nchw_to_nhwc(
    x_fp32_nchw: np.ndarray,
    input_scale: float,
    input_zp: int,
    input_dtype: DType | int = DType.INT8,
    nchw: bool = True,
) -> np.ndarray:
    """Quantize an FP32 input tensor (`[1, C, H, W]`, `[1, S, C]`, or `[1, C]`) to `int8`/`uint8`."""
    dt = DType(int(input_dtype))
    out_np = _np_dtype_for(dt)
    qmin, qmax = dt.qmin_qmax

    arr = np.asarray(x_fp32_nchw)
    if arr.dtype == out_np:
        q = arr.copy()
    elif arr.dtype in (np.int8, np.uint8) and not np.issubdtype(arr.dtype, np.floating):
        q = arr.astype(out_np)
    else:
        q = np.clip(
            np.rint(arr.astype(np.float32) / np.float32(input_scale)) + int(input_zp),
            qmin,
            qmax,
        ).astype(out_np)

    if not nchw:
        if q.ndim >= 4:
            return np.ascontiguousarray(q.reshape(int(np.prod(q.shape[:-2])), int(q.shape[-2]), int(q.shape[-1])))
        if q.ndim == 3:
            return np.ascontiguousarray(q)
        if q.ndim == 2:
            if q.shape[0] == 1:
                return np.ascontiguousarray(q.reshape(1, 1, q.shape[1]))
            return np.ascontiguousarray(q.reshape(1, q.shape[0], q.shape[1]))
        if q.ndim == 1:
            return np.ascontiguousarray(q.reshape(1, 1, q.shape[0]))
        raise ValueError(f"Unsupported input tensor rank {q.ndim} (shape={q.shape}).")

    if q.ndim == 4:
        if q.shape[0] != 1:
            raise ValueError(f"LiteXNN expects batch=1 input, got shape {q.shape}.")
        return np.ascontiguousarray(q[0].transpose(1, 2, 0))
    if q.ndim == 3:
        if q.shape[0] == 1:
            return np.ascontiguousarray(q)
        return np.ascontiguousarray(q.transpose(1, 2, 0))
    if q.ndim == 2:
        if q.shape[0] == 1:
            return np.ascontiguousarray(q.reshape(1, 1, q.shape[1]))
        return np.ascontiguousarray(q.reshape(1, q.shape[0], q.shape[1]))
    if q.ndim == 1:
        return np.ascontiguousarray(q.reshape(1, 1, q.shape[0]))
    raise ValueError(f"Unsupported input tensor rank {q.ndim} (shape={q.shape}).")


def quantize_input_sequence(
    x_fp32_seq: np.ndarray,
    input_scale: float,
    input_zp: int,
    input_dtype: DType | int = DType.INT8,
) -> np.ndarray:
    """Quantize a row-major sequence/attention input (`[1, S, C]`, `[1, H, S, D]`, or `[S, C]`) to `int8`/`uint8`."""
    return quantize_input_nchw_to_nhwc(
        x_fp32_seq,
        input_scale = input_scale,
        input_zp    = input_zp,
        input_dtype = input_dtype,
        nchw        = False,
    )


def dequantize_output(
    q_out: np.ndarray,
    output_scale: float,
    output_zp: int,
) -> np.ndarray:
    """Dequantize `int8`/`uint8` output tensor back to `float32` logits/activations."""
    q = np.asarray(q_out, dtype=np.float32)
    return ((q - np.float32(output_zp)) * np.float32(output_scale)).astype(np.float32)


def build_lut_256(
    fn: Callable[[np.ndarray], np.ndarray],
    in_dtype: DType,
    in_scale: float,
    in_zp: int,
    out_dtype: DType,
    out_scale: float,
    out_zp: int,
    clamp_min: int | None = None,
    clamp_max: int | None = None,
) -> bytes:
    """Generate a 256-byte lookup table indexed by raw input byte `(uint8)x`."""
    raw = np.arange(256, dtype=np.uint8)
    if in_dtype == DType.UINT8:
        q_in = raw.astype(np.float64)
    else:
        q_in = raw.view(np.int8).astype(np.float64)
    x_fp = (q_in - float(in_zp)) * float(in_scale)
    y_fp = np.asarray(fn(x_fp), dtype=np.float64)

    qmin, qmax = out_dtype.qmin_qmax
    lo = qmin if clamp_min is None else max(qmin, int(clamp_min))
    hi = qmax if clamp_max is None else min(qmax, int(clamp_max))
    q_out = np.clip(np.rint(y_fp / float(out_scale)) + int(out_zp), lo, hi).astype(np.int32)
    return (q_out & 0xFF).astype(np.uint8).tobytes()


# Nonlinear Activation Function Library ------------------------------------------------------------

_NONLINEAR_OPS = {
    "Sigmoid",
    "Tanh",
    "Erf",
    "LeakyRelu",
    "Elu",
    "Selu",
    "Celu",
    "HardSigmoid",
    "HardSwish",
    "Gelu",
    "Softplus",
    "Mish",
    "Silu",
    "Swish",
}


def _make_nonlinear_fn(node: onnx.NodeProto) -> Callable[[np.ndarray], np.ndarray]:
    op = node.op_type
    if op == "Sigmoid":
        return lambda x: 1.0 / (1.0 + np.exp(-np.clip(x, -80.0, 80.0)))
    if op == "Tanh":
        return np.tanh
    if op == "Erf":
        erf_vec = np.vectorize(math.erf, otypes=[np.float64])
        return erf_vec
    if op == "LeakyRelu":
        alpha = float(_get_attr(node, "alpha", 0.01))
        return lambda x: np.where(x >= 0.0, x, alpha * x)
    if op == "Elu":
        alpha = float(_get_attr(node, "alpha", 1.0))
        return lambda x: np.where(x >= 0.0, x, alpha * (np.exp(np.clip(x, -80.0, 0.0)) - 1.0))
    if op == "Selu":
        alpha = float(_get_attr(node, "alpha", 1.6732631921768188))
        gamma = float(_get_attr(node, "gamma", 1.0507009873554805))
        return lambda x: gamma * np.where(x > 0.0, x, alpha * (np.exp(np.clip(x, -80.0, 0.0)) - 1.0))
    if op == "Celu":
        alpha = float(_get_attr(node, "alpha", 1.0))
        return lambda x: np.maximum(0.0, x) + np.minimum(0.0, alpha * (np.exp(np.clip(x / alpha, -80.0, 20.0)) - 1.0))
    if op == "HardSigmoid":
        alpha = float(_get_attr(node, "alpha", 0.2))
        beta = float(_get_attr(node, "beta", 0.5))
        return lambda x: np.clip(alpha * x + beta, 0.0, 1.0)
    if op == "HardSwish":
        return lambda x: x * np.clip(x / 6.0 + 0.5, 0.0, 1.0)
    if op == "Gelu":
        approx = _get_attr(node, "approximate", "none")
        if isinstance(approx, bytes):
            approx = approx.decode("utf-8")
        if str(approx).lower() == "tanh":
            k = math.sqrt(2.0 / math.pi)
            return lambda x: 0.5 * x * (1.0 + np.tanh(k * (x + 0.044715 * (x ** 3))))
        erf_vec = np.vectorize(math.erf, otypes=[np.float64])
        inv_sqrt2 = 1.0 / math.sqrt(2.0)
        return lambda x: 0.5 * x * (1.0 + erf_vec(x * inv_sqrt2))
    if op == "Softplus":
        return lambda x: np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0.0)
    if op == "Mish":
        return lambda x: x * np.tanh(np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0.0))
    if op in ("Silu", "Swish"):
        return lambda x: x / (1.0 + np.exp(-np.clip(x, -80.0, 80.0)))
    raise ValueError(f"Unsupported nonlinear activation op '{op}'.")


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
    try:
        inferred = onnx.shape_inference.infer_shapes(model)
    except Exception:
        inferred = model

    dtypes: dict[str, int] = {}
    for vi in list(inferred.graph.input) + list(inferred.graph.value_info) + list(inferred.graph.output):
        tt = vi.type.tensor_type
        if tt.HasField("elem_type") and int(tt.elem_type) != 0:
            dtypes[vi.name] = int(tt.elem_type)
    for init in inferred.graph.initializer:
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


def _seq_logical_to_nhwc(shape: tuple[int, ...]) -> tuple[int, int, int]:
    """Map a row-major 1D / 2D / 3D / 4D+ sequence or attention shape to `(in_h, in_w, in_c)`."""
    if len(shape) == 1:
        return (1, 1, int(shape[0]))
    if len(shape) == 2:
        m, c = int(shape[0]), int(shape[1])
        return (1, 1, c) if m == 1 else (1, m, c)
    if len(shape) == 3:
        return (int(shape[0]), int(shape[1]), int(shape[2]))
    if len(shape) >= 4:
        lead = int(np.prod([int(d) for d in shape[:-2]]))
        return (lead, int(shape[-2]), int(shape[-1]))
    raise ValueError(f"Unsupported sequence tensor shape {shape}.")


def _onnx_shape_to_nhwc(
    shape: tuple[int, ...],
    nchw_4d: bool = True,
) -> tuple[tuple[int, int, int], tuple[int, int, int, int] | None]:
    if len(shape) == 4:
        if nchw_4d:
            b, c, h, w = shape
            if b != 1:
                raise ValueError(f"Only batch=1 is supported for 4D NCHW spatial tensors, got shape {shape}.")
            return (int(h), int(w), int(c)), (1, int(c), int(h), int(w))
        return _seq_logical_to_nhwc(shape), None
    if len(shape) == 3:
        return _seq_logical_to_nhwc(shape), None
    if len(shape) == 2:
        return _seq_logical_to_nhwc(shape), None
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
    raise ValueError(f"Non-uniform per-channel activation zero-point is unsupported in {context}: {flat}.")


def _compute_clamp_bounds_for_dtype(
    dtype: DType,
    act_type: ActType,
    out_scale: float,
    out_zp: int,
    clip_bounds_fp: tuple[float, float] | None,
) -> tuple[int, int]:
    qmin, qmax = dtype.qmin_qmax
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


# ONNX QDQ / QLinear Pattern Extractor -------------------------------------------------------------

def extract_onnx_qdq_graph(onnx_model_or_path: str | onnx.ModelProto) -> GraphIR:
    """Parse an INT8 / UINT8 QDQ or QLinear ONNX model into a canonical NHWC `GraphIR`."""
    if isinstance(onnx_model_or_path, str):
        model = onnx.load(onnx_model_or_path)
    else:
        model = onnx_model_or_path

    graph = model.graph
    opset_version = max(
        (int(op.version) for op in model.opset_import if op.domain in ("", "ai.onnx")),
        default=13,
    )
    nodes = _toposort_nodes(graph)
    shapes = _extract_value_shapes(model)
    elem_types = _extract_value_dtypes(model)
    graph_out_names = {o.name for o in graph.output}

    consts: dict[str, np.ndarray] = {
        init.name: numpy_helper.to_array(init) for init in graph.initializer
    }
    consumed_nodes: set[int] = set()
    for node in nodes:
        if node.op_type == "Constant":
            val = _get_attr(node, "value")
            if val is not None:
                consts[node.output[0]] = numpy_helper.to_array(val)
                elem_types[node.output[0]] = int(val.data_type)
            elif _get_attr(node, "value_int") is not None:
                consts[node.output[0]] = np.array(int(_get_attr(node, "value_int")), dtype=np.int64)
            elif _get_attr(node, "value_ints") is not None:
                consts[node.output[0]] = np.array(list(_get_attr(node, "value_ints")), dtype=np.int64)
            elif _get_attr(node, "value_float") is not None:
                consts[node.output[0]] = np.array(float(_get_attr(node, "value_float")), dtype=np.float32)
            elif _get_attr(node, "value_floats") is not None:
                consts[node.output[0]] = np.array(list(_get_attr(node, "value_floats")), dtype=np.float32)
            consumed_nodes.add(id(node))

    # Fold static integer / shape metadata expressions (`Shape -> Gather -> Unsqueeze -> Concat`)
    # so dynamic-looking PyTorch `Reshape` shape tensors resolve to static `consts`.
    _ONNX_TO_NP_DTYPE = {
        TensorProto.INT64: np.int64,
        TensorProto.INT32: np.int32,
        TensorProto.INT16: np.int16,
        TensorProto.INT8:  np.int8,
        TensorProto.UINT8: np.uint8,
        TensorProto.FLOAT: np.float32,
        TensorProto.BOOL:  np.bool_,
    }
    for node in nodes:
        if id(node) in consumed_nodes or not node.output or node.output[0] in graph_out_names:
            continue
        op_m = node.op_type
        out0 = node.output[0]
        if op_m == "Shape" and node.input and node.input[0] in shapes:
            s_dims = shapes[node.input[0]]
            st = int(_get_attr(node, "start", 0))
            en = _get_attr(node, "end", None)
            consts[out0] = np.array(s_dims[st:] if en is None else s_dims[st:int(en)], dtype=np.int64)
            consumed_nodes.add(id(node))
            continue
        if not all((inp == "" or inp in consts) for inp in node.input):
            continue
        if op_m == "Gather":
            ax = int(_get_attr(node, "axis", 0))
            consts[out0] = np.take(consts[node.input[0]], consts[node.input[1]], axis=ax)
            consumed_nodes.add(id(node))
        elif op_m == "Unsqueeze":
            axes_u = (
                [int(v) for v in consts[node.input[1]].reshape(-1)]
                if len(node.input) > 1 and node.input[1]
                else [int(v) for v in _get_attr(node, "axes", [0])]
            )
            arr_u = consts[node.input[0]]
            out_rk = arr_u.ndim + len(axes_u)
            for ax in sorted(a + out_rk if a < 0 else a for a in axes_u):
                arr_u = np.expand_dims(arr_u, axis=ax)
            consts[out0] = arr_u
            consumed_nodes.add(id(node))
        elif op_m == "Squeeze":
            arr_s = consts[node.input[0]]
            if len(node.input) > 1 and node.input[1]:
                axes_s = tuple(int(a + arr_s.ndim if a < 0 else a) for a in consts[node.input[1]].reshape(-1))
                consts[out0] = np.squeeze(arr_s, axis=axes_s)
            elif _get_attr(node, "axes", None) is not None:
                axes_s = tuple(int(a + arr_s.ndim if a < 0 else a) for a in _get_attr(node, "axes"))
                consts[out0] = np.squeeze(arr_s, axis=axes_s)
            else:
                consts[out0] = np.squeeze(arr_s)
            consumed_nodes.add(id(node))
        elif op_m == "Concat":
            ax = int(_get_attr(node, "axis", 0))
            consts[out0] = np.concatenate([consts[i] for i in node.input if i], axis=ax)
            consumed_nodes.add(id(node))
        elif op_m == "Slice" and len(node.input) >= 3:
            arr_sl = consts[node.input[0]]
            sts = [int(v) for v in consts[node.input[1]].reshape(-1)]
            ens = [int(v) for v in consts[node.input[2]].reshape(-1)]
            axs = [int(v) for v in consts[node.input[3]].reshape(-1)] if len(node.input) > 3 and node.input[3] else list(range(len(sts)))
            sps = [int(v) for v in consts[node.input[4]].reshape(-1)] if len(node.input) > 4 and node.input[4] else [1] * len(sts)
            sl_objs = [slice(None)] * arr_sl.ndim
            for st, en, ax, sp in zip(sts, ens, axs, sps):
                nax = ax + arr_sl.ndim if ax < 0 else ax
                sl_objs[nax] = slice(st, en, sp)
            consts[out0] = arr_sl[tuple(sl_objs)]
            consumed_nodes.add(id(node))
        elif op_m == "Cast":
            to_dt = _ONNX_TO_NP_DTYPE.get(int(_get_attr(node, "to", TensorProto.INT64)))
            if to_dt is not None:
                c_src = consts[node.input[0]]
                if str(c_src.dtype) == "int4":
                    c_src = c_src.astype(np.int8)
                elif str(c_src.dtype) == "uint4":
                    c_src = c_src.astype(np.uint8)
                consts[out0] = c_src.astype(to_dt)
                consumed_nodes.add(id(node))
        elif op_m == "ConstantOfShape":
            val_t = _get_attr(node, "value")
            fill_arr = numpy_helper.to_array(val_t) if val_t is not None else np.array([0.0], dtype=np.float32)
            consts[out0] = np.full(tuple(int(d) for d in consts[node.input[0]].reshape(-1)), fill_arr.reshape(-1)[0], dtype=fill_arr.dtype)
            consumed_nodes.add(id(node))
        elif op_m in ("Add", "Sub", "Mul", "Div") and all(
            consts[inp].dtype in (np.int64, np.int32) for inp in node.input[:2]
        ):
            a_c, b_c = consts[node.input[0]], consts[node.input[1]]
            if op_m == "Add":
                consts[out0] = a_c + b_c
            elif op_m == "Sub":
                consts[out0] = a_c - b_c
            elif op_m == "Mul":
                consts[out0] = a_c * b_c
            else:
                consts[out0] = np.trunc(a_c / b_c).astype(a_c.dtype)
            consumed_nodes.add(id(node))

    producer: dict[str, onnx.NodeProto] = {}
    consumers: dict[str, list[onnx.NodeProto]] = {}
    for node in nodes:
        for out in node.output:
            if out:
                producer[out] = node
        for inp in node.input:
            if inp:
                consumers.setdefault(inp, []).append(node)

    def _coerce_q_const(arr: np.ndarray, elem_type: int | None = None) -> tuple[np.ndarray, DType | None]:
        dt_str = str(arr.dtype)
        if dt_str == "int4" or elem_type == TensorProto.INT4:
            return np.ascontiguousarray(arr.astype(np.int8)), DType.INT4
        if dt_str == "uint4" or elem_type == TensorProto.UINT4:
            return np.ascontiguousarray(arr.astype(np.uint8)), DType.UINT4
        return np.asarray(arr), None

    def _get_qparams(
        scale_name: str,
        zp_name: str | None,
        out_tensor_name: str | None = None,
    ) -> tuple[np.ndarray, np.ndarray, DType]:
        if scale_name not in consts:
            raise ValueError(f"Quantization scale '{scale_name}' must be a constant initializer.")
        scale = np.asarray(consts[scale_name], dtype=np.float32)
        if zp_name and zp_name in consts:
            zp, zp_4b = _coerce_q_const(consts[zp_name], elem_types.get(zp_name))
            if zp_4b is not None:
                return scale, zp, zp_4b
        else:
            et = elem_types.get(out_tensor_name or "", TensorProto.INT8)
            if et == TensorProto.INT4:
                return scale, np.zeros(scale.shape, dtype=np.int8), DType.INT4
            if et == TensorProto.UINT4:
                return scale, np.zeros(scale.shape, dtype=np.uint8), DType.UINT4
            np_dt = np.uint8 if et == TensorProto.UINT8 else np.int8
            zp = np.zeros(scale.shape, dtype=np_dt)

        if zp.dtype not in (np.int8, np.uint8, np.int32):
            raise ValueError(
                f"Expected INT8/UINT8/INT4/UINT4 activations/weights (or INT32 bias), "
                f"got dtype={zp.dtype} on '{zp_name}'."
            )
        dt = DType.UINT8 if zp.dtype == np.uint8 else DType.INT8
        return scale, zp, dt

    _STATIC_CONST_OPS = {
        "DequantizeLinear", "Cast", "Reshape", "Transpose",
        "Unsqueeze", "Squeeze", "Expand", "Sub", "Mul", "Add", "Div", "Identity",
    }

    def _is_const_expr(tname: str, _visited: set[str] | None = None) -> bool:
        if not tname:
            return False
        if tname in consts:
            return True
        if tname not in producer:
            return False
        vis = set() if _visited is None else _visited
        if tname in vis:
            return False
        p = producer[tname]
        if p.op_type not in _STATIC_CONST_OPS:
            return False
        inps = [inp for inp in p.input if inp]
        return bool(inps) and all(_is_const_expr(inp, vis | {tname}) for inp in inps)

    def _mark_const_expr_consumed(tname: str, _visited: set[str] | None = None) -> None:
        if not tname or tname not in producer:
            return
        vis = set() if _visited is None else _visited
        if tname in vis:
            return
        p = producer[tname]
        if p.op_type in _STATIC_CONST_OPS:
            consumed_nodes.add(id(p))
            for inp in p.input:
                if inp and inp not in consts:
                    _mark_const_expr_consumed(inp, vis | {tname})

    def _peek_const_fp(tname: str) -> np.ndarray:
        if tname in consts:
            c_arr, _ = _coerce_q_const(consts[tname], elem_types.get(tname))
            return np.asarray(c_arr, dtype=np.float64)
        p = producer[tname]
        pop = p.op_type
        if pop == "DequantizeLinear":
            q_arr = _peek_const_fp(p.input[0])
            sc = _peek_const_fp(p.input[1])
            zp = _peek_const_fp(p.input[2]) if (len(p.input) > 2 and p.input[2]) else np.zeros_like(sc)
            bsz = int(_get_attr(p, "block_size", 0))
            ax_raw = _get_attr(p, "axis", 1)
            ax = (int(ax_raw) + q_arr.ndim if int(ax_raw) < 0 else int(ax_raw)) if q_arr.ndim > 0 else 0
            if bsz > 0 and q_arr.ndim > 0:
                sc_e = np.take(np.repeat(sc, bsz, axis=ax), np.arange(q_arr.shape[ax]), axis=ax)
                zp_e = np.take(np.repeat(zp, bsz, axis=ax), np.arange(q_arr.shape[ax]), axis=ax)
            elif sc.ndim == 1 and q_arr.ndim > 1 and sc.size != 1:
                bsh = [1] * q_arr.ndim
                ax_use = ax if (_get_attr(p, "axis", None) is not None and ax < q_arr.ndim and q_arr.shape[ax] == sc.size) else (0 if q_arr.shape[0] == sc.size else 1)
                bsh[ax_use] = sc.size
                sc_e, zp_e = sc.reshape(bsh), zp.reshape(bsh)
            else:
                sc_e, zp_e = sc, zp
            return (q_arr - zp_e) * sc_e
        if pop in ("Identity", "Cast"):
            return _peek_const_fp(p.input[0])
        if pop == "Reshape":
            arr0 = _peek_const_fp(p.input[0])
            sh_r = [int(v) for v in _peek_const_fp(p.input[1]).reshape(-1)]
            return arr0.reshape(sh_r)
        if pop == "Transpose":
            arr0 = _peek_const_fp(p.input[0])
            perm = _get_attr(p, "perm", None)
            return np.transpose(arr0, [int(v) for v in perm]) if perm is not None else np.transpose(arr0)
        if pop == "Unsqueeze":
            arr0 = _peek_const_fp(p.input[0])
            axes_u = (
                [int(v) for v in _peek_const_fp(p.input[1]).reshape(-1)]
                if (len(p.input) > 1 and p.input[1])
                else [int(v) for v in _get_attr(p, "axes", [0])]
            )
            out_rk = arr0.ndim + len(axes_u)
            for ax_u in sorted(a + out_rk if a < 0 else a for a in axes_u):
                arr0 = np.expand_dims(arr0, axis=ax_u)
            return arr0
        if pop == "Squeeze":
            arr0 = _peek_const_fp(p.input[0])
            if len(p.input) > 1 and p.input[1]:
                axes_s = tuple(int(a + arr0.ndim if a < 0 else a) for a in _peek_const_fp(p.input[1]).reshape(-1))
                return np.squeeze(arr0, axis=axes_s)
            if _get_attr(p, "axes", None) is not None:
                axes_s = tuple(int(a + arr0.ndim if a < 0 else a) for a in _get_attr(p, "axes"))
                return np.squeeze(arr0, axis=axes_s)
            return np.squeeze(arr0)
        if pop == "Expand":
            arr0 = _peek_const_fp(p.input[0])
            sh_e = tuple(int(v) for v in _peek_const_fp(p.input[1]).reshape(-1))
            return np.broadcast_to(arr0, sh_e).copy()
        if pop == "Add":
            return _peek_const_fp(p.input[0]) + _peek_const_fp(p.input[1])
        if pop == "Sub":
            return _peek_const_fp(p.input[0]) - _peek_const_fp(p.input[1])
        if pop == "Mul":
            return _peek_const_fp(p.input[0]) * _peek_const_fp(p.input[1])
        if pop == "Div":
            return _peek_const_fp(p.input[0]) / _peek_const_fp(p.input[1])
        raise ValueError(f"Unsupported static constant expression op '{pop}' on '{tname}'.")

    def _eval_const_fp(tname: str) -> np.ndarray:
        if tname in consts:
            c_arr, _ = _coerce_q_const(consts[tname], elem_types.get(tname))
            return np.asarray(c_arr, dtype=np.float64)
        _mark_const_expr_consumed(tname)
        return _peek_const_fp(tname)

    def _const_expr_shape(tname: str) -> tuple[int, ...]:
        if tname in shapes:
            return shapes[tname]
        if tname in consts:
            return tuple(int(d) for d in np.asarray(consts[tname]).shape)
        return tuple(int(d) for d in _peek_const_fp(tname).shape)

    def _is_channel_affine_const(tname: str, ch: int) -> bool:
        if not _is_const_expr(tname):
            return False
        sh = _const_expr_shape(tname)
        sz = int(np.prod(sh)) if sh else 1
        if sz == 1:
            return True
        return len(sh) >= 1 and sh[-1] == ch and sz == ch

    tensors: dict[str, TensorIR] = {}
    alias_to_ir: dict[str, str] = {}
    layers: list[LayerIR] = []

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

    def _detect_4d_input_is_nchw() -> bool:
        if len(in_onnx_shape) != 4:
            return False
        spatial_ops = {
            "Conv", "QLinearConv", "ConvTranspose", "QLinearConvTranspose",
            "MaxPool", "AveragePool", "GlobalAveragePool",
            "QLinearAveragePool", "QLinearGlobalAveragePool",
            "Resize", "Upsample",
        }
        if any(n.op_type in spatial_ops for n in nodes):
            return True
        seq_entry_ops = {"MatMul", "QLinearMatMul", "LayerNormalization", "SimplifiedLayerNormalization", "RMSNormalization"}
        # Inspect immediate compute consumers of the primary input (past Q/DQ/Identity/Dropout).
        frontier = [primary_in_name]
        seen_t: set[str] = set()
        first_compute: list[onnx.NodeProto] = []
        while frontier:
            cur_t = frontier.pop()
            if cur_t in seen_t:
                continue
            seen_t.add(cur_t)
            for cn in consumers.get(cur_t, []):
                if cn.op_type in ("QuantizeLinear", "DequantizeLinear", "Identity", "Dropout"):
                    frontier.extend(o for o in cn.output if o)
                else:
                    first_compute.append(cn)
        if first_compute and all(
            (cn.op_type in seq_entry_ops) or
            (cn.op_type == "Softmax" and int(_get_attr(cn, "axis", -1 if opset_version >= 13 else 1)) in (-1, 3)) or
            (cn.op_type == "Transpose" and list(_get_attr(cn, "perm", [])) in ([0, 1, 3, 2], [0, 2, 1, 3])) or
            (cn.op_type in ("ReduceMean", "Pow"))
            for cn in first_compute
        ):
            return False
        return True

    in_is_nchw_4d = _detect_4d_input_is_nchw()
    in_nhwc, in_orig_nchw = _onnx_shape_to_nhwc(in_onnx_shape, nchw_4d=in_is_nchw_4d)
    in_elem_type = elem_types.get(primary_in_name, TensorProto.FLOAT)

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

        q_out_name = entry_q_node.output[0]
        in_scale_arr, in_zp_arr, in_dtype = _get_qparams(
            entry_q_node.input[1],
            entry_q_node.input[2] if len(entry_q_node.input) > 2 else None,
            q_out_name,
        )
        in_scale = float(in_scale_arr.reshape(-1)[0])
        in_zp = _scalar_zp(in_zp_arr, entry_q_node.name or "input_QuantizeLinear")
        consumed_nodes.add(id(entry_q_node))

        dq_out_names = []
        for cnode in consumers.get(q_out_name, []):
            if cnode.op_type == "DequantizeLinear":
                dq_out_names.append(cnode.output[0])
                consumed_nodes.add(id(cnode))
        dq_out_name = dq_out_names[0] if dq_out_names else None

        in_scheme = QuantScheme.PER_TENSOR_SYM if (in_dtype == DType.INT8 and in_zp == 0) else QuantScheme.PER_TENSOR_AFFINE
        t_in = TensorIR(
            name            = primary_in_name,
            shape_nhwc      = in_nhwc,
            dtype           = in_dtype,
            quant_scheme    = in_scheme,
            scale           = np.array(in_scale, dtype=np.float32),
            zero_point      = in_zp,
            orig_nchw_shape = in_orig_nchw,
            logical_shape   = in_onnx_shape,
            onnx_q_name     = q_out_name,
            onnx_dq_name    = dq_out_name,
        )
        tensors[primary_in_name] = t_in
        alias_to_ir[primary_in_name] = primary_in_name
        alias_to_ir[q_out_name] = primary_in_name
        for dqn in dq_out_names:
            alias_to_ir[dqn] = primary_in_name

        if pre_q_reshape_node is not None:
            consumed_nodes.add(id(pre_q_reshape_node))
            flat_out = pre_q_reshape_node.output[0]
            flat_shape = shapes.get(flat_out, (1, t_in.num_elements))
            flat_nhwc, _ = _onnx_shape_to_nhwc(flat_shape, nchw_4d=False)
            flat_ir_name = q_out_name
            t_flat = TensorIR(
                name            = flat_ir_name,
                shape_nhwc      = flat_nhwc,
                dtype           = in_dtype,
                quant_scheme    = in_scheme,
                scale           = np.array(in_scale, dtype=np.float32),
                zero_point      = in_zp,
                orig_nchw_shape = in_orig_nchw if flat_nhwc[:2] == (1, 1) else None,
                logical_shape   = flat_shape,
                onnx_q_name     = q_out_name,
                onnx_dq_name    = dq_out_name,
            )
            tensors[flat_ir_name] = t_flat
            alias_to_ir[flat_out] = flat_ir_name
            alias_to_ir[q_out_name] = flat_ir_name
            for dqn in dq_out_names:
                alias_to_ir[dqn] = flat_ir_name
            layers.append(LayerIR(
                name         = pre_q_reshape_node.name or "flatten_input",
                op_type      = OpType.FLATTEN_RESHAPE,
                inputs       = [primary_in_name],
                output       = flat_ir_name,
                in_dtype     = in_dtype,
                out_dtype    = in_dtype,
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
        in_dtype = _dtype_from_onnx_elem(in_elem_type)
        in_scale = 1.0
        in_zp = 128 if in_dtype == DType.UINT8 else 0
        dq_out_names = []
        for cnode in in_cons:
            if cnode.op_type == "DequantizeLinear":
                sc_arr, zp_arr, _ = _get_qparams(
                    cnode.input[1],
                    cnode.input[2] if len(cnode.input) > 2 else None,
                    primary_in_name,
                )
                in_scale = float(sc_arr.reshape(-1)[0])
                in_zp = _scalar_zp(zp_arr, cnode.name or "input_DequantizeLinear")
                dq_out_names.append(cnode.output[0])
                consumed_nodes.add(id(cnode))
            elif cnode.op_type.startswith("QLinear"):
                if len(cnode.input) >= 3 and cnode.input[1] in consts:
                    sc_arr, zp_arr, _ = _get_qparams(cnode.input[1], cnode.input[2], primary_in_name)
                    in_scale = float(sc_arr.reshape(-1)[0])
                    in_zp = _scalar_zp(zp_arr, cnode.name or "input_QLinear")
        dq_out_name = dq_out_names[0] if dq_out_names else None
        in_scheme = QuantScheme.PER_TENSOR_SYM if (in_dtype == DType.INT8 and in_zp == 0) else QuantScheme.PER_TENSOR_AFFINE
        t_in = TensorIR(
            name            = primary_in_name,
            shape_nhwc      = in_nhwc,
            dtype           = in_dtype,
            quant_scheme    = in_scheme,
            scale           = np.array(in_scale, dtype=np.float32),
            zero_point      = in_zp,
            orig_nchw_shape = in_orig_nchw,
            logical_shape   = in_onnx_shape,
            onnx_q_name     = primary_in_name,
            onnx_dq_name    = dq_out_name,
        )
        tensors[primary_in_name] = t_in
        alias_to_ir[primary_in_name] = primary_in_name
        for dqn in dq_out_names:
            alias_to_ir[dqn] = primary_in_name

    def _find_int_const_leaf(tname: str) -> str | None:
        cur = tname
        seen: set[str] = set()
        while cur and cur not in seen:
            seen.add(cur)
            if cur in producer and producer[cur].op_type in ("Identity", "Reshape", "Transpose", "Squeeze", "Unsqueeze", "Cast"):
                p_in = producer[cur].input[0]
                if producer[cur].op_type == "Cast" and p_in in consts:
                    return p_in
                cur = p_in
                continue
            if cur in consts:
                arr = consts[cur]
                dt_s = str(arr.dtype)
                if dt_s in ("int4", "uint4") or elem_types.get(cur) in (TensorProto.INT4, TensorProto.UINT4) or np.issubdtype(arr.dtype, np.integer):
                    return cur
            break
        return None

    def _replay_int_expr(tname: str, leaf_name: str, leaf_arr: np.ndarray) -> np.ndarray:
        if tname == leaf_name:
            return leaf_arr
        p = producer[tname]
        pop = p.op_type
        sub = _replay_int_expr(p.input[0], leaf_name, leaf_arr)
        if pop in ("Identity", "Cast"):
            return sub
        if pop == "Reshape":
            sh_r = [int(v) for v in _peek_const_fp(p.input[1]).reshape(-1)]
            return sub.reshape(sh_r)
        if pop == "Transpose":
            perm = _get_attr(p, "perm", None)
            return np.transpose(sub, [int(v) for v in perm]) if perm is not None else np.transpose(sub)
        if pop == "Unsqueeze":
            axes_u = (
                [int(v) for v in _peek_const_fp(p.input[1]).reshape(-1)]
                if (len(p.input) > 1 and p.input[1])
                else [int(v) for v in _get_attr(p, "axes", [0])]
            )
            out_rk = sub.ndim + len(axes_u)
            for ax_u in sorted(a + out_rk if a < 0 else a for a in axes_u):
                sub = np.expand_dims(sub, axis=ax_u)
            return sub
        if pop == "Squeeze":
            if len(p.input) > 1 and p.input[1]:
                axes_s = tuple(int(a + sub.ndim if a < 0 else a) for a in _peek_const_fp(p.input[1]).reshape(-1))
                return np.squeeze(sub, axis=axes_s)
            return np.squeeze(sub)
        raise ValueError(f"Unsupported integer weight transform '{pop}' on '{tname}'.")

    def _extract_weight_full(w_input_name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, DType, int]:
        """Extract static quantized weights `(w_q, sc_full, zp_full, w_dtype, explicit_block_size)`."""
        transforms: list[tuple[str, Any]] = []
        cur = w_input_name
        while cur in producer and producer[cur].op_type in ("Identity", "Reshape", "Transpose", "Squeeze", "Unsqueeze"):
            pn = producer[cur]
            pop = pn.op_type
            if pop == "Reshape":
                sh_r = [int(v) for v in _peek_const_fp(pn.input[1]).reshape(-1)]
                transforms.append(("reshape", sh_r))
            elif pop == "Transpose":
                perm = _get_attr(pn, "perm", None)
                transforms.append(("transpose", [int(v) for v in perm] if perm is not None else None))
            elif pop == "Unsqueeze":
                axes_u = (
                    [int(v) for v in _peek_const_fp(pn.input[1]).reshape(-1)]
                    if (len(pn.input) > 1 and pn.input[1])
                    else [int(v) for v in _get_attr(pn, "axes", [0])]
                )
                transforms.append(("unsqueeze", axes_u))
            elif pop == "Squeeze":
                axes_s = (
                    [int(v) for v in _peek_const_fp(pn.input[1]).reshape(-1)]
                    if (len(pn.input) > 1 and pn.input[1])
                    else (list(_get_attr(pn, "axes")) if _get_attr(pn, "axes", None) is not None else None)
                )
                transforms.append(("squeeze", axes_s))
            cur = pn.input[0]

        hint_block_size = 0
        if cur in producer and producer[cur].op_type == "DequantizeLinear":
            dq = producer[cur]
            _mark_const_expr_consumed(w_input_name)
            q_name = dq.input[0]
            if q_name not in consts:
                raise ValueError(f"Expected constant quantized weight '{q_name}'.")
            w_pre, dt4 = _coerce_q_const(consts[q_name], elem_types.get(q_name))
            bsz = int(_get_attr(dq, "block_size", 0))

            sc_raw = np.asarray(_peek_const_fp(dq.input[1]), dtype=np.float32)
            has_reshaped_groups = (
                bsz == 0 and
                w_pre.ndim >= 3 and
                sc_raw.size > max(w_pre.shape) and
                bool(transforms)
            )
            if dt4 is not None:
                w_dt = dt4
            elif w_pre.dtype == np.int8:
                is_i4_vals = bool(np.all((w_pre >= -8) & (w_pre <= 7)))
                w_dt = DType.INT4 if ((bsz > 0 or has_reshaped_groups) and is_i4_vals) else DType.INT8
            elif w_pre.dtype == np.uint8:
                is_u4_vals = bool(np.all(w_pre <= 15))
                w_dt = DType.UINT4 if ((bsz > 0 or has_reshaped_groups) and is_u4_vals) else DType.UINT8
            else:
                raise ValueError(f"Expected int4/uint4/int8/uint8 quantized weights on '{q_name}', got {w_pre.dtype}.")

            zp_np_dt = np.uint8 if w_dt in (DType.UINT8, DType.UINT4) else np.int8
            if len(dq.input) > 2 and dq.input[2]:
                zp_name = dq.input[2]
                if zp_name in consts:
                    zp_raw, _ = _coerce_q_const(consts[zp_name], elem_types.get(zp_name))
                    zp_raw = zp_raw.astype(zp_np_dt)
                else:
                    zp_raw = np.rint(_peek_const_fp(zp_name)).astype(zp_np_dt)
            else:
                zp_raw = np.zeros(sc_raw.shape, dtype=zp_np_dt)

            if bsz > 0:
                ax_raw = int(_get_attr(dq, "axis", 1))
                ax = ax_raw + w_pre.ndim if ax_raw < 0 else ax_raw
                sc_pre = np.take(np.repeat(sc_raw, bsz, axis=ax), np.arange(w_pre.shape[ax]), axis=ax)
                zp_pre = np.take(np.repeat(zp_raw, bsz, axis=ax), np.arange(w_pre.shape[ax]), axis=ax)
                hint_block_size = bsz
            elif sc_raw.ndim == 1 and w_pre.ndim > 1 and sc_raw.size != 1:
                ax_attr = _get_attr(dq, "axis", None)
                if ax_attr is not None:
                    ax = int(ax_attr) + w_pre.ndim if int(ax_attr) < 0 else int(ax_attr)
                else:
                    ax = 0 if w_pre.shape[0] == sc_raw.size else 1
                bsh = [1] * w_pre.ndim
                bsh[ax] = sc_raw.size
                sc_pre = np.broadcast_to(sc_raw.reshape(bsh), w_pre.shape)
                zp_pre = np.broadcast_to(zp_raw.reshape(bsh), w_pre.shape)
            else:
                if sc_raw.ndim < w_pre.ndim and has_reshaped_groups:
                    # E.g. w_pre=[G, B, N] with sc_raw=[G, N] or w_pre=[N, G, B] with sc_raw=[N, G]
                    for ins_ax in range(w_pre.ndim):
                        cand_sh = list(sc_raw.shape)
                        cand_sh.insert(ins_ax, 1)
                        if len(cand_sh) == w_pre.ndim and all(cs in (1, ws) for cs, ws in zip(cand_sh, w_pre.shape)):
                            sc_raw = sc_raw.reshape(cand_sh)
                            if zp_raw.shape != tuple(cand_sh):
                                zp_raw = zp_raw.reshape(cand_sh) if zp_raw.size == sc_raw.size else zp_raw
                            if w_pre.shape[ins_ax] in LOWBIT_GROUP_SIZES:
                                hint_block_size = int(w_pre.shape[ins_ax])
                            break
                elif has_reshaped_groups and sc_raw.ndim == w_pre.ndim:
                    for ax_i, (cs, ws) in enumerate(zip(sc_raw.shape, w_pre.shape)):
                        if cs == 1 and ws in LOWBIT_GROUP_SIZES:
                            hint_block_size = int(ws)
                            break
                sc_pre = np.broadcast_to(sc_raw, w_pre.shape)
                zp_pre = np.broadcast_to(zp_raw, w_pre.shape)

        elif cur in producer and producer[cur].op_type == "Mul" and _is_const_expr(w_input_name):
            # Decomposed group-quant / QDQ weight subgraph: `(Cast(W_q) [- zp]) * scale -> Reshape/Transpose`.
            mul_n = producer[cur]
            _mark_const_expr_consumed(w_input_name)
            matched_decomp = None
            for diff_inp, sc_inp in ((mul_n.input[0], mul_n.input[1]), (mul_n.input[1], mul_n.input[0])):
                if diff_inp in producer and producer[diff_inp].op_type == "Sub":
                    sub_n = producer[diff_inp]
                    w_leaf = _find_int_const_leaf(sub_n.input[0])
                    if w_leaf is not None:
                        matched_decomp = (w_leaf, sub_n.input[0], sub_n.input[1], sc_inp)
                        break
                else:
                    w_leaf = _find_int_const_leaf(diff_inp)
                    if w_leaf is not None:
                        matched_decomp = (w_leaf, diff_inp, None, sc_inp)
                        break
            if matched_decomp is None:
                raise ValueError(f"Weight input '{w_input_name}' Mul subgraph has no integer quantized weight leaf.")

            w_leaf_name, w_branch, zp_branch, sc_branch = matched_decomp
            raw_leaf, dt4 = _coerce_q_const(consts[w_leaf_name], elem_types.get(w_leaf_name))
            if dt4 is not None:
                w_dt = dt4
                w_leaf_q = raw_leaf
            elif np.issubdtype(raw_leaf.dtype, np.signedinteger):
                if np.all((raw_leaf >= -8) & (raw_leaf <= 7)):
                    w_dt = DType.INT4
                    w_leaf_q = raw_leaf.astype(np.int8)
                elif raw_leaf.dtype == np.int8:
                    w_dt = DType.INT8
                    w_leaf_q = raw_leaf
                else:
                    raise ValueError(f"Unsupported integer weight range on '{w_leaf_name}'.")
            elif np.issubdtype(raw_leaf.dtype, np.unsignedinteger):
                if np.all(raw_leaf <= 15):
                    w_dt = DType.UINT4
                    w_leaf_q = raw_leaf.astype(np.uint8)
                elif raw_leaf.dtype == np.uint8:
                    w_dt = DType.UINT8
                    w_leaf_q = raw_leaf
                else:
                    raise ValueError(f"Unsupported unsigned weight range on '{w_leaf_name}'.")
            else:
                raise ValueError(f"Unsupported weight leaf dtype {raw_leaf.dtype} on '{w_leaf_name}'.")

            w_pre = _replay_int_expr(w_branch, w_leaf_name, w_leaf_q)
            sc_raw = np.asarray(_peek_const_fp(sc_branch), dtype=np.float32)
            zp_np_dt = np.uint8 if w_dt in (DType.UINT8, DType.UINT4) else np.int8
            if zp_branch is not None:
                zp_raw = np.rint(_peek_const_fp(zp_branch)).astype(zp_np_dt)
            else:
                zp_raw = np.zeros((1,), dtype=zp_np_dt)

            if sc_raw.ndim == w_pre.ndim:
                for cs, ws in zip(sc_raw.shape, w_pre.shape):
                    if cs == 1 and ws in LOWBIT_GROUP_SIZES:
                        hint_block_size = int(ws)
                        break
            sc_pre = np.broadcast_to(sc_raw, w_pre.shape)
            zp_pre = np.broadcast_to(zp_raw, w_pre.shape)
        else:
            raise ValueError(f"Weight input '{w_input_name}' is not produced by a supported quantized weight pattern.")

        w_cur = np.ascontiguousarray(w_pre)
        sc_cur = np.ascontiguousarray(sc_pre, dtype=np.float32)
        zp_cur = np.ascontiguousarray(zp_pre)
        for kind, param in reversed(transforms):
            if kind == "reshape":
                w_cur = w_cur.reshape(param)
                sc_cur = sc_cur.reshape(param)
                zp_cur = zp_cur.reshape(param)
            elif kind == "transpose":
                w_cur = np.transpose(w_cur, param) if param is not None else np.transpose(w_cur)
                sc_cur = np.transpose(sc_cur, param) if param is not None else np.transpose(sc_cur)
                zp_cur = np.transpose(zp_cur, param) if param is not None else np.transpose(zp_cur)
            elif kind == "unsqueeze":
                out_rk = w_cur.ndim + len(param)
                for ax_u in sorted(a + out_rk if a < 0 else a for a in param):
                    w_cur = np.expand_dims(w_cur, axis=ax_u)
                    sc_cur = np.expand_dims(sc_cur, axis=ax_u)
                    zp_cur = np.expand_dims(zp_cur, axis=ax_u)
            elif kind == "squeeze":
                if param is not None:
                    axes_s = tuple(int(a + w_cur.ndim if a < 0 else a) for a in param)
                    w_cur = np.squeeze(w_cur, axis=axes_s)
                    sc_cur = np.squeeze(sc_cur, axis=axes_s)
                    zp_cur = np.squeeze(zp_cur, axis=axes_s)
                else:
                    w_cur = np.squeeze(w_cur)
                    sc_cur = np.squeeze(sc_cur)
                    zp_cur = np.squeeze(zp_cur)

        return (
            np.ascontiguousarray(w_cur),
            np.ascontiguousarray(sc_cur, dtype=np.float32),
            np.ascontiguousarray(zp_cur),
            w_dt,
            hint_block_size,
        )

    def _extract_weight(w_input_name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, DType]:
        w_q, sc_full, zp_full, w_dt, bsz = _extract_weight_full(w_input_name)
        if bsz > 0 or w_dt in (DType.INT4, DType.UINT4):
            raise ValueError(f"Operator using '{w_input_name}' requires 8-bit per-tensor/per-channel weights, got {w_dt.name}.")
        # Reduce `sc_full` / `zp_full` along non-channel axes (axis 0 or axis 1):
        sc_flat0 = sc_full.reshape(sc_full.shape[0], -1)
        zp_flat0 = zp_full.reshape(zp_full.shape[0], -1)
        if np.allclose(sc_flat0, sc_flat0[:, :1]) and np.all(zp_flat0 == zp_flat0[:, :1]):
            return w_q, sc_flat0[:, 0].astype(np.float32), zp_flat0[:, 0], w_dt
        if sc_full.ndim >= 2:
            sc_t = np.moveaxis(sc_full, 1, 0).reshape(sc_full.shape[1], -1)
            zp_t = np.moveaxis(zp_full, 1, 0).reshape(zp_full.shape[1], -1)
            if np.allclose(sc_t, sc_t[:, :1]) and np.all(zp_t == zp_t[:, :1]):
                return w_q, sc_t[:, 0].astype(np.float32), zp_t[:, 0], w_dt
        raise ValueError(f"Unsupported non-per-channel 8-bit weight scale layout on '{w_input_name}'.")

    def _resolve_nk_quant_params(
        sc_nk: np.ndarray,
        zp_nk: np.ndarray,
        hint_block_size: int,
        context: str,
    ) -> tuple[int, np.ndarray, np.ndarray]:
        """Classify `[out_c, K]` scales/ZPs into Per-Channel (`0`) or `GROUP_QUANT` (`{16, 32, 64, 128}`)."""
        k_cols = int(sc_nk.shape[1])

        def _blocks_are_uniform(gsz: int) -> bool:
            for k0 in range(0, k_cols, gsz):
                k1 = min(k_cols, k0 + gsz)
                if not np.allclose(sc_nk[:, k0:k1], sc_nk[:, k0:k0 + 1], rtol=1e-6, atol=1e-9):
                    return False
                if not np.all(zp_nk[:, k0:k1] == zp_nk[:, k0:k0 + 1]):
                    return False
            return True

        if hint_block_size > 0:
            if hint_block_size not in LOWBIT_GROUP_SIZES:
                raise ValueError(
                    f"Unsupported group/block_size={hint_block_size} on {context}; "
                    f"supported LOWBIT_GROUP_SIZES={LOWBIT_GROUP_SIZES}."
                )
            if not _blocks_are_uniform(hint_block_size):
                raise ValueError(
                    f"Group-quantized weight scale/ZP on {context} is not uniform within NHWC K-blocks "
                    f"of size {hint_block_size} (for spatial Conv, c_in_per_group must be a multiple of block_size)."
                )
            return (
                hint_block_size,
                np.ascontiguousarray(sc_nk[:, 0::hint_block_size], dtype=np.float32),
                np.ascontiguousarray(zp_nk[:, 0::hint_block_size]),
            )

        if np.allclose(sc_nk, sc_nk[:, :1], rtol=1e-6, atol=1e-9) and np.all(zp_nk == zp_nk[:, :1]):
            return 0, np.ascontiguousarray(sc_nk[:, 0], dtype=np.float32), np.ascontiguousarray(zp_nk[:, 0])

        for cand_g in (128, 64, 32, 16):
            if (cand_g <= k_cols or cand_g == 16) and _blocks_are_uniform(cand_g):
                return (
                    cand_g,
                    np.ascontiguousarray(sc_nk[:, 0::cand_g], dtype=np.float32),
                    np.ascontiguousarray(zp_nk[:, 0::cand_g]),
                )

        raise ValueError(
            f"Weight scale/ZP layout on {context} (shape={sc_nk.shape}) does not match per-channel "
            f"or any supported group_size in {LOWBIT_GROUP_SIZES}."
        )

    def _extract_bias_fp32(
        b_input_name: str | None,
        out_c: int,
        in_scale_f: float | None = None,
        w_scale_vec: np.ndarray | None = None,
    ) -> np.ndarray | None:
        if not b_input_name:
            return None
        if b_input_name in producer and producer[b_input_name].op_type == "DequantizeLinear":
            dq = producer[b_input_name]
            consumed_nodes.add(id(dq))
            q_name = dq.input[0]
            b_q = np.asarray(consts[q_name])
            b_scale, b_zp, _ = _get_qparams(
                dq.input[1],
                dq.input[2] if len(dq.input) > 2 else None,
                q_name,
            )
            b_fp = (b_q.astype(np.float64) - b_zp.astype(np.float64)) * b_scale.astype(np.float64)
            return np.broadcast_to(b_fp.reshape(-1), (out_c,)).astype(np.float32).copy()
        if b_input_name in consts:
            arr_b = np.asarray(consts[b_input_name])
            if arr_b.dtype == np.int32:
                if in_scale_f is None or w_scale_vec is None:
                    raise ValueError(f"INT32 quantized bias '{b_input_name}' requires per-channel w_scale_vec.")
                b_fp = np.broadcast_to(arr_b.reshape(-1), (out_c,)).astype(np.float64) * (
                    np.float64(in_scale_f) * w_scale_vec.astype(np.float64)
                )
                return b_fp.astype(np.float32)
            return np.broadcast_to(arr_b.astype(np.float64).reshape(-1), (out_c,)).astype(np.float32).copy()
        if _is_const_expr(b_input_name):
            b_fp = _eval_const_fp(b_input_name)
            return np.broadcast_to(b_fp.reshape(-1), (out_c,)).astype(np.float32).copy()
        raise ValueError(f"Unsupported bias input '{b_input_name}'.")

    def _extract_bias(b_input_name: str | None, in_scale_f: float, w_scale_vec: np.ndarray, out_c: int) -> np.ndarray:
        if not b_input_name:
            return np.zeros((out_c,), dtype=np.int32)
        if b_input_name in producer and producer[b_input_name].op_type == "DequantizeLinear":
            dq = producer[b_input_name]
            consumed_nodes.add(id(dq))
            q_name = dq.input[0]
            b_q = np.asarray(consts[q_name])
            b_scale, b_zp, _ = _get_qparams(
                dq.input[1],
                dq.input[2] if len(dq.input) > 2 else None,
                q_name,
            )
            b_zp_i32 = np.asarray(b_zp, dtype=np.int32)
            if np.any(b_zp_i32 != 0):
                b_q = b_q.astype(np.int32) - b_zp_i32
            if b_q.dtype == np.int32:
                target_scale = np.float64(in_scale_f) * w_scale_vec.astype(np.float64)
                ratio = b_scale.astype(np.float64).reshape(-1) / np.maximum(target_scale.reshape(-1), 1e-30)
                if np.allclose(ratio, 1.0, rtol=1e-2, atol=1e-5):
                    return np.broadcast_to(b_q.reshape(-1), (out_c,)).astype(np.int32).copy()
                b_fp = np.broadcast_to(b_q.astype(np.float64).reshape(-1), (out_c,)) * np.broadcast_to(b_scale.astype(np.float64).reshape(-1), (out_c,))
                return np.rint(b_fp / target_scale.reshape(out_c)).astype(np.int32)
            b_fp = np.broadcast_to((b_q.astype(np.float64) * b_scale.astype(np.float64)).reshape(-1), (out_c,))
            return np.rint(b_fp / (np.float64(in_scale_f) * w_scale_vec.astype(np.float64))).astype(np.int32)
        if b_input_name in consts:
            arr_b = np.asarray(consts[b_input_name])
            if arr_b.dtype == np.int32:
                return np.broadcast_to(arr_b.reshape(-1), (out_c,)).astype(np.int32).copy()
            b_fp = np.broadcast_to(arr_b.astype(np.float64).reshape(-1), (out_c,))
            return np.rint(b_fp / (np.float64(in_scale_f) * w_scale_vec.astype(np.float64))).astype(np.int32)
        if _is_const_expr(b_input_name):
            b_fp = np.broadcast_to(_eval_const_fp(b_input_name).reshape(-1), (out_c,))
            return np.rint(b_fp / (np.float64(in_scale_f) * w_scale_vec.astype(np.float64))).astype(np.int32)
        raise ValueError(f"Unsupported bias input '{b_input_name}'.")

    def _register_q_output(
        q_out: str,
        out_dtype: DType,
        out_scale: float,
        out_zp: int,
        fallback_nhwc: tuple[int, int, int],
        orig_nchw_hint: tuple[int, int, int, int] | None,
        extra_aliases: list[str] | None = None,
        logical_shape_hint: tuple[int, ...] | None = None,
    ) -> TensorIR:
        dq_nodes = [n for n in consumers.get(q_out, []) if n.op_type == "DequantizeLinear"]
        for dqn in dq_nodes:
            consumed_nodes.add(id(dqn))
        dq_out = dq_nodes[0].output[0] if dq_nodes else None

        out_scheme = (
            QuantScheme.PER_TENSOR_SYM
            if (out_dtype == DType.INT8 and out_zp == 0)
            else QuantScheme.PER_TENSOR_AFFINE
        )
        if orig_nchw_hint is not None:
            if q_out in shapes and len(shapes[q_out]) == 4:
                nhwc, orig_nchw = _onnx_shape_to_nhwc(shapes[q_out], nchw_4d=True)
                log_shape: tuple[int, ...] | None = shapes[q_out]
            else:
                nhwc, orig_nchw = fallback_nhwc, orig_nchw_hint
                log_shape = orig_nchw_hint
        else:
            nhwc = fallback_nhwc
            orig_nchw = None
            log_shape = logical_shape_hint if logical_shape_hint is not None else shapes.get(q_out, fallback_nhwc)

        t_out = TensorIR(
            name            = q_out,
            shape_nhwc      = nhwc,
            dtype           = out_dtype,
            quant_scheme    = out_scheme,
            scale           = np.array(out_scale, dtype=np.float32),
            zero_point      = out_zp,
            orig_nchw_shape = orig_nchw,
            logical_shape   = log_shape,
            onnx_q_name     = q_out,
            onnx_dq_name    = dq_out,
        )
        tensors[q_out] = t_out
        alias_to_ir[q_out] = q_out
        for dqn in dq_nodes:
            alias_to_ir[dqn.output[0]] = q_out
        for ea in (extra_aliases or []):
            alias_to_ir[ea] = q_out
        return t_out

    def _consume_output_qdq_and_activation(
        raw_out_name: str,
        orig_nchw_hint: tuple[int, int, int, int] | None,
        fallback_nhwc: tuple[int, int, int],
        logical_shape_hint: tuple[int, ...] | None = None,
    ) -> tuple[TensorIR, ActType, tuple[float, float] | None, tuple[onnx.NodeProto, onnx.NodeProto] | None]:
        """Match trailing QDQ + optional Relu/Clip (or direct nonlinear->QuantizeLinear)."""
        act_type = ActType.NONE
        clip_bounds_fp: tuple[float, float] | None = None
        cur_name = raw_out_name

        cons = consumers.get(cur_name, [])
        # Direct nonlinear op without intermediate QuantizeLinear: `op -> Sigmoid/Gelu -> QuantizeLinear`
        if len(cons) == 1 and cons[0].op_type in _NONLINEAR_OPS:
            nl_node = cons[0]
            after_nl = consumers.get(nl_node.output[0], [])
            if len(after_nl) == 1 and after_nl[0].op_type == "QuantizeLinear":
                consumed_nodes.add(id(nl_node))
                consumed_nodes.add(id(after_nl[0]))
                # Synthesize symmetric [-8, +8] INT8 pre-LUT representation for the preceding linear op.
                synth_name = f"{raw_out_name}__pre_lut"
                t_synth = TensorIR(
                    name            = synth_name,
                    shape_nhwc      = fallback_nhwc,
                    dtype           = DType.INT8,
                    quant_scheme    = QuantScheme.PER_TENSOR_SYM,
                    scale           = np.array(16.0 / 255.0, dtype=np.float32),
                    zero_point      = 0,
                    orig_nchw_shape = orig_nchw_hint,
                    logical_shape   = logical_shape_hint if logical_shape_hint is not None else (orig_nchw_hint or fallback_nhwc),
                )
                tensors[synth_name] = t_synth
                return t_synth, ActType.NONE, None, (nl_node, after_nl[0])

        # Case B: raw_out -> Relu / Clip -> QuantizeLinear
        if len(cons) == 1 and cons[0].op_type in ("Relu", "Clip"):
            act_node = cons[0]
            after_act = consumers.get(act_node.output[0], [])
            if len(after_act) == 1 and after_act[0].op_type == "QuantizeLinear":
                consumed_nodes.add(id(act_node))
                if act_node.op_type == "Relu":
                    act_type = ActType.RELU
                else:
                    act_type = ActType.CLAMP
                    cmin = float(_eval_const_fp(act_node.input[1]).reshape(-1)[0]) if len(act_node.input) > 1 and _is_const_expr(act_node.input[1]) else -np.inf
                    cmax = float(_eval_const_fp(act_node.input[2]).reshape(-1)[0]) if len(act_node.input) > 2 and _is_const_expr(act_node.input[2]) else np.inf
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

        # Case A: Q1 -> DQ1 -> Relu/Clip -> Q2 [-> DQ2]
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
                        cmin = float(_eval_const_fp(act_node.input[1]).reshape(-1)[0]) if len(act_node.input) > 1 and _is_const_expr(act_node.input[1]) else -np.inf
                        cmax = float(_eval_const_fp(act_node.input[2]).reshape(-1)[0]) if len(act_node.input) > 2 and _is_const_expr(act_node.input[2]) else np.inf
                        clip_bounds_fp = (cmin, cmax)
                    q_node = q2_node
                    q_out = q2_node.output[0]

        out_scale_arr, out_zp_arr, out_dtype = _get_qparams(
            q_node.input[1],
            q_node.input[2] if len(q_node.input) > 2 else None,
            q_out,
        )
        out_scale = float(out_scale_arr.reshape(-1)[0])
        out_zp = _scalar_zp(out_zp_arr, q_node.name or q_out)
        t_out = _register_q_output(
            q_out              = q_out,
            out_dtype          = out_dtype,
            out_scale          = out_scale,
            out_zp             = out_zp,
            fallback_nhwc      = fallback_nhwc,
            orig_nchw_hint     = orig_nchw_hint,
            extra_aliases      = [raw_out_name, cur_name],
            logical_shape_hint = logical_shape_hint,
        )
        return t_out, act_type, clip_bounds_fp, None

    def _emit_post_direct_lut_if_needed(
        t_pre: TensorIR,
        direct_nl: tuple[onnx.NodeProto, onnx.NodeProto] | None,
        orig_nchw_hint: tuple[int, int, int, int] | None,
    ) -> None:
        if direct_nl is None:
            return
        nl_node, q_node = direct_nl
        q_out = q_node.output[0]
        out_sc_arr, out_zp_arr, out_dt = _get_qparams(
            q_node.input[1],
            q_node.input[2] if len(q_node.input) > 2 else None,
            q_out,
        )
        out_sc = float(out_sc_arr.reshape(-1)[0])
        out_zp = _scalar_zp(out_zp_arr, q_node.name or q_out)
        t_final = _register_q_output(
            q_out              = q_out,
            out_dtype          = out_dt,
            out_scale          = out_sc,
            out_zp             = out_zp,
            fallback_nhwc      = t_pre.shape_nhwc,
            orig_nchw_hint     = orig_nchw_hint,
            extra_aliases      = [nl_node.output[0]],
            logical_shape_hint = t_pre.logical_shape,
        )
        fn = _make_nonlinear_fn(nl_node)
        lut = build_lut_256(
            fn,
            t_pre.dtype,
            float(t_pre.scale.reshape(-1)[0]),
            int(t_pre.zero_point),
            out_dt,
            out_sc,
            out_zp,
        )
        h, w, c = t_pre.shape_nhwc
        layers.append(LayerIR(
            name         = nl_node.name or f"lut_{len(layers)}",
            op_type      = OpType.LUT_ACT,
            inputs       = [t_pre.name],
            output       = t_final.name,
            in_dtype     = t_pre.dtype,
            out_dtype    = out_dt,
            quant_scheme = t_final.quant_scheme,
            in_h         = h,
            in_w         = w,
            in_c         = c,
            out_h        = h,
            out_w        = w,
            out_c        = c,
            in_zp        = int(t_pre.zero_point),
            out_zp       = out_zp,
            clamp_min    = out_dt.qmin_qmax[0],
            clamp_max    = out_dt.qmin_qmax[1],
            lut_bytes    = lut,
            in1_scale    = float(t_pre.scale.reshape(-1)[0]),
            out_scale    = out_sc,
        ))

    def _compute_linear_epilogue(
        in_dtype: DType,
        in_scale_f: float,
        in_zp: int,
        w_raw_nk: np.ndarray,
        w_dtype: DType,
        w_scale_raw: np.ndarray,
        w_zp_raw: np.ndarray,
        raw_bias_i32: np.ndarray,
        out_c: int,
        out_scale_f: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, QuantScheme]:
        """Compute D1 `INT8`/`UINT8` + asymmetric `w_zp` effective bias and multipliers."""
        w_zp_vec = np.broadcast_to(np.asarray(w_zp_raw, dtype=np.int32).reshape(-1), (out_c,)).copy()
        w_zp_s8 = (w_zp_vec - 128) if w_dtype == DType.UINT8 else w_zp_vec
        if np.any((w_zp_s8 < -128) | (w_zp_s8 > 127)):
            raise ValueError(f"Shifted weight zero-point out of int8 range: {w_zp_s8}")

        z_x_s = (int(in_zp) - 128) if in_dtype == DType.UINT8 else int(in_zp)
        if w_dtype == DType.UINT8:
            w_s8 = w_raw_nk.astype(np.int32) - 128
            w_bytes_as_i8 = np.ascontiguousarray(w_raw_nk.astype(np.uint8).view(np.int8))
        else:
            w_s8 = w_raw_nk.astype(np.int32)
            w_bytes_as_i8 = np.ascontiguousarray(w_raw_nk.astype(np.int8))

        w_diff_sum_k = (w_s8 - w_zp_s8[:, None]).astype(np.int64).sum(axis=1)
        eff_bias_i32 = (raw_bias_i32.astype(np.int64) - np.int64(z_x_s) * w_diff_sum_k).astype(np.int32)

        per_channel = (w_scale_raw.size > 1) or (np.unique(w_zp_vec).size > 1)
        w_scale_vec = np.broadcast_to(w_scale_raw.reshape(-1), (out_c,)).astype(np.float32)
        if per_channel:
            q_scheme = QuantScheme.PER_CHANNEL_SYM
        else:
            q_scheme = QuantScheme.PER_TENSOR_SYM if np.all(w_zp_s8 == 0) else QuantScheme.PER_TENSOR_AFFINE

        real_mult = (np.float64(in_scale_f) * w_scale_vec.astype(np.float64)) / np.float64(out_scale_f)
        mult_i32, rshift_u8 = quantize_multiplier(real_mult)
        return (
            w_bytes_as_i8,
            w_zp_s8.astype(np.int8),
            (w_zp_vec & 0xFF).astype(np.uint8),
            eff_bias_i32,
            mult_i32,
            rshift_u8,
            q_scheme,
        )

    def _consume_optional_passthrough_qdq(
        raw_out: str,
        src_t: TensorIR,
        out_nhwc: tuple[int, int, int],
        orig_nchw_hint: tuple[int, int, int, int] | None,
        logical_shape_hint: tuple[int, ...] | None = None,
    ) -> tuple[TensorIR, ActType, tuple[float, float] | None]:
        out_cons = consumers.get(raw_out, [])
        if any(c.op_type == "QuantizeLinear" for c in out_cons) or (
            len(out_cons) == 1 and out_cons[0].op_type in ("Relu", "Clip")
        ):
            t_out, act_type, clip_fp, direct_nl = _consume_output_qdq_and_activation(
                raw_out,
                orig_nchw_hint     = orig_nchw_hint,
                fallback_nhwc      = out_nhwc,
                logical_shape_hint = logical_shape_hint,
            )
            assert direct_nl is None
            return t_out, act_type, clip_fp

        dq_nodes = [c for c in out_cons if c.op_type == "DequantizeLinear"]
        for dqn in dq_nodes:
            consumed_nodes.add(id(dqn))
        dq_out = dq_nodes[0].output[0] if dq_nodes else raw_out

        log_shape = (
            orig_nchw_hint
            if orig_nchw_hint is not None
            else (logical_shape_hint if logical_shape_hint is not None else shapes.get(raw_out, out_nhwc))
        )
        t_out = TensorIR(
            name            = raw_out,
            shape_nhwc      = out_nhwc,
            dtype           = src_t.dtype,
            quant_scheme    = src_t.quant_scheme,
            scale           = src_t.scale.copy(),
            zero_point      = int(src_t.zero_point),
            orig_nchw_shape = orig_nchw_hint,
            logical_shape   = log_shape,
            onnx_q_name     = raw_out,
            onnx_dq_name    = dq_out,
        )
        tensors[raw_out] = t_out
        alias_to_ir[raw_out] = raw_out
        for dqn in dq_nodes:
            alias_to_ir[dqn.output[0]] = raw_out
        return t_out, ActType.NONE, None

    def _split_rescaled_layout_output(
        src_t: TensorIR,
        t_final: TensorIR,
        act_type: ActType,
        clip_fp: tuple[float, float] | None,
    ) -> tuple[TensorIR, tuple[TensorIR, bytes] | None]:
        """Keep data-movement op (`Flatten`/`Slice`/`Pad`/`Resize`/`Transpose`) byte-exact and emit trailing LUT if rescaled."""
        in_sc = float(src_t.scale.reshape(-1)[0])
        out_sc = float(t_final.scale.reshape(-1)[0])
        in_zp = int(src_t.zero_point)
        out_zp = int(t_final.zero_point)
        needs_rescale = (
            src_t.dtype != t_final.dtype or
            in_zp != out_zp or
            not np.isclose(in_sc, out_sc, rtol=1e-5, atol=1e-7) or
            act_type != ActType.NONE
        )
        if not needs_rescale:
            return t_final, None

        mid_name = f"{t_final.name}__pre_rescale_{len(tensors)}"
        t_mid = TensorIR(
            name              = mid_name,
            shape_nhwc        = t_final.shape_nhwc,
            dtype             = src_t.dtype,
            quant_scheme      = src_t.quant_scheme,
            scale             = src_t.scale.copy(),
            zero_point        = in_zp,
            orig_nchw_shape   = t_final.orig_nchw_shape,
            logical_shape     = t_final.logical_shape,
            nchw_flattened_cs = t_final.nchw_flattened_cs,
        )
        tensors[mid_name] = t_mid
        cmin, cmax = _compute_clamp_bounds_for_dtype(t_final.dtype, act_type, out_sc, out_zp, clip_fp)
        lut = build_lut_256(lambda x: x, src_t.dtype, in_sc, in_zp, t_final.dtype, out_sc, out_zp, cmin, cmax)
        return t_mid, (t_final, lut)

    def _emit_trailing_rescale_lut(op_name: str, t_mid: TensorIR, post_lut: tuple[TensorIR, bytes] | None) -> None:
        if post_lut is None:
            return
        t_final, lut = post_lut
        oh, ow, oc = t_final.shape_nhwc
        layers.append(LayerIR(
            name         = f"{op_name}_rescale_lut",
            op_type      = OpType.LUT_ACT,
            inputs       = [t_mid.name],
            output       = t_final.name,
            in_dtype     = t_mid.dtype,
            out_dtype    = t_final.dtype,
            quant_scheme = t_final.quant_scheme,
            in_h         = oh,
            in_w         = ow,
            in_c         = oc,
            out_h        = oh,
            out_w        = ow,
            out_c        = oc,
            in_zp        = int(t_mid.zero_point),
            out_zp       = int(t_final.zero_point),
            clamp_min    = t_final.dtype.qmin_qmax[0],
            clamp_max    = t_final.dtype.qmin_qmax[1],
            lut_bytes    = lut,
            in1_scale    = float(t_mid.scale.reshape(-1)[0]),
            out_scale    = float(t_final.scale.reshape(-1)[0]),
        ))

    def _ensure_row_major_tensor(t_src: TensorIR) -> TensorIR:
        """If `t_src` came from NCHW `Flatten(2)` (`[1, C, S]` logical vs `[1, S, C]` memory), transpose to row-major."""
        if not t_src.nchw_flattened_cs:
            return t_src
        _, s_len, c_len = t_src.shape_nhwc
        rm_name = f"{t_src.name}__rowmajor_{len(tensors)}"
        rm_log = t_src.logical_shape if t_src.logical_shape is not None else (1, c_len, s_len)
        t_rm = TensorIR(
            name          = rm_name,
            shape_nhwc    = (1, c_len, s_len),
            dtype         = t_src.dtype,
            quant_scheme  = t_src.quant_scheme,
            scale         = t_src.scale.copy(),
            zero_point    = int(t_src.zero_point),
            logical_shape = rm_log,
        )
        tensors[rm_name] = t_rm
        layers.append(LayerIR(
            name            = f"nchw_to_cs_{len(layers)}",
            op_type         = OpType.TRANSPOSE_2D,
            inputs          = [t_src.name],
            output          = rm_name,
            in_dtype        = t_src.dtype,
            out_dtype       = t_src.dtype,
            quant_scheme    = t_src.quant_scheme,
            in_h            = 1,
            in_w            = s_len,
            in_c            = c_len,
            out_h           = 1,
            out_w           = c_len,
            out_c           = s_len,
            in_zp           = int(t_src.zero_point),
            out_zp          = int(t_src.zero_point),
            transpose_subop = TRANSPOSE_SUBOP_MAT2D,
            batch_count     = 1,
            in1_scale       = float(t_src.scale.reshape(-1)[0]),
            out_scale       = float(t_src.scale.reshape(-1)[0]),
        ))
        return t_rm

    const_tensor_cache: dict[tuple[str, tuple[int, int, int], bool], TensorIR] = {}

    def _materialize_const_tensor(
        const_name: str,
        target_nhwc: tuple[int, int, int],
        logical_shape: tuple[int, ...] | None,
        orig_nchw_shape: tuple[int, int, int, int] | None,
        ref_dtype: DType,
        negate: bool = False,
    ) -> TensorIR:
        """Materialize a constant QDQ / float initializer (e.g. ViT `cls_token` or `pos_embed`) into the arena."""
        cache_key = (const_name, target_nhwc, negate)
        if cache_key in const_tensor_cache:
            return const_tensor_cache[cache_key]

        n_elem = int(target_nhwc[0] * target_nhwc[1] * target_nhwc[2])
        if (
            not negate and
            const_name in producer and
            producer[const_name].op_type == "DequantizeLinear" and
            producer[const_name].input[0] in consts
        ):
            dq = producer[const_name]
            consumed_nodes.add(id(dq))
            q_raw = np.asarray(consts[dq.input[0]])
            sc_arr, zp_arr, c_dt = _get_qparams(dq.input[1], dq.input[2] if len(dq.input) > 2 else None, dq.input[0])
            if sc_arr.size == 1 and zp_arr.size <= 1 and q_raw.dtype in (np.int8, np.uint8):
                c_scale = float(sc_arr.reshape(-1)[0])
                c_zp = _scalar_zp(zp_arr, const_name)
                if orig_nchw_shape is not None:
                    q_use = np.ascontiguousarray(np.broadcast_to(q_raw, orig_nchw_shape)[0].transpose(1, 2, 0))
                elif logical_shape is not None and q_raw.size != n_elem:
                    q_use = np.ascontiguousarray(np.broadcast_to(q_raw, logical_shape).reshape(target_nhwc))
                else:
                    q_use = np.ascontiguousarray(np.broadcast_to(q_raw.reshape(-1), (n_elem,)).reshape(target_nhwc))
            else:
                q_use = None
        else:
            q_use = None

        if q_use is None:
            fp_arr = _eval_const_fp(const_name)
            if negate:
                fp_arr = -fp_arr
            if orig_nchw_shape is not None:
                fp_view = np.ascontiguousarray(np.broadcast_to(fp_arr, orig_nchw_shape)[0].transpose(1, 2, 0))
            elif logical_shape is not None and fp_arr.size != n_elem:
                fp_view = np.ascontiguousarray(np.broadcast_to(fp_arr, logical_shape).reshape(target_nhwc))
            else:
                fp_view = np.ascontiguousarray(np.broadcast_to(fp_arr.reshape(-1), (n_elem,)).reshape(target_nhwc))
            c_dt = ref_dtype
            qmin, qmax = c_dt.qmin_qmax
            if c_dt == DType.UINT8:
                f_lo = min(0.0, float(np.min(fp_view))) if fp_view.size else 0.0
                f_hi = max(0.0, float(np.max(fp_view))) if fp_view.size else 0.0
                c_scale = max((f_hi - f_lo) / 255.0, 1e-6)
                c_zp = int(np.clip(round(-f_lo / c_scale), 0, 255))
            else:
                max_abs = float(np.max(np.abs(fp_view))) if fp_view.size else 0.0
                c_scale = max(max_abs / 127.0, 1e-6)
                c_zp = 0
            q_use = np.clip(np.rint(fp_view / c_scale) + c_zp, qmin, qmax).astype(_np_dtype_for(c_dt))

        c_scheme = QuantScheme.PER_TENSOR_SYM if (c_dt == DType.INT8 and c_zp == 0) else QuantScheme.PER_TENSOR_AFFINE
        t_anchor = tensors[primary_in_name]
        k_anchor = t_anchor.shape_nhwc[2]
        eff_b = (q_use.reshape(n_elem).astype(np.int32) - int(c_zp)).astype(np.int32)
        mult_1, rsh_1 = quantize_multiplier(np.ones((n_elem,), dtype=np.float64))
        qmin_c, qmax_c = c_dt.qmin_qmax

        flat_const_name = f"{const_name}__const1d_{len(tensors)}"
        need_reshape = target_nhwc[:2] != (1, 1)
        out_1d_name = flat_const_name if need_reshape else f"{const_name}__const_{len(tensors)}"
        t_1d = TensorIR(
            name            = out_1d_name,
            shape_nhwc      = (1, 1, n_elem),
            dtype           = c_dt,
            quant_scheme    = c_scheme,
            scale           = np.array(c_scale, dtype=np.float32),
            zero_point      = c_zp,
            orig_nchw_shape = orig_nchw_shape if not need_reshape else None,
            logical_shape   = (1, n_elem) if need_reshape else (logical_shape or target_nhwc),
        )
        tensors[out_1d_name] = t_1d
        layers.append(LayerIR(
            name               = f"const_load_{len(layers)}",
            op_type            = OpType.GEMM,
            inputs             = [t_anchor.name],
            output             = out_1d_name,
            in_dtype           = t_anchor.dtype,
            w_dtype            = DType.INT8,
            out_dtype          = c_dt,
            quant_scheme       = c_scheme,
            in_h               = 1,
            in_w               = 1,
            in_c               = k_anchor,
            out_h              = 1,
            out_w              = 1,
            out_c              = n_elem,
            in_zp              = int(t_anchor.zero_point),
            out_zp             = c_zp,
            clamp_min          = qmin_c,
            clamp_max          = qmax_c,
            weights_nhwc_i8    = np.zeros((n_elem, k_anchor), dtype=np.int8),
            w_zp_s8            = np.zeros((n_elem,), dtype=np.int8),
            w_zp_raw           = np.zeros((n_elem,), dtype=np.uint8),
            raw_bias_i32       = eff_b,
            effective_bias_i32 = eff_b,
            mult_i32           = mult_1,
            rshift_u8          = rsh_1,
            in1_scale          = float(t_anchor.scale.reshape(-1)[0]),
            out_scale          = c_scale,
        ))
        if not need_reshape:
            const_tensor_cache[cache_key] = t_1d
            return t_1d

        shaped_name = f"{const_name}__const_{len(tensors)}"
        t_shaped = TensorIR(
            name            = shaped_name,
            shape_nhwc      = target_nhwc,
            dtype           = c_dt,
            quant_scheme    = c_scheme,
            scale           = np.array(c_scale, dtype=np.float32),
            zero_point      = c_zp,
            orig_nchw_shape = orig_nchw_shape,
            logical_shape   = logical_shape or target_nhwc,
        )
        tensors[shaped_name] = t_shaped
        layers.append(LayerIR(
            name         = f"const_view_{len(layers)}",
            op_type      = OpType.FLATTEN_RESHAPE,
            inputs       = [out_1d_name],
            output       = shaped_name,
            in_dtype     = c_dt,
            out_dtype    = c_dt,
            quant_scheme = c_scheme,
            in_h         = 1,
            in_w         = 1,
            in_c         = n_elem,
            out_h        = target_nhwc[0],
            out_w        = target_nhwc[1],
            out_c        = target_nhwc[2],
            in_zp        = c_zp,
            out_zp       = c_zp,
            in1_scale    = c_scale,
            out_scale    = c_scale,
        ))
        const_tensor_cache[cache_key] = t_shaped
        return t_shaped

    def _materialize_nchw_flat_for_group_gemm(t_src: TensorIR, k_in: int) -> TensorIR:
        """Reorder an NCHW-flattened `[1, 1, C*H*W]` activation (stored as `[H, W, C]`) to `[C, H*W]` for `GROUP_QUANT`."""
        assert t_src.orig_nchw_shape is not None
        _, orig_c, orig_h, orig_w = t_src.orig_nchw_shape
        hw_len = orig_h * orig_w
        in_sc = float(t_src.scale.reshape(-1)[0])
        in_zp = int(t_src.zero_point)

        v_hw_c = f"{t_src.name}__nchw_hwc_{len(tensors)}"
        tensors[v_hw_c] = TensorIR(
            name          = v_hw_c,
            shape_nhwc    = (1, hw_len, orig_c),
            dtype         = t_src.dtype,
            quant_scheme  = t_src.quant_scheme,
            scale         = t_src.scale.copy(),
            zero_point    = in_zp,
            logical_shape = (1, hw_len, orig_c),
        )
        layers.append(LayerIR(
            name         = f"grp_gemm_view_hwc_{len(layers)}",
            op_type      = OpType.FLATTEN_RESHAPE,
            inputs       = [t_src.name],
            output       = v_hw_c,
            in_dtype     = t_src.dtype,
            out_dtype    = t_src.dtype,
            quant_scheme = t_src.quant_scheme,
            in_h         = t_src.shape_nhwc[0],
            in_w         = t_src.shape_nhwc[1],
            in_c         = t_src.shape_nhwc[2],
            out_h        = 1,
            out_w        = hw_len,
            out_c        = orig_c,
            in_zp        = in_zp,
            out_zp       = in_zp,
            in1_scale    = in_sc,
            out_scale    = in_sc,
        ))

        v_c_hw = f"{t_src.name}__nchw_chw_{len(tensors)}"
        tensors[v_c_hw] = TensorIR(
            name          = v_c_hw,
            shape_nhwc    = (1, orig_c, hw_len),
            dtype         = t_src.dtype,
            quant_scheme  = t_src.quant_scheme,
            scale         = t_src.scale.copy(),
            zero_point    = in_zp,
            logical_shape = (1, orig_c, hw_len),
        )
        layers.append(LayerIR(
            name            = f"grp_gemm_hwc_to_chw_{len(layers)}",
            op_type         = OpType.TRANSPOSE_2D,
            inputs          = [v_hw_c],
            output          = v_c_hw,
            in_dtype        = t_src.dtype,
            out_dtype       = t_src.dtype,
            quant_scheme    = t_src.quant_scheme,
            in_h            = 1,
            in_w            = hw_len,
            in_c            = orig_c,
            out_h           = 1,
            out_w           = orig_c,
            out_c           = hw_len,
            in_zp           = in_zp,
            out_zp          = in_zp,
            transpose_subop = TRANSPOSE_SUBOP_MAT2D,
            batch_count     = 1,
            in1_scale       = in_sc,
            out_scale       = in_sc,
        ))

        v_flat = f"{t_src.name}__nchw_flat_{len(tensors)}"
        t_flat_nchw = TensorIR(
            name          = v_flat,
            shape_nhwc    = (1, 1, k_in),
            dtype         = t_src.dtype,
            quant_scheme  = t_src.quant_scheme,
            scale         = t_src.scale.copy(),
            zero_point    = in_zp,
            logical_shape = (1, k_in),
        )
        tensors[v_flat] = t_flat_nchw
        layers.append(LayerIR(
            name         = f"grp_gemm_flat_chw_{len(layers)}",
            op_type      = OpType.FLATTEN_RESHAPE,
            inputs       = [v_c_hw],
            output       = v_flat,
            in_dtype     = t_src.dtype,
            out_dtype    = t_src.dtype,
            quant_scheme = t_src.quant_scheme,
            in_h         = 1,
            in_w         = orig_c,
            in_c         = hw_len,
            out_h        = 1,
            out_w        = 1,
            out_c        = k_in,
            in_zp        = in_zp,
            out_zp       = in_zp,
            in1_scale    = in_sc,
            out_scale    = in_sc,
        ))
        return t_flat_nchw

    for node in nodes:
        if id(node) in consumed_nodes or not node.output or any(o in graph_out_names for o in node.output if o):
            continue
        if node.output[0] and _is_const_expr(node.output[0]):
            consumed_nodes.add(id(node))

    # Subgraph Pattern Matching Helpers (Decomposed GELU, LayerNorm & RMSNorm) ---------------------

    def _canonical_val(tname: str) -> str:
        cur = tname
        while cur in producer:
            p = producer[cur]
            if p.op_type in ("DequantizeLinear", "QuantizeLinear", "Identity", "Dropout"):
                if cur in alias_to_ir:
                    return alias_to_ir[cur]
                cur = p.input[0]
            else:
                break
        return alias_to_ir.get(cur, cur)

    def _strip_qdq_back(tname: str) -> tuple[str, list[onnx.NodeProto]]:
        cur = tname
        bridges: list[onnx.NodeProto] = []
        while cur in producer and cur not in alias_to_ir:
            p = producer[cur]
            if p.op_type in ("DequantizeLinear", "QuantizeLinear", "Identity"):
                bridges.append(p)
                cur = p.input[0]
            else:
                break
        return cur, bridges

    def _get_logical_consumers(raw_out: str) -> tuple[list[onnx.NodeProto], list[onnx.NodeProto]] | None:
        """Follow Q/DQ/Identity bridges from `raw_out` and return `(unique_compute_consumers, bridge_nodes)`."""
        if raw_out in graph_out_names:
            return None
        comp_list: list[onnx.NodeProto] = []
        comp_ids: set[int] = set()
        bridges: list[onnx.NodeProto] = []
        bridge_ids: set[int] = set()
        stack = [raw_out]
        seen_t: set[str] = set()
        while stack:
            t = stack.pop()
            if t in seen_t:
                continue
            seen_t.add(t)
            if t != raw_out and t in graph_out_names:
                return None
            for cn in consumers.get(t, []):
                if cn.op_type in ("QuantizeLinear", "DequantizeLinear", "Identity"):
                    if id(cn) not in bridge_ids:
                        bridge_ids.add(id(cn))
                        bridges.append(cn)
                    for o in cn.output:
                        if o:
                            if o in graph_out_names:
                                return None
                            stack.append(o)
                else:
                    if id(cn) not in comp_ids:
                        comp_ids.add(id(cn))
                        comp_list.append(cn)
        return comp_list, bridges

    def _reduce_mean_is_last_axis(rm_node: onnx.NodeProto, rank: int) -> bool:
        if rm_node.op_type != "ReduceMean":
            return False
        if int(_get_attr(rm_node, "keepdims", 1)) != 1:
            return False
        if len(rm_node.input) > 1 and rm_node.input[1] and rm_node.input[1] in consts:
            axes_rm = [int(v) for v in consts[rm_node.input[1]].reshape(-1)]
        else:
            axes_attr = _get_attr(rm_node, "axes", None)
            if axes_attr is None:
                return False
            axes_rm = [int(v) for v in axes_attr]
        if len(axes_rm) != 1:
            return False
        ax = axes_rm[0] + rank if axes_rm[0] < 0 else axes_rm[0]
        return ax == (rank - 1)

    def _scalar_const_val(tname: str) -> float | None:
        if not _is_const_expr(tname):
            return None
        arr = _peek_const_fp(tname)
        if arr.size != 1:
            return None
        return float(arr.reshape(-1)[0])

    # Pre-scan decomposed `Erf`-GELU and `Tanh`-approx GELU subgraphs anchored at `Erf` / `Tanh`.
    gelu_subgraphs_by_entry: dict[int, tuple[str, onnx.NodeProto, set[int]]] = {}

    def _match_gelu_tail(
        gate_node: onnx.NodeProto,
        x_canon: str,
        init_compute: list[onnx.NodeProto],
    ) -> tuple[onnx.NodeProto, set[int]] | None:
        res1 = _get_logical_consumers(gate_node.output[0])
        if res1 is None or len(res1[0]) != 1 or res1[0][0].op_type != "Add":
            return None
        add1_node = res1[0][0]
        other_a1 = add1_node.input[1] if _canonical_val(add1_node.input[0]) == _canonical_val(gate_node.output[0]) else add1_node.input[0]
        c_one = _scalar_const_val(other_a1)
        if c_one is None or not math.isclose(c_one, 1.0, rel_tol=1e-2, abs_tol=1e-2):
            return None

        res2 = _get_logical_consumers(add1_node.output[0])
        if res2 is None or len(res2[0]) != 1 or res2[0][0].op_type != "Mul":
            return None
        mul1_node = res2[0][0]
        add1_canon = _canonical_val(add1_node.output[0])
        other_m1 = mul1_node.input[1] if _canonical_val(mul1_node.input[0]) == add1_canon else mul1_node.input[0]

        comp_nodes = list(init_compute) + [gate_node, add1_node, mul1_node]
        tail_node: onnx.NodeProto | None = None

        if _canonical_val(other_m1) == x_canon:
            # `(x * (1 + erf)) * 0.5`
            res3 = _get_logical_consumers(mul1_node.output[0])
            if res3 is None or len(res3[0]) != 1 or res3[0][0].op_type != "Mul":
                return None
            mul2_node = res3[0][0]
            m1_canon = _canonical_val(mul1_node.output[0])
            other_m2 = mul2_node.input[1] if _canonical_val(mul2_node.input[0]) == m1_canon else mul2_node.input[0]
            c_half = _scalar_const_val(other_m2)
            if c_half is None or not math.isclose(c_half, 0.5, rel_tol=1e-2, abs_tol=1e-2):
                return None
            comp_nodes.append(mul2_node)
            tail_node = mul2_node
        else:
            c_half_m1 = _scalar_const_val(other_m1)
            if c_half_m1 is not None and math.isclose(c_half_m1, 0.5, rel_tol=1e-2, abs_tol=1e-2):
                # `x * (0.5 * (1 + erf))`
                res3 = _get_logical_consumers(mul1_node.output[0])
                if res3 is None or len(res3[0]) != 1 or res3[0][0].op_type != "Mul":
                    return None
                mul2_node = res3[0][0]
                m1_canon = _canonical_val(mul1_node.output[0])
                other_m2 = mul2_node.input[1] if _canonical_val(mul2_node.input[0]) == m1_canon else mul2_node.input[0]
                if _canonical_val(other_m2) != x_canon:
                    return None
                comp_nodes.append(mul2_node)
                tail_node = mul2_node
            else:
                # `(0.5 * x) * (1 + erf)`
                h_src, _ = _strip_qdq_back(other_m1)
                h_node = producer.get(h_src)
                if h_node is None or h_node.op_type != "Mul":
                    return None
                if _canonical_val(h_node.input[0]) == x_canon:
                    c_h = _scalar_const_val(h_node.input[1])
                elif _canonical_val(h_node.input[1]) == x_canon:
                    c_h = _scalar_const_val(h_node.input[0])
                else:
                    return None
                if c_h is None or not math.isclose(c_h, 0.5, rel_tol=1e-2, abs_tol=1e-2):
                    return None
                comp_nodes.append(h_node)
                tail_node = mul1_node

        assert tail_node is not None
        tail_cons = consumers.get(tail_node.output[0], [])
        if not any(c.op_type == "QuantizeLinear" for c in tail_cons):
            return None

        comp_id_set = {id(n) for n in comp_nodes}
        all_id_set = set(comp_id_set)
        for cn in comp_nodes:
            if id(cn) == id(tail_node):
                continue
            lres = _get_logical_consumers(cn.output[0])
            if lres is None:
                return None
            c_users, b_nodes = lres
            if not all(id(u) in comp_id_set for u in c_users):
                return None
            for bn in b_nodes:
                all_id_set.add(id(bn))
        return tail_node, all_id_set

    for cand_g in nodes:
        if id(cand_g) in consumed_nodes:
            continue
        if cand_g.op_type == "Erf":
            s_t, _ = _strip_qdq_back(cand_g.input[0])
            sc_node = producer.get(s_t)
            if sc_node is None or sc_node.op_type not in ("Div", "Mul"):
                continue
            x_in_t: str | None = None
            if sc_node.op_type == "Div":
                d_v = _scalar_const_val(sc_node.input[1])
                if d_v is not None and math.isclose(d_v, math.sqrt(2.0), rel_tol=1e-2, abs_tol=1e-2):
                    x_in_t = sc_node.input[0]
            else:
                v0, v1 = _scalar_const_val(sc_node.input[0]), _scalar_const_val(sc_node.input[1])
                inv_sq2 = 1.0 / math.sqrt(2.0)
                if v1 is not None and math.isclose(v1, inv_sq2, rel_tol=1e-2, abs_tol=1e-2):
                    x_in_t = sc_node.input[0]
                elif v0 is not None and math.isclose(v0, inv_sq2, rel_tol=1e-2, abs_tol=1e-2):
                    x_in_t = sc_node.input[1]
            if x_in_t is None:
                continue
            x_can = _canonical_val(x_in_t)
            m_tail = _match_gelu_tail(cand_g, x_can, [sc_node])
            if m_tail is not None:
                tail_n, sub_ids = m_tail
                first_n = next(n for n in nodes if id(n) in sub_ids)
                gelu_subgraphs_by_entry[id(first_n)] = (x_in_t, tail_n, sub_ids)

        elif cand_g.op_type == "Tanh":
            # Match `0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))`
            m_t, _ = _strip_qdq_back(cand_g.input[0])
            k_mul = producer.get(m_t)
            if k_mul is None or k_mul.op_type != "Mul":
                continue
            k_const = math.sqrt(2.0 / math.pi)
            kv0, kv1 = _scalar_const_val(k_mul.input[0]), _scalar_const_val(k_mul.input[1])
            if kv1 is not None and math.isclose(kv1, k_const, rel_tol=2e-2, abs_tol=2e-2):
                inner_add_t = k_mul.input[0]
            elif kv0 is not None and math.isclose(kv0, k_const, rel_tol=2e-2, abs_tol=2e-2):
                inner_add_t = k_mul.input[1]
            else:
                continue
            ia_t, _ = _strip_qdq_back(inner_add_t)
            ia_node = producer.get(ia_t)
            if ia_node is None or ia_node.op_type != "Add":
                continue
            # Identify `x` and `0.044715 * x^3` branches of `ia_node`:
            matched_cubic: tuple[str, list[onnx.NodeProto]] | None = None
            for b_x, b_cub in ((ia_node.input[0], ia_node.input[1]), (ia_node.input[1], ia_node.input[0])):
                cm_t, _ = _strip_qdq_back(b_cub)
                cm_node = producer.get(cm_t)
                if cm_node is None or cm_node.op_type != "Mul":
                    continue
                cv0, cv1 = _scalar_const_val(cm_node.input[0]), _scalar_const_val(cm_node.input[1])
                if cv1 is not None and math.isclose(cv1, 0.044715, rel_tol=5e-2, abs_tol=5e-3):
                    pow_t = cm_node.input[0]
                elif cv0 is not None and math.isclose(cv0, 0.044715, rel_tol=5e-2, abs_tol=5e-3):
                    pow_t = cm_node.input[1]
                else:
                    continue
                p_t, _ = _strip_qdq_back(pow_t)
                p_node = producer.get(p_t)
                if p_node is None:
                    continue
                x_can_c = _canonical_val(b_x)
                if p_node.op_type == "Pow":
                    pv = _scalar_const_val(p_node.input[1])
                    if pv is not None and math.isclose(pv, 3.0, rel_tol=1e-3) and _canonical_val(p_node.input[0]) == x_can_c:
                        matched_cubic = (b_x, [p_node, cm_node, ia_node, k_mul])
                        break
                elif p_node.op_type == "Mul":
                    # `Mul(Mul(x, x), x)`
                    for m_sq, m_x in ((p_node.input[0], p_node.input[1]), (p_node.input[1], p_node.input[0])):
                        if _canonical_val(m_x) != x_can_c:
                            continue
                        sq_t, _ = _strip_qdq_back(m_sq)
                        sq_n = producer.get(sq_t)
                        if sq_n is not None and sq_n.op_type == "Mul" and _canonical_val(sq_n.input[0]) == x_can_c and _canonical_val(sq_n.input[1]) == x_can_c:
                            matched_cubic = (b_x, [sq_n, p_node, cm_node, ia_node, k_mul])
                            break
                    if matched_cubic is not None:
                        break
            if matched_cubic is None:
                continue
            x_in_t, init_c = matched_cubic
            m_tail = _match_gelu_tail(cand_g, _canonical_val(x_in_t), init_c)
            if m_tail is not None:
                tail_n, sub_ids = m_tail
                first_n = next(n for n in nodes if id(n) in sub_ids)
                gelu_subgraphs_by_entry[id(first_n)] = (x_in_t, tail_n, sub_ids)

    def _eval_unary_subgraph_lut(
        t_src: TensorIR,
        tail_node: onnx.NodeProto,
        sub_ids: set[int],
        out_dtype: DType,
        out_scale: float,
        out_zp: int,
        clamp_min: int,
        clamp_max: int,
    ) -> bytes:
        """Simulate a matched unary QDQ subgraph in IEEE-754 float32 over all 256 byte values."""
        raw = np.arange(256, dtype=np.uint8)
        q_in = raw.astype(np.float32) if t_src.dtype == DType.UINT8 else raw.view(np.int8).astype(np.float32)
        x_fp = ((q_in - np.float32(t_src.zero_point)) * np.float32(t_src.scale.reshape(-1)[0])).astype(np.float32)

        sub_nodes = [n for n in nodes if id(n) in sub_ids]
        val_env: dict[str, np.ndarray] = {}
        for t_alias, ir_target in alias_to_ir.items():
            if ir_target == t_src.name:
                if t_alias == t_src.onnx_q_name and t_src.onnx_q_name != t_src.onnx_dq_name:
                    val_env[t_alias] = q_in.copy()
                else:
                    val_env[t_alias] = x_fp.copy()
        val_env[t_src.name] = x_fp.copy()

        def _get_vec(inp_name: str) -> np.ndarray:
            if inp_name in val_env:
                return val_env[inp_name]
            if alias_to_ir.get(inp_name) == t_src.name:
                return x_fp
            return np.float32(_eval_const_fp(inp_name).reshape(-1)[0])

        erf_f32 = np.vectorize(math.erf, otypes=[np.float32])
        for sn in sub_nodes:
            sop = sn.op_type
            sout = sn.output[0]
            if sop == "QuantizeLinear":
                sc_a, zp_a, dt_a = _get_qparams(sn.input[1], sn.input[2] if len(sn.input) > 2 else None, sout)
                sc_v = np.float32(sc_a.reshape(-1)[0])
                zp_v = np.float32(_scalar_zp(zp_a, sout))
                q0, q1 = dt_a.qmin_qmax
                val_env[sout] = np.clip(np.rint(_get_vec(sn.input[0]) / sc_v) + zp_v, q0, q1).astype(np.float32)
            elif sop == "DequantizeLinear":
                sc_a, zp_a, _ = _get_qparams(sn.input[1], sn.input[2] if len(sn.input) > 2 else None, sn.input[0])
                sc_v = np.float32(sc_a.reshape(-1)[0])
                zp_v = np.float32(_scalar_zp(zp_a, sout))
                q_vec = val_env.get(sn.input[0], q_in)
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

        y_fp = val_env[tail_node.output[0]]
        q_out = np.clip(np.rint(y_fp / np.float32(out_scale)) + int(out_zp), clamp_min, clamp_max).astype(np.int32)
        return (q_out & 0xFF).astype(np.uint8).tobytes()

    def _try_match_decomposed_layernorm(
        mean1_node: onnx.NodeProto,
        t_src: TensorIR,
    ) -> tuple[float, np.ndarray | None, np.ndarray | None, str, set[int]] | None:
        """Match `ReduceMean(-1) -> Sub -> Pow(2)/Mul -> ReduceMean(-1) -> Add(eps) -> Sqrt -> Div [-> Mul(gamma)] [-> Add(beta)]`."""
        in_log = t_src.logical_shape or (t_src.orig_nchw_shape if t_src.orig_nchw_shape else t_src.shape_nhwc)
        if t_src.orig_nchw_shape is not None and (t_src.shape_nhwc[0] * t_src.shape_nhwc[1]) > 1:
            return None
        rank = len(in_log)
        ch = t_src.shape_nhwc[2]
        if not _reduce_mean_is_last_axis(mean1_node, rank):
            return None

        r_m1 = _get_logical_consumers(mean1_node.output[0])
        if r_m1 is None or len(r_m1[0]) != 1 or r_m1[0][0].op_type != "Sub":
            return None
        sub_node = r_m1[0][0]
        if _canonical_val(sub_node.input[0]) != t_src.name or _canonical_val(sub_node.input[1]) != _canonical_val(mean1_node.output[0]):
            return None

        diff_canon = _canonical_val(sub_node.output[0])
        r_diff = _get_logical_consumers(sub_node.output[0])
        if r_diff is None or len(r_diff[0]) != 2:
            return None

        sq_node: onnx.NodeProto | None = None
        norm_node: onnx.NodeProto | None = None
        for cn in r_diff[0]:
            if cn.op_type == "Pow":
                pv = _scalar_const_val(cn.input[1])
                if pv is not None and math.isclose(pv, 2.0, rel_tol=1e-4):
                    sq_node = cn
            elif cn.op_type == "Mul" and _canonical_val(cn.input[0]) == diff_canon and _canonical_val(cn.input[1]) == diff_canon:
                sq_node = cn
            elif cn.op_type in ("Div", "Mul"):
                norm_node = cn
        if sq_node is None or norm_node is None:
            return None

        r_sq = _get_logical_consumers(sq_node.output[0])
        if r_sq is None or len(r_sq[0]) != 1 or not _reduce_mean_is_last_axis(r_sq[0][0], rank):
            return None
        mean2_node = r_sq[0][0]

        r_m2 = _get_logical_consumers(mean2_node.output[0])
        if r_m2 is None or len(r_m2[0]) != 1:
            return None
        eps_val = 1e-5
        comp_nodes: list[onnx.NodeProto] = [mean1_node, sub_node, sq_node, mean2_node]

        cur_after_var = r_m2[0][0]
        if cur_after_var.op_type == "Add":
            m2_can = _canonical_val(mean2_node.output[0])
            eps_inp = cur_after_var.input[1] if _canonical_val(cur_after_var.input[0]) == m2_can else cur_after_var.input[0]
            ev = _scalar_const_val(eps_inp)
            if ev is None or ev < 0.0 or ev > 1.0:
                return None
            eps_val = ev
            comp_nodes.append(cur_after_var)
            r_add = _get_logical_consumers(cur_after_var.output[0])
            if r_add is None or len(r_add[0]) != 1:
                return None
            std_stage = r_add[0][0]
        else:
            eps_val = 0.0
            std_stage = cur_after_var

        if std_stage.op_type == "Sqrt" or (
            std_stage.op_type == "Pow" and (_scalar_const_val(std_stage.input[1]) or 0.0) == 0.5
        ):
            comp_nodes.append(std_stage)
            r_std = _get_logical_consumers(std_stage.output[0])
            if r_std is None or len(r_std[0]) != 1:
                return None
            if id(r_std[0][0]) == id(norm_node) and norm_node.op_type == "Div":
                if _canonical_val(norm_node.input[0]) != diff_canon:
                    return None
                comp_nodes.append(norm_node)
            elif r_std[0][0].op_type in ("Reciprocal", "Div") and norm_node.op_type == "Mul":
                rec_n = r_std[0][0]
                if rec_n.op_type == "Div":
                    one_v = _scalar_const_val(rec_n.input[0])
                    if one_v is None or not math.isclose(one_v, 1.0, rel_tol=1e-4):
                        return None
                r_rec = _get_logical_consumers(rec_n.output[0])
                if r_rec is None or len(r_rec[0]) != 1 or id(r_rec[0][0]) != id(norm_node):
                    return None
                comp_nodes.extend([rec_n, norm_node])
            else:
                return None
        elif std_stage.op_type == "Pow" and math.isclose(_scalar_const_val(std_stage.input[1]) or 0.0, -0.5, rel_tol=1e-4):
            r_rsq = _get_logical_consumers(std_stage.output[0])
            if r_rsq is None or len(r_rsq[0]) != 1 or id(r_rsq[0][0]) != id(norm_node) or norm_node.op_type != "Mul":
                return None
            comp_nodes.extend([std_stage, norm_node])
        else:
            return None

        tail_node = norm_node
        gamma_name: str | None = None
        beta_name: str | None = None

        r_post1 = _get_logical_consumers(tail_node.output[0])
        if r_post1 is not None and len(r_post1[0]) == 1 and r_post1[0][0].op_type == "Mul":
            cand_mg = r_post1[0][0]
            t_can = _canonical_val(tail_node.output[0])
            g_inp = cand_mg.input[1] if _canonical_val(cand_mg.input[0]) == t_can else cand_mg.input[0]
            if _is_channel_affine_const(g_inp, ch):
                gamma_name = g_inp
                comp_nodes.append(cand_mg)
                tail_node = cand_mg

        r_post2 = _get_logical_consumers(tail_node.output[0])
        if r_post2 is not None and len(r_post2[0]) == 1 and r_post2[0][0].op_type == "Add":
            cand_ab = r_post2[0][0]
            t_can = _canonical_val(tail_node.output[0])
            b_inp = cand_ab.input[1] if _canonical_val(cand_ab.input[0]) == t_can else cand_ab.input[0]
            if _is_channel_affine_const(b_inp, ch) and any(
                c.op_type in ("QuantizeLinear", "Relu", "Clip", *_NONLINEAR_OPS) for c in consumers.get(cand_ab.output[0], [])
            ):
                beta_name = b_inp
                comp_nodes.append(cand_ab)
                tail_node = cand_ab

        if not any(c.op_type in ("QuantizeLinear", "Relu", "Clip", *_NONLINEAR_OPS) for c in consumers.get(tail_node.output[0], [])):
            return None

        comp_ids = {id(n) for n in comp_nodes}
        all_ids = set(comp_ids)
        for cn in comp_nodes:
            if id(cn) == id(tail_node):
                continue
            lr = _get_logical_consumers(cn.output[0])
            if lr is None or not all(id(u) in comp_ids for u in lr[0]):
                return None
            for bn in lr[1]:
                all_ids.add(id(bn))

        gamma_arr = _eval_const_fp(gamma_name) if gamma_name is not None else None
        beta_arr = _eval_const_fp(beta_name) if beta_name is not None else None
        return eps_val, gamma_arr, beta_arr, tail_node.output[0], all_ids

    def _try_match_decomposed_rmsnorm(
        sq_node: onnx.NodeProto,
        t_src: TensorIR,
    ) -> tuple[float, np.ndarray | None, str, set[int]] | None:
        """Match `Pow(x, 2)/Mul(x, x) -> ReduceMean(-1) [-> Add(eps)] -> Sqrt/Pow(-0.5) -> Div/Mul [-> Mul(gamma)]`."""
        in_log = t_src.logical_shape or (t_src.orig_nchw_shape if t_src.orig_nchw_shape else t_src.shape_nhwc)
        if t_src.orig_nchw_shape is not None and (t_src.shape_nhwc[0] * t_src.shape_nhwc[1]) > 1:
            return None
        rank = len(in_log)
        ch = t_src.shape_nhwc[2]

        if sq_node.op_type == "Pow":
            pv = _scalar_const_val(sq_node.input[1])
            if pv is None or not math.isclose(pv, 2.0, rel_tol=1e-4) or _canonical_val(sq_node.input[0]) != t_src.name:
                return None
        elif sq_node.op_type == "Mul":
            if _canonical_val(sq_node.input[0]) != t_src.name or _canonical_val(sq_node.input[1]) != t_src.name:
                return None
        else:
            return None

        r_sq = _get_logical_consumers(sq_node.output[0])
        if r_sq is None or len(r_sq[0]) != 1 or not _reduce_mean_is_last_axis(r_sq[0][0], rank):
            return None
        mean_node = r_sq[0][0]

        r_m = _get_logical_consumers(mean_node.output[0])
        if r_m is None or len(r_m[0]) != 1:
            return None

        comp_nodes: list[onnx.NodeProto] = [sq_node, mean_node]
        eps_val = 1e-5
        cur_after_m = r_m[0][0]
        if cur_after_m.op_type == "Add":
            m_can = _canonical_val(mean_node.output[0])
            eps_inp = cur_after_m.input[1] if _canonical_val(cur_after_m.input[0]) == m_can else cur_after_m.input[0]
            ev = _scalar_const_val(eps_inp)
            if ev is None or ev < 0.0 or ev > 1.0:
                return None
            eps_val = ev
            comp_nodes.append(cur_after_m)
            r_add = _get_logical_consumers(cur_after_m.output[0])
            if r_add is None or len(r_add[0]) != 1:
                return None
            rms_stage = r_add[0][0]
        else:
            eps_val = 0.0
            rms_stage = cur_after_m

        norm_node: onnx.NodeProto | None = None
        if rms_stage.op_type == "Sqrt" or (
            rms_stage.op_type == "Pow" and (_scalar_const_val(rms_stage.input[1]) or 0.0) == 0.5
        ):
            comp_nodes.append(rms_stage)
            r_rms = _get_logical_consumers(rms_stage.output[0])
            if r_rms is None or len(r_rms[0]) != 1:
                return None
            cand_n = r_rms[0][0]
            if cand_n.op_type == "Div" and _canonical_val(cand_n.input[0]) == t_src.name:
                norm_node = cand_n
                comp_nodes.append(norm_node)
            elif cand_n.op_type in ("Reciprocal", "Div"):
                if cand_n.op_type == "Div":
                    one_v = _scalar_const_val(cand_n.input[0])
                    if one_v is None or not math.isclose(one_v, 1.0, rel_tol=1e-4):
                        return None
                r_rec = _get_logical_consumers(cand_n.output[0])
                if r_rec is None or len(r_rec[0]) != 1 or r_rec[0][0].op_type != "Mul":
                    return None
                mul_n = r_rec[0][0]
                rec_can = _canonical_val(cand_n.output[0])
                other_x = mul_n.input[1] if _canonical_val(mul_n.input[0]) == rec_can else mul_n.input[0]
                if _canonical_val(other_x) != t_src.name:
                    return None
                norm_node = mul_n
                comp_nodes.extend([cand_n, norm_node])
        elif rms_stage.op_type == "Pow" and math.isclose(_scalar_const_val(rms_stage.input[1]) or 0.0, -0.5, rel_tol=1e-4):
            r_rsq = _get_logical_consumers(rms_stage.output[0])
            if r_rsq is None or len(r_rsq[0]) != 1 or r_rsq[0][0].op_type != "Mul":
                return None
            mul_n = r_rsq[0][0]
            rsq_can = _canonical_val(rms_stage.output[0])
            other_x = mul_n.input[1] if _canonical_val(mul_n.input[0]) == rsq_can else mul_n.input[0]
            if _canonical_val(other_x) != t_src.name:
                return None
            norm_node = mul_n
            comp_nodes.extend([rms_stage, norm_node])

        if norm_node is None:
            return None

        tail_node = norm_node
        gamma_name: str | None = None
        r_post = _get_logical_consumers(tail_node.output[0])
        if r_post is not None and len(r_post[0]) == 1 and r_post[0][0].op_type == "Mul":
            cand_mg = r_post[0][0]
            t_can = _canonical_val(tail_node.output[0])
            g_inp = cand_mg.input[1] if _canonical_val(cand_mg.input[0]) == t_can else cand_mg.input[0]
            if _is_channel_affine_const(g_inp, ch):
                gamma_name = g_inp
                comp_nodes.append(cand_mg)
                tail_node = cand_mg

        if not any(c.op_type in ("QuantizeLinear", "Relu", "Clip", *_NONLINEAR_OPS) for c in consumers.get(tail_node.output[0], [])):
            return None

        comp_ids = {id(n) for n in comp_nodes}
        all_ids = set(comp_ids)
        for cn in comp_nodes:
            if id(cn) == id(tail_node):
                continue
            lr = _get_logical_consumers(cn.output[0])
            if lr is None or not all(id(u) in comp_ids for u in lr[0]):
                return None
            for bn in lr[1]:
                all_ids.add(id(bn))

        gamma_arr = _eval_const_fp(gamma_name) if gamma_name is not None else None
        return eps_val, gamma_arr, tail_node.output[0], all_ids

    def _emit_norm_layer(
        lname: str,
        is_rms: bool,
        t_src: TensorIR,
        eps_val: float,
        gamma_arr: np.ndarray | None,
        beta_arr: np.ndarray | None,
        raw_out_name: str,
    ) -> None:
        in_h, in_w, in_c = t_src.shape_nhwc
        in_sc = float(t_src.scale.reshape(-1)[0])
        in_zp = int(t_src.zero_point)
        in_log = t_src.logical_shape or (in_h, in_w, in_c)

        t_out, act_type, clip_fp, direct_nl = _consume_output_qdq_and_activation(
            raw_out_name,
            orig_nchw_hint     = t_src.orig_nchw_shape,
            fallback_nhwc      = t_src.shape_nhwc,
            logical_shape_hint = in_log,
        )
        out_sc = float(t_out.scale.reshape(-1)[0])
        out_zp = int(t_out.zero_point)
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

        layers.append(LayerIR(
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
        _emit_post_direct_lut_if_needed(t_out, direct_nl, t_src.orig_nchw_shape)

    folded_rhs_transpose: dict[str, str] = {}

    # Walk topological compute nodes.
    for node in nodes:
        if id(node) in consumed_nodes:
            continue

        op = node.op_type

        if id(node) in gelu_subgraphs_by_entry:
            x_in_name, tail_node, sub_ids = gelu_subgraphs_by_entry[id(node)]
            consumed_nodes.update(sub_ids)
            t_in = _ensure_row_major_tensor(tensors[alias_to_ir[x_in_name]])
            in_h, in_w, in_c = t_in.shape_nhwc
            in_sc = float(t_in.scale.reshape(-1)[0])
            in_zp = int(t_in.zero_point)
            t_out, act_type, clip_fp, _ = _consume_output_qdq_and_activation(
                tail_node.output[0],
                orig_nchw_hint     = t_in.orig_nchw_shape,
                fallback_nhwc      = t_in.shape_nhwc,
                logical_shape_hint = t_in.logical_shape,
            )
            out_sc = float(t_out.scale.reshape(-1)[0])
            out_zp = int(t_out.zero_point)
            cmin, cmax = _compute_clamp_bounds_for_dtype(t_out.dtype, act_type, out_sc, out_zp, clip_fp)
            lut = _eval_unary_subgraph_lut(t_in, tail_node, sub_ids, t_out.dtype, out_sc, out_zp, cmin, cmax)
            layers.append(LayerIR(
                name         = node.name or f"gelu_lut_{len(layers)}",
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
            continue

        if op in ("Conv", "QLinearConv"):
            consumed_nodes.add(id(node))
            t_in = tensors[alias_to_ir[node.input[0]]]
            in_h, in_w, in_c = t_in.shape_nhwc
            in_scale_f = float(t_in.scale.reshape(-1)[0])
            in_zp = int(t_in.zero_point)

            group = int(_get_attr(node, "group", 1))
            if group <= 0 or (in_c % group) != 0:
                raise ValueError(f"Invalid Conv group={group} for in_c={in_c} on '{node.name}'.")
            dilations = tuple(int(d) for d in _get_attr(node, "dilations", [1, 1]))
            dh, dw = dilations
            if not (1 <= dh <= 15 and 1 <= dw <= 15):
                raise ValueError(f"Conv dilations {dilations} out of supported range [1..15].")

            if op == "Conv":
                w_oihw, sc_oihw, zp_oihw, w_dtype, w_hint_bsz = _extract_weight_full(node.input[1])
                b_name = node.input[2] if len(node.input) > 2 and node.input[2] else None
            else:
                w_name = node.input[3]
                if w_name not in consts:
                    raise ValueError(f"QLinearConv '{node.name}' expects constant weight '{w_name}'.")
                w_oihw = np.asarray(consts[w_name])
                w_dtype = _dtype_from_np(w_oihw.dtype)
                w_scale_raw, w_zp_raw, _ = _get_qparams(node.input[4], node.input[5], w_name)
                b_sh = (w_oihw.shape[0], 1, 1, 1) if w_scale_raw.size == w_oihw.shape[0] else (1, 1, 1, 1)
                sc_oihw = np.broadcast_to(w_scale_raw.reshape(b_sh), w_oihw.shape).astype(np.float32)
                zp_oihw = np.broadcast_to(w_zp_raw.reshape(b_sh), w_oihw.shape)
                w_hint_bsz = 0
                b_name = node.input[8] if len(node.input) > 8 and node.input[8] else None

            out_c, w_ic, kh, kw = (int(d) for d in w_oihw.shape)
            if w_ic * group != in_c or (out_c % group) != 0:
                raise ValueError(
                    f"Conv channel/group mismatch: in_c={in_c}, out_c={out_c}, group={group}, w_ic={w_ic}."
                )

            strides_attr = _get_attr(node, "strides", [1, 1])
            sh, sw = int(strides_attr[0]), int(strides_attr[1])
            pads_attr = _get_attr(node, "pads", [0, 0, 0, 0])
            pad_t, pad_l, pad_b, pad_r = (int(p) for p in pads_attr)

            eff_kh = dh * (kh - 1) + 1
            eff_kw = dw * (kw - 1) + 1
            out_h = (in_h + pad_t + pad_b - eff_kh) // sh + 1
            out_w = (in_w + pad_l + pad_r - eff_kw) // sw + 1

            w_nhwc = np.ascontiguousarray(w_oihw.transpose(0, 2, 3, 1)).reshape(out_c, kh * kw * w_ic)
            sc_nhwc = np.ascontiguousarray(sc_oihw.transpose(0, 2, 3, 1)).reshape(out_c, kh * kw * w_ic)
            zp_nhwc = np.ascontiguousarray(zp_oihw.transpose(0, 2, 3, 1)).reshape(out_c, kh * kw * w_ic)

            if op == "Conv":
                t_out, act_type, clip_fp, direct_nl = _consume_output_qdq_and_activation(
                    node.output[0],
                    orig_nchw_hint = (1, out_c, out_h, out_w),
                    fallback_nhwc  = (out_h, out_w, out_c),
                )
            else:
                q_out = node.output[0]
                out_sc_arr, out_zp_arr, out_dt = _get_qparams(node.input[6], node.input[7], q_out)
                t_out = _register_q_output(
                    q_out, out_dt, float(out_sc_arr.reshape(-1)[0]),
                    _scalar_zp(out_zp_arr, q_out), (out_h, out_w, out_c), (1, out_c, out_h, out_w),
                )
                act_type, clip_fp, direct_nl = ActType.NONE, None, None

            out_scale_f = float(t_out.scale.reshape(-1)[0])
            out_zp = int(t_out.zero_point)
            clamp_min, clamp_max = _compute_clamp_bounds_for_dtype(t_out.dtype, act_type, out_scale_f, out_zp, clip_fp)

            grp_sz_conv = 0
            w_scales_ng: np.ndarray | None = None
            w_zp_ng: np.ndarray | None = None
            g_mult_u16: np.ndarray | None = None
            g_wzp_s8: np.ndarray | None = None
            bias_fp32_conv: np.ndarray | None = None

            if w_dtype in (DType.INT4, DType.UINT4):
                is_u4 = (w_dtype == DType.UINT4)
                grp_sz_conv, w_scales_ng, w_zp_ng = _resolve_nk_quant_params(
                    sc_nhwc, zp_nhwc, w_hint_bsz, node.name or "Conv"
                )
                bias_fp32_conv = _extract_bias_fp32(
                    b_name, out_c, in_scale_f, w_scales_ng if grp_sz_conv == 0 else None
                )
                w_bytes_i8 = np.ascontiguousarray(w_nhwc.astype(np.int8))
                raw_bias_i32 = np.zeros((out_c,), dtype=np.int32)
                if grp_sz_conv > 0:
                    q_scheme = QuantScheme.GROUP_SYM
                    c_out_g = out_c // group
                    eb_parts, mu_parts, rs_parts, gm_parts, gz_parts = [], [], [], [], []
                    for g_i in range(group):
                        sl = slice(g_i * c_out_g, (g_i + 1) * c_out_g)
                        eb_i, mu_i, rs_i, gm_i, gz_i = compute_group_quant_params(
                            weights_nk  = w_nhwc[sl],
                            in_scale    = in_scale_f,
                            in_zp       = in_zp,
                            in_dtype    = t_in.dtype,
                            w_scales_ng = w_scales_ng[sl],
                            out_scale   = out_scale_f,
                            group_size  = grp_sz_conv,
                            w_zp_ng     = w_zp_ng[sl],
                            bias_fp32   = bias_fp32_conv[sl] if bias_fp32_conv is not None else None,
                            is_uint4    = is_u4,
                            tile_k      = 16,
                        )
                        eb_parts.append(eb_i)
                        mu_parts.append(mu_i)
                        rs_parts.append(rs_i)
                        gm_parts.append(gm_i)
                        gz_parts.append(gz_i)
                    eff_bias_i32 = np.concatenate(eb_parts, axis=0)
                    mult_i32 = np.concatenate(mu_parts, axis=0)
                    rshift_u8 = np.concatenate(rs_parts, axis=0)
                    g_mult_u16 = np.concatenate(gm_parts, axis=0)
                    g_wzp_s8 = np.concatenate(gz_parts, axis=0)
                    w_zp_s8 = np.zeros((out_c,), dtype=np.int8)
                    w_zp_u8 = np.full((out_c,), 8 if is_u4 else 0, dtype=np.uint8)
                else:
                    eff_bias_i32, mult_i32, rshift_u8, w_zp_s8 = compute_w4_per_channel_params(
                        weights_nk = w_nhwc,
                        in_scale   = in_scale_f,
                        in_zp      = in_zp,
                        in_dtype   = t_in.dtype,
                        w_scales   = w_scales_ng,
                        out_scale  = out_scale_f,
                        w_zp_raw   = w_zp_ng,
                        bias_fp32  = bias_fp32_conv,
                        is_uint4   = is_u4,
                    )
                    w_zp_u8 = (w_zp_ng.astype(np.int16) & 0x0F).astype(np.uint8)
                    per_ch_4b = (np.unique(w_scales_ng).size > 1) or (np.unique(w_zp_s8).size > 1)
                    q_scheme = (
                        QuantScheme.PER_CHANNEL_SYM
                        if per_ch_4b
                        else (QuantScheme.PER_TENSOR_SYM if np.all(w_zp_s8 == 0) else QuantScheme.PER_TENSOR_AFFINE)
                    )
            else:
                if not (np.allclose(sc_nhwc, sc_nhwc[:, :1]) and np.all(zp_nhwc == zp_nhwc[:, :1])):
                    raise ValueError(f"Unsupported non-per-channel 8-bit Conv weight scale on '{node.name}'.")
                w_scale_1d = sc_nhwc[:, 0].astype(np.float32)
                w_zp_1d = zp_nhwc[:, 0]
                raw_bias_i32 = _extract_bias(b_name, in_scale_f, w_scale_1d, out_c)
                w_bytes_i8, w_zp_s8, w_zp_u8, eff_bias_i32, mult_i32, rshift_u8, q_scheme = _compute_linear_epilogue(
                    t_in.dtype, in_scale_f, in_zp, w_nhwc, w_dtype, w_scale_1d, w_zp_1d,
                    raw_bias_i32, out_c, out_scale_f,
                )

            ir_conv_op = (
                OpType.DEPTHWISE_CONV2D
                if (group > 1 and group == in_c and out_c == in_c and w_dtype in (DType.INT8, DType.UINT8))
                else OpType.CONV2D
            )
            layers.append(LayerIR(
                name               = node.name or f"conv_{len(layers)}",
                op_type            = ir_conv_op,
                inputs             = [t_in.name],
                output             = t_out.name,
                act_type           = act_type,
                in_dtype           = t_in.dtype,
                w_dtype            = w_dtype,
                out_dtype          = t_out.dtype,
                quant_scheme       = q_scheme,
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
                weights_nhwc_i8    = w_bytes_i8,
                w_zp_s8            = w_zp_s8,
                w_zp_raw           = w_zp_u8,
                raw_bias_i32       = raw_bias_i32,
                effective_bias_i32 = eff_bias_i32,
                mult_i32           = mult_i32,
                rshift_u8          = rshift_u8,
                in1_scale          = in_scale_f,
                out_scale          = out_scale_f,
                group_size         = grp_sz_conv,
                w_scales_ng        = w_scales_ng,
                w_zp_ng            = w_zp_ng,
                g_mult_u16         = g_mult_u16,
                g_wzp_s8           = g_wzp_s8,
                raw_bias_fp32      = bias_fp32_conv,
            ))
            _emit_post_direct_lut_if_needed(t_out, direct_nl, (1, out_c, out_h, out_w))

        elif op in ("ConvTranspose", "QLinearConvTranspose"):
            consumed_nodes.add(id(node))
            t_in = tensors[alias_to_ir[node.input[0]]]
            in_h, in_w, in_c = t_in.shape_nhwc
            in_scale_f = float(t_in.scale.reshape(-1)[0])
            in_zp = int(t_in.zero_point)

            group = int(_get_attr(node, "group", 1))
            if group <= 0 or (in_c % group) != 0:
                raise ValueError(f"Invalid ConvTranspose group={group} for in_c={in_c} on '{node.name}'.")
            dilations = tuple(int(d) for d in _get_attr(node, "dilations", [1, 1]))
            dh, dw = dilations
            if not (1 <= dh <= 15 and 1 <= dw <= 15):
                raise ValueError(f"ConvTranspose dilations {dilations} out of supported range [1..15].")

            if op == "ConvTranspose":
                w_iohw, sc_iohw, zp_iohw, w_dtype, w_hint_bsz = _extract_weight_full(node.input[1])
                b_name = node.input[2] if len(node.input) > 2 and node.input[2] else None
            else:
                w_name = node.input[3]
                if w_name not in consts:
                    raise ValueError(f"QLinearConvTranspose '{node.name}' expects constant weight '{w_name}'.")
                w_iohw = np.asarray(consts[w_name])
                w_dtype = _dtype_from_np(w_iohw.dtype)
                w_scale_raw, w_zp_raw, _ = _get_qparams(node.input[4], node.input[5], w_name)
                if w_scale_raw.size == w_iohw.shape[1]:
                    b_sh = (1, w_iohw.shape[1], 1, 1)
                elif w_scale_raw.size == w_iohw.shape[0]:
                    b_sh = (w_iohw.shape[0], 1, 1, 1)
                else:
                    b_sh = (1, 1, 1, 1)
                sc_iohw = np.broadcast_to(w_scale_raw.reshape(b_sh), w_iohw.shape).astype(np.float32)
                zp_iohw = np.broadcast_to(w_zp_raw.reshape(b_sh), w_iohw.shape)
                w_hint_bsz = 0
                b_name = node.input[8] if len(node.input) > 8 and node.input[8] else None

            # ONNX ConvTranspose weight shape is `[in_c, out_c // group, kh, kw]` (`IOHW`).
            w_in_c, w_oc_g, kh, kw = (int(d) for d in w_iohw.shape)
            if w_in_c != in_c:
                raise ValueError(
                    f"ConvTranspose channel mismatch: input in_c={in_c}, weight dim0={w_in_c}."
                )
            out_c = w_oc_g * group
            c_in_g = in_c // group

            strides_attr = _get_attr(node, "strides", [1, 1])
            sh, sw = int(strides_attr[0]), int(strides_attr[1])
            pads_attr = _get_attr(node, "pads", [0, 0, 0, 0])
            pad_t, pad_l, pad_b, pad_r = (int(p) for p in pads_attr)
            out_pad_attr = _get_attr(node, "output_padding", [0, 0])
            opad_h, opad_w = int(out_pad_attr[0]), int(out_pad_attr[1])
            out_shape_attr = _get_attr(node, "output_shape", None)

            eff_kh = dh * (kh - 1) + 1
            eff_kw = dw * (kw - 1) + 1
            if out_shape_attr is not None and len(out_shape_attr) >= 2:
                out_h, out_w = int(out_shape_attr[-2]), int(out_shape_attr[-1])
            else:
                out_h = sh * (in_h - 1) + opad_h + eff_kh - pad_t - pad_b
                out_w = sw * (in_w - 1) + opad_w + eff_kw - pad_l - pad_r

            # Reorder `[in_c, out_c // group, kh, kw]` -> `[out_c, kh * kw * c_in_g]` (`[group, oc_g, kh, kw, ic_g]`).
            w_nhwc = np.ascontiguousarray(
                w_iohw.reshape(group, c_in_g, w_oc_g, kh, kw).transpose(0, 2, 3, 4, 1)
            ).reshape(out_c, kh * kw * c_in_g)
            sc_nhwc = np.ascontiguousarray(
                sc_iohw.reshape(group, c_in_g, w_oc_g, kh, kw).transpose(0, 2, 3, 4, 1)
            ).reshape(out_c, kh * kw * c_in_g)
            zp_nhwc = np.ascontiguousarray(
                zp_iohw.reshape(group, c_in_g, w_oc_g, kh, kw).transpose(0, 2, 3, 4, 1)
            ).reshape(out_c, kh * kw * c_in_g)

            if op == "ConvTranspose":
                t_out, act_type, clip_fp, direct_nl = _consume_output_qdq_and_activation(
                    node.output[0],
                    orig_nchw_hint = (1, out_c, out_h, out_w),
                    fallback_nhwc  = (out_h, out_w, out_c),
                )
            else:
                q_out = node.output[0]
                out_sc_arr, out_zp_arr, out_dt = _get_qparams(node.input[6], node.input[7], q_out)
                t_out = _register_q_output(
                    q_out, out_dt, float(out_sc_arr.reshape(-1)[0]),
                    _scalar_zp(out_zp_arr, q_out), (out_h, out_w, out_c), (1, out_c, out_h, out_w),
                )
                act_type, clip_fp, direct_nl = ActType.NONE, None, None

            out_scale_f = float(t_out.scale.reshape(-1)[0])
            out_zp = int(t_out.zero_point)
            clamp_min, clamp_max = _compute_clamp_bounds_for_dtype(t_out.dtype, act_type, out_scale_f, out_zp, clip_fp)

            grp_sz_deconv = 0
            w_scales_dc: np.ndarray | None = None
            w_zp_dc: np.ndarray | None = None
            g_mult_dc: np.ndarray | None = None
            g_wzp_dc: np.ndarray | None = None
            bias_fp32_dc: np.ndarray | None = None

            if w_dtype in (DType.INT4, DType.UINT4):
                is_u4 = (w_dtype == DType.UINT4)
                grp_sz_deconv, w_scales_dc, w_zp_dc = _resolve_nk_quant_params(
                    sc_nhwc, zp_nhwc, w_hint_bsz, node.name or "ConvTranspose"
                )
                bias_fp32_dc = _extract_bias_fp32(
                    b_name, out_c, in_scale_f, w_scales_dc if grp_sz_deconv == 0 else None
                )
                w_bytes_i8 = np.ascontiguousarray(w_nhwc.astype(np.int8))
                raw_bias_i32 = np.zeros((out_c,), dtype=np.int32)
                if grp_sz_deconv > 0:
                    q_scheme = QuantScheme.GROUP_SYM
                    eb_parts, mu_parts, rs_parts, gm_parts, gz_parts = [], [], [], [], []
                    for g_i in range(group):
                        sl = slice(g_i * w_oc_g, (g_i + 1) * w_oc_g)
                        eb_i, mu_i, rs_i, gm_i, gz_i = compute_group_quant_params(
                            weights_nk  = w_nhwc[sl],
                            in_scale    = in_scale_f,
                            in_zp       = in_zp,
                            in_dtype    = t_in.dtype,
                            w_scales_ng = w_scales_dc[sl],
                            out_scale   = out_scale_f,
                            group_size  = grp_sz_deconv,
                            w_zp_ng     = w_zp_dc[sl],
                            bias_fp32   = bias_fp32_dc[sl] if bias_fp32_dc is not None else None,
                            is_uint4    = is_u4,
                            tile_k      = 16,
                        )
                        eb_parts.append(eb_i)
                        mu_parts.append(mu_i)
                        rs_parts.append(rs_i)
                        gm_parts.append(gm_i)
                        gz_parts.append(gz_i)
                    eff_bias_i32 = np.concatenate(eb_parts, axis=0)
                    mult_i32 = np.concatenate(mu_parts, axis=0)
                    rshift_u8 = np.concatenate(rs_parts, axis=0)
                    g_mult_dc = np.concatenate(gm_parts, axis=0)
                    g_wzp_dc = np.concatenate(gz_parts, axis=0)
                    w_zp_s8 = np.zeros((out_c,), dtype=np.int8)
                    w_zp_u8 = np.full((out_c,), 8 if is_u4 else 0, dtype=np.uint8)
                else:
                    eff_bias_i32, mult_i32, rshift_u8, w_zp_s8 = compute_w4_per_channel_params(
                        weights_nk = w_nhwc,
                        in_scale   = in_scale_f,
                        in_zp      = in_zp,
                        in_dtype   = t_in.dtype,
                        w_scales   = w_scales_dc,
                        out_scale  = out_scale_f,
                        w_zp_raw   = w_zp_dc,
                        bias_fp32  = bias_fp32_dc,
                        is_uint4   = is_u4,
                    )
                    w_zp_u8 = (w_zp_dc.astype(np.int16) & 0x0F).astype(np.uint8)
                    per_ch_4b = (np.unique(w_scales_dc).size > 1) or (np.unique(w_zp_s8).size > 1)
                    q_scheme = (
                        QuantScheme.PER_CHANNEL_SYM
                        if per_ch_4b
                        else (QuantScheme.PER_TENSOR_SYM if np.all(w_zp_s8 == 0) else QuantScheme.PER_TENSOR_AFFINE)
                    )
            else:
                if not (np.allclose(sc_nhwc, sc_nhwc[:, :1]) and np.all(zp_nhwc == zp_nhwc[:, :1])):
                    raise ValueError(f"Unsupported non-per-channel 8-bit ConvTranspose weight scale on '{node.name}'.")
                w_scale_vec = sc_nhwc[:, 0].astype(np.float32)
                w_zp_vec = zp_nhwc[:, 0]
                raw_bias_i32 = _extract_bias(b_name, in_scale_f, w_scale_vec, out_c)
                w_bytes_i8, w_zp_s8, w_zp_u8, eff_bias_i32, mult_i32, rshift_u8, q_scheme = _compute_linear_epilogue(
                    t_in.dtype, in_scale_f, in_zp, w_nhwc, w_dtype, w_scale_vec, w_zp_vec,
                    raw_bias_i32, out_c, out_scale_f,
                )

            layers.append(LayerIR(
                name               = node.name or f"deconv_{len(layers)}",
                op_type            = OpType.CONV_TRANSPOSE2D,
                inputs             = [t_in.name],
                output             = t_out.name,
                act_type           = act_type,
                in_dtype           = t_in.dtype,
                w_dtype            = w_dtype,
                out_dtype          = t_out.dtype,
                quant_scheme       = q_scheme,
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
                weights_nhwc_i8    = w_bytes_i8,
                w_zp_s8            = w_zp_s8,
                w_zp_raw           = w_zp_u8,
                raw_bias_i32       = raw_bias_i32,
                effective_bias_i32 = eff_bias_i32,
                mult_i32           = mult_i32,
                rshift_u8          = rshift_u8,
                in1_scale          = in_scale_f,
                out_scale          = out_scale_f,
                group_size         = grp_sz_deconv,
                w_scales_ng        = w_scales_dc,
                w_zp_ng            = w_zp_dc,
                g_mult_u16         = g_mult_dc,
                g_wzp_s8           = g_wzp_dc,
                raw_bias_fp32      = bias_fp32_dc,
            ))
            _emit_post_direct_lut_if_needed(t_out, direct_nl, (1, out_c, out_h, out_w))

        elif op in ("LayerNormalization", "SimplifiedLayerNormalization", "RMSNormalization"):
            consumed_nodes.add(id(node))
            t_in = _ensure_row_major_tensor(tensors[alias_to_ir[node.input[0]]])
            in_log = t_in.logical_shape or (t_in.orig_nchw_shape if t_in.orig_nchw_shape else t_in.shape_nhwc)
            rank = len(in_log)
            axis_attr = int(_get_attr(node, "axis", -1))
            norm_axis = axis_attr + rank if axis_attr < 0 else axis_attr
            if norm_axis != (rank - 1) or (
                t_in.orig_nchw_shape is not None and (t_in.shape_nhwc[0] * t_in.shape_nhwc[1]) > 1
            ):
                raise ValueError(
                    f"{op} '{node.name}' only supports normalizing the last channel axis "
                    f"(got axis={axis_attr} on shape {in_log})."
                )
            eps_val = float(_get_attr(node, "epsilon", 1e-5))
            gamma_arr = _eval_const_fp(node.input[1]) if len(node.input) > 1 and node.input[1] else None
            is_rms = op in ("SimplifiedLayerNormalization", "RMSNormalization")
            beta_arr = (
                _eval_const_fp(node.input[2])
                if (not is_rms and len(node.input) > 2 and node.input[2])
                else None
            )
            _emit_norm_layer(
                lname        = node.name or f"{'rmsnorm' if is_rms else 'layernorm'}_{len(layers)}",
                is_rms       = is_rms,
                t_src        = t_in,
                eps_val      = eps_val,
                gamma_arr    = gamma_arr,
                beta_arr     = beta_arr,
                raw_out_name = node.output[0],
            )

        elif op == "ReduceMean":
            t_in = _ensure_row_major_tensor(tensors[alias_to_ir[node.input[0]]])
            ln_match = _try_match_decomposed_layernorm(node, t_in)
            if ln_match is not None:
                eps_val, gamma_arr, beta_arr, tail_out, sub_ids = ln_match
                consumed_nodes.update(sub_ids)
                _emit_norm_layer(
                    lname        = node.name or f"layernorm_{len(layers)}",
                    is_rms       = False,
                    t_src        = t_in,
                    eps_val      = eps_val,
                    gamma_arr    = gamma_arr,
                    beta_arr     = beta_arr,
                    raw_out_name = tail_out,
                )
                continue

            # Standalone `ReduceMean`: support ViT sequence token pooling (`axis=1` on `[1, S, C]`)
            # and CNN global spatial pooling (`axes=[2, 3]` on 4D NCHW `[1, C, H, W]`).
            consumed_nodes.add(id(node))
            in_h, in_w, in_c = t_in.shape_nhwc
            in_sc = float(t_in.scale.reshape(-1)[0])
            in_zp = int(t_in.zero_point)
            in_log = t_in.logical_shape or (t_in.orig_nchw_shape if t_in.orig_nchw_shape else t_in.shape_nhwc)
            rank = len(in_log)
            keepdims = int(_get_attr(node, "keepdims", 1))
            if len(node.input) > 1 and node.input[1] and node.input[1] in consts:
                rm_axes = sorted((int(a) + rank if int(a) < 0 else int(a)) for a in consts[node.input[1]].reshape(-1))
            else:
                axes_a = _get_attr(node, "axes", list(range(rank)))
                rm_axes = sorted((int(a) + rank if int(a) < 0 else int(a)) for a in axes_a)

            if t_in.orig_nchw_shape is not None and rank == 4 and rm_axes == [2, 3]:
                out_nhwc = (1, 1, in_c)
                orig_hint: tuple[int, int, int, int] | None = (1, in_c, 1, 1) if keepdims else None
                out_log: tuple[int, ...] = (1, in_c, 1, 1) if keepdims else (1, in_c)
                kh, kw = in_h, in_w
                ir_pool_op = OpType.GLOBAL_AVGPOOL2D
            elif t_in.orig_nchw_shape is None and rank == 3 and rm_axes == [1] and in_h == 1:
                out_nhwc = (1, 1, in_c)
                orig_hint = None
                out_log = (1, 1, in_c) if keepdims else (1, in_c)
                kh, kw = 1, in_w
                ir_pool_op = OpType.GLOBAL_AVGPOOL2D
            else:
                raise ValueError(
                    f"Unsupported standalone ReduceMean axes={rm_axes} on shape {in_log} (node '{node.name}')."
                )

            t_out, act_type, clip_fp = _consume_optional_passthrough_qdq(
                node.output[0], t_in, out_nhwc, orig_hint, logical_shape_hint=out_log,
            )
            out_sc = float(t_out.scale.reshape(-1)[0])
            out_zp = int(t_out.zero_point)
            cmin, cmax = _compute_clamp_bounds_for_dtype(t_out.dtype, act_type, out_sc, out_zp, clip_fp)
            layers.append(LayerIR(
                name              = node.name or f"mean_pool_{len(layers)}",
                op_type           = ir_pool_op,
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

        elif op == "Pow":
            t_in = _ensure_row_major_tensor(tensors[alias_to_ir[node.input[0]]])
            rms_match = _try_match_decomposed_rmsnorm(node, t_in)
            if rms_match is not None:
                eps_val, gamma_arr, tail_out, sub_ids = rms_match
                consumed_nodes.update(sub_ids)
                _emit_norm_layer(
                    lname        = node.name or f"rmsnorm_{len(layers)}",
                    is_rms       = True,
                    t_src        = t_in,
                    eps_val      = eps_val,
                    gamma_arr    = gamma_arr,
                    beta_arr     = None,
                    raw_out_name = tail_out,
                )
                continue
            # Standalone scalar constant `Pow(x, p)` via 256B LUT:
            p_val = _scalar_const_val(node.input[1]) if len(node.input) > 1 else None
            if p_val is None:
                raise ValueError(f"Unsupported non-scalar Pow on node '{node.name}'.")
            consumed_nodes.add(id(node))
            in_h, in_w, in_c = t_in.shape_nhwc
            in_sc = float(t_in.scale.reshape(-1)[0])
            in_zp = int(t_in.zero_point)
            t_out, act_type, clip_fp, _ = _consume_output_qdq_and_activation(
                node.output[0], t_in.orig_nchw_shape, t_in.shape_nhwc, logical_shape_hint=t_in.logical_shape,
            )
            out_sc = float(t_out.scale.reshape(-1)[0])
            out_zp = int(t_out.zero_point)
            cmin, cmax = _compute_clamp_bounds_for_dtype(t_out.dtype, act_type, out_sc, out_zp, clip_fp)
            lut = build_lut_256(lambda x, pv=p_val: np.power(x, pv), t_in.dtype, in_sc, in_zp, t_out.dtype, out_sc, out_zp, cmin, cmax)
            layers.append(LayerIR(
                name         = node.name or f"pow_lut_{len(layers)}",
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

        elif op in ("Gemm", "MatMul", "QLinearMatMul"):
            consumed_nodes.add(id(node))

            is_static_rhs = (
                (node.input[3] in consts)
                if op == "QLinearMatMul"
                else (_is_const_expr(node.input[1]) and not _is_const_expr(node.input[0]))
            )

            if not is_static_rhs:
                # Dynamic activation x activation `OpType.BATCHED_MATMUL` (`A @ B` or `A @ B^T`).
                bmm_scale_factor = 1.0
                if op == "QLinearMatMul":
                    a_key = node.input[0]
                    b_key = node.input[3]
                    trans_b_flag = b_key in folded_rhs_transpose
                else:
                    a_key = node.input[0]
                    b_key = node.input[1]
                    trans_b_flag = False
                    if op == "Gemm":
                        alpha_g = float(_get_attr(node, "alpha", 1.0))
                        if int(_get_attr(node, "transA", 0)) != 0 or alpha_g <= 0.0:
                            raise ValueError(f"Unsupported dynamic Gemm '{node.name}' attributes.")
                        bmm_scale_factor *= alpha_g
                        trans_b_flag = (int(_get_attr(node, "transB", 0)) == 1)

                t_a = _ensure_row_major_tensor(tensors[alias_to_ir[a_key]])
                if b_key in folded_rhs_transpose:
                    t_b = _ensure_row_major_tensor(tensors[folded_rhs_transpose[b_key]])
                    trans_b_flag = not trans_b_flag
                else:
                    t_b = _ensure_row_major_tensor(tensors[alias_to_ir[b_key]])

                a_log = t_a.logical_shape or t_a.shape_nhwc
                b_log = t_b.logical_shape or t_b.shape_nhwc
                if len(a_log) == 1:
                    batch_a, m_per, k_a = 1, 1, int(a_log[0])
                else:
                    batch_a = int(np.prod(a_log[:-2])) if len(a_log) > 2 else 1
                    m_per = int(a_log[-2])
                    k_a = int(a_log[-1])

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
                    batch_cnt = batch_a
                    bcast_b = False
                elif batch_b == 1 and batch_a > 1:
                    batch_cnt = batch_a
                    bcast_b = True
                else:
                    raise ValueError(
                        f"Unsupported batch broadcast in {op} '{node.name}': batch_a={batch_a} vs batch_b={batch_b}."
                    )

                out_log = (*a_log[:-1], n_cols) if len(a_log) >= 2 else (1, n_cols)
                if batch_cnt > 1:
                    in_h_bmm, in_w_bmm = batch_cnt, m_per
                    out_nhwc_bmm = (batch_cnt, m_per, n_cols)
                else:
                    out_nhwc_bmm = (1, 1, n_cols) if (m_per == 1 and len(out_log) <= 2) else (1, m_per, n_cols)
                    in_h_bmm, in_w_bmm = out_nhwc_bmm[0], out_nhwc_bmm[1]

                raw_out_bmm = node.output[0]
                if op != "QLinearMatMul" and raw_out_bmm not in graph_out_names:
                    bmm_cons = consumers.get(raw_out_bmm, [])
                    if len(bmm_cons) == 1 and bmm_cons[0].op_type in ("Mul", "Div"):
                        sc_n = bmm_cons[0]
                        if sc_n.op_type == "Mul":
                            other_s = sc_n.input[1] if sc_n.input[0] == raw_out_bmm else sc_n.input[0]
                            sv = _scalar_const_val(other_s)
                            sc_mul = sv if (sv is not None and sv > 0.0) else None
                        else:
                            sv = _scalar_const_val(sc_n.input[1]) if sc_n.input[0] == raw_out_bmm else None
                            sc_mul = (1.0 / sv) if (sv is not None and sv > 0.0) else None
                        if sc_mul is not None and any(
                            c.op_type in ("QuantizeLinear", "Relu", "Clip") for c in consumers.get(sc_n.output[0], [])
                        ):
                            _eval_const_fp(sc_n.input[1] if sc_n.input[0] == raw_out_bmm else sc_n.input[0])
                            consumed_nodes.add(id(sc_n))
                            bmm_scale_factor *= sc_mul
                            raw_out_bmm = sc_n.output[0]

                if op == "QLinearMatMul":
                    q_out = node.output[0]
                    out_sc_arr, out_zp_arr, out_dt = _get_qparams(node.input[6], node.input[7], q_out)
                    t_out = _register_q_output(
                        q_out, out_dt, float(out_sc_arr.reshape(-1)[0]),
                        _scalar_zp(out_zp_arr, q_out), out_nhwc_bmm, None, logical_shape_hint=out_log,
                    )
                    act_type, clip_fp, direct_nl = ActType.NONE, None, None
                else:
                    t_out, act_type, clip_fp, direct_nl = _consume_output_qdq_and_activation(
                        raw_out_bmm,
                        orig_nchw_hint     = None,
                        fallback_nhwc      = out_nhwc_bmm,
                        logical_shape_hint = out_log,
                    )

                s_a = float(t_a.scale.reshape(-1)[0])
                s_b = float(t_b.scale.reshape(-1)[0]) * float(bmm_scale_factor)
                s_y = float(t_out.scale.reshape(-1)[0])
                out_zp = int(t_out.zero_point)
                cmin, cmax = _compute_clamp_bounds_for_dtype(t_out.dtype, act_type, s_y, out_zp, clip_fp)
                m_bmm, r_bmm = quantize_multiplier(np.array([(s_a * s_b) / s_y], dtype=np.float64))

                layers.append(LayerIR(
                    name               = node.name or f"bmm_{len(layers)}",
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
                    attn_scale         = float(bmm_scale_factor),
                    in1_scale          = s_a,
                    in2_scale          = s_b,
                    out_scale          = s_y,
                ))
                _emit_post_direct_lut_if_needed(t_out, direct_nl, None)
                continue

            t_in = _ensure_row_major_tensor(tensors[alias_to_ir[node.input[0]]])
            in_h, in_w, in_c = t_in.shape_nhwc
            m_rows = in_h * in_w
            k_in = in_c
            in_scale_f = float(t_in.scale.reshape(-1)[0])
            in_zp = int(t_in.zero_point)

            if op == "QLinearMatMul":
                w_name = node.input[3]
                if w_name not in consts:
                    raise ValueError(f"QLinearMatMul '{node.name}' expects static weight '{w_name}'.")
                w_raw = np.asarray(consts[w_name])
                w_dtype = _dtype_from_np(w_raw.dtype)
                w_scale_raw, w_zp_raw, _ = _get_qparams(node.input[4], node.input[5], w_name)
                sc_bsh = (1, w_raw.shape[-1]) if w_scale_raw.size == w_raw.shape[-1] else (1, 1)
                sc_raw_full = np.broadcast_to(w_scale_raw.reshape(sc_bsh), w_raw.shape[-2:]).astype(np.float32)
                zp_raw_full = np.broadcast_to(w_zp_raw.reshape(sc_bsh), w_raw.shape[-2:])
                w_hint_bsz = 0
                beta = 1.0
                trans_b = 0
            else:
                w_raw, sc_raw_full, zp_raw_full, w_dtype, w_hint_bsz = _extract_weight_full(node.input[1])
                if op == "Gemm":
                    alpha = float(_get_attr(node, "alpha", 1.0))
                    beta = float(_get_attr(node, "beta", 1.0))
                    trans_a = int(_get_attr(node, "transA", 0))
                    trans_b = int(_get_attr(node, "transB", 0))
                    if trans_a != 0 or alpha <= 0.0:
                        raise ValueError(f"Gemm '{node.name}' with transA={trans_a}, alpha={alpha} is unsupported.")
                    in_scale_f *= alpha
                else:
                    beta = 1.0
                    trans_b = 0

            if w_raw.ndim == 3 and w_raw.shape[0] == 1:
                w_raw = w_raw[0]
                if sc_raw_full.ndim == 3:
                    sc_raw_full = sc_raw_full[0]
                if zp_raw_full.ndim == 3:
                    zp_raw_full = zp_raw_full[0]
            if w_raw.ndim != 2:
                raise ValueError(f"{op} '{node.name}' expects 2D weight matrix, got shape {w_raw.shape}.")
            w_nk = np.ascontiguousarray(w_raw) if trans_b == 1 else np.ascontiguousarray(w_raw.T)
            sc_nk = np.ascontiguousarray(sc_raw_full) if trans_b == 1 else np.ascontiguousarray(sc_raw_full.T)
            zp_nk = np.ascontiguousarray(zp_raw_full) if trans_b == 1 else np.ascontiguousarray(zp_raw_full.T)

            out_c, w_k = int(w_nk.shape[0]), int(w_nk.shape[1])
            if m_rows == 1 and w_k != k_in and (in_h * in_w * in_c) == w_k:
                k_in = w_k
            if w_k != k_in:
                raise ValueError(f"{op} '{node.name}' K mismatch: input has {k_in}, weight has {w_k}.")

            grp_sz_gemm = 0
            w_scales_ng: np.ndarray | None = None
            w_zp_ng: np.ndarray | None = None
            if w_dtype in (DType.INT4, DType.UINT4):
                grp_sz_gemm, w_scales_ng, w_zp_ng = _resolve_nk_quant_params(
                    sc_nk, zp_nk, w_hint_bsz, node.name or op
                )

            if m_rows == 1 and t_in.orig_nchw_shape is not None:
                _, orig_c, orig_h, orig_w = t_in.orig_nchw_shape
                if orig_c * orig_h * orig_w == k_in and orig_c > 1 and (orig_h > 1 or orig_w > 1):
                    if grp_sz_gemm > 0:
                        t_in = _materialize_nchw_flat_for_group_gemm(t_in, k_in)
                        in_h, in_w, in_c = t_in.shape_nhwc
                    else:
                        w_nk = np.ascontiguousarray(
                            w_nk.reshape(out_c, orig_c, orig_h, orig_w).transpose(0, 2, 3, 1).reshape(out_c, k_in)
                        )

            b_name = node.input[2] if (op == "Gemm" and len(node.input) > 2 and node.input[2] and beta != 0.0) else None
            raw_out_tensor = node.output[0]
            fused_bias_name = b_name
            if op == "MatMul" and raw_out_tensor not in graph_out_names:
                mm_cons = consumers.get(raw_out_tensor, [])
                if len(mm_cons) == 1 and mm_cons[0].op_type == "Add":
                    add_node = mm_cons[0]
                    other_inp = add_node.input[1] if add_node.input[0] == raw_out_tensor else add_node.input[0]
                    if _is_channel_affine_const(other_inp, out_c):
                        consumed_nodes.add(id(add_node))
                        fused_bias_name = other_inp
                        raw_out_tensor = add_node.output[0]

            in_log = t_in.logical_shape or t_in.shape_nhwc
            out_log = (*in_log[:-1], out_c) if len(in_log) >= 2 else (1, out_c)
            fallback_out_nhwc = (in_h, in_w, out_c) if (m_rows > 1 or len(out_log) >= 3) else (1, 1, out_c)
            if op == "QLinearMatMul":
                q_out = node.output[0]
                out_sc_arr, out_zp_arr, out_dt = _get_qparams(node.input[6], node.input[7], q_out)
                t_out = _register_q_output(
                    q_out, out_dt, float(out_sc_arr.reshape(-1)[0]),
                    _scalar_zp(out_zp_arr, q_out), fallback_out_nhwc, None, logical_shape_hint=out_log,
                )
                act_type, clip_fp, direct_nl = ActType.NONE, None, None
            else:
                t_out, act_type, clip_fp, direct_nl = _consume_output_qdq_and_activation(
                    raw_out_tensor,
                    orig_nchw_hint     = None,
                    fallback_nhwc      = fallback_out_nhwc,
                    logical_shape_hint = out_log,
                )

            out_scale_f = float(t_out.scale.reshape(-1)[0])
            out_zp = int(t_out.zero_point)
            clamp_min, clamp_max = _compute_clamp_bounds_for_dtype(t_out.dtype, act_type, out_scale_f, out_zp, clip_fp)

            g_mult_u16_gemm: np.ndarray | None = None
            g_wzp_s8_gemm: np.ndarray | None = None
            bias_fp32_gemm: np.ndarray | None = None

            if w_dtype in (DType.INT4, DType.UINT4):
                assert w_scales_ng is not None and w_zp_ng is not None
                is_u4 = (w_dtype == DType.UINT4)
                bias_fp32_gemm = _extract_bias_fp32(
                    fused_bias_name, out_c, in_scale_f, w_scales_ng if grp_sz_gemm == 0 else None
                )
                if op == "Gemm" and bias_fp32_gemm is not None and not np.isclose(beta, 1.0):
                    bias_fp32_gemm = (bias_fp32_gemm.astype(np.float64) * float(beta)).astype(np.float32)
                w_bytes_i8 = np.ascontiguousarray(w_nk.astype(np.int8))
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
                    w_zp_u8 = (w_zp_ng.astype(np.int16) & 0x0F).astype(np.uint8)
                    per_ch_4b = (np.unique(w_scales_ng).size > 1) or (np.unique(w_zp_s8).size > 1)
                    q_scheme = (
                        QuantScheme.PER_CHANNEL_SYM
                        if per_ch_4b
                        else (QuantScheme.PER_TENSOR_SYM if np.all(w_zp_s8 == 0) else QuantScheme.PER_TENSOR_AFFINE)
                    )
            else:
                if not (np.allclose(sc_nk, sc_nk[:, :1]) and np.all(zp_nk == zp_nk[:, :1])):
                    raise ValueError(f"Unsupported non-per-channel 8-bit {op} weight scale on '{node.name}'.")
                w_scale_1d = sc_nk[:, 0].astype(np.float32)
                w_zp_1d = zp_nk[:, 0]
                raw_bias_i32 = _extract_bias(fused_bias_name, in_scale_f, w_scale_1d, out_c)
                if op == "Gemm" and not np.isclose(beta, 1.0) and b_name is not None:
                    raw_bias_i32 = np.rint(raw_bias_i32.astype(np.float64) * beta).astype(np.int32)
                w_bytes_i8, w_zp_s8, w_zp_u8, eff_bias_i32, mult_i32, rshift_u8, q_scheme = _compute_linear_epilogue(
                    t_in.dtype, in_scale_f, in_zp, w_nk, w_dtype, w_scale_1d, w_zp_1d,
                    raw_bias_i32, out_c, out_scale_f,
                )

            layers.append(LayerIR(
                name               = node.name or f"gemm_{len(layers)}",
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
            _emit_post_direct_lut_if_needed(t_out, direct_nl, None)

        elif op == "MatMulNBits":
            consumed_nodes.add(id(node))
            t_in = _ensure_row_major_tensor(tensors[alias_to_ir[node.input[0]]])
            in_h, in_w, in_c = t_in.shape_nhwc
            m_rows = in_h * in_w
            in_scale_f = float(t_in.scale.reshape(-1)[0])
            in_zp = int(t_in.zero_point)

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
            out_c = int(_get_attr(node, "N"))
            k_in = k_attr if (m_rows == 1 and k_attr != in_c and (in_h * in_w * in_c) == k_attr) else in_c
            if k_attr != k_in:
                raise ValueError(f"MatMulNBits '{node.name}' K mismatch: input has {k_in}, K attr is {k_attr}.")

            if m_rows == 1 and t_in.orig_nchw_shape is not None:
                _, orig_c, orig_h, orig_w = t_in.orig_nchw_shape
                if orig_c * orig_h * orig_w == k_in and orig_c > 1 and (orig_h > 1 or orig_w > 1):
                    t_in = _materialize_nchw_flat_for_group_gemm(t_in, k_in)
                    in_h, in_w, in_c = t_in.shape_nhwc

            n_blocks = (k_in + block_size - 1) // block_size
            blob_size = block_size // 2
            if node.input[1] not in consts or node.input[2] not in consts:
                raise ValueError(f"MatMulNBits '{node.name}' requires static B and scales initializers.")
            b_packed = np.asarray(consts[node.input[1]], dtype=np.uint8).reshape(out_c, n_blocks * blob_size)
            w_nk_u4 = unpack_int4_nibbles(b_packed, count=k_in, is_uint4=True)
            raw_sc_nb = np.asarray(consts[node.input[2]], dtype=np.float32)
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
                if zp_name_nb not in consts:
                    raise ValueError(f"MatMulNBits '{node.name}' zero_points '{zp_name_nb}' must be constant.")
                zp_c, zp_4b_dt = _coerce_q_const(consts[zp_name_nb], elem_types.get(zp_name_nb))
                if zp_4b_dt is not None:
                    w_zp_nb = zp_c.astype(np.uint8).reshape(out_c, n_blocks)
                else:
                    zp_u8 = np.asarray(zp_c, dtype=np.uint8)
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
                g_idx_arr = np.asarray(consts[node.input[4]], dtype=np.int64).reshape(-1)[:k_in]
                if not np.array_equal(g_idx_arr, np.arange(k_in, dtype=np.int64) // block_size):
                    raise ValueError(f"MatMulNBits '{node.name}' non-contiguous g_idx permutation is unsupported.")

            fused_bias_nb = node.input[5] if (len(node.input) > 5 and node.input[5]) else None
            raw_out_nb = node.output[0]
            if fused_bias_nb is None and raw_out_nb not in graph_out_names:
                nb_cons = consumers.get(raw_out_nb, [])
                if len(nb_cons) == 1 and nb_cons[0].op_type == "Add":
                    add_n = nb_cons[0]
                    other_inp = add_n.input[1] if add_n.input[0] == raw_out_nb else add_n.input[0]
                    if _is_channel_affine_const(other_inp, out_c):
                        consumed_nodes.add(id(add_n))
                        fused_bias_nb = other_inp
                        raw_out_nb = add_n.output[0]

            bias_fp32_nb = _extract_bias_fp32(fused_bias_nb, out_c)
            in_log = t_in.logical_shape or t_in.shape_nhwc
            out_log = (*in_log[:-1], out_c) if len(in_log) >= 2 else (1, out_c)
            fallback_out_nhwc = (in_h, in_w, out_c) if (m_rows > 1 or len(out_log) >= 3) else (1, 1, out_c)
            t_out, act_type, clip_fp, direct_nl = _consume_output_qdq_and_activation(
                raw_out_nb,
                orig_nchw_hint     = None,
                fallback_nhwc      = fallback_out_nhwc,
                logical_shape_hint = out_log,
            )
            out_scale_f = float(t_out.scale.reshape(-1)[0])
            out_zp = int(t_out.zero_point)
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
            layers.append(LayerIR(
                name               = node.name or f"mmnbits_{len(layers)}",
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
            _emit_post_direct_lut_if_needed(t_out, direct_nl, None)

        elif op in ("MaxPool", "AveragePool", "GlobalAveragePool", "QLinearAveragePool", "QLinearGlobalAveragePool"):
            consumed_nodes.add(id(node))
            t_in = _ensure_row_major_tensor(tensors[alias_to_ir[node.input[0]]])
            in_h, in_w, in_c = t_in.shape_nhwc
            in_scale_f = float(t_in.scale.reshape(-1)[0])
            in_zp = int(t_in.zero_point)
            count_include_pad = True

            if op in ("GlobalAveragePool", "QLinearGlobalAveragePool"):
                kh, kw = in_h, in_w
                sh, sw = 1, 1
                dh, dw = 1, 1
                pad_t, pad_l, pad_b, pad_r = 0, 0, 0, 0
                out_h, out_w = 1, 1
                ir_op = OpType.GLOBAL_AVGPOOL2D
            else:
                if int(_get_attr(node, "ceil_mode", 0)) != 0:
                    raise ValueError(f"{op} '{node.name}' with ceil_mode=1 is unsupported.")
                k_attr = _get_attr(node, "kernel_shape", [2, 2])
                s_attr = _get_attr(node, "strides", [1, 1])
                p_attr = _get_attr(node, "pads", [0, 0, 0, 0])
                d_attr = _get_attr(node, "dilations", [1, 1])
                kh, kw = int(k_attr[0]), int(k_attr[1])
                sh, sw = int(s_attr[0]), int(s_attr[1])
                dh, dw = int(d_attr[0]), int(d_attr[1])
                pad_t, pad_l, pad_b, pad_r = (int(p) for p in p_attr)
                eff_kh = dh * (kh - 1) + 1
                eff_kw = dw * (kw - 1) + 1
                out_h = (in_h + pad_t + pad_b - eff_kh) // sh + 1
                out_w = (in_w + pad_l + pad_r - eff_kw) // sw + 1
                if op in ("AveragePool", "QLinearAveragePool"):
                    if (dh, dw) != (1, 1):
                        raise ValueError(f"AveragePool '{node.name}' dilations={d_attr} unsupported.")
                    ir_op = OpType.AVGPOOL2D
                    count_include_pad = bool(int(_get_attr(node, "count_include_pad", 0))) or (
                        (pad_t, pad_l, pad_b, pad_r) == (0, 0, 0, 0)
                    )
                else:
                    ir_op = OpType.MAXPOOL2D

            raw_out = node.output[0]
            if op in ("QLinearAveragePool", "QLinearGlobalAveragePool"):
                out_sc_arr, out_zp_arr, out_dt = _get_qparams(node.input[3], node.input[4], raw_out)
                t_out = _register_q_output(
                    raw_out, out_dt, float(out_sc_arr.reshape(-1)[0]),
                    _scalar_zp(out_zp_arr, raw_out), (out_h, out_w, in_c), (1, in_c, out_h, out_w),
                )
                act_type, clip_fp = ActType.NONE, None
            else:
                t_out, act_type, clip_fp = _consume_optional_passthrough_qdq(
                    raw_out, t_in, (out_h, out_w, in_c), (1, in_c, out_h, out_w),
                )

            out_scale_f = float(t_out.scale.reshape(-1)[0])
            out_zp = int(t_out.zero_point)
            clamp_min, clamp_max = _compute_clamp_bounds_for_dtype(t_out.dtype, act_type, out_scale_f, out_zp, clip_fp)

            layers.append(LayerIR(
                name              = node.name or f"pool_{len(layers)}",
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

        elif op in ("Flatten", "Reshape", "Squeeze", "Unsqueeze"):
            consumed_nodes.add(id(node))
            t_in_raw = tensors[alias_to_ir[node.input[0]]]
            # If `t_in_raw` was NCHW `Flatten(2)` (`[1, C, S]`), only materialize row-major if NOT reshaping back to `(1, C, H, W)`.
            t_in = t_in_raw if t_in_raw.nchw_flattened_cs else t_in_raw
            in_h, in_w, in_c = t_in.shape_nhwc
            total_elems = in_h * in_w * in_c
            in_log = t_in.logical_shape or (t_in.orig_nchw_shape if t_in.orig_nchw_shape else t_in.shape_nhwc)

            raw_out = node.output[0]
            if raw_out in shapes:
                target_dims = tuple(int(d) for d in shapes[raw_out])
            elif op == "Flatten":
                ax = int(_get_attr(node, "axis", 1))
                nax = ax + len(in_log) if ax < 0 else ax
                d0 = int(np.prod(in_log[:nax])) if nax > 0 else 1
                d1 = int(np.prod(in_log[nax:])) if nax < len(in_log) else 1
                target_dims = (d0, d1)
            elif op == "Reshape":
                shape_arr = consts.get(node.input[1])
                if shape_arr is None:
                    raise ValueError(f"Reshape '{node.name}' requires static shape input.")
                allowzero = int(_get_attr(node, "allowzero", 0))
                raw_dims = [int(d) for d in shape_arr.reshape(-1)]
                resolved_dims: list[int] = []
                for idx_d, d in enumerate(raw_dims):
                    if d == 0 and allowzero == 0 and idx_d < len(in_log):
                        resolved_dims.append(int(in_log[idx_d]))
                    else:
                        resolved_dims.append(d)
                if -1 in resolved_dims:
                    known = int(np.prod([d for d in resolved_dims if d > 0]))
                    resolved_dims = [total_elems // known if d == -1 else d for d in resolved_dims]
                target_dims = tuple(resolved_dims)
            elif op == "Squeeze":
                if len(node.input) > 1 and node.input[1] and node.input[1] in consts:
                    sq_axes = {int(a) + len(in_log) if int(a) < 0 else int(a) for a in consts[node.input[1]].reshape(-1)}
                    target_dims = tuple(d for idx_d, d in enumerate(in_log) if not (idx_d in sq_axes and d == 1))
                elif _get_attr(node, "axes", None) is not None:
                    sq_axes = {int(a) + len(in_log) if int(a) < 0 else int(a) for a in _get_attr(node, "axes")}
                    target_dims = tuple(d for idx_d, d in enumerate(in_log) if not (idx_d in sq_axes and d == 1))
                else:
                    target_dims = tuple(d for d in in_log if d != 1) or (1,)
            else:  # Unsqueeze
                if len(node.input) > 1 and node.input[1] and node.input[1] in consts:
                    us_axes = [int(a) for a in consts[node.input[1]].reshape(-1)]
                else:
                    us_axes = [int(a) for a in _get_attr(node, "axes", [0])]
                out_rk = len(in_log) + len(us_axes)
                us_norm = {a + out_rk if a < 0 else a for a in us_axes}
                it_in = iter(in_log)
                target_dims = tuple(1 if i in us_norm else int(next(it_in)) for i in range(out_rk))

            if int(np.prod(target_dims)) != total_elems:
                raise ValueError(
                    f"{op} '{node.name}' element count mismatch: input {in_log} ({total_elems}) vs target {target_dims}."
                )

            new_nchw_flat_cs = False
            if t_in.nchw_flattened_cs:
                # `t_in` is `[1, C, S]` in ONNX but `[1, S, C]` in memory:
                if len(target_dims) == 4 and target_dims[0] == 1 and target_dims[1] == in_c and (target_dims[2] * target_dims[3]) == in_w:
                    out_nhwc = (target_dims[2], target_dims[3], in_c)
                    preserved_nchw: tuple[int, int, int, int] | None = target_dims
                else:
                    t_in = _ensure_row_major_tensor(t_in)
                    in_h, in_w, in_c = t_in.shape_nhwc
                    out_nhwc = _seq_logical_to_nhwc(target_dims)
                    preserved_nchw = None
            elif t_in.orig_nchw_shape is not None:
                _, orig_c, orig_h, orig_w = t_in.orig_nchw_shape
                if len(target_dims) <= 2 and (len(target_dims) == 1 or target_dims[0] == 1):
                    # Standard CNN `Flatten -> Gemm` (`[1, C*H*W]`): keep `orig_nchw_shape` so Gemm permutes weights!
                    out_nhwc = (1, 1, total_elems)
                    preserved_nchw = t_in.orig_nchw_shape
                elif (
                    (len(target_dims) == 3 and target_dims == (1, orig_c, orig_h * orig_w)) or
                    (len(target_dims) == 2 and target_dims == (orig_c, orig_h * orig_w))
                ):
                    # ViT patch-embedding `Flatten(axis=2)` (`[C, H*W]`) / `Reshape([1, C, H*W])`:
                    # Memory `(H, W, C)` is ALREADY `[1, H*W, C]`!
                    out_nhwc = (1, orig_h * orig_w, orig_c)
                    preserved_nchw = None
                    new_nchw_flat_cs = True
                elif len(target_dims) == 4 and target_dims[0] == 1 and target_dims[1] == orig_c:
                    out_nhwc = (target_dims[2], target_dims[3], orig_c)
                    preserved_nchw = target_dims
                elif orig_h == 1 and orig_w == 1:
                    out_nhwc = _seq_logical_to_nhwc(target_dims)
                    preserved_nchw = None
                else:
                    raise ValueError(
                        f"Unsupported {op} '{node.name}' from NCHW tensor {t_in.orig_nchw_shape} to {target_dims}."
                    )
            else:
                out_nhwc = _seq_logical_to_nhwc(target_dims)
                preserved_nchw = None

            t_final, act_type, clip_fp = _consume_optional_passthrough_qdq(
                raw_out, t_in, out_nhwc, preserved_nchw, logical_shape_hint=target_dims,
            )
            t_final.orig_nchw_shape = preserved_nchw
            t_final.logical_shape = target_dims
            t_final.nchw_flattened_cs = new_nchw_flat_cs
            t_op_out, post_lut = _split_rescaled_layout_output(t_in, t_final, act_type, clip_fp)
            t_op_out.orig_nchw_shape = preserved_nchw
            t_op_out.logical_shape = target_dims
            t_op_out.nchw_flattened_cs = new_nchw_flat_cs

            lname = node.name or f"flatten_{len(layers)}"
            layers.append(LayerIR(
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
            _emit_trailing_rescale_lut(lname, t_op_out, post_lut)

        elif op == "Transpose":
            consumed_nodes.add(id(node))
            t_in_raw = tensors[alias_to_ir[node.input[0]]]
            raw_out = node.output[0]
            perm_attr = _get_attr(node, "perm", None)

            def _try_fold_into_matmul_rhs(src_ir_t: TensorIR, trans_out_name: str) -> bool:
                if trans_out_name in graph_out_names:
                    return False
                c_list = consumers.get(trans_out_name, [])
                if len(c_list) != 1:
                    return False
                c0 = c_list[0]
                if c0.op_type == "MatMul" and c0.input[1] == trans_out_name and c0.input[0] != trans_out_name:
                    folded_rhs_transpose[trans_out_name] = src_ir_t.name
                    return True
                if c0.op_type == "QLinearMatMul" and c0.input[3] == trans_out_name and c0.input[0] != trans_out_name:
                    folded_rhs_transpose[trans_out_name] = src_ir_t.name
                    return True
                if c0.op_type == "DequantizeLinear" and c0.output[0] not in graph_out_names:
                    dq_c = consumers.get(c0.output[0], [])
                    if len(dq_c) == 1 and dq_c[0].op_type == "MatMul" and dq_c[0].input[1] == c0.output[0] and dq_c[0].input[0] != c0.output[0]:
                        consumed_nodes.add(id(c0))
                        folded_rhs_transpose[c0.output[0]] = src_ir_t.name
                        return True
                if c0.op_type == "QuantizeLinear" and c0.output[0] not in graph_out_names:
                    q_out_t = c0.output[0]
                    q_cons = consumers.get(q_out_t, [])
                    if len(q_cons) == 1 and q_cons[0].op_type == "DequantizeLinear" and q_cons[0].output[0] not in graph_out_names:
                        dq_n = q_cons[0]
                        dq_cons = consumers.get(dq_n.output[0], [])
                        if len(dq_cons) == 1 and dq_cons[0].op_type == "MatMul" and dq_cons[0].input[1] == dq_n.output[0] and dq_cons[0].input[0] != dq_n.output[0]:
                            consumed_nodes.add(id(c0))
                            consumed_nodes.add(id(dq_n))
                            sc_a, zp_a, dt_a = _get_qparams(c0.input[1], c0.input[2] if len(c0.input) > 2 else None, q_out_t)
                            out_sc_t = float(sc_a.reshape(-1)[0])
                            out_zp_t = _scalar_zp(zp_a, q_out_t)
                            in_sc_t = float(src_ir_t.scale.reshape(-1)[0])
                            in_zp_t = int(src_ir_t.zero_point)
                            if dt_a != src_ir_t.dtype or out_zp_t != in_zp_t or not np.isclose(in_sc_t, out_sc_t, rtol=1e-5, atol=1e-7):
                                resc_name = f"{q_out_t}__bmm_rhs_resc"
                                out_sch = QuantScheme.PER_TENSOR_SYM if (dt_a == DType.INT8 and out_zp_t == 0) else QuantScheme.PER_TENSOR_AFFINE
                                t_resc = TensorIR(
                                    name          = resc_name,
                                    shape_nhwc    = src_ir_t.shape_nhwc,
                                    dtype         = dt_a,
                                    quant_scheme  = out_sch,
                                    scale         = np.array(out_sc_t, dtype=np.float32),
                                    zero_point    = out_zp_t,
                                    logical_shape = src_ir_t.logical_shape,
                                )
                                tensors[resc_name] = t_resc
                                lut_r = build_lut_256(lambda x: x, src_ir_t.dtype, in_sc_t, in_zp_t, dt_a, out_sc_t, out_zp_t)
                                sh, sw, sc_c = src_ir_t.shape_nhwc
                                layers.append(LayerIR(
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
                                folded_rhs_transpose[dq_n.output[0]] = resc_name
                            else:
                                folded_rhs_transpose[dq_n.output[0]] = src_ir_t.name
                            return True
                return False

            # ViT patch-embedding zero-copy transition: `Flatten(2)` / `Reshape([1, C, S])` -> `Transpose([0, 2, 1])` / `Transpose([1, 0])`!
            if t_in_raw.nchw_flattened_cs:
                in_rk_cs = len(t_in_raw.logical_shape) if t_in_raw.logical_shape is not None else 3
                perm = [int(p) for p in perm_attr] if perm_attr is not None else list(reversed(range(in_rk_cs)))
                if (in_rk_cs == 3 and perm == [0, 2, 1]) or (in_rk_cs == 2 and perm == [1, 0]):
                    _, s_len, c_len = t_in_raw.shape_nhwc
                    out_nhwc = (1, s_len, c_len)
                    out_log = (1, s_len, c_len) if in_rk_cs == 3 else (s_len, c_len)
                    t_final, act_type, clip_fp = _consume_optional_passthrough_qdq(
                        raw_out, t_in_raw, out_nhwc, None, logical_shape_hint=out_log,
                    )
                    t_final.nchw_flattened_cs = False
                    t_op_out, post_lut = _split_rescaled_layout_output(t_in_raw, t_final, act_type, clip_fp)
                    t_op_out.nchw_flattened_cs = False
                    lname = node.name or f"vit_patch_alias_{len(layers)}"
                    layers.append(LayerIR(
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
                    _emit_trailing_rescale_lut(lname, t_op_out, post_lut)
                    continue

            t_in = _ensure_row_major_tensor(t_in_raw)
            in_h, in_w, in_c = t_in.shape_nhwc

            if t_in.orig_nchw_shape is not None:
                _, orig_c, orig_h, orig_w = t_in.orig_nchw_shape
                perm = [int(p) for p in perm_attr] if perm_attr is not None else [3, 2, 1, 0]
                if perm == [0, 2, 3, 1]:
                    # Explicit NCHW `(1, C, H, W)` -> NHWC `(1, H, W, C)`: zero-copy in LiteXNN!
                    out_nhwc = (orig_h, orig_w, orig_c)
                    out_log = (1, orig_h, orig_w, orig_c)
                    t_final, act_type, clip_fp = _consume_optional_passthrough_qdq(
                        raw_out, t_in, out_nhwc, None, logical_shape_hint=out_log,
                    )
                    t_op_out, post_lut = _split_rescaled_layout_output(t_in, t_final, act_type, clip_fp)
                    lname = node.name or f"nchw_to_nhwc_alias_{len(layers)}"
                    layers.append(LayerIR(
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
                    _emit_trailing_rescale_lut(lname, t_op_out, post_lut)
                    continue
                if perm == [0, 1, 3, 2]:
                    out_nhwc = (orig_w, orig_h, orig_c)
                    orig_hint = (1, orig_c, orig_w, orig_h)
                    t_final, act_type, clip_fp = _consume_optional_passthrough_qdq(raw_out, t_in, out_nhwc, orig_hint)
                    t_op_out, post_lut = _split_rescaled_layout_output(t_in, t_final, act_type, clip_fp)
                    lname = node.name or f"transpose_hw_{len(layers)}"
                    layers.append(LayerIR(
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
                    _emit_trailing_rescale_lut(lname, t_op_out, post_lut)
                    continue
                raise ValueError(f"Unsupported Transpose perm={perm} on 4D NCHW tensor {t_in.orig_nchw_shape}.")

            in_log = t_in.logical_shape or t_in.shape_nhwc
            rank = len(in_log)
            perm = [int(p) for p in perm_attr] if perm_attr is not None else list(reversed(range(rank)))
            out_log = tuple(int(in_log[p]) for p in perm)

            if perm == list(range(rank)):
                out_nhwc = _seq_logical_to_nhwc(out_log)
                t_final, act_type, clip_fp = _consume_optional_passthrough_qdq(
                    raw_out, t_in, out_nhwc, None, logical_shape_hint=out_log,
                )
                t_op_out, post_lut = _split_rescaled_layout_output(t_in, t_final, act_type, clip_fp)
                lname = node.name or f"transpose_id_{len(layers)}"
                layers.append(LayerIR(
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
                _emit_trailing_rescale_lut(lname, t_op_out, post_lut)

            elif rank >= 2 and perm == (list(range(rank - 2)) + [rank - 1, rank - 2]):
                # Last-two-dims swap `[..., M, N] -> [..., N, M]`:
                if _try_fold_into_matmul_rhs(t_in, raw_out):
                    continue

                batch_cnt = int(np.prod(in_log[:-2])) if rank > 2 else 1
                m_dim = int(in_log[-2])
                n_dim = int(in_log[-1])
                out_nhwc = _seq_logical_to_nhwc(out_log)
                in_h_t = batch_cnt if batch_cnt > 1 else 1
                in_w_t = m_dim
                out_h_t = batch_cnt if batch_cnt > 1 else 1
                out_w_t = n_dim
                if out_nhwc != (out_h_t, out_w_t, m_dim):
                    out_h_t, out_w_t = out_nhwc[0], out_nhwc[1]

                t_final, act_type, clip_fp = _consume_optional_passthrough_qdq(
                    raw_out, t_in, out_nhwc, None, logical_shape_hint=out_log,
                )
                t_op_out, post_lut = _split_rescaled_layout_output(t_in, t_final, act_type, clip_fp)
                lname = node.name or f"transpose_mat2d_{len(layers)}"
                layers.append(LayerIR(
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
                _emit_trailing_rescale_lut(lname, t_op_out, post_lut)

            elif rank == 4 and perm == [0, 2, 1, 3]:
                # 4D middle-dims swap `[B, D1, D2, C] -> [B, D2, D1, C]`:
                b_dim, d1_dim, d2_dim, c_dim = (int(x) for x in in_log)
                out_nhwc = (b_dim * d2_dim, d1_dim, c_dim)
                t_final, act_type, clip_fp = _consume_optional_passthrough_qdq(
                    raw_out, t_in, out_nhwc, None, logical_shape_hint=out_log,
                )
                t_op_out, post_lut = _split_rescaled_layout_output(t_in, t_final, act_type, clip_fp)
                lname = node.name or f"transpose_swapmid_{len(layers)}"
                layers.append(LayerIR(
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
                _emit_trailing_rescale_lut(lname, t_op_out, post_lut)

            elif rank == 4 and perm == [0, 2, 3, 1]:
                # 4D `[B, D1, D2, D3] -> [B, D2, D3, D1]` (e.g. fused `[B, S, H, D] -> [B, H, D, S]` on K!):
                b_dim, d1_dim, d2_dim, d3_dim = (int(x) for x in in_log)
                # First try `SWAP_MID` `[B, D1, D2, D3] -> [B, D2, D1, D3]` + fold `transpose_b=True` into `MatMul`!
                mid_k_name = f"{raw_out}__swapmid_{len(tensors)}"
                t_mid_k = TensorIR(
                    name          = mid_k_name,
                    shape_nhwc    = (b_dim * d2_dim, d1_dim, d3_dim),
                    dtype         = t_in.dtype,
                    quant_scheme  = t_in.quant_scheme,
                    scale         = t_in.scale.copy(),
                    zero_point    = int(t_in.zero_point),
                    logical_shape = (b_dim, d2_dim, d1_dim, d3_dim),
                )
                if _try_fold_into_matmul_rhs(t_mid_k, raw_out):
                    tensors[mid_k_name] = t_mid_k
                    layers.append(LayerIR(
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
                    continue

                # Standalone `[B, D1, D2*D3] -> [B, D2*D3, D1]` via `MAT2D` + zero-copy `FLATTEN_RESHAPE`:
                n_flat = d2_dim * d3_dim
                v_in_name = f"{raw_out}__vin_{len(tensors)}"
                tensors[v_in_name] = TensorIR(
                    name=v_in_name, shape_nhwc=(b_dim, d1_dim, n_flat), dtype=t_in.dtype,
                    quant_scheme=t_in.quant_scheme, scale=t_in.scale.copy(), zero_point=int(t_in.zero_point),
                    logical_shape=(b_dim, d1_dim, n_flat),
                )
                layers.append(LayerIR(
                    name=f"{node.name or 'trans'}_vin", op_type=OpType.FLATTEN_RESHAPE,
                    inputs=[t_in.name], output=v_in_name, in_dtype=t_in.dtype, out_dtype=t_in.dtype,
                    quant_scheme=t_in.quant_scheme, in_h=in_h, in_w=in_w, in_c=in_c,
                    out_h=b_dim, out_w=d1_dim, out_c=n_flat, in_zp=int(t_in.zero_point), out_zp=int(t_in.zero_point),
                ))
                v_tr_name = f"{raw_out}__vtr_{len(tensors)}"
                tensors[v_tr_name] = TensorIR(
                    name=v_tr_name, shape_nhwc=(b_dim, n_flat, d1_dim), dtype=t_in.dtype,
                    quant_scheme=t_in.quant_scheme, scale=t_in.scale.copy(), zero_point=int(t_in.zero_point),
                    logical_shape=(b_dim, n_flat, d1_dim),
                )
                layers.append(LayerIR(
                    name=node.name or f"transpose_0231_{len(layers)}", op_type=OpType.TRANSPOSE_2D,
                    inputs=[v_in_name], output=v_tr_name, in_dtype=t_in.dtype, out_dtype=t_in.dtype,
                    quant_scheme=t_in.quant_scheme, in_h=b_dim, in_w=d1_dim, in_c=n_flat,
                    out_h=b_dim, out_w=n_flat, out_c=d1_dim, in_zp=int(t_in.zero_point), out_zp=int(t_in.zero_point),
                    transpose_subop=TRANSPOSE_SUBOP_MAT2D, batch_count=b_dim,
                    in1_scale=float(t_in.scale.reshape(-1)[0]), out_scale=float(t_in.scale.reshape(-1)[0]),
                ))
                out_nhwc = (b_dim * d2_dim, d3_dim, d1_dim)
                t_final, act_type, clip_fp = _consume_optional_passthrough_qdq(
                    raw_out, tensors[v_tr_name], out_nhwc, None, logical_shape_hint=out_log,
                )
                t_op_out, post_lut = _split_rescaled_layout_output(tensors[v_tr_name], t_final, act_type, clip_fp)
                lname = f"{node.name or 'trans'}_vout"
                layers.append(LayerIR(
                    name=lname, op_type=OpType.FLATTEN_RESHAPE, inputs=[v_tr_name], output=t_op_out.name,
                    in_dtype=t_in.dtype, out_dtype=t_op_out.dtype, quant_scheme=t_op_out.quant_scheme,
                    in_h=b_dim, in_w=n_flat, in_c=d1_dim, out_h=out_nhwc[0], out_w=out_nhwc[1], out_c=out_nhwc[2],
                    in_zp=int(t_in.zero_point), out_zp=int(t_op_out.zero_point),
                ))
                _emit_trailing_rescale_lut(lname, t_op_out, post_lut)

            elif rank == 4 and perm == [0, 3, 1, 2]:
                # 4D `[B, D1, D2, C] -> [B, C, D1, D2]` (either NHWC->NCHW before spatial CNN, or `MAT2D`):
                b_dim, d1_dim, d2_dim, c_dim = (int(x) for x in in_log)
                lres_c = _get_logical_consumers(raw_out)
                spatial_4d_ops = {"Conv", "QLinearConv", "ConvTranspose", "QLinearConvTranspose", "MaxPool", "AveragePool", "GlobalAveragePool", "Resize", "Upsample"}
                if b_dim == 1 and lres_c is not None and lres_c[0] and all(u.op_type in spatial_4d_ops for u in lres_c[0]):
                    out_nhwc = (d1_dim, d2_dim, c_dim)
                    orig_hint = (1, c_dim, d1_dim, d2_dim)
                    t_final, act_type, clip_fp = _consume_optional_passthrough_qdq(raw_out, t_in, out_nhwc, orig_hint)
                    t_op_out, post_lut = _split_rescaled_layout_output(t_in, t_final, act_type, clip_fp)
                    lname = node.name or f"nhwc_to_nchw_alias_{len(layers)}"
                    layers.append(LayerIR(
                        name=lname, op_type=OpType.FLATTEN_RESHAPE, inputs=[t_in.name], output=t_op_out.name,
                        in_dtype=t_in.dtype, out_dtype=t_op_out.dtype, quant_scheme=t_op_out.quant_scheme,
                        in_h=in_h, in_w=in_w, in_c=in_c, out_h=d1_dim, out_w=d2_dim, out_c=c_dim,
                        in_zp=int(t_in.zero_point), out_zp=int(t_op_out.zero_point),
                    ))
                    _emit_trailing_rescale_lut(lname, t_op_out, post_lut)
                    continue

                m_flat = d1_dim * d2_dim
                v_in_name = f"{raw_out}__vin_{len(tensors)}"
                tensors[v_in_name] = TensorIR(
                    name=v_in_name, shape_nhwc=(b_dim, m_flat, c_dim), dtype=t_in.dtype,
                    quant_scheme=t_in.quant_scheme, scale=t_in.scale.copy(), zero_point=int(t_in.zero_point),
                    logical_shape=(b_dim, m_flat, c_dim),
                )
                layers.append(LayerIR(
                    name=f"{node.name or 'trans'}_vin", op_type=OpType.FLATTEN_RESHAPE,
                    inputs=[t_in.name], output=v_in_name, in_dtype=t_in.dtype, out_dtype=t_in.dtype,
                    quant_scheme=t_in.quant_scheme, in_h=in_h, in_w=in_w, in_c=in_c,
                    out_h=b_dim, out_w=m_flat, out_c=c_dim, in_zp=int(t_in.zero_point), out_zp=int(t_in.zero_point),
                ))
                v_tr_name = f"{raw_out}__vtr_{len(tensors)}"
                tensors[v_tr_name] = TensorIR(
                    name=v_tr_name, shape_nhwc=(b_dim, c_dim, m_flat), dtype=t_in.dtype,
                    quant_scheme=t_in.quant_scheme, scale=t_in.scale.copy(), zero_point=int(t_in.zero_point),
                    logical_shape=(b_dim, c_dim, m_flat),
                )
                layers.append(LayerIR(
                    name=node.name or f"transpose_0312_{len(layers)}", op_type=OpType.TRANSPOSE_2D,
                    inputs=[v_in_name], output=v_tr_name, in_dtype=t_in.dtype, out_dtype=t_in.dtype,
                    quant_scheme=t_in.quant_scheme, in_h=b_dim, in_w=m_flat, in_c=c_dim,
                    out_h=b_dim, out_w=c_dim, out_c=m_flat, in_zp=int(t_in.zero_point), out_zp=int(t_in.zero_point),
                    transpose_subop=TRANSPOSE_SUBOP_MAT2D, batch_count=b_dim,
                    in1_scale=float(t_in.scale.reshape(-1)[0]), out_scale=float(t_in.scale.reshape(-1)[0]),
                ))
                out_nhwc = (b_dim * c_dim, d1_dim, d2_dim)
                t_final, act_type, clip_fp = _consume_optional_passthrough_qdq(
                    raw_out, tensors[v_tr_name], out_nhwc, None, logical_shape_hint=out_log,
                )
                t_op_out, post_lut = _split_rescaled_layout_output(tensors[v_tr_name], t_final, act_type, clip_fp)
                lname = f"{node.name or 'trans'}_vout"
                layers.append(LayerIR(
                    name=lname, op_type=OpType.FLATTEN_RESHAPE, inputs=[v_tr_name], output=t_op_out.name,
                    in_dtype=t_in.dtype, out_dtype=t_op_out.dtype, quant_scheme=t_op_out.quant_scheme,
                    in_h=b_dim, in_w=c_dim, in_c=m_flat, out_h=out_nhwc[0], out_w=out_nhwc[1], out_c=out_nhwc[2],
                    in_zp=int(t_in.zero_point), out_zp=int(t_op_out.zero_point),
                ))
                _emit_trailing_rescale_lut(lname, t_op_out, post_lut)

            else:
                raise ValueError(f"Unsupported Transpose perm={perm} on shape {in_log} (node '{node.name}').")

        elif op in (*_NONLINEAR_OPS, "Relu", "Clip", "QLinearSigmoid", "QLinearLeakyRelu"):
            consumed_nodes.add(id(node))
            t_in = _ensure_row_major_tensor(tensors[alias_to_ir[node.input[0]]])
            in_h, in_w, in_c = t_in.shape_nhwc
            in_sc = float(t_in.scale.reshape(-1)[0])
            in_zp = int(t_in.zero_point)

            if op in ("QLinearSigmoid", "QLinearLeakyRelu"):
                q_out = node.output[0]
                out_sc_arr, out_zp_arr, out_dt = _get_qparams(node.input[3], node.input[4], q_out)
                t_out = _register_q_output(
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
                raw_out = node.output[0]
                raw_cons = consumers.get(raw_out, [])

                # Check composite SiLU (`x * Sigmoid(x)`) and HardSwish (`x * HardSigmoid(x)`) subgraphs!
                composite_mul_node: onnx.NodeProto | None = None
                mid_q_params: tuple[float, int, DType] | None = None

                if op in ("Sigmoid", "HardSigmoid"):
                    if len(raw_cons) == 1 and raw_cons[0].op_type == "Mul":
                        cand_mul = raw_cons[0]
                        other_inp = cand_mul.input[1] if cand_mul.input[0] == raw_out else cand_mul.input[0]
                        if alias_to_ir.get(other_inp) == t_in.name:
                            composite_mul_node = cand_mul
                    elif len(raw_cons) == 1 and raw_cons[0].op_type == "QuantizeLinear":
                        q_mid = raw_cons[0]
                        q_mid_cons = consumers.get(q_mid.output[0], [])
                        if len(q_mid_cons) == 1 and q_mid_cons[0].op_type == "DequantizeLinear":
                            dq_mid = q_mid_cons[0]
                            dq_mid_cons = consumers.get(dq_mid.output[0], [])
                            if len(dq_mid_cons) == 1 and dq_mid_cons[0].op_type == "Mul":
                                cand_mul = dq_mid_cons[0]
                                other_inp = cand_mul.input[1] if cand_mul.input[0] == dq_mid.output[0] else cand_mul.input[0]
                                if alias_to_ir.get(other_inp) == t_in.name:
                                    composite_mul_node = cand_mul
                                    m_sc_arr, m_zp_arr, m_dt = _get_qparams(
                                        q_mid.input[1],
                                        q_mid.input[2] if len(q_mid.input) > 2 else None,
                                        q_mid.output[0],
                                    )
                                    mid_q_params = (float(m_sc_arr.reshape(-1)[0]), _scalar_zp(m_zp_arr, q_mid.output[0]), m_dt)
                                    consumed_nodes.add(id(q_mid))
                                    consumed_nodes.add(id(dq_mid))

                if composite_mul_node is not None:
                    consumed_nodes.add(id(composite_mul_node))
                    gate_fn = _make_nonlinear_fn(node)
                    t_out, act_type, clip_fp, _ = _consume_output_qdq_and_activation(
                        composite_mul_node.output[0],
                        orig_nchw_hint     = t_in.orig_nchw_shape,
                        fallback_nhwc      = t_in.shape_nhwc,
                        logical_shape_hint = t_in.logical_shape,
                    )
                    out_sc = float(t_out.scale.reshape(-1)[0])
                    out_zp = int(t_out.zero_point)
                    cmin, cmax = _compute_clamp_bounds_for_dtype(t_out.dtype, act_type, out_sc, out_zp, clip_fp)
                    if mid_q_params is not None:
                        m_sc, m_zp, m_dt = mid_q_params
                        m_qmin, m_qmax = m_dt.qmin_qmax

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
                        lo_v = float(_eval_const_fp(node.input[1]).reshape(-1)[0]) if len(node.input) > 1 and _is_const_expr(node.input[1]) else -np.inf
                        hi_v = float(_eval_const_fp(node.input[2]).reshape(-1)[0]) if len(node.input) > 2 and _is_const_expr(node.input[2]) else np.inf
                        base_fn = lambda x, lo=lo_v, hi=hi_v: np.clip(x, lo, hi)
                    t_out, act_type, clip_fp = _consume_optional_passthrough_qdq(
                        raw_out, t_in, t_in.shape_nhwc, t_in.orig_nchw_shape, logical_shape_hint=t_in.logical_shape,
                    )
                    out_sc = float(t_out.scale.reshape(-1)[0])
                    out_zp = int(t_out.zero_point)
                    cmin, cmax = _compute_clamp_bounds_for_dtype(t_out.dtype, act_type, out_sc, out_zp, clip_fp)
                    lut = build_lut_256(base_fn, t_in.dtype, in_sc, in_zp, t_out.dtype, out_sc, out_zp, cmin, cmax)
                else:
                    base_fn = _make_nonlinear_fn(node)
                    post_nl_reshape: tuple[tuple[int, int, int], tuple[int, ...], str] | None = None
                    if any(c.op_type == "QuantizeLinear" for c in raw_cons) or (
                        len(raw_cons) == 1 and raw_cons[0].op_type in ("Relu", "Clip")
                    ):
                        t_out, act_type, clip_fp, _ = _consume_output_qdq_and_activation(
                            raw_out,
                            orig_nchw_hint     = t_in.orig_nchw_shape,
                            fallback_nhwc      = t_in.shape_nhwc,
                            logical_shape_hint = t_in.logical_shape,
                        )
                        out_sc = float(t_out.scale.reshape(-1)[0])
                        out_zp = int(t_out.zero_point)
                        cmin, cmax = _compute_clamp_bounds_for_dtype(t_out.dtype, act_type, out_sc, out_zp, clip_fp)
                    elif (
                        t_in.orig_nchw_shape is None and
                        raw_out not in graph_out_names and
                        len(raw_cons) == 1 and
                        raw_cons[0].op_type in ("Reshape", "Flatten", "Squeeze", "Unsqueeze") and
                        raw_cons[0].output[0] in shapes and
                        any(c.op_type == "QuantizeLinear" for c in consumers.get(raw_cons[0].output[0], []))
                    ):
                        # `Gelu/Act -> Reshape -> QuantizeLinear` (from ORT `MatMulAddFusion` before 3D Gemm):
                        r_post = raw_cons[0]
                        consumed_nodes.add(id(r_post))
                        r_log = tuple(int(d) for d in shapes[r_post.output[0]])
                        r_nhwc = _seq_logical_to_nhwc(r_log)
                        t_r_out, act_type, clip_fp, _ = _consume_output_qdq_and_activation(
                            r_post.output[0],
                            orig_nchw_hint     = None,
                            fallback_nhwc      = r_nhwc,
                            logical_shape_hint = r_log,
                        )
                        out_sc = float(t_r_out.scale.reshape(-1)[0])
                        out_zp = int(t_r_out.zero_point)
                        cmin, cmax = _compute_clamp_bounds_for_dtype(t_r_out.dtype, act_type, out_sc, out_zp, clip_fp)
                        pre_r_lut_name = f"{raw_out}__lut_q_{len(tensors)}"
                        t_out = TensorIR(
                            name          = pre_r_lut_name,
                            shape_nhwc    = t_in.shape_nhwc,
                            dtype         = t_r_out.dtype,
                            quant_scheme  = t_r_out.quant_scheme,
                            scale         = t_r_out.scale.copy(),
                            zero_point    = out_zp,
                            logical_shape = t_in.logical_shape,
                        )
                        tensors[pre_r_lut_name] = t_out
                        post_nl_reshape = (r_nhwc, r_log, t_r_out.name)
                    else:
                        # Unquantized exit nonlinear op: fit affine INT8/UINT8 range over all 256 input codes.
                        raw_codes = np.arange(256, dtype=np.uint8)
                        q_probe = raw_codes.astype(np.float64) if t_in.dtype == DType.UINT8 else raw_codes.view(np.int8).astype(np.float64)
                        y_probe = np.asarray(base_fn((q_probe - float(in_zp)) * float(in_sc)), dtype=np.float64)
                        y_lo, y_hi = min(0.0, float(np.min(y_probe))), max(0.0, float(np.max(y_probe)))
                        out_dt = t_in.dtype
                        cmin, cmax = out_dt.qmin_qmax
                        out_sc = max((y_hi - y_lo) / 255.0, 1e-6)
                        out_zp = int(np.clip(round(-y_lo / out_sc) + cmin, cmin, cmax))
                        t_out = TensorIR(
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
                        tensors[raw_out] = t_out
                        alias_to_ir[raw_out] = raw_out
                    lut = build_lut_256(base_fn, t_in.dtype, in_sc, in_zp, t_out.dtype, out_sc, out_zp, cmin, cmax)

            layers.append(LayerIR(
                name         = node.name or f"lut_{len(layers)}",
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
                layers.append(LayerIR(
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

        elif op in ("Add", "Mul", "Sub", "Div", "QLinearAdd", "QLinearMul"):
            # Check decomposed RMSNorm anchored at `Mul(x, x)` before consuming as elementwise Mul!
            if (
                op == "Mul" and
                not _is_const_expr(node.input[0]) and
                not _is_const_expr(node.input[1]) and
                alias_to_ir.get(node.input[0]) == alias_to_ir.get(node.input[1]) and
                node.input[0] in alias_to_ir
            ):
                t_cand_rms = _ensure_row_major_tensor(tensors[alias_to_ir[node.input[0]]])
                rms_m = _try_match_decomposed_rmsnorm(node, t_cand_rms)
                if rms_m is not None:
                    eps_val, gamma_arr, tail_out, sub_ids = rms_m
                    consumed_nodes.update(sub_ids)
                    _emit_norm_layer(
                        lname        = node.name or f"rmsnorm_{len(layers)}",
                        is_rms       = True,
                        t_src        = t_cand_rms,
                        eps_val      = eps_val,
                        gamma_arr    = gamma_arr,
                        beta_arr     = None,
                        raw_out_name = tail_out,
                    )
                    continue

            consumed_nodes.add(id(node))

            # Handle scalar & non-scalar constant arithmetic (`x + c`, `x - c`, `x * c`, `x / c`)!
            if op in ("Add", "Mul", "Sub", "Div") and (
                _is_const_expr(node.input[0]) ^ _is_const_expr(node.input[1])
            ):
                lhs_const = _is_const_expr(node.input[0])
                const_inp_name = node.input[0] if lhs_const else node.input[1]
                c_arr = _eval_const_fp(const_inp_name)
                dyn_name = node.input[1] if lhs_const else node.input[0]
                if c_arr.size == 1:
                    c_val = float(c_arr.reshape(-1)[0])
                    t_in = _ensure_row_major_tensor(tensors[alias_to_ir[dyn_name]])
                    in_h, in_w, in_c = t_in.shape_nhwc
                    in_sc = float(t_in.scale.reshape(-1)[0])
                    in_zp = int(t_in.zero_point)
                    t_out, act_type, clip_fp, _ = _consume_output_qdq_and_activation(
                        node.output[0], t_in.orig_nchw_shape, t_in.shape_nhwc, logical_shape_hint=t_in.logical_shape,
                    )
                    out_sc = float(t_out.scale.reshape(-1)[0])
                    out_zp = int(t_out.zero_point)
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
                    layers.append(LayerIR(
                        name         = node.name or f"scalar_lut_{len(layers)}",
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
                    continue

                # Non-scalar constant tensor in `Add` / `Mul` / `Sub(x, c)` (e.g. ViT `pos_embed` `[1, S, C]`):
                if op in ("Add", "Mul") or (op == "Sub" and not lhs_const):
                    t_in1 = _ensure_row_major_tensor(tensors[alias_to_ir[dyn_name]])
                    in_c_dyn = t_in1.shape_nhwc[2]
                    if t_in1.orig_nchw_shape is None and c_arr.size == in_c_dyn and c_arr.shape[-1] == in_c_dyn:
                        t_in2 = _materialize_const_tensor(
                            const_inp_name, (1, 1, in_c_dyn), (1, 1, in_c_dyn), None, t_in1.dtype, negate=(op == "Sub"),
                        )
                    elif t_in1.orig_nchw_shape is not None and c_arr.size == in_c_dyn and (
                        c_arr.ndim == 1 or (c_arr.ndim == 4 and c_arr.shape == (1, in_c_dyn, 1, 1))
                    ):
                        t_in2 = _materialize_const_tensor(
                            const_inp_name, (1, 1, in_c_dyn), (1, in_c_dyn, 1, 1), None, t_in1.dtype, negate=(op == "Sub"),
                        )
                    else:
                        t_in2 = _materialize_const_tensor(
                            const_inp_name, t_in1.shape_nhwc, t_in1.logical_shape, t_in1.orig_nchw_shape,
                            t_in1.dtype, negate=(op == "Sub"),
                        )
                    is_mul = (op == "Mul")
                else:
                    raise ValueError(f"Unsupported non-scalar '{op}' on node '{node.name}'.")
            else:
                if op not in ("Add", "Mul", "QLinearAdd", "QLinearMul"):
                    raise ValueError(f"Unsupported non-scalar '{op}' on node '{node.name}'.")

                if op in ("QLinearAdd", "QLinearMul"):
                    t_in1 = _ensure_row_major_tensor(tensors[alias_to_ir[node.input[0]]])
                    t_in2 = _ensure_row_major_tensor(tensors[alias_to_ir[node.input[3]]])
                    q_out = node.output[0]
                    out_sc_arr, out_zp_arr, out_dt = _get_qparams(node.input[6], node.input[7], q_out)
                    is_mul = (op == "QLinearMul")
                else:
                    t_in1 = _ensure_row_major_tensor(tensors[alias_to_ir[node.input[0]]])
                    t_in2 = _ensure_row_major_tensor(tensors[alias_to_ir[node.input[1]]])
                    is_mul = (op == "Mul")

            bcast_in2 = False
            post_elem_reshape: tuple[tuple[int, int, int], tuple[int, ...] | None] | None = None
            if t_in1.shape_nhwc != t_in2.shape_nhwc:
                if t_in2.shape_nhwc[:2] == (1, 1) and t_in2.shape_nhwc[2] == t_in1.shape_nhwc[2]:
                    bcast_in2 = True
                elif t_in1.shape_nhwc[:2] == (1, 1) and t_in1.shape_nhwc[2] == t_in2.shape_nhwc[2]:
                    t_in1, t_in2 = t_in2, t_in1
                    bcast_in2 = True
                elif (
                    t_in1.orig_nchw_shape is None and
                    t_in2.orig_nchw_shape is None and
                    t_in2.shape_nhwc[0] == 1 and
                    t_in1.shape_nhwc[0] > 1 and
                    t_in1.shape_nhwc[1:] == t_in2.shape_nhwc[1:] and
                    (t_in1.shape_nhwc[1] * t_in1.shape_nhwc[2]) <= 65535
                ):
                    # 4D head-broadcast e.g. `[1, H, S, S] + [1, 1, S, S]`: view as `(1, H, S*S)` + `(1, 1, S*S)`.
                    h_b = t_in1.shape_nhwc[0]
                    flat_c = t_in1.shape_nhwc[1] * t_in1.shape_nhwc[2]
                    orig_target = (t_in1.shape_nhwc, t_in1.logical_shape)
                    v1_name = f"{t_in1.name}__hb1_{len(tensors)}"
                    v2_name = f"{t_in2.name}__hb2_{len(tensors)}"
                    tensors[v1_name] = TensorIR(
                        name=v1_name, shape_nhwc=(1, h_b, flat_c), dtype=t_in1.dtype,
                        quant_scheme=t_in1.quant_scheme, scale=t_in1.scale.copy(), zero_point=int(t_in1.zero_point),
                        logical_shape=(1, h_b, flat_c),
                    )
                    tensors[v2_name] = TensorIR(
                        name=v2_name, shape_nhwc=(1, 1, flat_c), dtype=t_in2.dtype,
                        quant_scheme=t_in2.quant_scheme, scale=t_in2.scale.copy(), zero_point=int(t_in2.zero_point),
                        logical_shape=(1, 1, flat_c),
                    )
                    layers.append(LayerIR(
                        name=f"{node.name or 'elem'}_hb_in1", op_type=OpType.FLATTEN_RESHAPE,
                        inputs=[t_in1.name], output=v1_name, in_dtype=t_in1.dtype, out_dtype=t_in1.dtype,
                        quant_scheme=t_in1.quant_scheme, in_h=t_in1.shape_nhwc[0], in_w=t_in1.shape_nhwc[1], in_c=t_in1.shape_nhwc[2],
                        out_h=1, out_w=h_b, out_c=flat_c, in_zp=int(t_in1.zero_point), out_zp=int(t_in1.zero_point),
                    ))
                    layers.append(LayerIR(
                        name=f"{node.name or 'elem'}_hb_in2", op_type=OpType.FLATTEN_RESHAPE,
                        inputs=[t_in2.name], output=v2_name, in_dtype=t_in2.dtype, out_dtype=t_in2.dtype,
                        quant_scheme=t_in2.quant_scheme, in_h=t_in2.shape_nhwc[0], in_w=t_in2.shape_nhwc[1], in_c=t_in2.shape_nhwc[2],
                        out_h=1, out_w=1, out_c=flat_c, in_zp=int(t_in2.zero_point), out_zp=int(t_in2.zero_point),
                    ))
                    t_in1, t_in2 = tensors[v1_name], tensors[v2_name]
                    bcast_in2 = True
                    post_elem_reshape = orig_target
                else:
                    raise ValueError(
                        f"Elementwise {op} '{node.name}' shape mismatch: {t_in1.shape_nhwc} vs {t_in2.shape_nhwc}."
                    )

            in_h, in_w, in_c = t_in1.shape_nhwc
            if op in ("QLinearAdd", "QLinearMul"):
                t_out = _register_q_output(
                    q_out, out_dt, float(out_sc_arr.reshape(-1)[0]),
                    _scalar_zp(out_zp_arr, q_out), t_in1.shape_nhwc, t_in1.orig_nchw_shape,
                    logical_shape_hint=t_in1.logical_shape,
                )
                act_type, clip_fp, direct_nl = ActType.NONE, None, None
            else:
                t_out, act_type, clip_fp, direct_nl = _consume_output_qdq_and_activation(
                    node.output[0],
                    orig_nchw_hint     = t_in1.orig_nchw_shape,
                    fallback_nhwc      = t_in1.shape_nhwc,
                    logical_shape_hint = t_in1.logical_shape,
                )

            elem_out_name = t_out.name
            if post_elem_reshape is not None:
                orig_nhwc_r, orig_log_r = post_elem_reshape
                pre_r_name = f"{t_out.name}__hb_flat_{len(tensors)}"
                tensors[pre_r_name] = TensorIR(
                    name=pre_r_name, shape_nhwc=t_in1.shape_nhwc, dtype=t_out.dtype,
                    quant_scheme=t_out.quant_scheme, scale=t_out.scale.copy(), zero_point=int(t_out.zero_point),
                    logical_shape=t_in1.logical_shape,
                )
                t_out.shape_nhwc = orig_nhwc_r
                t_out.logical_shape = orig_log_r
                elem_out_name = pre_r_name

            s1 = float(t_in1.scale.reshape(-1)[0])
            s2 = float(t_in2.scale.reshape(-1)[0])
            sy = float(t_out.scale.reshape(-1)[0])
            out_zp = int(t_out.zero_point)
            clamp_min, clamp_max = _compute_clamp_bounds_for_dtype(t_out.dtype, act_type, sy, out_zp, clip_fp)

            if is_mul:
                m_mul, r_mul = quantize_multiplier(np.array([(s1 * s2) / sy], dtype=np.float64))
                layers.append(LayerIR(
                    name               = node.name or f"mul_{len(layers)}",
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
                layers.append(LayerIR(
                    name               = node.name or f"add_{len(layers)}",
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
                    in1_scale          = s1,
                    in2_scale          = s2,
                    out_scale          = sy,
                ))
            if post_elem_reshape is not None:
                layers.append(LayerIR(
                    name=f"{node.name or 'elem'}_hb_out", op_type=OpType.FLATTEN_RESHAPE,
                    inputs=[elem_out_name], output=t_out.name, in_dtype=t_out.dtype, out_dtype=t_out.dtype,
                    quant_scheme=t_out.quant_scheme, in_h=in_h, in_w=in_w, in_c=in_c,
                    out_h=t_out.shape_nhwc[0], out_w=t_out.shape_nhwc[1], out_c=t_out.shape_nhwc[2],
                    in_zp=out_zp, out_zp=out_zp,
                ))
            _emit_post_direct_lut_if_needed(t_out, direct_nl, t_in1.orig_nchw_shape)

        elif op in ("Concat", "QLinearConcat"):
            consumed_nodes.add(id(node))
            axis_raw = int(_get_attr(node, "axis", 1))
            raw_inputs = [node.input[i] for i in range(2, len(node.input), 3)] if op == "QLinearConcat" else [inp for inp in node.input if inp]
            if not raw_inputs:
                raise ValueError(f"Concat '{node.name}' has no inputs.")

            dyn_ref: TensorIR | None = None
            for rinp in raw_inputs:
                if rinp in alias_to_ir:
                    dyn_ref = _ensure_row_major_tensor(tensors[alias_to_ir[rinp]])
                    break
            if dyn_ref is None:
                raise ValueError(f"Concat '{node.name}' requires at least one dynamic activation input.")

            in_tensors: list[TensorIR] = []
            for rinp in raw_inputs:
                if rinp in alias_to_ir:
                    in_tensors.append(_ensure_row_major_tensor(tensors[alias_to_ir[rinp]]))
                elif _is_const_expr(rinp):
                    c_sh = _const_expr_shape(rinp)
                    if dyn_ref.orig_nchw_shape is not None and len(c_sh) == 4:
                        c_nhwc, c_orig = _onnx_shape_to_nhwc(c_sh, nchw_4d=True)
                    else:
                        c_nhwc, c_orig = _seq_logical_to_nhwc(c_sh), None
                    in_tensors.append(_materialize_const_tensor(rinp, c_nhwc, c_sh, c_orig, dyn_ref.dtype))
                else:
                    raise ValueError(f"Unresolved Concat input '{rinp}' on '{node.name}'.")

            t0 = dyn_ref
            if t0.orig_nchw_shape is not None:
                rank = 4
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
                in_log0 = t0.logical_shape or t0.shape_nhwc
                rank = len(in_log0)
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

            out_dims = list(in_tensors[0].shape_nhwc)
            out_dims[nhwc_axis] = sum(t.shape_nhwc[nhwc_axis] for t in in_tensors)
            out_nhwc = (int(out_dims[0]), int(out_dims[1]), int(out_dims[2]))
            orig_nchw = (1, out_nhwc[2], out_nhwc[0], out_nhwc[1]) if t0.orig_nchw_shape is not None else None
            if orig_nchw is not None:
                out_log_c: tuple[int, ...] = orig_nchw
            else:
                base_log = list(in_tensors[0].logical_shape or in_tensors[0].shape_nhwc)
                base_log[norm_axis] = sum(int((t.logical_shape or t.shape_nhwc)[norm_axis]) for t in in_tensors)
                out_log_c = tuple(base_log)

            raw_out = node.output[0]
            if op == "QLinearConcat":
                out_sc_arr, out_zp_arr, out_dt = _get_qparams(node.input[0], node.input[1], raw_out)
                t_out = _register_q_output(
                    raw_out, out_dt, float(out_sc_arr.reshape(-1)[0]),
                    _scalar_zp(out_zp_arr, raw_out), out_nhwc, orig_nchw, logical_shape_hint=out_log_c,
                )
                act_type, clip_fp = ActType.NONE, None
            else:
                t_out, act_type, clip_fp = _consume_optional_passthrough_qdq(
                    raw_out, t0, out_nhwc, orig_nchw, logical_shape_hint=out_log_c,
                )

            out_sc = float(t_out.scale.reshape(-1)[0])
            out_zp = int(t_out.zero_point)
            cmin, cmax = _compute_clamp_bounds_for_dtype(t_out.dtype, act_type, out_sc, out_zp, clip_fp)

            running_off = 0
            for b_idx, tb in enumerate(in_tensors):
                bh, bw, bc = tb.shape_nhwc
                b_sc = float(tb.scale.reshape(-1)[0])
                b_zp = int(tb.zero_point)
                needs_lut = (
                    tb.dtype != t_out.dtype or
                    b_zp != out_zp or
                    not np.isclose(b_sc, out_sc, rtol=1e-5, atol=1e-7) or
                    act_type != ActType.NONE
                )
                lut = (
                    build_lut_256(lambda x: x, tb.dtype, b_sc, b_zp, t_out.dtype, out_sc, out_zp, cmin, cmax)
                    if needs_lut else None
                )
                layers.append(LayerIR(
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

        elif op in ("Slice", "Gather"):
            consumed_nodes.add(id(node))
            t_in = _ensure_row_major_tensor(tensors[alias_to_ir[node.input[0]]])
            in_h, in_w, in_c = t_in.shape_nhwc

            if t_in.orig_nchw_shape is not None:
                rank = 4
                log_dims = [1, in_c, in_h, in_w]
            else:
                in_log_s = t_in.logical_shape or t_in.shape_nhwc
                rank = len(in_log_s)
                log_dims = [int(d) for d in in_log_s]

            drop_gather_axis: int | None = None
            if op == "Gather":
                if node.input[1] not in consts:
                    raise ValueError(f"Gather '{node.name}' requires constant indices.")
                idx_arr = np.asarray(consts[node.input[1]], dtype=np.int64)
                g_ax = int(_get_attr(node, "axis", 0))
                nax_g = g_ax + rank if g_ax < 0 else g_ax
                dim_g = log_dims[nax_g]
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
                    ends_raw = [idx_flat[-1] + 1]
                    axes_raw = [nax_g]
                    steps_raw = [step_g]
                else:
                    raise ValueError(f"Empty Gather indices on '{node.name}'.")
            elif len(node.input) >= 3:
                starts_raw = [int(v) for v in consts[node.input[1]].reshape(-1)]
                ends_raw = [int(v) for v in consts[node.input[2]].reshape(-1)]
                axes_raw = (
                    [int(v) for v in consts[node.input[3]].reshape(-1)]
                    if len(node.input) > 3 and node.input[3] else list(range(len(starts_raw)))
                )
                steps_raw = (
                    [int(v) for v in consts[node.input[4]].reshape(-1)]
                    if len(node.input) > 4 and node.input[4] else [1] * len(starts_raw)
                )
            else:
                starts_raw = [int(v) for v in _get_attr(node, "starts", [])]
                ends_raw = [int(v) for v in _get_attr(node, "ends", [])]
                axes_raw = [int(v) for v in _get_attr(node, "axes", list(range(len(starts_raw))))]
                steps_raw = [1] * len(starts_raw)

            s_map = {a: (0, log_dims[a], 1) for a in range(rank)}
            for st, en, ax, sp in zip(starts_raw, ends_raw, axes_raw, steps_raw):
                nax = ax + rank if ax < 0 else ax
                if sp <= 0:
                    raise ValueError(f"Negative/zero Slice step {sp} is unsupported on '{node.name}'.")
                dim_len = log_dims[nax]
                st_n = st + dim_len if st < 0 else st
                en_n = en + dim_len if en < 0 else en
                st_c = max(0, min(st_n, dim_len))
                en_c = max(0, min(en_n, dim_len))
                s_map[nax] = (st_c, en_c, sp)

            if t_in.orig_nchw_shape is not None:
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

            out_h = max(0, (h1 - h0 + hs - 1) // hs)
            out_w = max(0, (w1 - w0 + ws - 1) // ws)
            out_c = max(0, (c1 - c0 + cs - 1) // cs)
            out_nhwc = (out_h, out_w, out_c)
            orig_nchw = (1, out_c, out_h, out_w) if (t_in.orig_nchw_shape is not None and drop_gather_axis is None) else None
            out_log_dims = [max(0, (s_map[a][1] - s_map[a][0] + s_map[a][2] - 1) // s_map[a][2]) for a in range(rank)]
            if drop_gather_axis is not None:
                out_log_dims.pop(drop_gather_axis)
            out_log_sl = tuple(out_log_dims) if out_log_dims else (1,)

            t_final, act_type, clip_fp = _consume_optional_passthrough_qdq(
                node.output[0], t_in, out_nhwc, orig_nchw, logical_shape_hint=out_log_sl,
            )
            t_op_out, post_lut = _split_rescaled_layout_output(t_in, t_final, act_type, clip_fp)
            lname = node.name or f"slice_{len(layers)}"
            layers.append(LayerIR(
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
            _emit_trailing_rescale_lut(lname, t_op_out, post_lut)

        elif op == "Split":
            consumed_nodes.add(id(node))
            t_in = _ensure_row_major_tensor(tensors[alias_to_ir[node.input[0]]])
            in_h, in_w, in_c = t_in.shape_nhwc
            in_log_sp = t_in.orig_nchw_shape if t_in.orig_nchw_shape is not None else (t_in.logical_shape or t_in.shape_nhwc)
            rank_sp = len(in_log_sp)
            axis_sp = int(_get_attr(node, "axis", 0))
            nax_sp = axis_sp + rank_sp if axis_sp < 0 else axis_sp
            dim_sp = int(in_log_sp[nax_sp])
            out_names_sp = [o for o in node.output if o]
            num_outs_sp = len(out_names_sp)
            if len(node.input) > 1 and node.input[1] and node.input[1] in consts:
                split_sizes = [int(v) for v in consts[node.input[1]].reshape(-1)]
            elif _get_attr(node, "split", None) is not None:
                split_sizes = [int(v) for v in _get_attr(node, "split")]
            else:
                num_outputs_attr = int(_get_attr(node, "num_outputs", num_outs_sp))
                chunk_sp = (dim_sp + num_outputs_attr - 1) // num_outputs_attr
                split_sizes = [min(chunk_sp, max(0, dim_sp - i * chunk_sp)) for i in range(num_outs_sp)]

            cur_off = 0
            for idx_sp, (out_sp, sz_sp) in enumerate(zip(out_names_sp, split_sizes)):
                s_map = {a: (0, int(in_log_sp[a])) for a in range(rank_sp)}
                s_map[nax_sp] = (cur_off, cur_off + sz_sp)
                cur_off += sz_sp
                if t_in.orig_nchw_shape is not None:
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

                oh_s, ow_s, oc_s = h1 - h0, w1 - w0, c1 - c0
                out_nhwc_s = (oh_s, ow_s, oc_s)
                orig_nchw_s = (1, oc_s, oh_s, ow_s) if t_in.orig_nchw_shape is not None else None
                out_log_s = list(in_log_sp)
                out_log_s[nax_sp] = sz_sp
                t_fin_s, act_s, clip_s = _consume_optional_passthrough_qdq(
                    out_sp, t_in, out_nhwc_s, orig_nchw_s, logical_shape_hint=tuple(out_log_s),
                )
                t_op_s, post_lut_s = _split_rescaled_layout_output(t_in, t_fin_s, act_s, clip_s)
                lname_s = f"{node.name or 'split'}_{idx_sp}"
                layers.append(LayerIR(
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
                _emit_trailing_rescale_lut(lname_s, t_op_s, post_lut_s)

        elif op == "Pad":
            consumed_nodes.add(id(node))
            mode_attr = _get_attr(node, "mode", "constant")
            if isinstance(mode_attr, bytes):
                mode_attr = mode_attr.decode("utf-8")
            if str(mode_attr).lower() != "constant":
                raise ValueError(f"Only constant Pad mode is supported, got '{mode_attr}' on '{node.name}'.")

            t_in = _ensure_row_major_tensor(tensors[alias_to_ir[node.input[0]]])
            in_h, in_w, in_c = t_in.shape_nhwc
            in_sc = float(t_in.scale.reshape(-1)[0])
            in_zp = int(t_in.zero_point)
            in_log_p = t_in.orig_nchw_shape if t_in.orig_nchw_shape is not None else (t_in.logical_shape or t_in.shape_nhwc)
            rank = len(in_log_p)

            if len(node.input) >= 2 and node.input[1]:
                pads_raw = [int(v) for v in consts[node.input[1]].reshape(-1)]
            else:
                pads_raw = [int(v) for v in _get_attr(node, "pads", [0] * (2 * rank))]

            if len(node.input) >= 4 and node.input[3]:
                axes_p = [int(v) for v in consts[node.input[3]].reshape(-1)]
                full_pads = [0] * (2 * rank)
                for idx_a, ax in enumerate(axes_p):
                    nax = ax + rank if ax < 0 else ax
                    full_pads[nax] = pads_raw[idx_a]
                    full_pads[rank + nax] = pads_raw[len(axes_p) + idx_a]
                pads_raw = full_pads

            if t_in.orig_nchw_shape is not None:
                pad_c0, pad_h0, pad_w0 = pads_raw[1], pads_raw[2], pads_raw[3]
                pad_c1, pad_h1, pad_w1 = pads_raw[5], pads_raw[6], pads_raw[7]
            elif rank == 2:
                pad_c0, pad_c1 = pads_raw[1], pads_raw[3]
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
                cval_arr = consts.get(cval_name)
                if cval_arr is not None and not np.issubdtype(cval_arr.dtype, np.floating):
                    pad_byte = int(cval_arr.reshape(-1)[0]) & 0xFF
                elif _is_const_expr(cval_name):
                    fp_pad = float(_eval_const_fp(cval_name).reshape(-1)[0])
                    qmin, qmax = t_in.dtype.qmin_qmax
                    q_pad = int(np.clip(np.rint(fp_pad / in_sc) + in_zp, qmin, qmax))
                    pad_byte = q_pad & 0xFF

            out_h = in_h + pad_h0 + pad_h1
            out_w = in_w + pad_w0 + pad_w1
            out_c = in_c + pad_c0 + pad_c1
            out_nhwc = (out_h, out_w, out_c)
            orig_nchw = (1, out_c, out_h, out_w) if t_in.orig_nchw_shape is not None else None
            out_log_p = orig_nchw if orig_nchw is not None else tuple(
                int(in_log_p[i]) + pads_raw[i] + pads_raw[rank + i] for i in range(rank)
            )

            t_final, act_type, clip_fp = _consume_optional_passthrough_qdq(
                node.output[0], t_in, out_nhwc, orig_nchw, logical_shape_hint=out_log_p,
            )
            t_op_out, post_lut = _split_rescaled_layout_output(t_in, t_final, act_type, clip_fp)
            lname = node.name or f"pad_{len(layers)}"
            layers.append(LayerIR(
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
                in_zp        = in_zp,
                out_zp       = int(t_op_out.zero_point),
                in1_scale    = in_sc,
                out_scale    = float(t_op_out.scale.reshape(-1)[0]),
            ))
            _emit_trailing_rescale_lut(lname, t_op_out, post_lut)

        elif op in ("Resize", "Upsample"):
            consumed_nodes.add(id(node))
            mode_attr = _get_attr(node, "mode", "nearest")
            if isinstance(mode_attr, bytes):
                mode_attr = mode_attr.decode("utf-8")
            if str(mode_attr).lower() != "nearest":
                raise ValueError(f"Resize '{node.name}' mode='{mode_attr}' unsupported in Phase 1 (expected 'nearest').")

            t_in = _ensure_row_major_tensor(tensors[alias_to_ir[node.input[0]]])
            in_h, in_w, in_c = t_in.shape_nhwc

            sh = sw = 0
            if op == "Upsample":
                sc_arr = consts.get(node.input[1]) if len(node.input) > 1 else np.asarray(_get_attr(node, "scales", [1, 1, 1, 1]))
                sh, sw = int(round(float(sc_arr[-2]))), int(round(float(sc_arr[-1])))
            else:
                if len(node.input) >= 4 and node.input[3] and node.input[3] in consts:
                    sz_arr = [int(v) for v in consts[node.input[3]].reshape(-1)]
                    if sz_arr[-2] % in_h != 0 or sz_arr[-1] % in_w != 0:
                        raise ValueError(f"Resize '{node.name}' sizes {sz_arr} must be integer multiples of ({in_h}, {in_w}).")
                    sh, sw = sz_arr[-2] // in_h, sz_arr[-1] // in_w
                elif len(node.input) >= 3 and node.input[2] and node.input[2] in consts:
                    sc_arr = [float(v) for v in consts[node.input[2]].reshape(-1)]
                    if len(sc_arr) >= 2:
                        sh, sw = int(round(sc_arr[-2])), int(round(sc_arr[-1]))
                elif len(node.input) == 2 and node.input[1] in consts:
                    sc_arr = [float(v) for v in consts[node.input[1]].reshape(-1)]
                    sh, sw = int(round(sc_arr[-2])), int(round(sc_arr[-1]))

            if sh <= 0 or sw <= 0:
                raise ValueError(f"Invalid Resize integer scales ({sh}, {sw}) on '{node.name}'.")

            out_h, out_w = in_h * sh, in_w * sw
            out_nhwc = (out_h, out_w, in_c)
            t_final, act_type, clip_fp = _consume_optional_passthrough_qdq(
                node.output[0], t_in, out_nhwc, (1, in_c, out_h, out_w),
            )
            t_op_out, post_lut = _split_rescaled_layout_output(t_in, t_final, act_type, clip_fp)
            lname = node.name or f"resize_{len(layers)}"
            layers.append(LayerIR(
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
            _emit_trailing_rescale_lut(lname, t_op_out, post_lut)

        elif op == "Softmax":
            consumed_nodes.add(id(node))
            t_in = _ensure_row_major_tensor(tensors[alias_to_ir[node.input[0]]])
            in_h, in_w, in_c = t_in.shape_nhwc
            in_sc = float(t_in.scale.reshape(-1)[0])
            in_zp = int(t_in.zero_point)
            in_log_sm = t_in.orig_nchw_shape if t_in.orig_nchw_shape is not None else (t_in.logical_shape or t_in.shape_nhwc)
            rank_sm = len(in_log_sm)
            default_sm_axis = -1 if opset_version >= 13 else 1
            axis_sm = int(_get_attr(node, "axis", default_sm_axis))
            norm_sm = axis_sm + rank_sm if axis_sm < 0 else axis_sm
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

            raw_out = node.output[0]
            out_cons = consumers.get(raw_out, [])
            if any(c.op_type == "QuantizeLinear" for c in out_cons):
                t_out, act_type, clip_fp, _ = _consume_output_qdq_and_activation(
                    raw_out,
                    orig_nchw_hint     = t_in.orig_nchw_shape,
                    fallback_nhwc      = t_in.shape_nhwc,
                    logical_shape_hint = t_in.logical_shape,
                )
                out_sc = float(t_out.scale.reshape(-1)[0])
                out_zp = int(t_out.zero_point)
                cmin, cmax = _compute_clamp_bounds_for_dtype(t_out.dtype, act_type, out_sc, out_zp, clip_fp)
            else:
                # Unquantized exit Softmax: quantize into INT8 [-128..127] at 1/256 step (0 float ops on MCU).
                out_dt = DType.UINT8 if t_in.dtype == DType.UINT8 else DType.INT8
                out_sc = 1.0 / 256.0
                out_zp = 0 if out_dt == DType.UINT8 else -128
                cmin, cmax = out_dt.qmin_qmax
                t_out = TensorIR(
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
                tensors[raw_out] = t_out
                alias_to_ir[raw_out] = raw_out

            layers.append(LayerIR(
                name         = node.name or f"softmax_{len(layers)}",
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
            ))

        elif op == "ArgMax":
            consumed_nodes.add(id(node))
            t_in = _ensure_row_major_tensor(tensors[alias_to_ir[node.input[0]]])
            in_h, in_w, in_c = t_in.shape_nhwc
            in_log_am = t_in.orig_nchw_shape if t_in.orig_nchw_shape is not None else (t_in.logical_shape or t_in.shape_nhwc)
            rank = len(in_log_am)
            axis_attr = int(_get_attr(node, "axis", 0))
            norm_axis = axis_attr + rank if axis_attr < 0 else axis_attr
            expected_axis = 1 if t_in.orig_nchw_shape is not None else (rank - 1)
            if norm_axis != expected_axis:
                raise ValueError(
                    f"ArgMax '{node.name}' only supports channel axis={expected_axis} "
                    f"(got axis={axis_attr} on shape {in_log_am})."
                )
            raw_out = node.output[0]
            keepdims = int(_get_attr(node, "keepdims", 1))
            orig_nchw = (1, 1, in_h, in_w) if (t_in.orig_nchw_shape is not None and keepdims != 0) else None
            if orig_nchw is not None:
                out_log_am: tuple[int, ...] = orig_nchw
            elif keepdims != 0:
                out_log_am = (*in_log_am[:-1], 1) if t_in.orig_nchw_shape is None else (1, 1, in_h, in_w)
            else:
                out_log_am = in_log_am[:-1] if t_in.orig_nchw_shape is None else (1, in_h, in_w)
            t_out = TensorIR(
                name            = raw_out,
                shape_nhwc      = (in_h, in_w, 1),
                dtype           = DType.INT8,
                quant_scheme    = QuantScheme.NONE,
                scale           = np.array(1.0, dtype=np.float32),
                zero_point      = 0,
                orig_nchw_shape = orig_nchw,
                logical_shape   = out_log_am,
                onnx_q_name     = raw_out,
                onnx_dq_name    = raw_out,
            )
            tensors[raw_out] = t_out
            alias_to_ir[raw_out] = raw_out
            layers.append(LayerIR(
                name      = node.name or f"argmax_{len(layers)}",
                op_type   = OpType.ARGMAX,
                inputs    = [t_in.name],
                output    = t_out.name,
                in_dtype  = t_in.dtype,
                out_dtype = DType.INT8,
                in_h      = in_h,
                in_w      = in_w,
                in_c      = in_c,
                out_h     = in_h,
                out_w     = in_w,
                out_c     = 1,
            ))

        elif op in ("Identity", "Dropout"):
            consumed_nodes.add(id(node))
            src_ir = alias_to_ir[node.input[0]]
            for out in node.output:
                if out:
                    alias_to_ir[out] = src_ir

        elif op == "QuantizeLinear":
            # Standalone rescaling QuantizeLinear after an existing DequantizeLinear tensor.
            consumed_nodes.add(id(node))
            t_in = _ensure_row_major_tensor(tensors[alias_to_ir[node.input[0]]])
            in_h, in_w, in_c = t_in.shape_nhwc
            in_sc = float(t_in.scale.reshape(-1)[0])
            in_zp = int(t_in.zero_point)
            q_out = node.output[0]
            out_sc_arr, out_zp_arr, out_dt = _get_qparams(
                node.input[1], node.input[2] if len(node.input) > 2 else None, q_out,
            )
            out_sc = float(out_sc_arr.reshape(-1)[0])
            out_zp = _scalar_zp(out_zp_arr, q_out)
            t_out = _register_q_output(
                q_out, out_dt, out_sc, out_zp, t_in.shape_nhwc, t_in.orig_nchw_shape,
                logical_shape_hint=t_in.logical_shape,
            )
            lut = build_lut_256(lambda x: x, t_in.dtype, in_sc, in_zp, out_dt, out_sc, out_zp)
            layers.append(LayerIR(
                name         = node.name or f"rescale_lut_{len(layers)}",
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

        else:
            raise ValueError(f"Unsupported ONNX operator '{op}' (node '{node.name}').")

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
        input_dtype       = tensors[primary_in_name].dtype,
        output_dtype      = t_final.dtype,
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
    dilations: tuple[int, int] = (1, 1),
) -> np.ndarray:
    """Reference NHWC im2col producing `[out_h * out_w, kh * kw * c]` in `[kh, kw, ic]` order."""
    in_h, in_w, in_c = x_nhwc.shape
    pad_t, pad_l, pad_b, pad_r = pads
    dh, dw = dilations
    eff_kh = dh * (kh - 1) + 1
    eff_kw = dw * (kw - 1) + 1
    out_h = (in_h + pad_t + pad_b - eff_kh) // sh + 1
    out_w = (in_w + pad_l + pad_r - eff_kw) // sw + 1

    if pad_t or pad_l or pad_b or pad_r:
        x_pad = np.pad(
            x_nhwc,
            ((pad_t, pad_b), (pad_l, pad_r), (0, 0)),
            mode="constant",
            constant_values=x_nhwc.dtype.type(pad_val),
        )
    else:
        x_pad = x_nhwc

    s_h, s_w, s_c = x_pad.strides
    patches = np.lib.stride_tricks.as_strided(
        x_pad,
        shape=(out_h, out_w, kh, kw, in_c),
        strides=(s_h * sh, s_w * sw, s_h * dh, s_w * dw, s_c),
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
    acc = (x_s8 @ w_s8.T).astype(np.int32)
    if w_zp_s8 is not None and np.any(w_zp_s8 != 0):
        row_sum = x_s8.sum(axis=1, keepdims=True).astype(np.int32)
        acc = (acc - row_sum * w_zp_s8.astype(np.int32)[None, :]).astype(np.int32)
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


def evaluate_graph_ir(
    graph_ir: GraphIR,
    x_input: np.ndarray,
    return_intermediates: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[str, np.ndarray]]:
    """Execute `GraphIR` using exact integer hardware math for U1 verification against ORT."""
    in_is_nchw = graph_ir.input_tensor.orig_nchw_shape is not None
    q_in = quantize_input_nchw_to_nhwc(
        x_input,
        graph_ir.input_scale,
        graph_ir.input_zp,
        graph_ir.input_dtype,
        nchw=in_is_nchw,
    ).reshape(graph_ir.input_tensor.shape_nhwc)
    env: dict[str, np.ndarray] = {graph_ir.input_name: q_in}

    for layer in graph_ir.layers:
        x = env[layer.inputs[0]]
        out_np_dt = _np_dtype_for(layer.out_dtype)

        if layer.op_type in (OpType.CONV2D, OpType.DEPTHWISE_CONV2D):
            kh, kw = layer.kernel_shape
            sh, sw = layer.strides
            groups = layer.in_c if layer.op_type == OpType.DEPTHWISE_CONV2D else max(1, int(layer.group))
            c_in_g = layer.in_c // groups
            c_out_g = layer.out_c // groups
            pre_dt = layer.pre_lut_dtype if (layer.fused_lut and layer.pre_lut_dtype is not None) else layer.out_dtype
            eff_b_all = np.broadcast_to(layer.effective_bias_i32, (layer.out_c,))
            mult_all = np.broadcast_to(layer.mult_i32, (layer.out_c,))
            rsh_all = np.broadcast_to(layer.rshift_u8, (layer.out_c,))
            y_groups = []
            for g in range(groups):
                xg = x[:, :, g * c_in_g:(g + 1) * c_in_g]
                cols = _im2col_nhwc_ref(xg, kh, kw, sh, sw, layer.pads, layer.in_zp, layer.dilations)
                sl = slice(g * c_out_g, (g + 1) * c_out_g)
                if layer.w_dtype in (DType.INT4, DType.UINT4):
                    w_sl = layer.weights_nhwc_i8[sl].astype(np.uint8 if layer.w_dtype == DType.UINT4 else np.int8)
                    if layer.group_size > 0:
                        yg = eval_w4_group_gemm_from_params(
                            x_mk         = cols,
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
                            x_mk         = cols,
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
                else:
                    yg = _eval_linear_hw_exact(
                        cols,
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
                        yg = lut_arr[yg.view(np.uint8)].view(out_np_dt)
                y_groups.append(yg.view(out_np_dt))
            y_2d = np.concatenate(y_groups, axis=1) if groups > 1 else y_groups[0]
            env[layer.output] = y_2d.reshape(layer.out_h, layer.out_w, layer.out_c)

        elif layer.op_type == OpType.CONV_TRANSPOSE2D:
            kh, kw = layer.kernel_shape
            sh, sw = layer.strides
            dh, dw = layer.dilations
            pad_t, pad_l, _, _ = layer.pads
            groups = max(1, int(layer.group))
            c_in_g = layer.in_c // groups
            c_out_g = layer.out_c // groups
            k_per_oc = kh * kw * c_in_g
            pre_dt = layer.pre_lut_dtype if (layer.fused_lut and layer.pre_lut_dtype is not None) else layer.out_dtype
            zx_s8 = (int(layer.in_zp) - 128) if layer.in_dtype == DType.UINT8 else int(layer.in_zp)
            x_s8 = (x.view(np.uint8).astype(np.int32) - 128) if layer.in_dtype == DType.UINT8 else x.astype(np.int32)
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
                gm_all = layer.g_mult_u16.astype(np.int32)
                w_weighted_2d = np.empty((layer.out_c, k_per_oc), dtype=np.int32)
                for k_col in range(k_per_oc):
                    g_col = (k_col % k_per_oc) // layer.group_size
                    w_weighted_2d[:, k_col] = (w_s8[:, k_col] - gz_all[:, g_col]) * gm_all[:, g_col]
                w_diff = w_weighted_2d.reshape(groups, c_out_g, kh, kw, c_in_g)
            else:
                wzp = (
                    np.broadcast_to(layer.w_zp_s8.astype(np.int32), (layer.out_c,))
                    if layer.w_zp_s8 is not None else np.zeros((layer.out_c,), dtype=np.int32)
                )
                w_diff = (w_s8 - wzp[:, None]).reshape(groups, c_out_g, kh, kw, c_in_g)
            w_diff_sum_all = w_diff.sum(axis=(2, 3, 4))  # [groups, c_out_g]

            acc_full = np.empty((layer.out_h, layer.out_w, groups, c_out_g), dtype=np.int32)
            acc_full[:, :, :, :] = (zx_s8 * w_diff_sum_all)[None, None, :, :]

            x_zero_centered = x_s8.reshape(layer.in_h, layer.in_w, groups, c_in_g) - zx_s8
            for kh_i in range(kh):
                for kw_i in range(kw):
                    # Output positions touched by `(ih, iw)` with `(kh_i, kw_i)`:
                    #   `oh = ih * sh + kh_i * dh - pad_t`, `ow = iw * sw + kw_i * dw - pad_l`
                    for ih in range(layer.in_h):
                        oh = ih * sh + kh_i * dh - pad_t
                        if oh < 0 or oh >= layer.out_h:
                            continue
                        for iw in range(layer.in_w):
                            ow = iw * sw + kw_i * dw - pad_l
                            if ow < 0 or ow >= layer.out_w:
                                continue
                            # [groups, ic_g] x [groups, oc_g, ic_g] -> [groups, oc_g]
                            contrib = np.einsum(
                                "gc,goc->go",
                                x_zero_centered[ih, iw],
                                w_diff[:, :, kh_i, kw_i, :],
                                dtype=np.int32,
                            )
                            acc_full[oh, ow] = (acc_full[oh, ow] + contrib).astype(np.int32)

            acc_2d = acc_full.reshape(layer.out_h * layer.out_w, layer.out_c)
            eff_b = np.broadcast_to(layer.effective_bias_i32, (layer.out_c,))
            mult = np.broadcast_to(layer.mult_i32, (layer.out_c,))
            rsh = np.broadcast_to(layer.rshift_u8, (layer.out_c,))
            y_pre = requantize_int32(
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
                y_2d = lut_arr[y_pre.view(np.uint8)].view(out_np_dt)
            else:
                y_2d = y_pre.view(out_np_dt)
            env[layer.output] = y_2d.reshape(layer.out_h, layer.out_w, layer.out_c)

        elif layer.op_type == OpType.GEMM:
            m_rows = layer.in_h * layer.in_w
            req_elems = m_rows * layer.in_c
            x_flat = x.reshape(-1)
            x_2d = x_flat[:req_elems].reshape(m_rows, layer.in_c)
            pre_dt = layer.pre_lut_dtype if (layer.fused_lut and layer.pre_lut_dtype is not None) else layer.out_dtype
            eff_b = np.broadcast_to(layer.effective_bias_i32, (layer.out_c,))
            mult = np.broadcast_to(layer.mult_i32, (layer.out_c,))
            rsh = np.broadcast_to(layer.rshift_u8, (layer.out_c,))
            if layer.w_dtype in (DType.INT4, DType.UINT4):
                w_val = layer.weights_nhwc_i8.astype(np.uint8 if layer.w_dtype == DType.UINT4 else np.int8)
                if layer.group_size > 0:
                    y_2d = eval_w4_group_gemm_from_params(
                        x_mk         = x_2d,
                        w_nk         = w_val,
                        eff_bias_i32 = eff_b,
                        mult_i32     = mult,
                        rshift_u8    = rsh,
                        g_mult_u16   = layer.g_mult_u16,
                        g_wzp_s8     = layer.g_wzp_s8,
                        group_size   = layer.group_size,
                        out_zp       = layer.out_zp,
                        clamp_min    = layer.clamp_min,
                        clamp_max    = layer.clamp_max,
                        in_dtype     = layer.in_dtype,
                        w_dtype      = layer.w_dtype,
                        out_dtype    = pre_dt,
                        lut_bytes    = layer.lut_bytes if layer.fused_lut else None,
                    ).view(out_np_dt)
                else:
                    y_2d = eval_w4_gemm_from_params(
                        x_mk         = x_2d,
                        w_nk         = w_val,
                        eff_bias_i32 = eff_b,
                        mult_i32     = mult,
                        rshift_u8    = rsh,
                        out_zp       = layer.out_zp,
                        clamp_min    = layer.clamp_min,
                        clamp_max    = layer.clamp_max,
                        in_dtype     = layer.in_dtype,
                        w_dtype      = layer.w_dtype,
                        out_dtype    = pre_dt,
                        wzp_s8       = layer.w_zp_s8 if layer.w_zp_s8 is not None else 0,
                        lut_bytes    = layer.lut_bytes if layer.fused_lut else None,
                    ).view(out_np_dt)
            else:
                y_2d = _eval_linear_hw_exact(
                    x_2d,
                    layer.in_dtype,
                    layer.weights_nhwc_i8,
                    layer.w_dtype,
                    layer.w_zp_s8,
                    eff_b,
                    mult,
                    rsh,
                    pre_dt,
                    layer.out_zp,
                    layer.clamp_min,
                    layer.clamp_max,
                )
                if layer.fused_lut and layer.lut_bytes is not None:
                    lut_arr = np.frombuffer(layer.lut_bytes, dtype=np.uint8)
                    y_2d = lut_arr[y_2d.view(np.uint8)].view(out_np_dt)
            env[layer.output] = y_2d.reshape(layer.out_h, layer.out_w, layer.out_c)

        elif layer.op_type == OpType.BATCHED_MATMUL:
            x1_t = x.view(_np_dtype_for(layer.in_dtype))
            x2_t = env[layer.inputs[1]].view(_np_dtype_for(layer.in2_dtype))
            batch = max(1, int(layer.batch_count))
            m_per = (
                layer.in_w
                if (batch > 1 and layer.in_h == batch and layer.out_h == batch)
                else (layer.out_h * layer.out_w)
            )
            k_cols = layer.in_c
            n_cols = layer.out_c
            b_batches = 1 if layer.broadcast_in2 else batch

            a_mat = x1_t.reshape(batch, m_per, k_cols).astype(np.int32) - np.int32(layer.in_zp)
            if layer.transpose_b:
                b_raw = x2_t.reshape(b_batches, n_cols, k_cols).astype(np.int32) - np.int32(layer.in2_zp)
                b_mat = np.swapaxes(b_raw, -1, -2)
            else:
                b_mat = x2_t.reshape(b_batches, k_cols, n_cols).astype(np.int32) - np.int32(layer.in2_zp)

            dots = np.matmul(a_mat, b_mat).astype(np.int32).reshape(batch * m_per, n_cols)
            raw_b = (
                np.broadcast_to(layer.raw_bias_i32, (n_cols,))
                if layer.raw_bias_i32 is not None
                else np.zeros((n_cols,), dtype=np.int32)
            )
            mult = np.broadcast_to(layer.mult_i32, (n_cols,))
            rsh = np.broadcast_to(layer.rshift_u8, (n_cols,))
            pre_dt = layer.pre_lut_dtype if (layer.fused_lut and layer.pre_lut_dtype is not None) else layer.out_dtype
            y_bmm = requantize_int32(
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
                y_bmm = lut_arr[y_bmm.view(np.uint8)].view(out_np_dt)
            env[layer.output] = y_bmm.reshape(layer.out_h, layer.out_w, layer.out_c)

        elif layer.op_type == OpType.TRANSPOSE_2D:
            batch = max(1, int(layer.batch_count))
            if layer.transpose_subop == TRANSPOSE_SUBOP_MAT2D:
                m_rows = layer.out_c
                n_cols = layer.in_c
                x_3d = x.reshape(batch, m_rows, n_cols)
                y_tr = np.ascontiguousarray(x_3d.transpose(0, 2, 1))
                env[layer.output] = y_tr.view(out_np_dt).reshape(layer.out_h, layer.out_w, layer.out_c)
            elif layer.transpose_subop == TRANSPOSE_SUBOP_SWAP_MID:
                d1 = layer.swap_d1 if layer.swap_d1 > 1 else layer.out_w
                d2 = layer.swap_d2 if layer.swap_d2 > 1 else layer.in_w
                ch = layer.in_c
                x_4d = x.reshape(batch, d1, d2, ch)
                y_tr = np.ascontiguousarray(x_4d.transpose(0, 2, 1, 3))
                env[layer.output] = y_tr.view(out_np_dt).reshape(layer.out_h, layer.out_w, layer.out_c)
            else:
                raise ValueError(f"Unsupported TRANSPOSE_2D subop={layer.transpose_subop} on '{layer.name}'.")

        elif layer.op_type == OpType.LAYERNORM:
            pre_dt = layer.pre_lut_dtype if (layer.fused_lut and layer.pre_lut_dtype is not None) else layer.out_dtype
            if layer.gamma_q16 is not None:
                eps_q16 = layer.eps_q16
                g_q16 = layer.gamma_q16
                b_q16 = layer.beta_q16 if layer.beta_q16 is not None else 0
            else:
                eps_v = layer.norm_eps if layer.norm_eps != 1e-5 else layer.eps
                eps_q16, g_q16, b_q16 = compute_norm_epilogue_params(
                    in_scale     = layer.in1_scale,
                    out_scale    = layer.out_scale,
                    eps          = eps_v,
                    gamma        = layer.norm_gamma,
                    beta         = layer.norm_beta,
                    num_channels = layer.in_c,
                )
            y_ln = eval_layernorm_rows_from_params(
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
                y_ln = lut_arr[y_ln.view(np.uint8)].view(out_np_dt)
            env[layer.output] = y_ln.reshape(layer.out_h, layer.out_w, layer.out_c)

        elif layer.op_type == OpType.RMSNORM:
            pre_dt = layer.pre_lut_dtype if (layer.fused_lut and layer.pre_lut_dtype is not None) else layer.out_dtype
            if layer.gamma_q16 is not None:
                eps_q16 = layer.eps_q16
                g_q16 = layer.gamma_q16
            else:
                eps_v = layer.norm_eps if layer.norm_eps != 1e-5 else layer.eps
                eps_q16, g_q16, _ = compute_norm_epilogue_params(
                    in_scale     = layer.in1_scale,
                    out_scale    = layer.out_scale,
                    eps          = eps_v,
                    gamma        = layer.norm_gamma,
                    beta         = None,
                    num_channels = layer.in_c,
                )
            y_rms = eval_rmsnorm_rows_from_params(
                x         = x.view(_np_dtype_for(layer.in_dtype)),
                in_zp     = layer.in_zp,
                eps_q16   = eps_q16,
                gamma_q16 = g_q16,
                out_zp    = layer.out_zp,
                clamp_min = layer.clamp_min,
                clamp_max = layer.clamp_max,
                out_dtype = _np_dtype_for(pre_dt),
            )
            if layer.fused_lut and layer.lut_bytes is not None:
                lut_arr = np.frombuffer(layer.lut_bytes, dtype=np.uint8)
                y_rms = lut_arr[y_rms.view(np.uint8)].view(out_np_dt)
            env[layer.output] = y_rms.reshape(layer.out_h, layer.out_w, layer.out_c)

        elif layer.op_type == OpType.MAXPOOL2D:
            kh, kw = layer.kernel_shape
            sh, sw = layer.strides
            dh, dw = layer.dilations
            pad_t, pad_l, pad_b, pad_r = layer.pads
            qmin_pad = np.uint8(0) if x.dtype == np.uint8 else np.int8(-128)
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
            if (
                layer.in_zp != layer.out_zp or
                layer.in_dtype != layer.out_dtype or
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
                    out_dtype = out_np_dt,
                )
            else:
                out = np.clip(out.astype(np.int32), layer.clamp_min, layer.clamp_max).astype(out_np_dt)
            env[layer.output] = out

        elif layer.op_type in (OpType.AVGPOOL2D, OpType.GLOBAL_AVGPOOL2D):
            kh, kw = layer.kernel_shape
            sh, sw = layer.strides
            pad_t, pad_l, pad_b, pad_r = layer.pads
            denom = kh * kw
            m_s, r_s = quantize_multiplier((layer.in1_scale / layer.out_scale) / float(denom))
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
                out = np.empty((layer.out_h, layer.out_w, layer.out_c), dtype=out_np_dt)
                eff_b = int(-denom * layer.in_zp)
                for oh in range(layer.out_h):
                    ih0 = max(0, oh * sh - pad_t)
                    ih1 = min(layer.in_h, oh * sh - pad_t + kh)
                    for ow in range(layer.out_w):
                        iw0 = max(0, ow * sw - pad_l)
                        iw1 = min(layer.in_w, ow * sw - pad_l + kw)
                        win = x[ih0:ih1, iw0:iw1, :].astype(np.int32)
                        vcnt = max(1, (ih1 - ih0) * (iw1 - iw0))
                        s_val = win.sum(axis=(0, 1))
                        if vcnt == denom:
                            adj = s_val
                        else:
                            diff = s_val - vcnt * int(layer.in_zp)
                            num_sc = diff.astype(np.int64) * np.int64(denom)
                            adj_diff = np.where(
                                num_sc >= 0,
                                (num_sc + (vcnt // 2)) // vcnt,
                                -((-num_sc + (vcnt // 2)) // vcnt),
                            ).astype(np.int32)
                            adj = adj_diff - eff_b
                        out[oh, ow] = requantize_int32(
                            adj, np.int32(eff_b), m_s, r_s,
                            zp_out=layer.out_zp, clamp_min=layer.clamp_min, clamp_max=layer.clamp_max,
                            out_dtype=out_np_dt,
                        )
                env[layer.output] = out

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
            y = np.clip(s1 + s2 + np.int64(layer.out_zp), layer.clamp_min, layer.clamp_max).astype(out_np_dt)
            env[layer.output] = y

        elif layer.op_type == OpType.ELEMWISE_MUL:
            x2 = env[layer.inputs[1]]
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
            mapped = lut_arr[x.view(np.uint8)]
            env[layer.output] = mapped.view(out_np_dt).reshape(layer.out_h, layer.out_w, layer.out_c)

        elif layer.op_type == OpType.CONCAT:
            if layer.output not in env:
                env[layer.output] = np.zeros((layer.out_h, layer.out_w, layer.out_c), dtype=out_np_dt)
            dst_arr = env[layer.output]
            if layer.lut_bytes is not None:
                lut_arr = np.frombuffer(layer.lut_bytes, dtype=np.uint8)
                piece = lut_arr[x.view(np.uint8)].view(out_np_dt)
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
            h1 = h0 + layer.out_h * hs
            w1 = w0 + layer.out_w * ws
            c1 = c0 + layer.out_c * cs
            env[layer.output] = np.ascontiguousarray(x[h0:h1:hs, w0:w1:ws, c0:c1:cs]).view(out_np_dt)

        elif layer.op_type == OpType.PAD:
            pt, pl, pb, pr = layer.pads
            pc0, pc1 = layer.pad_channels
            pad_val = np.uint8(layer.pad_value).view(out_np_dt)
            env[layer.output] = np.pad(
                x.view(out_np_dt),
                ((pt, pb), (pl, pr), (pc0, pc1)),
                mode="constant",
                constant_values=pad_val,
            )

        elif layer.op_type == OpType.RESIZE_NEAREST:
            sh, sw = layer.resize_scales
            env[layer.output] = np.ascontiguousarray(
                np.repeat(np.repeat(x, sh, axis=0), sw, axis=1)
            ).view(out_np_dt)

        elif layer.op_type == OpType.SOFTMAX:
            pre_dt = layer.pre_lut_dtype if (layer.fused_lut and layer.pre_lut_dtype is not None) else layer.out_dtype
            y_sm = compute_softmax_lut_quantized(
                x.view(_np_dtype_for(layer.in_dtype)),
                in_scale  = layer.in1_scale,
                out_scale = layer.out_scale,
                out_zp    = layer.out_zp,
                clamp_min = layer.clamp_min,
                clamp_max = layer.clamp_max,
                out_dtype = _np_dtype_for(pre_dt),
            )
            if layer.fused_lut and layer.lut_bytes is not None:
                lut_arr = np.frombuffer(layer.lut_bytes, dtype=np.uint8)
                y_sm = lut_arr[y_sm.view(np.uint8)].view(out_np_dt)
            env[layer.output] = y_sm.reshape(layer.out_h, layer.out_w, layer.out_c)

        elif layer.op_type == OpType.ARGMAX:
            x_2d = x.view(_np_dtype_for(layer.in_dtype)).reshape(layer.in_h * layer.in_w, layer.in_c)
            env[layer.output] = np.minimum(x_2d.argmax(axis=1), 127).astype(np.int8).reshape(layer.out_h, layer.out_w, 1)

        else:
            raise ValueError(f"Unsupported LayerIR op_type={layer.op_type}.")

    q_final = env[graph_ir.output_name]
    out_is_nchw_4d = len(graph_ir.output_onnx_shape) == 4 and graph_ir.output_tensor.orig_nchw_shape is not None
    if graph_ir.output_is_float:
        fp_final = dequantize_output(q_final, graph_ir.output_scale, graph_ir.output_zp)
        if out_is_nchw_4d:
            result = fp_final.transpose(2, 0, 1)[None, ...]
        else:
            result = fp_final.reshape(graph_ir.output_onnx_shape)
    else:
        if out_is_nchw_4d and q_final.ndim == 3:
            result = np.ascontiguousarray(q_final.transpose(2, 0, 1)[None, ...])
        else:
            result = q_final.reshape(graph_ir.output_onnx_shape)

    if return_intermediates:
        return result, env
    return result


# Convenience alias matching Phase 3 design docs:
extract_onnx_graph_ir = extract_onnx_qdq_graph
