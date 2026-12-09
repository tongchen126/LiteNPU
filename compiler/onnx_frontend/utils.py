#
# This file is part of LiteXNN.
#
# Copyright (c) 2026 LiteXNN Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""ONNX frontend quantization, LUT, nonlinear activation, and shape/attribute utilities (Unit U1)."""

import math
from typing import Any, Callable

import numpy as np
import onnx
from onnx import TensorProto

from litexnn.common import ActType, DType


# Input / Output Quantization Helpers --------------------------------------------------------------

def _np_dtype_for(dt: DType) -> np.dtype:
    if dt == DType.INT32:
        return np.dtype(np.int32)
    return np.dtype(np.uint8 if dt == DType.UINT8 else np.int8)


def _dtype_from_np(np_dt: np.dtype) -> DType:
    if np_dt == np.uint8:
        return DType.UINT8
    if np_dt == np.int8:
        return DType.INT8
    if np_dt in (np.int32, np.int64):
        return DType.INT32
    raise ValueError(f"Unsupported quantized numpy dtype: {np_dt}")


def _dtype_from_onnx_elem(elem_type: int) -> DType:
    if elem_type == TensorProto.UINT8:
        return DType.UINT8
    if elem_type == TensorProto.INT8:
        return DType.INT8
    if elem_type in (TensorProto.INT32, TensorProto.INT64):
        return DType.INT32
    raise ValueError(f"Unsupported quantized ONNX elem_type={elem_type}.")


def quantize_input_nchw_to_nhwc(
    x_fp32_nchw: np.ndarray,
    input_scale: float,
    input_zp: int,
    input_dtype: DType | int = DType.INT8,
    nchw: bool = True,
) -> np.ndarray:
    """Quantize an FP32 input tensor (`[1, C, H, W]`, `[1, S, C]`, or `[1, C]`) to `int8`/`uint8`/`int32`."""
    dt     = DType(int(input_dtype))
    out_np = _np_dtype_for(dt)

    arr = np.asarray(x_fp32_nchw)
    if dt == DType.INT32:
        q = (np.rint(arr) if np.issubdtype(arr.dtype, np.floating) else arr).astype(np.int32)
        nchw = False
    else:
        qmin, qmax = dt.qmin_qmax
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

_STATIC_CONST_OPS = {
    "DequantizeLinear",
    "Cast",
    "Reshape",
    "Transpose",
    "Unsqueeze",
    "Squeeze",
    "Expand",
    "Sub",
    "Mul",
    "Add",
    "Div",
    "Identity",
}


def _get_attr(node: onnx.NodeProto, name: str, default: Any = None) -> Any:
    for attr in node.attribute:
        if attr.name == name:
            return onnx.helper.get_attribute_value(attr)
    return default


def _make_nonlinear_fn(node: onnx.NodeProto) -> Callable[[np.ndarray], np.ndarray]:
    op = node.op_type
    if op == "Sigmoid":
        return lambda x: 1.0 / (1.0 + np.exp(-np.clip(x, -80.0, 80.0)))
    if op == "Tanh":
        return np.tanh
    if op == "Erf":
        return np.vectorize(math.erf, otypes=[np.float64])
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
        beta  = float(_get_attr(node, "beta", 0.5))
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
        erf_vec   = np.vectorize(math.erf, otypes=[np.float64])
        inv_sqrt2 = 1.0 / math.sqrt(2.0)
        return lambda x: 0.5 * x * (1.0 + erf_vec(x * inv_sqrt2))
    if op == "Softplus":
        return lambda x: np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0.0)
    if op == "Mish":
        return lambda x: x * np.tanh(np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0.0))
    if op in ("Silu", "Swish"):
        return lambda x: x / (1.0 + np.exp(-np.clip(x, -80.0, 80.0)))
    raise ValueError(f"Unsupported nonlinear activation op '{op}'.")


# ONNX Graph & Shape Utilities ---------------------------------------------------------------------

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
            dims  = []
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
    if len(shape) in (2, 3):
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
