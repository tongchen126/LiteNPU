#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""ONNX frontend quantization, LUT, nonlinear activation, and shape/attribute utilities (Unit U1)."""

import math
from typing import Any, Callable

import numpy as np
import onnx
from onnx import TensorProto

from litenpu.common import (
    PAD_MODE_CONSTANT,
    REDUCE_MODE_MAX,
    REDUCE_MODE_MEAN,
    REDUCE_MODE_MIN,
    REDUCE_MODE_SUM,
    RESIZE_COORD_ALIGN_CORNERS,
    RESIZE_COORD_ASYMMETRIC,
    RESIZE_COORD_HALF_PIXEL,
    RESIZE_MODE_BILINEAR,
    ActType,
    DType,
    requantize_int32,
)


# Input / Output Quantization Helpers --------------------------------------------------------------

def _np_dtype_for(dt: DType) -> np.dtype:
    if dt == DType.INT32:
        return np.dtype(np.int32)
    return np.dtype(np.uint8 if dt == DType.UINT8 else np.int8)


def _dtype_from_np(np_dt: np.dtype) -> DType:
    if np_dt in (np.uint8, np.bool_):
        return DType.UINT8
    if np_dt == np.int8:
        return DType.INT8
    if np_dt in (np.int32, np.int64):
        return DType.INT32
    raise ValueError(f"Unsupported quantized numpy dtype: {np_dt}")


def _dtype_from_onnx_elem(elem_type: int) -> DType:
    if elem_type in (TensorProto.UINT8, TensorProto.BOOL):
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
    ncl_3d: bool = False,
) -> np.ndarray:
    """Quantize an FP32 input tensor (`[1, C, H, W]`, `[1, C, L]`, `[1, S, C]`, or `[1, C]`) to `int8`/`uint8`/`int32`."""
    dt     = DType(int(input_dtype))
    out_np = _np_dtype_for(dt)

    arr = np.asarray(x_fp32_nchw)
    if dt == DType.INT32:
        q = (np.rint(arr) if np.issubdtype(arr.dtype, np.floating) else arr).astype(np.int32)
        nchw = False
    elif arr.dtype == np.bool_:
        q = (arr != 0).astype(out_np)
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
            if ncl_3d and q.shape[0] == 1:
                return np.ascontiguousarray(q.transpose(0, 2, 1))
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
            raise ValueError(f"LiteNPU expects batch=1 input, got shape {q.shape}.")
        return np.ascontiguousarray(q[0].transpose(1, 2, 0))
    if q.ndim == 3:
        if q.shape[0] == 1:
            if ncl_3d:
                return np.ascontiguousarray(q.transpose(0, 2, 1))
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
    "Neg",
    "Abs",
    "Exp",
    "Log",
    "Sqrt",
    "Reciprocal",
    "Cos",
    "Sin",
    "Floor",
    "Ceil",
    "Sign",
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
    "Neg",
    "Abs",
    "Exp",
    "Log",
    "Sqrt",
    "Reciprocal",
    "Cos",
    "Sin",
    "Floor",
    "Ceil",
    "Sign",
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
    if op == "Neg":
        return lambda x: -x
    if op == "Abs":
        return np.abs
    if op == "Exp":
        return lambda x: np.exp(np.clip(x, -80.0, 80.0))
    if op == "Log":
        return lambda x: np.log(np.maximum(x, 1e-6))
    if op == "Sqrt":
        return lambda x: np.sqrt(np.maximum(x, 0.0))
    if op == "Reciprocal":
        return lambda x: 1.0 / np.where(np.abs(x) < 1e-6, np.where(x >= 0.0, 1e-6, -1e-6), x)
    if op == "Cos":
        return np.cos
    if op == "Sin":
        return np.sin
    if op == "Floor":
        return np.floor
    if op == "Ceil":
        return np.ceil
    if op == "Sign":
        return np.sign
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


# Deterministic Pure-Integer Fallback Reference Helpers --------------------------------------------

def _resize_coord_q16(out_i: int, in_sz: int, out_sz: int, coord_mode: int) -> int:
    """Compute Q16 source coordinate matching C `cf_exec_resize_bilinear` 0-ULP."""
    if in_sz <= 1 or out_sz <= 0:
        return 0
    max_q16 = (in_sz - 1) << 16
    if coord_mode == RESIZE_COORD_ALIGN_CORNERS:
        if out_sz <= 1:
            return 0
        q16 = (out_i * (in_sz - 1) * 65536) // (out_sz - 1)
    elif coord_mode == RESIZE_COORD_ASYMMETRIC:
        q16 = (out_i * in_sz * 65536) // out_sz
    else:  # RESIZE_COORD_HALF_PIXEL (default)
        q16 = ((out_i * 2 + 1) * in_sz * 32768) // out_sz - 32768
    if q16 < 0:
        return 0
    if q16 > max_q16:
        return max_q16
    return int(q16)


def eval_resize_bilinear_q16(
    x_nhwc: np.ndarray,
    out_h: int,
    out_w: int,
    resize_mode: int,
    in_zp: int,
    out_zp: int,
    clamp_min: int,
    clamp_max: int,
    out_dtype: np.dtype,
    requant: bool = False,
    mult_i32: int = 0,
    rshift_u8: int = 0,
) -> np.ndarray:
    """Pure integer Q16 deterministic bilinear (or non-integer nearest) resize (`0-ULP` with C)."""
    in_h, in_w, in_c = x_nhwc.shape
    is_bilinear = (int(resize_mode) & RESIZE_MODE_BILINEAR) != 0
    coord_mode  = int(resize_mode) & ~RESIZE_MODE_BILINEAR
    x_i64       = x_nhwc.astype(np.int64)

    y_coords = [_resize_coord_q16(oh, in_h, out_h, coord_mode) for oh in range(out_h)]
    x_coords = [_resize_coord_q16(ow, in_w, out_w, coord_mode) for ow in range(out_w)]

    out_i64 = np.empty((out_h, out_w, in_c), dtype=np.int64)
    if is_bilinear:
        for oh, y_q16 in enumerate(y_coords):
            y0   = y_q16 >> 16
            y1   = min(y0 + 1, in_h - 1)
            wy   = y_q16 & 0xFFFF
            w0_y = 65536 - wy
            for ow, x_q16 in enumerate(x_coords):
                x0   = x_q16 >> 16
                x1   = min(x0 + 1, in_w - 1)
                wx   = x_q16 & 0xFFFF
                w0_x = 65536 - wx
                row0 = ((x_i64[y0, x0] * w0_x + x_i64[y0, x1] * wx) + 32768) >> 16
                row1 = ((x_i64[y1, x0] * w0_x + x_i64[y1, x1] * wx) + 32768) >> 16
                out_i64[oh, ow] = ((row0 * w0_y + row1 * wy) + 32768) >> 16
    else:
        for oh, y_q16 in enumerate(y_coords):
            yi = (y_q16 >> 16) if coord_mode == RESIZE_COORD_ASYMMETRIC else ((y_q16 + 32768) >> 16)
            yi = min(in_h - 1, max(0, yi))
            for ow, x_q16 in enumerate(x_coords):
                xi = (x_q16 >> 16) if coord_mode == RESIZE_COORD_ASYMMETRIC else ((x_q16 + 32768) >> 16)
                xi = min(in_w - 1, max(0, xi))
                out_i64[oh, ow] = x_i64[yi, xi]

    if requant:
        return requantize_int32(
            out_i64,
            np.int64(-int(in_zp)),
            np.int32(mult_i32),
            np.uint8(rshift_u8),
            zp_out    = int(out_zp),
            clamp_min = int(clamp_min),
            clamp_max = int(clamp_max),
            out_dtype = out_dtype,
        )
    return np.clip(out_i64, int(clamp_min), int(clamp_max)).astype(out_dtype)


def eval_depth_to_space(
    x_nhwc: np.ndarray,
    blocksize: int,
    is_crd: bool = False,
    is_s2d: bool = False,
) -> np.ndarray:
    """NHWC `DepthToSpace` (`DCR` / `CRD`) and `SpaceToDepth` byte permutation."""
    in_h, in_w, in_c = x_nhwc.shape
    bs = int(blocksize)
    if is_s2d:
        oh, ow, oc = in_h // bs, in_w // bs, in_c * bs * bs
        return np.ascontiguousarray(
            x_nhwc.reshape(oh, bs, ow, bs, in_c).transpose(0, 2, 1, 3, 4).reshape(oh, ow, oc)
        )
    oh, ow, oc = in_h * bs, in_w * bs, in_c // (bs * bs)
    if is_crd:
        return np.ascontiguousarray(
            x_nhwc.reshape(in_h, in_w, oc, bs, bs).transpose(0, 3, 1, 4, 2).reshape(oh, ow, oc)
        )
    return np.ascontiguousarray(
        x_nhwc.reshape(in_h, in_w, bs, bs, oc).transpose(0, 2, 1, 3, 4).reshape(oh, ow, oc)
    )


def eval_groupnorm_integer(
    x_nhwc: np.ndarray,
    num_groups: int,
    in_zp: int,
    eps_q16: int,
    gamma_q16: np.ndarray,
    beta_q16: np.ndarray,
    out_zp: int,
    clamp_min: int,
    clamp_max: int,
    out_dtype: np.dtype,
) -> np.ndarray:
    """Pure integer Q8/Q16/Q20/Q32 GroupNorm / InstanceNorm (`0-ULP` with C `cf_exec_groupnorm`)."""
    in_h, in_w, in_c = x_nhwc.shape
    g_cnt   = max(1, int(num_groups))
    c_per_g = in_c // g_cnt
    hw      = in_h * in_w
    n_elems = hw * c_per_g
    eff_eps = max(1, int(eps_q16) & 0xFFFFFFFF)

    d_all   = x_nhwc.reshape(hw, in_c).astype(np.int64) - np.int64(int(in_zp))
    g_arr   = np.asarray(gamma_q16, dtype=np.int64).reshape(in_c)
    b_arr   = np.asarray(beta_q16, dtype=np.int64).reshape(in_c)
    out_i64 = np.empty((hw, in_c), dtype=np.int64)

    for g in range(g_cnt):
        c0    = g * c_per_g
        c1    = c0 + c_per_g
        grp_d = d_all[:, c0:c1]
        sum_d = int(grp_d.sum())
        if sum_d >= 0:
            mean_q8 = ((sum_d << 8) + (n_elems // 2)) // n_elems
        else:
            mean_q8 = -((((-sum_d) << 8) + (n_elems // 2)) // n_elems)

        diff_q8     = (grp_d << 8) - mean_q8
        sum_sq      = int((diff_q8 * diff_q8).sum())
        var_q16     = ((sum_sq + (n_elems // 2)) // n_elems) + eff_eps
        std_q16     = max(1, math.isqrt(var_q16 << 16))
        inv_std_q20 = ((1 << 36) + (std_q16 >> 1)) // std_q16

        prod_norm = diff_q8 * inv_std_q20
        norm_q16  = (prod_norm + (1 << 11)) >> 12
        acc_q32   = norm_q16 * g_arr[None, c0:c1] + (b_arr[None, c0:c1] << 16)
        out_i64[:, c0:c1] = ((acc_q32 + (1 << 31)) >> 32) + int(out_zp)

    return np.clip(out_i64, int(clamp_min), int(clamp_max)).astype(out_dtype).reshape(in_h, in_w, in_c)


def eval_prelu_integer(
    x_nhwc: np.ndarray,
    in_zp: int,
    slopes_q16: np.ndarray,
    pos_mult: int,
    pos_rshift: int,
    out_zp: int,
    clamp_min: int,
    clamp_max: int,
    out_dtype: np.dtype,
) -> np.ndarray:
    """Pure integer per-channel PRelu (`0-ULP` with C `cf_exec_prelu`)."""
    in_h, in_w, in_c = x_nhwc.shape
    d        = x_nhwc.reshape(-1, in_c).astype(np.int64) - np.int64(int(in_zp))
    sl_q16   = np.asarray(slopes_q16, dtype=np.int64).reshape(1, in_c)
    mult64   = np.int64(int(pos_mult))
    rsh      = int(pos_rshift)

    rnd_pos  = (1 << (rsh - 1)) if rsh > 0 else 0
    pos_val  = ((d * mult64 + rnd_pos) >> rsh) + int(out_zp)

    if rsh <= 46:
        rsh_neg = rsh + 16
        rnd_neg = (1 << (rsh_neg - 1)) if rsh_neg > 0 else 0
        neg_val = (((d * sl_q16) * mult64 + rnd_neg) >> rsh_neg) + int(out_zp)
    else:
        d_sl    = (d * sl_q16 + 32768) >> 16
        neg_val = ((d_sl * mult64 + rnd_pos) >> rsh) + int(out_zp)

    y = np.where(d >= 0, pos_val, neg_val)
    return np.clip(y, int(clamp_min), int(clamp_max)).astype(out_dtype).reshape(in_h, in_w, in_c)


def eval_reduce_integer(
    x_nhwc: np.ndarray,
    reduce_mode: int,
    axis_mask: int,
    in_zp: int,
    mult_i32: int,
    rshift_u8: int,
    out_zp: int,
    clamp_min: int,
    clamp_max: int,
    out_dtype: np.dtype,
) -> np.ndarray:
    """Pure integer `MEAN`/`MAX`/`MIN`/`SUM` reduction + `ChannelEpilogue` requant (`0-ULP`)."""
    axes = tuple(ax for ax in (0, 1, 2) if (int(axis_mask) & (1 << ax)) != 0)
    x_i64 = x_nhwc.astype(np.int64)
    if not axes:
        val   = x_i64
        count = 1
    else:
        count = 1
        for ax in axes:
            count *= x_nhwc.shape[ax]
        if reduce_mode == REDUCE_MODE_MAX:
            val = x_i64.max(axis=axes, keepdims=True)
        elif reduce_mode == REDUCE_MODE_MIN:
            val = x_i64.min(axis=axes, keepdims=True)
        else:  # REDUCE_MODE_MEAN or REDUCE_MODE_SUM
            val = x_i64.sum(axis=axes, keepdims=True)

    eff_bias = (-count * int(in_zp)) if reduce_mode in (REDUCE_MODE_MEAN, REDUCE_MODE_SUM) else (-int(in_zp))
    return requantize_int32(
        val,
        np.int64(eff_bias),
        np.int32(mult_i32),
        np.uint8(rshift_u8),
        zp_out    = int(out_zp),
        clamp_min = int(clamp_min),
        clamp_max = int(clamp_max),
        out_dtype = out_dtype,
    )


def eval_where_bytes(
    cond_arr: np.ndarray,
    x_arr: np.ndarray | int,
    y_arr: np.ndarray | int,
    out_shape: tuple[int, int, int],
    x_lut: bytes | None = None,
    y_lut: bytes | None = None,
) -> np.ndarray:
    """Byte-exact `Where(cond != 0, X, Y)` with optional 256B LUT rescaling (`0-ULP`)."""
    cond_b = np.broadcast_to(cond_arr != 0, out_shape)
    if isinstance(x_arr, int):
        x_u8 = np.uint8(x_arr & 0xFF)
    else:
        x_raw = x_arr.view(np.uint8)
        if x_lut is not None:
            x_raw = np.frombuffer(x_lut, dtype=np.uint8, count=256)[x_raw]
        x_u8 = np.broadcast_to(x_raw, out_shape)
    if isinstance(y_arr, int):
        y_u8 = np.uint8(y_arr & 0xFF)
    else:
        y_raw = y_arr.view(np.uint8)
        if y_lut is not None:
            y_raw = np.frombuffer(y_lut, dtype=np.uint8, count=256)[y_raw]
        y_u8 = np.broadcast_to(y_raw, out_shape)
    return np.ascontiguousarray(np.where(cond_b, x_u8, y_u8))
