#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Stateful ONNX QDQ/QLinear extraction context & shared weight/bias/quantization helpers (Unit U1)."""

from typing import Any

import numpy as np
import onnx
from onnx import TensorProto, numpy_helper

from litenpu.common import (
    LOWBIT_GROUP_SIZES,
    TRANSPOSE_SUBOP_MAT2D,
    ActType,
    DType,
    OpType,
    QuantScheme,
    compute_group_quant_params,
    compute_w4_per_channel_params,
    quantize_multiplier,
)
from litenpu.compiler.ir import GraphIR, LayerIR, TensorIR
from litenpu.compiler.onnx_frontend.utils import (
    _NONLINEAR_OPS,
    _STATIC_CONST_OPS,
    _compute_clamp_bounds_for_dtype,
    _dtype_from_onnx_elem,
    _extract_value_dtypes,
    _extract_value_shapes,
    _get_attr,
    _make_nonlinear_fn,
    _np_dtype_for,
    _onnx_shape_to_nhwc,
    _scalar_zp,
    _toposort_nodes,
    build_lut_256,
)

_ONNX_TO_NP_DTYPE = {
    TensorProto.INT64: np.int64,
    TensorProto.INT32: np.int32,
    TensorProto.INT16: np.int16,
    TensorProto.INT8:  np.int8,
    TensorProto.UINT8: np.uint8,
    TensorProto.FLOAT: np.float32,
    TensorProto.BOOL:  np.bool_,
}


# ONNX Frontend Extraction Context -----------------------------------------------------------------

class OnnxFrontendContext:
    """Holds graph-wide ONNX metadata, constant-folding state, IR tables, and shared QDQ helpers."""

    def __init__(self, model: onnx.ModelProto):
        self.model = model
        self.graph = graph = model.graph
        self.opset_version = max(
            (int(op.version) for op in model.opset_import if op.domain in ("", "ai.onnx")),
            default=13,
        )
        self.nodes           = _toposort_nodes(graph)
        self.shapes          = _extract_value_shapes(model)
        self.elem_types      = _extract_value_dtypes(model)
        self.graph_out_names = {o.name for o in graph.output}

        self.consts: dict[str, np.ndarray] = {
            init.name: numpy_helper.to_array(init) for init in graph.initializer
        }
        self.consumed_nodes: set[int] = set()
        self._fold_static_constants()

        self.producer: dict[str, onnx.NodeProto] = {}
        self.consumers: dict[str, list[onnx.NodeProto]] = {}
        for node in self.nodes:
            for out in node.output:
                if out:
                    self.producer[out] = node
            for inp in node.input:
                if inp:
                    self.consumers.setdefault(inp, []).append(node)

        self.tensors: dict[str, TensorIR] = {}
        self.alias_to_ir: dict[str, str] = {}
        self.layers: list[LayerIR] = []
        self.const_tensor_cache: dict[tuple[str, tuple[int, int, int], bool], TensorIR] = {}
        self.folded_rhs_transpose: dict[str, str] = {}

        self._parse_primary_input()
        for node in self.nodes:
            if id(node) in self.consumed_nodes or not node.output or any(o in self.graph_out_names for o in node.output if o):
                continue
            if node.output[0] and self.is_const_expr(node.output[0]):
                self.consumed_nodes.add(id(node))

    # Initialization & Constant Folding ------------------------------------------------------------

    def _fold_static_constants(self) -> None:
        for node in self.nodes:
            if node.op_type == "Constant":
                val = _get_attr(node, "value")
                if val is not None:
                    self.consts[node.output[0]]     = numpy_helper.to_array(val)
                    self.elem_types[node.output[0]] = int(val.data_type)
                elif _get_attr(node, "value_int") is not None:
                    self.consts[node.output[0]] = np.array(int(_get_attr(node, "value_int")), dtype=np.int64)
                elif _get_attr(node, "value_ints") is not None:
                    self.consts[node.output[0]] = np.array(list(_get_attr(node, "value_ints")), dtype=np.int64)
                elif _get_attr(node, "value_float") is not None:
                    self.consts[node.output[0]] = np.array(float(_get_attr(node, "value_float")), dtype=np.float32)
                elif _get_attr(node, "value_floats") is not None:
                    self.consts[node.output[0]] = np.array(list(_get_attr(node, "value_floats")), dtype=np.float32)
                self.consumed_nodes.add(id(node))

        for node in self.nodes:
            if id(node) in self.consumed_nodes or not node.output or any(o in self.graph_out_names for o in node.output if o):
                continue
            op_m = node.op_type
            out0 = node.output[0]
            if op_m == "Shape" and node.input and node.input[0] in self.shapes:
                s_dims = self.shapes[node.input[0]]
                st     = int(_get_attr(node, "start", 0))
                en     = _get_attr(node, "end", None)
                self.consts[out0] = np.array(s_dims[st:] if en is None else s_dims[st:int(en)], dtype=np.int64)
                self.consumed_nodes.add(id(node))
                continue
            if not all((inp == "" or inp in self.consts) for inp in node.input):
                continue
            if op_m == "Gather":
                ax = int(_get_attr(node, "axis", 0))
                self.consts[out0] = np.take(self.consts[node.input[0]], self.consts[node.input[1]], axis=ax)
                self.consumed_nodes.add(id(node))
            elif op_m == "Unsqueeze":
                axes_u = (
                    [int(v) for v in self.consts[node.input[1]].reshape(-1)]
                    if len(node.input) > 1 and node.input[1]
                    else [int(v) for v in _get_attr(node, "axes", [0])]
                )
                arr_u  = self.consts[node.input[0]]
                out_rk = arr_u.ndim + len(axes_u)
                for ax in sorted(a + out_rk if a < 0 else a for a in axes_u):
                    arr_u = np.expand_dims(arr_u, axis=ax)
                self.consts[out0] = arr_u
                self.consumed_nodes.add(id(node))
            elif op_m == "Squeeze":
                arr_s = self.consts[node.input[0]]
                if len(node.input) > 1 and node.input[1]:
                    axes_s            = tuple(int(a + arr_s.ndim if a < 0 else a) for a in self.consts[node.input[1]].reshape(-1))
                    self.consts[out0] = np.squeeze(arr_s, axis=axes_s)
                elif _get_attr(node, "axes", None) is not None:
                    axes_s            = tuple(int(a + arr_s.ndim if a < 0 else a) for a in _get_attr(node, "axes"))
                    self.consts[out0] = np.squeeze(arr_s, axis=axes_s)
                else:
                    self.consts[out0] = np.squeeze(arr_s)
                self.consumed_nodes.add(id(node))
            elif op_m == "Concat":
                ax = int(_get_attr(node, "axis", 0))
                self.consts[out0] = np.concatenate([self.consts[i] for i in node.input if i], axis=ax)
                self.consumed_nodes.add(id(node))
            elif op_m == "Slice" and len(node.input) >= 3:
                arr_sl  = self.consts[node.input[0]]
                sts     = [int(v) for v in self.consts[node.input[1]].reshape(-1)]
                ens     = [int(v) for v in self.consts[node.input[2]].reshape(-1)]
                axs     = [int(v) for v in self.consts[node.input[3]].reshape(-1)] if len(node.input) > 3 and node.input[3] else list(range(len(sts)))
                sps     = [int(v) for v in self.consts[node.input[4]].reshape(-1)] if len(node.input) > 4 and node.input[4] else [1] * len(sts)
                sl_objs = [slice(None)] * arr_sl.ndim
                for st, en, ax, sp in zip(sts, ens, axs, sps):
                    nax          = ax + arr_sl.ndim if ax < 0 else ax
                    sl_objs[nax] = slice(st, en, sp)
                self.consts[out0] = arr_sl[tuple(sl_objs)]
                self.consumed_nodes.add(id(node))
            elif op_m == "Cast":
                to_dt = _ONNX_TO_NP_DTYPE.get(int(_get_attr(node, "to", TensorProto.INT64)))
                if to_dt is not None:
                    c_src = self.consts[node.input[0]]
                    if str(c_src.dtype) == "int4":
                        c_src = c_src.astype(np.int8)
                    elif str(c_src.dtype) == "uint4":
                        c_src = c_src.astype(np.uint8)
                    self.consts[out0] = c_src.astype(to_dt)
                    self.consumed_nodes.add(id(node))
            elif op_m == "ConstantOfShape":
                val_t    = _get_attr(node, "value")
                fill_arr = numpy_helper.to_array(val_t) if val_t is not None else np.array([0.0], dtype=np.float32)
                self.consts[out0] = np.full(
                    tuple(int(d) for d in self.consts[node.input[0]].reshape(-1)),
                    fill_arr.reshape(-1)[0],
                    dtype=fill_arr.dtype,
                )
                self.consumed_nodes.add(id(node))
            elif op_m in ("Add", "Sub", "Mul", "Div") and all(
                self.consts[inp].dtype in (np.int64, np.int32) for inp in node.input[:2]
            ):
                a_c, b_c = self.consts[node.input[0]], self.consts[node.input[1]]
                if op_m == "Add":
                    self.consts[out0] = a_c + b_c
                elif op_m == "Sub":
                    self.consts[out0] = a_c - b_c
                elif op_m == "Mul":
                    self.consts[out0] = a_c * b_c
                else:
                    self.consts[out0] = np.trunc(a_c / b_c).astype(a_c.dtype)
                self.consumed_nodes.add(id(node))

    def _detect_4d_input_is_nchw(self, in_name: str, in_shape: tuple[int, ...]) -> bool:
        if len(in_shape) != 4:
            return False
        spatial_ops = {
            "Conv", "QLinearConv", "ConvTranspose", "QLinearConvTranspose",
            "MaxPool", "AveragePool", "GlobalAveragePool", "GlobalMaxPool",
            "QLinearAveragePool", "QLinearGlobalAveragePool",
            "Resize", "Upsample", "DepthToSpace", "SpaceToDepth",
            "BatchNormalization", "GroupNormalization", "InstanceNormalization",
        }
        seq_entry_ops = {"MatMul", "QLinearMatMul", "LayerNormalization", "SimplifiedLayerNormalization", "RMSNormalization"}
        frontier      = [in_name]
        seen_t: set[str] = set()
        first_compute: list[onnx.NodeProto] = []
        while frontier:
            cur_t = frontier.pop()
            if cur_t in seen_t:
                continue
            seen_t.add(cur_t)
            for cn in self.consumers.get(cur_t, []):
                if cn.op_type in ("QuantizeLinear", "DequantizeLinear", "Identity", "Dropout"):
                    frontier.extend(o for o in cn.output if o)
                else:
                    first_compute.append(cn)

        reach_frontier = [in_name]
        reach_seen_t: set[str] = set()
        reach_nodes: list[onnx.NodeProto] = []
        while reach_frontier:
            cur_t = reach_frontier.pop()
            if cur_t in reach_seen_t:
                continue
            reach_seen_t.add(cur_t)
            for cn in self.consumers.get(cur_t, []):
                reach_nodes.append(cn)
                if cn.op_type not in ("Reshape", "Flatten", "Squeeze", "Unsqueeze"):
                    reach_frontier.extend(o for o in cn.output if o)

        if any(n.op_type in spatial_ops for n in reach_nodes):
            return True
        if first_compute and all(
            (cn.op_type in seq_entry_ops) or
            (cn.op_type == "Softmax" and int(_get_attr(cn, "axis", -1 if self.opset_version >= 13 else 1)) in (-1, 3)) or
            (cn.op_type == "Transpose" and list(_get_attr(cn, "perm", [])) in ([0, 1, 3, 2], [0, 2, 1, 3])) or
            (cn.op_type in ("ReduceMean", "Pow"))
            for cn in first_compute
        ):
            return False
        if any(n.op_type in seq_entry_ops for n in reach_nodes):
            return False
        return True

    def _detect_3d_input_is_ncl(self, in_name: str, in_shape: tuple[int, ...]) -> bool:
        if len(in_shape) != 3 or int(in_shape[0]) != 1:
            return False
        ncl_entry_ops = {
            "Conv", "QLinearConv", "ConvTranspose", "QLinearConvTranspose",
            "MaxPool", "AveragePool", "GlobalAveragePool", "GlobalMaxPool",
            "QLinearAveragePool", "QLinearGlobalAveragePool",
            "BatchNormalization", "GroupNormalization", "InstanceNormalization",
        }
        frontier      = [in_name]
        seen_t: set[str] = set()
        first_compute: list[onnx.NodeProto] = []
        while frontier:
            cur_t = frontier.pop()
            if cur_t in seen_t:
                continue
            seen_t.add(cur_t)
            for cn in self.consumers.get(cur_t, []):
                if cn.op_type in ("QuantizeLinear", "DequantizeLinear", "Identity", "Dropout"):
                    frontier.extend(o for o in cn.output if o)
                else:
                    first_compute.append(cn)
        if any(cn.op_type in ncl_entry_ops for cn in first_compute):
            return True
        return False

    def _parse_single_input(self, vi: onnx.ValueInfoProto) -> tuple[str, tuple[int, ...], bool, bool]:
        primary_in_name = vi.name
        if primary_in_name not in self.shapes:
            raise ValueError(f"Primary input '{primary_in_name}' must have static shape.")

        in_onnx_shape = self.shapes[primary_in_name]
        in_elem_type  = self.elem_types.get(primary_in_name, TensorProto.FLOAT)
        if in_elem_type in (TensorProto.INT32, TensorProto.INT64, TensorProto.BOOL):
            in_is_nchw_4d = False
            in_is_ncl_3d  = False
        else:
            in_is_nchw_4d = self._detect_4d_input_is_nchw(primary_in_name, in_onnx_shape)
            in_is_ncl_3d  = self._detect_3d_input_is_ncl(primary_in_name, in_onnx_shape)

        if in_is_ncl_3d:
            in_nhwc      = (1, int(in_onnx_shape[2]), int(in_onnx_shape[1]))
            in_orig_nchw = (1, int(in_onnx_shape[1]), 1, int(in_onnx_shape[2]))
        else:
            in_nhwc, in_orig_nchw = _onnx_shape_to_nhwc(in_onnx_shape, nchw_4d=in_is_nchw_4d)
        input_is_float = (in_elem_type == TensorProto.FLOAT)

        in_cons = self.consumers.get(primary_in_name, [])
        if input_is_float:
            entry_q_node: onnx.NodeProto | None       = None
            pre_q_reshape_node: onnx.NodeProto | None = None
            if len(in_cons) == 1 and in_cons[0].op_type == "QuantizeLinear":
                entry_q_node = in_cons[0]
            elif len(in_cons) == 1 and in_cons[0].op_type in ("Flatten", "Reshape"):
                cand_r = in_cons[0]
                r_cons = self.consumers.get(cand_r.output[0], [])
                if len(r_cons) == 1 and r_cons[0].op_type == "QuantizeLinear":
                    pre_q_reshape_node = cand_r
                    entry_q_node       = r_cons[0]
            if entry_q_node is None:
                raise ValueError(
                    f"Float graph input '{primary_in_name}' must feed QuantizeLinear "
                    "(directly or after Flatten/Reshape)."
                )

            q_out_name = entry_q_node.output[0]
            in_scale_arr, in_zp_arr, in_dtype = self.get_qparams(
                entry_q_node.input[1],
                entry_q_node.input[2] if len(entry_q_node.input) > 2 else None,
                q_out_name,
            )
            in_scale = float(in_scale_arr.reshape(-1)[0])
            in_zp    = _scalar_zp(in_zp_arr, entry_q_node.name or "input_QuantizeLinear")
            self.consumed_nodes.add(id(entry_q_node))

            dq_out_names = []
            for cnode in self.consumers.get(q_out_name, []):
                if cnode.op_type == "DequantizeLinear":
                    dq_out_names.append(cnode.output[0])
                    self.consumed_nodes.add(id(cnode))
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
            self.tensors[primary_in_name]     = t_in
            self.alias_to_ir[primary_in_name] = primary_in_name
            self.alias_to_ir[q_out_name]      = primary_in_name
            for dqn in dq_out_names:
                self.alias_to_ir[dqn] = primary_in_name

            if pre_q_reshape_node is not None:
                self.consumed_nodes.add(id(pre_q_reshape_node))
                flat_out     = pre_q_reshape_node.output[0]
                flat_shape   = self.shapes.get(flat_out, (1, t_in.num_elements))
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
                self.tensors[flat_ir_name]  = t_flat
                self.alias_to_ir[flat_out]   = flat_ir_name
                self.alias_to_ir[q_out_name] = flat_ir_name
                for dqn in dq_out_names:
                    self.alias_to_ir[dqn] = flat_ir_name
                self.layers.append(LayerIR(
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
            in_dtype     = _dtype_from_onnx_elem(in_elem_type)
            in_scale     = 1.0
            in_zp        = 0 if in_elem_type == TensorProto.BOOL else (128 if in_dtype == DType.UINT8 else 0)
            dq_out_names = []
            for cnode in in_cons:
                if cnode.op_type == "DequantizeLinear":
                    sc_arr, zp_arr, _ = self.get_qparams(
                        cnode.input[1],
                        cnode.input[2] if len(cnode.input) > 2 else None,
                        primary_in_name,
                    )
                    in_scale = float(sc_arr.reshape(-1)[0])
                    in_zp    = _scalar_zp(zp_arr, cnode.name or "input_DequantizeLinear")
                    dq_out_names.append(cnode.output[0])
                    self.consumed_nodes.add(id(cnode))
                elif cnode.op_type.startswith("QLinear"):
                    if len(cnode.input) >= 3 and cnode.input[1] in self.consts:
                        sc_arr, zp_arr, _ = self.get_qparams(cnode.input[1], cnode.input[2], primary_in_name)
                        in_scale = float(sc_arr.reshape(-1)[0])
                        in_zp    = _scalar_zp(zp_arr, cnode.name or "input_QLinear")
            dq_out_name = dq_out_names[0] if dq_out_names else None
            in_scheme   = (
                QuantScheme.NONE
                if in_dtype == DType.INT32
                else (QuantScheme.PER_TENSOR_SYM if (in_dtype == DType.INT8 and in_zp == 0) else QuantScheme.PER_TENSOR_AFFINE)
            )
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
            self.tensors[primary_in_name]     = t_in
            self.alias_to_ir[primary_in_name] = primary_in_name
            for dqn in dq_out_names:
                self.alias_to_ir[dqn] = primary_in_name

        return primary_in_name, in_onnx_shape, input_is_float, in_is_nchw_4d

    def _parse_primary_input(self) -> None:
        if len(self.graph.input) == 0:
            raise ValueError("ONNX graph has no inputs.")
        init_names  = {i.name for i in self.graph.initializer}
        user_inputs = [vi for vi in self.graph.input if vi.name not in init_names]
        if len(user_inputs) == 0:
            raise ValueError(f"Expected >= 1 primary graph input, got 0.")

        self.input_names:       list[str]              = []
        self.input_onnx_shapes: list[tuple[int, ...]]  = []
        self.input_is_floats:   list[bool]             = []
        first_nchw_4d = False
        for idx_u, vi in enumerate(user_inputs):
            in_name, in_shape, is_flt, is_nchw = self._parse_single_input(vi)
            self.input_names.append(in_name)
            self.input_onnx_shapes.append(in_shape)
            self.input_is_floats.append(is_flt)
            if idx_u == 0:
                first_nchw_4d = is_nchw

        self.primary_in_name = self.input_names[0]
        self.in_onnx_shape   = self.input_onnx_shapes[0]
        self.input_is_float  = self.input_is_floats[0]
        self.in_is_nchw_4d   = first_nchw_4d

    # Constant & QDQ Parameter Helpers -------------------------------------------------------------

    def coerce_q_const(self, arr: np.ndarray, elem_type: int | None = None) -> tuple[np.ndarray, DType | None]:
        dt_str = str(arr.dtype)
        if dt_str == "int4" or elem_type == TensorProto.INT4:
            return np.ascontiguousarray(arr.astype(np.int8)), DType.INT4
        if dt_str == "uint4" or elem_type == TensorProto.UINT4:
            return np.ascontiguousarray(arr.astype(np.uint8)), DType.UINT4
        return np.asarray(arr), None

    def get_qparams(
        self,
        scale_name: str,
        zp_name: str | None,
        out_tensor_name: str | None = None,
    ) -> tuple[np.ndarray, np.ndarray, DType]:
        if scale_name not in self.consts:
            raise ValueError(f"Quantization scale '{scale_name}' must be a constant initializer.")
        scale = np.asarray(self.consts[scale_name], dtype=np.float32)
        if zp_name and zp_name in self.consts:
            zp, zp_4b = self.coerce_q_const(self.consts[zp_name], self.elem_types.get(zp_name))
            if zp_4b is not None:
                return scale, zp, zp_4b
        else:
            et = self.elem_types.get(out_tensor_name or "", TensorProto.INT8)
            if et == TensorProto.INT4:
                return scale, np.zeros(scale.shape, dtype=np.int8), DType.INT4
            if et == TensorProto.UINT4:
                return scale, np.zeros(scale.shape, dtype=np.uint8), DType.UINT4
            np_dt = np.uint8 if et == TensorProto.UINT8 else np.int8
            zp    = np.zeros(scale.shape, dtype=np_dt)

        if zp.dtype not in (np.int8, np.uint8, np.int32):
            raise ValueError(
                f"Expected INT8/UINT8/INT4/UINT4 activations/weights (or INT32 bias), "
                f"got dtype={zp.dtype} on '{zp_name}'."
            )
        dt = DType.UINT8 if zp.dtype == np.uint8 else DType.INT8
        return scale, zp, dt

    def is_const_expr(self, tname: str, _visited: set[str] | None = None) -> bool:
        if not tname:
            return False
        if tname in self.consts:
            return True
        if tname not in self.producer:
            return False
        vis = set() if _visited is None else _visited
        if tname in vis:
            return False
        p = self.producer[tname]
        if p.op_type not in _STATIC_CONST_OPS:
            return False
        inps = [inp for inp in p.input if inp]
        return bool(inps) and all(self.is_const_expr(inp, vis | {tname}) for inp in inps)

    def mark_const_expr_consumed(self, tname: str, _visited: set[str] | None = None) -> None:
        if not tname or tname not in self.producer:
            return
        vis = set() if _visited is None else _visited
        if tname in vis:
            return
        p = self.producer[tname]
        if p.op_type in _STATIC_CONST_OPS:
            self.consumed_nodes.add(id(p))
            for inp in p.input:
                if inp and inp not in self.consts:
                    self.mark_const_expr_consumed(inp, vis | {tname})

    def peek_const_fp(self, tname: str) -> np.ndarray:
        if tname in self.consts:
            c_arr, _ = self.coerce_q_const(self.consts[tname], self.elem_types.get(tname))
            return np.asarray(c_arr, dtype=np.float64)
        p   = self.producer[tname]
        pop = p.op_type
        if pop == "DequantizeLinear":
            q_arr  = self.peek_const_fp(p.input[0])
            sc     = self.peek_const_fp(p.input[1])
            zp     = self.peek_const_fp(p.input[2]) if (len(p.input) > 2 and p.input[2]) else np.zeros_like(sc)
            bsz    = int(_get_attr(p, "block_size", 0))
            ax_raw = _get_attr(p, "axis", 1)
            ax     = (int(ax_raw) + q_arr.ndim if int(ax_raw) < 0 else int(ax_raw)) if q_arr.ndim > 0 else 0
            if bsz > 0 and q_arr.ndim > 0:
                sc_e = np.take(np.repeat(sc, bsz, axis=ax), np.arange(q_arr.shape[ax]), axis=ax)
                zp_e = np.take(np.repeat(zp, bsz, axis=ax), np.arange(q_arr.shape[ax]), axis=ax)
            elif sc.ndim == 1 and q_arr.ndim > 1 and sc.size != 1:
                bsh    = [1] * q_arr.ndim
                ax_use = ax if (_get_attr(p, "axis", None) is not None and ax < q_arr.ndim and q_arr.shape[ax] == sc.size) else (0 if q_arr.shape[0] == sc.size else 1)
                bsh[ax_use] = sc.size
                sc_e, zp_e  = sc.reshape(bsh), zp.reshape(bsh)
            else:
                sc_e, zp_e = sc, zp
            return (q_arr - zp_e) * sc_e
        if pop in ("Identity", "Cast"):
            return self.peek_const_fp(p.input[0])
        if pop == "Reshape":
            arr0 = self.peek_const_fp(p.input[0])
            sh_r = [int(v) for v in self.peek_const_fp(p.input[1]).reshape(-1)]
            return arr0.reshape(sh_r)
        if pop == "Transpose":
            arr0 = self.peek_const_fp(p.input[0])
            perm = _get_attr(p, "perm", None)
            return np.transpose(arr0, [int(v) for v in perm]) if perm is not None else np.transpose(arr0)
        if pop == "Unsqueeze":
            arr0   = self.peek_const_fp(p.input[0])
            axes_u = (
                [int(v) for v in self.peek_const_fp(p.input[1]).reshape(-1)]
                if (len(p.input) > 1 and p.input[1])
                else [int(v) for v in _get_attr(p, "axes", [0])]
            )
            out_rk = arr0.ndim + len(axes_u)
            for ax_u in sorted(a + out_rk if a < 0 else a for a in axes_u):
                arr0 = np.expand_dims(arr0, axis=ax_u)
            return arr0
        if pop == "Squeeze":
            arr0 = self.peek_const_fp(p.input[0])
            if len(p.input) > 1 and p.input[1]:
                axes_s = tuple(int(a + arr0.ndim if a < 0 else a) for a in self.peek_const_fp(p.input[1]).reshape(-1))
                return np.squeeze(arr0, axis=axes_s)
            if _get_attr(p, "axes", None) is not None:
                axes_s = tuple(int(a + arr0.ndim if a < 0 else a) for a in _get_attr(p, "axes"))
                return np.squeeze(arr0, axis=axes_s)
            return np.squeeze(arr0)
        if pop == "Expand":
            arr0 = self.peek_const_fp(p.input[0])
            sh_e = tuple(int(v) for v in self.peek_const_fp(p.input[1]).reshape(-1))
            return np.broadcast_to(arr0, sh_e).copy()
        if pop == "Add":
            return self.peek_const_fp(p.input[0]) + self.peek_const_fp(p.input[1])
        if pop == "Sub":
            return self.peek_const_fp(p.input[0]) - self.peek_const_fp(p.input[1])
        if pop == "Mul":
            return self.peek_const_fp(p.input[0]) * self.peek_const_fp(p.input[1])
        if pop == "Div":
            return self.peek_const_fp(p.input[0]) / self.peek_const_fp(p.input[1])
        if pop in _NONLINEAR_OPS:
            return _make_nonlinear_fn(p)(self.peek_const_fp(p.input[0]))
        raise ValueError(f"Unsupported static constant expression op '{pop}' on '{tname}'.")

    def eval_const_fp(self, tname: str) -> np.ndarray:
        if tname in self.consts:
            c_arr, _ = self.coerce_q_const(self.consts[tname], self.elem_types.get(tname))
            return np.asarray(c_arr, dtype=np.float64)
        self.mark_const_expr_consumed(tname)
        return self.peek_const_fp(tname)

    def const_expr_shape(self, tname: str) -> tuple[int, ...]:
        if tname in self.shapes:
            return self.shapes[tname]
        if tname in self.consts:
            return tuple(int(d) for d in np.asarray(self.consts[tname]).shape)
        return tuple(int(d) for d in self.peek_const_fp(tname).shape)

    def is_channel_affine_const(self, tname: str, ch: int) -> bool:
        if not self.is_const_expr(tname):
            return False
        sh = self.const_expr_shape(tname)
        sz = int(np.prod(sh)) if sh else 1
        if sz == 1:
            return True
        return len(sh) >= 1 and sh[-1] == ch and sz == ch

    def scalar_const_val(self, tname: str) -> float | None:
        if not self.is_const_expr(tname):
            return None
        arr = self.peek_const_fp(tname)
        if arr.size != 1:
            return None
        return float(arr.reshape(-1)[0])

    # Static Weight, Group-Quant & Bias Extraction -------------------------------------------------

    def _find_int_const_leaf(self, tname: str) -> str | None:
        cur  = tname
        seen: set[str] = set()
        while cur and cur not in seen:
            seen.add(cur)
            if cur in self.producer and self.producer[cur].op_type in ("Identity", "Reshape", "Transpose", "Squeeze", "Unsqueeze", "Cast"):
                p_in = self.producer[cur].input[0]
                if self.producer[cur].op_type == "Cast" and p_in in self.consts:
                    return p_in
                cur = p_in
                continue
            if cur in self.consts:
                arr  = self.consts[cur]
                dt_s = str(arr.dtype)
                if dt_s in ("int4", "uint4") or self.elem_types.get(cur) in (TensorProto.INT4, TensorProto.UINT4) or np.issubdtype(arr.dtype, np.integer):
                    return cur
            break
        return None

    def _replay_int_expr(self, tname: str, leaf_name: str, leaf_arr: np.ndarray) -> np.ndarray:
        if tname == leaf_name:
            return leaf_arr
        p   = self.producer[tname]
        pop = p.op_type
        sub = self._replay_int_expr(p.input[0], leaf_name, leaf_arr)
        if pop in ("Identity", "Cast"):
            return sub
        if pop == "Reshape":
            sh_r = [int(v) for v in self.peek_const_fp(p.input[1]).reshape(-1)]
            return sub.reshape(sh_r)
        if pop == "Transpose":
            perm = _get_attr(p, "perm", None)
            return np.transpose(sub, [int(v) for v in perm]) if perm is not None else np.transpose(sub)
        if pop == "Unsqueeze":
            axes_u = (
                [int(v) for v in self.peek_const_fp(p.input[1]).reshape(-1)]
                if (len(p.input) > 1 and p.input[1])
                else [int(v) for v in _get_attr(p, "axes", [0])]
            )
            out_rk = sub.ndim + len(axes_u)
            for ax_u in sorted(a + out_rk if a < 0 else a for a in axes_u):
                sub = np.expand_dims(sub, axis=ax_u)
            return sub
        if pop == "Squeeze":
            if len(p.input) > 1 and p.input[1]:
                axes_s = tuple(int(a + sub.ndim if a < 0 else a) for a in self.peek_const_fp(p.input[1]).reshape(-1))
                return np.squeeze(sub, axis=axes_s)
            return np.squeeze(sub)
        raise ValueError(f"Unsupported integer weight transform '{pop}' on '{tname}'.")

    def extract_weight_full(self, w_input_name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, DType, int]:
        """Extract static quantized weights `(w_q, sc_full, zp_full, w_dtype, explicit_block_size)`."""
        transforms: list[tuple[str, Any]] = []
        cur = w_input_name
        while cur in self.producer and self.producer[cur].op_type in ("Identity", "Reshape", "Transpose", "Squeeze", "Unsqueeze"):
            pn  = self.producer[cur]
            pop = pn.op_type
            if pop == "Reshape":
                sh_r = [int(v) for v in self.peek_const_fp(pn.input[1]).reshape(-1)]
                transforms.append(("reshape", sh_r))
            elif pop == "Transpose":
                perm = _get_attr(pn, "perm", None)
                transforms.append(("transpose", [int(v) for v in perm] if perm is not None else None))
            elif pop == "Unsqueeze":
                axes_u = (
                    [int(v) for v in self.peek_const_fp(pn.input[1]).reshape(-1)]
                    if (len(pn.input) > 1 and pn.input[1])
                    else [int(v) for v in _get_attr(pn, "axes", [0])]
                )
                transforms.append(("unsqueeze", axes_u))
            elif pop == "Squeeze":
                axes_s = (
                    [int(v) for v in self.peek_const_fp(pn.input[1]).reshape(-1)]
                    if (len(pn.input) > 1 and pn.input[1])
                    else (list(_get_attr(pn, "axes")) if _get_attr(pn, "axes", None) is not None else None)
                )
                transforms.append(("squeeze", axes_s))
            cur = pn.input[0]

        hint_block_size = 0
        if cur in self.producer and self.producer[cur].op_type == "DequantizeLinear":
            dq = self.producer[cur]
            self.mark_const_expr_consumed(w_input_name)
            q_name = dq.input[0]
            if q_name not in self.consts:
                raise ValueError(f"Expected constant quantized weight '{q_name}'.")
            w_pre, dt4 = self.coerce_q_const(self.consts[q_name], self.elem_types.get(q_name))
            bsz        = int(_get_attr(dq, "block_size", 0))
            sc_raw     = np.asarray(self.peek_const_fp(dq.input[1]), dtype=np.float32)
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
                w_dt       = DType.INT4 if ((bsz > 0 or has_reshaped_groups) and is_i4_vals) else DType.INT8
            elif w_pre.dtype == np.uint8:
                is_u4_vals = bool(np.all(w_pre <= 15))
                w_dt       = DType.UINT4 if ((bsz > 0 or has_reshaped_groups) and is_u4_vals) else DType.UINT8
            else:
                raise ValueError(f"Expected int4/uint4/int8/uint8 quantized weights on '{q_name}', got {w_pre.dtype}.")

            zp_np_dt = np.uint8 if w_dt in (DType.UINT8, DType.UINT4) else np.int8
            if len(dq.input) > 2 and dq.input[2]:
                zp_name = dq.input[2]
                if zp_name in self.consts:
                    zp_raw, _ = self.coerce_q_const(self.consts[zp_name], self.elem_types.get(zp_name))
                    zp_raw    = zp_raw.astype(zp_np_dt)
                else:
                    zp_raw = np.rint(self.peek_const_fp(zp_name)).astype(zp_np_dt)
            else:
                zp_raw = np.zeros(sc_raw.shape, dtype=zp_np_dt)

            if bsz > 0:
                ax_raw          = int(_get_attr(dq, "axis", 1))
                ax              = ax_raw + w_pre.ndim if ax_raw < 0 else ax_raw
                sc_pre          = np.take(np.repeat(sc_raw, bsz, axis=ax), np.arange(w_pre.shape[ax]), axis=ax)
                zp_pre          = np.take(np.repeat(zp_raw, bsz, axis=ax), np.arange(w_pre.shape[ax]), axis=ax)
                hint_block_size = bsz
            elif sc_raw.ndim == 1 and w_pre.ndim > 1 and sc_raw.size != 1:
                ax_attr = _get_attr(dq, "axis", None)
                if ax_attr is not None:
                    ax = int(ax_attr) + w_pre.ndim if int(ax_attr) < 0 else int(ax_attr)
                else:
                    ax = 0 if w_pre.shape[0] == sc_raw.size else 1
                bsh     = [1] * w_pre.ndim
                bsh[ax] = sc_raw.size
                sc_pre  = np.broadcast_to(sc_raw.reshape(bsh), w_pre.shape)
                zp_pre  = np.broadcast_to(zp_raw.reshape(bsh), w_pre.shape)
            else:
                if sc_raw.ndim < w_pre.ndim and has_reshaped_groups:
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
                    for cs, ws in zip(sc_raw.shape, w_pre.shape):
                        if cs == 1 and ws in LOWBIT_GROUP_SIZES:
                            hint_block_size = int(ws)
                            break
                sc_pre = np.broadcast_to(sc_raw, w_pre.shape)
                zp_pre = np.broadcast_to(zp_raw, w_pre.shape)

        elif cur in self.producer and self.producer[cur].op_type == "Mul" and self.is_const_expr(w_input_name):
            mul_n = self.producer[cur]
            self.mark_const_expr_consumed(w_input_name)
            matched_decomp = None
            for diff_inp, sc_inp in ((mul_n.input[0], mul_n.input[1]), (mul_n.input[1], mul_n.input[0])):
                if diff_inp in self.producer and self.producer[diff_inp].op_type == "Sub":
                    sub_n  = self.producer[diff_inp]
                    w_leaf = self._find_int_const_leaf(sub_n.input[0])
                    if w_leaf is not None:
                        matched_decomp = (w_leaf, sub_n.input[0], sub_n.input[1], sc_inp)
                        break
                else:
                    w_leaf = self._find_int_const_leaf(diff_inp)
                    if w_leaf is not None:
                        matched_decomp = (w_leaf, diff_inp, None, sc_inp)
                        break
            if matched_decomp is None:
                raise ValueError(f"Weight input '{w_input_name}' Mul subgraph has no integer quantized weight leaf.")

            w_leaf_name, w_branch, zp_branch, sc_branch = matched_decomp
            raw_leaf, dt4 = self.coerce_q_const(self.consts[w_leaf_name], self.elem_types.get(w_leaf_name))
            if dt4 is not None:
                w_dt     = dt4
                w_leaf_q = raw_leaf
            elif np.issubdtype(raw_leaf.dtype, np.signedinteger):
                if np.all((raw_leaf >= -8) & (raw_leaf <= 7)):
                    w_dt     = DType.INT4
                    w_leaf_q = raw_leaf.astype(np.int8)
                elif raw_leaf.dtype == np.int8:
                    w_dt     = DType.INT8
                    w_leaf_q = raw_leaf
                else:
                    raise ValueError(f"Unsupported integer weight range on '{w_leaf_name}'.")
            elif np.issubdtype(raw_leaf.dtype, np.unsignedinteger):
                if np.all(raw_leaf <= 15):
                    w_dt     = DType.UINT4
                    w_leaf_q = raw_leaf.astype(np.uint8)
                elif raw_leaf.dtype == np.uint8:
                    w_dt     = DType.UINT8
                    w_leaf_q = raw_leaf
                else:
                    raise ValueError(f"Unsupported unsigned weight range on '{w_leaf_name}'.")
            else:
                raise ValueError(f"Unsupported weight leaf dtype {raw_leaf.dtype} on '{w_leaf_name}'.")

            w_pre    = self._replay_int_expr(w_branch, w_leaf_name, w_leaf_q)
            sc_raw   = np.asarray(self.peek_const_fp(sc_branch), dtype=np.float32)
            zp_np_dt = np.uint8 if w_dt in (DType.UINT8, DType.UINT4) else np.int8
            if zp_branch is not None:
                zp_raw = np.rint(self.peek_const_fp(zp_branch)).astype(zp_np_dt)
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

        w_cur  = np.ascontiguousarray(w_pre)
        sc_cur = np.ascontiguousarray(sc_pre, dtype=np.float32)
        zp_cur = np.ascontiguousarray(zp_pre)
        for kind, param in reversed(transforms):
            if kind == "reshape":
                w_cur  = w_cur.reshape(param)
                sc_cur = sc_cur.reshape(param)
                zp_cur = zp_cur.reshape(param)
            elif kind == "transpose":
                w_cur  = np.transpose(w_cur, param)  if param is not None else np.transpose(w_cur)
                sc_cur = np.transpose(sc_cur, param) if param is not None else np.transpose(sc_cur)
                zp_cur = np.transpose(zp_cur, param) if param is not None else np.transpose(zp_cur)
            elif kind == "unsqueeze":
                out_rk = w_cur.ndim + len(param)
                for ax_u in sorted(a + out_rk if a < 0 else a for a in param):
                    w_cur  = np.expand_dims(w_cur, axis=ax_u)
                    sc_cur = np.expand_dims(sc_cur, axis=ax_u)
                    zp_cur = np.expand_dims(zp_cur, axis=ax_u)
            elif kind == "squeeze":
                if param is not None:
                    axes_s = tuple(int(a + w_cur.ndim if a < 0 else a) for a in param)
                    w_cur  = np.squeeze(w_cur, axis=axes_s)
                    sc_cur = np.squeeze(sc_cur, axis=axes_s)
                    zp_cur = np.squeeze(zp_cur, axis=axes_s)
                else:
                    w_cur  = np.squeeze(w_cur)
                    sc_cur = np.squeeze(sc_cur)
                    zp_cur = np.squeeze(zp_cur)

        return (
            np.ascontiguousarray(w_cur),
            np.ascontiguousarray(sc_cur, dtype=np.float32),
            np.ascontiguousarray(zp_cur),
            w_dt,
            hint_block_size,
        )

    def resolve_nk_quant_params(
        self,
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

    def extract_bias_fp32(
        self,
        b_input_name: str | None,
        out_c: int,
        in_scale_f: float | None = None,
        w_scale_vec: np.ndarray | None = None,
    ) -> np.ndarray | None:
        if not b_input_name:
            return None
        if b_input_name in self.producer and self.producer[b_input_name].op_type == "DequantizeLinear":
            dq = self.producer[b_input_name]
            self.consumed_nodes.add(id(dq))
            q_name = dq.input[0]
            b_q    = np.asarray(self.consts[q_name])
            b_scale, b_zp, _ = self.get_qparams(
                dq.input[1],
                dq.input[2] if len(dq.input) > 2 else None,
                q_name,
            )
            b_fp = (b_q.astype(np.float64) - b_zp.astype(np.float64)) * b_scale.astype(np.float64)
            return np.broadcast_to(b_fp.reshape(-1), (out_c,)).astype(np.float32).copy()
        if b_input_name in self.consts:
            arr_b = np.asarray(self.consts[b_input_name])
            if arr_b.dtype == np.int32:
                if in_scale_f is None or w_scale_vec is None:
                    raise ValueError(f"INT32 quantized bias '{b_input_name}' requires per-channel w_scale_vec.")
                b_fp = np.broadcast_to(arr_b.reshape(-1), (out_c,)).astype(np.float64) * (
                    np.float64(in_scale_f) * w_scale_vec.astype(np.float64)
                )
                return b_fp.astype(np.float32)
            return np.broadcast_to(arr_b.astype(np.float64).reshape(-1), (out_c,)).astype(np.float32).copy()
        if self.is_const_expr(b_input_name):
            b_fp = self.eval_const_fp(b_input_name)
            return np.broadcast_to(b_fp.reshape(-1), (out_c,)).astype(np.float32).copy()
        raise ValueError(f"Unsupported bias input '{b_input_name}'.")

    def extract_bias(self, b_input_name: str | None, in_scale_f: float, w_scale_vec: np.ndarray, out_c: int) -> np.ndarray:
        if not b_input_name:
            return np.zeros((out_c,), dtype=np.int32)
        if b_input_name in self.producer and self.producer[b_input_name].op_type == "DequantizeLinear":
            dq = self.producer[b_input_name]
            self.consumed_nodes.add(id(dq))
            q_name = dq.input[0]
            b_q    = np.asarray(self.consts[q_name])
            b_scale, b_zp, _ = self.get_qparams(
                dq.input[1],
                dq.input[2] if len(dq.input) > 2 else None,
                q_name,
            )
            b_zp_i32 = np.asarray(b_zp, dtype=np.int32)
            if np.any(b_zp_i32 != 0):
                b_q = b_q.astype(np.int32) - b_zp_i32
            if b_q.dtype == np.int32:
                target_scale = np.float64(in_scale_f) * w_scale_vec.astype(np.float64)
                ratio        = b_scale.astype(np.float64).reshape(-1) / np.maximum(target_scale.reshape(-1), 1e-30)
                if np.allclose(ratio, 1.0, rtol=1e-2, atol=1e-5):
                    return np.broadcast_to(b_q.reshape(-1), (out_c,)).astype(np.int32).copy()
                b_fp = np.broadcast_to(b_q.astype(np.float64).reshape(-1), (out_c,)) * np.broadcast_to(b_scale.astype(np.float64).reshape(-1), (out_c,))
                return np.rint(b_fp / target_scale.reshape(out_c)).astype(np.int32)
            b_fp = np.broadcast_to((b_q.astype(np.float64) * b_scale.astype(np.float64)).reshape(-1), (out_c,))
            return np.rint(b_fp / (np.float64(in_scale_f) * w_scale_vec.astype(np.float64))).astype(np.int32)
        if b_input_name in self.consts:
            arr_b = np.asarray(self.consts[b_input_name])
            if arr_b.dtype == np.int32:
                return np.broadcast_to(arr_b.reshape(-1), (out_c,)).astype(np.int32).copy()
            b_fp = np.broadcast_to(arr_b.astype(np.float64).reshape(-1), (out_c,))
            return np.rint(b_fp / (np.float64(in_scale_f) * w_scale_vec.astype(np.float64))).astype(np.int32)
        if self.is_const_expr(b_input_name):
            b_fp = np.broadcast_to(self.eval_const_fp(b_input_name).reshape(-1), (out_c,))
            return np.rint(b_fp / (np.float64(in_scale_f) * w_scale_vec.astype(np.float64))).astype(np.int32)
        raise ValueError(f"Unsupported bias input '{b_input_name}'.")

    def compute_linear_epilogue(
        self,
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
        w_zp_s8  = (w_zp_vec - 128) if w_dtype == DType.UINT8 else w_zp_vec
        if np.any((w_zp_s8 < -128) | (w_zp_s8 > 127)):
            raise ValueError(f"Shifted weight zero-point out of int8 range: {w_zp_s8}")

        z_x_s = (int(in_zp) - 128) if in_dtype == DType.UINT8 else int(in_zp)
        if w_dtype == DType.UINT8:
            w_s8          = w_raw_nk.astype(np.int32) - 128
            w_bytes_as_i8 = np.ascontiguousarray(w_raw_nk.astype(np.uint8).view(np.int8))
        else:
            w_s8          = w_raw_nk.astype(np.int32)
            w_bytes_as_i8 = np.ascontiguousarray(w_raw_nk.astype(np.int8))

        w_diff_sum_k = (w_s8 - w_zp_s8[:, None]).astype(np.int64).sum(axis=1)
        eff_bias_i32 = (raw_bias_i32.astype(np.int64) - np.int64(z_x_s) * w_diff_sum_k).astype(np.int32)

        per_channel = (w_scale_raw.size > 1) or (np.unique(w_zp_vec).size > 1)
        w_scale_vec = np.broadcast_to(w_scale_raw.reshape(-1), (out_c,)).astype(np.float32)
        if per_channel:
            q_scheme = QuantScheme.PER_CHANNEL_SYM
        else:
            q_scheme = QuantScheme.PER_TENSOR_SYM if np.all(w_zp_s8 == 0) else QuantScheme.PER_TENSOR_AFFINE

        real_mult           = (np.float64(in_scale_f) * w_scale_vec.astype(np.float64)) / np.float64(out_scale_f)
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

    def build_w4_or_w8_conv_params(
        self,
        *,
        op_label: str,
        node_name: str,
        in_dtype: DType,
        in_scale_f: float,
        in_zp: int,
        w_nhwc: np.ndarray,
        sc_nhwc: np.ndarray,
        zp_nhwc: np.ndarray,
        w_dtype: DType,
        w_hint_bsz: int,
        b_name: str | None,
        out_c: int,
        group: int,
        out_scale_f: float,
    ) -> dict[str, Any]:
        """Shared W4A8 (per-channel & group-quant) and W8A8 parameter builder for Conv & ConvTranspose."""
        if w_dtype in (DType.INT4, DType.UINT4):
            is_u4 = (w_dtype == DType.UINT4)
            grp_sz, w_scales_ng, w_zp_ng = self.resolve_nk_quant_params(
                sc_nhwc, zp_nhwc, w_hint_bsz, node_name or op_label
            )
            bias_fp32    = self.extract_bias_fp32(b_name, out_c, in_scale_f, w_scales_ng if grp_sz == 0 else None)
            w_bytes_i8   = np.ascontiguousarray(w_nhwc.astype(np.int8))
            raw_bias_i32 = np.zeros((out_c,), dtype=np.int32)
            if grp_sz > 0:
                q_scheme = QuantScheme.GROUP_SYM
                c_out_g  = out_c // group
                eb_parts, mu_parts, rs_parts, gm_parts, gz_parts = [], [], [], [], []
                for g_i in range(group):
                    sl = slice(g_i * c_out_g, (g_i + 1) * c_out_g)
                    eb_i, mu_i, rs_i, gm_i, gz_i = compute_group_quant_params(
                        weights_nk  = w_nhwc[sl],
                        in_scale    = in_scale_f,
                        in_zp       = in_zp,
                        in_dtype    = in_dtype,
                        w_scales_ng = w_scales_ng[sl],
                        out_scale   = out_scale_f,
                        group_size  = grp_sz,
                        w_zp_ng     = w_zp_ng[sl],
                        bias_fp32   = bias_fp32[sl] if bias_fp32 is not None else None,
                        is_uint4    = is_u4,
                        tile_k      = 16,
                    )
                    eb_parts.append(eb_i)
                    mu_parts.append(mu_i)
                    rs_parts.append(rs_i)
                    gm_parts.append(gm_i)
                    gz_parts.append(gz_i)
                eff_bias_i32 = np.concatenate(eb_parts, axis=0)
                mult_i32     = np.concatenate(mu_parts, axis=0)
                rshift_u8    = np.concatenate(rs_parts, axis=0)
                g_mult_u16   = np.concatenate(gm_parts, axis=0)
                g_wzp_s8     = np.concatenate(gz_parts, axis=0)
                w_zp_s8      = np.zeros((out_c,), dtype=np.int8)
                w_zp_u8      = np.full((out_c,), 8 if is_u4 else 0, dtype=np.uint8)
            else:
                g_mult_u16 = None
                g_wzp_s8   = None
                eff_bias_i32, mult_i32, rshift_u8, w_zp_s8 = compute_w4_per_channel_params(
                    weights_nk = w_nhwc,
                    in_scale   = in_scale_f,
                    in_zp      = in_zp,
                    in_dtype   = in_dtype,
                    w_scales   = w_scales_ng,
                    out_scale  = out_scale_f,
                    w_zp_raw   = w_zp_ng,
                    bias_fp32  = bias_fp32,
                    is_uint4   = is_u4,
                )
                w_zp_u8   = (w_zp_ng.astype(np.int16) & 0x0F).astype(np.uint8)
                per_ch_4b = (np.unique(w_scales_ng).size > 1) or (np.unique(w_zp_s8).size > 1)
                q_scheme  = (
                    QuantScheme.PER_CHANNEL_SYM
                    if per_ch_4b
                    else (QuantScheme.PER_TENSOR_SYM if np.all(w_zp_s8 == 0) else QuantScheme.PER_TENSOR_AFFINE)
                )
            return {
                "q_scheme":     q_scheme,
                "w_bytes_i8":   w_bytes_i8,
                "w_zp_s8":      w_zp_s8,
                "w_zp_u8":      w_zp_u8,
                "raw_bias_i32": raw_bias_i32,
                "eff_bias_i32": eff_bias_i32,
                "mult_i32":     mult_i32,
                "rshift_u8":    rshift_u8,
                "group_size":   grp_sz,
                "w_scales_ng":  w_scales_ng,
                "w_zp_ng":      w_zp_ng,
                "g_mult_u16":   g_mult_u16,
                "g_wzp_s8":     g_wzp_s8,
                "bias_fp32":    bias_fp32,
            }

        if not (np.allclose(sc_nhwc, sc_nhwc[:, :1]) and np.all(zp_nhwc == zp_nhwc[:, :1])):
            raise ValueError(f"Unsupported non-per-channel 8-bit {op_label} weight scale on '{node_name}'.")
        w_scale_1d   = sc_nhwc[:, 0].astype(np.float32)
        w_zp_1d      = zp_nhwc[:, 0]
        raw_bias_i32 = self.extract_bias(b_name, in_scale_f, w_scale_1d, out_c)
        w_bytes_i8, w_zp_s8, w_zp_u8, eff_bias_i32, mult_i32, rshift_u8, q_scheme = self.compute_linear_epilogue(
            in_dtype, in_scale_f, in_zp, w_nhwc, w_dtype, w_scale_1d, w_zp_1d,
            raw_bias_i32, out_c, out_scale_f,
        )
        return {
            "q_scheme":     q_scheme,
            "w_bytes_i8":   w_bytes_i8,
            "w_zp_s8":      w_zp_s8,
            "w_zp_u8":      w_zp_u8,
            "raw_bias_i32": raw_bias_i32,
            "eff_bias_i32": eff_bias_i32,
            "mult_i32":     mult_i32,
            "rshift_u8":    rshift_u8,
            "group_size":   0,
            "w_scales_ng":  None,
            "w_zp_ng":      None,
            "g_mult_u16":   None,
            "g_wzp_s8":     None,
            "bias_fp32":    None,
        }

    # Output Registration, Trailing LUTs & Tensor Layout Helpers -----------------------------------

    def register_q_output(
        self,
        q_out: str,
        out_dtype: DType,
        out_scale: float,
        out_zp: int,
        fallback_nhwc: tuple[int, int, int],
        orig_nchw_hint: tuple[int, int, int, int] | None,
        extra_aliases: list[str] | None = None,
        logical_shape_hint: tuple[int, ...] | None = None,
    ) -> TensorIR:
        dq_nodes = [n for n in self.consumers.get(q_out, []) if n.op_type == "DequantizeLinear"]
        for dqn in dq_nodes:
            self.consumed_nodes.add(id(dqn))
        dq_out = dq_nodes[0].output[0] if dq_nodes else None

        out_scheme = (
            QuantScheme.PER_TENSOR_SYM
            if (out_dtype == DType.INT8 and out_zp == 0)
            else QuantScheme.PER_TENSOR_AFFINE
        )
        if orig_nchw_hint is not None:
            if q_out in self.shapes and len(self.shapes[q_out]) == 4:
                nhwc, orig_nchw = _onnx_shape_to_nhwc(self.shapes[q_out], nchw_4d=True)
                log_shape: tuple[int, ...] | None = logical_shape_hint if logical_shape_hint is not None else self.shapes[q_out]
            else:
                nhwc, orig_nchw = fallback_nhwc, orig_nchw_hint
                log_shape       = logical_shape_hint if logical_shape_hint is not None else orig_nchw_hint
        else:
            nhwc      = fallback_nhwc
            orig_nchw = None
            log_shape = logical_shape_hint if logical_shape_hint is not None else self.shapes.get(q_out, fallback_nhwc)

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
        self.tensors[q_out]     = t_out
        self.alias_to_ir[q_out] = q_out
        for dqn in dq_nodes:
            self.alias_to_ir[dqn.output[0]] = q_out
        for ea in (extra_aliases or []):
            self.alias_to_ir[ea] = q_out
        return t_out

    def consume_output_qdq_and_activation(
        self,
        raw_out_name: str,
        orig_nchw_hint: tuple[int, int, int, int] | None,
        fallback_nhwc: tuple[int, int, int],
        logical_shape_hint: tuple[int, ...] | None = None,
    ) -> tuple[TensorIR, ActType, tuple[float, float] | None, tuple[onnx.NodeProto, onnx.NodeProto] | None]:
        """Match trailing QDQ + optional Relu/Clip (or direct nonlinear->QuantizeLinear)."""
        act_type                                   = ActType.NONE
        clip_bounds_fp: tuple[float, float] | None = None
        cur_name                                   = raw_out_name
        cons                                       = self.consumers.get(cur_name, [])

        if (
            raw_out_name not in self.graph_out_names and
            len(cons) == 1 and
            cons[0].op_type in _NONLINEAR_OPS and
            cons[0].output[0] not in self.graph_out_names
        ):
            nl_node  = cons[0]
            after_nl = self.consumers.get(nl_node.output[0], [])
            if len(after_nl) == 1 and after_nl[0].op_type == "QuantizeLinear":
                self.consumed_nodes.add(id(nl_node))
                self.consumed_nodes.add(id(after_nl[0]))
                synth_name = f"{raw_out_name}__pre_lut"
                t_synth    = TensorIR(
                    name            = synth_name,
                    shape_nhwc      = fallback_nhwc,
                    dtype           = DType.INT8,
                    quant_scheme    = QuantScheme.PER_TENSOR_SYM,
                    scale           = np.array(16.0 / 255.0, dtype=np.float32),
                    zero_point      = 0,
                    orig_nchw_shape = orig_nchw_hint,
                    logical_shape   = logical_shape_hint if logical_shape_hint is not None else (orig_nchw_hint or fallback_nhwc),
                )
                self.tensors[synth_name] = t_synth
                return t_synth, ActType.NONE, None, (nl_node, after_nl[0])

        if (
            raw_out_name not in self.graph_out_names and
            len(cons) == 1 and
            cons[0].op_type in ("Relu", "Clip") and
            cons[0].output[0] not in self.graph_out_names
        ):
            act_node  = cons[0]
            after_act = self.consumers.get(act_node.output[0], [])
            if len(after_act) == 1 and after_act[0].op_type == "QuantizeLinear":
                self.consumed_nodes.add(id(act_node))
                if act_node.op_type == "Relu":
                    act_type = ActType.RELU
                else:
                    act_type       = ActType.CLAMP
                    cmin           = float(self.eval_const_fp(act_node.input[1]).reshape(-1)[0]) if len(act_node.input) > 1 and self.is_const_expr(act_node.input[1]) else -np.inf
                    cmax           = float(self.eval_const_fp(act_node.input[2]).reshape(-1)[0]) if len(act_node.input) > 2 and self.is_const_expr(act_node.input[2]) else np.inf
                    clip_bounds_fp = (cmin, cmax)
                cur_name = act_node.output[0]
                cons     = after_act

        q_nodes = [n for n in cons if n.op_type == "QuantizeLinear"]
        if len(q_nodes) != 1:
            raise ValueError(
                f"Expected tensor '{cur_name}' to feed a single QuantizeLinear node, got {[n.op_type for n in cons]}."
            )
        q_node = q_nodes[0]
        self.consumed_nodes.add(id(q_node))
        q_out    = q_node.output[0]
        dq_nodes = [n for n in self.consumers.get(q_out, []) if n.op_type == "DequantizeLinear"]
        for dqn in dq_nodes:
            self.consumed_nodes.add(id(dqn))
        dq_out = dq_nodes[0].output[0] if dq_nodes else None

        if (
            act_type == ActType.NONE and
            len(dq_nodes) == 1 and
            len(self.consumers.get(q_out, [])) == 1 and
            q_out not in self.graph_out_names and
            dq_out not in self.graph_out_names
        ):
            dq_cons = self.consumers.get(dq_out, [])
            if (
                len(dq_cons) == 1 and
                dq_cons[0].op_type in ("Relu", "Clip") and
                dq_cons[0].output[0] not in self.graph_out_names
            ):
                act_node  = dq_cons[0]
                after_act = self.consumers.get(act_node.output[0], [])
                q2_nodes  = [n for n in after_act if n.op_type == "QuantizeLinear"]
                if len(after_act) == 1 and len(q2_nodes) == 1:
                    q2_node = q2_nodes[0]
                    self.consumed_nodes.add(id(act_node))
                    self.consumed_nodes.add(id(q2_node))
                    if act_node.op_type == "Relu":
                        act_type = ActType.RELU
                    else:
                        act_type       = ActType.CLAMP
                        cmin           = float(self.eval_const_fp(act_node.input[1]).reshape(-1)[0]) if len(act_node.input) > 1 and self.is_const_expr(act_node.input[1]) else -np.inf
                        cmax           = float(self.eval_const_fp(act_node.input[2]).reshape(-1)[0]) if len(act_node.input) > 2 and self.is_const_expr(act_node.input[2]) else np.inf
                        clip_bounds_fp = (cmin, cmax)
                    q_node = q2_node
                    q_out  = q2_node.output[0]

        out_scale_arr, out_zp_arr, out_dtype = self.get_qparams(
            q_node.input[1],
            q_node.input[2] if len(q_node.input) > 2 else None,
            q_out,
        )
        out_scale = float(out_scale_arr.reshape(-1)[0])
        out_zp    = _scalar_zp(out_zp_arr, q_node.name or q_out)
        t_out     = self.register_q_output(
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

    def emit_post_direct_lut_if_needed(
        self,
        t_pre: TensorIR,
        direct_nl: tuple[onnx.NodeProto, onnx.NodeProto] | None,
        orig_nchw_hint: tuple[int, int, int, int] | None,
    ) -> None:
        if direct_nl is None:
            return
        nl_node, q_node = direct_nl
        q_out           = q_node.output[0]
        out_sc_arr, out_zp_arr, out_dt = self.get_qparams(
            q_node.input[1],
            q_node.input[2] if len(q_node.input) > 2 else None,
            q_out,
        )
        out_sc  = float(out_sc_arr.reshape(-1)[0])
        out_zp  = _scalar_zp(out_zp_arr, q_node.name or q_out)
        t_final = self.register_q_output(
            q_out              = q_out,
            out_dtype          = out_dt,
            out_scale          = out_sc,
            out_zp             = out_zp,
            fallback_nhwc      = t_pre.shape_nhwc,
            orig_nchw_hint     = orig_nchw_hint,
            extra_aliases      = [nl_node.output[0]],
            logical_shape_hint = t_pre.logical_shape,
        )
        fn      = _make_nonlinear_fn(nl_node)
        lut     = build_lut_256(
            fn,
            t_pre.dtype,
            float(t_pre.scale.reshape(-1)[0]),
            int(t_pre.zero_point),
            out_dt,
            out_sc,
            out_zp,
        )
        h, w, c = t_pre.shape_nhwc
        self.layers.append(LayerIR(
            name         = nl_node.name or f"lut_{len(self.layers)}",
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

    def consume_optional_passthrough_qdq(
        self,
        raw_out: str,
        src_t: TensorIR,
        out_nhwc: tuple[int, int, int],
        orig_nchw_hint: tuple[int, int, int, int] | None,
        logical_shape_hint: tuple[int, ...] | None = None,
    ) -> tuple[TensorIR, ActType, tuple[float, float] | None]:
        out_cons = self.consumers.get(raw_out, [])
        if any(c.op_type == "QuantizeLinear" for c in out_cons) or (
            raw_out not in self.graph_out_names and
            len(out_cons) == 1 and
            out_cons[0].op_type in ("Relu", "Clip") and
            out_cons[0].output[0] not in self.graph_out_names
        ):
            t_out, act_type, clip_fp, direct_nl = self.consume_output_qdq_and_activation(
                raw_out,
                orig_nchw_hint     = orig_nchw_hint,
                fallback_nhwc      = out_nhwc,
                logical_shape_hint = logical_shape_hint,
            )
            assert direct_nl is None
            return t_out, act_type, clip_fp

        dq_nodes = [c for c in out_cons if c.op_type == "DequantizeLinear"]
        for dqn in dq_nodes:
            self.consumed_nodes.add(id(dqn))
        dq_out = dq_nodes[0].output[0] if dq_nodes else raw_out

        log_shape = (
            logical_shape_hint
            if logical_shape_hint is not None
            else (orig_nchw_hint if orig_nchw_hint is not None else self.shapes.get(raw_out, out_nhwc))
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
        self.tensors[raw_out]     = t_out
        self.alias_to_ir[raw_out] = raw_out
        for dqn in dq_nodes:
            self.alias_to_ir[dqn.output[0]] = raw_out
        return t_out, ActType.NONE, None

    def split_rescaled_layout_output(
        self,
        src_t: TensorIR,
        t_final: TensorIR,
        act_type: ActType,
        clip_fp: tuple[float, float] | None,
    ) -> tuple[TensorIR, tuple[TensorIR, bytes] | None]:
        """Keep data-movement op byte-exact and emit trailing LUT if rescaled."""
        in_sc  = float(src_t.scale.reshape(-1)[0])
        out_sc = float(t_final.scale.reshape(-1)[0])
        in_zp  = int(src_t.zero_point)
        out_zp = int(t_final.zero_point)
        needs_rescale = (
            src_t.dtype != t_final.dtype or
            in_zp != out_zp or
            not np.isclose(in_sc, out_sc, rtol=1e-5, atol=1e-7) or
            act_type != ActType.NONE
        )
        if not needs_rescale:
            return t_final, None

        mid_name = f"{t_final.name}__pre_rescale_{len(self.tensors)}"
        t_mid    = TensorIR(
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
        self.tensors[mid_name] = t_mid
        cmin, cmax = _compute_clamp_bounds_for_dtype(t_final.dtype, act_type, out_sc, out_zp, clip_fp)
        lut        = build_lut_256(lambda x: x, src_t.dtype, in_sc, in_zp, t_final.dtype, out_sc, out_zp, cmin, cmax)
        return t_mid, (t_final, lut)

    def emit_trailing_rescale_lut(self, op_name: str, t_mid: TensorIR, post_lut: tuple[TensorIR, bytes] | None) -> None:
        if post_lut is None:
            return
        t_final, lut = post_lut
        oh, ow, oc   = t_final.shape_nhwc
        self.layers.append(LayerIR(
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

    def ensure_row_major_tensor(self, t_src: TensorIR) -> TensorIR:
        """If `t_src` came from NCHW `Flatten(2)` (`[1, C, S]` logical vs `[1, S, C]` memory), transpose to row-major."""
        if not t_src.nchw_flattened_cs:
            return t_src
        _, s_len, c_len = t_src.shape_nhwc
        rm_name         = f"{t_src.name}__rowmajor_{len(self.tensors)}"
        rm_log          = t_src.logical_shape if t_src.logical_shape is not None else (1, c_len, s_len)
        t_rm            = TensorIR(
            name          = rm_name,
            shape_nhwc    = (1, c_len, s_len),
            dtype         = t_src.dtype,
            quant_scheme  = t_src.quant_scheme,
            scale         = t_src.scale.copy(),
            zero_point    = int(t_src.zero_point),
            logical_shape = rm_log,
        )
        self.tensors[rm_name] = t_rm
        self.layers.append(LayerIR(
            name            = f"nchw_to_cs_{len(self.layers)}",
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

    def materialize_const_tensor(
        self,
        const_name: str,
        target_nhwc: tuple[int, int, int],
        logical_shape: tuple[int, ...] | None,
        orig_nchw_shape: tuple[int, int, int, int] | None,
        ref_dtype: DType,
        negate: bool = False,
    ) -> TensorIR:
        """Materialize a constant QDQ / float initializer (e.g. ViT `cls_token` or `pos_embed`) into the arena."""
        cache_key = (const_name, target_nhwc, negate)
        if cache_key in self.const_tensor_cache:
            return self.const_tensor_cache[cache_key]

        n_elem = int(target_nhwc[0] * target_nhwc[1] * target_nhwc[2])
        if (
            not negate and
            const_name in self.producer and
            self.producer[const_name].op_type == "DequantizeLinear" and
            self.producer[const_name].input[0] in self.consts
        ):
            dq = self.producer[const_name]
            self.consumed_nodes.add(id(dq))
            q_raw            = np.asarray(self.consts[dq.input[0]])
            sc_arr, zp_arr, c_dt = self.get_qparams(dq.input[1], dq.input[2] if len(dq.input) > 2 else None, dq.input[0])
            if sc_arr.size == 1 and zp_arr.size <= 1 and q_raw.dtype in (np.int8, np.uint8):
                c_scale = float(sc_arr.reshape(-1)[0])
                c_zp    = _scalar_zp(zp_arr, const_name)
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
            fp_arr = self.eval_const_fp(const_name)
            if negate:
                fp_arr = -fp_arr
            if orig_nchw_shape is not None:
                fp_view = np.ascontiguousarray(np.broadcast_to(fp_arr, orig_nchw_shape)[0].transpose(1, 2, 0))
            elif logical_shape is not None and fp_arr.size != n_elem:
                fp_view = np.ascontiguousarray(np.broadcast_to(fp_arr, logical_shape).reshape(target_nhwc))
            else:
                fp_view = np.ascontiguousarray(np.broadcast_to(fp_arr.reshape(-1), (n_elem,)).reshape(target_nhwc))
            c_dt       = ref_dtype
            qmin, qmax = c_dt.qmin_qmax
            if c_dt == DType.UINT8:
                f_lo    = min(0.0, float(np.min(fp_view))) if fp_view.size else 0.0
                f_hi    = max(0.0, float(np.max(fp_view))) if fp_view.size else 0.0
                c_scale = max((f_hi - f_lo) / 255.0, 1e-6)
                c_zp    = int(np.clip(round(-f_lo / c_scale), 0, 255))
            else:
                max_abs = float(np.max(np.abs(fp_view))) if fp_view.size else 0.0
                c_scale = max(max_abs / 127.0, 1e-6)
                c_zp    = 0
            q_use = np.clip(np.rint(fp_view / c_scale) + c_zp, qmin, qmax).astype(_np_dtype_for(c_dt))

        c_scheme = QuantScheme.PER_TENSOR_SYM if (c_dt == DType.INT8 and c_zp == 0) else QuantScheme.PER_TENSOR_AFFINE
        t_anchor = self.tensors[self.primary_in_name]
        if t_anchor.dtype not in (DType.INT8, DType.UINT8):
            for t_cand in self.tensors.values():
                if t_cand.dtype in (DType.INT8, DType.UINT8):
                    t_anchor = t_cand
                    break
        k_anchor = t_anchor.shape_nhwc[2]
        eff_b          = (q_use.reshape(n_elem).astype(np.int32) - int(c_zp)).astype(np.int32)
        mult_1, rsh_1  = quantize_multiplier(np.ones((n_elem,), dtype=np.float64))
        qmin_c, qmax_c = c_dt.qmin_qmax

        flat_const_name = f"{const_name}__const1d_{len(self.tensors)}"
        need_reshape    = target_nhwc[:2] != (1, 1)
        out_1d_name     = flat_const_name if need_reshape else f"{const_name}__const_{len(self.tensors)}"
        t_1d            = TensorIR(
            name            = out_1d_name,
            shape_nhwc      = (1, 1, n_elem),
            dtype           = c_dt,
            quant_scheme    = c_scheme,
            scale           = np.array(c_scale, dtype=np.float32),
            zero_point      = c_zp,
            orig_nchw_shape = orig_nchw_shape if not need_reshape else None,
            logical_shape   = (1, n_elem) if need_reshape else (logical_shape or target_nhwc),
        )
        self.tensors[out_1d_name] = t_1d
        self.layers.append(LayerIR(
            name               = f"const_load_{len(self.layers)}",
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
            self.const_tensor_cache[cache_key] = t_1d
            return t_1d

        shaped_name = f"{const_name}__const_{len(self.tensors)}"
        t_shaped    = TensorIR(
            name            = shaped_name,
            shape_nhwc      = target_nhwc,
            dtype           = c_dt,
            quant_scheme    = c_scheme,
            scale           = np.array(c_scale, dtype=np.float32),
            zero_point      = c_zp,
            orig_nchw_shape = orig_nchw_shape,
            logical_shape   = logical_shape or target_nhwc,
        )
        self.tensors[shaped_name] = t_shaped
        self.layers.append(LayerIR(
            name         = f"const_view_{len(self.layers)}",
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
        self.const_tensor_cache[cache_key] = t_shaped
        return t_shaped

    def materialize_fp_array_tensor(
        self,
        name_hint: str,
        fp_arr: np.ndarray,
        target_nhwc: tuple[int, int, int],
        logical_shape: tuple[int, ...] | None,
        orig_nchw_shape: tuple[int, int, int, int] | None,
        ref_dtype: DType,
    ) -> TensorIR:
        """Materialize a computed float64 constant array (e.g. folded BatchNorm scale/bias) into the arena."""
        n_elem = int(target_nhwc[0] * target_nhwc[1] * target_nhwc[2])
        fp_view = np.ascontiguousarray(np.broadcast_to(fp_arr.reshape(-1), (n_elem,)).reshape(target_nhwc))
        c_dt    = ref_dtype
        qmin, qmax = c_dt.qmin_qmax
        if c_dt == DType.UINT8:
            f_lo    = min(0.0, float(np.min(fp_view))) if fp_view.size else 0.0
            f_hi    = max(0.0, float(np.max(fp_view))) if fp_view.size else 0.0
            c_scale = max((f_hi - f_lo) / 255.0, 1e-6)
            c_zp    = int(np.clip(round(-f_lo / c_scale), 0, 255))
        else:
            max_abs = float(np.max(np.abs(fp_view))) if fp_view.size else 0.0
            c_scale = max(max_abs / 127.0, 1e-6)
            c_zp    = 0
        q_use    = np.clip(np.rint(fp_view / c_scale) + c_zp, qmin, qmax).astype(_np_dtype_for(c_dt))
        c_scheme = QuantScheme.PER_TENSOR_SYM if (c_dt == DType.INT8 and c_zp == 0) else QuantScheme.PER_TENSOR_AFFINE

        t_anchor = self.tensors[self.primary_in_name]
        if t_anchor.dtype not in (DType.INT8, DType.UINT8):
            for t_cand in self.tensors.values():
                if t_cand.dtype in (DType.INT8, DType.UINT8):
                    t_anchor = t_cand
                    break
        k_anchor       = t_anchor.shape_nhwc[2]
        eff_b          = (q_use.reshape(n_elem).astype(np.int32) - int(c_zp)).astype(np.int32)
        mult_1, rsh_1  = quantize_multiplier(np.ones((n_elem,), dtype=np.float64))
        qmin_c, qmax_c = c_dt.qmin_qmax

        need_reshape = target_nhwc[:2] != (1, 1)
        out_1d_name  = f"{name_hint}__const1d_{len(self.tensors)}" if need_reshape else f"{name_hint}__const_{len(self.tensors)}"
        t_1d         = TensorIR(
            name            = out_1d_name,
            shape_nhwc      = (1, 1, n_elem),
            dtype           = c_dt,
            quant_scheme    = c_scheme,
            scale           = np.array(c_scale, dtype=np.float32),
            zero_point      = c_zp,
            orig_nchw_shape = orig_nchw_shape if not need_reshape else None,
            logical_shape   = (1, n_elem) if need_reshape else (logical_shape or target_nhwc),
        )
        self.tensors[out_1d_name] = t_1d
        self.layers.append(LayerIR(
            name               = f"const_load_{len(self.layers)}",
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
            return t_1d

        shaped_name = f"{name_hint}__const_{len(self.tensors)}"
        t_shaped    = TensorIR(
            name            = shaped_name,
            shape_nhwc      = target_nhwc,
            dtype           = c_dt,
            quant_scheme    = c_scheme,
            scale           = np.array(c_scale, dtype=np.float32),
            zero_point      = c_zp,
            orig_nchw_shape = orig_nchw_shape,
            logical_shape   = logical_shape or target_nhwc,
        )
        self.tensors[shaped_name] = t_shaped
        self.layers.append(LayerIR(
            name         = f"const_view_{len(self.layers)}",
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
        return t_shaped

    def materialize_nchw_flat_for_group_gemm(self, t_src: TensorIR, k_in: int) -> TensorIR:
        """Reorder an NCHW-flattened `[1, 1, C*H*W]` activation (stored as `[H, W, C]`) to `[C, H*W]` for `GROUP_QUANT`."""
        assert t_src.orig_nchw_shape is not None
        _, orig_c, orig_h, orig_w = t_src.orig_nchw_shape
        hw_len = orig_h * orig_w
        in_sc  = float(t_src.scale.reshape(-1)[0])
        in_zp  = int(t_src.zero_point)

        v_hw_c = f"{t_src.name}__nchw_hwc_{len(self.tensors)}"
        self.tensors[v_hw_c] = TensorIR(
            name          = v_hw_c,
            shape_nhwc    = (1, hw_len, orig_c),
            dtype         = t_src.dtype,
            quant_scheme  = t_src.quant_scheme,
            scale         = t_src.scale.copy(),
            zero_point    = in_zp,
            logical_shape = (1, hw_len, orig_c),
        )
        self.layers.append(LayerIR(
            name         = f"grp_gemm_view_hwc_{len(self.layers)}",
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

        v_c_hw = f"{t_src.name}__nchw_chw_{len(self.tensors)}"
        self.tensors[v_c_hw] = TensorIR(
            name          = v_c_hw,
            shape_nhwc    = (1, orig_c, hw_len),
            dtype         = t_src.dtype,
            quant_scheme  = t_src.quant_scheme,
            scale         = t_src.scale.copy(),
            zero_point    = in_zp,
            logical_shape = (1, orig_c, hw_len),
        )
        self.layers.append(LayerIR(
            name            = f"grp_gemm_hwc_to_chw_{len(self.layers)}",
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

        v_flat      = f"{t_src.name}__nchw_flat_{len(self.tensors)}"
        t_flat_nchw = TensorIR(
            name          = v_flat,
            shape_nhwc    = (1, 1, k_in),
            dtype         = t_src.dtype,
            quant_scheme  = t_src.quant_scheme,
            scale         = t_src.scale.copy(),
            zero_point    = in_zp,
            logical_shape = (1, k_in),
        )
        self.tensors[v_flat] = t_flat_nchw
        self.layers.append(LayerIR(
            name         = f"grp_gemm_flat_chw_{len(self.layers)}",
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

    # Subgraph Bridge & Pattern Matching Helpers ---------------------------------------------------

    def canonical_val(self, tname: str) -> str:
        cur = tname
        while cur in self.producer:
            p = self.producer[cur]
            if p.op_type in ("DequantizeLinear", "QuantizeLinear", "Identity", "Dropout"):
                if cur in self.alias_to_ir:
                    return self.alias_to_ir[cur]
                cur = p.input[0]
            else:
                break
        return self.alias_to_ir.get(cur, cur)

    def strip_qdq_back(self, tname: str) -> tuple[str, list[onnx.NodeProto]]:
        cur     = tname
        bridges: list[onnx.NodeProto] = []
        while cur in self.producer and cur not in self.alias_to_ir:
            p = self.producer[cur]
            if p.op_type in ("DequantizeLinear", "QuantizeLinear", "Identity"):
                bridges.append(p)
                cur = p.input[0]
            else:
                break
        return cur, bridges

    def get_logical_consumers(self, raw_out: str) -> tuple[list[onnx.NodeProto], list[onnx.NodeProto]] | None:
        """Follow Q/DQ/Identity bridges from `raw_out` and return `(unique_compute_consumers, bridge_nodes)`."""
        if raw_out in self.graph_out_names:
            return None
        comp_list: list[onnx.NodeProto] = []
        comp_ids: set[int]              = set()
        bridges: list[onnx.NodeProto]   = []
        bridge_ids: set[int]            = set()
        stack  = [raw_out]
        seen_t: set[str] = set()
        while stack:
            t = stack.pop()
            if t in seen_t:
                continue
            seen_t.add(t)
            if t != raw_out and t in self.graph_out_names:
                return None
            for cn in self.consumers.get(t, []):
                if cn.op_type in ("QuantizeLinear", "DequantizeLinear", "Identity"):
                    if id(cn) not in bridge_ids:
                        bridge_ids.add(id(cn))
                        bridges.append(cn)
                    for o in cn.output:
                        if o:
                            if o in self.graph_out_names:
                                return None
                            stack.append(o)
                else:
                    if id(cn) not in comp_ids:
                        comp_ids.add(id(cn))
                        comp_list.append(cn)
        return comp_list, bridges

    def reduce_mean_is_last_axis(self, rm_node: onnx.NodeProto, rank: int) -> bool:
        if rm_node.op_type != "ReduceMean":
            return False
        if int(_get_attr(rm_node, "keepdims", 1)) != 1:
            return False
        if len(rm_node.input) > 1 and rm_node.input[1] and rm_node.input[1] in self.consts:
            axes_rm = [int(v) for v in self.consts[rm_node.input[1]].reshape(-1)]
        else:
            axes_attr = _get_attr(rm_node, "axes", None)
            if axes_attr is None:
                return False
            axes_rm = [int(v) for v in axes_attr]
        if len(axes_rm) != 1:
            return False
        ax = axes_rm[0] + rank if axes_rm[0] < 0 else axes_rm[0]
        return ax == (rank - 1)

    # GraphIR Finalizer ----------------------------------------------------------------------------

    def finalize_graph_ir(self) -> GraphIR:
        if len(self.graph.output) == 0:
            raise ValueError("Expected >= 1 primary graph output, got 0.")

        ir_out_names:    list[str]             = []
        onnx_out_names:  list[str]             = []
        out_onnx_shapes: list[tuple[int, ...]] = []
        out_is_floats:   list[bool]            = []
        for out_vi in self.graph.output:
            onnx_out_name = out_vi.name
            if onnx_out_name not in self.alias_to_ir:
                raise ValueError(f"Graph output '{onnx_out_name}' could not be mapped to any quantized IR tensor.")
            ir_out_name    = self.alias_to_ir[onnx_out_name]
            t_out_i        = self.tensors[ir_out_name]
            out_elem_type  = self.elem_types.get(onnx_out_name, TensorProto.FLOAT)
            out_shape_i    = self.shapes.get(onnx_out_name, (1, t_out_i.num_elements))
            ir_out_names.append(ir_out_name)
            onnx_out_names.append(onnx_out_name)
            out_onnx_shapes.append(out_shape_i)
            out_is_floats.append(out_elem_type == TensorProto.FLOAT)

        ir_out_name    = ir_out_names[0]
        t_final        = self.tensors[ir_out_name]
        out_onnx_shape = out_onnx_shapes[0]

        for in_n in self.input_names:
            t_in_i = self.tensors[in_n]
            if t_in_i.dtype == DType.INT32:
                in_aliases = {in_n}
                for ly in self.layers:
                    if ly.op_type == OpType.FLATTEN_RESHAPE and ly.inputs and ly.inputs[0] in in_aliases:
                        in_aliases.add(ly.output)
                vocab_bounds = [
                    int(ly.vocab_rows)
                    for ly in self.layers
                    if ly.op_type == OpType.GATHER and ly.vocab_rows > 0 and any(inp in in_aliases for inp in ly.inputs)
                ]
                if vocab_bounds:
                    t_in_i.scale = np.array(float(min(vocab_bounds)), dtype=np.float32)

        t_in_ir      = self.tensors[self.primary_in_name]
        in_scale_out = float(t_in_ir.scale.reshape(-1)[0])

        return GraphIR(
            name               = self.graph.name or "litenpu_model",
            tensors            = self.tensors,
            layers             = self.layers,
            input_name         = self.primary_in_name,
            output_name        = ir_out_name,
            input_nchw_shape   = self.in_onnx_shape,
            output_onnx_shape  = out_onnx_shape,
            input_scale        = in_scale_out,
            input_zp           = int(t_in_ir.zero_point),
            output_scale       = float(t_final.scale.reshape(-1)[0]),
            output_zp          = int(t_final.zero_point),
            input_dtype        = t_in_ir.dtype,
            output_dtype       = t_final.dtype,
            input_is_float     = self.input_is_float,
            output_is_float    = out_is_floats[0],
            input_names        = list(self.input_names),
            output_names       = ir_out_names,
            onnx_input_names   = list(self.input_names),
            onnx_output_names  = onnx_out_names,
            input_onnx_shapes  = list(self.input_onnx_shapes),
            output_onnx_shapes = out_onnx_shapes,
            input_is_floats    = list(self.input_is_floats),
            output_is_floats   = out_is_floats,
        )
