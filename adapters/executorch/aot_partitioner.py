#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""ExecuTorch AOT ONNX & Edge-Dialect partitioner, `.litenpu.blob` packager & `.pte` exporter."""

from __future__ import annotations

import struct
from typing import Any

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from litenpu.common import (
    HWFeature,
    HardwareConfig,
    LayerFlags,
    OpType,
)
from litenpu.compiler.frontend_onnx import _NODE_DISPATCH, _NONLINEAR_OPS
from litenpu.compiler.packer import compile_onnx_to_package

ETLT_MAGIC       = 0x544C5445  # Little-endian "ETLT"
ETLT_VERSION     = 1
ETLT_HEADER_FMT  = "<IIII"
ETLT_HEADER_SIZE = 16

_FALLBACK_POLICY_CODES: dict[str, int] = {
    "auto_cpu":  0,
    "auto":      0,
    "disabled":  1,
    "force_cpu": 2,
}

_ZERO_COST_OPS = frozenset({
    "Flatten",
    "Reshape",
    "Squeeze",
    "Unsqueeze",
    "Identity",
    "Dropout",
    "Cast",
    "QuantizeLinear",
    "DequantizeLinear",
})

_SPATIAL_POOL_OPS = frozenset({
    "MaxPool",
    "AveragePool",
    "GlobalAveragePool",
    "GlobalMaxPool",
    "QLinearAveragePool",
    "QLinearGlobalAveragePool",
})

_POINTWISE_DMA_OPS = frozenset({
    "Add",
    "Mul",
    "Sub",
    "Div",
    "QLinearAdd",
    "QLinearMul",
    "Relu",
    "Clip",
    "QLinearSigmoid",
    "QLinearLeakyRelu",
    "Concat",
    "QLinearConcat",
    "Slice",
    "Pad",
    "Resize",
    "Upsample",
    "Gather",
}) | frozenset(_NONLINEAR_OPS)

_TRANSFORMER_OPS = frozenset({
    "LayerNormalization",
    "SimplifiedLayerNormalization",
    "RMSNormalization",
    "Softmax",
    "Transpose",
})

_CPU_ONLY_OPS = frozenset({
    "ConvTranspose",
    "QLinearConvTranspose",
    "GroupNormalization",
    "InstanceNormalization",
    "ReduceMean",
    "ReduceMax",
    "ReduceMin",
    "ReduceSum",
    "Pow",
    "Where",
    "PRelu",
    "DepthToSpace",
    "SpaceToDepth",
    "ArgMax",
    "Split",
    "Expand",
    "Tile",
})

_BOUNDARY_PASS_OPS = frozenset({
    int(OpType.NOP),
    int(OpType.FLATTEN_RESHAPE),
    int(OpType.QUANTIZE_INPUT),
    int(OpType.DEQUANTIZE_OUTPUT),
})


def _get_str_attr(node: onnx.NodeProto, name: str, default: str = "") -> str:
    for attr in node.attribute:
        if attr.name == name and attr.type == onnx.AttributeProto.STRING:
            return attr.s.decode("utf-8", errors="replace").lower()
    return default


def can_partition_onnx_node(
    node: onnx.NodeProto,
    hw_config: HardwareConfig = HardwareConfig(),
    fallback_policy: str = "disabled",
) -> bool:
    """Return True if `node` can be partitioned into a LiteNPU ExecuTorch/ORT subgraph."""
    op = str(node.op_type)
    if op != "DequantizeLinear" and op not in _NODE_DISPATCH:
        return False

    pol = str(fallback_policy).strip().lower()
    if pol not in _FALLBACK_POLICY_CODES:
        raise ValueError(
            f"Unsupported fallback_policy={fallback_policy!r}; "
            "expected 'disabled', 'auto_cpu', or 'force_cpu'."
        )

    if pol != "disabled":
        return True

    feats = hw_config.features
    if op in _ZERO_COST_OPS:
        return True
    if op in _CPU_ONLY_OPS:
        return False
    if op in ("Conv", "QLinearConv", "Gemm", "MatMul", "QLinearMatMul"):
        return True
    if op == "MatMulNBits":
        return HWFeature.LOWBIT in feats
    if op in _SPATIAL_POOL_OPS:
        return HWFeature.SPATIAL2D in feats
    if op in _TRANSFORMER_OPS:
        return HWFeature.TRANSFORMER in feats
    if op in _POINTWISE_DMA_OPS:
        if op == "Resize":
            mode = _get_str_attr(node, "mode", "nearest")
            if mode != "nearest":
                return False
        if op == "Pad":
            mode = _get_str_attr(node, "mode", "constant")
            if mode != "constant":
                return False
        if op in ("Relu", "Clip"):
            # Simple ReLU/Clip can fuse into Conv/Gemm even on CORE_BASE,
            # while standalone LUT activations require POINTWISE.
            return True
        return HWFeature.POINTWISE in feats
    if op == "BatchNormalization":
        return True
    return False


def compile_subgraph_to_delegate_blob(
    onnx_model: str | onnx.ModelProto,
    hw_config: HardwareConfig = HardwareConfig(),
    fallback_policy: str = "disabled",
) -> bytes:
    """Compile an ONNX subgraph into a 16B `ETLT`-framed LiteNPU delegate payload."""
    pol_key = str(fallback_policy).strip().lower()
    if pol_key not in _FALLBACK_POLICY_CODES:
        raise ValueError(
            f"Unsupported fallback_policy={fallback_policy!r}; "
            "expected 'disabled', 'auto_cpu', or 'force_cpu'."
        )
    pol_code = _FALLBACK_POLICY_CODES[pol_key]

    compiled = compile_onnx_to_package(onnx_model, hw_config=hw_config)
    if pol_key == "disabled":
        cpu_layers = [
            (idx, OpType(d.op_type).name)
            for idx, d in enumerate(compiled.lowered.layer_descs)
            if not (d.flags & int(LayerFlags.HW_ACCELERATED))
            and int(d.op_type) not in _BOUNDARY_PASS_OPS
        ]
        if cpu_layers:
            detail = ", ".join(f"L{idx}:{name}" for idx, name in cpu_layers)
            raise ValueError(
                f"ExecuTorch AOT partitioner with fallback_policy='disabled' encountered "
                f"non-HW-accelerated layers for target {hw_config.features_expr!r}: {detail}"
            )

    req_feats = int(compiled.header.required_features) & 0xFFFF
    flags = req_feats | ((pol_code & 0xFF) << 16)
    et_hdr = struct.pack(
        ETLT_HEADER_FMT,
        ETLT_MAGIC,
        ETLT_VERSION,
        len(compiled.pkg_bytes),
        flags,
    )
    assert len(et_hdr) == ETLT_HEADER_SIZE
    return et_hdr + compiled.pkg_bytes


def unpack_delegate_blob(blob: bytes) -> tuple[int, int, bytes]:
    """Unpack a 16B `ETLT` ExecuTorch delegate blob into `(version, flags, pkg_bytes)`."""
    if len(blob) < ETLT_HEADER_SIZE:
        raise ValueError(f"ETLT delegate blob too short ({len(blob)} < {ETLT_HEADER_SIZE}).")
    magic, version, pkg_len, flags = struct.unpack(ETLT_HEADER_FMT, blob[:ETLT_HEADER_SIZE])
    if magic != ETLT_MAGIC:
        raise ValueError(f"Invalid ETLT delegate magic: 0x{magic:08x}.")
    if version != ETLT_VERSION:
        raise ValueError(f"Unsupported ETLT delegate version: {version}.")
    if len(blob) < ETLT_HEADER_SIZE + pkg_len:
        raise ValueError(
            f"Truncated ETLT delegate payload ({len(blob) - ETLT_HEADER_SIZE} < {pkg_len})."
        )
    return version, flags, blob[ETLT_HEADER_SIZE : ETLT_HEADER_SIZE + pkg_len]


# Real ExecuTorch Edge-Dialect Partitioner & BackendDetails (optional torch/executorch) ----------

try:
    import operator as _operator

    import torch
    from executorch.exir.backend.backend_details import BackendDetails, PreprocessResult
    from executorch.exir.backend.compile_spec_schema import CompileSpec
    from executorch.exir.backend.partitioner import (
        DelegationSpec,
        Partitioner,
        PartitionResult,
    )
    from executorch.exir.backend.utils import tag_constant_data
    from torch.export import ExportedProgram
    from torch.export.graph_signature import InputKind
    from torch.fx.passes.infra.partitioner import CapabilityBasedPartitioner
    from torch.fx.passes.operator_support import OperatorSupportBase

    _HAS_EXECUTORCH = True
except ImportError:
    _HAS_EXECUTORCH = False


if _HAS_EXECUTORCH:

    _LITENPU_BACKEND_ID = "LiteNPUBackend"

    _TORCH_TO_ONNX_DTYPE: dict[torch.dtype, int] = {
        torch.float32: TensorProto.FLOAT,
        torch.float16: TensorProto.FLOAT16,
        torch.bfloat16: TensorProto.BFLOAT16,
        torch.int8: TensorProto.INT8,
        torch.uint8: TensorProto.UINT8,
        torch.int16: TensorProto.INT16,
        torch.int32: TensorProto.INT32,
        torch.int64: TensorProto.INT64,
        torch.bool: TensorProto.BOOL,
    }

    _EDGE_COMPUTE_TARGETS = frozenset({
        "aten.convolution.default",
        "aten.addmm.default",
        "aten.mm.default",
        "aten.linear.default",
        "aten.bmm.default",
        "aten.relu.default",
        "aten.hardtanh.default",
        "aten.clamp.default",
        "aten.max_pool2d.default",
        "aten.max_pool2d_with_indices.default",
        "aten.avg_pool2d.default",
        "aten.adaptive_avg_pool2d.default",
        "aten.mean.dim",
        "aten.add.Tensor",
        "aten.mul.Tensor",
        "aten.sub.Tensor",
        "aten.div.Tensor",
        "aten.cat.default",
        "aten.slice_copy.Tensor",
        "aten.constant_pad_nd.default",
        "aten.upsample_nearest2d.vec",
        "aten.upsample_nearest2d.default",
        "aten.sigmoid.default",
        "aten.leaky_relu.default",
        "aten.gelu.default",
    })

    def _edge_target_name(target: Any) -> str:
        if target is _operator.getitem:
            return "operator.getitem"
        dunder_name = getattr(target, "__name__", None)
        if isinstance(dunder_name, str) and "." in dunder_name:
            if dunder_name.startswith(("aten.", "quantized_decomposed.", "executorch.")):
                return dunder_name
        name = getattr(target, "name", None)
        if callable(name):
            try:
                raw = str(name()).replace("::", ".")
                if isinstance(dunder_name, str) and "." in dunder_name:
                    overload = dunder_name.rsplit(".", 1)[-1]
                    return f"{raw}.{overload}"
                return raw
            except Exception:
                pass
        raw = str(target)
        if "::" in raw:
            raw = raw.replace("::", ".")
        return raw

    def _node_val(node: torch.fx.Node) -> Any:
        val = node.meta.get("val")
        if isinstance(val, (tuple, list)) and val:
            val = val[0]
        return val

    def _node_shape(node: torch.fx.Node) -> tuple[int, ...]:
        val = _node_val(node)
        if val is None or not hasattr(val, "shape"):
            raise ValueError(f"Missing tensor shape metadata on FX node '{node.name}'.")
        return tuple(int(d) for d in val.shape)

    def _node_onnx_dtype(node: torch.fx.Node) -> int:
        val = _node_val(node)
        if val is None or not hasattr(val, "dtype"):
            return TensorProto.FLOAT
        if val.dtype not in _TORCH_TO_ONNX_DTYPE:
            raise ValueError(f"Unsupported tensor dtype {val.dtype} on FX node '{node.name}'.")
        return _TORCH_TO_ONNX_DTYPE[val.dtype]

    def _is_const_like_node(node: torch.fx.Node, ep: ExportedProgram) -> bool:
        if node.op != "placeholder":
            return False
        for spec in ep.graph_signature.input_specs:
            if spec.arg.name == node.name:
                return spec.kind != InputKind.USER_INPUT
        return False

    def _is_weight_permute_node(node: torch.fx.Node, ep: ExportedProgram) -> bool:
        if _edge_target_name(node.target) != "aten.permute_copy.default":
            return False
        if len(node.args) < 2 or list(node.args[1]) != [1, 0]:
            return False
        src = node.args[0]
        if not isinstance(src, torch.fx.Node):
            return False
        src_t = _edge_target_name(src.target)
        return (
            _is_const_like_node(src, ep)
            or src_t in (
                "quantized_decomposed.dequantize_per_channel.default",
                "quantized_decomposed.dequantize_per_tensor.default",
            )
        )

    def _parse_compile_specs(compile_specs: list[CompileSpec]) -> tuple[HardwareConfig, str]:
        features: str = "CNN"
        fallback_policy: str = "disabled"
        onchip_kb: int = 0
        for cs in compile_specs:
            raw = cs.value.decode("utf-8", errors="replace").rstrip("\x00").strip()
            if cs.key == "features" and raw:
                features = raw
            elif cs.key == "fallback_policy" and raw:
                fallback_policy = raw
            elif cs.key == "onchip_kb" and raw:
                onchip_kb = int(raw, 0)
        hw_cfg = HardwareConfig(features=features, onchip_arena_bytes=onchip_kb * 1024)
        return hw_cfg, fallback_policy

    def _lookup_placeholder_array(ep: ExportedProgram, node: torch.fx.Node) -> np.ndarray | None:
        spec_by_arg = {s.arg.name: s for s in ep.graph_signature.input_specs}
        spec = spec_by_arg.get(node.name)
        if spec is None or spec.kind == InputKind.USER_INPUT:
            return None
        target = spec.target
        if spec.kind in (InputKind.PARAMETER, InputKind.BUFFER):
            tensor = ep.state_dict.get(target)
            if tensor is None:
                tensor = ep.constants.get(target)
        elif spec.kind == InputKind.CONSTANT_TENSOR:
            tensor = ep.constants.get(target)
        else:
            tensor = None
        if tensor is None:
            raise KeyError(f"Missing tensor '{target}' for placeholder '{node.name}' ({spec.kind}).")
        return np.ascontiguousarray(tensor.detach().cpu().numpy())

    def _pair_pad2d(val: Any) -> list[int]:
        if isinstance(val, int):
            return [int(val), int(val)]
        seq = [int(v) for v in val]
        if len(seq) == 1:
            return [seq[0], seq[0]]
        return seq[:2]

    class _LiteNPUOperatorSupport(OperatorSupportBase):
        """Edge-dialect FX operator support predicate matching LiteNPU `HWFeature`."""

        def __init__(self, ep: ExportedProgram, hw_config: HardwareConfig):
            super().__init__()
            self.ep = ep
            self.hw_config = hw_config

        def is_node_supported(self, submodules: Any, node: torch.fx.Node) -> bool:
            if node.op != "call_function":
                return False
            tname = _edge_target_name(node.target)
            feats = self.hw_config.features

            if tname == "operator.getitem":
                if len(node.args) != 2 or node.args[1] != 0:
                    return False
                parent = node.args[0]
                return isinstance(parent, torch.fx.Node) and self.is_node_supported(submodules, parent)

            if tname in (
                "quantized_decomposed.quantize_per_tensor.default",
                "quantized_decomposed.quantize_per_tensor.tensor",
                "quantized_decomposed.dequantize_per_tensor.default",
                "quantized_decomposed.dequantize_per_tensor.tensor",
                "quantized_decomposed.dequantize_per_channel.default",
            ):
                return True

            if tname == "aten.convolution.default":
                if len(node.args) >= 7 and bool(node.args[6]):
                    return False
                w_node = node.args[1]
                if isinstance(w_node, torch.fx.Node):
                    w_val = _node_val(w_node)
                    if w_val is not None and len(w_val.shape) not in (3, 4):
                        return False
                return True

            if tname in (
                "aten.addmm.default",
                "aten.mm.default",
                "aten.linear.default",
                "aten.relu.default",
                "aten.hardtanh.default",
                "aten.clamp.default",
                "aten.view_copy.default",
                "aten._unsafe_view.default",
                "aten.reshape.default",
                "aten.flatten.default",
                "aten.squeeze_copy.dims",
                "aten.squeeze_copy.default",
                "aten.unsqueeze_copy.default",
            ):
                return True

            if tname == "aten.permute_copy.default":
                if _is_weight_permute_node(node, self.ep):
                    return True
                return HWFeature.TRANSFORMER in feats

            if tname in (
                "aten.max_pool2d.default",
                "aten.max_pool2d_with_indices.default",
                "aten.avg_pool2d.default",
            ):
                if len(node.args) >= 6 and bool(node.args[5]):
                    return False
                return HWFeature.SPATIAL2D in feats

            if tname == "aten.adaptive_avg_pool2d.default":
                if HWFeature.SPATIAL2D not in feats:
                    return False
                out_sz = list(node.args[1]) if len(node.args) > 1 else [1, 1]
                return all(int(v) == 1 for v in out_sz)

            if tname == "aten.mean.dim":
                if HWFeature.SPATIAL2D not in feats:
                    return False
                if len(node.args) < 3 or not bool(node.args[2]):
                    return False
                x_val = _node_val(node.args[0]) if isinstance(node.args[0], torch.fx.Node) else None
                dims = [int(d) for d in node.args[1]] if node.args[1] is not None else []
                if x_val is None or len(x_val.shape) != 4:
                    return False
                norm_dims = sorted(d + 4 if d < 0 else d for d in dims)
                return norm_dims == [2, 3]

            if tname in (
                "aten.add.Tensor",
                "aten.mul.Tensor",
                "aten.sub.Tensor",
                "aten.div.Tensor",
                "aten.cat.default",
                "aten.slice_copy.Tensor",
                "aten.constant_pad_nd.default",
                "aten.upsample_nearest2d.vec",
                "aten.upsample_nearest2d.default",
                "aten.sigmoid.default",
                "aten.leaky_relu.default",
                "aten.gelu.default",
            ):
                return HWFeature.POINTWISE in feats

            if tname == "aten.bmm.default":
                return HWFeature.TRANSFORMER in feats

            return False

    def _edge_program_to_qdq_onnx(edge_program: ExportedProgram) -> onnx.ModelProto:
        """Translate a delegated Edge-Dialect `ExportedProgram` into an equivalent QDQ ONNX model."""
        gm = edge_program.graph_module
        const_arrays: dict[str, np.ndarray] = {}
        node_onnx_name: dict[torch.fx.Node, str] = {}
        unwrapped_permute_src: dict[torch.fx.Node, torch.fx.Node] = {}
        initializers: list[onnx.TensorProto] = []
        init_names: set[str] = set()
        onnx_nodes: list[onnx.NodeProto] = []
        value_infos: list[onnx.ValueInfoProto] = []
        graph_inputs: list[onnx.ValueInfoProto] = []
        graph_outputs: list[onnx.ValueInfoProto] = []
        counter = 0

        def _fresh_name(prefix: str) -> str:
            nonlocal counter
            counter += 1
            return f"{prefix}_{counter}"

        def _add_init(name: str, arr: np.ndarray) -> str:
            if name not in init_names:
                init_names.add(name)
                initializers.append(numpy_helper.from_array(np.ascontiguousarray(arr), name=name))
            return name

        def _add_vi(name: str, elem_type: int, shape: tuple[int, ...]) -> None:
            value_infos.append(helper.make_tensor_value_info(name, elem_type, list(shape)))

        def _tensor_ref(arg: Any, force_dtype: np.dtype | None = None) -> str:
            if isinstance(arg, torch.fx.Node):
                if arg in node_onnx_name:
                    return node_onnx_name[arg]
                if arg.name in const_arrays:
                    arr = const_arrays[arg.name]
                    if force_dtype is not None and arr.dtype != force_dtype:
                        arr = arr.astype(force_dtype)
                    init_n = _add_init(arg.name, arr)
                    node_onnx_name[arg] = init_n
                    return init_n
                raise KeyError(f"Unmapped FX node reference '{arg.name}'.")
            if isinstance(arg, (int, float)):
                dt = force_dtype or np.float32
                return _add_init(_fresh_name("scalar_const"), np.array(arg, dtype=dt))
            raise TypeError(f"Unsupported FX argument type: {type(arg).__name__}")

        def _scalar_or_array(arg: Any, np_dt: np.dtype) -> np.ndarray:
            if isinstance(arg, torch.fx.Node):
                if arg.name not in const_arrays:
                    raise ValueError(f"Expected constant FX node for qparam, got '{arg.name}'.")
                return np.ascontiguousarray(const_arrays[arg.name]).astype(np_dt)
            return np.array(arg, dtype=np_dt)

        def _torch_qdtype_to_np(dt: Any) -> np.dtype:
            if dt == torch.uint8:
                return np.uint8
            if dt == torch.int8:
                return np.int8
            if dt == torch.int32:
                return np.int32
            raise ValueError(f"Unsupported quantized dtype {dt}.")

        # Pre-resolve placeholders into user inputs vs constant arrays.
        for node in gm.graph.nodes:
            if node.op != "placeholder":
                continue
            arr = _lookup_placeholder_array(edge_program, node)
            if arr is not None:
                const_arrays[node.name] = arr
            else:
                sh = _node_shape(node)
                dt = _node_onnx_dtype(node)
                graph_inputs.append(helper.make_tensor_value_info(node.name, dt, list(sh)))
                node_onnx_name[node] = node.name

        for node in gm.graph.nodes:
            if node.op == "placeholder":
                continue
            if node.op == "output":
                out_arg = node.args[0]
                out_nodes = list(out_arg) if isinstance(out_arg, (tuple, list)) else [out_arg]
                for idx_o, onode in enumerate(out_nodes):
                    if not isinstance(onode, torch.fx.Node):
                        continue
                    oname = _tensor_ref(onode)
                    sh = _node_shape(onode)
                    dt = _node_onnx_dtype(onode)
                    graph_outputs.append(helper.make_tensor_value_info(oname, dt, list(sh)))
                continue

            if node.op != "call_function":
                raise ValueError(f"Unsupported FX node op '{node.op}' in delegated subgraph.")

            tname = _edge_target_name(node.target)
            out_name = node.name

            if tname == "operator.getitem":
                node_onnx_name[node] = _tensor_ref(node.args[0])
                continue

            if tname == "quantized_decomposed.dequantize_per_channel.default":
                w_node, sc_node, zp_node, axis, _qmin, _qmax, qdtype = node.args[:7]
                np_qdt = _torch_qdtype_to_np(qdtype)
                w_ref = _tensor_ref(w_node, force_dtype=np_qdt)
                sc_ref = _add_init(_fresh_name("w_scale"), _scalar_or_array(sc_node, np.float32))
                zp_ref = _add_init(_fresh_name("w_zp"), _scalar_or_array(zp_node, np_qdt))
                onnx_nodes.append(
                    helper.make_node(
                        "DequantizeLinear",
                        inputs=[w_ref, sc_ref, zp_ref],
                        outputs=[out_name],
                        axis=int(axis),
                        name=out_name,
                    )
                )
                _add_vi(out_name, TensorProto.FLOAT, _node_shape(node))
                node_onnx_name[node] = out_name
                continue

            if tname in (
                "quantized_decomposed.quantize_per_tensor.default",
                "quantized_decomposed.quantize_per_tensor.tensor",
            ):
                x_node, sc_arg, zp_arg, _qmin, _qmax, qdtype = node.args[:6]
                np_qdt = _torch_qdtype_to_np(qdtype)
                onnx_qdt = TensorProto.UINT8 if np_qdt == np.uint8 else TensorProto.INT8
                x_ref = _tensor_ref(x_node)
                sc_ref = _add_init(_fresh_name("act_scale"), _scalar_or_array(sc_arg, np.float32))
                zp_ref = _add_init(_fresh_name("act_zp"), _scalar_or_array(zp_arg, np_qdt))
                onnx_nodes.append(
                    helper.make_node(
                        "QuantizeLinear",
                        inputs=[x_ref, sc_ref, zp_ref],
                        outputs=[out_name],
                        name=out_name,
                    )
                )
                _add_vi(out_name, onnx_qdt, _node_shape(node))
                node_onnx_name[node] = out_name
                continue

            if tname in (
                "quantized_decomposed.dequantize_per_tensor.default",
                "quantized_decomposed.dequantize_per_tensor.tensor",
            ):
                qx_node, sc_arg, zp_arg, _qmin, _qmax, qdtype = node.args[:6]
                np_qdt = _torch_qdtype_to_np(qdtype)
                qx_ref = _tensor_ref(qx_node, force_dtype=np_qdt)
                sc_ref = _add_init(_fresh_name("dq_scale"), _scalar_or_array(sc_arg, np.float32))
                zp_ref = _add_init(_fresh_name("dq_zp"), _scalar_or_array(zp_arg, np_qdt))
                onnx_nodes.append(
                    helper.make_node(
                        "DequantizeLinear",
                        inputs=[qx_ref, sc_ref, zp_ref],
                        outputs=[out_name],
                        name=out_name,
                    )
                )
                _add_vi(out_name, TensorProto.FLOAT, _node_shape(node))
                node_onnx_name[node] = out_name
                continue

            if tname == "aten.permute_copy.default":
                src_node = node.args[0]
                perm = [int(d) for d in node.args[1]]
                if (
                    isinstance(src_node, torch.fx.Node)
                    and perm == [1, 0]
                    and _is_weight_permute_node(node, edge_program)
                    and all(
                        _edge_target_name(u.target) in ("aten.addmm.default", "aten.mm.default")
                        and len(u.args) >= 2
                        and u.args[-1] is node
                        for u in node.users
                    )
                ):
                    unwrapped_permute_src[node] = src_node
                    continue
                onnx_nodes.append(
                    helper.make_node(
                        "Transpose",
                        inputs=[_tensor_ref(src_node)],
                        outputs=[out_name],
                        perm=perm,
                        name=out_name,
                    )
                )
                _add_vi(out_name, _node_onnx_dtype(node), _node_shape(node))
                node_onnx_name[node] = out_name
                continue

            if tname == "aten.convolution.default":
                x_node, w_node, b_node = node.args[0], node.args[1], node.args[2]
                stride = list(node.args[3]) if len(node.args) > 3 else [1, 1]
                padding = list(node.args[4]) if len(node.args) > 4 else [0, 0]
                dilation = list(node.args[5]) if len(node.args) > 5 else [1, 1]
                groups = int(node.args[8]) if len(node.args) > 8 else 1
                w_sh = _node_shape(w_node)
                k_shape = list(w_sh[2:])
                if len(k_shape) == 1:
                    pads = [int(padding[0]), int(padding[0])]
                    strides = [int(stride[0])]
                    dilations = [int(dilation[0])]
                else:
                    p_pair = _pair_pad2d(padding)
                    pads = [p_pair[0], p_pair[1], p_pair[0], p_pair[1]]
                    strides = [int(v) for v in stride]
                    dilations = [int(v) for v in dilation]
                c_inputs = [_tensor_ref(x_node), _tensor_ref(w_node)]
                if b_node is not None:
                    c_inputs.append(_tensor_ref(b_node, force_dtype=np.float32))
                onnx_nodes.append(
                    helper.make_node(
                        "Conv",
                        inputs=c_inputs,
                        outputs=[out_name],
                        kernel_shape=k_shape,
                        strides=strides,
                        pads=pads,
                        dilations=dilations,
                        group=groups,
                        name=out_name,
                    )
                )
                _add_vi(out_name, TensorProto.FLOAT, _node_shape(node))
                node_onnx_name[node] = out_name
                continue

            if tname == "aten.addmm.default":
                b_node, mat1_node, mat2_node = node.args[0], node.args[1], node.args[2]
                alpha = float(node.kwargs.get("alpha", 1.0))
                beta = float(node.kwargs.get("beta", 1.0))
                if isinstance(mat2_node, torch.fx.Node) and mat2_node in unwrapped_permute_src:
                    w_ref = _tensor_ref(unwrapped_permute_src[mat2_node])
                    trans_b = 1
                else:
                    w_ref = _tensor_ref(mat2_node)
                    trans_b = 0
                b_ref = _tensor_ref(b_node, force_dtype=np.float32)
                onnx_nodes.append(
                    helper.make_node(
                        "Gemm",
                        inputs=[_tensor_ref(mat1_node), w_ref, b_ref],
                        outputs=[out_name],
                        alpha=alpha,
                        beta=beta,
                        transB=trans_b,
                        name=out_name,
                    )
                )
                _add_vi(out_name, TensorProto.FLOAT, _node_shape(node))
                node_onnx_name[node] = out_name
                continue

            if tname == "aten.mm.default":
                mat1_node, mat2_node = node.args[0], node.args[1]
                if isinstance(mat2_node, torch.fx.Node) and mat2_node in unwrapped_permute_src:
                    onnx_nodes.append(
                        helper.make_node(
                            "Gemm",
                            inputs=[_tensor_ref(mat1_node), _tensor_ref(unwrapped_permute_src[mat2_node])],
                            outputs=[out_name],
                            transB=1,
                            name=out_name,
                        )
                    )
                else:
                    onnx_nodes.append(
                        helper.make_node(
                            "MatMul",
                            inputs=[_tensor_ref(mat1_node), _tensor_ref(mat2_node)],
                            outputs=[out_name],
                            name=out_name,
                        )
                    )
                _add_vi(out_name, TensorProto.FLOAT, _node_shape(node))
                node_onnx_name[node] = out_name
                continue

            if tname == "aten.linear.default":
                x_node, w_node = node.args[0], node.args[1]
                b_node = node.args[2] if len(node.args) > 2 else None
                g_inputs = [_tensor_ref(x_node), _tensor_ref(w_node)]
                if b_node is not None:
                    g_inputs.append(_tensor_ref(b_node, force_dtype=np.float32))
                onnx_nodes.append(
                    helper.make_node(
                        "Gemm",
                        inputs=g_inputs,
                        outputs=[out_name],
                        transB=1,
                        name=out_name,
                    )
                )
                _add_vi(out_name, TensorProto.FLOAT, _node_shape(node))
                node_onnx_name[node] = out_name
                continue

            if tname == "aten.bmm.default":
                onnx_nodes.append(
                    helper.make_node(
                        "MatMul",
                        inputs=[_tensor_ref(node.args[0]), _tensor_ref(node.args[1])],
                        outputs=[out_name],
                        name=out_name,
                    )
                )
                _add_vi(out_name, TensorProto.FLOAT, _node_shape(node))
                node_onnx_name[node] = out_name
                continue

            if tname == "aten.relu.default":
                onnx_nodes.append(
                    helper.make_node("Relu", inputs=[_tensor_ref(node.args[0])], outputs=[out_name], name=out_name)
                )
                _add_vi(out_name, _node_onnx_dtype(node), _node_shape(node))
                node_onnx_name[node] = out_name
                continue

            if tname in ("aten.hardtanh.default", "aten.clamp.default"):
                cmin = float(node.args[1]) if len(node.args) > 1 and node.args[1] is not None else -3.4e38
                cmax = float(node.args[2]) if len(node.args) > 2 and node.args[2] is not None else 3.4e38
                if tname == "aten.hardtanh.default":
                    cmin = float(node.args[1]) if len(node.args) > 1 else -1.0
                    cmax = float(node.args[2]) if len(node.args) > 2 else 1.0
                min_ref = _add_init(_fresh_name("clip_min"), np.array(cmin, dtype=np.float32))
                max_ref = _add_init(_fresh_name("clip_max"), np.array(cmax, dtype=np.float32))
                onnx_nodes.append(
                    helper.make_node(
                        "Clip",
                        inputs=[_tensor_ref(node.args[0]), min_ref, max_ref],
                        outputs=[out_name],
                        name=out_name,
                    )
                )
                _add_vi(out_name, _node_onnx_dtype(node), _node_shape(node))
                node_onnx_name[node] = out_name
                continue

            if tname in ("aten.max_pool2d_with_indices.default", "aten.max_pool2d.default"):
                x_node = node.args[0]
                k_pair = _pair_pad2d(node.args[1])
                s_raw = node.args[2] if len(node.args) > 2 and node.args[2] else k_pair
                s_pair = _pair_pad2d(s_raw)
                p_pair = _pair_pad2d(node.args[3]) if len(node.args) > 3 else [0, 0]
                d_pair = _pair_pad2d(node.args[4]) if len(node.args) > 4 else [1, 1]
                onnx_nodes.append(
                    helper.make_node(
                        "MaxPool",
                        inputs=[_tensor_ref(x_node)],
                        outputs=[out_name],
                        kernel_shape=k_pair,
                        strides=s_pair,
                        pads=[p_pair[0], p_pair[1], p_pair[0], p_pair[1]],
                        dilations=d_pair,
                        ceil_mode=0,
                        name=out_name,
                    )
                )
                _add_vi(out_name, _node_onnx_dtype(node), _node_shape(node))
                node_onnx_name[node] = out_name
                continue

            if tname == "aten.avg_pool2d.default":
                x_node = node.args[0]
                k_pair = _pair_pad2d(node.args[1])
                s_raw = node.args[2] if len(node.args) > 2 and node.args[2] else k_pair
                s_pair = _pair_pad2d(s_raw)
                p_pair = _pair_pad2d(node.args[3]) if len(node.args) > 3 else [0, 0]
                count_inc = int(bool(node.args[5])) if len(node.args) > 5 else 1
                onnx_nodes.append(
                    helper.make_node(
                        "AveragePool",
                        inputs=[_tensor_ref(x_node)],
                        outputs=[out_name],
                        kernel_shape=k_pair,
                        strides=s_pair,
                        pads=[p_pair[0], p_pair[1], p_pair[0], p_pair[1]],
                        ceil_mode=0,
                        count_include_pad=count_inc,
                        name=out_name,
                    )
                )
                _add_vi(out_name, _node_onnx_dtype(node), _node_shape(node))
                node_onnx_name[node] = out_name
                continue

            if tname in ("aten.adaptive_avg_pool2d.default", "aten.mean.dim"):
                onnx_nodes.append(
                    helper.make_node(
                        "GlobalAveragePool",
                        inputs=[_tensor_ref(node.args[0])],
                        outputs=[out_name],
                        name=out_name,
                    )
                )
                _add_vi(out_name, _node_onnx_dtype(node), _node_shape(node))
                node_onnx_name[node] = out_name
                continue

            if tname in (
                "aten.view_copy.default",
                "aten._unsafe_view.default",
                "aten.reshape.default",
                "aten.flatten.default",
                "aten.squeeze_copy.dims",
                "aten.squeeze_copy.default",
                "aten.unsqueeze_copy.default",
            ):
                x_node = node.args[0]
                out_sh = _node_shape(node)
                if tname == "aten.flatten.default":
                    start_dim = int(node.args[1]) if len(node.args) > 1 else 0
                    end_dim = int(node.args[2]) if len(node.args) > 2 else -1
                    in_rk = len(_node_shape(x_node))
                    if start_dim == 1 and end_dim in (-1, in_rk - 1):
                        onnx_nodes.append(
                            helper.make_node(
                                "Flatten",
                                inputs=[_tensor_ref(x_node)],
                                outputs=[out_name],
                                axis=1,
                                name=out_name,
                            )
                        )
                        _add_vi(out_name, _node_onnx_dtype(node), out_sh)
                        node_onnx_name[node] = out_name
                        continue
                sh_ref = _add_init(_fresh_name("reshape_dims"), np.array(out_sh, dtype=np.int64))
                onnx_nodes.append(
                    helper.make_node(
                        "Reshape",
                        inputs=[_tensor_ref(x_node), sh_ref],
                        outputs=[out_name],
                        name=out_name,
                    )
                )
                _add_vi(out_name, _node_onnx_dtype(node), out_sh)
                node_onnx_name[node] = out_name
                continue

            if tname in ("aten.add.Tensor", "aten.mul.Tensor", "aten.sub.Tensor", "aten.div.Tensor"):
                op_map = {
                    "aten.add.Tensor": "Add",
                    "aten.mul.Tensor": "Mul",
                    "aten.sub.Tensor": "Sub",
                    "aten.div.Tensor": "Div",
                }
                onnx_nodes.append(
                    helper.make_node(
                        op_map[tname],
                        inputs=[_tensor_ref(node.args[0]), _tensor_ref(node.args[1])],
                        outputs=[out_name],
                        name=out_name,
                    )
                )
                _add_vi(out_name, _node_onnx_dtype(node), _node_shape(node))
                node_onnx_name[node] = out_name
                continue

            if tname == "aten.cat.default":
                tensors = [_tensor_ref(t) for t in node.args[0]]
                dim = int(node.args[1]) if len(node.args) > 1 else 0
                onnx_nodes.append(
                    helper.make_node("Concat", inputs=tensors, outputs=[out_name], axis=dim, name=out_name)
                )
                _add_vi(out_name, _node_onnx_dtype(node), _node_shape(node))
                node_onnx_name[node] = out_name
                continue

            if tname == "aten.slice_copy.Tensor":
                x_node = node.args[0]
                in_sh = _node_shape(x_node)
                dim = int(node.args[1]) if len(node.args) > 1 else 0
                if dim < 0:
                    dim += len(in_sh)
                start = int(node.args[2]) if len(node.args) > 2 and node.args[2] is not None else 0
                end = int(node.args[3]) if len(node.args) > 3 and node.args[3] is not None else in_sh[dim]
                step = int(node.args[4]) if len(node.args) > 4 and node.args[4] is not None else 1
                end = min(end, in_sh[dim])
                s_ref = _add_init(_fresh_name("sl_starts"), np.array([start], dtype=np.int64))
                e_ref = _add_init(_fresh_name("sl_ends"), np.array([end], dtype=np.int64))
                a_ref = _add_init(_fresh_name("sl_axes"), np.array([dim], dtype=np.int64))
                p_ref = _add_init(_fresh_name("sl_steps"), np.array([step], dtype=np.int64))
                onnx_nodes.append(
                    helper.make_node(
                        "Slice",
                        inputs=[_tensor_ref(x_node), s_ref, e_ref, a_ref, p_ref],
                        outputs=[out_name],
                        name=out_name,
                    )
                )
                _add_vi(out_name, _node_onnx_dtype(node), _node_shape(node))
                node_onnx_name[node] = out_name
                continue

            if tname == "aten.constant_pad_nd.default":
                x_node = node.args[0]
                in_rk = len(_node_shape(x_node))
                pad_pt = [int(v) for v in node.args[1]]
                pad_val = float(node.args[2]) if len(node.args) > 2 else 0.0
                begins = [0] * in_rk
                ends = [0] * in_rk
                for idx_p in range(len(pad_pt) // 2):
                    ax = in_rk - 1 - idx_p
                    begins[ax] = pad_pt[2 * idx_p]
                    ends[ax] = pad_pt[2 * idx_p + 1]
                pads_ref = _add_init(_fresh_name("pads"), np.array(begins + ends, dtype=np.int64))
                val_ref = _add_init(_fresh_name("pad_val"), np.array(pad_val, dtype=np.float32))
                onnx_nodes.append(
                    helper.make_node(
                        "Pad",
                        inputs=[_tensor_ref(x_node), pads_ref, val_ref],
                        outputs=[out_name],
                        mode="constant",
                        name=out_name,
                    )
                )
                _add_vi(out_name, _node_onnx_dtype(node), _node_shape(node))
                node_onnx_name[node] = out_name
                continue

            if tname in ("aten.upsample_nearest2d.vec", "aten.upsample_nearest2d.default"):
                x_node = node.args[0]
                out_sh = _node_shape(node)
                roi_ref = _add_init(_fresh_name("roi"), np.array([], dtype=np.float32))
                sc_empty = _add_init(_fresh_name("sc_empty"), np.array([], dtype=np.float32))
                sz_ref = _add_init(_fresh_name("out_sizes"), np.array(out_sh, dtype=np.int64))
                onnx_nodes.append(
                    helper.make_node(
                        "Resize",
                        inputs=[_tensor_ref(x_node), roi_ref, sc_empty, sz_ref],
                        outputs=[out_name],
                        mode="nearest",
                        name=out_name,
                    )
                )
                _add_vi(out_name, _node_onnx_dtype(node), out_sh)
                node_onnx_name[node] = out_name
                continue

            if tname == "aten.sigmoid.default":
                onnx_nodes.append(
                    helper.make_node("Sigmoid", inputs=[_tensor_ref(node.args[0])], outputs=[out_name], name=out_name)
                )
                _add_vi(out_name, _node_onnx_dtype(node), _node_shape(node))
                node_onnx_name[node] = out_name
                continue

            if tname == "aten.leaky_relu.default":
                alpha = float(node.args[1]) if len(node.args) > 1 else 0.01
                onnx_nodes.append(
                    helper.make_node(
                        "LeakyRelu",
                        inputs=[_tensor_ref(node.args[0])],
                        outputs=[out_name],
                        alpha=alpha,
                        name=out_name,
                    )
                )
                _add_vi(out_name, _node_onnx_dtype(node), _node_shape(node))
                node_onnx_name[node] = out_name
                continue

            if tname == "aten.gelu.default":
                onnx_nodes.append(
                    helper.make_node("Gelu", inputs=[_tensor_ref(node.args[0])], outputs=[out_name], name=out_name)
                )
                _add_vi(out_name, _node_onnx_dtype(node), _node_shape(node))
                node_onnx_name[node] = out_name
                continue

            raise ValueError(f"Unsupported Edge Dialect operator '{tname}' in LiteNPU delegate.")

        graph = helper.make_graph(
            onnx_nodes,
            name="litenpu_et_subgraph",
            inputs=graph_inputs,
            outputs=graph_outputs,
            initializer=initializers,
            value_info=value_infos,
        )
        return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)])

    class LiteNPUBackend(BackendDetails):
        """ExecuTorch AOT `BackendDetails` compiling Edge subgraphs into `ETLT`-framed `litenpu_pkg.bin`."""

        @classmethod
        def preprocess(
            cls,
            edge_program: ExportedProgram,
            compile_specs: list[CompileSpec],
        ) -> PreprocessResult:
            hw_cfg, fallback_policy = _parse_compile_specs(compile_specs)
            onnx_model = _edge_program_to_qdq_onnx(edge_program)
            etlt_blob = compile_subgraph_to_delegate_blob(
                onnx_model,
                hw_config=hw_cfg,
                fallback_policy=fallback_policy,
            )
            return PreprocessResult(processed_bytes=etlt_blob)

    LiteNPUBackendDetails = LiteNPUBackend

    class LiteNPUPartitioner(Partitioner):
        """ExecuTorch `Partitioner` delegating LiteNPU-supported subgraphs to `LiteNPUBackend`."""

        def __init__(
            self,
            hw_config: HardwareConfig = HardwareConfig(),
            fallback_policy: str = "disabled",
            device_uri: str | None = None,
            compile_specs: list[CompileSpec] | None = None,
        ):
            super().__init__()
            pol = str(fallback_policy).strip().lower()
            if pol not in _FALLBACK_POLICY_CODES:
                raise ValueError(
                    f"Unsupported fallback_policy={fallback_policy!r}; "
                    "expected 'disabled', 'auto_cpu', or 'force_cpu'."
                )
            self.hw_config = hw_config
            self.fallback_policy = pol
            specs: list[CompileSpec] = [
                CompileSpec("features", hw_config.features_expr.encode("utf-8")),
                CompileSpec("fallback_policy", pol.encode("utf-8")),
            ]
            onchip_kb = int(hw_config.onchip_arena_bytes // 1024)
            if onchip_kb > 0:
                specs.append(CompileSpec("onchip_kb", str(onchip_kb).encode("utf-8")))
            if device_uri:
                specs.append(CompileSpec("device_uri", str(device_uri).encode("utf-8")))
            if compile_specs:
                specs.extend(compile_specs)
            self.compile_specs = specs
            self.delegation_spec = DelegationSpec(_LITENPU_BACKEND_ID, self.compile_specs)

        def partition(self, exported_program: ExportedProgram) -> PartitionResult:
            gm = exported_program.graph_module
            support = _LiteNPUOperatorSupport(exported_program, self.hw_config)
            cap_part = CapabilityBasedPartitioner(
                gm,
                support,
                allows_single_node_partition=True,
            )
            partitions = cap_part.propose_partitions()

            partition_tags: dict[str, DelegationSpec] = {}
            tag_idx = 0
            for part in partitions:
                nodes = list(part.nodes)
                has_compute = any(
                    _edge_target_name(n.target) in _EDGE_COMPUTE_TARGETS
                    for n in nodes
                    if n.op == "call_function"
                )
                if not has_compute:
                    continue

                # Ensure QDQ-only nodes at a partition boundary don't leak half of an output pair.
                tag = f"litenpu_part_{tag_idx}"
                tag_idx += 1
                for n in nodes:
                    n.meta["delegation_tag"] = tag
                partition_tags[tag] = self.delegation_spec

            tag_constant_data(exported_program)

            return PartitionResult(
                tagged_exported_program=exported_program,
                partition_tags=partition_tags,
            )

    def export_to_litenpu_pte(
        model: torch.nn.Module,
        example_inputs: tuple[torch.Tensor, ...],
        output_path: str | None = None,
        hw_config: HardwareConfig = HardwareConfig(),
        fallback_policy: str = "disabled",
        device_uri: str | None = None,
        quantize: bool = True,
        calibration_inputs: list[tuple[torch.Tensor, ...]] | None = None,
    ) -> bytes:
        """Export a PyTorch `nn.Module` (optionally quantized via PT2E) into a LiteNPU `.pte` flatbuffer."""
        import executorch.exir as exir

        model_eval = model.eval()
        if quantize:
            from executorch.backends.xnnpack.quantizer.xnnpack_quantizer import (
                XNNPACKQuantizer,
                get_symmetric_quantization_config,
            )
            from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e, prepare_pt2e

            exported_graph = torch.export.export(model_eval, example_inputs, strict=True).module()
            quantizer = XNNPACKQuantizer()
            quantizer.set_global(get_symmetric_quantization_config(is_per_channel=True, is_qat=False))
            prepared = prepare_pt2e(exported_graph, quantizer)
            cal_set = calibration_inputs if calibration_inputs else [example_inputs]
            with torch.no_grad():
                for inp in cal_set:
                    prepared(*inp)
            quantized_mod = convert_pt2e(prepared)
            exported_prog = torch.export.export(quantized_mod, example_inputs, strict=True)
        else:
            exported_prog = torch.export.export(model_eval, example_inputs, strict=True)

        partitioner = LiteNPUPartitioner(
            hw_config=hw_config,
            fallback_policy=fallback_policy,
            device_uri=device_uri,
        )
        edge_mgr = exir.to_edge_transform_and_lower(
            exported_prog,
            partitioner=[partitioner],
        )
        et_prog = edge_mgr.to_executorch()
        pte_bytes = bytes(et_prog.buffer)
        if output_path is not None:
            with open(output_path, "wb") as f:
                f.write(pte_bytes)
        return pte_bytes
