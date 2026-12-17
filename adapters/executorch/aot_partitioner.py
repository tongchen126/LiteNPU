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
    HardwareConfig,
    LayerFlags,
    OpType,
)
from litenpu.compiler import capabilities
from litenpu.compiler.packer import compile_onnx_to_package

ETLT_MAGIC       = 0x544C5445  # Little-endian "ETLT"
ETLT_VERSION     = 1
ETLT_HEADER_FMT  = "<IIII"
ETLT_HEADER_SIZE = 16

# Compatibility re-exports derived from the single-source `compiler.capabilities` tables
# (used by profiling/analysis helpers; no local duplicate capability/fusion tables).
_FALLBACK_POLICY_CODES = capabilities.FALLBACK_POLICY_CODES
_FALLBACK_POLICY_NAMES = capabilities.FALLBACK_POLICY_NAMES
_ZERO_COST_OPS         = capabilities.ONNX_BOUNDARY_OPS
_SPATIAL_POOL_OPS      = capabilities.ONNX_SPATIAL_POOL_OPS
_POINTWISE_DMA_OPS     = capabilities.ONNX_POINTWISE_DMA_OPS
_TRANSFORMER_OPS       = capabilities.ONNX_TRANSFORMER_OPS
_CPU_ONLY_OPS          = capabilities.ONNX_CPU_ONLY_OPS
_BOUNDARY_PASS_OPS     = capabilities.BOUNDARY_PASS_LAYER_OPS


def can_partition_onnx_node(
    node: onnx.NodeProto,
    hw_config: HardwareConfig = HardwareConfig(),
    fallback_policy: str = "disabled",
    *,
    fusion_context: capabilities.OnnxFusionContext | None = None,
) -> bool:
    """Return True if `node` can be partitioned into a LiteNPU ExecuTorch/ORT subgraph."""
    decision = capabilities.onnx_node_partition_decision(
        node,
        hw_config=hw_config,
        fallback_policy=fallback_policy,
        fusion_context=fusion_context,
    )
    return bool(decision.eligible)


def compile_subgraph_to_delegate_blob(
    onnx_model: str | onnx.ModelProto,
    hw_config: HardwareConfig = HardwareConfig(),
    fallback_policy: str = "disabled",
) -> bytes:
    """Compile an ONNX subgraph into a 16B `ETLT`-framed LiteNPU delegate payload."""
    pol_key = capabilities.normalize_fallback_policy(fallback_policy)
    pol_code = capabilities.fallback_policy_code(pol_key)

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

    req_feats = int(compiled.required_features) & 0xFFFF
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

    def _is_static_int(val: Any) -> bool:
        return isinstance(val, int) and not isinstance(val, bool)

    def _is_static_num(val: Any) -> bool:
        return isinstance(val, (int, float)) and not isinstance(val, bool)

    def _safe_node_shape(node: torch.fx.Node) -> tuple[int, ...] | None:
        val = _node_val(node)
        if val is None or not hasattr(val, "shape"):
            return None
        dims: list[int] = []
        for d in val.shape:
            if not _is_static_int(d):
                try:
                    d = int(d)
                except (TypeError, ValueError):
                    return None
            dims.append(int(d))
        return tuple(dims)

    def _node_val_dtype(node: torch.fx.Node) -> Any:
        val = _node_val(node)
        return getattr(val, "dtype", None) if val is not None else None

    def _is_int_or_bool_torch_dtype(dt: Any) -> bool:
        return dt in (torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64, torch.bool)

    def _is_const_like_node(node: torch.fx.Node, ep: ExportedProgram) -> bool:
        if node.op != "placeholder":
            return False
        for spec in ep.graph_signature.input_specs:
            if spec.arg.name == node.name:
                return spec.kind != InputKind.USER_INPUT
        return False

    def _is_const_expr_fx(arg: Any, ep: ExportedProgram) -> bool:
        if _is_static_num(arg):
            return True
        if not isinstance(arg, torch.fx.Node):
            return False
        if arg.op == "placeholder":
            return _is_const_like_node(arg, ep)
        if arg.op != "call_function":
            return False
        tname = _edge_target_name(arg.target)
        if tname in (
            "quantized_decomposed.dequantize_per_channel.default",
            "quantized_decomposed.dequantize_per_tensor.default",
            "quantized_decomposed.dequantize_per_tensor.tensor",
        ):
            return len(arg.args) >= 1 and _is_const_expr_fx(arg.args[0], ep)
        if tname in (
            "aten.permute_copy.default",
            "aten.view_copy.default",
            "aten._unsafe_view.default",
            "aten.reshape.default",
            "aten.squeeze_copy.dims",
            "aten.squeeze_copy.dim",
            "aten.squeeze_copy.default",
            "aten.unsqueeze_copy.default",
        ):
            return len(arg.args) >= 1 and _is_const_expr_fx(arg.args[0], ep)
        return False

    def _is_scalar_const_arg(arg: Any, ep: ExportedProgram) -> bool:
        if _is_static_num(arg):
            return True
        if isinstance(arg, torch.fx.Node) and _is_const_expr_fx(arg, ep):
            sh = _safe_node_shape(arg)
            if sh is None:
                return False
            prod = 1
            for d in sh:
                prod *= int(d)
            return prod == 1
        return False

    def _is_weight_permute_node(node: torch.fx.Node, ep: ExportedProgram) -> bool:
        if _edge_target_name(node.target) != "aten.permute_copy.default":
            return False
        if len(node.args) < 2 or not isinstance(node.args[1], (list, tuple)):
            return False
        if not all(_is_static_int(d) for d in node.args[1]) or [int(d) for d in node.args[1]] != [1, 0]:
            return False
        src = node.args[0]
        if not isinstance(src, torch.fx.Node) or not _is_const_expr_fx(src, ep):
            return False
        if not node.users:
            return False
        for u in node.users:
            ut = _edge_target_name(u.target)
            if ut == "aten.addmm.default":
                if not (len(u.args) >= 3 and u.args[2] is node and u.args[0] is not node and u.args[1] is not node):
                    return False
            elif ut == "aten.mm.default":
                if not (len(u.args) >= 2 and u.args[1] is node and u.args[0] is not node):
                    return False
            else:
                return False
        return True

    def _is_valid_qdq_node(tname: str, node: torch.fx.Node, ep: ExportedProgram) -> bool:
        if _safe_node_shape(node) is None:
            return False
        if tname in (
            "quantized_decomposed.quantize_per_tensor.default",
            "quantized_decomposed.quantize_per_tensor.tensor",
        ):
            if len(node.args) < 6 or not isinstance(node.args[0], torch.fx.Node):
                return False
            sc_arg, zp_arg, qmin, qmax, qdtype = node.args[1:6]
            if not _is_static_int(qmin) or not _is_static_int(qmax):
                return False
            if not (_is_static_num(sc_arg) or (isinstance(sc_arg, torch.fx.Node) and _is_const_like_node(sc_arg, ep))):
                return False
            if not (_is_static_int(zp_arg) or (isinstance(zp_arg, torch.fx.Node) and _is_const_like_node(zp_arg, ep))):
                return False
            if qdtype == torch.int8:
                return int(qmin) == -128 and int(qmax) == 127
            if qdtype == torch.uint8:
                return int(qmin) == 0 and int(qmax) == 255
            return False

        if tname in (
            "quantized_decomposed.dequantize_per_tensor.default",
            "quantized_decomposed.dequantize_per_tensor.tensor",
        ):
            if len(node.args) < 6 or not isinstance(node.args[0], torch.fx.Node):
                return False
            sc_arg, zp_arg, qmin, qmax, qdtype = node.args[1:6]
            if not _is_static_int(qmin) or not _is_static_int(qmax) or int(qmin) > int(qmax):
                return False
            if not (_is_static_num(sc_arg) or (isinstance(sc_arg, torch.fx.Node) and _is_const_like_node(sc_arg, ep))):
                return False
            if not (_is_static_int(zp_arg) or (isinstance(zp_arg, torch.fx.Node) and _is_const_like_node(zp_arg, ep))):
                return False
            if qdtype == torch.int8:
                return int(qmin) >= -128 and int(qmax) <= 127
            if qdtype == torch.uint8:
                return int(qmin) >= 0 and int(qmax) <= 255
            if qdtype == torch.int32:
                return int(qmin) >= -2147483648 and int(qmax) <= 2147483647
            return False

        if tname == "quantized_decomposed.dequantize_per_channel.default":
            if len(node.args) < 7 or not isinstance(node.args[0], torch.fx.Node):
                return False
            sc_node, zp_node, axis, qmin, qmax, qdtype = node.args[1:7]
            if not _is_static_int(axis) or not _is_static_int(qmin) or not _is_static_int(qmax) or int(qmin) > int(qmax):
                return False
            if not isinstance(sc_node, torch.fx.Node) or not _is_const_like_node(sc_node, ep):
                return False
            if zp_node is not None and (not isinstance(zp_node, torch.fx.Node) or not _is_const_like_node(zp_node, ep)):
                return False
            if qdtype == torch.int8:
                return int(qmin) >= -128 and int(qmax) <= 127
            if qdtype == torch.uint8:
                return int(qmin) >= 0 and int(qmax) <= 255
            if qdtype == torch.int32:
                return int(qmin) >= -2147483648 and int(qmax) <= 2147483647
            return False

        return False

    def _parse_compile_specs(compile_specs: list[CompileSpec]) -> tuple[HardwareConfig, str]:
        defaults = HardwareConfig()
        features: str = "CNN"
        fallback_policy: str = "disabled"
        onchip_kb: int = int(defaults.onchip_arena_bytes // 1024)
        tile_m: int = defaults.tile_m
        tile_n: int = defaults.tile_n
        tile_k: int = defaults.tile_k
        simd_k: int = defaults.simd_k
        lanes_n: int = defaults.lanes_n
        dma_bus_width: int = defaults.dma_bus_width
        norm_max_row_bytes: int = defaults.norm_max_row_bytes
        resize_max_pixel_bytes: int = defaults.resize_max_pixel_bytes
        for cs in compile_specs:
            raw = cs.value.decode("utf-8", errors="replace").rstrip("\x00").strip()
            if not raw:
                continue
            if cs.key == "features":
                features = raw
            elif cs.key == "fallback_policy":
                fallback_policy = capabilities.normalize_fallback_policy(raw)
            elif cs.key == "onchip_kb":
                onchip_kb = int(raw, 0)
            elif cs.key == "tile_m":
                tile_m = int(raw, 0)
            elif cs.key == "tile_n":
                tile_n = int(raw, 0)
            elif cs.key == "tile_k":
                tile_k = int(raw, 0)
            elif cs.key == "simd_k":
                simd_k = int(raw, 0)
            elif cs.key == "lanes_n":
                lanes_n = int(raw, 0)
            elif cs.key == "dma_bus_width":
                dma_bus_width = int(raw, 0)
            elif cs.key == "norm_max_row_bytes":
                norm_max_row_bytes = int(raw, 0)
            elif cs.key == "resize_max_pixel_bytes":
                resize_max_pixel_bytes = int(raw, 0)
        hw_cfg = HardwareConfig(
            features=features,
            tile_m=tile_m,
            tile_n=tile_n,
            tile_k=tile_k,
            simd_k=simd_k,
            lanes_n=lanes_n,
            dma_bus_width=dma_bus_width,
            onchip_arena_bytes=onchip_kb * 1024,
            norm_max_row_bytes=norm_max_row_bytes,
            resize_max_pixel_bytes=resize_max_pixel_bytes,
        )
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

    _EDGE_REQUIRES_Q_SINK_OPS = frozenset({
        "aten.convolution.default",
        "aten.addmm.default",
        "aten.mm.default",
        "aten.linear.default",
        "aten.bmm.default",
        "aten.add.Tensor",
        "aten.mul.Tensor",
        "aten.sub.Tensor",
        "aten.div.Tensor",
        "aten.sigmoid.default",
        "aten.leaky_relu.default",
        "aten.gelu.default",
    })

    class _LiteNPUOperatorSupport(OperatorSupportBase):
        """Edge-dialect FX operator support predicate matching LiteNPU `HWFeature` & QDQ rules."""

        def __init__(self, ep: ExportedProgram, hw_config: HardwareConfig):
            super().__init__()
            self.ep = ep
            self.hw_config = hw_config
            self._supported_nodes = self._compute_supported_nodes()

        def _partition_eligible(
            self,
            op_name: str,
            *,
            attrs: dict[str, Any] | None = None,
            fusion_context: capabilities.OnnxFusionContext | None = None,
        ) -> bool:
            decision = capabilities.onnx_op_partition_decision(
                op_name,
                hw_config=self.hw_config,
                fallback_policy="disabled",
                attrs=attrs,
                fusion_context=fusion_context,
            )
            return bool(decision.eligible)

        def _trace_fx_producer_from(self, arg: Any) -> tuple[Any, str]:
            cur = arg
            seen: set[int] = set()
            while isinstance(cur, torch.fx.Node) and id(cur) not in seen:
                seen.add(id(cur))
                if cur.op != "call_function":
                    return None, ""
                t = _edge_target_name(cur.target)
                if t in (
                    "aten.convolution.default",
                    "aten.addmm.default",
                    "aten.mm.default",
                    "aten.linear.default",
                    "aten.bmm.default",
                ):
                    return cur, t
                if t in (
                    "quantized_decomposed.dequantize_per_tensor.default",
                    "quantized_decomposed.dequantize_per_tensor.tensor",
                    "quantized_decomposed.dequantize_per_channel.default",
                    "quantized_decomposed.quantize_per_tensor.default",
                    "quantized_decomposed.quantize_per_tensor.tensor",
                    "aten.view_copy.default",
                    "aten._unsafe_view.default",
                    "aten.reshape.default",
                    "aten.flatten.default",
                    "aten.flatten.using_ints",
                    "aten.squeeze_copy.dims",
                    "aten.squeeze_copy.dim",
                    "aten.squeeze_copy.default",
                    "aten.unsqueeze_copy.default",
                ):
                    cur = cur.args[0] if cur.args else None
                    continue
                if t == "operator.getitem" and cur.args and isinstance(cur.args[0], torch.fx.Node):
                    cur = cur.args[0]
                    continue
                return None, ""
            return None, ""

        def _fx_fusion_context(self, node: torch.fx.Node) -> capabilities.OnnxFusionContext:
            args = getattr(node, "args", ())
            prod = None
            prod_t = ""
            other = None
            candidate_args = list(args[:2]) if len(args) >= 2 else list(args[:1])
            for idx_a, a in enumerate(candidate_args):
                if isinstance(a, torch.fx.Node):
                    p, pt = self._trace_fx_producer_from(a)
                    if p is not None:
                        prod, prod_t = p, pt
                        if len(candidate_args) >= 2:
                            other = candidate_args[1 - idx_a]
                        break
            if prod is None:
                return capabilities.OnnxFusionContext()
            users = list(getattr(prod, "users", {}))
            producer_is_graph_output = any(getattr(u, "op", "") == "output" for u in users)
            producer_single_consumer = len(users) == 1 and not producer_is_graph_output
            producer_op = {
                "aten.convolution.default": "Conv",
                "aten.addmm.default": "Gemm",
                "aten.linear.default": "Gemm",
                "aten.mm.default": "MatMul",
                "aten.bmm.default": "MatMul",
            }.get(prod_t, "")
            node_users = list(getattr(node, "users", {}))
            node_is_graph_output = any(getattr(u, "op", "") == "output" for u in node_users)
            trailing_qdq = False
            if not node_is_graph_output and len(node_users) == 1:
                ut = _edge_target_name(node_users[0].target)
                trailing_qdq = ut in (
                    "quantized_decomposed.quantize_per_tensor.default",
                    "quantized_decomposed.quantize_per_tensor.tensor",
                )
            other_const = bool(other is not None and _is_const_expr_fx(other, self.ep))
            other_affine = False
            if other_const:
                if _is_scalar_const_arg(other, self.ep):
                    other_affine = True
                elif isinstance(other, torch.fx.Node):
                    o_sh = _safe_node_shape(other)
                    p_sh = _safe_node_shape(prod)
                    if o_sh is not None and p_sh is not None and len(p_sh) >= 1:
                        oc = int(p_sh[-1])
                        n_el = 1
                        for d in o_sh:
                            n_el *= int(d)
                        other_affine = n_el == oc and len(o_sh) >= 1 and int(o_sh[-1]) == oc
            return capabilities.OnnxFusionContext(
                producer_op_name=producer_op,
                producer_core_base_compute=bool(prod_t),
                producer_single_consumer=producer_single_consumer,
                producer_is_graph_output=producer_is_graph_output,
                trailing_qdq=trailing_qdq,
                other_input_is_constant=other_const,
                other_input_channel_affine=other_affine,
            )

        def _is_structurally_supported(self, node: torch.fx.Node, q_tensor_nodes: set[torch.fx.Node]) -> bool:
            if node.op != "call_function":
                return False
            tname = _edge_target_name(node.target)
            ep = self.ep

            if tname == "operator.getitem":
                if len(node.args) != 2 or node.args[1] != 0:
                    return False
                parent = node.args[0]
                return isinstance(parent, torch.fx.Node) and parent in q_tensor_nodes

            if tname in (
                "quantized_decomposed.quantize_per_tensor.default",
                "quantized_decomposed.quantize_per_tensor.tensor",
                "quantized_decomposed.dequantize_per_tensor.default",
                "quantized_decomposed.dequantize_per_tensor.tensor",
                "quantized_decomposed.dequantize_per_channel.default",
            ):
                return _is_valid_qdq_node(tname, node, ep)

            if _safe_node_shape(node) is None:
                return False

            if tname == "aten.convolution.default":
                if len(node.args) < 2:
                    return False
                if len(node.args) >= 7 and bool(node.args[6]):
                    return False
                x_node, w_node = node.args[0], node.args[1]
                b_node = node.args[2] if len(node.args) > 2 else None
                if not isinstance(x_node, torch.fx.Node) or x_node not in q_tensor_nodes or _is_const_expr_fx(x_node, ep):
                    return False
                if not isinstance(w_node, torch.fx.Node) or w_node not in q_tensor_nodes or not _is_const_expr_fx(w_node, ep):
                    return False
                if b_node is not None and not _is_const_expr_fx(b_node, ep):
                    return False
                w_sh = _safe_node_shape(w_node)
                x_sh = _safe_node_shape(x_node)
                if w_sh is None or x_sh is None or len(w_sh) not in (3, 4) or len(x_sh) != len(w_sh):
                    return False
                if len(x_sh) == 4 and x_sh[0] != 1:
                    return False
                for idx_seq in (3, 4, 5):
                    if len(node.args) > idx_seq:
                        seq = node.args[idx_seq]
                        if not isinstance(seq, (list, tuple)) or not all(_is_static_int(v) for v in seq):
                            return False
                        if idx_seq == 5 and any(int(v) < 1 or int(v) > 15 for v in seq):
                            return False
                groups_arg = node.args[8] if len(node.args) > 8 else 1
                if not _is_static_int(groups_arg) or int(groups_arg) <= 0:
                    return False
                groups = int(groups_arg)
                out_c, w_ic = int(w_sh[0]), int(w_sh[1])
                in_c = w_ic * groups
                if groups > 1 and groups == in_c and out_c == in_c:
                    if not capabilities.operator_supported(
                        OpType.DEPTHWISE_CONV2D, self.hw_config
                    ):
                        return False
                return True

            if tname == "aten.addmm.default":
                if len(node.args) < 3:
                    return False
                b_node, mat1_node, mat2_node = node.args[0], node.args[1], node.args[2]
                alpha = node.kwargs.get("alpha", 1.0)
                beta = node.kwargs.get("beta", 1.0)
                if not _is_static_num(alpha) or not _is_static_num(beta) or float(alpha) <= 0.0:
                    return False
                if not _is_const_expr_fx(b_node, ep):
                    return False
                if not isinstance(mat1_node, torch.fx.Node) or mat1_node not in q_tensor_nodes or _is_const_expr_fx(mat1_node, ep):
                    return False
                if not isinstance(mat2_node, torch.fx.Node) or mat2_node not in q_tensor_nodes:
                    return False
                # Dynamic mat2 drops bias/beta in ops_gemm_lowbit.py, so require static RHS on addmm.
                return _is_const_expr_fx(mat2_node, ep) or _is_weight_permute_node(mat2_node, ep)

            if tname == "aten.mm.default":
                if len(node.args) < 2:
                    return False
                mat1_node, mat2_node = node.args[0], node.args[1]
                if not isinstance(mat1_node, torch.fx.Node) or mat1_node not in q_tensor_nodes or _is_const_expr_fx(mat1_node, ep):
                    return False
                if not isinstance(mat2_node, torch.fx.Node) or mat2_node not in q_tensor_nodes:
                    return False
                if _is_const_expr_fx(mat2_node, ep) or _is_weight_permute_node(mat2_node, ep):
                    return True
                return capabilities.operator_supported(OpType.BATCHED_MATMUL, self.hw_config)

            if tname == "aten.linear.default":
                if len(node.args) < 2:
                    return False
                x_node, w_node = node.args[0], node.args[1]
                b_node = node.args[2] if len(node.args) > 2 else None
                if not isinstance(x_node, torch.fx.Node) or x_node not in q_tensor_nodes or _is_const_expr_fx(x_node, ep):
                    return False
                if not isinstance(w_node, torch.fx.Node) or w_node not in q_tensor_nodes or not _is_const_expr_fx(w_node, ep):
                    return False
                return b_node is None or _is_const_expr_fx(b_node, ep)

            if tname == "aten.bmm.default":
                if not capabilities.operator_supported(OpType.BATCHED_MATMUL, self.hw_config) or len(node.args) < 2:
                    return False
                return all(isinstance(a, torch.fx.Node) and a in q_tensor_nodes for a in node.args[:2])

            if tname in (
                "aten.relu.default",
                "aten.hardtanh.default",
                "aten.clamp.default",
                "aten.view_copy.default",
                "aten._unsafe_view.default",
                "aten.reshape.default",
                "aten.flatten.default",
                "aten.flatten.using_ints",
                "aten.squeeze_copy.dims",
                "aten.squeeze_copy.dim",
                "aten.squeeze_copy.default",
                "aten.unsqueeze_copy.default",
            ):
                if len(node.args) < 1 or not isinstance(node.args[0], torch.fx.Node) or node.args[0] not in q_tensor_nodes:
                    return False
                if tname in ("aten.hardtanh.default", "aten.clamp.default"):
                    for b_arg in node.args[1:3]:
                        if b_arg is not None and not _is_static_num(b_arg):
                            return False
                if tname in ("aten.relu.default", "aten.hardtanh.default", "aten.clamp.default"):
                    onnx_act = "Relu" if tname == "aten.relu.default" else "Clip"
                    if not self._partition_eligible(
                        onnx_act, fusion_context=self._fx_fusion_context(node)
                    ):
                        return False
                return True

            if tname == "aten.permute_copy.default":
                if len(node.args) < 2 or not isinstance(node.args[0], torch.fx.Node) or node.args[0] not in q_tensor_nodes:
                    return False
                if not isinstance(node.args[1], (list, tuple)) or not all(_is_static_int(d) for d in node.args[1]):
                    return False
                if _is_weight_permute_node(node, ep):
                    return True
                return self._partition_eligible("Transpose")

            if tname in ("aten.max_pool2d.default", "aten.max_pool2d_with_indices.default"):
                if not self._partition_eligible("MaxPool") or len(node.args) < 2:
                    return False
                if not isinstance(node.args[0], torch.fx.Node) or node.args[0] not in q_tensor_nodes:
                    return False
                ceil_mode = node.kwargs.get("ceil_mode", node.args[5] if len(node.args) > 5 else False)
                if bool(ceil_mode):
                    return False
                if tname == "aten.max_pool2d_with_indices.default":
                    for u in node.users:
                        if _edge_target_name(u.target) != "operator.getitem":
                            return False
                        if len(u.args) < 2 or u.args[0] is not node or u.args[1] != 0:
                            return False
                return True

            if tname == "aten.avg_pool2d.default":
                if not self._partition_eligible("AveragePool") or len(node.args) < 2:
                    return False
                if not isinstance(node.args[0], torch.fx.Node) or node.args[0] not in q_tensor_nodes:
                    return False
                ceil_mode = node.kwargs.get("ceil_mode", node.args[4] if len(node.args) > 4 else False)
                if bool(ceil_mode):
                    return False
                divisor_override = node.kwargs.get("divisor_override", node.args[6] if len(node.args) > 6 else None)
                if divisor_override is not None:
                    return False
                return True

            if tname == "aten.adaptive_avg_pool2d.default":
                if not self._partition_eligible("GlobalAveragePool") or len(node.args) < 1:
                    return False
                x_node = node.args[0]
                if not isinstance(x_node, torch.fx.Node) or x_node not in q_tensor_nodes:
                    return False
                x_sh = _safe_node_shape(x_node)
                if x_sh is None or len(x_sh) != 4 or x_sh[0] != 1:
                    return False
                raw_out_sz = node.args[1] if len(node.args) > 1 else [1, 1]
                if _is_static_int(raw_out_sz):
                    return int(raw_out_sz) == 1
                if not isinstance(raw_out_sz, (list, tuple)) or len(raw_out_sz) not in (1, 2):
                    return False
                if any(v is None or not _is_static_int(v) for v in raw_out_sz):
                    return False
                return all(int(v) == 1 for v in raw_out_sz)

            if tname == "aten.mean.dim":
                if not self._partition_eligible("GlobalAveragePool") or len(node.args) < 2:
                    return False
                if node.kwargs.get("dtype") is not None:
                    return False
                keepdim = bool(node.kwargs.get("keepdim", node.args[2] if len(node.args) > 2 else False))
                if not keepdim:
                    return False
                x_node = node.args[0]
                if not isinstance(x_node, torch.fx.Node) or x_node not in q_tensor_nodes:
                    return False
                x_sh = _safe_node_shape(x_node)
                if x_sh is None or len(x_sh) != 4 or x_sh[0] != 1:
                    return False
                dims_arg = node.args[1]
                if dims_arg is None or not isinstance(dims_arg, (list, tuple)) or not all(_is_static_int(d) for d in dims_arg):
                    return False
                norm_dims = sorted(int(d) + 4 if int(d) < 0 else int(d) for d in dims_arg)
                return norm_dims == [2, 3]

            if tname in ("aten.add.Tensor", "aten.mul.Tensor", "aten.sub.Tensor", "aten.div.Tensor"):
                onnx_elem_op = {
                    "aten.add.Tensor": "Add",
                    "aten.mul.Tensor": "Mul",
                    "aten.sub.Tensor": "Sub",
                    "aten.div.Tensor": "Div",
                }[tname]
                if len(node.args) < 2:
                    return False
                if not self._partition_eligible(
                    onnx_elem_op, fusion_context=self._fx_fusion_context(node)
                ):
                    return False
                if tname in ("aten.add.Tensor", "aten.sub.Tensor"):
                    alpha = node.kwargs.get("alpha", 1)
                    if not _is_static_num(alpha) or float(alpha) != 1.0:
                        return False
                a0, a1 = node.args[0], node.args[1]
                has_dyn_q = False
                for a in (a0, a1):
                    if isinstance(a, torch.fx.Node):
                        if a in q_tensor_nodes and not _is_const_expr_fx(a, ep):
                            has_dyn_q = True
                        elif not _is_const_expr_fx(a, ep):
                            return False
                    elif not _is_static_num(a):
                        return False
                if not has_dyn_q:
                    return False
                if tname == "aten.div.Tensor":
                    if not (_is_scalar_const_arg(a0, ep) ^ _is_scalar_const_arg(a1, ep)):
                        return False
                    if _is_static_num(a1) and float(a1) == 0.0:
                        return False
                return True

            if tname == "aten.cat.default":
                if not self._partition_eligible("Concat") or len(node.args) < 1:
                    return False
                t_seq = node.args[0]
                if not isinstance(t_seq, (list, tuple)) or not t_seq:
                    return False
                has_dyn_q = False
                for item in t_seq:
                    if not isinstance(item, torch.fx.Node):
                        return False
                    if item in q_tensor_nodes and not _is_const_expr_fx(item, ep):
                        has_dyn_q = True
                    elif not _is_const_expr_fx(item, ep):
                        return False
                return has_dyn_q

            if tname == "aten.slice_copy.Tensor":
                if not self._partition_eligible("Slice") or len(node.args) < 1:
                    return False
                x_node = node.args[0]
                if not isinstance(x_node, torch.fx.Node) or x_node not in q_tensor_nodes:
                    return False
                x_sh = _safe_node_shape(x_node)
                if x_sh is None or len(x_sh) < 2:
                    return False
                dim_raw = node.args[1] if len(node.args) > 1 else 0
                if not _is_static_int(dim_raw):
                    return False
                dim = int(dim_raw) + len(x_sh) if int(dim_raw) < 0 else int(dim_raw)
                if dim < 0 or dim >= len(x_sh):
                    return False
                start = node.args[2] if len(node.args) > 2 else None
                end = node.args[3] if len(node.args) > 3 else None
                step = node.args[4] if len(node.args) > 4 and node.args[4] is not None else 1
                if not _is_static_int(step) or int(step) != 1:
                    return False
                if (start is not None and not _is_static_int(start)) or (end is not None and not _is_static_int(end)):
                    return False
                dlen = x_sh[dim]
                st = (int(start) + dlen if int(start) < 0 else int(start)) if start is not None else 0
                en = (int(end) + dlen if int(end) < 0 else int(end)) if end is not None else dlen
                st = max(0, min(st, dlen))
                en = max(0, min(en, dlen))
                if len(x_sh) == 4 and dim == 0 and (x_sh[0] != 1 or st != 0 or en != x_sh[0]):
                    return False
                return True

            if tname == "aten.constant_pad_nd.default":
                if not self._partition_eligible("Pad", attrs={"mode": "constant"}) or len(node.args) < 2:
                    return False
                x_node = node.args[0]
                if not isinstance(x_node, torch.fx.Node) or x_node not in q_tensor_nodes:
                    return False
                x_sh = _safe_node_shape(x_node)
                if x_sh is None or len(x_sh) not in (3, 4):
                    return False
                if len(x_sh) == 4 and x_sh[0] != 1:
                    return False
                pad_arg = node.args[1]
                if not isinstance(pad_arg, (list, tuple)) or (len(pad_arg) % 2) != 0 or len(pad_arg) > 2 * len(x_sh):
                    return False
                if not all(_is_static_int(v) and 0 <= int(v) <= 255 for v in pad_arg):
                    return False
                # HW Pad requires zero channel/batch padding (`pc0 == pc1 == 0`).
                if len(x_sh) == 4 and any(int(v) != 0 for v in pad_arg[4:]):
                    return False
                if len(x_sh) == 3 and any(int(v) != 0 for v in pad_arg[2:]):
                    return False
                if len(node.args) > 2 and node.args[2] is not None and not _is_static_num(node.args[2]):
                    return False
                return True

            if tname in ("aten.upsample_nearest2d.vec", "aten.upsample_nearest2d.default"):
                if not self._partition_eligible("Resize", attrs={"mode": "nearest"}) or len(node.args) < 1:
                    return False
                x_node = node.args[0]
                if not isinstance(x_node, torch.fx.Node) or x_node not in q_tensor_nodes:
                    return False
                in_sh = _safe_node_shape(x_node)
                out_sh = _safe_node_shape(node)
                if in_sh is None or out_sh is None or len(in_sh) != 4 or len(out_sh) != 4:
                    return False
                if in_sh[0] != 1 or out_sh[0] != 1 or in_sh[1] != out_sh[1] or in_sh[2] <= 0 or in_sh[3] <= 0:
                    return False
                if out_sh[2] < in_sh[2] or out_sh[3] < in_sh[3]:
                    return False
                if (out_sh[2] % in_sh[2]) != 0 or (out_sh[3] % in_sh[3]) != 0:
                    return False
                sh, sw = out_sh[2] // in_sh[2], out_sh[3] // in_sh[3]
                if not (1 <= sh <= 15 and 1 <= sw <= 15):
                    return False
                # The converter emits `Resize(sizes=out_shape)` and drops explicit scales, so a
                # non-integer (or shape-inconsistent) scale (e.g. `scale_factor=3.2` on 3x3 -> 9x9)
                # would silently change the PyTorch nearest index mapping. Reject it from delegation.
                if tname == "aten.upsample_nearest2d.vec":
                    scales_raw = node.args[2] if len(node.args) > 2 else node.kwargs.get("scale_factors")
                    if scales_raw is None:
                        scales: list[Any] = []
                    elif isinstance(scales_raw, (list, tuple)) and len(scales_raw) == 2:
                        scales = list(scales_raw)
                    else:
                        return False
                else:
                    scales = [
                        node.args[2] if len(node.args) > 2 else node.kwargs.get("scales_h"),
                        node.args[3] if len(node.args) > 3 else node.kwargs.get("scales_w"),
                    ]
                for scale, expect in zip(scales, (sh, sw)):
                    if scale is None:
                        continue
                    if not _is_static_num(scale) or abs(float(scale) - expect) > 1e-6:
                        return False
                return True

            if tname in ("aten.sigmoid.default", "aten.leaky_relu.default", "aten.gelu.default"):
                onnx_act = {
                    "aten.sigmoid.default": "Sigmoid",
                    "aten.leaky_relu.default": "LeakyRelu",
                    "aten.gelu.default": "Gelu",
                }[tname]
                if not self._partition_eligible(onnx_act) or len(node.args) < 1:
                    return False
                x_node = node.args[0]
                if not isinstance(x_node, torch.fx.Node) or x_node not in q_tensor_nodes:
                    return False
                if tname == "aten.leaky_relu.default" and len(node.args) > 1 and not _is_static_num(node.args[1]):
                    return False
                if tname == "aten.gelu.default":
                    approx = str(node.kwargs.get("approximate", "none")).lower()
                    if approx not in ("none", "tanh"):
                        return False
                return True

            return False

        def _compute_supported_nodes(self) -> set[torch.fx.Node]:
            nodes = list(self.ep.graph_module.graph.nodes)
            q_tensor_nodes: set[torch.fx.Node] = set()
            struct_ok: set[torch.fx.Node] = set()

            for node in nodes:
                if node.op == "placeholder":
                    if _is_int_or_bool_torch_dtype(_node_val_dtype(node)):
                        q_tensor_nodes.add(node)
                    continue
                if node.op == "call_function" and self._is_structurally_supported(node, q_tensor_nodes):
                    struct_ok.add(node)
                    q_tensor_nodes.add(node)

            # Backward Q-sink pass: FP32-producing ops that require a trailing QuantizeLinear in
            # `OnnxFrontendContext.consume_output_qdq_and_activation` must reach a quantize_per_tensor node.
            q_sink_nodes: set[torch.fx.Node] = set()
            for node in reversed(nodes):
                if node not in struct_ok:
                    continue
                tname = _edge_target_name(node.target)
                if tname in (
                    "quantized_decomposed.quantize_per_tensor.default",
                    "quantized_decomposed.quantize_per_tensor.tensor",
                ) or _is_int_or_bool_torch_dtype(_node_val_dtype(node)):
                    q_sink_nodes.add(node)
                elif tname not in (
                    "quantized_decomposed.dequantize_per_tensor.default",
                    "quantized_decomposed.dequantize_per_tensor.tensor",
                    "quantized_decomposed.dequantize_per_channel.default",
                ):
                    if any(u in q_sink_nodes for u in node.users):
                        q_sink_nodes.add(node)

            supported: set[torch.fx.Node] = set()
            for node in struct_ok:
                tname = _edge_target_name(node.target)
                if (
                    tname in _EDGE_REQUIRES_Q_SINK_OPS
                    and not _is_int_or_bool_torch_dtype(_node_val_dtype(node))
                    and node not in q_sink_nodes
                ):
                    continue
                supported.add(node)
            return supported

        def is_node_supported(self, submodules: Any, node: torch.fx.Node) -> bool:
            return node in self._supported_nodes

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
                graph_in_names = {gi.name for gi in graph_inputs}
                seen_out_names: set[str] = set()
                for idx_o, onode in enumerate(out_nodes):
                    if not isinstance(onode, torch.fx.Node):
                        raise ValueError(
                            f"Unsupported non-Node graph output at index {idx_o}: {onode!r}."
                        )
                    oname = _tensor_ref(onode)
                    sh = _node_shape(onode)
                    dt = _node_onnx_dtype(onode)
                    if oname in seen_out_names or oname in graph_in_names or oname in init_names:
                        id_name = _fresh_name(f"out_ident_{idx_o}")
                        onnx_nodes.append(
                            helper.make_node("Identity", inputs=[oname], outputs=[id_name], name=id_name)
                        )
                        oname = id_name
                    seen_out_names.add(oname)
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
                scales_arr = _scalar_or_array(sc_node, np.float32)
                zp_arr = np.zeros(scales_arr.shape, dtype=np_qdt) if zp_node is None else _scalar_or_array(zp_node, np_qdt)
                sc_ref = _add_init(_fresh_name("w_scale"), scales_arr)
                zp_ref = _add_init(_fresh_name("w_zp"), zp_arr)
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
                onnx_qdt = {
                    np.uint8: TensorProto.UINT8,
                    np.int8:  TensorProto.INT8,
                    np.int32: TensorProto.INT32,
                }[np.dtype(np_qdt).type]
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
                if isinstance(src_node, torch.fx.Node) and _is_weight_permute_node(node, edge_program):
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
                count_inc = int(bool(node.kwargs.get("count_include_pad", node.args[5] if len(node.args) > 5 else True)))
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
                "aten.flatten.using_ints",
                "aten.squeeze_copy.dims",
                "aten.squeeze_copy.dim",
                "aten.squeeze_copy.default",
                "aten.unsqueeze_copy.default",
            ):
                x_node = node.args[0]
                out_sh = _node_shape(node)
                if tname in ("aten.flatten.default", "aten.flatten.using_ints"):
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
                dlen = in_sh[dim]
                start = int(node.args[2]) if len(node.args) > 2 and node.args[2] is not None else 0
                end = int(node.args[3]) if len(node.args) > 3 and node.args[3] is not None else dlen
                step = int(node.args[4]) if len(node.args) > 4 and node.args[4] is not None else 1
                if start < 0:
                    start += dlen
                if end < 0:
                    end += dlen
                start = max(0, min(start, dlen))
                end = max(0, min(end, dlen))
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
                pad_val = float(node.args[2]) if len(node.args) > 2 and node.args[2] is not None else 0.0
                begins = [0] * in_rk
                ends = [0] * in_rk
                for idx_p in range(len(pad_pt) // 2):
                    ax = in_rk - 1 - idx_p
                    begins[ax] = pad_pt[2 * idx_p]
                    ends[ax] = pad_pt[2 * idx_p + 1]
                pads_ref = _add_init(_fresh_name("pads"), np.array(begins + ends, dtype=np.int64))
                x_onnx_dt = _node_onnx_dtype(x_node)
                if x_onnx_dt == TensorProto.INT8:
                    pad_arr = np.array(int(np.clip(round(pad_val), -128, 127)), dtype=np.int8)
                elif x_onnx_dt == TensorProto.UINT8:
                    pad_arr = np.array(int(np.clip(round(pad_val), 0, 255)), dtype=np.uint8)
                elif x_onnx_dt == TensorProto.INT32:
                    pad_arr = np.array(int(np.clip(round(pad_val), -2147483648, 2147483647)), dtype=np.int32)
                else:
                    pad_arr = np.array(pad_val, dtype=np.float32)
                val_ref = _add_init(_fresh_name("pad_val"), pad_arr)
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
                sz_ref = _add_init(_fresh_name("out_sizes"), np.array(out_sh, dtype=np.int64))
                onnx_nodes.append(
                    helper.make_node(
                        "Resize",
                        inputs=[_tensor_ref(x_node), roi_ref, "", sz_ref],
                        outputs=[out_name],
                        mode="nearest",
                        coordinate_transformation_mode="asymmetric",
                        nearest_mode="floor",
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
                approx = str(node.kwargs.get("approximate", "none")).lower()
                onnx_nodes.append(
                    helper.make_node(
                        "Gelu",
                        inputs=[_tensor_ref(node.args[0])],
                        outputs=[out_name],
                        approximate=approx,
                        name=out_name,
                    )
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
            pol = capabilities.normalize_fallback_policy(fallback_policy)
            self.hw_config = hw_config
            self.fallback_policy = pol
            self.last_partition_diagnostics: list[dict[str, Any]] = []
            specs: list[CompileSpec] = [
                CompileSpec("features", hw_config.features_expr.encode("utf-8")),
                CompileSpec("fallback_policy", pol.encode("utf-8")),
                CompileSpec("tile_m", str(int(hw_config.tile_m)).encode("utf-8")),
                CompileSpec("tile_n", str(int(hw_config.tile_n)).encode("utf-8")),
                CompileSpec("tile_k", str(int(hw_config.tile_k)).encode("utf-8")),
                CompileSpec("simd_k", str(int(hw_config.simd_k)).encode("utf-8")),
                CompileSpec("lanes_n", str(int(hw_config.lanes_n)).encode("utf-8")),
                CompileSpec("dma_bus_width", str(int(hw_config.dma_bus_width)).encode("utf-8")),
                CompileSpec("norm_max_row_bytes", str(int(hw_config.norm_max_row_bytes)).encode("utf-8")),
                CompileSpec("resize_max_pixel_bytes", str(int(hw_config.resize_max_pixel_bytes)).encode("utf-8")),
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
            diagnostics: list[dict[str, Any]] = []
            tag_idx = 0
            delegated_nodes: set[Any] = set()
            for part in partitions:
                nodes = list(part.nodes)
                has_compute = any(
                    _edge_target_name(n.target) in _EDGE_COMPUTE_TARGETS
                    for n in nodes
                    if n.op == "call_function"
                )
                if not has_compute:
                    diagnostics.append({
                        "event": "partition_skipped",
                        "reason_code": "glue_only_partition",
                        "policy": self.fallback_policy,
                        "nodes": [str(n.name) for n in nodes],
                    })
                    continue

                # Ensure QDQ-only nodes at a partition boundary don't leak half of an output pair.
                tag = f"litenpu_part_{tag_idx}"
                tag_idx += 1
                for n in nodes:
                    n.meta["delegation_tag"] = tag
                    delegated_nodes.add(n)
                partition_tags[tag] = self.delegation_spec

            for n in gm.graph.nodes:
                if n.op != "call_function":
                    continue
                if n in delegated_nodes:
                    continue
                if not support.is_node_supported({}, n):
                    tname = _edge_target_name(n.target)
                    if tname.startswith("quantized_decomposed.") or tname == "operator.getitem":
                        reason = "qdq_boundary_or_getitem"
                    elif tname in _EDGE_COMPUTE_TARGETS:
                        reason = "capability_or_structure_rejected"
                    else:
                        reason = "unsupported_op"
                    diagnostics.append({
                        "event": "node_left_cpu",
                        "policy": self.fallback_policy,
                        "node": str(n.name),
                        "target": tname,
                        "reason_code": reason,
                    })
            if not partition_tags:
                diagnostics.append({
                    "event": "policy_result",
                    "policy": self.fallback_policy,
                    "reason_code": "no_eligible_partition",
                    "partition_count": 0,
                })
            self.last_partition_diagnostics = diagnostics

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

        # Registers the `quantized_decomposed::{quantize,dequantize}_per_tensor` out variants that
        # `to_executorch()` needs for Q/DQ pairs left on CPU between delegated partitions.
        try:
            import executorch.kernels.quantized  # noqa: F401
        except ImportError:
            pass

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
