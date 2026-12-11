#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""ExecuTorch AOT ONNX-to-LiteNPU subgraph partitioner & `.litenpu.blob` packager."""

import struct

import onnx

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
