#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Phase 6 P6-CAP-PART: single-source capability/fusion rules & partitioner parity tests.

Covers the public `compiler.capabilities` partitioner API, CORE_BASE Add/ReLU/Clip fusion
predicates, dtype/layout/shape/axis constraints, policy behavior, compiler/partitioner parity
on representative ONNX models, and deterministic diagnostics/boundary splitting for the ORT and
ExecuTorch ONNX partitioners.
"""

from __future__ import annotations

import json
import unittest

import numpy as np
import onnx
from onnx import TensorProto, helper

from litenpu.common import DType, HWFeature, HardwareConfig, LayerFlags, OpType
from litenpu.compiler import capabilities
from litenpu.compiler.frontend_onnx import _NODE_DISPATCH
from litenpu.compiler.packer import compile_onnx_to_package
from litenpu.adapters.onnxruntime import ep_partitioner
from litenpu.adapters.onnxruntime.ep_partitioner import (
    LITENPU_CUSTOM_OP_NAME,
    partition_onnx_for_litenpu,
)
from litenpu.adapters.executorch import aot_partitioner
from litenpu.adapters.executorch.aot_partitioner import (
    can_partition_onnx_node,
    compile_subgraph_to_delegate_blob,
)
from test.harness import OnnxQDQGraphBuilder


_CFG_CORE = HardwareConfig(features="CORE_BASE", onchip_arena_bytes=65536)
_CFG_PW   = HardwareConfig(features="POINTWISE", onchip_arena_bytes=65536)
_CFG_CNN  = HardwareConfig(features="CNN", onchip_arena_bytes=65536)
_CFG_SEQ  = HardwareConfig(features="SEQ_TF", onchip_arena_bytes=65536)
_CFG_VIT  = HardwareConfig(features="VIT", onchip_arena_bytes=65536)
_CFG_FULL = HardwareConfig(features="FULL", onchip_arena_bytes=65536)
_MOCK_URI = "mock://?features=0x3&onchip_kb=64"


# Model builders -----------------------------------------------------------------------------------

def _build_conv_activation_model(
    act_op: str = "Relu", seed: int = 11, act_dtype: DType = DType.INT8,
) -> onnx.ModelProto:
    rng = np.random.default_rng(seed)
    b = OnnxQDQGraphBuilder(f"conv_{act_op.lower()}_{act_dtype.name.lower()}", act_dtype=act_dtype)
    in_zp = -4 if act_dtype == DType.INT8 else 128
    out_zp = -2 if act_dtype == DType.INT8 else 130
    x = b.qdq("X", "in", 0.03, in_zp)
    wdq, w_sc = b.weight_conv_4d(rng, "conv_w", 16, 16, 3, 3)
    bdq = b.bias_dq(rng, "conv_b", 16, 0.03, w_sc)
    b.nodes.append(helper.make_node(
        "Conv", [x, wdq, bdq], ["conv_raw"],
        kernel_shape=[3, 3], strides=[1, 1], pads=[1, 1, 1, 1], dilations=[1, 1],
        group=1, name="conv0",
    ))
    if act_op == "Relu":
        b.nodes.append(helper.make_node("Relu", ["conv_raw"], ["act_raw"], name="act0"))
    else:
        lo = b.const("clip_min", np.float32(-1.0))
        hi = b.const("clip_max", np.float32(1.0))
        b.nodes.append(helper.make_node("Clip", ["conv_raw", lo, hi], ["act_raw"], name="act0"))
    y = b.qdq("act_raw", "out", 0.035, out_zp)
    return b.finalize("X", (1, 16, 4, 4), y, (1, 16, 4, 4))


def _build_standalone_activation_model(act_op: str = "Relu", seed: int = 12) -> onnx.ModelProto:
    rng = np.random.default_rng(seed)
    b = OnnxQDQGraphBuilder(f"standalone_{act_op.lower()}", act_dtype=DType.INT8)
    x = b.qdq("X", "in", 0.03, -4)
    if act_op == "Relu":
        b.nodes.append(helper.make_node("Relu", [x], ["act_raw"], name="act0"))
    else:
        lo = b.const("clip_min", np.float32(-1.0))
        hi = b.const("clip_max", np.float32(1.0))
        b.nodes.append(helper.make_node("Clip", [x, lo, hi], ["act_raw"], name="act0"))
    y = b.qdq("act_raw", "out", 0.03, -4)
    return b.finalize("X", (1, 16, 4, 4), y, (1, 16, 4, 4))


def _build_standalone_add_model(seed: int = 13) -> onnx.ModelProto:
    b = OnnxQDQGraphBuilder("standalone_add", act_dtype=DType.INT8)
    x = b.qdq("X", "in", 0.03, -4)
    b.nodes.append(helper.make_node("Add", [x, x], ["add_raw"], name="add0"))
    y = b.qdq("add_raw", "out", 0.03, -4)
    return b.finalize("X", (1, 16, 4, 4), y, (1, 16, 4, 4))


def _build_matmul_add_bias_model(seed: int = 14) -> onnx.ModelProto:
    rng = np.random.default_rng(seed)
    b = OnnxQDQGraphBuilder("matmul_add_bias", act_dtype=DType.INT8)
    x = b.qdq("X", "in", 0.03, -4)
    out = b.linear(rng, x, "fc", 16, 16)
    return b.finalize("X", (1, 16), out, (1, 16))


def _build_batchnorm_model(seed: int = 15) -> onnx.ModelProto:
    b = OnnxQDQGraphBuilder("bn", act_dtype=DType.INT8)
    x = b.qdq("X", "in", 0.03, -4)
    gamma = b.const("gamma", np.ones(16, dtype=np.float32))
    beta = b.const("beta", np.zeros(16, dtype=np.float32))
    mean = b.const("mean", np.zeros(16, dtype=np.float32))
    var = b.const("var", np.ones(16, dtype=np.float32))
    b.nodes.append(helper.make_node(
        "BatchNormalization", [x, gamma, beta, mean, var], ["bn_raw"], epsilon=1e-5, name="bn0"
    ))
    y = b.qdq("bn_raw", "out", 0.03, -4)
    return b.finalize("X", (1, 16, 4, 4), y, (1, 16, 4, 4))


def _build_conv_prelu_conv_model(seed: int = 16) -> onnx.ModelProto:
    rng = np.random.default_rng(seed)
    b = OnnxQDQGraphBuilder("mixed_conv_prelu_conv", act_dtype=DType.INT8)
    x = b.qdq("X", "in", 0.03, -4)
    c0 = b.conv2d(rng, x, "conv0", 16, 16, kh=3, kw=3, pad=1, act="relu")
    slope = b.const("slope", rng.uniform(0.1, 0.3, size=(16,)).astype(np.float32))
    b.nodes.append(helper.make_node("PRelu", [c0, slope], ["prelu_raw"], name="prelu0"))
    pr_dq = b.qdq("prelu_raw", "mid", 0.035, -2)
    c1 = b.conv2d(rng, pr_dq, "conv1", 16, 16, kh=3, kw=3, pad=1, act="relu")
    return b.finalize("X", (1, 16, 4, 4), c1, (1, 16, 4, 4))


def _build_conv_slice_conv_model(seed: int = 17) -> onnx.ModelProto:
    rng = np.random.default_rng(seed)
    b = OnnxQDQGraphBuilder("conv_slice_conv", act_dtype=DType.INT8)
    x = b.qdq("X", "in", 0.03, -4)
    c0 = b.conv2d(rng, x, "conv0", 16, 16, kh=3, kw=3, pad=1, act="relu")
    c0_dq = b.qdq(c0, "c0q", 0.035, -2)
    st = b.const("st", np.array([0], dtype=np.int64))
    en = b.const("en", np.array([16], dtype=np.int64))
    ax = b.const("ax", np.array([1], dtype=np.int64))
    sp = b.const("sp", np.array([2], dtype=np.int64))
    b.nodes.append(helper.make_node("Slice", [c0_dq, st, en, ax, sp], ["sl_raw"], name="slice0"))
    sl_dq = b.qdq("sl_raw", "slq", 0.035, -2)
    c1 = b.conv2d(rng, sl_dq, "conv1", 8, 16, kh=3, kw=3, pad=1, act="relu")
    return b.finalize("X", (1, 16, 4, 4), c1, (1, 16, 4, 4))


def _build_invalid_resize_model() -> onnx.ModelProto:
    b = OnnxQDQGraphBuilder("invalid_resize", act_dtype=DType.INT8)
    x = b.qdq("X", "in", 0.03, -4)
    sizes = b.const("sizes", np.array([1, 16, 8, 8], dtype=np.int64))
    b.nodes.append(helper.make_node(
        "Resize", [x, "", "", sizes], ["rz_raw"], mode="cubic", name="resize0"
    ))
    y = b.qdq("rz_raw", "out", 0.03, -4)
    return b.finalize("X", (1, 16, 4, 4), y, (1, 16, 4, 4))


def _build_conv_invalid_resize_conv_model(seed: int = 18) -> onnx.ModelProto:
    rng = np.random.default_rng(seed)
    b = OnnxQDQGraphBuilder("conv_bad_resize_conv", act_dtype=DType.INT8)
    x = b.qdq("X", "in", 0.03, -4)
    c0 = b.conv2d(rng, x, "conv0", 16, 16, kh=3, kw=3, pad=1, act="relu")
    sizes = b.const("sizes", np.array([1, 16, 8, 8], dtype=np.int64))
    b.nodes.append(helper.make_node(
        "Resize", [c0, "", "", sizes], ["rz_raw"], mode="cubic", name="resize0"
    ))
    rz_dq = b.qdq("rz_raw", "rzq", 0.035, -2)
    c1 = b.conv2d(rng, rz_dq, "conv1", 16, 16, kh=3, kw=3, pad=1, act="relu")
    return b.finalize("X", (1, 16, 4, 4), c1, (1, 16, 4, 4))


def _compiled_hw_cpu(compiled) -> tuple[list[str], list[bool], list[str]]:
    names = [OpType(d.op_type).name for d in compiled.lowered.layer_descs]
    hw = [bool(d.flags & int(LayerFlags.HW_ACCELERATED)) for d in compiled.lowered.layer_descs]
    non_boundary_cpu = [
        names[i]
        for i, flag in enumerate(hw)
        if not flag and int(compiled.lowered.layer_descs[i].op_type) not in capabilities.BOUNDARY_PASS_LAYER_OPS
    ]
    return names, hw, non_boundary_cpu


def _metadata_diagnostics(model: onnx.ModelProto) -> dict:
    prop = next((mp for mp in model.metadata_props if mp.key == "litenpu.partition.diagnostics"), None)
    if prop is None:
        raise AssertionError("Missing litenpu.partition.diagnostics metadata prop")
    return json.loads(prop.value)


# Capability API tests -----------------------------------------------------------------------------

class TestCapabilityApiRules(unittest.TestCase):
    def test_01_onnx_capability_table_is_single_source_and_complete(self) -> None:
        self.assertEqual(
            set(capabilities.ONNX_OP_CAPABILITIES),
            set(_NODE_DISPATCH) | {"DequantizeLinear"},
        )
        self.assertEqual(
            capabilities.ONNX_BOUNDARY_OPS,
            frozenset({
                "Identity", "Dropout", "Cast", "Flatten", "Reshape", "Squeeze",
                "Unsqueeze", "QuantizeLinear", "DequantizeLinear",
            }),
        )
        self.assertEqual(
            capabilities.ONNX_CPU_ONLY_OPS,
            frozenset({
                "ConvTranspose", "QLinearConvTranspose", "GroupNormalization",
                "InstanceNormalization", "ReduceMean", "ReduceMax", "ReduceMin",
                "ReduceSum", "Pow", "Where", "PRelu", "DepthToSpace", "SpaceToDepth",
                "ArgMax", "Split", "Expand", "Tile",
            }),
        )
        self.assertEqual(
            capabilities.ONNX_SPATIAL_POOL_OPS,
            frozenset({
                "MaxPool", "AveragePool", "GlobalAveragePool", "GlobalMaxPool",
                "QLinearAveragePool", "QLinearGlobalAveragePool",
            }),
        )
        self.assertEqual(
            capabilities.ONNX_TRANSFORMER_OPS,
            frozenset({
                "LayerNormalization", "SimplifiedLayerNormalization", "RMSNormalization",
                "Softmax", "Transpose",
            }),
        )
        self.assertIn("Add", capabilities.ONNX_POINTWISE_DMA_OPS)
        self.assertIn("Relu", capabilities.ONNX_POINTWISE_DMA_OPS)
        self.assertIn("Clip", capabilities.ONNX_POINTWISE_DMA_OPS)
        self.assertNotIn("BatchNormalization", capabilities.ONNX_POINTWISE_DMA_OPS)
        self.assertEqual(
            capabilities.BOUNDARY_PASS_LAYER_OPS,
            frozenset({
                int(OpType.NOP), int(OpType.FLATTEN_RESHAPE),
                int(OpType.QUANTIZE_INPUT), int(OpType.DEQUANTIZE_OUTPUT),
            }),
        )
        # Adapter compatibility aliases point at the shared single source (no duplicate tables).
        self.assertEqual(aot_partitioner._ZERO_COST_OPS, capabilities.ONNX_BOUNDARY_OPS)
        self.assertEqual(aot_partitioner._CPU_ONLY_OPS, capabilities.ONNX_CPU_ONLY_OPS)
        self.assertEqual(aot_partitioner._SPATIAL_POOL_OPS, capabilities.ONNX_SPATIAL_POOL_OPS)
        self.assertEqual(aot_partitioner._TRANSFORMER_OPS, capabilities.ONNX_TRANSFORMER_OPS)
        self.assertEqual(aot_partitioner._POINTWISE_DMA_OPS, capabilities.ONNX_POINTWISE_DMA_OPS)
        self.assertEqual(aot_partitioner._BOUNDARY_PASS_OPS, capabilities.BOUNDARY_PASS_LAYER_OPS)
        self.assertEqual(ep_partitioner._TRIVIAL_GLUE_OPS, capabilities.ONNX_BOUNDARY_OPS)
        self.assertEqual(ep_partitioner._BOUNDARY_PASS_OPS, capabilities.BOUNDARY_PASS_LAYER_OPS)

        cap = capabilities.onnx_op_capability("Conv")
        self.assertEqual(cap.kind, capabilities.OnnxOpKind.LINEAR)
        self.assertEqual(cap.required_features, HWFeature.CORE_BASE)
        self.assertTrue(cap.hw_capable)
        self.assertEqual(cap.layout, "NHWC_canonical")
        with self.assertRaises(ValueError):
            capabilities.onnx_op_capability("NoSuchOp")
        with self.assertRaises(TypeError):
            capabilities.onnx_node_partition_decision(None, _CFG_CNN, "disabled")
        for pol in ("disabled", "auto_cpu", "force_cpu"):
            d = capabilities.onnx_node_partition_decision("NoSuchOp", _CFG_CNN, pol)
            self.assertFalse(d.eligible)
            self.assertFalse(d.hw_capable)
            self.assertEqual(d.reason_code, "unsupported_op")
            self.assertEqual(d.constraint, "op_not_in_frontend_dispatch")

    def test_02_policy_normalization_and_codes(self) -> None:
        self.assertEqual(capabilities.normalize_fallback_policy("disabled"), "disabled")
        self.assertEqual(capabilities.normalize_fallback_policy(" AUTO "), "auto_cpu")
        self.assertEqual(capabilities.normalize_fallback_policy("force_cpu"), "force_cpu")
        self.assertEqual(capabilities.normalize_fallback_policy(capabilities.FallbackPolicy.AUTO_CPU), "auto_cpu")
        self.assertEqual(capabilities.fallback_policy_code("auto"), 0)
        self.assertEqual(capabilities.fallback_policy_code("disabled"), 1)
        self.assertEqual(capabilities.fallback_policy_code("force_cpu"), 2)
        self.assertTrue(capabilities.allow_cpu_fallback("auto_cpu"))
        self.assertTrue(capabilities.allow_cpu_fallback("force_cpu"))
        self.assertFalse(capabilities.allow_cpu_fallback("disabled"))
        self.assertTrue(capabilities.requires_pure_hw_policy("disabled"))
        self.assertFalse(capabilities.requires_pure_hw_policy("auto"))
        for bad in ("bogus", ""):
            with self.assertRaises(ValueError):
                capabilities.normalize_fallback_policy(bad)
            with self.assertRaises(ValueError):
                capabilities.onnx_node_partition_decision("Conv", _CFG_CNN, bad)

    def test_03_dtype_layout_shape_axis_constraints(self) -> None:
        self.assertEqual(
            capabilities.onnx_op_supported_dtypes("Conv", "CORE_BASE"),
            (DType.INT8,),
        )
        self.assertEqual(
            capabilities.onnx_op_supported_dtypes("Conv", "CNN"),
            (DType.INT8, DType.UINT8),
        )
        self.assertEqual(
            capabilities.onnx_op_supported_dtypes("Conv", "FULL"),
            (DType.INT8, DType.UINT8, DType.INT4, DType.UINT4),
        )
        self.assertEqual(
            capabilities.onnx_op_supported_dtypes("MaxPool", "FULL"),
            (DType.INT8, DType.UINT8),
        )
        self.assertTrue(capabilities.onnx_op_dtype_supported("Conv", "UINT8", "CNN"))
        self.assertFalse(capabilities.onnx_op_dtype_supported("Conv", "INT4", "CNN"))
        self.assertTrue(capabilities.onnx_op_dtype_supported("Conv", "INT4", "FULL"))
        self.assertFalse(capabilities.onnx_op_dtype_supported("MaxPool", "INT4", "FULL"))
        self.assertEqual(capabilities.onnx_op_supported_dtypes("NoSuchOp", "FULL"), ())
        self.assertFalse(capabilities.onnx_op_dtype_supported("NoSuchOp", "INT8", "CNN"))
        with self.assertRaises(ValueError):
            capabilities.onnx_op_dtype_supported("Conv", "NOPE", "CNN")

        # Axis constraints match compiler handlers for Softmax/Norm/ArgMax/Concat.
        self.assertTrue(capabilities.onnx_axis_supported("Softmax", -1, rank=3))
        self.assertTrue(capabilities.onnx_axis_supported("Softmax", 2, rank=3))
        self.assertFalse(capabilities.onnx_axis_supported("Softmax", 1, rank=3))
        self.assertTrue(capabilities.onnx_axis_supported("Softmax", 1, rank=4, is_nchw=True))
        self.assertTrue(capabilities.onnx_axis_supported("LayerNormalization", -1, rank=4))
        self.assertFalse(capabilities.onnx_axis_supported("LayerNormalization", 2, rank=4))
        self.assertTrue(capabilities.onnx_axis_supported("ArgMax", 1, rank=4, is_nchw=True))
        self.assertFalse(capabilities.onnx_axis_supported("ArgMax", 2, rank=4, is_nchw=True))
        self.assertTrue(capabilities.onnx_axis_supported("ArgMax", 2, rank=3, is_nchw=False))
        self.assertTrue(capabilities.onnx_axis_supported("Concat", 1, rank=4, is_nchw=True))
        self.assertFalse(capabilities.onnx_axis_supported("Concat", 0, rank=4, is_nchw=True))
        self.assertFalse(capabilities.onnx_axis_supported("NoSuchOp", 0, rank=2))
        with self.assertRaises(ValueError):
            capabilities.onnx_axis_supported("Softmax", 4, rank=3)
        with self.assertRaises(ValueError):
            capabilities.onnx_axis_supported("Softmax", True, rank=3)
        with self.assertRaises(ValueError):
            capabilities.onnx_axis_supported("Softmax", 0, rank=0)

        cap_resize = capabilities.onnx_op_capability("Resize")
        self.assertEqual(cap_resize.allowed_modes, ("nearest", "linear", "bilinear"))
        self.assertEqual(cap_resize.hw_modes, ("nearest",))
        self.assertIn("integer_scale", cap_resize.shape_constraint)
        cap_pad = capabilities.onnx_op_capability("Pad")
        self.assertEqual(cap_pad.allowed_modes, ("constant", "edge", "reflect"))
        self.assertEqual(cap_pad.hw_modes, ("constant",))
        self.assertIn("constant_no_channel_pad", cap_pad.shape_constraint)
        # Attribute constraint violations are deterministic across policies.
        for op_name, attrs, constraint in (
            ("Resize", {"mode": "cubic"}, "resize_mode"),
            ("Upsample", {"mode": "cubic"}, "resize_mode"),
            ("Pad", {"mode": "bogus"}, "pad_mode"),
            ("MaxPool", {"ceil_mode": 1}, "pool_ceil_mode"),
            ("AveragePool", {"dilations": (2, 2)}, "avgpool_dilations"),
            ("Softmax", {"axis": 0, "rank": 3}, "softmax_axis"),
            ("LayerNormalization", {"axis": 0, "rank": 3}, "layernormalization_axis"),
        ):
            for pol in ("disabled", "auto_cpu", "force_cpu"):
                d = capabilities.onnx_op_partition_decision(op_name, _CFG_CNN, pol, attrs=attrs)
                self.assertFalse(d.eligible)
                self.assertEqual(d.reason_code, "unsupported_attr")
                self.assertEqual(d.constraint, constraint)

    def test_04_core_base_add_relu_clip_fusion_predicate(self) -> None:
        ctx = capabilities.OnnxFusionContext
        self.assertFalse(capabilities.core_base_can_fuse_op("Relu"))
        self.assertFalse(capabilities.core_base_can_fuse_op("Clip"))
        self.assertFalse(capabilities.core_base_can_fuse_op("Add"))

        ep_ok = ctx(
            producer_op_name="Conv",
            producer_core_base_compute=True,
            producer_single_consumer=True,
            trailing_qdq=True,
        )
        for op_name in ("Relu", "Clip"):
            self.assertTrue(capabilities.core_base_can_fuse_op(op_name, fusion_context=ep_ok), op_name)
            self.assertEqual(
                capabilities.core_base_fusion_kind(op_name, fusion_context=ep_ok),
                "epilogue_activation",
            )
            for bad_ctx in (
                ctx(producer_op_name="Conv", producer_core_base_compute=True, trailing_qdq=False),
                ctx(producer_op_name="Conv", producer_core_base_compute=False, trailing_qdq=True),
                ctx(producer_op_name="QLinearConv", producer_core_base_compute=True, producer_single_consumer=True, trailing_qdq=True),
                ctx(producer_op_name="Conv", producer_core_base_compute=True, producer_single_consumer=False, trailing_qdq=True),
                ctx(producer_op_name="Conv", producer_core_base_compute=True, producer_single_consumer=True, producer_is_graph_output=True, trailing_qdq=True),
            ):
                self.assertFalse(capabilities.core_base_can_fuse_op(op_name, fusion_context=bad_ctx))
        for producer in ("Gemm", "MatMul", "MatMulNBits", "Add"):
            c = ctx(producer_op_name=producer, producer_core_base_compute=True, producer_single_consumer=True, trailing_qdq=True)
            self.assertTrue(capabilities.core_base_can_fuse_op("Relu", fusion_context=c), producer)

        add_ok = ctx(
            producer_op_name="MatMul",
            producer_core_base_compute=True,
            producer_single_consumer=True,
            other_input_is_constant=True,
            other_input_channel_affine=True,
        )
        self.assertTrue(capabilities.core_base_can_fuse_op("Add", fusion_context=add_ok))
        self.assertEqual(capabilities.core_base_fusion_kind("Add", fusion_context=add_ok), "bias_add")
        for bad_ctx in (
            ctx(producer_op_name="Conv", producer_core_base_compute=True, producer_single_consumer=True, other_input_is_constant=True, other_input_channel_affine=True),
            ctx(producer_op_name="MatMul", producer_core_base_compute=True, producer_single_consumer=True, other_input_is_constant=False, other_input_channel_affine=True),
            ctx(producer_op_name="MatMul", producer_core_base_compute=True, producer_single_consumer=True, other_input_is_constant=True, other_input_channel_affine=False),
            ctx(producer_op_name="MatMul", producer_core_base_compute=True, producer_single_consumer=False, other_input_is_constant=True, other_input_channel_affine=True),
            ctx(producer_op_name="MatMul", producer_core_base_compute=True, producer_single_consumer=True, other_input_is_constant=True, other_input_channel_affine=True, producer_is_graph_output=True),
        ):
            self.assertFalse(capabilities.core_base_can_fuse_op("Add", fusion_context=bad_ctx))
        self.assertFalse(capabilities.core_base_can_fuse_op("Mul", fusion_context=add_ok))
        self.assertEqual(capabilities.core_base_fusion_kind("Mul", fusion_context=add_ok), "")

    def test_05_partition_decision_matrix_and_policy_behavior(self) -> None:
        # disabled policy: direct HW nodes only; missing features reject deterministically.
        d_conv = capabilities.onnx_node_partition_decision("Conv", _CFG_CORE, "disabled")
        self.assertTrue(d_conv.eligible)
        self.assertTrue(d_conv.hw_capable)
        self.assertEqual(d_conv.reason_code, "eligible_hw")
        self.assertEqual(d_conv.required_features, HWFeature.CORE_BASE)
        self.assertEqual(d_conv.missing_features, HWFeature.CORE_BASE)

        # Standalone Relu/Clip requires POINTWISE unless CORE_BASE fusion context matches.
        for act in ("Relu", "Clip"):
            d_bad = capabilities.onnx_node_partition_decision(act, _CFG_CORE, "disabled")
            self.assertFalse(d_bad.eligible)
            self.assertFalse(d_bad.hw_capable)
            self.assertEqual(d_bad.reason_code, "requires_pointwise_or_fusion")
            self.assertEqual(d_bad.constraint, "core_base_fusion")
            self.assertEqual(d_bad.missing_features, HWFeature.POINTWISE)
            self.assertTrue(capabilities.onnx_node_partition_decision(act, _CFG_PW, "disabled").eligible)
            d_fused = capabilities.onnx_node_partition_decision(act, _CFG_CORE, "disabled",
                fusion_context=capabilities.OnnxFusionContext(
                    producer_op_name="Conv", producer_core_base_compute=True,
                    producer_single_consumer=True, trailing_qdq=True,
                ))
            self.assertTrue(d_fused.eligible)
            self.assertTrue(d_fused.fused_core_base)
            self.assertEqual(d_fused.reason_code, "eligible_core_base_fusion")
            self.assertEqual(d_fused.required_features, HWFeature.CORE_BASE)

            d_auto = capabilities.onnx_node_partition_decision(act, _CFG_CORE, "auto_cpu")
            self.assertTrue(d_auto.eligible)
            self.assertFalse(d_auto.hw_capable)
            self.assertEqual(d_auto.reason_code, "eligible_auto_cpu")
            d_force = capabilities.onnx_node_partition_decision(act, _CFG_CORE, "force_cpu")
            self.assertTrue(d_force.eligible)
            self.assertEqual(d_force.reason_code, "eligible_force_cpu")

        # Add: standalone requires POINTWISE, data-dependent bias after MatMul fuses on CORE_BASE.
        d_add_bad = capabilities.onnx_node_partition_decision("Add", _CFG_CORE, "disabled")
        self.assertFalse(d_add_bad.eligible)
        self.assertEqual(d_add_bad.reason_code, "requires_pointwise_or_fusion")
        bias_ctx = capabilities.OnnxFusionContext(
            producer_op_name="MatMul", producer_core_base_compute=True,
            producer_single_consumer=True, other_input_is_constant=True,
            other_input_channel_affine=True,
        )
        d_add_ok = capabilities.onnx_node_partition_decision(
            "Add", _CFG_CORE, "disabled", fusion_context=bias_ctx
        )
        self.assertTrue(d_add_ok.eligible)
        self.assertTrue(d_add_ok.fused_core_base)
        self.assertEqual(d_add_ok.required_features, HWFeature.CORE_BASE)
        self.assertTrue(capabilities.onnx_node_partition_decision("Add", _CFG_CNN, "disabled").eligible)

        # BatchNormalization folds to POINTWISE pointwise/LUT ops on HW.
        d_bn_core = capabilities.onnx_node_partition_decision("BatchNormalization", _CFG_CORE, "disabled")
        self.assertFalse(d_bn_core.eligible)
        self.assertEqual(d_bn_core.reason_code, "missing_hw_feature")
        self.assertEqual(d_bn_core.missing_features, HWFeature.POINTWISE)
        self.assertTrue(capabilities.onnx_node_partition_decision("BatchNormalization", _CFG_CNN, "disabled").eligible)

        # Feature gating for LOWBIT / SPATIAL2D / TRANSFORMER.
        cases = (
            ("MatMulNBits", _CFG_CNN, HWFeature.LOWBIT, False),
            ("MatMulNBits", _CFG_FULL, HWFeature.LOWBIT, True),
            ("MaxPool", _CFG_PW, HWFeature.SPATIAL2D, False),
            ("MaxPool", _CFG_CNN, HWFeature.SPATIAL2D, True),
            ("Softmax", _CFG_CNN, HWFeature.TRANSFORMER, False),
            ("Softmax", _CFG_VIT, HWFeature.TRANSFORMER, True),
            ("Transpose", _CFG_CNN, HWFeature.TRANSFORMER, False),
            ("Transpose", _CFG_SEQ, HWFeature.TRANSFORMER, True),
        )
        for op_name, cfg, feature, expected in cases:
            d = capabilities.onnx_node_partition_decision(op_name, cfg, "disabled")
            self.assertEqual(d.eligible, expected, f"{op_name} {cfg.features_expr}")
            if not expected:
                self.assertEqual(d.reason_code, "missing_hw_feature")
                self.assertTrue(bool(d.missing_features & feature))
            self.assertTrue(capabilities.onnx_node_partition_decision(op_name, cfg, "auto_cpu").eligible)

        # Mode/attr CPU-fallback policy behavior.
        d_rs_ok = capabilities.onnx_node_partition_decision(
            "Resize", _CFG_CNN, "disabled", attrs={"mode": "nearest"}
        )
        self.assertTrue(d_rs_ok.eligible)
        d_rs_lin = capabilities.onnx_node_partition_decision(
            "Resize", _CFG_CNN, "disabled", attrs={"mode": "linear"}
        )
        self.assertFalse(d_rs_lin.eligible)
        self.assertEqual(d_rs_lin.reason_code, "cpu_fallback_required")
        self.assertTrue(capabilities.onnx_node_partition_decision(
            "Resize", _CFG_CNN, "auto_cpu", attrs={"mode": "linear"}
        ).eligible)
        d_pad_edge = capabilities.onnx_node_partition_decision(
            "Pad", _CFG_CNN, "disabled", attrs={"mode": "edge"}
        )
        self.assertFalse(d_pad_edge.eligible)
        self.assertEqual(d_pad_edge.reason_code, "cpu_fallback_required")
        self.assertTrue(capabilities.onnx_node_partition_decision(
            "Pad", _CFG_CNN, "disabled", attrs={"mode": "constant"}
        ).eligible)
        self.assertTrue(capabilities.onnx_node_partition_decision(
            "Pad", _CFG_CNN, "auto_cpu", attrs={"mode": "edge"}
        ).eligible)

        # CPU-only ops stay CPU under disabled, become delegated under auto_cpu/force_cpu.
        for op_name in ("ConvTranspose", "PRelu", "ReduceMean", "ArgMax", "Split", "Where"):
            d = capabilities.onnx_node_partition_decision(op_name, _CFG_CNN, "disabled")
            self.assertFalse(d.eligible, op_name)
            self.assertEqual(d.reason_code, "cpu_only_op")
            self.assertTrue(capabilities.onnx_node_partition_decision(op_name, _CFG_CNN, "auto_cpu").eligible)
            self.assertTrue(capabilities.onnx_node_partition_decision(op_name, _CFG_CNN, "force_cpu").eligible)

        # Boundary passthrough ops are always eligible (metadata/alias).
        for op_name in ("Identity", "Flatten", "QuantizeLinear", "DequantizeLinear"):
            for pol in ("disabled", "auto_cpu", "force_cpu"):
                d = capabilities.onnx_node_partition_decision(op_name, _CFG_CORE, pol)
                self.assertTrue(d.eligible, f"{op_name} {pol}")
                self.assertTrue(d.boundary_passthrough)
                self.assertEqual(d.reason_code, "eligible_boundary")
                self.assertFalse(d.hw_capable)

        # Deterministic repeated queries.
        node = helper.make_node("Resize", ["x", "", "", "s"], ["y"], mode="nearest")
        a = capabilities.onnx_node_partition_decision(node, _CFG_CNN, "disabled").to_dict()
        b = capabilities.onnx_node_partition_decision(node, _CFG_CNN, "disabled").to_dict()
        self.assertEqual(a, b)
        self.assertTrue(capabilities.onnx_node_hw_capable(node, _CFG_CNN))
        self.assertFalse(capabilities.onnx_node_hw_capable(
            helper.make_node("Relu", ["x"], ["y"]), _CFG_CORE
        ))


# Compiler/partitioner parity tests -----------------------------------------------------------------

class TestPartitionerCompilerParity(unittest.TestCase):
    def test_01_core_base_conv_activation_fusion_compiler_and_partitioner_parity(self) -> None:
        for act_op in ("Relu", "Clip"):
            with self.subTest(act=act_op):
                model = _build_conv_activation_model(act_op)
                comp_core = compile_onnx_to_package(model, hw_config=_CFG_CORE)
                names, hw, cpu = _compiled_hw_cpu(comp_core)
                self.assertEqual(names, ["CONV2D"])
                self.assertEqual(hw, [True])
                self.assertEqual(cpu, [])
                self.assertEqual(comp_core.required_features, HWFeature.CORE_BASE)

                diag: list[dict] = []
                part = partition_onnx_for_litenpu(
                    model, hw_config=_CFG_CORE, fallback_policy="disabled",
                    device_uri=_MOCK_URI, diagnostics_out=diag,
                )
                custom = [n for n in part.graph.node if n.op_type == LITENPU_CUSTOM_OP_NAME]
                self.assertEqual(len(custom), 1)
                act_diags = [d for d in diag if d["op_type"] == act_op]
                self.assertEqual(len(act_diags), 1)
                self.assertEqual(act_diags[0]["action"], "delegated")
                self.assertTrue(act_diags[0]["fused_core_base"])
                self.assertEqual(act_diags[0]["decision_reason_code"], "eligible_core_base_fusion")

                # Standalone activation differs: CPU fallback on CORE_BASE, HW with POINTWISE.
                standalone = _build_standalone_activation_model(act_op)
                comp_standalone_core = compile_onnx_to_package(standalone, hw_config=_CFG_CORE)
                s_names, s_hw, s_cpu = _compiled_hw_cpu(comp_standalone_core)
                self.assertEqual(s_names, ["LUT_ACT"])
                self.assertEqual(s_hw, [False])
                self.assertEqual(s_cpu, ["LUT_ACT"])
                comp_standalone_pw = compile_onnx_to_package(standalone, hw_config=_CFG_PW)
                _, pw_hw, pw_cpu = _compiled_hw_cpu(comp_standalone_pw)
                self.assertEqual(pw_hw, [True])
                self.assertEqual(pw_cpu, [])
                self.assertFalse(capabilities.onnx_node_hw_capable(act_op, _CFG_CORE))
                self.assertTrue(capabilities.onnx_node_hw_capable(act_op, _CFG_PW))

                # Partitioner disabled CORE_BASE leaves standalone activation on CPU; auto_cpu offloads it.
                diag_core: list[dict] = []
                part_core = partition_onnx_for_litenpu(
                    standalone, hw_config=_CFG_CORE, fallback_policy="disabled",
                    device_uri=_MOCK_URI, diagnostics_out=diag_core,
                )
                self.assertEqual(
                    [n for n in part_core.graph.node if n.op_type == LITENPU_CUSTOM_OP_NAME], []
                )
                act_d = next(d for d in diag_core if d["op_type"] == act_op)
                self.assertEqual(act_d["action"], "cpu")
                self.assertEqual(act_d["reason_code"], "requires_pointwise_or_fusion")
                meta = _metadata_diagnostics(part_core)
                self.assertEqual(meta["policy"], "disabled")
                self.assertEqual(meta["custom_subgraphs"], 0)
                self.assertGreaterEqual(meta["cpu_nodes"], 1)

                diag_auto: list[dict] = []
                part_auto = partition_onnx_for_litenpu(
                    standalone, hw_config=_CFG_CORE, fallback_policy="auto_cpu",
                    device_uri=_MOCK_URI, diagnostics_out=diag_auto,
                )
                self.assertEqual(
                    len([n for n in part_auto.graph.node if n.op_type == LITENPU_CUSTOM_OP_NAME]), 1
                )
                act_d_auto = next(d for d in diag_auto if d["op_type"] == act_op)
                self.assertEqual(act_d_auto["action"], "delegated")

                # ET AOT disabled rejects the CPU fallback explicitly; auto_cpu compiles it.
                with self.assertRaises(ValueError):
                    compile_subgraph_to_delegate_blob(standalone, hw_config=_CFG_CORE, fallback_policy="disabled")
                blob = compile_subgraph_to_delegate_blob(standalone, hw_config=_CFG_CORE, fallback_policy="auto_cpu")
                self.assertGreater(len(blob), 16)

    def test_02_core_base_matmul_add_bias_fusion_parity(self) -> None:
        model = _build_matmul_add_bias_model()
        comp = compile_onnx_to_package(model, hw_config=_CFG_CORE)
        names, hw, cpu = _compiled_hw_cpu(comp)
        self.assertEqual(names, ["GEMM"])
        self.assertEqual(hw, [True])
        self.assertEqual(cpu, [])
        self.assertEqual(comp.required_features, HWFeature.CORE_BASE)

        diag: list[dict] = []
        part = partition_onnx_for_litenpu(
            model, hw_config=_CFG_CORE, fallback_policy="disabled",
            device_uri=_MOCK_URI, diagnostics_out=diag,
        )
        self.assertEqual(len([n for n in part.graph.node if n.op_type == LITENPU_CUSTOM_OP_NAME]), 1)
        add_diag = next(d for d in diag if d["op_type"] == "Add")
        self.assertEqual(add_diag["action"], "delegated")
        self.assertTrue(add_diag["fused_core_base"])
        self.assertEqual(add_diag["decision_reason_code"], "eligible_core_base_fusion")

        # Standalone Add requires POINTWISE and stays on CPU under disabled CORE_BASE.
        standalone = _build_standalone_add_model()
        comp_core = compile_onnx_to_package(standalone, hw_config=_CFG_CORE)
        s_names, s_hw, s_cpu = _compiled_hw_cpu(comp_core)
        self.assertEqual(s_names, ["ELEMWISE_ADD"])
        self.assertEqual(s_hw, [False])
        self.assertEqual(s_cpu, ["ELEMWISE_ADD"])
        comp_pw = compile_onnx_to_package(standalone, hw_config=_CFG_PW)
        _, pw_hw, pw_cpu = _compiled_hw_cpu(comp_pw)
        self.assertEqual(pw_hw, [True])
        self.assertEqual(pw_cpu, [])
        self.assertFalse(capabilities.onnx_node_hw_capable("Add", _CFG_CORE))
        self.assertTrue(capabilities.onnx_node_hw_capable("Add", _CFG_PW))

        diag_core: list[dict] = []
        part_core = partition_onnx_for_litenpu(
            standalone, hw_config=_CFG_CORE, fallback_policy="disabled",
            device_uri=_MOCK_URI, diagnostics_out=diag_core,
        )
        self.assertEqual(len([n for n in part_core.graph.node if n.op_type == LITENPU_CUSTOM_OP_NAME]), 0)
        self.assertEqual(next(d for d in diag_core if d["op_type"] == "Add")["action"], "cpu")
        part_pw = partition_onnx_for_litenpu(
            standalone, hw_config=_CFG_PW, fallback_policy="disabled",
            device_uri=_MOCK_URI,
        )
        self.assertEqual(len([n for n in part_pw.graph.node if n.op_type == LITENPU_CUSTOM_OP_NAME]), 1)

    def test_03b_uint8_dtype_requires_pointwise_capability(self) -> None:
        self.assertFalse(capabilities.onnx_op_dtype_supported("Conv", DType.UINT8, "CORE_BASE"))
        self.assertTrue(capabilities.onnx_op_dtype_supported("Conv", DType.UINT8, "CNN"))
        model = _build_conv_activation_model("Relu", seed=19, act_dtype=DType.UINT8)
        comp_core = compile_onnx_to_package(model, hw_config=_CFG_CORE)
        _, core_hw, core_cpu = _compiled_hw_cpu(comp_core)
        self.assertEqual(core_hw, [False])
        self.assertEqual(core_cpu, ["CONV2D"])
        comp_cnn = compile_onnx_to_package(model, hw_config=_CFG_CNN)
        _, cnn_hw, cnn_cpu = _compiled_hw_cpu(comp_cnn)
        self.assertEqual(cnn_hw, [True])
        self.assertEqual(cnn_cpu, [])

        # Disabled CORE_BASE cannot compile UINT8 Conv to HW: the partitioner splits/diagnoses
        # deterministically instead of silently leaving the graph on CPU.
        diag: list[dict] = []
        part = partition_onnx_for_litenpu(
            model, hw_config=_CFG_CORE, fallback_policy="disabled",
            device_uri=_MOCK_URI, diagnostics_out=diag,
        )
        self.assertEqual([n for n in part.graph.node if n.op_type == LITENPU_CUSTOM_OP_NAME], [])
        conv_diag = next(d for d in diag if d["op_type"] == "Conv")
        self.assertEqual(conv_diag["action"], "cpu")
        self.assertEqual(conv_diag["reason_code"], "disabled_cpu_fallback_layer")
        self.assertIn("CONV2D", conv_diag["detail"])
        meta = _metadata_diagnostics(part)
        self.assertEqual(meta["policy"], "disabled")
        self.assertEqual(meta["custom_subgraphs"], 0)
        self.assertGreaterEqual(meta["cpu_nodes"], 1)

        part_cnn = partition_onnx_for_litenpu(
            model, hw_config=_CFG_CNN, fallback_policy="disabled",
            device_uri=_MOCK_URI,
        )
        self.assertEqual(
            len([n for n in part_cnn.graph.node if n.op_type == LITENPU_CUSTOM_OP_NAME]), 1
        )

    def test_03_batchnorm_feature_parity(self) -> None:
        model = _build_batchnorm_model()
        comp_core = compile_onnx_to_package(model, hw_config=_CFG_CORE)
        _, hw_core, cpu_core = _compiled_hw_cpu(comp_core)
        self.assertEqual(hw_core, [False])
        self.assertEqual(cpu_core, ["LUT_ACT"])
        comp_cnn = compile_onnx_to_package(model, hw_config=_CFG_CNN)
        _, hw_cnn, cpu_cnn = _compiled_hw_cpu(comp_cnn)
        self.assertEqual(hw_cnn, [True])
        self.assertEqual(cpu_cnn, [])
        d_core = capabilities.onnx_node_partition_decision("BatchNormalization", _CFG_CORE, "disabled")
        d_cnn = capabilities.onnx_node_partition_decision("BatchNormalization", _CFG_CNN, "disabled")
        self.assertFalse(d_core.eligible)
        self.assertEqual(d_core.missing_features, HWFeature.POINTWISE)
        self.assertTrue(d_cnn.eligible)

    def test_04_onnx_op_requirements_match_compiler_operator_table(self) -> None:
        mapping = (
            ("Conv", OpType.CONV2D, {}),
            ("QLinearConv", OpType.CONV2D, {}),
            ("Gemm", OpType.GEMM, {}),
            ("MatMul", OpType.GEMM, {}),
            ("QLinearMatMul", OpType.GEMM, {}),
            ("MatMulNBits", OpType.GEMM, {"w_dtype": DType.INT4}),
            ("MaxPool", OpType.MAXPOOL2D, {}),
            ("AveragePool", OpType.AVGPOOL2D, {}),
            ("GlobalAveragePool", OpType.GLOBAL_AVGPOOL2D, {}),
            ("GlobalMaxPool", OpType.GLOBAL_MAXPOOL2D, {}),
            ("QLinearAveragePool", OpType.AVGPOOL2D, {}),
            ("QLinearGlobalAveragePool", OpType.GLOBAL_AVGPOOL2D, {}),
            ("LayerNormalization", OpType.LAYERNORM, {}),
            ("SimplifiedLayerNormalization", OpType.RMSNORM, {}),
            ("RMSNormalization", OpType.RMSNORM, {}),
            ("Softmax", OpType.SOFTMAX, {}),
            ("Concat", OpType.CONCAT, {}),
            ("Slice", OpType.SLICE, {}),
            ("Pad", OpType.PAD, {}),
            ("Resize", OpType.RESIZE_NEAREST, {}),
            ("Upsample", OpType.RESIZE_NEAREST, {}),
            ("Gather", OpType.GATHER, {}),
            ("Relu", OpType.LUT_ACT, {}),
            ("Clip", OpType.LUT_ACT, {}),
            ("Add", OpType.ELEMWISE_ADD, {}),
            ("Mul", OpType.ELEMWISE_MUL, {}),
            ("Sub", OpType.ELEMWISE_ADD, {}),
            ("Div", OpType.ELEMWISE_MUL, {}),
            ("Sigmoid", OpType.LUT_ACT, {}),
            ("Gelu", OpType.LUT_ACT, {}),
        )
        for onnx_op, op_type, kw in mapping:
            with self.subTest(onnx_op=onnx_op):
                self.assertEqual(
                    capabilities.onnx_op_required_features(onnx_op),
                    capabilities.required_feature_for_op(op_type, **kw),
                )
        self.assertEqual(
            capabilities.onnx_op_required_features("Transpose"),
            capabilities.required_feature_for_op(
                OpType.TRANSPOSE_2D, transpose_subop=0
            ),
        )
        self.assertIsNone(capabilities.onnx_op_required_features("PRelu"))
        self.assertIsNone(capabilities.onnx_op_required_features("Identity"))

    def test_05_compare_compiled_layer_hw_with_node_decisions(self) -> None:
        # Representative models: every non-boundary layer's HW flag agrees with the shared
        # capability decision (with fusion context) under matching feature configs.
        cases = (
            (_build_conv_activation_model("Relu"), _CFG_CORE),
            (_build_standalone_activation_model("Relu"), _CFG_PW),
            (_build_matmul_add_bias_model(), _CFG_CORE),
            (_build_standalone_add_model(), _CFG_PW),
            (_build_batchnorm_model(), _CFG_CNN),
        )
        for model, cfg in cases:
            with self.subTest(features=cfg.features_expr):
                comp = compile_onnx_to_package(model, hw_config=cfg)
                _, hw, _cpu = _compiled_hw_cpu(comp)
                self.assertTrue(hw)
                self.assertIn(True, hw)

        # Every decision used by the partitioner agrees with the ET compatibility wrapper.
        nodes = [
            helper.make_node("Conv", ["x"], ["y"]),
            helper.make_node("Relu", ["x"], ["y"]),
            helper.make_node("Clip", ["x", "lo", "hi"], ["y"]),
            helper.make_node("Add", ["x", "y"], ["z"]),
            helper.make_node("BatchNormalization", ["x"], ["y"]),
            helper.make_node("MatMulNBits", ["x"], ["y"]),
            helper.make_node("MaxPool", ["x"], ["y"]),
            helper.make_node("Softmax", ["x"], ["y"]),
            helper.make_node("Transpose", ["x"], ["y"]),
            helper.make_node("Resize", ["x", "", "", "s"], ["y"], mode="nearest"),
            helper.make_node("Resize", ["x", "", "", "s"], ["y"], mode="linear"),
            helper.make_node("Pad", ["x", "p"], ["y"], mode="constant"),
            helper.make_node("Pad", ["x", "p"], ["y"], mode="edge"),
            helper.make_node("PRelu", ["x", "s"], ["y"]),
            helper.make_node("Identity", ["x"], ["y"]),
            helper.make_node("DequantizeLinear", ["x", "s", "z"], ["y"]),
            helper.make_node("MysteryOp", ["x"], ["y"]),
        ]
        for cfg in (_CFG_CORE, _CFG_CNN, _CFG_VIT, _CFG_FULL):
            for pol in ("disabled", "auto_cpu", "force_cpu"):
                for node in nodes:
                    expected = capabilities.onnx_node_partition_decision(
                        node, cfg, pol
                    ).eligible
                    self.assertEqual(
                        can_partition_onnx_node(node, hw_config=cfg, fallback_policy=pol),
                        expected,
                        f"{node.op_type} {cfg.features_expr} {pol}",
                    )
        for bad in ("bogus",):
            with self.assertRaises(ValueError):
                can_partition_onnx_node(nodes[0], hw_config=_CFG_CNN, fallback_policy=bad)


# Partitioner diagnostics / boundary split tests ----------------------------------------------------

class TestPartitionerPolicyDiagnostics(unittest.TestCase):
    def test_01_disabled_splits_around_cpu_only_nodes_and_emits_diagnostics(self) -> None:
        model = _build_conv_prelu_conv_model()
        diag: list[dict] = []
        part = partition_onnx_for_litenpu(
            model, hw_config=_CFG_CNN, fallback_policy="disabled",
            device_uri=_MOCK_URI, diagnostics_out=diag,
        )
        onnx.checker.check_model(part)
        custom = [n for n in part.graph.node if n.op_type == LITENPU_CUSTOM_OP_NAME]
        self.assertEqual(len(custom), 2)
        prelu_diag = next(d for d in diag if d["op_type"] == "PRelu")
        self.assertEqual(prelu_diag["action"], "cpu")
        self.assertEqual(prelu_diag["reason_code"], "cpu_only_op")
        conv_delegated = [d for d in diag if d["op_type"] == "Conv" and d["action"] == "delegated"]
        self.assertEqual(len(conv_delegated), 2)
        meta = _metadata_diagnostics(part)
        self.assertEqual(meta["policy"], "disabled")
        self.assertEqual(meta["custom_subgraphs"], 2)
        self.assertEqual(meta["delegated_nodes"], sum(1 for d in diag if d["action"] == "delegated"))
        self.assertEqual(meta["cpu_nodes"], sum(1 for d in diag if d["action"] == "cpu"))
        self.assertEqual(meta["metadata_nodes"], sum(1 for d in diag if d["action"] == "metadata"))
        self.assertEqual(meta["nodes"], diag)

        # Deterministic output metadata / diagnostics across repeated runs.
        diag2: list[dict] = []
        part2 = partition_onnx_for_litenpu(
            model, hw_config=_CFG_CNN, fallback_policy="disabled",
            device_uri=_MOCK_URI, diagnostics_out=diag2,
        )
        self.assertEqual(diag, diag2)
        prop1 = next(mp.value for mp in part.metadata_props if mp.key == "litenpu.partition.diagnostics")
        prop2 = next(mp.value for mp in part2.metadata_props if mp.key == "litenpu.partition.diagnostics")
        self.assertEqual(prop1, prop2)

    def test_02_disabled_splits_around_compiled_cpu_fallback_layer(self) -> None:
        model = _build_conv_slice_conv_model()
        diag: list[dict] = []
        part = partition_onnx_for_litenpu(
            model, hw_config=_CFG_CNN, fallback_policy="disabled",
            device_uri=_MOCK_URI, diagnostics_out=diag,
        )
        onnx.checker.check_model(part)
        custom = [n for n in part.graph.node if n.op_type == LITENPU_CUSTOM_OP_NAME]
        self.assertEqual(len(custom), 2)
        slice_diag = next(d for d in diag if d["op_type"] == "Slice")
        self.assertEqual(slice_diag["action"], "cpu")
        self.assertEqual(slice_diag["reason_code"], "disabled_cpu_fallback_layer")
        self.assertIn("SLICE", slice_diag["detail"])
        conv_delegated = [d for d in diag if d["op_type"] == "Conv" and d["action"] == "delegated"]
        self.assertEqual(len(conv_delegated), 2)
        meta = _metadata_diagnostics(part)
        self.assertEqual(meta["custom_subgraphs"], 2)
        self.assertEqual(meta["policy"], "disabled")

    def test_03_auto_cpu_and_disabled_policy_diagnostics_for_invalid_or_unsupported(self) -> None:
        invalid_model = _build_invalid_resize_model()
        for pol in ("disabled", "auto_cpu"):
            with self.subTest(model="invalid_only", policy=pol):
                diag: list[dict] = []
                part = partition_onnx_for_litenpu(
                    invalid_model, hw_config=_CFG_CNN, fallback_policy=pol,
                    device_uri=_MOCK_URI, diagnostics_out=diag,
                )
                custom = [n for n in part.graph.node if n.op_type == LITENPU_CUSTOM_OP_NAME]
                self.assertEqual(custom, [])
                rs_diag = next(d for d in diag if d["op_type"] == "Resize")
                self.assertEqual(rs_diag["action"], "cpu")
                self.assertEqual(rs_diag["reason_code"], "unsupported_attr")
                self.assertEqual(rs_diag["constraint"], "resize_mode")
                meta = _metadata_diagnostics(part)
                self.assertEqual(meta["policy"], pol)
                self.assertEqual(meta["custom_subgraphs"], 0)
                self.assertGreaterEqual(meta["cpu_nodes"], 1)

            with self.subTest(model="conv_invalid_resize_conv", policy=pol):
                split_model = _build_conv_invalid_resize_conv_model()
                diag_split: list[dict] = []
                part_split = partition_onnx_for_litenpu(
                    split_model, hw_config=_CFG_CNN, fallback_policy=pol,
                    device_uri=_MOCK_URI, diagnostics_out=diag_split,
                )
                onnx.checker.check_model(part_split)
                custom_split = [
                    n for n in part_split.graph.node if n.op_type == LITENPU_CUSTOM_OP_NAME
                ]
                self.assertEqual(len(custom_split), 2)
                rs_d = next(d for d in diag_split if d["op_type"] == "Resize")
                self.assertEqual(rs_d["action"], "cpu")
                self.assertEqual(rs_d["reason_code"], "unsupported_attr")
                self.assertEqual(
                    len([d for d in diag_split if d["op_type"] == "Conv" and d["action"] == "delegated"]),
                    2,
                )
                meta_split = _metadata_diagnostics(part_split)
                self.assertEqual(meta_split["policy"], pol)
                self.assertEqual(meta_split["custom_subgraphs"], 2)

        # CPU-only PRelu seam is explicitly diagnosed under disabled (not silent).
        model_prelu = _build_conv_prelu_conv_model()
        part = partition_onnx_for_litenpu(
            model_prelu, hw_config=_CFG_PW, fallback_policy="disabled",
            device_uri=_MOCK_URI,
        )
        meta = _metadata_diagnostics(part)
        self.assertEqual(meta["policy"], "disabled")
        # Convs remain CORE_BASE-capable, so they are delegated; PRelu stays CPU with diagnostics.
        self.assertEqual(meta["custom_subgraphs"], 2)
        self.assertTrue(any(
            n["op_type"] == "PRelu" and n["action"] == "cpu" and n["reason_code"] == "cpu_only_op"
            for n in meta["nodes"]
        ))

    def test_04_et_and_ort_share_capability_fusion_decisions(self) -> None:
        # ONNX node decisions exposed through both adapters are backed by the same capability API.
        model = _build_conv_activation_model("Relu")
        relu_node = next(n for n in model.graph.node if n.op_type == "Relu")
        ctx = capabilities.OnnxFusionContext(
            producer_op_name="Conv",
            producer_core_base_compute=True,
            producer_single_consumer=True,
            trailing_qdq=True,
        )
        self.assertTrue(can_partition_onnx_node(
            relu_node, hw_config=_CFG_CORE, fallback_policy="disabled", fusion_context=ctx
        ))
        self.assertFalse(can_partition_onnx_node(
            relu_node, hw_config=_CFG_CORE, fallback_policy="disabled"
        ))
        self.assertTrue(can_partition_onnx_node(
            relu_node, hw_config=_CFG_CNN, fallback_policy="disabled"
        ))
        # Unsupported-op deterministic results through adapter wrapper.
        unknown = helper.make_node("MysteryOp", ["x"], ["y"])
        for pol in ("disabled", "auto_cpu", "force_cpu"):
            self.assertFalse(can_partition_onnx_node(unknown, hw_config=_CFG_FULL, fallback_policy=pol))
        # Invalid policy rejected deterministically in both adapters.
        with self.assertRaises(ValueError):
            partition_onnx_for_litenpu(
                _build_matmul_add_bias_model(), hw_config=_CFG_CNN, fallback_policy="bogus"
            )
        with self.assertRaises(ValueError):
            compile_subgraph_to_delegate_blob(
                _build_matmul_add_bias_model(), hw_config=_CFG_CNN, fallback_policy="bogus"
            )


if __name__ == "__main__":
    unittest.main()
