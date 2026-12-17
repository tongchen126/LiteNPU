#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause
#

"""Phase 6 A-09 unified compiler / partitioner / runtime three-way consistency tests.

For representative ONNX models this suite asserts that one decision tuple agrees across:

* the single-source capability API (``compiler.capabilities``) and the compiler planner
  (lowered layer flags, fused activation/bias, emitted v6 step kinds/engines/payloads,
  required_features, IO/tensor layouts, package geometry);
* the ORT ``ep_partitioner`` and ExecuTorch AOT partitioner APIs (per-node ``OnnxNodeDecision``
  parity, cluster assignment, diagnostics metadata, deterministic disabled-vs-auto_cpu split,
  ET delegate blob flags);
* runtime admission/execution through the public C API on the opt-in ``mock://`` backend
  (matching feature/geometry load + 0-ULP execution with stats matching plan step kinds;
  feature-masked/geometry-mismatched load rejected with ``LITENPU_ERR_HW_CAPS_MISMATCH``;
  disabled policy rejecting genuine CPU-fallback plans).

Artifacts remain under ``build/refactor/P6/A09_TESTS/`` (or ``$LITENPU_BUILD_DIR``).
"""

from __future__ import annotations

from collections import defaultdict
import json
import os
from pathlib import Path
import shutil
import subprocess
import unittest

import numpy as np
import onnx
from onnx import helper

from litenpu.common import (
    ActType,
    DType,
    HWFeature,
    HardwareConfig,
    IO_DIR_INPUT,
    IO_DIR_OUTPUT,
    IO_LAYOUT_NCHW,
    IO_LAYOUT_RAW,
    LayerFlags,
    OpType,
    get_build_dir,
    get_tool_env,
)
from litenpu.compiler import capabilities
from litenpu.compiler import plan_schema as ps
from litenpu.compiler.emulator import GoldenTileEmulator
from litenpu.compiler.packer import compile_onnx_to_package
from litenpu.driver import get_driver_include_dir
from litenpu.adapters.onnxruntime.ep_partitioner import (
    LITENPU_CUSTOM_OP_NAME,
    partition_onnx_for_litenpu,
)
from litenpu.adapters.executorch.aot_partitioner import (
    can_partition_onnx_node,
    compile_subgraph_to_delegate_blob,
    unpack_delegate_blob,
)
from test.harness import OnnxQDQGraphBuilder
from test.harness.distributions import quantize_for_graph


_REPO_ROOT = Path(__file__).resolve().parents[1]
_WORK_DIR = Path(get_build_dir("refactor", "P6", "A09_TESTS", "test_artifacts"))

_CFG_CORE = HardwareConfig(features="CORE_BASE", onchip_arena_bytes=65536)
_CFG_CNN = HardwareConfig(features="CNN", onchip_arena_bytes=65536)


# Representative ONNX model builders ---------------------------------------------------------------

def _build_conv_activation_model(
    act_op: str = "Relu",
    *,
    kh: int = 3,
    kw: int = 3,
    pad: int = 1,
    act_dtype: DType = DType.INT8,
    seed: int = 11,
) -> onnx.ModelProto:
    rng = np.random.default_rng(seed)
    b = OnnxQDQGraphBuilder(f"conv_{act_op.lower()}_{act_dtype.name.lower()}_{kh}x{kw}", act_dtype=act_dtype)
    in_zp = -4 if act_dtype == DType.INT8 else 128
    out_zp = -2 if act_dtype == DType.INT8 else 130
    x = b.qdq("X", "in", 0.03, in_zp)
    wdq, w_sc = b.weight_conv_4d(rng, "conv_w", 16, 16, kh, kw)
    bdq = b.bias_dq(rng, "conv_b", 16, 0.03, w_sc)
    b.nodes.append(helper.make_node(
        "Conv", [x, wdq, bdq], ["conv_raw"],
        kernel_shape=[kh, kw], strides=[1, 1], pads=[pad, pad, pad, pad],
        dilations=[1, 1], group=1, name="conv0",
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


def _build_invalid_resize_model() -> onnx.ModelProto:
    b = OnnxQDQGraphBuilder("invalid_resize", act_dtype=DType.INT8)
    x = b.qdq("X", "in", 0.03, -4)
    sizes = b.const("sizes", np.array([1, 16, 8, 8], dtype=np.int64))
    b.nodes.append(helper.make_node(
        "Resize", [x, "", "", sizes], ["rz_raw"], mode="cubic", name="resize0"
    ))
    y = b.qdq("rz_raw", "out", 0.03, -4)
    return b.finalize("X", (1, 16, 4, 4), y, (1, 16, 4, 4))


# Shared analysis helpers ---------------------------------------------------------------------------

def _mock_uri(cfg: HardwareConfig, onchip_kb: int = 64) -> str:
    return f"mock://?features=0x{int(cfg.feature_mask):x}&onchip_kb={int(onchip_kb)}"


def _tensor_shape(name: str, init_map: dict[str, onnx.TensorProto], vi_map: dict[str, onnx.ValueInfoProto]):
    if name in init_map:
        return tuple(int(d) for d in init_map[name].dims)
    vi = vi_map.get(name)
    if vi is None or not vi.type.HasField("tensor_type"):
        return None
    tt = vi.type.tensor_type
    if not tt.HasField("shape"):
        return None
    dims: list[int] = []
    for dim in tt.shape.dim:
        if not dim.HasField("dim_value"):
            return None
        dims.append(int(dim.dim_value))
    return tuple(dims)


def _derive_fusion_contexts(
    model: onnx.ModelProto,
    hw_config: HardwareConfig,
) -> list[capabilities.OnnxFusionContext]:
    """Independent graph-local CORE_BASE fusion context derivation for expectation checks."""
    nodes = list(model.graph.node)
    init_map = {init.name: init for init in model.graph.initializer}
    graph_outputs = {out.name for out in model.graph.output if out.name}
    producer_of: dict[str, int] = {}
    consumers_of: dict[str, list[int]] = defaultdict(list)
    for idx, node in enumerate(nodes):
        for out in node.output:
            if out:
                producer_of[out] = idx
        for inp in node.input:
            if inp:
                consumers_of[inp].append(idx)

    try:
        shaped = onnx.shape_inference.infer_shapes(model)
    except Exception:
        shaped = model
    vi_map: dict[str, onnx.ValueInfoProto] = {}
    for vi in list(shaped.graph.input) + list(shaped.graph.value_info) + list(shaped.graph.output):
        vi_map[vi.name] = vi

    memo_ctx: dict[int, capabilities.OnnxFusionContext] = {}
    memo_prod: dict[int, bool] = {}

    def _is_core_base_producer(idx: int) -> bool:
        if idx in memo_prod:
            return memo_prod[idx]
        memo_prod[idx] = False
        node = nodes[idx]
        op = str(node.op_type)
        if op in ("Conv", "Gemm", "MatMul"):
            ok = True
        elif op == "MatMulNBits":
            ok = capabilities.has_feature(hw_config, HWFeature.LOWBIT)
        elif op == "Add":
            ok = bool(capabilities.core_base_can_fuse_op("Add", fusion_context=_context_for(idx)))
        else:
            ok = False
        memo_prod[idx] = bool(ok)
        return bool(ok)

    def _context_for(idx: int) -> capabilities.OnnxFusionContext:
        if idx in memo_ctx:
            return memo_ctx[idx]
        memo_ctx[idx] = capabilities.OnnxFusionContext()
        node = nodes[idx]
        op = str(node.op_type)
        ctx = capabilities.OnnxFusionContext()
        if op in ("Relu", "Clip") and node.input:
            pidx = producer_of.get(node.input[0])
            if pidx is not None:
                pnode = nodes[pidx]
                p_out = node.input[0]
                p_users = consumers_of.get(p_out, [])
                act_outs = [o for o in node.output if o]
                act_consumers: list[int] = []
                for out_name in act_outs:
                    act_consumers.extend(consumers_of.get(out_name, []))
                trailing_ok = (
                    not any(out_name in graph_outputs for out_name in act_outs)
                    and len(act_consumers) == 1
                    and str(nodes[act_consumers[0]].op_type) == "QuantizeLinear"
                )
                ctx = capabilities.OnnxFusionContext(
                    producer_op_name=str(pnode.op_type),
                    producer_core_base_compute=_is_core_base_producer(pidx),
                    producer_single_consumer=(len(p_users) == 1 and p_out not in graph_outputs),
                    producer_is_graph_output=(p_out in graph_outputs),
                    trailing_qdq=trailing_ok,
                )
        elif op == "Add":
            produced_inputs = [inp for inp in node.input if inp and inp in producer_of]
            if produced_inputs:
                prod_in = produced_inputs[0]
                prod_idx = producer_of.get(prod_in)
                others = [inp for inp in node.input if inp and inp != prod_in]
                other_in = others[0] if others else ""
                if prod_idx is not None:
                    pnode = nodes[prod_idx]
                    p_users = consumers_of.get(prod_in, [])
                    p_is_go = prod_in in graph_outputs
                    other_const = bool(other_in) and other_in in init_map
                    other_affine = False
                    if other_const:
                        o_sh = _tensor_shape(other_in, init_map, vi_map)
                        p_sh = _tensor_shape(prod_in, init_map, vi_map)
                        if o_sh is not None and p_sh is not None and len(p_sh) >= 1:
                            oc = int(p_sh[-1])
                            n_el = 1
                            for d in o_sh:
                                n_el *= int(d)
                            other_affine = (n_el == oc and len(o_sh) >= 1 and int(o_sh[-1]) == oc)
                    ctx = capabilities.OnnxFusionContext(
                        producer_op_name=str(pnode.op_type),
                        producer_core_base_compute=_is_core_base_producer(prod_idx),
                        producer_single_consumer=(len(p_users) == 1 and not p_is_go),
                        producer_is_graph_output=p_is_go,
                        other_input_is_constant=bool(other_const),
                        other_input_channel_affine=bool(other_affine),
                    )
        memo_ctx[idx] = ctx
        return ctx

    return [_context_for(i) for i in range(len(nodes))]


def _is_const_weight_dq(node: onnx.NodeProto, init_names: set[str]) -> bool:
    return node.op_type == "DequantizeLinear" and all((not x) or x in init_names for x in node.input)


# Expected layer descriptions for the strong layer-level checks --------------------------------

def _layer_expect(op, hw, flags, act, kind, engine, payload):
    return (op, bool(hw), int(flags), int(act), kind, engine, payload)


_FLAGS_CONV_CORE = int(LayerFlags.HW_ACCELERATED | LayerFlags.PER_CHANNEL_REQ)
_FLAGS_CONV_SPATIAL = int(
    LayerFlags.HW_ACCELERATED | LayerFlags.PER_CHANNEL_REQ | LayerFlags.SPATIAL_IM2COL
)
_FLAGS_HW_ONLY = int(LayerFlags.HW_ACCELERATED)
_FLAGS_CPU_CONV = int(LayerFlags.PER_CHANNEL_REQ)


class TestThreeWayCompilerPartitioner(unittest.TestCase):
    """Compiler plan vs capability API vs ORT/ET partitioner decisions (no runtime C build)."""

    def _partition(self, model, cfg, policy):
        diag: list[dict] = []
        part = partition_onnx_for_litenpu(
            model,
            hw_config=cfg,
            fallback_policy=policy,
            device_uri=_mock_uri(cfg),
            diagnostics_out=diag,
        )
        meta = json.loads(next(
            mp.value for mp in part.metadata_props if mp.key == "litenpu.partition.diagnostics"
        ))
        self.assertEqual(meta["policy"], capabilities.normalize_fallback_policy(policy))
        self.assertEqual(meta["nodes"], diag)
        for key, action in (
            ("delegated_nodes", "delegated"),
            ("cpu_nodes", "cpu"),
            ("metadata_nodes", "metadata"),
        ):
            self.assertEqual(meta[key], sum(1 for d in diag if d["action"] == action), key)
        custom_nodes = [
            n for n in part.graph.node
            if n.domain == "com.litenpu" and n.op_type == LITENPU_CUSTOM_OP_NAME
        ]
        self.assertEqual(meta["custom_subgraphs"], len(custom_nodes))
        self.assertEqual(len(diag), len(model.graph.node))
        return part, diag, meta, custom_nodes

    def _assert_node_decisions_match(self, model, cfg, policy, diag):
        contexts = _derive_fusion_contexts(model, cfg)
        init_names = {init.name for init in model.graph.initializer}
        for idx, (node, d) in enumerate(zip(model.graph.node, diag)):
            with self.subTest(node=node.name or node.op_type, idx=idx):
                dec = capabilities.onnx_node_partition_decision(
                    node, cfg, policy, fusion_context=contexts[idx]
                )
                self.assertEqual(
                    can_partition_onnx_node(
                        node, hw_config=cfg, fallback_policy=policy, fusion_context=contexts[idx]
                    ),
                    dec.eligible,
                    f"ET can_partition_onnx_node disagrees with capabilities for {node.op_type}",
                )
                self.assertEqual(d["decision_reason_code"], dec.reason_code)
                self.assertEqual(d["hw_capable"], bool(dec.hw_capable))
                self.assertEqual(d["fused_core_base"], bool(dec.fused_core_base))
                self.assertEqual(
                    d["required_features"],
                    None if dec.required_features is None else int(dec.required_features),
                )
                self.assertEqual(d["missing_features"], int(dec.missing_features))
                if _is_const_weight_dq(node, init_names):
                    self.assertEqual(d["action"], "metadata")
                    self.assertEqual(d["reason_code"], "const_weight_dequantize")
                    self.assertFalse(d["eligible"])
                else:
                    self.assertEqual(d["eligible"], bool(dec.eligible))
        return contexts

    def _assert_custom_package(
        self, custom_nodes, cfg, expected_required_features, expected_steps, policy="disabled"
    ):
        geom = ps.hw_geometry_from_hw_config(cfg)
        for sub_idx, node in enumerate(custom_nodes):
            attrs = {a.name: a for a in node.attribute}
            self.assertEqual(attrs["fallback_policy"].s.decode("utf-8"), policy)
            blob = attrs["litenpu_pkg_blob"].s
            tensor_blob = attrs["litenpu_pkg_tensor"].t.raw_data
            self.assertEqual(blob, tensor_blob)
            parsed = ps.parse_v6_package(
                blob, expected_hw_geometry=geom, feature_mask=int(cfg.feature_mask)
            )
            self.assertEqual(parsed.required_features, int(attrs["required_features"].i))
            self.assertEqual(parsed.required_features, int(expected_required_features))
            self.assertEqual(int(attrs["num_layers"].i), len(parsed.steps))
            self.assertEqual(int(attrs["arena_bytes"].i), int(parsed.plan_header.total_arena_bytes))
            steps = [
                (int(s.kind), int(s.engine_id), int(s.payload_kind), parsed.names[int(s.name_ref)])
                for s in parsed.steps
            ]
            self.assertEqual(steps, expected_steps[sub_idx])
            self.assertEqual(parsed.header.hw_geometry, geom)
            for t in parsed.tensors:
                self.assertEqual(int(t.layout_kind), int(ps.LayoutKind.RAW))

    def _assert_et_blob(self, model, cfg, policy, compiled, *, expect_compile_error=False):
        if expect_compile_error:
            with self.assertRaises(ValueError) as cm:
                compile_subgraph_to_delegate_blob(model, hw_config=cfg, fallback_policy=policy)
            self.assertIn("Resize", str(cm.exception))
            self.assertIn("cubic", str(cm.exception))
            return
        cpu_layers = [
            OpType(int(d.op_type)).name
            for d in compiled.lowered.layer_descs
            if not (int(d.flags) & int(LayerFlags.HW_ACCELERATED))
            and int(d.op_type) not in capabilities.BOUNDARY_PASS_LAYER_OPS
        ]
        if policy == "disabled" and cpu_layers:
            with self.assertRaises(ValueError) as cm:
                compile_subgraph_to_delegate_blob(model, hw_config=cfg, fallback_policy=policy)
            msg = str(cm.exception)
            self.assertIn("fallback_policy='disabled'", msg)
            for op_name in cpu_layers:
                self.assertIn(op_name, msg)
            return
        blob = compile_subgraph_to_delegate_blob(model, hw_config=cfg, fallback_policy=policy)
        version, flags, pkg = unpack_delegate_blob(blob)
        self.assertEqual(version, 1)
        self.assertEqual(flags & 0xFFFF, int(compiled.required_features))
        self.assertEqual((flags >> 16) & 0xFF, capabilities.fallback_policy_code(policy))
        self.assertEqual(pkg, compiled.pkg_bytes)
        parsed = ps.parse_v6_package(
            pkg,
            expected_hw_geometry=ps.hw_geometry_from_hw_config(cfg),
            feature_mask=int(cfg.feature_mask),
        )
        self.assertEqual(parsed.required_features, int(compiled.required_features))

    # -- Layer-level feature/fusion/plan flags ----------------------------------------------------

    def test_01_layer_level_plan_features_flags_and_layouts(self) -> None:
        cases = [
            (
                "conv1x1_relu_core",
                lambda: _build_conv_activation_model("Relu", kh=1, kw=1, pad=0),
                _CFG_CORE,
                HWFeature.CORE_BASE,
                [_layer_expect(OpType.CONV2D, True, _FLAGS_CONV_CORE, ActType.RELU,
                               ps.StepKind.COMPUTE_HW, ps.EngineId.TILE, ps.PayloadKind.NONE)],
                IO_LAYOUT_NCHW, DType.INT8,
            ),
            (
                "conv1x1_clip_core",
                lambda: _build_conv_activation_model("Clip", kh=1, kw=1, pad=0),
                _CFG_CORE,
                HWFeature.CORE_BASE,
                [_layer_expect(OpType.CONV2D, True, _FLAGS_CONV_CORE, ActType.CLAMP,
                               ps.StepKind.COMPUTE_HW, ps.EngineId.TILE, ps.PayloadKind.NONE)],
                IO_LAYOUT_NCHW, DType.INT8,
            ),
            (
                "conv3x3_relu_cnn",
                lambda: _build_conv_activation_model("Relu", kh=3, kw=3, pad=1),
                _CFG_CNN,
                HWFeature.SPATIAL2D,
                [_layer_expect(OpType.CONV2D, True, _FLAGS_CONV_SPATIAL, ActType.RELU,
                               ps.StepKind.COMPUTE_HW, ps.EngineId.TILE, ps.PayloadKind.NONE)],
                IO_LAYOUT_NCHW, DType.INT8,
            ),
            (
                "conv3x3_clip_cnn",
                lambda: _build_conv_activation_model("Clip", kh=3, kw=3, pad=1),
                _CFG_CNN,
                HWFeature.SPATIAL2D,
                [_layer_expect(OpType.CONV2D, True, _FLAGS_CONV_SPATIAL, ActType.CLAMP,
                               ps.StepKind.COMPUTE_HW, ps.EngineId.TILE, ps.PayloadKind.NONE)],
                IO_LAYOUT_NCHW, DType.INT8,
            ),
            (
                "matmul_add_bias_core",
                _build_matmul_add_bias_model,
                _CFG_CORE,
                HWFeature.CORE_BASE,
                [_layer_expect(OpType.GEMM, True, _FLAGS_CONV_CORE, ActType.NONE,
                               ps.StepKind.COMPUTE_HW, ps.EngineId.TILE, ps.PayloadKind.GEMM)],
                IO_LAYOUT_RAW, DType.INT8,
            ),
            (
                "standalone_relu_cnn",
                lambda: _build_standalone_activation_model("Relu"),
                _CFG_CNN,
                HWFeature.POINTWISE,
                [_layer_expect(OpType.LUT_ACT, True, _FLAGS_HW_ONLY, ActType.NONE,
                               ps.StepKind.COMPUTE_HW, ps.EngineId.POINTWISE, ps.PayloadKind.NONE)],
                IO_LAYOUT_NCHW, DType.INT8,
            ),
            (
                "standalone_relu_core",
                lambda: _build_standalone_activation_model("Relu"),
                _CFG_CORE,
                HWFeature.CORE_BASE,
                [_layer_expect(OpType.LUT_ACT, False, 0, ActType.NONE,
                               ps.StepKind.COMPUTE_CPU, ps.EngineId.CPU, ps.PayloadKind.NONE)],
                IO_LAYOUT_NCHW, DType.INT8,
            ),
            (
                "standalone_add_cnn",
                _build_standalone_add_model,
                _CFG_CNN,
                HWFeature.POINTWISE,
                [_layer_expect(OpType.ELEMWISE_ADD, True, _FLAGS_HW_ONLY, ActType.NONE,
                               ps.StepKind.COMPUTE_HW, ps.EngineId.POINTWISE, ps.PayloadKind.NONE)],
                IO_LAYOUT_NCHW, DType.INT8,
            ),
            (
                "uint8_conv_relu_core",
                lambda: _build_conv_activation_model(
                    "Relu", kh=3, kw=3, pad=1, act_dtype=DType.UINT8
                ),
                _CFG_CORE,
                HWFeature.CORE_BASE,
                [_layer_expect(OpType.CONV2D, False, _FLAGS_CPU_CONV, ActType.RELU,
                               ps.StepKind.COMPUTE_CPU, ps.EngineId.CPU, ps.PayloadKind.NONE)],
                IO_LAYOUT_NCHW, DType.UINT8,
            ),
            (
                "uint8_conv_relu_cnn",
                lambda: _build_conv_activation_model(
                    "Relu", kh=3, kw=3, pad=1, act_dtype=DType.UINT8
                ),
                _CFG_CNN,
                HWFeature.CNN,
                [_layer_expect(OpType.CONV2D, True, _FLAGS_CONV_SPATIAL, ActType.RELU,
                               ps.StepKind.COMPUTE_HW, ps.EngineId.TILE, ps.PayloadKind.NONE)],
                IO_LAYOUT_NCHW, DType.UINT8,
            ),
            (
                "conv_prelu_conv_cnn",
                _build_conv_prelu_conv_model,
                _CFG_CNN,
                HWFeature.SPATIAL2D,
                [
                    _layer_expect(OpType.CONV2D, True, _FLAGS_CONV_SPATIAL, ActType.RELU,
                                  ps.StepKind.COMPUTE_HW, ps.EngineId.TILE, ps.PayloadKind.NONE),
                    _layer_expect(OpType.PRELU, False, 0, ActType.NONE,
                                  ps.StepKind.COMPUTE_CPU, ps.EngineId.CPU, ps.PayloadKind.NONE),
                    _layer_expect(OpType.CONV2D, True, _FLAGS_CONV_SPATIAL, ActType.RELU,
                                  ps.StepKind.COMPUTE_HW, ps.EngineId.TILE, ps.PayloadKind.NONE),
                ],
                IO_LAYOUT_NCHW, DType.INT8,
            ),
        ]

        for name, build, cfg, expected_req, expected_layers, io_layout, io_dtype in cases:
            with self.subTest(case=name):
                model = build()
                comp = compile_onnx_to_package(model, hw_config=cfg)
                geom = ps.hw_geometry_from_hw_config(cfg)
                self.assertEqual(int(comp.required_features), int(expected_req))
                self.assertEqual(comp.header.required_feature_mask, int(expected_req))
                self.assertEqual(comp.parsed.header.hw_geometry, geom)
                self.assertEqual(comp.parsed.required_features, int(expected_req))
                parsed = ps.parse_v6_package(
                    comp.pkg_bytes, expected_hw_geometry=geom, feature_mask=int(cfg.feature_mask)
                )
                self.assertEqual(int(parsed.required_features), int(expected_req))
                self.assertEqual(int(parsed.header.hw_geometry.hash), int(geom.hash))
                self.assertEqual(len(comp.lowered.layer_descs), len(expected_layers))
                self.assertEqual(len(parsed.steps), len(expected_layers))
                self.assertEqual(len(comp.lowered.layer_names), len(expected_layers))

                for i, (desc, step, exp) in enumerate(
                    zip(comp.lowered.layer_descs, parsed.steps, expected_layers)
                ):
                    op, hw, flags, act, kind, engine, payload = exp
                    with self.subTest(case=name, layer=i):
                        self.assertEqual(int(desc.op_type), int(op))
                        self.assertEqual(int(desc.flags), flags)
                        self.assertEqual(
                            bool(int(desc.flags) & int(LayerFlags.HW_ACCELERATED)), hw
                        )
                        self.assertEqual(int(desc.act_type), act)
                        self.assertEqual(
                            parsed.names[int(step.name_ref)], comp.lowered.layer_names[i]
                        )
                        self.assertEqual(int(step.kind), int(kind))
                        self.assertEqual(int(step.engine_id), int(engine))
                        self.assertEqual(int(step.payload_kind), int(payload))
                        self.assertEqual(
                            int(step.source_op_index),
                            int(comp.lowered.layer_source_op_indices[i]),
                        )
                        flag_req = capabilities.required_feature_for_layer_flag(int(desc.flags))
                        self.assertEqual(int(flag_req) & ~int(expected_req), 0)
                        if hw:
                            layer_req = capabilities.required_features_for_layer(
                                comp.lowered.effective_layers[i]
                            )
                            self.assertIsNotNone(layer_req)
                            self.assertEqual(int(layer_req) & ~int(expected_req), 0)

                for tensor in parsed.tensors:
                    self.assertEqual(int(tensor.layout_kind), int(ps.LayoutKind.RAW))

                io = comp.io_bindings
                self.assertEqual(len(io), 2)
                in_r = next(r for r in io if int(r.direction) == IO_DIR_INPUT)
                out_r = next(r for r in io if int(r.direction) == IO_DIR_OUTPUT)
                self.assertEqual(in_r.name, "X")
                self.assertEqual(int(in_r.layout), int(io_layout))
                self.assertEqual(int(out_r.layout), int(io_layout))
                self.assertEqual(int(in_r.dtype), int(io_dtype))
                self.assertEqual(int(out_r.dtype), int(io_dtype))
                self.assertGreater(int(in_r.byte_size), 0)
                self.assertGreater(int(out_r.byte_size), 0)

                # Package schema parity for the emitted required_features/hw_geometry fields.
                if int(expected_req) != 0:
                    with self.assertRaises(ps.PlanValidationError) as cm_f:
                        ps.parse_v6_package(
                            comp.pkg_bytes,
                            expected_hw_geometry=geom,
                            feature_mask=0,
                        )
                    self.assertEqual(cm_f.exception.code, ps.LP_ERR_HW_CAPS_MISMATCH)
                other_geom = ps.hw_geometry_from_hw_config(
                    HardwareConfig(features=cfg.features, onchip_arena_bytes=0)
                )
                with self.assertRaises(ps.PlanValidationError) as cm_g:
                    ps.parse_v6_package(
                        comp.pkg_bytes,
                        expected_hw_geometry=other_geom,
                        feature_mask=int(cfg.feature_mask),
                    )
                self.assertEqual(cm_g.exception.code, ps.LP_ERR_HW_CAPS_MISMATCH)

        # Capability dtype/feature gate used for the UINT8 Conv classification.
        self.assertFalse(capabilities.onnx_op_dtype_supported("Conv", DType.UINT8, "CORE_BASE"))
        self.assertTrue(capabilities.onnx_op_dtype_supported("Conv", DType.UINT8, "CNN"))
        with self.assertRaises(capabilities.CapabilityError) as cm:
            capabilities.validate_operator_features(
                OpType.CONV2D, "CORE_BASE",
                in_dtype=DType.UINT8, w_dtype=DType.UINT8, out_dtype=DType.UINT8,
            )
        self.assertEqual(cm.exception.code, capabilities.ERROR_CODE_HW_CAPS_MISMATCH)
        self.assertEqual(cm.exception.details["missing_features"], int(HWFeature.POINTWISE))

    def test_02_conv_activation_and_bias_fusion_parity(self) -> None:
        cases = [
            (
                "conv1x1_relu_core",
                lambda: _build_conv_activation_model("Relu", kh=1, kw=1, pad=0),
                _CFG_CORE, "Relu", 0, "epilogue_activation",
            ),
            (
                "conv1x1_clip_core",
                lambda: _build_conv_activation_model("Clip", kh=1, kw=1, pad=0),
                _CFG_CORE, "Clip", 0, "epilogue_activation",
            ),
            (
                "conv3x3_relu_cnn",
                lambda: _build_conv_activation_model("Relu", kh=3, kw=3, pad=1),
                _CFG_CNN, "Relu", int(HWFeature.SPATIAL2D), "epilogue_activation",
            ),
            (
                "conv3x3_clip_cnn",
                lambda: _build_conv_activation_model("Clip", kh=3, kw=3, pad=1),
                _CFG_CNN, "Clip", int(HWFeature.SPATIAL2D), "epilogue_activation",
            ),
        ]
        for name, build, cfg, act_op, exp_req, exp_kind in cases:
            with self.subTest(case=name):
                model = build()
                comp = compile_onnx_to_package(model, hw_config=cfg)
                self.assertEqual(int(comp.required_features), exp_req)
                self.assertEqual(len(comp.lowered.layer_descs), 1)
                self.assertEqual(int(comp.lowered.layer_descs[0].op_type), int(OpType.CONV2D))
                self.assertEqual(
                    int(comp.lowered.layer_descs[0].act_type),
                    int(ActType.CLAMP if act_op == "Clip" else ActType.RELU),
                )

                part, diag, meta, custom_nodes = self._partition(model, cfg, "disabled")
                contexts = self._assert_node_decisions_match(model, cfg, "disabled", diag)
                self.assertEqual(meta["custom_subgraphs"], 1)
                self.assertEqual(meta["cpu_nodes"], 0)
                conv_diag = next(d for d in diag if d["op_type"] == "Conv")
                act_diag = next(d for d in diag if d["op_type"] == act_op)
                self.assertEqual(conv_diag["action"], "delegated")
                self.assertEqual(conv_diag["decision_reason_code"], "eligible_hw")
                self.assertFalse(conv_diag["fused_core_base"])
                self.assertTrue(conv_diag["hw_capable"])
                self.assertEqual(act_diag["action"], "delegated")
                self.assertEqual(act_diag["decision_reason_code"], "eligible_core_base_fusion")
                self.assertTrue(act_diag["fused_core_base"])
                self.assertTrue(act_diag["hw_capable"])
                self.assertEqual(
                    capabilities.core_base_fusion_kind(
                        act_op, fusion_context=contexts[next(
                            i for i, n in enumerate(model.graph.node) if n.op_type == act_op
                        )]
                    ),
                    exp_kind,
                )
                self._assert_custom_package(
                    custom_nodes,
                    cfg,
                    exp_req,
                    [[(
                        int(ps.StepKind.COMPUTE_HW),
                        int(ps.EngineId.TILE),
                        int(ps.PayloadKind.NONE),
                        "conv0",
                    )]],
                )
                self._assert_et_blob(model, cfg, "disabled", comp)

        # Add bias fusion into MatMul -> GEMM on CORE_BASE.
        model = _build_matmul_add_bias_model()
        comp = compile_onnx_to_package(model, hw_config=_CFG_CORE)
        self.assertEqual(int(comp.required_features), int(HWFeature.CORE_BASE))
        self.assertEqual(len(comp.lowered.layer_descs), 1)
        self.assertEqual(int(comp.lowered.layer_descs[0].op_type), int(OpType.GEMM))
        self.assertEqual(int(comp.lowered.layer_descs[0].act_type), int(ActType.NONE))
        self.assertEqual(int(comp.lowered.layer_descs[0].flags), _FLAGS_CONV_CORE)
        self.assertEqual(int(comp.parsed.steps[0].payload_kind), int(ps.PayloadKind.GEMM))

        part, diag, meta, custom_nodes = self._partition(model, _CFG_CORE, "disabled")
        contexts = self._assert_node_decisions_match(model, _CFG_CORE, "disabled", diag)
        self.assertEqual(meta["custom_subgraphs"], 1)
        self.assertEqual(meta["cpu_nodes"], 0)
        mm_diag = next(d for d in diag if d["op_type"] == "MatMul")
        add_diag = next(d for d in diag if d["op_type"] == "Add")
        self.assertEqual(mm_diag["action"], "delegated")
        self.assertEqual(mm_diag["decision_reason_code"], "eligible_hw")
        self.assertEqual(add_diag["action"], "delegated")
        self.assertEqual(add_diag["decision_reason_code"], "eligible_core_base_fusion")
        self.assertTrue(add_diag["fused_core_base"])
        add_idx = next(i for i, n in enumerate(model.graph.node) if n.op_type == "Add")
        self.assertEqual(
            capabilities.core_base_fusion_kind("Add", fusion_context=contexts[add_idx]),
            "bias_add",
        )
        step_name = comp.parsed.names[int(comp.parsed.steps[0].name_ref)]
        self._assert_custom_package(
            custom_nodes,
            _CFG_CORE,
            0,
            [[(
                int(ps.StepKind.COMPUTE_HW),
                int(ps.EngineId.TILE),
                int(ps.PayloadKind.GEMM),
                step_name,
            )]],
        )
        self._assert_et_blob(model, _CFG_CORE, "disabled", comp)

    def test_03_standalone_disabled_auto_cpu_and_feature_mask_admission(self) -> None:
        # Standalone Relu / Add on CORE_BASE: capability requires POINTWISE -> CPU fallback.
        for op_type, build, compiled_cpu_layer in (
            ("Relu", lambda: _build_standalone_activation_model("Relu"), "L0:LUT_ACT"),
            ("Add", _build_standalone_add_model, "L0:ELEMWISE_ADD"),
        ):
            with self.subTest(op=op_type):
                model = build()
                comp = compile_onnx_to_package(model, hw_config=_CFG_CORE)
                self.assertEqual(int(comp.required_features), 0)
                desc = comp.lowered.layer_descs[0]
                self.assertFalse(bool(int(desc.flags) & int(LayerFlags.HW_ACCELERATED)))
                self.assertEqual(int(comp.parsed.steps[0].kind), int(ps.StepKind.COMPUTE_CPU))
                self.assertEqual(int(comp.parsed.steps[0].engine_id), int(ps.EngineId.CPU))

                part, diag, meta, custom_nodes = self._partition(model, _CFG_CORE, "disabled")
                self._assert_node_decisions_match(model, _CFG_CORE, "disabled", diag)
                self.assertEqual(meta["custom_subgraphs"], 0)
                self.assertEqual(custom_nodes, [])
                key = next(d for d in diag if d["op_type"] == op_type)
                self.assertEqual(key["action"], "cpu")
                self.assertEqual(key["reason_code"], "requires_pointwise_or_fusion")
                self.assertEqual(key["decision_reason_code"], "requires_pointwise_or_fusion")
                self.assertEqual(key["constraint"], "core_base_fusion")
                self.assertFalse(key["eligible"])
                self.assertFalse(key["hw_capable"])
                self.assertFalse(key["fused_core_base"])
                self.assertEqual(key["required_features"], int(HWFeature.POINTWISE))
                self.assertEqual(key["missing_features"], int(HWFeature.POINTWISE))
                self._assert_et_blob(model, _CFG_CORE, "disabled", comp)

                part_a, diag_a, meta_a, custom_a = self._partition(model, _CFG_CORE, "auto_cpu")
                self._assert_node_decisions_match(model, _CFG_CORE, "auto_cpu", diag_a)
                self.assertEqual(meta_a["custom_subgraphs"], 1)
                self.assertEqual(meta_a["cpu_nodes"], 0)
                key_a = next(d for d in diag_a if d["op_type"] == op_type)
                self.assertEqual(key_a["action"], "delegated")
                self.assertEqual(key_a["decision_reason_code"], "eligible_auto_cpu")
                self.assertTrue(key_a["eligible"])
                self.assertFalse(key_a["hw_capable"])
                self.assertEqual(key_a["missing_features"], int(HWFeature.POINTWISE))
                step_name = comp.parsed.names[int(comp.parsed.steps[0].name_ref)]
                self._assert_custom_package(
                    custom_a,
                    _CFG_CORE,
                    0,
                    [[(
                        int(ps.StepKind.COMPUTE_CPU),
                        int(ps.EngineId.CPU),
                        int(ps.PayloadKind.NONE),
                        step_name,
                    )]],
                    policy="auto_cpu",
                )
                self._assert_et_blob(model, _CFG_CORE, "auto_cpu", comp)

                # With POINTWISE present, the same standalone op is direct HW.
                comp_cnn = compile_onnx_to_package(model, hw_config=_CFG_CNN)
                self.assertEqual(int(comp_cnn.required_features), int(HWFeature.POINTWISE))
                self.assertEqual(
                    int(comp_cnn.parsed.steps[0].kind), int(ps.StepKind.COMPUTE_HW)
                )
                self.assertEqual(
                    int(comp_cnn.parsed.steps[0].engine_id), int(ps.EngineId.POINTWISE)
                )
                part_c, diag_c, meta_c, custom_c = self._partition(model, _CFG_CNN, "disabled")
                self._assert_node_decisions_match(model, _CFG_CNN, "disabled", diag_c)
                self.assertEqual(meta_c["custom_subgraphs"], 1)
                key_c = next(d for d in diag_c if d["op_type"] == op_type)
                self.assertEqual(key_c["action"], "delegated")
                self.assertEqual(key_c["decision_reason_code"], "eligible_hw")
                self.assertTrue(key_c["hw_capable"])
                self.assertEqual(key_c["required_features"], int(HWFeature.POINTWISE))
                step_name_c = comp_cnn.parsed.names[int(comp_cnn.parsed.steps[0].name_ref)]
                self._assert_custom_package(
                    custom_c,
                    _CFG_CNN,
                    1,
                    [[(
                        int(ps.StepKind.COMPUTE_HW),
                        int(ps.EngineId.POINTWISE),
                        int(ps.PayloadKind.NONE),
                        step_name_c,
                    )]],
                )
                self._assert_et_blob(model, _CFG_CNN, "disabled", comp_cnn)

    def test_04_cpu_only_op_disabled_auto_cpu_boundary_split_parity(self) -> None:
        model = _build_conv_prelu_conv_model()
        comp = compile_onnx_to_package(model, hw_config=_CFG_CNN)
        self.assertEqual(int(comp.required_features), int(HWFeature.SPATIAL2D))
        self.assertEqual(
            [int(d.op_type) for d in comp.lowered.layer_descs],
            [int(OpType.CONV2D), int(OpType.PRELU), int(OpType.CONV2D)],
        )
        self.assertEqual(
            [bool(int(d.flags) & int(LayerFlags.HW_ACCELERATED))
             for d in comp.lowered.layer_descs],
            [True, False, True],
        )
        self.assertEqual(
            [int(s.kind) for s in comp.parsed.steps],
            [
                int(ps.StepKind.COMPUTE_HW),
                int(ps.StepKind.COMPUTE_CPU),
                int(ps.StepKind.COMPUTE_HW),
            ],
        )

        # disabled: split around PRelu into two pure-HW custom subgraphs.
        part, diag, meta, custom_nodes = self._partition(model, _CFG_CNN, "disabled")
        contexts = self._assert_node_decisions_match(model, _CFG_CNN, "disabled", diag)
        self.assertEqual(meta["custom_subgraphs"], 2)
        self.assertEqual(meta["cpu_nodes"], 1)
        self.assertEqual(
            [n.op_type for n in part.graph.node],
            [LITENPU_CUSTOM_OP_NAME, "PRelu", LITENPU_CUSTOM_OP_NAME],
        )
        prelu_d = next(d for d in diag if d["op_type"] == "PRelu")
        self.assertEqual(prelu_d["action"], "cpu")
        self.assertEqual(prelu_d["reason_code"], "cpu_only_op")
        self.assertEqual(prelu_d["decision_reason_code"], "cpu_only_op")
        self.assertEqual(prelu_d["constraint"], "cpu_fallback")
        self.assertFalse(prelu_d["eligible"])
        self.assertFalse(prelu_d["hw_capable"])
        for d in diag:
            if d["op_type"] == "Relu":
                self.assertEqual(d["action"], "delegated")
                self.assertEqual(d["decision_reason_code"], "eligible_core_base_fusion")
                self.assertTrue(d["fused_core_base"])
                relu_idx = next(
                    i for i, n in enumerate(model.graph.node) if n.name == d["name"]
                )
                self.assertEqual(
                    capabilities.core_base_fusion_kind(
                        "Relu", fusion_context=contexts[relu_idx]
                    ),
                    "epilogue_activation",
                )
        conv_names = [
            comp.parsed.names[int(s.name_ref)]
            for s in comp.parsed.steps
            if int(s.kind) == int(ps.StepKind.COMPUTE_HW)
        ]
        self._assert_custom_package(
            custom_nodes,
            _CFG_CNN,
            2,
            [
                [(int(ps.StepKind.COMPUTE_HW), int(ps.EngineId.TILE),
                  int(ps.PayloadKind.NONE), conv_names[0])],
                [(int(ps.StepKind.COMPUTE_HW), int(ps.EngineId.TILE),
                  int(ps.PayloadKind.NONE), conv_names[1])],
            ],
        )
        self._assert_et_blob(model, _CFG_CNN, "disabled", comp)

        # auto_cpu: one custom subgraph includes the CPU fallback PRelu layer.
        part_a, diag_a, meta_a, custom_a = self._partition(model, _CFG_CNN, "auto_cpu")
        self._assert_node_decisions_match(model, _CFG_CNN, "auto_cpu", diag_a)
        self.assertEqual(meta_a["custom_subgraphs"], 1)
        self.assertEqual(meta_a["cpu_nodes"], 0)
        self.assertEqual([n.op_type for n in part_a.graph.node], [LITENPU_CUSTOM_OP_NAME])
        prelu_a = next(d for d in diag_a if d["op_type"] == "PRelu")
        self.assertEqual(prelu_a["action"], "delegated")
        self.assertEqual(prelu_a["decision_reason_code"], "eligible_auto_cpu")
        self.assertTrue(prelu_a["eligible"])
        self.assertFalse(prelu_a["hw_capable"])
        expected_steps = []
        for i, step in enumerate(comp.parsed.steps):
            expected_steps.append((
                int(step.kind),
                int(step.engine_id),
                int(step.payload_kind),
                comp.parsed.names[int(step.name_ref)],
            ))
        self._assert_custom_package(
            custom_a, _CFG_CNN, 2, [expected_steps], policy="auto_cpu"
        )
        self._assert_et_blob(model, _CFG_CNN, "auto_cpu", comp)

    def test_05_uint8_unsupported_dtype_compiler_partitioner_parity(self) -> None:
        model = _build_conv_activation_model(
            "Relu", kh=3, kw=3, pad=1, act_dtype=DType.UINT8
        )
        comp_core = compile_onnx_to_package(model, hw_config=_CFG_CORE)
        desc_core = comp_core.lowered.layer_descs[0]
        self.assertEqual(int(comp_core.required_features), int(HWFeature.CORE_BASE))
        self.assertFalse(bool(int(desc_core.flags) & int(LayerFlags.HW_ACCELERATED)))
        self.assertEqual(int(desc_core.flags), _FLAGS_CPU_CONV)
        self.assertEqual(int(comp_core.parsed.steps[0].kind), int(ps.StepKind.COMPUTE_CPU))
        self.assertEqual(int(comp_core.parsed.steps[0].engine_id), int(ps.EngineId.CPU))

        part, diag, meta, custom_nodes = self._partition(model, _CFG_CORE, "disabled")
        self._assert_node_decisions_match(model, _CFG_CORE, "disabled", diag)
        self.assertEqual(meta["custom_subgraphs"], 0)
        self.assertEqual(custom_nodes, [])
        conv_d = next(d for d in diag if d["op_type"] == "Conv")
        self.assertEqual(conv_d["action"], "cpu")
        self.assertEqual(conv_d["reason_code"], "disabled_cpu_fallback_layer")
        self.assertEqual(conv_d["decision_reason_code"], "eligible_hw")
        self.assertEqual(conv_d["detail"], "L0:CONV2D")
        self._assert_et_blob(model, _CFG_CORE, "disabled", comp_core)

        part_a, diag_a, meta_a, custom_a = self._partition(model, _CFG_CORE, "auto_cpu")
        self._assert_node_decisions_match(model, _CFG_CORE, "auto_cpu", diag_a)
        self.assertEqual(meta_a["custom_subgraphs"], 1)
        conv_a = next(d for d in diag_a if d["op_type"] == "Conv")
        self.assertEqual(conv_a["action"], "delegated")
        self.assertEqual(conv_a["decision_reason_code"], "eligible_hw")
        act_a = next(d for d in diag_a if d["op_type"] == "Relu")
        self.assertEqual(act_a["action"], "delegated")
        self.assertEqual(act_a["decision_reason_code"], "eligible_core_base_fusion")
        self.assertTrue(act_a["fused_core_base"])
        step_name_core = comp_core.parsed.names[int(comp_core.parsed.steps[0].name_ref)]
        self._assert_custom_package(
            custom_a,
            _CFG_CORE,
            0,
            [[(
                int(ps.StepKind.COMPUTE_CPU),
                int(ps.EngineId.CPU),
                int(ps.PayloadKind.NONE),
                step_name_core,
            )]],
            policy="auto_cpu",
        )
        self._assert_et_blob(model, _CFG_CORE, "auto_cpu", comp_core)

        comp_cnn = compile_onnx_to_package(model, hw_config=_CFG_CNN)
        desc_cnn = comp_cnn.lowered.layer_descs[0]
        self.assertEqual(int(comp_cnn.required_features), int(HWFeature.CNN))
        self.assertTrue(bool(int(desc_cnn.flags) & int(LayerFlags.HW_ACCELERATED)))
        self.assertEqual(int(desc_cnn.flags), _FLAGS_CONV_SPATIAL)
        self.assertEqual(int(comp_cnn.parsed.steps[0].kind), int(ps.StepKind.COMPUTE_HW))
        self.assertEqual(int(comp_cnn.parsed.steps[0].engine_id), int(ps.EngineId.TILE))

        part_c, diag_c, meta_c, custom_c = self._partition(model, _CFG_CNN, "disabled")
        self._assert_node_decisions_match(model, _CFG_CNN, "disabled", diag_c)
        self.assertEqual(meta_c["custom_subgraphs"], 1)
        conv_c = next(d for d in diag_c if d["op_type"] == "Conv")
        self.assertEqual(conv_c["action"], "delegated")
        self.assertEqual(conv_c["decision_reason_code"], "eligible_hw")
        step_name_cnn = comp_cnn.parsed.names[int(comp_cnn.parsed.steps[0].name_ref)]
        self._assert_custom_package(
            custom_c,
            _CFG_CNN,
            3,
            [[(
                int(ps.StepKind.COMPUTE_HW),
                int(ps.EngineId.TILE),
                int(ps.PayloadKind.NONE),
                step_name_cnn,
            )]],
        )
        self._assert_et_blob(model, _CFG_CNN, "disabled", comp_cnn)

    def test_06_unsupported_attr_compiler_and_partitioner_deterministic_reject(self) -> None:
        model = _build_invalid_resize_model()
        with self.assertRaises(ValueError) as cm_comp:
            compile_onnx_to_package(model, hw_config=_CFG_CNN)
        self.assertIn("Resize", str(cm_comp.exception))
        self.assertIn("cubic", str(cm_comp.exception))

        d_resize = capabilities.onnx_node_partition_decision(
            "Resize", _CFG_CNN, "disabled", attrs={"mode": "cubic"}
        )
        self.assertFalse(d_resize.eligible)
        self.assertFalse(d_resize.hw_capable)
        self.assertEqual(d_resize.reason_code, "unsupported_attr")
        self.assertEqual(d_resize.constraint, "resize_mode")

        for policy in ("disabled", "auto_cpu"):
            with self.subTest(policy=policy):
                part, diag, meta, custom_nodes = self._partition(model, _CFG_CNN, policy)
                self._assert_node_decisions_match(model, _CFG_CNN, policy, diag)
                self.assertEqual(meta["custom_subgraphs"], 0)
                self.assertEqual(custom_nodes, [])
                self.assertEqual([n.op_type for n in part.graph.node],
                                 [n.op_type for n in model.graph.node])
                rd = next(d for d in diag if d["op_type"] == "Resize")
                self.assertEqual(rd["action"], "cpu")
                self.assertEqual(rd["reason_code"], "unsupported_attr")
                self.assertEqual(rd["decision_reason_code"], "unsupported_attr")
                self.assertEqual(rd["constraint"], "resize_mode")
                self.assertEqual(rd["detail"], "cubic")
                self.assertFalse(rd["eligible"])
                self.assertFalse(rd["hw_capable"])
                self.assertFalse(can_partition_onnx_node(
                    next(n for n in model.graph.node if n.op_type == "Resize"),
                    hw_config=_CFG_CNN,
                    fallback_policy=policy,
                ))
                self._assert_et_blob(
                    model, _CFG_CNN, policy, None, expect_compile_error=True
                )


# Runtime C probe (public API + opt-in mock backend) --------------------------------------------

_RUNTIME_PROBE_C = r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "litenpu.h"

static uint8_t *read_file(const char *path, size_t *len_out)
{
    FILE *fp = fopen(path, "rb");
    long sz;
    uint8_t *buf;
    *len_out = 0u;
    if (fp == NULL) {
        return NULL;
    }
    if (fseek(fp, 0L, SEEK_END) != 0) {
        fclose(fp);
        return NULL;
    }
    sz = ftell(fp);
    if (sz < 0L) {
        fclose(fp);
        return NULL;
    }
    rewind(fp);
    buf = (uint8_t *)malloc((size_t)sz + 1u);
    if (buf == NULL) {
        fclose(fp);
        return NULL;
    }
    if (sz > 0L && fread(buf, 1u, (size_t)sz, fp) != (size_t)sz) {
        free(buf);
        fclose(fp);
        return NULL;
    }
    fclose(fp);
    *len_out = (size_t)sz;
    return buf;
}

static void make_view(
    litenpu_tensor_view_t    *view,
    const litenpu_io_info_t  *info,
    void                     *data)
{
    uint32_t d;
    litenpu_tensor_view_init(view);
    view->data = data;
    view->dtype = info->dtype;
    view->layout = (uint8_t)LITENPU_IO_LAYOUT_RAW;
    view->ndim = (uint32_t)info->ndim;
    for (d = 0u; d < (uint32_t)info->ndim && d < LITENPU_TENSOR_MAX_DIMS; ++d) {
        view->shape[d] = (int64_t)info->shape[d];
    }
    view->scale = 0.0f;
    view->zero_point = 0;
}

static void close_dev_model(
    litenpu_device_t *dev,
    litenpu_model_t  *model)
{
    if (model != NULL) {
        litenpu_model_destroy(model);
    }
    if (dev != NULL) {
        litenpu_close(dev);
    }
}

int main(int argc, char **argv)
{
    FILE *mf;
    char line[4096];
    int failures = 0;
    int cases = 0;

    if (argc != 2) {
        fprintf(stderr, "usage: %s <manifest.txt>\n", argv[0]);
        return 2;
    }
    mf = fopen(argv[1], "r");
    if (mf == NULL) {
        return 3;
    }
    while (fgets(line, sizeof(line), mf) != NULL) {
        char *tok[20];
        int nt = 0;
        char *p = line;
        size_t len = strlen(line);

        while (len > 0u && (line[len - 1u] == '\n' || line[len - 1u] == '\r')) {
            line[--len] = '\0';
        }
        if (len == 0u || line[0] == '#') {
            continue;
        }
        while (*p != '\0' && nt < 20) {
            while (*p == ' ' || *p == '\t') {
                ++p;
            }
            if (*p == '\0') {
                break;
            }
            tok[nt++] = p;
            while (*p != '\0' && *p != ' ' && *p != '\t') {
                ++p;
            }
            if (*p != '\0') {
                *p++ = '\0';
            }
        }
        if (nt == 0) {
            continue;
        }

        if (strcmp(tok[0], "RUN") == 0) {
            const char *uri = tok[1];
            const char *pkgp = tok[2];
            int pol = atoi(tok[3]);
            const char *inp = tok[4];
            const char *refp = tok[5];
            const char *tag = tok[6];
            uint32_t exp_req = (uint32_t)strtoul(tok[7], NULL, 0);
            uint32_t exp_total = (uint32_t)strtoul(tok[8], NULL, 0);
            uint32_t exp_hw = (uint32_t)strtoul(tok[9], NULL, 0);
            uint32_t exp_cpu = (uint32_t)strtoul(tok[10], NULL, 0);
            size_t plen = 0u, ilen = 0u, rlen = 0u;
            uint8_t *pkg = read_file(pkgp, &plen);
            uint8_t *in_data = read_file(inp, &ilen);
            uint8_t *ref = read_file(refp, &rlen);
            litenpu_device_t *dev = NULL;
            litenpu_model_t *model = NULL;
            litenpu_context_t *ctx = NULL;
            litenpu_model_cfg_t mcfg;
            litenpu_context_cfg_t ccfg;
            litenpu_model_info_t minfo;
            litenpu_io_info_t iinfo;
            litenpu_io_info_t oinfo;
            litenpu_tensor_view_t iv;
            litenpu_tensor_view_t ov;
            litenpu_run_stats_t stats;
            uint8_t *out = NULL;
            int rc = 0;
            int ok = 1;

            if (pkg == NULL || in_data == NULL || ref == NULL) {
                fprintf(stderr, "FAIL %s read\n", tag);
                failures++;
                goto done_run;
            }
            rc = litenpu_open_uri(uri, NULL, &dev);
            if (rc != LITENPU_OK || dev == NULL) {
                fprintf(stderr, "FAIL %s open rc=%d\n", tag, rc);
                failures++;
                ok = 0;
            }
            if (ok) {
                litenpu_model_cfg_init_default(&mcfg);
                mcfg.fallback_policy = (litenpu_fallback_policy_t)pol;
                rc = litenpu_model_load_buffer(dev, pkg, plen, &mcfg, &model);
                if (rc != LITENPU_OK || model == NULL) {
                    fprintf(stderr, "FAIL %s load rc=%d\n", tag, rc);
                    failures++;
                    ok = 0;
                }
            }
            if (ok) {
                memset(&minfo, 0, sizeof(minfo));
                rc = litenpu_model_get_info(model, &minfo);
                if (rc != LITENPU_OK ||
                    minfo.required_features != exp_req ||
                    minfo.num_layers != exp_total ||
                    minfo.num_inputs != 1u ||
                    minfo.num_outputs != 1u) {
                    fprintf(stderr,
                            "FAIL %s minfo rc=%d req=%u/%u layers=%u/%u io=%u/%u\n",
                            tag, rc, minfo.required_features, exp_req,
                            minfo.num_layers, exp_total, minfo.num_inputs, minfo.num_outputs);
                    failures++;
                    ok = 0;
                }
            }
            if (ok) {
                litenpu_context_cfg_init_default(&ccfg);
                ccfg.fallback_policy = (litenpu_fallback_policy_t)pol;
                rc = litenpu_model_create_context(model, &ccfg, &ctx);
                if (rc != LITENPU_OK || ctx == NULL) {
                    fprintf(stderr, "FAIL %s ctx rc=%d err=%s\n", tag, rc, litenpu_strerror(rc));
                    failures++;
                    ok = 0;
                }
            }
            if (ok) {
                rc = litenpu_model_get_input_info(model, 0u, &iinfo);
                if (rc == LITENPU_OK) {
                    rc = litenpu_model_get_output_info(model, 0u, &oinfo);
                }
                if (rc != LITENPU_OK ||
                    (size_t)iinfo.byte_size != ilen ||
                    (size_t)oinfo.byte_size != rlen) {
                    fprintf(stderr,
                            "FAIL %s io info rc=%d in=%u/%zu out=%u/%zu\n",
                            tag, rc, iinfo.byte_size, ilen, oinfo.byte_size, rlen);
                    failures++;
                    ok = 0;
                }
            }
            if (ok) {
                out = (uint8_t *)malloc(rlen > 0u ? rlen : 1u);
                if (out == NULL) {
                    failures++;
                    ok = 0;
                } else {
                    memset(out, 0xA5, rlen);
                    make_view(&iv, &iinfo, in_data);
                    make_view(&ov, &oinfo, out);
                    memset(&stats, 0, sizeof(stats));
                    rc = litenpu_context_run(ctx, &iv, 1u, &ov, 1u, &stats);
                    if (rc != LITENPU_OK) {
                        fprintf(stderr, "FAIL %s run rc=%d err=%s\n",
                                tag, rc, litenpu_context_last_error(ctx));
                        failures++;
                        ok = 0;
                    }
                }
            }
            if (ok) {
                if (stats.total_layers != exp_total ||
                    stats.hw_layers != exp_hw ||
                    stats.cpu_fallback_layers != exp_cpu ||
                    stats.logical_ops == 0ULL) {
                    fprintf(stderr,
                            "FAIL %s stats total=%u/%u hw=%u/%u cpu=%u/%u logical=%llu\n",
                            tag, stats.total_layers, exp_total, stats.hw_layers, exp_hw,
                            stats.cpu_fallback_layers, exp_cpu,
                            (unsigned long long)stats.logical_ops);
                    failures++;
                    ok = 0;
                }
            }
            if (ok && memcmp(out, ref, rlen) != 0) {
                fprintf(stderr, "FAIL %s 0-ULP mismatch\n", tag);
                failures++;
                ok = 0;
            }
            if (ok) {
                printf("PASS RUN tag=%s\n", tag);
            }
        done_run:
            free(out);
            if (ctx != NULL) {
                litenpu_context_destroy(ctx);
            }
            close_dev_model(dev, model);
            free(pkg);
            free(in_data);
            free(ref);
        } else if (strcmp(tok[0], "LOAD_REJECT") == 0) {
            const char *uri = tok[1];
            const char *pkgp = tok[2];
            int exp_rc = atoi(tok[3]);
            int exp_cause = atoi(tok[4]);
            const char *tag = tok[5];
            size_t plen = 0u;
            uint8_t *pkg = read_file(pkgp, &plen);
            litenpu_device_t *dev = NULL;
            litenpu_model_t *model = NULL;
            litenpu_load_diag_t diag;
            int rc = 0;
            int ok = 1;

            if (pkg == NULL) {
                fprintf(stderr, "FAIL %s read\n", tag);
                failures++;
                cases++;
                continue;
            }
            rc = litenpu_open_uri(uri, NULL, &dev);
            if (rc != LITENPU_OK || dev == NULL) {
                fprintf(stderr, "FAIL %s open rc=%d\n", tag, rc);
                failures++;
                ok = 0;
            }
            if (ok) {
                litenpu_load_diag_init(&diag);
                rc = litenpu_model_load_buffer_ex(dev, pkg, plen, NULL, &model, &diag);
                if (rc != exp_rc || model != NULL || diag.code != exp_rc) {
                    fprintf(stderr,
                            "FAIL %s LOAD_REJECT rc=%d exp=%d model=%p diag=%d\n",
                            tag, rc, exp_rc, (void *)model, diag.code);
                    failures++;
                    ok = 0;
                } else if (exp_cause >= 0 && (int)diag.cause != exp_cause) {
                    fprintf(stderr, "FAIL %s cause=%d exp=%d\n",
                            tag, (int)diag.cause, exp_cause);
                    failures++;
                    ok = 0;
                }
            }
            if (ok) {
                printf("PASS LOAD_REJECT tag=%s rc=%d cause=%d\n",
                       tag, exp_rc, (int)diag.cause);
            }
            close_dev_model(dev, model);
            free(pkg);
        } else if (strcmp(tok[0], "LOAD_OK") == 0) {
            const char *uri = tok[1];
            const char *pkgp = tok[2];
            const char *tag = tok[3];
            uint32_t exp_req = (uint32_t)strtoul(tok[4], NULL, 0);
            uint32_t exp_layers = (uint32_t)strtoul(tok[5], NULL, 0);
            size_t plen = 0u;
            uint8_t *pkg = read_file(pkgp, &plen);
            litenpu_device_t *dev = NULL;
            litenpu_model_t *model = NULL;
            litenpu_model_info_t minfo;
            int rc = 0;
            int ok = 1;

            if (pkg == NULL) {
                failures++;
                cases++;
                continue;
            }
            rc = litenpu_open_uri(uri, NULL, &dev);
            if (rc != LITENPU_OK || dev == NULL) {
                failures++;
                ok = 0;
            }
            if (ok) {
                rc = litenpu_model_load_buffer(dev, pkg, plen, NULL, &model);
                if (rc != LITENPU_OK || model == NULL) {
                    fprintf(stderr, "FAIL %s LOAD_OK rc=%d\n", tag, rc);
                    failures++;
                    ok = 0;
                }
            }
            if (ok) {
                memset(&minfo, 0, sizeof(minfo));
                rc = litenpu_model_get_info(model, &minfo);
                if (rc != LITENPU_OK ||
                    minfo.required_features != exp_req ||
                    minfo.num_layers != exp_layers) {
                    fprintf(stderr,
                            "FAIL %s LOAD_OK info req=%u/%u layers=%u/%u\n",
                            tag, minfo.required_features, exp_req,
                            minfo.num_layers, exp_layers);
                    failures++;
                    ok = 0;
                }
            }
            if (ok) {
                printf("PASS LOAD_OK tag=%s\n", tag);
            }
            close_dev_model(dev, model);
            free(pkg);
        } else if (strcmp(tok[0], "CTX_REJECT") == 0) {
            const char *uri = tok[1];
            const char *pkgp = tok[2];
            int pol = atoi(tok[3]);
            int exp_rc = atoi(tok[4]);
            const char *tag = tok[5];
            size_t plen = 0u;
            uint8_t *pkg = read_file(pkgp, &plen);
            litenpu_device_t *dev = NULL;
            litenpu_model_t *model = NULL;
            litenpu_context_t *ctx = NULL;
            litenpu_context_cfg_t ccfg;
            int rc = 0;
            int ok = 1;

            if (pkg == NULL) {
                failures++;
                cases++;
                continue;
            }
            rc = litenpu_open_uri(uri, NULL, &dev);
            if (rc != LITENPU_OK || dev == NULL) {
                failures++;
                ok = 0;
            }
            if (ok) {
                rc = litenpu_model_load_buffer(dev, pkg, plen, NULL, &model);
                if (rc != LITENPU_OK || model == NULL) {
                    fprintf(stderr, "FAIL %s load rc=%d\n", tag, rc);
                    failures++;
                    ok = 0;
                }
            }
            if (ok) {
                litenpu_context_cfg_init_default(&ccfg);
                ccfg.fallback_policy = (litenpu_fallback_policy_t)pol;
                rc = litenpu_model_create_context(model, &ccfg, &ctx);
                if (rc != exp_rc || ctx != NULL) {
                    fprintf(stderr, "FAIL %s CTX_REJECT rc=%d exp=%d ctx=%p\n",
                            tag, rc, exp_rc, (void *)ctx);
                    failures++;
                    ok = 0;
                }
            }
            if (ok) {
                printf("PASS CTX_REJECT tag=%s rc=%d\n", tag, exp_rc);
            }
            if (ctx != NULL) {
                litenpu_context_destroy(ctx);
            }
            close_dev_model(dev, model);
            free(pkg);
        } else {
            fprintf(stderr, "FAIL unknown command %s\n", tok[0]);
            failures++;
        }
        cases++;
    }
    fclose(mf);
    if (failures != 0) {
        fprintf(stderr, "FAIL total=%d failures=%d\n", cases, failures);
        return 1;
    }
    printf("PASS total=%d\n", cases);
    return 0;
}
"""


class TestThreeWayRuntimeMockConsistency(unittest.TestCase):
    """Public C runtime/mock acceptance, deterministic rejection, and 0-ULP consistency."""

    _probe: Path | None = None
    _driver_dir: Path | None = None
    _build_note: str = ""

    @classmethod
    def setUpClass(cls) -> None:
        cc = shutil.which(os.environ.get("CC", "").strip() or "gcc")
        if cc is None or shutil.which("make") is None:
            cls._build_note = "host C compiler / make unavailable"
            return
        work = _WORK_DIR / "runtime_mock"
        work.mkdir(parents=True, exist_ok=True)
        driver_dir = work / "driver_mock"
        env = get_tool_env(include_vivado=False)
        proc = subprocess.run(
            [
                "make", "-C", str(_REPO_ROOT / "driver"), "all",
                f"CC={cc}",
                f"OUT_DIR={driver_dir}",
                "LITENPU_ENABLE_MOCK_BACKEND=1",
                f"-j{os.cpu_count() or 4}",
            ],
            cwd=str(_REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )
        lib = driver_dir / "liblitenpu.a"
        if proc.returncode != 0 or not lib.is_file():
            cls._build_note = f"mock driver build failed:\n{proc.stdout}\n{proc.stderr}"
            return
        probe_src = work / "three_way_runtime_probe.c"
        probe_bin = work / "three_way_runtime_probe"
        probe_src.write_text(_RUNTIME_PROBE_C, encoding="utf-8")
        comp = subprocess.run(
            [
                cc, "-std=c99", "-O1", "-g", "-Wall", "-Wextra", "-Werror",
                f"-I{get_driver_include_dir()}", str(probe_src), str(lib),
                "-pthread", "-lm", "-o", str(probe_bin),
            ],
            cwd=str(_REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        if comp.returncode != 0 or not probe_bin.is_file():
            cls._build_note = f"runtime probe compile failed:\n{comp.stdout}\n{comp.stderr}"
            return
        cls._probe = probe_bin
        cls._driver_dir = driver_dir

    def _probe_or_fail(self) -> Path:
        if self._probe is None:
            if self._build_note and not self._build_note.startswith("host C compiler"):
                self.fail(self._build_note)
            self.skipTest(self._build_note or "runtime mock probe unavailable")
        return self._probe

    def _write_fixture(self, name: str, model, cfg: HardwareConfig, seed: int):
        comp = compile_onnx_to_package(model, hw_config=cfg)
        case_dir = _WORK_DIR / "runtime_mock" / "fixtures" / name
        case_dir.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(seed)
        shape = tuple(int(x) for x in (
            comp.graph_ir.input_nchw_shape or comp.graph_ir.input_tensor.shape
        ))
        x_fp = rng.uniform(-1.0, 1.0, size=shape).astype(np.float32)
        q_in = quantize_for_graph(comp.graph_ir, x_fp)
        in_rec = next(r for r in comp.io_bindings if int(r.direction) == IO_DIR_INPUT)
        out_rec = next(r for r in comp.io_bindings if int(r.direction) == IO_DIR_OUTPUT)
        self.assertEqual(int(q_in.nbytes), int(in_rec.byte_size))
        emu = GoldenTileEmulator(comp.pkg_bytes, hw_config=cfg)
        ref = np.ascontiguousarray(emu.run(q_in)).view(np.uint8).reshape(-1)
        self.assertEqual(int(ref.size), int(out_rec.byte_size))
        pkg_path = case_dir / "pkg.bin"
        in_path = case_dir / "in.bin"
        ref_path = case_dir / "ref.bin"
        pkg_path.write_bytes(comp.pkg_bytes)
        in_path.write_bytes(np.ascontiguousarray(q_in).view(np.uint8).reshape(-1).tobytes())
        ref_path.write_bytes(ref.tobytes())
        hw_layers = sum(
            1 for s in comp.parsed.steps if int(s.kind) == int(ps.StepKind.COMPUTE_HW)
        )
        cpu_layers = sum(
            1 for s in comp.parsed.steps if int(s.kind) == int(ps.StepKind.COMPUTE_CPU)
        )
        return pkg_path, in_path, ref_path, comp, hw_layers, cpu_layers

    def test_01_runtime_mock_three_way_acceptance_rejection_and_0ulp(self) -> None:
        probe = self._probe_or_fail()
        fixtures: dict[str, tuple] = {}

        def fixture(name: str, build, cfg: HardwareConfig, seed: int):
            if name not in fixtures:
                fixtures[name] = self._write_fixture(name, build(), cfg, seed)
            return fixtures[name]

        manifest_lines: list[str] = []
        expected_run_tags: list[str] = []
        expected_reject_tags: list[str] = []
        expected_ok_tags: list[str] = []

        def add_run(tag: str, fixture_name: str, build, cfg, seed, uri: str, policy: int):
            pkg, inp, refp, comp, hw, cpu = fixture(fixture_name, build, cfg, seed)
            manifest_lines.append(
                f"RUN {uri} {pkg} {policy} {inp} {refp} {tag} "
                f"{int(comp.required_features)} {len(comp.parsed.steps)} {hw} {cpu}"
            )
            expected_run_tags.append(tag)

        add_run(
            "conv1x1_relu_core", "conv1x1_relu_core",
            lambda: _build_conv_activation_model("Relu", kh=1, kw=1, pad=0),
            _CFG_CORE, 101, _mock_uri(_CFG_CORE, 64), 1,
        )
        add_run(
            "conv1x1_clip_core", "conv1x1_clip_core",
            lambda: _build_conv_activation_model("Clip", kh=1, kw=1, pad=0),
            _CFG_CORE, 102, _mock_uri(_CFG_CORE, 64), 1,
        )
        add_run(
            "conv3x3_relu_cnn", "conv3x3_relu_cnn",
            lambda: _build_conv_activation_model("Relu", kh=3, kw=3, pad=1),
            _CFG_CNN, 103, "mock://?features=0x2&onchip_kb=64", 1,
        )
        add_run(
            "conv3x3_clip_cnn", "conv3x3_clip_cnn",
            lambda: _build_conv_activation_model("Clip", kh=3, kw=3, pad=1),
            _CFG_CNN, 104, "mock://?features=0x2&onchip_kb=64", 1,
        )
        add_run(
            "matmul_add_bias_core", "matmul_add_bias_core",
            _build_matmul_add_bias_model, _CFG_CORE, 105, _mock_uri(_CFG_CORE, 64), 1,
        )
        add_run(
            "standalone_relu_cnn", "standalone_relu_cnn",
            lambda: _build_standalone_activation_model("Relu"),
            _CFG_CNN, 106, "mock://?features=0x1&onchip_kb=64", 1,
        )
        add_run(
            "standalone_add_cnn", "standalone_add_cnn",
            _build_standalone_add_model, _CFG_CNN, 107,
            "mock://?features=0x1&onchip_kb=64", 1,
        )
        add_run(
            "standalone_relu_core_auto", "standalone_relu_core",
            lambda: _build_standalone_activation_model("Relu"),
            _CFG_CORE, 108, _mock_uri(_CFG_CORE, 64), 0,
        )
        add_run(
            "uint8_conv_cnn", "uint8_conv_cnn",
            lambda: _build_conv_activation_model(
                "Relu", kh=3, kw=3, pad=1, act_dtype=DType.UINT8
            ),
            _CFG_CNN, 109, "mock://?features=0x3&onchip_kb=64", 1,
        )
        add_run(
            "conv_prelu_conv_cnn_auto", "conv_prelu_conv_cnn",
            _build_conv_prelu_conv_model, _CFG_CNN, 110,
            "mock://?features=0x2&onchip_kb=64", 0,
        )
        # Regression: CORE_BASE 3x3 INT8 Conv+Relu emits IM2COL_NEEDED HW layer
        # whose execution requires executor CPU prepass materialization.
        add_run(
            "conv3x3_relu_core_im2col_prepass", "conv3x3_relu_core",
            lambda: _build_conv_activation_model("Relu", kh=3, kw=3, pad=1),
            _CFG_CORE, 112, _mock_uri(_CFG_CORE, 64), 1,
        )
        add_run(
            "conv3x3_relu_core_im2col_prepass_local", "conv3x3_relu_core",
            lambda: _build_conv_activation_model("Relu", kh=3, kw=3, pad=1),
            _CFG_CORE, 112, _mock_uri(_CFG_CORE, 64) + "&device_local=1", 1,
        )
        # Regression: UINT8 Conv CORE_BASE CPU-fallback auto_cpu execution.
        add_run(
            "uint8_conv_core_auto", "uint8_conv_core",
            lambda: _build_conv_activation_model(
                "Relu", kh=3, kw=3, pad=1, act_dtype=DType.UINT8
            ),
            _CFG_CORE, 111, _mock_uri(_CFG_CORE, 64), 0,
        )

        def add_load_reject(tag, fixture_name, build, cfg, seed, uri, exp_rc=-8, cause=3):
            pkg, *_rest = fixture(fixture_name, build, cfg, seed)
            manifest_lines.append(f"LOAD_REJECT {uri} {pkg} {exp_rc} {cause} {tag}")
            expected_reject_tags.append(tag)

        def add_load_ok(tag, fixture_name, build, cfg, seed, uri):
            pkg, _inp, _ref, comp, *_ = fixture(fixture_name, build, cfg, seed)
            manifest_lines.append(
                f"LOAD_OK {uri} {pkg} {tag} {int(comp.required_features)} "
                f"{len(comp.parsed.steps)}"
            )
            expected_ok_tags.append(tag)

        def add_ctx_reject(tag, fixture_name, build, cfg, seed, uri, policy, exp_rc=-8):
            pkg, *_rest = fixture(fixture_name, build, cfg, seed)
            manifest_lines.append(f"CTX_REJECT {uri} {pkg} {policy} {exp_rc} {tag}")
            expected_reject_tags.append(tag)

        # Feature-mask deterministic load rejects (-8 LITENPU_ERR_HW_CAPS_MISMATCH).
        add_load_reject(
            "conv3x3_missing_spatial_zero", "conv3x3_relu_cnn",
            lambda: _build_conv_activation_model("Relu", kh=3, kw=3, pad=1),
            _CFG_CNN, 103, "mock://?features=0x0&onchip_kb=64",
        )
        add_load_reject(
            "conv3x3_missing_spatial_pw", "conv3x3_relu_cnn",
            lambda: _build_conv_activation_model("Relu", kh=3, kw=3, pad=1),
            _CFG_CNN, 103, "mock://?features=0x1&onchip_kb=64",
        )
        add_load_reject(
            "standalone_relu_missing_pw", "standalone_relu_cnn",
            lambda: _build_standalone_activation_model("Relu"),
            _CFG_CNN, 106, "mock://?features=0x0&onchip_kb=64",
        )
        add_load_reject(
            "uint8_conv_missing_spatial", "uint8_conv_cnn",
            lambda: _build_conv_activation_model(
                "Relu", kh=3, kw=3, pad=1, act_dtype=DType.UINT8
            ),
            _CFG_CNN, 109, "mock://?features=0x1&onchip_kb=64",
        )
        add_load_reject(
            "prelu_missing_spatial", "conv_prelu_conv_cnn",
            _build_conv_prelu_conv_model, _CFG_CNN, 110,
            "mock://?features=0x1&onchip_kb=64",
        )
        # hw_geometry mismatch deterministic rejects (-8 cause=HW_CAPS_MISMATCH).
        add_load_reject(
            "conv3x3_geometry_mismatch_zero", "conv3x3_relu_cnn",
            lambda: _build_conv_activation_model("Relu", kh=3, kw=3, pad=1),
            _CFG_CNN, 103, "mock://?features=0x3&onchip_kb=0",
        )
        add_load_reject(
            "conv3x3_geometry_mismatch_32", "conv3x3_relu_cnn",
            lambda: _build_conv_activation_model("Relu", kh=3, kw=3, pad=1),
            _CFG_CNN, 103, "mock://?features=0x3&onchip_kb=32",
        )
        # CPU-fallback package loads (required_features CORE_BASE) but disabled policy rejects it.
        add_load_ok(
            "uint8_conv_core_load_ok", "uint8_conv_core",
            lambda: _build_conv_activation_model(
                "Relu", kh=3, kw=3, pad=1, act_dtype=DType.UINT8
            ),
            _CFG_CORE, 111, _mock_uri(_CFG_CORE, 64),
        )
        add_ctx_reject(
            "standalone_relu_core_ctx_disabled", "standalone_relu_core",
            lambda: _build_standalone_activation_model("Relu"),
            _CFG_CORE, 108, _mock_uri(_CFG_CORE, 64), 1,
        )
        add_ctx_reject(
            "uint8_conv_core_ctx_disabled", "uint8_conv_core",
            lambda: _build_conv_activation_model(
                "Relu", kh=3, kw=3, pad=1, act_dtype=DType.UINT8
            ),
            _CFG_CORE, 111, _mock_uri(_CFG_CORE, 64), 1,
        )
        add_ctx_reject(
            "prelu_ctx_disabled", "conv_prelu_conv_cnn",
            _build_conv_prelu_conv_model, _CFG_CNN, 110,
            "mock://?features=0x2&onchip_kb=64", 1,
        )

        manifest_path = _WORK_DIR / "runtime_mock" / "manifest.txt"
        manifest_path.write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")
        proc = subprocess.run(
            [str(probe), str(manifest_path)],
            env=get_tool_env(include_vivado=False),
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        self.assertEqual(
            proc.returncode, 0,
            f"Runtime three-way probe failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertEqual(proc.stdout.count("PASS RUN"), len(expected_run_tags))
        self.assertEqual(
            proc.stdout.count("PASS LOAD_REJECT"),
            sum(1 for line in manifest_lines if line.startswith("LOAD_REJECT ")),
        )
        self.assertEqual(
            proc.stdout.count("PASS LOAD_OK"),
            sum(1 for line in manifest_lines if line.startswith("LOAD_OK ")),
        )
        self.assertEqual(
            proc.stdout.count("PASS CTX_REJECT"),
            sum(1 for line in manifest_lines if line.startswith("CTX_REJECT ")),
        )
        self.assertIn(f"PASS total={len(manifest_lines)}", proc.stdout)
        for tag in expected_run_tags:
            self.assertIn(f"PASS RUN tag={tag}", proc.stdout)
        for tag in expected_reject_tags + expected_ok_tags:
            self.assertRegex(proc.stdout, rf"PASS (?:LOAD_REJECT|CTX_REJECT|LOAD_OK) tag={tag}\b")


if __name__ == "__main__":
    unittest.main()
