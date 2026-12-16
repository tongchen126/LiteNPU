#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause
#

"""Phase 4 regression tests: ExecuTorch Edge AOT partitioner, C++ backend & runtime."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import importlib.util
import operator
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import types
from typing import Any
import unittest

import numpy as np

from litenpu.common import HWFeature, HardwareConfig, get_build_dir, get_tool_env
from litenpu.compiler import compile_onnx_to_package
from litenpu.compiler.emulator import GoldenTileEmulator
from litenpu.driver import get_driver_include_dir
from test.harness.distributions import quantize_for_graph

_REPO_ROOT = Path(__file__).resolve().parents[1]

# ExecuTorch AOT/runtime test constants (host-side expected outputs + ET runner args).
_ET_MOCK_URI = "mock://?features=0x3&onchip_kb=64"
_ET_IN_CH = 16
_ET_OUT_CH = 16
_ET_REF_PATTERN_COUNT = 7
_ET_THREAD_COUNT = 4
_ET_ITER_COUNT = 20
_ET_INPUT_SCALE = 0.05
_ET_RUNNER_Q_TOL = 0.25
_ET_RUNNER_FP_TOL = 1e-4
_ET_RUNNER_FAIL_EXIT = 17


# Lightweight Mock FX / ExecuTorch Loader (runs without torch installed) --------------------------


class _FakeDType:
    def __init__(self, name: str):
        self.name = name

    def __repr__(self) -> str:
        return f"torch.{self.name}"


class _FakeVal:
    def __init__(self, shape: tuple[int, ...], dtype: _FakeDType):
        self.shape = tuple(shape)
        self.dtype = dtype


class _FakeInputKind(Enum):
    USER_INPUT = 1
    PARAMETER = 2
    BUFFER = 3
    CONSTANT_TENSOR = 4


@dataclass
class _FakeInputSpec:
    kind: _FakeInputKind
    arg: Any
    target: str


@dataclass
class _FakeArg:
    name: str


class _FakeGraphSignature:
    def __init__(self, input_specs: list[_FakeInputSpec]):
        self.input_specs = input_specs


class _FakeTarget:
    def __init__(self, name_str: str):
        self.__name__ = name_str

    def __repr__(self) -> str:
        return self.__name__


class _FakeNode:
    def __init__(
        self,
        op: str,
        name: str,
        target: Any,
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
        shape: tuple[int, ...] = (1, 16, 4, 4),
        dtype: _FakeDType | None = None,
    ):
        self.op = op
        self.name = name
        self.target = target
        self.args = args
        self.kwargs = dict(kwargs or {})
        self.meta: dict[str, Any] = {}
        if dtype is not None:
            self.meta["val"] = _FakeVal(shape, dtype)
        self.users: dict[_FakeNode, None] = {}

    def __repr__(self) -> str:
        return f"Node({self.name})"


class _FakeGraph:
    def __init__(self):
        self.nodes: list[_FakeNode] = []

    def add(self, node: _FakeNode) -> _FakeNode:
        self.nodes.append(node)
        self._register_users(node, node.args)
        return node

    def _register_users(self, user: _FakeNode, obj: Any) -> None:
        if isinstance(obj, _FakeNode):
            obj.users[user] = None
        elif isinstance(obj, (list, tuple)):
            for x in obj:
                self._register_users(user, x)


class _FakeTensor:
    def __init__(self, arr: np.ndarray):
        self._arr = np.asarray(arr)

    def detach(self) -> _FakeTensor:
        return self

    def cpu(self) -> _FakeTensor:
        return self

    def numpy(self) -> np.ndarray:
        return self._arr


class _FakeExportedProgram:
    def __init__(
        self,
        graph: _FakeGraph,
        input_specs: list[_FakeInputSpec],
        state_dict: dict[str, _FakeTensor] | None = None,
        constants: dict[str, _FakeTensor] | None = None,
    ):
        self.graph_module = types.SimpleNamespace(graph=graph)
        self.graph_signature = _FakeGraphSignature(input_specs)
        self.state_dict = dict(state_dict or {})
        self.constants = dict(constants or {})


def _load_mocked_aot_partitioner() -> tuple[Any, Any]:
    """Load `adapters/executorch/aot_partitioner.py` with isolated mock `torch`/`executorch`."""
    torch_mod = types.ModuleType("torch")
    torch_mod.dtype = _FakeDType
    torch_mod.float32 = _FakeDType("float32")
    torch_mod.float16 = _FakeDType("float16")
    torch_mod.bfloat16 = _FakeDType("bfloat16")
    torch_mod.int8 = _FakeDType("int8")
    torch_mod.uint8 = _FakeDType("uint8")
    torch_mod.int16 = _FakeDType("int16")
    torch_mod.int32 = _FakeDType("int32")
    torch_mod.int64 = _FakeDType("int64")
    torch_mod.bool = _FakeDType("bool")
    torch_mod.nn = types.SimpleNamespace(Module=object)

    fx_mod = types.ModuleType("torch.fx")
    fx_mod.Node = _FakeNode
    torch_mod.fx = fx_mod

    export_mod = types.ModuleType("torch.export")
    export_mod.ExportedProgram = _FakeExportedProgram
    torch_mod.export = export_mod
    gs_mod = types.ModuleType("torch.export.graph_signature")
    gs_mod.InputKind = _FakeInputKind
    export_mod.graph_signature = gs_mod

    class _BaseOpSupport:
        pass

    class _FakeCapPartitioner:
        def __init__(self, gm, op_support, allows_single_node_partition=True):
            self.gm = gm
            self.op_support = op_support

        def propose_partitions(self):
            nodes = [
                n for n in self.gm.graph.nodes
                if n.op == "call_function" and self.op_support.is_node_supported({}, n)
            ]
            if not nodes:
                return []
            return [types.SimpleNamespace(nodes=nodes)]

    os_mod = types.ModuleType("torch.fx.passes.operator_support")
    os_mod.OperatorSupportBase = _BaseOpSupport
    part_infra_mod = types.ModuleType("torch.fx.passes.infra.partitioner")
    part_infra_mod.CapabilityBasedPartitioner = _FakeCapPartitioner

    et_mod = types.ModuleType("executorch")
    exir_mod = types.ModuleType("executorch.exir")
    backend_mod = types.ModuleType("executorch.exir.backend")
    bd_mod = types.ModuleType("executorch.exir.backend.backend_details")
    cs_mod = types.ModuleType("executorch.exir.backend.compile_spec_schema")
    pt_mod = types.ModuleType("executorch.exir.backend.partitioner")
    utils_mod = types.ModuleType("executorch.exir.backend.utils")

    class _BackendDetails:
        pass

    @dataclass
    class _PreprocessResult:
        processed_bytes: bytes

    @dataclass
    class _CompileSpec:
        key: str
        value: bytes

    @dataclass
    class _DelegationSpec:
        backend_id: str
        compile_specs: list[_CompileSpec]

    class _Partitioner:
        pass

    @dataclass
    class _PartitionResult:
        tagged_exported_program: Any
        partition_tags: dict[str, Any]

    bd_mod.BackendDetails = _BackendDetails
    bd_mod.PreprocessResult = _PreprocessResult
    cs_mod.CompileSpec = _CompileSpec
    pt_mod.DelegationSpec = _DelegationSpec
    pt_mod.Partitioner = _Partitioner
    pt_mod.PartitionResult = _PartitionResult
    utils_mod.tag_constant_data = lambda ep: None

    fake_modules = {
        "torch": torch_mod,
        "torch.fx": fx_mod,
        "torch.export": export_mod,
        "torch.export.graph_signature": gs_mod,
        "torch.fx.passes": types.ModuleType("torch.fx.passes"),
        "torch.fx.passes.operator_support": os_mod,
        "torch.fx.passes.infra": types.ModuleType("torch.fx.passes.infra"),
        "torch.fx.passes.infra.partitioner": part_infra_mod,
        "executorch": et_mod,
        "executorch.exir": exir_mod,
        "executorch.exir.backend": backend_mod,
        "executorch.exir.backend.backend_details": bd_mod,
        "executorch.exir.backend.compile_spec_schema": cs_mod,
        "executorch.exir.backend.partitioner": pt_mod,
        "executorch.exir.backend.utils": utils_mod,
    }

    saved = {k: sys.modules.get(k) for k in fake_modules}
    try:
        sys.modules.update(fake_modules)
        mod_path = _REPO_ROOT / "adapters" / "executorch" / "aot_partitioner.py"
        spec = importlib.util.spec_from_file_location("_mock_aot_partitioner", mod_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod, torch_mod
    finally:
        for k, old in saved.items():
            if old is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = old


def _build_qdq_pair(
    graph: _FakeGraph,
    torch_mod: Any,
    x_node: _FakeNode,
    prefix: str,
    shape: tuple[int, ...],
    scale: float = 0.05,
    zp: int = 3,
    qdtype: Any = None,
) -> tuple[_FakeNode, _FakeNode]:
    qdt = qdtype or torch_mod.int8
    qmin, qmax = (0, 255) if qdt == torch_mod.uint8 else (-128, 127)
    qn = graph.add(_FakeNode(
        "call_function",
        f"{prefix}_q",
        _FakeTarget("quantized_decomposed.quantize_per_tensor.default"),
        args=(x_node, scale, zp, qmin, qmax, qdt),
        shape=shape,
        dtype=qdt,
    ))
    dqn = graph.add(_FakeNode(
        "call_function",
        f"{prefix}_dq",
        _FakeTarget("quantized_decomposed.dequantize_per_tensor.default"),
        args=(qn, scale, zp, qmin, qmax, qdt),
        shape=shape,
        dtype=torch_mod.float32,
    ))
    return qn, dqn


class TestV4ExecuTorchAotAndRuntime(unittest.TestCase):
    """Comprehensive tests for Phase 4 ExecuTorch Edge partitioner, C++ backend & runners."""

    @classmethod
    def setUpClass(cls) -> None:
        cls._mod, cls._torch = _load_mocked_aot_partitioner()
        cls._work_root = get_build_dir("refactor", "P5", "MIGRATE_ET", "work")
        cls._work_root.mkdir(parents=True, exist_ok=True)

    def _build_mock_driver_lib(self) -> Path:
        """Build the current-tree host driver with the opt-in mock backend."""
        drv_x86 = self._work_root / "drv_x86"
        mk = subprocess.run(
            [
                "make", "-C", str(_REPO_ROOT / "driver"), "all",
                f"OUT_DIR={drv_x86}",
                "LITENPU_ENABLE_MOCK_BACKEND=1",
                f"-j{os.cpu_count() or 4}",
            ],
            env=get_tool_env(),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(mk.returncode, 0, f"mock driver build failed:\n{mk.stdout}\n{mk.stderr}")
        lib = drv_x86 / "liblitenpu.a"
        self.assertTrue(lib.is_file(), f"mock driver archive missing: {lib}")
        return lib

    def _build_x86_et_runner(self) -> Path:
        """Link a fresh x86 ExecuTorch runner using the current adapter + mock driver archive."""
        drv_lib = self._build_mock_driver_lib()
        cxx = shutil.which(os.environ.get("CXX", "g++"))
        self.assertIsNotNone(cxx)
        inc_dir = Path(get_driver_include_dir())
        et_dir = _REPO_ROOT / "adapters" / "executorch"
        et_src = get_build_dir("executorch_src")
        et_x86 = get_build_dir("verify_p4_et_x86")
        cmake_build = et_x86 / "cmake_build"
        et_src_link = et_x86 / "_et_src_link"
        required = (
            et_src_link,
            cmake_build / "include",
            cmake_build / "libexecutorch.a",
            cmake_build / "libexecutorch_core.a",
            cmake_build / "libexecutorch_selected_kernels.a",
            cmake_build / "kernels" / "quantized" / "libquantized_ops_lib.a",
            cmake_build / "kernels" / "quantized" / "libquantized_kernels.a",
            cmake_build / "kernels" / "portable" / "libportable_kernels.a",
            cmake_build / "kernels" / "portable" / "cpu" / "util" / "libkernels_util_all_deps.a",
            cmake_build / "extension" / "data_loader" / "libextension_data_loader.a",
        )
        self.assertTrue(
            all(p.exists() for p in required),
            "ExecuTorch x86 runtime build artifacts are required for et_runner (no silent skip)",
        )
        out_dir = self._work_root / "et_x86_runner"
        out_dir.mkdir(parents=True, exist_ok=True)
        adapter_obj = out_dir / "litenpu_et_backend.o"
        runner_obj = out_dir / "et_runner.o"
        runner_bin = out_dir / "et_runner"
        common = [
            cxx,
            "-std=c++17",
            "-O2",
            "-fno-exceptions",
            "-fno-rtti",
            "-DEXECUTORCH_HEADER_AVAILABLE",
            "-DC10_USING_CUSTOM_GENERATED_MACROS",
            "-DET_LOG_ENABLED=0",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{inc_dir}",
            f"-I{et_dir}",
            "-isystem", str(et_src_link),
            "-isystem", str(et_src / "runtime" / "core" / "portable_type" / "c10"),
            "-isystem", str(cmake_build / "include"),
        ]
        for src, obj in (
            (et_dir / "litenpu_et_backend.cpp", adapter_obj),
            (et_dir / "et_runner.cpp", runner_obj),
        ):
            comp = subprocess.run(
                [*common, "-c", str(src), "-o", str(obj)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(comp.returncode, 0, f"ET x86 runner compile failed:\n{comp.stderr}")
        link = subprocess.run(
            [
                cxx,
                "-O2",
                "-Wl,--gc-sections",
                str(runner_obj),
                str(adapter_obj),
                "-Wl,--whole-archive",
                str(cmake_build / "libexecutorch_selected_kernels.a"),
                str(cmake_build / "kernels" / "quantized" / "libquantized_ops_lib.a"),
                str(cmake_build / "libexecutorch.a"),
                str(drv_lib),
                "-Wl,--no-whole-archive",
                str(cmake_build / "kernels" / "quantized" / "libquantized_kernels.a"),
                str(cmake_build / "kernels" / "portable" / "libportable_kernels.a"),
                str(cmake_build / "kernels" / "portable" / "cpu" / "util" / "libkernels_util_all_deps.a"),
                str(cmake_build / "extension" / "data_loader" / "libextension_data_loader.a"),
                str(cmake_build / "libexecutorch_core.a"),
                "-pthread",
                "-lm",
                "-o",
                str(runner_bin),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(link.returncode, 0, f"ET x86 runner link failed:\n{link.stderr}")
        self.assertTrue(runner_bin.is_file(), "fresh x86 et_runner binary missing")
        return runner_bin

    def _make_base_ep(
        self,
        in_shape: tuple[int, ...] = (1, 16, 8, 8),
        q_entry: bool = True,
    ) -> tuple[_FakeGraph, list[_FakeInputSpec], dict[str, _FakeTensor], _FakeNode]:
        t = self._torch
        g = _FakeGraph()
        x = g.add(_FakeNode("placeholder", "x", "x", shape=in_shape, dtype=t.float32))
        specs = [_FakeInputSpec(_FakeInputKind.USER_INPUT, _FakeArg("x"), "x")]
        if q_entry:
            _, x_cur = _build_qdq_pair(g, t, x, "in", in_shape)
        else:
            x_cur = x
        return g, specs, {}, x_cur

    def test_01_add_sub_alpha_rejected(self) -> None:
        mod, t = self._mod, self._torch
        cfg = HardwareConfig(features="CNN")

        for alpha_val, expected in ((1, True), (1.0, True), (2, False), (0.5, False), (True, False)):
            for op_name in ("aten.add.Tensor", "aten.sub.Tensor"):
                g, specs, consts, x_dq = self._make_base_ep((1, 16, 4, 4))
                y_node = g.add(_FakeNode("placeholder", "y", "y", shape=(1, 16, 4, 4), dtype=t.float32))
                specs.append(_FakeInputSpec(_FakeInputKind.USER_INPUT, _FakeArg("y"), "y"))
                _, y_dq = _build_qdq_pair(g, t, y_node, "iny", (1, 16, 4, 4))
                op_n = g.add(_FakeNode(
                    "call_function",
                    "op",
                    _FakeTarget(op_name),
                    args=(x_dq, y_dq),
                    kwargs={"alpha": alpha_val},
                    shape=(1, 16, 4, 4),
                    dtype=t.float32,
                ))
                _build_qdq_pair(g, t, op_n, "out", (1, 16, 4, 4))
                ep = _FakeExportedProgram(g, specs, constants=consts)
                sup = mod._LiteNPUOperatorSupport(ep, cfg)
                self.assertEqual(
                    sup.is_node_supported({}, op_n),
                    expected,
                    f"{op_name} alpha={alpha_val!r} expected {expected}",
                )

    def test_02_avg_pool2d_and_max_pool2d_with_indices(self) -> None:
        mod, t = self._mod, self._torch
        cfg = HardwareConfig(features="CNN")

        # avg_pool2d: args=(input, kernel_size, stride, padding, ceil_mode, count_include_pad, divisor_override)
        cases = [
            (([2, 2], [2, 2], [0, 0], False, True), True, "count_include_pad=True must be accepted"),
            (([2, 2], [2, 2], [0, 0], False, False), True, "count_include_pad=False must be accepted"),
            (([2, 2], [2, 2], [0, 0], True, False), False, "ceil_mode=True (args[4]) must be rejected"),
            (([2, 2], [2, 2], [0, 0], False, True, 4), False, "divisor_override != None must be rejected"),
        ]
        for extra_args, expected, msg in cases:
            g, specs, consts, x_dq = self._make_base_ep((1, 16, 8, 8))
            ap = g.add(_FakeNode(
                "call_function",
                "ap",
                _FakeTarget("aten.avg_pool2d.default"),
                args=(x_dq, *extra_args),
                shape=(1, 16, 4, 4),
                dtype=t.float32,
            ))
            _build_qdq_pair(g, t, ap, "out", (1, 16, 4, 4))
            ep = _FakeExportedProgram(g, specs, constants=consts)
            sup = mod._LiteNPUOperatorSupport(ep, cfg)
            self.assertEqual(sup.is_node_supported({}, ap), expected, msg)

        # max_pool2d_with_indices: getitem(0) ok; getitem(1) rejected; ceil_mode=True rejected
        g0, s0, c0, x0 = self._make_base_ep((1, 16, 8, 8))
        mp0 = g0.add(_FakeNode(
            "call_function",
            "mp",
            _FakeTarget("aten.max_pool2d_with_indices.default"),
            args=(x0, [2, 2], [2, 2], [0, 0], [1, 1], False),
            shape=(1, 16, 4, 4),
            dtype=t.float32,
        ))
        gi0 = g0.add(_FakeNode("call_function", "gi0", operator.getitem, args=(mp0, 0), shape=(1, 16, 4, 4), dtype=t.float32))
        _build_qdq_pair(g0, t, gi0, "out", (1, 16, 4, 4))
        sup0 = mod._LiteNPUOperatorSupport(_FakeExportedProgram(g0, s0, constants=c0), cfg)
        self.assertTrue(sup0.is_node_supported({}, mp0))
        self.assertTrue(sup0.is_node_supported({}, gi0))

        g1, s1, c1, x1 = self._make_base_ep((1, 16, 8, 8))
        mp1 = g1.add(_FakeNode(
            "call_function",
            "mp",
            _FakeTarget("aten.max_pool2d_with_indices.default"),
            args=(x1, [2, 2], [2, 2], [0, 0], [1, 1], False),
            shape=(1, 16, 4, 4),
            dtype=t.float32,
        ))
        gi1_v = g1.add(_FakeNode("call_function", "gi_v", operator.getitem, args=(mp1, 0), shape=(1, 16, 4, 4), dtype=t.float32))
        gi1_i = g1.add(_FakeNode("call_function", "gi_i", operator.getitem, args=(mp1, 1), shape=(1, 16, 4, 4), dtype=t.int64))
        g1.add(_FakeNode("output", "output", "output", args=((gi1_v, gi1_i),)))
        sup1 = mod._LiteNPUOperatorSupport(_FakeExportedProgram(g1, s1, constants=c1), cfg)
        self.assertFalse(sup1.is_node_supported({}, mp1), "max_pool2d_with_indices exposing indices must reject")
        self.assertFalse(sup1.is_node_supported({}, gi1_v))
        self.assertFalse(sup1.is_node_supported({}, gi1_i))

    def test_03_gelu_approximate_and_constant_pad_dtype(self) -> None:
        mod, t = self._mod, self._torch
        cfg = HardwareConfig(features="CNN")

        # 1. Gelu approximate="tanh" preserved in ONNX output & unknown rejected
        g, specs, consts, x_dq = self._make_base_ep((1, 16, 4, 4))
        gelu_n = g.add(_FakeNode(
            "call_function",
            "gelu",
            _FakeTarget("aten.gelu.default"),
            args=(x_dq,),
            kwargs={"approximate": "tanh"},
            shape=(1, 16, 4, 4),
            dtype=t.float32,
        ))
        _, dq_out = _build_qdq_pair(g, t, gelu_n, "out", (1, 16, 4, 4))
        g.add(_FakeNode("output", "output", "output", args=((dq_out,),)))
        ep = _FakeExportedProgram(g, specs, constants=consts)
        self.assertTrue(mod._LiteNPUOperatorSupport(ep, cfg).is_node_supported({}, gelu_n))
        onnx_m = mod._edge_program_to_qdq_onnx(ep)
        gelu_nodes = [n for n in onnx_m.graph.node if n.op_type == "Gelu"]
        self.assertEqual(len(gelu_nodes), 1)
        approx_attr = next((a.s.decode("utf-8") for a in gelu_nodes[0].attribute if a.name == "approximate"), None)
        self.assertEqual(approx_attr, "tanh")

        g_bad, s_bad, c_bad, x_bad = self._make_base_ep((1, 16, 4, 4))
        gelu_bad = g_bad.add(_FakeNode(
            "call_function",
            "gelu_bad",
            _FakeTarget("aten.gelu.default"),
            args=(x_bad,),
            kwargs={"approximate": "erf_fast"},
            shape=(1, 16, 4, 4),
            dtype=t.float32,
        ))
        _build_qdq_pair(g_bad, t, gelu_bad, "out", (1, 16, 4, 4))
        self.assertFalse(mod._LiteNPUOperatorSupport(_FakeExportedProgram(g_bad, s_bad, constants=c_bad), cfg).is_node_supported({}, gelu_bad))

        # 2. constant_pad_nd on quantized INT8 tensor must emit INT8 pad_val (no double-quant)
        g_pad = _FakeGraph()
        xp = g_pad.add(_FakeNode("placeholder", "x", "x", shape=(1, 16, 4, 4), dtype=t.float32))
        q_in, _ = _build_qdq_pair(g_pad, t, xp, "in", (1, 16, 4, 4), scale=0.05, zp=11)
        pad_q = g_pad.add(_FakeNode(
            "call_function",
            "pad_q",
            _FakeTarget("aten.constant_pad_nd.default"),
            args=(q_in, [1, 1, 1, 1], -5),
            shape=(1, 16, 6, 6),
            dtype=t.int8,
        ))
        dq_pad = g_pad.add(_FakeNode(
            "call_function",
            "dq_pad",
            _FakeTarget("quantized_decomposed.dequantize_per_tensor.default"),
            args=(pad_q, 0.05, 11, -128, 127, t.int8),
            shape=(1, 16, 6, 6),
            dtype=t.float32,
        ))
        g_pad.add(_FakeNode("output", "output", "output", args=((dq_pad,),)))
        ep_pad = _FakeExportedProgram(
            g_pad,
            [_FakeInputSpec(_FakeInputKind.USER_INPUT, _FakeArg("x"), "x")],
        )
        self.assertTrue(mod._LiteNPUOperatorSupport(ep_pad, cfg).is_node_supported({}, pad_q))
        onnx_pad = mod._edge_program_to_qdq_onnx(ep_pad)
        pad_node = next(n for n in onnx_pad.graph.node if n.op_type == "Pad")
        val_init = next(i for i in onnx_pad.graph.initializer if i.name == pad_node.input[2])
        self.assertEqual(val_init.data_type, 3)  # TensorProto.INT8 == 3
        comp_pad = compile_onnx_to_package(onnx_pad, hw_config=cfg)
        pad_layer = next(ly for ly in comp_pad.graph_ir.layers if ly.op_type.name == "PAD")
        self.assertEqual(pad_layer.pad_value, (-5) & 0xFF)

        # Negative pad & channel pad must be rejected
        for bad_pads in ([-1, 1, 0, 0], [0, 0, 0, 0, 1, 0]):
            g_bp, s_bp, c_bp, x_bp = self._make_base_ep((1, 16, 4, 4))
            bp_n = g_bp.add(_FakeNode(
                "call_function",
                "bp",
                _FakeTarget("aten.constant_pad_nd.default"),
                args=(x_bp, bad_pads, 0.0),
                shape=(1, 16, 4, 4),
                dtype=t.float32,
            ))
            _build_qdq_pair(g_bp, t, bp_n, "out", (1, 16, 4, 4))
            self.assertFalse(
                mod._LiteNPUOperatorSupport(_FakeExportedProgram(g_bp, s_bp, constants=c_bp), cfg).is_node_supported({}, bp_n),
                f"Expected rejection for pads={bad_pads}",
            )

    def test_04_dequantize_per_channel_none_zp_and_quantize_false_guard(self) -> None:
        mod, t = self._mod, self._torch
        cfg = HardwareConfig(features="CNN")

        # 1. dequantize_per_channel with zero_points=None
        g = _FakeGraph()
        x = g.add(_FakeNode("placeholder", "x", "x", shape=(1, 16), dtype=t.float32))
        w = g.add(_FakeNode("placeholder", "w", "w", shape=(8, 16), dtype=t.int8))
        sc = g.add(_FakeNode("placeholder", "sc", "sc", shape=(8,), dtype=t.float32))
        bias = g.add(_FakeNode("placeholder", "bias", "bias", shape=(8,), dtype=t.float32))
        specs = [
            _FakeInputSpec(_FakeInputKind.USER_INPUT, _FakeArg("x"), "x"),
            _FakeInputSpec(_FakeInputKind.CONSTANT_TENSOR, _FakeArg("w"), "w"),
            _FakeInputSpec(_FakeInputKind.CONSTANT_TENSOR, _FakeArg("sc"), "sc"),
            _FakeInputSpec(_FakeInputKind.PARAMETER, _FakeArg("bias"), "bias"),
        ]
        consts = {
            "w": _FakeTensor(np.ones((8, 16), dtype=np.int8)),
            "sc": _FakeTensor(np.full((8,), 0.02, dtype=np.float32)),
        }
        state = {"bias": _FakeTensor(np.zeros((8,), dtype=np.float32))}
        _, x_dq = _build_qdq_pair(g, t, x, "in", (1, 16))
        w_dq = g.add(_FakeNode(
            "call_function",
            "w_dq",
            _FakeTarget("quantized_decomposed.dequantize_per_channel.default"),
            args=(w, sc, None, 0, -127, 127, t.int8),
            shape=(8, 16),
            dtype=t.float32,
        ))
        w_t = g.add(_FakeNode(
            "call_function",
            "w_t",
            _FakeTarget("aten.permute_copy.default"),
            args=(w_dq, [1, 0]),
            shape=(16, 8),
            dtype=t.float32,
        ))
        mm = g.add(_FakeNode(
            "call_function",
            "mm",
            _FakeTarget("aten.addmm.default"),
            args=(bias, x_dq, w_t),
            shape=(1, 8),
            dtype=t.float32,
        ))
        _, out_dq = _build_qdq_pair(g, t, mm, "out", (1, 8))
        g.add(_FakeNode("output", "output", "output", args=((out_dq,),)))
        ep = _FakeExportedProgram(g, specs, state_dict=state, constants=consts)
        self.assertTrue(mod._LiteNPUOperatorSupport(ep, cfg).is_node_supported({}, w_dq))
        self.assertTrue(mod._LiteNPUOperatorSupport(ep, cfg).is_node_supported({}, mm))
        onnx_m = mod._edge_program_to_qdq_onnx(ep)
        comp = compile_onnx_to_package(onnx_m, hw_config=cfg)
        self.assertGreater(len(comp.pkg_bytes), 64)

        # quantize_per_tensor with int32 or dynamic qparam or narrowed range rejected
        g_q = _FakeGraph()
        xq = g_q.add(_FakeNode("placeholder", "xq", "xq", shape=(1, 8), dtype=t.float32))
        dyn_sc = g_q.add(_FakeNode("placeholder", "dsc", "dsc", shape=(), dtype=t.float32))
        q_i32 = g_q.add(_FakeNode(
            "call_function",
            "qi32",
            _FakeTarget("quantized_decomposed.quantize_per_tensor.default"),
            args=(xq, 0.1, 0, -2147483648, 2147483647, t.int32),
            shape=(1, 8),
            dtype=t.int32,
        ))
        q_dyn = g_q.add(_FakeNode(
            "call_function",
            "qdyn",
            _FakeTarget("quantized_decomposed.quantize_per_tensor.tensor"),
            args=(xq, dyn_sc, 0, -128, 127, t.int8),
            shape=(1, 8),
            dtype=t.int8,
        ))
        q_nar = g_q.add(_FakeNode(
            "call_function",
            "qnar",
            _FakeTarget("quantized_decomposed.quantize_per_tensor.default"),
            args=(xq, 0.1, 0, -64, 63, t.int8),
            shape=(1, 8),
            dtype=t.int8,
        ))
        ep_q = _FakeExportedProgram(
            g_q,
            [
                _FakeInputSpec(_FakeInputKind.USER_INPUT, _FakeArg("xq"), "xq"),
                _FakeInputSpec(_FakeInputKind.USER_INPUT, _FakeArg("dsc"), "dsc"),
            ],
        )
        sup_q = mod._LiteNPUOperatorSupport(ep_q, cfg)
        self.assertFalse(sup_q.is_node_supported({}, q_i32))
        self.assertFalse(sup_q.is_node_supported({}, q_dyn))
        self.assertFalse(sup_q.is_node_supported({}, q_nar))

        # 2. Unquantized FP32 graph (simulating quantize=False) must yield 0 partitions
        g_fp = _FakeGraph()
        xfp = g_fp.add(_FakeNode("placeholder", "x", "x", shape=(1, 16), dtype=t.float32))
        wfp = g_fp.add(_FakeNode("placeholder", "w", "w", shape=(8, 16), dtype=t.float32))
        bfp = g_fp.add(_FakeNode("placeholder", "b", "b", shape=(8,), dtype=t.float32))
        wfp_t = g_fp.add(_FakeNode("call_function", "wt", _FakeTarget("aten.permute_copy.default"), args=(wfp, [1, 0]), shape=(16, 8), dtype=t.float32))
        mm_fp = g_fp.add(_FakeNode("call_function", "mmfp", _FakeTarget("aten.addmm.default"), args=(bfp, xfp, wfp_t), shape=(1, 8), dtype=t.float32))
        relu_fp = g_fp.add(_FakeNode("call_function", "relufp", _FakeTarget("aten.relu.default"), args=(mm_fp,), shape=(1, 8), dtype=t.float32))
        g_fp.add(_FakeNode("output", "output", "output", args=((relu_fp,),)))
        ep_fp = _FakeExportedProgram(
            g_fp,
            [
                _FakeInputSpec(_FakeInputKind.USER_INPUT, _FakeArg("x"), "x"),
                _FakeInputSpec(_FakeInputKind.PARAMETER, _FakeArg("w"), "w"),
                _FakeInputSpec(_FakeInputKind.PARAMETER, _FakeArg("b"), "b"),
            ],
        )
        part_res = mod.LiteNPUPartitioner(hw_config=cfg).partition(ep_fp)
        self.assertEqual(part_res.partition_tags, {}, "Unquantized FP32 graph must remain on CPU")

    def test_05_div_upsample_permute_mean_adaptive_slice_and_hwconfig(self) -> None:
        mod, t = self._mod, self._torch
        cfg_cnn = HardwareConfig(features="CNN")
        cfg_tf = HardwareConfig(features="VIT")

        # 1. div.Tensor: scalar constant ok; dynamic tensor rejected
        g, specs, consts, x_dq = self._make_base_ep((1, 16, 4, 4))
        y_n = g.add(_FakeNode("placeholder", "y", "y", shape=(1, 16, 4, 4), dtype=t.float32))
        specs.append(_FakeInputSpec(_FakeInputKind.USER_INPUT, _FakeArg("y"), "y"))
        _, y_dq = _build_qdq_pair(g, t, y_n, "y", (1, 16, 4, 4))
        div_sc = g.add(_FakeNode("call_function", "div_sc", _FakeTarget("aten.div.Tensor"), args=(x_dq, 4.0), shape=(1, 16, 4, 4), dtype=t.float32))
        div_dyn = g.add(_FakeNode("call_function", "div_dyn", _FakeTarget("aten.div.Tensor"), args=(x_dq, y_dq), shape=(1, 16, 4, 4), dtype=t.float32))
        _build_qdq_pair(g, t, div_sc, "os", (1, 16, 4, 4))
        _build_qdq_pair(g, t, div_dyn, "od", (1, 16, 4, 4))
        sup = mod._LiteNPUOperatorSupport(_FakeExportedProgram(g, specs, constants=consts), cfg_cnn)
        self.assertTrue(sup.is_node_supported({}, div_sc))
        self.assertFalse(sup.is_node_supported({}, div_dyn))

        # 2. upsample_nearest2d: integer scale emits asymmetric + floor + empty scales ""; non-integer rejected
        g_up, s_up, c_up, x_up = self._make_base_ep((1, 16, 4, 4))
        up_ok = g_up.add(_FakeNode("call_function", "up_ok", _FakeTarget("aten.upsample_nearest2d.vec"), args=(x_up, [8, 8], None), shape=(1, 16, 8, 8), dtype=t.float32))
        _, dq_up = _build_qdq_pair(g_up, t, up_ok, "out", (1, 16, 8, 8))
        g_up.add(_FakeNode("output", "output", "output", args=((dq_up,),)))
        ep_up = _FakeExportedProgram(g_up, s_up, constants=c_up)
        self.assertTrue(mod._LiteNPUOperatorSupport(ep_up, cfg_cnn).is_node_supported({}, up_ok))
        onnx_up = mod._edge_program_to_qdq_onnx(ep_up)
        rsz = next(n for n in onnx_up.graph.node if n.op_type == "Resize")
        self.assertEqual(rsz.input[2], "")
        attrs = {a.name: a.s.decode("utf-8") for a in rsz.attribute if a.type == 3}
        self.assertEqual(attrs.get("coordinate_transformation_mode"), "asymmetric")
        self.assertEqual(attrs.get("nearest_mode"), "floor")

        g_upb, s_upb, c_upb, x_upb = self._make_base_ep((1, 16, 4, 4))
        up_bad = g_upb.add(_FakeNode("call_function", "up_bad", _FakeTarget("aten.upsample_nearest2d.vec"), args=(x_upb, [6, 6], None), shape=(1, 16, 6, 6), dtype=t.float32))
        _build_qdq_pair(g_upb, t, up_bad, "out", (1, 16, 6, 6))
        self.assertFalse(mod._LiteNPUOperatorSupport(_FakeExportedProgram(g_upb, s_upb, constants=c_upb), cfg_cnn).is_node_supported({}, up_bad))

        # 2b. Explicit scales: the converter emits `Resize(sizes=out_shape)` and drops the scale, so a
        # non-integer scale that happens to give an integer-multiple shape (3x3 * 3.2 -> floor 9x9) must be rejected.
        def _up_node(op_name: str, args: tuple[Any, ...], in_shape: tuple[int, ...], out_shape: tuple[int, ...]) -> tuple[Any, Any]:
            g_s, s_s, c_s, x_s = self._make_base_ep(in_shape)
            n_s = g_s.add(_FakeNode("call_function", "up_s", _FakeTarget(op_name), args=(x_s, *args), shape=out_shape, dtype=t.float32))
            _build_qdq_pair(g_s, t, n_s, "out", out_shape)
            return mod._LiteNPUOperatorSupport(_FakeExportedProgram(g_s, s_s, constants=c_s), cfg_cnn), n_s

        in_s, out_s = (1, 16, 3, 3), (1, 16, 9, 9)
        # .vec(input, output_size, scale_factors)
        sup_s, n_s = _up_node("aten.upsample_nearest2d.vec", (None, [3.2, 3.2]), in_s, out_s)
        self.assertFalse(sup_s.is_node_supported({}, n_s))
        sup_s, n_s = _up_node("aten.upsample_nearest2d.vec", (None, [3.0, 3.0]), in_s, out_s)
        self.assertTrue(sup_s.is_node_supported({}, n_s))
        sup_s, n_s = _up_node("aten.upsample_nearest2d.vec", (None, [3.0, 3.2]), in_s, out_s)  # only one axis non-integer
        self.assertFalse(sup_s.is_node_supported({}, n_s))
        sup_s, n_s = _up_node("aten.upsample_nearest2d.vec", (None, [2.0, 2.0]), in_s, out_s)  # integer but != out/in
        self.assertFalse(sup_s.is_node_supported({}, n_s))
        sup_s, n_s = _up_node("aten.upsample_nearest2d.vec", ([9, 9], None), in_s, out_s)  # `size=` form stays delegated
        self.assertTrue(sup_s.is_node_supported({}, n_s))
        # .default(self, output_size, scales_h=None, scales_w=None)
        sup_s, n_s = _up_node("aten.upsample_nearest2d.default", ([9, 9], 3.2, 3.2), in_s, out_s)
        self.assertFalse(sup_s.is_node_supported({}, n_s))
        sup_s, n_s = _up_node("aten.upsample_nearest2d.default", ([9, 9], 3.0, 3.0), in_s, out_s)
        self.assertTrue(sup_s.is_node_supported({}, n_s))
        sup_s, n_s = _up_node("aten.upsample_nearest2d.default", ([9, 9], None, 3.2), in_s, out_s)
        self.assertFalse(sup_s.is_node_supported({}, n_s))
        sup_s, n_s = _up_node("aten.upsample_nearest2d.default", ([9, 9],), in_s, out_s)  # no scales
        self.assertTrue(sup_s.is_node_supported({}, n_s))

        # 3. Activation dequantize -> permute_copy([1,0]) is NOT treated as weight permute
        g_actp, s_ap, c_ap, x_ap = self._make_base_ep((1, 16, 4, 4))
        act_2d = g_actp.add(_FakeNode("call_function", "v2d", _FakeTarget("aten.view_copy.default"), args=(x_ap, [64, 16]), shape=(64, 16), dtype=t.float32))
        act_p = g_actp.add(_FakeNode("call_function", "ap", _FakeTarget("aten.permute_copy.default"), args=(act_2d, [1, 0]), shape=(16, 64), dtype=t.float32))
        _build_qdq_pair(g_actp, t, act_p, "out", (16, 64))
        ep_ap = _FakeExportedProgram(g_actp, s_ap, constants=c_ap)
        self.assertFalse(mod._LiteNPUOperatorSupport(ep_ap, cfg_cnn).is_node_supported({}, act_p))
        self.assertTrue(mod._LiteNPUOperatorSupport(ep_ap, cfg_tf).is_node_supported({}, act_p))

        # 4. mean.dim with dtype!=None rejected; adaptive_avg_pool2d scalar int(1) accepted; slice step!=1 rejected; duplicate outputs use Identity
        g_m, s_m, c_m, x_m = self._make_base_ep((1, 16, 4, 4))
        m_dt = g_m.add(_FakeNode("call_function", "mdt", _FakeTarget("aten.mean.dim"), args=(x_m, [-2, -1], True), kwargs={"dtype": t.float32}, shape=(1, 16, 1, 1), dtype=t.float32))
        aap_ok = g_m.add(_FakeNode("call_function", "aap", _FakeTarget("aten.adaptive_avg_pool2d.default"), args=(x_m, 1), shape=(1, 16, 1, 1), dtype=t.float32))
        sl_bad = g_m.add(_FakeNode("call_function", "slb", _FakeTarget("aten.slice_copy.Tensor"), args=(x_m, 2, 0, 4, 2), shape=(1, 16, 2, 4), dtype=t.float32))
        _, dq_aap = _build_qdq_pair(g_m, t, aap_ok, "out_aap", (1, 16, 1, 1))
        g_m.add(_FakeNode("output", "output", "output", args=((dq_aap, dq_aap),)))
        ep_m = _FakeExportedProgram(g_m, s_m, constants=c_m)
        sup_m = mod._LiteNPUOperatorSupport(ep_m, cfg_cnn)
        self.assertFalse(sup_m.is_node_supported({}, m_dt))
        self.assertTrue(sup_m.is_node_supported({}, aap_ok))
        self.assertFalse(sup_m.is_node_supported({}, sl_bad))

        # Verify duplicate graph outputs produce distinct names via Identity
        g_dup, s_dup, c_dup, x_dup = self._make_base_ep((1, 16, 4, 4))
        aap_d = g_dup.add(_FakeNode("call_function", "aap", _FakeTarget("aten.adaptive_avg_pool2d.default"), args=(x_dup, 1), shape=(1, 16, 1, 1), dtype=t.float32))
        _, dq_d = _build_qdq_pair(g_dup, t, aap_d, "out_aap", (1, 16, 1, 1))
        g_dup.add(_FakeNode("output", "output", "output", args=((dq_d, dq_d),)))
        ep_dup = _FakeExportedProgram(g_dup, s_dup, constants=c_dup)
        onnx_dup = mod._edge_program_to_qdq_onnx(ep_dup)
        out_names = [o.name for o in onnx_dup.graph.output]
        self.assertEqual(len(out_names), 2)
        self.assertEqual(len(set(out_names)), 2)

        # 5. Full HardwareConfig roundtrip via LiteNPUPartitioner.compile_specs -> _parse_compile_specs
        custom_cfg = HardwareConfig(
            features="FULL",
            tile_m=32,
            tile_n=32,
            tile_k=16,
            simd_k=8,
            lanes_n=8,
            dma_bus_width=128,
            onchip_arena_bytes=65536,
            norm_max_row_bytes=2048,
            resize_max_pixel_bytes=512,
        )
        part = mod.LiteNPUPartitioner(hw_config=custom_cfg, fallback_policy="auto")
        parsed_cfg, parsed_pol = mod._parse_compile_specs(part.compile_specs)
        self.assertEqual(parsed_pol, "auto_cpu")
        self.assertEqual(parsed_cfg.features, custom_cfg.features)
        self.assertEqual(parsed_cfg.tile_m, 32)
        self.assertEqual(parsed_cfg.tile_n, 32)
        self.assertEqual(parsed_cfg.tile_k, 16)
        self.assertEqual(parsed_cfg.simd_k, 8)
        self.assertEqual(parsed_cfg.lanes_n, 8)
        self.assertEqual(parsed_cfg.dma_bus_width, 128)
        self.assertEqual(parsed_cfg.onchip_arena_bytes, 65536)
        self.assertEqual(parsed_cfg.norm_max_row_bytes, 2048)
        self.assertEqual(parsed_cfg.resize_max_pixel_bytes, 512)

    def test_06_cpp_null_strides_auto_policy_and_thread_safety(self) -> None:
        """Verify LiteNPUETBackend::execute() real mock execution, NULL-stride TensorImpl, and thread safety."""
        et_src = get_build_dir("executorch_src")
        et_x86 = get_build_dir("verify_p4_et_x86")
        # Always build the driver into this test's work dir so stale pre-built archives cannot mask
        # the v6-only runtime behavior currently under test.
        drv_lib = self._build_mock_driver_lib()

        cxx = shutil.which(os.environ.get("CXX", "g++"))
        self.assertIsNotNone(cxx)
        inc_dir = Path(get_driver_include_dir())
        et_dir = _REPO_ROOT / "adapters" / "executorch"

        # 1. Build a small QDQ Gemm ETLT blob (1x16 -> 1x16)
        import onnx
        from onnx import TensorProto, helper, numpy_helper
        rng = np.random.default_rng(11)
        w = rng.integers(-20, 20, size=(_ET_OUT_CH, _ET_IN_CH), dtype=np.int8)
        g = helper.make_graph(
            [
                helper.make_node("QuantizeLinear", ["X", "sx", "zx"], ["xq"]),
                helper.make_node("DequantizeLinear", ["xq", "sx", "zx"], ["xdq"]),
                helper.make_node("DequantizeLinear", ["wq", "sw", "zw"], ["wdq"]),
                helper.make_node("Gemm", ["xdq", "wdq"], ["gemm"], transB=1),
                helper.make_node("QuantizeLinear", ["gemm", "sy", "zy"], ["yq"]),
                helper.make_node("DequantizeLinear", ["yq", "sy", "zy"], ["Y"]),
            ],
            "gemm_et",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, _ET_IN_CH])],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, _ET_OUT_CH])],
            initializer=[
                numpy_helper.from_array(np.array(0.05, dtype=np.float32), "sx"),
                numpy_helper.from_array(np.array(0, dtype=np.int8), "zx"),
                numpy_helper.from_array(w, "wq"),
                numpy_helper.from_array(np.array(0.02, dtype=np.float32), "sw"),
                numpy_helper.from_array(np.array(0, dtype=np.int8), "zw"),
                numpy_helper.from_array(np.array(0.1, dtype=np.float32), "sy"),
                numpy_helper.from_array(np.array(0, dtype=np.int8), "zy"),
            ],
        )
        m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 21)])
        m.ir_version = 10
        cfg_et = HardwareConfig(features="CNN", onchip_arena_bytes=65536)
        etlt_blob = self._mod.compile_subgraph_to_delegate_blob(m, hw_config=cfg_et)
        blob_path = self._work_root / "gemm.etlt"
        blob_path.write_bytes(etlt_blob)

        # Build expected FP32 output bytes directly from the compiled package + independent emulator
        # oracle (`GoldenTileEmulator`) for all 7 deterministic input patterns used by the thread test.
        compiled = compile_onnx_to_package(m, hw_config=cfg_et)
        et_ver, _et_flags, et_pkg_bytes = self._mod.unpack_delegate_blob(etlt_blob)
        self.assertEqual(et_ver, 1)
        self.assertEqual(et_pkg_bytes, compiled.pkg_bytes, "ETLT payload must embed the compiled v6 package")
        emu = GoldenTileEmulator(et_pkg_bytes, hw_config=cfg_et)
        ref_rows = np.zeros((_ET_REF_PATTERN_COUNT, _ET_OUT_CH), dtype=np.float32)
        scale_f32 = np.float32(_ET_INPUT_SCALE)
        for pat in range(_ET_REF_PATTERN_COUNT):
            x_row = np.array(
                [[scale_f32 * np.float32((pat + k) % 7 - 3) for k in range(_ET_IN_CH)]],
                dtype=np.float32,
            )
            q_in = quantize_for_graph(compiled.graph_ir, x_row)
            out_q = np.asarray(emu.run(q_in))
            out_f32 = (
                (out_q.reshape(-1).astype(np.float32) - np.float32(compiled.header.output_zp))
                * np.float32(compiled.header.output_scale)
            ).astype(np.float32)
            ref_rows[pat] = out_f32
        ref_path = self._work_root / "gemm_ref7.bin"
        ref_path.write_bytes(np.ascontiguousarray(ref_rows, dtype=np.float32).tobytes())

        # Expected FP32 output bytes for the NULL-stride test input `0.05f * (i - 8)`.
        x_ns = np.array(
            [[scale_f32 * np.float32(i - 8) for i in range(_ET_IN_CH)]],
            dtype=np.float32,
        )
        q_ns = quantize_for_graph(compiled.graph_ir, x_ns)
        out_ns = (
            (np.asarray(emu.run(q_ns)).reshape(-1).astype(np.float32) - np.float32(compiled.header.output_zp))
            * np.float32(compiled.header.output_scale)
        ).astype(np.float32)
        ref_ns_path = self._work_root / "gemm_ref_null_strides.bin"
        ref_ns_path.write_bytes(np.ascontiguousarray(out_ns, dtype=np.float32).tobytes())

        # 2. Standalone C++17 concurrent execution + AUTO policy test (ASAN+UBSAN)
        cpp_thr = self._work_root / "test_et_threads.cpp"
        bin_thr = self._work_root / "test_et_threads"
        cpp_thr.write_text(
            r"""
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <thread>
#include <vector>
#include "litenpu_et_backend.h"

#define ET_THREAD_COUNT 4
#define ET_ITER_COUNT 20
#define ET_IO_ELEM_COUNT 16
#define ET_INPUT_SCALE 0.05f
#define ET_PATTERN_MOD 7
#define ET_PATTERN_BIAS 3
#define ET_REF_PATTERN_COUNT 7
#define ET_TENSOR_RANK 2
#define ET_TENSOR_DIM0 1
#define ET_TENSOR_DIM1 16
#define ET_TOTAL_LAYERS 1
#define ET_HW_LAYERS 1
#define ET_CPU_LAYERS 0
#define ET_TMP_BLOB_FILL 0xAAu
#define ET_MOCK_URI "mock://?features=0x3&onchip_kb=64"
#define ET_MISMATCH_GEOM_URI "mock://?features=0x3&onchip_kb=32"
#define ET_FALLBACK_AUTO "AUTO"
#define ET_BAD_ARGS_COUNT 1
#define ET_BAD_DTYPE_ELEMS 1
#define ET_EXIT_OK 0
#define ET_EXIT_USAGE 2
#define ET_EXIT_READ_BLOB 3
#define ET_EXIT_READ_REF 4
#define ET_EXIT_INIT 5
#define ET_EXIT_THREADS 6
#define ET_EXIT_LAST_ERROR 7
#define ET_EXIT_BAD_ARGS 8
#define ET_EXIT_BAD_DTYPE 9
#define ET_EXIT_DISABLED_POLICY 10
#define ET_EXIT_MISMATCH_INIT 11

namespace {

bool read_file(const char *path, std::vector<uint8_t> *out)
{
    if (path == nullptr || out == nullptr) {
        return false;
    }
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        return false;
    }
    const std::streamoff end = ifs.tellg();
    if (end < 0) {
        return false;
    }
    const size_t sz = static_cast<size_t>(end);
    ifs.seekg(0, std::ios::beg);
    out->resize(sz);
    if (sz > 0u) {
        ifs.read(reinterpret_cast<char *>(out->data()), static_cast<std::streamsize>(sz));
    }
    return static_cast<bool>(ifs) || ifs.eof();
}

void fill_tensor_view(
    litenpu::executorch::TensorView *view,
    void *data,
    litenpu::executorch::ScalarType dtype)
{
    view->data        = data;
    view->dtype       = dtype;
    view->layout      = LITENPU_IO_LAYOUT_RAW;
    view->ndim        = ET_TENSOR_RANK;
    view->shape[0]    = ET_TENSOR_DIM0;
    view->shape[1]    = ET_TENSOR_DIM1;
    view->byte_strides[0] = 0;
    view->byte_strides[1] = 0;
}

} // namespace

int main(int argc, char **argv)
{
    if (argc != 3) return ET_EXIT_USAGE;
    std::vector<uint8_t> blob;
    if (!read_file(argv[1], &blob) || blob.empty()) return ET_EXIT_READ_BLOB;
    std::vector<uint8_t> ref_bytes;
    const size_t expected_ref_bytes =
        static_cast<size_t>(ET_REF_PATTERN_COUNT) * ET_IO_ELEM_COUNT * sizeof(float);
    if (!read_file(argv[2], &ref_bytes) || ref_bytes.size() != expected_ref_bytes) {
        return ET_EXIT_READ_REF;
    }
    const uint8_t *ref_rows = ref_bytes.data();

    litenpu::executorch::LiteNPUBackend backend;
    litenpu::executorch::BackendHandle *handle = nullptr;
    {
        std::vector<uint8_t> tmp_blob = blob;
        litenpu::executorch::ProcessedBlob pb{tmp_blob.data(), tmp_blob.size()};
        std::vector<litenpu::executorch::CompileSpec> specs{
            {"device_uri", ET_MOCK_URI},
            {"fallback_policy", ET_FALLBACK_AUTO},
        };
        if (backend.init(pb, specs, &handle) != LITENPU_OK || handle == nullptr) {
            return ET_EXIT_INIT;
        }
        std::memset(tmp_blob.data(), ET_TMP_BLOB_FILL, tmp_blob.size());
    }

    std::atomic<int> err_cnt{0};
    std::vector<std::thread> threads;
    threads.reserve(ET_THREAD_COUNT);
    for (int t = 0; t < ET_THREAD_COUNT; ++t) {
        threads.emplace_back([&, t]() {
            for (int it = 0; it < ET_ITER_COUNT; ++it) {
                const int pattern = (t + it) % ET_PATTERN_MOD;
                float in_buf[ET_IO_ELEM_COUNT];
                float out_buf[ET_IO_ELEM_COUNT]{};
                for (int k = 0; k < ET_IO_ELEM_COUNT; ++k) {
                    in_buf[k] = ET_INPUT_SCALE *
                        static_cast<float>((t + it + k) % ET_PATTERN_MOD - ET_PATTERN_BIAS);
                }
                litenpu::executorch::TensorView ins[1];
                litenpu::executorch::TensorView outs[1];
                fill_tensor_view(&ins[0], in_buf, litenpu::executorch::ScalarType::Float);
                fill_tensor_view(&outs[0], out_buf, litenpu::executorch::ScalarType::Float);
                litenpu::executorch::EValueSpan in_sp{ins, 1};
                litenpu::executorch::EValueSpan out_sp{outs, 1};
                litenpu_run_stats_t stats{};
                const int rc = backend.execute(handle, in_sp, out_sp, &stats);
                const uint8_t *ref_row =
                    ref_rows + static_cast<size_t>(pattern) * ET_IO_ELEM_COUNT * sizeof(float);
                const bool bytes_match =
                    std::memcmp(out_buf, ref_row, sizeof(out_buf)) == 0;
                if (rc != LITENPU_OK ||
                    stats.total_layers != ET_TOTAL_LAYERS ||
                    stats.hw_layers != ET_HW_LAYERS ||
                    stats.cpu_fallback_layers != ET_CPU_LAYERS ||
                    !bytes_match) {
                    err_cnt.fetch_add(1);
                }
            }
        });
    }
    for (auto &th : threads) th.join();
    if (err_cnt.load() != 0) {
        backend.destroy(handle);
        return ET_EXIT_THREADS;
    }
    const char *err_ok = litenpu::executorch::LiteNPUBackend::last_error(handle);
    if (err_ok == nullptr || err_ok[0] != '\0') {
        backend.destroy(handle);
        return ET_EXIT_LAST_ERROR;
    }

    /* Error propagation: wrong arg span count -> deterministic INVALID_ARG + padded last_error. */
    litenpu::executorch::TensorView bad_args[ET_BAD_ARGS_COUNT];
    litenpu::executorch::EValueSpan bad_sp{bad_args, ET_BAD_ARGS_COUNT};
    if (backend.execute(handle, bad_sp) != LITENPU_ERR_INVALID_ARG) {
        backend.destroy(handle);
        return ET_EXIT_BAD_ARGS;
    }
    const char *bad_err = litenpu::executorch::LiteNPUBackend::last_error(handle);
    if (bad_err == nullptr || std::strstr(bad_err, "mismatch") == nullptr) {
        backend.destroy(handle);
        return ET_EXIT_BAD_ARGS;
    }

    /* Error propagation: unsupported tensor dtype -> deterministic UNSUPPORTED_DTYPE. */
    float valid_in[ET_IO_ELEM_COUNT]{};
    float valid_out[ET_IO_ELEM_COUNT]{};
    litenpu::executorch::TensorView bad_dtype_args[2];
    fill_tensor_view(&bad_dtype_args[0], valid_in, litenpu::executorch::ScalarType::Unknown);
    fill_tensor_view(&bad_dtype_args[1], valid_out, litenpu::executorch::ScalarType::Float);
    litenpu::executorch::EValueSpan bad_dtype_sp{bad_dtype_args, 2};
    if (backend.execute(handle, bad_dtype_sp) != LITENPU_ERR_UNSUPPORTED_DTYPE) {
        backend.destroy(handle);
        return ET_EXIT_BAD_DTYPE;
    }
    const char *dtype_err = litenpu::executorch::LiteNPUBackend::last_error(handle);
    if (dtype_err == nullptr || dtype_err[0] == '\0') {
        backend.destroy(handle);
        return ET_EXIT_BAD_DTYPE;
    }

    /* Negative init: mismatched device geometry must fail deterministically. */
    {
        litenpu::executorch::BackendHandle *bad_handle = nullptr;
        litenpu::executorch::ProcessedBlob pb{blob.data(), blob.size()};
        std::vector<litenpu::executorch::CompileSpec> bad_specs{
            {"device_uri", ET_MISMATCH_GEOM_URI},
            {"fallback_policy", ET_FALLBACK_AUTO},
        };
        if (backend.init(pb, bad_specs, &bad_handle) != LITENPU_ERR_HW_CAPS_MISMATCH ||
            bad_handle != nullptr) {
            backend.destroy(handle);
            return ET_EXIT_MISMATCH_INIT;
        }
    }

    /* Positive ETLT-embedded fallback_policy=disabled path on a pure-HW single-step package. */
    {
        litenpu::executorch::LiteNPUBackend disabled_backend;
        litenpu::executorch::BackendHandle *disabled_handle = nullptr;
        litenpu::executorch::ProcessedBlob pb{blob.data(), blob.size()};
        std::vector<litenpu::executorch::CompileSpec> specs{
            {"device_uri", ET_MOCK_URI},
        };
        if (disabled_backend.init(pb, specs, &disabled_handle) != LITENPU_OK ||
            disabled_handle == nullptr) {
            backend.destroy(handle);
            return ET_EXIT_DISABLED_POLICY;
        }
        float in_buf[ET_IO_ELEM_COUNT];
        float out_buf[ET_IO_ELEM_COUNT]{};
        for (int k = 0; k < ET_IO_ELEM_COUNT; ++k) {
            in_buf[k] = ET_INPUT_SCALE *
                static_cast<float>((k % ET_PATTERN_MOD) - ET_PATTERN_BIAS);
        }
        litenpu::executorch::TensorView ins[1];
        litenpu::executorch::TensorView outs[1];
        fill_tensor_view(&ins[0], in_buf, litenpu::executorch::ScalarType::Float);
        fill_tensor_view(&outs[0], out_buf, litenpu::executorch::ScalarType::Float);
        litenpu::executorch::EValueSpan in_sp{ins, 1};
        litenpu::executorch::EValueSpan out_sp{outs, 1};
        const int drc = disabled_backend.execute(disabled_handle, in_sp, out_sp);
        const bool dmatch = std::memcmp(out_buf, ref_rows, sizeof(out_buf)) == 0;
        disabled_backend.destroy(disabled_handle);
        if (drc != LITENPU_OK || !dmatch) {
            backend.destroy(handle);
            return ET_EXIT_DISABLED_POLICY;
        }
    }

    backend.destroy(handle);
    std::printf("PASS ET_CPP_THREADS_AND_COPY rc=%d\n", LITENPU_OK);
    return ET_EXIT_OK;
}
""",
            encoding="utf-8",
        )
        comp = subprocess.run(
            [
                cxx,
                "-std=c++17",
                "-O1",
                "-g",
                "-fsanitize=address,undefined",
                "-Wall",
                "-Wextra",
                "-Werror",
                f"-I{inc_dir}",
                f"-I{et_dir}",
                str(cpp_thr),
                str(et_dir / "litenpu_et_backend.cpp"),
                "-Wl,--whole-archive",
                str(drv_lib),
                "-Wl,--no-whole-archive",
                "-pthread",
                "-lm",
                "-o",
                str(bin_thr),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(comp.returncode, 0, f"Thread test compile failed:\n{comp.stderr}")
        run_thr = subprocess.run(
            [str(bin_thr), str(blob_path), str(ref_path)],
            env={**get_tool_env(), "ASAN_OPTIONS": "detect_leaks=1:abort_on_error=1"},
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        self.assertEqual(run_thr.returncode, 0, f"Thread test failed:\n{run_thr.stdout}\n{run_thr.stderr}")
        self.assertIn("PASS ET_CPP_THREADS_AND_COPY", run_thr.stdout)
        self.assertIn("rc=0", run_thr.stdout)

        # 3. Verify LiteNPUETBackend::execute() real execution with strides==nullptr (no silent skip).
        et_headers = et_src / "runtime" / "core" / "portable_type" / "tensor_impl.h"
        et_src_link = et_x86 / "_et_src_link"
        et_exec_lib = et_x86 / "cmake_build" / "libexecutorch.a"
        et_core_lib = et_x86 / "cmake_build" / "libexecutorch_core.a"
        et_cmake_include = et_x86 / "cmake_build" / "include"
        self.assertTrue(
            et_headers.is_file()
            and et_src_link.is_dir()
            and et_exec_lib.is_file()
            and et_core_lib.is_file()
            and et_cmake_include.is_dir(),
            "ExecuTorch x86 build artifacts are required for null-stride wrapper test (no silent skip)",
        )
        cpp_ns = self._work_root / "test_et_null_strides.cpp"
        bin_ns = self._work_root / "test_et_null_strides"
        cpp_ns.write_text(
            r"""
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <vector>
#include <executorch/runtime/core/exec_aten/exec_aten.h>
#include <executorch/runtime/core/memory_allocator.h>
#include <executorch/runtime/platform/runtime.h>
#include "litenpu_et_backend.h"

#define ET_ARENA_BYTES 4096
#define ET_IO_ELEM_COUNT 16
#define ET_TENSOR_RANK 2
#define ET_TENSOR_DIM0 1
#define ET_TENSOR_DIM1 16
#define ET_INPUT_SCALE 0.05f
#define ET_INPUT_OFFSET 8
#define ET_FILL_BYTE 0x55u
#define ET_MOCK_URI "mock://?features=0x3&onchip_kb=64"
#define ET_BAD_ARGS_COUNT 1
#define ET_EXIT_OK 0
#define ET_EXIT_USAGE 2
#define ET_EXIT_READ_FILES 3
#define ET_EXIT_INIT 4
#define ET_EXIT_EXEC 5
#define ET_EXIT_BYTES 6
#define ET_EXIT_NEGATIVE 7

namespace {

bool read_bytes(const char *path, std::vector<uint8_t> *out)
{
    if (path == nullptr || out == nullptr) {
        return false;
    }
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        return false;
    }
    const std::streamoff end = ifs.tellg();
    if (end < 0) {
        return false;
    }
    const size_t sz = static_cast<size_t>(end);
    ifs.seekg(0, std::ios::beg);
    out->resize(sz);
    if (sz > 0u) {
        ifs.read(reinterpret_cast<char *>(out->data()), static_cast<std::streamsize>(sz));
    }
    return static_cast<bool>(ifs) || ifs.eof();
}

} // namespace

int main(int argc, char **argv)
{
    if (argc != 3) return ET_EXIT_USAGE;
    executorch::runtime::runtime_init();

    std::vector<uint8_t> blob;
    std::vector<uint8_t> ref_bytes;
    const size_t ref_nbytes = static_cast<size_t>(ET_IO_ELEM_COUNT) * sizeof(float);
    if (!read_bytes(argv[1], &blob) || blob.empty() ||
        !read_bytes(argv[2], &ref_bytes) || ref_bytes.size() != ref_nbytes) {
        return ET_EXIT_READ_FILES;
    }

    uint8_t arena[ET_ARENA_BYTES];
    executorch::runtime::MemoryAllocator alloc(sizeof(arena), arena);
    executorch::runtime::BackendInitContext init_ctx(&alloc);

    auto free_cb = [](void *ctx, void *data, size_t size) {
        auto *vec = static_cast<std::vector<uint8_t> *>(ctx);
        if (data != nullptr && size > 0u) {
            std::memset(data, ET_FILL_BYTE, size);
        }
        if (vec != nullptr) {
            vec->clear();
        }
    };
    executorch::runtime::FreeableBuffer fb(blob.data(), blob.size(), free_cb, &blob);
    const char *uri = ET_MOCK_URI;
    executorch::runtime::CompileSpec specs[1] = {
        {"device_uri", {const_cast<char *>(uri), std::strlen(uri)}}
    };

    litenpu::executorch::LiteNPUETBackend et_be;
    auto res = et_be.init(init_ctx, &fb, {specs, 1});
    if (!res.ok()) return ET_EXIT_INIT;

    float in_buf[ET_IO_ELEM_COUNT]{};
    float out_buf[ET_IO_ELEM_COUNT]{};
    for (int i = 0; i < ET_IO_ELEM_COUNT; ++i) {
        in_buf[i] = ET_INPUT_SCALE * static_cast<float>(i - ET_INPUT_OFFSET);
    }
    executorch::aten::TensorImpl::SizesType sizes[ET_TENSOR_RANK] = {
        ET_TENSOR_DIM0, ET_TENSOR_DIM1
    };
    /* Explicitly omit dim_order and strides (nullptr) to verify NULL-stride safety. */
    executorch::aten::TensorImpl in_impl(
        executorch::aten::ScalarType::Float, ET_TENSOR_RANK, sizes, in_buf, nullptr, nullptr);
    executorch::aten::TensorImpl out_impl(
        executorch::aten::ScalarType::Float, ET_TENSOR_RANK, sizes, out_buf, nullptr, nullptr);
    executorch::aten::Tensor in_t(&in_impl);
    executorch::aten::Tensor out_t(&out_impl);
    executorch::runtime::EValue ev_in(in_t);
    executorch::runtime::EValue ev_out(out_t);
    executorch::runtime::EValue *args[2] = {&ev_in, &ev_out};
    executorch::runtime::BackendExecutionContext exec_ctx;
    const auto rc = et_be.execute(exec_ctx, res.get(), {args, 2});
    if (rc != executorch::runtime::Error::Ok) {
        et_be.destroy(res.get());
        return ET_EXIT_EXEC;
    }
    if (std::memcmp(out_buf, ref_bytes.data(), sizeof(out_buf)) != 0) {
        et_be.destroy(res.get());
        return ET_EXIT_BYTES;
    }
    const auto bad_rc = et_be.execute(exec_ctx, res.get(), {args, ET_BAD_ARGS_COUNT});
    et_be.destroy(res.get());
    if (bad_rc != executorch::runtime::Error::InvalidArgument) {
        return ET_EXIT_NEGATIVE;
    }
    std::printf("PASS ET_NULL_STRIDES rc=%d\n", static_cast<int>(rc));
    return ET_EXIT_OK;
}
""",
            encoding="utf-8",
        )
        comp_ns = subprocess.run(
            [
                cxx,
                "-std=c++17",
                "-O2",
                "-fno-exceptions",
                "-fno-rtti",
                "-DEXECUTORCH_HEADER_AVAILABLE",
                "-DC10_USING_CUSTOM_GENERATED_MACROS",
                "-DET_LOG_ENABLED=0",
                "-Wall",
                "-Wextra",
                "-Werror",
                f"-I{inc_dir}",
                f"-I{et_dir}",
                "-isystem", str(et_src_link),
                "-isystem", str(et_src / "runtime" / "core" / "portable_type" / "c10"),
                "-isystem", str(et_cmake_include),
                str(cpp_ns),
                str(et_dir / "litenpu_et_backend.cpp"),
                "-Wl,--whole-archive",
                str(et_exec_lib),
                str(drv_lib),
                "-Wl,--no-whole-archive",
                str(et_core_lib),
                "-pthread",
                "-lm",
                "-o",
                str(bin_ns),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(comp_ns.returncode, 0, f"Null-stride test compile failed:\n{comp_ns.stderr}")
        run_ns = subprocess.run(
            [str(bin_ns), str(blob_path), str(ref_ns_path)],
            env=get_tool_env(),
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        self.assertEqual(run_ns.returncode, 0, f"Null-stride test failed:\n{run_ns.stdout}\n{run_ns.stderr}")
        self.assertIn("PASS ET_NULL_STRIDES", run_ns.stdout)

    def test_07_real_et_venv_export_and_runner_0ulp(self) -> None:
        """Exercise real PyTorch/ExecuTorch PT2E export + fresh x86 `et_runner` execution.

        Phase 5 verifies positive delegated quantized execution for both `q_pte`
        (`fallback_policy='disabled'`, RichCNN with a layout-only `Flatten`/`COPY_STRIDED`
        step accepted by the layout/CPU-fallback classification fix) and `q_auto_pte`
        (RichCNN(3) `auto_cpu`), honest-tolerance comparison for both, selective CPU-only
        FP32 execution, plus deterministic tolerance-mismatch, NaN-reference and absent-URI
        negative checks.
        """
        et_py = get_build_dir("et_venv", "bin", "python")
        self.assertTrue(et_py.is_file(), "build/et_venv real export environment is required (no silent skip)")

        work = self._work_root / "real_et_e2e"
        work.mkdir(parents=True, exist_ok=True)
        q_pte = work / "ops_q.pte"
        q_auto_pte = work / "ops_q_auto.pte"
        fp_pte = work / "ops_fp.pte"
        fp_sel_pte = work / "ops_fp_sel.pte"
        in_bin = work / "ops_in.bin"
        in3_bin = work / "ops_in3.bin"
        ref_bin = work / "ops_ref.bin"
        ref3_bin = work / "ops_ref3.bin"
        fp_sel_in = work / "ops_fp_sel_in.bin"
        fp_sel_ref = work / "ops_fp_sel_ref.bin"

        export_script = work / "run_export.py"
        export_script.write_text(
            r"""
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import executorch.exir as exir
from executorch.backends.xnnpack.quantizer.xnnpack_quantizer import (
    XNNPACKQuantizer,
    get_symmetric_quantization_config,
)
from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e, prepare_pt2e

from adapters.executorch.aot_partitioner import LiteNPUPartitioner, export_to_litenpu_pte
from litenpu.common import HardwareConfig


class RichCNN(nn.Module):
    def __init__(self, in_ch: int = 16):
        super().__init__()
        self.c1 = nn.Conv2d(in_ch, 16, 3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.apool = nn.AvgPool2d(2, count_include_pad=True)
        self.c2 = nn.Conv2d(16, 16, 1)
        self.fc = nn.Linear(16, 8)

    def forward(self, x):
        y = F.gelu(self.c1(x), approximate="tanh")
        y = self.pool(y)
        y = F.pad(y, (1, 1, 1, 1), value=0.0)
        y = self.apool(y)
        y = F.interpolate(y, scale_factor=2.0, mode="nearest")
        y = self.c2(y) + y
        y = y.mean(dim=(-2, -1), keepdim=True).flatten(1)
        return self.fc(y)


class SelectiveFP32Net(nn.Module):
    def forward(self, x):
        return F.gelu(F.relu(x) + x)


def export_quant(model_mod, x_inp, fallback_pol, out_pte, out_in, out_ref):
    cfg = HardwareConfig(features="CNN", onchip_arena_bytes=65536)
    eg = torch.export.export(model_mod, (x_inp,), strict=True).module()
    quantizer = XNNPACKQuantizer()
    quantizer.set_global(get_symmetric_quantization_config(is_per_channel=True, is_qat=False))
    prep = prepare_pt2e(eg, quantizer)
    with torch.no_grad():
        prep(x_inp)
    qmod = convert_pt2e(prep)
    ep = torch.export.export(qmod, (x_inp,), strict=True)
    edge_mgr = exir.to_edge_transform_and_lower(
        ep,
        partitioner=[LiteNPUPartitioner(hw_config=cfg, fallback_policy=fallback_pol)],
    )
    delegated = any(
        n.op == "call_function" and "executorch_call_delegate" in str(n.target)
        for n in edge_mgr.exported_program().graph_module.graph.nodes
    )
    assert delegated, f"Expected quantize=True ({fallback_pol}) to delegate to LiteNPUBackend"
    et_prog = edge_mgr.to_executorch()
    with open(out_pte, "wb") as f:
        f.write(bytes(et_prog.buffer))
    with torch.no_grad():
        ref = np.ascontiguousarray(qmod(x_inp).cpu().numpy(), dtype=np.float32)
    np.ascontiguousarray(x_inp.numpy(), dtype=np.float32).tofile(out_in)
    ref.tofile(out_ref)


torch.manual_seed(7)
m16 = RichCNN(16).eval()
x16 = torch.randn(1, 16, 8, 8)
cfg = HardwareConfig(features="CNN", onchip_arena_bytes=65536)

# 1. quantize=False must NOT crash preprocess() and must keep FP32 graph on CPU (0 delegates)
ep_fp = torch.export.export(m16, (x16,), strict=True)
edge_fp = exir.to_edge_transform_and_lower(
    ep_fp,
    partitioner=[LiteNPUPartitioner(hw_config=cfg, fallback_policy="disabled")],
)
assert not any(
    n.op == "call_function" and "executorch_call_delegate" in str(n.target)
    for n in edge_fp.exported_program().graph_module.graph.nodes
), "Unexpected LiteNPU delegation for quantize=False FP32 RichCNN"
fp_bytes = export_to_litenpu_pte(
    m16,
    (x16,),
    output_path=sys.argv[2],
    hw_config=cfg,
    fallback_policy="disabled",
    quantize=False,
)
assert len(fp_bytes) > 0

# 1b. Selective-ops-covered FP32 model with quantize=False for runner execution check
msel = SelectiveFP32Net().eval()
xsel = torch.randn(1, 8, 4, 4)
fp_sel_bytes = export_to_litenpu_pte(
    msel,
    (xsel,),
    output_path=sys.argv[8],
    hw_config=cfg,
    fallback_policy="disabled",
    quantize=False,
)
assert len(fp_sel_bytes) > 0
with torch.no_grad():
    np.ascontiguousarray(msel(xsel).cpu().numpy(), dtype=np.float32).tofile(sys.argv[10])
np.ascontiguousarray(xsel.numpy(), dtype=np.float32).tofile(sys.argv[9])

# 2. quantize=True with DMA-aligned entry (in_ch=16) delegates cleanly under fallback_policy='disabled'
export_quant(m16, x16, "disabled", sys.argv[1], sys.argv[3], sys.argv[4])

# 3. quantize=True with 3-ch RGB entry (in_ch=3) compiles v6 input prepack cleanly under fallback_policy='auto_cpu'
m3 = RichCNN(3).eval()
x3 = torch.randn(1, 3, 8, 8)
export_quant(m3, x3, "auto_cpu", sys.argv[5], sys.argv[6], sys.argv[7])
print("EXPORT_OK")
""",
            encoding="utf-8",
        )

        env = {**get_tool_env(), "PYTHONPATH": str(_REPO_ROOT)}
        proc = subprocess.run(
            [
                str(et_py), str(export_script),
                str(q_pte), str(fp_pte), str(in_bin), str(ref_bin),
                str(q_auto_pte), str(in3_bin), str(ref3_bin),
                str(fp_sel_pte), str(fp_sel_in), str(fp_sel_ref),
            ],
            cwd=str(_REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"et_venv export failed:\n{proc.stdout}\n{proc.stderr}")
        self.assertIn("EXPORT_OK", proc.stdout)

        for pte_p in (q_pte, q_auto_pte, fp_pte, fp_sel_pte):
            self.assertTrue(pte_p.is_file() and pte_p.stat().st_size > 0, f"{pte_p.name} missing/empty")
            raw = pte_p.read_bytes()
            self.assertEqual(raw[4:8], b"ET12", f"{pte_p.name} missing ET12 flatbuffer magic")
        for delegated_pte in (q_pte, q_auto_pte):
            raw = delegated_pte.read_bytes()
            self.assertIn(b"LiteNPU", raw, f"{delegated_pte.name} missing LiteNPU delegate")
            self.assertIn(b"ETLT", raw, f"{delegated_pte.name} missing ETLT delegate payload")

        # Fresh x86 ExecuTorch runner linked against the current adapter + current mock driver.
        et_x86_runner = self._build_x86_et_runner()
        runner_env = {**env, "LITENPU_ALLOW_MOCK_FALLBACK": "1"}

        # 1. Delegated quantized RichCNN(3, auto_cpu) PTE executes on the mock backend.
        r_q_auto = subprocess.run(
            [
                str(et_x86_runner),
                "--pte", str(q_auto_pte),
                "--in", str(in3_bin),
                "--ref", str(ref3_bin),
                "--tol", str(_ET_RUNNER_Q_TOL),
            ],
            env=runner_env,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        self.assertEqual(
            r_q_auto.returncode,
            0,
            f"x86 et_runner delegated run failed:\n{r_q_auto.stdout}\n{r_q_auto.stderr}",
        )
        self.assertIn("PASS ET_RUNNER", r_q_auto.stdout)
        self.assertIn("delegated=1", r_q_auto.stdout)
        self.assertNotIn("NaN", r_q_auto.stdout + r_q_auto.stderr)
        q_auto_diff = re.search(r"max_abs_diff=([0-9.eE+-]+)", r_q_auto.stdout)
        self.assertIsNotNone(q_auto_diff, r_q_auto.stdout)
        self.assertLessEqual(float(q_auto_diff.group(1)), _ET_RUNNER_Q_TOL)

        # 1b. Delegated quantized RichCNN(16) with fallback_policy='disabled' + layout-only
        #     Flatten/COPY_STRIDED step executes on the mock backend (DISABLED layout fix).
        r_q_disabled = subprocess.run(
            [
                str(et_x86_runner),
                "--pte", str(q_pte),
                "--in", str(in_bin),
                "--ref", str(ref_bin),
                "--tol", str(_ET_RUNNER_Q_TOL),
            ],
            env=runner_env,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        self.assertEqual(
            r_q_disabled.returncode,
            0,
            f"x86 et_runner disabled-layout delegated run failed:\n"
            f"{r_q_disabled.stdout}\n{r_q_disabled.stderr}",
        )
        self.assertIn("PASS ET_RUNNER", r_q_disabled.stdout)
        self.assertIn("delegated=1", r_q_disabled.stdout)
        self.assertNotIn("NaN", r_q_disabled.stdout + r_q_disabled.stderr)
        q_disabled_diff = re.search(r"max_abs_diff=([0-9.eE+-]+)", r_q_disabled.stdout)
        self.assertIsNotNone(q_disabled_diff, r_q_disabled.stdout)
        self.assertLessEqual(float(q_disabled_diff.group(1)), _ET_RUNNER_Q_TOL)

        # 2. Selective-ops FP32 CPU-only PTE executes without NPU/mock fallback.
        r_fp_sel = subprocess.run(
            [
                str(et_x86_runner),
                "--pte", str(fp_sel_pte),
                "--in", str(fp_sel_in),
                "--ref", str(fp_sel_ref),
                "--tol", str(_ET_RUNNER_FP_TOL),
            ],
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        self.assertEqual(
            r_fp_sel.returncode,
            0,
            f"x86 et_runner selective FP32 run failed:\n{r_fp_sel.stdout}\n{r_fp_sel.stderr}",
        )
        self.assertIn("PASS ET_RUNNER", r_fp_sel.stdout)
        self.assertIn("delegated=0", r_fp_sel.stdout)
        fp_sel_diff = re.search(r"max_abs_diff=([0-9.eE+-]+)", r_fp_sel.stdout)
        self.assertIsNotNone(fp_sel_diff, r_fp_sel.stdout)
        self.assertLessEqual(float(fp_sel_diff.group(1)), _ET_RUNNER_FP_TOL)

        # 3. Negative tolerance check: exact-zero tolerance must deterministically reject the
        #    4-ULP delegated mismatch instead of silently passing.
        r_tol = subprocess.run(
            [
                str(et_x86_runner),
                "--pte", str(q_auto_pte),
                "--in", str(in3_bin),
                "--ref", str(ref3_bin),
                "--tol", "0.0",
            ],
            env=runner_env,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        self.assertEqual(r_tol.returncode, _ET_RUNNER_FAIL_EXIT, r_tol.stdout + r_tol.stderr)
        self.assertNotIn("PASS ET_RUNNER", r_tol.stdout)
        self.assertIn("FP32 mismatch", r_tol.stderr)
        self.assertIn("tol=0", r_tol.stderr)

        # 4. Negative NaN-reference check: NaN reference output must fail deterministically.
        ref3_raw = bytearray(ref3_bin.read_bytes())
        self.assertGreaterEqual(len(ref3_raw), 4)
        ref3_raw[0:4] = np.float32(np.nan).tobytes()
        nan_ref_path = work / "ops_ref3_nan.bin"
        nan_ref_path.write_bytes(bytes(ref3_raw))
        r_nan = subprocess.run(
            [
                str(et_x86_runner),
                "--pte", str(q_auto_pte),
                "--in", str(in3_bin),
                "--ref", str(nan_ref_path),
                "--tol", str(_ET_RUNNER_Q_TOL),
            ],
            env=runner_env,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        self.assertEqual(r_nan.returncode, _ET_RUNNER_FAIL_EXIT, r_nan.stdout + r_nan.stderr)
        self.assertNotIn("PASS ET_RUNNER", r_nan.stdout)
        self.assertIn("NaN at output[0]", r_nan.stderr)

        # 5. Negative absent-device URI check: without mock fallback, a missing NPU URI must fail
        #    cleanly (nonzero exit, no crash/signal) instead of falling back silently.
        neg_env = {k: v for k, v in env.items() if k != "LITENPU_ALLOW_MOCK_FALLBACK"}
        neg_env["LITENPU_DEVICE_URI"] = "npu://99"
        r_neg = subprocess.run(
            [
                str(et_x86_runner),
                "--pte", str(q_auto_pte),
                "--in", str(in3_bin),
                "--ref", str(ref3_bin),
                "--tol", str(_ET_RUNNER_Q_TOL),
            ],
            env=neg_env,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        self.assertNotEqual(r_neg.returncode, 0, "absent device URI unexpectedly succeeded")
        self.assertGreater(r_neg.returncode, 0, f"et_runner terminated by signal {-r_neg.returncode}")
        self.assertIn("FAIL:", r_neg.stderr)
        self.assertNotIn("PASS ET_RUNNER", r_neg.stdout)

    def test_08_rv32_abi_flags_and_no_cxa_atexit_stub(self) -> None:
        """Verify RV32 CMake flags retain -fno-threadsafe-statics and musl provides __cxa_atexit."""
        rv32_dir = get_build_dir("verify_p4_et_rv32")
        flags_make = rv32_dir / "cmake_build" / "CMakeFiles" / "executorch_core.dir" / "flags.make"
        runner_elf = rv32_dir / "et_runner_rv32"
        self.assertTrue(
            flags_make.is_file() and runner_elf.is_file(),
            "build/verify_p4_et_rv32 artifacts are required (no silent skip)",
        )

        flags_txt = flags_make.read_text(encoding="utf-8")
        self.assertIn("-fno-threadsafe-statics", flags_txt)
        self.assertIn("-D_GLIBCXX_EXTERN_TEMPLATE=0", flags_txt)

        env = get_tool_env()
        readelf = (
            shutil.which("rv32ima-linux-musl-readelf", path=env.get("PATH"))
            or str(get_build_dir("riscv_linux_cache", "bin", "rv32ima-linux-musl-readelf"))
        )
        self.assertTrue(
            Path(readelf).is_file() or shutil.which(readelf, path=env.get("PATH")),
            "rv32ima-linux-musl-readelf is required for RV32 symbol check (no silent skip)",
        )
        sym = subprocess.run(
            [readelf, "-sW", str(runner_elf)],
            env=env,
            capture_output=True,
            text=True,
            timeout=15,
            check=True,
        )
        cxa_atexit_lines = [ln for ln in sym.stdout.splitlines() if "__cxa_atexit" in ln]
        self.assertTrue(cxa_atexit_lines, "Expected __cxa_atexit symbol in et_runner_rv32")
        for ln in cxa_atexit_lines:
            self.assertIn("UND", ln, f"__cxa_atexit must remain UND (musl), found local stub: {ln}")
        self.assertNotIn("__cxa_guard_acquire", sym.stdout)

    def test_09_real_et_venv_cpu_between_qdq_export_registers_quantized_out_variants(self) -> None:
        """`export_to_litenpu_pte` must succeed when ops stay on CPU between Q/DQ pairs (needs quantized out variants)."""
        et_py = get_build_dir("et_venv", "bin", "python")
        self.assertTrue(et_py.is_file(), "build/et_venv real export environment is required (no silent skip)")

        work = self._work_root / "real_et_cpu_qdq"
        work.mkdir(parents=True, exist_ok=True)
        script = work / "run_export_cpu_qdq.py"
        script.write_text(
            r"""
import sys
import torch
import torch.nn as nn
from adapters.executorch.aot_partitioner import export_to_litenpu_pte
from litenpu.common import HardwareConfig


class ConvMean(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(16, 16, 3, padding=1)

    def forward(self, x):
        return self.conv(x).mean((2, 3))


class ConvAddAlpha(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(16, 16, 3, padding=1)

    def forward(self, x):
        y = self.conv(x)
        return torch.add(y, x, alpha=2)


torch.manual_seed(3)
cfg = HardwareConfig(features="CNN", onchip_arena_bytes=65536)
for i, cls in enumerate((ConvMean, ConvAddAlpha)):
    pte = export_to_litenpu_pte(
        cls().eval(),
        (torch.randn(1, 16, 8, 8),),
        output_path=sys.argv[1 + i],
        hw_config=cfg,
        fallback_policy="auto_cpu",
        quantize=True,
    )
    assert isinstance(pte, bytes) and len(pte) > 0
    # Q/DQ pairs left on CPU between delegated partitions must be lowered to executable out variants.
    assert pte[4:8] == b"ET12", pte[:8]
    assert b"quantize_per_tensor" in pte, f"{cls.__name__}: expected CPU Q/DQ ops in the program"
    assert b"LiteNPU" in pte, f"{cls.__name__}: expected a LiteNPU delegate"
print("EXPORT_OK")
""",
            encoding="utf-8",
        )

        outs = [work / "conv_mean.pte", work / "conv_add_alpha.pte"]
        for o in outs:
            o.unlink(missing_ok=True)
        env = {**get_tool_env(), "PYTHONPATH": str(_REPO_ROOT)}
        proc = subprocess.run(
            [str(et_py), str(script), *(str(o) for o in outs)],
            cwd=str(_REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"et_venv CPU-between-QDQ export failed:\n{proc.stdout}\n{proc.stderr}")
        self.assertIn("EXPORT_OK", proc.stdout)
        for o in outs:
            self.assertGreater(o.stat().st_size, 0, f"{o.name} is empty")


if __name__ == "__main__":
    unittest.main()
