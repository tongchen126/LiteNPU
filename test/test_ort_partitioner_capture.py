#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause
#

"""ORT partitioner outer-scope capture (`If`/`Loop`/`Scan`) + plugin/ORT unload-order regression tests."""

from __future__ import annotations

import ctypes.util
import os
from pathlib import Path
import shutil
import subprocess
import unittest

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

try:
    import onnxruntime as ort
except ImportError:  # pragma: no cover - optional dependency
    ort = None

from litenpu.common import DType, HardwareConfig, get_build_dir, get_tool_env
from litenpu.driver import get_driver_include_dir
from litenpu.adapters.onnxruntime.ep_partitioner import (
    LITENPU_CUSTOM_OP_DOMAIN,
    LITENPU_CUSTOM_OP_NAME,
    _node_all_inputs,
    partition_onnx_for_litenpu,
)
from test.harness import OnnxQDQGraphBuilder

_REPO_ROOT  = Path(__file__).resolve().parents[1]
_MOCK_URI   = "mock://?features=0x3&onchip_kb=64"
_SHAPE      = [1, 16, 4, 4]
# Keep the fixture HardwareConfig on-chip arena consistent with `_MOCK_URI` (`onchip_kb=64`).
_CFG_CNN    = HardwareConfig(features="CNN", onchip_arena_bytes=65536)


# Helpers ------------------------------------------------------------------------------------------

def _branch(name: str, node: onnx.NodeProto, out_name: str) -> onnx.GraphProto:
    """One-node `If` branch graph with a float output (no formal inputs: all data is captured)."""
    return helper.make_graph(
        [node], name, [], [helper.make_tensor_value_info(out_name, TensorProto.FLOAT, _SHAPE)]
    )


def _build_conv_model(rng_seed: int = 1) -> tuple[OnnxQDQGraphBuilder, str]:
    rng = np.random.default_rng(rng_seed)
    b = OnnxQDQGraphBuilder("capture_case", act_dtype=DType.INT8)
    x_dq = b.qdq("X", "in", 0.03, -4)
    c0 = b.conv2d(rng, x_dq, "conv0", 16, 16, kh=3, kw=3, pad=1, act="relu")
    return b, c0


def _build_if_captures_conv_output(variant: str) -> onnx.ModelProto:
    """`If` branches capture the DQ output of a Conv that will be offloaded (repro4)."""
    b, c0 = _build_conv_model()
    then_g = _branch("then", helper.make_node("Neg", [c0], ["t_o"]), "t_o")
    else_g = _branch("else", helper.make_node("Identity", [c0], ["e_o"]), "e_o")
    b.nodes.append(
        helper.make_node("If", ["cond"], ["if_o"], then_branch=then_g, else_branch=else_g, name="cpu_if")
    )
    y = b.qdq("if_o", "out", 0.035, -2) if variant == "qdq_after" else "if_o"
    m = b.finalize("X", tuple(_SHAPE), y, tuple(_SHAPE))
    m.graph.input.append(helper.make_tensor_value_info("cond", TensorProto.BOOL, []))
    return m


def _build_if_captures_top_level_initializer() -> onnx.ModelProto:
    """`If` branch references a top-level initializer used nowhere else (repro4b)."""
    b, c0 = _build_conv_model()
    m = b.finalize("X", tuple(_SHAPE), c0, tuple(_SHAPE))
    m.graph.initializer.append(numpy_helper.from_array(np.ones(_SHAPE, np.float32), "BIAS_ONLY_IN_IF"))
    then_g = _branch("then", helper.make_node("Add", ["X", "BIAS_ONLY_IN_IF"], ["t_o"]), "t_o")
    else_g = _branch("else", helper.make_node("Identity", ["X"], ["e_o"]), "e_o")
    m.graph.node.append(
        helper.make_node("If", ["cond"], ["Z"], then_branch=then_g, else_branch=else_g, name="cpu_if")
    )
    m.graph.input.append(helper.make_tensor_value_info("cond", TensorProto.BOOL, []))
    m.graph.output.append(helper.make_tensor_value_info("Z", TensorProto.FLOAT, _SHAPE))
    return m


def _build_if_captures_graph_input() -> onnx.ModelProto:
    """`If` branches capture the graph input `X` that the offloaded Conv also consumes (repro_ref)."""
    b, c0 = _build_conv_model()
    m = b.finalize("X", tuple(_SHAPE), c0, tuple(_SHAPE))
    then_g = _branch("then", helper.make_node("Neg", ["X"], ["t_o"]), "t_o")
    else_g = _branch("else", helper.make_node("Identity", ["X"], ["e_o"]), "e_o")
    m.graph.node.append(
        helper.make_node("If", ["cond"], ["Z"], then_branch=then_g, else_branch=else_g, name="cpu_if")
    )
    m.graph.input.append(helper.make_tensor_value_info("cond", TensorProto.BOOL, []))
    m.graph.output.append(helper.make_tensor_value_info("Z", TensorProto.FLOAT, _SHAPE))
    return m


def _build_constant_graph_output() -> onnx.ModelProto:
    """Initializer returned directly as a graph output (never produced by any node)."""
    b, c0 = _build_conv_model()
    m = b.finalize("X", tuple(_SHAPE), c0, tuple(_SHAPE))
    m.graph.initializer.append(numpy_helper.from_array(np.arange(4, dtype=np.float32), "K"))
    m.graph.output.append(helper.make_tensor_value_info("K", TensorProto.FLOAT, [4]))
    return m


def _partition(model: onnx.ModelProto) -> onnx.ModelProto:
    return partition_onnx_for_litenpu(
        model, hw_config=_CFG_CNN, fallback_policy="disabled", device_uri=_MOCK_URI
    )


def _produced_or_available(model: onnx.ModelProto) -> set[str]:
    avail = {i.name for i in model.graph.input} | {i.name for i in model.graph.initializer}
    for nd in model.graph.node:
        avail.update(o for o in nd.output if o)
    return avail


def _feeds(model: onnx.ModelProto, cond: bool = True) -> dict[str, np.ndarray]:
    feeds = {"X": np.random.default_rng(3).uniform(-1, 1, tuple(_SHAPE)).astype(np.float32)}
    if any(i.name == "cond" for i in model.graph.input):
        feeds["cond"] = np.array(cond)
    return feeds


def _ort_options(plugin: Path | None) -> "ort.SessionOptions":
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    if plugin is not None:
        so.register_custom_ops_library(str(plugin))
    return so


def _has_real_ort_header(cc: str) -> bool:
    cflags = subprocess.run(
        ["pkg-config", "--cflags-only-I", "libonnxruntime"], capture_output=True, text=True, check=False
    ).stdout.split() if shutil.which("pkg-config") else []
    src = (
        "#if defined(__has_include) && "
        "(__has_include(<onnxruntime_c_api.h>) || __has_include(<onnxruntime/onnxruntime_c_api.h>))\n"
        "int ok;\n#else\n#error missing\n#endif\n"
    )
    return subprocess.run(
        [cc, *cflags, "-E", "-x", "c", "-", "-o", os.devnull],
        input=src, capture_output=True, text=True, check=False,
    ).returncode == 0


# Unload-order probe (host dlclose()s ORT before the plugin) ---------------------------------------

_ORT_UNLOAD_PROBE_C = r"""
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdio.h>
#include <string.h>
#if __has_include(<onnxruntime_c_api.h>)
#  include <onnxruntime_c_api.h>
#else
#  include <onnxruntime/onnxruntime_c_api.h>
#endif

static int is_mapped(const char *lib)
{
    FILE *f = fopen("/proc/self/maps", "r");
    char line[1024];
    const char *base = strrchr(lib, '/');
    int found = 0;

    base = (base != NULL) ? base + 1 : lib;
    if (f == NULL) return -1;
    while (fgets(line, sizeof(line), f) != NULL) {
        if (strstr(line, base) != NULL) { found = 1; break; }
    }
    fclose(f);
    return found;
}

/* argv: <ort_lib> <plugin_so> <mode: destructor|release>; rc 77 = ORT unusable (skip) */
int main(int argc, char **argv)
{
    void *ort, *pl;
    const OrtApiBase *(*get_base)(void);
    const OrtApiBase *base;
    const OrtApi *api;
    OrtSessionOptions *opts = NULL;
    OrtStatus *(*reg)(OrtSessionOptions *, const OrtApiBase *);
    void (*release_domains)(void);
    OrtStatus *st;
    int ort_unmapped;
    int i;

    if (argc != 4) return 2;
    ort = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!ort) { fprintf(stderr, "dlopen ort: %s\n", dlerror()); return 77; }
    *(void **)(&get_base) = dlsym(ort, "OrtGetApiBase");
    if (!get_base) return 77;
    base = get_base();
    api = base->GetApi(ORT_API_VERSION);
    if (!api) { fprintf(stderr, "ORT lacks API v%d\n", (int)ORT_API_VERSION); return 77; }
    if (api->CreateSessionOptions(&opts) != NULL) return 2;

    pl = dlopen(argv[2], RTLD_NOW | RTLD_LOCAL);
    if (!pl) { fprintf(stderr, "dlopen plugin: %s\n", dlerror()); return 2; }
    *(void **)(&reg) = dlsym(pl, "RegisterCustomOps");
    *(void **)(&release_domains) = dlsym(pl, "litenpu_ort_custom_op_release_domains");
    if (!reg || !release_domains) { fprintf(stderr, "missing plugin symbols\n"); return 2; }

    for (i = 0; i < 2; ++i) { /* second call exercises the cached-domain path */
        st = reg(opts, base);
        if (st != NULL) { fprintf(stderr, "RegisterCustomOps failed\n"); return 3; }
    }
    api->ReleaseSessionOptions(opts);

    if (strcmp(argv[3], "release") == 0) {
        release_domains(); /* ORT still loaded here */
        release_domains(); /* idempotent */
    }

    (void)dlclose(ort);
    ort_unmapped = !is_mapped(argv[1]);
    (void)dlclose(pl);
    /* RTLD_NOLOAD is not reliable for NODELETE objects after dlclose(); /proc/self/maps shows the truth. */
    printf("ort_unmapped=%d plugin_pinned=%d\n", ort_unmapped, is_mapped(argv[2]));
    fflush(stdout);
    return 0; /* process exit runs the plugin destructor with ORT already unmapped */
}
"""


# Tests --------------------------------------------------------------------------------------------

class TestNodeAllInputs(unittest.TestCase):
    """Unit tests for `_node_all_inputs()` free-variable discovery."""

    def test_graph_attribute_free_variables_recursive_and_shadowing(self) -> None:
        inner_if = helper.make_node(
            "If", ["inner_cond"], ["inner_o"],
            then_branch=_branch("it", helper.make_node("Add", ["deep_outer", "local_t"], ["it_o"]), "it_o"),
            else_branch=_branch("ie", helper.make_node("Identity", ["outer_b"], ["ie_o"]), "ie_o"),
        )
        then_g = helper.make_graph(
            [helper.make_node("Neg", ["outer_a"], ["local_t"]), inner_if],
            "then",
            [],
            [helper.make_tensor_value_info("inner_o", TensorProto.FLOAT, [1])],
        )
        # Branch-local initializer and formal input must NOT be reported as captures.
        then_g.initializer.append(numpy_helper.from_array(np.zeros(1, np.float32), "outer_b"))
        then_g.input.append(helper.make_tensor_value_info("inner_cond", TensorProto.BOOL, []))
        else_g = _branch("else", helper.make_node("Identity", ["outer_c"], ["e_o"]), "e_o")
        node = helper.make_node("If", ["cond", "", "cond"], ["o"], then_branch=then_g, else_branch=else_g)

        names = _node_all_inputs(node)
        self.assertEqual(len(names), len(set(names)), f"duplicates in {names}")
        self.assertEqual(names[0], "cond")
        self.assertEqual(set(names), {"cond", "outer_a", "deep_outer", "outer_c"})

    def test_plain_node_has_no_captures_and_empty_names_dropped(self) -> None:
        node = helper.make_node("Add", ["a", "", "b"], ["c"])
        self.assertEqual(_node_all_inputs(node), ["a", "b"])

    def test_graphs_attribute_list(self) -> None:
        g0 = _branch("g0", helper.make_node("Identity", ["cap0"], ["o0"]), "o0")
        g1 = _branch("g1", helper.make_node("Identity", ["cap1"], ["o1"]), "o1")
        node = onnx.NodeProto()
        node.op_type = "Custom"
        node.input.append("x")
        attr = node.attribute.add()
        attr.name = "branches"
        attr.type = onnx.AttributeProto.GRAPHS
        attr.graphs.extend([g0, g1])
        self.assertEqual(_node_all_inputs(node), ["x", "cap0", "cap1"])


@unittest.skipIf(ort is None, "onnxruntime python package not available")
class TestOrtPartitionerCapture(unittest.TestCase):
    """Partitioned graphs must keep outer-scope captures of `If`/`Loop`/`Scan` bodies valid."""

    _plugin: Path | None = None
    _plugin_note: str = ""

    @classmethod
    def setUpClass(cls) -> None:
        cc = shutil.which(os.environ.get("CC", "").strip() or "gcc")
        if cc is None or shutil.which("make") is None:
            cls._plugin_note = "host C compiler / make unavailable"
            return
        if not _has_real_ort_header(cc):
            cls._plugin_note = "real ORT C headers unavailable"
            return
        work = get_build_dir("impl_ort", "ort_capture")
        work.mkdir(parents=True, exist_ok=True)
        proc = subprocess.run(
            [
                "make", "-C", str(_REPO_ROOT / "driver"), "all", "ort_plugin",
                f"CC={cc}", f"LITENPU_BUILD_DIR={os.path.relpath(work, _REPO_ROOT)}",
                "LITENPU_ENABLE_MOCK_BACKEND=1",
                f"-j{os.cpu_count() or 4}",
            ],
            cwd=str(_REPO_ROOT), env=get_tool_env(include_vivado=False),
            capture_output=True, text=True, timeout=300, check=False,
        )
        so_path = work / "driver" / "liblitenpu_ort.so"
        if proc.returncode != 0 or not so_path.is_file():
            cls._plugin_note = f"BUILD-FAILED:\n{proc.stdout}\n{proc.stderr}"
            return
        cls._plugin = so_path

    def _plugin_or_skip(self) -> Path:
        if self._plugin is None:
            if self._plugin_note.startswith("BUILD-FAILED"):
                self.fail(f"liblitenpu_ort.so build failed: {self._plugin_note}")
            self.skipTest(self._plugin_note or "liblitenpu_ort.so unavailable")
        return self._plugin

    # -- partition structure -------------------------------------------------------------------

    def _assert_partitioned_valid(self, part: onnx.ModelProto) -> None:
        self.assertTrue(
            any(n.domain == LITENPU_CUSTOM_OP_DOMAIN and n.op_type == LITENPU_CUSTOM_OP_NAME
                for n in part.graph.node),
            "Expected at least one LiteNPUSubgraph node",
        )
        onnx.checker.check_model(part, full_check=False)
        avail = _produced_or_available(part)
        for nd in part.graph.node:
            for name in _node_all_inputs(nd):
                self.assertIn(name, avail, f"{nd.op_type} captures undefined tensor {name!r}")

    def test_if_captures_prior_conv_output(self) -> None:
        for variant in ("qdq_after", "direct"):
            with self.subTest(variant=variant):
                model = _build_if_captures_conv_output(variant)
                onnx.checker.check_model(model, full_check=True)
                part = _partition(model)
                self._assert_partitioned_valid(part)
                if_node = next(n for n in part.graph.node if n.op_type == "If")
                captured = set(_node_all_inputs(if_node)) - {"cond"}
                cn = next(n for n in part.graph.node if n.op_type == LITENPU_CUSTOM_OP_NAME)
                # The captured Conv DQ output must be surfaced as an output of the LiteNPU subgraph.
                self.assertTrue(captured & set(cn.output), f"{captured} not exported by {list(cn.output)}")
                # Toposort must keep the producer before the capturing If.
                order = [n.op_type for n in part.graph.node]
                self.assertLess(order.index(LITENPU_CUSTOM_OP_NAME), order.index("If"))

    def test_if_captures_top_level_initializer_only(self) -> None:
        part = _partition(_build_if_captures_top_level_initializer())
        self._assert_partitioned_valid(part)
        self.assertIn("BIAS_ONLY_IN_IF", {i.name for i in part.graph.initializer})

    # -- real ORT session creation + reference equivalence --------------------------------------

    def _run_ort_vs_reference(self, model: onnx.ModelProto, conds: tuple[bool, ...] = (True, False)) -> None:
        from litenpu.adapters.onnxruntime.run_ort_litenpu import _emulate_partitioned_model_reference

        plugin = self._plugin_or_skip()
        part = _partition(model)
        self._assert_partitioned_valid(part)
        sess = ort.InferenceSession(
            part.SerializeToString(), _ort_options(plugin), providers=["CPUExecutionProvider"]
        )
        for cond in conds:
            feeds = _feeds(part, cond)
            got = sess.run(None, feeds)
            ref = _emulate_partitioned_model_reference(part, feeds, _CFG_CNN)
            self.assertEqual(len(got), len(ref))
            for g, r in zip(got, ref):
                np.testing.assert_array_equal(np.asarray(g), np.asarray(r))

    def test_ort_session_if_captures_conv_output(self) -> None:
        for variant in ("qdq_after", "direct"):
            with self.subTest(variant=variant):
                self._run_ort_vs_reference(_build_if_captures_conv_output(variant))

    def test_ort_session_if_captures_top_level_initializer(self) -> None:
        self._run_ort_vs_reference(_build_if_captures_top_level_initializer())

    def test_ort_session_if_captures_graph_input(self) -> None:
        self._run_ort_vs_reference(_build_if_captures_graph_input())

    def test_ort_session_constant_graph_output(self) -> None:
        self._run_ort_vs_reference(_build_constant_graph_output(), conds=(True,))

    # -- reference executor (no plugin needed) ---------------------------------------------------

    def test_reference_executor_handles_captures_and_constant_outputs(self) -> None:
        from litenpu.adapters.onnxruntime.run_ort_litenpu import _emulate_partitioned_model_reference

        # `If` capturing graph input `X`: the CPU chunk must declare `X` as an input of its sub-model.
        model = _build_if_captures_graph_input()
        part = _partition(model)
        for cond in (True, False):
            feeds = _feeds(part, cond)
            ref = _emulate_partitioned_model_reference(part, feeds, _CFG_CNN)
            z = ref[1]
            np.testing.assert_array_equal(z, -feeds["X"] if cond else feeds["X"])

        # `If` capturing a prior LiteNPU subgraph output.
        part = _partition(_build_if_captures_conv_output("direct"))
        feeds = _feeds(part, True)
        ref = _emulate_partitioned_model_reference(part, feeds, _CFG_CNN)
        self.assertEqual(ref[0].shape, tuple(_SHAPE))

        # Initializer returned as a graph output must not raise KeyError.
        part = _partition(_build_constant_graph_output())
        ref = _emulate_partitioned_model_reference(part, _feeds(part), _CFG_CNN)
        np.testing.assert_array_equal(ref[1], np.arange(4, dtype=np.float32))

    # -- plugin vs ORT unload order (M5) ---------------------------------------------------------

    def test_plugin_survives_ort_unload_before_plugin(self) -> None:
        plugin = self._plugin_or_skip()
        cc = shutil.which(os.environ.get("CC", "").strip() or "gcc")
        ort_lib = os.environ.get("LITENPU_ORT_LIB", "").strip() or ctypes.util.find_library("onnxruntime")
        if not ort_lib:
            self.skipTest("system libonnxruntime C library not found (set LITENPU_ORT_LIB)")

        work = plugin.parent.parent / "unload_probe"
        work.mkdir(parents=True, exist_ok=True)
        src = work / "ort_unload_probe.c"
        exe = work / "ort_unload_probe"
        src.write_text(_ORT_UNLOAD_PROBE_C, encoding="utf-8")
        cflags = subprocess.run(
            ["pkg-config", "--cflags-only-I", "libonnxruntime"], capture_output=True, text=True, check=False
        ).stdout.split() if shutil.which("pkg-config") else []
        comp = subprocess.run(
            [cc, "-std=gnu99", "-O1", "-g", "-Wall", "-Wextra", "-Werror", *cflags,
             f"-I{get_driver_include_dir()}", str(src), "-ldl", "-o", str(exe)],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(comp.returncode, 0, f"unload probe compile failed:\n{comp.stderr}")

        for mode in ("destructor", "release"):
            with self.subTest(mode=mode):
                proc = subprocess.run(
                    [str(exe), ort_lib, str(plugin), mode],
                    capture_output=True, text=True, timeout=60, check=False,
                )
                if proc.returncode == 77:  # host ORT library unusable with the compiled header
                    self.skipTest(f"ORT C library {ort_lib} unusable: {proc.stderr.strip()}")
                self.assertGreaterEqual(
                    proc.returncode, 0,
                    f"probe died by signal {-proc.returncode} (plugin called into unloaded ORT?)\n{proc.stderr}",
                )
                self.assertEqual(proc.returncode, 0, f"probe failed rc={proc.returncode}\n{proc.stderr}")
                # `-z nodelete`: the plugin stays mapped after `dlclose()` so ORT callbacks never dangle.
                if "plugin_pinned=-1" not in proc.stdout:  # /proc/self/maps unavailable
                    self.assertIn("plugin_pinned=1", proc.stdout)


if __name__ == "__main__":
    unittest.main()
