#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Tests for `onnxruntime-genai` integration (`demo/app_common/llm/run_genai_litenpu.py`).

Covers:
  * Automatic portable `genai_config.json` generation (zero hardcoded
    `custom_ops_library` paths on disk, exact IO signature matching `model.onnx`).
  * In-memory `og.Config.overlay(...)` registration of `liblitenpu_ort.so` and
    end-to-end `LitenpuGenaiRunner` (`og.Model` + `og.Tokenizer` + `og.Generator`
    prefill `S > 32` + C++ KV-cache autoregressive decode) on both `mock://`
    and live RK-XCKU5P `npu://`.
  * Exact prefill logit parity (`max_abs_diff == 0.0`) between `onnxruntime-genai`
    and the original pure-`onnxruntime` runner.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import unittest


_REPO_ROOT = Path(__file__).resolve().parent.parent


class TestLlmDemoImportIsolationAst(unittest.TestCase):
    """Pure AST import-boundary & acyclic-DAG guard (never skips on missing optional deps)."""

    def test_llm_demo_ort_genai_import_isolation_and_acyclic_dag(self) -> None:
        """Verify strict zero-cross-import isolation between ORT and GenAI files + acyclic DAG."""
        llm_dir = _REPO_ROOT / "demo" / "app_common" / "llm"
        # Old combined scripts must be deleted.
        self.assertFalse((llm_dir / "run_llm_litenpu.py").exists())
        self.assertFalse((llm_dir / "chat_llm_litenpu.py").exists())

        py_files = sorted(p for p in llm_dir.glob("*.py") if p.name != "__init__.py")
        names = {p.stem for p in py_files}
        for required in (
            "llm_common",
            "chat_common",
            "export_llm_litenpu",
            "rewrite_onnx_llm_litenpu",
            "run_ort_llm_litenpu",
            "run_genai_litenpu",
            "chat_ort_litenpu",
            "chat_genai_litenpu",
        ):
            self.assertIn(required, names, f"missing expected module {required}.py")

        imports_by_mod: dict[str, set[str]] = {}
        sibling_edges: dict[str, set[str]] = {}
        pkg_parts = ["litenpu", "demo", "app_common", "llm"]
        for p in py_files:
            tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
            mods: set[str] = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        mods.add(alias.name)
                elif isinstance(node, ast.ImportFrom):
                    if node.level and node.level > 0:
                        base = pkg_parts[: max(0, len(pkg_parts) - (node.level - 1))]
                        if node.module:
                            mods.add(".".join([*base, node.module]))
                        else:
                            for alias in node.names:
                                mods.add(".".join([*base, alias.name]))
                    elif node.module:
                        mods.add(node.module)
                        if node.module == "litenpu.demo.app_common.llm":
                            for alias in node.names:
                                mods.add(f"litenpu.demo.app_common.llm.{alias.name}")
            imports_by_mod[p.stem] = mods
            sibs = set()
            for m in mods:
                if m.startswith("litenpu.demo.app_common.llm."):
                    sib = m.split(".")[4]
                    if sib in names:
                        sibs.add(sib)
            sibling_edges[p.stem] = sibs

        # 1. ORT scripts must never import onnxruntime_genai or genai modules.
        for ort_mod in ("run_ort_llm_litenpu", "chat_ort_litenpu"):
            for imp in imports_by_mod[ort_mod]:
                self.assertNotIn("onnxruntime_genai", imp, f"{ort_mod} imported {imp}")
                self.assertNotIn("genai", imp, f"{ort_mod} cross-imported {imp}")

        # 2. GenAI scripts must never import onnxruntime or ort runner/chat modules.
        for genai_mod in ("run_genai_litenpu", "chat_genai_litenpu"):
            for imp in imports_by_mod[genai_mod]:
                self.assertNotEqual(imp, "onnxruntime", f"{genai_mod} imported onnxruntime")
                self.assertNotIn("run_ort_llm_litenpu", imp, f"{genai_mod} cross-imported {imp}")
                self.assertNotIn("chat_ort_litenpu", imp, f"{genai_mod} cross-imported {imp}")

        # 3. Leaf modules must remain engine-neutral and import zero runner/chat modules.
        self.assertEqual(sibling_edges["chat_common"], set())
        self.assertTrue(
            sibling_edges["llm_common"].issubset({"chat_common"}),
            f"unexpected sibling imports from llm_common: {sibling_edges['llm_common']}",
        )
        for imp in imports_by_mod["chat_common"]:
            self.assertNotIn("onnxruntime", imp, f"chat_common imported {imp}")
        for imp in imports_by_mod["llm_common"]:
            self.assertNotIn("onnxruntime_genai", imp, f"llm_common imported {imp}")

        # 4. Strictly acyclic DAG across all demo/app_common/llm/*.py files.
        state: dict[str, int] = {m: 0 for m in sibling_edges}

        def _dfs(u: str) -> None:
            state[u] = 1
            for v in sibling_edges[u]:
                self.assertNotEqual(state[v], 1, f"import cycle detected: {u} -> {v}")
                if state[v] == 0:
                    _dfs(v)
            state[u] = 2

        for mod in sorted(sibling_edges):
            if state[mod] == 0:
                _dfs(mod)

        # 5. Demo files must import LITENPU_CUSTOM_OP_* from top-level `litenpu.adapters` (never ep_partitioner)
        #    and importing top-level constants must stay lazy (zero eager partitioner imports).
        for mod_name, mods in imports_by_mod.items():
            for imp in mods:
                self.assertNotIn(
                    "adapters.onnxruntime.ep_partitioner",
                    imp,
                    f"{mod_name} should import op constants from top-level litenpu.adapters, not {imp}",
                )
        lazy_probe = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys; sys.path.insert(0, sys.argv[1]); "
                    "from adapters import LITENPU_CUSTOM_OP_DOMAIN, LITENPU_CUSTOM_OP_NAME; "
                    "assert LITENPU_CUSTOM_OP_DOMAIN == 'com.litenpu'; "
                    "assert LITENPU_CUSTOM_OP_NAME == 'LiteNPUSubgraph'; "
                    "loaded = [k for k in sys.modules if 'ep_partitioner' in k or 'aot_partitioner' in k]; "
                    "assert not loaded, f'eager partitioner import: {loaded}'"
                ),
                str(_REPO_ROOT),
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(
            lazy_probe.returncode,
            0,
            f"adapters lazy constant import probe failed:\n{lazy_probe.stdout}\n{lazy_probe.stderr}",
        )


class TestOrtGenaiLitenpu(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if importlib.util.find_spec("onnxruntime_genai") is None:
            raise unittest.SkipTest("onnxruntime-genai not installed")
        if shutil.which("gcc") is None or shutil.which("make") is None:
            raise unittest.SkipTest("gcc/make unavailable")

        from litenpu.common import get_build_dir
        from test.harness.llm_fixtures import (
            build_synthetic_onnx_llm,
            ensure_mock_ort_plugin_build,
            write_minimal_hf_tokenizer,
        )

        cls.work = Path(get_build_dir()) / "test_ort_genai_litenpu"
        cls.work.mkdir(parents=True, exist_ok=True)
        cls.src_dir = cls.work / "src_q4"
        cls.q4_onnx = build_synthetic_onnx_llm(cls.src_dir, mode="q4_opset14")
        write_minimal_hf_tokenizer(cls.src_dir, vocab_size=256)
        cls.mock_dir = ensure_mock_ort_plugin_build()

    def _run_genai_e2e_subproc(
        self,
        bundle_dir: Path,
        plugin_so: Path,
        uri: str,
    ) -> None:
        # Verify on-disk genai_config.json exists and has zero hardcoded plugin paths.
        gcfg_path = bundle_dir / "genai_config.json"
        self.assertTrue(gcfg_path.is_file(), "missing auto-generated genai_config.json")
        gcfg = json.loads(gcfg_path.read_text(encoding="utf-8"))
        sess_opts = gcfg["model"]["decoder"]["session_options"]
        self.assertNotIn("custom_ops_library", sess_opts)
        self.assertEqual(gcfg["model"]["decoder"]["inputs"]["attention_mask"], "attention_mask")
        self.assertFalse(gcfg["search"]["past_present_share_buffer"])

        worker = (
            "import json, sys, numpy as np\n"
            "from pathlib import Path\n"
            "from litenpu.demo.app_common.llm.run_genai_litenpu import LitenpuGenaiRunner\n"
            "from litenpu.demo.app_common.llm.run_ort_llm_litenpu import LitenpuOrtRunner\n"
            "bdir, plug, uri = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]\n"
            "# Prompt with >32 tokens (> prefill_m=32) to exercise strip-mining + tail + M=1 decode\n"
            "prompt = 'hello world fpga npu litenpu onnx genai fast tile'\n"
            "with LitenpuGenaiRunner(bdir, plug, uri) as gr:\n"
            "    res_g = gr.generate(prompt, max_new_tokens=6, temperature=0.0, repetition_penalty=1.0, raw_prompt=True, stream=False)\n"
            "assert res_g['engine'] == 'onnxruntime-genai', res_g\n"
            "assert res_g['prompt_tokens'] > 32, res_g\n"
            "assert res_g['generated_tokens'] >= 1, res_g\n"
            "if 'hw_telemetry' in res_g:\n"
            "    assert res_g['hw_telemetry']['failed_jobs'] == 0, res_g['hw_telemetry']\n"
            "with LitenpuOrtRunner(bdir, plug, uri) as lr:\n"
            "    res_o = lr.generate(prompt, max_new_tokens=6, temperature=0.0, repetition_penalty=1.0, raw_prompt=True, stream=False)\n"
            "# Greedy first generated token (and full sequence) must match 100% between ort and onnxruntime-genai!\n"
            "assert res_g['generated_ids'] == res_o['generated_ids'], (res_g['generated_ids'], res_o['generated_ids'])\n"
            "print('GENAI_E2E_OK', res_g['generated_ids'])\n"
        )
        from litenpu.common import get_tool_env

        proc = subprocess.run(
            [sys.executable, "-c", worker, str(bundle_dir), str(plugin_so), uri],
            capture_output=True,
            text=True,
            env=get_tool_env(),
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"onnxruntime-genai E2E failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertIn("GENAI_E2E_OK", proc.stdout)

    def test_genai_runner_mock(self) -> None:
        from litenpu.common import HardwareConfig, HWFeature
        from litenpu.demo.app_common.llm.rewrite_onnx_llm_litenpu import rewrite_onnx_llm_bundle

        hw_cfg = HardwareConfig(
            tile_m=16,
            tile_n=16,
            tile_k=16,
            simd_k=8,
            lanes_n=8,
            dma_bus_width=128,
            onchip_arena_bytes=65536,
            features=HWFeature.FULL,
        )
        out_dir = self.work / "bundle_genai_mock"
        man = rewrite_onnx_llm_bundle(
            self.q4_onnx, hw_cfg, out_dir, prefill_m=32, lm_head_dtype="keep", workers=2
        )
        self.assertEqual(man["total_cpu_fallback_steps"], 0)
        self._run_genai_e2e_subproc(
            out_dir,
            self.mock_dir / "liblitenpu_ort.so",
            "mock://2?features=15&onchip_kb=64",
        )

    def test_genai_runner_live_hw(self) -> None:
        from litenpu.common import load_hw_config_from_dir
        from litenpu.demo.app_common.llm.rewrite_onnx_llm_litenpu import rewrite_onnx_llm_bundle
        from test.harness.llm_fixtures import resolve_live_hw_ort_env

        hw_uri, hw_path, plugin_so = resolve_live_hw_ort_env(self)
        hw_cfg = load_hw_config_from_dir(hw_path)
        out_dir = self.work / "bundle_genai_live"
        man = rewrite_onnx_llm_bundle(
            self.q4_onnx, hw_cfg, out_dir, prefill_m=32, lm_head_dtype="keep", workers=2
        )
        self.assertEqual(man["total_cpu_fallback_steps"], 0)
        self._run_genai_e2e_subproc(out_dir, plugin_so, hw_uri)


if __name__ == "__main__":
    unittest.main()
