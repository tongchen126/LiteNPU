#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Phase 3A oracle-independence checks (AST + frozen golden corpus provenance).

Enforces the architectural rule that the numpy golden oracle
(`compiler/emulator.py`) is independent of runtime layout primitives, the v6
plan builder/layout-normalize/payload schema, driver layout modules, and the
mock plan runtime/executor.  Also verifies that frozen golden expectations are
read-only data generated from the numpy oracle rather than runtime layout
primitives.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
import subprocess
import sys
import unittest

_REPO_ROOT = Path(__file__).resolve().parent.parent
_EMULATOR_REL = Path("compiler") / "emulator.py"
_GOLDEN_DIR = Path(__file__).resolve().parent / "golden"
_GOLDEN_TEST_REL = Path("test") / "test_golden_corpus.py"

# Forbidden module prefixes for the clean-room v6 oracle.  The oracle must decode package bytes
# entirely itself using only stdlib/numpy + litenpu.common (+ onnx_frontend.utils numerical math):
# no compiler plan/pass/emitter/normalizer/packer/lowering modules and no runtime layout helpers.
FORBIDDEN_ORACLE_MODULES: tuple[str, ...] = (
    "litenpu.driver",
    "litenpu.driver.common",
    "litenpu.driver.common.layout",
    "litenpu.adapters",
    "litenpu.compiler.plan_ir",
    "litenpu.compiler.plan_emitter",
    "litenpu.compiler.plan_builder",
    "litenpu.compiler.plan_builder_module",
    "litenpu.compiler.plan_payload",
    "litenpu.compiler.plan_schema",
    "litenpu.compiler.layout_normalize",
    "litenpu.compiler.packer",
    "litenpu.compiler.lowering",
    "litenpu.compiler.lowering_context",
    "litenpu.compiler.lowering_passes",
    "litenpu.compiler.passes",
    "litenpu.compiler.compiler_diagnostics",
    "litenpu.layout",
    "litenpu.test.harness.mock_plan_runtime",
    "test.harness.mock_plan_runtime",
    "test.harness.pipeline",
    "mock_plan_runtime",
    "litenpu_driver",
    "litenpu_layout",
    "litenpu_plan",
)

# Golden generator/verifier source guards.  Golden tooling may call the public
# `litenpu.compiler.compile_onnx_to_package` compile API plus the independent oracle, but must
# not import compiler.packer/plan/pass/emitter/normalizer/lowering or runtime-layout internals.
FORBIDDEN_GOLDEN_MODULES: tuple[str, ...] = FORBIDDEN_ORACLE_MODULES

FORBIDDEN_ORACLE_SYMBOLS: frozenset[str] = frozenset({
    "plan_builder",
    "layout_normalize",
    "layout_normalize_full",
    "plan_payload",
    "plan_schema",
    "plan_ir",
    "plan_emitter",
    "NormalizedPlan",
    "NormalizedStep",
    "emit_step_templates",
    "parse_package",
    "unpack_package_io_bindings",
    "MockPlanRuntime",
    "MockPlanResult",
    "run_mock_plan",
    "execute_mock_plan",
    "execute_v6_package",
    "run_mockplan_tier",
    "load_v6_package",
    "relocate_templates",
    "apply_relocations",
    "ComputePayload",
    "GemmParams",
    "TileTemplate",
    "EpilogueRecord",
    "build_v6_plan_from_compiled",
    "build_v6_plan_from_graph_ir",
    "serialize_v6_plan",
    "build_v6_package_from_onnx",
    "compile_onnx_to_v6_package",
    "plan_budget_breakdown",
    "plan_budget_bytes",
})

DYNAMIC_IMPORT_CALLS: frozenset[str] = frozenset({"__import__", "import_module"})

FRESH_IMPORT_FORBIDDEN_MODULES: tuple[str, ...] = (
    "litenpu.compiler.plan_ir",
    "litenpu.compiler.plan_emitter",
    "litenpu.compiler.plan_builder",
    "litenpu.compiler.plan_payload",
    "litenpu.compiler.plan_schema",
    "litenpu.compiler.layout_normalize",
    "litenpu.compiler.packer",
    "litenpu.compiler.lowering",
    "litenpu.compiler.lowering_context",
    "litenpu.compiler.lowering_passes",
    "litenpu.compiler.passes",
    "litenpu.compiler.compiler_diagnostics",
    "litenpu.driver",
    "test.harness.mock_plan_runtime",
)

FRESH_IMPORT_ALLOWED_MODULES: tuple[str, ...] = (
    "numpy",
    "litenpu.common",
    "litenpu.compiler",
    "litenpu.compiler.emulator",
    "litenpu.compiler.onnx_frontend.utils",
)

_FRESH_IMPORT_PROBE = "\n".join([
    "import json",
    "import sys",
    "import litenpu.compiler.emulator as emulator",
    "exposed = {}",
    "for name in ('GoldenTileEmulator', 'emulate_single_tile'):",
    "    obj = getattr(emulator, name, None)",
    "    exposed[name] = {",
    "        'present': obj is not None,",
    "        'callable': callable(obj),",
    "        'module': getattr(obj, '__module__', None),",
    "    }",
    "payload = {",
    "    'file': emulator.__file__,",
    "    'loaded': sorted(sys.modules),",
    "    'exposed': exposed,",
    "}",
    "print(json.dumps(payload))",
])


def _module_forbidden(module: str, forbidden: tuple[str, ...]) -> str | None:
    mod = module.strip()
    for bad in forbidden:
        if mod == bad or mod.startswith(bad + "."):
            return bad
        # Catch path-like or embedded relative references (e.g. driver/common/layout).
        if bad in mod:
            return bad
    return None


def analyze_python_imports(source: str, *, forbidden_modules: tuple[str, ...]) -> list[str]:
    """Return violations for forbidden imports/references/dynamic imports in Python source."""
    tree = ast.parse(source)
    violations: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                bad = _module_forbidden(alias.name, forbidden_modules)
                if bad is not None:
                    violations.append(f"import {alias.name!r} (forbidden {bad!r}) at line {getattr(node, 'lineno', 0)}")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            bad = _module_forbidden(mod, forbidden_modules)
            if bad is not None:
                violations.append(f"from {mod!r} import ... (forbidden {bad!r}) at line {getattr(node, 'lineno', 0)}")
            for alias in node.names:
                if alias.name in FORBIDDEN_ORACLE_SYMBOLS:
                    violations.append(
                        f"from {mod!r} imports forbidden symbol {alias.name!r} at line {getattr(node, 'lineno', 0)}"
                    )
        elif isinstance(node, ast.Name):
            if node.id in FORBIDDEN_ORACLE_SYMBOLS:
                violations.append(f"reference to forbidden symbol {node.id!r} at line {getattr(node, 'lineno', 0)}")
            if node.id in DYNAMIC_IMPORT_CALLS:
                violations.append(f"dynamic import/eval call {node.id!r} at line {getattr(node, 'lineno', 0)}")
        elif isinstance(node, ast.Attribute):
            if node.attr in FORBIDDEN_ORACLE_SYMBOLS:
                violations.append(f"attribute reference to forbidden symbol {node.attr!r} at line {getattr(node, 'lineno', 0)}")
            if node.attr in DYNAMIC_IMPORT_CALLS:
                violations.append(f"dynamic import call {node.attr!r} at line {getattr(node, 'lineno', 0)}")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            if node.value in FORBIDDEN_ORACLE_SYMBOLS:
                violations.append(
                    f"string reference to forbidden symbol {node.value!r} at line {getattr(node, 'lineno', 0)}"
                )
    return violations


def _collect_imported_modules(source: str) -> set[str]:
    tree = ast.parse(source)
    mods: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                mods.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                mods.add(node.module)
    return mods


def _collect_defined_symbols(source: str) -> set[str]:
    tree = ast.parse(source)
    out: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            out.add(node.name)
    return out


class TestOracleIndependence(unittest.TestCase):
    def test_emulator_has_no_forbidden_imports_or_runtime_reuse(self) -> None:
        emulator_path = _REPO_ROOT / _EMULATOR_REL
        self.assertTrue(emulator_path.is_file(), f"missing oracle source {_EMULATOR_REL}")
        source = emulator_path.read_text(encoding="utf-8")
        # Ensure we are parsing the real non-trivial oracle implementation.
        self.assertGreater(len(source.splitlines()), 500)
        defined = _collect_defined_symbols(source)
        self.assertIn("GoldenTileEmulator", defined)
        self.assertIn("emulate_single_tile", defined)

        imports = _collect_imported_modules(source)
        # Allowed existing dependencies must be present (proves substantive parse).
        for expected in (
            "numpy",
            "litenpu.common",
            "litenpu.compiler.onnx_frontend.utils",
        ):
            self.assertIn(expected, imports, f"emulator.py expected allowed import {expected!r}")

        violations = analyze_python_imports(source, forbidden_modules=FORBIDDEN_ORACLE_MODULES)
        self.assertEqual(
            violations,
            [],
            "compiler/emulator.py oracle independence violation(s):\n" + "\n".join(violations),
        )

    def test_fresh_process_emulator_import_does_not_load_forbidden_modules(self) -> None:
        # Fresh interpreter catches transitive package imports (e.g. compiler/__init__)
        # that the source-AST check above cannot observe.
        self.assertTrue(FRESH_IMPORT_FORBIDDEN_MODULES)
        completed = subprocess.run(
            [sys.executable, "-c", _FRESH_IMPORT_PROBE],
            cwd=str(_REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            completed.returncode,
            0,
            "fresh emulator import probe failed:\n"
            f"stdout:\n{completed.stdout}\nstderr:\n{completed.stderr}",
        )
        lines = completed.stdout.strip().splitlines()
        self.assertTrue(
            lines,
            "fresh emulator import probe produced no output; "
            f"stderr:\n{completed.stderr}",
        )
        try:
            payload = json.loads(lines[-1])
        except json.JSONDecodeError as exc:
            self.fail(
                f"fresh emulator import probe emitted invalid JSON: {exc}\n"
                f"stdout:\n{completed.stdout}"
            )
        self.assertEqual(
            Path(payload["file"]).resolve(),
            (_REPO_ROOT / _EMULATOR_REL).resolve(),
            "fresh process did not import the repository emulator module",
        )
        loaded = set(payload["loaded"])
        # Non-vacuity: the oracle and its allowed dependencies must actually be loaded.
        for expected in FRESH_IMPORT_ALLOWED_MODULES:
            self.assertIn(
                expected,
                loaded,
                f"fresh emulator import missing allowed module {expected!r}",
            )
        exposed = payload["exposed"]
        for symbol in ("GoldenTileEmulator", "emulate_single_tile"):
            meta = exposed.get(symbol, {})
            self.assertTrue(meta.get("present"), f"emulator missing {symbol}")
            self.assertTrue(meta.get("callable"), f"emulator symbol {symbol} is not callable")
            self.assertEqual(meta.get("module"), "litenpu.compiler.emulator")
        for forbidden in FRESH_IMPORT_FORBIDDEN_MODULES:
            matches = sorted(
                module for module in loaded
                if module == forbidden or module.startswith(forbidden + ".")
            )
            self.assertEqual(
                matches,
                [],
                "fresh litenpu.compiler.emulator import loaded forbidden "
                f"module(s): {matches}",
            )
        broad_hits = sorted(
            f"{module} (forbidden {bad})"
            for module in loaded
            for bad in (_module_forbidden(module, FORBIDDEN_ORACLE_MODULES),)
            if bad is not None
        )
        self.assertEqual(
            broad_hits,
            [],
            "fresh litenpu.compiler.emulator import loaded forbidden module(s):\n"
            + "\n".join(broad_hits),
        )

    def test_analyzer_detects_synthetic_forbidden_imports_and_symbols(self) -> None:
        # Negative self-test to prove the oracle check is substantive, not tautological.
        sample = "\n".join([
            "import numpy as np",
            "from litenpu.driver.common.layout import compute_stride",
            "from litenpu.compiler.plan_builder import build_v6_plan_from_compiled",
            "from litenpu.compiler.plan_emitter import emit_step_templates",
            "from litenpu.compiler import layout_normalize",
            "from litenpu.compiler import plan_payload",
            "from litenpu.compiler.packer import parse_package",
            "from litenpu.compiler.lowering import lower_graph_ir",
            "from test.harness.mock_plan_runtime import MockPlanRuntime",
            "x = MockPlanRuntime",
            "import importlib",
            "importlib.import_module('x')",
        ])
        violations = analyze_python_imports(sample, forbidden_modules=FORBIDDEN_ORACLE_MODULES)
        self.assertGreaterEqual(len(violations), 10)
        joined = "\n".join(violations)
        for token in (
            "litenpu.driver.common.layout",
            "plan_builder",
            "plan_emitter",
            "layout_normalize",
            "plan_payload",
            "packer",
            "lowering",
            "mock_plan_runtime",
            "MockPlanRuntime",
            "dynamic import",
        ):
            self.assertIn(token, joined)

    def test_golden_generator_uses_oracle_not_layout_or_mock_runtime(self) -> None:
        golden_sources = sorted(_GOLDEN_DIR.rglob("*.py"))
        self.assertTrue(golden_sources, "expected golden generator source under test/golden")
        found_oracle_emulator_import = False
        all_imports: set[str] = set()
        for path in golden_sources:
            source = path.read_text(encoding="utf-8")
            imports = _collect_imported_modules(source)
            all_imports |= imports
            self.assertNotIn("test.harness.mock_plan_runtime", imports)
            self.assertNotIn("litenpu.compiler.plan_builder", imports)
            self.assertNotIn("litenpu.compiler.plan_ir", imports)
            self.assertNotIn("litenpu.compiler.plan_emitter", imports)
            self.assertNotIn("litenpu.compiler.layout_normalize", imports)
            self.assertNotIn("litenpu.compiler.plan_payload", imports)
            self.assertNotIn("litenpu.compiler.plan_schema", imports)
            self.assertNotIn("litenpu.compiler.passes", imports)
            self.assertNotIn("litenpu.compiler.lowering", imports)
            self.assertNotIn("litenpu.compiler.compiler_diagnostics", imports)
            self.assertNotIn("litenpu.driver", imports)
            if "litenpu.compiler.emulator" in imports:
                found_oracle_emulator_import = True
            violations = analyze_python_imports(source, forbidden_modules=FORBIDDEN_GOLDEN_MODULES)
            self.assertEqual(
                violations,
                [],
                f"golden source {path.relative_to(_REPO_ROOT)} violates oracle independence:\n"
                + "\n".join(violations),
            )
        self.assertIn("litenpu.compiler", all_imports)
        self.assertNotIn("litenpu.compiler.packer", all_imports)
        self.assertTrue(
            found_oracle_emulator_import,
            "golden generator must use the numpy emulator oracle directly",
        )

    def test_golden_verifier_does_not_use_layout_primitives_or_mockplan(self) -> None:
        verifier_path = _REPO_ROOT / _GOLDEN_TEST_REL
        self.assertTrue(verifier_path.is_file())
        source = verifier_path.read_text(encoding="utf-8")
        imports = _collect_imported_modules(source)
        for forbidden in (
            "test.harness.mock_plan_runtime",
            "litenpu.compiler.packer",
            "litenpu.compiler.plan_builder",
            "litenpu.compiler.plan_ir",
            "litenpu.compiler.plan_emitter",
            "litenpu.compiler.layout_normalize",
            "litenpu.compiler.plan_payload",
            "litenpu.compiler.plan_schema",
            "litenpu.compiler.passes",
            "litenpu.compiler.lowering",
            "litenpu.compiler.compiler_diagnostics",
            "litenpu.driver",
        ):
            self.assertNotIn(forbidden, imports)
        self.assertIn("litenpu.compiler", imports)
        self.assertIn("litenpu.compiler.emulator", imports)
        violations = analyze_python_imports(source, forbidden_modules=FORBIDDEN_GOLDEN_MODULES)
        # `test.harness.pipeline` etc are forbidden; allow no violations.
        self.assertEqual(violations, [], "golden verifier violations:\n" + "\n".join(violations))

    def test_golden_corpus_is_frozen_data_manifest_and_files(self) -> None:
        manifest_path = _GOLDEN_DIR / "manifest.json"
        self.assertTrue(manifest_path.is_file())
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(manifest.get("schema"), "litenpu_golden_corpus")
        self.assertEqual(manifest.get("schema_version"), 1)
        oracle = manifest.get("oracle", {})
        self.assertEqual(oracle.get("kind"), "numpy_golden_tile_emulator")
        self.assertEqual(oracle.get("module"), "litenpu.compiler.emulator")
        self.assertEqual(oracle.get("entrypoint"), "GoldenTileEmulator")
        self.assertEqual(oracle.get("source_path"), "compiler/emulator.py")
        self.assertIn("--refreeze", str(oracle.get("refreeze_command", "")))
        entries = manifest.get("entries", [])
        self.assertGreaterEqual(len(entries), 2)
        for entry in entries:
            for section in ("input", "output"):
                meta = entry[section]
                rel = Path(meta["file"])
                self.assertFalse(rel.is_absolute())
                self.assertNotIn("..", rel.parts)
                self.assertTrue((_GOLDEN_DIR / rel).is_file(), f"missing frozen file {rel}")
                self.assertGreater(int(meta["bytes"]), 0)
            self.assertIn(entry["sample"]["distribution"], ("uniform", "boundary"))
            self.assertEqual(entry["features_mask"], 0)
        # Golden corpus stores byte/JSON files only; no ONNX or package binary blobs.
        for p in _GOLDEN_DIR.rglob("*"):
            if not p.is_file():
                continue
            self.assertNotIn(p.suffix.lower(), (".onnx", ".pkg"), f"unexpected blob {p.name}")
            self.assertFalse(p.name.endswith(".pkg.bin"), f"unexpected package blob {p.name}")
            if p.parent.name in ("inputs", "outputs"):
                self.assertEqual(p.suffix, ".bin")
                self.assertTrue(p.name.startswith("micro_gemm_odd_m1_"))


if __name__ == "__main__":
    unittest.main()
