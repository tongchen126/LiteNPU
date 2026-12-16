#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Phase 3A layout/plan boundary lint rule tests backed by `tools/check_layers.py`."""

from __future__ import annotations

import contextlib
from pathlib import Path
import sys
import tempfile
import unittest

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tools import check_layers as cl


_NEW_PHASE3A_RULES = (
    "legacy_hardware_template_marker",
    "phase3a_dynamic_hook_dispatch",
    "layout_primitive_ownership",
    "validator_layout_derivation",
    "mock_hardware_overlap_claim",
)

_LINT_TMP_ROOT = cl.REPO_ROOT / "build" / "refactor" / "P3A" / "lint_tests"
_DUPLICATE_LAYOUT_C_REL = "driver/common/duplicate_layout.c"


def _read_repo(rel: str) -> str:
    return (cl.REPO_ROOT / rel).read_text(encoding="utf-8")


@contextlib.contextmanager
def _synthetic_tree(files: dict[str, str]):
    _LINT_TMP_ROOT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(_LINT_TMP_ROOT), prefix="case_") as tmp:
        root = Path(tmp)
        for rel, text in files.items():
            path = root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        yield root


class TestPhase3ABoundaryRules(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.baseline = cl.load_baseline(cl.REPO_ROOT)
        cls.repo_result = cl.check_repo(
            cl.REPO_ROOT, baseline=cls.baseline, use_git=None
        )

    def _assert_deterministic(self, findings: list[cl.Violation]) -> None:
        self.assertEqual(
            findings,
            sorted(set(findings), key=lambda v: v.sort_key()),
            "findings must be deterministically sorted and deduplicated",
        )

    def test_00_real_repo_clean_without_new_rule_findings_or_baseline_entries(self):
        baseline_file = cl.REPO_ROOT / cl.BASELINE_REL
        self.assertTrue(
            baseline_file.is_file(),
            f"Missing baseline file: {cl.BASELINE_REL.as_posix()}",
        )
        result = self.repo_result
        details = "\n".join(
            f"{v.path}:{v.line}: [{v.rule}] {v.message}"
            for v in result.non_baselined[:30]
        )
        self.assertEqual(
            result.non_baselined,
            [],
            f"Found {len(result.non_baselined)} non-baselined violation(s):\n{details}",
        )
        self.assertTrue(result.ok)
        self.assertEqual(len(result.findings), 224)
        self.assertEqual(len(result.baselined), 224)

        summary = result.summary()
        for rule in _NEW_PHASE3A_RULES:
            self.assertEqual(summary["by_rule"].get(rule, 0), 0, rule)
        self.assertEqual(
            [v.to_dict() for v in result.findings if v.rule in _NEW_PHASE3A_RULES],
            [],
        )

        baseline_rules = {
            entry.get("rule")
            for entry in self.baseline.get("exceptions", [])
            if isinstance(entry, dict)
        }
        self.assertTrue(
            baseline_rules.isdisjoint(_NEW_PHASE3A_RULES),
            f"new Phase 3A rules must not be baselined: "
            f"{sorted(baseline_rules.intersection(_NEW_PHASE3A_RULES))}",
        )

    def test_01_phase3a_scan_scope_and_clean_approved_modules(self):
        for rel in (
            "compiler/plan_builder.py",
            "tools/plan_budget.py",
            "test/harness/mock_plan_runtime.py",
            "driver/include/internal/litenpu_layout.h",
            "tools/Makefile",
            "common.py",
            "setup.py",
            "__init__.py",
        ):
            with self.subTest(rel=rel):
                self.assertTrue(cl.is_phase3a_source_scan_target(rel))
        self.assertTrue(cl.is_phase3a_source_scan_target(cl.PHASE3A_LAYOUT_C_REL))
        self.assertTrue(cl.is_phase3a_source_scan_target(cl.PHASE3A_VALIDATOR_C_REL))

        for rel in (
            "doc/COMPATIBILITY.md",
            "doc/adr/0011-tensor-layout-execution-plan-contract.md",
            "test/test_p3a_boundary_rules.py",
            "build/generated.py",
            "tools/plan_contract.json",
            "README.md",
        ):
            with self.subTest(rel=rel):
                self.assertFalse(cl.is_phase3a_source_scan_target(rel))

        for rel in sorted(cl.PHASE3A_APPROVED_LAYOUT_PLAN_RELS):
            with self.subTest(approved=rel):
                self.assertTrue(cl.is_phase3a_approved_layout_plan_module(rel))
                text = _read_repo(rel)
                self.assertEqual(
                    cl.scan_phase3a_dynamic_dispatch(rel, text), [], rel
                )
                self.assertEqual(
                    cl.scan_layout_primitive_ownership(rel, text), [], rel
                )
        self.assertFalse(
            cl.is_phase3a_approved_layout_plan_module("compiler/lowering.py")
        )
        self.assertFalse(
            cl.is_phase3a_approved_layout_plan_module("driver/common/litenpu_bo.c")
        )

    def test_02_legacy_hardware_template_markers_and_canonical_alias(self):
        unscanned_text = (
            "LPT1 TILE_TEMPLATE_MAGIC TILE_TEMPLATE_FMT <8I4Q 0x3154504C\n"
        )
        for rel in (
            "doc/adr/0011-tensor-layout-execution-plan-contract.md",
            "test/test_p3a_boundary_rules.py",
            "README.md",
        ):
            with self.subTest(rel=rel):
                self.assertFalse(cl.is_phase3a_source_scan_target(rel))
                self.assertEqual(
                    cl.scan_legacy_hardware_template_markers(rel, unscanned_text),
                    [],
                )

        markers = (
            "LPT1",
            "TILE_TEMPLATE_MAGIC",
            "TILE_TEMPLATE_FMT",
            "0x3154504C",
            "0x3154504c",
            "<8I4Q",
        )
        scan_rels = (
            "compiler/injected_template.py",
            "tools/injected_tool.py",
            "driver/common/injected.c",
        )
        for marker in markers:
            for rel in scan_rels:
                with self.subTest(marker=marker, rel=rel):
                    hits = cl.scan_legacy_hardware_template_markers(
                        rel, f"VALUE = {marker}\n"
                    )
                    self.assertTrue(hits, f"{marker!r} not detected in {rel}")
                    self.assertTrue(
                        all(
                            v.rule == "legacy_hardware_template_marker"
                            for v in hits
                        ),
                        hits,
                    )
                    self.assertIn(marker, {v.symbol for v in hits})
                    self._assert_deterministic(hits)

        canonical_alias = (
            'HW_TILE_DESC_FMT = "<16I"\n'
            "TILE_TEMPLATE_FMT = HW_TILE_DESC_FMT\n"
            "TILE_TEMPLATE_FMT = HW_TILE_DESC_FMT  # canonical alias\n"
            "__all__ = [\n"
            '    "TILE_TEMPLATE_FMT",\n'
            "]\n"
        )
        self.assertEqual(
            cl.scan_legacy_hardware_template_markers(
                "compiler/plan_payload.py", canonical_alias
            ),
            [],
        )
        noncanonical_hits = cl.scan_legacy_hardware_template_markers(
            "tools/plan_payload_copy.py",
            "TILE_TEMPLATE_FMT = HW_TILE_DESC_FMT\n",
        )
        self.assertEqual(
            {v.symbol for v in noncanonical_hits}, {"TILE_TEMPLATE_FMT"}
        )

        real_payload = _read_repo("compiler/plan_payload.py")
        self.assertEqual(
            cl.scan_legacy_hardware_template_markers(
                "compiler/plan_payload.py", real_payload
            ),
            [],
        )
        mutated = real_payload.replace(
            "TILE_TEMPLATE_FMT = HW_TILE_DESC_FMT",
            'TILE_TEMPLATE_FMT = "<8I4Q"',
        )
        self.assertNotEqual(mutated, real_payload)
        mutated_hits = cl.scan_legacy_hardware_template_markers(
            "compiler/plan_payload.py", mutated
        )
        self.assertTrue(
            any(v.symbol == "TILE_TEMPLATE_FMT" for v in mutated_hits),
            mutated_hits,
        )
        self.assertTrue(
            any(v.symbol == "<8I4Q" for v in mutated_hits), mutated_hits
        )
        self.assertTrue(
            all(
                v.rule == "legacy_hardware_template_marker"
                for v in mutated_hits
            ),
            mutated_hits,
        )
        self._assert_deterministic(mutated_hits)

        files = {
            "compiler/injected_template.py": "LPT1 = 0x3154504C\n",
            "tools/injected_tool.py": "TILE_TEMPLATE_MAGIC = 0x3154504C\n",
            "test/harness/injected_harness.py": "TILE_TEMPLATE_FMT = '<8I4Q'\n",
            "doc/history.md": (
                "LPT1 TILE_TEMPLATE_MAGIC TILE_TEMPLATE_FMT <8I4Q\n"
            ),
            "test/test_history.py": "LPT1 = 0x3154504C\n",
        }
        with _synthetic_tree(files) as root:
            result = cl.check_repo(
                root, baseline={"exceptions": []}, use_git=False
            )
        marker_findings = [
            v
            for v in result.non_baselined
            if v.rule == "legacy_hardware_template_marker"
        ]
        flagged_paths = {v.path for v in marker_findings}
        self.assertEqual(
            flagged_paths,
            {
                "compiler/injected_template.py",
                "tools/injected_tool.py",
                "test/harness/injected_harness.py",
            },
        )
        self.assertNotIn("doc/history.md", flagged_paths)
        self.assertNotIn("test/test_history.py", flagged_paths)

    def test_03_phase3a_dynamic_hook_dispatch(self):
        py_probe = (
            "import importlib\n"
            "importlib.import_module('os')\n"
            "eval('1')\n"
            "exec('x = 1')\n"
            "compile('1', '<x>', 'eval')\n"
            "__import__('sys')\n"
            "def register_hook():\n"
            "    pass\n"
            "def uses(callback=None):\n"
            "    return callback\n"
            "dynamic = getattr(obj, 'layout_' + kind)\n"
            "ns = globals()['x']\n"
            "mod = sys.modules['os']\n"
        )
        hits = cl.scan_phase3a_dynamic_dispatch(
            "compiler/plan_schema.py", py_probe
        )
        self.assertTrue(hits)
        self.assertTrue(
            all(v.rule == "phase3a_dynamic_hook_dispatch" for v in hits),
            hits,
        )
        self._assert_deterministic(hits)
        symbols = {v.symbol for v in hits}
        expected_symbols = {
            "import_module",
            "eval",
            "exec",
            "compile",
            "__import__",
            "register_hook",
            "callback",
            "getattr",
            "globals[]",
            "sys.modules[]",
        }
        self.assertTrue(
            expected_symbols.issubset(symbols),
            f"missing={sorted(expected_symbols - symbols)} got={sorted(symbols)}",
        )

        clean_py = (
            "def settle_layout(x):\n"
            "    return x\n"
            "known = getattr(obj, 'layout_known')\n"
            "value = getattr(obj, dynamic_name)\n"
        )
        self.assertEqual(
            cl.scan_phase3a_dynamic_dispatch(
                "compiler/plan_schema.py", clean_py
            ),
            [],
        )
        self.assertEqual(
            cl.scan_phase3a_dynamic_dispatch(
                "compiler/plan_schema.py", "def broken(:\n"
            ),
            [],
        )

        self.assertFalse(
            cl.is_phase3a_approved_layout_plan_module("compiler/lowering.py")
        )
        self.assertEqual(
            cl.scan_phase3a_dynamic_dispatch("compiler/lowering.py", py_probe),
            [],
        )
        self.assertEqual(
            cl.scan_phase3a_dynamic_dispatch(
                "driver/common/litenpu_bo.c",
                "typedef void (*lp_callback_t)(void);\n"
                "int register_hook(int x);\n",
            ),
            [],
        )

        c_probe = (
            "/* callback hook register_hook ignored in comment */\n"
            "// dlopen ignored in line comment\n"
            "#include <dlfcn.h>\n"
            "typedef void (*lp_callback_t)(void);\n"
            "int register_hook(int x);\n"
            "static void *load(void) { return dlopen(0, 0); }\n"
            "__attribute__((weak)) int weak_hook(void);\n"
        )
        c_hits = cl.scan_phase3a_dynamic_dispatch(
            "driver/include/internal/litenpu_reloc.h", c_probe
        )
        self.assertTrue(c_hits)
        self.assertTrue(
            all(
                v.rule == "phase3a_dynamic_hook_dispatch" for v in c_hits
            ),
            c_hits,
        )
        self._assert_deterministic(c_hits)
        c_symbols = {v.symbol for v in c_hits}
        self.assertTrue(
            {
                "dlfcn.h",
                "lp_callback_t",
                "register_hook",
                "dlopen",
                "weak_hook",
            }.issubset(c_symbols),
            sorted(c_symbols),
        )

        clean_c = (
            "/* no hooks or callbacks here, no dlopen */\n"
            '#include "litenpu_layout.h"\n'
            'const char *label = "callback hook register_hook dlopen";\n'
            "int lp_layout_add(int a, int b) { return a + b; }\n"
        )
        self.assertEqual(
            cl.scan_phase3a_dynamic_dispatch(cl.PHASE3A_LAYOUT_C_REL, clean_c),
            [],
        )

        files = {
            "compiler/plan_schema.py": "def register_hook():\n    pass\n",
            "driver/include/internal/litenpu_reloc.h": (
                "typedef void (*lp_callback_t)(void);\n"
            ),
            "compiler/lowering.py": "eval('1')\n",
            "driver/common/litenpu_bo.c": (
                "typedef void (*lp_callback_t)(void);\n"
            ),
        }
        with _synthetic_tree(files) as root:
            result = cl.check_repo(
                root, baseline={"exceptions": []}, use_git=False
            )
        dyn_findings = [
            v
            for v in result.non_baselined
            if v.rule == "phase3a_dynamic_hook_dispatch"
        ]
        self.assertEqual(
            {v.path for v in dyn_findings},
            {
                "compiler/plan_schema.py",
                "driver/include/internal/litenpu_reloc.h",
            },
        )

    def test_04_layout_primitive_ownership(self):
        c_def = (
            "static int lp_layout_copy_strided(const uint8_t *s, const void *sd,\n"
            "                                 uint8_t *d, const void *dd)\n"
            "{\n"
            "    return 0;\n"
            "}\n"
        )
        self.assertEqual(
            cl.scan_layout_primitive_ownership(
                cl.PHASE3A_LAYOUT_C_REL, c_def
            ),
            [],
        )
        wrong_rel = _DUPLICATE_LAYOUT_C_REL
        dup_hits = cl.scan_layout_primitive_ownership(wrong_rel, c_def)
        self.assertTrue(dup_hits)
        self.assertTrue(
            all(v.rule == "layout_primitive_ownership" for v in dup_hits),
            dup_hits,
        )
        self.assertIn("lp_layout_copy_strided", {v.symbol for v in dup_hits})
        self._assert_deterministic(dup_hits)

        dup_defs = c_def + "\n" + c_def.replace("return 0;", "return 1;")
        layout_dup_hits = cl.scan_layout_primitive_ownership(
            cl.PHASE3A_LAYOUT_C_REL, dup_defs
        )
        self.assertEqual(len(layout_dup_hits), 1, layout_dup_hits)
        self.assertEqual(
            layout_dup_hits[0].rule, "layout_primitive_ownership"
        )
        self.assertEqual(layout_dup_hits[0].symbol, "lp_layout_copy_strided")
        self.assertGreater(layout_dup_hits[0].line, 1)

        decl = (
            "int lp_layout_transpose(const void *s, const void *sd, "
            "void *d, const void *dd);\n"
        )
        self.assertEqual(
            cl.scan_layout_primitive_ownership(
                cl.PHASE3A_LAYOUT_HEADER_REL, decl
            ),
            [],
        )
        for other_rel in (
            "driver/include/internal/litenpu_plan.h",
            "driver/common/duplicate_decl.c",
        ):
            with self.subTest(other_rel=other_rel):
                decl_hits = cl.scan_layout_primitive_ownership(
                    other_rel, decl
                )
                self.assertTrue(decl_hits)
                self.assertTrue(
                    all(
                        v.rule == "layout_primitive_ownership"
                        for v in decl_hits
                    ),
                    decl_hits,
                )
                self.assertIn(
                    "lp_layout_transpose", {v.symbol for v in decl_hits}
                )

        include_text = (
            '#include "litenpu_types.h"\n'
            "#include <dlfcn.h>\n"
            '#include "litenpu_backend.h"\n'
        )
        include_hits = cl.scan_layout_primitive_ownership(
            cl.PHASE3A_LAYOUT_C_REL, include_text
        )
        self.assertEqual(
            {
                v.symbol
                for v in include_hits
                if v.rule == "layout_primitive_ownership"
            },
            {"dlfcn.h", "litenpu_backend.h"},
        )
        self._assert_deterministic(include_hits)

        comment_text = (
            "/* int lp_layout_fake(void) { return 0; }\n"
            "int lp_layout_decl(void); */\n"
            'const char *s = "int lp_layout_str(void) { return 0; }";\n'
        )
        self.assertEqual(
            cl.scan_layout_primitive_ownership(wrong_rel, comment_text), []
        )

        py_probe = (
            "def layout_normalize(graph_ir, lowered):\n"
            "    return lowered\n"
            "async def _layout_copy_strided():\n"
            "    return None\n"
            "def lp_layout_quantize():\n"
            "    return None\n"
            "def not_a_layout_helper():\n"
            "    return None\n"
        )
        self.assertEqual(
            cl.scan_layout_primitive_ownership(
                "compiler/layout_normalize.py", py_probe
            ),
            [],
        )
        py_hits = cl.scan_layout_primitive_ownership(
            "compiler/plan_builder.py", py_probe
        )
        self.assertTrue(py_hits)
        self.assertTrue(
            all(v.rule == "layout_primitive_ownership" for v in py_hits),
            py_hits,
        )
        self.assertEqual(
            {v.symbol for v in py_hits},
            {"layout_normalize", "_layout_copy_strided", "lp_layout_quantize"},
        )
        self._assert_deterministic(py_hits)

        tool_hits = cl.scan_layout_primitive_ownership(
            "tools/layout_dupe.py", "def normalize_layout():\n    return None\n"
        )
        self.assertEqual(
            {v.symbol for v in tool_hits}, {"normalize_layout"}
        )

        files = {
            "driver/common/litenpu_layout.c": (
                "#include <dlfcn.h>\n"
                '#include "litenpu_backend.h"\n'
            ),
            "driver/common/duplicate_layout.c": c_def,
            "driver/include/internal/litenpu_plan.h": decl,
            "compiler/plan_builder.py": (
                "def layout_normalize():\n    return None\n"
            ),
        }
        with _synthetic_tree(files) as root:
            result = cl.check_repo(
                root, baseline={"exceptions": []}, use_git=False
            )
        ownership_findings = [
            v
            for v in result.non_baselined
            if v.rule == "layout_primitive_ownership"
        ]
        self.assertEqual(
            {v.path for v in ownership_findings},
            {
                cl.PHASE3A_LAYOUT_C_REL,
                _DUPLICATE_LAYOUT_C_REL,
                "driver/include/internal/litenpu_plan.h",
                "compiler/plan_builder.py",
            },
        )

    def test_05_validator_no_layout_derivation(self):
        rel = cl.PHASE3A_VALIDATOR_C_REL
        self.assertEqual(
            cl.scan_validator_no_layout_derivation(rel, _read_repo(rel)), []
        )
        self.assertEqual(
            cl.scan_validator_no_layout_derivation(
                cl.PHASE3A_LAYOUT_C_REL,
                '#include "compiler/lowering.h"\n'
                "int f(void) { return lp_layout_copy_strided(0, 0, 0, 0); }\n",
            ),
            [],
        )

        comment_probe = (
            "/* lp_layout_transpose compute_stride derive_layout */\n"
            'static const char *s = "lp_layout_copy_strided compute_stride";\n'
            "int ok(void) { return 0; }\n"
        )
        self.assertEqual(
            cl.scan_validator_no_layout_derivation(rel, comment_probe), []
        )

        probe = (
            '#include "compiler/lowering.h"\n'
            '#include "layout_normalize.h"\n'
            "/* lp_layout_transpose compute_stride ignored in comment */\n"
            'const char *msg = "lp_layout_pad_tail derive_layout";\n'
            "int probe(void) {\n"
            "    int rc = lp_layout_copy_strided(0, 0, 0, 0);\n"
            "    rc = compute_stride(4, 8);\n"
            "    rc += derive_layout(2);\n"
            "    rc += layout_build(2);\n"
            "    return rc;\n"
            "}\n"
        )
        hits = cl.scan_validator_no_layout_derivation(rel, probe)
        self.assertTrue(hits)
        self.assertTrue(
            all(v.rule == "validator_layout_derivation" for v in hits),
            hits,
        )
        self._assert_deterministic(hits)
        symbols = {v.symbol for v in hits}
        self.assertTrue(
            {
                "compiler/lowering.h",
                "layout_normalize.h",
                "lp_layout_copy_strided",
                "compute_stride",
                "derive_layout",
                "layout_build",
            }.issubset(symbols),
            sorted(symbols),
        )

        files = {
            "driver/common/litenpu_plan_validator.c": (
                '#include "compiler/lowering.h"\n'
                "/* lp_layout_transpose compute_stride ignored */\n"
                "int probe(void) {\n"
                "    return lp_layout_copy_strided(0, 0, 0, 0) + "
                "compute_stride(4, 8);\n"
                "}\n"
            )
        }
        with _synthetic_tree(files) as root:
            result = cl.check_repo(
                root, baseline={"exceptions": []}, use_git=False
            )
        val_findings = [
            v
            for v in result.non_baselined
            if v.rule == "validator_layout_derivation"
        ]
        self.assertTrue(val_findings)
        self.assertEqual(
            {v.path for v in val_findings},
            {"driver/common/litenpu_plan_validator.c"},
        )
        self.assertTrue(
            {
                "compiler/lowering.h",
                "lp_layout_copy_strided",
                "compute_stride",
            }.issubset({v.symbol for v in val_findings})
        )

    def test_06_mock_hardware_overlap_claim(self):
        mock_rel = cl.PHASE3A_MOCK_PLAN_RUNTIME_REL
        self.assertEqual(
            cl.scan_mock_hardware_overlap_claim(
                mock_rel, _read_repo(mock_rel)
            ),
            [],
        )

        missing = cl.scan_mock_hardware_overlap_claim(
            mock_rel, "META = {'mock_only': True}\n"
        )
        self.assertEqual(len(missing), 1, missing)
        self.assertEqual(missing[0].rule, "mock_hardware_overlap_claim")
        self.assertEqual(missing[0].symbol, "hardware_overlap_measured")
        self.assertEqual(missing[0].line, 1)
        self.assertIn("must emit", missing[0].message)

        for text in (
            'META = {"hardware_overlap_measured": False}\n',
            "hardware_overlap_measured = False\n",
            "make_result(hardware_overlap_measured=False)\n",
            'META["hardware_overlap_measured"] = False\n',
        ):
            with self.subTest(valid_false=text.strip()):
                self.assertEqual(
                    cl.scan_mock_hardware_overlap_claim(mock_rel, text), []
                )

        true_claim_text = 'META = {"hardware_overlap_measured": True}\n'
        for rel in (
            "tools/plan_budget.py",
            "compiler/plan_schema.py",
            "test/harness/probe.py",
        ):
            with self.subTest(rel=rel):
                hits = cl.scan_mock_hardware_overlap_claim(
                    rel, true_claim_text
                )
                self.assertTrue(hits)
                self.assertTrue(
                    all(
                        v.rule == "mock_hardware_overlap_claim" for v in hits
                    ),
                    hits,
                )
                self.assertTrue(
                    any("must not claim" in v.message for v in hits), hits
                )
                self._assert_deterministic(hits)

        mock_true = cl.scan_mock_hardware_overlap_claim(
            mock_rel, true_claim_text
        )
        self.assertTrue(
            any("must not claim" in v.message for v in mock_true), mock_true
        )
        self.assertTrue(
            any("must emit" in v.message for v in mock_true), mock_true
        )

        mixed = (
            'META = {"hardware_overlap_measured": False}\n'
            'OTHER = {"hardware_overlap_measured": True}\n'
        )
        mixed_hits = cl.scan_mock_hardware_overlap_claim(mock_rel, mixed)
        self.assertTrue(
            any("must not claim" in v.message for v in mixed_hits), mixed_hits
        )
        self.assertFalse(
            any("must emit" in v.message for v in mixed_hits), mixed_hits
        )

        for text in (
            'self.assertTrue(meta["hardware_overlap_measured"])\n',
            'self.assertIs(meta["hardware_overlap_measured"], True)\n',
            'assert meta["hardware_overlap_measured"] is True\n',
        ):
            with self.subTest(assertion=text.strip()):
                hits = cl.scan_mock_hardware_overlap_claim(
                    "tools/plan_budget.py", text
                )
                self.assertTrue(hits)
                self.assertTrue(
                    any("must not claim" in v.message for v in hits), hits
                )

        doc_rel = "doc/COMPATIBILITY.md"
        self.assertFalse(cl.is_phase3a_source_scan_target(doc_rel))
        self.assertEqual(
            cl.scan_mock_hardware_overlap_claim(
                doc_rel, '{"hardware_overlap_measured": true}\n'
            ),
            [],
        )
        test_rel = "test/test_history.py"
        self.assertFalse(cl.is_phase3a_source_scan_target(test_rel))
        self.assertEqual(
            cl.scan_mock_hardware_overlap_claim(test_rel, true_claim_text), []
        )

        malformed = cl.scan_mock_hardware_overlap_claim(
            mock_rel, "def broken(:\n"
        )
        self.assertTrue(malformed)
        self.assertTrue(
            all(
                v.rule == "mock_hardware_overlap_claim"
                and "must emit" in v.message
                for v in malformed
            ),
            malformed,
        )
        self.assertEqual(
            cl.scan_mock_hardware_overlap_claim(
                mock_rel, "def broken(:\n# hardware_overlap_measured = False\n"
            ),
            [],
        )

        files = {
            "test/harness/mock_plan_runtime.py": "META = {'mock_only': True}\n",
            "tools/plan_budget.py": true_claim_text,
            "compiler/plan_schema.py": true_claim_text,
        }
        with _synthetic_tree(files) as root:
            result = cl.check_repo(
                root, baseline={"exceptions": []}, use_git=False
            )
        claim_findings = [
            v
            for v in result.non_baselined
            if v.rule == "mock_hardware_overlap_claim"
        ]
        by_path = {v.path for v in claim_findings}
        self.assertEqual(
            by_path,
            {
                "test/harness/mock_plan_runtime.py",
                "tools/plan_budget.py",
                "compiler/plan_schema.py",
            },
        )
        mock_messages = [
            v.message for v in claim_findings if v.path == mock_rel
        ]
        self.assertTrue(
            any("must emit" in message for message in mock_messages),
            mock_messages,
        )
        for rel in ("tools/plan_budget.py", "compiler/plan_schema.py"):
            messages = [
                v.message for v in claim_findings if v.path == rel
            ]
            self.assertTrue(
                any("must not claim" in message for message in messages),
                (rel, messages),
            )

    def test_07_new_rule_violations_never_baselined(self):
        new_rules = set(_NEW_PHASE3A_RULES)
        for entry in self.baseline.get("exceptions", []):
            if isinstance(entry, dict):
                self.assertNotIn(entry.get("rule"), new_rules, entry)

        files = {
            "compiler/injected_template.py": (
                "TILE_TEMPLATE_MAGIC = 0x3154504C\n"
            ),
            "compiler/plan_schema.py": (
                "def register_hook():\n    pass\n"
            ),
            "compiler/plan_builder.py": (
                "def layout_normalize():\n    return None\n"
            ),
            "driver/include/internal/litenpu_reloc.h": (
                "typedef void (*lp_callback_t)(void);\n"
            ),
            "driver/common/litenpu_layout.c": "#include <dlfcn.h>\n",
            "driver/include/internal/litenpu_plan.h": (
                "int lp_layout_transpose(const void *s, const void *sd, "
                "void *d, const void *dd);\n"
            ),
            "driver/common/litenpu_plan_validator.c": (
                '#include "compiler/lowering.h"\n'
                "int probe(void) {\n"
                "    return lp_layout_copy_strided(0, 0, 0, 0) + "
                "compute_stride(4, 8);\n"
                "}\n"
            ),
            "test/harness/mock_plan_runtime.py": (
                'META = {"hardware_overlap_measured": True}\n'
            ),
            "tools/plan_budget.py": (
                'meta = {"hardware_overlap_measured": True}\n'
            ),
        }
        with _synthetic_tree(files) as root:
            result = cl.check_repo(
                root, baseline=self.baseline, use_git=False
            )
        self.assertGreater(len(result.non_baselined), 0)
        new_findings = [
            v for v in result.findings if v.rule in new_rules
        ]
        self.assertEqual({v.rule for v in new_findings}, new_rules)
        self.assertFalse(
            [v for v in result.baselined if v.rule in new_rules]
        )
        for finding in new_findings:
            self.assertIn(finding, result.non_baselined)
        baselined, non_baselined = cl.classify_findings(
            new_findings, self.baseline
        )
        self.assertEqual(baselined, [])
        self.assertEqual(len(non_baselined), len(new_findings))

    def test_08_malformed_inputs_and_deterministic_output(self):
        self.assertEqual(
            cl.scan_legacy_hardware_template_markers(
                "compiler/empty.py", ""
            ),
            [],
        )
        self.assertEqual(
            cl.scan_phase3a_dynamic_dispatch("compiler/plan_schema.py", ""),
            [],
        )
        self.assertEqual(
            cl.scan_phase3a_dynamic_dispatch(
                "compiler/plan_schema.py", "def broken(:\n"
            ),
            [],
        )
        self.assertEqual(
            cl.scan_layout_primitive_ownership("compiler/plan_builder.py", ""),
            [],
        )
        self.assertEqual(
            cl.scan_layout_primitive_ownership(
                "compiler/plan_builder.py", "def broken(:\n"
            ),
            [],
        )
        self.assertEqual(
            cl.scan_validator_no_layout_derivation(
                cl.PHASE3A_VALIDATOR_C_REL, ""
            ),
            [],
        )
        self.assertEqual(
            cl.scan_mock_hardware_overlap_claim("tools/empty.py", ""), []
        )

        duplicate_marker_hits = cl.scan_legacy_hardware_template_markers(
            "tools/duplicate_marker.py",
            "TILE_TEMPLATE_MAGIC TILE_TEMPLATE_MAGIC\n",
        )
        self.assertEqual(len(duplicate_marker_hits), 1, duplicate_marker_hits)
        self._assert_deterministic(duplicate_marker_hits)

        dynamic_dup = cl.scan_phase3a_dynamic_dispatch(
            "compiler/plan_schema.py",
            'import importlib\nimportlib.import_module("os")\n',
        )
        self.assertEqual(
            len([v for v in dynamic_dup if v.symbol == "import_module"]),
            1,
            dynamic_dup,
        )
        self._assert_deterministic(dynamic_dup)

        files = {
            "compiler/plan_schema.py": "def broken(:\n",
            "tools/minimal.py": "",
            "driver/common/litenpu_layout.c": "/* minimal */\n",
            "doc/empty.md": "",
        }
        with _synthetic_tree(files) as root:
            first = cl.check_repo(
                root, baseline={"exceptions": []}, use_git=False
            )
            second = cl.check_repo(
                root, baseline={"exceptions": []}, use_git=False
            )
        self.assertEqual(
            [v.to_dict() for v in first.findings],
            [v.to_dict() for v in second.findings],
        )
        self.assertEqual(
            first.findings,
            sorted(set(first.findings), key=lambda v: v.sort_key()),
        )
        self.assertIn(
            "python_syntax_error", {v.rule for v in first.findings}
        )


if __name__ == "__main__":
    unittest.main()
