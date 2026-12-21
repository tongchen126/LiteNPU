#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Phase 3A layout/plan boundary lint rule tests backed by `tools/check_layers.py`."""

from __future__ import annotations

import contextlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tools import check_layers as cl


_NEW_PHASE3A_RULES = cl.PHASE3A_RULES
_NEW_PHASE3B_RULES = cl.PHASE3B_RULES
_NEW_PHASE4_RULES = cl.PHASE4_RULES
_CPU_FALLBACK_FREEZE_RULES = cl.CPU_FALLBACK_FREEZE_RULES
_OWNERSHIP_RULES = cl.OWNERSHIP_RULES
_OPERATOR_METADATA_RULES = cl.OPERATOR_METADATA_RULES
_LEGACY_BAN_RULES = cl.LEGACY_BAN_RULES

_LINT_TMP_ROOT = cl.REPO_ROOT / "build" / "refactor" / "P3B" / "tools_lint" / "lint_tests"
_DUPLICATE_LAYOUT_C_REL = "driver/common/duplicate_layout.c"
_LP_LAYOUT_EXTRA_C_REL = "driver/common/" + "lp_layout_extra.c"
_LAYOUT_EXTRA_H_REL = "driver/include/internal/" + "litenpu_layout_extra.h"
_STRIDE_PROBE_C_REL = "driver/common/" + "stride_probe.c"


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

    def _assert_deterministic(self, findings: list[cl.Violation]) -> None:
        self.assertEqual(
            findings,
            sorted(set(findings), key=lambda v: v.sort_key()),
            "findings must be deterministically sorted and deduplicated",
        )

    def test_00_baseline_integrity_and_new_rule_absence(self):
        baseline_file = cl.REPO_ROOT / cl.BASELINE_REL
        self.assertTrue(
            baseline_file.is_file(),
            f"Missing baseline file: {cl.BASELINE_REL.as_posix()}",
        )
        entries = self.baseline.get("exceptions", [])
        self.assertIsInstance(entries, list)
        self.assertTrue(
            all(isinstance(entry, dict) for entry in entries),
            "baseline exceptions must be objects",
        )
        baseline_entries = list(entries)
        for entry in baseline_entries:
            self.assertIsInstance(entry.get("rule"), str, entry)
            self.assertIsInstance(entry.get("path"), str, entry)
            self.assertTrue(entry.get("match") or entry.get("matches"), entry)
        baseline_rules = {entry.get("rule") for entry in baseline_entries}
        for rules, label in (
            (_NEW_PHASE3A_RULES, "new Phase 3A rules must not be baselined"),
            (_NEW_PHASE3B_RULES, "new Phase 3B rules must not be baselined"),
            (_NEW_PHASE4_RULES, "new Phase 4 rules must not be baselined"),
            (_CPU_FALLBACK_FREEZE_RULES, "CPU fallback freeze rules must not be baselined"),
            (_OWNERSHIP_RULES, "ownership rules must not be baselined"),
            (_OPERATOR_METADATA_RULES, "operator-metadata rules must not be baselined"),
        ):
            self.assertTrue(
                baseline_rules.isdisjoint(rules),
                f"{label}: {sorted(baseline_rules.intersection(rules))}",
            )
        self.assertNotIn(
            cl.RULE_PRODUCTION_LEGACY_LXSL_REFERENCE,
            baseline_rules,
            "stale LXSL target comments were cleaned; no legacy baseline entry remains",
        )
        self.assertNotIn(
            cl.RULE_KERNEL_CORE_USERSPACE_INCLUDE,
            baseline_rules,
            "P7.S2 removed the kernel_core_userspace_include baseline exception",
        )
        baseline_paths = {entry.get("path") for entry in baseline_entries}
        self.assertNotIn("software/__init__.py", baseline_paths)
        for removed_path in (
            "software/src",
            "firmware/legacy_lxsl",
            "deploy/legacy_lxsl.py",
            "software/include/litenpu_runtime.h",
            "software/include/litenpu_scheduler.h",
        ):
            self.assertFalse(
                any(
                    path == removed_path
                    or path.startswith(removed_path.rstrip("/") + "/")
                    for path in baseline_paths
                    if isinstance(path, str)
                ),
                removed_path,
            )

    def test_01_phase3a_scan_scope_and_clean_approved_modules(self):
        for rel in (
            "compiler/plan_builder.py",
            "tools/plan_budget.py",
            "test/harness/mock_plan_runtime.py",
            "driver/include/internal/litenpu_layout.h",
            "driver/include/internal/litenpu_layout_view.h",
            "tools/Makefile",
            "common.py",
            "setup.py",
            "__init__.py",
        ):
            with self.subTest(rel=rel):
                self.assertTrue(cl.is_phase3a_source_scan_target(rel))
        self.assertTrue(cl.is_phase3a_source_scan_target(cl.PHASE3A_LAYOUT_C_REL))
        self.assertTrue(cl.is_phase3a_source_scan_target(cl.PHASE3A_LAYOUT_F32_C_REL))
        self.assertTrue(cl.is_phase3a_source_scan_target(cl.PHASE3A_LAYOUT_HELPER_C_REL))
        self.assertEqual(
            set(cl.PHASE3A_VALIDATOR_C_RELS),
            {
                f"driver/common/litenpu_plan_validator{suffix}.c"
                for suffix in ("", "_plan", "_reloc", "_payload", "_hardening")
            },
        )
        for rel in sorted(cl.PHASE3A_VALIDATOR_C_RELS):
            with self.subTest(validator_rel=rel):
                self.assertTrue(cl.is_phase3a_validator_c_rel(rel))
                self.assertTrue(cl.is_phase3a_source_scan_target(rel))
                self.assertTrue(cl.is_phase3a_approved_layout_plan_module(rel))
        self.assertFalse(
            cl.is_phase3a_validator_c_rel(
                "driver/common/litenpu_plan_validator_internal.h"
            )
        )
        self.assertTrue(cl.is_phase3a_source_scan_target(cl.PHASE4_LOADER_C_REL))
        self.assertTrue(cl.is_phase3a_source_scan_target(cl.PHASE4_LOADER_HEADER_REL))
        self.assertTrue(
            cl.is_phase3a_approved_layout_plan_module(cl.PHASE4_LOADER_C_REL)
        )
        self.assertTrue(
            cl.is_phase3a_approved_layout_plan_module(cl.PHASE4_LOADER_HEADER_REL)
        )
        self.assertTrue(cl.is_phase3a_approved_layout_plan_module(cl.PHASE3A_LAYOUT_HEADER_REL))
        self.assertTrue(cl.is_phase3a_approved_layout_plan_module(cl.PHASE3A_LAYOUT_F32_C_REL))
        self.assertTrue(cl.is_phase3a_approved_layout_plan_module(cl.PHASE3A_LAYOUT_HELPER_C_REL))
        self.assertTrue(cl.is_phase3a_approved_layout_plan_module(cl.PHASE3A_LAYOUT_HELPER_HEADER_REL))
        validator_internal_h = (
            "driver/include/internal/litenpu_plan_validator_internal.h"
        )
        self.assertIn(validator_internal_h, cl.PHASE3A_APPROVED_HEADER_RELS)
        self.assertTrue(
            cl.is_phase3a_approved_layout_plan_module(validator_internal_h)
        )
        validator_header_text = _read_repo(validator_internal_h)
        self.assertEqual(
            cl.scan_ownership_include_direction(
                validator_internal_h, validator_header_text, stage="P8.S4"
            ),
            [],
        )
        # All five validator owner C files may include the private header once
        # its P8.S4 activation is reached; metadata readiness is not a P8.S3
        # rule/metric activation.
        for validator_rel in sorted(cl.PHASE3A_VALIDATOR_C_RELS):
            with self.subTest(validator_owner_include=validator_rel):
                self.assertEqual(
                    cl.scan_ownership_include_direction(
                        validator_rel, _read_repo(validator_rel), stage="P8.S4"
                    ),
                    [],
                )
        # Declaration-only private-header body guard is wired for P8.S4 activation;
        # it rejects static inline/function bodies and mutable globals without
        # activating a new ownership rule in check_layers at P8.S3.
        for bad_header_body in (
            "static inline int probe(void) { return 0; }\n",
            "int probe(void) { return 0; }\n",
            "static int probe_global;\n",
            "struct validator_probe { int x; };\n",
        ):
            with self.subTest(bad_header_body=bad_header_body):
                body_hits = cl.scan_ownership_include_direction(
                    validator_internal_h, bad_header_body, stage="P8.S4"
                )
                self.assertTrue(body_hits)
                self.assertTrue(
                    all(
                        v.rule == cl.RULE_OWNERSHIP_INCLUDE_DIRECTION
                        for v in body_hits
                    ),
                    body_hits,
                )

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
        for rel in sorted(cl.PHASE4_LOADER_NO_LAYOUT_DERIVATION_RELS):
            with self.subTest(loader=rel):
                self.assertEqual(
                    cl.scan_loader_no_layout_derivation(rel, _read_repo(rel)), []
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
                            v.rule == cl.RULE_LEGACY_HARDWARE_TEMPLATE_MARKER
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
                v.rule == cl.RULE_LEGACY_HARDWARE_TEMPLATE_MARKER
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
            if v.rule == cl.RULE_LEGACY_HARDWARE_TEMPLATE_MARKER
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
            all(v.rule == cl.RULE_PHASE3A_DYNAMIC_HOOK_DISPATCH for v in hits),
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
                v.rule == cl.RULE_PHASE3A_DYNAMIC_HOOK_DISPATCH for v in c_hits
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
            if v.rule == cl.RULE_PHASE3A_DYNAMIC_HOOK_DISPATCH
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
            all(v.rule == cl.RULE_LAYOUT_PRIMITIVE_OWNERSHIP for v in dup_hits),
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
            layout_dup_hits[0].rule, cl.RULE_LAYOUT_PRIMITIVE_OWNERSHIP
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
            cl.PHASE3A_LAYOUT_F32_C_REL,
            cl.PHASE3A_LAYOUT_HELPER_C_REL,
        ):
            with self.subTest(other_rel=other_rel):
                decl_hits = cl.scan_layout_primitive_ownership(
                    other_rel, decl
                )
                self.assertTrue(decl_hits)
                self.assertTrue(
                    all(
                        v.rule == cl.RULE_LAYOUT_PRIMITIVE_OWNERSHIP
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
                if v.rule == cl.RULE_LAYOUT_PRIMITIVE_OWNERSHIP
            },
            {"dlfcn.h", "litenpu_backend.h"},
        )
        self._assert_deterministic(include_hits)

        helper_def = (
            "int lp_view_build(const void *desc, void *view)\n"
            "{\n"
            "    return 0;\n"
            "}\n"
        )
        self.assertEqual(
            cl.scan_layout_primitive_ownership(
                cl.PHASE3A_LAYOUT_HELPER_C_REL, helper_def
            ),
            [],
        )
        wrong_helper_module = cl.scan_layout_primitive_ownership(
            cl.PHASE3A_LAYOUT_C_REL, helper_def
        )
        self.assertTrue(wrong_helper_module)
        self.assertTrue(
            all(
                v.rule == cl.RULE_LAYOUT_PRIMITIVE_OWNERSHIP
                for v in wrong_helper_module
            ),
            wrong_helper_module,
        )
        self.assertIn("lp_view_build", {v.symbol for v in wrong_helper_module})
        public_in_helper = cl.scan_layout_primitive_ownership(
            cl.PHASE3A_LAYOUT_HELPER_C_REL, c_def
        )
        self.assertTrue(public_in_helper)
        self.assertIn("lp_layout_copy_strided", {v.symbol for v in public_in_helper})

        # Approved f32/runtime primitive implementation modules own lp_layout_* only.
        for approved_prim_rel in (
            cl.PHASE3A_LAYOUT_F32_C_REL,
            cl.PHASE3A_LAYOUT_RUNTIME_C_REL,
        ):
            with self.subTest(approved_prim_rel=approved_prim_rel):
                self.assertEqual(
                    cl.scan_layout_primitive_ownership(
                        approved_prim_rel, c_def
                    ),
                    [],
                )
                prim_helper_def = cl.scan_layout_primitive_ownership(
                    approved_prim_rel, helper_def
                )
                self.assertTrue(prim_helper_def)
                self.assertIn(
                    "lp_view_build", {v.symbol for v in prim_helper_def}
                )
                prim_include_hits = cl.scan_layout_primitive_ownership(
                    approved_prim_rel, include_text
                )
                self.assertEqual(
                    {
                        v.symbol
                        for v in prim_include_hits
                        if v.rule == cl.RULE_LAYOUT_PRIMITIVE_OWNERSHIP
                    },
                    {"dlfcn.h", "litenpu_backend.h"},
                )
        unapproved_layout = cl.scan_layout_primitive_ownership(
            "driver/common/litenpu_layout_extra.c", c_def
        )
        self.assertTrue(unapproved_layout)
        self.assertIn(
            "lp_layout_copy_strided", {v.symbol for v in unapproved_layout}
        )
        # Unapproved layout-looking source/header paths are rejected outright.
        unapproved_path_c = cl.scan_layout_primitive_ownership(
            "driver/common/litenpu_layout_rogue.c",
            "int helper(void);\n",
        )
        self.assertTrue(unapproved_path_c)
        self.assertEqual(
            unapproved_path_c[0].symbol, "litenpu_layout_rogue.c"
        )
        unapproved_path_h = cl.scan_layout_primitive_ownership(
            "driver/include/internal/litenpu_layout_rogue.h",
            "int helper(void);\n",
        )
        self.assertTrue(unapproved_path_h)
        self.assertEqual(
            {v.symbol for v in unapproved_path_h},
            {"litenpu_layout_rogue.h"},
        )

        header_logic = (
            "static inline int lp_view_coords_equal(const void *a, const void *b)\n"
            "{\n"
            "    return a == b;\n"
            "}\n"
            "int lp_view_build(void *view);\n"
        )
        for header_rel in sorted(cl.PHASE3A_LAYOUT_HEADER_RELS):
            with self.subTest(header_logic=header_rel):
                header_hits = cl.scan_layout_primitive_ownership(
                    header_rel, header_logic
                )
                self.assertTrue(header_hits)
                self.assertTrue(
                    all(
                        v.rule == cl.RULE_LAYOUT_PRIMITIVE_OWNERSHIP
                        for v in header_hits
                    ),
                    header_hits,
                )
                self.assertIn(
                    "lp_view_coords_equal",
                    {v.symbol for v in header_hits},
                )
        helper_decl = "int lp_view_build(const void *desc, void *view);\n"
        self.assertEqual(
            cl.scan_layout_primitive_ownership(
                cl.PHASE3A_LAYOUT_HELPER_HEADER_REL, helper_decl
            ),
            [],
        )
        for wrong_decl_rel in (
            cl.PHASE3A_LAYOUT_HEADER_REL,
            "driver/common/duplicate_view_decl.c",
        ):
            with self.subTest(helper_decl=wrong_decl_rel):
                decl_hits = cl.scan_layout_primitive_ownership(
                    wrong_decl_rel, helper_decl
                )
                self.assertTrue(decl_hits)
                self.assertIn("lp_view_build", {v.symbol for v in decl_hits})
        helper_include_hits = cl.scan_layout_primitive_ownership(
            cl.PHASE3A_LAYOUT_HELPER_C_REL, include_text
        )
        self.assertEqual(
            {
                v.symbol
                for v in helper_include_hits
                if v.rule == cl.RULE_LAYOUT_PRIMITIVE_OWNERSHIP
            },
            {"dlfcn.h", "litenpu_backend.h"},
        )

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
        self.assertIn("compiler/desc_layout.py", cl.PHASE3A_PYTHON_LAYOUT_OWNER_RELS)
        self.assertEqual(
            cl.scan_layout_primitive_ownership(
                "compiler/desc_layout.py",
                "def out_stride(desc, cfg):\n    return 0\n"
                "def src1_stride(desc, cfg):\n    return 0\n",
            ),
            [],
        )
        py_hits = cl.scan_layout_primitive_ownership(
            "compiler/plan_builder.py", py_probe
        )
        self.assertTrue(py_hits)
        self.assertTrue(
            all(v.rule == cl.RULE_LAYOUT_PRIMITIVE_OWNERSHIP for v in py_hits),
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
            if v.rule == cl.RULE_LAYOUT_PRIMITIVE_OWNERSHIP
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
        validator_rels = sorted(cl.PHASE3A_VALIDATOR_C_RELS)
        self.assertEqual(len(validator_rels), 5)
        for rel in validator_rels:
            with self.subTest(rel=rel):
                self.assertEqual(
                    cl.scan_validator_no_layout_derivation(
                        rel, _read_repo(rel)
                    ),
                    [],
                )
        self.assertEqual(
            cl.scan_validator_no_layout_derivation(
                cl.PHASE3A_LAYOUT_C_REL,
                '#include "compiler/lowering.h"\n'
                "int f(void) { return lp_layout_copy_strided(0, 0, 0, 0); }\n",
            ),
            [],
        )
        self.assertEqual(
            cl.scan_validator_no_layout_derivation(
                "driver/common/litenpu_plan_validator_internal.h",
                "int probe(void) { return compute_stride(1, 2); }\n",
            ),
            [],
        )

        comment_probe = (
            "/* lp_layout_transpose compute_stride derive_layout */\n"
            'static const char *s = "lp_layout_copy_strided compute_stride";\n'
            "int ok(void) { return 0; }\n"
        )
        for rel in validator_rels:
            with self.subTest(rel=rel):
                self.assertEqual(
                    cl.scan_validator_no_layout_derivation(rel, comment_probe),
                    [],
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
        for rel in validator_rels:
            with self.subTest(rel=rel):
                hits = cl.scan_validator_no_layout_derivation(rel, probe)
                self.assertTrue(hits)
                self.assertTrue(
                    all(
                        v.rule == cl.RULE_VALIDATOR_LAYOUT_DERIVATION
                        for v in hits
                    ),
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

        synthetic_probe = (
            '#include "compiler/lowering.h"\n'
            "/* lp_layout_transpose compute_stride ignored */\n"
            "int probe(void) {\n"
            "    return lp_layout_copy_strided(0, 0, 0, 0) + "
            "compute_stride(4, 8);\n"
            "}\n"
        )
        files = {rel: synthetic_probe for rel in validator_rels}
        with _synthetic_tree(files) as root:
            result = cl.check_repo(
                root, baseline={"exceptions": []}, use_git=False
            )
        val_findings = [
            v
            for v in result.non_baselined
            if v.rule == cl.RULE_VALIDATOR_LAYOUT_DERIVATION
        ]
        self.assertTrue(val_findings)
        self.assertEqual(
            {v.path for v in val_findings},
            set(validator_rels),
        )
        self.assertTrue(
            {
                "compiler/lowering.h",
                "lp_layout_copy_strided",
                "compute_stride",
            }.issubset({v.symbol for v in val_findings})
        )

    def test_05b_validator_submodule_ownership_group_baseline_and_five_modules(self):
        self.assertEqual(cl.VALIDATOR_SUBMODULE_OWNERSHIP_ACTIVATION, "P8.S4")
        self.assertEqual(
            cl.RULE_VALIDATOR_SUBMODULE_OWNERSHIP,
            "validator_submodule_ownership",
        )
        self.assertIn(
            cl.RULE_VALIDATOR_SUBMODULE_OWNERSHIP, cl.OWNERSHIP_RULES
        )
        self.assertIn(cl.RULE_VALIDATOR_SUBMODULE_OWNERSHIP, cl.RULE_NAMES)
        manifest = cl.OWNERSHIP_MANIFEST
        section = manifest["validator_submodule_ownership"]
        self.assertEqual(section["activation"], "P8.S4")
        self.assertEqual(
            section["rule"], cl.RULE_VALIDATOR_SUBMODULE_OWNERSHIP
        )
        self.assertEqual(
            tuple(section["owner_groups"]),
            (
                "validator_main",
                "validator_plan",
                "validator_reloc",
                "validator_payload",
                "validator_hardening",
            ),
        )
        self.assertEqual(
            tuple(section["owner_files"]), tuple(cl.VALIDATOR_OWNER_FILES)
        )
        self.assertEqual(
            section["private_header"], cl.VALIDATOR_PRIVATE_HEADER
        )
        self.assertEqual(len(section["narrow_api"]), 9)
        self.assertEqual(
            tuple(section["narrow_api"]), tuple(cl.VALIDATOR_NARROW_APIS)
        )
        restricted = manifest["restricted_private_headers"][
            "litenpu_plan_validator_internal.h"
        ]
        self.assertEqual(
            restricted["allowed"], frozenset(cl.VALIDATOR_OWNER_FILES)
        )
        self.assertEqual(restricted["activation"], "P8.S4")
        self.assertTrue(restricted["declaration_only"])
        self.assertEqual(cl.CHECK_LAYERS_OWNERSHIP_STAGE, "P8.S8")
        self.assertEqual(
            cl.RULE_OPERATOR_METADATA_MANUAL_MIRROR,
            "operator_metadata_manual_mirror",
        )
        self.assertIn(
            cl.RULE_OPERATOR_METADATA_MANUAL_MIRROR,
            cl.OPERATOR_METADATA_RULES,
        )
        self.assertIn(cl.RULE_OPERATOR_METADATA_MANUAL_MIRROR, cl.RULE_NAMES)
        validator_rels = sorted(cl.PHASE3A_VALIDATOR_C_RELS)
        self.assertEqual(len(validator_rels), 5)
        for rel in validator_rels:
            self.assertEqual(cl.ownership_owner_group(rel), cl.VALIDATOR_OWNER_GROUPS[rel])
            self.assertEqual(
                cl.OWNERSHIP_MANIFEST["group_activation"][
                    cl.VALIDATOR_OWNER_GROUPS[rel]
                ],
                "P8.S4",
            )
        # Synthetic five-module layout-derivation probe fires both the legacy
        # validator_layout_derivation rule and the new ownership rule for every
        # validator file, never baselined.
        probe = (
            '#include "compiler/lowering.h"\n'
            "int probe(void) { return compute_stride(4, 8) + "
            "lp_layout_copy_strided(0, 0, 0, 0); }\n"
        )
        files = {
            rel: probe for rel in validator_rels
        }
        files["driver/common/litenpu_plan_loader.c"] = (
            '#include "litenpu_plan_validator_internal.h"\n'
        )
        with _synthetic_tree(files) as root:
            result = cl.check_repo(
                root, baseline={"exceptions": []}, use_git=False
            )
            new_hits = [
                v for v in result.non_baselined
                if v.rule == cl.RULE_VALIDATOR_SUBMODULE_OWNERSHIP
            ]
            self.assertEqual(
                {v.path for v in new_hits if v.path in validator_rels},
                set(validator_rels),
            )
            self.assertTrue(any(
                v.path == "driver/common/litenpu_plan_loader.c"
                and v.symbol == "litenpu_plan_validator_internal.h"
                for v in new_hits
            ), new_hits)
            legacy_hits = [
                v for v in result.non_baselined
                if v.rule == cl.RULE_VALIDATOR_LAYOUT_DERIVATION
            ]
            self.assertEqual({v.path for v in legacy_hits}, set(validator_rels))
            self.assertEqual(
                cl.classify_findings(new_hits, self.baseline)[0], []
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
        self.assertEqual(missing[0].rule, cl.RULE_MOCK_HARDWARE_OVERLAP_CLAIM)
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
                        v.rule == cl.RULE_MOCK_HARDWARE_OVERLAP_CLAIM for v in hits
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
                v.rule == cl.RULE_MOCK_HARDWARE_OVERLAP_CLAIM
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
            if v.rule == cl.RULE_MOCK_HARDWARE_OVERLAP_CLAIM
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
        new_rules = set(_NEW_PHASE3A_RULES) | set(_NEW_PHASE4_RULES)
        legacy_rules = set(_LEGACY_BAN_RULES)
        ownership_rules = set(_OWNERSHIP_RULES)
        operator_metadata_rules = set(_OPERATOR_METADATA_RULES)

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
            "compiler/emulator.py": (
                "from litenpu.compiler import plan_schema\n"
            ),
            "compiler/emulator_math.py": (
                "from litenpu.common import requantize_int32\n"
            ),
            "compiler/v5_probe.py": "PackageHeader = 1\n",
            "tools/abi_probe.py": "MIN = LITENPU_PKG_ABI_VERSION_MIN\n",
            "driver/include/internal/litenpu_reloc.h": (
                "typedef void (*lp_callback_t)(void);\n"
            ),
            "driver/common/litenpu_layout.c": "#include <dlfcn.h>\n",
            "driver/include/internal/litenpu_plan.h": (
                "int lp_layout_transpose(const void *s, const void *sd, "
                "void *d, const void *dd);\n"
            ),
            "driver/common/litenpu_plan_loader.c": (
                '#include "compiler/lowering.h"\n'
                "int probe(void) {\n"
                "    return compute_stride(4, 8);\n"
                "}\n"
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
            "deploy/probe.py": (
                "from litenpu.deploy.legacy_lxsl import build_scheduler_firmware\n"
            ),
            "driver/probe.c": 'const char *u = "soc://";\n',
            "software/src/probe.c": "int probe(void) { return 0; }\n",
            "tools/runtime_probe.py": 'TIER = "xsim"\n',
            "docs/runtime_probe.md": "Legacy c_sw tier\n",
            "test/test_runtime_probe.py": (
                "def build_scheduler_firmware():\n    return None\n"
            ),
            "driver/common/litenpu_session.c": (
                '#include "litenpu_exec_core_internal.h"\n'
            ),
            "driver/include/internal/litenpu_session.h": (
                "#define SESSION_SHELL_FWD(x) litenpu_session_run(x)\n"
            ),
            "driver/common/litenpu_exec_core.c": (
                '#include "litenpu_exec_io_internal.h"\n'
                "int probe(litenpu_exec_io_state_t *io) { return io->ctx_io; }\n"
                "int probe_prepared(void *r) { return ((struct req *)r)->prepared_graph != 0; }\n"
            ),
            "driver/common/litenpu_executor.c": (
                "int probe_kops(const litenpu_kernel_backend_ops_t *kops) "
                "{ return (kops != 0); }\n"
            ),
            "driver/include/internal/litenpu_executor.h": (
                "typedef struct { int handle; } litenpu_kernel_graph_entry_t;\n"
            ),
            "driver/common/litenpu_runner_io.c": (
                '#include "litenpu_session.h"\n'
            ),
            "driver/common/litenpu_exec_io.c": (
                '#include "litenpu_runner_private.h"\n'
            ),
            "driver/common/litenpu_probe_diag.c": (
                "static char last_error[64];\n"
                "struct litenpu_probe_diag { litenpu_load_diag_t diag; };\n"
            ),
            "test/test_probe_p6s3.py": (
                "PROBE = "
                + repr(
                    "int probe(litenpu_rt_model_t *rt) { return rt->"
                    + "initialized; }\n"
                )
                + "\n"
            ),
            "compiler/capabilities.py": (
                '_MIRROR_OP_NAMES = frozenset({"Conv"})\n'
            ),
        }
        with _synthetic_tree(files) as root:
            result = cl.check_repo(
                root, baseline=self.baseline, use_git=False
            )
        self.assertGreater(len(result.non_baselined), 0)
        expected_rules = (
            new_rules | legacy_rules | ownership_rules | operator_metadata_rules
        )
        new_findings = [
            v for v in result.findings if v.rule in expected_rules
        ]
        self.assertEqual({v.rule for v in new_findings}, expected_rules)
        self.assertFalse(
            [v for v in result.baselined if v.rule in expected_rules]
        )
        for finding in new_findings:
            self.assertIn(finding, result.non_baselined)
        self.assertTrue(any(
            finding.rule == cl.RULE_SINGLE_ERROR_DIAG_OWNER
            and finding.path == "driver/common/litenpu_probe_diag.c"
            for finding in new_findings
        ), new_findings)
        self.assertTrue(any(
            finding.rule == cl.RULE_OWNERSHIP_INCLUDE_DIRECTION
            and finding.path == "driver/common/litenpu_runner_io.c"
            and finding.symbol == "litenpu_session.h"
            for finding in new_findings
        ), new_findings)
        self.assertTrue(any(
            finding.rule == cl.RULE_OWNERSHIP_INCLUDE_DIRECTION
            and finding.path == "driver/common/litenpu_exec_io.c"
            and finding.symbol == "litenpu_runner_private.h"
            for finding in new_findings
        ), new_findings)
        self.assertTrue(any(
            finding.rule == cl.RULE_RUNTIME_PROBE_DIRECT_FIELD_ACCESS
            and finding.path == "test/test_probe_p6s3.py"
            and finding.symbol == "initialized"
            for finding in new_findings
        ), new_findings)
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
            cl.scan_legacy_lxsl_references("compiler/empty.py", ""), []
        )
        self.assertEqual(
            cl.scan_legacy_uri_alias_references("compiler/empty.py", ""), []
        )
        self.assertEqual(cl.scan_removed_legacy_path("compiler/empty.py"), [])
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
        for validator_rel in sorted(cl.PHASE3A_VALIDATOR_C_RELS):
            self.assertEqual(
                cl.scan_validator_no_layout_derivation(validator_rel, ""),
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
            cl.RULE_PYTHON_SYNTAX_ERROR, {v.rule for v in first.findings}
        )

        legacy_dup = cl.scan_legacy_lxsl_references(
            "tools/duplicate_legacy.py", "LXSL LXSL\n"
        )
        self.assertEqual(len(legacy_dup), 1, legacy_dup)
        self._assert_deterministic(legacy_dup)

        runtime_dup = cl.scan_legacy_lxsl_references(
            "tools/duplicate_runtime.py", "c_sw c_sw\n"
        )
        self.assertEqual(len(runtime_dup), 1, runtime_dup)
        self.assertEqual(runtime_dup[0].symbol, "c_sw")
        self._assert_deterministic(runtime_dup)

        uri_dup = cl.scan_legacy_uri_alias_references(
            "tools/duplicate_uri.py", "soc:// soc://\n"
        )
        self.assertEqual(len(uri_dup), 1, uri_dup)
        self._assert_deterministic(uri_dup)

    def test_09_legacy_lxsl_reference_ban_and_phase3b_scope(self):
        cases = (
            ("LXSL", "LXSL"),
            ("LXSLClient", "LXSLClient"),
            ("legacy_lxsl", "legacy_lxsl"),
            (
                "from litenpu.deploy.legacy_lxsl import build_scheduler_firmware",
                "legacy_lxsl",
            ),
            ('path = "software/src/litenpu_runtime.c"', "software/src"),
            ('FW = "litenpu_scheduler_fw.bin"', "litenpu_scheduler_fw"),
            ('FW = "scheduler_fw.bin"', "scheduler_fw"),
            (
                '#include "software/include/litenpu_runtime.h"',
                "software/include/litenpu_runtime.h",
            ),
            (
                '#include "software/include/litenpu_scheduler.h"',
                "software/include/litenpu_scheduler.h",
            ),
            ('TIER = "c_sw"', "c_sw"),
            ('TIER = "migen_sim"', "migen_sim"),
            ('TIER = "xsim"', "xsim"),
            ("HostCSW()", "HostCSW"),
            ("HostCSWRuntime()", "HostCSWRuntime"),
            ("#define LITENPU_SERIAL_SYNC 0x4C58534Cu", "LITENPU_SERIAL_SYNC"),
            ("#define LITENPU_SERIAL_CMD_PING 0x01u", "LITENPU_SERIAL_CMD_PING"),
            ("#define LITENPU_JOB_ABI_VERSION 2u", "LITENPU_JOB_ABI_VERSION"),
            ("#define LITENPU_JOB_MAGIC 0x424A584Cu", "LITENPU_JOB_MAGIC"),
            ("flags = LITENPU_JOB_FLAG_MULTI_IO", "LITENPU_JOB_FLAG_MULTI_IO"),
            ("state = LITENPU_JOB_PENDING", "LITENPU_JOB_PENDING"),
            ("litenpu_job_table_t table;", "litenpu_job_table_t"),
            ("litenpu_job_desc_t desc;", "litenpu_job_desc_t"),
            ("litenpu_job_state_t state;", "litenpu_job_state_t"),
            ("parse_scheduler_serial_log(log)", "parse_scheduler_serial_log"),
            ("hdr = JobTableHeader()", "JobTableHeader"),
            ("job = JobDesc()", "JobDesc"),
            ("state = JobState.PENDING", "JobState"),
            ("flags = JobFlags.MULTI_IO", "JobFlags"),
            ("cmd = SerialCmd.PING", "SerialCmd"),
            ("level = SchedDebugLevel.INFO", "SchedDebugLevel"),
            ("level = LITENPU_SCHED_DEBUG_PROFILE", "LITENPU_SCHED_DEBUG_PROFILE"),
            ("sched_debug = 1", "sched_debug"),
            ("litenpu_hal_sw_set_caps(&caps)", "litenpu_hal_sw_set_caps"),
            ("/* implemented in litenpu_hal_sw.c */", "litenpu_hal_sw.c"),
            ("/* litenpu_hal_litex.c */", "litenpu_hal_litex.c"),
            ("litenpu_hal_sched_get_pending()", "litenpu_hal_sched_get_pending"),
            ("litenpu_hal_read_cycles32()", "litenpu_hal_read_cycles32"),
            ("LITENPU_BAKED_CACHE_SLOTS", "LITENPU_BAKED_CACHE_SLOTS"),
            ("pack_job_table(hdr, jobs)", "pack_job_table"),
            ("unpack_job_table(buf)", "unpack_job_table"),
            ("build_scheduler_firmware()", "build_scheduler_firmware"),
            ("get_firmware_dir()", "get_firmware_dir"),
            ("get_src_dir()", "get_src_dir"),
            ("get_host_sources()", "get_host_sources"),
            ("get_litex_sources()", "get_litex_sources"),
            ("wait_scheduler_ready(dev)", "wait_scheduler_ready"),
            ("SOURCE = SERIAL_UART", "SERIAL_UART"),
            ("SOURCE = LITENPU_SOURCE_SERIAL_UART", "LITENPU_SOURCE_SERIAL_UART"),
        )
        for source, expected_symbol in cases:
            with self.subTest(source=source):
                hits = cl.scan_legacy_lxsl_references(
                    "deploy/probe.py", source + "\n"
                )
                self.assertTrue(hits, source)
                self.assertIn(expected_symbol, {v.symbol for v in hits})
                self.assertTrue(
                    all(
                        v.rule == cl.RULE_PRODUCTION_LEGACY_LXSL_REFERENCE
                        for v in hits
                    ),
                    hits,
                )
                self._assert_deterministic(hits)

        # Ported cases preserve the full legacy-LXSL token surface beyond the
        # generic scanner probes above.
        for rel_path, source, expected_symbol in (
            (
                "deploy/build_hw.py",
                "from litenpu.deploy.legacy_lxsl import build_scheduler_firmware\n",
                "legacy_lxsl",
            ),
            (
                "deploy/bundle.py",
                "from litenpu.deploy.legacy_lxsl import build_scheduler_firmware\n",
                "legacy_lxsl",
            ),
            (
                "bench/analyze_bottlenecks.py",
                "from litenpu.deploy.legacy_lxsl import build_scheduler_firmware\n",
                "legacy_lxsl",
            ),
            (
                "deploy/fake.py",
                "from litenpu.deploy import legacy_lxsl\n",
                "legacy_lxsl",
            ),
            (
                "software/__init__.py",
                "Helper: `litenpu.deploy.legacy_lxsl` (`firmware/legacy_lxsl/firmware/`).\n",
                "legacy_lxsl",
            ),
            (
                "deploy/fake.py",
                '"""Transitional helper files: deploy/legacy_lxsl.py and firmware/legacy_lxsl/."""\n',
                "legacy_lxsl",
            ),
            (
                "deploy/fake.py",
                "from litenpu.deploy.transport import LXSLClient\n",
                "LXSLClient",
            ),
            (
                "deploy/fake.py",
                "from litenpu.deploy.legacy_lxsl import build_scheduler_firmware  # LXSLClient\n",
                "LXSLClient",
            ),
            (
                "deploy/fake.py",
                "LEGACY_LXSL = True\n",
                "LEGACY_LXSL",
            ),
            (
                "deploy/fake.py",
                'path = "firmware/new_lxsl_scheduler"\n',
                "new_lxsl_scheduler",
            ),
            (
                "tools/fake.py",
                "state = JobState.DONE\n",
                "JobState",
            ),
            (
                "driver/fake.c",
                "#define LITENPU_SCHED_DEBUG_PROFILE 2\n",
                "LITENPU_SCHED_DEBUG_PROFILE",
            ),
            (
                "driver/fake.c",
                "/* litenpu_hal_sw_set_caps / litenpu_hal_sw.c */\n",
                "litenpu_hal_sw_set_caps",
            ),
            (
                "docs/guide.md",
                "Removed c_sw and xsim tiers.\n",
                "c_sw",
            ),
        ):
            with self.subTest(legacy_rel=rel_path, legacy_source=source):
                hits = cl.scan_legacy_lxsl_references(rel_path, source)
                self.assertTrue(hits, source)
                self.assertIn(expected_symbol, {v.symbol for v in hits})
                self.assertTrue(
                    all(
                        v.rule == cl.RULE_PRODUCTION_LEGACY_LXSL_REFERENCE
                        for v in hits
                    ),
                    hits,
                )
                self._assert_deterministic(hits)

        # Token boundaries and benign Vivado `xsim` tool-name prose must stay clean.
        for clean_source in (
            "from litenpu.deploy import transport\n",
            "c_switches = 1\n",
            "cs_sw = 1\n",
            "migen_simulator = 1\n",
            "LITENPU_JOB_SLOT_QUEUED = 2u\n",
            "litenpu_job_slot_set_next(slot, 1);\n",
            "xsimulator = 1\n",
            "Timing & Vivado `xsim` Discipline:\n",
            "delta-cycle re-triggering in `xsim`.\n",
            '"""Canonical driver scheduler header: '
            'driver/include/internal/litenpu_scheduler.h."""\n',
        ):
            with self.subTest(clean_source=clean_source):
                self.assertEqual(
                    cl.scan_legacy_lxsl_references(
                        "deploy/clean.py", clean_source
                    ),
                    [],
                )

        # Removed Phase 1 transitional helper has no exemption anymore.
        transitional = cl.scan_legacy_lxsl_references(
            "deploy/fake.py",
            "from litenpu.deploy.legacy_lxsl import build_scheduler_firmware\n",
        )
        self.assertTrue(transitional)
        self.assertIn("legacy_lxsl", {v.symbol for v in transitional})

        for rel in (
            "common.py",
            "setup.py",
            "__init__.py",
            "tools/probe.py",
            "tools/Makefile",
            "compiler/probe.py",
            "core/probe.py",
            "soc/probe.py",
            "software/probe.py",
            "driver/probe.c",
            "frontend/probe.py",
            "adapters/probe.py",
            "targets/probe.py",
            "deploy/probe.py",
            "bench/probe.py",
            "demo/probe.py",
            "firmware/probe.c",
            "AGENTS.md",
            "README.md",
            "docs/api_software.md",
            "docs/README.md",
            "driver/README.md",
            "demo/README.md",
            "bench/README.md",
            "core/README.md",
            "test/README.md",
        ):
            with self.subTest(included=rel):
                self.assertTrue(cl.is_legacy_source_scan_target(rel))
        for rel in (
            "doc/ARCHITECTURE.md",
            "doc/history.py",
            "doc/adr/0012-hard-legacy-removal-and-single-package-abi.md",
            "docs/current.py",
            "docs/arch.jpeg",
            "test/test_abi_compat.py",
            "test/harness/backends.py",
            "test/test_history.md",
            "test/profiling/README.md",
            "test/stage/negative.md",
            "build/generated.py",
            "build/docs.md",
            "tools/check_layers.py",
            "tools/architecture_baseline.json",
        ):
            with self.subTest(excluded=rel):
                self.assertFalse(cl.is_legacy_source_scan_target(rel))

        files = {
            "tools/probe.py": 'LEGACY = "LXSL"\n',
            "compiler/probe.py": 'path = "software/src/litenpu_runtime.c"\n',
            "bench/probe.py": (
                "from litenpu.deploy.legacy_lxsl import build_scheduler_firmware\n"
            ),
            "core/probe.py": 'TIER = "c_sw"\n',
            "docs/guide.md": "Legacy run uses xsim and HostCSW.\n",
            "README.md": "Removed sched_debug option.\n",
            "test/README.md": "Former c_sw tier removed.\n",
            "AGENTS.md": "No migen_sim tier.\n",
            "driver/README.md": "No LITENPU_SERIAL_SYNC.\n",
            "demo/README.md": "Legacy LXSL scheduler\n",
            "bench/README.md": "No parse_scheduler_serial_log.\n",
            "firmware/legacy_lxsl/firmware/main.c": 'const char *p = "LXSL";\n',
            "doc/history.py": 'LEGACY = "LXSL"\n',
            "doc/history.md": "Legacy LXSL xsim c_sw\n",
            "docs/current.py": 'LEGACY = "LXSL"\n',
            "test/test_history.py": 'LEGACY = "LXSL"\n',
            "test/test_history.md": "Legacy LXSL c_sw\n",
            "test/profiling/README.md": "Legacy LXSL c_sw\n",
            "test/stage/negative.md": "Legacy LXSL c_sw\n",
            "build/docs.md": "Legacy LXSL c_sw\n",
        }
        with _synthetic_tree(files) as root:
            result = cl.check_repo(
                root, baseline={"exceptions": []}, use_git=False
            )
        legacy_findings = [
            v
            for v in result.non_baselined
            if v.rule == cl.RULE_PRODUCTION_LEGACY_LXSL_REFERENCE
        ]
        self.assertEqual(
            {v.path for v in legacy_findings},
            {
                "tools/probe.py",
                "compiler/probe.py",
                "bench/probe.py",
                "core/probe.py",
                "docs/guide.md",
                "README.md",
                "test/README.md",
                "AGENTS.md",
                "driver/README.md",
                "demo/README.md",
                "bench/README.md",
                "firmware/legacy_lxsl/firmware/main.c",
            },
        )
        flagged_paths = {v.path for v in result.non_baselined}
        for excluded in (
            "doc/history.py",
            "doc/history.md",
            "docs/current.py",
            "test/test_history.py",
            "test/test_history.md",
            "test/profiling/README.md",
            "test/stage/negative.md",
            "build/docs.md",
        ):
            self.assertNotIn(excluded, flagged_paths)

    def test_10_legacy_uri_alias_ban_and_scope(self):
        for alias in ("npu_dev://", "soc://", "litex://"):
            with self.subTest(alias=alias):
                hits = cl.scan_legacy_uri_alias_references(
                    "driver/probe.c",
                    f'static const char *u = "{alias}";\n',
                )
                self.assertEqual(len(hits), 1, hits)
                self.assertEqual(hits[0].rule, cl.RULE_PRODUCTION_LEGACY_URI_ALIAS)
                self.assertEqual(hits[0].symbol, alias)
                self._assert_deterministic(hits)

        help_hit = cl.scan_legacy_uri_alias_references(
            "deploy/probe.py",
            'parser.add_argument("--uri", '
            'help="Use npu_dev://0 or soc://")\n',
        )
        self.assertEqual(
            {v.symbol for v in help_hit}, {"npu_dev://", "soc://"}
        )
        help_all = cl.scan_legacy_uri_alias_references(
            "deploy/fake.py",
            'HELP = "Use npu_dev://0 or soc:// or litex://"\n',
        )
        self.assertEqual(
            {v.symbol for v in help_all},
            {"npu_dev://", "soc://", "litex://"},
        )
        self.assertTrue(
            all(
                v.rule == cl.RULE_PRODUCTION_LEGACY_URI_ALIAS
                for v in help_all
            ),
            help_all,
        )
        for canonical_uri in (
            'URI = "npu://0"\n',
            'URI = "baremetal://0"\n',
            'URI = "mock://"\n',
        ):
            with self.subTest(canonical_uri=canonical_uri):
                self.assertEqual(
                    cl.scan_legacy_uri_alias_references(
                        "driver/ok.c", canonical_uri
                    ),
                    [],
                )
        canonical = 'uris = ["npu://", "npu://0", "baremetal://", "mock://"]\n'
        self.assertEqual(
            cl.scan_legacy_uri_alias_references("driver/probe.c", canonical),
            [],
        )
        self.assertEqual(
            cl.scan_legacy_uri_alias_references(
                "driver/probe.c", "npu_dev_parse_uri();\n"
            ),
            [],
        )

        for rel in (
            "driver/probe.c",
            "demo/probe.py",
            "tools/probe.py",
            "bench/probe.py",
            "adapters/probe.py",
            "deploy/probe.py",
            "compiler/probe.py",
            "AGENTS.md",
            "README.md",
            "docs/api_software.md",
            "docs/README.md",
            "driver/README.md",
            "demo/README.md",
            "bench/README.md",
            "core/README.md",
            "test/README.md",
        ):
            with self.subTest(included=rel):
                self.assertTrue(cl.is_legacy_source_scan_target(rel))
        for rel in (
            "doc/adr/0004-backend-uri-policy.md",
            "doc/history.py",
            "docs/current.py",
            "test/test_abi_compat.py",
            "test/test_history.md",
            "test/profiling/README.md",
            "test/stage/negative.md",
            "build/probe.py",
            "build/docs.md",
        ):
            with self.subTest(excluded=rel):
                self.assertFalse(cl.is_legacy_source_scan_target(rel))

        files = {
            "driver/probe.c": '#include <stddef.h>\nconst char *uri = "soc://";\n',
            "tools/probe.py": 'HELP = "npu_dev://0"\n',
            "demo/probe.py": 'URI = "litex://"\n',
            "docs/guide.md": "Removed alias litex:// here.\n",
            "README.md": "Do not use npu_dev:// anywhere.\n",
            "test/README.md": "Canonical npu://; removed soc://.\n",
            "doc/history.py": 'URI = "npu_dev://"\n',
            "doc/history.md": "Historical npu_dev:// soc:// litex://\n",
            "docs/current.py": 'URI = "litex://"\n',
            "test/test_alias.py": 'URI = "soc://"\n',
            "test/test_alias.md": "Historical soc:// alias\n",
            "test/profiling/README.md": "Historical litex:// alias\n",
            "demo/README.md": "npu_dev:// soc:// litex://\n",
        }
        with _synthetic_tree(files) as root:
            result = cl.check_repo(
                root, baseline={"exceptions": []}, use_git=False
            )
        uri_findings = [
            v
            for v in result.non_baselined
            if v.rule == cl.RULE_PRODUCTION_LEGACY_URI_ALIAS
        ]
        self.assertEqual(
            {v.path for v in uri_findings},
            {
                "driver/probe.c",
                "tools/probe.py",
                "demo/probe.py",
                "docs/guide.md",
                "README.md",
                "test/README.md",
                "demo/README.md",
            },
        )
        flagged_paths = {v.path for v in result.non_baselined}
        for excluded in (
            "doc/history.py",
            "doc/history.md",
            "docs/current.py",
            "test/test_alias.py",
            "test/test_alias.md",
            "test/profiling/README.md",
        ):
            self.assertNotIn(excluded, flagged_paths)

    def test_11_removed_legacy_paths_stay_deleted(self):
        removed_paths = """
            firmware/legacy_lxsl/firmware/main.c
            deploy/legacy_lxsl.py
            software/src/litenpu_runtime.c
            software/include/litenpu_runtime.h
            software/include/litenpu_scheduler.h
            test/baremetal_lxsl/firmware/main.c
            driver/backends/backend_linux_uio.c
            driver/backends/backend_pcie.c
            test/c_fixtures/embedded_model_smoke.c
            test/c_fixtures/pkg_header_check.c
            test/pkg_compiler/__init__.py
            test/test_runtime_u6.py
            test/profiling/c_sw.py
            test/profiling/driver_probe.c
            test/profiling/driver_probe.py
            test/profiling/families/cnn_spatial2d.py
            test/profiling/families/dense.py
            test/profiling/families/synthesize.py
            test/profiling/findings.py
            test/profiling/pipeline.py
            test/profiling/profile_model.py
            test/profiling/report.py
            test/test_v4_phase1c_causal_softmax.py
            test/test_v4_phase1d1_zynq_axi_xsim.py
        """.split()
        for rel in removed_paths:
            with self.subTest(removed=rel):
                matched = cl.removed_legacy_path_match(rel)
                self.assertTrue(matched, f"expected removed path match for {rel}")
                hits = cl.scan_removed_legacy_path(rel)
                self.assertEqual(len(hits), 1, hits)
                self.assertEqual(hits[0].rule, cl.RULE_LEGACY_PATH_REINTRODUCED)
                self.assertEqual(hits[0].path, rel)
                self.assertEqual(hits[0].symbol, matched)

        allowed_paths = """
            software/__init__.py
            software/pcie_boot_rom/main.c
            software/include/litenpu_abi.h
            software/include/litenpu_hal.h
            driver/common/litenpu_scheduler.c
            driver/include/internal/litenpu_scheduler.h
            test/c_fixtures/abi_check.c
            test/profiling/adapter_analysis.py
            test/profiling/baremetal_analysis.py
            test/profiling/baremetal_runner_probe.py
            test/profiling/catalog.py
            test/profiling/structural.py
            test/test_v4_phase1c_gather_rows.py
            test/test_v4_phase1d1_targets_wb.py
        """.split()
        for rel in allowed_paths:
            with self.subTest(allowed=rel):
                self.assertIsNone(cl.removed_legacy_path_match(rel))
                self.assertEqual(cl.scan_removed_legacy_path(rel), [])

        files = {
            "firmware/legacy_lxsl/firmware/main.c": "int main(void) { return 0; }\n",
            "deploy/legacy_lxsl.py": "def build_scheduler_firmware():\n    return None\n",
            "software/src/litenpu_runtime.c": "int x;\n",
            "software/include/litenpu_runtime.h": "#define X 1\n",
            "software/include/litenpu_scheduler.h": "#define Y 1\n",
            "test/baremetal_lxsl/firmware/main.c": "int main(void) { return 0; }\n",
            "test/c_fixtures/embedded_model_smoke.c": "int placeholder;\n",
            "test/c_fixtures/pkg_header_check.c": "int placeholder;\n",
            "test/pkg_compiler/__init__.py": "PLACEHOLDER = 1\n",
            "test/test_runtime_u6.py": "PLACEHOLDER = 1\n",
            "test/profiling/c_sw.py": "PLACEHOLDER = 1\n",
            "test/profiling/driver_probe.c": "int placeholder;\n",
            "test/profiling/driver_probe.py": "PLACEHOLDER = 1\n",
            "test/profiling/families/dense.py": "PLACEHOLDER = 1\n",
            "test/profiling/findings.py": "PLACEHOLDER = 1\n",
            "test/profiling/pipeline.py": "PLACEHOLDER = 1\n",
            "test/profiling/profile_model.py": "PLACEHOLDER = 1\n",
            "test/profiling/report.py": "PLACEHOLDER = 1\n",
            "test/test_v4_phase1c_causal_softmax.py": "PLACEHOLDER = 1\n",
            "test/test_v4_phase1d1_zynq_axi_xsim.py": "PLACEHOLDER = 1\n",
            "software/pcie_boot_rom/main.c": "int main(void) { return 0; }\n",
            "software/include/litenpu_abi.h": "#define LITENPU_ABI_VERSION 3\n",
            "software/include/litenpu_hal.h": "#define LITENPU_HAL_H 1\n",
            "test/c_fixtures/abi_check.c": "int placeholder;\n",
            "test/profiling/adapter_analysis.py": "PLACEHOLDER = 1\n",
            "test/test_v4_phase1c_gather_rows.py": "PLACEHOLDER = 1\n",
        }
        with _synthetic_tree(files) as root:
            result = cl.check_repo(
                root, baseline={"exceptions": []}, use_git=False
            )
        path_findings = [
            v
            for v in result.non_baselined
            if v.rule == cl.RULE_LEGACY_PATH_REINTRODUCED
        ]
        self.assertEqual(
            {v.path for v in path_findings},
            {
                "firmware/legacy_lxsl/firmware/main.c",
                "deploy/legacy_lxsl.py",
                "software/src/litenpu_runtime.c",
                "software/include/litenpu_runtime.h",
                "software/include/litenpu_scheduler.h",
                "test/baremetal_lxsl/firmware/main.c",
                "test/c_fixtures/embedded_model_smoke.c",
                "test/c_fixtures/pkg_header_check.c",
                "test/pkg_compiler/__init__.py",
                "test/test_runtime_u6.py",
                "test/profiling/c_sw.py",
                "test/profiling/driver_probe.c",
                "test/profiling/driver_probe.py",
                "test/profiling/families/dense.py",
                "test/profiling/findings.py",
                "test/profiling/pipeline.py",
                "test/profiling/profile_model.py",
                "test/profiling/report.py",
                "test/test_v4_phase1c_causal_softmax.py",
                "test/test_v4_phase1d1_zynq_axi_xsim.py",
            },
        )
        for retained in (
            "software/pcie_boot_rom/main.c",
            "software/include/litenpu_abi.h",
            "software/include/litenpu_hal.h",
            "test/c_fixtures/abi_check.c",
            "test/profiling/adapter_analysis.py",
            "test/test_v4_phase1c_gather_rows.py",
        ):
            self.assertNotIn(retained, {v.path for v in path_findings})

    def test_12_capture_baseline_has_no_legacy_assumptions(self):
        text = _read_repo("tools/capture_baseline.py")
        self.assertEqual(
            cl.scan_legacy_lxsl_references("tools/capture_baseline.py", text),
            [],
        )
        self.assertEqual(
            cl.scan_legacy_uri_alias_references(
                "tools/capture_baseline.py", text
            ),
            [],
        )
        self.assertNotIn('"software/src"', text)
        self.assertNotIn("LITENPU_JOB_ABI_VERSION", text)
        self.assertNotIn("LITENPU_JOB_MAGIC", text)
        from tools import capture_baseline

        self.assertNotIn("software/src", capture_baseline._SOURCE_LOC_DIRS)
        self.assertFalse(hasattr(cl, "_KNOWN_SOFTWARE_SRC"))

        names = cl._discover_source_basenames(cl.REPO_ROOT)
        self.assertEqual(names[1], frozenset())
        all_names = names[0] | names[1]
        self.assertEqual(
            cl.scan_source_lists_in_source(
                "software/probe.py",
                'SOURCES = ["litenpu_hal_sw.c", "litenpu_runtime.c"]\n',
                all_names,
            ),
            [],
        )
        self.assertEqual(
            cl.scan_source_lists_in_source(
                "software/Makefile",
                "SRCS := software/src/litenpu_hal_sw.c software/src/litenpu_runtime.c\n",
                all_names,
            ),
            [],
        )


    def test_13_phase4_v6_only_clean_build_rules(self):
        for rel in (
            "compiler/lowering_context.py",
            "compiler/passes/pipeline.py",
            "compiler/plan_ir.py",
            "compiler/plan_emitter.py",
            "compiler/compiler_diagnostics.py",
            "driver/common/litenpu_plan_loader.c",
            "driver/include/internal/litenpu_plan_loader.h",
            "common.py",
            "tools/gen_contracts.py",
            "spec/capability_geometry.json",
        ):
            with self.subTest(included=rel):
                self.assertTrue(cl.is_phase4_v6_only_scan_target(rel), rel)
        for rel in (
            "test/test_probe.py",
            "test/c_fixtures/negative_headers.c",
            "test/README.md",
            "doc/history.md",
            "docs/guide.md",
            "README.md",
            "AGENTS.md",
            "build/generated.py",
            "tools/check_layers.py",
            "tools/architecture_baseline.json",
        ):
            with self.subTest(excluded=rel):
                self.assertFalse(cl.is_phase4_v6_only_scan_target(rel), rel)

        version_cases = (
            (
                "driver/probe.h",
                "#define LITENPU_PKG_ABI_VERSION_MIN 4u\n",
                "LITENPU_PKG_ABI_VERSION_MIN",
            ),
            (
                "driver/probe.h",
                "#define LITENPU_PKG_ABI_VERSION_MIN_SUPPORTED 4u\n",
                "LITENPU_PKG_ABI_VERSION_MIN_SUPPORTED",
            ),
            (
                "compiler/probe.py",
                "MIN_VERSION = PKG_ABI_VERSION_MIN\n",
                "PKG_ABI_VERSION_MIN",
            ),
            (
                "tools/probe.py",
                'KEY = "pkg_abi_version_min"\n',
                "pkg_abi_version_min",
            ),
            (
                "spec/capability_geometry.json",
                '{"abi": {"pkg_abi_version_min": 4}}\n',
                "pkg_abi_version_min",
            ),
        )
        for rel, source, expected_symbol in version_cases:
            with self.subTest(version_case=expected_symbol, rel=rel):
                hits = cl.scan_phase4_v6_only_references(rel, source)
                self.assertTrue(hits, source)
                self.assertTrue(
                    all(v.rule == cl.RULE_LEGACY_PKG_ABI_VERSION_MIN for v in hits),
                    hits,
                )
                self.assertIn(expected_symbol, {v.symbol for v in hits})
                self._assert_deterministic(hits)

        py_v5_tokens = (
            "PackageHeader",
            "serialize_package",
            "package_trailer_layout",
            "package_expected_bytes",
            "package_trailer_offset",
            "pack_package_io_bindings",
            "unpack_package_io_bindings",
        )
        for token in py_v5_tokens:
            for source in (
                f"{token} = None\n",
                f'VALUE = "{token}"\n',
                f"from litenpu.compiler import {token}\n",
            ):
                with self.subTest(py_v5=token, source=source.strip()):
                    hits = cl.scan_phase4_v6_only_references(
                        "compiler/probe.py", source
                    )
                    self.assertTrue(hits, source)
                    self.assertTrue(
                        all(
                            v.rule == cl.RULE_LEGACY_V5_PACKAGE_SURFACE for v in hits
                        ),
                        hits,
                    )
                    self.assertIn(token, {v.symbol for v in hits})
                    self._assert_deterministic(hits)

        c_v5_tokens = (
            "litenpu_pkg_layout64",
            "litenpu_pkg_header_t",
            "litenpu_layer_desc_t",
            "litenpu_pkg_io_binding_t",
            "LITENPU_PKG_HEADER_BYTES",
            "LITENPU_LAYER_DESC_BYTES",
            "LITENPU_PKG_IO_BINDING_BYTES",
        )
        for token in c_v5_tokens:
            for rel in ("driver/probe.c", "driver/probe.h", "software/probe.h"):
                source = (
                    f"#define {token} 1u\n"
                    if token.isupper()
                    else f"{token} legacy_value;\n"
                )
                with self.subTest(c_v5=token, rel=rel):
                    hits = cl.scan_phase4_v6_only_references(rel, source)
                    self.assertTrue(hits, source)
                    self.assertTrue(
                        all(
                            v.rule == cl.RULE_LEGACY_V5_PACKAGE_SURFACE for v in hits
                        ),
                        hits,
                    )
                    self.assertIn(token, {v.symbol for v in hits})
                    self._assert_deterministic(hits)

        benign_cases = (
            ("compiler/probe.py", "LayerDesc = object()\n"),
            (
                "compiler/probe.py",
                '"""Legacy PackageHeader removed; LITENPU_PKG_ABI_VERSION_MIN gone."""\n'
                "VALUE = 1\n",
            ),
            (
                "compiler/probe.py",
                "# PackageHeader serialize_package pkg_abi_version_min\n"
                "VALUE = 1\n",
            ),
            (
                "driver/probe.c",
                "/* PackageHeader litenpu_pkg_layout64 */\n"
                "int ok(void) { return 0; }\n",
            ),
            (
                "driver/probe.h",
                "// LITENPU_PKG_HEADER_BYTES removed\n#define OK 1\n",
            ),
            (
                "driver/probe.c",
                'const char *msg = "serialize_package removed";\n',
            ),
            (
                "tools/probe.py",
                "# pkg_abi_version_min removed\nVALUE = 1\n",
            ),
            (
                "driver/include/internal/litenpu_package.h",
                "typedef struct litenpu_legacy_layer_desc litenpu_layer_desc_t;\n",
            ),
        )
        for rel, source in benign_cases:
            with self.subTest(benign=rel, source=source.strip()):
                self.assertEqual(
                    cl.scan_phase4_v6_only_references(rel, source), []
                )

        real_def_hits = cl.scan_phase4_v6_only_references(
            "driver/probe.c",
            "typedef struct { int x; } litenpu_layer_desc_t;\n",
        )
        self.assertIn(
            (cl.RULE_LEGACY_V5_PACKAGE_SURFACE, "litenpu_layer_desc_t"),
            {(v.rule, v.symbol) for v in real_def_hits},
        )
        use_hits = cl.scan_phase4_v6_only_references(
            "driver/probe.c",
            "const litenpu_layer_desc_t *layer = 0;\n",
        )
        self.assertIn(
            (cl.RULE_LEGACY_V5_PACKAGE_SURFACE, "litenpu_layer_desc_t"),
            {(v.rule, v.symbol) for v in use_hits},
        )

        banned_text = (
            "PackageHeader serialize_package LITENPU_PKG_ABI_VERSION_MIN "
            "litenpu_pkg_layout64\n"
        )
        excluded_paths = (
            "test/test_probe.py",
            "test/c_fixtures/negative_headers.c",
            "doc/history.md",
            "docs/guide.md",
            "README.md",
            "AGENTS.md",
            "build/generated.py",
        )
        for rel in excluded_paths:
            with self.subTest(excluded_content=rel):
                self.assertEqual(
                    cl.scan_phase4_v6_only_references(rel, banned_text), []
                )

        for rel in (
            "compiler/emulator.py",
            "driver/include/internal/litenpu_package.h",
            "common.py",
            "tools/gen_contracts.py",
        ):
            with self.subTest(real_repo_clean=rel):
                self.assertEqual(
                    cl.scan_phase4_v6_only_references(rel, _read_repo(rel)),
                    [],
                    rel,
                )

        files = {
            "compiler/serialize_probe.py": "PackageHeader = None\n",
            "compiler/emulator.py": (
                "from litenpu.compiler import plan_schema\n"
                "from litenpu.common import requantize_int32\n"
            ),
            "compiler/abi_probe.py": "MIN = PKG_ABI_VERSION_MIN\n",
            "driver/common/litenpu_plan_loader.c": (
                '#include "compiler/lowering.h"\n'
                "int probe(void) { return compute_stride(1, 2); }\n"
            ),
            "driver/v5_probe.c": "litenpu_pkg_header_t h;\n",
            "software/v5_probe.h": "#define LITENPU_PKG_HEADER_BYTES 64u\n",
            "spec/capability_geometry.json": (
                '{"abi": {"pkg_abi_version_min": 4}}\n'
            ),
            "test/c_fixtures/negative_headers.c": (
                "litenpu_pkg_header_t h; PackageHeader; "
                "LITENPU_PKG_ABI_VERSION_MIN\n"
            ),
            "doc/history.md": (
                "PackageHeader LITENPU_PKG_ABI_VERSION_MIN\n"
            ),
            "docs/guide.md": "PackageHeader serialize_package\n",
            "build/generated.py": "PackageHeader = None\n",
        }
        with _synthetic_tree(files) as root:
            result = cl.check_repo(
                root, baseline={"exceptions": []}, use_git=False
            )
        phase4_findings = [
            v for v in result.non_baselined if v.rule in _NEW_PHASE4_RULES
        ]
        self.assertEqual(
            {v.rule for v in phase4_findings}, set(_NEW_PHASE4_RULES)
        )
        flagged_paths = {v.path for v in phase4_findings}
        expected_flagged = {
            "compiler/serialize_probe.py",
            "compiler/emulator.py",
            "compiler/abi_probe.py",
            "driver/common/litenpu_plan_loader.c",
            "driver/v5_probe.c",
            "software/v5_probe.h",
            "spec/capability_geometry.json",
        }
        self.assertEqual(flagged_paths, expected_flagged)
        for excluded in (
            "test/c_fixtures/negative_headers.c",
            "doc/history.md",
            "docs/guide.md",
            "build/generated.py",
        ):
            self.assertNotIn(excluded, flagged_paths)

    def test_14_phase4_loader_no_layout_derivation_and_oracle_independence(self):
        for rel in sorted(cl.PHASE4_LOADER_NO_LAYOUT_DERIVATION_RELS):
            with self.subTest(loader=rel):
                self.assertEqual(
                    cl.scan_loader_no_layout_derivation(rel, _read_repo(rel)), []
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
        for rel in sorted(cl.PHASE4_LOADER_NO_LAYOUT_DERIVATION_RELS):
            with self.subTest(loader_probe=rel):
                hits = cl.scan_loader_no_layout_derivation(rel, probe)
                self.assertTrue(hits)
                self.assertTrue(
                    all(v.rule == cl.RULE_LOADER_LAYOUT_DERIVATION for v in hits),
                    hits,
                )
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
                self._assert_deterministic(hits)

        comment_probe = (
            "/* lp_layout_transpose compute_stride derive_layout */\n"
            'static const char *s = "lp_layout_copy_strided compute_stride";\n'
            "int ok(void) { return 0; }\n"
        )
        for rel in sorted(cl.PHASE4_LOADER_NO_LAYOUT_DERIVATION_RELS):
            with self.subTest(loader_comment=rel):
                self.assertEqual(
                    cl.scan_loader_no_layout_derivation(rel, comment_probe), []
                )
        for other in (
            *sorted(cl.PHASE3A_VALIDATOR_C_RELS),
            cl.PHASE3A_LAYOUT_C_REL,
            "compiler/passes/layout_normalize.py",
        ):
            with self.subTest(loader_scope_excluded=other):
                self.assertEqual(
                    cl.scan_loader_no_layout_derivation(other, probe), []
                )
        for validator_rel in sorted(cl.PHASE3A_VALIDATOR_C_RELS):
            validator_hits = cl.scan_validator_no_layout_derivation(
                validator_rel, probe
            )
            self.assertTrue(validator_hits)
            self.assertTrue(
                all(
                    v.rule == cl.RULE_VALIDATOR_LAYOUT_DERIVATION
                    for v in validator_hits
                ),
                validator_hits,
            )

        emulator_rel = cl.EMULATOR_REL
        emulator_math_rel = cl.EMULATOR_MATH_REL
        self.assertIn(emulator_rel, cl.ORACLE_MODULE_RELS)
        self.assertIn(emulator_math_rel, cl.ORACLE_MODULE_RELS)
        for rel in sorted(cl.ORACLE_MODULE_RELS):
            self.assertEqual(
                cl.scan_python_source(rel, _read_repo(rel)), [], rel
            )
        oracle_cases = (
            (
                "from litenpu.compiler import plan_schema\n",
                "litenpu.compiler.plan_schema",
            ),
            (
                "from litenpu.compiler import plan_emitter as pe\n",
                "litenpu.compiler.plan_emitter",
            ),
            (
                "from . import plan_ir\n",
                "litenpu.compiler.plan_ir",
            ),
            (
                "import litenpu.compiler.layout_normalize\n",
                "litenpu.compiler.layout_normalize",
            ),
            (
                "from litenpu.compiler.passes.pipeline import run_pipeline\n",
                "litenpu.compiler.passes.pipeline",
            ),
            (
                "from litenpu.compiler.packer import parse_package\n",
                "litenpu.compiler.packer",
            ),
            (
                "from litenpu.compiler.onnx_frontend.utils import eval_where_bytes\n",
                "litenpu.compiler.onnx_frontend.utils",
            ),
            (
                "import litenpu.compiler.onnx_frontend.utils\n",
                "litenpu.compiler.onnx_frontend.utils",
            ),
            (
                "import onnx\n",
                "onnx",
            ),
            (
                "from litenpu.driver import get_driver_dir\n",
                "litenpu.driver",
            ),
        )
        for rel in (emulator_rel, emulator_math_rel):
            for source, expected_symbol in oracle_cases:
                with self.subTest(oracle_rel=rel, oracle_source=source.strip()):
                    hits = cl.scan_python_source(rel, source)
                    oracle_hits = [
                        v for v in hits if v.rule == cl.RULE_ORACLE_INDEPENDENCE_IMPORT
                    ]
                    self.assertTrue(oracle_hits, hits)
                    self.assertIn(expected_symbol, {v.symbol for v in oracle_hits})
                    self.assertTrue(
                        all(v.path == rel for v in oracle_hits), hits
                    )
                    self._assert_deterministic(hits)

        shared_symbol_cases = (
            (
                "from litenpu.common import requantize_int32\n",
                "requantize_int32",
            ),
            (
                "from litenpu.common import align_up, prepack_io_bytes\n",
                "align_up",
            ),
            (
                "from litenpu.common import *\n",
                "*",
            ),
            (
                "import litenpu.common as common\nx = common.eval_w4_gemm_from_params\n",
                "eval_w4_gemm_from_params",
            ),
            (
                "from litenpu.compiler.onnx_frontend.utils import eval_where_bytes\n",
                "eval_where_bytes",
            ),
            (
                "MATHS = 'requantize_int32'\n",
                "requantize_int32",
            ),
        )
        for rel in (emulator_rel, emulator_math_rel):
            for source, expected_symbol in shared_symbol_cases:
                with self.subTest(shared_rel=rel, shared_source=source.strip()):
                    hits = cl.scan_python_source(rel, source)
                    shared_hits = [
                        v for v in hits
                        if v.rule == cl.RULE_ORACLE_SHARED_MATH_SYMBOL
                    ]
                    self.assertTrue(shared_hits, hits)
                    self.assertIn(expected_symbol, {v.symbol for v in shared_hits})
                    self.assertTrue(
                        all(v.path == rel for v in shared_hits), hits
                    )
                    self._assert_deterministic(hits)

        alias_shared_cases = (
            (
                "import litenpu.common as common\nx = common.compute_group_quant_params\n",
                "compute_group_quant_params",
            ),
            (
                "from litenpu import common\nx = common.compute_w4_per_channel_params\n",
                "compute_w4_per_channel_params",
            ),
            (
                "import litenpu\nx = litenpu.common.pack_spatial_window_5b\n",
                "pack_spatial_window_5b",
            ),
            (
                "from litenpu import common as c\nx = c.pack_addr_space_cfg\n",
                "pack_addr_space_cfg",
            ),
            (
                "from ..common import pack_spatial_window_5b\n",
                "pack_spatial_window_5b",
            ),
            (
                "from .. import common\nx = common.compute_group_quant_params\n",
                "compute_group_quant_params",
            ),
            (
                "import litenpu.common\nx = litenpu.common.compute_w4_per_channel_params\n",
                "compute_w4_per_channel_params",
            ),
            (
                "from litenpu import compute_group_quant_params\n",
                "compute_group_quant_params",
            ),
            (
                "import litenpu\nx = litenpu.align_up\n",
                "align_up",
            ),
            (
                "from litenpu import common\nx = common\n",
                "litenpu.common",
            ),
            (
                "from litenpu import common\ny = getattr(common, 'compute_group_quant_params')\n",
                "compute_group_quant_params",
            ),
        )
        for rel in (emulator_rel, emulator_math_rel):
            for source, expected_symbol in alias_shared_cases:
                with self.subTest(alias_rel=rel, alias_source=source.strip()):
                    hits = cl.scan_python_source(rel, source)
                    shared_hits = [
                        v for v in hits
                        if v.rule == cl.RULE_ORACLE_SHARED_MATH_SYMBOL
                    ]
                    self.assertTrue(shared_hits, hits)
                    self.assertTrue(
                        any(
                            expected_symbol in v.symbol or expected_symbol in v.message
                            for v in shared_hits
                        ),
                        hits,
                    )
                    self.assertTrue(
                        all(v.path == rel for v in shared_hits), hits
                    )
                    self._assert_deterministic(hits)

        for rel in (emulator_rel, emulator_math_rel):
            for source, expected_token in (
                (
                    "import litenpu.compiler.onnx_frontend as u\nx = u.some_attr\n",
                    "onnx_frontend",
                ),
                (
                    "from litenpu.compiler import onnx_frontend as u\nx = u.some_attr\n",
                    "onnx_frontend",
                ),
                (
                    "import litenpu.compiler.onnx_frontend as u\nx = u.eval_where_bytes\n",
                    "onnx_frontend",
                ),
            ):
                with self.subTest(forbidden_alias_rel=rel, forbidden_alias=source.strip()):
                    hits = cl.scan_python_source(rel, source)
                    oracle_hits = [
                        v for v in hits
                        if v.rule == cl.RULE_ORACLE_INDEPENDENCE_IMPORT
                    ]
                    self.assertTrue(oracle_hits, hits)
                    self.assertTrue(
                        any(
                            expected_token in v.symbol or expected_token in v.message
                            for v in oracle_hits
                        ),
                        hits,
                    )
                    self._assert_deterministic(hits)

        parent_alias_negative_cases = (
            (
                "import litenpu.compiler as c\nx = c.onnx_frontend\n",
                "onnx_frontend",
            ),
            (
                "import litenpu.compiler as c\nx = c.plan_builder\n",
                "plan_builder",
            ),
            (
                "import litenpu.compiler as c\nx = c.geometry\n",
                "geometry",
            ),
            (
                "import litenpu.compiler as c\nx = c.whatever\n",
                "whatever",
            ),
            (
                "import litenpu.compiler as c\nx = getattr(c, 'onnx_frontend')\n",
                "onnx_frontend",
            ),
            (
                "import litenpu.compiler as c\nx = getattr(c, 'em' + 'ulator_math')\n",
                "litenpu.compiler",
            ),
            (
                "import litenpu.compiler as c\nm = c.onnx_frontend.utils\nf = getattr(m, 'eval_' + 'where_bytes')\n",
                "onnx_frontend",
            ),
            (
                "from litenpu import compiler as c\nx = c.onnx_frontend\n",
                "onnx_frontend",
            ),
            (
                "from litenpu import compiler as c\nx = getattr(c, 'plan_builder')\n",
                "plan_builder",
            ),
            (
                "from .. import compiler as c\nx = c.onnx_frontend\n",
                "onnx_frontend",
            ),
            (
                "import litenpu.compiler as c\nx = c\n",
                "litenpu.compiler",
            ),
        )
        for rel in (emulator_rel, emulator_math_rel):
            for source, expected_token in parent_alias_negative_cases:
                with self.subTest(parent_alias_rel=rel, parent_alias_source=source.strip()):
                    hits = cl.scan_python_source(rel, source)
                    self.assertTrue(hits, source)
                    self.assertTrue(
                        any(
                            expected_token in v.symbol or expected_token in v.message
                            for v in hits
                        ),
                        hits,
                    )
                    self._assert_deterministic(hits)

        dynamic_exec_cases = (
            (
                'exec("from litenpu.common import requantize_int32")\n',
                "exec",
            ),
            (
                "eval(\"getattr(__import__('litenpu.common'), 'requantize_int32')\")\n",
                "eval",
            ),
            (
                'compile("1+1", "<s>", "eval")\n',
                "compile",
            ),
            (
                "m = __import__('litenpu.common')\nf = getattr(m, 'requant' + 'ize_int32')\n",
                "__import__",
            ),
            (
                "f = eval\nf('1')\n",
                "eval",
            ),
            (
                "import builtins\nx = builtins.eval('1')\n",
                "eval",
            ),
            (
                "import builtins as b\nx = b.exec('1')\n",
                "exec",
            ),
            (
                "import importlib\nm = importlib.import_module('litenpu.common')\n",
                "import_module",
            ),
            (
                "import importlib as il\nm = il.import_module('litenpu.common')\n",
                "import_module",
            ),
            (
                "from importlib import import_module\nm = import_module('litenpu.common')\n",
                "import_module",
            ),
            (
                "__builtins__['eval']('1')\n",
                "__builtins__",
            ),
        )
        for rel in (emulator_rel, emulator_math_rel):
            for source, expected_token in dynamic_exec_cases:
                with self.subTest(dynamic_exec_rel=rel, dynamic_exec_source=source.strip()):
                    hits = cl.scan_python_source(rel, source)
                    self.assertTrue(hits, source)
                    self.assertTrue(
                        any(
                            expected_token in v.symbol or expected_token in v.message
                            for v in hits
                        ),
                        hits,
                    )
                    self._assert_deterministic(hits)

        for rel in (emulator_rel, emulator_math_rel):
            for source in (
                "import numpy as np\n",
                "from litenpu.common import DType, HWFeature, HardwareConfig, LayerFlags, OpType, ChannelEpilogue\n",
                "from litenpu.common import LITENPU_ALIGN_BYTES, LOWBIT_GROUP_SIZES, PAD_MODE_EDGE\n",
                "from litenpu.compiler.emulator_math import align_up, requantize_int32\n",
                "import litenpu.common as common\nx = common.IO_DIR_INPUT\ny = common.DType\nz = common.DType.INT8\n",
                "from litenpu import common as c\nx = c.LITENPU_ALIGN_BYTES\n",
                "from litenpu import common\nx = common.IO_DIR_INPUT\n",
                "import litenpu\nx = litenpu.common.LOWBIT_GROUP_SIZES\n",
                "from litenpu import DType\nx = DType.INT8\n",
                "from ..common import DType, LITENPU_ALIGN_BYTES\nx = DType\n",
                "import litenpu.compiler as c\nx = c.emulator_math\n",
                "import litenpu.compiler as c\nx = c.emulator_math.align_up\n",
                "from litenpu import compiler as c\nx = c.emulator_math\n",
                "from litenpu import compiler as c\nx = c.emulator_math.align_up\n",
                "from litenpu.compiler import emulator_math as em\nx = em.align_up\n",
                "from .. import compiler as c\nx = c.emulator_math.align_up\n",
                "from . import emulator_math as em\nx = em.align_up\n",
                "import litenpu\nx = litenpu.compiler.emulator_math.align_up\n",
                "import dataclasses, struct, zlib, math\n",
            ):
                with self.subTest(oracle_rel=rel, oracle_benign=source.strip()):
                    self.assertEqual(
                        cl.scan_python_source(rel, source), []
                    )
        self.assertEqual(
            cl.scan_python_source(
                "compiler/packer.py",
                "from litenpu.compiler import plan_schema\n",
            ),
            [],
        )
        for target in (
            "from litenpu.soc import add_litenpu\n",
            "from litenpu.frontend import TensorDMA\n",
        ):
            with self.subTest(compiler_runtime=target.strip()):
                hits = cl.scan_python_source("compiler/bad.py", target)
                self.assertTrue(
                    any(v.rule == cl.RULE_COMPILER_RUNTIME_IMPORT for v in hits),
                    hits,
                )
        for malformed in ("", "def broken(:\n"):
            self.assertEqual(
                cl.scan_loader_no_layout_derivation(
                    cl.PHASE4_LOADER_C_REL, malformed
                ),
                [],
            )
            self.assertEqual(
                cl.scan_phase4_v6_only_references(
                    "compiler/probe.py", malformed
                ),
                [],
            )

    def test_17_violation_sort_key_total_order_and_hashseed_independence(self):
        # sort_key must include every distinguishing field (including message) so
        # findings sharing (path, line, rule, symbol) with different messages order
        # deterministically regardless of PYTHONHASHSEED.
        v_a = cl.Violation(
            rule=cl.RULE_ORACLE_SHARED_MATH_SYMBOL,
            path="compiler/emulator.py",
            line=2,
            symbol="demo_symbol",
            message="message z",
        )
        v_b = cl.Violation(
            rule=cl.RULE_ORACLE_SHARED_MATH_SYMBOL,
            path="compiler/emulator.py",
            line=2,
            symbol="demo_symbol",
            message="message a",
        )
        self.assertNotEqual(v_a.sort_key(), v_b.sort_key())
        self.assertEqual(
            sorted([v_a, v_b], key=lambda v: v.sort_key()),
            [v_b, v_a],
        )

        # Trigger case: getattr on common alias with a forbidden literal must emit
        # exactly one deterministic finding (no overlapping constant duplicate) and
        # identical serialized ordering across fresh interpreter hash seeds.
        probe = "\n".join([
            "import json",
            "from tools import check_layers as cl",
            "src = \"from litenpu import common\\ny = getattr(common, 'compute_group_quant_params')\\n\"",
            "hits = cl.scan_python_source('compiler/emulator.py', src)",
            "print(json.dumps([",
            "    {'rule': v.rule, 'path': v.path, 'line': v.line, 'symbol': v.symbol, 'message': v.message}",
            "    for v in hits",
            "]))",
        ])
        observed: list[str] = []
        for seed in ("0", "1", "23", "47", "random"):
            env = dict(os.environ, PYTHONHASHSEED=seed)
            proc = subprocess.run(
                [sys.executable, "-c", probe],
                cwd=str(_REPO_ROOT),
                capture_output=True,
                text=True,
                env=env,
                check=False,
            )
            self.assertEqual(
                proc.returncode,
                0,
                f"PYTHONHASHSEED={seed} probe failed:\n{proc.stderr}",
            )
            observed.append(proc.stdout.strip())
            payload = json.loads(proc.stdout)
            shared = [
                v for v in payload
                if v["rule"] == cl.RULE_ORACLE_SHARED_MATH_SYMBOL
            ]
            self.assertEqual(len(shared), 1, payload)
            self.assertEqual(shared[0]["symbol"], "compute_group_quant_params")
        self.assertEqual(len(set(observed)), 1, observed)

    def test_15_compiler_passes_plan_modules_and_layout_prefix_default_scan(self):
        default_scan_paths = (
            "compiler/passes/new_pass.py",
            "compiler/passes/nested/new_pass.py",
            "compiler/plan_future.py",
            "compiler/_plan_future.py",
            "compiler/layout_future.py",
        )
        for rel in default_scan_paths:
            with self.subTest(default_scan=rel):
                self.assertTrue(cl.is_phase3a_source_scan_target(rel))
                self.assertTrue(cl.is_phase3a_approved_layout_plan_module(rel))

        py_dynamic_probe = (
            "def register_hook():\n"
            "    pass\n"
            "value = eval('1')\n"
        )
        for rel in (*default_scan_paths, "compiler/passes/layout_normalize.py"):
            with self.subTest(dynamic=rel):
                hits = cl.scan_phase3a_dynamic_dispatch(rel, py_dynamic_probe)
                self.assertTrue(hits, rel)
                self.assertTrue(
                    all(
                        v.rule == cl.RULE_PHASE3A_DYNAMIC_HOOK_DISPATCH
                        for v in hits
                    ),
                    hits,
                )
                self._assert_deterministic(hits)
        self.assertEqual(
            cl.scan_phase3a_dynamic_dispatch(
                "compiler/passes/new_pass.py",
                "def ok(x):\n    return x\n",
            ),
            [],
        )
        self.assertTrue(
            cl.is_phase3a_approved_layout_plan_module(
                "compiler/layout_normalize.py"
            )
        )
        self.assertFalse(
            cl.is_phase3a_approved_layout_plan_module("compiler/lowering.py")
        )

        # Legacy hardware template markers are scanned for default pass/plan/layout modules.
        for rel in default_scan_paths:
            with self.subTest(marker=rel):
                hits = cl.scan_legacy_hardware_template_markers(
                    rel, "LPT1 = 0x3154504C\n"
                )
                self.assertTrue(hits, rel)
                self.assertTrue(
                    all(
                        v.rule == cl.RULE_LEGACY_HARDWARE_TEMPLATE_MARKER
                        for v in hits
                    ),
                    hits,
                )

        # Layout-helper ownership matches layout-like function prefixes and rejects
        # unapproved layout-like module paths without an allowlist entry.
        layout_cases = (
            (
                "compiler/passes/new_pass.py",
                "def layout_future_helper():\n    return None\n",
                {"layout_future_helper"},
            ),
            (
                "compiler/passes/new_pass.py",
                "def _layout_future_helper():\n    return None\n",
                {"_layout_future_helper"},
            ),
            (
                "compiler/passes/new_pass.py",
                "def normalize_layout_future():\n    return None\n",
                {"normalize_layout_future"},
            ),
            (
                "compiler/layout_future.py",
                "def helper():\n    return None\n",
                {"layout_future.py"},
            ),
            (
                "compiler/lp_layout_future.py",
                "def helper():\n    return None\n",
                {"lp_layout_future.py"},
            ),
            (
                _LP_LAYOUT_EXTRA_C_REL,
                "int helper(void);\n",
                {"lp_layout_extra.c"},
            ),
            (
                _LAYOUT_EXTRA_H_REL,
                "int helper(void);\n",
                {"litenpu_layout_extra.h"},
            ),
            (
                _STRIDE_PROBE_C_REL,
                "int lp_stride_probe(void)\n{\n    return 0;\n}\n",
                {"lp_stride_probe"},
            ),
        )
        for rel, source, expected_symbols in layout_cases:
            with self.subTest(layout_prefix=rel, source=source.strip()):
                hits = cl.scan_layout_primitive_ownership(rel, source)
                self.assertTrue(hits, rel)
                self.assertTrue(
                    all(
                        v.rule == cl.RULE_LAYOUT_PRIMITIVE_OWNERSHIP
                        for v in hits
                    ),
                    hits,
                )
                self.assertTrue(
                    expected_symbols.issubset({v.symbol for v in hits}),
                    (expected_symbols, hits),
                )
                self._assert_deterministic(hits)

        self.assertEqual(
            cl.scan_layout_primitive_ownership(
                "compiler/layout_normalize.py",
                "def layout_normalize_full():\n    return None\n",
            ),
            [],
        )
        self.assertEqual(
            cl.scan_layout_primitive_ownership(
                "compiler/passes/layout_normalize.py",
                "def validate_layout_prepare():\n    return None\n",
            ),
            [],
        )

        files = {
            "compiler/passes/new_pass.py": (
                "LPT1 = 0x3154504C\n"
                "def register_hook():\n    pass\n"
            ),
            "compiler/plan_future.py": (
                "def layout_future_helper():\n    return eval('1')\n"
            ),
            "compiler/layout_future.py": "def helper():\n    return None\n",
            "compiler/passes/nested/new_pass.py": (
                "def normalize_layout_future():\n    return None\n"
            ),
            "compiler/layout_normalize.py": (
                "def layout_normalize_full():\n    return None\n"
            ),
            _LP_LAYOUT_EXTRA_C_REL: "int helper(void);\n",
            _LAYOUT_EXTRA_H_REL: "int helper(void);\n",
            _STRIDE_PROBE_C_REL: (
                "int lp_stride_probe(void)\n{\n    return 0;\n}\n"
            ),
        }
        with _synthetic_tree(files) as root:
            result = cl.check_repo(
                root, baseline={"exceptions": []}, use_git=False
            )
        by_rule: dict[str, set[str]] = {}
        for v in result.non_baselined:
            by_rule.setdefault(v.rule, set()).add(v.path)
        self.assertEqual(
            by_rule.get(cl.RULE_LEGACY_HARDWARE_TEMPLATE_MARKER),
            {"compiler/passes/new_pass.py"},
        )
        self.assertEqual(
            by_rule.get(cl.RULE_PHASE3A_DYNAMIC_HOOK_DISPATCH),
            {"compiler/passes/new_pass.py", "compiler/plan_future.py"},
        )
        self.assertEqual(
            by_rule.get(cl.RULE_LAYOUT_PRIMITIVE_OWNERSHIP),
            {
                "compiler/plan_future.py",
                "compiler/layout_future.py",
                "compiler/passes/nested/new_pass.py",
                _LP_LAYOUT_EXTRA_C_REL,
                _LAYOUT_EXTRA_H_REL,
                _STRIDE_PROBE_C_REL,
            },
        )
        self.assertNotIn(
            "compiler/layout_normalize.py",
            {v.path for v in result.non_baselined},
        )

    def test_16_cpu_fallback_freeze_rules_and_synthetic_negatives(self):
        rels = cl.CPU_FALLBACK_FROZEN_FILES
        self.assertEqual(len(rels), 4)
        self.assertTrue(rels[0].endswith("litenpu_cpu_fallback.c"))
        self.assertTrue(rels[1].endswith("litenpu_cpu_fallback_ops.c"))
        self.assertTrue(rels[2].endswith("litenpu_cpu_step.c"))
        self.assertTrue(rels[3].endswith("litenpu_cpu_step_helpers.c"))
        self.assertEqual(len(cl.CPU_FALLBACK_FROZEN_CF_EXEC_CASES), 30)
        self.assertEqual(
            len(cl.CPU_FALLBACK_FROZEN_CS_BUILD_DESC_CASES), 27
        )
        self.assertEqual(
            len(cl.CPU_FALLBACK_FROZEN_CS_BUILD_DESC_OP_COUNTS), 30
        )
        self.assertEqual(sum(
            cl.CPU_FALLBACK_FROZEN_CS_BUILD_DESC_OP_COUNTS.values()
        ), 52)
        self.assertEqual(
            len(cl.CPU_FALLBACK_FROZEN_CS_VALIDATE_CASES), 28
        )
        self.assertEqual(
            len(cl.CPU_FALLBACK_FROZEN_CS_VALIDATE_OP_COUNTS), 28
        )
        self.assertEqual(sum(
            cl.CPU_FALLBACK_FROZEN_CS_VALIDATE_OP_COUNTS.values()
        ), 34)
        for rel in rels:
            self.assertTrue(cl.is_cpu_fallback_freeze_scan_target(rel))
            self.assertEqual(
                cl.scan_cpu_fallback_freeze(rel, _read_repo(rel)), [], rel
            )
        for rel in (
            "driver/common/" + "litenpu_cpu_fallback_extra.c",
            "driver/backends/" + "litenpu_cpu_step_extra.c",
            "driver/kernel/core/" + "litenpu_cpu_fallback_probe.c",
        ):
            self.assertTrue(cl.is_cpu_fallback_freeze_scan_target(rel), rel)
        for rel in (
            "driver/common/" + "litenpu_cpu_fallback_ops.h",
            "driver/common/" + "litenpu_cpu_step.h",
            "driver/common/" + "litenpu_cpu_step_helpers.h",
            "test/" + "test_cpu_fallback_probe.c",
            "demo/" + "litenpu_cpu_step_demo.c",
            "build/" + "litenpu_cpu_step_generated.c",
        ):
            self.assertFalse(cl.is_cpu_fallback_freeze_scan_target(rel), rel)

        fallback_rel = rels[0]
        step_rel = rels[2]
        fallback_src = _read_repo(fallback_rel)
        step_src = _read_repo(step_rel)

        # (a) Adding a new LITENPU_OP_* case to cf_exec_op_with_layout fails;
        # duplicates fail; an explicit whitelist update is the only way through.
        switch_tail = (
            "    default:\n"
            "        return LITENPU_ERR_UNSUPPORTED_OP;\n"
            "    }\n"
            "}"
        )
        self.assertEqual(fallback_src.count(switch_tail), 1)
        new_case_src = fallback_src.replace(
            switch_tail,
            "    case LITENPU_OP_QUANTIZE_INPUT:\n"
            "        return LITENPU_OK;\n"
            + switch_tail,
        )
        new_case_hits = cl.scan_cpu_fallback_freeze(
            fallback_rel, new_case_src
        )
        self.assertEqual(
            {v.rule for v in new_case_hits},
            {cl.RULE_CPU_FALLBACK_OP_CASE_SET},
        )
        self.assertEqual(
            {v.symbol for v in new_case_hits},
            {"LITENPU_OP_QUANTIZE_INPUT"},
        )
        self._assert_deterministic(new_case_hits)
        duplicate_case_src = fallback_src.replace(
            switch_tail,
            "    case LITENPU_OP_GEMM:\n"
            "        return LITENPU_OK;\n"
            + switch_tail,
        )
        duplicate_case_hits = cl.scan_cpu_fallback_freeze(
            fallback_rel, duplicate_case_src
        )
        self.assertTrue(
            any(
                v.rule == cl.RULE_CPU_FALLBACK_OP_CASE_SET
                and v.symbol == "LITENPU_OP_GEMM"
                and "duplicate" in v.message
                for v in duplicate_case_hits
            ),
            duplicate_case_hits,
        )
        with mock.patch.object(
            cl,
            "CPU_FALLBACK_FROZEN_CF_EXEC_CASES",
            (*cl.CPU_FALLBACK_FROZEN_CF_EXEC_CASES,
             "LITENPU_OP_QUANTIZE_INPUT"),
        ):
            self.assertEqual(
                cl.scan_cpu_fallback_freeze(fallback_rel, new_case_src), []
            )

        # (b) Adding a new op branch to cs_build_desc_impl or cs_validate_operands
        # fails, as does adding an extra branch reference to an existing op token.
        build_anchor = (
            "    case LITENPU_OP_PRELU:\n"
            "        out_desc->prelu_slopes_q16 = "
            "(const int32_t *)w_ptr;\n"
            "        break;"
        )
        self.assertEqual(step_src.count(build_anchor), 1)
        new_build_branch_src = step_src.replace(
            build_anchor,
            "    case LITENPU_OP_FLATTEN_RESHAPE:\n"
            "        break;\n"
            + build_anchor,
        )
        build_hits = cl.scan_cpu_fallback_freeze(
            step_rel, new_build_branch_src
        )
        self.assertEqual(
            {v.rule for v in build_hits},
            {cl.RULE_CPU_FALLBACK_OP_BRANCH_SET},
        )
        self.assertEqual(
            {v.symbol for v in build_hits}, {"LITENPU_OP_FLATTEN_RESHAPE"}
        )
        self._assert_deterministic(build_hits)

        validate_anchor = "    case LITENPU_OP_PAD: {\n"
        self.assertEqual(step_src.count(validate_anchor), 1)
        new_validate_branch_src = step_src.replace(
            validate_anchor,
            "    case LITENPU_OP_SLICE:\n"
            "        return LITENPU_OK;\n"
            + validate_anchor,
        )
        validate_hits = cl.scan_cpu_fallback_freeze(
            step_rel, new_validate_branch_src
        )
        self.assertEqual(
            {v.rule for v in validate_hits},
            {cl.RULE_CPU_FALLBACK_OP_BRANCH_SET},
        )
        self.assertEqual(
            {v.symbol for v in validate_hits}, {"LITENPU_OP_SLICE"}
        )
        self._assert_deterministic(validate_hits)

        nop_branch = (
            "    if (rec->op_type == (uint8_t)LITENPU_OP_NOP) {\n"
            "        return LITENPU_OK;\n"
            "    }"
        )
        self.assertGreaterEqual(step_src.count(nop_branch), 1)
        extra_branch_src = step_src.replace(
            nop_branch,
            "    if (rec->op_type == (uint8_t)LITENPU_OP_NOP ||\n"
            "        rec->op_type == (uint8_t)LITENPU_OP_GEMM) {\n"
            "        return LITENPU_OK;\n"
            "    }",
            1,
        )
        extra_branch_hits = cl.scan_cpu_fallback_freeze(
            step_rel, extra_branch_src
        )
        self.assertTrue(
            any(
                v.rule == cl.RULE_CPU_FALLBACK_OP_BRANCH_SET
                and v.symbol == "LITENPU_OP_GEMM"
                and "extra" in v.message
                for v in extra_branch_hits
            ),
            extra_branch_hits,
        )

        # (c) A new litenpu_cpu_fallback*.c / litenpu_cpu_step*.c file under
        # driver/ fails the frozen file-set rule (real check_repo scan).
        new_file_rel = "driver/common/" + "litenpu_cpu_fallback_extra.c"
        with _synthetic_tree({
            new_file_rel: "int cf_exec_extra(void) { return 0; }\n",
        }) as root:
            result = cl.check_repo(
                root, baseline={"exceptions": []}, use_git=False
            )
        file_set_hits = [
            v for v in result.non_baselined
            if v.rule == cl.RULE_CPU_FALLBACK_FILE_SET
        ]
        self.assertTrue(file_set_hits)
        self.assertEqual({v.path for v in file_set_hits}, {new_file_rel})
        self.assertEqual(
            {v.symbol for v in file_set_hits},
            {"litenpu_cpu_fallback_extra.c"},
        )
        direct_new_file_hits = cl.scan_cpu_fallback_freeze(
            "driver/backends/" + "litenpu_cpu_step_extra.c",
            "int extra(void) { return 0; }\n",
        )
        self.assertEqual(
            {v.rule for v in direct_new_file_hits},
            {cl.RULE_CPU_FALLBACK_FILE_SET},
        )
        self._assert_deterministic(direct_new_file_hits)

        # (d) New exported symbols and new static handlers fail the frozen
        # per-file function/export whitelist.
        new_export_src = fallback_src + (
            "\nint cf_exec_synthetic_new_op("
            "const litenpu_cpu_op_desc_t *op)\n"
            "{\n"
            "    return op == 0 ? 0 : 0;\n"
            "}\n"
        )
        export_hits = cl.scan_cpu_fallback_freeze(
            fallback_rel, new_export_src
        )
        self.assertEqual(
            {v.rule for v in export_hits},
            {cl.RULE_CPU_FALLBACK_SYMBOL_SET},
        )
        self.assertEqual(
            {v.symbol for v in export_hits}, {"cf_exec_synthetic_new_op"}
        )
        self.assertTrue(
            any("exported" in v.message for v in export_hits), export_hits
        )
        new_static_src = step_src + (
            "\nstatic int cs_synthetic_handler(void)\n"
            "{\n"
            "    return 0;\n"
            "}\n"
        )
        static_hits = cl.scan_cpu_fallback_freeze(step_rel, new_static_src)
        self.assertEqual(
            {v.rule for v in static_hits},
            {cl.RULE_CPU_FALLBACK_SYMBOL_SET},
        )
        self.assertEqual(
            {v.symbol for v in static_hits}, {"cs_synthetic_handler"}
        )
        self.assertTrue(
            any("static" in v.message for v in static_hits), static_hits
        )
        self._assert_deterministic(static_hits)


if __name__ == "__main__":
    unittest.main()
