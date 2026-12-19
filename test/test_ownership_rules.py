#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Synthetic positive/negative tests for ownership guards and `ownership_metrics.py`."""

from __future__ import annotations

import contextlib
import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import textwrap
import unittest

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tools import check_layers as cl


_TMP_ROOT = (
    _REPO_ROOT / "build" / "refactor" / "swstack2" / "P5" / "S4" / "partB"
    / "ownership_tests"
)
_ENTRY_CONTEXT_REL = "driver/common/" + "litenpu_context.c"
_ENTRY_SESSION_REL = "driver/common/" + "litenpu_session.c"


@contextlib.contextmanager
def _synthetic_tree(files: dict[str, str]):
    _TMP_ROOT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(_TMP_ROOT), prefix="case_") as tmp:
        root = Path(tmp)
        for rel, text in files.items():
            path = root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        yield root


def _codespan(files: dict[str, str]) -> str:
    return "\n".join(files)


def _run_metrics(args: list[str], cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(cl.REPO_ROOT / "tools" / "ownership_metrics.py"), *args],
        cwd=str(cwd or cl.REPO_ROOT),
        text=True,
        capture_output=True,
        check=False,
    )


def _single_error_clean_files() -> dict[str, str]:
    return {
        "driver/include/internal/litenpu_exec_error_internal.h": textwrap.dedent(
            """
            struct litenpu_exec_error_state {
                char last_error[128];
                char ctx_last_error[256];
                uint32_t err_spin;
            };
            """
        ),
        "driver/include/internal/litenpu_runtime.h": textwrap.dedent(
            """
            const lp_load_diag_t *litenpu_rt_model_get_diag(
                const litenpu_rt_model_t *rt);
            const lp_load_diag_t *litenpu_rt_workspace_get_diag(
                const litenpu_rt_workspace_t *ws);
            typedef struct litenpu_rt_model {
                lp_load_diag_t load_diag;
            } litenpu_rt_model_t;
            typedef struct litenpu_rt_workspace {
                lp_load_diag_t diag;
            } litenpu_rt_workspace_t;
            typedef struct litenpu_rt_workspace_cfg {
                lp_load_diag_t *diag_out;
            } litenpu_rt_workspace_cfg_t;
            """
        ),
        "driver/common/litenpu_exec_error.c": textwrap.dedent(
            """
            #include "litenpu_types.h"
            void litenpu_exec_error_load_diag_convert(
                litenpu_load_diag_t       *out,
                const lp_load_diag_t      *in,
                int32_t                    rc,
                litenpu_load_diag_cause_t  cause)
            {
                if (out == NULL) {
                    return;
                }
                litenpu_load_diag_init(out);
                out->code = rc;
                if (in != NULL) {
                    out->section_id = in->section_id;
                    out->expected = in->expected;
                    out->actual = in->actual;
                }
                out->cause = cause;
            }
            """
        ),
        "driver/common/litenpu_model.c": textwrap.dedent(
            """
            int litenpu_model_get_load_diag(
                const void *model,
                litenpu_load_diag_t *diag_out)
            {
                litenpu_exec_error_load_diag_convert(diag_out, NULL, 0, 0);
                return 0;
            }
            """
        ),
        "driver/common/litenpu_context.c": textwrap.dedent(
            """
            int litenpu_model_create_context_ex(
                const void *model,
                litenpu_load_diag_t *diag_out)
            {
                litenpu_load_diag_t local_tmp;
                litenpu_drv_memzero(&local_tmp, sizeof(local_tmp));
                (void)local_tmp;
                litenpu_exec_error_load_diag_convert(diag_out, NULL, 0, 0);
                return 0;
            }
            """
        ),
    }


class TestOwnershipManifestAndFields(unittest.TestCase):
    def test_00_manifest_completeness_and_required_shapes(self):
        failures = cl.ownership_manifest_completeness_failures(cl.REPO_ROOT)
        self.assertEqual(failures, [], "\n".join(failures))
        manifest = cl.OWNERSHIP_MANIFEST
        owner_groups = manifest["owner_groups"]
        for group in (
            "entry", "core", "exec_io", "exec_shape_cache", "exec_async",
            "exec_error", "model_api", "runner", "runtime", "scheduler",
            "executor", "validator_main",
        ):
            self.assertIn(group, owner_groups)
            self.assertTrue(owner_groups[group], group)
        for rel in (_ENTRY_CONTEXT_REL, _ENTRY_SESSION_REL):
            self.assertIn(rel, owner_groups["entry"])
        for rel in cl.CORE_OWNER_FILES:
            self.assertTrue(any(rel in files for files in owner_groups.values()), rel)
        structs = manifest["private_structs"]
        for key in (
            "litenpu_rt_workspace_t", "litenpu_rt_model_t",
            "litenpu_rt_sync_state_t", "litenpu_runner_t",
            "litenpu_model", "litenpu_sched_job_slot_t",
            "litenpu_exec_core_t", "litenpu_exec_io_state_t",
            "litenpu_exec_shape_cache_state_t", "litenpu_exec_async_state_t",
            "litenpu_exec_error_state_t",
        ):
            self.assertIn(key, structs)
            spec = structs[key]
            self.assertTrue(spec["fields"], key)
            self.assertTrue(set(spec["readonly_fields"]).issubset(spec["fields"]), key)
            self.assertTrue(spec["owner_group"])
        owner_groups = manifest["owner_groups"]
        file_seen: dict[str, str] = {}
        for group, files in owner_groups.items():
            for rel in files:
                self.assertNotIn(rel, file_seen, f"{rel} duplicated across owner groups")
                file_seen[rel] = group
        self.assertNotIn("plan_validator", owner_groups)
        expected_validator_map = {
            "driver/common/litenpu_plan_validator.c": "validator_main",
            "driver/common/litenpu_plan_validator_plan.c": "validator_plan",
            "driver/common/litenpu_plan_validator_reloc.c": "validator_reloc",
            "driver/common/litenpu_plan_validator_payload.c": "validator_payload",
            "driver/common/litenpu_plan_validator_hardening.c": "validator_hardening",
        }
        for rel, expected_group in expected_validator_map.items():
            self.assertEqual(cl.ownership_owner_group(rel), expected_group, rel)
        activations = manifest["group_activation"]
        for group in owner_groups:
            self.assertIn(group, activations, group)
            self.assertEqual(activations[group], cl.OWNERSHIP_GROUP_ACTIVATION[group], group)
        for group in expected_validator_map.values():
            self.assertEqual(activations[group], "P8.S4", group)
        self.assertEqual(
            cl.ownership_manifest_consistency_failures(cl.REPO_ROOT), []
        )
        shared = manifest["shared_headers"]
        for header in (
            "litenpu_types.h", "litenpu_internal.h", "litenpu_plan.h",
            "litenpu_reloc.h", "litenpu_runtime.h", "litenpu_plan_loader.h",
            "litenpu_plan_loader_internal.h",
            "litenpu_hw_desc_contract_gen.h", "litenpu_capability_gen.h",
            "litenpu_op_registry_gen.h",
        ):
            self.assertIn(header, shared)
        restricted = manifest["restricted_private_headers"]
        for header in (
            "litenpu_exec_core_internal.h", "litenpu_exec_core_private.h",
            "litenpu_exec_io_internal.h", "litenpu_exec_shape_cache_internal.h",
            "litenpu_exec_async_internal.h", "litenpu_exec_error_internal.h",
            "litenpu_model_internal.h",
        ):
            self.assertIn(header, restricted)
        self.assertEqual(
            restricted["litenpu_exec_core_internal.h"]["allowed"],
            frozenset(cl.CORE_OWNER_FILES),
        )
        self.assertEqual(
            restricted["litenpu_exec_io_internal.h"]["allowed"],
            frozenset({"driver/common/litenpu_exec_io.c"}),
        )
        for rel, required in cl.OWNERSHIP_MANIFEST["core_owner_required_includes"].items():
            includes = {
                Path(inc).name
                for _lineno, inc in cl._ownership_extract_includes(
                    (cl.REPO_ROOT / rel).read_text(encoding="utf-8")
                )
            }
            self.assertTrue(
                required.issubset(includes),
                f"{rel} missing required core header(s): {sorted(required - includes)}",
            )
        for rel in (
            "driver/include/internal/litenpu_exec_core.h",
            "driver/include/internal/litenpu_exec_core_internal.h",
            "driver/include/internal/litenpu_exec_core_private.h",
            "driver/include/internal/litenpu_exec_io_internal.h",
            "driver/include/internal/litenpu_exec_shape_cache_internal.h",
            "driver/include/internal/litenpu_exec_async_internal.h",
            "driver/include/internal/litenpu_exec_error_internal.h",
            "driver/include/internal/litenpu_model_internal.h",
        ):
            self.assertEqual(
                cl._ownership_header_body_violations(
                    rel, (cl.REPO_ROOT / rel).read_text(encoding="utf-8")
                ),
                [],
                rel,
            )
        core_h = (cl.REPO_ROOT / "driver/include/internal/litenpu_exec_core.h").read_text(
            encoding="utf-8"
        )
        self.assertNotIn("struct litenpu_exec_core {", core_h)
        # P5.S3 session-shell manifest: exact allowlist/field whitelist/structs.
        shell = manifest["session_shell"]
        self.assertEqual(shell["activation"], "P5.S3")
        self.assertEqual(shell["owner_group"], "entry")
        self.assertEqual(set(shell["allowed_files"]), cl.SESSION_SHELL_ALLOWED_FILES)
        self.assertEqual(set(shell["sources"]), cl.SESSION_SHELL_SOURCES)
        self.assertEqual(
            set(shell["field_whitelist"]), cl.SESSION_SHELL_FIELD_ALLOWLIST
        )
        self.assertEqual(shell["field_whitelist"], cl.SESSION_SHELL_FIELD_ALLOWLIST)
        self.assertEqual(shell["max_session_lines"], 150)
        self.assertEqual(
            set(shell["structs"]), {"litenpu_session", "litenpu_context"}
        )
        for tag, typedef, header in (
            ("litenpu_session", "litenpu_session_t", "driver/include/internal/litenpu_session.h"),
            ("litenpu_context", "litenpu_context_t", "driver/include/internal/litenpu_context.h"),
        ):
            spec = shell["structs"][tag]
            self.assertEqual(tuple(spec["fields"]), ("core", "owns_heap_struct", "static_slot"))
            self.assertEqual(set(spec["fields"]), cl.SESSION_SHELL_FIELD_ALLOWLIST)
            self.assertEqual(spec["typedef"], typedef)
            self.assertEqual(spec["header"], header)
            self.assertEqual(spec["owner_group"], "entry")
        self.assertIn(cl.RULE_SESSION_SHELL_OWNERSHIP, cl.OWNERSHIP_RULES)
        self.assertIn(cl.RULE_SESSION_SHELL_OWNERSHIP, cl.RULE_NAMES)
        self.assertEqual(
            cl.RULE_SESSION_SHELL_OWNERSHIP, "session_shell_ownership"
        )
        # P5.S4 single error/diag owner manifest + rule registration.
        single = manifest["single_error_diag_owner"]
        self.assertEqual(single["activation"], "P5.S4")
        self.assertEqual(single["rule"], cl.RULE_SINGLE_ERROR_DIAG_OWNER)
        self.assertEqual(single["owner_group"], "exec_error")
        self.assertEqual(
            tuple(single["scan_globs"]), cl.SINGLE_ERROR_DIAG_OWNER_SCAN_GLOBS
        )
        self.assertEqual(
            single["last_error_owner_header"], cl.SINGLE_ERROR_DIAG_OWNER_ERROR_HEADER
        )
        self.assertEqual(
            single["last_error_owner_struct"], cl.SINGLE_ERROR_DIAG_OWNER_ERROR_STRUCT
        )
        self.assertEqual(single["last_error_declaration_count"], 1)
        self.assertEqual(
            single["public_diag_type"], "litenpu_load_diag_t"
        )
        self.assertEqual(
            single["internal_diag_type"], "lp_load_diag_t"
        )
        self.assertEqual(
            single["runtime_owner_header"], cl.SINGLE_ERROR_DIAG_OWNER_RUNTIME_HEADER
        )
        self.assertEqual(
            tuple(tuple(x) for x in single["runtime_diag_fields"]),
            (("litenpu_rt_model", "load_diag"), ("litenpu_rt_workspace", "diag")),
        )
        self.assertEqual(
            single["conversion_helper_file"],
            "driver/common/litenpu_exec_error.c",
        )
        self.assertEqual(single["conversion_helper_count"], 1)
        self.assertEqual(manifest["call_chain_hop_baseline"], 3)
        self.assertEqual(cl.CALL_CHAIN_HOP_BASELINE, 3)
        self.assertIn(cl.RULE_SINGLE_ERROR_DIAG_OWNER, cl.OWNERSHIP_RULES)
        self.assertIn(cl.RULE_SINGLE_ERROR_DIAG_OWNER, cl.RULE_NAMES)
        self.assertEqual(
            cl.RULE_SINGLE_ERROR_DIAG_OWNER, "single_error_diag_owner_failures"
        )
        self.assertNotIn("load_diag", cl.OWNERSHIP_MANIFEST["private_structs"]["litenpu_runner_t"]["fields"])

    def test_01_manifest_completeness_rejects_unregistered_field(self):
        with _synthetic_tree({
            "driver/include/internal/litenpu_probe_internal.h": textwrap.dedent(
                """
                struct litenpu_probe {
                    int registered;
                    int new_unregistered;
                };
                """
            ),
        }) as root:
            manifest = {
                "private_structs": {
                    "litenpu_probe_t": {
                        "struct_tag": "litenpu_probe",
                        "owner_group": "core",
                        "header": "driver/include/internal/litenpu_probe_internal.h",
                        "fields": ("registered",),
                        "readonly_fields": ("missing",),
                    },
                },
            }
            failures = cl.ownership_manifest_completeness_failures(root, manifest=manifest)
            joined = "\n".join(failures)
            self.assertIn("new_unregistered", joined)
            self.assertIn("readonly_fields not in fields", joined)

    def test_01b_manifest_consistency_rejects_duplicate_group_and_missing_activation(self):
        bad_manifest = {
            "owner_groups": {
                "validator_main": frozenset({"driver/common/litenpu_plan_validator.c"}),
                "plan_validator": frozenset({"driver/common/litenpu_plan_validator.c"}),
                "core": frozenset({"driver/common/litenpu_exec_core.c"}),
            },
            "group_activation": {
                "validator_main": "P8.S4",
                "core": "P5.S2",
            },
            "restricted_private_headers": {},
            "private_structs": {},
        }
        with _synthetic_tree({}) as root:
            failures = cl.ownership_manifest_consistency_failures(
                root, manifest=bad_manifest
            )
        joined = "\n".join(failures)
        self.assertIn("appears in multiple owner groups", joined)
        self.assertIn("owner group plan_validator has no activation policy", joined)

    def test_01c_manifest_completeness_includes_session_context_structs(self):
        files = {
            "driver/include/internal/litenpu_session.h": textwrap.dedent(
                """
                struct litenpu_session {
                    litenpu_exec_core_t *core;
                    bool owns_heap_struct;
                    int32_t static_slot;
                    litenpu_runner_t *runner;
                };
                """
            ),
            "driver/include/internal/litenpu_context.h": textwrap.dedent(
                """
                struct litenpu_context {
                    litenpu_exec_core_t *core;
                    bool owns_heap_struct;
                };
                """
            ),
        }
        with _synthetic_tree(files) as root:
            failures = cl.ownership_manifest_completeness_failures(
                root, manifest=cl.OWNERSHIP_MANIFEST
            )
            shell_failures = [
                item for item in failures if "session_shell struct" in item
            ]
            joined = "\n".join(shell_failures)
            self.assertIn("litenpu_session", joined)
            self.assertIn("added/extra field(s) not in manifest: ['runner']", joined)
            self.assertIn(
                "litenpu_context: manifest field(s) absent from definition: ['static_slot']",
                joined,
            )
            # Manifest consistency also catches tampered session_shell fields/whitelist.
            bad_manifest = copy.deepcopy(cl.OWNERSHIP_MANIFEST)
            bad_manifest["session_shell"]["field_whitelist"] = frozenset({
                "core", "owns_heap_struct", "static_slot", "runner",
            })
            bad_manifest["session_shell"]["structs"]["litenpu_session"]["fields"] = (
                "core", "owns_heap_struct", "static_slot", "runner",
            )
            consistency = cl.ownership_manifest_consistency_failures(
                root, manifest=bad_manifest
            )
            con_joined = "\n".join(consistency)
            self.assertIn("field_whitelist must be exactly", con_joined)
            self.assertIn(
                "manifest fields for litenpu_session must match exactly", con_joined
            )
            # Scanner flags the same manifest tamper directly as the new ownership rule.
            hits = cl.scan_session_shell_ownership(root, manifest=bad_manifest)
            self.assertTrue(hits)
            self.assertTrue(
                all(v.rule == cl.RULE_SESSION_SHELL_OWNERSHIP for v in hits)
            )
            self.assertTrue(any("manifest fields for litenpu_session" in v.message for v in hits))

    def test_02_owner_and_non_owner_direct_alias_cast_chain_accesses(self):
        owner_text = textwrap.dedent(
            """
            void io_owner(litenpu_exec_io_state_t *io)
            {
                (void)io->ctx_io;
                (void)io->dyn_run_ins;
            }
            """
        )
        self.assertEqual(
            cl.scan_ownership_private_field_access(
                "driver/common/litenpu_exec_io.c", owner_text
            ),
            [],
        )
        non_owner_direct = textwrap.dedent(
            """
            int probe(litenpu_exec_io_state_t *io)
            {
                return io->ctx_io != 0;
            }
            """
        )
        hits = cl.scan_ownership_private_field_access(
            "driver/common/probe.c", non_owner_direct
        )
        self.assertEqual({v.symbol for v in hits}, {"ctx_io"})
        self.assertTrue(all(v.rule == cl.RULE_OWNERSHIP_PRIVATE_FIELD_ACCESS for v in hits))

        # Parameter / struct-tag / value / dereference forms.
        for text in (
            "void f(struct litenpu_exec_io_state *io) { (void)io->dyn_run_ins; }\n",
            "void f(litenpu_exec_io_state_t io) { (void)io.ctx_io; }\n",
            "void f(litenpu_exec_io_state_t *io) { (void)(*io).ctx_io; }\n",
        ):
            with self.subTest(text=text):
                hits = cl.scan_ownership_private_field_access(
                    "driver/common/probe.c", text
                )
                self.assertTrue(hits, text)
                self.assertTrue(
                    all(v.rule == cl.RULE_OWNERSHIP_PRIVATE_FIELD_ACCESS for v in hits)
                )

        alias_text = textwrap.dedent(
            """
            int probe(void *raw)
            {
                litenpu_exec_io_state_t *alias = (litenpu_exec_io_state_t *)raw;
                return alias->ctx_io != 0;
            }
            """
        )
        hits = cl.scan_ownership_private_field_access("driver/common/probe.c", alias_text)
        self.assertEqual({v.symbol for v in hits}, {"ctx_io"})

        cast_text = textwrap.dedent(
            """
            int probe(void *raw)
            {
                return ((litenpu_exec_io_state_t *)raw)->dyn_io_cap;
            }
            """
        )
        hits = cl.scan_ownership_private_field_access("driver/common/probe.c", cast_text)
        self.assertEqual({v.symbol for v in hits}, {"dyn_io_cap"})

        two_hop = textwrap.dedent(
            """
            int probe(litenpu_exec_core_t *core)
            {
                return core->io->ctx_io != 0;
            }
            """
        )
        hits = cl.scan_ownership_private_field_access("driver/common/probe.c", two_hop)
        symbols = {v.symbol for v in hits}
        self.assertIn("io", symbols)
        self.assertIn("ctx_io", symbols)

        alias_from_edge = textwrap.dedent(
            """
            int probe(litenpu_exec_core_t *core)
            {
                litenpu_exec_io_state_t *io = core->io;
                return io->reusable_staging_bytes != 0;
            }
            """
        )
        hits = cl.scan_ownership_private_field_access(
            "driver/common/probe.c", alias_from_edge
        )
        self.assertIn("reusable_staging_bytes", {v.symbol for v in hits})

        # Comments, strings, and unknown types never guess field ownership.
        clean = textwrap.dedent(
            """
            /* ws->sync_state; litenpu_exec_io_state_t *io; io->ctx_io; */
            static const char *s = "io->ctx_io ws->sync_state";
            struct unknown_type *p;
            int f(struct unknown_type *q) { return q->sync_state + p->loaded; }
            """
        )
        self.assertEqual(
            cl.collect_ownership_private_field_accesses("driver/common/probe.c", clean),
            [],
        )

    def test_02b_multiline_macros_preserve_tokens_fields_and_call_graph(self):
        macro_src = textwrap.dedent(
            """\
            #define PROBE_MACRO(dst, val) \\
                do { \\
                    litenpu_exec_io_state_t *ignored = (litenpu_exec_io_state_t *)dst; \\
                    ignored->ctx_io = (void *)(val); \\
                } while (0)
            int probe(litenpu_exec_io_state_t *io)
            {
                return io->dyn_io_cap;
            }
            int after_probe(litenpu_rt_workspace_t *ws)
            {
                return ws->lifecycle_state;
            }
            """
        )
        blanked = cl._blank_c_preprocessor_lines(
            cl._strip_c_comments_and_strings(macro_src)
        )
        self.assertEqual(blanked.count("\n"), macro_src.count("\n"))
        self.assertIn("int probe(", blanked)
        self.assertIn("int after_probe(", blanked)
        lines = macro_src.splitlines()
        probe_line = next(i + 1 for i, l in enumerate(lines) if "return io->dyn_io_cap;" in l)
        after_line = next(i + 1 for i, l in enumerate(lines) if "return ws->lifecycle_state;" in l)
        accesses = cl.collect_ownership_private_field_accesses(
            "driver/common/probe.c", macro_src
        )
        self.assertEqual({a.field for a in accesses}, {"dyn_io_cap", "lifecycle_state"})
        self.assertEqual(sorted(a.line for a in accesses), sorted([probe_line, after_line]))

        stitch_src = "int a = 1; \\\n int b = 2;\n"
        tokens = cl._c_tokenize_ownership(stitch_src)
        values = [v for _k, v, _o, _ln in tokens]
        self.assertIn("b", values)
        b_tok = next(t for t in tokens if t[1] == "b")
        self.assertEqual(b_tok[3], 2)
        self.assertEqual(stitch_src.count("\n"), 2)

        files = {
            "driver/common/litenpu_runner.c": textwrap.dedent(
                """\
                #define RUNNER_CACHE_SET(dst, val) \\
                    do { \\
                        (dst) = (val); \\
                    } while (0)

                static void helper_target(void) { }

                int runner_entry(void)
                {
                    RUNNER_CACHE_SET(1, 2);
                    helper_target();
                    return 0;
                }
                """
            ),
        }
        with _synthetic_tree(files) as root:
            graph = cl._ownership_collect_call_graph(
                root, manifest=cl.OWNERSHIP_MANIFEST
            )
        entry_defs = graph["defs"].get("runner_entry", [])
        self.assertTrue(entry_defs)
        callees = {c["callee"] for c in entry_defs[0]["calls"]}
        self.assertIn("helper_target", callees)

    def test_02c_call_chain_terminal_tier2_requires_no_unresolved_external(self):
        base_files = {
            "driver/common/litenpu_context.c": (
                "int litenpu_context_run(void) { return core_helper(); }\n"
            ),
            "driver/common/litenpu_exec_core.c": (
                "int core_helper(void) { return runner_helper(); }\n"
            ),
            "driver/common/litenpu_runner.c": (
                "int runner_helper(void) { return unknown_external(); }\n"
            ),
        }
        with _synthetic_tree(base_files) as root:
            res = cl.analyze_ownership_call_chains(
                root, manifest=cl.OWNERSHIP_MANIFEST
            )
        chain = next(c for c in res["call_chains"] if c["entry"] == "litenpu_context_run")
        self.assertFalse(chain["complete"])
        self.assertEqual(chain["chain"][-1]["symbol"], "runner_helper")

        inline_files = dict(base_files)
        inline_files["driver/include/internal/litenpu_internal.h"] = (
            "static inline void litenpu_drv_helper(void) { }\n"
        )
        inline_files["driver/common/litenpu_runner.c"] = (
            "int runner_helper(void) { litenpu_drv_helper(); return 0; }\n"
        )
        with _synthetic_tree(inline_files) as root:
            res2 = cl.analyze_ownership_call_chains(
                root, manifest=cl.OWNERSHIP_MANIFEST
            )
        chain2 = next(c for c in res2["call_chains"] if c["entry"] == "litenpu_context_run")
        self.assertTrue(chain2["complete"])
        self.assertEqual(chain2["chain"][-1]["symbol"], "runner_helper")

    def test_03_owner_groups_and_pending_legacy_classification(self):
        runtime_access = textwrap.dedent(
            """
            int probe(litenpu_rt_workspace_t *ws)
            {
                return ws->lifecycle_state;
            }
            """
        )
        raw = cl.collect_ownership_private_field_accesses(
            "driver/common/litenpu_exec_core.c", runtime_access
        )
        self.assertTrue(any(a.field == "lifecycle_state" and a.owner_group == "runtime" for a in raw))
        self.assertEqual(
            cl.scan_ownership_private_field_access(
                "driver/common/litenpu_exec_core.c", runtime_access, active_stage="P5.S2"
            ),
            [],
        )
        later = cl.scan_ownership_private_field_access(
            "driver/common/litenpu_exec_core.c", runtime_access, active_stage="P6.S2"
        )
        self.assertTrue(later)
        self.assertEqual(
            cl.scan_ownership_private_field_access(
                "driver/common/litenpu_exec_core.c", runtime_access, active_stage=None
            ),
            later,
        )
        # Removing the indirection makes the owner alone legal.
        owner_access = textwrap.dedent(
            """
            int runtime_owner(litenpu_rt_workspace_t *ws)
            {
                return ws->lifecycle_state;
            }
            """
        )
        self.assertEqual(
            cl.collect_ownership_private_field_accesses(
                "driver/common/litenpu_runtime.c", owner_access
            ),
            [],
        )


class TestOwnershipIncludes(unittest.TestCase):
    def test_00_entry_core_and_private_header_edges(self):
        entry_bad = textwrap.dedent(
            """
            #include "litenpu_exec_core.h"
            #include "litenpu_exec_core_internal.h"
            #include "litenpu_exec_io_internal.h"
            #include "litenpu_model_internal.h"
            #include "litenpu_runner.h"
            #include "litenpu_runtime.h"
            #include "litenpu_executor.h"
            #include "litenpu_scheduler.h"
            #include "litenpu_backend.h"
            """
        )
        hits = cl.scan_ownership_include_direction(
            "driver/common/litenpu_session.c", entry_bad
        )
        self.assertEqual(
            {v.symbol for v in hits},
            {
                "litenpu_exec_core_internal.h",
                "litenpu_exec_io_internal.h",
                "litenpu_model_internal.h",
                "litenpu_runner.h",
                "litenpu_runtime.h",
                "litenpu_executor.h",
                "litenpu_scheduler.h",
                "litenpu_backend.h",
            },
        )
        self.assertTrue(all(v.rule == cl.RULE_OWNERSHIP_INCLUDE_DIRECTION for v in hits))

        entry_clean = textwrap.dedent(
            """
            #include "litenpu_types.h"
            #include "litenpu_plan.h"
            #include "litenpu_internal.h"
            #include "litenpu_session.h"
            #include "litenpu_context.h"
            #include "litenpu_exec_core.h"
            """
        )
        self.assertEqual(
            cl.scan_ownership_include_direction("driver/common/litenpu_context.c", entry_clean),
            [],
        )

        # Restricted private header include whitelsits.
        self.assertEqual(
            cl.scan_ownership_include_direction(
                "driver/common/litenpu_exec_io.c",
                '#include "litenpu_exec_core_internal.h"\n'
                '#include "litenpu_exec_io_internal.h"\n',
            ),
            [],
        )
        for rel, include in (
            ("driver/common/litenpu_model.c", "litenpu_exec_core_internal.h"),
            ("driver/common/litenpu_exec_core.c", "litenpu_exec_io_internal.h"),
            ("driver/common/litenpu_exec_io.c", "litenpu_exec_core_private.h"),
            ("driver/common/litenpu_context.c", "litenpu_model_internal.h"),
            ("driver/common/litenpu_exec_io.c", "litenpu_exec_shape_cache_internal.h"),
        ):
            with self.subTest(rel=rel, include=include):
                hits = cl.scan_ownership_include_direction(
                    rel, f'#include "{include}"\n'
                )
                self.assertTrue(hits, (rel, include))
                self.assertEqual(hits[0].symbol, include)

        self.assertEqual(
            cl.scan_ownership_include_direction(
                "driver/common/litenpu_model.c",
                '#include "litenpu_model_internal.h"\n',
            ),
            [],
        )
        self.assertEqual(
            cl.scan_ownership_include_direction(
                "driver/common/litenpu_exec_core.c",
                '#include "litenpu_exec_core_private.h"\n',
            ),
            [],
        )

        # Restricted private-header matrix applies to unmapped .c/.h sources too.
        unmapped_sources = (
            "driver/common/" + "litenpu_cpu_fallback.c",
            "driver/common/" + "new_owner.c",
            "driver/include/internal/" + "unregistered.h",
        )
        private_headers = (
            "litenpu_exec_core_internal.h",
            "litenpu_exec_core_private.h",
            "litenpu_model_internal.h",
        )
        for rel in unmapped_sources:
            for include in private_headers:
                with self.subTest(rel=rel, include=include):
                    hits = cl.scan_ownership_include_direction(
                        rel, f'#include "{include}"\n', stage="P5.S2"
                    )
                    self.assertTrue(hits)
                    self.assertEqual(hits[0].symbol, include)

        # Private-header-to-private-header includes are allowed only on an exact
        # allowed-file edge; the header matrix never grants implicit subset access.
        for rel, include in (
            (
                "driver/include/internal/litenpu_exec_io_internal.h",
                "litenpu_exec_core_internal.h",
            ),
            (
                "driver/include/internal/litenpu_exec_core_private.h",
                "litenpu_exec_io_internal.h",
            ),
            (
                "driver/include/internal/litenpu_session.h",
                "litenpu_model_internal.h",
            ),
        ):
            with self.subTest(rel=rel, include=include):
                hits = cl.scan_ownership_include_direction(
                    rel, f'#include "{include}"\n', stage="P5.S2"
                )
                self.assertTrue(hits)
                self.assertEqual(hits[0].symbol, include)

        # Validator private header is owner-only once active at P8.S4.
        hits = cl.scan_ownership_include_direction(
            "driver/common/unregistered.c",
            '#include "litenpu_plan_validator_internal.h"\n',
            stage="P8.S4",
        )
        self.assertTrue(hits)
        self.assertEqual(hits[0].symbol, "litenpu_plan_validator_internal.h")

    def test_01_core_owner_forbidden_edges_and_comments(self):
        core_bad = textwrap.dedent(
            """
            #include "litenpu_model_internal.h"
            #include "litenpu_session.h"
            #include "litenpu_context.h"
            #include "litenpu_exec_io_internal.h"
            #include "litenpu_backend.h"
            """
        )
        hits = cl.scan_ownership_include_direction(
            "driver/common/litenpu_exec_core.c", core_bad
        )
        self.assertIn("litenpu_model_internal.h", {v.symbol for v in hits})
        self.assertIn("litenpu_session.h", {v.symbol for v in hits})
        self.assertIn("litenpu_context.h", {v.symbol for v in hits})
        self.assertIn("litenpu_backend.h", {v.symbol for v in hits})
        # Core submodule internal headers are restricted to their owner by the header matrix.
        self.assertIn("litenpu_exec_io_internal.h", {v.symbol for v in hits})

        # Comments and string literals containing include directives are ignored.
        comment_only = textwrap.dedent(
            """
            /* #include "litenpu_model_internal.h" */
            // #include "litenpu_exec_core_private.h"
            static const char *s = "#include \\"litenpu_backend.h\\"";
            """
        )
        self.assertEqual(
            cl.scan_ownership_include_direction(
                "driver/common/litenpu_context.c", comment_only
            ),
            [],
        )

    def test_02_header_body_matrix(self):
        header_bad = textwrap.dedent(
            """
            struct litenpu_exec_core {
                void *secret;
            };
            """
        )
        hits = cl._ownership_header_body_violations(
            "driver/include/internal/litenpu_exec_core.h", header_bad
        )
        self.assertTrue(hits)
        self.assertTrue(all(v.rule == cl.RULE_OWNERSHIP_INCLUDE_DIRECTION for v in hits))

        internal_bad = textwrap.dedent(
            """
            struct litenpu_probe {
                int x;
            };
            static inline int helper(int v) { return v + 1; }
            int mutable_global = 1;
            """
        )
        hits = cl._ownership_header_body_violations(
            "driver/include/internal/litenpu_exec_core_internal.h", internal_bad
        )
        symbols = {v.symbol for v in hits}
        self.assertIn("struct-definition", symbols)
        self.assertIn("static inline", symbols)
        self.assertIn("global-variable", symbols)

        internal_clean = textwrap.dedent(
            """
            struct litenpu_exec_core;
            typedef struct litenpu_exec_core litenpu_exec_core_t;
            litenpu_exec_core_t *litenpu_exec_core_get(litenpu_exec_core_t *core);
            """
        )
        self.assertEqual(
            cl._ownership_header_body_violations(
                "driver/include/internal/litenpu_exec_core_internal.h", internal_clean
            ),
            [],
        )

    def test_03_include_closure_reports_transitive_chain(self):
        files = {
            "driver/common/litenpu_session.c": '#include "litenpu_types.h"\n',
            "driver/include/internal/litenpu_types.h": '#include "litenpu_backend.h"\n',
            "driver/include/internal/litenpu_backend.h": "int x;\n",
        }
        with _synthetic_tree(files) as root:
            closure = cl.ownership_include_closure_violations(root, stage="P5.S2")
        chains = [v["chain"] for v in closure if v["path"] == "driver/common/litenpu_session.c"]
        self.assertTrue(chains, closure)
        self.assertTrue(any(any("litenpu_backend.h" in step for step in chain) for chain in chains))
        self.assertTrue(all(len(v["chain"]) >= 2 for v in closure))

        ungrouped_files = {
            "driver/common/unregistered.c": '#include "shared.h"\n',
            "driver/include/internal/shared.h": '#include "litenpu_model_internal.h"\n',
            "driver/include/internal/litenpu_model_internal.h": '#include "litenpu_types.h"\n',
        }
        with _synthetic_tree(ungrouped_files) as root:
            ungrouped = cl.ownership_include_closure_violations(root, stage="P5.S2")
        self.assertTrue(
            any(
                v["path"] == "driver/common/unregistered.c"
                and v["owner_group"] == "unmapped"
                and any("litenpu_model_internal.h" in step for step in v["chain"])
                for v in ungrouped
            ),
            ungrouped,
        )


class TestFutureOwnershipScanners(unittest.TestCase):
    def _clean_shell_files(self) -> dict[str, str]:
        return {
            "driver/common/litenpu_session.c": textwrap.dedent(
                """
                #include "litenpu_exec_core.h"
                int litenpu_session_run(litenpu_session_t *sess)
                {
                    return litenpu_exec_core_run(
                        (sess != NULL) ? sess->core : NULL,
                        NULL, 0, NULL, 0, NULL);
                }
                """
            ),
            "driver/include/internal/litenpu_session.h": (
                "#ifndef LITENPU_DRV_SESSION_H\n"
                "#define LITENPU_DRV_SESSION_H\n"
                "#define LITENPU_SESSION_X 1\n"
                "#define LITENPU_SESSION_FLAGS (1u << 2)\n"
                "#define LITENPU_DRV_SESSION_H_DEFINED\n"
                "struct litenpu_session { litenpu_exec_core_t *core; bool owns_heap_struct; int32_t static_slot; };\n"
                "#endif\n"
            ),
            "driver/common/litenpu_context.c": textwrap.dedent(
                """
                #include "litenpu_exec_core.h"
                int litenpu_context_run(litenpu_context_t *ctx)
                {
                    return litenpu_exec_core_context_run(
                        (ctx != NULL) ? ctx->core : NULL,
                        NULL, 0, NULL, 0, NULL);
                }
                """
            ),
            "driver/include/internal/litenpu_context.h": (
                "#ifndef LITENPU_DRV_CONTEXT_H\n"
                "#define LITENPU_DRV_CONTEXT_H\n"
                "#define LITENPU_CONTEXT_X 1\n"
                "struct litenpu_context { litenpu_exec_core_t *core; bool owns_heap_struct; int32_t static_slot; };\n"
                "#endif\n"
            ),
        }

    def test_00_session_shell_scanner_macros_fields_and_files(self):
        clean_files = self._clean_shell_files()
        with _synthetic_tree(clean_files) as root:
            self.assertEqual(cl.scan_session_shell_ownership(root), [])
            self.assertEqual(
                cl.scan_session_shell_ownership(root, stage="P5.S2"), []
            )

        bad_files = dict(clean_files)
        bad_files["driver/include/internal/litenpu_session.h"] = textwrap.dedent(
            """
            #ifndef LITENPU_DRV_SESSION_H
            #define LITENPU_DRV_SESSION_H
            #define LITENPU_SESSION_CALL(x) litenpu_session_run(x)
            #define LITENPU_SESSION_MULTI(x) \\
                litenpu_session_run(x)
            #define LITENPU_SESSION_FIELD sess->core
            #define LITENPU_SESSION_DOT sess.core
            #define LITENPU_SESSION_CALLOBJ litenpu_runner_run(0)
            #define LITENPU_SESSION_X 1
            struct litenpu_session {
                litenpu_exec_core_t *core;
                bool owns_heap_struct;
                int32_t static_slot;
                litenpu_runner_t *runner;
            };
            #endif
            """
        )
        bad_files["driver/include/internal/litenpu_context.h"] = textwrap.dedent(
            """
            #ifndef LITENPU_DRV_CONTEXT_H
            #define LITENPU_DRV_CONTEXT_H
            #define LITENPU_CONTEXT_CALL(x) litenpu_context_run(x)
            struct litenpu_context {
                litenpu_exec_core_t *core;
                bool owns_heap_struct;
                int32_t static_slot;
                litenpu_tensor_view_t *in_views;
            };
            #endif
            """
        )
        bad_files["driver/common/litenpu_session.c"] = textwrap.dedent(
            """
            #include "litenpu_exec_core.h"
            int litenpu_session_run(litenpu_session_t *sess)
            {
                char last_error[256];
                static int cache_slots[4];
                litenpu_runner_run(sess->core);
                dev->ops->submit(sess->core);
                for (;;) {
                    break;
                }
                while (sess != NULL) {
                    break;
                }
                (void)last_error;
                return (*sess).runner != NULL;
            }
            """
        )
        bad_files["driver/common/litenpu_context.c"] = textwrap.dedent(
            """
            int litenpu_context_run(litenpu_context_t *ctx)
            {
                while (0) {
                }
                return ctx->batch_items != NULL;
            }
            """
        )
        bad_files["driver/common/litenpu_session_io.c"] = "int legacy_io;\n"
        bad_files["driver/common/litenpu_session_model.c"] = "int legacy_model;\n"
        bad_files["driver/include/internal/litenpu_session_internal.h"] = (
            "#ifndef LITENPU_DRV_SESSION_INTERNAL_H\n"
            "#define LITENPU_DRV_SESSION_INTERNAL_H\n"
            "#endif\n"
        )
        with _synthetic_tree(bad_files) as root:
            hits = cl.scan_session_shell_ownership(root)
        self.assertEqual(
            hits, sorted(set(hits), key=lambda v: v.sort_key())
        )
        self.assertTrue(hits)
        self.assertTrue(all(v.rule == cl.RULE_SESSION_SHELL_OWNERSHIP for v in hits))
        symbols = {v.symbol for v in hits}
        for expected in (
            "LITENPU_SESSION_CALL", "LITENPU_SESSION_MULTI",
            "LITENPU_SESSION_FIELD", "LITENPU_SESSION_DOT",
            "LITENPU_SESSION_CALLOBJ", "litenpu_session", "litenpu_context",
            "litenpu_session_io.c", "litenpu_session_model.c",
            "litenpu_session_internal.h", "last_error", "litenpu_runner_run",
            "for", "while", "runner", "batch_items", "LITENPU_CONTEXT_CALL",
        ):
            self.assertIn(expected, symbols, sorted(symbols))
        self.assertFalse(
            any("LITENPU_SESSION_X" == v.symbol for v in hits),
            "pure constant macro must be allowed",
        )
        context_msgs = "\n".join(v.message for v in hits if v.symbol == "litenpu_context")
        self.assertIn("exec_io/exec_async", context_msgs)
        internal_msgs = "\n".join(
            v.message for v in hits if v.symbol == "litenpu_session_internal.h"
        )
        self.assertIn("deleted at P5.S3", internal_msgs)

    def test_00b_session_shell_allowlist_context_storage_and_loc(self):
        clean_files = self._clean_shell_files()
        # <=150 lines is a necessary condition for litenpu_session.c; >150 is a violation.
        with _synthetic_tree({
            "driver/common/litenpu_session.c": "/* pad */\n"
        }) as root:
            # 1 line + trailing newline -> 1 line, clean.
            self.assertEqual(cl.scan_session_shell_ownership(root), [])
        exact_150 = "/* pad */\n" * 150
        over_150 = "/* pad */\n" * 151
        with _synthetic_tree({
            "driver/common/litenpu_session.c": exact_150,
        }) as root:
            self.assertEqual(cl.scan_session_shell_ownership(root), [])
        with _synthetic_tree({
            "driver/common/litenpu_session.c": over_150,
        }) as root:
            hits = cl.scan_session_shell_ownership(root)
            self.assertEqual([v.symbol for v in hits], ["litenpu_session.c"])
            self.assertIn("<=150 lines", hits[0].message)

        # Context bound IO/batch storage cannot live in shell structs; handle definitions
        # relocated outside shell files are rejected; extra context structs are scanned.
        files = dict(clean_files)
        files["driver/include/internal/litenpu_context.h"] = textwrap.dedent(
            """
            #ifndef LITENPU_DRV_CONTEXT_H
            #define LITENPU_DRV_CONTEXT_H
            struct litenpu_context {
                litenpu_exec_core_t *core;
                bool owns_heap_struct;
                int32_t static_slot;
                litenpu_tensor_view_t *in_views;
            };
            typedef struct {
                litenpu_tensor_view_t *out_views;
                uint32_t out_bound_count;
            } context_bound_state_t;
            typedef struct {
                void *ctx_batch_items;
                uint32_t ctx_batch_items_cap;
            } context_batch_state_t;
            #endif
            """
        )
        files["driver/common/litenpu_evasion.c"] = textwrap.dedent(
            """
            struct litenpu_session {
                litenpu_exec_core_t *core;
                bool owns_heap_struct;
                int32_t static_slot;
            };
            """
        )
        with _synthetic_tree(files) as root:
            hits = cl.scan_session_shell_ownership(root)
        msgs = "\n".join(v.message for v in hits)
        self.assertIn("litenpu_context", {v.symbol for v in hits})
        self.assertIn("context_bound_state_t", {v.symbol for v in hits})
        self.assertIn("context_batch_state_t", {v.symbol for v in hits})
        self.assertIn("exec_io/exec_async", msgs)
        batch_msgs = "\n".join(
            v.message for v in hits if v.symbol == "context_batch_state_t"
        )
        self.assertIn("ctx_batch_items", batch_msgs)
        self.assertIn("ctx_batch_items_cap", batch_msgs)
        self.assertTrue(any(
            v.path == "driver/common/litenpu_evasion.c"
            and "must be defined in its shell header" in v.message
            for v in hits
        ), hits)

        # Adding/removing extra session files is exact-allowlist enforced; internal header absent is clean.
        extra = dict(clean_files)
        extra["driver/include/internal/litenpu_session_internal.h"] = ""
        with _synthetic_tree(extra) as root:
            hits = cl.scan_session_shell_ownership(root)
        self.assertTrue(any(
            v.symbol == "litenpu_session_internal.h"
            and "must be deleted at P5.S3" in v.message
            for v in hits
        ))

    def _assert_rule_findings(self, hits, *, path: str | None = None, symbol: str | None = None):
        self.assertTrue(hits)
        self.assertTrue(all(v.rule == cl.RULE_SINGLE_ERROR_DIAG_OWNER for v in hits), hits)
        self.assertEqual(
            hits, sorted(set(hits), key=lambda v: v.sort_key()), "deterministic sorting"
        )
        if path is not None:
            self.assertTrue(any(v.path == path for v in hits), [v.to_dict() for v in hits])
        if symbol is not None:
            self.assertTrue(any(v.symbol == symbol for v in hits), [v.to_dict() for v in hits])

    def test_01a_single_error_valid_and_duplicate_storage_declarations(self):
        clean = _single_error_clean_files()
        with _synthetic_tree(clean) as root:
            self.assertEqual(cl.scan_single_error_diag_owner(root), [])
            # Stage gating: P5.S3 stays informational (empty direct scanner output).
            self.assertEqual(
                cl.scan_single_error_diag_owner(root, stage="P5.S3"), []
            )
            analysis = cl.analyze_single_error_diag_owner(root)
            self.assertEqual(analysis["findings"], [])
            self.assertEqual(analysis["last_error_declaration_count"], 1)
            self.assertEqual(analysis["last_error_declarations"][0]["path"],
                             cl.SINGLE_ERROR_DIAG_OWNER_ERROR_HEADER)
            self.assertTrue(analysis["last_error_declarations"][0]["allowed"])
            self.assertEqual(
                [(h["path"], h["name"]) for h in analysis["conversion_helpers"]],
                [("driver/common/litenpu_exec_error.c",
                  "litenpu_exec_error_load_diag_convert")],
            )

        # Missing per-core member.
        missing = dict(clean)
        missing["driver/include/internal/litenpu_exec_error_internal.h"] = textwrap.dedent(
            """
            struct litenpu_exec_error_state {
                uint32_t err_spin;
            };
            """
        )
        with _synthetic_tree(missing) as root:
            hits = cl.scan_single_error_diag_owner(root)
        self._assert_rule_findings(
            hits, path=cl.SINGLE_ERROR_DIAG_OWNER_ERROR_HEADER, symbol="last_error"
        )

        # Duplicate per-core member in the owner struct.
        duplicate_member = dict(clean)
        duplicate_member["driver/include/internal/litenpu_exec_error_internal.h"] = textwrap.dedent(
            """
            struct litenpu_exec_error_state {
                char last_error[128];
                char last_error[64];
                uint32_t err_spin;
            };
            """
        )
        with _synthetic_tree(duplicate_member) as root:
            hits = cl.scan_single_error_diag_owner(root)
        self._assert_rule_findings(hits, symbol="last_error")
        self.assertEqual(
            len([v for v in hits if v.symbol == "last_error"]), 2
        )

        # Context/runner/global/static/other-struct copies must fail.
        cases = {
            "context_static": (
                "driver/common/litenpu_context.c",
                lambda f: f.__setitem__(
                    "driver/common/litenpu_context.c",
                    f["driver/common/litenpu_context.c"]
                    + "\nstatic char last_error[64];\n",
                ),
            ),
            "runner_member": (
                "driver/common/litenpu_runner.c",
                lambda f: f.__setitem__(
                    "driver/common/litenpu_runner.c",
                    "struct litenpu_runner { char last_error[64]; };\n",
                ),
            ),
            "global": (
                "driver/common/litenpu_probe.c",
                lambda f: f.__setitem__(
                    "driver/common/litenpu_probe.c",
                    "char last_error[64];\n",
                ),
            ),
            "other_struct_owner_header": (
                cl.SINGLE_ERROR_DIAG_OWNER_ERROR_HEADER,
                lambda f: f.__setitem__(
                    cl.SINGLE_ERROR_DIAG_OWNER_ERROR_HEADER,
                    f[cl.SINGLE_ERROR_DIAG_OWNER_ERROR_HEADER]
                    + "\nstruct litenpu_other_state { char last_error[64]; };\n",
                ),
            ),
            "global_in_owner_header": (
                cl.SINGLE_ERROR_DIAG_OWNER_ERROR_HEADER,
                lambda f: f.__setitem__(
                    cl.SINGLE_ERROR_DIAG_OWNER_ERROR_HEADER,
                    "static char last_error[64];\n"
                    + f[cl.SINGLE_ERROR_DIAG_OWNER_ERROR_HEADER],
                ),
            ),
            "ctx_last_error_copy": (
                "driver/common/litenpu_exec_core.c",
                lambda f: f.__setitem__(
                    "driver/common/litenpu_exec_core.c",
                    "struct litenpu_exec_core { char ctx_last_error[64]; };\n",
                ),
            ),
            "global_state_object": (
                "driver/common/litenpu_probe.c",
                lambda f: f.__setitem__(
                    "driver/common/litenpu_probe.c",
                    "struct litenpu_exec_error_state g_error_state;\n",
                ),
            ),
            "global_state_typedef_object": (
                "driver/common/litenpu_probe.c",
                lambda f: f.__setitem__(
                    "driver/common/litenpu_probe.c",
                    "litenpu_exec_error_state_t g_error_state_t;\n",
                ),
            ),
            "global_state_pointer": (
                "driver/common/litenpu_probe.c",
                lambda f: f.__setitem__(
                    "driver/common/litenpu_probe.c",
                    "static litenpu_exec_error_state_t *g_error_state_ptr;\n",
                ),
            ),
            "static_local_state": (
                "driver/common/litenpu_probe.c",
                lambda f: f.__setitem__(
                    "driver/common/litenpu_probe.c",
                    "void probe(void) { static litenpu_exec_error_state_t state; "
                    "(void)state; }\n",
                ),
            ),
            "by_value_local_state": (
                "driver/common/litenpu_probe.c",
                lambda f: f.__setitem__(
                    "driver/common/litenpu_probe.c",
                    "void probe(void) { litenpu_exec_error_state_t state; "
                    "(void)state; }\n",
                ),
            ),
            "runner_by_value_state_field": (
                "driver/common/litenpu_runner.c",
                lambda f: f.__setitem__(
                    "driver/common/litenpu_runner.c",
                    "struct litenpu_runner { litenpu_exec_error_state_t err_state; };\n",
                ),
            ),
            "runner_state_pointer_field": (
                "driver/common/litenpu_runner.c",
                lambda f: f.__setitem__(
                    "driver/common/litenpu_runner.c",
                    "struct litenpu_runner { litenpu_exec_error_state_t *err_state; };\n",
                ),
            ),
            "context_state_pointer_field": (
                "driver/include/internal/litenpu_context.h",
                lambda f: f.__setitem__(
                    "driver/include/internal/litenpu_context.h",
                    f.get("driver/include/internal/litenpu_context.h", "")
                    + "\nstruct litenpu_probe_context_state { "
                    "struct litenpu_exec_error_state *err; };\n",
                ),
            ),
        }
        state_case_symbols = {
            "global_state_object": "g_error_state",
            "global_state_typedef_object": "g_error_state_t",
            "global_state_pointer": "g_error_state_ptr",
            "static_local_state": "state",
            "by_value_local_state": "state",
            "runner_by_value_state_field": "err_state",
            "runner_state_pointer_field": "err_state",
            "context_state_pointer_field": "err",
        }
        for label, (rel, mutate) in cases.items():
            with self.subTest(case=label):
                files = dict(clean)
                mutate(files)
                with _synthetic_tree(files) as root:
                    hits = cl.scan_single_error_diag_owner(root)
                self._assert_rule_findings(hits, path=rel)
                if label in ("context_static", "runner_member", "global",
                             "global_in_owner_header"):
                    self.assertTrue(any(v.symbol == "last_error" for v in hits), hits)
                if label == "ctx_last_error_copy":
                    self.assertTrue(any(v.symbol == "ctx_last_error" for v in hits), hits)
                if label in state_case_symbols:
                    self.assertTrue(
                        any(v.symbol == state_case_symbols[label] for v in hits), hits
                    )

        # The opaque per-core owner pointer and local pointer aliases stay allowed.
        allowed_owner = dict(clean)
        allowed_owner["driver/include/internal/litenpu_exec_core_private.h"] = (
            "struct litenpu_exec_core { struct litenpu_exec_error_state *error; };\n"
        )
        allowed_owner["driver/common/litenpu_exec_error.c"] = (
            allowed_owner["driver/common/litenpu_exec_error.c"]
            + "\nvoid probe_state_ptr(void *storage) {\n"
            "    litenpu_exec_error_state_t *state = "
            "(litenpu_exec_error_state_t *)storage;\n"
            "    (void)state;\n"
            "}\n"
        )
        with _synthetic_tree(allowed_owner) as root:
            self.assertEqual(cl.scan_single_error_diag_owner(root), [])

    def test_01b_public_load_diag_state_fields_copies_and_comments(self):
        clean = _single_error_clean_files()
        field_cases = {
            "context_header": (
                "driver/include/internal/litenpu_context.h",
                "struct litenpu_context { litenpu_exec_core_t *core; litenpu_load_diag_t diag_copy; };\n",
                "diag_copy",
            ),
            "session_header": (
                "driver/include/internal/litenpu_session.h",
                "struct litenpu_session { litenpu_exec_core_t *core; litenpu_load_diag_t diag_copy; };\n",
                "diag_copy",
            ),
            "runner_struct": (
                "driver/common/litenpu_runner.c",
                "struct litenpu_runner { litenpu_load_diag_t load_diag; };\n",
                "load_diag",
            ),
            "core_struct": (
                "driver/include/internal/litenpu_exec_core_private.h",
                "struct litenpu_exec_core { litenpu_load_diag_t diag; };\n",
                "diag",
            ),
            "runner_pointer_field": (
                "driver/common/litenpu_runner.c",
                "struct litenpu_runner { litenpu_load_diag_t *diag_ptr; };\n",
                "diag_ptr",
            ),
            "union_field": (
                "driver/common/litenpu_probe.c",
                "union litenpu_probe { litenpu_load_diag_t snapshot; };\n",
                "snapshot",
            ),
            "global_variable": (
                "driver/common/litenpu_probe.c",
                "litenpu_load_diag_t g_diag;\n",
                "g_diag",
            ),
            "static_local": (
                "driver/common/litenpu_probe.c",
                "void probe(void) { static litenpu_load_diag_t cached; (void)cached; }\n",
                "cached",
            ),
        }
        for label, (rel, text, symbol) in field_cases.items():
            with self.subTest(case=label):
                files = dict(clean)
                files[rel] = files.get(rel, "") + "\n" + text
                with _synthetic_tree(files) as root:
                    hits = cl.scan_single_error_diag_owner(root)
                self._assert_rule_findings(hits, path=rel, symbol=symbol)

        # Context/session/runner/core must not carry public load_diag copies.
        copy_targets = [
            "driver/common/litenpu_" + stem + ".c"
            for stem in ("context", "session", "runner", "exec_core")
        ]
        copy_targets.append(
            "driver/include/internal/litenpu_exec_core_private.h"
        )
        for rel in copy_targets:
            with self.subTest(rel=rel):
                files = dict(clean)
                files[rel] = "struct probe_state { litenpu_load_diag_t copy; };\n"
                with _synthetic_tree(files) as root:
                    hits = cl.scan_single_error_diag_owner(root)
                self._assert_rule_findings(hits, path=rel, symbol="copy")

        # Comments/strings (including backslash-continued comments) and benign macros are ignored.
        files = dict(clean)
        files["driver/common/litenpu_model.c"] += textwrap.dedent(
            """
            /* char last_error[64]; struct X { litenpu_load_diag_t diag; }; */
            // litenpu_load_diag_t line_comment_copy; \\
            litenpu_load_diag_t continued_comment_copy;
            const char *diag_text = "char last_error[64]; litenpu_load_diag_t field;";
            #define BENIGN_HELPER(a, b) \\
                ((a) + (b))
            """
        )
        with _synthetic_tree(files) as root:
            self.assertEqual(cl.scan_single_error_diag_owner(root), [])

    def test_01c_runtime_internal_lp_load_diag_fields_and_getters(self):
        clean = _single_error_clean_files()
        with _synthetic_tree(clean) as root:
            self.assertEqual(cl.scan_single_error_diag_owner(root), [])

        for label, replacement, symbol in (
            (
                "duplicate_load_diag",
                "typedef struct litenpu_rt_model {\n"
                "    lp_load_diag_t load_diag;\n"
                "    lp_load_diag_t load_diag;\n"
                "} litenpu_rt_model_t;\n",
                "load_diag",
            ),
            (
                "extra_rt_model_field",
                "typedef struct litenpu_rt_model {\n"
                "    lp_load_diag_t load_diag;\n"
                "    lp_load_diag_t diag_copy;\n"
                "} litenpu_rt_model_t;\n",
                "diag_copy",
            ),
            (
                "extra_rt_workspace_field",
                "typedef struct litenpu_rt_workspace {\n"
                "    lp_load_diag_t diag;\n"
                "    lp_load_diag_t debug;\n"
                "} litenpu_rt_workspace_t;\n",
                "debug",
            ),
        ):
            with self.subTest(case=label):
                files = dict(clean)
                rt = files[cl.SINGLE_ERROR_DIAG_OWNER_RUNTIME_HEADER]
                if "litenpu_rt_model {" in replacement:
                    start = rt.index("typedef struct litenpu_rt_model {")
                    end = rt.index("} litenpu_rt_model_t;", start) + len("} litenpu_rt_model_t;")
                    rt = rt[:start] + replacement + rt[end:]
                else:
                    start = rt.index("typedef struct litenpu_rt_workspace {")
                    end = rt.index("} litenpu_rt_workspace_t;", start) + len("} litenpu_rt_workspace_t;")
                    rt = rt[:start] + replacement + rt[end:]
                files[cl.SINGLE_ERROR_DIAG_OWNER_RUNTIME_HEADER] = rt
                with _synthetic_tree(files) as root:
                    hits = cl.scan_single_error_diag_owner(root)
                self._assert_rule_findings(
                    hits, path=cl.SINGLE_ERROR_DIAG_OWNER_RUNTIME_HEADER,
                    symbol=symbol,
                )

        # Internal fields outside the runtime owner header fail.
        files = dict(clean)
        files["driver/common/litenpu_runner.c"] = (
            "struct litenpu_runner { lp_load_diag_t load_diag; };\n"
        )
        with _synthetic_tree(files) as root:
            hits = cl.scan_single_error_diag_owner(root)
        self._assert_rule_findings(
            hits, path="driver/common/litenpu_runner.c", symbol="load_diag"
        )

        # Non-owner runtime structs / non-`_out` pointers fail; caller `_out` cfg pointer allowed.
        files = dict(clean)
        files[cl.SINGLE_ERROR_DIAG_OWNER_RUNTIME_HEADER] += (
            "\ntypedef struct litenpu_rt_other_cfg {\n"
            "    lp_load_diag_t *diag;\n"
            "    lp_load_diag_t *diag_out;\n"
            "} litenpu_rt_other_cfg_t;\n"
            "struct litenpu_rt_misc { lp_load_diag_t state; };\n"
        )
        with _synthetic_tree(files) as root:
            hits = cl.scan_single_error_diag_owner(root)
        self._assert_rule_findings(
            hits, path=cl.SINGLE_ERROR_DIAG_OWNER_RUNTIME_HEADER, symbol="diag"
        )
        self.assertTrue(any(v.symbol == "diag_out" for v in hits), hits)
        self.assertTrue(any(v.symbol == "state" for v in hits), hits)

        # Missing workspace owner field fails closed.
        files = dict(clean)
        rt = files[cl.SINGLE_ERROR_DIAG_OWNER_RUNTIME_HEADER]
        files[cl.SINGLE_ERROR_DIAG_OWNER_RUNTIME_HEADER] = rt.replace(
            "    lp_load_diag_t diag;\n", ""
        )
        with _synthetic_tree(files) as root:
            hits = cl.scan_single_error_diag_owner(root)
        self._assert_rule_findings(
            hits, path=cl.SINGLE_ERROR_DIAG_OWNER_RUNTIME_HEADER, symbol="diag"
        )

        # Mutable (non-const) getters fail; read-only const getter passes.
        files = dict(clean)
        files[cl.SINGLE_ERROR_DIAG_OWNER_RUNTIME_HEADER] = files[
            cl.SINGLE_ERROR_DIAG_OWNER_RUNTIME_HEADER
        ].replace(
            "const lp_load_diag_t *litenpu_rt_model_get_diag(",
            "lp_load_diag_t *litenpu_rt_model_get_diag(",
        )
        with _synthetic_tree(files) as root:
            hits = cl.scan_single_error_diag_owner(root)
        self._assert_rule_findings(
            hits, path=cl.SINGLE_ERROR_DIAG_OWNER_RUNTIME_HEADER,
            symbol="litenpu_rt_model_get_diag",
        )

    def test_01d_conversion_helper_cardinality_location_aliases_and_macros(self):
        clean = _single_error_clean_files()
        with _synthetic_tree(clean) as root:
            self.assertEqual(cl.scan_single_error_diag_owner(root), [])

        # Duplicate conversion helper definition in owner file.
        files = dict(clean)
        files["driver/common/litenpu_exec_error.c"] += textwrap.dedent(
            """
            void second_diag_convert(
                litenpu_load_diag_t *out,
                const lp_load_diag_t *in)
            {
                out->code = 0;
                if (in != NULL) {
                    out->section_id = in->section_id;
                }
            }
            """
        )
        with _synthetic_tree(files) as root:
            hits = cl.scan_single_error_diag_owner(root)
        self._assert_rule_findings(
            hits, path="driver/common/litenpu_exec_error.c"
        )
        self.assertIn("second_diag_convert", {v.symbol for v in hits})

        # Conversion helper defined in the wrong file (missing from exec_error.c).
        files = dict(clean)
        files["driver/common/litenpu_exec_error.c"] = '#include "litenpu_types.h"\n'
        files["driver/common/litenpu_model.c"] += textwrap.dedent(
            """
            void wrong_file_convert(
                litenpu_load_diag_t *out,
                const lp_load_diag_t *in)
            {
                out->code = 0;
                if (in != NULL) {
                    out->expected = in->expected;
                    out->actual = in->actual;
                    out->section_id = in->section_id;
                }
            }
            """
        )
        with _synthetic_tree(files) as root:
            hits = cl.scan_single_error_diag_owner(root)
        self._assert_rule_findings(
            hits, path="driver/common/litenpu_model.c", symbol="wrong_file_convert"
        )
        self.assertTrue(
            any(
                v.path == "driver/common/litenpu_exec_error.c"
                and v.symbol == "conversion_helper"
                for v in hits
            ),
            hits,
        )

        # Static duplicate/dead helper outside error.c (including getter-based copy helper).
        files = dict(clean)
        files["driver/common/litenpu_context.c"] += textwrap.dedent(
            """
            static void static_copy_helper(
                litenpu_load_diag_t *out,
                const litenpu_rt_model_t *rt)
            {
                const lp_load_diag_t *in = litenpu_rt_model_get_diag(rt);
                out->section_id = in->section_id;
                out->expected = in->expected;
                out->actual = in->actual;
            }
            static void static_fill_helper(litenpu_load_diag_t *out)
            {
                out->code = 0;
                out->cause = 0;
            }
            """
        )
        with _synthetic_tree(files) as root:
            hits = cl.scan_single_error_diag_owner(root)
        self._assert_rule_findings(
            hits, path="driver/common/litenpu_context.c"
        )
        symbols = {v.symbol for v in hits}
        self.assertIn("static_fill_helper", symbols)
        self.assertIn("static_copy_helper", symbols)

        # Static conversion helper in owner file still fails non-static public requirement.
        files = dict(clean)
        files["driver/common/litenpu_exec_error.c"] += textwrap.dedent(
            """
            static void hidden_convert(
                litenpu_load_diag_t *out,
                const lp_load_diag_t *in)
            {
                out->code = 0;
                if (in != NULL) {
                    out->expected = in->expected;
                }
            }
            """
        )
        with _synthetic_tree(files) as root:
            hits = cl.scan_single_error_diag_owner(root)
        self._assert_rule_findings(
            hits, path="driver/common/litenpu_exec_error.c", symbol="hidden_convert"
        )

        # Typedef aliases and multi-line macro aliases fail.
        files = dict(clean)
        files["driver/common/litenpu_model.c"] += textwrap.dedent(
            """
            typedef litenpu_load_diag_t sess_diag_alias_t;
            #define DIAG_FILL_ALIAS(out, in) \\
                litenpu_exec_error_load_diag_convert((out), (in), 0, 0)
            #define DIAG_TYPE_ALIAS \\
                litenpu_load_diag_t
            """
        )
        with _synthetic_tree(files) as root:
            hits = cl.scan_single_error_diag_owner(root)
        self._assert_rule_findings(
            hits, path="driver/common/litenpu_model.c"
        )
        symbols = {v.symbol for v in hits}
        self.assertIn("sess_diag_alias_t", symbols)
        self.assertIn("DIAG_FILL_ALIAS", symbols)
        self.assertIn("DIAG_TYPE_ALIAS", symbols)

        # Manifest tamper fails closed.
        bad_manifest = copy.deepcopy(cl.OWNERSHIP_MANIFEST)
        bad_manifest["single_error_diag_owner"]["activation"] = "P5.S3"
        with _synthetic_tree(clean) as root:
            hits = cl.scan_single_error_diag_owner(root, manifest=bad_manifest)
        self._assert_rule_findings(hits, path="tools/check_layers.py")

class TestOwnershipMetricsCLI(unittest.TestCase):
    def _minimal_clean_repo_files(self) -> dict[str, str]:
        return {
            "driver/common/litenpu_session.c": textwrap.dedent(
                """
                #include "litenpu_exec_core.h"
                int litenpu_session_run(void) { return litenpu_exec_core_run(); }
                int litenpu_session_run_async(void) { return litenpu_exec_core_run(); }
                int litenpu_session_poll(void) { return litenpu_exec_core_run(); }
                int litenpu_session_wait(void) { return litenpu_exec_core_run(); }
                int litenpu_session_cancel_async(void) { return litenpu_exec_core_run(); }
                int litenpu_session_run_batch(void) { return litenpu_exec_core_run(); }
                """
            ),
            "driver/common/litenpu_context.c": textwrap.dedent(
                """
                #include "litenpu_exec_core.h"
                int litenpu_context_run(void) { return litenpu_exec_core_run(); }
                int litenpu_context_run_async(void) { return litenpu_exec_core_run(); }
                int litenpu_context_poll(void) { return litenpu_exec_core_run(); }
                int litenpu_context_wait(void) { return litenpu_exec_core_run(); }
                int litenpu_context_cancel(void) { return litenpu_exec_core_run(); }
                int litenpu_context_run_batch(void) { return litenpu_exec_core_run(); }
                """
            ),
            "driver/common/litenpu_runner.c": textwrap.dedent(
                """
                int lp_probe_leaf(void) { return 0; }
                """
            ),
            "driver/include/internal/litenpu_session.h": textwrap.dedent(
                """
                #ifndef LITENPU_DRV_SESSION_H
                #define LITENPU_DRV_SESSION_H
                struct litenpu_session { litenpu_exec_core_t *core; bool owns_heap_struct; int32_t static_slot; };
                #endif
                """
            ),
            "driver/include/internal/litenpu_context.h": textwrap.dedent(
                """
                #ifndef LITENPU_DRV_CONTEXT_H
                #define LITENPU_DRV_CONTEXT_H
                struct litenpu_context { litenpu_exec_core_t *core; bool owns_heap_struct; int32_t static_slot; };
                #endif
                """
            ),
            "driver/common/litenpu_exec_core.c": textwrap.dedent(
                """
                #include "litenpu_exec_core.h"
                #include "litenpu_exec_core_internal.h"
                #include "litenpu_exec_core_private.h"
                int litenpu_exec_core_run(void) { return lp_probe_leaf(); }
                """
            ),
            "driver/common/litenpu_exec_io.c": textwrap.dedent(
                """
                #include "litenpu_exec_core.h"
                #include "litenpu_exec_core_internal.h"
                #include "litenpu_exec_io_internal.h"
                int litenpu_exec_io_probe(litenpu_exec_io_state_t *io) { return io->dyn_io_cap; }
                """
            ),
            "driver/common/litenpu_exec_shape_cache.c": '#include "litenpu_exec_core.h"\n',
            "driver/common/litenpu_exec_async.c": '#include "litenpu_exec_core.h"\n',
            "driver/common/litenpu_exec_error.c": textwrap.dedent(
                """
                #include "litenpu_exec_core.h"
                void litenpu_exec_error_load_diag_convert(
                    litenpu_load_diag_t *out,
                    const lp_load_diag_t *in,
                    int32_t rc,
                    litenpu_load_diag_cause_t cause)
                {
                    if (out == NULL) {
                        return;
                    }
                    litenpu_load_diag_init(out);
                    out->code = rc;
                    if (in != NULL) {
                        out->section_id = in->section_id;
                        out->expected = in->expected;
                        out->actual = in->actual;
                    }
                    out->cause = cause;
                }
                """
            ),
            "driver/include/internal/litenpu_runtime.h": _single_error_clean_files()[
                "driver/include/internal/litenpu_runtime.h"
            ],
            "driver/include/internal/litenpu_exec_core.h": "struct litenpu_exec_core;\ntypedef struct litenpu_exec_core litenpu_exec_core_t;\n",
            "driver/include/internal/litenpu_exec_core_internal.h": "struct litenpu_exec_core;\ntypedef struct litenpu_exec_core litenpu_exec_core_t;\n",
            "driver/include/internal/litenpu_exec_core_private.h": textwrap.dedent(
                """
                struct litenpu_exec_core {
                    litenpu_rt_model_t *model;
                    litenpu_exec_io_state_t *io;
                };
                """
            ),
            "driver/include/internal/litenpu_exec_io_internal.h": textwrap.dedent(
                """
                struct litenpu_exec_io_state {
                    litenpu_exec_io_ctx_state_t *ctx_io;
                    uint32_t dyn_io_cap;
                };
                """
            ),
            "driver/include/internal/litenpu_exec_shape_cache_internal.h": "int shape_cache_internal_placeholder;\n",
            "driver/include/internal/litenpu_exec_async_internal.h": "int async_internal_placeholder;\n",
            "driver/include/internal/litenpu_exec_error_internal.h": textwrap.dedent(
                """
                struct litenpu_exec_error_state {
                    char last_error[128];
                    char ctx_last_error[256];
                    uint32_t err_spin;
                };
                """
            ),
        }

    def test_00_cli_schema_determinism_and_success(self):
        with _synthetic_tree(self._minimal_clean_repo_files()) as root:
            first = _run_metrics(["--stage", "P5.S2", "--repo-root", str(root)])
            second = _run_metrics(["--stage", "P5.S2", "--repo-root", str(root)])
            self.assertEqual(first.returncode, 0, first.stderr)
            self.assertEqual(first.stdout, second.stdout, "output must be deterministic")
            payload = json.loads(first.stdout)
            expected_keys = {
                "schema_version", "stage", "base_commit", "head_commit",
                "active_metrics", "active_thresholds", "metrics", "violations",
                "include_closure_violations", "call_chains",
                "max_public_to_leaf_hops", "direct_bypass_calls",
                "unresolved_calls", "pending_legacy", "threshold_failures",
            }
            self.assertEqual(set(payload), expected_keys)
            self.assertEqual(payload["schema_version"], 1)
            self.assertEqual(payload["stage"], "P5.S2")
            self.assertEqual(
                payload["active_metrics"],
                ["cross_layer_private_field_accesses", "ownership_include_direction"],
            )
            self.assertEqual(
                payload["active_thresholds"],
                {"cross_layer_private_field_accesses": 0, "ownership_include_direction": 0},
            )
            self.assertEqual(payload["threshold_failures"], [])
            self.assertEqual(payload["violations"], [])
            self.assertEqual(payload["include_closure_violations"], [])
            self.assertEqual(payload["pending_legacy"], [])
            self.assertIsInstance(payload["metrics"], dict)
            self.assertIsInstance(payload["call_chains"], list)
            self.assertIsInstance(payload["unresolved_calls"], list)
            self.assertEqual(payload["max_public_to_leaf_hops"],
                             payload["metrics"]["call_chain_max_hops"])
            self.assertEqual(payload["direct_bypass_calls"],
                             payload["metrics"]["direct_bypass_calls"])
            out_path = root / "metrics.json"
            written = _run_metrics([
                "--stage", "P5.S2", "--repo-root", str(root), "--out", str(out_path)
            ])
            self.assertEqual(written.returncode, 0, written.stderr)
            self.assertEqual(written.stdout, "")
            self.assertEqual(json.loads(out_path.read_text(encoding="utf-8")), payload)

    def test_01_threshold_failure_rc1_still_writes_json(self):
        files = self._minimal_clean_repo_files()
        files["driver/common/litenpu_exec_core.c"] = textwrap.dedent(
            """
            #include "litenpu_exec_core.h"
            #include "litenpu_exec_core_internal.h"
            #include "litenpu_exec_core_private.h"
            int probe(litenpu_exec_io_state_t *io) { return io->ctx_io != 0; }
            """
        )
        with _synthetic_tree(files) as root:
            out_path = root / "failed.json"
            proc = _run_metrics([
                "--stage", "P5.S2", "--repo-root", str(root), "--out", str(out_path)
            ])
            self.assertEqual(proc.returncode, 1, proc.stderr)
            self.assertTrue(out_path.is_file())
            payload = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertTrue(payload["threshold_failures"])
            self.assertTrue(
                any(f.startswith("cross_layer_private_field_accesses:") for f in payload["threshold_failures"])
            )
            self.assertTrue(payload["violations"])
            self.assertTrue(all(
                v["rule"] == cl.RULE_OWNERSHIP_PRIVATE_FIELD_ACCESS for v in payload["violations"]
            ))

    def test_02_repo_p5s2_metrics_gate(self):
        from tools import ownership_metrics as om
        payload = om.build_metrics_payload("P5.S2", repo_root=cl.REPO_ROOT)
        self.assertEqual(payload["stage"], "P5.S2")
        self.assertEqual(
            payload["active_metrics"],
            ["cross_layer_private_field_accesses", "ownership_include_direction"],
        )
        self.assertEqual(payload["active_thresholds"], {
            "cross_layer_private_field_accesses": 0,
            "ownership_include_direction": 0,
        })
        self.assertEqual(payload["threshold_failures"], [])
        self.assertEqual(payload["violations"], [])
        self.assertEqual(payload["metrics"]["cross_layer_private_field_accesses"], 0)
        self.assertEqual(payload["metrics"]["ownership_include_direction"], 0)
        self.assertTrue(all(c["complete"] for c in payload["call_chains"]))

        p53 = om.build_metrics_payload("P5.S3", repo_root=cl.REPO_ROOT)
        self.assertEqual(p53["stage"], "P5.S3")
        self.assertEqual(
            p53["active_metrics"],
            [
                "cross_layer_private_field_accesses",
                "ownership_include_direction",
                "session_shell_violations",
            ],
        )
        self.assertEqual(p53["active_thresholds"], {
            "cross_layer_private_field_accesses": 0,
            "ownership_include_direction": 0,
            "session_shell_violations": 0,
        })
        self.assertEqual(p53["threshold_failures"], [])
        self.assertEqual(p53["violations"], [])
        self.assertEqual(p53["metrics"]["cross_layer_private_field_accesses"], 0)
        self.assertEqual(p53["metrics"]["ownership_include_direction"], 0)
        self.assertEqual(p53["metrics"]["session_shell_violations"], 0)
        self.assertNotIn("single_error_diag_owner_failures", p53["active_metrics"])
        self.assertTrue(all(c["complete"] for c in p53["call_chains"]))

        expected_s4_metrics = [
            "call_chain_max_hops",
            "cross_layer_private_field_accesses",
            "direct_bypass_calls",
            "last_error_storage_declarations",
            "ownership_include_direction",
            "representative_call_chains_incomplete",
            "session_shell_violations",
            "single_error_diag_owner_failures",
        ]
        expected_s4_thresholds = {
            "call_chain_max_hops": 3,
            "cross_layer_private_field_accesses": 0,
            "direct_bypass_calls": 0,
            "last_error_storage_declarations": 1,
            "ownership_include_direction": 0,
            "representative_call_chains_incomplete": 0,
            "session_shell_violations": 0,
            "single_error_diag_owner_failures": 0,
        }
        for stage in ("P5.S4", "P5"):
            with self.subTest(stage=stage):
                p54 = om.build_metrics_payload(stage, repo_root=cl.REPO_ROOT)
                self.assertEqual(p54["stage"], stage)
                self.assertEqual(p54["active_metrics"], expected_s4_metrics)
                self.assertEqual(p54["active_thresholds"], expected_s4_thresholds)
                self.assertEqual(p54["threshold_failures"], [])
                self.assertEqual(p54["violations"], [])
                self.assertEqual(
                    p54["metrics"]["single_error_diag_owner_failures"], 0
                )
                self.assertEqual(
                    p54["metrics"]["last_error_storage_declarations"], 1
                )
                self.assertEqual(
                    p54["metrics"]["single_error_diag_owner_conversion_helpers"], 1
                )
                self.assertEqual(p54["metrics"]["session_shell_violations"], 0)
                self.assertEqual(
                    p54["metrics"]["cross_layer_private_field_accesses"], 0
                )
                self.assertEqual(
                    p54["metrics"]["ownership_include_direction"], 0
                )
                self.assertEqual(p54["metrics"]["call_chain_hop_baseline"], 3)
                self.assertLessEqual(p54["metrics"]["call_chain_max_hops"], 3)
                self.assertEqual(p54["metrics"]["direct_bypass_calls"], 0)
                self.assertEqual(
                    p54["metrics"]["representative_call_chains_incomplete"], 0
                )
                self.assertTrue(all(c["complete"] for c in p54["call_chains"]))

    def test_03_stage_cli_validation_and_future_no_fake_pass(self):
        for bad_stage in ("P5.S1", "P9.S1", "unknown"):
            with self.subTest(stage=bad_stage):
                proc = _run_metrics(["--stage", bad_stage])
                self.assertEqual(proc.returncode, 2, proc.stdout + proc.stderr)

        with _synthetic_tree(self._minimal_clean_repo_files()) as root:
            p53 = _run_metrics(["--stage", "P5.S3", "--repo-root", str(root)])
            self.assertEqual(p53.returncode, 0, p53.stderr)
            payload53 = json.loads(p53.stdout)
            self.assertEqual(
                payload53["active_metrics"],
                [
                    "cross_layer_private_field_accesses",
                    "ownership_include_direction",
                    "session_shell_violations",
                ],
            )
            self.assertEqual(payload53["active_thresholds"], {
                "cross_layer_private_field_accesses": 0,
                "ownership_include_direction": 0,
                "session_shell_violations": 0,
            })
            self.assertEqual(payload53["threshold_failures"], [])
            self.assertEqual(payload53["metrics"]["session_shell_violations"], 0)
            self.assertNotIn("single_error_diag_owner_failures", payload53["active_metrics"])
            self.assertIsNone(payload53["metrics"]["validator_submodule_violations"])

            future = _run_metrics(["--stage", "P10.S1", "--repo-root", str(root)])
            self.assertEqual(future.returncode, 1, future.stderr)
            payload = json.loads(future.stdout)
            self.assertEqual(payload["stage"], "P10.S1")
            self.assertTrue(payload["threshold_failures"])
            self.assertTrue(any(
                f.startswith("metric_not_implemented:") for f in payload["threshold_failures"]
            ))

    def test_04_p5s3_session_shell_activation_fields_macros_calls_allowlist(self):
        from tools import ownership_metrics as om

        clean = self._minimal_clean_repo_files()

        def mutate_field(files: dict[str, str]) -> None:
            files["driver/include/internal/litenpu_session.h"] = files[
                "driver/include/internal/litenpu_session.h"
            ].replace(
                "int32_t static_slot; };",
                "int32_t static_slot; litenpu_runner_t *runner; };",
            )

        def mutate_context_field(files: dict[str, str]) -> None:
            files["driver/include/internal/litenpu_context.h"] = files[
                "driver/include/internal/litenpu_context.h"
            ].replace(
                "int32_t static_slot; };",
                "int32_t static_slot; litenpu_tensor_view_t *in_views; };",
            )

        def mutate_macro(files: dict[str, str]) -> None:
            files["driver/include/internal/litenpu_session.h"] = (
                "#define SHELL_CALL(x) litenpu_session_run(x)\n"
                + files["driver/include/internal/litenpu_session.h"]
            )

        def mutate_direct_call(files: dict[str, str]) -> None:
            files["driver/common/litenpu_session.c"] = files[
                "driver/common/litenpu_session.c"
            ].replace(
                "int litenpu_session_run(void) { return litenpu_exec_core_run(); }",
                "int litenpu_session_run(litenpu_session_t *sess) "
                "{ litenpu_runner_run(sess->core); return 0; }",
            )

        def mutate_allowlist(files: dict[str, str]) -> None:
            files["driver/include/internal/litenpu_session_internal.h"] = ""
            files["driver/common/litenpu_session_io.c"] = "int legacy;\n"

        mutations = {
            "field": mutate_field,
            "context_field": mutate_context_field,
            "macro": mutate_macro,
            "direct_call": mutate_direct_call,
            "allowlist": mutate_allowlist,
        }
        for label, mutate in mutations.items():
            with self.subTest(category=label):
                files = dict(clean)
                mutate(files)
                with _synthetic_tree(files) as root:
                    # P5.S2 behavior stays unchanged: shell output is informational only.
                    p52 = om.build_metrics_payload("P5.S2", repo_root=root)
                    self.assertEqual(p52["threshold_failures"], [])
                    self.assertEqual(p52["violations"], [])
                    self.assertEqual(
                        p52["active_metrics"],
                        [
                            "cross_layer_private_field_accesses",
                            "ownership_include_direction",
                        ],
                    )
                    self.assertGreaterEqual(p52["metrics"]["session_shell_violations"], 1)

                    p53 = om.build_metrics_payload("P5.S3", repo_root=root)
                    self.assertEqual(
                        p53["active_metrics"],
                        [
                            "cross_layer_private_field_accesses",
                            "ownership_include_direction",
                            "session_shell_violations",
                        ],
                    )
                    self.assertTrue(
                        any(
                            failure.startswith("session_shell_violations:")
                            for failure in p53["threshold_failures"]
                        ),
                        p53["threshold_failures"],
                    )
                    self.assertTrue(any(
                        v["rule"] == cl.RULE_SESSION_SHELL_OWNERSHIP
                        for v in p53["violations"]
                    ), p53["violations"])
                    # P5.S3 still must not activate S4 single-error metrics.
                    self.assertNotIn(
                        "single_error_diag_owner_failures", p53["active_metrics"]
                    )

        files = dict(clean)
        mutate_macro(files)
        with _synthetic_tree(files) as root:
            out_path = root / "p5s3_failed.json"
            proc = _run_metrics([
                "--stage", "P5.S3", "--repo-root", str(root), "--out", str(out_path),
            ])
            self.assertEqual(proc.returncode, 1, proc.stderr)
            self.assertTrue(out_path.is_file())
            payload = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertTrue(payload["threshold_failures"])
            self.assertTrue(any(
                v["rule"] == cl.RULE_SESSION_SHELL_OWNERSHIP
                for v in payload["violations"]
            ))


class TestOwnershipMetricsP5S4Activation(unittest.TestCase):
    def _clean_files(self) -> dict[str, str]:
        return TestOwnershipMetricsCLI()._minimal_clean_repo_files()

    def test_00_p5s4_and_p5_clean_activation_determinism(self):
        from tools import ownership_metrics as om

        expected_s4_metrics = [
            "call_chain_max_hops",
            "cross_layer_private_field_accesses",
            "direct_bypass_calls",
            "last_error_storage_declarations",
            "ownership_include_direction",
            "representative_call_chains_incomplete",
            "session_shell_violations",
            "single_error_diag_owner_failures",
        ]
        expected_s4_thresholds = {
            "call_chain_max_hops": 3,
            "cross_layer_private_field_accesses": 0,
            "direct_bypass_calls": 0,
            "last_error_storage_declarations": 1,
            "ownership_include_direction": 0,
            "representative_call_chains_incomplete": 0,
            "session_shell_violations": 0,
            "single_error_diag_owner_failures": 0,
        }
        with _synthetic_tree(self._clean_files()) as root:
            first = _run_metrics(["--stage", "P5.S4", "--repo-root", str(root)])
            second = _run_metrics(["--stage", "P5.S4", "--repo-root", str(root)])
            self.assertEqual(first.returncode, 0, first.stderr)
            self.assertEqual(first.stdout, second.stdout, "deterministic P5.S4 JSON")
            payload = json.loads(first.stdout)
            self.assertEqual(payload["stage"], "P5.S4")
            self.assertEqual(payload["active_metrics"], expected_s4_metrics)
            self.assertEqual(payload["active_thresholds"], expected_s4_thresholds)
            self.assertEqual(payload["threshold_failures"], [])
            self.assertEqual(payload["violations"], [])
            self.assertEqual(
                payload["metrics"]["single_error_diag_owner_failures"], 0
            )
            self.assertEqual(
                payload["metrics"]["last_error_storage_declarations"], 1
            )
            self.assertEqual(
                payload["metrics"]["single_error_diag_owner_conversion_helpers"], 1
            )
            self.assertEqual(payload["metrics"]["call_chain_hop_baseline"], 3)
            self.assertEqual(payload["metrics"]["call_chain_max_hops"], 2)
            self.assertEqual(payload["metrics"]["direct_bypass_calls"], 0)
            self.assertEqual(
                payload["metrics"]["representative_call_chains_incomplete"], 0
            )
            self.assertTrue(all(c["complete"] for c in payload["call_chains"]))

            # P5 phase exit uses the same active P5 metric set/thresholds.
            p5 = _run_metrics(["--stage", "P5", "--repo-root", str(root)])
            self.assertEqual(p5.returncode, 0, p5.stderr)
            payload5 = json.loads(p5.stdout)
            self.assertEqual(payload5["stage"], "P5")
            self.assertEqual(payload5["active_metrics"], expected_s4_metrics)
            self.assertEqual(payload5["active_thresholds"], expected_s4_thresholds)
            self.assertEqual(payload5["threshold_failures"], [])
            self.assertEqual(payload5["violations"], [])

            # P5.S2/P5.S3 activation stays unchanged (single-error metric informational).
            for stage, active, thresholds in (
                (
                    "P5.S2",
                    ["cross_layer_private_field_accesses", "ownership_include_direction"],
                    {"cross_layer_private_field_accesses": 0, "ownership_include_direction": 0},
                ),
                (
                    "P5.S3",
                    [
                        "cross_layer_private_field_accesses",
                        "ownership_include_direction",
                        "session_shell_violations",
                    ],
                    {
                        "cross_layer_private_field_accesses": 0,
                        "ownership_include_direction": 0,
                        "session_shell_violations": 0,
                    },
                ),
            ):
                with self.subTest(stage=stage):
                    proc = _run_metrics(["--stage", stage, "--repo-root", str(root)])
                    self.assertEqual(proc.returncode, 0, proc.stderr)
                    earlier = json.loads(proc.stdout)
                    self.assertEqual(earlier["active_metrics"], active)
                    self.assertEqual(earlier["active_thresholds"], thresholds)
                    self.assertEqual(earlier["threshold_failures"], [])
                    self.assertEqual(earlier["violations"], [])
                    self.assertNotIn(
                        "single_error_diag_owner_failures", earlier["active_metrics"]
                    )
                    self.assertEqual(
                        earlier["metrics"]["single_error_diag_owner_failures"], 0
                    )
            del om  # imported for shared metrics module visibility

    def test_01_p5s4_mutations_fail_closed_while_p5s2_p5s3_stay_inactive(self):
        from tools import ownership_metrics as om

        def mutate_duplicate_last_error(files: dict[str, str]) -> None:
            files["driver/common/litenpu_runner.c"] += (
                "\nstatic char last_error[64];\n"
            )

        def mutate_missing_last_error(files: dict[str, str]) -> None:
            rel = cl.SINGLE_ERROR_DIAG_OWNER_ERROR_HEADER
            files[rel] = files[rel].replace("    char last_error[128];\n", "")

        def mutate_public_diag_field(files: dict[str, str]) -> None:
            files["driver/common/litenpu_runner.c"] += (
                "\nstruct litenpu_runner_probe { litenpu_load_diag_t diag; };\n"
            )

        def mutate_duplicate_helper(files: dict[str, str]) -> None:
            files["driver/common/litenpu_exec_error.c"] += textwrap.dedent(
                """
                void second_diag_convert(
                    litenpu_load_diag_t *out,
                    const lp_load_diag_t *in)
                {
                    out->code = 0;
                    if (in != NULL) {
                        out->section_id = in->section_id;
                    }
                }
                """
            )

        def mutate_wrong_file_helper(files: dict[str, str]) -> None:
            files["driver/common/litenpu_exec_error.c"] = '#include "litenpu_types.h"\n'
            files["driver/common/litenpu_model.c"] = textwrap.dedent(
                """
                void wrong_diag_convert(
                    litenpu_load_diag_t *out,
                    const lp_load_diag_t *in)
                {
                    out->code = 0;
                    if (in != NULL) {
                        out->expected = in->expected;
                        out->actual = in->actual;
                        out->section_id = in->section_id;
                    }
                }
                """
            )

        def mutate_runtime_extra_diag_field(files: dict[str, str]) -> None:
            rel = cl.SINGLE_ERROR_DIAG_OWNER_RUNTIME_HEADER
            files[rel] = files[rel].replace(
                "    lp_load_diag_t load_diag;\n",
                "    lp_load_diag_t load_diag;\n    lp_load_diag_t diag_copy;\n",
            )

        cases = {
            "duplicate_last_error": mutate_duplicate_last_error,
            "missing_last_error": mutate_missing_last_error,
            "public_diag_field": mutate_public_diag_field,
            "duplicate_helper": mutate_duplicate_helper,
            "wrong_file_helper": mutate_wrong_file_helper,
            "runtime_extra_diag_field": mutate_runtime_extra_diag_field,
        }
        for label, mutate in cases.items():
            with self.subTest(case=label):
                files = self._clean_files()
                mutate(files)
                with _synthetic_tree(files) as root:
                    # Earlier stages do not activate single-error thresholds/violations.
                    p52 = om.build_metrics_payload("P5.S2", repo_root=root)
                    self.assertEqual(p52["threshold_failures"], [], label)
                    self.assertEqual(p52["violations"], [], label)
                    self.assertEqual(
                        p52["active_metrics"],
                        ["cross_layer_private_field_accesses", "ownership_include_direction"],
                    )
                    self.assertGreaterEqual(
                        p52["metrics"]["single_error_diag_owner_failures"], 1
                    )
                    p53 = om.build_metrics_payload("P5.S3", repo_root=root)
                    self.assertEqual(p53["threshold_failures"], [], label)
                    self.assertEqual(p53["violations"], [], label)
                    self.assertEqual(
                        p53["active_metrics"],
                        [
                            "cross_layer_private_field_accesses",
                            "ownership_include_direction",
                            "session_shell_violations",
                        ],
                    )
                    self.assertNotIn(
                        "single_error_diag_owner_failures", p53["active_metrics"]
                    )
                    self.assertGreaterEqual(
                        p53["metrics"]["single_error_diag_owner_failures"], 1
                    )

                    for stage in ("P5.S4", "P5"):
                        p54 = om.build_metrics_payload(stage, repo_root=root)
                        self.assertIn(
                            "single_error_diag_owner_failures", p54["active_metrics"]
                        )
                        self.assertTrue(any(
                            failure.startswith("single_error_diag_owner_failures:")
                            for failure in p54["threshold_failures"]
                        ), (label, p54["threshold_failures"]))
                        self.assertTrue(any(
                            v["rule"] == cl.RULE_SINGLE_ERROR_DIAG_OWNER
                            for v in p54["violations"]
                        ), (label, p54["violations"]))
                        if label in ("duplicate_last_error", "missing_last_error"):
                            self.assertTrue(any(
                                failure.startswith("last_error_storage_declarations:")
                                for failure in p54["threshold_failures"]
                            ), (label, p54["threshold_failures"]))

        # CLI failure still writes JSON and returns rc=1 for P5.S4.
        files = self._clean_files()
        mutate_duplicate_helper(files)
        with _synthetic_tree(files) as root:
            out_path = root / "p5s4_failed.json"
            proc = _run_metrics([
                "--stage", "P5.S4", "--repo-root", str(root), "--out", str(out_path),
            ])
            self.assertEqual(proc.returncode, 1, proc.stderr)
            self.assertTrue(out_path.is_file())
            payload = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertTrue(payload["threshold_failures"])
            self.assertTrue(any(
                v["rule"] == cl.RULE_SINGLE_ERROR_DIAG_OWNER
                for v in payload["violations"]
            ))


class TestKernelCoreModelPrefixGuards(unittest.TestCase):
    def test_00_kernel_forbidden_lists_include_all_core_split_files(self):
        new_basenames = tuple(sorted({
            *(
                path.split("/")[-1]
                for path in cl.CORE_OWNER_FILES
            ),
            *(
                header
                for header in cl.OWNERSHIP_MANIFEST["restricted_private_headers"]
                if header.startswith("litenpu_exec_") or header == "litenpu_model_internal.h"
            ),
        }))
        for name in new_basenames:
            self.assertIn(name, cl.KERNEL_CORE_FORBIDDEN_COMMON_BASENAMES)
            self.assertIn(name, cl.KERNEL_BUS_FORBIDDEN_COMMON_BASENAMES)
        for path in cl.CORE_OWNER_FILES:
            self.assertIn(path.split("/")[-1], cl._KNOWN_COMMON_SRC)
        probe = "".join(f'#include "{name}"\n' for name in new_basenames)
        core_hits = cl.scan_kernel_core_source("driver/kernel/core/probe.c", probe)
        bus_hits = cl.scan_kernel_bus_source("driver/kernel/bus/probe.c", probe)
        expected = set(new_basenames)
        self.assertEqual(
            {v.symbol for v in core_hits if v.rule == cl.RULE_KERNEL_CORE_USERSPACE_INCLUDE},
            expected,
        )
        self.assertEqual(
            {v.symbol for v in bus_hits if v.rule == cl.RULE_KERNEL_BUS_USERSPACE_INCLUDE},
            expected,
        )


if __name__ == "__main__":
    unittest.main()
