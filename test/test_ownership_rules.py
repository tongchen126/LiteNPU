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
_RUNTIME_OWNER_REL = "driver/common/" + "litenpu_runtime.c"
_RUNTIME_DIAG_REL = "driver/common/" + "litenpu_runtime_diag.c"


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


def _run_metrics(args: list[str], cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(cl.REPO_ROOT / "tools" / "ownership_metrics.py"), *args],
        cwd=str(cwd or cl.REPO_ROOT),
        text=True,
        capture_output=True,
        check=False,
    )


# Test-local cache for immutable real-repo ownership metrics payloads only.
# Synthetic fixture roots are never cached (mutation tests must see fresh state).
_REAL_REPO_ROOT = cl.REPO_ROOT.resolve()
_METRICS_PAYLOAD_CACHE: dict[tuple[Path, str], dict] = {}


def _real_repo_metrics_payload(stage: str) -> dict:
    from tools import ownership_metrics as om

    key = (_REAL_REPO_ROOT, stage)
    if key not in _METRICS_PAYLOAD_CACHE:
        _METRICS_PAYLOAD_CACHE[key] = om.build_metrics_payload(
            stage, repo_root=_REAL_REPO_ROOT
        )
    return copy.deepcopy(_METRICS_PAYLOAD_CACHE[key])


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


def _runtime_contract_header_text() -> str:
    spec = cl.OWNERSHIP_MANIFEST["private_structs"]
    lines = ["#ifndef LITENPU_DRV_RUNTIME_H", "#define LITENPU_DRV_RUNTIME_H"]
    for key in cl.RUNTIME_CALLER_ALLOCATED_STRUCTS:
        tag = spec[key]["struct_tag"]
        lines.append(f"typedef struct {tag} {{")
        for field in spec[key]["fields"]:
            field_type = "lp_load_diag_t" if field in ("load_diag", "diag") else "uint32_t"
            lines.append(f"    {field_type} {field};")
        lines.append(f"}} {key};")
    lines.append("typedef struct litenpu_rt_workspace_cfg {")
    lines.append("    lp_load_diag_t *diag_out;")
    lines.append("} litenpu_rt_workspace_cfg_t;")
    for group in sorted(cl.RUNTIME_CALLER_ALLOCATED_REQUIRED_ACCESSORS):
        for name in cl.RUNTIME_CALLER_ALLOCATED_REQUIRED_ACCESSORS[group]:
            lines.append(f"void {name}(void);")
    lines.append("#endif")
    return "\n".join(lines) + "\n"


def _runtime_contract_impl_text() -> str:
    lines = ['#include "litenpu_runtime.h"']
    for group in sorted(cl.RUNTIME_CALLER_ALLOCATED_REQUIRED_ACCESSORS):
        for name in cl.RUNTIME_CALLER_ALLOCATED_REQUIRED_ACCESSORS[group]:
            lines.append(f"void {name}(void) {{ }}")
    return "\n".join(lines) + "\n"


def _runtime_clean_files(files: dict[str, str]) -> dict[str, str]:
    out = dict(files)
    out[cl.RUNTIME_CALLER_ALLOCATED_HEADER] = _runtime_contract_header_text()
    out[cl.RUNTIME_CALLER_ALLOCATED_IMPL] = _runtime_contract_impl_text()
    return out


def _operator_parity_clean_files() -> dict[str, str]:
    """Return the real operator-registry parity surface as a synthetic fixture mapping."""
    return {
        rel: (cl.REPO_ROOT / rel).read_text(encoding="utf-8")
        for rel in cl._OPERATOR_PARITY_REQUIRED_FILES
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
        self.assertIn("reloc_binding", owner_groups)
        self.assertEqual(
            owner_groups["reloc_binding"],
            frozenset({"driver/common/litenpu_reloc_binding.c"}),
        )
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
            "litenpu_reloc.h", "litenpu_runtime.h", "litenpu_reloc_binding.h",
            "litenpu_plan_loader.h", "litenpu_plan_loader_internal.h",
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
            "litenpu_runner_internal.h", "litenpu_runner_private.h",
            "litenpu_plan_validator_internal.h",
        ):
            self.assertIn(header, restricted)
        self.assertEqual(
            restricted["litenpu_plan_validator_internal.h"]["allowed"],
            frozenset(cl.VALIDATOR_OWNER_FILES),
        )
        self.assertEqual(
            restricted["litenpu_plan_validator_internal.h"]["activation"],
            "P8.S4",
        )
        self.assertTrue(
            restricted["litenpu_plan_validator_internal.h"]["declaration_only"]
        )
        self.assertEqual(
            restricted["litenpu_exec_core_internal.h"]["allowed"],
            frozenset(cl.CORE_OWNER_FILES),
        )
        self.assertEqual(
            restricted["litenpu_exec_io_internal.h"]["allowed"],
            frozenset({"driver/common/litenpu_exec_io.c"}),
        )
        # P6.S1 runner split ownership/header matrix: all split modules belong to the
        # single `runner` owner group; private layout header is runner-owner-only, while
        # the declaration-only helper header also serves the existing core callers.
        self.assertEqual(
            set(owner_groups["runner"]),
            set(cl.RUNNER_OWNER_FILES),
        )
        for rel in cl.RUNNER_OWNER_FILES:
            self.assertEqual(cl.ownership_owner_group(rel), "runner", rel)
        self.assertEqual(
            restricted["litenpu_runner_private.h"]["allowed"],
            frozenset(cl.RUNNER_OWNER_FILES),
        )
        self.assertTrue(restricted["litenpu_runner_private.h"]["declaration_only"])
        self.assertTrue(restricted["litenpu_runner_private.h"]["allow_type_definitions"])
        self.assertEqual(
            restricted["litenpu_runner_internal.h"]["allowed"],
            frozenset((
                *cl.RUNNER_OWNER_FILES,
                *cl.RUNNER_INTERNAL_HEADER_CORE_CALLERS,
            )),
        )
        self.assertEqual(
            restricted["litenpu_runner_internal.h"]["allowed_headers"],
            frozenset({cl.RUNNER_PRIVATE_HEADER}),
        )
        self.assertTrue(restricted["litenpu_runner_internal.h"]["declaration_only"])
        self.assertEqual(
            manifest["private_structs"]["litenpu_runner_t"]["header"],
            cl.RUNNER_PRIVATE_HEADER,
        )
        # P6.S2 runtime caller-allocated contract (H1): complete types remain in the
        # shared internal runtime header; narrow accessors/mutators are declared there
        # and implemented by the runtime owner; fields are split into accessor-backed
        # readonly views vs owner-private mutable state.
        runtime_contract = manifest["runtime_caller_allocated"]
        self.assertEqual(runtime_contract["activation"], "P6.S2")
        self.assertEqual(runtime_contract["owner_group"], "runtime")
        self.assertEqual(
            runtime_contract["header"], cl.RUNTIME_CALLER_ALLOCATED_HEADER
        )
        self.assertEqual(
            runtime_contract["implementation"], cl.RUNTIME_CALLER_ALLOCATED_IMPL
        )
        self.assertTrue(runtime_contract["shared_header"])
        self.assertEqual(
            tuple(runtime_contract["complete_type_structs"]),
            cl.RUNTIME_CALLER_ALLOCATED_STRUCTS,
        )
        self.assertEqual(
            {
                group: tuple(names)
                for group, names in runtime_contract["required_accessors"].items()
            },
            {
                group: tuple(names)
                for group, names in cl.RUNTIME_CALLER_ALLOCATED_REQUIRED_ACCESSORS.items()
            },
        )
        self.assertIn(_RUNTIME_OWNER_REL, owner_groups["runtime"])
        self.assertIn(_RUNTIME_DIAG_REL, owner_groups["runtime"])
        self.assertIn("litenpu_runtime.h", shared)
        self.assertNotIn(
            "litenpu_runtime.h", manifest["restricted_private_headers"]
        )
        self.assertEqual(
            cl.ownership_runtime_caller_allocated_contract_failures(cl.REPO_ROOT),
            [],
        )
        runtime_h_text = (
            cl.REPO_ROOT / cl.RUNTIME_CALLER_ALLOCATED_HEADER
        ).read_text(encoding="utf-8")
        parsed_runtime_h = {
            d["typedef"]: d for d in cl.parse_c_struct_definitions(runtime_h_text)
        }
        runtime_readonly = {
            "litenpu_rt_sync_state_t": {
                "bind_epoch_seen", "bind_version", "mutation_generation",
                "bind_slot_count", "bind_valid", "bind_epoch_valid",
                "slot_bo", "slot_generation", "cache_bind_version",
                "range_used", "cache", "ranges",
            },
            "litenpu_rt_model_t": {
                "dev", "loaded", "constants_meta", "pkg_blob", "pkg_bytes",
                "caps", "core_id", "preferred_core", "load_diag",
                "num_inputs", "num_outputs", "inputs", "outputs",
                "slot_count", "onchip_required_bytes",
                "model_bo_required_bytes", "load_available_bytes",
                "plan_cache_pool_slot", "plan_cache_heap_allocated",
                "shared_templates", "shared_templates_bytes",
                "shared_templates_pool_slot", "shared_templates_state",
                "initialized",
            },
            "litenpu_rt_workspace_t": {
                "dev", "model", "preferred_core", "core_id", "caps",
                "slot_count", "bo_epoch_seen", "required_bytes",
                "available_bytes", "onchip_required_bytes",
                "onchip_available_bytes", "device_required_bytes",
                "onchip_reserved_bytes", "onchip_remaining_bytes",
                "onchip_fallback_bytes", "onchip_fallback_slot_bytes",
                "onchip_fallback_mask", "onchip_ddr_fallback",
                "onchip_extra_skipped", "allow_onchip_ddr_fallback",
                "onchip_extra_bo", "onchip_extra_generation", "scratch",
                "scratch_bytes", "scratch_required_bytes",
                "scratch_heap_allocated", "bo_epoch_valid",
                "lifecycle_state", "onchip_owner_id", "diag",
                "initialized", "onchip_owner_epoch", "sync_state",
            },
        }
        for key, expected_readonly in runtime_readonly.items():
            spec = structs[key]
            self.assertEqual(spec["owner_group"], "runtime", key)
            self.assertEqual(
                spec["header"], cl.RUNTIME_CALLER_ALLOCATED_HEADER, key
            )
            self.assertIn(key, parsed_runtime_h, key)
            self.assertTrue(parsed_runtime_h[key]["fields"], key)
            self.assertEqual(
                set(spec["readonly_fields"]), expected_readonly, key
            )
            self.assertEqual(
                set(spec["fields"]) - expected_readonly,
                {
                    "litenpu_rt_sync_state_t": set(),
                    "litenpu_rt_model_t": {
                        "owned_blob", "static_inputs", "static_outputs",
                        "io_heap_allocated", "slots_static", "slots_dyn",
                        "slots_heap_allocated",
                    },
                    "litenpu_rt_workspace_t": {
                        "lifecycle_reserved", "slots_static", "slots_dyn",
                        "slots_heap_allocated",
                    },
                }[key],
                key,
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
            "driver/include/internal/litenpu_runner_internal.h",
            "driver/include/internal/litenpu_runner_private.h",
        ):
            self.assertEqual(
                cl._ownership_header_body_violations(
                    rel, (cl.REPO_ROOT / rel).read_text(encoding="utf-8"),
                    stage="P6.S1",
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

    def test_00aa_p7s1_reloc_binding_helper_registration_and_kernel_shared_scope(self):
        manifest = cl.OWNERSHIP_MANIFEST
        rel = "driver/common/litenpu_reloc_binding.c"
        hdr = "driver/include/internal/litenpu_reloc_binding.h"
        self.assertEqual(cl.ownership_owner_group(rel), "reloc_binding")
        self.assertIn(rel, manifest["owner_groups"]["reloc_binding"])
        self.assertEqual(cl.OWNERSHIP_GROUP_ACTIVATION["reloc_binding"], "P7.S1")
        self.assertEqual(manifest["group_activation"]["reloc_binding"], "P7.S1")
        section = manifest["reloc_binding_helper"]
        self.assertEqual(section["activation"], "P7.S1")
        self.assertEqual(section["owner_group"], "reloc_binding")
        self.assertEqual(section["implementation"], rel)
        self.assertEqual(section["header"], hdr)
        self.assertTrue(section["kernel_shared"])
        self.assertIn("litenpu_reloc_binding.h", manifest["shared_headers"])
        self.assertNotIn("litenpu_reloc_binding.h", manifest["restricted_private_headers"])
        self.assertIn("litenpu_reloc_binding.c", cl._KNOWN_COMMON_SRC)
        for name in ("litenpu_reloc_binding.c", "litenpu_reloc_binding.h"):
            self.assertIn(name, cl.KERNEL_SHARED_COMMON_BASENAMES)
            self.assertNotIn(name, cl.KERNEL_CORE_FORBIDDEN_COMMON_BASENAMES)
            self.assertNotIn(name, cl.KERNEL_BUS_FORBIDDEN_COMMON_BASENAMES)
        self.assertTrue((cl.REPO_ROOT / rel).is_file())
        self.assertTrue((cl.REPO_ROOT / hdr).is_file())
        sources_mk = (cl.REPO_ROOT / "driver" / "sources.mk").read_text(encoding="utf-8")
        kernel_shared = sources_mk.split(
            "LITENPU_DRIVER_KERNEL_SHARED_SRCS :=", 1
        )[1].split("LITENPU_DRIVER_KERNEL_SHARED_HDRS", 1)[0]
        self.assertIn("common/litenpu_reloc_binding.c", kernel_shared)
        # Kernel core/bus may explicitly include the shared reloc/binding helper
        # header, while an arbitrary other common header/user-space source stays rejected.
        for scanner, rel_path, rule in (
            (
                cl.scan_kernel_core_source,
                "driver/kernel/core/probe.c",
                cl.RULE_KERNEL_CORE_USERSPACE_INCLUDE,
            ),
            (
                cl.scan_kernel_bus_source,
                "driver/kernel/bus/probe.c",
                cl.RULE_KERNEL_BUS_USERSPACE_INCLUDE,
            ),
        ):
            self.assertEqual(
                scanner(rel_path, '#include "litenpu_reloc_binding.h"\n'), []
            )
            hits = scanner(
                rel_path,
                '#include "litenpu_reloc_binding.h"\n'
                '#include "../../common/litenpu_runner.c"\n',
            )
            self.assertTrue(
                hits and all(v.rule == rule for v in hits), hits
            )

    def test_00ab_p7s2_kernel_userspace_boundary_manifest_and_scanners(self):
        manifest = cl.OWNERSHIP_MANIFEST
        section = manifest["kernel_shared"]
        self.assertEqual(section["activation"], "P7.S2")
        self.assertEqual(tuple(section["owner_groups"]), ("kernel_core", "kernel_bus"))
        self.assertEqual(
            frozenset(section["allowed_sources"]),
            cl.KERNEL_SHARED_ALLOWED_SOURCES,
        )
        self.assertEqual(
            frozenset(section["allowed_common_headers"]),
            cl.KERNEL_SHARED_ALLOWED_COMMON_HEADERS,
        )
        self.assertEqual(
            frozenset(section["allowed_internal_headers"]),
            cl.KERNEL_SHARED_ALLOWED_INTERNAL_HEADERS,
        )
        self.assertEqual(
            frozenset(section["allowed_direct_headers"]),
            cl.KERNEL_SHARED_ALLOWED_DIRECT_HEADERS,
        )
        self.assertEqual(
            frozenset(section["allowed_bus_direct_headers"]),
            cl.KERNEL_SHARED_ALLOWED_BUS_DIRECT_HEADERS,
        )
        self.assertEqual(cl.ownership_kernel_shared_contract_failures(), [])
        for group in ("kernel_core", "kernel_bus", "scheduler"):
            self.assertEqual(cl.OWNERSHIP_GROUP_ACTIVATION[group], "P7.S2")

        structs = manifest["private_structs"]
        for key, owner, expected_fields in (
            ("litenpu_device_t", "scheduler", ("cores", "job_slots", "deferred_queue")),
            ("litenpu_core_state_t", "scheduler", ("active_jobs", "queued_descs", "stats")),
            ("litenpu_deferred_job_t", "scheduler", ("in_use", "job_id", "dyn_descs")),
            ("litenpu_sched_job_slot_t", "scheduler", ("status_rc", "reserved", "in_use")),
            ("litenpu_session_t", "entry", ("core", "owns_heap_struct", "static_slot")),
            ("litenpu_context_t", "entry", ("core", "owns_heap_struct", "static_slot")),
        ):
            self.assertIn(key, structs)
            spec = structs[key]
            self.assertEqual(spec["owner_group"], owner)
            for field in expected_fields:
                self.assertIn(field, spec["fields"])
        for key in (
            "litenpu_device_t", "litenpu_core_state_t",
            "litenpu_session_t", "litenpu_context_t",
        ):
            self.assertEqual(
                tuple(structs[key]["enforce_file_groups"]),
                ("kernel_core", "kernel_bus"),
            )
        self.assertEqual(structs["litenpu_session_t"]["activation"], "P7.S2")
        self.assertEqual(structs["litenpu_context_t"]["activation"], "P7.S2")
        self.assertEqual(
            manifest["pointer_edges"]["litenpu_device_t"]["cores"],
            "litenpu_core_state_t",
        )
        self.assertEqual(
            manifest["pointer_edges"]["litenpu_device_t"]["job_slots"],
            "litenpu_sched_job_slot_t",
        )
        self.assertEqual(
            manifest["pointer_edges"]["litenpu_device_t"]["deferred_queue"],
            "litenpu_deferred_job_t",
        )
        self.assertEqual(
            manifest["pointer_edges"]["npu_dev"]["ldev"],
            "litenpu_device_t",
        )
        restricted = manifest["restricted_private_headers"]
        self.assertIn("litenpu_scheduler_internal.h", restricted)
        self.assertEqual(
            restricted["litenpu_scheduler_internal.h"]["activation"], "P7.S2"
        )
        self.assertEqual(
            restricted["litenpu_scheduler_internal.h"]["allowed"],
            manifest["owner_groups"]["scheduler"],
        )
        npu_queue = (
            cl.REPO_ROOT / "driver/kernel/core/npu_queue.c"
        ).read_text(encoding="utf-8")
        self.assertNotIn("litenpu_internal.h", npu_queue)
        for rel in sorted(
            p.relative_to(cl.REPO_ROOT).as_posix()
            for p in (cl.REPO_ROOT / "driver/kernel/core").glob("*.c")
        ) + sorted(
            p.relative_to(cl.REPO_ROOT).as_posix()
            for p in (cl.REPO_ROOT / "driver/kernel/core").glob("*.h")
        ):
            text = (cl.REPO_ROOT / rel).read_text(encoding="utf-8")
            self.assertEqual(
                cl.scan_kernel_core_source(rel, text), [], rel
            )
            self.assertEqual(
                cl.scan_ownership_private_field_access(
                    rel, text, active_stage="P7.S2"
                ),
                [],
                rel,
            )

    def test_00ac_p7s2_kernel_boundary_scanners_direct_alias_cast_chain_and_allowed_api(self):
        # Kernel field access to scheduler/runner/session state is active at P7.S2,
        # including direct access, aliases, casts, and multi-hop chains.
        cases = {
            "direct_ldev": (
                "driver/kernel/core/npu_queue.c",
                "int p(litenpu_device_t *ldev) { return (int)ldev->cores[0].active_jobs; }",
                "scheduler",
                "litenpu_device_t",
                "cores",
            ),
            "direct_job_slots": (
                "driver/kernel/core/npu_queue.c",
                "int p(litenpu_device_t *ldev) { return (int)ldev->job_slots[0].status_rc; }",
                "scheduler",
                "litenpu_device_t",
                "job_slots",
            ),
            "deferred_job": (
                "driver/kernel/core/npu_queue.c",
                "int p(litenpu_deferred_job_t *dj) { return (int)dj->in_use; }",
                "scheduler",
                "litenpu_deferred_job_t",
                "in_use",
            ),
            "slot_reserved": (
                "driver/kernel/core/npu_queue.c",
                "int p(litenpu_sched_job_slot_t *slot) { return slot->reserved[0]; }",
                "scheduler",
                "litenpu_sched_job_slot_t",
                "reserved",
            ),
            "alias_ldev": (
                "driver/kernel/core/npu_queue.c",
                "int p(litenpu_device_t *ldev) { litenpu_device_t *alias = ldev; "
                "return (int)alias->retired_job_tail; }",
                "scheduler",
                "litenpu_device_t",
                "retired_job_tail",
            ),
            "cast_ldev": (
                "driver/kernel/core/npu_queue.c",
                "int p(void *opaque) { litenpu_device_t *d = "
                "(litenpu_device_t *)opaque; return (int)d->job_slot_cap; }",
                "scheduler",
                "litenpu_device_t",
                "job_slot_cap",
            ),
            "kernel_chain": (
                "driver/kernel/core/npu_queue.c",
                "int p(struct npu_dev *nd) { return (int)nd->ldev->cores[0].queued_descs; }",
                "scheduler",
                "litenpu_device_t",
                "cores",
            ),
            "session_handle": (
                "driver/kernel/core/npu_queue.c",
                "int p(litenpu_session_t *s) { return s->core != 0; }",
                "entry",
                "litenpu_session_t",
                "core",
            ),
            "context_handle": (
                "driver/kernel/core/npu_queue.c",
                "int p(litenpu_context_t *c) { return (int)c->static_slot; }",
                "entry",
                "litenpu_context_t",
                "static_slot",
            ),
            "runner_chain": (
                "driver/kernel/core/npu_queue.c",
                "int p(litenpu_runner_t *r) { return (int)r->effective_core; }",
                "runner",
                "litenpu_runner_t",
                "effective_core",
            ),
        }
        for label, (rel, text, owner, struct_name, field) in cases.items():
            with self.subTest(case=label):
                raw = cl.collect_ownership_private_field_accesses(rel, text)
                self.assertTrue(
                    any(
                        a.owner_group == owner
                        and a.struct == struct_name
                        and a.field == field
                        for a in raw
                    ),
                    raw,
                )
                p72 = cl.scan_ownership_private_field_access(
                    rel, text, active_stage="P7.S2"
                )
                self.assertTrue(p72, label)
                self.assertTrue(
                    any(
                        v.rule == cl.RULE_OWNERSHIP_PRIVATE_FIELD_ACCESS
                        and v.symbol == field
                        for v in p72
                    ),
                    p72,
                )
                if struct_name != "litenpu_runner_t":
                    # Scheduler/device/core/session/context groups activate at P7.S2.
                    self.assertEqual(
                        cl.scan_ownership_private_field_access(
                            rel, text, active_stage="P7.S1"
                        ),
                        [],
                        label,
                    )
        # Allowed narrow scheduler API calls and opaque handles produce no findings.
        allowed_kernel = textwrap.dedent(
            """
            #include "npu_drv.h"
            int npu_queue_release_probe(litenpu_device_t *ldev)
            {
                uint32_t dirty = 0u;
                bool reset = false;
                if (litenpu_sched_release_begin(ldev) == 0) {
                    litenpu_sched_release_finish(ldev, dirty);
                }
                (void)litenpu_sched_watchdog_poll(ldev, 0u, &reset);
                return (int)litenpu_sched_default_timeout_ms(ldev);
            }
            """
        )
        self.assertEqual(
            cl.scan_ownership_private_field_access(
                "driver/kernel/core/npu_queue.c", allowed_kernel, active_stage="P7.S2"
            ),
            [],
        )
        # Comments/strings never produce field findings.
        comments = textwrap.dedent(
            """
            /* ldev->cores ldev->job_slots slot->reserved */
            static const char *s = "ldev->cores slot->status_rc s->core";
            int p(litenpu_device_t *ldev) { return s != 0 && ldev != 0; }
            """
        )
        self.assertEqual(
            cl.scan_ownership_private_field_access(
                "driver/kernel/core/npu_queue.c", comments, active_stage="P7.S2"
            ),
            [],
        )
        # Owner scheduler file may still access its own private state.
        owner_text = (
            "int p(litenpu_device_t *ldev) { return (int)ldev->cores[0].active_jobs; }\n"
        )
        self.assertEqual(
            cl.scan_ownership_private_field_access(
                "driver/common/litenpu_scheduler.c", owner_text, active_stage="P7.S2"
            ),
            [],
        )

        # Kernel include direction / explicit allowed header lists.
        allowed_headers = (
            '#include <linux/kernel.h>\n'
            '#include "npu_drv.h"\n'
            '#include "uapi/litenpu.h"\n'
            '#include "litenpu_driver.h"\n'
            '#include "litenpu_hw_regs.h"\n'
            '#include "litenpu_reloc_binding.h"\n'
            '#include "litenpu_scheduler.h"\n'
        )
        for rel in (
            "driver/kernel/core/npu_queue.c",
            "driver/kernel/bus/npu_platform.c",
        ):
            scanner = (
                cl.scan_kernel_core_source
                if "/core/" in rel else cl.scan_kernel_bus_source
            )
            rule = (
                cl.RULE_KERNEL_CORE_USERSPACE_INCLUDE
                if "/core/" in rel else cl.RULE_KERNEL_BUS_USERSPACE_INCLUDE
            )
            if "/core/" in rel:
                self.assertEqual(scanner(rel, allowed_headers), [])
            else:
                # Bus only allows npu_drv.h directly (plus system headers).
                bus_ok = '#include <linux/module.h>\n#include "npu_drv.h"\n'
                self.assertEqual(scanner(rel, bus_ok), [])
            # Ownership include direction: shared headers are allowed, private headers
            # are forbidden at P7.S2 (kernel_core/kernel_bus activation).
            self.assertEqual(
                cl.scan_ownership_include_direction(
                    rel,
                    '#include "npu_drv.h"\n'
                    '#include "uapi/litenpu.h"\n'
                    '#include "litenpu_driver.h"\n'
                    '#include "litenpu_hw_regs.h"\n'
                    '#include "litenpu_reloc_binding.h"\n'
                    '#include "litenpu_scheduler.h"\n',
                    stage="P7.S2",
                ),
                [],
            )
            for header in (
                "litenpu_internal.h",
                "litenpu_scheduler_internal.h",
                "litenpu_runner.h",
                "litenpu_runner_internal.h",
                "litenpu_runner_private.h",
                "litenpu_session.h",
                "litenpu_context.h",
                "litenpu_exec_core_internal.h",
                "litenpu_model_internal.h",
            ):
                with self.subTest(rel=rel, header=header):
                    text = f'#include "{header}"\n'
                    hits = scanner(rel, text)
                    self.assertTrue(
                        any(
                            v.rule == rule and v.path == rel
                            and v.symbol == header
                            for v in hits
                        ),
                        (rel, header, [v.to_dict() for v in hits]),
                    )
                    own = cl.scan_ownership_include_direction(
                        rel, text, stage="P7.S2"
                    )
                    self.assertTrue(
                        any(
                            v.rule == cl.RULE_OWNERSHIP_INCLUDE_DIRECTION
                            and v.symbol == header
                            for v in own
                        ),
                        (rel, header, [v.to_dict() for v in own]),
                    )
            # Unknown/unlisted project header fails closed via explicit allowlist.
            unknown = '#include "litenpu_unlisted_kernel_header.h"\n'
            hits = scanner(rel, unknown)
            self.assertTrue(
                any(v.rule == rule and v.symbol == "litenpu_unlisted_kernel_header.h"
                    for v in hits),
                [v.to_dict() for v in hits],
            )
            # Kernel include direction for litenpu_internal.h is active at P7.S2 only;
            # P7.S1 include_group activation remains unchanged.
            self.assertEqual(
                cl.scan_ownership_include_direction(
                    rel, '#include "litenpu_internal.h"\n', stage="P7.S1"
                ),
                [],
            )

    def test_00b_runtime_contract_declarations_defs_and_type_visibility(self):
        with _synthetic_tree(_runtime_clean_files({})) as root:
            self.assertEqual(
                cl.ownership_runtime_caller_allocated_contract_failures(root), []
            )
            header = (root / cl.RUNTIME_CALLER_ALLOCATED_HEADER).read_text(
                encoding="utf-8"
            )
            impl = (root / cl.RUNTIME_CALLER_ALLOCATED_IMPL).read_text(
                encoding="utf-8"
            )
        self.assertEqual(
            cl.ownership_runtime_caller_allocated_contract_failures(cl.REPO_ROOT),
            [],
        )

        # Missing accessor declaration in runtime.h fails closed.
        missing_decl_header = header.replace(
            "void litenpu_rt_model_get_shared_templates_state(void);\n", ""
        )
        with _synthetic_tree({
            cl.RUNTIME_CALLER_ALLOCATED_HEADER: missing_decl_header,
            cl.RUNTIME_CALLER_ALLOCATED_IMPL: impl,
        }) as root:
            failures = cl.ownership_runtime_caller_allocated_contract_failures(root)
        self.assertTrue(any(
            "accessor declaration missing: "
            "litenpu_rt_model_get_shared_templates_state" in f
            for f in failures
        ), failures)

        # Static accessor definition in runtime.c fails closed.
        static_impl = impl.replace(
            "void litenpu_rt_sync_state_set_bind_valid(void) { }",
            "static void litenpu_rt_sync_state_set_bind_valid(void) { }",
        )
        with _synthetic_tree({
            cl.RUNTIME_CALLER_ALLOCATED_HEADER: header,
            cl.RUNTIME_CALLER_ALLOCATED_IMPL: static_impl,
        }) as root:
            failures = cl.ownership_runtime_caller_allocated_contract_failures(root)
        self.assertTrue(any(
            "accessor definition must be non-static: "
            "litenpu_rt_sync_state_set_bind_valid" in f
            for f in failures
        ), failures)

        # Removing the complete caller-allocated type definition (H1) fails closed.
        start = header.index("typedef struct litenpu_rt_model {")
        end = header.index("} litenpu_rt_model_t;", start) + len("} litenpu_rt_model_t;")
        missing_struct_header = header[:start] + header[end:]
        with _synthetic_tree({
            cl.RUNTIME_CALLER_ALLOCATED_HEADER: missing_struct_header,
            cl.RUNTIME_CALLER_ALLOCATED_IMPL: impl,
        }) as root:
            failures = cl.ownership_runtime_caller_allocated_contract_failures(root)
        self.assertTrue(any(
            "complete type definition missing for litenpu_rt_model_t" in f
            for f in failures
        ), failures)

        # Tampered manifest section (requirement list/shared-header flag) fails closed.
        bad_manifest = copy.deepcopy(cl.OWNERSHIP_MANIFEST)
        bad_manifest["runtime_caller_allocated"]["shared_header"] = False
        bad_manifest["runtime_caller_allocated"]["required_accessors"]["model"] = (
            bad_manifest["runtime_caller_allocated"]["required_accessors"]["model"][:-1]
        )
        bad_manifest["private_structs"]["litenpu_rt_model_t"]["readonly_fields"] = (
            *bad_manifest["private_structs"]["litenpu_rt_model_t"]["readonly_fields"],
            "nonexistent_view",
        )
        with _synthetic_tree({
            cl.RUNTIME_CALLER_ALLOCATED_HEADER: header,
            cl.RUNTIME_CALLER_ALLOCATED_IMPL: impl,
        }) as root:
            failures = cl.ownership_runtime_caller_allocated_contract_failures(
                root, manifest=bad_manifest
            )
        joined = "\n".join(failures)
        self.assertIn("shared_header must be True", joined)
        self.assertIn("required_accessors model must be exactly", joined)
        self.assertIn("readonly_fields not in fields", joined)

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

    def test_01aa_runtime_manifest_completeness_rejects_field_drift(self):
        base_header = _runtime_contract_header_text()
        extra_field_header = base_header.replace(
            "    uint32_t initialized;",
            "    uint32_t initialized;\n    uint32_t unregistered_extra;",
            1,
        )
        with _synthetic_tree({
            cl.RUNTIME_CALLER_ALLOCATED_HEADER: extra_field_header,
            cl.RUNTIME_CALLER_ALLOCATED_IMPL: _runtime_contract_impl_text(),
        }) as root:
            failures = cl.ownership_manifest_completeness_failures(root)
        self.assertTrue(any(
            "litenpu_rt_model_t: unregistered depth-1 field(s): "
            "['unregistered_extra']" in f
            for f in failures
        ), failures)

        dropped_field_header = base_header.replace(
            "    uint32_t scratch_bytes;\n", "", 1
        )
        with _synthetic_tree({
            cl.RUNTIME_CALLER_ALLOCATED_HEADER: dropped_field_header,
            cl.RUNTIME_CALLER_ALLOCATED_IMPL: _runtime_contract_impl_text(),
        }) as root:
            failures = cl.ownership_manifest_completeness_failures(root)
        self.assertTrue(any(
            "litenpu_rt_workspace_t: manifest field(s) absent from definition" in f
            and "['scratch_bytes']" in f
            for f in failures
        ), failures)

    def test_01ab_p6s3_runtime_probe_guard_and_field_manifest_completeness(self):
        manifest = cl.OWNERSHIP_MANIFEST
        guard = manifest["runtime_probe_guard"]
        self.assertEqual(guard["activation"], "P6.S3")
        self.assertEqual(guard["rule"], cl.RULE_RUNTIME_PROBE_DIRECT_FIELD_ACCESS)
        self.assertEqual(guard["owner_group"], "runtime")
        self.assertEqual(
            tuple(guard["scan_globs"]), cl.RUNTIME_PROBE_GUARD_SCAN_GLOBS
        )
        self.assertEqual(
            set(guard["exempt_files"]), set(cl.RUNTIME_PROBE_GUARD_EXEMPT_FILES)
        )
        self.assertEqual(cl.RUNTIME_PROBE_GUARD_ACTIVATION, "P6.S3")
        self.assertEqual(
            cl.RULE_RUNTIME_PROBE_DIRECT_FIELD_ACCESS,
            "runtime_probe_direct_field_access",
        )
        self.assertIn(
            cl.RULE_RUNTIME_PROBE_DIRECT_FIELD_ACCESS, cl.OWNERSHIP_RULES
        )
        self.assertIn(
            cl.RULE_RUNTIME_PROBE_DIRECT_FIELD_ACCESS, cl.RULE_NAMES
        )
        self.assertEqual(
            cl.ownership_runtime_caller_allocated_contract_failures(cl.REPO_ROOT),
            [],
        )
        header_text = (
            cl.REPO_ROOT / cl.RUNTIME_CALLER_ALLOCATED_HEADER
        ).read_text(encoding="utf-8")
        definitions = {
            d["typedef"]: d for d in cl.parse_c_struct_definitions(header_text)
        }
        expected_mutable_fields = {
            "litenpu_rt_sync_state_t": set(),
            "litenpu_rt_model_t": {
                "owned_blob", "static_inputs", "static_outputs",
                "io_heap_allocated", "slots_static", "slots_dyn",
                "slots_heap_allocated",
            },
            "litenpu_rt_workspace_t": {
                "lifecycle_reserved", "slots_static", "slots_dyn",
                "slots_heap_allocated",
            },
        }
        for key in cl.RUNTIME_CALLER_ALLOCATED_STRUCTS:
            spec = manifest["private_structs"][key]
            fields = tuple(spec["fields"])
            readonly = tuple(spec["readonly_fields"])
            self.assertEqual(len(fields), len(set(fields)), key)
            self.assertEqual(len(readonly), len(set(readonly)), key)
            self.assertTrue(set(readonly).issubset(set(fields)), key)
            self.assertEqual(
                set(fields) - set(readonly),
                expected_mutable_fields[key],
                key,
            )
            self.assertIn(key, definitions, key)
            self.assertEqual(
                set(definitions[key]["fields"]), set(fields), key
            )
            self.assertEqual(len(definitions[key]["fields"]), len(set(fields)), key)

        # Synthetic extra workspace field is rejected by manifest completeness.
        extra_header = _runtime_contract_header_text().replace(
            "    uint32_t sync_state;\n",
            "    uint32_t sync_state;\n    uint32_t extra_ws_field;\n",
            1,
        )
        self.assertIn("extra_ws_field", extra_header)
        with _synthetic_tree({
            cl.RUNTIME_CALLER_ALLOCATED_HEADER: extra_header,
            cl.RUNTIME_CALLER_ALLOCATED_IMPL: _runtime_contract_impl_text(),
        }) as root:
            failures = cl.ownership_manifest_completeness_failures(root)
        self.assertTrue(any(
            "litenpu_rt_workspace_t: unregistered depth-1 field(s): "
            "['extra_ws_field']" in f
            for f in failures
        ), failures)

        # Manifest drift without touching the real header still fails completeness.
        dropped_manifest = copy.deepcopy(manifest)
        dropped_manifest["private_structs"]["litenpu_rt_workspace_t"]["fields"] = tuple(
            f for f in dropped_manifest["private_structs"]["litenpu_rt_workspace_t"]["fields"]
            if f != "scratch_bytes"
        )
        with _synthetic_tree({}) as root:
            failures = cl.ownership_manifest_completeness_failures(
                root, manifest=dropped_manifest
            )
        self.assertTrue(any(
            "litenpu_rt_workspace_t" in f and "scratch_bytes" in f
            for f in failures
        ), failures)

        # Tampered P6.S3 probe-guard manifest section fails consistency closed.
        bad_guard = copy.deepcopy(manifest)
        bad_guard["runtime_probe_guard"]["activation"] = "P6.S2"
        bad_guard["runtime_probe_guard"]["exempt_files"] = frozenset({
            "test/test_other.py",
        })
        failures = cl.ownership_manifest_consistency_failures(
            cl.REPO_ROOT, manifest=bad_guard
        )
        joined = "\n".join(failures)
        self.assertIn("runtime_probe_guard: activation must be 'P6.S3'", joined)
        self.assertIn("runtime_probe_guard: exempt_files must be exactly", joined)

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

    def test_02aa_runtime_caller_allocated_field_access_binding(self):
        # Runtime owner's own files may access runtime struct fields.
        owner_text = textwrap.dedent(
            """
            int runtime_owner(litenpu_rt_workspace_t *ws,
                              litenpu_rt_model_t *rt,
                              litenpu_rt_sync_state_t *sync)
            {
                return (int)(ws->lifecycle_state + ws->onchip_fallback_mask +
                             ws->scratch_bytes + ws->sync_state->bind_version +
                             rt->loaded.templates_bytes + rt->initialized +
                             rt->shared_templates_bytes + sync->range_used);
            }
            """
        )
        for rel in (_RUNTIME_OWNER_REL, _RUNTIME_DIAG_REL):
            with self.subTest(owner=rel):
                self.assertEqual(
                    cl.collect_ownership_private_field_accesses(rel, owner_text),
                    [],
                )

        # Non-owner production direct/value/deref/cast/alias/chain/accessor-call forms.
        non_owner_cases = {
            "direct_model": textwrap.dedent(
                """
                int p(litenpu_rt_model_t *rt)
                {
                    return rt->loaded.templates_bytes != 0;
                }
                """
            ),
            "direct_workspace": textwrap.dedent(
                """
                int p(litenpu_rt_workspace_t *ws)
                {
                    return ws->lifecycle_state + ws->onchip_fallback_mask +
                           ws->scratch_bytes;
                }
                """
            ),
            "direct_sync": textwrap.dedent(
                """
                int p(litenpu_rt_sync_state_t *sync)
                {
                    return (int)(sync->bind_version + sync->range_used +
                                 sync->bind_valid);
                }
                """
            ),
            "value_dot": textwrap.dedent(
                """
                int p(litenpu_rt_workspace_t ws)
                {
                    return ws.diag.code + ws.initialized;
                }
                """
            ),
            "deref": textwrap.dedent(
                """
                int p(litenpu_rt_sync_state_t *sync)
                {
                    return (int)(*sync).bind_epoch_seen;
                }
                """
            ),
            "cast": textwrap.dedent(
                """
                int p(void *raw)
                {
                    return ((litenpu_rt_model_t *)raw)->slot_count;
                }
                """
            ),
            "alias": textwrap.dedent(
                """
                int p(litenpu_rt_workspace_t *ws)
                {
                    litenpu_rt_sync_state_t *sync = ws->sync_state;
                    return (int)sync->cache_bind_version;
                }
                """
            ),
            "struct_tag": textwrap.dedent(
                """
                int p(struct litenpu_rt_model *rt)
                {
                    return rt->core_id;
                }
                """
            ),
            "chain": textwrap.dedent(
                """
                int p(litenpu_runner_t *runner)
                {
                    return (int)(runner->ws->model->slot_count +
                                 runner->rt_model->onchip_required_bytes);
                }
                """
            ),
            "function_return_chain": textwrap.dedent(
                """
                int p(litenpu_rt_workspace_t *ws, litenpu_model *m)
                {
                    return (int)(litenpu_rt_workspace_get_model(ws)->slot_count +
                                 litenpu_model_get_rt_model(m)->loaded.templates_bytes);
                }
                """
            ),
        }
        for label, text in non_owner_cases.items():
            with self.subTest(case=label):
                hits = cl.collect_ownership_private_field_accesses(
                    "driver/common/litenpu_exec_core.c", text
                )
                self.assertTrue(hits, (label, text))
                self.assertTrue(
                    all(a.owner_group in ("runtime", "runner") for a in hits), hits
                )
                self.assertTrue(
                    any(a.owner_group == "runtime" for a in hits), hits
                )
                self.assertTrue(
                    all(a.file_group == "core" for a in hits), hits
                )

        # Expected exact fields for the two-hop / accessor-return forms.
        chain_hits = cl.collect_ownership_private_field_accesses(
            "driver/common/litenpu_exec_core.c",
            "#include \"litenpu_runtime.h\"\n"
            "int p(litenpu_runner_t *runner, litenpu_rt_workspace_t *ws)\n"
            "{ return (int)(runner->ws->model->slot_count + "
            "litenpu_rt_workspace_get_model(ws)->core_id); }\n",
        )
        self.assertEqual(
            {(a.struct, a.field) for a in chain_hits},
            {
                ("litenpu_runner_t", "ws"),
                ("litenpu_rt_workspace_t", "model"),
                ("litenpu_rt_model_t", "slot_count"),
                ("litenpu_rt_model_t", "core_id"),
            },
        )

        # Comments/strings and unknown types never guess runtime ownership.
        clean = textwrap.dedent(
            """
            /* rt->loaded ws->lifecycle_state sync->bind_version
               litenpu_rt_workspace_get_model(ws)->slot_count */
            static const char *s = "rt->slot_count ws->scratch sync->cache";
            struct unknown_type *p;
            int f(struct unknown_type *q, litenpu_rt_workspace_cfg_t *cfg)
            {
                return q->loaded + (cfg->sync_state != 0);
            }
            """
        )
        self.assertEqual(
            cl.collect_ownership_private_field_accesses(
                "driver/common/litenpu_exec_core.c", clean
            ),
            [],
        )
        # The shared runtime header is include-allowed for non-entry production modules
        # (field access remains guarded), while entry still may not include it.
        self.assertEqual(
            cl.scan_ownership_include_direction(
                "driver/common/litenpu_runner.c",
                '#include "litenpu_runtime.h"\n',
                stage="P6.S2",
            ),
            [],
        )
        entry_hits = cl.scan_ownership_include_direction(
            "driver/common/litenpu_context.c",
            '#include "litenpu_runtime.h"\n',
            stage="P6.S2",
        )
        self.assertTrue(entry_hits)
        self.assertEqual(entry_hits[0].symbol, "litenpu_runtime.h")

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
        for rel in cl.VALIDATOR_OWNER_FILES:
            with self.subTest(validator_owner=rel):
                self.assertEqual(
                    cl.scan_ownership_include_direction(
                        rel,
                        '#include "litenpu_plan_validator_internal.h"\n',
                        stage="P8.S4",
                    ),
                    [],
                )

        # P6.S1 runner split header matrix: all runner modules may include the
        # declaration-only internal/private headers; non-owner callers are rejected.
        for rel in cl.RUNNER_OWNER_FILES:
            with self.subTest(runner_owner=rel):
                self.assertEqual(
                    cl.scan_ownership_include_direction(
                        rel,
                        '#include "litenpu_runner_internal.h"\n'
                        '#include "litenpu_runner_private.h"\n',
                        stage="P6.S1",
                    ),
                    [],
                )
        for rel in cl.RUNNER_INTERNAL_HEADER_CORE_CALLERS:
            with self.subTest(core_caller=rel):
                self.assertEqual(
                    cl.scan_ownership_include_direction(
                        rel,
                        '#include "litenpu_runner_internal.h"\n',
                        stage="P6.S1",
                    ),
                    [],
                )
                hits = cl.scan_ownership_include_direction(
                    rel,
                    '#include "litenpu_runner_private.h"\n',
                    stage="P6.S1",
                )
                self.assertTrue(hits, rel)
                self.assertEqual(hits[0].symbol, "litenpu_runner_private.h")
        non_runner_common_stems = (
            "litenpu_context",
            "litenpu_model",
            "litenpu_exec_shape_cache",
            "litenpu_runner_extra",
        )
        non_runner_paths = [
            "driver/common/" + stem + ".c" for stem in non_runner_common_stems
        ] + ["driver/kernel/core/npu_probe.c"]
        for rel in non_runner_paths:
            with self.subTest(non_runner=rel):
                hits = cl.scan_ownership_include_direction(
                    rel,
                    '#include "litenpu_runner_internal.h"\n'
                    '#include "litenpu_runner_private.h"\n',
                    stage="P6.S1",
                )
                self.assertTrue(hits, rel)
                # Private header is owner-only for every non-runner file.
                self.assertIn(
                    "litenpu_runner_private.h",
                    {v.symbol for v in hits},
                    (rel, [v.symbol for v in hits]),
                )
        # Private header may include the shared declaration-only runner header.
        self.assertEqual(
            cl.scan_ownership_include_direction(
                cl.RUNNER_PRIVATE_HEADER,
                '#include "litenpu_runner_internal.h"\n',
                stage="P6.S1",
            ),
            [],
        )
        # Direct restricted private-header include from another private header is
        # rejected unless explicitly listed in allowed_headers.
        hits = cl.scan_ownership_include_direction(
            "driver/include/internal/litenpu_session.h",
            '#include "litenpu_runner_internal.h"\n',
            stage="P6.S1",
        )
        self.assertTrue(hits)
        self.assertEqual(hits[0].symbol, "litenpu_runner_internal.h")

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

        # P6.S1 runner private layout header may define types, but still forbids
        # function bodies, static inline logic, and mutable globals.
        runner_private_clean = textwrap.dedent(
            """
            struct litenpu_runner_probe {
                int field;
            };
            typedef struct { int x; } litenpu_runner_probe_t;
            int litenpu_runner_probe_fn(void *p);
            """
        )
        self.assertEqual(
            cl._ownership_header_body_violations(
                cl.RUNNER_PRIVATE_HEADER, runner_private_clean, stage="P6.S1"
            ),
            [],
        )
        runner_private_bad = textwrap.dedent(
            """
            struct litenpu_runner_probe { int field; };
            static inline int probe_inline(int v) { return v + 1; }
            int probe_body(int v) { return v + 1; }
            int probe_mutable_global = 1;
            """
        )
        hits = cl._ownership_header_body_violations(
            cl.RUNNER_PRIVATE_HEADER, runner_private_bad, stage="P6.S1"
        )
        symbols = {v.symbol for v in hits}
        self.assertNotIn("struct-definition", symbols)
        self.assertIn("static inline", symbols)
        self.assertIn("function-body", symbols)
        self.assertIn("global-variable", symbols)
        self.assertTrue(all(v.rule == cl.RULE_OWNERSHIP_INCLUDE_DIRECTION for v in hits))
        # Shared runner helper header remains strict declaration-only (no named struct defs).
        hits = cl._ownership_header_body_violations(
            cl.RUNNER_INTERNAL_HEADER,
            "struct litenpu_runner_probe { int field; };\n",
            stage="P6.S1",
        )
        self.assertTrue(hits)
        self.assertEqual({v.symbol for v in hits}, {"struct-definition"})
        # Header body checks are gated until P6.S1 activation.
        self.assertEqual(
            cl._ownership_header_body_violations(
                cl.RUNNER_PRIVATE_HEADER, runner_private_bad, stage="P5.S4"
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
        payload = _real_repo_metrics_payload("P5.S2")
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

        p53 = _real_repo_metrics_payload("P5.S3")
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
        p54 = _real_repo_metrics_payload("P5.S4")
        self.assertEqual(p54["stage"], "P5.S4")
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
        # P5 is an alias of the P5.S4 active set/thresholds.
        self.assertEqual(om.STAGE_THRESHOLDS["P5"], om.STAGE_THRESHOLDS["P5.S4"])
        self.assertEqual(sorted(om.STAGE_THRESHOLDS["P5"]), expected_s4_metrics)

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

            # P10.S1 is fully active (no unimplemented metrics); this minimal P5
            # fixture still fails closed on the real operator-parity surface.
            future = _run_metrics(["--stage", "P10.S1", "--repo-root", str(root)])
            self.assertEqual(future.returncode, 1, future.stderr)
            payload = json.loads(future.stdout)
            self.assertEqual(payload["stage"], "P10.S1")
            self.assertTrue(payload["threshold_failures"])
            self.assertFalse(any(
                f.startswith("metric_not_implemented:") for f in payload["threshold_failures"]
            ))
            self.assertTrue(any(
                f.startswith("operator_registry_parity_failures:")
                for f in payload["threshold_failures"]
            ))
            self.assertEqual(
                payload["metrics"]["operator_metadata_manual_mirror_findings"], 0
            )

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


class TestOwnershipMetricsP6S1Activation(unittest.TestCase):
    def _runner_clean_files(self) -> dict[str, str]:
        files = TestOwnershipMetricsCLI()._minimal_clean_repo_files()
        files["driver/include/internal/litenpu_runner_internal.h"] = textwrap.dedent(
            """
            struct litenpu_runner;
            int runner_probe(void);
            """
        )
        files["driver/include/internal/litenpu_runner_private.h"] = textwrap.dedent(
            """
            struct litenpu_runner { int effective_core; };
            """
        )
        files["driver/common/litenpu_runner_io.c"] = textwrap.dedent(
            """
            #include "litenpu_runner_internal.h"
            #include "litenpu_runner_private.h"
            int runner_probe(void) { return 0; }
            """
        )
        files["driver/common/litenpu_runner_templates.c"] = (
            '#include "litenpu_runner_internal.h"\n'
        )
        files["driver/common/litenpu_runner_kg.c"] = (
            '#include "litenpu_runner_internal.h"\n'
        )
        files["driver/common/litenpu_runner_async.c"] = (
            '#include "litenpu_runner_internal.h"\n'
        )
        files["driver/common/litenpu_runner_rows.c"] = (
            '#include "litenpu_runner_internal.h"\n'
        )
        return files

    def test_00_p6s1_activation_clean_and_deterministic(self):
        from tools import ownership_metrics as om

        with _synthetic_tree(self._runner_clean_files()) as root:
            p61 = om.build_metrics_payload("P6.S1", repo_root=root)
            self.assertEqual(p61["stage"], "P6.S1")
            self.assertEqual(p61["threshold_failures"], [])
            self.assertEqual(p61["violations"], [])
            self.assertEqual(p61["pending_legacy"], [])
            self.assertEqual(
                p61["active_metrics"],
                [
                    "call_chain_max_hops",
                    "cross_layer_private_field_accesses",
                    "direct_bypass_calls",
                    "last_error_storage_declarations",
                    "ownership_include_direction",
                    "representative_call_chains_incomplete",
                    "session_shell_violations",
                    "single_error_diag_owner_failures",
                ],
            )
            self.assertEqual(
                p61["active_thresholds"],
                {
                    "call_chain_max_hops": 3,
                    "cross_layer_private_field_accesses": 0,
                    "direct_bypass_calls": 0,
                    "last_error_storage_declarations": 1,
                    "ownership_include_direction": 0,
                    "representative_call_chains_incomplete": 0,
                    "session_shell_violations": 0,
                    "single_error_diag_owner_failures": 0,
                },
            )
            first = _run_metrics([
                "--stage", "P6.S1", "--repo-root", str(root),
            ])
            second = _run_metrics([
                "--stage", "P6.S1", "--repo-root", str(root),
            ])
            self.assertEqual(first.returncode, 0, first.stderr)
            self.assertEqual(first.stdout, second.stdout)
            self.assertEqual(json.loads(first.stdout), p61)

    def test_01_p6s1_include_edges_active_and_runner_fields_deferred_to_p6s2(self):
        from tools import ownership_metrics as om

        def mutate_runner_group_include(files: dict[str, str]) -> None:
            files["driver/common/litenpu_runner_io.c"] += (
                '#include "litenpu_session.h"\n'
            )

        def mutate_foreign_private_include(files: dict[str, str]) -> None:
            files["driver/common/litenpu_exec_io.c"] += (
                '#include "litenpu_runner_private.h"\n'
            )

        def mutate_header_body(files: dict[str, str]) -> None:
            files["driver/include/internal/litenpu_runner_private.h"] += (
                "static inline int runner_inline_logic(void) { return 1; }\n"
            )

        def mutate_runner_field_access(files: dict[str, str]) -> None:
            files["driver/common/litenpu_exec_core.c"] += textwrap.dedent(
                """
                int runner_field_probe(litenpu_runner_t *runner)
                {
                    return runner->effective_core;
                }
                """
            )

        runner_io_rel = "driver/common/" + "litenpu_runner_io" + ".c"
        exec_io_rel = "driver/common/" + "litenpu_exec_io" + ".c"
        include_cases = {
            "runner_group_include": mutate_runner_group_include,
            "foreign_private_include": mutate_foreign_private_include,
            "header_body": mutate_header_body,
        }
        for label, mutate in include_cases.items():
            with self.subTest(case=label):
                files = self._runner_clean_files()
                mutate(files)
                with _synthetic_tree(files) as root:
                    # Inactive before P6.S1 (P5 phases remain unchanged).
                    p54 = om.build_metrics_payload("P5.S4", repo_root=root)
                    self.assertEqual(p54["threshold_failures"], [], label)
                    self.assertEqual(p54["violations"], [], label)
                    # Active at P6.S1: include-direction threshold fails closed.
                    p61 = om.build_metrics_payload("P6.S1", repo_root=root)
                    self.assertTrue(
                        any(
                            failure.startswith("ownership_include_direction:")
                            for failure in p61["threshold_failures"]
                        ),
                        (label, p61["threshold_failures"]),
                    )
                    self.assertTrue(p61["violations"], label)
                    self.assertTrue(
                        all(
                            v["rule"] == cl.RULE_OWNERSHIP_INCLUDE_DIRECTION
                            for v in p61["violations"]
                        ),
                        (label, p61["violations"]),
                    )
                    allowed_violation_paths = {
                        runner_io_rel, exec_io_rel, cl.RUNNER_PRIVATE_HEADER,
                    }
                    self.assertTrue(all(
                        v["path"] in allowed_violation_paths
                        for v in p61["violations"]
                    ), (label, p61["violations"]))

        # Runner private fields stay informational/pending at P6.S1 and become active at P6.S2.
        files = self._runner_clean_files()
        mutate_runner_field_access(files)
        with _synthetic_tree(files) as root:
            p61 = om.build_metrics_payload("P6.S1", repo_root=root)
            self.assertEqual(p61["threshold_failures"], [])
            self.assertEqual(p61["violations"], [])
            self.assertTrue(
                any(
                    p["owner_group"] == "runner"
                    and p["field"] == "effective_core"
                    and p["path"] == "driver/common/litenpu_exec_core.c"
                    for p in p61["pending_legacy"]
                ),
                p61["pending_legacy"],
            )
            p62 = om.build_metrics_payload("P6.S2", repo_root=root)
            self.assertTrue(
                any(
                    failure.startswith("cross_layer_private_field_accesses:")
                    for failure in p62["threshold_failures"]
                ),
                p62["threshold_failures"],
            )
            self.assertTrue(any(
                v["rule"] == cl.RULE_OWNERSHIP_PRIVATE_FIELD_ACCESS
                and v["owner_group"] == "runner"
                and v["path"] == "driver/common/litenpu_exec_core.c"
                for v in p62["violations"]
            ), p62["violations"])

        # CLI rc=1 still writes JSON for P6.S1 failures.
        files = self._runner_clean_files()
        mutate_runner_group_include(files)
        with _synthetic_tree(files) as root:
            out_path = root / "p6s1_failed.json"
            proc = _run_metrics([
                "--stage", "P6.S1", "--repo-root", str(root), "--out", str(out_path),
            ])
            self.assertEqual(proc.returncode, 1, proc.stderr)
            self.assertTrue(out_path.is_file())
            payload = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertTrue(payload["threshold_failures"])
            self.assertTrue(payload["violations"])


class TestOwnershipMetricsP6S2Activation(unittest.TestCase):
    def _clean_files(self) -> dict[str, str]:
        return _runtime_clean_files(
            TestOwnershipMetricsCLI()._minimal_clean_repo_files()
        )

    def test_00_p6s2_activation_clean_contract_and_determinism(self):
        from tools import ownership_metrics as om

        expected_metrics = [
            "call_chain_max_hops",
            "cross_layer_private_field_accesses",
            "direct_bypass_calls",
            "last_error_storage_declarations",
            "ownership_include_direction",
            "representative_call_chains_incomplete",
            "session_shell_violations",
            "single_error_diag_owner_failures",
        ]
        expected_thresholds = {
            "call_chain_max_hops": 3,
            "cross_layer_private_field_accesses": 0,
            "direct_bypass_calls": 0,
            "last_error_storage_declarations": 1,
            "ownership_include_direction": 0,
            "representative_call_chains_incomplete": 0,
            "session_shell_violations": 0,
            "single_error_diag_owner_failures": 0,
        }
        expected_p6s3_metrics = sorted([
            *expected_metrics,
            "runtime_probe_direct_field_accesses",
        ])
        expected_p6s3_thresholds = {
            **expected_thresholds,
            "runtime_probe_direct_field_accesses": 0,
        }
        with _synthetic_tree(self._clean_files()) as root:
            p62 = om.build_metrics_payload("P6.S2", repo_root=root)
            self.assertEqual(p62["stage"], "P6.S2")
            self.assertEqual(p62["active_metrics"], expected_metrics)
            self.assertEqual(p62["active_thresholds"], expected_thresholds)
            self.assertEqual(p62["threshold_failures"], [])
            self.assertEqual(p62["violations"], [])
            self.assertEqual(p62["pending_legacy"], [])
            self.assertEqual(
                p62["metrics"]["cross_layer_private_field_accesses"], 0
            )
            self.assertEqual(
                p62["metrics"]["ownership_include_direction"], 0
            )
            self.assertEqual(
                p62["metrics"]
                ["runtime_caller_allocated_contract_failures"],
                0,
            )
            self.assertEqual(
                p62["metrics"]["runtime_probe_direct_field_accesses"], 0
            )
            for stage in ("P6.S3", "P6.S4", "P6"):
                with self.subTest(stage=stage):
                    payload = om.build_metrics_payload(stage, repo_root=root)
                    self.assertEqual(payload["stage"], stage)
                    self.assertEqual(
                        payload["active_metrics"], expected_p6s3_metrics
                    )
                    self.assertEqual(
                        payload["active_thresholds"], expected_p6s3_thresholds
                    )
                    self.assertEqual(payload["threshold_failures"], [])
                    self.assertEqual(payload["violations"], [])
                    self.assertEqual(payload["pending_legacy"], [])
                    self.assertEqual(
                        payload["metrics"]["cross_layer_private_field_accesses"], 0
                    )
                    self.assertEqual(
                        payload["metrics"]["ownership_include_direction"], 0
                    )
                    self.assertEqual(
                        payload["metrics"]
                        ["runtime_caller_allocated_contract_failures"],
                        0,
                    )
                    self.assertEqual(
                        payload["metrics"]["runtime_probe_direct_field_accesses"],
                        0,
                    )
            first = _run_metrics([
                "--stage", "P6.S2", "--repo-root", str(root),
            ])
            second = _run_metrics([
                "--stage", "P6.S2", "--repo-root", str(root),
            ])
            self.assertEqual(first.returncode, 0, first.stderr)
            self.assertEqual(first.stdout, second.stdout)
            self.assertEqual(
                json.loads(first.stdout),
                om.build_metrics_payload("P6.S2", repo_root=root),
            )
            # P6.S1 activation/behavior remains unchanged (runtime fields are still
            # informational pending_legacy at P6.S1).
            p61 = om.build_metrics_payload("P6.S1", repo_root=root)
            self.assertEqual(p61["threshold_failures"], [])
            self.assertEqual(p61["violations"], [])

    def test_01_p6s2_runtime_runner_field_activation_fail_closed(self):
        from tools import ownership_metrics as om

        mutations = {
            "direct_core": (
                "driver/common/litenpu_exec_core.c",
                "int runtime_probe(litenpu_rt_workspace_t *ws) "
                "{ return ws->lifecycle_state; }\n",
                {"lifecycle_state"},
            ),
            "alias_runner": (
                "driver/common/litenpu_runner.c",
                "int runtime_probe(litenpu_rt_workspace_t *ws) "
                "{ litenpu_rt_sync_state_t *s = ws->sync_state; "
                "return (int)s->bind_version; }\n",
                {"sync_state", "bind_version"},
            ),
            "cast_executor": (
                "driver/common/litenpu_executor.c",
                "int runtime_probe(void *raw) "
                "{ return ((litenpu_rt_model_t *)raw)->slot_count; }\n",
                {"slot_count"},
            ),
            "chain_entry": (
                "driver/common/litenpu_context.c",
                "int runtime_probe(litenpu_runner_t *r) "
                "{ return (int)r->ws->model->slot_count; }\n",
                {"ws", "model", "slot_count"},
            ),
            "function_return_liveness": (
                "driver/common/litenpu_liveness.c",
                "int runtime_probe(litenpu_rt_workspace_t *ws) "
                "{ return (int)litenpu_rt_workspace_get_model(ws)->core_id; }\n",
                {"core_id"},
            ),
            "model_api_alias": (
                "driver/common/litenpu_model.c",
                "int runtime_probe(litenpu_rt_model_t *rt) "
                "{ const litenpu_rt_model_t *alias = rt; "
                "return alias->initialized; }\n",
                {"initialized"},
            ),
        }
        for label, (rel, snippet, expected_fields) in mutations.items():
            with self.subTest(case=label):
                files = self._clean_files()
                files[rel] = files.get(rel, "") + "\n" + textwrap.dedent(snippet)
                with _synthetic_tree(files) as root:
                    p61 = om.build_metrics_payload("P6.S1", repo_root=root)
                    self.assertEqual(p61["threshold_failures"], [], label)
                    self.assertEqual(p61["violations"], [], label)
                    self.assertTrue(any(
                        p["path"] == rel and p["field"] in expected_fields
                        and p["owner_group"] == "runtime"
                        for p in p61["pending_legacy"]
                    ), (label, p61["pending_legacy"]))
                    p62 = om.build_metrics_payload("P6.S2", repo_root=root)
                    self.assertTrue(any(
                        failure.startswith("cross_layer_private_field_accesses:")
                        for failure in p62["threshold_failures"]
                    ), (label, p62["threshold_failures"]))
                    runtime_hits = [
                        v for v in p62["violations"]
                        if v["path"] == rel and v["owner_group"] == "runtime"
                        and v["symbol"] in expected_fields
                    ]
                    self.assertTrue(runtime_hits, (label, p62["violations"]))
                    self.assertTrue(all(
                        v["rule"] == cl.RULE_OWNERSHIP_PRIVATE_FIELD_ACCESS
                        for v in runtime_hits
                    ), (label, runtime_hits))
                    self.assertFalse(any(
                        p["path"] == rel and p["owner_group"] == "runtime"
                        for p in p62["pending_legacy"]
                    ), (label, p62["pending_legacy"]))

        # Runtime owner itself remains allowed to access its private fields.
        files = self._clean_files()
        files[cl.RUNTIME_CALLER_ALLOCATED_IMPL] += textwrap.dedent(
            """
            int runtime_owner_probe(litenpu_rt_workspace_t *ws,
                                    litenpu_rt_model_t *rt,
                                    litenpu_rt_sync_state_t *sync)
            {
                return (int)(ws->lifecycle_state + rt->initialized +
                             sync->range_used);
            }
            """
        )
        with _synthetic_tree(files) as root:
            p62 = om.build_metrics_payload("P6.S2", repo_root=root)
            self.assertEqual(p62["threshold_failures"], [])
            self.assertEqual(p62["violations"], [])
            self.assertEqual(p62["pending_legacy"], [])
            self.assertEqual(
                p62["metrics"]["runtime_caller_allocated_contract_failures"], 0
            )

        # CLI failure writes JSON and returns rc=1 for P6.S2.
        files = self._clean_files()
        files["driver/common/litenpu_exec_core.c"] += (
            "\nint runtime_probe(litenpu_rt_model_t *rt) { return rt->initialized; }\n"
        )
        with _synthetic_tree(files) as root:
            out_path = root / "p6s2_failed.json"
            proc = _run_metrics([
                "--stage", "P6.S2", "--repo-root", str(root), "--out", str(out_path),
            ])
            self.assertEqual(proc.returncode, 1, proc.stderr)
            self.assertTrue(out_path.is_file())
            payload = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertTrue(any(
                failure.startswith("cross_layer_private_field_accesses:")
                for failure in payload["threshold_failures"]
            ), payload["threshold_failures"])
            self.assertTrue(any(
                v["rule"] == cl.RULE_OWNERSHIP_PRIVATE_FIELD_ACCESS
                and v["owner_group"] == "runtime"
                and v["symbol"] == "initialized"
                for v in payload["violations"]
            ), payload["violations"])

    def test_02_runtime_accessor_contract_metric_is_informational(self):
        from tools import ownership_metrics as om

        files = self._clean_files()
        files[cl.RUNTIME_CALLER_ALLOCATED_HEADER] = files[
            cl.RUNTIME_CALLER_ALLOCATED_HEADER
        ].replace(
            "void litenpu_rt_model_get_shared_templates_state(void);\n", ""
        )
        with _synthetic_tree(files) as root:
            p62 = om.build_metrics_payload("P6.S2", repo_root=root)
            self.assertEqual(
                p62["metrics"]["runtime_caller_allocated_contract_failures"], 1
            )
            # Informational only: field/include thresholds remain independent and green;
            # manifest completeness/contract tests fail closed on missing accessors.
            self.assertEqual(p62["threshold_failures"], [])
            self.assertEqual(p62["violations"], [])
            failures = cl.ownership_runtime_caller_allocated_contract_failures(root)
            self.assertTrue(any(
                "accessor declaration missing: "
                "litenpu_rt_model_get_shared_templates_state" in f
                for f in failures
            ), failures)

    def test_03_repo_p6s2_metrics_gate_and_no_pending_runtime(self):
        from tools import ownership_metrics as om

        self.assertEqual(
            cl.ownership_runtime_caller_allocated_contract_failures(cl.REPO_ROOT),
            [],
        )
        expected_active_p6s2 = [
            "call_chain_max_hops",
            "cross_layer_private_field_accesses",
            "direct_bypass_calls",
            "last_error_storage_declarations",
            "ownership_include_direction",
            "representative_call_chains_incomplete",
            "session_shell_violations",
            "single_error_diag_owner_failures",
        ]
        expected_active_p6s3 = sorted([
            *expected_active_p6s2,
            "runtime_probe_direct_field_accesses",
        ])
        for stage in ("P6.S2", "P6.S3", "P6.S4"):
            with self.subTest(stage=stage):
                payload = _real_repo_metrics_payload(stage)
                self.assertEqual(payload["stage"], stage)
                expected_active = (
                    expected_active_p6s2 if stage == "P6.S2"
                    else expected_active_p6s3
                )
                self.assertEqual(payload["active_metrics"], expected_active)
                self.assertEqual(payload["threshold_failures"], [])
                self.assertEqual(payload["violations"], [])
                self.assertEqual(
                    payload["metrics"]["cross_layer_private_field_accesses"], 0
                )
                self.assertEqual(
                    payload["metrics"]["ownership_include_direction"], 0
                )
                self.assertEqual(
                    payload["metrics"]
                    ["runtime_caller_allocated_contract_failures"],
                    0,
                )
                self.assertEqual(
                    payload["metrics"]["runtime_probe_direct_field_accesses"], 0
                )
                # P6.S2 production migration must leave no runtime/runner
                # pending legacy accesses; only future-stage groups (P7/P8)
                # may remain informational.
                self.assertFalse(any(
                    p["owner_group"] in (
                        "runtime", "runner", "executor", "liveness", "layout",
                        "plan_cache", "bo", "backend", "entry", "core",
                        "model_api",
                    )
                    for p in payload["pending_legacy"]
                ), payload["pending_legacy"])
                self.assertTrue(all(c["complete"] for c in payload["call_chains"]))
        # P6 is an alias of the P6.S4 active set/thresholds.
        self.assertEqual(om.STAGE_THRESHOLDS["P6"], om.STAGE_THRESHOLDS["P6.S4"])
        self.assertEqual(sorted(om.STAGE_THRESHOLDS["P6"]), expected_active_p6s3)


class TestOwnershipMetricsP6S3Activation(unittest.TestCase):
    def _clean_files(self) -> dict[str, str]:
        return _runtime_clean_files(
            TestOwnershipMetricsCLI()._minimal_clean_repo_files()
        )

    @staticmethod
    def _probe_python_source(c_code: str) -> str:
        return 'PROBE_C = r"""\n' + textwrap.dedent(c_code) + '\n"""\n'

    def test_00_runtime_probe_scanner_positives_negatives_and_scope(self):
        negative_cases = {
            "workspace_direct": (
                """
                void f(litenpu_rt_workspace_t *ws)
                {
                    int a = ws->initialized;
                    int b = ws->diag.code;
                    int c = ws->scratch_bytes;
                }
                """,
                {"initialized", "diag", "scratch_bytes"},
            ),
            "sync_chain": (
                """
                void f(litenpu_rt_workspace_t *ws)
                {
                    int a = ws->sync_state->bind_valid;
                }
                """,
                {"sync_state", "bind_valid"},
            ),
            "model_alias_chain": (
                """
                int f(litenpu_rt_model_t *rt)
                {
                    litenpu_rt_model_t *alias = rt;
                    return alias->loaded.templates_bytes;
                }
                """,
                {"loaded"},
            ),
            "cast_param": (
                """
                int f(void *raw)
                {
                    return ((litenpu_rt_model_t *)raw)->slot_count;
                }
                """,
                {"slot_count"},
            ),
            "accessor_return_model": (
                """
                int f(litenpu_rt_workspace_t *ws)
                {
                    return litenpu_rt_workspace_get_model(ws)->core_id;
                }
                """,
                {"core_id"},
            ),
            "accessor_return_rt_model": (
                """
                int f(litenpu_model_t *model)
                {
                    return litenpu_model_get_rt_model(model)->initialized;
                }
                """,
                {"initialized"},
            ),
            "accessor_return_sync": (
                """
                int f(litenpu_rt_workspace_t *ws)
                {
                    return litenpu_rt_workspace_sync_state(ws)->bind_version;
                }
                """,
                {"bind_version"},
            ),
            "wcfg_sync_deref": (
                """
                int f(litenpu_rt_workspace_cfg_t *wcfg,
                      litenpu_rt_sync_state_t *sync)
                {
                    wcfg->sync_state = sync;
                    return wcfg->sync_state->bind_version;
                }
                """,
                {"bind_version"},
            ),
            "sync_mutation": (
                """
                void f(litenpu_rt_sync_state_t *sync)
                {
                    sync->bind_valid = false;
                }
                """,
                {"bind_valid"},
            ),
            "array_subscript": (
                """
                int f(void)
                {
                    litenpu_rt_workspace_t ws[2];
                    return ws[1].initialized;
                }
                """,
                {"initialized"},
            ),
            "array_pointer_subscript": (
                """
                uint64_t f(void)
                {
                    litenpu_rt_workspace_t *ws[2];
                    return ws[1]->scratch_bytes;
                }
                """,
                {"scratch_bytes"},
            ),
            "typedef_alias": (
                """
                typedef litenpu_rt_model_t rt_alias_t;
                int f(rt_alias_t *rt)
                {
                    return rt->core_id;
                }
                """,
                {"core_id"},
            ),
            "local_helper_return": (
                """
                static litenpu_rt_sync_state_t *probe_sync(void);
                int f(void)
                {
                    return probe_sync()->bind_version;
                }
                """,
                {"bind_version"},
            ),
        }
        for label, (c_code, expected_symbols) in negative_cases.items():
            with self.subTest(case=label):
                source = self._probe_python_source(c_code)
                hits = cl.scan_runtime_probe_python_source(
                    "test/test_runtime_probe.py", source
                )
                self.assertTrue(hits, label)
                self.assertTrue(
                    expected_symbols.issubset({v.symbol for v in hits}),
                    (label, expected_symbols, [v.symbol for v in hits]),
                )
                self.assertTrue(all(
                    v.rule == cl.RULE_RUNTIME_PROBE_DIRECT_FIELD_ACCESS
                    for v in hits
                ), hits)
                self.assertTrue(all(v.path == "test/test_runtime_probe.py" for v in hits))
                self.assertGreaterEqual(min(v.line for v in hits), 1)

        # Comments and C string literals inside embedded harness code are ignored.
        comment_only = self._probe_python_source(
            """
            void f(litenpu_rt_workspace_t *ws)
            {
                /* ws->initialized; ws->sync_state->bind_valid; */
                const char *message = "rt->initialized ws->diag";
                (void)message;
                (void)ws;
            }
            """
        )
        self.assertEqual(
            cl.scan_runtime_probe_python_source(
                "test/test_comment_probe.py", comment_only
            ),
            [],
        )

        # Allowed full-type stack/static declarations, accessor-only reads/mutators,
        # non-runtime getter return values, and `wcfg.sync_state` pointer assignment.
        allowed_c = r"""
        #include "litenpu_runtime.h"
        void allowed_probe(litenpu_rt_model_t *rt, litenpu_rt_workspace_t *ws,
                           litenpu_rt_sync_state_t *sync,
                           litenpu_rt_workspace_cfg_t *wcfg)
        {
            litenpu_rt_model_t rt_stack;
            litenpu_rt_workspace_t ws_stack;
            litenpu_rt_workspace_t ws_arr[2];
            litenpu_rt_sync_state_t sync_stack;
            litenpu_rt_sync_state_t sync_arr[2];
            litenpu_rt_workspace_cfg_t wcfg_stack;
            typedef litenpu_rt_workspace_t ws_alias_t;
            ws_alias_t ws_alias;
            wcfg->sync_state = sync;
            wcfg_stack.sync_state = &sync_stack;
            int a = litenpu_rt_model_is_initialized(rt);
            int b = litenpu_rt_workspace_is_initialized(ws);
            int c = litenpu_rt_workspace_is_initialized(&ws_stack);
            int d = litenpu_rt_sync_state_bind_valid(sync);
            uint64_t e = litenpu_rt_model_get_loaded(rt)->templates_bytes;
            uint64_t f = litenpu_rt_workspace_get_diag(ws)->required_bytes;
            uint32_t g = litenpu_rt_workspace_sync_bind_version(ws);
            int h = litenpu_rt_workspace_is_initialized(&ws_arr[0]);
            int i = litenpu_rt_workspace_is_initialized(&ws_alias);
            int j = litenpu_rt_sync_state_bind_valid(&sync_arr[1]);
            litenpu_rt_sync_state_set_bind_valid(
                litenpu_rt_workspace_sync_state(&ws_stack), false);
            litenpu_rt_sync_state_set_bind_valid(
                litenpu_rt_workspace_sync_state_const(ws), false);
            (void)a; (void)b; (void)c; (void)d; (void)e; (void)f; (void)g;
            (void)h; (void)i; (void)j;
            (void)rt_stack; (void)sync_stack; (void)ws_alias;
        }
        static litenpu_rt_sync_state_t *probe_sync_alias(
            litenpu_rt_workspace_t *ws)
        {
            return litenpu_rt_workspace_sync_state(ws);
        }
        void allowed_helper_probe(litenpu_rt_workspace_t *ws)
        {
            int k = litenpu_rt_sync_state_bind_valid(probe_sync_alias(ws));
            (void)k;
        }
        """
        allowed_source = self._probe_python_source(allowed_c)
        self.assertEqual(
            cl.scan_runtime_probe_python_source(
                "test/test_allowed_probe.py", allowed_source
            ),
            [],
        )
        # Also exercise repository-level collection on a synthetic tree.
        with _synthetic_tree({
            "test/test_allowed_probe.py": allowed_source,
        }) as root:
            self.assertEqual(
                cl.collect_runtime_probe_direct_field_accesses(root), []
            )
            self.assertEqual(
                cl.scan_runtime_probe_direct_field_access(root, stage="P6.S3"), []
            )

        # Docstrings are skipped; only Python test/profiling files are scanned; the
        # guard's own synthetic fixture suite is explicitly exempt.
        doc_source = (
            '"""Synthetic negative example: '
            'int f(litenpu_rt_model_t *rt) { return rt->initialized; }"""\n'
            "VALUE = 1\n"
        )
        self.assertEqual(
            cl.scan_runtime_probe_python_source("test/test_doc_probe.py", doc_source),
            [],
        )
        self.assertEqual(
            cl.scan_runtime_probe_python_source(
                "test/test_ownership_rules.py", self._probe_python_source(negative_cases["workspace_direct"][0])
            ),
            [],
        )
        self.assertEqual(
            cl.scan_runtime_probe_python_source(
                "test/helper.py", self._probe_python_source(negative_cases["workspace_direct"][0])
            ),
            [],
        )
        self.assertTrue(
            cl.scan_runtime_probe_python_source(
                "test/profiling/sub/dir/probe.py",
                self._probe_python_source(negative_cases["workspace_direct"][0]),
            )
        )

        # Synthetic repo integration: `check_repo` reports the new non-baselined rule.
        files = self._clean_files()
        files["test/test_runtime_probe.py"] = self._probe_python_source(
            negative_cases["workspace_direct"][0]
        )
        with _synthetic_tree(files) as root:
            result = cl.check_repo(root, baseline={"exceptions": []}, use_git=False)
            probe_findings = [
                v for v in result.findings
                if v.rule == cl.RULE_RUNTIME_PROBE_DIRECT_FIELD_ACCESS
            ]
            self.assertTrue(probe_findings)
            self.assertTrue(all(
                v.path == "test/test_runtime_probe.py" and v in result.non_baselined
                for v in probe_findings
            ), probe_findings)
            repo_hits = cl.scan_runtime_probe_direct_field_access(
                root, stage="P6.S3"
            )
            self.assertEqual(
                [(v.path, v.symbol) for v in repo_hits],
                [(v.path, v.symbol) for v in probe_findings],
            )
            self.assertEqual(
                cl.scan_runtime_probe_direct_field_access(root, stage="P6.S2"),
                [],
            )

    def test_01_p6s3_activation_probe_metric_and_fail_closed(self):
        from tools import ownership_metrics as om

        expected_p6s2_metrics = [
            "call_chain_max_hops",
            "cross_layer_private_field_accesses",
            "direct_bypass_calls",
            "last_error_storage_declarations",
            "ownership_include_direction",
            "representative_call_chains_incomplete",
            "session_shell_violations",
            "single_error_diag_owner_failures",
        ]
        expected_p6s3_metrics = sorted([
            *expected_p6s2_metrics,
            "runtime_probe_direct_field_accesses",
        ])
        allowed_files = self._clean_files()
        allowed_files["test/test_allowed_probe.py"] = self._probe_python_source(
            """
            void allowed(litenpu_rt_model_t *rt)
            {
                int a = litenpu_rt_model_is_initialized(rt);
                (void)a;
            }
            """
        )
        with _synthetic_tree(allowed_files) as root:
            for stage in ("P6.S2", "P6.S1"):
                payload = om.build_metrics_payload(stage, repo_root=root)
                self.assertEqual(payload["active_metrics"], expected_p6s2_metrics)
                self.assertEqual(payload["threshold_failures"], [])
                self.assertEqual(payload["violations"], [])
            for stage in ("P6.S3", "P6.S4", "P6"):
                payload = om.build_metrics_payload(stage, repo_root=root)
                self.assertEqual(payload["active_metrics"], expected_p6s3_metrics)
                self.assertEqual(
                    payload["active_thresholds"][
                        "runtime_probe_direct_field_accesses"
                    ],
                    0,
                )
                self.assertEqual(payload["threshold_failures"], [])
                self.assertEqual(payload["violations"], [])
                self.assertEqual(
                    payload["metrics"]["runtime_probe_direct_field_accesses"], 0
                )
            proc = _run_metrics([
                "--stage", "P6.S3", "--repo-root", str(root),
            ])
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(
                json.loads(proc.stdout),
                om.build_metrics_payload("P6.S3", repo_root=root),
            )

        # Probe direct access is informational at P6.S2/P6.S1 (key/threshold behavior
        # preserved: no probe violation/rc failure) and fail-closed at P6.S3+.
        files = self._clean_files()
        files["test/test_runtime_probe.py"] = self._probe_python_source(
            """
            void probe(litenpu_rt_workspace_t *ws)
            {
                int a = ws->initialized;
                (void)a;
            }
            """
        )
        with _synthetic_tree(files) as root:
            p62 = om.build_metrics_payload("P6.S2", repo_root=root)
            self.assertEqual(p62["active_metrics"], expected_p6s2_metrics)
            self.assertEqual(p62["threshold_failures"], [])
            self.assertEqual(p62["violations"], [])
            self.assertGreater(
                p62["metrics"]["runtime_probe_direct_field_accesses"], 0
            )
            p61 = om.build_metrics_payload("P6.S1", repo_root=root)
            self.assertEqual(p61["threshold_failures"], [])
            self.assertEqual(p61["violations"], [])
            for stage in ("P6.S3", "P6.S4", "P6"):
                with self.subTest(stage=stage):
                    payload = om.build_metrics_payload(stage, repo_root=root)
                    self.assertEqual(
                        payload["active_metrics"], expected_p6s3_metrics
                    )
                    self.assertTrue(any(
                        failure.startswith(
                            "runtime_probe_direct_field_accesses:"
                        )
                        for failure in payload["threshold_failures"]
                    ), payload["threshold_failures"])
                    hits = [
                        v for v in payload["violations"]
                        if v["rule"] == cl.RULE_RUNTIME_PROBE_DIRECT_FIELD_ACCESS
                    ]
                    self.assertTrue(hits, payload["violations"])
                    self.assertTrue(all(
                        v["path"] == "test/test_runtime_probe.py"
                        and v["symbol"] == "initialized"
                        and v["owner_group"] == "runtime"
                        for v in hits
                    ), hits)
                    self.assertFalse(any(
                        p["owner_group"] in ("runtime", "workspace", "model")
                        for p in payload["pending_legacy"]
                    ), payload["pending_legacy"])
            # CLI failure still writes complete JSON and returns rc=1 for P6.S3.
            out_path = root / "p6s3_probe_failed.json"
            proc = _run_metrics([
                "--stage", "P6.S3", "--repo-root", str(root),
                "--out", str(out_path),
            ])
            self.assertEqual(proc.returncode, 1, proc.stderr)
            self.assertTrue(out_path.is_file())
            payload = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertTrue(any(
                f.startswith("runtime_probe_direct_field_accesses:")
                for f in payload["threshold_failures"]
            ), payload["threshold_failures"])
            # P6.S2 CLI stays green for the same probe source (behavior preserved).
            p62_proc = _run_metrics([
                "--stage", "P6.S2", "--repo-root", str(root),
            ])
            self.assertEqual(p62_proc.returncode, 0, p62_proc.stderr)
            self.assertEqual(
                json.loads(p62_proc.stdout)["threshold_failures"], []
            )

            # Production runtime direct access remains active alongside probe guard.
            files_prod = dict(files)
            files_prod["driver/common/litenpu_exec_core.c"] = (
                files_prod["driver/common/litenpu_exec_core.c"]
                + "\nint runtime_prod_probe(litenpu_rt_model_t *rt) "
                  "{ return rt->initialized; }\n"
            )
        with _synthetic_tree(files_prod) as root:
            payload = om.build_metrics_payload("P6.S3", repo_root=root)
            failures = set(payload["threshold_failures"])
            self.assertTrue(any(
                f.startswith("cross_layer_private_field_accesses:")
                for f in failures
            ), failures)
            self.assertTrue(any(
                f.startswith("runtime_probe_direct_field_accesses:")
                for f in failures
            ), failures)
            self.assertTrue(any(
                v["path"] == "driver/common/litenpu_exec_core.c"
                and v["rule"] == cl.RULE_OWNERSHIP_PRIVATE_FIELD_ACCESS
                for v in payload["violations"]
            ), payload["violations"])
            # No runtime/workspace/model entries leak into pending_legacy.
            self.assertFalse(any(
                p["owner_group"] in ("runtime", "workspace", "model")
                for p in payload["pending_legacy"]
            ), payload["pending_legacy"])

    def test_02_repo_p6s3_probe_migration_and_metrics_gate(self):
        from tools import ownership_metrics as om

        self.assertEqual(
            cl.collect_runtime_probe_direct_field_accesses(cl.REPO_ROOT),
            [],
        )
        self.assertEqual(
            cl.scan_runtime_probe_direct_field_access(cl.REPO_ROOT, stage="P6.S3"),
            [],
        )
        expected_p6s2_metrics = [
            "call_chain_max_hops",
            "cross_layer_private_field_accesses",
            "direct_bypass_calls",
            "last_error_storage_declarations",
            "ownership_include_direction",
            "representative_call_chains_incomplete",
            "session_shell_violations",
            "single_error_diag_owner_failures",
        ]
        expected_p6s3_metrics = sorted([
            *expected_p6s2_metrics,
            "runtime_probe_direct_field_accesses",
        ])
        p62 = _real_repo_metrics_payload("P6.S2")
        self.assertEqual(p62["active_metrics"], expected_p6s2_metrics)
        self.assertEqual(p62["threshold_failures"], [])
        self.assertEqual(p62["violations"], [])
        self.assertEqual(p62["metrics"]["runtime_probe_direct_field_accesses"], 0)
        for stage in ("P6.S3", "P6.S4"):
            with self.subTest(stage=stage):
                payload = _real_repo_metrics_payload(stage)
                self.assertEqual(payload["stage"], stage)
                self.assertEqual(
                    payload["active_metrics"], expected_p6s3_metrics
                )
                self.assertEqual(
                    payload["active_thresholds"][
                        "runtime_probe_direct_field_accesses"
                    ],
                    0,
                )
                self.assertEqual(payload["threshold_failures"], [])
                self.assertEqual(payload["violations"], [])
                self.assertEqual(
                    payload["metrics"]["runtime_probe_direct_field_accesses"], 0
                )
                self.assertEqual(
                    payload["metrics"]["cross_layer_private_field_accesses"], 0
                )
                self.assertEqual(
                    payload["metrics"]["ownership_include_direction"], 0
                )
                self.assertFalse(any(
                    p["owner_group"] in ("runtime", "workspace", "model")
                    for p in payload["pending_legacy"]
                ), payload["pending_legacy"])
                self.assertTrue(all(c["complete"] for c in payload["call_chains"]))
        # P6 is an alias of the P6.S4 active set/thresholds.
        self.assertEqual(om.STAGE_THRESHOLDS["P6"], om.STAGE_THRESHOLDS["P6.S4"])
        self.assertEqual(sorted(om.STAGE_THRESHOLDS["P6"]), expected_p6s3_metrics)


class TestOwnershipMetricsP6S4Activation(unittest.TestCase):
    def _clean_files(self) -> dict[str, str]:
        return _runtime_clean_files(
            TestOwnershipMetricsCLI()._minimal_clean_repo_files()
        )

    @staticmethod
    def _expected_metrics() -> list[str]:
        return sorted([
            "call_chain_max_hops",
            "cross_layer_private_field_accesses",
            "direct_bypass_calls",
            "last_error_storage_declarations",
            "ownership_include_direction",
            "representative_call_chains_incomplete",
            "runtime_probe_direct_field_accesses",
            "session_shell_violations",
            "single_error_diag_owner_failures",
        ])

    @staticmethod
    def _expected_thresholds() -> dict[str, int]:
        return {
            "call_chain_max_hops": 3,
            "cross_layer_private_field_accesses": 0,
            "direct_bypass_calls": 0,
            "last_error_storage_declarations": 1,
            "ownership_include_direction": 0,
            "representative_call_chains_incomplete": 0,
            "runtime_probe_direct_field_accesses": 0,
            "session_shell_violations": 0,
            "single_error_diag_owner_failures": 0,
        }

    @staticmethod
    def _replace_once(files: dict[str, str], rel: str, old: str, new: str) -> None:
        assert old in files[rel], (rel, old)
        files[rel] = files[rel].replace(old, new, 1)

    def test_00_p6s4_activation_complete_chains_and_determinism(self):
        from tools import ownership_metrics as om

        files = self._clean_files()
        with _synthetic_tree(files) as root:
            first = _run_metrics(["--stage", "P6.S4", "--repo-root", str(root)])
            second = _run_metrics(["--stage", "P6.S4", "--repo-root", str(root)])
            self.assertEqual(first.returncode, 0, first.stderr)
            self.assertEqual(first.stdout, second.stdout, "deterministic P6.S4 JSON")
            payload = json.loads(first.stdout)
            self.assertEqual(
                set(payload),
                {
                    "schema_version", "stage", "base_commit", "head_commit",
                    "active_metrics", "active_thresholds", "metrics",
                    "violations", "include_closure_violations", "call_chains",
                    "max_public_to_leaf_hops", "direct_bypass_calls",
                    "unresolved_calls", "pending_legacy", "threshold_failures",
                },
            )
            self.assertEqual(payload["stage"], "P6.S4")
            self.assertEqual(payload["active_metrics"], self._expected_metrics())
            self.assertEqual(payload["active_thresholds"], self._expected_thresholds())
            self.assertEqual(payload["threshold_failures"], [])
            self.assertEqual(payload["violations"], [])
            self.assertEqual(payload["unresolved_calls"], [])
            self.assertEqual(payload["metrics"]["call_chain_hop_baseline"], 3)
            self.assertEqual(payload["metrics"]["call_chain_max_hops"], 2)
            self.assertEqual(payload["metrics"]["direct_bypass_calls"], 0)
            self.assertEqual(
                payload["metrics"]["representative_call_chains_incomplete"], 0
            )
            self.assertEqual(
                payload["metrics"]["runtime_caller_allocated_contract_failures"], 0
            )
            self.assertEqual(
                payload["metrics"]["runtime_probe_direct_field_accesses"], 0
            )
            self.assertTrue(all(c["complete"] for c in payload["call_chains"]))
            self.assertTrue(all(c["hops"] <= 3 for c in payload["call_chains"]))
            for chain in payload["call_chains"]:
                tiers = [node["tier"] for node in chain["chain"]]
                self.assertEqual(tiers[0], 0)
                self.assertIn(1, tiers)
                self.assertIn(2, tiers)
                self.assertEqual(chain["chain"][0]["symbol"], chain["entry"])

            out_path = root / "p6s4.json"
            written = _run_metrics([
                "--stage", "P6.S4", "--repo-root", str(root),
                "--out", str(out_path),
            ])
            self.assertEqual(written.returncode, 0, written.stderr)
            self.assertEqual(written.stdout, "")
            self.assertEqual(json.loads(out_path.read_text(encoding="utf-8")), payload)

            # P6 phase exit uses the same P6.S4 active metric set/thresholds,
            # and P6.S3/P6.S2 sets remain unchanged.
            p6 = om.build_metrics_payload("P6", repo_root=root)
            self.assertEqual(p6["stage"], "P6")
            self.assertEqual(p6["active_metrics"], self._expected_metrics())
            self.assertEqual(p6["active_thresholds"], self._expected_thresholds())
            self.assertEqual(p6["threshold_failures"], [])
            p63 = om.build_metrics_payload("P6.S3", repo_root=root)
            self.assertEqual(p63["active_metrics"], self._expected_metrics())
            self.assertEqual(p63["active_thresholds"], self._expected_thresholds())
            p62 = om.build_metrics_payload("P6.S2", repo_root=root)
            self.assertEqual(len(p62["active_metrics"]), 8)
            self.assertNotIn("runtime_probe_direct_field_accesses", p62["active_metrics"])

    def test_01_p6s4_hop_and_direct_bypass_fail_closed(self):
        from tools import ownership_metrics as om

        # 0 -> 1 -> 2 -> 1 -> 2 = 4 cross-tier hops (> baseline 3).
        hop_files = self._clean_files()
        self._replace_once(
            hop_files,
            "driver/common/litenpu_exec_core.c",
            "int litenpu_exec_core_run(void) { return lp_probe_leaf(); }",
            "int core_bounce(void) { return runner_leaf(); }\n"
            "int litenpu_exec_core_run(void) { return runner_hop(); }",
        )
        self._replace_once(
            hop_files,
            "driver/common/litenpu_runner.c",
            "int lp_probe_leaf(void) { return 0; }",
            "int runner_hop(void) { return core_bounce(); }\n"
            "int runner_leaf(void) { return 0; }",
        )
        with _synthetic_tree(hop_files) as root:
            out_path = root / "p6s4_hop_failed.json"
            proc = _run_metrics([
                "--stage", "P6.S4", "--repo-root", str(root), "--out", str(out_path),
            ])
            self.assertEqual(proc.returncode, 1, proc.stderr)
            self.assertTrue(out_path.is_file())
            payload = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(payload["metrics"]["call_chain_max_hops"], 4)
            self.assertEqual(payload["max_public_to_leaf_hops"], 4)
            self.assertTrue(all(c["complete"] for c in payload["call_chains"]))
            self.assertEqual(payload["unresolved_calls"], [])
            self.assertTrue(any(
                f.startswith("call_chain_max_hops:") for f in payload["threshold_failures"]
            ), payload["threshold_failures"])

        # Representative public entry directly calling a Tier2 engine function
        # (and directly invoking backend ops) counts as direct bypass.
        bypass_files = self._clean_files()
        self._replace_once(
            bypass_files,
            "driver/common/litenpu_context.c",
            "int litenpu_context_run(void) { return litenpu_exec_core_run(); }",
            "int litenpu_context_run(void) { return lp_probe_leaf(); }",
        )
        with _synthetic_tree(bypass_files) as root:
            payload = om.build_metrics_payload("P6.S4", repo_root=root)
            self.assertGreaterEqual(payload["metrics"]["direct_bypass_calls"], 1)
            self.assertGreaterEqual(payload["direct_bypass_calls"], 1)
            self.assertTrue(any(
                f.startswith("direct_bypass_calls:")
                for f in payload["threshold_failures"]
            ), payload["threshold_failures"])

        backend_bypass = {
            "driver/common/litenpu_context.c": (
                "int litenpu_context_run(void *dev) { return dev->ops->now_us(dev); }\n"
            ),
            "driver/common/litenpu_exec_core.c": "int litenpu_exec_core_probe(void) { return 0; }\n",
            "driver/common/litenpu_runner.c": "int lp_probe_leaf(void) { return 0; }\n",
        }
        with _synthetic_tree(backend_bypass) as root:
            res = cl.analyze_ownership_call_chains(
                root, manifest=cl.OWNERSHIP_MANIFEST
            )
            chain = next(
                c for c in res["call_chains"] if c["entry"] == "litenpu_context_run"
            )
            self.assertEqual(chain["chain"][-1]["symbol"], "backend_ops->now_us")
            self.assertGreaterEqual(res["direct_bypass_calls"], 1)

    def test_02_p6s4_incomplete_and_unresolved_representative_fail_closed(self):
        from tools import ownership_metrics as om

        # Terminal Tier2 with an unresolved external makes the representative
        # chain incomplete and records the unresolved call.
        incomplete_files = self._clean_files()
        self._replace_once(
            incomplete_files,
            "driver/common/litenpu_runner.c",
            "int lp_probe_leaf(void) { return 0; }",
            "int lp_probe_leaf(void) { return unknown_external(); }",
        )
        with _synthetic_tree(incomplete_files) as root:
            payload = om.build_metrics_payload("P6.S4", repo_root=root)
            self.assertGreater(
                payload["metrics"]["representative_call_chains_incomplete"], 0
            )
            self.assertTrue(any(
                f == "call_chain_incomplete:litenpu_context_run"
                for f in payload["threshold_failures"]
            ), payload["threshold_failures"])
            self.assertGreaterEqual(len(payload["unresolved_calls"]), 1)
            entry_unresolved = [
                u for u in payload["unresolved_calls"]
                if u["entry"] == "litenpu_context_run"
            ]
            self.assertTrue(entry_unresolved)
            self.assertTrue(all(
                u["caller"] == "lp_probe_leaf"
                and u["callee"] == "unknown_external"
                and u["path"] == "driver/common/litenpu_runner.c"
                and u["line"] > 0
                and "litenpu_context_run" in u["chain"]
                for u in entry_unresolved
            ), entry_unresolved)
            chain = next(
                c for c in payload["call_chains"]
                if c["entry"] == "litenpu_context_run"
            )
            self.assertFalse(chain["complete"])

        # Even when a leaf is reachable, an unresolved non-ops/external symbol
        # on a representative-chain caller makes the chain incomplete.
        unresolved_chain_files = self._clean_files()
        self._replace_once(
            unresolved_chain_files,
            "driver/common/litenpu_exec_core.c",
            "int litenpu_exec_core_run(void) { return lp_probe_leaf(); }",
            "int litenpu_exec_core_run(void) "
            "{ (void)representative_unknown(); return lp_probe_leaf(); }",
        )
        with _synthetic_tree(unresolved_chain_files) as root:
            payload = om.build_metrics_payload("P6.S4", repo_root=root)
            self.assertGreater(
                payload["metrics"]["representative_call_chains_incomplete"], 0
            )
            self.assertTrue(any(
                f == "call_chain_incomplete:litenpu_context_run"
                for f in payload["threshold_failures"]
            ), payload["threshold_failures"])
            self.assertLessEqual(payload["metrics"]["call_chain_max_hops"], 3)
            entry_unresolved = [
                u for u in payload["unresolved_calls"]
                if u["entry"] == "litenpu_context_run"
            ]
            self.assertTrue(any(
                u["caller"] == "litenpu_exec_core_run"
                and u["callee"] == "representative_unknown"
                for u in entry_unresolved
            ), entry_unresolved)
            chain = next(
                c for c in payload["call_chains"]
                if c["entry"] == "litenpu_context_run"
            )
            self.assertFalse(chain["complete"])

        # CLI writes JSON and returns rc=1 on call-chain failure.
        out_path_root = None
        with _synthetic_tree(incomplete_files) as root:
            out_path = root / "p6s4_incomplete.json"
            proc = _run_metrics([
                "--stage", "P6.S4", "--repo-root", str(root), "--out", str(out_path),
            ])
            self.assertEqual(proc.returncode, 1, proc.stderr)
            self.assertTrue(out_path.is_file())
            out_path_root = out_path
        self.assertIsNotNone(out_path_root)

    def test_03_p6s4_auxiliary_unresolved_info_and_scanner_regressions(self):
        from tools import ownership_metrics as om

        # Unresolved calls in a reachable but non-selected auxiliary branch are
        # informational only and do not make the representative chain incomplete.
        auxiliary_files = self._clean_files()
        self._replace_once(
            auxiliary_files,
            "driver/common/litenpu_exec_core.c",
            "int litenpu_exec_core_run(void) { return lp_probe_leaf(); }",
            "int auxiliary_branch(void) { return auxiliary_unknown(); }\n"
            "int litenpu_exec_core_run(void) "
            "{ auxiliary_branch(); return lp_probe_leaf(); }",
        )
        with _synthetic_tree(auxiliary_files) as root:
            payload = om.build_metrics_payload("P6.S4", repo_root=root)
            self.assertEqual(payload["threshold_failures"], [])
            self.assertTrue(all(c["complete"] for c in payload["call_chains"]))
            self.assertTrue(any(
                u["caller"] == "auxiliary_branch"
                and u["callee"] == "auxiliary_unknown"
                for u in payload["unresolved_calls"]
            ), payload["unresolved_calls"])

        # Scanner regressions: header-defined helpers (including non-static
        # shared-impl functions), calls inside conditions/parenthesized
        # expressions, and local indirect function pointers must resolve
        # without spurious unresolved entries.
        scanner_files = self._clean_files()
        scanner_files["driver/common/litenpu_runner.c"] = textwrap.dedent(
            """
            int lp_probe_leaf(void)
            {
                uint32_t (*rd)(void *) = 0;
                int (*wait_fn)(void) = 0;
                if (rd != 0) {
                    return 0;
                }
                if (shared_header_helper()) {
                    return 0;
                }
                (void)shared_header_helper();
                if (wait_fn != 0) {
                    return wait_fn();
                }
                return 0;
            }
            """
        )
        scanner_files["driver/include/internal/shared_impl.h"] = (
            "int shared_header_helper(void) { return 0; }\n"
        )
        with _synthetic_tree(scanner_files) as root:
            graph = cl._ownership_collect_call_graph(
                root, manifest=cl.OWNERSHIP_MANIFEST
            )
            runner_defs = graph["defs"].get("lp_probe_leaf", [])
            self.assertTrue(runner_defs)
            callees = [c["callee"] for c in runner_defs[0]["calls"]]
            self.assertGreaterEqual(callees.count("shared_header_helper"), 2)
            self.assertNotIn("uint32_t", callees)
            self.assertNotIn("rd", callees)
            self.assertNotIn("wait_fn", callees)
            res = cl.analyze_ownership_call_chains(
                root, manifest=cl.OWNERSHIP_MANIFEST
            )
            self.assertEqual(res["unresolved_calls"], [])
            chain = next(
                c for c in res["call_chains"]
                if c["entry"] == "litenpu_context_run"
            )
            self.assertTrue(chain["complete"])
            self.assertEqual(chain["chain"][-1]["symbol"], "lp_probe_leaf")

    def test_04_repo_p6s4_metrics_gate_and_final_call_chains(self):
        from tools import ownership_metrics as om

        payload = _real_repo_metrics_payload("P6.S4")
        self.assertEqual(payload["stage"], "P6.S4")
        self.assertEqual(payload["active_metrics"], self._expected_metrics())
        self.assertEqual(payload["active_thresholds"], self._expected_thresholds())
        self.assertEqual(payload["threshold_failures"], [])
        self.assertEqual(payload["violations"], [])
        self.assertEqual(payload["unresolved_calls"], [])
        self.assertEqual(payload["metrics"]["cross_layer_private_field_accesses"], 0)
        self.assertEqual(payload["metrics"]["ownership_include_direction"], 0)
        self.assertEqual(
            payload["metrics"]["runtime_caller_allocated_contract_failures"], 0
        )
        self.assertEqual(
            payload["metrics"]["runtime_probe_direct_field_accesses"], 0
        )
        self.assertEqual(payload["metrics"]["call_chain_hop_baseline"], 3)
        self.assertLessEqual(payload["metrics"]["call_chain_max_hops"], 3)
        self.assertEqual(payload["metrics"]["direct_bypass_calls"], 0)
        self.assertEqual(
            payload["metrics"]["representative_call_chains_incomplete"], 0
        )
        self.assertTrue(all(c["complete"] for c in payload["call_chains"]))
        chains_by_entry = {
            chain["entry"]: chain for chain in payload["call_chains"]
        }
        for chain in payload["call_chains"]:
            tiers = [node["tier"] for node in chain["chain"]]
            self.assertEqual(tiers[0], 0)
            self.assertIn(1, tiers)
            self.assertEqual(tiers[-1], 3)
            self.assertTrue(
                chain["chain"][-1]["symbol"].startswith("backend_ops->"),
                chain,
            )
        # The canonical run/poll/wait paths traverse Tier2 engine code
        # before the Tier3 backend leaf; run_batch may reach a backend
        # leaf directly from Tier1 core within the 2-hop budget.
        for entry in (
            "litenpu_context_run",
            "litenpu_context_run_async",
            "litenpu_context_poll",
            "litenpu_context_wait",
            "litenpu_session_run",
            "litenpu_session_run_async",
            "litenpu_session_poll",
            "litenpu_session_wait",
        ):
            tiers = [node["tier"] for node in chains_by_entry[entry]["chain"]]
            self.assertIn(2, tiers, (entry, chains_by_entry[entry]))
        self.assertEqual(
            len(payload["call_chains"]),
            len(cl.OWNERSHIP_MANIFEST["call_chain_representative_entries"]),
        )
        # P6 is an alias of the P6.S4 active set/thresholds.
        self.assertEqual(om.STAGE_THRESHOLDS["P6"], om.STAGE_THRESHOLDS["P6.S4"])
        self.assertEqual(sorted(om.STAGE_THRESHOLDS["P6"]), self._expected_metrics())


    def test_05_p6s4_forwarding_only_wrapper_guard(self):
        # The current tree has no unallowlisted forwarding-only wrapper on any
        # representative public-entry call chain.
        self.assertEqual(
            cl.ownership_forwarding_only_wrapper_findings(cl.REPO_ROOT),
            [],
        )

        clean_files = self._clean_files()
        self._replace_once(
            clean_files,
            "driver/common/litenpu_exec_core.c",
            "int litenpu_exec_core_run(void) { return lp_probe_leaf(); }",
            "int litenpu_exec_core_run(void) "
            "{ int v = 0; (void)v; return lp_probe_leaf(); }",
        )
        with _synthetic_tree(clean_files) as root:
            self.assertEqual(
                cl.ownership_forwarding_only_wrapper_findings(
                    root, manifest=cl.OWNERSHIP_MANIFEST
                ),
                [],
            )

        # Synthetic Tier1 core pass-through wrapper introduced between core_run
        # and the Tier2 engine is detected by the wrapper guard.
        core_files = self._clean_files()
        self._replace_once(
            core_files,
            "driver/common/litenpu_exec_core.c",
            "int litenpu_exec_core_run(void) { return lp_probe_leaf(); }",
            "int core_pass_through(void) { return lp_probe_leaf(); }\n"
            "int litenpu_exec_core_run(void) { return core_pass_through(); }",
        )
        with _synthetic_tree(core_files) as root:
            findings = cl.ownership_forwarding_only_wrapper_findings(
                root, manifest=cl.OWNERSHIP_MANIFEST
            )
            self.assertTrue(any(
                f["symbol"] == "core_pass_through"
                and f["target"] == "lp_probe_leaf"
                and f["path"] == "driver/common/litenpu_exec_core.c"
                for f in findings
            ), findings)

        # Synthetic extra Tier0 entry-layer pass-through wrapper is detected
        # (the representative public entry itself remains allowed as thin shell).
        entry_files = self._clean_files()
        self._replace_once(
            entry_files,
            "driver/common/litenpu_context.c",
            "int litenpu_context_run(void) { return litenpu_exec_core_run(); }",
            "int context_entry_wrapper(void) { return litenpu_exec_core_run(); }\n"
            "int litenpu_context_run(void) { return context_entry_wrapper(); }",
        )
        with _synthetic_tree(entry_files) as root:
            findings = cl.ownership_forwarding_only_wrapper_findings(
                root, manifest=cl.OWNERSHIP_MANIFEST
            )
            self.assertTrue(any(
                f["symbol"] == "context_entry_wrapper"
                and f["entry"] == "litenpu_context_run"
                and f["path"] == "driver/common/litenpu_context.c"
                for f in findings
            ), findings)

    def test_06_p6s4_graph_handle_owner_boundary(self):
        # Core/entry code must not directly dereference prepared-graph or
        # kernel-graph-handle state; the runner owns the bind/commit/invalidate
        # lifecycle through the narrow runner API.
        for stem in (
            "litenpu_context", "litenpu_session",
            "litenpu_exec_core", "litenpu_exec_io",
            "litenpu_exec_async", "litenpu_exec_shape_cache",
            "litenpu_exec_error",
        ):
            rel = "driver/common/" + stem + ".c"
            text = (cl.REPO_ROOT / rel).read_text(encoding="utf-8")
            self.assertNotIn("prepared_graph", text, rel)
            self.assertNotIn("kernel_graph_handle", text, rel)
        for rel in (
            "driver/include/internal/litenpu_exec_core.h",
            "driver/include/internal/litenpu_exec_core_internal.h",
        ):
            text = (cl.REPO_ROOT / rel).read_text(encoding="utf-8")
            self.assertNotIn("prepared_graph", text, rel)
            self.assertNotIn("kernel_graph_handle", text, rel)
        core_text = (
            cl.REPO_ROOT / "driver/common/litenpu_exec_core.c"
        ).read_text(encoding="utf-8")
        self.assertIn("litenpu_runner_kernel_graph_bind_request", core_text)
        runner_h = (
            cl.REPO_ROOT / "driver/include/internal/litenpu_runner.h"
        ).read_text(encoding="utf-8")
        for symbol in (
            "litenpu_runner_kernel_graph_bind_request",
            "litenpu_runner_kernel_graph_commit_prepared",
            "litenpu_runner_kernel_graph_invalidate_active",
        ):
            self.assertIn(symbol, runner_h)


class TestOwnershipMetricsP7S1Activation(unittest.TestCase):
    @staticmethod
    def _expected_metrics() -> list[str]:
        return sorted([
            "call_chain_max_hops",
            "cross_layer_private_field_accesses",
            "direct_bypass_calls",
            "last_error_storage_declarations",
            "ownership_include_direction",
            "representative_call_chains_incomplete",
            "runtime_probe_direct_field_accesses",
            "session_shell_violations",
            "single_error_diag_owner_failures",
        ])

    def test_00_p7s1_retains_p6_active_metrics_and_future_metrics_fail_closed(self):
        from tools import ownership_metrics as om

        self.assertEqual(
            om.STAGE_THRESHOLDS["P7.S1"], om.STAGE_THRESHOLDS["P6.S3"]
        )
        payload = _real_repo_metrics_payload("P7.S1")
        self.assertEqual(payload["stage"], "P7.S1")
        self.assertEqual(payload["active_metrics"], self._expected_metrics())
        self.assertEqual(payload["threshold_failures"], [])
        self.assertEqual(payload["violations"], [])
        self.assertEqual(
            payload["metrics"]["cross_layer_private_field_accesses"], 0
        )
        self.assertEqual(payload["metrics"]["ownership_include_direction"], 0)
        self.assertEqual(
            payload["metrics"]["runtime_probe_direct_field_accesses"], 0
        )
        self.assertTrue(all(c["complete"] for c in payload["call_chains"]))
        # P7.S1 records no new active metrics; scheduler/kernel future activations
        # (P7.S2) and P7_EXTRA metrics remain informational/not-yet-active but are
        # populated by their real scanners (never null/fake-zero).
        for key in (
            "prepared_graph_cross_layer_ptrs",
            "session_executor_direct_kops",
            "graph_handle_owner_violations",
        ):
            self.assertNotIn(key, payload["active_metrics"])
            self.assertIsInstance(payload["metrics"][key], int)
        for key in (
            "validator_submodule_violations",
            "operator_registry_parity_failures",
            "operator_metadata_manual_mirror_findings",
        ):
            self.assertNotIn(key, payload["active_metrics"])
            self.assertIsNone(payload["metrics"][key])
        # P7.S1 keeps P6 thresholds/informational classification; after P7.S2-A
        # migrated the scheduler/kernel accesses there are no unmigrated pending
        # accesses left (empty pending_legacy, still informational).
        self.assertEqual(payload["pending_legacy"], [])
        # Deterministic JSON and P7.S3 activation remain intact on the clean tree.
        second = _real_repo_metrics_payload("P7.S1")
        self.assertEqual(payload, second)
        p7s3 = _real_repo_metrics_payload("P7.S3")
        self.assertEqual(p7s3["threshold_failures"], [])


class TestOwnershipMetricsP7S2Activation(unittest.TestCase):
    @staticmethod
    def _expected_metrics() -> list[str]:
        return TestOwnershipMetricsP7S1Activation._expected_metrics()

    @staticmethod
    def _expected_thresholds() -> dict[str, int]:
        return {
            "call_chain_max_hops": 3,
            "cross_layer_private_field_accesses": 0,
            "direct_bypass_calls": 0,
            "last_error_storage_declarations": 1,
            "ownership_include_direction": 0,
            "representative_call_chains_incomplete": 0,
            "runtime_probe_direct_field_accesses": 0,
            "session_shell_violations": 0,
            "single_error_diag_owner_failures": 0,
        }

    def _clean_files(self) -> dict[str, str]:
        files = _runtime_clean_files(
            TestOwnershipMetricsCLI()._minimal_clean_repo_files()
        )
        files["driver/common/litenpu_internal.h"] = textwrap.dedent(
            """
            typedef struct litenpu_device litenpu_device_t;
            """
        )
        files["driver/kernel/core/npu_drv.h"] = textwrap.dedent(
            """
            #include "uapi/litenpu.h"
            #include "litenpu_driver.h"
            #include "litenpu_hw_regs.h"
            #include "litenpu_reloc_binding.h"
            #include "litenpu_scheduler.h"
            struct npu_dev { litenpu_device_t *ldev; };
            """
        )
        files["driver/kernel/core/npu_queue.c"] = textwrap.dedent(
            """
            #include "npu_drv.h"
            int npu_queue_probe(litenpu_device_t *ldev)
            {
                return (int)litenpu_sched_default_timeout_ms(ldev);
            }
            """
        )
        files["driver/kernel/bus/npu_platform.c"] = '#include "npu_drv.h"\n'
        files["driver/common/litenpu_scheduler.c"] = textwrap.dedent(
            """
            #include "litenpu_scheduler.h"
            uint32_t litenpu_sched_default_timeout_ms(const litenpu_device_t *dev)
            {
                return (dev != 0) ? dev->default_timeout_ms : 0u;
            }
            """
        )
        files["driver/common/litenpu_scheduler_wait.c"] = (
            '#include "litenpu_scheduler.h"\n'
        )
        return files

    def test_00_p7s2_activation_clean_contract_and_future_fail_closed(self):
        from tools import ownership_metrics as om

        with _synthetic_tree(self._clean_files()) as root:
            payload = om.build_metrics_payload("P7.S2", repo_root=root)
            self.assertEqual(payload["stage"], "P7.S2")
            self.assertEqual(payload["active_metrics"], self._expected_metrics())
            self.assertEqual(payload["active_thresholds"], self._expected_thresholds())
            self.assertEqual(payload["threshold_failures"], [])
            self.assertEqual(payload["violations"], [])
            self.assertEqual(payload["pending_legacy"], [])
            self.assertEqual(
                payload["metrics"]["cross_layer_private_field_accesses"], 0
            )
            self.assertEqual(payload["metrics"]["ownership_include_direction"], 0)
            self.assertEqual(
                payload["metrics"]["runtime_probe_direct_field_accesses"], 0
            )
            self.assertTrue(all(c["complete"] for c in payload["call_chains"]))
            for key in (
                "prepared_graph_cross_layer_ptrs",
                "session_executor_direct_kops",
                "graph_handle_owner_violations",
            ):
                self.assertNotIn(key, payload["active_metrics"])
                self.assertEqual(payload["metrics"][key], 0)
            for key in (
                "validator_submodule_violations",
                "operator_registry_parity_failures",
                "operator_metadata_manual_mirror_findings",
            ):
                self.assertNotIn(key, payload["active_metrics"])
                self.assertIsNone(payload["metrics"][key])
            self.assertEqual(
                om.STAGE_THRESHOLDS["P7.S2"], om.STAGE_THRESHOLDS["P6.S3"]
            )
            # P7.S1/P6 semantics remain unchanged (same thresholds; scheduler/
            # kernel groups remain informational pending_legacy at P7.S1).
            p71 = om.build_metrics_payload("P7.S1", repo_root=root)
            self.assertEqual(p71["threshold_failures"], [])
            self.assertEqual(p71["violations"], [])
            p63 = om.build_metrics_payload("P6.S3", repo_root=root)
            self.assertEqual(p63["threshold_failures"], [])
            # P7.S3 activates the 3 P7 single-owner metrics on the clean tree.
            p73 = om.build_metrics_payload("P7.S3", repo_root=root)
            self.assertEqual(p73["threshold_failures"], [])
            self.assertEqual(p73["violations"], [])
            # P8.S1-S3 retain P5-P7 metrics; P8.S4 activates the validator metric;
            # P8.S7/S8 and P10 are fully active with real parity/mirror scanners.
            p8s1 = om.build_metrics_payload("P8.S1", repo_root=root)
            self.assertEqual(p8s1["active_metrics"], sorted([
                *TestOwnershipMetricsP7S1Activation._expected_metrics(),
                "prepared_graph_cross_layer_ptrs",
                "session_executor_direct_kops",
                "graph_handle_owner_violations",
            ]))
            self.assertEqual(p8s1["threshold_failures"], [])
            p8s4 = om.build_metrics_payload("P8.S4", repo_root=root)
            self.assertEqual(p8s4["active_metrics"], sorted([
                *TestOwnershipMetricsP7S1Activation._expected_metrics(),
                "prepared_graph_cross_layer_ptrs",
                "session_executor_direct_kops",
                "graph_handle_owner_violations",
                "validator_submodule_violations",
            ]))
            self.assertEqual(p8s4["threshold_failures"], [])
            self.assertEqual(p8s4["metrics"]["validator_submodule_violations"], 0)
            first = _run_metrics([
                "--stage", "P7.S2", "--repo-root", str(root),
            ])
            second = _run_metrics([
                "--stage", "P7.S2", "--repo-root", str(root),
            ])
            self.assertEqual(first.returncode, 0, first.stderr)
            self.assertEqual(first.stdout, second.stdout)
            self.assertEqual(json.loads(first.stdout), payload)

    def test_01_p7s2_kernel_scheduler_runner_session_mutations_fail_closed(self):
        from tools import ownership_metrics as om

        mutations = {
            "kernel_direct_field": (
                "driver/kernel/core/npu_queue.c",
                "int probe(litenpu_device_t *ldev) "
                "{ return (int)ldev->cores[0].active_jobs; }\n",
                "cross_layer_private_field_accesses",
                cl.RULE_OWNERSHIP_PRIVATE_FIELD_ACCESS,
                "scheduler",
            ),
            "kernel_direct_job_slots": (
                "driver/kernel/core/npu_queue.c",
                "int probe(litenpu_device_t *ldev) "
                "{ return (int)ldev->job_slots[0].status_rc; }\n",
                "cross_layer_private_field_accesses",
                cl.RULE_OWNERSHIP_PRIVATE_FIELD_ACCESS,
                "scheduler",
            ),
            "kernel_alias_cast": (
                "driver/kernel/core/npu_queue.c",
                "int probe(void *opaque) { litenpu_device_t *d = "
                "(litenpu_device_t *)opaque; litenpu_device_t *alias = d; "
                "return (int)alias->retired_job_tail; }\n",
                "cross_layer_private_field_accesses",
                cl.RULE_OWNERSHIP_PRIVATE_FIELD_ACCESS,
                "scheduler",
            ),
            "kernel_chain": (
                "driver/kernel/core/npu_queue.c",
                "int probe(struct npu_dev *nd) "
                "{ return (int)nd->ldev->job_slot_cap; }\n",
                "cross_layer_private_field_accesses",
                cl.RULE_OWNERSHIP_PRIVATE_FIELD_ACCESS,
                "scheduler",
            ),
            "kernel_slot_reserved": (
                "driver/kernel/core/npu_queue.c",
                "int probe(litenpu_sched_job_slot_t *slot) "
                "{ return slot->reserved[0]; }\n",
                "cross_layer_private_field_accesses",
                cl.RULE_OWNERSHIP_PRIVATE_FIELD_ACCESS,
                "scheduler",
            ),
            "kernel_session_field": (
                "driver/kernel/core/npu_queue.c",
                "int probe(litenpu_session_t *s) { return s->core != 0; }\n",
                "cross_layer_private_field_accesses",
                cl.RULE_OWNERSHIP_PRIVATE_FIELD_ACCESS,
                "entry",
            ),
            "scheduler_private_in_shared_header": (
                "driver/common/litenpu_internal.h",
                "int probe(litenpu_sched_job_slot_t *slot) "
                "{ return slot->reserved[0]; }\n",
                "cross_layer_private_field_accesses",
                cl.RULE_OWNERSHIP_PRIVATE_FIELD_ACCESS,
                "scheduler",
            ),
            "kernel_internal_include": (
                "driver/kernel/core/npu_queue.c",
                '#include "litenpu_internal.h"\n',
                "ownership_include_direction",
                cl.RULE_OWNERSHIP_INCLUDE_DIRECTION,
                None,
            ),
            "kernel_scheduler_private_include": (
                "driver/kernel/core/npu_queue.c",
                '#include "litenpu_scheduler_internal.h"\n',
                "ownership_include_direction",
                cl.RULE_OWNERSHIP_INCLUDE_DIRECTION,
                None,
            ),
            "kernel_runner_private_include": (
                "driver/kernel/core/npu_queue.c",
                '#include "litenpu_runner_private.h"\n',
                "ownership_include_direction",
                cl.RULE_OWNERSHIP_INCLUDE_DIRECTION,
                None,
            ),
            "kernel_session_include": (
                "driver/kernel/core/npu_queue.c",
                '#include "litenpu_session.h"\n',
                "ownership_include_direction",
                cl.RULE_OWNERSHIP_INCLUDE_DIRECTION,
                None,
            ),
        }
        for label, (rel, addition, metric_key, expected_rule, expected_owner) in mutations.items():
            with self.subTest(case=label):
                files = self._clean_files()
                files[rel] = files[rel] + addition
                with _synthetic_tree(files) as root:
                    # Earlier stages remain unchanged for the P7.S2-specific boundary.
                    if label not in ("kernel_runner_private_include",):
                        p71 = om.build_metrics_payload("P7.S1", repo_root=root)
                        self.assertEqual(p71["threshold_failures"], [], label)
                        if expected_rule == cl.RULE_OWNERSHIP_PRIVATE_FIELD_ACCESS:
                            self.assertTrue(
                                any(
                                    item["field"]
                                    for item in p71["pending_legacy"]
                                ),
                                (label, p71["pending_legacy"]),
                            )
                    p72 = om.build_metrics_payload("P7.S2", repo_root=root)
                    self.assertTrue(
                        any(
                            f.startswith(metric_key + ":")
                            for f in p72["threshold_failures"]
                        ),
                        (label, p72["threshold_failures"]),
                    )
                    self.assertTrue(
                        any(
                            v["rule"] == expected_rule
                            and v["path"] == rel
                            and (
                                expected_owner is None
                                or v["owner_group"] == expected_owner
                            )
                            for v in p72["violations"]
                        ),
                        (label, p72["violations"]),
                    )
            # CLI returns rc=1 and still writes the JSON payload on failure.
            if label == "kernel_direct_field":
                files = self._clean_files()
                files[rel] = files[rel] + addition
                with _synthetic_tree(files) as root:
                    out_path = root / "p7s2_failed.json"
                    proc = _run_metrics([
                        "--stage", "P7.S2", "--repo-root", str(root),
                        "--out", str(out_path),
                    ])
                    self.assertEqual(proc.returncode, 1, proc.stderr)
                    self.assertTrue(out_path.is_file())
                    failed = json.loads(out_path.read_text(encoding="utf-8"))
                    self.assertTrue(failed["threshold_failures"])
                    self.assertTrue(failed["violations"])

    def test_02_repo_p7s2_activation_gate_and_no_scheduler_pending(self):
        from tools import ownership_metrics as om

        self.assertEqual(cl.ownership_kernel_shared_contract_failures(), [])
        npu_queue = (
            cl.REPO_ROOT / "driver/kernel/core/npu_queue.c"
        ).read_text(encoding="utf-8")
        self.assertNotIn("litenpu_internal.h", npu_queue)
        self.assertEqual(
            cl.scan_kernel_core_source(
                "driver/kernel/core/npu_queue.c", npu_queue
            ),
            [],
        )
        payload = _real_repo_metrics_payload("P7.S2")
        self.assertEqual(payload["stage"], "P7.S2")
        self.assertEqual(payload["active_metrics"], self._expected_metrics())
        self.assertEqual(payload["active_thresholds"], self._expected_thresholds())
        self.assertEqual(payload["threshold_failures"], [])
        self.assertEqual(payload["violations"], [])
        self.assertEqual(payload["pending_legacy"], [])
        self.assertEqual(
            payload["metrics"]["cross_layer_private_field_accesses"], 0
        )
        self.assertEqual(
            payload["metrics"]["ownership_include_direction"], 0
        )
        self.assertEqual(
            payload["metrics"]["runtime_probe_direct_field_accesses"], 0
        )
        self.assertTrue(all(c["complete"] for c in payload["call_chains"]))
        self.assertEqual(
            om.STAGE_THRESHOLDS["P7.S2"], om.STAGE_THRESHOLDS["P6.S3"]
        )
        second = _real_repo_metrics_payload("P7.S2")
        self.assertEqual(payload, second)
        p71 = _real_repo_metrics_payload("P7.S1")
        self.assertEqual(p71["threshold_failures"], [])
        self.assertEqual(p71["violations"], [])
        p73 = _real_repo_metrics_payload("P7.S3")
        self.assertEqual(p73["threshold_failures"], [])
        self.assertEqual(p73["violations"], [])


class TestOwnershipMetricsP7S3Activation(unittest.TestCase):
    @staticmethod
    def _base_metrics() -> list[str]:
        return TestOwnershipMetricsP7S2Activation._expected_metrics()

    @classmethod
    def _expected_metrics(cls) -> list[str]:
        return sorted([
            *cls._base_metrics(),
            "prepared_graph_cross_layer_ptrs",
            "session_executor_direct_kops",
            "graph_handle_owner_violations",
        ])

    @classmethod
    def _expected_thresholds(cls) -> dict[str, int]:
        thresholds = dict(TestOwnershipMetricsP7S2Activation._expected_thresholds())
        thresholds.update({
            "prepared_graph_cross_layer_ptrs": 0,
            "session_executor_direct_kops": 0,
            "graph_handle_owner_violations": 0,
        })
        return thresholds

    def _clean_files(self) -> dict[str, str]:
        files = TestOwnershipMetricsP7S2Activation()._clean_files()
        files["driver/common/litenpu_executor.c"] = textwrap.dedent(
            """
            #include "litenpu_executor.h"
            int litenpu_exec_probe(void) { return 0; }
            """
        )
        # Runner kg cache is the single allowed graph-handle owner; scheduler owns
        # the low-level graph-handle lifecycle primitives.
        files["driver/common/litenpu_runner_kg.c"] = textwrap.dedent(
            """
            typedef struct litenpu_kernel_graph_entry {
                uint32_t handle;
            } litenpu_kernel_graph_entry_t;
            static litenpu_kernel_graph_entry_t *kg_cache;
            int litenpu_runner_kernel_graph_bind_request(void)
            {
                return (kg_cache != 0) ? 1 : 0;
            }
            """
        )
        files["driver/common/litenpu_scheduler.c"] = textwrap.dedent(
            """
            #include "litenpu_scheduler.h"
            uint32_t litenpu_sched_default_timeout_ms(const litenpu_device_t *dev)
            {
                return (dev != 0) ? dev->default_timeout_ms : 0u;
            }
            int litenpu_sched_kernel_graph_release_handle(
                void *dev, uint32_t *handle_ptr)
            {
                (void)dev;
                *handle_ptr = 0u;
                return 0;
            }
            int litenpu_sched_ensure_kernel_graph(
                void *dev, const void *graph, uint32_t *handle_out)
            {
                (void)dev; (void)graph;
                *handle_out = 0u;
                return 0;
            }
            """
        )
        files["driver/backends/backend_npu_dev.c"] = textwrap.dedent(
            """
            #include "litenpu_driver.h"
            int npu_dev_probe(void) { return 0; }
            """
        )
        files["driver/backends/linux_file_io.c"] = textwrap.dedent(
            """
            #include "litenpu_driver.h"
            int litenpu_model_load_file_probe(void) { return 0; }
            """
        )
        return files

    def test_00_p7s3_activation_manifest_clean_contract_and_determinism(self):
        from tools import ownership_metrics as om

        section = cl.OWNERSHIP_MANIFEST["kernel_graph_boundary"]
        self.assertEqual(section["activation"], "P7.S3")
        self.assertEqual(section["owner_group"], "runner")
        self.assertEqual(section["rules"], {
            "prepared_graph_cross_layer_ptrs": cl.RULE_PREPARED_GRAPH_CROSS_LAYER_PTR,
            "session_executor_direct_kops": cl.RULE_SESSION_EXECUTOR_DIRECT_KOPS,
            "graph_handle_owner_violations": cl.RULE_GRAPH_HANDLE_OWNER_VIOLATION,
        })
        for rule in section["rules"].values():
            self.assertIn(rule, cl.OWNERSHIP_RULES)
            self.assertIn(rule, cl.RULE_NAMES)
        self.assertEqual(
            tuple(section["prepared_graph_scan_groups"]),
            cl.P7S3_PREPARED_GRAPH_SCAN_GROUPS,
        )
        self.assertEqual(
            tuple(section["prepared_graph_scan_headers"]),
            cl.P7S3_PREPARED_GRAPH_SCAN_HEADERS,
        )
        self.assertEqual(
            tuple(section["prepared_graph_tokens"]),
            cl.P7S3_PREPARED_GRAPH_TOKENS,
        )
        self.assertEqual(
            tuple(section["kops_scan_files"]),
            cl.P7S3_KOPS_SCAN_FILES,
        )
        self.assertEqual(
            tuple(section["kops_forbidden_tokens"]),
            cl.P7S3_KOPS_FORBIDDEN_TOKENS,
        )
        self.assertEqual(
            frozenset(section["graph_cache_owner_files"]),
            cl.P7S3_GRAPH_CACHE_OWNER_FILES,
        )
        self.assertEqual(
            tuple(section["graph_cache_tokens"]),
            cl.P7S3_GRAPH_CACHE_TOKENS,
        )
        self.assertEqual(
            frozenset(section["graph_handle_field_files"]),
            cl.P7S3_GRAPH_HANDLE_FIELD_FILES,
        )
        self.assertEqual(
            tuple(section["scheduler_graph_handle_functions"]),
            cl.P7S3_SCHED_GRAPH_HANDLE_FUNCTIONS,
        )
        self.assertEqual(
            frozenset(section["scheduler_graph_handle_call_files"]),
            cl.P7S3_SCHED_GRAPH_HANDLE_CALL_FILES,
        )
        self.assertEqual(
            cl.ownership_manifest_consistency_failures(cl.REPO_ROOT), []
        )
        self.assertEqual(
            om.STAGE_THRESHOLDS["P7.S3"], self._expected_thresholds()
        )
        self.assertEqual(
            om.STAGE_THRESHOLDS["P7"], self._expected_thresholds()
        )
        # P7.S1/P7.S2 active key sets stay the fixed 9-key P6 set.
        self.assertEqual(
            sorted(om.STAGE_THRESHOLDS["P7.S1"]),
            sorted(self._base_metrics()),
        )
        self.assertEqual(
            sorted(om.STAGE_THRESHOLDS["P7.S2"]),
            sorted(self._base_metrics()),
        )

        with _synthetic_tree(self._clean_files()) as root:
            first = _run_metrics(["--stage", "P7.S3", "--repo-root", str(root)])
            second = _run_metrics(["--stage", "P7.S3", "--repo-root", str(root)])
            self.assertEqual(first.returncode, 0, first.stderr)
            self.assertEqual(first.stdout, second.stdout)
            payload = json.loads(first.stdout)
            self.assertEqual(
                set(payload),
                {
                    "schema_version", "stage", "base_commit", "head_commit",
                    "active_metrics", "active_thresholds", "metrics",
                    "violations", "include_closure_violations", "call_chains",
                    "max_public_to_leaf_hops", "direct_bypass_calls",
                    "unresolved_calls", "pending_legacy", "threshold_failures",
                },
            )
            self.assertEqual(payload["stage"], "P7.S3")
            self.assertEqual(payload["active_metrics"], self._expected_metrics())
            self.assertEqual(
                payload["active_thresholds"], self._expected_thresholds()
            )
            self.assertEqual(payload["threshold_failures"], [])
            self.assertEqual(payload["violations"], [])
            self.assertEqual(payload["pending_legacy"], [])
            for key in (
                "prepared_graph_cross_layer_ptrs",
                "session_executor_direct_kops",
                "graph_handle_owner_violations",
            ):
                self.assertEqual(payload["metrics"][key], 0, key)
            self.assertEqual(
                payload["metrics"]["ownership_include_direction"], 0
            )
            self.assertEqual(
                payload["metrics"]["cross_layer_private_field_accesses"], 0
            )
            for key in (
                "validator_submodule_violations",
                "operator_registry_parity_failures",
                "operator_metadata_manual_mirror_findings",
            ):
                self.assertIsNone(payload["metrics"][key])

            p7 = om.build_metrics_payload("P7", repo_root=root)
            self.assertEqual(p7["stage"], "P7")
            self.assertEqual(p7["active_metrics"], self._expected_metrics())
            self.assertEqual(p7["active_thresholds"], self._expected_thresholds())
            self.assertEqual(p7["threshold_failures"], [])

            # P7.S1/P7.S2 keep the 9-key active set; P7 metrics are populated by the
            # real scanners (0 on the clean tree) and never threshold-checked early.
            for stage in ("P7.S1", "P7.S2"):
                with self.subTest(stage=stage):
                    earlier = om.build_metrics_payload(stage, repo_root=root)
                    self.assertEqual(
                        earlier["active_metrics"], self._base_metrics()
                    )
                    self.assertEqual(earlier["threshold_failures"], [])
                    self.assertEqual(earlier["violations"], [])
                    for key in (
                        "prepared_graph_cross_layer_ptrs",
                        "session_executor_direct_kops",
                        "graph_handle_owner_violations",
                    ):
                        self.assertEqual(earlier["metrics"][key], 0, key)

            out_path = root / "p7s3.json"
            written = _run_metrics([
                "--stage", "P7.S3", "--repo-root", str(root),
                "--out", str(out_path),
            ])
            self.assertEqual(written.returncode, 0, written.stderr)
            self.assertEqual(written.stdout, "")
            self.assertEqual(
                json.loads(out_path.read_text(encoding="utf-8")), payload
            )

            # P8.S1-S3 retain the P5-P7 active set; P8.S4 activates the validator
            # metric (13-key set); P8/P10 are fully active (15-key set) and this
            # non-operator fixture fails closed on the real parity surface only.
            p8s1 = om.build_metrics_payload("P8.S1", repo_root=root)
            self.assertEqual(p8s1["active_metrics"], self._expected_metrics())
            self.assertEqual(p8s1["threshold_failures"], [])
            p8s4 = om.build_metrics_payload("P8.S4", repo_root=root)
            self.assertEqual(
                p8s4["active_metrics"],
                sorted([*self._expected_metrics(), "validator_submodule_violations"]),
            )
            self.assertEqual(p8s4["threshold_failures"], [])
            self.assertEqual(p8s4["metrics"]["validator_submodule_violations"], 0)
            p8 = om.build_metrics_payload("P8", repo_root=root)
            self.assertTrue(any(
                f.startswith("operator_registry_parity_failures:")
                for f in p8["threshold_failures"]
            ))
            self.assertFalse(any(
                f.startswith("metric_not_implemented:")
                for f in p8["threshold_failures"]
            ))
            self.assertEqual(
                p8["metrics"]["validator_submodule_violations"], 0
            )
            self.assertEqual(
                p8["metrics"]["operator_metadata_manual_mirror_findings"], 0
            )
            p10 = om.build_metrics_payload("P10.S1", repo_root=root)
            self.assertTrue(any(
                f.startswith("operator_registry_parity_failures:")
                for f in p10["threshold_failures"]
            ))
            self.assertFalse(any(
                f.startswith("metric_not_implemented:")
                for f in p10["threshold_failures"]
            ))
            self.assertEqual(
                p10["metrics"]["operator_metadata_manual_mirror_findings"], 0
            )

    def test_01_p7s3_prepared_graph_ptr_scanner_positives_negatives(self):
        from tools import ownership_metrics as om

        base = self._clean_files()
        # Comments and string literals never trigger.
        clean = dict(base)
        clean["driver/common/litenpu_executor.c"] += textwrap.dedent(
            """
            /* prepared_graph prepared_bindings kernel_graph_handle */
            static const char *s = "prepared_graph kernel_graph_handle_in";
            """
        )
        with _synthetic_tree(clean) as root:
            p73 = cl.scan_prepared_graph_cross_layer_ptr(
                "driver/common/litenpu_executor.c",
                clean["driver/common/litenpu_executor.c"],
            )
            self.assertEqual(p73, [])
            self.assertEqual(
                cl.collect_prepared_graph_cross_layer_ptr_violations(root), []
            )
        targets = {
            "exec_core_prepared_graph": (
                "driver/common/litenpu_exec_core.c",
                "int p(void *r) { return ((struct req *)r)->prepared_graph != 0; }\n",
            ),
            "session_prepared_bindings": (
                "driver/common/litenpu_session.c",
                "int p(void *r) { return ((struct req *)r)->prepared_bindings.valid_mask; }\n",
            ),
            "executor_kernel_handle": (
                "driver/common/litenpu_executor.c",
                "int p(void *g) { return ((struct cg *)g)->kernel_graph_handle != 0; }\n",
            ),
            "executor_header_param": (
                "driver/include/internal/litenpu_executor.h",
                "int p(uint32_t kernel_graph_handle_in);\n",
            ),
        }
        for label, (rel, addition) in targets.items():
            with self.subTest(case=label):
                files = self._clean_files()
                files[rel] = files.get(rel, "") + addition
                with _synthetic_tree(files) as root:
                    p72 = om.build_metrics_payload("P7.S2", repo_root=root)
                    self.assertEqual(p72["threshold_failures"], [], label)
                    self.assertEqual(p72["violations"], [], label)
                    self.assertGreaterEqual(
                        p72["metrics"]["prepared_graph_cross_layer_ptrs"], 1, label
                    )
                    p73 = om.build_metrics_payload("P7.S3", repo_root=root)
                    self.assertTrue(any(
                        f.startswith("prepared_graph_cross_layer_ptrs:")
                        for f in p73["threshold_failures"]
                    ), (label, p73["threshold_failures"]))
                    self.assertTrue(any(
                        v["rule"] == cl.RULE_PREPARED_GRAPH_CROSS_LAYER_PTR
                        and v["path"] == rel
                        for v in p73["violations"]
                    ), (label, p73["violations"]))
                    if label == "executor_kernel_handle":
                        out_path = root / "failed.json"
                        proc = _run_metrics([
                            "--stage", "P7.S3", "--repo-root", str(root),
                            "--out", str(out_path),
                        ])
                        self.assertEqual(proc.returncode, 1, proc.stderr)
                        self.assertTrue(out_path.is_file())
                        failed = json.loads(out_path.read_text(encoding="utf-8"))
                        self.assertTrue(failed["threshold_failures"])
                        self.assertTrue(failed["violations"])

    def test_02_p7s3_session_executor_kops_scanner_positives_negatives(self):
        from tools import ownership_metrics as om

        # Allowed owners (scheduler/runner/backend) and comments/strings pass.
        files = self._clean_files()
        files["driver/common/litenpu_scheduler.c"] += textwrap.dedent(
            """
            int sched_probe(const litenpu_kernel_backend_ops_t *kops)
            {
                return (kops != 0) ? kops->submit_batch_ext : 0;
            }
            """
        )
        files["driver/backends/backend_npu_dev.c"] += textwrap.dedent(
            """
            int backend_probe(const litenpu_kernel_backend_ops_t *kops)
            {
                return (kops != 0);
            }
            """
        )
        files["driver/common/litenpu_session.c"] += textwrap.dedent(
            """
            int probe_kops_doc(void)
            {
                /* kops litenpu_kernel_backend_ops_t litenpu_get_kernel_backend_ops */
                const char *doc = "submit_batch_ext wait_fence_ext";
                return (doc != 0) ? 1 : 0;
            }
            """
        )
        with _synthetic_tree(files) as root:
            p73 = om.build_metrics_payload("P7.S3", repo_root=root)
            self.assertEqual(p73["threshold_failures"], [])
            self.assertEqual(p73["violations"], [])
            self.assertEqual(p73["metrics"]["session_executor_direct_kops"], 0)

        targets = {
            "session_kops_type": (
                "driver/common/litenpu_session.c",
                "int probe_kops_type(void) { const litenpu_kernel_backend_ops_t *kops = 0; return (kops != 0); }\n",
            ),
            "session_submit_batch": (
                "driver/common/litenpu_session.c",
                "int p(void *kops) { return ((struct k *)kops)->submit_batch_ext != 0; }\n",
            ),
            "executor_get_kops": (
                "driver/common/litenpu_executor.c",
                "int p(void *ops) { return litenpu_get_kernel_backend_ops(ops) != 0; }\n",
            ),
            "executor_wait_fence": (
                "driver/common/litenpu_executor.c",
                "int p(void *kops) { return ((struct k *)kops)->wait_fence_ext != 0; }\n",
            ),
        }
        for label, (rel, addition) in targets.items():
            with self.subTest(case=label):
                mutated = self._clean_files()
                mutated[rel] = mutated[rel] + addition
                with _synthetic_tree(mutated) as root:
                    p72 = om.build_metrics_payload("P7.S2", repo_root=root)
                    self.assertEqual(p72["threshold_failures"], [], label)
                    self.assertEqual(p72["violations"], [], label)
                    self.assertGreaterEqual(
                        p72["metrics"]["session_executor_direct_kops"], 1, label
                    )
                    p73 = om.build_metrics_payload("P7.S3", repo_root=root)
                    self.assertTrue(any(
                        f.startswith("session_executor_direct_kops:")
                        for f in p73["threshold_failures"]
                    ), (label, p73["threshold_failures"]))
                    self.assertTrue(any(
                        v["rule"] == cl.RULE_SESSION_EXECUTOR_DIRECT_KOPS
                        and v["path"] == rel
                        for v in p73["violations"]
                    ), (label, p73["violations"]))

    def test_03_p7s3_graph_handle_owner_scanner_positives_negatives(self):
        from tools import ownership_metrics as om

        blocked = {
            "duplicate_cache_type_in_executor": (
                "driver/common/litenpu_executor.c",
                "static litenpu_kernel_graph_entry_t *kg_cache;\n",
            ),
            "duplicate_cache_key_in_header": (
                "driver/include/internal/litenpu_executor.h",
                "typedef struct { uint32_t handle; } litenpu_kernel_graph_key_t;\n",
            ),
            "direct_handle_field_session": (
                "driver/common/litenpu_session.c",
                "int p(void *g) { return ((struct cg *)g)->kernel_graph_handle != 0; }\n",
            ),
            "duplicate_sched_release_call": (
                "driver/common/litenpu_executor.c",
                "int p(void *dev, uint32_t *h) { return litenpu_sched_kernel_graph_release_handle(dev, h); }\n",
            ),
            "duplicate_runner_definition": (
                "driver/common/litenpu_runner.c",
                "int litenpu_runner_kernel_graph_bind_request(void) { return 0; }\n",
            ),
            "non_owner_sched_definition": (
                "driver/common/litenpu_executor.c",
                "int litenpu_sched_ensure_kernel_graph(void *d, const void *g, uint32_t *h) { (void)d; (void)g; *h = 0u; return 0; }\n",
            ),
        }
        for label, (rel, addition) in blocked.items():
            with self.subTest(case=label):
                files = self._clean_files()
                files[rel] = files.get(rel, "") + addition
                with _synthetic_tree(files) as root:
                    p72 = om.build_metrics_payload("P7.S2", repo_root=root)
                    self.assertEqual(p72["threshold_failures"], [], label)
                    self.assertEqual(p72["violations"], [], label)
                    self.assertGreaterEqual(
                        p72["metrics"]["graph_handle_owner_violations"], 1, label
                    )
                    p73 = om.build_metrics_payload("P7.S3", repo_root=root)
                    self.assertTrue(any(
                        f.startswith("graph_handle_owner_violations:")
                        for f in p73["threshold_failures"]
                    ), (label, p73["threshold_failures"]))
                    self.assertTrue(any(
                        v["rule"] == cl.RULE_GRAPH_HANDLE_OWNER_VIOLATION
                        and v["path"] == rel
                        for v in p73["violations"]
                    ), (label, p73["violations"]))

        # Allowed single-owner graph cache/lifecycle usage passes all P7.S3 checks.
        allowed = self._clean_files()
        allowed["driver/common/litenpu_scheduler.c"] += textwrap.dedent(
            """
            uint32_t sched_graph_handle_probe(void *g)
            {
                return ((struct cg *)g)->kernel_graph_handle;
            }
            """
        )
        allowed["driver/common/litenpu_runner_kg.c"] += textwrap.dedent(
            """
            static uint32_t runner_graph_probe(void *g)
            {
                return ((struct cg *)g)->kernel_graph_handle;
            }
            """
        )
        with _synthetic_tree(allowed) as root:
            p73 = om.build_metrics_payload("P7.S3", repo_root=root)
            self.assertEqual(p73["threshold_failures"], [])
            self.assertEqual(p73["violations"], [])
            self.assertEqual(p73["metrics"]["graph_handle_owner_violations"], 0)

    def test_04_p7s3_backend_include_direction_activation(self):
        from tools import ownership_metrics as om

        for label, rel, header in (
            ("npu_dev_runner", "driver/backends/backend_npu_dev.c", "litenpu_runner.h"),
            ("linux_file_session", "driver/backends/linux_file_io.c", "litenpu_session.h"),
        ):
            with self.subTest(case=label):
                files = self._clean_files()
                files[rel] = f'#include "{header}"\n' + files[rel]
                with _synthetic_tree(files) as root:
                    p72 = om.build_metrics_payload("P7.S2", repo_root=root)
                    self.assertEqual(p72["threshold_failures"], [], label)
                    self.assertEqual(p72["violations"], [], label)
                    self.assertEqual(
                        p72["metrics"]["ownership_include_direction"], 0
                    )
                    p73 = om.build_metrics_payload("P7.S3", repo_root=root)
                    self.assertTrue(any(
                        f.startswith("ownership_include_direction:")
                        for f in p73["threshold_failures"]
                    ), (label, p73["threshold_failures"]))
                    self.assertTrue(any(
                        v["rule"] == cl.RULE_OWNERSHIP_INCLUDE_DIRECTION
                        and v["path"] == rel
                        and v["symbol"] == header
                        for v in p73["violations"]
                    ), (label, p73["violations"]))
                    direct = cl.scan_ownership_include_direction(
                        rel, files[rel], stage="P7.S3"
                    )
                    self.assertTrue(
                        any(v.symbol == header for v in direct), direct
                    )

    def test_05_repo_p7s3_and_p7_gate(self):
        from tools import ownership_metrics as om

        self.assertEqual(cl.ownership_manifest_completeness_failures(cl.REPO_ROOT), [])
        prepared_targets = sorted(cl.p7s3_prepared_graph_scan_targets())
        self.assertTrue(prepared_targets)
        for rel in prepared_targets:
            self.assertTrue((cl.REPO_ROOT / rel).is_file(), rel)
        self.assertEqual(
            cl.collect_prepared_graph_cross_layer_ptr_violations(cl.REPO_ROOT), []
        )
        self.assertEqual(
            cl.collect_session_executor_direct_kops_violations(cl.REPO_ROOT), []
        )
        self.assertEqual(
            cl.collect_graph_handle_owner_violations(cl.REPO_ROOT), []
        )
        for rel, header in (
            ("driver/backends/backend_npu_dev.c", "litenpu_runner.h"),
            ("driver/backends/linux_file_io.c", "litenpu_session.h"),
        ):
            text = (cl.REPO_ROOT / rel).read_text(encoding="utf-8")
            self.assertNotIn(f'#include "{header}"', text, rel)
            self.assertEqual(
                cl.scan_ownership_include_direction(rel, text, stage="P7.S3"),
                [],
                rel,
            )
        payload = _real_repo_metrics_payload("P7.S3")
        self.assertEqual(payload["stage"], "P7.S3")
        self.assertEqual(payload["active_metrics"], self._expected_metrics())
        self.assertEqual(payload["active_thresholds"], self._expected_thresholds())
        self.assertEqual(payload["threshold_failures"], [])
        self.assertEqual(payload["violations"], [])
        self.assertEqual(payload["pending_legacy"], [])
        for key in (
            "prepared_graph_cross_layer_ptrs",
            "session_executor_direct_kops",
            "graph_handle_owner_violations",
        ):
            self.assertEqual(payload["metrics"][key], 0, key)
        self.assertEqual(payload["metrics"]["ownership_include_direction"], 0)
        self.assertEqual(
            payload["metrics"]["cross_layer_private_field_accesses"], 0
        )
        self.assertTrue(all(c["complete"] for c in payload["call_chains"]))
        # P7 phase exit is an alias of P7.S3 (same 12-key set/thresholds);
        # P7.S1/P7.S2 retain the 9-key active set with P7 counts informational.
        self.assertEqual(om.STAGE_THRESHOLDS["P7"], self._expected_thresholds())
        self.assertEqual(sorted(om.STAGE_THRESHOLDS["P7"]), self._expected_metrics())
        for stage in ("P7.S1", "P7.S2"):
            with self.subTest(stage=stage):
                stage_payload = _real_repo_metrics_payload(stage)
                self.assertEqual(
                    stage_payload["active_metrics"], self._base_metrics()
                )
                self.assertEqual(stage_payload["threshold_failures"], [])
                self.assertEqual(stage_payload["violations"], [])
                self.assertEqual(stage_payload["pending_legacy"], [])
                for key in (
                    "prepared_graph_cross_layer_ptrs",
                    "session_executor_direct_kops",
                    "graph_handle_owner_violations",
                ):
                    self.assertEqual(stage_payload["metrics"][key], 0, key)


class TestOwnershipValidatorSubmoduleP8S4(unittest.TestCase):
    @staticmethod
    def _validator_files() -> dict[str, str]:
        header = (
            '#include "litenpu_types.h"\n'
            + "".join(
                f"int {api}(int x);\n"
                for api in cl.VALIDATOR_NARROW_APIS
            )
        )
        return {
            cl.VALIDATOR_PRIVATE_HEADER: header,
            "driver/common/litenpu_plan_validator.c": (
                '#include "litenpu_plan_validator_internal.h"\n'
                "int lp_pv_entry_probe(void) "
                "{ return lp_pv_validate_source_op(1); }\n"
            ),
            "driver/common/litenpu_plan_validator_plan.c": (
                '#include "litenpu_plan_validator_internal.h"\n'
                "int lp_pv_validate_source_op(int x) { return x; }\n"
                "static int lp_pv_plan_secret(int x) { return x + 1; }\n"
            ),
            "driver/common/litenpu_plan_validator_reloc.c": (
                "int lp_pv_reloc_probe(void) { return 0; }\n"
            ),
            "driver/common/litenpu_plan_validator_payload.c": (
                "int lp_pv_payload_probe(void) { return 0; }\n"
            ),
            "driver/common/litenpu_plan_validator_hardening.c": (
                "int lp_pv_hardening_probe(void) { return 0; }\n"
            ),
        }

    def _clean_metrics_files(self) -> dict[str, str]:
        files = TestOwnershipMetricsP7S3Activation()._clean_files()
        files.update(self._validator_files())
        return files

    def test_00_p8s4_manifest_rule_and_real_tree_clean(self):
        from tools import ownership_metrics as om

        self.assertEqual(
            cl.RULE_VALIDATOR_SUBMODULE_OWNERSHIP,
            "validator_submodule_ownership",
        )
        self.assertIn(
            cl.RULE_VALIDATOR_SUBMODULE_OWNERSHIP, cl.OWNERSHIP_RULES
        )
        self.assertIn(cl.RULE_VALIDATOR_SUBMODULE_OWNERSHIP, cl.RULE_NAMES)
        self.assertEqual(cl.VALIDATOR_SUBMODULE_OWNERSHIP_ACTIVATION, "P8.S4")
        self.assertEqual(cl.CHECK_LAYERS_OWNERSHIP_STAGE, "P8.S8")
        self.assertEqual(len(cl.VALIDATOR_OWNER_FILES), 5)
        self.assertEqual(
            set(cl.VALIDATOR_OWNER_FILES),
            set(cl.VALIDATOR_OWNER_GROUPS),
        )
        self.assertEqual(
            cl.VALIDATOR_PRIVATE_HEADER,
            "driver/include/internal/litenpu_plan_validator_internal.h",
        )
        self.assertEqual(len(cl.VALIDATOR_NARROW_APIS), 9)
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
            dict(section["submodules"]), dict(cl.VALIDATOR_OWNER_GROUPS)
        )
        self.assertEqual(
            section["private_header"], cl.VALIDATOR_PRIVATE_HEADER
        )
        self.assertEqual(
            tuple(section["narrow_api"]), tuple(cl.VALIDATOR_NARROW_APIS)
        )
        self.assertEqual(section["prefix"], cl.VALIDATOR_OWNER_PREFIX)
        restricted = manifest["restricted_private_headers"][
            "litenpu_plan_validator_internal.h"
        ]
        self.assertEqual(
            restricted["allowed"], frozenset(cl.VALIDATOR_OWNER_FILES)
        )
        self.assertEqual(restricted["activation"], "P8.S4")
        self.assertTrue(restricted["declaration_only"])
        header_text = (
            cl.REPO_ROOT / cl.VALIDATOR_PRIVATE_HEADER
        ).read_text(encoding="utf-8")
        self.assertEqual(
            cl._validator_declared_apis_from_text(header_text),
            set(cl.VALIDATOR_NARROW_APIS),
        )
        self.assertEqual(
            cl.ownership_manifest_consistency_failures(cl.REPO_ROOT), []
        )
        self.assertEqual(
            cl.ownership_manifest_completeness_failures(cl.REPO_ROOT), []
        )
        self.assertEqual(
            cl.collect_validator_submodule_violations(cl.REPO_ROOT), []
        )
        self.assertEqual(
            cl.scan_validator_submodule_ownership(
                cl.REPO_ROOT, stage="P8.S4"
            ),
            [],
        )
        self.assertEqual(
            cl.scan_validator_submodule_ownership(
                cl.REPO_ROOT, stage="P8.S3"
            ),
            [],
        )
        # The five validator modules each include the private header exactly once.
        for rel in cl.VALIDATOR_OWNER_FILES:
            text = (cl.REPO_ROOT / rel).read_text(encoding="utf-8")
            includes = [
                inc for _line, inc in cl._ownership_extract_includes(text)
                if cl._ownership_header_basename(inc)
                == "litenpu_plan_validator_internal.h"
            ]
            self.assertEqual(includes, ["litenpu_plan_validator_internal.h"], rel)
        # Metrics thresholds: P8.S4-S6 share the 13-key active set (P7 12 + validator).
        expected_active = sorted([
            *TestOwnershipMetricsP7S3Activation._expected_metrics(),
            "validator_submodule_violations",
        ])
        expected_thresholds = {
            **TestOwnershipMetricsP7S3Activation._expected_thresholds(),
            "validator_submodule_violations": 0,
        }
        for stage in ("P8.S4", "P8.S5", "P8.S6"):
            self.assertEqual(
                sorted(om.STAGE_THRESHOLDS[stage]), expected_active, stage
            )
            self.assertEqual(
                om.STAGE_THRESHOLDS[stage], expected_thresholds, stage
            )
        self.assertNotIn(
            "validator_submodule_violations", om._UNIMPLEMENTED_METRICS
        )
        # Parity is implemented/activated at P8.S7; extra tests added by the P8.S8
        # manual-mirror guard are covered in the dedicated P8.S8 test class below.
        for key in (
            "validator_submodule_violations",
            "operator_registry_parity_failures",
            "operator_metadata_manual_mirror_findings",
        ):
            self.assertNotIn(key, om._UNIMPLEMENTED_METRICS)
        self.assertEqual(om._UNIMPLEMENTED_METRICS, frozenset())
        payload = _real_repo_metrics_payload("P8.S4")
        self.assertEqual(payload["stage"], "P8.S4")
        self.assertEqual(payload["active_metrics"], expected_active)
        self.assertEqual(payload["threshold_failures"], [])
        self.assertEqual(payload["violations"], [])
        self.assertEqual(payload["pending_legacy"], [])
        self.assertEqual(
            payload["metrics"]["validator_submodule_violations"], 0
        )
        self.assertTrue(all(c["complete"] for c in payload["call_chains"]))

    def test_01_validator_scanner_positives_and_negatives(self):
        base = self._validator_files()
        with _synthetic_tree(base) as root:
            self.assertEqual(
                cl.collect_validator_submodule_violations(root), []
            )
        # Stage gating: before P8.S4 the new rule does not run.
        bad = dict(base)
        bad["test/test_probe.c"] = (
            '#include "litenpu_plan_validator_internal.h"\n'
        )
        with _synthetic_tree(bad) as root:
            self.assertEqual(
                cl.scan_validator_submodule_ownership(root, stage="P8.S3"),
                [],
            )
            hits = cl.scan_validator_submodule_ownership(root, stage="P8.S4")
            self.assertTrue(hits)

        # Non-validator production/test/kernel includes are rejected.
        for rel in (
            "driver/common/litenpu_plan_loader.c",
            "driver/kernel/core/npu_probe.c",
            "test/test_probe.c",
            "test/c_fixtures/probe.c",
        ):
            with self.subTest(non_owner_include=rel):
                files = dict(base)
                files[rel] = (
                    '#include "litenpu_plan_validator_internal.h"\n'
                )
                with _synthetic_tree(files) as root:
                    hits = cl.collect_validator_submodule_violations(root)
                    self.assertEqual(
                        {v.rule for v in hits},
                        {cl.RULE_VALIDATOR_SUBMODULE_OWNERSHIP},
                    )
                    self.assertTrue(any(
                        v.path == rel
                        and v.symbol == "litenpu_plan_validator_internal.h"
                        for v in hits
                    ), hits)

        # Declaration-only private header rejects static inline, bodies, mutable
        # globals, struct definitions, and function-like macros.
        header_bad = (
            base[cl.VALIDATOR_PRIVATE_HEADER]
            + "static inline int lp_pv_bad_inline(void) { return 1; }\n"
            + "int lp_pv_bad_body(void) { return 0; }\n"
            + "static int lp_pv_bad_global = 1;\n"
            + "struct lp_pv_bad_struct { int x; };\n"
            + "#define LP_PV_BAD_MACRO(x) ((x) + 1)\n"
        )
        with _synthetic_tree({
            **base, cl.VALIDATOR_PRIVATE_HEADER: header_bad,
        }) as root:
            hits = cl.collect_validator_submodule_violations(root)
            symbols = {v.symbol for v in hits}
            for expected in (
                "static inline", "function-body", "global-variable",
                "struct-definition", "LP_PV_BAD_MACRO",
            ):
                self.assertIn(expected, symbols)
            self.assertTrue(all(
                v.rule == cl.RULE_VALIDATOR_SUBMODULE_OWNERSHIP for v in hits
            ))

        # Direct reference to another submodule's file-local static helper/state.
        for label, mutation, rel, expected_symbol in (
            (
                "static_helper",
                (
                    "driver/common/litenpu_plan_validator.c",
                    base["driver/common/litenpu_plan_validator.c"]
                    + "int lp_pv_cross_static_probe(void) "
                    "{ return lp_pv_plan_secret(2); }\n",
                ),
                "driver/common/litenpu_plan_validator.c",
                "lp_pv_plan_secret",
            ),
            (
                "private_state",
                (
                    "driver/common/litenpu_plan_validator_plan.c",
                    base["driver/common/litenpu_plan_validator_plan.c"]
                    + "static int lp_pv_plan_private_state = 3;\n",
                ),
                "driver/common/litenpu_plan_validator.c",
                "lp_pv_plan_private_state",
            ),
            (
                "undeclared_cross_call",
                (
                    "driver/common/litenpu_plan_validator_plan.c",
                    base["driver/common/litenpu_plan_validator_plan.c"]
                    + "int lp_pv_plan_undeclared_api(int x) { return x; }\n",
                ),
                "driver/common/litenpu_plan_validator.c",
                "lp_pv_plan_undeclared_api",
            ),
            (
                "undeclared_ghost_call",
                (
                    "driver/common/litenpu_plan_validator.c",
                    base["driver/common/litenpu_plan_validator.c"]
                    + "int lp_pv_ghost_probe(void) "
                    "{ return lp_pv_missing_api(4); }\n",
                ),
                "driver/common/litenpu_plan_validator.c",
                "lp_pv_missing_api",
            ),
        ):
            with self.subTest(case=label):
                files = dict(base)
                target_rel, target_text = mutation
                files[target_rel] = target_text
                if label == "private_state":
                    rel = "driver/common/litenpu_plan_validator.c"
                    files[rel] = (
                        files[rel]
                        + "int lp_pv_peek_state(void) "
                        "{ return lp_pv_plan_private_state; }\n"
                    )
                elif label in (
                    "undeclared_cross_call", "undeclared_ghost_call",
                ):
                    files["driver/common/litenpu_plan_validator.c"] = (
                        files["driver/common/litenpu_plan_validator.c"]
                        + "int lp_pv_call_missing(void) "
                        "{ return lp_pv_plan_undeclared_api(1) + "
                        "lp_pv_missing_api(2); }\n"
                    )
                with _synthetic_tree(files) as root:
                    hits = cl.collect_validator_submodule_violations(root)
                    self.assertTrue(
                        any(
                            v.rule == cl.RULE_VALIDATOR_SUBMODULE_OWNERSHIP
                            and v.path == rel
                            and v.symbol == expected_symbol
                            for v in hits
                        ),
                        (label, hits),
                    )

        # Valid declared narrow API call passes; comments/strings never trigger.
        clean_comment = dict(base)
        clean_comment["driver/common/litenpu_plan_validator.c"] = (
            '/* lp_pv_plan_secret(1); compute_stride(1, 2); */\n'
            '#include "litenpu_plan_validator_internal.h"\n'
            "int lp_pv_entry_probe(void) "
            "{ return lp_pv_validate_source_op(1); }\n"
            'static const char *lp_pv_probe_msg = "lp_pv_plan_secret(2)";\n'
        )
        with _synthetic_tree(clean_comment) as root:
            self.assertEqual(
                cl.collect_validator_submodule_violations(root), []
            )

        # Prefix layout-derivation guard applies to every one of the five modules
        # and is included in the new ownership rule/metric.
        for rel in cl.VALIDATOR_OWNER_FILES:
            with self.subTest(layout_derivation=rel):
                files = dict(base)
                files[rel] = (
                    files[rel]
                    + '#include "compiler/lowering.h"\n'
                    + "int lp_pv_layout_probe(void) "
                    + "{ return compute_stride(2, 4) + "
                    + "lp_layout_copy_strided(0, 0, 0, 0); }\n"
                )
                with _synthetic_tree(files) as root:
                    hits = cl.collect_validator_submodule_violations(root)
                    layout_hits = [
                        v for v in hits
                        if v.rule == cl.RULE_VALIDATOR_SUBMODULE_OWNERSHIP
                        and v.path == rel
                    ]
                    symbols = {v.symbol for v in layout_hits}
                    self.assertTrue(layout_hits, (rel, hits))
                    self.assertTrue(
                        {
                            "compiler/lowering.h", "compute_stride",
                            "lp_layout_copy_strided",
                        }.issubset(symbols),
                        symbols,
                    )
                    result = cl.check_repo(
                        root, baseline={"exceptions": []}, use_git=False
                    )
                    self.assertTrue(any(
                        v.rule == cl.RULE_VALIDATOR_SUBMODULE_OWNERSHIP
                        and v.path == rel
                        for v in result.non_baselined
                    ), result.non_baselined)

        # A sixth validator-prefixed module is rejected.
        files = dict(base)
        files["driver/common/litenpu_plan_validator_extra.c"] = (
            "int lp_pv_extra_probe(void) { return 0; }\n"
        )
        with _synthetic_tree(files) as root:
            hits = cl.collect_validator_submodule_violations(root)
            self.assertTrue(any(
                v.path == "driver/common/litenpu_plan_validator_extra.c"
                and "unregistered validator module" in v.message
                for v in hits
            ), hits)

        # Manifest tampering fails consistency/scanner closed.
        bad_manifest = copy.deepcopy(cl.OWNERSHIP_MANIFEST)
        bad_manifest["validator_submodule_ownership"]["activation"] = "P8.S3"
        bad_manifest["validator_submodule_ownership"]["narrow_api"] = (
            cl.VALIDATOR_NARROW_APIS[:-1]
        )
        bad_manifest["restricted_private_headers"][
            "litenpu_plan_validator_internal.h"
        ]["allowed"] = frozenset({
            *cl.VALIDATOR_OWNER_FILES[:4],
            "driver/common/litenpu_plan_loader.c",
        })
        failures = cl.ownership_manifest_consistency_failures(
            cl.REPO_ROOT, manifest=bad_manifest
        )
        joined = "\n".join(failures)
        self.assertIn(
            "validator_submodule_ownership: activation must be 'P8.S4'", joined
        )
        self.assertIn("validator_submodule_ownership: narrow_api must be exactly", joined)
        self.assertIn(
            "private header allowed set must be exactly the five validator owner .c files",
            joined,
        )
        with _synthetic_tree(base) as root:
            hits = cl.collect_validator_submodule_violations(
                root, manifest=bad_manifest
            )
            self.assertTrue(any(
                v.path == "tools/check_layers.py"
                and v.rule == cl.RULE_VALIDATOR_SUBMODULE_OWNERSHIP
                for v in hits
            ), hits)

    def test_03_p8s4_scanner_gap_closure_negatives(self):
        base = self._validator_files()
        # 1) Declaration-only private header: all mutable data/object forms fail,
        # including brace/array/call/function-pointer/multi-line initializers and
        # enum definitions (comment/regex mismatch closure).
        bad_globals = (
            "static int lp_pv_g = {1};\n",
            "int lp_pv_g = foo();\n",
            "static int lp_pv_arr[] = {1,2};\n",
            "static int lp_pv_multi =\n"
            "    ({ 1, 2 });\n",
            "static int (*lp_pv_fp)(int) = lp_pv_validate_source_op;\n",
            "enum lp_pv_bad_enum { LP_PV_A = 1 };\n",
        )
        for bad_src in bad_globals:
            with self.subTest(bad_header_global=bad_src.strip()):
                files = dict(base)
                files[cl.VALIDATOR_PRIVATE_HEADER] = (
                    files[cl.VALIDATOR_PRIVATE_HEADER] + bad_src
                )
                with _synthetic_tree(files) as root:
                    hits = cl.collect_validator_submodule_violations(root)
                self.assertTrue(hits, bad_src)
                self.assertTrue(any(
                    v.rule == cl.RULE_VALIDATOR_SUBMODULE_OWNERSHIP
                    and v.path == cl.VALIDATOR_PRIVATE_HEADER
                    and v.symbol in ("global-variable", "struct-definition")
                    for v in hits
                ), (bad_src, hits))

        # Private header object-like macros and unapproved includes fail closed.
        files = dict(base)
        files[cl.VALIDATOR_PRIVATE_HEADER] = (
            files[cl.VALIDATOR_PRIVATE_HEADER]
            + '#include "litenpu_internal.h"\n'
            + "#define LP_PV_OBJECT_MACRO 1\n"
        )
        with _synthetic_tree(files) as root:
            hits = cl.collect_validator_submodule_violations(root)
            self.assertTrue(any(
                v.path == cl.VALIDATOR_PRIVATE_HEADER
                and v.symbol == "litenpu_internal.h"
                for v in hits
            ), hits)
            self.assertTrue(any(
                v.path == cl.VALIDATOR_PRIVATE_HEADER
                and v.symbol == "LP_PV_OBJECT_MACRO"
                for v in hits
            ), hits)

        # 2) Cross-submodule private state with call/brace/multi-line initializer
        # is parsed and rejected when referenced from another validator module.
        for label, declaration, state_name in (
            (
                "call_initializer",
                "int lp_pv_shared_state = compute();\n",
                "lp_pv_shared_state",
            ),
            (
                "brace_initializer",
                "static int lp_pv_plan_table[] = {1, 2};\n",
                "lp_pv_plan_table",
            ),
            (
                "multi_line_call_initializer",
                "static int lp_pv_plan_state =\n"
                "    compute_state(1, 2);\n",
                "lp_pv_plan_state",
            ),
            (
                "function_pointer_state",
                "static int (*lp_pv_plan_hook)(int) = lp_pv_validate_source_op;\n",
                "lp_pv_plan_hook",
            ),
        ):
            with self.subTest(case=label):
                files = dict(base)
                files["driver/common/litenpu_plan_validator_plan.c"] = (
                    files["driver/common/litenpu_plan_validator_plan.c"]
                    + declaration
                )
                files["driver/common/litenpu_plan_validator.c"] = (
                    files["driver/common/litenpu_plan_validator.c"]
                    + "int lp_pv_peek_private_state(void) "
                    + f"{{ return {state_name}; }}\n"
                )
                with _synthetic_tree(files) as root:
                    hits = cl.collect_validator_submodule_violations(root)
                    self.assertTrue(any(
                        v.path == "driver/common/litenpu_plan_validator.c"
                        and v.symbol == state_name
                        and "private validator state" in v.message
                        for v in hits
                    ), (label, hits))

        # 3) Manifest narrow_api allowlist is enforced against the actual private
        # header prototypes: a 10th prototype fails even when declared/defined and
        # called cross-module; unrelated repo headers never authorize APIs.
        extra_api = "lp_pv_extra_api"
        files = dict(base)
        files[cl.VALIDATOR_PRIVATE_HEADER] = (
            files[cl.VALIDATOR_PRIVATE_HEADER]
            + f"int {extra_api}(int x);\n"
        )
        files["driver/common/litenpu_plan_validator_plan.c"] = (
            files["driver/common/litenpu_plan_validator_plan.c"]
            + f"int {extra_api}(int x) {{ return x; }}\n"
        )
        files["driver/common/litenpu_plan_validator.c"] = (
            files["driver/common/litenpu_plan_validator.c"]
            + f"int lp_pv_extra_probe(void) {{ return {extra_api}(1); }}\n"
        )
        with _synthetic_tree(files) as root:
            hits = cl.collect_validator_submodule_violations(root)
            self.assertTrue(any(
                v.path == cl.VALIDATOR_PRIVATE_HEADER
                and v.symbol == extra_api
                and "manifest narrow_api allowlist" in v.message
                for v in hits
            ), hits)
            self.assertTrue(any(
                v.path == "driver/common/litenpu_plan_validator.c"
                and v.symbol == extra_api
                for v in hits
            ), hits)
            consistency = cl.ownership_manifest_consistency_failures(root)
            self.assertTrue(any(
                "private header prototypes must match manifest narrow_api"
                in failure
                for failure in consistency
            ), consistency)
        # Extra prototype alone (never called) still fails closed.
        files = dict(base)
        files[cl.VALIDATOR_PRIVATE_HEADER] = (
            files[cl.VALIDATOR_PRIVATE_HEADER]
            + f"int {extra_api}(int x);\n"
        )
        with _synthetic_tree(files) as root:
            hits = cl.collect_validator_submodule_violations(root)
            self.assertTrue(any(
                v.path == cl.VALIDATOR_PRIVATE_HEADER
                and v.symbol == extra_api
                for v in hits
            ), hits)
        # Unrelated repo header declaration cannot authorize cross-module APIs.
        files = dict(base)
        files["driver/include/internal/litenpu_unrelated_proto.h"] = (
            "int lp_pv_unrelated_api(int x);\n"
        )
        files["driver/common/litenpu_plan_validator_plan.c"] = (
            files["driver/common/litenpu_plan_validator_plan.c"]
            + "int lp_pv_unrelated_api(int x) { return x; }\n"
        )
        files["driver/common/litenpu_plan_validator.c"] = (
            files["driver/common/litenpu_plan_validator.c"]
            + "int lp_pv_unrelated_probe(void) "
            "{ return lp_pv_unrelated_api(1); }\n"
        )
        with _synthetic_tree(files) as root:
            hits = cl.collect_validator_submodule_violations(root)
            self.assertTrue(any(
                v.path == "driver/common/litenpu_plan_validator.c"
                and v.symbol == "lp_pv_unrelated_api"
                for v in hits
            ), hits)

        # 4) Similar-gap audit: private module macros/types/struct tags, and
        # validator-module includes of another validator source, fail closed.
        files = dict(base)
        files["driver/common/litenpu_plan_validator_plan.c"] = (
            files["driver/common/litenpu_plan_validator_plan.c"]
            + "#define LP_PV_PLAN_MACRO 7\n"
            + "typedef int lp_pv_plan_local_t;\n"
            + "struct lp_pv_plan_hidden { int x; };\n"
        )
        files["driver/common/litenpu_plan_validator.c"] = (
            files["driver/common/litenpu_plan_validator.c"]
            + '#include "litenpu_plan_validator_plan.c"\n'
            + "int lp_pv_use_plan_macro(void) { return LP_PV_PLAN_MACRO; }\n"
            + "lp_pv_plan_local_t lp_pv_local_type_probe;\n"
            + "struct lp_pv_plan_hidden lp_pv_hidden_obj;\n"
        )
        with _synthetic_tree(files) as root:
            hits = cl.collect_validator_submodule_violations(root)
            for expected_symbol in (
                "litenpu_plan_validator_plan.c",
                "LP_PV_PLAN_MACRO",
                "lp_pv_plan_local_t",
                "lp_pv_plan_hidden",
            ):
                self.assertTrue(any(
                    v.path == "driver/common/litenpu_plan_validator.c"
                    and v.symbol == expected_symbol
                    for v in hits
                ), (expected_symbol, hits))

    def test_02_p8s4_metrics_activation_threshold_failure_and_cli(self):
        from tools import ownership_metrics as om

        expected_active = sorted([
            *TestOwnershipMetricsP7S3Activation._expected_metrics(),
            "validator_submodule_violations",
        ])
        clean_with_parity = self._clean_metrics_files()
        clean_with_parity.update(_operator_parity_clean_files())
        with _synthetic_tree(clean_with_parity) as root:
            first = _run_metrics([
                "--stage", "P8.S4", "--repo-root", str(root),
            ])
            second = _run_metrics([
                "--stage", "P8.S4", "--repo-root", str(root),
            ])
            self.assertEqual(first.returncode, 0, first.stderr)
            self.assertEqual(first.stdout, second.stdout)
            payload = json.loads(first.stdout)
            self.assertEqual(payload["stage"], "P8.S4")
            self.assertEqual(payload["active_metrics"], expected_active)
            self.assertEqual(
                payload["active_thresholds"]["validator_submodule_violations"],
                0,
            )
            self.assertEqual(payload["threshold_failures"], [])
            self.assertEqual(payload["violations"], [])
            self.assertEqual(payload["pending_legacy"], [])
            self.assertEqual(
                payload["metrics"]["validator_submodule_violations"], 0
            )
            for key in (
                "operator_registry_parity_failures",
                "operator_metadata_manual_mirror_findings",
            ):
                self.assertIsNone(payload["metrics"][key])
                self.assertNotIn(key, payload["active_metrics"])
            # P8.S5/P8.S6 are aliases of the P8.S4 active set/thresholds;
            # P8.S1-S3 stay 12-key with the validator metric null; P8/P10
            # activate the real operator checks.
            for stage in ("P8.S5", "P8.S6"):
                self.assertEqual(
                    om.STAGE_THRESHOLDS[stage], om.STAGE_THRESHOLDS["P8.S4"],
                    stage,
                )
                self.assertEqual(
                    sorted(om.STAGE_THRESHOLDS[stage]), expected_active, stage
                )
            for stage in ("P8.S1", "P8.S2", "P8.S3"):
                self.assertEqual(
                    om.STAGE_THRESHOLDS[stage],
                    om.STAGE_THRESHOLDS["P7.S3"],
                    stage,
                )
            earlier = om.build_metrics_payload("P8.S3", repo_root=root)
            self.assertEqual(
                earlier["active_metrics"],
                TestOwnershipMetricsP7S3Activation._expected_metrics(),
            )
            self.assertEqual(earlier["threshold_failures"], [])
            self.assertIsNone(
                earlier["metrics"]["validator_submodule_violations"]
            )
            p8s7 = om.build_metrics_payload("P8.S7", repo_root=root)
            self.assertEqual(
                p8s7["metrics"]["operator_registry_parity_failures"], 0
            )
            self.assertEqual(p8s7["threshold_failures"], [])
            for stage in ("P8.S8", "P8.S9", "P8", "P10.S1", "P10.S2", "P10"):
                self.assertEqual(
                    om.STAGE_THRESHOLDS[stage], om.STAGE_THRESHOLDS["P10.S1"],
                    stage,
                )
            future = om.build_metrics_payload("P10.S1", repo_root=root)
            self.assertEqual(future["stage"], "P10.S1")
            self.assertEqual(
                future["active_metrics"],
                sorted([
                    *expected_active,
                    "operator_registry_parity_failures",
                    "operator_metadata_manual_mirror_findings",
                ]),
            )
            self.assertEqual(
                future["metrics"]["validator_submodule_violations"], 0
            )
            self.assertEqual(
                future["metrics"]["operator_registry_parity_failures"], 0
            )
            self.assertEqual(
                future["metrics"]["operator_metadata_manual_mirror_findings"],
                0,
            )
            self.assertEqual(future["threshold_failures"], [])
            self.assertEqual(future["violations"], [])
            out_path = root / "p8s4.json"
            written = _run_metrics([
                "--stage", "P8.S4", "--repo-root", str(root),
                "--out", str(out_path),
            ])
            self.assertEqual(written.returncode, 0, written.stderr)
            self.assertEqual(written.stdout, "")
            self.assertEqual(
                json.loads(out_path.read_text(encoding="utf-8")), payload
            )

        # Threshold failure: cross-submodule static helper access increments the
        # real scanner metric and returns rc=1 while still writing JSON.
        bad_files = self._clean_metrics_files()
        bad_files["driver/common/litenpu_plan_validator.c"] += (
            "int lp_pv_bad_cross(void) { return lp_pv_plan_secret(1); }\n"
        )
        with _synthetic_tree(bad_files) as root:
            out_path = root / "p8s4_fail.json"
            proc = _run_metrics([
                "--stage", "P8.S4", "--repo-root", str(root),
                "--out", str(out_path),
            ])
            self.assertEqual(proc.returncode, 1, proc.stderr)
            self.assertTrue(out_path.is_file())
            failed = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertTrue(any(
                f.startswith("validator_submodule_violations:")
                for f in failed["threshold_failures"]
            ), failed["threshold_failures"])
            self.assertGreaterEqual(
                failed["metrics"]["validator_submodule_violations"], 1
            )
            self.assertTrue(any(
                v["rule"] == cl.RULE_VALIDATOR_SUBMODULE_OWNERSHIP
                and v["path"] == "driver/common/litenpu_plan_validator.c"
                and v["symbol"] == "lp_pv_plan_secret"
                and v["owner_group"] == "validator_main"
                for v in failed["violations"]
            ), failed["violations"])


class TestOwnershipOperatorParityP8S7(unittest.TestCase):
    @staticmethod
    def _base_metrics() -> list[str]:
        return sorted([
            *TestOwnershipMetricsP7S3Activation._expected_metrics(),
            "validator_submodule_violations",
        ])

    @classmethod
    def _expected_metrics(cls) -> list[str]:
        return sorted([*cls._base_metrics(), "operator_registry_parity_failures"])

    @classmethod
    def _expected_thresholds(cls) -> dict[str, int]:
        return {
            **TestOwnershipMetricsP7S3Activation._expected_thresholds(),
            "validator_submodule_violations": 0,
            "operator_registry_parity_failures": 0,
        }

    def _clean_files(self) -> dict[str, str]:
        files = TestOwnershipValidatorSubmoduleP8S4()._clean_metrics_files()
        files.update(_operator_parity_clean_files())
        return files

    def test_00_p8s7_stage_activation_clean_cli_and_future_fail_closed(self):
        from tools import ownership_metrics as om

        self.assertEqual(
            cl.OPERATOR_REGISTRY_PARITY_RULE, "operator_registry_parity"
        )
        self.assertEqual(
            sorted(om.STAGE_THRESHOLDS["P8.S7"]), self._expected_metrics()
        )
        self.assertEqual(
            om.STAGE_THRESHOLDS["P8.S7"], self._expected_thresholds()
        )
        self.assertEqual(
            sorted(om.STAGE_THRESHOLDS["P8.S6"]), self._base_metrics()
        )
        for stage in ("P8.S8", "P8.S9", "P8", "P10.S1", "P10.S2", "P10"):
            self.assertEqual(
                sorted(om.STAGE_THRESHOLDS[stage]),
                sorted(self._expected_metrics() + [
                    "operator_metadata_manual_mirror_findings",
                ]),
                stage,
            )
        self.assertNotIn(
            "operator_registry_parity_failures", om._UNIMPLEMENTED_METRICS
        )
        self.assertEqual(om._UNIMPLEMENTED_METRICS, frozenset())

        with _synthetic_tree(self._clean_files()) as root:
            first = _run_metrics([
                "--stage", "P8.S7", "--repo-root", str(root),
            ])
            second = _run_metrics([
                "--stage", "P8.S7", "--repo-root", str(root),
            ])
            self.assertEqual(first.returncode, 0, first.stderr)
            self.assertEqual(first.stdout, second.stdout)
            payload = json.loads(first.stdout)
            self.assertEqual(payload["schema_version"], 1)
            self.assertEqual(payload["stage"], "P8.S7")
            self.assertEqual(payload["active_metrics"], self._expected_metrics())
            self.assertEqual(payload["active_thresholds"], self._expected_thresholds())
            self.assertEqual(payload["threshold_failures"], [])
            self.assertEqual(payload["violations"], [])
            self.assertEqual(payload["pending_legacy"], [])
            self.assertEqual(
                payload["metrics"]["operator_registry_parity_failures"], 0
            )
            self.assertIsNone(
                payload["metrics"]["operator_metadata_manual_mirror_findings"]
            )
            for required_key in (
                "schema_version", "stage", "base_commit", "head_commit",
                "active_metrics", "active_thresholds", "metrics", "violations",
                "include_closure_violations", "call_chains",
                "max_public_to_leaf_hops", "direct_bypass_calls",
                "unresolved_calls", "pending_legacy", "threshold_failures",
            ):
                self.assertIn(required_key, payload)

            out_path = root / "p8s7.json"
            written = _run_metrics([
                "--stage", "P8.S7", "--repo-root", str(root),
                "--out", str(out_path),
            ])
            self.assertEqual(written.returncode, 0, written.stderr)
            self.assertEqual(written.stdout, "")
            self.assertEqual(
                json.loads(out_path.read_text(encoding="utf-8")), payload
            )

            # P8.S8/P8.S9/P8/P10 are fully active with the 15-key set; parity and
            # the shared manual-mirror guard are real and 0 on the clean fixture.
            for stage in ("P8.S8", "P8.S9", "P8", "P10.S1", "P10.S2", "P10"):
                self.assertEqual(
                    om.STAGE_THRESHOLDS[stage], om.STAGE_THRESHOLDS["P10.S1"],
                    stage,
                )
            future = om.build_metrics_payload("P10.S1", repo_root=root)
            self.assertEqual(future["stage"], "P10.S1")
            self.assertEqual(
                future["active_metrics"],
                sorted([
                    *self._expected_metrics(),
                    "operator_metadata_manual_mirror_findings",
                ]),
            )
            self.assertEqual(
                future["active_thresholds"], om.STAGE_THRESHOLDS["P10.S1"]
            )
            self.assertEqual(
                future["metrics"]["operator_registry_parity_failures"], 0
            )
            self.assertEqual(
                future["metrics"]["operator_metadata_manual_mirror_findings"], 0
            )
            self.assertEqual(future["threshold_failures"], [])
            self.assertEqual(future["violations"], [])

    def test_01_p8s7_tamper_threshold_failure_cli_json_and_violation(self):
        from tools import ownership_metrics as om

        files = self._clean_files()
        files["compiler/operators.py"] = files["compiler/operators.py"] + (
            '\n_OP_LITERAL_MIRROR = ("NOP", "GEMM")\n'
        )
        with _synthetic_tree(files) as root:
            out_path = root / "p8s7_fail.json"
            proc = _run_metrics([
                "--stage", "P8.S7", "--repo-root", str(root),
                "--out", str(out_path),
            ])
            self.assertEqual(proc.returncode, 1, proc.stderr)
            self.assertTrue(out_path.is_file())
            failed = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertTrue(
                any(
                    f.startswith("operator_registry_parity_failures:")
                    for f in failed["threshold_failures"]
                ),
                failed["threshold_failures"],
            )
            self.assertGreaterEqual(
                failed["metrics"]["operator_registry_parity_failures"], 1
            )
            self.assertTrue(any(
                v["rule"] == "operator_registry_parity"
                and v["path"] == "compiler/operators.py"
                and v["owner_group"] == "operator_registry"
                and v["symbol"] in ("NOP", "GEMM")
                for v in failed["violations"]
            ), failed["violations"])
            # P8/P10 now accumulate both the real parity failure and the real
            # manual-mirror finding (the tampered operators.py literal mirror).
            p8 = om.build_metrics_payload("P8", repo_root=root)
            self.assertTrue(any(
                f.startswith("operator_registry_parity_failures:")
                for f in p8["threshold_failures"]
            ), p8["threshold_failures"])
            self.assertTrue(any(
                f.startswith("operator_metadata_manual_mirror_findings:")
                for f in p8["threshold_failures"]
            ), p8["threshold_failures"])
            self.assertGreaterEqual(
                p8["metrics"]["operator_metadata_manual_mirror_findings"], 1
            )
            self.assertTrue(any(
                v["rule"] == cl.RULE_OPERATOR_METADATA_MANUAL_MIRROR
                and v["path"] == "compiler/operators.py"
                and v["owner_group"] == "operator_metadata"
                for v in p8["violations"]
            ), p8["violations"])

        # A different tamper surface (frozen C fallback file) also fails the metric.
        files = self._clean_files()
        files["driver/common/litenpu_cpu_fallback.c"] += (
            "\nint litenpu_cpu_fallback_extra_probe(void) { return 0; }\n"
        )
        with _synthetic_tree(files) as root:
            payload = om.build_metrics_payload("P8.S7", repo_root=root)
            self.assertGreaterEqual(
                payload["metrics"]["operator_registry_parity_failures"], 1
            )
            self.assertTrue(any(
                f.startswith("operator_registry_parity_failures:")
                for f in payload["threshold_failures"]
            ), payload["threshold_failures"])
            self.assertTrue(any(
                v["rule"] == "operator_registry_parity"
                and v["path"] == "driver/common/litenpu_cpu_fallback.c"
                for v in payload["violations"]
            ), payload["violations"])


class TestOwnershipOperatorMirrorP8S8(unittest.TestCase):
    @staticmethod
    def _base_metrics() -> list[str]:
        return TestOwnershipOperatorParityP8S7._expected_metrics()

    @classmethod
    def _expected_metrics(cls) -> list[str]:
        return sorted([
            *cls._base_metrics(),
            "operator_metadata_manual_mirror_findings",
        ])

    @classmethod
    def _expected_thresholds(cls) -> dict[str, int]:
        return {
            **TestOwnershipOperatorParityP8S7._expected_thresholds(),
            "operator_metadata_manual_mirror_findings": 0,
        }

    def _clean_files(self) -> dict[str, str]:
        return TestOwnershipOperatorParityP8S7()._clean_files()

    def test_00_p8s8_stage_activation_clean_cli_and_mirror_threshold_failure(self):
        from tools import ownership_metrics as om

        self.assertEqual(
            cl.RULE_OPERATOR_METADATA_MANUAL_MIRROR,
            "operator_metadata_manual_mirror",
        )
        self.assertIn(
            cl.RULE_OPERATOR_METADATA_MANUAL_MIRROR, cl.OPERATOR_METADATA_RULES
        )
        self.assertEqual(cl.OPERATOR_METADATA_MANUAL_MIRROR_ACTIVATION, "P8.S8")
        self.assertEqual(cl.CHECK_LAYERS_OWNERSHIP_STAGE, "P8.S8")
        self.assertEqual(len(cl.OPERATOR_METADATA_EXEMPT_SYMBOLS), 7)
        self.assertEqual(
            cl.LITENPU_HW_REGS_DESC_OPCODE_ALIASES,
            frozenset({"LITENPU_OP_SET_BASE", "LITENPU_OP_NOP_FENCE"}),
        )
        for stage in ("P8.S8", "P8.S9", "P8", "P10.S1", "P10.S2", "P10"):
            self.assertEqual(
                sorted(om.STAGE_THRESHOLDS[stage]), self._expected_metrics()
            )
            self.assertEqual(
                om.STAGE_THRESHOLDS[stage], self._expected_thresholds()
            )
        # P8.S7 active set/thresholds remain unchanged (14 keys; manual mirror
        # inactive/null).
        self.assertEqual(
            sorted(om.STAGE_THRESHOLDS["P8.S7"]), self._base_metrics()
        )
        self.assertEqual(
            om.STAGE_THRESHOLDS["P8.S7"],
            TestOwnershipOperatorParityP8S7._expected_thresholds(),
        )
        self.assertEqual(om._UNIMPLEMENTED_METRICS, frozenset())

        with _synthetic_tree(self._clean_files()) as root:
            first = _run_metrics([
                "--stage", "P8.S8", "--repo-root", str(root),
            ])
            second = _run_metrics([
                "--stage", "P8.S8", "--repo-root", str(root),
            ])
            self.assertEqual(first.returncode, 0, first.stderr)
            self.assertEqual(first.stdout, second.stdout)
            payload = json.loads(first.stdout)
            self.assertEqual(payload["stage"], "P8.S8")
            self.assertEqual(payload["active_metrics"], self._expected_metrics())
            self.assertEqual(
                payload["active_thresholds"], self._expected_thresholds()
            )
            self.assertEqual(
                payload["metrics"]["operator_metadata_manual_mirror_findings"], 0
            )
            self.assertEqual(
                payload["metrics"]["operator_registry_parity_failures"], 0
            )
            self.assertEqual(payload["threshold_failures"], [])
            self.assertEqual(payload["violations"], [])
            self.assertEqual(payload["pending_legacy"], [])

            out_path = root / "p8s8.json"
            written = _run_metrics([
                "--stage", "P8.S8", "--repo-root", str(root),
                "--out", str(out_path),
            ])
            self.assertEqual(written.returncode, 0, written.stderr)
            self.assertEqual(written.stdout, "")
            self.assertEqual(
                json.loads(out_path.read_text(encoding="utf-8")), payload
            )

            # P8/P10 15-key sets and clean fixture output stay green for every
            # fully-active alias stage (representative P10.S1 payload).
            for stage in ("P8.S9", "P8", "P10.S1", "P10.S2", "P10"):
                self.assertEqual(
                    om.STAGE_THRESHOLDS[stage], om.STAGE_THRESHOLDS["P10.S1"],
                    stage,
                )
            stage_payload = om.build_metrics_payload("P10.S1", repo_root=root)
            self.assertEqual(stage_payload["stage"], "P10.S1")
            self.assertEqual(stage_payload["active_metrics"],
                             self._expected_metrics())
            self.assertEqual(
                stage_payload["metrics"][
                    "operator_metadata_manual_mirror_findings"
                ],
                0,
            )
            self.assertEqual(stage_payload["threshold_failures"], [])
            self.assertEqual(stage_payload["violations"], [])

            # A capability-field literal dict mirror (not an op-name literal, so
            # parity remains 0) fails the P8.S8 mirror metric with rc=1 JSON while
            # P8.S7 keeps its prior 14-key semantics (mirror null/inactive).
            files = self._clean_files()
            files["compiler/capabilities.py"] += (
                '\n_CAP_MIRROR = {"hw_capable": True}\n'
            )
            with _synthetic_tree(files) as bad_root:
                bad_out = bad_root / "p8s8_fail.json"
                proc = _run_metrics([
                    "--stage", "P8.S8", "--repo-root", str(bad_root),
                    "--out", str(bad_out),
                ])
                self.assertEqual(proc.returncode, 1, proc.stderr)
                self.assertTrue(bad_out.is_file())
                failed = json.loads(bad_out.read_text(encoding="utf-8"))
                self.assertTrue(any(
                    f.startswith("operator_metadata_manual_mirror_findings:")
                    for f in failed["threshold_failures"]
                ), failed["threshold_failures"])
                self.assertGreaterEqual(
                    failed["metrics"]["operator_metadata_manual_mirror_findings"],
                    1,
                )
                self.assertEqual(
                    failed["metrics"]["operator_registry_parity_failures"], 0
                )
                self.assertTrue(any(
                    v["rule"] == cl.RULE_OPERATOR_METADATA_MANUAL_MIRROR
                    and v["path"] == "compiler/capabilities.py"
                    and v["symbol"] == "_CAP_MIRROR"
                    and v["owner_group"] == "operator_metadata"
                    for v in failed["violations"]
                ), failed["violations"])
                p8 = om.build_metrics_payload("P8", repo_root=bad_root)
                self.assertTrue(any(
                    f.startswith("operator_metadata_manual_mirror_findings:")
                    for f in p8["threshold_failures"]
                ), p8["threshold_failures"])
                self.assertGreaterEqual(
                    p8["metrics"]["operator_metadata_manual_mirror_findings"], 1
                )
                p8s7 = om.build_metrics_payload("P8.S7", repo_root=bad_root)
                self.assertEqual(p8s7["active_metrics"], self._base_metrics())
                self.assertIsNone(
                    p8s7["metrics"]["operator_metadata_manual_mirror_findings"]
                )
                self.assertEqual(p8s7["threshold_failures"], [])
                self.assertEqual(p8s7["violations"], [])

        # One real-repo P10.S1 full-active (15-key) gate and CLI smoke; the
        # CLI JSON must equal the cached in-process payload.
        payload10 = _real_repo_metrics_payload("P10.S1")
        self.assertEqual(payload10["stage"], "P10.S1")
        self.assertEqual(len(payload10["active_metrics"]), 15)
        self.assertEqual(len(payload10["active_thresholds"]), 15)
        self.assertEqual(payload10["active_metrics"], self._expected_metrics())
        self.assertEqual(payload10["active_thresholds"], self._expected_thresholds())
        self.assertEqual(payload10["threshold_failures"], [])
        self.assertEqual(payload10["violations"], [])
        self.assertEqual(payload10["pending_legacy"], [])
        self.assertEqual(
            payload10["metrics"]["validator_submodule_violations"], 0
        )
        self.assertEqual(
            payload10["metrics"]["operator_registry_parity_failures"], 0
        )
        self.assertEqual(
            payload10["metrics"]["operator_metadata_manual_mirror_findings"], 0
        )
        self.assertTrue(all(c["complete"] for c in payload10["call_chains"]))
        smoke = _run_metrics([
            "--stage", "P10.S1", "--repo-root", str(cl.REPO_ROOT),
        ])
        self.assertEqual(smoke.returncode, 0, smoke.stderr)
        self.assertEqual(json.loads(smoke.stdout), payload10)


class TestKernelCoreModelPrefixGuards(unittest.TestCase):
    def test_00_kernel_forbidden_lists_include_all_core_split_files(self):
        validator_split_files = tuple(
            path for path in cl.VALIDATOR_OWNER_FILES
            if path != "driver/common/litenpu_plan_validator.c"
        )
        new_basenames = tuple(sorted({
            *(
                path.split("/")[-1]
                for path in cl.CORE_OWNER_FILES
            ),
            *(
                path.split("/")[-1]
                for path in cl.RUNNER_OWNER_FILES
            ),
            *(
                path.split("/")[-1]
                for path in validator_split_files
            ),
            *(
                header
                for header in cl.OWNERSHIP_MANIFEST["restricted_private_headers"]
                if header.startswith("litenpu_exec_")
                or header == "litenpu_model_internal.h"
                or header.startswith("litenpu_runner_")
                or header == "litenpu_plan_validator_internal.h"
            ),
        }))
        for name in new_basenames:
            self.assertIn(name, cl.KERNEL_CORE_FORBIDDEN_COMMON_BASENAMES)
            self.assertIn(name, cl.KERNEL_BUS_FORBIDDEN_COMMON_BASENAMES)
        for path in (
            *cl.CORE_OWNER_FILES,
            *cl.RUNNER_OWNER_FILES,
            *cl.VALIDATOR_OWNER_FILES,
        ):
            self.assertIn(path.split("/")[-1], cl._KNOWN_COMMON_SRC)
        self.assertIn("litenpu_runner_", cl.KERNEL_CORE_FORBIDDEN_COMMON_PREFIXES)
        self.assertIn("litenpu_runner_", cl.KERNEL_BUS_FORBIDDEN_COMMON_PREFIXES)
        self.assertIn(
            "litenpu_plan_validator_", cl.KERNEL_CORE_FORBIDDEN_COMMON_PREFIXES
        )
        self.assertIn(
            "litenpu_plan_validator_", cl.KERNEL_BUS_FORBIDDEN_COMMON_PREFIXES
        )
        probe_names = (
            *new_basenames,
            "litenpu_runner_future_probe.c",
            "litenpu_runner_future_probe.h",
            "litenpu_plan_validator_future_probe.c",
            "litenpu_plan_validator_future_probe.h",
        )
        probe = "".join(f'#include "{name}"\n' for name in probe_names)
        core_hits = cl.scan_kernel_core_source("driver/kernel/core/probe.c", probe)
        bus_hits = cl.scan_kernel_bus_source("driver/kernel/bus/probe.c", probe)
        expected = set(probe_names)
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
