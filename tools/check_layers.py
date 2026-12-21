#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Reusable stdlib-only architecture boundary checker for `LiteNPU`.

Checks performed (all paths are repo-relative, with no hardcoded workspace paths):

* Python import boundaries:
  - `compiler/` cannot import runtime/backend/adapter/board/test/bench modules.
  - downstream packages (`deploy/`, `bench/`, `test/`, etc.) cannot import `targets/`.
  - `targets/` cannot import `litenpu.compiler`, `deploy`, `bench`, `test`, `driver`, or `adapters`.
  - production package directories cannot import `test/` or `test.*`.
* C/C++ include and API boundaries:
  - adapter runtime C/C++ may only include public `litenpu.h`, adapter-local headers, and
    framework/system headers; driver internals, kernel core/UAPI, backend, compiler, and
    core headers are rejected.
  - `driver/common/` stays freestanding: no POSIX/Linux headers, no libc
    allocator/stdio/env/process calls, no adapter/kernel-UAPI/backend/compiler includes,
    no weak attributes, and no `LITENPU_LINK_LINUX_BACKENDS`/`LITENPU_PROFILE_*`/`__linux__`
    platform guards (narrow baseline exceptions recorded).
  - `driver/kernel/core/` and `driver/kernel/bus/` do not include user-space
    backend/common runner/session/compiler/adapter code (shared minimal BO/scheduler
    contract allowed).
  - production/demo/adapters/deploy/bench/tools/compiler/driver/core/targets/software/
    frontend/soc source, build, and Markdown files (`docs/*.md`, root `README.md`/`AGENTS.md`,
    package README Markdown, `test/README.md`) must not reference removed legacy LXSL/direct
    surfaces (`LXSL`, `legacy_lxsl`, `software/src`, `litenpu_scheduler_fw`/`scheduler_fw`,
    removed legacy runtime/scheduler headers), removed legacy harness/runtime tokens
    (`c_sw`, `migen_sim`, `xsim`, `HostCSW`, legacy serial/job-scheduler ABI and SW HAL
    symbols), or removed legacy helper names; no transitional helper exemptions are
    permitted. Historical `doc/` and test code/fixtures stay outside this scan; legitimate
    Vivado `xsim` simulator tool-name prose remains allowed.
  - production/demo/adapters/deploy/bench/tools/compiler/driver source, Markdown docs, and
    help text must not reference removed legacy URI aliases (`npu_dev://`, `soc://`,
    `litex://`); canonical schemes are `npu://`, `baremetal://`, and test-only opt-in
    `mock://`.
  - removed legacy stack paths (`firmware/legacy_lxsl/`, `deploy/legacy_lxsl.py`,
    `software/src/`, old runtime/scheduler headers, removed backends, deleted profiling
    stack/test files) must stay deleted.
  - `core/` RTL Python does not reference ONNX/model file paths.
* Informational source-list duplication report for hardcoded `driver/common/*.c`,
  `driver/backends/*.c` lists in build scripts.
* No-new-hardcoded-absolute-path guard for tracked/working-tree source files using a
  general slash-prefixed POSIX path detector (URLs, shebangs, and explicit benign tokens
  exempted), with narrow per-file baseline exceptions stored in
  `tools/architecture_baseline.json`.
* Phase 3A layout/plan boundary rules:
  - production/harness/tool source must not contain legacy custom hardware-template
    markers (`LPT1`, `TILE_TEMPLATE_MAGIC`, `TILE_TEMPLATE_FMT`); the canonical
    real-`HWTileDesc` alias/export in `compiler/plan_payload.py` is narrowly exempted;
  - approved Phase 3A layout/plan Python/C/header modules forbid dynamic
    hook/callback registration, function pointers/weak hooks, eval/exec/dynamic
    imports, and dynamic getattr dispatch on layout/stride/tail/quant names;
  - `lp_layout_*` C primitives are implemented only in the approved primitive
    modules `driver/common/litenpu_layout.c`,
    `driver/common/litenpu_layout_f32.c`, and
    `driver/common/litenpu_layout_runtime.c` and declared only in
    `driver/include/internal/litenpu_layout.h`; private view/helper
    implementations live only in the approved helper module
    `driver/common/litenpu_layout_view.c` and are declared only in the
    declaration-only header `driver/include/internal/litenpu_layout_view.h`;
    layout headers may not contain logic-bearing function definitions or
    static-inline bodies; layout modules may only include freestanding layout
    contract headers, and canonical Python layout helpers live only in
    `compiler/layout_normalize.py` and the pure descriptor layout module
    `compiler/desc_layout.py`;
  - the five `driver/common/litenpu_plan_validator*.c` owner modules remain pure
    validation/reloc apply (no layout-transform references, layout/stride/tail/quant
    derivation helpers, or compiler/lowering includes); their shared private header
    `driver/include/internal/litenpu_plan_validator_internal.h` is declaration-only
    and owner-internal;
  - P8.S4 `validator_submodule_ownership` (rule registered in `OWNERSHIP_RULES`/
    `RULE_NAMES`, never baselined): only the five validator `.c` owner modules may
    include `litenpu_plan_validator_internal.h`; the private header is declaration-only
    (no static inline/function-body/logic-or-mutable-global definitions); the five
    submodules call each other only through declared narrow APIs (`lp_pv_*` declared in
    the private header plus existing shared loader-header bridge declarations), never
    through another submodule's file-local `static` helper/private state or undeclared
    cross-submodule calls; the five-module prefix layout-derivation scans are included
    in the same ownership metric;
  - `driver/common/litenpu_plan_loader.c` and
    `driver/include/internal/litenpu_plan_loader.h` stay pure v6 load/view/binding
    code (no layout/stride/tail/quant/geometry derivation helpers, layout transforms,
    or compiler/lowering includes);
  - mock plan metadata must emit `hardware_overlap_measured=False`, and no
    production/harness/tool source may claim `hardware_overlap_measured=True`.
* Phase 4 clean-build v6-only rules (production code/config prefixes only; tests,
  negative fixtures, historical docs, and build artifacts excluded):
  - reject reintroduction of the removed package ABI range constant/token
    `LITENPU_PKG_ABI_VERSION_MIN`/`PKG_ABI_VERSION_MIN`/`pkg_abi_version_min`;
  - reject removed v5 package acceptance/reader/serializer symbols, types, and
    generated-layout macros (`PackageHeader`, `serialize_package`,
    `package_trailer_*`, `package_expected_bytes`, `*_package_io_bindings`,
    `litenpu_pkg_layout64`, `litenpu_pkg_header_t`, `litenpu_layer_desc_t`,
    `litenpu_pkg_io_binding_t`, `LITENPU_PKG_HEADER_BYTES`,
    `LITENPU_LAYER_DESC_BYTES`, `LITENPU_PKG_IO_BINDING_BYTES`); comments,
    docstrings, and the internal lowering `LayerDesc` dataclass name remain allowed;
  - `compiler/emulator.py` and its private `compiler/emulator_math.py` helper remain a
    clean-room oracle with no imports of plan/layout/pass/emitter/packer/diagnostics/
    driver/onnx_frontend/ONNX modules and no shared consumer math/packing/geometry helper
    symbols from `litenpu.common` beyond an explicit pure-constant/type allowlist.
* Frozen C CPU fallback surface (P3.S2; production tree under `driver/`, no baseline):
  - the frozen file set is exactly `driver/common/litenpu_cpu_fallback.c`,
    `driver/common/litenpu_cpu_fallback_ops.c`, `driver/common/litenpu_cpu_step.c`, and
    `driver/common/litenpu_cpu_step_helpers.c`; any new `litenpu_cpu_fallback*.c` or
    `litenpu_cpu_step*.c` file under `driver/` is rejected;
  - `cf_exec_op_with_layout` op cases (30) and `cs_build_desc_impl` /
    `cs_validate_operands` op branch cases/token sets are frozen exactly (no added,
    removed, or duplicated cases/branches/tokens);
  - top-level function definitions and non-static exports in the four frozen files are
    locked to the exact whitelist, so new op handlers, static helpers, and unregistered
    exports are rejected. Exceptions require a separate ADR/user approval plus an
    intentional whitelist update in this checker (never a baseline exception).
* Ownership/private-state rules (P5.S2+; `OWNERSHIP_RULES`, never baselined):
  - manifest-driven owner groups, private struct fields, pointer edges, fixed core
    header/include-direction matrix, and direct/alias/cast/chain private-field access
    checks (`ownership_private_field_access`, `ownership_include_direction`);
  - P5.S3 `session_shell_ownership` (rule registered at P5.S3): exact session shell
    allowlist `litenpu_session.c`/`litenpu_session.h` only (other `litenpu_session*`
    production files and deleted `litenpu_session_internal.h` forbidden), handle
    struct field whitelist `{core, owns_heap_struct, static_slot}` with manifest
    completeness, function-like/member/call macro bans, shell `.c` business-loop/
    state-cache/error-buffer/direct-call bans, context bound IO/batch storage only in
    `exec_io`/`exec_async`, and the <=150-line necessary condition for
    `litenpu_session.c`.
  - P6.S3 `runtime_probe_direct_field_access` (rule registered at P6.S3): Python
    test/profiling probes (`test/test_*.py`, `test/profiling/**/*.py`, excluding the
    guard's own synthetic-fixture suite `test/test_ownership_rules.py`) must not
    contain embedded C strings that directly access private fields of
    `litenpu_rt_model_t`/`litenpu_rt_workspace_t`/`litenpu_rt_sync_state_t`; mixed
    full-type stack/static declarations, accessor calls, and the
    `litenpu_rt_workspace_cfg_t::sync_state` pointer API remain allowed.
  - P5.S4 `single_error_diag_owner_failures` (rule registered at P5.S4): single
    per-core `char last_error[` storage member in
    `driver/include/internal/litenpu_exec_error_internal.h` (`struct
    litenpu_exec_error_state`, also holding the internal `ctx_last_error[]` buffer
    and `err_spin`; no global/static/by-value state objects or non-core pointer
    fields, and no other `*last_error[` buffer outside the owner struct), no public
    `litenpu_load_diag_t` state fields/copies outside caller out-params/local
    temporaries, internal `lp_load_diag_t` state only in `litenpu_runtime.h` owner
    fields (`rt_model.load_diag`/`rt_workspace.diag`) plus read-only getters, one
    non-static pure `litenpu_load_diag_t` conversion helper in
    `driver/common/litenpu_exec_error.c`, and no duplicate helpers/aliases.
* Phase 6 single-emitter / descriptor-contract / kernel guard rules:
  - `litenpu_emit_*` C op->`HWTileDesc` emitter definitions, declarations, and calls
    are forbidden outside the sole compiler emitter `compiler/plan_emitter.py`
    (source scan covers `driver/`, `demo/`, `test/`, and other production packages;
    historical docs/build artifacts excluded);
  - hand-written mirrored `HWTileDesc` bitfield/field constants, opcode encoders,
    literal bitfield extraction/composition, and duplicate descriptor packers are
    forbidden outside generated contract artifacts, approved thin alias/frozen public
    headers, and the clean-room oracle (kernel sources use the dedicated guard below;
    legacy boot-ROM/demo fixtures are explicitly documented exemptions);
  - Phase 7 kernel guard (active): `driver/kernel/` sources must not define mirrored
    descriptor bitfield constants, manual field bitfield operations, duplicate
    descriptor packers, or hand-written per-op (`HWOpMode`/`DMAOpSubMode`)
    validation/span switch/if-chain helpers. The P7-W1 table-driven rewrite of
    `npu_graph.c` removed the sole legacy exemption, so
    `_KERNEL_LEGACY_OP_BRANCH_EXEMPTIONS` is empty and the full no-op-branch rule
    applies to every kernel file/function.
  - P7.S1 shared relocation/binding authority (never baselined): the freestanding
    `driver/common/litenpu_reloc_binding.c` +
    `driver/include/internal/litenpu_reloc_binding.h` helper is registered in
    `_KNOWN_COMMON_SRC`, `KERNEL_SHARED_COMMON_BASENAMES` (explicit kernel-shared
    subset, not a wildcard prefix), `OWNERSHIP_SHARED_HEADERS`, and the
    `reloc_binding` owner group (`reloc_binding_helper` manifest section,
    activation `P7.S1`); kernel core/bus may include the shared helper header while
    other userspace common/backend headers remain forbidden.
  - P7.S2 kernel/userspace scheduler/runner/session boundary (never baselined):
    kernel core/bus/header files (`driver/kernel/core/**`, `driver/kernel/bus/**`)
    must not include `litenpu_internal.h`, scheduler private headers
    (`litenpu_scheduler_internal.h`), runner/session/context headers, or other
    userspace-only common/backend headers, and must not access scheduler/runner/
    session private fields (`litenpu_sched_job_slot_t`, `litenpu_deferred_job_t`,
    kernel-restricted `litenpu_device_t`/`litenpu_core_state_t` scheduler state,
    `litenpu_runner_t`/`litenpu_session_t`/`litenpu_context_t`/core handles).
    Kernel-shared source/header lists in `driver/sources.mk` are explicit
    allowlists (`kernel_shared` manifest) and direct project includes are checked
    against explicit kernel-shared allowed headers. The legacy
    `kernel_core_userspace_include` baseline exception for `npu_queue.c` is
    removed; `ownership_metrics.py --stage P7.S2` enforces the same field/include
    thresholds (with scheduler-owned `pending_legacy` cleared).
  - P7.S3 kernel batch/fence/graph-handle single-owner boundary (never baselined):
    rules `prepared_graph_cross_layer_ptr`, `session_executor_direct_kops`, and
    `graph_handle_owner_violation` (registered in `OWNERSHIP_RULES`/`RULE_NAMES`)
    plus manifest `kernel_graph_boundary` (activation P7.S3, owner `runner`).
    Core/entry/session/executor production files and `litenpu_executor.h` must not
    use `prepared_graph`/`prepared_bindings`/`kernel_graph_handle` internal
    pointers; `litenpu_session.c`/`litenpu_executor.c` must not reference
    `litenpu_kernel_backend_ops_t`/`kops` directly (scheduler thin APIs
    `litenpu_sched_is_kernel_backend`, `litenpu_sched_kernel_batch_supported`,
    `litenpu_sched_submit_batch_ext`, `litenpu_sched_wait_fence_ext` and runner
    cache/bind APIs are allowed); runner kg cache (`litenpu_kernel_graph_key_t`/
    `litenpu_kernel_graph_entry_t`/`kg_cache`) and
    `litenpu_runner_kernel_graph_*`/scheduler graph-handle lifecycle definitions
    have single owners with no duplicate cache/commit/invalidate ownership. Backend
    include-direction rules are active at P7.S3 (`backend_npu_dev.c` no
    `litenpu_runner.h`; `linux_file_io.c` uses public `litenpu.h`), and
    `ownership_metrics.py --stage P7.S3`/`--stage P7` activates
    `prepared_graph_cross_layer_ptrs=0`, `session_executor_direct_kops=0`, and
    `graph_handle_owner_violations=0` (12-key active set; P7.S1/P7.S2 retain the
    9-key active set with these counts informational).
* Phase 8 operator-metadata manual-mirror guard (P8.S8; `OPERATOR_METADATA_RULES`,
  never baselined):
  - Python module-level assignments in `compiler/capabilities.py`,
    `compiler/compiler_diagnostics.py`, `compiler/frontend_onnx.py`,
    `compiler/operators.py`, all `compiler/onnx_frontend/**/*.py`, and all
    `compiler/passes/**/*.py` must not hand-mirror operator/ONNX names, `OpType`
    member lists, opcode numeric sets, or capability metadata field dicts; the
    generated `compiler/_op_registry_gen.py` is exempt, and only the exact seven
    `OPERATOR_METADATA_EXEMPT_SYMBOLS` hand policy/fusion/lowering sets are
    exempt (`BOUNDARY_PASS_LAYER_OPS` must derive from the generated
    `boundary_passthrough` query). `frontend_onnx._NODE_DISPATCH` stays a literal
    key->handler table; `compiler/operators.py` stays a pure query module with no
    callables/registration/hooks/dynamic dispatch.
  - C scans reject the legacy `lp_pv_op_type_known` helper/switch mirrors and
    require generated `lp_op_registry_op_known()` in
    `driver/common/litenpu_plan_validator_payload.c`; reject
    `lv_family_from_op_type`/`LITENPU_OP_*` switch-case mirrors and require
    generated `lp_op_registry_liveness_family()` in
    `driver/common/litenpu_liveness.c`; and require
    `driver/include/internal/litenpu_hw_regs.h` to consume generated
    `LP_OP_TYPE_*` aliases (the only descriptor-opcode exceptions are
    `LITENPU_OP_SET_BASE`/`LITENPU_OP_NOP_FENCE`, which must derive from
    `LITENPU_DESC_OP_*`). Generated contract files, the four frozen C CPU
    fallback files, tests, docs, and tools are outside the scan targets.

Baseline exceptions live in `tools/architecture_baseline.json`. Every exception is
matched by `(rule, path, match)` (no line numbers), so unrelated edits do not churn
the baseline while new violations fail immediately.
"""

from __future__ import annotations

import argparse
import ast
import bisect
from collections import Counter
from dataclasses import dataclass
import importlib.util
import io
import json
from pathlib import Path
import re
import subprocess
import sys
import tokenize
from typing import Any, Iterable


REPO_ROOT = Path(__file__).resolve().parent.parent
BASELINE_REL = Path("tools/architecture_baseline.json")
SELF_REL = "tools/check_layers.py"
BASELINE_REL_POSIX = BASELINE_REL.as_posix()
# Canonical shared build source manifest; excluded from source-list duplication reporting.
CANONICAL_SOURCE_MANIFEST_RELS = frozenset({"driver/sources.mk"})

# Canonical Rule Names -----------------------------------------------------------------------------
# Single source of truth for architecture checker rule identifiers. Downstream guard tests import
# these constants/collections instead of duplicating literal rule names.

RULE_COMPILER_RUNTIME_IMPORT = "compiler_runtime_import"
RULE_TARGETS_DEPENDENCY = "targets_dependency"
RULE_TARGETS_IMPORT_BOUNDARY = "targets_import_boundary"
RULE_PRODUCTION_TEST_IMPORT = "production_test_import"
RULE_ORACLE_INDEPENDENCE_IMPORT = "oracle_independence_import"
RULE_ORACLE_SHARED_MATH_SYMBOL = "oracle_shared_math_symbol"
RULE_PYTHON_SYNTAX_ERROR = "python_syntax_error"
RULE_ADAPTER_INTERNAL_INCLUDE = "adapter_internal_include"
RULE_DRIVER_COMMON_POSIX_INCLUDE = "driver_common_posix_include"
RULE_DRIVER_COMMON_BOUNDARY_INCLUDE = "driver_common_boundary_include"
RULE_DRIVER_COMMON_WEAK_SYMBOL = "driver_common_weak_symbol"
RULE_DRIVER_COMMON_PLATFORM_MACRO = "driver_common_platform_macro"
RULE_DRIVER_COMMON_FORBIDDEN_API = "driver_common_forbidden_api"
RULE_KERNEL_CORE_USERSPACE_INCLUDE = "kernel_core_userspace_include"
RULE_KERNEL_BUS_USERSPACE_INCLUDE = "kernel_bus_userspace_include"
RULE_PRODUCTION_LEGACY_LXSL_REFERENCE = "production_legacy_lxsl_reference"
RULE_PRODUCTION_LEGACY_URI_ALIAS = "production_legacy_uri_alias"
RULE_LEGACY_PATH_REINTRODUCED = "legacy_path_reintroduced"
RULE_CORE_RTL_ONNX_REFERENCE = "core_rtl_onnx_reference"
RULE_LEGACY_HARDWARE_TEMPLATE_MARKER = "legacy_hardware_template_marker"
RULE_PHASE3A_DYNAMIC_HOOK_DISPATCH = "phase3a_dynamic_hook_dispatch"
RULE_LAYOUT_PRIMITIVE_OWNERSHIP = "layout_primitive_ownership"
RULE_VALIDATOR_LAYOUT_DERIVATION = "validator_layout_derivation"
RULE_LOADER_LAYOUT_DERIVATION = "loader_layout_derivation"
RULE_MOCK_HARDWARE_OVERLAP_CLAIM = "mock_hardware_overlap_claim"
RULE_LEGACY_PKG_ABI_VERSION_MIN = "legacy_pkg_abi_version_min"
RULE_LEGACY_V5_PACKAGE_SURFACE = "legacy_v5_package_surface"
RULE_SOURCE_LIST_DUPLICATE = "source_list_duplicate"
RULE_ABSOLUTE_PATH = "absolute_path"
RULE_DESCRIPTOR_EMITTER_REINTRODUCTION = "descriptor_emitter_reintroduction"
RULE_DESCRIPTOR_BITFIELD_MIRROR = "descriptor_bitfield_mirror"
RULE_KERNEL_HANDWRITTEN_OP_BRANCH = "kernel_handwritten_op_branch"
RULE_CPU_FALLBACK_OP_CASE_SET = "cpu_fallback_op_case_set"
RULE_CPU_FALLBACK_OP_BRANCH_SET = "cpu_fallback_op_branch_set"
RULE_CPU_FALLBACK_FILE_SET = "cpu_fallback_file_set"
RULE_CPU_FALLBACK_SYMBOL_SET = "cpu_fallback_symbol_set"
RULE_OWNERSHIP_PRIVATE_FIELD_ACCESS = "ownership_private_field_access"
RULE_OWNERSHIP_INCLUDE_DIRECTION = "ownership_include_direction"
RULE_SESSION_SHELL_OWNERSHIP = "session_shell_ownership"
RULE_SINGLE_ERROR_DIAG_OWNER = "single_error_diag_owner_failures"
RULE_RUNTIME_PROBE_DIRECT_FIELD_ACCESS = "runtime_probe_direct_field_access"
RULE_PREPARED_GRAPH_CROSS_LAYER_PTR = "prepared_graph_cross_layer_ptr"
RULE_SESSION_EXECUTOR_DIRECT_KOPS = "session_executor_direct_kops"
RULE_GRAPH_HANDLE_OWNER_VIOLATION = "graph_handle_owner_violation"
RULE_VALIDATOR_SUBMODULE_OWNERSHIP = "validator_submodule_ownership"
RULE_OPERATOR_METADATA_MANUAL_MIRROR = "operator_metadata_manual_mirror"

# Backward-compatible canonical aliases used by existing Phase 6 tests/importers.
DESC_EMITTER_RULE = RULE_DESCRIPTOR_EMITTER_REINTRODUCTION
DESC_MIRROR_RULE = RULE_DESCRIPTOR_BITFIELD_MIRROR
KERNEL_OP_BRANCH_RULE = RULE_KERNEL_HANDWRITTEN_OP_BRANCH

PHASE3A_RULES = (
    RULE_LEGACY_HARDWARE_TEMPLATE_MARKER,
    RULE_PHASE3A_DYNAMIC_HOOK_DISPATCH,
    RULE_LAYOUT_PRIMITIVE_OWNERSHIP,
    RULE_VALIDATOR_LAYOUT_DERIVATION,
    RULE_MOCK_HARDWARE_OVERLAP_CLAIM,
)
PHASE3B_RULES = (
    RULE_PRODUCTION_LEGACY_URI_ALIAS,
    RULE_LEGACY_PATH_REINTRODUCED,
)
PHASE4_RULES = (
    RULE_LOADER_LAYOUT_DERIVATION,
    RULE_ORACLE_INDEPENDENCE_IMPORT,
    RULE_ORACLE_SHARED_MATH_SYMBOL,
    RULE_LEGACY_PKG_ABI_VERSION_MIN,
    RULE_LEGACY_V5_PACKAGE_SURFACE,
)
PHASE6_RULES = (
    DESC_EMITTER_RULE,
    DESC_MIRROR_RULE,
    KERNEL_OP_BRANCH_RULE,
)
CPU_FALLBACK_FREEZE_RULES = (
    RULE_CPU_FALLBACK_OP_CASE_SET,
    RULE_CPU_FALLBACK_OP_BRANCH_SET,
    RULE_CPU_FALLBACK_FILE_SET,
    RULE_CPU_FALLBACK_SYMBOL_SET,
)
OWNERSHIP_RULES = (
    RULE_OWNERSHIP_PRIVATE_FIELD_ACCESS,
    RULE_OWNERSHIP_INCLUDE_DIRECTION,
    RULE_SESSION_SHELL_OWNERSHIP,
    RULE_SINGLE_ERROR_DIAG_OWNER,
    RULE_RUNTIME_PROBE_DIRECT_FIELD_ACCESS,
    RULE_PREPARED_GRAPH_CROSS_LAYER_PTR,
    RULE_SESSION_EXECUTOR_DIRECT_KOPS,
    RULE_GRAPH_HANDLE_OWNER_VIOLATION,
    RULE_VALIDATOR_SUBMODULE_OWNERSHIP,
)
OPERATOR_METADATA_RULES = (
    RULE_OPERATOR_METADATA_MANUAL_MIRROR,
)
LEGACY_BAN_RULES = (
    RULE_PRODUCTION_LEGACY_LXSL_REFERENCE,
    *PHASE3B_RULES,
)
# Explicit aliases grouped by phase for guard-test reuse.
RULES_PHASE3A = PHASE3A_RULES
RULES_PHASE3B = PHASE3B_RULES
RULES_PHASE4 = PHASE4_RULES
RULES_PHASE6 = PHASE6_RULES
RULES_CPU_FALLBACK_FREEZE = CPU_FALLBACK_FREEZE_RULES
RULES_OWNERSHIP = OWNERSHIP_RULES
RULES_OPERATOR_METADATA = OPERATOR_METADATA_RULES
RULES_LEGACY_BAN = LEGACY_BAN_RULES
RULE_NAMES = frozenset({
    RULE_COMPILER_RUNTIME_IMPORT,
    RULE_TARGETS_DEPENDENCY,
    RULE_TARGETS_IMPORT_BOUNDARY,
    RULE_PRODUCTION_TEST_IMPORT,
    RULE_ORACLE_INDEPENDENCE_IMPORT,
    RULE_PYTHON_SYNTAX_ERROR,
    RULE_ADAPTER_INTERNAL_INCLUDE,
    RULE_DRIVER_COMMON_POSIX_INCLUDE,
    RULE_DRIVER_COMMON_BOUNDARY_INCLUDE,
    RULE_DRIVER_COMMON_WEAK_SYMBOL,
    RULE_DRIVER_COMMON_PLATFORM_MACRO,
    RULE_DRIVER_COMMON_FORBIDDEN_API,
    RULE_KERNEL_CORE_USERSPACE_INCLUDE,
    RULE_KERNEL_BUS_USERSPACE_INCLUDE,
    RULE_PRODUCTION_LEGACY_LXSL_REFERENCE,
    RULE_PRODUCTION_LEGACY_URI_ALIAS,
    RULE_LEGACY_PATH_REINTRODUCED,
    RULE_CORE_RTL_ONNX_REFERENCE,
    *PHASE3A_RULES,
    *PHASE4_RULES,
    RULE_SOURCE_LIST_DUPLICATE,
    RULE_ABSOLUTE_PATH,
    *PHASE6_RULES,
    *CPU_FALLBACK_FREEZE_RULES,
    *OWNERSHIP_RULES,
    *OPERATOR_METADATA_RULES,
})

TOP_LEVEL_PACKAGES = frozenset({
    "compiler", "core", "soc", "software", "driver", "frontend", "adapters",
    "targets", "deploy", "bench", "test", "demo", "tools",
})

COMPILER_FORBIDDEN_PREFIXES = (
    "litenpu.driver",
    "litenpu.adapters",
    "litenpu.targets",
    "litenpu.test",
    "litenpu.bench",
    "litenpu.software",
    "litenpu.soc",
    "litenpu.frontend",
)

EMULATOR_REL = "compiler/emulator.py"
EMULATOR_MATH_REL = "compiler/emulator_math.py"
ORACLE_MODULE_RELS = frozenset({EMULATOR_REL, EMULATOR_MATH_REL})
ORACLE_FORBIDDEN_PREFIXES = (
    "litenpu.driver",
    "litenpu.adapters",
    "litenpu.targets",
    "litenpu.test",
    "litenpu.bench",
    "litenpu.software",
    "litenpu.compiler.plan_ir",
    "litenpu.compiler.plan_emitter",
    "litenpu.compiler.plan_builder",
    "litenpu.compiler.plan_payload",
    "litenpu.compiler.plan_schema",
    "litenpu.compiler.layout_normalize",
    "litenpu.compiler.desc_layout",
    "litenpu.compiler.lowering",
    "litenpu.compiler.lowering_context",
    "litenpu.compiler.lowering_passes",
    "litenpu.compiler.passes",
    "litenpu.compiler.packer",
    "litenpu.compiler.compiler_diagnostics",
    "litenpu.compiler.onnx_frontend",
    "litenpu.compiler.frontend_onnx",
    "litenpu.compiler.ir",
    "litenpu.compiler.geometry",
    "litenpu.compiler.capabilities",
    "onnx",
    "onnxruntime",
    "builtins",
    "importlib",
)

# Dynamic execution/import identifiers forbidden in clean-room oracle modules.
ORACLE_FORBIDDEN_DYNAMIC_NAMES = frozenset({
    "eval",
    "exec",
    "compile",
    "__import__",
    "import_module",
    "__builtins__",
})

PURE_GENERATED_ORACLE_MODULE = "litenpu.compiler._plan_contract_gen"


def _oracle_generated_symbol_allowed(name: str) -> bool:
    """Generated pure constants module exposes only LP_*/LITENPU_* data constants."""
    return name.startswith(("LP_", "LITENPU_"))


ORACLE_ALLOWED_MODULE_PATHS = frozenset({
    "litenpu",
    "litenpu.common",
    "litenpu.compiler",
    "litenpu.compiler.emulator_math",
    # P8.S2 generated pure constants (no functions/imports/math); emulator consumes only
    # generated wire/op constants, never shared plan/layout helpers.
    PURE_GENERATED_ORACLE_MODULE,
})

# Explicit pure-constant/enum/data-structure allowlist for `litenpu.common` imports in the
# clean-room oracle modules.  Functions (math/packing/stride/quantization/geometry transforms)
# are intentionally absent and must live in `compiler/emulator_math.py`.
ORACLE_ALLOWED_COMMON_SYMBOLS = frozenset({
    "D2S_FLAG_CRD",
    "D2S_FLAG_S2D",
    "GATHER_R0_CONST_INDICES",
    "GATHER_R0_WEIGHT_TABLE",
    "IO_DIR_INPUT",
    "IO_DIR_OUTPUT",
    "IO_DIR_STATE_INOUT",
    "IO_LAYOUT_NCHW",
    "IO_LAYOUT_NCL",
    "IO_PREPACK_CH_PAD_NHWC",
    "IO_PREPACK_NONE",
    "LITENPU_ALIGN_BYTES",
    "LITENPU_PAD64_CONFLICT_MOD",
    "LITENPU_PAD64_EXTRA_BYTES",
    "LITENPU_PAD64_MIN_STRIDE",
    "LOWBIT_GROUP_ENTRY_BYTES",
    "LOWBIT_GROUP_SIZES",
    "PAD_MODE_EDGE",
    "PAD_MODE_REFLECT",
    "R0_PAD64_IN2",
    "REDUCE_MODE_MAX",
    "REDUCE_MODE_MIN",
    "RESIZE_COORD_ALIGN_CORNERS",
    "RESIZE_COORD_ASYMMETRIC",
    "RESIZE_MODE_BILINEAR",
    "SOFTMAX_R0_CAUSAL_MASK",
    "SUBFLAG_AXIS_H",
    "SUBFLAG_AXIS_W",
    "SUBFLAG_DECONV_INTERLEAVE",
    "SUBFLAG_IN2_UINT8",
    "SUBFLAG_POOL_EXCLUDE_PAD",
    "SUBFLAG_PRE_LUT_UINT8",
    "SUBFLAG_STRIDED_IN2",
    "TRANSPOSE_SUBOP_MAT2D",
    "TRANSPOSE_SUBOP_SWAP_MID",
    "ChannelEpilogue",
    "DType",
    "HWFeature",
    "HardwareConfig",
    "LayerFlags",
    "OpType",
})

# Explicit shared function-level math/packing/stride/quantization/geometry helper symbols
# forbidden in oracle modules (defense-in-depth alongside the pure-symbol allowlist above).
# Covers every top-level function in `common.py` and `compiler/onnx_frontend/utils.py`.
ORACLE_FORBIDDEN_SHARED_SYMBOLS = frozenset({
    "_compute_clamp_bounds_for_dtype",
    "_dtype_from_np",
    "_dtype_from_onnx_elem",
    "_dtypes_from_mask",
    "_eval_norm_rows_common",
    "_extract_value_dtypes",
    "_extract_value_shapes",
    "_from_s8_for_dtype",
    "_get_attr",
    "_hw_cfg_manifest_decode_bool",
    "_hw_cfg_manifest_decode_dtype_mask",
    "_hw_cfg_manifest_decode_feature_mask",
    "_hw_cfg_manifest_decode_features",
    "_hw_cfg_manifest_decode_int",
    "_hw_cfg_manifest_decode_small_ram_style",
    "_hw_cfg_manifest_decode_supported_dtypes",
    "_hw_cfg_manifest_decode_w4_dsp_lanes",
    "_hw_cfg_manifest_encode_bool",
    "_hw_cfg_manifest_encode_features",
    "_hw_cfg_manifest_encode_int",
    "_hw_cfg_manifest_encode_small_ram_style",
    "_hw_cfg_manifest_encode_supported_dtypes",
    "_hw_cfg_manifest_encode_w4_dsp_lanes",
    "_hw_cfg_manifest_manifest_value",
    "_hw_cfg_manifest_paired_int",
    "_load_contract_gen",
    "_load_hw_desc_contract_gen",
    "_load_plan_contract_gen",
    "_make_nonlinear_fn",
    "_np_dtype_for",
    "_onnx_shape_to_nhwc",
    "_read_hw_cfg_onchip_bytes",
    "_read_hw_cfg_ordered",
    "_read_hw_cfg_split_lo_hi",
    "_resize_coord_q16",
    "_scalar_zp",
    "_sdiv_round_half_away",
    "_seq_logical_to_nhwc",
    "_to_s8",
    "_toposort_nodes",
    "_validate_hw_config_manifest_keys",
    "align_up",
    "anti_conflict_row_stride",
    "build_lut_256",
    "compute_crc32",
    "compute_group_quant_params",
    "compute_layernorm_quantized",
    "compute_norm_epilogue_params",
    "compute_rmsnorm_quantized",
    "compute_softmax_lut_quantized",
    "compute_w4_per_channel_params",
    "dequantize_output",
    "derive_dtypes_for_features",
    "dtype_element_bytes",
    "eval_depth_to_space",
    "eval_groupnorm_integer",
    "eval_layernorm_rows_from_params",
    "eval_prelu_integer",
    "eval_reduce_integer",
    "eval_resize_bilinear_q16",
    "eval_rmsnorm_rows_from_params",
    "eval_softmax_rows_from_params",
    "eval_w4_gemm_from_params",
    "eval_w4_group_gemm_from_params",
    "eval_where_bytes",
    "get_build_dir",
    "get_tool_env",
    "get_vivado_bin",
    "io_binding_logical_channels",
    "io_binding_logical_rows",
    "io_binding_requires_prepack",
    "io_binding_storage_bytes",
    "is_w4_double_k",
    "isqrt_u64",
    "load_hw_config_from_dir",
    "load_local_env",
    "load_repo_env",
    "needs_anti_conflict_pad64",
    "pack_addr_space_cfg",
    "pack_flags_word",
    "pack_group_quant_header",
    "pack_int4_nibbles",
    "pack_norm_epilogue_records",
    "pack_quant_word",
    "pack_spatial_im2col_weights_w4_to_tiles",
    "pack_spatial_window_5b",
    "pack_topology_info",
    "pack_w4_ktile_bytes",
    "pack_weights_w4_to_tiles",
    "prepack_io_bytes",
    "quantize_input_nchw_to_nhwc",
    "quantize_input_sequence",
    "quantize_multiplier",
    "read_board_constant",
    "requantize_int32",
    "resolve_jtag_cable",
    "serialize_hw_config_manifest",
    "unpack_group_quant_header",
    "unpack_int4_nibbles",
    "unpack_w4_ktile_bytes",
    "unpack_weights_w4_from_tiles",
    "w4_ntile_weight_bytes",
})

TARGETS_FORBIDDEN_DEPENDENCY_PREFIXES = (
    "litenpu.compiler",
    "litenpu.deploy",
    "litenpu.bench",
    "litenpu.test",
    "litenpu.driver",
    "litenpu.adapters",
)

PRODUCTION_DIRS = frozenset({
    "compiler", "core", "soc", "software", "driver", "frontend", "adapters",
    "targets", "deploy", "bench", "demo",
})

TARGETS_SCAN_DIRS = frozenset({
    "compiler", "core", "soc", "software", "driver", "frontend", "adapters",
    "demo", "deploy", "bench", "test",
})

# Fixed header/API sets used in addition to dynamically discovered internal headers.
ADAPTER_FORBIDDEN_HEADERS = frozenset({
    "litenpu_hw_regs.h",
    "litenpu_cmd_builder.h",
    "litenpu_backend.h",
    "litenpu_driver.h",
    "litenpu_internal.h",
    "litenpu_linux.h",
    "litenpu_baremetal.h",
    "litenpu_runner.h",
    "litenpu_scheduler.h",
    "litenpu_session.h",
    "litenpu_types.h",
    "npu_drv.h",
    "linux_bdf.h",
    "mock_tile_exec.h",
})

POSIX_FORBIDDEN_HEADERS = frozenset({
    "unistd.h",
    "pthread.h",
    "fcntl.h",
    "sys/ioctl.h",
    "sys/mman.h",
    "sys/stat.h",
    "sys/types.h",
    "sys/time.h",
    "semaphore.h",
    "sched.h",
    "poll.h",
    "signal.h",
    "dirent.h",
    "termios.h",
})

DRIVER_COMMON_FORBIDDEN_API_RE = re.compile(
    r"(?<![.\w>])\b(?:"
    r"malloc|calloc|realloc|free|reallocarray|"
    r"printf|fprintf|sprintf|snprintf|vprintf|vfprintf|vsprintf|vsnprintf|"
    r"getenv|setenv|unsetenv|putenv|"
    r"fopen|freopen|open|close|read|write|ioctl|"
    r"pthread_[A-Za-z0-9_]+|usleep|sleep|nanosleep|clock_gettime|"
    r"mmap|munmap|dlopen|dlsym"
    r")\s*\("
)

DRIVER_COMMON_WEAK_ATTR_RE = re.compile(
    r"__attribute__\s*\(\(\s*weak\s*\)\)|\b__weak\b"
)
DRIVER_COMMON_DECL_NAME_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)\s*\(")
DRIVER_COMMON_PLATFORM_MACRO_RE = re.compile(
    r"\bLITENPU_LINK_LINUX_BACKENDS\b|\bLITENPU_PROFILE_[A-Z0-9_]+\b|\b__linux__\b"
)

ADAPTER_HEADER_BASENAMES = frozenset({
    "litenpu_ort_custom_op.h",
    "litenpu_et_backend.h",
})
BACKEND_HEADER_BASENAMES = frozenset({
    "linux_bdf.h",
    "mock_tile_exec.h",
})
KERNEL_CORE_HEADER_BASENAMES = frozenset({
    "npu_drv.h",
})
KERNEL_SHARED_COMMON_BASENAMES = frozenset({
    "litenpu_bo.c",
    "litenpu_bo.h",
    "litenpu_reloc_binding.c",
    "litenpu_reloc_binding.h",
    "litenpu_scheduler.c",
    "litenpu_scheduler.h",
    "litenpu_scheduler_wait.c",
})
# Explicit kernel-shared subset (P7.S2): `driver/sources.mk`
# `LITENPU_DRIVER_KERNEL_SHARED_SRCS` / `..._HDRS` are checked against these lists
# (no wildcards/prefix expansion), and kernel core/bus direct project includes must
# be in the explicit direct-header allowlist below. Other common/backend headers
# (including `litenpu_internal.h` for kernel core/bus, scheduler private headers,
# runner/session/context/exec core/model headers) are forbidden.
KERNEL_SHARED_ALLOWED_SOURCES = frozenset({
    "litenpu_bo.c",
    "litenpu_reloc_binding.c",
    "litenpu_scheduler.c",
    "litenpu_scheduler_wait.c",
})
KERNEL_SHARED_ALLOWED_COMMON_HEADERS = frozenset({
    "litenpu_internal.h",
})
KERNEL_SHARED_ALLOWED_INTERNAL_HEADERS = frozenset({
    "litenpu_backend.h",
    "litenpu_bo.h",
    "litenpu_capability_gen.h",
    "litenpu_cmd_builder.h",
    "litenpu_driver.h",
    "litenpu_hw_desc_contract_gen.h",
    "litenpu_hw_regs.h",
    "litenpu_package.h",
    "litenpu_plan.h",
    "litenpu_plan_contract_gen.h",
    "litenpu_plan_loader.h",
    "litenpu_pool.h",
    "litenpu_pool_impl.h",
    "litenpu_reloc.h",
    "litenpu_reloc_binding.h",
    "litenpu_runtime_config.h",
    "litenpu_scheduler.h",
    "litenpu_scheduler_internal.h",
    "litenpu_types.h",
})
KERNEL_SHARED_ALLOWED_DIRECT_HEADERS = frozenset({
    "npu_drv.h",
    "uapi/litenpu.h",
    "litenpu_types.h",
    "litenpu_driver.h",
    "litenpu_hw_regs.h",
    "litenpu_reloc_binding.h",
    "litenpu_scheduler.h",
    "litenpu_bo.h",
    "litenpu_hw_desc_contract_gen.h",
    "litenpu_plan_contract_gen.h",
    "litenpu_capability_gen.h",
})
KERNEL_SHARED_ALLOWED_BUS_DIRECT_HEADERS = frozenset({
    "npu_drv.h",
})
KERNEL_CORE_FORBIDDEN_COMMON_BASENAMES = frozenset({
    "litenpu_internal.h",
    "litenpu_scheduler_internal.h",
    "litenpu_runner.h",
    "litenpu_runner.c",
    "litenpu_runner_rows.c",
    "litenpu_runner_io.c",
    "litenpu_runner_templates.c",
    "litenpu_runner_kg.c",
    "litenpu_runner_async.c",
    "litenpu_runner_internal.h",
    "litenpu_runner_private.h",
    "litenpu_session.h",
    "litenpu_session.c",
    "litenpu_exec_core.h",
    "litenpu_exec_core.c",
    "litenpu_model.c",
    "litenpu_model_internal.h",
    "litenpu_exec_io.c",
    "litenpu_exec_shape_cache.c",
    "litenpu_exec_async.c",
    "litenpu_exec_error.c",
    "litenpu_exec_core_internal.h",
    "litenpu_exec_core_private.h",
    "litenpu_exec_io_internal.h",
    "litenpu_exec_shape_cache_internal.h",
    "litenpu_exec_async_internal.h",
    "litenpu_exec_error_internal.h",
    "litenpu_plan_validator_plan.c",
    "litenpu_plan_validator_reloc.c",
    "litenpu_plan_validator_payload.c",
    "litenpu_plan_validator_hardening.c",
    "litenpu_plan_validator_internal.h",
    "litenpu_cpu_fallback.c",
    "litenpu_cmd_builder.c",
    "litenpu_cmd_builder.h",
    "litenpu_diag_core.c",
    "litenpu_backend.h",
    "litenpu_linux.h",
    "litenpu_baremetal.h",
    "litenpu_ort_custom_op.h",
    "litenpu_et_backend.h",
})
KERNEL_CORE_FORBIDDEN_COMMON_PREFIXES = (
    "litenpu_exec_",
    "litenpu_model_",
    "litenpu_model.",
    "litenpu_runner_",
    "litenpu_plan_validator_",
)

KERNEL_BUS_FORBIDDEN_COMMON_BASENAMES = frozenset({
    "litenpu_internal.h",
    "litenpu_scheduler_internal.h",
    "litenpu_runner.c",
    "litenpu_runner.h",
    "litenpu_runner_rows.c",
    "litenpu_runner_io.c",
    "litenpu_runner_templates.c",
    "litenpu_runner_kg.c",
    "litenpu_runner_async.c",
    "litenpu_runner_internal.h",
    "litenpu_runner_private.h",
    "litenpu_session.c",
    "litenpu_session.h",
    "litenpu_exec_core.c",
    "litenpu_exec_core.h",
    "litenpu_model.c",
    "litenpu_model_internal.h",
    "litenpu_exec_io.c",
    "litenpu_exec_shape_cache.c",
    "litenpu_exec_async.c",
    "litenpu_exec_error.c",
    "litenpu_exec_core_internal.h",
    "litenpu_exec_core_private.h",
    "litenpu_exec_io_internal.h",
    "litenpu_exec_shape_cache_internal.h",
    "litenpu_exec_async_internal.h",
    "litenpu_exec_error_internal.h",
    "litenpu_plan_validator_plan.c",
    "litenpu_plan_validator_reloc.c",
    "litenpu_plan_validator_payload.c",
    "litenpu_plan_validator_hardening.c",
    "litenpu_plan_validator_internal.h",
    "litenpu_cpu_fallback.c",
    "litenpu_cmd_builder.c",
    "litenpu_cmd_builder.h",
    "litenpu_diag_core.c",
    "litenpu_backend.h",
    "litenpu_linux.h",
    "litenpu_baremetal.h",
    "litenpu_ort_custom_op.h",
    "litenpu_et_backend.h",
})
KERNEL_BUS_FORBIDDEN_COMMON_PREFIXES = (
    "litenpu_exec_",
    "litenpu_model_",
    "litenpu_model.",
    "litenpu_runner_",
    "litenpu_plan_validator_",
)

_LEGACY_LXSL_REF_RE = re.compile(
    r"software/src|"
    r"software/include/litenpu_(?:runtime|scheduler)\.h|"
    r"[A-Za-z0-9_]*(?:lxsl|scheduler_fw)[A-Za-z0-9_]*|"
    r"\bc_sw(?:_[A-Za-z0-9_]+)?\b|"
    r"\bmigen_sim(?:_[A-Za-z0-9_]+)?\b|"
    r"\bxsim(?:_[A-Za-z0-9_]+)?\b|"
    r"(?-i:\b(?:VivadoXSim|XSim)[A-Za-z0-9_]*\b)|"
    r"(?-i:\bXSIM_[A-Za-z0-9_]*\b)|"
    r"\bHostCSW[A-Za-z0-9_]*\b|"
    r"\bLITENPU_SERIAL(?:_[A-Za-z0-9_]+)?\b|"
    r"\bLITENPU_JOB_ABI_VERSION\b|"
    r"\bLITENPU_JOB_MAGIC\b|"
    r"\bLITENPU_JOB_FLAG(?:_[A-Za-z0-9_]+)?\b|"
    r"\bLITENPU_JOB_(?:FREE|WRITING|PENDING|RUNNING|DONE|ERROR|CANCELLED)\b|"
    r"\blitenpu_job_(?:table|desc|state)_t\b|"
    r"\bparse_scheduler_serial_log\b|"
    r"\bJobTableHeader\b|\bJobDesc\b|\bJobState\b|\bJobFlags\b|"
    r"\bSerialCmd\b|\bSchedDebugLevel\b|"
    r"\bLITENPU_SCHED_DEBUG(?:_[A-Za-z0-9_]+)?\b|"
    r"\bsched_debug\b|"
    r"\blitenpu_hal_sw_[A-Za-z0-9_]+\b|"
    r"\blitenpu_hal_sw\.[ch]\b|"
    r"\blitenpu_hal_sw\b|"
    r"\blitenpu_hal_litex\.[ch]\b|"
    r"\blitenpu_hal_litex\b|"
    r"\blitenpu_hal_sched_[A-Za-z0-9_]+\b|"
    r"\blitenpu_hal_read_cycles32\b|"
    r"\bLITENPU_BAKED_(?:CACHE_SLOTS|MAX_SEGMENTS)\b|"
    r"\b(?:pack|unpack)_job_table\b|"
    r"\b(?:build_scheduler_firmware|get_firmware_dir|get_src_dir|"
    r"get_host_sources|get_litex_sources|wait_scheduler_ready)\b|"
    r"\b(?:LITENPU_SOURCE_)?SERIAL_UART\b",
    re.IGNORECASE,
)
_LEGACY_URI_ALIAS_RE = re.compile(
    r"(?<![A-Za-z0-9_])((?:npu_dev|soc|litex)://)",
    re.IGNORECASE,
)
_LEGACY_SCAN_PREFIXES = (
    "compiler/", "core/", "soc/", "software/", "driver/", "frontend/",
    "adapters/", "targets/", "deploy/", "bench/", "demo/", "tools/",
    "firmware/",
)
_LEGACY_SCAN_ROOT_FILES = frozenset({
    "common.py", "setup.py", "__init__.py", "pyproject.toml",
    "AGENTS.md", "README.md",
})
# User-facing test README is scanned while the rest of test/ stays outside the legacy scan.
_LEGACY_SCAN_MARKDOWN_FILES = frozenset({"test/README.md"})
_LEGACY_SCAN_EXCLUDED_PREFIXES = (
    "test/",
    "doc/",
    "docs/",
    "build/",
)
_LEGACY_SCAN_SUFFIXES = frozenset({
    ".py", ".c", ".h", ".cpp", ".cc", ".cxx", ".hpp", ".sh", ".mk", ".ld",
    ".toml", ".json", ".yaml", ".yml", ".md",
})
_REMOVED_LEGACY_PATH_PREFIXES = (
    "firmware/legacy_lxsl/",
    "software/src/",
    "test/baremetal_lxsl/",
    "test/profiling/families/",
    "test/pkg_compiler/",
)
_REMOVED_LEGACY_PATH_FILES = frozenset({
    "deploy/legacy_lxsl.py",
    "software/include/litenpu_runtime.h",
    "software/include/litenpu_scheduler.h",
    "driver/backends/backend_linux_uio.c",
    "driver/backends/backend_pcie.c",
    "test/c_fixtures/embedded_model_smoke.c",
    "test/c_fixtures/pkg_header_check.c",
    "test/test_runtime_u6.py",
    "test/profiling/c_sw.py",
    "test/profiling/driver_probe.c",
    "test/profiling/driver_probe.py",
    "test/profiling/findings.py",
    "test/profiling/pipeline.py",
    "test/profiling/profile_model.py",
    "test/profiling/report.py",
    "test/test_v4_phase1c_causal_softmax.py",
    "test/test_v4_phase1d1_zynq_axi_xsim.py",
})

KERNEL_BUS_FORBIDDEN_HEADERS = frozenset({
    "litenpu_backend.h",
    "litenpu_linux.h",
    "litenpu_baremetal.h",
    "litenpu_internal.h",
    "litenpu_driver.h",
    "litenpu_session.h",
    "litenpu_runner.h",
    "litenpu_scheduler_internal.h",
    "litenpu_cmd_builder.h",
    "litenpu_ort_custom_op.h",
    "litenpu_et_backend.h",
})

CORE_RTL_FORBIDDEN_RE = re.compile(
    r"(?i)(?:\bonnx\b|\.onnx\b|onnxruntime|onnx_models|\bpkg\.bin\b|model_path|\bmodels/)"
)

# Absolute filesystem path guard. Matches any slash-prefixed POSIX absolute path with at
# least two path components rather than a fixed directory blacklist. Tokens after shell/
# Make variable expansions (`$(...)`, `${...}`), regex/Wildcard operators, URLs, or
# C/markdown punctuation are excluded to avoid relative-path false positives. This
# checker's own guard pattern never embeds a literal absolute path.
_ABS_PATH_RE = re.compile(
    r"(?<![\w.:/\\<>()\[\]{}*%+!?@~])"
    r"(?<!\w`)"
    r"/(?:[A-Za-z0-9._+@%~*-]+/)+"
    r"[A-Za-z0-9._+@%~*-]+/?"
)
# Explicit benign non-filesystem allowlist (POSIX null device only; keep minimal).
_BENIGN_ABSOLUTE_TOKENS = frozenset({"/" + "dev" + "/" + "null"})

_INCLUDE_RE = re.compile(r"^\s*#\s*include\s*[<\"]([^>\"]+)[>\"]")
_SHEBANG_ENV_TOKEN = "/" + "usr" + "/" + "bin" + "/" + "env"
_SHEBANG_ENV_MARK = "#!" + _SHEBANG_ENV_TOKEN

# Default source basenames allow source-list detection even in synthetic trees.
_KNOWN_COMMON_SRC = frozenset({
    "litenpu_bo.c",
    "litenpu_cmd_builder.c",
    "litenpu_cpu_fallback.c",
    "litenpu_diag_core.c",
    "litenpu_exec_core.c",
    "litenpu_exec_io.c",
    "litenpu_exec_shape_cache.c",
    "litenpu_exec_async.c",
    "litenpu_exec_error.c",
    "litenpu_model.c",
    "litenpu_runner.c",
    "litenpu_runner_rows.c",
    "litenpu_runner_io.c",
    "litenpu_runner_templates.c",
    "litenpu_runner_kg.c",
    "litenpu_runner_async.c",
    "litenpu_reloc_binding.c",
    "litenpu_scheduler.c",
    "litenpu_session.c",
    "litenpu_plan_validator.c",
    "litenpu_plan_validator_plan.c",
    "litenpu_plan_validator_reloc.c",
    "litenpu_plan_validator_payload.c",
    "litenpu_plan_validator_hardening.c",
})
_KNOWN_BACKEND_SRC = frozenset({
    "backend_baremetal.c",
    "backend_linux_uio.c",
    "backend_mock.c",
    "backend_npu_dev.c",
    "backend_pcie.c",
    "linux_backends_init.c",
    "linux_file_io.c",
    "linux_platform.c",
    "mock_tile_exec.c",
})
_SOURCE_EXTENSIONS = frozenset({
    ".py", ".c", ".h", ".cpp", ".cc", ".cxx", ".hpp", ".sh", ".mk",
    ".md", ".json", ".txt", ".ld", ".toml", ".yaml", ".yml", ".S",
})
_TEXT_NAMES = frozenset({"Makefile", "setup.py", "pyproject.toml"})
_EXCLUDED_DIRS = frozenset({".git", "build", "__pycache__", ".Xil", "litenpu.egg-info"})
_EXCLUDED_REL_PREFIXES = ("test/stage/",)
_SOURCE_LIST_SKIP_PREFIXES = ("test/stage/", "doc/", "docs/")


# Ownership Manifest & Stage Policy (P5.S2+ / P6.S1+) -------------------------------------------------
# Single source of truth for production C ownership groups, private structs, pointer edges,
# header matrix, and include-direction rules. Consumed by `tools/check_layers.py`,
# `tools/ownership_metrics.py`, and the ownership guard tests (never duplicated there).
# P6.S1 splits the runner owner group into `litenpu_runner*.c` modules behind the
# declaration-only `litenpu_runner_internal.h` (shared with existing core callers) and
# owner-only private layout header `litenpu_runner_private.h`.

OWNERSHIP_SHARED_HEADERS = frozenset({
    "litenpu_types.h",
    "litenpu_internal.h",
    "litenpu_plan.h",
    "litenpu_reloc.h",
    "litenpu_runtime.h",
    "litenpu_reloc_binding.h",
    "litenpu_plan_loader.h",
    "litenpu_plan_loader_internal.h",
    "litenpu_plan_contract_gen.h",
    "litenpu_hw_desc_contract_gen.h",
    "litenpu_capability_gen.h",
    "litenpu_op_registry_gen.h",
    "litenpu_contract_gen.h",
})

CORE_OWNER_FILES = (
    "driver/common/litenpu_exec_core.c",
    "driver/common/litenpu_exec_io.c",
    "driver/common/litenpu_exec_shape_cache.c",
    "driver/common/litenpu_exec_async.c",
    "driver/common/litenpu_exec_error.c",
)

# Runner split modules (P6.S1): all owned by the single `runner` owner group. The
# private layout header is owner-only; the declaration-only shared helper header is
# additionally included by the existing core owners that call `ltr_runner_*` helpers.
RUNNER_OWNER_FILES = (
    "driver/common/litenpu_runner.c",
    "driver/common/litenpu_runner_io.c",
    "driver/common/litenpu_runner_templates.c",
    "driver/common/litenpu_runner_kg.c",
    "driver/common/litenpu_runner_async.c",
    "driver/common/litenpu_runner_rows.c",
)
RUNNER_PRIVATE_HEADER = "driver/include/internal/litenpu_runner_private.h"
RUNNER_INTERNAL_HEADER = "driver/include/internal/litenpu_runner_internal.h"
RUNNER_INTERNAL_HEADER_CORE_CALLERS = (
    "driver/common/litenpu_exec_core.c",
    "driver/common/litenpu_exec_io.c",
    "driver/common/litenpu_exec_async.c",
)

CORE_SUBMODULE_INTERNAL_HEADERS = {
    "litenpu_exec_io_internal.h": "driver/common/litenpu_exec_io.c",
    "litenpu_exec_shape_cache_internal.h": "driver/common/litenpu_exec_shape_cache.c",
    "litenpu_exec_async_internal.h": "driver/common/litenpu_exec_async.c",
    "litenpu_exec_error_internal.h": "driver/common/litenpu_exec_error.c",
}

# Runtime caller-allocated contract (P6.S2 / H1): the complete struct definitions stay in
# the shared internal `litenpu_runtime.h` (stack/static allocation and the public
# `litenpu_rt_workspace_cfg_t.sync_state` pointer API are unchanged), the runtime owner
# exposes narrow read-only accessors/mutators, and production non-owners are guarded by
# module-level type binding + the runtime owner-group field rule.
RUNTIME_CALLER_ALLOCATED_HEADER = "driver/include/internal/litenpu_runtime.h"
RUNTIME_CALLER_ALLOCATED_IMPL = "driver/common/litenpu_runtime.c"
RUNTIME_CALLER_ALLOCATED_STRUCTS = (
    "litenpu_rt_sync_state_t",
    "litenpu_rt_model_t",
    "litenpu_rt_workspace_t",
)
RUNTIME_CALLER_ALLOCATED_REQUIRED_ACCESSORS = {
    "model": (
        "litenpu_rt_model_get_diag",
        "litenpu_rt_model_get_loaded",
        "litenpu_rt_model_get_header",
        "litenpu_rt_model_num_inputs",
        "litenpu_rt_model_num_outputs",
        "litenpu_rt_model_get_input_info",
        "litenpu_rt_model_get_output_info",
        "litenpu_rt_model_get_info",
        "litenpu_rt_model_slot_count",
        "litenpu_rt_model_get_slot",
        "litenpu_rt_model_is_initialized",
        "litenpu_rt_model_get_device",
        "litenpu_rt_model_get_constants_meta",
        "litenpu_rt_model_get_pkg_blob",
        "litenpu_rt_model_get_pkg_bytes",
        "litenpu_rt_model_get_caps",
        "litenpu_rt_model_get_core_id",
        "litenpu_rt_model_get_preferred_core",
        "litenpu_rt_model_get_inputs",
        "litenpu_rt_model_get_outputs",
        "litenpu_rt_model_get_onchip_required_bytes",
        "litenpu_rt_model_get_model_bo_required_bytes",
        "litenpu_rt_model_get_load_available_bytes",
        "litenpu_rt_model_get_shared_templates",
        "litenpu_rt_model_get_shared_templates_bytes",
        "litenpu_rt_model_get_shared_templates_pool_slot",
        "litenpu_rt_model_get_shared_templates_state",
        "litenpu_rt_model_get_plan_cache",
        "litenpu_rt_model_get_plan_cache_pool_slot",
        "litenpu_rt_model_get_plan_cache_heap_allocated",
        "litenpu_rt_model_set_plan_cache",
    ),
    "workspace": (
        "litenpu_rt_workspace_state",
        "litenpu_rt_workspace_required_bytes",
        "litenpu_rt_workspace_get_diag",
        "litenpu_rt_workspace_get_slot",
        "litenpu_rt_workspace_mutation_generation",
        "litenpu_rt_workspace_sync_state",
        "litenpu_rt_workspace_sync_state_const",
        "litenpu_rt_workspace_sync_bind_version",
        "litenpu_rt_workspace_is_initialized",
        "litenpu_rt_workspace_get_lifecycle_state",
        "litenpu_rt_workspace_get_device",
        "litenpu_rt_workspace_get_model",
        "litenpu_rt_workspace_get_preferred_core",
        "litenpu_rt_workspace_get_core_id",
        "litenpu_rt_workspace_get_caps",
        "litenpu_rt_workspace_get_slot_count",
        "litenpu_rt_workspace_get_available_bytes",
        "litenpu_rt_workspace_get_onchip_required_bytes",
        "litenpu_rt_workspace_get_onchip_available_bytes",
        "litenpu_rt_workspace_get_device_required_bytes",
        "litenpu_rt_workspace_get_onchip_reserved_bytes",
        "litenpu_rt_workspace_get_onchip_remaining_bytes",
        "litenpu_rt_workspace_get_onchip_fallback_bytes",
        "litenpu_rt_workspace_get_onchip_fallback_slot_bytes",
        "litenpu_rt_workspace_get_onchip_fallback_mask",
        "litenpu_rt_workspace_get_onchip_ddr_fallback",
        "litenpu_rt_workspace_get_onchip_extra_skipped",
        "litenpu_rt_workspace_get_allow_onchip_ddr_fallback",
        "litenpu_rt_workspace_get_onchip_extra_bo",
        "litenpu_rt_workspace_get_onchip_extra_generation",
        "litenpu_rt_workspace_get_scratch",
        "litenpu_rt_workspace_get_scratch_bytes",
        "litenpu_rt_workspace_get_scratch_required_bytes",
        "litenpu_rt_workspace_get_scratch_heap_allocated",
        "litenpu_rt_workspace_get_bo_epoch_seen",
        "litenpu_rt_workspace_get_bo_epoch_valid",
        "litenpu_rt_workspace_get_onchip_owner_id",
        "litenpu_rt_workspace_get_onchip_owner_epoch",
    ),
    "sync_state": (
        "litenpu_rt_sync_state_bind_version",
        "litenpu_rt_sync_state_mutation_generation",
        "litenpu_rt_sync_state_cache_bind_version",
        "litenpu_rt_sync_state_range_used",
        "litenpu_rt_sync_state_bind_slot_count",
        "litenpu_rt_sync_state_bind_valid",
        "litenpu_rt_sync_state_bind_epoch_seen",
        "litenpu_rt_sync_state_bind_epoch_valid",
        "litenpu_rt_sync_state_slot_bo",
        "litenpu_rt_sync_state_slot_generation",
        "litenpu_rt_sync_state_cache_entries_const",
        "litenpu_rt_sync_state_ranges_const",
        "litenpu_rt_sync_state_cache_prepare",
        "litenpu_rt_sync_state_cache_reserve",
        "litenpu_rt_sync_state_cache_entry_store",
        "litenpu_rt_sync_state_cache_entry_invalidate",
        "litenpu_rt_sync_state_range_store",
        "litenpu_rt_sync_state_set_range_used",
        "litenpu_rt_sync_state_set_bind_valid",
    ),
}
# Accessor-returned private handles: explicit lightweight call-expression type edges for the
# module-level field binder (no guessing of arbitrary function return types).
RUNTIME_FUNCTION_RETURN_TYPES = {
    "litenpu_rt_workspace_get_model": "litenpu_rt_model_t",
    "litenpu_rt_workspace_sync_state": "litenpu_rt_sync_state_t",
    "litenpu_rt_workspace_sync_state_const": "litenpu_rt_sync_state_t",
    "litenpu_model_get_rt_model": "litenpu_rt_model_t",
}

# P7.S3 kernel batch/fence/graph-handle single-owner boundary. The runner kg cache owns
# graph handles; core/entry/session/executor never carry prepared-graph pointers or
# dereference kernel graph handles; session/executor never touch kernel backend ops
# directly (they go through scheduler/runner thin APIs); graph-handle cache state and
# lifecycle helpers have one owner only.
P7S3_KERNEL_GRAPH_BOUNDARY_ACTIVATION = "P7.S3"
P7S3_PREPARED_GRAPH_TOKENS = (
    "prepared_graph",
    "prepared_bindings",
    "kernel_graph_handle",
)
P7S3_PREPARED_GRAPH_SCAN_GROUPS = (
    "entry",
    "core",
    "exec_io",
    "exec_shape_cache",
    "exec_async",
    "exec_error",
    "executor",
)
P7S3_PREPARED_GRAPH_SCAN_HEADERS = (
    "driver/include/internal/litenpu_exec_core.h",
    "driver/include/internal/litenpu_exec_core_internal.h",
    "driver/include/internal/litenpu_exec_core_private.h",
    "driver/include/internal/litenpu_executor.h",
)
P7S3_KOPS_SCAN_FILES = (
    "driver/common/litenpu_session.c",
    "driver/common/litenpu_executor.c",
)
P7S3_KOPS_FORBIDDEN_TOKENS = (
    "litenpu_kernel_backend_ops_t",
    "litenpu_get_kernel_backend_ops",
    "kops",
    "submit_batch_ext",
    "wait_fence_ext",
    "submit_graph_ext",
    "graph_create",
    "graph_destroy",
)
P7S3_GRAPH_CACHE_TOKENS = (
    "litenpu_kernel_graph_entry_t",
    "litenpu_kernel_graph_key_t",
    "kg_cache",
)
P7S3_RUNNER_GRAPH_HEADERS = frozenset({
    "driver/include/internal/litenpu_runner.h",
    "driver/include/internal/litenpu_runner_internal.h",
    "driver/include/internal/litenpu_runner_private.h",
})
P7S3_GRAPH_CACHE_OWNER_FILES = frozenset(RUNNER_OWNER_FILES) | P7S3_RUNNER_GRAPH_HEADERS
P7S3_GRAPH_HANDLE_FIELD_FILES = frozenset({
    "driver/common/litenpu_cmd_builder.c",
    "driver/include/internal/litenpu_cmd_builder.h",
    "driver/common/litenpu_scheduler.c",
    "driver/common/litenpu_scheduler_wait.c",
    "driver/include/internal/litenpu_scheduler.h",
    *RUNNER_OWNER_FILES,
    *P7S3_RUNNER_GRAPH_HEADERS,
})
P7S3_SCHED_GRAPH_HANDLE_FUNCTIONS = (
    "litenpu_sched_ensure_kernel_graph",
    "litenpu_sched_kernel_graph_release",
    "litenpu_sched_kernel_graph_release_handle",
)
P7S3_SCHED_GRAPH_HANDLE_CALL_FILES = frozenset({
    "driver/common/litenpu_scheduler.c",
    "driver/common/litenpu_scheduler_wait.c",
    *RUNNER_OWNER_FILES,
})
P7S3_RUNNER_GRAPH_FUNCTION_PREFIX = "litenpu_runner_kernel_graph_"

# Runtime probe guard (P6.S3): test/profiling Python probes embed C harness source in
# string literals. They must use the narrow runtime accessors/mutators rather than direct
# private field access on `litenpu_rt_model_t`/`litenpu_rt_workspace_t`/
# `litenpu_rt_sync_state_t` (full-type stack/static declarations and the
# `litenpu_rt_workspace_cfg_t::sync_state` pointer API remain allowed). The guard's own
# synthetic fixture suite is exempt because its negative strings intentionally contain
# direct field accesses.
RUNTIME_PROBE_GUARD_ACTIVATION = "P6.S3"
RUNTIME_PROBE_GUARD_SCAN_GLOBS = ("test/test_*.py", "test/profiling/**/*.py")
RUNTIME_PROBE_GUARD_EXEMPT_FILES = frozenset({"test/test_ownership_rules.py"})

VALIDATOR_OWNER_FILES = (
    "driver/common/litenpu_plan_validator.c",
    "driver/common/litenpu_plan_validator_plan.c",
    "driver/common/litenpu_plan_validator_reloc.c",
    "driver/common/litenpu_plan_validator_payload.c",
    "driver/common/litenpu_plan_validator_hardening.c",
)
VALIDATOR_OWNER_GROUPS = {
    "driver/common/litenpu_plan_validator.c": "validator_main",
    "driver/common/litenpu_plan_validator_plan.c": "validator_plan",
    "driver/common/litenpu_plan_validator_reloc.c": "validator_reloc",
    "driver/common/litenpu_plan_validator_payload.c": "validator_payload",
    "driver/common/litenpu_plan_validator_hardening.c": "validator_hardening",
}
VALIDATOR_PRIVATE_HEADER = (
    "driver/include/internal/litenpu_plan_validator_internal.h"
)
VALIDATOR_OWNER_PREFIX = "driver/common/litenpu_plan_validator"
VALIDATOR_SUBMODULE_OWNERSHIP_ACTIVATION = "P8.S4"
VALIDATOR_NARROW_APIS = (
    "lp_pv_owner_step_for_template",
    "lp_pv_validate_access_conflicts_raw",
    "lp_pv_validate_constants_payload",
    "lp_pv_validate_load_hardening",
    "lp_pv_validate_name_ref",
    "lp_pv_validate_relocs_raw",
    "lp_pv_validate_source_op",
    "lp_pv_validate_tile_loop_raw",
    "lp_pv_validate_waits_raw",
)

OWNERSHIP_STAGE_ORDER = (
    "P5.S2", "P5.S3", "P5.S4", "P5",
    "P6.S1", "P6.S2", "P6.S3", "P6.S4", "P6",
    "P7.S1", "P7.S2", "P7.S3", "P7",
    "P8.S1", "P8.S2", "P8.S3", "P8.S4", "P8.S5", "P8.S6", "P8.S7", "P8.S8", "P8.S9", "P8",
    "P10.S1", "P10.S2", "P10",
)
# Current ownership stage enforced by repository-wide `check_layers.py` scans
# (monotonically advances with each ownership stage; P8.S4 activates validator
# submodule ownership/private-header/include rules and the validator metric;
# P8.S8 activates the operator-metadata manual-mirror guard).
CHECK_LAYERS_OWNERSHIP_STAGE = "P8.S8"

# Stage at which each owner group's private fields become threshold-enforced.  Prior to the
# activation stage, non-owner accesses are reported only as informational `pending_legacy`
# by `ownership_metrics.py` (never a threshold waiver and never a baseline exception).
OWNERSHIP_GROUP_ACTIVATION = {
    "entry": "P5.S2",
    "core": "P5.S2",
    "exec_io": "P5.S2",
    "exec_shape_cache": "P5.S2",
    "exec_async": "P5.S2",
    "exec_error": "P5.S2",
    "model_api": "P5.S2",
    "runner": "P6.S2",
    "runtime": "P6.S2",
    "scheduler": "P7.S2",
    "executor": "P6.S2",
    "liveness": "P6.S2",
    "layout": "P6.S2",
    "plan_cache": "P6.S2",
    "bo": "P6.S2",
    "backend": "P6.S2",
    "kernel_core": "P7.S2",
    "kernel_bus": "P7.S2",
    "reloc_binding": "P7.S1",
    "validator_main": "P8.S4",
    "validator_plan": "P8.S4",
    "validator_reloc": "P8.S4",
    "validator_payload": "P8.S4",
    "validator_hardening": "P8.S4",
    "cmd_builder": "P6.S2",
    "cpu_fallback": "P6.S2",
    "diag_core": "P6.S2",
    "diag_tool": "P6.S2",
}

SESSION_SHELL_ALLOWED_FILES = frozenset({
    "driver/common/litenpu_session.c",
    "driver/include/internal/litenpu_session.h",
})
SESSION_SHELL_SOURCES = frozenset({
    *SESSION_SHELL_ALLOWED_FILES,
    "driver/common/litenpu_context.c",
    "driver/include/internal/litenpu_context.h",
})
SESSION_SHELL_FIELD_ALLOWLIST = frozenset({"core", "owns_heap_struct", "static_slot"})
SESSION_SHELL_MAX_SESSION_LINES = 150
SESSION_SHELL_STRUCTS = {
    "litenpu_session": {
        "typedef": "litenpu_session_t",
        "header": "driver/include/internal/litenpu_session.h",
        "fields": ("core", "owns_heap_struct", "static_slot"),
        "owner_group": "entry",
    },
    "litenpu_context": {
        "typedef": "litenpu_context_t",
        "header": "driver/include/internal/litenpu_context.h",
        "fields": ("core", "owns_heap_struct", "static_slot"),
        "owner_group": "entry",
    },
}
_CONTEXT_BOUND_IO_BATCH_FIELDS = frozenset({
    "in_views", "out_views", "in_bound", "out_bound", "in_bound_count",
    "out_bound_count", "static_in_views", "static_out_views",
    "static_in_bound", "static_out_bound", "batch_items", "batch_items_cap",
    "ctx_batch_items", "ctx_batch_items_cap", "ctx_io",
})

# Single per-core error/diag owner contract (P5.S4; rule registered at P5.S4).
SINGLE_ERROR_DIAG_OWNER_ACTIVATION = "P5.S4"
SINGLE_ERROR_DIAG_OWNER_SCAN_GLOBS = (
    "driver/common/**/*.c",
    "driver/include/internal/**/*.h",
)
SINGLE_ERROR_DIAG_OWNER_ERROR_HEADER = (
    "driver/include/internal/litenpu_exec_error_internal.h"
)
SINGLE_ERROR_DIAG_OWNER_ERROR_STRUCT = "litenpu_exec_error_state"
SINGLE_ERROR_DIAG_OWNER_PUBLIC_DIAG_TYPE = "litenpu_load_diag_t"
SINGLE_ERROR_DIAG_OWNER_INTERNAL_DIAG_TYPE = "lp_load_diag_t"
SINGLE_ERROR_DIAG_OWNER_RUNTIME_HEADER = (
    "driver/include/internal/litenpu_runtime.h"
)
SINGLE_ERROR_DIAG_OWNER_RUNTIME_DIAG_FIELDS = (
    ("litenpu_rt_model", "load_diag"),
    ("litenpu_rt_workspace", "diag"),
)
SINGLE_ERROR_DIAG_OWNER_CONVERSION_FILE = "driver/common/litenpu_exec_error.c"
SINGLE_ERROR_DIAG_OWNER_LAST_ERROR_COUNT = 1
SINGLE_ERROR_DIAG_OWNER_CONVERSION_HELPER_COUNT = 1
CALL_CHAIN_HOP_BASELINE = 3

OWNERSHIP_MANIFEST = {
    "schema_version": 1,
    "owner_groups": {
        "entry": frozenset({
            "driver/common/litenpu_context.c",
            "driver/common/litenpu_session.c",
        }),
        "core": frozenset({"driver/common/litenpu_exec_core.c"}),
        "exec_io": frozenset({"driver/common/litenpu_exec_io.c"}),
        "exec_shape_cache": frozenset({"driver/common/litenpu_exec_shape_cache.c"}),
        "exec_async": frozenset({"driver/common/litenpu_exec_async.c"}),
        "exec_error": frozenset({"driver/common/litenpu_exec_error.c"}),
        "model_api": frozenset({"driver/common/litenpu_model.c"}),
        "runner": frozenset(RUNNER_OWNER_FILES),
        "runtime": frozenset({
            "driver/common/litenpu_runtime.c",
            "driver/common/litenpu_runtime_diag.c",
        }),
        "scheduler": frozenset({
            "driver/common/litenpu_scheduler.c",
            "driver/common/litenpu_scheduler_wait.c",
        }),
        "executor": frozenset({"driver/common/litenpu_executor.c"}),
        "liveness": frozenset({"driver/common/litenpu_liveness.c"}),
        "layout": frozenset({
            "driver/common/litenpu_layout.c",
            "driver/common/litenpu_layout_f32.c",
            "driver/common/litenpu_layout_runtime.c",
            "driver/common/litenpu_layout_view.c",
            "driver/common/litenpu_range_sync.c",
        }),
        "plan_cache": frozenset({
            "driver/common/litenpu_plan_cache.c",
            "driver/common/litenpu_plan_decode.c",
            "driver/common/litenpu_plan_loader.c",
        }),
        "validator_main": frozenset({
            "driver/common/litenpu_plan_validator.c",
        }),
        "validator_plan": frozenset({
            "driver/common/litenpu_plan_validator_plan.c",
        }),
        "validator_reloc": frozenset({
            "driver/common/litenpu_plan_validator_reloc.c",
        }),
        "validator_payload": frozenset({
            "driver/common/litenpu_plan_validator_payload.c",
        }),
        "validator_hardening": frozenset({
            "driver/common/litenpu_plan_validator_hardening.c",
        }),
        "bo": frozenset({
            "driver/common/litenpu_bo.c",
            "driver/common/litenpu_pool.c",
        }),
        "backend": frozenset({
            "driver/backends/backend_baremetal.c",
            "driver/backends/backend_mock.c",
            "driver/backends/backend_npu_dev.c",
            "driver/backends/linux_backends_init.c",
            "driver/backends/linux_file_io.c",
            "driver/backends/linux_platform.c",
            "driver/backends/mock_tile_exec.c",
        }),
        "kernel_core": frozenset({
            "driver/kernel/core/npu_graph.c",
            "driver/kernel/core/npu_main.c",
            "driver/kernel/core/npu_mem.c",
            "driver/kernel/core/npu_ops.c",
            "driver/kernel/core/npu_queue.c",
        }),
        "kernel_bus": frozenset({
            "driver/kernel/bus/npu_pci.c",
            "driver/kernel/bus/npu_platform.c",
        }),
        "reloc_binding": frozenset({
            "driver/common/litenpu_reloc_binding.c",
        }),
        "cmd_builder": frozenset({
            "driver/common/litenpu_cmd_builder.c",
        }),
        "cpu_fallback": frozenset({
            "driver/common/litenpu_cpu_fallback.c",
            "driver/common/litenpu_cpu_fallback_ops.c",
            "driver/common/litenpu_cpu_step.c",
            "driver/common/litenpu_cpu_step_helpers.c",
        }),
        "diag_core": frozenset({
            "driver/common/litenpu_diag_core.c",
        }),
        "diag_tool": frozenset({
            "driver/tools/litenpu_diag.c",
        }),
    },
    "group_activation": OWNERSHIP_GROUP_ACTIVATION,
    "reloc_binding_helper": {
        "activation": "P7.S1",
        "owner_group": "reloc_binding",
        "implementation": "driver/common/litenpu_reloc_binding.c",
        "header": "driver/include/internal/litenpu_reloc_binding.h",
        "kernel_shared": True,
    },
    "kernel_shared": {
        "activation": "P7.S2",
        "owner_groups": ("kernel_core", "kernel_bus"),
        "source_list_var": "LITENPU_DRIVER_KERNEL_SHARED_SRCS",
        "header_list_var": "LITENPU_DRIVER_KERNEL_SHARED_HDRS",
        "internal_header_list_var": "LITENPU_DRIVER_KERNEL_SHARED_INTERNAL_HDRS",
        "allowed_sources": KERNEL_SHARED_ALLOWED_SOURCES,
        "allowed_common_headers": KERNEL_SHARED_ALLOWED_COMMON_HEADERS,
        "allowed_internal_headers": KERNEL_SHARED_ALLOWED_INTERNAL_HEADERS,
        "allowed_direct_headers": KERNEL_SHARED_ALLOWED_DIRECT_HEADERS,
        "allowed_bus_direct_headers": KERNEL_SHARED_ALLOWED_BUS_DIRECT_HEADERS,
        "forbidden_headers": KERNEL_CORE_FORBIDDEN_COMMON_BASENAMES,
        "forbidden_prefixes": KERNEL_CORE_FORBIDDEN_COMMON_PREFIXES,
    },
    "kernel_graph_boundary": {
        "activation": P7S3_KERNEL_GRAPH_BOUNDARY_ACTIVATION,
        "owner_group": "runner",
        "rules": {
            "prepared_graph_cross_layer_ptrs": RULE_PREPARED_GRAPH_CROSS_LAYER_PTR,
            "session_executor_direct_kops": RULE_SESSION_EXECUTOR_DIRECT_KOPS,
            "graph_handle_owner_violations": RULE_GRAPH_HANDLE_OWNER_VIOLATION,
        },
        "prepared_graph_scan_groups": P7S3_PREPARED_GRAPH_SCAN_GROUPS,
        "prepared_graph_scan_headers": P7S3_PREPARED_GRAPH_SCAN_HEADERS,
        "prepared_graph_tokens": P7S3_PREPARED_GRAPH_TOKENS,
        "kops_scan_files": P7S3_KOPS_SCAN_FILES,
        "kops_forbidden_tokens": P7S3_KOPS_FORBIDDEN_TOKENS,
        "graph_cache_owner_files": P7S3_GRAPH_CACHE_OWNER_FILES,
        "graph_cache_tokens": P7S3_GRAPH_CACHE_TOKENS,
        "graph_handle_field_files": P7S3_GRAPH_HANDLE_FIELD_FILES,
        "graph_handle_field_token": "kernel_graph_handle",
        "scheduler_graph_handle_functions": P7S3_SCHED_GRAPH_HANDLE_FUNCTIONS,
        "scheduler_graph_handle_call_files": P7S3_SCHED_GRAPH_HANDLE_CALL_FILES,
        "runner_graph_function_prefix": P7S3_RUNNER_GRAPH_FUNCTION_PREFIX,
    },
    "session_shell": {
        "activation": "P5.S3",
        "owner_group": "entry",
        "allowed_files": SESSION_SHELL_ALLOWED_FILES,
        "sources": SESSION_SHELL_SOURCES,
        "field_whitelist": SESSION_SHELL_FIELD_ALLOWLIST,
        "structs": SESSION_SHELL_STRUCTS,
        "max_session_lines": SESSION_SHELL_MAX_SESSION_LINES,
    },
    "single_error_diag_owner": {
        "activation": SINGLE_ERROR_DIAG_OWNER_ACTIVATION,
        "rule": RULE_SINGLE_ERROR_DIAG_OWNER,
        "owner_group": "exec_error",
        "scan_globs": SINGLE_ERROR_DIAG_OWNER_SCAN_GLOBS,
        "last_error_owner_header": SINGLE_ERROR_DIAG_OWNER_ERROR_HEADER,
        "last_error_owner_struct": SINGLE_ERROR_DIAG_OWNER_ERROR_STRUCT,
        "last_error_declaration_count": SINGLE_ERROR_DIAG_OWNER_LAST_ERROR_COUNT,
        "public_diag_type": SINGLE_ERROR_DIAG_OWNER_PUBLIC_DIAG_TYPE,
        "internal_diag_type": SINGLE_ERROR_DIAG_OWNER_INTERNAL_DIAG_TYPE,
        "runtime_owner_header": SINGLE_ERROR_DIAG_OWNER_RUNTIME_HEADER,
        "runtime_diag_fields": SINGLE_ERROR_DIAG_OWNER_RUNTIME_DIAG_FIELDS,
        "conversion_helper_file": SINGLE_ERROR_DIAG_OWNER_CONVERSION_FILE,
        "conversion_helper_count": SINGLE_ERROR_DIAG_OWNER_CONVERSION_HELPER_COUNT,
    },
    "call_chain_hop_baseline": CALL_CHAIN_HOP_BASELINE,
    # Existing non-entry same-tier adapter wrappers permitted on representative
    # call chains; any new forwarding-only wrapper function on a representative
    # chain is rejected by `ownership_forwarding_only_wrapper_findings()`.
    "call_chain_forwarding_wrapper_allowlist": frozenset({
        "litenpu_exec_async_clear_slot",
        "litenpu_bo_alloc",
        "litenpu_range_sync_plan_add_slot_checked",
    }),
    "runtime_caller_allocated": {
        "activation": "P6.S2",
        "owner_group": "runtime",
        "header": RUNTIME_CALLER_ALLOCATED_HEADER,
        "implementation": RUNTIME_CALLER_ALLOCATED_IMPL,
        "shared_header": True,
        "complete_type_structs": RUNTIME_CALLER_ALLOCATED_STRUCTS,
        "required_accessors": RUNTIME_CALLER_ALLOCATED_REQUIRED_ACCESSORS,
    },
    "runtime_probe_guard": {
        "activation": RUNTIME_PROBE_GUARD_ACTIVATION,
        "rule": RULE_RUNTIME_PROBE_DIRECT_FIELD_ACCESS,
        "owner_group": "runtime",
        "scan_globs": RUNTIME_PROBE_GUARD_SCAN_GLOBS,
        "exempt_files": RUNTIME_PROBE_GUARD_EXEMPT_FILES,
    },
    "validator_submodule_ownership": {
        "activation": VALIDATOR_SUBMODULE_OWNERSHIP_ACTIVATION,
        "rule": RULE_VALIDATOR_SUBMODULE_OWNERSHIP,
        "owner_groups": tuple(VALIDATOR_OWNER_GROUPS.values()),
        "owner_files": VALIDATOR_OWNER_FILES,
        "submodules": VALIDATOR_OWNER_GROUPS,
        "private_header": VALIDATOR_PRIVATE_HEADER,
        "narrow_api": VALIDATOR_NARROW_APIS,
        "prefix": VALIDATOR_OWNER_PREFIX,
    },
    "shared_headers": OWNERSHIP_SHARED_HEADERS,
    "core_owner_files": CORE_OWNER_FILES,
    "validator_owner_files": VALIDATOR_OWNER_FILES,
    "restricted_private_headers": {
        "litenpu_exec_core_internal.h": {
            "allowed": frozenset(CORE_OWNER_FILES),
            "activation": "P5.S2",
            "owner_group": "core",
            "declaration_only": True,
        },
        "litenpu_exec_core_private.h": {
            "allowed": frozenset({"driver/common/litenpu_exec_core.c"}),
            "activation": "P5.S2",
            "owner_group": "core",
            "declaration_only": False,
        },
        **{
            hdr: {
                "allowed": frozenset({owner}),
                "activation": "P5.S2",
                "owner_group": owner_grp,
                "declaration_only": False,
            }
            for hdr, owner in CORE_SUBMODULE_INTERNAL_HEADERS.items()
            for owner_grp in (
                "exec_io" if "io" in hdr else
                "exec_shape_cache" if "shape_cache" in hdr else
                "exec_async" if "async" in hdr else "exec_error",
            )
        },
        "litenpu_model_internal.h": {
            "allowed": frozenset({"driver/common/litenpu_model.c"}),
            "activation": "P5.S2",
            "owner_group": "model_api",
            "declaration_only": False,
        },
        "litenpu_scheduler_internal.h": {
            "allowed": frozenset({
                "driver/common/litenpu_scheduler.c",
                "driver/common/litenpu_scheduler_wait.c",
            }),
            "activation": "P7.S2",
            "owner_group": "scheduler",
            "declaration_only": False,
        },
        "litenpu_runner_internal.h": {
            "allowed": frozenset((
                *RUNNER_OWNER_FILES,
                *RUNNER_INTERNAL_HEADER_CORE_CALLERS,
            )),
            "allowed_headers": frozenset({RUNNER_PRIVATE_HEADER}),
            "activation": "P6.S1",
            "owner_group": "runner",
            "declaration_only": True,
        },
        "litenpu_runner_private.h": {
            "allowed": frozenset(RUNNER_OWNER_FILES),
            "activation": "P6.S1",
            "owner_group": "runner",
            "declaration_only": True,
            "allow_type_definitions": True,
        },
        "litenpu_plan_validator_internal.h": {
            "allowed": frozenset(VALIDATOR_OWNER_FILES),
            "activation": "P8.S4",
            "owner_group": "validator_main",
            "declaration_only": True,
        },
    },
    "core_owner_required_includes": {
        "driver/common/litenpu_exec_core.c": frozenset({
            "litenpu_exec_core.h",
            "litenpu_exec_core_internal.h",
            "litenpu_exec_core_private.h",
        }),
        "driver/common/litenpu_exec_io.c": frozenset({
            "litenpu_exec_core.h",
            "litenpu_exec_core_internal.h",
            "litenpu_exec_io_internal.h",
        }),
        "driver/common/litenpu_exec_shape_cache.c": frozenset({
            "litenpu_exec_core.h",
            "litenpu_exec_core_internal.h",
            "litenpu_exec_shape_cache_internal.h",
        }),
        "driver/common/litenpu_exec_async.c": frozenset({
            "litenpu_exec_core.h",
            "litenpu_exec_core_internal.h",
            "litenpu_exec_async_internal.h",
        }),
        "driver/common/litenpu_exec_error.c": frozenset({
            "litenpu_exec_core.h",
            "litenpu_exec_core_internal.h",
            "litenpu_exec_error_internal.h",
        }),
    },
    "private_structs": {
        "litenpu_exec_core_t": {
            "struct_tag": "litenpu_exec_core",
            "owner_group": "core",
            "header": "driver/include/internal/litenpu_exec_core_private.h",
            "fields": (
                "model", "dev", "cfg", "runner", "core_caps", "os_mtx", "spin",
                "has_os_mtx", "model_attached", "ctx_cfg", "submit_busy",
                "busy_handle", "num_inputs", "num_outputs", "core_owns_heap",
                "core_pool_slot", "io", "shape_cache", "async", "error",
            ),
            "readonly_fields": (),
        },
        "litenpu_exec_session_block_t": {
            "owner_group": "core",
            "header": "driver/include/internal/litenpu_exec_core_private.h",
            "fields": ("handle", "owner_dev"),
            "readonly_fields": (),
        },
        "litenpu_exec_context_block_t": {
            "owner_group": "core",
            "header": "driver/include/internal/litenpu_exec_core_private.h",
            "fields": ("handle", "owner_dev"),
            "readonly_fields": (),
        },
        "litenpu_exec_io_state_t": {
            "struct_tag": "litenpu_exec_io_state",
            "owner_group": "exec_io",
            "header": "driver/include/internal/litenpu_exec_io_internal.h",
            "fields": (
                "dyn_run_ins", "dyn_run_outs", "dyn_io_cap", "reserved0",
                "reusable_staging", "reusable_staging_bytes", "async_tracking",
                "async_tracking_cap", "reserved1", "ctx_io",
            ),
            "readonly_fields": (),
        },
        "sess_io_res_t": {
            "struct_tag": "sess_io_res",
            "owner_group": "exec_io",
            "header": "driver/include/internal/litenpu_exec_io_internal.h",
            "fields": (
                "view", "cache_entry", "staging_host", "staging_bytes",
                "staging_owned", "staging_reuse", "ext_bo", "ext_bo_owned",
                "subview_bo", "is_contiguous", "needs_quant", "layout_xform",
                "elem_count", "elem_bytes", "view_span_bytes",
            ),
            "readonly_fields": (),
        },
        "litenpu_exec_io_slot_tracking_t": {
            "owner_group": "exec_io",
            "header": "driver/include/internal/litenpu_exec_io_internal.h",
            "fields": (
                "ins", "outs", "num_in", "num_out", "static_ins",
                "static_outs",
            ),
            "readonly_fields": (),
        },
        "litenpu_exec_io_ctx_state_t": {
            "owner_group": "exec_io",
            "header": "driver/include/internal/litenpu_exec_io_internal.h",
            "fields": (
                "in_views", "out_views", "in_bound", "out_bound",
                "in_bound_count", "out_bound_count", "static_in_views",
                "static_out_views", "static_in_bound", "static_out_bound",
            ),
            "readonly_fields": (),
        },
        "litenpu_exec_shape_cache_state_t": {
            "struct_tag": "litenpu_exec_shape_cache_state",
            "owner_group": "exec_shape_cache",
            "header": "driver/include/internal/litenpu_exec_shape_cache_internal.h",
            "fields": ("entries", "cache_use_seq"),
            "readonly_fields": (),
        },
        "sess_shape_cache_entry_t": {
            "struct_tag": "sess_shape_cache_entry",
            "owner_group": "exec_shape_cache",
            "header": "driver/include/internal/litenpu_exec_shape_cache_internal.h",
            "fields": (
                "valid", "is_output", "io_idx", "dtype", "layout",
                "layout_xform", "info_dtype", "info_layout", "prepack_kind",
                "ndim", "shape", "byte_strides", "is_contiguous",
                "needs_quant", "prepack_storage", "elem_count", "elem_bytes",
                "model_bytes", "view_span_bytes", "staging_host",
                "staging_bytes", "staging_is_static", "ext_bo",
                "ext_bo_phys", "ext_bo_host", "pin_count", "last_used_seq",
            ),
            "readonly_fields": (),
        },
        "litenpu_exec_async_state_t": {
            "struct_tag": "litenpu_exec_async_state",
            "owner_group": "exec_async",
            "header": "driver/include/internal/litenpu_exec_async_internal.h",
            "fields": (
                "async_slots", "async_slot_cap", "async_slots_heap",
                "next_async_id", "async_rr_cursor", "batch_runtime",
                "async_heap_block", "ctx_batch_items", "ctx_batch_items_cap",
                "static_async_slots",
            ),
            "readonly_fields": (),
        },
        "litenpu_exec_async_slot_t": {
            "struct_tag": "litenpu_exec_async_slot",
            "owner_group": "exec_async",
            "header": "driver/include/internal/litenpu_exec_async_internal.h",
            "fields": (
                "in_use", "waiting", "is_sync_fallback", "failed_cleanup",
                "poll_completed", "has_arena_slot", "arena_slot_idx",
                "handle_id", "runner_req", "saved_rc", "saved_stats",
                "num_in", "num_out",
            ),
            "readonly_fields": (),
        },
        "sess_batch_runtime_t": {
            "owner_group": "exec_async",
            "header": "driver/include/internal/litenpu_exec_async_internal.h",
            "fields": (
                "stage_active", "active_slot", "stage_caps_ready", "reserved",
                "in_used", "out_used", "in_arena_cap", "out_arena_cap",
                "in_slot_stride", "out_slot_stride", "stage_block_bytes",
                "stage_block", "in_base", "out_base",
            ),
            "readonly_fields": (),
        },
        "litenpu_exec_error_state_t": {
            "struct_tag": "litenpu_exec_error_state",
            "owner_group": "exec_error",
            "header": "driver/include/internal/litenpu_exec_error_internal.h",
            "fields": ("last_error", "ctx_last_error", "err_spin"),
            "readonly_fields": (),
        },
        "litenpu_model": {
            "struct_tag": "litenpu_model",
            "owner_group": "model_api",
            "header": "driver/include/internal/litenpu_model_internal.h",
            "fields": (
                "dev", "cfg", "pkg_blob", "pkg_bytes", "rt", "num_inputs",
                "num_outputs", "child_spin", "active_children",
                "destroy_pending", "owns_heap_struct", "static_slot",
            ),
            "readonly_fields": (),
        },
        "litenpu_delegate": {
            "struct_tag": "litenpu_delegate",
            "owner_group": "model_api",
            "header": "driver/include/internal/litenpu_model_internal.h",
            "fields": (
                "dev", "model", "sess", "owns_heap_struct", "static_slot",
            ),
            "readonly_fields": (),
        },
        "litenpu_runner_t": {
            "struct_tag": "litenpu_runner",
            "owner_group": "runner",
            "header": "driver/include/internal/litenpu_runner_private.h",
            "fields": (
                "dev", "cfg", "caps", "effective_core", "num_cores",
                "rt_owned", "rt_model", "owns_rt_model", "rt_ready",
                "ws_owned", "ws_owned_sync", "ws", "ws_dyn", "ws_dynamic",
                "ws_ready", "bindings", "plan_info", "desc_buf", "desc_cap",
                "desc_is_caller", "desc_is_static", "desc_is_model_shared",
                "heap_descs", "baked_len", "stream_desc_buf",
                "stream_desc_cap", "stream_is_static", "heap_stream_descs",
                "stream_len", "stream_slice_stride", "stream_slice_count",
                "inputs", "outputs", "io_cache_ins", "io_cache_outs",
                "num_inputs", "num_outputs", "num_layers", "num_steps",
                "source_op_count", "hw_layers", "cpu_fallback_layers",
                "required_features", "total_arena_bytes", "total_onchip_bytes",
                "workspace_bytes", "model_resident_bytes",
                "onchip_required_bytes", "pkg_blob",
                "active_ins", "active_outs", "static_active_ins",
                "static_active_outs", "heap_active_ins", "heap_active_outs",
                "active_num_in", "active_num_out", "active_in_pinned",
                "active_out_pinned", "async_active", "async_submitted",
                "active_sync_output_bo", "active_direct_in_bo",
                "active_direct_out_bo", "io_stats", "active_graph",
                "kg_cache", "active_fence", "active_core_id", "active_t0_us",
                "async_completed_valid", "async_completed_fence",
                "async_completed_stats", "async_completed_rc",
                "static_slot", "pool_desc_slot", "pool_stream_slot",
                "pool_scratch_slot", "owns_heap_runner", "async_slot_cap",
                "async_arena_slots", "batch_requested_slices",
                "async_state_ready", "has_width64_reloc",
                "batch_state_bytes_cached", "batch_supported_cached",
                "batch_support_ready", "baked_sig_cached",
                "baked_sig_mutation", "baked_sig_bo_epoch",
                "bindings_cache_mutation", "bindings_cache_version",
                "bindings_cache_bo_epoch", "bindings_cache_valid",
                "baked_sig_valid", "cache_fast", "batch_state",
            ),
            "readonly_fields": (),
        },
        "litenpu_rt_sync_state_t": {
            "struct_tag": "litenpu_rt_sync_state",
            "owner_group": "runtime",
            "header": "driver/include/internal/litenpu_runtime.h",
            "fields": (
                "bind_epoch_seen", "bind_version", "mutation_generation",
                "bind_slot_count", "bind_valid", "bind_epoch_valid",
                "slot_bo", "slot_generation", "cache_bind_version",
                "range_used", "cache", "ranges",
            ),
            "readonly_fields": (
                "bind_epoch_seen", "bind_version", "mutation_generation",
                "bind_slot_count", "bind_valid", "bind_epoch_valid",
                "slot_bo", "slot_generation", "cache_bind_version",
                "range_used", "cache", "ranges",
            ),
        },
        "litenpu_rt_model_t": {
            "struct_tag": "litenpu_rt_model",
            "owner_group": "runtime",
            "header": "driver/include/internal/litenpu_runtime.h",
            "fields": (
                "dev", "loaded", "constants_meta", "pkg_blob", "owned_blob",
                "pkg_bytes", "caps", "core_id", "preferred_core",
                "load_diag", "num_inputs", "num_outputs", "inputs", "outputs",
                "static_inputs", "static_outputs", "io_heap_allocated",
                "slot_count", "onchip_required_bytes",
                "model_bo_required_bytes", "load_available_bytes",
                "slots_static", "slots_dyn", "slots_heap_allocated",
                "plan_cache_pool_slot", "plan_cache_heap_allocated",
                "shared_templates", "shared_templates_bytes",
                "shared_templates_pool_slot", "shared_templates_state",
                "initialized",
            ),
            "readonly_fields": (
                "dev", "loaded", "constants_meta", "pkg_blob", "pkg_bytes",
                "caps", "core_id", "preferred_core", "load_diag",
                "num_inputs", "num_outputs", "inputs", "outputs",
                "slot_count", "onchip_required_bytes",
                "model_bo_required_bytes", "load_available_bytes",
                "plan_cache_pool_slot", "plan_cache_heap_allocated",
                "shared_templates", "shared_templates_bytes",
                "shared_templates_pool_slot", "shared_templates_state",
                "initialized",
            ),
        },
        "litenpu_rt_workspace_t": {
            "struct_tag": "litenpu_rt_workspace",
            "owner_group": "runtime",
            "header": "driver/include/internal/litenpu_runtime.h",
            "fields": (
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
                "lifecycle_state", "lifecycle_reserved", "onchip_owner_id",
                "diag", "slots_static", "slots_dyn", "slots_heap_allocated",
                "initialized", "onchip_owner_epoch", "sync_state",
            ),
            "readonly_fields": (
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
            ),
        },
        "litenpu_sched_job_slot_t": {
            "struct_tag": "litenpu_sched_job_slot",
            "owner_group": "scheduler",
            "header": "driver/include/internal/litenpu_scheduler.h",
            "fields": (
                "job_id", "submit_time_us", "core_id", "target_seq",
                "start_wptr", "end_wptr", "reset_epoch", "status_rc",
                "priority", "in_use", "reserved",
            ),
            "readonly_fields": (),
        },
        "litenpu_deferred_job_t": {
            "owner_group": "scheduler",
            "header": "driver/common/litenpu_internal.h",
            "fields": (
                "job_id", "job_slot_idx", "core_id", "desc_offset",
                "desc_count", "dyn_descs", "bindings", "has_bindings",
                "priority", "in_use", "aging_skips",
            ),
            "readonly_fields": (),
        },
        "litenpu_core_state_t": {
            "owner_group": "scheduler",
            "header": "driver/common/litenpu_internal.h",
            "fields": (
                "caps", "onchip_bump_off", "ring_host", "ring_dev_addr",
                "ring_alloc_bytes", "ring_size", "ring_mask", "ring_order",
                "ring_is_static_pool", "sw_wptr", "hw_rptr", "next_fence_seq",
                "hw_completed_seq", "queued_descs", "active_jobs", "reset_epoch",
                "wd_last_rptr", "wd_last_perf_cyc", "wd_last_progress_us",
                "cached_base_addrs", "cached_base_valid_mask", "stream_active",
                "onchip_reclaim_epoch", "stream_job_id", "stream_job_slot_idx",
                "stream_descs_owned", "stream_descs_const", "stream_graph",
                "stream_deferred_q_idx", "stream_num_descs", "stream_cursor",
                "stream_bindings", "stream_has_bindings",
                "stream_base_restore_raw0", "stream_base_pending_mask",
                "stream_need_nop_fence", "stream_nop_emitted",
                "stream_submit_flags", "stats",
            ),
            "readonly_fields": (),
            # Scheduler-owned per-core state: enforce cross-layer access from
            # kernel core/bus (and kernel shared headers compiled into the kernel)
            # without requiring unrelated userspace owners (bo/runner) to use
            # scheduler-private accessors for their legitimate device setup.
            "enforce_file_groups": ("kernel_core", "kernel_bus"),
        },
        "litenpu_device_t": {
            "struct_tag": "litenpu_device",
            "owner_group": "scheduler",
            "header": "driver/common/litenpu_internal.h",
            "fields": (
                "ops", "bctx", "owns_bctx", "enable_irqs",
                "override_dma_timeout", "dma_timeout_cycles",
                "default_timeout_ms", "watchdog_stall_ms",
                "max_inflight_dma_cores", "requested_ring_order",
                "next_onchip_owner_epoch", "hooks", "os_mtx",
                "owns_heap_dev", "bo_pools_dynamic", "job_slots_dynamic",
                "deferred_dynamic", "bo_chunks", "pool", "pool_dev_slot",
                "pool_bo_slot", "pool_job_slot", "pool_def_slot", "lock",
                "spin", "admission_spin", "num_cores", "rr_cursor",
                "next_job_id", "job_alloc_cursor", "free_job_head",
                "retired_job_head", "retired_job_tail",
                "total_watchdog_resets", "total_submitted_jobs",
                "total_completed_jobs", "total_failed_jobs", "bo_slots",
                "bo_slot_cap", "bo_epoch", "bo_used_bytes", "bo_free_bitmap",
                "pin_set_refs", "pin_set_free_bitmap", "job_slots",
                "job_slot_cap", "job_active_bitmap", "deferred_descs",
                "deferred_desc_cap", "deferred_desc_head", "deferred_desc_used",
                "deferred_queue", "deferred_queue_cap", "static_deferred_queue",
                "deferred_job_count", "next_onchip_owner_id", "cores",
            ),
            "readonly_fields": (),
            # Scheduler/device private state exposed in the shared userspace
            # internal header; kernel core/bus must go through narrow scheduler
            # APIs instead of touching `ldev->...` directly.
            "enforce_file_groups": ("kernel_core", "kernel_bus"),
        },
        "litenpu_session_t": {
            "struct_tag": "litenpu_session",
            "owner_group": "entry",
            "header": "driver/include/internal/litenpu_session.h",
            "fields": ("core", "owns_heap_struct", "static_slot"),
            "readonly_fields": (),
            "enforce_file_groups": ("kernel_core", "kernel_bus"),
            "activation": "P7.S2",
        },
        "litenpu_context_t": {
            "struct_tag": "litenpu_context",
            "owner_group": "entry",
            "header": "driver/include/internal/litenpu_context.h",
            "fields": ("core", "owns_heap_struct", "static_slot"),
            "readonly_fields": (),
            "enforce_file_groups": ("kernel_core", "kernel_bus"),
            "activation": "P7.S2",
        },
        "npu_dev": {
            "struct_tag": "npu_dev",
            "owner_group": "kernel_core",
            "header": "driver/kernel/core/npu_drv.h",
            "fields": (
                "refcount", "unplug_srcu", "unregistered", "core_inited",
                "dev", "chrdev", "cdev", "devt", "dev_index", "cdev_added",
                "chrdev_created", "transport", "bus_priv", "num_cores",
                "num_irqs", "cores", "dma_phys_offset", "dma_coherent",
                "mem_is_device_local", "phys_addr_bits", "pool_phys_base",
                "pool_size", "pool_vaddr", "has_reserved_pool", "pool_lock",
                "pool_blocks", "kmem_allocs", "mem_total_bytes",
                "mem_free_bytes", "per_fd_quota_bytes", "hw_abi_version",
                "tile_m", "tile_n", "tile_k", "simd_k", "lanes_n",
                "dma_bytes", "feature_mask", "feature_mask_any", "dtype_mask",
                "onchip_per_core_bytes", "onchip_total_bytes", "ldev",
                "backend_ops", "obj_lock", "bo_idr", "graph_idr", "fence_idr",
                "irq_lock", "irq_wq", "irq_seq", "wait_seq",
                "irq_pending_mask",
            ),
            "readonly_fields": (),
        },
    },
    "pointer_edges": {
        "litenpu_exec_core_t": {
            "runner": "litenpu_runner_t",
            "model": "litenpu_model",
            "io": "litenpu_exec_io_state_t",
            "shape_cache": "litenpu_exec_shape_cache_state_t",
            "async": "litenpu_exec_async_state_t",
            "error": "litenpu_exec_error_state_t",
        },
        "litenpu_exec_io_state_t": {
            "ctx_io": "litenpu_exec_io_ctx_state_t",
            "async_tracking": "litenpu_exec_io_slot_tracking_t",
        },
        "litenpu_exec_io_slot_tracking_t": {
            "ins": "sess_io_res_t",
            "outs": "sess_io_res_t",
            "static_ins": "sess_io_res_t",
            "static_outs": "sess_io_res_t",
        },
        "sess_io_res_t": {"cache_entry": "sess_shape_cache_entry_t"},
        "litenpu_exec_shape_cache_state_t": {
            "entries": "sess_shape_cache_entry_t",
        },
        "litenpu_exec_async_state_t": {
            "async_slots": "litenpu_exec_async_slot_t",
            "static_async_slots": "litenpu_exec_async_slot_t",
            "batch_runtime": "sess_batch_runtime_t",
        },
        "litenpu_model": {"rt": "litenpu_rt_model_t"},
        "litenpu_delegate": {
            "model": "litenpu_model",
            "sess": "litenpu_session_t",
        },
        "litenpu_runner_t": {
            "ws": "litenpu_rt_workspace_t",
            "ws_dyn": "litenpu_rt_workspace_t",
            "ws_owned": "litenpu_rt_workspace_t",
            "rt_model": "litenpu_rt_model_t",
            "rt_owned": "litenpu_rt_model_t",
        },
        "litenpu_rt_workspace_t": {
            "model": "litenpu_rt_model_t",
            "sync_state": "litenpu_rt_sync_state_t",
        },
        "litenpu_device_t": {
            "cores": "litenpu_core_state_t",
            "job_slots": "litenpu_sched_job_slot_t",
            "deferred_queue": "litenpu_deferred_job_t",
            "static_deferred_queue": "litenpu_deferred_job_t",
        },
        "litenpu_session_t": {"core": "litenpu_exec_core_t"},
        "litenpu_context_t": {"core": "litenpu_exec_core_t"},
        "npu_dev": {"ldev": "litenpu_device_t"},
    },
    "function_return_types": RUNTIME_FUNCTION_RETURN_TYPES,
    "include_group_rules": {
        "entry": {
            "activation": "P5.S2",
            "forbidden_basenames": frozenset({
                "litenpu_exec_core_internal.h",
                "litenpu_exec_core_private.h",
                *CORE_SUBMODULE_INTERNAL_HEADERS,
                "litenpu_model_internal.h",
                "litenpu_session_internal.h",
                "litenpu_runtime.h",
                "litenpu_executor.h",
                "litenpu_scheduler.h",
                "litenpu_scheduler_internal.h",
                "litenpu_backend.h",
                "litenpu_linux.h",
                "litenpu_baremetal.h",
                "litenpu_driver.h",
                "litenpu_plan_validator_internal.h",
            }),
            "forbidden_prefixes": ("litenpu_runner", "litenpu_plan_validator_"),
        },
        "model_api": {
            "activation": "P5.S2",
            "forbidden_basenames": frozenset({
                "litenpu_exec_core_internal.h",
                "litenpu_exec_core_private.h",
                *CORE_SUBMODULE_INTERNAL_HEADERS,
                "litenpu_session_internal.h",
                "litenpu_plan_validator_internal.h",
            }),
            "forbidden_prefixes": ("litenpu_runner_", "litenpu_plan_validator_"),
        },
        "core": {
            "activation": "P5.S2",
            "forbidden_basenames": frozenset({
                "litenpu_model_internal.h",
                "litenpu_session_internal.h",
                "litenpu_session.h",
                "litenpu_context.h",
                "litenpu_plan_validator_internal.h",
                "litenpu_backend.h",
                "litenpu_linux.h",
                "litenpu_baremetal.h",
                "litenpu_linux_bdf.h",
            }),
            "forbidden_prefixes": ("litenpu_plan_validator_",),
        },
        "core_submodule": {
            "activation": "P5.S2",
            "forbidden_basenames": frozenset({
                "litenpu_exec_core_private.h",
                "litenpu_model_internal.h",
                "litenpu_session_internal.h",
                "litenpu_session.h",
                "litenpu_context.h",
                "litenpu_plan_validator_internal.h",
                "litenpu_backend.h",
                "litenpu_linux.h",
                "litenpu_baremetal.h",
                "litenpu_linux_bdf.h",
            }),
            "forbidden_prefixes": ("litenpu_plan_validator_",),
        },
        "runner": {
            "activation": "P6.S1",
            "forbidden_basenames": frozenset({
                "litenpu_exec_core_internal.h",
                "litenpu_exec_core_private.h",
                *CORE_SUBMODULE_INTERNAL_HEADERS,
                "litenpu_model_internal.h",
                "litenpu_session_internal.h",
                "litenpu_session.h",
                "litenpu_context.h",
                "litenpu_plan_validator_internal.h",
            }),
            "forbidden_prefixes": ("litenpu_plan_validator_",),
        },
        "backend": {
            "activation": "P7.S3",
            "forbidden_basenames": frozenset({
                "litenpu_session_internal.h",
                "litenpu_session.h",
                "litenpu_context.h",
                "litenpu_runner.h",
                "litenpu_runner_internal.h",
                "litenpu_runner_private.h",
                "litenpu_plan_validator_internal.h",
                "litenpu_exec_core_internal.h",
                "litenpu_exec_core_private.h",
                "litenpu_model_internal.h",
            }),
            "forbidden_prefixes": (
                "litenpu_runner_",
                "litenpu_plan_validator_",
            ),
        },
        "kernel_core": {
            "activation": "P7.S2",
            "forbidden_basenames": frozenset({
                "litenpu_internal.h",
                "litenpu_scheduler_internal.h",
                "litenpu_session.h",
                "litenpu_session_internal.h",
                "litenpu_context.h",
                "litenpu_runner.h",
                "litenpu_runner_internal.h",
                "litenpu_runner_private.h",
                "litenpu_exec_core.h",
                "litenpu_exec_core_internal.h",
                "litenpu_exec_core_private.h",
                "litenpu_model_internal.h",
                "litenpu_backend.h",
                "litenpu_linux.h",
                "litenpu_baremetal.h",
            }),
            "forbidden_prefixes": ("litenpu_exec_", "litenpu_runner_", "litenpu_plan_validator_"),
        },
        "kernel_bus": {
            "activation": "P7.S2",
            "forbidden_basenames": frozenset({
                "litenpu_internal.h",
                "litenpu_scheduler_internal.h",
                "litenpu_session.h",
                "litenpu_session_internal.h",
                "litenpu_context.h",
                "litenpu_runner.h",
                "litenpu_runner_internal.h",
                "litenpu_runner_private.h",
                "litenpu_exec_core.h",
                "litenpu_exec_core_internal.h",
                "litenpu_exec_core_private.h",
                "litenpu_model_internal.h",
                "litenpu_backend.h",
                "litenpu_linux.h",
                "litenpu_baremetal.h",
            }),
            "forbidden_prefixes": ("litenpu_exec_", "litenpu_runner_", "litenpu_plan_validator_"),
        },
        "validator_main": {
            "activation": "P8.S4",
            "forbidden_basenames": frozenset({
                "litenpu_layout.h",
                "litenpu_layout_view.h",
                "litenpu_emitter_internal.h",
                "litenpu_session.h",
                "litenpu_session_internal.h",
                "litenpu_context.h",
                "litenpu_runner.h",
                "litenpu_runner_internal.h",
                "litenpu_runner_private.h",
                "litenpu_exec_core.h",
                "litenpu_exec_core_internal.h",
                "litenpu_model_internal.h",
                "litenpu_backend.h",
            }),
            "forbidden_prefixes": ("litenpu_runner_", "litenpu_plan_validator_"),
        },
    },
    "call_chain_representative_entries": (
        "litenpu_context_run",
        "litenpu_context_run_async",
        "litenpu_context_poll",
        "litenpu_context_wait",
        "litenpu_context_cancel",
        "litenpu_context_run_batch",
        "litenpu_session_run",
        "litenpu_session_run_async",
        "litenpu_session_poll",
        "litenpu_session_wait",
        "litenpu_session_cancel_async",
        "litenpu_session_run_batch",
    ),
    "call_chain_tier_files": {
        0: frozenset({
            "driver/common/litenpu_context.c",
            "driver/common/litenpu_session.c",
        }),
        1: frozenset(CORE_OWNER_FILES),
    },
}

# Phase 3A Layout/Plan Boundary Rules --------------------------------------------------------------

PHASE3A_APPROVED_PYTHON_RELS = frozenset({
    "compiler/plan_schema.py",
    "compiler/plan_payload.py",
    "compiler/plan_builder.py",
    "compiler/layout_normalize.py",
    "compiler/desc_layout.py",
    "compiler/_plan_contract_gen.py",
    "compiler/_op_registry_gen.py",
    "compiler/operators.py",
    # Phase 4 explicit pass pipeline / normalized IR / emitter / diagnostics modules.
    "compiler/lowering_context.py",
    "compiler/plan_ir.py",
    "compiler/plan_emitter.py",
    "compiler/compiler_diagnostics.py",
    "compiler/passes/__init__.py",
    "compiler/passes/arena_plan.py",
    "compiler/passes/concat_slice.py",
    "compiler/passes/entry_binding.py",
    "compiler/passes/fallback_diagnostics.py",
    "compiler/passes/layout_normalize.py",
    "compiler/passes/pad_elimination.py",
    "compiler/passes/pipeline.py",
    "compiler/passes/program_emit.py",
    "compiler/passes/transpose.py",
    "compiler/passes/weight_plan.py",
})
PHASE3A_APPROVED_C_RELS = frozenset({
    "driver/common/litenpu_layout.c",
    "driver/common/litenpu_layout_f32.c",
    "driver/common/litenpu_layout_runtime.c",
    "driver/common/litenpu_layout_view.c",
    "driver/common/litenpu_plan_validator.c",
    "driver/common/litenpu_plan_validator_plan.c",
    "driver/common/litenpu_plan_validator_reloc.c",
    "driver/common/litenpu_plan_validator_payload.c",
    "driver/common/litenpu_plan_validator_hardening.c",
    "driver/common/litenpu_plan_loader.c",
})
PHASE3A_APPROVED_HEADER_RELS = frozenset({
    "driver/include/internal/litenpu_plan.h",
    "driver/include/internal/litenpu_reloc.h",
    "driver/include/internal/litenpu_layout.h",
    "driver/include/internal/litenpu_layout_view.h",
    "driver/include/internal/litenpu_plan_contract_gen.h",
    "driver/include/internal/litenpu_plan_loader.h",
    "driver/include/internal/litenpu_plan_validator_internal.h",
})
PHASE3A_APPROVED_LAYOUT_PLAN_RELS = (
    PHASE3A_APPROVED_PYTHON_RELS
    | PHASE3A_APPROVED_C_RELS
    | PHASE3A_APPROVED_HEADER_RELS
)
PHASE3A_LAYOUT_C_REL = "driver/common/litenpu_layout.c"
PHASE3A_LAYOUT_F32_C_REL = "driver/common/litenpu_layout_f32.c"
PHASE3A_LAYOUT_RUNTIME_C_REL = "driver/common/litenpu_layout_runtime.c"
PHASE3A_LAYOUT_HEADER_REL = "driver/include/internal/litenpu_layout.h"
PHASE3A_LAYOUT_HELPER_C_REL = "driver/common/litenpu_layout_view.c"
PHASE3A_LAYOUT_HELPER_HEADER_REL = "driver/include/internal/litenpu_layout_view.h"
PHASE3A_LAYOUT_HEADER_RELS = frozenset({
    PHASE3A_LAYOUT_HEADER_REL,
    PHASE3A_LAYOUT_HELPER_HEADER_REL,
})
PHASE3A_LAYOUT_PRIMITIVE_C_RELS = frozenset({
    PHASE3A_LAYOUT_C_REL,
    PHASE3A_LAYOUT_F32_C_REL,
    PHASE3A_LAYOUT_RUNTIME_C_REL,
})
PHASE3A_LAYOUT_C_MODULES = frozenset({
    PHASE3A_LAYOUT_C_REL,
    PHASE3A_LAYOUT_F32_C_REL,
    PHASE3A_LAYOUT_RUNTIME_C_REL,
    PHASE3A_LAYOUT_HELPER_C_REL,
})
PHASE3A_VALIDATOR_C_REL_PREFIX = VALIDATOR_OWNER_PREFIX
PHASE3A_VALIDATOR_C_RELS = frozenset(VALIDATOR_OWNER_FILES)
PHASE3A_VALIDATOR_C_REL_SUFFIX = ".c"
PHASE4_LOADER_C_REL = "driver/common/litenpu_plan_loader.c"
PHASE4_LOADER_HEADER_REL = "driver/include/internal/litenpu_plan_loader.h"
PHASE4_LOADER_NO_LAYOUT_DERIVATION_RELS = frozenset({
    PHASE4_LOADER_C_REL,
    PHASE4_LOADER_HEADER_REL,
})
PHASE3A_MOCK_PLAN_RUNTIME_REL = "test/harness/mock_plan_runtime.py"
PHASE3A_PYTHON_LAYOUT_OWNER_RELS = frozenset({
    "compiler/layout_normalize.py",
    "compiler/desc_layout.py",
})
# Default prefix rules for compiler layout/plan modules. New pass/plan/layout modules are
# scanned without needing an explicit allowlist entry in PHASE3A_APPROVED_PYTHON_RELS.
PHASE3A_APPROVED_PYTHON_PACKAGE_PREFIXES = ("compiler/passes/",)
PHASE3A_APPROVED_PYTHON_BASENAME_PREFIXES = ("plan_", "_plan_", "layout_")
# Layout-like module filename prefixes are reserved for the approved layout owners/modules.
PHASE3A_LAYOUT_C_MODULE_NAME_PREFIXES = ("litenpu_layout", "lp_layout", "layout_")
PHASE3A_LAYOUT_PYTHON_MODULE_NAME_PREFIXES = ("layout", "lp_layout")

_PHASE3A_SOURCE_SCAN_PREFIXES = (
    "compiler/", "core/", "soc/", "software/", "driver/", "frontend/",
    "adapters/", "targets/", "deploy/", "bench/", "demo/",
    "test/harness/", "tools/",
)
_PHASE3A_SOURCE_SCAN_SUFFIXES = frozenset({
    ".py", ".c", ".h", ".cpp", ".cc", ".cxx", ".hpp", ".sh", ".mk", ".ld",
})
_PHASE3A_ROOT_SOURCE_FILES = frozenset({"common.py", "setup.py", "__init__.py"})

_LEGACY_TEMPLATE_MARKER_RE = re.compile(
    r"\b(?:LPT1|TILE_TEMPLATE_MAGIC|TILE_TEMPLATE_FMT)\b|0x3154504[Cc]|<8I4Q"
)
_PLAN_PAYLOAD_CANONICAL_TEMPLATE_ALIAS_ASSIGN_RE = re.compile(
    r"^\s*TILE_TEMPLATE_FMT\s*=\s*HW_TILE_DESC_FMT\s*(?:#.*)?$"
)
_PLAN_PAYLOAD_CANONICAL_TEMPLATE_ALIAS_EXPORT_RE = re.compile(
    r"""^\s*["']TILE_TEMPLATE_FMT["']\s*,?\s*(?:#.*)?$"""
)

_PHASE3A_DYNAMIC_PYTHON_CALL_NAMES = frozenset({
    "eval", "exec", "compile", "__import__", "import_module",
})
_PHASE3A_DYNAMIC_PY_IDENT_RE = re.compile(
    r"^(?:(?:register|unregister)_[A-Za-z0-9_]*|"
    r"[A-Za-z0-9_]*(?:callback|hook)[A-Za-z0-9_]*)$",
    re.IGNORECASE,
)
_PHASE3A_DYNAMIC_LAYOUT_LOOKUP_RE = re.compile(r"(?i)(?:layout|stride|tail|quant)")

_PHASE3A_C_CALLBACK_IDENT_RE = re.compile(
    r"\b[A-Za-z0-9_]*(?:callback|hook)[A-Za-z0-9_]*\b",
    re.IGNORECASE,
)
_PHASE3A_C_REGISTER_IDENT_RE = re.compile(r"\b(?:register|unregister)_[A-Za-z0-9_]+\b")
_PHASE3A_C_FUNC_PTR_RE = re.compile(
    r"\(\s*\*\s*(?:[A-Za-z_][A-Za-z0-9_]*)?\s*\)\s*\("
)
_PHASE3A_C_DYNAMIC_SYMBOL_RE = re.compile(
    r"\b(?:dlopen|dlsym)\s*\(|__attribute__\s*\(\(\s*weak\s*\)\)|\b__weak\b"
)
_PHASE3A_C_DYNAMIC_HEADERS = frozenset({"dlfcn.h"})

_LAYOUT_C_ALLOWED_INCLUDE_BASENAMES = frozenset({
    "litenpu_types.h",
    "litenpu_package.h",
    "litenpu_plan.h",
    "litenpu_plan_contract_gen.h",
    "litenpu_layout.h",
    "litenpu_layout_view.h",
})
_C_LAYOUT_DEF_RE = re.compile(
    r"\b(lp_layout_[A-Za-z0-9_]+)\s*\([^;{}]*\)\s*\{",
    re.DOTALL,
)
_C_LAYOUT_DECL_RE = re.compile(
    r"\b(lp_layout_[A-Za-z0-9_]+)\s*\([^;{}]*\)\s*;",
    re.DOTALL,
)
_C_LAYOUT_ANY_DEF_RE = re.compile(
    r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\([^;{}]*\)\s*\{",
    re.DOTALL,
)
_C_LAYOUT_HELPER_NAME_RE = (
    r"lp_(?:"
    r"ld16|ld32|st16|st32|"
    r"dtype_[A-Za-z0-9_]+|quant_[A-Za-z0-9_]+|desc_[A-Za-z0-9_]+|"
    r"prod_dims|view_[A-Za-z0-9_]+|fill_row_padding|"
    r"stride_[A-Za-z0-9_]+|strides_[A-Za-z0-9_]+|tail_[A-Za-z0-9_]+|"
    r"geom_[A-Za-z0-9_]+|geometry_[A-Za-z0-9_]+|span_[A-Za-z0-9_]+|"
    r"row_[A-Za-z0-9_]+|pad_tail_[A-Za-z0-9_]+|"
    r"quantize_[A-Za-z0-9_]+|dequantize_[A-Za-z0-9_]+|"
    r"transpose_[A-Za-z0-9_]+|compact_rows_[A-Za-z0-9_]+|"
    r"matrix_[A-Za-z0-9_]+|tile_[A-Za-z0-9_]+|group_[A-Za-z0-9_]+|"
    r"epi_[A-Za-z0-9_]+|wrow_[A-Za-z0-9_]+"
    r")"
)
_C_LAYOUT_HELPER_DEF_RE = re.compile(
    r"\b(" + _C_LAYOUT_HELPER_NAME_RE + r")\s*\([^;{}]*\)\s*\{",
    re.DOTALL,
)
_C_LAYOUT_HELPER_DECL_RE = re.compile(
    r"\b(" + _C_LAYOUT_HELPER_NAME_RE + r")\s*\([^;{}]*\)\s*;",
    re.DOTALL,
)
_PY_LAYOUT_HELPER_DEF_RE = re.compile(
    r"^\s*(?:async\s+)?def\s+("
    r"lp_layout_[A-Za-z0-9_]+|"
    r"_?layout[A-Za-z0-9_]*|"
    r"normalize_layout[A-Za-z0-9_]*"
    r")\s*\("
)

_VALIDATOR_FORBIDDEN_LAYOUT_REFS_RE = re.compile(
    r"\b(?:lp_layout_copy_strided|lp_layout_pad_tail|lp_layout_transpose|"
    r"lp_layout_compact_rows|lp_layout_quantize|lp_layout_dequantize|"
    r"lp_layout_im2col|lp_layout_pad)\b"
)
_VALIDATOR_FORBIDDEN_DERIVE_RE = re.compile(
    r"\b(?:(?:derive|compute|resolve|infer|lower|normalize|transform|calculate|calc|build)_"
    r"[A-Za-z0-9_]*(?:layout|stride|strides|tail|tails|quant|tile|tile_count|descriptor|geometry)"
    r"[A-Za-z0-9_]*"
    r"|(?:layout|stride|tail|quant)_(?:normalize|derive|lower|convert|transform|build))\b"
)

_OVERLAP_MEASURED_NAME = "hardware_overlap_measured"
_OVERLAP_TRUE_RE = re.compile(
    r"""(?:["']hardware_overlap_measured["']|\bhardware_overlap_measured\b)"""
    r"""\s*\]?\s*(?::|=)\s*(?:True|true)\b"""
    r"""|\bassertTrue\s*\([^\n]*\bhardware_overlap_measured\b"""
    r"""|\bassert(?:True|Is)\s*\([^\n]*\bhardware_overlap_measured\b[^\n]*\b(?:True|true)\b"""
    r"""|\bassert\b[^\n]*\bhardware_overlap_measured\b[^\n]*\bis\s+(?:True|true)\b"""
)
_OVERLAP_FALSE_RE = re.compile(
    r"""(?:["']hardware_overlap_measured["']|\bhardware_overlap_measured\b)"""
    r"""\s*\]?\s*(?::|=)\s*(?:False|false)\b"""
)

# Phase 4 Clean-Build v6-Only Static Rules ---------------------------------------------------------

_PHASE4_V6_ONLY_SCAN_PREFIXES = (
    "compiler/", "core/", "soc/", "software/", "driver/", "frontend/",
    "adapters/", "targets/", "deploy/", "bench/", "demo/", "tools/",
    "spec/", "firmware/",
)
_PHASE4_V6_ONLY_ROOT_FILES = frozenset({
    "common.py", "setup.py", "__init__.py", "pyproject.toml",
})
_PHASE4_V6_ONLY_SCAN_SUFFIXES = frozenset({
    ".py", ".c", ".h", ".cpp", ".cc", ".cxx", ".hpp", ".sh", ".mk", ".ld",
    ".toml", ".json", ".yaml", ".yml",
})
_PHASE4_V6_ONLY_EXCLUDED_PREFIXES = (
    "test/", "doc/", "docs/", "build/",
)
_LEGACY_VERSION_MIN_RE = re.compile(
    r"\b(?:(?:LITENPU_)?PKG_ABI_VERSION_MIN(?:_SUPPORTED)?|pkg_abi_version_min)\b"
)
_LEGACY_V5_PACKAGE_SURFACE_RE = re.compile(
    r"\b(?:PackageHeader|serialize_package|package_trailer_layout|"
    r"package_expected_bytes|package_trailer_offset|"
    r"pack_package_io_bindings|unpack_package_io_bindings|"
    r"litenpu_pkg_layout64|litenpu_pkg_header_t|litenpu_layer_desc_t|"
    r"litenpu_pkg_io_binding_t|LITENPU_PKG_HEADER_BYTES|"
    r"LITENPU_LAYER_DESC_BYTES|LITENPU_PKG_IO_BINDING_BYTES)\b"
)
# The opaque forward typedef retained only as a compile placeholder for legacy
# cmd_builder prototypes is not a v5 layout/reader use; any real definition or
# field/parameter use of `litenpu_layer_desc_t` remains rejected.
_OPAQUE_LEGACY_LAYER_FWD_TYPEDEF_RE = re.compile(
    r"^\s*typedef\s+struct\s+[A-Za-z_][A-Za-z0-9_]*\s+litenpu_layer_desc_t\s*;\s*$"
)

# Frozen C CPU Fallback Surface (P3.S2) ------------------------------------------------------------
# Exact whitelists for the four frozen CPU fallback/step modules.  These are intentionally
# closed sets: adding an op case/branch/token, a new file matching the frozen prefixes under
# `driver/`, or a new top-level function/export requires an explicit exception ADR/user
# approval and an intentional update here (never a baseline exception).

CPU_FALLBACK_FROZEN_FILES = (
    "driver/common/litenpu_cpu_fallback.c",
    "driver/common/litenpu_cpu_fallback_ops.c",
    "driver/common/litenpu_cpu_step.c",
    "driver/common/litenpu_cpu_step_helpers.c",
)
CPU_FALLBACK_FROZEN_FILE_SET = frozenset(CPU_FALLBACK_FROZEN_FILES)
CPU_FALLBACK_FILE_PREFIXES = ("litenpu_cpu_fallback", "litenpu_cpu_step")

CPU_FALLBACK_FROZEN_CF_EXEC_CASES = (
    "LITENPU_OP_ARGMAX",
    "LITENPU_OP_AVGPOOL2D",
    "LITENPU_OP_BATCHED_MATMUL",
    "LITENPU_OP_CONCAT",
    "LITENPU_OP_CONV2D",
    "LITENPU_OP_CONV_TRANSPOSE2D",
    "LITENPU_OP_DEPTHWISE_CONV2D",
    "LITENPU_OP_DEPTH_TO_SPACE",
    "LITENPU_OP_ELEMWISE_ADD",
    "LITENPU_OP_ELEMWISE_MUL",
    "LITENPU_OP_FLATTEN_RESHAPE",
    "LITENPU_OP_GATHER",
    "LITENPU_OP_GEMM",
    "LITENPU_OP_GLOBAL_AVGPOOL2D",
    "LITENPU_OP_GLOBAL_MAXPOOL2D",
    "LITENPU_OP_GROUPNORM",
    "LITENPU_OP_LAYERNORM",
    "LITENPU_OP_LUT_ACT",
    "LITENPU_OP_MAXPOOL2D",
    "LITENPU_OP_NOP",
    "LITENPU_OP_PAD",
    "LITENPU_OP_PRELU",
    "LITENPU_OP_REDUCE_OP",
    "LITENPU_OP_RESIZE_BILINEAR",
    "LITENPU_OP_RESIZE_NEAREST",
    "LITENPU_OP_RMSNORM",
    "LITENPU_OP_SLICE",
    "LITENPU_OP_SOFTMAX",
    "LITENPU_OP_TRANSPOSE_2D",
    "LITENPU_OP_WHERE_SELECT",
)

CPU_FALLBACK_FROZEN_CS_BUILD_DESC_CASES = (
    "LITENPU_OP_AVGPOOL2D",
    "LITENPU_OP_BATCHED_MATMUL",
    "LITENPU_OP_CONCAT",
    "LITENPU_OP_CONV2D",
    "LITENPU_OP_CONV_TRANSPOSE2D",
    "LITENPU_OP_DEPTHWISE_CONV2D",
    "LITENPU_OP_DEPTH_TO_SPACE",
    "LITENPU_OP_ELEMWISE_ADD",
    "LITENPU_OP_ELEMWISE_MUL",
    "LITENPU_OP_GATHER",
    "LITENPU_OP_GEMM",
    "LITENPU_OP_GLOBAL_AVGPOOL2D",
    "LITENPU_OP_GLOBAL_MAXPOOL2D",
    "LITENPU_OP_GROUPNORM",
    "LITENPU_OP_LAYERNORM",
    "LITENPU_OP_LUT_ACT",
    "LITENPU_OP_MAXPOOL2D",
    "LITENPU_OP_PAD",
    "LITENPU_OP_PRELU",
    "LITENPU_OP_REDUCE_OP",
    "LITENPU_OP_RESIZE_BILINEAR",
    "LITENPU_OP_RESIZE_NEAREST",
    "LITENPU_OP_RMSNORM",
    "LITENPU_OP_SLICE",
    "LITENPU_OP_SOFTMAX",
    "LITENPU_OP_TRANSPOSE_2D",
    "LITENPU_OP_WHERE_SELECT",
)

# Exact per-token occurrence counts over the entire `cs_build_desc_impl` body (52 tokens,
# 30 unique ops: the 27 switch cases plus NOP/QUANTIZE_INPUT/DEQUANTIZE_OUTPUT in the
# pre-switch op-type chain and existing condition references).
CPU_FALLBACK_FROZEN_CS_BUILD_DESC_OP_COUNTS = {
    "LITENPU_OP_AVGPOOL2D": 1,
    "LITENPU_OP_BATCHED_MATMUL": 3,
    "LITENPU_OP_CONCAT": 1,
    "LITENPU_OP_CONV2D": 8,
    "LITENPU_OP_CONV_TRANSPOSE2D": 2,
    "LITENPU_OP_DEPTHWISE_CONV2D": 1,
    "LITENPU_OP_DEPTH_TO_SPACE": 1,
    "LITENPU_OP_DEQUANTIZE_OUTPUT": 1,
    "LITENPU_OP_ELEMWISE_ADD": 3,
    "LITENPU_OP_ELEMWISE_MUL": 3,
    "LITENPU_OP_GATHER": 2,
    "LITENPU_OP_GEMM": 4,
    "LITENPU_OP_GLOBAL_AVGPOOL2D": 1,
    "LITENPU_OP_GLOBAL_MAXPOOL2D": 1,
    "LITENPU_OP_GROUPNORM": 1,
    "LITENPU_OP_LAYERNORM": 1,
    "LITENPU_OP_LUT_ACT": 1,
    "LITENPU_OP_MAXPOOL2D": 1,
    "LITENPU_OP_NOP": 1,
    "LITENPU_OP_PAD": 1,
    "LITENPU_OP_PRELU": 1,
    "LITENPU_OP_QUANTIZE_INPUT": 1,
    "LITENPU_OP_REDUCE_OP": 1,
    "LITENPU_OP_RESIZE_BILINEAR": 1,
    "LITENPU_OP_RESIZE_NEAREST": 1,
    "LITENPU_OP_RMSNORM": 1,
    "LITENPU_OP_SLICE": 1,
    "LITENPU_OP_SOFTMAX": 1,
    "LITENPU_OP_TRANSPOSE_2D": 1,
    "LITENPU_OP_WHERE_SELECT": 5,
}

CPU_FALLBACK_FROZEN_CS_VALIDATE_CASES = (
    "LITENPU_OP_ARGMAX",
    "LITENPU_OP_AVGPOOL2D",
    "LITENPU_OP_BATCHED_MATMUL",
    "LITENPU_OP_CONCAT",
    "LITENPU_OP_CONV2D",
    "LITENPU_OP_CONV_TRANSPOSE2D",
    "LITENPU_OP_DEPTHWISE_CONV2D",
    "LITENPU_OP_DEPTH_TO_SPACE",
    "LITENPU_OP_ELEMWISE_ADD",
    "LITENPU_OP_ELEMWISE_MUL",
    "LITENPU_OP_GATHER",
    "LITENPU_OP_GEMM",
    "LITENPU_OP_GLOBAL_AVGPOOL2D",
    "LITENPU_OP_GLOBAL_MAXPOOL2D",
    "LITENPU_OP_GROUPNORM",
    "LITENPU_OP_LAYERNORM",
    "LITENPU_OP_LUT_ACT",
    "LITENPU_OP_MAXPOOL2D",
    "LITENPU_OP_NOP",
    "LITENPU_OP_PAD",
    "LITENPU_OP_PRELU",
    "LITENPU_OP_REDUCE_OP",
    "LITENPU_OP_RESIZE_BILINEAR",
    "LITENPU_OP_RESIZE_NEAREST",
    "LITENPU_OP_RMSNORM",
    "LITENPU_OP_SOFTMAX",
    "LITENPU_OP_TRANSPOSE_2D",
    "LITENPU_OP_WHERE_SELECT",
)

# Exact per-token occurrence counts over the entire `cs_validate_operands` body (34 tokens,
# 28 unique ops; condition references only repeat existing switch case tokens).
CPU_FALLBACK_FROZEN_CS_VALIDATE_OP_COUNTS = {
    "LITENPU_OP_ARGMAX": 1,
    "LITENPU_OP_AVGPOOL2D": 1,
    "LITENPU_OP_BATCHED_MATMUL": 1,
    "LITENPU_OP_CONCAT": 1,
    "LITENPU_OP_CONV2D": 3,
    "LITENPU_OP_CONV_TRANSPOSE2D": 1,
    "LITENPU_OP_DEPTHWISE_CONV2D": 1,
    "LITENPU_OP_DEPTH_TO_SPACE": 1,
    "LITENPU_OP_ELEMWISE_ADD": 1,
    "LITENPU_OP_ELEMWISE_MUL": 2,
    "LITENPU_OP_GATHER": 1,
    "LITENPU_OP_GEMM": 2,
    "LITENPU_OP_GLOBAL_AVGPOOL2D": 1,
    "LITENPU_OP_GLOBAL_MAXPOOL2D": 2,
    "LITENPU_OP_GROUPNORM": 1,
    "LITENPU_OP_LAYERNORM": 1,
    "LITENPU_OP_LUT_ACT": 1,
    "LITENPU_OP_MAXPOOL2D": 2,
    "LITENPU_OP_NOP": 1,
    "LITENPU_OP_PAD": 1,
    "LITENPU_OP_PRELU": 1,
    "LITENPU_OP_REDUCE_OP": 1,
    "LITENPU_OP_RESIZE_BILINEAR": 1,
    "LITENPU_OP_RESIZE_NEAREST": 1,
    "LITENPU_OP_RMSNORM": 1,
    "LITENPU_OP_SOFTMAX": 1,
    "LITENPU_OP_TRANSPOSE_2D": 1,
    "LITENPU_OP_WHERE_SELECT": 1,
}

# Per-file allowed `LITENPU_OP_*` token sets outside the individually frozen dispatch bodies.
CPU_FALLBACK_FROZEN_FILE_OPS = {
    "driver/common/litenpu_cpu_fallback.c": frozenset(
        CPU_FALLBACK_FROZEN_CF_EXEC_CASES
    ),
    "driver/common/litenpu_cpu_fallback_ops.c": frozenset(),
    "driver/common/litenpu_cpu_step.c": frozenset(
        (*CPU_FALLBACK_FROZEN_CF_EXEC_CASES,
         "LITENPU_OP_QUANTIZE_INPUT",
         "LITENPU_OP_DEQUANTIZE_OUTPUT")
    ),
    "driver/common/litenpu_cpu_step_helpers.c": frozenset({
        "LITENPU_OP_AVGPOOL2D",
        "LITENPU_OP_CONV2D",
        "LITENPU_OP_DEPTHWISE_CONV2D",
        "LITENPU_OP_FLATTEN_RESHAPE",
        "LITENPU_OP_MAXPOOL2D",
        "LITENPU_OP_SLICE",
    }),
}

CPU_FALLBACK_FROZEN_EXPORTS = {
    "driver/common/litenpu_cpu_fallback.c": frozenset({
        "cf_decode_elem",
        "cf_decode_group_param_u16",
        "cf_decode_nibble_s4",
        "cf_exec_op_with_layout",
        "cf_get_epi",
        "cf_is_valid_act_dtype",
        "cf_is_valid_w_dtype",
        "cf_is_w4_dtype",
        "cf_isqrt_u64",
        "cf_load_epilogue",
        "cf_load_le32",
        "cf_memcpy",
        "cf_memset",
        "cf_out_tail_byte",
        "cf_requantize_scalar",
        "cf_requantize_to_byte",
        "cf_setup_out_quant",
        "cf_store_le32",
        "cf_udiv64",
        "litenpu_cpu_compact_rows_inplace",
        "litenpu_cpu_dequantize_f32",
        "litenpu_cpu_exec_op",
        "litenpu_cpu_pad_2d",
        "litenpu_cpu_quantize_f32",
    }),
    "driver/common/litenpu_cpu_fallback_ops.c": frozenset({
        "cf_effective_pre_dt",
        "cf_exec_argmax",
        "cf_exec_concat",
        "cf_exec_conv_transpose2d",
        "cf_exec_depth_to_space",
        "cf_exec_flatten_reshape",
        "cf_exec_groupnorm",
        "cf_exec_norm",
        "cf_exec_pad",
        "cf_exec_prelu",
        "cf_exec_reduce_op",
        "cf_exec_resize_bilinear",
        "cf_exec_resize_nearest",
        "cf_exec_slice",
        "cf_exec_softmax",
        "cf_exec_where_select",
    }),
    "driver/common/litenpu_cpu_step.c": frozenset({
        "litenpu_cpu_exec_prepare_layout",
        "litenpu_cpu_step_build_desc",
        "litenpu_cpu_step_exec",
        "litenpu_cpu_step_flatten_in_place_identity",
    }),
    "driver/common/litenpu_cpu_step_helpers.c": frozenset({
        "cs_check_epi_common",
        "cs_check_rows",
        "cs_check_span",
        "cs_check_weights",
        "cs_exec_flatten",
        "cs_exec_quant_boundary",
        "cs_exec_slice",
        "cs_flatten_identity_view",
        "cs_i8_from_u8",
        "cs_lut_ptr",
        "cs_mul_u32",
        "cs_mul_u32_3",
        "cs_ptr_at",
        "cs_resolve_operand_layout",
        "cs_unpack_kernel_5b",
        "cs_zero",
    }),
}

CPU_FALLBACK_FROZEN_STATIC_FUNCTIONS = {
    "driver/common/litenpu_cpu_fallback.c": frozenset({
        "cf_exec_avgpool2d",
        "cf_exec_bmm",
        "cf_exec_conv2d",
        "cf_exec_dwconv2d",
        "cf_exec_elemwise",
        "cf_exec_gather",
        "cf_exec_gemm",
        "cf_exec_lut_act",
        "cf_exec_maxpool2d",
        "cf_exec_transpose2d",
        "cf_load_le16",
        "cf_read_packed_w_diff_and_mult",
        "cf_read_raw_w_diff",
        "cf_sdiv64",
    }),
    "driver/common/litenpu_cpu_fallback_ops.c": frozenset({
        "cf_reflect_coord",
        "cf_resize_coord_q16",
        "cf_softmax_exp_q16",
    }),
    "driver/common/litenpu_cpu_step.c": frozenset({
        "cs_bcast_rows_cols",
        "cs_build_desc_impl",
        "cs_validate_operands",
    }),
    "driver/common/litenpu_cpu_step_helpers.c": frozenset({
        "cs_desc_shape_from_raw",
        "cs_flatten_layouts_identical",
        "cs_rd_le16",
        "cs_rd_le32",
        "cs_rd_le64",
        "cs_slot_lookup",
        "cs_step_access_span_len",
        "cs_step_require_access",
    }),
}


@dataclass(frozen=True)
class Violation:
    rule: str
    path: str
    line: int
    symbol: str
    message: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule": self.rule,
            "path": self.path,
            "line": int(self.line),
            "symbol": self.symbol,
            "message": self.message,
        }

    def sort_key(self) -> tuple[str, int, str, str, str]:
        # Total deterministic order: include message as a tiebreaker so distinct
        # findings sharing (path, line, rule, symbol) never depend on set/hash order.
        return (self.path, self.line, self.rule, self.symbol, self.message)


@dataclass
class CheckResult:
    findings: list[Violation]
    baselined: list[Violation]
    non_baselined: list[Violation]

    @property
    def ok(self) -> bool:
        return not self.non_baselined

    def source_list_duplicates(self) -> list[Violation]:
        return [v for v in self.findings if v.rule == RULE_SOURCE_LIST_DUPLICATE]

    def summary(self) -> dict[str, Any]:
        by_rule_all: dict[str, int] = {}
        by_rule_baselined: dict[str, int] = {}
        by_rule_non_baselined: dict[str, int] = {}
        for v in self.findings:
            by_rule_all[v.rule] = by_rule_all.get(v.rule, 0) + 1
        for v in self.baselined:
            by_rule_baselined[v.rule] = by_rule_baselined.get(v.rule, 0) + 1
        for v in self.non_baselined:
            by_rule_non_baselined[v.rule] = by_rule_non_baselined.get(v.rule, 0) + 1
        return {
            "ok": self.ok,
            "total_findings": len(self.findings),
            "baselined": len(self.baselined),
            "non_baselined": len(self.non_baselined),
            "by_rule": dict(sorted(by_rule_all.items())),
            "by_rule_baselined": dict(sorted(by_rule_baselined.items())),
            "by_rule_non_baselined": dict(sorted(by_rule_non_baselined.items())),
        }

    def to_dict(self) -> dict[str, Any]:
        baselined_ids = {id(v) for v in self.baselined}
        return {
            "summary": self.summary(),
            "non_baselined": [v.to_dict() for v in self.non_baselined],
            "baselined": [v.to_dict() for v in self.baselined],
            "source_list_duplicates": [
                {
                    "path": v.path,
                    "line": v.line,
                    "symbol": v.symbol,
                    "baselined": id(v) in baselined_ids,
                }
                for v in self.source_list_duplicates()
            ],
        }


# Baseline Handling --------------------------------------------------------------------------------

def load_baseline(repo_root: Path = REPO_ROOT, path: Path | None = None) -> dict[str, Any]:
    baseline_path = path if path is not None else (Path(repo_root) / BASELINE_REL)
    if not baseline_path.is_file():
        return {"exceptions": []}
    data = json.loads(baseline_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Malformed baseline file {baseline_path}: expected JSON object.")
    data.setdefault("exceptions", [])
    return data


def _baseline_entry_matches(entry: dict[str, Any], violation: Violation) -> bool:
    if entry.get("rule") != violation.rule:
        return False
    if entry.get("path") != violation.path:
        return False
    if entry.get("match") == violation.symbol:
        return True
    matches = entry.get("matches")
    return isinstance(matches, list) and violation.symbol in [str(m) for m in matches]


def classify_findings(
    findings: Iterable[Violation], baseline: dict[str, Any]
) -> tuple[list[Violation], list[Violation]]:
    exceptions = baseline.get("exceptions", [])
    baselined: list[Violation] = []
    non_baselined: list[Violation] = []
    for v in findings:
        if any(_baseline_entry_matches(e, v) for e in exceptions if isinstance(e, dict)):
            baselined.append(v)
        else:
            non_baselined.append(v)
    return baselined, non_baselined


# File Discovery -----------------------------------------------------------------------------------

def _walk_files(root: Path) -> list[str]:
    files: list[str] = []
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(root).as_posix()
        parts = Path(rel).parts
        if any(part in _EXCLUDED_DIRS for part in parts):
            continue
        if rel.startswith(_EXCLUDED_REL_PREFIXES):
            continue
        files.append(rel)
    return files


def list_working_files(root: Path = REPO_ROOT, *, use_git: bool | None = None) -> list[str]:
    """Return repo-relative source files (tracked + untracked non-ignored when git is available)."""
    root = Path(root)
    if use_git is None:
        use_git = (root / ".git").exists()
    if use_git:
        try:
            out = subprocess.check_output(
                ["git", "-C", str(root), "ls-files", "--cached", "--others", "--exclude-standard"],
                text=True,
                stderr=subprocess.DEVNULL,
            )
            files: list[str] = []
            for rel in sorted(set(out.splitlines())):
                rel = rel.strip()
                if not rel:
                    continue
                if rel.startswith(_EXCLUDED_REL_PREFIXES):
                    continue
                if not (root / rel).is_file():
                    continue
                files.append(rel)
            return files
        except (OSError, subprocess.CalledProcessError):
            pass
    return _walk_files(root)


def _is_text_source_file(rel: str) -> bool:
    p = Path(rel)
    if p.name in _TEXT_NAMES:
        return True
    if p.suffix in _SOURCE_EXTENSIONS:
        return True
    if p.name.startswith("env."):
        return True
    return False


# Python Import Boundary Scanner -------------------------------------------------------------------

def _canonical_module(module: str) -> str:
    if not module:
        return ""
    if module == "litenpu" or module.startswith("litenpu."):
        return module
    first = module.split(".", 1)[0]
    if first in TOP_LEVEL_PACKAGES:
        return "litenpu." + module
    return module


def _module_matches_prefix(module: str, prefixes: Iterable[str]) -> str | None:
    for prefix in prefixes:
        if module == prefix or module.startswith(prefix + "."):
            return prefix
    return None


def _resolve_import_from_targets(rel_path: str, node: ast.ImportFrom) -> list[tuple[str, str]]:
    """Return `(display_target, canonical_target)` pairs imported by an `ImportFrom` node."""
    targets: list[tuple[str, str]] = []
    if node.level == 0:
        raw_base = node.module or ""
        canon_base = _canonical_module(raw_base)
        if raw_base:
            targets.append((raw_base, canon_base))
        package_like = raw_base in ("litenpu", "") or canon_base == "litenpu"
        if package_like:
            for alias in node.names:
                if alias.name in TOP_LEVEL_PACKAGES:
                    targets.append((f"{raw_base}.{alias.name}" if raw_base else alias.name,
                                    f"litenpu.{alias.name}"))
        return targets

    file_parts = list(Path(rel_path).parts)
    pkg_parts = ["litenpu", *file_parts[:-1]]
    up = max(0, node.level - 1)
    if up:
        if up >= len(pkg_parts):
            pkg_parts = []
        else:
            pkg_parts = pkg_parts[:-up]
    base_parts = list(pkg_parts)
    if node.module:
        base_parts.extend(node.module.split("."))
    raw_base = "." * node.level + (node.module or "")
    canon_base = ".".join(part for part in base_parts if part)
    if canon_base:
        targets.append((raw_base, _canonical_module(canon_base)))
    if canon_base == "litenpu":
        for alias in node.names:
            if alias.name in TOP_LEVEL_PACKAGES:
                targets.append((f"{raw_base}.{alias.name}", f"litenpu.{alias.name}"))
    return targets


def _string_prefix_expr(node: ast.AST) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        parts: list[str] = []
        for value in node.values:
            if isinstance(value, ast.Constant) and isinstance(value.value, str):
                parts.append(value.value)
            else:
                break
        return "".join(parts) if parts else None
    return None


def _scan_python_import_rules(rel_path: str, line: int, raw_target: str, canon_target: str) -> list[Violation]:
    out: list[Violation] = []
    parts = Path(rel_path).parts
    top = parts[0] if parts else ""

    if top == "compiler":
        matched = _module_matches_prefix(canon_target, COMPILER_FORBIDDEN_PREFIXES)
        if matched:
            out.append(Violation(
                rule=RULE_COMPILER_RUNTIME_IMPORT,
                path=rel_path,
                line=line,
                symbol=canon_target,
                message=f"compiler must not import runtime/backend/test module {raw_target!r} ({matched})",
            ))

    if top == "targets":
        matched = _module_matches_prefix(canon_target, TARGETS_FORBIDDEN_DEPENDENCY_PREFIXES)
        if matched:
            out.append(Violation(
                rule=RULE_TARGETS_DEPENDENCY,
                path=rel_path,
                line=line,
                symbol=canon_target,
                message=(
                    f"targets must not depend on compiler/deploy/bench/test/driver/adapter "
                    f"module {raw_target!r} ({matched})"
                ),
            ))

    if top in TARGETS_SCAN_DIRS or len(parts) == 1:
        if _module_matches_prefix(canon_target, ("litenpu.targets",)):
            out.append(Violation(
                rule=RULE_TARGETS_IMPORT_BOUNDARY,
                path=rel_path,
                line=line,
                symbol=canon_target,
                message=f"downstream module must not import board targets: {raw_target!r}",
            ))

    if top in PRODUCTION_DIRS or (len(parts) == 1 and Path(rel_path).suffix == ".py"):
        if _module_matches_prefix(canon_target, ("litenpu.test",)):
            out.append(Violation(
                rule=RULE_PRODUCTION_TEST_IMPORT,
                path=rel_path,
                line=line,
                symbol=canon_target,
                message=f"production package must not import test modules: {raw_target!r}",
            ))

    if rel_path in ORACLE_MODULE_RELS:
        matched_oracle = _module_matches_prefix(canon_target, ORACLE_FORBIDDEN_PREFIXES)
        if matched_oracle:
            out.append(Violation(
                rule=RULE_ORACLE_INDEPENDENCE_IMPORT,
                path=rel_path,
                line=line,
                symbol=canon_target,
                message=(
                    f"clean-room v6 oracle {rel_path} must not import "
                    f"plan/layout/pass/emitter/packer/diagnostics/onnx/runtime module "
                    f"{raw_target!r} ({matched_oracle})"
                ),
            ))
    return out


def _oracle_import_from_base(rel_path: str, node: ast.ImportFrom) -> str:
    """Resolve an ImportFrom node's canonical base module (handles absolute + relative)."""
    resolved = _resolve_import_from_targets(rel_path, node)
    return resolved[0][1] if resolved else ""


def _oracle_is_tracked_module_path(path: str) -> bool:
    """Return True for litenpu package/module paths and forbidden module prefixes."""
    return (
        path == "litenpu"
        or path.startswith("litenpu.")
        or _module_matches_prefix(path, ORACLE_FORBIDDEN_PREFIXES) is not None
    )


def _oracle_is_private_math_path(path: str) -> bool:
    return path == "litenpu.compiler.emulator_math" or path.startswith(
        "litenpu.compiler.emulator_math."
    )


def _oracle_module_bindings(rel_path: str, tree: ast.AST) -> dict[str, str]:
    """Collect simple local names bound to module paths relevant to the oracle guard."""
    bindings: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                canon = _canonical_module(alias.name)
                if alias.asname:
                    if _oracle_is_tracked_module_path(canon):
                        bindings[alias.asname] = canon
                else:
                    root = alias.name.split(".", 1)[0]
                    canon_root = _canonical_module(root)
                    if _oracle_is_tracked_module_path(canon_root):
                        bindings[root] = canon_root
        elif isinstance(node, ast.ImportFrom):
            base = _oracle_import_from_base(rel_path, node)
            for alias in node.names:
                if alias.name == "*":
                    continue
                local = alias.asname or alias.name
                candidate = f"{base}.{alias.name}" if base else alias.name
                if base in ("litenpu.common", "litenpu.compiler.emulator_math", "litenpu.compiler._plan_contract_gen"):
                    # Direct pure-symbol / private-helper imports are not module aliases.
                    continue
                if base == "litenpu":
                    if alias.name in ("common", "compiler") or alias.name in TOP_LEVEL_PACKAGES:
                        bindings[local] = candidate
                    continue
                if base == "litenpu.compiler":
                    # emulator_math is allowed private module; all others tracked for rejection.
                    bindings[local] = candidate
                    continue
                if base.startswith("litenpu."):
                    bindings[local] = candidate
                    continue
                if _oracle_is_tracked_module_path(candidate):
                    bindings[local] = candidate
    return bindings


def _oracle_attr_chain(node: ast.AST) -> tuple[str, list[str]] | None:
    """Return `(root_name, [attrs...])` for a Name-rooted Attribute chain."""
    attrs: list[str] = []
    cur = node
    while isinstance(cur, ast.Attribute):
        attrs.append(cur.attr)
        cur = cur.value
    if not isinstance(cur, ast.Name):
        return None
    attrs.reverse()
    return cur.id, attrs


def _oracle_is_getattr_call(node: ast.Call) -> bool:
    func = node.func
    return (
        (isinstance(func, ast.Name) and func.id == "getattr")
        or (isinstance(func, ast.Attribute) and func.attr == "getattr")
    )


def _oracle_alias_path(node: ast.AST, bindings: dict[str, str]) -> str | None:
    """Resolve a module alias or attribute chain rooted at a bound module alias."""
    if isinstance(node, ast.Name):
        return bindings.get(node.id)
    chain = _oracle_attr_chain(node)
    if chain is None:
        return None
    root, attrs = chain
    base = bindings.get(root)
    if base is None:
        return None
    return ".".join([base, *attrs]) if attrs else base


def _scan_oracle_shared_symbols(rel_path: str, tree: ast.AST) -> list[Violation]:
    """Forbid shared math/forbidden-module/dynamic-execution shortcuts in clean-room oracle modules.

    Enforces the pure-symbol allowlist for direct imports from `litenpu.common` /
    `litenpu`, tracks ALL module aliases/chains rooted at `litenpu` package prefixes
    (e.g. `litenpu.compiler`, `litenpu.common`, private `litenpu.compiler.emulator_math`)
    and forbidden module prefixes, restricts alias attribute/bare/getattr access, and
    rejects dynamic execution/import constructs (`eval`/`exec`/`compile`/`__import__`/
    `import_module`/`importlib`/`builtins`).
    """
    findings: list[Violation] = []
    bindings = _oracle_module_bindings(rel_path, tree)
    parents: dict[ast.AST, ast.AST] = {}
    for parent_node in ast.walk(tree):
        for child in ast.iter_child_nodes(parent_node):
            parents[child] = parent_node

    def emit(rule: str, line: int, symbol: str, message: str) -> None:
        findings.append(Violation(
            rule=rule,
            path=rel_path,
            line=int(line),
            symbol=str(symbol),
            message=message,
        ))

    common_or_litenpu = ("litenpu", "litenpu.common")

    def chain_findings(line: int, base: str, attrs: list[str]) -> list[tuple[str, str, str]]:
        out: list[tuple[str, str, str]] = []
        # Any attribute access rooted at a non-allowed litenpu module or forbidden module fails.
        if base.startswith("litenpu.") and (
            base not in ORACLE_ALLOWED_MODULE_PATHS
            and not _oracle_is_private_math_path(base)
        ):
            sym = f"{base}.{attrs[0]}" if attrs else base
            out.append((
                RULE_ORACLE_INDEPENDENCE_IMPORT,
                sym,
                f"clean-room v6 oracle {rel_path} must not access non-oracle litenpu "
                f"module {base!r}",
            ))
            return out
        matched_base = _module_matches_prefix(base, ORACLE_FORBIDDEN_PREFIXES)
        if matched_base is not None:
            sym = f"{base}.{attrs[0]}" if attrs else base
            out.append((
                RULE_ORACLE_INDEPENDENCE_IMPORT,
                sym,
                f"clean-room v6 oracle {rel_path} must not access forbidden module "
                f"{base!r} ({matched_base})",
            ))
            return out
        current = base
        for attr in attrs:
            next_path = f"{current}.{attr}" if current else attr
            matched = _module_matches_prefix(next_path, ORACLE_FORBIDDEN_PREFIXES)
            if matched:
                out.append((
                    RULE_ORACLE_INDEPENDENCE_IMPORT,
                    next_path,
                    f"clean-room v6 oracle {rel_path} must not access forbidden module "
                    f"{next_path!r} ({matched})",
                ))
                return out
            if current == "litenpu.common":
                if attr not in ORACLE_ALLOWED_COMMON_SYMBOLS:
                    out.append((
                        RULE_ORACLE_SHARED_MATH_SYMBOL,
                        attr,
                        f"clean-room v6 oracle {rel_path} must not access non-whitelisted "
                        f"litenpu.common symbol {attr!r} (only pure constants/enums/data "
                        "structures are allowed)",
                    ))
                return out
            if current == "litenpu":
                if next_path == "litenpu.common":
                    current = next_path
                    continue
                if next_path == "litenpu.compiler":
                    current = next_path
                    continue
                if attr in ORACLE_ALLOWED_COMMON_SYMBOLS:
                    return out
                out.append((
                    RULE_ORACLE_SHARED_MATH_SYMBOL,
                    attr,
                    f"clean-room v6 oracle {rel_path} must not access non-whitelisted "
                    f"litenpu symbol {attr!r} (top-level re-export; only pure "
                    "constants/enums/data structures are allowed)",
                ))
                return out
            if current == "litenpu.compiler":
                if next_path == "litenpu.compiler.emulator_math" or next_path in ORACLE_ALLOWED_MODULE_PATHS:
                    current = next_path
                    continue
                out.append((
                    RULE_ORACLE_INDEPENDENCE_IMPORT,
                    next_path,
                    f"clean-room v6 oracle {rel_path} must not access non-oracle "
                    f"compiler module {next_path!r}",
                ))
                return out
            if _oracle_is_private_math_path(current):
                return out
            if current == PURE_GENERATED_ORACLE_MODULE:
                # Generated pure constants module: only direct LP_*/LITENPU_* constants.
                if not _oracle_generated_symbol_allowed(attr):
                    out.append((
                        RULE_ORACLE_SHARED_MATH_SYMBOL,
                        attr,
                        f"clean-room v6 oracle {rel_path} may access only generated "
                        f"LP_*/LITENPU_* constants on {current!r}, got {attr!r}",
                    ))
                return out
            if current.startswith("litenpu.") or _module_matches_prefix(
                current, ORACLE_FORBIDDEN_PREFIXES
            ) is not None:
                out.append((
                    RULE_ORACLE_INDEPENDENCE_IMPORT,
                    next_path,
                    f"clean-room v6 oracle {rel_path} must not access non-oracle/"
                    f"forbidden module {current!r}",
                ))
                return out
            current = next_path
        if current in ("litenpu", "litenpu.common"):
            out.append((
                RULE_ORACLE_SHARED_MATH_SYMBOL,
                current,
                f"clean-room v6 oracle {rel_path} must not leak the {current} module "
                "object; only direct allowlisted attribute access is permitted",
            ))
        elif current in ("litenpu.compiler", "litenpu.compiler.common"):
            out.append((
                RULE_ORACLE_INDEPENDENCE_IMPORT,
                current,
                f"clean-room v6 oracle {rel_path} must not leak the {current} module "
                "object; only litenpu.compiler.emulator_math access is permitted",
            ))
        return out

    # Imports: forbidden/non-oracle module imports, direct symbol imports, star imports.
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                canon = _canonical_module(alias.name)
                if canon.startswith("litenpu.") and (
                    canon not in ORACLE_ALLOWED_MODULE_PATHS
                    and not _oracle_is_private_math_path(canon)
                ):
                    if _module_matches_prefix(canon, ORACLE_FORBIDDEN_PREFIXES) is None:
                        emit(
                            RULE_ORACLE_INDEPENDENCE_IMPORT,
                            node.lineno,
                            canon,
                            f"clean-room v6 oracle {rel_path} must not import non-oracle "
                            f"litenpu module {canon!r}",
                        )
        elif isinstance(node, ast.ImportFrom):
            base_canon = _oracle_import_from_base(rel_path, node)
            mod = node.module or ""
            is_litenpu_base = base_canon == "litenpu" or base_canon.startswith("litenpu.")
            is_common_from = base_canon == "litenpu.common"
            is_top_litenpu_from = base_canon == "litenpu"
            if base_canon.startswith("litenpu.") and (
                base_canon not in ORACLE_ALLOWED_MODULE_PATHS
                and not _oracle_is_private_math_path(base_canon)
            ):
                if _module_matches_prefix(base_canon, ORACLE_FORBIDDEN_PREFIXES) is None:
                    emit(
                        RULE_ORACLE_INDEPENDENCE_IMPORT,
                        node.lineno,
                        base_canon,
                        f"clean-room v6 oracle {rel_path} must not import non-oracle "
                        f"litenpu module {base_canon!r}",
                    )
            if any(alias.name == "*" for alias in node.names) and (
                is_litenpu_base
                or _module_matches_prefix(base_canon, ORACLE_FORBIDDEN_PREFIXES) is not None
            ):
                emit(
                    RULE_ORACLE_SHARED_MATH_SYMBOL,
                    node.lineno,
                    "*",
                    f"clean-room v6 oracle {rel_path} must not star-import "
                    f"{base_canon!r}; only explicit pure constants/types or private "
                    "helpers are allowed",
                )
            for alias in node.names:
                if alias.name == "*":
                    continue
                if is_common_from:
                    if alias.name not in ORACLE_ALLOWED_COMMON_SYMBOLS:
                        emit(
                            RULE_ORACLE_SHARED_MATH_SYMBOL,
                            node.lineno,
                            alias.name,
                            f"clean-room v6 oracle {rel_path} must not import shared "
                            f"litenpu.common symbol {alias.name!r} (only pure "
                            "constants/enums/data structures are allowed)",
                        )
                elif is_top_litenpu_from:
                    if alias.name in ("common", "compiler"):
                        continue
                    if alias.name not in ORACLE_ALLOWED_COMMON_SYMBOLS:
                        emit(
                            RULE_ORACLE_SHARED_MATH_SYMBOL,
                            node.lineno,
                            alias.name,
                            f"clean-room v6 oracle {rel_path} must not import shared "
                            f"litenpu symbol {alias.name!r} (only pure constants/enums/"
                            "data structures are allowed)",
                        )
                elif base_canon == "litenpu.compiler":
                    candidate = f"{base_canon}.{alias.name}"
                    if alias.name == "emulator_math" or candidate in ORACLE_ALLOWED_MODULE_PATHS:
                        continue
                    if _module_matches_prefix(candidate, ORACLE_FORBIDDEN_PREFIXES) is None:
                        emit(
                            RULE_ORACLE_INDEPENDENCE_IMPORT,
                            node.lineno,
                            candidate,
                            f"clean-room v6 oracle {rel_path} must not import non-oracle "
                            f"compiler module/symbol {candidate!r}",
                        )
                    elif alias.name in ORACLE_FORBIDDEN_SHARED_SYMBOLS:
                        emit(
                            RULE_ORACLE_SHARED_MATH_SYMBOL,
                            node.lineno,
                            alias.name,
                            f"clean-room v6 oracle {rel_path} must not import shared "
                            f"math/packing/geometry symbol {alias.name!r} from {base_canon!r}",
                        )
                elif base_canon == "litenpu.compiler.emulator_math":
                    continue
                elif base_canon == PURE_GENERATED_ORACLE_MODULE:
                    if not _oracle_generated_symbol_allowed(alias.name):
                        emit(
                            RULE_ORACLE_SHARED_MATH_SYMBOL,
                            node.lineno,
                            alias.name,
                            f"clean-room v6 oracle {rel_path} may import only generated "
                            f"LP_*/LITENPU_* constants from {base_canon!r}, got {alias.name!r}",
                        )
                else:
                    if (
                        alias.name in ORACLE_FORBIDDEN_SHARED_SYMBOLS
                        and base_canon != "litenpu.compiler.emulator_math"
                    ):
                        emit(
                            RULE_ORACLE_SHARED_MATH_SYMBOL,
                            node.lineno,
                            alias.name,
                            f"clean-room v6 oracle {rel_path} must not import shared "
                            f"math/packing/geometry symbol {alias.name!r} from {base_canon!r}",
                        )
        elif isinstance(node, ast.Name) and node.id in ORACLE_FORBIDDEN_DYNAMIC_NAMES:
            emit(
                RULE_ORACLE_INDEPENDENCE_IMPORT,
                node.lineno,
                node.id,
                f"clean-room v6 oracle {rel_path} must not use dynamic execution/import "
                f"identifier {node.id!r}",
            )
        elif isinstance(node, ast.Attribute):
            if node.attr in ORACLE_FORBIDDEN_DYNAMIC_NAMES:
                emit(
                    RULE_ORACLE_INDEPENDENCE_IMPORT,
                    node.lineno,
                    node.attr,
                    f"clean-room v6 oracle {rel_path} must not use dynamic execution/import "
                    f"attribute {node.attr!r}",
                )
            chain = _oracle_attr_chain(node)
            parent = parents.get(node)
            is_inner_attr = isinstance(parent, ast.Attribute) and parent.value is node
            root_base = bindings.get(chain[0]) if chain is not None else None
            is_module_alias_chain = (
                chain is not None
                and root_base is not None
                and _oracle_is_tracked_module_path(root_base)
            )
            if not is_inner_attr and is_module_alias_chain:
                assert chain is not None and root_base is not None
                for rule, symbol, message in chain_findings(
                    node.lineno, root_base, chain[1]
                ):
                    emit(rule, node.lineno, symbol, message)
            # Defense-in-depth literal attribute-name guard (skip tracked module alias
            # chains, which are handled by alias analysis above).
            own_private_chain = (
                chain is not None
                and root_base is not None
                and _oracle_is_private_math_path(root_base)
            )
            if not is_module_alias_chain and not own_private_chain:
                if node.attr in ORACLE_FORBIDDEN_SHARED_SYMBOLS:
                    emit(
                        RULE_ORACLE_SHARED_MATH_SYMBOL,
                        node.lineno,
                        node.attr,
                        f"clean-room v6 oracle {rel_path} must not reference shared "
                        f"math/packing/geometry symbol {node.attr!r}",
                    )
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            parent = parents.get(node)
            # Avoid duplicate same-node findings when this literal is the attribute
            # name of a getattr() call already rejected by the alias-aware getattr
            # guard below (which preserves full detection for allowed/disallowed and
            # dynamic attribute names).
            handled_getattr_arg = False
            if (
                isinstance(parent, ast.Call)
                and _oracle_is_getattr_call(parent)
                and len(parent.args) >= 2
                and parent.args[1] is node
            ):
                target = _oracle_alias_path(parent.args[0], bindings)
                if target is not None and _oracle_is_tracked_module_path(target):
                    handled_getattr_arg = True
            if handled_getattr_arg:
                continue
            if node.value in ORACLE_FORBIDDEN_SHARED_SYMBOLS:
                emit(
                    RULE_ORACLE_SHARED_MATH_SYMBOL,
                    node.lineno,
                    node.value,
                    f"clean-room v6 oracle {rel_path} must not reference shared "
                    f"math/packing/geometry symbol {node.value!r}",
                )

    # Bare module alias usage (e.g. `x = c` followed by `x.onnx_frontend`) and
    # getattr(module_alias, ...) dynamic-access bypasses.
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in bindings:
            base = bindings[node.id]
            parent = parents.get(node)
            if isinstance(parent, ast.Attribute) and parent.value is node:
                continue
            if (
                isinstance(parent, ast.Call)
                and _oracle_is_getattr_call(parent)
                and parent.args
                and parent.args[0] is node
            ):
                continue
            if not _oracle_is_tracked_module_path(base):
                continue
            if _oracle_is_private_math_path(base):
                continue
            if base in common_or_litenpu:
                emit(
                    RULE_ORACLE_SHARED_MATH_SYMBOL,
                    node.lineno,
                    base,
                    f"clean-room v6 oracle {rel_path} must not use module alias "
                    f"{node.id!r} ({base}) outside direct allowlisted attribute access",
                )
            else:
                emit(
                    RULE_ORACLE_INDEPENDENCE_IMPORT,
                    node.lineno,
                    base,
                    f"clean-room v6 oracle {rel_path} must not use non-oracle/forbidden "
                    f"module alias {node.id!r} ({base})",
                )
        elif isinstance(node, ast.Call) and _oracle_is_getattr_call(node) and node.args:
            target = _oracle_alias_path(node.args[0], bindings)
            if target is None:
                continue
            attr_name = "<dynamic>"
            if (
                len(node.args) >= 2
                and isinstance(node.args[1], ast.Constant)
                and isinstance(node.args[1].value, str)
            ):
                attr_name = node.args[1].value
            matched = _module_matches_prefix(target, ORACLE_FORBIDDEN_PREFIXES)
            if matched is not None:
                emit(
                    RULE_ORACLE_INDEPENDENCE_IMPORT,
                    node.lineno,
                    attr_name if attr_name != "<dynamic>" else target,
                    f"clean-room v6 oracle {rel_path} must not use getattr on forbidden "
                    f"module {target!r} ({attr_name!r}) ({matched})",
                )
            elif target in common_or_litenpu:
                emit(
                    RULE_ORACLE_SHARED_MATH_SYMBOL,
                    node.lineno,
                    attr_name,
                    f"clean-room v6 oracle {rel_path} must not use getattr on "
                    f"{target!r} ({attr_name!r}); use explicit direct imports/attributes "
                    "from the pure-symbol allowlist",
                )
            elif _oracle_is_tracked_module_path(target):
                emit(
                    RULE_ORACLE_INDEPENDENCE_IMPORT,
                    node.lineno,
                    attr_name if attr_name != "<dynamic>" else target,
                    f"clean-room v6 oracle {rel_path} must not use getattr on "
                    f"oracle module alias {target!r} ({attr_name!r})",
                )
    return findings


def scan_python_source(
    rel_path: str, text: str, *, tree: ast.AST | None = None
) -> list[Violation]:
    """Scan one Python source string for architecture import violations."""
    if tree is None:
        try:
            tree = ast.parse(text, filename=rel_path)
        except SyntaxError as exc:
            return [Violation(
                rule=RULE_PYTHON_SYNTAX_ERROR,
                path=rel_path,
                line=int(exc.lineno or 1),
                symbol="syntax",
                message=f"unable to parse Python source: {exc.msg}",
            )]

    findings: list[Violation] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                raw = alias.name
                canon = _canonical_module(raw)
                findings.extend(_scan_python_import_rules(rel_path, node.lineno, raw, canon))
        elif isinstance(node, ast.ImportFrom):
            resolved = _resolve_import_from_targets(rel_path, node)
            for raw, canon in resolved:
                findings.extend(_scan_python_import_rules(rel_path, node.lineno, raw, canon))
            if rel_path in ORACLE_MODULE_RELS and resolved:
                base_canon = resolved[0][1]
                if _module_matches_prefix(base_canon, ORACLE_FORBIDDEN_PREFIXES) is None:
                    for alias in node.names:
                        if alias.name == "*":
                            continue
                        alias_canon = (
                            f"{base_canon}.{alias.name}" if base_canon else alias.name
                        )
                        if _module_matches_prefix(alias_canon, ORACLE_FORBIDDEN_PREFIXES):
                            findings.extend(_scan_python_import_rules(
                                rel_path,
                                node.lineno,
                                f"{node.module or ''}.{alias.name}".lstrip("."),
                                alias_canon,
                            ))
        elif isinstance(node, ast.Call):
            target_str: str | None = None
            is_dynamic_import = False
            if isinstance(node.func, ast.Name) and node.func.id == "__import__":
                is_dynamic_import = True
            elif isinstance(node.func, ast.Attribute) and node.func.attr == "import_module":
                is_dynamic_import = True
            elif isinstance(node.func, ast.Name) and node.func.id == "import_module":
                is_dynamic_import = True
            if is_dynamic_import and node.args:
                target_str = _string_prefix_expr(node.args[0])
            if target_str:
                raw = target_str.rstrip(".") if target_str.endswith(".") else target_str
                canon = _canonical_module(raw)
                findings.extend(_scan_python_import_rules(rel_path, node.lineno, raw, canon))
    if rel_path in ORACLE_MODULE_RELS:
        findings.extend(_scan_oracle_shared_symbols(rel_path, tree))
    return sorted(set(findings), key=lambda v: v.sort_key())


# C/C++ Include & API Boundary Scanners ------------------------------------------------------------

def _internal_header_basenames(root: Path) -> frozenset[str]:
    names = set(ADAPTER_FORBIDDEN_HEADERS)
    for sub in (
        "driver/include/internal",
        "driver/kernel/core",
        "driver/kernel/bus",
        "driver/backends",
        "driver/common",
        "driver/tools",
        "driver/kernel/include/uapi",
    ):
        inc_dir = Path(root) / sub
        if not inc_dir.is_dir():
            continue
        for path in inc_dir.glob("*.h"):
            if sub == "driver/kernel/include/uapi" and path.name == "litenpu.h":
                continue
            names.add(path.name)
    return frozenset(names)


def _norm_include(inc: str) -> str:
    return inc.strip().replace("\\", "/")


def _include_parts(inc: str) -> tuple[str, ...]:
    return tuple(part.lower() for part in _norm_include(inc).split("/") if part not in ("", "."))


def _kernel_include_delimiter(line: str) -> str:
    match = _INCLUDE_RE.match(line)
    if not match:
        return ""
    pos = match.start(1) - 1
    return line[pos] if pos >= 0 else ""


def _kernel_include_allowed(
    inc: str,
    *,
    delimiter: str,
    allowed_headers: frozenset[str],
) -> bool:
    norm = _norm_include(inc)
    if norm in allowed_headers:
        return True
    if delimiter == "<":
        base = Path(norm).name
        # System headers stay allowed; project-looking angle includes require the
        # explicit kernel-shared allowlist above.
        if norm.startswith(("uapi/", "driver/", "kernel/", "../")) or base.startswith(
            ("litenpu", "npu_", "npu.")
        ):
            return False
        return True
    return False


def _is_adapter_source(rel_path: str) -> bool:
    p = Path(rel_path)
    if rel_path.startswith("adapters/onnxruntime/"):
        return p.suffix in (".c", ".cpp", ".h")
    if rel_path.startswith("adapters/executorch/"):
        return p.suffix in (".cpp", ".h")
    if rel_path.startswith("adapters/common/"):
        return p.suffix in (".c", ".cpp", ".h")
    return False


def _is_adapter_forbidden_include(
    inc: str,
    rel_path: str,
    forbidden_headers: frozenset[str],
) -> bool:
    posix_inc = _norm_include(inc)
    lower = posix_inc.lower()
    base = Path(posix_inc).name
    # Public runtime API is the sole driver header an adapter may include.
    if posix_inc in ("litenpu.h", "driver/include/litenpu.h"):
        return False
    # A framework adapter may include headers local to its own adapter directory.
    rel_parts = Path(rel_path).parts
    if len(rel_parts) >= 2 and rel_parts[0] == "adapters":
        own_dir = f"adapters/{rel_parts[1]}/"
        if lower.startswith(own_dir) or lower.startswith("./" + own_dir):
            return False
    if base in forbidden_headers:
        return True
    repo_prefixes = (
        "driver/", "adapters/", "compiler/", "kernel/", "uapi/", "backends/",
        "backend/", "software/", "test/", "bench/", "core/", "include/internal/",
    )
    if lower.startswith(repo_prefixes):
        return True
    repo_path_markers = (
        "driver/", "driver/kernel/", "driver/backends/", "driver/backend/",
        "adapters/", "compiler/", "kernel/", "uapi/", "backends/",
        "include/internal/", "internal/",
    )
    return any((("/" + marker) in lower) for marker in repo_path_markers)


def scan_adapter_c_source(
    rel_path: str,
    text: str,
    *,
    internal_header_basenames: Iterable[str] = ADAPTER_FORBIDDEN_HEADERS,
) -> list[Violation]:
    forbidden_headers = frozenset(internal_header_basenames) | ADAPTER_FORBIDDEN_HEADERS
    findings: list[Violation] = []
    for lineno, line in enumerate(text.splitlines(), 1):
        match = _INCLUDE_RE.match(line)
        if not match:
            continue
        inc = match.group(1).strip()
        if _is_adapter_forbidden_include(inc, rel_path, forbidden_headers):
            findings.append(Violation(
                rule=RULE_ADAPTER_INTERNAL_INCLUDE,
                path=rel_path,
                line=lineno,
                symbol=inc,
                message=(
                    "adapter runtime may only include public litenpu.h and framework/system "
                    f"headers; forbidden internal/UAPI/repo header {inc!r}"
                ),
            ))
    return findings


def scan_driver_common_source(rel_path: str, text: str) -> list[Violation]:
    findings: list[Violation] = []
    for lineno, line in enumerate(text.splitlines(), 1):
        match = _INCLUDE_RE.match(line)
        if match:
            inc = _norm_include(match.group(1))
            base = Path(inc).name
            parts = _include_parts(inc)
            posix_markers = {"linux", "asm", "asm-generic", "sys"}
            forbidden_include = (
                inc in POSIX_FORBIDDEN_HEADERS
                or base in POSIX_FORBIDDEN_HEADERS
                or inc.startswith(("linux/", "sys/", "asm/", "asm-generic/"))
                or bool(posix_markers.intersection(parts))
                or base in ("unistd.h", "pthread.h", "fcntl.h")
            )
            if forbidden_include:
                findings.append(Violation(
                    rule=RULE_DRIVER_COMMON_POSIX_INCLUDE,
                    path=rel_path,
                    line=lineno,
                    symbol=inc,
                    message=f"driver/common must stay freestanding; forbidden POSIX/Linux include {inc!r}",
                ))
            else:
                boundary_reason: str | None = None
                if (
                    "adapters" in parts
                    or base in ADAPTER_HEADER_BASENAMES
                    or base.startswith("litenpu_ort_") or base.startswith("litenpu_et_")
                ):
                    boundary_reason = "adapter header"
                elif (
                    "uapi" in parts
                    or "kernel" in parts
                    or inc.startswith("uapi/")
                    or base in KERNEL_CORE_HEADER_BASENAMES
                ):
                    boundary_reason = "kernel UAPI/core header"
                elif (
                    any(part in ("backends", "backend") for part in parts)
                    or base in BACKEND_HEADER_BASENAMES
                    or base.startswith("backend_")
                ):
                    boundary_reason = "user-space backend header"
                elif "compiler" in parts or inc.startswith("compiler/"):
                    boundary_reason = "compiler header"
                if boundary_reason is not None:
                    findings.append(Violation(
                        rule=RULE_DRIVER_COMMON_BOUNDARY_INCLUDE,
                        path=rel_path,
                        line=lineno,
                        symbol=inc,
                        message=(
                            f"driver/common must not include {boundary_reason} {inc!r}"
                        ),
                    ))

        weak_tokens: set[tuple[str, str]] = set()
        for weak_match in DRIVER_COMMON_WEAK_ATTR_RE.finditer(line):
            token = weak_match.group(0)
            decl_tail = line[weak_match.end():]
            name_match = DRIVER_COMMON_DECL_NAME_RE.search(decl_tail)
            symbol = name_match.group(1) if name_match else "weak"
            weak_tokens.add((symbol, token))
        for symbol, token in sorted(weak_tokens):
            findings.append(Violation(
                rule=RULE_DRIVER_COMMON_WEAK_SYMBOL,
                path=rel_path,
                line=lineno,
                symbol=symbol,
                message=f"driver/common must not declare weak-symbol hook {symbol!r} ({token})",
            ))

        macro_symbols = {
            m.group(0) for m in DRIVER_COMMON_PLATFORM_MACRO_RE.finditer(line)
        }
        for macro in sorted(macro_symbols):
            findings.append(Violation(
                rule=RULE_DRIVER_COMMON_PLATFORM_MACRO,
                path=rel_path,
                line=lineno,
                symbol=macro,
                message=f"driver/common must not branch on platform/profile macro {macro!r}",
            ))

        for api_match in DRIVER_COMMON_FORBIDDEN_API_RE.finditer(line):
            api = api_match.group(0).split("(", 1)[0].strip()
            findings.append(Violation(
                rule=RULE_DRIVER_COMMON_FORBIDDEN_API,
                path=rel_path,
                line=lineno,
                symbol=api,
                message=f"driver/common must not use libc/POSIX API {api}()",
            ))
    return findings


def scan_kernel_core_source(rel_path: str, text: str) -> list[Violation]:
    findings: list[Violation] = []
    for lineno, line in enumerate(text.splitlines(), 1):
        match = _INCLUDE_RE.match(line)
        if not match:
            continue
        inc = _norm_include(match.group(1))
        delimiter = _kernel_include_delimiter(line)
        base = Path(inc).name
        parts = _include_parts(inc)
        flagged = False
        if base in KERNEL_SHARED_COMMON_BASENAMES and not any(
            part in ("adapters", "backends", "backend", "compiler") for part in parts
        ):
            continue
        bad_path = (
            any(part in ("adapters", "compiler", "backends", "backend", "test", "bench") for part in parts)
            or "common" in parts
            or any(seg in inc for seg in (
                "driver/backends/", "driver/adapters/", "driver/compiler/", "../common/",
                "software/src/", "firmware/legacy_lxsl/",
            ))
        )
        bad_header = (
            base in KERNEL_CORE_FORBIDDEN_COMMON_BASENAMES
            or base.startswith(KERNEL_CORE_FORBIDDEN_COMMON_PREFIXES)
            or base in BACKEND_HEADER_BASENAMES
            or base in ADAPTER_HEADER_BASENAMES
            or bool(re.match(r"^backend_[A-Za-z0-9_]+\.(?:c|h)$", base))
        )
        if bad_path or bad_header:
            flagged = True
            findings.append(Violation(
                rule=RULE_KERNEL_CORE_USERSPACE_INCLUDE,
                path=rel_path,
                line=lineno,
                symbol=inc,
                message=(
                    "kernel core must not include user-space backend/common/compiler/adapter "
                    f"source or header {inc!r}"
                ),
            ))
        if not flagged and not _kernel_include_allowed(
            inc,
            delimiter=delimiter,
            allowed_headers=KERNEL_SHARED_ALLOWED_DIRECT_HEADERS,
        ):
            findings.append(Violation(
                rule=RULE_KERNEL_CORE_USERSPACE_INCLUDE,
                path=rel_path,
                line=lineno,
                symbol=inc,
                message=(
                    "kernel core include is not in the explicit kernel-shared allowed "
                    f"header list: {inc!r}"
                ),
            ))
    return findings


def scan_kernel_bus_source(rel_path: str, text: str) -> list[Violation]:
    findings: list[Violation] = []
    for lineno, line in enumerate(text.splitlines(), 1):
        match = _INCLUDE_RE.match(line)
        if not match:
            continue
        inc = _norm_include(match.group(1))
        delimiter = _kernel_include_delimiter(line)
        base = Path(inc).name
        parts = _include_parts(inc)
        flagged = False
        if base in KERNEL_SHARED_COMMON_BASENAMES and not any(
            part in ("adapters", "backends", "backend", "compiler") for part in parts
        ):
            continue
        bad_path = (
            any(part in ("backends", "backend", "adapters", "compiler") for part in parts)
            or "common" in parts
            or any(seg in inc for seg in (
                "driver/backends/", "../backends/", "driver/adapters/", "driver/compiler/",
                "adapters/", "compiler/", "../common/", "driver/common/", "software/src/",
            ))
        )
        bad_header = (
            base in KERNEL_BUS_FORBIDDEN_HEADERS
            or base in KERNEL_BUS_FORBIDDEN_COMMON_BASENAMES
            or base.startswith(KERNEL_BUS_FORBIDDEN_COMMON_PREFIXES)
        )
        if bad_path or bad_header:
            flagged = True
            findings.append(Violation(
                rule=RULE_KERNEL_BUS_USERSPACE_INCLUDE,
                path=rel_path,
                line=lineno,
                symbol=inc,
                message=(
                    "kernel bus must not include user-space backend/common/compiler/adapter "
                    f"source or header {inc!r}"
                ),
            ))
        if not flagged and not _kernel_include_allowed(
            inc,
            delimiter=delimiter,
            allowed_headers=KERNEL_SHARED_ALLOWED_BUS_DIRECT_HEADERS,
        ):
            findings.append(Violation(
                rule=RULE_KERNEL_BUS_USERSPACE_INCLUDE,
                path=rel_path,
                line=lineno,
                symbol=inc,
                message=(
                    "kernel bus include is not in the explicit kernel-shared allowed "
                    f"header list: {inc!r}"
                ),
            ))
    return findings


def _is_benign_vivado_xsim_reference(line: str, match: re.Match[str]) -> bool:
    """Allow existing RTL-doc prose referring to the Vivado `xsim` simulator tool."""
    if match.group(0).lower() != "xsim":
        return False
    before = line[:match.start()]
    after = line[match.end():]
    if before.endswith("Vivado `") and after.startswith("`"):
        return True
    return before.endswith("in `") and after.startswith("`.")


def scan_legacy_lxsl_references(rel_path: str, text: str) -> list[Violation]:
    """Forbid all removed legacy LXSL/runtime-tier/software/src references."""
    findings: list[Violation] = []
    for lineno, line in enumerate(text.splitlines(), 1):
        symbols: set[str] = set()
        for match in _LEGACY_LXSL_REF_RE.finditer(line):
            if _is_benign_vivado_xsim_reference(line, match):
                continue
            symbols.add(match.group(0))
        for symbol in sorted(symbols):
            findings.append(Violation(
                rule=RULE_PRODUCTION_LEGACY_LXSL_REFERENCE,
                path=rel_path,
                line=lineno,
                symbol=symbol,
                message=(
                    "production source/build/doc references removed legacy LXSL/runtime "
                    f"surface {symbol!r}"
                ),
            ))
    return sorted(set(findings), key=lambda v: v.sort_key())


def scan_legacy_uri_alias_references(rel_path: str, text: str) -> list[Violation]:
    """Forbid removed legacy URI aliases in source and user-facing help text."""
    findings: list[Violation] = []
    for lineno, line in enumerate(text.splitlines(), 1):
        for match in _LEGACY_URI_ALIAS_RE.finditer(line):
            alias = match.group(1)
            findings.append(Violation(
                rule=RULE_PRODUCTION_LEGACY_URI_ALIAS,
                path=rel_path,
                line=lineno,
                symbol=alias,
                message=(
                    f"source/help text references removed legacy URI alias {alias!r}; "
                    "use canonical npu://, baremetal://, or test-only opt-in mock://"
                ),
            ))
    return sorted(set(findings), key=lambda v: v.sort_key())


def removed_legacy_path_match(rel_path: str) -> str | None:
    """Return the removed legacy path token matched by `rel_path`, if any."""
    posix_rel = Path(rel_path).as_posix()
    if posix_rel in _REMOVED_LEGACY_PATH_FILES:
        return posix_rel
    for prefix in _REMOVED_LEGACY_PATH_PREFIXES:
        if posix_rel.startswith(prefix):
            return prefix
    return None


def scan_removed_legacy_path(rel_path: str) -> list[Violation]:
    """Forbid reintroduction of physical paths removed in Phase 3B."""
    matched = removed_legacy_path_match(rel_path)
    if matched is None:
        return []
    return [Violation(
        rule=RULE_LEGACY_PATH_REINTRODUCED,
        path=rel_path,
        line=1,
        symbol=matched,
        message=f"removed legacy stack path must stay deleted: {matched!r}",
    )]


def scan_core_rtl_source(rel_path: str, text: str) -> list[Violation]:
    findings: list[Violation] = []
    for lineno, line in enumerate(text.splitlines(), 1):
        for match in CORE_RTL_FORBIDDEN_RE.finditer(line):
            findings.append(Violation(
                rule=RULE_CORE_RTL_ONNX_REFERENCE,
                path=rel_path,
                line=lineno,
                symbol=match.group(0),
                message=f"core/ RTL Python must not reference ONNX/model paths: {match.group(0)!r}",
            ))
    return findings


# Phase 3A Layout/Plan Boundary Scanners ----------------------------------------------------------

def is_phase3a_source_scan_target(rel_path: str) -> bool:
    """Return True for production/harness/tool source paths covered by Phase 3A lint.

    `compiler/` (including `compiler/passes/**` and `compiler/plan_*.py`) is covered by
    prefix, so new modules cannot bypass marker/overlap checks via an allowlist gap.
    """
    if rel_path in _PHASE3A_ROOT_SOURCE_FILES:
        return True
    if not rel_path.startswith(_PHASE3A_SOURCE_SCAN_PREFIXES):
        return False
    path = Path(rel_path)
    return path.suffix in _PHASE3A_SOURCE_SCAN_SUFFIXES or path.name == "Makefile"


def _is_phase3a_plan_or_layout_python_path(rel_path: str) -> bool:
    """Return True for compiler pass/plan/layout Python modules scanned by default."""
    if not rel_path.endswith(".py"):
        return False
    if rel_path.startswith(PHASE3A_APPROVED_PYTHON_PACKAGE_PREFIXES):
        return True
    if not rel_path.startswith("compiler/"):
        return False
    top_level_name = rel_path[len("compiler/"):]
    if "/" in top_level_name:
        return False
    return top_level_name.startswith(PHASE3A_APPROVED_PYTHON_BASENAME_PREFIXES)


def is_phase3a_approved_layout_plan_module(rel_path: str) -> bool:
    """Return True for approved Phase 3A layout/plan surfaces and default-scanned modules.

    Explicit C/header contract files stay allowlist-pinned, while compiler passes, plan
    modules, and layout modules are matched by prefix/path rules so newly added files are
    covered by dynamic-dispatch checks automatically.
    """
    return (
        rel_path in PHASE3A_APPROVED_LAYOUT_PLAN_RELS
        or _is_phase3a_plan_or_layout_python_path(rel_path)
    )


def scan_legacy_hardware_template_markers(rel_path: str, text: str) -> list[Violation]:
    """Forbid legacy custom hardware-template markers in source/harness/tool code.

    The canonical `compiler/plan_payload.py` alias/export of `TILE_TEMPLATE_FMT` to the
    real `HWTileDesc` format is narrowly allowed; every other occurrence is flagged so
    hidden custom template layouts are tamper-detectable. Docs/tests outside the
    harness remain unscanned so historical ADR references stay allowed.
    """
    if not is_phase3a_source_scan_target(rel_path):
        return []
    findings: list[Violation] = []
    for lineno, line in enumerate(text.splitlines(), 1):
        is_canonical_alias_line = False
        if rel_path == "compiler/plan_payload.py":
            is_canonical_alias_line = bool(
                _PLAN_PAYLOAD_CANONICAL_TEMPLATE_ALIAS_ASSIGN_RE.match(line)
                or _PLAN_PAYLOAD_CANONICAL_TEMPLATE_ALIAS_EXPORT_RE.match(line)
            )
        for match in _LEGACY_TEMPLATE_MARKER_RE.finditer(line):
            symbol = match.group(0)
            if symbol == "TILE_TEMPLATE_FMT" and is_canonical_alias_line:
                continue
            findings.append(Violation(
                rule=RULE_LEGACY_HARDWARE_TEMPLATE_MARKER,
                path=rel_path,
                line=lineno,
                symbol=symbol,
                message=(
                    "production/harness/tool source must not contain legacy custom "
                    f"hardware-template marker {symbol!r}; v6 TEMPLATES must use real "
                    "64-byte HWTileDesc (16 x u32) bytes"
                ),
            ))
    return sorted(set(findings), key=lambda v: v.sort_key())


def _strip_c_comments_and_strings(text: str) -> str:
    """Blank C/C++ comments and string/char literals while preserving line numbers."""
    out: list[str] = []
    i = 0
    n = len(text)
    state = "code"
    while i < n:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if state == "code":
            if ch == "/" and nxt == "*":
                out.extend((" ", " "))
                i += 2
                state = "block_comment"
                continue
            if ch == "/" and nxt == "/":
                out.extend((" ", " "))
                i += 2
                state = "line_comment"
                continue
            if ch == '"':
                out.append(" ")
                i += 1
                state = "string"
                continue
            if ch == "'":
                out.append(" ")
                i += 1
                state = "char"
                continue
            out.append(ch)
            i += 1
            continue
        if ch in ("\n", "\r"):
            out.append(ch)
            if state == "line_comment":
                state = "code"
            i += 1
            continue
        if state == "block_comment":
            if ch == "*" and nxt == "/":
                out.extend((" ", " "))
                i += 2
                state = "code"
                continue
            out.append(" ")
            i += 1
            continue
        if state == "line_comment":
            if ch == "\\" and nxt in ("\n", "\r"):
                # C translation phase 2 splices backslash-newline before comments are
                # recognized, so a line comment continues on the next physical line.
                out.append(" ")
                if nxt == "\n":
                    out.append("\n")
                    i += 2
                else:
                    out.append("\r")
                    if i + 2 < n and text[i + 2] == "\n":
                        out.append("\n")
                        i += 3
                    else:
                        i += 2
                continue
            out.append(" ")
            i += 1
            continue
        if ch == "\\" and i + 1 < n:
            out.append(" ")
            out.append(nxt if nxt in ("\n", "\r") else " ")
            i += 2
            continue
        if (state == "string" and ch == '"') or (state == "char" and ch == "'"):
            out.append(" ")
            i += 1
            state = "code"
            continue
        out.append(" ")
        i += 1
    return "".join(out)


def _c_brace_depth_at(text: str, pos: int) -> int:
    depth = 0
    for ch in text[:pos]:
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth = max(0, depth - 1)
    return depth


def _ast_text_tokens(node: ast.AST) -> str:
    parts: list[str] = []
    for child in ast.walk(node):
        if isinstance(child, ast.Name):
            parts.append(child.id)
        elif isinstance(child, ast.Attribute):
            parts.append(child.attr)
        elif isinstance(child, ast.Constant) and isinstance(child.value, str):
            parts.append(child.value)
    return " ".join(parts)


def _scan_phase3a_dynamic_python(
    rel_path: str, text: str, tree: ast.AST
) -> list[Violation]:
    findings: list[Violation] = []

    def add(node: ast.AST, symbol: str, category: str) -> None:
        findings.append(Violation(
            rule=RULE_PHASE3A_DYNAMIC_HOOK_DISPATCH,
            path=rel_path,
            line=int(getattr(node, "lineno", 1) or 1),
            symbol=symbol,
            message=(
                "approved Phase 3A layout/plan module must not use dynamic hook/callback "
                f"or code dispatch ({category}: {symbol!r})"
            ),
        ))

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            call_name = ""
            if isinstance(func, ast.Name):
                call_name = func.id
            elif isinstance(func, ast.Attribute):
                call_name = func.attr
                if call_name in ("import_module", "__import__"):
                    add(node, call_name, "dynamic_import")
                elif (
                    call_name in ("eval", "exec", "compile")
                    and isinstance(func.value, ast.Name)
                    and func.value.id in ("builtins", "importlib")
                ):
                    add(node, call_name, "dynamic_exec")
            if call_name in _PHASE3A_DYNAMIC_PYTHON_CALL_NAMES:
                category = (
                    "dynamic_import"
                    if call_name in ("__import__", "import_module")
                    else "dynamic_exec"
                )
                add(node, call_name, category)
            if call_name in ("getattr", "setattr", "delattr") and len(node.args) >= 2:
                attr_arg = node.args[1]
                is_dynamic_attr = not (
                    isinstance(attr_arg, ast.Constant) and isinstance(attr_arg.value, str)
                )
                if is_dynamic_attr:
                    tokens = _ast_text_tokens(node)
                    if _PHASE3A_DYNAMIC_LAYOUT_LOOKUP_RE.search(tokens):
                        add(node, call_name, "dynamic_layout_attribute_dispatch")
        elif isinstance(node, ast.Subscript):
            value = node.value
            if (
                isinstance(value, ast.Call)
                and isinstance(value.func, ast.Name)
                and value.func.id in ("globals", "locals")
            ):
                add(node, f"{value.func.id}[]", "dynamic_namespace_dispatch")
            elif (
                isinstance(value, ast.Attribute)
                and value.attr == "modules"
                and isinstance(value.value, ast.Name)
                and value.value.id == "sys"
            ):
                add(node, "sys.modules[]", "dynamic_module_registry")

        if isinstance(node, ast.Name) and _PHASE3A_DYNAMIC_PY_IDENT_RE.match(node.id):
            add(node, node.id, "hook/callback identifier")
        elif isinstance(node, ast.Attribute) and _PHASE3A_DYNAMIC_PY_IDENT_RE.match(node.attr):
            add(node, node.attr, "hook/callback identifier")
        elif (
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            and _PHASE3A_DYNAMIC_PY_IDENT_RE.match(node.name)
        ):
            add(node, node.name, "hook/callback definition")
        elif isinstance(node, ast.arg) and _PHASE3A_DYNAMIC_PY_IDENT_RE.match(node.arg):
            add(node, node.arg, "hook/callback parameter")
    return findings


def _scan_phase3a_dynamic_c(rel_path: str, text: str) -> list[Violation]:
    findings: list[Violation] = []
    for lineno, line in enumerate(text.splitlines(), 1):
        match = _INCLUDE_RE.match(line)
        if not match:
            continue
        inc = _norm_include(match.group(1))
        if Path(inc).name.lower() in _PHASE3A_C_DYNAMIC_HEADERS:
            findings.append(Violation(
                rule=RULE_PHASE3A_DYNAMIC_HOOK_DISPATCH,
                path=rel_path,
                line=lineno,
                symbol=inc,
                message=(
                    "approved Phase 3A layout/plan module must not include dynamic "
                    f"hook/loader header {inc!r}"
                ),
            ))
    stripped = _strip_c_comments_and_strings(text)
    for lineno, line in enumerate(stripped.splitlines(), 1):
        found: dict[str, str] = {}
        for match in _PHASE3A_C_CALLBACK_IDENT_RE.finditer(line):
            found.setdefault(match.group(0), "hook/callback identifier")
        for match in _PHASE3A_C_REGISTER_IDENT_RE.finditer(line):
            found.setdefault(match.group(0), "dynamic registration identifier")
        for match in _PHASE3A_C_FUNC_PTR_RE.finditer(line):
            token = match.group(0)
            name_match = re.search(r"\*\s*([A-Za-z_][A-Za-z0-9_]*)", token)
            symbol = name_match.group(1) if name_match else "(*fn)()"
            found.setdefault(symbol, "function-pointer/callback dispatch")
        for match in _PHASE3A_C_DYNAMIC_SYMBOL_RE.finditer(line):
            symbol = match.group(0).split("(", 1)[0].strip()
            found.setdefault(symbol, "dynamic symbol/weak hook")
        for symbol, category in sorted(found.items()):
            findings.append(Violation(
                rule=RULE_PHASE3A_DYNAMIC_HOOK_DISPATCH,
                path=rel_path,
                line=lineno,
                symbol=symbol,
                message=(
                    "approved Phase 3A layout/plan module must not use dynamic "
                    f"hook/callback dispatch ({category}: {symbol!r})"
                ),
            ))
    return sorted(set(findings), key=lambda v: v.sort_key())


def scan_phase3a_dynamic_dispatch(
    rel_path: str,
    text: str,
    *,
    tree: ast.AST | None = None,
) -> list[Violation]:
    """Forbid dynamic hook/callback dispatch in approved Phase 3A layout/plan modules."""
    if not is_phase3a_approved_layout_plan_module(rel_path):
        return []
    suffix = Path(rel_path).suffix
    if suffix == ".py":
        if tree is None:
            try:
                tree = ast.parse(text, filename=rel_path)
            except SyntaxError:
                return []
        return sorted(
            set(_scan_phase3a_dynamic_python(rel_path, text, tree)),
            key=lambda v: v.sort_key(),
        )
    if suffix in (".c", ".h", ".cpp", ".cc", ".cxx", ".hpp"):
        return _scan_phase3a_dynamic_c(rel_path, text)
    return []


def _is_layout_like_c_module_path(rel_path: str) -> bool:
    return Path(rel_path).name.startswith(PHASE3A_LAYOUT_C_MODULE_NAME_PREFIXES)


def _is_unapproved_python_layout_module_path(rel_path: str) -> bool:
    if rel_path in PHASE3A_PYTHON_LAYOUT_OWNER_RELS:
        return False
    path = Path(rel_path)
    if path.suffix != ".py":
        return False
    if not path.name.startswith(PHASE3A_LAYOUT_PYTHON_MODULE_NAME_PREFIXES):
        return False
    # Explicit compiler pass modules may be named `layout_*.py` (e.g. the
    # `compiler/passes/layout_normalize.py` prepare/validate pass); their function
    # definitions remain subject to the helper-owner scan below.
    if rel_path.startswith(PHASE3A_APPROVED_PYTHON_PACKAGE_PREFIXES):
        return False
    # Reject unapproved layout-like Python module paths under compiler/, plus any
    # `lp_layout*` module anywhere; unrelated modules such as tools/layout_*.py are
    # governed by the helper-definition rule below without a path-level violation.
    return rel_path.startswith("compiler/") or path.name.startswith("lp_layout")


def scan_layout_primitive_ownership(rel_path: str, text: str) -> list[Violation]:
    """Enforce pure layout-primitive ownership and declaration-only headers.

    C: `lp_layout_*` primitive implementations live only in the approved
    primitive modules `driver/common/litenpu_layout.c`,
    `driver/common/litenpu_layout_f32.c`, and
    `driver/common/litenpu_layout_runtime.c` and are declared only in
    `driver/include/internal/litenpu_layout.h`; unapproved layout-like
    `litenpu_layout*`/`lp_layout*`/`layout_*` source/header files are rejected
    outright; private view/helper helpers live only in the approved helper module
    `driver/common/litenpu_layout_view.c` and are declared only in
    `driver/include/internal/litenpu_layout_view.h`. Both layout headers must be
    declaration-only (logic-bearing function bodies and `static inline` definitions
    are rejected). Layout modules may include only freestanding layout contract
    headers. Python: canonical layout helpers live only in
    `compiler/layout_normalize.py` and the pure descriptor layout module
    `compiler/desc_layout.py`; helper definitions matching layout-like prefixes
    are rejected in every other scanned Python module, and unapproved top-level
    compiler layout modules (`compiler/layout*.py`, `compiler/lp_layout*.py`) are
    rejected by path even when they define no matching helper symbol.
    """
    findings: list[Violation] = []
    suffix = Path(rel_path).suffix
    if suffix in (".c", ".h", ".cpp", ".cc", ".cxx", ".hpp"):
        stripped = _strip_c_comments_and_strings(text)
        is_layout_header = (
            rel_path in PHASE3A_LAYOUT_HEADER_RELS
            or (
                suffix == ".h"
                and rel_path.startswith("driver/include/internal/")
                and _is_layout_like_c_module_path(rel_path)
            )
        )
        if is_layout_header:
            for match in _C_LAYOUT_ANY_DEF_RE.finditer(stripped):
                if _c_brace_depth_at(stripped, match.start()) != 0:
                    continue
                symbol = match.group(1)
                line = stripped[:match.start()].count("\n") + 1
                findings.append(Violation(
                    rule=RULE_LAYOUT_PRIMITIVE_OWNERSHIP,
                    path=rel_path,
                    line=line,
                    symbol=symbol,
                    message=(
                        "layout headers must be declaration-only; logic-bearing "
                        f"function definition {symbol!r} is forbidden in {rel_path}"
                    ),
                ))
            if rel_path not in PHASE3A_LAYOUT_HEADER_RELS:
                findings.append(Violation(
                    rule=RULE_LAYOUT_PRIMITIVE_OWNERSHIP,
                    path=rel_path,
                    line=1,
                    symbol=Path(rel_path).name,
                    message=(
                        "unapproved layout header path; approved declaration headers "
                        f"are {', '.join(sorted(PHASE3A_LAYOUT_HEADER_RELS))}"
                    ),
                ))
        else:
            if (
                _is_layout_like_c_module_path(rel_path)
                and rel_path not in PHASE3A_LAYOUT_C_MODULES
            ):
                findings.append(Violation(
                    rule=RULE_LAYOUT_PRIMITIVE_OWNERSHIP,
                    path=rel_path,
                    line=1,
                    symbol=Path(rel_path).name,
                    message=(
                        "unapproved layout-like implementation module; approved layout "
                        f"modules are {', '.join(sorted(PHASE3A_LAYOUT_C_MODULES))}"
                    ),
                ))
            definitions: dict[str, list[int]] = {}
            for match in _C_LAYOUT_DEF_RE.finditer(stripped):
                if _c_brace_depth_at(stripped, match.start()) != 0:
                    continue
                symbol = match.group(1)
                line = stripped[:match.start()].count("\n") + 1
                definitions.setdefault(symbol, []).append(line)
                if rel_path not in PHASE3A_LAYOUT_PRIMITIVE_C_RELS:
                    findings.append(Violation(
                        rule=RULE_LAYOUT_PRIMITIVE_OWNERSHIP,
                        path=rel_path,
                        line=line,
                        symbol=symbol,
                        message=(
                            "lp_layout_* primitive implementation must live only in "
                            "approved layout primitive modules "
                            f"{', '.join(sorted(PHASE3A_LAYOUT_PRIMITIVE_C_RELS))} "
                            f"(found definition in {rel_path})"
                        ),
                    ))
            if rel_path in PHASE3A_LAYOUT_PRIMITIVE_C_RELS:
                for symbol, lines in sorted(definitions.items()):
                    for duplicate_line in lines[1:]:
                        findings.append(Violation(
                            rule=RULE_LAYOUT_PRIMITIVE_OWNERSHIP,
                            path=rel_path,
                            line=duplicate_line,
                            symbol=symbol,
                            message=f"duplicate lp_layout_* primitive definition {symbol!r}",
                        ))
            helper_definitions: dict[str, list[int]] = {}
            for match in _C_LAYOUT_HELPER_DEF_RE.finditer(stripped):
                if _c_brace_depth_at(stripped, match.start()) != 0:
                    continue
                symbol = match.group(1)
                line = stripped[:match.start()].count("\n") + 1
                helper_definitions.setdefault(symbol, []).append(line)
                if rel_path != PHASE3A_LAYOUT_HELPER_C_REL:
                    findings.append(Violation(
                        rule=RULE_LAYOUT_PRIMITIVE_OWNERSHIP,
                        path=rel_path,
                        line=line,
                        symbol=symbol,
                        message=(
                            "layout view/helper implementation must live only in "
                            f"{PHASE3A_LAYOUT_HELPER_C_REL} (found definition in {rel_path})"
                        ),
                    ))
            if rel_path == PHASE3A_LAYOUT_HELPER_C_REL:
                for symbol, lines in sorted(helper_definitions.items()):
                    for duplicate_line in lines[1:]:
                        findings.append(Violation(
                            rule=RULE_LAYOUT_PRIMITIVE_OWNERSHIP,
                            path=rel_path,
                            line=duplicate_line,
                            symbol=symbol,
                            message=(
                                f"duplicate layout view/helper definition {symbol!r}"
                            ),
                        ))
        for match in _C_LAYOUT_DECL_RE.finditer(stripped):
            if _c_brace_depth_at(stripped, match.start()) != 0:
                continue
            if rel_path == PHASE3A_LAYOUT_HEADER_REL:
                continue
            symbol = match.group(1)
            line = stripped[:match.start()].count("\n") + 1
            findings.append(Violation(
                rule=RULE_LAYOUT_PRIMITIVE_OWNERSHIP,
                path=rel_path,
                line=line,
                symbol=symbol,
                message=(
                    "lp_layout_* primitive declarations must live only in "
                    f"{PHASE3A_LAYOUT_HEADER_REL} (found declaration in {rel_path})"
                ),
            ))
        for match in _C_LAYOUT_HELPER_DECL_RE.finditer(stripped):
            if _c_brace_depth_at(stripped, match.start()) != 0:
                continue
            if rel_path == PHASE3A_LAYOUT_HELPER_HEADER_REL:
                continue
            symbol = match.group(1)
            line = stripped[:match.start()].count("\n") + 1
            findings.append(Violation(
                rule=RULE_LAYOUT_PRIMITIVE_OWNERSHIP,
                path=rel_path,
                line=line,
                symbol=symbol,
                message=(
                    "layout view/helper declarations must live only in "
                    f"{PHASE3A_LAYOUT_HELPER_HEADER_REL} (found declaration in {rel_path})"
                ),
            ))
        if rel_path in PHASE3A_LAYOUT_C_MODULES:
            for lineno, line in enumerate(text.splitlines(), 1):
                match = _INCLUDE_RE.match(line)
                if not match:
                    continue
                inc = _norm_include(match.group(1))
                base = Path(inc).name
                if base not in _LAYOUT_C_ALLOWED_INCLUDE_BASENAMES:
                    findings.append(Violation(
                        rule=RULE_LAYOUT_PRIMITIVE_OWNERSHIP,
                        path=rel_path,
                        line=lineno,
                        symbol=inc,
                        message=(
                            f"{Path(rel_path).name} pure layout module may only include "
                            "freestanding layout contract headers; forbidden include "
                            f"{inc!r}"
                        ),
                    ))
    elif suffix == ".py" and (
        rel_path.startswith("compiler/") or is_phase3a_source_scan_target(rel_path)
    ):
        if rel_path not in PHASE3A_PYTHON_LAYOUT_OWNER_RELS:
            if _is_unapproved_python_layout_module_path(rel_path):
                findings.append(Violation(
                    rule=RULE_LAYOUT_PRIMITIVE_OWNERSHIP,
                    path=rel_path,
                    line=1,
                    symbol=Path(rel_path).name,
                    message=(
                        "unapproved Python layout module path; canonical Python layout "
                        "helper/primitive code must live only in "
                        "compiler/layout_normalize.py or compiler/desc_layout.py"
                    ),
                ))
            for lineno, line in enumerate(text.splitlines(), 1):
                match = _PY_LAYOUT_HELPER_DEF_RE.match(line)
                if not match:
                    continue
                symbol = match.group(1)
                findings.append(Violation(
                    rule=RULE_LAYOUT_PRIMITIVE_OWNERSHIP,
                    path=rel_path,
                    line=lineno,
                    symbol=symbol,
                    message=(
                        "canonical Python layout helper/primitive must live only in "
                        "compiler/layout_normalize.py or compiler/desc_layout.py; "
                        f"duplicate definition {symbol!r} in {rel_path}"
                    ),
                ))
    return sorted(set(findings), key=lambda v: v.sort_key())


def _scan_no_layout_derivation(
    rel_path: str,
    text: str,
    *,
    rule: str,
    subject: str,
) -> list[Violation]:
    findings: list[Violation] = []
    for lineno, line in enumerate(text.splitlines(), 1):
        match = _INCLUDE_RE.match(line)
        if not match:
            continue
        inc = _norm_include(match.group(1))
        lower = inc.lower()
        parts = _include_parts(inc)
        if (
            "compiler" in parts
            or "compiler/" in lower
            or "lowering" in lower
            or "layout_normalize" in lower
        ):
            findings.append(Violation(
                rule=rule,
                path=rel_path,
                line=lineno,
                symbol=inc,
                message=(
                    f"{subject} must not include compiler/lowering "
                    f"headers {inc!r}"
                ),
            ))
    stripped = _strip_c_comments_and_strings(text)
    for lineno, line in enumerate(stripped.splitlines(), 1):
        symbols: dict[str, str] = {}
        for match in _VALIDATOR_FORBIDDEN_LAYOUT_REFS_RE.finditer(line):
            symbols.setdefault(match.group(0), "forbidden layout transform reference")
        for match in _VALIDATOR_FORBIDDEN_DERIVE_RE.finditer(line):
            symbols.setdefault(
                match.group(0),
                "forbidden layout/stride/tail/quant/geometry derivation helper",
            )
        for symbol, reason in sorted(symbols.items()):
            findings.append(Violation(
                rule=rule,
                path=rel_path,
                line=lineno,
                symbol=symbol,
                message=(
                    f"{subject} must stay pure validation/view/binding without "
                    f"deriving or rewriting layout/stride/tail/quant/geometry "
                    f"({reason}: {symbol!r})"
                ),
            ))
    return sorted(set(findings), key=lambda v: v.sort_key())


def is_phase3a_validator_c_rel(rel_path: str) -> bool:
    """Return True for the five `driver/common/litenpu_plan_validator*.c` owner modules."""
    path = Path(rel_path).as_posix()
    return (
        path.startswith(PHASE3A_VALIDATOR_C_REL_PREFIX)
        and path.endswith(PHASE3A_VALIDATOR_C_REL_SUFFIX)
        and "/" not in path[len("driver/common/"):]
        and Path(path).parent.as_posix() == "driver/common"
    )


def scan_validator_no_layout_derivation(rel_path: str, text: str) -> list[Violation]:
    """Enforce pure validation/reloc apply discipline across the plan validator modules."""
    if not is_phase3a_validator_c_rel(rel_path):
        return []
    return _scan_no_layout_derivation(
        rel_path,
        text,
        rule=RULE_VALIDATOR_LAYOUT_DERIVATION,
        subject="driver/common/litenpu_plan_validator*.c",
    )


def scan_loader_no_layout_derivation(rel_path: str, text: str) -> list[Violation]:
    """Enforce pure v6 load/view/binding discipline in the Phase 4 package loader."""
    if rel_path not in PHASE4_LOADER_NO_LAYOUT_DERIVATION_RELS:
        return []
    return _scan_no_layout_derivation(
        rel_path,
        text,
        rule=RULE_LOADER_LAYOUT_DERIVATION,
        subject="v6 package loader",
    )


def _python_overlap_false_metadata_present(text: str) -> bool:
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return bool(_OVERLAP_FALSE_RE.search(text))
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            for key, value in zip(node.keys, node.values):
                if (
                    isinstance(key, ast.Constant)
                    and key.value == _OVERLAP_MEASURED_NAME
                    and isinstance(value, ast.Constant)
                    and value.value is False
                ):
                    return True
        elif isinstance(node, ast.keyword):
            if (
                node.arg == _OVERLAP_MEASURED_NAME
                and isinstance(node.value, ast.Constant)
                and node.value.value is False
            ):
                return True
        elif isinstance(node, ast.Assign):
            if not (
                isinstance(node.value, ast.Constant)
                and node.value.value is False
            ):
                continue
            for target in node.targets:
                if (
                    isinstance(target, ast.Name)
                    and target.id == _OVERLAP_MEASURED_NAME
                ):
                    return True
                if (
                    isinstance(target, ast.Subscript)
                    and isinstance(target.slice, ast.Constant)
                    and target.slice.value == _OVERLAP_MEASURED_NAME
                ):
                    return True
    return False


def scan_mock_hardware_overlap_claim(rel_path: str, text: str) -> list[Violation]:
    """Enforce mock-only metadata never claims a hardware overlap measurement."""
    findings: list[Violation] = []
    if is_phase3a_source_scan_target(rel_path):
        for lineno, line in enumerate(text.splitlines(), 1):
            for match in _OVERLAP_TRUE_RE.finditer(line):
                findings.append(Violation(
                    rule=RULE_MOCK_HARDWARE_OVERLAP_CLAIM,
                    path=rel_path,
                    line=lineno,
                    symbol=_OVERLAP_MEASURED_NAME,
                    message=(
                        "source must not claim hardware_overlap_measured=True; mockplan "
                        "waves/stages are simulator-only and not hardware overlap evidence"
                    ),
                ))
    if rel_path == PHASE3A_MOCK_PLAN_RUNTIME_REL:
        if not _python_overlap_false_metadata_present(text):
            findings.append(Violation(
                rule=RULE_MOCK_HARDWARE_OVERLAP_CLAIM,
                path=rel_path,
                line=1,
                symbol=_OVERLAP_MEASURED_NAME,
                message=(
                    "test/harness/mock_plan_runtime.py must emit "
                    "hardware_overlap_measured=False metadata"
                ),
            ))
    return sorted(set(findings), key=lambda v: v.sort_key())


def is_phase4_v6_only_scan_target(rel_path: str) -> bool:
    """Return True for production code/config covered by Phase 4 v6-only bans.

    Tests (including negative fixtures that deliberately craft v4/v5 headers),
    historical `doc/`/`docs/`, package README/AGENTS prose, and build artifacts
    stay outside this content scan.
    """
    if rel_path in (SELF_REL, BASELINE_REL_POSIX):
        return False
    if rel_path in _PHASE4_V6_ONLY_ROOT_FILES:
        return True
    if rel_path.startswith(_PHASE4_V6_ONLY_EXCLUDED_PREFIXES):
        return False
    if not rel_path.startswith(_PHASE4_V6_ONLY_SCAN_PREFIXES):
        return False
    path = Path(rel_path)
    if path.name == "Makefile":
        return True
    return path.suffix.lower() in _PHASE4_V6_ONLY_SCAN_SUFFIXES


def _phase4_v6_only_match_violations(
    rel_path: str, line: int, text: str
) -> list[Violation]:
    findings: list[Violation] = []
    for match in _LEGACY_VERSION_MIN_RE.finditer(text):
        symbol = match.group(0)
        findings.append(Violation(
            rule=RULE_LEGACY_PKG_ABI_VERSION_MIN,
            path=rel_path,
            line=line,
            symbol=symbol,
            message=(
                "clean-build v6-only rule: removed package ABI range constant/token "
                f"{symbol!r} must not be reintroduced"
            ),
        ))
    for match in _LEGACY_V5_PACKAGE_SURFACE_RE.finditer(text):
        symbol = match.group(0)
        findings.append(Violation(
            rule=RULE_LEGACY_V5_PACKAGE_SURFACE,
            path=rel_path,
            line=line,
            symbol=symbol,
            message=(
                "clean-build v6-only rule: removed v5 package reader/serializer/type/"
                f"layout surface {symbol!r} must not be reintroduced in production code"
            ),
        ))
    return findings


def _python_docstring_value_ids(tree: ast.AST) -> set[int]:
    ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(
            node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
        ):
            body = getattr(node, "body", [])
            if not body or not isinstance(body[0], ast.Expr):
                continue
            value = body[0].value
            if isinstance(value, ast.Constant) and isinstance(value.value, str):
                ids.add(id(value))
    return ids


def _scan_phase4_v6_only_python(
    rel_path: str, text: str, tree: ast.AST
) -> list[Violation]:
    findings: list[Violation] = []
    docstring_ids = _python_docstring_value_ids(tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            findings.extend(_phase4_v6_only_match_violations(
                rel_path, int(getattr(node, "lineno", 1) or 1), node.id
            ))
        elif isinstance(node, ast.Attribute):
            findings.extend(_phase4_v6_only_match_violations(
                rel_path, int(getattr(node, "lineno", 1) or 1), node.attr
            ))
        elif isinstance(node, ast.arg):
            findings.extend(_phase4_v6_only_match_violations(
                rel_path, int(getattr(node, "lineno", 1) or 1), node.arg
            ))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            findings.extend(_phase4_v6_only_match_violations(
                rel_path, int(getattr(node, "lineno", 1) or 1), node.name
            ))
        elif isinstance(node, ast.alias):
            alias_line = int(getattr(node, "lineno", 1) or 1)
            findings.extend(_phase4_v6_only_match_violations(
                rel_path, alias_line, node.name
            ))
            if node.asname:
                findings.extend(_phase4_v6_only_match_violations(
                    rel_path, alias_line, node.asname
                ))
        elif isinstance(node, ast.keyword) and node.arg:
            findings.extend(_phase4_v6_only_match_violations(
                rel_path, int(getattr(node, "lineno", 1) or 1), node.arg
            ))
        elif isinstance(node, ast.Global):
            line = int(getattr(node, "lineno", 1) or 1)
            for name in node.names:
                findings.extend(_phase4_v6_only_match_violations(rel_path, line, name))
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            if id(node) in docstring_ids:
                continue
            value = node.value
            base_line = int(getattr(node, "lineno", 1) or 1)
            match_hits: list[tuple[int, str, str, str]] = []
            for match in _LEGACY_VERSION_MIN_RE.finditer(value):
                match_hits.append((
                    RULE_LEGACY_PKG_ABI_VERSION_MIN,
                    "version_min",
                    match.group(0),
                    value[:match.start()],
                ))
            for match in _LEGACY_V5_PACKAGE_SURFACE_RE.finditer(value):
                match_hits.append((
                    RULE_LEGACY_V5_PACKAGE_SURFACE,
                    "v5_surface",
                    match.group(0),
                    value[:match.start()],
                ))
            for rule, kind, symbol, prefix_text in match_hits:
                line = base_line + prefix_text.count("\n")
                if kind == "version_min":
                    message = (
                        "clean-build v6-only rule: removed package ABI range "
                        f"constant/token {symbol!r} must not be reintroduced"
                    )
                else:
                    message = (
                        "clean-build v6-only rule: removed v5 package reader/serializer/"
                        f"type/layout surface {symbol!r} must not be reintroduced in production code"
                    )
                findings.append(Violation(
                    rule=rule,
                    path=rel_path,
                    line=line,
                    symbol=symbol,
                    message=message,
                ))
    return sorted(set(findings), key=lambda v: v.sort_key())


def _strip_hash_comments(text: str) -> str:
    """Blank `#` comments outside quotes while preserving line/column positions."""
    out: list[str] = []
    i = 0
    n = len(text)
    quote: str | None = None
    while i < n:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if quote is None:
            if ch in ('"', "'"):
                quote = ch
                out.append(ch)
                i += 1
                continue
            if ch == "#":
                j = text.find("\n", i)
                if j < 0:
                    out.append(" " * (n - i))
                    i = n
                else:
                    out.append(" " * (j - i))
                    i = j
                continue
            out.append(ch)
            i += 1
            continue
        out.append(ch)
        if ch == "\\" and quote == '"' and i + 1 < n:
            out.append(nxt if nxt not in ("\n", "\r") else " ")
            i += 2
            continue
        if ch == quote:
            quote = None
        i += 1
    return "".join(out)


def _scan_phase4_v6_only_text(rel_path: str, stripped: str) -> list[Violation]:
    findings: list[Violation] = []
    for lineno, line in enumerate(stripped.splitlines(), 1):
        scan_line = line
        if rel_path.endswith((".c", ".h", ".cpp", ".cc", ".cxx", ".hpp", ".ld")):
            if _OPAQUE_LEGACY_LAYER_FWD_TYPEDEF_RE.match(line):
                scan_line = line.replace(
                    "litenpu_layer_desc_t", "OPAQUE_FORWARD_DECL"
                )
        findings.extend(_phase4_v6_only_match_violations(rel_path, lineno, scan_line))
    return sorted(set(findings), key=lambda v: v.sort_key())


def scan_phase4_v6_only_references(
    rel_path: str,
    text: str,
    *,
    tree: ast.AST | None = None,
) -> list[Violation]:
    """Forbid removed v5 package surfaces and ABI-min accept range in production code."""
    if not is_phase4_v6_only_scan_target(rel_path):
        return []
    suffix = Path(rel_path).suffix.lower()
    if suffix == ".py":
        if tree is None:
            try:
                tree = ast.parse(text, filename=rel_path)
            except SyntaxError:
                return []
        return _scan_phase4_v6_only_python(rel_path, text, tree)
    if rel_path.endswith((".c", ".h", ".cpp", ".cc", ".cxx", ".hpp", ".ld")):
        return _scan_phase4_v6_only_text(
            rel_path, _strip_c_comments_and_strings(text)
        )
    return _scan_phase4_v6_only_text(rel_path, _strip_hash_comments(text))


# Phase 6 Single-Emitter / Descriptor-Contract Mirror / Kernel Guard Rules -------------------------
# Rule-name constants (`DESC_EMITTER_RULE`, `DESC_MIRROR_RULE`, `KERNEL_OP_BRANCH_RULE`) are
# defined in the canonical Rule Names section at the top of this module.

_DESC_EMITTER_OWNER_REL = "compiler/plan_emitter.py"
_DESC_EMITTER_TOKEN_RE = re.compile(r"\blitenpu_emit_[A-Za-z0-9_]*\b")
_DESC_EMITTER_SCAN_PREFIXES = (
    "compiler/", "driver/", "demo/", "test/", "adapters/", "bench/", "deploy/",
    "soc/", "frontend/", "software/", "tools/", "core/", "targets/",
)
_DESC_EMITTER_SOURCE_SUFFIXES = frozenset({
    ".c", ".h", ".cpp", ".cc", ".cxx", ".hpp", ".py",
})

_HWD_GENERATED_CONTRACT_RELS = frozenset({
    "compiler/_hw_desc_contract_gen.py",
    "compiler/_plan_contract_gen.py",
    "compiler/_op_registry_gen.py",
    "compiler/_contract_gen.py",
    "driver/include/internal/litenpu_hw_desc_contract_gen.h",
    "driver/include/internal/litenpu_plan_contract_gen.h",
    "driver/include/internal/litenpu_op_registry_gen.h",
    "driver/include/internal/litenpu_capability_gen.h",
    "driver/kernel/include/uapi/litenpu_contract_gen.h",
})
_HWD_ORACLE_EXEMPT_RELS = frozenset({"compiler/emulator.py"})
_HWD_GENERATOR_EXEMPT_RELS = frozenset({"tools/gen_contracts.py"})
# Frozen public ABI/HAL headers and the retained PCIe boot ROM intentionally stay
# standalone (no internal generated header dependency); they are not runtime/mock/compiler
# descriptor emitters and are outside the Phase 6 generated-helper migration surface.
_HWD_FROZEN_PUBLIC_EXEMPT_RELS = frozenset({
    "software/include/litenpu_abi.h",
    "software/include/litenpu_hal.h",
    "software/pcie_boot_rom/main.c",
})
# Legacy standalone bare-metal Wishbone feeder simulation demo (hand-packs a micro-tile
# only for its self-contained RTL simulation; not a runtime/backend/compiler path).
_HWD_LEGACY_DEMO_EXEMPT_RELS = frozenset({
    "demo/baremetal/fpga_img_batch_feeder.py",
})
_HWD_DESC_MIRROR_SCAN_PREFIXES = (
    "compiler/", "driver/", "demo/", "adapters/", "soc/", "frontend/",
    "deploy/", "bench/", "tools/", "software/", "core/",
)
_HWD_DESC_SOURCE_SUFFIXES = frozenset({
    ".c", ".h", ".cpp", ".cc", ".cxx", ".hpp", ".py",
})

_HWD_DESC_UNIQUE_BITFIELD_FIELDS = (
    "quant_cfg", "window_cfg", "spatial_cfg", "pad_zp_cfg", "tile_coord",
    "in2_base", "in2_stride", "addr_space_cfg",
)
_HWD_DESC_BITFIELD_FIELDS = (*_HWD_DESC_UNIQUE_BITFIELD_FIELDS, "flags")

_HWD_DESC_FIELD_WORDS = (
    "QUANT_CFG", "WINDOW_CFG", "PAD_ZP_CFG", "SPATIAL_CFG", "TILE_COORD",
    "ADDR_SPACE_CFG", "IN2_BASE", "IN2_STRIDE",
)
_HWD_DESC_BITFIELD_PHRASES = (
    "ACCUM_INIT", "ACCUM_OUT", "PER_CHANNEL", "OP_MODE", "IN_DTYPE", "W_DTYPE",
    "M_VALID", "OUT_DTYPE", "FUSED_LUT", "ASYM_W_ZP", "MODIFIER", "SPATIAL_IM2COL",
    "OUT_ZP", "CLAMP_MIN", "CLAMP_MAX", "REUSE_EPI", "SP_CACHE_RESET",
    "TILE_BLOCKED_IN", "REUSE_LUT", "WIN_SW_HI", "WIN_SH_HI", "WIN_KW_HI",
    "WIN_KH_HI", "C_BLKS", "OW_START", "LUT_OFFSET", "KW_LO", "KH_LO", "SH_LO",
    "SW_LO", "IN_ZP", "IN2_ZP", "PAD_L", "PAD_T", "REQ_N", "MAX_C_VALID",
    "OUT_W", "VOCAB_ROWS", "IN_SPACE", "WEIGHT_SPACE", "EPI_SPACE", "OUT_SPACE",
    "IN2_SPACE", "LUT_SPACE", "IRQ_FENCE", "OP_SPACE_ID", "OPCODE",
)
_HWD_LAYOUT_SUFFIX_TOKENS = frozenset({
    "SHIFT", "MASK", "WIDTH", "OFFSET", "WORD", "BITS", "BYTES",
})
_HWD_STRONG_PREFIXES = (
    "LITENPU_FLAG_", "LITENPU_QUANT_", "LITENPU_W15_", "W15_", "HWD_",
    "LP_HWD_", "LP_HW_TILE_DESC_",
)
_HWD_STRONG_PHRASES = (
    "W15", "HWD", "TILE_DESC", "HW_TILE_DESC", "DESC_OPCODE", "DESC_OP",
    "HW_OP", "HW_OP_MODE", "DMA_SUBMODE",
)
_HWD_LITERAL_NUM_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:0x[0-9A-Fa-f]+|\d+)[uUlL]*(?![A-Za-z0-9_])"
)
_HWD_C_GEN_REF_RE = re.compile(
    r"\b(?:LP_HWD_|LP_HW_TILE_DESC_)[A-Za-z0-9_]*\b"
    r"|\blp_hwd_[A-Za-z0-9_]*\b"
)
_HWD_C_LITERAL_BITOP_RE = re.compile(
    r"(?:<<|>>)\s*(?:0x[0-9A-Fa-f]+|\d+)[uUlL]*\b"
    r"|&\s*(?:0x[0-9A-Fa-f]+|\d+)[uUlL]*\b"
    r"|\|\s*(?:0x[0-9A-Fa-f]+|\d+)[uUlL]*\b"
)
_HWD_C_FIELD_ACCESS_RE = re.compile(
    r"\b([A-Za-z_][A-Za-z0-9_]*)\s*(?:->|\.)\s*("
    + "|".join(_HWD_DESC_BITFIELD_FIELDS)
    + r")\b"
)
_HWD_PY_PACKER_FN_RE = re.compile(
    r"(?i)^_?(?:pack|encode|make|build|emit|compose)_+"
    r"(?:hw_|tile_|desc_|hwd_)?"
    r"(?:flags?|quant(?:_cfg)?|window(?:_cfg)?|pad_zp(?:_cfg)?|spatial_cfg|"
    r"tile_coord|in2_base|in2_stride|addr_space_cfg|hw_tile_desc|tile_desc)"
    r"(?:_[a-z0-9_]+)?$"
)
_HWD_PY_OPCODE_FN_RE = re.compile(
    r"(?i)^_?(?:pack|encode|make|build|emit|compose)_+"
    r"(?:hw_|tile_|desc_|hwd_)?"
    r"(?:w15|addr_space(?:_cfg|_word)?|opcode|desc_opcode|op_mode|dma_submode)"
    r"(?:_[a-z0-9_]+)?$"
)
_HWD_C_PACKER_FN_RE = re.compile(
    r"(?i)^(?:[a-z0-9]+_)?(?:pack|encode|make|build|emit|compose)_+"
    r"(?:hw_|tile_|desc_|hwd_)?"
    r"(?:flags?|quant(?:_cfg)?|window(?:_cfg)?|pad_zp(?:_cfg)?|spatial_cfg|"
    r"tile_coord|in2_base|in2_stride|addr_space_cfg|hw_tile_desc|tile_desc)"
    r"(?:_[a-z0-9_]+)?$"
)
_HWD_C_DESC_CONTEXT_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:litenpu_hw_tile_desc_t|w15|"
    + "|".join(_HWD_DESC_BITFIELD_FIELDS)
    + r")(?![A-Za-z0-9])"
)

_C_FN_DEF_HEAD_RE = re.compile(
    r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\([^;{}]*\)\s*\{"
)
_C_FN_KEYWORDS = frozenset({
    "if", "for", "while", "switch", "do", "else", "return", "sizeof", "case",
    "typeof", "goto",
})

# Kernel guard (P7-W1 table-driven kernel validation).
# driver/kernel/core/npu_graph.c now consumes the generated descriptor contract
# evaluator directly, so the legacy exemption set is empty and the full
# no-handwritten-op-branch rule applies to all kernel sources.
_KERNEL_LEGACY_OP_BRANCH_EXEMPTIONS: frozenset[tuple[str, str]] = frozenset()
_KERNEL_OP_MODE_TOKEN_RE = re.compile(
    r"\b(?:LITENPU_HW_OP_|LP_HWD_OP_MODE_|LITENPU_DMA_OP_|LP_HWD_DMA_SUBMODE_)"
    r"[A-Z0-9_]+\b"
)
_KERNEL_OP_IDENT_RE = re.compile(
    r"(?i)(?:^|_)(?:gemm|conv2d?|dwconv2d?|dw_conv2d?|maxpool2d?|avgpool2d?|"
    r"pool2d|elemwise(?:_add|_mul)?|lut_act|transpose2d?|"
    r"bmm(?:_dyn)?|layernorm|rmsnorm|row_softmax|softmax)(?:_|$)"
)
_KERNEL_HELPER_WORD_RE = re.compile(
    r"(?i)(?:^|_)(?:span|spans|account|accounts|validate|validate_desc|bounds|"
    r"range|extent|check|desc|descriptor|feature|features|size|rule|rules)(?:_|$)"
)
_KERNEL_SWITCH_RE = re.compile(r"\bswitch\s*\(([^)]*)\)")


def is_descriptor_emitter_scan_target(rel_path: str) -> bool:
    """Return True for source files covered by the Phase 6 emitter reintroduction ban."""
    if rel_path in (SELF_REL, BASELINE_REL_POSIX, _DESC_EMITTER_OWNER_REL):
        return False
    if rel_path.startswith(_EXCLUDED_REL_PREFIXES):
        return False
    if "/build/" in rel_path or rel_path.startswith("build/"):
        return False
    if not rel_path.startswith(_DESC_EMITTER_SCAN_PREFIXES):
        return False
    return Path(rel_path).suffix.lower() in _DESC_EMITTER_SOURCE_SUFFIXES


def scan_descriptor_emitter_reintroduction(
    rel_path: str,
    text: str,
    *,
    tree: ast.AST | None = None,
) -> list[Violation]:
    """Forbid reintroduction of the removed C op->HWTileDesc `litenpu_emit_*` emitter."""
    if not is_descriptor_emitter_scan_target(rel_path):
        return []
    findings: list[Violation] = []
    suffix = Path(rel_path).suffix.lower()
    if suffix == ".py":
        try:
            tokens = tokenize.generate_tokens(io.StringIO(text).readline)
            seen: set[tuple[int, str]] = set()
            for tok in tokens:
                if tok.type != tokenize.NAME:
                    continue
                if not _DESC_EMITTER_TOKEN_RE.fullmatch(tok.string):
                    continue
                key = (tok.start[0], tok.string)
                if key in seen:
                    continue
                seen.add(key)
                findings.append(Violation(
                    rule=DESC_EMITTER_RULE,
                    path=rel_path,
                    line=int(tok.start[0]),
                    symbol=tok.string,
                    message=(
                        "C op->HWTileDesc emitter `litenpu_emit_*` is forbidden outside "
                        f"the sole compiler emitter {_DESC_EMITTER_OWNER_REL}; found "
                        f"{tok.string!r} in {rel_path}"
                    ),
                ))
        except (tokenize.TokenError, IndentationError, SyntaxError):
            return []
        return sorted(set(findings), key=lambda v: v.sort_key())
    stripped = _strip_c_comments_and_strings(text)
    for lineno, line in enumerate(stripped.splitlines(), 1):
        for symbol in sorted(set(_DESC_EMITTER_TOKEN_RE.findall(line))):
            findings.append(Violation(
                rule=DESC_EMITTER_RULE,
                path=rel_path,
                line=lineno,
                symbol=symbol,
                message=(
                    "C op->HWTileDesc emitter `litenpu_emit_*` is forbidden outside "
                    f"the sole compiler emitter {_DESC_EMITTER_OWNER_REL}; found "
                    f"{symbol!r} in {rel_path}"
                ),
            ))
    return sorted(set(findings), key=lambda v: v.sort_key())


def is_descriptor_bitfield_mirror_scan_target(rel_path: str) -> bool:
    """Return True for non-kernel production sources covered by mirror-packer rules."""
    if rel_path in (SELF_REL, BASELINE_REL_POSIX):
        return False
    if rel_path in _HWD_GENERATED_CONTRACT_RELS:
        return False
    if rel_path in _HWD_ORACLE_EXEMPT_RELS:
        return False
    if rel_path in _HWD_GENERATOR_EXEMPT_RELS:
        return False
    if rel_path in _HWD_FROZEN_PUBLIC_EXEMPT_RELS:
        return False
    if rel_path in _HWD_LEGACY_DEMO_EXEMPT_RELS:
        return False
    if rel_path.startswith("driver/kernel/"):
        return False
    if rel_path.startswith(_EXCLUDED_REL_PREFIXES):
        return False
    if "/build/" in rel_path or rel_path.startswith("build/"):
        return False
    if not rel_path.startswith(_HWD_DESC_MIRROR_SCAN_PREFIXES):
        return False
    return Path(rel_path).suffix.lower() in _HWD_DESC_SOURCE_SUFFIXES


def is_kernel_handwritten_op_branch_scan_target(rel_path: str) -> bool:
    """Return True for kernel C/header sources covered by the Phase 7 guard."""
    if rel_path in (SELF_REL, BASELINE_REL_POSIX):
        return False
    if rel_path in _HWD_GENERATED_CONTRACT_RELS:
        return False
    if not rel_path.startswith("driver/kernel/"):
        return False
    if "/build/" in rel_path or rel_path.startswith("build/"):
        return False
    return Path(rel_path).suffix.lower() in (".c", ".h")


def _is_hwd_desc_layout_name(name: str) -> bool:
    """Classify macro/constant names mirroring HWTileDesc layout or opcode encoding."""
    up = str(name).upper()
    if up.startswith(_HWD_STRONG_PREFIXES):
        return True
    padded = "_" + up + "_"
    tokens = set(up.split("_"))
    if "W15" in tokens or "HWD" in tokens:
        return True
    if "TILE_DESC" in up or "HW_TILE_DESC" in up:
        return True
    if any(("_" + phrase + "_") in padded for phrase in _HWD_STRONG_PHRASES):
        return True
    if tokens & _HWD_LAYOUT_SUFFIX_TOKENS:
        if any(("_" + word + "_") in padded for word in _HWD_DESC_FIELD_WORDS):
            return True
        if any(("_" + phrase + "_") in padded for phrase in _HWD_DESC_BITFIELD_PHRASES):
            return True
    return False


def _c_function_spans(
    stripped: str,
) -> list[tuple[str, int, int, int, int, int]]:
    """Return top-level C function `(name, start, end, line, body_start, body_end)` spans."""
    text = _blank_c_preprocessor_lines(stripped)
    spans: list[tuple[str, int, int, int, int, int]] = []
    for match in _C_FN_DEF_HEAD_RE.finditer(text):
        name = match.group(1)
        if name in _C_FN_KEYWORDS:
            continue
        if _c_brace_depth_at(text, match.start()) != 0:
            continue
        open_idx = match.end() - 1
        depth = 0
        close_idx: int | None = None
        for idx in range(open_idx, len(text)):
            ch = text[idx]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    close_idx = idx
                    break
        if close_idx is None:
            continue
        line = text[:match.start()].count("\n") + 1
        spans.append((name, match.start(), close_idx + 1, line, open_idx + 1, close_idx))
    return spans


def _enclosing_c_function(
    spans: list[tuple[str, int, int, int, int, int]], offset: int
) -> str | None:
    best: tuple[str, int, int, int, int, int] | None = None
    for span in spans:
        if span[1] <= offset < span[2]:
            if best is None or span[1] >= best[1]:
                best = span
    return best[0] if best is not None else None


def _scan_c_hwd_constant_violations(
    rel_path: str,
    stripped: str,
    *,
    rule: str,
    subject: str,
) -> list[Violation]:
    findings: list[Violation] = []

    def add(line: int, symbol: str, detail: str) -> None:
        findings.append(Violation(
            rule=rule,
            path=rel_path,
            line=line,
            symbol=symbol,
            message=(
                f"{subject} must not mirror HWTileDesc bitfield/field/opcode constants "
                f"outside the generated contract ({detail}: {symbol!r})"
            ),
        ))

    raw_lines = stripped.splitlines()
    idx = 0
    while idx < len(raw_lines):
        line_no = idx + 1
        line = raw_lines[idx]
        while line.rstrip().endswith("\\") and idx + 1 < len(raw_lines):
            idx += 1
            line = line.rstrip()[:-1] + " " + raw_lines[idx]
        idx += 1
        match = re.match(r"\s*#\s*define\s+([A-Za-z_][A-Za-z0-9_]*)\s+(.+)$", line)
        if not match:
            continue
        name, rhs = match.group(1), match.group(2)
        if (
            _is_hwd_desc_layout_name(name)
            and _HWD_LITERAL_NUM_RE.search(rhs)
            and not _HWD_C_GEN_REF_RE.search(rhs)
        ):
            add(line_no, name, "literal #define")

    for enum_match in re.finditer(r"\benum\b[^{;]*\{([^}]*)\}", stripped, re.DOTALL):
        chunk = enum_match.group(1)
        base_offset = enum_match.start(1)
        base_line = stripped[:base_offset].count("\n") + 1
        pos = 0
        for entry in chunk.split(","):
            entry_start = pos
            pos += len(entry) + 1
            em = re.match(
                r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.+?)\s*$",
                entry,
                re.DOTALL,
            )
            if not em:
                continue
            name, rhs = em.group(1), em.group(2)
            if (
                _is_hwd_desc_layout_name(name)
                and _HWD_LITERAL_NUM_RE.search(rhs)
                and not _HWD_C_GEN_REF_RE.search(rhs)
            ):
                line = base_line + chunk[:entry_start].count("\n")
                add(line, name, "literal enum value")
    return sorted(set(findings), key=lambda v: v.sort_key())


def _blank_c_preprocessor_lines(stripped: str) -> str:
    """Blank preprocessor directives, including backslash-newline continuations.

    Preserves every newline and character offset so line numbers and token offsets
    remain aligned with the original source. A directive continues across physical
    lines while the line (excluding its line terminator) ends with a backslash.
    """
    lines = stripped.splitlines(keepends=True)
    out: list[str] = []
    idx = 0
    while idx < len(lines):
        line = lines[idx]
        if not line.lstrip().startswith("#"):
            out.append(line)
            idx += 1
            continue
        while True:
            out.append("".join(
                "\n" if ch == "\n" else ("\r" if ch == "\r" else " ")
                for ch in line
            ))
            body = line.rstrip("\r\n")
            continued = body.endswith("\\") or body.rstrip(" \t").endswith("\\")
            idx += 1
            if not continued or idx >= len(lines):
                break
            line = lines[idx]
    return "".join(out)


def _iter_c_statement_spans(stripped: str) -> list[tuple[int, str]]:
    text = _blank_c_preprocessor_lines(stripped)
    spans: list[tuple[int, str]] = []
    start = 0
    for match in re.finditer(r"[;{}]", text):
        spans.append((start, text[start:match.start()]))
        start = match.end()
    if start < len(text):
        spans.append((start, text[start:]))
    return spans


def _receiver_looks_like_desc(receiver: str) -> bool:
    return bool(
        receiver in ("d", "w", "w0", "desc", "hwd", "tile")
        or re.search(r"(?i)(?:desc|hwd|tile)$", receiver)
    )


def _collect_c_descriptor_field_bitops(
    rel_path: str,
    stripped: str,
) -> list[tuple[int, str, str | None, str]]:
    """Return `(line, field, enclosing_function, statement)` for manual field bitops."""
    findings: list[tuple[int, str, str | None, str]] = []
    funcs = _c_function_spans(stripped)
    for stmt_offset, stmt in _iter_c_statement_spans(stripped):
        if not _HWD_C_LITERAL_BITOP_RE.search(stmt):
            continue
        for field_match in _HWD_C_FIELD_ACCESS_RE.finditer(stmt):
            receiver, field = field_match.group(1), field_match.group(2)
            if field == "flags" and not _receiver_looks_like_desc(receiver):
                continue
            abs_offset = stmt_offset + field_match.start()
            line = stripped[:abs_offset].count("\n") + 1
            enclosing = _enclosing_c_function(funcs, abs_offset)
            findings.append((line, field, enclosing, stmt.strip()))
    return findings


def _find_c_literal_packer_functions(
    rel_path: str,
    stripped: str,
) -> list[tuple[int, str]]:
    findings: list[tuple[int, str]] = []
    for name, _start, _end, line, body_start, body_end in _c_function_spans(stripped):
        if not _HWD_C_PACKER_FN_RE.match(name):
            continue
        body = stripped[body_start:body_end]
        if not _HWD_C_DESC_CONTEXT_RE.search(name + " " + body):
            continue
        if not _HWD_C_LITERAL_BITOP_RE.search(body):
            continue
        if _HWD_C_GEN_REF_RE.search(body):
            continue
        findings.append((line, name))
    return findings


def _py_expr_has_literal_int(node: ast.AST) -> bool:
    for child in ast.walk(node):
        if (
            isinstance(child, ast.Constant)
            and isinstance(child.value, int)
            and not isinstance(child.value, bool)
        ):
            return True
    return False


def _py_expr_has_literal_bitop(node: ast.AST) -> bool:
    for child in ast.walk(node):
        if isinstance(child, ast.BinOp) and isinstance(
            child.op, (ast.LShift, ast.RShift, ast.BitAnd, ast.BitOr, ast.BitXor)
        ):
            if _py_expr_has_literal_int(child):
                return True
    return False


def _py_node_has_hwd_gen_ref(node: ast.AST) -> bool:
    for child in ast.walk(node):
        if isinstance(child, ast.Name):
            if child.id in ("_HW_DESC_GEN", "hwd"):
                return True
            if child.id.startswith(("HWD_", "LP_HWD_", "LP_HW_TILE_DESC_")):
                return True
        elif isinstance(child, ast.Attribute):
            if child.attr.startswith(("HWD_", "LP_HWD_", "LP_HW_TILE_DESC_")):
                return True
            if isinstance(child.value, ast.Name) and child.value.id in (
                "_HW_DESC_GEN", "hwd",
            ):
                return True
    return False


def _scan_hwd_mirror_python(
    rel_path: str,
    text: str,
    tree: ast.AST,
) -> list[Violation]:
    findings: list[Violation] = []

    def add(node: ast.AST, symbol: str, detail: str) -> None:
        findings.append(Violation(
            rule=DESC_MIRROR_RULE,
            path=rel_path,
            line=int(getattr(node, "lineno", 1) or 1),
            symbol=symbol,
            message=(
                "hand-written mirrored HWTileDesc bitfield/field/packer logic is "
                "forbidden outside generated contract helpers "
                f"({detail}: {symbol!r}); use litenpu.compiler._hw_desc_contract_gen"
            ),
        ))

    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            value = node.value
            if value is None:
                continue
            for target in targets:
                if isinstance(target, ast.Name):
                    name = target.id
                elif isinstance(target, ast.Attribute):
                    name = target.attr
                else:
                    continue
                if name.isupper() and _is_hwd_desc_layout_name(name):
                    if (
                        (_py_expr_has_literal_int(value) or _py_expr_has_literal_bitop(value))
                        and not _py_node_has_hwd_gen_ref(value)
                    ):
                        add(node, name, "literal descriptor constant")
                elif name in _HWD_DESC_UNIQUE_BITFIELD_FIELDS:
                    if (
                        _py_expr_has_literal_bitop(value)
                        and not _py_node_has_hwd_gen_ref(value)
                    ):
                        add(node, name, "manual descriptor field bitfield composition")
        elif isinstance(node, ast.Dict):
            for key, value in zip(node.keys, node.values):
                if not (
                    isinstance(key, ast.Constant)
                    and isinstance(key.value, str)
                    and key.value in _HWD_DESC_UNIQUE_BITFIELD_FIELDS
                ):
                    continue
                if (
                    _py_expr_has_literal_bitop(value)
                    and not _py_node_has_hwd_gen_ref(value)
                ):
                    add(value, key.value, "manual descriptor dict field packing")
        elif isinstance(node, ast.keyword) and node.arg:
            if node.arg not in _HWD_DESC_UNIQUE_BITFIELD_FIELDS:
                continue
            if (
                _py_expr_has_literal_bitop(node.value)
                and not _py_node_has_hwd_gen_ref(node.value)
            ):
                add(node.value, node.arg, "manual descriptor keyword field packing")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if not (
                _HWD_PY_PACKER_FN_RE.match(node.name)
                or _HWD_PY_OPCODE_FN_RE.match(node.name)
            ):
                continue
            body_nodes = [stmt for stmt in node.body if not isinstance(
                stmt, (ast.FunctionDef, ast.AsyncFunctionDef)
            )]
            has_bitop = any(_py_expr_has_literal_bitop(stmt) for stmt in body_nodes)
            has_gen_ref = any(_py_node_has_hwd_gen_ref(stmt) for stmt in body_nodes)
            if has_bitop and not has_gen_ref:
                add(node, node.name, "manual descriptor packer/opcode encoder function")
    return sorted(set(findings), key=lambda v: v.sort_key())


def scan_descriptor_bitfield_mirror(
    rel_path: str,
    text: str,
    *,
    tree: ast.AST | None = None,
) -> list[Violation]:
    """Forbid hand-written mirrored HWTileDesc constants/packers in production sources."""
    if not is_descriptor_bitfield_mirror_scan_target(rel_path):
        return []
    suffix = Path(rel_path).suffix.lower()
    if suffix == ".py":
        if tree is None:
            try:
                tree = ast.parse(text, filename=rel_path)
            except SyntaxError:
                return []
        return _scan_hwd_mirror_python(rel_path, text, tree)
    if suffix not in (".c", ".h", ".cpp", ".cc", ".cxx", ".hpp"):
        return []
    stripped = _strip_c_comments_and_strings(text)
    findings: list[Violation] = []
    findings.extend(_scan_c_hwd_constant_violations(
        rel_path,
        stripped,
        rule=DESC_MIRROR_RULE,
        subject="production source",
    ))
    for line, field, _enclosing, _stmt in _collect_c_descriptor_field_bitops(
        rel_path, stripped
    ):
        findings.append(Violation(
            rule=DESC_MIRROR_RULE,
            path=rel_path,
            line=line,
            symbol=field,
            message=(
                "hand-written mirrored HWTileDesc bitfield/field composition is "
                f"forbidden in {rel_path} (field {field!r}); use generated "
                "LP_HWD_* constants/inline codecs or compiler/plan_emitter.py"
            ),
        ))
    for line, name in _find_c_literal_packer_functions(rel_path, stripped):
        findings.append(Violation(
            rule=DESC_MIRROR_RULE,
            path=rel_path,
            line=line,
            symbol=name,
            message=(
                "duplicate hand-written HWTileDesc packer/opcode encoder function "
                f"{name!r} is forbidden in {rel_path}; compiler/plan_emitter.py is "
                "the sole op->descriptor emitter and generated helpers own field packing"
            ),
        ))
    return sorted(set(findings), key=lambda v: v.sort_key())


def _is_per_op_kernel_helper_name(name: str) -> bool:
    return bool(
        _KERNEL_OP_IDENT_RE.search(name)
        and _KERNEL_HELPER_WORD_RE.search(name)
    )


def scan_kernel_handwritten_op_branch(rel_path: str, text: str) -> list[Violation]:
    """Guard kernel sources against new mirrored constants / hand-written op branches.

    Active kernel guard for the Phase 7 table-driven validator:
    * rejects hand-written mirrored descriptor layout constants anywhere in
      `driver/kernel/`;
    * rejects manual `HWTileDesc` field bitfield operations;
    * rejects duplicate descriptor packer functions;
    * rejects hand-written per-op (`HWOpMode`/`DMAOpSubMode`) validation/span
      switch/if-chain helpers or op-specific span helper definitions.
    `_KERNEL_LEGACY_OP_BRANCH_EXEMPTIONS` is empty after the P7-W1 table-driven
    `npu_graph.c` migration, so the full no-op-branch rule applies everywhere.
    """
    if not is_kernel_handwritten_op_branch_scan_target(rel_path):
        return []
    stripped = _strip_c_comments_and_strings(text)
    findings: list[Violation] = []
    findings.extend(_scan_c_hwd_constant_violations(
        rel_path,
        stripped,
        rule=KERNEL_OP_BRANCH_RULE,
        subject="kernel source",
    ))
    for line, field, enclosing, _stmt in _collect_c_descriptor_field_bitops(
        rel_path, stripped
    ):
        if enclosing is not None and (
            (rel_path, enclosing) in _KERNEL_LEGACY_OP_BRANCH_EXEMPTIONS
        ):
            continue
        findings.append(Violation(
            rule=KERNEL_OP_BRANCH_RULE,
            path=rel_path,
            line=line,
            symbol=field,
            message=(
                "kernel source must consume generated HWTileDesc bitfield helpers; "
                f"manual descriptor field bitfield operation on {field!r} in "
                f"{enclosing or '<top-level>'} is forbidden"
            ),
        ))
    for line, name in _find_c_literal_packer_functions(rel_path, stripped):
        if (rel_path, name) in _KERNEL_LEGACY_OP_BRANCH_EXEMPTIONS:
            continue
        findings.append(Violation(
            rule=KERNEL_OP_BRANCH_RULE,
            path=rel_path,
            line=line,
            symbol=name,
            message=(
                "kernel source must not define hand-written HWTileDesc packer/opcode "
                f"encoder {name!r}; consume generated descriptor tables/helpers"
            ),
        ))
    for name, _start, _end, line, body_start, body_end in _c_function_spans(stripped):
        if (rel_path, name) in _KERNEL_LEGACY_OP_BRANCH_EXEMPTIONS:
            continue
        body = stripped[body_start:body_end]
        op_tokens = sorted(set(_KERNEL_OP_MODE_TOKEN_RE.findall(body)))
        per_op_helper = _is_per_op_kernel_helper_name(name)
        switch_on_op = False
        for switch_match in _KERNEL_SWITCH_RE.finditer(body):
            if re.search(r"\b(?:op_mode|submode)\b", switch_match.group(1)):
                switch_on_op = True
                break
        if not (op_tokens or per_op_helper or switch_on_op):
            continue
        detail = []
        if op_tokens:
            detail.append("op-mode constants " + ",".join(op_tokens[:4]))
        if per_op_helper:
            detail.append("per-op helper name")
        if switch_on_op:
            detail.append("switch on op_mode/submode")
        findings.append(Violation(
            rule=KERNEL_OP_BRANCH_RULE,
            path=rel_path,
            line=line,
            symbol=name,
            message=(
                "hand-written per-op kernel descriptor validation/span branch is "
                f"forbidden in {name!r} ({'; '.join(detail)}); kernel must use the "
                "generated descriptor contract evaluator/tables (no handwritten "
                "per-op switch/if chains)"
            ),
        ))
    return sorted(set(findings), key=lambda v: v.sort_key())


# Frozen C CPU Fallback Surface Guard (P3.S2) ------------------------------------------------------

_CPU_FALLBACK_OP_TOKEN_RE = re.compile(r"\bLITENPU_OP_[A-Z0-9_]+\b")
_CPU_FALLBACK_CASE_LABEL_RE = re.compile(r"\bcase\s+([^:;{}]+?)\s*:")


def is_cpu_fallback_freeze_scan_target(rel_path: str) -> bool:
    """Return True for production `driver/` C files matching the frozen fallback prefixes."""
    if not rel_path.startswith("driver/"):
        return False
    parts = Path(rel_path).parts
    if any(part in _EXCLUDED_DIRS for part in parts):
        return False
    name = Path(rel_path).name
    if not name.endswith(".c"):
        return False
    return name.startswith(CPU_FALLBACK_FILE_PREFIXES)


def _parse_c_function_header(
    header: str, stmt_start: int, full_text: str
) -> tuple[str, bool, int] | None:
    """Return `(name, is_static, name_offset)` for a top-level C function header."""
    h = header.strip()
    if not h or not h.endswith(")") or "=" in h:
        return None
    depth = 0
    open_idx: int | None = None
    for idx in range(len(h) - 1, -1, -1):
        ch = h[idx]
        if ch == ")":
            depth += 1
        elif ch == "(":
            depth -= 1
            if depth == 0:
                open_idx = idx
                break
    if open_idx is None:
        return None
    match = re.search(r"([A-Za-z_][A-Za-z0-9_]*)\s*$", h[:open_idx])
    if match is None:
        return None
    name = match.group(1)
    if name in _C_FN_KEYWORDS:
        return None
    leading = len(header) - len(header.lstrip())
    name_offset = stmt_start + leading + match.start(1)
    if name_offset >= len(full_text):
        return None
    is_static = bool(re.search(r"\bstatic\b", h[:match.start()]))
    return name, is_static, name_offset


def _c_function_definitions(stripped: str) -> list[tuple[str, bool, int, int, int]]:
    """Return top-level C function definitions `(name, is_static, line, body_start, body_end)`."""
    defs: list[tuple[str, bool, int, int, int]] = []
    n = len(stripped)
    depth = 0
    stmt_start = 0
    idx = 0
    while idx < n:
        ch = stripped[idx]
        if ch == "{":
            if depth == 0:
                header = stripped[stmt_start:idx]
                parsed = _parse_c_function_header(header, stmt_start, stripped)
                if parsed is not None:
                    name, is_static, name_offset = parsed
                    body_depth = 0
                    close_idx: int | None = None
                    for scan in range(idx, n):
                        if stripped[scan] == "{":
                            body_depth += 1
                        elif stripped[scan] == "}":
                            body_depth -= 1
                            if body_depth == 0:
                                close_idx = scan
                                break
                    if close_idx is not None:
                        line = stripped[:name_offset].count("\n") + 1
                        defs.append((name, is_static, line, idx + 1, close_idx))
                        idx = close_idx + 1
                        stmt_start = idx
                        depth = 0
                        continue
                depth = 1
            else:
                depth += 1
        elif ch == "}":
            if depth > 0:
                depth -= 1
            if depth == 0:
                stmt_start = idx + 1
        elif ch == ";" and depth == 0:
            stmt_start = idx + 1
        idx += 1
    return defs


def _cpu_fallback_symbol_violations(
    rel_path: str, defs: list[tuple[str, bool, int, int, int]]
) -> list[Violation]:
    expected_exports = CPU_FALLBACK_FROZEN_EXPORTS.get(rel_path, frozenset())
    expected_statics = CPU_FALLBACK_FROZEN_STATIC_FUNCTIONS.get(rel_path, frozenset())
    findings: list[Violation] = []
    seen = Counter(name for name, _static, _line, _bs, _be in defs)
    reported_duplicates: set[str] = set()
    for name, is_static, line, _body_start, _body_end in defs:
        if seen[name] > 1 and name not in reported_duplicates:
            findings.append(Violation(
                rule=RULE_CPU_FALLBACK_SYMBOL_SET,
                path=rel_path,
                line=line,
                symbol=name,
                message=(
                    "duplicate function definition in frozen C CPU fallback module "
                    f"({name!r}); new handlers/exports are forbidden without an "
                    "approved exception and whitelist update"
                ),
            ))
            reported_duplicates.add(name)
            continue
        if is_static:
            if name not in expected_statics:
                if name in expected_exports:
                    detail = "frozen exported symbol visibility changed to static"
                else:
                    detail = "new unregistered static C CPU fallback handler"
                findings.append(Violation(
                    rule=RULE_CPU_FALLBACK_SYMBOL_SET,
                    path=rel_path,
                    line=line,
                    symbol=name,
                    message=(
                        f"{detail} ({name!r}) forbidden in frozen file {rel_path}; "
                        "C CPU fallback surface is frozen"
                    ),
                ))
        else:
            if name not in expected_exports:
                if name in expected_statics:
                    detail = "frozen static helper visibility changed to exported"
                else:
                    detail = "new unregistered exported C CPU fallback symbol/handler"
                findings.append(Violation(
                    rule=RULE_CPU_FALLBACK_SYMBOL_SET,
                    path=rel_path,
                    line=line,
                    symbol=name,
                    message=(
                        f"{detail} ({name!r}) forbidden in frozen file {rel_path}; "
                        "C CPU fallback surface is frozen"
                    ),
                ))
    for name in sorted(expected_exports | expected_statics):
        if seen.get(name, 0) == 0:
            findings.append(Violation(
                rule=RULE_CPU_FALLBACK_SYMBOL_SET,
                path=rel_path,
                line=1,
                symbol=name,
                message=(
                    f"frozen C CPU fallback function {name!r} missing from {rel_path}; "
                    "update the whitelist intentionally only via approved exception"
                ),
            ))
    return findings


def _cpu_fallback_op_function_violations(
    rel_path: str,
    stripped: str,
    defs: list[tuple[str, bool, int, int, int]],
    function_name: str,
    rule: str,
    expected_cases: tuple[str, ...],
    expected_counts: dict[str, int] | None,
) -> list[Violation]:
    matches = [d for d in defs if d[0] == function_name]
    if not matches:
        return [Violation(
            rule=rule,
            path=rel_path,
            line=1,
            symbol=function_name,
            message=(
                f"frozen C CPU fallback dispatch function {function_name!r} missing "
                f"from {rel_path}"
            ),
        )]
    _name, _static, fn_line, body_start, body_end = matches[0]
    body = stripped[body_start:body_end]
    findings: list[Violation] = []
    expected_set = set(expected_cases)
    count_map = (
        dict(expected_counts)
        if expected_counts is not None
        else {op: 1 for op in expected_cases}
    )
    case_entries: list[tuple[str, int]] = []
    for match in _CPU_FALLBACK_CASE_LABEL_RE.finditer(body):
        label = match.group(1).strip()
        line = stripped[:body_start + match.start()].count("\n") + 1
        case_entries.append((label, line))
    case_counts = Counter(label for label, _line in case_entries)
    case_issue_symbols: set[str] = set()
    for label, line in case_entries:
        if label not in expected_set:
            case_issue_symbols.add(label)
    seen_unexpected_cases: set[str] = set()
    for label, line in case_entries:
        if label not in expected_set and label not in seen_unexpected_cases:
            seen_unexpected_cases.add(label)
            findings.append(Violation(
                rule=rule,
                path=rel_path,
                line=line,
                symbol=label,
                message=(
                    f"new/unexpected op case or branch {label!r} in frozen "
                    f"{function_name}; adding C CPU fallback ops is forbidden"
                ),
            ))
    for label in sorted(expected_set):
        actual = case_counts.get(label, 0)
        if actual == 0:
            case_issue_symbols.add(label)
            findings.append(Violation(
                rule=rule,
                path=rel_path,
                line=fn_line,
                symbol=label,
                message=(
                    f"frozen op case {label!r} removed from {function_name}; exact "
                    "whitelist requires intentional approved update"
                ),
            ))
        elif actual > 1:
            case_issue_symbols.add(label)
            lines = [line for lab, line in case_entries if lab == label]
            findings.append(Violation(
                rule=rule,
                path=rel_path,
                line=lines[1],
                symbol=label,
                message=(
                    f"duplicate frozen op case {label!r} in {function_name} "
                    f"(found {actual} case labels, expected 1)"
                ),
            ))
    token_entries: list[tuple[str, int]] = []
    for match in _CPU_FALLBACK_OP_TOKEN_RE.finditer(body):
        line = stripped[:body_start + match.start()].count("\n") + 1
        token_entries.append((match.group(0), line))
    token_counts = Counter(token for token, _line in token_entries)
    for token in sorted(set(token_counts) | set(count_map)):
        if token in case_issue_symbols:
            continue
        actual = token_counts.get(token, 0)
        expected = count_map.get(token, 0)
        if actual > expected:
            lines = [line for tok, line in token_entries if tok == token]
            line = lines[expected] if expected < len(lines) else fn_line
            findings.append(Violation(
                rule=rule,
                path=rel_path,
                line=line,
                symbol=token,
                message=(
                    f"new/extra op branch token {token!r} in frozen {function_name} "
                    f"(expected {expected} occurrence(s), found {actual})"
                ),
            ))
        elif actual < expected:
            findings.append(Violation(
                rule=rule,
                path=rel_path,
                line=fn_line,
                symbol=token,
                message=(
                    f"frozen op branch token {token!r} removed/reduced in {function_name} "
                    f"(expected {expected} occurrence(s), found {actual})"
                ),
            ))
    return findings


def _cpu_fallback_unregistered_op_tokens(
    rel_path: str,
    stripped: str,
    defs: list[tuple[str, bool, int, int, int]],
    masked_functions: set[str],
) -> list[Violation]:
    allowed = CPU_FALLBACK_FROZEN_FILE_OPS.get(rel_path, frozenset())
    chars = list(stripped)
    for name, _static, _line, body_start, body_end in defs:
        if name not in masked_functions:
            continue
        for idx in range(body_start, body_end):
            if chars[idx] != "\n":
                chars[idx] = " "
    masked = "".join(chars)
    findings: list[Violation] = []
    seen: set[str] = set()
    for match in _CPU_FALLBACK_OP_TOKEN_RE.finditer(masked):
        token = match.group(0)
        if token in allowed or token in seen:
            continue
        seen.add(token)
        findings.append(Violation(
            rule=RULE_CPU_FALLBACK_OP_BRANCH_SET,
            path=rel_path,
            line=stripped[:match.start()].count("\n") + 1,
            symbol=token,
            message=(
                f"unexpected op token {token!r} outside frozen C CPU fallback op "
                f"surface in {rel_path}"
            ),
        ))
    return findings


def scan_cpu_fallback_freeze(rel_path: str, text: str) -> list[Violation]:
    """Enforce the frozen C CPU fallback file/op/symbol whitelists."""
    if not is_cpu_fallback_freeze_scan_target(rel_path):
        return []
    findings: list[Violation] = []
    if rel_path not in CPU_FALLBACK_FROZEN_FILE_SET:
        findings.append(Violation(
            rule=RULE_CPU_FALLBACK_FILE_SET,
            path=rel_path,
            line=1,
            symbol=Path(rel_path).name,
            message=(
                "new C CPU fallback module file forbidden under `driver/`; frozen "
                "file set is exactly "
                + ", ".join(CPU_FALLBACK_FROZEN_FILES)
            ),
        ))
        return sorted(set(findings), key=lambda v: v.sort_key())

    stripped = _blank_c_preprocessor_lines(
        _strip_c_comments_and_strings(text)
    )
    defs = _c_function_definitions(stripped)
    findings.extend(_cpu_fallback_symbol_violations(rel_path, defs))

    masked_functions: set[str] = set()
    if rel_path == "driver/common/litenpu_cpu_fallback.c":
        masked_functions.add("cf_exec_op_with_layout")
        findings.extend(_cpu_fallback_op_function_violations(
            rel_path,
            stripped,
            defs,
            "cf_exec_op_with_layout",
            RULE_CPU_FALLBACK_OP_CASE_SET,
            CPU_FALLBACK_FROZEN_CF_EXEC_CASES,
            None,
        ))
    elif rel_path == "driver/common/litenpu_cpu_step.c":
        masked_functions.update({"cs_build_desc_impl", "cs_validate_operands"})
        findings.extend(_cpu_fallback_op_function_violations(
            rel_path,
            stripped,
            defs,
            "cs_build_desc_impl",
            RULE_CPU_FALLBACK_OP_BRANCH_SET,
            CPU_FALLBACK_FROZEN_CS_BUILD_DESC_CASES,
            CPU_FALLBACK_FROZEN_CS_BUILD_DESC_OP_COUNTS,
        ))
        findings.extend(_cpu_fallback_op_function_violations(
            rel_path,
            stripped,
            defs,
            "cs_validate_operands",
            RULE_CPU_FALLBACK_OP_BRANCH_SET,
            CPU_FALLBACK_FROZEN_CS_VALIDATE_CASES,
            CPU_FALLBACK_FROZEN_CS_VALIDATE_OP_COUNTS,
        ))
    findings.extend(_cpu_fallback_unregistered_op_tokens(
        rel_path, stripped, defs, masked_functions
    ))
    return sorted(set(findings), key=lambda v: v.sort_key())


# Operator Registry Parity (P8.S7 metric scanner) ---------------------------------------------------
# This is the shared, side-effect-free evaluator behind the `operator_registry_parity_failures`
# ownership metric (P8.S7+).  It is deliberately not a `RULE_NAMES` entry: P8.S7 activates only the
# parity metric, while the P8.S8 manual-mirror guard adds its own zero-baseline rule.  The scanner
# reads every artifact from the supplied `repo_root` (so synthetic/tamper fixture trees are checked
# statically instead of importing live modules from this checkout).

OPERATOR_REGISTRY_PARITY_RULE = "operator_registry_parity"
OPERATOR_REGISTRY_PARITY_OWNER_GROUP = "operator_registry"
_OPERATOR_PARITY_LIVENESS_FAMILIES = (
    "NONE",
    "GEMM_CONV",
    "NORM",
    "POINTWISE",
    "TRANSPOSE",
    "GATHER",
    "DATA_MOVE",
    "CPU_FALLBACK",
    "LAYOUT",
    "SYNC",
    "UNKNOWN",
)
_OPERATOR_PARITY_LIVENESS_ASSIGNABLE = frozenset(_OPERATOR_PARITY_LIVENESS_FAMILIES[:7])
_OPERATOR_PARITY_DIAG_GROUPS = ("MAC", "NORM", "POINTWISE_SIMPLE", "METADATA_CPU")
_OPERATOR_PARITY_FROZEN_FLAGS = (
    "cf_exec_case",
    "cs_build_desc_switch_case",
    "cs_build_desc_token",
    "cs_validate_case",
    "cs_step_helpers_token",
)
_OPERATOR_PARITY_DISPATCH_EXCEPTION_NOTE = (
    "Folded by the ONNX frontend constant-expression prepass; "
    "not a node-dispatch operator."
)
_OPERATOR_PARITY_REQUIRED_FILES = (
    "spec/plan_contract.json",
    "spec/ops.json",
    "compiler/_plan_contract_gen.py",
    "driver/include/internal/litenpu_plan_contract_gen.h",
    "compiler/_op_registry_gen.py",
    "driver/include/internal/litenpu_op_registry_gen.h",
    "compiler/operators.py",
    "compiler/capabilities.py",
    "compiler/compiler_diagnostics.py",
    "compiler/frontend_onnx.py",
    "compiler/onnx_frontend/utils.py",
    "compiler/passes/entry_binding.py",
    "compiler/passes/pad_elimination.py",
    "compiler/passes/fallback_diagnostics.py",
    "common.py",
    "driver/include/internal/litenpu_hw_regs.h",
    "driver/common/litenpu_liveness.c",
    "driver/include/internal/litenpu_liveness.h",
    "driver/common/litenpu_plan_validator_payload.c",
    "driver/common/litenpu_cpu_fallback.c",
    "driver/common/litenpu_cpu_fallback_ops.c",
    "driver/common/litenpu_cpu_step.c",
    "driver/common/litenpu_cpu_step_helpers.c",
    "test/test_step_kind_coverage.py",
    "test/model_matrix/builders.py",
    "test/model_matrix/models.json",
    "test/harness/models.py",
)
_OPERATOR_PARITY_EXEMPT_POLICY_SETS = (
    ("compiler/capabilities.py", "_W4_DTYPE_CAPABLE_ONNX_OPS", "onnx"),
    ("compiler/capabilities.py", "_CORE_BASE_EPILOGUE_PRODUCERS", "onnx"),
    ("compiler/capabilities.py", "_CORE_BASE_BIAS_PRODUCERS", "onnx"),
    ("compiler/passes/entry_binding.py", "_FUSABLE_PRE_OPS", "optype"),
    ("compiler/passes/entry_binding.py", "_SPATIAL_POOL_OPS", "optype"),
    ("compiler/passes/pad_elimination.py", "_STRIDED_ENTRY_CONSUMER_OPS", "optype"),
    ("compiler/passes/fallback_diagnostics.py", "_GLUE_CPU_OPS", "optype"),
)
_OPERATOR_PARITY_REMOVED_CAPABILITY_SYMBOLS = frozenset({
    "_ONNX_NONLINEAR_OPS",
    "_ONNX_BOUNDARY_OP_NAMES",
    "_ONNX_LINEAR_OP_NAMES",
    "_ONNX_SPATIAL_POOL_OP_NAMES",
    "_ONNX_TRANSFORMER_OP_NAMES",
    "_ONNX_POINTWISE_OP_NAMES",
    "_ONNX_CPU_FALLBACK_OP_NAMES",
})
_OPERATOR_PARITY_OPERATOR_PUBLIC_API = frozenset({
    "op_names",
    "op_aliases",
    "op_codes",
    "op_exists",
    "canonical_op_name",
    "op_code",
    "op_metadata",
    "ops_with_boundary_passthrough",
    "boundary_passthrough_op_names",
    "op_onnx_members",
    "op_frozen_surface",
    "diagnostic_groups",
    "diagnostic_group_ops",
    "diagnostic_groups_for_op",
    "liveness_families",
    "liveness_family_ops",
    "liveness_family_for_op",
    "frozen_tokens",
    "onnx_op_names",
    "onnx_op_exists",
    "onnx_metadata",
    "onnx_dispatch_ops",
    "onnx_dispatch_exceptions",
    "onnx_nonlinear_ops",
    "onnx_static_const_ops",
})
_OPERATOR_PARITY_DIAGNOSTIC_GROUP_ASSIGNMENTS = (
    ("_MAC_OPS", "MAC"),
    ("_NORM_OPS", "NORM"),
    ("_POINTWISE_SIMPLE_OPS", "POINTWISE_SIMPLE"),
    ("_METADATA_CPU_OPS", "METADATA_CPU"),
)
_GEN_CONTRACTS_PARITY_MODULE: Any = None


def _operator_parity_finding(
    rel_path: str,
    symbol: str,
    message: str,
    line: int = 1,
) -> Violation:
    return Violation(
        rule=OPERATOR_REGISTRY_PARITY_RULE,
        path=rel_path,
        line=int(line),
        symbol=str(symbol),
        message=str(message),
    )


def _load_gen_contracts_for_parity() -> Any:
    """Load the pure generator module once for schema validation / rendered-artifact parity."""
    global _GEN_CONTRACTS_PARITY_MODULE
    if _GEN_CONTRACTS_PARITY_MODULE is not None:
        return _GEN_CONTRACTS_PARITY_MODULE
    path = REPO_ROOT / "tools" / "gen_contracts.py"
    spec = importlib.util.spec_from_file_location("_litenpu_gen_contracts_parity", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load generator for parity: {path.name}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    _GEN_CONTRACTS_PARITY_MODULE = module
    return module


def _operator_parity_json_loads(text: str) -> Any:
    def _no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON key {key!r}")
            result[key] = value
        return result

    return json.loads(text, object_pairs_hook=_no_duplicates)


def _op_ast_find_assignments(tree: ast.AST, name: str) -> list[ast.AST]:
    found: list[ast.AST] = []
    for node in getattr(tree, "body", ()):
        if isinstance(node, ast.Assign):
            if any(
                isinstance(target, ast.Name) and target.id == name
                for target in node.targets
            ):
                found.append(node)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            if node.target.id == name:
                found.append(node)
    return found


def _op_ast_assignment_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Assign) and len(node.targets) == 1:
        target = node.targets[0]
        if isinstance(target, ast.Name):
            return target.id
    if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
        return node.target.id
    return None


def _op_ast_call_qualified(node: ast.AST) -> str | None:
    if not isinstance(node, ast.Call):
        return None
    func = node.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
        return f"{func.value.id}.{func.attr}"
    return None


def _op_ast_is_operators_call(node: ast.AST, attr: str) -> bool:
    return (
        isinstance(node, ast.Call)
        and _op_ast_call_qualified(node) == f"operators.{attr}"
    )


def _op_ast_function(tree: ast.AST, name: str) -> ast.FunctionDef | ast.AsyncFunctionDef | None:
    for node in getattr(tree, "body", ()):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            return node
    return None


def _op_ast_contains_call(node: ast.AST, qualified: str) -> bool:
    return any(
        _op_ast_call_qualified(child) == qualified
        for child in ast.walk(node)
    )


def _op_ast_contains_meta_key(node: ast.AST, key: str) -> bool:
    for child in ast.walk(node):
        if isinstance(child, ast.Subscript):
            sl = child.slice
            if isinstance(sl, ast.Constant) and sl.value == key:
                if isinstance(child.value, ast.Name) and child.value.id == "meta":
                    return True
    return False


def _op_ast_docstring_nodes(tree: ast.AST) -> set[int]:
    ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            body = getattr(node, "body", ())
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
                if isinstance(body[0].value.value, str):
                    ids.add(id(body[0].value))
    return ids


def _op_ast_string_constants(tree: ast.AST, *, skip_docstrings: bool = True) -> list[tuple[int, str]]:
    doc_ids = _op_ast_docstring_nodes(tree) if skip_docstrings else set()
    out: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and id(node) not in doc_ids
        ):
            out.append((int(getattr(node, "lineno", 1) or 1), node.value))
    return out


def _op_ast_module_assignment_op_literals(
    rel_path: str,
    tree: ast.AST,
    names: set[str],
    *,
    allowed_assignments: frozenset[str] = frozenset(),
) -> list[Violation]:
    findings: list[Violation] = []
    for node in getattr(tree, "body", ()):
        if not isinstance(node, (ast.Assign, ast.AnnAssign)):
            continue
        symbols: list[str] = []
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    symbols.append(target.id)
        elif isinstance(node.target, ast.Name):
            symbols.append(node.target.id)
        if not symbols:
            continue
        if any(symbol in allowed_assignments for symbol in symbols):
            continue
        value = node.value
        if value is None:
            continue
        hits = sorted({
            child.value
            for child in ast.walk(value)
            if isinstance(child, ast.Constant)
            and isinstance(child.value, str)
            and child.value in names
        })
        if hits:
            findings.append(_operator_parity_finding(
                rel_path,
                ",".join(hits[:4]),
                "module-level operator/ONNX literal mirror found in assignment "
                f"{'/'.join(symbols)}: {hits[:8]}",
                int(getattr(node, "lineno", 1) or 1),
            ))
    return findings


def _op_ast_eval_static(node: ast.AST, env: dict[str, Any]) -> Any:
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        if node.id not in env:
            raise ValueError(f"unresolved name {node.id}")
        return env[node.id]
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        values = [_op_ast_eval_static(item, env) for item in node.elts]
        if isinstance(node, ast.List):
            return values
        if isinstance(node, ast.Tuple):
            return tuple(values)
        return set(values)
    if isinstance(node, ast.Dict):
        result: dict[Any, Any] = {}
        for key, value in zip(node.keys, node.values):
            if key is None:
                spread = _op_ast_eval_static(value, env)
                if not isinstance(spread, dict):
                    raise ValueError("unsupported mapping spread")
                result.update(spread)
            else:
                result[_op_ast_eval_static(key, env)] = _op_ast_eval_static(value, env)
        return result
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and len(node.args) == 1 and not node.keywords:
        ctor = {"frozenset": frozenset, "tuple": tuple, "list": list, "set": set}.get(node.func.id)
        if ctor is not None:
            return ctor(_op_ast_eval_static(node.args[0], env))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        val = _op_ast_eval_static(node.operand, env)
        return -val if isinstance(node.op, ast.USub) else +val
    raise ValueError(f"unsupported static expression: {type(node).__name__}")


def _op_ast_eval_module_env(tree: ast.AST) -> dict[str, Any]:
    env: dict[str, Any] = {}
    for node in getattr(tree, "body", ()):
        name = _op_ast_assignment_name(node)
        if name is None:
            continue
        value = node.value
        if value is None:
            continue
        try:
            env[name] = _op_ast_eval_static(value, env)
        except ValueError:
            continue
    return env


def _op_ast_policy_members(node: ast.AST) -> list[str]:
    value = node
    if (
        isinstance(value, ast.Call)
        and isinstance(value.func, ast.Name)
        and value.func.id in ("frozenset", "tuple", "list", "set")
        and len(value.args) == 1
    ):
        value = value.args[0]
    if isinstance(value, (ast.Set, ast.Tuple, ast.List)):
        members: list[str] = []
        for elt in value.elts:
            if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                members.append(elt.value)
            elif (
                isinstance(elt, ast.Attribute)
                and isinstance(elt.value, ast.Name)
                and elt.value.id == "OpType"
            ):
                members.append(elt.attr)
            else:
                raise ValueError("unsupported policy set member")
        return members
    raise ValueError("unsupported policy set expression")


def _op_frozen_token_to_canonical(
    token: str,
    canonical_set: set[str],
    aliases: dict[str, str],
) -> str | None:
    prefix = "LITENPU_OP_"
    if not token.startswith(prefix):
        return None
    raw = token[len(prefix):]
    if raw in canonical_set:
        return raw
    if raw in aliases and aliases[raw] in canonical_set:
        return aliases[raw]
    return None


def collect_operator_registry_parity_findings(
    repo_root: Path = REPO_ROOT,
) -> list[Violation]:
    """Return real parity findings across spec/generated/consumers/frozen/test-matrix surfaces.

    P8.S7 metric scanner: deterministic, stdlib-only, reads every input from `repo_root`.
    A clean tree returns `[]`; any schema/tamper/drift/missing-file condition returns findings.
    """
    root = Path(repo_root)
    findings: list[Violation] = []
    texts: dict[str, str] = {}
    for rel in _OPERATOR_PARITY_REQUIRED_FILES:
        path = root / rel
        if not path.is_file():
            findings.append(_operator_parity_finding(
                rel, "missing-file",
                f"required operator-registry parity input missing: {rel}",
            ))
            continue
        try:
            texts[rel] = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            findings.append(_operator_parity_finding(
                rel, "unreadable", f"unable to read {rel}: {exc}",
            ))

    if "spec/plan_contract.json" not in texts or "spec/ops.json" not in texts:
        return sorted(set(findings), key=lambda v: v.sort_key())
    try:
        plan_spec = _operator_parity_json_loads(texts["spec/plan_contract.json"])
        ops_spec = _operator_parity_json_loads(texts["spec/ops.json"])
    except Exception as exc:
        findings.append(_operator_parity_finding(
            "spec/ops.json", "json",
            f"operator/plan spec JSON invalid: {exc}",
        ))
        return sorted(set(findings), key=lambda v: v.sort_key())

    gc: Any = None
    try:
        gc = _load_gen_contracts_for_parity()
    except Exception as exc:
        findings.append(_operator_parity_finding(
            "tools/gen_contracts.py", "generator-load",
            f"unable to load contract generator for parity: {exc}",
        ))

    spec_ok = True
    if gc is not None:
        try:
            gc.validate_plan_spec(plan_spec)
        except Exception as exc:
            spec_ok = False
            findings.append(_operator_parity_finding(
                "spec/plan_contract.json", "validation", str(exc),
            ))
        try:
            gc.validate_ops_spec(ops_spec, plan_spec)
        except Exception as exc:
            spec_ok = False
            findings.append(_operator_parity_finding(
                "spec/ops.json", "validation", str(exc),
            ))

    if not isinstance(plan_spec, dict) or not isinstance(ops_spec, dict):
        findings.append(_operator_parity_finding(
            "spec/ops.json", "schema", "operator/plan spec root must be a JSON object",
        ))
        return sorted(set(findings), key=lambda v: v.sort_key())
    if plan_spec.get("enum_aliases") != {"op_type": {"SOFTMAX": "SOFTMAX_FP32"}}:
        spec_ok = False
        findings.append(_operator_parity_finding(
            "spec/plan_contract.json", "enum_aliases.op_type",
            "plan contract op_type aliases must be exactly {'SOFTMAX': 'SOFTMAX_FP32'}",
        ))
    if ops_spec.get("aliases") != {"SOFTMAX": "SOFTMAX_FP32"}:
        spec_ok = False
        findings.append(_operator_parity_finding(
            "spec/ops.json", "aliases",
            "ops spec aliases must be exactly {'SOFTMAX': 'SOFTMAX_FP32'}",
        ))

    if spec_ok and gc is not None:
        generated_checks = (
            ("compiler/_plan_contract_gen.py",
             lambda: gc.render_plan_python_module(plan_spec)),
            ("driver/include/internal/litenpu_plan_contract_gen.h",
             lambda: gc.render_plan_contract_header(plan_spec)),
            ("compiler/_op_registry_gen.py",
             lambda: gc.render_op_registry_python_module(ops_spec, plan_spec)),
            ("driver/include/internal/litenpu_op_registry_gen.h",
             lambda: gc.render_op_registry_header(ops_spec, plan_spec)),
        )
        for rel, renderer in generated_checks:
            if rel not in texts:
                continue
            try:
                expected = renderer()
            except Exception as exc:
                findings.append(_operator_parity_finding(
                    rel, "render", f"unable to render expected {rel}: {exc}",
                ))
                continue
            if texts[rel] != expected:
                findings.append(_operator_parity_finding(
                    rel, "generated-content",
                    f"{rel} differs from generator output for spec/plan_contract.json "
                    "/ spec/ops.json",
                    int(next(
                        (
                            idx for idx, (got_line, exp_line) in enumerate(
                                zip(texts[rel].splitlines(), expected.splitlines()), 1
                            )
                            if got_line != exp_line
                        ),
                        1,
                    )),
                ))

    try:
        canonical_names = [str(op["name"]) for op in ops_spec["ops"]]
        canonical_set = set(canonical_names)
        aliases = {str(k): str(v) for k, v in ops_spec["aliases"].items()}
        op_by_name = {str(op["name"]): op for op in ops_spec["ops"]}
        onnx_list = list(ops_spec["onnx_ops"])
        onnx_by_name = {str(entry["op_name"]): entry for entry in onnx_list}
        onnx_names = set(onnx_by_name)
        dispatch_ops = frozenset(
            str(entry["op_name"]) for entry in onnx_list if bool(entry["dispatch"])
        )
        dispatch_exceptions = {
            str(entry["op_name"]): entry["dispatch_note"]
            for entry in onnx_list if not bool(entry["dispatch"])
        }
        nonlinear_ops = frozenset(
            str(entry["op_name"]) for entry in onnx_list
            if "nonlinear" in entry["frontend_roles"]
        )
        static_const_ops = frozenset(
            str(entry["op_name"]) for entry in onnx_list
            if "static_const" in entry["frontend_roles"]
        )
        if dispatch_exceptions != {"DequantizeLinear": _OPERATOR_PARITY_DISPATCH_EXCEPTION_NOTE}:
            spec_ok = False
            findings.append(_operator_parity_finding(
                "spec/ops.json", "dispatch_exception",
                "dispatch=false exception must be exactly DequantizeLinear with the "
                "canonical dispatch_note",
            ))
        if "DequantizeLinear" in dispatch_ops:
            spec_ok = False
            findings.append(_operator_parity_finding(
                "spec/ops.json", "DequantizeLinear",
                "DequantizeLinear must remain dispatch=false",
            ))
    except Exception as exc:
        findings.append(_operator_parity_finding(
            "spec/ops.json", "derive",
            f"unable to derive expected operator metadata tables from ops spec: {exc}",
        ))
        return sorted(set(findings), key=lambda v: v.sort_key())
    if not spec_ok:
        return sorted(set(findings), key=lambda v: v.sort_key())

    expected_names = canonical_set | onnx_names

    # ---- Python parsing helpers for static consumers (independent of live imports) ----
    parsed: dict[str, ast.AST] = {}
    for rel in (
        "compiler/operators.py",
        "compiler/capabilities.py",
        "compiler/compiler_diagnostics.py",
        "compiler/frontend_onnx.py",
        "compiler/onnx_frontend/utils.py",
        "compiler/passes/entry_binding.py",
        "compiler/passes/pad_elimination.py",
        "compiler/passes/fallback_diagnostics.py",
        "common.py",
        "test/test_step_kind_coverage.py",
        "test/model_matrix/builders.py",
        "test/harness/models.py",
    ):
        if rel not in texts:
            continue
        try:
            parsed[rel] = ast.parse(texts[rel], filename=rel)
        except SyntaxError as exc:
            findings.append(_operator_parity_finding(
                rel, "syntax", f"unable to parse parity consumer: {exc.msg}",
                int(exc.lineno or 1),
            ))

    # ---- Module-level literal mirrors (P8.S7 parity pre-check; P8.S8 adds the dedicated guard)
    allowed_literal_assignments: dict[str, frozenset[str]] = {
        "compiler/capabilities.py": frozenset(
            name for rel, name, _kind in _OPERATOR_PARITY_EXEMPT_POLICY_SETS
            if rel == "compiler/capabilities.py"
        ),
        "compiler/frontend_onnx.py": frozenset({"_NODE_DISPATCH"}),
        "compiler/operators.py": frozenset({"__all__"}),
        "compiler/passes/entry_binding.py": frozenset({
            "_FUSABLE_PRE_OPS", "_SPATIAL_POOL_OPS",
        }),
        "compiler/passes/pad_elimination.py": frozenset({
            "_STRIDED_ENTRY_CONSUMER_OPS",
        }),
        "compiler/passes/fallback_diagnostics.py": frozenset({"_GLUE_CPU_OPS"}),
    }
    for rel in (
        "compiler/operators.py",
        "compiler/capabilities.py",
        "compiler/compiler_diagnostics.py",
        "compiler/frontend_onnx.py",
        "compiler/onnx_frontend/utils.py",
        "compiler/passes/entry_binding.py",
        "compiler/passes/pad_elimination.py",
        "compiler/passes/fallback_diagnostics.py",
    ):
        tree = parsed.get(rel)
        if tree is None:
            continue
        findings.extend(_op_ast_module_assignment_op_literals(
            rel, tree, expected_names,
            allowed_assignments=allowed_literal_assignments.get(rel, frozenset()),
        ))

    # ---- compiler/operators.py: thin pure lookup module (no metadata literals / hooks) ----
    op_tree = parsed.get("compiler/operators.py")
    if op_tree is not None:
        op_rel = "compiler/operators.py"
        imports_registry = any(
            isinstance(node, ast.ImportFrom)
            and any(alias.name == "_op_registry_gen" for alias in node.names)
            for node in op_tree.body
        ) or any(
            isinstance(node, ast.Import)
            and any("_op_registry_gen" in alias.name for alias in node.names)
            for node in op_tree.body
        )
        if not imports_registry:
            findings.append(_operator_parity_finding(
                op_rel, "_op_registry_gen",
                "compiler/operators.py must import generated _op_registry_gen tables",
            ))
        api = _op_ast_find_assignments(op_tree, "__all__")
        if len(api) != 1:
            findings.append(_operator_parity_finding(
                op_rel, "__all__",
                "compiler/operators.py must define exactly one __all__ export list",
            ))
        else:
            try:
                exported = _op_ast_eval_static(api[0].value, {})
            except Exception as exc:
                exported = None
                findings.append(_operator_parity_finding(
                    op_rel, "__all__", f"unable to evaluate operators __all__: {exc}",
                ))
            if isinstance(exported, (list, tuple)):
                exported_set = {str(x) for x in exported}
                if exported_set != _OPERATOR_PARITY_OPERATOR_PUBLIC_API:
                    findings.append(_operator_parity_finding(
                        op_rel, "__all__",
                        "operators.py public API __all__ drifted: missing="
                        f"{sorted(_OPERATOR_PARITY_OPERATOR_PUBLIC_API - exported_set)} "
                        f"extra={sorted(exported_set - _OPERATOR_PARITY_OPERATOR_PUBLIC_API)}",
                    ))
                defined_functions = {
                    node.name for node in op_tree.body if isinstance(node, ast.FunctionDef)
                }
                missing_defs = sorted(exported_set - defined_functions)
                if missing_defs:
                    findings.append(_operator_parity_finding(
                        op_rel, missing_defs[0],
                        f"operators.py __all__ names not defined: {missing_defs}",
                    ))
        for lineno, value in _op_ast_string_constants(op_tree):
            if value in expected_names:
                findings.append(_operator_parity_finding(
                    op_rel, value,
                    f"compiler/operators.py contains literal operator/ONNX name {value!r}",
                    lineno,
                ))
        for hook in _scan_phase3a_dynamic_python(op_rel, texts[op_rel], op_tree):
            findings.append(_operator_parity_finding(
                op_rel, hook.symbol, hook.message, hook.line,
            ))
        for node in op_tree.body:
            if isinstance(node, (ast.Assign, ast.AnnAssign)):
                symbol = _op_ast_assignment_name(node)
                if symbol in (None, "__all__"):
                    continue
                findings.append(_operator_parity_finding(
                    op_rel, symbol,
                    f"compiler/operators.py must stay a pure query module without "
                    f"module-level data assignment {symbol!r}",
                    int(getattr(node, "lineno", 1) or 1),
                ))

    # ---- compiler/capabilities.py: metadata derived from operators; no literal lists ----
    cap_tree = parsed.get("compiler/capabilities.py")
    if cap_tree is not None:
        cap_rel = "compiler/capabilities.py"
        cap_names = {
            _op_ast_assignment_name(node) for node in cap_tree.body
            if isinstance(node, (ast.Assign, ast.AnnAssign))
        } | {
            node.name for node in cap_tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        }
        for removed in sorted(_OPERATOR_PARITY_REMOVED_CAPABILITY_SYMBOLS):
            if removed in cap_names:
                findings.append(_operator_parity_finding(
                    cap_rel, removed,
                    f"removed hand-written capability symbol {removed!r} was reintroduced",
                ))
        if "from litenpu.compiler import operators" not in texts[cap_rel] and not any(
            isinstance(node, ast.ImportFrom)
            and any(alias.name == "operators" for alias in node.names)
            for node in cap_tree.body
        ):
            findings.append(_operator_parity_finding(
                cap_rel, "operators",
                "compiler/capabilities.py must consume compiler.operators",
            ))
        for list_name, method_name in (
            ("_OPERATOR_CAPABILITY_LIST", "op_names"),
            ("_ONNX_OP_CAPABILITY_LIST", "onnx_op_names"),
        ):
            matches = _op_ast_find_assignments(cap_tree, list_name)
            if len(matches) != 1:
                findings.append(_operator_parity_finding(
                    cap_rel, list_name,
                    f"capabilities.py must define {list_name} once from operators.{method_name}()",
                ))
            else:
                value = matches[0].value
                if (
                    not isinstance(value, ast.Call)
                    or _op_ast_call_qualified(value) != "tuple"
                    or not _op_ast_contains_call(value, f"operators.{method_name}")
                ):
                    findings.append(_operator_parity_finding(
                        cap_rel, list_name,
                        f"{list_name} must be a tuple comprehension over operators.{method_name}()",
                        int(getattr(matches[0], "lineno", 1) or 1),
                    ))
        boundary_nodes = _op_ast_find_assignments(cap_tree, "BOUNDARY_PASS_LAYER_OPS")
        if len(boundary_nodes) != 1:
            findings.append(_operator_parity_finding(
                cap_rel, "BOUNDARY_PASS_LAYER_OPS",
                "capabilities.py must define BOUNDARY_PASS_LAYER_OPS once",
            ))
        else:
            value = boundary_nodes[0].value
            if (
                not isinstance(value, ast.Call)
                or _op_ast_call_qualified(value) != "frozenset"
                or not _op_ast_contains_call(value, "operators.ops_with_boundary_passthrough")
                or any(isinstance(child, ast.Constant) and isinstance(child.value, int)
                       and not isinstance(child.value, bool)
                       for child in ast.walk(value))
            ):
                findings.append(_operator_parity_finding(
                    cap_rel, "BOUNDARY_PASS_LAYER_OPS",
                    "BOUNDARY_PASS_LAYER_OPS must derive from "
                    "operators.ops_with_boundary_passthrough() (no literal codes)",
                    int(getattr(boundary_nodes[0], "lineno", 1) or 1),
                ))

        def _check_capability_ctor(
            fn_name: str, ctor_name: str, expected_fields: dict[str, str | None],
        ) -> None:
            fn = _op_ast_function(cap_tree, fn_name)
            if fn is None:
                findings.append(_operator_parity_finding(
                    cap_rel, fn_name, f"capabilities.py missing metadata constructor {fn_name}",
                ))
                return
            returns = [
                node for node in ast.walk(fn)
                if isinstance(node, ast.Return) and isinstance(node.value, ast.Call)
                and _op_ast_call_qualified(node.value) == ctor_name
            ]
            if len(returns) != 1:
                findings.append(_operator_parity_finding(
                    cap_rel, fn_name,
                    f"{fn_name} must return exactly one {ctor_name}(...) from generated metadata",
                ))
                return
            keywords = {kw.arg: kw.value for kw in returns[0].value.keywords}
            if set(keywords) != set(expected_fields):
                findings.append(_operator_parity_finding(
                    cap_rel, fn_name,
                    f"{fn_name} {ctor_name} fields mismatch: got {sorted(keywords)} "
                    f"expected {sorted(expected_fields)}",
                ))
                return
            for field, meta_key in expected_fields.items():
                expr = keywords[field]
                if meta_key is None:
                    if not (
                        isinstance(expr, ast.Subscript)
                        and isinstance(expr.value, ast.Name)
                        and expr.value.id == "OpType"
                    ):
                        findings.append(_operator_parity_finding(
                            cap_rel, f"{fn_name}.{field}",
                            f"{fn_name}.{field} must derive from OpType[name]",
                        ))
                elif field == "required_features":
                    # The helper extracts `meta["required_features"]` into a local
                    # variable (and optionally parses it) before passing it to the ctor.
                    continue
                elif not _op_ast_contains_meta_key(expr, meta_key):
                    findings.append(_operator_parity_finding(
                        cap_rel, f"{fn_name}.{field}",
                        f"{fn_name}.{field} must read generated metadata key {meta_key!r}",
                    ))
            if "required_features" in expected_fields:
                if not _op_ast_contains_meta_key(fn, "required_features"):
                    findings.append(_operator_parity_finding(
                        cap_rel, f"{fn_name}.required_features",
                        f"{fn_name} must derive required_features from generated metadata",
                    ))

        _check_capability_ctor(
            "_operator_capability_from_metadata",
            "OperatorCapability",
            {
                "op_type": None,
                "category": "category",
                "hw_capable": "hw_capable",
                "required_features": "required_features",
                "note": "note",
            },
        )
        _check_capability_ctor(
            "_onnx_capability_from_metadata",
            "OnnxOpCapability",
            {
                "op_name": "op_name",
                "kind": "kind",
                "required_features": "required_features",
                "hw_capable": "hw_capable",
                "compiler_supported": "compiler_supported",
                "boundary_passthrough": "boundary_passthrough",
                "core_base_fusable": "core_base_fusable",
                "layout": "layout",
                "shape_constraint": "shape_constraint",
                "axis_constraint": "axis_constraint",
                "allowed_modes": "allowed_modes",
                "hw_modes": "hw_modes",
                "notes": "notes",
            },
        )
        if not _op_ast_contains_call(cap_tree, "operators.op_metadata"):
            findings.append(_operator_parity_finding(
                cap_rel, "operators.op_metadata",
                "capabilities.py does not query operators.op_metadata",
            ))
        if not _op_ast_contains_call(cap_tree, "operators.onnx_metadata"):
            findings.append(_operator_parity_finding(
                cap_rel, "operators.onnx_metadata",
                "capabilities.py does not query operators.onnx_metadata",
            ))
        if not _op_ast_contains_call(cap_tree, "operators.ops_with_boundary_passthrough"):
            findings.append(_operator_parity_finding(
                cap_rel, "operators.ops_with_boundary_passthrough",
                "capabilities.py does not derive boundary passthrough ops via operators",
            ))

    # ---- compiler/compiler_diagnostics.py: diagnostic groups from operators ----
    diag_tree = parsed.get("compiler/compiler_diagnostics.py")
    if diag_tree is not None:
        diag_rel = "compiler/compiler_diagnostics.py"
        helper = _op_ast_function(diag_tree, "_diagnostic_group_op_types")
        if helper is None:
            findings.append(_operator_parity_finding(
                diag_rel, "_diagnostic_group_op_types",
                "compiler_diagnostics.py missing generated diagnostic-group helper",
            ))
        elif not _op_ast_contains_call(helper, "operators.diagnostic_group_ops"):
            findings.append(_operator_parity_finding(
                diag_rel, "_diagnostic_group_op_types",
                "_diagnostic_group_op_types must call operators.diagnostic_group_ops",
            ))
        for symbol, group in _OPERATOR_PARITY_DIAGNOSTIC_GROUP_ASSIGNMENTS:
            matches = _op_ast_find_assignments(diag_tree, symbol)
            if len(matches) != 1:
                findings.append(_operator_parity_finding(
                    diag_rel, symbol,
                    f"compiler_diagnostics.py must define {symbol} once from metadata",
                ))
                continue
            value = matches[0].value
            if (
                not isinstance(value, ast.Call)
                or _op_ast_call_qualified(value) != "_diagnostic_group_op_types"
                or len(value.args) != 1
                or not (isinstance(value.args[0], ast.Constant) and value.args[0].value == group)
            ):
                findings.append(_operator_parity_finding(
                    diag_rel, symbol,
                    f"{symbol} must be _diagnostic_group_op_types({group!r})",
                    int(getattr(matches[0], "lineno", 1) or 1),
                ))

    # ---- compiler/onnx_frontend/utils.py: nonlinear/static-const sets via operators ----
    utils_tree = parsed.get("compiler/onnx_frontend/utils.py")
    if utils_tree is not None:
        utils_rel = "compiler/onnx_frontend/utils.py"
        for symbol, method in (
            ("_NONLINEAR_OPS", "onnx_nonlinear_ops"),
            ("_STATIC_CONST_OPS", "onnx_static_const_ops"),
        ):
            matches = _op_ast_find_assignments(utils_tree, symbol)
            if len(matches) != 1 or not _op_ast_is_operators_call(matches[0].value, method):
                findings.append(_operator_parity_finding(
                    utils_rel, symbol,
                    f"{symbol} must alias operators.{method}() (generated set)",
                ))

    # ---- compiler/frontend_onnx.py: 85 key->handler dispatch + single exception ----
    fe_tree = parsed.get("compiler/frontend_onnx.py")
    if fe_tree is not None:
        fe_rel = "compiler/frontend_onnx.py"
        dispatch_nodes = _op_ast_find_assignments(fe_tree, "_NODE_DISPATCH")
        if len(dispatch_nodes) != 1:
            findings.append(_operator_parity_finding(
                fe_rel, "_NODE_DISPATCH",
                "frontend_onnx.py must define _NODE_DISPATCH exactly once",
            ))
        else:
            value = dispatch_nodes[0].value
            if not isinstance(value, ast.Dict):
                findings.append(_operator_parity_finding(
                    fe_rel, "_NODE_DISPATCH",
                    "_NODE_DISPATCH must remain a static dict literal of handlers",
                    int(getattr(dispatch_nodes[0], "lineno", 1) or 1),
                ))
            else:
                direct_keys: list[str] = []
                direct_seen: set[str] = set()
                duplicate_keys: list[str] = []
                expanded: list[str] = []
                for key_node, val_node in zip(value.keys, value.values):
                    if key_node is None:
                        if (
                            isinstance(val_node, ast.DictComp)
                            and len(val_node.generators) == 1
                            and not val_node.generators[0].ifs
                            and isinstance(val_node.generators[0].iter, ast.Name)
                            and val_node.generators[0].iter.id == "_NONLINEAR_OPS"
                        ):
                            expanded.extend(sorted(nonlinear_ops))
                        else:
                            findings.append(_operator_parity_finding(
                                fe_rel, "_NODE_DISPATCH",
                                "unsupported dynamic spread in _NODE_DISPATCH; only "
                                "generated _NONLINEAR_OPS expansion is allowed",
                                int(getattr(val_node, "lineno", 1) or 1),
                            ))
                        continue
                    if isinstance(key_node, ast.Constant) and isinstance(key_node.value, str):
                        key = key_node.value
                        if key in direct_seen:
                            duplicate_keys.append(key)
                        direct_seen.add(key)
                        direct_keys.append(key)
                    else:
                        findings.append(_operator_parity_finding(
                            fe_rel, "_NODE_DISPATCH",
                            "non-literal key in _NODE_DISPATCH is forbidden",
                            int(getattr(key_node, "lineno", 1) or 1),
                        ))
                if duplicate_keys:
                    findings.append(_operator_parity_finding(
                        fe_rel, ", ".join(sorted(set(duplicate_keys))),
                        f"_NODE_DISPATCH has duplicate literal keys: {sorted(set(duplicate_keys))}",
                    ))
                handler_keys = set(direct_keys) | set(expanded)
                if handler_keys != set(dispatch_ops):
                    findings.append(_operator_parity_finding(
                        fe_rel, "_NODE_DISPATCH",
                        "_NODE_DISPATCH key set != spec dispatch=true set: missing="
                        f"{sorted(set(dispatch_ops) - handler_keys)} extra="
                        f"{sorted(handler_keys - set(dispatch_ops))}",
                    ))
                if "DequantizeLinear" in handler_keys:
                    findings.append(_operator_parity_finding(
                        fe_rel, "DequantizeLinear",
                        "DequantizeLinear must stay out of _NODE_DISPATCH (dispatch exception)",
                    ))
                if handler_keys & set(dispatch_exceptions):
                    findings.append(_operator_parity_finding(
                        fe_rel, "_NODE_DISPATCH",
                        "dispatch exception collision in _NODE_DISPATCH",
                    ))
        for lineno, value in _op_ast_string_constants(fe_tree):
            if value in onnx_names and value not in dispatch_ops and value != "DequantizeLinear":
                findings.append(_operator_parity_finding(
                    fe_rel, value,
                    f"frontend_onnx.py mentions non-dispatched ONNX op literal {value!r}",
                    lineno,
                ))

    # ---- 7 explicit hand policy sets: every member must resolve in spec/OpType ----
    valid_optype_members = canonical_set | set(aliases)
    for rel, symbol, kind in _OPERATOR_PARITY_EXEMPT_POLICY_SETS:
        tree = parsed.get(rel)
        if tree is None:
            continue
        matches = _op_ast_find_assignments(tree, symbol)
        if len(matches) != 1:
            findings.append(_operator_parity_finding(
                rel, symbol,
                f"hand policy set {symbol} must be defined exactly once",
            ))
            continue
        try:
            members = _op_ast_policy_members(matches[0].value)
        except ValueError as exc:
            findings.append(_operator_parity_finding(
                rel, symbol, f"unable to parse hand policy set {symbol}: {exc}",
                int(getattr(matches[0], "lineno", 1) or 1),
            ))
            continue
        if not members:
            findings.append(_operator_parity_finding(
                rel, symbol, f"hand policy set {symbol} must not be empty",
            ))
        allowed = onnx_names if kind == "onnx" else valid_optype_members
        for member in sorted(set(members)):
            if member not in allowed:
                findings.append(_operator_parity_finding(
                    rel, member,
                    f"hand policy set {symbol} member {member!r} not in spec/OpType",
                    int(getattr(matches[0], "lineno", 1) or 1),
                ))

    # ---- common.py OpType consumes generated LP_OP_TYPE_MEMBERS ----
    common_tree = parsed.get("common.py")
    if common_tree is not None:
        common_rel = "common.py"
        op_type_nodes = _op_ast_find_assignments(common_tree, "OpType")
        if len(op_type_nodes) != 1:
            findings.append(_operator_parity_finding(
                common_rel, "OpType",
                "common.py must construct OpType once from generated LP_OP_TYPE_MEMBERS",
            ))
        else:
            value = op_type_nodes[0].value
            ok = (
                isinstance(value, ast.Call)
                and isinstance(value.func, ast.Name)
                and value.func.id == "IntEnum"
                and len(value.args) == 2
                and isinstance(value.args[0], ast.Constant)
                and value.args[0].value == "OpType"
                and isinstance(value.args[1], ast.Attribute)
                and value.args[1].attr == "LP_OP_TYPE_MEMBERS"
                and isinstance(value.args[1].value, ast.Name)
                and value.args[1].value.id == "_PLAN_GEN"
            )
            if not ok:
                findings.append(_operator_parity_finding(
                    common_rel, "OpType",
                    "common.py OpType must be IntEnum('OpType', _PLAN_GEN.LP_OP_TYPE_MEMBERS)",
                    int(getattr(op_type_nodes[0], "lineno", 1) or 1),
                ))

    # ---- litenpu_hw_regs.h: topological LITENPU_OP_* aliases consume LP_OP_TYPE_* ----
    if "driver/include/internal/litenpu_hw_regs.h" in texts:
        hw_rel = "driver/include/internal/litenpu_hw_regs.h"
        macro_re = re.compile(
            r"^\s*#define\s+(LITENPU_OP_[A-Z0-9_]+)\s+([^\n]+?)\s*$", re.M
        )
        descriptor_alias_exceptions = {"LITENPU_OP_SET_BASE", "LITENPU_OP_NOP_FENCE"}
        found_macros: dict[str, tuple[str, int]] = {}
        for match in macro_re.finditer(texts[hw_rel]):
            name = match.group(1)
            if name in ("LITENPU_OP_T_DEFINED", *descriptor_alias_exceptions):
                continue
            line = texts[hw_rel][:match.start()].count("\n") + 1
            found_macros[name] = (match.group(2).strip(), line)
        expected_macro_names = {
            f"LITENPU_OP_{name}" for name in canonical_names
        } | {f"LITENPU_OP_{alias}" for alias in aliases}
        if set(found_macros) != expected_macro_names:
            findings.append(_operator_parity_finding(
                hw_rel, "LITENPU_OP_*",
                "topological LITENPU_OP_* macro set drifted: missing="
                f"{sorted(expected_macro_names - set(found_macros))} extra="
                f"{sorted(set(found_macros) - expected_macro_names)}",
            ))
        for macro_name, (rhs, line) in sorted(found_macros.items()):
            op_name = macro_name[len("LITENPU_OP_"):]
            expected_code = (
                int(plan_spec["enums"]["op_type"][aliases[op_name]])
                if op_name in aliases else
                int(plan_spec["enums"]["op_type"][op_name])
            )
            ref_match = re.fullmatch(r"LP_OP_TYPE_([A-Z0-9_]+)", rhs)
            resolved_code = None
            if ref_match:
                ref = ref_match.group(1)
                if ref in plan_spec["enums"]["op_type"]:
                    resolved_code = int(plan_spec["enums"]["op_type"][ref])
                elif ref in aliases:
                    resolved_code = int(plan_spec["enums"]["op_type"][aliases[ref]])
            if resolved_code != expected_code:
                findings.append(_operator_parity_finding(
                    hw_rel, macro_name,
                    f"{macro_name} must consume generated LP_OP_TYPE_* resolving to "
                    f"code {expected_code} (got {rhs!r})",
                    line,
                ))

    # ---- C liveness header enum + consumer migration ----
    if "driver/include/internal/litenpu_liveness.h" in texts:
        liv_h_rel = "driver/include/internal/litenpu_liveness.h"
        block = re.search(
            r"typedef\s+enum\s*\{([^}]*)\}\s*litenpu_liveness_family_t\s*;",
            texts[liv_h_rel], re.S,
        )
        if block is None:
            findings.append(_operator_parity_finding(
                liv_h_rel, "litenpu_liveness_family_t",
                "litenpu_liveness_family_t enum not found",
            ))
        else:
            entries: list[tuple[str, int]] = []
            next_val = 0
            for raw_item in block.group(1).split(","):
                item = re.sub(r"/\*.*?\*/", "", raw_item, flags=re.S).strip()
                if not item:
                    continue
                match = re.match(r"^(LITENPU_LIVENESS_FAMILY_[A-Z0-9_]+)(?:\s*=\s*([0-9]+))?$", item)
                if not match:
                    findings.append(_operator_parity_finding(
                        liv_h_rel, item[:40],
                        f"unexpected liveness family enum entry: {item!r}",
                    ))
                    continue
                val = int(match.group(2)) if match.group(2) is not None else next_val
                entries.append((match.group(1)[len("LITENPU_LIVENESS_FAMILY_"):], val))
                next_val = val + 1
            expected_enum = [
                (name, idx)
                for idx, name in enumerate(_OPERATOR_PARITY_LIVENESS_FAMILIES)
            ]
            if entries != expected_enum:
                findings.append(_operator_parity_finding(
                    liv_h_rel, "litenpu_liveness_family_t",
                    f"litenpu_liveness_family_t enum drifted: got {entries}",
                ))
    if "driver/common/litenpu_liveness.c" in texts:
        liv_rel = "driver/common/litenpu_liveness.c"
        liv_raw = texts[liv_rel]
        liv_stripped = _strip_c_comments_and_strings(liv_raw)
        if '#include "litenpu_op_registry_gen.h"' not in liv_raw:
            findings.append(_operator_parity_finding(
                liv_rel, "litenpu_op_registry_gen.h",
                "litenpu_liveness.c must include generated litenpu_op_registry_gen.h",
            ))
        if re.search(r"\blv_family_from_op_type\b", liv_stripped):
            findings.append(_operator_parity_finding(
                liv_rel, "lv_family_from_op_type",
                "legacy hand-written lv_family_from_op_type op mirror must stay removed",
            ))
        if not re.search(
            r"\blp_op_registry_liveness_family\s*\(\s*rec\.op_type\s*\)", liv_stripped
        ):
            findings.append(_operator_parity_finding(
                liv_rel, "lp_op_registry_liveness_family(rec.op_type)",
                "litenpu_liveness.c must return generated "
                "lp_op_registry_liveness_family(rec.op_type)",
            ))
        if re.search(r"\bcase\s+LITENPU_OP_[A-Z0-9_]+\b", liv_stripped):
            findings.append(_operator_parity_finding(
                liv_rel, "case LITENPU_OP_*",
                "legacy LITENPU_OP_* liveness family switch cases must stay removed",
            ))
    if "driver/common/litenpu_plan_validator_payload.c" in texts:
        pv_rel = "driver/common/litenpu_plan_validator_payload.c"
        pv_raw = texts[pv_rel]
        pv_stripped = _strip_c_comments_and_strings(pv_raw)
        if '#include "litenpu_op_registry_gen.h"' not in pv_raw:
            findings.append(_operator_parity_finding(
                pv_rel, "litenpu_op_registry_gen.h",
                "validator payload module must include generated litenpu_op_registry_gen.h",
            ))
        if re.search(r"\blp_pv_op_type_known\b", pv_stripped):
            findings.append(_operator_parity_finding(
                pv_rel, "lp_pv_op_type_known",
                "legacy hand-written lp_pv_op_type_known mirror must stay removed",
            ))
        if not re.search(
            r"\blp_op_registry_op_known\s*\(\s*rec\.op_type\s*\)\s*==\s*0\b",
            pv_stripped,
        ):
            findings.append(_operator_parity_finding(
                pv_rel, "lp_op_registry_op_known(rec.op_type)",
                "validator payload module must reject unknown op types through "
                "lp_op_registry_op_known(rec.op_type) == 0",
            ))

    # ---- frozen C CPU fallback surface parity (spec flags <-> frozen manifest/files) ----
    frozen_flag_constants: tuple[tuple[str, Any], ...] = (
        ("cf_exec_case", CPU_FALLBACK_FROZEN_CF_EXEC_CASES),
        ("cs_build_desc_switch_case", CPU_FALLBACK_FROZEN_CS_BUILD_DESC_CASES),
        ("cs_build_desc_token", CPU_FALLBACK_FROZEN_CS_BUILD_DESC_OP_COUNTS),
        ("cs_validate_case", CPU_FALLBACK_FROZEN_CS_VALIDATE_CASES),
        ("cs_step_helpers_token", CPU_FALLBACK_FROZEN_FILE_OPS[
            "driver/common/litenpu_cpu_step_helpers.c"
        ]),
    )
    for flag, actual_container in frozen_flag_constants:
        expected_ops = {
            str(op["name"]) for op in ops_spec["ops"]
            if bool(op["frozen_cpu_surface"][flag])
        }
        actual_tokens = list(actual_container.keys() if isinstance(actual_container, dict)
                             else actual_container)
        resolved: list[str | None] = [
            _op_frozen_token_to_canonical(str(tok), canonical_set, aliases)
            for tok in actual_tokens
        ]
        unknown = [str(tok) for tok, canon in zip(actual_tokens, resolved) if canon is None]
        if unknown:
            findings.append(_operator_parity_finding(
                "tools/check_layers.py", flag,
                f"frozen manifest {flag} has unknown op tokens: {unknown}",
            ))
        resolved_names = [canon for canon in resolved if canon is not None]
        if (
            len(resolved_names) != len(expected_ops)
            or set(resolved_names) != expected_ops
        ):
            findings.append(_operator_parity_finding(
                "spec/ops.json", flag,
                f"frozen_cpu_surface.{flag} parity mismatch: spec="
                f"{sorted(expected_ops)} frozen-manifest={sorted(resolved_names)}",
            ))

    expected_file_ops: dict[str, set[str]] = {
        "driver/common/litenpu_cpu_fallback.c": {
            str(op["name"]) for op in ops_spec["ops"]
            if bool(op["frozen_cpu_surface"]["cf_exec_case"])
        },
        "driver/common/litenpu_cpu_fallback_ops.c": set(),
        "driver/common/litenpu_cpu_step.c": {
            str(op["name"]) for op in ops_spec["ops"]
            if bool(op["frozen_cpu_surface"]["cf_exec_case"])
        } | {"QUANTIZE_INPUT", "DEQUANTIZE_OUTPUT"},
        "driver/common/litenpu_cpu_step_helpers.c": {
            str(op["name"]) for op in ops_spec["ops"]
            if bool(op["frozen_cpu_surface"]["cs_step_helpers_token"])
        },
    }
    for rel in ("driver/common/litenpu_cpu_fallback.c",
                "driver/common/litenpu_cpu_fallback_ops.c",
                "driver/common/litenpu_cpu_step.c",
                "driver/common/litenpu_cpu_step_helpers.c"):
        actual_tokens = CPU_FALLBACK_FROZEN_FILE_OPS.get(rel, frozenset())
        resolved_file = [
            _op_frozen_token_to_canonical(str(tok), canonical_set, aliases)
            for tok in actual_tokens
        ]
        if any(c is None for c in resolved_file):
            findings.append(_operator_parity_finding(
                rel, "frozen-file-ops",
                f"frozen file op token set has unknown tokens for {rel}",
            ))
        actual_names = {c for c in resolved_file if c is not None}
        if actual_names != expected_file_ops[rel]:
            findings.append(_operator_parity_finding(
                rel, "frozen-file-ops",
                f"{rel} frozen op surface mismatch: expected={sorted(expected_file_ops[rel])} "
                f"manifest={sorted(actual_names)}",
            ))
        if rel not in texts:
            continue
        freeze_hits = scan_cpu_fallback_freeze(rel, texts[rel])
        for hit in freeze_hits:
            findings.append(_operator_parity_finding(
                rel, hit.symbol,
                f"frozen C CPU fallback surface drift: {hit.message}",
                hit.line,
            ))

    # ---- test_step_kind_coverage maps/values parity ----
    step_tree = parsed.get("test/test_step_kind_coverage.py")
    if step_tree is not None:
        step_rel = "test/test_step_kind_coverage.py"
        step_env = _op_ast_eval_module_env(step_tree)
        plan_kinds = plan_spec.get("enums", {}).get("step_kind")
        if step_env.get("EXPECTED_STEP_KINDS") != plan_kinds:
            findings.append(_operator_parity_finding(
                step_rel, "EXPECTED_STEP_KINDS",
                "EXPECTED_STEP_KINDS must equal spec/enums.step_kind",
            ))
        closed_kinds = set(step_env.get("EXPECTED_STEP_KINDS", {}))
        optype_map = step_env.get("OPTYPE_STEP_KINDS")
        onnx_step_map = step_env.get("ONNX_OP_STEP_KINDS")
        onnx_to_optype = step_env.get("ONNX_OP_TO_OPTYPES")
        if not isinstance(optype_map, dict) or set(optype_map) != canonical_set:
            findings.append(_operator_parity_finding(
                step_rel, "OPTYPE_STEP_KINDS",
                "OPTYPE_STEP_KINDS keys must equal the 32 canonical spec operator names",
            ))
        else:
            for op_name, kinds in sorted(optype_map.items()):
                try:
                    kind_set = set(kinds)
                except TypeError:
                    findings.append(_operator_parity_finding(
                        step_rel, op_name, "OPTYPE_STEP_KINDS values must be kind sets",
                    ))
                    continue
                if not kind_set or not kind_set <= closed_kinds:
                    findings.append(_operator_parity_finding(
                        step_rel, op_name,
                        f"OPTYPE_STEP_KINDS[{op_name!r}] uses unknown step kinds "
                        f"{sorted(kind_set - closed_kinds)}",
                    ))
        if not isinstance(onnx_step_map, dict) or not isinstance(onnx_to_optype, dict):
            findings.append(_operator_parity_finding(
                step_rel, "ONNX_OP_STEP_KINDS",
                "ONNX_OP_STEP_KINDS/ONNX_OP_TO_OPTYPES must remain static mappings",
            ))
        else:
            if set(onnx_step_map) != set(onnx_to_optype):
                findings.append(_operator_parity_finding(
                    step_rel, "ONNX_OP_STEP_KINDS",
                    "ONNX_OP_STEP_KINDS and ONNX_OP_TO_OPTYPES key sets differ",
                ))
            unknown_onnx = sorted(set(onnx_step_map) - onnx_names)
            if unknown_onnx:
                findings.append(_operator_parity_finding(
                    step_rel, "ONNX_OP_STEP_KINDS",
                    f"step-kind coverage references unknown ONNX ops: {unknown_onnx}",
                ))
            for onnx_op, kinds in sorted(onnx_step_map.items()):
                kind_set = set(kinds) if isinstance(kinds, (set, frozenset, tuple, list)) else set()
                if not kind_set or not kind_set <= closed_kinds:
                    findings.append(_operator_parity_finding(
                        step_rel, onnx_op,
                        f"ONNX_OP_STEP_KINDS[{onnx_op!r}] uses unknown step kinds "
                        f"{sorted(kind_set - closed_kinds)}",
                    ))
            for onnx_op, optypes in sorted(onnx_to_optype.items()):
                if not isinstance(optypes, (set, frozenset, tuple, list)):
                    findings.append(_operator_parity_finding(
                        step_rel, onnx_op,
                        f"ONNX_OP_TO_OPTYPES[{onnx_op!r}] must be a set of OpTypes",
                    ))
                    continue
                unknown_ops = sorted(set(optypes) - canonical_set)
                if unknown_ops:
                    findings.append(_operator_parity_finding(
                        step_rel, onnx_op,
                        f"ONNX_OP_TO_OPTYPES[{onnx_op!r}] references unknown OpTypes "
                        f"{unknown_ops}",
                    ))

    # ---- model-matrix builders/harness literal ONNX op usage parity ----
    for rel in ("test/model_matrix/builders.py", "test/harness/models.py"):
        tree = parsed.get(rel)
        if tree is None:
            continue
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "make_node"
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)
            ):
                op_name = node.args[0].value
                if op_name not in onnx_names:
                    findings.append(_operator_parity_finding(
                        rel, op_name,
                        f"{rel} builds ONNX op {op_name!r} missing from spec/ops.json",
                        int(getattr(node, "lineno", 1) or 1),
                    ))
    if "test/model_matrix/models.json" in texts:
        try:
            rows = _operator_parity_json_loads(texts["test/model_matrix/models.json"])
            if not isinstance(rows, list) or not rows:
                findings.append(_operator_parity_finding(
                    "test/model_matrix/models.json", "rows",
                    "model matrix JSON must be a non-empty list",
                ))
        except Exception as exc:
            findings.append(_operator_parity_finding(
                "test/model_matrix/models.json", "json",
                f"model matrix JSON invalid: {exc}",
            ))

    return sorted(set(findings), key=lambda v: v.sort_key())


def count_operator_registry_parity_failures(
    repo_root: Path = REPO_ROOT,
) -> int:
    """Return the active `operator_registry_parity_failures` metric value."""
    return len(collect_operator_registry_parity_findings(repo_root))


# Operator Metadata Manual-Mirror Guard (P8.S8+) -----------------------------------------------------
# Zero-baseline rule behind the `operator_metadata_manual_mirror_findings` metric.  The scanner is
# shared by `check_layers.py` and `ownership_metrics.py` (no duplicated rule logic).

OPERATOR_METADATA_MANUAL_MIRROR_ACTIVATION = "P8.S8"
OPERATOR_METADATA_MANUAL_MIRROR_OWNER_GROUP = "operator_metadata"
OPERATOR_METADATA_EXEMPT_SYMBOLS = frozenset({
    ("compiler/capabilities.py", "_W4_DTYPE_CAPABLE_ONNX_OPS"),
    ("compiler/capabilities.py", "_CORE_BASE_EPILOGUE_PRODUCERS"),
    ("compiler/capabilities.py", "_CORE_BASE_BIAS_PRODUCERS"),
    ("compiler/passes/entry_binding.py", "_FUSABLE_PRE_OPS"),
    ("compiler/passes/entry_binding.py", "_SPATIAL_POOL_OPS"),
    ("compiler/passes/pad_elimination.py", "_STRIDED_ENTRY_CONSUMER_OPS"),
    ("compiler/passes/fallback_diagnostics.py", "_GLUE_CPU_OPS"),
})
# Descriptor-opcode aliases allowed in `litenpu_hw_regs.h`; they must consume `LITENPU_DESC_OP_*`
# (not topological `OpType` values or numeric literals).
LITENPU_HW_REGS_DESC_OPCODE_ALIASES = frozenset({
    "LITENPU_OP_SET_BASE",
    "LITENPU_OP_NOP_FENCE",
})
_OPERATOR_METADATA_HW_REGS_DESC_OPCODE_TARGETS = {
    "LITENPU_OP_SET_BASE": "LITENPU_DESC_OP_SET_BASE",
    "LITENPU_OP_NOP_FENCE": "LITENPU_DESC_OP_NOP_FENCE",
}
OPERATOR_METADATA_PYTHON_SCAN_EXACT_RELS = frozenset({
    "compiler/capabilities.py",
    "compiler/compiler_diagnostics.py",
    "compiler/frontend_onnx.py",
    "compiler/operators.py",
})
OPERATOR_METADATA_PYTHON_SCAN_PREFIXES = (
    "compiler/onnx_frontend/",
    "compiler/passes/",
)
OPERATOR_METADATA_VALIDATOR_C_PREFIX = "driver/common/litenpu_plan_validator"
OPERATOR_METADATA_VALIDATOR_PAYLOAD_REL = "driver/common/litenpu_plan_validator_payload.c"
OPERATOR_METADATA_LIVENESS_REL = "driver/common/litenpu_liveness.c"
OPERATOR_METADATA_HW_REGS_REL = "driver/include/internal/litenpu_hw_regs.h"
_OPERATOR_METADATA_OP_SYMBOL_RE = re.compile(
    r"(?:^|_)(?:OPS|OP_NAMES|OPCODES|CAPABILITY(?:_LIST)?|CAPABILITIES|REGISTRY)(?:$|_)"
)
_OPERATOR_METADATA_HOOK_IDENT_RE = re.compile(
    r"(?i)(?:(?:^|_)(?:register|unregister)(?:_|$)|"
    r"(?:callback|hook|fnptr|function_ptr|function_pointer)|"
    r"dispatch_table|handler_map)"
)
_OPERATOR_METADATA_FORBIDDEN_OPERATORS_CALLS = frozenset({
    "eval", "exec", "compile", "__import__", "import_module",
    "getattr", "setattr", "delattr", "globals", "locals",
})
_OPERATOR_METADATA_C_INT_LITERAL_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:0[xX][0-9A-Fa-f]+|\d+)[uUlL]*(?![A-Za-z0-9_])"
)


@dataclass(frozen=True)
class _OperatorMetadataMirrorCatalog:
    canonical_names: frozenset[str]
    canonical_codes: frozenset[int]
    aliases: frozenset[str]
    optype_members: frozenset[str]
    onnx_names: frozenset[str]
    op_literal_names: frozenset[str]
    capability_fields: frozenset[str]


def _operator_metadata_mirror_catalog(repo_root: Path) -> _OperatorMetadataMirrorCatalog:
    """Load the operator/ONNX name and metadata-field catalog from spec JSON files.

    The supplied `repo_root` is tried first (synthetic/fixture trees); if it does not contain the
    spec files the live repository spec is used as a fallback so injected synthetic files are
    still scanned against the real operator universe.
    """
    root = Path(repo_root)
    last_error: Exception | None = None
    for base in (root, REPO_ROOT):
        ops_path = base / "spec" / "ops.json"
        plan_path = base / "spec" / "plan_contract.json"
        if not ops_path.is_file() or not plan_path.is_file():
            continue
        try:
            ops_spec = _operator_parity_json_loads(ops_path.read_text(encoding="utf-8"))
            plan_spec = _operator_parity_json_loads(plan_path.read_text(encoding="utf-8"))
            canonical_names = frozenset(
                str(entry["name"]) for entry in ops_spec["ops"]
            )
            canonical_codes = frozenset(
                int(value) for value in plan_spec["enums"]["op_type"].values()
            )
            aliases = frozenset(str(name) for name in ops_spec.get("aliases", ()))
            onnx_names = frozenset(
                str(entry["op_name"]) for entry in ops_spec["onnx_ops"]
            )
            capability_fields: set[str] = {"op_type", "name", "op_name"}
            for entry in ops_spec["ops"]:
                capability_fields.update(str(key) for key in entry)
            for entry in ops_spec["onnx_ops"]:
                capability_fields.update(str(key) for key in entry)
            return _OperatorMetadataMirrorCatalog(
                canonical_names=canonical_names,
                canonical_codes=canonical_codes,
                aliases=aliases,
                optype_members=canonical_names | aliases,
                onnx_names=onnx_names,
                op_literal_names=canonical_names | aliases | onnx_names,
                capability_fields=frozenset(capability_fields),
            )
        except Exception as exc:  # pragma: no cover - defensive fallback
            last_error = exc
            continue
    if last_error is not None:
        raise ValueError(
            f"unable to load operator metadata mirror catalog: {last_error}"
        ) from last_error
    return _OperatorMetadataMirrorCatalog(
        canonical_names=frozenset(),
        canonical_codes=frozenset(),
        aliases=frozenset(),
        optype_members=frozenset(),
        onnx_names=frozenset(),
        op_literal_names=frozenset(),
        capability_fields=frozenset(),
    )


def _operator_metadata_mirror_finding(
    rel_path: str,
    line: int,
    symbol: str,
    message: str,
) -> Violation:
    return Violation(
        rule=RULE_OPERATOR_METADATA_MANUAL_MIRROR,
        path=rel_path,
        line=int(line),
        symbol=str(symbol),
        message=str(message),
    )


def is_operator_metadata_manual_mirror_scan_target(rel_path: str) -> bool:
    """Return True for production Python/C paths covered by the P8.S8 manual-mirror guard."""
    rel = Path(rel_path).as_posix()
    if rel in _HWD_GENERATED_CONTRACT_RELS:
        return False
    suffix = Path(rel).suffix
    if suffix == ".py":
        if rel in OPERATOR_METADATA_PYTHON_SCAN_EXACT_RELS:
            return True
        return any(rel.startswith(prefix) for prefix in OPERATOR_METADATA_PYTHON_SCAN_PREFIXES)
    if suffix == ".c" and rel.startswith(OPERATOR_METADATA_VALIDATOR_C_PREFIX):
        return True
    return rel in (OPERATOR_METADATA_LIVENESS_REL, OPERATOR_METADATA_HW_REGS_REL)


def _operator_metadata_mirror_iter_module_statements(
    body: list[ast.stmt],
) -> Iterable[ast.stmt]:
    """Yield module-level statements, descending only into top-level control blocks."""
    for stmt in body:
        yield stmt
        if isinstance(stmt, ast.If):
            yield from _operator_metadata_mirror_iter_module_statements(stmt.body)
            yield from _operator_metadata_mirror_iter_module_statements(stmt.orelse)
        elif isinstance(stmt, ast.Try):
            yield from _operator_metadata_mirror_iter_module_statements(stmt.body)
            yield from _operator_metadata_mirror_iter_module_statements(stmt.orelse)
            yield from _operator_metadata_mirror_iter_module_statements(stmt.finalbody)
            for handler in stmt.handlers:
                yield from _operator_metadata_mirror_iter_module_statements(handler.body)
        elif isinstance(stmt, (ast.With, ast.AsyncWith)):
            yield from _operator_metadata_mirror_iter_module_statements(stmt.body)


def _operator_metadata_mirror_assignment_symbols(node: ast.AST) -> list[str]:
    symbols: list[str] = []
    if isinstance(node, ast.Assign):
        for target in node.targets:
            for child in ast.walk(target):
                if isinstance(child, ast.Name):
                    symbols.append(child.id)
    elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
        symbols.append(node.target.id)
    return symbols


def _operator_metadata_mirror_optype_aliases(tree: ast.AST) -> set[str]:
    aliases = {"OpType"}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if module in ("litenpu.common", "common"):
                for alias in node.names:
                    if alias.name == "OpType":
                        aliases.add(alias.asname or alias.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name in ("litenpu.common", "common"):
                    # `common.OpType.GEMM` is handled via the attribute chain below.
                    aliases.add((alias.asname or alias.name) + ".OpType")
    return aliases


def _operator_metadata_mirror_is_optype_attr(
    node: ast.Attribute,
    optype_aliases: set[str],
) -> bool:
    value = node.value
    if isinstance(value, ast.Name) and value.id in optype_aliases:
        return True
    if isinstance(value, ast.Attribute) and value.attr == "OpType":
        return True
    return False


def _operator_metadata_mirror_is_optype_subscript(
    node: ast.Subscript,
    optype_aliases: set[str],
    members: frozenset[str],
) -> bool:
    value = node.value
    if isinstance(value, ast.Name) and value.id in optype_aliases:
        pass
    elif isinstance(value, ast.Attribute) and value.attr == "OpType":
        pass
    else:
        return False
    sl = node.slice
    return isinstance(sl, ast.Constant) and isinstance(sl.value, str) and sl.value in members


def _operator_metadata_mirror_unwrap_constructor(node: ast.AST) -> ast.AST:
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in ("frozenset", "set", "tuple", "list")
        and len(node.args) == 1
        and not node.keywords
    ):
        return node.args[0]
    return node


def _operator_metadata_mirror_allowed_node_dispatch(value: ast.AST) -> bool:
    if not isinstance(value, ast.Dict):
        return False
    for key, val in zip(value.keys, value.values):
        if key is None:
            if not (
                isinstance(val, ast.DictComp)
                and len(val.generators) == 1
                and not val.generators[0].ifs
                and isinstance(val.generators[0].iter, ast.Name)
                and val.generators[0].iter.id == "_NONLINEAR_OPS"
            ):
                return False
        elif not (isinstance(key, ast.Constant) and isinstance(key.value, str)):
            return False
        if not isinstance(val, (ast.Name, ast.Attribute, ast.DictComp)):
            return False
    return True


def _operator_metadata_mirror_static_str(node: ast.AST | None) -> str | None:
    """Fold statically-known string expressions (implicit/explicit concat, literals, f-strings)."""
    if node is None:
        return None
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left = _operator_metadata_mirror_static_str(node.left)
        right = _operator_metadata_mirror_static_str(node.right)
        if left is not None and right is not None:
            return left + right
        return None
    if isinstance(node, ast.JoinedStr):
        parts: list[str] = []
        for part in node.values:
            if isinstance(part, ast.Constant) and isinstance(part.value, str):
                parts.append(part.value)
            elif (
                isinstance(part, ast.FormattedValue)
                and part.conversion == -1
                and part.format_spec is None
            ):
                inner = _operator_metadata_mirror_static_str(part.value)
                if inner is None:
                    return None
                parts.append(inner)
            else:
                return None
        return "".join(parts)
    return None


def _operator_metadata_mirror_static_strings(value: ast.AST) -> set[str]:
    """Return every statically-known string value appearing in an expression tree."""
    found: set[str] = set()

    def visit(node: ast.AST) -> None:
        text = _operator_metadata_mirror_static_str(node)
        if text is not None:
            found.add(text)
        for child in ast.iter_child_nodes(node):
            visit(child)

    visit(value)
    return found


def _operator_metadata_mirror_boundary_is_derived(value: ast.AST) -> bool:
    """Require BOUNDARY_PASS_LAYER_OPS to be a direct generated-metadata query."""
    if not isinstance(value, ast.Call):
        return False
    func = value.func
    if isinstance(func, ast.Attribute) and func.attr == "ops_with_boundary_passthrough":
        return not value.args and not value.keywords
    if (
        isinstance(func, ast.Name)
        and func.id in ("frozenset", "set", "tuple", "list", "sorted")
        and len(value.args) == 1
        and not value.keywords
    ):
        return _operator_metadata_mirror_boundary_is_derived(value.args[0])
    return False


def _operator_metadata_mirror_code_literals(
    value: ast.AST,
    catalog: _OperatorMetadataMirrorCatalog,
) -> list[int]:
    codes = catalog.canonical_codes
    if not codes:
        return []
    hits: set[int] = set()
    for node in ast.walk(value):
        if isinstance(node, (ast.List, ast.Tuple, ast.Set)) and node.elts:
            values: list[int] = []
            all_int = True
            for elt in node.elts:
                if (
                    isinstance(elt, ast.Constant)
                    and isinstance(elt.value, int)
                    and not isinstance(elt.value, bool)
                ):
                    values.append(int(elt.value))
                else:
                    all_int = False
                    break
            if all_int:
                distinct = set(values)
                if len(distinct) >= 2 and distinct <= codes:
                    hits.update(distinct)
        elif isinstance(node, ast.Dict):
            for key in node.keys:
                if (
                    isinstance(key, ast.Constant)
                    and isinstance(key.value, int)
                    and not isinstance(key.value, bool)
                    and int(key.value) in codes
                ):
                    hits.add(int(key.value))
    return sorted(hits)


def _operator_metadata_mirror_scan_operators_python(
    rel_path: str,
    tree: ast.AST,
    catalog: _OperatorMetadataMirrorCatalog,
) -> list[Violation]:
    found: dict[tuple[int, str], Violation] = {}

    def add(line: int, symbol: str, message: str) -> None:
        key = (int(line), str(symbol))
        if key not in found:
            found[key] = _operator_metadata_mirror_finding(
                rel_path, line, symbol, message
            )

    doc_nodes = _op_ast_docstring_nodes(tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name == "*":
                    add(
                        int(getattr(node, "lineno", 1) or 1),
                        "*",
                        "compiler/operators.py must not use wildcard imports",
                    )
                    continue
                for candidate in (alias.name, alias.asname or ""):
                    if candidate == "Callable" or candidate.endswith(".Callable"):
                        add(
                            int(getattr(node, "lineno", 1) or 1),
                            "Callable",
                            "compiler/operators.py must stay a pure query module without "
                            "Callable/function-pointer dispatch",
                        )
                    elif candidate and _OPERATOR_METADATA_HOOK_IDENT_RE.search(candidate):
                        add(
                            int(getattr(node, "lineno", 1) or 1),
                            candidate,
                            "compiler/operators.py must not import/register hooks or "
                            f"callbacks ({candidate!r})",
                        )
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "*":
                    add(
                        int(getattr(node, "lineno", 1) or 1),
                        "*",
                        "compiler/operators.py must not use wildcard imports",
                    )
                    continue
                for candidate in (alias.name, alias.asname or ""):
                    if candidate == "Callable" or candidate.endswith(".Callable"):
                        add(
                            int(getattr(node, "lineno", 1) or 1),
                            "Callable",
                            "compiler/operators.py must stay a pure query module without "
                            "Callable/function-pointer dispatch",
                        )
                    elif candidate and _OPERATOR_METADATA_HOOK_IDENT_RE.search(candidate):
                        add(
                            int(getattr(node, "lineno", 1) or 1),
                            candidate,
                            "compiler/operators.py must not import/register hooks or "
                            f"callbacks ({candidate!r})",
                        )
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if id(node) in doc_nodes:
                continue
            if node.value == "Callable":
                add(
                    int(getattr(node, "lineno", 1) or 1),
                    "Callable",
                    "compiler/operators.py must not reference Callable/function pointers",
                )
        if isinstance(node, ast.Name):
            if node.id == "Callable":
                add(
                    int(getattr(node, "lineno", 1) or 1),
                    "Callable",
                    "compiler/operators.py must not use Callable/function pointers",
                )
            elif _OPERATOR_METADATA_HOOK_IDENT_RE.search(node.id):
                add(
                    int(getattr(node, "lineno", 1) or 1),
                    node.id,
                    "compiler/operators.py must not use hook/callback/registration "
                    f"identifiers ({node.id!r})",
                )
        elif isinstance(node, ast.Attribute):
            if node.attr == "Callable":
                add(
                    int(getattr(node, "lineno", 1) or 1),
                    "Callable",
                    "compiler/operators.py must not use Callable/function pointers",
                )
            elif _OPERATOR_METADATA_HOOK_IDENT_RE.search(node.attr):
                add(
                    int(getattr(node, "lineno", 1) or 1),
                    node.attr,
                    "compiler/operators.py must not use hook/callback/registration "
                    f"attributes ({node.attr!r})",
                )
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if _OPERATOR_METADATA_HOOK_IDENT_RE.search(node.name):
                add(
                    int(getattr(node, "lineno", 1) or 1),
                    node.name,
                    "compiler/operators.py must not define hook/callback/registration "
                    f"helpers ({node.name!r})",
                )
        elif isinstance(node, ast.arg):
            if node.arg == "Callable":
                add(
                    int(getattr(node, "lineno", 1) or 1),
                    "Callable",
                    "compiler/operators.py must not use Callable annotations",
                )
            elif _OPERATOR_METADATA_HOOK_IDENT_RE.search(node.arg):
                add(
                    int(getattr(node, "lineno", 1) or 1),
                    node.arg,
                    "compiler/operators.py must not accept hook/callback/registration "
                    f"parameters ({node.arg!r})",
                )
        elif isinstance(node, ast.Call):
            func = node.func
            call_name: str | None = None
            if isinstance(func, ast.Name):
                call_name = func.id
            elif isinstance(func, ast.Attribute):
                call_name = func.attr
            if call_name in _OPERATOR_METADATA_FORBIDDEN_OPERATORS_CALLS:
                add(
                    int(getattr(node, "lineno", 1) or 1),
                    call_name,
                    "compiler/operators.py must not use dynamic dispatch/import calls "
                    f"({call_name!r})",
                )

    for stmt in _operator_metadata_mirror_iter_module_statements(list(tree.body)):
        if not isinstance(stmt, (ast.Assign, ast.AnnAssign)):
            continue
        symbols = _operator_metadata_mirror_assignment_symbols(stmt)
        if not symbols:
            continue
        if all(symbol in ("__all__",) for symbol in symbols):
            continue
        # `__all__` is the only allowed module-level data assignment; any other
        # data/function table is a hand-maintained mirror in a pure query module.
        for symbol in symbols:
            if symbol == "__all__":
                continue
            add(
                int(getattr(stmt, "lineno", 1) or 1),
                symbol,
                "compiler/operators.py must stay a pure query module without module-level "
                f"data assignment {symbol!r}",
            )
    return sorted(found.values(), key=lambda v: v.sort_key())


def _scan_operator_metadata_manual_mirror_python(
    rel_path: str,
    text: str,
    tree: ast.AST,
    catalog: _OperatorMetadataMirrorCatalog,
) -> list[Violation]:
    findings: list[Violation] = []
    if rel_path == "compiler/operators.py":
        findings.extend(
            _operator_metadata_mirror_scan_operators_python(rel_path, tree, catalog)
        )
    optype_aliases = _operator_metadata_mirror_optype_aliases(tree)
    for stmt in _operator_metadata_mirror_iter_module_statements(list(tree.body)):
        if not isinstance(stmt, (ast.Assign, ast.AnnAssign)):
            continue
        value = stmt.value
        if value is None:
            continue
        symbols = _operator_metadata_mirror_assignment_symbols(stmt)
        if not symbols:
            continue
        non_exempt = [
            symbol for symbol in symbols
            if (rel_path, symbol) not in OPERATOR_METADATA_EXEMPT_SYMBOLS
        ]
        if not non_exempt:
            continue
        symbol_label = ",".join(dict.fromkeys(non_exempt))
        line = int(getattr(stmt, "lineno", 1) or 1)
        if (
            rel_path == "compiler/frontend_onnx.py"
            and non_exempt == ["_NODE_DISPATCH"]
            and _operator_metadata_mirror_allowed_node_dispatch(value)
        ):
            continue

        op_literal_hits = {
            text for text in _operator_metadata_mirror_static_strings(value)
            if text in catalog.op_literal_names
        }
        optype_attr_hits: set[str] = set()
        capability_field_hits: set[str] = set()
        for child in ast.walk(value):
            if isinstance(child, ast.Attribute) and child.attr in catalog.optype_members:
                if _operator_metadata_mirror_is_optype_attr(child, optype_aliases):
                    optype_attr_hits.add(child.attr)
            elif isinstance(child, ast.Subscript):
                if _operator_metadata_mirror_is_optype_subscript(
                    child, optype_aliases, catalog.optype_members
                ):
                    sl = child.slice
                    if isinstance(sl, ast.Constant) and isinstance(sl.value, str):
                        optype_attr_hits.add(sl.value)
            if isinstance(child, ast.Dict):
                for key in child.keys:
                    folded_key = _operator_metadata_mirror_static_str(key)
                    if folded_key in catalog.capability_fields:
                        capability_field_hits.add(folded_key)
            elif isinstance(child, ast.keyword):
                if child.arg in catalog.capability_fields:
                    capability_field_hits.add(child.arg)

        code_literal_hits = _operator_metadata_mirror_code_literals(value, catalog)
        op_symbolish = any(
            _OPERATOR_METADATA_OP_SYMBOL_RE.search(symbol) for symbol in non_exempt
        )
        literal_collection_mirror = False
        if op_symbolish:
            node = _operator_metadata_mirror_unwrap_constructor(value)
            if isinstance(node, (ast.List, ast.Tuple, ast.Set, ast.Dict)):
                literal_collection_mirror = True
        boundary_underived = any(
            symbol == "BOUNDARY_PASS_LAYER_OPS"
            and not _operator_metadata_mirror_boundary_is_derived(value)
            for symbol in non_exempt
        )

        evidence: list[str] = []
        if op_literal_hits:
            evidence.append(
                "operator/ONNX name literals " + repr(sorted(op_literal_hits)[:8])
            )
        if optype_attr_hits:
            evidence.append(
                "OpType member literals " + repr(sorted(optype_attr_hits)[:8])
            )
        if capability_field_hits:
            evidence.append(
                "capability metadata field literals "
                + repr(sorted(capability_field_hits)[:8])
            )
        if code_literal_hits:
            evidence.append(
                "opcode numeric literals " + repr(sorted(code_literal_hits)[:8])
            )
        if literal_collection_mirror:
            evidence.append("literal operator-list collection")
        if boundary_underived:
            evidence.append(
                "BOUNDARY_PASS_LAYER_OPS must derive from generated "
                "boundary_passthrough metadata"
            )
        if evidence:
            findings.append(_operator_metadata_mirror_finding(
                rel_path,
                line,
                symbol_label,
                "hand-written operator metadata mirror in module-level assignment "
                f"{symbol_label}: " + "; ".join(evidence),
            ))
    return findings


def _operator_metadata_mirror_numeric_case_codes(
    stripped: str,
    catalog: _OperatorMetadataMirrorCatalog | None,
) -> list[tuple[int, int]]:
    """Return (value, first_line) for numeric `case` opcode labels (mirror heuristic)."""
    if catalog is None or not catalog.canonical_codes:
        return []
    found: dict[int, int] = {}
    for match in re.finditer(
        r"\bcase\s+(0[xX][0-9A-Fa-f]+|\d+)[uUlL]*\s*:", stripped
    ):
        token = match.group(1)
        try:
            value = int(token, 16) if token.lower().startswith("0x") else int(token, 10)
        except ValueError:
            continue
        if value in catalog.canonical_codes and value not in found:
            found[value] = stripped[:match.start()].count("\n") + 1
    if len(found) < 4:
        return []
    return sorted((value, line) for value, line in found.items())

def _scan_operator_metadata_manual_mirror_c(
    rel_path: str,
    text: str,
    catalog: _OperatorMetadataMirrorCatalog | None = None,
) -> list[Violation]:
    found: dict[tuple[int, str], Violation] = {}

    def add(line: int, symbol: str, message: str) -> None:
        key = (int(line), str(symbol))
        if key not in found:
            found[key] = _operator_metadata_mirror_finding(
                rel_path, line, symbol, message
            )

    if rel_path == OPERATOR_METADATA_LIVENESS_REL:
        comments_cleaned = _strip_c_comments_keep_strings(text)
        if not re.search(
            r'^\s*#\s*include\s+"litenpu_op_registry_gen\.h"',
            comments_cleaned, re.M
        ):
            add(
                1,
                "litenpu_op_registry_gen.h",
                "litenpu_liveness.c must include generated litenpu_op_registry_gen.h",
            )
        stripped = _strip_c_comments_and_strings(text)
        for match in re.finditer(r"\blv_family_from_op_type\b", stripped):
            add(
                stripped[:match.start()].count("\n") + 1,
                "lv_family_from_op_type",
                "legacy hand-written lv_family_from_op_type liveness mirror must stay removed",
            )
        for match in re.finditer(r"\bswitch\s*\(([^()]*)\)", stripped):
            control = match.group(1)
            if re.search(r"\b(?:op_type|op)\b", control):
                add(
                    stripped[:match.start()].count("\n") + 1,
                    "switch(" + control.strip() + ")",
                    "hand-written liveness family switch over operator type is forbidden; "
                    "call generated lp_op_registry_liveness_family()",
                )
        for match in re.finditer(
            r"\bcase\s+((?:LITENPU_OP_|LP_OP_TYPE_)[A-Z0-9_]+)", stripped
        ):
            add(
                stripped[:match.start()].count("\n") + 1,
                match.group(1),
                "hand-written liveness LITENPU_OP_*/LP_OP_TYPE_* switch case mirror is forbidden",
            )
        numeric_cases = _operator_metadata_mirror_numeric_case_codes(stripped, catalog)
        if numeric_cases:
            add(
                min(line for _value, line in numeric_cases),
                "numeric-opcode-cases",
                "hand-written numeric opcode-case liveness mirror is forbidden "
                f"(values={[value for value, _line in numeric_cases[:8]]})",
            )
        for match in re.finditer(r"\bLITENPU_OP_[A-Z0-9_]+\b", stripped):
            token = match.group(0)
            if token in ("LITENPU_OP_NOP", "LITENPU_OP_TRANSPOSE_2D"):
                # Existing step-kind special markers (LP_STEP_TRANSPOSE / CPU NOP),
                # not an op-type family mirror.
                continue
            add(
                stripped[:match.start()].count("\n") + 1,
                token,
                f"hand-written liveness op-type token mirror {token} is forbidden",
            )
        for match in re.finditer(r"\bLP_OP_TYPE_[A-Z0-9_]+\b", stripped):
            token = match.group(0)
            add(
                stripped[:match.start()].count("\n") + 1,
                token,
                f"litenpu_liveness.c must query generated registry instead of op token {token}",
            )
        if not re.search(r"\blp_op_registry_liveness_family\s*\(", stripped):
            add(
                1,
                "lp_op_registry_liveness_family",
                "litenpu_liveness.c must call generated lp_op_registry_liveness_family()",
            )
        return sorted(found.values(), key=lambda v: v.sort_key())

    if rel_path.startswith(OPERATOR_METADATA_VALIDATOR_C_PREFIX) and rel_path.endswith(".c"):
        stripped = _strip_c_comments_and_strings(text)
        for match in re.finditer(r"\blp_pv_op_type_known\b", stripped):
            add(
                stripped[:match.start()].count("\n") + 1,
                "lp_pv_op_type_known",
                "legacy hand-written lp_pv_op_type_known validator mirror must stay removed",
            )
        for match in re.finditer(r"\bswitch\s*\(([^()]*)\)", stripped):
            control = match.group(1)
            if re.search(r"\b(?:op_type|op)\b", control):
                add(
                    stripped[:match.start()].count("\n") + 1,
                    "switch(" + control.strip() + ")",
                    "hand-written validator switch over operator type is forbidden; "
                    "call generated lp_op_registry_op_known()",
                )
        for match in re.finditer(
            r"\bcase\s+((?:LITENPU_OP_|LP_OP_TYPE_)[A-Z0-9_]+)", stripped
        ):
            add(
                stripped[:match.start()].count("\n") + 1,
                match.group(1),
                "hand-written validator LITENPU_OP_*/LP_OP_TYPE_* switch case mirror "
                "is forbidden",
            )
        numeric_cases = _operator_metadata_mirror_numeric_case_codes(stripped, catalog)
        if numeric_cases:
            add(
                min(line for _value, line in numeric_cases),
                "numeric-opcode-cases",
                "hand-written numeric opcode-case validator mirror is forbidden "
                f"(values={[value for value, _line in numeric_cases[:8]]})",
            )
        if rel_path == OPERATOR_METADATA_VALIDATOR_PAYLOAD_REL:
            comments_cleaned = _strip_c_comments_keep_strings(text)
            if not re.search(
                r'^\s*#\s*include\s+"litenpu_op_registry_gen\.h"',
                comments_cleaned, re.M
            ):
                add(
                    1,
                    "litenpu_op_registry_gen.h",
                    "validator payload module must include generated litenpu_op_registry_gen.h",
                )
            if not re.search(r"\blp_op_registry_op_known\s*\(", stripped):
                add(
                    1,
                    "lp_op_registry_op_known",
                    "validator payload module must call generated "
                    "lp_op_registry_op_known()",
                )
        return sorted(found.values(), key=lambda v: v.sort_key())

    if rel_path == OPERATOR_METADATA_HW_REGS_REL:
        comments_cleaned = _strip_c_comments_keep_strings(text)
        if not re.search(
            r'^\s*#\s*include\s+"litenpu_plan_contract_gen\.h"',
            comments_cleaned, re.M
        ):
            add(
                1,
                "litenpu_plan_contract_gen.h",
                "litenpu_hw_regs.h must include generated litenpu_plan_contract_gen.h "
                "and consume LP_OP_TYPE_* definitions",
            )
        stripped = _strip_c_comments_and_strings(text)
        seen_descriptor_aliases: set[str] = set()
        expected_topology_macros: set[str] = set()
        if catalog is not None and catalog.canonical_names:
            expected_topology_macros = {
                "LITENPU_OP_" + name
                for name in (catalog.canonical_names | catalog.aliases)
            }
        for line_no, line in enumerate(stripped.splitlines(), 1):
            match = re.match(
                r"^\s*#\s*define\s+(LITENPU_OP_[A-Z0-9_]+)\b(.*)$", line
            )
            if not match:
                continue
            name = match.group(1)
            rhs = match.group(2).strip()
            if name.endswith("_T_DEFINED"):
                continue
            has_int_literal = bool(
                _OPERATOR_METADATA_C_INT_LITERAL_RE.search(rhs)
            )
            if name in LITENPU_HW_REGS_DESC_OPCODE_ALIASES:
                seen_descriptor_aliases.add(name)
                expected = _OPERATOR_METADATA_HW_REGS_DESC_OPCODE_TARGETS[name]
                if not re.search(r"\b" + re.escape(expected) + r"\b", rhs):
                    add(
                        line_no,
                        name,
                        f"descriptor-opcode alias {name} must consume generated "
                        f"{expected} (not OpType/numeric mirror)",
                    )
                elif has_int_literal:
                    add(
                        line_no,
                        name,
                        f"descriptor-opcode alias {name} must not contain numeric "
                        f"literal mirror: {rhs!r}",
                    )
                continue
            if expected_topology_macros and name not in expected_topology_macros:
                add(
                    line_no,
                    name,
                    f"unexpected topological operator macro alias {name} is not a "
                    "generated canonical/alias OpType name",
                )
            if not re.search(r"\bLP_OP_TYPE_[A-Z0-9_]+\b", rhs):
                add(
                    line_no,
                    name,
                    f"topological operator macro {name} must consume generated "
                    f"LP_OP_TYPE_* definition (numeric/enum mirror forbidden): {rhs!r}",
                )
            elif has_int_literal:
                add(
                    line_no,
                    name,
                    f"topological operator macro {name} must not contain numeric "
                    f"literal mirror: {rhs!r}",
                )
        for alias_name in sorted(
            LITENPU_HW_REGS_DESC_OPCODE_ALIASES - seen_descriptor_aliases
        ):
            expected = _OPERATOR_METADATA_HW_REGS_DESC_OPCODE_TARGETS[alias_name]
            add(
                1,
                alias_name,
                f"descriptor-opcode alias {alias_name} must consume generated "
                f"{expected}",
            )
        # Any other use of a non-guard `LITENPU_OP_*` token (enum/const/static mirror) is
        # rejected; only `#define` definitions (validated above) and `#ifndef/#ifdef`
        # guards are allowed.
        for match in re.finditer(r"\bLITENPU_OP_[A-Z0-9_]+\b", stripped):
            token = match.group(0)
            if token.endswith("_T_DEFINED"):
                continue
            line_start = stripped.rfind("\n", 0, match.start()) + 1
            line_end = stripped.find("\n", match.start())
            if line_end < 0:
                line_end = len(stripped)
            line = stripped[line_start:line_end].strip()
            if re.match(r"^#\s*define\s+" + re.escape(token) + r"\b", line):
                continue
            if re.match(
                r"^#\s*(?:ifndef|ifdef)\s+" + re.escape(token) + r"\b", line
            ):
                continue
            add(
                stripped[:match.start()].count("\n") + 1,
                token,
                f"topological LITENPU_OP_* enum/numeric mirror token {token} is "
                "forbidden outside generated LP_OP_TYPE_* #define aliases",
            )
        return sorted(found.values(), key=lambda v: v.sort_key())

    return []


def scan_operator_metadata_manual_mirror(
    rel_path: str,
    text: str,
    *,
    tree: ast.AST | None = None,
    repo_root: Path = REPO_ROOT,
    catalog: _OperatorMetadataMirrorCatalog | None = None,
) -> list[Violation]:
    """Scan one production Python/C file for hand-written operator metadata mirrors."""
    rel = Path(rel_path).as_posix()
    if not is_operator_metadata_manual_mirror_scan_target(rel):
        return []
    suffix = Path(rel).suffix
    if suffix == ".py":
        if catalog is None:
            catalog = _operator_metadata_mirror_catalog(repo_root)
        if tree is None:
            try:
                tree = ast.parse(text, filename=rel)
            except SyntaxError:
                return []
        findings = _scan_operator_metadata_manual_mirror_python(
            rel, text, tree, catalog
        )
    else:
        if catalog is None:
            catalog = _operator_metadata_mirror_catalog(repo_root)
        findings = _scan_operator_metadata_manual_mirror_c(rel, text, catalog)
    return sorted(set(findings), key=lambda v: v.sort_key())


def collect_operator_metadata_manual_mirror_findings(
    repo_root: Path = REPO_ROOT,
) -> list[Violation]:
    """Return deterministic real findings for the P8.S8 manual-mirror guard."""
    root = Path(repo_root)
    try:
        catalog = _operator_metadata_mirror_catalog(root)
    except ValueError:
        return []
    findings: list[Violation] = []
    for rel in list_working_files(root):
        if not is_operator_metadata_manual_mirror_scan_target(rel):
            continue
        path = root / rel
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        findings.extend(
            scan_operator_metadata_manual_mirror(
                rel, text, repo_root=root, catalog=catalog
            )
        )
    return sorted(set(findings), key=lambda v: v.sort_key())


def count_operator_metadata_manual_mirror_findings(
    repo_root: Path = REPO_ROOT,
) -> int:
    """Return the active `operator_metadata_manual_mirror_findings` metric value."""
    return len(collect_operator_metadata_manual_mirror_findings(repo_root))


# Ownership Scanners (P5.S2+) ------------------------------------------------------------------------

OWNERSHIP_SCAN_ROOT_PREFIXES = ("driver/common/", "driver/backends/", "driver/kernel/core/")

# Rule aliases; registered in RULE_NAMES/OWNERSHIP_RULES in their own activation stages
# (session shell at P5.S3; single error/diag owner at P5.S4).
_SESSION_SHELL_RULE_NAME = RULE_SESSION_SHELL_OWNERSHIP
_SINGLE_ERROR_DIAG_RULE_NAME = RULE_SINGLE_ERROR_DIAG_OWNER

_OWNERSHIP_FILE_GROUP_CACHE: dict[tuple[int, str], str | None] = {}


def _ownership_owner_group_from_manifest(
    data: dict[str, Any], rel_path: str
) -> str | None:
    path = Path(rel_path).as_posix()
    for group, files in data.get("owner_groups", {}).items():
        if path in files:
            return group
    name = Path(path).name
    if path.startswith("driver/common/"):
        if name.startswith("litenpu_runner") and name.endswith(".c"):
            return "runner"
        if name.startswith("litenpu_scheduler") and name.endswith(".c"):
            return "scheduler"
        if name.startswith("litenpu_plan_validator") and name.endswith(".c"):
            if name == "litenpu_plan_validator.c":
                return "validator_main"
            for suffix, group in (
                ("_plan.c", "validator_plan"),
                ("_reloc.c", "validator_reloc"),
                ("_payload.c", "validator_payload"),
                ("_hardening.c", "validator_hardening"),
            ):
                if name.endswith(suffix):
                    return group
            return "validator_main"
    if path.startswith("driver/kernel/core/"):
        return "kernel_core"
    if path.startswith("driver/kernel/bus/"):
        return "kernel_bus"
    if path.startswith("driver/backends/"):
        return "backend"
    return None


def ownership_owner_group(rel_path: str) -> str | None:
    """Return the manifest owner group for a production C path (prefix-aware for splits)."""
    return _ownership_owner_group_from_manifest(OWNERSHIP_MANIFEST, rel_path)


def is_ownership_field_scan_target(rel_path: str) -> bool:
    """Return True for production C/H sources scanned for private field accesses."""
    path = Path(rel_path).as_posix()
    if path.startswith("driver/include/internal/") or path.startswith("driver/kernel/include/"):
        return False
    if not path.startswith(OWNERSHIP_SCAN_ROOT_PREFIXES):
        return False
    return Path(path).suffix in (".c", ".h")


def ownership_stage_rank(stage: str) -> int:
    try:
        return OWNERSHIP_STAGE_ORDER.index(stage)
    except ValueError:
        return -1


def ownership_stage_active(stage: str | None, activation: str) -> bool:
    """Return True when `stage` has reached the requested activation stage.

    `stage=None` means "all manifest rules" for low-level scanners; the repo-wide
    `check_layers.py` pass explicitly uses stage `"P6.S2"` and
    `ownership_metrics.py` passes the requested activation stage.
    """
    if stage is None:
        return True
    stage_rank = ownership_stage_rank(stage)
    activation_rank = ownership_stage_rank(activation)
    if stage_rank < 0 or activation_rank < 0:
        return False
    return stage_rank >= activation_rank


def _ownership_normalize_type_key(name: str) -> str:
    text = name.strip()
    text = re.sub(r"^(?:const|volatile|restrict)\b\s*", "", text)
    text = re.sub(r"^(?:struct|union)\s+", "", text)
    return text.strip()


def ownership_struct_index(manifest: dict[str, Any] | None = None) -> dict[str, str]:
    """Map typedef/struct-tag spellings to canonical private_struct manifest keys."""
    data = manifest or OWNERSHIP_MANIFEST
    index: dict[str, str] = {}
    for key, spec in data.get("private_structs", {}).items():
        forms = {key}
        tag = spec.get("struct_tag")
        if tag:
            forms.add(tag)
            forms.add("struct " + tag)
        for alias in spec.get("aliases", ()):
            forms.add(alias)
            forms.add("struct " + alias)
        if key.endswith("_t"):
            forms.add(key[:-2])
            forms.add("struct " + key[:-2])
        else:
            forms.add(key + "_t")
        for form in forms:
            index[_ownership_normalize_type_key(form)] = key
    return index


def _resolve_ownership_type_tokens(
    tokens: list[tuple[str, str, int, int]],
    start: int,
    type_index: dict[str, str],
) -> tuple[str, int] | None:
    """Resolve a manifest private struct type starting at `tokens[start]`.

    Returns `(canonical_key, next_index)` or None. Handles qualifiers and
    `struct <tag>` / typedef forms; unknown types intentionally return None.
    """
    i = start
    n = len(tokens)
    while i < n and tokens[i][1] in ("const", "volatile", "restrict", "static", "extern",
                                     "register", "auto", "inline"):
        i += 1
    if i >= n:
        return None
    if tokens[i][1] in ("struct", "union"):
        if i + 1 >= n or tokens[i + 1][0] != "ident":
            return None
        tag = tokens[i + 1][1]
        key = type_index.get(tag)
        if key is None:
            return None
        return key, i + 2
    if tokens[i][0] != "ident":
        return None
    key = type_index.get(tokens[i][1])
    if key is None:
        return None
    return key, i + 1


def _parse_c_depth1_struct_fields(body: str) -> list[str]:
    """Extract depth-1 field names from a C struct body (without outer braces)."""
    parts: list[str] = []
    cur: list[str] = []
    paren = bracket = brace = 0
    i = 0
    while i < len(body):
        ch = body[i]
        if ch == "/" and i + 1 < len(body) and body[i + 1] == "/":
            j = body.find("\n", i)
            if j < 0:
                j = len(body)
            i = j
            continue
        if ch == "(":
            paren += 1
        elif ch == ")":
            paren = max(0, paren - 1)
        elif ch == "[":
            bracket += 1
        elif ch == "]":
            bracket = max(0, bracket - 1)
        elif ch == "{":
            brace += 1
        elif ch == "}":
            brace = max(0, brace - 1)
        if ch == ";" and paren == 0 and bracket == 0 and brace == 0:
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
        i += 1
    if "".join(cur).strip():
        parts.append("".join(cur))
    fields: list[str] = []
    for part in parts:
        text = part.strip()
        if not text or text.startswith("#"):
            continue
        # Drop preprocessor lines / attributes while preserving declarator names.
        text = re.sub(r"__attribute__\s*\(\(.*?\)\)", " ", text, flags=re.DOTALL)
        # Remove nested struct/union bodies (their inner names are not depth-1 fields).
        text = re.sub(r"\{[^{}]*\}", " ", text, flags=re.DOTALL)
        chunks: list[str] = []
        cur_chunk: list[str] = []
        d = 0
        for ch in text:
            if ch in "([":
                d += 1
            elif ch in ")]":
                d = max(0, d - 1)
            if ch == "," and d == 0:
                chunks.append("".join(cur_chunk))
                cur_chunk = []
            else:
                cur_chunk.append(ch)
        chunks.append("".join(cur_chunk))
        for chunk in chunks:
            c = chunk.strip()
            if not c:
                continue
            # Function pointer member: `ret (*name)(args)`.
            fp = re.search(r"\(\s*\*\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)", c)
            if fp:
                fields.append(fp.group(1))
                continue
            c = re.sub(r":\s*[^;]+$", "", c).strip()  # bitfield width
            c = re.sub(r"=\s*[^;]+$", "", c).strip()  # initializer (rare)
            m = re.search(r"([A-Za-z_][A-Za-z0-9_]*)\s*(?:\[[^\]]*\]\s*)*$", c)
            if m:
                fields.append(m.group(1))
    return fields


def parse_c_struct_definitions(text: str) -> list[dict[str, Any]]:
    """Parse C `struct [tag] { ... }` definitions and anonymous typedef structs."""
    stripped = _strip_c_comments_and_strings(text)
    defs: list[dict[str, Any]] = []
    for m in re.finditer(r"\b(?P<typedef>typedef\s+)?struct\s*(?P<tag>[A-Za-z_][A-Za-z0-9_]*)?\s*\{", stripped):
        brace = stripped.find("{", m.start())
        depth = 0
        end = None
        for idx in range(brace, len(stripped)):
            ch = stripped[idx]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    end = idx
                    break
        if end is None:
            continue
        body = stripped[brace + 1:end]
        fields = _parse_c_depth1_struct_fields(body)
        rest = stripped[end + 1:end + 160]
        typedef_name = None
        tm = re.match(r"\s*([A-Za-z_][A-Za-z0-9_]*)\s*;", rest)
        if m.group("typedef") and tm:
            typedef_name = tm.group(1)
        line = stripped[:m.start()].count("\n") + 1
        defs.append({
            "tag": m.group("tag") or "",
            "typedef": typedef_name or "",
            "fields": tuple(fields),
            "line": line,
        })
    return defs


def _find_struct_definition_in_text(
    text: str, key: str, spec: dict[str, Any]
) -> dict[str, Any] | None:
    defs = parse_c_struct_definitions(text)
    tag = spec.get("struct_tag") or _ownership_normalize_type_key(key)
    for d in defs:
        if d["tag"] == tag or (not d["tag"] and d["typedef"] == key):
            return d
    for d in defs:
        if d["typedef"] == key or d["typedef"] == tag:
            return d
    return None


def _session_shell_manifest_failures(data: dict[str, Any]) -> list[str]:
    """Validate the session-shell manifest section against the fixed P5.S3 contract."""
    failures: list[str] = []
    shell = data.get("session_shell")
    if not isinstance(shell, dict):
        return ["session_shell: manifest section missing"]
    if shell.get("activation") != "P5.S3":
        failures.append(
            "session_shell: activation must be 'P5.S3' "
            f"(got {shell.get('activation')!r})"
        )
    if shell.get("owner_group") != "entry":
        failures.append(
            "session_shell: owner_group must be 'entry' "
            f"(got {shell.get('owner_group')!r})"
        )
    if set(shell.get("allowed_files", ())) != set(SESSION_SHELL_ALLOWED_FILES):
        failures.append(
            "session_shell: allowed_files must be exactly "
            f"{sorted(SESSION_SHELL_ALLOWED_FILES)} "
            f"(got {sorted(shell.get('allowed_files', ()))})"
        )
    if set(shell.get("sources", ())) != set(SESSION_SHELL_SOURCES):
        failures.append(
            "session_shell: sources must be exactly "
            f"{sorted(SESSION_SHELL_SOURCES)} "
            f"(got {sorted(shell.get('sources', ()))})"
        )
    whitelist = list(shell.get("field_whitelist", ()))
    if (
        len(whitelist) != len(set(whitelist))
        or set(whitelist) != set(SESSION_SHELL_FIELD_ALLOWLIST)
    ):
        failures.append(
            "session_shell: field_whitelist must be exactly "
            f"{sorted(SESSION_SHELL_FIELD_ALLOWLIST)} (got {sorted(whitelist)})"
        )
    if shell.get("max_session_lines") != SESSION_SHELL_MAX_SESSION_LINES:
        failures.append(
            "session_shell: max_session_lines must be "
            f"{SESSION_SHELL_MAX_SESSION_LINES} "
            f"(got {shell.get('max_session_lines')!r})"
        )
    structs = shell.get("structs")
    if not isinstance(structs, dict):
        failures.append("session_shell: structs manifest mapping missing")
        return failures
    if set(structs) != set(SESSION_SHELL_STRUCTS):
        failures.append(
            "session_shell: structs must be exactly "
            f"{sorted(SESSION_SHELL_STRUCTS)} (got {sorted(structs)})"
        )
    for tag in sorted(SESSION_SHELL_STRUCTS):
        expected = SESSION_SHELL_STRUCTS[tag]
        spec = structs.get(tag)
        if not isinstance(spec, dict):
            failures.append(f"session_shell: manifest entry missing for struct {tag}")
            continue
        fields = list(spec.get("fields", ()))
        if (
            len(fields) != len(set(fields))
            or set(fields) != set(SESSION_SHELL_FIELD_ALLOWLIST)
        ):
            failures.append(
                f"session_shell: manifest fields for {tag} must match exactly "
                f"{sorted(SESSION_SHELL_FIELD_ALLOWLIST)} (got {sorted(fields)})"
            )
        if spec.get("typedef") != expected["typedef"]:
            failures.append(
                f"session_shell: {tag} typedef must be {expected['typedef']!r} "
                f"(got {spec.get('typedef')!r})"
            )
        if spec.get("header") != expected["header"]:
            failures.append(
                f"session_shell: {tag} header must be {expected['header']!r} "
                f"(got {spec.get('header')!r})"
            )
        if spec.get("owner_group") != expected["owner_group"]:
            failures.append(
                f"session_shell: {tag} owner_group must be {expected['owner_group']!r} "
                f"(got {spec.get('owner_group')!r})"
            )
    return failures


def _single_error_diag_manifest_failures(data: dict[str, Any]) -> list[str]:
    """Validate the single error/diag owner manifest section against the P5.S4 contract."""
    failures: list[str] = []
    section = data.get("single_error_diag_owner")
    if not isinstance(section, dict):
        return ["single_error_diag_owner: manifest section missing"]
    expected_exact = (
        ("activation", SINGLE_ERROR_DIAG_OWNER_ACTIVATION),
        ("rule", RULE_SINGLE_ERROR_DIAG_OWNER),
        ("owner_group", "exec_error"),
        ("last_error_owner_header", SINGLE_ERROR_DIAG_OWNER_ERROR_HEADER),
        ("last_error_owner_struct", SINGLE_ERROR_DIAG_OWNER_ERROR_STRUCT),
        ("last_error_declaration_count", SINGLE_ERROR_DIAG_OWNER_LAST_ERROR_COUNT),
        ("public_diag_type", SINGLE_ERROR_DIAG_OWNER_PUBLIC_DIAG_TYPE),
        ("internal_diag_type", SINGLE_ERROR_DIAG_OWNER_INTERNAL_DIAG_TYPE),
        ("runtime_owner_header", SINGLE_ERROR_DIAG_OWNER_RUNTIME_HEADER),
        ("conversion_helper_file", SINGLE_ERROR_DIAG_OWNER_CONVERSION_FILE),
        ("conversion_helper_count", SINGLE_ERROR_DIAG_OWNER_CONVERSION_HELPER_COUNT),
    )
    for key, expected in expected_exact:
        if section.get(key) != expected:
            failures.append(
                f"single_error_diag_owner: {key} must be {expected!r} "
                f"(got {section.get(key)!r})"
            )
    globs = tuple(section.get("scan_globs", ()))
    if globs != SINGLE_ERROR_DIAG_OWNER_SCAN_GLOBS:
        failures.append(
            "single_error_diag_owner: scan_globs must be "
            f"{list(SINGLE_ERROR_DIAG_OWNER_SCAN_GLOBS)!r} (got {list(globs)!r})"
        )
    fields = tuple(
        tuple(item) for item in section.get("runtime_diag_fields", ())
    )
    if fields != SINGLE_ERROR_DIAG_OWNER_RUNTIME_DIAG_FIELDS:
        failures.append(
            "single_error_diag_owner: runtime_diag_fields must be "
            f"{[list(x) for x in SINGLE_ERROR_DIAG_OWNER_RUNTIME_DIAG_FIELDS]!r} "
            f"(got {[list(x) for x in fields]!r})"
        )
    if data.get("call_chain_hop_baseline") != CALL_CHAIN_HOP_BASELINE:
        failures.append(
            "single_error_diag_owner: call_chain_hop_baseline must be "
            f"{CALL_CHAIN_HOP_BASELINE} (got {data.get('call_chain_hop_baseline')!r})"
        )
    return failures


def _session_shell_struct_completeness_failures(
    root: Path, data: dict[str, Any]
) -> list[str]:
    """Check the shell handle struct definitions match the manifest field whitelist exactly."""
    failures: list[str] = []
    shell = data.get("session_shell")
    if not isinstance(shell, dict):
        return failures
    structs = shell.get("structs", {})
    if not isinstance(structs, dict):
        return failures
    for tag in sorted(structs):
        spec = structs[tag]
        if not isinstance(spec, dict):
            continue
        fields = list(spec.get("fields", ()))
        field_set = set(fields)
        if len(fields) != len(field_set):
            failures.append(f"session_shell struct {tag}: duplicate manifest field entries")
        if field_set != set(SESSION_SHELL_FIELD_ALLOWLIST):
            failures.append(
                f"session_shell struct {tag}: manifest fields must match exactly "
                f"{sorted(SESSION_SHELL_FIELD_ALLOWLIST)} (got {sorted(field_set)})"
            )
        header = spec.get("header", "")
        path = root / header if header else None
        definition = None
        if path is not None and path.is_file():
            try:
                text = path.read_text(encoding="utf-8")
            except OSError:
                text = ""
            typedef = spec.get("typedef")
            for candidate in parse_c_struct_definitions(text):
                if candidate["tag"] == tag or (
                    not candidate["tag"] and candidate["typedef"] == typedef
                ):
                    definition = candidate
                    break
                if candidate["typedef"] == typedef:
                    definition = candidate
                    break
        if definition is None:
            failures.append(
                f"session_shell struct {tag}: definition not found in declared header "
                f"{header!r}"
            )
            continue
        actual = list(definition["fields"])
        actual_set = set(actual)
        extra = sorted(actual_set - field_set)
        missing = sorted(field_set - actual_set)
        if extra:
            failures.append(
                f"session_shell struct {tag}: added/extra field(s) not in manifest: {extra}"
            )
        if missing:
            failures.append(
                f"session_shell struct {tag}: manifest field(s) absent from definition: {missing}"
            )
    return failures


def _runtime_caller_allocated_manifest_failures(data: dict[str, Any]) -> list[str]:
    """Validate the P6.S2 runtime caller-allocated contract manifest section."""
    failures: list[str] = []
    section = data.get("runtime_caller_allocated")
    if not isinstance(section, dict):
        return ["runtime_caller_allocated: manifest section missing"]
    expected_exact = (
        ("activation", "P6.S2"),
        ("owner_group", "runtime"),
        ("header", RUNTIME_CALLER_ALLOCATED_HEADER),
        ("implementation", RUNTIME_CALLER_ALLOCATED_IMPL),
        ("shared_header", True),
    )
    for key, expected in expected_exact:
        if section.get(key) != expected:
            failures.append(
                f"runtime_caller_allocated: {key} must be {expected!r} "
                f"(got {section.get(key)!r})"
            )
    structs = tuple(section.get("complete_type_structs", ()))
    if structs != RUNTIME_CALLER_ALLOCATED_STRUCTS:
        failures.append(
            "runtime_caller_allocated: complete_type_structs must be "
            f"{list(RUNTIME_CALLER_ALLOCATED_STRUCTS)!r} (got {list(structs)!r})"
        )
    accessors = section.get("required_accessors")
    if not isinstance(accessors, dict):
        failures.append(
            "runtime_caller_allocated: required_accessors mapping missing"
        )
    else:
        if set(accessors) != set(RUNTIME_CALLER_ALLOCATED_REQUIRED_ACCESSORS):
            failures.append(
                "runtime_caller_allocated: required_accessors groups must be "
                f"{sorted(RUNTIME_CALLER_ALLOCATED_REQUIRED_ACCESSORS)} "
                f"(got {sorted(accessors)})"
            )
        for group in sorted(RUNTIME_CALLER_ALLOCATED_REQUIRED_ACCESSORS):
            expected = tuple(RUNTIME_CALLER_ALLOCATED_REQUIRED_ACCESSORS[group])
            actual = tuple(accessors.get(group, ()))
            if actual != expected:
                failures.append(
                    "runtime_caller_allocated: required_accessors "
                    f"{group} must be exactly {list(expected)!r} (got {list(actual)!r})"
                )
    private_structs = data.get("private_structs", {})
    for key in RUNTIME_CALLER_ALLOCATED_STRUCTS:
        spec = private_structs.get(key)
        if not isinstance(spec, dict):
            failures.append(
                f"runtime_caller_allocated: private_structs entry missing for {key}"
            )
            continue
        if spec.get("owner_group") != "runtime":
            failures.append(
                f"runtime_caller_allocated: {key} owner_group must be 'runtime' "
                f"(got {spec.get('owner_group')!r})"
            )
        if spec.get("header") != RUNTIME_CALLER_ALLOCATED_HEADER:
            failures.append(
                f"runtime_caller_allocated: {key} header must be "
                f"{RUNTIME_CALLER_ALLOCATED_HEADER!r} (got {spec.get('header')!r})"
            )
        readonly = list(spec.get("readonly_fields", ()))
        fields = list(spec.get("fields", ()))
        if not set(readonly).issubset(set(fields)):
            failures.append(
                f"runtime_caller_allocated: {key} readonly_fields not in fields"
            )
    shared = data.get("shared_headers", ())
    if "litenpu_runtime.h" not in shared:
        failures.append(
            "runtime_caller_allocated: litenpu_runtime.h must remain a shared header"
        )
    if "litenpu_runtime.h" in data.get("restricted_private_headers", {}):
        failures.append(
            "runtime_caller_allocated: litenpu_runtime.h must not be a restricted "
            "private header (complete caller-allocated types remain visible)"
        )
    return failures


def _runtime_probe_guard_manifest_failures(data: dict[str, Any]) -> list[str]:
    """Validate the P6.S3 runtime test-probe guard manifest section."""
    failures: list[str] = []
    section = data.get("runtime_probe_guard")
    if not isinstance(section, dict):
        return ["runtime_probe_guard: manifest section missing"]
    for key, expected in (
        ("activation", RUNTIME_PROBE_GUARD_ACTIVATION),
        ("rule", RULE_RUNTIME_PROBE_DIRECT_FIELD_ACCESS),
        ("owner_group", "runtime"),
    ):
        if section.get(key) != expected:
            failures.append(
                f"runtime_probe_guard: {key} must be {expected!r} "
                f"(got {section.get(key)!r})"
            )
    globs = tuple(section.get("scan_globs", ()))
    if globs != RUNTIME_PROBE_GUARD_SCAN_GLOBS:
        failures.append(
            "runtime_probe_guard: scan_globs must be "
            f"{list(RUNTIME_PROBE_GUARD_SCAN_GLOBS)!r} (got {list(globs)!r})"
        )
    exempt = section.get("exempt_files", ())
    if not isinstance(exempt, (frozenset, set, tuple, list)):
        exempt = ()
    exempt_set = {Path(p).as_posix() for p in exempt}
    if exempt_set != set(RUNTIME_PROBE_GUARD_EXEMPT_FILES):
        failures.append(
            "runtime_probe_guard: exempt_files must be exactly "
            f"{sorted(RUNTIME_PROBE_GUARD_EXEMPT_FILES)} "
            f"(got {sorted(exempt_set)})"
        )
    if RULE_RUNTIME_PROBE_DIRECT_FIELD_ACCESS not in OWNERSHIP_RULES:
        failures.append(
            "runtime_probe_guard: rule must be registered in OWNERSHIP_RULES"
        )
    if section.get("rule") not in RULE_NAMES:
        failures.append(
            "runtime_probe_guard: rule must be registered in RULE_NAMES"
        )
    return failures


def ownership_runtime_caller_allocated_contract_failures(
    repo_root: Path = REPO_ROOT,
    manifest: dict[str, Any] | None = None,
) -> list[str]:
    """Check the H1 runtime contract: complete types + narrow accessor declarations/defs.

    Informational helper for P6.S2 metrics and synthetic guard tests. Returns a
    deterministic list of contract failure strings (empty when the complete
    caller-allocated type definitions remain in `litenpu_runtime.h`, every
    required narrow accessor/mutator is declared there, and `litenpu_runtime.c`
    provides non-static definitions).
    """
    data = manifest or OWNERSHIP_MANIFEST
    root = Path(repo_root)
    failures = list(_runtime_caller_allocated_manifest_failures(data))
    header_path = root / RUNTIME_CALLER_ALLOCATED_HEADER
    impl_path = root / RUNTIME_CALLER_ALLOCATED_IMPL
    header_text = ""
    impl_text = ""
    if not header_path.is_file():
        failures.append(
            f"runtime_caller_allocated: missing header {RUNTIME_CALLER_ALLOCATED_HEADER}"
        )
    else:
        try:
            header_text = header_path.read_text(encoding="utf-8")
        except OSError:
            failures.append(
                f"runtime_caller_allocated: unreadable header {RUNTIME_CALLER_ALLOCATED_HEADER}"
            )
    if not impl_path.is_file():
        failures.append(
            f"runtime_caller_allocated: missing implementation {RUNTIME_CALLER_ALLOCATED_IMPL}"
        )
    else:
        try:
            impl_text = impl_path.read_text(encoding="utf-8")
        except OSError:
            failures.append(
                f"runtime_caller_allocated: unreadable implementation {RUNTIME_CALLER_ALLOCATED_IMPL}"
            )
    if header_text:
        for key in RUNTIME_CALLER_ALLOCATED_STRUCTS:
            spec = data.get("private_structs", {}).get(key, {})
            definition = _find_struct_definition_in_text(header_text, key, spec)
            if definition is None:
                failures.append(
                    "runtime_caller_allocated: complete type definition missing for "
                    f"{key} in {RUNTIME_CALLER_ALLOCATED_HEADER}"
                )
        stripped_header = _blank_c_preprocessor_lines(
            _strip_c_comments_and_strings(header_text)
        )
        for group in sorted(RUNTIME_CALLER_ALLOCATED_REQUIRED_ACCESSORS):
            for name in RUNTIME_CALLER_ALLOCATED_REQUIRED_ACCESSORS[group]:
                if not re.search(
                    r"\b" + re.escape(name) + r"\s*\([^;{}]*\)\s*;",
                    stripped_header,
                    flags=re.DOTALL,
                ):
                    failures.append(
                        "runtime_caller_allocated: accessor declaration missing: "
                        f"{name} (in {RUNTIME_CALLER_ALLOCATED_HEADER})"
                    )
    if impl_text:
        stripped_impl = _blank_c_preprocessor_lines(
            _strip_c_comments_and_strings(impl_text)
        )
        defs = {
            name: is_static
            for name, is_static, _line, _bstart, _bend in _c_function_definitions(
                stripped_impl
            )
        }
        for group in sorted(RUNTIME_CALLER_ALLOCATED_REQUIRED_ACCESSORS):
            for name in RUNTIME_CALLER_ALLOCATED_REQUIRED_ACCESSORS[group]:
                if name not in defs:
                    failures.append(
                        "runtime_caller_allocated: accessor definition missing: "
                        f"{name} (in {RUNTIME_CALLER_ALLOCATED_IMPL})"
                    )
                elif defs[name]:
                    failures.append(
                        "runtime_caller_allocated: accessor definition must be "
                        f"non-static: {name} (in {RUNTIME_CALLER_ALLOCATED_IMPL})"
                    )
    return sorted(set(failures))


def ownership_manifest_completeness_failures(
    repo_root: Path = REPO_ROOT,
    manifest: dict[str, Any] | None = None,
) -> list[str]:
    """Check every registered private struct's depth-1 fields are explicitly listed.

    Fails closed for missing headers/struct definitions, unregistered fields, or
    readonly fields not present in the declared field list. Also validates the
    session-shell handle structs (`litenpu_session`/`litenpu_context`) against the
    exact field whitelist manifest. Deterministic order.
    """
    data = manifest or OWNERSHIP_MANIFEST
    root = Path(repo_root)
    failures: list[str] = []
    for key in sorted(data.get("private_structs", {})):
        spec = data["private_structs"][key]
        fields = list(spec.get("fields", ()))
        readonly = list(spec.get("readonly_fields", ()))
        field_set = set(fields)
        if len(fields) != len(field_set):
            failures.append(f"{key}: duplicate field entries in manifest")
        readonly_set = set(readonly)
        if not readonly_set.issubset(field_set):
            failures.append(
                f"{key}: readonly_fields not in fields: {sorted(readonly_set - field_set)}"
            )
        header = spec.get("header")
        candidate_paths: list[Path] = []
        if header:
            candidate_paths.append(root / header)
        fallback = spec.get("source_fallback")
        if fallback:
            candidate_paths.append(root / fallback)
        definition = None
        used_path = None
        for path in candidate_paths:
            if path.is_file():
                try:
                    text = path.read_text(encoding="utf-8")
                except OSError:
                    continue
                definition = _find_struct_definition_in_text(text, key, spec)
                if definition is not None:
                    used_path = path
                    break
        if definition is None:
            failures.append(
                f"{key}: struct definition not found in declared header "
                f"{header!r}"
            )
            continue
        actual = list(definition["fields"])
        actual_set = set(actual)
        unregistered = sorted(actual_set - field_set)
        declared_missing = sorted(field_set - actual_set)
        if unregistered:
            failures.append(
                f"{key}: unregistered depth-1 field(s): {unregistered}"
            )
        if declared_missing:
            failures.append(
                f"{key}: manifest field(s) absent from definition "
                f"({Path(used_path).as_posix() if used_path else header}): {declared_missing}"
            )
    failures.extend(_session_shell_struct_completeness_failures(root, data))
    failures.extend(ownership_manifest_consistency_failures(
        repo_root=root, manifest=data
    ))
    failures.extend(ownership_runtime_caller_allocated_contract_failures(
        root, manifest=data
    ))
    return failures


def _kernel_graph_boundary_manifest_failures(data: dict[str, Any]) -> list[str]:
    """Validate the P7.S3 kernel batch/fence/graph-handle single-owner manifest section."""
    failures: list[str] = []
    section = data.get("kernel_graph_boundary")
    if not isinstance(section, dict):
        return ["kernel_graph_boundary: manifest section missing"]
    if section.get("activation") != P7S3_KERNEL_GRAPH_BOUNDARY_ACTIVATION:
        failures.append(
            "kernel_graph_boundary: activation must be "
            f"{P7S3_KERNEL_GRAPH_BOUNDARY_ACTIVATION!r}"
        )
    if section.get("owner_group") != "runner":
        failures.append("kernel_graph_boundary: owner_group must be 'runner'")
    expected_rules = {
        "prepared_graph_cross_layer_ptrs": RULE_PREPARED_GRAPH_CROSS_LAYER_PTR,
        "session_executor_direct_kops": RULE_SESSION_EXECUTOR_DIRECT_KOPS,
        "graph_handle_owner_violations": RULE_GRAPH_HANDLE_OWNER_VIOLATION,
    }
    if dict(section.get("rules", {})) != expected_rules:
        failures.append(
            "kernel_graph_boundary: rule mapping mismatch "
            f"(expected {expected_rules}, got {section.get('rules')!r})"
        )
    for rule in expected_rules.values():
        if rule not in OWNERSHIP_RULES:
            failures.append(f"kernel_graph_boundary: rule {rule} missing from OWNERSHIP_RULES")
        if rule not in RULE_NAMES:
            failures.append(f"kernel_graph_boundary: rule {rule} missing from RULE_NAMES")
    expected_sets = (
        ("prepared_graph_scan_groups", P7S3_PREPARED_GRAPH_SCAN_GROUPS),
        ("prepared_graph_scan_headers", P7S3_PREPARED_GRAPH_SCAN_HEADERS),
        ("prepared_graph_tokens", P7S3_PREPARED_GRAPH_TOKENS),
        ("kops_scan_files", P7S3_KOPS_SCAN_FILES),
        ("kops_forbidden_tokens", P7S3_KOPS_FORBIDDEN_TOKENS),
        ("graph_cache_owner_files", P7S3_GRAPH_CACHE_OWNER_FILES),
        ("graph_cache_tokens", P7S3_GRAPH_CACHE_TOKENS),
        ("graph_handle_field_files", P7S3_GRAPH_HANDLE_FIELD_FILES),
        ("scheduler_graph_handle_functions", P7S3_SCHED_GRAPH_HANDLE_FUNCTIONS),
        ("scheduler_graph_handle_call_files", P7S3_SCHED_GRAPH_HANDLE_CALL_FILES),
    )
    for key, expected in expected_sets:
        if tuple(section.get(key, ())) != tuple(expected):
            failures.append(
                f"kernel_graph_boundary: {key} drift from check_layers constants"
            )
    if section.get("graph_handle_field_token") != "kernel_graph_handle":
        failures.append(
            "kernel_graph_boundary: graph_handle_field_token must be 'kernel_graph_handle'"
        )
    if section.get("runner_graph_function_prefix") != P7S3_RUNNER_GRAPH_FUNCTION_PREFIX:
        failures.append(
            "kernel_graph_boundary: runner_graph_function_prefix drift"
        )
    return failures


def _validator_submodule_manifest_failures(
    data: dict[str, Any],
    *,
    repo_root: Path | None = None,
) -> list[str]:
    """Validate the P8.S4 validator submodule ownership manifest section."""
    failures: list[str] = []
    section = data.get("validator_submodule_ownership")
    if not isinstance(section, dict):
        return ["validator_submodule_ownership: manifest section missing"]
    if section.get("activation") != VALIDATOR_SUBMODULE_OWNERSHIP_ACTIVATION:
        failures.append(
            "validator_submodule_ownership: activation must be "
            f"{VALIDATOR_SUBMODULE_OWNERSHIP_ACTIVATION!r}"
        )
    rule = section.get("rule")
    if rule != RULE_VALIDATOR_SUBMODULE_OWNERSHIP:
        failures.append(
            "validator_submodule_ownership: rule must be "
            f"{RULE_VALIDATOR_SUBMODULE_OWNERSHIP!r} (got {rule!r})"
        )
    if rule not in OWNERSHIP_RULES or rule not in RULE_NAMES:
        failures.append(
            "validator_submodule_ownership: rule must be registered in "
            "OWNERSHIP_RULES and RULE_NAMES"
        )
    if RULE_VALIDATOR_SUBMODULE_OWNERSHIP not in OWNERSHIP_RULES:
        failures.append(
            "validator_submodule_ownership: RULE_VALIDATOR_SUBMODULE_OWNERSHIP "
            "missing from OWNERSHIP_RULES"
        )
    if RULE_VALIDATOR_SUBMODULE_OWNERSHIP not in RULE_NAMES:
        failures.append(
            "validator_submodule_ownership: RULE_VALIDATOR_SUBMODULE_OWNERSHIP "
            "missing from RULE_NAMES"
        )
    expected_groups = tuple(VALIDATOR_OWNER_GROUPS.values())
    if tuple(section.get("owner_groups", ())) != expected_groups:
        failures.append(
            "validator_submodule_ownership: owner_groups must be exactly "
            f"{list(expected_groups)!r} (got {section.get('owner_groups')!r})"
        )
    expected_files = tuple(VALIDATOR_OWNER_FILES)
    if tuple(section.get("owner_files", ())) != expected_files:
        failures.append(
            "validator_submodule_ownership: owner_files drift from "
            "VALIDATOR_OWNER_FILES"
        )
    submodules = section.get("submodules")
    if not isinstance(submodules, dict):
        failures.append(
            "validator_submodule_ownership: submodules mapping missing"
        )
    elif dict(submodules) != dict(VALIDATOR_OWNER_GROUPS):
        failures.append(
            "validator_submodule_ownership: submodules mapping must be exactly "
            "the five VALIDATOR_OWNER_GROUPS entries"
        )
    owner_groups = data.get("owner_groups", {})
    for rel, group in sorted(VALIDATOR_OWNER_GROUPS.items()):
        if owner_groups.get(group) != frozenset({rel}):
            failures.append(
                f"validator_submodule_ownership: owner group {group} must map "
                f"exactly to {rel}"
            )
    private_header = section.get("private_header")
    if private_header != VALIDATOR_PRIVATE_HEADER:
        failures.append(
            "validator_submodule_ownership: private_header must be "
            f"{VALIDATOR_PRIVATE_HEADER!r}"
        )
    restricted = data.get("restricted_private_headers", {}).get(
        "litenpu_plan_validator_internal.h"
    )
    if not isinstance(restricted, dict):
        failures.append(
            "validator_submodule_ownership: restricted private header entry missing"
        )
    else:
        if frozenset(restricted.get("allowed", ())) != frozenset(VALIDATOR_OWNER_FILES):
            failures.append(
                "validator_submodule_ownership: private header allowed set must be "
                "exactly the five validator owner .c files"
            )
        if restricted.get("activation") != VALIDATOR_SUBMODULE_OWNERSHIP_ACTIVATION:
            failures.append(
                "validator_submodule_ownership: private header activation must be "
                f"{VALIDATOR_SUBMODULE_OWNERSHIP_ACTIVATION!r}"
            )
        if not restricted.get("declaration_only"):
            failures.append(
                "validator_submodule_ownership: private header must be declaration-only"
            )
    narrow = tuple(section.get("narrow_api", ()))
    if narrow != tuple(VALIDATOR_NARROW_APIS):
        failures.append(
            "validator_submodule_ownership: narrow_api must be exactly "
            f"{list(VALIDATOR_NARROW_APIS)!r} (got {list(narrow)!r})"
        )
    if section.get("prefix") != VALIDATOR_OWNER_PREFIX:
        failures.append(
            "validator_submodule_ownership: prefix must be "
            f"{VALIDATOR_OWNER_PREFIX!r}"
        )
    if repo_root is not None:
        header_path = Path(repo_root) / VALIDATOR_PRIVATE_HEADER
        if header_path.is_file():
            try:
                actual_apis = _validator_declared_apis_from_text(
                    header_path.read_text(encoding="utf-8")
                )
            except (OSError, UnicodeDecodeError):
                actual_apis = set()
            expected_apis = set(narrow)
            if actual_apis != expected_apis:
                extra = sorted(actual_apis - expected_apis)
                missing = sorted(expected_apis - actual_apis)
                failures.append(
                    "validator_submodule_ownership: private header prototypes "
                    f"must match manifest narrow_api exactly (extra={extra}, "
                    f"missing={missing})"
                )
    return failures


def ownership_manifest_consistency_failures(
    repo_root: Path = REPO_ROOT,
    manifest: dict[str, Any] | None = None,
) -> list[str]:
    """Validate owner-group uniqueness, activation policy, validator map and source coverage."""
    data = manifest or OWNERSHIP_MANIFEST
    failures: list[str] = []
    failures.extend(_session_shell_manifest_failures(data))
    failures.extend(_single_error_diag_manifest_failures(data))
    failures.extend(_runtime_probe_guard_manifest_failures(data))
    failures.extend(_kernel_graph_boundary_manifest_failures(data))
    failures.extend(_validator_submodule_manifest_failures(data, repo_root=repo_root))
    file_owner: dict[str, str] = {}
    owner_groups = data.get("owner_groups", {})
    for group in sorted(owner_groups):
        for rel in sorted(owner_groups[group]):
            if rel in file_owner:
                failures.append(
                    f"file {rel} appears in multiple owner groups: "
                    f"{file_owner[rel]}, {group}"
                )
            else:
                file_owner[rel] = group
    activations = data.get("group_activation", OWNERSHIP_GROUP_ACTIVATION)
    for group in sorted(owner_groups):
        if group not in activations:
            failures.append(f"owner group {group} has no activation policy")
    expected_validator_map = {
        "driver/common/litenpu_plan_validator.c": "validator_main",
        "driver/common/litenpu_plan_validator_plan.c": "validator_plan",
        "driver/common/litenpu_plan_validator_reloc.c": "validator_reloc",
        "driver/common/litenpu_plan_validator_payload.c": "validator_payload",
        "driver/common/litenpu_plan_validator_hardening.c": "validator_hardening",
    }
    for rel, expected_group in sorted(expected_validator_map.items()):
        actual_group = _ownership_owner_group_from_manifest(data, rel)
        if actual_group != expected_group:
            failures.append(
                f"validator mapping mismatch for {rel}: expected "
                f"{expected_group}, got {actual_group}"
            )
        if activations.get(expected_group) != "P8.S4":
            failures.append(
                f"validator group {expected_group} must activate at P8.S4 "
                f"(got {activations.get(expected_group)!r})"
            )
    restricted = data.get("restricted_private_headers", {})
    for hdr in sorted(restricted):
        spec = restricted[hdr]
        for rel in sorted(spec.get("allowed", frozenset())):
            if not rel.endswith(".c"):
                failures.append(
                    f"restricted header {hdr} allowed entry is not an owner .c file: {rel}"
                )
            if rel not in file_owner:
                failures.append(
                    f"restricted header {hdr} allowed file has no owner group: {rel}"
                )
        for rel in sorted(spec.get("allowed_headers", frozenset())):
            if not rel.endswith(".h"):
                failures.append(
                    f"restricted header {hdr} allowed_headers entry is not a header: {rel}"
                )
            if rel == hdr:
                failures.append(
                    f"restricted header {hdr} allowed_headers must not include itself"
                )
    for key in sorted(data.get("private_structs", {})):
        spec = data["private_structs"][key]
        owner_group = spec.get("owner_group")
        if owner_group not in owner_groups:
            failures.append(
                f"private struct {key} has unknown owner_group {owner_group!r}"
            )
        spec_activation = spec.get("activation")
        if spec_activation is not None and spec_activation not in OWNERSHIP_STAGE_ORDER:
            failures.append(
                f"private struct {key} has unknown activation {spec_activation!r}"
            )
        enforce_groups = spec.get("enforce_file_groups")
        if enforce_groups is not None:
            unknown = sorted(set(enforce_groups) - set(owner_groups))
            if unknown:
                failures.append(
                    f"private struct {key} enforce_file_groups references unknown "
                    f"owner group(s): {unknown}"
                )
    failures.extend(ownership_kernel_shared_contract_failures(
        repo_root=repo_root, manifest=data
    ))
    root = Path(repo_root)
    driver_root = root / "driver"
    if driver_root.is_dir():
        for path in sorted(driver_root.rglob("*.c")):
            rel = path.relative_to(root).as_posix()
            if "/build/" in rel or "/_stage/" in rel:
                continue
            if _ownership_owner_group_from_manifest(data, rel) is None:
                failures.append(f"production driver C file has no owner group: {rel}")
    return failures


def _makefile_assignment_rhs(text: str, var_name: str) -> str | None:
    """Return the logical RHS of a simple `VAR := ...` Makefile assignment."""
    lines = text.splitlines()
    for idx, line in enumerate(lines):
        match = re.match(
            rf"^\s*{re.escape(var_name)}\s*(?::=|\?=|\+=)\s*(.*)$", line
        )
        if not match:
            continue
        parts = [match.group(1)]
        while parts[-1].rstrip().endswith("\\") and idx + 1 < len(lines):
            idx += 1
            parts.append(lines[idx])
        return " ".join(part.rstrip().rstrip("\\").strip() for part in parts).strip()
    return None


def ownership_kernel_shared_contract_failures(
    repo_root: Path = REPO_ROOT,
    manifest: dict[str, Any] | None = None,
) -> list[str]:
    """Validate explicit kernel-shared source/header allowlists (P7.S2)."""
    data = manifest or OWNERSHIP_MANIFEST
    root = Path(repo_root)
    section = data.get("kernel_shared")
    failures: list[str] = []
    if not isinstance(section, dict):
        return ["kernel_shared: manifest section missing"]
    if section.get("activation") != "P7.S2":
        failures.append(
            f"kernel_shared: activation must be 'P7.S2' (got {section.get('activation')!r})"
        )
    if tuple(section.get("owner_groups", ())) != ("kernel_core", "kernel_bus"):
        failures.append(
            "kernel_shared: owner_groups must be ('kernel_core', 'kernel_bus')"
        )
    expected_sources = frozenset(section.get("allowed_sources", ()))
    expected_headers = frozenset(section.get("allowed_common_headers", ()))
    expected_internal = frozenset(section.get("allowed_internal_headers", ()))
    expected_direct = frozenset(section.get("allowed_direct_headers", ()))
    expected_bus_direct = frozenset(section.get("allowed_bus_direct_headers", ()))
    if expected_sources != KERNEL_SHARED_ALLOWED_SOURCES:
        failures.append("kernel_shared: allowed_sources drift from check_layers constants")
    if expected_headers != KERNEL_SHARED_ALLOWED_COMMON_HEADERS:
        failures.append(
            "kernel_shared: allowed_common_headers drift from check_layers constants"
        )
    if expected_internal != KERNEL_SHARED_ALLOWED_INTERNAL_HEADERS:
        failures.append(
            "kernel_shared: allowed_internal_headers drift from check_layers constants"
        )
    if expected_direct != KERNEL_SHARED_ALLOWED_DIRECT_HEADERS:
        failures.append(
            "kernel_shared: allowed_direct_headers drift from check_layers constants"
        )
    if expected_bus_direct != KERNEL_SHARED_ALLOWED_BUS_DIRECT_HEADERS:
        failures.append(
            "kernel_shared: allowed_bus_direct_headers drift from check_layers constants"
        )
    sources_mk = root / "driver" / "sources.mk"
    if not sources_mk.is_file():
        failures.append("kernel_shared: missing driver/sources.mk")
        return failures
    text = sources_mk.read_text(encoding="utf-8")
    for var, expected, suffix, subdir in (
        (
            str(section.get("source_list_var", "LITENPU_DRIVER_KERNEL_SHARED_SRCS")),
            expected_sources,
            ".c",
            "common",
        ),
        (
            str(section.get("header_list_var", "LITENPU_DRIVER_KERNEL_SHARED_HDRS")),
            expected_headers,
            ".h",
            "common",
        ),
        (
            str(section.get(
                "internal_header_list_var",
                "LITENPU_DRIVER_KERNEL_SHARED_INTERNAL_HDRS",
            )),
            expected_internal,
            ".h",
            "include/internal",
        ),
    ):
        rhs = _makefile_assignment_rhs(text, var)
        if rhs is None:
            failures.append(f"kernel_shared: {var} missing from driver/sources.mk")
            continue
        if not rhs:
            failures.append(f"kernel_shared: {var} is empty")
            continue
        expanded_tokens = [t for t in rhs.split() if t]
        bad = [
            tok for tok in expanded_tokens
            if re.search(r"\$\((?!LITENPU_DRIVER_DIR\))", tok)
            or "wildcard" in tok or "*" in tok
        ]
        if bad:
            failures.append(
                f"kernel_shared: {var} must be an explicit list, got {bad}"
            )
            continue
        tokens = rhs.split()
        names: list[str] = []
        bad_tokens: list[str] = []
        for tok in tokens:
            m = re.match(
                r"^\$\(LITENPU_DRIVER_DIR\)/" + re.escape(subdir)
                + r"/([A-Za-z0-9_]+\.(?:c|h))$",
                tok,
            )
            if not m or not m.group(1).endswith(suffix):
                bad_tokens.append(tok)
                continue
            names.append(m.group(1))
        if bad_tokens:
            failures.append(
                f"kernel_shared: {var} has non-explicit or wrong-suffix token(s): "
                f"{bad_tokens}"
            )
            continue
        if len(names) != len(set(names)):
            failures.append(f"kernel_shared: {var} contains duplicate entries")
        actual = frozenset(names)
        if actual != expected:
            failures.append(
                f"kernel_shared: {var} mismatch: expected {sorted(expected)}, "
                f"got {sorted(actual)}"
            )
        for name in sorted(actual):
            candidate = root / "driver" / subdir / name
            if not candidate.is_file():
                failures.append(
                    f"kernel_shared: {var} references missing driver/{subdir}/{name}"
                )
    for header in sorted(expected_direct | expected_bus_direct):
        normalized = _norm_include(header)
        if normalized.startswith("uapi/"):
            candidate = root / "driver" / "kernel" / "include" / normalized
        elif normalized == "npu_drv.h":
            candidate = root / "driver" / "kernel" / "core" / normalized
        else:
            candidate = root / "driver" / "include" / "internal" / normalized
            if not candidate.is_file():
                candidate = root / "driver" / "common" / normalized
        # Synthetics/minimal repos may omit headers; only real repo roots with a
        # driver tree are checked for existence of non-constant repo files.
        if (root / "driver" / "include" / "internal").is_dir() and not candidate.is_file():
            failures.append(
                f"kernel_shared: allowed direct header {header!r} not found"
            )
    return failures


@dataclass(frozen=True)
class OwnershipFieldAccess:
    path: str
    line: int
    symbol: str
    struct: str
    field: str
    owner_group: str
    file_group: str | None


_C_TOKEN_RE = re.compile(
    r"(?P<ws>\s+)"
    r"|(?P<ident>[A-Za-z_][A-Za-z0-9_]*)"
    r"|(?P<num>0[xX][0-9A-Fa-f]+[uUlL]*|[0-9]+(?:\.[0-9]+)?[A-Za-z0-9_]*)"
    r"|(?P<op>->|\+\+|--|&&|\|\||==|!=|<=|>=|<<|>>|\+=|-=|\*=|/=|%=|&=|\|=|\^=|"
    r"\.\.\.|[{}()\[\],;.*&=\-+<>?:/!~%^|])"
)


def _c_tokenize_ownership(text: str) -> list[tuple[str, str, int, int]]:
    """Tokenize C source into `(kind, value, offset, line)` tuples.

    Never truncates on an unmatched character: unsupported bytes (for example a
    stray backslash from a line continuation outside a preprocessor directive)
    are skipped while preserving line accounting and original offsets.
    """
    tokens: list[tuple[str, str, int, int]] = []
    line = 1
    pos = 0
    n = len(text)
    while pos < n:
        m = _C_TOKEN_RE.match(text, pos)
        if m is None:
            ch = text[pos]
            if ch == "\\" and pos + 1 < n and text[pos + 1] == "\n":
                line += 1
                pos += 2
                continue
            if ch == "\\" and pos + 2 < n and text[pos + 1] == "\r" and text[pos + 2] == "\n":
                line += 1
                pos += 3
                continue
            if ch == "\n":
                line += 1
            pos += 1
            continue
        kind = m.lastgroup or "op"
        value = m.group(0)
        pos = m.end()
        if kind == "ws":
            line += value.count("\n")
            continue
        tokens.append((kind, value, m.start(), line))
        line += value.count("\n")
    return tokens


def _c_matching_paren(tokens: list[tuple[str, str, int, int]], open_idx: int) -> int | None:
    if open_idx < 0 or open_idx >= len(tokens) or tokens[open_idx][1] != "(":
        return None
    depth = 0
    for i in range(open_idx, len(tokens)):
        if tokens[i][1] == "(":
            depth += 1
        elif tokens[i][1] == ")":
            depth -= 1
            if depth == 0:
                return i
    return None


def _c_matching_bracket(tokens: list[tuple[str, str, int, int]], open_idx: int) -> int | None:
    if open_idx < 0 or open_idx >= len(tokens) or tokens[open_idx][1] not in ("{", "("):
        return None
    opening = tokens[open_idx][1]
    closing = "}" if opening == "{" else ")"
    depth = 0
    for i in range(open_idx, len(tokens)):
        if tokens[i][1] == opening:
            depth += 1
        elif tokens[i][1] == closing:
            depth -= 1
            if depth == 0:
                return i
    return None


def _ownership_decl_type_and_declarator(
    tokens: list[tuple[str, str, int, int]],
    start: int,
    type_index: dict[str, str],
) -> tuple[str, int, str, int] | None:
    """Parse `[qualifiers] Type *... name` at `start`.

    Returns `(canonical_type, stars, name, next_index)` (next_index after name/array suffix).
    Unknown types return None (never guessed).
    """
    resolved = _resolve_ownership_type_tokens(tokens, start, type_index)
    if resolved is None:
        return None
    canonical, i = resolved
    n = len(tokens)
    stars = 0
    while i < n:
        val = tokens[i][1]
        if val == "*":
            stars += 1
            i += 1
        elif val in ("const", "volatile", "restrict", "__restrict"):
            i += 1
        else:
            break
    if i >= n:
        return None
    if tokens[i][1] == "(" and i + 3 < n and tokens[i + 1][1] == "*" and tokens[i + 2][0] == "ident" and tokens[i + 3][1] == ")":
        name = tokens[i + 2][1]
        return canonical, stars + 1, name, i + 4
    if tokens[i][0] != "ident":
        return None
    if tokens[i][1] in _C_FN_KEYWORDS:
        return None
    name = tokens[i][1]
    i += 1
    while i < n and tokens[i][1] in ("[", "]"):
        if tokens[i][1] == "[":
            depth = 0
            j = i
            while j < n:
                if tokens[j][1] == "[":
                    depth += 1
                elif tokens[j][1] == "]":
                    depth -= 1
                    if depth == 0:
                        break
                j += 1
            i = min(n, j + 1)
        else:
            i += 1
    return canonical, stars, name, i


def _ownership_tokens_match_cast(
    tokens: list[tuple[str, str, int, int]],
    start: int,
    end: int,
    type_index: dict[str, str],
) -> str | None:
    """Return canonical type if tokens[start:end] are only a cast type with `*`s."""
    if start >= end:
        return None
    resolved = _resolve_ownership_type_tokens(tokens, start, type_index)
    if resolved is None:
        return None
    canonical, i = resolved
    saw_star = False
    while i < end:
        val = tokens[i][1]
        if val == "*":
            saw_star = True
            i += 1
        elif val in ("const", "volatile", "restrict", "__restrict"):
            i += 1
        else:
            return None
    if not saw_star:
        return None
    return canonical


def _ownership_skip_subscripts(
    tokens: list[tuple[str, str, int, int]],
    start: int,
    end: int,
) -> int:
    """Skip balanced `[...]` subscript groups starting at `start` (bounded by `end`)."""
    i = start
    while i < end and tokens[i][1] == "[":
        depth = 0
        j = i
        while j < end:
            if tokens[j][1] == "[":
                depth += 1
            elif tokens[j][1] == "]":
                depth -= 1
                if depth == 0:
                    break
            j += 1
        if j >= end or tokens[j][1] != "]":
            break
        i = j + 1
    return i


def _ownership_infer_expr_type(
    tokens: list[tuple[str, str, int, int]],
    start: int,
    end: int,
    lookup,
    type_index: dict[str, str],
    pointer_edges: dict[str, dict[str, str]],
    depth: int = 0,
    function_returns: dict[str, str] | None = None,
) -> str | None:
    """Infer a manifest private-struct type from a simple C RHS expression."""
    if depth > 6 or start >= end:
        return None
    fn_returns = function_returns or {}
    # Strip outer balanced parentheses when they wrap the full expression.
    while start < end and tokens[start][1] == "(":
        close = _c_matching_paren(tokens, start)
        if close != end - 1:
            break
        start += 1
        end -= 1
    if start >= end:
        return None
    # Unary address/reference/deref.
    if tokens[start][1] == "&":
        return _ownership_infer_expr_type(
            tokens, start + 1, end, lookup, type_index, pointer_edges, depth + 1, fn_returns
        )
    if tokens[start][1] == "*":
        return _ownership_infer_expr_type(
            tokens, start + 1, end, lookup, type_index, pointer_edges, depth + 1, fn_returns
        )
    # Cast expression `(T *)expr`.
    if tokens[start][1] == "(":
        close = _c_matching_paren(tokens, start)
        if close is not None and close < end:
            cast_type = _ownership_tokens_match_cast(tokens, start + 1, close, type_index)
            if cast_type is not None:
                if close == end - 1:
                    return cast_type
                return cast_type
            inner = _ownership_infer_expr_type(
                tokens, start + 1, close, lookup, type_index, pointer_edges, depth + 1, fn_returns
            )
            if inner is not None and close == end - 1:
                return inner
    if tokens[start][0] == "ident":
        current: str | None
        if start + 1 < end and tokens[start + 1][1] == "(":
            close = _c_matching_paren(tokens, start + 1)
            if close is None:
                return None
            current = fn_returns.get(tokens[start][1])
            if current is None:
                return None
            i = close + 1
        else:
            current = lookup(start)
            if current is None:
                return None
            i = start + 1
        i = _ownership_skip_subscripts(tokens, i, end)
        while i + 1 < end and tokens[i][1] in ("->", ".") and tokens[i + 1][0] == "ident":
            field = tokens[i + 1][1]
            nxt = pointer_edges.get(current, {}).get(field)
            if nxt is None:
                return None
            current = nxt
            i += 2
        if i == end:
            return current
        return None
    return None


def _ownership_global_bindings(
    tokens: list[tuple[str, str, int, int]],
    type_index: dict[str, str],
) -> dict[str, str]:
    """Collect file-scope typed declarations for use as fallback bindings in functions."""
    bindings: dict[str, str] = {}
    n = len(tokens)
    i = 0
    while i < n:
        prev = tokens[i - 1][1] if i > 0 else None
        if prev in (None, ";", "{", "}") and tokens[i][1] not in _C_FN_KEYWORDS:
            parsed = _ownership_decl_type_and_declarator(tokens, i, type_index)
            if parsed is not None:
                canonical, _stars, name, next_idx = parsed
                if next_idx >= n or tokens[next_idx][1] != "(":
                    bindings[name] = canonical
                    j = next_idx
                    while j < n and tokens[j][1] == ",":
                        k = j + 1
                        while k < n and tokens[k][1] in ("*", "const", "volatile", "restrict"):
                            k += 1
                        if k < n and tokens[k][0] == "ident":
                            bindings[tokens[k][1]] = canonical
                            k += 1
                        j = k
                        while j < n and tokens[j][1] not in (",", ";"):
                            j += 1
        i += 1
    return bindings


def _ownership_scan_region(
    tokens: list[tuple[str, str, int, int]],
    *,
    rel_path: str,
    type_index: dict[str, str],
    manifest: dict[str, Any],
    initial_bindings: dict[int, dict[str, str]] | None = None,
    param_bindings: dict[str, str] | None = None,
    global_bindings: dict[str, str] | None = None,
    function_return_types: dict[str, str] | None = None,
) -> list[OwnershipFieldAccess]:
    """Bind declaration/alias/cast types and collect non-owner private field accesses."""
    if not tokens:
        return []
    n = len(tokens)
    pointer_edges = manifest.get("pointer_edges", {})
    function_returns = (
        function_return_types
        if function_return_types is not None
        else manifest.get("function_return_types", {})
    )
    file_group = ownership_owner_group(rel_path)
    # Build block scopes and `scope_at` map.
    scope_parent: list[int] = [0]
    scope_bounds: list[list[int]] = [[0, n]]
    scope_at: list[int] = [0] * n
    stack = [0]
    for idx, tok in enumerate(tokens):
        if tok[1] == "}":
            if len(stack) > 1:
                closed = stack.pop()
                scope_bounds[closed][1] = idx
        scope_at[idx] = stack[-1]
        if tok[1] == "{":
            new_id = len(scope_parent)
            scope_parent.append(stack[-1])
            scope_bounds.append([idx, n])
            stack.append(new_id)
        scope_at[idx] = stack[-1]
    scopes: dict[int, dict[str, str]] = {sid: {} for sid in range(len(scope_parent))}
    if global_bindings:
        scopes[0].update(global_bindings)
    if param_bindings:
        scopes[0].update(param_bindings)
    if initial_bindings:
        for sid, bindings in initial_bindings.items():
            if sid in scopes:
                scopes[sid].update(bindings)

    def lookup_at(idx: int, name: str) -> str | None:
        sid = scope_at[idx] if 0 <= idx < n else 0
        while True:
            val = scopes.get(sid, {}).get(name)
            if val is not None:
                return val
            if sid == 0:
                return None
            sid = scope_parent[sid]

    def bind_at(idx: int, name: str, type_key: str) -> None:
        sid = scope_at[idx] if 0 <= idx < n else 0
        scopes.setdefault(sid, {})[name] = type_key

    alias_pending: list[tuple[int, int, str, int, int]] = []  # (scope_idx, token_idx, name, rhs_start, rhs_end)
    assignment_pending: list[tuple[int, str, int, int]] = []  # (token_idx, name, rhs_start, rhs_end)

    # Pass 1: direct typed declarations and collect initializer / assignment RHS.
    i = 0
    while i < n:
        tok = tokens[i]
        # Statement/declaration boundary check: don't parse expressions as declarations.
        prev = tokens[i - 1][1] if i > 0 else None
        boundary_ok = prev in (None, ";", "{", "}", "(", ",", ":")
        if boundary_ok and tok[1] not in ("return", "if", "for", "while", "switch", "case", "else", "do", "sizeof"):
            parsed = _ownership_decl_type_and_declarator(tokens, i, type_index)
            if parsed is not None:
                canonical, _stars, name, next_idx = parsed
                if next_idx < n and tokens[next_idx][1] == "(":
                    # Function-return declaration/prototype; not a variable binding.
                    i += 1
                    continue
                bind_at(i, name, canonical)
                if next_idx < n and tokens[next_idx][1] == "=":
                    rhs_start = next_idx + 1
                    rhs_end = _ownership_statement_end(tokens, rhs_start)
                    # Stop at top-level comma for multiple declarators.
                    comma = _ownership_top_level_comma(tokens, rhs_start, rhs_end)
                    if comma is not None:
                        rhs_end = comma
                    alias_pending.append((i, i, name, rhs_start, rhs_end))
                    i = next_idx + 1
                    continue
                # Multi-declarator continuation `T *a, *b;`
                j = next_idx
                while j < n and tokens[j][1] == ",":
                    k = j + 1
                    while k < n and tokens[k][1] in ("*", "const", "volatile", "restrict"):
                        k += 1
                    if k < n and tokens[k][0] == "ident" and tokens[k][1] not in _C_FN_KEYWORDS:
                        extra_name = tokens[k][1]
                        bind_at(k, extra_name, canonical)
                        k += 1
                        if k < n and tokens[k][1] == "=":
                            rhs_start = k + 1
                            rhs_end = _ownership_statement_end(tokens, rhs_start)
                            comma = _ownership_top_level_comma(tokens, rhs_start, rhs_end)
                            if comma is not None:
                                rhs_end = comma
                            alias_pending.append((k, k, extra_name, rhs_start, rhs_end))
                            k = rhs_end
                        j = k
                        while j < n and tokens[j][1] != "," and tokens[j][1] != ";":
                            j += 1
                    else:
                        break
                i += 1
                continue
        # Existing-variable assignment `lhs = rhs` (aliases/casts).
        if tok[0] == "ident" and i + 1 < n and tokens[i + 1][1] == "=":
            prev_ok = i == 0 or tokens[i - 1][1] in (";", "{", "}", "(", ",", ")")
            if prev_ok:
                rhs_start = i + 2
                rhs_end = _ownership_statement_end(tokens, rhs_start)
                assignment_pending.append((i, tok[1], rhs_start, rhs_end))
        i += 1

    # Resolve aliases and assignments (iterate to a fixed point; bounded).
    for _ in range(4):
        changed = False
        for _scope_idx, token_idx, name, rhs_start, rhs_end in alias_pending:
            inferred = _ownership_infer_expr_type(
                tokens, rhs_start, rhs_end,
                lambda idx, _ti=token_idx: lookup_at(idx, tokens[idx][1]) if tokens[idx][0] == "ident" else None,
                type_index, pointer_edges, function_returns=function_returns,
            )
            if inferred is not None and lookup_at(token_idx, name) != inferred:
                bind_at(token_idx, name, inferred)
                changed = True
        for token_idx, name, rhs_start, rhs_end in assignment_pending:
            inferred = _ownership_infer_expr_type(
                tokens, rhs_start, rhs_end,
                lambda idx, _ti=token_idx: lookup_at(idx, tokens[idx][1]) if tokens[idx][0] == "ident" else None,
                type_index, pointer_edges, function_returns=function_returns,
            )
            if inferred is not None and lookup_at(token_idx, name) != inferred:
                # Only bind explicit casts/aliases; never guess an unknown declaration type.
                if lookup_at(token_idx, name) is not None or tokens[rhs_start][1] == "(":
                    bind_at(token_idx, name, inferred)
                    changed = True
        if not changed:
            break

    # Pass 2: scan member access chains with resolved base types.
    accesses: dict[tuple[int, str, str, str], OwnershipFieldAccess] = {}
    i = 0
    while i < n:
        base_type: str | None = None
        next_idx = i
        tok = tokens[i]
        if tok[0] == "ident":
            base_type = lookup_at(i, tok[1])
            next_idx = i + 1
            if next_idx < n and tokens[next_idx][1] == "(":
                close = _c_matching_paren(tokens, next_idx)
                if close is not None:
                    base_type = function_returns.get(tok[1])
                    next_idx = close + 1
                else:
                    base_type = None
        elif tok[1] == "(":
            prev_tok = tokens[i - 1] if i > 0 else None
            is_call_paren = (
                prev_tok is not None
                and prev_tok[0] == "ident"
                and prev_tok[1] not in (
                    "return", "if", "while", "for", "switch",
                    "sizeof", "case", "do", "else",
                )
            )
            close = None if is_call_paren else _c_matching_paren(tokens, i)
            if close is not None:
                inner_type = _ownership_infer_expr_type(
                    tokens, i + 1, close,
                    lambda idx: lookup_at(idx, tokens[idx][1]) if tokens[idx][0] == "ident" else None,
                    type_index, pointer_edges, function_returns=function_returns,
                )
                if inner_type is not None:
                    base_type = inner_type
                    next_idx = close + 1
        if base_type is not None:
            next_idx = _ownership_skip_subscripts(tokens, next_idx, n)
        if base_type is not None and next_idx < n and tokens[next_idx][1] in ("->", "."):
            cur_type = base_type
            k = next_idx
            while k + 1 < n and tokens[k][1] in ("->", ".") and tokens[k + 1][0] == "ident":
                field = tokens[k + 1][1]
                field_line = tokens[k + 1][3]
                spec = manifest.get("private_structs", {}).get(cur_type)
                if spec is not None and field in spec.get("fields", ()):
                    owner_group = spec.get("owner_group", "unknown")
                    enforce_groups = spec.get("enforce_file_groups")
                    in_enforced_group = (
                        enforce_groups is None or file_group in enforce_groups
                    )
                    if file_group != owner_group and in_enforced_group:
                        key = (field_line, field, cur_type, field)
                        if key not in accesses:
                            accesses[key] = OwnershipFieldAccess(
                                path=Path(rel_path).as_posix(),
                                line=field_line,
                                symbol=field,
                                struct=cur_type,
                                field=field,
                                owner_group=owner_group,
                                file_group=file_group,
                            )
                k += 2
                nxt = pointer_edges.get(cur_type, {}).get(field)
                if nxt is None:
                    break
                cur_type = nxt
            i = max(i + 1, k) if k > next_idx else i + 1
            continue
        i += 1
    return sorted(accesses.values(), key=lambda a: (a.path, a.line, a.struct, a.field, a.symbol))


def _ownership_statement_end(tokens: list[tuple[str, str, int, int]], start: int) -> int:
    paren = bracket = brace = 0
    i = start
    while i < len(tokens):
        val = tokens[i][1]
        if val == "(":
            paren += 1
        elif val == ")":
            if paren == 0:
                return i
            paren -= 1
        elif val == "[":
            bracket += 1
        elif val == "]":
            bracket = max(0, bracket - 1)
        elif val == "{":
            brace += 1
        elif val == "}":
            if brace == 0:
                return i
            brace -= 1
        elif val == ";" and paren == 0 and bracket == 0 and brace == 0:
            return i
        i += 1
    return len(tokens)


def _ownership_top_level_comma(
    tokens: list[tuple[str, str, int, int]], start: int, end: int
) -> int | None:
    paren = bracket = brace = 0
    for i in range(start, min(end, len(tokens))):
        val = tokens[i][1]
        if val == "(":
            paren += 1
        elif val == ")":
            paren -= 1
        elif val == "[":
            bracket += 1
        elif val == "]":
            bracket -= 1
        elif val == "{":
            brace += 1
        elif val == "}":
            brace -= 1
        elif val == "," and paren == 0 and bracket == 0 and brace == 0:
            return i
    return None


def _ownership_extend_type_index_with_typedef_aliases(
    tokens: list[tuple[str, str, int, int]],
    type_index: dict[str, str],
) -> dict[str, str]:
    """Add file-local `typedef <private_type> <alias>;` spellings to a type index."""
    extended = dict(type_index)
    n = len(tokens)
    for _ in range(4):
        changed = False
        for i, tok in enumerate(tokens):
            if tok[1] != "typedef":
                continue
            prev = tokens[i - 1][1] if i > 0 else None
            if prev not in (None, ";", "{", "}"):
                continue
            resolved = _resolve_ownership_type_tokens(tokens, i + 1, extended)
            if resolved is None:
                continue
            canonical, j = resolved
            while j < n and tokens[j][1] in (
                "*", "const", "volatile", "restrict", "__restrict"
            ):
                j += 1
            if j >= n or tokens[j][0] != "ident" or tokens[j][1] in _C_FN_KEYWORDS:
                continue
            alias = tokens[j][1]
            if alias not in extended:
                extended[alias] = canonical
                changed = True
        if not changed:
            break
    return extended


def _ownership_local_function_return_types(
    tokens: list[tuple[str, str, int, int]],
    type_index: dict[str, str],
    manifest: dict[str, Any],
) -> dict[str, str]:
    """Combine manifest accessor return types with local function declarations/definitions."""
    returns = dict(manifest.get("function_return_types", {}))
    n = len(tokens)
    for i, tok in enumerate(tokens):
        prev = tokens[i - 1][1] if i > 0 else None
        if prev not in (None, ";", "{", "}"):
            continue
        if tok[1] in _C_FN_KEYWORDS:
            continue
        parsed = _ownership_decl_type_and_declarator(tokens, i, type_index)
        if parsed is None:
            continue
        canonical, _stars, name, next_idx = parsed
        if (
            next_idx < n
            and tokens[next_idx][1] == "("
            and tokens[next_idx - 1][1] == name
        ):
            returns.setdefault(name, canonical)
    return returns


def _collect_ownership_private_field_accesses_in_text(
    rel_path: str,
    text: str,
    data: dict[str, Any],
) -> list[OwnershipFieldAccess]:
    """Type-bind `text` and collect non-owner private-struct field accesses."""
    type_index = ownership_struct_index(data)
    if not type_index:
        return []
    stripped = _strip_c_comments_and_strings(text)
    blanked = _blank_c_preprocessor_lines(stripped)
    all_tokens = _c_tokenize_ownership(blanked)
    type_index = _ownership_extend_type_index_with_typedef_aliases(
        all_tokens, type_index
    )
    function_returns = _ownership_local_function_return_types(
        all_tokens, type_index, data
    )
    token_offsets = [tok[2] for tok in all_tokens]
    defs = _c_function_definitions(blanked)
    prepared: list[tuple[list[tuple[str, str, int, int]], dict[str, str]]] = []
    covered_token_ranges: list[tuple[int, int]] = []
    for _fname, _is_static, _line, body_start, body_end in defs:
        b_lo = bisect.bisect_left(token_offsets, body_start)
        b_hi = bisect.bisect_left(token_offsets, body_end)
        body_tokens = all_tokens[b_lo:b_hi]
        params: dict[str, str] = {}
        header_start_idx = b_lo
        if b_lo >= 2 and b_lo - 2 >= 0 and all_tokens[b_lo - 2][1] == ")":
            j = b_lo - 2
            depth = 0
            popen = None
            for k in range(j, -1, -1):
                val = all_tokens[k][1]
                if val == ")":
                    depth += 1
                elif val == "(":
                    depth -= 1
                    if depth == 0:
                        popen = k
                        break
            if popen is not None:
                h = popen + 1
                while h < j:
                    parsed = _ownership_decl_type_and_declarator(all_tokens, h, type_index)
                    if parsed is not None:
                        canonical, _stars, pname, next_p = parsed
                        params[pname] = canonical
                        h = next_p
                    else:
                        h += 1
                    while h < j and all_tokens[h][1] != ",":
                        h += 1
                    h += 1
                k = popen - 1
                while k >= 0 and all_tokens[k][1] not in (";", "}", "{"):
                    k -= 1
                header_start_idx = k + 1
        covered_token_ranges.append((header_start_idx, b_hi))
        prepared.append((body_tokens, params))
    covered_token_ranges.sort()
    global_scope_tokens: list[tuple[str, str, int, int]] = []
    ri = 0
    for idx, tok in enumerate(all_tokens):
        while ri < len(covered_token_ranges) and idx >= covered_token_ranges[ri][1]:
            ri += 1
        if ri < len(covered_token_ranges) and covered_token_ranges[ri][0] <= idx < covered_token_ranges[ri][1]:
            continue
        global_scope_tokens.append(tok)
    global_bindings = _ownership_global_bindings(global_scope_tokens, type_index)
    accesses: list[OwnershipFieldAccess] = []
    for body_tokens, params in prepared:
        accesses.extend(_ownership_scan_region(
            body_tokens,
            rel_path=rel_path,
            type_index=type_index,
            manifest=data,
            param_bindings=params,
            global_bindings=global_bindings,
            function_return_types=function_returns,
        ))
    if global_scope_tokens:
        accesses.extend(_ownership_scan_region(
            global_scope_tokens,
            rel_path=rel_path,
            type_index=type_index,
            manifest=data,
            function_return_types=function_returns,
        ))
    unique = {
        (a.path, a.line, a.struct, a.field, a.symbol, a.owner_group, a.file_group): a
        for a in accesses
    }
    return [unique[k] for k in sorted(unique)]


def collect_ownership_private_field_accesses(
    rel_path: str,
    text: str,
    *,
    manifest: dict[str, Any] | None = None,
) -> list[OwnershipFieldAccess]:
    """Collect every non-owner private-struct field access in a production C/H file."""
    if not is_ownership_field_scan_target(rel_path):
        return []
    data = manifest or OWNERSHIP_MANIFEST
    return _collect_ownership_private_field_accesses_in_text(rel_path, text, data)


def ownership_private_field_access_activation(
    access: OwnershipFieldAccess,
    *,
    manifest: dict[str, Any] | None = None,
) -> str | None:
    """Return the effective activation stage for a private-field access.

    A manifest private_struct entry may override its owner-group activation via an
    explicit `activation` key (used by P7.S2 kernel-restricted session/context
    handle fields, which belong to `entry` for ownership but activate the kernel
    boundary at P7.S2).
    """
    data = manifest or OWNERSHIP_MANIFEST
    spec = data.get("private_structs", {}).get(access.struct, {})
    activation = spec.get("activation")
    if activation:
        return str(activation)
    activations = data.get("group_activation", OWNERSHIP_GROUP_ACTIVATION)
    return activations.get(access.owner_group)


def scan_ownership_private_field_access(
    rel_path: str,
    text: str,
    *,
    manifest: dict[str, Any] | None = None,
    active_stage: str | None = None,
) -> list[Violation]:
    """Return private-field-access violations for non-owner production files.

    When `active_stage` is provided, only structs whose effective manifest
    activation (per-struct override or owner group) has activated at that stage
    are reported as violations (earlier accesses remain informational
    `pending_legacy` in `tools/ownership_metrics.py`). The default `None` reports
    every manifest private struct non-owner access; the repo-wide
    `check_layers.py` pass explicitly uses the current P7.S3 ownership stage.
    """
    data = manifest or OWNERSHIP_MANIFEST
    findings: list[Violation] = []
    for access in collect_ownership_private_field_accesses(rel_path, text, manifest=data):
        if active_stage is not None:
            activation = ownership_private_field_access_activation(
                access, manifest=data
            )
            if activation is None or not ownership_stage_active(active_stage, activation):
                continue
        findings.append(Violation(
            rule=RULE_OWNERSHIP_PRIVATE_FIELD_ACCESS,
            path=access.path,
            line=access.line,
            symbol=access.symbol,
            message=(
                f"{access.file_group or 'non-owner'} file must not access private field "
                f"{access.struct}.{access.field} owned by {access.owner_group}"
            ),
        ))
    return sorted(set(findings), key=lambda v: v.sort_key())


# Runtime probe direct-field guard (P6.S3) ----------------------------------------------------------

def _runtime_probe_exempt_files(manifest: dict[str, Any] | None = None) -> frozenset[str]:
    data = manifest or OWNERSHIP_MANIFEST
    section = data.get("runtime_probe_guard", {})
    if not isinstance(section, dict):
        section = {}
    exempt = section.get("exempt_files", RUNTIME_PROBE_GUARD_EXEMPT_FILES)
    return frozenset(Path(p).as_posix() for p in exempt)


def is_runtime_probe_scan_target(
    rel_path: str,
    *,
    manifest: dict[str, Any] | None = None,
) -> bool:
    """Return True for Python test/profiling probe sources covered by P6.S3."""
    path = Path(rel_path).as_posix()
    if path in _runtime_probe_exempt_files(manifest):
        return False
    if path.startswith("test/profiling/") and path.endswith(".py"):
        return True
    if path.startswith("test/test_") and path.endswith(".py") and path.count("/") == 1:
        return True
    return False


def _python_docstring_constant_ids(tree: ast.AST) -> set[int]:
    ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = getattr(node, "body", ())
            if body and isinstance(body[0], ast.Expr):
                value = body[0].value
                if isinstance(value, ast.Constant) and isinstance(value.value, str):
                    ids.add(id(value))
    return ids


def collect_runtime_probe_direct_field_accesses_in_python(
    rel_path: str,
    text: str,
    *,
    manifest: dict[str, Any] | None = None,
    tree: ast.AST | None = None,
) -> list[OwnershipFieldAccess]:
    """Collect direct runtime private-field accesses embedded in a Python test source.

    Only string-literal C code that references the manifest runtime types/accessors is
    scanned (docstrings excluded). Full-type stack/static declarations and the
    `litenpu_rt_workspace_cfg_t::sync_state` pointer API are declarations/assignments and
    are not flagged; any direct member access on the three runtime structs (including
    `*.sync_state->field` dereference) is reported with mapped Python source line.
    """
    data = manifest or OWNERSHIP_MANIFEST
    path = Path(rel_path).as_posix()
    if tree is None:
        try:
            tree = ast.parse(text, filename=path)
        except SyntaxError:
            return []
    runtime_fields: dict[str, set[str]] = {}
    all_fields: set[str] = set()
    for key in RUNTIME_CALLER_ALLOCATED_STRUCTS:
        spec = data.get("private_structs", {}).get(key, {})
        fields = set(spec.get("fields", ()))
        runtime_fields[key] = fields
        all_fields.update(fields)
    if not all_fields:
        return []
    field_re = re.compile(
        r"\b(?:" + "|".join(re.escape(name) for name in sorted(all_fields)) + r")\b"
    )
    sync_fields = runtime_fields.get("litenpu_rt_sync_state_t", set())
    sync_deref_re = re.compile(
        r"(?:\.|->)\s*sync_state\s*(?:\.|->)\s*([A-Za-z_][A-Za-z0-9_]*)"
    )
    docstring_ids = _python_docstring_constant_ids(tree)
    accesses: dict[tuple[int, str, str, str], OwnershipFieldAccess] = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Constant) or not isinstance(node.value, str):
            continue
        if id(node) in docstring_ids:
            continue
        fragment = node.value
        if "->" not in fragment and "." not in fragment:
            continue
        if (
            "litenpu_rt_" not in fragment
            and "litenpu_model_get_rt_model" not in fragment
        ):
            continue
        if field_re.search(fragment) is None:
            continue
        base_line = int(getattr(node, "lineno", 1) or 1)
        for access in _collect_ownership_private_field_accesses_in_text(
            path, fragment, data
        ):
            if (
                access.owner_group != "runtime"
                or access.struct not in RUNTIME_CALLER_ALLOCATED_STRUCTS
            ):
                continue
            mapped_line = base_line + int(access.line) - 1
            key = (mapped_line, access.struct, access.field, access.symbol)
            if key in accesses:
                continue
            accesses[key] = OwnershipFieldAccess(
                path=path,
                line=mapped_line,
                symbol=access.symbol,
                struct=access.struct,
                field=access.field,
                owner_group="runtime",
                file_group=None,
            )
        stripped = _strip_c_comments_and_strings(fragment)
        for match in sync_deref_re.finditer(stripped):
            field = match.group(1)
            if field not in sync_fields:
                continue
            rel_line = stripped[: match.start()].count("\n") + 1
            mapped_line = base_line + rel_line - 1
            key = (mapped_line, "litenpu_rt_sync_state_t", field, field)
            if key in accesses:
                continue
            accesses[key] = OwnershipFieldAccess(
                path=path,
                line=mapped_line,
                symbol=field,
                struct="litenpu_rt_sync_state_t",
                field=field,
                owner_group="runtime",
                file_group=None,
            )
    return [accesses[key] for key in sorted(accesses)]


def scan_runtime_probe_python_source(
    rel_path: str,
    text: str,
    *,
    manifest: dict[str, Any] | None = None,
    tree: ast.AST | None = None,
) -> list[Violation]:
    """Return P6.S3 violations for direct runtime field accesses in test/profiling probes."""
    if not is_runtime_probe_scan_target(rel_path, manifest=manifest):
        return []
    findings: list[Violation] = []
    for access in collect_runtime_probe_direct_field_accesses_in_python(
        rel_path, text, manifest=manifest, tree=tree
    ):
        findings.append(Violation(
            rule=RULE_RUNTIME_PROBE_DIRECT_FIELD_ACCESS,
            path=access.path,
            line=access.line,
            symbol=access.symbol,
            message=(
                "test/profiling probe must use runtime accessors instead of direct "
                f"private field {access.struct}.{access.field}"
            ),
        ))
    return sorted(set(findings), key=lambda v: v.sort_key())


def collect_runtime_probe_direct_field_accesses(
    repo_root: Path = REPO_ROOT,
    *,
    manifest: dict[str, Any] | None = None,
) -> list[OwnershipFieldAccess]:
    """Collect direct runtime private-field accesses across test/profiling Python files."""
    root = Path(repo_root)
    data = manifest or OWNERSHIP_MANIFEST
    accesses: list[OwnershipFieldAccess] = []
    for rel in list_working_files(root):
        if not is_runtime_probe_scan_target(rel, manifest=data):
            continue
        path = root / rel
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        accesses.extend(
            collect_runtime_probe_direct_field_accesses_in_python(
                rel, text, manifest=data
            )
        )
    unique = {
        (a.path, a.line, a.struct, a.field, a.symbol, a.owner_group): a
        for a in accesses
    }
    return [unique[k] for k in sorted(unique)]


def scan_runtime_probe_direct_field_access(
    repo_root: Path = REPO_ROOT,
    *,
    manifest: dict[str, Any] | None = None,
    stage: str | None = "P6.S3",
) -> list[Violation]:
    """Repo-level P6.S3 probe guard (`stage=None`/active P6.S3+ only)."""
    data = manifest or OWNERSHIP_MANIFEST
    if stage is not None and not ownership_stage_active(
        stage, RUNTIME_PROBE_GUARD_ACTIVATION
    ):
        return []
    findings = [
        Violation(
            rule=RULE_RUNTIME_PROBE_DIRECT_FIELD_ACCESS,
            path=access.path,
            line=access.line,
            symbol=access.symbol,
            message=(
                "test/profiling probe must use runtime accessors instead of direct "
                f"private field {access.struct}.{access.field}"
            ),
        )
        for access in collect_runtime_probe_direct_field_accesses(
            repo_root, manifest=data
        )
    ]
    return sorted(set(findings), key=lambda v: v.sort_key())


# P7.S3 kernel batch/fence/graph-handle single-owner scanners ---------------------------------------

def _p7s3_section(
    manifest: dict[str, Any] | None = None,
) -> dict[str, Any]:
    data = manifest or OWNERSHIP_MANIFEST
    section = data.get("kernel_graph_boundary")
    if isinstance(section, dict):
        return section
    return {
        "activation": P7S3_KERNEL_GRAPH_BOUNDARY_ACTIVATION,
        "prepared_graph_scan_groups": P7S3_PREPARED_GRAPH_SCAN_GROUPS,
        "prepared_graph_scan_headers": P7S3_PREPARED_GRAPH_SCAN_HEADERS,
        "prepared_graph_tokens": P7S3_PREPARED_GRAPH_TOKENS,
        "kops_scan_files": P7S3_KOPS_SCAN_FILES,
        "kops_forbidden_tokens": P7S3_KOPS_FORBIDDEN_TOKENS,
        "graph_cache_owner_files": P7S3_GRAPH_CACHE_OWNER_FILES,
        "graph_cache_tokens": P7S3_GRAPH_CACHE_TOKENS,
        "graph_handle_field_files": P7S3_GRAPH_HANDLE_FIELD_FILES,
        "graph_handle_field_token": "kernel_graph_handle",
        "scheduler_graph_handle_functions": P7S3_SCHED_GRAPH_HANDLE_FUNCTIONS,
        "scheduler_graph_handle_call_files": P7S3_SCHED_GRAPH_HANDLE_CALL_FILES,
        "runner_graph_function_prefix": P7S3_RUNNER_GRAPH_FUNCTION_PREFIX,
    }


def p7s3_prepared_graph_scan_targets(
    manifest: dict[str, Any] | None = None,
) -> frozenset[str]:
    """Return the core/entry/session/executor production files scanned at P7.S3."""
    data = manifest or OWNERSHIP_MANIFEST
    section = _p7s3_section(data)
    owner_groups = data.get("owner_groups", {})
    targets: set[str] = set()
    for group in section.get("prepared_graph_scan_groups", ()):
        targets.update(owner_groups.get(group, frozenset()))
    targets.update(section.get("prepared_graph_scan_headers", ()))
    return frozenset(Path(p).as_posix() for p in targets)


def _p7s3_ident_token_hits(
    rel_path: str,
    text: str,
    forbidden: Iterable[str],
) -> list[tuple[int, str, str]]:
    """Return deterministic `(line, token, matched_prefix)` identifier hits in C code.

    Comments/string literals are blanked first. A token matches an exact forbidden
    identifier or an identifier prefixed by `<forbidden>_` (for example
    `kernel_graph_handle_in`, `kg_cache_cap`, `prepared_graph_out`).
    """
    stripped = _strip_c_comments_and_strings(text)
    tokens = _c_tokenize_ownership(stripped)
    forbidden_tuple = tuple(forbidden)
    seen: dict[tuple[int, str, str], tuple[int, str, str]] = {}
    for kind, value, _offset, line in tokens:
        if kind != "ident":
            continue
        matched = None
        for token in forbidden_tuple:
            if value == token or value.startswith(token + "_"):
                matched = token
                break
        if matched is None:
            continue
        key = (int(line), value, matched)
        seen.setdefault(key, key)
    return [seen[k] for k in sorted(seen)]


def scan_prepared_graph_cross_layer_ptr(
    rel_path: str,
    text: str,
    *,
    manifest: dict[str, Any] | None = None,
    stage: str | None = "P7.S3",
) -> list[Violation]:
    """Scan core/entry/session/executor production code for cross-layer prepared-graph ptrs."""
    section = _p7s3_section(manifest)
    if not ownership_stage_active(stage, "P7.S3"):
        return []
    path = Path(rel_path).as_posix()
    if path not in p7s3_prepared_graph_scan_targets(manifest):
        return []
    tokens = section.get("prepared_graph_tokens", P7S3_PREPARED_GRAPH_TOKENS)
    findings = [
        Violation(
            rule=RULE_PREPARED_GRAPH_CROSS_LAYER_PTR,
            path=path,
            line=line,
            symbol=token,
            message=(
                "prepared-graph/kernel-graph-handle pointer use is forbidden in "
                "core/entry/session/executor (owner: runner kg cache); found "
                f"{token} (matched {matched})"
            ),
        )
        for line, token, matched in _p7s3_ident_token_hits(path, text, tokens)
    ]
    return sorted(set(findings), key=lambda v: v.sort_key())


def collect_prepared_graph_cross_layer_ptr_violations(
    repo_root: Path = REPO_ROOT,
    *,
    manifest: dict[str, Any] | None = None,
) -> list[Violation]:
    """Collect P7.S3 prepared-graph cross-layer pointer findings across target files."""
    root = Path(repo_root)
    data = manifest or OWNERSHIP_MANIFEST
    findings: list[Violation] = []
    for rel in sorted(p7s3_prepared_graph_scan_targets(data)):
        path = root / rel
        if not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        findings.extend(
            scan_prepared_graph_cross_layer_ptr(
                rel, text, manifest=data, stage="P7.S3"
            )
        )
    return sorted(set(findings), key=lambda v: v.sort_key())


def scan_session_executor_direct_kops(
    rel_path: str,
    text: str,
    *,
    manifest: dict[str, Any] | None = None,
    stage: str | None = "P7.S3",
) -> list[Violation]:
    """Scan session/executor production code for direct kernel backend ops references."""
    section = _p7s3_section(manifest)
    if not ownership_stage_active(stage, "P7.S3"):
        return []
    path = Path(rel_path).as_posix()
    scan_files = frozenset(
        Path(p).as_posix() for p in section.get("kops_scan_files", P7S3_KOPS_SCAN_FILES)
    )
    if path not in scan_files:
        return []
    tokens = section.get(
        "kops_forbidden_tokens", P7S3_KOPS_FORBIDDEN_TOKENS
    )
    findings = [
        Violation(
            rule=RULE_SESSION_EXECUTOR_DIRECT_KOPS,
            path=path,
            line=line,
            symbol=token,
            message=(
                "session/executor must use scheduler/runner thin APIs instead of "
                f"direct kernel backend ops token {token} (matched {matched})"
            ),
        )
        for line, token, matched in _p7s3_ident_token_hits(path, text, tokens)
    ]
    return sorted(set(findings), key=lambda v: v.sort_key())


def collect_session_executor_direct_kops_violations(
    repo_root: Path = REPO_ROOT,
    *,
    manifest: dict[str, Any] | None = None,
) -> list[Violation]:
    """Collect P7.S3 session/executor direct kernel-backend-ops findings."""
    root = Path(repo_root)
    data = manifest or OWNERSHIP_MANIFEST
    section = _p7s3_section(data)
    findings: list[Violation] = []
    for rel in sorted(
        Path(p).as_posix() for p in section.get("kops_scan_files", P7S3_KOPS_SCAN_FILES)
    ):
        path = root / rel
        if not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        findings.extend(
            scan_session_executor_direct_kops(
                rel, text, manifest=data, stage="P7.S3"
            )
        )
    return sorted(set(findings), key=lambda v: v.sort_key())


def scan_graph_handle_owner_boundary_source(
    rel_path: str,
    text: str,
    *,
    manifest: dict[str, Any] | None = None,
    stage: str | None = "P7.S3",
) -> list[Violation]:
    """Per-file P7.S3 graph-handle single-owner checks (cache types, field, lifecycle calls)."""
    if not ownership_stage_active(stage, "P7.S3"):
        return []
    path = Path(rel_path).as_posix()
    if not path.startswith("driver/") or Path(path).suffix not in (".c", ".h"):
        return []
    if "/build/" in path or "/_stage/" in path:
        return []
    data = manifest or OWNERSHIP_MANIFEST
    section = _p7s3_section(data)
    findings: list[Violation] = []
    cache_owner_files = frozenset(
        Path(p).as_posix()
        for p in section.get("graph_cache_owner_files", P7S3_GRAPH_CACHE_OWNER_FILES)
    )
    cache_tokens = section.get("graph_cache_tokens", P7S3_GRAPH_CACHE_TOKENS)
    if path not in cache_owner_files:
        for line, token, matched in _p7s3_ident_token_hits(
            path, text, cache_tokens
        ):
            findings.append(Violation(
                rule=RULE_GRAPH_HANDLE_OWNER_VIOLATION,
                path=path,
                line=line,
                symbol=token,
                message=(
                    "graph handle cache state/types must be owned only by the runner "
                    f"kg cache; found {token} (matched {matched}) in non-owner file"
                ),
            ))
    handle_field_files = frozenset(
        Path(p).as_posix()
        for p in section.get("graph_handle_field_files", P7S3_GRAPH_HANDLE_FIELD_FILES)
    )
    handle_field_token = str(
        section.get("graph_handle_field_token", "kernel_graph_handle")
    )
    if path not in handle_field_files:
        for line, token, matched in _p7s3_ident_token_hits(
            path, text, (handle_field_token,)
        ):
            findings.append(Violation(
                rule=RULE_GRAPH_HANDLE_OWNER_VIOLATION,
                path=path,
                line=line,
                symbol=token,
                message=(
                    "kernel graph handle field access must stay within runner/scheduler/"
                    f"cmd_builder owners; found {token} (matched {matched})"
                ),
            ))
    call_files = frozenset(
        Path(p).as_posix()
        for p in section.get(
            "scheduler_graph_handle_call_files", P7S3_SCHED_GRAPH_HANDLE_CALL_FILES
        )
    )
    sched_funcs = tuple(
        section.get(
            "scheduler_graph_handle_functions", P7S3_SCHED_GRAPH_HANDLE_FUNCTIONS
        )
    )
    if path.endswith(".c") and path not in call_files:
        for line, token, matched in _p7s3_ident_token_hits(path, text, sched_funcs):
            findings.append(Violation(
                rule=RULE_GRAPH_HANDLE_OWNER_VIOLATION,
                path=path,
                line=line,
                symbol=token,
                message=(
                    "kernel graph handle lifecycle call must stay within runner/"
                    f"scheduler owners; found {token} (matched {matched})"
                ),
            ))
    return sorted(set(findings), key=lambda v: v.sort_key())


def _p7s3_graph_handle_definition_violations(
    repo_root: Path,
    *,
    manifest: dict[str, Any] | None = None,
) -> list[Violation]:
    """Enforce single definition owners for scheduler/runner kernel graph handle APIs."""
    root = Path(repo_root)
    data = manifest or OWNERSHIP_MANIFEST
    section = _p7s3_section(data)
    sched_funcs = set(
        section.get(
            "scheduler_graph_handle_functions", P7S3_SCHED_GRAPH_HANDLE_FUNCTIONS
        )
    )
    runner_prefix = str(
        section.get("runner_graph_function_prefix", P7S3_RUNNER_GRAPH_FUNCTION_PREFIX)
    )
    sched_owner_files = frozenset({
        "driver/common/litenpu_scheduler.c",
        "driver/common/litenpu_scheduler_wait.c",
    })
    runner_owner_files = frozenset(RUNNER_OWNER_FILES)
    defs: dict[str, list[tuple[str, int]]] = {}
    findings: list[Violation] = []
    for rel in sorted(list_working_files(root)):
        path = Path(rel).as_posix()
        if not path.startswith("driver/") or Path(path).suffix != ".c":
            continue
        if "/build/" in path or "/_stage/" in path:
            continue
        fpath = root / path
        if not fpath.is_file():
            continue
        try:
            text = fpath.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        stripped = _blank_c_preprocessor_lines(
            _strip_c_comments_and_strings(text)
        )
        for name, _is_static, line, _body_start, _body_end in _c_function_definitions(
            stripped
        ):
            if name in sched_funcs:
                defs.setdefault(name, []).append((path, int(line)))
                if path not in sched_owner_files:
                    findings.append(Violation(
                        rule=RULE_GRAPH_HANDLE_OWNER_VIOLATION,
                        path=path,
                        line=int(line),
                        symbol=name,
                        message=(
                            "scheduler kernel graph handle lifecycle function must be "
                            f"defined only in scheduler owner files; found {name}"
                        ),
                    ))
            elif name.startswith(runner_prefix):
                defs.setdefault(name, []).append((path, int(line)))
                if path not in runner_owner_files:
                    findings.append(Violation(
                        rule=RULE_GRAPH_HANDLE_OWNER_VIOLATION,
                        path=path,
                        line=int(line),
                        symbol=name,
                        message=(
                            "runner kernel graph handle API must be defined only in "
                            f"runner owner files; found {name}"
                        ),
                    ))
    for name in sorted(defs):
        locations = sorted(set(defs[name]))
        if len(locations) > 1:
            for path, line in locations:
                findings.append(Violation(
                    rule=RULE_GRAPH_HANDLE_OWNER_VIOLATION,
                    path=path,
                    line=line,
                    symbol=name,
                    message=(
                        "duplicate kernel graph handle lifecycle definition "
                        f"{name} across {len(locations)} locations"
                    ),
                ))
    return sorted(set(findings), key=lambda v: v.sort_key())


def collect_graph_handle_owner_violations(
    repo_root: Path = REPO_ROOT,
    *,
    manifest: dict[str, Any] | None = None,
) -> list[Violation]:
    """Collect P7.S3 graph-handle single-owner findings (cache/field/lifecycle/defs)."""
    root = Path(repo_root)
    data = manifest or OWNERSHIP_MANIFEST
    findings: list[Violation] = []
    for rel in sorted(list_working_files(root)):
        path = Path(rel).as_posix()
        if not path.startswith("driver/") or Path(path).suffix not in (".c", ".h"):
            continue
        if "/build/" in path or "/_stage/" in path:
            continue
        fpath = root / path
        if not fpath.is_file():
            continue
        try:
            text = fpath.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        findings.extend(
            scan_graph_handle_owner_boundary_source(
                path, text, manifest=data, stage="P7.S3"
            )
        )
    findings.extend(_p7s3_graph_handle_definition_violations(root, manifest=data))
    return sorted(set(findings), key=lambda v: v.sort_key())


def scan_graph_handle_owner_boundary(
    repo_root: Path = REPO_ROOT,
    *,
    manifest: dict[str, Any] | None = None,
    stage: str | None = "P7.S3",
) -> list[Violation]:
    """Repo-level P7.S3 graph-handle single-owner guard."""
    if not ownership_stage_active(stage, "P7.S3"):
        return []
    return collect_graph_handle_owner_violations(repo_root, manifest=manifest)


# Ownership include-direction scanner -----------------------------------------------------------------

def _strip_c_comments_keep_strings(text: str) -> str:
    """Blank C/C++ comments while preserving string/char literals for `#include` parsing."""
    out: list[str] = []
    i = 0
    n = len(text)
    state = "code"
    while i < n:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if state == "code":
            if ch == "/" and nxt == "*":
                out.extend((" ", " "))
                i += 2
                state = "block"
                continue
            if ch == "/" and nxt == "/":
                out.extend((" ", " "))
                i += 2
                state = "line"
                continue
            if ch == '"':
                out.append(ch)
                i += 1
                state = "str"
                continue
            if ch == "'":
                out.append(ch)
                i += 1
                state = "chr"
                continue
            out.append(ch)
            i += 1
            continue
        if ch in ("\n", "\r"):
            out.append(ch)
            if state == "line":
                state = "code"
            i += 1
            continue
        if state == "block":
            if ch == "*" and nxt == "/":
                out.extend((" ", " "))
                i += 2
                state = "code"
                continue
            out.append(" ")
            i += 1
            continue
        if state == "line":
            if ch == "\\" and nxt in ("\n", "\r"):
                out.append(" ")
                if nxt == "\n":
                    out.append("\n")
                    i += 2
                else:
                    out.append("\r")
                    if i + 2 < n and text[i + 2] == "\n":
                        out.append("\n")
                        i += 3
                    else:
                        i += 2
                continue
            out.append(" ")
            i += 1
            continue
        # string/char state
        out.append(ch)
        if ch == "\\" and i + 1 < n:
            out.append(nxt)
            i += 2
            continue
        if (state == "str" and ch == '"') or (state == "chr" and ch == "'"):
            state = "code"
        i += 1
    return "".join(out)


def _ownership_extract_includes(text: str) -> list[tuple[int, str]]:
    stripped = _strip_c_comments_keep_strings(text)
    includes: list[tuple[int, str]] = []
    for lineno, line in enumerate(stripped.splitlines(), 1):
        m = _INCLUDE_RE.match(line)
        if m:
            includes.append((lineno, m.group(1).strip()))
    return includes


def _ownership_header_basename(inc: str) -> str:
    return Path(_norm_include(inc)).name


def ownership_forbidden_include_reason(
    rel_path: str,
    inc: str,
    *,
    manifest: dict[str, Any] | None = None,
    stage: str | None = None,
    check_restricted: bool = True,
) -> tuple[bool, str, str] | None:
    """Return `(forbidden, owner_group, reason)` for a direct production include edge."""
    data = manifest or OWNERSHIP_MANIFEST
    file_path = Path(rel_path).as_posix()
    base = _ownership_header_basename(inc)
    full = _norm_include(inc)
    source_group = _ownership_owner_group_from_manifest(data, file_path)
    # Restricted private header matrix applies to EVERY production driver file, mapped or not.
    # The allowed set is exact: only the listed owner .c files may include the private header
    # (private-header-to-private-header includes are not implicitly allowed).
    if check_restricted:
        restricted = data.get("restricted_private_headers", {}).get(base)
        if restricted is not None:
            if not ownership_stage_active(stage, restricted.get("activation", "P5.S2")):
                return None
            allowed = restricted.get("allowed", frozenset())
            allowed_headers = restricted.get("allowed_headers", frozenset())
            if file_path not in allowed and file_path not in allowed_headers:
                return (
                    True,
                    restricted.get("owner_group", source_group or "unmapped"),
                    f"private header {base} may only be included by "
                    f"{sorted(allowed)}/{sorted(allowed_headers)}",
                )
        # Validator internal header prefix is reserved to the five validator owner C files once active.
        if base.startswith("litenpu_plan_validator_") and base.endswith(".h"):
            if ownership_stage_active(stage, "P8.S4") and file_path not in VALIDATOR_OWNER_FILES:
                return (True, "validator_main", f"validator private header {base} is owner-only")
    if source_group is None:
        return None
    # Group-specific forbidden direct include matrix.
    group_rule_key = source_group
    if file_path in CORE_OWNER_FILES and source_group in ("exec_io", "exec_shape_cache", "exec_async", "exec_error"):
        group_rule_key = "core_submodule"
    elif source_group == "core":
        group_rule_key = "core"
    rule = data.get("include_group_rules", {}).get(group_rule_key)
    if rule is not None and ownership_stage_active(stage, rule.get("activation", "P5.S2")):
        forbidden_basenames = rule.get("forbidden_basenames", frozenset())
        forbidden_prefixes = rule.get("forbidden_prefixes", ())
        # Core submodule must not include another submodule's private header.
        if group_rule_key == "core_submodule":
            for hdr, owner in CORE_SUBMODULE_INTERNAL_HEADERS.items():
                if base == hdr and file_path != owner:
                    return (True, source_group, f"core submodule must not include another owner's private header {base}")
        # The validator private header is governed by the explicit
        # restricted_private_headers allowlist above (P8.S4 activation), not by
        # the generic validator prefix ban.
        if (
            base == "litenpu_plan_validator_internal.h"
            and file_path in VALIDATOR_OWNER_FILES
        ):
            return None
        if base in forbidden_basenames or base.startswith(tuple(forbidden_prefixes)):
            return (
                True,
                source_group,
                f"{source_group} must not directly include {base}",
            )
    return None


def scan_ownership_include_direction(
    rel_path: str,
    text: str,
    *,
    manifest: dict[str, Any] | None = None,
    stage: str | None = None,
) -> list[Violation]:
    """Scan direct `#include` edges of production `driver/**` C/H files for violations."""
    path = Path(rel_path).as_posix()
    if not path.startswith("driver/") or Path(path).suffix not in (".c", ".h"):
        return []
    data = manifest or OWNERSHIP_MANIFEST
    findings: list[Violation] = []
    for lineno, inc in _ownership_extract_includes(text):
        result = ownership_forbidden_include_reason(
            path, inc, manifest=data, stage=stage
        )
        if result is None:
            continue
        forbidden, owner_group, reason = result
        if not forbidden:
            continue
        findings.append(Violation(
            rule=RULE_OWNERSHIP_INCLUDE_DIRECTION,
            path=path,
            line=lineno,
            symbol=_ownership_header_basename(inc),
            message=f"ownership include direction violation ({owner_group}): {reason}",
        ))
    findings.extend(_ownership_header_body_violations(
        path, text, manifest=data, stage=stage
    ))
    return sorted(set(findings), key=lambda v: v.sort_key())


_C_DECL_SPECIFIER_KEYWORDS = frozenset({
    "auto", "bool", "char", "const", "double", "enum", "extern", "float",
    "inline", "int", "long", "register", "restrict", "short", "signed",
    "static", "struct", "typedef", "union", "unsigned", "void", "volatile",
    "_Bool", "_Complex", "_Imaginary", "_Atomic", "_Thread_local",
    "__restrict", "__restrict__", "typeof", "__typeof__",
})
_C_DECL_IGNORE_FIRST_IDENTS = frozenset({
    "_Static_assert", "static_assert", "__extension__", "__asm__", "asm",
})


def _c_strip_attributes(
    tokens: list[tuple[str, str, int, int]]
) -> list[tuple[str, str, int, int]]:
    """Remove `__attribute__((...))`/`__declspec(...)`/-style attribute groups."""
    out: list[tuple[str, str, int, int]] = []
    i = 0
    n = len(tokens)
    while i < n:
        tok = tokens[i]
        if tok[0] == "ident" and tok[1] in (
            "__attribute__", "__attribute", "__declspec", "_Alignas", "alignas",
        ):
            i += 1
            if i < n and tokens[i][1] == "(":
                depth = 1
                i += 1
                while i < n and depth > 0:
                    if tokens[i][1] == "(":
                        depth += 1
                    elif tokens[i][1] == ")":
                        depth -= 1
                    i += 1
            continue
        out.append(tok)
        i += 1
    return out


def _c_matching_token(
    tokens: list[tuple[str, str, int, int]],
    open_idx: int,
    opening: str = "(",
    closing: str = ")",
) -> int | None:
    if open_idx < 0 or open_idx >= len(tokens) or tokens[open_idx][1] != opening:
        return None
    depth = 0
    for idx in range(open_idx, len(tokens)):
        val = tokens[idx][1]
        if val == opening:
            depth += 1
        elif val == closing:
            depth -= 1
            if depth == 0:
                return idx
    return None


def _c_skip_brace_block(
    tokens: list[tuple[str, str, int, int]],
    open_idx: int,
    limit: int,
) -> int:
    """Return index just after the matching `}` for `{` at `open_idx`."""
    depth = 1
    idx = open_idx + 1
    while idx < limit and depth > 0:
        val = tokens[idx][1]
        if val == "{":
            depth += 1
        elif val == "}":
            depth -= 1
        idx += 1
    return idx


def _c_top_level_find(
    tokens: list[tuple[str, str, int, int]],
    target: str,
) -> int | None:
    paren = bracket = brace = 0
    for idx, tok in enumerate(tokens):
        val = tok[1]
        if val == target and paren == 0 and bracket == 0 and brace == 0:
            return idx
        if val == "(":
            paren += 1
        elif val == ")":
            paren = max(0, paren - 1)
        elif val == "[":
            bracket += 1
        elif val == "]":
            bracket = max(0, bracket - 1)
        elif val == "{":
            brace += 1
        elif val == "}":
            brace = max(0, brace - 1)
    return None


def _c_split_top_level_commas(
    tokens: list[tuple[str, str, int, int]]
) -> list[list[tuple[str, str, int, int]]]:
    segments: list[list[tuple[str, str, int, int]]] = []
    cur: list[tuple[str, str, int, int]] = []
    paren = bracket = brace = 0
    for tok in tokens:
        val = tok[1]
        if val == "(":
            paren += 1
        elif val == ")":
            paren = max(0, paren - 1)
        elif val == "[":
            bracket += 1
        elif val == "]":
            bracket = max(0, bracket - 1)
        elif val == "{":
            brace += 1
        elif val == "}":
            brace = max(0, brace - 1)
        if val == "," and paren == 0 and bracket == 0 and brace == 0:
            segments.append(cur)
            cur = []
        else:
            cur.append(tok)
    segments.append(cur)
    return segments


def _c_function_header_info(
    stmt: list[tuple[str, str, int, int]]
) -> dict[str, Any] | None:
    """Return function-definition header info for tokens before a top-level `{`."""
    cleaned = _c_strip_attributes(stmt)
    if not cleaned or cleaned[-1][1] != ")":
        return None
    if cleaned[0][1] == "typedef":
        return None
    if _c_top_level_find(cleaned, "=") is not None:
        return None
    depth = 0
    open_idx = None
    for idx in range(len(cleaned) - 1, -1, -1):
        val = cleaned[idx][1]
        if val == ")":
            depth += 1
        elif val == "(":
            depth -= 1
            if depth == 0:
                open_idx = idx
                break
    if open_idx is None or open_idx == 0:
        return None
    name_tok = cleaned[open_idx - 1]
    if name_tok[0] != "ident" or name_tok[1] in _C_DECL_SPECIFIER_KEYWORDS:
        return None
    return {
        "name": name_tok[1],
        "line": int(name_tok[3]),
        "is_static": any(
            tok[1] == "static" for tok in cleaned[:open_idx - 1]
        ),
    }


def _c_top_level_items(
    tokens: list[tuple[str, str, int, int]],
    start: int = 0,
    end: int | None = None,
) -> list[dict[str, Any]]:
    """Parse top-level C declarations/function definitions under brace bodies."""
    if end is None:
        end = len(tokens)
    items: list[dict[str, Any]] = []
    i = start
    stmt: list[tuple[str, str, int, int]] = []
    stmt_start = 0
    paren = bracket = 0
    while i < end:
        tok = tokens[i]
        val = tok[1]
        if (
            not stmt
            and tok[0] == "ident"
            and val == "extern"
            and i + 1 < end
            and tokens[i + 1][1] == "{"
        ):
            close = _c_matching_token(tokens, i + 1, "{", "}")
            if close is None or close > end:
                close = end
            items.extend(_c_top_level_items(tokens, i + 2, close))
            i = close + 1
            continue
        if not stmt:
            stmt_start = int(tok[3])
        if val == "(":
            paren += 1
            stmt.append(tok)
            i += 1
            continue
        if val == ")":
            paren = max(0, paren - 1)
            stmt.append(tok)
            i += 1
            continue
        if val == "[":
            bracket += 1
            stmt.append(tok)
            i += 1
            continue
        if val == "]":
            bracket = max(0, bracket - 1)
            stmt.append(tok)
            i += 1
            continue
        if val == "{" and paren == 0 and bracket == 0:
            func = _c_function_header_info(stmt)
            if func is not None:
                close = _c_matching_token(tokens, i, "{", "}")
                if close is None or close >= end:
                    close = end - 1
                items.append({
                    "kind": "function",
                    "tokens": list(stmt),
                    "line": stmt_start,
                    "function": func,
                })
                i = close + 1
                stmt = []
                paren = bracket = 0
                continue
            close = _c_matching_token(tokens, i, "{", "}")
            if close is None or close >= end:
                close = end - 1
            stmt.extend(tokens[i:close + 1])
            i = close + 1
            continue
        if val == ";" and paren == 0 and bracket == 0:
            stmt.append(tok)
            items.append({
                "kind": "decl",
                "tokens": list(stmt),
                "line": stmt_start,
                "function": None,
            })
            stmt = []
            paren = bracket = 0
            i += 1
            continue
        if val == "}" and paren == 0 and bracket == 0:
            i += 1
            continue
        stmt.append(tok)
        i += 1
    return items


def _c_declarator_info(
    segment: list[tuple[str, str, int, int]]
) -> dict[str, Any] | None:
    toks = _c_strip_attributes(segment)
    while toks and toks[-1][1] == ";":
        toks.pop()
    if not toks:
        return None
    eq_idx = _c_top_level_find(toks, "=")
    decl = toks[:eq_idx] if eq_idx is not None else toks
    if not decl:
        return None
    has_init = eq_idx is not None
    name: str | None = None
    line = int(decl[0][3])
    is_function = False
    idx = 0
    while idx < len(decl):
        if decl[idx][1] == "(":
            close = _c_matching_token(decl, idx, "(", ")")
            if close is None:
                idx += 1
                continue
            inner = _c_strip_attributes(decl[idx + 1:close])
            if inner and inner[0][1] == "*":
                inner_paren = next(
                    (k for k, tok in enumerate(inner) if tok[1] == "("),
                    None,
                )
                if inner_paren is not None:
                    if inner_paren > 0:
                        prev = inner[inner_paren - 1]
                        if (
                            prev[0] == "ident"
                            and prev[1] not in _C_DECL_SPECIFIER_KEYWORDS
                        ):
                            name = prev[1]
                            line = int(prev[3])
                            is_function = True
                else:
                    idents = [
                        tok for tok in inner
                        if tok[0] == "ident"
                        and tok[1] not in _C_DECL_SPECIFIER_KEYWORDS
                    ]
                    if idents:
                        name = idents[-1][1]
                        line = int(idents[-1][3])
                        is_function = False
                if name is not None:
                    break
            idx = close + 1
            continue
        idx += 1
    if name is None:
        paren_idx = _c_top_level_find(decl, "(")
        if paren_idx is not None and paren_idx > 0:
            prev = decl[paren_idx - 1]
            if (
                prev[0] == "ident"
                and prev[1] not in _C_DECL_SPECIFIER_KEYWORDS
            ):
                name = prev[1]
                line = int(prev[3])
                is_function = True
    if name is None:
        array_idx = _c_top_level_find(decl, "[")
        part = decl[:array_idx] if array_idx is not None else decl
        idents = [
            tok for tok in part
            if tok[0] == "ident"
            and tok[1] not in _C_DECL_SPECIFIER_KEYWORDS
        ]
        if idents:
            name = idents[-1][1]
            line = int(idents[-1][3])
            is_function = False
    if name is None:
        return None
    has_array = _c_top_level_find(decl, "[") is not None
    if has_array:
        is_function = False
    return {
        "name": name,
        "line": line,
        "is_function": is_function,
        "has_initializer": has_init,
        "has_array": has_array,
    }


def _c_classify_declaration(
    stmt: list[tuple[str, str, int, int]]
) -> dict[str, Any]:
    """Classify a top-level declaration statement (tokens include trailing `;`)."""
    toks = _c_strip_attributes(stmt)
    while toks and toks[-1][1] == ";":
        toks.pop()
    result: dict[str, Any] = {
        "kind": "ignore",
        "variables": [],
        "functions": [],
        "types": [],
        "is_static": False,
    }
    if not toks:
        return result
    result["is_static"] = any(tok[1] == "static" for tok in toks)
    first = toks[0]
    if first[0] == "ident" and first[1] in _C_DECL_IGNORE_FIRST_IDENTS:
        return result
    if first[0] == "ident" and first[1] == "typedef":
        segments = _c_split_top_level_commas(toks[1:])
        for seg in segments:
            info = _c_declarator_info(seg)
            if info is not None:
                result["types"].append((info["name"], info["line"]))
        result["kind"] = "typedef"
        return result
    if first[0] == "ident" and first[1] == "extern":
        if _c_top_level_find(toks, "=") is None:
            result["kind"] = "extern"
            return result
        toks = toks[1:]
    if first[0] == "ident" and first[1] in ("struct", "union", "enum"):
        brace_idx = _c_top_level_find(toks, "{")
        if brace_idx is not None:
            tag_tok = next(
                (tok for tok in toks[1:brace_idx] if tok[0] == "ident"),
                None,
            )
            if tag_tok is not None:
                result["types"].append((tag_tok[1], int(tag_tok[3])))
            close = _c_matching_token(toks, brace_idx, "{", "}")
            if close is not None and close + 1 < len(toks):
                trailing = toks[close + 1:]
                for seg in _c_split_top_level_commas(trailing):
                    info = _c_declarator_info(seg)
                    if info is not None and not info["is_function"]:
                        result["variables"].append(
                            (info["name"], info["line"])
                        )
            result["kind"] = "type_definition"
            return result
        if len(toks) == 2 and toks[1][0] == "ident":
            result["kind"] = "opaque_forward"
            return result
    segments = _c_split_top_level_commas(toks)
    for seg in segments:
        info = _c_declarator_info(seg)
        if info is None:
            continue
        if info["is_function"]:
            result["functions"].append((info["name"], info["line"]))
        else:
            result["variables"].append((info["name"], info["line"]))
    if result["variables"] and result["functions"]:
        result["kind"] = "mixed"
    elif result["variables"]:
        result["kind"] = "object"
    elif result["functions"]:
        result["kind"] = "prototype"
    else:
        result["kind"] = "ignore"
    return result


def _ownership_header_body_violations(
    rel_path: str,
    text: str,
    *,
    manifest: dict[str, Any] | None = None,
    stage: str | None = None,
) -> list[Violation]:
    """Validate the fixed header matrix body constraints (opaque/public vs declaration-only)."""
    data = manifest or OWNERSHIP_MANIFEST
    path = Path(rel_path).as_posix()
    name = Path(path).name
    findings: list[Violation] = []
    stripped = _strip_c_comments_and_strings(text)
    if name == "litenpu_exec_core.h" and path == "driver/include/internal/litenpu_exec_core.h":
        if ownership_stage_active(stage, "P5.S2"):
            m = re.search(r"\bstruct\s+litenpu_exec_core\s*\{", stripped)
            if m:
                line = stripped[:m.start()].count("\n") + 1
                findings.append(Violation(
                    rule=RULE_OWNERSHIP_INCLUDE_DIRECTION,
                    path=path,
                    line=line,
                    symbol="struct litenpu_exec_core",
                    message="litenpu_exec_core.h must keep struct litenpu_exec_core opaque (no fields)",
                ))
    restricted = data.get("restricted_private_headers", {}).get(name)
    if restricted and restricted.get("declaration_only"):
        activation = restricted.get("activation", "P5.S2")
        if not ownership_stage_active(stage, activation):
            return findings
        # No struct/union/enum definitions with bodies (opaque forward declarations allowed).
        # Private layout headers that explicitly permit inline type definitions (runner split
        # layout header) still forbid function bodies, static inline logic, and mutable globals.
        if not restricted.get("allow_type_definitions", False):
            for m in re.finditer(
                r"\b(?:struct|union|enum)\s+[A-Za-z_][A-Za-z0-9_]*\s*\{",
                stripped,
            ):
                line = stripped[:m.start()].count("\n") + 1
                findings.append(Violation(
                    rule=RULE_OWNERSHIP_INCLUDE_DIRECTION,
                    path=path,
                    line=line,
                    symbol="struct-definition",
                    message=(
                        f"{name} is declaration-only; struct/union/enum "
                        "definitions are forbidden"
                    ),
                ))
        # No static inline / function bodies.
        for m in re.finditer(r"\bstatic\s+inline\b", stripped):
            line = stripped[:m.start()].count("\n") + 1
            findings.append(Violation(
                rule=RULE_OWNERSHIP_INCLUDE_DIRECTION,
                path=path,
                line=line,
                symbol="static inline",
                message=f"{name} is declaration-only; static inline bodies are forbidden",
            ))
        for m in re.finditer(
            r"\b[A-Za-z_][A-Za-z0-9_]*\s*\([^;{}]*\)\s*\{", stripped
        ):
            line = stripped[:m.start()].count("\n") + 1
            findings.append(Violation(
                rule=RULE_OWNERSHIP_INCLUDE_DIRECTION,
                path=path,
                line=line,
                symbol="function-body",
                message=f"{name} is declaration-only; function bodies are forbidden",
            ))
        # No object/mutable-global definitions at file scope (including braced,
        # array, function-call, function-pointer, and multi-line initializers).
        # Parse top-level declarations/function headers with token-aware brace and
        # parenthesis matching instead of character-level heuristics.
        header_tokens = _c_tokenize_ownership(
            _validator_blank_preprocessor_lines(stripped)
        )
        for item in _c_top_level_items(header_tokens):
            if item["kind"] != "decl":
                continue
            decl = _c_classify_declaration(item["tokens"])
            if decl["variables"]:
                findings.append(Violation(
                    rule=RULE_OWNERSHIP_INCLUDE_DIRECTION,
                    path=path,
                    line=int(item["line"]),
                    symbol="global-variable",
                    message=(
                        f"{name} is declaration-only; mutable global/object "
                        "definitions are forbidden"
                    ),
                ))
    return sorted(set(findings), key=lambda v: v.sort_key())


# Validator submodule ownership scanner (P8.S4) ----------------------------------------------------

_VALIDATOR_SHARED_BRIDGE_DECLARATIONS = {
    # Existing declaration-only loader/validator bridge declared in the shared
    # `litenpu_plan_loader_internal.h` (kept outside the validator private header).
    "litenpu_plan_loader_internal.h": frozenset({"lp_ld_eval_desc_full_ctx"}),
}
_VALIDATOR_PRIVATE_HEADER_ALLOWED_INCLUDES = frozenset({
    "litenpu_types.h",
    "litenpu_plan.h",
    "litenpu_plan_loader.h",
    "stdint.h",
    "stddef.h",
    "stdbool.h",
})
_VALIDATOR_CALL_KEYWORDS = frozenset({
    "if", "for", "while", "switch", "return", "sizeof", "do", "else",
    "case", "break", "continue", "goto", "typeof", "__typeof__",
})


def _validator_blank_preprocessor_lines(text: str) -> str:
    """Blank preprocessor directive lines while preserving line count/offsets."""
    out: list[str] = []
    for line in text.splitlines(keepends=True):
        if line.lstrip().startswith("#"):
            out.append("".join(
                ch if ch in ("\n", "\r") else " " for ch in line
            ))
        else:
            out.append(line)
    return "".join(out)


def _validator_parse_module_symbols(text: str) -> dict[str, dict[str, dict[str, Any]]]:
    """Return top-level function/variable/macro/type definitions for one C TU."""
    stripped = _strip_c_comments_and_strings(text)
    clean = _validator_blank_preprocessor_lines(stripped)
    tokens = _c_tokenize_ownership(clean)
    functions: dict[str, dict[str, Any]] = {}
    variables: dict[str, dict[str, Any]] = {}
    macros: dict[str, dict[str, Any]] = {}
    types: dict[str, dict[str, Any]] = {}
    for item in _c_top_level_items(tokens):
        if item["kind"] == "function":
            info = item["function"]
            functions[info["name"]] = {
                "line": int(info["line"]),
                "is_static": bool(info["is_static"]),
            }
            continue
        decl = _c_classify_declaration(item["tokens"])
        if decl["kind"] in ("typedef", "type_definition"):
            for type_name, type_line in decl["types"]:
                types[type_name] = {
                    "line": int(type_line),
                    "is_local_type": True,
                }
        if decl["variables"]:
            for var_name, var_line in decl["variables"]:
                variables[var_name] = {
                    "line": int(var_line),
                    "is_static": bool(decl["is_static"]),
                }
    for match in re.finditer(
        r"(?m)^\s*#\s*define\s+([A-Za-z_][A-Za-z0-9_]*)", stripped
    ):
        name = match.group(1)
        line = stripped[:match.start()].count("\n") + 1
        macros[name] = {"line": line}
    return {
        "functions": functions,
        "variables": variables,
        "macros": macros,
        "types": types,
    }


def _validator_declared_apis_from_text(text: str) -> set[str]:
    """Extract top-level function declaration/definition names from C text."""
    apis: set[str] = set()
    stripped = _strip_c_comments_and_strings(text)
    blanked = _validator_blank_preprocessor_lines(stripped)
    tokens = _c_tokenize_ownership(blanked)
    for item in _c_top_level_items(tokens):
        if item["kind"] == "function":
            apis.add(item["function"]["name"])
            continue
        decl = _c_classify_declaration(item["tokens"])
        for name, _line in decl["functions"]:
            apis.add(name)
    return apis


def _validator_ident_occurrences(text: str) -> list[tuple[str, int, bool]]:
    """Return `(identifier, line, is_call)` occurrences outside comments/strings."""
    clean = _validator_blank_preprocessor_lines(
        _strip_c_comments_and_strings(text)
    )
    tokens = _c_tokenize_ownership(clean)
    occurrences: list[tuple[str, int, bool]] = []
    for idx, tok in enumerate(tokens):
        if tok[0] != "ident":
            continue
        name = tok[1]
        is_call = (
            idx + 1 < len(tokens)
            and tokens[idx + 1][1] == "("
            and name not in _VALIDATOR_CALL_KEYWORDS
        )
        occurrences.append((name, int(tok[3]), is_call))
    return occurrences


_VALIDATOR_PP_KEYWORDS = frozenset({
    "include", "define", "undef", "ifdef", "ifndef", "if", "elif", "else",
    "endif", "pragma", "error", "warning", "line", "defined",
})


def _validator_preprocessor_ident_occurrences(text: str) -> list[tuple[str, int]]:
    """Return identifier occurrences in preprocessor directives (including guards)."""
    stripped = _strip_c_comments_and_strings(text)
    out: list[tuple[str, int]] = []
    for lineno, line in enumerate(stripped.splitlines(), 1):
        if not line.lstrip().startswith("#"):
            continue
        for match in re.finditer(r"\b[A-Za-z_][A-Za-z0-9_]*\b", line):
            name = match.group(0)
            if name in _VALIDATOR_PP_KEYWORDS:
                continue
            out.append((name, lineno))
    return out


def collect_validator_submodule_violations(
    repo_root: Path = REPO_ROOT,
    *,
    manifest: dict[str, Any] | None = None,
) -> list[Violation]:
    """Collect P8.S4 validator submodule ownership findings across the working tree."""
    data = manifest or OWNERSHIP_MANIFEST
    root = Path(repo_root)
    findings: list[Violation] = []
    owner_set = frozenset(VALIDATOR_OWNER_FILES)
    private_header_base = Path(VALIDATOR_PRIVATE_HEADER).name

    # Manifest registration failures fail closed as the same ownership rule.
    for failure in _validator_submodule_manifest_failures(data):
        findings.append(Violation(
            rule=RULE_VALIDATOR_SUBMODULE_OWNERSHIP,
            path="tools/check_layers.py",
            line=1,
            symbol="manifest",
            message=failure,
        ))

    try:
        working_files = list_working_files(root)
    except OSError:
        working_files = []
    texts: dict[str, str] = {}
    c_like_rels: list[str] = []
    header_rels: list[str] = []
    for rel in working_files:
        suffix = Path(rel).suffix
        if suffix not in (".c", ".h", ".cc", ".cpp", ".cxx", ".hpp", ".hh"):
            continue
        path = root / rel
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        texts[rel] = text
        c_like_rels.append(rel)
        if suffix in (".h", ".hpp", ".hh"):
            header_rels.append(rel)

    # 1) Only the five validator owner .c translation units may include the private header.
    for rel in sorted(c_like_rels):
        if rel in owner_set:
            continue
        for lineno, inc in _ownership_extract_includes(texts[rel]):
            if _ownership_header_basename(inc) == private_header_base:
                findings.append(Violation(
                    rule=RULE_VALIDATOR_SUBMODULE_OWNERSHIP,
                    path=rel,
                    line=lineno,
                    symbol=private_header_base,
                    message=(
                        "validator private header may only be included by the five "
                        "validator owner .c modules"
                    ),
                ))

    # 2) Private header declaration-only body/logic/mutable-global/function-macro checks.
    private_header_text = texts.get(VALIDATOR_PRIVATE_HEADER)
    if private_header_text is not None:
        for violation in _ownership_header_body_violations(
            VALIDATOR_PRIVATE_HEADER,
            private_header_text,
            manifest=data,
            stage=VALIDATOR_SUBMODULE_OWNERSHIP_ACTIVATION,
        ):
            findings.append(Violation(
                rule=RULE_VALIDATOR_SUBMODULE_OWNERSHIP,
                path=VALIDATOR_PRIVATE_HEADER,
                line=int(violation.line),
                symbol=violation.symbol,
                message=f"validator private header: {violation.message}",
            ))
        # Private header include whitelist (declaration-only shared project headers).
        for lineno, inc in _ownership_extract_includes(private_header_text):
            base = _ownership_header_basename(inc)
            if base not in _VALIDATOR_PRIVATE_HEADER_ALLOWED_INCLUDES:
                findings.append(Violation(
                    rule=RULE_VALIDATOR_SUBMODULE_OWNERSHIP,
                    path=VALIDATOR_PRIVATE_HEADER,
                    line=lineno,
                    symbol=base,
                    message=(
                        "validator private header include is not in the "
                        "declaration-only allowed include whitelist"
                    ),
                ))
        header_stripped = _strip_c_comments_and_strings(private_header_text)
        guard_match = re.search(
            r"(?m)^\s*#\s*ifndef\s+([A-Za-z_][A-Za-z0-9_]*)",
            header_stripped,
        )
        guard_name = guard_match.group(1) if guard_match else None
        for match in re.finditer(
            r"(?m)^\s*#\s*define\s+([A-Za-z_][A-Za-z0-9_]*)(\s*\()?",
            header_stripped,
        ):
            macro_name = match.group(1)
            if guard_name is not None and macro_name == guard_name:
                continue
            line = header_stripped[:match.start()].count("\n") + 1
            is_function_like = match.group(2) is not None
            findings.append(Violation(
                rule=RULE_VALIDATOR_SUBMODULE_OWNERSHIP,
                path=VALIDATOR_PRIVATE_HEADER,
                line=line,
                symbol=macro_name,
                message=(
                    "validator private header is declaration-only; "
                    + (
                        "function-like macros are forbidden"
                        if is_function_like else "macros are forbidden"
                    )
                ),
            ))

    # 3) Five-module prefix layout-derivation guard + unregistered module check.
    validator_module_rels = sorted(
        rel for rel in c_like_rels
        if is_phase3a_validator_c_rel(rel)
    )
    for rel in validator_module_rels:
        if rel not in owner_set:
            findings.append(Violation(
                rule=RULE_VALIDATOR_SUBMODULE_OWNERSHIP,
                path=rel,
                line=1,
                symbol=Path(rel).name,
                message=(
                    "unregistered validator module; only the five fixed "
                    "litenpu_plan_validator*.c owners are permitted"
                ),
            ))
        for inc_line, inc in _ownership_extract_includes(texts[rel]):
            inc_base = _ownership_header_basename(inc)
            if (
                inc_base.startswith("litenpu_plan_validator")
                and inc_base != Path(VALIDATOR_PRIVATE_HEADER).name
            ):
                findings.append(Violation(
                    rule=RULE_VALIDATOR_SUBMODULE_OWNERSHIP,
                    path=rel,
                    line=inc_line,
                    symbol=inc_base,
                    message=(
                        "validator module may only include the declaration-only "
                        "litenpu_plan_validator_internal.h private header"
                    ),
                ))
        for violation in scan_validator_no_layout_derivation(rel, texts[rel]):
            findings.append(Violation(
                rule=RULE_VALIDATOR_SUBMODULE_OWNERSHIP,
                path=rel,
                line=int(violation.line),
                symbol=violation.symbol,
                message=f"validator prefix layout-derivation guard: {violation.message}",
            ))

    # 4) Cross-submodule narrow-API discipline. Only the manifest's exact narrow
    # API allowlist (9 APIs) plus the documented shared loader/validator bridge is
    # authorized; header declarations outside the manifest allowlist fail closed.
    section = data.get("validator_submodule_ownership")
    narrow_list = (
        section.get("narrow_api", ()) if isinstance(section, dict) else ()
    )
    narrow_apis = frozenset(str(name) for name in narrow_list)
    declared_apis: set[str] = set()
    header_apis: set[str] = set()
    if private_header_text is not None:
        header_apis = _validator_declared_apis_from_text(private_header_text)
        for api in sorted(header_apis - narrow_apis):
            blanked_header = _validator_blank_preprocessor_lines(
                _strip_c_comments_and_strings(private_header_text)
            )
            match = re.search(rf"\b{re.escape(api)}\s*\(", blanked_header)
            line = (
                blanked_header[:match.start()].count("\n") + 1
                if match is not None else 1
            )
            findings.append(Violation(
                rule=RULE_VALIDATOR_SUBMODULE_OWNERSHIP,
                path=VALIDATOR_PRIVATE_HEADER,
                line=line,
                symbol=api,
                message=(
                    "validator private header prototype is not in the manifest "
                    "narrow_api allowlist"
                ),
            ))
        declared_apis = set(header_apis & narrow_apis)
    else:
        declared_apis = set(narrow_apis)
    header_texts_by_name: dict[str, list[tuple[str, str]]] = {}
    for rel in sorted(header_rels):
        header_texts_by_name.setdefault(Path(rel).name, []).append(
            (rel, texts[rel])
        )
    for hdr_name, bridge_apis in _VALIDATOR_SHARED_BRIDGE_DECLARATIONS.items():
        matching = header_texts_by_name.get(hdr_name, [])
        if matching:
            bridge_declared: set[str] = set()
            for _rel, hdr_text in matching:
                bridge_declared.update(
                    _validator_declared_apis_from_text(hdr_text)
                )
            declared_apis.update(bridge_apis & bridge_declared)
        else:
            # Preserve the pre-existing shared loader/validator bridge declaration
            # when scanning a synthetic tree that only carries the five modules.
            declared_apis.update(bridge_apis)

    module_symbols: dict[str, dict[str, dict[str, Any]]] = {}
    for rel in validator_module_rels:
        module_symbols[rel] = _validator_parse_module_symbols(texts[rel])

    for rel in validator_module_rels:
        parsed_local = module_symbols[rel]
        local_names = (
            set(parsed_local["functions"])
            | set(parsed_local["variables"])
            | set(parsed_local["macros"])
            | set(parsed_local["types"])
        )
        occurrences = _validator_ident_occurrences(texts[rel])
        pp_occurrences = _validator_preprocessor_ident_occurrences(texts[rel])
        seen_refs: set[tuple[str, int, str]] = set()
        for other_rel in validator_module_rels:
            if other_rel == rel:
                continue
            other = module_symbols[other_rel]
            for name, spec in sorted(other["functions"].items()):
                if name in local_names:
                    continue
                for occ_name, occ_line, is_call in occurrences:
                    if occ_name != name:
                        continue
                    key = (name, occ_line, other_rel)
                    if key in seen_refs:
                        continue
                    seen_refs.add(key)
                    if spec["is_static"]:
                        findings.append(Violation(
                            rule=RULE_VALIDATOR_SUBMODULE_OWNERSHIP,
                            path=rel,
                            line=occ_line,
                            symbol=name,
                            message=(
                                "cross-submodule reference to file-local static "
                                f"validator helper {name!r} owned by {other_rel}"
                            ),
                        ))
                    elif name not in declared_apis:
                        findings.append(Violation(
                            rule=RULE_VALIDATOR_SUBMODULE_OWNERSHIP,
                            path=rel,
                            line=occ_line,
                            symbol=name,
                            message=(
                                "undeclared cross-submodule validator call to "
                                f"{name!r} defined in {other_rel}; declare it in "
                                "litenpu_plan_validator_internal.h or an included "
                                "shared internal header"
                            ),
                        ))
            for name, spec in sorted(other["variables"].items()):
                if name in local_names:
                    continue
                for occ_name, occ_line, _is_call in occurrences:
                    if occ_name != name:
                        continue
                    key = (name, occ_line, other_rel)
                    if key in seen_refs:
                        continue
                    seen_refs.add(key)
                    findings.append(Violation(
                        rule=RULE_VALIDATOR_SUBMODULE_OWNERSHIP,
                        path=rel,
                        line=occ_line,
                        symbol=name,
                        message=(
                            "cross-submodule access to private validator state "
                            f"{name!r} owned by {other_rel}"
                        ),
                    ))
            for name in sorted(other["macros"]):
                if name in local_names:
                    continue
                macro_hits = [
                    (occ_name, occ_line)
                    for occ_name, occ_line, _is_call in occurrences
                    if occ_name == name
                ] + [
                    (occ_name, occ_line)
                    for occ_name, occ_line in pp_occurrences
                    if occ_name == name
                ]
                for obs_name, occ_line in macro_hits:
                    key = (obs_name, occ_line, other_rel)
                    if key in seen_refs:
                        continue
                    seen_refs.add(key)
                    findings.append(Violation(
                        rule=RULE_VALIDATOR_SUBMODULE_OWNERSHIP,
                        path=rel,
                        line=occ_line,
                        symbol=obs_name,
                        message=(
                            "cross-submodule reference to private validator macro "
                            f"{obs_name!r} owned by {other_rel}"
                        ),
                    ))
            for name in sorted(other["types"]):
                if name in local_names:
                    continue
                for occ_name, occ_line, _is_call in occurrences:
                    if occ_name != name:
                        continue
                    key = (occ_name, occ_line, other_rel)
                    if key in seen_refs:
                        continue
                    seen_refs.add(key)
                    findings.append(Violation(
                        rule=RULE_VALIDATOR_SUBMODULE_OWNERSHIP,
                        path=rel,
                        line=occ_line,
                        symbol=occ_name,
                        message=(
                            "cross-submodule reference to private validator type "
                            f"{occ_name!r} owned by {other_rel}"
                        ),
                    ))

        # Undeclared validator-private cross calls (including symbols with no definition).
        for occ_name, occ_line, is_call in occurrences:
            if not is_call or not occ_name.startswith("lp_pv_"):
                continue
            if occ_name in local_names:
                continue
            if occ_name in declared_apis:
                continue
            # Skip macro/type-like uses that are not actual calls (already filtered
            # by `is_call`) and avoid duplicate findings for a known other-module
            # definition (handled above).
            defined_in_other = any(
                occ_name in module_symbols[other_rel]["functions"]
                for other_rel in validator_module_rels
                if other_rel != rel
            )
            if defined_in_other and any(
                v.path == rel and v.line == occ_line and v.symbol == occ_name
                for v in findings
            ):
                continue
            findings.append(Violation(
                rule=RULE_VALIDATOR_SUBMODULE_OWNERSHIP,
                path=rel,
                line=occ_line,
                symbol=occ_name,
                message=(
                    "undeclared cross-submodule validator call "
                    f"{occ_name!r}; narrow cross-module APIs must be declared in "
                    "litenpu_plan_validator_internal.h"
                ),
            ))

    return sorted(set(findings), key=lambda v: v.sort_key())


def scan_validator_submodule_ownership(
    repo_root: Path = REPO_ROOT,
    *,
    manifest: dict[str, Any] | None = None,
    stage: str | None = VALIDATOR_SUBMODULE_OWNERSHIP_ACTIVATION,
) -> list[Violation]:
    """Repo-level P8.S4 validator submodule ownership guard (active from P8.S4)."""
    if not ownership_stage_active(stage, VALIDATOR_SUBMODULE_OWNERSHIP_ACTIVATION):
        return []
    return collect_validator_submodule_violations(repo_root, manifest=manifest)


def _ownership_collect_include_graph(root: Path) -> dict[str, list[tuple[int, str]]]:
    """Return repo-relative production driver C/H include edges with line numbers."""
    root = Path(root)
    graph: dict[str, list[tuple[int, str]]] = {}
    driver_root = root / "driver"
    if not driver_root.is_dir():
        return graph
    for path in sorted(driver_root.rglob("*")):
        if not path.is_file() or path.suffix not in (".c", ".h"):
            continue
        rel = path.relative_to(root).as_posix()
        if "/build/" in rel or "/_stage/" in rel:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        graph[rel] = _ownership_extract_includes(text)
    return graph


def _resolve_ownership_include_path(
    graph: dict[str, list[tuple[int, str]]],
    source_rel: str,
    inc: str,
) -> str | None:
    norm = _norm_include(inc).lstrip("./")
    base = Path(norm).name
    source_dir = Path(source_rel).parent
    direct = (source_dir / norm).as_posix()
    for candidate in (direct, f"driver/include/internal/{norm}", f"driver/include/{norm}",
                      f"driver/kernel/include/{norm}", norm):
        if candidate in graph:
            return candidate
    if base:
        candidates = sorted(p for p in graph if Path(p).name == base)
        if len(candidates) == 1:
            return candidates[0]
    return None


def ownership_include_closure_violations(
    root: Path = REPO_ROOT,
    *,
    manifest: dict[str, Any] | None = None,
    stage: str | None = None,
) -> list[dict[str, Any]]:
    """Report transitive include closure reaching a forbidden header (informational report)."""
    data = manifest or OWNERSHIP_MANIFEST
    graph = _ownership_collect_include_graph(Path(root))
    violations: list[dict[str, Any]] = []
    for source_rel in sorted(graph):
        source_group = ownership_owner_group(source_rel) or "unmapped"
        if not ownership_stage_active(stage, "P5.S2"):
            continue
        # BFS over resolved include edges; direct forbidden edges are already violations.
        direct_forbidden_bases = {
            _ownership_header_basename(inc)
            for _lineno, inc in graph[source_rel]
            if (ownership_forbidden_include_reason(source_rel, inc, manifest=data, stage=stage) or (False,))[0]
        }
        queue: list[tuple[str, list[str], int, str]] = []
        for lineno, inc in graph[source_rel]:
            target = _resolve_ownership_include_path(graph, source_rel, inc)
            if target is None:
                continue
            if target == source_rel:
                continue
            queue.append((target, [source_rel, target], lineno, _ownership_header_basename(inc)))
        seen: set[str] = set()
        while queue:
            node, chain, first_line, first_inc = queue.pop(0)
            if node in seen:
                continue
            seen.add(node)
            # Check whether the original source group would forbid this transitive header.
            result = ownership_forbidden_include_reason(
                source_rel, Path(node).name, manifest=data, stage=stage,
                check_restricted=True,
            )
            forbidden = bool(result and result[0])
            if forbidden and Path(node).name not in direct_forbidden_bases:
                violations.append({
                    "path": source_rel,
                    "line": first_line,
                    "include": first_inc,
                    "chain": list(chain),
                    "owner_group": source_group,
                })
                continue
            for _lineno, inc in graph.get(node, ()):
                nxt = _resolve_ownership_include_path(graph, node, inc)
                if nxt is None or nxt in chain:
                    continue
                queue.append((nxt, chain + [nxt], first_line, first_inc))
    unique = {
        (v["path"], v["line"], v["include"], tuple(v["chain"]), v["owner_group"]): v
        for v in violations
    }
    return [unique[k] for k in sorted(unique)]


# Call-chain analysis (P6.S4 active; computed from P5.S2 as information/baseline) -------------------

_OWNERSHIP_CALL_KEYWORDS = frozenset({
    "if", "for", "while", "switch", "case", "return", "else", "do", "sizeof",
    "typeof", "__typeof__", "_Alignof", "alignof", "offsetof", "defined",
    # C declaration/type keywords are never direct callees (they can precede a
    # syntactic `(` in declarations such as `int (*fn)(void)`).
    "auto", "bool", "char", "const", "double", "enum", "extern", "float",
    "inline", "int", "long", "register", "restrict", "short", "signed",
    "static", "struct", "typedef", "union", "unsigned", "void", "volatile",
    "_Bool", "_Static_assert", "static_assert", "__attribute__",
    "__extension__", "asm", "__asm__",
})


def _ownership_call_tier(rel_path: str, manifest: dict[str, Any]) -> int:
    path = Path(rel_path).as_posix()
    tiers = manifest.get("call_chain_tier_files", {})
    for tier, files in tiers.items():
        if path in files:
            return int(tier)
    if path.startswith("driver/backends/"):
        return 3
    if path.startswith("driver/common/"):
        return 2
    if path.startswith("driver/kernel/"):
        return 3
    return 2


def _ownership_collect_header_inline_symbols(root: Path) -> frozenset[str]:
    """Collect production function names defined in driver headers.

    This covers both `static inline` helpers and the few shared implementation
    headers (for example `litenpu_pool_impl.h`) that define out-of-line helpers
    included by common `.c` modules. Those names are known resolved symbols, not
    unresolved external calls, for the representative call-chain audit.
    """
    root = Path(root)
    symbols: set[str] = set()
    driver_root = root / "driver"
    if not driver_root.is_dir():
        return frozenset()
    for path in sorted(driver_root.rglob("*.h")):
        rel = path.relative_to(root).as_posix()
        if "/build/" in rel or "/_stage/" in rel:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        raw = _strip_c_comments_and_strings(text)
        blanked = _blank_c_preprocessor_lines(raw)
        for name, _is_static, _line, _body_start, _body_end in _c_function_definitions(blanked):
            symbols.add(name)
        # Keep the explicit static-inline regex as a fallback for unusual
        # declarations the generic top-level definition scanner may skip.
        for match in re.finditer(
            r"\bstatic\s+inline\b[^;{}()]*?\b([A-Za-z_][A-Za-z0-9_]*)\s*\("
            r"[^;{}]*\)\s*\{",
            raw,
        ):
            symbols.add(match.group(1))
    return frozenset(symbols)


def _ownership_collect_call_graph(
    root: Path = REPO_ROOT,
    *,
    manifest: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build production C function definition/call graph for call-chain metrics."""
    data = manifest or OWNERSHIP_MANIFEST
    root = Path(root)
    defs: dict[str, list[dict[str, Any]]] = {}
    file_defs: dict[str, list[dict[str, Any]]] = {}
    driver_root = root / "driver"
    if not driver_root.is_dir():
        return {"defs": defs, "file_defs": file_defs}
    for path in sorted(driver_root.rglob("*.c")):
        rel = path.relative_to(root).as_posix()
        if rel.startswith("driver/kernel/"):
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        stripped = _strip_c_comments_and_strings(text)
        blanked = _blank_c_preprocessor_lines(stripped)
        tokens = _c_tokenize_ownership(blanked)
        token_offsets = [t[2] for t in tokens]
        spans = _c_function_definitions(blanked)
        tier = _ownership_call_tier(rel, data)
        # Local/parameter function-pointer names (`(*fn)(...)`) are invoked
        # indirectly; they are not unresolved direct symbol calls.
        indirect_fp_names: set[str] = set()
        for idx in range(len(tokens) - 3):
            if (
                tokens[idx][1] == "("
                and tokens[idx + 1][1] == "*"
                and tokens[idx + 2][0] == "ident"
                and tokens[idx + 3][1] == ")"
            ):
                indirect_fp_names.add(tokens[idx + 2][1])
        for name, is_static, line, body_start, body_end in spans:
            calls: list[dict[str, Any]] = []
            # Tokenize only body tokens for call extraction.
            b_lo = bisect.bisect_left(token_offsets, body_start)
            b_hi = bisect.bisect_left(token_offsets, body_end)
            body_tokens = tokens[b_lo:b_hi]
            for idx, tok in enumerate(body_tokens):
                if tok[0] != "ident" or tok[1] in _OWNERSHIP_CALL_KEYWORDS:
                    continue
                if tok[1].isupper() or tok[1].startswith("LITENPU_"):
                    continue
                # Direct call: identifier `(`. Calls may appear after `(` or `)`
                # (conditions, parens, `(void)` expressions); only member calls
                # (`->`/`.`) and known indirect function-pointer variables are skipped.
                if idx + 1 < len(body_tokens) and body_tokens[idx + 1][1] == "(":
                    prev = body_tokens[idx - 1][1] if idx > 0 else None
                    if prev in ("->", "."):
                        continue
                    if tok[1] in indirect_fp_names:
                        continue
                    # Function-pointer declaration type prefix:
                    # `ret_type (*name)(args)` must not be read as a call to
                    # `ret_type(...)`.
                    if (
                        idx + 5 < len(body_tokens)
                        and body_tokens[idx + 1][1] == "("
                        and body_tokens[idx + 2][1] == "*"
                        and body_tokens[idx + 3][0] == "ident"
                        and body_tokens[idx + 4][1] == ")"
                        and body_tokens[idx + 5][1] == "("
                    ):
                        continue
                    calls.append({
                        "callee": tok[1],
                        "line": tok[3],
                        "kind": "direct",
                        "indirect": None,
                    })
            # Detect `dev->ops->...(` / `...->kops->...(` / `kops->...(` leaf markers.
            for idx in range(len(body_tokens) - 3):
                if (
                    body_tokens[idx + 1][1] == "->"
                    and body_tokens[idx + 2][1] in ("ops", "kops")
                    and body_tokens[idx + 3][1] == "->"
                ):
                    if idx + 5 < len(body_tokens) and body_tokens[idx + 4][0] == "ident" and body_tokens[idx + 5][1] == "(":
                        calls.append({
                            "callee": f"backend_ops->{body_tokens[idx + 4][1]}",
                            "line": body_tokens[idx + 4][3],
                            "kind": "backend_ops",
                            "indirect": None,
                        })
            for idx in range(len(body_tokens) - 1):
                if (
                    body_tokens[idx][1] == "kops"
                    and body_tokens[idx + 1][1] == "->"
                    and idx + 3 < len(body_tokens)
                    and body_tokens[idx + 2][0] == "ident"
                    and body_tokens[idx + 3][1] == "("
                ):
                    calls.append({
                        "callee": f"kops->{body_tokens[idx + 2][1]}",
                        "line": body_tokens[idx + 2][3],
                        "kind": "backend_ops",
                        "indirect": None,
                    })
            # Direct `ops->field(...)` on a locally named backend-ops table.
            for idx in range(len(body_tokens) - 3):
                if (
                    body_tokens[idx][1] == "ops"
                    and body_tokens[idx + 1][1] == "->"
                    and (idx == 0 or body_tokens[idx - 1][1] != ">")
                    and body_tokens[idx + 2][0] == "ident"
                    and body_tokens[idx + 3][1] == "("
                ):
                    calls.append({
                        "callee": f"backend_ops->{body_tokens[idx + 2][1]}",
                        "line": body_tokens[idx + 2][3],
                        "kind": "backend_ops",
                        "indirect": None,
                    })
            # Deduplicate calls by callee/line/kind.
            unique_calls = {
                (c["callee"], c["line"], c["kind"]): c for c in calls
            }
            entry = {
                "name": name,
                "path": rel,
                "line": line,
                "tier": tier,
                "is_static": is_static,
                "calls": [unique_calls[k] for k in sorted(unique_calls)],
            }
            defs.setdefault(name, []).append(entry)
            file_defs.setdefault(rel, []).append(entry)
    for name in defs:
        defs[name].sort(key=lambda d: (d["path"], d["line"], d["name"]))
    return {"defs": defs, "file_defs": file_defs}


def analyze_ownership_call_chains(
    root: Path = REPO_ROOT,
    *,
    manifest: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute representative public-entry call chains, hops, bypasses, and unresolved calls."""
    import heapq  # stdlib; local import keeps module top imports unchanged
    data = manifest or OWNERSHIP_MANIFEST
    graph = _ownership_collect_call_graph(root, manifest=data)
    defs: dict[str, list[dict[str, Any]]] = graph["defs"]
    header_inline_symbols = _ownership_collect_header_inline_symbols(root)
    entries_required = data.get("call_chain_representative_entries", ())
    entry_defs: dict[str, dict[str, Any]] = {}
    for name in entries_required:
        candidates = [d for d in defs.get(name, []) if d["tier"] == 0]
        if candidates:
            entry_defs[name] = sorted(candidates, key=lambda d: (d["path"], d["line"]))[0]
    call_chains: list[dict[str, Any]] = []
    unresolved: dict[tuple[Any, ...], dict[str, Any]] = {}
    direct_bypass = 0
    max_hops = 0
    for entry_name in sorted(entries_required):
        edef = entry_defs.get(entry_name)
        if edef is None:
            call_chains.append({
                "entry": entry_name,
                "chain": [],
                "hops": 0,
                "complete": False,
            })
            unresolved[(entry_name, "<missing>", "<entry>", "<none>", 0, ())] = {
                "entry": entry_name,
                "caller": "<missing>",
                "callee": "<entry>",
                "path": "<none>",
                "line": 0,
                "chain": [],
                "reason": "representative_entry_not_found",
            }
            continue
        # Direct bypass check on the representative entry function itself.
        for call in edef["calls"]:
            callee = call["callee"]
            if call["kind"] == "backend_ops":
                direct_bypass += 1
                continue
            targets = defs.get(callee, [])
            if not targets:
                continue
            same_file = [d for d in targets if d["path"] == edef["path"]]
            target = (same_file or targets)[0]
            if target["tier"] >= 2:
                direct_bypass += 1
        # Dijkstra over call graph; prefer any reachable Tier3 leaf, else terminal Tier2 leaf.
        # Candidate key: (cost, hops, leaf_symbol_tuple, chain_index_seq).
        best_by_class: dict[int, tuple[int, int, tuple[str, ...], tuple[str, ...], list[dict[str, Any]]]] = {}
        best_incomplete_leaf: tuple[int, int, tuple[str, ...], tuple[str, ...], list[dict[str, Any]]] | None = None
        start_chain = [edef]
        pq: list[tuple[int, int, tuple[str, ...], int, list[dict[str, Any]]]] = []
        counter = 0
        heapq.heappush(pq, (0, 0, (edef["name"],), counter, start_chain))
        best_seen: dict[tuple[str, str], tuple[int, int]] = {(edef["path"], edef["name"]): (0, 0)}
        while pq:
            cost, hops, tie, _cid, chain = heapq.heappop(pq)
            cur = chain[-1]
            cur_tier = int(cur.get("tier", 2))
            cur_key = (cur["path"], cur["name"])
            if best_seen.get(cur_key, (0, 0)) < (cost, hops):
                continue
            resolved_children: list[tuple[dict[str, Any], bool]] = []
            unresolved_external: list[str] = []
            for call in cur["calls"]:
                callee = call["callee"]
                if call["kind"] == "backend_ops":
                    resolved_children.append(({
                        "name": callee,
                        "path": cur["path"],
                        "line": call["line"],
                        "tier": 3,
                        "backend_leaf": True,
                    }, True))
                    continue
                targets = defs.get(callee, [])
                if not targets:
                    if callee in header_inline_symbols:
                        # Header-defined helper (static inline or shared impl
                        # header): a known resolved symbol, not an unresolved
                        # external call.
                        continue
                    if callee and not callee.startswith(("backend_ops", "kops")) and not callee.startswith("__"):
                        unresolved_key = (
                            entry_name, cur["name"], callee, cur["path"], call["line"],
                            tuple(c.get("symbol", c.get("name", "")) for c in chain),
                        )
                        unresolved.setdefault(unresolved_key, {
                            "entry": entry_name,
                            "caller": cur["name"],
                            "callee": callee,
                            "path": cur["path"],
                            "line": call["line"],
                            "chain": [c.get("symbol", c.get("name", "")) for c in chain],
                            "reason": "unresolved_symbol",
                        })
                        unresolved_external.append(callee)
                    continue
                same_file = [d for d in targets if d["path"] == cur["path"]]
                target = sorted(same_file or targets, key=lambda d: (d["path"], d["line"], d["name"]))[0]
                resolved_children.append((target, False))
            is_terminal = not resolved_children
            if cur_tier == 3:
                leaf_key = tuple(c["name"] for c in chain)
                candidate = (cost, hops, leaf_key, leaf_key, list(chain))
                prev = best_by_class.get(3)
                if prev is None or candidate[:3] < prev[:3]:
                    best_by_class[3] = candidate
                continue
            if cur_tier == 2 and is_terminal:
                leaf_key = tuple(c["name"] for c in chain)
                candidate = (cost, hops, leaf_key, leaf_key, list(chain))
                if unresolved_external:
                    # A Tier2 call with no resolved children but unresolved external/non-ops
                    # callees is not a proven leaf; keep it only as an incomplete fallback.
                    if best_incomplete_leaf is None or candidate[:3] < best_incomplete_leaf[:3]:
                        best_incomplete_leaf = candidate
                else:
                    prev = best_by_class.get(2)
                    if prev is None or candidate[:3] < prev[:3]:
                        best_by_class[2] = candidate
                continue
            if cur_tier == 0 and is_terminal:
                # A representative entry with no resolved callees is incomplete.
                continue
            for child, is_backend_leaf in resolved_children:
                child_tier = int(child.get("tier", 2))
                edge_cost = 0 if child_tier == cur_tier else 1
                new_cost = cost + edge_cost
                new_hops = hops + edge_cost
                if is_backend_leaf:
                    new_chain = chain + [child]
                    leaf_key = tuple(c["name"] for c in new_chain)
                    candidate = (new_cost, new_hops, leaf_key, leaf_key, new_chain)
                    prev = best_by_class.get(3)
                    if prev is None or candidate[:3] < prev[:3]:
                        best_by_class[3] = candidate
                    continue
                child_key = (child["path"], child["name"])
                if any(c["path"] == child["path"] and c["name"] == child["name"] for c in chain):
                    continue
                prev_best = best_seen.get(child_key)
                if prev_best is not None and (new_cost, new_hops) >= prev_best:
                    continue
                best_seen[child_key] = (new_cost, new_hops)
                counter += 1
                heapq.heappush(
                    pq, (new_cost, new_hops, tie + (child["name"],), counter, chain + [child])
                )
        best_leaf = best_by_class.get(3) or best_by_class.get(2)
        leaf_complete = best_leaf is not None
        if best_leaf is None:
            best_leaf = best_incomplete_leaf
        if best_leaf is None:
            call_chains.append({
                "entry": entry_name,
                "chain": [{
                    "symbol": edef["name"],
                    "tier": edef["tier"],
                    "path": edef["path"],
                    "line": edef["line"],
                }],
                "hops": 0,
                "complete": False,
            })
            continue
        best_cost, best_hops, _leaf_key, _seq, chain_defs = best_leaf
        chain_records = [{
            "symbol": d["name"],
            "tier": int(d.get("tier", 2)),
            "path": d["path"],
            "line": int(d.get("line", 0)),
        } for d in chain_defs]
        final_tier = int(chain_defs[-1].get("tier", 2))
        complete = bool(leaf_complete and (final_tier >= 2))
        # Any unresolved non-ops/external symbol encountered on a function of
        # the selected representative chain (before reaching the Tier2/Tier3
        # leaf) makes that representative chain incomplete. Unresolved symbols
        # only in non-representative auxiliary branches remain informational in
        # `unresolved_calls`.
        chain_node_keys = {
            (d["path"], d["name"])
            for d in chain_defs
            if not d.get("backend_leaf")
        }
        on_chain_unresolved = any(
            rec["entry"] == entry_name
            and (rec["path"], rec["caller"]) in chain_node_keys
            for rec in unresolved.values()
        )
        if on_chain_unresolved:
            complete = False
        call_chains.append({
            "entry": entry_name,
            "chain": chain_records,
            "hops": int(best_cost),
            "complete": complete,
        })
        if best_cost > max_hops:
            max_hops = int(best_cost)
    unresolved_list = [unresolved[k] for k in sorted(unresolved)]
    return {
        "call_chains": sorted(call_chains, key=lambda c: c["entry"]),
        "max_public_to_leaf_hops": max_hops,
        "direct_bypass_calls": direct_bypass,
        "unresolved_calls": unresolved_list,
    }


def ownership_forwarding_only_wrapper_findings(
    root: Path = REPO_ROOT,
    *,
    manifest: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Report unallowlisted forwarding-only wrappers on representative call chains.

    Public Tier0 entry thin-shell wrappers (`litenpu_context_*`/`litenpu_session_*`)
    are expected by design. Any other chain node whose entire body is a single
    direct call/return-forward to another production function is a forwarding-only
    wrapper layer; existing meaningful adapter wrappers are explicitly allowlisted
    in `OWNERSHIP_MANIFEST["call_chain_forwarding_wrapper_allowlist"]`.
    """
    data = manifest or OWNERSHIP_MANIFEST
    root = Path(root)
    allowlist = frozenset(data.get("call_chain_forwarding_wrapper_allowlist", ()))
    analysis = analyze_ownership_call_chains(root, manifest=data)
    findings: list[dict[str, Any]] = []
    body_cache: dict[str, list[tuple[str, int, int, int]]] = {}
    for chain in analysis["call_chains"]:
        nodes = chain.get("chain", [])
        for index, node in enumerate(nodes[1:], start=1):
            if int(node.get("tier", 2)) >= 3:
                continue
            symbol = node["symbol"]
            if symbol in allowlist:
                continue
            rel = node["path"]
            if rel not in body_cache:
                try:
                    raw = (root / rel).read_text(encoding="utf-8")
                except (OSError, UnicodeDecodeError):
                    body_cache[rel] = []
                else:
                    stripped = _blank_c_preprocessor_lines(
                        _strip_c_comments_and_strings(raw)
                    )
                    body_cache[rel] = list(_c_function_definitions(stripped))
            candidate_defs = [
                d for d in body_cache[rel] if d[0] == symbol
            ]
            if not candidate_defs:
                continue
            exact = [d for d in candidate_defs if d[2] == int(node.get("line", 0))]
            name, _is_static, line, body_start, body_end = (
                exact[0] if exact else candidate_defs[0]
            )
            try:
                raw = (root / rel).read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                continue
            stripped = _blank_c_preprocessor_lines(
                _strip_c_comments_and_strings(raw)
            )
            body = stripped[body_start:body_end].strip()
            match = re.fullmatch(
                r"(?:return\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*\([^{};]*\)\s*;?",
                body,
                re.S,
            )
            if not match:
                continue
            findings.append({
                "entry": chain["entry"],
                "path": rel,
                "line": int(line),
                "symbol": symbol,
                "target": match.group(1),
            })
    unique = {
        (f["entry"], f["path"], f["line"], f["symbol"], f["target"]): f
        for f in findings
    }
    return [unique[k] for k in sorted(unique)]


# Session shell scanner (P5.S3; RULE_SESSION_SHELL_OWNERSHIP) --------------------------------------

_SESSION_SHELL_FIELD_ALLOWLIST = SESSION_SHELL_FIELD_ALLOWLIST
_SESSION_SHELL_ALLOWED_FILES = SESSION_SHELL_ALLOWED_FILES

_SHELL_C_KEYWORDS = frozenset({
    "if", "else", "for", "while", "do", "switch", "case", "default", "break",
    "continue", "return", "goto", "sizeof", "typeof", "_Alignof", "alignof",
    "_Static_assert", "static_assert", "struct", "union", "enum", "typedef",
    "const", "volatile", "restrict", "static", "extern", "inline", "register",
})

_SHELL_HANDLE_DECL_RE = re.compile(
    r"\b(?:const\s+)?(?:struct\s+(?:litenpu_session|litenpu_context)|"
    r"(?:litenpu_session_t|litenpu_context_t))\s*(?:const\s+)?"
    r"((?:\*\s*)?[A-Za-z_][A-Za-z0-9_]*(?:\s*,\s*(?:\*\s*)?[A-Za-z_][A-Za-z0-9_]*)*)"
)
_SHELL_CAST_ASSIGN_RE = re.compile(
    r"\b([A-Za-z_][A-Za-z0-9_]*)\s*=\s*\(\s*(?:const\s+)?"
    r"(?:struct\s+(?:litenpu_session|litenpu_context)|"
    r"(?:litenpu_session_t|litenpu_context_t))\s*(?:\*\s*)?\)"
)
_SHELL_SIMPLE_ASSIGN_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*=\s*([A-Za-z_][A-Za-z0-9_]*)\s*;")
_SHELL_FORBIDDEN_STATE_FIELDS = frozenset({
    "ops", "hooks", "backend", "bctx", "scheduler", "runner",
})
_SHELL_ARRAY_DECL_RE = re.compile(
    r"(?:^|[;{}\n])\s*(?:(?:static|const|volatile|unsigned|signed)\s+)*"
    r"(?:char|short|int|long|float|double|size_t|ssize_t|bool|"
    r"u?int(?:8|16|32|64)_t|[A-Za-z_][A-Za-z0-9_]*_t|"
    r"struct\s+[A-Za-z_][A-Za-z0-9_]*)\s+(?:\*\s*)?"
    r"([A-Za-z_][A-Za-z0-9_]*)\s*\[",
    re.MULTILINE,
)


def _session_shell_line_at(text: str, offset: int) -> int:
    return text.count("\n", 0, max(0, offset)) + 1


def _session_shell_logical_macros(comment_free: str) -> list[tuple[int, str, bool, str]]:
    """Return `(start_line, name, func_like, body)` for every `#define` logical line."""
    physical = comment_free.splitlines()
    logical: list[tuple[int, str]] = []
    idx = 0
    while idx < len(physical):
        start_line = idx + 1
        buf = physical[idx]
        while buf.endswith("\\") and idx + 1 < len(physical):
            buf = buf[:-1] + " "
            idx += 1
            buf += physical[idx]
        logical.append((start_line, buf))
        idx += 1
    defines: list[tuple[int, str, bool, str]] = []
    for start_line, line in logical:
        match = re.match(
            r"^\s*#\s*define[ \t]+([A-Za-z_][A-Za-z0-9_]*)(\([^)]*\))?(.*)$",
            line,
        )
        if not match:
            continue
        defines.append((
            start_line,
            match.group(1),
            bool(match.group(2)),
            match.group(3).strip(),
        ))
    return defines


def _session_shell_header_function_bodies(
    blanked: str,
) -> list[tuple[str, int, int, int]]:
    """Return `(name, name_offset, body_start, body_end)` for header function definitions."""
    bodies: list[tuple[str, int, int, int]] = []
    fn_re = re.compile(
        r"(?m)^[ \t]*(?:static\s+inline\s+|inline\s+|static\s+)?"
        r"[A-Za-z_][A-Za-z0-9_ \t\*]*?\b"
        r"([A-Za-z_][A-Za-z0-9_]*)\s*\([^;{}]*\)\s*\{"
    )
    for match in fn_re.finditer(blanked):
        name = match.group(1)
        if name in _SHELL_C_KEYWORDS:
            continue
        open_brace = blanked.find("{", match.end() - 1)
        depth = 0
        close = None
        for pos in range(open_brace, len(blanked)):
            ch = blanked[pos]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    close = pos
                    break
        if close is not None:
            bodies.append((name, match.start(1), open_brace + 1, close))
    return bodies


def _scan_session_shell_handle_fields(
    rel: str,
    blanked: str,
    findings: list[Violation],
) -> None:
    handle_vars: set[str] = set()
    for match in _SHELL_HANDLE_DECL_RE.finditer(blanked):
        for chunk in match.group(1).split(","):
            ident = re.search(r"[A-Za-z_][A-Za-z0-9_]*", chunk)
            if ident:
                handle_vars.add(ident.group(0))
    for match in _SHELL_CAST_ASSIGN_RE.finditer(blanked):
        handle_vars.add(match.group(1))
    for _ in range(4):
        changed = False
        for match in _SHELL_SIMPLE_ASSIGN_RE.finditer(blanked):
            lhs, rhs = match.group(1), match.group(2)
            if rhs in handle_vars and lhs not in handle_vars:
                handle_vars.add(lhs)
                changed = True
        if not changed:
            break
    if not handle_vars:
        return
    patterns = (
        re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*->\s*([A-Za-z_][A-Za-z0-9_]*)"),
        re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\.\s*([A-Za-z_][A-Za-z0-9_]*)"),
        re.compile(r"\(\s*\*\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)\s*\.\s*([A-Za-z_][A-Za-z0-9_]*)"),
    )
    for pattern in patterns:
        for match in pattern.finditer(blanked):
            base, field = match.group(1), match.group(2)
            if base not in handle_vars:
                continue
            if field in SESSION_SHELL_FIELD_ALLOWLIST:
                continue
            findings.append(Violation(
                rule=RULE_SESSION_SHELL_OWNERSHIP,
                path=rel,
                line=_session_shell_line_at(blanked, match.start()),
                symbol=field,
                message=(
                    f"session/context handle {base} accesses non-whitelisted field "
                    f"'{field}'; allowed fields: {sorted(SESSION_SHELL_FIELD_ALLOWLIST)}"
                ),
            ))


def scan_session_shell_ownership(
    repo_root: Path = REPO_ROOT,
    *,
    strict: bool = True,
    stage: str = "P5.S3",
    manifest: dict[str, Any] | None = None,
) -> list[Violation]:
    """Scan Session/Context shell files for field whitelist, macro, and ownership violations."""
    root = Path(repo_root)
    findings: list[Violation] = []
    if not ownership_stage_active(stage, "P5.S3"):
        return []
    data = manifest or OWNERSHIP_MANIFEST
    for message in _session_shell_manifest_failures(data):
        findings.append(Violation(
            rule=RULE_SESSION_SHELL_OWNERSHIP,
            path="tools/check_layers.py",
            line=1,
            symbol="session_shell",
            message=f"session shell ownership manifest: {message}",
        ))

    scan_rel_paths: set[str] = set()
    for base_dir in ("driver/common", "driver/include/internal"):
        directory = root / base_dir
        if not directory.is_dir():
            continue
        for path in sorted(directory.iterdir()):
            if not path.is_file() or path.suffix not in (".c", ".h"):
                continue
            name = path.name
            rel = path.relative_to(root).as_posix()
            if name.startswith("litenpu_session"):
                if strict and rel not in SESSION_SHELL_ALLOWED_FILES:
                    if name == "litenpu_session_internal.h":
                        message = (
                            "session shell ownership: litenpu_session_internal.h must be "
                            "deleted at P5.S3; only litenpu_session.c and "
                            "litenpu_session.h are allowed"
                        )
                    else:
                        message = (
                            "session shell ownership: only litenpu_session.c and "
                            f"litenpu_session.h are allowed; forbidden session file {name}"
                        )
                    findings.append(Violation(
                        rule=RULE_SESSION_SHELL_OWNERSHIP,
                        path=rel,
                        line=1,
                        symbol=name,
                        message=message,
                    ))
                scan_rel_paths.add(rel)
            elif name.startswith("litenpu_context"):
                scan_rel_paths.add(rel)

    # Detect handle definitions relocated outside the shell files (evasion of the field scan).
    for base_dir in ("driver/common", "driver/include/internal"):
        directory = root / base_dir
        if not directory.is_dir():
            continue
        for path in sorted(directory.iterdir()):
            if not path.is_file() or path.suffix not in (".c", ".h"):
                continue
            rel = path.relative_to(root).as_posix()
            if rel in scan_rel_paths:
                continue
            try:
                text = path.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                continue
            for definition in parse_c_struct_definitions(text):
                tag = definition["tag"]
                typedef = definition["typedef"]
                if tag in ("litenpu_session", "litenpu_context") or typedef in (
                    "litenpu_session_t", "litenpu_context_t"
                ):
                    canonical = tag if tag in ("litenpu_session", "litenpu_context") else typedef[:-2]
                    findings.append(Violation(
                        rule=RULE_SESSION_SHELL_OWNERSHIP,
                        path=rel,
                        line=int(definition["line"]),
                        symbol=canonical,
                        message=(
                            f"session/context handle struct {canonical} must be defined "
                            "in its shell header, not outside the shell files"
                        ),
                    ))

    for rel in sorted(scan_rel_paths):
        path = root / rel
        if not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        stripped = _strip_c_comments_and_strings(text)
        comment_free = _strip_c_comments_keep_strings(text)
        blanked = _blank_c_preprocessor_lines(stripped)

        # 1) Macro bans: no function-like macros; object-like macros only include guards/pure constants.
        for start_line, name, func_like, body in _session_shell_logical_macros(comment_free):
            if func_like:
                findings.append(Violation(
                    rule=RULE_SESSION_SHELL_OWNERSHIP,
                    path=rel,
                    line=int(start_line),
                    symbol=name,
                    message=(
                        "session shell must not define function-like forwarding macros "
                        f"({name})"
                    ),
                ))
                continue
            if not body:
                # Include guard / feature guard (empty replacement).
                continue
            reasons: list[str] = []
            if "->" in body:
                reasons.append("field access '->'")
            if "." in body:
                reasons.append("field access/member '.'")
            if "##" in body or "#" in body:
                reasons.append("token-paste/stringize operator")
            if re.search(r"\b[A-Za-z_][A-Za-z0-9_]*\s*\(", body):
                reasons.append("call expression")
            if "\\" in body:
                reasons.append("stray line-continuation/escape")
            idents = sorted(set(re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", body)))
            lower_idents = [
                ident for ident in idents
                if not re.fullmatch(r"[A-Z][A-Z0-9_]*", ident)
            ]
            if lower_idents:
                reasons.append(f"non-constant identifier(s) {lower_idents}")
            if reasons:
                findings.append(Violation(
                    rule=RULE_SESSION_SHELL_OWNERSHIP,
                    path=rel,
                    line=int(start_line),
                    symbol=name,
                    message=(
                        "session shell object-like macro must be an include guard or pure "
                        "constant: " + "; ".join(reasons)
                    ),
                ))

        # 2) Handle struct field whitelist (exact whitelist; context bound IO/batch storage forbidden).
        definitions = parse_c_struct_definitions(text)
        for definition in definitions:
            tag = definition["tag"]
            typedef = definition["typedef"]
            canonical = ""
            if tag in ("litenpu_session", "litenpu_context"):
                canonical = tag
            elif typedef in ("litenpu_session_t", "litenpu_context_t"):
                canonical = typedef[:-2]
            if canonical:
                bad = sorted(set(definition["fields"]) - SESSION_SHELL_FIELD_ALLOWLIST)
                if bad:
                    message = (
                        f"session/context handle struct {canonical} has non-whitelisted "
                        f"field(s): {bad}; allowed fields: "
                        f"{sorted(SESSION_SHELL_FIELD_ALLOWLIST)}"
                    )
                    if canonical == "litenpu_context":
                        bound = sorted(set(bad) & _CONTEXT_BOUND_IO_BATCH_FIELDS)
                        if bound:
                            message += (
                                f"; context bound IO/batch storage {bound} belongs to "
                                "exec_io/exec_async"
                            )
                    findings.append(Violation(
                        rule=RULE_SESSION_SHELL_OWNERSHIP,
                        path=rel,
                        line=int(definition["line"]),
                        symbol=canonical,
                        message=message,
                    ))
            elif Path(rel).name.startswith("litenpu_context"):
                bound = sorted(
                    set(definition["fields"]) & _CONTEXT_BOUND_IO_BATCH_FIELDS
                )
                if bound:
                    findings.append(Violation(
                        rule=RULE_SESSION_SHELL_OWNERSHIP,
                        path=rel,
                        line=int(definition["line"]),
                        symbol=str(definition["typedef"] or definition["tag"] or "context_state"),
                        message=(
                            "context bound IO/batch storage fields "
                            f"{bound} may only live in exec_io/exec_async"
                        ),
                    ))

        # 3) Handle field access check on shell handle-typed variables.
        _scan_session_shell_handle_fields(rel, blanked, findings)

        # 4) Business loops/state caches/error buffers/runner creation/direct engine calls.
        function_bodies: list[tuple[str, int, int, int]] = []
        if rel.endswith(".c"):
            for fname, _is_static, line, body_start, body_end in _c_function_definitions(blanked):
                function_bodies.append((fname, line, body_start, body_end))
        else:
            function_bodies.extend(_session_shell_header_function_bodies(blanked))

        if rel.endswith(".c"):
            for match in re.finditer(r"\bstatic\b", blanked):
                findings.append(Violation(
                    rule=RULE_SESSION_SHELL_OWNERSHIP,
                    path=rel,
                    line=_session_shell_line_at(blanked, match.start()),
                    symbol="static",
                    message="session shell must not define static/state-cache storage",
                ))
            for definition in definitions:
                local_symbol = definition["tag"] or definition["typedef"] or "struct"
                findings.append(Violation(
                    rule=RULE_SESSION_SHELL_OWNERSHIP,
                    path=rel,
                    line=int(definition["line"]),
                    symbol=local_symbol,
                    message=(
                        "session shell implementation must not define state structs "
                        f"({local_symbol})"
                    ),
                ))

        for fname, fn_line, body_start, body_end in function_bodies:
            body = blanked[body_start:body_end]
            allow_loop_check = (not rel.endswith(".h")) or fname.startswith(
                ("litenpu_session_", "litenpu_context_")
            )
            if allow_loop_check:
                for match in re.finditer(r"\b(for|while)\s*\(", body):
                    line = _session_shell_line_at(blanked, body_start + match.start())
                    findings.append(Violation(
                        rule=RULE_SESSION_SHELL_OWNERSHIP,
                        path=rel,
                        line=line,
                        symbol=match.group(1),
                        message=(
                            f"session shell function {fname} must not contain business loops "
                            f"({match.group(1)})"
                        ),
                    ))
            for match in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(", body):
                callee = match.group(1)
                if callee in _SHELL_C_KEYWORDS:
                    continue
                if callee.startswith("litenpu_exec_core_") or callee == "litenpu_drv_memzero":
                    continue
                line = _session_shell_line_at(blanked, body_start + match.start())
                if callee.startswith((
                    "litenpu_runner_", "litenpu_scheduler_", "litenpu_executor_",
                    "litenpu_rt_", "litenpu_runtime_", "litenpu_bo_", "litenpu_pool_",
                    "backend_", "litenpu_backend_", "litenpu_device_",
                )):
                    message = (
                        "session shell must not directly call runner/scheduler/backend/"
                        f"engine helper {callee}()"
                    )
                else:
                    message = (
                        "session shell must only explicitly forward to litenpu_exec_core_* "
                        f"(forbidden call {callee}())"
                    )
                findings.append(Violation(
                    rule=RULE_SESSION_SHELL_OWNERSHIP,
                    path=rel,
                    line=line,
                    symbol=callee,
                    message=message,
                ))
            for match in re.finditer(
                r"\b[A-Za-z_][A-Za-z0-9_]*\s*->\s*(ops|hooks|backend|bctx|scheduler|runner)\b",
                body,
            ):
                line = _session_shell_line_at(blanked, body_start + match.start())
                findings.append(Violation(
                    rule=RULE_SESSION_SHELL_OWNERSHIP,
                    path=rel,
                    line=line,
                    symbol=match.group(1),
                    message=(
                        "session shell must not access runner/scheduler/backend state "
                        f"directly (->{match.group(1)})"
                    ),
                ))
            for match in _SHELL_ARRAY_DECL_RE.finditer(body):
                name = match.group(1)
                line = _session_shell_line_at(blanked, body_start + match.start())
                detail = (
                    "error buffer" if ("err" in name.lower() or name == "last_error")
                    else "local state cache/buffer"
                )
                findings.append(Violation(
                    rule=RULE_SESSION_SHELL_OWNERSHIP,
                    path=rel,
                    line=line,
                    symbol=name,
                    message=f"session shell must not declare {detail} arrays ({name})",
                ))
            # Catch explicit member/dot calls on any receiver (e.g. dev->ops->submit()).
            if not rel.endswith(".h"):
                for match in re.finditer(
                    r"->\s*(?:ops\s*->\s*)?([A-Za-z_][A-Za-z0-9_]*)\s*\(",
                    body,
                ):
                    callee = match.group(1)
                    if callee.startswith("litenpu_exec_core_"):
                        continue
                    line = _session_shell_line_at(blanked, body_start + match.start())
                    findings.append(Violation(
                        rule=RULE_SESSION_SHELL_OWNERSHIP,
                        path=rel,
                        line=line,
                        symbol=callee,
                        message=(
                            "session shell must not invoke backend/scheduler/runner methods "
                            f"directly (->{callee}())"
                        ),
                    ))

        # 5) Necessary-not-sufficient session shell size check (<=150 lines).
        if strict and rel == "driver/common/litenpu_session.c":
            line_count = len(text.splitlines())
            if line_count > SESSION_SHELL_MAX_SESSION_LINES:
                findings.append(Violation(
                    rule=RULE_SESSION_SHELL_OWNERSHIP,
                    path=rel,
                    line=line_count,
                    symbol="litenpu_session.c",
                    message=(
                        "session shell source must be <="
                        f"{SESSION_SHELL_MAX_SESSION_LINES} lines (actual {line_count})"
                    ),
                ))
    return sorted(set(findings), key=lambda v: v.sort_key())


# Single per-core error/diag owner scanner (P5.S4; RULE_SINGLE_ERROR_DIAG_OWNER) --------------------

_DIAG_PUBLIC_TYPE = SINGLE_ERROR_DIAG_OWNER_PUBLIC_DIAG_TYPE
_DIAG_INTERNAL_TYPE = SINGLE_ERROR_DIAG_OWNER_INTERNAL_DIAG_TYPE
_DIAG_ERROR_HEADER = SINGLE_ERROR_DIAG_OWNER_ERROR_HEADER
_DIAG_ERROR_STRUCT = SINGLE_ERROR_DIAG_OWNER_ERROR_STRUCT
_DIAG_RUNTIME_HEADER = SINGLE_ERROR_DIAG_OWNER_RUNTIME_HEADER
_DIAG_CONVERSION_FILE = SINGLE_ERROR_DIAG_OWNER_CONVERSION_FILE
_DIAG_RUNTIME_FIELDS = {
    ("litenpu_rt_model", "load_diag"),
    ("litenpu_rt_workspace", "diag"),
}
_DIAG_PUBLIC_FIELD_NAMES = (
    "code", "cause", "section_id", "reserved0", "step_index", "tile_index",
    "field_offset", "expected", "actual", "required_bytes",
    "available_bytes", "required_onchip_bytes", "available_onchip_bytes",
)
_DIAG_INTERNAL_FIELD_NAMES = (
    "section_id", "reserved0", "step_index", "tile_index", "field_offset",
    "expected", "actual", "required_bytes", "available_bytes",
    "required_onchip_bytes", "available_onchip_bytes",
)
_DIAG_PUBLIC_WRITE_RE = re.compile(
    r"(?:->|\.)\s*(" + "|".join(_DIAG_PUBLIC_FIELD_NAMES) + r")\s*=(?!=)"
)
_DIAG_INTERNAL_READ_RE = re.compile(
    r"(?:->|\.)\s*(" + "|".join(_DIAG_INTERNAL_FIELD_NAMES) + r")\b"
)
_DIAG_AGGREGATE_RE = re.compile(
    r"\b(?P<typedef>typedef\s+)?(?P<kind>struct|union)\s*"
    r"(?P<tag>[A-Za-z_][A-Za-z0-9_]*)?\s*\{"
)


def _diag_is_excluded_path(rel: str) -> bool:
    path = Path(rel).as_posix()
    if path in _HWD_GENERATED_CONTRACT_RELS or Path(path).name.endswith("_gen.h"):
        return True
    parts = Path(path).parts
    if any(part in ("test", "tests") for part in parts):
        return True
    name = parts[-1] if parts else ""
    if name.startswith("test_") or name.endswith("_test.c") or name.endswith("_test.h"):
        return True
    return "/build/" in path or "/_stage/" in path


def _diag_scan_files(root: Path) -> list[Path]:
    files: list[Path] = []
    for base, suffix in (("driver/common", ".c"), ("driver/include/internal", ".h")):
        directory = root / base
        if not directory.is_dir():
            continue
        for path in sorted(directory.rglob(f"*{suffix}")):
            if not path.is_file():
                continue
            rel = path.relative_to(root).as_posix()
            if _diag_is_excluded_path(rel):
                continue
            files.append(path)
    return sorted(files, key=lambda p: p.relative_to(root).as_posix())


def _diag_line_at(text: str, offset: int) -> int:
    return text.count("\n", 0, max(0, offset)) + 1


def _diag_strip_comment_free(text: str) -> tuple[str, str, str]:
    """Return `(comment_free, spliced, blanked)` with aligned offsets/line numbers.

    `comment_free` has comments/string literals blanked while preserving
    backslash-newline continuations (needed for logical `#define` lines).
    `spliced` additionally neutralizes backslash-newline splices in code while
    preserving every newline/offset. `blanked` blanks complete preprocessor
    directives (including continuations) and splices code continuations.
    """
    comment_free = _strip_c_comments_and_strings(text)
    blanked_raw = _blank_c_preprocessor_lines(comment_free)
    spliced = re.sub(r"\\(?=\r?\n)", " ", comment_free)
    blanked = re.sub(r"\\(?=\r?\n)", " ", blanked_raw)
    return comment_free, spliced, blanked


def _diag_function_records(blanked: str) -> list[dict[str, Any]]:
    """Parse top-level C function definitions with signature/body offsets."""
    records: list[dict[str, Any]] = []
    n = len(blanked)
    depth = 0
    stmt_start = 0
    idx = 0
    while idx < n:
        ch = blanked[idx]
        if ch == "{":
            if depth == 0:
                header = blanked[stmt_start:idx]
                parsed = _parse_c_function_header(header, stmt_start, blanked)
                if parsed is not None:
                    name, is_static, name_offset = parsed
                    body_depth = 0
                    close_idx: int | None = None
                    for scan in range(idx, n):
                        if blanked[scan] == "{":
                            body_depth += 1
                        elif blanked[scan] == "}":
                            body_depth -= 1
                            if body_depth == 0:
                                close_idx = scan
                                break
                    if close_idx is not None:
                        records.append({
                            "name": name,
                            "is_static": is_static,
                            "line": _diag_line_at(blanked, name_offset),
                            "header_start": stmt_start,
                            "header_end": idx,
                            "header": header,
                            "body_start": idx + 1,
                            "body_end": close_idx,
                            "body": blanked[idx + 1:close_idx],
                        })
                        idx = close_idx + 1
                        stmt_start = idx
                        depth = 0
                        continue
                depth = 1
            else:
                depth += 1
        elif ch == "}":
            if depth > 0:
                depth -= 1
            if depth == 0:
                stmt_start = idx + 1
        elif ch == ";" and depth == 0:
            stmt_start = idx + 1
        idx += 1
    return records


def _diag_aggregate_definitions(blanked: str) -> list[dict[str, Any]]:
    """Parse C `struct`/`union` definitions with body spans and typedef names."""
    definitions: list[dict[str, Any]] = []
    for match in _DIAG_AGGREGATE_RE.finditer(blanked):
        brace = blanked.find("{", match.start())
        if brace < 0:
            continue
        depth = 0
        end: int | None = None
        for idx in range(brace, len(blanked)):
            ch = blanked[idx]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    end = idx
                    break
        if end is None:
            continue
        tag = match.group("tag") or ""
        typedef_name = ""
        if match.group("typedef"):
            tm = re.match(
                r"\s*([A-Za-z_][A-Za-z0-9_]*)\s*;",
                blanked[end + 1:end + 200],
            )
            if tm:
                typedef_name = tm.group(1)
        definitions.append({
            "kind": match.group("kind"),
            "tag": tag,
            "typedef": typedef_name,
            "line": _diag_line_at(blanked, match.start()),
            "header_start": match.start(),
            "brace_start": brace,
            "brace_end": end,
            "body_start": brace + 1,
            "body_end": end,
        })
    return definitions


def _diag_aggregate_key(defn: dict[str, Any]) -> str:
    if defn.get("tag"):
        return str(defn["tag"])
    typedef_name = str(defn.get("typedef") or "")
    if typedef_name.endswith("_t"):
        return typedef_name[:-2]
    return typedef_name


def _diag_aggregate_label(defn: dict[str, Any]) -> str:
    tag = str(defn.get("tag") or "")
    typedef_name = str(defn.get("typedef") or "")
    if tag and typedef_name:
        return f"struct {tag}/{typedef_name}"
    if tag:
        return f"struct {tag}"
    if typedef_name:
        return f"typedef struct {typedef_name}"
    return "struct"


def _diag_mask_nested_braces(text: str) -> str:
    current = text
    while "{" in current:
        updated = re.sub(r"\{[^{}]*\}", " ", current, flags=re.DOTALL)
        if updated == current:
            break
        current = updated
    return current


def _diag_chunk_field_names(chunk_text: str) -> list[str]:
    cleaned = re.sub(
        r"__attribute__\s*\(\(.*?\)\)", " ", chunk_text, flags=re.DOTALL
    )
    cleaned = _diag_mask_nested_braces(cleaned)
    names = _parse_c_depth1_struct_fields(cleaned)
    return [name for name in names if name]


def _diag_struct_depth1_chunks(
    blanked: str, body_start: int, body_end: int
) -> list[tuple[int, str]]:
    chunks: list[tuple[int, str]] = []
    start = body_start
    brace = paren = bracket = 0
    for idx in range(body_start, body_end):
        ch = blanked[idx]
        if ch == "{":
            brace += 1
        elif ch == "}":
            brace = max(0, brace - 1)
        elif ch == "(":
            paren += 1
        elif ch == ")":
            paren = max(0, paren - 1)
        elif ch == "[":
            bracket += 1
        elif ch == "]":
            bracket = max(0, bracket - 1)
        elif ch == ";" and brace == 0 and paren == 0 and bracket == 0:
            chunks.append((start, blanked[start:idx]))
            start = idx + 1
    if blanked[start:body_end].strip():
        chunks.append((start, blanked[start:body_end]))
    return chunks


def _diag_offset_depth_inside_struct(
    blanked: str, offset: int, defn: dict[str, Any]
) -> bool:
    if not (defn["body_start"] <= offset < defn["body_end"]):
        return False
    depth = 0
    for idx in range(defn["body_start"], offset):
        ch = blanked[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth = max(0, depth - 1)
    return depth == 0


def _diag_declaration_has_storage_class(
    blanked: str, offset: int, body_start: int
) -> bool:
    start = max(body_start, offset - 400)
    cut = max(
        blanked.rfind(";", start, offset),
        blanked.rfind("{", start, offset),
        blanked.rfind("}", start, offset),
    )
    if cut >= 0:
        start = cut + 1
    prefix = blanked[start:offset]
    return bool(re.search(r"\b(?:static|extern|typedef)\b", prefix))


def _diag_is_typedef_name_position(
    tokens: list[tuple[str, str, int, int]], idx: int
) -> bool:
    if idx > 0 and tokens[idx - 1][1] == "}":
        if idx + 1 < len(tokens) and tokens[idx + 1][1] == ";":
            return True
    j = idx - 1
    while j >= 0 and tokens[j][1] not in (";", "{", "}"):
        if tokens[j][1] == "typedef":
            return True
        j -= 1
    return False


def _diag_function_containing(
    records: list[dict[str, Any]], offset: int
) -> dict[str, Any] | None:
    for record in records:
        if record["body_start"] <= offset < record["body_end"]:
            return record
    return None


def _diag_aggregate_containing(
    definitions: list[dict[str, Any]], offset: int
) -> dict[str, Any] | None:
    # Prefer the innermost aggregate span for a field token.
    candidates = [
        d for d in definitions
        if d["body_start"] <= offset < d["body_end"]
    ]
    if not candidates:
        return None
    return min(candidates, key=lambda d: d["body_end"] - d["body_start"])


_DIAG_PUBLIC_FROM_INTERNAL_COPY_RE = re.compile(
    r"(?:->|\.)\s*(?:" + "|".join(_DIAG_PUBLIC_FIELD_NAMES) + r")\s*=(?!=)\s*"
    r"[^;{}]*?(?:->|\.)\s*(?:" + "|".join(_DIAG_INTERNAL_FIELD_NAMES) + r")\b"
)


def _diag_is_conversion_candidate(record: dict[str, Any]) -> bool:
    header = record["header"]
    body = record["body"]
    has_public = bool(re.search(rf"\b{re.escape(_DIAG_PUBLIC_TYPE)}\b", header))
    if not has_public:
        return False
    has_internal_header = bool(
        re.search(rf"\b{re.escape(_DIAG_INTERNAL_TYPE)}\b", header)
    )
    if has_internal_header:
        return True
    # Fallback for a converter that fetches the internal diag through a getter
    # and copies fields into the public out param.
    if _DIAG_PUBLIC_FROM_INTERNAL_COPY_RE.search(body):
        return True
    return False


def analyze_single_error_diag_owner(
    repo_root: Path = REPO_ROOT,
    *,
    manifest: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Analyze the single per-core error/diag owner contract.

    Shared by `scan_single_error_diag_owner()` and `ownership_metrics.py`
    (never duplicated in the metrics tool). Returns deterministic findings,
    the public `char last_error[` storage declaration count, and conversion
    helper findings metadata.
    """
    root = Path(repo_root)
    data = manifest or OWNERSHIP_MANIFEST
    findings: list[Violation] = []
    manifest_failures = _single_error_diag_manifest_failures(data)
    for message in manifest_failures:
        findings.append(Violation(
            rule=RULE_SINGLE_ERROR_DIAG_OWNER,
            path="tools/check_layers.py",
            line=1,
            symbol="single_error_diag_owner",
            message=f"single error/diag owner manifest: {message}",
        ))

    last_error_decls: list[dict[str, Any]] = []
    all_last_error_decls: list[dict[str, Any]] = []
    seen_runtime_owner_fields: dict[tuple[str, str], int] = {}
    conversion_candidates: list[dict[str, Any]] = []
    static_public_helpers: list[dict[str, Any]] = []

    for path in _diag_scan_files(root):
        rel = path.relative_to(root).as_posix()
        try:
            raw_text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        comment_free, spliced, blanked = _diag_strip_comment_free(raw_text)
        aggregate_defs = _diag_aggregate_definitions(blanked)
        function_records = _diag_function_records(blanked)
        tokens = _c_tokenize_ownership(blanked)

        # 1) Public `char last_error[` / other `*last_error[` storage declarations.
        expected_struct_defs = [
            d for d in aggregate_defs
            if d.get("tag") == _DIAG_ERROR_STRUCT
        ] if rel == _DIAG_ERROR_HEADER else []
        if rel == _DIAG_ERROR_HEADER and not expected_struct_defs:
            # Also accept positional/typedef-only definition spelling.
            expected_struct_defs = [
                d for d in aggregate_defs
                if d.get("typedef") == _DIAG_ERROR_STRUCT + "_t"
            ]
        for m in re.finditer(
            r"\bchar\s+([A-Za-z_][A-Za-z0-9_]*)\s*\[", spliced
        ):
            field_name = m.group(1)
            if not field_name.endswith("last_error"):
                continue
            offset = m.start(1)
            line = _diag_line_at(spliced, m.start())
            in_allowed = False
            for defn in expected_struct_defs:
                if _diag_offset_depth_inside_struct(blanked, offset, defn):
                    if not _diag_declaration_has_storage_class(
                        blanked, m.start(), defn["body_start"]
                    ):
                        in_allowed = True
                    break
            decl = {
                "path": rel,
                "line": line,
                "symbol": field_name,
                "in_allowed": in_allowed,
                "offset": m.start(),
            }
            all_last_error_decls.append(decl)
            if field_name == "last_error":
                last_error_decls.append(decl)

        # 2) Aggregate fields: public and internal load_diag state snapshots.
        for defn in aggregate_defs:
            label = _diag_aggregate_label(defn)
            key = _diag_aggregate_key(defn)
            typedef_name = str(defn.get("typedef") or "")
            is_runtime_owner_struct = (
                rel == _DIAG_RUNTIME_HEADER
                and key in ("litenpu_rt_model", "litenpu_rt_workspace")
            )
            for chunk_start, chunk_text in _diag_struct_depth1_chunks(
                blanked, defn["body_start"], defn["body_end"]
            ):
                if not chunk_text.strip():
                    continue
                flat = _diag_mask_nested_braces(chunk_text)
                flat = re.sub(
                    r"__attribute__\s*\(\(.*?\)\)", " ", flat, flags=re.DOTALL
                )
                flat = re.sub(r"\b(?:struct|union)\s+[A-Za-z_][A-Za-z0-9_]*\s*$",
                              "", flat.strip())
                public_matches = list(re.finditer(
                    rf"\b{re.escape(_DIAG_PUBLIC_TYPE)}\b", flat
                ))
                internal_matches = list(re.finditer(
                    rf"\b{re.escape(_DIAG_INTERNAL_TYPE)}\b", flat
                ))
                field_names = _diag_chunk_field_names(chunk_text)
                if not field_names:
                    field_names = [label.replace(" ", "_")]
                for match in public_matches:
                    line = _diag_line_at(
                        blanked, chunk_start + match.start()
                    )
                    for field_name in field_names:
                        findings.append(Violation(
                            rule=RULE_SINGLE_ERROR_DIAG_OWNER,
                            path=rel,
                            line=line,
                            symbol=field_name,
                            message=(
                                f"public {_DIAG_PUBLIC_TYPE} state snapshot is "
                                f"forbidden as a struct/union field ({label}); only "
                                "function args, caller out pointers, and local "
                                "conversion temporaries are allowed"
                            ),
                        ))
                for match in internal_matches:
                    line = _diag_line_at(
                        blanked, chunk_start + match.start()
                    )
                    cleaned = re.sub(r"\s+", " ", flat).strip()
                    if not cleaned.endswith(";"):
                        cleaned += ";"
                    allowed_owner_field = False
                    if is_runtime_owner_struct:
                        owner_field = (
                            "load_diag" if key == "litenpu_rt_model" else "diag"
                        )
                        owner_shape = re.match(
                            rf"^(?:const\s+|volatile\s+|restrict\s+)*"
                            rf"{re.escape(_DIAG_INTERNAL_TYPE)}\s+"
                            rf"({re.escape(owner_field)})\s*;$",
                            cleaned,
                        )
                        if owner_shape:
                            allowed_owner_field = True
                            seen_runtime_owner_fields[(key, owner_field)] = (
                                seen_runtime_owner_fields.get((key, owner_field), 0) + 1
                            )
                            if seen_runtime_owner_fields[(key, owner_field)] > 1:
                                findings.append(Violation(
                                    rule=RULE_SINGLE_ERROR_DIAG_OWNER,
                                    path=rel,
                                    line=line,
                                    symbol=owner_field,
                                    message=(
                                        "duplicate internal lp_load_diag_t owner "
                                        f"field {key}.{owner_field} is forbidden"
                                    ),
                                ))
                    elif rel == _DIAG_RUNTIME_HEADER:
                        # Caller out-parameter config pointers (`lp_load_diag_t *diag_out`)
                        # are not state snapshots and remain allowed in runtime config structs.
                        out_shape = re.match(
                            rf"^(?:const\s+)?{re.escape(_DIAG_INTERNAL_TYPE)}\s*"
                            rf"\*\s*(?:const\s+)?([A-Za-z_][A-Za-z0-9_]*_out)\s*;$",
                            cleaned,
                        )
                        if out_shape and key == "litenpu_rt_workspace_cfg":
                            allowed_owner_field = True
                    if allowed_owner_field:
                        continue
                    for field_name in field_names:
                        findings.append(Violation(
                            rule=RULE_SINGLE_ERROR_DIAG_OWNER,
                            path=rel,
                            line=line,
                            symbol=field_name,
                            message=(
                                "internal lp_load_diag_t state is only allowed as "
                                "litenpu_rt_model.load_diag or "
                                "litenpu_rt_workspace.diag owner fields in "
                                f"{_DIAG_RUNTIME_HEADER} ({label})"
                            ),
                        ))

        # 3) File-scope/static public or internal diag state copies (locals are allowed).
        paren_depth = 0
        for idx, (kind, value, offset, line) in enumerate(tokens):
            if value == ")" and paren_depth > 0:
                paren_depth -= 1
            if kind == "ident" and value in (_DIAG_PUBLIC_TYPE, _DIAG_INTERNAL_TYPE):
                if _diag_aggregate_containing(aggregate_defs, offset) is not None:
                    continue
                if _diag_is_typedef_name_position(tokens, idx):
                    pass
                else:
                    # Skip casts, sizeof, compound literals, and non-declaration uses.
                    j = idx + 1
                    while j < len(tokens) and tokens[j][1] in (
                        "const", "volatile", "restrict"
                    ):
                        j += 1
                    while j < len(tokens) and tokens[j][1] in (
                        "*", "const", "volatile", "restrict"
                    ):
                        j += 1
                    if j < len(tokens) and tokens[j][0] == "ident":
                        name = tokens[j][1]
                        j += 1
                        while j < len(tokens) and tokens[j][1] == "[":
                            # Skip a bracketed array declarator.
                            depth = 0
                            while j < len(tokens):
                                if tokens[j][1] == "[":
                                    depth += 1
                                elif tokens[j][1] == "]":
                                    depth -= 1
                                    if depth == 0:
                                        j += 1
                                        break
                                j += 1
                        next_val = tokens[j][1] if j < len(tokens) else ""
                        if next_val == "(":
                            # Function return type / pointer-return prototype.
                            pass
                        elif next_val in (",", ")") and paren_depth > 0:
                            # Function parameter declaration (allowed).
                            pass
                        else:
                            enclosing_fn = _diag_function_containing(
                                function_records, offset
                            )
                            if enclosing_fn is not None:
                                # Local temporary conversion storage is allowed unless static.
                                is_static_local = False
                                k = idx - 1
                                while k >= 0 and tokens[k][1] not in (";", "{", "}"):
                                    if tokens[k][1] == "static":
                                        is_static_local = True
                                        break
                                    k -= 1
                                if is_static_local:
                                    findings.append(Violation(
                                        rule=RULE_SINGLE_ERROR_DIAG_OWNER,
                                        path=rel,
                                        line=line,
                                        symbol=name,
                                        message=(
                                            f"static local {value} state copy is "
                                            "forbidden; only function args, caller "
                                            "out pointers, and local temporaries are allowed"
                                        ),
                                    ))
                            else:
                                # File-scope declaration or typedef alias.
                                is_typedef_alias = False
                                k = idx - 1
                                while k >= 0 and tokens[k][1] not in (";", "{", "}"):
                                    if tokens[k][1] == "typedef":
                                        is_typedef_alias = True
                                        break
                                    k -= 1
                                if not is_typedef_alias:
                                    findings.append(Violation(
                                        rule=RULE_SINGLE_ERROR_DIAG_OWNER,
                                        path=rel,
                                        line=line,
                                        symbol=name,
                                        message=(
                                            f"file-scope/global {value} state copy "
                                            "is forbidden; diagnostics stay in the "
                                            "single owner or caller out-params"
                                        ),
                                    ))
            if value == "(":
                paren_depth += 1

        # 4) Direct typedef aliases of public/internal diag types.
        for m in re.finditer(
            rf"\btypedef\s+(?:const\s+)?(?:struct\s+)?"
            rf"(?:{re.escape(_DIAG_PUBLIC_TYPE)}|{re.escape(_DIAG_INTERNAL_TYPE)})"
            rf"\s*(?:\*\s*)?([A-Za-z_][A-Za-z0-9_]*)\s*;",
            blanked,
        ):
            alias_name = m.group(1)
            findings.append(Violation(
                rule=RULE_SINGLE_ERROR_DIAG_OWNER,
                path=rel,
                line=_diag_line_at(blanked, m.start(1)),
                symbol=alias_name,
                message=(
                    "diag type alias via typedef is forbidden; use the canonical "
                    "public/internal diag types directly"
                ),
            ))

        # 4b) Error-owner state objects: the per-core state may only be reached via
        # the opaque `litenpu_exec_core.error` pointer; reject global/static objects,
        # by-value copies, and state/pointer fields outside `struct litenpu_exec_core`.
        state_paren_depth = 0
        for idx, (kind, value, offset, line) in enumerate(tokens):
            if value == ")" and state_paren_depth > 0:
                state_paren_depth -= 1
            is_state_type = kind == "ident" and value == _DIAG_ERROR_STRUCT + "_t"
            tag_idx: int | None = None
            if (
                kind == "ident"
                and value == "struct"
                and idx + 1 < len(tokens)
                and tokens[idx + 1][0] == "ident"
                and tokens[idx + 1][1] == _DIAG_ERROR_STRUCT
            ):
                is_state_type = True
                tag_idx = idx
            if is_state_type:
                base_idx = idx if tag_idx is None else tag_idx
                after_base = idx + 1 if tag_idx is None else idx + 2
                if after_base < len(tokens) and tokens[after_base][1] not in (
                    "{", ";", ")", ",", "=", "[",
                ):
                    prev_val = tokens[base_idx - 1][1] if base_idx > 0 else ""
                    k = base_idx - 1
                    is_typedef_decl = prev_val in ("sizeof", "typeof")
                    while k >= 0 and not is_typedef_decl and tokens[k][1] not in (
                        ";", "{", "}",
                    ):
                        if tokens[k][1] == "typedef":
                            is_typedef_decl = True
                            break
                        k -= 1
                    j = after_base
                    is_ptr = False
                    while j < len(tokens) and tokens[j][1] in (
                        "const", "volatile", "restrict",
                    ):
                        j += 1
                    while j < len(tokens) and tokens[j][1] in (
                        "*", "const", "volatile", "restrict",
                    ):
                        if tokens[j][1] == "*":
                            is_ptr = True
                        j += 1
                    if (
                        not is_typedef_decl
                        and j < len(tokens)
                        and tokens[j][0] == "ident"
                    ):
                        name = tokens[j][1]
                        name_line = int(tokens[j][3])
                        j += 1
                        while j < len(tokens) and tokens[j][1] == "[":
                            depth = 0
                            while j < len(tokens):
                                if tokens[j][1] == "[":
                                    depth += 1
                                elif tokens[j][1] == "]":
                                    depth -= 1
                                    if depth == 0:
                                        j += 1
                                        break
                                j += 1
                        next_val = tokens[j][1] if j < len(tokens) else ""
                        is_fn_header = next_val == "("
                        is_param = next_val in (")", ",") and state_paren_depth > 0
                        if not is_fn_header and not is_param:
                            container = _diag_aggregate_containing(
                                aggregate_defs, offset
                            )
                            if container is not None:
                                container_key = _diag_aggregate_key(container)
                                if is_ptr and container_key == "litenpu_exec_core":
                                    pass
                                elif is_ptr:
                                    findings.append(Violation(
                                        rule=RULE_SINGLE_ERROR_DIAG_OWNER,
                                        path=rel,
                                        line=name_line,
                                        symbol=name,
                                        message=(
                                            "error-owner state pointer field is only "
                                            "allowed as the opaque litenpu_exec_core "
                                            "owner pointer; submodule/context/session/"
                                            "runner fields are forbidden"
                                        ),
                                    ))
                                else:
                                    findings.append(Violation(
                                        rule=RULE_SINGLE_ERROR_DIAG_OWNER,
                                        path=rel,
                                        line=name_line,
                                        symbol=name,
                                        message=(
                                            "by-value litenpu_exec_error_state_t field "
                                            "is forbidden; the per-core error state is "
                                            "owned only through the opaque execution-core "
                                            "pointer"
                                        ),
                                    ))
                            else:
                                enclosing_fn = _diag_function_containing(
                                    function_records, offset
                                )
                                if enclosing_fn is not None:
                                    is_static_local = False
                                    k = idx - 1
                                    while k >= 0 and tokens[k][1] not in (";", "{", "}"):
                                        if tokens[k][1] == "static":
                                            is_static_local = True
                                            break
                                        k -= 1
                                    if is_static_local:
                                        findings.append(Violation(
                                            rule=RULE_SINGLE_ERROR_DIAG_OWNER,
                                            path=rel,
                                            line=name_line,
                                            symbol=name,
                                            message=(
                                                "static local litenpu_exec_error_state_t "
                                                "state object is forbidden; the per-core "
                                                "error state is allocated per execution "
                                                "core with no global/static backing"
                                            ),
                                        ))
                                    elif not is_ptr:
                                        findings.append(Violation(
                                            rule=RULE_SINGLE_ERROR_DIAG_OWNER,
                                            path=rel,
                                            line=name_line,
                                            symbol=name,
                                            message=(
                                                "by-value local litenpu_exec_error_state_t "
                                                "copy is forbidden; use only the per-core "
                                                "owner pointer"
                                            ),
                                        ))
                                else:
                                    findings.append(Violation(
                                        rule=RULE_SINGLE_ERROR_DIAG_OWNER,
                                        path=rel,
                                        line=name_line,
                                        symbol=name,
                                        message=(
                                            "file-scope/global litenpu_exec_error_state_t "
                                            "object is forbidden; the per-core error state "
                                            "is allocated per execution core (no global/"
                                            "static error storage)"
                                        ),
                                    ))
            if value == "(":
                state_paren_depth += 1

        # 5) Conversion helper definitions / duplicate helpers / static helpers.
        for record in function_records:
            if _diag_is_conversion_candidate(record):
                record = dict(record)
                record["path"] = rel
                conversion_candidates.append(record)
            elif record["is_static"] and rel != _DIAG_CONVERSION_FILE:
                if re.search(
                    rf"\b{re.escape(_DIAG_PUBLIC_TYPE)}\b", record["header"]
                ):
                    record = dict(record)
                    record["path"] = rel
                    static_public_helpers.append(record)

        # 6) Mutable internal diag getters (read-only getters must return const).
        for m in re.finditer(
            rf"(?m)(?:^|[;{{}}\n])\s*(?P<const>const\s+)?"
            rf"{re.escape(_DIAG_INTERNAL_TYPE)}\s*\*\s*"
            rf"(?P<name>[A-Za-z_][A-Za-z0-9_]*)\s*\(",
            blanked,
        ):
            if m.group("const"):
                continue
            name = m.group("name")
            if "get_diag" in name:
                findings.append(Violation(
                    rule=RULE_SINGLE_ERROR_DIAG_OWNER,
                    path=rel,
                    line=_diag_line_at(blanked, m.start("name")),
                    symbol=name,
                    message=(
                        "internal lp_load_diag_t getter must return a const pointer "
                        f"({name} returns mutable lp_load_diag_t *)"
                    ),
                ))

        # 7) Logical `#define` aliases/wrappers referencing diag types or conversion helper.
        # (Helper name is resolved below; collect macros per file with offsets/lines.)
        # Stored and processed after helper selection.

    # Last_error declaration cardinality/placement findings.
    if not last_error_decls:
        findings.append(Violation(
            rule=RULE_SINGLE_ERROR_DIAG_OWNER,
            path=_DIAG_ERROR_HEADER,
            line=1,
            symbol="last_error",
            message=(
                "required per-core `char last_error[` member missing from "
                "struct litenpu_exec_error_state in "
                f"{_DIAG_ERROR_HEADER}"
            ),
        ))
    elif not (
        len(last_error_decls) == SINGLE_ERROR_DIAG_OWNER_LAST_ERROR_COUNT
        and last_error_decls[0]["in_allowed"]
    ):
        for decl in last_error_decls:
            detail = (
                "must exist exactly once as a depth-1 per-core member of struct "
                f"litenpu_exec_error_state in {_DIAG_ERROR_HEADER} (found "
                f"{len(last_error_decls)} declaration(s)); global/static/duplicate "
                "copies are forbidden"
            )
            if len(last_error_decls) == 1:
                detail = (
                    "`char last_error[` must be a depth-1 per-core member of "
                    f"struct litenpu_exec_error_state in {_DIAG_ERROR_HEADER}, "
                    "not a global/static or other-struct field"
                )
            findings.append(Violation(
                rule=RULE_SINGLE_ERROR_DIAG_OWNER,
                path=decl["path"],
                line=int(decl["line"]),
                symbol="last_error",
                message=detail,
            ))
    # Reject any other `*last_error[` storage declaration outside the allowed per-core struct.
    for decl in all_last_error_decls:
        if decl["symbol"] != "last_error" and not decl["in_allowed"]:
            findings.append(Violation(
                rule=RULE_SINGLE_ERROR_DIAG_OWNER,
                path=decl["path"],
                line=int(decl["line"]),
                symbol=decl["symbol"],
                message=(
                    "error buffer storage must live only in the per-core "
                    f"litenpu_exec_error_state in {_DIAG_ERROR_HEADER}"
                ),
            ))

    # Runtime owner internal diag fields must exist exactly once each.
    for owner_key, owner_field in sorted(_DIAG_RUNTIME_FIELDS):
        if seen_runtime_owner_fields.get((owner_key, owner_field), 0) == 0:
            findings.append(Violation(
                rule=RULE_SINGLE_ERROR_DIAG_OWNER,
                path=_DIAG_RUNTIME_HEADER,
                line=1,
                symbol=owner_field,
                message=(
                    f"required runtime owner field {owner_key}.{owner_field} "
                    f"(lp_load_diag_t) missing from {_DIAG_RUNTIME_HEADER}"
                ),
            ))

    # Single public pure conversion helper in litenpu_exec_error.c.
    correct_candidates = [
        c for c in conversion_candidates
        if c["path"] == _DIAG_CONVERSION_FILE and not c["is_static"]
    ]
    if not conversion_candidates:
        findings.append(Violation(
            rule=RULE_SINGLE_ERROR_DIAG_OWNER,
            path=_DIAG_CONVERSION_FILE,
            line=1,
            symbol="conversion_helper",
            message=(
                "missing single pure public litenpu_load_diag_t conversion helper "
                f"definition in {_DIAG_CONVERSION_FILE}"
            ),
        ))
    else:
        for cand in conversion_candidates:
            reasons: list[str] = []
            if cand["path"] != _DIAG_CONVERSION_FILE:
                reasons.append(
                    f"conversion helper must be defined only in {_DIAG_CONVERSION_FILE}"
                )
            if cand["is_static"]:
                reasons.append("conversion helper must be a non-static public function")
            if len(conversion_candidates) != 1:
                reasons.append(
                    "only one conversion helper definition is allowed "
                    f"(found {len(conversion_candidates)})"
                )
            if cand["path"] == _DIAG_CONVERSION_FILE and not cand["is_static"]:
                out_param = re.search(
                    rf"(?:^|[,(]\s*)\s*{re.escape(_DIAG_PUBLIC_TYPE)}\s*\*",
                    cand["header"],
                    re.MULTILINE,
                )
                if not out_param:
                    reasons.append(
                        "conversion helper must accept a caller-provided "
                        "litenpu_load_diag_t *out parameter"
                    )
                if re.search(r"\bstatic\b", cand["body"]):
                    reasons.append(
                        "conversion helper must be a pure function (no static storage)"
                    )
            if reasons:
                findings.append(Violation(
                    rule=RULE_SINGLE_ERROR_DIAG_OWNER,
                    path=cand["path"],
                    line=int(cand["line"]),
                    symbol=cand["name"],
                    message="; ".join(sorted(set(reasons))),
                ))
        if not correct_candidates:
            findings.append(Violation(
                rule=RULE_SINGLE_ERROR_DIAG_OWNER,
                path=_DIAG_CONVERSION_FILE,
                line=1,
                symbol="conversion_helper",
                message=(
                    "missing single pure public litenpu_load_diag_t conversion "
                    f"helper definition in {_DIAG_CONVERSION_FILE}"
                ),
            ))
    helper_names = {c["name"] for c in conversion_candidates}
    public_fields_re = re.compile(
        r"(?:->|\.)\s*(?:" + "|".join(_DIAG_PUBLIC_FIELD_NAMES) + r")\s*=(?!=)"
    )
    for helper in static_public_helpers:
        body = helper["body"]
        header = helper["header"]
        pub_params = re.findall(
            rf"\b{re.escape(_DIAG_PUBLIC_TYPE)}\s*\*\s*(?:const\s+)?"
            r"([A-Za-z_][A-Za-z0-9_]*)",
            header,
        )
        direct_write = False
        direct_read_fields: set[str] = set()
        for param in pub_params:
            if re.search(
                rf"\b{re.escape(param)}\s*->\s*(?:"
                + "|".join(_DIAG_PUBLIC_FIELD_NAMES) + r")\s*=(?!=)",
                body,
            ) or re.search(
                rf"\(\s*\*\s*{re.escape(param)}\s*\)\.\s*(?:"
                + "|".join(_DIAG_PUBLIC_FIELD_NAMES) + r")\s*=(?!=)",
                body,
            ):
                direct_write = True
            for field in re.findall(
                rf"\b{re.escape(param)}\s*->\s*("
                + "|".join(_DIAG_PUBLIC_FIELD_NAMES) + r")\b",
                body,
            ):
                direct_read_fields.add(field)
        calls_single_helper = any(
            re.search(rf"\b{re.escape(name)}\s*\(", body)
            for name in helper_names
        )
        if direct_write or (
            not calls_single_helper and len(direct_read_fields) >= 2
        ):
            findings.append(Violation(
                rule=RULE_SINGLE_ERROR_DIAG_OWNER,
                path=helper["path"],
                line=int(helper["line"]),
                symbol=helper["name"],
                message=(
                    "duplicate/dead static litenpu_load_diag_t conversion helper outside "
                    f"{_DIAG_CONVERSION_FILE}; use the single public conversion helper"
                ),
            ))

    # Macro aliases/wrappers referencing diag types or the conversion helper name.
    for path in _diag_scan_files(root):
        rel = path.relative_to(root).as_posix()
        try:
            raw_text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        comment_free, _spliced, _blanked = _diag_strip_comment_free(raw_text)
        for start_line, macro_name, _func_like, body in _session_shell_logical_macros(
            comment_free
        ):
            if not body:
                continue
            mentions_type = bool(
                re.search(
                    rf"\b(?:{re.escape(_DIAG_PUBLIC_TYPE)}|"
                    rf"{re.escape(_DIAG_INTERNAL_TYPE)})\b",
                    body,
                )
            )
            mentions_helper = any(
                re.search(rf"\b{re.escape(name)}\b", body)
                for name in helper_names
            )
            if mentions_type or mentions_helper:
                findings.append(Violation(
                    rule=RULE_SINGLE_ERROR_DIAG_OWNER,
                    path=rel,
                    line=int(start_line),
                    symbol=macro_name,
                    message=(
                        "diag macro alias/wrapper is forbidden; diagnostics are "
                        "accessed via the single owner/helper"
                    ),
                ))

    findings = sorted(set(findings), key=lambda v: v.sort_key())
    return {
        "findings": findings,
        "last_error_declaration_count": len(last_error_decls),
        "last_error_declarations": [
            {
                "path": d["path"],
                "line": int(d["line"]),
                "symbol": d["symbol"],
                "allowed": bool(d["in_allowed"]),
            }
            for d in last_error_decls
        ],
        "conversion_helpers": [
            {
                "path": c["path"],
                "line": int(c["line"]),
                "name": c["name"],
                "is_static": bool(c["is_static"]),
            }
            for c in sorted(
                conversion_candidates,
                key=lambda c: (c["path"], c["line"], c["name"]),
            )
        ],
        "manifest_failures": list(manifest_failures),
    }


def scan_single_error_diag_owner(
    repo_root: Path = REPO_ROOT,
    *,
    stage: str = "P5.S4",
    manifest: dict[str, Any] | None = None,
) -> list[Violation]:
    """Check unique per-core `last_error` storage and no public load_diag state copies."""
    if not ownership_stage_active(stage, SINGLE_ERROR_DIAG_OWNER_ACTIVATION):
        return []
    return analyze_single_error_diag_owner(
        repo_root, manifest=manifest
    )["findings"]


def scan_c_source(rel_path: str, text: str, *, root: Path = REPO_ROOT) -> list[Violation]:
    """Dispatch C/C++ boundary checks based on the repo-relative path."""
    findings: list[Violation] = []
    if _is_adapter_source(rel_path):
        findings.extend(scan_adapter_c_source(
            rel_path, text, internal_header_basenames=_internal_header_basenames(root)
        ))
    if rel_path.startswith("driver/common/") and Path(rel_path).suffix in (".c", ".h"):
        findings.extend(scan_driver_common_source(rel_path, text))
    if rel_path.startswith("driver/kernel/core/") and Path(rel_path).suffix in (".c", ".h"):
        findings.extend(scan_kernel_core_source(rel_path, text))
    if rel_path.startswith("driver/kernel/bus/") and Path(rel_path).suffix in (".c", ".h"):
        findings.extend(scan_kernel_bus_source(rel_path, text))
    if rel_path.startswith("core/") and Path(rel_path).suffix == ".py":
        findings.extend(scan_core_rtl_source(rel_path, text))
    if Path(rel_path).suffix in (".c", ".h", ".cpp", ".cc", ".cxx", ".hpp"):
        findings.extend(scan_layout_primitive_ownership(rel_path, text))
        findings.extend(scan_validator_no_layout_derivation(rel_path, text))
        findings.extend(scan_loader_no_layout_derivation(rel_path, text))
        findings.extend(scan_phase3a_dynamic_dispatch(rel_path, text))
        findings.extend(scan_cpu_fallback_freeze(rel_path, text))
        findings.extend(scan_ownership_private_field_access(
            rel_path, text, active_stage=CHECK_LAYERS_OWNERSHIP_STAGE
        ))
        findings.extend(scan_ownership_include_direction(
            rel_path, text, stage=CHECK_LAYERS_OWNERSHIP_STAGE
        ))
        findings.extend(scan_prepared_graph_cross_layer_ptr(
            rel_path, text, stage=CHECK_LAYERS_OWNERSHIP_STAGE
        ))
        findings.extend(scan_session_executor_direct_kops(
            rel_path, text, stage=CHECK_LAYERS_OWNERSHIP_STAGE
        ))
        findings.extend(scan_graph_handle_owner_boundary_source(
            rel_path, text, stage=CHECK_LAYERS_OWNERSHIP_STAGE
        ))
    return findings


# Source-list Duplication Report -------------------------------------------------------------------

def _discover_source_basenames(root: Path) -> tuple[frozenset[str], frozenset[str]]:
    """Return `(driver_source_basenames, legacy_software_basenames)` for this repo.

    `software/src` was removed in Phase 3B; the second tuple element stays empty for caller
    compatibility with the former driver/software split.
    """
    driver_names = set(_KNOWN_COMMON_SRC) | set(_KNOWN_BACKEND_SRC)
    for sub in (Path("driver") / "common", Path("driver") / "backends"):
        d = Path(root) / sub
        if d.is_dir():
            driver_names.update(p.name for p in d.glob("*.c"))
    return frozenset(driver_names), frozenset()


def _match_source_token(token: str, source_names: frozenset[str]) -> str | None:
    token = token.strip().strip("'\"")
    token = token.replace("\\", "/")
    base = Path(token).name
    if base in source_names:
        return base
    if base.endswith(".o"):
        c_base = base[:-2] + ".c"
        if c_base in source_names:
            return c_base
    if re.search(r"(?:^|/)driver/(?:common|backends)/[A-Za-z0-9_]+\.c$", token):
        return base
    return None


def _makefile_source_list_findings(
    rel_path: str, text: str, source_names: frozenset[str]
) -> list[Violation]:
    matched: dict[str, int] = {}
    for lineno, raw_line in enumerate(text.splitlines(), 1):
        line = raw_line.split("#", 1)[0]
        if not line.strip():
            continue
        # Explicit glob lists (e.g. setup.py-like package data) are flagged separately for Python.
        for m in re.finditer(r"[A-Za-z0-9_./$-]+\.(?:c|o)\b", line):
            token = m.group(0)
            canonical = _match_source_token(token, source_names)
            if canonical and canonical not in matched:
                matched[canonical] = lineno
        for m in re.finditer(r"[A-Za-z0-9_./$-]+/(?:common|backends)/[A-Za-z0-9_]+\.c\b", line):
            token = m.group(0)
            canonical = _match_source_token(token, source_names)
            if canonical and canonical not in matched:
                matched[canonical] = lineno
    if len(matched) < 2:
        return []
    names = sorted(matched)
    symbol = ",".join(names)
    first_line = min(matched.values())
    return [Violation(
        rule=RULE_SOURCE_LIST_DUPLICATE,
        path=rel_path,
        line=first_line,
        symbol=symbol,
        message=f"hardcoded C source list ({len(names)} entries): {symbol}",
    )]


def _string_source_token(value: str, source_names: frozenset[str]) -> str | None:
    value = value.strip()
    if not value:
        return None
    canonical = _match_source_token(value, source_names)
    if canonical:
        return canonical
    if re.search(r"(?:^|/)(?:driver/)?(?:common|backends)/\*\.c$", value):
        return value
    if value in ("common/*.c", "backends/*.c"):
        return value
    return None


def _expr_source_tokens(node: ast.AST, source_names: frozenset[str]) -> list[str]:
    """Return source-list tokens for a direct list element (string or `dir / 'file.c'`)."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        tok = _string_source_token(node.value, source_names)
        return [tok] if tok else []
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        tokens: list[str] = []
        for side in (node.left, node.right):
            if isinstance(side, ast.Constant) and isinstance(side.value, str):
                tok = _string_source_token(side.value, source_names)
                if tok:
                    tokens.append(tok)
            elif isinstance(side, ast.BinOp):
                tokens.extend(_expr_source_tokens(side, source_names))
        return tokens
    if isinstance(node, ast.Call):
        # Support `os.path.join(base, "file.c")` / `Path("file.c")` style path expressions.
        func_name = ""
        if isinstance(node.func, ast.Name):
            func_name = node.func.id
        elif isinstance(node.func, ast.Attribute):
            func_name = node.func.attr
        if func_name in ("Path", "join", "PurePath", "PosixPath"):
            tokens = []
            for arg in node.args:
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    tok = _string_source_token(arg.value, source_names)
                    if tok:
                        tokens.append(tok)
            return tokens
    return []


def scan_source_list_python(
    rel_path: str,
    text: str,
    source_names: frozenset[str],
    *,
    tree: ast.AST | None = None,
) -> list[Violation]:
    if tree is None:
        try:
            tree = ast.parse(text, filename=rel_path)
        except SyntaxError:
            return []
    matched: dict[str, int] = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            node_tokens: list[str] = []
            for elt in node.elts:
                node_tokens.extend(_expr_source_tokens(elt, source_names))
            # A list/tuple/set of at least two C source entries is a hardcoded manifest.
            unique = sorted(set(node_tokens))
            if len(unique) >= 2 or any("/" in t and "*" in t for t in unique):
                for tok in unique:
                    if tok not in matched:
                        matched[tok] = getattr(node, "lineno", 1)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            value = node.value.strip()
            if value in ("common/*.c", "backends/*.c"):
                matched.setdefault(value, node.lineno)
    if not matched:
        return []
    # Filter glob-only matches to packaging/build files; prose references elsewhere are ignored.
    if Path(rel_path).name != "setup.py":
        matched = {
            k: v for k, v in matched.items()
            if not (k in ("common/*.c", "backends/*.c"))
        }
    if not matched:
        return []
    names = sorted(matched)
    symbol = ",".join(names)
    return [Violation(
        rule=RULE_SOURCE_LIST_DUPLICATE,
        path=rel_path,
        line=min(matched.values()),
        symbol=symbol,
        message=f"hardcoded C source/package list ({len(names)} entries): {symbol}",
    )]


def scan_source_lists_in_source(
    rel_path: str,
    text: str,
    source_names: frozenset[str],
    *,
    tree: ast.AST | None = None,
) -> list[Violation]:
    if rel_path in CANONICAL_SOURCE_MANIFEST_RELS:
        return []
    p = Path(rel_path)
    if p.suffix == ".py" or p.name == "setup.py":
        return scan_source_list_python(rel_path, text, source_names, tree=tree)
    if p.name == "Makefile" or p.suffix in (".mk", ".sh"):
        return _makefile_source_list_findings(rel_path, text, source_names)
    return []


# Absolute Path Scanner ----------------------------------------------------------------------------

def find_absolute_paths_in_text(text: str, rel_path: str = "<memory>") -> list[Violation]:
    """Return violations for hardcoded slash-prefixed absolute filesystem paths in `text`.

    Ignores shebang lines, URLs (`://`), relative paths / variable expansions, and the
    explicit benign token allowlist (`/dev/null`). Baseline keys omit the leading slash
    so baseline JSON contains no absolute path literal.
    """
    findings: list[Violation] = []
    for lineno, line in enumerate(text.splitlines(), 1):
        if line.lstrip().startswith("#!"):
            continue
        for match in _ABS_PATH_RE.finditer(line):
            token = match.group(0)
            if token in _BENIGN_ABSOLUTE_TOKENS:
                continue
            if token == _SHEBANG_ENV_TOKEN and _SHEBANG_ENV_MARK in line:
                continue
            # Baseline keys omit the leading slash so the baseline file itself has no
            # absolute path literals, while matching remains per-file/per-token.
            symbol = token[1:] if token.startswith("/") else token
            findings.append(Violation(
                rule=RULE_ABSOLUTE_PATH,
                path=rel_path,
                line=lineno,
                symbol=symbol,
                message=f"hardcoded absolute filesystem path {token!r}",
            ))
    return findings


def scan_absolute_paths_in_text(text: str, rel_path: str = "<memory>") -> list[Violation]:
    """Compatibility alias for `find_absolute_paths_in_text`."""
    return find_absolute_paths_in_text(text, rel_path)


def scan_absolute_paths_in_files(
    files: Iterable[Path], root: Path = REPO_ROOT
) -> list[Violation]:
    """Scan an explicit list of files for hardcoded absolute filesystem paths."""
    root = Path(root)
    findings: list[Violation] = []
    for fpath in files:
        path = Path(fpath)
        if not path.is_file():
            continue
        try:
            rel = path.resolve().relative_to(root.resolve()).as_posix()
        except ValueError:
            rel = path.name
        text = path.read_text(encoding="utf-8", errors="replace")
        findings.extend(find_absolute_paths_in_text(text, rel))
    return findings


# Full Repository Check ----------------------------------------------------------------------------

def is_legacy_source_scan_target(rel_path: str) -> bool:
    """Return True for Phase 3B source/build/Markdown files under legacy bans."""
    if rel_path in (SELF_REL, BASELINE_REL_POSIX):
        return False
    if rel_path in _LEGACY_SCAN_ROOT_FILES:
        return True
    if rel_path in _LEGACY_SCAN_MARKDOWN_FILES:
        return True
    if rel_path.startswith("docs/"):
        return Path(rel_path).suffix.lower() == ".md"
    if rel_path.startswith(_LEGACY_SCAN_EXCLUDED_PREFIXES):
        return False
    if not rel_path.startswith(_LEGACY_SCAN_PREFIXES):
        return False
    path = Path(rel_path)
    if path.name == "Makefile":
        return True
    return path.suffix.lower() in _LEGACY_SCAN_SUFFIXES


def _is_legacy_lxsl_scan_target(rel_path: str) -> bool:
    """Compatibility alias for `is_legacy_source_scan_target`."""
    return is_legacy_source_scan_target(rel_path)


_IMPORT_SCAN_TOKENS = {
    "compiler": ("driver", "adapters", "targets", "test", "bench", "software"),
    "test": ("targets",),
    "deploy": ("targets",),
    "bench": ("targets", "test"),
}


def _python_import_scan_needed(rel_path: str, text: str) -> bool:
    if rel_path in ORACLE_MODULE_RELS:
        return True
    parts = Path(rel_path).parts
    top = parts[0] if parts else ""
    if top == "compiler":
        tokens: tuple[str, ...] = _IMPORT_SCAN_TOKENS["compiler"]
    elif top == "targets":
        tokens = ("compiler", "deploy", "bench", "test", "driver", "adapters",
                  "import_module", "__import__")
    elif top in TARGETS_SCAN_DIRS or len(parts) == 1:
        tokens = ("targets",)
        if top in PRODUCTION_DIRS or len(parts) == 1:
            tokens = ("targets", "test", "import_module", "__import__")
    else:
        return False
    return any(tok in text for tok in tokens)


def check_repo(
    repo_root: Path = REPO_ROOT,
    *,
    baseline: dict[str, Any] | None = None,
    use_git: bool | None = None,
) -> CheckResult:
    root = Path(repo_root).resolve()
    if baseline is None:
        baseline = load_baseline(root)
    files = list_working_files(root, use_git=use_git)
    driver_sources, software_sources = _discover_source_basenames(root)
    all_source_names = driver_sources | software_sources
    source_stems = sorted({Path(name).stem for name in all_source_names})
    source_list_prefilter = re.compile(
        "|".join(re.escape(s) for s in [*sorted(all_source_names), *source_stems])
        + r"|(?:common|backends)/\*\.c"
    )

    findings: list[Violation] = []
    for rel in files:
        if rel in (SELF_REL, BASELINE_REL_POSIX):
            continue
        findings.extend(scan_removed_legacy_path(rel))
        fpath = root / rel
        suffix = Path(rel).suffix
        try:
            text = fpath.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue

        parsed_tree: ast.AST | None = None
        parse_failed: Violation | None = None
        need_phase4_v6_only = is_phase4_v6_only_scan_target(rel)
        if suffix == ".py":
            need_import = _python_import_scan_needed(rel, text)
            need_phase3a_dynamic = is_phase3a_approved_layout_plan_module(rel)
            need_runtime_probe = is_runtime_probe_scan_target(rel)
            need_source_list = (
                not rel.startswith(_SOURCE_LIST_SKIP_PREFIXES)
                and bool(source_list_prefilter.search(text))
            )
            if (
                need_import
                or need_source_list
                or need_phase3a_dynamic
                or need_phase4_v6_only
                or need_runtime_probe
            ):
                try:
                    parsed_tree = ast.parse(text, filename=rel)
                except SyntaxError as exc:
                    parse_failed = Violation(
                        rule=RULE_PYTHON_SYNTAX_ERROR,
                        path=rel,
                        line=int(exc.lineno or 1),
                        symbol="syntax",
                        message=f"unable to parse Python source: {exc.msg}",
                    )
            if need_import or need_phase3a_dynamic or need_phase4_v6_only:
                if parse_failed is not None:
                    findings.append(parse_failed)
                else:
                    if need_import:
                        findings.extend(scan_python_source(rel, text, tree=parsed_tree))
                    if need_phase3a_dynamic:
                        findings.extend(scan_phase3a_dynamic_dispatch(
                            rel, text, tree=parsed_tree
                        ))
            elif need_runtime_probe and parse_failed is not None:
                findings.append(parse_failed)
            if need_runtime_probe and parsed_tree is not None:
                findings.extend(scan_runtime_probe_python_source(
                    rel, text, tree=parsed_tree
                ))
            if rel.startswith("core/"):
                findings.extend(scan_core_rtl_source(rel, text))
            if need_source_list and parsed_tree is not None:
                findings.extend(scan_source_lists_in_source(
                    rel, text, all_source_names, tree=parsed_tree
                ))
            findings.extend(scan_layout_primitive_ownership(rel, text))
        if suffix in (".c", ".h", ".cpp", ".cc", ".cxx", ".hpp"):
            findings.extend(scan_c_source(rel, text, root=root))

        findings.extend(scan_descriptor_emitter_reintroduction(rel, text))
        findings.extend(scan_descriptor_bitfield_mirror(rel, text, tree=parsed_tree))
        findings.extend(scan_kernel_handwritten_op_branch(rel, text))

        if need_phase4_v6_only:
            findings.extend(scan_phase4_v6_only_references(
                rel, text, tree=parsed_tree
            ))

        if is_phase3a_source_scan_target(rel):
            findings.extend(scan_legacy_hardware_template_markers(rel, text))
            findings.extend(scan_mock_hardware_overlap_claim(rel, text))

        if not rel.startswith(_SOURCE_LIST_SKIP_PREFIXES) and (
            Path(rel).name == "Makefile" or suffix in (".mk", ".sh")
        ):
            findings.extend(scan_source_lists_in_source(rel, text, all_source_names))

        if is_legacy_source_scan_target(rel):
            findings.extend(scan_legacy_lxsl_references(rel, text))
            findings.extend(scan_legacy_uri_alias_references(rel, text))

        if _is_text_source_file(rel):
            findings.extend(find_absolute_paths_in_text(text, rel))

    # P5.S3 session/context shell ownership rule (repo-level allowlist/struct/macro/LOC scan).
    findings.extend(scan_session_shell_ownership(root, strict=True, stage="P5.S3"))

    # P5.S4 single per-core error/diag owner rule (repo-level scan).
    findings.extend(scan_single_error_diag_owner(root, stage="P5.S4"))

    # P7.S3 graph-handle single-owner definition checks (repo-level; per-file token checks
    # run in `scan_c_source`).
    if ownership_stage_active(CHECK_LAYERS_OWNERSHIP_STAGE, "P7.S3"):
        findings.extend(
            _p7s3_graph_handle_definition_violations(root)
        )

    # P8.S4 validator submodule ownership rule (repo-level five-module guard).
    if ownership_stage_active(CHECK_LAYERS_OWNERSHIP_STAGE, "P8.S4"):
        findings.extend(scan_validator_submodule_ownership(
            root, stage=CHECK_LAYERS_OWNERSHIP_STAGE
        ))

    # P8.S8 operator-metadata manual-mirror rule (repo-level Python/C scan).
    if ownership_stage_active(
        CHECK_LAYERS_OWNERSHIP_STAGE, OPERATOR_METADATA_MANUAL_MIRROR_ACTIVATION
    ):
        findings.extend(collect_operator_metadata_manual_mirror_findings(root))

    # Deduplicate preserving deterministic order.
    findings = sorted(set(findings), key=lambda v: v.sort_key())
    baselined, non_baselined = classify_findings(findings, baseline)
    return CheckResult(findings=findings, baselined=baselined, non_baselined=non_baselined)


def run_check(
    repo_root: Path = REPO_ROOT,
    baseline: dict[str, Any] | None = None,
    *,
    use_git: bool | None = None,
) -> CheckResult:
    return check_repo(repo_root, baseline=baseline, use_git=use_git)


# CLI ----------------------------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="LiteNPU architecture boundary checker.")
    p.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    p.add_argument(
        "--baseline",
        default=str(BASELINE_REL),
        help=f"Baseline JSON path relative to repo root (default: {BASELINE_REL_POSIX}).",
    )
    p.add_argument(
        "--list-all",
        action="store_true",
        help="Include all findings (including baselined) in plain text/JSON output.",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    baseline_path = Path(args.baseline)
    if not baseline_path.is_absolute():
        baseline_path = REPO_ROOT / baseline_path
    baseline = load_baseline(REPO_ROOT, baseline_path)
    result = check_repo(REPO_ROOT, baseline=baseline, use_git=None)
    summary = result.summary()

    if args.json:
        payload = {
            "summary": summary,
            "non_baselined": [v.to_dict() for v in result.non_baselined],
            "source_list_duplicates": [
                {
                    "path": v.path,
                    "line": v.line,
                    "symbol": v.symbol,
                    "baselined": v in result.baselined,
                }
                for v in result.source_list_duplicates()
            ],
        }
        if args.list_all:
            payload["findings"] = [v.to_dict() for v in result.findings]
            payload["baselined"] = [v.to_dict() for v in result.baselined]
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        if result.non_baselined:
            print("[check_layers] Architecture boundary violations:")
            for v in result.non_baselined:
                print(f"  {v.path}:{v.line}: [{v.rule}] {v.message}")
        source_lists = result.source_list_duplicates()
        if source_lists:
            print(
                f"[check_layers] Source-list duplication report "
                f"({len(source_lists)} hardcoded list(s); remaining lists baselined for later migration):"
            )
            for v in source_lists:
                status = "baselined" if v in result.baselined else "NEW"
                print(f"  {v.path}:{v.line}: [{status}] {v.symbol}")
        if args.list_all:
            print(f"[check_layers] All findings ({len(result.findings)}):")
            for v in result.findings:
                status = "BASELINED" if v in result.baselined else "NEW"
                print(f"  [{status}] {v.path}:{v.line}: [{v.rule}] {v.message}")
        state = "PASS" if result.ok else "FAIL"
        print(
            f"[check_layers] {state}: findings={summary['total_findings']} "
            f"baselined={summary['baselined']} non_baselined={summary['non_baselined']}"
        )
    return 0 if result.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
