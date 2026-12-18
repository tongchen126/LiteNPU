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
    `compiler/layout_normalize.py`;
  - `driver/common/litenpu_plan_validator.c` remains pure validation/reloc apply
    (no layout-transform references, layout/stride/tail/quant derivation helpers, or
    compiler/lowering includes);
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

Baseline exceptions live in `tools/architecture_baseline.json`. Every exception is
matched by `(rule, path, match)` (no line numbers), so unrelated edits do not churn
the baseline while new violations fail immediately.
"""

from __future__ import annotations

import argparse
import ast
from collections import Counter
from dataclasses import dataclass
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

ORACLE_ALLOWED_MODULE_PATHS = frozenset({
    "litenpu",
    "litenpu.common",
    "litenpu.compiler",
    "litenpu.compiler.emulator_math",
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
    "_derive_dtypes_for_features",
    "_dtype_from_np",
    "_dtype_from_onnx_elem",
    "_dtypes_from_mask",
    "_eval_norm_rows_common",
    "_extract_value_dtypes",
    "_extract_value_shapes",
    "_from_s8_for_dtype",
    "_get_attr",
    "_load_contract_gen",
    "_load_hw_desc_contract_gen",
    "_make_nonlinear_fn",
    "_np_dtype_for",
    "_onnx_shape_to_nhwc",
    "_resize_coord_q16",
    "_scalar_zp",
    "_sdiv_round_half_away",
    "_seq_logical_to_nhwc",
    "_to_s8",
    "_toposort_nodes",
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
    "pack_group_quant_header",
    "pack_int4_nibbles",
    "pack_norm_epilogue_records",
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
    "litenpu_scheduler.c",
    "litenpu_scheduler.h",
    "litenpu_scheduler_internal.h",
    "litenpu_scheduler_wait.c",
})
KERNEL_CORE_FORBIDDEN_COMMON_BASENAMES = frozenset({
    "litenpu_internal.h",
    "litenpu_runner.h",
    "litenpu_runner.c",
    "litenpu_session.h",
    "litenpu_session.c",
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

KERNEL_BUS_FORBIDDEN_COMMON_BASENAMES = frozenset({
    "litenpu_internal.h",
    "litenpu_runner.c",
    "litenpu_runner.h",
    "litenpu_session.c",
    "litenpu_session.h",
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
    "litenpu_runner.c",
    "litenpu_scheduler.c",
    "litenpu_session.c",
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

# Phase 3A Layout/Plan Boundary Rules --------------------------------------------------------------

PHASE3A_APPROVED_PYTHON_RELS = frozenset({
    "compiler/plan_schema.py",
    "compiler/plan_payload.py",
    "compiler/plan_builder.py",
    "compiler/layout_normalize.py",
    "compiler/_plan_contract_gen.py",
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
    "driver/common/litenpu_plan_loader.c",
})
PHASE3A_APPROVED_HEADER_RELS = frozenset({
    "driver/include/internal/litenpu_plan.h",
    "driver/include/internal/litenpu_reloc.h",
    "driver/include/internal/litenpu_layout.h",
    "driver/include/internal/litenpu_layout_view.h",
    "driver/include/internal/litenpu_plan_contract_gen.h",
    "driver/include/internal/litenpu_plan_loader.h",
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
PHASE3A_VALIDATOR_C_REL = "driver/common/litenpu_plan_validator.c"
PHASE4_LOADER_C_REL = "driver/common/litenpu_plan_loader.c"
PHASE4_LOADER_HEADER_REL = "driver/include/internal/litenpu_plan_loader.h"
PHASE4_LOADER_NO_LAYOUT_DERIVATION_RELS = frozenset({
    PHASE4_LOADER_C_REL,
    PHASE4_LOADER_HEADER_REL,
})
PHASE3A_MOCK_PLAN_RUNTIME_REL = "test/harness/mock_plan_runtime.py"
PHASE3A_PYTHON_LAYOUT_OWNER_RELS = frozenset({"compiler/layout_normalize.py"})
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
                if base in ("litenpu.common", "litenpu.compiler.emulator_math"):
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
                if next_path == "litenpu.compiler.emulator_math":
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
                    if alias.name == "emulator_math":
                        continue
                    candidate = f"{base_canon}.{alias.name}"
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


def _is_adapter_source(rel_path: str) -> bool:
    p = Path(rel_path)
    if rel_path.startswith("adapters/onnxruntime/"):
        return p.suffix in (".c", ".cpp", ".h")
    if rel_path.startswith("adapters/executorch/"):
        return p.suffix in (".cpp", ".h")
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
        base = Path(inc).name
        parts = _include_parts(inc)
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
            or base in BACKEND_HEADER_BASENAMES
            or base in ADAPTER_HEADER_BASENAMES
            or bool(re.match(r"^backend_[A-Za-z0-9_]+\.(?:c|h)$", base))
        )
        if bad_path or bad_header:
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
    return findings


def scan_kernel_bus_source(rel_path: str, text: str) -> list[Violation]:
    findings: list[Violation] = []
    for lineno, line in enumerate(text.splitlines(), 1):
        match = _INCLUDE_RE.match(line)
        if not match:
            continue
        inc = _norm_include(match.group(1))
        base = Path(inc).name
        parts = _include_parts(inc)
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
        )
        if bad_path or bad_header:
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
    `compiler/layout_normalize.py`; helper definitions matching layout-like prefixes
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
                        "compiler/layout_normalize.py"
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
                        f"compiler/layout_normalize.py; duplicate definition {symbol!r} "
                        f"in {rel_path}"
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


def scan_validator_no_layout_derivation(rel_path: str, text: str) -> list[Violation]:
    """Enforce pure validation/reloc apply discipline in the Phase 3A plan validator."""
    if rel_path != PHASE3A_VALIDATOR_C_REL:
        return []
    return _scan_no_layout_derivation(
        rel_path,
        text,
        rule=RULE_VALIDATOR_LAYOUT_DERIVATION,
        subject="driver/common/litenpu_plan_validator.c",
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
    "compiler/_contract_gen.py",
    "driver/include/internal/litenpu_hw_desc_contract_gen.h",
    "driver/include/internal/litenpu_plan_contract_gen.h",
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
    spans: list[tuple[str, int, int, int, int, int]] = []
    for match in _C_FN_DEF_HEAD_RE.finditer(stripped):
        name = match.group(1)
        if name in _C_FN_KEYWORDS:
            continue
        if _c_brace_depth_at(stripped, match.start()) != 0:
            continue
        open_idx = match.end() - 1
        depth = 0
        close_idx: int | None = None
        for idx in range(open_idx, len(stripped)):
            ch = stripped[idx]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    close_idx = idx
                    break
        if close_idx is None:
            continue
        line = stripped[:match.start()].count("\n") + 1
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
    out: list[str] = []
    for line in stripped.splitlines(keepends=True):
        if line.lstrip().startswith("#"):
            out.append("".join(
                "\n" if ch == "\n" else ("\r" if ch == "\r" else " ")
                for ch in line
            ))
        else:
            out.append(line)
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
            need_source_list = (
                not rel.startswith(_SOURCE_LIST_SKIP_PREFIXES)
                and bool(source_list_prefilter.search(text))
            )
            if (
                need_import
                or need_source_list
                or need_phase3a_dynamic
                or need_phase4_v6_only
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
