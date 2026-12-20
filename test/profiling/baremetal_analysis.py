#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Current bare-metal main path profiling hooks.

Primary focus is the **current bare-metal main path**:

* ``demo/baremetal/main.c`` (+ ``Makefile``, ``linker.ld``, ``default_model_pkg.py``,
  ``demo/app_common/litenpu_demo_suite.c``) — POST, model 0-ULP self-test, and
  Wishbone batch bridge/double-buffer service loop;
* shared ``driver/common/*.c`` with ``LITENPU_PROFILE_BAREMETAL=1`` static pools
  (runner/session/BO/job slots, raw quantized views, zero host heap);
* ``driver/backends/backend_baremetal.c`` — CSR MMIO discovery, static coalescing
  DDR/BSS arena allocator, CPU D-cache/L2 sync, WFI/IRQ/timer polling.

Host-runnable hooks (no FPGA, no kernel, no full RTL simulation):
  * static source/main-path/shared-pool/backend/freestanding audit (cached),
  * cached RV32 freestanding cross-compile + forbidden heap/libc symbol audit of
    shared ``driver/common`` + ``backend_baremetal.c`` when the toolchain exists,
  * optional host ``mock://`` runner probe (see ``baremetal_runner_probe.py``)
    exercising the same runner-centric flow with static bare-metal profile pools,
  * low-priority demo helper source metrics (static only; no simulation).

Scope note: only the current bare-metal main path (``demo/baremetal/main.c``)
and shared ``driver/common`` + ``backend_baremetal.c`` stack are audited here;
Linux-only paths are reported separately.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

from litenpu.common import (
    HWFeature,
    HardwareConfig,
    get_build_dir,
    get_tool_env,
)
from litenpu.compiler import CompiledPackage
from test.profiling.catalog import repo_root

# Constants ---------------------------------------------------------------------------------------

BACKEND_BM_DEFAULT_ARENA_BYTES = 256 * 1024
BACKEND_BM_HIGH_DRAM_ARENA_BYTES = 3 * 1024 * 1024
BACKEND_BM_MAX_ALLOC_BLOCKS = 128
RUNNER_STATIC_MAX_LAYERS = 256
RUNNER_STATIC_MAX_IO = 32
RUNNER_STATIC_SLOTS_BAREMETAL = 4
BO_DEFAULT_SLOTS_BAREMETAL = 64
JOB_DEFAULT_SLOTS_BAREMETAL = 32

OUT_OF_SCOPE_NOTE = (
    "Only the current bare-metal main path (`demo/baremetal/main.c`) and the shared "
    "`driver/common` + `backend_baremetal.c` stack are audited here; Linux-only paths "
    "are reported separately."
)

_ALLOWED_FREESTANDING_HEADERS = frozenset({
    "float.h", "iso646.h", "limits.h", "stdalign.h", "stdarg.h",
    "stdatomic.h", "stdbool.h", "stddef.h", "stdint.h",
})
_FORBIDDEN_HEAP_IDENT = re.compile(
    r"\b(?:malloc|free|calloc|realloc|aligned_alloc|posix_memalign|valloc|pvalloc|sbrk|_sbrk)\b"
)
_FORBIDDEN_NM_SYMBOLS = frozenset({
    "malloc", "free", "calloc", "realloc", "aligned_alloc", "posix_memalign",
    "valloc", "pvalloc", "sbrk", "_sbrk", "_malloc_r", "_free_r", "_calloc_r",
    "_realloc_r", "_sbrk_r", "printf", "fprintf", "snprintf", "vsnprintf",
    "fopen", "fclose", "open", "close", "read", "write", "mmap", "munmap",
    "ioctl", "pthread_create", "pthread_mutex_lock",
})
_SYS_INC_RE = re.compile(r"^\s*#\s*include\s*<([^>]+)>", re.MULTILINE)


# Static File & Source Helpers --------------------------------------------------------------------

def _strip_c_comments_and_strings(src: str) -> str:
    pattern = re.compile(
        r'//.*?$|/\*.*?\*/|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'',
        re.DOTALL | re.MULTILINE,
    )
    return pattern.sub(" ", src)


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _rel(path: Path) -> str:
    root = repo_root()
    try:
        return path.resolve().relative_to(root).as_posix()
    except ValueError:
        return path.as_posix()


def _file_meta(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"path": _rel(path), "exists": False, "kind": "missing", "is_dir": False}
    if path.is_dir():
        entries = list(path.iterdir())
        return {
            "path": _rel(path),
            "exists": True,
            "kind": "directory",
            "is_dir": True,
            "entry_count": len(entries),
        }
    text = _read_text(path)
    return {
        "path": _rel(path),
        "exists": True,
        "kind": "file",
        "is_dir": False,
        "bytes": int(path.stat().st_size),
        "lines": int(text.count("\n") + (1 if text and not text.endswith("\n") else 0)),
    }


def _parse_c_int(raw: str) -> int | None:
    s = str(raw).strip()
    s = re.sub(r"\b(0x[0-9a-fA-F]+|\d+)[uUlL]+\b", r"\1", s)
    try:
        if re.fullmatch(r"[0-9a-fA-FxX+\-*() \t]+", s):
            return int(eval(s, {"__builtins__": {}}, {}))
    except Exception:
        pass
    # Handle cast wrappers such as `((uintptr_t)0x00200000u)`.
    m = re.search(r"\b(0x[0-9a-fA-F]+|\d+)[uUlL]*\b", s)
    if m:
        return int(m.group(1), 0)
    return None


def _extract_define(text: str, name: str) -> int | None:
    vals = _extract_defines(text, name)
    return vals[0] if vals else None


def _extract_defines(text: str, name: str) -> list[int]:
    vals: list[int] = []
    for m in re.finditer(
        rf"^\s*#\s*define\s+{re.escape(name)}\s+(.+?)\s*(?:/\*.*)?$",
        text,
        re.MULTILINE,
    ):
        raw = re.sub(r"/\*.*?\*/", "", m.group(1)).strip()
        raw = raw.split("//", 1)[0].strip()
        val = _parse_c_int(raw)
        if val is not None:
            vals.append(val)
    return vals


def _resolve_define_value(text: str, name: str, depth: int = 0) -> int | None:
    """Resolve a numeric `#define` expression, substituting same-file macros."""
    if depth > 8:
        return None
    raw = None
    for m in re.finditer(
        rf"^\s*#\s*define\s+{re.escape(name)}\s+(.+?)\s*(?:/\*.*)?$",
        text,
        re.MULTILINE,
    ):
        raw = re.sub(r"/\*.*?\*/", "", m.group(1)).strip()
        raw = raw.split("//", 1)[0].strip()
        break
    if raw is None:
        return None
    expr = re.sub(r"\b(0x[0-9a-fA-F]+|\d+)[uUlL]+\b", r"\1", raw)

    def _subst(match: re.Match[str]) -> str:
        ident = match.group(0)
        val = _resolve_define_value(text, ident, depth + 1)
        if val is None:
            raise ValueError(ident)
        return str(val)

    try:
        expr = re.sub(r"\b[A-Za-z_][A-Za-z0-9_]*\b", _subst, expr)
    except ValueError:
        return None
    if not re.fullmatch(r"[0-9a-fA-FxX+\-*/%() \t]+", expr):
        return None
    try:
        return int(eval(expr, {"__builtins__": {}}, {}))
    except Exception:
        return None


def _bool_markers(text: str, markers: list[str]) -> dict[str, bool]:
    return {m: (m in text) for m in markers}


# Static Bare-Metal Topology & Source Audit -------------------------------------------------------

_STATIC_AUDIT_CACHE: dict[str, Any] | None = None
_CROSS_AUDIT_CACHE: dict[str, Any] | None = None


def _shared_common_library_paths() -> list[str]:
    """Canonical driver/common C source list (derived from directory, no hardcoded manifest)."""
    com_dir = repo_root() / "driver" / "common"
    return [f"driver/common/{p.name}" for p in sorted(com_dir.glob("*.c"))]


def _linux_specific_library_paths() -> list[str]:
    """Linux userspace/backend C sources derived from the backend directory."""
    bdir = repo_root() / "driver" / "backends"
    out = []
    for p in sorted(bdir.glob("*.c")):
        if p.name.startswith("linux_") or p.name.startswith("backend_npu_dev"):
            out.append(f"driver/backends/{p.name}")
    return out


def baremetal_topology() -> dict[str, Any]:
    """Return the software-stack path map (relative repo paths)."""
    shared_common = _shared_common_library_paths()
    linux_backends = _linux_specific_library_paths()
    return {
        "linux_stack": {
            "description": (
                "Linux/framework path: kernel driver + Linux-specific library + shared "
                "driver/common session/runner + ORT/ExecuTorch adapters"
            ),
            "kernel_driver_only": ["driver/kernel"],
            "linux_specific_library": linux_backends,
            "shared_common_library": shared_common,
            "runtime_adapter_code": ["adapters/onnxruntime", "adapters/executorch"],
            "requires_kernel_driver": True,
            "uses_driver_common_session_runner": True,
        },
        "current_baremetal_main_path": {
            "description": (
                "Current bare-metal main: demo/baremetal/main.c + shared driver/common "
                "(LITENPU_PROFILE_BAREMETAL=1 static pools, raw quantized views) + "
                "driver/backends/backend_baremetal.c; no Linux kernel driver."
            ),
            "entrypoint": [
                "demo/baremetal/main.c",
                "demo/baremetal/Makefile",
                "demo/baremetal/build.sh",
                "demo/baremetal/linker.ld",
                "demo/baremetal/default_model_pkg.py",
                "demo/baremetal/README.md",
                "demo/app_common/litenpu_demo_suite.c",
            ],
            "shared_common_library": shared_common,
            "backend": [
                "driver/backends/backend_baremetal.c",
                "driver/include/internal/litenpu_baremetal.h",
            ],
            "headers": [
                "driver/include/litenpu.h",
                "driver/include/internal/litenpu_driver.h",
                "driver/include/internal/litenpu_runner.h",
                "driver/include/internal/litenpu_runner_internal.h",
                "driver/include/internal/litenpu_runner_private.h",
                "driver/include/internal/litenpu_session.h",
                "driver/include/internal/litenpu_scheduler.h",
            ],
            "uri": "baremetal://0",
            "uses_kernel_driver": False,
            "uses_driver_common_runner": True,
            "uses_backend_baremetal": True,
        },
        "demo_low_priority": {
            "description": (
                "Low-priority reference demo/feeder helpers (not per-model inference bottlenecks); "
                "current bare-metal main itself lives in demo/baremetal/main.c."
            ),
            "files": [
                "demo/baremetal/fpga_img_batch_feeder.py",
                "demo/baremetal/hw_wishbone_doorbell_demo.py",
            ],
            "priority": "low",
        },
        "shared_compiler_rtl_adjacent": {
            "description": "Shared compiler/lowering/pass-pipeline/plan/packer + adjacent RTL diagnostics",
            "files": [
                "compiler/lowering.py",
                "compiler/lowering_context.py",
                "compiler/lowering_passes.py",
                "compiler/passes",
                "compiler/plan_ir.py",
                "compiler/plan_emitter.py",
                "compiler/compiler_diagnostics.py",
                "compiler/packer.py",
            ],
        },
        "out_of_scope_note": OUT_OF_SCOPE_NOTE,
    }


def _parse_makefile_paths(text: str) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}

    def _collect(var: str) -> list[str]:
        m = re.search(rf"^{re.escape(var)}\s*:?=\s*(.*?)(?:\n\n|\n[A-Z_]+\s*:?=)", text, re.DOTALL | re.MULTILINE)
        if not m:
            return []
        block = m.group(1).replace("\\\n", " ")
        return sorted(set(re.findall(r"\$\((?:REPO_ROOT|HERE)\)/([^\s]+)", block)))

    for var in ("DRV_COMMON_SRCS", "BACKEND_SRC", "SUITE_SRC", "MAIN_SRC"):
        out[var] = _collect(var)
    return out


def baremetal_static_audit(force: bool = False) -> dict[str, Any]:
    """Static audit of current bare-metal main, shared driver/common and backend_baremetal.c."""
    global _STATIC_AUDIT_CACHE
    if _STATIC_AUDIT_CACHE is not None and not force:
        return _STATIC_AUDIT_CACHE
    root = repo_root()
    topo = baremetal_topology()

    file_groups: dict[str, list[dict[str, Any]]] = {}
    all_paths: set[str] = set()
    for group_name in ("linux_stack", "current_baremetal_main_path", "demo_low_priority",
                       "shared_compiler_rtl_adjacent"):
        gval = topo[group_name]
        groups_in: dict[str, list[str]] = {}
        for k, v in gval.items():
            if isinstance(v, list) and all(isinstance(x, str) for x in v):
                if any(("/" in x or x.endswith((".c", ".h", ".py", ".sh", ".ld", ".md"))) for x in v):
                    groups_in[k] = v
                    all_paths.update(v)
        file_groups[group_name] = []
        for k, paths in groups_in.items():
            for rel in paths:
                meta = _file_meta(root / rel)
                meta["bucket"] = k
                file_groups[group_name].append(meta)

    # --- Current bare-metal main (`demo/baremetal/main.c`) ------------------------------------
    main_c = _read_text(root / "demo/baremetal/main.c")
    main_make = _read_text(root / "demo/baremetal/Makefile")
    main_linker = _read_text(root / "demo/baremetal/linker.ld")
    main_build = _read_text(root / "demo/baremetal/build.sh")
    demo_suite = _read_text(root / "demo/app_common/litenpu_demo_suite.c")
    main_clean = _strip_c_comments_and_strings(main_c)
    main_make_paths = _parse_makefile_paths(main_make)
    bridge_slots = 2 if ("CSR_NPU_BRIDGE_IN_BUF_ADDR1_ADDR" in main_c and "DEMO_BM_BRIDGE_SLOTS 2u" in main_c) else 1
    main_markers = {
        "phase1_post_demo_run_all": "litenpu_demo_run_all" in main_c,
        "phase2_model_load_runner_create": "litenpu_runner_create" in main_c,
        "phase2_model_selftest_0ulp": "MODEL-SELFTEST" in main_c and "demo_max_ulp_diff" in main_c and "selftest_ok" in main_c,
        "phase3_wishbone_bridge": "CSR_NPU_BRIDGE_BASE" in main_c and "npu_bridge_doorbell_seq_write" in main_c,
        "phase3_batch_run_bo": "litenpu_runner_run_batch_bo" in main_c,
        "phase3_double_buffer_pingpong": bridge_slots == 2,
        "phase3_doorbell_irq_wfi": "wfi" in main_c and "NPU_BRIDGE_INTERRUPT" in main_c,
        "phase3_zero_copy_coherent_gate": (
            "zero_copy_coherent" in main_c and "CONFIG_L2_SIZE" in main_c and
            "LITENPU_RUNNER_FLAG_DMA_COHERENT_IO" in main_c
        ),
        "phase3_wb_checksum_exact": "demo_compute_wb_checksum" in main_c and "0x811C9DC5u" in main_c,
        "phase3_completion_wait_spin": "batches_completed_read" in main_c,
        "raw_io_no_layout_transpose": "litenpu_runner_run_multi" not in main_c or "layout" not in main_c.lower(),
        "zero_heap_main_c": not bool(_FORBIDDEN_HEAP_IDENT.search(main_clean)),
        "no_printf_main_c": not bool(re.search(r"\b(?:printf|fprintf|snprintf|vsnprintf)\b", main_clean)),
        "no_kernel_driver_calls": "ioctl(" not in main_c and "open(" not in main_clean,
    }
    current_main_static = {
        "files": [_file_meta(root / p) for p in topo["current_baremetal_main_path"]["entrypoint"]],
        "main_c": _file_meta(root / "demo/baremetal/main.c"),
        "makefile_paths": main_make_paths,
        "makefile_sets_profile_baremetal": "LITENPU_PROFILE_BAREMETAL=1" in main_make,
        "makefile_zero_malloc_flags": "-ffunction-sections" in main_make and "-fdata-sections" in main_make,
        "linker_ebss_limit_bytes": 0x00200000,
        "linker_ebss_assert_present": "ASSERT(_ebss <= ORIGIN(main_ram) + 0x00200000" in main_linker,
        "phases": {
            "phase1_post_demo_suite": main_markers["phase1_post_demo_run_all"],
            "phase2_model_load_selftest": main_markers["phase2_model_load_runner_create"] and main_markers["phase2_model_selftest_0ulp"],
            "phase3_wishbone_batch_bridge": main_markers["phase3_wishbone_bridge"] and main_markers["phase3_batch_run_bo"],
        },
        "markers": main_markers,
        "config": {
            "fw_reserve_bytes": _extract_define(main_c, "DEMO_BM_FW_RESERVE_BYTES"),
            "high_arena_offset_bytes": _extract_define(main_c, "DEMO_BM_HIGH_ARENA_OFFSET"),
            "large_ram_threshold_bytes": _extract_define(main_c, "DEMO_BM_LARGE_RAM_THRESH"),
            "max_arena_bytes": _extract_define(main_c, "DEMO_BM_MAX_ARENA_BYTES"),
            "max_model_io": _extract_define(main_c, "DEMO_BM_MAX_MODEL_IO"),
            "default_batch_size": 4 if "batch_size = 4u;" in main_c else None,
            "bridge_slots": bridge_slots,
            "max_batches": _extract_define(main_c, "DEMO_MAX_BATCHES"),
            "onnx_payload_magic": _extract_define(main_c, "DEMO_ONNX_PAYLOAD_MAGIC"),
        },
        "raw_quantized_io": (
            "litenpu_runner_get_input_info" in main_c and
            "litenpu_runner_get_output_info" in main_c and
            "golden_in_ptr" in main_c
        ),
        "post_suite_static_scratch": "Zero `malloc`" in demo_suite or "zero `malloc`" in demo_suite.lower(),
        "build_script_mentions_default_model_pkg": "default_model_pkg.py" in main_build,
        "priority": "primary current bare-metal main path (no kernel driver, no persistent firmware scheduler)",
    }

    # --- Shared driver/common static pool contract ---------------------------------------------
    internal_h = _read_text(root / "driver/common/litenpu_internal.h")
    runtime_config_h = _read_text(root / "driver/include/internal/litenpu_runtime_config.h")
    pool_h = _read_text(root / "driver/include/internal/litenpu_pool.h")
    # Runner split modules (P6.S1): aggregate all runner owner sources plus the
    # private/internal runner headers so static checks stay complete across the split.
    runner_sources = sorted((root / "driver/common").glob("litenpu_runner*.c"))
    runner_headers = sorted((root / "driver/include/internal").glob("litenpu_runner*.h"))
    runner_c = "\n".join(
        _read_text(path) for path in (*runner_sources, *runner_headers)
    )
    runner_code_compact = re.sub(r"\s+", "", _strip_c_comments_and_strings(runner_c))
    session_c = _read_text(root / "driver/common/litenpu_session.c")
    exec_core_c = _read_text(root / "driver/common/litenpu_exec_core.c")
    exec_io_c = _read_text(root / "driver/common/litenpu_exec_io.c")
    exec_shape_cache_c = _read_text(root / "driver/common/litenpu_exec_shape_cache.c")
    exec_async_c = _read_text(root / "driver/common/litenpu_exec_async.c")
    exec_error_c = _read_text(root / "driver/common/litenpu_exec_error.c")
    exec_core_owners_c = "\n".join((
        exec_core_c, exec_io_c, exec_shape_cache_c, exec_async_c, exec_error_c,
    ))
    model_c = _read_text(root / "driver/common/litenpu_model.c")
    bo_c = _read_text(root / "driver/common/litenpu_bo.c")
    cmd_c = _read_text(root / "driver/common/litenpu_cmd_builder.c")
    sched_common_c = _read_text(root / "driver/common/litenpu_scheduler.c")
    cpu_c = _read_text(root / "driver/common/litenpu_cpu_fallback.c")
    diag_c = _read_text(root / "driver/common/litenpu_diag_core.c")

    def _first(vals: list[int], default: int | None) -> int | None:
        return vals[0] if vals else default

    bo_macros_profile = {
        "max_devices": _first(_extract_defines(runtime_config_h, "LITENPU_DEFAULT_MAX_DEVICES"), None),
        "bo_slots": _first(_extract_defines(runtime_config_h, "LITENPU_DEFAULT_BO_SLOTS"), None),
        "job_slots": _first(_extract_defines(runtime_config_h, "LITENPU_DEFAULT_JOB_SLOTS"), None),
        "deferred_queue_cap": _first(_extract_defines(runtime_config_h, "LITENPU_DEFERRED_QUEUE_CAP"), None),
        "deferred_desc_cap": _first(_extract_defines(runtime_config_h, "LITENPU_DEFERRED_DESC_CAP"), None),
    }
    bo_macros_all = {k: _extract_defines(runtime_config_h, n) for k, n in (
        ("max_devices", "LITENPU_DEFAULT_MAX_DEVICES"),
        ("bo_slots", "LITENPU_DEFAULT_BO_SLOTS"),
        ("job_slots", "LITENPU_DEFAULT_JOB_SLOTS"),
        ("deferred_queue_cap", "LITENPU_DEFERRED_QUEUE_CAP"),
        ("deferred_desc_cap", "LITENPU_DEFERRED_DESC_CAP"),
    )}
    runner_slots_defs = _extract_defines(runtime_config_h, "LITENPU_RUNNER_STATIC_MAX_SLOTS")
    context_slots_defs = _extract_defines(runtime_config_h, "LITENPU_CONTEXT_STATIC_CONTEXTS")
    session_models_defs = _extract_defines(runtime_config_h, "LITENPU_SESSION_STATIC_MODELS")
    session_sessions_defs = _extract_defines(runtime_config_h, "LITENPU_SESSION_STATIC_SESSIONS")
    session_delegates_defs = _extract_defines(runtime_config_h, "LITENPU_SESSION_STATIC_DELEGATES")
    session_async_defs = _extract_defines(runtime_config_h, "LITENPU_SESSION_STATIC_ASYNC_SLOTS")
    runner_slots_bm = runner_slots_defs[0] if runner_slots_defs else RUNNER_STATIC_SLOTS_BAREMETAL
    runner_slots_host = runner_slots_defs[1] if len(runner_slots_defs) > 1 else None
    context_slots_bm = context_slots_defs[0] if context_slots_defs else None
    session_models_bm = session_models_defs[0] if session_models_defs else None
    session_sessions_bm = session_sessions_defs[0] if session_sessions_defs else None
    session_delegates_bm = session_delegates_defs[0] if session_delegates_defs else None
    session_async_bm = session_async_defs[0] if session_async_defs else None
    desc_cap_bm = _extract_define(runtime_config_h, "LITENPU_RUNNER_STATIC_DESC_CAP") or 512
    stream_cap_bm = _extract_define(runtime_config_h, "LITENPU_RUNNER_STATIC_STREAM_CAP") or 512
    scratch_bytes_bm = _extract_define(runtime_config_h, "LITENPU_RUNNER_STATIC_SCRATCH_BYTES") or 20480
    pool_budget_bm = _extract_define(runtime_config_h, "LITENPU_POOL_STATIC_BUDGET_BYTES") or 655360
    plan_cache_slot_bm = _extract_define(pool_h, "LITENPU_POOL_MODEL_PLAN_CACHE_SLOT_BYTES") or 16384
    model_template_slot_bm = _resolve_define_value(
        runtime_config_h, "LITENPU_MODEL_TEMPLATE_SLOT_BYTES"
    )
    if model_template_slot_bm is None:
        model_template_slot_bm = desc_cap_bm * 64
    shared_static = {
        "profile_baremetal_defines_present": (
            "LITENPU_PROFILE_BAREMETAL" in runtime_config_h and
            "LITENPU_CFG_PROFILE_BAREMETAL" in runtime_config_h and
            "litenpu_runtime_config.h" in internal_h
        ),
        "macros_profile_baremetal": bo_macros_profile,
        "macros_all_variants": bo_macros_all,
        "profile_baremetal_macros_ok": (
            bo_macros_profile["max_devices"] == 1 and
            bo_macros_profile["bo_slots"] == BO_DEFAULT_SLOTS_BAREMETAL and
            bo_macros_profile["job_slots"] == JOB_DEFAULT_SLOTS_BAREMETAL and
            bo_macros_profile["deferred_queue_cap"] == 4 and
            bo_macros_profile["deferred_desc_cap"] == 0
        ),
        "runner_static_max_slots_baremetal_profile": runner_slots_bm,
        "runner_static_max_slots_host": runner_slots_host,
        "context_static_contexts_baremetal_profile": context_slots_bm,
        "runner_static_max_layers": _extract_define(runner_c, "LITENPU_RUNNER_STATIC_MAX_LAYERS") or RUNNER_STATIC_MAX_LAYERS,
        "runner_static_max_io": _extract_define(runner_c, "LITENPU_RUNNER_STATIC_MAX_IO") or RUNNER_STATIC_MAX_IO,
        "runner_static_max_segs": _extract_define(runner_c, "LITENPU_RUNNER_STATIC_MAX_SEGS") or 64,
        "runner_static_desc_cap": desc_cap_bm,
        "runner_static_stream_cap": stream_cap_bm,
        "runner_static_scratch_bytes": scratch_bytes_bm,
        "pool_static_budget_bytes": pool_budget_bm,
        "model_plan_cache_slot_bytes": plan_cache_slot_bm,
        "model_template_slot_bytes": model_template_slot_bm,
        "runner_default_enable_hw_baking": "cfg->enable_hw_baking = true;" in runner_c,
        "session_static_models_baremetal_profile": session_models_bm,
        "session_static_sessions_baremetal_profile": session_sessions_bm,
        "session_static_delegates_baremetal_profile": session_delegates_bm,
        "session_static_io_max": _extract_define(
            exec_core_owners_c, "LITENPU_SESSION_MAX_STATIC_IO"
        ) or 16,
        "session_async_slots": session_async_bm,
        "uses_raw_static_arena_path": (
            "static_arena_buf" in runner_c and "static_arena_buf" in exec_core_owners_c
        ),
        "uses_static_desc_buf_path": (
            "static_desc_buf" in runner_c and "static_desc_buf" in exec_core_owners_c
        ),
        "uses_static_staging_buf_path": "static_staging_buf" in exec_core_owners_c,
        "shared_zero_malloc_scan_ok": not bool(
            _FORBIDDEN_HEAP_IDENT.search(
                _strip_c_comments_and_strings(
                    runner_c + session_c + exec_core_owners_c + model_c +
                    bo_c + cmd_c + sched_common_c + cpu_c + diag_c
                )
            )
        ),
        "descriptor_buf_baked_paths": {
            "static_baremetal": "r->desc_buf=(litenpu_hw_tile_desc_t*)pool_block" in runner_code_compact,
            "heap_linux_host": "r->desc_buf=(litenpu_hw_tile_desc_t*)r->heap_descs" in runner_code_compact,
            "caller_static_desc": "r->desc_buf=eff_cfg.static_desc_buf" in runner_code_compact,
        },
        "descriptor_buf_stream_uses_runner_desc_buf": (
            "runner->desc_buf,runner->desc_cap" in runner_code_compact
        ),
        "descriptor_buf_stream_uses_runner_stream_buf": (
            "runner->stream_desc_buf,runner->stream_desc_cap" in runner_code_compact
        ),
        "descriptor_buf_baked_uses_runner_desc_buf_offset": (
            "&r->desc_buf[desc_used]" in runner_code_compact
        ),
        "static_profile_descriptor_buffer_aliasing_risk": (
            "r->desc_buf=(litenpu_hw_tile_desc_t*)pool_block" in runner_code_compact and
            "&r->desc_buf[desc_used]" in runner_code_compact and
            "runner->desc_buf,runner->desc_cap" in runner_code_compact
        ),
        "heap_path_descriptor_buffer_aliasing_risk": (
            "r->desc_buf=(litenpu_hw_tile_desc_t*)r->heap_descs" in runner_code_compact and
            "&r->desc_buf[desc_used]" in runner_code_compact and
            "runner->desc_buf,runner->desc_cap" in runner_code_compact
        ),
        "descriptor_buffer_aliasing_paths": {
            "static_baremetal": (
                "r->desc_buf=(litenpu_hw_tile_desc_t*)pool_block" in runner_code_compact and
                "&r->desc_buf[desc_used]" in runner_code_compact and
                "runner->desc_buf,runner->desc_cap" in runner_code_compact
            ),
            "heap_linux_host": (
                "r->desc_buf=(litenpu_hw_tile_desc_t*)r->heap_descs" in runner_code_compact and
                "&r->desc_buf[desc_used]" in runner_code_compact and
                "runner->desc_buf,runner->desc_cap" in runner_code_compact
            ),
            "caller_static_desc": (
                "r->desc_buf=eff_cfg.static_desc_buf" in runner_code_compact and
                "&r->desc_buf[desc_used]" in runner_code_compact and
                "runner->desc_buf,runner->desc_cap" in runner_code_compact
            ),
        },
        "descriptor_buffer_aliasing_risk": (
            "&r->desc_buf[desc_used]" in runner_code_compact and
            "runner->desc_buf,runner->desc_cap" in runner_code_compact
        ),
        "descriptor_buffer_aliasing_note": (
            "Shared driver/common/litenpu_runner*.c split owner modules keep baked HW graph descriptors in "
            "`runner->desc_buf` (explicit `litenpu_pool` runner-descriptor block, caller "
            "static desc buffer, or heap `r->heap_descs` on Linux/host) and runtime/hybrid "
            "streaming scratch in a disjoint `runner->stream_desc_buf` (per-runner explicit "
            "pool stream block on static builds and heap `heap_stream_descs` on host/Linux). "
            "Risk is active only if streaming emission reuses `runner->desc_buf,"
            "runner->desc_cap`; the host mock runner probe now exercises production default "
            "`enable_hw_baking=true`."
        ),
        "static_pool_limits_note": (
            "Current bare-metal main builds shared `driver/common` with "
            "`LITENPU_PROFILE_BAREMETAL=1`: "
            f"{bo_macros_profile['max_devices']} device, {bo_macros_profile['bo_slots']} BO slots, "
            f"{bo_macros_profile['job_slots']} job slots, "
            f"{bo_macros_profile['deferred_queue_cap']} deferred queue / "
            f"{bo_macros_profile['deferred_desc_cap']} deferred desc, "
            f"{runner_slots_bm} runner slots, {context_slots_bm} contexts, "
            f"{session_models_bm} model slots, {session_sessions_bm} session slots, "
            f"{session_delegates_bm} delegate slot, {session_async_bm} async slots per session, "
            f"{plan_cache_slot_bm} B plan-cache slot/model, "
            f"{model_template_slot_bm} B shared-template slot/model, "
            f"{scratch_bytes_bm} B runner scratch/runner, "
            f"{pool_budget_bm} B total static pool budget."
        ),
    }

    # --- backend_baremetal.c static metrics ----------------------------------------------------
    bm_c = _read_text(root / "driver/backends/backend_baremetal.c")
    bm_decl = _read_text(root / "driver/include/internal/litenpu_baremetal.h")
    timer_source_priority = []
    if "timer0_value_read" in bm_c:
        timer_source_priority.append("timer0")
    if "rdcycle" in bm_c:
        timer_source_priority.append("rdcycle")
    if "sw_tick" in bm_c:
        timer_source_priority.append("sw_tick")
    bm_markers = {
        "uses_driver_common_runner": True,
        "auto_discover_1_to_8_cores": "bm_discover_cores" in bm_c and "CSR_LITENPU7_BASE" in bm_c,
        "csr_mmio_fallback_base": "LITENPU_CSR_MMIO_FALLBACK" in bm_c,
        "static_coalescing_arena_allocator": "bm_mem_alloc64" in bm_c and "bm_insert_block" in bm_c,
        "high_dram_arena_path": "LITENPU_BM_USE_HIGH_DRAM_ARENA" in bm_c,
        "default_bss_arena_bytes": BACKEND_BM_DEFAULT_ARENA_BYTES,
        "high_dram_arena_bytes": BACKEND_BM_HIGH_DRAM_ARENA_BYTES,
        "max_alloc_blocks": _extract_define(bm_c, "LITENPU_BM_MAX_ALLOC_BLOCKS") or BACKEND_BM_MAX_ALLOC_BLOCKS,
        "irq_spin_iters": _extract_define(bm_c, "LITENPU_BM_IRQ_SPIN_ITERS") or 64,
        "cache_sync_path": all(k in bm_c for k in ("flush_cpu_dcache", "flush_l2_cache", "bm_memory_fence")),
        "l2_flush_guarded_by_config_l2_size": "CONFIG_L2_SIZE" in bm_c,
        "sync_for_device_flushes_dcache_l2": (
            "LITENPU_SYNC_TO_DEV" in bm_c and "flush_cpu_dcache" in bm_c and "flush_l2_cache" in bm_c
        ),
        "sync_for_cpu_flushes_dcache_l2": (
            "LITENPU_SYNC_FROM_DEV" in bm_c and "flush_cpu_dcache" in bm_c and "flush_l2_cache" in bm_c
        ),
        "irq_notify_hook": "litenpu_bm_notify_irq" in bm_c and "litenpu_bm_notify_irq" in bm_decl,
        "timer_source": " > ".join(timer_source_priority) if timer_source_priority else "unknown",
        "timer_source_priority": timer_source_priority,
        "wait_irq_path": (
            "WFI/IRQ + spin + timeout poll (no kernel wait_event/10ms slice)" if "wfi" in bm_c
            else "spin/timeout poll"
        ),
        "uses_kernel_driver": False,
    }

    # --- Freestanding header + heap linter (driver/common + backend_baremetal only) ------------
    strict_header_files = (
        sorted((root / "driver/include").glob("*.h"))
        + sorted((root / "driver/include/internal").glob("*.h"))
        + sorted((root / "driver/common").glob("*.h"))
        + sorted((root / "driver/common").glob("*.c"))
    )
    heap_scan_files = (
        strict_header_files
        + [root / "driver/backends/backend_baremetal.c"]
    )
    heap_hits: list[dict[str, Any]] = []
    disallowed_headers: list[dict[str, Any]] = []
    for p in heap_scan_files:
        if not p.is_file():
            continue
        raw = _read_text(p)
        stripped = _strip_c_comments_and_strings(raw)
        if p in strict_header_files:
            scan_txt = stripped
            if p.name == "litenpu_types.h":
                scan_txt = re.sub(
                    r"#\s*ifdef\s+__KERNEL__.*?#\s*else\b", "#else", scan_txt, flags=re.DOTALL,
                )
            for hdr in _SYS_INC_RE.findall(scan_txt):
                if hdr.strip() not in _ALLOWED_FREESTANDING_HEADERS:
                    disallowed_headers.append({"file": _rel(p), "header": hdr.strip()})
        for m in _FORBIDDEN_HEAP_IDENT.finditer(stripped):
            heap_hits.append({"file": _rel(p), "symbol": m.group(0)})
    freestanding_lint = {
        "files_scanned": len([p for p in heap_scan_files if p.is_file()]),
        "strict_header_lint_files": len([p for p in strict_header_files if p.is_file()]),
        "strict_header_lint_note": (
            "Strict system-header allow-list covers driver headers/common + backend_baremetal.c "
            "(current bare-metal main shared stack only)."
        ),
        "heap_allocator_hits": heap_hits[:40],
        "heap_allocator_hit_count": len(heap_hits),
        "disallowed_system_headers": disallowed_headers[:40],
        "disallowed_header_count": len(disallowed_headers),
        "ok": (not heap_hits and not disallowed_headers),
    }

    # --- Low-priority demo/feeder helper static metrics ----------------------------------------
    feeder_py = _read_text(root / "demo/baremetal/fpga_img_batch_feeder.py")
    doorbell_py = _read_text(root / "demo/baremetal/hw_wishbone_doorbell_demo.py")
    demo_low_priority_static = {
        "files": [_file_meta(root / p) for p in topo["demo_low_priority"]["files"]],
        "wishbone_batch_feeder_script_present": bool(feeder_py.strip()),
        "cpuless_wishbone_doorbell_script_present": bool(doorbell_py.strip()),
        "demo_priority": "low",
        "note": (
            "Feeder/doorbell scripts are low-priority integration helpers; current bare-metal "
            "main (`demo/baremetal/main.c`) is profiled above as the primary bare-metal path."
        ),
    }

    # --- Test/simulation inventory -------------------------------------------------------------
    test_files = [
        "test/test_v4_step2_driver_baremetal.py",
        "test/test_v4_phase1_sched_and_multislot.py",
        "test/test_v4_demo_baremetal_wb_feeder.py",
        "test/test_v4_phase1d1_targets_wb.py",
        "test/test_v4_driver_linux_and_runner.py",
        "test/test_baremetal_range_cache.py",
        "test/test_baremetal_perf_fastpath.py",
        "test/test_p6_baremetal_batch.py",
    ]
    test_inventory = []
    for rel in test_files:
        p = root / rel
        txt = _read_text(p)
        names = re.findall(r"^\s*def\s+(test_[A-Za-z0-9_]+)\s*\(", txt, re.MULTILINE)
        test_inventory.append({
            **_file_meta(p),
            "test_methods": names,
            "test_count": len(names),
            "relevant_paths": [
                k for k in ("baremetal", "multislot", "driver", "demo")
                if k in rel
            ],
        })

    audit = {
        "kind": "current_baremetal_main_static_audit",
        "topology": topo,
        "file_groups": file_groups,
        "current_main_static": current_main_static,
        "shared_driver_common_static": shared_static,
        "baremetal_backend_static": bm_markers,
        "freestanding_lint": freestanding_lint,
        "demo_low_priority_static": demo_low_priority_static,
        "host_test_inventory": test_inventory,
        "out_of_scope_note": OUT_OF_SCOPE_NOTE,
        "scope_labels": {
            "linux": "Linux kernel driver + Linux-specific library + ORT/ExecuTorch runtime adapters (path_relevance=linux)",
            "baremetal_main": "Current bare-metal main: demo/baremetal/main.c + shared driver/common + backend_baremetal.c (LITENPU_PROFILE_BAREMETAL=1)",
            "shared": "Compiler/lowering/package format, shared driver/common library, model artifacts",
        },
    }
    _STATIC_AUDIT_CACHE = audit
    return audit


# RV32 Freestanding Cross-Compile Audit ----------------------------------------------------------

def baremetal_cross_compile_audit(*, force: bool = False, timeout_s: float = 120.0) -> dict[str, Any]:
    """Cached RV32 freestanding compile + zero-heap symbol audit of current bare-metal shared stack."""
    global _CROSS_AUDIT_CACHE
    if _CROSS_AUDIT_CACHE is not None and not force:
        return _CROSS_AUDIT_CACHE
    cache_dir = get_build_dir("profiling", "_cache", "baremetal_cross")
    cache_dir.mkdir(parents=True, exist_ok=True)
    result_path = cache_dir / "result.json"
    obj_dir = cache_dir / "objs"
    root = repo_root()
    driver_sources = sorted((root / "driver/common").glob("*.c")) + [
        root / "driver/backends/backend_baremetal.c",
    ]
    sources = driver_sources
    base_flags = [
        "-std=c99", "-ffreestanding", "-march=rv32im", "-mabi=ilp32", "-O1",
        "-Wall", "-Wextra", "-Werror", "-DLITENPU_PROFILE_BAREMETAL=1",
    ]
    flags_driver = [
        *base_flags,
        f"-I{root / 'driver/include'}",
        f"-I{root / 'driver/include/internal'}",
        f"-I{root / 'driver/common'}",
    ]
    flags = flags_driver
    h = hashlib.sha256()
    h.update(" ".join(flags).encode())
    for p in sources:
        try:
            st = p.stat()
            h.update(f"{_rel(p)}:{st.st_size}:{st.st_mtime_ns}".encode())
        except OSError:
            h.update(f"{_rel(p)}:missing".encode())
    digest = h.hexdigest()
    if not force and result_path.is_file():
        try:
            cached = json.loads(result_path.read_text(encoding="utf-8"))
            if cached.get("digest") == digest:
                _CROSS_AUDIT_CACHE = {k: v for k, v in cached.items() if k != "digest"}
                return _CROSS_AUDIT_CACHE
        except Exception:
            pass

    rv_cc = shutil.which("riscv64-unknown-elf-gcc")
    rv_nm = shutil.which("riscv64-unknown-elf-nm")
    if rv_cc is None:
        res = {
            "available": False,
            "reason": "riscv64-unknown-elf-gcc not found on PATH",
            "toolchain_required": "riscv64-unknown-elf-gcc/objdump/nm",
        }
        _CROSS_AUDIT_CACHE = res
        return res
    obj_dir.mkdir(parents=True, exist_ok=True)
    env = get_tool_env(include_vivado=False)
    t0 = time.perf_counter()
    failures: list[dict[str, Any]] = []
    objects: list[Path] = []

    def _compile_one(src: Path) -> tuple[Path, subprocess.CompletedProcess[str]]:
        obj = obj_dir / f"{src.parent.name}_{src.stem}.o"
        cmd = [rv_cc, *flags_driver, "-c", str(src), "-o", str(obj)]
        try:
            proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout_s)
        except Exception as exc:  # noqa: BLE001
            proc = subprocess.CompletedProcess(cmd, 99, "", f"{type(exc).__name__}: {exc}")
        return obj, proc

    with ThreadPoolExecutor(max_workers=min(8, max(1, len(sources)))) as pool:
        for src, (obj, proc) in zip(sources, pool.map(_compile_one, sources)):
            if proc.returncode != 0:
                failures.append({
                    "file": _rel(src),
                    "error": (proc.stderr or proc.stdout)[-1200:],
                })
            else:
                objects.append(obj)

    forbidden_undef: list[str] = []
    if objects and rv_nm is not None and not failures:
        nm_proc = subprocess.run(
            [rv_nm, "-u", *[str(o) for o in objects]],
            env=env, capture_output=True, text=True, timeout=timeout_s,
        )
        undef: set[str] = set()
        for line in nm_proc.stdout.splitlines():
            parts = line.strip().split()
            if len(parts) >= 2 and parts[0] == "U":
                undef.add(parts[1])
        forbidden_undef = sorted(undef & _FORBIDDEN_NM_SYMBOLS)

    res = {
        "available": True,
        "toolchain": {
            "cc": "riscv64-unknown-elf-gcc",
            "nm": "riscv64-unknown-elf-nm" if rv_nm else None,
        },
        "arch": "rv32im / ilp32 freestanding",
        "profile": "LITENPU_PROFILE_BAREMETAL=1",
        "source_count": len(sources),
        "compiled_objects": len(objects),
        "failed_compiles": failures,
        "forbidden_undefined_symbols": forbidden_undef,
        "zero_heap_and_freestanding_ok": (not failures and not forbidden_undef),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "note": (
            "Cached host RV32 freestanding compile audit of shared driver/common + "
            "driver/backends/backend_baremetal.c under LITENPU_PROFILE_BAREMETAL=1 with "
            "-Wall -Wextra -Werror and forbidden heap/libc symbol scan."
        ),
    }
    try:
        payload = dict(res, digest=digest)
        result_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    except OSError:
        pass
    _CROSS_AUDIT_CACHE = res
    return res


# Model-Specific Bare-Metal Analysis & Blocker Classification -------------------------------------

def analyze_baremetal(
    compiled: CompiledPackage,
    hw_config: HardwareConfig,
    *,
    structure: dict[str, Any] | None = None,
    adapter: dict[str, Any] | None = None,
    host_runner_probe: dict[str, Any] | None = None,
    run_cross_check: bool = True,
    l2_size_bytes: int = 0,
) -> dict[str, Any]:
    """Full current-bare-metal-main analysis section for a compiled model."""
    if structure is None:
        from test.profiling.structural import profile_structure
        structure = profile_structure(compiled, hw_config)
    comp = structure["compile"]
    static = baremetal_static_audit()
    cross = baremetal_cross_compile_audit() if run_cross_check else {
        "available": False, "reason": "skipped by option",
    }
    probe = host_runner_probe if isinstance(host_runner_probe, dict) else {
        "available": False, "error": "host mock runner probe not run",
    }

    hdr = compiled.header
    pkg_bytes = len(compiled.pkg_bytes)
    arena_bytes = int(comp.get("arena_bytes") or 0)
    num_layers = int(comp.get("num_layers") or 0)
    num_in = int(comp.get("num_inputs") or 1)
    num_out = int(comp.get("num_outputs") or 1)
    req_feats = int(comp.get("required_feature_mask") or 0)
    req_onchip_kb = int(comp.get("required_onchip_kb") or 0)
    hybrid_layers = int(comp.get("hybrid_layers") or 0)
    shared = static["shared_driver_common_static"]
    alias_risk = bool(shared.get("descriptor_buffer_aliasing_risk"))
    alias_paths = shared.get("descriptor_buffer_aliasing_paths", {})
    l2_bytes = max(0, int(l2_size_bytes or 0))
    l2_enabled = l2_bytes > 0

    runner_slots_bm = int(shared.get("runner_static_max_slots_baremetal_profile") or 0)
    context_slots_bm = int(shared.get("context_static_contexts_baremetal_profile") or 0)
    session_models_bm = int(shared.get("session_static_models_baremetal_profile") or 0)
    session_sessions_bm = int(shared.get("session_static_sessions_baremetal_profile") or 0)
    session_async_bm = int(shared.get("session_async_slots") or 0)
    static_pool_checks = {
        "num_layers": num_layers,
        "runner_static_max_layers": RUNNER_STATIC_MAX_LAYERS,
        "layers_within_static_max": num_layers <= RUNNER_STATIC_MAX_LAYERS,
        "num_inputs": num_in,
        "num_outputs": num_out,
        "runner_static_max_io": RUNNER_STATIC_MAX_IO,
        "io_within_static_max": num_in <= RUNNER_STATIC_MAX_IO and num_out <= RUNNER_STATIC_MAX_IO,
        "arena_bytes": arena_bytes,
        "backend_default_bss_arena_bytes": BACKEND_BM_DEFAULT_ARENA_BYTES,
        "arena_fits_default_backend_bss_fallback": arena_bytes <= BACKEND_BM_DEFAULT_ARENA_BYTES,
        "backend_high_dram_arena_bytes": BACKEND_BM_HIGH_DRAM_ARENA_BYTES,
        "arena_fits_high_dram_path": arena_bytes <= BACKEND_BM_HIGH_DRAM_ARENA_BYTES,
        "required_onchip_kb": req_onchip_kb,
        "config_onchip_arena_kb": int(hw_config.onchip_arena_kb),
        "onchip_fits_config": req_onchip_kb <= int(hw_config.onchip_arena_kb),
        "backed_by_shared_driver_common": bool(shared.get("profile_baremetal_defines_present")),
        "profile_baremetal_macros_ok": bool(shared.get("profile_baremetal_macros_ok")),
        "runner_static_slots_baremetal": runner_slots_bm,
        "context_static_contexts_baremetal": context_slots_bm,
        "session_static_models_baremetal": session_models_bm,
        "session_static_sessions_baremetal": session_sessions_bm,
        "session_async_slots_baremetal": session_async_bm,
        "single_static_runner_slot": runner_slots_bm == 1,
        "uses_baremetal_backend_static_allocator": bool(
            static["baremetal_backend_static"].get("static_coalescing_arena_allocator")
        ),
        "hybrid_layers": hybrid_layers,
        "descriptor_buffer_aliasing_risk": alias_risk,
        "descriptor_buffer_aliasing_paths": alias_paths,
        "baked_graph_descriptor_aliasing_risk_active": bool(alias_risk and hybrid_layers > 0),
        "descriptor_buffer_aliasing_note": shared.get("descriptor_buffer_aliasing_note") if alias_risk else None,
        "host_mock_runner_probe_available": bool(probe.get("available")) if isinstance(probe, dict) else False,
        "host_mock_runner_probe_runner_run_0ulp": (
            ((probe.get("runner_run") or {}).get("gold_check") or {}).get("match")
            if isinstance(probe, dict) and probe.get("available") else None
        ),
        "host_mock_runner_probe_batch_0ulp": (
            ((probe.get("batch") or {}).get("gold_check") or {}).get("match")
            if isinstance(probe, dict) and probe.get("available") else None
        ),
        "package_bytes": pkg_bytes,
        "input_bytes": int(hdr.input_bytes),
        "input_storage_bytes": int(comp.get("input_storage_bytes") or hdr.input_bytes),
        "input_prepack_required": bool(comp.get("input_prepack_required", False)),
        "output_bytes": int(hdr.output_bytes),
    }

    pure = bool(comp.get("pure_hw_single_seg"))
    cpu_layers = int(comp.get("cpu_fallback_layers") or 0)
    layout_req = (
        bool(((adapter or {}).get("boundary_io") or {}).get("layout_transpose", {}).get("any_required"))
        if adapter else None
    )
    fp32_req = (
        bool(((adapter or {}).get("boundary_io") or {}).get("fp32_boundary", {}).get("any_required"))
        if adapter else None
    )

    def _b(id_, scope, source, note, active=True):
        return {
            "id": id_,
            "scope": scope,
            "source": source,
            "note": note,
            "active_for_model": bool(active),
        }

    blockers = {
        "linux_only": [
            _b(
                "linux_kernel_driver_wait_queue_irq_bo_sync",
                "linux_only", "driver/kernel/, driver/backends/backend_npu_dev.c",
                "Linux npu:// path requires kernel driver (ioctl/submit/fence/BO_SYNC/IRQ wait_event). "
                "Current bare-metal main has no kernel driver; backend_baremetal.c polls WFI/IRQ or timeout "
                "and BO sync is local cache flush.",
            ),
            _b(
                "linux_adapter_logical_layout_and_fp32_boundary_staging",
                "linux_only", "adapters/onnxruntime, adapters/executorch, driver/common/litenpu_exec_io.c, driver/common/litenpu_exec_shape_cache.c",
                "ORT/ET Linux framework path passes LOGICAL host views without BO -> layout transpose, "
                "FP32 quant/dequant, session staging + runner arena double copy. Current bare-metal main uses "
                "raw quantized buffers and directly calls the runner API.",
                active=bool(layout_req or fp32_req) if (layout_req is not None or fp32_req is not None) else True,
            ),
            _b(
                "linux_session_run_batch_async_fastpath",
                "linux_only", "driver/common/litenpu_exec_async.c, driver/common/litenpu_exec_core.c, driver/common/litenpu_runner*.c",
                "Linux session run_batch/async fast path depends on pure_hw_single_seg; current bare-metal "
                "main drives runner_run_batch_bo on its Wishbone batch path with raw quantized frames.",
                active=not pure,
            ),
            _b(
                "linux_optional_torch_executorch_sdk",
                "linux_only", "adapters/executorch, adapters/onnxruntime",
                "ExecuTorch AOT Edge dialect / ORT plugin runtime require host framework SDKs; not applicable "
                "to bare-metal firmware.",
            ),
        ],
        "baremetal_only": [
            _b(
                "baremetal_main_backend_static_arena_and_pool_limits",
                "baremetal_only", "driver/backends/backend_baremetal.c, driver/common/litenpu_runner*.c, driver/common/litenpu_internal.h",
                f"Current bare-metal main uses shared driver/common static pools under LITENPU_PROFILE_BAREMETAL=1 "
                f"({runner_slots_bm} runner/context slots, {session_models_bm} models, {session_sessions_bm} sessions, "
                f"{session_async_bm} async slots/session, 64 BO / 32 job slots, 256 max layers / 32 max IO) plus "
                f"backend_baremetal.c static coalescing arena ({BACKEND_BM_DEFAULT_ARENA_BYTES}B BSS fallback, "
                f"{BACKEND_BM_HIGH_DRAM_ARENA_BYTES}B high-DRAM path, max {BACKEND_BM_MAX_ALLOC_BLOCKS} blocks).",
                active=(arena_bytes > BACKEND_BM_DEFAULT_ARENA_BYTES or num_layers > RUNNER_STATIC_MAX_LAYERS),
            ),
            _b(
                "baremetal_main_litex_dual_cache_flush_cost",
                "baremetal_only", "driver/backends/backend_baremetal.c",
                (
                    f"Configured L2 size={l2_bytes} B. backend_baremetal.c performs CPU D-Cache maintenance "
                    "at CPU<->DMA sync boundaries; the dual CPU D-cache + L2 flush cost and the "
                    "demo/baremetal/main.c zero_copy_coherent disable gate apply only when CONFIG_L2_SIZE>0."
                ),
                active=l2_enabled,
            ),
            _b(
                "baremetal_main_wishbone_bridge_doorbell_double_buffer",
                "baremetal_only", "demo/baremetal/main.c",
                "Current bare-metal main Phase 3 runs a Wishbone batch bridge: 1-2 buffer ping-pong slots, "
                "doorbell IRQ/WFI (or spin) wait, runner_run_batch_bo, WB checksum, cache syncs and completion "
                "spin. This drives batch/zero-copy behavior on bare-metal targets.",
            ),
            _b(
                "baremetal_main_static_descriptor_buffer_aliasing",
                "baremetal_only", "driver/common/litenpu_runner*.c",
                "Baked HW graph descriptors (`runner->desc_buf`) and runtime/hybrid streaming scratch "
                "(`runner->stream_desc_buf`) use disjoint storage on static bare-metal, caller-static-desc, "
                "and heap/Linux/host paths; active only if source static audit detects stream emission reusing "
                "`runner->desc_buf`. Host mock runner probe exercises production default enable_hw_baking=true.",
                active=bool(alias_risk and hybrid_layers > 0),
            ),
            _b(
                "baremetal_main_demo_feeder_low_priority",
                "baremetal_only", "demo/baremetal/fpga_img_batch_feeder.py, demo/baremetal/hw_wishbone_doorbell_demo.py",
                "Reference feeder/doorbell scripts are low-priority integration helpers; host simulations are "
                "opt-in and not part of per-model sweeps.",
                active=False,
            ),
        ],
        "shared": [
            _b(
                "shared_compiler_cpu_hybrid_boundary_layers",
                "shared", "compiler/lowering_passes.py, compiler/lowering.py, driver/common/litenpu_runner*.c",
                "Compiler-inserted CPU/hybrid boundaries (legacy/fallback channel PAD, GAP/GEMM IM2COL_NEEDED, "
                "non-pure-HW plan) affect Linux session/runner and current bare-metal runner paths. Package ABI v6 "
                "removes the entry channel PAD CPU layer via runtime/session input prepack.",
                active=(not pure or cpu_layers > 0 or hybrid_layers > 0),
            ),
            _b(
                "shared_input_prepack_runtime_boundary",
                "shared", "compiler/lowering_passes.py, compiler/lowering.py, driver/common/litenpu_runner*.c, driver/common/litenpu_exec_io.c, driver/common/litenpu_exec_shape_cache.c",
                (
                    "Package ABI v6 input prepack contract: runtime/session/emulator prepack logical input rows "
                    "into padded internal rows (trailing channels filled with input zero-point) with fused "
                    "layout/FP32-quantize where applicable; no CPU fallback graph layer. Runner direct-in zero-copy "
                    "from a caller BO requires prepacked storage layout (`storage_bytes`)."
                ),
                active=bool(comp.get("input_prepack_required", False)),
            ),
            _b(
                "shared_tile_padding_and_weight_quant",
                "shared", "compiler/lowering.py, compiler/packer.py, driver/common/litenpu_runner*.c",
                "Tile padding ratio, W4A8 online unpack/group quant and CPU-only op fallbacks are baked into the "
                "package shared by Linux and bare-metal stacks.",
            ),
            _b(
                "shared_zero_malloc_freestanding_runtime",
                "shared", "driver/common/, driver/backends/backend_baremetal.c",
                "Freestanding zero-malloc/static-pool constraints apply to driver/common + backend_baremetal.c "
                "for current bare-metal main; Linux also compiles the same shared driver/common files.",
            ),
        ],
    }

    path_comparison = {
        "linux_path": {
            "uri": "npu://",
            "requires_kernel_driver": True,
            "requires_framework_adapter": True,
            "uses_driver_common_session_runner": True,
            "adapter_layout_transpose_required": layout_req,
            "adapter_fp32_boundary_required": fp32_req,
            "batch_fastpath_eligible_pure_hw_single_seg": pure,
            "non_pure_hw_async_sync_fallback": not pure,
        },
        "current_baremetal_main_path": {
            "uri": "baremetal://0",
            "entrypoint": "demo/baremetal/main.c",
            "requires_kernel_driver": False,
            "uses_driver_common_runner": True,
            "uses_backend_baremetal": True,
            "uses_driver_common_session": False,
            "static_pools_profile_baremetal": True,
            "raw_quantized_io_expected": True,
            "layout_transpose_required": False,
            "input_prepack_required": bool(comp.get("input_prepack_required", False)),
            "input_prepack": comp.get("input_prepack"),
            "input_storage_bytes": int(comp.get("input_storage_bytes") or hdr.input_bytes),
            "runner_prepack_required_for_logical_frames": bool(comp.get("input_prepack_required", False)),
            "batch_fastpath_eligible_pure_hw_single_seg": pure,
            "num_steps": int(comp.get("num_steps") or 0),
            "hybrid_layers": hybrid_layers,
            "arena_bo_static_allocator_max_blocks": BACKEND_BM_MAX_ALLOC_BLOCKS,
            "wishbone_bridge_static_present": bool(
                static["current_main_static"]["markers"].get("phase3_wishbone_bridge")
            ),
            "double_buffering_static_present": bool(
                static["current_main_static"]["markers"].get("phase3_double_buffer_pingpong")
            ),
            "zero_copy_coherent_gate_present": bool(
                static["current_main_static"]["markers"].get("phase3_zero_copy_coherent_gate")
            ),
            "host_mock_runner_probe_available": bool(probe.get("available")) if isinstance(probe, dict) else False,
            "host_probe_enable_hw_baking": (
                probe.get("enable_hw_baking") if isinstance(probe, dict) else None
            ),
            "host_probe_runner_run_0ulp": (
                ((probe.get("runner_run") or {}).get("gold_check") or {}).get("match")
                if isinstance(probe, dict) and probe.get("available") else None
            ),
            "host_probe_batch_0ulp": (
                ((probe.get("batch") or {}).get("gold_check") or {}).get("match")
                if isinstance(probe, dict) and probe.get("available") else None
            ),
            "configured_l2_size_bytes": l2_bytes,
            "l2_cache_configured": l2_enabled,
            "dual_cache_flush_cost_active": l2_enabled,
        },
    }

    return {
        "available": True,
        "kind": "current_baremetal_main_analysis",
        "static_audit": static,
        "cross_compile_audit": cross,
        "host_runner_probe": probe,
        "model_baremetal": {
            "package_bytes": pkg_bytes,
            "num_layers": num_layers,
            "num_inputs": num_in,
            "num_outputs": num_out,
            "input_bytes": int(hdr.input_bytes),
            "input_storage_bytes": int(comp.get("input_storage_bytes") or hdr.input_bytes),
            "input_prepack_required": bool(comp.get("input_prepack_required", False)),
            "input_prepack": comp.get("input_prepack"),
            "output_bytes": int(hdr.output_bytes),
            "required_feature_mask": req_feats,
            "required_features": HWFeature.format_expr(HWFeature(req_feats)) if req_feats <= 0xF else str(req_feats),
            "tile_m": int(hw_config.tile_m),
            "tile_n": int(hw_config.tile_n),
            "tile_k": int(hw_config.tile_k),
            "simd_k": int(hw_config.simd_k),
            "pure_hw_single_seg": pure,
            "cpu_fallback_layers": cpu_layers,
            "hybrid_layers": hybrid_layers,
            "configured_l2_size_bytes": l2_bytes,
            "l2_cache_configured": l2_enabled,
            "static_pool_checks": static_pool_checks,
            "path_class": "current_baremetal_main",
        },
        "path_comparison": path_comparison,
        "blockers": blockers,
        "out_of_scope_note": OUT_OF_SCOPE_NOTE,
        "scope_note": (
            "kernel_driver + linux_specific_library are Linux-only; current bare-metal main has no kernel "
            "driver. Bare-metal attribution uses baremetal_specific_code (backend_baremetal.c / "
            "demo/baremetal/main.c) and shared_common_library:driver/common with path_relevance=baremetal_main."
        ),
    }


__all__ = [
    "OUT_OF_SCOPE_NOTE",
    "baremetal_topology",
    "baremetal_static_audit",
    "baremetal_cross_compile_audit",
    "analyze_baremetal",
]
