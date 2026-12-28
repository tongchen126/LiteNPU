"""Stage 1 WP D1.12: Adapter public-interface compilation & include-boundary checks.

Fast host-only checks (no hardware required) guarding the adapter public ABI
boundary against the ``LITENPU_1.1`` ``driver/include/litenpu.h`` surface:

1. Static source scan of ALL ``.c``, ``.h``, and ``.cpp`` files under
   ``adapters/onnxruntime/``, ``adapters/executorch/``, and ``adapters/common/``
   confirming they include ONLY public ``driver/include/litenpu.h`` (plus
   ``litenpu_hw_info.h`` / ``litenpu_monitor.h`` if applicable), adapter-local /
   adapter-common headers, and standard/framework headers — NEVER
   ``driver/include/internal/*``, ``driver/kernel/*``, ``uapi/litenpu.h``,
   ``driver/common/*``, ``driver/backends/*``, ``software/*``, or ``compiler/*``.
2. Strict C99 compilation probe (``gcc -std=c99 -Wall -Wextra -Werror
   -Idriver/include -fsyntax-only`` using ONLY ``-Idriver/include``) exercising
   all ``LITENPU_1.0`` + new ``LITENPU_1.1`` public BO declarations
   (``litenpu_bo_alloc_ex``, ``litenpu_bo_subview``, ``litenpu_bo_write``,
   ``litenpu_bo_read``, ``litenpu_bo_alloc_caps``, ``litenpu_bo_import_userptr``,
   ``LITENPU_BO_FLAG_DEVICE_ONLY``, ``litenpu_bo_alloc_caps_t``,
   ``LITENPU_DRV_VERSION == 0x00050000u``), plus negative isolation verification
   that internal headers cannot be resolved through ``-Idriver/include`` alone.
3. Strict C99 object compilation of ``adapters/onnxruntime/litenpu_ort_custom_op.c``
   with ONLY ``-Idriver/include`` (NEVER ``-Idriver/include/internal`` or
   ``-Idriver/common``), verified against a minimal local mock
   ``onnxruntime_c_api.h`` fixture under
   ``${LITENPU_BUILD_DIR:-build}/test_adapter_public_abi_boundary/``, against
   real host ORT headers when available, and against the header's built-in
   fallback ABI, with ``-H`` transitive preprocessor include-trace auditing.
"""

from __future__ import annotations

import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import unittest

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

def _fallback_get_build_dir(*parts: str | os.PathLike[str]) -> Path:
    build_base = Path(os.environ.get("LITENPU_BUILD_DIR", "build"))
    if not build_base.is_absolute():
        build_base = _REPO_ROOT / build_base
    return build_base.joinpath(*parts)


def _fallback_get_tool_env() -> dict[str, str]:
    return os.environ.copy()


try:
    from litenpu.common import get_build_dir, get_tool_env  # noqa: E402
except ModuleNotFoundError:
    get_build_dir = _fallback_get_build_dir
    get_tool_env = _fallback_get_tool_env
from tools import check_layers as cl  # noqa: E402


_ADAPTER_SOURCE_DIRS = (
    "adapters/onnxruntime",
    "adapters/executorch",
    "adapters/common",
)

_ADAPTER_SOURCE_SUFFIXES = frozenset({".c", ".h", ".cpp"})

_PUBLIC_DRIVER_HEADERS = frozenset({
    "litenpu.h",
    "driver/include/litenpu.h",
    "litenpu_hw_info.h",
    "driver/include/litenpu_hw_info.h",
    "litenpu_monitor.h",
    "driver/include/litenpu_monitor.h",
})

_PUBLIC_DRIVER_BASENAMES = frozenset({
    "litenpu.h",
    "litenpu_hw_info.h",
    "litenpu_monitor.h",
})

_FORBIDDEN_REPO_PREFIXES = (
    "driver/",
    "include/internal/",
    "internal/",
    "kernel/",
    "uapi/",
    "backends/",
    "backend/",
    "compiler/",
    "software/",
    "core/",
    "soc/",
    "targets/",
    "bench/",
    "test/",
)

_FORBIDDEN_REPO_SUBPATH_MARKERS = (
    "driver/include/internal/",
    "include/internal/",
    "driver/kernel/",
    "driver/common/",
    "driver/backends/",
    "driver/backend/",
    "uapi/",
)

_INCLUDE_LINE_RE = re.compile(r'^\s*#\s*include\s*([<"])([^>"]+)[>"]')
_HAS_INCLUDE_RE = re.compile(r'__has_include\s*\(\s*([<"])([^>"]+)[>"]\s*\)')
_C_COMMENT_OR_STRING_RE = re.compile(
    r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'',
    re.DOTALL,
)
_GCC_TRACE_LINE_RE = re.compile(r"^\.+\s+(.+?)\s*$")


def _find_tool(env_var: str, *names: str) -> str | None:
    candidate = os.environ.get(env_var, "").strip()
    if candidate:
        resolved = shutil.which(candidate)
        return resolved or candidate
    for name in names:
        resolved = shutil.which(name)
        if resolved:
            return resolved
    return None


def _strip_c_comments(text: str) -> str:
    """Strip C/C++ comments while preserving line numbers and string literals."""

    def _repl(match: re.Match[str]) -> str:
        token = match.group(0)
        if token.startswith("/*"):
            return "\n" * token.count("\n")
        if token.startswith("//"):
            return ""
        return token

    return _C_COMMENT_OR_STRING_RE.sub(_repl, text)


def _norm_include(raw: str) -> str:
    norm = raw.strip().replace("\\", "/")
    while norm.startswith("./"):
        norm = norm[2:]
    return norm


def _collect_forbidden_header_basenames() -> frozenset[str]:
    """Enumerate forbidden internal/kernel/common/backend/software header basenames."""
    names: set[str] = set()
    scan_specs = (
        (_REPO_ROOT / "driver" / "include" / "internal", ("*.h",)),
        (_REPO_ROOT / "driver" / "common", ("*.h", "*.c")),
        (_REPO_ROOT / "driver" / "backends", ("*.h", "*.c")),
        (_REPO_ROOT / "driver" / "kernel", ("*.h",)),
        (_REPO_ROOT / "software" / "include", ("*.h",)),
    )
    for base_dir, globs in scan_specs:
        if not base_dir.is_dir():
            continue
        for pattern in globs:
            for path in base_dir.rglob(pattern):
                if path.name in _PUBLIC_DRIVER_BASENAMES:
                    # `uapi/litenpu.h` shares the basename `litenpu.h` with public
                    # `driver/include/litenpu.h`; path-marker rules reject any
                    # `uapi/`/`kernel/`-prefixed form while allowing bare public
                    # `"litenpu.h"`.
                    continue
                names.add(path.name)
    return frozenset(names)


def _extract_include_targets(text: str) -> list[tuple[int, str, str, str]]:
    """Return `(lineno, kind, delim, raw_target)` for `#include` and `__has_include`."""
    cleaned = _strip_c_comments(text)
    results: list[tuple[int, str, str, str]] = []
    for lineno, line in enumerate(cleaned.splitlines(), 1):
        inc_match = _INCLUDE_LINE_RE.match(line)
        if inc_match:
            results.append((lineno, "#include", inc_match.group(1), inc_match.group(2)))
        for has_match in _HAS_INCLUDE_RE.finditer(line):
            results.append((lineno, "__has_include", has_match.group(1), has_match.group(2)))
    return results


def _has_forbidden_marker(norm_lower: str) -> bool:
    stripped = norm_lower
    while stripped.startswith("../"):
        stripped = stripped[3:]
    if stripped.startswith(_FORBIDDEN_REPO_PREFIXES):
        return True
    for marker in _FORBIDDEN_REPO_SUBPATH_MARKERS:
        if stripped.startswith(marker) or ("/" + marker) in norm_lower:
            return True
    return False


def _resolves_to_allowed_adapter_header(rel_path: str, norm_inc: str) -> bool:
    """Return True if a quoted include stays in the file's adapter dir or adapters/common."""
    src_rel = Path(rel_path)
    if len(src_rel.parts) < 3 or src_rel.parts[0] != "adapters":
        return False
    adapter_subdir = src_rel.parts[1]
    resolved_parts = os.path.normpath(
        os.path.join(src_rel.parent.as_posix(), norm_inc)
    ).replace("\\", "/")
    if resolved_parts.startswith("../") or resolved_parts == "..":
        return False
    allowed_prefixes = (
        f"adapters/{adapter_subdir}/",
        "adapters/common/",
    )
    if resolved_parts.startswith(allowed_prefixes):
        return True
    # Also permit bare header basenames located directly inside adapters/common/.
    if "/" not in norm_inc and (_REPO_ROOT / "adapters" / "common" / norm_inc).is_file():
        return True
    return False


def _audit_adapter_source_includes(
    rel_path: str,
    text: str,
    forbidden_basenames: frozenset[str],
    *,
    require_existing_local: bool = True,
) -> list[str]:
    """Audit all `#include` and `__has_include` directives in one adapter source file."""
    errors: list[str] = []
    for lineno, kind, delim, raw_target in _extract_include_targets(text):
        norm = _norm_include(raw_target)
        lower = norm.lower()
        base = Path(norm).name

        if delim == '"' and norm in _PUBLIC_DRIVER_HEADERS:
            continue

        if _has_forbidden_marker(lower):
            errors.append(
                f"{rel_path}:{lineno}: forbidden {kind} path {raw_target!r}"
            )
            continue

        if base in forbidden_basenames:
            errors.append(
                f"{rel_path}:{lineno}: forbidden {kind} internal/common/kernel header {raw_target!r}"
            )
            continue

        if delim == '"':
            if _resolves_to_allowed_adapter_header(rel_path, norm):
                if require_existing_local:
                    resolved = (_REPO_ROOT / Path(rel_path).parent / norm).resolve()
                    common_alt = (_REPO_ROOT / "adapters" / "common" / norm).resolve()
                    if not resolved.is_file() and not common_alt.is_file():
                        errors.append(
                            f"{rel_path}:{lineno}: local {kind} target {raw_target!r} does not exist"
                        )
                continue
            errors.append(
                f"{rel_path}:{lineno}: disallowed quoted {kind} {raw_target!r} "
                "(only public driver/include/litenpu*.h and adapter-local/common headers allowed)"
            )
        else:
            # Angled `#include <...>` / `__has_include(<...>)`: allow standard C/C++/POSIX
            # and external framework headers, plus bare public headers; reject any repo/NPU
            # private or relative paths.
            if ".." in norm.split("/"):
                errors.append(
                    f"{rel_path}:{lineno}: relative traversal in angled {kind} <{raw_target}>"
                )
                continue
            if norm in _PUBLIC_DRIVER_BASENAMES:
                continue
            if base in _PUBLIC_DRIVER_BASENAMES and "/" in norm:
                errors.append(
                    f"{rel_path}:{lineno}: prefixed angled {kind} <{raw_target}> is forbidden"
                )
                continue
            if base.lower().startswith(("litenpu", "npu_", "npu.")):
                errors.append(
                    f"{rel_path}:{lineno}: non-public LiteNPU angled {kind} <{raw_target}>"
                )
                continue
    return errors


def _parse_gcc_header_trace(stderr_text: str) -> list[str]:
    headers: list[str] = []
    for line in stderr_text.splitlines():
        match = _GCC_TRACE_LINE_RE.match(line)
        if match:
            headers.append(match.group(1).strip())
    return headers


def _check_header_trace_for_forbidden_repo_paths(
    trace_headers: list[str],
    repo_root: Path,
) -> list[str]:
    """Ensure gcc `-H` transitive includes never enter forbidden repo directories."""
    bad: list[str] = []
    forbidden_rel_prefixes = (
        "driver/include/internal/",
        "driver/common/",
        "driver/backends/",
        "driver/kernel/",
        "software/",
        "compiler/",
        "core/",
        "soc/",
        "targets/",
    )
    resolved_root = repo_root.resolve()
    for raw in trace_headers:
        p = Path(raw)
        if not p.is_absolute():
            p = (repo_root / p).resolve()
        else:
            p = p.resolve()
        try:
            rel = p.relative_to(resolved_root).as_posix()
        except ValueError:
            # System header outside the repository tree.
            continue
        if rel.startswith(forbidden_rel_prefixes):
            bad.append(rel)
    return bad


def _detect_host_ort_cflags(cc: str, env: dict[str, str]) -> list[str] | None:
    """Detect real host ORT C API headers without hardcoded paths (mirrors driver/ort.mk).

    Returns a list of extra `-I...` flags if real host `<onnxruntime_c_api.h>` or
    `<onnxruntime/onnxruntime_c_api.h>` is available (possibly `[]` when found on
    the compiler's default include search path), or `None` when absent.
    """
    ort_inc = os.environ.get("ORT_INCLUDE_DIR", "").strip()
    extra_flags: list[str] = []
    if ort_inc:
        extra_flags = ["-I", ort_inc]
    else:
        pkg_cfg = shutil.which("pkg-config")
        if pkg_cfg:
            proc = subprocess.run(
                [pkg_cfg, "--cflags-only-I", "libonnxruntime"],
                cwd=str(_REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                extra_flags = shlex.split(proc.stdout.strip())

    probe_src = (
        "#if defined(__has_include) && "
        "(__has_include(<onnxruntime_c_api.h>) || "
        "__has_include(<onnxruntime/onnxruntime_c_api.h>))\n"
        "int litenpu_has_host_ort_c_api = 1;\n"
        "#else\n"
        "#error host_ort_c_api_missing\n"
        "#endif\n"
    )
    proc = subprocess.run(
        [cc, *extra_flags, "-E", "-x", "c", "-"],
        input=probe_src,
        cwd=str(_REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    if proc.returncode == 0:
        return extra_flags
    return None


def _parse_version_script_symbols(map_path: Path) -> dict[str, set[str]]:
    """Parse `driver/liblitenpu.map` version blocks into `{version_tag: {symbols}}`."""
    text = _strip_c_comments(map_path.read_text(encoding="utf-8"))
    versions: dict[str, set[str]] = {}
    block_re = re.compile(r"([A-Za-z0-9_.-]+)\s*\{(.*?)\}\s*[^;]*;", re.DOTALL)
    for match in block_re.finditer(text):
        ver_name = match.group(1).strip()
        body = match.group(2)
        in_global = False
        syms: set[str] = set()
        for raw_line in body.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            if line == "global:":
                in_global = True
                continue
            if line == "local:":
                in_global = False
                continue
            if in_global and line.endswith(";"):
                sym = line[:-1].strip()
                if sym and sym != "*":
                    syms.add(sym)
        versions[ver_name] = syms
    return versions


def _synthetic_adapter_v1_1_probe_source() -> str:
    """Synthetic strict-C99 adapter TU exercising all LITENPU_1.0 + LITENPU_1.1 public APIs."""
    return r"""/*
 * Synthetic strict-C99 adapter translation unit compiled with ONLY
 * `-Idriver/include` (never `-Idriver/include/internal` or `-Idriver/common`).
 */
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "litenpu.h"

#define SA(cond, name) typedef char litenpu_adapter_sa_##name[(cond) ? 1 : -1]

/* LITENPU_1.1 version & BO flag/capability ABI constants */
SA(LITENPU_DRV_VERSION == 0x00050000u, drv_version_5_0);
SA(LITENPU_BO_FLAG_DEVICE_ONLY == (1u << 8), bo_flag_device_only);
SA(LITENPU_BO_IMPORT_FLAG_WRITE == (1u << 16), bo_import_flag_write);
SA((LITENPU_BO_FLAG_DEVICE_ONLY & LITENPU_BO_IMPORT_FLAG_WRITE) == 0u, bo_flags_disjoint);
SA(LITENPU_BO_ALLOC_CAPS_ABI_VERSION == 1u, bo_alloc_caps_abi_v1);
SA(LITENPU_BO_CAP_HOST_VISIBLE == (1u << 0), bo_cap_host_visible);
SA(LITENPU_BO_CAP_DEVICE_ONLY == (1u << 1), bo_cap_device_only);
SA(LITENPU_BO_CAP_SUBVIEW == (1u << 2), bo_cap_subview);
SA(LITENPU_BO_CAP_BO_RW == (1u << 3), bo_cap_bo_rw);
SA(LITENPU_BO_CAP_IMPORT_USERPTR == (1u << 4), bo_cap_import_userptr);
SA(LITENPU_BO_CAP_DEVICE_ONLY_DIRECT_IO == (1u << 5), bo_cap_device_only_direct_io);

/* Fixed 64-byte pointer-free layout of `litenpu_bo_alloc_caps_t` */
SA(sizeof(litenpu_bo_alloc_caps_t) == 64u, bo_alloc_caps_size_64);
SA(offsetof(litenpu_bo_alloc_caps_t, abi_version) == 0u, off_abi_version);
SA(offsetof(litenpu_bo_alloc_caps_t, struct_size) == 4u, off_struct_size);
SA(offsetof(litenpu_bo_alloc_caps_t, caps) == 8u, off_caps);
SA(offsetof(litenpu_bo_alloc_caps_t, supported_alloc_flags) == 12u, off_alloc_flags);
SA(offsetof(litenpu_bo_alloc_caps_t, supported_import_flags) == 16u, off_import_flags);
SA(offsetof(litenpu_bo_alloc_caps_t, min_align_bytes) == 20u, off_min_align);
SA(offsetof(litenpu_bo_alloc_caps_t, userptr_align_bytes) == 24u, off_userptr_align);
SA(offsetof(litenpu_bo_alloc_caps_t, mem_is_device_local) == 28u, off_mem_local);
SA(offsetof(litenpu_bo_alloc_caps_t, max_alloc_bytes) == 32u, off_max_alloc);
SA(offsetof(litenpu_bo_alloc_caps_t, reserved) == 40u, off_reserved);

/* Verify exact C99 signatures for every LITENPU_1.0 and LITENPU_1.1 public API */
size_t adapter_probe_bind_public_api_table(void)
{
    size_t bound = 0u;

    /* LITENPU_1.0 device APIs */
    const char *(*p_strerror)(int) = litenpu_strerror;
    void (*p_dev_cfg_init)(litenpu_device_cfg_t *) = litenpu_device_cfg_init_default;
    int (*p_open)(const char *, const litenpu_device_cfg_t *, litenpu_device_t **) = litenpu_open;
    int (*p_open_uri)(const char *, const litenpu_device_cfg_t *, litenpu_device_t **) = litenpu_open_uri;
    void (*p_close)(litenpu_device_t *) = litenpu_close;
    int (*p_dev_info)(litenpu_device_t *, litenpu_device_info_t *) = litenpu_get_device_info;
    int (*p_hw_info)(litenpu_device_t *, litenpu_hw_info_t *) = litenpu_get_hw_info;
    int (*p_dev_stats)(litenpu_device_t *, litenpu_device_stats_t *) = litenpu_get_device_stats;
    uint32_t (*p_num_cores)(const litenpu_device_t *) = litenpu_get_num_cores;

    /* LITENPU_1.0 BO APIs */
    int (*p_bo_alloc)(litenpu_device_t *, litenpu_bo_usage_t, uint64_t, litenpu_bo_t **) = litenpu_bo_alloc;
    int (*p_bo_free)(litenpu_device_t *, litenpu_bo_t *) = litenpu_bo_free;
    void *(*p_bo_host_ptr)(const litenpu_bo_t *) = litenpu_bo_host_ptr;
    uint64_t (*p_bo_size)(const litenpu_bo_t *) = litenpu_bo_size;
    int (*p_bo_sync)(litenpu_device_t *, litenpu_bo_t *, uint32_t) = litenpu_bo_sync;
    int (*p_bo_sync_range)(litenpu_device_t *, litenpu_bo_t *, uint64_t, uint64_t, uint32_t) = litenpu_bo_sync_range;

    /* LITENPU_1.1 extended BO APIs */
    int (*p_bo_alloc_ex)(litenpu_device_t *, litenpu_bo_usage_t, uint64_t, uint64_t, uint32_t, litenpu_bo_t **) = litenpu_bo_alloc_ex;
    int (*p_bo_subview)(litenpu_device_t *, litenpu_bo_t *, uint64_t, uint64_t, litenpu_bo_t **) = litenpu_bo_subview;
    int (*p_bo_write)(litenpu_device_t *, litenpu_bo_t *, uint64_t, const void *, uint64_t) = litenpu_bo_write;
    int (*p_bo_read)(litenpu_device_t *, litenpu_bo_t *, uint64_t, void *, uint64_t) = litenpu_bo_read;
    int (*p_bo_alloc_caps)(litenpu_device_t *, litenpu_bo_alloc_caps_t *) = litenpu_bo_alloc_caps;
    int (*p_bo_import_userptr)(litenpu_device_t *, litenpu_bo_usage_t, void *, uint64_t, uint32_t, litenpu_bo_t **) = litenpu_bo_import_userptr;

    /* LITENPU_1.0 model & load-diag APIs */
    void (*p_load_diag_init)(litenpu_load_diag_t *) = litenpu_load_diag_init;
    const char *(*p_load_diag_cause_name)(litenpu_load_diag_cause_t) = litenpu_load_diag_cause_name;
    void (*p_model_cfg_init)(litenpu_model_cfg_t *) = litenpu_model_cfg_init_default;
    int (*p_model_load_buf)(litenpu_device_t *, const void *, size_t, const litenpu_model_cfg_t *, litenpu_model_t **) = litenpu_model_load_buffer;
    int (*p_model_load_buf_ex)(litenpu_device_t *, const void *, size_t, const litenpu_model_cfg_t *, litenpu_model_t **, litenpu_load_diag_t *) = litenpu_model_load_buffer_ex;
    int (*p_model_load_buf_shared)(litenpu_device_t *, const void *, size_t, const litenpu_model_cfg_t *, const litenpu_model_t *, litenpu_model_t **, litenpu_load_diag_t *) = litenpu_model_load_buffer_shared;
    int (*p_model_load_file)(litenpu_device_t *, const char *, const litenpu_model_cfg_t *, litenpu_model_t **) = litenpu_model_load_file;
    void (*p_model_destroy)(litenpu_model_t *) = litenpu_model_destroy;
    uint32_t (*p_model_num_in)(const litenpu_model_t *) = litenpu_model_num_inputs;
    uint32_t (*p_model_num_out)(const litenpu_model_t *) = litenpu_model_num_outputs;
    int (*p_model_in_info)(const litenpu_model_t *, uint32_t, litenpu_io_info_t *) = litenpu_model_get_input_info;
    int (*p_model_out_info)(const litenpu_model_t *, uint32_t, litenpu_io_info_t *) = litenpu_model_get_output_info;
    int (*p_model_info)(const litenpu_model_t *, litenpu_model_info_t *) = litenpu_model_get_info;
    int (*p_model_load_diag)(const litenpu_model_t *, litenpu_load_diag_t *) = litenpu_model_get_load_diag;

    /* LITENPU_1.0 execution context APIs */
    void (*p_ctx_cfg_init)(litenpu_context_cfg_t *) = litenpu_context_cfg_init_default;
    int (*p_ctx_create)(const litenpu_model_t *, const litenpu_context_cfg_t *, litenpu_context_t **) = litenpu_model_create_context;
    int (*p_ctx_create_ex)(const litenpu_model_t *, const litenpu_context_cfg_t *, litenpu_context_t **, litenpu_load_diag_t *) = litenpu_model_create_context_ex;
    void (*p_ctx_destroy)(litenpu_context_t *) = litenpu_context_destroy;
    int (*p_ctx_bind_io)(litenpu_context_t *, const char *, const litenpu_tensor_view_t *) = litenpu_context_bind_io;
    int (*p_ctx_run)(litenpu_context_t *, const litenpu_tensor_view_t *, uint32_t, litenpu_tensor_view_t *, uint32_t, litenpu_run_stats_t *) = litenpu_context_run;
    int (*p_ctx_run_async)(litenpu_context_t *, const litenpu_tensor_view_t *, uint32_t, litenpu_tensor_view_t *, uint32_t, litenpu_async_handle_t *) = litenpu_context_run_async;
    int (*p_ctx_poll)(litenpu_context_t *, litenpu_async_handle_t) = litenpu_context_poll;
    int (*p_ctx_wait)(litenpu_context_t *, litenpu_async_handle_t, uint32_t, litenpu_run_stats_t *) = litenpu_context_wait;
    int (*p_ctx_cancel)(litenpu_context_t *, litenpu_async_handle_t) = litenpu_context_cancel;
    int (*p_ctx_run_batch)(litenpu_context_t *, const litenpu_batch_item_t *, uint32_t, uint32_t, litenpu_run_stats_t *) = litenpu_context_run_batch;
    int (*p_run_parallel_group)(const litenpu_parallel_item_t *, uint32_t, uint32_t, litenpu_run_stats_t *) = litenpu_run_parallel_group;
    const char *(*p_ctx_last_err)(const litenpu_context_t *) = litenpu_context_last_error;

    /* LITENPU_1.0 session APIs */
    void (*p_sess_cfg_init)(litenpu_session_cfg_t *) = litenpu_session_cfg_init_default;
    int (*p_sess_create)(const litenpu_model_t *, const litenpu_session_cfg_t *, litenpu_session_t **) = litenpu_session_create;
    void (*p_sess_destroy)(litenpu_session_t *) = litenpu_session_destroy;
    const char *(*p_sess_last_err)(const litenpu_session_t *) = litenpu_session_last_error;
    int (*p_sess_run)(litenpu_session_t *, const litenpu_tensor_view_t *, uint32_t, litenpu_tensor_view_t *, uint32_t, litenpu_run_stats_t *) = litenpu_session_run;
    int (*p_sess_run_async)(litenpu_session_t *, const litenpu_tensor_view_t *, uint32_t, litenpu_tensor_view_t *, uint32_t, litenpu_async_handle_t *) = litenpu_session_run_async;
    int (*p_sess_poll)(litenpu_session_t *, litenpu_async_handle_t) = litenpu_session_poll;
    int (*p_sess_wait)(litenpu_session_t *, litenpu_async_handle_t, uint32_t, litenpu_run_stats_t *) = litenpu_session_wait;
    int (*p_sess_run_batch)(litenpu_session_t *, const litenpu_batch_item_t *, uint32_t, uint32_t, litenpu_run_stats_t *) = litenpu_session_run_batch;

    /* LITENPU_1.0 delegate APIs */
    int (*p_dlg_init)(const char *, const void *, size_t, const litenpu_model_cfg_t *, litenpu_delegate_t **) = litenpu_delegate_init;
    int (*p_dlg_exec)(litenpu_delegate_t *, const litenpu_tensor_view_t *, uint32_t, litenpu_tensor_view_t *, uint32_t, litenpu_run_stats_t *) = litenpu_delegate_execute;
    void (*p_dlg_destroy)(litenpu_delegate_t *) = litenpu_delegate_destroy;
    const char *(*p_dlg_last_err)(const litenpu_delegate_t *) = litenpu_delegate_last_error;
    uint32_t (*p_dlg_num_in)(const litenpu_delegate_t *) = litenpu_delegate_num_inputs;
    uint32_t (*p_dlg_num_out)(const litenpu_delegate_t *) = litenpu_delegate_num_outputs;

    /* LITENPU_1.0 monitor APIs (pulled transitively via `litenpu.h`) */
    int (*p_mon_list)(litenpu_monitor_device_desc_t *, uint32_t, uint32_t *) = litenpu_monitor_list_devices;
    int (*p_mon_open)(const char *, litenpu_monitor_t **) = litenpu_monitor_open;
    void (*p_mon_close)(litenpu_monitor_t *) = litenpu_monitor_close;
    int (*p_mon_info)(litenpu_monitor_t *, litenpu_monitor_info_t *) = litenpu_monitor_get_info;
    int (*p_mon_hw_info)(litenpu_monitor_t *, litenpu_hw_info_t *) = litenpu_monitor_get_hw_info;
    int (*p_mon_query)(litenpu_monitor_t *, litenpu_monitor_snapshot_t *) = litenpu_monitor_query;
    int (*p_mon_clients)(litenpu_monitor_t *, litenpu_monitor_client_t *, uint32_t, uint32_t *) = litenpu_monitor_query_clients;

    bound += (p_strerror != NULL) + (p_dev_cfg_init != NULL) + (p_open != NULL) +
             (p_open_uri != NULL) + (p_close != NULL) + (p_dev_info != NULL) +
             (p_hw_info != NULL) + (p_dev_stats != NULL) + (p_num_cores != NULL) +
             (p_bo_alloc != NULL) + (p_bo_free != NULL) + (p_bo_host_ptr != NULL) +
             (p_bo_size != NULL) + (p_bo_sync != NULL) + (p_bo_sync_range != NULL) +
             (p_bo_alloc_ex != NULL) + (p_bo_subview != NULL) + (p_bo_write != NULL) +
             (p_bo_read != NULL) + (p_bo_alloc_caps != NULL) + (p_bo_import_userptr != NULL) +
             (p_load_diag_init != NULL) + (p_load_diag_cause_name != NULL) +
             (p_model_cfg_init != NULL) + (p_model_load_buf != NULL) +
             (p_model_load_buf_ex != NULL) + (p_model_load_buf_shared != NULL) +
             (p_model_load_file != NULL) + (p_model_destroy != NULL) +
             (p_model_num_in != NULL) + (p_model_num_out != NULL) +
             (p_model_in_info != NULL) + (p_model_out_info != NULL) +
             (p_model_info != NULL) + (p_model_load_diag != NULL) +
             (p_ctx_cfg_init != NULL) + (p_ctx_create != NULL) +
             (p_ctx_create_ex != NULL) + (p_ctx_destroy != NULL) +
             (p_ctx_bind_io != NULL) + (p_ctx_run != NULL) +
             (p_ctx_run_async != NULL) + (p_ctx_poll != NULL) +
             (p_ctx_wait != NULL) + (p_ctx_cancel != NULL) +
             (p_ctx_run_batch != NULL) + (p_run_parallel_group != NULL) +
             (p_ctx_last_err != NULL) + (p_sess_cfg_init != NULL) +
             (p_sess_create != NULL) + (p_sess_destroy != NULL) +
             (p_sess_last_err != NULL) + (p_sess_run != NULL) +
             (p_sess_run_async != NULL) + (p_sess_poll != NULL) +
             (p_sess_wait != NULL) + (p_sess_run_batch != NULL) +
             (p_dlg_init != NULL) + (p_dlg_exec != NULL) +
             (p_dlg_destroy != NULL) + (p_dlg_last_err != NULL) +
             (p_dlg_num_in != NULL) + (p_dlg_num_out != NULL) +
             (p_mon_list != NULL) + (p_mon_open != NULL) + (p_mon_close != NULL) +
             (p_mon_info != NULL) + (p_mon_hw_info != NULL) +
             (p_mon_query != NULL) + (p_mon_clients != NULL);
    return bound;
}

/* Exercise realistic adapter call flow over LITENPU_1.1 public BO APIs */
int adapter_probe_exercise_v1_1_bo_flow(
    litenpu_device_t  *dev,
    litenpu_context_t *ctx,
    const uint8_t     *src_host,
    uint8_t           *dst_host,
    uint64_t           num_bytes)
{
    litenpu_bo_alloc_caps_t caps;
    litenpu_bo_t *root_bo = NULL;
    litenpu_bo_t *sub_bo = NULL;
    litenpu_bo_t *imp_bo = NULL;
    litenpu_tensor_view_t in_view;
    litenpu_tensor_view_t out_view;
    litenpu_run_stats_t stats;
    uint32_t alloc_flags = 0u;
    int rc;

    rc = litenpu_bo_alloc_caps(dev, &caps);
    if (rc != LITENPU_OK) {
        return rc;
    }
    if ((caps.caps & LITENPU_BO_CAP_DEVICE_ONLY) != 0u &&
        (caps.supported_alloc_flags & LITENPU_BO_FLAG_DEVICE_ONLY) != 0u) {
        alloc_flags = LITENPU_BO_FLAG_DEVICE_ONLY;
    }

    rc = litenpu_bo_alloc_ex(
        dev,
        LITENPU_BO_INPUT,
        num_bytes + 64u,
        caps.min_align_bytes,
        alloc_flags,
        &root_bo);
    if (rc != LITENPU_OK) {
        return rc;
    }

    rc = litenpu_bo_subview(dev, root_bo, 64u, num_bytes, &sub_bo);
    if (rc != LITENPU_OK) {
        (void)litenpu_bo_free(dev, root_bo);
        return rc;
    }

    rc = litenpu_bo_write(dev, sub_bo, 0u, src_host, num_bytes);
    if (rc == LITENPU_OK) {
        rc = litenpu_bo_read(dev, sub_bo, 0u, dst_host, num_bytes);
    }

    if (rc == LITENPU_OK &&
        (caps.caps & LITENPU_BO_CAP_IMPORT_USERPTR) != 0u &&
        (caps.supported_import_flags & LITENPU_BO_IMPORT_FLAG_WRITE) != 0u &&
        caps.mem_is_device_local == 0u) {
        rc = litenpu_bo_import_userptr(
            dev,
            LITENPU_BO_OUTPUT,
            dst_host,
            num_bytes,
            LITENPU_BO_IMPORT_FLAG_WRITE,
            &imp_bo);
    }

    litenpu_tensor_view_init(&in_view);
    litenpu_tensor_view_init(&out_view);
    in_view.bo = sub_bo;
    in_view.bo_offset = 0u;
    in_view.dtype = (uint8_t)LITENPU_DTYPE_INT8;
    out_view.bo = (imp_bo != NULL) ? imp_bo : sub_bo;
    out_view.bo_offset = 0u;
    out_view.dtype = (uint8_t)LITENPU_DTYPE_INT8;
    if (rc == LITENPU_OK) {
        rc = litenpu_context_run(ctx, &in_view, 1u, &out_view, 1u, &stats);
    }

    if (imp_bo != NULL) {
        (void)litenpu_bo_free(dev, imp_bo);
    }
    (void)litenpu_bo_free(dev, sub_bo);
    (void)litenpu_bo_free(dev, root_bo);
    return rc;
}
"""


def _minimal_mock_ort_c_api_header() -> str:
    """Minimal self-contained mock `onnxruntime_c_api.h` for public-ABI compile probes."""
    return r"""/* Minimal local mock onnxruntime_c_api.h fixture for D1.12 compile probe. */
#ifndef LITENPU_TEST_MOCK_ONNXRUNTIME_C_API_H
#define LITENPU_TEST_MOCK_ONNXRUNTIME_C_API_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ORT_API_VERSION 17
#define ORT_API_CALL

typedef enum ONNXTensorElementDataType {
    ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED = 0,
    ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT     = 1,
    ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8     = 2,
    ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8      = 3,
    ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16    = 4,
    ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16     = 5,
    ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32     = 6,
    ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64     = 7,
    ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16   = 10,
    ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16  = 16
} ONNXTensorElementDataType;

typedef enum OrtCustomOpInputOutputCharacteristic {
    INPUT_OUTPUT_REQUIRED = 0,
    INPUT_OUTPUT_OPTIONAL = 1,
    INPUT_OUTPUT_VARIADIC = 2
} OrtCustomOpInputOutputCharacteristic;

typedef enum OrtMemType {
    OrtMemTypeCPUInput  = -2,
    OrtMemTypeCPUOutput = -1,
    OrtMemTypeDefault   = 0
} OrtMemType;

typedef enum OrtErrorCode {
    ORT_OK                = 0,
    ORT_FAIL              = 1,
    ORT_INVALID_ARGUMENT  = 2,
    ORT_RUNTIME_EXCEPTION = 6
} OrtErrorCode;

typedef struct OrtStatus                 OrtStatus;
typedef struct OrtSessionOptions         OrtSessionOptions;
typedef struct OrtCustomOpDomain         OrtCustomOpDomain;
typedef struct OrtKernelInfo             OrtKernelInfo;
typedef struct OrtKernelContext          OrtKernelContext;
typedef struct OrtValue                  OrtValue;
typedef struct OrtTensorTypeAndShapeInfo OrtTensorTypeAndShapeInfo;
typedef struct OrtMemoryInfo             OrtMemoryInfo;
typedef struct OrtShapeInferContext      OrtShapeInferContext;
typedef struct OrtApi                    OrtApi;
typedef struct OrtApiBase                OrtApiBase;
typedef struct OrtCustomOp               OrtCustomOp;

typedef struct OrtAllocator {
    uint32_t version;
    void *(ORT_API_CALL *Alloc)(struct OrtAllocator *this_, size_t size);
    void  (ORT_API_CALL *Free)(struct OrtAllocator *this_, void *p);
    const OrtMemoryInfo *(ORT_API_CALL *Info)(const struct OrtAllocator *this_);
    void *(ORT_API_CALL *Reserve)(struct OrtAllocator *this_, size_t size);
} OrtAllocator;

struct OrtApiBase {
    const OrtApi *(ORT_API_CALL *GetApi)(uint32_t version);
    const char   *(ORT_API_CALL *GetVersionString)(void);
};

struct OrtApi {
    OrtStatus   *(ORT_API_CALL *CreateStatus)(OrtErrorCode code, const char *msg);
    OrtErrorCode (ORT_API_CALL *GetErrorCode)(const OrtStatus *status);
    const char  *(ORT_API_CALL *GetErrorMessage)(const OrtStatus *status);
    OrtStatus   *(ORT_API_CALL *CreateCustomOpDomain)(const char *domain, OrtCustomOpDomain **out);
    OrtStatus   *(ORT_API_CALL *CustomOpDomain_Add)(OrtCustomOpDomain *domain, const OrtCustomOp *op);
    OrtStatus   *(ORT_API_CALL *AddCustomOpDomain)(OrtSessionOptions *options, OrtCustomOpDomain *domain);
    OrtStatus   *(ORT_API_CALL *GetTensorMutableData)(OrtValue *value, void **out);
    OrtStatus   *(ORT_API_CALL *GetTensorElementType)(
        const OrtTensorTypeAndShapeInfo *info, ONNXTensorElementDataType *out);
    OrtStatus   *(ORT_API_CALL *GetDimensionsCount)(const OrtTensorTypeAndShapeInfo *info, size_t *out);
    OrtStatus   *(ORT_API_CALL *GetDimensions)(
        const OrtTensorTypeAndShapeInfo *info, int64_t *dim_values, size_t dim_values_length);
    OrtStatus   *(ORT_API_CALL *GetTensorShapeElementCount)(
        const OrtTensorTypeAndShapeInfo *info, size_t *out);
    OrtStatus   *(ORT_API_CALL *GetTensorTypeAndShape)(const OrtValue *value, OrtTensorTypeAndShapeInfo **out);
    OrtStatus   *(ORT_API_CALL *GetAllocatorWithDefaultOptions)(OrtAllocator **out);
    OrtStatus   *(ORT_API_CALL *KernelInfoGetAttribute_int64)(
        const OrtKernelInfo *info, const char *name, int64_t *out);
    OrtStatus   *(ORT_API_CALL *KernelInfoGetAttribute_string)(
        const OrtKernelInfo *info, const char *name, char *out, size_t *size);
    OrtStatus   *(ORT_API_CALL *KernelContext_GetInputCount)(const OrtKernelContext *context, size_t *out);
    OrtStatus   *(ORT_API_CALL *KernelContext_GetOutputCount)(const OrtKernelContext *context, size_t *out);
    OrtStatus   *(ORT_API_CALL *KernelContext_GetInput)(
        const OrtKernelContext *context, size_t index, const OrtValue **out);
    OrtStatus   *(ORT_API_CALL *KernelContext_GetOutput)(
        OrtKernelContext *context, size_t index, const int64_t *dim_values, size_t dim_count, OrtValue **out);
    void         (ORT_API_CALL *ReleaseStatus)(OrtStatus *status);
    void         (ORT_API_CALL *ReleaseValue)(OrtValue *value);
    void         (ORT_API_CALL *ReleaseTensorTypeAndShapeInfo)(OrtTensorTypeAndShapeInfo *info);
    void         (ORT_API_CALL *ReleaseCustomOpDomain)(OrtCustomOpDomain *domain);
    OrtStatus   *(ORT_API_CALL *KernelInfoGetAttributeArray_int64)(
        const OrtKernelInfo *info, const char *name, int64_t *out, size_t *size);
    OrtStatus   *(ORT_API_CALL *KernelInfoGetAttribute_tensor)(
        const OrtKernelInfo *info, const char *name, OrtAllocator *allocator, OrtValue **out);
};

struct OrtCustomOp {
    uint32_t version;
    void *(ORT_API_CALL *CreateKernel)(const OrtCustomOp *op, const OrtApi *api, const OrtKernelInfo *info);
    const char *(ORT_API_CALL *GetName)(const OrtCustomOp *op);
    const char *(ORT_API_CALL *GetExecutionProviderType)(const OrtCustomOp *op);
    ONNXTensorElementDataType (ORT_API_CALL *GetInputType)(const OrtCustomOp *op, size_t index);
    size_t (ORT_API_CALL *GetInputTypeCount)(const OrtCustomOp *op);
    ONNXTensorElementDataType (ORT_API_CALL *GetOutputType)(const OrtCustomOp *op, size_t index);
    size_t (ORT_API_CALL *GetOutputTypeCount)(const OrtCustomOp *op);
    void (ORT_API_CALL *KernelCompute)(void *op_kernel, OrtKernelContext *context);
    void (ORT_API_CALL *KernelDestroy)(void *op_kernel);
    OrtCustomOpInputOutputCharacteristic (ORT_API_CALL *GetInputCharacteristic)(const OrtCustomOp *op, size_t index);
    OrtCustomOpInputOutputCharacteristic (ORT_API_CALL *GetOutputCharacteristic)(const OrtCustomOp *op, size_t index);
    OrtMemType (ORT_API_CALL *GetInputMemoryType)(const OrtCustomOp *op, size_t index);
    int (ORT_API_CALL *GetVariadicInputMinArity)(const OrtCustomOp *op);
    int (ORT_API_CALL *GetVariadicInputHomogeneity)(const OrtCustomOp *op);
    int (ORT_API_CALL *GetVariadicOutputMinArity)(const OrtCustomOp *op);
    int (ORT_API_CALL *GetVariadicOutputHomogeneity)(const OrtCustomOp *op);
    OrtStatus *(ORT_API_CALL *CreateKernelV2)(
        const OrtCustomOp *op, const OrtApi *api, const OrtKernelInfo *info, void **kernel);
    OrtStatus *(ORT_API_CALL *KernelComputeV2)(void *op_kernel, OrtKernelContext *context);
    OrtStatus *(ORT_API_CALL *InferOutputShapeFn)(const OrtCustomOp *op, OrtShapeInferContext *ctx);
    int (ORT_API_CALL *GetStartVersion)(const OrtCustomOp *op);
    int (ORT_API_CALL *GetEndVersion)(const OrtCustomOp *op);
    size_t (ORT_API_CALL *GetMayInplace)(int **input_index, int **output_index);
    void (ORT_API_CALL *ReleaseMayInplace)(int *input_index, int *output_index);
    size_t (ORT_API_CALL *GetAliasMap)(int **input_index, int **output_index);
    void (ORT_API_CALL *ReleaseAliasMap)(int *input_index, int *output_index);
};

#ifdef __cplusplus
}
#endif

#endif /* LITENPU_TEST_MOCK_ONNXRUNTIME_C_API_H */
"""


class TestAdapterPublicAbiBoundary(unittest.TestCase):
    """D1.12 adapter include-boundary and strict-C99 public-ABI compilation tests."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.env = get_tool_env()
        cls.work_dir = get_build_dir("test_adapter_public_abi_boundary")
        cls.work_dir.mkdir(parents=True, exist_ok=True)
        cls.forbidden_basenames = _collect_forbidden_header_basenames()
        cls.cc = _find_tool("CC", "gcc", "cc")
        cls.cxx = _find_tool("CXX", "g++", "c++")

    def test_adapter_sources_include_only_public_and_local_headers(self) -> None:
        """All adapter C/C++/H files include only public litenpu.h + local/common/framework headers."""
        discovered: list[Path] = []
        for rel_dir in _ADAPTER_SOURCE_DIRS:
            root = _REPO_ROOT / rel_dir
            self.assertTrue(root.is_dir(), f"Missing adapter directory: {rel_dir}")
            for path in sorted(root.rglob("*")):
                if path.is_file() and path.suffix in _ADAPTER_SOURCE_SUFFIXES:
                    discovered.append(path)

        rel_paths = {p.relative_to(_REPO_ROOT).as_posix() for p in discovered}
        required_files = {
            "adapters/onnxruntime/litenpu_ort_custom_op.c",
            "adapters/onnxruntime/litenpu_ort_custom_op.h",
            "adapters/onnxruntime/ort_plugin_runner_c.c",
            "adapters/executorch/litenpu_et_backend.h",
            "adapters/executorch/litenpu_et_backend.cpp",
            "adapters/common/litenpu_adapter_io.h",
        }
        self.assertTrue(
            required_files.issubset(rel_paths),
            f"Expected adapter files missing: {sorted(required_files - rel_paths)}",
        )

        # Ensure internal/kernel/common header inventory is non-empty so basename checks are real.
        self.assertIn("litenpu_bo.h", self.forbidden_basenames)
        self.assertIn("litenpu_hw_regs.h", self.forbidden_basenames)
        self.assertIn("litenpu_runtime.h", self.forbidden_basenames)

        all_errors: list[str] = []
        checker_violations: list[str] = []
        for path in discovered:
            rel_path = path.relative_to(_REPO_ROOT).as_posix()
            text = path.read_text(encoding="utf-8")
            all_errors.extend(
                _audit_adapter_source_includes(
                    rel_path,
                    text,
                    self.forbidden_basenames,
                    require_existing_local=True,
                )
            )
            for hit in cl.scan_adapter_c_source(
                rel_path,
                text,
                internal_header_basenames=self.forbidden_basenames,
            ):
                checker_violations.append(
                    f"{hit.path}:{hit.line}: {hit.rule} ({hit.symbol}): {hit.message}"
                )

        self.assertEqual(
            all_errors,
            [],
            "Adapter include-boundary violations found:\n" + "\n".join(all_errors),
        )
        self.assertEqual(
            checker_violations,
            [],
            "check_layers adapter include violations found:\n" + "\n".join(checker_violations),
        )

        # Also verify adapter build definitions never expose internal/common/kernel include paths.
        build_files = (
            _REPO_ROOT / "adapters" / "onnxruntime" / "Makefile",
            _REPO_ROOT / "adapters" / "executorch" / "build_et_runtime.sh",
        )
        forbidden_inc_tokens = (
            "driver/include/internal",
            "driver/common",
            "driver/kernel",
            "driver/backends",
            "compiler/",
        )
        for bf in build_files:
            content = bf.read_text(encoding="utf-8")
            for tok in forbidden_inc_tokens:
                self.assertNotIn(
                    tok,
                    content,
                    f"Forbidden include path token {tok!r} found in {bf.relative_to(_REPO_ROOT)}",
                )

        # Verify driver/Makefile ADAPTER_CFLAGS / ADAPTER_CXXFLAGS only include driver/include.
        drv_mk = (_REPO_ROOT / "driver" / "Makefile").read_text(encoding="utf-8")
        for var_name in ("ADAPTER_CFLAGS", "ADAPTER_CXXFLAGS"):
            m = re.search(rf"^{var_name}\s*:?=\s*(.+)$", drv_mk, re.MULTILINE)
            self.assertIsNotNone(m, f"Missing {var_name} in driver/Makefile")
            rhs = m.group(1)
            self.assertIn("-I$(HERE)/include", rhs)
            for bad in ("include/internal", "/common", "/kernel", "/backends"):
                self.assertNotIn(bad, rhs, f"Forbidden {bad!r} in driver/Makefile {var_name}")

    def test_static_include_auditor_rejects_forbidden_headers_and_accepts_public(self) -> None:
        """Static include auditor catches every forbidden category and accepts valid public/local includes."""
        valid_src = (
            '#include "litenpu.h"\n'
            '#include "driver/include/litenpu.h"\n'
            '#include "litenpu_hw_info.h"\n'
            '#include "litenpu_monitor.h"\n'
            '#include "litenpu_ort_custom_op.h"\n'
            '#include "../common/litenpu_adapter_io.h"\n'
            "#include <stdint.h>\n"
            "#include <onnxruntime_c_api.h>\n"
            "#include <executorch/runtime/core/error.h>\n"
            "/* #include \"uapi/litenpu.h\" */\n"
            "// #include \"driver/include/internal/litenpu_bo.h\"\n"
        )
        self.assertEqual(
            _audit_adapter_source_includes(
                "adapters/onnxruntime/probe_ok.c",
                valid_src,
                self.forbidden_basenames,
                require_existing_local=False,
            ),
            [],
        )

        forbidden_cases = [
            '#include "driver/include/internal/litenpu_bo.h"\n',
            '#include "../../driver/include/internal/litenpu_hw_regs.h"\n',
            '#include "litenpu_bo.h"\n',
            '#include "litenpu_runtime.h"\n',
            '#include "driver/kernel/include/uapi/litenpu.h"\n',
            "#include <uapi/litenpu.h>\n",
            '#include "uapi/litenpu.h"\n',
            '#include "driver/common/litenpu_bo.c"\n',
            '#include "compiler/plan_schema.h"\n',
            '#include "../../core/rtl_internal.h"\n',
            "#include <litenpu_backend.h>\n",
            '#if __has_include("driver/include/internal/litenpu_bo.h")\n#endif\n',
        ]
        for snippet in forbidden_cases:
            errs = _audit_adapter_source_includes(
                "adapters/onnxruntime/probe_bad.c",
                snippet,
                self.forbidden_basenames,
                require_existing_local=False,
            )
            self.assertTrue(
                len(errs) > 0,
                f"Expected static auditor to reject forbidden include snippet: {snippet!r}",
            )

    def test_c99_strict_public_header_probe_v1_0_and_v1_1_bo_api(self) -> None:
        """Synthetic C99 adapter TU exercising LITENPU_1.0 + LITENPU_1.1 compiles with ONLY -Idriver/include."""
        self.assertIsNotNone(self.cc, "Host C compiler (gcc/cc) is required")
        assert self.cc is not None

        public_inc = _REPO_ROOT / "driver" / "include"
        probe_c = self.work_dir / "synthetic_adapter_v1_1_probe.c"
        probe_c.write_text(_synthetic_adapter_v1_1_probe_source(), encoding="utf-8")

        cmd = [
            self.cc,
            "-std=c99",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-H",
            f"-I{public_inc}",
            "-fsyntax-only",
            str(probe_c),
        ]
        proc = subprocess.run(
            cmd,
            cwd=str(_REPO_ROOT),
            env=self.env,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"Strict C99 public-ABI probe failed (rc={proc.returncode}):\n"
            f"CMD: {' '.join(cmd)}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )

        # Verify transitive `-H` includes cover public headers only and never internal/common/kernel.
        trace = _parse_gcc_header_trace(proc.stderr)
        trace_basenames = {Path(h).name for h in trace}
        self.assertIn("litenpu.h", trace_basenames)
        self.assertIn("litenpu_hw_info.h", trace_basenames)
        self.assertIn("litenpu_monitor.h", trace_basenames)
        bad_trace = _check_header_trace_for_forbidden_repo_paths(trace, _REPO_ROOT)
        self.assertEqual(
            bad_trace,
            [],
            f"Public-header C99 probe transitively included forbidden repo headers: {bad_trace}",
        )

        # Confirm version script exports all 6 LITENPU_1.1 BO symbols cleanly.
        ver_syms = _parse_version_script_symbols(_REPO_ROOT / "driver" / "liblitenpu.map")
        expected_v1_1 = {
            "litenpu_bo_alloc_ex",
            "litenpu_bo_subview",
            "litenpu_bo_write",
            "litenpu_bo_read",
            "litenpu_bo_alloc_caps",
            "litenpu_bo_import_userptr",
        }
        self.assertEqual(ver_syms.get("LITENPU_1.1"), expected_v1_1)
        self.assertIn("LITENPU_1.0", ver_syms)
        self.assertTrue(ver_syms["LITENPU_1.0"].isdisjoint(expected_v1_1))

        # Negative isolation probe: `-Idriver/include` alone must NOT resolve internal headers.
        neg_c = self.work_dir / "negative_internal_include_probe.c"
        neg_c.write_text('#include "litenpu_bo.h"\nint x;\n', encoding="utf-8")
        neg_proc = subprocess.run(
            [
                self.cc,
                "-std=c99",
                "-Wall",
                "-Wextra",
                "-Werror",
                f"-I{public_inc}",
                "-fsyntax-only",
                str(neg_c),
            ],
            cwd=str(_REPO_ROOT),
            env=self.env,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        self.assertNotEqual(
            neg_proc.returncode,
            0,
            "Internal header `litenpu_bo.h` unexpectedly compiled with `-Idriver/include` only",
        )

    def test_c99_strict_ort_custom_op_compiles_with_public_include_only(self) -> None:
        """`adapters/onnxruntime/litenpu_ort_custom_op.c` compiles cleanly to `.o` with `-Idriver/include` only."""
        self.assertIsNotNone(self.cc, "Host C compiler (gcc/cc) is required")
        assert self.cc is not None

        public_inc = _REPO_ROOT / "driver" / "include"
        ort_src = _REPO_ROOT / "adapters" / "onnxruntime" / "litenpu_ort_custom_op.c"
        self.assertTrue(ort_src.is_file(), f"Missing ORT adapter source: {ort_src}")

        # 1. Always compile against our minimal local mock `onnxruntime_c_api.h` fixture
        #    in `${LITENPU_BUILD_DIR:-build}/test_adapter_public_abi_boundary/mock_ort_include/`.
        mock_ort_dir = self.work_dir / "mock_ort_include"
        mock_ort_dir.mkdir(parents=True, exist_ok=True)
        mock_ort_hdr = mock_ort_dir / "onnxruntime_c_api.h"
        mock_ort_hdr.write_text(_minimal_mock_ort_c_api_header(), encoding="utf-8")

        mock_obj = self.work_dir / "litenpu_ort_custom_op_mock_ort.o"
        if mock_obj.exists():
            mock_obj.unlink()
        mock_cmd = [
            self.cc,
            "-std=c99",
            "-D_POSIX_C_SOURCE=200809L",
            "-D_FILE_OFFSET_BITS=64",
            "-fPIC",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-H",
            f"-I{public_inc}",
            f"-I{mock_ort_dir}",
            "-c",
            str(ort_src),
            "-o",
            str(mock_obj),
        ]
        mock_proc = subprocess.run(
            mock_cmd,
            cwd=str(_REPO_ROOT),
            env=self.env,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        self.assertEqual(
            mock_proc.returncode,
            0,
            f"ORT CustomOp C99 compile with mock ORT header failed (rc={mock_proc.returncode}):\n"
            f"CMD: {' '.join(mock_cmd)}\nSTDOUT:\n{mock_proc.stdout}\nSTDERR:\n{mock_proc.stderr}",
        )
        self.assertTrue(mock_obj.is_file() and mock_obj.stat().st_size > 0)

        mock_trace = _parse_gcc_header_trace(mock_proc.stderr)
        mock_trace_resolved = {
            (Path(h) if Path(h).is_absolute() else (_REPO_ROOT / h)).resolve()
            for h in mock_trace
        }
        self.assertIn(mock_ort_hdr.resolve(), mock_trace_resolved)
        self.assertIn((public_inc / "litenpu.h").resolve(), mock_trace_resolved)
        self.assertEqual(
            _check_header_trace_for_forbidden_repo_paths(mock_trace, _REPO_ROOT),
            [],
            "ORT CustomOp (mock ORT header) transitively included forbidden repo headers",
        )

        # 2. Also compile with built-in fallback ABI (`-DLITENPU_ORT_FORCE_FALLBACK_ABI`)
        #    using literally ONLY `-Idriver/include` (zero extra `-I` paths).
        fb_obj = self.work_dir / "litenpu_ort_custom_op_fallback_abi.o"
        if fb_obj.exists():
            fb_obj.unlink()
        fb_cmd = [
            self.cc,
            "-std=c99",
            "-D_POSIX_C_SOURCE=200809L",
            "-D_FILE_OFFSET_BITS=64",
            "-DLITENPU_ORT_FORCE_FALLBACK_ABI",
            "-fPIC",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-H",
            f"-I{public_inc}",
            "-c",
            str(ort_src),
            "-o",
            str(fb_obj),
        ]
        fb_proc = subprocess.run(
            fb_cmd,
            cwd=str(_REPO_ROOT),
            env=self.env,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        self.assertEqual(
            fb_proc.returncode,
            0,
            f"ORT CustomOp C99 compile with fallback ABI failed (rc={fb_proc.returncode}):\n"
            f"CMD: {' '.join(fb_cmd)}\nSTDOUT:\n{fb_proc.stdout}\nSTDERR:\n{fb_proc.stderr}",
        )
        self.assertTrue(fb_obj.is_file() and fb_obj.stat().st_size > 0)
        self.assertEqual(
            _check_header_trace_for_forbidden_repo_paths(
                _parse_gcc_header_trace(fb_proc.stderr), _REPO_ROOT
            ),
            [],
            "ORT CustomOp (fallback ABI) transitively included forbidden repo headers",
        )

        # 3. When real host ORT C API headers are installed, also compile against them
        #    with ONLY `-Idriver/include` (+ host ORT include flag if needed).
        host_ort_flags = _detect_host_ort_cflags(self.cc, self.env)
        if host_ort_flags is not None:
            host_obj = self.work_dir / "litenpu_ort_custom_op_host_ort.o"
            if host_obj.exists():
                host_obj.unlink()
            host_cmd = [
                self.cc,
                "-std=c99",
                "-D_POSIX_C_SOURCE=200809L",
                "-D_FILE_OFFSET_BITS=64",
                "-fPIC",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-H",
                f"-I{public_inc}",
                *host_ort_flags,
                "-c",
                str(ort_src),
                "-o",
                str(host_obj),
            ]
            host_proc = subprocess.run(
                host_cmd,
                cwd=str(_REPO_ROOT),
                env=self.env,
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            self.assertEqual(
                host_proc.returncode,
                0,
                f"ORT CustomOp C99 compile with real host ORT headers failed "
                f"(rc={host_proc.returncode}):\nCMD: {' '.join(host_cmd)}\n"
                f"STDOUT:\n{host_proc.stdout}\nSTDERR:\n{host_proc.stderr}",
            )
            self.assertTrue(host_obj.is_file() and host_obj.stat().st_size > 0)
            self.assertEqual(
                _check_header_trace_for_forbidden_repo_paths(
                    _parse_gcc_header_trace(host_proc.stderr), _REPO_ROOT
                ),
                [],
                "ORT CustomOp (host ORT headers) transitively included forbidden repo headers",
            )

    def test_cxx17_et_backend_compiles_with_public_include_only(self) -> None:
        """`adapters/executorch/litenpu_et_backend.cpp` compiles cleanly with `-Idriver/include` only."""
        if self.cxx is None:
            self.skipTest("Host C++ compiler (g++/c++) not available")
        public_inc = _REPO_ROOT / "driver" / "include"
        et_src = _REPO_ROOT / "adapters" / "executorch" / "litenpu_et_backend.cpp"
        et_obj = self.work_dir / "litenpu_et_backend.o"
        if et_obj.exists():
            et_obj.unlink()
        cmd = [
            self.cxx,
            "-std=c++17",
            "-fPIC",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-H",
            f"-I{public_inc}",
            "-c",
            str(et_src),
            "-o",
            str(et_obj),
        ]
        proc = subprocess.run(
            cmd,
            cwd=str(_REPO_ROOT),
            env=self.env,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"ExecuTorch backend C++17 compile failed (rc={proc.returncode}):\n"
            f"CMD: {' '.join(cmd)}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertTrue(et_obj.is_file() and et_obj.stat().st_size > 0)
        self.assertEqual(
            _check_header_trace_for_forbidden_repo_paths(
                _parse_gcc_header_trace(proc.stderr), _REPO_ROOT
            ),
            [],
            "ExecuTorch backend transitively included forbidden repo headers",
        )


if __name__ == "__main__":
    unittest.main()
