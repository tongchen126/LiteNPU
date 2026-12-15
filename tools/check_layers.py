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
  - production sources/build files do not reference legacy LXSL scheduler/transport surfaces
    or `software/src`; references to the documented Phase 1 transitional helper
    (`litenpu.deploy.legacy_lxsl` / `deploy/legacy_lxsl.py` / `firmware/legacy_lxsl/`) are
    allowed directly by rule logic, while other/arbitrary LXSL tokens remain flagged
    (remaining non-transitional exceptions narrowly baselined for later phases).
  - `core/` RTL Python does not reference ONNX/model file paths.
* Informational source-list duplication report for hardcoded `driver/common/*.c`,
  `driver/backends/*.c`, and legacy `software/src/*.c` lists in build scripts.
* No-new-hardcoded-absolute-path guard for tracked/working-tree source files using a
  general slash-prefixed POSIX path detector (URLs, shebangs, and explicit benign tokens
  exempted), with narrow per-file baseline exceptions stored in
  `tools/architecture_baseline.json`.

Baseline exceptions live in `tools/architecture_baseline.json`. Every exception is
matched by `(rule, path, match)` (no line numbers), so unrelated edits do not churn
the baseline while new violations fail immediately.
"""

from __future__ import annotations

import argparse
import ast
from dataclasses import dataclass
import json
from pathlib import Path
import re
import subprocess
import sys
from typing import Any, Iterable


REPO_ROOT = Path(__file__).resolve().parent.parent
BASELINE_REL = Path("tools/architecture_baseline.json")
SELF_REL = "tools/check_layers.py"
BASELINE_REL_POSIX = BASELINE_REL.as_posix()
# Canonical shared build source manifest; excluded from source-list duplication reporting.
CANONICAL_SOURCE_MANIFEST_RELS = frozenset({"driver/sources.mk"})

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
)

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
    "litenpu_weight_pack.c",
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
    "litenpu_weight_pack.c",
    "litenpu_backend.h",
    "litenpu_linux.h",
    "litenpu_baremetal.h",
    "litenpu_ort_custom_op.h",
    "litenpu_et_backend.h",
})

_LEGACY_LXSL_REF_RE = re.compile(
    r"software/src|[A-Za-z0-9_]*lxsl[A-Za-z0-9_]*",
    re.IGNORECASE,
)
# Phase 1 transitional compatibility allowance: the deprecated LXSL scheduler firmware helper
# is isolated to `deploy/legacy_lxsl.py` and `firmware/legacy_lxsl/` and imported as
# `litenpu.deploy.legacy_lxsl`. Only the exact `legacy_lxsl` token on a line that names one
# of those transitional locations is exempt; all other LXSL tokens (`LXSL`, `LXSLClient`,
# `encode_lxsl_frame`, arbitrary `*lxsl*` identifiers) remain strictly flagged.
_LEGACY_LXSL_TRANSITIONAL_PATH_RE = re.compile(
    r"(?:litenpu\.deploy\.legacy_lxsl\b|"
    r"from\s+litenpu\.deploy\s+import\s+legacy_lxsl\b|"
    r"(?:deploy|firmware)/legacy_lxsl\b)"
)
_LEGACY_LXSL_TRANSITIONAL_ALLOWED_SYMBOLS = frozenset({"legacy_lxsl"})
_LEGACY_LXSL_SCAN_PREFIXES = (
    "compiler/", "core/", "soc/", "software/", "driver/", "frontend/",
    "adapters/", "targets/", "deploy/", "bench/", "demo/",
)
_LEGACY_LXSL_ROOT_FILES = frozenset({"common.py", "setup.py", "__init__.py"})
_LEGACY_LXSL_EXCLUDED_PREFIXES = (
    "software/src/",
    "firmware/",
    "deploy/legacy_lxsl.py",
    "test/",
    "doc/",
    "docs/",
    "tools/",
    "build/",
)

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
    "litenpu_weight_pack.c",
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
_KNOWN_SOFTWARE_SRC = frozenset({
    "litenpu_hal_litex.c",
    "litenpu_hal_sw.c",
    "litenpu_hw_dispatch.c",
    "litenpu_loader.c",
    "litenpu_ops_cpu.c",
    "litenpu_runtime.c",
    "litenpu_scheduler.c",
})

_SOURCE_EXTENSIONS = frozenset({
    ".py", ".c", ".h", ".cpp", ".cc", ".cxx", ".hpp", ".sh", ".mk",
    ".md", ".json", ".txt", ".ld", ".toml", ".yaml", ".yml", ".S",
})
_TEXT_NAMES = frozenset({"Makefile", "setup.py", "pyproject.toml"})
_EXCLUDED_DIRS = frozenset({".git", "build", "__pycache__", ".Xil", "litenpu.egg-info"})
_EXCLUDED_REL_PREFIXES = ("test/stage/",)
_SOURCE_LIST_SKIP_PREFIXES = ("test/stage/", "doc/", "docs/", "test/profiling/families/")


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

    def sort_key(self) -> tuple[str, int, str, str]:
        return (self.path, self.line, self.rule, self.symbol)


@dataclass
class CheckResult:
    findings: list[Violation]
    baselined: list[Violation]
    non_baselined: list[Violation]

    @property
    def ok(self) -> bool:
        return not self.non_baselined

    def source_list_duplicates(self) -> list[Violation]:
        return [v for v in self.findings if v.rule == "source_list_duplicate"]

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
                rule="compiler_runtime_import",
                path=rel_path,
                line=line,
                symbol=canon_target,
                message=f"compiler must not import runtime/backend/test module {raw_target!r} ({matched})",
            ))

    if top == "targets":
        matched = _module_matches_prefix(canon_target, TARGETS_FORBIDDEN_DEPENDENCY_PREFIXES)
        if matched:
            out.append(Violation(
                rule="targets_dependency",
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
                rule="targets_import_boundary",
                path=rel_path,
                line=line,
                symbol=canon_target,
                message=f"downstream module must not import board targets: {raw_target!r}",
            ))

    if top in PRODUCTION_DIRS or (len(parts) == 1 and Path(rel_path).suffix == ".py"):
        if _module_matches_prefix(canon_target, ("litenpu.test",)):
            out.append(Violation(
                rule="production_test_import",
                path=rel_path,
                line=line,
                symbol=canon_target,
                message=f"production package must not import test modules: {raw_target!r}",
            ))
    return out


def scan_python_source(
    rel_path: str, text: str, *, tree: ast.AST | None = None
) -> list[Violation]:
    """Scan one Python source string for architecture import violations."""
    if tree is None:
        try:
            tree = ast.parse(text, filename=rel_path)
        except SyntaxError as exc:
            return [Violation(
                rule="python_syntax_error",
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
            for raw, canon in _resolve_import_from_targets(rel_path, node):
                findings.extend(_scan_python_import_rules(rel_path, node.lineno, raw, canon))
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
                rule="adapter_internal_include",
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
                    rule="driver_common_posix_include",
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
                        rule="driver_common_boundary_include",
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
                rule="driver_common_weak_symbol",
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
                rule="driver_common_platform_macro",
                path=rel_path,
                line=lineno,
                symbol=macro,
                message=f"driver/common must not branch on platform/profile macro {macro!r}",
            ))

        for api_match in DRIVER_COMMON_FORBIDDEN_API_RE.finditer(line):
            api = api_match.group(0).split("(", 1)[0].strip()
            findings.append(Violation(
                rule="driver_common_forbidden_api",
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
                rule="kernel_core_userspace_include",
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
                rule="kernel_bus_userspace_include",
                path=rel_path,
                line=lineno,
                symbol=inc,
                message=(
                    "kernel bus must not include user-space backend/common/compiler/adapter "
                    f"source or header {inc!r}"
                ),
            ))
    return findings


def scan_legacy_lxsl_references(rel_path: str, text: str) -> list[Violation]:
    findings: list[Violation] = []
    for lineno, line in enumerate(text.splitlines(), 1):
        has_transitional_path = bool(_LEGACY_LXSL_TRANSITIONAL_PATH_RE.search(line))
        symbols = {m.group(0) for m in _LEGACY_LXSL_REF_RE.finditer(line)}
        for symbol in sorted(symbols):
            if (
                has_transitional_path
                and symbol in _LEGACY_LXSL_TRANSITIONAL_ALLOWED_SYMBOLS
            ):
                continue
            findings.append(Violation(
                rule="production_legacy_lxsl_reference",
                path=rel_path,
                line=lineno,
                symbol=symbol,
                message=f"production source/build references legacy LXSL surface {symbol!r}",
            ))
    return findings


def scan_core_rtl_source(rel_path: str, text: str) -> list[Violation]:
    findings: list[Violation] = []
    for lineno, line in enumerate(text.splitlines(), 1):
        for match in CORE_RTL_FORBIDDEN_RE.finditer(line):
            findings.append(Violation(
                rule="core_rtl_onnx_reference",
                path=rel_path,
                line=lineno,
                symbol=match.group(0),
                message=f"core/ RTL Python must not reference ONNX/model paths: {match.group(0)!r}",
            ))
    return findings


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
    return findings


# Source-list Duplication Report -------------------------------------------------------------------

def _discover_source_basenames(root: Path) -> tuple[frozenset[str], frozenset[str]]:
    """Return `(driver_source_basenames, legacy_software_basenames)` for this repo."""
    driver_names = set(_KNOWN_COMMON_SRC) | set(_KNOWN_BACKEND_SRC)
    for sub in (Path("driver") / "common", Path("driver") / "backends"):
        d = Path(root) / sub
        if d.is_dir():
            driver_names.update(p.name for p in d.glob("*.c"))
    software_names = set(_KNOWN_SOFTWARE_SRC)
    sw_dir = Path(root) / "software" / "src"
    if sw_dir.is_dir():
        software_names.update(p.name for p in sw_dir.glob("*.c"))
    return frozenset(driver_names), frozenset(software_names)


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
    if re.search(r"(?:^|/)software/src/[A-Za-z0-9_]+\.c$", token):
        return base
    # Object basename in legacy firmware Makefile (`OBJ_NAMES = litenpu_runtime.o ...`).
    if base.endswith(".o"):
        return None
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
        for m in re.finditer(r"[A-Za-z0-9_./$-]+/(?:common|backends|software/src)/[A-Za-z0-9_]+\.c\b", line):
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
        rule="source_list_duplicate",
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
    if re.search(r"(?:^|/)software/src/\*\.c$", value):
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
        rule="source_list_duplicate",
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
                rule="absolute_path",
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

def _is_legacy_lxsl_scan_target(rel_path: str) -> bool:
    """Return True for production code/build files that must not reference legacy LXSL."""
    if rel_path in _LEGACY_LXSL_ROOT_FILES:
        return True
    if rel_path.startswith(_LEGACY_LXSL_EXCLUDED_PREFIXES):
        return False
    parts = Path(rel_path).parts
    top = parts[0] if parts else ""
    if top not in {p.rstrip("/") for p in _LEGACY_LXSL_SCAN_PREFIXES}:
        return False
    suffix = Path(rel_path).suffix
    return suffix in (".py", ".c", ".h", ".cpp", ".cc", ".cxx", ".hpp", ".sh", ".mk", ".ld") or Path(rel_path).name == "Makefile"


_IMPORT_SCAN_TOKENS = {
    "compiler": ("driver", "adapters", "targets", "test", "bench", "software"),
    "test": ("targets",),
    "deploy": ("targets",),
    "bench": ("targets", "test"),
}


def _python_import_scan_needed(rel_path: str, text: str) -> bool:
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
        + r"|(?:common|backends|software/src)/\*\.c"
    )

    findings: list[Violation] = []
    for rel in files:
        if rel in (SELF_REL, BASELINE_REL_POSIX):
            continue
        fpath = root / rel
        suffix = Path(rel).suffix
        try:
            text = fpath.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue

        parsed_tree: ast.AST | None = None
        parse_failed: Violation | None = None
        if suffix == ".py":
            need_import = _python_import_scan_needed(rel, text)
            need_source_list = (
                not rel.startswith(_SOURCE_LIST_SKIP_PREFIXES)
                and bool(source_list_prefilter.search(text))
            )
            if need_import or need_source_list:
                try:
                    parsed_tree = ast.parse(text, filename=rel)
                except SyntaxError as exc:
                    parse_failed = Violation(
                        rule="python_syntax_error",
                        path=rel,
                        line=int(exc.lineno or 1),
                        symbol="syntax",
                        message=f"unable to parse Python source: {exc.msg}",
                    )
            if need_import:
                if parse_failed is not None:
                    findings.append(parse_failed)
                else:
                    findings.extend(scan_python_source(rel, text, tree=parsed_tree))
            if rel.startswith("core/"):
                findings.extend(scan_core_rtl_source(rel, text))
            if need_source_list and parsed_tree is not None:
                findings.extend(scan_source_lists_in_source(
                    rel, text, all_source_names, tree=parsed_tree
                ))
        if suffix in (".c", ".h", ".cpp", ".cc", ".cxx", ".hpp"):
            findings.extend(scan_c_source(rel, text, root=root))

        if not rel.startswith(_SOURCE_LIST_SKIP_PREFIXES) and (
            Path(rel).name == "Makefile" or suffix in (".mk", ".sh")
        ):
            findings.extend(scan_source_lists_in_source(rel, text, all_source_names))

        if _is_legacy_lxsl_scan_target(rel):
            findings.extend(scan_legacy_lxsl_references(rel, text))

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
