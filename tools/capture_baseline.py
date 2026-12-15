#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Capture a deterministic Phase-0 refactor baseline JSON under `build/refactor/baseline/`.

The output contains only repo-relative paths and deterministic values (no timestamps,
no absolute filesystem paths). Default output: `build/refactor/baseline/baseline.json`.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
for _sys_path in (str(_REPO_ROOT), str(_REPO_ROOT.parent)):
    if _sys_path not in sys.path:
        sys.path.insert(0, _sys_path)

from tools import capture_structural_baseline, check_layers


def _load_litenpu_common():
    """Import `litenpu.common` with a flat-package fallback when not installed."""
    try:
        import litenpu.common as common  # type: ignore
        return common
    except ImportError:
        spec = importlib.util.spec_from_file_location(
            "litenpu",
            str(_REPO_ROOT / "__init__.py"),
            submodule_search_locations=[str(_REPO_ROOT)],
        )
        if spec is None or spec.loader is None:
            raise
        mod = importlib.util.module_from_spec(spec)
        sys.modules["litenpu"] = mod
        spec.loader.exec_module(mod)
        import litenpu.common as common  # type: ignore
        return common


def _git_commit(root: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _parse_int_literal(expr: str, env: dict[str, int]) -> int | None:
    expr = re.sub(r"/\*.*?\*/", "", expr).split("//", 1)[0].strip()
    expr = re.sub(r"\b(0[xX][0-9a-fA-F]+|\d+)[uUlL]+\b", r"\1", expr)
    for _ in range(8):
        replaced = re.sub(
            r"\bLITENPU_[A-Z0-9_]+\b",
            lambda m: str(env[m.group(0)]) if m.group(0) in env else m.group(0),
            expr,
        )
        if replaced == expr:
            break
        expr = replaced
    if "LITENPU_" in expr or not re.fullmatch(r"[0-9a-fA-FxX|<>&~() +\t-]+", expr):
        return None
    try:
        return int(eval(expr, {"__builtins__": {}}, {}))  # noqa: S307 - trusted local header constants
    except Exception:
        return None


def _c_public_header_constants(header_path: Path) -> dict[str, int]:
    if not header_path.is_file():
        return {}
    text = header_path.read_text(encoding="utf-8", errors="replace")
    values: dict[str, int] = {}
    for match in re.finditer(r"^\s*#\s*define\s+(LITENPU_[A-Z0-9_]+)\s+(.+)$", text, re.M):
        name, expr = match.group(1), match.group(2)
        if name.endswith("_H") or name.endswith("_DEFINED") or "(" in expr and "FEAT_" not in name:
            continue
        val = _parse_int_literal(expr, values)
        if val is not None and re.fullmatch(
            r"LITENPU_(?:DRV_VERSION|MAX_CORES|TENSOR_MAX_DIMS|FEAT_[A-Z0-9_]+)", name
        ):
            values[name] = val
    return dict(sorted(values.items()))


def _public_header_symbols(header_path: Path) -> list[str]:
    if not header_path.is_file():
        return []
    text = header_path.read_text(encoding="utf-8", errors="replace")
    symbols: set[str] = set()
    for match in re.finditer(r"LITENPU_API\b([^;]*);", text, re.S):
        decl = match.group(1)
        fn = re.search(r"\b(litenpu_[A-Za-z0-9_]+)\s*\(", decl)
        if fn:
            symbols.add(fn.group(1))
    return sorted(symbols)


_SOURCE_LOC_EXTENSIONS = frozenset({
    ".py", ".c", ".h", ".cpp", ".cc", ".cxx", ".hpp", ".sh",
    ".ld", ".mk", ".S", ".s",
})
_SOURCE_LOC_DIRS = (
    "common.py",
    "setup.py",
    "__init__.py",
    "driver/common",
    "driver/backends",
    "driver/include",
    "driver/kernel",
    "driver/tools",
    "software/src",
    "software/include",
    "software/pcie_boot_rom",
    "compiler",
    "core",
    "frontend",
    "soc",
    "adapters",
    "deploy",
    "bench",
    "demo",
    "targets",
    "test",
    "tools",
)


def _is_loc_source(rel: str) -> bool:
    p = Path(rel)
    if p.name == "Makefile":
        return True
    return p.suffix in _SOURCE_LOC_EXTENSIONS


def _source_loc_counts(root: Path, files: list[str]) -> dict[str, dict[str, int]]:
    counts: dict[str, dict[str, int]] = {}
    for directory in sorted(_SOURCE_LOC_DIRS):
        counts[directory] = {"files": 0, "lines": 0}
    for rel in files:
        if not _is_loc_source(rel):
            continue
        for directory in _SOURCE_LOC_DIRS:
            if rel == directory or rel.startswith(directory + "/"):
                counts[directory]["files"] += 1
                try:
                    text = (root / rel).read_text(encoding="utf-8", errors="replace")
                except OSError:
                    text = ""
                counts[directory]["lines"] += len(text.splitlines())
                break
    return {k: counts[k] for k in sorted(counts)}


def _test_file_count(files: list[str]) -> int:
    return sum(
        1
        for rel in files
        if rel.startswith("test/")
        and not rel.startswith("test/stage/")
        and Path(rel).name.startswith("test_")
        and Path(rel).suffix == ".py"
    )


def _structural_summary(structural: dict[str, Any]) -> dict[str, Any]:
    baseline_models: dict[str, Any] = {}
    for name in sorted(structural.get("models", {})):
        metrics = structural["models"][name].get("baseline", {})
        if metrics.get("status") != "ok":
            baseline_models[name] = {
                "status": metrics.get("status", "error"),
                "error_type": metrics.get("error_type"),
            }
            continue
        baseline_models[name] = {
            "num_layers": int(metrics.get("num_layers", 0)),
            "pure_hw_layers": int(metrics.get("pure_hw_layers", 0)),
            "hybrid_layers": int(metrics.get("hybrid_layers", 0)),
            "cpu_fallback_layers": int(metrics.get("cpu_fallback_layers", 0)),
            "pure_hw_single_seg": bool(metrics.get("pure_hw_single_seg", False)),
            "num_steps": int(metrics.get("num_steps", 0)),
            "hw_submission_estimate": int(metrics.get("hw_submission_estimate", 0)),
            "copy_passes": int(metrics.get("copy_passes", 0)),
            "copy_bytes": int(metrics.get("copy_bytes", 0)),
            "bo_bytes": int(metrics.get("bo_bytes", 0)),
            "bo_alloc_calls": int(metrics.get("bo_alloc_calls", 0)),
        }
    family_baseline = structural.get("families", {}).get("baseline", {})
    return {
        "schema_version": int(structural.get("schema_version", 1)),
        "artifact": "structural_baseline.json",
        "metric_basis": structural.get("metric_basis", ""),
        "representative_models": sorted(structural.get("models", {})),
        "families": sorted(family_baseline),
        "baseline_models": baseline_models,
        "family_totals": {
            family: {
                key: family_baseline[family].get(key)
                for key in (
                    "model_count",
                    "ok_model_count",
                    "error_model_count",
                    "pure_hw_single_seg_models",
                    "models_with_cpu_fallback",
                    "total_steps",
                    "total_hw_submissions",
                    "total_copy_passes",
                    "total_bo_bytes",
                    "total_cpu_fallback_layers",
                    "total_pkg_bytes",
                )
            }
            for family in sorted(family_baseline)
        },
    }


def build_baseline(
    repo_root: Path = _REPO_ROOT,
    *,
    structural: dict[str, Any] | None = None,
) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    common = _load_litenpu_common()
    files = check_layers.list_working_files(root, use_git=None)
    header_path = root / "driver" / "include" / "litenpu.h"
    if structural is None:
        structural = capture_structural_baseline.build_structural_baseline(root)

    feature_members = {
        name: int(value)
        for name, value in sorted(common.HWFeature.__members__.items())
    }
    package_abi = {
        "pkg_magic": int(common.LITENPU_PKG_MAGIC),
        "pkg_abi_version": int(common.LITENPU_PKG_ABI_VERSION),
        "pkg_abi_version_min_supported": int(common.LITENPU_PKG_ABI_VERSION_MIN_SUPPORTED),
        "hw_abi_version": int(common.LITENPU_HW_ABI_VERSION),
        "legacy_abi_version": int(common.LITENPU_ABI_VERSION),
        "job_abi_version": int(common.LITENPU_JOB_ABI_VERSION),
        "job_magic": int(common.LITENPU_JOB_MAGIC),
        "align_bytes": int(common.LITENPU_ALIGN_BYTES),
        "phys_addr_bits": int(common.LITENPU_PHYS_ADDR_BITS),
    }
    hw_constants = {
        "hw_abi_version": int(common.LITENPU_HW_ABI_VERSION),
        "feature_bits": feature_members,
        "feature_full_mask": int(common.HWFeature.FULL),
        "c_public_header_constants": _c_public_header_constants(header_path),
    }

    check_result = check_layers.check_repo(root, baseline=check_layers.load_baseline(root), use_git=None)
    source_list_findings = [v for v in check_result.findings if v.rule == "source_list_duplicate"]
    arch_summary = check_result.summary()

    return {
        "schema_version": 1,
        "git_commit": _git_commit(root),
        "package_abi": package_abi,
        "hw_abi_and_feature_constants": hw_constants,
        "public_header": {
            "path": "driver/include/litenpu.h",
            "symbols": _public_header_symbols(header_path),
        },
        "source_loc": _source_loc_counts(root, files),
        "source_list_duplicates": {
            "count": len(source_list_findings),
            "files": sorted({v.path for v in source_list_findings}),
        },
        "architecture_boundaries": arch_summary,
        "structural_baseline": _structural_summary(structural),
        "test_file_count": _test_file_count(files),
    }


def write_baseline(
    output: Path | str | None = None,
    repo_root: Path = _REPO_ROOT,
) -> Path:
    root = Path(repo_root).resolve()
    if output is None:
        common = _load_litenpu_common()
        out_path = Path(common.get_build_dir("refactor", "baseline", "baseline.json"))
        structural_out = Path(common.get_build_dir("refactor", "baseline", "structural_baseline.json"))
    else:
        out_path = Path(output)
        if not out_path.is_absolute():
            out_path = root / out_path
        structural_out = out_path.parent / "structural_baseline.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    structural_payload = capture_structural_baseline.build_structural_baseline(root)
    payload = build_baseline(root, structural=structural_payload)
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    capture_structural_baseline.write_structural_baseline(
        structural_out,
        root,
        payload=structural_payload,
    )
    return out_path


def _display_path(path: Path, root: Path = _REPO_ROOT) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return Path(os.path.relpath(path.resolve(), root.resolve())).as_posix()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Capture deterministic LiteNPU refactor baseline JSON.")
    parser.add_argument(
        "--output",
        default=None,
        help="Output path relative to repo root (default: build/refactor/baseline/baseline.json via LITENPU_BUILD_DIR).",
    )
    args = parser.parse_args(argv)
    out_path = write_baseline(args.output)
    structural_path = out_path.parent / "structural_baseline.json"
    print(f"[capture_baseline] wrote {_display_path(out_path)}")
    print(f"[capture_baseline] wrote {_display_path(structural_path)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
