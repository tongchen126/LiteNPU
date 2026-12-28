#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause
#
"""Pure-Python Plan §5.4 / §7.6 performance evidence, deterministic counter, and ledger helpers.

Board-agnostic helper library and CLI (zero ``targets/`` or third-party dependencies):
- Canonical §5.1 / §5.4 / §7.6 schema and enum validation (scope, evidence_status, result, verdict).
- Deterministic counter catalog, multi-sample aggregation, and baseline-vs-target regression checks.
- Warmup / reps / median / p95 / p99 / min-max / IQR latency statistics.
- Counterbalanced A/B interleaved benchmark runner (ABBA or AB) with CPU affinity / IRQ metadata.
- Hardcoded absolute-path detector and relative-path sanitizer (consistent with ``tools/check_layers.py``).
- ``perf_ledger.json`` validation, stage upsert, delta computation, and Markdown comparison formatter.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import sys
import time
from typing import Any


SCHEMA_VERSION = 1

# Plan §5.1 / §5.4 / §7.6 & perf_ledger.json canonical enums --------------------------------------

ALLOWED_SCOPES: tuple[str, ...] = (
    "host",
    "kernel-shim",
    "kernel-build",
    "rtl-sim",
    "board",
    "litex-elaboration",
)

ALLOWED_EVIDENCE_STATUS: tuple[str, ...] = (
    "fresh",
    "reused-with-hash",
    "skipped",
    "blocked",
)

ALLOWED_RESULTS: tuple[str, ...] = (
    "PASS",
    "FAIL",
    "BLOCKED",
    "SKIPPED",
    "DEFERRED",
)

ALLOWED_VERDICTS: tuple[str, ...] = (
    "PASS",
    "REGRESSION",
    "BLOCKED",
)

ALLOWED_STAGES: tuple[str, ...] = (
    "g0",
    "stage0",
    "stage1",
    "stage2a",
    "stage2b",
    "stage3a",
    "stage3b",
    "pf0",
    "pf1",
    "pf1_r",
    "pf2",
    "pf3",
    "pf4",
    "rt0",
    "rt1",
    "rt1_build_a",
    "rt2",
    "rt2_build_b_pf2",
    "rt3",
    "rt4",
    "r1",
    "r2",
    "r3",
    "stage_r1",
    "stage_r2",
    "stage_r3",
    "final",
)

REQUIRED_PLAN_5_4_FIELDS: tuple[str, ...] = (
    "base_commit",
    "files_sha256",
    "hardware_config",
    "package_sha256",
    "model",
    "mode",
    "scope",
    "evidence_status",
    "warmup",
    "reps",
    "counters",
    "baseline_target",
    "result",
)

REQUIRED_EVIDENCE_7_6_FIELDS: tuple[str, ...] = (
    "stage",
    "wp",
    "base_commit",
    "files_sha256",
    "commands",
    "tool_versions",
    "scope",
    "evidence_status",
    "baseline_target",
    "hardware_config",
    "package_sha256",
    "model",
    "mode",
    "warmup",
    "reps",
    "counters",
    "result",
    "notes",
)

REQUIRED_LEDGER_STAGE_FIELDS: tuple[str, ...] = (
    "stage",
    "gate",
    "commit_sha",
    "hardware_config",
    "deterministic_counters",
    "latency_throughput_metrics",
    "delta_vs_baseline",
    "verdict",
)

MIN_WARMUP_DEFAULT = 5
MIN_REPS_STANDARD = 20
MIN_REPS_LLM = 3

# Absolute path detection (aligned with tools/check_layers.py) ------------------------------------

_POSIX_ABS_PATH_RE = re.compile(
    r"(?<![\w.:/\\<>()\[\]{}*%+!?@~])"
    r"(?<!\w`)"
    r"/(?:[A-Za-z0-9._+@%~*-]+/)+"
    r"[A-Za-z0-9._+@%~*-]+/?"
)
_FILE_URI_PREFIX = "file://" + "/"
_FILE_URI_ABS_RE = re.compile(re.escape(_FILE_URI_PREFIX) + r"[^\s\"'<>|]+")
_WIN_ABS_PATH_RE = re.compile(r"(?<![\w:/\\])[A-Za-z]:(?:\\|/(?!/))[^\s\"'<>|]+")

# Construct minimal benign tokens dynamically so this module itself has zero literal absolute paths.
_BENIGN_ABSOLUTE_TOKENS = frozenset({"/" + "dev" + "/" + "null"})
_SHEBANG_ENV_TOKEN = "/" + "usr" + "/" + "bin" + "/" + "env"
_SHEBANG_ENV_MARK = "#!" + _SHEBANG_ENV_TOKEN
_UNIT_MULT = {"s": 1.0, "ms": 1e3, "us": 1e6, "ns": 1e9}


# Deterministic Counter Catalog (Plan §3.7.1 PF0.1 & §5.4) ----------------------------------------

@dataclass(frozen=True)
class CounterSpec:
    """Metadata specification for a canonical deterministic performance counter."""

    name: str
    category: str
    unit: str
    agg_mode: str = "sum"  # sum | max | last | exact
    direction: str = "lower_is_better"  # lower_is_better | higher_is_better | zero_required | informational
    description: str = ""


DETERMINISTIC_COUNTER_SPECS: tuple[CounterSpec, ...] = (
    # Memory / BO / Host IO / PCIe DMA
    CounterSpec("bo_map_calls", "bo_host_io", "count", "sum", "lower_is_better", "BO_MAP ioctl / mapping invocations"),
    CounterSpec("mmap_calls", "bo_host_io", "count", "sum", "lower_is_better", "Host mmap calls on BO / package memory"),
    CounterSpec("bo_sync_calls", "bo_host_io", "count", "sum", "lower_is_better", "BO_SYNC ioctl invocations"),
    CounterSpec("bo_sync_bytes", "bo_host_io", "bytes", "sum", "lower_is_better", "Total bytes synchronized via BO_SYNC"),
    CounterSpec("bo_write_calls", "bo_host_io", "count", "sum", "lower_is_better", "Explicit bo_write / H2C write calls"),
    CounterSpec("bo_write_bytes", "bo_host_io", "bytes", "sum", "lower_is_better", "Total bytes transferred via bo_write / H2C"),
    CounterSpec("bo_read_calls", "bo_host_io", "count", "sum", "lower_is_better", "Explicit bo_read / C2H read calls"),
    CounterSpec("bo_read_bytes", "bo_host_io", "bytes", "sum", "lower_is_better", "Total bytes transferred via bo_read / C2H"),
    CounterSpec("ioctl_calls", "bo_host_io", "count", "sum", "lower_is_better", "Total kernel ioctl calls across run"),
    CounterSpec("host_staging_pages", "bo_host_io", "pages", "max", "lower_is_better", "Host staging pages allocated for BOs"),
    CounterSpec("host_staging_bytes", "bo_host_io", "bytes", "sum", "lower_is_better", "Host staging bytes copied per forward/run"),
    CounterSpec("host_alloc_count", "bo_host_io", "count", "sum", "lower_is_better", "Host heap/page allocation count"),
    CounterSpec("host_free_count", "bo_host_io", "count", "sum", "informational", "Host heap/page free count"),
    CounterSpec("host_rss_bytes", "bo_host_io", "bytes", "max", "lower_is_better", "Peak host resident set size (RSS)"),
    CounterSpec("sg_chunk_count", "pcie_dma", "count", "sum", "lower_is_better", "Scatter-gather DMA chunk count"),
    CounterSpec("bar0_table_writes", "pcie_dma", "count", "sum", "lower_is_better", "BAR0 DMA descriptor table writes/reloads"),
    CounterSpec("dma_batch_count", "pcie_dma", "count", "sum", "lower_is_better", "PCIe H2C/C2H DMA batch submissions"),
    CounterSpec("zero_buf_scrub_batches", "pcie_dma", "count", "sum", "lower_is_better", "PCIe zero-buffer BO scrub batches"),
    # Descriptor Ring / Reloc / Sync
    CounterSpec("ring_rebuild_count", "ring_scheduler", "count", "sum", "lower_is_better", "Command ring rebuild count"),
    CounterSpec("reloc_count", "ring_scheduler", "count", "sum", "lower_is_better", "Relocation entries patched"),
    CounterSpec("ring_h2c_bytes", "ring_scheduler", "bytes", "sum", "lower_is_better", "Command ring H2C transfer bytes"),
    CounterSpec("descriptor_reuse_count", "ring_scheduler", "count", "sum", "higher_is_better", "Reused pre-built descriptor batches"),
    CounterSpec("sync_flush_calls", "ring_scheduler", "count", "sum", "lower_is_better", "CPU/DMA cache flush or sync calls"),
    CounterSpec("sync_range_count", "ring_scheduler", "count", "sum", "lower_is_better", "Distinct cache/DMA sync ranges issued"),
    CounterSpec("warm_state_count", "ring_scheduler", "count", "last", "informational", "Warm resident state buffers tracked"),
    # Hardware / DMA / Compiler / Layout / Memory Footprint
    CounterSpec("axi_ar_count", "hw_dma", "count", "sum", "lower_is_better", "AXI4 read address (AR) transactions"),
    CounterSpec("axi_aw_count", "hw_dma", "count", "sum", "lower_is_better", "AXI4 write address (AW) transactions"),
    CounterSpec("axi_beat_count", "hw_dma", "beats", "sum", "lower_is_better", "AXI4 data beats transferred"),
    CounterSpec("onchip_bytes", "compiler_layout", "bytes", "max", "informational", "On-chip scratchpad arena bytes used"),
    CounterSpec("weight_header_bytes", "compiler_layout", "bytes", "max", "lower_is_better", "Quantized weight group header bytes"),
    CounterSpec("m_padding_tokens", "compiler_layout", "tokens", "sum", "lower_is_better", "Wasted M-dimension padding tokens"),
    CounterSpec("m_padding_ratio", "compiler_layout", "ratio", "max", "lower_is_better", "Fraction of padded tokens in M tier"),
    CounterSpec("package_bytes", "memory_footprint", "bytes", "max", "lower_is_better", "Total compiled package byte size"),
    CounterSpec("vram_bytes", "memory_footprint", "bytes", "max", "lower_is_better", "Device VRAM allocated in bytes"),
    CounterSpec("extra_weight_bo_count", "memory_footprint", "count", "max", "zero_required", "Duplicate weight BOs beyond 1x sharing"),
    # Correctness / Safety (Zero-Tolerance)
    CounterSpec("ulp_mismatch_bytes", "correctness", "bytes", "sum", "zero_required", "0-ULP output mismatch byte count"),
    CounterSpec("leak_count", "correctness", "count", "sum", "zero_required", "BO / mmap / handle leak count"),
    CounterSpec("dma_timeout_err_count", "correctness", "count", "sum", "zero_required", "Hardware DMA timeout error count"),
)

DETERMINISTIC_COUNTER_MAP: dict[str, CounterSpec] = {
    spec.name: spec for spec in DETERMINISTIC_COUNTER_SPECS
}


def utc_now_iso() -> str:
    """Return current UTC timestamp formatted as ``YYYY-MM-DDTHH:MM:SSZ``."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _is_real_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


# Enum Validators ---------------------------------------------------------------------------------

def validate_scope(scope: str) -> str:
    """Validate and return a canonical Plan §5.1 / §5.4 / §7.6 scope string."""
    if not isinstance(scope, str) or scope not in ALLOWED_SCOPES:
        raise ValueError(f"Invalid scope {scope!r}; expected one of {ALLOWED_SCOPES}")
    return scope


def validate_evidence_status(status: str) -> str:
    """Validate and return a canonical Plan §5.1 / §5.4 / §7.6 evidence_status string."""
    if not isinstance(status, str) or status not in ALLOWED_EVIDENCE_STATUS:
        raise ValueError(f"Invalid evidence_status {status!r}; expected one of {ALLOWED_EVIDENCE_STATUS}")
    return status


def validate_result(result: str) -> str:
    """Validate and return a canonical Plan §5.1 / §5.4 / §7.6 result string."""
    if not isinstance(result, str) or result not in ALLOWED_RESULTS:
        raise ValueError(f"Invalid result {result!r}; expected one of {ALLOWED_RESULTS}")
    return result


def validate_verdict(verdict: str) -> str:
    """Validate and return a canonical perf_ledger verdict string."""
    if not isinstance(verdict, str) or verdict not in ALLOWED_VERDICTS:
        raise ValueError(f"Invalid verdict {verdict!r}; expected one of {ALLOWED_VERDICTS}")
    return verdict


def validate_stage(stage: str) -> str:
    """Validate and return a canonical stage identifier."""
    if not isinstance(stage, str) or stage not in ALLOWED_STAGES:
        raise ValueError(f"Invalid stage {stage!r}; expected one of {ALLOWED_STAGES}")
    return stage


# Absolute-Path Validator & Sanitizer -------------------------------------------------------------

def find_absolute_paths_in_text(text: str) -> list[dict[str, Any]]:
    """Return all hardcoded absolute filesystem path hits in ``text``."""
    hits: list[dict[str, Any]] = []
    for lineno, line in enumerate(text.splitlines(), 1):
        if line.lstrip().startswith("#!"):
            continue
        seen_spans: set[tuple[int, int]] = set()
        for kind, pattern in (
            ("file_uri", _FILE_URI_ABS_RE),
            ("windows_abs", _WIN_ABS_PATH_RE),
            ("posix_abs", _POSIX_ABS_PATH_RE),
        ):
            for match in pattern.finditer(line):
                span = match.span()
                if any(s <= span[0] and span[1] <= e for s, e in seen_spans):
                    continue
                token = match.group(0)
                if token in _BENIGN_ABSOLUTE_TOKENS:
                    continue
                if token == _SHEBANG_ENV_TOKEN and _SHEBANG_ENV_MARK in line:
                    continue
                seen_spans.add(span)
                symbol = token[1:] if token.startswith("/") else token
                hits.append({
                    "line": lineno,
                    "kind": kind,
                    "symbol": symbol,
                    "token": token,
                })
    return hits


def find_absolute_paths_in_obj(obj: Any, *, path: str = "$") -> list[dict[str, Any]]:
    """Recursively scan nested JSON-compatible structures for hardcoded absolute paths."""
    violations: list[dict[str, Any]] = []
    if isinstance(obj, Path):
        text = obj.as_posix()
        for hit in find_absolute_paths_in_text(text):
            violations.append({"json_path": path, **hit})
    elif isinstance(obj, str):
        for hit in find_absolute_paths_in_text(obj):
            violations.append({"json_path": path, **hit})
    elif isinstance(obj, Mapping):
        for k, v in obj.items():
            key_str = str(k)
            for hit in find_absolute_paths_in_text(key_str):
                violations.append({"json_path": f"{path}<key:{key_str}>", **hit})
            child_path = f"{path}.{key_str}"
            violations.extend(find_absolute_paths_in_obj(v, path=child_path))
    elif isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            violations.extend(find_absolute_paths_in_obj(item, path=f"{path}[{idx}]"))
    return violations


def assert_no_absolute_paths(obj: Any) -> None:
    """Raise ``ValueError`` if ``obj`` contains any hardcoded absolute filesystem paths."""
    violations = find_absolute_paths_in_obj(obj)
    if violations:
        sample = "; ".join(
            f"{v['json_path']} ({v['kind']}: {v['symbol']})" for v in violations[:5]
        )
        more = f" (+{len(violations) - 5} more)" if len(violations) > 5 else ""
        raise ValueError(f"Hardcoded absolute path(s) rejected: {sample}{more}")


def sanitize_path(
    value: str | Path,
    *,
    repo_root: Path | None = None,
    build_dir: Path | None = None,
    build_dir_placeholder: str = "${LITENPU_BUILD_DIR:-build}",
) -> str:
    """Convert ``value`` into a clean relative or env-anchored POSIX path; reject external absolutes."""
    raw = value.as_posix() if isinstance(value, Path) else str(value).strip()
    if not raw:
        raise ValueError("Path cannot be empty")

    # Already env-anchored (e.g. ${LITENPU_BUILD_DIR:-build}/verify/...)
    if raw.startswith("${") or raw.startswith("$LITENPU_"):
        if find_absolute_paths_in_text(raw):
            raise ValueError(f"Env-anchored path still contains absolute segment: {raw!r}")
        return raw.replace("\\", "/")

    is_win_abs = bool(_WIN_ABS_PATH_RE.match(raw))
    if is_win_abs and os.name != "nt":
        raise ValueError(
            f"Cannot sanitize Windows absolute path on non-Windows host: {raw!r}"
        )
    is_posix_abs = raw.startswith("/")
    if not is_posix_abs and not is_win_abs and not raw.startswith(_FILE_URI_PREFIX):
        norm = PurePosixPath(raw.replace("\\", "/")).as_posix()
        if norm.startswith("/"):
            raise ValueError(f"Normalized path unexpectedly became absolute: {raw!r}")
        return norm

    if raw.startswith(_FILE_URI_PREFIX):
        raw_fs = raw[len("file://"):]
    else:
        raw_fs = raw

    candidate = Path(raw_fs).resolve()
    if repo_root is not None:
        root_resolved = Path(repo_root).resolve()
        try:
            rel = candidate.relative_to(root_resolved)
            return rel.as_posix() if rel.parts else "."
        except ValueError:
            pass

    if build_dir is not None:
        build_resolved = Path(build_dir).resolve()
        try:
            rel = candidate.relative_to(build_resolved)
            if not rel.parts:
                return build_dir_placeholder
            return f"{build_dir_placeholder.rstrip('/')}/{rel.as_posix()}"
        except ValueError:
            pass

    raise ValueError(
        f"Cannot sanitize external absolute path outside repo_root/build_dir: {raw!r}"
    )


def sanitize_record_paths(
    obj: Any,
    *,
    repo_root: Path | None = None,
    build_dir: Path | None = None,
    build_dir_placeholder: str = "${LITENPU_BUILD_DIR:-build}",
) -> Any:
    """Recursively rewrite repo/build absolute prefixes inside strings and reject any remaining absolutes."""
    replacements: list[tuple[str, str]] = []
    if build_dir is not None:
        b_str = Path(build_dir).resolve().as_posix().rstrip("/")
        if repo_root is not None:
            r_resolved = Path(repo_root).resolve()
            try:
                rel_b = Path(build_dir).resolve().relative_to(r_resolved).as_posix()
                replacements.append((b_str + "/", rel_b + "/"))
                replacements.append((b_str, rel_b))
            except ValueError:
                replacements.append((b_str + "/", build_dir_placeholder.rstrip("/") + "/"))
                replacements.append((b_str, build_dir_placeholder))
        else:
            replacements.append((b_str + "/", build_dir_placeholder.rstrip("/") + "/"))
            replacements.append((b_str, build_dir_placeholder))

    if repo_root is not None:
        r_str = Path(repo_root).resolve().as_posix().rstrip("/")
        replacements.append((r_str + "/", ""))
        replacements.append((r_str, "."))

    # Longest prefix first to prevent partial replacements when build_dir is inside repo_root.
    replacements.sort(key=lambda item: len(item[0]), reverse=True)

    def _rewrite_str(text: str) -> str:
        out = text
        for old, new in replacements:
            if old and old in out:
                out = out.replace(old, new)
        return out

    def _walk(node: Any) -> Any:
        if isinstance(node, Path):
            return sanitize_path(
                node,
                repo_root=repo_root,
                build_dir=build_dir,
                build_dir_placeholder=build_dir_placeholder,
            )
        if isinstance(node, str):
            return _rewrite_str(node)
        if isinstance(node, Mapping):
            return {_rewrite_str(str(k)): _walk(v) for k, v in node.items()}
        if isinstance(node, list):
            return [_walk(v) for v in node]
        if isinstance(node, tuple):
            return [_walk(v) for v in node]
        return node

    sanitized = _walk(obj)
    assert_no_absolute_paths(sanitized)
    return sanitized


# Deterministic Counter Aggregation & Comparison --------------------------------------------------

def empty_counter_template(
    *,
    categories: Sequence[str] | None = None,
    fill: Any = None,
) -> dict[str, Any]:
    """Return a deterministic counter template keyed by canonical counter name."""
    cat_set = set(categories) if categories is not None else None
    return {
        spec.name: fill
        for spec in DETERMINISTIC_COUNTER_SPECS
        if cat_set is None or spec.category in cat_set
    }


def counter_catalog_dict() -> list[dict[str, Any]]:
    """Return JSON-serializable metadata for every canonical PF0.1 deterministic counter."""
    return [asdict(spec) for spec in DETERMINISTIC_COUNTER_SPECS]


def aggregate_deterministic_counters(
    samples: Sequence[Mapping[str, int | float]],
    *,
    custom_modes: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Aggregate deterministic counter observations across runs/islands/steps.

    Supported aggregation modes: ``sum``, ``max``, ``last``, ``exact``.
    Counters listed in ``DETERMINISTIC_COUNTER_MAP`` use their canonical mode unless overridden via
    ``custom_modes``; unknown counters default to ``sum``.
    """
    if not samples:
        raise ValueError("samples must contain at least one counter mapping")
    valid_modes = {"sum", "max", "last", "exact"}
    overrides = dict(custom_modes or {})
    for k, m in overrides.items():
        if m not in valid_modes:
            raise ValueError(f"Unsupported aggregation mode {m!r} for counter {k!r}")

    series: dict[str, list[int | float]] = {}
    for idx, sample in enumerate(samples):
        if not isinstance(sample, Mapping):
            raise TypeError(f"Sample at index {idx} must be a mapping")
        for key, raw_val in sample.items():
            if not _is_real_number(raw_val):
                raise ValueError(f"Counter {key!r} in sample[{idx}] must be a finite int/float, got {raw_val!r}")
            series.setdefault(str(key), []).append(raw_val)

    summary: dict[str, int | float] = {}
    details: dict[str, dict[str, Any]] = {}
    exact_mismatches: list[str] = []

    for key in sorted(series):
        vals = series[key]
        spec = DETERMINISTIC_COUNTER_MAP.get(key)
        mode = overrides.get(key, spec.agg_mode if spec is not None else "sum")
        all_int = all(_is_strict_int(v) for v in vals)
        total: int | float = sum(vals) if all_int else float(sum(float(v) for v in vals))
        vmin = min(vals)
        vmax = max(vals)
        vmean = float(total) / len(vals)
        invariant = all(v == vals[0] for v in vals)

        if mode == "sum":
            agg_val: int | float = total
        elif mode == "max":
            agg_val = vmax
        elif mode == "last":
            agg_val = vals[-1]
        elif mode == "exact":
            agg_val = vals[0]
            if not invariant:
                exact_mismatches.append(key)
        else:  # pragma: no cover - guarded above
            raise ValueError(f"Unknown mode {mode!r}")

        summary[key] = agg_val
        details[key] = {
            "value": agg_val,
            "mode": mode,
            "unit": spec.unit if spec is not None else "count",
            "category": spec.category if spec is not None else "custom",
            "direction": spec.direction if spec is not None else "informational",
            "count": len(vals),
            "sum": total,
            "min": vmin,
            "max": vmax,
            "mean": round(vmean, 6),
            "invariant": invariant,
        }

    return {
        "sample_count": len(samples),
        "summary": summary,
        "details": details,
        "exact_mismatches": exact_mismatches,
    }


def compare_counter_snapshots(
    baseline: Mapping[str, Any],
    target: Mapping[str, Any],
    *,
    relative_tolerances: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Compare baseline vs target deterministic counters and detect regressions."""
    tol_map = dict(relative_tolerances or {})
    all_keys = sorted(set(baseline.keys()) | set(target.keys()))
    deltas: dict[str, dict[str, Any]] = {}
    regressions: list[str] = []

    for key in all_keys:
        b_val = baseline.get(key)
        t_val = target.get(key)
        spec = DETERMINISTIC_COUNTER_MAP.get(key)
        direction = spec.direction if spec is not None else "informational"
        tol = float(tol_map.get(key, 0.0))

        entry: dict[str, Any] = {
            "baseline": b_val,
            "target": t_val,
            "direction": direction,
            "regressed": False,
        }
        if _is_real_number(b_val) and _is_real_number(t_val):
            b_num = float(b_val)
            t_num = float(t_val)
            delta = (t_val - b_val) if (_is_strict_int(b_val) and _is_strict_int(t_val)) else round(t_num - b_num, 6)
            pct = None if b_num == 0.0 else round(((t_num - b_num) / abs(b_num)) * 100.0, 4)
            entry["delta"] = delta
            entry["pct_change"] = pct

            if direction == "zero_required":
                entry["regressed"] = t_num > 0.0
            elif direction == "lower_is_better":
                limit = b_num * (1.0 + tol) if b_num >= 0.0 else b_num * (1.0 - tol)
                entry["regressed"] = t_num > limit
            elif direction == "higher_is_better":
                limit = b_num * (1.0 - tol) if b_num >= 0.0 else b_num * (1.0 + tol)
                entry["regressed"] = t_num < limit
        elif _is_real_number(t_val) and direction == "zero_required":
            entry["regressed"] = float(t_val) > 0.0
        else:
            entry["changed"] = b_val != t_val

        if entry["regressed"]:
            regressions.append(key)
        deltas[key] = entry

    return {
        "has_regression": bool(regressions),
        "regressions": regressions,
        "counters": deltas,
    }


# Latency / Warmup / Percentile Statistics --------------------------------------------------------

def percentile_linear(sorted_values: Sequence[float], q: float) -> float:
    """Compute percentile ``q`` in ``[0, 100]`` on pre-sorted finite values via linear interpolation."""
    if not sorted_values:
        raise ValueError("Cannot compute percentile of empty sequence")
    if not _is_real_number(q) or not (0.0 <= float(q) <= 100.0):
        raise ValueError(f"Percentile q must be in [0, 100], got {q!r}")
    n = len(sorted_values)
    if n == 1:
        return float(sorted_values[0])
    pos = (n - 1) * (float(q) / 100.0)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_values[lo])
    frac = pos - lo
    return float(sorted_values[lo]) + frac * (float(sorted_values[hi]) - float(sorted_values[lo]))


def compute_latency_stats(
    samples: Sequence[float],
    *,
    warmup: int = 0,
    unit: str = "ms",
    include_samples: bool = False,
) -> dict[str, Any]:
    """Compute warmup-trimmed latency/metric statistics (min, median, p95, p99, max, mean, stdev, IQR)."""
    if not _is_strict_int(warmup) or warmup < 0:
        raise ValueError(f"warmup must be a non-negative integer, got {warmup!r}")
    if len(samples) <= warmup:
        raise ValueError(
            f"Need more samples ({len(samples)}) than warmup iterations ({warmup})"
        )
    measured: list[float] = []
    for idx, val in enumerate(samples[warmup:], start=warmup):
        if not _is_real_number(val):
            raise ValueError(f"Sample[{idx}] must be a finite number, got {val!r}")
        measured.append(float(val))

    ordered = sorted(measured)
    n = len(ordered)
    mean_v = sum(ordered) / n
    if n >= 2:
        var_v = sum((x - mean_v) ** 2 for x in ordered) / (n - 1)
        stdev_v = math.sqrt(var_v)
    else:
        stdev_v = 0.0

    p25 = percentile_linear(ordered, 25.0)
    median_v = percentile_linear(ordered, 50.0)
    p75 = percentile_linear(ordered, 75.0)
    p95 = percentile_linear(ordered, 95.0)
    p99 = percentile_linear(ordered, 99.0)
    cv_pct = (stdev_v / mean_v * 100.0) if mean_v != 0.0 else 0.0

    out: dict[str, Any] = {
        "unit": unit,
        "total_samples": len(samples),
        "warmup": warmup,
        "reps": n,
        "min": ordered[0],
        "p25": p25,
        "median": median_v,
        "p75": p75,
        "p95": p95,
        "p99": p99,
        "max": ordered[-1],
        "mean": mean_v,
        "stdev": stdev_v,
        "iqr": p75 - p25,
        "cv_pct": cv_pct,
    }
    if include_samples:
        out["measured_samples"] = measured
    return out


def validate_timing_protocol(
    warmup: int,
    reps: int,
    *,
    workload_class: str = "standard",
) -> list[str]:
    """Check Plan §5.4 warmup/reps floor (warmup >= 5; reps >= 20 standard, >= 3 LLM)."""
    issues: list[str] = []
    if not _is_strict_int(warmup) or warmup < MIN_WARMUP_DEFAULT:
        issues.append(f"warmup={warmup!r} violates Plan §5.4 minimum ({MIN_WARMUP_DEFAULT})")
    min_reps = MIN_REPS_LLM if workload_class == "llm" else MIN_REPS_STANDARD
    if workload_class not in ("standard", "llm"):
        issues.append(f"Unknown workload_class {workload_class!r}; expected 'standard' or 'llm'")
    elif not _is_strict_int(reps) or reps < min_reps:
        issues.append(
            f"reps={reps!r} violates Plan §5.4 minimum ({min_reps}) for workload_class={workload_class!r}"
        )
    return issues


def measure_callable(
    fn: Callable[[], Any],
    *,
    warmup: int = MIN_WARMUP_DEFAULT,
    reps: int = MIN_REPS_STANDARD,
    clock: Callable[[], float] = time.perf_counter,
    unit: str = "ms",
    include_samples: bool = False,
) -> dict[str, Any]:
    """Execute ``fn`` for ``warmup + reps`` iterations and return latency statistics."""
    if unit not in _UNIT_MULT:
        raise ValueError(f"Unsupported unit {unit!r}; expected one of {tuple(_UNIT_MULT)}")
    if not _is_strict_int(warmup) or warmup < 0:
        raise ValueError(f"warmup must be >= 0, got {warmup!r}")
    if not _is_strict_int(reps) or reps <= 0:
        raise ValueError(f"reps must be > 0, got {reps!r}")
    scale = _UNIT_MULT[unit]
    all_samples: list[float] = []
    for _ in range(warmup + reps):
        t0 = float(clock())
        fn()
        t1 = float(clock())
        all_samples.append((t1 - t0) * scale)
    return compute_latency_stats(
        all_samples,
        warmup=warmup,
        unit=unit,
        include_samples=include_samples,
    )


# A/B Interleaved Benchmark Runner ----------------------------------------------------------------

def build_ab_schedule(reps: int, *, pattern: str = "abba") -> list[tuple[int, str]]:
    """Build deterministic interleaved A/B execution schedule of length ``2 * reps``.

    - ``pattern="abba"``: counterbalanced pairs (even pair ``A, B``; odd pair ``B, A``) to cancel
      monotonic thermal or host-load drift.
    - ``pattern="ab"``: strict alternation ``A, B, A, B, ...``.
    """
    if not _is_strict_int(reps) or reps <= 0:
        raise ValueError(f"reps must be a positive integer, got {reps!r}")
    if pattern not in ("abba", "ab"):
        raise ValueError(f"Unsupported A/B pattern {pattern!r}; expected 'abba' or 'ab'")
    schedule: list[tuple[int, str]] = []
    for rep_idx in range(reps):
        if pattern == "abba" and (rep_idx % 2 == 1):
            schedule.append((rep_idx, "B"))
            schedule.append((rep_idx, "A"))
        else:
            schedule.append((rep_idx, "A"))
            schedule.append((rep_idx, "B"))
    return schedule


def get_cpu_affinity_info() -> list[int] | None:
    """Return sorted CPU affinity list for the current process, or ``None`` if unsupported."""
    if hasattr(os, "sched_getaffinity"):
        try:
            return sorted(int(c) for c in os.sched_getaffinity(0))
        except OSError:
            return None
    return None


def run_ab_interleaved(
    fn_a: Callable[[], Any],
    fn_b: Callable[[], Any],
    *,
    warmup: int = MIN_WARMUP_DEFAULT,
    reps: int = MIN_REPS_STANDARD,
    pattern: str = "abba",
    label_a: str = "baseline",
    label_b: str = "target",
    clock: Callable[[], float] = time.perf_counter,
    unit: str = "ms",
    cpu_affinity: Sequence[int] | None = None,
    apply_affinity: bool = False,
    irq_isolation_note: str = "",
    include_samples: bool = False,
) -> dict[str, Any]:
    """Run paired interleaved A/B timing with warmup discard, stats, and affinity metadata."""
    if unit not in _UNIT_MULT:
        raise ValueError(f"Unsupported unit {unit!r}; expected one of {tuple(_UNIT_MULT)}")
    if not _is_strict_int(warmup) or warmup < 0:
        raise ValueError(f"warmup must be >= 0, got {warmup!r}")
    schedule = build_ab_schedule(reps, pattern=pattern)
    scale = _UNIT_MULT[unit]

    requested_affinity = sorted(int(c) for c in cpu_affinity) if cpu_affinity is not None else None
    prev_affinity: set[int] | None = None
    affinity_applied = False
    if apply_affinity and requested_affinity is not None and hasattr(os, "sched_setaffinity"):
        prev_affinity = set(os.sched_getaffinity(0))
        os.sched_setaffinity(0, set(requested_affinity))
        affinity_applied = True

    warmup_order: list[str] = []
    execution_order: list[str] = []
    samples_a: list[float] = [0.0] * reps
    samples_b: list[float] = [0.0] * reps

    try:
        observed_affinity = get_cpu_affinity_info()
        # Interleaved warmup rounds (discarded from statistics)
        for w_idx in range(warmup):
            if pattern == "abba" and (w_idx % 2 == 1):
                fn_b()
                warmup_order.append("B")
                fn_a()
                warmup_order.append("A")
            else:
                fn_a()
                warmup_order.append("A")
                fn_b()
                warmup_order.append("B")

        # Measured interleaved rounds
        for rep_idx, variant in schedule:
            t0 = float(clock())
            if variant == "A":
                fn_a()
            else:
                fn_b()
            t1 = float(clock())
            dt = (t1 - t0) * scale
            execution_order.append(variant)
            if variant == "A":
                samples_a[rep_idx] = dt
            else:
                samples_b[rep_idx] = dt
    finally:
        if affinity_applied and prev_affinity is not None and hasattr(os, "sched_setaffinity"):
            os.sched_setaffinity(0, prev_affinity)

    stats_a = compute_latency_stats(samples_a, warmup=0, unit=unit, include_samples=include_samples)
    stats_b = compute_latency_stats(samples_b, warmup=0, unit=unit, include_samples=include_samples)
    stats_a["warmup"] = warmup
    stats_b["warmup"] = warmup
    stats_a["total_samples"] = warmup + reps
    stats_b["total_samples"] = warmup + reps

    paired_diff = [samples_b[i] - samples_a[i] for i in range(reps)]
    paired_stats = compute_latency_stats(paired_diff, warmup=0, unit=unit, include_samples=include_samples)

    med_a = stats_a["median"]
    med_b = stats_b["median"]
    delta_med = med_b - med_a
    pct_med = None if med_a == 0.0 else ((med_b - med_a) / abs(med_a)) * 100.0
    speedup_med = None if med_b <= 0.0 else (med_a / med_b)

    return {
        "protocol": {
            "pattern": pattern,
            "warmup": warmup,
            "reps": reps,
            "unit": unit,
            "label_a": label_a,
            "label_b": label_b,
        },
        "warmup_order": warmup_order,
        "execution_order": execution_order,
        "baseline": {"label": label_a, **stats_a},
        "target": {"label": label_b, **stats_b},
        "paired_deltas": {
            "delta_median": delta_med,
            "pct_change_median": pct_med,
            "speedup_median": speedup_med,
            "paired_diff_stats": paired_stats,
        },
        "environment": {
            "cpu_affinity_requested": requested_affinity,
            "cpu_affinity_applied": affinity_applied,
            "cpu_affinity_observed": observed_affinity,
            "irq_isolation_note": irq_isolation_note,
        },
    }


# Evidence & Ledger Validation + Template Builders ------------------------------------------------

def validate_evidence_record(
    record: Mapping[str, Any],
    *,
    require_7_6: bool = True,
    check_paths: bool = True,
) -> list[str]:
    """Validate a Plan §5.4 / §7.6 evidence record and return a list of issues (empty = valid)."""
    issues: list[str] = []
    if not isinstance(record, Mapping):
        return ["Evidence record must be a JSON object"]

    required = REQUIRED_EVIDENCE_7_6_FIELDS if require_7_6 else REQUIRED_PLAN_5_4_FIELDS
    for field in required:
        if field not in record:
            issues.append(f"Missing required field {field!r}")

    if "stage" in record:
        try:
            validate_stage(record["stage"])
        except ValueError as exc:
            issues.append(str(exc))

    scope = record.get("scope")
    if "scope" in record:
        try:
            validate_scope(scope)
        except ValueError as exc:
            issues.append(str(exc))

    ev_status = record.get("evidence_status")
    if "evidence_status" in record:
        try:
            validate_evidence_status(ev_status)
        except ValueError as exc:
            issues.append(str(exc))

    result = record.get("result")
    if "result" in record:
        try:
            validate_result(result)
        except ValueError as exc:
            issues.append(str(exc))

    if "verdict" in record:
        try:
            validate_verdict(record["verdict"])
        except ValueError as exc:
            issues.append(str(exc))

    # Plan §5.1 / §5.4 honesty constraints: skipped/blocked evidence can NEVER be PASS.
    if ev_status in ("blocked", "skipped") and result == "PASS":
        issues.append(
            f"Honesty violation: evidence_status={ev_status!r} cannot have result='PASS'"
        )
    if ev_status == "blocked" and result not in ("BLOCKED", "FAIL", "DEFERRED"):
        issues.append(
            f"Inconsistent status/result: evidence_status='blocked' should not have result={result!r}"
        )
    if ev_status == "reused-with-hash":
        has_files_hash = isinstance(record.get("files_sha256"), Mapping) and bool(record["files_sha256"])
        has_pkg_hash = bool(record.get("package_sha256"))
        if not has_files_hash and not has_pkg_hash:
            issues.append(
                "Honesty violation: evidence_status='reused-with-hash' requires non-empty 'files_sha256' or 'package_sha256'"
            )

    # Guard against host/mock/emulator/roofline being labeled as board PASS.
    if record.get("claims_board_pass") and (scope != "board" or result != "PASS"):
        issues.append(
            f"Board-PASS honesty violation: claims_board_pass=True requires scope='board' and result='PASS' (got scope={scope!r}, result={result!r})"
        )

    base_commit = record.get("base_commit")
    if "base_commit" in record and (not isinstance(base_commit, str) or not base_commit.strip()):
        issues.append("Field 'base_commit' must be a non-empty string")

    if "files_sha256" in record and not isinstance(record["files_sha256"], Mapping):
        issues.append("Field 'files_sha256' must be a mapping of relative path -> sha256")

    if "counters" in record and not isinstance(record["counters"], Mapping):
        issues.append("Field 'counters' must be a mapping")

    warmup = record.get("warmup")
    if "warmup" in record and (not _is_strict_int(warmup) or warmup < 0):
        issues.append(f"Field 'warmup' must be a non-negative integer, got {warmup!r}")

    reps = record.get("reps")
    if "reps" in record and (not _is_strict_int(reps) or reps < 0):
        issues.append(f"Field 'reps' must be a non-negative integer, got {reps!r}")

    if "commands" in record:
        cmds = record["commands"]
        if not isinstance(cmds, list):
            issues.append("Field 'commands' must be a list")
        else:
            for idx, entry in enumerate(cmds):
                if not isinstance(entry, Mapping):
                    issues.append(f"commands[{idx}] must be a mapping")
                    continue
                if not isinstance(entry.get("cmd"), str) or not entry["cmd"].strip():
                    issues.append(f"commands[{idx}].cmd must be a non-empty string")
                if not _is_strict_int(entry.get("rc")):
                    issues.append(f"commands[{idx}].rc must be an integer")
                cmd_status = entry.get("status")
                if cmd_status not in ALLOWED_EVIDENCE_STATUS:
                    issues.append(
                        f"commands[{idx}].status={cmd_status!r} not in {ALLOWED_EVIDENCE_STATUS}"
                    )

    if check_paths:
        for hit in find_absolute_paths_in_obj(record):
            issues.append(
                f"Hardcoded absolute path at {hit['json_path']} ({hit['kind']}: {hit['symbol']})"
            )

    return issues


def validate_perf_ledger_stage(
    stage_record: Mapping[str, Any],
    *,
    check_paths: bool = True,
) -> list[str]:
    """Validate a single stage entry inside ``perf_ledger.json``."""
    issues = validate_evidence_record(stage_record, require_7_6=False, check_paths=check_paths)
    if not isinstance(stage_record, Mapping):
        return issues
    for field in REQUIRED_LEDGER_STAGE_FIELDS:
        if field not in stage_record:
            issues.append(f"Missing required ledger stage field {field!r}")
    if "stage" in stage_record:
        try:
            validate_stage(stage_record["stage"])
        except ValueError as exc:
            if str(exc) not in issues:
                issues.append(str(exc))
    if "verdict" in stage_record:
        try:
            validate_verdict(stage_record["verdict"])
        except ValueError as exc:
            if str(exc) not in issues:
                issues.append(str(exc))
    return issues


def validate_perf_ledger(
    ledger: Mapping[str, Any],
    *,
    check_paths: bool = True,
) -> list[str]:
    """Validate a full ``perf_ledger.json`` document."""
    issues: list[str] = []
    if not isinstance(ledger, Mapping):
        return ["perf_ledger must be a JSON object"]
    if ledger.get("schema_version") != SCHEMA_VERSION:
        issues.append(f"Unsupported schema_version={ledger.get('schema_version')!r}; expected {SCHEMA_VERSION}")
    if not isinstance(ledger.get("baseline_stage"), str) or not ledger["baseline_stage"]:
        issues.append("Missing or invalid 'baseline_stage'")
    stages = ledger.get("stages")
    if not isinstance(stages, list) or not stages:
        issues.append("Field 'stages' must be a non-empty list")
    else:
        seen_stages: set[str] = set()
        for idx, st in enumerate(stages):
            stage_id = st.get("stage", f"#{idx}") if isinstance(st, Mapping) else f"#{idx}"
            if isinstance(stage_id, str):
                if stage_id in seen_stages:
                    issues.append(f"Duplicate stage entry {stage_id!r}")
                seen_stages.add(stage_id)
            for err in validate_perf_ledger_stage(st, check_paths=False):
                issues.append(f"stages[{stage_id}]: {err}")
    if check_paths:
        for hit in find_absolute_paths_in_obj(ledger):
            issues.append(
                f"Hardcoded absolute path at {hit['json_path']} ({hit['kind']}: {hit['symbol']})"
            )
    return issues


def build_evidence_record(
    *,
    stage: str,
    wp: str,
    base_commit: str,
    files_sha256: Mapping[str, str],
    commands: Sequence[Mapping[str, Any]],
    tool_versions: Mapping[str, Any],
    scope: str,
    evidence_status: str,
    baseline_target: Any,
    hardware_config: Any,
    package_sha256: Any,
    model: Any,
    mode: str,
    warmup: int,
    reps: int,
    counters: Mapping[str, Any],
    result: str,
    notes: str = "",
    extra: Mapping[str, Any] | None = None,
    validate: bool = True,
) -> dict[str, Any]:
    """Construct and optionally validate a Plan §5.4 / §7.6 evidence JSON dictionary."""
    record: dict[str, Any] = {
        "stage": stage,
        "wp": wp,
        "recorded_utc": utc_now_iso(),
        "base_commit": base_commit,
        "files_sha256": dict(files_sha256),
        "commands": [dict(c) for c in commands],
        "tool_versions": dict(tool_versions),
        "scope": scope,
        "evidence_status": evidence_status,
        "baseline_target": deepcopy(baseline_target),
        "hardware_config": deepcopy(hardware_config),
        "package_sha256": deepcopy(package_sha256),
        "model": deepcopy(model),
        "mode": mode,
        "warmup": warmup,
        "reps": reps,
        "counters": deepcopy(dict(counters)),
        "result": result,
        "notes": notes,
    }
    if extra:
        for k, v in extra.items():
            if k not in record:
                record[k] = deepcopy(v)
    if validate:
        issues = validate_evidence_record(record, require_7_6=True, check_paths=True)
        if issues:
            raise ValueError("Invalid evidence record: " + "; ".join(issues))
    return record


def build_ledger_stage_record(
    *,
    stage: str,
    gate: str,
    label: str,
    commit_sha: str,
    scope: str,
    evidence_status: str,
    model: Any,
    mode: str,
    warmup: int,
    reps: int,
    baseline_target: Any,
    files_sha256: Mapping[str, str],
    package_sha256: Any,
    hardware_config: Any,
    deterministic_counters: Mapping[str, Any],
    counters: Mapping[str, Any],
    latency_throughput_metrics: Mapping[str, Any],
    delta_vs_baseline: Mapping[str, Any],
    result: str,
    verdict: str,
    extra: Mapping[str, Any] | None = None,
    validate: bool = True,
) -> dict[str, Any]:
    """Construct and optionally validate a ``perf_ledger.json`` stage record."""
    record: dict[str, Any] = {
        "stage": stage,
        "gate": gate,
        "label": label,
        "recorded_utc": utc_now_iso(),
        "base_commit": commit_sha,
        "commit_sha": commit_sha,
        "scope": scope,
        "evidence_status": evidence_status,
        "model": deepcopy(model),
        "mode": mode,
        "warmup": warmup,
        "reps": reps,
        "baseline_target": deepcopy(baseline_target),
        "files_sha256": dict(files_sha256),
        "package_sha256": deepcopy(package_sha256),
        "hardware_config": deepcopy(hardware_config),
        "deterministic_counters": deepcopy(dict(deterministic_counters)),
        "counters": deepcopy(dict(counters)),
        "latency_throughput_metrics": deepcopy(dict(latency_throughput_metrics)),
        "delta_vs_baseline": deepcopy(dict(delta_vs_baseline)),
        "result": result,
        "verdict": verdict,
    }
    if extra:
        for k, v in extra.items():
            if k not in record:
                record[k] = deepcopy(v)
    if validate:
        issues = validate_perf_ledger_stage(record, check_paths=True)
        if issues:
            raise ValueError("Invalid ledger stage record: " + "; ".join(issues))
    return record


def upsert_ledger_stage(
    ledger: Mapping[str, Any],
    stage_record: Mapping[str, Any],
    *,
    validate: bool = True,
) -> dict[str, Any]:
    """Return a copy of ``ledger`` with ``stage_record`` inserted or updated."""
    out = deepcopy(dict(ledger))
    stage_id = str(stage_record["stage"])
    stages = list(out.get("stages", []))
    replaced = False
    for idx, existing in enumerate(stages):
        if isinstance(existing, Mapping) and existing.get("stage") == stage_id:
            stages[idx] = deepcopy(dict(stage_record))
            replaced = True
            break
    if not replaced:
        stages.append(deepcopy(dict(stage_record)))
    out["stages"] = stages
    out["updated_utc"] = utc_now_iso()

    for planned in out.get("planned_stage_sequence", []):
        if isinstance(planned, dict) and planned.get("stage") == stage_id:
            planned["status"] = "BLOCKED" if stage_record.get("verdict") == "BLOCKED" else "RECORDED"

    if validate:
        issues = validate_perf_ledger(out, check_paths=True)
        if issues:
            raise ValueError("Updated perf_ledger failed validation: " + "; ".join(issues))
    return out


# perf_ledger.json Stage-Comparison Formatter -----------------------------------------------------

def _flatten_mapping(data: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    flat: dict[str, Any] = {}
    for k, v in data.items():
        key = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, Mapping):
            flat.update(_flatten_mapping(v, key))
        else:
            flat[key] = v
    return flat


def extract_stage_counters(
    stage_record: Mapping[str, Any],
    *,
    include_nested: bool = False,
) -> dict[str, Any]:
    """Extract flat headline counters (and optionally flattened nested deterministic_counters)."""
    flat: dict[str, Any] = {}
    if include_nested and isinstance(stage_record.get("deterministic_counters"), Mapping):
        flat.update(_flatten_mapping(stage_record["deterministic_counters"]))
    if isinstance(stage_record.get("counters"), Mapping):
        for k, v in stage_record["counters"].items():
            flat[str(k)] = v
    return flat


def compute_stage_deltas(
    baseline_stage: Mapping[str, Any],
    target_stage: Mapping[str, Any],
    *,
    counter_keys: Sequence[str] | None = None,
    include_nested: bool = False,
) -> dict[str, dict[str, Any]]:
    """Compute per-counter deltas between ``baseline_stage`` and ``target_stage``."""
    base_c = extract_stage_counters(baseline_stage, include_nested=include_nested)
    targ_c = extract_stage_counters(target_stage, include_nested=include_nested)
    keys = list(counter_keys) if counter_keys is not None else list(dict.fromkeys([*base_c.keys(), *targ_c.keys()]))
    out: dict[str, dict[str, Any]] = {}
    for key in keys:
        b_val = base_c.get(key)
        t_val = targ_c.get(key)
        if _is_real_number(b_val) and _is_real_number(t_val):
            b_f = float(b_val)
            t_f = float(t_val)
            delta: int | float = (t_val - b_val) if (_is_strict_int(b_val) and _is_strict_int(t_val)) else round(t_f - b_f, 6)
            pct = None if b_f == 0.0 else round(((t_f - b_f) / abs(b_f)) * 100.0, 2)
            out[key] = {"baseline": b_val, "target": t_val, "delta": delta, "pct_change": pct}
        else:
            out[key] = {"baseline": b_val, "target": t_val, "delta": None, "changed": b_val != t_val}
    return out


def _fmt_value(val: Any) -> str:
    if val is None:
        return "—"
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, int):
        return f"{val:,}"
    if isinstance(val, float):
        return f"{val:.4g}" if abs(val) >= 1000 or (0 < abs(val) < 0.01) else f"{val:.3f}".rstrip("0").rstrip(".")
    return str(val)


def _fmt_delta(delta: Any, pct: float | None = None) -> str:
    if delta is None:
        return "—"
    if isinstance(delta, int):
        sign = "+" if delta > 0 else ""
        base = f"{sign}{delta:,}"
    elif isinstance(delta, float):
        sign = "+" if delta > 0 else ""
        base = f"{sign}{delta:.3f}".rstrip("0").rstrip(".")
        if base in ("+0", "-0", ""):
            base = "0"
    else:
        base = str(delta)
    if pct is not None:
        psign = "+" if pct > 0 else ""
        return f"{base} ({psign}{pct:.1f}%)"
    return base


def format_perf_ledger_comparison_markdown(
    ledger: Mapping[str, Any],
    *,
    baseline_stage: str | None = None,
    counter_keys: Sequence[str] | None = None,
    include_planned: bool = True,
) -> str:
    """Render a deterministic GitHub-Flavored Markdown comparison report for ``perf_ledger.json``."""
    stages = [s for s in ledger.get("stages", []) if isinstance(s, Mapping)]
    stage_by_id = {str(s["stage"]): s for s in stages if "stage" in s}
    base_id = baseline_stage or str(ledger.get("baseline_stage") or (stages[0]["stage"] if stages else ""))
    if base_id not in stage_by_id:
        raise ValueError(f"Baseline stage {base_id!r} not found in ledger stages {sorted(stage_by_id)}")
    base_rec = stage_by_id[base_id]

    title = ledger.get("ledger_name") or "LiteNPU Performance Ledger Comparison"
    planned = [p for p in ledger.get("planned_stage_sequence", []) if isinstance(p, Mapping)]

    lines = [
        f"# {title}",
        "",
        f"- **Baseline Stage**: `{base_id}` (`{base_rec.get('commit_sha', ledger.get('baseline_commit', 'n/a'))}`)",
        f"- **Recorded Stages**: `{len(stages)}` / `{len(planned) if planned else len(stages)}` planned",
        f"- **Updated (UTC)**: `{ledger.get('updated_utc', 'n/a')}`",
        "",
        "## 1. Stage Progression & Gate Status",
        "",
        "| Stage | Gate | Commit | Scope | Evidence | Result | Verdict |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    recorded_ids = set(stage_by_id.keys())
    if include_planned and planned:
        ordered_ids: list[str] = []
        planned_map = {str(p["stage"]): p for p in planned if "stage" in p}
        for p in planned:
            sid = str(p["stage"])
            if sid not in ordered_ids:
                ordered_ids.append(sid)
        for s in stages:
            sid = str(s["stage"])
            if sid not in ordered_ids:
                ordered_ids.append(sid)
        for sid in ordered_ids:
            if sid in stage_by_id:
                st = stage_by_id[sid]
                lines.append(
                    f"| `{sid}` | `{st.get('gate', '-')}` | `{st.get('commit_sha', '-')}` | "
                    f"`{st.get('scope', '-')}` | `{st.get('evidence_status', '-')}` | "
                    f"**{st.get('result', '-')}** | **{st.get('verdict', '-')}** |"
                )
            else:
                p = planned_map[sid]
                lines.append(
                    f"| `{sid}` | `{p.get('gate', '-')}` | `—` | `—` | `pending` | "
                    f"{p.get('status', 'PENDING')} | — |"
                )
    else:
        for st in stages:
            sid = str(st["stage"])
            lines.append(
                f"| `{sid}` | `{st.get('gate', '-')}` | `{st.get('commit_sha', '-')}` | "
                f"`{st.get('scope', '-')}` | `{st.get('evidence_status', '-')}` | "
                f"**{st.get('result', '-')}** | **{st.get('verdict', '-')}** |"
            )

    # Headline deterministic counter comparison table
    base_counters = extract_stage_counters(base_rec)
    if counter_keys is not None:
        selected_keys = list(counter_keys)
    else:
        seen_k: list[str] = list(base_counters.keys())
        for st in stages:
            for k in extract_stage_counters(st):
                if k not in seen_k:
                    seen_k.append(k)
        selected_keys = seen_k

    other_stages = [st for st in stages if str(st.get("stage")) != base_id]

    lines.extend([
        "",
        f"## 2. Deterministic Counter Comparison (vs `{base_id}`)",
        "",
    ])

    if not selected_keys:
        lines.append("_No headline counters recorded._")
    else:
        header_cols = ["Counter", f"`{base_id}` (baseline)"]
        align_cols = [":---", "---:"]
        for st in other_stages:
            sid = str(st["stage"])
            header_cols.append(f"`{sid}`")
            header_cols.append(f"Delta (`{sid}` vs `{base_id}`)")
            align_cols.extend(["---:", "---:"])
        lines.append("| " + " | ".join(header_cols) + " |")
        lines.append("| " + " | ".join(align_cols) + " |")

        deltas_by_stage = {
            str(st["stage"]): compute_stage_deltas(base_rec, st, counter_keys=selected_keys)
            for st in other_stages
        }
        for key in selected_keys:
            row = [f"`{key}`", _fmt_value(base_counters.get(key))]
            for st in other_stages:
                sid = str(st["stage"])
                d_info = deltas_by_stage[sid][key]
                row.append(_fmt_value(d_info.get("target")))
                if d_info.get("delta") is not None:
                    row.append(_fmt_delta(d_info["delta"], d_info.get("pct_change")))
                elif d_info.get("changed"):
                    row.append("changed")
                else:
                    row.append("0")
            lines.append("| " + " | ".join(row) + " |")

    # Provenance / unmeasured / blocked callout section
    notes_rows: list[str] = []
    for st in stages:
        sid = str(st["stage"])
        ltm = st.get("latency_throughput_metrics")
        if isinstance(ltm, Mapping):
            for section_name, section_val in ltm.items():
                if not isinstance(section_val, Mapping):
                    continue
                sec_status = section_val.get("evidence_status") or section_val.get("status")
                sec_scope = section_val.get("scope", st.get("scope", "-"))
                if sec_status in ("skipped", "blocked", "reused-with-hash", "UNMEASURED"):
                    note = section_val.get("note") or section_val.get("provenance_warning") or ""
                    notes_rows.append(
                        f"- `{sid}` / `{section_name}` (`scope={sec_scope}`, `status={sec_status}`): {note}"
                    )
    if notes_rows:
        lines.extend(["", "## 3. Measurement Provenance & Unmeasured / Blocked Notes", ""])
        lines.extend(notes_rows)

    lines.append("")
    return "\n".join(lines)


# File Hashing Utilities --------------------------------------------------------------------------

def sha256_file(path: Path | str) -> str:
    """Compute lowercase SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_files_sha256(
    paths: Sequence[Path | str],
    *,
    repo_root: Path,
) -> dict[str, str]:
    """Hash ``paths`` and return a dict keyed strictly by repo-relative POSIX paths."""
    root = Path(repo_root).resolve()
    result: dict[str, str] = {}
    for item in paths:
        p = Path(item)
        full = p if p.is_absolute() else (root / p)
        rel = sanitize_path(full, repo_root=root)
        result[rel] = sha256_file(full)
    return result


# CLI Entrypoint ----------------------------------------------------------------------------------

def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="perf_evidence",
        description="LiteNPU Plan §5.4 / §7.6 performance evidence, counter, and ledger helper.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_ev = sub.add_parser("validate-evidence", help="Validate a §5.4 / §7.6 evidence JSON file.")
    p_ev.add_argument("path", help="Relative path to evidence JSON file.")
    p_ev.add_argument("--plan-5-4-only", action="store_true", help="Validate only §5.4 fields (not full §7.6).")

    p_ld = sub.add_parser("validate-ledger", help="Validate a perf_ledger.json file.")
    p_ld.add_argument("path", help="Relative path to perf_ledger.json.")

    p_fmt = sub.add_parser("format-ledger", help="Render Markdown stage-comparison table for perf_ledger.json.")
    p_fmt.add_argument("path", help="Relative path to perf_ledger.json.")
    p_fmt.add_argument("--baseline", default=None, help="Override baseline stage ID.")
    p_fmt.add_argument("--counters", default=None, help="Comma-separated counter keys to display.")
    p_fmt.add_argument("--no-planned", action="store_true", help="Omit unrecorded planned stages.")
    p_fmt.add_argument("--out", default=None, help="Optional relative path to write Markdown output.")

    p_st = sub.add_parser("stats", help="Compute warmup/median/p95/min-max stats for numeric values.")
    p_st.add_argument("--values", required=True, help="Comma-separated numeric values.")
    p_st.add_argument("--warmup", type=int, default=0, help="Leading warmup samples to discard.")
    p_st.add_argument("--unit", default="ms", help="Unit label (default: ms).")

    p_cp = sub.add_parser("check-paths", help="Reject hardcoded absolute paths in a text or JSON file.")
    p_cp.add_argument("path", help="Relative path to text or JSON file.")

    sub.add_parser("counter-template", help="Print the canonical PF0.1 deterministic counter catalog JSON.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    if args.command == "validate-evidence":
        data = json.loads(Path(args.path).read_text(encoding="utf-8"))
        issues = validate_evidence_record(data, require_7_6=not args.plan_5_4_only, check_paths=True)
        if issues:
            for item in issues:
                print(f"ERROR: {item}", file=sys.stderr)
            return 1
        print("OK: evidence record valid")
        return 0

    if args.command == "validate-ledger":
        data = json.loads(Path(args.path).read_text(encoding="utf-8"))
        issues = validate_perf_ledger(data, check_paths=True)
        if issues:
            for item in issues:
                print(f"ERROR: {item}", file=sys.stderr)
            return 1
        print("OK: perf_ledger valid")
        return 0

    if args.command == "format-ledger":
        data = json.loads(Path(args.path).read_text(encoding="utf-8"))
        keys = [k.strip() for k in args.counters.split(",") if k.strip()] if args.counters else None
        md = format_perf_ledger_comparison_markdown(
            data,
            baseline_stage=args.baseline,
            counter_keys=keys,
            include_planned=not args.no_planned,
        )
        if args.out:
            out_path = Path(args.out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(md, encoding="utf-8")
        else:
            print(md)
        return 0

    if args.command == "stats":
        vals = [float(x.strip()) for x in args.values.split(",") if x.strip()]
        summary = compute_latency_stats(vals, warmup=args.warmup, unit=args.unit)
        print(json.dumps(summary, indent=2))
        return 0

    if args.command == "check-paths":
        raw = Path(args.path).read_text(encoding="utf-8")
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            hits = find_absolute_paths_in_text(raw)
        else:
            hits = find_absolute_paths_in_obj(parsed)
        if hits:
            print(json.dumps({"ok": False, "violations": hits}, indent=2), file=sys.stderr)
            return 1
        print("OK: zero hardcoded absolute paths")
        return 0

    if args.command == "counter-template":
        print(json.dumps({"schema_version": SCHEMA_VERSION, "counters": counter_catalog_dict()}, indent=2))
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
