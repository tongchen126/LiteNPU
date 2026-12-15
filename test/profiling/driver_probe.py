#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Optional host ``mock://`` driver/session boundary probe.

Compiles a tiny host binary (``test/profiling/driver_probe.c``) against the in-tree
``driver/common`` + ``driver/backends/backend_mock.c`` stack (same approach as the
host driver tests, no FPGA/kernel/SDK needed) and executes one model package with
``litenpu_session_run`` on the ``mock://`` backend.

What it measures (host wall-clock only, clearly labeled):
  * model open / package load+validate / session+runner creation wall time,
  * session_run wall time split via linker ``--wrap`` hooks into runner execution,
    boundary FP32 quantize/dequantize, compact rows, BO sync and a residual
    session-boundary bucket (layout transpose + staging copies + shape cache + locks),
  * BO allocation counts/bytes per partition (weights, arena, LUT, ...).
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
from typing import Any

from litenpu.common import HardwareConfig, get_build_dir, get_tool_env
from litenpu.compiler import CompiledPackage
from test.profiling.catalog import repo_root


_WRAP_SYMBOLS = (
    "litenpu_runner_run_multi",
    "litenpu_cpu_quantize_f32",
    "litenpu_cpu_dequantize_f32",
    "litenpu_cpu_compact_rows_inplace",
    "litenpu_bo_sync",
    "litenpu_bo_sync_range",
    "litenpu_bo_alloc",
)


def _tool_cache_dir() -> Path:
    return get_build_dir("profiling", "_cache", "driver_probe")


def _driver_sources() -> tuple[list[Path], list[Path]]:
    root = repo_root()
    common_dir = root / "driver" / "common"
    backends_dir = root / "driver" / "backends"
    include_dirs = [
        root / "driver" / "include",
        root / "driver" / "include" / "internal",
        common_dir,
        backends_dir,
    ]
    common_srcs = sorted(common_dir.glob("*.c"))
    backend_srcs = [
        backends_dir / "linux_platform.c",
        backends_dir / "linux_file_io.c",
        backends_dir / "backend_mock.c",
        backends_dir / "mock_tile_exec.c",
    ]
    return include_dirs, [*common_srcs, *backend_srcs]


def _header_deps(include_dirs: list[Path]) -> list[Path]:
    root = repo_root()
    seen: dict[Path, Path] = {}
    for d in include_dirs:
        if not d.is_dir():
            continue
        for hfile in sorted(d.rglob("*.h")):
            seen[hfile.resolve()] = hfile
    return sorted(seen.values(), key=lambda p: p.as_posix())


def ensure_probe_binary(*, force: bool = False) -> Path:
    """Compile (or reuse cached) ``litenpu_driver_probe`` under build/profiling/_cache."""
    cache_dir = _tool_cache_dir()
    cache_dir.mkdir(parents=True, exist_ok=True)
    src = Path(__file__).resolve().parent / "driver_probe.c"
    include_dirs, dep_srcs = _driver_sources()
    header_deps = _header_deps(include_dirs)
    bin_path = cache_dir / "litenpu_driver_probe"
    stamp_path = cache_dir / "litenpu_driver_probe.stamp.json"

    h = hashlib.sha256()
    h.update(src.read_bytes())
    for p in dep_srcs:
        st = p.stat()
        h.update(f"{p.name}:{st.st_size}:{st.st_mtime_ns}".encode())
    root = repo_root()
    for p in header_deps:
        st = p.stat()
        rel = p.relative_to(root).as_posix() if p.is_relative_to(root) else p.name
        h.update(f"hdr:{rel}:{st.st_size}:{st.st_mtime_ns}:".encode())
        h.update(p.read_bytes())
    flags = [
        "-std=gnu99", "-D_DEFAULT_SOURCE", "-D_POSIX_C_SOURCE=200809L",
        "-O2", "-Wall", "-Wextra", "-Werror",
        *[f"-Wl,--wrap={sym}" for sym in _WRAP_SYMBOLS],
    ]
    h.update(" ".join(flags).encode())
    digest = h.hexdigest()
    if not force and bin_path.is_file() and stamp_path.is_file():
        try:
            stamp = json.loads(stamp_path.read_text(encoding="utf-8"))
            if stamp.get("digest") == digest:
                return bin_path
        except Exception:
            pass

    cc = os.environ.get("CC") or shutil.which("gcc") or "gcc"
    cmd = [
        cc,
        "-std=gnu99", "-D_DEFAULT_SOURCE", "-D_POSIX_C_SOURCE=200809L",
        "-O2", "-Wall", "-Wextra", "-Werror",
        *[f"-I{d}" for d in include_dirs],
        *[f"-Wl,--wrap={sym}" for sym in _WRAP_SYMBOLS],
        str(src),
        *[str(p) for p in dep_srcs],
        "-o", str(bin_path),
        "-pthread", "-lm",
    ]
    env = get_tool_env(include_vivado=False)
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            "Failed to compile driver probe:\n" + (proc.stderr or proc.stdout)[-4000:]
        )
    stamp_path.write_text(json.dumps({"digest": digest, "flags": flags}, indent=2), encoding="utf-8")
    return bin_path


def _derived_run(run: dict[str, Any]) -> dict[str, Any]:
    wraps = run.get("wraps", {})
    wall = int(run.get("wall_ns", 0))
    runner = int(wraps.get("runner_run_multi_wall_ns", 0))
    quant = int(wraps.get("quantize_wall_ns", 0))
    dequant = int(wraps.get("dequantize_wall_ns", 0))
    compact = int(wraps.get("compact_wall_ns", 0))
    bo_sync = int(wraps.get("bo_sync_wall_ns", 0)) + int(wraps.get("bo_sync_range_wall_ns", 0))
    other = max(0, wall - runner - quant - dequant - compact - bo_sync)
    return {
        "session_run_wall_ns": wall,
        "runner_execution_wall_ns": runner,
        "quantize_fp32_wall_ns": quant,
        "dequantize_fp32_wall_ns": dequant,
        "compact_rows_wall_ns": compact,
        "bo_sync_wall_ns": bo_sync,
        "other_session_boundary_wall_ns": other,
        "other_session_boundary_note": (
            "residual host wall: layout transpose scalar loops, session staging copies, "
            "shape-cache lookup, mutex/lock and runner setup"
        ),
        "runner_calls": int(wraps.get("runner_run_multi_calls", 0)),
        "quantize_calls": int(wraps.get("quantize_calls", 0)),
        "dequantize_calls": int(wraps.get("dequantize_calls", 0)),
        "compact_calls": int(wraps.get("compact_calls", 0)),
        "bo_sync_calls": int(wraps.get("bo_sync_calls", 0)) + int(wraps.get("bo_sync_range_calls", 0)),
    }


def run_driver_probe(
    compiled: CompiledPackage,
    hw_config: HardwareConfig,
    pkg_path: Path | str,
    *,
    mode: str = "logical_fp32",
    iters: int = 2,
    cores: int = 1,
    policy: str = "auto_cpu",
    timeout_s: float = 120.0,
) -> dict[str, Any]:
    """Run the host mock driver probe; failures are captured, never raised."""
    out: dict[str, Any] = {
        "available": False,
        "kind": "host_mock_driver_probe",
        "timing_note": (
            "HOST WALL-CLOCK TIMINGS ONLY on driver mock:// backend; "
            "includes C software tile emulation inside runner_execution_wall_ns, "
            "not FPGA cycles or silicon latency."
        ),
        "mode": mode,
        "policy": policy,
    }
    try:
        bin_path = ensure_probe_binary()
        cmd = [
            str(bin_path),
            str(Path(pkg_path)),
            hex(int(hw_config.feature_mask)),
            str(int(hw_config.tile_m)),
            str(int(hw_config.tile_n)),
            str(int(hw_config.tile_k)),
            str(int(hw_config.simd_k)),
            str(int(hw_config.lanes_n)),
            str(int(hw_config.dma_bus_width // 8)),
            str(mode),
            str(int(iters)),
            str(int(cores)),
            str(policy),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
        stdout = proc.stdout.strip()
        # Parse last JSON line (probe prints exactly one line; tolerate warnings).
        line = stdout.splitlines()[-1] if stdout else ""
        data = json.loads(line) if line.startswith("{") else None
        if data is None:
            raise RuntimeError(
                f"driver probe returned non-JSON output (rc={proc.returncode}): "
                f"{(proc.stderr or proc.stdout)[-2000:]}"
            )
        out.update(data)
        top_rc = int(data.get("rc", 1))
        out["probe_process_rc"] = int(proc.returncode)
        out["stderr_tail"] = proc.stderr[-1000:] if proc.stderr else ""
        runs = list(data.get("runs", []))
        successful_runs: list[dict[str, Any]] = []
        for r in runs:
            run_rc = int(r.get("rc", 1))
            r["successful"] = bool(run_rc == 0)
            if r["successful"]:
                r["derived"] = _derived_run(r)
                successful_runs.append(r)
            else:
                r["derived"] = {}
                if not r.get("error"):
                    r["error"] = data.get("run_error") or data.get("error") or ""
        out["runs"] = runs
        out["runs_derived"] = [r["derived"] for r in successful_runs]
        out["runs_derived_all"] = [r.get("derived", {}) for r in runs]
        out["successful_runs"] = len(successful_runs)
        out["failed_runs"] = len(runs) - len(successful_runs)
        out["all_runs_failed"] = bool(runs) and len(successful_runs) == 0
        out["partial_run_failure"] = bool(successful_runs) and len(successful_runs) < len(runs)
        out["derived"] = successful_runs[-1]["derived"] if successful_runs else None
        if successful_runs:
            out["stats"] = successful_runs[-1].get("stats", {})
        out["available"] = bool(top_rc == 0 and len(successful_runs) > 0)
        if top_rc != 0:
            if not data.get("error"):
                out["error"] = f"driver_probe top-level failure rc={top_rc}"
        elif not successful_runs:
            last_rc = int(runs[-1].get("rc", 1)) if runs else top_rc
            out["error"] = (
                data.get("run_error")
                or f"all {len(runs)} driver_probe run(s) failed (last rc={last_rc})"
            )
        pw = out.get("process_wraps") if isinstance(out.get("process_wraps"), dict) else {}
        out["bo_alloc_summary"] = {
            "calls": int(pw.get("bo_alloc_calls", 0) or 0),
            "bytes": int(pw.get("bo_alloc_bytes", 0) or 0),
            "wall_ns": int(pw.get("bo_alloc_wall_ns", 0) or 0),
            "bytes_by_partition": dict(pw.get("bo_alloc_bytes_by_partition", {}) or {}),
        }
        return out
    except Exception as exc:  # noqa: BLE001
        out["error"] = f"{type(exc).__name__}: {exc}"
        return out


__all__ = ["ensure_probe_binary", "run_driver_probe"]
