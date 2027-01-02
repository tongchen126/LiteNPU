#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Pure-stdlib benchmark engine for upstream ``llama.cpp`` on LiteNPU.

Reuses ``software/llamacpp/launcher.py`` for dynamic artifact discovery,
hardware/VRAM enumeration, GGUF header inspection, and multi-NPU layer split
calculation without pulling in ``software/llm/``, ``onnxruntime``, ``numpy``,
``fastapi``, or ``uvicorn``.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
import ctypes
from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import signal
import socket
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Iterator, Mapping, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from software.llamacpp import launcher as _launcher  # noqa: E402


# --------------------------------------------------------------------------- #
# Constants & Errors                                                          #
# --------------------------------------------------------------------------- #

DEFAULT_SUITES: tuple[str, ...] = ("llama_bench", "reference", "concurrency")
DEFAULT_PROMPT_TOKENS: int = 512
DEFAULT_GEN_TOKENS: int = 64
DEFAULT_REPETITIONS: int = 2
DEFAULT_CONCURRENCY: tuple[int, ...] = (1, 2, 4, 8)
DEFAULT_CONCURRENCY_MAX_TOKENS: int = 64
DEFAULT_CONCURRENCY_PROMPT_TOKENS: int = 40
DEFAULT_REFERENCE_PROMPT_TOKENS: int = 512
DEFAULT_REFERENCE_MAX_TOKENS: int = 64
DEFAULT_SERVER_CTX_SIZE: int = 4096

MOE_MODES: tuple[str, ...] = ("auto", "cache", "cpu-moe", "none", "ablation")

LITENPU_HW_INFO_FLAG_CLOCKS_VALID: int = 1 << 0

_PROMPT_SEED = (
    "The architecture of a field-programmable gate array combines configurable "
    "logic blocks, dedicated digital signal processing slices, block memory, and "
    "a programmable routing fabric. Modern accelerators pipeline matrix operations "
    "through parallel processing elements while overlapping direct memory access "
    "transfers with computation. "
)

_MOE_STATS_RE = re.compile(
    r"\[ggml-litenpu\]\s+(\S+)\s+MoE stats:\s*"
    r"slots=(\d+)\s+\(per_layer=(\d+),\s*pp=(\d+)\)\s*"
    r"decode_hits=(\d+)/(\d+)\s+\(([\d.]+)%\)\s*"
    r"npu_exp=(\d+)\s+cpu_exp=(\d+)\s+"
    r"decode_pcie_bytes=(\d+)\s+"
    r"prefill_hits=(\d+)/(\d+)\s+"
    r"pp_loads=(\d+)\s+"
    r"vram_peak=([\d.]+)/([\d.]+)\s+MiB\s+"
    r"failed_jobs=(\d+)"
)


class LlamaCppBenchError(RuntimeError):
    """Raised when benchmark configuration, server startup, or execution fails."""


# --------------------------------------------------------------------------- #
# C ABI Struct for `litenpu_hw_info_t` (for dynamic NPU clock query)          #
# --------------------------------------------------------------------------- #


class LitenpuHwInfo(ctypes.Structure):
    """Exact ctypes layout matching ``driver/include/litenpu_hw_info.h`` (176 B)."""

    _fields_ = [
        ("abi_version", ctypes.c_uint32),
        ("struct_size", ctypes.c_uint32),
        ("info_flags", ctypes.c_uint32),
        ("num_cores", ctypes.c_uint32),
        ("hw_abi_version", ctypes.c_uint32),
        ("drv_version", ctypes.c_uint32),
        ("tile_m", ctypes.c_uint32),
        ("tile_n", ctypes.c_uint32),
        ("tile_k", ctypes.c_uint32),
        ("simd_k", ctypes.c_uint32),
        ("lanes_n", ctypes.c_uint32),
        ("dma_bytes", ctypes.c_uint32),
        ("feature_mask", ctypes.c_uint32),
        ("feature_mask_any", ctypes.c_uint32),
        ("dtype_mask", ctypes.c_uint32),
        ("cmdq_fifo_depth", ctypes.c_uint32),
        ("max_ring_order", ctypes.c_uint32),
        ("mem_is_device_local", ctypes.c_uint32),
        ("phys_addr_bits", ctypes.c_uint32),
        ("hw_config_id", ctypes.c_uint32),
        ("reserved0", ctypes.c_uint32 * 2),
        ("sys_clk_hz", ctypes.c_uint64),
        ("npu_clk_hz", ctypes.c_uint64),
        ("vram_bytes", ctypes.c_uint64),
        ("onchip_per_core_bytes", ctypes.c_uint64),
        ("onchip_total_bytes", ctypes.c_uint64),
        ("mem_total_bytes", ctypes.c_uint64),
        ("reserved", ctypes.c_uint64 * 5),
    ]


# --------------------------------------------------------------------------- #
# Configuration & Plan Data Models                                            #
# --------------------------------------------------------------------------- #


@dataclass
class BenchConfig:
    """Parameters controlling ``llama-bench``, ``reference``, and ``concurrency``."""

    uri: str | None = None
    prompt_tokens: int = DEFAULT_PROMPT_TOKENS
    gen_tokens: int = DEFAULT_GEN_TOKENS
    repetitions: int = DEFAULT_REPETITIONS
    threads: int | None = None
    ngl: str | int | None = None
    fit_target: int | None = None
    kv_offload: bool = False
    moe_mode: str = "auto"
    moe_sched_mode: str | None = None
    moe_npu_cap: int | None = None
    moe_vram_budget_mb: int | None = None
    moe_bg_promote: str | None = None
    moe_promote_interval: int | None = None
    moe_cpu_threads: int | None = None
    offload_lm_head: bool = False
    multi_npu: str = "auto"
    tensor_split: str | None = None
    num_layers: int | None = None
    include_cpu_baseline: bool = False
    ctx_size: int = DEFAULT_SERVER_CTX_SIZE
    concurrency_levels: tuple[int, ...] = DEFAULT_CONCURRENCY
    concurrency_max_tokens: int = DEFAULT_CONCURRENCY_MAX_TOKENS
    concurrency_prompt_tokens: int = DEFAULT_CONCURRENCY_PROMPT_TOKENS
    reference_prompt_tokens: int = DEFAULT_REFERENCE_PROMPT_TOKENS
    reference_max_tokens: int = DEFAULT_REFERENCE_MAX_TOKENS
    api_key: str | None = None
    llama_cpp_dir: str | Path | None = None
    plugin_dir: str | Path | None = None
    driver_dir: str | Path | None = None
    npu_hz: float | None = None
    server_start_timeout_s: float = 180.0
    request_timeout_s: float = 600.0
    extra_bench_args: tuple[str, ...] = ()
    extra_server_args: tuple[str, ...] = ()


@dataclass
class LlamaBenchRunPlan:
    """Resolved command line & environment for a single ``llama-bench`` regime."""

    regime: str
    model_path: Path
    binary: Path
    binary_found: bool
    argv: list[str]
    env_overrides: dict[str, str]
    env: dict[str, str]
    devices: list[_launcher.NpuDeviceInfo]
    artifacts: _launcher.ArtifactPaths
    gguf: _launcher.GgufMetadata | None
    effective_moe_mode: str
    effective_multi_npu: str
    is_cpu_baseline: bool = False
    tensor_split: str | None = None
    layer_partitions: list[tuple[int, int, int]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------- #
# Parsing & Utility Helpers                                                   #
# --------------------------------------------------------------------------- #


def _slugify(name: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", str(name).strip()).strip("._-")
    return slug or "model"


def parse_int_csv(text: str, *, min_value: int = 1) -> tuple[int, ...]:
    """Parse a non-empty comma-separated list of integers."""
    vals: list[int] = []
    for raw in str(text).split(","):
        tok = raw.strip()
        if not tok:
            continue
        try:
            num = int(tok)
        except ValueError as exc:
            raise LlamaCppBenchError(f"Invalid integer token {tok!r} in {text!r}") from exc
        if num < min_value:
            raise LlamaCppBenchError(f"Value {num} must be >= {min_value}")
        vals.append(num)
    if not vals:
        raise LlamaCppBenchError("Expected a non-empty comma-separated integer list.")
    return tuple(vals)


def parse_suites(suites: Sequence[str] | str) -> list[str]:
    """Expand and validate ``--suites`` selection (supports ``all`` and CSV)."""
    items = [suites] if isinstance(suites, str) else list(suites)
    out: list[str] = []
    for raw in items:
        for tok in str(raw).split(","):
            name = tok.strip().lower()
            if not name:
                continue
            if name == "all":
                for suite_name in DEFAULT_SUITES:
                    if suite_name not in out:
                        out.append(suite_name)
                continue
            if name not in DEFAULT_SUITES:
                raise LlamaCppBenchError(
                    f"Unknown suite {name!r}; expected one of "
                    f"{', '.join(DEFAULT_SUITES)} or 'all'."
                )
            if name not in out:
                out.append(name)
    if not out:
        raise LlamaCppBenchError("At least one benchmark suite must be selected.")
    return out


def make_prompt(target_tokens: int, nonce: str = "") -> str:
    """Build a deterministic ~``target_tokens`` prompt (~4 chars/token heuristic)."""
    chars = max(32, int(target_tokens) * 4)
    text = (_PROMPT_SEED * ((chars // len(_PROMPT_SEED)) + 1))[:chars]
    text = text.rsplit(" ", 1)[0] if " " in text else text
    if nonce:
        short_nonce = hashlib.sha256(str(nonce).encode("utf-8")).hexdigest()[:8]
        prefix = f"Req {short_nonce}: "
        keep = max(16, chars - len(prefix))
        body = text[:keep].rsplit(" ", 1)[0] if " " in text[:keep] else text[:keep]
        return f"{prefix}{body}"
    return text


def resolve_model_paths(
    models: Sequence[Path | str] | None = None,
    models_dir: Path | str | None = None,
) -> list[Path]:
    """Collect GGUF model paths from explicit ``--model`` args and/or ``--models-dir``."""
    collected: list[Path] = []
    seen: set[str] = set()

    def _add(path: Path) -> None:
        key = str(path.resolve()) if path.exists() else str(path)
        if key not in seen:
            seen.add(key)
            collected.append(path)

    for item in models or ():
        if str(item).strip():
            _add(Path(item))

    if models_dir is not None and str(models_dir).strip():
        mdir = Path(models_dir)
        if not mdir.is_dir():
            raise LlamaCppBenchError(f"Models directory not found: {mdir}")
        found = sorted(p for p in mdir.rglob("*.gguf") if p.is_file())
        if not found:
            raise LlamaCppBenchError(f"No *.gguf files found under: {mdir}")
        for cand in found:
            _add(cand)

    return collected


def summarize_gguf_model(
    model_path: Path | str,
    gguf: _launcher.GgufMetadata | None = None,
    *,
    inspect_file: bool = True,
) -> dict[str, Any]:
    """Summarize GGUF model metadata cleanly for JSON reports and dry-run display."""
    path = Path(model_path)
    meta = gguf
    if meta is None and inspect_file:
        meta = _launcher.inspect_gguf_metadata(path)
    file_size = meta.file_size_bytes if meta is not None else (path.stat().st_size if path.is_file() else 0)
    if meta is None:
        kind = "Unknown"
    elif meta.is_moe:
        kind = "MoE"
    else:
        kind = "Dense"
    return {
        "path": str(path),
        "name": path.name,
        "label": path.stem,
        "exists": path.is_file(),
        "architecture": meta.architecture if meta is not None else None,
        "block_count": meta.block_count if meta is not None else None,
        "expert_count": meta.expert_count if meta is not None else None,
        "expert_used_count": meta.expert_used_count if meta is not None else None,
        "context_length": meta.context_length if meta is not None else None,
        "file_size_bytes": int(file_size),
        "file_size_mib": round(file_size / (1024.0 * 1024.0), 2) if file_size > 0 else 0.0,
        "is_moe": bool(meta.is_moe) if meta is not None else False,
        "model_kind": kind,
    }


def resolve_devices(
    *,
    uri: str | None = None,
    driver_dir: str | Path | None = None,
    build_dir: Path | None = None,
    probe_hw: bool = True,
    env: Mapping[str, str] | None = None,
) -> list[_launcher.NpuDeviceInfo]:
    """Resolve target LiteNPU devices.

    When ``probe_hw=False`` (for example under ``--dry-run``), parses URIs
    purely offline without loading ``liblitenpu.so`` or opening NPU devices.
    """
    env_map = os.environ if env is None else env
    if probe_hw:
        devices = _launcher.discover_npu_devices(
            uri=uri,
            driver_dir=driver_dir,
            build_dir=build_dir,
            env=env_map,
        )
        if devices:
            return devices
        return [
            _launcher.NpuDeviceInfo(
                uri="npu://",
                ggml_device_name="LiteNPU0",
                moe_buft_name="LiteNPU0_MoE",
            )
        ]

    explicit_spec = (
        uri
        if (uri is not None and str(uri).strip())
        else (
            str(env_map.get("LITENPU_HW_URI", "") or "").strip()
            or str(env_map.get("LITENPU_DEVICE_URI", "") or "").strip()
            or None
        )
    )
    if explicit_spec is not None:
        uris = _launcher.parse_uri_list(explicit_spec)
        return [
            _launcher.NpuDeviceInfo(
                uri=dev_uri,
                ggml_device_name=f"LiteNPU{idx}",
                moe_buft_name=f"LiteNPU{idx}_MoE",
            )
            for idx, dev_uri in enumerate(uris)
        ]
    return [
        _launcher.NpuDeviceInfo(
            uri="npu://",
            ggml_device_name="LiteNPU0",
            moe_buft_name="LiteNPU0_MoE",
        )
    ]


# --------------------------------------------------------------------------- #
# Live NPU Telemetry Monitor & Delta Computation                              #
# --------------------------------------------------------------------------- #


def _resolve_npu_hz_override(
    cli_npu_hz: float | None,
    env: Mapping[str, str] | None = None,
) -> float | None:
    if cli_npu_hz is not None and cli_npu_hz > 0:
        return float(cli_npu_hz)
    env_map = os.environ if env is None else env
    raw = str(env_map.get("LITENPU_NPU_HZ", "") or "").strip()
    if raw:
        try:
            val = float(raw)
            if val > 0:
                return val
        except ValueError:
            return None
    return None


def compute_telemetry_delta(
    start_snaps: Mapping[str, dict[str, Any]],
    end_snaps: Mapping[str, dict[str, Any]],
    peak_used_by_uri: Mapping[str, int] | None = None,
    *,
    elapsed_s: float = 0.0,
    npu_hz_by_uri: Mapping[str, float | None] | None = None,
) -> dict[str, Any]:
    """Compute pure delta telemetry across one or more NPU device snapshots."""
    uris = sorted(set(start_snaps.keys()) & set(end_snaps.keys()))
    per_device: dict[str, dict[str, Any]] = {}

    total_mem_bytes = 0
    total_peak_bytes = 0
    total_after_bytes = 0
    total_h2c_bytes = 0
    total_c2h_bytes = 0
    total_completed_jobs = 0
    total_failed_jobs = 0
    total_busy_cycles = 0
    total_stall_cycles = 0
    duty_samples: list[float] = []
    flat_cores: dict[str, dict[str, Any]] = {}

    for uri in uris:
        s0 = start_snaps[uri]
        s1 = end_snaps[uri]
        mem_total = int(s1.get("mem_total_bytes") or s0.get("mem_total_bytes") or 0)
        mem_after = int(s1.get("mem_used_bytes") or 0)
        peak_raw = (peak_used_by_uri or {}).get(uri, 0)
        mem_peak = max(int(peak_raw), int(s0.get("mem_used_bytes") or 0), mem_after)

        h2c_delta = max(0, int(s1.get("h2c_bytes") or 0) - int(s0.get("h2c_bytes") or 0))
        c2h_delta = max(0, int(s1.get("c2h_bytes") or 0) - int(s0.get("c2h_bytes") or 0))
        comp_delta = max(
            0, int(s1.get("completed_jobs") or 0) - int(s0.get("completed_jobs") or 0)
        )
        fail_delta = max(
            0, int(s1.get("failed_jobs") or 0) - int(s0.get("failed_jobs") or 0)
        )

        c0_list = s0.get("cores") or []
        c1_list = s1.get("cores") or []
        n_cores = max(len(c0_list), len(c1_list), int(s1.get("num_cores") or 0))
        hz = (npu_hz_by_uri or {}).get(uri)

        dt_ns = int(s1.get("timestamp_ns") or 0) - int(s0.get("timestamp_ns") or 0)
        dt_s = (dt_ns / 1e9) if dt_ns > 0 else float(elapsed_s)

        dev_cores: list[dict[str, Any]] = []
        dev_busy = 0
        dev_stall = 0
        dev_duties: list[float] = []
        for idx in range(n_cores):
            before_c = c0_list[idx] if idx < len(c0_list) else {}
            after_c = c1_list[idx] if idx < len(c1_list) else {}
            busy = max(0, int(after_c.get("busy_cycles") or 0) - int(before_c.get("busy_cycles") or 0))
            stall = max(0, int(after_c.get("stall_cycles") or 0) - int(before_c.get("stall_cycles") or 0))
            c_jobs = max(
                0,
                int(after_c.get("completed_jobs") or 0) - int(before_c.get("completed_jobs") or 0),
            )
            stall_ratio = (stall / busy) if busy > 0 else 0.0
            duty_cycle = (
                (busy / (dt_s * hz))
                if (hz is not None and hz > 0 and dt_s > 0)
                else None
            )
            if duty_cycle is not None:
                dev_duties.append(duty_cycle)
                duty_samples.append(duty_cycle)
            dev_busy += busy
            dev_stall += stall
            core_entry: dict[str, Any] = {
                "core_id": idx,
                "busy_cycles": busy,
                "stall_cycles": stall,
                "completed_jobs": c_jobs,
                "stall_ratio": round(stall_ratio, 6),
                "duty_cycle": round(duty_cycle, 6) if duty_cycle is not None else None,
            }
            dev_cores.append(core_entry)
            if len(uris) == 1:
                flat_cores[f"core{idx}"] = core_entry

        dev_entry = {
            "uri": uri,
            "mem_total_mib": round(mem_total / (1024.0 * 1024.0), 2),
            "peak_vram_mib": round(mem_peak / (1024.0 * 1024.0), 2),
            "peak_vram_pct": round((100.0 * mem_peak / mem_total) if mem_total > 0 else 0.0, 2),
            "mem_after_mib": round(mem_after / (1024.0 * 1024.0), 2),
            "h2c_mb": round(h2c_delta / (1024.0 * 1024.0), 3),
            "c2h_mb": round(c2h_delta / (1024.0 * 1024.0), 3),
            "completed_jobs": comp_delta,
            "failed_jobs": fail_delta,
            "total_busy_cycles": dev_busy,
            "total_stall_cycles": dev_stall,
            "stall_ratio": round((dev_stall / dev_busy) if dev_busy > 0 else 0.0, 6),
            "npu_duty_cycle": round(statistics.mean(dev_duties), 6) if dev_duties else None,
            "npu_hz": hz,
            "cores": dev_cores,
        }
        per_device[uri] = dev_entry

        total_mem_bytes += mem_total
        total_peak_bytes += mem_peak
        total_after_bytes += mem_after
        total_h2c_bytes += h2c_delta
        total_c2h_bytes += c2h_delta
        total_completed_jobs += comp_delta
        total_failed_jobs += fail_delta
        total_busy_cycles += dev_busy
        total_stall_cycles += dev_stall

    agg_stall_ratio = (total_stall_cycles / total_busy_cycles) if total_busy_cycles > 0 else 0.0
    agg_duty = statistics.mean(duty_samples) if duty_samples else None

    result: dict[str, Any] = {
        "available": bool(uris),
        "mem_total_mib": round(total_mem_bytes / (1024.0 * 1024.0), 2),
        "peak_vram_mib": round(total_peak_bytes / (1024.0 * 1024.0), 2),
        "peak_vram_pct": round(
            (100.0 * total_peak_bytes / total_mem_bytes) if total_mem_bytes > 0 else 0.0, 2
        ),
        "mem_after_mib": round(total_after_bytes / (1024.0 * 1024.0), 2),
        "h2c_mb": round(total_h2c_bytes / (1024.0 * 1024.0), 3),
        "c2h_mb": round(total_c2h_bytes / (1024.0 * 1024.0), 3),
        "completed_jobs": total_completed_jobs,
        "failed_jobs": total_failed_jobs,
        "total_busy_cycles": total_busy_cycles,
        "total_stall_cycles": total_stall_cycles,
        "stall_ratio": round(agg_stall_ratio, 6),
        "stall_ratio_pct": round(agg_stall_ratio * 100.0, 2),
        "npu_duty_cycle": round(agg_duty, 6) if agg_duty is not None else None,
        "npu_duty_cycle_pct": round(agg_duty * 100.0, 2) if agg_duty is not None else None,
        "devices": per_device,
    }
    if flat_cores:
        result["cores"] = flat_cores
    return result


class NpuTelemetryMonitor:
    """Live NPU monitor wrapper reusing ``software/llamacpp/launcher.py`` ctypes ABI."""

    def __init__(
        self,
        devices: Sequence[_launcher.NpuDeviceInfo],
        *,
        driver_so: Path | None = None,
        npu_hz: float | None = None,
        env: Mapping[str, str] | None = None,
    ) -> None:
        self._devices = [d for d in devices if d.uri.startswith("npu://")]
        self._driver_so = driver_so
        self._npu_hz_override = _resolve_npu_hz_override(npu_hz, env=env)
        self._lib: ctypes.CDLL | None = None
        self._handles: dict[str, ctypes.c_void_p] = {}
        self._npu_hz_by_uri: dict[str, float | None] = {}
        self._has_hw_info_fn = False

    @property
    def active(self) -> bool:
        return bool(self._handles)

    def open(self) -> None:
        if not self._devices or self._driver_so is None:
            return
        lib = _launcher._load_monitor_library(self._driver_so)
        if lib is None:
            return
        self._lib = lib
        if hasattr(lib, "litenpu_monitor_get_hw_info"):
            try:
                lib.litenpu_monitor_get_hw_info.argtypes = [
                    ctypes.c_void_p,
                    ctypes.POINTER(LitenpuHwInfo),
                ]
                lib.litenpu_monitor_get_hw_info.restype = ctypes.c_int
                self._has_hw_info_fn = True
            except AttributeError:
                self._has_hw_info_fn = False

        for dev in self._devices:
            handle = ctypes.c_void_p()
            rc = lib.litenpu_monitor_open(dev.uri.encode("utf-8"), ctypes.byref(handle))
            if rc != 0 or not handle.value:
                continue
            self._handles[dev.uri] = handle
            hz = self._npu_hz_override
            if hz is None and self._has_hw_info_fn:
                hw_info = LitenpuHwInfo()
                if lib.litenpu_monitor_get_hw_info(handle, ctypes.byref(hw_info)) == 0:
                    if (hw_info.info_flags & LITENPU_HW_INFO_FLAG_CLOCKS_VALID) and hw_info.npu_clk_hz > 0:
                        hz = float(hw_info.npu_clk_hz)
            self._npu_hz_by_uri[dev.uri] = hz

    def close(self) -> None:
        if self._lib is not None:
            for handle in self._handles.values():
                try:
                    self._lib.litenpu_monitor_close(handle)
                except Exception:  # noqa: BLE001 - best-effort cleanup
                    pass
        self._handles.clear()

    def snapshot_all(self) -> dict[str, dict[str, Any]]:
        if self._lib is None or not self._handles:
            return {}
        out: dict[str, dict[str, Any]] = {}
        for uri, handle in self._handles.items():
            snap = _launcher.LitenpuMonitorSnapshot()
            if self._lib.litenpu_monitor_query(handle, ctypes.byref(snap)) != 0:
                continue
            n_cores = min(int(snap.num_cores), _launcher.LITENPU_MONITOR_MAX_CORES)
            cores: list[dict[str, Any]] = []
            for idx in range(n_cores):
                c = snap.cores[idx]
                cores.append(
                    {
                        "core_id": idx,
                        "busy_cycles": int(c.busy_cycles),
                        "stall_cycles": int(c.stall_cycles),
                        "completed_jobs": int(c.completed_jobs),
                        "watchdog_resets": int(c.watchdog_resets),
                    }
                )
            out[uri] = {
                "timestamp_ns": int(snap.timestamp_ns),
                "num_cores": n_cores,
                "mem_total_bytes": int(snap.mem_total_bytes),
                "mem_free_bytes": int(snap.mem_free_bytes),
                "mem_used_bytes": int(snap.mem_used_bytes),
                "h2c_bytes": int(snap.h2c_bytes),
                "c2h_bytes": int(snap.c2h_bytes),
                "submitted_jobs": int(snap.submitted_jobs),
                "completed_jobs": int(snap.completed_jobs),
                "failed_jobs": int(snap.failed_jobs),
                "active_jobs": int(snap.active_jobs),
                "peak_qdepth": int(snap.peak_qdepth),
                "watchdog_resets": int(snap.watchdog_resets),
                "cores": cores,
            }
        return out

    @contextmanager
    def capture(self, *, poll_interval_s: float = 0.25) -> Iterator[dict[str, Any]]:
        """Capture start/end snapshots + peak VRAM polling around a timed block."""
        result_box: dict[str, Any] = {}
        if not self.active:
            result_box.update(compute_telemetry_delta({}, {}))
            yield result_box
            return

        start_snaps = self.snapshot_all()
        peak_used: dict[str, int] = {
            uri: int(snap.get("mem_used_bytes") or 0)
            for uri, snap in start_snaps.items()
        }
        stop_ev = threading.Event()
        lock = threading.Lock()

        def _poll_loop() -> None:
            while not stop_ev.wait(poll_interval_s):
                snaps = self.snapshot_all()
                with lock:
                    for uri, snap in snaps.items():
                        used = int(snap.get("mem_used_bytes") or 0)
                        if used > peak_used.get(uri, 0):
                            peak_used[uri] = used

        poller = threading.Thread(target=_poll_loop, daemon=True)
        t0 = time.perf_counter()
        poller.start()
        try:
            yield result_box
        finally:
            stop_ev.set()
            poller.join(timeout=2.0)
            elapsed_s = max(time.perf_counter() - t0, 1e-9)
            end_snaps = self.snapshot_all()
            with lock:
                for uri, snap in end_snaps.items():
                    used = int(snap.get("mem_used_bytes") or 0)
                    if used > peak_used.get(uri, 0):
                        peak_used[uri] = used
                peak_snapshot = dict(peak_used)
            result_box.update(
                compute_telemetry_delta(
                    start_snaps,
                    end_snaps,
                    peak_snapshot,
                    elapsed_s=elapsed_s,
                    npu_hz_by_uri=self._npu_hz_by_uri,
                )
            )

    def __enter__(self) -> NpuTelemetryMonitor:
        self.open()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


# --------------------------------------------------------------------------- #
# Command & Regime Builders (Reusing `software/llamacpp/launcher.py`)         #
# --------------------------------------------------------------------------- #


def resolve_regimes_for_model(
    gguf: _launcher.GgufMetadata | None,
    cfg: BenchConfig,
) -> list[dict[str, Any]]:
    """Resolve the list of ``llama-bench`` regimes to run for a single GGUF model."""
    if cfg.moe_mode not in MOE_MODES:
        raise LlamaCppBenchError(
            f"Unsupported --moe-mode {cfg.moe_mode!r}; expected one of {MOE_MODES}"
        )
    regimes: list[dict[str, Any]] = []
    if cfg.include_cpu_baseline:
        regimes.append(
            {
                "regime": "cpu_baseline",
                "moe_mode": "none",
                "moe_sched_mode": None,
                "ngl": 0,
                "is_cpu_baseline": True,
                "note": None,
            }
        )

    is_moe = bool(gguf is not None and gguf.is_moe)
    is_known_dense = bool(gguf is not None and not gguf.is_moe)

    if cfg.moe_mode == "ablation":
        if is_known_dense:
            regimes.append(
                {
                    "regime": "npu",
                    "moe_mode": "none",
                    "moe_sched_mode": None,
                    "ngl": cfg.ngl,
                    "is_cpu_baseline": False,
                    "note": "Dense model detected; running standard NPU offload instead of MoE ablation.",
                }
            )
        else:
            regimes.extend(
                [
                    {
                        "regime": "cpu_moe",
                        "moe_mode": "cpu-moe",
                        "moe_sched_mode": None,
                        "ngl": cfg.ngl,
                        "is_cpu_baseline": False,
                        "note": None,
                    },
                    {
                        "regime": "cache_additive",
                        "moe_mode": "cache",
                        "moe_sched_mode": "additive",
                        "ngl": cfg.ngl,
                        "is_cpu_baseline": False,
                        "note": None,
                    },
                    {
                        "regime": "cache_npu_first",
                        "moe_mode": "cache",
                        "moe_sched_mode": "npu_first",
                        "ngl": cfg.ngl,
                        "is_cpu_baseline": False,
                        "note": None,
                    },
                ]
            )
    elif cfg.moe_mode == "auto":
        if is_moe:
            sched = cfg.moe_sched_mode or "auto"
            label = f"cache_{sched}" if cfg.moe_sched_mode else "moe_cache"
            regimes.append(
                {
                    "regime": label,
                    "moe_mode": "cache",
                    "moe_sched_mode": sched,
                    "ngl": cfg.ngl,
                    "is_cpu_baseline": False,
                    "note": None,
                }
            )
        else:
            regimes.append(
                {
                    "regime": "npu",
                    "moe_mode": "none",
                    "moe_sched_mode": None,
                    "ngl": cfg.ngl,
                    "is_cpu_baseline": False,
                    "note": None,
                }
            )
    elif cfg.moe_mode == "cache":
        sched = cfg.moe_sched_mode or "auto"
        label = f"cache_{sched}" if cfg.moe_sched_mode else "moe_cache"
        regimes.append(
            {
                "regime": label,
                "moe_mode": "cache",
                "moe_sched_mode": sched,
                "ngl": cfg.ngl,
                "is_cpu_baseline": False,
                "note": None,
            }
        )
    elif cfg.moe_mode == "cpu-moe":
        regimes.append(
            {
                "regime": "cpu_moe",
                "moe_mode": "cpu-moe",
                "moe_sched_mode": None,
                "ngl": cfg.ngl,
                "is_cpu_baseline": False,
                "note": None,
            }
        )
    else:  # "none"
        regimes.append(
            {
                "regime": "npu",
                "moe_mode": "none",
                "moe_sched_mode": None,
                "ngl": cfg.ngl,
                "is_cpu_baseline": False,
                "note": None,
            }
        )

    return regimes


def build_llama_bench_plan(
    model_path: str | Path,
    cfg: BenchConfig,
    *,
    regime_spec: Mapping[str, Any] | None = None,
    devices: Sequence[_launcher.NpuDeviceInfo] | None = None,
    gguf: _launcher.GgufMetadata | None = None,
    inspect_gguf: bool = True,
    probe_hw: bool = True,
    build_dir: Path | None = None,
    base_env: Mapping[str, str] | None = None,
) -> LlamaBenchRunPlan:
    """Build a ``llama-bench`` invocation plan reusing ``software/llamacpp/launcher.py``."""
    env_map = dict(os.environ if base_env is None else base_env)
    mpath = Path(model_path)
    resolved_devices = (
        list(devices)
        if devices is not None
        else resolve_devices(
            uri=cfg.uri,
            driver_dir=cfg.driver_dir,
            build_dir=build_dir,
            probe_hw=probe_hw,
            env=env_map,
        )
    )
    resolved_gguf = gguf
    if resolved_gguf is None and inspect_gguf:
        resolved_gguf = _launcher.inspect_gguf_metadata(mpath)

    spec = dict(regime_spec) if regime_spec is not None else resolve_regimes_for_model(resolved_gguf, cfg)[0]
    is_cpu = bool(spec.get("is_cpu_baseline", False))
    regime_name = str(spec.get("regime", "npu"))
    req_moe_mode = "none" if is_cpu else str(spec.get("moe_mode", "auto"))
    req_sched_mode = None if is_cpu else spec.get("moe_sched_mode")
    req_ngl = 0 if is_cpu else spec.get("ngl", cfg.ngl)

    # Delegate artifact discovery, VRAM-weighted tensor split, layer partitioning,
    # and environment assembly to software/llamacpp/launcher.py.
    base_plan = _launcher.build_launch_plan(
        binary_name="llama-bench",
        model_path=mpath,
        devices=resolved_devices,
        gguf=resolved_gguf,
        inspect_gguf=False,
        ngl=req_ngl,
        fit="on" if (cfg.fit_target is not None and not is_cpu) else "off",
        kv_offload=cfg.kv_offload,
        threads=cfg.threads,
        moe_mode=req_moe_mode,
        moe_sched_mode=req_sched_mode,
        moe_npu_cap=None if is_cpu else cfg.moe_npu_cap,
        moe_vram_budget_mb=None if is_cpu else cfg.moe_vram_budget_mb,
        moe_bg_promote=None if is_cpu else cfg.moe_bg_promote,
        moe_promote_interval=None if is_cpu else cfg.moe_promote_interval,
        moe_cpu_threads=None if is_cpu else cfg.moe_cpu_threads,
        moe_stats=(not is_cpu and req_moe_mode == "cache"),
        offload_lm_head=(not is_cpu and cfg.offload_lm_head),
        multi_npu="off" if is_cpu else cfg.multi_npu,
        tensor_split=None if is_cpu else cfg.tensor_split,
        num_layers=cfg.num_layers,
        llama_cpp_dir=cfg.llama_cpp_dir,
        plugin_dir=cfg.plugin_dir,
        driver_dir=cfg.driver_dir,
        build_dir=build_dir,
        base_env=env_map,
    )

    notes = list(base_plan.notes)
    if spec.get("note"):
        notes.append(str(spec["note"]))

    # Assemble llama-bench-specific CLI syntax:
    #   * -nkvo <0|1> (requires explicit 0/1 argument)
    #   * -o json
    #   * -fitt <MiB> (--fit-target)
    #   * -ts <w0/w1/...> (slash-separated for llama-bench; comma starts a second sweep)
    #   * -ot <rule0;rule1;...> (semicolon-separated within one test config)
    #   * -ncmoe <block_count> (for cpu-moe)
    argv: list[str] = [
        str(base_plan.binary),
        "-m",
        str(mpath),
        "-p",
        str(int(cfg.prompt_tokens)),
        "-n",
        str(int(cfg.gen_tokens)),
        "-r",
        str(int(cfg.repetitions)),
        "-nkvo",
        "0" if cfg.kv_offload else "1",
        "-o",
        "json",
    ]
    if cfg.threads is not None:
        argv.extend(["-t", str(int(cfg.threads))])

    if is_cpu:
        argv.extend(["-ngl", "0"])
    else:
        if req_ngl is not None:
            argv.extend(["-ngl", str(req_ngl)])
        elif cfg.fit_target is None:
            argv.extend(["-ngl", "99"])
        if cfg.fit_target is not None:
            argv.extend(["-fitt", str(int(cfg.fit_target))])

    ts_bench: str | None = None
    if not is_cpu and base_plan.effective_multi_npu == "layer" and len(base_plan.devices) > 1:
        ts_bench = (base_plan.tensor_split or "").replace(",", "/")
        argv.extend(["-sm", "layer", "-ts", ts_bench])

    if not is_cpu and base_plan.effective_moe_mode == "cache":
        if base_plan.layer_partitions:
            ot_rules = [
                rf"blk\.({_launcher.build_int_range_regex(lo, hi)})\.ffn_.*_exps={base_plan.devices[dev_idx].moe_buft_name}"
                for dev_idx, lo, hi in base_plan.layer_partitions
            ]
            argv.extend(["-ot", ";".join(ot_rules)])
        else:
            argv.extend(["-ot", f"exps={base_plan.devices[0].moe_buft_name}"])
    elif not is_cpu and base_plan.effective_moe_mode == "cpu-moe":
        block_count = (
            cfg.num_layers
            if cfg.num_layers is not None
            else (resolved_gguf.block_count if resolved_gguf is not None and resolved_gguf.block_count else 999)
        )
        argv.extend(["-ncmoe", str(int(block_count))])

    argv.extend(str(a) for a in cfg.extra_bench_args)

    return LlamaBenchRunPlan(
        regime=regime_name,
        model_path=mpath,
        binary=base_plan.binary,
        binary_found=base_plan.binary_found,
        argv=argv,
        env_overrides=dict(base_plan.env_overrides),
        env=dict(base_plan.env),
        devices=list(base_plan.devices),
        artifacts=base_plan.artifacts,
        gguf=resolved_gguf,
        effective_moe_mode=base_plan.effective_moe_mode,
        effective_multi_npu=base_plan.effective_multi_npu,
        is_cpu_baseline=is_cpu,
        tensor_split=ts_bench,
        layer_partitions=list(base_plan.layer_partitions),
        notes=notes,
    )


def build_serve_command(
    model_path: str | Path,
    cfg: BenchConfig,
    *,
    port: int,
    parallel: int = 1,
    devices: Sequence[_launcher.NpuDeviceInfo] | None = None,
    gguf: _launcher.GgufMetadata | None = None,
    inspect_gguf: bool = True,
    probe_hw: bool = True,
    build_dir: Path | None = None,
    base_env: Mapping[str, str] | None = None,
) -> tuple[list[str], _launcher.LaunchPlan]:
    """Build the managed ``software/llamacpp/serve.py`` command + underlying ``LaunchPlan``."""
    env_map = dict(os.environ if base_env is None else base_env)
    mpath = Path(model_path)
    resolved_devices = (
        list(devices)
        if devices is not None
        else resolve_devices(
            uri=cfg.uri,
            driver_dir=cfg.driver_dir,
            build_dir=build_dir,
            probe_hw=probe_hw,
            env=env_map,
        )
    )
    resolved_gguf = gguf
    if resolved_gguf is None and inspect_gguf:
        resolved_gguf = _launcher.inspect_gguf_metadata(mpath)

    # For managed serve.py, map 'ablation' to 'auto' (which selects 'cache' for MoE).
    serve_moe_mode = "auto" if cfg.moe_mode == "ablation" else cfg.moe_mode
    effective_parallel = max(1, int(parallel))
    per_slot_tokens = max(
        int(cfg.reference_prompt_tokens) + int(cfg.reference_max_tokens) + 128,
        int(cfg.concurrency_prompt_tokens) + int(cfg.concurrency_max_tokens) + 128,
        256,
    )
    min_ctx_needed = effective_parallel * per_slot_tokens
    effective_ctx = max(int(cfg.ctx_size), min_ctx_needed)
    fit_flag = "on" if cfg.fit_target is not None else "off"
    want_moe_stats = serve_moe_mode == "cache" or (
        serve_moe_mode == "auto" and resolved_gguf is not None and resolved_gguf.is_moe
    )

    serve_script = _launcher.get_repo_root() / "software" / "llamacpp" / "serve.py"
    cmd: list[str] = [
        sys.executable,
        str(serve_script),
        "-m",
        str(mpath),
        "--host",
        "127.0.0.1",
        "--port",
        str(int(port)),
        "-np",
        str(effective_parallel),
        "-c",
        str(effective_ctx),
        "--fit",
        fit_flag,
        "--moe-mode",
        serve_moe_mode,
        "--multi-npu",
        str(cfg.multi_npu),
    ]
    uri_str = ",".join(d.uri for d in resolved_devices)
    if uri_str:
        cmd.extend(["--uri", uri_str])
    if cfg.threads is not None:
        cmd.extend(["-t", str(int(cfg.threads))])
    if cfg.ngl is not None:
        cmd.extend(["-ngl", str(cfg.ngl)])
    if cfg.kv_offload:
        cmd.append("--kv-offload")
    if cfg.moe_sched_mode:
        cmd.extend(["--moe-sched-mode", str(cfg.moe_sched_mode)])
    if cfg.moe_npu_cap is not None:
        cmd.extend(["--moe-npu-cap", str(int(cfg.moe_npu_cap))])
    if cfg.moe_vram_budget_mb is not None:
        cmd.extend(["--moe-vram-budget-mb", str(int(cfg.moe_vram_budget_mb))])
    if cfg.moe_bg_promote is not None:
        cmd.extend(["--moe-bg-promote", str(cfg.moe_bg_promote)])
    if cfg.moe_promote_interval is not None:
        cmd.extend(["--moe-promote-interval", str(int(cfg.moe_promote_interval))])
    if cfg.moe_cpu_threads is not None:
        cmd.extend(["--moe-cpu-threads", str(int(cfg.moe_cpu_threads))])
    if want_moe_stats:
        cmd.append("--moe-stats")
    if cfg.offload_lm_head:
        cmd.append("--offload-lm-head")
    if cfg.tensor_split:
        cmd.extend(["--tensor-split", str(cfg.tensor_split)])
    if cfg.num_layers is not None:
        cmd.extend(["--num-layers", str(int(cfg.num_layers))])
    if cfg.llama_cpp_dir is not None:
        cmd.extend(["--llama-cpp-dir", str(cfg.llama_cpp_dir)])
    if cfg.plugin_dir is not None:
        cmd.extend(["--plugin-dir", str(cfg.plugin_dir)])
    if cfg.driver_dir is not None:
        cmd.extend(["--driver-dir", str(cfg.driver_dir)])
    if cfg.api_key:
        cmd.extend(["--api-key", str(cfg.api_key)])

    passthrough: list[str] = ["--no-cache-prompt"]
    if cfg.fit_target is not None:
        passthrough.extend(["--fit-target", str(int(cfg.fit_target))])
    passthrough.extend(str(a) for a in cfg.extra_server_args)
    cmd.append("--")
    cmd.extend(passthrough)

    launch_plan = _launcher.build_launch_plan(
        binary_name="llama-server",
        model_path=mpath,
        devices=resolved_devices,
        gguf=resolved_gguf,
        inspect_gguf=False,
        ngl=cfg.ngl,
        fit=fit_flag,
        kv_offload=cfg.kv_offload,
        ctx_size=effective_ctx,
        threads=cfg.threads,
        moe_mode=serve_moe_mode,
        moe_sched_mode=cfg.moe_sched_mode,
        moe_npu_cap=cfg.moe_npu_cap,
        moe_vram_budget_mb=cfg.moe_vram_budget_mb,
        moe_bg_promote=cfg.moe_bg_promote,
        moe_promote_interval=cfg.moe_promote_interval,
        moe_cpu_threads=cfg.moe_cpu_threads,
        moe_stats=want_moe_stats,
        offload_lm_head=cfg.offload_lm_head,
        multi_npu=cfg.multi_npu,
        tensor_split=cfg.tensor_split,
        num_layers=cfg.num_layers,
        llama_cpp_dir=cfg.llama_cpp_dir,
        plugin_dir=cfg.plugin_dir,
        driver_dir=cfg.driver_dir,
        tool_args=[
            "--host",
            "127.0.0.1",
            "--port",
            str(int(port)),
            "-np",
            str(effective_parallel),
            *(["--api-key", str(cfg.api_key)] if cfg.api_key else []),
        ],
        extra_args=passthrough,
        build_dir=build_dir,
        base_env=env_map,
    )
    return cmd, launch_plan


def build_model_plans(
    model_paths: Sequence[Path | str],
    cfg: BenchConfig,
    *,
    suites: Sequence[str] = DEFAULT_SUITES,
    devices: Sequence[_launcher.NpuDeviceInfo] | None = None,
    probe_hw: bool = True,
    build_dir: Path | None = None,
    base_env: Mapping[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Assemble full dry-run/execution plans for all models and selected suites."""
    selected = parse_suites(suites)
    env_map = dict(os.environ if base_env is None else base_env)
    resolved_devices = (
        list(devices)
        if devices is not None
        else resolve_devices(
            uri=cfg.uri,
            driver_dir=cfg.driver_dir,
            build_dir=build_dir,
            probe_hw=probe_hw,
            env=env_map,
        )
    )
    need_server = ("reference" in selected) or ("concurrency" in selected)
    max_conc = max(cfg.concurrency_levels) if ("concurrency" in selected and cfg.concurrency_levels) else 1

    model_plans: list[dict[str, Any]] = []
    for raw_path in model_paths:
        mpath = Path(raw_path)
        gguf = _launcher.inspect_gguf_metadata(mpath)
        summary = summarize_gguf_model(mpath, gguf=gguf, inspect_file=False)
        bench_plans: list[LlamaBenchRunPlan] = []
        if "llama_bench" in selected:
            for spec in resolve_regimes_for_model(gguf, cfg):
                bench_plans.append(
                    build_llama_bench_plan(
                        mpath,
                        cfg,
                        regime_spec=spec,
                        devices=resolved_devices,
                        gguf=gguf,
                        inspect_gguf=False,
                        probe_hw=False,
                        build_dir=build_dir,
                        base_env=env_map,
                    )
                )
        serve_cmd: list[str] | None = None
        serve_plan: _launcher.LaunchPlan | None = None
        if need_server:
            serve_cmd, serve_plan = build_serve_command(
                mpath,
                cfg,
                port=8000,
                parallel=max_conc,
                devices=resolved_devices,
                gguf=gguf,
                inspect_gguf=False,
                probe_hw=False,
                build_dir=build_dir,
                base_env=env_map,
            )
        model_plans.append(
            {
                "model": summary,
                "gguf": gguf,
                "devices": resolved_devices,
                "suites": selected,
                "llama_bench_plans": bench_plans,
                "serve_cmd": serve_cmd,
                "serve_plan": serve_plan,
            }
        )
    return model_plans


def format_dry_run_plan(model_plans: Sequence[Mapping[str, Any]]) -> str:
    """Format a human-readable ``--dry-run`` preview of models, metadata, and commands."""
    lines = ["[LiteNPU llama.cpp Benchmark Dry-Run Plan]"]
    if not model_plans:
        lines.append("  (no models planned)")
        return "\n".join(lines)

    first_devs: list[_launcher.NpuDeviceInfo] = list(model_plans[0].get("devices") or [])
    suites = list(model_plans[0].get("suites") or [])
    lines.append(f"  suites  : {', '.join(suites)}")
    lines.append("  devices :")
    for dev in first_devs:
        vram = (
            f"{dev.mem_total_bytes / (1024.0 * 1024.0):.1f} MiB"
            if dev.mem_total_bytes > 0
            else "dynamic (queried at runtime)"
        )
        lines.append(f"    - {dev.ggml_device_name} ({dev.uri}) vram={vram}")

    for idx, entry in enumerate(model_plans, 1):
        m = entry["model"]
        lines.append("")
        lines.append(f"=== Model {idx}: {m['name']} ===")
        kind_detail = m["model_kind"]
        if m.get("is_moe"):
            kind_detail += f" ({m.get('expert_count')} experts, top-{m.get('expert_used_count')})"
        lines.append(
            f"  path   : {m['path']}"
            + ("" if m.get("exists") else " (not found on disk)")
        )
        lines.append(
            f"  gguf   : type={kind_detail}, arch={m.get('architecture') or 'unknown'}, "
            f"layers={m.get('block_count') if m.get('block_count') is not None else 'unknown'}, "
            f"ctx={m.get('context_length') if m.get('context_length') is not None else 'unknown'}, "
            f"size={m.get('file_size_mib', 0.0):.1f} MiB"
        )
        bench_plans: list[LlamaBenchRunPlan] = list(entry.get("llama_bench_plans") or [])
        if bench_plans:
            lines.append("  [llama_bench]")
            for bp in bench_plans:
                env_str = " ".join(
                    f"{k}={shlex.quote(v)}" for k, v in bp.env_overrides.items()
                )
                cmd_str = " ".join(shlex.quote(tok) for tok in bp.argv)
                lines.append(
                    f"    - regime={bp.regime} (moe={bp.effective_moe_mode}, multi_npu={bp.effective_multi_npu}"
                    + (f", ts={bp.tensor_split}" if bp.tensor_split else "")
                    + ")"
                )
                lines.append(f"      {env_str} {cmd_str}")
                for note in bp.notes:
                    lines.append(f"      note: {note}")
        serve_cmd = entry.get("serve_cmd")
        if serve_cmd:
            lines.append("  [serve.py -> reference / concurrency]")
            lines.append(f"    {' '.join(shlex.quote(tok) for tok in serve_cmd)}")
            sp = entry.get("serve_plan")
            if sp is not None:
                lines.append(
                    f"    underlying llama-server: {' '.join(shlex.quote(tok) for tok in sp.argv)}"
                )
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# `llama-bench` Output & `LITENPU_MOE_STATS=1` Parsers                        #
# --------------------------------------------------------------------------- #


def parse_llama_bench_json(stdout_text: str) -> list[dict[str, Any]]:
    """Parse ``llama-bench -o json`` stdout into structured row dictionaries."""
    text = str(stdout_text or "").strip()
    if not text:
        return []
    raw: Any = None
    try:
        raw = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("[")
        end = text.rfind("]")
        if start >= 0 and end > start:
            raw = json.loads(text[start : end + 1])
        else:
            raise LlamaCppBenchError(
                f"Failed to parse llama-bench JSON output: {text[:300]!r}"
            )
    if not isinstance(raw, list):
        raise LlamaCppBenchError("Expected JSON list from llama-bench -o json.")

    rows: list[dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        n_prompt = int(item.get("n_prompt") or 0)
        n_gen = int(item.get("n_gen") or 0)
        if n_prompt > 0 and n_gen == 0:
            test_kind = "pp"
        elif n_gen > 0 and n_prompt == 0:
            test_kind = "tg"
        else:
            test_kind = "pg"
        rows.append(
            {
                "test_kind": test_kind,
                "n_prompt": n_prompt,
                "n_gen": n_gen,
                "avg_ts": float(item.get("avg_ts") or 0.0),
                "stddev_ts": float(item.get("stddev_ts") or 0.0),
                "avg_ns": int(item.get("avg_ns") or 0),
                "stddev_ns": int(item.get("stddev_ns") or 0),
                "n_gpu_layers": item.get("n_gpu_layers"),
                "n_threads": item.get("n_threads"),
                "model_type": item.get("model_type"),
                "model_size": item.get("model_size"),
                "model_n_params": item.get("model_n_params"),
            }
        )
    return rows


def summarize_llama_bench_rows(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Extract headline ``pp`` and ``tg`` metrics from parsed ``llama-bench`` rows."""
    pp_row = next((r for r in rows if r.get("test_kind") == "pp"), None)
    tg_row = next((r for r in rows if r.get("test_kind") == "tg"), None)
    first = rows[0] if rows else {}
    return {
        "pp_n_prompt": int(pp_row["n_prompt"]) if pp_row else None,
        "pp_tok_s": float(pp_row["avg_ts"]) if pp_row else None,
        "pp_stddev_ts": float(pp_row["stddev_ts"]) if pp_row else None,
        "tg_n_gen": int(tg_row["n_gen"]) if tg_row else None,
        "tg_tok_s": float(tg_row["avg_ts"]) if tg_row else None,
        "tg_stddev_ts": float(tg_row["stddev_ts"]) if tg_row else None,
        "n_gpu_layers": first.get("n_gpu_layers"),
        "n_threads": first.get("n_threads"),
        "model_type": first.get("model_type"),
        "model_size_bytes": first.get("model_size"),
        "model_n_params": first.get("model_n_params"),
    }


def parse_moe_stats_stderr(stderr_text: str) -> list[dict[str, Any]]:
    """Parse ``[ggml-litenpu] ... MoE stats:`` lines emitted under ``LITENPU_MOE_STATS=1``."""
    stats: list[dict[str, Any]] = []
    for m in _MOE_STATS_RE.finditer(str(stderr_text or "")):
        v_peak = float(m.group(14))
        v_tot = float(m.group(15))
        stats.append(
            {
                "device": m.group(1),
                "slots": int(m.group(2)),
                "per_layer": int(m.group(3)),
                "pp_slots": int(m.group(4)),
                "decode_hits": int(m.group(5)),
                "decode_lookups": int(m.group(6)),
                "decode_hit_pct": float(m.group(7)),
                "npu_experts": int(m.group(8)),
                "cpu_experts": int(m.group(9)),
                "decode_pcie_weight_bytes": int(m.group(10)),
                "prefill_hits": int(m.group(11)),
                "prefill_lookups": int(m.group(12)),
                "pp_loads": int(m.group(13)),
                "vram_peak_mib": v_peak,
                "vram_total_mib": v_tot,
                "vram_peak_pct": round((100.0 * v_peak / v_tot) if v_tot > 0 else 0.0, 2),
                "failed_jobs": int(m.group(16)),
                "raw_line": m.group(0),
            }
        )
    return stats


# --------------------------------------------------------------------------- #
# OpenAI HTTP/SSE Client & Managed `serve.py` Runner                          #
# --------------------------------------------------------------------------- #


def _http_json(
    url: str,
    payload: dict[str, Any] | None = None,
    *,
    timeout: float = 60.0,
    api_key: str | None = None,
    method: str | None = None,
) -> tuple[int, Any]:
    data = None
    headers = {"Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(
        url,
        data=data,
        headers=headers,
        method=method or ("POST" if payload is not None else "GET"),
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", "replace")
            return int(resp.status), json.loads(raw) if raw else {}
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", "replace")
        try:
            body: Any = json.loads(raw) if raw else {}
        except json.JSONDecodeError:
            body = raw
        return int(exc.code), body


class LlamaServerClient:
    """Minimal pure-stdlib OpenAI HTTP/SSE client for ``llama-server``."""

    def __init__(
        self,
        base_url: str,
        *,
        timeout: float = 600.0,
        api_key: str | None = None,
    ) -> None:
        url = str(base_url).strip().rstrip("/")
        if not url.startswith(("http://", "https://")):
            raise LlamaCppBenchError(
                f"Endpoint URL must start with http:// or https://: {base_url!r}"
            )
        self.base_url = url
        self.timeout = float(timeout)
        self.api_key = api_key
        self.model_id: str | None = None

    def _root_url(self) -> str:
        return self.base_url[:-3] if self.base_url.endswith("/v1") else self.base_url

    def _v1_url(self, path: str) -> str:
        return f"{self._root_url()}/v1/{path.lstrip('/')}"

    def query_health(self, timeout: float = 10.0) -> dict[str, Any]:
        status, body = _http_json(
            f"{self._root_url()}/health",
            timeout=timeout,
            api_key=self.api_key,
        )
        if status != 200 or not isinstance(body, dict):
            raise LlamaCppBenchError(f"GET /health failed: status={status} body={body!r}")
        return body

    def query_model_id(self, timeout: float = 10.0) -> str:
        status, body = _http_json(
            self._v1_url("models"),
            timeout=timeout,
            api_key=self.api_key,
        )
        if status == 200 and isinstance(body, dict):
            data = body.get("data")
            if isinstance(data, list) and data and isinstance(data[0], dict):
                mid = str(data[0].get("id") or "").strip()
                if mid:
                    return mid
        return "default"

    def wait_ready(
        self,
        *,
        timeout: float = 180.0,
        proc: subprocess.Popen[Any] | None = None,
        log_path: Path | None = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        last_error: str | None = None
        while time.perf_counter() - t0 < timeout:
            if proc is not None and proc.poll() is not None:
                tail = _tail_file(log_path) if log_path is not None else ""
                raise LlamaCppBenchError(
                    f"llama-server exited before becoming ready (rc={proc.returncode}).\n{tail}"
                )
            try:
                health = self.query_health(timeout=2.0)
                if str(health.get("status", "")).lower() == "ok":
                    self.model_id = str(health.get("model_id") or "").strip() or self.query_model_id()
                    return health
                last_error = f"health status={health.get('status')!r}"
            except (urllib.error.URLError, OSError, TimeoutError, LlamaCppBenchError, json.JSONDecodeError) as exc:
                last_error = str(exc)
            time.sleep(0.25)
        tail = _tail_file(log_path) if log_path is not None else ""
        raise LlamaCppBenchError(
            f"Timed out after {timeout:.1f}s waiting for llama-server readiness "
            f"(last error: {last_error}).\n{tail}"
        )

    def chat_sync(
        self,
        prompt: str,
        max_tokens: int,
        *,
        temperature: float = 0.0,
        cache_prompt: bool = False,
    ) -> dict[str, Any]:
        if not self.model_id:
            self.model_id = self.query_model_id()
        payload: dict[str, Any] = {
            "model": self.model_id,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
            "cache_prompt": bool(cache_prompt),
        }
        t0 = time.perf_counter()
        status, body = _http_json(
            self._v1_url("chat/completions"),
            payload,
            timeout=self.timeout,
            api_key=self.api_key,
        )
        elapsed = max(time.perf_counter() - t0, 1e-9)
        if status != 200 or not isinstance(body, dict):
            raise LlamaCppBenchError(
                f"POST /v1/chat/completions failed: status={status} body={str(body)[:400]}"
            )
        choice = (body.get("choices") or [{}])[0]
        message = choice.get("message") if isinstance(choice, dict) else {}
        text = str((message or {}).get("content") or "")
        usage = body.get("usage") or {}
        return {
            "text": text,
            "finish_reason": choice.get("finish_reason") if isinstance(choice, dict) else None,
            "prompt_tokens": int(usage.get("prompt_tokens") or 0),
            "completion_tokens": int(usage.get("completion_tokens") or 0),
            "total_s": float(elapsed),
            "timings": body.get("timings"),
        }

    def chat_stream(
        self,
        prompt: str,
        max_tokens: int,
        *,
        temperature: float = 0.0,
        cache_prompt: bool = False,
    ) -> dict[str, Any]:
        if not self.model_id:
            self.model_id = self.query_model_id()
        payload: dict[str, Any] = {
            "model": self.model_id,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
            "cache_prompt": bool(cache_prompt),
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        data = json.dumps(payload).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(
            self._v1_url("chat/completions"),
            data=data,
            headers=headers,
            method="POST",
        )

        t0 = time.perf_counter()
        first_chunk_s: float | None = None
        chunks = 0
        finish_reason = None
        usage: dict[str, Any] = {}
        timings: Any = None
        parts: list[str] = []
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                for raw_line in resp:
                    line = raw_line.decode("utf-8", "replace").strip()
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        obj = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(obj.get("error"), dict):
                        raise LlamaCppBenchError(f"Stream error: {obj['error']}")
                    if isinstance(obj.get("usage"), dict):
                        usage = obj["usage"]
                    if isinstance(obj.get("timings"), dict):
                        timings = obj["timings"]
                    choices = obj.get("choices") or []
                    if not choices:
                        continue
                    choice = choices[0]
                    if choice.get("finish_reason") is not None:
                        finish_reason = choice.get("finish_reason")
                    delta = choice.get("delta") or {}
                    piece = str(delta.get("content") or delta.get("reasoning_content") or "")
                    if piece:
                        if first_chunk_s is None:
                            first_chunk_s = time.perf_counter() - t0
                        chunks += 1
                        parts.append(piece)
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", "replace")
            raise LlamaCppBenchError(
                f"POST /v1/chat/completions (stream) failed: status={exc.code} body={body[:400]}"
            ) from exc

        total_s = max(time.perf_counter() - t0, 1e-9)
        ttft_s = float(first_chunk_s if first_chunk_s is not None else total_s)
        completion_tokens = int(usage.get("completion_tokens") or chunks)
        return {
            "text": "".join(parts),
            "finish_reason": finish_reason,
            "ttft_s": ttft_s,
            "saw_chunk": first_chunk_s is not None,
            "chunks": int(chunks),
            "total_s": float(total_s),
            "prompt_tokens": int(usage.get("prompt_tokens") or 0),
            "completion_tokens": completion_tokens,
            "timings": timings,
        }


def _tail_file(path: Path | None, max_chars: int = 4000) -> str:
    if path is None or not path.is_file():
        return ""
    try:
        return path.read_text(encoding="utf-8", errors="replace")[-max_chars:]
    except OSError:
        return ""


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _terminate_process_group(proc: subprocess.Popen[Any], timeout_s: float = 15.0) -> None:
    """Terminate ``proc`` and its entire process group so no grandchild leaks VRAM/ports."""
    pgid: int | None = None
    if os.name == "posix":
        try:
            pgid = os.getpgid(proc.pid)
        except OSError:
            pgid = proc.pid

    def _pgroup_alive() -> bool:
        if pgid is None:
            return proc.poll() is None
        try:
            os.killpg(pgid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return proc.poll() is None

    def _signal_group(sig: int) -> None:
        if pgid is not None:
            try:
                os.killpg(pgid, sig)
                return
            except ProcessLookupError:
                return
            except OSError:
                pass
        if sig == getattr(signal, "SIGKILL", sig):
            proc.kill()
        else:
            proc.terminate()

    _signal_group(signal.SIGTERM)
    deadline = time.monotonic() + max(0.5, float(timeout_s))
    try:
        proc.wait(timeout=max(0.1, deadline - time.monotonic()))
    except subprocess.TimeoutExpired:
        pass

    # Wait until every child in the process group has also exited.
    while _pgroup_alive() and time.monotonic() < deadline:
        time.sleep(0.05)

    if _pgroup_alive() or proc.poll() is None:
        _signal_group(getattr(signal, "SIGKILL", signal.SIGTERM))
        try:
            proc.wait(timeout=10.0)
        except subprocess.TimeoutExpired:
            pass
        kill_deadline = time.monotonic() + 5.0
        while _pgroup_alive() and time.monotonic() < kill_deadline:
            time.sleep(0.05)


@contextmanager
def managed_llamacpp_server(
    model_path: Path,
    cfg: BenchConfig,
    *,
    parallel: int,
    log_path: Path,
    devices: Sequence[_launcher.NpuDeviceInfo] | None = None,
    gguf: _launcher.GgufMetadata | None = None,
    build_dir: Path | None = None,
) -> Iterator[tuple[LlamaServerClient, dict[str, Any], float]]:
    """Spawn ``software/llamacpp/serve.py`` on a free port and yield a ready client."""
    port = _pick_free_port()
    cmd, _ = build_serve_command(
        model_path,
        cfg,
        port=port,
        parallel=parallel,
        devices=devices,
        gguf=gguf,
        inspect_gguf=False,
        probe_hw=False,
        build_dir=build_dir,
    )
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_file: Any = None
    proc: subprocess.Popen[Any] | None = None
    try:
        log_file = log_path.open("w", encoding="utf-8")
        t0 = time.perf_counter()
        proc = subprocess.Popen(
            cmd,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            start_new_session=(os.name == "posix"),
        )
        client = LlamaServerClient(
            f"http://127.0.0.1:{port}/v1",
            timeout=float(cfg.request_timeout_s),
            api_key=cfg.api_key,
        )
        health = client.wait_ready(
            timeout=float(cfg.server_start_timeout_s),
            proc=proc,
            log_path=log_path,
        )
        startup_s = time.perf_counter() - t0
        yield client, health, startup_s
    finally:
        try:
            if proc is not None:
                _terminate_process_group(proc, timeout_s=15.0)
        finally:
            if log_file is not None:
                log_file.close()


# --------------------------------------------------------------------------- #
# Suite Executors                                                             #
# --------------------------------------------------------------------------- #


def run_llama_bench_plan(
    plan: LlamaBenchRunPlan,
    *,
    log_path: Path,
    monitor: NpuTelemetryMonitor | None = None,
) -> dict[str, Any]:
    """Execute one ``llama-bench`` plan, capturing JSON rows, MoE stats, and NPU telemetry."""
    if not plan.binary_found:
        raise LlamaCppBenchError(
            f"llama-bench binary not found at {plan.binary}; "
            "build llama.cpp or pass --llama-cpp-dir."
        )
    if not plan.artifacts.plugin_so.is_file():
        raise LlamaCppBenchError(
            f"LiteNPU GGML plugin not found at {plan.artifacts.plugin_so}; "
            "build adapters/ggml or pass --plugin-dir."
        )

    log_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    if monitor is not None and not plan.is_cpu_baseline:
        with monitor.capture() as tele:
            proc = subprocess.run(
                plan.argv,
                env=plan.env,
                capture_output=True,
                text=True,
                check=False,
            )
    else:
        tele = compute_telemetry_delta({}, {})
        proc = subprocess.run(
            plan.argv,
            env=plan.env,
            capture_output=True,
            text=True,
            check=False,
        )
    wall_s = max(time.perf_counter() - t0, 1e-9)

    log_text = (
        f"CMD: {' '.join(shlex.quote(a) for a in plan.argv)}\n"
        f"RC: {proc.returncode}\n"
        f"--- STDOUT ---\n{proc.stdout}\n"
        f"--- STDERR ---\n{proc.stderr}\n"
    )
    log_path.write_text(log_text, encoding="utf-8")

    if proc.returncode != 0:
        raise LlamaCppBenchError(
            f"llama-bench failed for regime={plan.regime} (rc={proc.returncode}); "
            f"see {log_path}\n{proc.stderr[-1200:]}"
        )

    rows = parse_llama_bench_json(proc.stdout)
    summary = summarize_llama_bench_rows(rows)
    moe_stats = parse_moe_stats_stderr(proc.stderr)

    return {
        "regime": plan.regime,
        "is_cpu_baseline": plan.is_cpu_baseline,
        "effective_moe_mode": plan.effective_moe_mode,
        "effective_multi_npu": plan.effective_multi_npu,
        "tensor_split": plan.tensor_split,
        "wall_s": round(wall_s, 4),
        "argv": list(plan.argv),
        "env_overrides": dict(plan.env_overrides),
        "summary": summary,
        "rows": rows,
        "moe_stats": moe_stats,
        "telemetry": tele,
        "log_path": str(log_path),
    }


def run_reference_suite(
    client: LlamaServerClient,
    *,
    prompt_tokens: int = DEFAULT_REFERENCE_PROMPT_TOKENS,
    max_tokens: int = DEFAULT_REFERENCE_MAX_TOKENS,
    nonce_prefix: str = "ref",
    monitor: NpuTelemetryMonitor | None = None,
) -> dict[str, Any]:
    """Run the 512p+64 HTTP/SSE reference point against an OpenAI-compatible server."""
    prompt_prefill = make_prompt(prompt_tokens, f"{nonce_prefix}-prefill")
    prompt_decode = (
        make_prompt(prompt_tokens, f"{nonce_prefix}-decode").rstrip()
        + " Continue this technical explanation in detail:"
    )

    def _exec() -> tuple[dict[str, Any], dict[str, Any]]:
        pf_res = client.chat_sync(
            prompt_prefill,
            max_tokens=1,
            temperature=0.0,
            cache_prompt=False,
        )
        st_res = client.chat_stream(
            prompt_decode,
            max_tokens=int(max_tokens),
            temperature=0.0,
            cache_prompt=False,
        )
        return pf_res, st_res

    if monitor is not None:
        with monitor.capture() as tele:
            pf_res, st_res = _exec()
    else:
        tele = compute_telemetry_delta({}, {})
        pf_res, st_res = _exec()

    prefill_tok = max(1, int(pf_res["prompt_tokens"]) or int(prompt_tokens))
    prefill_s = max(float(pf_res["total_s"]), 1e-9)
    prefill_tok_s = prefill_tok / prefill_s

    total_s = max(float(st_res["total_s"]), 1e-9)
    ttft_s = max(float(st_res["ttft_s"]), 1e-9)
    completion_tokens = int(st_res["completion_tokens"])
    chunks = int(st_res["chunks"])
    raw_decode_window_s = max(total_s - ttft_s, 0.0)
    decode_after_first = max(completion_tokens - 1, 0)
    if chunks > 0 and decode_after_first > 0 and raw_decode_window_s > 1e-6:
        decode_window_s = raw_decode_window_s
        stream_decode_tok_s = decode_after_first / decode_window_s
    else:
        decode_window_s = 0.0
        stream_decode_tok_s = 0.0
    e2e_tok_s = completion_tokens / total_s

    return {
        "prompt_target": int(prompt_tokens),
        "prompt_tokens": int(prefill_tok),
        "prefill_s": round(prefill_s, 6),
        "prefill_tok_s": round(prefill_tok_s, 4),
        "ttft_s": round(ttft_s, 6),
        "decode_window_s": round(decode_window_s, 6),
        "total_s": round(total_s, 6),
        "completion_tokens": completion_tokens,
        "chunks": int(st_res["chunks"]),
        "stream_decode_tok_s": round(stream_decode_tok_s, 4),
        "e2e_tok_s": round(e2e_tok_s, 4),
        "finish_reason": st_res.get("finish_reason"),
        "telemetry": tele,
    }


def run_concurrency_suite(
    client: LlamaServerClient,
    levels: Sequence[int] = DEFAULT_CONCURRENCY,
    *,
    max_tokens: int = DEFAULT_CONCURRENCY_MAX_TOKENS,
    prompt_tokens: int = DEFAULT_CONCURRENCY_PROMPT_TOKENS,
    nonce_prefix: str = "conc",
    monitor: NpuTelemetryMonitor | None = None,
) -> list[dict[str, Any]]:
    """Run multi-user concurrent decode (``M > 1``) across ``levels``."""
    rows: list[dict[str, Any]] = []
    for raw_level in levels:
        conc = max(1, int(raw_level))
        prompts = [
            make_prompt(prompt_tokens, f"{nonce_prefix}-c{conc}-r{idx}")
            + f" Provide a concise technical summary (item {idx})."
            for idx in range(conc)
        ]

        def _one(idx: int) -> dict[str, Any]:
            res = client.chat_sync(
                prompts[idx],
                max_tokens=int(max_tokens),
                temperature=0.0,
                cache_prompt=False,
            )
            return {
                "ok": True,
                "latency_s": float(res["total_s"]),
                "prompt_tokens": int(res["prompt_tokens"]),
                "completion_tokens": int(res["completion_tokens"]),
            }

        def _exec_level() -> tuple[float, list[dict[str, Any]]]:
            t0 = time.perf_counter()
            out_list: list[dict[str, Any]] = []
            with ThreadPoolExecutor(max_workers=conc) as pool:
                futures = [pool.submit(_one, idx) for idx in range(conc)]
                for fut in as_completed(futures):
                    try:
                        out_list.append(fut.result())
                    except Exception as exc:  # noqa: BLE001 - recorded as failed request
                        out_list.append(
                            {
                                "ok": False,
                                "latency_s": 0.0,
                                "prompt_tokens": 0,
                                "completion_tokens": 0,
                                "error": str(exc),
                            }
                        )
            return max(time.perf_counter() - t0, 1e-9), out_list

        if monitor is not None:
            with monitor.capture() as tele:
                wall_s, req_results = _exec_level()
        else:
            tele = compute_telemetry_delta({}, {})
            wall_s, req_results = _exec_level()

        ok_rows = [r for r in req_results if r["ok"]]
        latencies = [float(r["latency_s"]) for r in ok_rows]
        total_comp = sum(int(r["completion_tokens"]) for r in ok_rows)
        per_req_rates = [
            int(r["completion_tokens"]) / max(float(r["latency_s"]), 1e-9)
            for r in ok_rows
        ]
        agg_tok_s = total_comp / wall_s

        rows.append(
            {
                "concurrency": conc,
                "max_tokens": int(max_tokens),
                "wall_s": round(wall_s, 6),
                "requests_total": conc,
                "requests_ok": len(ok_rows),
                "requests_failed": conc - len(ok_rows),
                "total_completion_tokens": int(total_comp),
                "aggregate_tok_s": round(agg_tok_s, 4),
                "per_request_tok_s_mean": round(
                    statistics.mean(per_req_rates) if per_req_rates else 0.0, 4
                ),
                "latency_min_s": round(min(latencies) if latencies else 0.0, 6),
                "latency_mean_s": round(statistics.mean(latencies) if latencies else 0.0, 6),
                "latency_max_s": round(max(latencies) if latencies else 0.0, 6),
                "npu_duty_cycle_pct": tele.get("npu_duty_cycle_pct"),
                "stall_ratio_pct": tele.get("stall_ratio_pct") if tele.get("available") else None,
                "h2c_mb": tele.get("h2c_mb") if tele.get("available") else None,
                "c2h_mb": tele.get("c2h_mb") if tele.get("available") else None,
                "failed_jobs": tele.get("failed_jobs") if tele.get("available") else None,
                "telemetry": tele,
            }
        )
    return rows


# --------------------------------------------------------------------------- #
# Markdown Formatter & End-to-End Orchestrator                                #
# --------------------------------------------------------------------------- #


def _fmt_num(val: Any, digits: int = 2, suffix: str = "") -> str:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return f"{float(val):.{digits}f}{suffix}"
    return "n/a"


def format_benchmark_markdown(
    summary_or_results: Mapping[str, Any] | Sequence[Mapping[str, Any]],
    *,
    title: str = "LiteNPU llama.cpp LLM Benchmark Report",
) -> str:
    """Render benchmark results into a clean GitHub-Flavored Markdown report."""
    if isinstance(summary_or_results, Mapping):
        results = list(summary_or_results.get("results") or [])
        errors = list(summary_or_results.get("errors") or [])
        generated = str(summary_or_results.get("generated") or "")
        devices = list(summary_or_results.get("devices") or [])
        suites = list(summary_or_results.get("suites") or [])
    else:
        results = list(summary_or_results)
        errors = []
        generated = ""
        devices = []
        suites = []

    lines: list[str] = [f"# {title}", ""]
    if generated:
        lines.append(f"- **Generated**: `{generated}`")
    if suites:
        lines.append(f"- **Suites**: `{', '.join(suites)}`")
    if devices:
        dev_strs = []
        for d in devices:
            vram_mib = float(d.get("mem_total_bytes") or 0) / (1024.0 * 1024.0)
            vram_lbl = f"{vram_mib:.0f} MiB" if vram_mib > 0 else "n/a"
            dev_strs.append(f"{d.get('ggml_device_name')} (`{d.get('uri')}`, VRAM {vram_lbl})")
        lines.append(f"- **Devices**: {', '.join(dev_strs)}")
    lines.append("")

    # 1. Native llama-bench summary table
    bench_rows_exist = any(r.get("llama_bench") for r in results)
    if bench_rows_exist:
        lines.extend(
            [
                "## Native `llama-bench` Throughput",
                "",
                "| Model | Type | Regime | pp tok/s | tg tok/s | Peak VRAM (MiB) | After VRAM (MiB) | H2C / C2H (MB) | Jobs (OK/Fail) | MoE Hit% |",
                "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for rep in results:
            m = rep.get("model") or {}
            m_label = m.get("name") or rep.get("label") or "model"
            m_kind = m.get("model_kind") or "-"
            for run in rep.get("llama_bench") or []:
                s = run.get("summary") or {}
                tele = run.get("telemetry") or {}
                avail = bool(tele.get("available"))
                peak_v = _fmt_num(tele.get("peak_vram_mib"), 1) if avail else "n/a"
                after_v = _fmt_num(tele.get("mem_after_mib"), 1) if avail else "n/a"
                dma_str = (
                    f"{_fmt_num(tele.get('h2c_mb'), 1)} / {_fmt_num(tele.get('c2h_mb'), 1)}"
                    if avail
                    else "n/a"
                )
                jobs_str = (
                    f"{tele.get('completed_jobs', 0)} / {tele.get('failed_jobs', 0)}"
                    if avail
                    else "n/a"
                )
                moe_list = run.get("moe_stats") or []
                moe_hit = (
                    f"{float(moe_list[0]['decode_hit_pct']):.1f}%"
                    if moe_list
                    else "-"
                )
                lines.append(
                    f"| `{m_label}` | {m_kind} | `{run.get('regime')}` | "
                    f"{_fmt_num(s.get('pp_tok_s'), 2)} | {_fmt_num(s.get('tg_tok_s'), 2)} | "
                    f"{peak_v} | {after_v} | {dma_str} | {jobs_str} | {moe_hit} |"
                )
        lines.append("")

    # 2. HTTP/SSE 512p+64 reference table
    ref_rows_exist = any(isinstance(r.get("reference"), dict) for r in results)
    if ref_rows_exist:
        lines.extend(
            [
                "## HTTP/SSE Reference (`512p+64`)",
                "",
                "| Model | Prompt Tok | Prefill tok/s | TTFT (s) | Stream Decode tok/s | E2E tok/s | Completion Tok | Failed Jobs |",
                "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for rep in results:
            ref = rep.get("reference")
            if not isinstance(ref, dict):
                continue
            m = rep.get("model") or {}
            m_label = m.get("name") or rep.get("label") or "model"
            tele = ref.get("telemetry") or {}
            failed = tele.get("failed_jobs") if tele.get("available") else "n/a"
            lines.append(
                f"| `{m_label}` | {ref.get('prompt_tokens', 0)} | "
                f"{_fmt_num(ref.get('prefill_tok_s'), 2)} | {_fmt_num(ref.get('ttft_s'), 3)} | "
                f"{_fmt_num(ref.get('stream_decode_tok_s'), 2)} | {_fmt_num(ref.get('e2e_tok_s'), 2)} | "
                f"{ref.get('completion_tokens', 0)} | {failed} |"
            )
        lines.append("")

    # 3. Concurrency tables per model
    for rep in results:
        conc_rows = rep.get("concurrency")
        if not isinstance(conc_rows, list) or not conc_rows:
            continue
        m = rep.get("model") or {}
        m_label = m.get("name") or rep.get("label") or "model"
        lines.extend(
            [
                f"## Concurrency (`M > 1`): `{m_label}`",
                "",
                "| C | Wall (s) | OK / Total | Tokens | Aggregate tok/s | Per-Req tok/s | Lat Min/Mean/Max (s) | NPU Duty% | Stall% | H2C / C2H (MB) | Failed Jobs |",
                "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in conc_rows:
            lat_str = (
                f"{_fmt_num(row.get('latency_min_s'), 3)} / "
                f"{_fmt_num(row.get('latency_mean_s'), 3)} / "
                f"{_fmt_num(row.get('latency_max_s'), 3)}"
            )
            dma_str = (
                f"{_fmt_num(row.get('h2c_mb'), 1)} / {_fmt_num(row.get('c2h_mb'), 1)}"
                if row.get("h2c_mb") is not None
                else "n/a"
            )
            failed = row.get("failed_jobs") if row.get("failed_jobs") is not None else "n/a"
            lines.append(
                f"| {row['concurrency']} | {_fmt_num(row.get('wall_s'), 3)} | "
                f"{row.get('requests_ok', 0)} / {row.get('requests_total', 0)} | "
                f"{row.get('total_completion_tokens', 0)} | "
                f"{_fmt_num(row.get('aggregate_tok_s'), 2)} | "
                f"{_fmt_num(row.get('per_request_tok_s_mean'), 2)} | "
                f"{lat_str} | {_fmt_num(row.get('npu_duty_cycle_pct'), 1, '%')} | "
                f"{_fmt_num(row.get('stall_ratio_pct'), 1, '%')} | {dma_str} | {failed} |"
            )
        lines.append("")

    # 4. Per-core cycle telemetry & MoE stats details
    for rep in results:
        bench_runs = rep.get("llama_bench") or []
        detail_lines: list[str] = []
        for run in bench_runs:
            tele = run.get("telemetry") or {}
            if tele.get("available") and tele.get("devices"):
                core_bits: list[str] = []
                for uri, dev_t in tele["devices"].items():
                    for c in dev_t.get("cores") or []:
                        core_bits.append(
                            f"{uri}:core{c['core_id']}(busy={c['busy_cycles']},stall={c['stall_cycles']})"
                        )
                if core_bits:
                    detail_lines.append(f"- `{run['regime']}` cycles: {', '.join(core_bits)}")
            for ms in run.get("moe_stats") or []:
                detail_lines.append(f"- `{run['regime']}` MoE: `{ms.get('raw_line')}`")
        if detail_lines:
            m = rep.get("model") or {}
            m_label = m.get("name") or rep.get("label") or "model"
            lines.append(f"### Telemetry Details: `{m_label}`")
            lines.append("")
            lines.extend(detail_lines)
            lines.append("")

    if errors:
        lines.extend(["## Errors", ""])
        for err in errors:
            lines.append(f"- `{err.get('model')}`: {err.get('error')}")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _serialize_device(dev: _launcher.NpuDeviceInfo) -> dict[str, Any]:
    return {
        "uri": dev.uri,
        "ggml_device_name": dev.ggml_device_name,
        "moe_buft_name": dev.moe_buft_name,
        "name": dev.name,
        "pci_bdf": dev.pci_bdf,
        "num_cores": dev.num_cores,
        "mem_total_bytes": dev.mem_total_bytes,
        "mem_free_bytes": dev.mem_free_bytes,
        "onchip_total_bytes": dev.onchip_total_bytes,
    }


def run_benchmarks(
    *,
    models: Sequence[Path | str] | None = None,
    models_dir: Path | str | None = None,
    endpoint: str | None = None,
    suites: Sequence[str] | str = DEFAULT_SUITES,
    cfg: BenchConfig | None = None,
    out_dir: Path | None = None,
    out_json: Path | None = None,
    out_md: Path | None = None,
    allow_error: bool = True,
    build_dir: Path | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Execute selected benchmark suites and write JSON + Markdown summaries."""
    config = cfg or BenchConfig()
    selected = parse_suites(suites)
    resolved_build = build_dir if build_dir is not None else _launcher.get_build_dir()
    out_root = Path(out_dir) if out_dir is not None else (resolved_build / "llamacpp_benchmark")
    out_root.mkdir(parents=True, exist_ok=True)
    logs_dir = out_root / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    model_paths = resolve_model_paths(models, models_dir)
    if endpoint and "llama_bench" in selected and not model_paths:
        raise LlamaCppBenchError(
            "Suite 'llama_bench' requires --model or --models-dir (cannot run via --endpoint alone)."
        )
    if not endpoint and not model_paths:
        raise LlamaCppBenchError("Provide --model, --models-dir, or --endpoint.")

    devices = resolve_devices(
        uri=config.uri,
        driver_dir=config.driver_dir,
        build_dir=resolved_build,
        probe_hw=True,
    )
    is_mock = any(d.uri.startswith("mock://") for d in devices)
    artifacts = _launcher.discover_artifacts(
        llama_cpp_dir=config.llama_cpp_dir,
        plugin_dir=config.plugin_dir,
        driver_dir=config.driver_dir,
        is_mock=is_mock,
        build_dir=resolved_build,
    )

    results: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []

    with NpuTelemetryMonitor(
        devices,
        driver_so=artifacts.driver_so,
        npu_hz=config.npu_hz,
    ) as monitor:
        if endpoint and not model_paths:
            client = LlamaServerClient(
                endpoint,
                timeout=float(config.request_timeout_s),
                api_key=config.api_key,
            )
            rep: dict[str, Any] = {
                "label": "endpoint",
                "endpoint": client.base_url,
                "model": {
                    "name": "endpoint",
                    "label": "endpoint",
                    "model_kind": "Unknown",
                },
                "suites": selected,
            }
            try:
                client.wait_ready(timeout=30.0)
                rep["model_id"] = client.model_id
                rep["model"]["name"] = client.model_id or "endpoint"
                if "reference" in selected:
                    rep["reference"] = run_reference_suite(
                        client,
                        prompt_tokens=config.reference_prompt_tokens,
                        max_tokens=config.reference_max_tokens,
                        nonce_prefix="endpoint",
                        monitor=monitor if monitor.active else None,
                    )
                if "concurrency" in selected:
                    rep["concurrency"] = run_concurrency_suite(
                        client,
                        config.concurrency_levels,
                        max_tokens=config.concurrency_max_tokens,
                        prompt_tokens=config.concurrency_prompt_tokens,
                        nonce_prefix="endpoint",
                        monitor=monitor if monitor.active else None,
                    )
                results.append(rep)
            except Exception as exc:  # noqa: BLE001
                errors.append({"model": "endpoint", "error": str(exc)})
                if not allow_error:
                    raise
        else:
            max_conc = (
                max(config.concurrency_levels)
                if ("concurrency" in selected and config.concurrency_levels)
                else 1
            )
            for mpath in model_paths:
                if not mpath.is_file():
                    err = {"model": str(mpath), "error": f"GGUF model file not found: {mpath}"}
                    errors.append(err)
                    if not allow_error:
                        raise LlamaCppBenchError(err["error"])
                    continue
                gguf = _launcher.inspect_gguf_metadata(mpath)
                m_summary = summarize_gguf_model(mpath, gguf=gguf, inspect_file=False)
                slug = _slugify(m_summary["label"])
                rep = {
                    "label": m_summary["label"],
                    "model": m_summary,
                    "suites": selected,
                    "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                }
                try:
                    if "llama_bench" in selected:
                        bench_runs: list[dict[str, Any]] = []
                        for spec in resolve_regimes_for_model(gguf, config):
                            plan = build_llama_bench_plan(
                                mpath,
                                config,
                                regime_spec=spec,
                                devices=devices,
                                gguf=gguf,
                                inspect_gguf=False,
                                probe_hw=False,
                                build_dir=resolved_build,
                            )
                            log_file = logs_dir / f"{slug}.llama_bench.{plan.regime}.log"
                            bench_runs.append(
                                run_llama_bench_plan(
                                    plan,
                                    log_path=log_file,
                                    monitor=monitor if monitor.active else None,
                                )
                            )
                        rep["llama_bench"] = bench_runs

                    need_http = ("reference" in selected) or ("concurrency" in selected)
                    if need_http:
                        if endpoint:
                            client = LlamaServerClient(
                                endpoint,
                                timeout=float(config.request_timeout_s),
                                api_key=config.api_key,
                            )
                            client.wait_ready(timeout=30.0)
                            rep["endpoint"] = client.base_url
                            rep["model_id"] = client.model_id
                            if "reference" in selected:
                                rep["reference"] = run_reference_suite(
                                    client,
                                    prompt_tokens=config.reference_prompt_tokens,
                                    max_tokens=config.reference_max_tokens,
                                    nonce_prefix=slug,
                                    monitor=monitor if monitor.active else None,
                                )
                            if "concurrency" in selected:
                                rep["concurrency"] = run_concurrency_suite(
                                    client,
                                    config.concurrency_levels,
                                    max_tokens=config.concurrency_max_tokens,
                                    prompt_tokens=config.concurrency_prompt_tokens,
                                    nonce_prefix=slug,
                                    monitor=monitor if monitor.active else None,
                                )
                        else:
                            srv_log = logs_dir / f"{slug}.serve.log"
                            with managed_llamacpp_server(
                                mpath,
                                config,
                                parallel=max_conc,
                                log_path=srv_log,
                                devices=devices,
                                gguf=gguf,
                                build_dir=resolved_build,
                            ) as (client, _health, startup_s):
                                rep["endpoint"] = client.base_url
                                rep["model_id"] = client.model_id
                                rep["server_startup_s"] = round(startup_s, 4)
                                rep["server_log"] = str(srv_log)
                                if "reference" in selected:
                                    rep["reference"] = run_reference_suite(
                                        client,
                                        prompt_tokens=config.reference_prompt_tokens,
                                        max_tokens=config.reference_max_tokens,
                                        nonce_prefix=slug,
                                        monitor=monitor if monitor.active else None,
                                    )
                                if "concurrency" in selected:
                                    rep["concurrency"] = run_concurrency_suite(
                                        client,
                                        config.concurrency_levels,
                                        max_tokens=config.concurrency_max_tokens,
                                        prompt_tokens=config.concurrency_prompt_tokens,
                                        nonce_prefix=slug,
                                        monitor=monitor if monitor.active else None,
                                    )
                    results.append(rep)
                except Exception as exc:  # noqa: BLE001
                    errors.append({"model": m_summary["name"], "error": str(exc)})
                    if not allow_error:
                        raise

    summary_payload: dict[str, Any] = {
        "schema_version": 1,
        "generated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "suites": selected,
        "devices": [_serialize_device(d) for d in devices],
        "results": results,
        "errors": errors,
    }
    md_text = format_benchmark_markdown(summary_payload)

    _write_json(out_root / "llamacpp_bench_summary.json", summary_payload)
    (out_root / "llamacpp_bench_summary.md").write_text(md_text, encoding="utf-8")
    if out_json is not None:
        _write_json(Path(out_json), summary_payload)
    if out_md is not None:
        target_md = Path(out_md)
        target_md.parent.mkdir(parents=True, exist_ok=True)
        target_md.write_text(md_text, encoding="utf-8")

    return summary_payload, errors
