#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Host C99 SW-HAL (``c_sw``) phase and per-layer profiler.

This is a **host software-tier harness only** — it is not current bare-metal main
profiling and not LXSL firmware profiling. Reuses the compiled native host runtime
from :class:`test.harness.backends.HostCSWRuntime` and calls the public C runtime API
via ctypes to collect the full ``litenpu_run_stats_t``, per-layer
``litenpu_layer_prof_t`` and host software HAL ``litenpu_hal_perf_t`` counters.

Important measurement semantics
-------------------------------
* ``cycles`` are deterministic *simulated* cycles from ``software/src/litenpu_hal_sw.c``.
  The SW HAL advances its cycle counter by the modeled per-tile cycle cost plus
  per-runtime-call bookkeeping; these are **not** wall-clock microseconds or real RTL
  cycle counts.  Small phase counters (CPU fallback/prepass/compact/cache-sync) are
  charged by a coarse read-cycle stub (often ~1 cycle per call) and are host-model
  estimated only.
* GEMM simulated cycles use descriptor ``eff_m`` (logical ``m_valid`` rows), not the
  padded ``tile_m`` dimension; use structural ``padded_ops``/``padded_ratio`` for M-tile
  padding waste.  ``stats.total_cycles`` is normalized to
  ``max(raw_coarse_total, accounted_phase_buckets, hw_cycles)`` with the raw coarse value
  preserved as ``total_cycles_raw_coarse``; ``cpu_layers`` is derived from the runner
  plan as actual CPU fallback and alias layers are reported separately.
* Wall-clock numbers returned in ``timings_host_only`` are Python host timings and
  are clearly labeled as such.  They are useful for load/verify and relative
  end-to-end cost only.
* Boundary layout transpose / FP32 quantize / BO copies are not performed by the raw
  ``litenpu_runtime.c`` path; those phases come from static IO analysis and the
  optional host ``mock://`` driver probe (see ``adapter_analysis.py`` / ``driver_probe.py``).
"""

from __future__ import annotations

import ctypes
from pathlib import Path
import time
from typing import Any

import numpy as np

from litenpu.common import (
    DType,
    HardwareConfig,
    LayerFlags,
    OpType,
    PackageHeader,
    IO_DIR_INPUT,
    IO_DIR_STATE_INOUT,
    IO_PREPACK_NONE,
    IO_PREPACK_KIND_NAMES,
    io_binding_requires_prepack,
    io_binding_storage_bytes,
    get_build_dir,
)
from litenpu.compiler import CompiledPackage, GoldenTileEmulator
from test.harness.backends import (
    AlignedBuffer,
    CLayerProf,
    CContext,
    CRunStats,
    HostCSWRuntime,
    LITENPU_OK,
    run_ir_reference,
)
from test.harness.distributions import generate_distribution_sample, quantize_for_graph


class CHalPerf(ctypes.Structure):
    _fields_ = [
        ("hw_cycles",       ctypes.c_uint64),
        ("hw_stall_cycles", ctypes.c_uint64),
        ("tile_dispatches", ctypes.c_uint32),
        ("cache_flushes",   ctypes.c_uint32),
    ]


def _cache_dir() -> Path:
    return get_build_dir("profiling", "_cache", "c_sw")


def _runtime(cache_dir: Path | str | None = None) -> HostCSWRuntime:
    rt = HostCSWRuntime(cache_dir or _cache_dir())
    lib = rt.lib
    if not getattr(lib, "_litenpu_profiling_bindings", False):
        lib.litenpu_hal_get_perf.argtypes = [ctypes.POINTER(CHalPerf)]
        lib.litenpu_hal_get_perf.restype = None
        lib.litenpu_hal_reset_perf.argtypes = []
        lib.litenpu_hal_reset_perf.restype = None
        lib._litenpu_profiling_bindings = True
    return rt


def _pct(value: int, total: int) -> float | None:
    if not total:
        return None
    return round(100.0 * float(value) / float(total), 3)


def make_quantized_sample(
    compiled: CompiledPackage,
    *,
    distribution: str = "uniform",
    seed: int = 2026,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Generate the deterministic quantized input tensor expected by ``litenpu_run``."""
    gir = compiled.graph_ir
    sample = generate_distribution_sample(
        distribution,
        tuple(int(v) for v in gir.input_nchw_shape),
        float(gir.input_scale),
        int(gir.input_zp),
        gir.input_dtype,
        seed=int(seed),
    )
    q_in = quantize_for_graph(gir, sample.x_fp32, sample.q_override)
    meta = {
        "distribution": distribution,
        "seed": int(seed),
        "logical_shape": [int(v) for v in gir.input_nchw_shape],
        "dtype": gir.input_dtype.name,
        "nbytes": int(np.asarray(q_in).nbytes),
        "q_min": int(np.min(q_in)) if q_in.size else None,
        "q_max": int(np.max(q_in)) if q_in.size else None,
        "q_mean": round(float(np.mean(q_in.astype(np.float64))), 6) if q_in.size else None,
    }
    return np.ascontiguousarray(q_in), meta


def _result_diff(ref: np.ndarray, got: np.ndarray) -> dict[str, Any]:
    r = np.asarray(ref).reshape(-1)
    g = np.asarray(got).reshape(-1)
    if r.dtype != g.dtype or r.size != g.size:
        return {
            "match": False,
            "reason": "shape_or_dtype_mismatch",
            "ref_dtype": str(r.dtype),
            "got_dtype": str(g.dtype),
            "ref_size": int(r.size),
            "got_size": int(g.size),
        }
    diff = np.abs(g.astype(np.int64) - r.astype(np.int64))
    mismatches = int(np.count_nonzero(diff))
    return {
        "match": mismatches == 0,
        "checked_bytes": int(r.nbytes),
        "elements": int(r.size),
        "mismatches": mismatches,
        "max_abs_diff": int(diff.max()) if r.size else 0,
        "ref_dtype": str(r.dtype),
        "got_dtype": str(g.dtype),
    }


def profile_c_sw(
    compiled: CompiledPackage,
    hw_config: HardwareConfig,
    *,
    q_in: np.ndarray | None = None,
    distribution: str = "uniform",
    seed: int = 2026,
    max_k_chunk: int = 0,
    cmd_ring: bool = True,
    cache_dir: Path | str | None = None,
    verify_emulator: bool = False,
    verify_ir: bool = False,
) -> dict[str, Any]:
    """Execute one sample on the host C99 runtime and return phases/counters.

    Never raises: failures are captured as ``{"available": False, "error": ...}``.
    """
    result: dict[str, Any] = {
        "available": False,
        "tier": "c_sw",
        "timing_note": (
            "cycles are deterministic host SW-HAL (litenpu_hal_sw.c) simulated counters; "
            "timings_host_only_* fields are Python host wall-clock timings only"
        ),
    }
    try:
        gir = compiled.graph_ir
        if len(compiled.lowered.input_names or []) > 1 or len(compiled.lowered.output_names or []) > 1:
            raise RuntimeError(
                "profile_c_sw currently supports single-input/single-output packages "
                f"({len(compiled.lowered.input_names or [])} in, "
                f"{len(compiled.lowered.output_names or [])} out)."
            )
        if q_in is None:
            q_in, sample_meta = make_quantized_sample(compiled, distribution=distribution, seed=seed)
        else:
            q_in = np.ascontiguousarray(q_in)
            sample_meta = {
                "distribution": "custom",
                "seed": int(seed),
                "logical_shape": [int(v) for v in gir.input_nchw_shape],
                "dtype": gir.input_dtype.name,
                "nbytes": int(q_in.nbytes),
            }
        result["sample"] = sample_meta

        rt = _runtime(cache_dir)
        lib = rt.lib
        rt.set_caps(hw_config)
        lib.litenpu_set_cmd_ring_enabled(1 if cmd_ring else 0)

        hdr = PackageHeader.unpack(compiled.pkg_bytes)
        try:
            from test.profiling.structural import compute_runner_plan
            runner_plan = compute_runner_plan(compiled.lowered.layer_descs, hw_config)
        except Exception:  # noqa: BLE001
            runner_plan = {}
        out_np_dt = (
            np.int32 if int(hdr.output_dtype) == int(DType.INT32)
            else (np.uint8 if int(hdr.output_dtype) == int(DType.UINT8) else np.int8)
        )
        pkg_buf = AlignedBuffer(len(compiled.pkg_bytes), compiled.pkg_bytes)
        arena_buf = AlignedBuffer(max(64, int(hdr.arena_bytes)))
        in_raw = np.ascontiguousarray(q_in).tobytes()
        in_buf = AlignedBuffer(max(64, len(in_raw)), in_raw)
        out_buf = AlignedBuffer(max(64, int(hdr.output_bytes)))
        ctx = CContext()

        t_init0 = time.perf_counter_ns()
        rc = int(lib.litenpu_init(
            ctypes.byref(ctx), pkg_buf.addr, len(compiled.pkg_bytes), arena_buf.addr, arena_buf.size
        ))
        t_init1 = time.perf_counter_ns()
        if rc != LITENPU_OK:
            raise RuntimeError(
                f"Host C99 litenpu_init failed with rc={rc} on {hw_config.features_expr} "
                f"(model requires features mask 0x{int(compiled.lowered.required_features):x})."
            )
        init_wall_ns = int(t_init1 - t_init0)

        prof_cap = max(16, int(hdr.num_layers) + 4)
        prof_arr = (CLayerProf * prof_cap)()
        lib.litenpu_set_layer_prof_buffer(ctypes.byref(ctx), prof_arr, prof_cap)
        if max_k_chunk > 0:
            lib.litenpu_set_max_k_chunk(ctypes.byref(ctx), int(max_k_chunk))

        lib.litenpu_hal_reset_perf()
        t_run0 = time.perf_counter_ns()
        rc = int(lib.litenpu_run(ctypes.byref(ctx), in_buf.addr, out_buf.addr))
        t_run1 = time.perf_counter_ns()
        run_wall_ns = int(t_run1 - t_run0)
        if rc != LITENPU_OK:
            raise RuntimeError(
                f"Host C99 litenpu_run failed with rc={rc} on {hw_config.features_expr}."
            )

        stats = CRunStats()
        lib.litenpu_get_last_stats(ctypes.byref(ctx), ctypes.byref(stats))
        hal_perf = CHalPerf()
        lib.litenpu_hal_get_perf(ctypes.byref(hal_perf))

        raw_total_coarse = int(stats.total_cycles)
        hw_wall = int(stats.hw_wall_cycles)
        hw_dispatch_overhead = max(0, hw_wall - int(stats.hw_cycles))
        accounted = (
            hw_wall +
            int(stats.im2col_cycles) +
            int(stats.compact_cycles) +
            int(stats.cpu_op_cycles) +
            int(stats.cache_sync_cycles) +
            int(stats.io_copy_cycles)
        )
        # SW-HAL total_cycles and phase deltas are read from a coarse counter that can
        # differ by a handful of read-cycle calls; normalize total_cycles to the largest
        # observed bucket so total_cycles >= hw_cycles and every phase percentage <= 100%.
        total_for_pct = max(raw_total_coarse, accounted, int(stats.hw_cycles))
        other = max(0, total_for_pct - accounted)

        raw_hw_layers = int(stats.hw_layers)
        raw_cpu_layers = int(stats.cpu_layers)
        derived_cpu_layers = int(runner_plan.get("cpu_fallback_layers", raw_cpu_layers))
        derived_alias_layers = int(runner_plan.get("alias_layers", 0))
        derived_hybrid_layers = int(runner_plan.get("hybrid_layers", 0))
        derived_hw_layers = int(runner_plan.get("hw_layers", raw_hw_layers))
        derived_pure_hw_layers = int(
            runner_plan.get(
                "pure_hw_layers",
                max(0, derived_hw_layers - derived_hybrid_layers),
            )
        )
        raw_stats = {
            "hw_cycles":         int(stats.hw_cycles),
            "hw_stall_cycles":   int(stats.hw_stall_cycles),
            "total_cycles":      int(total_for_pct),
            "total_cycles_raw_coarse": raw_total_coarse,
            "hw_wall_cycles":    hw_wall,
            "im2col_cycles":     int(stats.im2col_cycles),
            "compact_cycles":    int(stats.compact_cycles),
            "cpu_op_cycles":     int(stats.cpu_op_cycles),
            "cache_sync_cycles": int(stats.cache_sync_cycles),
            "io_copy_cycles":    int(stats.io_copy_cycles),
            "tile_dispatches":   int(stats.tile_dispatches),
            "cache_sync_count":  int(stats.cache_sync_count),
            "hw_layers":         derived_hw_layers,
            "pure_hw_layers":    derived_pure_hw_layers,
            "hybrid_layers":     derived_hybrid_layers,
            "cpu_layers":        derived_cpu_layers,
            "alias_layers":      derived_alias_layers,
            "hw_layers_raw_runtime": raw_hw_layers,
            "cpu_layers_raw_runtime": raw_cpu_layers,
            "cpu_layers_raw_includes_alias": bool(raw_cpu_layers != derived_cpu_layers),
            "profiled_layers":   int(stats.profiled_layers),
            "host_model_estimated": True,
            "cycle_model": "host_sw_hal_deterministic_model",
        }
        primary_in_b = next(
            (b for b in (compiled.lowered.io_bindings or ()) if int(b.direction) in (IO_DIR_INPUT, IO_DIR_STATE_INOUT)),
            None,
        )
        input_prepack_required = bool(primary_in_b is not None and io_binding_requires_prepack(primary_in_b))
        input_prepack_kind = int(getattr(primary_in_b, "prepack_kind", IO_PREPACK_NONE)) if input_prepack_required else int(IO_PREPACK_NONE)
        input_storage_bytes = int(io_binding_storage_bytes(primary_in_b)) if input_prepack_required else int(hdr.input_bytes)

        phase_cycles = {
            "hw_dispatch": {
                "cycles": hw_wall,
                "pct_total": _pct(hw_wall, total_for_pct),
                "hw_compute_cycles": int(stats.hw_cycles),
                "hw_compute_pct": _pct(int(stats.hw_cycles), total_for_pct),
                "dispatch_overhead_cycles": hw_dispatch_overhead,
                "dispatch_overhead_pct": _pct(hw_dispatch_overhead, total_for_pct),
                "hw_stall_cycles": int(stats.hw_stall_cycles),
                "tile_dispatches": int(stats.tile_dispatches),
                "hw_layers": int(stats.hw_layers),
            },
            "cpu_fallback": {
                "cycles": int(stats.cpu_op_cycles),
                "pct_total": _pct(int(stats.cpu_op_cycles), total_for_pct),
                "cpu_layers": derived_cpu_layers,
                "cpu_layers_raw_runtime": raw_cpu_layers,
                "alias_layers": derived_alias_layers,
                "counter_note": (
                    "~1 cycle per CPU call in host SW-HAL read-cycle stub; host-model estimate only, "
                    "not a performance characterization"
                ),
            },
            "im2col_prepass": {
                "cycles": int(stats.im2col_cycles),
                "pct_total": _pct(int(stats.im2col_cycles), total_for_pct),
            },
            "compact_rows": {
                "cycles": int(stats.compact_cycles),
                "pct_total": _pct(int(stats.compact_cycles), total_for_pct),
            },
            "cache_sync": {
                "cycles": int(stats.cache_sync_cycles),
                "pct_total": _pct(int(stats.cache_sync_cycles), total_for_pct),
                "count": int(stats.cache_sync_count),
                "hal_cache_flushes": int(hal_perf.cache_flushes),
            },
            "staging_copy": {
                "cycles": int(stats.io_copy_cycles),
                "pct_total": _pct(int(stats.io_copy_cycles), total_for_pct),
                "input_bytes": int(hdr.input_bytes),
                "input_storage_bytes": input_storage_bytes,
                "input_prepack_required": bool(input_prepack_required),
                "input_prepack_kind": input_prepack_kind,
                "input_prepack_kind_name": IO_PREPACK_KIND_NAMES.get(input_prepack_kind, f"PREPACK_{input_prepack_kind}"),
                "output_bytes": int(hdr.output_bytes),
                "note": (
                    "raw litenpu_runtime.c input/output arena copy cycles (package ABI v5 input prepack "
                    "row copy + zero-fill is included in io_copy_cycles when required)"
                ),
            },
            "other_runtime_control": {
                "cycles": other,
                "pct_total": _pct(other, total_for_pct),
                "note": "residual total_cycles minus accounted runtime phase buckets",
            },
        }
        for _phase_bucket in phase_cycles.values():
            _phase_bucket["host_model_estimated"] = True
            _phase_bucket["cycle_source"] = "litenpu_hal_sw.c deterministic host model"

        # Per-layer profiles with all CLayerProf fields (including cache_sync_cycles)
        # and explicit field mapping by index (layer_prof aligns with lowered layers).
        layer_profs: list[dict[str, Any]] = []
        n_prof = min(int(stats.profiled_layers), prof_cap)
        for i in range(n_prof):
            p = prof_arr[i]
            lp = {
                "index": i,
                "total_cycles": int(p.total_cycles),
                "hw_cycles": int(p.hw_cycles),
                "hw_stall_cycles": int(p.hw_stall_cycles),
                "im2col_cycles": int(p.im2col_cycles),
                "compact_cycles": int(p.compact_cycles),
                "cpu_op_cycles": int(p.cpu_op_cycles),
                "cache_sync_cycles": int(p.cache_sync_cycles),
                "tile_dispatches": int(p.tile_dispatches),
                "pct_total_run": _pct(int(p.total_cycles), total_for_pct),
            }
            layer_profs.append(lp)

        out_arr = np.frombuffer(out_buf.read_bytes(int(hdr.output_bytes), 0), dtype=out_np_dt).copy()

        result.update({
            "available": True,
            "stats": {
                **raw_stats,
                "phase_percent_of_total": {
                    "hw_dispatch": _pct(hw_wall, total_for_pct),
                    "hw_compute": _pct(int(stats.hw_cycles), total_for_pct),
                    "hw_stall": _pct(int(stats.hw_stall_cycles), int(stats.hw_cycles)),
                    "cpu_fallback": _pct(int(stats.cpu_op_cycles), total_for_pct),
                    "im2col_prepass": _pct(int(stats.im2col_cycles), total_for_pct),
                    "compact_rows": _pct(int(stats.compact_cycles), total_for_pct),
                    "cache_sync": _pct(int(stats.cache_sync_cycles), total_for_pct),
                    "staging_copy": _pct(int(stats.io_copy_cycles), total_for_pct),
                    "other_runtime_control": _pct(other, total_for_pct),
                },
                "pct_denominator_cycles": int(total_for_pct),
            },
            "phase_cycles": phase_cycles,
            "cycle_model": {
                "source": "host SW-HAL deterministic model (software/src/litenpu_hal_sw.c)",
                "host_model_estimated": True,
                "total_cycles_semantics": (
                    "normalized denominator=max(raw_coarse_total, accounted_phase_buckets, hw_cycles); "
                    "raw coarse value preserved in stats.total_cycles_raw_coarse"
                ),
                "gemm_m_dimension": (
                    "uses descriptor logical eff_m (m_valid) per tile, not padded tile_m; "
                    "structural padded_ops/padded_ratio are authoritative for M-tile padding waste"
                ),
                "small_phase_caveat": (
                    "SW-HAL read_cycles32 stub advances ~1 cycle per call, so CPU fallback/"
                    "im2col_prepass/compact_rows/cache_sync counters can read ~1 cycle per runtime "
                    "call and under-model those costs; percentages are host-model estimates only"
                ),
                "alias_counting_note": (
                    "stats.cpu_layers is derived as actual CPU fallback from the runner plan; "
                    "runtime raw cpu_layers (which also counts in-place alias layers) is preserved "
                    "as cpu_layers_raw_runtime and alias_layers is reported separately"
                ),
                "counts": {
                    "pure_hw_layers": derived_pure_hw_layers,
                    "hybrid_layers": derived_hybrid_layers,
                    "hw_layers_incl_hybrid": derived_hw_layers,
                    "cpu_fallback_layers": derived_cpu_layers,
                    "alias_layers": derived_alias_layers,
                    "cpu_layers_raw_runtime": raw_cpu_layers,
                },
            },
            "layer_profile": layer_profs,
            "hal_perf": {
                "hw_cycles": int(hal_perf.hw_cycles),
                "hw_stall_cycles": int(hal_perf.hw_stall_cycles),
                "tile_dispatches": int(hal_perf.tile_dispatches),
                "cache_flushes": int(hal_perf.cache_flushes),
            },
            "timings_host_only": {
                "label": "host_wall_timing_only",
                "init_wall_ns": init_wall_ns,
                "run_wall_ns": run_wall_ns,
                "init_wall_ms": round(init_wall_ns / 1e6, 6),
                "run_wall_ms": round(run_wall_ns / 1e6, 6),
            },
            "init_wall_ns": init_wall_ns,
            "run_wall_ns": run_wall_ns,
            "arena_bytes": int(hdr.arena_bytes),
            "input_prepack": {
                "required": input_prepack_required,
                "kind": input_prepack_kind,
                "kind_name": IO_PREPACK_KIND_NAMES.get(input_prepack_kind, f"PREPACK_{input_prepack_kind}"),
                "logical_bytes": int(hdr.input_bytes),
                "storage_bytes": input_storage_bytes,
            },
            "package_bytes": int(len(compiled.pkg_bytes)),
            "output_preview": {
                "shape": [int(v) for v in out_arr.shape],
                "dtype": str(out_arr.dtype),
                "bytes": int(out_arr.nbytes),
                "min": int(out_arr.min()) if out_arr.size else None,
                "max": int(out_arr.max()) if out_arr.size else None,
                "mean": round(float(out_arr.mean().astype(np.float64)), 6) if out_arr.size else None,
            },
        })

        # Optional numerics checks against fast reference tiers.
        checks: dict[str, Any] = {}
        if verify_emulator:
            try:
                t0 = time.perf_counter()
                emu = GoldenTileEmulator(compiled.pkg_bytes, hw_config=hw_config)
                emu_out = emu.run(q_in, max_k_chunk=(max_k_chunk if max_k_chunk > 0 else 65536))
                emu_np = np.asarray(emu_out, dtype=out_np_dt).reshape(-1).copy()
                checks["emulator"] = {
                    **_result_diff(emu_np, out_arr),
                    "host_wall_s": round(time.perf_counter() - t0, 6),
                }
            except Exception as exc:  # noqa: BLE001
                checks["emulator"] = {"available": False, "error": f"{type(exc).__name__}: {exc}"}
        if verify_ir:
            try:
                t0 = time.perf_counter()
                ir_q, _ = run_ir_reference(compiled, generate_distribution_sample(
                    distribution,
                    tuple(int(v) for v in gir.input_nchw_shape),
                    float(gir.input_scale),
                    int(gir.input_zp),
                    gir.input_dtype,
                    seed=int(seed),
                ).x_fp32)
                checks["ir"] = {
                    **_result_diff(ir_q, out_arr),
                    "host_wall_s": round(time.perf_counter() - t0, 6),
                }
            except Exception as exc:  # noqa: BLE001
                checks["ir"] = {"available": False, "error": f"{type(exc).__name__}: {exc}"}
        if checks:
            result["accuracy_checks"] = checks
        # Remove raw fields that are folded into timings_host_only to keep JSON tidy? Keep aliases absent.
        result.pop("init_wall_ns", None)
        result.pop("run_wall_ns", None)
        return result
    except Exception as exc:  # noqa: BLE001
        result["error"] = f"{type(exc).__name__}: {exc}"
        return result


__all__ = [
    "CHalPerf",
    "make_quantized_sample",
    "profile_c_sw",
]
