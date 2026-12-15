#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Orchestration pipeline: compile -> structure -> c_sw -> adapters -> driver probe.

Produces the normalized ``litenpu.profiling.v1`` profile dictionary rendered by
:mod:`test.profiling.report` and consumed by family agents.
"""

from __future__ import annotations

from pathlib import Path
import time
import traceback
from typing import Any

from litenpu.common import HWFeature, get_build_dir
from litenpu.compiler import GoldenTileEmulator

from test.profiling import SCHEMA_VERSION
from test.profiling.adapter_analysis import analyze_adapters, analyze_driver_static
from test.profiling.baremetal_analysis import analyze_baremetal
from test.profiling.baremetal_runner_probe import run_baremetal_runner_probe as run_host_baremetal_runner_probe
from test.profiling.c_sw import make_quantized_sample, profile_c_sw
from test.profiling.catalog import (
    ModelEntry,
    build_hw_config,
    normalize_config_name,
    repo_root,
    resolve_onnx_path,
)
from test.profiling.driver_probe import run_driver_probe
from test.profiling.findings import make_finding
from test.profiling.report import to_jsonable, utc_now_iso
from test.profiling.structural import compile_entry, profile_structure


def _ms_from_ns(ns: int | float | None) -> float | None:
    if ns is None:
        return None
    return round(float(ns) / 1e6, 6)


def _build_phases(
    *,
    compiled,
    structure: dict[str, Any],
    cfg,
    c_sw: dict[str, Any],
    adapter: dict[str, Any],
    driver_static: dict[str, Any],
    probe: dict[str, Any],
    baremetal: dict[str, Any] | None = None,
) -> dict[str, Any]:
    comp = structure["compile"]
    boundary = adapter.get("boundary_io", {}) if isinstance(adapter, dict) else {}
    lt = boundary.get("layout_transpose", {}) if isinstance(boundary, dict) else {}
    fb = boundary.get("fp32_boundary", {}) if isinstance(boundary, dict) else {}
    wq = comp.get("weight_quant", {})
    c_sw_ok = bool(c_sw.get("available"))
    stats = c_sw.get("stats", {}) if c_sw_ok else {}
    pc = c_sw.get("phase_cycles", {}) if c_sw_ok else {}
    th = c_sw.get("timings_host_only", {}) if c_sw_ok else {}

    probe_ok = bool(probe.get("available")) if isinstance(probe, dict) else False
    probe_runs = list(probe.get("runs", [])) if isinstance(probe, dict) else []
    probe_success_runs = [r for r in probe_runs if int(r.get("rc", 1)) == 0]
    probe_last = probe_success_runs[-1] if probe_success_runs else None
    probe_derived = (
        (probe_last.get("derived") or {}) if probe_last else
        (probe.get("derived") or {} if isinstance(probe, dict) else {})
    )
    probe_wraps = probe.get("process_wraps", {}) if probe_ok else {}
    probe_timing = probe.get("timing_ns_host_only", {}) if probe_ok else {}

    def _phase_cycles(name: str) -> dict[str, Any]:
        return pc.get(name, {}) if isinstance(pc, dict) else {}

    hw_phase = _phase_cycles("hw_dispatch")
    cpu_phase = _phase_cycles("cpu_fallback")
    im2col_phase = _phase_cycles("im2col_prepass")
    compact_phase = _phase_cycles("compact_rows")
    sync_phase = _phase_cycles("cache_sync")
    staging_phase = _phase_cycles("staging_copy")

    phases: dict[str, Any] = {
        "load_verify": {
            "source": "c_sw_init_host_wall_only + static_package_meta",
            "available": c_sw_ok,
            "init_wall_ms": th.get("init_wall_ms"),
            "run_wall_ms": th.get("run_wall_ms"),
            "package_bytes": comp.get("pkg_bytes"),
            "package_layers": comp.get("num_layers"),
            "crc_and_caps_checked_in_init": True,
            "note": "HOST TIMING ONLY: Python wall time around litenpu_init/litenpu_run; c_sw cycle counter does not instrument init.",
        },
        "staging_copy": {
            "source": "c_sw_stats.io_copy_cycles + static_adapter_copy_estimate + host_mock_driver_probe",
            "available": bool(c_sw_ok or boundary),
            "cycles": staging_phase.get("cycles"),
            "pct_total": staging_phase.get("pct_total"),
            "runtime_input_bytes": comp.get("input_bytes"),
            "runtime_input_storage_bytes": comp.get("input_storage_bytes"),
            "input_prepack_required": comp.get("input_prepack_required"),
            "input_prepack": comp.get("input_prepack"),
            "runtime_output_bytes": comp.get("output_bytes"),
            "adapter_copy_pass_count": boundary.get("estimated_copy_pass_count"),
            "adapter_copy_bytes_total": boundary.get("estimated_copy_bytes_total"),
            "host_probe_other_boundary_wall_ms": _ms_from_ns(
                probe_derived.get("other_session_boundary_wall_ns")
            ) if probe_ok else None,
            "host_probe_bo_sync_wall_ms": _ms_from_ns(
                probe_derived.get("bo_sync_wall_ns")
            ) if probe_ok else None,
            "note": (
                "c_sw cycles cover raw litenpu_runtime input/output arena copies; adapter/session "
                "staging/layout/BO copies are estimated statically and optionally measured as host wall in driver_probe."
            ),
        },
        "layout_transpose": {
            "source": "static_io_analysis + host_mock_driver_probe",
            "available": bool(lt),
            "input_count": lt.get("input_count"),
            "output_count": lt.get("output_count"),
            "input_elements_total": lt.get("input_elements_total"),
            "output_elements_total": lt.get("output_elements_total"),
            "any_required": lt.get("any_required"),
            "host_probe_other_boundary_wall_ms": _ms_from_ns(
                probe_derived.get("other_session_boundary_wall_ns")
            ) if probe_ok else None,
            "note": (
                "Adapter LOGICAL views trigger scalar NCHW<->NHWC/NCL<->NLC transpose in "
                "driver/common/litenpu_session.c; static counts mirror sess_detect_layout_xform. "
                "Host probe residual includes layout transpose + staging copies + lock/cache."
            ),
        },
        "quant_dequant": {
            "source": "static_io_analysis + host_mock_driver_probe",
            "available": bool(fb),
            "quantize_inputs": fb.get("quantize_inputs"),
            "dequantize_outputs": fb.get("dequantize_outputs"),
            "any_required": fb.get("any_required"),
            "host_probe_quantize_wall_ms": _ms_from_ns(
                probe_derived.get("quantize_fp32_wall_ns")
            ) if probe_ok else None,
            "host_probe_dequantize_wall_ms": _ms_from_ns(
                probe_derived.get("dequantize_fp32_wall_ns")
            ) if probe_ok else None,
            "note": "Static counts assume FP32 framework boundaries for float QDQ models; host probe wall is HOST TIMING ONLY (mock://).",
        },
        "arena_bo": {
            "source": "compile_static + host_mock_driver_probe",
            "available": True,
            "arena_bytes": comp.get("arena_bytes"),
            "scratch_bytes": comp.get("scratch_bytes"),
            "onchip_bytes_used": comp.get("onchip_bytes_used"),
            "required_onchip_kb": comp.get("required_onchip_kb"),
            "weights_bytes": comp.get("weights_bytes"),
            "epilogue_bytes": comp.get("epilogue_bytes"),
            "host_probe_model_load_wall_ms": _ms_from_ns(probe_timing.get("model_load")) if probe_ok else None,
            "host_probe_session_create_wall_ms": _ms_from_ns(probe_timing.get("session_create")) if probe_ok else None,
            "host_probe_bo_alloc_calls": probe_wraps.get("bo_alloc_calls") if probe_ok else None,
            "host_probe_bo_alloc_bytes": probe_wraps.get("bo_alloc_bytes") if probe_ok else None,
            "host_probe_bo_alloc_wall_ms": _ms_from_ns(probe_wraps.get("bo_alloc_wall_ns")) if probe_ok else None,
            "note": "c_sw runtime uses caller-provided arena pointer (no BO allocator); BO allocation/sync timings only available in optional host mock driver probe.",
        },
        "weight_pack_unpack": {
            "source": "compile_static + host_mock_driver_probe",
            "available": True,
            "compile_elapsed_ms": round(float(comp.get("elapsed_s") or 0.0) * 1000.0, 6),
            "weights_bytes": comp.get("weights_bytes"),
            "epilogue_bytes": comp.get("epilogue_bytes"),
            "w4_layers": wq.get("w4_layers", 0),
            "group_quant_layers": wq.get("group_quant_layers", 0),
            "w4_runtime_mode": "online_hw_unpack" if wq.get("w4_layers", 0) else "none",
            "host_probe_model_load_wall_ms": _ms_from_ns(probe_timing.get("model_load")) if probe_ok else None,
            "note": "Weight tile packing happens at compile time; W4A8 weights are unpacked online by the HW unpacker (no runtime repack pass in c_sw). Host model_load wall includes BO weight/epilogue copy.",
        },
        "hw_dispatch": {
            "source": "c_sw_stats",
            "available": c_sw_ok,
            "cycles": hw_phase.get("cycles"),
            "pct_total": hw_phase.get("pct_total"),
            "hw_compute_cycles": hw_phase.get("hw_compute_cycles"),
            "dispatch_overhead_cycles": hw_phase.get("dispatch_overhead_cycles"),
            "hw_stall_cycles": hw_phase.get("hw_stall_cycles"),
            "tile_dispatches": hw_phase.get("tile_dispatches"),
            "hw_layers": hw_phase.get("hw_layers"),
            "note": "c_sw simulated cycles; hw_dispatch bucket = hw_wall_cycles (compute + submit bookkeeping).",
        },
        "cpu_fallback": {
            "source": "c_sw_stats + static_compile_plan",
            "available": c_sw_ok,
            "cycles": cpu_phase.get("cycles"),
            "pct_total": cpu_phase.get("pct_total"),
            "runtime_cpu_layers": cpu_phase.get("cpu_layers"),
            "runner_cpu_fallback_layers": comp.get("cpu_fallback_layers"),
            "static_hybrid_layers": comp.get("hybrid_layers"),
        },
        "im2col_prepass": {
            "source": "c_sw_stats + static_compile_plan",
            "available": c_sw_ok,
            "cycles": im2col_phase.get("cycles"),
            "pct_total": im2col_phase.get("pct_total"),
            "static_im2col_needed_layers": wq.get("im2col_needed_layers", 0),
        },
        "compact_rows": {
            "source": "c_sw_stats",
            "available": c_sw_ok,
            "cycles": compact_phase.get("cycles"),
            "pct_total": compact_phase.get("pct_total"),
        },
        "cache_sync": {
            "source": "c_sw_stats",
            "available": c_sw_ok,
            "cycles": sync_phase.get("cycles"),
            "pct_total": sync_phase.get("pct_total"),
            "count": sync_phase.get("count"),
            "hal_cache_flushes": sync_phase.get("hal_cache_flushes"),
        },
        "submit_wait": {
            "source": "c_sw_stats.dispatch_overhead + static_runner_plan + host_mock_driver_probe",
            "available": c_sw_ok,
            "cycles": hw_phase.get("dispatch_overhead_cycles"),
            "pct_total": hw_phase.get("dispatch_overhead_pct"),
            "pct_total_basis": "dispatch_overhead_cycles / c_sw.stats.pct_denominator_cycles",
            "c_sw_hw_wall_cycles": hw_phase.get("cycles"),
            "c_sw_hw_dispatch_pct": hw_phase.get("pct_total"),
            "hw_submission_estimate": comp.get("hw_submission_estimate"),
            "num_steps": comp.get("num_steps"),
            "hw_segments": comp.get("hw_segments"),
            "hybrid_steps": comp.get("hybrid_steps"),
            "runner_execution_wall_ms": _ms_from_ns(probe_derived.get("runner_execution_wall_ns")) if probe_ok else None,
            "session_run_wall_ms": _ms_from_ns(probe_derived.get("session_run_wall_ns")) if probe_ok else None,
            "note": (
                "SW-HAL cannot separately measure host wait time; cycles/pct_total cover only coarse "
                "dispatch bookkeeping (hw_wall_cycles - hw_cycles) using the same c_sw denominator. "
                "Host probe wall split is HOST TIMING ONLY."
            ),
        },
        "c_sw_runtime": c_sw,
    }
    if probe and (probe.get("available") or probe.get("kind")):
        dp = dict(probe)
        bo_summary = probe.get("bo_alloc_summary")
        if not isinstance(bo_summary, dict):
            pw = probe.get("process_wraps", {}) if isinstance(probe.get("process_wraps"), dict) else {}
            bo_summary = {
                "calls": int(pw.get("bo_alloc_calls", 0) or 0),
                "bytes": int(pw.get("bo_alloc_bytes", 0) or 0),
                "wall_ns": int(pw.get("bo_alloc_wall_ns", 0) or 0),
                "bytes_by_partition": dict(pw.get("bo_alloc_bytes_by_partition", {}) or {}),
            }
        dp["bo_alloc_summary"] = bo_summary
        dp["bo_alloc_calls"] = bo_summary.get("calls")
        dp["bo_alloc_bytes"] = bo_summary.get("bytes")
        dp["bo_alloc_bytes_by_partition"] = bo_summary.get("bytes_by_partition", {})
        dp["successful_runs"] = int(probe.get("successful_runs", len(probe_success_runs)) or 0)
        dp["failed_runs"] = int(probe.get("failed_runs", len(probe_runs) - len(probe_success_runs)) or 0)
        dp["all_runs_failed"] = bool(probe.get("all_runs_failed", bool(probe_runs) and not probe_success_runs))
        dp["partial_run_failure"] = bool(probe.get("partial_run_failure", False))
        phases["driver_probe"] = dp
    if baremetal and isinstance(baremetal, dict):
        bm_static = baremetal.get("static_audit", {}) if isinstance(baremetal.get("static_audit"), dict) else {}
        bm_cross = baremetal.get("cross_compile_audit", {}) if isinstance(baremetal.get("cross_compile_audit"), dict) else {}
        bm_model = baremetal.get("model_baremetal", {}) if isinstance(baremetal.get("model_baremetal"), dict) else {}
        bm_probe = baremetal.get("host_runner_probe", {}) if isinstance(baremetal.get("host_runner_probe"), dict) else {}
        main_static = bm_static.get("current_main_static", {}) if isinstance(bm_static.get("current_main_static"), dict) else {}
        shared_static = bm_static.get("shared_driver_common_static", {}) if isinstance(bm_static.get("shared_driver_common_static"), dict) else {}
        backend_static = bm_static.get("baremetal_backend_static", {}) if isinstance(bm_static.get("baremetal_backend_static"), dict) else {}
        main_markers = main_static.get("markers", {}) if isinstance(main_static.get("markers"), dict) else {}
        main_cfg = main_static.get("config", {}) if isinstance(main_static.get("config"), dict) else {}
        probe_run = (bm_probe.get("runner_run") or {}) if isinstance(bm_probe.get("runner_run"), dict) else {}
        probe_batch = (bm_probe.get("batch") or {}) if isinstance(bm_probe.get("batch"), dict) else {}
        probe_model = (bm_probe.get("model") or {}) if isinstance(bm_probe.get("model"), dict) else {}
        probes_tim = bm_probe.get("timings_host_only_ms", {}) if isinstance(bm_probe.get("timings_host_only_ms"), dict) else {}
        phases["baremetal_main_static"] = {
            "source": "static_current_baremetal_main_shared_common_backend_audit",
            "available": bool(bm_static),
            "main_c_bytes": (main_static.get("main_c") or {}).get("bytes"),
            "main_c_lines": (main_static.get("main_c") or {}).get("lines"),
            "phases": main_static.get("phases"),
            "wishbone_bridge": main_markers.get("phase3_wishbone_bridge"),
            "batch_run_bo": main_markers.get("phase3_batch_run_bo"),
            "double_buffering": main_markers.get("phase3_double_buffer_pingpong"),
            "doorbell_irq_wfi": main_markers.get("phase3_doorbell_irq_wfi"),
            "zero_copy_coherent_gate": main_markers.get("phase3_zero_copy_coherent_gate"),
            "zero_heap_main_c": main_markers.get("zero_heap_main_c"),
            "bridge_slots": main_cfg.get("bridge_slots"),
            "max_batches": main_cfg.get("max_batches"),
            "makefile_sets_profile_baremetal": main_static.get("makefile_sets_profile_baremetal"),
            "static_pool_macros": shared_static.get("macros_profile_baremetal"),
            "profile_baremetal_macros_ok": shared_static.get("profile_baremetal_macros_ok"),
            "runner_static_max_layers": shared_static.get("runner_static_max_layers"),
            "runner_static_max_io": shared_static.get("runner_static_max_io"),
            "runner_static_max_slots_baremetal": shared_static.get("runner_static_max_slots_baremetal_profile"),
            "static_profile_descriptor_buffer_aliasing_risk": shared_static.get("static_profile_descriptor_buffer_aliasing_risk"),
            "heap_path_descriptor_buffer_aliasing_risk": shared_static.get("heap_path_descriptor_buffer_aliasing_risk"),
            "descriptor_buffer_aliasing_risk": shared_static.get("descriptor_buffer_aliasing_risk"),
            "descriptor_buffer_aliasing_paths": shared_static.get("descriptor_buffer_aliasing_paths"),
            "backend_static_arena_allocator": backend_static.get("static_coalescing_arena_allocator"),
            "backend_default_bss_arena_bytes": backend_static.get("default_bss_arena_bytes"),
            "backend_high_dram_arena_bytes": backend_static.get("high_dram_arena_bytes"),
            "backend_max_alloc_blocks": backend_static.get("max_alloc_blocks"),
            "backend_cache_sync_path": backend_static.get("cache_sync_path"),
            "backend_wait_irq_path": backend_static.get("wait_irq_path"),
            "freestanding_lint_ok": (bm_static.get("freestanding_lint") or {}).get("ok"),
            "cross_compile_available": bool(bm_cross.get("available")),
            "cross_compile_ok": bm_cross.get("zero_heap_and_freestanding_ok"),
            "cross_compile_objects": bm_cross.get("compiled_objects"),
            "cross_compile_sources": bm_cross.get("source_count"),
            "out_of_scope_note": baremetal.get("out_of_scope_note"),
            "note": (
                "Current bare-metal main path static audit only; c_sw is a separate host software-tier "
                "harness (not LXSL firmware profiling)."
            ),
        }
        phases["baremetal_host_runner_probe"] = {
            "source": "host_mock_backend_baremetal_static_profile_driver_common_runner_probe",
            "available": bool(bm_probe.get("available")),
            "error": bm_probe.get("error"),
            "path_class": bm_probe.get("path_class", "current_baremetal_main"),
            "enable_hw_baking": bm_probe.get("enable_hw_baking"),
            "hw_baking_note": bm_probe.get("hw_baking_note"),
            "scheduler_pool_bytes": (bm_probe.get("static_profile") or {}).get("scheduler_pool_bytes"),
            "scheduler_pool_within_16k": (bm_probe.get("static_profile") or {}).get("scheduler_pool_within_16k"),
            "scheduler_pool_scope": (bm_probe.get("static_profile") or {}).get("scheduler_pool_scope"),
            "static_slots_enforced": (bm_probe.get("static_profile") or {}).get("static_slots_enforced"),
            "shared_model_buffer_load_ok": (bm_probe.get("shared_model_buffer_load") or {}).get("ok"),
            "input_bytes": probe_model.get("input_bytes"),
            "output_bytes": probe_model.get("output_bytes"),
            "runner_run_0ulp": (probe_run.get("gold_check") or {}).get("match"),
            "runner_run_mismatches": (probe_run.get("gold_check") or {}).get("mismatches"),
            "batch_0ulp": (probe_batch.get("gold_check") or {}).get("match"),
            "batch_mismatches": (probe_batch.get("gold_check") or {}).get("mismatches"),
            "batch_size": probe_batch.get("batch_size"),
            "dma_coherent_flag": probe_batch.get("dma_coherent_flag"),
            "host_probe_open_wall_ms": probes_tim.get("open"),
            "host_probe_runner_create_wall_ms": probes_tim.get("runner_create"),
            "host_probe_bo_alloc_wall_ms": probes_tim.get("bo_alloc"),
            "host_probe_bo_sync_wall_ms": probes_tim.get("bo_sync"),
            "host_probe_runner_run_wall_ms": probes_tim.get("runner_run"),
            "host_probe_batch_wall_ms": probes_tim.get("runner_run_batch_bo"),
            "timing_note": bm_probe.get("timing_note"),
            "note": (
                "HOST WALL-CLOCK ONLY on mock:// backend with LITENPU_PROFILE_BAREMETAL=1 static "
                "driver/common pools; backend_baremetal.c MMIO/cache/IRQ costs not included."
            ),
        }
    return phases


def _build_findings_ready(
    *,
    entry: ModelEntry,
    config_name: str,
    structure: dict[str, Any],
    c_sw: dict[str, Any],
    adapter: dict[str, Any],
    driver_static: dict[str, Any],
    phases: dict[str, Any],
    baremetal: dict[str, Any] | None = None,
) -> dict[str, Any]:
    comp = structure["compile"]
    layers = structure.get("layers", [])
    boundary = adapter.get("boundary_io", {}) if isinstance(adapter, dict) else {}
    part = adapter.get("partitioners", {}) if isinstance(adapter, dict) else {}
    part_summary = part.get("summary", {}) if isinstance(part, dict) else {}
    driver_plan = driver_static.get("runner_plan", {})
    direct_io = driver_static.get("direct_io_eligibility", {})
    probe = phases.get("driver_probe", {}) if isinstance(phases, dict) else {}
    probe_ok = bool(probe.get("available"))
    _probe_runs = list(probe.get("runs", [])) if isinstance(probe, dict) else []
    _probe_ok_runs = [r for r in _probe_runs if int(r.get("rc", 1)) == 0]
    probe_last = _probe_ok_runs[-1] if _probe_ok_runs else None
    probe_derived = (
        (probe_last.get("derived") or {}) if probe_last else
        (probe.get("derived") or {} if isinstance(probe, dict) else {})
    )
    probe_timing = probe.get("timing_ns_host_only", {}) if probe_ok else {}

    c_sw_ok = bool(c_sw.get("available"))
    stats = c_sw.get("stats", {}) if c_sw_ok else {}
    pct = stats.get("phase_percent_of_total", {}) if c_sw_ok else {}
    phase_cycles = c_sw.get("phase_cycles", {}) if c_sw_ok else {}
    top_layer = None
    if c_sw_ok and c_sw.get("layer_profile"):
        best = max(c_sw["layer_profile"], key=lambda r: int(r.get("total_cycles", 0)))
        best_idx = int(best.get("index", 0))
        meta = layers[best_idx] if 0 <= best_idx < len(layers) else {}
        top_layer = {
            "index": best_idx,
            "name": meta.get("name"),
            "op": meta.get("op"),
            "execution_class": meta.get("execution_class"),
            "total_cycles": int(best.get("total_cycles", 0)),
            "pct_total_run": best.get("pct_total_run"),
        }

    bm = baremetal if isinstance(baremetal, dict) else {}
    bm_model = bm.get("model_baremetal", {}) if isinstance(bm.get("model_baremetal"), dict) else {}
    bm_cross = bm.get("cross_compile_audit", {}) if isinstance(bm.get("cross_compile_audit"), dict) else {}
    bm_static = bm.get("static_audit", {}) if isinstance(bm.get("static_audit"), dict) else {}
    bm_probe = bm.get("host_runner_probe", {}) if isinstance(bm.get("host_runner_probe"), dict) else {}
    bm_main_static = bm_static.get("current_main_static", {}) if isinstance(bm_static.get("current_main_static"), dict) else {}
    bm_shared_static = bm_static.get("shared_driver_common_static", {}) if isinstance(bm_static.get("shared_driver_common_static"), dict) else {}
    bm_backend_static = bm_static.get("baremetal_backend_static", {}) if isinstance(bm_static.get("baremetal_backend_static"), dict) else {}
    bm_pools = (bm_model.get("static_pool_checks") or {}) if isinstance(bm_model, dict) else {}
    bm_probe_ok = bool(bm_probe.get("available"))
    bm_probe_run = (bm_probe.get("runner_run") or {}) if isinstance(bm_probe.get("runner_run"), dict) else {}
    bm_probe_batch = (bm_probe.get("batch") or {}) if isinstance(bm_probe.get("batch"), dict) else {}
    bm_probe_tim = bm_probe.get("timings_host_only_ms", {}) if isinstance(bm_probe.get("timings_host_only_ms"), dict) else {}

    metrics: dict[str, Any] = {
        "compile.num_layers": comp.get("num_layers"),
        "compile.hw_layers": comp.get("hw_layers"),
        "compile.pure_hw_layers": comp.get("pure_hw_layers"),
        "compile.hybrid_layers": comp.get("hybrid_layers"),
        "compile.cpu_fallback_layers": comp.get("cpu_fallback_layers"),
        "compile.alias_layers": comp.get("alias_layers"),
        "compile.num_steps": comp.get("num_steps"),
        "compile.hw_segments": comp.get("hw_segments"),
        "compile.hybrid_steps": comp.get("hybrid_steps"),
        "compile.cpu_steps": comp.get("cpu_steps"),
        "compile.hw_submission_estimate": comp.get("hw_submission_estimate"),
        "compile.pure_hw_single_seg": comp.get("pure_hw_single_seg"),
        "compile.logical_ops_per_inf": comp.get("logical_ops_per_inf"),
        "compile.padded_ops_per_inf": comp.get("padded_ops_per_inf"),
        "compile.padded_ratio": comp.get("padded_ratio"),
        "compile.boundary_ops_count": len(comp.get("boundary_ops", []) or []),
        "compile.arena_bytes": comp.get("arena_bytes"),
        "compile.input_prepack_required": comp.get("input_prepack_required"),
        "compile.input_storage_bytes": comp.get("input_storage_bytes"),
        "compile.weights_bytes": comp.get("weights_bytes"),
        "compile.epilogue_bytes": comp.get("epilogue_bytes"),
        "compile.pkg_bytes": comp.get("pkg_bytes"),
        "compile.w4_layers": (comp.get("weight_quant") or {}).get("w4_layers"),
        "compile.group_quant_layers": (comp.get("weight_quant") or {}).get("group_quant_layers"),
        "compile.asym_weight_zp_layers": (comp.get("weight_quant") or {}).get("asym_weight_zp_layers"),
        "compile.fused_lut_layers": (comp.get("weight_quant") or {}).get("fused_lut_layers"),
        "compile.spatial_im2col_layers": (comp.get("weight_quant") or {}).get("spatial_im2col_layers"),
        "compile.cpu_fallback_reasons": comp.get("cpu_fallback_reasons", {}),
        "compile.hybrid_reasons": comp.get("hybrid_reasons", {}),
        "c_sw.available": c_sw_ok,
        "c_sw.total_cycles": stats.get("total_cycles"),
        "c_sw.total_cycles_raw_coarse": stats.get("total_cycles_raw_coarse"),
        "c_sw.hw_cycles": stats.get("hw_cycles"),
        "c_sw.pure_hw_layers": stats.get("pure_hw_layers"),
        "c_sw.hybrid_layers": stats.get("hybrid_layers"),
        "c_sw.cpu_layers": stats.get("cpu_layers"),
        "c_sw.alias_layers": stats.get("alias_layers"),
        "c_sw.cpu_layers_raw_runtime": stats.get("cpu_layers_raw_runtime"),
        "c_sw.host_model_estimated": stats.get("host_model_estimated"),
        "c_sw.hw_dispatch_pct": pct.get("hw_dispatch"),
        "c_sw.cpu_fallback_cycles": stats.get("cpu_op_cycles"),
        "c_sw.cpu_fallback_pct": pct.get("cpu_fallback"),
        "c_sw.im2col_cycles": stats.get("im2col_cycles"),
        "c_sw.im2col_pct": pct.get("im2col_prepass"),
        "c_sw.compact_cycles": stats.get("compact_cycles"),
        "c_sw.compact_pct": pct.get("compact_rows"),
        "c_sw.cache_sync_cycles": stats.get("cache_sync_cycles"),
        "c_sw.cache_sync_pct": pct.get("cache_sync"),
        "c_sw.io_copy_cycles": stats.get("io_copy_cycles"),
        "c_sw.io_copy_pct": pct.get("staging_copy"),
        "c_sw.tile_dispatches": stats.get("tile_dispatches"),
        "c_sw.init_wall_ms_host_only": (c_sw.get("timings_host_only") or {}).get("init_wall_ms"),
        "c_sw.run_wall_ms_host_only": (c_sw.get("timings_host_only") or {}).get("run_wall_ms"),
        "c_sw.top_layer": top_layer,
        "adapter.ort_disabled_subgraphs": part_summary.get("disabled_subgraphs"),
        "adapter.ort_disabled_delegated_nodes_estimate": part_summary.get("disabled_delegated_nodes_estimate"),
        "adapter.ort_disabled_remaining_cpu_nodes": part_summary.get("disabled_remaining_cpu_nodes"),
        "adapter.ort_auto_cpu_subgraphs": part_summary.get("auto_cpu_subgraphs"),
        "adapter.ort_auto_cpu_remaining_cpu_nodes": part_summary.get("auto_cpu_remaining_cpu_nodes"),
        "adapter.layout_transpose_inputs": (boundary.get("layout_transpose") or {}).get("input_count"),
        "adapter.layout_transpose_outputs": (boundary.get("layout_transpose") or {}).get("output_count"),
        "adapter.fp32_quant_inputs": (boundary.get("fp32_boundary") or {}).get("quantize_inputs"),
        "adapter.fp32_dequant_outputs": (boundary.get("fp32_boundary") or {}).get("dequantize_outputs"),
        "adapter.estimated_copy_pass_count": boundary.get("estimated_copy_pass_count"),
        "adapter.estimated_copy_bytes_total": boundary.get("estimated_copy_bytes_total"),
        "driver.pure_hw_single_seg": driver_plan.get("pure_hw_single_seg"),
        "driver.num_steps": driver_plan.get("num_steps"),
        "driver.direct_in_static_eligible": direct_io.get("direct_in_static_eligible"),
        "driver.direct_out_static_eligible": direct_io.get("direct_out_static_eligible"),
        "driver_probe.available": probe_ok,
        "driver_probe.mode": probe.get("mode") if probe_ok else None,
        "driver_probe.successful_runs": probe.get("successful_runs") if isinstance(probe, dict) else None,
        "driver_probe.failed_runs": probe.get("failed_runs") if isinstance(probe, dict) else None,
        "driver_probe.all_runs_failed": probe.get("all_runs_failed") if isinstance(probe, dict) else None,
        "driver_probe.bo_alloc_calls": probe.get("bo_alloc_calls") if isinstance(probe, dict) else None,
        "driver_probe.bo_alloc_bytes": probe.get("bo_alloc_bytes") if isinstance(probe, dict) else None,
        "driver_probe.bo_alloc_bytes_by_partition": probe.get("bo_alloc_bytes_by_partition") if isinstance(probe, dict) else None,
        "driver_probe.model_load_wall_ms_host_only": _ms_from_ns(probe_timing.get("model_load")) if probe_ok else None,
        "driver_probe.session_create_wall_ms_host_only": _ms_from_ns(probe_timing.get("session_create")) if probe_ok else None,
        "driver_probe.session_run_wall_ms_host_only": _ms_from_ns(probe_derived.get("session_run_wall_ns")) if probe_ok else None,
        "driver_probe.runner_exec_wall_ms_host_only": _ms_from_ns(probe_derived.get("runner_execution_wall_ns")) if probe_ok else None,
        "driver_probe.quantize_wall_ms_host_only": _ms_from_ns(probe_derived.get("quantize_fp32_wall_ns")) if probe_ok else None,
        "driver_probe.dequantize_wall_ms_host_only": _ms_from_ns(probe_derived.get("dequantize_fp32_wall_ns")) if probe_ok else None,
        "driver_probe.other_boundary_wall_ms_host_only": _ms_from_ns(probe_derived.get("other_session_boundary_wall_ns")) if probe_ok else None,
        "baremetal.static_available": bool(bm_static),
        "baremetal.cross_compile_available": bool(bm_cross.get("available")),
        "baremetal.cross_compile_ok": bm_cross.get("zero_heap_and_freestanding_ok"),
        "baremetal.zero_malloc_lint_ok": (bm_static.get("freestanding_lint") or {}).get("ok"),
        "baremetal.current_main_c_bytes": (bm_main_static.get("main_c") or {}).get("bytes"),
        "baremetal.current_main_phases": bm_main_static.get("phases"),
        "baremetal.current_main_wishbone_bridge": (bm_main_static.get("markers") or {}).get("phase3_wishbone_bridge"),
        "baremetal.current_main_double_buffer": (bm_main_static.get("markers") or {}).get("phase3_double_buffer_pingpong"),
        "baremetal.current_main_zero_copy_gate": (bm_main_static.get("markers") or {}).get("phase3_zero_copy_coherent_gate"),
        "baremetal.current_main_bridge_slots": (bm_main_static.get("config") or {}).get("bridge_slots"),
        "baremetal.shared_static_profile_macros_ok": bm_shared_static.get("profile_baremetal_macros_ok"),
        "baremetal.static_profile_descriptor_buffer_aliasing_risk": bm_shared_static.get("static_profile_descriptor_buffer_aliasing_risk"),
        "baremetal.heap_path_descriptor_buffer_aliasing_risk": bm_shared_static.get("heap_path_descriptor_buffer_aliasing_risk"),
        "baremetal.descriptor_buffer_aliasing_risk": bm_shared_static.get("descriptor_buffer_aliasing_risk"),
        "baremetal.descriptor_buffer_aliasing_paths": bm_shared_static.get("descriptor_buffer_aliasing_paths"),
        "baremetal.configured_l2_size_bytes": (bm_model.get("configured_l2_size_bytes") if isinstance(bm_model, dict) else None),
        "baremetal.l2_cache_configured": (bm_model.get("l2_cache_configured") if isinstance(bm_model, dict) else None),
        "baremetal.backend_static_arena_allocator": bm_backend_static.get("static_coalescing_arena_allocator"),
        "baremetal.backend_default_bss_arena_bytes": bm_backend_static.get("default_bss_arena_bytes"),
        "baremetal.backend_max_alloc_blocks": bm_backend_static.get("max_alloc_blocks"),
        "baremetal.host_runner_probe_available": bm_probe_ok,
        "baremetal.host_runner_probe_enable_hw_baking": bm_probe.get("enable_hw_baking") if bm_probe_ok else None,
        "baremetal.host_runner_probe_runner_run_0ulp": (bm_probe_run.get("gold_check") or {}).get("match") if bm_probe_ok else None,
        "baremetal.host_runner_probe_batch_0ulp": (bm_probe_batch.get("gold_check") or {}).get("match") if bm_probe_ok else None,
        "baremetal.host_runner_probe_scheduler_pool_bytes": (bm_probe.get("static_profile") or {}).get("scheduler_pool_bytes") if bm_probe_ok else None,
        "baremetal.host_runner_probe_scheduler_pool_within_16k": (bm_probe.get("static_profile") or {}).get("scheduler_pool_within_16k") if bm_probe_ok else None,
        "baremetal.host_runner_probe_static_slots_enforced": (bm_probe.get("static_profile") or {}).get("static_slots_enforced") if bm_probe_ok else None,
        "baremetal.host_runner_probe_model_buffer_load_ok": (bm_probe.get("shared_model_buffer_load") or {}).get("ok") if bm_probe_ok else None,
        "baremetal.host_probe_runner_run_wall_ms_host_only": bm_probe_tim.get("runner_run") if bm_probe_ok else None,
        "baremetal.host_probe_batch_wall_ms_host_only": bm_probe_tim.get("runner_run_batch_bo") if bm_probe_ok else None,
        "baremetal.arena_bytes": bm_pools.get("arena_bytes"),
        "baremetal.arena_fits_default_backend_bss_fallback": bm_pools.get("arena_fits_default_backend_bss_fallback"),
        "baremetal.arena_fits_high_dram_path": bm_pools.get("arena_fits_high_dram_path"),
        "baremetal.layers_within_runner_static_max": bm_pools.get("layers_within_static_max"),
        "baremetal.io_within_runner_static_max": bm_pools.get("io_within_static_max"),
        "baremetal.baked_graph_descriptor_aliasing_risk_active": bm_pools.get("baked_graph_descriptor_aliasing_risk_active"),
    }

    hints: list[dict[str, Any]] = []
    common_ctx = {
        "model": entry.name,
        "family": entry.family,
        "config": config_name,
    }

    def _add_hint(**kwargs):
        try:
            hints.append(make_finding(**common_ctx, **kwargs))
        except Exception:
            pass

    # 1) Compiler/runtime boundary hint.
    if comp.get("cpu_fallback_layers", 0) > 0 or comp.get("hybrid_layers", 0) > 0 or not comp.get("pure_hw_single_seg"):
        evidence = [
            f"pure_hw_single_seg={comp.get('pure_hw_single_seg')}, num_steps={comp.get('num_steps')}, "
            f"hw_segments={comp.get('hw_segments')}, hybrid_steps={comp.get('hybrid_steps')}, "
            f"cpu_steps={comp.get('cpu_steps')}",
            f"cpu_fallback_layers={comp.get('cpu_fallback_layers')}, hybrid_layers={comp.get('hybrid_layers')}, "
            f"alias_layers={comp.get('alias_layers')}",
        ]
        for b in (comp.get("boundary_ops") or [])[:8]:
            evidence.append(
                f"L{b['index']} {b['name']} op={b['op']} exec={b['execution_class']} "
                f"reasons={','.join(b.get('reasons', []))}"
            )
        _add_hint(
            title=(
                f"Non-pure-HW execution plan: {comp.get('num_steps')} step(s), "
                f"{comp.get('cpu_fallback_layers')} CPU, {comp.get('hybrid_layers')} hybrid"
            ),
            layer="compiler_rtl_adjacent",
            necessity="should_fix",
            criticality="high" if (comp.get("cpu_fallback_layers", 0) > 0 or not comp.get("pure_hw_single_seg")) else "medium",
            summary=(
                "Compiled package is not a single pure-HW segment; boundary CPU/hybrid layers add "
                "sync/dispatch steps and prevent run_batch/async fast paths."
            ),
            evidence=evidence,
            metrics={
                "num_steps": comp.get("num_steps"),
                "cpu_fallback_layers": comp.get("cpu_fallback_layers"),
                "hybrid_layers": comp.get("hybrid_layers"),
                "alias_layers": comp.get("alias_layers"),
                "pure_hw_single_seg": comp.get("pure_hw_single_seg"),
                "cpu_fallback_reasons": comp.get("cpu_fallback_reasons", {}),
                "hybrid_reasons": comp.get("hybrid_reasons", {}),
            },
            recommendation=(
                "Eliminate compiler-inserted CPU/hybrid boundaries (entry channel pad, GAP/GEMM strided "
                "output, IM2COL_NEEDED GEMM) and/or optimize the general multi-step/fallback runtime path."
            ),
            tags=["compile-plan", "boundary", "auto_hint"],
            stack="shared",
            path_relevance="shared",
        )

    # 2) Adapter/session boundary copy/layout/quant hint.
    if boundary.get("estimated_copy_pass_count", 0) and (
        (boundary.get("layout_transpose") or {}).get("any_required") or
        (boundary.get("fp32_boundary") or {}).get("any_required") or
        boundary.get("estimated_copy_pass_count", 0) >= 3
    ):
        lt = boundary.get("layout_transpose", {})
        fb = boundary.get("fp32_boundary", {})
        _add_hint(
            title=(
                f"Adapter LOGICAL-view boundary uses {boundary.get('estimated_copy_pass_count')} "
                f"copy passes (layout in/out={lt.get('input_count')}/{lt.get('output_count')}, "
                f"FP32 quant/dequant={fb.get('quantize_inputs')}/{fb.get('dequantize_outputs')})"
            ),
            layer="runtime_adapter_code",
            component="onnxruntime",
            necessity="should_fix" if boundary.get("estimated_copy_pass_count", 0) >= 4 else "optional",
            criticality="high" if boundary.get("estimated_copy_pass_count", 0) >= 5 else "medium",
            summary=(
                "ORT/ET adapters pass LOGICAL host views without BO; the session stages, transposes "
                "and quantizes/dequantizes boundary tensors, causing a double copy on each call."
            ),
            evidence=[
                f"layout_xform input={lt.get('input_count')} output={lt.get('output_count')}; "
                f"elements in/out={lt.get('input_elements_total')}/{lt.get('output_elements_total')}",
                f"fp32 quantize_inputs={fb.get('quantize_inputs')}, dequantize_outputs={fb.get('dequantize_outputs')}",
                "estimated_copy_passes=" + "; ".join(
                    str(p.get("stage")) for p in boundary.get("estimated_copy_passes", [])
                ),
            ],
            metrics={
                "estimated_copy_pass_count": boundary.get("estimated_copy_pass_count"),
                "estimated_copy_bytes_total": boundary.get("estimated_copy_bytes_total"),
                "layout_transpose_inputs": lt.get("input_count"),
                "layout_transpose_outputs": lt.get("output_count"),
                "fp32_quant_inputs": fb.get("quantize_inputs"),
                "fp32_dequant_outputs": fb.get("dequantize_outputs"),
            },
            recommendation=(
                "Fuse layout transpose with quantize/dequantize, replace scalar nested loops with blocked "
                "transpose, remove session staging -> arena double copy, and/or expose zero-copy BO/IOBinding."
            ),
            tags=["adapter-boundary", "layout", "copy", "auto_hint"],
            stack="linux",
            path_relevance="linux",
        )

    # 3) Driver/common staging/copy hint when boundary work exists.
    if boundary.get("estimated_copy_pass_count", 0) >= 3:
        _add_hint(
            title="Session/runner host boundary staging & scalar layout/copy path",
            layer="shared_common_library",
            component="driver/common",
            necessity="should_fix" if boundary.get("estimated_copy_pass_count", 0) >= 4 else "optional",
            criticality="medium",
            summary=(
                "driver/common/litenpu_session.c performs scalar layout transforms and per-call FP32 "
                "quant/dequant plus staging allocation reuse; runner.c copies staging into arena and "
                "arena back to staging for host views."
            ),
            evidence=[
                f"session_layout_xform required (input={((boundary.get('layout_transpose') or {}).get('input_count'))}, "
                f"output={((boundary.get('layout_transpose') or {}).get('output_count'))})",
                f"estimated_copy_pass_count={boundary.get('estimated_copy_pass_count')}",
                "source patterns: scalar layout loops, staging_host cache, runner_input_memcpy_to_arena, runner_output_copy_from_arena",
            ],
            metrics={
                "estimated_copy_pass_count": boundary.get("estimated_copy_pass_count"),
                "estimated_copy_bytes_total": boundary.get("estimated_copy_bytes_total"),
            },
            recommendation=(
                "Implement blocked/fused layout+quant kernels and a direct staging->device path to avoid "
                "double copying for host LOGICAL views."
            ),
            tags=["driver-common", "staging", "layout", "auto_hint"],
            stack="linux",
            path_relevance="linux",
        )

    # 4) c_sw phase dominance hint(s) if any non-HW runtime phase is large.
    for phase_key, phase_label in (
        ("cpu_fallback", "cpu_op_cycles"),
        ("im2col_prepass", "im2col_cycles"),
        ("compact_rows", "compact_cycles"),
        ("cache_sync", "cache_sync_cycles"),
        ("staging_copy", "io_copy_cycles"),
    ):
        pval = pct.get(phase_key)
        if pval is not None and pval >= 5.0:
            cyc = (phase_stats := phase_cycles.get(phase_key, {})).get("cycles")
            _add_hint(
                title=f"c_sw phase `{phase_label}` is {pval}% of simulated runtime cycles",
                layer="shared_common_library",
                component="c_sw_host_runtime",
                necessity="should_fix" if pval >= 20.0 else "optional",
                criticality="high" if pval >= 20.0 else ("medium" if pval >= 10.0 else "low"),
                summary=(
                    f"Host C99 SW-HAL software-tier phase {phase_label} accounts for {cyc} simulated "
                    f"cycles ({pval}% of total) on the baseline sample. This is a host software-tier "
                    f"harness measurement, not LXSL firmware or current bare-metal main profiling."
                ),
                evidence=[f"c_sw.stats.{phase_label}={cyc}", f"phase_pct={pval}"],
                metrics=phase_stats if isinstance(phase_stats, dict) else {"cycles": cyc, "pct_total": pval},
                recommendation=(
                    "Attribute this cycle share to host software-tier runtime operations and compare "
                    "with current bare-metal main / Linux stack measurements before prioritizing."
                ),
                tags=["c_sw-phase", "host-software-tier", "auto_hint"],
                stack="shared",
                path_relevance="host_c_sw",
            )
            break

    # 5) Partitioner disabled-policy rejection hint.
    if isinstance(part, dict) and part.get("available"):
        dis = part.get("policies", {}).get("disabled", {})
        auto = part.get("policies", {}).get("auto_cpu", {})
        if dis.get("original_nodes", 0) > 0 and dis.get("custom_subgraphs", 0) == 0:
            chk = adapter.get("compiler_policy_cross_check", {}) if isinstance(adapter, dict) else {}
            blockers = chk.get("compiler_non_boundary_cpu_layers", []) if isinstance(chk, dict) else []
            ev = [
                f"disabled: subgraphs={dis.get('custom_subgraphs')}, remaining_cpu_nodes={dis.get('remaining_cpu_nodes_count')}",
                f"auto_cpu: subgraphs={auto.get('custom_subgraphs')}, delegated_nodes_est={auto.get('delegated_nodes_estimate')}",
                f"predicate_rejected_by_reason={dis.get('predicate_rejected_by_reason', {})}",
            ]
            for b in blockers[:6]:
                ev.append(f"compiler CPU blocker L{b['index']} {b['name']} ({b['op']}) reasons={b.get('reasons')}")
            _add_hint(
                title="ORT/ET `disabled` policy delegates zero subgraphs for this model",
                layer="runtime_adapter_code",
                component="onnxruntime",
                necessity="should_fix",
                criticality="medium",
                summary=(
                    "The partitioner could not extract an accepted subgraph under `disabled`; "
                    "either node-level predicate rejected ops or the compiled subgraph contains a "
                    "compiler-inserted CPU layer (e.g. entry channel PAD)."
                ),
                evidence=ev,
                metrics={
                    "disabled_subgraphs": dis.get("custom_subgraphs"),
                    "disabled_remaining_cpu_nodes": dis.get("remaining_cpu_nodes_count"),
                    "auto_cpu_subgraphs": auto.get("custom_subgraphs"),
                    "predicate_rejected_by_reason": dis.get("predicate_rejected_by_reason", {}),
                    "compiler_cpu_blockers": len(blockers),
                },
                recommendation=(
                    "Fix compiler boundary elimination/policy coverage (or add boundary pass support) "
                    "so `disabled` can delegate hardware-capable subgraphs without CPU fallback."
                ),
                tags=["adapter-partition", "disabled-policy", "auto_hint"],
                stack="linux",
                path_relevance="linux",
            )

    # 6) Host mock driver probe boundary cost hint (host wall timing only).
    if probe_ok and probe_derived:
        total_ns = int(probe_derived.get("session_run_wall_ns", 0))
        boundary_ns = (
            int(probe_derived.get("quantize_fp32_wall_ns", 0)) +
            int(probe_derived.get("dequantize_fp32_wall_ns", 0)) +
            int(probe_derived.get("other_session_boundary_wall_ns", 0))
        )
        if total_ns > 0 and boundary_ns > 0:
            ratio_pct = round(100.0 * boundary_ns / total_ns, 3)
            _add_hint(
                title=f"Host mock driver boundary overhead is {ratio_pct}% of session_run wall (host timing only)",
                layer="shared_common_library",
                component="driver/common",
                necessity="should_fix" if ratio_pct >= 5.0 else "optional",
                criticality="medium" if ratio_pct >= 5.0 else "low",
                summary=(
                    "Measured on driver mock:// backend with host wall-clock timers; runner execution "
                    "(including C mock tile emulation) dominates on compact proxies, boundary cost scales "
                    "with IO tensor sizes on real deployments."
                ),
                evidence=[
                    f"session_run_wall_ms={_ms_from_ns(total_ns)} (host wall)",
                    f"quantize_wall_ms={_ms_from_ns(probe_derived.get('quantize_fp32_wall_ns'))}",
                    f"dequantize_wall_ms={_ms_from_ns(probe_derived.get('dequantize_fp32_wall_ns'))}",
                    f"other_boundary_wall_ms={_ms_from_ns(probe_derived.get('other_session_boundary_wall_ns'))}",
                ],
                metrics={
                    "mode": probe.get("mode"),
                    "session_run_wall_ms_host_only": _ms_from_ns(total_ns),
                    "boundary_wall_ms_host_only": _ms_from_ns(boundary_ns),
                    "boundary_wall_pct_host_only": ratio_pct,
                },
                recommendation="Use larger/realistic IO tensors on host mock or measure on target before prioritizing boundary optimizations.",
                tags=["driver-probe", "host-wall-only", "auto_hint"],
                stack="linux",
                path_relevance="linux",
            )

    # 7) Current bare-metal main path hints (path_relevance=baremetal_main).
    if isinstance(bm, dict) and bm.get("available"):
        if bm_probe and not bm_probe_ok and not bm_probe.get("skipped"):
            _add_hint(
                title="Current bare-metal main host mock runner probe failed",
                layer="baremetal_specific_code",
                component="baremetal_main",
                stack="baremetal",
                path_relevance="baremetal_main",
                necessity="must_fix",
                criticality="high",
                summary=(
                    "Host mock baremetal static-profile probe (shared driver/common runner path) "
                    "reported an error or non-zero return code."
                ),
                evidence=[
                    f"error={bm_probe.get('error')}",
                    f"static_profile={bm_probe.get('static_profile')}",
                    f"shared_model_buffer_load={bm_probe.get('shared_model_buffer_load')}",
                ],
                metrics={
                    "available": bm_probe_ok,
                    "error": bm_probe.get("error"),
                },
                recommendation=(
                    "Inspect baremetal_runner_probe compile/runtime setup and shared driver/common static "
                    "pool constraints for this model geometry."
                ),
                tags=["baremetal", "current-baremetal-main", "host-mock", "auto_hint"],
            )
        if bm_probe_ok:
            run_match = (bm_probe_run.get("gold_check") or {}).get("match")
            batch_match = (bm_probe_batch.get("gold_check") or {}).get("match")
            if run_match is False or batch_match is False:
                _add_hint(
                    title="Host mock baremetal static-profile output mismatch vs GoldenTileEmulator",
                    layer="baremetal_specific_code",
                    component="baremetal_main",
                    stack="baremetal",
                    path_relevance="baremetal_main",
                    necessity="must_fix",
                    criticality="critical",
                    summary=(
                        "Shared driver/common runner path on host mock backend (LITENPU_PROFILE_BAREMETAL=1 "
                        "static pools, production default enable_hw_baking=true) did not match "
                        "GoldenTileEmulator 0-ULP."
                    ),
                    evidence=[
                        f"runner_run gold_check={bm_probe_run.get('gold_check')}",
                        f"batch gold_check={bm_probe_batch.get('gold_check')}",
                        f"model={bm_probe.get('model')}",
                    ],
                    metrics={
                        "runner_run_0ulp": run_match,
                        "batch_0ulp": batch_match,
                        "enable_hw_baking": bm_probe.get("enable_hw_baking"),
                    },
                    recommendation=(
                        "Reproduce on the runner path with production default enable_hw_baking=true and inspect "
                        "the static pool/mock tile execution path before relying on baked graphs in bare-metal builds."
                    ),
                    tags=["baremetal", "current-baremetal-main", "host-mock", "0ulp", "auto_hint"],
                )
        alias_active = bool(
            bm_pools.get("baked_graph_descriptor_aliasing_risk_active") or
            (bm_shared_static.get("descriptor_buffer_aliasing_risk") and bm_pools.get("hybrid_layers", 0) > 0)
        )
        if alias_active:
            _add_hint(
                title=(
                    "Shared descriptor buffer aliases baked graphs and hybrid streaming "
                    "(static bare-metal + heap/Linux paths)"
                ),
                layer="shared_common_library",
                component="driver/common",
                stack="baremetal",
                path_relevance="baremetal_main",
                necessity="must_fix",
                criticality="high",
                summary=(
                    "Shared driver/common/litenpu_runner.c stores baked HW graph descriptors in "
                    "runner->desc_buf (static g_static_runner_descs, caller static buffer, or heap "
                    "r->heap_descs on Linux/host) while runtime/hybrid streaming must use disjoint "
                    "scratch (runner->stream_desc_buf). If stream emission reuses runner->desc_buf, "
                    "hybrid layers or repeated runs overwrite baked graph descriptors when default "
                    "enable_hw_baking=true on static bare-metal and heap/Linux paths."
                ),
                evidence=[
                    f"hybrid_layers={bm_pools.get('hybrid_layers')}",
                    f"descriptor_buffer_aliasing_paths={bm_shared_static.get('descriptor_buffer_aliasing_paths')}",
                    f"static_profile_descriptor_buffer_aliasing_risk={bm_shared_static.get('static_profile_descriptor_buffer_aliasing_risk')}",
                    f"heap_path_descriptor_buffer_aliasing_risk={bm_shared_static.get('heap_path_descriptor_buffer_aliasing_risk')}",
                    f"host_mock_probe_enable_hw_baking={bm_probe.get('enable_hw_baking')}",
                    f"host_mock_probe_runner_run_0ulp={(bm_probe_run.get('gold_check') or {}).get('match')}",
                ],
                locations=[
                    "driver/common/litenpu_runner.c (g_static_runner_descs / heap_descs / baked graph descriptors)",
                    "driver/common/litenpu_runner.c (runner_exec_hybrid_layer stream descriptor buffer)",
                ],
                metrics={
                    "hybrid_layers": bm_pools.get("hybrid_layers"),
                    "enable_hw_baking_default": True,
                    "descriptor_buffer_aliasing_risk": True,
                    "descriptor_buffer_aliasing_paths": bm_shared_static.get("descriptor_buffer_aliasing_paths"),
                },
                recommendation=(
                    "Keep baked graph descriptors and stream/hybrid emission scratch in disjoint buffers "
                    "on both static and heap paths; add repeated-run/batch 0-ULP coverage with baking enabled."
                ),
                tags=["baremetal", "current-baremetal-main", "driver-common", "descriptor-buffer", "auto_hint"],
            )
        if not bm_pools.get("arena_fits_default_backend_bss_fallback", True) or not bm_pools.get("layers_within_static_max", True) or not bm_pools.get("io_within_static_max", True):
            _add_hint(
                title="Model exceeds current bare-metal main default static arena/pool bounds",
                layer="baremetal_specific_code",
                component="driver/backends_baremetal",
                stack="baremetal",
                path_relevance="baremetal_main",
                necessity="must_fix",
                criticality="high",
                summary=(
                    "Model arena/layer/IO requirements exceed default backend_baremetal static arena "
                    "or driver/common LITENPU_PROFILE_BAREMETAL runner static bounds; requires high-DRAM "
                    "arena layout (demo/baremetal/main.c configures one on >=32 MiB boards) or custom pools."
                ),
                evidence=[
                    f"arena_bytes={bm_pools.get('arena_bytes')} vs default BSS fallback={bm_pools.get('backend_default_bss_arena_bytes')}",
                    f"layers={bm_pools.get('num_layers')} <= {bm_pools.get('runner_static_max_layers')}: {bm_pools.get('layers_within_static_max')}",
                    f"IO within {bm_pools.get('runner_static_max_io')}: {bm_pools.get('io_within_static_max')}",
                ],
                metrics=bm_pools,
                recommendation="Use demo/baremetal/main.c high-DRAM DDR arena placement / custom static pools or shrink model arena footprint.",
                tags=["baremetal", "current-baremetal-main", "static-pool", "arena", "auto_hint"],
            )
        if bm_cross.get("available") and not bm_cross.get("zero_heap_and_freestanding_ok", True):
            _add_hint(
                title="RV32 freestanding current bare-metal shared stack cross-compile audit failed",
                layer="shared_common_library",
                component="driver/common",
                stack="baremetal",
                path_relevance="baremetal_main",
                necessity="must_fix",
                criticality="high",
                summary=(
                    "Cached RV32 freestanding compile of driver/common + backend_baremetal.c under "
                    "LITENPU_PROFILE_BAREMETAL=1 found warnings/errors or forbidden heap/libc symbols."
                ),
                evidence=[
                    f"failed_compiles={len(bm_cross.get('failed_compiles') or [])}",
                    f"forbidden_undefined_symbols={bm_cross.get('forbidden_undefined_symbols')}",
                ],
                metrics={
                    "failed_compiles": len(bm_cross.get("failed_compiles") or []),
                    "forbidden_undefined_symbols": bm_cross.get("forbidden_undefined_symbols"),
                },
                recommendation="Fix freestanding build violation before bare-metal deployment.",
                tags=["baremetal", "current-baremetal-main", "cross-compile", "freestanding", "auto_hint"],
            )

    return {
        "metrics": to_jsonable(metrics),
        "hints": hints,
        "attribution_guide": {
            "software_layers": [
                "kernel_driver", "shared_common_library", "linux_specific_library",
                "baremetal_specific_code", "runtime_adapter_code", "demo",
                "compiler_rtl_adjacent",
            ],
            "layer_notes": {
                "kernel_driver": "Linux kernel driver ONLY (driver/kernel); bare-metal has no kernel driver; path_relevance=linux",
                "shared_common_library": "Shared driver/common (session/runner/BO/cmd/scheduler/CPU fallback) + c_sw_host_runtime host software-tier harness only (path_relevance=shared or host_c_sw)",
                "linux_specific_library": "Linux backends/platform/file-IO: backend_npu_dev.c, backend_linux_uio.c, backend_pcie.c, linux_platform.c, linux_file_io.c (path_relevance=linux)",
                "baremetal_specific_code": "Current bare-metal main (demo/baremetal/main.c), backend_baremetal.c, baremetal_hal (path_relevance=baremetal_main)",
                "runtime_adapter_code": "ORT/ExecuTorch host framework adapters (Linux path; path_relevance=linux)",
                "demo": "low-priority demo/feeder helpers (path_relevance=shared)",
                "compiler_rtl_adjacent": "compiler/lowering/packer diagnostics + adjacent RTL (path_relevance=shared)",
            },
            "components": {
                "kernel_driver": ["driver/kernel"],
                "shared_common_library": ["driver/common", "c_sw_host_runtime"],
                "linux_specific_library": ["driver/backends_linux", "driver/platform_linux"],
                "baremetal_specific_code": ["driver/backends_baremetal", "baremetal_main", "baremetal_hal"],
                "runtime_adapter_code": ["onnxruntime", "executorch"],
            },
            "path_relevance": ["linux", "baremetal_main", "legacy_lxsl", "host_c_sw", "shared"],
            "path_relevance_note": "legacy_lxsl is reserved/out-of-scope; LXSL legacy scheduler/firmware is excluded because current bare-metal main does not use it",
            "c_sw_note": "c_sw is a host software-tier C99 SW-HAL harness (not LXSL firmware profiling and not current bare-metal main)",
            "stack_scope": ["linux", "baremetal", "shared", "unknown"],
            "necessity": ["must_fix", "should_fix", "optional"],
            "criticality": ["critical", "high", "medium", "low"],
            "finding_helpers": "test.profiling.findings.make_finding / emit_findings",
        },
    }


def profile_one(
    entry: ModelEntry,
    *,
    config: str = "baseline",
    features: HWFeature | int | str | None = None,
    artifact_dir: str | Path | None = None,
    save_artifacts: bool = True,
    run_c_sw: bool = True,
    run_adapter: bool = True,
    run_adapter_partition: bool = True,
    run_baremetal: bool = True,
    run_baremetal_runner_probe: bool = True,
    run_baremetal_cross_check: bool = True,
    run_driver_probe_enabled: bool = False,
    driver_probe_mode: str = "logical_fp32",
    driver_probe_iters: int = 2,
    driver_probe_policy: str = "auto_cpu",
    verify_emulator: bool = False,
    verify_ir: bool = False,
    distribution: str = "uniform",
    seed: int = 2026,
    max_k_chunk: int = 0,
    onchip_arena_bytes: int = 0,
    l2_size_kb: int = 0,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Profile one manifest model; all stage failures are captured into the profile."""
    t_start = time.perf_counter()
    cfg_name = normalize_config_name(config)
    errors: list[str] = []
    warnings: list[str] = []

    profile: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": utc_now_iso(),
        "model": entry.to_dict(),
        "config": {},
        "compile": {"status": "pending"},
        "layers": [],
        "ir_trace": {},
        "phases": {},
        "adapter_analysis": {"available": False, "error": "not run"},
        "driver_analysis": {},
        "baremetal_analysis": {"available": False, "error": "not run"},
        "findings_ready": {"metrics": {}, "hints": []},
        "errors": errors,
        "warnings": warnings,
    }

    try:
        hw_cfg, config_desc = build_hw_config(
            entry, config=cfg_name, features=features,
            onchip_arena_bytes=int(onchip_arena_bytes),
            l2_size_kb=int(l2_size_kb),
        )
        profile["config"] = config_desc
        profile["model"]["onnx_path"] = entry.onnx_path.relative_to(repo_root()).as_posix() \
            if entry.onnx_path.is_relative_to(repo_root()) else entry.onnx_path.as_posix()
        # If ONNX is absent, materialize under build/profiling cache and reflect path.
        onnx_path = resolve_onnx_path(entry, auto_materialize=True, cache_dir=cache_dir)
        profile["model"]["onnx_path"] = (
            onnx_path.relative_to(repo_root()).as_posix()
            if onnx_path.is_relative_to(repo_root())
            else onnx_path.as_posix()
        )
        profile["model"]["onnx_exists"] = True

        artifact_path: Path | None = None
        meta_path: Path | None = None
        if artifact_dir is not None and save_artifacts:
            art_dir = Path(artifact_dir)
            art_dir.mkdir(parents=True, exist_ok=True)
            artifact_path = art_dir / "model.pkg.bin"
            meta_path = art_dir / "model_info.json"

        t_compile = time.perf_counter()
        compiled, compile_elapsed, resolved_onnx = compile_entry(
            entry,
            hw_cfg,
            output_pkg_path=artifact_path,
            output_meta_json_path=meta_path,
            auto_materialize=True,
            cache_dir=cache_dir,
        )
        structure = profile_structure(
            compiled,
            hw_cfg,
            entry=entry,
            compile_elapsed_s=compile_elapsed,
            onnx_path=resolved_onnx,
            config_desc=config_desc,
        )
        profile["compile"] = structure["compile"]
        profile["layers"] = structure["layers"]
        profile["ir_trace"] = structure["ir_trace"]
        profile["timings_compile_python_s"] = round(time.perf_counter() - t_compile, 6)

        # Needed package path for optional driver probe even when not saving artifacts.
        probe_pkg_path: Path | None = artifact_path
        if probe_pkg_path is None and run_driver_probe_enabled:
            probe_dir = get_build_dir("profiling", "_cache", "probe_pkgs")
            probe_dir.mkdir(parents=True, exist_ok=True)
            probe_pkg_path = probe_dir / f"{entry.name}__{cfg_name}.pkg.bin"
            probe_pkg_path.write_bytes(compiled.pkg_bytes)
        elif artifact_path is not None:
            probe_pkg_path = artifact_path
        if artifact_dir is not None and save_artifacts:
            profile["artifacts"] = {
                "artifact_dir": str(Path(artifact_dir).as_posix()),
                "pkg_path": str(artifact_path.as_posix()) if artifact_path else None,
                "meta_json_path": str(meta_path.as_posix()) if meta_path else None,
            }

        # Shared single quantized sample for host c_sw harness and current bare-metal mock probe.
        q_in = None
        expected_out = None
        if run_c_sw or (run_baremetal and run_baremetal_runner_probe):
            try:
                q_in, _sample_meta = make_quantized_sample(
                    compiled, distribution=distribution, seed=seed
                )
            except Exception as exc:  # noqa: BLE001
                warnings.append(f"sample_generation: {type(exc).__name__}: {exc}")

        # c_sw phase profiler (host software-tier harness; not LXSL firmware / not current bare-metal main)
        if run_c_sw:
            c_sw = profile_c_sw(
                compiled,
                hw_cfg,
                q_in=q_in,
                distribution=distribution,
                seed=seed,
                max_k_chunk=max_k_chunk,
                cache_dir=cache_dir,
                verify_emulator=verify_emulator,
                verify_ir=verify_ir,
            )
            if not c_sw.get("available"):
                err = f"c_sw: {c_sw.get('error', 'unknown error')}"
                errors.append(err)
        else:
            c_sw = {"available": False, "error": "skipped by option", "tier": "c_sw"}

        # Adapter + boundary analysis
        if run_adapter:
            adapter = analyze_adapters(
                compiled,
                hw_cfg,
                model_entry=entry,
                onnx_path=resolved_onnx,
                structure=structure,
                run_partitioner=run_adapter_partition,
            )
            if adapter.get("partitioners", {}).get("error"):
                warnings.append(f"adapter partitioners: {adapter['partitioners'].get('error')}")
        else:
            adapter = {"available": False, "error": "skipped by option"}

        # Driver static analysis always available.
        driver_static = analyze_driver_static(compiled, hw_cfg, structure)
        profile["adapter_analysis"] = adapter
        profile["driver_analysis"] = driver_static

        # Current bare-metal main: host mock runner probe + static audit + RV32 cross audit.
        baremetal: dict[str, Any] = {"available": False, "error": "skipped by option"}
        if run_baremetal:
            bm_runner_probe: dict[str, Any] = {
                "available": False,
                "skipped": True,
                "error": "skipped by option",
            }
            if run_baremetal_runner_probe:
                if q_in is None:
                    warnings.append("baremetal_runner_probe: input sample unavailable")
                else:
                    if expected_out is None:
                        try:
                            expected_out = GoldenTileEmulator(
                                compiled.pkg_bytes, hw_config=hw_cfg
                            ).run(
                                q_in,
                                max_k_chunk=(max_k_chunk if max_k_chunk > 0 else 65536),
                            ).reshape(-1)
                        except Exception as exc:  # noqa: BLE001
                            warnings.append(
                                f"baremetal_runner_probe_emulator: {type(exc).__name__}: {exc}"
                            )
                    bm_runner_probe = run_host_baremetal_runner_probe(
                        compiled,
                        hw_cfg,
                        q_in,
                        expected_out,
                    )
                    if not bm_runner_probe.get("available"):
                        warnings.append(
                            "baremetal_runner_probe: "
                            + str(bm_runner_probe.get("error", "unavailable"))
                        )
                    else:
                        rr = (bm_runner_probe.get("runner_run") or {}).get("gold_check") or {}
                        bb = (bm_runner_probe.get("batch") or {}).get("gold_check") or {}
                        if expected_out is not None and (rr.get("match") is False or bb.get("match") is False):
                            warnings.append("baremetal_runner_probe: output 0-ULP mismatch")
            baremetal = analyze_baremetal(
                compiled,
                hw_cfg,
                structure=structure,
                adapter=adapter,
                host_runner_probe=bm_runner_probe,
                run_cross_check=run_baremetal_cross_check,
                l2_size_bytes=int(config_desc.get("l2_size_bytes", 0) or 0),
            )
            cross = baremetal.get("cross_compile_audit") or {}
            if cross.get("available") and not cross.get("zero_heap_and_freestanding_ok", True):
                warnings.append("baremetal_cross_compile: audit reported failures")
        profile["baremetal_analysis"] = baremetal

        # Optional host mock driver probe.
        probe: dict[str, Any] = {}
        if run_driver_probe_enabled:
            if probe_pkg_path is None:
                probe_dir = get_build_dir("profiling", "_cache", "probe_pkgs")
                probe_dir.mkdir(parents=True, exist_ok=True)
                probe_pkg_path = probe_dir / f"{entry.name}__{cfg_name}.pkg.bin"
                probe_pkg_path.write_bytes(compiled.pkg_bytes)
            probe = run_driver_probe(
                compiled,
                hw_cfg,
                probe_pkg_path,
                mode=driver_probe_mode,
                iters=driver_probe_iters,
                policy=driver_probe_policy,
            )
            if not probe.get("available"):
                original_probe = probe
                original_err = original_probe.get("error") or original_probe.get("run_error") or "failed"
                if driver_probe_mode == "logical_fp32":
                    # Retry with quantized logical view (also handles legacy views that reject FP32).
                    retry = run_driver_probe(
                        compiled, hw_cfg, probe_pkg_path,
                        mode="logical_q", iters=driver_probe_iters, policy=driver_probe_policy,
                    )
                    if retry.get("available"):
                        retry["fallback_from_mode"] = driver_probe_mode
                        retry["fallback_attempt"] = {
                            "mode": original_probe.get("mode"),
                            "available": bool(original_probe.get("available")),
                            "error": original_probe.get("error"),
                            "run_error": original_probe.get("run_error"),
                            "successful_runs": original_probe.get("successful_runs"),
                            "failed_runs": original_probe.get("failed_runs"),
                            "all_runs_failed": original_probe.get("all_runs_failed"),
                        }
                        probe = retry
                    else:
                        probe["fallback_logical_q"] = retry
                        warnings.append(f"driver_probe: {original_err}")
                else:
                    warnings.append(f"driver_probe: {original_err}")
            elif probe.get("partial_run_failure"):
                warnings.append(
                    f"driver_probe: {probe.get('failed_runs')} run(s) failed; boundary timings use "
                    f"{probe.get('successful_runs')} successful run(s)"
                )

        phases = _build_phases(
            compiled=compiled,
            structure=structure,
            cfg=hw_cfg,
            c_sw=c_sw,
            adapter=adapter,
            driver_static=driver_static,
            probe=probe,
            baremetal=baremetal,
        )
        profile["phases"] = phases
        profile["findings_ready"] = _build_findings_ready(
            entry=entry,
            config_name=cfg_name,
            structure=structure,
            c_sw=c_sw,
            adapter=adapter,
            driver_static=driver_static,
            phases=phases,
            baremetal=baremetal,
        )
    except Exception as exc:  # noqa: BLE001
        tb = traceback.format_exc()
        err = f"{type(exc).__name__}: {exc}"
        errors.append(f"compile_or_profile: {err}")
        profile["compile"] = {
            "status": "error",
            "error": err,
            "traceback": tb,
        }
        if not profile.get("config"):
            try:
                _, config_desc = build_hw_config(
                    entry, config=cfg_name, features=features,
                    l2_size_kb=int(l2_size_kb),
                )
                profile["config"] = config_desc
            except Exception:
                profile["config"] = {"preset": cfg_name}
    finally:
        profile["elapsed_total_s"] = round(time.perf_counter() - t_start, 6)
        profile["errors"] = errors
        profile["warnings"] = warnings
    return to_jsonable(profile)


__all__ = ["profile_one"]
