#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""JSON normalization and Markdown/table rendering for profiling profiles."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
import json
from pathlib import Path
from typing import Any

try:
    import numpy as np
except Exception:  # pragma: no cover
    np = None  # type: ignore


def to_jsonable(obj: Any) -> Any:
    """Recursively convert numpy/enum/path objects to strict JSON-serializable values."""
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, Path):
        return obj.as_posix()
    if isinstance(obj, Enum):
        return obj.name
    if np is not None:
        if isinstance(obj, np.generic):
            return obj.item()
        if isinstance(obj, np.ndarray):
            return obj.tolist()
    return str(obj)


def write_json(path: str | Path, data: Any) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(to_jsonable(data), indent=2) + "\n", encoding="utf-8")
    return p


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _fmt(v: Any, digits: int = 3) -> str:
    if v is None:
        return "-"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, float):
        if v == int(v):
            return str(int(v))
        return f"{v:.{digits}f}".rstrip("0").rstrip(".")
    return str(v)


def _md_escape(text: Any) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def compact_profile_summary(profile: dict[str, Any]) -> dict[str, Any]:
    """Return compact flat summary used in batch index JSON/Markdown."""
    model = profile.get("model", {})
    config = profile.get("config", {})
    comp = profile.get("compile", {})
    phases = profile.get("phases", {})
    c_sw = phases.get("c_sw_runtime", {}) if isinstance(phases, dict) else {}
    c_stats = c_sw.get("stats", {}) if c_sw.get("available") else {}
    adapter = profile.get("adapter_analysis", {})
    part = adapter.get("partitioners", {}) if isinstance(adapter, dict) else {}
    part_summary = part.get("summary", {}) if isinstance(part, dict) else {}
    boundary = adapter.get("boundary_io", {}) if isinstance(adapter, dict) else {}
    driver = profile.get("driver_analysis", {})
    probe = phases.get("driver_probe", {}) if isinstance(phases, dict) else {}
    if not isinstance(probe, dict):
        probe = {}
    all_runs = probe.get("runs", []) if isinstance(probe, dict) else []
    runs = [r for r in all_runs if int(r.get("rc", 1)) == 0] if probe.get("available") else []
    last_run = runs[-1] if runs else {}
    timing = probe.get("timing_ns_host_only", {}) if isinstance(probe, dict) else {}
    dp_bo = probe.get("bo_alloc_summary", {}) if isinstance(probe.get("bo_alloc_summary"), dict) else {}
    bm = profile.get("baremetal_analysis", {}) if isinstance(profile.get("baremetal_analysis"), dict) else {}
    bm_probe = bm.get("host_runner_probe", {}) if isinstance(bm.get("host_runner_probe"), dict) else {}
    bm_probe_run = (bm_probe.get("runner_run") or {}) if isinstance(bm_probe.get("runner_run"), dict) else {}
    bm_probe_batch = (bm_probe.get("batch") or {}) if isinstance(bm_probe.get("batch"), dict) else {}
    bm_model = bm.get("model_baremetal", {}) if isinstance(bm.get("model_baremetal"), dict) else {}
    bm_pools = bm_model.get("static_pool_checks", {}) if isinstance(bm_model, dict) else {}
    bm_cross = bm.get("cross_compile_audit", {}) if isinstance(bm.get("cross_compile_audit"), dict) else {}
    bm_static = bm.get("static_audit", {}) if isinstance(bm.get("static_audit"), dict) else {}
    bm_shared = bm_static.get("shared_driver_common_static", {}) if isinstance(bm_static.get("shared_driver_common_static"), dict) else {}
    return to_jsonable({
        "model": model.get("name"),
        "category": model.get("category"),
        "family": model.get("family"),
        "config": config.get("preset"),
        "features": config.get("features"),
        "feature_mask": config.get("feature_mask"),
        "tile": [config.get("tile_m"), config.get("tile_n"), config.get("tile_k")],
        "simd_lanes_dma": [config.get("simd_k"), config.get("lanes_n"), config.get("dma_bus_width")],
        "compile_status": comp.get("status", "error"),
        "compile_error": comp.get("error"),
        "num_layers": comp.get("num_layers"),
        "hw_layers": comp.get("hw_layers"),
        "pure_hw_layers": comp.get("pure_hw_layers"),
        "hybrid_layers": comp.get("hybrid_layers"),
        "cpu_fallback_layers": comp.get("cpu_fallback_layers"),
        "alias_layers": comp.get("alias_layers"),
        "pure_hw_single_seg": comp.get("pure_hw_single_seg"),
        "num_steps": comp.get("num_steps"),
        "logical_ops_per_inf": comp.get("logical_ops_per_inf"),
        "padded_ops_per_inf": comp.get("padded_ops_per_inf"),
        "padded_ratio": comp.get("padded_ratio"),
        "pkg_bytes": comp.get("pkg_bytes"),
        "arena_bytes": comp.get("arena_bytes"),
        "input_bytes": comp.get("input_bytes"),
        "input_storage_bytes": comp.get("input_storage_bytes"),
        "input_prepack_required": comp.get("input_prepack_required"),
        "weights_bytes": comp.get("weights_bytes"),
        "boundary_ops_count": len(comp.get("boundary_ops", []) or []),
        "c_sw_available": bool(c_sw.get("available")),
        "c_sw_error": c_sw.get("error"),
        "c_sw_total_cycles": c_stats.get("total_cycles"),
        "c_sw_total_cycles_raw_coarse": c_stats.get("total_cycles_raw_coarse"),
        "c_sw_hw_cycles": c_stats.get("hw_cycles"),
        "c_sw_pure_hw_layers": c_stats.get("pure_hw_layers"),
        "c_sw_hybrid_layers": c_stats.get("hybrid_layers"),
        "c_sw_cpu_layers": c_stats.get("cpu_layers"),
        "c_sw_alias_layers": c_stats.get("alias_layers"),
        "c_sw_hw_dispatch_pct": (c_stats.get("phase_percent_of_total") or {}).get("hw_dispatch"),
        "c_sw_cpu_fallback_pct": (c_stats.get("phase_percent_of_total") or {}).get("cpu_fallback"),
        "c_sw_cache_sync_pct": (c_stats.get("phase_percent_of_total") or {}).get("cache_sync"),
        "c_sw_io_copy_pct": (c_stats.get("phase_percent_of_total") or {}).get("staging_copy"),
        "c_sw_run_wall_ms": (c_sw.get("timings_host_only") or {}).get("run_wall_ms"),
        "ort_disabled_subgraphs": part_summary.get("disabled_subgraphs"),
        "ort_auto_cpu_subgraphs": part_summary.get("auto_cpu_subgraphs"),
        "layout_transpose_inputs": (boundary.get("layout_transpose") or {}).get("input_count"),
        "layout_transpose_outputs": (boundary.get("layout_transpose") or {}).get("output_count"),
        "fp32_quant_inputs": (boundary.get("fp32_boundary") or {}).get("quantize_inputs"),
        "fp32_dequant_outputs": (boundary.get("fp32_boundary") or {}).get("dequantize_outputs"),
        "estimated_copy_passes": boundary.get("estimated_copy_pass_count"),
        "driver_pure_hw_single_seg": (driver.get("runner_plan") or {}).get("pure_hw_single_seg"),
        "driver_num_steps": (driver.get("runner_plan") or {}).get("num_steps"),
        "driver_direct_in_eligible": (driver.get("direct_io_eligibility") or {}).get("direct_in_static_eligible"),
        "driver_direct_out_eligible": (driver.get("direct_io_eligibility") or {}).get("direct_out_static_eligible"),
        "driver_probe_available": bool(probe.get("available")),
        "driver_probe_error": probe.get("error") or probe.get("run_error"),
        "driver_probe_mode": probe.get("mode"),
        "driver_probe_successful_runs": probe.get("successful_runs") if isinstance(probe, dict) else None,
        "driver_probe_failed_runs": probe.get("failed_runs") if isinstance(probe, dict) else None,
        "driver_probe_bo_alloc_calls": dp_bo.get("calls") if dp_bo else None,
        "driver_probe_bo_alloc_bytes": dp_bo.get("bytes") if dp_bo else None,
        "driver_probe_model_load_ms": round((timing.get("model_load") or 0) / 1e6, 6) if timing else None,
        "driver_probe_session_create_ms": round((timing.get("session_create") or 0) / 1e6, 6) if timing else None,
        "driver_probe_last_run_ms": round((last_run.get("wall_ns") or 0) / 1e6, 6) if last_run else None,
        "baremetal_host_runner_probe_available": bool(bm_probe.get("available")),
        "baremetal_host_runner_probe_error": bm_probe.get("error"),
        "baremetal_host_runner_probe_enable_hw_baking": bm_probe.get("enable_hw_baking"),
        "baremetal_runner_run_0ulp": (bm_probe_run.get("gold_check") or {}).get("match") if bm_probe.get("available") else None,
        "baremetal_batch_0ulp": (bm_probe_batch.get("gold_check") or {}).get("match") if bm_probe.get("available") else None,
        "baremetal_scheduler_pool_bytes": (bm_probe.get("static_profile") or {}).get("scheduler_pool_bytes") if bm_probe.get("available") else None,
        "baremetal_scheduler_pool_within_16k": (bm_probe.get("static_profile") or {}).get("scheduler_pool_within_16k") if bm_probe.get("available") else None,
        "baremetal_static_slots_enforced": (bm_probe.get("static_profile") or {}).get("static_slots_enforced") if bm_probe.get("available") else None,
        "baremetal_model_buffer_load_ok": (bm_probe.get("shared_model_buffer_load") or {}).get("ok") if bm_probe.get("available") else None,
        "baremetal_static_profile_macros_ok": bm_shared.get("profile_baremetal_macros_ok"),
        "baremetal_descriptor_buffer_aliasing_risk": bm_shared.get("descriptor_buffer_aliasing_risk", bm_shared.get("static_profile_descriptor_buffer_aliasing_risk")),
        "baremetal_descriptor_buffer_aliasing_paths": bm_shared.get("descriptor_buffer_aliasing_paths"),
        "baremetal_descriptor_aliasing_risk_active": bm_pools.get("baked_graph_descriptor_aliasing_risk_active"),
        "baremetal_cross_compile_available": bool(bm_cross.get("available")),
        "baremetal_cross_compile_ok": bm_cross.get("zero_heap_and_freestanding_ok"),
        "baremetal_zero_malloc_lint_ok": (bm_static.get("freestanding_lint") or {}).get("ok"),
        "baremetal_arena_bytes": bm_pools.get("arena_bytes"),
        "baremetal_arena_fits_default_fallback": bm_pools.get("arena_fits_default_backend_bss_fallback"),
        "errors": list(profile.get("errors", []) or []),
        "warnings": list(profile.get("warnings", []) or []),
    })


def render_model_markdown(profile: dict[str, Any]) -> str:
    model = profile.get("model", {})
    config = profile.get("config", {})
    comp = profile.get("compile", {})
    layers = profile.get("layers", [])
    phases = profile.get("phases", {})
    c_sw = phases.get("c_sw_runtime", {}) if isinstance(phases, dict) else {}
    adapter = profile.get("adapter_analysis", {})
    driver = profile.get("driver_analysis", {})
    probe = phases.get("driver_probe", {}) if isinstance(phases, dict) else {}
    ready = profile.get("findings_ready", {})

    lines: list[str] = []
    lines.append(f"# LiteNPU Profile — `{model.get('name', '?')}` ({config.get('preset', '?')})")
    lines.append("")
    lines.append(f"- **Family / category**: `{model.get('family', '-')}` / `{model.get('category', '-')}`")
    lines.append(f"- **Reference**: {model.get('reference', '-')}")
    lines.append(f"- **ONNX**: `{model.get('onnx_path', '-')}`")
    lines.append(
        f"- **HW config**: `{config.get('features')}` (0x{int(config.get('feature_mask', 0)):x}), "
        f"tile={config.get('tile_m')}/{config.get('tile_n')}/{config.get('tile_k')}, "
        f"simd_k={config.get('simd_k')}, lanes_n={config.get('lanes_n')}, "
        f"DMA={config.get('dma_bus_width')}-bit ({config.get('dma_bytes')}B), "
        f"onchip={config.get('onchip_arena_kb', 0)}KiB"
    )
    lines.append(f"- **Schema**: `{profile.get('schema_version', '-')}`")
    lines.append("")

    if profile.get("errors"):
        lines.append("## Errors")
        lines.append("")
        for e in profile["errors"]:
            lines.append(f"- {e}")
        lines.append("")

    lines.append("## Compile Summary")
    lines.append("")
    if comp.get("status") != "ok":
        lines.append(f"**Compile failed**: `{comp.get('error', 'unknown error')}`")
        lines.append("")
    else:
        rows = [
            ("Layers (HW incl. hybrid / hybrid subset / CPU / alias)", f"{comp.get('num_layers')} "
             f"({comp.get('hw_layers')} incl. {comp.get('hybrid_layers')} hybrid "
             f"[{comp.get('pure_hw_layers')} pure] / {comp.get('hybrid_layers')} / "
             f"{comp.get('cpu_fallback_layers')} / {comp.get('alias_layers')})"),
            ("Execution steps / HW segments / submissions", f"{comp.get('num_steps')} / "
             f"{comp.get('hw_segments')} / {comp.get('hw_submission_estimate')}"),
            ("pure_hw_single_seg", _fmt(comp.get("pure_hw_single_seg"))),
            ("Estimated tile descriptors", _fmt(comp.get("estimated_total_tile_descriptors"))),
            ("Logical / padded ops (per inf)", f"{comp.get('logical_ops_per_inf')} / {comp.get('padded_ops_per_inf')}"),
            ("Padding ratio", _fmt(comp.get("padded_ratio"), 4)),
            ("Package / arena / scratch bytes", f"{comp.get('pkg_bytes')} / {comp.get('arena_bytes')} / {comp.get('scratch_bytes')}"),
            ("Weights / epilogue bytes", f"{comp.get('weights_bytes')} / {comp.get('epilogue_bytes')}"),
            ("On-chip required", f"{comp.get('required_onchip_kb')} KiB ({comp.get('onchip_bytes_used')} B used)"),
            ("Required features", f"`{comp.get('required_features')}` (0x{int(comp.get('required_feature_mask', 0)):x})"),
            ("Input / output", f"{comp.get('input_dtype')} {comp.get('input_nchw_shape')} -> "
             f"{comp.get('output_dtype')} {comp.get('output_shape')}"),
            ("Input prepack (ABI v5)", (
                f"{comp.get('input_prepack')}"
                if comp.get("input_prepack_required") else "none"
            )),
            ("Input logical/storage bytes", f"{comp.get('input_bytes')} / {comp.get('input_storage_bytes')}"),
            ("Compile wall time", f"{_fmt((comp.get('elapsed_s') or 0) * 1000.0, 2)} ms (host Python)"),
            ("CPU fallback reasons", json.dumps(comp.get("cpu_fallback_reasons", {}), sort_keys=True)),
            ("Hybrid reasons", json.dumps(comp.get("hybrid_reasons", {}), sort_keys=True)),
            ("Weight quant", json.dumps(comp.get("weight_quant", {}), sort_keys=True)),
        ]
        lines.append("| Metric | Value |")
        lines.append("|---|---|")
        for k, v in rows:
            lines.append(f"| {k} | {_md_escape(v)} |")
        lines.append("")
        steps = comp.get("steps", [])
        if steps:
            lines.append("### Execution Plan Steps")
            lines.append("")
            lines.append("| Step | Kind | Layers | Est. descs |")
            lines.append("|---:|---|---|---:|")
            for s in steps:
                lines.append(
                    f"| {s.get('step_index')} | `{s.get('kind')}` | "
                    f"L{s.get('start_layer')}–L{s.get('end_layer')} ({s.get('layer_count')}) | "
                    f"{s.get('estimated_tile_descriptors')} |"
                )
            lines.append("")

    lines.append("## Layers")
    lines.append("")
    if layers:
        lines.append(
            "| # | Name | Op | Exec | In→Out (NHWC) | C in→out | M/N/K pad | "
            "Logical ops | Padded ops | Flags | Reasons |"
        )
        lines.append("|---:|---|---|---|---|---|---|---:|---:|---|---|")
        for l in layers:
            shape_in = "x".join(str(v) for v in l.get("input_shape_nhwc", []))
            shape_out = "x".join(str(v) for v in l.get("output_shape_nhwc", []))
            reasons = ", ".join(l.get("reasons", []) or [])
            flags = ",".join(l.get("flags", []) or [])
            lines.append(
                f"| {l.get('index')} | {_md_escape(l.get('name'))} | `{l.get('op')}` | "
                f"`{l.get('execution_class')}` | {shape_in}→{shape_out} | "
                f"{l.get('in_c')}→{l.get('out_c')} | "
                f"{l.get('m_pad')}/{l.get('n_pad')}/{l.get('k_pad')} | "
                f"{l.get('logical_ops')} | {l.get('padded_ops')} | "
                f"{_md_escape(flags)} | {_md_escape(reasons)} |"
            )
        lines.append("")
    else:
        lines.append("No layers (compile failed).")
        lines.append("")

    lines.append("## Phases")
    lines.append("")
    if isinstance(c_sw, dict) and c_sw.get("available"):
        stats = c_sw.get("stats", {})
        lines.append(
            "### Host C99 SW-HAL (`c_sw`, host software-tier harness only; not current bare-metal main) "
            "— deterministic host-model simulated cycles; all phase/counter fields are host-model estimates; "
            "`timings_host_only` are Python wall clock"
        )
        lines.append("")
        lines.append("| Counter / Phase | Cycles | % of total |")
        lines.append("|---|---:|---:|")
        prows = [
            ("total_cycles (normalized denominator)", stats.get("total_cycles"), None),
            ("total_cycles_raw_coarse (unadjusted host counter)", stats.get("total_cycles_raw_coarse"), None),
            ("hw_dispatch (hw_wall)", (stats.get("hw_wall_cycles")), stats.get("phase_percent_of_total", {}).get("hw_dispatch")),
            ("  hw_compute (hw_cycles)", stats.get("hw_cycles"), stats.get("phase_percent_of_total", {}).get("hw_compute")),
            ("  hw_stall_cycles", stats.get("hw_stall_cycles"), stats.get("phase_percent_of_total", {}).get("hw_stall")),
            ("cpu_fallback (cpu_op_cycles)", stats.get("cpu_op_cycles"), stats.get("phase_percent_of_total", {}).get("cpu_fallback")),
            ("im2col_prepass", stats.get("im2col_cycles"), stats.get("phase_percent_of_total", {}).get("im2col_prepass")),
            ("compact_rows", stats.get("compact_cycles"), stats.get("phase_percent_of_total", {}).get("compact_rows")),
            ("cache_sync", stats.get("cache_sync_cycles"), stats.get("phase_percent_of_total", {}).get("cache_sync")),
            ("staging_copy (io_copy)", stats.get("io_copy_cycles"), stats.get("phase_percent_of_total", {}).get("staging_copy")),
            ("other_runtime_control", (c_sw.get("phase_cycles", {}).get("other_runtime_control") or {}).get("cycles"),
             stats.get("phase_percent_of_total", {}).get("other_runtime_control")),
        ]
        for name, cyc, pct in prows:
            lines.append(f"| {name} | {_fmt(cyc)} | {_fmt(pct)} |")
        lines.append("")
        lines.append(
            f"- tile_dispatches={stats.get('tile_dispatches')}, "
            f"cache_sync_count={stats.get('cache_sync_count')}, "
            f"hw_layers(incl. hybrid)={stats.get('hw_layers')}, pure_hw_layers={stats.get('pure_hw_layers')}, "
            f"hybrid_layers={stats.get('hybrid_layers')}, cpu_layers(actual fallback)={stats.get('cpu_layers')}, "
            f"alias_layers={stats.get('alias_layers')}, "
            f"cpu_layers_raw_runtime={stats.get('cpu_layers_raw_runtime')} (raw runtime count may include aliases), "
            f"profiled_layers={stats.get('profiled_layers')}"
        )
        if isinstance(c_sw.get("cycle_model"), dict):
            cm = c_sw["cycle_model"]
            lines.append(
                "- **Host-model cycle caveats**: total_cycles is normalized to "
                "`max(raw_total, accounted_phases, hw_cycles)` (raw preserved as "
                "`total_cycles_raw_coarse`); GEMM cycles use logical `eff_m`, not padded `tile_m` "
                "(use structural `padded_ops`/`padded_ratio` for M-padding); CPU/prepass/compact/"
                "cache-sync small counters are ~1-cycle-per-call host SW-HAL estimates, not RTL timings."
            )
        th = c_sw.get("timings_host_only", {})
        lines.append(
            f"- **Host wall only**: init={th.get('init_wall_ms')} ms, run={th.get('run_wall_ms')} ms"
        )
        if c_sw.get("accuracy_checks"):
            lines.append(f"- Accuracy checks: `{json.dumps(c_sw['accuracy_checks'], sort_keys=True)}`")
        lines.append("")
        lprofs = c_sw.get("layer_profile", [])
        if lprofs:
            lines.append("#### Per-Layer Runtime Profile")
            lines.append("")
            lines.append("| # | Layer | Total | HW | Stall | im2col | Compact | CPU op | Cache sync | Tiles | % run |")
            lines.append("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
            layer_meta = {l.get("index"): l for l in layers}
            for i, lp in enumerate(lprofs):
                lm = layer_meta.get(i, {})
                lines.append(
                    f"| {i} | {_md_escape(lm.get('name', '-'))} | {lp.get('total_cycles')} | "
                    f"{lp.get('hw_cycles')} | {lp.get('hw_stall_cycles')} | {lp.get('im2col_cycles')} | "
                    f"{lp.get('compact_cycles')} | {lp.get('cpu_op_cycles')} | "
                    f"{lp.get('cache_sync_cycles')} | {lp.get('tile_dispatches')} | "
                    f"{_fmt(lp.get('pct_total_run'))} |"
                )
            lines.append("")
    elif isinstance(c_sw, dict):
        lines.append(f"`c_sw` unavailable: {_md_escape(c_sw.get('error', 'unknown'))}")
        lines.append("")

    # Normalized phase table (c_sw + static + optional driver probe)
    lines.append("### Normalized Software-Stack Phase Summary")
    lines.append("")
    lines.append("| Phase | Source(s) | Key metrics |")
    lines.append("|---|---|---|")
    for key in (
        "load_verify", "staging_copy", "layout_transpose", "quant_dequant",
        "arena_bo", "weight_pack_unpack", "hw_dispatch", "cpu_fallback",
        "im2col_prepass", "compact_rows", "cache_sync", "submit_wait",
        "baremetal_main_static", "baremetal_host_runner_probe",
    ):
        p = phases.get(key, {}) if isinstance(phases, dict) else {}
        if not isinstance(p, dict):
            continue
        src = p.get("source", "-")
        metric_bits = []
        for mk in (
            "available", "cycles", "pct_total", "init_wall_ms", "run_wall_ms",
            "host_probe_wall_ms", "quantize_wall_ms", "dequantize_wall_ms",
            "copy_pass_count", "copy_bytes_total", "input_count", "output_count",
            "quantize_inputs", "dequantize_outputs", "arena_bytes", "weights_bytes",
            "w4_layers", "hw_submission_estimate", "num_steps",
            "runner_execution_wall_ms", "model_load_wall_ms",
            "runner_run_0ulp", "batch_0ulp", "scheduler_pool_bytes",
            "scheduler_pool_within_16k", "cross_compile_ok", "freestanding_lint_ok",
        ):
            if mk in p and p[mk] is not None:
                metric_bits.append(f"{mk}={_fmt(p[mk])}")
        if p.get("note"):
            metric_bits.append(f"note={p['note']}")
        lines.append(f"| `{key}` | `{_md_escape(src)}` | {_md_escape('; '.join(metric_bits) or '-')} |")
    lines.append("")

    if isinstance(probe, dict) and probe:
        lines.append("### Host Mock Driver Probe")
        lines.append("")
        if probe.get("available"):
            tm = probe.get("timing_ns_host_only", {})
            lines.append(
                f"- **Host wall only** (mock:// backend): open={_fmt((tm.get('open') or 0) / 1e6)} ms, "
                f"model_load={_fmt((tm.get('model_load') or 0) / 1e6)} ms, "
                f"session_create={_fmt((tm.get('session_create') or 0) / 1e6)} ms"
            )
            runs = probe.get("runs", [])
            if runs:
                lines.append("")
                lines.append("| Iter | Status | Wall ms | Runner ms | Quant ms | Dequant ms | BO sync ms | Other boundary ms | HW layers | CPU fallback |")
                lines.append("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|")
                for r in runs:
                    ok_run = int(r.get("rc", 1)) == 0
                    d = r.get("derived") if ok_run else {}
                    d = d or {}
                    st = r.get("stats", {}) if ok_run else {}
                    status = "OK" if ok_run else f"FAIL rc={r.get('rc')}"
                    lines.append(
                        f"| {r.get('iteration')} | {status} | {_fmt(r.get('wall_ns', 0) / 1e6)} | "
                        f"{_fmt(d.get('runner_execution_wall_ns', 0) / 1e6) if ok_run else '-'} | "
                        f"{_fmt(d.get('quantize_fp32_wall_ns', 0) / 1e6) if ok_run else '-'} | "
                        f"{_fmt(d.get('dequantize_fp32_wall_ns', 0) / 1e6) if ok_run else '-'} | "
                        f"{_fmt(d.get('bo_sync_wall_ns', 0) / 1e6) if ok_run else '-'} | "
                        f"{_fmt(d.get('other_session_boundary_wall_ns', 0) / 1e6) if ok_run else '-'} | "
                        f"{st.get('hw_layers') if ok_run else '-'} | {st.get('cpu_fallback_layers') if ok_run else '-'} |"
                    )
                lines.append("")
            pw = probe.get("bo_alloc_summary") if isinstance(probe.get("bo_alloc_summary"), dict) else probe.get("process_wraps", {})
            lines.append(
                f"- BO allocs during open/load/create: calls={pw.get('bo_alloc_calls', pw.get('calls'))}, "
                f"bytes={pw.get('bo_alloc_bytes', pw.get('bytes'))}, "
                f"by_partition=`{json.dumps(pw.get('bo_alloc_bytes_by_partition', pw.get('bytes_by_partition', {})), sort_keys=True)}`"
            )
            if probe.get("failed_runs"):
                lines.append(
                    f"- **Partial/failed runs**: successful={probe.get('successful_runs')}, "
                    f"failed={probe.get('failed_runs')}; boundary timings use successful runs only."
                )
        else:
            lines.append(f"Unavailable: {_md_escape(probe.get('error') or probe.get('run_error') or 'unknown')}")
        lines.append("")

    lines.append("## Adapter & Driver Analysis")
    lines.append("")
    part = adapter.get("partitioners", {}) if isinstance(adapter, dict) else {}
    if isinstance(part, dict) and part.get("available"):
        ps = part.get("summary", {})
        lines.append("### ORT / ExecuTorch Partitioners")
        lines.append("")
        lines.append("| Policy | Subgraphs | Delegated nodes (est) | Remaining CPU nodes | Partition time (s) |")
        lines.append("|---|---:|---:|---:|---:|")
        for pol in ("disabled", "auto_cpu"):
            pr = part.get("policies", {}).get(pol)
            if pr:
                lines.append(
                    f"| `{pol}` | {pr.get('custom_subgraphs')} | {pr.get('delegated_nodes_estimate')} | "
                    f"{pr.get('remaining_cpu_nodes_count')} | {pr.get('elapsed_s')} |"
                )
        lines.append("")
        dis = part.get("policies", {}).get("disabled", {})
        if dis.get("predicate_rejected_by_reason"):
            lines.append(
                f"- Disabled-policy node rejection reasons: "
                f"`{json.dumps(dis['predicate_rejected_by_reason'], sort_keys=True)}`"
            )
        chk = adapter.get("compiler_policy_cross_check")
        if chk:
            lines.append(
                f"- Compiler non-boundary CPU layers (block `disabled` subgraph compile): "
                f"{len(chk.get('compiler_non_boundary_cpu_layers', []))}; "
                f"hybrid layers: {len(chk.get('compiler_hybrid_layers', []))}"
            )
            for b in chk.get("compiler_non_boundary_cpu_layers", []):
                lines.append(f"  - L{b['index']} `{b['name']}` ({b['op']}): {', '.join(b['reasons'])}")
        lines.append("")
    elif isinstance(part, dict):
        lines.append(f"- Partitioners unavailable: {_md_escape(part.get('error', 'unknown'))}")
        lines.append("")

    boundary = adapter.get("boundary_io", {}) if isinstance(adapter, dict) else {}
    if boundary:
        lines.append("### Boundary IO / Layout / Copy Estimate (static, adapter LOGICAL-view path)")
        lines.append("")
        lt = boundary.get("layout_transpose", {})
        fb = boundary.get("fp32_boundary", {})
        lines.append(
            f"- Layout transforms: input={lt.get('input_count')} "
            f"({lt.get('input_elements_total')} elems), output={lt.get('output_count')} "
            f"({lt.get('output_elements_total')} elems); FP32 boundary quantize inputs="
            f"{fb.get('quantize_inputs')}, dequantize outputs={fb.get('dequantize_outputs')}"
        )
        ip = boundary.get("input_prepack", {}) if isinstance(boundary.get("input_prepack"), dict) else {}
        if ip:
            lines.append(
                f"- Input prepack (ABI v5): required={_fmt(ip.get('required'))}, "
                f"inputs={ip.get('input_count')}, logical/storage bytes="
                f"{ip.get('logical_bytes_total')}/{ip.get('storage_bytes_total')}, "
                f"fused layout={ip.get('fused_with_layout_count')}, fused fp32 quant="
                f"{ip.get('fused_with_fp32_quant_count')}"
            )
        lines.append(
            f"- Estimated host copy passes: {boundary.get('estimated_copy_pass_count')} "
            f"(claimed bytes total={boundary.get('estimated_copy_bytes_total')})"
        )
        for cp in boundary.get("estimated_copy_passes", []):
            lines.append(
                f"  - `{cp.get('stage')}` [{cp.get('direction')}:{cp.get('io_name')}] "
                f"bytes={cp.get('bytes')} — {cp.get('note')}"
            )
        lines.append("")

    if isinstance(driver, dict) and driver:
        lines.append("### Runner / Session Static Boundary Metrics")
        lines.append("")
        rp = driver.get("runner_plan", {})
        sb = driver.get("session_boundary", {})
        dio = driver.get("direct_io_eligibility", {})
        lines.append(
            f"- Runner plan: pure_hw_single_seg={_fmt(rp.get('pure_hw_single_seg'))}, "
            f"num_steps={rp.get('num_steps')}, hw_segments={rp.get('hw_segments')}, "
            f"hybrid_steps={rp.get('hybrid_steps')}, cpu_steps={rp.get('cpu_steps')}, "
            f"hw_submission_estimate={rp.get('hw_submission_estimate')}"
        )
        lines.append(
            f"- Session boundary: batch_fastpath={_fmt(sb.get('run_batch_fastpath_eligible'))}, "
            f"async_fastpath={_fmt(sb.get('async_submit_fastpath_eligible'))}, "
            f"non_pure_hw_async_sync_fallback={_fmt(sb.get('non_pure_hw_async_uses_sync_fallback'))}"
        )
        lines.append(
            f"- Direct-IO static eligibility: in={_fmt(dio.get('direct_in_static_eligible'))} "
            f"({dio.get('direct_in_reason')}); out={_fmt(dio.get('direct_out_static_eligible'))} "
            f"({dio.get('direct_out_reason')})"
        )
        lines.append("")

    bm = profile.get("baremetal_analysis", {}) if isinstance(profile.get("baremetal_analysis"), dict) else {}
    if bm and bm.get("available"):
        lines.append("## Bare-Metal Stack Analysis (Current Bare-Metal Main)")
        lines.append("")
        lines.append(
            "- **Out of scope**: LXSL legacy scheduler/firmware is excluded because the current "
            "bare-metal main (`demo/baremetal/main.c`) does not use it."
        )
        lines.append("")
        bm_static = bm.get("static_audit", {}) if isinstance(bm.get("static_audit"), dict) else {}
        main = bm_static.get("current_main_static", {}) if isinstance(bm_static.get("current_main_static"), dict) else {}
        shared = bm_static.get("shared_driver_common_static", {}) if isinstance(bm_static.get("shared_driver_common_static"), dict) else {}
        back = bm_static.get("baremetal_backend_static", {}) if isinstance(bm_static.get("baremetal_backend_static"), dict) else {}
        lint = bm_static.get("freestanding_lint", {}) if isinstance(bm_static.get("freestanding_lint"), dict) else {}
        cross = bm.get("cross_compile_audit", {}) if isinstance(bm.get("cross_compile_audit"), dict) else {}
        hprobe = bm.get("host_runner_probe", {}) if isinstance(bm.get("host_runner_probe"), dict) else {}
        bm_model = bm.get("model_baremetal", {}) if isinstance(bm.get("model_baremetal"), dict) else {}
        pools = bm_model.get("static_pool_checks", {}) if isinstance(bm_model, dict) else {}
        markers = main.get("markers", {}) if isinstance(main.get("markers"), dict) else {}
        mcfg = main.get("config", {}) if isinstance(main.get("config"), dict) else {}

        lines.append("### Current Bare-Metal Main Path")
        lines.append("")
        lines.append(
            "- **Entrypoint / stack**: `demo/baremetal/main.c` + `demo/baremetal/Makefile` "
            "(`LITENPU_PROFILE_BAREMETAL=1`) + shared `driver/common/*.c` + "
            "`driver/backends/backend_baremetal.c`; URI `baremetal://0`; no kernel driver."
        )
        lines.append(
            f"- **Phases**: POST `litenpu_demo_run_all`={_fmt((main.get('phases') or {}).get('phase1_post_demo_suite'))}, "
            f"model load + 0-ULP self-test={_fmt((main.get('phases') or {}).get('phase2_model_load_selftest'))}, "
            f"Wishbone batch bridge={_fmt((main.get('phases') or {}).get('phase3_wishbone_batch_bridge'))}"
        )
        lines.append(
            f"- **Wishbone bridge / double buffer / zero-copy**: bridge={_fmt(markers.get('phase3_wishbone_bridge'))}, "
            f"batch run_batch_bo={_fmt(markers.get('phase3_batch_run_bo'))}, "
            f"ping-pong slots={mcfg.get('bridge_slots')}, double_buffer={_fmt(markers.get('phase3_double_buffer_pingpong'))}, "
            f"doorbell IRQ/WFI={_fmt(markers.get('phase3_doorbell_irq_wfi'))}, "
            f"zero_copy_coherent gate={_fmt(markers.get('phase3_zero_copy_coherent_gate'))}, "
            f"WB checksum={_fmt(markers.get('phase3_wb_checksum_exact'))}"
        )
        lines.append(
            f"- **Source constraints**: main.c bytes={((main.get('main_c') or {}).get('bytes'))}, "
            f"zero_heap={_fmt(markers.get('zero_heap_main_c'))}, "
            f"no_printf={_fmt(markers.get('no_printf_main_c'))}, no_kernel_driver={_fmt(markers.get('no_kernel_driver_calls'))}, "
            f"linker .bss <= 2 MiB assert={_fmt(main.get('linker_ebss_assert_present'))}"
        )
        lines.append("")

        lines.append("### Shared driver/common, backend_baremetal.c & RV32 Audit")
        lines.append("")
        lines.append("| Item | Value |")
        lines.append("|---|---|")
        rows = [
            ("Static profile macros (LITENPU_PROFILE_BAREMETAL)",
             f"{json.dumps(shared.get('macros_profile_baremetal') or {}, sort_keys=True)}; "
             f"ok={_fmt(shared.get('profile_baremetal_macros_ok'))}; "
             f"runner slots={shared.get('runner_static_max_slots_baremetal_profile')}"),
            ("Runner/session static limits",
             f"layers<={shared.get('runner_static_max_layers')}, IO<={shared.get('runner_static_max_io')}, "
             f"desc_cap={shared.get('runner_static_desc_cap')}, stream_cap={shared.get('runner_static_stream_cap')}, "
             f"session_models={shared.get('session_static_models_baremetal_profile')}, "
             f"async_slots={shared.get('session_async_slots')}"),
            ("Descriptor-buffer aliasing risk",
             f"overall={_fmt(shared.get('descriptor_buffer_aliasing_risk'))}; "
             f"paths={json.dumps(shared.get('descriptor_buffer_aliasing_paths') or {}, sort_keys=True)}; "
             f"active_for_model={_fmt(pools.get('baked_graph_descriptor_aliasing_risk_active'))} — "
             f"{shared.get('descriptor_buffer_aliasing_note')}"),
            ("backend_baremetal.c",
             f"CSR cores={_fmt(back.get('auto_discover_1_to_8_cores'))}, "
             f"coalescing arena={_fmt(back.get('static_coalescing_arena_allocator'))}, "
             f"BSS fallback={back.get('default_bss_arena_bytes')}B, high-DRAM={back.get('high_dram_arena_bytes')}B, "
             f"max_blocks={back.get('max_alloc_blocks')}, wait=`{back.get('wait_irq_path')}`, "
             f"cache_sync={_fmt(back.get('cache_sync_path'))}, timer={back.get('timer_source')}"),
            ("Freestanding lint",
             f"ok={_fmt(lint.get('ok'))}, files={lint.get('files_scanned')}, "
             f"heap_hits={lint.get('heap_allocator_hit_count')}, "
             f"disallowed_headers={lint.get('disallowed_header_count')}"),
            ("RV32 cross-compile audit",
             f"available={_fmt(cross.get('available'))}, ok={_fmt(cross.get('zero_heap_and_freestanding_ok'))}, "
             f"objects={cross.get('compiled_objects')}/{cross.get('source_count')}, "
             f"forbidden_undef={cross.get('forbidden_undefined_symbols')}"),
        ]
        for k, v in rows:
            lines.append(f"| {k} | {_md_escape(v)} |")
        lines.append("")

        lines.append("### Host Mock Current Bare-Metal Main Runner Probe (HOST WALL ONLY)")
        lines.append("")
        if hprobe.get("available"):
            sp = hprobe.get("static_profile", {}) if isinstance(hprobe.get("static_profile"), dict) else {}
            rr = hprobe.get("runner_run", {}) if isinstance(hprobe.get("runner_run"), dict) else {}
            bb = hprobe.get("batch", {}) if isinstance(hprobe.get("batch"), dict) else {}
            rs = rr.get("stats", {}) if isinstance(rr.get("stats"), dict) else {}
            bs = bb.get("stats", {}) if isinstance(bb.get("stats"), dict) else {}
            rg = rr.get("gold_check", {}) if isinstance(rr.get("gold_check"), dict) else {}
            bg = bb.get("gold_check", {}) if isinstance(bb.get("gold_check"), dict) else {}
            mb = hprobe.get("shared_model_buffer_load", {}) if isinstance(hprobe.get("shared_model_buffer_load"), dict) else {}
            lines.append(
                f"- **Path**: `mock://` + real `driver/common` with `LITENPU_PROFILE_BAREMETAL=1` static pools; "
                f"`backend_baremetal.c` replaced by `backend_mock.c`/`mock_tile_exec.c` (no MMIO/cache/IRQ cost)."
            )
            lines.append(
                f"- **Static profile**: scheduler_pool_bytes={sp.get('scheduler_pool_bytes')} "
                f"(<=16KiB={_fmt(sp.get('scheduler_pool_within_16k'))}; "
                f"scope={_md_escape(sp.get('scheduler_pool_scope') or 'device+BO+job pools only')}), "
                f"static_slots_enforced={_fmt(sp.get('static_slots_enforced'))}, "
                f"enable_hw_baking={_fmt(hprobe.get('enable_hw_baking'))}; "
                f"model_load_buffer(copy_pkg_blob=false) ok={_fmt(mb.get('ok'))}"
            )
            lines.append(
                f"- **runner_run**: rc={rr.get('rc')}, 0-ULP={_fmt(rg.get('match'))} "
                f"(mismatches={rg.get('mismatches')}), hw_cycles={rs.get('hw_cycles')}, "
                f"hw_layers={rs.get('hw_layers')}, cpu_fallback_layers={rs.get('cpu_fallback_layers')}"
            )
            lines.append(
                f"- **runner_run_batch_bo**: rc={bb.get('rc')}, batch={bb.get('batch_size')}, "
                f"flags={bb.get('flags')}, dma_coherent={_fmt(bb.get('dma_coherent_flag'))}, "
                f"0-ULP={_fmt(bg.get('match'))} (mismatches={bg.get('mismatches')}), "
                f"hw_cycles={bs.get('hw_cycles')}"
            )
            tim = hprobe.get("timings_host_only_ms", {}) if isinstance(hprobe.get("timings_host_only_ms"), dict) else {}
            lines.append(
                "- **Host wall only (ms)**: "
                + ", ".join(f"{k}={_fmt(v)}" for k, v in tim.items())
            )
            if hprobe.get("hw_baking_note"):
                lines.append(f"- **Note**: {_md_escape(hprobe.get('hw_baking_note'))}")
        else:
            lines.append(
                "Skipped by option." if hprobe.get("skipped")
                else f"Unavailable: {_md_escape(hprobe.get('error') or 'unknown')}"
            )
        lines.append("")

        lines.append("### Model Compatibility, Path Comparison & Scope-Labeled Blockers")
        lines.append("")
        lines.append(
            f"- Static pools: layers={pools.get('num_layers')} <= {pools.get('runner_static_max_layers')}: "
            f"{_fmt(pools.get('layers_within_static_max'))}; IO <= {pools.get('runner_static_max_io')}: "
            f"{_fmt(pools.get('io_within_static_max'))}; arena={pools.get('arena_bytes')} B "
            f"(default BSS fallback={pools.get('backend_default_bss_arena_bytes')} B fits="
            f"{_fmt(pools.get('arena_fits_default_backend_bss_fallback'))}, high-DRAM fits="
            f"{_fmt(pools.get('arena_fits_high_dram_path'))})"
        )
        pc = bm.get("path_comparison", {}) if isinstance(bm.get("path_comparison"), dict) else {}
        lpc = pc.get("linux_path") or {}
        bpc = pc.get("current_baremetal_main_path") or {}
        lines.append(
            f"- Linux path: kernel_driver={_fmt(lpc.get('requires_kernel_driver'))}, "
            f"adapter_layout/fp32={_fmt(lpc.get('adapter_layout_transpose_required'))}/"
            f"{_fmt(lpc.get('adapter_fp32_boundary_required'))}, "
            f"batch_fastpath={_fmt(lpc.get('batch_fastpath_eligible_pure_hw_single_seg'))}"
        )
        lines.append(
            f"- Current bare-metal main path: kernel_driver={_fmt(bpc.get('requires_kernel_driver'))}, "
            f"uses_driver_common_runner={_fmt(bpc.get('uses_driver_common_runner'))}, "
            f"backend_baremetal={_fmt(bpc.get('uses_backend_baremetal'))}, "
            f"raw_quantized_io={_fmt(bpc.get('raw_quantized_io_expected'))}, "
            f"l2_size_bytes={bpc.get('configured_l2_size_bytes')}, "
            f"dual_cache_flush_active={_fmt(bpc.get('dual_cache_flush_cost_active'))}, "
            f"host_probe={_fmt(bpc.get('host_mock_runner_probe_available'))}, "
            f"run/batch 0-ULP={_fmt(bpc.get('host_probe_runner_run_0ulp'))}/"
            f"{_fmt(bpc.get('host_probe_batch_0ulp'))}"
        )
        blockers = bm.get("blockers", {}) if isinstance(bm.get("blockers"), dict) else {}
        lines.append("")
        lines.append("| Scope | Blocker | Active for model | Source |")
        lines.append("|---|---|---|---|")
        for scope_key, scope_label in (("linux_only", "Linux-only"), ("baremetal_only", "Bare-metal main"), ("shared", "Shared")):
            for b in blockers.get(scope_key, []) or []:
                lines.append(
                    f"| {scope_label} | `{b.get('id')}` | {_fmt(b.get('active_for_model'))} | "
                    f"{_md_escape(b.get('source'))} |"
                )
        lines.append("")
    hints = ready.get("hints", []) if isinstance(ready, dict) else []
    if hints:
        lines.append("## Findings-Ready Hints")
        lines.append("")
        for h in hints:
            lines.append(
                f"- **[{h.get('necessity')}/{h.get('criticality')}; stack={h.get('stack', '-')}; "
                f"path={h.get('path_relevance', '-')}] `{h.get('layer_id')}` — {h.get('title')}**"
            )
            if h.get("summary"):
                lines.append(f"  - {h.get('summary')}")
            if h.get("recommendation"):
                lines.append(f"  - Recommendation: {h.get('recommendation')}")
        lines.append("")

    lines.append("## Findings-Ready Metrics")
    lines.append("")
    metrics = ready.get("metrics", {}) if isinstance(ready, dict) else {}
    lines.append("```json")
    lines.append(json.dumps(to_jsonable(metrics), indent=2, sort_keys=True))
    lines.append("```")
    lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def render_index_markdown(profiles: list[dict[str, Any]], *, title: str = "LiteNPU Profiling Batch Index") -> str:
    lines = [f"# {title}", ""]
    lines.append(f"- **Profiles**: {len(profiles)}")
    lines.append(f"- **Generated**: {utc_now_iso()}")
    lines.append(
        "- **Scope note**: LXSL legacy scheduler/firmware is excluded because current bare-metal main "
        "(`demo/baremetal/main.c`) does not use it."
    )
    lines.append("")
    lines.append(
        "| Model | Category | Family | Config | Features | Layers | HW(incl hyb)/Hyb/CPU/Alias | "
        "Pure 1-seg | Steps | Ops ratio | c_sw cycles | HW% | Adapter disabled subgraphs | Probe last ms | "
        "BM main probe | BM run 0-ULP | BM batch 0-ULP | BM sched pool B | BM cross OK |"
    )
    lines.append("|---|---|---|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|---|---|---|---|---:|")
    for p in profiles:
        s = compact_profile_summary(p)
        lines.append(
            f"| `{s['model']}` | {s['category']} | {s['family']} | `{s['config']}` | "
            f"`{s['features']}` | {_fmt(s['num_layers'])} | "
            f"{_fmt(s['hw_layers'])}/{_fmt(s['hybrid_layers'])}/{_fmt(s['cpu_fallback_layers'])}/{_fmt(s['alias_layers'])} | "
            f"{_fmt(s['pure_hw_single_seg'])} | {_fmt(s['num_steps'])} | "
            f"{_fmt(s['padded_ratio'], 4)} | {_fmt(s['c_sw_total_cycles'])} | "
            f"{_fmt(s['c_sw_hw_dispatch_pct'])} | {_fmt(s['ort_disabled_subgraphs'])} | "
            f"{_fmt(s['driver_probe_last_run_ms'])} | {_fmt(s['baremetal_host_runner_probe_available'])} | "
            f"{_fmt(s['baremetal_runner_run_0ulp'])} | {_fmt(s['baremetal_batch_0ulp'])} | "
            f"{_fmt(s['baremetal_scheduler_pool_bytes'])} | {_fmt(s['baremetal_cross_compile_ok'])} |"
        )
    lines.append("")
    errors = [(p.get("model", {}).get("name"), e) for p in profiles for e in (p.get("errors") or [])]
    if errors:
        lines.append("## Errors / Warnings")
        lines.append("")
        for name, err in errors:
            lines.append(f"- `{name}`: {err}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


__all__ = [
    "to_jsonable",
    "write_json",
    "utc_now_iso",
    "compact_profile_summary",
    "render_model_markdown",
    "render_index_markdown",
]
