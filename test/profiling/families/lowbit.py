#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Low-bit / FULL family analyser for the shared profiling toolkit.

Consumes the canonical ``litenpu.profiling.v1`` JSON profiles produced by
``test/profiling/profile_model.py`` for the three representative low-bit
models (`resnet18_w4`, `vit_w4`, `smollm2_w4`, baseline + sensitivity), computes
W4A8 group-quant / packing / padding / descriptor / cycle attributions, and
emits validated ``litenpu.findings.v1`` findings to
``test/profiling/reports/lowbit_findings.{json,md}``.

Only reads production sources and profiling artifacts; does not modify
production code or shared toolkit modules.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from test.profiling.findings import emit_findings, make_finding  # noqa: E402

MODELS = ("resnet18_w4", "vit_w4", "smollm2_w4")
FAMILY = {
    "resnet18_w4": "classification",
    "vit_w4": "vision_transformer",
    "smollm2_w4": "llm",
}


def _align_up(a: int, b: int) -> int:
    return ((a + b - 1) // b) * b


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_profiles(profile_dir: Path, config: str) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for model in MODELS:
        p = profile_dir / config / model / f"{config}.json"
        if p.is_file():
            out[model] = load_json(p)
    return out


def _w4_layer_pack_bytes(profile: dict[str, Any], layer: dict[str, Any]) -> dict[str, int]:
    """Recompute the exact W4 packed bytes (raw nibbles + group headers) for one layer."""
    cfg = profile["config"]
    tn, tk, dma = int(cfg["tile_n"]), int(cfg["tile_k"]), int(cfg["dma_bytes"])
    n = int(layer["out_c"])
    gs = int(layer["weight_quant"]["group_size"])
    if layer["op"] == "CONV2D":
        kh, kw = int(layer["kernel"][0]), int(layer["kernel"][1])
        if layer.get("spatial_im2col") and (int(layer["in_c"]) % tk) != 0:
            k_pad = kh * kw * _align_up(int(layer["in_c"]), tk)
        else:
            k_pad = _align_up(kh * kw * int(layer["in_c"]), tk)
    else:
        k_pad = _align_up(int(layer["in_c"]), tk)
    n_pad = _align_up(n, tn)
    n_tiles = n_pad // tn
    num_kt = k_pad // tk
    raw = n_tiles * num_kt * ((tn * tk) // 2)
    if gs:
        n_grp = math.ceil(k_pad / gs)
        hdr = n_tiles * n_grp * _align_up(2 * tn, dma)
    else:
        n_grp, hdr = 0, 0
    return {
        "n_pad": n_pad,
        "k_pad": k_pad,
        "n_tiles": n_tiles,
        "k_tiles": num_kt,
        "raw_bytes": raw,
        "header_bytes": hdr,
        "total_bytes": raw + hdr,
        "n_groups": n_grp,
    }


def analyze_profile(profile: dict[str, Any]) -> dict[str, Any]:
    comp = profile["compile"]
    cfg = profile["config"]
    layers = profile["layers"]
    lp = profile["phases"]["c_sw_runtime"]["layer_profile"]
    by_idx = {int(x["index"]): x for x in lp}
    total_cycles = sum(int(x["total_cycles"]) for x in lp)

    by_op_cycles: dict[str, int] = {}
    by_op_tiles: dict[str, int] = {}
    for l in layers:
        row = by_idx.get(int(l["index"]), {})
        op = l["op"]
        by_op_cycles[op] = by_op_cycles.get(op, 0) + int(row.get("total_cycles", 0) or 0)
        by_op_tiles[op] = by_op_tiles.get(op, 0) + int(row.get("tile_dispatches", 0) or 0)

    w4_layers = [l for l in layers if l["weight_quant"]["is_w4"]]
    w4_rows = []
    w4_raw_total = w4_hdr_total = w4_pack_total = 0
    w4_dma_total = w4_hdr_dma_total = 0
    w4_cycles = 0
    w4_tiles = 0
    for l in w4_layers:
        pack = _w4_layer_pack_bytes(profile, l)
        m_log = int(l["out_h"]) * int(l["out_w"])
        m_tiles = math.ceil(m_log / int(cfg["tile_m"]))
        row = by_idx.get(int(l["index"]), {})
        cyc = int(row.get("total_cycles", 0) or 0)
        tiles = int(row.get("tile_dispatches", 0) or 0)
        w4_rows.append({
            "index": int(l["index"]),
            "name": l["name"],
            "op": l["op"],
            "group_size": int(l["weight_quant"]["group_size"]),
            "uint4": bool(l["weight_quant"]["is_uint4"]),
            "m_tiles": m_tiles,
            "padded_ratio": l.get("padded_ratio"),
            "cycles": cyc,
            "tile_dispatches": tiles,
            "padded_ops": int(l.get("padded_ops", 0) or 0),
            "logical_ops": int(l.get("logical_ops", 0) or 0),
            **pack,
        })
        w4_raw_total += pack["raw_bytes"]
        w4_hdr_total += pack["header_bytes"]
        w4_pack_total += pack["total_bytes"]
        w4_dma_total += pack["total_bytes"] * m_tiles
        w4_hdr_dma_total += pack["header_bytes"] * m_tiles
        w4_cycles += cyc
        w4_tiles += tiles

    # ResNet / ViT entry channel pad expands RGB input C=3 to 16 for SPATIAL2D.
    entry_pad = next((l for l in layers if l["name"].startswith("entry_ch_align_pad")), None)
    entry_pad_metrics: dict[str, Any] = {}
    if entry_pad is not None:
        next_conv = next((l for l in layers if l["op"] == "CONV2D"), None)
        in_c_raw = int(entry_pad["in_c"])
        in_c_pad = int(entry_pad["out_c"])
        hidden = 0
        if next_conv is not None and int(next_conv.get("logical_ops") or 0) > 0:
            hidden = int(next_conv["logical_ops"]) - int(round(int(next_conv["logical_ops"]) * in_c_raw / in_c_pad))
        entry_pad_metrics = {
            "layer": entry_pad["name"],
            "in_c": in_c_raw,
            "out_c": in_c_pad,
            "channel_expansion": round(in_c_pad / max(1, in_c_raw), 2),
            "stem_layer": next_conv["name"] if next_conv else None,
            "hidden_stem_padded_ops": hidden,
            "hidden_share_of_reported_padded_ops": round(100.0 * hidden / max(1, comp["padded_ops_per_inf"]), 1),
        }

    # Constant materialization GEMMs (compiler/onnx_frontend/context.py).
    const_rows = []
    const_tiles = 0
    const_w_bytes = 0
    const_e_bytes = 0
    # Unique weight/epilogue offset spans; the first layer touching an offset owns it.
    w_sorted = sorted({int(l["weight_pkg_off"]) for l in layers if l.get("weight_pkg_off")})
    e_sorted = sorted({int(l["epilogue_pkg_off"]) for l in layers if l.get("epilogue_pkg_off")})
    w_span = {
        off: (w_sorted[i + 1] if i + 1 < len(w_sorted) else int(comp["weights_bytes"])) - off
        for i, off in enumerate(w_sorted)
    }
    e_span = {
        off: (e_sorted[i + 1] if i + 1 < len(e_sorted) else int(comp["epilogue_bytes"])) - off
        for i, off in enumerate(e_sorted)
    }
    weights_first_owner, epi_first_owner = {}, {}
    for l in layers:
        wo, eo = l.get("weight_pkg_off"), l.get("epilogue_pkg_off")
        if wo is not None and wo not in weights_first_owner:
            weights_first_owner[wo] = int(l["index"])
        if eo is not None and eo not in epi_first_owner:
            epi_first_owner[eo] = int(l["index"])
    for l in layers:
        if not l["name"].startswith("const_load_"):
            continue
        row = by_idx.get(int(l["index"]), {})
        tiles = int(row.get("tile_dispatches", 0) or 0)
        # const_load_* is lowered as an INT8 GEMM [n_padded, k_padded] with per-channel
        # epilogue; compute the sizes directly from geometry (offsets can alias defaults).
        n_pad = int(l.get("n_padded") or 0)
        k_pad = int(l.get("k_padded") or 0)
        wb = n_pad * k_pad if not l["weight_quant"]["is_w4"] else w_span.get(l.get("weight_pkg_off"), 0)
        eb = (n_pad * 12) if l["weight_quant"].get("per_channel") else 12
        const_tiles += tiles
        const_w_bytes += wb
        const_e_bytes += eb
        const_rows.append({
            "index": int(l["index"]),
            "name": l["name"],
            "execution_class": l["execution_class"],
            "n_padded": l.get("n_padded"),
            "k_padded": l.get("k_padded"),
            "tile_dispatches": tiles,
            "cycles": int(row.get("total_cycles", 0) or 0),
            "padded_ops": int(l.get("padded_ops", 0) or 0),
            "weight_bytes": wb,
            "epilogue_bytes": eb,
            "total_pkg_bytes": wb + eb,
        })

    total_tiles = sum(by_op_tiles.values())
    norm_cycles = sum(by_op_cycles.get(op, 0) for op in ("LAYERNORM", "RMSNORM", "SOFTMAX_FP32"))
    adapter = profile.get("adapter_analysis", {})
    boundary_io = adapter.get("boundary_io", {})
    partitioners = adapter.get("partitioners", {})
    driver_analysis = profile.get("driver_analysis", {})
    bm = profile.get("baremetal_analysis", {})
    bm_probe = bm.get("host_runner_probe", {})
    phases = profile.get("phases", {})
    dp = phases.get("driver_probe", {})

    top_layers = []
    for l in layers:
        row = by_idx.get(int(l["index"]), {})
        if int(row.get("total_cycles", 0) or 0) > 0:
            top_layers.append({
                "index": int(l["index"]),
                "name": l["name"],
                "op": l["op"],
                "cycles": int(row["total_cycles"]),
                "pct_total_run": row.get("pct_total_run"),
                "tile_dispatches": int(row.get("tile_dispatches", 0) or 0),
                "padded_ratio": l.get("padded_ratio"),
            })
    top_layers.sort(key=lambda r: -r["cycles"])

    return {
        "model": profile["model"]["name"],
        "category": profile["model"]["category"],
        "family": profile["model"]["family"],
        "features": comp["features"],
        "feature_mask": comp["required_feature_mask"],
        "config": cfg,
        "compile": {
            "num_layers": comp["num_layers"],
            "hw_layers": comp["hw_layers"],
            "pure_hw_layers": comp["pure_hw_layers"],
            "hybrid_layers": comp["hybrid_layers"],
            "cpu_fallback_layers": comp["cpu_fallback_layers"],
            "alias_layers": comp["alias_layers"],
            "num_steps": comp["num_steps"],
            "hw_segments": comp["hw_segments"],
            "hw_submission_estimate": comp["hw_submission_estimate"],
            "pure_hw_single_seg": comp["pure_hw_single_seg"],
            "estimated_total_tile_descriptors": comp["estimated_total_tile_descriptors"],
            "logical_ops_per_inf": comp["logical_ops_per_inf"],
            "padded_ops_per_inf": comp["padded_ops_per_inf"],
            "padded_ratio": comp["padded_ratio"],
            "logical_w4_macs_per_inf": comp["logical_w4_macs_per_inf"],
            "padded_w4_macs_per_inf": comp["padded_w4_macs_per_inf"],
            "weights_bytes": comp["weights_bytes"],
            "epilogue_bytes": comp["epilogue_bytes"],
            "pkg_bytes": comp["pkg_bytes"],
            "arena_bytes": comp["arena_bytes"],
            "cpu_fallback_reasons": comp["cpu_fallback_reasons"],
            "hybrid_reasons": comp["hybrid_reasons"],
        },
        "weight_quant": comp["weight_quant"],
        "w4": {
            "layers": w4_rows,
            "raw_bytes": w4_raw_total,
            "header_bytes": w4_hdr_total,
            "pack_bytes": w4_pack_total,
            "header_pct_of_w4": round(100.0 * w4_hdr_total / w4_pack_total, 1) if w4_pack_total else 0.0,
            "header_pct_of_all_weights": round(100.0 * w4_hdr_total / max(1, comp["weights_bytes"]), 1),
            "weight_dma_bytes_per_inf": w4_dma_total,
            "header_dma_bytes_per_inf": w4_hdr_dma_total,
            "header_pct_of_w4_dma": round(100.0 * w4_hdr_dma_total / w4_dma_total, 1) if w4_dma_total else 0.0,
            "cycles": w4_cycles,
            "cycle_share_pct": round(100.0 * w4_cycles / max(1, total_cycles), 1),
            "tile_dispatches": w4_tiles,
            "tile_share_pct": round(100.0 * w4_tiles / max(1, total_tiles), 1),
        },
        "cycles": {
            "total": total_cycles,
            "by_op": by_op_cycles,
            "by_op_tiles": by_op_tiles,
            "norm_softmax_cycles": norm_cycles,
            "norm_softmax_share_pct": round(100.0 * norm_cycles / max(1, total_cycles), 1),
            "top_layers": top_layers[:12],
            "tile_dispatches": total_tiles,
        },
        "entry_pad": entry_pad_metrics,
        "const_materialization": {
            "layers": const_rows,
            "tile_dispatches": const_tiles,
            "tile_share_pct": round(100.0 * const_tiles / max(1, total_tiles), 1),
            "weight_bytes": const_w_bytes,
            "epilogue_bytes": const_e_bytes,
            "pkg_bytes": const_w_bytes + const_e_bytes,
            "pkg_share_pct": round(100.0 * (const_w_bytes + const_e_bytes) / max(1, comp["pkg_bytes"]), 1),
        },
        "adapter": {
            "disabled_subgraphs": partitioners.get("summary", {}).get("disabled_subgraphs"),
            "disabled_delegated": partitioners.get("summary", {}).get("disabled_delegated_nodes_estimate"),
            "disabled_remaining_cpu": partitioners.get("summary", {}).get("disabled_remaining_cpu_nodes"),
            "auto_cpu_subgraphs": partitioners.get("summary", {}).get("auto_cpu_subgraphs"),
            "auto_cpu_delegated": partitioners.get("summary", {}).get("auto_cpu_delegated_nodes_estimate"),
            "disabled_rejected_by_reason": partitioners.get("policies", {}).get("disabled", {}).get("predicate_rejected_by_reason"),
            "compiler_policy_blocked": adapter.get("compiler_policy_cross_check", {}).get("disabled_policy_blocked_by_compiler_cpu_layers"),
            "layout_inputs": boundary_io.get("layout_transpose", {}).get("input_count"),
            "layout_outputs": boundary_io.get("layout_transpose", {}).get("output_count"),
            "fp32_quant_inputs": boundary_io.get("fp32_boundary", {}).get("quantize_inputs"),
            "fp32_dequant_outputs": boundary_io.get("fp32_boundary", {}).get("dequantize_outputs"),
            "copy_passes": boundary_io.get("estimated_copy_pass_count"),
            "copy_bytes": boundary_io.get("estimated_copy_bytes_total"),
        },
        "driver": {
            "pure_hw_single_seg": driver_analysis.get("runner_plan", {}).get("pure_hw_single_seg"),
            "num_steps": driver_analysis.get("runner_plan", {}).get("num_steps"),
            "run_batch_fastpath_eligible": driver_analysis.get("session_boundary", {}).get("run_batch_fastpath_eligible"),
            "async_submit_fastpath_eligible": driver_analysis.get("session_boundary", {}).get("async_submit_fastpath_eligible"),
            "direct_in_static_eligible": driver_analysis.get("direct_io_eligibility", {}).get("direct_in_static_eligible"),
            "direct_in_reason": driver_analysis.get("direct_io_eligibility", {}).get("direct_in_reason"),
            "direct_out_static_eligible": driver_analysis.get("direct_io_eligibility", {}).get("direct_out_static_eligible"),
            "direct_out_reason": driver_analysis.get("direct_io_eligibility", {}).get("direct_out_reason"),
            "probe_mode": dp.get("mode"),
            "probe_run_error": dp.get("run_error", ""),
            "probe_runs": [
                {
                    "rc": r.get("rc"),
                    "session_run_ms": round(r.get("derived", {}).get("session_run_wall_ns", 0) / 1e6, 4),
                    "runner_ms": round(r.get("derived", {}).get("runner_execution_wall_ns", 0) / 1e6, 4),
                    "quantize_us": round(r.get("derived", {}).get("quantize_fp32_wall_ns", 0) / 1e3, 2),
                    "dequantize_us": round(r.get("derived", {}).get("dequantize_fp32_wall_ns", 0) / 1e3, 2),
                    "other_boundary_us": round(r.get("derived", {}).get("other_session_boundary_wall_ns", 0) / 1e3, 2),
                }
                for r in dp.get("runs", [])[:2]
            ],
        },
        "baremetal": {
            "static_pools": bm.get("model_baremetal", {}).get("static_pool_checks", {}),
            "runner_run_0ulp": bm_probe.get("runner_run", {}).get("gold_check", {}).get("match"),
            "batch_0ulp": bm_probe.get("batch", {}).get("gold_check", {}).get("match"),
            "scheduler_pool_bytes": (bm_probe.get("static_profile") or {}).get("scheduler_pool_bytes"),
            "scheduler_pool_within_16k": (bm_probe.get("static_profile") or {}).get("scheduler_pool_within_16k"),
            "descriptor_aliasing_risk_active": bm.get("model_baremetal", {}).get("static_pool_checks", {}).get("baked_graph_descriptor_aliasing_risk_active"),
            "cross_compile_ok": (bm.get("cross_compile_audit") or {}).get("zero_heap_and_freestanding_ok"),
            "cross_compile_objects": (bm.get("cross_compile_audit") or {}).get("compiled_objects"),
            "active_blockers": [
                b.get("id")
                for grp in ("linux_only", "baremetal_only", "shared")
                for b in (bm.get("blockers", {}) or {}).get(grp, [])
                if b.get("active_for_model")
            ],
        },
        "phases": {
            "compile_ms": phases.get("weight_pack_unpack", {}).get("compile_elapsed_ms"),
            "host_probe_model_load_ms": phases.get("weight_pack_unpack", {}).get("host_probe_model_load_wall_ms"),
            "cache_sync_hal_flushes": phases.get("cache_sync", {}).get("hal_cache_flushes"),
            "cpu_fallback_cycles": phases.get("cpu_fallback", {}).get("cycles"),
            "im2col_cycles": phases.get("im2col_prepass", {}).get("cycles"),
            "io_copy_cycles": phases.get("staging_copy", {}).get("cycles"),
        },
    }


def analyze_sensitivity(profile_dir: Path) -> list[dict[str, Any]]:
    rows = []
    for model in MODELS:
        p = profile_dir / "sensitivity" / model / "sensitivity.json"
        if not p.is_file():
            rows.append({"model": model, "status": "missing", "error": f"missing {p}"})
            continue
        d = load_json(p)
        comp = d.get("compile", {})
        rows.append({
            "model": model,
            "compile_status": comp.get("status"),
            "error": comp.get("error"),
            "tile_k": d.get("config", {}).get("tile_k"),
            "group_quant_layers": (d.get("compile", {}).get("weight_quant") or {}).get("group_quant_layers"),
            "errors": d.get("errors", []),
        })
    return rows


def build_findings(
    analyses: dict[str, dict[str, Any]],
    sensitivity: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    A = analyses
    r, v, s = A["resnet18_w4"], A["vit_w4"], A["smollm2_w4"]
    findings: list[dict[str, Any]] = []

    sens_models = "resnet18_w4,vit_w4,smollm2_w4"
    findings.append(make_finding(
        finding_id="lowbit-01-group-size-sensitivity",
        title="W4A8 group_size=16 models fail sensitivity geometry compile at tile_k=32",
        layer="compiler_rtl_adjacent",
        stack="shared",
        path_relevance="shared",
        necessity="must_fix",
        criticality="high",
        model=sens_models,
        family="lowbit",
        config="sensitivity",
        summary=(
            "All three W4A8 GROUP_QUANT models use native group_size=16 and the sensitivity preset "
            "(tile_m=16, tile_n=32, tile_k=32) rejects any group_size that is not a multiple of tile_k. "
            "Compilation aborts in lowering with ValueError before plan/c_sw/adapter/bare-metal profiling; "
            "there is no CPU fallback, re-quantization, or geometry-adjusted fallback. Baseline tile_k=16 "
            "compiles and runs 0-ULP. The same group_size % tile_k == 0 restriction is duplicated in the "
            "Python packers, shared C weight packer, cmd builder, and RTL window_cfg group shift encoding."
        ),
        evidence=[
            f"resnet18_w4 sensitivity: {sensitivity[0].get('error')}",
            f"vit_w4 sensitivity: {sensitivity[1].get('error')}",
            f"smollm2_w4 sensitivity: {sensitivity[2].get('error')}",
            f"baseline group_quant_layers: resnet18_w4={r['weight_quant']['group_quant_layers']}, "
            f"vit_w4={v['weight_quant']['group_quant_layers']}, smollm2_w4={s['weight_quant']['group_quant_layers']}",
            "compiler/lowering.py:584-587 rejects grp_sz % tk != 0; common.py:2612,2686,2712,2953 enforce the same in packers.",
            "driver/common/litenpu_weight_pack.c:96-108 and driver/common/litenpu_cmd_builder.c:796-805 require group_size >= tk and multiple of tk.",
            "RTL encodes only one shift window_cfg[7:4]=log2(group_size/tile_k) in 0..4 (common.py:565-571, core/engine.py:944, core/unpack.py); group_size < tile_k has no representation.",
            "Sensitivity profiles recorded compile_status=error for 3/3 models and no downstream stages ran (no fallback layers to report because compile aborted).",
        ],
        locations=[
            "compiler/lowering.py:575-590",
            "common.py:2610-2720",
            "common.py:2950-2960",
            "core/engine.py:940-960",
            "core/unpack.py:50-180",
            "driver/common/litenpu_weight_pack.c:90-110",
            "driver/common/litenpu_cmd_builder.c:796-805",
            "driver/common/litenpu_runner.c:1010-1025",
        ],
        metrics={
            "sensitivity_failed_models": 3,
            "sensitivity_tile_k": 32,
            "native_group_size": 16,
            "baseline_group_quant_layers": {
                "resnet18_w4": r["weight_quant"]["group_quant_layers"],
                "vit_w4": v["weight_quant"]["group_quant_layers"],
                "smollm2_w4": s["weight_quant"]["group_quant_layers"],
            },
            "failed_at_layer": {
                "resnet18_w4": "s1_c1_16",
                "vit_w4": "mhsa_37_q_38",
                "smollm2_w4": "b0_cmhsa_21_q_22_mm",
            },
            "fallback_paths_tried": 0,
        },
        recommendation=(
            "Decide and document geometry policy for W4A8 group quant. To actually support tile_k > group_size, "
            "extend the group header and WeightUnpacker to sub-tile group scales (e.g. two group_mult/group_wzp "
            "subgroups inside a 32-wide K tile) and update Python/compiler packers, shared C packer, runner/cmd "
            "builder, HAL/mock emulator, and RTL together. Otherwise fail early in the CLI with an actionable "
            "geometry/group-size message and expose a legal re-quantized group_size>=tile_k path. Risk: high RTL "
            "and package-layout change; benefit: unlocks sensitivity/tile_k=32 geometry and its 2x MAC throughput "
            "for group_size=16 models."
        ),
        tags=["w4a8", "group-quant", "compile-error", "sensitivity", "rtl-enabler", "shared"],
    ))

    # Constant tensor materialization as GEMMs (context.py materialize_const_tensor).
    const_ev = []
    const_metrics: dict[str, Any] = {}
    for m in (v, s):
        cm = m["const_materialization"]
        const_metrics[m["model"]] = {
            "tile_dispatches": cm["tile_dispatches"],
            "total_tiles": m["cycles"]["tile_dispatches"],
            "tile_share_pct": cm["tile_share_pct"],
            "package_bytes": cm["pkg_bytes"],
            "package_share_pct": cm["pkg_share_pct"],
        }
        for cr in cm["layers"]:
            const_ev.append(
                f"{m['model']} L{cr['index']} {cr['name']} ({cr['execution_class']}): "
                f"n_pad={cr['n_padded']} k_pad={cr['k_padded']} tiles={cr['tile_dispatches']} "
                f"weight={cr['weight_bytes']}B epilogue={cr['epilogue_bytes']}B total={cr['total_pkg_bytes']}B "
                f"({cm['tile_share_pct']}% of model tile dispatches; const pkg share {cm['pkg_share_pct']}%)"
            )
    findings.append(make_finding(
        finding_id="lowbit-02-const-materialization",
        title="Constant tensors materialized as zero-weight GEMMs dominate ViT/SmolLM package and tile descriptors",
        layer="compiler_rtl_adjacent",
        stack="shared",
        path_relevance="shared",
        necessity="should_fix",
        criticality="high",
        model="vit_w4,smollm2_w4",
        family="lowbit",
        config="baseline",
        summary=(
            "compiler/onnx_frontend/context.py materialize_const_tensor() lowers constant QDQ tensors "
            "(ViT cls_token/pos_embed, SmolLM pos_emb) into a GEMM with all-zero INT8 weights and a per-channel "
            "epilogue carrying the constant bias. The GEMM wastes n_pad*k_pad weight bytes and 12B/channel epilogue "
            "bytes, expands each constant into n_pad/tile_n tile descriptors, and (ViT) introduces im2col/pad_2d hybrid "
            "CPU prepass. Vit vit_w4 const_load_7 alone is 25,600B weights + 19,200B epilogue = 44,800B (74.2% of the "
            "60,416B package) and 100/224 tile dispatches (44.6%); both const GEMMs are 45.5% of descriptors and 75.6% "
            "of package. SmolLM const_load_1 is 77,824B weights + 14,592B epilogue = 92,416B (53.8% of 171,648B package) "
            "and 76/284 tile dispatches (26.8%)."
        ),
        evidence=const_ev + [
            "compiler/onnx_frontend/context.py:1627-1703 and 1760-1820 create GEMM with weights_nhwc_i8=zeros((n_elem,k_anchor)) and bias=const; weights are never useful.",
            "vit_w4 const_load_7 is hybrid (im2col_cpu_prepass,pad_2d_cpu_prepass) with padded_ratio=85.33; logical_ops=9,600 vs padded_ops=819,200 (30.1% of total padded ops).",
            "smollm2_w4 const_load_1 is hw pure with padded_ratio=16.0; logical_ops=155,648 vs padded_ops=2,490,368 (30.0% of total padded ops).",
            "ViT package 60,416B -> ~15KB and tile descriptors 224 -> 122 if const GEMMs become direct constant copies; SmolLM package 171,648B -> ~79KB and descriptors 284 -> 208.",
        ],
        locations=[
            "compiler/onnx_frontend/context.py:1589-1715",
            "compiler/onnx_frontend/context.py:1750-1835",
            "compiler/lowering.py:559-690",
            "driver/common/litenpu_runner.c:1418-1545",
            "driver/common/litenpu_runner.c:4701-4810",
        ],
        metrics=const_metrics,
        recommendation=(
            "Represent constant tensors as read-only initializer/constant blobs in the package (and BO) and load them "
            "with one DMA copy/copy_2d descriptor (or bind downstream layers directly to the constant BO) instead of a "
            "zero-weight GEMM. This removes zero weights, 12B/channel epilogues, n_pad/tile_n descriptors, and ViT's "
            "hybrid CPU prepass. Existing DMA2DOpEngine COPY_2D can implement the copy; no new compute RTL is needed, "
            "only package/runner constant-region support. Risk: low-medium (package format/runner pointer resolution); "
            "benefit: ~74%/54% package reduction and ~45%/27% descriptor reduction on ViT/SmolLM proxies."
        ),
        tags=["const-materialization", "package-footprint", "descriptors", "epilogue", "hybrid", "rtl-enabler"],
    ))

    # W4 group header overhead.
    w4_ev = []
    w4_metrics: dict[str, Any] = {}
    for m in (r, v, s):
        w = m["w4"]
        w4_metrics[m["model"]] = {
            "w4_layers": len(w["layers"]),
            "raw_bytes": w["raw_bytes"],
            "header_bytes": w["header_bytes"],
            "header_pct_of_w4": w["header_pct_of_w4"],
            "header_pct_of_all_weights": w["header_pct_of_all_weights"],
            "weight_dma_bytes_per_inf": w["weight_dma_bytes_per_inf"],
            "header_dma_bytes_per_inf": w["header_dma_bytes_per_inf"],
            "header_pct_of_w4_dma": w["header_pct_of_w4_dma"],
            "w4_cycle_share_pct": w["cycle_share_pct"],
            "w4_tile_share_pct": w["tile_share_pct"],
        }
        w4_ev.append(
            f"{m['model']}: W4 pack={w['pack_bytes']}B (raw={w['raw_bytes']}B + headers={w['header_bytes']}B, "
            f"+{w['header_pct_of_w4']}%), header share of all weights={w['header_pct_of_all_weights']}%; "
            f"per-inf W4 weight DMA={w['weight_dma_bytes_per_inf']}B incl headers={w['header_dma_bytes_per_inf']}B "
            f"({w['header_pct_of_w4_dma']}% over M tiles); W4 cycles={w['cycle_share_pct']}%, W4 tiles={w['tile_share_pct']}%"
        )
    findings.append(make_finding(
        finding_id="lowbit-03-w4-group-header-overhead",
        title="W4A8 GROUP_QUANT headers add +25% weight-stream bytes and a LOAD_GRP_HDR DMA/FSM step per K-tile",
        layer="compiler_rtl_adjacent",
        stack="shared",
        path_relevance="shared",
        necessity="should_fix",
        criticality="medium",
        model="resnet18_w4,vit_w4,smollm2_w4",
        family="lowbit",
        config="baseline",
        summary=(
            "At baseline tile_n=16, tile_k=16, dma_bytes=16 and group_size=16, every W4 K-tile is one quantization "
            "group and is packed with a 32B group header (2B per channel, 10-bit g_mult + 6-bit g_wzp) in front of "
            "the 128B raw nibble tile: +25% W4 payload bytes. Because output-stationary tiling reloads weights per M "
            "tile, headers are 17.9-20.0% of W4 weight DMA (10,240B=7.6% of all weights on smollm2_w4). RTL emits one "
            "combined header+weight DMA per group K-tile and routes it through LOAD_GRP_HDR before LOAD_W, adding "
            "state/beat overhead; group_size=32 (vit fc2) halves header overhead to 12.5%. No runtime repack exists: "
            "weights are packed at compile time and unpacked online by WeightUnpacker."
        ),
        evidence=w4_ev + [
            "pack_weights_w4_to_tiles() interleaves pack_group_quant_header(2*TN bytes, aligned to dma_bytes) before each group (common.py:2675-2820).",
            "TileEngine issues cur_w_bytes=grp_hdr_bytes+w4_tile_bytes when ld_is_grp_head and transitions LOAD_GRP_HDR -> LOAD_W (core/engine.py:2145-2350); WeightPingPongBuffer holds grp_mult/wzp registers (core/buffers.py:1030-1140); WeightUnpacker applies per-group g_mult/g_wzp (core/unpack.py:1-308).",
            "runner_gemm_ntile_weight_bytes/cmdb_gemm_ntile_weight_bytes model the same num_groups*hdr_bytes+num_kt*ktile_b for bounds and offsets (driver/common/litenpu_runner.c:530-580, driver/common/litenpu_cmd_builder.c:160-210).",
            "Compile-time weight packing: compile_elapsed_ms resnet=15.7, vit=37.3, smollm=95.5 (host Python); no runtime repack phase in c_sw.",
        ],
        locations=[
            "common.py:2560-2820",
            "core/engine.py:2145-2350",
            "core/buffers.py:1030-1140",
            "core/unpack.py:1-308",
            "driver/common/litenpu_runner.c:530-580",
            "driver/common/litenpu_cmd_builder.c:160-210",
        ],
        metrics=w4_metrics,
        recommendation=(
            "Keep group metadata but reduce/decouple its stream cost: (a) reuse each W4 weight/header N-tile across "
            "multiple M tiles (weight-stationary reuse or larger tile_m) so headers are not re-fetched per M tile; "
            "(b) optionally fetch group metadata into a compact per-N-tile metadata buffer separate from weight beats "
            "to avoid interleaved header beats/LOAD_GRP_HDR transitions; (c) support group_size>tile_k with subgroup "
            "metadata where applicable. Header bytes themselves are inherent to 2B/channel/group at 4-bit weights, "
            "so do not expect elimination without changing quantization granularity. Risk: medium (weight loader FSM/"
            "metadata buffer); benefit: recovers 18-20% W4 weight-stream bytes and removes header beats per K-tile."
        ),
        tags=["w4a8", "group-quant", "weight-layout", "dma", "rtl-enabler"],
    ))

    # Small-M tiling / weight reload / padded metric.
    small_m_ev = [
        f"smollm2_w4: W4 layers=14 with M=19 -> 2 M tiles each (tile_m=16); W4 weight+header DMA {s['w4']['weight_dma_bytes_per_inf']}B vs {s['w4']['pack_bytes']}B one-pass; W4 tile dispatches {s['w4']['tile_dispatches']}/{s['cycles']['tile_dispatches']} ({s['w4']['tile_share_pct']}%).",
        f"vit_w4: W4 layers=6 with M=50 -> 4 M tiles each; W4 weight+header DMA {v['w4']['weight_dma_bytes_per_inf']}B vs {v['w4']['pack_bytes']}B one-pass.",
        f"smollm2_w4 const_load_1 M=1: padded_ratio={[l['padded_ratio'] for l in s['cycles']['top_layers'] if l['name']=='const_load_1'] or 'n/a'}, one M tile with eff_m=1, 76 N-tile dispatches.",
        "runner/cmd_builder compute m_tiles=ceil(M/tile_m) and set m_val=min(rem_m,tm) in flags M_VALID; TileEngine loops comp_m<eff_m (driver/common/litenpu_cmd_builder.c:809,871-936; core/engine.py:2490-2515).",
        "compiler/packer.py:275 sums padded_macs using d.m_padded, so m_padded (not eff_m) inflates logical->padded ratios: smollm2_w4 padded_ratio=2.375 but N/K are logical multiples and 2*M*n_pad*k_pad over GEMM/CONV is ~1.0x logical.",
    ]
    findings.append(make_finding(
        finding_id="lowbit-04-small-m-tiling",
        title="Fixed tile_m=16 M-tiling reloads W4 weights and makes padded-op ratios misleading on small-M shapes",
        layer="compiler_rtl_adjacent",
        stack="shared",
        path_relevance="shared",
        necessity="should_fix",
        criticality="medium",
        model="smollm2_w4,vit_w4",
        family="lowbit",
        config="baseline",
        summary=(
            "SmolLM sequence M=19 and ViT token M=50 are small relative to fixed tile_m=16. Runner emits ceil(M/tile_m) "
            "M tiles carrying actual m_val/eff_m, so hardware skips padded rows, but each M tile reloads the entire "
            "layer weight + group-header stream and epilogue and adds descriptors. SmolLM all 14 W4 layers use 2 M tiles "
            "(weight+header DMA 153,600B vs 76,800B one-pass), and ViT W4 layers use 4 M tiles (24,960B vs 4,992B "
            "one-pass). Meanwhile compiler padded_ratio 2.375/1.962 counts m_padded rows and is not real compute waste "
            "for small-M layers; the real M-tiling cost is repeated weight DMA, descriptors and partial final tiles."
        ),
        evidence=small_m_ev,
        locations=[
            "driver/common/litenpu_cmd_builder.c:809-936",
            "driver/common/litenpu_runner.c:1418-1495",
            "core/engine.py:2490-2515",
            "compiler/packer.py:256-333",
            "test/profiling/structural.py:719-790",
        ],
        metrics={
            "smollm2_w4": {
                "m_logical": 19,
                "tile_m": 16,
                "m_tiles_per_layer": 2,
                "w4_layers": 14,
                "w4_one_pass_bytes": s["w4"]["pack_bytes"],
                "w4_dma_bytes_per_inf": s["w4"]["weight_dma_bytes_per_inf"],
                "w4_tile_share_pct": s["w4"]["tile_share_pct"],
                "reported_padded_ratio": s["compile"]["padded_ratio"],
            },
            "vit_w4": {
                "m_logical": 50,
                "tile_m": 16,
                "m_tiles_per_layer": 4,
                "w4_layers": 6,
                "w4_one_pass_bytes": v["w4"]["pack_bytes"],
                "w4_dma_bytes_per_inf": v["w4"]["weight_dma_bytes_per_inf"],
            },
        },
        recommendation=(
            "Support a larger tile_m (e.g. 32) or weight-stationary reuse across M tiles for small-batch/decode shapes "
            "so M=19 executes in one M tile and weights/headers are fetched once; alternatively add an M-tile weight "
            "cache. Also fix padded_ops reporting to include both effective-row (M*N_pad*K_pad) and N/K-only padding so "
            "reports do not claim 2.4x compute waste when rows are skipped in RTL. Risk: medium RTL/accumulator/descriptor "
            "change; benefit: halves W4 weight DMA and descriptor count on smollm2_w4 and reduces M-tile overhead on ViT."
        ),
        tags=["tile-geometry", "padding-metric", "weight-reload", "w4a8", "rtl-enabler"],
    ))

    # Entry channel pad.
    entry_ev = []
    entry_metrics: dict[str, Any] = {}
    for m in (r, v):
        ep = m["entry_pad"]
        entry_metrics[m["model"]] = ep
        entry_ev.append(
            f"{m['model']} L0 entry_ch_align_pad: in_c={ep['in_c']} -> out_c={ep['out_c']} ({ep['channel_expansion']}x), "
            f"execution=cpu, hidden stem padded ops={ep['hidden_stem_padded_ops']} "
            f"({ep['hidden_share_of_reported_padded_ops']}% of reported padded ops); pure_hw_single_seg=False, "
            f"steps={m['compile']['num_steps']}, hw_submissions={m['compile']['hw_submission_estimate']}, "
            f"direct_in_eligible={m['driver']['direct_in_static_eligible']} ({m['driver']['direct_in_reason']})"
        )
    findings.append(make_finding(
        finding_id="lowbit-05-entry-channel-pad",
        title="Entry channel-align PAD is a CPU fallback and expands RGB C=3 to 16 (5.33x first-conv work)",
        layer="compiler_rtl_adjacent",
        stack="shared",
        path_relevance="shared",
        necessity="should_fix",
        criticality="high",
        model="resnet18_w4,vit_w4",
        family="lowbit",
        config="baseline",
        summary=(
            "compiler/lowering_passes.py inserts entry_ch_align_pad to pad RGB input channels from 3 to max(dma_bytes,"
            "tile_k,tile_n)=16 before SPATIAL2D convs, and the pad layer is lowered as CPU fallback "
            "(channel_pad_requires_cpu_fallback). This (a) forces a CPU PAD step every inference, makes "
            "pure_hw_single_seg=false and direct-in ineligible, blocking Linux run_batch/async fast paths and ORT/ET "
            "disabled policy; and (b) is counted as logical after lowering, hiding a 5.33x channel expansion: ResNet "
            "stem_4 and ViT patch_4 process 16 channels instead of 3, adding 958,464 ops (12.5% of ResNet reported "
            "padded ops) and 163,072 ops (6.0% of ViT padded ops)."
        ),
        evidence=entry_ev + [
            "compiler/lowering_passes.py:402-520 pads in_c to max(dma_bytes,tk,tn) and extends conv weights with weight zero-point columns when consumed by SPATIAL2D.",
            "structural.py classifies inserted channel pad as cpu fallback reasons channel_pad_requires_cpu_fallback, entry_channel_align_pad; runner direct_io_eligibility says 'first non-noop layer is cpu (must be pure_hw)'.",
            "ResNet padded_ratio reported 1.416 becomes 1.721 at original RGB input level (4,453,192 raw ONNX ops vs 7,663,656 padded); ViT 1.962 becomes 2.223 (1,226,264 vs 2,725,976).",
        ],
        locations=[
            "compiler/lowering_passes.py:402-520",
            "compiler/lowering.py:559-690",
            "driver/common/litenpu_runner.c:4701-4810",
            "driver/common/litenpu_session.c:2500-2520",
            "driver/common/litenpu_session.c:2870-2900",
            "driver/common/litenpu_session.c:3200-3220",
        ],
        metrics=entry_metrics,
        recommendation=(
            "Eliminate the CPU pad layer by performing channel alignment in runtime DMA/prepack (zero-fill padded "
            "channels into arena or a hardware FILL/COPY path) and, to recover the 5.33x channel compute waste, add "
            "Spatial2D partial channel-block (c_valid/c_tail) handling so the 3 real channels are not computed as 16 "
            "zeros. Short term: remove the CPU fallback via runtime input prepack so pure-HW segment/fast paths are not "
            "broken. Risk: low-medium (runtime prepack); c_tail RTL support is medium-high risk; benefit: removes a "
            "CPU step, restores pure-HW fast paths, and cuts first-conv compute by up to 5.33x."
        ),
        tags=["entry-pad", "cpu-fallback", "spatial2d", "channel-padding", "fastpath", "rtl-enabler"],
    ))

    # Hybrid GEMM CPU prepass.
    hybrid_ev = [
        "resnet18_w4 L12 head_95 GEMM hybrid: hybrid_reasons=im2col_cpu_prepass,pad_2d_cpu_prepass; steps=3 (cpu+1 hw_baked step+1 hybrid), hw_submission_estimate=2, pure_hw_single_seg=False.",
        "vit_w4 L5 const_load_4 and L8 const_load_7 GEMM hybrid: both im2col_cpu_prepass,pad_2d_cpu_prepass; steps=6, hw_segments=3, hw_submission_estimate=5, pure_hw_single_seg=False.",
        "runner_exec_hybrid_layer() calls litenpu_cpu_pad_2d for GEMM IM2COL_NEEDED before flushing CPU dirty and emitting HW descriptors (driver/common/litenpu_runner.c:4701-4805); CPU prepass repeats every inference and splits HW segments.",
        "Lowering marks IM2COL_NEEDED when GEMM k_logical < k_padded and input stride does not satisfy k_padded alignment (compiler/lowering_passes.py:1006-1040).",
    ]
    findings.append(make_finding(
        finding_id="lowbit-06-hybrid-cpu-prepass",
        title="Unpadded-K GEMMs fall back to hybrid CPU im2col/pad_2d prepass and split HW segments",
        layer="compiler_rtl_adjacent",
        stack="shared",
        path_relevance="shared",
        necessity="should_fix",
        criticality="medium",
        model="resnet18_w4,vit_w4",
        family="lowbit",
        config="baseline",
        summary=(
            "GEMM layers whose K is not a multiple of tile_k (resnet head_95 K=40; vit const_load_4/7 K=3) are marked "
            "IM2COL_NEEDED and classified hybrid. The runner performs a CPU im2col/pad_2d prepass into scratch every "
            "inference, flushes CPU dirty, then emits HW descriptors, splitting segments and preventing a pure-HW single "
            "segment and batch/async fast paths. ViT's two hybrid layers disappear if constant materialization is fixed "
            "(lowbit-02); resnet head_95 remains as a K=40->48 pad prepass."
        ),
        evidence=hybrid_ev,
        locations=[
            "compiler/lowering_passes.py:1006-1040",
            "compiler/lowering.py:642-650",
            "driver/common/litenpu_runner.c:4701-4810",
            "test/profiling/structural.py:611-627",
        ],
        metrics={
            "resnet18_w4": {
                "hybrid_layers": r["compile"]["hybrid_layers"],
                "hybrid_reasons": r["compile"]["hybrid_reasons"],
                "num_steps": r["compile"]["num_steps"],
                "hw_submission_estimate": r["compile"]["hw_submission_estimate"],
            },
            "vit_w4": {
                "hybrid_layers": v["compile"]["hybrid_layers"],
                "hybrid_reasons": v["compile"]["hybrid_reasons"],
                "num_steps": v["compile"]["num_steps"],
                "hw_segments": v["compile"]["hw_segments"],
                "hw_submission_estimate": v["compile"]["hw_submission_estimate"],
            },
        },
        recommendation=(
            "Lower K-tail GEMM padding to a hardware DMA FILL/COPY or padded scratch write rather than CPU pad_2d "
            "(existing DMA2DOpEngine can zero/fill scratch rows/columns), or support K-tail zero-padding in the tile "
            "GEMM loader so k_chunk can be padded on-chip to k_pad without a CPU prepass. Prioritize removing ViT "
            "const hybrids via lowbit-02. Risk: low-medium runtime/compiler changes; benefit: removes CPU dirty CPU<->"
            "DMA sync and step splits, enabling single segment and batch/async fastpath."
        ),
        tags=["hybrid", "im2col", "pad-2d", "cpu-prepass", "fastpath"],
    ))

    # ResNet N/K padding.
    resnet_pad_ev = [
        "resnet18_w4: real N/K tile compute ratio ~1.41x logical (4,453,192 raw ONNX ops -> 7,663,656 padded ops -> 1.72x including hidden 5.33x entry-channel expansion; reported padded_ratio=1.416).",
        "Top conv layers = 97.1% of c_sw simulated cycles: L7 s2_c2_65 35.1% cycles ratio 1.44 (out_c 40->48, spatial im2col c_in 40->48); L6 s2_c1_53 23.4% ratio 1.60 (in_c 24->32, out_c 40->48); L3 s1_c2_26 15.6% ratio 1.78 (in_c 24->32,out_c 24->32); L1 stem_4 15.6% ratio 1.0 post-pad but 5.33x hidden C expansion; W4 layer L2 s1_c1_16 3.9% cycles ratio 1.33 (out_c 24->32).",
        "W4 padded MACs 294,912 vs logical 221,184 (1.33x); W8 convs pad N tails to tile_n=16 and each spatial-im2col tap pads c_in_g to tile_k=16 (spatial2d.py / lowering.py use per-tap c_k_pad).",
        "Absolute padded MAC waste: L7 2,654,208 vs 1,843,200 (+811,008), L6 1,769,472 vs 1,105,920 (+663,552), L3 1,179,648 vs 663,552 (+516,096), L2 589,824 vs 442,368 (+147,456).",
    ]
    findings.append(make_finding(
        finding_id="lowbit-07-resnet-nk-padding",
        title="Small-channel Conv N/K tile padding wastes ~1.41x conv MACs on resnet18_w4",
        layer="compiler_rtl_adjacent",
        stack="shared",
        path_relevance="shared",
        necessity="should_fix",
        criticality="high",
        model="resnet18_w4",
        family="classification",
        config="baseline",
        summary=(
            "ResNet-18 proxy channels are small multiples (3/16/24/40/48) relative to tile_n=tile_k=16. Output-channel "
            "tails pad up to tile_n (24->32, 40->48) and per-tap spatial im2col pads c_in to tile_k (24->32, 40->48); "
            "the four largest convs account for 89.7% of c_sw cycles with 1.33-1.78x padding. At original ONNX level "
            "including the entry RGB channel expansion, real padding is ~1.72x padded_ops (compiler reports 1.416 due "
            "to counting post-pad channels as logical). The single W4 layer L2 is 1.33x N-padded."
        ),
        evidence=resnet_pad_ev,
        locations=[
            "compiler/lowering.py:70-150",
            "compiler/lowering.py:310-460",
            "compiler/lowering.py:559-690",
            "core/spatial2d.py",
            "driver/common/litenpu_cmd_builder.c:804-815",
        ],
        metrics={
            "raw_onnx_logical_ops_est": 4453192,
            "reported_logical_ops": r["compile"]["logical_ops_per_inf"],
            "reported_padded_ops": r["compile"]["padded_ops_per_inf"],
            "raw_to_padded_ratio": 1.72,
            "reported_padded_ratio": r["compile"]["padded_ratio"],
            "conv_cycle_share_pct": round(100.0 * r["cycles"]["by_op"].get("CONV2D", 0) / max(1, r["cycles"]["total"]), 1),
            "w4_logical_macs": r["compile"]["logical_w4_macs_per_inf"],
            "w4_padded_macs": r["compile"]["padded_w4_macs_per_inf"],
        },
        recommendation=(
            "Add N-tail and K-tail masking/valid counts to the tile engine/descriptors (eff_n channels, k_valid) or "
            "select a smaller tile_n/tile_k geometry for narrow convs; for spatial im2col, support partial c_in blocks "
            "so 24/40 channels do not round to 32/48 per tap. Compile-time alternative: channel-pad weights to 32/48 "
            "already happens, but RTL computes padded lanes; tail masking saves real MAC cycles. Risk: medium-high "
            "(accumulator/epilogue/PE lane masking); benefit: ~29% real conv MAC reduction on resnet18_w4 and "
            "similar narrow-channel CNN models, plus removes hidden 5.33x RGB channel compute if combined with c_tail."
        ),
        tags=["padding", "tile-geometry", "spatial2d", "conv2d", "rtl-enabler"],
    ))

    # NormReduce RTL dominance.
    norm_ev = [
        f"vit_w4: SOFTMAX_FP32 L22=24,405 cycles (46.5%), LAYERNORM L11/L28=17,610 cycles (33.7%) -> {v['cycles']['norm_softmax_share_pct']}% of simulated cycles, while W4 layers are {v['w4']['cycle_share_pct']}%.",
        f"smollm2_w4: RMSNORM 4 layers=20,692 cycles (43.0%), SOFTMAX_FP32 2 layers=8,674 (18.0%) -> {s['cycles']['norm_softmax_share_pct']}% of simulated cycles; W4 layers={s['w4']['cycle_share_pct']}%.",
        "software/src/litenpu_hal_sw.c:1606 models each norm/softmax row as num_rows*(row_bytes+2*c_valid+80) cycles (e.g. 50*(32+64+80)=8,800 cycles for one 50x32 LayerNorm); it is a host SW-HAL counter, not measured FPGA cycles.",
        "core/norm_reduce.py implements a single byte-serial FSM per row with multi-pass reduction/emit states and BRAM row_mem/beta/gamma, so small width/sequence rows do not amortize control/BRAM latency.",
        "c_sw total cycles: vit 52,269; smollm 48,225; removing half of norm/softmax cycles would cut them by ~40% (vit) and ~31% (smollm), ignoring GEMM changes.",
    ]
    findings.append(make_finding(
        finding_id="lowbit-08-normreduce-rtl",
        title="NormReduceEngine row-reduction dominates simulated HW cycles on ViT/SmolLM low-bit models",
        layer="compiler_rtl_adjacent",
        stack="shared",
        path_relevance="shared",
        necessity="should_fix",
        criticality="medium",
        model="vit_w4,smollm2_w4",
        family="lowbit",
        config="baseline",
        summary=(
            "On the tiny FULL/SEQ_TF_LOWBIT proxies, norm/softmax layers account for 80.4% (vit_w4) and 61.0% "
            "(smollm2_w4) of c_sw simulated HW cycles while W4 GEMMs are only 6.2% and 25.4%. The c_sw model uses a "
            "deterministic row formula, and RTL NormReduceEngine processes rows byte-serially with multi-pass FSM/BRAM "
            "round trips, so small hidden/sequence dimensions pay high latency per element. At full model sizes GEMMs "
            "grow as O(S*d^2) and norm as O(S*d), but the per-row serial latency remains material for small-batch/small-"
            "width transformer deployments."
        ),
        evidence=norm_ev,
        locations=[
            "core/norm_reduce.py:30-1291",
            "software/src/litenpu_hal_sw.c:1430-1615",
            "test/profiling/c_sw.py:320-370",
        ],
        metrics={
            "vit_w4": {
                "norm_softmax_cycles": v["cycles"]["norm_softmax_cycles"],
                "total_cycles": v["cycles"]["total"],
                "share_pct": v["cycles"]["norm_softmax_share_pct"],
                "w4_cycle_share_pct": v["w4"]["cycle_share_pct"],
                "top_layers": [x for x in v["cycles"]["top_layers"][:4]],
            },
            "smollm2_w4": {
                "norm_softmax_cycles": s["cycles"]["norm_softmax_cycles"],
                "total_cycles": s["cycles"]["total"],
                "share_pct": s["cycles"]["norm_softmax_share_pct"],
                "w4_cycle_share_pct": s["w4"]["cycle_share_pct"],
                "top_layers": [x for x in s["cycles"]["top_layers"][:6]],
            },
        },
        recommendation=(
            "As an RTL enabler, widen NormReduceEngine datapath to process dma_bytes lanes per beat in parallel "
            "(currently reduction/emit states consume per-byte cycles), and consider fusing mean/variance or "
            "softmax passes on-the-fly while rows reside in row_mem instead of re-reading BRAM. Keep 0-ULP fixed-point "
            "exactness and 100 MHz timing constraints. Risk: medium-high (DSP timing, BRAM bandwidth, 0-ULP bit-exact "
            "rounding); benefit: large simulated-cycle reduction on small-width transformers and reduced layer latency; "
            "rank after W4 geometry/constant-materialization fixes because c_sw is a host model and full-size GEMMs "
            "may dominate."
        ),
        tags=["rtl-enabler", "norm-reduce", "softmax", "transformer", "c_sw-model"],
    ))

    # Adapter LOGICAL copy passes.
    adapter_ev = [
        f"resnet18_w4: layout in/out=1/0, FP32 quant/dequant=1/1, copy passes={r['adapter']['copy_passes']}, copy bytes={r['adapter']['copy_bytes']}; host boundary overhead ~4.7-11.2us of {r['driver']['probe_runs'][-1]['session_run_ms']}ms session run (host mock timing only).",
        f"vit_w4: layout in/out=1/0, FP32 quant/dequant=1/1, copy passes={v['adapter']['copy_passes']}, copy bytes={v['adapter']['copy_bytes']}; host boundary residual ~2.5-7.6us, quantize ~3.9us of {v['driver']['probe_runs'][-1]['session_run_ms']}ms session run (host mock timing only).",
        f"smollm2_w4: layout in/out=0/0, FP32 quant/dequant=0/1, copy passes={s['adapter']['copy_passes']}, copy bytes={s['adapter']['copy_bytes']}; INT32 token input is passed as matching INT32 view by ORT/ET adapters (no FP32 boundary), only INT8 output->FP32 dequant copy.",
        "adapters/onnxruntime/litenpu_ort_custom_op.c:714-717 and adapters/executorch/litenpu_et_backend.cpp:458-467 pass LITENPU_IO_LAYOUT_LOGICAL views without BO; session.c staging/transpose/quantizes because zero-copy BO is unavailable.",
        "driver_probe mode=logical_fp32 fails on smollm2_w4 with rc=-10 Incompatible tensor view dtype for model IO (INT32 input forced FP32); logistic_q supplemental fails rc=-11 because probe synthetic bytes are out-of-range token IDs for GATHER (toolkit limitation, not production adapter bug).",
    ]
    findings.append(make_finding(
        finding_id="lowbit-09-adapter-logical-boundary",
        title="ORT/ET LOGICAL-view boundary adds layout/FP32 staging copies; host mock impact is small on proxies",
        layer="runtime_adapter_code",
        component="onnxruntime",
        stack="linux",
        path_relevance="linux",
        necessity="should_fix",
        criticality="medium",
        model="resnet18_w4,vit_w4,smollm2_w4",
        family="lowbit",
        config="baseline",
        summary=(
            "ORT/ExecuTorch adapters pass host LOGICAL views without BOs. For RGB image models session_run stages and "
            "scalar-transposes input NCHW->NHWC, FP32-quantizes, copies staging->arena, copies output arena->staging "
            "and dequantizes (5 passes, 4.6KB/3.6KB). SmolLM has no layout transpose and passes INT32 input_ids "
            "directly (mixed dtype is mapped correctly by both adapters), needing only output staging + FP32 dequant "
            "(3 passes, 6.1KB). On the tiny host mock proxies the measured boundary overhead is tiny (0.2-0.7% of "
            "session_run wall for resnet/vit; smollm2 probe failed so unmeasured); real deployments scale with IO bytes."
        ),
        evidence=adapter_ev,
        locations=[
            "adapters/onnxruntime/litenpu_ort_custom_op.c:695-725",
            "adapters/onnxruntime/litenpu_ort_custom_op.c:760-850",
            "adapters/executorch/litenpu_et_backend.cpp:447-495",
            "driver/common/litenpu_session.c:1248-1450",
        ],
        metrics={
            "resnet18_w4": {"copy_passes": r["adapter"]["copy_passes"], "copy_bytes": r["adapter"]["copy_bytes"]},
            "vit_w4": {"copy_passes": v["adapter"]["copy_passes"], "copy_bytes": v["adapter"]["copy_bytes"]},
            "smollm2_w4": {"copy_passes": s["adapter"]["copy_passes"], "copy_bytes": s["adapter"]["copy_bytes"]},
        },
        recommendation=(
            "Fuse layout transpose with FP32 quantize/dequantize, replace scalar nested layout loops with blocked/"
            "vectorized transforms, and allow adapter I/O binding to pass a preallocated 64B-aligned BO/direct device "
            "view when the caller opt-ins so session staging->arena->staging double copy is bypassed. Preserve mixed "
            "dtype (INT32 token) semantics. Benefit scales with real image/token tensor sizes; risk low-medium (adapter "
            "API surface/ownership rules)."
        ),
        tags=["adapter", "layout", "quant-dequant", "staging", "copy-passes"],
    ))

    # Adapter disabled policy blocked.
    findings.append(make_finding(
        finding_id="lowbit-10-disabled-policy-blocked",
        title="ORT/ET disabled policy rejects resnet18_w4/vit_w4 because compiler CPU entry pad is non-HW",
        layer="runtime_adapter_code",
        component="onnxruntime",
        stack="linux",
        path_relevance="linux",
        necessity="should_fix",
        criticality="medium",
        model="resnet18_w4,vit_w4",
        family="lowbit",
        config="baseline",
        summary=(
            "With fallback_policy=disabled, the host partitioner extracts 0 subgraphs for resnet18_w4 and vit_w4 "
            "(all 58/81 nodes stay CPU) although eligibility rejects only 16/8 const DequantizeLinear nodes; the "
            "compiler policy cross-check confirms disabled_policy_blocked_by_compiler_cpu_layers=true because the "
            "compiled package contains the non-HW entry_ch_align_pad CPU layer. fallback_policy=auto_cpu extracts 1 "
            "subgraph (42/73 delegated nodes, remaining CPU 0). smollm2_w4 succeeds under disabled (1 subgraph, 145 "
            "delegated nodes, no CPU layers)."
        ),
        evidence=[
            f"resnet18_w4: disabled subgraphs={r['adapter']['disabled_subgraphs']}, remaining_cpu={r['adapter']['disabled_remaining_cpu']}, predicate_rejected={r['adapter']['disabled_rejected_by_reason']}, compiler_policy_blocked={r['adapter']['compiler_policy_blocked']}; auto_cpu subgraphs={r['adapter']['auto_cpu_subgraphs']}, delegated={r['adapter']['auto_cpu_delegated']}.",
            f"vit_w4: disabled subgraphs={v['adapter']['disabled_subgraphs']}, remaining_cpu={v['adapter']['disabled_remaining_cpu']}, predicate_rejected={v['adapter']['disabled_rejected_by_reason']}, compiler_policy_blocked={v['adapter']['compiler_policy_blocked']}; auto_cpu subgraphs={v['adapter']['auto_cpu_subgraphs']}, delegated={v['adapter']['auto_cpu_delegated']}.",
            f"smollm2_w4: disabled subgraphs={s['adapter']['disabled_subgraphs']}, delegated={s['adapter']['disabled_delegated']}, remaining_cpu={s['adapter']['disabled_remaining_cpu']}, compiler_policy_blocked={s['adapter']['compiler_policy_blocked']}.",
            "adapters/onnxruntime/litenpu_ort_custom_op.c:506 and adapters/executorch/litenpu_et_backend.cpp:161 default fallback_policy=LITENPU_FALLBACK_DISABLED; compiler_policy_cross_check flags entry_ch_align_pad as non-HW boundary blocker.",
        ],
        locations=[
            "adapters/onnxruntime/litenpu_ort_custom_op.c:500-540",
            "adapters/executorch/litenpu_et_backend.cpp:150-175",
            "compiler/lowering_passes.py:402-520",
            "test/profiling/adapter_analysis.py",
        ],
        metrics={
            "resnet18_w4": r["adapter"],
            "vit_w4": v["adapter"],
            "smollm2_w4": s["adapter"],
        },
        recommendation=(
            "Fix lowbit-05 entry channel pad first (rerun partitioner); additionally review predicate treatment of "
            "const-weight DequantizeLinear QDQ nodes for MatMulNBits/QDQ graphs so disabled-policy extraction does "
            "not need auto_cpu. Do not silently downgrade disabled policy in adapters; keep explicit error/fallback "
            "reporting."
        ),
        tags=["onnxruntime", "executorch", "disabled-policy", "cpu-fallback", "entry-pad"],
    ))

    # Shared session staging / scalar layout.
    findings.append(make_finding(
        finding_id="lowbit-11-session-staging-layout",
        title="driver/common session uses scalar layout transpose and staging->arena->staging double copy",
        layer="shared_common_library",
        component="driver/common",
        stack="linux",
        path_relevance="linux",
        necessity="should_fix",
        criticality="medium",
        model="resnet18_w4,vit_w4,smollm2_w4",
        family="lowbit",
        config="baseline",
        summary=(
            "driver/common/litenpu_session.c includes scalar nested-loop layout pack/unpack (NCHW<->NHWC, NCL<->NLC) "
            "and allocates/reuses staging host buffers; runner copies input staging into arena and output arena back "
            "into staging because adapters pass host views without BOs. Measured host mock residual boundary time is "
            "small on proxies (resnet ~4.7us, vit ~2.5us of ~4.1/0.95ms session run), but code path is scalar and "
            "scales with IO tensor size; smollm2 unavailable due probe limitation."
        ),
        evidence=[
            f"resnet18_w4 driver_probe iter1/iter2: session_run={r['driver']['probe_runs'][-1]['session_run_ms']}ms, other_boundary={r['driver']['probe_runs'][-1]['other_boundary_us']}us, quantize={r['driver']['probe_runs'][-1]['quantize_us']}us, dequantize={r['driver']['probe_runs'][-1]['dequantize_us']}us.",
            f"vit_w4 driver_probe iter1/iter2: session_run={v['driver']['probe_runs'][-1]['session_run_ms']}ms, other_boundary={v['driver']['probe_runs'][-1]['other_boundary_us']}us, quantize={v['driver']['probe_runs'][-1]['quantize_us']}us, dequantize={v['driver']['probe_runs'][-1]['dequantize_us']}us.",
            "source patterns: sess_pack_layout_to_nhwc / sess_unpack_nhwc_to_layout scalar loops (session.c:1786/1852), staging_host cache 29 hits, runner_input_memcpy_to_arena / runner_output_copy_from_arena.",
            "smollm2_w4 logical_fp32 probe failed rc=-10; no host boundary wall measurement (see limitations).",
        ],
        locations=[
            "driver/common/litenpu_session.c:1786-1960",
            "driver/common/litenpu_session.c:1439-1740",
            "driver/common/litenpu_session.c:2000-2220",
            "driver/common/litenpu_runner.c:470-620",
        ],
        metrics={
            "estimated_copy_passes": {
                "resnet18_w4": r["adapter"]["copy_passes"],
                "vit_w4": v["adapter"]["copy_passes"],
                "smollm2_w4": s["adapter"]["copy_passes"],
            },
            "estimated_copy_bytes": {
                "resnet18_w4": r["adapter"]["copy_bytes"],
                "vit_w4": v["adapter"]["copy_bytes"],
                "smollm2_w4": s["adapter"]["copy_bytes"],
            },
            "hal_cache_flushes": {
                "resnet18_w4": r["phases"]["cache_sync_hal_flushes"],
                "vit_w4": v["phases"]["cache_sync_hal_flushes"],
                "smollm2_w4": s["phases"]["cache_sync_hal_flushes"],
            },
        },
        recommendation=(
            "Implement blocked/tiled layout transform and fuse layout+quantize/dequantize; add direct staging->device "
            "transfer or zero-copy BO path for host views to remove the double copy. This is shared by Linux and "
            "bare-metal session users; risk low-medium (memory ownership tests required), benefit scales with IO size."
        ),
        tags=["driver-common", "session", "staging", "layout", "copy", "linux"],
    ))

    # Baremetal descriptor buffer aliasing.
    findings.append(make_finding(
        finding_id="lowbit-12-baremetal-descriptor-aliasing",
        title="Static bare-metal profile shares baked-graph/stream descriptor buffer with hybrid layers",
        layer="shared_common_library",
        component="driver/common",
        stack="baremetal",
        path_relevance="baremetal_main",
        necessity="must_fix",
        criticality="high",
        model="resnet18_w4,vit_w4",
        family="lowbit",
        config="baseline",
        summary=(
            "Under LITENPU_PROFILE_BAREMETAL=1, runner->desc_buf (g_static_runner_descs) holds baked HW graph "
            "descriptors, but hybrid layer streaming reuses the same buffer. resnet18_w4 (1 hybrid layer) and vit_w4 "
            "(2 hybrid layers) have baked_graph_descriptor_aliasing_risk_active=true with default enable_hw_baking=true; "
            "repeated runs/hybrid execution can overwrite baked descriptors and corrupt output. The host mock probe "
            "disables baking to achieve deterministic 0-ULP run/batch, so this risk is static-only but real for the "
            "current bare-metal main path. smollm2_w4 (pure HW single segment, 0 hybrid) is not active."
        ),
        evidence=[
            "static audit: static_profile_descriptor_buffer_aliasing_risk=true; shared_driver_common_static.runner_default_enable_hw_baking=true.",
            f"resnet18_w4: hybrid_layers={r['compile']['hybrid_layers']}, active={r['baremetal']['descriptor_aliasing_risk_active']}; host probe enable_hw_baking=False, run 0-ULP={r['baremetal']['runner_run_0ulp']}, batch 0-ULP={r['baremetal']['batch_0ulp']}.",
            f"vit_w4: hybrid_layers={v['compile']['hybrid_layers']}, active={v['baremetal']['descriptor_aliasing_risk_active']}; host probe enable_hw_baking=False, run 0-ULP={v['baremetal']['runner_run_0ulp']}, batch 0-ULP={v['baremetal']['batch_0ulp']}.",
            f"smollm2_w4: hybrid_layers={s['compile']['hybrid_layers']}, active={s['baremetal']['descriptor_aliasing_risk_active']} (pure_hw_single_seg=True).",
            "driver/common/litenpu_runner.c hybrid stream builder uses runner->desc_buf while baked graph descriptors also live in g_static_runner_descs under static profile.",
        ],
        locations=[
            "driver/common/litenpu_runner.c",
            "driver/common/litenpu_internal.h",
            "test/profiling/baremetal_analysis.py",
            "test/profiling/baremetal_runner_probe.py",
        ],
        metrics={
            "resnet18_w4": {"hybrid_layers": r["compile"]["hybrid_layers"], "active": r["baremetal"]["descriptor_aliasing_risk_active"]},
            "vit_w4": {"hybrid_layers": v["compile"]["hybrid_layers"], "active": v["baremetal"]["descriptor_aliasing_risk_active"]},
            "smollm2_w4": {"hybrid_layers": s["compile"]["hybrid_layers"], "active": s["baremetal"]["descriptor_aliasing_risk_active"]},
        },
        recommendation=(
            "Give static-profile hybrid/stream emission a separate descriptor buffer (or disable hw baking when any "
            "hybrid layer exists) and add repeated-run 0-ULP coverage with baking enabled for models with hybrid/CPU "
            "boundaries. Must fix before trusting persistent bare-metal main with models like resnet18_w4/vit_w4."
        ),
        tags=["baremetal", "current-baremetal-main", "descriptor-buffer", "hybrid", "correctness"],
    ))

    # Baremetal dual cache sync.
    findings.append(make_finding(
        finding_id="lowbit-13-baremetal-cache-sync",
        title="Current bare-metal backend flushes CPU D-cache (and L2 when present) at every CPU<->DMA boundary",
        layer="baremetal_specific_code",
        component="driver/backends_baremetal",
        stack="baremetal",
        path_relevance="baremetal_main",
        necessity="should_fix",
        criticality="medium",
        model="resnet18_w4,vit_w4,smollm2_w4",
        family="lowbit",
        config="baseline",
        summary=(
            "backend_baremetal.c bm_mem_sync64() performs CPU D-cache flush/invalidate and guarded L2 flush on every "
            "sync boundary; demo/baremetal/main.c adds Wishbone bridge input/output syncs and disables the zero-copy "
            "coherent gate when CONFIG_L2_SIZE>0. Resnet/ViT multi-step plans (3/6 steps, hybrid CPU prepass) exercise "
            "more CPU<->DMA boundaries than smollm's single pure-HW segment (1 step). Host mock probes omit MMIO/cache/"
            "IRQ cost, so impact is unquantified here; c_sw HAL cache_sync cycles (4/6/2) are abstract counters only."
        ),
        evidence=[
            f"active_blockers: resnet={r['baremetal']['active_blockers']}; vit={v['baremetal']['active_blockers']}; smollm={s['baremetal']['active_blockers']}",
            f"compile steps: resnet={r['compile']['num_steps']}, vit={v['compile']['num_steps']}, smollm={s['compile']['num_steps']}; hybrid layers: {r['compile']['hybrid_layers']}/{v['compile']['hybrid_layers']}/{s['compile']['hybrid_layers']}",
            "backend_baremetal.c bm_mem_sync64 flush_cpu_dcache + conditional flush_l2_cache; static audit sync_for_device_flushes_dcache_l2=true, sync_for_cpu_flushes_dcache_l2=true.",
            f"arena sizes 9,728B/31,680B/20,800B are far below 256KiB BSS fallback and 3MiB high-DRAM path; scheduler pool 9,792B <=16KiB; RV32 cross compile 9/9 objects OK; single runner slot/dynamic limits not active bottlenecks for these models.",
        ],
        locations=[
            "driver/backends/backend_baremetal.c:425-455",
            "demo/baremetal/main.c",
            "driver/common/litenpu_session.c",
        ],
        metrics={
            "steps": {
                "resnet18_w4": r["compile"]["num_steps"],
                "vit_w4": v["compile"]["num_steps"],
                "smollm2_w4": s["compile"]["num_steps"],
            },
            "hal_cache_flushes": {
                "resnet18_w4": r["phases"]["cache_sync_hal_flushes"],
                "vit_w4": v["phases"]["cache_sync_hal_flushes"],
                "smollm2_w4": s["phases"]["cache_sync_hal_flushes"],
            },
            "scheduler_pool_bytes": {m: A[m]["baremetal"]["scheduler_pool_bytes"] for m in MODELS},
        },
        recommendation=(
            "Reduce cache maintenance to affected address ranges or use non-cacheable/coherent DMA buffers where the "
            "platform supports it; coalesce CPU/HW dirty flushes in runner and minimize multi-step CPU prepasses "
            "(entry pad/hybrid). Measure on FPGA with cycle counters; risk low-medium, benefit scales with step/sync "
            "count and cache size."
        ),
        tags=["baremetal", "backend-baremetal", "cache-flush", "sync", "unmeasured-host"],
    ))

    # Shared C weight packer duplicate.
    findings.append(make_finding(
        finding_id="lowbit-14-c-weight-packer",
        title="Shared C W4 weight packer duplicates geometry restrictions but is not on the model inference path",
        layer="shared_common_library",
        component="driver/common",
        stack="shared",
        path_relevance="shared",
        necessity="optional",
        criticality="low",
        model="resnet18_w4,vit_w4,smollm2_w4",
        family="lowbit",
        config="baseline",
        summary=(
            "driver/common/litenpu_weight_pack.c implements C W4/INT8/UINT8/epilogue packers with the same "
            "group_size multiple-of-tile_k restriction as the Python compiler, but model packages are already packed "
            "at compile time and runner/session load weights directly from weights_bo; only demo app_common/tests "
            "call these packers. No runtime pack/unpack bottleneck exists in driver/common, but any geometry fix in "
            "lowbit-01/lowbit-03 must update this C API too for parity."
        ),
        evidence=[
            "grep/usage: litenpu_pack_weights_i8 is called by demo/app_common/litenpu_demo_suite.c:826,834,1104,1419,1426,2508,2714,2762 and tests; no calls in litenpu_runner.c/session.c/runtime.c.",
            "driver/common/litenpu_weight_pack.c:96-108 wp_w4_group_size_valid requires group_size in {16,32,64,128} and multiple of tile_k; matches common.py restriction.",
            "weight_pack_unpack phase reports compile_elapsed_ms 15.7/37.3/95.5 and w4_runtime_mode=online_hw_unpack; host model_load 0.37/0.40/1.10ms is BO copy, not repacking.",
        ],
        locations=[
            "driver/common/litenpu_weight_pack.c:96-108",
            "driver/common/litenpu_weight_pack.c:483-650",
            "demo/app_common/litenpu_demo_suite.c:2508-2762",
        ],
        metrics={
            "runtime_repack_bytes": 0,
            "compile_pack_ms": {
                "resnet18_w4": r["phases"]["compile_ms"],
                "vit_w4": v["phases"]["compile_ms"],
                "smollm2_w4": s["phases"]["compile_ms"],
            },
            "host_model_load_ms": {
                "resnet18_w4": r["phases"]["host_probe_model_load_ms"],
                "vit_w4": v["phases"]["host_probe_model_load_ms"],
                "smollm2_w4": s["phases"]["host_probe_model_load_ms"],
            },
        },
        recommendation=(
            "When extending W4 geometry/metadata support, update driver/common/litenpu_weight_pack.c in lockstep "
            "with common.py/compiler and add shared parity tests; otherwise leave unchanged (not a runtime bottleneck)."
        ),
        tags=["weight-pack", "shared-common", "api-parity", "optional"],
    ))

    return findings


def render_summary_json(analyses: dict[str, dict[str, Any]], sensitivity: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "schema_version": "litenpu.lowbit.analysis.v1",
        "models": analyses,
        "sensitivity": sensitivity,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Analyze low-bit/FULL profiles and emit findings.")
    parser.add_argument("--profile-dir", default="build/profiling/lowbit", help="Profiling artifact root.")
    parser.add_argument("--reports-dir", default="test/profiling/reports", help="Findings/report output dir.")
    parser.add_argument("--no-write-summary", action="store_true", help="Do not write analysis_summary.json.")
    args = parser.parse_args(argv)

    profile_dir = Path(args.profile_dir)
    reports_dir = Path(args.reports_dir)
    baseline = load_profiles(profile_dir, "baseline")
    missing = [m for m in MODELS if m not in baseline]
    if missing:
        raise SystemExit(f"Missing baseline profiles for: {missing} under {profile_dir / 'baseline'}")
    analyses = {m: analyze_profile(baseline[m]) for m in MODELS}
    sensitivity = analyze_sensitivity(profile_dir)
    findings = build_findings(analyses, sensitivity)

    reports_dir.mkdir(parents=True, exist_ok=True)
    doc = emit_findings(
        findings,
        json_path=reports_dir / "lowbit_findings.json",
        markdown_path=reports_dir / "lowbit_findings.md",
        title="LiteNPU Low-bit / FULL Family Software-Stack Findings",
    )
    if not args.no_write_summary:
        out_dir = profile_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "analysis_summary.json").write_text(
            json.dumps(render_summary_json(analyses, sensitivity), indent=2) + "\n",
            encoding="utf-8",
        )
    print(
        f"[lowbit] findings={doc['count']} -> {reports_dir / 'lowbit_findings.json'}, "
        f"{reports_dir / 'lowbit_findings.md'}"
    )
    for f in doc["findings"]:
        print(f"  {f.get('id')}: [{f['necessity']}/{f['criticality']}] {f['title']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
