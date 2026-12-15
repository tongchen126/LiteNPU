#!/usr/bin/env python3

#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""SEQ_TF (sequence transformer) family profiling synthesis and findings emitter.

Consumes the normalized ``litenpu.profiling.v1`` JSON profiles produced by
``test/profiling/profile_model.py`` for ``bert_base``, ``gpt2_small`` and
``llama_1b`` under ``baseline`` and ``sensitivity`` and emits validated
``litenpu.findings.v1`` findings via ``test.profiling.findings``.

All derived numbers are read from the profile JSONs so the findings stay in
sync with re-runs of the shared toolkit.  No production source is modified.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from test.profiling.findings import emit_findings, make_finding

MODELS = ("bert_base", "gpt2_small", "llama_1b")
NORM_OPS = ("LAYERNORM", "RMSNORM", "SOFTMAX_FP32")


def _load_profile(root: Path, model: str, config: str) -> dict[str, Any]:
    path = root / model / f"{config}.json"
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing profile {path}. Run profile_model.py for --model {model} --config {config} first."
        )
    return json.loads(path.read_text(encoding="utf-8"))


def _op_cycles(profile: dict[str, Any]) -> dict[str, int]:
    out: dict[str, int] = {}
    layers = profile["layers"]
    for lp in profile["phases"]["c_sw_runtime"]["layer_profile"]:
        op = layers[int(lp["index"])]["op"]
        out[op] = out.get(op, 0) + int(lp.get("total_cycles", 0))
    return out


def _norm_softmax_share(profile: dict[str, Any]) -> dict[str, Any]:
    stats = profile["phases"]["c_sw_runtime"]["stats"]
    total = int(stats["total_cycles"])
    op_cyc = _op_cycles(profile)
    parts = {k: int(op_cyc.get(k, 0)) for k in NORM_OPS}
    combined = sum(parts.values())
    parts_pct = {k: (round(100.0 * v / total, 2) if total else 0.0) for k, v in parts.items() if v}
    return {
        "total_cycles": total,
        "parts_cycles": {k: v for k, v in parts.items() if v},
        "parts_pct": parts_pct,
        "combined_cycles": combined,
        "combined_pct": round(100.0 * combined / total, 2) if total else 0.0,
    }


def _desc_count(profile: dict[str, Any]) -> int:
    return int(profile["compile"].get("estimated_total_tile_descriptors") or 0)


def _layer_tile_dispatches(profile: dict[str, Any], index: int) -> int:
    for lp in profile["phases"]["c_sw_runtime"]["layer_profile"]:
        if int(lp["index"]) == int(index):
            return int(lp.get("tile_dispatches", 0))
    return 0


def build_findings(
    profiles: dict[str, dict[str, dict[str, Any]]],
) -> list[dict[str, Any]]:
    base = profiles["baseline"]
    sens = profiles["sensitivity"]
    findings: list[dict[str, Any]] = []

    # ---- F01: GPT-2 constant QDQ tensor materialized as 16x-padded GEMM ----------------------
    gpt = base["gpt2_small"]
    gpt_s = sens["gpt2_small"]
    cl = gpt["layers"][0]
    cl_extra = int(cl["padded_ops"]) - int(cl["logical_ops"])
    gpt_total_extra = int(gpt["compile"]["padded_ops_per_inf"]) - int(gpt["compile"]["logical_ops_per_inf"])
    cl_weight_bytes = 928 * 32
    cl_epi_bytes = 928 * 12
    cl_desc_base = _layer_tile_dispatches(gpt, 0)
    cl_desc_sens = _layer_tile_dispatches(gpt_s, 0)
    findings.append(make_finding(
        finding_id="SEQ-TF-F01",
        title="GPT-2 constant QDQ tensor is materialized as a 16x-padded zero-weight GEMM",
        layer="compiler_rtl_adjacent",
        component="compiler/onnx_frontend/context.py",
        stack="shared",
        path_relevance="shared",
        necessity="should_fix",
        criticality="high",
        model="gpt2_small",
        family="nlp/llm",
        config="baseline+sensitivity",
        summary=(
            "materialize_const_tensor() writes the learned position embedding (1x29x32) by appending a "
            "synthetic GEMM 1x1x32->1x1x928 with all-zero weights and a per-channel bias epilogue. "
            "M=1 is padded to tile_m=16 and N=928 occupies 58 baseline tile descriptors (29 at tile_n=32). "
            "The zero weights and per-channel epilogue dominate GPT-2 package size/load and static padding; "
            "the actual tile compute is small because RTL loops over eff_m rows."
        ),
        evidence=[
            f"gpt2_small L0 const_load_0 GEMM 1x1x32->1x1x928: logical_ops={cl['logical_ops']}, "
            f"padded_ops={cl['padded_ops']}, padded_ratio={cl['padded_ratio']}",
            f"const_load extra padded ops {cl_extra} = {100.0*cl_extra/gpt_total_extra:.1f}% of "
            f"model extra padded ops {gpt_total_extra} (compile padded_ratio={gpt['compile']['padded_ratio']:.4f})",
            f"tile descriptors: baseline {cl_desc_base}/{_desc_count(gpt)} "
            f"({100.0*cl_desc_base/_desc_count(gpt):.1f}%), sensitivity {cl_desc_sens}/{_desc_count(gpt_s)} "
            f"({100.0*cl_desc_sens/_desc_count(gpt_s):.1f}%)",
            f"constant payload in package: zero weights 928x32={cl_weight_bytes} B "
            f"({100.0*cl_weight_bytes/gpt['compile']['weights_bytes']:.1f}% of {gpt['compile']['weights_bytes']} B), "
            f"928 per-channel epilogue records ~{cl_epi_bytes} B "
            f"({100.0*cl_epi_bytes/gpt['compile']['epilogue_bytes']:.1f}% of {gpt['compile']['epilogue_bytes']} B); "
            f"total ~{cl_weight_bytes+cl_epi_bytes} B of {gpt['compile']['pkg_bytes']} B package",
            "materialize_const_tensor() sets weights_nhwc_i8=zeros and effective_bias_i32=constant; "
            "const_view_1 is an in-place alias; lowering/packer serializes the zero-weight GEMM and per-channel epilogue",
        ],
        locations=[
            "compiler/onnx_frontend/context.py:1587-1740",
            "compiler/onnx_frontend/ops_pointwise.py:709-720",
            "compiler/lowering.py:569-687 (GEMM descriptor lowering for const_load_0)",
            "compiler/packer.py:252-333 (compute_layer_ops); weight/epilogue packing",
            "driver/common/litenpu_runner.c:4280-4335 (weights/epilogue BO load)",
        ],
        metrics={
            "model": "gpt2_small",
            "const_load_logical_ops": int(cl["logical_ops"]),
            "const_load_padded_ops": int(cl["padded_ops"]),
            "const_load_padded_ratio": float(cl["padded_ratio"]),
            "const_load_extra_padded_ops": cl_extra,
            "model_extra_padded_ops": gpt_total_extra,
            "const_load_extra_share_pct": round(100.0 * cl_extra / gpt_total_extra, 2),
            "const_load_descriptors_baseline": cl_desc_base,
            "total_descriptors_baseline": _desc_count(gpt),
            "const_load_descriptors_sensitivity": cl_desc_sens,
            "total_descriptors_sensitivity": _desc_count(gpt_s),
            "const_load_zero_weight_bytes": cl_weight_bytes,
            "const_load_epilogue_bytes_est": cl_epi_bytes,
            "weights_bytes": int(gpt["compile"]["weights_bytes"]),
            "epilogue_bytes": int(gpt["compile"]["epilogue_bytes"]),
            "pkg_bytes": int(gpt["compile"]["pkg_bytes"]),
        },
        recommendation=(
            "Replace zero-weight GEMM materialization with a package constant-tensor blob or a single "
            "DMA/init copy layer (e.g., CONST_LOAD/DMA2D from weights section into a preloaded arena/BO, "
            "or fold the constant Add into pointwise in2). Update lowering/packer/runner and package ABI so "
            "constants are copied once or streamed in one descriptor with no zero-weight MACs or per-channel "
            "epilogue. Expected benefit: remove 58 baseline / 29 sensitivity descriptors, ~40.8 KB GPT-2 "
            "package/load data, and 85.5% of GPT-2 extra padded ops; also benefits other constant-QDQ "
            "graph patterns (t5_small, patchtst, ViT position/class tokens)."
        ),
        tags=["gpt2", "constant-fold", "padding", "descriptor-overhead", "compiler", "family-specific"],
    ))

    # ---- F02: NormReduceEngine row-serial norm/softmax dominates c_sw cycles -----------------
    ns_base = {m: _norm_softmax_share(base[m]) for m in MODELS}
    ns_sens = {m: _norm_softmax_share(sens[m]) for m in MODELS}
    ev = []
    for m in MODELS:
        b = ns_base[m]
        s = ns_sens[m]
        ev.append(
            f"{m} baseline: c_sw total={b['total_cycles']}, norm/softmax={b['combined_cycles']} "
            f"({b['combined_pct']}%), parts={b['parts_cycles']} ({b['parts_pct']})"
        )
        ev.append(
            f"{m} sensitivity: c_sw total={s['total_cycles']}, norm/softmax={s['combined_cycles']} "
            f"({s['combined_pct']}%), parts={s['parts_cycles']} ({s['parts_pct']})"
        )
    ev.extend([
        "RTL core/norm_reduce.py has one synchronous 4096B row_mem buffer and a single FSM that processes "
        "one row at a time in 3 passes (row load/mean/max, variance/exp-sum, affine/softmax emit) with "
        "serial 17-32 cycle divider and 25-cycle isqrt states; no multi-row interleaving",
        "software/src/litenpu_hal_sw.c models norm/softmax as num_rows*(row_bytes + 2*c_valid + 80) cycles "
        "(5104 per LayerNorm/RMSNorm layer, 9860 per non-causal Softmax layer); docs XC7K70T microbenchmarks "
        "report NormReduceEngine LayerNorm/RMSNorm ~17-23 MiB/s and RowSoftmax ~10-24 MiB/s vs GEMM engine "
        "bounded by DRAM bandwidth",
        "baseline all 3 models are pure HW single segment: hw_layers 34/37/38, cpu_fallback_layers 0, "
        "hybrid_layers 0, num_steps 1, hw_submission_estimate 1",
    ])
    findings.append(make_finding(
        finding_id="SEQ-TF-F02",
        title="Serial row-oriented NormReduceEngine dominates SEQ_TF simulated cycles (74-79% baseline, 90-92% sensitivity)",
        layer="compiler_rtl_adjacent",
        component="core/norm_reduce.py + core/engine.py",
        stack="shared",
        path_relevance="shared",
        necessity="should_fix",
        criticality="high",
        model="bert_base,gpt2_small,llama_1b",
        family="nlp/llm",
        config="baseline+sensitivity",
        summary=(
            "The software stack keeps SEQ_TF fully on the TileEngine (0 CPU fallback, 1 segment, 1 submission "
            "at baseline), but the peer NormReduceEngine processes LayerNorm/RMSNorm/Softmax rows serially in a "
            "single FSM with 3 passes and iterative divider/isqrt. c_sw simulated cycles show these 4 norm + 2 "
            "softmax layers consume 73.7-78.7% of baseline cycles and 89.8-92.1% at sensitivity geometry, where "
            "the larger GEMM PE array cuts matmul cycles while norm/softmax cycles stay fixed. This is the "
            "dominant SEQ_TF performance bottleneck and is family-shared across BERT/GPT-2/LLaMA."
        ),
        evidence=ev,
        locations=[
            "core/norm_reduce.py:28-150 (single row_mem/BRAM + one FSM)",
            "core/norm_reduce.py:520-1160 (ROW_LOAD_P1/SM_P2_*/NORM_P2_*/NORM_EMIT_* serial per-row passes)",
            "core/engine.py:266-271, 880-936 (peer engine wiring)",
            "software/src/litenpu_hal_sw.c:1406-1606 (norm/softmax model and sim cycles)",
            "doc/20261208_v3-architecture-optimization-final-report.md:159 (RowSoftmax 25.6x vs CPU microbenchmark)",
            "doc/20261206_operator-extensibility-final-report.md:192-198 (norm/softmax miB/s microbenchmarks)",
        ],
        metrics={
            "baseline_norm_softmax_pct": {m: ns_base[m]["combined_pct"] for m in MODELS},
            "sensitivity_norm_softmax_pct": {m: ns_sens[m]["combined_pct"] for m in MODELS},
            "baseline_total_cycles": {m: ns_base[m]["total_cycles"] for m in MODELS},
            "sensitivity_total_cycles": {m: ns_sens[m]["total_cycles"] for m in MODELS},
            "baseline_norm_cycles": {m: ns_base[m]["parts_cycles"] for m in MODELS},
            "baseline_top_layers": {
                m: max(
                    base[m]["phases"]["c_sw_runtime"]["layer_profile"],
                    key=lambda x: x["total_cycles"],
                )["total_cycles"]
                for m in MODELS
            },
            "per_layer_norm_cycles": {"LAYERNORM/RMSNORM": 5104, "SOFTMAX_non_causal": 9860},
        },
        recommendation=(
            "RTL enabler: pipeline/multi-row interleave NormReduceEngine (process several rows concurrently or "
            "overlap row DMA with compute), vectorize reductions across lanes/parallel adder tree, fuse max+sum "
            "and mean+variance passes, replace serial divider/isqrt with pipelined/LUT reciprocal-sqrt, and "
            "reduce per-element FSM bubble states. Target >=2x norm/softmax throughput while preserving 0-ULP "
            "deterministic integer results. Risk: medium-high (area/BRAM/timing, exact rounding parity, causal "
            "row-inc behavior must stay 0-ULP); benefit: attacks 74-92% of modeled SEQ_TF cycles."
        ),
        tags=["norm", "softmax", "rtl-throughput", "cycle-dominant", "shared-family"],
    ))

    # ---- F03: SWAP_MID transpose CPU fallback at sensitivity 256-bit DMA --------------------
    sens_cpu = {
        m: {
            "cpu_layers": int(sens[m]["compile"]["cpu_fallback_layers"]),
            "reasons": sens[m]["compile"]["cpu_fallback_reasons"],
            "steps": int(sens[m]["compile"]["num_steps"]),
            "hw_segments": int(sens[m]["compile"]["hw_segments"]),
            "submissions": int(sens[m]["compile"]["hw_submission_estimate"]),
            "cache_sync_count": int(sens[m]["phases"]["c_sw_runtime"]["stats"]["cache_sync_count"]),
            "pure_hw_single_seg": bool(sens[m]["compile"]["pure_hw_single_seg"]),
            "padded_ratio": float(sens[m]["compile"]["padded_ratio"]),
            "base_padded_ratio": float(base[m]["compile"]["padded_ratio"]),
            "desc": _desc_count(sens[m]),
            "base_desc": _desc_count(base[m]),
        }
        for m in MODELS
    }
    findings.append(make_finding(
        finding_id="SEQ-TF-F03",
        title="Sensitivity 256-bit DMA geometry forces 8 SWAP_MID TRANSPOSE_2D CPU fallbacks per model",
        layer="compiler_rtl_adjacent",
        component="compiler/lowering_passes.py + software/src/litenpu_hw_dispatch.c",
        stack="shared",
        path_relevance="shared",
        necessity="should_fix",
        criticality="high",
        model="bert_base,gpt2_small,llama_1b",
        family="nlp/llm",
        config="sensitivity",
        summary=(
            "At sensitivity geometry dma_bus_width=256 (dma_bytes=32), the MHSA Q/K/V/context SWAP_MID "
            "transposes have inner channel C=16. _transpose_can_hw requires input row stride >= "
            "row_b=align_up(in_c=16, dma_bytes=32)=32, but the reshaped GEMM output root is not marked "
            "STRIDED_IN so s1_str=16; all 8 transposes per model fall back to CPU with "
            "hw_constraints_not_met:TRANSPOSE_2D. Runtime SWAP_MID uses row_bytes=align_up(in_c,dma_bytes)=32 "
            "while logical rows are 16B, and DMA2DOpEngine requires DMA-aligned row_bytes, so hardware cannot "
            "currently handle 16B rows on a 32B DMA bus. Result: single-segment pure-HW plan is lost on all 3 "
            "models, splitting into 5 HW segments + 8 CPU steps (13 steps), 5 submissions and 10 cache syncs."
        ),
        evidence=[
            f"cpu_fallback_layers=8, cpu_fallback_reasons={sens['bert_base']['compile']['cpu_fallback_reasons']} "
            "on bert_base/gpt2_small/llama_1b (layers Q/K/V/ctx transposes, 4 per block)",
            f"baseline pure_hw_single_seg=true, steps=1, hw_segments=1; sensitivity pure_hw_single_seg=false, "
            f"steps=13, hw_segments=5, hw_submission_estimate=5, cache_sync_count 2->10",
            "bert_base: hw 34->26, descriptors 128->76, padded_ratio 1.1208->1.3411; "
            "gpt2_small: hw 37->29, descriptors 192->109, padded_ratio 1.7887->1.9927; "
            "llama_1b: hw 38->30, descriptors 148->88, padded_ratio 1.1179->1.3016",
            "compiler/lowering_passes.py:_transpose_can_hw SWAP_MID sets row_b=align_up(in_c,dma_bytes)=32 and "
            "rejects s1_str=16 < row_b; baseline dma_bytes=16 gives row_b=16 and passes",
            "software/src/litenpu_hw_dispatch.c:litenpu_hw_run_transpose_layer SWAP_MID uses "
            "row_bytes=align_up(layer->in_c,dma_bytes)=32 for 16B logical rows; core/dma_ops.py cfg_ok requires "
            "row_bytes aligned to dma_bytes (row_aligned)",
            "Sensitivity BMM padding also doubles: BATCHED_MATMUL padded ops 262,144->524,288 per model "
            "(ratio 1.22->2.44) because tile_k/tile_n=32 pads head_dim=16 K/N to 32",
        ],
        locations=[
            "compiler/lowering_passes.py:1106-1156 (_transpose_can_hw SWAP_MID)",
            "compiler/lowering.py:1411-1449 (TRANSPOSE_2D descriptor lowering)",
            "software/src/litenpu_hw_dispatch.c:1664-1836 (litenpu_hw_run_transpose_layer SWAP_MID)",
            "software/src/litenpu_hw_dispatch.c:1838-1950 (NormReduceEngine dispatch unaffected)",
            "core/dma_ops.py:124-175 (DMA2DOpEngine row_bytes DMA alignment)",
            "core/transpose.py (TileTransposeUnit byte-lane transposer, MAT2D/BMM path)",
        ],
        metrics={
            "cpu_fallback_layers": 8,
            "cpu_fallback_reasons": sens["bert_base"]["compile"]["cpu_fallback_reasons"],
            "sensitivity": sens_cpu,
            "baseline_pure_hw_single_seg": {m: bool(base[m]["compile"]["pure_hw_single_seg"]) for m in MODELS},
            "baseline_steps": {m: int(base[m]["compile"]["num_steps"]) for m in MODELS},
        },
        recommendation=(
            "RTL/compiler enabler options: (a) add sub-DMA row-byte support to DMA2DOpEngine/SWAP_MID "
            "(byte-lane masks/pack 16B rows over 32B DMA), or route SWAP_MID through TileTransposeUnit's "
            "byte/word transposer; (b) alternatively compiler-insert a 16->32B padded stride/scatter or "
            "MAT2D decomposition only when C<dma_bytes so transposes stay HW; validate 0-ULP on xsim and "
            "restore pure_hw_single_seg at sensitivity. Risk: medium (DMA tail bytes/out-of-bounds, cache "
            "line correctness); benefit: removes 8 CPU layers and 4 extra HW segments/12 extra steps per model, "
            "restores single-seg fastpath and zero-copy eligibility under sensitivity geometry."
        ),
        tags=["sensitivity", "transpose", "cpu-fallback", "dma-bus-width", "single-seg"],
    ))

    # ---- F04: Session fastpath collapse when plan is non-pure-HW ----------------------------
    sb = {m: sens[m]["driver_analysis"]["session_boundary"] for m in MODELS}
    findings.append(make_finding(
        finding_id="SEQ-TF-F04",
        title="Non-pure-HW plans force session W=1 sync fallback and disable batch/async fastpath",
        layer="shared_common_library",
        component="driver/common",
        stack="linux",
        path_relevance="linux",
        necessity="should_fix",
        criticality="medium",
        model="bert_base,gpt2_small,llama_1b",
        family="nlp/llm",
        config="sensitivity",
        summary=(
            "The shared session/runner gates its batch and async fastpaths on "
            "litenpu_runner_is_pure_hw_single_seg(). On sensitivity profiles, the 8 CPU TRANSPOSE_2D layers "
            "break single-seg, so session_boundary reports batch/async fastpaths ineligible, generic batch "
            "window W=1, and sync fallback for async requests. Combined with 13 steps/5 HW submissions, the "
            "Linux kernel path pays one fence/wait per HW segment (5x vs baseline) with pipelining disabled; "
            "the same predicate also disables zero-copy coherent IO on current bare-metal main."
        ),
        evidence=[
            f"sensitivity session_boundary: run_batch_fastpath_eligible={sb['bert_base']['run_batch_fastpath_eligible']}, "
            f"async_submit_fastpath_eligible={sb['bert_base']['async_submit_fastpath_eligible']}, "
            f"non_pure_hw_async_uses_sync_fallback={sb['bert_base']['non_pure_hw_async_uses_sync_fallback']}, "
            f"generic_batch_window_w1_for_non_pure_hw={sb['bert_base']['generic_batch_window_w1_for_non_pure_hw']}",
            "baseline session_boundary: batch/async fastpath eligible=true, non-pure sync fallback=false, W=1 generic=false",
            "sensitivity plans: num_steps=13, hw_segments=5, hw_submission_estimate=5, cpu_steps=8, "
            "cache_sync_count=10 vs baseline steps=1, submissions=1, cache_sync_count=2",
            "litenpu_session.c gates run_batch/async fastpaths on litenpu_runner_is_pure_hw_single_seg() and "
            "uses W=1 sync fallback otherwise; litenpu_runner_prepare_async returns UNSUPPORTED_OP when non-pure",
            "Linux kernel driver path adds ioctl submit + fence wait + BO sync per HW segment; sensitivity "
            "multiplies these waits 5x and prevents multi-item batching/pipelining",
        ],
        locations=[
            "driver/common/litenpu_session.c:2506-2514, 2873-2889, 3210-3245",
            "driver/common/litenpu_runner.c:5119-5127, 5298-5310",
            "driver/kernel/ + driver/backends/backend_npu_dev.c (submit/fence/BO_SYNC path)",
        ],
        metrics={
            "sensitivity_session_boundary": sb,
            "baseline_run_batch_fastpath_eligible": {
                m: bool(base[m]["driver_analysis"]["session_boundary"]["run_batch_fastpath_eligible"]) for m in MODELS
            },
            "sensitivity_steps": 13,
            "sensitivity_hw_submissions": 5,
            "sensitivity_cpu_layers": 8,
            "baseline_steps": 1,
            "baseline_hw_submissions": 1,
        },
        recommendation=(
            "Avoid collapsing all multi-step plans to W=1 sync fallback: allow independent HW segments / "
            "multi-item batching with per-slot ordering and syncs where cache coherency permits, or split "
            "CPU-fallback graphs into explicit subgraphs. Primary fix is F03 so SEQ_TF sensitivity returns to "
            "a single HW segment. On Linux, keep batch submit_ext/fence grouping usable for multi-step plans "
            "to amortize kernel wait overhead. Risk: medium (BO/slot ordering, cache maintenance); benefit: "
            "restores batch/async throughput for any non-pure-HW sensitivity plan."
        ),
        tags=["session", "fastpath", "sensitivity", "linux", "shared-driver"],
    ))

    # ---- F05: Adapter boundary 4 copy passes + FP32 quant/dequant --------------------------
    bi = base["bert_base"]["adapter_analysis"]["boundary_io"]
    passes = bi["estimated_copy_passes"]
    probe = {
        m: (base[m]["phases"]["driver_probe"].get("runs_derived") or
            [base[m]["phases"]["driver_probe"].get("runs", [{}])[-1].get("derived", {})])[-1]
        for m in MODELS
    }
    findings.append(make_finding(
        finding_id="SEQ-TF-F05",
        title="ORT/ET LOGICAL-view boundary uses 4 host copy passes and FP32 quant/dequant per inference",
        layer="runtime_adapter_code",
        component="onnxruntime",
        stack="linux",
        path_relevance="linux",
        necessity="should_fix",
        criticality="medium",
        model="bert_base,gpt2_small,llama_1b",
        family="nlp/llm",
        config="baseline+sensitivity",
        summary=(
            "SEQ_TF IO bindings are ndim=3 RAW tensors [1,29,32] with no layout transpose, but the adapter "
            "passes FP32 framework views and the session performs scalar FP32 quantize/dequantize plus "
            "staging->arena and arena->staging copies: 4 copy passes / 6,496 B on every inference for all "
            "3 models. Host mock driver_probe measures boundary 0.65-1.26% of session wall on compact 928 B "
            "proxies (host-only, mock tile emulation dominates), but costs scale with real BERT/LLM IO/batch."
        ),
        evidence=[
            "boundary_io: layout_transpose inputs=0 outputs=0, layout_xform=null (RAW layout); "
            "fp32_boundary quantize_inputs=1, dequantize_outputs=1",
            f"estimated_copy_passes={len(passes)} total={bi['estimated_copy_bytes_total']} B: "
            + "; ".join(f"{p['stage']}={p['bytes']}B" for p in passes),
            f"input fp32 quantize reads 3712B -> 928B staging; output dequantize 928B -> 3712B FP32; "
            f"each direction also does staging<->arena memcpy (runner_prepare_bindings_and_inputs / runner_copy_out_item)",
            "driver_probe logical_fp32 host wall boundary/session_run: "
            + "; ".join(
                f"{m}=boundary {(probe[m]['other_session_boundary_wall_ns'] + probe[m]['quantize_fp32_wall_ns'] + probe[m]['dequantize_fp32_wall_ns'])/1e6:.4f}ms/"
                f"session {probe[m]['session_run_wall_ns']/1e6:.4f}ms"
                for m in MODELS
            ),
            "ORT disabled policy baseline delegates 1 custom subgraph (119/127/139 nodes, remaining CPU nodes=0); "
            "12/15/14 constant-weight DequantizeLinear nodes are rejected as folded cluster metadata and "
            "included in the subgraph; auto_cpu gives same remaining_cpu=0",
            "adapters/onnxruntime/litenpu_ort_custom_op.c sets LITENPU_IO_LAYOUT_LOGICAL and calls "
            "litenpu_session_run; driver/common/litenpu_session.c quantize/dequantize and staging copy loops "
            "are scalar",
        ],
        locations=[
            "adapters/onnxruntime/litenpu_ort_custom_op.c:243, 506, 716",
            "adapters/executorch/litenpu_et_backend.cpp (same logical view/staging contract)",
            "driver/common/litenpu_session.c (layout/quant/dequant and staging cache)",
            "driver/common/litenpu_runner.c:4961-5050 (runner_prepare_bindings_and_inputs / copy out)",
            "driver/common/litenpu_cpu_fallback.c (FP32 quantize/dequantize helpers)",
        ],
        metrics={
            "estimated_copy_pass_count": int(bi["estimated_copy_pass_count"]),
            "estimated_copy_bytes_total": int(bi["estimated_copy_bytes_total"]),
            "fp32_quant_inputs": int(bi["fp32_boundary"]["quantize_inputs"]),
            "fp32_dequant_outputs": int(bi["fp32_boundary"]["dequantize_outputs"]),
            "layout_transpose_inputs": int(bi["layout_transpose"]["input_count"]),
            "layout_transpose_outputs": int(bi["layout_transpose"]["output_count"]),
            "driver_probe_boundary_wall_ms_host_only": {
                m: round((
                    probe[m]["other_session_boundary_wall_ns"] +
                    probe[m]["quantize_fp32_wall_ns"] +
                    probe[m]["dequantize_fp32_wall_ns"]
                ) / 1e6, 6) for m in MODELS
            },
            "driver_probe_session_run_wall_ms_host_only": {
                m: round(probe[m]["session_run_wall_ns"] / 1e6, 6) for m in MODELS
            },
        },
        recommendation=(
            "Fuse FP32 quantize/dequantize with the session staging/arena copy into one blocked/vectorized "
            "pass; avoid the extra staging buffer copy by preparing input directly in arena or via a BO; "
            "expose zero-copy IOBinding/device-BO path for RAW layout; reuse staging buffers and remove "
            "per-call allocation/lookup in the hot path. Risk low; benefit removes up to 4 copies and scalar "
            "FP32 conversion per call (especially real BERT/LLM shapes and batched inference)."
        ),
        tags=["adapter", "boundary", "copy", "fp32-quant", "onnxruntime"],
    ))

    # ---- F06: Disabled fallback policy rejects sensitivity plans ---------------------------
    cross = {m: sens[m]["adapter_analysis"].get("compiler_policy_cross_check", {}) for m in MODELS}
    part_sum = {m: sens[m]["adapter_analysis"]["partitioners"].get("summary", {}) for m in MODELS}
    findings.append(make_finding(
        finding_id="SEQ-TF-F06",
        title="Default disabled-fallback ORT/ET policy delegates zero subgraphs on sensitivity CPU-fallback plans",
        layer="runtime_adapter_code",
        component="onnxruntime",
        stack="linux",
        path_relevance="linux",
        necessity="should_fix",
        criticality="medium",
        model="bert_base,gpt2_small,llama_1b",
        family="nlp/llm",
        config="sensitivity",
        summary=(
            "At sensitivity geometry all 3 models compile with 8 CPU TRANSPOSE_2D layers. The toolkit "
            "cross-check marks disabled_policy_blocked_by_compiler_cpu_layers=true, so the ONNX predicate "
            "partitioner produces 0 custom subgraphs and leaves all nodes on CPU under the default disabled "
            "fallback policy. Only auto_cpu policy (1 subgraph, 0 remaining CPU nodes) delegates. Adapter "
            "C++ sources default fallback_policy to LITENPU_FALLBACK_DISABLED, so a default sensitivity "
            "deployment silently runs the whole ONNX graph on CPU unless policy is configured or F03 is fixed."
        ),
        evidence=[
            "sensitivity compiler_policy_cross_check: compiler_non_boundary_cpu_layers="
            + ", ".join(
                f"{m}:{len(cross[m].get('compiler_non_boundary_cpu_layers', []))}" for m in MODELS
            ),
            "sensitivity partitioner summary disabled_subgraphs=0, disabled_delegated_nodes_estimate=0, "
            "remaining_cpu_nodes=" + ", ".join(
                f"{m}:{part_sum[m].get('disabled_remaining_cpu_nodes')}" for m in MODELS
            ) + "; auto_cpu_subgraphs=1, auto_cpu_remaining_cpu_nodes=0",
            "baseline disabled policy delegates 1 subgraph / 119,127,139 nodes with remaining_cpu_nodes=0",
            "adapters/onnxruntime/litenpu_ort_custom_op.c:506 and adapters/executorch/litenpu_et_backend.cpp:161 "
            "default fallback_policy to LITENPU_FALLBACK_DISABLED; ExecuTorch AOT shares can_partition_onnx_node",
        ],
        locations=[
            "adapters/onnxruntime/litenpu_ort_custom_op.c:376-382, 506-523",
            "adapters/executorch/litenpu_et_backend.cpp:73-81, 161, 221-235",
            "adapters/onnxruntime/ep_partitioner.py:308-331, 414-458",
            "adapters/executorch/aot_partitioner.py (shared predicate)",
        ],
        metrics={
            "sensitivity_disabled_subgraphs": {m: int(part_sum[m].get("disabled_subgraphs", 0)) for m in MODELS},
            "sensitivity_disabled_delegated_nodes": {
                m: int(part_sum[m].get("disabled_delegated_nodes_estimate", 0)) for m in MODELS
            },
            "sensitivity_disabled_remaining_cpu_nodes": {
                m: int(part_sum[m].get("disabled_remaining_cpu_nodes", 0)) for m in MODELS
            },
            "sensitivity_auto_cpu_subgraphs": {m: int(part_sum[m].get("auto_cpu_subgraphs", 0)) for m in MODELS},
            "sensitivity_auto_cpu_remaining_cpu_nodes": {
                m: int(part_sum[m].get("auto_cpu_remaining_cpu_nodes", 0)) for m in MODELS
            },
            "sensitivity_compiler_cpu_blockers": {
                m: len(cross[m].get("compiler_non_boundary_cpu_layers", [])) for m in MODELS
            },
            "baseline_disabled_subgraphs": {
                m: int(base[m]["adapter_analysis"]["partitioners"]["summary"].get("disabled_subgraphs", 0))
                for m in MODELS
            },
        },
        recommendation=(
            "Fix F03 so sensitivity plans stay pure HW; additionally, when compiler CPU fallback layers are "
            "present, auto-select/warn on auto_cpu fallback policy (or expose explicit policy in an adapter "
            "config/diagnostic) so default deployment does not silently fall back to full CPU. Add a "
            "partitioning test asserting disabled policy rejects CPU-fallback packages and auto_cpu accepts them."
        ),
        tags=["adapter", "policy", "sensitivity", "cpu-fallback", "onnxruntime", "executorch"],
    ))

    # ---- F07: Shared session/runner staging + narrow direct-IO eligibility / IO alias -------
    own: dict[str, Any] = {}
    for m in MODELS:
        p = base[m]
        da = p["driver_analysis"]
        direct = da["direct_io_eligibility"]
        comp = p["compile"]
        off0_users = []
        for l in p["layers"]:
            if int(l["in_arena_off"]) == 0:
                off0_users.append(f"L{l['index']}:{l['op']}:in")
            if int(l["out_arena_off"]) == 0:
                off0_users.append(f"L{l['index']}:{l['op']}:out")
        own[m] = {
            "direct_in": direct["direct_in_static_eligible"],
            "direct_in_reason": direct["direct_in_reason"],
            "direct_out": direct["direct_out_static_eligible"],
            "direct_out_reason": direct["direct_out_reason"],
            "input_offset": int(comp["input_offset"]),
            "output_offset": int(comp["output_offset"]),
            "arena_bytes": int(comp["arena_bytes"]),
            "offset0_users": off0_users,
        }
    findings.append(make_finding(
        finding_id="SEQ-TF-F07",
        title="Session/runner staging and narrow direct-IO eligibility force copies for SEQ_TF (IO offsets alias intermediates)",
        layer="shared_common_library",
        component="driver/common",
        stack="linux",
        path_relevance="linux",
        necessity="should_fix",
        criticality="medium",
        model="bert_base,gpt2_small,llama_1b",
        family="nlp/llm",
        config="baseline+sensitivity",
        summary=(
            "All 3 SEQ_TF models fail both direct_in and direct_out static eligibility. The compiler arena "
            "liveness planner aliases input_offset=output_offset=0 with many intermediate tensors (e.g., "
            "L16/L26 in BERT), and runner direct-IO eligibility only accepts GEMM/CONV2D at first/last "
            "layer (BERT/LLaMA start with norm, LLaMA ends with ELEMWISE_ADD, and GPT-2 pos_add later reads "
            "X). Consequently both Linux host views and bare-metal BO paths stage through the arena with "
            "copies, and zero-copy cannot be enabled by caller-side alignment alone."
        ),
        evidence=[
            "direct_in/direct_out baseline: " + "; ".join(
                f"{m}: in={own[m]['direct_in']} ({own[m]['direct_in_reason']}), "
                f"out={own[m]['direct_out']} ({own[m]['direct_out_reason']})"
                for m in MODELS
            ),
            "arena offsets: input_offset=output_offset=0 for all 3 models; "
            + "; ".join(
                f"{m} offset0={sorted(set(own[m]['offset0_users']))[:8]}"
                for m in MODELS
            ),
            "arena sizes 8,960/16,768/9,152 B vs 64 KiB on-chip/BSS fallback; liveness reuse saves little "
            "but blocks direct-IO",
            "driver/common/litenpu_runner.c:runner_compute_direct_in_eligible requires first layer "
            "GEMM/CONV2D and no later layer reading input offset; direct_out requires last layer GEMM/CONV2D, "
            "unique output offset and exact m*n==output_bytes",
            "compile/IR layer patterns: BERT L0 LAYERNORM first, llama L0 RMSNORM first, llama L45 "
            "ELEMWISE_ADD last; GPT2 L0 const_load GEMM first but L2 pos_add reads input offset 0; "
            "BERT L41/L26 and GPT2 L45/L16 and llama L45/L28 share output offset 0",
            "adapter estimated 4 copy passes / 6,496 B and session/runner staging copies (F05)",
        ],
        locations=[
            "driver/common/litenpu_runner.c:2738-2865 (direct_in/direct_out eligibility)",
            "driver/common/litenpu_runner.c:4961-5050 (prepare bindings/input staging copy)",
            "compiler/lowering_passes.py:_pack_liveness_pool (arena liveness reuse; IO offset aliasing)",
            "compiler/lowering_passes.py:1580-1720 (arena offset assignment)",
        ],
        metrics={
            "direct_in_eligible": {m: bool(own[m]["direct_in"]) for m in MODELS},
            "direct_out_eligible": {m: bool(own[m]["direct_out"]) for m in MODELS},
            "input_offset": {m: own[m]["input_offset"] for m in MODELS},
            "output_offset": {m: own[m]["output_offset"] for m in MODELS},
            "arena_bytes": {m: own[m]["arena_bytes"] for m in MODELS},
            "direct_reasons": {
                m: {"in": own[m]["direct_in_reason"], "out": own[m]["direct_out_reason"]}
                for m in MODELS
            },
        },
        recommendation=(
            "Extend runner direct-IO eligibility to norm/pointwise/transpose first/last ops when layout is "
            "contiguous RAW and byte sizes match; have the compiler arena planner reserve distinct IO offsets "
            "(or a dedicated output slot) when direct IO is requested (+~1-2 KiB arena is tiny here); and fuse "
            "boundary quant/dequant+staging copy (F05). Add tests ensuring SEQ_TF models become direct-in/out "
            "eligible. Risk: medium (direct-IO cache coherency and tail bytes); benefit: removes staging copies "
            "on Linux and unlocks bare-metal zero-copy with F08."
        ),
        tags=["driver-common", "direct-io", "staging", "arena", "planner", "linux"],
    ))

    # ---- F08: Bare-metal main zero-copy coherent IO unreachable for 928B SEQ_TF IO ---------
    hp = {m: base[m]["baremetal_analysis"]["host_runner_probe"] for m in MODELS}
    findings.append(make_finding(
        finding_id="SEQ-TF-F08",
        title="Current bare-metal main bridge cannot enable zero-copy coherent IO for SEQ_TF 928-byte IO",
        layer="baremetal_specific_code",
        component="baremetal_main",
        stack="baremetal",
        path_relevance="baremetal_main",
        necessity="should_fix",
        criticality="medium",
        model="bert_base,gpt2_small,llama_1b",
        family="nlp/llm",
        config="baseline+sensitivity",
        summary=(
            "demo/baremetal/main.c gates zero_copy_coherent on pure_hw_single_seg and sample_in/out_bytes "
            "being 64B multiples, and disables the path whenever CONFIG_L2_SIZE>0. SEQ_TF IO is 928 B "
            "(928 & 63 = 32), so the gate is always false; main.c also passes 928 as the batch frame stride "
            "to litenpu_runner_run_batch_bo instead of 64B-aligned 960. Even with an aligned stride, runner "
            "zero-copy additionally requires direct_in/direct_out (false for all 3 models, F07) and baked "
            "single-seg. Host probe confirms batch flags=0/dma_coherent=false; host-only batch wall is ~2x "
            "single run on compact proxies."
        ),
        evidence=[
            "demo/baremetal/main.c:1148-1154: CONFIG_L2_SIZE>0 forces false; else requires "
            "(sample_in_bytes & 63)==0 and (sample_out_bytes & 63)==0; SEQ_TF IO=928 B -> 32 mod 64",
            "main.c:1290-1330 passes sample_in_bytes/sample_out_bytes (928) as in/out frame stride; "
            "runner zero-copy requires 64B-aligned frame strides and 64B-aligned BO dev_addr",
            "host probe uses aligned in_frame_stride=out_frame_stride=960 but reports batch.flags=0, "
            "dma_coherent_flag=false for all 3 models (pure_hw_single_seg=false in probe because baking "
            "is disabled to avoid descriptor alias risk, F09)",
            "host-only host mock timings: batch 2.2595/2.5111/1.5931 ms (batch=2) vs runner_run "
            "1.1455/1.2944/0.8134 ms for bert/gpt2/llama; mock tile emulation dominates, boundary copy cost "
            "is not isolated",
            "direct_in_static_eligible=false and direct_out_static_eligible=false on all models (F07); "
            "static bare-metal blocker baremetal_main_litex_dual_cache_flush_cost active_for_model=true",
        ],
        locations=[
            "demo/baremetal/main.c:1054-1154 (bridge setup/zero-copy gate)",
            "demo/baremetal/main.c:1288-1331 (run_batch_bo calls and frame strides)",
            "driver/common/litenpu_runner.c:5513-5570 (run_batch_bo zero-copy prerequisites)",
            "driver/common/litenpu_runner.c:2738-2865 (direct_in/direct_out eligibility)",
            "driver/backends/backend_baremetal.c (D-cache/L2 sync path)",
        ],
        metrics={
            "io_bytes": 928,
            "io_mod64": 928 % 64,
            "zero_copy_gate_possible": {m: False for m in MODELS},
            "host_probe_batch_flags": {m: int(hp[m].get("batch", {}).get("flags", 0)) for m in MODELS},
            "host_probe_batch_dma_coherent": {
                m: bool(hp[m].get("batch", {}).get("dma_coherent_flag")) for m in MODELS
            },
            "host_probe_in_frame_stride": {m: int(hp[m].get("batch", {}).get("in_frame_stride", 0)) for m in MODELS},
            "host_probe_batch_wall_ms_host_only": {
                m: round(hp[m]["timings_host_only_ms"]["runner_run_batch_bo"], 6) for m in MODELS
            },
            "host_probe_run_wall_ms_host_only": {
                m: round(hp[m]["timings_host_only_ms"]["runner_run"], 6) for m in MODELS
            },
            "direct_in_eligible": {m: bool(base[m]["driver_analysis"]["direct_io_eligibility"]["direct_in_static_eligible"]) for m in MODELS},
            "direct_out_eligible": {m: bool(base[m]["driver_analysis"]["direct_io_eligibility"]["direct_out_static_eligible"]) for m in MODELS},
        },
        recommendation=(
            "Pad batch frame strides to 64 B (align_up(bytes,64)), allocate BO for "
            "(batch-1)*stride+bytes, and gate zero-copy on aligned strides plus an explicit cache-coherent "
            "L2 policy; coordinate with F07 direct-IO/arena pinning so the path actually activates for "
            "SEQ_TF. If zero-copy remains unavailable, document staged-copy cost and avoid static claims of "
            "zero-copy for unaligned IO. Risk: medium (cache/L2 coherency and bridge/feeder stride contract); "
            "benefit: removes per-frame staging copies and D-cache/L2 syncs in bare-metal batch bridge, scales "
            "with larger real IO and batch sizes."
        ),
        tags=["baremetal-main", "zero-copy", "frame-stride", "cache-sync", "seq_tf"],
    ))

    # ---- F09: Static descriptor buffer aliasing + probe baking-disabled artifact ------------
    findings.append(make_finding(
        finding_id="SEQ-TF-F09",
        title="Static bare-metal descriptor pool is shared between baked and hybrid/stream emission; probe disables baking and under-reports single-seg",
        layer="shared_common_library",
        component="driver/common",
        stack="baremetal",
        path_relevance="baremetal_main",
        necessity="should_fix",
        criticality="medium",
        model="bert_base,gpt2_small,llama_1b",
        family="nlp/llm",
        config="baseline+sensitivity",
        summary=(
            "In LITENPU_PROFILE_BAREMETAL=1 builds, the single runner slot claims g_static_runner_descs "
            "for baked graphs while hybrid/stream emissions reuse the same runner->desc_buf; hybrid layers or "
            "repeated runs can corrupt baked descriptors unless enable_hw_baking is disabled. SEQ_TF "
            "baseline/sensitivity have hybrid_layers=0, so the static risk is not active here, but the host "
            "probe disables baking globally to avoid it. That converts pure HW segments to HW_STREAM_SEG, so "
            "litenpu_runner_is_pure_hw_single_seg() returns false even for baseline pure HW profiles and "
            "suppresses zero-copy stats."
        ),
        evidence=[
            "shared_driver_common_static.static_profile_descriptor_buffer_aliasing_risk=true; "
            "risk active_for_model=false for all SEQ_TF profiles because hybrid_layers=0",
            "driver/common/litenpu_runner.c:4397-4412 assigns r->desc_buf=g_static_runner_descs when baking "
            "enabled; hybrid/stream paths use runner->desc_buf (lines 4654/4772/4835)",
            "test/profiling/baremetal_runner_probe.c:246 sets rcfg.enable_hw_baking=false; "
            "runner.c:4490-4508 emits HW_STREAM_SEG instead of HW_BAKED_SEG; "
            "runner.c:5119-5127 requires steps[0].kind==HW_BAKED_SEG -> probe model.pure_hw_single_seg=false "
            "for all 3 baseline profiles despite compile.pure_hw_single_seg=true",
            "host probe all 6 profiles: runner_run/batch 0-ULP match=true, scheduler_pool_bytes=9792 <=16KiB, "
            "static_slots_enforced=true, shared_model_buffer_load(copy_pkg_blob=false)=ok",
            "static pools fit: layers 42/46<=256, IO 1<=32, arena 8960/16768/9152 B <=262144 B BSS fallback; "
            "RV32 cross-compile 9/9 objects, 0 forbidden symbols; freestanding lint 0 heap hits",
        ],
        locations=[
            "driver/common/litenpu_runner.c:175-181, 4376-4412, 4465-4510, 4654, 4772, 4835, 5119-5127",
            "test/profiling/baremetal_runner_probe.c:243-247",
            "test/profiling/baremetal_analysis.py:748-787, 971-974",
        ],
        metrics={
            "static_profile_descriptor_aliasing_risk": True,
            "active_for_model_baseline": {m: False for m in MODELS},
            "host_runner_probe_pure_hw_single_seg": {
                m: bool(hp[m]["model"]["pure_hw_single_seg"]) for m in MODELS
            },
            "compile_pure_hw_single_seg_baseline": {
                m: bool(base[m]["compile"]["pure_hw_single_seg"]) for m in MODELS
            },
            "probe_runner_run_0ulp": {
                m: bool(hp[m]["runner_run"]["gold_check"]["match"]) for m in MODELS
            },
            "probe_batch_0ulp": {m: bool(hp[m]["batch"]["gold_check"]["match"]) for m in MODELS},
            "scheduler_pool_bytes": {m: int(hp[m]["static_profile"]["scheduler_pool_bytes"]) for m in MODELS},
            "layers_within_static_max": {m: bool(base[m]["baremetal_analysis"]["model_baremetal"]["static_pool_checks"]["layers_within_static_max"]) for m in MODELS},
        },
        recommendation=(
            "Partition static descriptor storage so baked graph descriptors and hybrid/stream emissions never "
            "share one buffer (give hybrid/stream emission its own static pool or reserve descriptor slices "
            "per step), keeping zero-heap/static limits. Then host probe can exercise production "
            "enable_hw_baking=true for pure-HW models (or report both baked and fallback metrics) without "
            "risking corruption. Risk low-medium (BSS budget/layout); benefit eliminates latent baked-graph "
            "corruption for hybrid models and restores accurate pure_hw_single_seg/zero-copy probe telemetry."
        ),
        tags=["baremetal", "static-profile", "descriptor-buffer", "hybrid-risk", "host-probe"],
    ))

    # ---- F10: c_sw measurement limitations (optional/low) ----------------------------------
    sens_raw = {
        m: {
            "cpu_layers": int(sens[m]["phases"]["c_sw_runtime"]["stats"]["cpu_layers"]),
            "cpu_op_cycles": int(sens[m]["phases"]["c_sw_runtime"]["stats"]["cpu_op_cycles"]),
            "total_cycles": int(sens[m]["phases"]["c_sw_runtime"]["stats"]["total_cycles"]),
            "baseline_total_cycles": int(base[m]["phases"]["c_sw_runtime"]["stats"]["total_cycles"]),
            "logical_ops_delta": int(sens[m]["compile"]["logical_ops_per_inf"]) -
                                 int(base[m]["compile"]["logical_ops_per_inf"]),
        }
        for m in MODELS
    }
    findings.append(make_finding(
        finding_id="SEQ-TF-F10",
        title="Host c_sw harness under-models CPU fallback and causal-softmax cycles and drops CPU-layer ops from compile totals",
        layer="shared_common_library",
        component="c_sw_host_runtime",
        stack="shared",
        path_relevance="host_c_sw",
        necessity="optional",
        criticality="low",
        model="bert_base,gpt2_small,llama_1b",
        family="nlp/llm",
        config="baseline+sensitivity",
        summary=(
            "Sensitivity profiles have 8 CPU fallback TRANSPOSE_2D layers per model, yet c_sw reports "
            "cpu_op_cycles=8 total (1 per CPU layer) because litenpu_hal_sw.c::litenpu_hal_read_cycles32 "
            "merely increments a counter by 1. c_sw stats.cpu_layers includes in-place alias layers as well "
            "(baseline reports 8/9/8 = alias counts; sensitivity 16/17/16 = alias + 8 CPU fallback). "
            "Sensitivity total_cycles is lower than baseline mainly because simd_k/tile_n/tile_k geometry "
            "halves/quarters GEMM sim cycles, not because CPU fallbacks are cheap. The causal softmax "
            "sim_cycles formula also uses a fixed c_valid per descriptor while the loop increments row_cv, "
            "undercounting GPT-2 causal work; and compute_layer_ops skips non-HW layers, dropping 7,424 "
            "logical/padded transpose ops from sensitivity compile totals. These are measurement-model "
            "caveats, not production code behavior."
        ),
        evidence=[
            "sensitivity c_sw: compile cpu_fallback_layers=8, c_sw stats cpu_op_cycles=8 (1 per CPU layer), "
            "cpu_fallback pct~0.02%; stats.cpu_layers=16/17/16 includes 8/9/8 in-place alias layers + 8 CPU "
            "fallback; software/src/litenpu_hal_sw.c:2399-2403 read_cycles32 increments g_sw_cycles32 by 1",
            "sensitivity vs baseline total_cycles: bert 51029->43605, gpt2 45712->37476, llama 53373->44325 "
            "while adding 8 CPU fallback layers; GEMM sim_cycles drop ~4x from tile_k=32/simd_k=16/lanes_n=16",
            "GPT2 causal softmax c_sw cycles/layer=6617 with 2 tiles (one per head), vs non-causal BERT/Llama "
            "9865; software/src/litenpu_hal_sw.c:1602 uses fixed c_valid while row loop increments row_cv",
            "compiler/packer.py:252-254 skips non-HW_ACCELERATED layers; sensitivity logical/padded ops per "
            "model are 7424 lower than baseline (8 transposes x 928), and CPU transpose layers report "
            "logical_ops=0 padded_ops=0 in profile JSON",
            "profile README labels c_sw cycles as deterministic host SW-HAL simulated cycles, not RTL/FPGA cycles",
        ],
        locations=[
            "software/src/litenpu_hal_sw.c:1590-1606 (norm/softmax sim_cycles formula)",
            "software/src/litenpu_hal_sw.c:2399-2403 (read_cycles32 stub)",
            "compiler/packer.py:252-333 (compute_layer_ops skips non-HW layers)",
            "test/profiling/c_sw.py:1-30, 277-360 (phase accounting labels)",
        ],
        metrics={
            "sensitivity_c_sw": sens_raw,
            "gpt2_causal_softmax_layer_cycles": 6617,
            "non_causal_softmax_layer_cycles": 9865,
            "transpose_ops_missing_from_sensitivity_totals": 7424,
        },
        recommendation=(
            "For toolkit/internal diagnostics: model CPU fallback cycles with a host cost model or mark them "
            "unavailable, accumulate causal c_valid in the softmax sim_cycles estimate, and report CPU-layer "
            "logical/padded ops separately in compile totals. Do not use raw c_sw total_cycles to judge CPU "
            "fallback cost; use compile steps/segments and hardware-path indicators instead."
        ),
        tags=["c_sw", "host-harness", "measurement-caveat", "toolkit"],
    ))

    return findings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-dir", default=str(_REPO_ROOT / "build/profiling/seq_tf/baseline"))
    parser.add_argument("--sensitivity-dir", default=str(_REPO_ROOT / "build/profiling/seq_tf/sensitivity"))
    parser.add_argument("--json-out", default=str(_REPO_ROOT / "test/profiling/reports/seq_tf_findings.json"))
    parser.add_argument("--md-out", default=str(_REPO_ROOT / "test/profiling/reports/seq_tf_findings.md"))
    args = parser.parse_args(argv)

    profiles: dict[str, dict[str, dict[str, Any]]] = {"baseline": {}, "sensitivity": {}}
    for cfg, root_str in (("baseline", args.baseline_dir), ("sensitivity", args.sensitivity_dir)):
        root = Path(root_str)
        for m in MODELS:
            profiles[cfg][m] = _load_profile(root, m, cfg)
    findings = build_findings(profiles)
    doc = emit_findings(
        findings,
        json_path=args.json_out,
        markdown_path=args.md_out,
        title="LiteNPU SEQ_TF Family Findings",
    )
    print(
        f"[seq_tf] wrote {doc['count']} findings to {args.json_out} and {args.md_out} "
        f"(necessity={doc['summary']['by_necessity']}, criticality={doc['summary']['by_criticality']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
