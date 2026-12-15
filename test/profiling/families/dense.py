#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Dense/MLP/Recommender family findings builder (`dlinear_mlp`, `dlrm_recommender`).

Reads the normalized `litenpu.profiling.v1` JSON profiles produced by
`test/profiling/profile_model.py` and emits validated
`litenpu.findings.v1` JSON + Markdown via `test.profiling.findings`.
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

MODELS = ("dlinear_mlp", "dlrm_recommender")
FAMILIES = {"dlinear_mlp": "mlp", "dlrm_recommender": "recommender"}


def _load_profile(base: Path, model: str, config: str) -> dict[str, Any]:
    path = base / config / model / f"{config}.json"
    if not path.is_file():
        raise FileNotFoundError(f"Missing profile JSON: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _metrics(p: dict[str, Any]) -> dict[str, Any]:
    return dict(p.get("findings_ready", {}).get("metrics", {}))


def _phase(p: dict[str, Any], name: str) -> dict[str, Any]:
    return p.get("phases", {}).get(name, {}) or {}


def _layer(p: dict[str, Any], idx: int) -> dict[str, Any]:
    for ly in p.get("layers", []):
        if int(ly.get("index", -1)) == idx:
            return ly
    raise KeyError(f"layer {idx} not found in profile")


def build_findings(
    profiles: dict[str, dict[str, dict[str, Any]]],
) -> list[dict[str, Any]]:
    """Build all dense/MLP/recommender findings from baseline+sensitivity profiles."""
    dil_b = profiles["dlinear_mlp"]["baseline"]
    dil_s = profiles["dlinear_mlp"]["sensitivity"]
    dlr_b = profiles["dlrm_recommender"]["baseline"]
    dlr_s = profiles["dlrm_recommender"]["sensitivity"]

    mc_dil = _metrics(dil_b)
    mc_dlr = _metrics(dlr_b)
    dil_c = dil_b["compile"]
    dlr_c = dlr_b["compile"]
    dlr_cs = dlr_s["compile"]
    dlr_c_sw = _phase(dlr_b, "c_sw_runtime")["stats"]
    dil_c_sw = _phase(dil_b, "c_sw_runtime")["stats"]
    dlr_probe = _phase(dlr_b, "driver_probe")
    dlr_bm = dlr_b["baremetal_analysis"]
    dil_bm = dil_b["baremetal_analysis"]
    dlr_bm_model = dlr_bm["model_baremetal"]["static_pool_checks"]
    dil_bm_model = dil_bm["model_baremetal"]["static_pool_checks"]
    dlr_drv = dlr_b["driver_analysis"]
    dil_drv = dil_b["driver_analysis"]
    dlr_l4 = _layer(dlr_b, 4)
    dlr_l1 = _layer(dlr_b, 1)
    dlr_l0 = _layer(dlr_b, 0)
    dil_l0 = _layer(dil_b, 0)

    findings: list[dict[str, Any]] = []

    # 1) Compiler const-load via zero-weight GEMM (dlrm pos_emb materialization).
    findings.append(make_finding(
        finding_id="dense-01",
        title="Constant tensor materialization emits a zero-weight GEMM (64.5 KB weights, 95% padded ops)",
        layer="compiler_rtl_adjacent",
        stack="shared",
        path_relevance="shared",
        necessity="must_fix",
        criticality="critical",
        model="dlrm_recommender",
        family="recommender",
        config="baseline",
        summary=(
            "compiler/onnx_frontend/context.py materialize_const_tensor() materializes a small constant "
            "initializer (here 672-byte positional embedding pos_emb_9_cdq) as an OpType.GEMM with an "
            "all-zero weight matrix plus per-channel epilogue bias, followed by a FLATTEN_RESHAPE alias. "
            "For dlrm_recommender layer L1 const_load_1 this turns 672 bytes of constant into a 96x672 "
            "zero-weight GEMM: 64,512 zero weight bytes, 8,064 epilogue bytes, and 2,064,384 padded ops "
            "(16x the 129,024 logical ops). It dominates package size, load/BO weight transfer, padded "
            "compute, and c_sw simulated cycles, and is not fixed by the sensitivity geometry."
        ),
        evidence=[
            f"L1 {dlr_l1['name']} op=GEMM shape 1x1x96->1x1x672 logical_ops={dlr_l1['logical_ops']} "
            f"padded_ops={dlr_l1['padded_ops']} padded_ratio={dlr_l1['padded_ratio']}",
            f"package weights_bytes={dlr_c['weights_bytes']} (const GEMM span 64,512 B = 87.5%), "
            f"epilogue_bytes={dlr_c['epilogue_bytes']} (const GEMM 8,064 B = 94.7%)",
            f"model padded_ratio={dlr_c['padded_ratio']:.3f} "
            f"({dlr_c['padded_ops_per_inf']}/{dlr_c['logical_ops_per_inf']} ops); "
            f"const L1 alone is {dlr_l1['padded_ops']} / {dlr_c['padded_ops_per_inf']} = "
            f"{100.0 * dlr_l1['padded_ops'] / dlr_c['padded_ops_per_inf']:.1f}% of padded ops",
            f"pkg_bytes={dlr_c['pkg_bytes']} vs dlinear_mlp {dil_c['pkg_bytes']}; "
            f"extra alias layer L2 {_layer(dlr_b, 2)['name']} op=FLATTEN_RESHAPE",
            f"sensitivity unchanged: padded_ops={dlr_cs['padded_ops_per_inf']}, "
            f"pkg_bytes={dlr_cs['pkg_bytes']}, L1 padded_ratio={_layer(dlr_s, 1)['padded_ratio']}",
            f"c_sw total_cycles={dlr_c_sw['total_cycles']} hw_cycles={dlr_c_sw['hw_cycles']} "
            f"(L1 profile pct_total_run={_phase(dlr_b, 'c_sw_runtime')['layer_profile'][1]['pct_total_run']}%)",
            f"host mock open/load/create wall (host-only): dlrm model_load="
            f"{dlr_probe.get('timing_ns_host_only', {}).get('model_load', 0)/1e6:.3f} ms, "
            f"session_create={dlr_probe.get('timing_ns_host_only', {}).get('session_create', 0)/1e6:.3f} ms "
            f"vs dlinear 0.083/0.128 ms",
        ],
        locations=[
            "compiler/onnx_frontend/context.py:materialize_const_tensor",
            "compiler/onnx_frontend/context.py:materialize_fp_array_tensor",
            "compiler/onnx_frontend/ops_pointwise.py (constant Add operand materialization)",
            "compiler/lowering.py (GEMM weight/epilogue packing)",
        ],
        metrics={
            "const_weight_bytes": 64512,
            "const_epilogue_bytes": 8064,
            "weights_bytes": int(dlr_c["weights_bytes"]),
            "epilogue_bytes": int(dlr_c["epilogue_bytes"]),
            "const_logical_ops": int(dlr_l1["logical_ops"]),
            "const_padded_ops": int(dlr_l1["padded_ops"]),
            "const_padded_ratio": float(dlr_l1["padded_ratio"]),
            "model_padded_ratio": float(dlr_c["padded_ratio"]),
            "pct_padded_ops_from_const": round(100.0 * dlr_l1["padded_ops"] / dlr_c["padded_ops_per_inf"], 2),
            "extra_layers": 2,
        },
        recommendation=(
            "Materialize immutable constants with a DMA/const-copy path (or reference a package constant "
            "region directly in the arena/binding table) instead of a zero-weight GEMM; alternatively "
            "fold constant Add operands into the consuming pointwise/Gather path. Add a compile-time "
            "check rejecting zero-weight GEMMs with all-zero weights. This removes 64.5 KB weights, "
            "8 KB epilogue, ~95% of padded ops, two layers, and most of dlrm's load/BO transfer cost."
        ),
        tags=["compiler", "constant-materialization", "padded-ops", "package-bloat", "shared"],
    ))

    # 2) Tile M padding waste on small M.
    findings.append(make_finding(
        finding_id="dense-02",
        title="GEMM M tile padding wastes 3x-16x on small token/batch shapes (M=1, M=7 -> tile_m=16)",
        layer="compiler_rtl_adjacent",
        stack="shared",
        path_relevance="shared",
        necessity="should_fix",
        criticality="high",
        model="dlrm_recommender",
        family="recommender",
        config="baseline",
        summary=(
            "The fixed tile_m=16 GEMM geometry pads dlrm_recommender's small M dimensions: L1 const_load "
            "M=1->16 (16x) and L4 proj_16_mm M=7->16 plus N=24->32 (3.05x). dlinear_mlp is unaffected "
            "(M=16, N=64/32, K=64/64 are exact). Note the c_sw simulated GEMM cycle formula uses m_valid "
            "(eff_m) rather than tile_m, so c_sw cycles understate the hardware M-padding cost reported "
            "by padded_ops; sensitivity geometry changes tile_n/tile_k but leaves tile_m=16."
        ),
        evidence=[
            f"L1 m_pad={dlr_l1['m_pad']} m_padded={dlr_l1['m_padded']} logical/padded="
            f"{dlr_l1['logical_ops']}/{dlr_l1['padded_ops']} ratio={dlr_l1['padded_ratio']}",
            f"L4 m_pad={dlr_l4['m_pad']} m_padded={dlr_l4['m_padded']} n_pad={dlr_l4['n_pad']} "
            f"n_padded={dlr_l4['n_padded']} ratio={dlr_l4['padded_ratio']:.3f}",
            f"dlinear L0 M/N/K = {dil_l0['m_pad']}/{dil_l0['n_pad']}/{dil_l0['k_pad']} padded_ratio="
            f"{dil_l0['padded_ratio']}",
            f"sensitivity geometry tile_m/tile_n/tile_k=16/32/32 keeps model padded_ratio="
            f"{dlr_cs['padded_ratio']:.3f} and dlinear padded_ratio="
            f"{_metrics(dil_s)['compile.padded_ratio']}",
            "software/src/litenpu_hal_sw.c: GEMM sim_cycles uses eff_m (m_valid) * k_steps * n_groups",
        ],
        locations=[
            "compiler/lowering.py (m_padded=align_up(m_logical, tile_m), GEMM padding)",
            "compiler/lowering_passes.py (GEMM HW classification and padded-op accounting)",
            "software/src/litenpu_hal_sw.c (GEMM sim_cycles eff_m)",
            "core/pe.py (adjacent SIMD MAC array tile_m gating candidate)",
        ],
        metrics={
            "dlinear_padded_ratio": float(dil_c["padded_ratio"]),
            "dlrm_padded_ratio": float(dlr_c["padded_ratio"]),
            "dlrm_proj_l4_padded_ratio": float(dlr_l4["padded_ratio"]),
            "dlrm_const_l1_padded_ratio": float(dlr_l1["padded_ratio"]),
            "tile_m": 16,
            "sensitivity_padded_ratio": float(dlr_cs["padded_ratio"]),
        },
        recommendation=(
            "Support small-M execution: row-gate/skip padded M rows in SIMD MAC/epilogue, offer a "
            "smaller tile_m profile for recommender/MLP, or batch/stack samples along M when multiple "
            "requests are available. Also align the c_sw cycle model with the actual hardware M-row "
            "processing (or document its logical-M assumption) so profiling does not under-report "
            "M-padding."
        ),
        tags=["compiler", "rtl-enabler", "tile-padding", "small-batch", "shared"],
    ))

    # 3) N tail compaction hybrid layer.
    findings.append(make_finding(
        finding_id="dense-03",
        title="N=24 output forces compact_rows_cpu_postpass hybrid layer, splitting pure-HW segment",
        layer="compiler_rtl_adjacent",
        stack="shared",
        path_relevance="shared",
        necessity="should_fix",
        criticality="high",
        model="dlrm_recommender",
        family="recommender",
        config="baseline",
        summary=(
            "dlrm_recommender L4 proj_16_mm has out_c=24, but n_padded=32 (tile_n=16). Because the "
            "output is not strided/pad64/tile-blocked and n_padded > out_c with out_rows=7>1, "
            "lowering_passes/lowering marks it hybrid compact_rows_cpu_postpass and runner emits a "
            "separate streaming step plus BO_SYNC + CPU compact rows. This makes pure_hw_single_seg=false, "
            "num_steps=2, adds 67752 padded ops (3.05x), blocks session batch/async/direct-out fast "
            "paths, and triggers the bare-metal static descriptor-buffer aliasing risk (dense-05)."
        ),
        evidence=[
            f"L4 out_c={dlr_l4['out_c']} n_padded={dlr_l4['n_padded']} m_pad={dlr_l4['m_pad']} "
            f"hybrid_reasons={dlr_l4['hybrid_reasons']} logical/padded={dlr_l4['logical_ops']}/"
            f"{dlr_l4['padded_ops']}",
            f"compile: pure_hw_layers={dlr_c['pure_hw_layers']} hybrid_layers={dlr_c['hybrid_layers']} "
            f"num_steps={dlr_c['num_steps']} hw_segments={dlr_c['hw_segments']} "
            f"pure_hw_single_seg={dlr_c['pure_hw_single_seg']} steps={dlr_c['steps']}",
            f"c_sw: compact_cycles={dlr_c_sw['compact_cycles']} compact_count=1 "
            f"other_runtime_control=71 cycles ({_phase(dlr_b, 'c_sw_runtime')['phase_cycles']['other_runtime_control']['pct_total']}%)",
            f"driver_analysis: session batch_fastpath_eligible={dlr_drv['runner_plan']['pure_hw_single_seg']} "
            f"(static mirror run_batch_fastpath_eligible="
            f"{dlr_drv['session_boundary']['run_batch_fastpath_eligible']}), "
            f"direct_out={dlr_drv['direct_io_eligibility']['direct_out_static_eligible']} "
            "reason=" + dlr_drv["direct_io_eligibility"]["direct_out_reason"],
            f"sensitivity geometry tile_n=32 still pads N=24->32 and keeps hybrid_layers="
            f"{dlr_cs['hybrid_layers']} num_steps={dlr_cs['num_steps']}",
        ],
        locations=[
            "compiler/lowering_passes.py:_classify_layer_hw_io (needs_comp)",
            "compiler/lowering.py (n_padded=align_up(out_c, tile_n))",
            "driver/common/litenpu_runner.c:runner_layer_needs_compact / runner_exec_hybrid_layer",
            "driver/common/litenpu_cpu_fallback.c:litenpu_cpu_compact_rows_inplace",
        ],
        metrics={
            "out_c": int(dlr_l4["out_c"]),
            "n_padded": int(dlr_l4["n_padded"]),
            "hybrid_layers": int(dlr_c["hybrid_layers"]),
            "num_steps": int(dlr_c["num_steps"]),
            "pure_hw_single_seg": bool(dlr_c["pure_hw_single_seg"]),
            "l4_padded_ratio": float(dlr_l4["padded_ratio"]),
            "compact_cycles": int(dlr_c_sw["compact_cycles"]),
        },
        recommendation=(
            "Let GEMM epilogue/output writer mask tail N columns and write exact out_c=24 bytes per row "
            "(or perform compaction in hardware via DMA2D), eliminating the CPU compact postpass and "
            "keeping dlrm a single pure-HW segment. At minimum allow hybrid models to retain direct-out "
            "and avoid reusing baked descriptor storage."
        ),
        tags=["compiler", "rtl-enabler", "hybrid", "small-shape", "shared"],
    ))

    # 4) Adapter disabled policy rejects fused Add on CORE_BASE dlinear.
    findings.append(make_finding(
        finding_id="dense-04",
        title="ORT/ET disabled policy delegates 0 subgraphs for dlinear_mlp (Add rejected for missing POINTWISE despite GEMM fusion)",
        layer="runtime_adapter_code",
        component="onnxruntime",
        stack="linux",
        path_relevance="linux",
        necessity="should_fix",
        criticality="high",
        model="dlinear_mlp",
        family="mlp",
        config="baseline",
        summary=(
            "dlinear_mlp is a CORE_BASE model whose QDQ MatMul+Add+Relu lowers to two GEMMs with fused "
            "bias and ReLU activation (no POINTWISE feature required). The ORT/ET disabled-policy node "
            "predicate in adapters/executorch/aot_partitioner.py can_partition_onnx_node rejects the "
            "two bias Add nodes because HWFeature.POINTWISE is absent, splitting the graph into no "
            "valid convex subgraphs; the real partitioner returns 0 custom subgraphs and 14 remaining "
            "CPU nodes. auto_cpu policy delegates 12 nodes in 1 subgraph. So the default disabled "
            "policy silently fails to offload the only CORE_BASE MLP model."
        ),
        evidence=[
            "adapter_analysis.partitioners.disabled: custom_subgraphs=0, delegated_nodes_estimate=0, "
            "remaining_cpu_nodes_count=14",
            "predicate_rejected_by_reason={'const_weight_dequantize': 2, 'missing_feature:POINTWISE': 2} "
            "(rejected_by_op: Add=2, DequantizeLinear=2)",
            "auto_cpu: custom_subgraphs=1, delegated_nodes_estimate=12, remaining_cpu_nodes_count=0, "
            "pkg_bytes=7616",
            "compiler_policy_cross_check.compiler_non_boundary_cpu_layers=[] "
            "(compiled package has 2 pure HW GEMM layers, 0 CPU fallback)",
            "manual partition_onnx_for_litenpu(dlinear, CORE_BASE, disabled) returns unmodified 14-node graph",
        ],
        locations=[
            "adapters/executorch/aot_partitioner.py:can_partition_onnx_node (POINTWISE op set)",
            "adapters/onnxruntime/ep_partitioner.py:partition_onnx_for_litenpu",
            "compiler/lowering_passes.py:_linear_needs_pointwise (fused Add/ReLU accepted on CORE_BASE)",
        ],
        metrics={
            "disabled_subgraphs": int(mc_dil["adapter.ort_disabled_subgraphs"]),
            "disabled_remaining_cpu_nodes": int(mc_dil["adapter.ort_disabled_remaining_cpu_nodes"]),
            "auto_cpu_subgraphs": int(mc_dil["adapter.ort_auto_cpu_subgraphs"]),
            "auto_cpu_delegated_nodes": int(
                dil_b["adapter_analysis"]["partitioners"]["policies"]["auto_cpu"]["delegated_nodes_estimate"]
            ),
            "missing_pointwise_rejections": 2,
            "compiler_cpu_layers": int(dil_c["cpu_fallback_layers"]),
        },
        recommendation=(
            "Teach the disabled-policy predicate to accept Add/Relu/Clip nodes that are fused into a "
            "preceding MatMul/Gemm by the compiler for CORE_BASE (e.g. evaluate the compiled subgraph "
            "capability or replicate _linear_needs_pointwise fusion rules), or make auto_cpu the "
            "documented/default adapter policy. Add an adapter test that dlinear offloads under disabled."
        ),
        tags=["adapter", "partitioner", "disabled-policy", "fusion", "linux"],
    ))

    # 5) Baremetal static descriptor-buffer aliasing on hybrid dlrm.
    findings.append(make_finding(
        finding_id="dense-05",
        title="Bare-metal static profile reuses baked graph descriptor buffer for hybrid streaming (dlrm corruption)",
        layer="shared_common_library",
        component="driver/common",
        stack="baremetal",
        path_relevance="baremetal_main",
        necessity="must_fix",
        criticality="critical",
        model="dlrm_recommender",
        family="recommender",
        config="baseline",
        summary=(
            "In the current bare-metal main build (LITENPU_PROFILE_BAREMETAL=1), litenpu_runner_cfg_init_default "
            "sets enable_hw_baking=true; static allocation claims g_static_runner_descs (cap 1024) as "
            "runner->desc_buf and bakes step0's pure-HW segment (L0-L3) into it. dlrm's hybrid L4 "
            "proj_16_mm uses runner_exec_hybrid_layer -> litenpu_cmd_builder_init_stream(..., "
            "runner->desc_buf, ...) to emit its streaming descriptors into the same buffer, overwriting "
            "the baked step0 descriptors. demo/baremetal/main.c phase2 selftest runs once successfully "
            "(step0 then hybrid overwrite), then phase3 batch bridge re-runs step0 with corrupted "
            "descriptors (even frame 0 after phase2, or frame 1 of the first batch). The host mock "
            "runner probe masks this by forcing enable_hw_baking=false; dlinear has no hybrid layer so "
            "it is not affected."
        ),
        evidence=[
            f"compile hybrid_layers={dlr_c['hybrid_layers']} num_steps={dlr_c['num_steps']} "
            f"pure_hw_single_seg={dlr_c['pure_hw_single_seg']}",
            f"baremetal model_baremetal.static_pool_checks: baked_graph_descriptor_aliasing_risk_active="
            f"{dlr_bm_model['baked_graph_descriptor_aliasing_risk_active']}, "
            f"hybrid_layers={dlr_bm_model['hybrid_layers']}",
            f"host_runner_probe: enable_hw_baking={dlr_bm['host_runner_probe']['enable_hw_baking']}, "
            f"runner_run_0ulp={_phase(dlr_b, 'baremetal_host_runner_probe').get('runner_run_0ulp')}, "
            f"batch_0ulp={_phase(dlr_b, 'baremetal_host_runner_probe').get('batch_0ulp')}",
            "driver/common/litenpu_runner.c: g_static_runner_descs (desc_buf, cap 1024) vs hybrid "
            "emit at runner->desc_buf / static_stream_descs cap 64",
            f"demo/baremetal/main.c: phase2 selftest (1 run) then phase3 run_batch_bo repeated "
            f"(runner default enable_hw_baking=true; phase2/phase3 both present)",
            f"dlinear: hybrid_layers={dil_bm_model['hybrid_layers']} "
            f"aliasing_risk_active={dil_bm_model['baked_graph_descriptor_aliasing_risk_active']}",
        ],
        locations=[
            "driver/common/litenpu_runner.c:180 (g_static_runner_descs)",
            "driver/common/litenpu_runner.c:4376-4410 (static desc_buf selection)",
            "driver/common/litenpu_runner.c:4834-4838 (hybrid stream desc emission into runner->desc_buf)",
            "driver/common/litenpu_runner.c:4701 (runner_exec_hybrid_layer)",
            "demo/baremetal/main.c:788 (runner_create with default enable_hw_baking=true)",
            "demo/baremetal/main.c (phase2 selftest then phase3 batch bridge)",
        ],
        metrics={
            "hybrid_layers": int(dlr_c["hybrid_layers"]),
            "num_steps": int(dlr_c["num_steps"]),
            "static_desc_cap": 1024,
            "static_stream_cap": 64,
            "enable_hw_baking_default": True,
            "aliasing_risk_active": bool(dlr_bm_model["baked_graph_descriptor_aliasing_risk_active"]),
            "host_probe_baking_disabled": True,
        },
        recommendation=(
            "Never alias baked graph descriptors with stream/hybrid scratch: reserve a separate static "
            "stream descriptor buffer (e.g. static_stream_descs) for hybrid/stream emission even when "
            "baking claims g_static_runner_descs, or automatically disable baking when the package has "
            "hybrid/CPU steps. Add a host/RV32 repeated-run 0-ULP test that leaves enable_hw_baking at "
            "its production default and runs selftest + batch."
        ),
        tags=["baremetal", "current-baremetal-main", "descriptor-buffer", "hybrid", "corruption", "must-fix"],
    ))

    # 6) Direct IO eligibility excludes GATHER-first / n_padded!=out_c.
    findings.append(make_finding(
        finding_id="dense-06",
        title="Runner direct-IO eligibility excludes GATHER-first embedding models and hybrid/tail outputs",
        layer="shared_common_library",
        component="driver/common",
        stack="shared",
        path_relevance="shared",
        necessity="should_fix",
        criticality="high",
        model="dlrm_recommender",
        family="recommender",
        config="baseline",
        summary=(
            "runner_compute_direct_in_eligible() explicitly rejects first-op GATHER (and WHERE_SELECT/"
            "CONCAT), and runner_compute_direct_out_eligible() requires the last non-noop layer to be "
            "pure_hw and GEMM/CONV with n_padded==out_c. dlrm_recommender is Gather-first (28-byte "
            "INT32 input_ids) and ends in a hybrid GEMM with n_padded=32 != out_c=24, so both "
            "direct_in and direct_out are false; its 28B/168B IO is also not 64B-aligned for zero-copy "
            "frame strides. dlinear is pure_hw and direct-in/out eligible, but adapter views cannot use "
            "BOs. Every dlrm frame therefore copies input into the arena and output out of the arena."
        ),
        evidence=[
            "dlrm driver_analysis.direct_io_eligibility: direct_in_static_eligible=False "
            "(reason='" + dlr_drv["direct_io_eligibility"]["direct_in_reason"] + "'), "
            "direct_out_static_eligible=False (reason='" + dlr_drv["direct_io_eligibility"]["direct_out_reason"] + "')",
            f"dlrm IO: input_bytes={dlr_c['input_bytes']} (INT32 [1,7]) output_bytes={dlr_c['output_bytes']} "
            f"(INT8 [1,7,24]); both not multiples of 64",
            f"dlrm L0 op={dlr_l0['op']} in_arena_off={dlr_l0['in_arena_off']} "
            f"out_arena_off={dlr_l0['out_arena_off']} logical/padded={dlr_l0['logical_ops']}/{dlr_l0['padded_ops']}",
            "dlrm L4 n_padded=32 != out_c=24 and execution_class=hybrid",
            f"dlinear driver_analysis: direct_in_static_eligible="
            f"{dil_drv['direct_io_eligibility']['direct_in_static_eligible']}, "
            f"direct_out_static_eligible={dil_drv['direct_io_eligibility']['direct_out_static_eligible']}, "
            f"adapter_path_zero_copy_bo_possible="
            f"{dil_drv['direct_io_eligibility']['adapter_path_zero_copy_bo_possible']}",
            f"dlrm adapter copy passes={mc_dlr['adapter.estimated_copy_pass_count']} "
            f"bytes={mc_dlr['adapter.estimated_copy_bytes_total']} (28B in, 168B out, dequant 672B)",
        ],
        locations=[
            "driver/common/litenpu_runner.c:runner_compute_direct_in_eligible (GATHER rejection)",
            "driver/common/litenpu_runner.c:runner_compute_direct_out_eligible (pure_hw GEMM/CONV only)",
            "driver/common/litenpu_runner.c:litenpu_runner_run_batch_bo (zero_copy gate)",
            "driver/common/litenpu_session.c:sess_is_zero_copy_eligible",
        ],
        metrics={
            "dlrm_direct_in": bool(dlr_drv["direct_io_eligibility"]["direct_in_static_eligible"]),
            "dlrm_direct_out": bool(dlr_drv["direct_io_eligibility"]["direct_out_static_eligible"]),
            "dlrm_input_bytes": int(dlr_c["input_bytes"]),
            "dlrm_output_bytes": int(dlr_c["output_bytes"]),
            "dlinear_direct_in": bool(dil_drv["direct_io_eligibility"]["direct_in_static_eligible"]),
            "dlinear_direct_out": bool(dil_drv["direct_io_eligibility"]["direct_out_static_eligible"]),
        },
        recommendation=(
            "Generalize direct-IO eligibility: allow GATHER/DMA2D as direct-in when its index input is "
            "at the input binding offset and satisfies DMA alignment; allow exact-width or masked "
            "pointwise/GEMM outputs as direct-out; allow 64B-padded per-frame strides around tiny "
            "unaligned frames. On the adapter side, pass caller BOs/physical addresses so the session "
            "can import external BOs instead of staging."
        ),
        tags=["driver-common", "zero-copy", "gather", "boundary-overhead", "shared"],
    ))

    # 7) Baremetal main zero-copy gate.
    findings.append(make_finding(
        finding_id="dense-07",
        title="Bare-metal main zero-copy coherent gate rejects dlrm and is blanket-disabled whenever L2 is configured",
        layer="baremetal_specific_code",
        component="baremetal_main",
        stack="baremetal",
        path_relevance="baremetal_main",
        necessity="should_fix",
        criticality="medium",
        model="dlrm_recommender",
        family="recommender",
        config="baseline",
        summary=(
            "demo/baremetal/main.c computes zero_copy_coherent only when CONFIG_L2_SIZE==0 and the "
            "runner is pure_hw_single_seg with sample_in_bytes and sample_out_bytes both 64B-aligned; "
            "otherwise it takes the staged path with per-frame arena copies and BO/cache syncs. "
            "dlrm (28B in / 168B out, hybrid/non-pure single segment) always fails and runs staged. "
            "dlinear (1024B/512B aligned, pure 1-seg) qualifies on L2-less SoCs, but setting any "
            "CONFIG_L2_SIZE>0 forces zero_copy_coherent=false for every model, so even dlinear loses "
            "zero-copy and double-buffered direct batches on L2 boards."
        ),
        evidence=[
            f"main.c: zero_copy_coherent = false when CONFIG_L2_SIZE > 0 else "
            f"litenpu_runner_is_pure_hw_single_seg && (sample_in_bytes & 63)==0 && (sample_out_bytes & 63)==0",
            f"dlrm sample lengths: {dlr_c['input_bytes']} B input / {dlr_c['output_bytes']} B output; "
            f"pure_hw_single_seg={dlr_c['pure_hw_single_seg']}",
            f"dlinear: pure_hw_single_seg={dil_c['pure_hw_single_seg']}, input/output bytes="
            f"{dil_c['input_bytes']}/{dil_c['output_bytes']} (64B aligned)",
            f"runner_run_batch_bo zero_copy gate additionally requires pure_hw_1seg, can_direct_in/out, "
            f"64B frame stride/addr; dlrm batch_0ulp passed only on staged path "
            f"(host mock batch flags=0, strides 64/192)",
            f"baremetal main bridge has 2 ping-pong slots, doorbell IRQ/WFI, WB checksum; staged path "
            f"per frame calls runner_run_multi (dlrm 2 sync steps/frame)",
        ],
        locations=[
            "demo/baremetal/main.c:1148-1153 (zero_copy_coherent gate, CONFIG_L2_SIZE disable)",
            "demo/baremetal/main.c:1288-1350 (zero-copy vs staged batch branch, BO_SYNC/checksum)",
            "driver/common/litenpu_runner.c:litenpu_runner_run_batch_bo (zero_copy gate)",
        ],
        metrics={
            "dlrm_zero_copy_eligible": False,
            "dlinear_zero_copy_eligible_no_l2": True,
            "l2_forces_staged": True,
            "dlrm_input_bytes": int(dlr_c["input_bytes"]),
            "dlrm_output_bytes": int(dlr_c["output_bytes"]),
            "bridge_slots": int(mc_dlr["baremetal.current_main_bridge_slots"]),
        },
        recommendation=(
            "Remove the blanket CONFIG_L2_SIZE disable or replace it with targeted cache maintenance "
            "for the small IO regions; allow zero-copy when BO base addresses are 64B-aligned and "
            "use 64B-padded frame strides for tiny unaligned sample byte sizes (DMA/descriptor already "
            "supports padded strides). Keep staged fallback for genuinely DMA-incompatible layouts."
        ),
        tags=["baremetal-main", "zero-copy", "l2-cache", "small-tensor", "staged-fallback"],
    ))

    # 8) Adapter LOGICAL view staging + FP32 boundary copies.
    findings.append(make_finding(
        finding_id="dense-08",
        title="ORT/ET LOGICAL host views force staging double-copy and FP32 boundary quant/dequant on tiny dense IO",
        layer="runtime_adapter_code",
        component="onnxruntime",
        stack="linux",
        path_relevance="linux",
        necessity="should_fix",
        criticality="medium",
        model="dlinear_mlp",
        family="mlp",
        config="baseline",
        summary=(
            "Both adapters mark every tensor view LITENPU_IO_LAYOUT_LOGICAL and pass host pointers with "
            "no BO. driver/common/litenpu_session.c therefore stages every boundary tensor: for dlinear "
            "it quantizes FP32 input to int8 staging, runner copies staging->arena (1 KB), runner copies "
            "arena->staging (512 B), and session dequantizes to FP32 output (2 KB) = 4 copy passes / "
            "4,608 B per call. dlrm skips input quant (INT32 ids) but still copies 28 B staging->arena, "
            "168 B arena->staging, and dequantizes 168 elements = 3 passes / 868 B. This also prevents "
            "zero-copy BO import even for dlinear whose runner is direct-in/out eligible, and adds "
            "per-call FP32 quant/dequant whose host cost is visible on tiny models."
        ),
        evidence=[
            f"dlinear boundary_io: estimated_copy_passes={mc_dil['adapter.estimated_copy_pass_count']} "
            f"bytes={mc_dil['adapter.estimated_copy_bytes_total']} layout_transpose="
            f"{mc_dil['adapter.layout_transpose_inputs']}/{mc_dil['adapter.layout_transpose_outputs']} "
            f"fp32 quant/dequant={mc_dil['adapter.fp32_quant_inputs']}/{mc_dil['adapter.fp32_dequant_outputs']}",
            f"dlrm boundary_io: estimated_copy_passes={mc_dlr['adapter.estimated_copy_pass_count']} "
            f"bytes={mc_dlr['adapter.estimated_copy_bytes_total']} layout_transpose="
            f"{mc_dlr['adapter.layout_transpose_inputs']}/{mc_dlr['adapter.layout_transpose_outputs']} "
            f"fp32 quant/dequant={mc_dlr['adapter.fp32_quant_inputs']}/{mc_dlr['adapter.fp32_dequant_outputs']}",
            f"dlinear driver_probe host wall (host-only): session_run="
            f"{mc_dil['driver_probe.session_run_wall_ms_host_only']} ms, quantize="
            f"{mc_dil['driver_probe.quantize_wall_ms_host_only']} ms, dequantize="
            f"{mc_dil['driver_probe.dequantize_wall_ms_host_only']} ms, other_boundary="
            f"{mc_dil['driver_probe.other_boundary_wall_ms_host_only']} ms, runner_exec="
            f"{mc_dil['driver_probe.runner_exec_wall_ms_host_only']} ms",
            "source: adapters/onnxruntime/litenpu_ort_custom_op.c sets LITENPU_IO_LAYOUT_LOGICAL; "
            "adapters/executorch/litenpu_et_backend.cpp sets LITENPU_IO_LAYOUT_LOGICAL",
            "source: driver/common/litenpu_session.c sess_acquire/prepare_input_binding/"
            "prepare_output_binding + litenpu_cpu_quantize_f32/dequantize_f32; "
            "runner_prepare_bindings_and_inputs/runner_copy_out_item memcpy to/from arena",
            "dlrm driver_probe run failed (toolkit limitation: logical_fp32 dtype + invalid INT32 "
            "index fill), so dlrm boundary wall is static-estimate only",
        ],
        locations=[
            "adapters/onnxruntime/litenpu_ort_custom_op.c (LOGICAL view, session_run)",
            "adapters/executorch/litenpu_et_backend.cpp (LOGICAL view, delegate_execute)",
            "driver/common/litenpu_session.c:sess_prepare_input_binding/sess_prepare_output_binding/"
            "sess_unpack_output_view",
            "driver/common/litenpu_cpu_fallback.c:litenpu_cpu_quantize_f32/dequantize_f32",
            "driver/common/litenpu_runner.c:runner_prepare_bindings_and_inputs/runner_copy_out_item",
        ],
        metrics={
            "dlinear_copy_passes": int(mc_dil["adapter.estimated_copy_pass_count"]),
            "dlinear_copy_bytes": int(mc_dil["adapter.estimated_copy_bytes_total"]),
            "dlrm_copy_passes": int(mc_dlr["adapter.estimated_copy_pass_count"]),
            "dlrm_copy_bytes": int(mc_dlr["adapter.estimated_copy_bytes_total"]),
            "dlinear_fp32_quant_inputs": int(mc_dil["adapter.fp32_quant_inputs"]),
            "dlinear_fp32_dequant_outputs": int(mc_dil["adapter.fp32_dequant_outputs"]),
            "dlinear_probe_quantize_ms_host_only": float(mc_dil["driver_probe.quantize_wall_ms_host_only"]),
        },
        recommendation=(
            "Expose a BO-backed tensor/IOBinding path in both adapters so runner/ session can import "
            "external BOs and skip staging copies; when FP32 views are required, fuse quantize/dequantize "
            "with staging/memcpy and vectorize/block kernels. For INT32/raw inputs pass-through should "
            "avoid staging entirely."
        ),
        tags=["adapter", "logical-layout", "fp32-boundary", "staging", "zero-copy", "linux"],
    ))

    # 9) ExecuTorch per-call allocations + mutex + single-sample sync.
    findings.append(make_finding(
        finding_id="dense-09",
        title="ExecuTorch adapter allocates per-call view vectors and single-sample sync calls ignore batch fastpath",
        layer="runtime_adapter_code",
        component="executorch",
        stack="linux",
        path_relevance="linux",
        necessity="should_fix",
        criticality="medium",
        model="dlinear_mlp",
        family="mlp",
        config="baseline",
        summary=(
            "LiteNPUETBackend::execute allocates a std::vector<TensorView> for args and then "
            "LiteNPUBackend::execute allocates two more std::vector<litenpu_tensor_view_t> for C "
            "views on every inference, takes handle->mu, and calls litenpu_delegate_execute -> "
            "litenpu_session_run synchronously per sample. ORT uses stack arrays for <=16 IO but also "
            "locks its kernel mutex and session OS mutex per sync call. Neither adapter exposes batch or "
            "async submission even for dlinear's pure_hw_single_seg fastpath (runner_batch/async "
            "eligible=true), so tiny dense graphs pay fixed host allocation/lock/syscall overhead on "
            "every single-sample call."
        ),
        evidence=[
            f"dlinear driver_analysis.session_boundary: run_batch_fastpath_eligible="
            f"{dil_drv['session_boundary']['run_batch_fastpath_eligible']}, "
            f"async_submit_fastpath_eligible={dil_drv['session_boundary']['async_submit_fastpath_eligible']}, "
            "session_lock_held_during_sync_run=true",
            "adapters/executorch/litenpu_et_backend.cpp: execute() creates std::vector<TensorView> views(total); "
            "impl_.execute creates std::vector<litenpu_tensor_view_t> c_ins/c_outs (2 heap allocs per call); "
            "MutexGuard in impl_.execute",
            "adapters/onnxruntime/litenpu_ort_custom_op.c: KernelComputeV2 stack views, "
            "pthread_mutex_lock(&kernel->mu) around litenpu_session_run; session_run locks OS mutex too",
            f"dlinear c_sw total_cycles={dil_c_sw['total_cycles']} "
            f"(hw_dispatch={dil_c_sw['phase_percent_of_total']['hw_dispatch']}%, "
            f"other_runtime_control=13 cycles) — per-call host overhead is comparable to tiny compute",
            f"dlrm hybrid plan reports non_pure_hw_async_sync_fallback="
            f"{dlr_drv['session_boundary']['non_pure_hw_async_uses_sync_fallback']}",
        ],
        locations=[
            "adapters/executorch/litenpu_et_backend.cpp:250-305 (execute vectors/mutex)",
            "adapters/onnxruntime/litenpu_ort_custom_op.c:242-243 (mutex + session_run)",
            "driver/common/litenpu_session.c:2415 (session mutex held for sync run)",
            "driver/common/litenpu_runner.c:litenpu_runner_prepare_async/submit_async (fastpath unused by adapters)",
        ],
        metrics={
            "et_per_call_view_vectors": 3,
            "ort_stack_io_max": 16,
            "dlinear_run_batch_fastpath_eligible": True,
            "dlinear_async_fastpath_eligible": True,
            "dlinear_c_sw_control_cycles": int(
                _phase(dil_b, "c_sw_runtime")["phase_cycles"]["other_runtime_control"]["cycles"]
            ),
        },
        recommendation=(
            "Add stack/fixed view buffers in ET (or small-vector), avoid per-call allocations, avoid "
            "double adapter+session locking for single-threaded use, and expose batch/async execution "
            "(or accept multiple samples per delegate call) so pure-HW dense models can use the "
            "existing run_batch fastpath."
        ),
        tags=["adapter", "executorch", "per-call-overhead", "batch-fastpath", "linux"],
    ))

    # 10) Shared runner staging/full-arena sync and BO allocation overhead.
    findings.append(make_finding(
        finding_id="dense-10",
        title="Runner syncs/copies the whole arena BO per inference and over-allocates arena/epilogue BOs",
        layer="shared_common_library",
        component="driver/common",
        stack="shared",
        path_relevance="shared",
        necessity="should_fix",
        criticality="medium",
        model="dlinear_mlp",
        family="mlp",
        config="baseline",
        summary=(
            "For host-data calls, runner_prepare_bindings_and_inputs copies input into the arena BO and "
            "marks it CPU-dirty; runner_flush_cpu_dirty calls litenpu_bo_sync on the full arena BO "
            "(2,048 B dlinear / 12,352 B dlrm) rather than the 1,024 B/28 B input subrange. After "
            "execution, runner_flush_hw_dirty syncs the full arena BO FROM_DEV before runner_copy_out_item "
            "copies only 512 B/168 B to the caller. The driver probe records 2 bo_sync calls per dlinear "
            "run. Runner creation also allocates 2 arena slots by default (4,096 B dlinear, 24,704 B "
            "dlrm) and an epilogue BO with an extra tile_n*12-byte tail (4 BO allocs total: 11,584 B "
            "dlinear / 107,136 B dlrm). On PCIe/platform backends these become per-call BO_SYNC/ioctl "
            "or cache-flush costs; on bare-metal they are full-arena cache flush + copy costs."
        ),
        evidence=[
            f"dlinear arena_bytes={dil_c['arena_bytes']} input={dil_c['input_bytes']} "
            f"output={dil_c['output_bytes']} weights={dil_c['weights_bytes']} "
            f"epilogue={dil_c['epilogue_bytes']}",
            f"driver probe p0 BO allocs: calls=4 bytes=11584 by_partition="
            f"{_phase(dil_b, 'driver_probe').get('process_wraps', {}).get('bo_alloc_bytes_by_partition', {})}",
            f"dlrm BO allocs: calls=4 bytes=107136 by_partition="
            f"{_phase(dlr_b, 'driver_probe').get('process_wraps', {}).get('bo_alloc_bytes_by_partition', {})}",
            f"dlinear driver probe wraps: bo_sync_calls="
            f"{_phase(dil_b, 'driver_probe')['runs'][1]['wraps']['bo_sync_calls']}, "
            f"bo_sync_wall_ns={_phase(dil_b, 'driver_probe')['runs'][1]['wraps']['bo_sync_wall_ns']} "
            "(host-only mock timing)",
            "source: litenpu_runner.c runner_flush_cpu_dirty/hw_dirty call litenpu_bo_sync(arena_bo) "
            "over whole BO; runner_prepare_bindings_and_inputs/copy_out_item copy only IO bytes",
            "source: litenpu_runner.c arena allocation wants 2 slots by default for num_cores<=2; "
            "epilogue_bo alloc adds tile_n*12 tail bytes",
            f"baremetal scheduler_pool_bytes={mc_dil['baremetal.host_runner_probe_scheduler_pool_bytes']} "
            f"B <=16 KiB; arena fits default BSS/high-DRAM paths",
        ],
        locations=[
            "driver/common/litenpu_runner.c:runner_prepare_bindings_and_inputs (input memcpy)",
            "driver/common/litenpu_runner.c:runner_flush_cpu_dirty/runner_flush_hw_dirty (full-arena BO_SYNC)",
            "driver/common/litenpu_runner.c:runner_copy_out_item (output memcpy)",
            "driver/common/litenpu_runner.c:4280-4360 (weights/epilogue/2 arena slot BO allocs)",
        ],
        metrics={
            "dlinear_arena_bytes": int(dil_c["arena_bytes"]),
            "dlrm_arena_bytes": int(dlr_c["arena_bytes"]),
            "dlinear_bo_alloc_bytes": 11584,
            "dlrm_bo_alloc_bytes": 107136,
            "bo_alloc_calls": 4,
            "default_arena_slots": 2,
            "dlinear_bo_sync_calls_per_run": 2,
        },
        recommendation=(
            "Sync only the touched IO subranges with litenpu_bo_sync_range and skip full-arena sync "
            "for unchanged regions; use direct caller IO BOs/subviews when provided; allocate one "
            "arena slot when async/multi-slot concurrency is not requested; avoid the epilogue BO tail "
            "over-allocation where descriptor bounds allow. Combine with direct-IO eligibility expansion "
            "(dense-06) to remove staging copies for dense models."
        ),
        tags=["driver-common", "bo-sync", "arena", "memcpy", "small-model", "shared"],
    ))

    # 11) Linux kernel driver per-call wait/submit.
    findings.append(make_finding(
        finding_id="dense-11",
        title="Linux kernel wait/ioctl path adds 10 ms wait slices and per-step submit/wait round-trips on tiny dense models",
        layer="kernel_driver",
        component="driver/kernel",
        stack="linux",
        path_relevance="linux",
        necessity="should_fix",
        criticality="high",
        model="dlrm_recommender",
        family="recommender",
        config="baseline",
        summary=(
            "On the Linux npu:// path each runner step issues NPU_IOC_SUBMIT and NPU_IOC_WAIT; "
            "npu_ioctl_wait serializes poll via fe->lock, uses 10 ms wait_event_interruptible_timeout "
            "slices (plus per-core progress watchdog), and performs per-BO finish_for_cpu cache/DMA sync "
            "at completion. dlinear has one step (1 submit + 1 wait), while dlrm's hybrid split has two "
            "steps (2 submits + 2 waits, plus BO settle between steps) even though c_sw compute is only "
            "1557/1592 simulated cycles. Fixed kernel round-trip/wake latency can dominate tiny-model "
            "latency; no on-target Linux timing was measured in this fast toolkit study (static code "
            "evidence only)."
        ),
        evidence=[
            "driver/kernel/core/npu_queue.c:npu_ioctl_wait uses slice=msecs_to_jiffies(10), "
            "mutex_lock(&fe->lock), poll loop, wait_event_interruptible_timeout, progress watchdog",
            "driver/kernel/core/npu_ops.c:npu_bops_wait_irq uses min(timeout_ms,10) ms wait_event slice",
            f"runner plans: dlinear num_steps={dil_c['num_steps']} "
            f"hw_submission_estimate={dil_c['hw_submission_estimate']}; "
            f"dlrm num_steps={dlr_c['num_steps']} hw_submission_estimate={dlr_c['hw_submission_estimate']}",
            f"c_sw simulated compute: dlinear total_cycles={dil_c_sw['total_cycles']} "
            f"(~{dil_c_sw['total_cycles']/100:.1f} us at 100 MHz model scale), "
            f"dlrm total_cycles={dlr_c_sw['total_cycles']} (~{dlr_c_sw['total_cycles']/100:.1f} us)",
            "driver/kernel/core/npu_queue.c:npu_ioctl_submit/submit_batch and npu_ioctl_bo_sync; "
            "backend_npu_dev.c wait_fence_ext uses NPU_IOC_WAIT timeout_ms>=1",
            f"dlrm non-pure-HW plan prevents session async/batch fastpath "
            f"(non_pure_hw_async_sync_fallback={dlr_drv['session_boundary']['non_pure_hw_async_uses_sync_fallback']})",
        ],
        locations=[
            "driver/kernel/core/npu_queue.c:npu_ioctl_wait (~1082-1210), npu_ioctl_submit (~802), "
            "npu_ioctl_submit_batch (~878)",
            "driver/kernel/core/npu_ops.c:npu_bops_wait_irq (~260)",
            "driver/kernel/core/npu_mem.c:npu_ioctl_bo_sync (~533)",
            "driver/backends/backend_npu_dev.c:npu_dev_wait_fence_ext/poll_fence_ext",
        ],
        metrics={
            "dlinear_num_steps": int(dil_c["num_steps"]),
            "dlrm_num_steps": int(dlr_c["num_steps"]),
            "kernel_wait_slice_ms": 10,
            "dlinear_c_sw_cycles": int(dil_c_sw["total_cycles"]),
            "dlrm_c_sw_cycles": int(dlr_c_sw["total_cycles"]),
        },
        recommendation=(
            "For small/short jobs, use direct immediate-wake IRQ wait or short adaptive wait slices "
            "instead of 10 ms slices; avoid mutex/poll re-lock loops where possible; keep a persistent "
            "fence/completion fastpath; and reduce step count (single-submit plan) by fixing hybrid "
            "compaction and const-load lowering. Consider exposing a single sync-run fastpath that "
            "coalesces submit+wait overhead."
        ),
        tags=["kernel-driver", "linux", "wait", "ioctl", "latency", "tiny-model"],
    ))

    # 12) Linux backend npu_dev per-call/BO overhead.
    findings.append(make_finding(
        finding_id="dense-12",
        title="npu_dev Linux backend pays per-BO ioctl/mmap/DMA-sync and per-batch calloc/pack overhead",
        layer="linux_specific_library",
        component="driver/backends_linux",
        stack="linux",
        path_relevance="linux",
        necessity="should_fix",
        criticality="high",
        model="dlinear_mlp",
        family="mlp",
        config="baseline",
        summary=(
            "backend_npu_dev.c creates each BO via NPU_IOC_BO_CREATE + NPU_IOC_BO_MAP + mmap and each "
            "sync via NPU_IOC_BO_SYNC ioctl (PCIe transport additionally runs Vdma H2C/C2H with "
            "reinit_completion + wait_for_completion_timeout per sync; platform transport flushes "
            "cache). runner_run issues 2 BO_SYNCs per dlinear inference and additional arena syncs for "
            "dlrm's hybrid step; session/model create allocates 4 BOs (11,584 B dlinear / 107,136 B "
            "dlrm). submit_graph_ext packs bindings under ctx->lock and ioctls per step; "
            "submit_batch_ext calloc/frees two arrays per call and scans/allocats fence-cache entries; "
            "npu_dev_poll_fence_ext forces timeout_ms=1 (minimum) and linear-scans fence cache. For "
            "tiny dense graphs these fixed userspace/kernel crossings and DMA setup costs can dominate "
            "compute."
        ),
        evidence=[
            f"BO allocs: dlinear 4 calls/11,584 B; dlrm 4 calls/107,136 B "
            f"(weights/arena/epilogue partitions; dlrm weights 73,728 B mostly const-load zero GEMM)",
            f"dlinear driver probe wraps: bo_sync_calls=2 per run (one TO_DEV arena, one FROM_DEV arena); "
            f"dlrm plan has 2 steps and extra hybrid arena flush",
            "backend_npu_dev.c:npu_dev_mem_alloc64 does BO_CREATE + BO_MAP + mmap per BO; "
            "npu_dev_mem_sync64 does NPU_IOC_BO_SYNC ioctl per sync",
            "backend_npu_dev.c/npu_pci.c:npu_pci_xfer_h2c_batch/c2h_batch use reinit_completion + "
            "wait_for_completion_timeout + vdma/dma drain per BO_SYNC",
            "backend_npu_dev.c:submit_batch_ext calloc(num_items*sizeof(submit)) + "
            "calloc(num_items*MAX_BINDINGS*sizeof(binding)) then free per call",
            "backend_npu_dev.c:submit_graph_ext packs bindings under pthread_mutex ctx->lock; "
            "npu_dev_poll_fence_ext sets wait timeout_ms=1 and linear scan of fence cache",
            f"dlrm driver_probe run failed (toolkit); linux host boundary metrics unavailable",
        ],
        locations=[
            "driver/backends/backend_npu_dev.c:npu_dev_mem_alloc64 / npu_dev_mem_sync64 / "
            "npu_dev_submit_graph_ext / npu_dev_submit_batch_ext / npu_dev_poll_fence_ext",
            "driver/kernel/bus/npu_pci.c:npu_pci_xfer_h2c_batch / npu_pci_xfer_c2h_batch",
            "driver/kernel/bus/npu_platform.c:npu_plat_prep_for_device / finish_for_cpu",
            "driver/common/litenpu_runner.c (full arena BO sync/copies)",
        ],
        metrics={
            "bo_alloc_calls": 4,
            "dlinear_bo_bytes": 11584,
            "dlrm_bo_bytes": 107136,
            "dlinear_bo_sync_calls_per_run": 2,
            "submit_batch_heap_allocs_per_call": 2,
            "arena_sync_granularity_bytes": int(dil_c["arena_bytes"]),
        },
        recommendation=(
            "Avoid per-call heap allocation in submit_batch_ext (static small-array/scratch), cache "
            "binding packing/fence-cache lookups, and batch multiple BO_SYNC ranges or use coherent/"
            "NO_SYNC mappings where supported. Sync only IO subranges rather than the full arena; "
            "reduce BO count (single arena slot when not async) and use direct caller BOs to skip "
            "staging. For tiny dense frames, a single persistent command/fence submission would "
            "remove most per-step ioctls."
        ),
        tags=["linux-backend", "linux", "ioctl", "bo-sync", "per-call-overhead"],
    ))

    # 13) Session batch/async fastpath hard gate on pure_hw_single_seg.
    findings.append(make_finding(
        finding_id="dense-13",
        title="Session batch/async fastpaths hard-gate on pure_hw_single_seg; dlrm hybrid layer forces W=1 sync fallback",
        layer="shared_common_library",
        component="driver/common",
        stack="linux",
        path_relevance="linux",
        necessity="should_fix",
        criticality="medium",
        model="dlrm_recommender",
        family="recommender",
        config="baseline",
        summary=(
            "litenpu_runner_is_pure_hw_single_seg() requires zero CPU fallback, num_steps==1, and "
            "steps[0].kind==HW_BAKED_SEG. dlrm has one hybrid step (compact_rows_cpu_postpass), so "
            "session_run_batch and session async paths fall back to sync execution and set batch "
            "window W=1; litenpu_runner_prepare_async returns UNSUPPORTED_OP for non-pure models and "
            "run_batch_bo takes the staged frame loop. dlinear is eligible for run_batch/async "
            "(static fastpath true) but its adapters only call synchronous session_run; baremetal "
            "main uses runner_run_batch_bo directly. Thus dlrm cannot overlap frames or use the batch "
            "window despite tiny per-frame work."
        ),
        evidence=[
            f"dlrm driver_analysis.session_boundary: run_batch_fastpath_eligible="
            f"{dlr_drv['session_boundary']['run_batch_fastpath_eligible']}, "
            f"async_submit_fastpath_eligible={dlr_drv['session_boundary']['async_submit_fastpath_eligible']}, "
            f"non_pure_hw_async_uses_sync_fallback="
            f"{dlr_drv['session_boundary']['non_pure_hw_async_uses_sync_fallback']}, "
            f"generic_batch_window_w1_for_non_pure_hw="
            f"{dlr_drv['session_boundary']['generic_batch_window_w1_for_non_pure_hw']}",
            f"dlinear session_boundary: run_batch_fastpath="
            f"{dil_drv['session_boundary']['run_batch_fastpath_eligible']}, "
            f"async_fastpath={dil_drv['session_boundary']['async_submit_fastpath_eligible']}",
            "source: driver/common/litenpu_session.c:2506/2873/2895/3210 gate fastpaths on "
            "litenpu_runner_is_pure_hw_single_seg; litenpu_runner.c:5119 checks num_steps==1 baked",
            f"dlrm hybrid layer L4 {dlr_l4['name']} hybrid_reasons={dlr_l4['hybrid_reasons']}",
            "baremetal host runner probe: dlrm runner_run 0.160 ms / batch 0.273 ms (host-only mock; "
            "staged batch executes frames serially through 2-step runner_run_multi)",
        ],
        locations=[
            "driver/common/litenpu_session.c:2506, 2873-2895, 3210 (pure_hw gating)",
            "driver/common/litenpu_runner.c:5119 (is_pure_hw_single_seg), 5304 (prepare_async rejection)",
            "driver/common/litenpu_runner.c:5513-5835 (run_batch_bo zero-copy vs staged branches)",
        ],
        metrics={
            "dlrm_batch_fastpath": False,
            "dlrm_async_fastpath": False,
            "dlrm_non_pure_sync_fallback": True,
            "dlrm_generic_batch_w1": True,
            "dlinear_batch_fastpath": True,
            "dlinear_async_fastpath": True,
        },
        recommendation=(
            "Relax pure_hw_single_seg gating so frames can pipeline up to the first hybrid/CPU boundary "
            "(submit HW segment asynchronously, overlap CPU postpass with next frame submit), or move "
            "the tail compaction into hardware (dense-03) so dlrm becomes pure-HW. Also let adapters "
            "use run_batch/async where pure-HW (dense-09)."
        ),
        tags=["driver-common", "session", "batch-fastpath", "async", "hybrid", "linux"],
    ))

    return findings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile-dir", default="build/profiling/dense",
                        help="Directory containing baseline/ and sensitivity/ profile trees.")
    parser.add_argument("--json-out", default="test/profiling/reports/dense_findings.json")
    parser.add_argument("--md-out", default="test/profiling/reports/dense_findings.md")
    args = parser.parse_args(argv)

    root = Path(args.profile_dir)
    profiles: dict[str, dict[str, dict[str, Any]]] = {}
    for model in MODELS:
        profiles[model] = {}
        for config in ("baseline", "sensitivity"):
            profiles[model][config] = _load_profile(root, model, config)

    findings = build_findings(profiles)
    doc = emit_findings(
        findings,
        json_path=args.json_out,
        markdown_path=args.md_out,
        title="Dense / MLP / Recommender Family Findings (`dlinear_mlp`, `dlrm_recommender`)",
    )
    print(f"[dense_findings] validated={doc['count']} -> {args.json_out}, {args.md_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
