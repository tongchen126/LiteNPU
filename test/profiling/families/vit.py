#!/usr/bin/env python3
"""VIT / vision-speech transformer family profiling findings emitter.

Consumes normalized profiles generated under ``build/profiling/vit/{baseline,sensitivity}``
by ``test/profiling/profile_model.py`` and emits validated findings to
``test/profiling/reports/vit_findings.json`` and ``vit_findings.md``.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from test.profiling.findings import emit_findings, make_finding, validate_finding
PROFILE_ROOT = ROOT / "build" / "profiling" / "vit"
REPORT_DIR = Path(__file__).resolve().parents[1] / "reports"

MODELS = ("vit_b16", "convnext_tiny", "whisper_tiny")


def _load_profile(model: str, config: str = "baseline") -> dict:
    path = PROFILE_ROOT / config / model / f"{config}.json"
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _metric(profile: dict, key: str, default=None):
    return (profile.get("findings_ready", {}).get("metrics") or {}).get(key, default)


def build_findings() -> list[dict]:
    base = {m: _load_profile(m, "baseline") for m in MODELS}
    sens = {m: _load_profile(m, "sensitivity") for m in MODELS}

    vit_b = base["vit_b16"]
    cn_b = base["convnext_tiny"]
    wh_b = base["whisper_tiny"]
    vit_s = sens["vit_b16"]
    wh_s = sens["whisper_tiny"]
    cn_s = sens["convnext_tiny"]

    findings: list[dict] = []

    # F01 --------------------------------------------------------------------------------------
    findings.append(make_finding(
        finding_id="VIT-01",
        title="Entry channel-align PAD is forced to CPU fallback on all VIT-family models",
        layer="compiler_rtl_adjacent",
        component="compiler",
        stack="shared",
        path_relevance="shared",
        necessity="must_fix",
        criticality="critical",
        summary=(
            "The compiler-inserted entry_ch_align_pad PAD (in_c 3->16 for vit_b16/convnext_tiny, "
            "1->16 for whisper_tiny) is lowered as a non-HW CPU layer because PAD hardware requires "
            "pad_channels=(0,0). This single L0 CPU layer makes pure_hw_single_seg=false for every "
            "VIT-family model, splitting off CPU fallback from the HW graph and disabling direct-in, "
            "runner/session batch+async fast paths, baremetal-main batch zero-copy, and default "
            "ORT/ExecuTorch disabled-policy delegation."
        ),
        evidence=[
            "vit_b16 L0 entry_ch_align_pad PAD 14x14x3->14x14x16 exec=cpu, reasons=channel_pad_requires_cpu_fallback,entry_channel_align_pad",
            "convnext_tiny L0 entry_ch_align_pad PAD 16x16x3->16x16x16 exec=cpu; whisper_tiny L0 PAD 1x64x1->1x64x16 exec=cpu",
            "pure_hw_single_seg=false for all 3 models (num_steps=6/2/3; cpu_fallback_layers=1 each)",
            "driver_analysis direct_in_static_eligible=false reason='first non-noop layer is cpu (must be pure_hw)' for all 3 models",
            "session_boundary run_batch_fastpath_eligible=false, async_submit_fastpath_eligible=false for all 3 models",
            "ORT/ET disabled policy custom_subgraphs=0; baremetal main zero_copy gate requires pure_hw_single_seg",
            "compiler/lowering.py PAD can_hw requires pc0==0 and pc1==0; entry pad is inserted when in_c % max(dma_bytes,tk,tn) != 0",
        ],
        locations=[
            "compiler/lowering_passes.py:402-500",
            "compiler/lowering.py:1140-1171",
            "driver/common/litenpu_runner.c:2738-2800",
            "driver/common/litenpu_session.c:2506-2510",
            "demo/baremetal/main.c:1136-1141",
        ],
        metrics={
            "vit_b16_cpu_fallback_layers": 1,
            "convnext_tiny_cpu_fallback_layers": 1,
            "whisper_tiny_cpu_fallback_layers": 1,
            "vit_b16_num_steps": 6,
            "convnext_tiny_num_steps": 2,
            "whisper_tiny_num_steps": 3,
            "pure_hw_single_seg": False,
            "vit_b16_input_pad_bytes": 3136,
            "convnext_tiny_input_pad_bytes": 4096,
            "whisper_tiny_input_pad_bytes": 1024,
        },
        recommendation=(
            "Eliminate the CPU entry channel-pad: either (a) extend SPATIAL2D/DMA2D PAD to zero-fill "
            "trailing input channels (or make spatial_im2col read logical in_c with implicit channel "
            "padding), or (b) fuse NCHW->NHWC + channel alignment into the host/device input staging "
            "path and mark it a compiler boundary pass. Verify pure_hw_single_seg=true and direct_in "
            "eligibility on vit_b16/convnext_tiny/whisper_tiny."
        ),
        model="vit_b16,convnext_tiny,whisper_tiny",
        family="VIT",
        config="baseline",
        tags=["boundary", "padding", "pure-hw-single-seg", "fastpath", "shared"],
    ))

    # F02 --------------------------------------------------------------------------------------
    findings.append(make_finding(
        finding_id="VIT-02",
        title="ViT constant materialization lowers cls/pos embeddings to dummy hybrid GEMMs",
        layer="compiler_rtl_adjacent",
        component="compiler",
        stack="shared",
        path_relevance="shared",
        necessity="must_fix",
        criticality="high",
        summary=(
            "materialize_const_tensor() materializes ViT cls_token and pos_embed constants as a GEMM "
            "against the 3-channel primary input with all-zero weights and a constant bias. Because "
            "k=in_c=3 is not tile_k=16 aligned, both layers get IM2COL_NEEDED, trigger a CPU pad_2d "
            "prepass (hybrid), split the HW graph into extra segments, inflate padded ops (pos_embed "
            "819,200 padded vs 9,600 logical, ~85x) and emit 100 tile descriptors for a 1,600-byte "
            "constant copy."
        ),
        evidence=[
            "vit_b16 L5 const_load_4 GEMM 1x1x3->1x1x32 exec=hybrid flags=IM2COL_NEEDED reasons=im2col_cpu_prepass,pad_2d_cpu_prepass",
            "vit_b16 L8 const_load_7 GEMM 1x1x3->1x1x1600 exec=hybrid; logical_ops=9600 padded_ops=819200; estimated tile descriptors=239 total, 100 for L8",
            "vit_b16 padded_ratio=1.9621 vs convnext_tiny=1.0395 and whisper_tiny=1.0207",
            "hybrid_reasons={'im2col_cpu_prepass': 2, 'pad_2d_cpu_prepass': 2}; num_steps=6 with 2 hybrid steps",
            "materialize_const_tensor uses weights_nhwc_i8=zeros, k_anchor=primary input channels, raw_bias_i32=constant values",
            "sensitivity padded_ratio rises to 2.7519 with const_load_7 padded_ops=1,638,400",
        ],
        locations=[
            "compiler/onnx_frontend/context.py:1596-1703",
            "compiler/lowering.py:637-650",
            "compiler/lowering_passes.py:1006-1055",
            "driver/common/litenpu_runner.c:4713-4760",
        ],
        metrics={
            "vit_b16_const_load_layers": 2,
            "vit_b16_hybrid_layers": 2,
            "vit_b16_padded_ratio": 1.9620710900746832,
            "vit_b16_const_load_7_logical_ops": 9600,
            "vit_b16_const_load_7_padded_ops": 819200,
            "vit_b16_const_load_7_tiles": 100,
            "vit_b16_steps": 6,
        },
        recommendation=(
            "Add an input-independent constant-load mechanism: store quantized constant bytes in "
            "package/aux blob and initialize them into arena once at runner/session creation (or copy "
            "with a DMA2D/POINTWISE op), instead of a dummy GEMM + CPU pad_2d prepass. This removes "
            "2 hybrid layers, 2 graph segments/syncs, 100 descriptors and the 85x padded-op metric on "
            "vit_b16."
        ),
        model="vit_b16",
        family="VIT",
        config="baseline",
        tags=["compiler", "constants", "hybrid", "padding", "vit"],
    ))

    # F03 --------------------------------------------------------------------------------------
    findings.append(make_finding(
        finding_id="VIT-03",
        title="Unaligned Whisper output head requires CPU compact_rows post-pass (hybrid layer)",
        layer="compiler_rtl_adjacent",
        component="compiler",
        stack="shared",
        path_relevance="shared",
        necessity="should_fix",
        criticality="high",
        summary=(
            "whisper_tiny head_126 GEMM has out_c=20 padded to tile_n=16 -> n_padded=32, with 96 "
            "rows. runner_layer_needs_compact marks it hybrid: hardware writes 96 rows at stride 32, "
            "then the runner flushes the HW graph, syncs the arena to CPU and scalar-compacts rows "
            "to stride 20 in place. This last-layer hybrid prevents pure_hw_single_seg, direct_out, "
            "async/batch fast paths and adds a CPU/HW sync boundary for a 60% padded head GEMM."
        ),
        evidence=[
            "whisper_tiny L28 head_126 GEMM 1x96x32->1x96x20 exec=hybrid reasons=compact_rows_cpu_postpass",
            "head_126 logical_ops=122880 padded_ops=196608 (1.60x); n_padded=32 vs out_c=20",
            "num_steps=3 (cpu L0, hw_baked L1-27, hybrid L28); hw_submission_estimate=2; direct_out=false reason='last non-noop layer is hybrid_hw (must be pure_hw)'",
            "host driver probe compact_calls=1 per inference, compact_rows_wall ~1.4-1.5us host-only",
            "runner_exec_hybrid_layer calls flush_hw_dirty before litenpu_cpu_compact_rows_inplace and leaves cpu_dirty=true",
        ],
        locations=[
            "compiler/lowering_passes.py:1275-1295",
            "driver/common/litenpu_runner.c:634-675",
            "driver/common/litenpu_runner.c:4713-4895",
            "driver/common/litenpu_runtime.c:2242-2277",
        ],
        metrics={
            "whisper_tiny_hybrid_layers": 1,
            "whisper_tiny_steps": 3,
            "whisper_tiny_head_logical_ops": 122880,
            "whisper_tiny_head_padded_ops": 196608,
            "whisper_tiny_head_n_padded": 32,
            "whisper_tiny_head_out_c": 20,
        },
        recommendation=(
            "Avoid the CPU compact pass by emitting the last layer with a 2D/strided output stride "
            "(n_padded=32) and letting output copy/session unpack compact rows (or support strided "
            "output layout directly in runner output copy / hardware output compaction). Add a "
            "compiler test asserting last-layer unaligned N does not force RUNNER_LAYER_HYBRID_HW."
        ),
        model="whisper_tiny",
        family="VIT",
        config="baseline",
        tags=["compiler", "hybrid", "output-layout", "whisper"],
    ))

    # F04 --------------------------------------------------------------------------------------
    findings.append(make_finding(
        finding_id="VIT-04",
        title="Sensitivity 32B DMA geometry forces SWAP_MID TRANSPOSE_2D head transposes to CPU",
        layer="compiler_rtl_adjacent",
        component="compiler",
        stack="shared",
        path_relevance="shared",
        necessity="should_fix",
        criticality="medium",
        summary=(
            "Under the sensitivity config (tile_m=16, tile_n=tile_k=32, DMA=256-bit/32B), "
            "_transpose_can_hw rejects SWAP_MID head transposes with in_c=16 because row_b="
            "align_up(16,32)=32 while s1_str=16 (16 % 32 != 0). vit_b16 and whisper_tiny each drop "
            "4 transpose layers (Q/K/V/context) to CPU, increasing CPU fallbacks 1->5 and HW segments/"
            "steps sharply. ConvNeXt has no transposes and is unaffected."
        ),
        evidence=[
            "vit_b16 sensitivity cpu_fallback_reasons={'channel_pad_requires_cpu_fallback':1,'entry_channel_align_pad':1,'hw_constraints_not_met:TRANSPOSE_2D':4}",
            "vit_b16 sensitivity steps 6->12, hw_segments 3->5, cpu fallbacks 1->5, padded_ratio 1.962->2.752",
            "whisper_tiny sensitivity steps 3->9, hw_segments 1->3, cpu fallbacks 1->5, padded_ratio 1.021->1.555",
            "convnext_tiny sensitivity stays cpu=1/steps=2 with no transpose fallbacks",
            "litenpu_runner.c SWAP_MID path emits row_bytes=align_up(in_c,dma_bytes)=32 with head rows 16B",
            "_transpose_can_hw SWAP_MID: row_b=align_up(in_c,dma_bytes); rejects s1_str % dma_bytes != 0 or s1_str < row_b",
        ],
        locations=[
            "compiler/lowering_passes.py:1106-1155",
            "compiler/lowering.py:1411-1460",
            "driver/common/litenpu_runner.c:2251-2320",
            "compiler/onnx_frontend/ops_transformer.py:1038-1160",
        ],
        metrics={
            "vit_b16_sensitivity_cpu_fallback_layers": 5,
            "vit_b16_sensitivity_num_steps": 12,
            "vit_b16_sensitivity_transpose_cpu_layers": 4,
            "whisper_tiny_sensitivity_cpu_fallback_layers": 5,
            "whisper_tiny_sensitivity_num_steps": 9,
            "whisper_tiny_sensitivity_transpose_cpu_layers": 4,
            "convnext_tiny_sensitivity_cpu_fallback_layers": 1,
        },
        recommendation=(
            "Support sub-DMA-beat SWAP_MID transpose for head_dim=16 under 32B/64B DMA (e.g., "
            "byte-enable/masked DMA beats or pack 2 head slices per 32B beat), or preserve a 16B "
            "transpose datapath/descriptor when in_c < dma_bytes. Add geometry coverage for "
            "tile_n/dma_bytes > head_dim."
        ),
        model="vit_b16,whisper_tiny",
        family="VIT",
        config="sensitivity",
        tags=["sensitivity", "transpose", "dma-alignment", "cpu-fallback"],
    ))

    # F05 --------------------------------------------------------------------------------------
    findings.append(make_finding(
        finding_id="VIT-05",
        title="Arena and bounds checks allocate m_padded*n_padded bytes for single-row GEMM outputs",
        layer="compiler_rtl_adjacent",
        component="compiler",
        stack="shared",
        path_relevance="shared",
        necessity="should_fix",
        criticality="high",
        summary=(
            "The static arena planner sizes non-strided GEMM/CONV output roots to "
            "max(logical_out_bytes, m_padded*n_padded), even when m_rows=1 and only one row is "
            "written. On vit_b16 the 1,600-byte pos_embedding constant root is allocated 25,600 B "
            "(16x) and the 10-byte output head root 256 B; the pos constant consumes ~81% of the "
            "31,680 B arena. runner_validate_layer_bounds repeats the same m_padded*n_padded bound. "
            "This scales linearly with d_model/seq_len*16 for real ViT models."
        ),
        evidence=[
            "vit_b16 arena_bytes=31680; arena_plan pos_21_cdq__const_8 size=25600 for logical 1,600 B (1x1600 tensor)",
            "vit_b16 head_120_129_q arena slot size=256 B for byte_size=10 output",
            "compiler/lowering_passes.py:_plan_static_arena req_out=align_up(max(logical_out_bytes,m_pad*n_pad),64) for GEMM/CONV",
            "driver/common/litenpu_runner.c runner_validate_layer_bounds hw_out_bytes uses m_padded*n_padded",
            "padding metrics also count m_pad=16 for M=1 const_load_7 (padded_ops 819200 vs logical 9600)",
        ],
        locations=[
            "compiler/lowering_passes.py:1710-1718",
            "driver/common/litenpu_runner.c:3150-3225",
        ],
        metrics={
            "vit_b16_arena_bytes": 31680,
            "vit_b16_pos_const_root_bytes": 25600,
            "vit_b16_pos_const_logical_bytes": 1600,
            "vit_b16_pos_const_arena_pct": 80.81,
            "convnext_tiny_arena_bytes": 4864,
            "whisper_tiny_arena_bytes": 53312,
        },
        recommendation=(
            "Compute output span from the rows actually written by the hardware schedule: use "
            "m_rows (or m_eff) and n_padded/out_c with the true stride, not m_padded*n_padded when "
            "m_rows < tm (and mirror the same formula in runner bounds validation). Also report "
            "logical/padded ops using the effective tile rows to avoid 16x padding-ratio artifacts."
        ),
        model="vit_b16",
        family="VIT",
        config="baseline",
        tags=["compiler", "arena", "padding", "memory"],
    ))

    # F06 --------------------------------------------------------------------------------------
    findings.append(make_finding(
        finding_id="VIT-06",
        title="Bare-metal static profile aliases baked graph descriptors with hybrid/stream descriptors",
        layer="shared_common_library",
        component="driver/common",
        stack="baremetal",
        path_relevance="baremetal_main",
        necessity="must_fix",
        criticality="critical",
        summary=(
            "With LITENPU_PROFILE_BAREMETAL=1 and default enable_hw_baking=true (runner default; "
            "demo/baremetal/main.c does not override), baked pure-HW segments are emitted into "
            "g_static_runner_descs via runner->desc_buf, while runtime hybrid/stream emission also "
            "calls litenpu_cmd_builder_init_stream(..., runner->desc_buf, runner->desc_cap, ...) "
            "starting at offset 0. Hybrid layers overwrite baked descriptors still needed by later "
            "steps: vit_b16 L5 writes 2 descs over graph0, L8 writes ~100 descs over graph2 "
            "(offset 12..137) before step 5 executes it; whisper_tiny L28 overwrites graph0 descs "
            "and corrupts repeated batch-bridge runs. The host mock probe disables baking, so 0-ULP "
            "probe results do not cover this path."
        ),
        evidence=[
            "baremetal_analysis.model_baremetal.baked_graph_descriptor_aliasing_risk_active=true for vit_b16 and whisper_tiny; false for convnext_tiny (no hybrid layers)",
            "host_runner_probe.enable_hw_baking=false + note: static profile shares g_static_runner_descs between baked graphs and hybrid streaming",
            "runner_cfg_init_default sets enable_hw_baking=true; main.c runner cfg sets only fallback_policy and preferred_core",
            "litenpu_runner.c lines 4376-4411: static build uses g_static_runner_descs when baking enabled, else static_stream_descs",
            "litenpu_runner.c lines 4713-4760 and 4834-4839: hybrid/stream builders use runner->desc_buf with cap",
            "vit_b16 hybrid descriptor counts: L5=2 descs, L8=100 descs; whisper_tiny L28=12 descs",
        ],
        locations=[
            "driver/common/litenpu_runner.c:4375-4412",
            "driver/common/litenpu_runner.c:4454-4540",
            "driver/common/litenpu_runner.c:4713-4880",
            "driver/common/litenpu_runner.c:743-753",
            "demo/baremetal/main.c:785-790",
        ],
        metrics={
            "vit_b16_hybrid_layers": 2,
            "vit_b16_hybrid_descs": 102,
            "whisper_tiny_hybrid_layers": 1,
            "whisper_tiny_hybrid_descs": 12,
            "convnext_tiny_hybrid_layers": 0,
            "enable_hw_baking_default": True,
        },
        recommendation=(
            "Reserve a distinct static descriptor scratch buffer for hybrid/stream emission (never "
            "reuse the region holding baked graphs), or disable baking automatically whenever "
            "hybrid layers exist in static-profile builds. Add a real-baremetal/host-static test "
            "with enable_hw_baking=true and repeated runs on a hybrid model (vit_b16/whisper_tiny) "
            "to catch descriptor corruption."
        ),
        model="vit_b16,whisper_tiny",
        family="VIT",
        config="baseline",
        tags=["baremetal", "current-baremetal-main", "descriptor-buffer", "correctness", "hybrid"],
    ))

    # F07 --------------------------------------------------------------------------------------
    findings.append(make_finding(
        finding_id="VIT-07",
        title="Batch/async/zero-copy fast paths reject all non-pure-HW VIT-family plans",
        layer="shared_common_library",
        component="driver/common",
        stack="shared",
        path_relevance="shared",
        necessity="should_fix",
        criticality="high",
        summary=(
            "litenpu_runner_is_pure_hw_single_seg() requires zero CPU fallbacks and exactly one "
            "HW_BAKED_SEG step. All three VIT models fail (entry pad and/or hybrid layers), so "
            "litenpu_runner_prepare_async returns UNSUPPORTED, session.run_batch forces W=1 and "
            "runs each sample synchronously, and baremetal-main phase3 disables zero_copy and "
            "executes run_batch_bo's serial per-frame fallback (one runner_run_multi per frame "
            "with staging copies). The 2 arena slots allocated at runner create cannot be used for "
            "pipelining on these models."
        ),
        evidence=[
            "pure_hw_single_seg=false for vit_b16 (6 steps), convnext_tiny (2), whisper_tiny (3)",
            "driver_analysis.session_boundary run_batch_fastpath_eligible=false, async_submit_fastpath_eligible=false, non_pure_hw_async_uses_sync_fallback=true",
            "litenpu_runner_prepare_async returns LITENPU_ERR_UNSUPPORTED_OP if !pure_hw_single_seg",
            "litenpu_session_run_batch sets W=1 when !pure_hw_single_seg; sess_run_async_locked marks is_sync_fallback and runs sess_run_locked synchronously",
            "demo/baremetal/main.c zero_copy_coherent gate requires litenpu_runner_is_pure_hw_single_seg",
            "runner_run_batch_bo else branch loops batch_size frames calling litenpu_runner_run_multi serially",
            "host mock runner probe batch wall ~1.92x single-run wall (vit 2.548/1.332 ms, whisper 4.373/2.206 ms, host timing only)",
        ],
        locations=[
            "driver/common/litenpu_runner.c:5119-5126",
            "driver/common/litenpu_runner.c:5296-5306",
            "driver/common/litenpu_runner.c:5513-5835",
            "driver/common/litenpu_session.c:2873-2960",
            "driver/common/litenpu_session.c:2506-2512",
            "demo/baremetal/main.c:1136-1141",
        ],
        metrics={
            "vit_b16_num_steps": 6,
            "convnext_tiny_num_steps": 2,
            "whisper_tiny_num_steps": 3,
            "vit_b16_arena_slots_allocated": 2,
            "convnext_tiny_arena_slots_allocated": 2,
            "whisper_tiny_arena_slots_allocated": 2,
        },
        recommendation=(
            "Either make VIT-family plans pure-HW single-segment (fix entry pad + constants + "
            "compact rows), and/or extend batching/zero-copy to multi-step plans with separate "
            "per-slot descriptor/arena state so CPU/hybrid boundaries do not serialize the whole "
            "batch. Do not allocate double arena slots when async fast path is not eligible."
        ),
        model="vit_b16,convnext_tiny,whisper_tiny",
        family="VIT",
        config="baseline",
        tags=["shared", "fastpath", "batching", "async", "zero-copy"],
    ))

    # F08 --------------------------------------------------------------------------------------
    findings.append(make_finding(
        finding_id="VIT-08",
        title="Runner flushes the entire arena BO at every CPU/hybrid boundary and output copy",
        layer="shared_common_library",
        component="driver/common",
        stack="shared",
        path_relevance="shared",
        necessity="should_fix",
        criticality="medium",
        summary=(
            "runner_flush_arena_cpu_dirty()/hw_dirty() call litenpu_bo_sync(dev, arena_bo, DIR) on "
            "the whole arena instead of litenpu_bo_sync_range() for the dirty interval already "
            "tracked by the runtime. Host mock driver probe wraps show 6 full BO syncs per vit_b16 "
            "inference (baseline) and 10 under sensitivity (4 extra CPU transposes), 2 for "
            "convnext_tiny, 2 for whisper_tiny. On Linux each full sync is a whole-BO cache-maintenance "
            "ioctl; on baremetal it triggers full D-cache (+L2) flush."
        ),
        evidence=[
            "driver_probe wraps bo_sync_calls=6 per vit_b16 baseline run, 10 per sensitivity run; 2 per convnext_tiny and 2 per whisper_tiny run",
            "litenpu_runner.c runner_flush_arena_cpu_dirty/hw_dirty sync runner->arena_bo with LITENPU_SYNC_TO_DEV/FROM_DEV full size",
            "litenpu_bo.c exposes litenpu_bo_sync_range(dev, bo, offset, size, dir); runner does not call it",
            "vit_b16 arena 31,680 B, whisper 53,312 B, convnext 4,864 B; every sync covers full BO (plus onchip fallback BO if present)",
            "host probe bo_sync wall is small on mock (0.45us vit warm) but excludes target cache/ioctl cost",
        ],
        locations=[
            "driver/common/litenpu_runner.c:2416-2478",
            "driver/common/litenpu_bo.c:1346-1411",
        ],
        metrics={
            "vit_b16_bo_sync_calls_per_run_baseline": 6,
            "vit_b16_bo_sync_calls_per_run_sensitivity": 10,
            "convnext_tiny_bo_sync_calls_per_run": 2,
            "whisper_tiny_bo_sync_calls_per_run": 2,
            "vit_b16_arena_bytes": 31680,
            "whisper_tiny_arena_bytes": 53312,
        },
        recommendation=(
            "Track dirty byte ranges per runner step and use litenpu_bo_sync_range() with the "
            "actual CPU/HW dirty bounds; coalesce adjacent syncs when steps alternate. This reduces "
            "Linux BO_SYNC ioctl payload and baremetal cache maintenance work (backend still needs "
            "range-aware cache maintenance)."
        ),
        model="vit_b16,convnext_tiny,whisper_tiny",
        family="VIT",
        config="baseline",
        tags=["shared", "bo-sync", "cache-sync", "dirty-range"],
    ))

    # F09 --------------------------------------------------------------------------------------
    findings.append(make_finding(
        finding_id="VIT-09",
        title="Bare-metal sync performs full D-cache and L2 flush on every boundary",
        layer="baremetal_specific_code",
        component="driver/backends_baremetal",
        stack="baremetal",
        path_relevance="baremetal_main",
        necessity="should_fix",
        criticality="high",
        summary=(
            "backend_baremetal.c's bm_mem_sync64() ignores device/host address and length and calls "
            "flush_cpu_dcache() and flush_l2_cache() (when CONFIG_L2_SIZE>0) on every TO_DEV/"
            "FROM_DEV sync. The shared runner issues full-arena syncs at every CPU/hybrid boundary "
            "and output copy; host runner probe reports 6/2/2 syncs per run, and baremetal-main "
            "phase3 batch bridge adds BO syncs per frame while looping serially. Host mock probe/"
            "static audit does not model MMIO or cache-flush latency, so this cost is invisible in "
            "the profiling numbers except as the active blocker."
        ),
        evidence=[
            "baremetal_analysis.blockers baremetal_main_litex_dual_cache_flush_cost active=true for all 3 VIT models",
            "backend_baremetal.c bm_mem_sync64 calls flush_cpu_dcache() and (if CONFIG_L2_SIZE>0) flush_l2_cache() regardless of size",
            "vit_b16 has 6 steps/2 hybrid layers -> 6 bo_sync calls per baseline run (10 sensitivity), each followed by a full cache flush",
            "whisper_tiny has 1 hybrid layer and 2 bo_sync calls; convnext_tiny 2 loads + entry CPU pad",
            "demo/baremetal/main.c phase3 calls litenpu_bo_sync on in/out BOs per active slot/frame",
            "host mock probe explicitly replaces backend_baremetal.c, so cache/MMIO cost is not measured",
        ],
        locations=[
            "driver/backends/backend_baremetal.c:425-456",
            "driver/backends/backend_baremetal.c:615-693",
            "driver/common/litenpu_runner.c:2416-2478",
            "demo/baremetal/main.c:1288-1347",
        ],
        metrics={
            "vit_b16_steps": 6,
            "vit_b16_hybrid_layers": 2,
            "vit_b16_bo_sync_calls_baseline": 6,
            "vit_b16_bo_sync_calls_sensitivity": 10,
            "whisper_tiny_hybrid_layers": 1,
            "convnext_tiny_hybrid_layers": 0,
        },
        recommendation=(
            "Reduce cache flushes structurally: eliminate CPU/hybrid boundaries (VIT-01/02/03), use "
            "dirty range tracking (VIT-08), and on single-core/baremetal skip CPU-flush when data "
            "is already coherent or use range/cache-line maintenance. If L2 exists, measure actual "
            "flush cost on the VexRiscv SoC and consider cache-coherent/streaming IO mode."
        ),
        model="vit_b16,convnext_tiny,whisper_tiny",
        family="VIT",
        config="baseline",
        tags=["baremetal", "current-baremetal-main", "cache-flush", "backend"],
    ))

    # F10 --------------------------------------------------------------------------------------
    findings.append(make_finding(
        finding_id="VIT-10",
        title="Direct-output eligibility false-negative from logical arena reuse and exact-byte check",
        layer="shared_common_library",
        component="driver/common",
        stack="shared",
        path_relevance="shared",
        necessity="should_fix",
        criticality="medium",
        summary=(
            "runner_compute_direct_out_eligible() rejects a last layer if ANY earlier non-NOOP layer "
            "writes the same output arena offset, without considering static arena liveness reuse. "
            "On convnext_tiny the 10-byte output root reuses offset 512 previously used by ln1_20 "
            "and ln2_50 after their lifetimes end, so direct_out is rejected with reason 'earlier "
            "layer L5 also writes output arena offset'. Additionally direct_out requires "
            "n_padded==out_c and exact bytes, so unaligned heads (vit out_c=10/n_pad=16, whisper "
            "out_c=20/n_pad=32) can never direct-out."
        ),
        evidence=[
            "convnext_tiny direct_io_eligibility.direct_out_static_eligible=false reason='earlier layer L5 also writes output arena offset'",
            "convnext_tiny arena_plan: ln1_20_23_q offset=512 steps 6..7, head_57_66_q offset=512 steps 13..14 (disjoint lifetimes)",
            "vit_b16 direct_out=false reason='GEMM/CONV direct-out requires n_padded==out_c and exact output bytes' (out_c=10, n_padded=16)",
            "whisper_tiny direct_out=false reason='last non-noop layer is hybrid_hw (must be pure_hw)' (out_c=20, n_padded=32)",
            "same conservative earlier-offset loop exists in software/src/litenpu_runtime.c runtime direct-out path",
        ],
        locations=[
            "driver/common/litenpu_runner.c:2802-2850",
            "compiler/lowering_passes.py:1810-1910",
            "software/src/litenpu_runtime.c:2880-2950",
        ],
        metrics={
            "convnext_tiny_direct_out_eligible": False,
            "vit_b16_direct_out_eligible": False,
            "whisper_tiny_direct_out_eligible": False,
            "convnext_tiny_shared_output_offset": 512,
        },
        recommendation=(
            "Use arena-liveness intervals (or the per-layer output offset plus first/last step) in "
            "direct-out validation instead of rejecting any historical offset match. For one-row "
            "unaligned heads, allow a masked/prefix direct-out copy (or strided output copy) when "
            "the caller/BO size matches byte_size."
        ),
        model="convnext_tiny,vit_b16,whisper_tiny",
        family="VIT",
        config="baseline",
        tags=["shared", "direct-io", "zero-copy", "arena-liveness", "false-negative"],
    ))

    # F11 --------------------------------------------------------------------------------------
    findings.append(make_finding(
        finding_id="VIT-11",
        title="Session host-boundary path performs 4-5 copy passes with scalar layout/quant loops",
        layer="shared_common_library",
        component="driver/common",
        stack="linux",
        path_relevance="shared",
        necessity="should_fix",
        criticality="medium",
        summary=(
            "Adapter LOGICAL host views always take the session staging path: for vit_b16/convnext_tiny "
            "the NCHW input is packed with scalar 4-nested loops into an FP32 temp, quantized to "
            "int8 staging, copied into runner arena, output copied arena->staging and dequantized; "
            "whisper skips layout transpose but still does quant/staging/dequant (4 passes). Static "
            "estimates are 5 passes/3,578 B (vit), 5/4,658 B (convnext), 4/9,728 B (whisper). "
            "On these proxies host mock boundary timings are small (quant 4-9us, residual 3.2us, "
            "whisper dequant 1.7us), but scalar loops and redundant copies scale linearly with real "
            "input/output tensor sizes."
        ),
        evidence=[
            "adapter boundary_io: vit layout_transpose input=1 (588 elems), FP32 quant/dequant=1/1, estimated_copy_pass_count=5, bytes=3578",
            "convnext layout input=1 (768 elems), copy passes=5, bytes=4658; whisper layout=0, copy passes=4, bytes=9728",
            "litenpu_session.c sess_pack_layout_to_nhwc/unpack scalar nested n,h,w,c loops and sess_pack_strided double copy",
            "host driver probe vit warm: session_run 450.8us, runner 442.8us, quant 4.318us, dequant 0.07us, other boundary 3.185us, bo_sync 0.451us (host timing only, mock tile emulation dominates)",
            "litenpu_session.c prepares staging buffer and does not pass a BO; runner copies staging->arena and arena->output staging",
            "host probe summary hints: boundary overhead 1.68% vit, 3.50% convnext, 0.083% whisper of session_run wall",
        ],
        locations=[
            "driver/common/litenpu_session.c:1197-1235",
            "driver/common/litenpu_session.c:1786-1915",
            "driver/common/litenpu_session.c:2009-2143",
            "driver/common/litenpu_session.c:2238-2295",
            "driver/common/litenpu_runner.c:4960-5105",
        ],
        metrics={
            "vit_b16_copy_passes": 5,
            "vit_b16_copy_bytes": 3578,
            "vit_b16_layout_input_elems": 588,
            "convnext_tiny_copy_passes": 5,
            "convnext_tiny_copy_bytes": 4658,
            "convnext_tiny_layout_input_elems": 768,
            "whisper_tiny_copy_passes": 4,
            "whisper_tiny_copy_bytes": 9728,
        },
        recommendation=(
            "Fuse NHWC layout transpose with FP32->INT8 quantization using blocked/tiled loops; "
            "avoid extra staging->arena copy by importing a 64B-aligned BO or allowing runner "
            "direct-in/out with a layout descriptor; dequantize directly into contiguous user FP32 "
            "output. Measure on target VexRiscv/ARM with realistic shapes (224x224 RGB / mel spectrogram)."
        ),
        model="vit_b16,convnext_tiny,whisper_tiny",
        family="VIT",
        config="baseline",
        tags=["shared", "session", "staging", "layout", "boundary"],
    ))

    # F12 --------------------------------------------------------------------------------------
    findings.append(make_finding(
        finding_id="VIT-12",
        title="ORT default disabled policy delegates zero subgraphs for all VIT-family models",
        layer="runtime_adapter_code",
        component="onnxruntime",
        stack="linux",
        path_relevance="linux",
        necessity="must_fix",
        criticality="high",
        summary=(
            "partition_onnx_for_litenpu(fallback_policy='disabled') rejects every extracted cluster "
            "because the compiled package contains the non-HW_ACCELERATED entry_ch_align_pad CPU "
            "layer, and _BOUNDARY_PASS_OPS does not include PAD. Under the default disabled policy "
            "(ORT custom op default and run_ort_litenpu.py --mixed/--model default), all 89/42/93 "
            "ONNX nodes remain on CPU; only auto_cpu yields 1 custom subgraph (77/36/81 nodes)."
        ),
        evidence=[
            "adapter partitioners disabled: vit custom_subgraphs=0 delegated_nodes=0 remaining_cpu=89; convnext 0/0/42; whisper 0/0/93",
            "adapter partitioners auto_cpu: vit 1 subgraph/77 delegated; convnext 1/36; whisper 1/81; remaining_cpu_nodes=0",
            "compiler_policy_cross_check lists L0 entry_ch_align_pad as compiler_non_boundary_cpu_layer and disabled_policy_blocked_by_compiler_cpu_layers=true",
            "ep_partitioner.py rejects compiled subgraph if any non-HW layer op_type not in _BOUNDARY_PASS_OPS (NOP/FLATTEN_RESHAPE/QUANTIZE_INPUT/DEQUANTIZE_OUTPUT)",
            "litenpu_ort_custom_op.c default policy = LITENPU_FALLBACK_DISABLED; run_ort_litenpu.py default disabled for --mixed/--model",
            "ORT adapter passes LITENPU_IO_LAYOUT_LOGICAL views, takes pthread mutex per compute and calls single-sample litenpu_session_run",
        ],
        locations=[
            "adapters/onnxruntime/ep_partitioner.py:330-370",
            "adapters/onnxruntime/ep_partitioner.py:390-410",
            "adapters/onnxruntime/litenpu_ort_custom_op.c:238-252",
            "adapters/onnxruntime/litenpu_ort_custom_op.c:506-510",
            "adapters/onnxruntime/litenpu_ort_custom_op.c:716-720",
            "adapters/onnxruntime/run_ort_litenpu.py:470-505",
        ],
        metrics={
            "vit_b16_ort_disabled_subgraphs": 0,
            "vit_b16_ort_disabled_remaining_cpu_nodes": 89,
            "vit_b16_ort_auto_cpu_subgraphs": 1,
            "vit_b16_ort_auto_cpu_delegated_nodes": 77,
            "convnext_tiny_ort_disabled_subgraphs": 0,
            "whisper_tiny_ort_disabled_subgraphs": 0,
        },
        recommendation=(
            "Fix the compiler entry pad (VIT-01) and/or recognize compiler-inserted channel PAD as "
            "an accepted boundary pass / allow CPU fallback layers inside a delegated subgraph. "
            "Consider defaulting adapters to auto_cpu when compiler boundary layers exist, and add "
            "IOBinding/BO zero-copy path for LOGICAL views."
        ),
        model="vit_b16,convnext_tiny,whisper_tiny",
        family="VIT",
        config="baseline",
        tags=["adapter", "onnxruntime", "partitioner", "disabled-policy", "delegation"],
    ))

    # F13 --------------------------------------------------------------------------------------
    findings.append(make_finding(
        finding_id="VIT-13",
        title="ExecuTorch adapter defaults to disabled, rejects all subgraphs, and allocates per execute",
        layer="runtime_adapter_code",
        component="executorch",
        stack="linux",
        path_relevance="linux",
        necessity="should_fix",
        criticality="high",
        summary=(
            "ExecuTorch AOT disabled policy raises/ rejects compiled subgraphs containing non-HW "
            "layers (entry pad), and the ET runtime backend defaults cfg.fallback_policy=DISABLED, "
            "so the host-side ET/ORT-node proxy yields zero delegated subgraphs under disabled for "
            "all three models. At runtime the ET backend also takes a mutex, constructs two "
            "std::vector<litenpu_tensor_view_t> heap allocations on every execute, and passes "
            "LITENPU_IO_LAYOUT_LOGICAL views (same boundary staging). Real torch/executorch SDKs are "
            "unavailable, so ET execution itself could not be measured."
        ),
        evidence=[
            "adapter partitioners disabled custom_subgraphs=0 for vit_b16/convnext_tiny/whisper_tiny; auto_cpu yields 1 subgraph each",
            "compiler_policy_cross_check disabled_policy_blocked_by_compiler_cpu_layers=true",
            "aot_partitioner.py compile_subgraph_to_delegate_blob rejects non-HW layers when fallback_policy='disabled'",
            "litenpu_et_backend.cpp init defaults cfg.fallback_policy=LITENPU_FALLBACK_DISABLED",
            "litenpu_et_backend.cpp execute locks MutexGuard and allocates std::vector c_ins/c_outs per call",
            "LiteNPUBackend::execute passes LITENPU_IO_LAYOUT_LOGICAL views (line 462)",
            "toolkit reports torch_available=false, executorch_available=false for all 3 models",
        ],
        locations=[
            "adapters/executorch/aot_partitioner.py:197-209",
            "adapters/executorch/litenpu_et_backend.cpp:161-163",
            "adapters/executorch/litenpu_et_backend.cpp:250-278",
            "adapters/executorch/litenpu_et_backend.cpp:462",
        ],
        metrics={
            "et_disabled_subgraphs_all_models": 0,
            "et_auto_cpu_subgraphs_all_models": 1,
            "et_default_fallback_policy": "disabled",
            "vit_b16_et_proxy_delegated_nodes": 77,
            "convnext_tiny_et_proxy_delegated_nodes": 36,
            "whisper_tiny_et_proxy_delegated_nodes": 81,
        },
        recommendation=(
            "Apply the same boundary-PAD/entry-pad fix as ORT and align the ET default policy with "
            "a workable fallback mode. Replace per-execute std::vector allocations with thread-local "
            "or handle-owned scratch arrays, and avoid holding the handle mutex across the whole "
            "synchronous session call if concurrent execution is expected."
        ),
        model="vit_b16,convnext_tiny,whisper_tiny",
        family="VIT",
        config="baseline",
        tags=["adapter", "executorch", "partitioner", "allocation", "disabled-policy"],
    ))

    # F14 --------------------------------------------------------------------------------------
    findings.append(make_finding(
        finding_id="VIT-14",
        title="Linux kernel path pays per-step submit/wait/BO-sync ioctls and cannot use group batching",
        layer="kernel_driver",
        component="driver/kernel",
        stack="linux",
        path_relevance="linux",
        necessity="should_fix",
        criticality="medium",
        summary=(
            "Because all VIT models are non-pure-HW multi-step plans, the Linux path uses "
            "litenpu_submit_graph_ext + NPU_IOC_SUBMIT/NPU_IOC_WAIT per HW segment/hybrid stream "
            "and full-BO NPU_IOC_BO_SYNC at CPU/hybrid boundaries, while the kernel group-batch "
            "path (NPU_IOC_SUBMIT_BATCH / submit_batch_ext) is never used by session.run_batch "
            "(W=1 sync fallback). vit_b16 has 5 HW submissions/6 steps/6 BO syncs per inference vs "
            "convnext_tiny 1/2/2 and whisper_tiny 2/3/2. Kernel wait_event wakes on IRQ quickly, "
            "so this is per-ioctl/fence-management overhead, not a fixed 10ms sleep."
        ),
        evidence=[
            "vit_b16 runner_plan: num_steps=6, hw_segments=3, hybrid_steps=2, hw_submission_estimate=5; driver probe bo_sync_calls=6",
            "convnext_tiny: steps=2, hw_segments=1, submissions=1, bo_sync_calls=2",
            "whisper_tiny: steps=3, hw_segments=1, hybrid_steps=1, submissions=2, bo_sync_calls=2",
            "session_run_batch fastpath requires pure_hw_single_seg -> W=1 sync fallback, so NPU_IOC_SUBMIT_BATCH is unused",
            "kernel npu_dev_wait_fence_ext issues NPU_IOC_WAIT per fence; npu_ioctl_wait does fence lookup/poll mutex/idr unregister + CPU cache sync once",
            "npu_dev_mem_sync64 issues NPU_IOC_BO_SYNC ioctl for each runner full-arena sync",
            "kernel batch ioctl exists (NPU_IOC_SUBMIT_BATCH) but device adapter submit_batch_ext is only reached from pure-HW batch path",
        ],
        locations=[
            "driver/kernel/core/npu_queue.c:802-877",
            "driver/kernel/core/npu_queue.c:878-1010",
            "driver/kernel/core/npu_queue.c:1122-1225",
            "driver/kernel/core/npu_ops.c:256-292",
            "driver/backends/backend_npu_dev.c:1257-1305",
            "driver/common/litenpu_session.c:2873-2960",
        ],
        metrics={
            "vit_b16_hw_submissions_estimate": 5,
            "vit_b16_num_steps": 6,
            "vit_b16_bo_sync_calls": 6,
            "convnext_tiny_hw_submissions_estimate": 1,
            "convnext_tiny_num_steps": 2,
            "whisper_tiny_hw_submissions_estimate": 2,
            "whisper_tiny_num_steps": 3,
        },
        recommendation=(
            "Reduce step/submission count via compiler boundary elimination and allow kernel group "
            "batched submission or async multi-step queues for non-pure-HW plans. Batch/coalesce "
            "BO_SYNC ioctls with dirty ranges (shared with VIT-08), and avoid per-step ioctl round "
            "trips where a single graph submission can include multiple segments."
        ),
        model="vit_b16,convnext_tiny,whisper_tiny",
        family="VIT",
        config="baseline",
        tags=["kernel", "linux", "ioctl", "fence", "bo-sync"],
    ))

    # F15 --------------------------------------------------------------------------------------
    findings.append(make_finding(
        finding_id="VIT-15",
        title="Linux npu-dev backend serializes BO sync/binding packing and heap-allocates batches",
        layer="linux_specific_library",
        component="driver/backends_linux",
        stack="linux",
        path_relevance="linux",
        necessity="should_fix",
        criticality="medium",
        summary=(
            "backend_npu_dev.c performs a whole-BO NPU_IOC_BO_SYNC per litenpu_bo_sync (called 6x "
            "for vit_b16, 2x convnext/whisper baseline, 10x vit sensitivity), packs bindings under "
            "a pthread mutex for every submit, and calloc/free's per-batch submit arrays in "
            "npu_dev_submit_batch_ext. For these small VIT proxies the BO/arena sizes are modest "
            "(4.8-53 KiB) but the ioctl/mutex/allocation count is proportional to steps/hybrid "
            "boundaries, and the batch heap path is unused today because of the shared fastpath gate."
        ),
        evidence=[
            "backend_npu_dev.c npu_dev_mem_sync64 builds npu_ioc_bo_sync and issues ioctl(NPU_IOC_BO_SYNC) on every call",
            "npu_dev_pack_bindings takes ctx->lock for each submit/batch item",
            "npu_dev_submit_batch_ext calloc/free's subs and all_binds on every call",
            "runner/driver probe bo_sync_calls per run: vit 6 baseline / 10 sensitivity; convnext 2; whisper 2",
            "vit_b16 arena 31,680 B; whisper_tiny 53,312 B; convnext 4,864 B",
        ],
        locations=[
            "driver/backends/backend_npu_dev.c:722-766",
            "driver/backends/backend_npu_dev.c:904-1016",
            "driver/backends/backend_npu_dev.c:1025-1090",
        ],
        metrics={
            "vit_b16_bo_sync_calls_baseline": 6,
            "vit_b16_bo_sync_calls_sensitivity": 10,
            "convnext_tiny_bo_sync_calls": 2,
            "whisper_tiny_bo_sync_calls": 2,
            "vit_b16_arena_bytes": 31680,
            "whisper_tiny_arena_bytes": 53312,
        },
        recommendation=(
            "Use dirty-range BO syncs (requires runner support from VIT-08), cache/preallocate "
            "batch submission arrays in the device context instead of calloc per batch, and avoid "
            "holding the global mutex while packing bindings (or use per-core/immutable binding "
            "handles). Measure on target once model shapes are realistic."
        ),
        model="vit_b16,convnext_tiny,whisper_tiny",
        family="VIT",
        config="baseline",
        tags=["linux", "linux-specific", "bo-sync", "ioctl", "heap-allocation"],
    ))

    # F16 --------------------------------------------------------------------------------------
    findings.append(make_finding(
        finding_id="VIT-16",
        title="c_sw SW-HAL phase counters model CPU/prepass/sync phases as 1 cycle per call",
        layer="shared_common_library",
        component="c_sw_host_runtime",
        stack="shared",
        path_relevance="host_c_sw",
        necessity="should_fix",
        criticality="medium",
        summary=(
            "software/src/litenpu_hal_sw.c litenpu_hal_read_cycles32() merely increments a counter by "
            "1; runtime brackets around CPU fallback, im2col pad prepass, compact_rows, cache sync "
            "and IO copies therefore report exactly 1 cycle per call regardless of element count. "
            "c_sw reports 99.4-99.9% hw_dispatch and ~0.001% CPU fallback even when CPU pad/hybrid "
            "prepass/4 sensitivity transposes execute scalar loops; sensitivity c_sw cycles even "
            "drop (vit 55,469->47,026) despite 4 extra CPU transpose layers. Norm/softmax costs are "
            "also an analytic formula num_rows*(row_bytes+2*c_valid+80), not measured RTL cycles. "
            "This is a toolkit/measurement limitation, not a model bottleneck."
        ),
        evidence=[
            "litenpu_hal_sw.c:2399-2402 litenpu_hal_read_cycles32() does g_sw_cycles32 += 1 and returns",
            "runtime.c:3485-3492 cpu_op_cycles brackets read_cycles32 around run_cpu_layer; observed cpu_fallback_cycles=1 for vit/conv/whisper baseline and 5 for sensitivity (one per CPU layer)",
            "runtime.c:3250-3263 im2col_cycles and 2257-2267 compact_cycles use same 1-cycle bracket; vit im2col=2, whisper compact=1 baseline",
            "hal_sw.c:1602 sim_cycles = num_rows*(row_bytes+2*c_valid+80) drives softmax/LN c_sw cycles: vit softmax 24,405 (43.8%), whisper softmax 70,661 (52.3%), LN 2x8,805 / 2x16,901",
            "vit total_cycles 55,469 < hw_cycles 55,684 and hw_compute shows 100% while hw_dispatch shows 99.375% (coarse counter/denominator mismatch)",
            "sensitivity reports fewer c_sw cycles (vit 47,026) while static CPU fallbacks increased 1->5",
        ],
        locations=[
            "software/src/litenpu_hal_sw.c:2399-2402",
            "software/src/litenpu_hal_sw.c:1406-1602",
            "software/src/litenpu_runtime.c:3250-3263",
            "software/src/litenpu_runtime.c:3485-3492",
        ],
        metrics={
            "vit_b16_c_sw_total_cycles_baseline": 55469,
            "vit_b16_c_sw_total_cycles_sensitivity": 47026,
            "vit_b16_c_sw_cpu_fallback_cycles_baseline": 1,
            "vit_b16_c_sw_cpu_fallback_cycles_sensitivity": 5,
            "vit_b16_c_sw_top_layer_softmax_pct": 43.828,
            "whisper_tiny_c_sw_top_layer_softmax_pct": 52.273,
            "convnext_tiny_c_sw_layernorm_pct": 63.344,
        },
        recommendation=(
            "Instrument non-HW phases with work-proportional deterministic cycle estimates (e.g. "
            "bytes/elements/loop iterations) and fix the total/hw counter denominator; label "
            "norm/softmax cycle formula clearly as an analytic estimate until calibrated against "
            "RTL/FPGA traces. Do not use c_sw percentages to rank CPU/hybrid vs HW costs or "
            "sensitivity geometry without this correction."
        ),
        model="vit_b16,convnext_tiny,whisper_tiny",
        family="VIT",
        config="baseline",
        tags=["toolkit-limitation", "c_sw", "measurement", "host-only"],
    ))

    # F17 --------------------------------------------------------------------------------------
    findings.append(make_finding(
        finding_id="VIT-17",
        title="Bare-metal main batch bridge zero-copy gate disables fast path for all VIT models",
        layer="demo",
        component="demo/baremetal_main",
        stack="baremetal",
        path_relevance="baremetal_main",
        necessity="optional",
        criticality="low",
        summary=(
            "demo/baremetal/main.c phase3 computes zero_copy_coherent from "
            "litenpu_runner_is_pure_hw_single_seg() && 64B-aligned sample strides; because all VIT "
            "plans are non-pure-HW, zero_copy=0 and the service loop calls runner_run_batch_bo "
            "with flags=0, which falls back to serial per-frame runner_run_multi plus arena copies "
            "and per-frame BO syncs. The code also requires 1-input/1-output models (all three "
            "proxies qualify; real Whisper multi-input/KV-cache models would skip the bridge). "
            "This is low-priority demo glue compared with the shared/compiler roots."
        ),
        evidence=[
            "demo/baremetal/main.c zero_copy_coherent = runner_is_pure_hw_single_seg && sample_in%64==0 && sample_out%64==0 (or false when L2 configured)",
            "all 3 VIT models pure_hw_single_seg=false -> [WB-BRIDGE] zero_copy=0",
            "phase3 guard requires num_inputs==1 && num_outputs==1; all three proxies are 1-IO, real Whisper with KV-cache inputs would skip",
            "phase3 loops batches calling litenpu_runner_run_batch_bo(flags=0) -> non-pure else branch runs runner_run_multi per frame serially",
            "main.c source bytes=55962, zero_heap=true, linker .bss <=2MiB assert; no kernel driver",
        ],
        locations=[
            "demo/baremetal/main.c:1045-1145",
            "demo/baremetal/main.c:1288-1347",
            "demo/baremetal/main.c:1434-1444",
        ],
        metrics={
            "vit_b16_zero_copy_coherent": False,
            "convnext_tiny_zero_copy_coherent": False,
            "whisper_tiny_zero_copy_coherent": False,
            "vit_b16_bridge_slots": 2,
        },
        recommendation=(
            "After fixing shared fastpath/compiler blockers, allow zero-copy coherent IO for models "
            "with compatible raw quantized views (even multi-step if coherent/flag-safe), and "
            "add multi-IO/KV-cache aware batch bridge handling or explicitly document the 1-IO scope. "
            "Low priority relative to VIT-01/02/06/07."
        ),
        model="vit_b16,convnext_tiny,whisper_tiny",
        family="VIT",
        config="baseline",
        tags=["demo", "low-priority", "baremetal-main", "wishbone-bridge", "zero-copy"],
    ))

    return findings


def main() -> int:
    findings = build_findings()
    for f in findings:
        validate_finding(f)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    doc = emit_findings(
        findings,
        json_path=REPORT_DIR / "vit_findings.json",
        markdown_path=REPORT_DIR / "vit_findings.md",
        title="LiteNPU VIT Family Software-Stack Findings",
    )
    print(f"[vit] emitted {doc['count']} findings -> {REPORT_DIR / 'vit_findings.json'}")
    print(json.dumps(doc["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
