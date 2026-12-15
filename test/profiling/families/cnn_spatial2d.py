#!/usr/bin/env python3
#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""CNN / Spatial2D family profiling findings emitter.

Consumes the normalized ``litenpu.profiling.v1`` profiles produced by
``test/profiling/profile_model.py`` under
``build/profiling/cnn_spatial2d/{baseline,sensitivity}/<model>/<config>.json``
(plus the optional ``mobilenetv1`` SPATIAL2D cross-check) and emits validated
``litenpu.findings.v1`` JSON + Markdown to ``test/profiling/reports/``.

No production files are modified and LXSL is intentionally not profiled.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from test.profiling.findings import emit_findings, make_finding

MODELS = ("resnet18", "mobilenetv3_small", "yolov8n")
PROFILE_BASE = _REPO_ROOT / "build" / "profiling" / "cnn_spatial2d"
REPORT_DIR = Path(__file__).resolve().parents[1] / "reports"


def _load(rel: str) -> dict[str, Any]:
    path = PROFILE_BASE / rel
    if not path.is_file():
        raise FileNotFoundError(f"Missing profile JSON: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _load_all() -> dict[str, dict[str, dict[str, Any]]]:
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for model in MODELS:
        out[model] = {
            cfg: _load(f"{cfg}/{model}/{cfg}.json")
            for cfg in ("baseline", "sensitivity")
        }
    return out


def _layer(p: dict[str, Any], name: str) -> dict[str, Any]:
    for ly in p.get("layers", []):
        if ly.get("name") == name:
            return ly
    raise KeyError(f"layer {name!r} not found")


def _layer_idx(p: dict[str, Any], idx: int) -> dict[str, Any]:
    for ly in p.get("layers", []):
        if int(ly.get("index", -1)) == int(idx):
            return ly
    raise KeyError(f"layer index {idx} not found")


def _m(p: dict[str, Any], key: str, default: Any = None) -> Any:
    return (p.get("findings_ready", {}).get("metrics") or {}).get(key, default)


def _c(p: dict[str, Any]) -> dict[str, Any]:
    return p["compile"]


def _phase(p: dict[str, Any], name: str) -> dict[str, Any]:
    return p.get("phases", {}).get(name, {}) or {}


def _probe(p: dict[str, Any]) -> dict[str, Any]:
    return _phase(p, "driver_probe")


def _probe_derived(p: dict[str, Any]) -> dict[str, Any]:
    runs = _probe(p).get("runs_derived") or []
    return runs[-1] if runs else {}


def _probe_wrap(p: dict[str, Any]) -> dict[str, Any]:
    return _probe(p).get("process_wraps") or {}


def _bm(p: dict[str, Any]) -> dict[str, Any]:
    return p.get("baremetal_analysis", {}) or {}


def build_findings(
    profiles: dict[str, dict[str, dict[str, Any]]],
    mobilenetv1: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Build all CNN/Spatial2D family findings from baseline+sensitivity profiles."""
    res_b = profiles["resnet18"]["baseline"]
    res_s = profiles["resnet18"]["sensitivity"]
    mob_b = profiles["mobilenetv3_small"]["baseline"]
    mob_s = profiles["mobilenetv3_small"]["sensitivity"]
    yol_b = profiles["yolov8n"]["baseline"]
    yol_s = profiles["yolov8n"]["sensitivity"]
    mv1 = mobilenetv1 or {}

    res_c, res_cs = _c(res_b), _c(res_s)
    mob_c, mob_cs = _c(mob_b), _c(mob_s)
    yol_c, yol_cs = _c(yol_b), _c(yol_s)

    res_bpad = _layer_idx(res_b, 0)
    mob_bpad = _layer_idx(mob_b, 0)
    yol_spad = _layer_idx(yol_s, 0)
    mv1_pad = _layer_idx(mv1, 0) if mv1 else {}
    res_head = _layer(res_b, "head_97")
    mob_hyb = [
        _layer(mob_b, "b0_se_fc2_64"),
        _layer(mob_b, "b1_se_fc2_142"),
        _layer(mob_b, "b3_se_fc2_262"),
    ]
    mob_hyb_s = [
        _layer(mob_s, "b1_se_fc1_130"),
        _layer(mob_s, "b1_se_fc2_142"),
        _layer(mob_s, "b3_se_fc2_262"),
        _layer(mob_s, "head_fc_310"),
    ]
    yol_s_cats = [
        _layer(yol_s, "sp_cat_b0"),
        _layer(yol_s, "sp_cat_b1"),
        _layer(yol_s, "sp_cat_b2"),
        _layer(yol_s, "neck_cat_b0"),
        _layer(yol_s, "neck_cat_b1"),
    ]
    yol_s_head = _layer(yol_s, "head_90")
    yol_b_head = _layer(yol_b, "head_90")

    res_probe = _probe(res_b)
    mob_probe = _probe(mob_b)
    yol_probe = _probe(yol_b)
    res_wrap = _probe_wrap(res_b)
    mob_wrap = _probe_wrap(mob_b)
    yol_wrap = _probe_wrap(yol_b)
    res_ps = _phase(res_b, "c_sw_runtime")["stats"]
    mob_ps = _phase(mob_b, "c_sw_runtime")["stats"]
    yol_ps = _phase(yol_b, "c_sw_runtime")["stats"]
    yol_s_ps = _phase(yol_s, "c_sw_runtime")["stats"]
    mob_s_ps = _phase(mob_s, "c_sw_runtime")["stats"]
    res_ad = res_b["adapter_analysis"]
    mob_ad = mob_b["adapter_analysis"]
    yol_ad = yol_b["adapter_analysis"]
    yol_s_ad = yol_s["adapter_analysis"]

    findings: list[dict[str, Any]] = []

    # CNN-01 ------------------------------------------------------------------------------------
    findings.append(make_finding(
        finding_id="CNN-01",
        title="Entry channel-align PAD forces CPU fallback and breaks pure-HW fast paths on RGB CNN models",
        layer="compiler_rtl_adjacent",
        component="compiler",
        stack="shared",
        path_relevance="shared",
        necessity="must_fix",
        criticality="critical",
        model="resnet18,mobilenetv3_small,yolov8n",
        family="CNN",
        config="baseline",
        summary=(
            "For every RGB-entry CNN/SPATIAL2D model, _insert_spatial2d_entry_pad_if_needed inserts "
            "entry_ch_align_pad (3->16 channels at baseline; 3->32 or 16->32 at sensitivity) because "
            "Spatial2DUnit requires DMA-aligned input row strides. The compiler PAD predicate only "
            "accelerates channel-preserving padding (pc0==0 and pc1==0), so this layer is always a "
            "CPU fallback (L0). That single layer makes pure_hw_single_seg=false, blocks direct-in "
            "zero-copy, blocks session/runner batch+async fast paths and baremetal batch zero-copy, "
            "and causes the ORT/ET 'disabled' partitioner policy to reject the whole graph."
        ),
        evidence=[
            f"resnet18 baseline L0 {res_bpad['name']} op=PAD {res_bpad['input_shape_nhwc']}->{res_bpad['output_shape_nhwc']} "
            f"exec={res_bpad['execution_class']} reasons={res_bpad['reasons']}; pure_hw_single_seg={res_c['pure_hw_single_seg']} "
            f"steps={res_c['num_steps']}",
            f"mobilenetv3_small baseline L0 {mob_bpad['name']} op=PAD {mob_bpad['input_shape_nhwc']}->{mob_bpad['output_shape_nhwc']} "
            f"exec={mob_bpad['execution_class']} reasons={mob_bpad['reasons']}",
            f"yolov8n baseline input 16 channels aligned to max(dma=16,tk=16,tn=16) -> no pad, all 13 HW, "
            f"pure_hw_single_seg={yol_c['pure_hw_single_seg']} steps={yol_c['num_steps']}; sensitivity max=32 "
            f"inserts L0 {yol_spad['name']} PAD 16->32 exec={yol_spad['execution_class']}, layers 13->{yol_cs['num_layers']}, "
            f"pure_hw_single_seg={yol_cs['pure_hw_single_seg']} steps={yol_cs['num_steps']}",
            f"mobilenetv1 SPATIAL2D cross-check L0 {mv1_pad.get('name')} PAD {mv1_pad.get('input_shape_nhwc')}->"
            f"{mv1_pad.get('output_shape_nhwc')} exec={mv1_pad.get('execution_class')} reasons={mv1_pad.get('reasons')}",
            f"driver_analysis direct-in false: resnet18={res_b['driver_analysis']['direct_io_eligibility']['direct_in_reason']!r}; "
            f"mobilenetv3={mob_b['driver_analysis']['direct_io_eligibility']['direct_in_reason']!r}",
            f"session_boundary run_batch_fastpath_eligible={res_b['driver_analysis']['session_boundary']['run_batch_fastpath_eligible']} "
            f"async={res_b['driver_analysis']['session_boundary']['async_submit_fastpath_eligible']}",
            f"ORT/ET disabled policy: resnet18 subgraphs={res_ad['partitioners']['policies']['disabled']['custom_subgraphs']} "
            f"remaining_cpu_nodes={res_ad['partitioners']['policies']['disabled']['remaining_cpu_nodes_count']}; "
            f"mobilenetv3 subgraphs={mob_ad['partitioners']['policies']['disabled']['custom_subgraphs']} "
            f"remaining={mob_ad['partitioners']['policies']['disabled']['remaining_cpu_nodes_count']}",
            "compiler/lowering_passes.py:402-500 inserts PAD when in_c % max(dma_bytes,tk,tn) != 0 and first op is spatial; "
            "compiler/lowering.py:1140-1155 PAD can_hw requires pc0==0 and pc1==0; core/spatial2d.py:217-245 "
            "requires stride_aligned and k_tk_aligned",
        ],
        locations=[
            "compiler/lowering_passes.py:402-500",
            "compiler/lowering.py:1140-1156",
            "core/spatial2d.py:217-245",
            "driver/common/litenpu_runner.c:2738-2800",
            "driver/common/litenpu_session.c:2506-2510",
            "adapters/onnxruntime/ep_partitioner.py:359-369",
        ],
        metrics={
            "resnet18_cpu_fallback_layers": int(res_c["cpu_fallback_layers"]),
            "mobilenetv3_small_cpu_fallback_layers": int(mob_c["cpu_fallback_layers"]),
            "yolov8n_baseline_cpu_fallback_layers": int(yol_c["cpu_fallback_layers"]),
            "yolov8n_sensitivity_cpu_fallback_layers": int(yol_cs["cpu_fallback_layers"]),
            "resnet18_pure_hw_single_seg": bool(res_c["pure_hw_single_seg"]),
            "mobilenetv3_small_pure_hw_single_seg": bool(mob_c["pure_hw_single_seg"]),
            "yolov8n_baseline_pure_hw_single_seg": bool(yol_c["pure_hw_single_seg"]),
            "yolov8n_sensitivity_pure_hw_single_seg": bool(yol_cs["pure_hw_single_seg"]),
            "resnet18_num_steps": int(res_c["num_steps"]),
            "mobilenetv3_small_num_steps": int(mob_c["num_steps"]),
            "yolov8n_sensitivity_num_steps": int(yol_cs["num_steps"]),
            "mobilenetv1_cpu_layers": int(_c(mv1)["cpu_fallback_layers"]) if mv1 else None,
        },
        recommendation=(
            "Eliminate the CPU entry channel-pad boundary: (a) extend Spatial2DUnit/engine input loader "
            "(or DMA2D PAD/COPY) to accept non-DMA-aligned input row widths and zero-fill trailing "
            "channels, or (b) define a runtime/adapter input prepack contract (fused NCHW->NHWC + "
            "channel padding, or pin a padded input BO) that does not emit a CPU fallback layer. "
            "At minimum, teach the partitioner to split around boundary PAD nodes. Verify "
            "pure_hw_single_seg=true and direct-in eligibility on resnet18/mobilenetv3_small/mobilenetv1."
        ),
        tags=["boundary", "entry-pad", "cpu-fallback", "pure-hw-single-seg", "fastpath", "shared"],
    ))

    # CNN-02 ------------------------------------------------------------------------------------
    findings.append(make_finding(
        finding_id="CNN-02",
        title="IM2COL_NEEDED hybrid layers on 1x1 SE/head GEMMs from K-tail alignment and strided-root planner exclusion",
        layer="compiler_rtl_adjacent",
        component="compiler",
        stack="shared",
        path_relevance="shared",
        necessity="should_fix",
        criticality="high",
        model="resnet18,mobilenetv3_small,yolov8n",
        family="CNN",
        config="baseline",
        summary=(
            "GEMM/1x1-CONV layers whose logical K is not a multiple of tile_k are lowered with "
            "IM2COL_NEEDED unless their input is already STRIDED_OUT/PAD64 with a DMA-aligned stride "
            ">= k_padded. _compute_strided_roots explicitly skips producers with H*W==1 and GLOBAL_*POOL "
            "outputs, even though hardware GEMM/CONV already writes n_padded=align_up(out_c,tile_n) row "
            "stride. The result is hybrid CPU prepass (pad_2d / im2col_materialize) layers on 1x1 SE "
            "FCs and GAP->GEMM heads: 1 hybrid on resnet18 baseline, 3 on mobilenetv3 baseline, 5 on "
            "mobilenetv3 sensitivity, 2 on yolov8n sensitivity. Each hybrid layer adds a CPU prepass, "
            "a cache-flush/streaming submit step, and breaks single-segment baking/batch fast paths."
        ),
        evidence=[
            f"resnet18 baseline L12 {res_head['name']} op={res_head['op']} exec={res_head['execution_class']} "
            f"flags={res_head['flags']} reasons={res_head['hybrid_reasons']} "
            f"k_logical=40 k_padded={res_head['k_padded']} logical_ops={res_head['logical_ops']} "
            f"padded_ops={res_head['padded_ops']} ratio={res_head['padded_ratio']:.2f}",
            f"mobilenetv3_small baseline hybrid layers: " + "; ".join(
                f"L{ly['index']} {ly['name']} {ly['op']} in_c={ly['in_c']} k_padded={ly['k_padded']} "
                f"reasons={ly['hybrid_reasons']} ratio={ly['padded_ratio']:.2f}"
                for ly in mob_hyb
            ),
            f"mobilenetv3_small sensitivity hybrid count={mob_cs['hybrid_layers']} (steps={mob_cs['num_steps']} vs {mob_c['num_steps']} baseline); "
            + "; ".join(
                f"L{ly['index']} {ly['name']} k={ly['k_padded']} reasons={ly['hybrid_reasons']}"
                for ly in mob_hyb_s
            ),
            f"yolov8n sensitivity sp_cv2_67 L9 exec=hybrid reasons={_layer(yol_s, 'sp_cv2_67')['hybrid_reasons']} "
            f"in_c=48 k_padded=64; baseline exec={_layer(yol_b, 'sp_cv2_67')['execution_class']}",
            f"runner hybrid path executes CPU pad/im2col + flush + streaming submit per group: "
            f"compiler/lowering_passes.py:1006-1051 _conv_or_gemm_needs_im2col; "
            f"compiler/lowering_passes.py:720-768 _compute_strided_roots skips h*w<=1 and GLOBAL pools; "
            f"driver/common/litenpu_runner.c:4700-4870 runner_exec_hybrid_layer",
            f"host mock baremetal probe: mobilenetv3 baseline exact extra step count: c_sw im2col_cycles={mob_ps['im2col_cycles']} "
            f"cache_sync_count={mob_ps['cache_sync_count']} vs resnet baseline cache_sync_count={res_ps['cache_sync_count']}",
        ],
        locations=[
            "compiler/lowering_passes.py:720-768",
            "compiler/lowering_passes.py:1006-1051",
            "compiler/lowering.py:637-650",
            "driver/common/litenpu_runner.c:4700-4870",
            "core/engine.py:1394-1404",
            "core/spatial2d.py:217-245",
        ],
        metrics={
            "resnet18_baseline_hybrid_layers": int(res_c["hybrid_layers"]),
            "mobilenetv3_small_baseline_hybrid_layers": int(mob_c["hybrid_layers"]),
            "mobilenetv3_small_sensitivity_hybrid_layers": int(mob_cs["hybrid_layers"]),
            "yolov8n_sensitivity_hybrid_layers": int(yol_cs["hybrid_layers"]),
            "resnet18_baseline_num_steps": int(res_c["num_steps"]),
            "mobilenetv3_small_baseline_num_steps": int(mob_c["num_steps"]),
            "mobilenetv3_small_sensitivity_num_steps": int(mob_cs["num_steps"]),
            "mobilenetv3_small_baseline_hw_submissions": int(_m(mob_b, "compile.hw_submission_estimate")),
            "mobilenetv3_small_sensitivity_hw_submissions": int(_m(mob_s, "compile.hw_submission_estimate")),
            "resnet18_head_padded_ratio": float(res_head["padded_ratio"]),
        },
        recommendation=(
            "Fix the compiler planner first (low risk, no RTL): allow STRIDED_OUT/PAD64 layout on "
            "M=1 outputs and GLOBAL_*POOL outputs when the hardware already emits n_padded rows, then "
            "_conv_or_gemm_needs_im2col will accept the padded stride and eliminate CPU pad_2d/im2col "
            "prepasses. Verify tail-byte zero-padding and asymmetric-weight-zp bit-exactness. "
            "Alternatively add hardware K-tail zero-fill so k_len need not be a multiple of tile_k."
        ),
        tags=["hybrid", "im2col", "k-tail", "strided-layout", "se-block", "gemm", "shared"],
    ))

    # CNN-03 ------------------------------------------------------------------------------------
    findings.append(make_finding(
        finding_id="CNN-03",
        title="Sensitivity 32B DMA geometry forces all five CONCAT layers to CPU fallback on yolov8n",
        layer="compiler_rtl_adjacent",
        component="compiler",
        stack="shared",
        path_relevance="shared",
        necessity="should_fix",
        criticality="high",
        model="yolov8n",
        family="detection",
        config="sensitivity",
        summary=(
            "At baseline (16B DMA, tile_n=16), yolov8n is a pure single-segment HW model (13 layers, "
            "1 step, 0 CPU) with all five CONCAT layers on the DMA2D engine. At sensitivity (32B DMA, "
            "tile_n=32) every CONCAT falls back to CPU with hw_constraints_not_met:CONCAT because the "
            "CONCAT predicate requires channel offsets and input row bytes to be multiples of DMA "
            "bytes while the model's channel blocks are 16. yolo then becomes 14 layers / 8 HW / 2 "
            "hybrid / 6 CPU, 10 steps, 2 HW segments, padded_ratio 2.107, and loses pure-HW fast paths."
        ),
        evidence=[
            f"baseline: layers={yol_c['num_layers']} pure_hw={yol_c['pure_hw_layers']} cpu={yol_c['cpu_fallback_layers']} "
            f"steps={yol_c['num_steps']} pure_hw_single_seg={yol_c['pure_hw_single_seg']}; CONCAT exec classes="
            + ",".join(f"{ly['name']}={ly['execution_class']}" for ly in
                       [_layer(yol_b, n) for n in ("sp_cat_b0", "sp_cat_b1", "sp_cat_b2", "neck_cat_b0", "neck_cat_b1")]),
            f"sensitivity: layers={yol_cs['num_layers']} hw={yol_cs['hw_layers']} hybrid={yol_cs['hybrid_layers']} "
            f"cpu={yol_cs['cpu_fallback_layers']} steps={yol_cs['num_steps']} segments={_m(yol_s, 'compile.hw_segments')} "
            f"submissions={_m(yol_s, 'compile.hw_submission_estimate')} pure_hw_single_seg={yol_cs['pure_hw_single_seg']}",
            "sensitivity CONCAT reasons: " + "; ".join(
                f"L{ly['index']} {ly['name']} {ly['input_shape_nhwc']}->{ly['output_shape_nhwc']} "
                f"exec={ly['execution_class']} reasons={ly['reasons']}"
                for ly in yol_s_cats
            ),
            f"padded ops / ratio: baseline {yol_c['logical_ops_per_inf']}/{yol_c['padded_ops_per_inf']} "
            f"({yol_c['padded_ratio']:.4f}) -> sensitivity {yol_cs['logical_ops_per_inf']}/{yol_cs['padded_ops_per_inf']} "
            f"({yol_cs['padded_ratio']:.4f}); c_sw cache_sync_count {yol_ps['cache_sync_count']}->{yol_s_ps['cache_sync_count']}",
            "compiler/lowering_passes.py:1329-1357 CONCAT predicate requires (aux_offset % dma_bytes == 0), "
            "(s1_s % dma_bytes == 0), (dst_s % dma_bytes == 0) and in_c% dma_bytes==0 for axis-2 concat; "
            "core/dma_ops.py:143-169 DMA2DOpEngine cfg_ok requires row_bytes/in_row_stride/out_row_stride aligned "
            "to dma_bytes",
        ],
        locations=[
            "compiler/lowering_passes.py:1329-1357",
            "compiler/lowering.py:1042-1097",
            "core/dma_ops.py:143-169",
            "driver/common/litenpu_cpu_fallback.c:2200-2295",
        ],
        metrics={
            "baseline_concat_cpu_layers": 0,
            "sensitivity_concat_cpu_layers": len(yol_s_cats),
            "baseline_cpu_fallback_layers": int(yol_c["cpu_fallback_layers"]),
            "sensitivity_cpu_fallback_layers": int(yol_cs["cpu_fallback_layers"]),
            "baseline_num_steps": int(yol_c["num_steps"]),
            "sensitivity_num_steps": int(yol_cs["num_steps"]),
            "baseline_padded_ratio": float(yol_c["padded_ratio"]),
            "sensitivity_padded_ratio": float(yol_cs["padded_ratio"]),
            "dma_bytes_baseline": 16,
            "dma_bytes_sensitivity": 32,
            "concat_channel_blocks": 16,
        },
        recommendation=(
            "Support sub-DMA-word channel concatenation: (a) add partial-word/RMW byte-masking to the "
            "DMA2DOpEngine COPY_2D/FILL path so row widths and offsets only need byte alignment, or "
            "(b) let the compiler lower unaligned axis-2 CONCAT as a hardware-friendly padded layout "
            "or split into aligned channel chunks. At minimum choose DMA width/tile_n geometry with "
            "CONCAT constraints in mind and add a 256-bit regression test for yolov8n pure-HW status."
        ),
        tags=["concat", "sensitivity", "geometry-regression", "cpu-fallback", "yolov8n", "shared"],
    ))

    # CNN-04 ------------------------------------------------------------------------------------
    findings.append(make_finding(
        finding_id="CNN-04",
        title="Sensitivity output row compaction makes yolov8n head_90 a hybrid CPU post-pass",
        layer="compiler_rtl_adjacent",
        component="compiler",
        stack="shared",
        path_relevance="shared",
        necessity="should_fix",
        criticality="medium",
        model="yolov8n",
        family="detection",
        config="sensitivity",
        summary=(
            "At sensitivity tile_n=32, the final model output has out_c=16 and 144 output rows. Hardware "
            "GEMM/CONV writes n_padded=32-byte rows, but model output bindings are contiguous 16-byte "
            "rows and the output root is excluded from STRIDED_OUT, so runner_layer_needs_compact marks "
            "head_90 hybrid and executes CPU compact_rows_inplace after HW. Baseline tile_n=16 matches "
            "out_c=16 and stays pure HW."
        ),
        evidence=[
            f"baseline L12 {yol_b_head['name']} exec={yol_b_head['execution_class']} out_c={yol_b_head['out_c']} "
            f"n_padded={yol_b_head['n_padded']} flags={yol_b_head['flags']}",
            f"sensitivity L13 {yol_s_head['name']} exec={yol_s_head['execution_class']} out_c={yol_s_head['out_c']} "
            f"n_padded={yol_s_head['n_padded']} reasons={yol_s_head['hybrid_reasons']} "
            f"out_hw={yol_s_head['output_shape_nhwc']}",
            f"driver probe sensitivity yolov8n: compact_calls={_probe_wrap(yol_s)['compact_calls']} "
            f"compact_wall_ns={_probe_wrap(yol_s)['compact_wall_ns']} (2 runs), arena_bytes={yol_cs['arena_bytes']} "
            f"scratch_bytes={yol_cs['scratch_bytes']}",
            "driver/common/litenpu_runner.c:634-682 runner_layer_needs_compact triggers when !str_out and "
            "hw_out_stride > out_c and rows>1; runner_exec_hybrid_layer:4879 calls litenpu_cpu_compact_rows_inplace; "
            "compiler/lowering_passes.py:1529-1542 output root is not strided",
        ],
        locations=[
            "driver/common/litenpu_runner.c:634-682",
            "driver/common/litenpu_runner.c:4875-4885",
            "compiler/lowering_passes.py:720-768",
            "compiler/lowering.py:1480-1555",
        ],
        metrics={
            "baseline_head_exec": yol_b_head["execution_class"],
            "sensitivity_head_exec": yol_s_head["execution_class"],
            "baseline_tile_n": 16,
            "sensitivity_tile_n": 32,
            "head_out_c": int(yol_s_head["out_c"]),
            "sensitivity_compact_calls_2runs": int(_probe_wrap(yol_s)["compact_calls"]),
            "sensitivity_compact_wall_ns_2runs": int(_probe_wrap(yol_s)["compact_wall_ns"]),
        },
        recommendation=(
            "Avoid the CPU post-pass by either (a) adding hardware partial-word/row output packing for "
            "contiguous output boundaries, (b) allowing a strided output contract that the caller/session "
            "unpacks once, or (c) selecting output tile geometry compatible with out_c when pure-HW "
            "continuity is required. Add repeated-run 0-ULP coverage for the output contract."
        ),
        tags=["compact-rows", "output-boundary", "hybrid", "sensitivity", "tile-n", "shared"],
    ))

    # CNN-05 ------------------------------------------------------------------------------------
    bm_res_model = _bm(res_b)["model_baremetal"]
    bm_mob_model = _bm(mob_b)["model_baremetal"]
    bm_yol_model = _bm(yol_b)["model_baremetal"]
    bm_yol_s_model = _bm(yol_s)["model_baremetal"]
    findings.append(make_finding(
        finding_id="CNN-05",
        title="Static/heap descriptor buffers alias baked HW graphs with hybrid streaming, corrupting repeated runs",
        layer="shared_common_library",
        component="driver/common",
        stack="baremetal",
        path_relevance="baremetal_main",
        necessity="must_fix",
        criticality="critical",
        model="resnet18,mobilenetv3_small,yolov8n",
        family="CNN",
        config="baseline",
        summary=(
            "litenpu_runner_cfg_init_default enables hw baking by default. Baked pure-HW segments are "
            "emitted into runner->desc_buf[desc_used..] (static g_static_runner_descs in bare-metal "
            "profiles, heap_descs on Linux), while runner_exec_hybrid_layer initializes its streaming "
            "descriptor builder at runner->desc_buf[0] on every run. Any model with a hybrid layer "
            "therefore overwrites the first baked segment's descriptors after the first run; the next "
            "run (e.g. repeated batch frames in bare-metal main Phase 3) executes corrupted baked "
            "descriptors. The toolkit host mock probe explicitly disables enable_hw_baking to avoid "
            "this and reports the risk separately."
        ),
        evidence=[
            f"runner_cfg_init_default sets enable_hw_baking=true (driver/common/litenpu_runner.c:752); "
            f"static profile desc_buf=g_static_runner_descs (4397-4412), heap path desc_buf=heap_descs (4391)",
            f"resnet18 baseline hybrids={res_c['hybrid_layers']} static risk active="
            f"{bm_res_model['static_pool_checks']['baked_graph_descriptor_aliasing_risk_active']} steps={res_c['num_steps']}",
            f"mobilenetv3_small baseline hybrids={mob_c['hybrid_layers']} static risk active="
            f"{bm_mob_model['static_pool_checks']['baked_graph_descriptor_aliasing_risk_active']} steps={mob_c['num_steps']}",
            f"yolov8n sensitivity hybrids={yol_cs['hybrid_layers']} static risk active="
            f"{bm_yol_s_model['static_pool_checks']['baked_graph_descriptor_aliasing_risk_active']}; "
            f"yolov8n baseline hybrids={yol_c['hybrid_layers']} risk active="
            f"{bm_yol_model['static_pool_checks']['baked_graph_descriptor_aliasing_risk_active']}",
            f"host runner probe enable_hw_baking={_bm(res_b)['host_runner_probe']['enable_hw_baking']} and note: "
            f"{_bm(res_b)['host_runner_probe']['hw_baking_note']}",
            "driver/common/litenpu_runner.c:4465-4497 bakes descriptors at &r->desc_buf[desc_used]; "
            "runner_exec_hybrid_layer:4771-4774 and 4834-4836 calls litenpu_cmd_builder_init_stream(b, caps, "
            "runner->desc_buf, runner->desc_cap, ...); demo/baremetal/main.c:1234-1340 loops run_batch_bo "
            "repeatedly",
        ],
        locations=[
            "driver/common/litenpu_runner.c:752",
            "driver/common/litenpu_runner.c:4376-4412",
            "driver/common/litenpu_runner.c:4465-4497",
            "driver/common/litenpu_runner.c:4771-4774",
            "driver/common/litenpu_runner.c:4834-4836",
            "demo/baremetal/main.c:1289-1340",
        ],
        metrics={
            "resnet18_hybrid_layers": int(res_c["hybrid_layers"]),
            "mobilenetv3_small_baseline_hybrid_layers": int(mob_c["hybrid_layers"]),
            "mobilenetv3_small_sensitivity_hybrid_layers": int(mob_cs["hybrid_layers"]),
            "yolov8n_sensitivity_hybrid_layers": int(yol_cs["hybrid_layers"]),
            "enable_hw_baking_default": True,
            "host_probe_enable_hw_baking": False,
            "descriptor_cap_static": 1024,
            "stream_cap_static": 64,
        },
        recommendation=(
            "Reserve separate descriptor scratch for streaming/hybrid emission (e.g. static_stream_descs "
            "for all streaming paths, or offset the stream buffer past baked desc_used) on both static and "
            "heap paths; or automatically disable baking when any hybrid/stream step exists. Add a "
            "repeated-run 0-ULP regression with default enable_hw_baking=true on hybrid models."
        ),
        tags=["descriptor-buffer", "aliasing", "hybrid", "baremetal", "correctness", "shared"],
    ))

    # CNN-06 ------------------------------------------------------------------------------------
    findings.append(make_finding(
        finding_id="CNN-06",
        title="Batch/async/zero-copy fast paths require pure_hw_single_seg, excluding most CNN plans",
        layer="shared_common_library",
        component="driver/common",
        stack="shared",
        path_relevance="shared",
        necessity="should_fix",
        criticality="high",
        model="resnet18,mobilenetv3_small,yolov8n",
        family="CNN",
        config="baseline",
        summary=(
            "litenpu_session_run_batch's optimized submit_batch_ext path, litenpu_session_run_async, "
            "litenpu_runner_prepare_async/submit_async, and litenpu_runner_run_batch_bo zero-copy all "
            "gate on litenpu_runner_is_pure_hw_single_seg (0 CPU, 1 step, HW_BAKED_SEG). Only yolov8n "
            "baseline satisfies this; resnet18/mobilenetv3 baseline (entry CPU PAD + hybrid layers) and "
            "yolov8n sensitivity (entry CPU PAD + 5 CPU CONCAT + hybrid) do not. Non-pure session batch "
            "falls back to W=1 per-item synchronous paths, and non-pure runner_run_batch_bo executes "
            "each frame via runner_run_multi."
        ),
        evidence=[
            f"session_batch: resnet18 run_batch_fastpath_eligible={res_b['driver_analysis']['session_boundary']['run_batch_fastpath_eligible']} "
            f"async={res_b['driver_analysis']['session_boundary']['async_submit_fastpath_eligible']}; "
            f"mobilenetv3={mob_b['driver_analysis']['session_boundary']['run_batch_fastpath_eligible']}/"
            f"{mob_b['driver_analysis']['session_boundary']['async_submit_fastpath_eligible']}; "
            f"yolov8n baseline={yol_b['driver_analysis']['session_boundary']['run_batch_fastpath_eligible']}/"
            f"{yol_b['driver_analysis']['session_boundary']['async_submit_fastpath_eligible']}; "
            f"yolov8n sensitivity={yol_s['driver_analysis']['session_boundary']['run_batch_fastpath_eligible']}",
            f"plans: resnet18 steps={res_c['num_steps']} cpu={res_c['cpu_fallback_layers']} hybrid={res_c['hybrid_layers']}; "
            f"mobilenetv3 steps={mob_c['num_steps']} cpu={mob_c['cpu_fallback_layers']} hybrid={mob_c['hybrid_layers']}; "
            f"yolov8n sensitivity steps={yol_cs['num_steps']} cpu={yol_cs['cpu_fallback_layers']} hybrid={yol_cs['hybrid_layers']}",
            f"host mock bo_sync calls per 2 runs: resnet18={res_wrap['bo_sync_calls']}, "
            f"mobilenetv3={mob_wrap['bo_sync_calls']}, yolov8n baseline={yol_wrap['bo_sync_calls']}; "
            f"host probe batch wall (host-only): {_bm(res_b)['host_runner_probe']['timings_host_only_ms']['runner_run_batch_bo']} ms resnet18, "
            f"{_bm(mob_b)['host_runner_probe']['timings_host_only_ms']['runner_run_batch_bo']} ms mobilenetv3 "
            f"(2 frames each)",
            "driver/common/litenpu_session.c:2506 async sync fallback, 2873-2896 run_batch fastpath guard, "
            "driver/common/litenpu_runner.c:5119-5127 pure_hw_single_seg predicate, 5304 async guard, "
            "5561-5574 run_batch_bo zero-copy guard, 5790-5830 non-pure per-frame fallback",
        ],
        locations=[
            "driver/common/litenpu_session.c:2506-2510",
            "driver/common/litenpu_session.c:2873-2896",
            "driver/common/litenpu_runner.c:5119-5127",
            "driver/common/litenpu_runner.c:5304-5306",
            "driver/common/litenpu_runner.c:5561-5574",
            "driver/common/litenpu_runner.c:5790-5830",
        ],
        metrics={
            "resnet18_pure_hw_single_seg": bool(res_c["pure_hw_single_seg"]),
            "mobilenetv3_small_pure_hw_single_seg": bool(mob_c["pure_hw_single_seg"]),
            "yolov8n_baseline_pure_hw_single_seg": bool(yol_c["pure_hw_single_seg"]),
            "yolov8n_sensitivity_pure_hw_single_seg": bool(yol_cs["pure_hw_single_seg"]),
            "resnet18_num_steps": int(res_c["num_steps"]),
            "mobilenetv3_small_num_steps": int(mob_c["num_steps"]),
            "yolov8n_sensitivity_num_steps": int(yol_cs["num_steps"]),
            "resnet18_bo_sync_calls_2runs": int(res_wrap["bo_sync_calls"]),
            "mobilenetv3_small_bo_sync_calls_2runs": int(mob_wrap["bo_sync_calls"]),
            "yolov8n_baseline_bo_sync_calls_2runs": int(yol_wrap["bo_sync_calls"]),
        },
        recommendation=(
            "Generalize session/runner batching beyond pure_hw_single_seg: support prepared multi-step "
            "graphs and CPU/hybrid boundaries in batch execution (or submit CPU boundary frames in "
            "coalesced groups), and let run_batch_bo stream multi-step plans over multiple arena slots. "
            "Combine with eliminating entry PAD/hybrid layers (CNN-01/02) to restore single-segment "
            "plans for resnet18/mobilenetv3_small."
        ),
        tags=["batch", "async", "zero-copy", "pure-hw-single-seg", "fastpath", "shared"],
    ))

    # CNN-07 ------------------------------------------------------------------------------------
    findings.append(make_finding(
        finding_id="CNN-07",
        title="Direct-in/out eligibility rejects safe arena-offset reuse; pure-HW yolov8n cannot use zero-copy I/O",
        layer="shared_common_library",
        component="driver/common",
        stack="shared",
        path_relevance="shared",
        necessity="should_fix",
        criticality="high",
        model="yolov8n",
        family="detection",
        config="baseline",
        summary=(
            "Even the only pure-HW single-segment baseline model (yolov8n) fails runner direct-in/out "
            "eligibility because the liveness arena planner reuses input/output offsets for intermediate "
            "tensors: L2 sp_cv1_40 reads arena offset 0 (input offset), and L1 down_22 writes arena "
            "offset 0 (output offset). runner_compute_direct_in_eligible rejects any later reader of the "
            "input offset, and runner_compute_direct_out_eligible rejects any earlier writer of the "
            "output offset, without def-use/liveness analysis. This disables caller-BO zero-copy in "
            "runner/session and forces baremetal run_batch_bo off its zero-copy branch into staged "
            "per-frame copies despite zero CPU layers."
        ),
        evidence=[
            f"yolov8n baseline pure_hw_single_seg={yol_c['pure_hw_single_seg']} layers={yol_c['num_layers']} "
            f"hw={yol_c['hw_layers']}; direct_in={yol_b['driver_analysis']['direct_io_eligibility']['direct_in_static_eligible']} "
            f"reason={yol_b['driver_analysis']['direct_io_eligibility']['direct_in_reason']!r}; "
            f"direct_out={yol_b['driver_analysis']['direct_io_eligibility']['direct_out_static_eligible']} "
            f"reason={yol_b['driver_analysis']['direct_io_eligibility']['direct_out_reason']!r}",
            "arena offsets: L0 enc1_4 in=0 out=2304; L1 down_22 in=2304 out=0; L2 sp_cv1_40 in=0 out=1536; "
            f"L12 head_90 in={_layer(yol_b, 'head_90')['in_arena_off']} out={_layer(yol_b, 'head_90')['out_arena_off']}; "
            "input binding offset=0 output binding offset=0",
            "driver/common/litenpu_runner.c:2771-2782 rejects any later non-NOOP layer reading input arena offset; "
            "2833-2840 rejects any earlier layer writing output arena offset; 2743-2765 rejects first CPU/strided/concat/gather; "
            "output size check 2848-2849",
            f"baseline resnet18 direct_in reason={res_b['driver_analysis']['direct_io_eligibility']['direct_in_reason']!r}, "
            f"direct_out reason={res_b['driver_analysis']['direct_io_eligibility']['direct_out_reason']!r}; "
            f"mobilenetv3 direct_out reason={mob_b['driver_analysis']['direct_io_eligibility']['direct_out_reason']!r}",
            f"baremetal main zero_copy gate requires pure_hw_single_seg (demo/baremetal/main.c:1148-1154), but "
            f"runner_run_batch_bo zero_copy additionally requires can_direct_in && can_direct_out "
            f"(driver/common/litenpu_runner.c:5563-5574)",
        ],
        locations=[
            "driver/common/litenpu_runner.c:2738-2800",
            "driver/common/litenpu_runner.c:2802-2852",
            "driver/common/litenpu_runner.c:5561-5574",
            "compiler/lowering_passes.py:1623-1660",
            "demo/baremetal/main.c:1148-1154",
        ],
        metrics={
            "yolov8n_pure_hw_single_seg": bool(yol_c["pure_hw_single_seg"]),
            "yolov8n_direct_in_static_eligible": bool(
                yol_b["driver_analysis"]["direct_io_eligibility"]["direct_in_static_eligible"]
            ),
            "yolov8n_direct_out_static_eligible": bool(
                yol_b["driver_analysis"]["direct_io_eligibility"]["direct_out_static_eligible"]
            ),
            "yolov8n_input_offset": 0,
            "yolov8n_output_offset": 0,
            "yolov8n_l2_input_offset": int(_layer(yol_b, "sp_cv1_40")["in_arena_off"]),
            "yolov8n_l1_output_offset": int(_layer(yol_b, "down_22")["out_arena_off"]),
        },
        recommendation=(
            "Replace the raw offset-matching guards with a def-use/liveness check that proves no later "
            "layer reads the input offset before it is written, and no earlier output at the output "
            "offset is still live when the last layer writes external output; alternatively add a "
            "planner option to pin IO arena offsets so direct eligibility is obvious. Add unit tests "
            "covering L0 input/output offset reuse with pure single-segment graphs and verify BO "
            "zero-copy batch on yolov8n."
        ),
        tags=["direct-io", "zero-copy", "arena-offset", "eligibility", "yolov8n", "shared"],
    ))

    # CNN-08 ------------------------------------------------------------------------------------
    findings.append(make_finding(
        finding_id="CNN-08",
        title="ORT/ET adapters pass LOGICAL FP32 views, forcing 5-6 layout/quant/staging copy passes per call",
        layer="runtime_adapter_code",
        component="onnxruntime",
        stack="linux",
        path_relevance="linux",
        necessity="should_fix",
        criticality="high",
        model="resnet18,mobilenetv3_small,yolov8n",
        family="CNN",
        config="baseline",
        summary=(
            "Both framework adapters fill tensor views with layout=LOGICAL and let the model's FP32 "
            "QDQ boundary flow through session staging: 5 copy passes for resnet18/mobilenetv3_small "
            "(input FP32 layout transpose, quantize, staging->arena; output arena->staging, dequantize) "
            "and 6 for yolov8n (adds NHWC->NCHW FP32 unpack for the 4-D output). Adapter/session also "
            "lack zero-copy BO bindings (no IOBinding/BO path), so every call double-copies input and "
            "output between staging and runner arena."
        ),
        evidence=[
            f"boundary_io: resnet18 copy_passes={res_ad['boundary_io']['estimated_copy_pass_count']} "
            f"bytes={res_ad['boundary_io']['estimated_copy_bytes_total']} layout in/out="
            f"{res_ad['boundary_io']['layout_transpose']['input_count']}/"
            f"{res_ad['boundary_io']['layout_transpose']['output_count']} "
            f"quant/dequant={res_ad['boundary_io']['fp32_boundary']['quantize_inputs']}/"
            f"{res_ad['boundary_io']['fp32_boundary']['dequantize_outputs']}",
            f"mobilenetv3_small: copy_passes={mob_ad['boundary_io']['estimated_copy_pass_count']} "
            f"bytes={mob_ad['boundary_io']['estimated_copy_bytes_total']} layout in/out="
            f"{mob_ad['boundary_io']['layout_transpose']['input_count']}/"
            f"{mob_ad['boundary_io']['layout_transpose']['output_count']}",
            f"yolov8n: copy_passes={yol_ad['boundary_io']['estimated_copy_pass_count']} "
            f"bytes={yol_ad['boundary_io']['estimated_copy_bytes_total']} layout in/out="
            f"{yol_ad['boundary_io']['layout_transpose']['input_count']}/"
            f"{yol_ad['boundary_io']['layout_transpose']['output_count']}; staged bytes include "
            f"input {yol_c['input_bytes']} B + output {yol_c['output_bytes']} B FP32 expansions",
            f"host mock probe logical_fp32 mode: resnet18 boundary other={_probe_derived(res_b).get('other_session_boundary_wall_ns')} ns, "
            f"quant={_probe_derived(res_b).get('quantize_fp32_wall_ns')} ns of runner={_probe_derived(res_b).get('runner_execution_wall_ns')} ns; "
            f"yolov8n dequant={_probe_derived(yol_b).get('dequantize_fp32_wall_ns')} ns "
            f"(host-only timings; IO sizes are tiny proxies)",
            "adapters/onnxruntime/litenpu_ort_custom_op.c:716 view->layout=LOGICAL; "
            "adapters/executorch/litenpu_et_backend.cpp:462 views[i].layout=LOGICAL; "
            "driver/common/litenpu_session.c:1197-1237 sess_detect_layout_xform; 2102-2142 quantize; "
            "2246-2294 dequantize/unpack",
        ],
        locations=[
            "adapters/onnxruntime/litenpu_ort_custom_op.c:716",
            "adapters/executorch/litenpu_et_backend.cpp:462",
            "driver/common/litenpu_session.c:1197-1237",
            "driver/common/litenpu_session.c:2102-2142",
            "driver/common/litenpu_session.c:2246-2294",
        ],
        metrics={
            "resnet18_copy_passes": int(res_ad["boundary_io"]["estimated_copy_pass_count"]),
            "resnet18_copy_bytes": int(res_ad["boundary_io"]["estimated_copy_bytes_total"]),
            "mobilenetv3_small_copy_passes": int(mob_ad["boundary_io"]["estimated_copy_pass_count"]),
            "mobilenetv3_small_copy_bytes": int(mob_ad["boundary_io"]["estimated_copy_bytes_total"]),
            "yolov8n_copy_passes": int(yol_ad["boundary_io"]["estimated_copy_pass_count"]),
            "yolov8n_copy_bytes": int(yol_ad["boundary_io"]["estimated_copy_bytes_total"]),
            "layout_transpose_inputs": int(yol_ad["boundary_io"]["layout_transpose"]["input_count"]),
            "layout_transpose_outputs": int(yol_ad["boundary_io"]["layout_transpose"]["output_count"]),
            "fp32_quantize_inputs": int(yol_ad["boundary_io"]["fp32_boundary"]["quantize_inputs"]),
            "fp32_dequantize_outputs": int(yol_ad["boundary_io"]["fp32_boundary"]["dequantize_outputs"]),
        },
        recommendation=(
            "Expose RAW/NHWC INT8 zero-copy BO views (or at least always-NHWC adapter tensors) and add "
            "an IOBinding/BO path so adapters avoid session staging copies. Fuse NCHW->NHWC transpose "
            "with FP32->INT8 quantization (and output dequantization with unpack) in the adapter/session, "
            "using vectorized blocked kernels. Add representative-size IO timing (224x224/640x640) "
            "because proxy IO boundaries hide the scaling cost."
        ),
        tags=["adapter", "logical-layout", "fp32-boundary", "copy-passes", "onnxruntime", "executorch"],
    ))

    # CNN-09 ------------------------------------------------------------------------------------
    findings.append(make_finding(
        finding_id="CNN-09",
        title="Session/runner host path uses scalar byte-by-byte layout loops and double staging<->arena copies",
        layer="shared_common_library",
        component="driver/common",
        stack="linux",
        path_relevance="linux",
        necessity="should_fix",
        criticality="medium",
        model="resnet18,mobilenetv3_small,yolov8n",
        family="CNN",
        config="baseline",
        summary=(
            "sess_pack_layout_to_nhwc / sess_unpack_nhwc_to_layout in driver/common/litenpu_session.c "
            "iterate scalar nested loops and copy each element byte-by-byte (a further inner loop over "
            "elem_bytes, so FP32 does 4 byte copies per element). Session input staging is then copied "
            "again into runner arena by runner_prepare_bindings_and_inputs, and runner_copy_out_item "
            "copies arena back to session staging before dequant/unpack. The same helpers are shared "
            "by Linux/ORT/ET sessions; host wall is small on proxy shapes but the byte-scalar loops "
            "scale with real image IO (e.g. 1.23M FP32 elements for 640x640 RGB)."
        ),
        evidence=[
            f"driver/common/litenpu_session.c:1786-1925 nested N/H/W/C loops copy `for b in range(elem_bytes) dst[b]=sp[b]`; "
            f"session.c:2102-2142 calls sess_pack_layout_to_nhwc then litenpu_cpu_quantize_f32; "
            f"session.c:2246-2294 calls litenpu_cpu_dequantize_f32 then sess_unpack_nhwc_to_layout",
            f"driver/common/litenpu_runner.c:5018-5024 memcpy host staging -> arena input; 5074 memcpy arena -> host staging output",
            f"resnet18 proxy boundary bytes: layout_in={res_ad['boundary_io']['estimated_copy_passes'][0]['bytes']} B, "
            f"quant_in={res_ad['boundary_io']['estimated_copy_passes'][1]['bytes']} B, "
            f"total_copy_bytes={res_ad['boundary_io']['estimated_copy_bytes_total']} B",
            f"yolov8n proxy: layout_in={yol_ad['boundary_io']['estimated_copy_passes'][0]['bytes']} B, "
            f"total_copy_bytes={yol_ad['boundary_io']['estimated_copy_bytes_total']} B; "
            f"host probe other_boundary={_probe_derived(yol_b).get('other_session_boundary_wall_ns')} ns "
            f"of session_run={_probe_derived(yol_b).get('session_run_wall_ns')} ns (host-only, tiny proxy)",
            f"quantize/dequantize scalar loops: driver/common/litenpu_cpu_fallback.c:621-699 per-element divide/multiply",
            "source pattern audit hits: session_layout_transpose_scalar_loops=2, session_staging_buffer_cache=29, "
            "runner_input_memcpy_to_arena=2, runner_output_copy_from_arena=1",
        ],
        locations=[
            "driver/common/litenpu_session.c:1786-1925",
            "driver/common/litenpu_session.c:2102-2142",
            "driver/common/litenpu_session.c:2246-2294",
            "driver/common/litenpu_runner.c:5018-5074",
            "driver/common/litenpu_cpu_fallback.c:621-699",
        ],
        metrics={
            "resnet18_total_copy_bytes": int(res_ad["boundary_io"]["estimated_copy_bytes_total"]),
            "mobilenetv3_small_total_copy_bytes": int(mob_ad["boundary_io"]["estimated_copy_bytes_total"]),
            "yolov8n_total_copy_bytes": int(yol_ad["boundary_io"]["estimated_copy_bytes_total"]),
            "resnet18_probe_other_boundary_ns": int(_probe_derived(res_b).get("other_session_boundary_wall_ns", 0)),
            "yolov8n_probe_other_boundary_ns": int(_probe_derived(yol_b).get("other_session_boundary_wall_ns", 0)),
            "quantize_dequantize_scalar": True,
        },
        recommendation=(
            "Replace byte-scalar transpose/unpack with blocked/vectorized NCHW<->NHWC kernels and fuse "
            "quantization/dequantization into the same pass (one read + one write). Remove the staging -> "
            "arena -> staging double copy for adapter host views by writing directly into a pinned arena "
            "view or using bo-aware views; keep shape-cache fast paths."
        ),
        tags=["session", "layout-transpose", "scalar-loops", "double-copy", "host-boundary"],
    ))

    # CNN-10 ------------------------------------------------------------------------------------
    dis_counts = {}
    for label, p in (("resnet18", res_b), ("mobilenetv3_small", mob_b), ("yolov8n", yol_b)):
        pr = p["adapter_analysis"]["partitioners"]["policies"]
        dis_counts[label] = (
            pr["disabled"]["custom_subgraphs"],
            pr["disabled"]["remaining_cpu_nodes_count"],
            pr["auto_cpu"]["custom_subgraphs"],
            pr["auto_cpu"]["delegated_nodes_estimate"],
        )
    findings.append(make_finding(
        finding_id="CNN-10",
        title="ORT default 'disabled' fallback policy delegates zero subgraphs for CNN graphs with compiler CPU layers",
        layer="runtime_adapter_code",
        component="onnxruntime",
        stack="linux",
        path_relevance="linux",
        necessity="should_fix",
        criticality="high",
        model="resnet18,mobilenetv3_small,yolov8n",
        family="CNN",
        config="baseline",
        summary=(
            "Both adapters default fallback_policy to disabled and ep_partitioner rejects a candidate "
            "subgraph if the compiled package contains any non-HW_ACCELERATED layer outside a tiny "
            "boundary-op allowlist (_BOUNDARY_PASS_OPS: NOP/FLATTEN_RESHAPE/QUANTIZE_INPUT/"
            "DEQUANTIZE_OUTPUT). The compiler-inserted entry_ch_align_pad PAD is not in that allowlist, "
            "so resnet18, mobilenetv3_small and sensitivity yolov8n compile to one cluster that is "
            "rejected wholesale (0 custom subgraphs, all nodes left on CPU). Only yolov8n baseline "
            "(no CPU layers) delegates 1 subgraph; auto_cpu delegates 1 subgraph for all."
        ),
        evidence=[
            f"resnet18 baseline disabled: subgraphs={_resn('disabled_subgraphs', res_ad)}, "
            f"delegated={_resn('ort_disabled_delegated_nodes_estimate', res_ad)}, remaining_cpu_nodes={_resn('ort_disabled_remaining_cpu_nodes', res_ad)}; "
            f"auto_cpu: subgraphs={dis_counts['resnet18'][2]}, delegated={dis_counts['resnet18'][3]}",
            f"mobilenetv3_small baseline disabled: subgraphs={_resn('disabled_subgraphs', mob_ad)}, "
            f"delegated={_resn('ort_disabled_delegated_nodes_estimate', mob_ad)}, remaining_cpu_nodes={_resn('ort_disabled_remaining_cpu_nodes', mob_ad)}; "
            f"auto_cpu: subgraphs={dis_counts['mobilenetv3_small'][2]}, delegated={dis_counts['mobilenetv3_small'][3]}",
            f"yolov8n baseline disabled: subgraphs={_resn('disabled_subgraphs', yol_ad)}, "
            f"delegated={_resn('ort_disabled_delegated_nodes_estimate', yol_ad)}; "
            f"yolov8n sensitivity disabled: subgraphs={yol_s_ad['partitioners']['policies']['disabled']['custom_subgraphs']}, "
            f"remaining_cpu_nodes={yol_s_ad['partitioners']['policies']['disabled']['remaining_cpu_nodes_count']}",
            "driver compiler layer blockers for disabled policy: resnet18 L0 entry_ch_align_pad PAD (cpu); "
            "mobilenetv3 L0 entry_ch_align_pad PAD (cpu); yolov8n sensitivity L0 entry_ch_align_pad PAD (cpu)",
            "adapters/onnxruntime/ep_partitioner.py:37-45 _BOUNDARY_PASS_OPS excludes PAD; 359-369 rejects "
            "compiled subgraph with any non-HW layer not in allowlist; litenpu_ort_custom_op.c:506 default "
            "LITENPU_FALLBACK_DISABLED; executorch/litenpu_et_backend.cpp:161 default disabled",
            f"disabled-policy node rejection reasons: resnet18={res_ad['partitioners']['policies']['disabled']['predicate_rejected_by_reason']}",
        ],
        locations=[
            "adapters/onnxruntime/ep_partitioner.py:37-45",
            "adapters/onnxruntime/ep_partitioner.py:359-369",
            "adapters/onnxruntime/litenpu_ort_custom_op.c:506",
            "adapters/executorch/litenpu_et_backend.cpp:161",
            "compiler/lowering_passes.py:402-500",
        ],
        metrics={
            "resnet18_disabled_subgraphs": int(dis_counts["resnet18"][0]),
            "resnet18_disabled_remaining_cpu_nodes": int(dis_counts["resnet18"][1]),
            "resnet18_auto_cpu_subgraphs": int(dis_counts["resnet18"][2]),
            "mobilenetv3_small_disabled_subgraphs": int(dis_counts["mobilenetv3_small"][0]),
            "mobilenetv3_small_disabled_remaining_cpu_nodes": int(dis_counts["mobilenetv3_small"][1]),
            "yolov8n_baseline_disabled_subgraphs": int(dis_counts["yolov8n"][0]),
            "yolov8n_sensitivity_disabled_subgraphs": int(
                yol_s_ad["partitioners"]["policies"]["disabled"]["custom_subgraphs"]
            ),
            "disabled_policy_is_default": True,
        },
        recommendation=(
            "Either default the adapters to auto_cpu, or make the partitioner split clusters around "
            "non-delegatable boundary ops (so entry PAD runs as a host node and the rest of the graph is "
            "delegated as a LiteNPUSubgraph) instead of rejecting the entire cluster. Once CNN-01 removes "
            "the compiler CPU PAD, disabled policy should delegate the full graph; add adapter tests for "
            "resnet18/mobilenetv3_small/yolov8n."
        ),
        tags=["adapter", "disabled-policy", "partitioner", "cpu-boundary", "onnxruntime", "executorch"],
    ))

    # CNN-11 ------------------------------------------------------------------------------------
    findings.append(make_finding(
        finding_id="CNN-11",
        title="ExecuTorch/ORT adapter execute path is single-sample with per-call mutex/vector allocation",
        layer="runtime_adapter_code",
        component="executorch",
        stack="linux",
        path_relevance="linux",
        necessity="optional",
        criticality="low",
        model="resnet18,mobilenetv3_small,yolov8n",
        family="CNN",
        config="baseline",
        summary=(
            "The ExecuTorch backend allocates std::vector<litenpu_tensor_view_t> per delegate_execute "
            "and locks the handle mutex for each call; the ORT custom-op kernel locks its mutex and "
            "invokes single-sample litenpu_session_run. This is host-side per-call overhead, small "
            "relative to mock runner execution on the tiny proxies, but it prevents batch API use and "
            "adds allocator/lock jitter on deployed host loops."
        ),
        evidence=[
            "adapters/executorch/litenpu_et_backend.cpp:274-275 std::vector<c_ins/c_outs> per execute; "
            "250/268 MutexGuard lock(handle->mu); 291 litenpu_delegate_execute",
            "adapters/onnxruntime/litenpu_ort_custom_op.c:242-243 pthread_mutex_lock(&kernel->mu) then "
            "litenpu_session_run; source pattern audit hits et_per_execute_vector_alloc=2, "
            "et_handle_mutex_guard=3, ort_kernel_mutex_guard=1, ort_single_sample_session_run=1",
            f"host mock driver probe mode={_probe(res_b).get('mode')} session_run={_probe_derived(res_b).get('session_run_wall_ns')} ns "
            f"resnet18 (host-only) vs runner={_probe_derived(res_b).get('runner_execution_wall_ns')} ns",
        ],
        locations=[
            "adapters/executorch/litenpu_et_backend.cpp:250-292",
            "adapters/executorch/litenpu_et_backend.cpp:274-275",
            "adapters/onnxruntime/litenpu_ort_custom_op.c:242-243",
        ],
        metrics={
            "et_per_execute_vector_allocs": 2,
            "et_handle_mutex_guards": 3,
            "ort_mutex_guard": 1,
            "batch_api_used": False,
        },
        recommendation=(
            "Preallocate/hold stack or session-owned tensor view arrays on the handle, lock once per "
            "batch/frame group, and wire the adapter to session run_batch/BO APIs when the model is "
            "pure-HW single-segment; measure on real host workloads before prioritizing."
        ),
        tags=["adapter", "executorch", "onnxruntime", "host-overhead", "low-priority"],
    ))

    # CNN-12 ------------------------------------------------------------------------------------
    findings.append(make_finding(
        finding_id="CNN-12",
        title="Linux kernel driver pays per-step submit/wait ioctls and per-submit fence allocations; non-pure plans lose submit-batch group fences",
        layer="kernel_driver",
        component="driver/kernel",
        stack="linux",
        path_relevance="linux",
        necessity="should_fix",
        criticality="medium",
        model="resnet18,mobilenetv3_small,yolov8n",
        family="CNN",
        config="baseline",
        summary=(
            "Each model step is one NPU_IOC_SUBMIT ioctl plus one NPU_IOC_WAIT ioctl. The kernel allocates "
            "a fence entry (kzalloc) and optional kvcalloc hardware fence array per submit, copies "
            "bindings from user, and on wait polls/waits on irq_wq then runs per-BO finish_for_cpu sync. "
            "The batch group-fence path (NPU_IOC_SUBMIT_BATCH) is only reached by session when the plan "
            "is pure_hw_single_seg; non-pure CNN plans (resnet18 3 steps, mobilenetv3 8 steps, yolov8n "
            "sensitivity 10 steps) submit/ wait per step and session run_batch degrades to W=1 per-item "
            "sync. yolov8n baseline 1 step is the only plan with 1 submit+wait."
        ),
        evidence=[
            f"steps/submissions: resnet18 baseline {res_c['num_steps']}/{_m(res_b, 'compile.hw_submission_estimate')}; "
            f"mobilenetv3 baseline {mob_c['num_steps']}/{_m(mob_b, 'compile.hw_submission_estimate')}; "
            f"resnet18 sensitivity {res_cs['num_steps']}/{_m(res_s, 'compile.hw_submission_estimate')}; "
            f"mobilenetv3 sensitivity {mob_cs['num_steps']}/{_m(mob_s, 'compile.hw_submission_estimate')}; "
            f"yolov8n sensitivity {yol_cs['num_steps']}/{_m(yol_s, 'compile.hw_submission_estimate')}; "
            f"yolov8n baseline {yol_c['num_steps']}/{_m(yol_b, 'compile.hw_submission_estimate')}",
            "driver/kernel/core/npu_queue.c:802-860 NPU_IOC_SUBMIT allocates fence entry + items and copies bindings; "
            "878-1078 NPU_IOC_SUBMIT_BATCH; 1122-1228 NPU_IOC_WAIT wait_event_interruptible_timeout loop and "
            "npu_finish_fence_cpu_sync per BO ref (1085-1121); 725-775 npu_submit_graph_repeat submits each repeat",
            f"driver/common/litenpu_session.c:2893-2957 submit_batch_ext fast path gated on pure_hw_single_seg; "
            f"non-pure else path at 3030-3090 uses per-item sess_run_async_impl + litenpu_session_wait with W=1",
            "driver/backends/backend_npu_dev.c:967-1017 single NPU_IOC_SUBMIT per graph, 1257-1295 NPU_IOC_WAIT",
        ],
        locations=[
            "driver/kernel/core/npu_queue.c:725-1078",
            "driver/kernel/core/npu_queue.c:1085-1228",
            "driver/common/litenpu_session.c:2873-3090",
            "driver/backends/backend_npu_dev.c:967-1090",
        ],
        metrics={
            "resnet18_baseline_steps": int(res_c["num_steps"]),
            "resnet18_baseline_submissions": int(_m(res_b, "compile.hw_submission_estimate")),
            "mobilenetv3_small_baseline_steps": int(mob_c["num_steps"]),
            "mobilenetv3_small_baseline_submissions": int(_m(mob_b, "compile.hw_submission_estimate")),
            "yolov8n_sensitivity_steps": int(yol_cs["num_steps"]),
            "yolov8n_sensitivity_submissions": int(_m(yol_s, "compile.hw_submission_estimate")),
            "yolov8n_baseline_steps": int(yol_c["num_steps"]),
            "pure_hw_single_seg_batch_gate": True,
        },
        recommendation=(
            "Support multi-step graph submission/group-fence batching from session/runner (or a chain/"
            "deferred fence across steps) so non-pure plans avoid per-step submit+wait syscalls; reuse "
            "fence entries/scratch in the kernel instead of per-submit kzalloc/kvcalloc; reduce per-step "
            "BO syncs. This is Linux-only and model-step-count dependent."
        ),
        tags=["kernel-driver", "ioctl", "fence", "submit-batch", "linux-only", "model-steps"],
    ))

    # CNN-13 ------------------------------------------------------------------------------------
    findings.append(make_finding(
        finding_id="CNN-13",
        title="Linux npu-dev backend serializes binding packing and heap-allocates batch submit arrays per call",
        layer="linux_specific_library",
        component="driver/backends_linux",
        stack="linux",
        path_relevance="linux",
        necessity="should_fix",
        criticality="medium",
        model="resnet18,mobilenetv3_small,yolov8n",
        family="CNN",
        config="baseline",
        summary=(
            "backend_npu_dev.c npu_dev_pack_bindings takes ctx->lock and walks a linear BO table per "
            "space on every submit; npu_dev_submit_batch_ext calloc's submissions and all binding "
            "arrays per batch, and BO sync/query/submit/wait each perform ioctl syscalls. For "
            "non-pure plans session batch falls back to W=1 per-item submit/wait (no submit_batch), "
            "while pure yolov8n still pays calloc/mutex overhead per batch call."
        ),
        evidence=[
            "driver/backends/backend_npu_dev.c:902-965 npu_dev_pack_bindings locks ctx->lock and calls "
            "npu_dev_lookup_bo_size_locked per binding; 1019-1090 calloc(subs) + calloc(all_binds) + "
            "NPU_IOC_SUBMIT_BATCH per call; 722-770 NPU_IOC_BO_SYNC ioctl; 1003-1008 NPU_IOC_SUBMIT ioctl; "
            "1257-1295 NPU_IOC_WAIT ioctl",
            f"host mock driver probe bo_sync_calls per 2 runs: resnet18={res_wrap['bo_sync_calls']}, "
            f"mobilenetv3={mob_wrap['bo_sync_calls']}, yolov8n={yol_wrap['bo_sync_calls']}; "
            f"session run_batch fastpath only yolo baseline={yol_b['driver_analysis']['session_boundary']['run_batch_fastpath_eligible']}",
            "driver/common/litenpu_session.c:2047-2142 passes host staging pointers without BO for LOGICAL/FP32 adapter views, so runner falls back to staging memcpy rather than bo_opt",
        ],
        locations=[
            "driver/backends/backend_npu_dev.c:902-965",
            "driver/backends/backend_npu_dev.c:967-1090",
            "driver/backends/backend_npu_dev.c:722-770",
            "driver/backends/backend_npu_dev.c:1257-1295",
        ],
        metrics={
            "resnet18_baseline_steps": int(res_c["num_steps"]),
            "mobilenetv3_small_baseline_steps": int(mob_c["num_steps"]),
            "yolov8n_baseline_steps": int(yol_c["num_steps"]),
            "bo_sync_calls_2runs_resnet18": int(res_wrap["bo_sync_calls"]),
            "bo_sync_calls_2runs_mobilenetv3": int(mob_wrap["bo_sync_calls"]),
            "bo_sync_calls_2runs_yolov8n": int(yol_wrap["bo_sync_calls"]),
            "batch_heap_allocs_per_call": 2,
        },
        recommendation=(
            "Use stack/static scratch for small binding/submit arrays (NPU_UAPI_MAX_BINDINGS is bounded), "
            "avoid ctx->lock on hot single-threaded submit paths or cache resolved BO handles, and batch "
            "BO_SYNC/query per step. Combine with multi-step group-fence support in driver/common and kernel."
        ),
        tags=["linux-backend", "ioctl", "binding-packing", "heap-alloc", "linux-only"],
    ))

    # CNN-14 ------------------------------------------------------------------------------------
    findings.append(make_finding(
        finding_id="CNN-14",
        title="Runner flushes the entire arena BO at every CPU/hybrid boundary instead of using range sync",
        layer="shared_common_library",
        component="driver/common",
        stack="shared",
        path_relevance="shared",
        necessity="should_fix",
        criticality="high",
        model="resnet18,mobilenetv3_small,yolov8n",
        family="CNN",
        config="baseline",
        summary=(
            "runner_flush_cpu_dirty/runner_flush_hw_dirty call litenpu_bo_sync(arena_bo) which syncs the "
            "whole arena allocation (and onchip fallback BO), not just live ranges, even though "
            "litenpu_bo_sync_range exists. The number of syncs scales with CPU + hybrid steps + output "
            "copy; on Linux each sync is an NPU_IOC_BO_SYNC ioctl per BO, and on bare-metal each is a "
            "full cache maintenance call. Models with entry PAD/hybrid layers pay this at every boundary."
        ),
        evidence=[
            "driver/common/litenpu_runner.c:2424-2478 runner_flush_arena_cpu_dirty/hw_dirty call "
            "runner_sync_bo_if_host(arena_bo) -> litenpu_bo_sync (full BO); litenpu_bo.c:1399-1412 exposes "
            "litenpu_bo_sync_range but runner uses full sync; runner.c:4740/4759/4823/4860 hybrid boundary "
            "flushes; 5176/5192/5209/5232 step boundary flushes",
            f"c_sw cache_sync_count: resnet18 baseline={res_ps['cache_sync_count']}, "
            f"mobilenetv3 baseline={mob_ps['cache_sync_count']}, yolov8n baseline={yol_ps['cache_sync_count']}, "
            f"resnet18 sensitivity={_phase(res_s, 'c_sw_runtime')['stats']['cache_sync_count']}, "
            f"mobilenetv3 sensitivity={mob_s_ps['cache_sync_count']}, yolov8n sensitivity={yol_s_ps['cache_sync_count']}",
            f"host mock bo_sync calls per 2 runs: resnet18={res_wrap['bo_sync_calls']}, "
            f"mobilenetv3={mob_wrap['bo_sync_calls']}, yolov8n baseline={yol_wrap['bo_sync_calls']}; "
            f"host-only probe wall (mock://, not silicon) runner_run={_bm(res_b)['host_runner_probe']['timings_host_only_ms']['runner_run']} ms "
            f"resnet18, {_bm(mob_b)['host_runner_probe']['timings_host_only_ms']['runner_run']} ms mobilenetv3",
            f"arena sizes baseline: resnet18={res_c['arena_bytes']} B, mobilenetv3={mob_c['arena_bytes']} B, "
            f"yolov8n={yol_c['arena_bytes']} B; sensitivity mobile={mob_cs['arena_bytes']} B",
        ],
        locations=[
            "driver/common/litenpu_runner.c:2424-2478",
            "driver/common/litenpu_runner.c:4700-4885",
            "driver/common/litenpu_runner.c:5170-5235",
            "driver/common/litenpu_bo.c:1346-1412",
        ],
        metrics={
            "resnet18_c_sw_cache_sync_count": int(res_ps["cache_sync_count"]),
            "mobilenetv3_baseline_c_sw_cache_sync_count": int(mob_ps["cache_sync_count"]),
            "yolov8n_baseline_c_sw_cache_sync_count": int(yol_ps["cache_sync_count"]),
            "yolov8n_sensitivity_c_sw_cache_sync_count": int(yol_s_ps["cache_sync_count"]),
            "resnet18_host_bo_sync_calls_2runs": int(res_wrap["bo_sync_calls"]),
            "mobilenetv3_host_bo_sync_calls_2runs": int(mob_wrap["bo_sync_calls"]),
            "resnet18_arena_bytes": int(res_c["arena_bytes"]),
            "mobilenetv3_arena_bytes": int(mob_c["arena_bytes"]),
            "yolov8n_arena_bytes": int(yol_c["arena_bytes"]),
        },
        recommendation=(
            "Use litenpu_bo_sync_range over exact live boundary spans (or a single arena-range sync per "
            "step), avoid syncing onchip fallback BOs when unused, and coalesce adjacent boundaries. On "
            "Linux this reduces NPU_IOC_BO_SYNC ioctls; on bare-metal it enables range-aware cache "
            "maintenance. Measure with realistic arena/IO sizes."
        ),
        tags=["sync", "arena", "cache-maintenance", "bo-sync", "boundary", "shared"],
    ))

    # CNN-15 ------------------------------------------------------------------------------------
    findings.append(make_finding(
        finding_id="CNN-15",
        title="Bare-metal backend bm_mem_sync64 ignores byte range and flushes full CPU D-cache/L2 per sync",
        layer="baremetal_specific_code",
        component="driver/backends_baremetal",
        stack="baremetal",
        path_relevance="baremetal_main",
        necessity="should_fix",
        criticality="medium",
        model="resnet18,mobilenetv3_small,yolov8n",
        family="CNN",
        config="baseline",
        summary=(
            "backend_baremetal.c bm_mem_sync64 ignores dev_addr/host_ptr/size and performs full "
            "flush_cpu_dcache() (and flush_l2_cache() whenever CONFIG_L2_SIZE>0) plus fence on every "
            "sync direction. runner boundary syncs call this for arena and onchip fallback BOs, so "
            "cost scales with CPU/hybrid steps and is paid regardless of tiny transferred ranges. "
            "With CONFIG_L2_SIZE>0 bare-metal main also disables its zero_copy_coherent gate, making "
            "the shell always take the staged/cache-sync path."
        ),
        evidence=[
            "driver/backends/backend_baremetal.c:425-454 bm_mem_sync64 ignores range args and calls "
            "flush_cpu_dcache()/flush_l2_cache() + bm_memory_fence()",
            "demo/baremetal/main.c:1148-1154 zero_copy_coherent=false when CONFIG_L2_SIZE>0; "
            "default xc7k70t_litenpu_baremetal l2_size=0 but --l2-size is supported",
            f"boundary counts: resnet18 baseline {res_c['num_steps']} steps/{res_c['hybrid_layers']} hybrid; "
            f"mobilenetv3 baseline {mob_c['num_steps']} steps/{mob_c['hybrid_layers']} hybrid; "
            f"yolov8n sensitivity {yol_cs['num_steps']} steps/{yol_cs['cpu_fallback_layers']} cpu/{yol_cs['hybrid_layers']} hybrid",
            "driver/common/litenpu_runner.c:2433/2456 sync arena BO full size; 2438/2461 also sync onchip fallback BO; "
            "litenpu_bo.host_ptr present for DDR arena -> backend sync always invoked",
        ],
        locations=[
            "driver/backends/backend_baremetal.c:425-454",
            "driver/backends/backend_baremetal.c:439-451",
            "driver/common/litenpu_runner.c:2424-2478",
            "demo/baremetal/main.c:1148-1154",
        ],
        metrics={
            "resnet18_baseline_steps": int(res_c["num_steps"]),
            "mobilenetv3_small_baseline_steps": int(mob_c["num_steps"]),
            "mobilenetv3_small_sensitivity_steps": int(mob_cs["num_steps"]),
            "yolov8n_sensitivity_steps": int(yol_cs["num_steps"]),
            "l2_depth_conditional": True,
            "default_l2_size": 0,
        },
        recommendation=(
            "Implement range-aware D-cache/L2 maintenance (or use uncached/non-coherent DMA regions) in "
            "bm_mem_sync64; where the CPU has no D-cache or L2, compile the flush to a fence only. "
            "Re-enable/verify coherent zero-copy on L2-enabled configs after invalidation protocol is "
            "tested on hardware. This is bare-metal only."
        ),
        tags=["baremetal-backend", "cache-sync", "full-flush", "l2", "baremetal-only"],
    ))

    # CNN-16 ------------------------------------------------------------------------------------
    findings.append(make_finding(
        finding_id="CNN-16",
        title="Current bare-metal main batch bridge never reaches runner zero-copy for any baseline CNN model",
        layer="baremetal_specific_code",
        component="baremetal_main",
        stack="baremetal",
        path_relevance="baremetal_main",
        necessity="should_fix",
        criticality="medium",
        model="resnet18,mobilenetv3_small,yolov8n",
        family="CNN",
        config="baseline",
        summary=(
            "demo/baremetal/main.c Phase 3 computes zero_copy_coherent = pure_hw_single_seg && 64B-aligned "
            "strides (false for resnet18/mobilenetv3_small because of entry PAD/hybrid layers), and even "
            "for pure yolov8n runner_run_batch_bo's zero_copy requires can_direct_in && can_direct_out, "
            "which fails on arena offset reuse (CNN-07). Consequently resnet18/mobilenetv3 take the "
            "per-frame runner_run_multi else branch and yolov8n takes the staged pure_hw_1seg branch; "
            "no baseline CNN model gets the BO zero-copy path. Phase 1 POST self-test also runs "
            "unconditionally before model load, adding boot latency."
        ),
        evidence=[
            f"main.c:1148-1154 zero_copy_coherent requires litenpu_runner_is_pure_hw_single_seg; "
            f"resnet18 pure={res_c['pure_hw_single_seg']} steps={res_c['num_steps']}, "
            f"mobilenetv3 pure={mob_c['pure_hw_single_seg']} steps={mob_c['num_steps']}, "
            f"yolov8n pure={yol_c['pure_hw_single_seg']}",
            f"yolov8n direct_in={yol_b['driver_analysis']['direct_io_eligibility']['direct_in_static_eligible']} "
            f"direct_out={yol_b['driver_analysis']['direct_io_eligibility']['direct_out_static_eligible']}; "
            f"runner_run_batch_bo zero_copy condition runner.c:5563-5574 requires both",
            f"host mock batch probe: resnet18 runner_run_batch_bo={_bm(res_b)['host_runner_probe']['timings_host_only_ms']['runner_run_batch_bo']} ms "
            f"(2 frames, batch stats hw_cycles={_bm(res_b)['host_runner_probe']['batch']['stats']['hw_cycles']}); "
            f"mobilenetv3={_bm(mob_b)['host_runner_probe']['timings_host_only_ms']['runner_run_batch_bo']} ms "
            f"(2 frames, hw_cycles={_bm(mob_b)['host_runner_probe']['batch']['stats']['hw_cycles']}); "
            f"yolov8n={_bm(yol_b)['host_runner_probe']['timings_host_only_ms']['runner_run_batch_bo']} ms "
            f"(2 frames, hw_cycles={_bm(yol_b)['host_runner_probe']['batch']['stats']['hw_cycles']})",
            "demo/baremetal/main.c:647 unconditionally runs litenpu_demo_run_all POST self-test; "
            "main.c:1058-1340 allocates 2 ping-pong BO slots, waits doorbell IRQ/WFI, calls run_batch_bo, "
            "computes WB checksum, syncs BOs, waits batches_completed; main.c bytes=55962, .bss<=2MiB assert",
            f"static pools: scheduler_pool_bytes={_bm(res_b)['host_runner_probe']['static_profile']['scheduler_pool_bytes']} "
            f"(<=16KiB={_bm(res_b)['host_runner_probe']['static_profile']['scheduler_pool_within_16k']}), "
            f"cross_compile_ok={_bm(res_b)['cross_compile_audit']['available'] and _bm(res_b)['cross_compile_audit']['zero_heap_and_freestanding_ok']} (objects={_bm(res_b)['cross_compile_audit']['compiled_objects']}/{_bm(res_b)['cross_compile_audit']['source_count']}), freestanding_lint_ok={_bm(res_b)['static_audit']['freestanding_lint']['ok']}",
        ],
        locations=[
            "demo/baremetal/main.c:647",
            "demo/baremetal/main.c:1048-1225",
            "demo/baremetal/main.c:1289-1352",
            "driver/common/litenpu_runner.c:5513-5830",
        ],
        metrics={
            "resnet18_baseline_zero_copy_gate": False,
            "mobilenetv3_small_baseline_zero_copy_gate": False,
            "yolov8n_baseline_zero_copy_gate": True,
            "yolov8n_baseline_direct_io_eligible": False,
            "resnet18_batch_bo_wall_ms_host_only": float(
                _bm(res_b)["host_runner_probe"]["timings_host_only_ms"]["runner_run_batch_bo"]
            ),
            "mobilenetv3_batch_bo_wall_ms_host_only": float(
                _bm(mob_b)["host_runner_probe"]["timings_host_only_ms"]["runner_run_batch_bo"]
            ),
            "yolov8n_batch_bo_wall_ms_host_only": float(
                _bm(yol_b)["host_runner_probe"]["timings_host_only_ms"]["runner_run_batch_bo"]
            ),
            "post_selftest_unconditional": True,
            "main_c_bytes": 55962,
            "scheduler_pool_bytes": 9792,
        },
        recommendation=(
            "Gate the Phase 1 POST demo suite behind a compile-time/telemetry flag for production "
            "firmware, and combine the fast-path fixes (CNN-01/02/06/07) so run_batch_bo uses BO "
            "zero-copy on pure-HW plans. Add per-batch timing breakdown (submit/wait/sync/copy) in the "
            "bridge and validate with L2-enabled and L2-disabled configurations."
        ),
        tags=["baremetal-main", "wishbone-bridge", "zero-copy", "batch", "post-selftest", "baremetal-only"],
    ))

    # CNN-17 ------------------------------------------------------------------------------------
    findings.append(make_finding(
        finding_id="CNN-17",
        title="Tile padding inflates M=1 SE/FC/head layers 21x-82x; sensitivity 32-wide tiles almost double padded ops",
        layer="compiler_rtl_adjacent",
        component="compiler",
        stack="shared",
        path_relevance="shared",
        necessity="should_fix",
        criticality="medium",
        model="resnet18,mobilenetv3_small,yolov8n",
        family="CNN",
        config="baseline",
        summary=(
            "Output-stationary tile geometry pads every GEMM/CONV to tile_m/tile_n/tile_k. M=1 1x1 SE "
            "FC and GAP->head layers become M=16 and N/K padded, yielding 21x-82x padded/logical op "
            "ratios (e.g. mobile b0_se_fc 32x, b1/b3_se_fc 21.3x, head_fc 25.6x; resnet head 30.7x; "
            "sensitivity SE FCs 56.9-64x and resnet head 81.9x). Overall padded ratio is 1.42/1.17/1.06 "
            "baseline and 2.22/1.95/2.11 sensitivity; sensitivity halves tile descriptors and c_sw "
            "simulated cycles but increases padded MACs 1.9x-2.2x and shifts work into CPU fallbacks "
            "(CONCAT/compact/im2col)."
        ),
        evidence=[
            "mobilenetv3_small baseline M=1 layers: " + "; ".join(
                f"L{ly['index']} {ly['name']} logical={ly['logical_ops']} padded={ly['padded_ops']} ratio={ly['padded_ratio']:.2f}"
                for ly in [
                    _layer(mob_b, "b0_se_fc1_52"), _layer(mob_b, "b0_se_fc2_64"),
                    _layer(mob_b, "b1_se_fc1_130"), _layer(mob_b, "b1_se_fc2_142"),
                    _layer(mob_b, "b3_se_fc1_250"), _layer(mob_b, "b3_se_fc2_262"),
                    _layer(mob_b, "head_fc_310"),
                ]
            ),
            f"resnet18 head_97 ratio={res_head['padded_ratio']:.2f} (800 -> 24576 ops); "
            f"resnet18 overall padded ratio baseline={res_c['padded_ratio']:.4f} sensitivity={res_cs['padded_ratio']:.4f} "
            f"(logical {res_c['logical_ops_per_inf']}->{res_cs['logical_ops_per_inf']}, padded {res_c['padded_ops_per_inf']}->{res_cs['padded_ops_per_inf']})",
            f"mobilenetv3 overall padded ratio baseline={mob_c['padded_ratio']:.4f} sensitivity={mob_cs['padded_ratio']:.4f}; "
            f"sensitivity b1_se_fc1 ratio={_layer(mob_s, 'b1_se_fc1_130')['padded_ratio']:.2f}, "
            f"head_fc ratio={_layer(mob_s, 'head_fc_310')['padded_ratio']:.2f}",
            f"yolov8n overall padded ratio baseline={yol_c['padded_ratio']:.4f} sensitivity={yol_cs['padded_ratio']:.4f}; "
            f"tile descriptors baseline {res_c['estimated_total_tile_descriptors']}/{mob_c['estimated_total_tile_descriptors']}/{yol_c['estimated_total_tile_descriptors']} "
            f"-> sensitivity {res_cs['estimated_total_tile_descriptors']}/{mob_cs['estimated_total_tile_descriptors']}/{yol_cs['estimated_total_tile_descriptors']}",
            f"c_sw simulated cycles baseline->sensitivity: resnet {res_ps['total_cycles']}->{_phase(res_s, 'c_sw_runtime')['stats']['total_cycles']} (-{(1-_phase(res_s, 'c_sw_runtime')['stats']['total_cycles']/res_ps['total_cycles'])*100:.1f}%), "
            f"mobilenet {mob_ps['total_cycles']}->{mob_s_ps['total_cycles']} (-{(1-mob_s_ps['total_cycles']/mob_ps['total_cycles'])*100:.1f}%), "
            f"yolov8n {yol_ps['total_cycles']}->{yol_s_ps['total_cycles']} (-{(1-yol_s_ps['total_cycles']/yol_ps['total_cycles'])*100:.1f}%)",
            f"host mock runner probe wall (host-only, 2 runs): resnet sensitivity runner_run={_bm(res_s)['host_runner_probe']['timings_host_only_ms']['runner_run']} ms "
            f"vs baseline {_bm(res_b)['host_runner_probe']['timings_host_only_ms']['runner_run']} ms; "
            f"padded ops ratio sensitivity/baseline {res_cs['padded_ops_per_inf']/res_c['padded_ops_per_inf']:.2f}x",
        ],
        locations=[
            "compiler/lowering.py:569-678",
            "compiler/lowering.py:1280-1310",
            "compiler/packer.py:250-305",
            "compiler/lowering_passes.py:1623-1710",
        ],
        metrics={
            "resnet18_baseline_padded_ratio": float(res_c["padded_ratio"]),
            "resnet18_sensitivity_padded_ratio": float(res_cs["padded_ratio"]),
            "mobilenetv3_small_baseline_padded_ratio": float(mob_c["padded_ratio"]),
            "mobilenetv3_small_sensitivity_padded_ratio": float(mob_cs["padded_ratio"]),
            "yolov8n_baseline_padded_ratio": float(yol_c["padded_ratio"]),
            "yolov8n_sensitivity_padded_ratio": float(yol_cs["padded_ratio"]),
            "mobilenetv3_b0_se_fc_ratio": float(_layer(mob_b, "b0_se_fc1_52")["padded_ratio"]),
            "resnet18_head_padded_ratio": float(res_head["padded_ratio"]),
            "resnet18_sensitivity_head_padded_ratio": float(_layer(res_s, "head_97")["padded_ratio"]),
            "tile_descriptors_resnet_baseline": int(res_c["estimated_total_tile_descriptors"]),
            "tile_descriptors_resnet_sensitivity": int(res_cs["estimated_total_tile_descriptors"]),
        },
        recommendation=(
            "Reduce tile padding impact where it matters: add a small-M/1x1 GEMV fast path (adaptive "
            "tile_m or SIMD row mode) for SE/FC/head layers, and support K/N tail masking so the "
            "engine does not require full tile fills. At minimum record padding adjusted GFLOPS/energy "
            "costs and choose tile geometry per model/channel histogram; note real models have wider "
            "channel multiples but M=1 SE/FC layers remain common in MobileNetV3/EfficientNet."
        ),
        tags=["tile-padding", "M=1", "SE-block", "sensitivity", "geometry", "shared"],
    ))

    # CNN-18 ------------------------------------------------------------------------------------
    findings.append(make_finding(
        finding_id="CNN-18",
        title="c_sw SW-HAL models CPU fallback, prepass and cache-sync phases as ~1 cycle per call",
        layer="shared_common_library",
        component="c_sw_host_runtime",
        stack="shared",
        path_relevance="host_c_sw",
        necessity="optional",
        criticality="low",
        model="resnet18,mobilenetv3_small,yolov8n",
        family="CNN",
        config="baseline",
        summary=(
            "The host C99 SW-HAL (software/src/litenpu_hal_sw.c) advances its simulated cycle counter "
            "mainly for HW tile dispatch; runtime CPU fallback/im2col/compact/cache-sync buckets are "
            "measured against that counter and appear as 1-6 cycles (0.002%-0.044%). Consequently c_sw "
            "phase percentages (~99% hw_dispatch) cannot quantify boundary cost and should not be used "
            "to deprioritize CPU fallback or sync overhead; structural plan counts and mock-driver host "
            "timings are the relevant tier for those layers."
        ),
        evidence=[
            f"resnet18 baseline c_sw: total={res_ps['total_cycles']} hw_wall={res_ps['hw_wall_cycles']} "
            f"cpu={res_ps['cpu_op_cycles']} im2col={res_ps['im2col_cycles']} cache={res_ps['cache_sync_cycles']} "
            f"io={res_ps['io_copy_cycles']} (cpu pct={_phase(res_b, 'cpu_fallback')['pct_total']}%)",
            f"yolov8n sensitivity c_sw: 6 CPU layers -> cpu_op_cycles={yol_s_ps['cpu_op_cycles']} "
            f"({_phase(yol_s, 'cpu_fallback')['pct_total']}% of total={yol_s_ps['total_cycles']}); "
            f"cache_sync_cycles={yol_s_ps['cache_sync_cycles']}, compact={yol_s_ps['compact_cycles']}, "
            f"im2col={yol_s_ps['im2col_cycles']}",
            f"mobilenetv3 baseline c_sw im2col={mob_ps['im2col_cycles']} for 3 hybrid layers; "
            f"cache_sync_count={mob_ps['cache_sync_count']} vs resnet18 {res_ps['cache_sync_count']}",
            "software/src/litenpu_hal_sw.c:1607-1616 increments g_sw_cycles32 by modeled tile cycles only; "
            "software/src/litenpu_runtime.c:2180/2265/3261/3488 buckets accumulate hal cycle deltas; "
            "toolkit README section 3 labels c_sw as host software-tier harness only",
        ],
        locations=[
            "software/src/litenpu_hal_sw.c:1607-1616",
            "software/src/litenpu_runtime.c:2175-2270",
            "software/src/litenpu_runtime.c:3250-3500",
            "test/profiling/README.md:197-217",
        ],
        metrics={
            "resnet18_cpu_cycles": int(res_ps["cpu_op_cycles"]),
            "resnet18_total_cycles": int(res_ps["total_cycles"]),
            "resnet18_cpu_pct": float(_phase(res_b, "cpu_fallback")["pct_total"]),
            "yolov8n_sensitivity_cpu_layers": int(yol_cs["cpu_fallback_layers"]),
            "yolov8n_sensitivity_cpu_cycles": int(yol_s_ps["cpu_op_cycles"]),
            "yolov8n_sensitivity_cpu_pct": float(_phase(yol_s, "cpu_fallback")["pct_total"]),
            "yolov8n_sensitivity_cache_sync_cycles": int(yol_s_ps["cache_sync_cycles"]),
        },
        recommendation=(
            "Do not use c_sw phase percentages alone for boundary prioritization; rely on structural "
            "layer counts/steps, static copy estimates, and host mock driver/runner probes. Optionally "
            "make SW-HAL charge per-element simulated cycles for CPU/prepass/compact/layout so c_sw "
            "phase accounting is directionally meaningful; keep the host-harness label explicit."
        ),
        tags=["c-sw", "host-harness", "measurement-limitation", "phase-cycles", "low-priority"],
    ))

    return findings


def _resn(path: str, adapter: dict[str, Any]) -> Any:
    """Resolve a dotted path in adapter JSON if present, else use top-level summary."""
    if path == "disabled_subgraphs":
        return adapter.get("partitioners", {}).get("summary", {}).get("disabled_subgraphs")
    if path == "ort_disabled_delegated_nodes_estimate":
        return adapter.get("partitioners", {}).get("summary", {}).get("disabled_delegated_nodes_estimate")
    if path == "ort_disabled_remaining_cpu_nodes":
        return adapter.get("partitioners", {}).get("summary", {}).get("disabled_remaining_cpu_nodes")
    return None


def main(argv: list[str] | None = None) -> int:
    import argparse
    parser = argparse.ArgumentParser(description="Emit CNN/SPATIAL2D family findings from profiles.")
    parser.add_argument("--no-mobilenetv1", action="store_true", help="Do not require mobilenetv1 cross-check profile.")
    args = parser.parse_args(argv)

    profiles = _load_all()
    mv1 = None
    mv1_path = PROFILE_BASE / "spatial2d_mobilenetv1" / "mobilenetv1" / "baseline.json"
    if not args.no_mobilenetv1 and mv1_path.is_file():
        mv1 = json.loads(mv1_path.read_text(encoding="utf-8"))
    findings = build_findings(profiles, mobilenetv1=mv1)
    json_path = REPORT_DIR / "cnn_spatial2d_findings.json"
    md_path = REPORT_DIR / "cnn_spatial2d_findings.md"
    doc = emit_findings(
        findings,
        json_path=json_path,
        markdown_path=md_path,
        title="LiteNPU CNN / Spatial2D Family Software-Stack Findings",
    )
    print(f"[cnn_spatial2d] emitted {doc['count']} findings -> {json_path}, {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
