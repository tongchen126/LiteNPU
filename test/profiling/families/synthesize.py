#!/usr/bin/env python3
#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Consolidated multi-family findings synthesizer.

Merges the five validated family findings files under
``test/profiling/reports/{cnn_spatial2d,seq_tf,vit,lowbit,dense}_findings.json``
into the deduplicated consolidated findings JSON/Markdown:

  - ``test/profiling/reports/consolidated_findings.json``
  - ``test/profiling/reports/consolidated_findings.md``

Every consolidated finding preserves stable traceability to the source family
finding IDs (``source_family_ids``), records per-source necessity/criticality
ratings (``source_ratings``), and is re-validated through
``test.profiling.findings.validate_finding`` / ``emit_findings``.

No production source files are modified; LXSL is out of scope and not profiled.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from test.profiling.findings import (
    emit_findings,
    findings_summary,
    load_findings,
    make_finding,
    render_findings_markdown,
    validate_finding,
)

REPORT_DIR = Path(__file__).resolve().parents[1] / "reports"
FAMILY_FILES = {
    "cnn_spatial2d": REPORT_DIR / "cnn_spatial2d_findings.json",
    "seq_tf": REPORT_DIR / "seq_tf_findings.json",
    "vit": REPORT_DIR / "vit_findings.json",
    "lowbit": REPORT_DIR / "lowbit_findings.json",
    "dense": REPORT_DIR / "dense_findings.json",
}

# ---------------------------------------------------------------------------
# Workload-phase grouping (contiguous, preserves MF-01..MF-27 importance order).
# This is an implementation-effort re-grouping; it does not reorder findings or
# change any evidence/ratings/necessity/criticality.
# ---------------------------------------------------------------------------

FINDING_WORKLOAD_ESTIMATES: dict[str, str] = {
    "MF-01": "L",
    "MF-02": "XL",
    "MF-03": "L",
    "MF-04": "L",
    "MF-05": "L",
    "MF-06": "M",
    "MF-07": "M",
    "MF-08": "M",
    "MF-09": "L",
    "MF-10": "M",
    "MF-11": "S",
    "MF-12": "M",
    "MF-13": "L",
    "MF-14": "L",
    "MF-15": "M",
    "MF-16": "M",
    "MF-17": "M",
    "MF-18": "M",
    "MF-19": "M",
    "MF-20": "S",
    "MF-21": "S",
    "MF-22": "M",
    "MF-23": "M",
    "MF-24": "M",
    "MF-25": "M",
    "MF-26": "S",
    "MF-27": "S",
}

WORKLOAD_PHASES: list[dict[str, Any]] = [
    {
        "phase": 1,
        "name": "Critical correctness / compiler / ABI / runtime root fixes",
        "mf_ids": ["MF-01", "MF-02", "MF-03"],
        "workload_estimate": "XL",
        "rationale": (
            "Three cross-cutting root fixes: shared driver descriptor lifetime on static+heap paths "
            "(MF-01), runtime input prepack/binding ABI plus optional Spatial2D channel-pad RTL "
            "(MF-02), and package/BO constant-region representation with DMA2D/init copy/direct "
            "binding (MF-03). Touches compiler/lowering/frontend/packer, package ABI, driver/common "
            "runner/session, optional core/spatial2d RTL, and a broad 0-ULP regression matrix "
            "across all families/configs and INT8/UINT8/asymmetric/W4."
        ),
        "layer_stack_focus": (
            "compiler_rtl_adjacent (compiler/lowering_passes/lowering/frontend/packer) + "
            "shared_common_library:driver/common (runner static+heap descriptors) + "
            "baremetal_specific_code:baremetal_main + optional core/spatial2d RTL"
        ),
        "deliverables": [
            "MF-01 separate baked vs hybrid/stream descriptor storage on static+heap paths (or auto-disable baking with hybrid steps) + repeated-run/batch 0-ULP regression with enable_hw_baking=true",
            "MF-02 versioned runtime input prepack/binding contract (zero-fill padded channels) and/or Spatial2D unaligned-channel/implicit-pad + c_tail RTL; old-package fallback",
            "MF-03 package/BO constant blob + DMA2D COPY_2D/init copy or direct constant binding; reject all-zero-weight GEMMs; constant lifetime/ABI update",
            "Per-layer compile diagnostics/fallback-reason reporting expanded for the above boundaries",
        ],
        "acceptance_criteria": [
            "Hybrid models (CNN/VIT/lowbit/dense) pass repeated-run and batch 0-ULP with production enable_hw_baking=true; static and heap paths covered",
            "Image-entry models lose L0 CPU PAD (pure_hw_single_seg=true, direct-in eligible where applicable); 0-ULP across C=1/3/7, INT8/UINT8/asym/W4",
            "Constant-tensor models have no zero-weight GEMMs; package/descriptor/padded-op reductions match MF-03 metrics; DMA/ViT/SmolLM/GPT-2 0-ULP",
            "Old packages/bitstreams safely fall back; ABI/package versioning tests pass",
        ],
        "dependencies": (
            "MF-01 independent runtime correctness fix and can start immediately. MF-02 and MF-03 "
            "share package IO/binding/ABI planning and compiler<->runtime contracts; MF-02's optional "
            "RTL channel-pad path coordinates with Phase 2 partial-word DMA2D work (MF-05/MF-06). "
            "Phase 1 root fixes unlock downstream fastpath/zero-copy acceptance gates."
        ),
        "parallelizable": (
            "MF-01 (driver/common descriptor lifetime) can run in parallel with compiler/package "
            "tracks (MF-02, MF-03). Within MF-02, software prepack contract and optional Spatial2D "
            "RTL can be staged separately (software first) while MF-03 package constant region is "
            "developed on a separate ABI extension."
        ),
    },
    {
        "phase": 2,
        "name": "Geometry / boundary compiler + DMA/RTL enablers",
        "mf_ids": ["MF-04", "MF-05", "MF-06", "MF-07", "MF-08"],
        "workload_estimate": "L",
        "rationale": (
            "Five geometry/boundary fixes across W4 group-size geometry policy/metadata (MF-04), "
            "32B-DMA sub-DMA-row SWAP_MID transpose (MF-05), byte-masked partial-word CONCAT "
            "(MF-06), K-tail strided-root planner/hybrid prepass (MF-07), and unaligned-N output "
            "compaction (MF-08). Compiler-first options cover MF-07/MF-04-diagnostic, while MF-05/"
            "MF-06/MF-08 need DMA2D/transpose/output packing RTL or padded contracts plus xsim/FPGA "
            "0-ULP tail-byte validation."
        ),
        "layer_stack_focus": (
            "compiler_rtl_adjacent (compiler/lowering_passes/lowering/common.py) + "
            "core/dma_ops.py/core/unpack.py/core/transpose.py/core/engine.py + "
            "driver/common/litenpu_runner.c compact/output contract"
        ),
        "deliverables": [
            "MF-04 W4A8 group_size=16 vs tile_k=32 policy: early actionable compile diagnostic + legal geometry path, or sub-tile group metadata/WeightUnpacker update",
            "MF-05 sub-DMA/swapped-row SWAP_MID transpose (DMA2D byte-lane mask/pack or TileTransposeUnit route) or compiler padded-stride/MAT2D fallback",
            "MF-06 byte-masked partial-word DMA2D COPY_2D/FILL for CONCAT or compiler chunked/aligned decomposition",
            "MF-07 strided-root planner fix for M=1/GLOBAL_*POOL + optional K-tail zero-fill/valid-k RTL",
            "MF-08 strided/masked-N output contract or partial-word output packing removing compact_rows_cpu_postpass",
            "256-bit sensitivity and geometry regression suite",
        ],
        "acceptance_criteria": [
            "SEQ_TF/VIT sensitivity SWAP_MID transposes and YOLOv8n CONCAT layers stay HW/pure where targeted; 32B DMA 0-ULP tail/cacheline tests pass",
            "K-tail hybrid CPU prepasses removed for planned M=1/GAP cases (or general RTL K-tail validated 0-ULP incl. in_zp/asym parity)",
            "Unaligned output heads (whisper/dlrm/yolo sens) no longer require hybrid compact postpass; output contract 0-ULP repeated runs",
            "W4 group_size=16 sensitivity either compiles/works 0-ULP or fails early with actionable diagnostic; all 4 group16 models covered",
        ],
        "dependencies": (
            "MF-07 software strided-root fix is low-risk and independent (can land first). "
            "MF-05/MF-06/MF-08 share partial-word DMA2D/output RTL and byte-mask semantics; "
            "coordinate with Phase 1 MF-02 RTL channel-pad. MF-04 depends on Phase 3 MF-12/MF-10 "
            "metadata decisions if sub-tile groups are chosen."
        ),
        "parallelizable": (
            "Compiler-only tracks (MF-07, early MF-04 diagnostic/legal path) can run in parallel with "
            "the DMA2D/transpose/output RTL track (MF-05/MF-06/MF-08). MF-05 and MF-06 share sub-DMA "
            "byte-mask support; MF-08 shares output-packing contract work and can be staged after or "
            "alongside them."
        ),
    },
    {
        "phase": 3,
        "name": "Tile / padding efficiency + RTL compute throughput",
        "mf_ids": ["MF-09", "MF-10", "MF-11", "MF-12", "MF-13"],
        "workload_estimate": "L",
        "rationale": (
            "Five compute-efficiency items mixing software metric/arena fixes and medium-high-risk "
            "RTL datapath/FSM work: small-M/narrow-conv N/K padding masks (MF-09), W4 M-tile weight "
            "reload and padding-metric correction (MF-10), VIT M=1 arena/bounds span formula (MF-11, "
            "small software-only), W4 group-header decoupling/reuse (MF-12), and NormReduceEngine "
            "throughput pipeline/vectorization (MF-13). Requires RTL resource/timing/0-ULP validation "
            "and RTL/FPGA cycle calibration for c_sw analytic estimates."
        ),
        "layer_stack_focus": (
            "compiler_rtl_adjacent (compiler/lowering.py/packer.py + core/pe.py/core/engine.py/"
            "core/spatial2d.py/core/unpack.py/core/norm_reduce.py); MF-11 touches "
            "compiler/lowering_passes.py + driver/common/litenpu_runner.c bounds formula"
        ),
        "deliverables": [
            "MF-09 N/K/M tail valid counts (eff_n/k_valid), row gating/smaller tile_m or GEMV path, spatial partial c_in, corrected effective-row/NK/raw padded-op reporting",
            "MF-10 larger tile_m/weight-stationary reuse/cache across M tiles + corrected padded-op accounting",
            "MF-11 arena planner/runner bounds using rows actually written (m_rows/m_eff) and true stride",
            "MF-12 compact/decoupled W4 group metadata and/or weight/header reuse across M tiles",
            "MF-13 NormReduceEngine multi-row pipeline/interleave, vectorized reductions, fused passes, pipelined/LUT reciprocal-sqrt, reduced emit bubbles; 0-ULP parity report",
        ],
        "acceptance_criteria": [
            "M=1 arena overallocation eliminated (VIT pos_embed/output slots) with 0-ULP/bounds tests",
            "Padded-op reporting reports effective-row, N/K-only and raw-ONNX metrics; resnet_w4 conv/small-M padded waste reductions measured structurally",
            "NormReduce RTL throughput improvement verified vs baseline in RTL/FPGA with exact integer rounding/causal ROW_INC 0-ULP and target timing/area closure",
            "W4 header/reuse change recovers expected weight-stream bytes (18-20%) and passes 0-ULP; no regression on non-W4 models",
        ],
        "dependencies": (
            "MF-11 is small software-only and can land immediately in parallel. MF-09/MF-10/MF-12 "
            "share PE/accumulator/epilogue geometry and W4 unpacker metadata; coordinate with Phase 2 "
            "MF-04 geometry policy. MF-13 is an independent RTL block but competes for BRAM/DSP/timing "
            "budget. Requires RTL/FPGA validation; c_sw analytic cycles not sufficient for acceptance."
        ),
        "parallelizable": (
            "Three largely parallel tracks: (a) MF-11 software arena fix; (b) MF-13 NormReduce RTL "
            "throughput; (c) PE/tile/W4 track MF-09/MF-10/MF-12 (which should sequence shared "
            "unpacker/descriptor changes internally). All can run alongside Phases 4/5 software work."
        ),
    },
    {
        "phase": 4,
        "name": "Shared runtime parallelism & memory sync",
        "mf_ids": ["MF-14", "MF-15", "MF-16", "MF-17"],
        "workload_estimate": "L",
        "rationale": (
            "Shared driver/common runtime changes: MF-14 generalizes batch/async/pipelining beyond "
            "pure_hw_single_seg with per-slot state/ordering/cache safety (largest runtime rewrite); "
            "MF-15 liveness-based direct-IO eligibility + planner IO pinning/64B strides; MF-16 "
            "dirty-range BO sync/coalescing/single-slot/epilogue trim; MF-17 blocked/vectorized "
            "session layout/quant copy and direct arena view. Requires concurrent slot/ordering and "
            "memory-ownership tests across Linux and bare-metal."
        ),
        "layer_stack_focus": (
            "shared_common_library:driver/common (litenpu_session.c, litenpu_runner.c, litenpu_bo.c, "
            "litenpu_cpu_fallback.c); stack shared/linux with bare-metal runner batch impact"
        ),
        "deliverables": [
            "MF-14 multi-step/multi-request batch+async pipelining with per-slot arena/descriptor state, ordering and cache maintenance; no W=1 sync fallback where safe",
            "MF-15 def-use/liveness direct-in/out eligibility (arena reuse, GATHER/norm/pointwise/transpose, unaligned/masked output), IO pinning/64B frame strides",
            "MF-16 dirty-range litenpu_bo_sync_range, coalescing, skip unused onchip BO, single arena slot unless async, trim epilogue tail",
            "MF-17 blocked/vectorized fused layout+quant/dequant kernels and direct pinned-arena/BO view removing staging<->arena double copy",
            "Unit/stress tests for slot ordering, cache safety, memory ownership, direct-IO eligibility",
        ],
        "acceptance_criteria": [
            "Multi-step/hybrid plans overlap/pipeline frames up to sync boundaries where safe; multi-slot concurrency 0-ULP/no data races",
            "Direct-in/out eligible for pure arena-reuse models/GATHER/tail per contract; compiler IO pinning tests pass",
            "Runner uses range syncs on touched IO spans (full-arena sync eliminated on tracked paths); BO count/bytes reduced by single-slot/epilogue changes",
            "Boundary copy passes/bytes reduced on adapter/session path; 0-ULP maintained for all families",
        ],
        "dependencies": (
            "Benefits from Phase 1/2 compiler boundary reductions but remains necessary for genuinely "
            "multi-step/fallback models. MF-14 depends on per-slot state design and benefits from "
            "MF-16 range sync; MF-15/17 share BO/staging view ownership and planner IO choices with "
            "Phase 5 MF-18 adapter BO/IOBinding. Can proceed in parallel with Phase 3 RTL track."
        ),
        "parallelizable": (
            "MF-16 (range sync/BO granularity) and MF-17 (copy kernels) are separable and can land "
            "early/independently. MF-14 design/thread-safety should start early in parallel, landing "
            "with or after MF-16. MF-15 eligibility/planner work coordinates with MF-18 adapter BO "
            "import but can proceed in parallel."
        ),
    },
    {
        "phase": 5,
        "name": "Adapters + Linux kernel/backend per-call overhead",
        "mf_ids": ["MF-18", "MF-19", "MF-20", "MF-21", "MF-22", "MF-23"],
        "workload_estimate": "M",
        "rationale": (
            "Six mostly host/userspace/library/kernel items without RTL: adapter LOGICAL/FP32 "
            "BO/IOBinding + fused layout copy (MF-18), disabled-policy/partitioning fixes (MF-19), "
            "CORE_BASE fused Add/ReLU predicate fix (MF-20, small), adapter per-call view/mutex/batch "
            "wiring (MF-21, small), Linux kernel per-step submit/fence/BO_SYNC overhead (MF-22), and "
            "Linux npu_dev backend per-BO ioctl/packing/calloc (MF-23). Source-level changes with "
            "host adapter tests and on-target Linux timing/IRQ validation caveats."
        ),
        "layer_stack_focus": (
            "runtime_adapter_code (adapters/onnxruntime, adapters/executorch) + "
            "kernel_driver:driver/kernel + linux_specific_library:driver/backends_linux; Linux path"
        ),
        "deliverables": [
            "MF-18 BO-backed/IOBinding external BO path, RAW INT8/INT32 passthrough, fused blocked layout+quant/dequant, representative-size IO timing",
            "MF-19 auto/warn policy with compiler CPU layers or cluster splitting around boundary ops; const-DQ metadata handling; disabled/auto_cpu tests",
            "MF-20 CORE_BASE Add/ReLU/Clip fusion-aware predicate + dlinear disabled delegation test",
            "MF-21 handle/stack-owned view arrays in ET, reduced double locking, batch/async wiring for pure-HW models",
            "MF-22 multi-step/group fence submission, fence/scratch reuse, range BO_SYNC, IRQ/wake instrumentation plan; verify SPREAD/GROUP_WAIT semantics",
            "MF-23 static/scratch submit_batch arrays, cached BO handles/fence entries, finer/single-thread lock path, range/coherent BO sync, reduced BO count",
        ],
        "acceptance_criteria": [
            "Single-subgraph adapters no longer double-copy via LOGICAL staging when BO path used; representative IO/layout/quant timings recorded",
            "disabled vs auto_cpu tests pass across CNN/VIT/lowbit/SEQ_TF + dense/dlinear; no silent full-CPU fallback",
            "ET per-call view vectors/allocations removed; pure-HW dense batch/async path reachable",
            "Linux kernel/backend per-call allocations/submissions/BO_SYNCs reduced; on-target IRQ wake/phase timings measured before any 10 ms slice change; Linux-only attribution preserved",
        ],
        "dependencies": (
            "MF-19/20 benefit from Phase 1 MF-02 and Phase 2 MF-05 root fixes but policy/predicate "
            "hardening ships independently. MF-18 shares session/runner staging/BO ownership with "
            "Phase 4 MF-15/MF-17. MF-22/MF-23 are Linux-only and independent of adapter work; no RTL."
        ),
        "parallelizable": (
            "Two main parallel tracks: adapters (MF-18/MF-19/MF-20/MF-21) and Linux kernel/backend "
            "(MF-22/MF-23). MF-20 is a standalone small predicate fix; MF-18 can implement BO/IOBinding "
            "API in parallel with Phase 4 MF-17 copy kernels and MF-15 direct-IO planner changes."
        ),
    },
    {
        "phase": 6,
        "name": "Bare-metal backend/main + optional parity/toolkit",
        "mf_ids": ["MF-24", "MF-25", "MF-26", "MF-27"],
        "workload_estimate": "M",
        "rationale": (
            "Two bare-metal performance fixes needing FPGA validation (MF-24 range-aware D-cache/L2 "
            "flush/coherent buffers; MF-25 main bridge 64B-padded frame strides, targeted L2 "
            "maintenance, POST gate, bridge scope/timing), plus optional small C W4 packer parity "
            "(MF-26) and historical c_sw measurement limitation with completed toolkit hardening "
            "status/rerun (MF-27). No new RTL; moderate backend/main.c changes plus target test "
            "campaign."
        ),
        "layer_stack_focus": (
            "baremetal_specific_code (driver/backends/backend_baremetal.c, demo/baremetal/main.c) + "
            "shared_common_library:driver/common (optional C W4 packer parity; c_sw historical "
            "toolkit status)"
        ),
        "deliverables": [
            "MF-24 range-aware D-cache/L2 maintenance or coherent/uncached DMA buffers; fence-only compile path when no cache; L2 on/off FPGA cycle-counter measurements",
            "MF-25 64B-aligned batch frame strides (align_up(bytes,64)) and BO allocation, targeted L2 cache maintenance/coherent policy instead of blanket disable, POST self-test production gate, bridge multi-IO/KV scope docs, per-phase timing breakdown",
            "MF-26 C W4 weight-pack API parity updates/tests if W4 geometry/metadata changes (MF-04/MF-12)",
            "MF-27 retain historical pre-hardening finding/evidence + completed-hardening status metadata; rerun family profiles/emitters to refresh metrics after toolkit hardening",
        ],
        "acceptance_criteria": [
            "FPGA cycle-counter measurements show expected D-cache/L2 sync cost and target protocol correctness; zero-copy coherent path validated on repeated runs with L2 enabled/disabled",
            "Bridge handles fallback/staged path safely; 64B-padded frame strides exercised; POST gate controllable; static pools/cross-compile remain clean",
            "Optional packer parity tests pass if geometry changes; historical vs refreshed MF-27 evidence clearly separated",
        ],
        "dependencies": (
            "MF-24/MF-25 benefit from Phase 1/2 compiler boundary reductions and Phase 4 MF-16 range "
            "sync; they share one bare-metal FPGA validation campaign. MF-26 depends on Phase 2 "
            "MF-04 and Phase 3 MF-12 only if W4 geometry/metadata changes. MF-27 hardening is already "
            "completed; rerun can happen any time to refresh historical metrics."
        ),
        "parallelizable": (
            "MF-26 and MF-27 (small/completed status) are independent and can proceed immediately. "
            "MF-24 and MF-25 share bare-metal main/backend and FPGA board access, so coordinate them "
            "as one target-validation track after/alongside Phase 4 MF-16."
        ),
    },
]

# ---------------------------------------------------------------------------
# Consolidated finding specifications (27 unique findings, MF-01..MF-27).
# Each entry maps to one or more source family finding IDs.
# ---------------------------------------------------------------------------

_SPECS: list[dict[str, Any]] = [
    # ------------------------------------------------------------------ MF-01
    dict(
        id="MF-01",
        title="Static/heap descriptor buffers alias baked HW graphs with hybrid/stream emission",
        layer="shared_common_library",
        component="driver/common",
        stack="baremetal",
        path_relevance="baremetal_main",
        necessity="must_fix",
        criticality="critical",
        finding_class="correctness_blocker",
        affected_families=["cnn_spatial2d", "vit", "lowbit", "dense"],
        latent_families=["seq_tf"],
        affected_models=[
            "resnet18", "mobilenetv3_small", "yolov8n(sensitivity)",
            "vit_b16", "whisper_tiny", "resnet18_w4", "vit_w4",
            "dlrm_recommender",
        ],
        config="baseline+sensitivity",
        shared_scope="cross_family_shared (active on hybrid models in 4 families; latent in SEQ_TF)",
        source_family_ids=["CNN-05", "VIT-06", "lowbit-12-baremetal-descriptor-aliasing", "dense-05", "SEQ-TF-F09"],
        summary=(
            "litenpu_runner_cfg_init_default enables hw baking (enable_hw_baking=true). Baked pure-HW "
            "segments are emitted into runner->desc_buf (static profile g_static_runner_descs cap 1024, "
            "heap path heap_descs on Linux), while hybrid/stream emission initializes at "
            "runner->desc_buf[0] on every run. Any model with a hybrid layer overwrites baked "
            "descriptors; repeated runs (e.g. bare-metal main Phase 2 selftest then Phase 3 batch "
            "bridge, and repeated frames) execute corrupted descriptors. The host mock runner probe "
            "disables enable_hw_baking to obtain deterministic 0-ULP run/batch results, masking the "
            "bug and also making probe pure_hw_single_seg=false for pure-HW baseline models (SEQ_TF). "
            "Active: resnet18/mobilenetv3_small baseline+sens, yolov8n sens, vit_b16/whisper_tiny "
            "both configs, resnet18_w4/vit_w4, dlrm_recommender. Inactive (0 hybrid): yolov8n "
            "baseline, mobilenetv1 baseline, convnext_tiny, smollm2_w4, dlinear_mlp, all SEQ_TF "
            "baseline/sensitivity profiles (static risk flag true but active_for_model=false)."
        ),
        evidence=[
            "driver/common/litenpu_runner.c:752 sets enable_hw_baking=true; lines 4376-4412 select "
            "desc_buf = g_static_runner_descs (static baking), heap_descs (heap), or "
            "static_stream_descs only when baking did not claim the static pool; lines 4653-4654, "
            "4771-4774, 4834-4836 emit hybrid/stream descriptors into runner->desc_buf.",
            "Active model/risk counts: resnet18=1 hybrid, mobilenetv3_small baseline=3 / sensitivity=5, "
            "yolov8n sensitivity=2, vit_b16=2, whisper_tiny=1, resnet18_w4=1, vit_w4=2, "
            "dlrm_recommender=1; host_runner_probe enable_hw_baking=false across all profiles.",
            "VIT detail: vit_b16 L5 hybrid writes 2 descs at offset 0 over graph0; L8 hybrid writes "
            "~100 descs over graph1/graph2 before later baked steps; whisper_tiny final hybrid L28 "
            "writes 12 descs over graph0, corrupting repeated batch-bridge runs.",
            "Dense detail: dlrm_recommender hybrid L4 proj_16_mm overwrites descriptors 0..1 of baked "
            "step0 after phase2 selftest; phase3 repeated frames re-execute corrupted step0.",
            "CNN detail: resnet18/mobilenetv3_small and yolov8n sensitivity have baked+hybrid steps "
            "with static risk active=true; host probe disables baking and reports 0-ULP only for that "
            "configuration. Source review shows heap/Linux path also shares heap_descs as desc_buf.",
            "SEQ-TF detail: static risk true but active=false for all profiles (hybrid_layers=0); the "
            "probe's global enable_hw_baking=false makes HW_STREAM_SEG instead of HW_BAKED_SEG, so "
            "host_runner_probe.model.pure_hw_single_seg=false even where compile.pure_hw_single_seg=true.",
        ],
        locations=[
            "driver/common/litenpu_runner.c:175-181",
            "driver/common/litenpu_runner.c:743-753",
            "driver/common/litenpu_runner.c:4375-4412",
            "driver/common/litenpu_runner.c:4465-4497",
            "driver/common/litenpu_runner.c:4653-4654",
            "driver/common/litenpu_runner.c:4701-4885",
            "driver/common/litenpu_runner.c:5119-5127",
            "demo/baremetal/main.c:785-790",
            "demo/baremetal/main.c:1289-1340",
            "test/profiling/baremetal_runner_probe.c:243-247",
            "test/profiling/baremetal_analysis.py:748-787",
            "test/profiling/baremetal_analysis.py:971-974",
        ],
        metrics={
            "enable_hw_baking_default": True,
            "host_probe_enable_hw_baking": False,
            "static_desc_cap": 1024,
            "static_stream_cap": 64,
            "active_hybrid_layers": {
                "resnet18": 1,
                "mobilenetv3_small_baseline": 3,
                "mobilenetv3_small_sensitivity": 5,
                "yolov8n_sensitivity": 2,
                "vit_b16": 2,
                "whisper_tiny": 1,
                "resnet18_w4": 1,
                "vit_w4": 2,
                "dlrm_recommender": 1,
            },
            "inactive_models_zero_hybrid": [
                "yolov8n_baseline", "mobilenetv1", "convnext_tiny",
                "smollm2_w4", "dlinear_mlp", "bert_base", "gpt2_small", "llama_1b",
            ],
            "seq_tf_static_risk_active_for_model": False,
            "probe_pure_hw_single_seg_reported": False,
        },
        recommendation=(
            "Never alias baked graph descriptors with hybrid/stream scratch on either static or heap "
            "paths: reserve a separate stream descriptor buffer (or offset the stream region past "
            "baked desc_used), or automatically disable hw baking whenever hybrid/CPU streaming steps "
            "exist. Add repeated-run and batch 0-ULP tests with production enable_hw_baking=true on "
            "hybrid models (CNN/VIT/lowbit/dense), and let the host/RV32 probe exercise or separately "
            "report baked vs stream behavior so single-seg/zero-copy metrics are not masked. Remove "
            "the probe baking-disabled workaround once fixed."
        ),
        tags=["descriptor-buffer", "aliasing", "hybrid", "correctness", "must-fix",
              "baremetal", "shared", "consolidated"],
    ),
    # ------------------------------------------------------------------ MF-02
    dict(
        id="MF-02",
        title="Entry channel-align PAD is forced to CPU fallback and splits pure-HW single segment",
        layer="compiler_rtl_adjacent",
        component="compiler",
        stack="shared",
        path_relevance="shared",
        necessity="must_fix",
        criticality="critical",
        finding_class="performance_enabler",
        affected_families=["cnn_spatial2d", "vit", "lowbit"],
        affected_models=[
            "resnet18", "mobilenetv3_small", "mobilenetv1(cross-check)",
            "vit_b16", "convnext_tiny", "whisper_tiny",
            "resnet18_w4", "vit_w4", "yolov8n(sensitivity)",
        ],
        config="baseline+sensitivity",
        shared_scope="cross_family_shared (image-entry CNN/VIT/lowbit models)",
        source_family_ids=["CNN-01", "VIT-01", "lowbit-05-entry-channel-pad"],
        summary=(
            "_insert_spatial2d_entry_pad_if_needed inserts L0 entry_ch_align_pad before SPATIAL2D "
            "convs because Spatial2D input row strides must be DMA/tile aligned to "
            "max(dma_bytes, tile_k, tile_n) (16 baseline, 32 sensitivity). The compiler PAD predicate "
            "only accelerates channel-preserving spatial padding (pc0==0 and pc1==0), so channel "
            "padding is always a CPU fallback (channel_pad_requires_cpu_fallback). The single L0 "
            "layer makes pure_hw_single_seg=false, blocks direct-in zero-copy, session/runner "
            "batch+async fast paths, bare-metal batch zero-copy, and causes adapter default disabled "
            "policy to reject the whole graph (MF-19). It also expands RGB 3->16 (5.33x) or Whisper "
            "1->16 and hidden padded ops are counted as logical after lowering. yolov8n baseline "
            "(16 in_c aligned) has no pad and is pure HW; yolo sensitivity inserts 16->32 PAD."
        ),
        evidence=[
            "resnet18/mobilenetv3_small/mobilenetv1 baseline L0 entry_ch_align_pad PAD (3->16) "
            "exec=cpu reasons=[channel_pad_requires_cpu_fallback, entry_channel_align_pad]; "
            "pure_hw_single_seg=false; steps=3/8/2.",
            "VIT: vit_b16 L0 PAD 14x14x3->14x14x16, convnext_tiny L0 16x16x3->16x16x16, whisper_tiny "
            "L0 1x64x1->1x64x16, all CPU fallback; steps=6/2/3; direct_in=false reason='first "
            "non-noop layer is cpu (must be pure_hw)' for all 3.",
            "lowbit: resnet18_w4 L0 3->16 and vit_w4 L0 3->16 CPU fallback; hidden stem padded ops "
            "958,464 (12.5% of 7,663,656) and 163,072 (6.0% of 2,725,976); reported padded ratios "
            "1.416 -> raw ONNX ~1.72 (resnet18_w4) and 1.962 -> ~2.22 (vit_w4) after hidden expansion.",
            "yolov8n baseline 16-channel input is already aligned -> no PAD, 13 HW layers, 1 step, "
            "pure_hw_single_seg=true; yolov8n sensitivity pads 16->32 CPU (included in MF-06 cliff).",
            "Cascade evidence: direct_in=false for all CPU-pad models, session batch/async fastpaths "
            "false, ORT/ET disabled policy 0 subgraphs, bare-metal main zero_copy gate false.",
            "Source: compiler/lowering_passes.py:402-520; compiler/lowering.py:1140-1156 PAD HW "
            "predicate requires pc0==0 and pc1==0; core/spatial2d.py:217-245 alignment check.",
        ],
        locations=[
            "compiler/lowering_passes.py:402-520",
            "compiler/lowering.py:559-690",
            "compiler/lowering.py:1140-1156",
            "core/spatial2d.py:217-245",
            "driver/common/litenpu_runner.c:2738-2800",
            "driver/common/litenpu_session.c:2506-2520",
            "driver/common/litenpu_session.c:2870-2900",
            "driver/common/litenpu_session.c:3200-3220",
            "adapters/onnxruntime/ep_partitioner.py:359-369",
        ],
        metrics={
            "cpu_fallback_layers": {
                "resnet18": 1, "mobilenetv3_small": 1, "mobilenetv1": 1,
                "vit_b16": 1, "convnext_tiny": 1, "whisper_tiny": 1,
                "resnet18_w4": 1, "vit_w4": 1, "yolov8n_sensitivity": 1,
            },
            "num_steps_baseline": {
                "resnet18": 3, "mobilenetv3_small": 8, "mobilenetv1": 2,
                "vit_b16": 6, "convnext_tiny": 2, "whisper_tiny": 3,
                "resnet18_w4": 3, "vit_w4": 6,
            },
            "channel_expansion": 5.3333,
            "resnet18_w4_hidden_stem_padded_ops": 958464,
            "vit_w4_hidden_stem_padded_ops": 163072,
            "resnet18_raw_onnx_padded_ratio": 1.72,
            "vit_raw_onnx_padded_ratio": 2.22,
            "yolov8n_baseline_pure_hw_single_seg": True,
        },
        recommendation=(
            "Eliminate the CPU entry PAD boundary. Preferred: a versioned runtime/adapter input "
            "prepack/binding contract that writes padded channels directly into the input BO/arena "
            "(zero-fill trailing channels, fuse NCHW->NHWC where applicable) with no CPU fallback "
            "layer; compiler/runtime keep old-package fallback. RTL enabler: accept non-DMA-aligned "
            "input channel stride / implicit zero-pad in Spatial2DUnit input loader (or DMA2D channel "
            "PAD), and add partial channel-block c_tail so the 13 zero channels are not computed "
            "(up to 5.33x first-conv compute reduction). Update disabled-policy handling per MF-19 "
            "and verify 0-ULP across INT8/UINT8/asymmetric/W4 and C=1/3/7 patterns."
        ),
        tags=["entry-pad", "cpu-fallback", "spatial2d", "channel-padding", "fastpath",
              "must-fix", "shared", "consolidated"],
    ),
    # ------------------------------------------------------------------ MF-03
    dict(
        id="MF-03",
        title="Constant tensors are materialized as zero-weight GEMMs, bloating package, descriptors and padded ops",
        layer="compiler_rtl_adjacent",
        component="compiler/onnx_frontend/context.py",
        stack="shared",
        path_relevance="shared",
        necessity="must_fix",
        criticality="critical",
        finding_class="performance_enabler",
        affected_families=["dense", "vit", "lowbit", "seq_tf"],
        affected_models=[
            "dlrm_recommender", "vit_b16", "vit_w4", "smollm2_w4", "gpt2_small",
        ],
        config="baseline+sensitivity",
        shared_scope="cross_family_shared compiler mechanism (4 families)",
        source_family_ids=["dense-01", "VIT-02", "lowbit-02-const-materialization", "SEQ-TF-F01"],
        summary=(
            "materialize_const_tensor() lowers constant QDQ initializers (DLRM pos_emb, ViT "
            "cls_token/pos_embed, SmolLM pos_emb, GPT-2 learned position embedding) into a synthetic "
            "GEMM with all-zero INT8 weights plus a per-channel bias epilogue. Each constant becomes "
            "n_padded/tile_n zero-MAC tile descriptors, n_pad*k_pad zero weights and 12B/channel "
            "epilogue records; M=1 is padded to tile_m=16; ViT's K=3 const GEMMs also become hybrid "
            "CPU pad_2d prepasses. It dominates package/load data, descriptor count and padded ops on "
            "all affected models and is not improved by sensitivity geometry (metrics vary by model: "
            "dlrm 95.4% of padded ops; GPT-2 85.5% of extra padded ops; vit_w4 both consts 75.6% of "
            "package and 45.5% of tiles; smollm2_w4 53.8% of package and 26.8% of tiles)."
        ),
        evidence=[
            "dlrm_recommender L1 const_load_1 GEMM 1x1x96->1x1x672: 129,024 logical / 2,064,384 "
            "padded ops (16x; 95.4% of model 2,163,360 padded ops); 64,512 B zero weights (87.5% of "
            "73,728 B) + 8,064 B epilogue (94.7% of 8,512 B); package 82,752 B vs dlinear 7,616 B.",
            "gpt2_small L0 const_load_0 GEMM 1x1x32->1x1x928: 59,392 logical / 950,272 padded ops "
            "(16x); 58/192 descriptors baseline (30.2%), 29/109 sensitivity (26.6%); ~29,696 B zero "
            "weights (63.0% of 47,104) + ~11,136 B epilogue (55.9% of 19,904); ~40.8 KB of 70,144 B "
            "package; 890,880 extra padded ops = 85.5% of model extra padded ops.",
            "vit_b16 L5 const_load_4 (1x1x3->1x1x32) and L8 const_load_7 (1x1x3->1x1x1600) are hybrid "
            "(im2col/pad_2d CPU prepass); L8 logical 9,600 / padded 819,200 (~85.3x), 100/239 "
            "baseline tile descriptors; padded ratio 1.962 vs convnext 1.040/whisper 1.021; "
            "sensitivity L8 padded 1,638,400, ratio 2.752; removing const hybrids cuts steps 6->2, "
            "hw_segments 3->1, hw_submissions 5->1 before entry-pad fix.",
            "lowbit vit_w4 both const GEMMs L5/L8: 45,696 B = 75.6% of 60,416 B package, 102/224 "
            "tiles (45.5%); L8 alone 25,600 B weights + 19,200 B epilogue = 44,800 B (74.2% of "
            "60,416 B package), 100 tiles, padded ratio 85.33. Note vit_b16 package is 63,616 B vs "
            "vit_w4 60,416 B; the 75.6% combined share applies to vit_w4.",
            "smollm2_w4 L1 const_load_1 GEMM n=1216 k=64: 77,824 B zero weights + 14,592 B epilogue "
            "= 92,416 B (53.8% of 171,648 B package), 76/284 tiles (26.8%), logical 155,648 / padded "
            "2,490,368 (16x; ~30% of total padded ops).",
            "Source: compiler/onnx_frontend/context.py:1587-1740,1750-1835 builds weights_nhwc_i8=zeros "
            "and constant bias; lowering.py:559-690 packs weights/epilogue; runner loads "
            "weights/epilogue BOs (runner.c:4280-4335).",
        ],
        locations=[
            "compiler/onnx_frontend/context.py:1587-1740",
            "compiler/onnx_frontend/context.py:1750-1835",
            "compiler/onnx_frontend/ops_pointwise.py:709-720",
            "compiler/lowering.py:559-690",
            "compiler/packer.py:252-333",
            "driver/common/litenpu_runner.c:1418-1545",
            "driver/common/litenpu_runner.c:4280-4335",
        ],
        metrics={
            "dlrm": {
                "logical_ops": 129024, "padded_ops": 2064384, "padded_ratio": 16.0,
                "pct_model_padded_ops": 95.42, "zero_weight_bytes": 64512,
                "epilogue_bytes": 8064, "pkg_bytes": 82752,
            },
            "gpt2_small": {
                "logical_ops": 59392, "padded_ops": 950272, "padded_ratio": 16.0,
                "extra_padded_share_pct": 85.48, "desc_baseline": 58, "desc_sensitivity": 29,
                "zero_weight_bytes": 29696, "epilogue_bytes_est": 11136, "pkg_bytes": 70144,
            },
            "vit_b16": {
                "const_hybrid_layers": 2, "layer8_logical_ops": 9600,
                "layer8_padded_ops": 819200, "layer8_tiles": 100,
                "layer8_padded_ops_sensitivity": 1638400, "padded_ratio": 1.9621,
                "pkg_bytes": 63616,
            },
            "vit_w4": {
                "const_pkg_bytes": 45696, "const_package_share_pct": 75.6,
                "const_tiles": 102, "total_tiles": 224, "const_tile_share_pct": 45.5,
                "layer8_pkg_bytes": 44800, "layer8_weight_bytes": 25600,
                "layer8_epilogue_bytes": 19200, "pkg_bytes": 60416,
            },
            "smollm2_w4": {
                "const_pkg_bytes": 92416, "const_package_share_pct": 53.8,
                "const_tiles": 76, "total_tiles": 284, "const_tile_share_pct": 26.8,
                "zero_weight_bytes": 77824, "epilogue_bytes": 14592,
                "logical_ops": 155648, "padded_ops": 2490368, "pkg_bytes": 171648,
            },
        },
        recommendation=(
            "Represent immutable constants as read-only package/BO blobs and load/copy them once with "
            "an existing DMA2D COPY_2D descriptor or init-time arena/BO copy; bind downstream layers "
            "directly to the constant BO or fold constant Add operands into pointwise/DMA in2. Add a "
            "compile-time check rejecting all-zero-weight GEMMs. Update package ABI, lowering/packer, "
            "runner constant-region lifetime and BO loading; preserve exact quantized rounding/0-ULP. "
            "Low-medium risk, very high benefit for DLRM/ViT/SmolLM/GPT-2 style constant embeddings."
        ),
        tags=["constant-materialization", "zero-weight-gemm", "package-footprint",
              "descriptors", "padded-ops", "must-fix", "shared", "consolidated"],
    ),
    # ------------------------------------------------------------------ MF-04
    dict(
        id="MF-04",
        title="W4A8 group_size=16 models fail tile_k=32 sensitivity compile",
        layer="compiler_rtl_adjacent",
        component="compiler/lowering.py",
        stack="shared",
        path_relevance="shared",
        necessity="must_fix",
        criticality="high",
        finding_class="correctness_blocker",
        affected_families=["lowbit"],
        affected_models=["resnet18_w4", "vit_w4", "smollm2_w4"],
        config="sensitivity",
        shared_scope="family_specific geometry portability blocker (W4A8 GROUP_QUANT)",
        source_family_ids=["lowbit-01-group-size-sensitivity"],
        summary=(
            "All profiled native W4A8 GROUP_QUANT models use group_size=16 and fail compilation at "
            "sensitivity geometry (tile_k=32) in compiler/lowering.py with ValueError: group_size "
            "must be in (16,32,64,128) and a multiple of tile_k. Compilation aborts before plan/"
            "c_sw/adapter/bare-metal stages; there is no CPU fallback, re-quantization or reduced-"
            "geometry path. The restriction is duplicated in common.py, Python/C packers, cmd "
            "builder/runner and RTL window_cfg encoding (single grp_kt_shift=log2(group_size/tile_k), "
            "no representation for group_size<tile_k). Baseline tile_k=16 compiles and runs 0-ULP. "
            "README notes a fourth group_size=16 model (yolov8n_w4) outside this family batch."
        ),
        evidence=[
            "resnet18_w4 sensitivity: ValueError: Layer 's1_c1_16' group_size=16 must be in (16, 32, "
            "64, 128) and a multiple of tile_k=32.",
            "vit_w4 sensitivity: ValueError: Layer 'mhsa_37_q_38' group_size=16 must be ... multiple "
            "of tile_k=32 (earlier g16 layers fail before native g32 fc2 layer).",
            "smollm2_w4 sensitivity: ValueError: Layer 'b0_cmhsa_21_q_22_mm' group_size=16 must be ... "
            "multiple of tile_k=32.",
            "Baseline tile_k=16 compiles and passes 0-ULP c_sw + host mock runner run/batch; group "
            "quant layers: resnet18_w4=1, vit_w4=6, smollm2_w4=14; no sensitivity fallback profiles exist.",
            "Duplicated checks: compiler/lowering.py:575-590; common.py:2610-2720,2950-2960; "
            "core/engine.py:940-960; core/unpack.py:50-180; driver/common/litenpu_weight_pack.c:90-110; "
            "driver/common/litenpu_cmd_builder.c:796-805; driver/common/litenpu_runner.c:1010-1025.",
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
            "failed_at_layer": {
                "resnet18_w4": "s1_c1_16",
                "vit_w4": "mhsa_37_q_38",
                "smollm2_w4": "b0_cmhsa_21_q_22_mm",
            },
            "native_group_size": 16,
            "sensitivity_tile_k": 32,
            "baseline_group_quant_layers": {
                "resnet18_w4": 1, "vit_w4": 6, "smollm2_w4": 14,
            },
            "fallback_paths": 0,
        },
        recommendation=(
            "Decide and document the W4A8 group-size geometry policy. To actually support tile_k > "
            "group_size, extend package group metadata and WeightUnpacker to sub-tile group scales "
            "(e.g. two group_mult/group_wzp subgroups within a 32-wide K tile) across common.py, "
            "Python/C packers, runner/cmd builder, HAL/mock emulator and RTL together (risk high, "
            "benefit unlocks 2x-rate tile_k=32 geometry for group16 deployments). Otherwise fail early "
            "in the CLI with an actionable message and expose a legal group_size>=tile_k re-quantized "
            "path; add sensitivity regression covering all 4 group16 models including yolov8n_w4."
        ),
        tags=["w4a8", "group-quant", "compile-error", "sensitivity", "rtl-enabler",
              "must-fix", "lowbit-specific", "consolidated"],
    ),
    # ------------------------------------------------------------------ MF-05
    dict(
        id="MF-05",
        title="Sensitivity 256-bit DMA forces SWAP_MID TRANSPOSE_2D CPU fallbacks in transformer models",
        layer="compiler_rtl_adjacent",
        component="compiler/lowering_passes.py + core/dma_ops.py",
        stack="shared",
        path_relevance="shared",
        necessity="should_fix",
        criticality="high",
        finding_class="performance_enabler",
        affected_families=["seq_tf", "vit"],
        affected_models=["bert_base", "gpt2_small", "llama_1b", "vit_b16", "whisper_tiny"],
        config="sensitivity",
        shared_scope="cross_family_shared (transformer families under 32B DMA)",
        source_family_ids=["SEQ-TF-F03", "VIT-04"],
        summary=(
            "At sensitivity geometry dma_bus_width=256 (dma_bytes=32), MHSA Q/K/V/context SWAP_MID "
            "transposes have inner channel C=16. _transpose_can_hw requires input row stride >= "
            "row_b=align_up(16,32)=32, but the reshaped GEMM output root is not marked STRIDED_IN so "
            "s1_str=16; all 8 SWAP_MID transposes per SEQ_TF model and 4 in vit_b16/whisper_tiny fall "
            "to CPU (hw_constraints_not_met:TRANSPOSE_2D). Runtime SWAP_MID would use row_bytes="
            "align_up(in_c,dma_bytes)=32 for 16B logical rows, while DMA2DOpEngine requires DMA-"
            "aligned row_bytes. Sensitivity loses pure-HW single-segment plans: SEQ_TF 13 steps/5 "
            "segments/5 submissions/10 cache syncs; vit_b16 6->12 steps; whisper 3->9 steps."
        ),
        evidence=[
            "SEQ_TF sensitivity: 8/8 Q/K/V/context SWAP_MID transposes CPU fallback on bert_base/"
            "gpt2_small/llama_1b; pure_hw_single_seg true->false; steps 1->13; hw_segments 1->5; "
            "hw_submission_estimate 1->5; cache_sync_count 2->10; descriptors 128->76/192->109/148->88.",
            "VIT sensitivity: vit_b16 CPU fallbacks 1->5 (4 TRANSPOSE_2D), steps 6->12, hw_segments "
            "3->5, submissions 5->7, bo_sync 6->10; whisper_tiny CPU 1->5, steps 3->9, segments 1->3, "
            "submissions 2->4, bo_sync 2->6; convnext_tiny unaffected (no transposes).",
            "Padding/geometry side effect: BATCHED_MATMUL padded ops double 262,144->524,288 per "
            "SEQ_TF model (head_dim=16 padded to tile_k/n=32; ratio 1.22->2.44), and logical/padded "
            "ops omit the 8 CPU transpose layers in compile totals (see MF-27/limitations).",
            "Source: compiler/lowering_passes.py:1106-1156 _transpose_can_hw SWAP_MID; "
            "software/src/litenpu_hw_dispatch.c:1664-1836 SWAP_MID dispatch; core/dma_ops.py:124-175 "
            "DMA2DOpEngine row_bytes alignment; core/transpose.py byte-lane TileTransposeUnit.",
        ],
        locations=[
            "compiler/lowering_passes.py:1106-1156",
            "compiler/lowering.py:1411-1460",
            "software/src/litenpu_hw_dispatch.c:1664-1836",
            "core/dma_ops.py:124-175",
            "core/transpose.py",
            "driver/common/litenpu_runner.c:2251-2320",
        ],
        metrics={
            "seq_tf_cpu_fallback_layers": {"bert_base": 8, "gpt2_small": 8, "llama_1b": 8},
            "seq_tf_cpu_reason": {"hw_constraints_not_met:TRANSPOSE_2D": 8},
            "seq_tf_sensitivity_steps": 13,
            "seq_tf_sensitivity_segments": 5,
            "seq_tf_sensitivity_submissions": 5,
            "seq_tf_sensitivity_cache_syncs": 10,
            "vit_b16_transpose_cpu_layers": 4,
            "vit_b16_steps_baseline_to_sensitivity": [6, 12],
            "vit_b16_segments_baseline_to_sensitivity": [3, 5],
            "whisper_tiny_transpose_cpu_layers": 4,
            "whisper_tiny_steps_baseline_to_sensitivity": [3, 9],
            "convnext_tiny_cpu_layers": 1,
            "head_dim_logical": 16,
            "sensitivity_dma_bytes": 32,
        },
        recommendation=(
            "Support sub-DMA row-byte SWAP_MID transpose: add byte-lane mask/pack support to "
            "DMA2DOpEngine (16B logical rows over 32B DMA beats) or route SWAP_MID through "
            "TileTransposeUnit's byte transposer; alternatively compiler-insert a 16->32B stride pad/"
            "scatter or MAT2D decomposition only when in_c<dma_bytes. Validate 0-ULP tail bytes, "
            "out-of-bounds/cacheline coherency on xsim/FPGA; restore pure_hw_single_seg sensitivity, "
            "batch/async fastpaths and zero-copy (also mitigates MF-19/MF-14)."
        ),
        tags=["sensitivity", "transpose", "dma-bus-width", "cpu-fallback", "single-seg",
              "rtl-enabler", "shared", "consolidated"],
    ),
    # ------------------------------------------------------------------ MF-06
    dict(
        id="MF-06",
        title="Sensitivity 32B DMA forces all five YOLOv8n CONCAT layers to CPU fallback",
        layer="compiler_rtl_adjacent",
        component="compiler/lowering_passes.py + core/dma_ops.py",
        stack="shared",
        path_relevance="shared",
        necessity="should_fix",
        criticality="high",
        finding_class="performance_enabler",
        affected_families=["cnn_spatial2d"],
        affected_models=["yolov8n"],
        config="sensitivity",
        shared_scope="family_specific (detection/multi-branch channel CONCAT topology)",
        source_family_ids=["CNN-03"],
        summary=(
            "At baseline (16B DMA, tile_n=16) yolov8n is a pure single-segment HW graph (13 layers, "
            "1 step, 0 CPU; all 5 CONCAT on DMA2D). At sensitivity (32B DMA, tile_n=32) every CONCAT "
            "falls to CPU with hw_constraints_not_met:CONCAT because the CONCAT predicate requires "
            "channel offsets and input row bytes to be multiples of DMA bytes while model channel "
            "blocks are 16. YOLOv8n becomes 14 layers / 8 HW / 2 hybrid / 6 CPU, 10 steps, 2 HW "
            "segments, 4 submissions, padded ratio 1.058->2.107, cache syncs 2->6, and loses pure-HW "
            "fastpaths plus adapter disabled delegation."
        ),
        evidence=[
            "Baseline: 13 layers pure HW, cpu=0, steps=1, pure_hw_single_seg=true; CONCAT classes "
            "sp_cat_b0/b1/b2 and neck_cat_b0/b1 = hw.",
            "Sensitivity: 14 layers, hw=8, hybrid=2, cpu=6, steps=10, segments=2, submissions=4, "
            "pure_hw_single_seg=false; all five CONCAT layers fail with hw_constraints_not_met:CONCAT "
            "(e.g. L6 sp_cat_b0 [6,6,16]->[6,6,48] CPU).",
            "Padded ops 2,415,744/2,557,056 (1.0585) -> 3,079,296/6,489,216 (2.1074); c_sw "
            "cache_sync_count 2->6; head_90 becomes hybrid compact_rows (MF-08), sp_cv2 hybrid im2col "
            "(MF-07).",
            "Source: compiler/lowering_passes.py:1329-1357 CONCAT HW predicate; core/dma_ops.py:"
            "143-169 row_aligned/in_str_aligned/cfg_ok; compiler/lowering.py:1042-1097.",
        ],
        locations=[
            "compiler/lowering_passes.py:1329-1357",
            "compiler/lowering.py:1042-1097",
            "core/dma_ops.py:143-169",
            "driver/common/litenpu_cpu_fallback.c:2200-2295",
        ],
        metrics={
            "baseline_layers": 13,
            "baseline_cpu_layers": 0,
            "baseline_steps": 1,
            "baseline_padded_ratio": 1.0585,
            "sensitivity_layers": 14,
            "sensitivity_hw_layers": 8,
            "sensitivity_hybrid_layers": 2,
            "sensitivity_cpu_layers": 6,
            "sensitivity_concat_cpu_layers": 5,
            "sensitivity_steps": 10,
            "sensitivity_segments": 2,
            "sensitivity_submissions": 4,
            "sensitivity_padded_ratio": 2.1074,
            "sensitivity_cache_syncs": 6,
            "channel_block": 16,
            "dma_bytes": {"baseline": 16, "sensitivity": 32},
        },
        recommendation=(
            "Add partial-word/RMW byte-masking to DMA2DOpEngine COPY_2D/FILL so row widths and "
            "channel offsets need only byte alignment, or let the compiler lower unaligned axis-2 "
            "CONCAT as a hardware-friendly padded layout/chunked aligned decomposition. At minimum "
            "select geometry with CONCAT constraints in mind and add a 256-bit regression test for "
            "all five CONCAT layers + 0-ULP tail-byte padding. Medium risk (byte-enable/RMW, row "
            "padding/cache coherency)."
        ),
        tags=["concat", "sensitivity", "geometry-regression", "cpu-fallback", "yolov8n",
              "rtl-enabler", "cnn-specific", "consolidated"],
    ),
    # ------------------------------------------------------------------ MF-07
    dict(
        id="MF-07",
        title="Unaligned-K GEMM/1x1 layers fall back to hybrid CPU im2col/pad_2d prepass",
        layer="compiler_rtl_adjacent",
        component="compiler/lowering_passes.py + core/engine.py",
        stack="shared",
        path_relevance="shared",
        necessity="should_fix",
        criticality="high",
        finding_class="performance_enabler",
        affected_families=["cnn_spatial2d", "lowbit"],
        affected_models=[
            "resnet18", "mobilenetv3_small", "yolov8n(sensitivity)",
            "resnet18_w4", "vit_w4",
        ],
        config="baseline+sensitivity",
        shared_scope="cross_family_shared (CNN/SPATIAL2D GEMM/1x1; VIT const K=3 subsumed by MF-03)",
        source_family_ids=["CNN-02", "lowbit-06-hybrid-cpu-prepass"],
        summary=(
            "GEMM/1x1-CONV layers whose logical K is not a multiple of tile_k are lowered with "
            "IM2COL_NEEDED unless input is already STRIDED_OUT/PAD64 with a DMA-aligned stride >= "
            "k_padded. _compute_strided_roots explicitly skips producers with H*W==1 and GLOBAL_*POOL "
            "outputs even though HW GEMM/CONV already writes n_padded=align_up(out_c,tile_n) row "
            "stride. Results: hybrid CPU pad_2d/im2col_materialize prepass + flush + streaming step "
            "on 1x1 SE FCs and GAP->GEMM heads: resnet18 L12 head_97 K40->48 (logical 800 -> padded "
            "24,576 ops, 30.72x), mobilenetv3 3 baseline/5 sensitivity hybrid, yolov8n sens sp_cv2, "
            "resnet18_w4 head_95; vit_w4 L5/L8 const hybrids are subsumed by MF-03. Each hybrid adds "
            "CPU prepass, cache flush, extra submission and breaks single-segment baking/batch paths."
        ),
        evidence=[
            "resnet18 baseline L12 head_97 GEMM hybrid flags IM2COL_NEEDED reasons im2col_cpu_prepass/"
            "pad_2d_cpu_prepass; k_logical=40 k_padded=48; 800->24,576 ops (30.72x); steps=3, "
            "submissions=2; resnet18_w4 L12 head_95 same pattern.",
            "mobilenetv3_small baseline hybrid layers 3 (L6 b0_se_fc2_64, L14 b1_se_fc2_142, L25 "
            "b3_se_fc2_262; ratios 32.0/21.33/21.33), steps=8, submissions=7; sensitivity hybrid 5 "
            "(adds L13 b1_se_fc1_130, L31 head_fc_310), steps=10, submissions=9.",
            "yolov8n sensitivity L9 sp_cv2_67 hybrid (in_c=48, k_padded=64), baseline HW; vit_w4 L5/L8 "
            "const_load_4/7 hybrid (K=3->16), steps=6, segments=3, submissions=5 (fix MF-03 first).",
            "Source: compiler/lowering_passes.py:720-768 _compute_strided_roots, 1006-1051 IM2COL "
            "needs; compiler/lowering.py:637-650; driver/common/litenpu_runner.c:4700-4870 hybrid "
            "prepass; core/engine.py:1394-1404 k_ok alignment.",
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
            "resnet18_hybrid_layers": 1,
            "resnet18_steps": 3,
            "resnet18_head_padded_ratio": 30.72,
            "mobilenetv3_baseline_hybrid_layers": 3,
            "mobilenetv3_baseline_steps": 8,
            "mobilenetv3_sensitivity_hybrid_layers": 5,
            "mobilenetv3_sensitivity_steps": 10,
            "yolov8n_sensitivity_hybrid_layers": 2,
            "resnet18_w4_hybrid_layers": 1,
            "resnet18_w4_steps": 3,
            "vit_w4_hybrid_layers": 2,
            "vit_w4_steps": 6,
        },
        recommendation=(
            "Fix the compiler planner first (low risk, no RTL): allow STRIDED_OUT/PAD64 layout on "
            "M=1 outputs and GLOBAL_*POOL outputs when hardware already emits n_padded rows so "
            "_conv_or_gemm_needs_im2col accepts the padded stride and removes CPU pad_2d/im2col "
            "prepasses; verify tail-byte zero-padding equals consumer in_zp (INT8/UINT8/asymmetric "
            "weight-zp/W4). RTL enabler if general unaligned K remains: K-tail zero-fill/valid-k "
            "mask in GEMM loader/PE/epilogue or DMA fill instead of CPU pad_2d; remove ViT const "
            "hybrids via MF-03. Target: pure-HW single segment and batch/async fastpaths."
        ),
        tags=["hybrid", "im2col", "k-tail", "strided-layout", "gemm", "se-block",
              "shared", "consolidated"],
    ),
    # ------------------------------------------------------------------ MF-08
    dict(
        id="MF-08",
        title="Unaligned N-tail outputs force compact_rows_cpu_postpass hybrid layers",
        layer="compiler_rtl_adjacent",
        component="compiler/lowering_passes.py + driver/common/litenpu_runner.c",
        stack="shared",
        path_relevance="shared",
        necessity="should_fix",
        criticality="high",
        finding_class="performance_enabler",
        affected_families=["cnn_spatial2d", "vit", "dense"],
        affected_models=["yolov8n(sensitivity)", "whisper_tiny", "dlrm_recommender"],
        config="baseline+sensitivity",
        shared_scope="cross_family_shared (unaligned output heads across 3 families)",
        source_family_ids=["CNN-04", "VIT-03", "dense-03"],
        summary=(
            "Hardware GEMM/CONV writes n_padded row stride, but when model output has out_c not "
            "aligned to tile_n and rows>1 and the output root is not strided/PAD64/tile-blocked, "
            "runner_layer_needs_compact marks the last layer hybrid compact_rows_cpu_postpass: after "
            "HW, runner flushes/syncs the arena to CPU and scalar-compacts rows. Examples: whisper_tiny "
            "L28 head_126 out_c=20 n_pad=32 (96 rows; logical 122,880/padded 196,608=1.60x; steps=3, "
            "submissions=2); yolov8n sensitivity L13 head_90 out_c=16 n_pad=32 (144 rows; baseline HW "
            "at tile_n=16); dlrm_recommender L4 proj_16_mm out_c=24 n_pad=32 (7 rows; 32,256->98,304 "
            "ops=3.05x; steps=2). This blocks pure_hw_single_seg, direct_out, batch/async and bare-metal "
            "zero-copy, and activates descriptor aliasing (MF-01) on dlrm."
        ),
        evidence=[
            "whisper_tiny L28 head_126 GEMM 1x96x32->1x96x20 hybrid compact_rows_cpu_postpass; "
            "logical/padded 122,880/196,608 (1.60x); steps=3, hw_submission_estimate=2; direct_out "
            "false 'last non-noop layer is hybrid_hw'; host compact ~1.4-1.5 us/inf (host-only).",
            "yolov8n sensitivity L13 head_90 hybrid out_c=16 n_padded=32 rows=144; baseline L12 "
            "head_90 HW n_pad=16; driver probe compact_calls=2 over 2 runs, compact_wall ~5.5 us "
            "(host-only); hybrid count=2 with sp_cv2.",
            "dlrm_recommender L4 proj_16_mm out_c=24 n_padded=32 m_pad=16 hybrid; logical/padded "
            "32,256/98,304; steps=2 (baked L0-L3 + hybrid L4); c_sw compact=1, other_runtime_control="
            "71 cycles (4.33%); session batch/async/direct_out false.",
            "Source: driver/common/litenpu_runner.c:634-682 runner_layer_needs_compact, 4875-4885 "
            "hybrid compact, 4713-4895; compiler/lowering_passes.py:720-768,1275-1295; "
            "driver/common/litenpu_cpu_fallback.c compact_rows_inplace.",
        ],
        locations=[
            "compiler/lowering_passes.py:720-768",
            "compiler/lowering_passes.py:1275-1295",
            "compiler/lowering.py:1480-1555",
            "driver/common/litenpu_runner.c:634-682",
            "driver/common/litenpu_runner.c:4713-4895",
            "driver/common/litenpu_cpu_fallback.c",
            "driver/common/litenpu_runtime.c:2242-2277",
        ],
        metrics={
            "yolov8n_head_out_c": 16,
            "yolov8n_sensitivity_n_padded": 32,
            "yolov8n_compact_calls_2runs": 2,
            "whisper_tiny_head_out_c": 20,
            "whisper_tiny_head_n_padded": 32,
            "whisper_tiny_head_logical_ops": 122880,
            "whisper_tiny_head_padded_ops": 196608,
            "dlrm_out_c": 24,
            "dlrm_n_padded": 32,
            "dlrm_padded_ratio": 3.0476,
            "dlrm_steps": 2,
            "dlrm_hybrid_layers": 1,
        },
        recommendation=(
            "Remove CPU post-compaction: (a) add partial-word/row output packing or a masked-N output "
            "writer/epilogue so GEMM writes exact out_c bytes per row, or (b) support a strided output "
            "contract unpacked once by caller/session/output copy, or (c) choose output geometry "
            "compatible with out_c when pure-HW continuity is required. Preserve 0-ULP and repeated-run "
            "tests; eliminating the hybrid step also removes MF-01 activation on dlrm/whisper/yolo sens."
        ),
        tags=["compact-rows", "output-layout", "hybrid", "tile-n", "unaligned-heads",
              "rtl-enabler", "shared", "consolidated"],
    ),
    # ------------------------------------------------------------------ MF-09
    dict(
        id="MF-09",
        title="Output-stationary tile padding inflates M=1 small-GEMM and narrow-conv N/K work",
        layer="compiler_rtl_adjacent",
        component="compiler/lowering.py + core/pe.py",
        stack="shared",
        path_relevance="shared",
        necessity="should_fix",
        criticality="high",
        finding_class="performance_enabler",
        affected_families=["cnn_spatial2d", "dense", "lowbit"],
        affected_models=[
            "resnet18", "mobilenetv3_small", "yolov8n", "dlrm_recommender", "resnet18_w4",
        ],
        config="baseline+sensitivity",
        shared_scope="cross_family_shared (small-M GEMM/SE/head + narrow-channel conv)",
        source_family_ids=["CNN-17", "dense-02", "lowbit-07-resnet-nk-padding"],
        summary=(
            "Fixed output-stationary tile geometry pads every GEMM/CONV to tile_m/tile_n/tile_k. "
            "M=1 1x1 SE FC and GAP->head layers pad to M=16 and N/K tails: mobilenetv3 SE FCs "
            "21.3-32x, resnet18 head 30.7x, sensitivity SE FCs 56.9-64x/resnet head 81.9x; dlrm "
            "L1 M=1 16x and L4 M=7/N=24 3.05x. Narrow convs on resnet18_w4 pad out_c/in_c 24->32 "
            "and 40->48 (reported padded ratio 1.416; raw ONNX ratio ~1.72 including hidden entry "
            "channel expansion; conv layers 97.1% of simulated cycles; L7 ratio 1.44, L6 1.60, L3 "
            "1.78, W4 L2 1.33). Overall padded ratios: resnet 1.416/2.218, mobilenetv3 1.166/1.949, "
            "yolov8n 1.058/2.107, dlrm 13.358 both. Caveat: compiler padded_ops uses m_padded while "
            "RTL executes eff_m/m_valid rows, so small-M padded ratios overstate real compute for "
            "M-padded rows; N/K padding and entry channel expansion are real."
        ),
        evidence=[
            "CNN: mobilenetv3_small baseline M=1 layers L5/L6 ratio 32.00, L13/L14/L24/L25 21.33, "
            "L31 head_fc 25.60; resnet18 head_97 ratio 30.72 (800->24,576); sensitivity ratios "
            "56.89-81.92; padded ops 7,663,656->14,618,664 (1.91x resnet), 3,984,608->8,959,200 "
            "(2.25x mobile), 2,557,056->6,489,216 (2.54x yolo); tile descriptors drop 84->59, "
            "279->174, 48->35 while padded MACs rise.",
            "Dense: dlrm L1 M=1->16 16x; L4 M=7->16 plus N=24->32 3.048x; dlinear exact 1.0; "
            "sensitivity tile_m remains 16, padded ratio stays 13.358; c_sw GEMM cycle formula uses "
            "eff_m not tile_m, so cycles and padded_ops tell different stories.",
            "lowbit resnet18_w4: raw ONNX logical 4,453,192 -> padded 7,663,656 (1.72x incl hidden "
            "entry C expansion; reported 1.416); top convs L7 +811,008, L6 +663,552, L3 +516,096, "
            "L2 +147,456 padded MACs; W4 padded MACs 294,912 vs 221,184 (1.33x); ~29% real conv "
            "MAC reduction estimated if tails masked.",
            "Source: compiler/lowering.py:70-150,310-460,569-690,1280-1310; compiler/packer.py:250-"
            "333; core/spatial2d.py; core/pe.py; driver/common/litenpu_cmd_builder.c:804-815; "
            "software/src/litenpu_hal_sw.c GEMM sim_cycles uses eff_m.",
        ],
        locations=[
            "compiler/lowering.py:70-150",
            "compiler/lowering.py:310-460",
            "compiler/lowering.py:559-690",
            "compiler/lowering.py:1280-1310",
            "compiler/packer.py:250-333",
            "core/spatial2d.py",
            "core/pe.py",
            "driver/common/litenpu_cmd_builder.c:804-815",
        ],
        metrics={
            "padded_ratios": {
                "resnet18": [1.4161, 2.2179],
                "mobilenetv3_small": [1.1663, 1.9493],
                "yolov8n": [1.0585, 2.1074],
                "dlrm_recommender": [13.358, 13.358],
                "resnet18_w4": [1.4161, None],
            },
            "resnet18_head_ratio": 30.72,
            "resnet18_head_ratio_sensitivity": 81.92,
            "mobilenetv3_se_fc_ratio": 32.0,
            "dlrm_l1_ratio": 16.0,
            "dlrm_l4_ratio": 3.0476,
            "resnet18_w4_conv_cycle_share_pct": 97.1,
            "resnet18_w4_raw_to_padded_ratio": 1.72,
            "resnet18_w4_estimated_conv_mac_reduction_pct": 29.0,
            "descriptor_counts": {"resnet18": [84, 59], "mobilenetv3": [279, 174], "yolov8n": [48, 35]},
        },
        recommendation=(
            "Reduce padding waste where it matters: add small-M/1x1 GEMV path or row gating/adaptive "
            "smaller tile_m (also denser per-model geometry selection); add N-tail/K-tail valid "
            "counts (eff_n, k_valid) to descriptors/engine/accumulator/epilogue and spatial im2col "
            "partial c_in blocks so padded lanes are not computed. Fix padded-op accounting to report "
            "both effective-row (M*N_pad*K_pad) and N/K-only/raw-ONNX metrics. Medium-high RTL risk "
            "(lane masking/timing/accumulator); compile-time geometry offers partial software relief."
        ),
        tags=["tile-padding", "small-m", "narrow-conv", "spatial2d", "tile-geometry",
              "rtl-enabler", "shared", "consolidated"],
    ),
    # ------------------------------------------------------------------ MF-10
    dict(
        id="MF-10",
        title="Fixed tile_m=16 reloads W4 weights per M tile and distorts padded-op accounting on small-M shapes",
        layer="compiler_rtl_adjacent",
        component="compiler/lowering.py + core/engine.py",
        stack="shared",
        path_relevance="shared",
        necessity="should_fix",
        criticality="medium",
        finding_class="performance_enabler",
        affected_families=["lowbit"],
        affected_models=["smollm2_w4", "vit_w4"],
        config="baseline",
        shared_scope="family_specific (W4A8 small-M decode/vision shapes)",
        source_family_ids=["lowbit-04-small-m-tiling"],
        summary=(
            "SmolLM sequence M=19 and ViT tokens M=50 are small relative to fixed tile_m=16. Runner "
            "emits ceil(M/tile_m) M tiles carrying actual m_val/eff_m; hardware loops comp_m<eff_m so "
            "padded rows are skipped, but every M tile reloads the full layer weight + group-header "
            "stream and epilogue and adds descriptors. SmolLM all 14 W4 layers use 2 M tiles "
            "(102,400 B weight+header DMA vs 51,200 B one-pass), 144/284 W4 tile dispatches (50.7%); "
            "ViT W4 layers use 4 M tiles (19,968 B vs 4,992 B one-pass). Compiler padded_ops uses "
            "m_padded*n_padded*k_padded and reports smollm2_w4 ratio 2.375 although N/K are exact "
            "multiples (~1.0x real N/K tile compute), making padded ratios misleading."
        ),
        evidence=[
            "smollm2_w4: M=19 -> 2 M tiles/layer (tile_m=16); 14 W4 layers; weight+header DMA "
            "102,400 B vs 51,200 B one-pass; W4 tile dispatches 144/284 (50.7%); reported padded_ratio "
            "2.375.",
            "vit_w4: M=50 -> 4 M tiles/layer; 6 W4 layers; W4 DMA 19,968 B vs 4,992 B one-pass "
            "(matches lowbit-03 per-inf W4 DMA including M-tile reload).",
            "Source: driver/common/litenpu_cmd_builder.c:809-936 emits M_VALID; core/engine.py:2490-"
            "2515 loops comp_m<eff_m; compiler/packer.py:256-333 computes padded_ops with m_padded; "
            "test/profiling/structural.py:719-790 mirrors profile metrics.",
        ],
        locations=[
            "driver/common/litenpu_cmd_builder.c:809-936",
            "driver/common/litenpu_runner.c:1418-1495",
            "core/engine.py:2490-2515",
            "compiler/packer.py:256-333",
            "test/profiling/structural.py:719-790",
        ],
        metrics={
            "smollm2_w4": {
                "m_logical": 19, "tile_m": 16, "m_tiles_per_layer": 2,
                "w4_layers": 14, "w4_dma_bytes_per_inf": 102400,
                "w4_one_pass_bytes": 51200, "w4_tile_share_pct": 50.7,
                "reported_padded_ratio": 2.3753,
            },
            "vit_w4": {
                "m_logical": 50, "tile_m": 16, "m_tiles_per_layer": 4,
                "w4_layers": 6, "w4_dma_bytes_per_inf": 19968,
                "w4_one_pass_bytes": 4992,
            },
        },
        recommendation=(
            "Support larger tile_m (e.g. 32) or weight-stationary reuse/weight cache across M tiles so "
            "M=19 executes in one M tile and weights/headers are fetched once (halves W4 weight DMA and "
            "descriptors on smollm2_w4). Also report effective-row (M*N_pad*K_pad), N/K-only, and raw "
            "ONNX logical/mac metrics so M-row padding is not mistaken for real compute waste; pair "
            "with MF-12 header reduction and MF-04 sensitivity metadata work."
        ),
        tags=["tile-geometry", "small-m", "weight-reload", "w4a8", "padding-metric",
              "rtl-enabler", "lowbit-specific", "consolidated"],
    ),
    # ------------------------------------------------------------------ MF-11
    dict(
        id="MF-11",
        title="Arena planner and bounds checks allocate m_padded*n_padded bytes for single-row GEMM outputs",
        layer="compiler_rtl_adjacent",
        component="compiler/lowering_passes.py + driver/common/litenpu_runner.c",
        stack="shared",
        path_relevance="shared",
        necessity="should_fix",
        criticality="high",
        finding_class="performance_enabler",
        affected_families=["vit"],
        affected_models=["vit_b16"],
        config="baseline",
        shared_scope="family_specific manifestation of shared M=1 arena sizing",
        source_family_ids=["VIT-05"],
        summary=(
            "The static arena planner sizes non-strided GEMM/CONV output roots to "
            "align_up(max(logical_out_bytes, m_padded*n_padded), 64), even when m_rows=1 and hardware "
            "only writes one row; runner_validate_layer_bounds repeats the same m_padded*n_padded "
            "bound. On vit_b16 the 1,600 B pos_embedding constant root is allocated 25,600 B (16x, "
            "80.8% of 31,680 B arena) and the 10 B output head root 256 B. At real ViT dimensions "
            "(e.g. 197x768 pos_embed ~151 KB logical) 16x allocation would exceed 2 MiB, overflowing "
            "small BSS/on-chip budgets. Padding metrics also count M=16 for M=1 const_load_7."
        ),
        evidence=[
            "vit_b16 arena_bytes=31,680; arena plan pos_21_cdq__const_8 size=25,600 B for 1,600 B "
            "logical (1x1600 tensor) = 80.81% of arena; head_120_129_q slot size=256 B for 10 B output.",
            "convnext_tiny arena 4,864 B; whisper_tiny arena 53,312 B; vit_b16 padded_ratio 1.962 "
            "with L8 padded_ops 819,200 vs logical 9,600.",
            "Source: compiler/lowering_passes.py:1710-1718 _plan_static_arena req_out=align_up(max("
            "logical_out_bytes,m_pad*n_pad),64); driver/common/litenpu_runner.c:3150-3225 "
            "runner_validate_layer_bounds uses m_padded*n_padded.",
        ],
        locations=[
            "compiler/lowering_passes.py:1710-1718",
            "driver/common/litenpu_runner.c:3150-3225",
        ],
        metrics={
            "vit_b16_arena_bytes": 31680,
            "vit_b16_pos_const_logical_bytes": 1600,
            "vit_b16_pos_const_root_bytes": 25600,
            "vit_b16_pos_const_arena_pct": 80.81,
            "vit_b16_head_output_logical_bytes": 10,
            "vit_b16_head_slot_bytes": 256,
            "convnext_tiny_arena_bytes": 4864,
            "whisper_tiny_arena_bytes": 53312,
        },
        recommendation=(
            "Compute output arena spans from rows actually written by the hardware schedule (m_rows/"
            "m_eff) and true n_padded/out_c stride rather than m_padded*n_padded when m_rows<tile_m; "
            "mirror the same formula in runner bounds validation. Use effective rows in padded-op "
            "reporting and add 0-ULP/bounds regression for M=1 GEMM constants and single-row heads "
            "(and check real-size arena budgets)."
        ),
        tags=["arena", "bounds", "m-padding", "memory", "constants",
              "vit-specific", "consolidated"],
    ),
    # ------------------------------------------------------------------ MF-12
    dict(
        id="MF-12",
        title="W4A8 GROUP_QUANT headers add +25% weight-stream bytes and a LOAD_GRP_HDR DMA/FSM step per K-tile",
        layer="compiler_rtl_adjacent",
        component="common.py + core/unpack.py",
        stack="shared",
        path_relevance="shared",
        necessity="should_fix",
        criticality="medium",
        finding_class="performance_enabler",
        affected_families=["lowbit"],
        affected_models=["resnet18_w4", "vit_w4", "smollm2_w4"],
        config="baseline",
        shared_scope="family_specific (W4A8 GROUP_QUANT layout)",
        source_family_ids=["lowbit-03-w4-group-header-overhead"],
        summary=(
            "At baseline tile_n=16, tile_k=16, dma_bytes=16 and group_size=16, every W4 K-tile is one "
            "group and is packed with a 32 B group header (2B/channel: 10-bit g_mult + 6-bit g_wzp) "
            "before the 128 B raw nibble tile, adding +25% W4 payload bytes. Because output-stationary "
            "tiling reloads weights per M tile, headers are 17.9-20.0% of W4 weight DMA and 7.6% of "
            "all weights on smollm2_w4; RTL fetches header+weight per group via LOAD_GRP_HDR -> "
            "LOAD_W transitions (cur_w_bytes=grp_hdr+w4_tile). group_size=32 (vit_w4 fc2 UINT4) "
            "halves header overhead to 12.5%. Weights are packed at compile time and unpacked online "
            "by WeightUnpacker; no runtime repack exists."
        ),
        evidence=[
            "resnet18_w4: W4 pack 2,880 B (raw 2,304 + headers 576, +20.0% of raw; header DMA "
            "2,304 B of 11,520 B = 20.0% per inference; header bytes 1.1% of all weights).",
            "vit_w4: W4 pack 4,992 B (raw 4,096 + headers 896, +17.9%); header DMA 3,584 B of "
            "19,968 B = 17.9%; 2.7% of all weights; group_size=32 fc2 header 12.5%.",
            "smollm2_w4: W4 pack 51,200 B (raw 40,960 + headers 10,240, +25.0% raw); headers 7.6% "
            "of all weights; per-inf header DMA 20,480 B of 102,400 B = 20.0% incl M-tile reload.",
            "RTL: common.py:2560-2820 header/tile packing; core/engine.py:2145-2350 LOAD_GRP_HDR/"
            "LOAD_W FSM; core/buffers.py:1030-1140; core/unpack.py:1-308; runner.c:530-580; "
            "cmd_builder.c:160-210.",
        ],
        locations=[
            "common.py:2560-2820",
            "core/engine.py:2145-2350",
            "core/buffers.py:1030-1140",
            "core/unpack.py:1-308",
            "driver/common/litenpu_runner.c:530-580",
            "driver/common/litenpu_cmd_builder.c:160-210",
        ],
        metrics={
            "resnet18_w4": {
                "header_bytes": 576, "raw_bytes": 2304, "header_pct_of_w4": 20.0,
                "header_pct_of_all_weights": 1.1, "weight_dma_bytes_per_inf": 11520,
                "header_dma_bytes_per_inf": 2304, "w4_cycle_share_pct": 3.9,
                "w4_tile_share_pct": 9.8,
            },
            "vit_w4": {
                "header_bytes": 896, "raw_bytes": 4096, "header_pct_of_w4": 17.9,
                "header_pct_of_all_weights": 2.7, "weight_dma_bytes_per_inf": 19968,
                "header_dma_bytes_per_inf": 3584, "w4_cycle_share_pct": 6.2,
                "w4_tile_share_pct": 25.0,
            },
            "smollm2_w4": {
                "header_bytes": 10240, "raw_bytes": 40960, "header_pct_of_w4": 20.0,
                "header_pct_of_all_weights": 7.6, "weight_dma_bytes_per_inf": 102400,
                "header_dma_bytes_per_inf": 20480, "w4_cycle_share_pct": 25.4,
                "w4_tile_share_pct": 50.7,
            },
            "group_size_32_header_pct": 12.5,
        },
        recommendation=(
            "Keep 2B/channel/group metadata but cut stream/FSM cost: (a) reuse each W4 weight/header "
            "N-tile across multiple M tiles (weight-stationary reuse/larger tile_m) so headers are "
            "not refetched per M tile (see MF-10); (b) optionally fetch group metadata into a compact "
            "per-N-tile metadata buffer decoupled from weight beats to remove interleaved header "
            "beats/LOAD_GRP_HDR transitions; (c) support group_size>=tile_k subgroup metadata if "
            "geometry changes (MF-04). Risk medium (weight loader FSM/metadata buffer); recovers "
            "~18-20% W4 weight bytes/header overhead without accuracy change."
        ),
        tags=["w4a8", "group-quant", "weight-layout", "dma", "header-overhead",
              "rtl-enabler", "lowbit-specific", "consolidated"],
    ),
    # ------------------------------------------------------------------ MF-13
    dict(
        id="MF-13",
        title="Serial row-oriented NormReduceEngine dominates transformer simulated cycles",
        layer="compiler_rtl_adjacent",
        component="core/norm_reduce.py + core/engine.py",
        stack="shared",
        path_relevance="shared",
        necessity="should_fix",
        criticality="high",
        finding_class="performance_enabler",
        affected_families=["seq_tf", "vit", "lowbit"],
        affected_models=[
            "bert_base", "gpt2_small", "llama_1b",
            "vit_b16", "convnext_tiny", "whisper_tiny",
            "vit_w4", "smollm2_w4",
        ],
        config="baseline+sensitivity",
        shared_scope="cross_family_shared (transformer/norm models across 3 families)",
        source_family_ids=["SEQ-TF-F02", "lowbit-08-normreduce-rtl"],
        summary=(
            "SEQ_TF baseline models are fully HW-accelerated (0 CPU fallback, 1 segment, 1 submission), "
            "but the peer NormReduceEngine processes LayerNorm/RMSNorm/Softmax rows serially in a "
            "single FSM with 3 passes and iterative divider/isqrt. c_sw simulated cycles put norm+"
            "softmax at 73.7-78.7% of SEQ_TF baseline cycles and 89.8-92.1% at sensitivity geometry; "
            "VIT narrative c_sw shows softmax+LayerNorm 44-63% across vit_b16/convnext_tiny/whisper_tiny; "
            "lowbit models show 80.4% vit_w4 and 61.0% smollm2_w4 norm+softmax while W4 GEMMs are "
            "6.2%/25.4%. c_sw uses an analytic row formula num_rows*(row_bytes+2*c_valid+80) with "
            "80-cycle per-row overhead and padded row_bytes; RTL is single row_mem BRAM/FSM with "
            "microbench reports ~17-23 MiB/s LayerNorm/RMSNorm and ~10-24 MiB/s softmax (below "
            "GEMM/DRAM bandwidth). Direction is consistent across families/geometries; absolute "
            "cycles require RTL/FPGA calibration."
        ),
        evidence=[
            "SEQ_TF baseline c_sw norm+softmax share: bert_base 40,168/51,029=78.72% (LN 20,438, "
            "Softmax 19,730; top layers Softmax 9,865 each, LN 5,109-5,111 each); gpt2_small "
            "33,670/45,712=73.66% (LN 20,436, Softmax 13,234; causal 2 tiles 6,617 each); llama_1b "
            "40,168/53,373=75.26% (RMSNorm 20,438, Softmax 19,730).",
            "SEQ_TF sensitivity norm+softmax rises to 92.12%/89.84%/90.62% of modeled cycles "
            "(40,168/43,605; 33,670/37,476; 40,168/44,325) as larger PE array cuts GEMM cycles while "
            "norm/softmax modeled cycles are fixed.",
            "VIT narrative c_sw: vit_b16 softmax L22 24,405 (43.8%) + LN1/LN2 8,805 each (31.6%); "
            "whisper_tiny softmax 70,661 (52.3%) + LN 25.0%; convnext_tiny LN 63.3%; lowbit vit_w4 "
            "softmax+LN 80.4% of 52,269 cycles, smollm2_w4 RMSNorm+softmax 61.0% of 48,225 cycles.",
            "Source: core/norm_reduce.py:28-150 single row_mem/BRAM + one FSM, 520-1160 serial "
            "ROW_LOAD_P1/SM_P2/NORM_P2/NORM_EMIT passes; core/engine.py:266-271,880-936 peer wiring; "
            "software/src/litenpu_hal_sw.c:1406-1606 analytic row formula; docs microbenchmarks "
            "17-23 MiB/s norm, 10-24 MiB/s softmax (25.6x CPU).",
        ],
        locations=[
            "core/norm_reduce.py:28-150",
            "core/norm_reduce.py:520-1160",
            "core/engine.py:266-271",
            "core/engine.py:880-936",
            "software/src/litenpu_hal_sw.c:1406-1606",
            "test/profiling/c_sw.py:320-370",
        ],
        metrics={
            "seq_tf_norm_softmax_pct_baseline": {
                "bert_base": 78.72, "gpt2_small": 73.66, "llama_1b": 75.26,
            },
            "seq_tf_norm_softmax_pct_sensitivity": {
                "bert_base": 92.12, "gpt2_small": 89.84, "llama_1b": 90.62,
            },
            "seq_tf_total_cycles_baseline": {
                "bert_base": 51029, "gpt2_small": 45712, "llama_1b": 53373,
            },
            "seq_tf_total_cycles_sensitivity": {
                "bert_base": 43605, "gpt2_small": 37476, "llama_1b": 44325,
            },
            "per_norm_layer_cycles": 5109,
            "per_softmax_layer_cycles_non_causal": 9865,
            "per_softmax_layer_cycles_causal": 6617,
            "vit_w4_norm_softmax_pct": 80.4,
            "smollm2_w4_norm_softmax_pct": 61.0,
            "c_sw_model_formula": "num_rows*(row_bytes+2*c_valid+80)",
        },
        recommendation=(
            "RTL enabler (largest modeled transformer speedup): pipeline/multi-row interleave "
            "NormReduceEngine (process several rows concurrently or overlap row DMA with compute), "
            "vectorize reductions across dma_bytes lanes/parallel adder tree, fuse max+sum and "
            "mean+variance passes, replace serial divider/isqrt with pipelined/LUT reciprocal-sqrt, "
            "and reduce per-element emit FSM bubbles. Preserve 0-ULP integer rounding and causal "
            "ROW_INC behavior; risk medium-high (BRAM/area/timing), benefit targets 74-92% of modeled "
            "SEQ_TF cycles and large norm/softmax shares in VIT/lowbit. Validate with RTL/xsim/FPGA "
            "cycle traces because c_sw norm/softmax is analytic."
        ),
        tags=["norm", "softmax", "rtl-throughput", "cycle-dominant", "transformer",
              "rtl-enabler", "shared", "consolidated"],
    ),
    # ------------------------------------------------------------------ MF-14
    dict(
        id="MF-14",
        title="Batch/async/zero-copy fast paths hard-gate on pure_hw_single_seg, excluding multi-step plans",
        layer="shared_common_library",
        component="driver/common",
        stack="shared",
        path_relevance="shared",
        necessity="should_fix",
        criticality="high",
        finding_class="performance_enabler",
        affected_families=["cnn_spatial2d", "seq_tf", "vit", "lowbit", "dense"],
        affected_models=[
            "resnet18", "mobilenetv3_small", "yolov8n(sensitivity)",
            "bert_base", "gpt2_small", "llama_1b(sensitivity)",
            "vit_b16", "convnext_tiny", "whisper_tiny",
            "resnet18_w4", "vit_w4", "dlrm_recommender",
        ],
        config="baseline+sensitivity",
        shared_scope="cross_family_shared (all families with non-pure plans)",
        source_family_ids=["CNN-06", "SEQ-TF-F04", "VIT-07", "dense-13"],
        summary=(
            "litenpu_session_run_batch's submit_batch_ext path, run_async, runner_prepare_async/"
            "submit_async, and runner_run_batch_bo zero-copy all gate on "
            "litenpu_runner_is_pure_hw_single_seg() (0 CPU fallback, num_steps==1, step kind "
            "HW_BAKED_SEG). Only pure baseline plans qualify (yolov8n baseline, dlinear_mlp, SEQ_TF "
            "baseline); plans with any entry PAD/hybrid/CPU fallback fall back to W=1 per-item "
            "synchronous batch (or serial per-frame runner_run_multi in run_batch_bo), with per-"
            "segment submit/fence/BO_SYNC round trips and disabled pipelining. Sensitivity SEQ_TF "
            "(8 CPU transposes -> 13 steps/5 segments/5 submissions) and all VIT/CNN/lowbit/dense "
            "hybrid plans lose batching/async/zero-copy; even 2 allocated arena slots are unused "
            "for pipelining."
        ),
        evidence=[
            "Session flags: resnet18/mobilenetv3 baseline batch/async false; yolov8n baseline true/"
            "true, sensitivity false/false; SEQ_TF baseline true/true, sensitivity false/false with "
            "non_pure_hw_async_uses_sync_fallback=true and generic_batch_window_w1=true; VIT all 3 "
            "false/false (steps 6/2/3); dense dlinear true/true, dlrm false/false (steps 2); lowbit "
            "resnet18_w4/vit_w4 non-pure steps 3/6, smollm2_w4 pure true.",
            "Non-pure runner_run_batch_bo executes serial per-frame runner_run_multi with staging "
            "copies (VIT/CNN/SEQ/dlrm); dlinear adapters call sync single-sample session_run despite "
            "true batch/async fastpath eligibility (see MF-21).",
            "Host mock bo_sync per inference derived: resnet18 4, mobilenetv3 8, yolov8n baseline 2; "
            "vit_b16 6 baseline/10 sensitivity, convnext/whisper 2; dlinear 2; lowbit report "
            "hal_cache_flushes 15/31/43; host probe totals include 2 setup syncs.",
            "Source: driver/common/litenpu_session.c:2506-2514,2873-2896,3210-3245; "
            "driver/common/litenpu_runner.c:5119-5127,5296-5306,5513-5835,5790-5830; "
            "demo/baremetal/main.c:1136-1141.",
        ],
        locations=[
            "driver/common/litenpu_session.c:2506-2514",
            "driver/common/litenpu_session.c:2873-2896",
            "driver/common/litenpu_session.c:3210-3245",
            "driver/common/litenpu_runner.c:5119-5127",
            "driver/common/litenpu_runner.c:5296-5306",
            "driver/common/litenpu_runner.c:5513-5835",
            "driver/common/litenpu_runner.c:5790-5830",
            "demo/baremetal/main.c:1136-1141",
        ],
        metrics={
            "pure_hw_single_seg_baseline": {
                "yolov8n": True, "dlinear_mlp": True, "bert_base": True,
                "gpt2_small": True, "llama_1b": True,
                "smollm2_w4": True, "resnet18": False, "mobilenetv3_small": False,
                "vit_b16": False, "convnext_tiny": False, "whisper_tiny": False,
                "resnet18_w4": False, "vit_w4": False, "dlrm_recommender": False,
            },
            "seq_tf_sensitivity_steps": 13,
            "seq_tf_sensitivity_submissions": 5,
            "vit_steps_baseline": {"vit_b16": 6, "convnext_tiny": 2, "whisper_tiny": 3},
            "dlrm_steps": 2,
            "arena_slots_allocated_default": 2,
        },
        recommendation=(
            "Generalize batching/pipelining beyond pure_hw_single_seg: support prepared multi-step/"
            "multi-request execution with per-slot descriptor+arena state, ordering and cache "
            "maintenance; allow batch grouping of independent HW segments and overlap CPU/hybrid "
            "postpass with next-frame submit; use W>1 where safe instead of W=1 sync fallback. Primary "
            "structural fix is eliminating CPU/hybrid boundaries (MF-02/05/07/08) to restore pure-HW "
            "1-seg; also avoid allocating 2 arena slots when async fastpath is ineligible. Risk medium "
            "(ordering/cache/slot ownership); benefit restores overlap/pipelining across families."
        ),
        tags=["batch", "async", "zero-copy", "pure-hw-single-seg", "fastpath",
              "shared", "consolidated"],
    ),
    # ------------------------------------------------------------------ MF-15
    dict(
        id="MF-15",
        title="Direct-in/out eligibility false negatives block zero-copy for arena reuse, GATHER-first and unaligned heads",
        layer="shared_common_library",
        component="driver/common",
        stack="shared",
        path_relevance="shared",
        necessity="should_fix",
        criticality="high",
        finding_class="performance_enabler",
        affected_families=["cnn_spatial2d", "seq_tf", "vit", "dense", "lowbit"],
        affected_models=[
            "yolov8n", "bert_base", "gpt2_small", "llama_1b",
            "convnext_tiny", "vit_b16", "whisper_tiny",
            "dlrm_recommender", "smollm2_w4", "resnet18_w4", "vit_w4",
        ],
        config="baseline+sensitivity",
        shared_scope="cross_family_shared driver/compiler eligibility (4 source families + lowbit)",
        source_family_ids=["CNN-07", "SEQ-TF-F07", "VIT-10", "dense-06"],
        summary=(
            "runner_compute_direct_in_eligible/direct_out_eligible use raw arena-offset matching "
            "without def-use/liveness: any later non-NOOP layer reading the input offset rejects "
            "direct-in, and any earlier layer writing the output offset rejects direct-out. Every "
            "SEQ_TF model aliases input/output offset 0 with intermediates (e.g. BERT L16 in/L26 out); "
            "pure-HW yolov8n fails direct-in because L2 reads input offset 0 and direct-out because "
            "L1 writes output offset 0; convnext_tiny output offset 512 reuses disjoint LN lifetimes; "
            "SEQ_TF first/last ops (norm/pointwise/transpose) are rejected because only GEMM/CONV2D "
            "first/last are accepted; GATHER-first embedding models (dlrm, smollm2_w4) are explicitly "
            "rejected; direct-out requires n_padded==out_c and exact bytes so unaligned heads (vit "
            "10/16, whisper 20/32, dlrm 24/32, yolo sens 16/32) can never direct-out; small I/O "
            "28/168B, 928B fail 64B alignment. Only dlinear direct-in/out eligible but adapters cannot "
            "pass BOs (MF-18)."
        ),
        evidence=[
            "yolov8n baseline pure_hw_single_seg=true yet direct_in=false reason='later layer L2 also "
            "reads input arena offset'; direct_out=false reason='earlier layer L1 also writes output "
            "arena offset'; arena offsets L0 in0/out2304, L1 out0, L2 in0, L12 out0; blocks bare-metal "
            "run_batch_bo zero-copy even for pure model.",
            "SEQ_TF all 3 direct_in=false/direct_out=false; bert_base L16 reads input offset, L26 "
            "writes output offset; gpt2_small L2/L3; llama_1b L16/L28; input_offset=output_offset=0 "
            "shared by 5-8 offset-0 uses/model; first ops norm/GEMM/pos_add and last ops GEMM/"
            "ELEMWISE_ADD not all accepted; arenas tiny 8,960/16,768/9,152 B so pinning distinct IO "
            "offsets costs little.",
            "VIT: convnext_tiny direct_out rejected because L5 shares output offset 512 after LN "
            "lifetimes end; vit/whisper unaligned heads fail n_padded==out_c/exact-byte check "
            "(10/16, 20/32); direct_in=false reason first non-noop CPU for all.",
            "Dense: dlrm direct_in=false GATHER first op rejected in runner_compute_direct_in; "
            "direct_out=false last hybrid + 32!=24; IO 28B/168B not 64B-aligned; dlinear direct both "
            "true but adapter LOGICAL host views cannot pass BO.",
            "lowbit report: resnet18_w4/vit_w4 direct_in=false (first CPU pad); smollm2_w4 pure HW "
            "but direct in/out=false (GATHER first; earlier offset writer), so zero-copy remains "
            "unavailable despite pure single segment.",
            "Source: driver/common/litenpu_runner.c:2738-2865 direct checks; 5561-5574 zero-copy "
            "gate; compiler/lowering_passes.py:1623-1660/_pack_liveness_pool arena reuse.",
        ],
        locations=[
            "driver/common/litenpu_runner.c:2738-2800",
            "driver/common/litenpu_runner.c:2802-2865",
            "driver/common/litenpu_runner.c:5561-5574",
            "compiler/lowering_passes.py:1623-1660",
            "compiler/lowering_passes.py:1580-1720",
            "driver/common/litenpu_session.c:sess_is_zero_copy_eligible",
            "demo/baremetal/main.c:1148-1154",
        ],
        metrics={
            "yolov8n_direct_in": False,
            "yolov8n_direct_out": False,
            "seq_tf_direct_in": {"bert_base": False, "gpt2_small": False, "llama_1b": False},
            "seq_tf_direct_out": {"bert_base": False, "gpt2_small": False, "llama_1b": False},
            "convnext_tiny_direct_out": False,
            "convnext_tiny_shared_output_offset": 512,
            "vit_b16_direct_out": False,
            "whisper_tiny_direct_out": False,
            "dlrm_direct_in": False,
            "dlrm_direct_out": False,
            "dlrm_io_bytes": [28, 168],
            "dlinear_direct_in": True,
            "dlinear_direct_out": True,
            "seq_tf_input_output_offsets": [0, 0],
        },
        recommendation=(
            "Replace raw offset guards with def-use/liveness checks proving no later input read "
            "before overwrite and no live earlier output at final write; alternatively let compiler "
            "arena planner pin distinct IO offsets when direct IO requested. Extend eligible first/last "
            "ops beyond GEMM/CONV2D to norm/pointwise/transpose/GATHER/DMA2D with contiguous RAW/"
            "layout-size/alignment checks; allow masked/prefix/strided output for unaligned heads and "
            "64B-padded frame strides for tiny frames; expose BO import/IOBinding in adapters and pair "
            "with MF-18/MF-25. Add unit tests for pure-HW arena-reuse and GATHER models; risk medium "
            "(cache coherency, tail bytes)."
        ),
        tags=["direct-io", "zero-copy", "arena-liveness", "eligibility", "gather",
              "unaligned-head", "shared", "consolidated"],
    ),
    # ------------------------------------------------------------------ MF-16
    dict(
        id="MF-16",
        title="Runner syncs/copies entire arena BO at every CPU/hybrid boundary instead of range sync",
        layer="shared_common_library",
        component="driver/common",
        stack="shared",
        path_relevance="shared",
        necessity="should_fix",
        criticality="high",
        finding_class="performance_enabler",
        affected_families=["cnn_spatial2d", "seq_tf", "vit", "lowbit", "dense"],
        affected_models=[
            "resnet18", "mobilenetv3_small", "yolov8n", "bert_base", "gpt2_small",
            "llama_1b", "vit_b16", "convnext_tiny", "whisper_tiny",
            "resnet18_w4", "vit_w4", "smollm2_w4", "dlinear_mlp", "dlrm_recommender",
        ],
        config="baseline+sensitivity",
        shared_scope="cross_family_shared (all families; Linux BO_SYNC/baremetal cache/DMA sync)",
        source_family_ids=["CNN-14", "VIT-08", "dense-10"],
        summary=(
            "runner_flush_arena_cpu_dirty/runner_flush_hw_dirty call litenpu_bo_sync(arena_bo) on the "
            "whole arena allocation (and onchip fallback BO) instead of litenpu_bo_sync_range over "
            "tracked dirty spans, even though litenpu_bo_sync_range exists and is unused by runner. "
            "Sync count scales with CPU/hybrid steps and output copy; on Linux each sync is an "
            "NPU_IOC_BO_SYNC ioctl per BO, on bare-metal full D-cache/L2 maintenance, and runner also "
            "does host-staging copies. Runner creates 2 arena slots by default even when async is "
            "ineligible, and epilogue BO carries extra tile_n*12 tail; dense shows 4 BO allocations "
            "(11,584 B dlinear / 107,136 B dlrm). Derived host driver-probe bo_sync per inference: "
            "resnet18 4, mobilenetv3 8, yolov8n 2, vit_b16 6 (10 sensitivity), convnext/whisper 2, "
            "dlinear 2."
        ),
        evidence=[
            "driver/common/litenpu_runner.c:2424-2478 runner_flush_arena_cpu_dirty/hw_dirty call "
            "litenpu_bo_sync(arena_bo) full size and sync onchip fallback BO; litenpu_bo.c:1346-1412 "
            "exposes litenpu_bo_sync_range (unused by runner); hybrid boundaries at 4740/4759/4823/"
            "4860 and step/output boundaries at 5176/5192/5209/5232.",
            "c_sw cache_sync_count: resnet18 4 base/4 sens, mobilenetv3 8 base/12 sens, yolov8n 2 "
            "base/6 sens; vit_b16 6 base/10 sens, convnext 2, whisper 2; SEQ_TF 2 base/10 sens; "
            "dense dlinear 3 syncs/5 HAL flushes, dlrm 2 syncs/6 flushes.",
            "Host driver probe derived bo_sync_calls_per_run: resnet18 4, mobilenetv3 8, yolov8n "
            "baseline 2; vit_b16 6 baseline/10 sensitivity, convnext 2, whisper 2; dlinear 2; "
            "process_wraps totals include 2 extra setup syncs (e.g. resnet18 10 total over 2 runs; "
            "vit_b16 14 base/22 sens).",
            "Dense arena/BO detail: dlinear arena 2,048 B (input 1,024 B, output 512 B), arena BOs "
            "2 slots=4,096 B, total 4 BO allocs=11,584 B (weights 6,144, arena 4,096, lut/epilogue "
            "1,344), epilogue extra tail; dlrm arena 12,352 B, 4 allocs=107,136 B (weights 73,728, "
            "arena 24,704, lut/epilogue 8,704).",
            "Source: driver/common/litenpu_runner.c:2416-2478,4280-4360,5018-5074; "
            "driver/common/litenpu_bo.c:1346-1412; driver/common/litenpu_runner.c:5563-5574.",
        ],
        locations=[
            "driver/common/litenpu_runner.c:2416-2478",
            "driver/common/litenpu_runner.c:4280-4360",
            "driver/common/litenpu_runner.c:4700-4885",
            "driver/common/litenpu_runner.c:5018-5074",
            "driver/common/litenpu_runner.c:5170-5235",
            "driver/common/litenpu_bo.c:1346-1412",
            "driver/backends/backend_npu_dev.c:722-770",
        ],
        metrics={
            "c_sw_cache_sync_count": {
                "resnet18": [4, 4], "mobilenetv3_small": [8, 12], "yolov8n": [2, 6],
                "vit_b16": [6, 10], "convnext_tiny": [2, 2], "whisper_tiny": [2, 2],
                "bert_base": [2, 10], "gpt2_small": [2, 10], "llama_1b": [2, 10],
                "dlinear_mlp": [3, 3], "dlrm_recommender": [2, 2],
            },
            "host_bo_sync_calls_per_run_baseline": {
                "resnet18": 4, "mobilenetv3_small": 8, "yolov8n": 2,
                "vit_b16": 6, "convnext_tiny": 2, "whisper_tiny": 2, "dlinear_mlp": 2,
            },
            "vit_b16_bo_sync_calls_sensitivity": 10,
            "dlinear_bo_alloc_bytes": 11584,
            "dlrm_bo_alloc_bytes": 107136,
            "dlinear_arena_bytes": 2048,
            "dlrm_arena_bytes": 12352,
            "default_arena_slots": 2,
            "bo_alloc_calls_per_model": 4,
        },
        recommendation=(
            "Use litenpu_bo_sync_range over exact live/dirty spans (or one coalesced arena range per "
            "step), skip onchip fallback sync when unused, and coalesce adjacent boundaries; allocate "
            "one arena slot unless async/multi-slot concurrency is requested and avoid epilogue tail "
            "over-allocation where bounds permit. Combine with direct caller IO BOs/subviews (MF-15/"
            "MF-18) and range-aware baremetal cache maintenance (MF-24). Measure with realistic arena/"
            "IO sizes on target."
        ),
        tags=["bo-sync", "arena", "dirty-range", "memcpy", "cache-maintenance",
              "shared", "consolidated"],
    ),
    # ------------------------------------------------------------------ MF-17
    dict(
        id="MF-17",
        title="Session/runner host path uses scalar byte-by-byte layout loops and staging<->arena double copy",
        layer="shared_common_library",
        component="driver/common",
        stack="linux",
        path_relevance="linux",
        necessity="should_fix",
        criticality="medium",
        finding_class="performance_enabler",
        affected_families=["cnn_spatial2d", "vit", "lowbit", "seq_tf", "dense"],
        affected_models=[
            "resnet18", "mobilenetv3_small", "yolov8n", "vit_b16", "convnext_tiny",
            "whisper_tiny", "resnet18_w4", "vit_w4", "smollm2_w4",
            "bert_base", "gpt2_small", "llama_1b", "dlinear_mlp", "dlrm_recommender",
        ],
        config="baseline+sensitivity",
        shared_scope="cross_family_shared host session/runner path",
        source_family_ids=["CNN-09", "VIT-11", "lowbit-11-session-staging-layout"],
        summary=(
            "sess_pack_layout_to_nhwc/unpack in driver/common/litenpu_session.c iterate scalar nested "
            "N/H/W/C loops and copy each byte (inner elem_bytes loop, so FP32 copies 4 bytes per "
            "element). Session input staging is copied again into runner arena by "
            "runner_prepare_bindings_and_inputs, and arena output is copied back to staging before "
            "dequant/unpack in runner_copy_out_item. Same helpers shared by Linux/ORT/ET sessions "
            "(SEQ_TF/dense raw 3D/2D views skip layout transpose but still pay staging double-copy + "
            "FP32 quant/dequant). Host mock residual boundary times are small on compact proxies "
            "(resnet18 other ~4.2 us/quant ~3.5 us of 3.1 ms session mock wall; vit ~3-10 us; lowbit "
            "resnet ~4.7 us/quant ~3.1 us) because mock tile emulation dominates, but scalar loops and "
            "copies scale linearly with real IO (e.g. 640x640 RGB FP32 = 1.23M elements). Attribution "
            "note: VIT-11 was emitted with stack=linux path=shared; canonicalized here to linux/linux "
            "to match CNN-09/lowbit-11 and README guidance."
        ),
        evidence=[
            "driver/common/litenpu_session.c:1786-1925 nested N/H/W/C scalar loops with "
            "'for b in range(elem_bytes) dst[b]=sp[b]'; 2102-2142 calls sess_pack_layout_to_nhwc then "
            "litenpu_cpu_quantize_f32; 2246-2294 dequantize then sess_unpack_nhwc_to_layout; "
            "staging_host cache 29 references.",
            "driver/common/litenpu_runner.c:5018-5024 memcpy host staging -> arena input; 5074 memcpy "
            "arena -> host staging output; runner_copy_out_item/ prepare_bindings_and_inputs.",
            "CNN/VIT/lowbit proxy values: resnet18 layout_in 3,072 B / quant_in 768 B / total copy "
            "4,658 B; mobilenetv3 5 passes/18,482 B; yolov8n 6 passes/34,560 B; vit_b16 5/3,578 B; "
            "convnext 5/4,658 B; whisper 4/9,728 B; resnet18_w4 5/4,658 B; vit_w4 5/3,578 B; "
            "smollm2_w4 3/6,156 B (failed driver probe boundary timing excluded).",
            "VIT-11 vs CNN-09/lowbit-11: same session code and copy behavior; stack/path mismatch "
            "reconciled in consolidated finding (linux/linux).",
        ],
        locations=[
            "driver/common/litenpu_session.c:1197-1237",
            "driver/common/litenpu_session.c:1786-1960",
            "driver/common/litenpu_session.c:2009-2143",
            "driver/common/litenpu_session.c:2238-2295",
            "driver/common/litenpu_runner.c:4960-5105",
            "driver/common/litenpu_cpu_fallback.c:621-699",
        ],
        metrics={
            "copy_passes_bytes": {
                "resnet18": [5, 4658], "mobilenetv3_small": [5, 18482],
                "yolov8n": [6, 34560], "vit_b16": [5, 3578],
                "convnext_tiny": [5, 4658], "whisper_tiny": [4, 9728],
                "resnet18_w4": [5, 4658], "vit_w4": [5, 3578],
                "smollm2_w4": [3, 6156], "dlinear_mlp": [4, 4608],
                "dlrm_recommender": [3, 868], "seq_tf_models": [4, 6496],
            },
            "scalar_layout_loops": True,
            "staging_double_copy": True,
            "layout_input_elements": {"vit_b16": 588, "convnext_tiny": 768},
            "host_probe_boundary_residual_us": {
                "resnet18_other": 4.220, "resnet18_quant": 3.496,
                "vit_b16_other": 3.185, "resnet18_w4_other": 4.660,
                "vit_w4_other": 2.510,
            },
        },
        recommendation=(
            "Replace byte-scalar transpose/unpack with blocked/vectorized NCHW<->NHWC / NCL<->NLC "
            "kernels and fuse layout transpose with FP32 quantize/dequantize into one read/write pass; "
            "remove staging->arena->staging double copy by writing directly into a pinned arena view or "
            "importing a BO-backed view (MF-18); keep shape-cache reuse; preserve mixed INT32 dtype "
            "handling; measure on target with realistic shapes (224x224/640x640, token batches). "
            "Risk low-medium (memory ownership); benefit scales with real IO bytes."
        ),
        tags=["session", "layout-transpose", "scalar-loops", "double-copy", "staging",
              "driver-common", "consolidated"],
    ),
    # ------------------------------------------------------------------ MF-18
    dict(
        id="MF-18",
        title="ORT/ExecuTorch LOGICAL FP32 views force 3-6 staging/quant copy passes and prevent BO zero-copy",
        layer="runtime_adapter_code",
        component="onnxruntime",
        stack="linux",
        path_relevance="linux",
        necessity="should_fix",
        criticality="high",
        finding_class="performance_enabler",
        affected_families=["cnn_spatial2d", "seq_tf", "vit", "lowbit", "dense"],
        affected_models=[
            "resnet18", "mobilenetv3_small", "yolov8n", "bert_base", "gpt2_small",
            "llama_1b", "vit_b16", "convnext_tiny", "whisper_tiny", "resnet18_w4",
            "vit_w4", "smollm2_w4", "dlinear_mlp", "dlrm_recommender",
        ],
        config="baseline+sensitivity",
        shared_scope="cross_family_shared adapters (ORT + ExecuTorch share boundary contract)",
        source_family_ids=["CNN-08", "SEQ-TF-F05", "VIT-11", "lowbit-09-adapter-logical-boundary", "dense-08"],
        summary=(
            "Both framework adapters fill tensor views with LITENPU_IO_LAYOUT_LOGICAL and pass host "
            "pointers without a BO (ORT :716; ET :462). Session therefore stages/transposes/quantizes/"
            "dequantizes and copies staging->arena->staging: CNN RGB image models 5-6 copy passes "
            "(4,658/18,482/34,560 B proxies; yolov8n adds NHWC->NCHW output unpack, layout in/out 1/1); "
            "SEQ_TF ndim-3 RAW layout needs no transpose but 4 passes/6,496 B (FP32 quantize/dequantize, "
            "staging->arena->staging); VIT vit/convnext 5 passes/3,578/4,658 B, whisper 4/9,728 B; "
            "lowbit W4 image models 5/4,658/3,578 B; smollm2_w4 INT32 tokens pass directly with 3 "
            "passes/6,156 B output staging+dequant; dense dlinear 4/4,608 B, dlrm 3/868 B. Host mock "
            "boundary fractions are small on tiny proxies (0.08-3.5% except failed probes) because mock "
            "C tile emulation dominates; costs scale with real input/output tensor sizes. No "
            "IOBinding/BO path is exposed by adapters, so even direct-IO-eligible dlinear cannot skip "
            "staging."
        ),
        evidence=[
            "adapters/onnxruntime/litenpu_ort_custom_op.c:714-717 and adapters/executorch/"
            "litenpu_et_backend.cpp:458-467 set LITENPU_IO_LAYOUT_LOGICAL; session.c:1197-1237,"
            "2102-2142,2246-2294 runs staging/quantize/dequantize/unpack every call.",
            "CNN: resnet18 5 passes/4,658 B layout 1/0 quant/dequant 1/1; mobilenetv3 5/18,482 B; "
            "yolov8n 6/34,560 B layout 1/1.",
            "SEQ_TF all 3: layout 0/0 RAW ndim=3; FP32 quantize in=1/dequantize out=1; 4 passes "
            "6,496 B (928 B quant->staging, 928 staging->arena, 928 arena->staging, 3,712 dequant); "
            "host mock boundary 0.65-1.26% of session wall on 928 B proxies (host-only).",
            "VIT: vit 5/3,578 B layout in 588 elems; convnext 5/4,658 B layout in 768 elems; whisper "
            "4/9,728 B layout 0/0 (C=1 bypass), output dequant largest 7,680 B FP32.",
            "lowbit: resnet18_w4 5/4,658 B, vit_w4 5/3,578 B, smollm2_w4 3/6,156 B (INT32 token input "
            "mapped matching dtype, layout 0/0, output dequant only). SMolLM/dLRM failed driver "
            "probes provide no valid boundary timing and their 100% boundary hints are excluded.",
            "dense: dlinear 4/4,608 B layout 0/0 FP32 1/1; dlrm 3/868 B layout 0/0 FP32 0/1; host "
            "dlinear probe quant 0.0051 ms, dequant 0.00048 ms, other boundary 0.00076 ms of 0.091 ms "
            "session_run (host-only); dlrm failed probe excluded.",
        ],
        locations=[
            "adapters/onnxruntime/litenpu_ort_custom_op.c:695-725",
            "adapters/onnxruntime/litenpu_ort_custom_op.c:760-850",
            "adapters/executorch/litenpu_et_backend.cpp:447-495",
            "driver/common/litenpu_session.c:1248-1450",
            "driver/common/litenpu_session.c:2009-2295",
            "driver/common/litenpu_runner.c:5018-5074",
            "driver/common/litenpu_cpu_fallback.c:621-699",
        ],
        metrics={
            "copy_passes_bytes": {
                "resnet18": [5, 4658], "mobilenetv3_small": [5, 18482],
                "yolov8n": [6, 34560], "bert_base": [4, 6496],
                "gpt2_small": [4, 6496], "llama_1b": [4, 6496],
                "vit_b16": [5, 3578], "convnext_tiny": [5, 4658],
                "whisper_tiny": [4, 9728], "resnet18_w4": [5, 4658],
                "vit_w4": [5, 3578], "smollm2_w4": [3, 6156],
                "dlinear_mlp": [4, 4608], "dlrm_recommender": [3, 868],
            },
            "layout_transpose_in_out": {
                "resnet18": [1, 0], "mobilenetv3_small": [1, 0], "yolov8n": [1, 1],
                "seq_tf_models": [0, 0], "vit_b16": [1, 0], "convnext_tiny": [1, 0],
                "whisper_tiny": [0, 0], "resnet18_w4": [1, 0], "vit_w4": [1, 0],
                "smollm2_w4": [0, 0], "dlinear_mlp": [0, 0], "dlrm_recommender": [0, 0],
            },
            "fp32_quant_dequant": {
                "resnet18": [1, 1], "mobilenetv3_small": [1, 1], "yolov8n": [1, 1],
                "seq_tf_models": [1, 1], "vit_b16": [1, 1], "convnext_tiny": [1, 1],
                "whisper_tiny": [1, 1], "resnet18_w4": [1, 1], "vit_w4": [1, 1],
                "smollm2_w4": [0, 1], "dlinear_mlp": [1, 1], "dlrm_recommender": [0, 1],
            },
            "excluded_failed_probe_models": ["dlrm_recommender", "smollm2_w4"],
        },
        recommendation=(
            "Expose a BO-backed tensor/IOBinding path in both ORT and ExecuTorch adapters so session/"
            "runner imports 64B-aligned external BO/device views and skips staging double copy; pass "
            "through RAW quantized/INT32 tensors when possible; fuse layout transpose with FP32 "
            "quantize/dequantize using blocked/vectorized kernels; reuse buffers; add representative-"
            "size IO timing (224x224/640x640, LLaMA token batch) so proxy boundary fractions do not "
            "mislead. Preserve mixed-dtype semantics (INT32 tokens). Risk low-medium (API/ownership); "
            "benefit proportional to real IO bytes."
        ),
        tags=["adapter", "logical-layout", "fp32-boundary", "staging", "copy-passes",
              "zero-copy", "onnxruntime", "executorch", "consolidated"],
    ),
    # ------------------------------------------------------------------ MF-19
    dict(
        id="MF-19",
        title="Default disabled fallback policy delegates zero subgraphs when compiled package has CPU boundary layers",
        layer="runtime_adapter_code",
        component="onnxruntime",
        stack="linux",
        path_relevance="linux",
        necessity="must_fix",
        criticality="high",
        finding_class="performance_enabler",
        affected_families=["cnn_spatial2d", "vit", "lowbit", "seq_tf"],
        affected_models=[
            "resnet18", "mobilenetv3_small", "yolov8n(sensitivity)",
            "vit_b16", "convnext_tiny", "whisper_tiny",
            "resnet18_w4", "vit_w4",
            "bert_base", "gpt2_small", "llama_1b",
        ],
        config="baseline+sensitivity",
        shared_scope="cross_family_shared adapter policy (4 families; dense dlinear has distinct MF-20 root cause)",
        source_family_ids=["CNN-10", "SEQ-TF-F06", "VIT-12", "VIT-13", "lowbit-10-disabled-policy-blocked"],
        summary=(
            "Both adapters default fallback_policy=disabled (ORT litenpu_ort_custom_op.c:506; ET "
            "litenpu_et_backend.cpp:161). ep_partitioner/aot_partitioner reject a candidate cluster "
            "if the compiled package contains any non-HW_ACCELERATED layer outside the small "
            "_BOUNDARY_PASS_OPS allowlist (NOP/FLATTEN_RESHAPE/QUANTIZE_INPUT/DEQUANTIZE_OUTPUT; PAD "
            "is not included), and also count constant-weight DequantizeLinear metadata as predicate-"
            "rejected. Compiler entry PAD (baseline CNN/VIT/lowbit) or sensitivity CPU transposes "
            "(SEQ_TF) cause 0 custom subgraphs/all nodes on CPU under default disabled policy, while "
            "auto_cpu delegates 1 subgraph with 0 remaining CPU nodes. The failure is silent full-CPU "
            "fallback on default deployment unless policy is configured or compiler boundary is fixed. "
            "Contrast: smollm2_w4 pure-HW disabled succeeds (1 subgraph, 145 delegated); yolov8n "
            "baseline disabled succeeds (1/55 nodes); dense dlinear's disabled failure has a distinct "
            "Add/POINTWISE fusion predicate root cause (MF-20); dlrm disabled succeeds 1/12 nodes."
        ),
        evidence=[
            "CNN: resnet18 disabled 0 subgraphs/58 remaining CPU vs auto_cpu 1/42 delegated; "
            "mobilenetv3 0/178 vs 1/136; yolov8n baseline disabled 1/55, sensitivity 0/65; rejected "
            "reasons include const_weight_dequantize 16/42/10 + compiler CPU entry PAD layer.",
            "SEQ_TF sensitivity: compiler_non_boundary_cpu_layers=8 per model "
            "(hw_constraints_not_met:TRANSPOSE_2D); disabled_subgraphs=0, remaining CPU nodes "
            "131/142/153; auto_cpu 1 subgraph delegated 119/127/139, remaining 0.",
            "VIT: disabled 0 subgraphs remaining CPU vit 89/convnext 42/whisper 93; auto_cpu 1 "
            "subgraph delegated 77/36/81; predicate rejects const DQ 12/6/12 + compiler entry PAD; "
            "ET AOT disabled also rejects non-HW layers and ET runtime defaults disabled.",
            "lowbit: resnet18_w4 disabled 0/58 remaining CPU (const DQ 16 rejects), vit_w4 0/81 "
            "(const DQ 8), compiler_policy_blocked=true due entry PAD; auto_cpu 1/42 and 1/73; "
            "smollm2_w4 disabled 1/145/0 (pure HW).",
            "Source: adapters/onnxruntime/ep_partitioner.py:37-45,330-369; adapters/onnxruntime/"
            "litenpu_ort_custom_op.c:506-523; adapters/executorch/aot_partitioner.py:197-209; "
            "adapters/executorch/litenpu_et_backend.cpp:161-163; compiler/lowering_passes.py:402-520.",
        ],
        locations=[
            "adapters/onnxruntime/ep_partitioner.py:37-45",
            "adapters/onnxruntime/ep_partitioner.py:330-369",
            "adapters/onnxruntime/litenpu_ort_custom_op.c:500-540",
            "adapters/executorch/aot_partitioner.py:197-209",
            "adapters/executorch/litenpu_et_backend.cpp:150-175",
            "compiler/lowering_passes.py:402-520",
            "test/profiling/adapter_analysis.py",
        ],
        metrics={
            "default_fallback_policy": "disabled",
            "disabled_subgraphs": {
                "resnet18": 0, "mobilenetv3_small": 0, "yolov8n_baseline": 1,
                "yolov8n_sensitivity": 0, "bert_base_sensitivity": 0,
                "gpt2_small_sensitivity": 0, "llama_1b_sensitivity": 0,
                "vit_b16": 0, "convnext_tiny": 0, "whisper_tiny": 0,
                "resnet18_w4": 0, "vit_w4": 0, "smollm2_w4": 1, "dlrm_recommender": 1,
            },
            "auto_cpu_subgraphs": 1,
            "auto_cpu_delegated_nodes": {
                "resnet18": 42, "mobilenetv3_small": 136, "yolov8n_baseline": 55,
                "bert_base_sensitivity": 119, "gpt2_small_sensitivity": 127,
                "llama_1b_sensitivity": 139, "vit_b16": 77, "convnext_tiny": 36,
                "whisper_tiny": 81, "resnet18_w4": 42, "vit_w4": 73,
                "smollm2_w4": 145, "dlrm_recommender": 12,
            },
            "disabled_remaining_cpu_nodes": {
                "resnet18": 58, "mobilenetv3_small": 178, "yolov8n_sensitivity": 65,
                "bert_base_sensitivity": 131, "gpt2_small_sensitivity": 142,
                "llama_1b_sensitivity": 153, "vit_b16": 89, "convnext_tiny": 42,
                "whisper_tiny": 93, "resnet18_w4": 58, "vit_w4": 81,
            },
            "const_dq_predicate_rejections": {
                "resnet18": 16, "mobilenetv3_small": 42, "yolov8n": 10,
                "bert_base_sensitivity": 12, "gpt2_small_sensitivity": 15,
                "llama_1b_sensitivity": 14, "vit_b16": 12, "convnext_tiny": 6,
                "whisper_tiny": 12, "resnet18_w4": 16, "vit_w4": 8,
            },
        },
        recommendation=(
            "Fix compiler CPU boundaries MF-02/MF-05 first so baseline/sensitivity plans stay pure HW; "
            "additionally make adapters auto-select or explicitly warn on auto_cpu when compiler CPU "
            "layers exist (or expose explicit fallback policy diagnostics), and make the partitioner "
            "split clusters around non-delegatable boundary ops (running PAD/transpose as host node "
            "with rest delegated) instead of rejecting the whole cluster. Review predicate treatment "
            "of constant-weight DequantizeLinear metadata for QDQ/MatMulNBits; add disabled vs "
            "auto_cpu adapter tests for CNN/VIT/SEQ_TF/lowbit; do not silently downgrade policy."
        ),
        tags=["adapter", "disabled-policy", "partitioner", "delegation", "cpu-fallback",
              "must-fix", "shared", "consolidated"],
    ),
    # ------------------------------------------------------------------ MF-20
    dict(
        id="MF-20",
        title="CORE_BASE Add/ReLU fusion rejected by ORT/ET predicate (missing POINTWISE), disabling dlinear delegation",
        layer="runtime_adapter_code",
        component="onnxruntime",
        stack="linux",
        path_relevance="linux",
        necessity="should_fix",
        criticality="high",
        finding_class="performance_enabler",
        affected_families=["dense"],
        affected_models=["dlinear_mlp"],
        config="baseline+sensitivity",
        shared_scope="family_specific predicate/compiler mismatch (CORE_BASE MLP)",
        source_family_ids=["dense-04"],
        summary=(
            "dlinear_mlp is a CORE_BASE model whose QDQ MatMul+Add+Relu lowers to two GEMMs with "
            "fused bias and ReLU activation (no POINTWISE feature required). The ORT/ET node predicate "
            "can_partition_onnx_node rejects the two bias Add nodes because HWFeature.POINTWISE is "
            "absent (missing_feature:POINTWISE=2), splitting the graph into zero valid convex "
            "subgraphs. Default disabled policy returns 0 custom subgraphs / 14 remaining CPU nodes, "
            "while auto_cpu delegates 12 nodes in 1 subgraph / 0 remaining CPU; compiler policy "
            "cross-check shows 0 CPU layers and 2 pure HW GEMMs (no compiler blocker). The only "
            "CORE_BASE MLP silently fails to offload under default policy."
        ),
        evidence=[
            "adapter_analysis.partitioners.disabled: custom_subgraphs=0, delegated_nodes_estimate=0, "
            "remaining_cpu_nodes_count=14; predicate_rejected_by_reason={'const_weight_dequantize': "
            "2, 'missing_feature:POINTWISE': 2} (Add=2, DequantizeLinear=2).",
            "auto_cpu: custom_subgraphs=1, delegated_nodes_estimate=12, remaining_cpu_nodes_count=0, "
            "pkg_bytes=7,616; compiler_policy_cross_check.compiler_non_boundary_cpu_layers=[] "
            "(2 pure HW GEMM layers, 0 CPU fallback).",
            "Source: adapters/executorch/aot_partitioner.py can_partition_onnx_node POINTWISE op set "
            "(shared predicate used by ORT ep_partitioner); compiler/lowering_passes.py "
            "_linear_needs_pointwise accepts fused Add/ReLU on CORE_BASE; adapters/onnxruntime/"
            "ep_partitioner.py partition_onnx_for_litenpu.",
        ],
        locations=[
            "adapters/executorch/aot_partitioner.py:can_partition_onnx_node",
            "adapters/onnxruntime/ep_partitioner.py:partition_onnx_for_litenpu",
            "compiler/lowering_passes.py:_linear_needs_pointwise",
        ],
        metrics={
            "disabled_subgraphs": 0,
            "disabled_remaining_cpu_nodes": 14,
            "auto_cpu_subgraphs": 1,
            "auto_cpu_delegated_nodes": 12,
            "compiler_cpu_layers": 0,
            "missing_pointwise_rejections": 2,
            "const_dq_rejections": 2,
        },
        recommendation=(
            "Teach the disabled-policy predicate to accept Add/ReLU/Clip nodes fused into a preceding "
            "MatMul/Gemm for CORE_BASE (mirror _linear_needs_pointwise or query compiled capability), "
            "or default/document auto_cpu for CORE_BASE; add an adapter test asserting dlinear "
            "delegates under disabled; keep shared ET/ORT predicate consistent."
        ),
        tags=["adapter", "partitioner", "disabled-policy", "fusion", "core-base",
              "dense-specific", "consolidated"],
    ),
    # ------------------------------------------------------------------ MF-21
    dict(
        id="MF-21",
        title="Adapter execute path is single-sample with per-call mutex and heap view allocations",
        layer="runtime_adapter_code",
        component="executorch",
        stack="linux",
        path_relevance="linux",
        necessity="should_fix",
        criticality="medium",
        finding_class="performance_enabler",
        affected_families=["cnn_spatial2d", "vit", "dense"],
        affected_models=[
            "resnet18", "mobilenetv3_small", "yolov8n",
            "vit_b16", "convnext_tiny", "whisper_tiny", "dlinear_mlp",
        ],
        config="baseline+sensitivity",
        shared_scope="cross_family_shared adapter runtime overhead (strongest on tiny graphs)",
        source_family_ids=["CNN-11", "VIT-13", "dense-09"],
        summary=(
            "ExecuTorch LiteNPUETBackend::execute allocates std::vector<TensorView> outer views and "
            "impl_.execute allocates two more std::vector<litenpu_tensor_view_t> C-view arrays on every "
            "inference, takes handle->mu mutex, and calls litenpu_delegate_execute -> "
            "litenpu_session_run synchronously per sample. ORT uses fixed stack views for <=16 IO but "
            "also locks its kernel mutex and session/pthread mutex per synchronous single-sample "
            "session_run. Neither adapter uses session run_batch/async APIs even when the model is "
            "pure-HW batch/async eligible (e.g. dlinear flags true/true with only 13 c_sw control "
            "cycles; pure-HW dense graphs pay fixed host allocation/lock overhead). Only CNN-11 "
            "rated optional/low; VIT-13/dense-09 raised to should_fix/medium for combined/per-call "
            "overhead; consolidated rating medium (disabled-policy part of VIT-13 is MF-19)."
        ),
        evidence=[
            "adapters/executorch/litenpu_et_backend.cpp:250-292 execute() creates std::vector "
            "views(total), MutexGuard lock(handle->mu), impl_.execute creates std::vector<c_ins>/"
            "c_outs (2 heap allocs per call), calls litenpu_delegate_execute -> session_run.",
            "adapters/onnxruntime/litenpu_ort_custom_op.c:242-243 pthread_mutex_lock(&kernel->mu) "
            "around litenpu_session_run; stack views <=16 IO; session locks OS mutex; batch API unused.",
            "dense dlinear: session_boundary run_batch_fastpath_eligible=True, "
            "async_submit_fastpath_eligible=True, session_lock_held_during_sync_run=true; c_sw total "
            "1,557 cycles with other_runtime_control=13 cycles; tiny graph dominated by fixed host work.",
            "CNN/VIT host mock session_run ~3.115 ms resnet/0.451 ms vit_b16 baseline (host-only; "
            "mock tile emulation dominates so allocation/lock impact is not separately quantified).",
        ],
        locations=[
            "adapters/executorch/litenpu_et_backend.cpp:250-305",
            "adapters/onnxruntime/litenpu_ort_custom_op.c:242-243",
            "driver/common/litenpu_session.c:2415",
            "driver/common/litenpu_runner.c:litenpu_runner_prepare_async",
        ],
        metrics={
            "et_per_call_view_vectors": 3,
            "et_heap_allocations_per_execute": 2,
            "et_handle_mutex_guards": 3,
            "ort_stack_io_max": 16,
            "ort_mutex_guard": 1,
            "batch_api_used_by_adapters": False,
            "dlinear_batch_async_eligible": True,
            "dlinear_c_sw_total_cycles": 1557,
            "dlinear_c_sw_control_cycles": 13,
        },
        recommendation=(
            "Use handle-owned/stack/thread-local fixed view arrays in ET (eliminate per-call vectors), "
            "avoid double adapter+session locking for single-thread requirements, and expose/wire batch "
            "or async execution for pure-HW models so the existing batch window is used; measure on "
            "target host workloads before prioritizing; risk low."
        ),
        tags=["adapter", "executorch", "onnxruntime", "per-call-overhead",
              "batch-fastpath", "low-priority", "consolidated"],
    ),
    # ------------------------------------------------------------------ MF-22
    dict(
        id="MF-22",
        title="Linux kernel path pays per-step submit/wait ioctls, per-submit fence allocation and full-BO syncs; group batch gated on pure HW",
        layer="kernel_driver",
        component="driver/kernel",
        stack="linux",
        path_relevance="linux",
        necessity="should_fix",
        criticality="medium",
        finding_class="performance_enabler",
        affected_families=["cnn_spatial2d", "seq_tf", "vit", "lowbit", "dense"],
        affected_models=[
            "resnet18", "mobilenetv3_small", "yolov8n", "bert_base", "gpt2_small",
            "llama_1b", "vit_b16", "convnext_tiny", "whisper_tiny",
            "resnet18_w4", "vit_w4", "smollm2_w4", "dlinear_mlp", "dlrm_recommender",
        ],
        config="baseline+sensitivity",
        shared_scope="cross_family_shared Linux-only path; model impact scales with step/submission count",
        source_family_ids=["CNN-12", "VIT-14", "dense-11"],
        summary=(
            "On Linux npu:// each runner step issues NPU_IOC_SUBMIT and NPU_IOC_WAIT; npu_ioctl_submit "
            "allocates fence entry (kzalloc) + optional kvcalloc hardware fence array and copies "
            "bindings from user, and wait polls/wakes then runs per-BO finish_for_cpu sync. Session "
            "submit_batch_ext group-fence path (NPU_IOC_SUBMIT_BATCH) is only reached when "
            "pure_hw_single_seg, so non-pure plans (CNN resnet 3/mobile 8/yolov8n sens 10 steps; VIT "
            "vit 6/convnext 2/whisper 3 steps; SEQ_TF sensitivity 5 HW submissions/10 syncs; lowbit "
            "resnet_w4 3/vit_w4 6 steps; dlrm 2 steps) pay per-step submit/wait/fence/BO_SYNC round "
            "trips and W=1 batch fallback. Reconciliation: dense-11 rated high based on 10 ms wait "
            "slices, but source npu_ioctl_wait uses wait_event_interruptible_timeout with predicate "
            "irq_seq change/unregistered so IRQ wakes early; 10 ms is the fallback slice if IRQs are "
            "absent/disabled/broken (VIT-14 notes quick IRQ wake; prior ResNet final review R6 says "
            "10 ms hypothesis unproven). No on-target Linux timing was measured; consolidated "
            "criticality medium for structural per-step/fence/BO_SYNC overhead pending target IRQ/"
            "wait instrumentation."
        ),
        evidence=[
            "driver/kernel/core/npu_queue.c:1151,1182-1195 slice=msecs_to_jiffies(10), mutex_lock("
            "fe->lock), wait_event_interruptible_timeout woken by atomic irq_seq != seq or "
            "unregistered; npu_ops.c npu_bops_wait_irq uses min(timeout_ms,10) ms slice; submit at "
            "npu_queue.c:802-877 allocates fence/items and copies bindings; wait ~1122-1225; "
            "per-BO finish_for_cpu sync at 1085-1121.",
            "Step/submission counts from compile: CNN resnet18 baseline 3/2, mobilenetv3 8/7, yolo "
            "sens 10/4; VIT vit_b16 6 steps/3 segments/5 submissions, convnext 2/1/1, whisper 3/1/2; "
            "dense dlinear 1/1, dlrm 2/2 (hybrid split); lowbit resnet18_w4 3/2, vit_w4 6/5; "
            "SEQ_TF sensitivity 13 steps/5 submissions/10 syncs.",
            "source gating: driver/common/litenpu_session.c:2873-2960 submit_batch_ext fast path "
            "requires pure_hw_single_seg; non-pure W=1 per-item sync; backend_npu_dev.c:967-1017/"
            "1257-1295 per-step submit/wait ioctls and BO_SYNC per full-arena sync.",
            "Tiny dense compute context: dlinear c_sw total 1,557 cycles (~15.6 us at 100 MHz model "
            "scale), dlrm 1,592 (~15.9 us); fixed per-call ioctl/wake latency can dominate tiny models, "
            "but host mock probe does not exercise kernel path (no on-target timing).",
        ],
        locations=[
            "driver/kernel/core/npu_queue.c:725-1078",
            "driver/kernel/core/npu_queue.c:1085-1228",
            "driver/kernel/core/npu_ops.c:256-292",
            "driver/kernel/core/npu_mem.c:533",
            "driver/common/litenpu_session.c:2506-2514",
            "driver/common/litenpu_session.c:2873-3090",
            "driver/backends/backend_npu_dev.c:967-1090",
            "driver/backends/backend_npu_dev.c:1257-1305",
        ],
        metrics={
            "kernel_wait_slice_ms": 10,
            "irq_wake_condition": "atomic irq_seq != seq || unregistered",
            "steps_submissions": {
                "resnet18": [3, 2], "mobilenetv3_small": [8, 7],
                "yolov8n_sensitivity": [10, 4], "vit_b16": [6, 5],
                "convnext_tiny": [2, 1], "whisper_tiny": [3, 2],
                "resnet18_w4": [3, 2], "vit_w4": [6, 5],
                "dlinear_mlp": [1, 1], "dlrm_recommender": [2, 2],
                "seq_tf_sensitivity": [13, 5],
            },
            "dlinear_c_sw_cycles": 1557,
            "dlrm_c_sw_cycles": 1592,
            "non_pure_batch_window": "W=1 sync fallback",
        },
        recommendation=(
            "Reduce step/submission count via compiler boundary fixes (MF-02/05/07/08) and allow "
            "kernel/session group or multi-step/fence submission for non-pure plans; reuse fence "
            "entries/scratch instead of per-submit alloc; batch/range BO_SYNC ioctls; for short jobs "
            "measure IRQ wake latency/counters and phase timers first; only adjust 10 ms wait slice "
            "after proving IRQs absent/late (no blind change); verify SPREAD/GROUP_WAIT flag semantics "
            "per prior review; Linux-only attribution."
        ),
        tags=["kernel-driver", "linux", "ioctl", "fence", "submit-batch", "bo-sync",
              "wait-slice", "consolidated"],
    ),
    # ------------------------------------------------------------------ MF-23
    dict(
        id="MF-23",
        title="Linux npu_dev backend pays per-BO create/map/mmap/BO_SYNC ioctls, serialized binding packing and per-batch heap allocations",
        layer="linux_specific_library",
        component="driver/backends_linux",
        stack="linux",
        path_relevance="linux",
        necessity="should_fix",
        criticality="high",
        finding_class="performance_enabler",
        affected_families=["cnn_spatial2d", "seq_tf", "vit", "lowbit", "dense"],
        affected_models=[
            "resnet18", "mobilenetv3_small", "yolov8n", "bert_base", "gpt2_small",
            "llama_1b", "vit_b16", "convnext_tiny", "whisper_tiny",
            "resnet18_w4", "vit_w4", "smollm2_w4", "dlinear_mlp", "dlrm_recommender",
        ],
        config="baseline+sensitivity",
        shared_scope="cross_family_shared Linux backend path (standalone findings CNN/VIT/dense)",
        source_family_ids=["CNN-13", "VIT-15", "dense-12"],
        summary=(
            "backend_npu_dev.c creates each BO with NPU_IOC_BO_CREATE + NPU_IOC_BO_MAP + mmap and "
            "each litenpu_bo_sync with NPU_IOC_BO_SYNC ioctl (PCIe transport additionally runs Vdma "
            "H2C/C2H with reinit_completion + wait_for_completion_timeout + dma drain per sync; "
            "platform transport flushes caches). npu_dev_pack_bindings takes ctx->lock and linearly "
            "looks up BO sizes per binding on every submit; submit_batch_ext calloc/frees two arrays "
            "and scans/allocates fence-cache entries per call; poll_fence_ext forces timeout_ms=1 "
            "and linearly scans fence cache. Model BO allocations: 4 calls per model (11,584 B "
            "dlinear, 107,136 B dlrm mostly const zero-GEMM weights, 124,800 B vit_b16, etc.); "
            "derived BO_SYNC per inference resnet18 4, mobilenetv3 8, yolo 2, vit_b16 6/10 sens, "
            "convnext/whisper 2, dlinear 2. No Linux device/kernel path was exercised on target; "
            "attribution is static source+profile counts."
        ),
        evidence=[
            "backend_npu_dev.c:634-665 BO_CREATE + BO_MAP + mmap per BO; 722-770 npu_dev_mem_sync64 "
            "issues NPU_IOC_BO_SYNC ioctl per litenpu_bo_sync; 902-965 npu_dev_pack_bindings holds "
            "ctx->lock and calls npu_dev_lookup_bo_size_locked per binding; 1019-1090 submit_batch_ext "
            "calloc(subs)+calloc(all_binds)+ioctl; 1257-1295 wait/poll; poll_fence_ext timeout_ms=1.",
            "PCIe transport: driver/kernel/bus/npu_pci.c npu_pci_xfer_h2c_batch/c2h_batch "
            "reinit_completion+wait_for_completion_timeout+vdma/dma drain per sync; "
            "driver/kernel/bus/npu_platform.c prep/finish cache sync.",
            "BO alloc host probe: dlinear 4 calls/11,584 B (weights 6,144, arena 4,096, lut/epilogue "
            "1,344); dlrm 4/107,136 B (weights 73,728 mostly const zero GEMM, arena 24,704, lut 8,704); "
            "vit_b16 4/124,800 B (weights 36,864, arena 63,360=2x31,680, lut 24,576); resnet18 4/76,608 B.",
            "Driver probe derived BO_SYNC per inference: resnet18 4, mobilenetv3 8, yolov8n 2, vit_b16 "
            "6 base/10 sens, convnext/whisper 2, dlinear 2; host wraps include 2 setup syncs.",
        ],
        locations=[
            "driver/backends/backend_npu_dev.c:547-770",
            "driver/backends/backend_npu_dev.c:902-1090",
            "driver/backends/backend_npu_dev.c:1129-1236",
            "driver/backends/backend_npu_dev.c:1257-1305",
            "driver/kernel/bus/npu_pci.c:npu_pci_xfer_h2c_batch",
            "driver/kernel/bus/npu_pci.c:npu_pci_xfer_c2h_batch",
            "driver/kernel/bus/npu_platform.c:npu_plat_prep_for_device",
            "driver/common/litenpu_cmd_builder.c",
        ],
        metrics={
            "bo_alloc_calls": 4,
            "bo_alloc_bytes": {
                "dlinear_mlp": 11584, "dlrm_recommender": 107136,
                "vit_b16": 124800, "resnet18": 76608,
            },
            "bo_sync_calls_per_run_baseline": {
                "resnet18": 4, "mobilenetv3_small": 8, "yolov8n": 2,
                "vit_b16": 6, "convnext_tiny": 2, "whisper_tiny": 2, "dlinear_mlp": 2,
            },
            "vit_b16_bo_sync_calls_sensitivity": 10,
            "submit_batch_heap_allocs_per_call": 2,
            "poll_fence_timeout_ms": 1,
            "arena_sync_granularity_bytes": {"dlinear": 2048, "dlrm": 12352},
        },
        recommendation=(
            "Avoid per-call heap allocation in submit_batch_ext (bounded stack/static scratch or "
            "context-owned arrays), cache resolved BO handles/fence-cache lookups, avoid holding "
            "ctx->lock over binding packing on single-thread hot paths or use finer-grained locks; "
            "batch/range BO_SYNC dirty ranges or coherent/NO_SYNC mappings where supported; reduce BO "
            "count (one arena slot unless async requested, fix const zero-GEMM weights MF-03) and "
            "expose direct caller BO import. Measure on target Linux device; risk low-medium."
        ),
        tags=["linux-backend", "linux", "ioctl", "bo-sync", "binding-packing",
              "heap-allocation", "per-call-overhead", "consolidated"],
    ),
    # ------------------------------------------------------------------ MF-24
    dict(
        id="MF-24",
        title="Bare-metal backend ignores sync range and flushes full CPU D-cache (+L2) at every boundary",
        layer="baremetal_specific_code",
        component="driver/backends_baremetal",
        stack="baremetal",
        path_relevance="baremetal_main",
        necessity="should_fix",
        criticality="high",
        finding_class="performance_enabler",
        affected_families=["cnn_spatial2d", "seq_tf", "vit", "lowbit", "dense"],
        affected_models=[
            "resnet18", "mobilenetv3_small", "yolov8n", "bert_base", "gpt2_small",
            "llama_1b", "vit_b16", "convnext_tiny", "whisper_tiny",
            "resnet18_w4", "vit_w4", "smollm2_w4", "dlinear_mlp", "dlrm_recommender",
        ],
        config="baseline+sensitivity",
        shared_scope="cross_family_shared bare-metal backend path (standalone CNN/VIT/lowbit)",
        source_family_ids=["CNN-15", "VIT-09", "lowbit-13-baremetal-cache-sync"],
        summary=(
            "backend_baremetal.c bm_mem_sync64 ignores dev_addr/host_ptr/size and executes full "
            "flush_cpu_dcache() (plus flush_l2_cache() when CONFIG_L2_SIZE>0) + memory fence for "
            "TO_DEV and FROM_DEV. Shared runner issues full-arena BO syncs (and onchip fallback BO) "
            "at every CPU/hybrid boundary and output copy; demo/baremetal/main.c adds bridge "
            "BOSYNCs and disables its zero-copy coherent gate whenever CONFIG_L2_SIZE>0. Default "
            "xc7k70t_litenpu_baremetal l2_size=0, but --l2-size is supported. Cost scales with "
            "step/boundary count and cache size; all host mock probes exclude MMIO/IRQ/WFI/D-cache/"
            "L2-flush latency and c_sw cache_sync is only abstract counters, so cost is unmeasured "
            "here. Affected boundary counts: resnet18 3/mobile 8/yolo sens 10 steps; vit_b16 6, "
            "convnext 2, whisper 3; SEQ_TF 1 baseline/13 sensitivity; resnet18_w4 3/vit_w4 6; "
            "dlrm 2; dlinear 1 step still pays input/output syncs."
        ),
        evidence=[
            "driver/backends/backend_baremetal.c:425-456 bm_mem_sync64 ignores range args, calls "
            "flush_cpu_dcache() and conditional flush_l2_cache() + bm_memory_fence(); default "
            "l2_size=0 but --l2-size supported; main.c:1148-1154 zero_copy_coherent=false when "
            "CONFIG_L2_SIZE>0.",
            "Runner boundary calls: driver/common/litenpu_runner.c:2433/2456 sync full arena BO; "
            "2438/2461 also sync onchip fallback BO; sync count = steps/hybrid boundaries + output; "
            "c_sw cache_sync_count resnet 4/mobile 8/yolo 2, vit 6/convnext 2/whisper 2, SEQ 2 base/"
            "10 sens, dlinear 3/dlrm 2.",
            "Baremetal host probe/static audit: all profiles report "
            "baremetal_main_litex_dual_cache_flush_cost active; probe enables enable_hw_baking=false "
            "and backend_mock replaces backend_baremetal, so cache/MMIO/IRQ cost not measured; "
            "lowbit report HAL hal_cache_flushes 15/31/43 for resnet18_w4/vit_w4/smollm2_w4.",
            "Source: driver/backends/backend_baremetal.c:425-456,615-693; "
            "driver/common/litenpu_runner.c:2416-2478; demo/baremetal/main.c:1288-1347.",
        ],
        locations=[
            "driver/backends/backend_baremetal.c:425-456",
            "driver/backends/backend_baremetal.c:615-693",
            "driver/common/litenpu_runner.c:2416-2478",
            "driver/common/litenpu_bo.c:1346-1412",
            "demo/baremetal/main.c:1148-1154",
            "demo/baremetal/main.c:1288-1347",
        ],
        metrics={
            "default_l2_size": 0,
            "l2_conditional": True,
            "steps": {
                "resnet18": 3, "mobilenetv3_small": 8, "yolov8n_baseline": 1,
                "yolov8n_sensitivity": 10, "vit_b16": 6, "convnext_tiny": 2,
                "whisper_tiny": 3, "seq_tf_baseline": 1, "seq_tf_sensitivity": 13,
                "resnet18_w4": 3, "vit_w4": 6, "smollm2_w4": 1,
                "dlinear_mlp": 1, "dlrm_recommender": 2,
            },
            "c_sw_cache_sync_count": {
                "resnet18": 4, "mobilenetv3_small": 8, "yolov8n_baseline": 2,
                "yolov8n_sensitivity": 6, "vit_b16": 6, "convnext_tiny": 2,
                "whisper_tiny": 2, "seq_tf_baseline": 2, "seq_tf_sensitivity": 10,
                "dlinear_mlp": 3, "dlrm_recommender": 2,
            },
            "hal_cache_flushes_lowbit": {
                "resnet18_w4": 15, "vit_w4": 31, "smollm2_w4": 43,
            },
            "backend_baremetal_sync_ignores_range": True,
        },
        recommendation=(
            "Implement range-aware D-cache/L2 maintenance in bm_mem_sync64 (or use uncached/coherent "
            "DMA regions where available); where CPU has no D-cache/L2 compile flush to fence only; "
            "pair with dirty-range runner sync MF-16 and minimize CPU/hybrid steps (MF-02/05/07/08). "
            "Re-enable/verify zero-copy coherent path on L2-enabled boards only after invalidation "
            "protocol is tested on hardware; measure actual flush cost with cycle counters on FPGA "
            "with L2 enabled and disabled."
        ),
        tags=["baremetal-backend", "cache-sync", "full-flush", "l2", "baremetal-only",
              "range-aware", "consolidated"],
    ),
    # ------------------------------------------------------------------ MF-25
    dict(
        id="MF-25",
        title="Bare-metal main batch bridge zero-copy gate/L2 disable/unaligned strides keep all families on staged path",
        layer="baremetal_specific_code",
        component="baremetal_main",
        stack="baremetal",
        path_relevance="baremetal_main",
        necessity="should_fix",
        criticality="medium",
        finding_class="performance_enabler",
        affected_families=["cnn_spatial2d", "seq_tf", "vit", "lowbit", "dense"],
        affected_models=[
            "resnet18", "mobilenetv3_small", "yolov8n", "bert_base", "gpt2_small",
            "llama_1b", "vit_b16", "convnext_tiny", "whisper_tiny",
            "resnet18_w4", "vit_w4", "smollm2_w4", "dlinear_mlp", "dlrm_recommender",
        ],
        config="baseline+sensitivity",
        shared_scope="cross_family_shared current bare-metal main entry/bridge",
        source_family_ids=["CNN-16", "SEQ-TF-F08", "VIT-17", "dense-07"],
        summary=(
            "Current bare-metal main (demo/baremetal/main.c) phase3 Wishbone bridge requires 1-input/"
            "1-output models and computes zero_copy_coherent=false whenever CONFIG_L2_SIZE>0, else "
            "pure_hw_single_seg && 64B-aligned sample_in/sample_out bytes. It also passes "
            "sample_in_bytes/sample_out_bytes directly as batch frame strides instead of 64B-aligned "
            "strides. Runner_run_batch_bo zero-copy additionally requires pure_hw_1seg, "
            "can_direct_in && can_direct_out, 64B-aligned frame strides and BO dev addresses, and "
            "DMA-coherent flag. Results: resnet18/mobilenetv3 non-pure -> per-frame runner_run_multi "
            "staged; yolo baseline pure but direct_in/out false (MF-15) -> staged; all VIT models "
            "non-pure -> flags=0 staged; SEQ_TF 928B IO (928 mod 64=32) fails alignment and main "
            "passes 928 stride (960 needed), plus direct_in/out false; dlrm 28B/168B non-pure fails; "
            "dlinear (1,024/512B aligned, pure, direct eligible) qualifies only on L2-less boards and "
            "is forced staged if L2 configured. Phase 1 POST demo suite (litenpu_demo_run_all) runs "
            "unconditionally before model load, adding boot latency. Static audit healthy: main.c "
            "55,962 B/1,452 lines, zero heap, no printf, no kernel driver, linker .bss<=2 MiB assert, "
            "scheduler pool 9,792 B <=16 KiB, static slot enforced (second create rc=-21), arenas fit "
            "256 KiB BSS fallback/3 MiB DRAM, RV32 cross compile 9/9 objects no forbidden symbols. "
            "Attribution correction: VIT-17 was emitted as layer 'demo:demo/baremetal_main'; per "
            "README/toolkit guidance demo/baremetal/main.c is the current primary bare-metal main "
            "and is attributed here to baremetal_specific_code:baremetal_main."
        ),
        evidence=[
            "main.c:1148-1154 zero_copy_coherent false if CONFIG_L2_SIZE>0 else pure_hw_single_seg && "
            "((sample_in_bytes&63)==0) && ((sample_out_bytes&63)==0); main.c:1288-1350 zero-copy "
            "branch uses sample_in/out_bytes as frame strides; main.c:647 unconditional phase1 POST.",
            "CNN: resnet18/mobilenetv3 non-pure; yolo baseline pure=true but direct_in/out=false; "
            "host-only batch wall 6.519 ms resnet/3.999 ms mobile/2.043 ms yolo (2 frames, mock tile "
            "emulation dominates).",
            "SEQ_TF: IO 928 B (32 mod 64) -> gate always false; main passes 928 stride instead of 960; "
            "host probe uses 960 aligned stride yet reports batch flags=0/dma_coherent=false because "
            "baking disabled and direct IO false; batch host wall 2.260/2.511/1.593 ms (2 frames).",
            "VIT: all 3 non-pure -> zero_copy_coherent=false, flags=0 per-frame runner_run_multi; "
            "phase3 guard requires 1-IO (real Whisper KV-cache multi-input would skip bridge); "
            "main source 55,962 B zero heap/printf, pools fine.",
            "Dense: dlrm 28/168 B non-pure fails; dlinear pure + 1024/512 B aligned qualifies on "
            "L2-less SoC but CONFIG_L2_SIZE>0 forces staged; static audit same shared main.",
            "Static/host probe/cross audit: scheduler_pool_bytes=9,792<=16 KiB, static slots enforced "
            "(second create rc=-21), shared_model_buffer_load(copy_pkg_blob=false)=ok, host mock "
            "runner_run/batch 0-ULP with enable_hw_baking=false, RV32 9/9 objects no forbidden symbols.",
        ],
        locations=[
            "demo/baremetal/main.c:647",
            "demo/baremetal/main.c:1048-1225",
            "demo/baremetal/main.c:1148-1154",
            "demo/baremetal/main.c:1288-1350",
            "demo/baremetal/main.c:1434-1444",
            "driver/common/litenpu_runner.c:5513-5574",
            "driver/common/litenpu_runner.c:2738-2865",
            "driver/backends/backend_baremetal.c:425-456",
        ],
        metrics={
            "main_c_bytes": 55962,
            "main_c_lines": 1452,
            "bridge_slots": 2,
            "phase1_post_unconditional": True,
            "zero_copy_gate_requires_pure_1seg": True,
            "l2_forces_staged": True,
            "seq_tf_io_bytes": 928,
            "seq_tf_aligned_stride_required": 960,
            "dlrm_io_bytes": [28, 168],
            "dlinear_io_bytes": [1024, 512],
            "dlinear_zero_copy_eligible_no_l2": True,
            "zero_copy_outcome": {
                "resnet18": False, "mobilenetv3_small": False, "yolov8n": False,
                "vit_b16": False, "convnext_tiny": False, "whisper_tiny": False,
                "bert_base": False, "gpt2_small": False, "llama_1b": False,
                "dlrm_recommender": False, "dlinear_mlp_l2_less_only": True,
            },
            "scheduler_pool_bytes": 9792,
            "scheduler_pool_within_16k": True,
            "cross_compile_objects": "9/9",
            "host_probe_enable_hw_baking": False,
        },
        recommendation=(
            "Gate Phase 1 POST suite behind compile-time/telemetry production flag; pad batch frame "
            "strides to align_up(bytes,64) and allocate BO for stride*(batch-1)+bytes; replace blanket "
            "CONFIG_L2_SIZE disable with targeted cache maintenance/coherent policy; fix direct IO "
            "(MF-15) and compiler boundaries (MF-02/05/07/08) so pure plans activate zero-copy; extend "
            "bridge beyond 1-IO or document scope for KV/multi-input models; add per-batch timing "
            "breakdown (submit/wait/sync/copy) and test L2 on/off; keep staged fallback safe. Low-"
            "priority demo helpers remain inactive; main.c is attributed to "
            "baremetal_specific_code:baremetal_main (VIT-17 layer corrected)."
        ),
        tags=["baremetal-main", "wishbone-bridge", "zero-copy", "frame-stride",
              "l2-cache", "post-selftest", "baremetal-only", "consolidated"],
    ),
    # ------------------------------------------------------------------ MF-26
    dict(
        id="MF-26",
        title="Shared C W4 weight packer duplicates group_size/tile_k restriction but is not on model inference path",
        layer="shared_common_library",
        component="driver/common",
        stack="shared",
        path_relevance="shared",
        necessity="optional",
        criticality="low",
        finding_class="api_parity_optional",
        affected_families=["lowbit"],
        affected_models=["resnet18_w4", "vit_w4", "smollm2_w4"],
        config="baseline",
        shared_scope="family_specific low-bit API parity (shared common library)",
        source_family_ids=["lowbit-14-c-weight-packer"],
        summary=(
            "driver/common/litenpu_weight_pack.c enforces the same W4/INT8/UINT8/epilogue packing and "
            "group_size multiple-of-tile_k restriction as the Python compiler, but model packages are "
            "packed at compile time and runner/session load weights directly from weights_bo; only "
            "demo/app_common/litenpu_demo_suite.c and tests call C packers (runtime repack bytes=0). "
            "No runtime bottleneck; any geometry/metadata change from MF-04/MF-12 must update this C "
            "API in lockstep for parity."
        ),
        evidence=[
            "grep/usage: litenpu_pack_weights_i8 called by demo/app_common/litenpu_demo_suite.c:826,"
            "834,1104,1419,1426,2508,2714,2762 and tests; no calls in runner.c/session.c/runtime.c.",
            "driver/common/litenpu_weight_pack.c:96-108 wp_w4_group_size_valid requires group_size "
            "in {16,32,64,128} and multiple of tile_k; matches common.py restriction.",
            "Compile pack host Python 15.7/37.3/95.5 ms (resnet18_w4/vit_w4/smollm2_w4); host "
            "model_load 0.37/0.40/1.10 ms is BO copy, not repacking; weight_pack_unpack phase reports "
            "compile-time packing only, runtime mode online_hw_unpack.",
        ],
        locations=[
            "driver/common/litenpu_weight_pack.c:96-108",
            "driver/common/litenpu_weight_pack.c:483-650",
            "demo/app_common/litenpu_demo_suite.c:2508-2762",
        ],
        metrics={
            "compile_pack_ms": {
                "resnet18_w4": 15.655, "vit_w4": 37.268, "smollm2_w4": 95.504,
            },
            "host_model_load_ms": {
                "resnet18_w4": 0.3715, "vit_w4": 0.4043, "smollm2_w4": 1.0971,
            },
            "runtime_repack_bytes": 0,
        },
        recommendation=(
            "Keep C packer in lockstep with common.py/compiler if W4 geometry/metadata support changes "
            "(MF-04/MF-12); add shared parity tests; otherwise leave unchanged (not a runtime "
            "bottleneck)."
        ),
        tags=["weight-pack", "w4a8", "api-parity", "optional", "lowbit-specific",
              "consolidated"],
    ),
    # ------------------------------------------------------------------ MF-27
    dict(
        id="MF-27",
        title="Host c_sw SW-HAL under-models CPU/prepass/sync/causal-softmax cycles and compile totals omit CPU-layer ops",
        layer="shared_common_library",
        component="c_sw_host_runtime",
        stack="shared",
        path_relevance="host_c_sw",
        necessity="optional",
        criticality="low",
        finding_class="measurement_limitation",
        affected_families=["cnn_spatial2d", "seq_tf", "vit", "lowbit", "dense"],
        affected_models=[
            "resnet18", "mobilenetv3_small", "yolov8n", "bert_base", "gpt2_small",
            "llama_1b", "vit_b16", "convnext_tiny", "whisper_tiny",
            "resnet18_w4", "vit_w4", "smollm2_w4", "dlinear_mlp", "dlrm_recommender",
        ],
        config="baseline+sensitivity",
        shared_scope="shared toolkit/measurement limitation across all families",
        source_family_ids=["CNN-18", "SEQ-TF-F10", "VIT-16"],
        summary=(
            "Host C99 SW-HAL c_sw cycles are deterministic simulated counters from software/src/"
            "litenpu_hal_sw.c, not RTL/FPGA cycles or wall time. litenpu_hal_read_cycles32() merely "
            "increments g_sw_cycles32 by 1, so runtime brackets for CPU fallback, im2col prepass, "
            "compact_rows, cache sync and IO copies report exactly 1 cycle per call regardless of "
            "element count; c_sw shows CPU fallback 0.001-0.044% even when scalar pad/hybrid/sensitivity "
            "transpose loops execute. Consequently sensitivity total_cycles can drop despite adding 8 "
            "CPU transpose layers (SEQ bert 51,029->43,605; gpt2 45,712->37,476; llama 53,373->44,325; "
            "vit 55,469->47,026; whisper 134,932->117,076) due to larger SIMD/tile geometry, not "
            "end-to-end speedup. Norm/softmax cycle formula is analytic num_rows*(row_bytes+2*c_valid"
            "+80) with fixed 80-cycle per-row overhead and padded row_bytes; causal softmax uses "
            "fixed descriptor c_valid while row loop increments row_cv, undercounting GPT-2 causal "
            "work (6,617 vs non-causal 9,865). c_sw stats.cpu_layers also counts in-place alias "
            "layers as CPU layers (SEQ baseline 8/9/8, sensitivity 16/17/16 = alias + 8 CPU fallback; "
            "dlrm stats cpu_layers=1 despite compile cpu_fallback=0/alias=1); total_cycles can be "
            "less than hw_cycles (vit 55,469<55,684; whisper 134,932<135,178; dlrm 1,592<1,640) and "
            "subphase percentages can exceed 100%. compiler/packer.py compute_layer_ops skips non-HW "
            "layers, so SEQ sensitivity logical/padded totals drop 7,424 ops (8 transposes x 928) "
            "versus baseline and CPU transpose layers report logical_ops=0/padded_ops=0. "
            "HISTORICAL STATUS (pre-hardening): all five family profile artifacts, metrics and "
            "evidence above were produced before the separate toolkit hardening agent completed and "
            "verified driver_probe/c_sw/structural/baremetal metadata fixes; the hardened toolkit "
            "now separates stats.alias_layers from actual CPU fallback, normalizes total_cycles >= "
            "hw_cycles, marks phase_cycles host_model_estimated with cycle_model caveats, and "
            "validates INT32/GATHER probe inputs. These specific historical metrics are retained "
            "unchanged for traceability; rerun profile_model.py + family emitters + synthesize.py "
            "to refresh them. Remaining inherent c_sw host-model caveats (~1 cycle/call coarse stub, "
            "analytic norm/softmax formula, GEMM eff_m logical cycle model) are documented in the "
            "hardened toolkit README."
        ),
        evidence=[
            "software/src/litenpu_hal_sw.c:2399-2403 litenpu_hal_read_cycles32 increments counter by 1; "
            "runtime brackets at software/src/litenpu_runtime.c:2175-2270,3250-3500 yield 1 cycle/call: "
            "resnet18 cpu=1/im2col=1/cache=4 of 61,410; yolo sensitivity 6 CPU layers -> cpu=6 "
            "(0.044%); vit sensitivity 5 CPU layers -> cpu_fallback_cycles=5 despite scalar transposes.",
            "SEQ_TF-F10: sensitivity compile cpu_fallback_layers=8 vs c_sw cpu_op_cycles=8; stats."
            "cpu_layers=16/17/16 includes 8/9/8 in-place alias layers; sensitivity total_cycles lower "
            "than baseline (51,029->43,605 etc) from ~4x GEMM tile cycle cut; causal softmax sim_cycles "
            "6,617 vs noncausal 9,865; compute_layer_ops skips non-HW layers, dropping 7,424 ops.",
            "VIT/VIT-16: litenpu_hal_sw.c:1406-1602 analytic norm/softmax formula; vit_b16 total_cycles "
            "55,469 < hw_cycles 55,684; whisper total 134,932 < hw_cycles 135,178; non-HW phase "
            "brackets 1 cycle per call.",
            "Dense/lowbit reports: c_sw alias layer counted as CPU (dlrm compile cpu=0/alias=1, c_sw "
            "stats cpu_layers=1, cpu_op_cycles=0); GEMM sim_cycles uses eff_m (logical m_valid) not "
            "padded tile_m, so padded_ratio 13.358 vs c_sw cycle share diverge; total< hw_cycles "
            "(dlrm 1,592 vs 1,640); smollm2_w4 runtime_cpu_layers=9 alias references vs runner CPU=0.",
            "Toolkit README labels c_sw as host software-tier harness only; no c_sw percentage should "
            "be used alone for boundary prioritization or sensitivity speedup claims.",
        ],
        locations=[
            "software/src/litenpu_hal_sw.c:1406-1616",
            "software/src/litenpu_hal_sw.c:2399-2403",
            "software/src/litenpu_runtime.c:2175-2270",
            "software/src/litenpu_runtime.c:3250-3500",
            "compiler/packer.py:compute_layer_ops",
            "test/profiling/README.md:197-217",
        ],
        metrics={
            "cpu_fallback_cycles_per_layer": 1,
            "resnet18_cpu_cycles": 1,
            "resnet18_total_cycles": 61410,
            "yolov8n_sensitivity_cpu_layers": 6,
            "yolov8n_sensitivity_cpu_cycles": 6,
            "seq_tf_total_cycles_baseline_to_sensitivity": {
                "bert_base": [51029, 43605], "gpt2_small": [45712, 37476],
                "llama_1b": [53373, 44325],
            },
            "seq_tf_sensitivity_cpu_layers": 8,
            "seq_tf_cpu_op_cycles": 8,
            "seq_tf_ops_omitted_sensitivity": 7424,
            "vit_b16_total_cycles_baseline_to_sensitivity": [55469, 47026],
            "whisper_tiny_total_cycles_baseline_to_sensitivity": [134932, 117076],
            "vit_b16_total_lt_hw_cycles": [55469, 55684],
            "whisper_total_lt_hw_cycles": [134932, 135178],
            "dlrm_total_lt_hw_cycles": [1592, 1640],
            "causal_softmax_modeled_cycles": 6617,
            "noncausal_softmax_modeled_cycles": 9865,
            "norm_softmax_formula": "num_rows*(row_bytes+2*c_valid+80)",
            "alias_counted_as_cpu_layer": True,
        },
        recommendation=(
            "TOOLKIT HARDENING STATUS: COMPLETED after these family profiles were produced (separate "
            "toolkit hardening agent, verified via build/profiling/toolkit_hardening/smoke). "
            "Completed fixes include driver_probe native INT32/GATHER dtype preservation and valid "
            "in-range token/index generation, available=false on all-run failures plus nested rc/"
            "per-run error/partial handling and logical_q retry, hint suppression for failed runs, "
            "BO allocation summary surfaced in phase/top-level JSON; c_sw stats.alias_layers separated "
            "from actual CPU fallback (raw runtime count preserved), total_cycles normalized >= "
            "hw_cycles with raw coarse value preserved, phase_cycles marked host_model_estimated with "
            "cycle_model caveats; structural reason_provenance improved; descriptor aliasing flag "
            "reports static+heap/caller-static paths separately; baremetal_main_litex_dual_cache_flush_cost "
            "blocker made config-aware (inactive at l2_size_bytes=0, --l2-size-kb>0 models L2-enabled "
            "SoC); README updated. This is a historical pre-hardening measurement-limitation finding, "
            "not a production model bottleneck and not an open toolkit action item; findings/ratings/"
            "evidence above are preserved unchanged as the pre-hardening profile snapshot. Rerun "
            "profile_model.py + family emitters + synthesize.py to refresh metrics/hints. Remaining "
            "inherent host-model caveats (not regressions): coarse ~1-cycle/call non-HW phase stub, "
            "analytic norm/softmax row formula, logical eff_m GEMM cycle model, simulated cycles "
            "not RTL/FPGA; never use c_sw phase percentages alone for boundary prioritization or "
            "sensitivity speedup claims."
        ),
        tags=["c-sw", "host-harness", "measurement-limitation", "phase-cycles",
              "cpu-ops-accounting", "softmax", "toolkit", "consolidated",
              "toolkit-hardening-completed", "pre-hardening-profiles"],
    ),
]


def _load_sources() -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    """Load/validate all five family findings files; return findings by ID + family map."""
    by_id: dict[str, dict[str, Any]] = {}
    id_to_family: dict[str, str] = {}
    for fam, path in FAMILY_FILES.items():
        if not path.is_file():
            raise FileNotFoundError(f"Missing family findings JSON: {path}")
        findings = load_findings(path)
        for f in findings:
            fid = f.get("id")
            if not fid:
                raise ValueError(f"Family finding without id in {path}")
            if fid in by_id:
                raise ValueError(f"Duplicate family finding id {fid!r}")
            by_id[fid] = validate_finding(f)
            id_to_family[fid] = fam
    return by_id, id_to_family


def build_findings() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build consolidated findings with source traceability and validation checks."""
    by_id, id_to_family = _load_sources()
    all_source_ids = set(by_id)
    used_source_ids: set[str] = set()
    findings: list[dict[str, Any]] = []
    source_to_consolidated: dict[str, list[str]] = {sid: [] for sid in by_id}

    expected_ids = [f"MF-{i:02d}" for i in range(1, 28)]
    spec_ids = [spec["id"] for spec in _SPECS]
    if spec_ids != expected_ids:
        raise ValueError(f"MF specs must be ordered MF-01..MF-27; got {spec_ids}")
    if not 5 <= len(WORKLOAD_PHASES) <= 8:
        raise ValueError(f"Expected 5-8 workload phases, got {len(WORKLOAD_PHASES)}")
    phase_by_mf: dict[str, dict[str, Any]] = {}
    for ph in WORKLOAD_PHASES:
        for mid in ph["mf_ids"]:
            if mid in phase_by_mf:
                raise ValueError(f"Duplicate MF id {mid} in workload phases")
            phase_by_mf[mid] = ph
    if sorted(phase_by_mf) != expected_ids:
        raise ValueError("Workload phases must cover every MF id exactly once")
    flattened_phase_ids = [mid for ph in WORKLOAD_PHASES for mid in ph["mf_ids"]]
    if flattened_phase_ids != expected_ids:
        raise ValueError(
            "Workload phases must be contiguous and preserve MF-01..MF-27 order; "
            f"got {flattened_phase_ids}"
        )
    if WORKLOAD_PHASES[0]["mf_ids"] != ["MF-01", "MF-02", "MF-03"]:
        raise ValueError("Phase 1 must remain MF-01..MF-03")
    if set(FINDING_WORKLOAD_ESTIMATES) != set(expected_ids):
        raise ValueError("FINDING_WORKLOAD_ESTIMATES must cover every MF id exactly once")
    for ph in WORKLOAD_PHASES:
        for mid in ph["mf_ids"]:
            est = FINDING_WORKLOAD_ESTIMATES[mid]
            if est not in ("S", "M", "L", "XL"):
                raise ValueError(f"Invalid workload estimate {est!r} for {mid}")

    for spec in _SPECS:
        sid = spec["id"]
        ph = phase_by_mf[sid]
        src_ids = list(spec["source_family_ids"])
        missing = [x for x in src_ids if x not in by_id]
        if missing:
            raise ValueError(f"{sid}: unknown source family finding IDs {missing}")
        for src in src_ids:
            used_source_ids.add(src)
            source_to_consolidated[src].append(sid)
        source_ratings = {
            src: f"{by_id[src]['necessity']}/{by_id[src]['criticality']}"
            for src in src_ids
        }
        extra: dict[str, Any] = {
            "consolidated_id": sid,
            "source_family_ids": src_ids,
            "source_ratings": source_ratings,
            "finding_class": spec["finding_class"],
            "affected_families": list(spec["affected_families"]),
            "affected_models": list(spec["affected_models"]),
            "shared_scope": spec["shared_scope"],
            "latent_families": list(spec.get("latent_families", [])),
            "cross_family_shared": len(spec["affected_families"]) > 1,
            "workload_phase": int(ph["phase"]),
            "workload_phase_name": str(ph["name"]),
            "workload_estimate": FINDING_WORKLOAD_ESTIMATES[sid],
        }
        if sid == "MF-27":
            extra.update({
                "toolkit_limitation_status": "fixed_in_toolkit_after_family_profiles",
                "profiles_pre_hardening": True,
                "rerun_required_to_refresh": True,
                "toolkit_hardening_completed": [
                    "driver_probe validates INT32/GATHER inputs with valid in-range token indices and "
                    "preserves native dtype for non-quantizable integer IO",
                    "driver_probe available/partial failure handling, nested rc, failed-run exclusion, "
                    "logical_q retry and hint suppression fixed",
                    "c_sw separates stats.alias_layers from cpu_layers and normalizes total_cycles >= "
                    "hw_cycles; phase_cycles marked host_model_estimated with cycle_model caveats",
                    "structural reason_provenance improved",
                    "descriptor aliasing flag reports static + heap/caller-static paths",
                    "baremetal_main_litex_dual_cache_flush_cost blocker is config-aware (l2_size_bytes)",
                    "BO allocation summary surfaced in top-level/phase JSON; README updated",
                ],
                "remaining_inherent_c_sw_caveats": [
                    "coarse ~1 cycle/call non-HW phase stub (host-model estimate only)",
                    "analytic norm/softmax row formula",
                    "GEMM cycle model uses logical eff_m not padded tile_m",
                    "simulated cycles are not RTL/FPGA measurements",
                ],
                "historical_caveat": (
                    "All five family profile JSON/MD/artifacts and source findings were generated "
                    "before toolkit hardening; bogus 100% driver-probe boundary hints for "
                    "dlrm_recommender/smollm2_w4 remain excluded from valid evidence."
                ),
            })
        f = make_finding(
            finding_id=sid,
            title=spec["title"],
            layer=spec["layer"],
            component=spec.get("component"),
            stack=spec["stack"],
            path_relevance=spec["path_relevance"],
            necessity=spec["necessity"],
            criticality=spec["criticality"],
            model=",".join(spec["affected_models"]),
            family=",".join(spec["affected_families"]),
            config=spec["config"],
            summary=spec["summary"],
            evidence=spec["evidence"],
            locations=spec["locations"],
            metrics=spec["metrics"],
            recommendation=spec["recommendation"],
            tags=spec["tags"],
        )
        f.update(extra)
        findings.append(validate_finding(f))

    unknown_used = used_source_ids - all_source_ids
    missing_used = all_source_ids - used_source_ids
    if unknown_used or missing_used:
        raise ValueError(
            f"Source finding coverage mismatch: unknown={sorted(unknown_used)} "
            f"unmapped={sorted(missing_used)}"
        )

    # Explicit attribution guards beyond schema validation (README scope rules).
    for f in findings:
        if f["layer"] == "kernel_driver" and (
            f["stack"] != "linux" or f["path_relevance"] != "linux"
        ):
            raise ValueError(f"Invalid kernel_driver attribution: {f['id']}")
        if f["layer_id"].startswith("baremetal_specific_code:baremetal_main") and "demo/baremetal/main.c" in " ".join(f["locations"]) and f["stack"] != "baremetal":
            raise ValueError(f"Invalid baremetal_main attribution: {f['id']}")

    audit = {
        "schema_version": "litenpu.findings.v1",
        "toolkit_hardening_status": {
            "status": "completed_after_family_profiles",
            "family_profiles_pre_hardening": True,
            "rerun_family_profiles_required_to_refresh": True,
            "completed_fixes": [
                "driver_probe INT32/GATHER valid token indices + native dtype preservation",
                "driver_probe available/partial failure/nested rc/hint suppression/logical_q retry",
                "driver_probe BO allocation summary surfaced",
                "c_sw alias_layers separated from cpu_layers; total_cycles normalized >= hw_cycles; "
                "phase_cycles host_model_estimated/cycle_model caveats",
                "structural reason_provenance improved",
                "descriptor aliasing flag covers static + heap/caller-static paths",
                "baremetal_main_litex_dual_cache_flush_cost config-aware with l2_size_bytes",
                "README updated",
            ],
            "historical_caveat": (
                "Family profile artifacts/findings were generated before hardening; historical "
                "metrics/evidence are preserved unchanged. Bogus 100% driver-probe boundary hints for "
                "dlrm_recommender/smollm2_w4 remain excluded from valid evidence and will not recur "
                "after rerun."
            ),
            "finding_id": "MF-27",
            "finding_ratings_unchanged": True,
            "finding_evidence_unchanged": True,
        },
        "consolidated_count": len(findings),
        "source_count": len(by_id),
        "source_by_family": {
            fam: sum(1 for sid, fm in id_to_family.items() if fm == fam)
            for fam in FAMILY_FILES
        },
        "source_ratings": {
            sid: f"{f['necessity']}/{f['criticality']}" for sid, f in sorted(by_id.items())
        },
        "source_to_consolidated": {
            sid: source_to_consolidated[sid] for sid in sorted(source_to_consolidated)
        },
        "workload_phase_validation": {
            "grouping": "contiguous implementation-workload regrouping preserving MF-01..MF-27 importance order",
            "phase_count": len(WORKLOAD_PHASES),
            "mf_order_preserved": True,
            "mf_ids": expected_ids,
            "phase_1_mf_ids": WORKLOAD_PHASES[0]["mf_ids"],
            "covered_once": True,
            "evidence_ratings_unchanged": True,
        },
        "workload_phases": WORKLOAD_PHASES,
        "workload_phase_by_finding": {
            f["id"]: {
                "workload_phase": f["workload_phase"],
                "workload_phase_name": f["workload_phase_name"],
                "workload_estimate": f["workload_estimate"],
            }
            for f in findings
        },
        "summary": findings_summary(findings),
    }
    return findings, audit


def _augment_consolidated_markdown(base_md: str, findings: list[dict[str, Any]]) -> str:
    """Add workload-phase summary, Phase column in Summary Table, and per-finding metadata."""
    by_id = {f["id"]: f for f in findings}
    phase_lines = [
        "## Workload Phase Grouping (implementation effort; MF importance order preserved)",
        "",
        "> Re-grouping by implementation workload/effort only: MF-01..MF-27 IDs, importance order, "
        "evidence, necessity, and criticality are unchanged. Contiguous ranges cover all 27 findings "
        "exactly once (Phase 1 = MF-01..MF-03).",
        "",
        "| Phase | MF IDs | Theme | Workload | Layer / stack focus |",
        "|---:|---|---|---|---|",
    ]
    for ph in WORKLOAD_PHASES:
        mf_ids = ph["mf_ids"]
        mf_range = mf_ids[0] if len(mf_ids) == 1 else f"{mf_ids[0]}..{mf_ids[-1]}"
        phase_lines.append(
            f"| Phase {ph['phase']} | {mf_range} | {ph['name']} | "
            f"{ph['workload_estimate']} | {ph['layer_stack_focus']} |"
        )
    phase_lines.append("")

    lines = base_md.splitlines()
    out: list[str] = []
    in_summary = False
    pending_fid: str | None = None
    phase_inserted = False
    for line in lines:
        if line == "## Summary Table":
            if not phase_inserted:
                out.extend(phase_lines)
                phase_inserted = True
            in_summary = True
            out.append(line)
            continue
        if line == "## Details":
            in_summary = False
            out.append(line)
            continue
        if in_summary:
            if line.startswith("| # | ID | Model/Config |"):
                line = (
                    "| # | ID | Phase | Model/Config | Layer | Stack | Path | "
                    "Necessity | Criticality | Title |"
                )
            elif line.startswith("|---:|---|"):
                line = "|---:|---|---:|---|---|---|---|---|---|---|"
            elif re.match(r"^\| \d+ \| MF-\d\d \|", line):
                def _add_phase(m: re.Match[str]) -> str:
                    fid = m.group(2)
                    return f"{m.group(1)} Phase {by_id[fid]['workload_phase']} |"
                line = re.sub(r"^(\| \d+ \| (MF-\d\d) \|)", _add_phase, line)
            out.append(line)
            continue
        if line.startswith("### MF-"):
            m = re.match(r"^### (MF-\d\d) — ", line)
            pending_fid = m.group(1) if m else None
            out.append(line)
            continue
        if pending_fid is not None and line.startswith("**Layer**:"):
            f = by_id[pending_fid]
            out.append(
                f"**Workload phase**: `Phase {f['workload_phase']} — "
                f"{f['workload_phase_name']}` · **Workload estimate**: "
                f"`{f['workload_estimate']}`"
            )
            out.append("")
            pending_fid = None
            out.append(line)
            continue
        out.append(line)
    if not phase_inserted:
        raise ValueError("Failed to locate '## Summary Table' in base consolidated markdown")
    return "\n".join(out).rstrip() + "\n"


def _audit_path(out_dir: Path) -> Path:
    return out_dir / "consolidated_findings_audit.json"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Synthesize consolidated multi-family LiteNPU findings from the five family findings files.",
    )
    parser.add_argument("--output-dir", default=str(REPORT_DIR),
                        help="Output directory for consolidated_findings.{json,md,audit.json}")
    parser.add_argument("--json-name", default="consolidated_findings.json")
    parser.add_argument("--md-name", default="consolidated_findings.md")
    parser.add_argument("--validate-only", action="store_true",
                        help="Validate/report source coverage without writing outputs.")
    args = parser.parse_args(argv)

    findings, audit = build_findings()
    out_dir = Path(args.output_dir)
    if args.validate_only:
        print(json.dumps(audit, indent=2))
        return 0
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / args.json_name
    md_path = out_dir / args.md_name
    doc = emit_findings(
        findings,
        json_path=json_path,
        markdown_path=None,
        title="LiteNPU Multi-Family Software-Stack Findings (Consolidated)",
    )
    base_md = render_findings_markdown(
        findings, title="LiteNPU Multi-Family Software-Stack Findings (Consolidated)"
    )
    md_path.write_text(_augment_consolidated_markdown(base_md, findings), encoding="utf-8")
    _audit_path(out_dir).write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(
        f"[synthesize] {audit['source_count']} source findings -> {doc['count']} consolidated findings "
        f"-> {json_path}, {md_path}, {_audit_path(out_dir)}"
    )
    print(json.dumps(audit["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
