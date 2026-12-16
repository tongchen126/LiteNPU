# `test/profiling` — Static Structural, Driver & Bare-Metal Profiling Helpers

Fast, host-only profiling helpers for models in `test/onnx_models/`. The toolkit
performs compile/structural analysis, static adapter/driver boundary analysis,
current bare-metal main static/RV32 audits, and an optional host `mock://` runner
probe. No RTL simulation, Vivado/FPGA execution, or kernel driver is required.

All generated artifacts belong under relative `build/` (for example
`build/refactor/baseline/` or `build/profiling/_cache/`). No production source
files are modified; all toolkit code lives under `test/profiling/`.

> **Phase 5 status (implementation complete and independently verified PASS — `V-STATIC-P5` `build/refactor/verify/P5/static/report.md`, `V-SIM-P5` `build/refactor/verify/P5/sim/report.md`; ready for the Phase 5 commit — commit hash not claimed in docs; static-verification fixes from initial B-01..B-11/M-01..M-03 through post-rerun delta/final layout LOC splits/consolidation, doc/metric truthfulness, and latest compiler mixed-ONCHIP/DDR slot fallback + demo ONCHIP binding fixes applied in the working tree):**
> Phase 4 v6-only compiler/loader/oracle/harness baseline remains in tree, with historical Phase 4
> verification reports under `build/refactor/verify/P4/` for the Phase 4 tree. Phase 5
> runtime/context/scheduler/executor implementation and the static-verification fix set are present
> in the working tree (serial ExecutionPlan executor, public `litenpu_context_*` API and public
> load diagnostics (`litenpu_load_diag_t`), model-owned shared BOs and workspace admission/isolation, BO pin lifecycle and
> safe destroy lifetime, scheduler deferred priority/aging/cancel/timeout/watchdog/core-reset/cap/
> fence-outcome behavior, per-core ONCHIP affinity/reservation/binding/reclaim + BO metadata
> generation/binding `onchip_generation` reset isolation, exact `DMA_COHERENT_IO` semantics,
> explicit pool/config/registry interfaces, FALLBACK_CLASSIFY layout-only fallback separation,
> MF-16 exact range sync with order/liveness-aware boundary sync, MF-17 fused staging, MF-26 C
> packer parity, MF-14 capability matrix and MF-15 direct-IO/liveness, mechanical runner/CPU
> frozen-descriptor layout resolution with approved pure `lp_layout_*` modules `litenpu_layout.c`/
> `litenpu_layout_f32.c`/`litenpu_layout_runtime.c` + `litenpu_layout_view.c` helper and
> `litenpu_session_io.c` boundary, legacy `litenpu_cmd_builder*.c` excluded until Phase 6 removal,
> §5.7 raw grep 22/31 modules informational only, 31 common C modules all <=2500 lines), with M5
> test migration complete and local implementation/fix logs under `build/refactor/P5/`.
> Latest compiler mixed-ONCHIP/DDR slot policy (ONCHIP allocations emitted only when slot 4 can be
> exclusively ONCHIP, otherwise deterministic all-DDR fallback with `total_onchip_bytes=0`
> preserving pure all-ONCHIP plans; `layout_normalize` rejects mixed/multiple ONCHIP slots; runtime
> B-06 single-slot-space invariant) and demo `mlp_gemm_chain` space-7 ONCHIP BO binding/error
> checks are applied.
> Phase 5 is independently verified PASS (`V-STATIC-P5` `build/refactor/verify/P5/static/report.md`,
> `V-SIM-P5` `build/refactor/verify/P5/sim/report.md`); ready for the Phase 5 commit — commit hash not claimed in docs.
> The tree currently has **79 root `test/test_*.py` files** including the Phase 5 host
> mock-backend suites (`test_context_concurrency.py`, `test_runtime_scheduler.py`,
> `test_model_residency.py`, `test_bo_pin_lifecycle.py`, `test_weight_pack_parity.py`,
> `test_layout_rows_copy.py`, `test_layout_runtime_residuals.py`, `test_mixed_onchip_slot_fallback.py`,
> `test_runtime_capabilities.py`, `test_runtime_direct_io.py`, `test_runtime_pool_config.py`, `test_onchip_reservation.py`,
> `test_runner_destroy_dma_coherent.py`, `test_kernel_profile_consistency.py`,
> `test_runner_row_resolution.py`, `test_executor_boundary_sync.py`, extended
> `test_plan_executor_serial.py`). Production execution/baking now goes through the Phase 5
> runtime/executor paths; `-9 LITENPU_ERR_UNSUPPORTED_OP` remains only for genuinely unsupported
> capability/contract gates (for example active `tile_loop.pipe_depth > 0`,
> `LITENPU_BATCH_FLAG_SPREAD`, and unsupported op/dtype/layout combinations), not general
> runner/session execution.

---

## Retained Modules

| Module | Purpose |
|---|---|
| `catalog.py` | Manifest-driven model catalog/filters (`test/onnx_models/manifest.json`), `baseline`/`sensitivity` geometry presets, and `build_hw_config()`. |
| `structural.py` | `compile_entry()` + `profile_structure()`: compiles ONNX into a `CompiledPackage`, reports per-layer op/dtype/shape/padding/quant metadata, execution class, fallback/hybrid reasons, runner-plan segmentation, logical/padded ops, and memory footprint. |
| `adapter_analysis.py` | Host-side ORT/ExecuTorch partitioner analysis, static boundary IO layout/FP32/copy model, static runner/session fast-path and direct-IO eligibility, and a source-pattern audit over current adapter/driver sources (`adapters/...`, `driver/common/...`). |
| `baremetal_analysis.py` | Current bare-metal main static audit (`demo/baremetal/main.c`, shared `driver/common`, `backend_baremetal.c`), cached RV32 freestanding cross-compile/zero-heap audit, and model-level blocker/path comparison. |
| `baremetal_runner_probe.py` / `.c` | Compiles and runs a host `mock://` runner/batch probe using `driver/common` + `backend_mock.c`/`mock_tile_exec.c` with `-DLITENPU_PROFILE_BAREMETAL=1` static pools, checking runner/batch 0-ULP output against a golden vector. |

---

## Scope & Canonical Production Paths

- **Linux production path**: kernel driver + Linux-specific library + shared
  `driver/common` session/runner + ORT/ExecuTorch adapters, canonical URI `npu://`
  (`backend_npu_dev.c`).
- **Current bare-metal main path**: `demo/baremetal/main.c` + shared `driver/common`
  (with `LITENPU_PROFILE_BAREMETAL=1` static pools and raw quantized views) +
  `driver/backends/backend_baremetal.c`, canonical URI `baremetal://0`.
- **Host probe**: test-only opt-in `mock://` backend via `backend_mock.c` +
  `mock_tile_exec.c`; it replaces `backend_baremetal.c`, so MMIO, IRQ/WFI, D-cache
  and L2 flush costs are not included. Timings are host wall-clock only.
- **Out of scope**: RTL simulation, FPGA/Vivado execution, and removed software
  tiers/harness paths.

---

## Quick Usage

Deterministic structural baseline (representative models across baseline and
sensitivity configs):

```sh
python3 tools/capture_structural_baseline.py
```

This writes `build/refactor/baseline/structural_baseline.json` using
`test/profiling/{catalog,structural,adapter_analysis}.py`.

Python API:

```python
from pathlib import Path

from litenpu.compiler import GoldenTileEmulator
from test.profiling.adapter_analysis import (
    analyze_adapters,
    analyze_boundary_io,
    analyze_driver_static,
    source_pattern_audit,
)
from test.profiling.baremetal_analysis import (
    analyze_baremetal,
    baremetal_cross_compile_audit,
    baremetal_static_audit,
    baremetal_topology,
)
from test.profiling.baremetal_runner_probe import run_baremetal_runner_probe
from test.profiling.catalog import (
    CONFIG_PRESETS,
    build_hw_config,
    list_categories,
    list_families,
    load_models,
    resolve_onnx_path,
    select_models,
)
from test.profiling.structural import compile_entry, profile_structure

# 1) Select a model and build a validated HardwareConfig (baseline/sensitivity).
entry = select_models(models=["resnet18"])[0]
hw_cfg, cfg_desc = build_hw_config(entry, config="baseline")

# 2) Compile and capture structural / runner-plan metrics.
compiled, compile_elapsed_s, onnx_path = compile_entry(entry, hw_cfg)
structure = profile_structure(
    compiled,
    hw_cfg,
    entry=entry,
    compile_elapsed_s=compile_elapsed_s,
    onnx_path=onnx_path,
    config_desc=cfg_desc,
)

# 3) Static adapter / boundary / driver analysis.
boundary = analyze_boundary_io(compiled, hw_cfg)
driver_static = analyze_driver_static(compiled, hw_cfg, structure)
adapter = analyze_adapters(
    compiled,
    hw_cfg,
    model_entry=entry,
    onnx_path=onnx_path,
    structure=structure,
)
patterns = source_pattern_audit()

# 4) Current bare-metal main static audit and optional RV32 cross-check.
topology = baremetal_topology()
static_audit = baremetal_static_audit()
cross_audit = baremetal_cross_compile_audit()
bm_summary = analyze_baremetal(
    compiled,
    hw_cfg,
    structure=structure,
    adapter=adapter,
    run_cross_check=False,
)
```

Host mock runner probe (requires a quantized input and optional golden output):

```python
import numpy as np

q_in = np.zeros(int(compiled.header.input_bytes), dtype=np.uint8)
expected = GoldenTileEmulator(compiled.pkg_bytes, hw_config=hw_cfg).run(q_in)
probe = run_baremetal_runner_probe(
    compiled,
    hw_cfg,
    q_in,
    expected,
    cache_dir=Path("build/profiling/runner_probe"),
)
```

---

## Notes

- `compile_entry()` / `profile_structure()` are deterministic and depend only on
  the ONNX model, `HardwareConfig`, and compiler/lowering code.
- `analyze_boundary_io()` and `analyze_driver_static()` are static mirrors of the
  session/runner runtime contracts; their scan patterns are keyed to the current module layout
  (`driver/common/litenpu_session_io.c` for layout/FP32 staging patterns, `litenpu_session.c` for
  session lifecycle/orchestration, and `driver/common/litenpu_runner.c`; B-04 moved the session
  layout/quant/dequant loops into the sole `session_io` boundary module). They do not execute
  hardware or allocate runtime buffers.
- `analyze_baremetal()` reports static pool checks, path comparison for `npu://`
  vs `baremetal://0`, and active blockers (`linux_only`, `baremetal_only`, `shared`).
- `baremetal_cross_compile_audit()` uses `riscv64-unknown-elf-gcc`/`nm` when
  available and caches results under `build/profiling/_cache/baremetal_cross/`.
- `run_baremetal_runner_probe()` compiles/runs the host `mock://` runner/batch probe through the
  current production runtime path with `LITENPU_PROFILE_BAREMETAL=1` static pools and baked graph
  descriptors (`enable_hw_baking=true`, `static_desc_buf`), exercising
  `litenpu_model_load_buffer` -> `litenpu_runner_create` -> `litenpu_runner_run` and
  `litenpu_runner_run_batch_bo` on the shared `driver/common/*.c` sources. The mock backend
  replaces `backend_baremetal.c`, so MMIO, IRQ/WFI, D-cache/L2 costs are not included and host
  timings are wall-clock only. Local Phase 5 implementation/fix logs under
  `build/refactor/P5/MIGRATE_MF01/` and `build/refactor/P5/FIX_*/` exercise this baked execution
  path and explicit pool/config static scans (B-03 updated `baremetal_analysis.py` patterns to
  `litenpu_pool`/`litenpu_runtime_config.h`); final layout LOC splits/consolidation and doc/metric
  truthfulness fixes are applied; Phase 5 is independently verified PASS (`V-STATIC-P5`
  `build/refactor/verify/P5/static/report.md`, `V-SIM-P5` `build/refactor/verify/P5/sim/report.md`);
  this README claims no independent full-discovery test count.
- `tools/capture_structural_baseline.py` and `test/test_perf_structures.py` rely
  on the structural/catalog/adapter modules; `test/test_v4_mf01_runner_baking.py`
  exercises `baremetal_analysis` + `baremetal_runner_probe` (v6 baked execution 0-ULP, batch
  flags including deterministic `SPREAD` rejection, static/heap profiles);
  `test/test_v4_mf02_input_prepack.py` exercises `adapter_analysis` + `structural` (v6 prepack
  metadata/binding, clean rejects, and Phase 5 execution paths). Phase 5 pure layout/packer
  parity is covered by `test/test_layout_rows_copy.py` and `test/test_weight_pack_parity.py`;
  host mock-backend runtime capability diagnostics and direct-IO/liveness coverage live in
  `test/test_runtime_capabilities.py` and `test/test_runtime_direct_io.py`; explicit pool config,
  per-core ONCHIP reservation, destroy/DMA-coherent, kernel-profile consistency, runner
  frozen-descriptor row resolution, and order/liveness-aware boundary sync coverage live in
  `test/test_runtime_pool_config.py`, `test/test_onchip_reservation.py`,
  `test/test_runner_destroy_dma_coherent.py`, `test/test_kernel_profile_consistency.py`,
  `test/test_runner_row_resolution.py`, `test/test_executor_boundary_sync.py`,
  `test/test_layout_runtime_residuals.py`, and `test/test_mixed_onchip_slot_fallback.py`
  (compiler mixed ONCHIP/DDR slot4 deterministic all-DDR fallback 0-ULP and pure all-ONCHIP
  preservation).
  Static analysis lists remain explicitly test-only/baselined (`baremetal_analysis.py` scans the
  current runtime/config files; the runner probe compiles the `driver/common/*.c` glob, which
  includes all 31 Phase 5 split modules). Non-legacy runtime layout/stride/tail/weight/tile/group
  geometry lives in approved `litenpu_layout.c`/`litenpu_layout_f32.c`/`litenpu_layout_runtime.c` +
  `litenpu_layout_view.c` helper modules (`litenpu_session_io.c` boundary); legacy
  `litenpu_cmd_builder*.c` remains excluded until Phase 6 removal; §5.7 raw grep 22/31 modules is
  informational only.
