# `test/profiling` — Static Structural, Driver & Bare-Metal Profiling Helpers

Fast, host-only profiling helpers for models in `test/onnx_models/`. The toolkit
performs compile/structural analysis, static adapter/driver boundary analysis,
current bare-metal main static/RV32 audits, and an optional host `mock://` runner
probe. No RTL simulation, Vivado/FPGA execution, or kernel driver is required.

All generated artifacts belong under relative `build/` (for example
`build/refactor/baseline/` or `build/profiling/_cache/`). No production source
files are modified; all toolkit code lives under `test/profiling/`.

> **Project status:** Phases P1–P9 are committed (P1 `4dcd0dc`, P2 `141e6cf`, P3 `3671062`, P4 `45b2a1b`, P5 `6fea21c`, P6 `81be8df`, P7 `2e5d7ab`, P8 `b785924`, P9 `c5d2920`); Phase 10 cleanup (P10.S1) and documentation closeout (P10.S2) are complete and staged for the final Phase 10 commit of this refactor series; final phase-exit verification (`V-STATIC-P10`/`V-SIM-P10`/`PERF-P10`) and the Phase 10 commit remain integrator-owned (see git history and phase reports; no P10 commit hash is claimed here). Current counts: 193 root `test/test_*.py`, 42 `driver/common/*.c` modules (including the shared `litenpu_reloc_binding.c` helper and split runner owner modules), profiling source-pattern audit **27 patterns across 9 files** (all hit >0), informational raw `stride|STRIDED|PAD64` grep **25/42**, 11 generated artifacts (`GENERATED_RELS=11`, including `adapters/onnxruntime/_ep_context_gen.py` and adapter-local `adapters/onnxruntime/_ep_context_gen.h`), 22 baseline entries, and `check_layers.py` `PASS: findings=98 baselined=98 non_baselined=0`. See [`../../docs/software_stack_cleanup_audit.md`](../../docs/software_stack_cleanup_audit.md) for the P10.S1 dead-code/rule-dedup audit and [`../README.md`](../README.md) for the test/guard index.
>
> **Ownership/complexity gates:** `tools/check_layers.py` enforces never-baselined `OWNERSHIP_RULES` (private field/include direction, P5.S3 session shell, P5.S4 single error/diag owner, P6.S1 runner split/header matrix, P6.S2 runtime caller-allocated accessor contract, P6.S3 runtime probe guard, P6.S4 representative call-chain/wrapper audit, P7.S3 prepared-graph/kops/graph-handle ownership, P8.S4 validator submodule ownership) and `OPERATOR_METADATA_RULES` (`operator_metadata_manual_mirror`, exact 7 `OPERATOR_METADATA_EXEMPT_SYMBOLS`, spec-derived `BOUNDARY_PASS_LAYER_OPS`, descriptor aliases `SET_BASE`/`NOP_FENCE`), plus Phase 3A/3B/4/6/oracle/ABI/CPU-freeze guards. `tools/ownership_metrics.py --stage <id>` emits deterministic stage JSON for legal stages `P5.S2`/`P5.S3`/`P5.S4`/`P5`, `P6.S1`–`P6.S4`/`P6`, `P7.S1`–`P7.S3`/`P7`, `P8.S1`–`P8.S9`/`P8`, `P10.S1`/`P10.S2`/`P10` (`P5.S1`/unknown rc=2; threshold failure writes JSON rc=1; full 15-key active set at `P8.S8`/`P8.S9`/`P8`/`P10.S1`/`P10.S2`/`P10`). `test/test_ownership_rules.py` and `test/test_operator_registry.py` provide synthetic positive/negative coverage and real-repo test-local payload caching; P10.S1 consolidated duplicate full-repo scans into the cached canonical `test_architecture_boundaries.py` gate + one CLI smoke. These are host-only static checks and do not change profiling methodology. Session/context thin shells, the single per-core error owner (`litenpu_exec_error.c`), the split runner modules (`litenpu_runner.c`/`_io`/`_templates`/`_kg`/`_async`/`_rows` behind declaration-only `litenpu_runner_internal.h` and owner-only `litenpu_runner_private.h`), and the five validator owner modules are tracked through the derived `driver/common/*.c` glob and static source lists. Runtime/workspace/model/sync test and profiling probes use narrow accessors only (full-type stack/static allocation and `litenpu_rt_workspace_cfg_t::sync_state` remain allowed; no test field-exposing headers/macros). See [`../../docs/operator_support.md`](../../docs/operator_support.md) §6 and [`../../docs/verification_guide.md`](../../docs/verification_guide.md) for the full contract summary.

---

## Retained Modules

| Module | Purpose |
|---|---|
| `catalog.py` | Manifest-driven model catalog/filters (`test/onnx_models/manifest.json`), `baseline`/`sensitivity` geometry presets, and `build_hw_config()`. |
| `structural.py` | `compile_entry()` + `profile_structure()`: compiles ONNX into a `CompiledPackage`, reports per-layer op/dtype/shape/padding/quant metadata, execution class, fallback/hybrid reasons, runner-plan segmentation, logical/padded ops, and memory footprint. |
| `adapter_analysis.py` | Host-side ORT/ExecuTorch partitioner analysis, static boundary IO layout/FP32/copy model, static runner/session fast-path and direct-IO eligibility, and a source-pattern audit over current adapter/driver sources (`adapters/...`, `driver/common/...`). |
| `baremetal_analysis.py` | Current bare-metal main static audit (`deploy/baremetal/main.c`, shared `driver/common`, `backend_baremetal.c`), cached RV32 freestanding cross-compile/zero-heap audit, and model-level blocker/path comparison. |
| `baremetal_runner_probe.py` / `.c` | Compiles and runs a host `mock://` runner/batch probe using the `driver/common` glob + `driver/sources.mk` `LITENPU_DRIVER_BACKEND_MOCK_SRCS` (no duplicated backend list) with `-DLITENPU_PROFILE_BAREMETAL=1` static pools, checking runner/batch 0-ULP output against a golden vector. |

> **P10.S1 note (D8 shared C comment/string stripper):** `baremetal_analysis.py` and four test
> modules reuse the shared `tools/check_layers.py._strip_c_comments_and_strings` helper instead
> of private comment/string strippers; comments/string literals remain blanked while the shared
> helper preserves line breaks and handles line continuations. Profiling methodology and counts
> remain unchanged: source-pattern audit **27 patterns across 9 files** (all hit >0), derived
> `driver/common/*.c` glob **42 modules**, and informational raw `stride|STRIDED|PAD64` grep
> **25/42**. Guard-suite consolidation/test-index entries live in [`../README.md`](../README.md)
> and [`../../docs/software_stack_cleanup_audit.md`](../../docs/software_stack_cleanup_audit.md);
> local P10.S1 evidence logs are under `build/refactor/swstack2/P10/S1/`.

---

## Scope & Canonical Production Paths

- **Linux production path**: kernel driver + Linux-specific library + shared
  `driver/common` session/runner + ORT/ExecuTorch adapters, canonical URI `npu://`
  (`backend_npu_dev.c`).
- **Current bare-metal main path**: `deploy/baremetal/main.c` + shared `driver/common`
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

- `compile_entry()` / `profile_structure()` are deterministic and depend only on the ONNX model,
  `HardwareConfig`, and compiler/lowering code.
- `analyze_boundary_io()` and `analyze_driver_static()` are static mirrors of the
  session/runner runtime contracts; their scan patterns are keyed to the current module layout:
  `driver/common/litenpu_exec_io.c` (layout/FP32/staging/prepack and user-tensor boundary),
  `litenpu_exec_shape_cache.c` (shape-cache ownership), `litenpu_session.c` (thin public session
  shell entry points), `litenpu_exec_async.c` (batch/async fast-path guards),
  `litenpu_exec_core.c` (execution-core lifecycle/orchestration), the split runner modules
  `litenpu_runner.c` (lifecycle/init/destroy, host/device helpers, introspection),
  `litenpu_runner_io.c` (IO/prepack/cache/copies, hot IO stats/workspace-sync helpers),
  `litenpu_runner_templates.c` (templates/reloc/baking), `litenpu_runner_kg.c` (graph
  cache/CRC/bindings), `litenpu_runner_async.c` (sync/async/batch execution, scratch layout,
  async slots/batch including the pure-HW async guard), and `litenpu_runner_rows.c` (row
  layout/copies). It also tracks the P6.S2 single scratch-layout helper, compile-time
  worst-case/static scratch assertions, dedicated `batch_state` substructure, explicit
  static-profile capacity, the runtime accessor contract (`litenpu_runtime.h` complete
  caller-allocated types + narrow accessors; `litenpu_runtime.c` owner; probes accessor-only
  with the embedded-C probe guard active at `--stage P6.S3`), and the shared freestanding
  relocation/binding authority `driver/common/litenpu_reloc_binding.c` +
  `driver/include/internal/litenpu_reloc_binding.h` (kernel shared subset, `reloc_binding`
  owner group). The source-pattern audit currently has **27 patterns across 9 files** and all
  hit >0. They model the framework-wrapper LOGICAL host-view path through the thin adapters
  (`litenpu_context_*` -> `litenpu_exec_io.c` staging boundaries); the static
  `adapter_path_zero_copy_bo_possible=True` flag refers to direct C/ET standalone tensor-view
  APIs forwarding caller BO/RAW views unchanged, not to framework wrappers (which build LOGICAL
  host views without a BO). Actual direct-IO zero-copy copy counts (eligible 1-in/1-out RAW INT8
  caller-BO path: 0 passes / 0 bytes via `litenpu_runner_get_io_copy_stats`; framework LOGICAL
  wrappers retain 4 total boundary passes — 2 staging + 2 runner workspace copies — and are not
  claimed 0) are measured in `test/test_runtime_direct_io_zero_copy.py`, not by this structural
  mirror. They do not execute hardware or allocate runtime buffers.
- `analyze_baremetal()` reports static pool checks, path comparison for `npu://` vs
  `baremetal://0`, and active blockers (`linux_only`, `baremetal_only`, `shared`).
- `baremetal_cross_compile_audit()` uses `riscv64-unknown-elf-gcc`/`nm` when available and
  caches results under `build/profiling/_cache/baremetal_cross/`.
- `run_baremetal_runner_probe()` compiles/runs the host `mock://` runner/batch probe through the
  production runtime path with `LITENPU_PROFILE_BAREMETAL=1` static pools and baked graph
  descriptors (`enable_hw_baking=true`, `static_desc_buf`), exercising
  `litenpu_model_load_buffer` -> `litenpu_runner_create` -> `litenpu_runner_run` and
  `litenpu_runner_run_batch_bo` on the shared `driver/common/*.c` sources. The mock backend
  replaces `backend_baremetal.c`, so MMIO, IRQ/WFI, D-cache/L2 costs are not included and host
  timings are wall-clock only. The probe compiles the derived `driver/common/*.c` glob (all 42
  current modules, including `litenpu_reloc_binding.c`) and uses the shared
  `test/harness/validator_sources.py::_validator_sources()` helper for the five canonical
  validator owner modules. This README makes no independent full-discovery test-count claim;
  host/mock evidence is not board timing.
- `tools/capture_structural_baseline.py` and `test/test_perf_structures.py` rely on the
  structural/catalog/adapter modules. `test/test_v4_mf01_runner_baking.py` exercises
  `baremetal_analysis` + `baremetal_runner_probe` (v6 baked execution 0-ULP, batch flags
  including deterministic `SPREAD` rejection, static/heap profiles); `test/test_v4_mf02_input_prepack.py`
  exercises `adapter_analysis` + `structural` (v6 prepack metadata/binding, clean rejects, and
  production execution paths). Runtime/layout/kernel coverage lives in the root suites listed in
  [`../README.md`](../README.md): `test_layout_rows_copy.py`, `test_runtime_capabilities.py`,
  `test_runtime_direct_io.py`, `test_runtime_pool_config.py`, `test_onchip_reservation.py`,
  `test_runner_destroy_dma_coherent.py`, `test_kernel_profile_consistency.py`,
  `test_runner_row_resolution.py`, `test_executor_boundary_sync.py`,
  `test_layout_runtime_residuals.py`, `test_mixed_onchip_slot_fallback.py`,
  `test_adapter_io_limits.py`, `test_partitioner_capability_rules.py`,
  `test_phase6_three_way_consistency.py`, `test_descriptor_contract_gen.py`,
  `test_phase6_lint_rules.py`, `test_quant_layout_parity.py`,
  `test_cpu_fallback_packed_weights.py`, `test_hw_im2col_prepass.py`,
  `test_grouped_im2col_plan_parity.py`, `test_runtime_alloc_reuse.py`,
  `test_runtime_direct_io_zero_copy.py`, and the P10 guard/ownership/operator suites.
- Static analysis lists remain explicitly test-only/baselined (and consistent with
  `tools/check_layers.py` rules). Runtime layout/stride/tail/weight/tile/group geometry lives in
  approved `litenpu_layout.c`/`litenpu_layout_f32.c`/`litenpu_layout_runtime.c` +
  `litenpu_layout_view.c` helper modules (`litenpu_exec_io.c` user-tensor boundary in the split
  execution core); `litenpu_cmd_builder.c` is a 149-line graph container/reloc/finalize module
  and `compiler/plan_emitter.py` is the sole descriptor emitter; literal
  `stride|STRIDED|PAD64` scanning matches 25/42 modules and remains informational only.
