# `test/profiling` — Static Structural, Driver & Bare-Metal Profiling Helpers

Fast, host-only profiling helpers for models in `test/onnx_models/`. The toolkit
performs compile/structural analysis, static adapter/driver boundary analysis,
current bare-metal main static/RV32 audits, and an optional host `mock://` runner
probe. No RTL simulation, Vivado/FPGA execution, or kernel driver is required.

All generated artifacts belong under relative `build/` (for example
`build/refactor/baseline/` or `build/profiling/_cache/`). No production source
files are modified; all toolkit code lives under `test/profiling/`.

> **Phase 4 status (working tree; independently verified PASS; ready for the Phase 4 commit — no
> commit hash claimed):** `V-STATIC-P4` PASS zero remaining defects
> (`build/refactor/verify/P4/static/report_r2.md`, original `report.md`; static gates
> `git diff --check`, `gen_contracts --check`, `check_layers` 138/138/0, strict C99/key py_compile,
> no RTL/target changes all PASS) and `V-SIM-P4` PASS (`build/refactor/verify/P4/sim/report_r2.md`
> and `report_r3.md`, original `report.md`; final emulator-flags delta fresh 19/19 tests 0 skips,
> manifest SHA matches emulator, frozen `.bin` unchanged; prior fresh reused per policy: core gate
> 238 pass + one documented opt-in `LITENPU_MATRIX_SIM` skip, R1/R2-SIM 3-tier 0-ULP 2 samples/24B,
> required-5/full-41 matrix 3-tier 0-ULP 41/41, C mock CommandRing 0-ULP, plan budget, build matrix
> prod/mock/kernel/RV32/boot ROM syntax; no board tests/no large `migen.sim`). Full 41/41 3-tier
> sweep passes, required-5/W4 proxies pass, 63 root `test/test_*.py` files, one documented opt-in
> skip; Phase 5 production execution/baking remains deferred (`-9 UNSUPPORTED_OP` as noted below).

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
- `analyze_boundary_io()` and `analyze_driver_static()` are static mirrors of
  `driver/common/litenpu_session.c` and `driver/common/litenpu_runner.c`; they do
  not execute hardware or allocate runtime buffers.
- `analyze_baremetal()` reports static pool checks, path comparison for `npu://`
  vs `baremetal://0`, and active blockers (`linux_only`, `baremetal_only`, `shared`).
- `baremetal_cross_compile_audit()` uses `riscv64-unknown-elf-gcc`/`nm` when
  available and caches results under `build/profiling/_cache/baremetal_cross/`.
- `run_baremetal_runner_probe()` compiles/runs the host `mock://` runner/batch probe;
  in the Phase 4 tree the production runtime exposes the baking config/metadata surface
  (`enable_hw_baking=true`, `static_desc_buf` accepted) while execution/baking ownership is
  deferred to Phase 5, so runner execution returns deterministic `-9 LITENPU_ERR_UNSUPPORTED_OP`
  and the probe reports that result (`available=false`, `runner_run.rc=-9`) rather than raising.
- `tools/capture_structural_baseline.py` and `test/test_perf_structures.py` rely
  on the structural/catalog/adapter modules; `test/test_v4_mf01_runner_baking.py`
  exercises `baremetal_analysis` + `baremetal_runner_probe` (v6 load/metadata/clean rejects and
  Phase 5 execution deferral); `test/test_v4_mf02_input_prepack.py` exercises `adapter_analysis` +
  `structural` (v6 prepack metadata/binding, clean rejects, and Phase 5 deferral).
