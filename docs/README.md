# LiteNPU Documentation

User-facing guides and references for LiteNPU. For the high-level overview and environment setup, start at [`README.md`](../README.md); each subsystem (`core/README.md`, `soc/README.md`, `driver/README.md`, `targets/README.md`, `test/README.md`, `bench/README.md`) also keeps its own local guide.

> **Phase 4 status (working tree; independently verified PASS; ready for the Phase 4 commit — no commit hash claimed):** Phase 4 implementation is complete and independently verified: `V-STATIC-P4` PASS zero remaining defects (`build/refactor/verify/P4/static/report_r2.md`, original `report.md`; static gates `git diff --check`, `gen_contracts --check`, `check_layers` 138/138/0, strict C99/key py_compile, no RTL/target changes all PASS) and `V-SIM-P4` PASS (`build/refactor/verify/P4/sim/report_r2.md` and `report_r3.md`, original `report.md`; final emulator-flags delta fresh 19/19 tests 0 skips, manifest SHA matches emulator, frozen `.bin` unchanged; prior fresh reused per policy: core gate 238 pass + one documented opt-in `LITENPU_MATRIX_SIM` skip, R1/R2-SIM 3-tier 0-ULP 2 samples/24B, required-5/full-41 matrix 3-tier 0-ULP 41/41, C mock CommandRing 0-ULP, plan budget, build matrix prod/mock/kernel/RV32/boot ROM syntax; no board tests/no large `migen.sim`). Full 41/41 3-tier sweep passes, required-5/W4 proxies pass, 63 test files, one documented opt-in skip; Phase 5 production execution remains deferred (execution APIs return `-9 LITENPU_ERR_UNSUPPORTED_OP`).

| Document | Who it's for | What you'll find |
|---|---|---|
| [`api_fpga.md`](api_fpga.md) | SoC & target integrators | Attaching the core with `add_litenpu()`, picking `HWFeature`s and tile geometry, CSR / `CommandRing` programming, and consuming `csr.csv` / `hw_manifest.json`. |
| [`api_software.md`](api_software.md) | Bare-metal, RISC-V Linux & PCIe host developers | Building `liblitenpu`, opening canonical device URIs, loading packages, managing sessions and buffers, async/batched runs, framework adapters, and package binary ABI guarantees. |
| [`feature_compatibility_matrix.md`](feature_compatibility_matrix.md) | Model deployers & hardware planners | Minimum `HWFeature` masks per model family, what's verified in the current host tiers (`ir`/`emulator`/`mockplan`), and which architectures need graph rewrites or new hardware. |
| [`operator_support.md`](operator_support.md) | Model deployers & compiler users | Operator-by-operator mapping to hardware or CPU fallback, required feature bits, and shape/alignment constraints. |
| [`performance_estimation.md`](performance_estimation.md) | Performance & system engineers | First-order `16×16 @ 133 MHz` throughput model, estimated FPS table, tile-padding math, and measured reference silicon speedups. |
| [`verification_guide.md`](verification_guide.md) | Contributors & verification engineers | Canonical v6 host verification tiers (`ir`, `emulator`, and the `mockplan` mechanical ExecutionPlan mock/host runtime covering full LCP2/OpRecord/IO records and required+CPU/layout ops with mock-only labels; not a host C backend; unknown/unsupported opcodes fail loudly), the model-matrix suite, and how to reproduce runs; later phases add runtime/RTL/board verification (final board sign-off planned for Phase 8). |
| [`deployment_workflow.md`](deployment_workflow.md) | Application & system integrators | End-to-end build → compile → bundle → program → verify workflow and troubleshooting. |

## Conventions

- **Active environment:** Commands assume your Python venv is active (`source env.sh`) and optional toolchains (`vivado`, `riscv64-unknown-elf-gcc`) are on `PATH` or set via their standard env vars (see [Getting started](../README.md#getting-started)).
- **Build hygiene:** Keep generated models, bitstreams, and simulation artifacts under `$LITENPU_BUILD_DIR` (default `build/`).
- **Feature masks:** Written as presets (`CNN`, `SEQ_TF`, `VIT`, `FULL`) or expressions (`CNN+LOWBIT`, `FULL-TRANSFORMER`).
- **"Verified" in the matrix:** Means the proxy compiled for that mask, all compute layers mapped to hardware, and outputs matched bit-for-bit across the current canonical v6 host verification tiers (`ir`, `emulator`, and `mockplan`)—not task accuracy on a real dataset. `mockplan` is a mechanical mock/host runtime, not a host C backend, and truly unknown/unsupported opcodes fail loudly. RTL and board evidence is deferred to later phases (final board verification is planned for Phase 8) and is not claimed here.

## Subsystem guides

- [`README.md`](../README.md) — project overview, architecture, and quickstart
- [`soc/README.md`](../soc/README.md) — LiteX integration notes
- [`core/README.md`](../core/README.md) — tile datapath and sub-engines
- [`driver/README.md`](../driver/README.md) — public C library and backends
- [`targets/README.md`](../targets/README.md) — reference board targets and porting
- [`test/README.md`](../test/README.md) — unit tests and verification harness
- [`bench/README.md`](../bench/README.md) — benchmarks, profiler, and model zoo
