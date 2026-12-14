# LiteNPU Documentation

User-facing guides and references for LiteNPU. For the high-level overview and environment setup, start at [`README.md`](../README.md); each subsystem (`core/README.md`, `soc/README.md`, `driver/README.md`, `targets/README.md`, `test/README.md`, `bench/README.md`) also keeps its own local guide.

| Document | Who it's for | What you'll find |
|---|---|---|
| [`api_fpga.md`](api_fpga.md) | SoC & target integrators | Attaching the core with `add_litenpu()`, picking `HWFeature`s and tile geometry, CSR / `CommandRing` programming, and consuming `csr.csv` / `hw_manifest.json`. |
| [`api_software.md`](api_software.md) | Bare-metal, RISC-V Linux & PCIe host developers | Building `liblitenpu`, opening device URIs, loading packages, managing sessions and buffers, async/batched runs, and soft-core runtime/scheduler APIs. |
| [`feature_compatibility_matrix.md`](feature_compatibility_matrix.md) | Model deployers & hardware planners | Minimum `HWFeature` masks per model family, what's verified in simulation, and which architectures need graph rewrites or new hardware. |
| [`operator_support.md`](operator_support.md) | Model deployers & compiler users | Operator-by-operator mapping to hardware or CPU fallback, required feature bits, and shape/alignment constraints. |
| [`performance_estimation.md`](performance_estimation.md) | Performance & system engineers | First-order `16×16 @ 133 MHz` throughput model, estimated FPS table, tile-padding math, and measured reference silicon speedups. |
| [`verification_guide.md`](verification_guide.md) | Contributors & verification engineers | Tiered verification (`ir` → `emulator` → `c_sw` → `xsim` → silicon), the model-matrix suite, and how to reproduce runs quickly. |
| [`deployment_workflow.md`](deployment_workflow.md) | Application & system integrators | End-to-end build → compile → bundle → program → verify workflow and troubleshooting. |

## Conventions

- **Active environment:** Commands assume your Python venv is active (`source env.sh`) and optional toolchains (`vivado`, `riscv64-unknown-elf-gcc`) are on `PATH` or set via their standard env vars (see [Getting started](../README.md#getting-started)).
- **Build hygiene:** Keep generated models, bitstreams, and simulation artifacts under `$LITENPU_BUILD_DIR` (default `build/`).
- **Feature masks:** Written as presets (`CNN`, `SEQ_TF`, `VIT`, `FULL`) or expressions (`CNN+LOWBIT`, `FULL-TRANSFORMER`).
- **"Verified" in the matrix:** Means the proxy compiled for that mask, all compute layers mapped to hardware, and outputs matched bit-for-bit across the listed simulation tiers—not task accuracy on a real dataset.

## Subsystem guides

- [`README.md`](../README.md) — project overview, architecture, and quickstart
- [`soc/README.md`](../soc/README.md) — LiteX integration notes
- [`core/README.md`](../core/README.md) — tile datapath and sub-engines
- [`driver/README.md`](../driver/README.md) — public C library and backends
- [`targets/README.md`](../targets/README.md) — reference board targets and porting
- [`test/README.md`](../test/README.md) — unit tests and verification harness
- [`bench/README.md`](../bench/README.md) — benchmarks, profiler, and model zoo
