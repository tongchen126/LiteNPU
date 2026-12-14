# LiteNPU Documentation

This directory collects the user-facing reference material for LiteNPU. The root
[`README.md`](../README.md) is the project overview and quickstart; the subsystem guides
(`core/README.md`, `soc/README.md`, `driver/README.md`, `targets/README.md`, `test/README.md`,
`bench/README.md`) remain the source of truth for their own directories. The documents here are
organized by *what a user is trying to do*.

| Document | Audience | What it answers |
|---|---|---|
| [`api_fpga.md`](api_fpga.md) | SoC / target integrators | How to attach the accelerator with `add_litenpu()`, select `HWFeature`s and tile geometry, drive CSRs / CommandRing, and consume `csr.csv` / `hw_manifest.json`. |
| [`api_software.md`](api_software.md) | Bare-metal, RISC-V Linux and PCIe host application developers | How to build/link `liblitenpu`, open a device URI, load a package, create sessions, bind tensors/buffers, run synchronously/async/batched, and use the soft-core runtime/scheduler APIs. |
| [`feature_compatibility_matrix.md`](feature_compatibility_matrix.md) | Model deployers, hardware planners | What `HWFeature` means, which minimum feature mask each common model family needs, what was actually verified in simulation, and what is known to need new hardware. |
| [`operator_support.md`](operator_support.md) | Model deployers, compiler users | Operator-by-operator mapping to hardware/CPU, required feature bits, and shape/alignment constraints. |
| [`performance_estimation.md`](performance_estimation.md) | Performance / product engineers | The transparent 16×16 @ 133 MHz throughput model, the estimated FPS table, tile-padding efficiency, measured reference end-to-end speedups, and the assumptions/caveats behind them. |
| [`verification_guide.md`](verification_guide.md) | Contributors, verification engineers | The tiered verification strategy (`ir` → `emulator` → `c_sw` → `xsim` → silicon), the new model-matrix suite, and how to reproduce evidence without using slow Python `migen.sim`. |
| [`deployment_workflow.md`](deployment_workflow.md) | Application / system integrators | End-to-end build → compile → bundle → program → verify flow, with artifact contracts and troubleshooting. |

## Before you start

Set up the Python environment and toolchains first. [Prepare the environment](../README.md#1-prepare-the-environment)
in the root README covers the virtual environment (PEP 668), the LiteX ecosystem packages, the
required `pythondata-*` packages, and the RISC-V/host toolchains. The commands in this directory
assume that environment is active.

## Conventions

- Commands assume the Python environment is active (`source env.sh`) and that optional toolchains
  (`vivado`, `riscv64-unknown-elf-gcc`) are on `PATH` or configured through their standard
  environment variables. Nothing here depends on an absolute checkout path.
- Generated models, bitstreams and simulation artifacts belong under `$LITENPU_BUILD_DIR`
  (default `build/`).
- Feature masks are written as presets (`CNN`, `SEQ_TF`, `VIT`, `FULL`) or explicit expressions
  (`CNN+LOWBIT`, `FULL-TRANSFORMER`). The numeric value is shown where useful.
- "Verified" in the matrix means **compiled for that mask, every compute layer accelerated, and
  0-ULP byte-exact across the stated simulation tiers** — not task accuracy on a real dataset.

## Related subsystem guides

- [`README.md`](../README.md) — project overview, architecture, and pointers to the hardware-feature,
  resource and integration references.
- [`soc/README.md`](../soc/README.md) — LiteX integration notes.
- [`core/README.md`](../core/README.md) — tile datapath and sub-engines.
- [`driver/README.md`](../driver/README.md) — public C library and backends.
- [`targets/README.md`](../targets/README.md) — reference board targets and porting.
- [`test/README.md`](../test/README.md) — canonical test suites and reusable harness.
- [`bench/README.md`](../bench/README.md) — benchmarks, profiler and model zoo.
