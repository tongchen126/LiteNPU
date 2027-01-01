# LiteNPU Documentation

User-facing guides and references for LiteNPU. For the high-level overview and environment setup, start at [`README.md`](../README.md); each subsystem (`core/README.md`, `soc/README.md`, `driver/README.md`, `targets/README.md`, `test/README.md`, `bench/README.md`) also keeps its own local guide.

> **Project status:** Phases P1–P9 are committed (P1 `4dcd0dc`, P2 `141e6cf`, P3 `3671062`, P4 `45b2a1b`, P5 `6fea21c`, P6 `81be8df`, P7 `2e5d7ab`, P8 `b785924`, P9 `c5d2920`). Phase 10 cleanup (P10.S1 guard/test/dead-code/rule-dedup) and documentation closeout (P10.S2) are complete and staged for the final Phase 10 commit of this refactor series; final phase-exit verification (`V-STATIC-P10`/`V-SIM-P10`/`PERF-P10`) and the Phase 10 commit remain integrator-owned (see git history and phase reports; no P10 commit hash is claimed here).
>
> Current tree: 193 root `test/test_*.py`, 42 `driver/common/*.c`, raw `stride|STRIDED|PAD64` grep 25/42 (informational), profiling source-pattern audit 27 patterns across 9 files, 11 generated artifacts (`GENERATED_RELS=11`, including `adapters/onnxruntime/_ep_context_gen.py` and adapter-local `adapters/onnxruntime/_ep_context_gen.h`), 22 baseline entries, `check_layers.py` `findings=98 baselined=98 non_baselined=0`, `gen_contracts.py --check` OK. See [`software_stack_cleanup_audit.md`](software_stack_cleanup_audit.md) for the phase summary, P10.S1 dead-code deletion list, rule/check dedup table, kept/rejected surfaces, and test index.

| Document | Who it's for | What you'll find |
|---|---|---|
| [`api_fpga.md`](api_fpga.md) | SoC & target integrators | Attaching the core with `add_litenpu()`, picking `HWFeature`s and tile geometry, CSR / `CommandRing` programming, and consuming `csr.csv` / `hw_manifest.json`. |
| [`api_software.md`](api_software.md) | Bare-metal, RISC-V Linux & PCIe host developers | Building `liblitenpu`, opening canonical device URIs, loading packages, managing sessions and buffers, async/batched runs, framework adapters, and package binary ABI guarantees. |
| [`feature_compatibility_matrix.md`](feature_compatibility_matrix.md) | Model deployers & hardware planners | Minimum `HWFeature` masks per model family, what's verified in the current host tiers (`ir`/`emulator`/`mockplan`), and which architectures need graph rewrites or new hardware. |
| [`operator_support.md`](operator_support.md) | Model deployers & compiler users | Operator-by-operator mapping to hardware or CPU fallback, required feature bits, and shape/alignment constraints; capability/ONNX metadata single source is `spec/ops.json` (part of the 11 generated contract artifacts, `GENERATED_RELS=11`, including `adapters/onnxruntime/_ep_context_gen.py` and adapter-local `adapters/onnxruntime/_ep_context_gen.h` from `spec/ep_context.json`) queried via `compiler/operators.py` (P8.S7; 32 canonical ops/33 `OpType.__members__`, 86 ONNX ops with sole `DequantizeLinear` dispatch exception; P8.S8 zero-baseline `operator_metadata_manual_mirror` guard with exact 7 `OPERATOR_METADATA_EXEMPT_SYMBOLS`, spec-derived `BOUNDARY_PASS_LAYER_OPS` not exempt, and `operator_metadata_manual_mirror_findings=0` 15-key metric). |
| [`performance_estimation.md`](performance_estimation.md) | Performance & system engineers | First-order `16×16 @ 133 MHz` throughput model, estimated FPS table, tile-padding math, and measured reference silicon speedups. |
| [`llm_performance.md`](llm_performance.md) | LLM toolchain users & performance engineers | Full live RK-XCKU5P (220 MHz FULL) LLM benchmark: 8 exported models, prefill/decode/512p+64/streaming TTFT/concurrency results, export/model matrix, hardware/software environment, Qwen3.5-0.8B decode analysis, caveats, reproduction commands, 200 MHz LiteDRAM vs 220 MHz MIG build comparison, and 16×32×2 LiteDRAM build-attempt status. |
| [`software_stack_profiling_and_rtl_duty.md`](software_stack_profiling_and_rtl_duty.md) | Performance, runtime & system engineers | Reproducible host CPU profiling methodology for bare-metal, C library/runtime, framework adapters, and structural checks (fake CSR/kernel backends, pinned CPU, counters/gprof/RV32 proxies, test economy), plus RTL duty-cycle/utilization definitions (`hw_cyc`, wall time, `GOPS_busy`/`GOPS_wall`, `duty_pct`), board measurement guidance, non-meaning caveats, and a low-duty diagnosis checklist. |
| [`verification_guide.md`](verification_guide.md) | Contributors & verification engineers | Canonical v6 host verification tiers (`ir`, `emulator`, and `mockplan` mechanical ExecutionPlan mock/host runtime; not a host C backend), C runtime/context + guard/ownership/operator suites, model-matrix suite, reproduction commands, and P10.S1 guard consolidation (§4.3). |
| [`software_stack_cleanup_audit.md`](software_stack_cleanup_audit.md) | Contributors & maintainers | Phase P1–P9 summary/commit table, P10.S1 dead-code deletion inventory and rule/check dedup audit (kept/merged/removed + reasons), actual LOC/net effect, updated test/guard index, and local evidence pointers. |
| [`deployment_workflow.md`](deployment_workflow.md) | Application & system integrators | End-to-end build → compile → bundle → program → verify workflow and troubleshooting. |

## Conventions

- **Active environment:** Commands assume your Python venv is active (`source env.sh`) and optional toolchains (`vivado`, `riscv64-unknown-elf-gcc`) are on `PATH` or set via their standard env vars (see [Getting started](../README.md#getting-started)).
- **Build hygiene:** Keep generated models, bitstreams, and simulation artifacts under `$LITENPU_BUILD_DIR` (default `build/`).
- **Feature masks:** Written as presets (`CNN`, `SEQ_TF`, `VIT`, `FULL`) or expressions (`CNN+LOWBIT`, `FULL-TRANSFORMER`).
- **"Verified" in the matrix:** Means the proxy compiled for that mask, all compute layers mapped to hardware, and outputs matched bit-for-bit across the canonical v6 host verification tiers (`ir`, `emulator`, and `mockplan`)—not task accuracy on a real dataset. `mockplan` is a mechanical mock/host runtime, not a host C backend, and truly unknown/unsupported opcodes fail loudly. C runtime/context/scheduler/executor suites and adapter/contract/runtime suites run on the host (opt-in `mock://` backend / canonical tiers) and have no board/hardware test claim. See [`software_stack_cleanup_audit.md`](software_stack_cleanup_audit.md) for the P1–P10 commit/verification summary and [`../test/README.md`](../test/README.md) for the current 193-file test index.

## Subsystem guides

- [`README.md`](../README.md) — project overview, architecture, and quickstart
- [`soc/README.md`](../soc/README.md) — LiteX integration notes
- [`core/README.md`](../core/README.md) — tile datapath and sub-engines
- [`driver/README.md`](../driver/README.md) — public C library and backends
- [`targets/README.md`](../targets/README.md) — reference board targets and porting
- [`test/README.md`](../test/README.md) — unit tests and verification harness
- [`bench/README.md`](../bench/README.md) — benchmarks, profiler, and model zoo
