# `LiteNPU` Verification Suite & Reusable Harness (`test/`)

This directory contains the automated unit test suites, ABI/RTL contract checks, and the **reusable parameterized multi-tier 0-ULP verification harness (`test/harness/`)** used across `LiteNPU` development and every v3 roadmap Phase (`P0-0` through `Final-Verify`).

> **Slow-simulation guardrail (`migen_sim`)**:
> - `--tiers all` is **forbidden** and rejected with a clear error because it expands to include Python `migen.sim` (`migen_sim`) plus every hardware tier. Always pass explicit tier lists such as `--tiers ir,emulator,c_sw` or a directed `--tiers ir,emulator,c_sw,xsim` request.
> - Running `migen_sim` on **medium/large models or multi-sample/multi-distribution sweeps is forbidden**. Such requests are rejected by `VerificationPipeline`/the CLI unless the caller explicitly opts in with `--allow-migen-sim` or `LITENPU_HARNESS_ALLOW_MIGEN_SIM=1`; use fast software tiers (`ir,emulator,c_sw`) for broad sweeps and single-sample directed Vivado `xsim`/FPGA for RTL evidence.
> - There is **no `mock` harness tier**. `mock` is a host-only C backend used by unit/host tests, not a verification tier; do not add or expect `--tiers mock`. The registered Phase 3A `mockplan` tier is a separate mechanical v6 ExecutionPlan mock/host runtime (`test/harness/mock_plan_runtime.py`), not the legacy `mock` C backend.

---

## 1. Responsibility Boundary: `test/` vs `bench/`

| Dimension | `test/` (This Directory) | `bench/` (`litenpu.bench`) |
|-----------|--------------------------|----------------------------|
| **Primary Goal** | **Correctness gate**: unit contracts, ABI/CSR invariants, feature gating, CPU fallbacks, and strict **0-ULP byte-for-byte parity** across all software, RTL, and silicon tiers. | **Performance & accuracy evaluation**: E2E latency, HW tile cycles, DMA `Stall%`, `MMIO%`, GOPS, Roofline modeling, `HWFeature` ablations, and real-dataset task accuracy. |
| **Workloads** | Fast synthetic edge-case micro/medium/large QDQ/QAT/W4A8 graphs (aligned + odd boundaries `M=1,7,29`, `C=3,24,40`, `S=50,197`, odd `H/W`) + compact MNIST real digits. | Standardized operator microbenchmarks, `K`-sweep curves, and multi-level real-world model/dataset suites. |
| **Execution Cadence** | Every code change & every Phase **Stage A / Stage B** gate (`unittest discover` + `test/verify_harness.py`). | Architectural bottleneck analysis, pre/post-optimization speedup measurement, and release reporting. |
| **Board Coupling** | **Zero `targets/` imports**; consumes `--hw-dir` (`csr.csv` / `hw_manifest.json`) when running on FPGA. | **Zero `targets/` imports**; consumes `--hw-dir` or `--bundle` (`bundle_manifest.json`). |

---

## 2. Directory & File Map

```text
test/
├── __init__.py                         # Test package marker
├── README.md                           # Verification architecture & Stage B usage guide (this file)
├── verify_harness.py                   # Standalone CLI entrypoint (`python3 test/verify_harness.py ...`)
├── harness/                            # Reusable Parameterized Verification Harness (no `test_*.py` files)
│   ├── __init__.py                     # Public Python API exports (`from test.harness import ...`)
│   ├── distributions.py                # 6 deterministic input distributions + external / MNIST sample injection
│   ├── models.py                       # Parameterized QDQ/QAT/W4A8 builders & micro/medium/large ModelSpec catalog
│   ├── backends.py                     # Unified runners: `ir`, `emulator`, `c_sw`, `migen_sim`, `xsim`, `fpga`
│   ├── mock_plan_runtime.py            # Phase 3A mechanical v6 plan runtime (`mockplan` tier, reloc/tile-loop helpers)
│   ├── pipeline.py                     # Multi-tier 0-ULP comparator (`TierMismatchError`), fallback & caps verifier
│   └── cli.py                          # CLI parser & batch runner (`python3 -m test.harness.cli ...`)
├── golden/                             # Frozen numpy-oracle golden corpus (manifest + tiny .bin inputs/outputs + explicit refreeze script)
├── test_oracle_independence.py         # Phase 3A oracle independence guard (emulator/golden must not reuse runtime layout primitives/emitter)
├── test_golden_corpus.py               # Phase 3A frozen golden corpus read-only checks
├── test_reloc_contract.py              # Phase 3A real 64B `HWTileDesc` template/reloc contract & negative tests (8)
├── test_plan_cardinality.py            # Phase 3A single-plan cardinality/`PLAN_DIRECTORY`/clean-reject tests (9)
├── test_hw_geometry_fingerprint.py     # Phase 3A `hw_geometry` fingerprint field/reject tests (6)
├── test_layout_algebra.py              # Phase 3A Python/C/emulator layout algebra parity/property tests (8)
├── test_step_kind_coverage.py          # Phase 3A closed step-kind coverage matrix tests (6)
├── test_plan_schedule.py               # Phase 3A static waits/access conflict closure/schedule tests (22; not hardware overlap evidence)
├── test_tile_pipeline.py               # Phase 3A tile-loop schema/conflict/copy + ABI v3 `pipe_depth>0` reject tests (25)
├── test_p3a_boundary_rules.py          # Phase 3A boundary lint rule tests (9)
├── pkg_compiler/                       # Thin compatibility re-export shim of `litenpu.compiler` for v4 package test harnesses
├── c_fixtures/                         # Compile-time C11 `sizeof`/`offsetof` ABI checks, mock LiteX CSR headers & Phase 3A `plan_contract_probe.c`
├── stage/                              # Local untracked archive of historical `test_phase1..4_*.py` (NO `__init__.py`)
├── test_common_abi.py                  # DTypes, 64B `PackageHeader`/`LayerDesc`/`JobDesc` round-trip, C ABI & requant
├── test_compiler_u1_u3.py              # Compiler U1 (ONNX IR vs ORT), U2 (packing, arena, CRC32, CLI), U3 (Emulator)
├── test_core_u4.py                     # `SIMDPEArray`, `RequantEpilogue`, `TileEngine` GEMM/Ping-Pong & xsim cosim
├── test_dma_u5.py                      # `TensorDMA` (`LiteDRAMNativePort` 64/128b & Wishbone 32/64b) + alignment guards
├── test_runtime_u6.py                  # Zero-malloc C99 runtime, loaders, RV32 cross-compile, scheduler & `LXSL`
├── test_soc_u7.py                      # Target parser style, zero-`targets`-import AST check, Wishbone SoC & bundler
├── test_mnist_demo.py                  # MNIST MLP & Conv+BN-fused CNN training + INT8 QDQ ONNX export
├── test_hw_features_and_gating.py      # `HWFeature` parser, manifest loading, sub-engine elaboration & `cfg_err` gates
├── test_core_subengines_rtl.py         # Migen RTL + backpressure + AXI-Stream monitor across all Phase 1–4 sub-engines
├── test_cmd_ring.py                    # 64B `CommandRing` ABI, 2-cycle inter-tile auto-dispatch, fault halt & cross-layer 0-ULP
├── test_p1_2_pipeline.py               # `Spatial2DUnit` Block-RAM line buffer, `PointwiseEngine` streaming & `REUSE_EPI` 0-ULP
├── test_p2_1_p3_1.py                   # `PAD64` `+64B` stride, `TILE_BLOCKED` 256B bursts, `OnChipArenaScratchpad`, `cd_npu` CDC & XADC
├── test_v4_*.py                        # v4 48b/64b `BASE_REG`, `CommandRing v2` CDC, Causal Softmax, Gather, Zynq AXI, PCIe & C99 driver suites
└── test_e2e_operator_matrix.py         # Canonical multi-scale × 6-distribution × fallback × `xsim` 0-ULP matrix
```

> **Note on `test/stage/`**: Historical one-off scripts (`test_phase1_* ~ test_phase4_*`) are archived locally in `test/stage/` (listed in `.gitignore` and untracked by Git) **without** an `__init__.py`, ensuring `python3 -m unittest discover -s test -v` never scans `test/stage/`.

> **Note on legacy LXSL firmware**: The standalone bare-metal `LXSL` UART scheduler firmware was moved out of `test/` to [`../firmware/legacy_lxsl/firmware/`](../firmware/legacy_lxsl/firmware/) and is accessed transitionally via the deprecated helper `litenpu.deploy.legacy_lxsl`. It is isolated from production packaging.

---

## 3. Tiered Verification Commands

Always activate your environment (`source env.sh` or standard `python3` + `LITEX_ENV_VIVADO`) and redirect temporary build/simulation outputs to `build/`:

```sh
source env.sh
```

### Tier A — Canonical Unit & Migen/`xsim` Regression Gate (No FPGA Board Needed)
```sh
# Run the full canonical test suite (ABI, Compiler, Core RTL, DMA, C99 Runtime, SoC, E2E Matrix)
python3 -m unittest discover -s test -v

# List all parameterized micro / medium / large `ModelSpec`s in the harness catalog
python3 test/verify_harness.py --list

# Fast software 3-tier sweep (`IR Reference == GoldenTileEmulator == Host C99 SW-HAL`) across all scales & 6 distributions
python3 test/verify_harness.py \
  --tiers ir,emulator,c_sw \
  --scales all \
  --distributions all \
  --work-dir build/harness_sw

# Phase 3A R1 / R2-SIM minimal vertical slice (v6 plan + mechanical mockplan host runtime, 0-ULP, no board)
python3 test/verify_harness.py \
  --tiers ir,emulator,mockplan \
  --models micro_gemm_odd_m1 \
  --distributions uniform,boundary \
  --work-dir build/refactor/P3A/mockplan_verify \
  --out-json build/refactor/P3A/mockplan_verify/report.json

# Phase 3A oracle independence + frozen golden corpus (read-only; explicit refreeze is a separate commit action)
python3 -m unittest test.test_oracle_independence test.test_golden_corpus -v

# Phase 3A plan budget (GEMM-only exact plans; non-GEMM proxies report phase3a_estimate=true)
python3 tools/plan_budget.py --models micro_gemm_odd_m1 \
  --out-json build/refactor/P3A/mockplan/plan_budget_micro.json
```

### Phase 3A `mockplan` tier & golden corpus notes
- Tiers registered in `test/harness/pipeline.py` are `ir`, `emulator`, `mockplan`, `c_sw`, `migen_sim`, `xsim`, `fpga`.
  `mockplan` builds a v6 package from the compiled model and executes it mechanically through
  `test/harness/mock_plan_runtime.py` (`MockPlanRuntime` / `run_mock_plan` / `execute_v6_package` /
  `run_mockplan_tier`), validating `hw_geometry`/`required_features`, template descriptors, and
  relocations, honoring static waits/waves (`force_serial=True` available), and replaying
  declarative `tile_loop` stages/lags. Its Phase 3A scope is R1 GEMM plans; requesting `mockplan`
  for an unsupported non-GEMM model raises a clear error (never a silent skip).
- R1 `TEMPLATES` are real 64-byte hardware `HWTileDesc` records (`<16I`, `addr_space_cfg` opcode
  `TILE` and per-slot `AddrSpaceID` bindings: input=INPUT(3), weights=WEIGHTS(1), epi=LUT(6),
  params=AUX_KV(5), arena=ARENA(2), output=OUTPUT(4)). Operand words `in_base`/`weight_base`/
  `epi_base`/`out_base` are zero placeholders patched by 32-bit `BASE_PLUS_OFFSET` relocations
  relative to per-slot base-window offsets (`bo_bases`, default 0; 32-bit overflow rejected).
  Optional `OP_SET_BASE` width-64 pseudo-descriptor templates are supported through the schema
  relocation path (`inspect_op_set_base_templates` helper); R1 execution does not need 64-bit
  pointer resolution. Tile order is frozen `mt * n_tiles + nt`; `m_valid`/`quant_cfg` and strides
  are validated against `GemmParams` and tensor descriptors.
- Frozen ABI v3 rejects active `tile_loop.pipe_depth > 0` with `LITENPU_ERR_UNSUPPORTED_OP`.
  `load_v6_package`/`MockPlanRuntime`/`run_mock_plan` default `allow_pipelined=False`; synthetic
  mock/schema-only pipeline tests may explicitly pass `allow_pipelined=True` (or
  `PLAN_CAP_PIPELINED_TILE_LOOP` capability bit). This is a deterministic **mock stage replay**
  and **mock wave replay**, not a hardware overlap or pipelining claim; metadata labels this
  explicitly and reports static `overlap_potential_ratio` (alias `overlap_ratio`).
- The frozen numpy-oracle corpus lives in `test/golden/` (`manifest.json` + tiny raw `.bin`
  inputs/outputs only, no ONNX/package blobs). Tests are strictly read-only; an intentional
  oracle/model update requires the separate explicit command
  `python3 test/golden/freeze_corpus.py --refreeze` in a dedicated commit.
- Phase 3A boundary lint rules live in `tools/check_layers.py`
  (`legacy_hardware_template_marker`, `phase3a_dynamic_hook_dispatch`,
  `layout_primitive_ownership`, `validator_layout_derivation`,
  `mock_hardware_overlap_claim`); the baseline JSON is unchanged and the linter reports
  `PASS findings=224 baselined=224 non_baselined=0`. The Phase 3A test files listed in
  Section 2 and `test/c_fixtures/plan_contract_probe.c` are present and independently
  verified (`V-STATIC-P3A` PASS zero defects; `V-SIM-P3A` PASS selected suite 161 tests
  OK / 0 skips; R1/R2-SIM fresh 0-ULP PASS, 2 samples/24 bytes, 0 skips;
  plan_bytes 5312, templates 3/192B, relocs 12, tiles 3, pipe_depth 0, mock-only labels;
  plan budget PASS; driver prod/mock builds and strict C99 compiles PASS; reports
  `build/refactor/verify/P3A/static/report_r3.md` and `build/refactor/verify/P3A/sim/report_r2.md`)
  and are included in the Phase 3A commit.

### Tier B — Vivado `xsim` Cycle-Accurate RTL Simulation (`TileEngine` + `TensorDMA` + LFSR DRAM Stalls)
```sh
# Verify odd-boundary & mixed-precision models end-to-end on Vivado xsim RTL (0-ULP vs IR/Emulator/C)
python3 test/verify_harness.py \
  --tiers ir,emulator,c_sw,xsim \
  --features FULL \
  --scales micro,medium,large \
  --distributions uniform,boundary,checkerboard \
  --work-dir build/harness_xsim \
  --out-json build/harness_xsim/report.json
```

### Tier C — Physical FPGA Verification

Use artifacts for a LiteNPU target that supports UART serial boot and the `LXSL` scheduler. `--hw-dir` is the hardware artifact directory produced by `deploy/build_hw.py` (for example `build/hw_bundle`, see [`../targets/README.md`](../targets/README.md)). Set `UART_PORT` and `UART_BAUD` for the target. This example uses `--load` with `openFPGALoader`, which requires a bundle that actually contains `fpga.bit`; `--cable` optionally overrides the programmer (default: `jtag_cable` from the target's `hw_manifest.json` / `csr.csv`); omit `--load` if you have already programmed the FPGA.

> Run verification serially when sharing the same programmer and UART. `--load` programs volatile SRAM.
> Note: When the SoC build under `--hw-dir` (or its `soc/` subdirectory) contains `software/include/generated/csr.h` and `software/` or legacy `firmware/legacy_lxsl/firmware/` sources are newer than `litenpu_scheduler_fw.bin`, the harness automatically compiles a fresh (deprecated LXSL) scheduler firmware out-of-tree into `--work-dir/rebuilt_fw/` without mutating `--hw-dir`, and passively drains `[SCHED] stage=IDLE` before polling `LXSL`.

```sh
# Batch-compile, upload via SFL, execute on physical FPGA silicon, and assert 0-ULP vs Emulator/IR/C
python3 test/verify_harness.py \
  --tiers ir,emulator,c_sw,fpga \
  --hw-dir build/hw_bundle \
  --load \
  --port "${UART_PORT:?Set UART_PORT to your serial device path}" --baud "${UART_BAUD:-115200}" \
  --scales micro,medium,large \
  --distributions uniform,boundary,sparse,sinusoidal_ramp \
  --work-dir build/harness/fpga \
  --out-json build/harness/fpga/fpga_report.json
```

---

## 4. Guide for Phase `Stage B` Verification Subagents

Every Phase's independent **Stage B Verification Subagent** should reuse and extend `test.harness` rather than writing ad-hoc C ctypes bridges, `xsim` testbenches, or UART loaders from scratch.

### 4.1 Calling Parameterized Network Builders & Custom Dimensions in Python
`test/harness/models.py` exposes fluent ONNX QDQ/W4A8 builders (`OnnxQDQGraphBuilder`) and parametric architecture factories covering arbitrary dimensions (`M=1, 7, 29`, `C=3, 24, 40`, `S=50, 197`, `K=1024`, wide spatial `H/W`, multi-block depth):

```python
from pathlib import Path
from litenpu.common import DType, HWFeature, HardwareConfig
from litenpu.compiler import compile_onnx_to_package
from test.harness import (
    CANONICAL_DISTRIBUTIONS,
    VerificationPipeline,
    build_parametric_gemm_onnx,
    build_parametric_resnet_onnx,
    build_parametric_transformer_onnx,
    build_parametric_vit_onnx,
    generate_input_suite,
    inject_external_samples,
    load_mnist_samples,
)

work_dir = Path("build/harness/stage_b_verify")
pipe     = VerificationPipeline(work_dir=work_dir)

# Example 1: Custom odd-boundary / large-K W4A8 model verified across IR, Emulator, C99, and Vivado xsim
onnx_proto = build_parametric_gemm_onnx(
    m_rows=29, k_cols=1024, n_cols=40, hidden_dim=128,
    w_bits=4, group_size=64, is_uint_w=True, asym_w_zp=True, seed=99,
)
hw_cfg   = HardwareConfig(features=HWFeature.FULL)
compiled = compile_onnx_to_package(onnx_proto, hw_config=hw_cfg)

samples = generate_input_suite(
    shape         = tuple(compiled.graph_ir.input_nchw_shape),
    in_scale      = compiled.graph_ir.input_scale,
    in_zp         = compiled.graph_ir.input_zp,
    in_dtype      = compiled.graph_ir.input_dtype,
    distributions = CANONICAL_DISTRIBUTIONS,  # uniform, gaussian, boundary, sparse, checkerboard, sinusoidal_ramp
    mnist_samples = 2,                        # also injects 2 real MNIST stroke patterns adapted to input shape
)

records, fb_cnt, caps_cnt = pipe.verify_compiled_model(
    name                  = "custom_m29_k1024_w4",
    compiled              = compiled,
    hw_cfg                = hw_cfg,
    samples               = samples,
    tiers                 = ("ir", "emulator", "c_sw", "xsim"),
    max_k_chunk           = 64,
    incompatible_features = (HWFeature.CNN, HWFeature.VIT, HWFeature.CORE_BASE),
)
```

### 4.2 Injecting External Real-Sample Tensors (`.npy` / `.npz` / NumPy Arrays)
- **CLI**: Pass `--external-input "${SAMPLES_NPZ:?Set SAMPLES_NPZ to your .npz sample file, for example build/samples.npz}"` (or a `.npy` / `.bin` path) to `python3 test/verify_harness.py`.
- **Python**: Call `inject_external_samples(array_or_path, target_shape, in_scale, in_zp, in_dtype, allow_adapt=True)` or `load_mnist_samples(...)` and pass the returned `list[InputSample]` to `pipe.verify_compiled_model(...)` or `pipe.verify_model_specs(..., external_samples=...)`. Both float32 tensors and pre-quantized `int8`/`uint8` hardware-layout overrides (`q_override`) maintain exact 0-ULP alignment with `evaluate_graph_ir`.

### 4.3 Adding New Phase-Specific `ModelSpec`s or Hardware Config Parameters
When verifying a new v3 capability (e.g. `P0-2` synchronous BRAM latency, `P0-3` hardware Command Ring, `P1-2` `Spatial2DUnit` line buffer, `P2-1` on-chip Arena scratchpad, or `P3-1` `cd_npu`):
1. Construct a `ModelSpec(...)` (or call `select_model_specs(...)` on the existing catalog) and pass a customized `hw_config_override=HardwareConfig(...)` or `--hw-dir build/...` into `pipe.verify_model_specs(...)`.
2. Fan out stateless software / `xsim` checks across parallel subagents if needed (giving each subagent its own isolated `--work-dir` under `build/`), then run the physical `--tiers ...,fpga --load` pass **strictly serially** in a single process.
