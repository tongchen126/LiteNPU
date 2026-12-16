# `LiteNPU` Verification Suite & Reusable Harness (`test/`)

This directory contains the automated unit test suites, ABI/RTL contract checks, and the **reusable parameterized multi-tier 0-ULP verification harness (`test/harness/`)**.

> **Phase 3B clean-build status:** Phase 3A contracts are committed at `1cbdef5`; Phase 3B cleanup is complete and independently verified (`V-STATIC-P3B` PASS zero remaining defects, `V-SIM-P3B` PASS; reports `build/refactor/verify/P3B/static/report_r2.md`, `build/refactor/verify/P3B/sim/report_r2.md`, and prior full PASS `build/refactor/verify/P3B/sim/report.md`; delta 69 tests 0 failures/errors/skips; prior full suite 27 modules/237 tests 0 skips), and is ready for the Phase 3B commit (no commit hash claimed). The harness supports exactly three canonical tiers: **`ir`**, **`emulator`**, and **`mockplan`**. The former hardware/software harness tiers were removed. Clean-build bitstreams and `.pkg.bin` packages have no compatibility with pre-3B artifacts. Production device URIs are canonical (`npu://`, `baremetal://`, test-only opt-in `mock://`), and the production PCIe boot ROM source remains under `software/pcie_boot_rom/` (alongside retained `software/include/litenpu_abi.h` / `litenpu_hal.h`; `litenpu.software` exposes only `get_include_dir()` / `get_boot_rom_dir()`).

> **Harness tier guardrails:**
> - `--tiers all` is rejected with a clear error; pass explicit canonical tiers such as `--tiers ir,emulator` or `--tiers ir,emulator,mockplan`.
> - At least two tiers are required for 0-ULP comparison.
> - The registered `mockplan` tier is the Phase 3A mechanical v6 ExecutionPlan mock/host runtime (`test/harness/mock_plan_runtime.py`). It is not a host C backend and its current scope is Phase 3A R1 GEMM plans; requesting `mockplan` for an unsupported non-GEMM model raises a clear error rather than silently skipping.

---

## 1. Responsibility Boundary: `test/` vs `bench/`

| Dimension | `test/` (This Directory) | `bench/` (`litenpu.bench`) |
|-----------|--------------------------|----------------------------|
| **Primary Goal** | **Correctness gate**: unit contracts, ABI/CSR invariants, feature gating, CPU fallbacks, and strict **0-ULP byte-for-byte parity** across canonical host tiers (`ir`, `emulator`, `mockplan`). | **Performance & accuracy evaluation**: `emulator` accuracy/latency evaluation, analytical Roofline modeling, `HWFeature` ablations, real-dataset task accuracy, and production deployment-bundle preflight/telemetry. |
| **Workloads** | Fast synthetic edge-case micro/medium/large QDQ/QAT/W4A8 graphs (aligned + odd boundaries `M=1,7,29`, `C=3,24,40`, `S=50,197`, odd `H/W`) + compact MNIST real digits. | Standardized operator microbenchmarks, `K`-sweep curves, and multi-level real-world model/dataset suites. |
| **Execution Cadence** | Every code change & every Phase **Stage A / Stage B** gate (`unittest discover` + `test/verify_harness.py`). | Architectural bottleneck analysis, pre/post-optimization speedup measurement, and release reporting. |
| **Board Coupling** | **Zero `targets/` imports**; hardware artifacts (when supplied) are consumed as data (`csr.csv` / `hw_manifest.json`) and production preflight uses `bench/run_hw_test.py`. | **Zero `targets/` imports**; consumes `--hw-dir` or `--bundle` (`bundle_manifest.json`). |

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
│   ├── backends.py                     # Host helpers: IR/emulator references, ABI/CSR packing, Migen RTL harness helpers
│   ├── mock_plan_runtime.py            # Phase 3A mechanical v6 plan runtime (`mockplan` tier, reloc/tile-loop helpers)
│   ├── pipeline.py                     # Canonical-tier 0-ULP comparator (`TierMismatchError`), fallback & caps verifier
│   └── cli.py                          # CLI parser & batch runner (`python3 -m test.harness.cli ...`)
├── golden/                             # Frozen numpy-oracle golden corpus (manifest + tiny .bin inputs/outputs + explicit refreeze script)
├── model_matrix/                       # Model matrix support artifacts (validator/generator helpers)
├── c_fixtures/                         # Compile-time C11 `sizeof`/`offsetof` ABI checks, mock LiteX CSR headers & Phase 3A probes
├── pkg_compiler/                       # Thin compatibility re-export shim of `litenpu.compiler` for v4 package test harnesses
├── stage/                              # Local untracked archive of historical one-off scripts (NO `__init__.py`)
├── test_architecture_boundaries.py     # Architecture boundary guard tests backed by `tools/check_layers.py`
├── test_phase1_guardrails.py           # Boundary/removal guard tests for the cleaned tree
├── test_oracle_independence.py         # Phase 3A oracle independence guard (emulator/golden must not reuse runtime layout primitives/emitter)
├── test_golden_corpus.py               # Phase 3A frozen golden corpus read-only checks
├── test_reloc_contract.py              # Phase 3A real 64B `HWTileDesc` template/reloc contract & negative tests
├── test_plan_cardinality.py            # Phase 3A single-plan cardinality/`PLAN_DIRECTORY`/clean-reject tests
├── test_hw_geometry_fingerprint.py     # Phase 3A `hw_geometry` fingerprint field/reject tests
├── test_layout_algebra.py              # Phase 3A Python/C/emulator layout algebra parity/property tests
├── test_step_kind_coverage.py          # Phase 3A closed step-kind coverage matrix tests
├── test_plan_schedule.py               # Phase 3A static waits/access conflict closure/schedule tests (not hardware overlap evidence)
├── test_tile_pipeline.py               # Phase 3A tile-loop schema/conflict/copy + ABI v3 `pipe_depth>0` reject tests
├── test_p3a_boundary_rules.py          # Phase 3A/3B boundary lint rule tests backed by `tools/check_layers.py`
├── test_harness_migen_guard.py         # Canonical-tier policy tests (`ir`, `emulator`, `mockplan`)
├── test_common_abi.py                  # DTypes, 64B `PackageHeader`/`LayerDesc` round-trip, C ABI & requant
├── test_abi_compat.py                  # Phase 2/3B ABI/header/capability/packaging contract tests
├── test_capability_matrix.py           # Phase 2/3B capability/geometry/diagnostics contract matrix tests
├── test_compiler_u1_u3.py              # Compiler U1 (ONNX IR vs ORT), U2 (packing, arena, CRC32, CLI), U3 (Emulator)
├── test_core_u4.py                     # `SIMDPEArray`, `RequantEpilogue`, `TileEngine` GEMM/Ping-Pong & Migen RTL checks
├── test_core_subengines_rtl.py         # Migen RTL + backpressure + AXI-Stream monitor across sub-engines
├── test_cmd_ring.py                    # 64B `CommandRing` ABI, 2-cycle inter-tile auto-dispatch, fault halt & cross-layer 0-ULP
├── test_dma_u5.py                      # `TensorDMA` (`LiteDRAMNativePort` 64/128b & Wishbone 32/64b) + alignment guards
├── test_hw_features_and_gating.py      # `HWFeature` parser, manifest loading, sub-engine elaboration & `cfg_err` gates
├── test_p1_2_pipeline.py               # `Spatial2DUnit` Block-RAM line buffer, `PointwiseEngine` streaming & `REUSE_EPI` 0-ULP
├── test_p2_1_p3_1.py                   # `PAD64` `+64B` stride, `TILE_BLOCKED` 256B bursts, `OnChipArenaScratchpad`, `cd_npu` CDC & XADC
├── test_soc_u7.py                      # Target parser style, zero-`targets`-import AST check, Wishbone SoC & deployment pipeline
├── test_targets_contract.py            # Board-target contract check across `targets/*.py`
├── test_targets_rk_xcku5p.py           # AliExpress RK-XCKU5P target elaboration checks
├── test_deploy_scripts.py              # Offline safety checks for `deploy/pcie_reload.sh` and `demo/pcie_linux/build.sh`
├── test_mnist_demo.py                  # MNIST MLP & Conv+BN-fused CNN training + INT8 QDQ ONNX export
├── test_multi_output_e2e.py            # Multi-output & edge-case E2E verification suite (no slow `migen.sim`)
├── test_e2e_operator_matrix.py         # Canonical multi-scale × 6-distribution × fallback 0-ULP matrix (`ir`/`emulator`)
├── test_perf_structures.py             # Fast structural performance/architecture baseline invariants
├── test_runtime_u6.py                  # Shared package-assembly helper used by unit tests
├── test_v4_*.py                        # v4 driver, runner, Linux, kernel UAPI, RTL/compiler, demo & bundle suites
└── test_ort_partitioner_capture.py     # ORT partitioner scope capture & plugin unload-order regression tests
```

> **Note on `test/stage/`**: Historical one-off scripts are archived locally in `test/stage/` (listed in `.gitignore` and untracked by Git) **without** an `__init__.py`, ensuring `python3 -m unittest discover -s test -v` never scans `test/stage/`.

---

## 3. Canonical Verification Commands

Always activate your environment (`source env.sh` or standard `python3` + `LITEX_ENV_VIVADO`) and redirect temporary build outputs to `build/`:

```sh
source env.sh
```

### Unit & Contract Regression Gate (No FPGA Board Needed)

```sh
# Run the full canonical unit test suite (ABI, Compiler, Core RTL, DMA, Runtime, SoC, v4 & E2E Matrix)
# Current Phase 3B clean-build tree: 50 `test/test_*.py` files = 49 canonical unittest suites +
# helper-only `test_runtime_u6.py`; discover collects 372 tests including `test/model_matrix/test_model_matrix.py`.
python3 -m unittest discover -s test -v

# List all parameterized micro / medium / large `ModelSpec`s in the harness catalog
python3 test/verify_harness.py --list

# Broad host 2-tier sweep (`IR Reference == GoldenTileEmulator`) across all scales & 6 distributions
python3 test/verify_harness.py \
  --tiers ir,emulator \
  --scales all \
  --distributions all \
  --work-dir build/harness_sw

# Canonical 3-tier Phase 3A R1 minimal vertical slice (v6 plan + mechanical mockplan host runtime, 0-ULP)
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

### Canonical Tiers & `mockplan` Notes

- Tiers registered in `test/harness/pipeline.py` are exactly `ir`, `emulator`, `mockplan`.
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
- Boundary lint rules live in `tools/check_layers.py`
  (`legacy_hardware_template_marker`, `phase3a_dynamic_hook_dispatch`,
  `layout_primitive_ownership`, `validator_layout_derivation`,
  `mock_hardware_overlap_claim`, plus Phase 3B removal/URI rules); the baseline JSON tracks
  existing exceptions and new non-baselined findings must remain zero.

### Hardware Artifact & Bundle Preflight

Physical hardware verification uses the production deploy/bench pipeline rather than harness
hardware tiers:

```sh
python3 deploy/build_hw.py --target "${TARGET:?Set TARGET to your board target script}" \
  --features CNN --output-dir build/hw/my_board

python3 deploy/bundle.py --hw-dir build/hw/my_board --output-dir build/bundles/my_board \
  --model build/models/model.pkg.bin

python3 bench/run_hw_test.py --bundle build/bundles/my_board \
  --uri npu:// --out-json build/bench/my_board_report.json
```

`bench/run_hw_test.py` validates `bundle_manifest.json` artifacts (bitstream, optional BIOS/production
boot ROM, `csr.csv`, models, payload), checks hardware capability metadata, reconstructs expected
outputs with `GoldenTileEmulator`, and records preflight/cycle/GOPS telemetry. Add `--load` to
program `fpga.bit` into volatile SRAM first. Only canonical URIs are accepted (`npu://` on Linux,
`baremetal://` on bare-metal; test-only `mock://` requires `--allow-mock`). Clean-build Phase 3B
has no compatibility with pre-3B bitstreams or `.pkg.bin` packages; retained production boot ROM
assets live in `software/pcie_boot_rom/`.

---

## 4. Guide for Phase `Stage B` Verification Subagents

Every Phase's independent **Stage B Verification Subagent** should reuse and extend `test.harness` rather than writing ad-hoc C ctypes bridges, RTL testbenches, or loaders from scratch.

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

# Example 1: Custom odd-boundary / large-K W4A8 model verified across IR & Golden emulator
# (add "mockplan" only for Phase 3A R1 GEMM plan replay)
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
    tiers                 = ("ir", "emulator"),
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
2. Fan out stateless host checks across parallel subagents if needed (giving each subagent its own isolated `--work-dir` under `build/`), then run physical hardware verification serially through the production `deploy/` + `bench/run_hw_test.py` flow when sharing a programmer or UART.
