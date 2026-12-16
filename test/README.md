# `LiteNPU` Verification Suite & Reusable Harness (`test/`)

This directory contains the automated unit test suites, ABI/RTL contract checks, and the **reusable parameterized multi-tier 0-ULP verification harness (`test/harness/`)**.

> **Phase 4 implementation status (working tree; independently verified PASS; ready for the Phase 4 commit — no commit hash claimed):** Phase 0/1/2/3A/3B are committed (`899b0ec`/`126679b`/`1b68961`/`1cbdef5`/`3696a2a`). Phase 4 v6-only compiler/loader implementation is complete and independently verified: `V-STATIC-P4` PASS zero remaining defects (`build/refactor/verify/P4/static/report_r2.md`, original `report.md`; static gates `git diff --check`, `gen_contracts --check`, `check_layers` 138/138/0, strict C99/key py_compile, no RTL/target changes all PASS) and `V-SIM-P4` PASS (`build/refactor/verify/P4/sim/report_r2.md` and `report_r3.md`, original `report.md`; final emulator-flags delta fresh 19/19 tests 0 skips, manifest SHA matches emulator, frozen `.bin` unchanged; prior fresh reused per policy: core gate 238 pass + one documented opt-in `LITENPU_MATRIX_SIM` skip, R1/R2-SIM 3-tier 0-ULP 2 samples/24B, required-5/full-41 matrix 3-tier 0-ULP 41/41, C mock CommandRing 0-ULP, plan budget, build matrix; no board tests/no large `migen.sim`). 63 root `test/test_*.py` files; full 41/41 3-tier sweep passes, required-5/W4 proxies pass, one documented opt-in skip. The harness supports exactly three canonical tiers: **`ir`**, **`emulator`**, and **`mockplan`** (all v6 package/plan paths). Package ABI is v6-only: v4/v5/unknown package versions are deterministically rejected with `LITENPU_ERR_BAD_ABI` before payload parsing; clean-build bitstreams and `.pkg.bin` packages have no compatibility with pre-3B artifacts. Production device URIs are canonical (`npu://`, `baremetal://`, test-only opt-in `mock://`), and the production PCIe boot ROM source remains under `software/pcie_boot_rom/` (alongside retained `software/include/litenpu_abi.h` / `litenpu_hal.h`; `litenpu.software` exposes only `get_include_dir()` / `get_boot_rom_dir()`).
>
> **Phase 4 runtime boundary:** The C runtime loads/inspects v6 models and validates v6 IO metadata, capabilities/geometry, and memory admission through the zero-allocation loader/binder. Production execution APIs (`litenpu_session_run*`, `litenpu_runner_run*`, `litenpu_delegate_execute`, adapter execution) deterministically return `-9 LITENPU_ERR_UNSUPPORTED_OP` pending Phase 5; runtime tests assert this clean deferral. `test_plan_executor_serial.py` covers only the Phase 4 minimal loader + real-HWTileDesc C mock backend/default CommandRing 0-ULP proof; the full production serial executor/context/scheduler is Phase 5.

> **Harness tier guardrails:**
> - `--tiers all` is rejected with a clear error; pass explicit canonical tiers such as `--tiers ir,emulator` or `--tiers ir,emulator,mockplan`.
> - At least two tiers are required for 0-ULP comparison.
> - The registered `mockplan` tier is the v6 ExecutionPlan mechanical mock/host runtime (`test/harness/mock_plan_runtime.py`). It is not a host C backend; it implements full CPU/layout opcode coverage including `CONV_TRANSPOSE2D`, `RESIZE_BILINEAR`, `GROUPNORM`, `WHERE_SELECT`, `PRELU`, and standalone `QUANTIZE_INPUT`/`DEQUANTIZE_OUTPUT`; truly unknown/unsupported opcodes fail loudly rather than silently skipping.
>
> **Test economy & test-agent discipline (user directive, all future phases):**
> - Do not rerun a test whose covered files/targets have not changed since its last green run; reuse the existing log/evidence with covered-file hashes or diff scope.
> - Implementation/migration agents run only the minimal affected tests for files they changed (once). Do not dispatch redundant standalone test-only agents; migrate test files inside bounded implementation/migration work packages.
> - Full/matrix verification runs once at phase end via independent `V-STATIC-Pn`/`V-SIM-Pn`. `V-SIM` starts from the evidence registry (test target → last green log + covered files/hash), reusing green evidence for unchanged paths (label reused-with-hash) and fresh-running only tests affected by files changed since their last run plus mandatory phase hard gates not yet fresh on the final tree.
> - Defect fixes use targeted delta re-verification only; reports distinguish fresh vs reused-with-hash vs skipped (with reason). No slow large-graph multi-sample `migen.sim`; no board tests before Phase 8 `V-HW-FINAL`.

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
│   ├── backends.py                     # Host helpers: IR/emulator references, 64B v6 `V6IoRecord` ctypes, Migen RTL harness helpers
│   ├── mock_plan_runtime.py            # v6 ExecutionPlan mechanical mock/host runtime (`mockplan` tier: LCP2/OpRecord/IO, templates/relocs/tile-loop, full CPU/layout opcode coverage; unknown opcodes fail loudly)
│   ├── pipeline.py                     # Canonical-tier 0-ULP comparator (`TierMismatchError`), fallback & caps verifier
│   └── cli.py                          # CLI parser & batch runner (`python3 -m test.harness.cli ...`)
├── golden/                             # Frozen v6 numpy-oracle golden corpus (manifest + tiny .bin inputs/outputs + explicit refreeze script)
├── model_matrix/                       # v6 model matrix support artifacts (catalog, builders, verifier/runner/tests)
├── c_fixtures/                         # C11 `sizeof`/`offsetof` ABI checks, mock LiteX CSR headers, Phase 3A plan probe & Phase 4 `v6_loader_probe.c`/`v6_mock_ring_probe.c`
├── profiling/                          # Static structural/catalog/adapter/bare-metal profiling helpers
├── stage/                              # Local untracked archive of historical one-off scripts (NO `__init__.py`)
├── test_architecture_boundaries.py     # Architecture boundary guard tests backed by `tools/check_layers.py`
├── test_phase1_guardrails.py           # Boundary/removal guard tests for the cleaned tree
├── test_oracle_independence.py         # Clean-room v6 oracle/golden import-independence guard
├── test_golden_corpus.py               # v6 frozen golden corpus read-only checks & manifest provenance
├── test_reloc_contract.py              # Real 64B `HWTileDesc` template/reloc contract & negative tests
├── test_plan_cardinality.py            # Single-plan cardinality/`PLAN_DIRECTORY`/clean-reject tests
├── test_hw_geometry_fingerprint.py     # `hw_geometry` fingerprint field/reject tests
├── test_layout_algebra.py              # Python/C/emulator layout algebra parity/property tests
├── test_step_kind_coverage.py          # Closed step-kind coverage on real emitted v6 plans + enum/accept/reject tests
├── test_plan_schedule.py               # Static waits/access conflict closure/schedule tests (not hardware overlap evidence)
├── test_tile_pipeline.py               # Tile-loop schema/conflict/copy + ABI v3 `pipe_depth>0` reject tests
├── test_p3a_boundary_rules.py          # Phase 3A/3B/4 boundary lint rule tests backed by `tools/check_layers.py`
├── test_harness_migen_guard.py         # Canonical-tier policy tests (`ir`, `emulator`, `mockplan`)
├── test_common_abi.py                  # DTypes, v6 `PkgV6Header`/`V6IoRecord` metadata, C ABI & requant
├── test_abi_compat.py                  # v6-only ABI/header/capability/packaging contract & clean-reject tests
├── test_capability_matrix.py           # Geometry/capabilities/diagnostics/spec contract matrix tests
├── test_pass_pipeline.py               # Explicit pass pipeline/context/diagnostics, metadata constraints, MF-02/07/11
├── test_layout_normalize_full.py       # Full v6 layout normalization + LCP2/OpRecord/V6IoRecord payloads
├── test_plan_emitter_full.py           # Full v6 plan emission: real 64B templates, width32/64 relocs, waits/stats
├── test_plan_buffer_bounds.py          # Compact-output/arena buffer bounds & MF-08 padded output contract
├── test_w4_layout_fix.py               # W4 GROUP_SYM/per-channel canonical quant + payload routing
├── test_plan_loader.py                 # C v6 loader/view/admission/binding/reloc probe contract tests
├── test_schema_loader_parity.py        # Python schema vs C loader/validator parity + real-model C probe
├── test_plan_executor_serial.py        # Phase 4 minimal loader + real-HWTileDesc C mock CommandRing 0-ULP (Phase 5 extends with full serial executor/context/scheduler)
├── test_compiler_diagnostics.py        # Diagnostics schema v1, padded-op stats, constraints, capability helpers
├── test_strict_hw_cli.py               # Compiler CLI `--strict-hw` and deterministic diagnostics JSON behavior
├── test_emulator_v6.py                 # Clean-room v6 oracle parse/execution/export/API tests
├── test_v6_only_package.py             # v6-only packer/parser/C header/metadata/CLI tests
├── test_v6_clean_reject_e2e.py         # v6 accept + v4/v5/unknown/corrupt/geometry clean-reject E2E
├── test_harness_v6.py                  # v6 harness/mockplan tests (required proxies, compact/W4, legacy reject)
├── test_compiler_u1_u3.py              # Compiler U1 (ONNX IR vs ORT), U2 (v6 package/arena/CLI), U3 (v6 oracle)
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
├── test_multi_output_e2e.py            # Multi-output & edge-case E2E verification suite (v6 package/IO/clean-reject; no slow `migen.sim`)
├── test_e2e_operator_matrix.py         # Canonical multi-scale × 6-distribution × fallback 0-ULP matrix (`ir`/`emulator`)
├── test_perf_structures.py             # Fast structural performance/architecture baseline invariants
├── test_v4_*.py                        # v6-migrated former v4 suites: driver, runner, Linux, kernel UAPI, RTL/compiler extension, demo & bundle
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
# Run the full canonical unit test suite (v6 ABI/compiler/oracle/loader/harness, Core RTL, DMA, Runtime, SoC & E2E Matrix)
# Current Phase 4 working tree: 63 `test/test_*.py` files, all canonical unittest suites
# (helper-only `test_runtime_u6.py` and `test/pkg_compiler/` were removed); discover collects these
# plus `test/model_matrix/test_model_matrix.py`. No fresh PASS/test count is claimed by this README.
python3 -m unittest discover -s test -v

# List all parameterized micro / medium / large `ModelSpec`s in the harness catalog
python3 test/verify_harness.py --list

# Broad host 2-tier sweep (`IR Reference == GoldenTileEmulator`) across all scales & 6 distributions
python3 test/verify_harness.py \
  --tiers ir,emulator \
  --scales all \
  --distributions all \
  --work-dir build/harness_sw

# Canonical 3-tier v6 verification (v6 package + mechanical mockplan host runtime, 0-ULP)
python3 test/verify_harness.py \
  --tiers ir,emulator,mockplan \
  --models micro_gemm_odd_m1 \
  --distributions uniform,boundary \
  --work-dir build/harness_mockplan \
  --out-json build/harness_mockplan/report.json

# Required model-matrix proxies on all 3 canonical v6 tiers (uniform,boundary)
python3 test/verify_harness.py \
  --tiers ir,emulator,mockplan \
  --models resnet18,mobilenetv3_small,bert_base,vit_b16,yolov8n_w4 \
  --distributions uniform,boundary \
  --work-dir build/harness_v6_models

# v6 oracle independence + frozen golden corpus (read-only; explicit refreeze is a separate commit action)
python3 -m unittest test.test_oracle_independence test.test_golden_corpus -v

# v6 plan budget (all requested models compiled to exact v6 plans; no estimate-only fallback)
python3 tools/plan_budget.py --models micro_gemm_odd_m1 \
  --out-json build/refactor/P4/BENCH/plan_budget.json
```

### Canonical Tiers & `mockplan` Notes

- Tiers registered in `test/harness/pipeline.py` are exactly `ir`, `emulator`, `mockplan`.
  `mockplan` compiles a v6 package and executes it mechanically through
  `test/harness/mock_plan_runtime.py` (`MockPlanRuntime` / `run_mock_plan` / `execute_v6_package` /
  `run_mockplan_tier`): validates PKG_V6/LCP2 `CONSTANTS` (128B `LOP1` `OpRecord`, 64B
  `V6IoRecord`), `hw_geometry`/`required_features`, canonical tensor/quant descriptors, closed
  step kinds/engines/payloads, template/reloc rules, honors static waits/waves
  (`force_serial=True` available), and replays declarative `tile_loop` stages/lags. It is not a
  host C backend; it implements full CPU/layout opcode coverage including `CONV_TRANSPOSE2D`,
  `RESIZE_BILINEAR`, `GROUPNORM`, `WHERE_SELECT`, `PRELU`, and standalone
  `QUANTIZE_INPUT`/`DEQUANTIZE_OUTPUT`; truly unknown/unsupported opcodes fail loudly with
  `MockPlanUnsupportedError` (never a silent skip).
- Phase 4 coverage status: required proxies (`resnet18`, `mobilenetv3_small`, `bert_base`,
  `vit_b16`, `yolov8n_w4`), W4 proxies (`vit_w4`, `resnet18_w4`, `smollm2_w4`, `yolov8n_w4`),
  and `micro_gemm_odd_m1` R1/R2-SIM pass all three tiers 0-ULP in evidence under
  `build/refactor/P4/WP5C/` and `build/refactor/P4/TESTC/matrix/`. **Full 41-row catalog 3-tier
  sweep passes 41/41 (failed_models=0, checked_bytes=37404, 0-ULP)** in
  `build/refactor/P4/WP5C/full/report.json`. Independent Phase 4 verification PASSED:
  `V-STATIC-P4` zero remaining defects (`build/refactor/verify/P4/static/report_r2.md`, original
  `report.md`) and `V-SIM-P4` PASS (`build/refactor/verify/P4/sim/report_r2.md` and `report_r3.md`,
  original `report.md`; final delta 19/19 tests 0 skips, manifest SHA matches emulator, frozen
  `.bin` unchanged); ready for the Phase 4 commit (no commit hash claimed). One existing documented
  opt-in `LITENPU_MATRIX_SIM` skip remains for the slow full-sweep unittest. No silent fallback is claimed.
- `TEMPLATES` are real 64-byte hardware `HWTileDesc` records (`<16I`, `addr_space_cfg` opcode
  `TILE`/`OP_SET_BASE`/`OP_NOP_FENCE` and per-slot `AddrSpaceID` bindings: input=INPUT(3),
  weights=WEIGHTS(1), epi=LUT(6), params=AUX_KV(5), arena=ARENA(2), output=OUTPUT(4)). Operand
  words `in_base`/`weight_base`/`epi_base`/`out_base` (and `in2_base`/`in2_stride`) are zero
  placeholders patched by 32-bit `BASE_PLUS_OFFSET` relocations relative to per-slot base-window
  offsets (`bo_bases`, default 0; 32-bit overflow rejected). Optional `OP_SET_BASE` width-64
  pseudo-descriptor templates are supported and ordered before dependent tiles; the C loader and
  mock CommandRing probe cover both width32 and width64 binding/apply. Tile order is frozen
  `mt * n_tiles + nt`; `m_valid`/`quant_cfg` and strides are validated against plan
  descriptors/GemmParams.
- Frozen ABI v3 rejects active `tile_loop.pipe_depth > 0` with `LITENPU_ERR_UNSUPPORTED_OP`.
  `load_v6_package`/`MockPlanRuntime`/`run_mock_plan` default `allow_pipelined=False`; synthetic
  mock/schema-only pipeline tests may explicitly pass `allow_pipelined=True` (or
  `PLAN_CAP_PIPELINED_TILE_LOOP` capability bit). This is a deterministic **mock stage replay**
  and **mock wave replay**, not a hardware overlap or pipelining claim; metadata labels this
  explicitly (`mock_only=True`, `hardware_overlap_measured=False`) and reports static
  `overlap_potential_ratio` (alias `overlap_ratio`).
- The frozen numpy-oracle corpus lives in `test/golden/` (`manifest.json` + tiny raw `.bin`
  inputs/outputs only, no ONNX/package blobs). Tests are strictly read-only; an intentional
  oracle/model update requires the separate explicit command
  `python3 test/golden/freeze_corpus.py --refreeze` in a dedicated commit. Phase 4 explicitly
  re-froze provenance (`package_abi_version=6`, new oracle source SHA); frozen `.bin` bytes are
  unchanged.
- Boundary lint rules live in `tools/check_layers.py`
  (`legacy_hardware_template_marker`, `phase3a_dynamic_hook_dispatch`,
  `layout_primitive_ownership`, `validator_layout_derivation`,
  `mock_hardware_overlap_claim`, `loader_layout_derivation`, `oracle_independence_import`,
  `legacy_pkg_abi_version_min`, `legacy_v5_package_surface`, plus Phase 3B removal/URI rules);
  the baseline JSON tracks existing exceptions and new non-baselined findings must remain zero.
  Removed v5 paths are guarded against reintroduction (`test/pkg_compiler/`,
  `test/test_runtime_u6.py`, `test/c_fixtures/pkg_header_check.c`).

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
`baremetal://` on bare-metal; test-only `mock://` requires `--allow-mock`). Clean-build Phase 4
accepts only v6 packages (v4/v5/unknown rejected `LITENPU_ERR_BAD_ABI`) and has no compatibility
with pre-3B bitstreams or `.pkg.bin` packages; retained production boot ROM assets live in
`software/pcie_boot_rom/`.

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
# (add "mockplan" for the v6 mechanical mock/host ExecutionPlan tier; full CPU/layout opcode coverage; unknown opcodes fail loudly)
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
