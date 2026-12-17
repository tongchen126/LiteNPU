# `LiteNPU` Verification Suite & Reusable Harness (`test/`)

This directory contains the automated unit test suites, ABI/RTL contract checks, and the **reusable parameterized multi-tier 0-ULP verification harness (`test/harness/`)**.

> **Phase 6 working-tree status (implementation, tests, and docs complete and independently verified PASS in the uncommitted working tree atop Phase 5 commit `0e4b5da` — `V-STATIC-P6` `build/refactor/verify/P6/static/report.md`, `V-SIM-P6` `build/refactor/verify/P6/sim/report.md`; ready for the Phase 6 commit — commit hash not claimed):** Phase 0/1/2/3A/3B are committed (`899b0ec`/`126679b`/`1b68961`/`1cbdef5`/`3696a2a`); Phase 4 (`b8789ee`) and Phase 5 (`0e4b5da`) are committed and were independently verified PASS at their phase exits (historical reports under `build/refactor/verify/P4/` and `build/refactor/verify/P5/`). Phase 5 runtime/context/scheduler/executor implementation and static-verification fixes remain in tree (serial ExecutionPlan executor, public `litenpu_context_*` API, model-owned shared BOs and workspace admission/isolation with public `litenpu_load_diag_t`, BO pin/destroy lifetime, scheduler priority/aging/cancel/timeout/watchdog/core-reset/ONCHIP reservation/binding/reclaim + reset-generation isolation, exact `DMA_COHERENT_IO` semantics, explicit pool/config/registry interfaces, approved `lp_layout_*` modules + `litenpu_session_io.c` boundary, FALLBACK_CLASSIFY, MF-14/15/16/17/26, mixed-ONCHIP/DDR slot4 deterministic all-DDR fallback + demo ONCHIP binding checks). **Phase 6 working-tree implementation** (independently verified PASS: `V-STATIC-P6` `build/refactor/verify/P6/static/report.md`, `V-SIM-P6` `build/refactor/verify/P6/sim/report.md`, 48 suite-runs across 47 distinct modules / 350 test-runs (344 distinct tests), 0 failures/errors/skips; implementation reports/logs under `build/refactor/P6/`) adds: thin ORT/ET adapters over public `litenpu.h` only (shared immutable model + per-request ORT context pool / per-thread ET TLS `litenpu_context_t`, stack/fixed IO views with slot/context-owned >16 IO buffers, no per-execute adapter heap allocation; deterministic fallback policy propagation/rejection; framework wrappers still LOGICAL host views without BO/RAW direct and ORT has no async callback); partitioner capability/fusion rules single-sourced in `compiler/capabilities.py` shared by ORT `ep_partitioner.py` and ET `aot_partitioner.py` with deterministic `disabled`/`auto_cpu` boundary splitting/diagnostics and A-09 three-way consistency tests; generated 64B `HWTileDesc` contract single source `spec/plan_contract.json` + `tools/gen_contracts.py` -> `compiler/_hw_desc_contract_gen.py` and `driver/include/internal/litenpu_hw_desc_contract_gen.h` (16×u32 fields/bitfields/evaluator/rule tables; `--check` OK; `compiler/emulator.py` clean-room independent; no kernel behavior/UAPI change; kernel table-driven validator remains Phase 7 planned); single emitter `compiler/plan_emitter.py` (`litenpu_emit_*` removed; `driver/common/litenpu_cmd_builder_ops.c` and `driver/include/internal/litenpu_cmd_builder_internal.h` deleted; `litenpu_cmd_builder.c` shrunk to a 132-line graph container/reloc/finalize module; **30 `driver/common/*.c` modules**); demo/tests migrated to deterministic compiler-generated v6 packages (`demo/app_common/gen_demo_models.py`, generated header under `build/`; build scripts `demo/baremetal/Makefile`, `demo/pcie_linux/build.sh --with-legacy-post`, `demo/zynq_linux/build.sh`) retaining 0-ULP/multi-core/>4GB/fault-recovery/ring-streaming coverage; new lint rules `descriptor_emitter_reintroduction`/`descriptor_bitfield_mirror`/`kernel_handwritten_op_branch` in `tools/check_layers.py` (single legacy exemption `driver/kernel/core/npu_graph.c:npu_validate_and_account_desc` until Phase 7 table-driven rewrite; `tools/architecture_baseline.json` 27 entries unchanged; independent `check_layers` `PASS: findings=103 baselined=103 non_baselined=0`, `gen_contracts --check` OK, strict host/RV32 30/30 compiles, prod/mock/kernel builds PASS, no RTL/kernel/UAPI/public API changes); runtime/quant/metric fixes (eligible RAW INT8 caller-BO direct-IO copy passes/bytes 2→0 / 0 B via `litenpu_runner_get_io_copy_stats`/`reset` while framework LOGICAL wrappers remain 4 total boundary passes (2 staging + 2 runner workspace copies, not claimed 0), staged per-direction transform ≤1, warm sync/async/batch and per-item batch allocation 0 with disclosed one-time cold staging 256 B / lazy >16 context growth 544/768 B / one-time async slot tracking 7616 B (no "zero on every first call" claim), ET/ORT >16 IO 0 per-execute adapter heap allocation, shared FP32 quant/dequant scalar primitives in `litenpu_layout_f32.c`, CPU-fallback packed-weight mapping fix, HW `IM2COL_NEEDED` prepass + grouped scratch contract, golden manifest only `oracle.source_sha256` explicitly refrozen (`44a003d4…`) after intentional `compiler/emulator.py` grouped support with frozen `.bin` unchanged and fresh `test_golden_corpus`/`test_oracle_independence` PASS; demo/test POST fixtures migrated to deterministic compiler-generated v6 packages via `demo/app_common/gen_demo_models.py` with generated header under `build/` and build wiring in `demo/baremetal/Makefile`, `demo/pcie_linux/build.sh --with-legacy-post`, and `demo/zynq_linux/build.sh`, retaining 0-ULP/multi-core/>4GB/fault-recovery/ring-streaming coverage; implementation evidence under `build/refactor/P6/MIG_TEST_EMIT/`, `MIG_DEMO/`, `DEMO_BUILD_FIX/`; non-blocking notes: pre-existing RV32 div helpers in unchanged `litenpu_layout.o`/`litenpu_session_io.o` are not introduced by Phase 6, kernel table-driven validator migration/exemption remains Phase 7, 3 new suites carry conditional host-compiler skip guards (0 executed skips), unrelated `.gitignore` + an unrelated untracked coupling-plan note are excluded from the Phase 6 commit). The tree currently has **90 root `test/test_*.py` files** including the 11 new Phase 6 suites (`test_adapter_io_limits.py`, `test_cpu_fallback_packed_weights.py`, `test_descriptor_contract_gen.py`, `test_grouped_im2col_plan_parity.py`, `test_hw_im2col_prepass.py`, `test_partitioner_capability_rules.py`, `test_phase6_lint_rules.py`, `test_phase6_three_way_consistency.py`, `test_quant_layout_parity.py`, `test_runtime_alloc_reuse.py`, `test_runtime_direct_io_zero_copy.py`). The harness supports exactly three canonical tiers: **`ir`**, **`emulator`**, and **`mockplan`** (all v6 package/plan paths). Package ABI is v6-only: v4/v5/unknown package versions are deterministically rejected with `LITENPU_ERR_BAD_ABI` before payload parsing; clean-build bitstreams and `.pkg.bin` packages have no compatibility with pre-3B artifacts. Production device URIs are canonical (`npu://`, `baremetal://`, test-only opt-in `mock://`), and the production PCIe boot ROM source remains under `software/pcie_boot_rom/` (alongside retained `software/include/litenpu_abi.h` / `litenpu_hal.h`; `litenpu.software` exposes only `get_include_dir()` / `get_boot_rom_dir()`).
>
> **Phase 6 runtime boundary (working tree):** The C runtime executes v6 packages through the production mechanical serial ExecutionPlan executor and runner/context APIs (declared step order only, real 64B `HWTileDesc` templates patched via loader/binder relocations, `engine_id` classification-only resource selection, static `waits_on` validation, mechanical frozen-descriptor CPU step and runner row-layout resolution from frozen descriptors/`OpRecord`, approved pure layout modules `litenpu_layout.c`/`litenpu_layout_f32.c`/`litenpu_layout_runtime.c` + `litenpu_layout_view.c` helper (declarations only in `litenpu_layout.h`/`litenpu_layout_view.h`) owning all runtime layout/stride/tail/weight/tile/group transforms and geometry derivation with `litenpu_session_io.c` as sole user-tensor boundary, and order/liveness-aware coalesced exact-range boundary sync). Phase 6 single-emitter state: `litenpu_emit_*`, `litenpu_cmd_builder_ops.c`, and `litenpu_cmd_builder_internal.h` are removed; `litenpu_cmd_builder.c` is a 132-line graph container/reloc/finalize module; `compiler/plan_emitter.py` is the sole op→64B `HWTileDesc` emitter; literal §5.7 raw grep is 21/30 `driver/common/*.c` modules (informational only). `litenpu_context_*` public API is implemented (N contexts sharing one immutable model, same-context concurrent submit returns `LITENPU_ERR_BUSY`, bound IO, async poll/wait/cancel/timeout, batch flags) alongside additive public `litenpu_load_diag_t` admission diagnostics, model-owned shared immutable weight/epilogue/constants BOs, workspace admission/isolation, per-core ONCHIP mapping/allocation/cumulative reservation/affinity/binding/reclaim with BO metadata generation + binding `onchip_generation` reset isolation (runtime B-06 single-slot-space invariant; compiler emits ONCHIP allocations only when slot 4 can be exclusively ONCHIP, otherwise deterministically falls back to all-DDR with `total_onchip_bytes=0` preserving pure all-ONCHIP plans), explicit pool/config/registry interfaces (`litenpu_pool.c`, `litenpu_runtime_config.h`, link-time registry sections), BO pin/refcount lifecycle (`free`/pin `BUSY` semantics) and safe destroy wait/retire lifetime, scheduler deferred priority/aging/cancel/timeout/watchdog/core-reset/cap-edge/fence-outcome retention, exact `DMA_COHERENT_IO` per-frame external output-BO publish-sync skip semantics (staging/internal workspace sync retained), FALLBACK_CLASSIFY layout-only fallback separation, MF-16 exact range sync, MF-17 fused input/output staging, MF-26 C packer parity fixes, Phase 6 runner direct-IO caller-BO zero-copy overrides (eligible 1-in/1-out RAW INT8 copy passes/bytes 2→0/0 via runner stats instrumentation; framework LOGICAL wrappers remain 4 total boundary passes — 2 staging + 2 runner workspace copies — not claimed 0), staging/batch/tracking allocation reuse (warm/per-item allocation 0 with disclosed one-time cold staging 256 B / lazy >16 context growth 544/768 B / one-time async slot tracking 7616 B; no "zero on every first call" claim), shared FP32 quant/dequant scalar primitives in `litenpu_layout_f32.c`, CPU-fallback packed-weight descriptor mapping, and HW `IM2COL_NEEDED` executor prepass + grouped per-group scratch contract. **30 `driver/common` C modules** after Phase 6 deleted `litenpu_cmd_builder_ops.c` (current large files: `litenpu_runner.c` 2,969, `litenpu_executor.c` 2,641, `litenpu_runtime.c` 2,633, `litenpu_plan_validator.c` 2,485). `-9 LITENPU_ERR_UNSUPPORTED_OP` remains only for genuinely unsupported capability/contract gates (for example active `tile_loop.pipe_depth > 0`, `LITENPU_BATCH_FLAG_SPREAD`, and unsupported op/dtype/layout combinations), not general production execution. Phase 5 M5 test migration and B-11 coverage suites are complete; Phase 5 was independently verified PASS (`V-STATIC-P5` `build/refactor/verify/P5/static/report.md`, `V-SIM-P5` `build/refactor/verify/P5/sim/report.md`) and committed at `0e4b5da`; Phase 6 implementation, tests, and docs are complete and independently verified PASS (`V-STATIC-P6` `build/refactor/verify/P6/static/report.md`, `V-SIM-P6` `build/refactor/verify/P6/sim/report.md`; ready for the Phase 6 commit — commit hash not claimed; implementation/fix logs under `build/refactor/P6/`).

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
├── c_fixtures/                         # C11 `sizeof`/`offsetof` ABI checks, mock LiteX CSR headers, Phase 3A plan probe & Phase 4 `v6_loader_probe.c`/`v6_mock_ring_probe.c` (retained in Phase 5)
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
├── test_plan_executor_serial.py        # Phase 4 minimal loader + real-HWTileDesc C mock CommandRing 0-ULP; Phase 5 production serial executor/runner 0-ULP, mechanical frozen-descriptor resolution, waits/conflict/hybrid/pipe_depth>0 checks
├── test_context_concurrency.py         # Phase 5 execution contexts: N-context 0-ULP, same-context BUSY, bind_io, async/poll/wait/cancel/timeout, batch flags, session sugar
├── test_runtime_scheduler.py           # Phase 5 scheduler/BO: ring/deferred priority+aging, queue/pool backpressure, cancel/reset/watchdog, fence outcome retention/slot reuse, cap edges, ONCHIP binding, static pools
├── test_model_residency.py             # Phase 5 model/workspace admission, public load diagnostics, shared model BOs, multi-model residency, workspace isolation, cumulative ONCHIP reservation/affinity, baremetal profile
├── test_bo_pin_lifecycle.py            # Phase 5 BO pin/refcount free->BUSY, scheduler submit/retire/cancel/reset/close cleanup, static pool compile/run
├── test_weight_pack_parity.py          # Phase 5 MF-26 C weight/epilogue/multiplier packer parity vs compiler packing rules
├── test_layout_rows_copy.py            # Phase 5 pure layout row-copy/pad overlap and independent reference parity tests
├── test_layout_runtime_residuals.py    # Phase 5 approved layout ownership/declaration-only header + cross-module static hand-layout guards (Phase 6 single-emitter guards in test_phase6_lint_rules)
├── test_runtime_capabilities.py        # Phase 5 MF-14 runtime capability/diagnostic matrix, context concurrency, placement/fallback gating, layout-only DISABLED acceptance
├── test_runtime_direct_io.py           # Phase 5 MF-15 def-use/liveness direct-IO eligibility, zero-copy external-BO paths, overlap rejects
├── test_runtime_pool_config.py         # Phase 5 B-03 explicit pool policy/ops/regions, custom caller pool lifecycle, zero business mutable globals, baremetal budget
├── test_onchip_reservation.py          # Phase 5 B-06 per-core ONCHIP mapping/alloc/cumulative reservation, affinity/diagnostics, rollback, binding, reset reclaim, 0-ULP execution
├── test_mixed_onchip_slot_fallback.py  # Phase 5 V-SIM fix: mixed ONCHIP/DDR slot4 deterministic all-DDR fallback 0-ULP + pure all-ONCHIP preservation
├── test_runner_destroy_dma_coherent.py # Phase 5 B-07/B-10 safe destroy lifetime with in-flight work; exact DMA_COHERENT_IO external-output sync-skip counts and 0-ULP
├── test_kernel_profile_consistency.py  # Phase 5 B-11 shared host/kernel policy probe + kernel UAPI graph/BO/group-timeout consistency probes
├── test_runner_row_resolution.py       # Phase 5 B-05 runner frozen-descriptor row-layout resolution (no heuristic ranking or hand row geometry; approved lp_layout_* delegation), Models A/B/C/D 0-ULP + conflict BAD_PLAN
├── test_executor_boundary_sync.py      # Phase 5 C-BLOCK-1 order/liveness-aware boundary sync (stale host TO_DEV preservation, partial exact ranges, hybrid/pure-HW 0-ULP)
├── test_adapter_io_limits.py           # Phase 6 ET/ORT >16 IO 0-ULP, BO/RAW passthrough, zero per-execute adapter heap allocation, one-time context view buffers
├── test_cpu_fallback_packed_weights.py # Phase 6 CPU-fallback packed-weight mapping (GEMM/CONV2D/DWCONV tile-packed; CONV_TRANSPOSE2D/PRELU/GROUPNORM/GATHER raw) 0-ULP mock runtime + raw descriptor API
├── test_descriptor_contract_gen.py     # Phase 6 generated HWTileDesc contract: Python/C parity, rules/evaluator/span/feature/account, schema negative, --check/tamper, emulator independence
├── test_grouped_im2col_plan_parity.py  # Phase 6 grouped CONV2D IM2COL_NEEDED per-group scratch reservation/relocs/templates + emulator 0-ULP
├── test_hw_im2col_prepass.py           # Phase 6 executor HW IM2COL_NEEDED prepass via lp_layout_* helpers, multi-layer split/sync, grouped scratch, direct BO 0-ULP
├── test_partitioner_capability_rules.py # Phase 6 single-source capability/fusion/constraint rules + ORT/ET deterministic split/diagnostics parity
├── test_phase6_lint_rules.py           # Phase 6 descriptor_emitter_reintroduction/descriptor_bitfield_mirror/kernel_handwritten_op_branch synthetic + real-tree guard tests
├── test_phase6_three_way_consistency.py # Phase 6 A-09 compiler/partitioner/runtime three-way capability/plan/0-ULP consistency tests
├── test_quant_layout_parity.py         # Phase 6 shared scalar FP32 quant/dequant semantics parity (CPU helpers vs fused layout primitives vs NumPy)
├── test_runtime_alloc_reuse.py         # Phase 6 staged sync/async/batch reuse, >16 batch item context buffer, >16 IO tracking reuse, 0-ULP allocation checks
├── test_runtime_direct_io_zero_copy.py # Phase 6 runner caller-BO direct-IO zero-copy: copy passes/bytes 2->0/256->0 for eligible RAW INT8 + fallback copy preservation 0-ULP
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
├── test_v4_*.py                        # v6-migrated former v4 suites: driver, runner, Linux, kernel UAPI, RTL/compiler extension, demo & bundle (Phase 5 execution migration complete)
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
# Run the full canonical unit test suite (v6 ABI/compiler/oracle/loader/harness, Phase 5 runtime/context/scheduler/executor suites, Phase 6 adapter/contract/lint/runtime suites, Core RTL, DMA, SoC & E2E Matrix)
# Current Phase 6 working tree: 90 `test/test_*.py` files, all canonical unittest suites
# (helper-only `test_runtime_u6.py` and `test/pkg_compiler/` were removed); discover collects these
# plus `test/model_matrix/test_model_matrix.py`. No full-discovery collected-test count is claimed
# by this README; Phase 5 independent verification PASS is scoped per
# build/refactor/verify/P5/static/report.md and build/refactor/verify/P5/sim/report.md;
# Phase 6 independent verification PASS: V-STATIC-P6 build/refactor/verify/P6/static/report.md
# (zero blocking defects) and V-SIM-P6 build/refactor/verify/P6/sim/report.md (48 suite-runs/
# 47 distinct modules, 350 test-runs/344 distinct tests, 0 failures/errors/skips); ready for the
# Phase 6 commit — commit hash not claimed.
python3 -m unittest discover -s test -v

# Phase 5 runtime/context/scheduler/executor targeted suites (local implementation logs exist;
# Phase 5 independently verified PASS: build/refactor/verify/P5/static/report.md and
# build/refactor/verify/P5/sim/report.md)
python3 -m unittest \
  test.test_context_concurrency test.test_runtime_scheduler test.test_model_residency \
  test.test_bo_pin_lifecycle test.test_plan_executor_serial test.test_weight_pack_parity \
  test.test_layout_rows_copy test.test_layout_runtime_residuals \
  test.test_runtime_capabilities test.test_runtime_direct_io \
  test.test_runtime_pool_config test.test_onchip_reservation \
  test.test_mixed_onchip_slot_fallback \
  test.test_runner_destroy_dma_coherent test.test_kernel_profile_consistency \
  test.test_runner_row_resolution test.test_executor_boundary_sync -v

# Phase 6 working-tree adapter/contract/lint/runtime suites (independently verified PASS:
# build/refactor/verify/P6/static/report.md, build/refactor/verify/P6/sim/report.md)
python3 -m unittest \
  test.test_adapter_io_limits test.test_cpu_fallback_packed_weights \
  test.test_descriptor_contract_gen test.test_grouped_im2col_plan_parity \
  test.test_hw_im2col_prepass test.test_partitioner_capability_rules \
  test.test_phase6_lint_rules test.test_phase6_three_way_consistency \
  test.test_quant_layout_parity test.test_runtime_alloc_reuse \
  test.test_runtime_direct_io_zero_copy -v

# Phase 6 descriptor/plan contract generator freshness check
python3 tools/gen_contracts.py --check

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
  --out-json build/plan_budget.json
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
- Coverage status: historical Phase 4 evidence (on the Phase 4 tree) recorded required proxies
  (`resnet18`, `mobilenetv3_small`, `bert_base`, `vit_b16`, `yolov8n_w4`), W4 proxies (`vit_w4`,
  `resnet18_w4`, `smollm2_w4`, `yolov8n_w4`), and `micro_gemm_odd_m1` R1/R2-SIM passing all three
  tiers 0-ULP in logs under `build/refactor/P4/WP5C/` and `build/refactor/P4/TESTC/matrix/`, plus
  the full 41-row catalog 3-tier sweep (41/41, `failed_models=0`, `checked_bytes=37404`, 0-ULP in
  `build/refactor/P4/WP5C/full/report.json`), with independent Phase 4 reports under
  `build/refactor/verify/P4/`. Those reports apply to the Phase 4 tree, not the Phase 5 working
  tree. Phase 5 changes and static-verification fixes have local logs under `build/refactor/P5/`;
  Phase 5 independently verified PASS (`V-STATIC-P5` `build/refactor/verify/P5/static/report.md`;
  `V-SIM-P5` `build/refactor/verify/P5/sim/report.md`) and is committed at `0e4b5da`.
  Phase 6 working-tree implementation (11 new suites: adapter IO limits, capability/partitioner
  rules, three-way consistency, descriptor contract generation, lint rules, quant/layout parity,
  CPU-fallback packed weights, HW im2col prepass, grouped im2col plan parity, runtime allocation
  reuse, direct-IO zero-copy) is independently verified PASS (`V-STATIC-P6`
  `build/refactor/verify/P6/static/report.md` zero blocking defects; `V-SIM-P6`
  `build/refactor/verify/P6/sim/report.md`: 48 suite-runs/47 distinct modules, 350 test-runs/344
  distinct tests, 0 failures/errors/skips); implementation logs remain under `build/refactor/P6/`.
  One existing documented opt-in
  `LITENPU_MATRIX_SIM` skip remains for the slow full-sweep unittest. No silent fallback is
  claimed. Phase 5 production runtime/context/executor verification is performed by root C
  mock-backend suites (`test_context_concurrency.py`, `test_runtime_scheduler.py`,
  `test_model_residency.py`, `test_bo_pin_lifecycle.py`, `test_plan_executor_serial.py`,
  `test_weight_pack_parity.py`, `test_layout_rows_copy.py`, `test_runtime_capabilities.py`,
  `test_runtime_direct_io.py`, `test_runtime_pool_config.py`, `test_onchip_reservation.py`, `test_mixed_onchip_slot_fallback.py`,
  `test_runner_destroy_dma_coherent.py`, `test_kernel_profile_consistency.py`,
  `test_runner_row_resolution.py`, `test_executor_boundary_sync.py`,
  `test_layout_runtime_residuals.py`) plus Phase 6 suites listed above, not by a harness tier;
  runtime layout/stride/tail/weight/tile/group geometry lives in approved `litenpu_layout.c`/
  `litenpu_layout_f32.c`/`litenpu_layout_runtime.c` + `litenpu_layout_view.c` helper modules with
  `session_io` boundary; Phase 6 single-emitter state removes `litenpu_emit_*` and
  `litenpu_cmd_builder_ops.c`/`litenpu_cmd_builder_internal.h`, shrinks `litenpu_cmd_builder.c` to
  a 132-line graph container/reloc/finalize module, and makes `compiler/plan_emitter.py` the sole
  emitter (§5.7 raw grep 21/30 informational).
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
  `python3 test/golden/freeze_corpus.py --refreeze` in a dedicated commit. Phase 4 historically
  re-froze provenance (`package_abi_version=6`, new oracle source SHA); Phase 6 intentionally
  changed `compiler/emulator.py` for grouped `IM2COL_NEEDED` support and explicitly refroze only
  `oracle.source_sha256` (`44a003d4…`) with frozen `.bin` bytes unchanged; fresh `V-SIM-P6`
  `test_golden_corpus`/`test_oracle_independence` runs PASS (14/14).
- Boundary lint rules live in `tools/check_layers.py`
  (`legacy_hardware_template_marker`, `phase3a_dynamic_hook_dispatch`,
  `layout_primitive_ownership`, `validator_layout_derivation`,
  `mock_hardware_overlap_claim`, `loader_layout_derivation`, `oracle_independence_import`,
  `legacy_pkg_abi_version_min`, `legacy_v5_package_surface`, plus Phase 3B removal/URI rules);
  the baseline JSON tracks existing exceptions and new non-baselined findings must remain zero.
  Removed v5 paths are guarded against reintroduction (`test/pkg_compiler/`,
  `test/test_runtime_u6.py`, `test/c_fixtures/pkg_header_check.c`). Phase 5 added
  `litenpu_scheduler_wait.c`/`litenpu_scheduler_internal.h` to the kernel-shared common set plus
  approved layout ownership/header rules for explicit pure primitive modules `litenpu_layout.c`/
  `litenpu_layout_f32.c`/`litenpu_layout_runtime.c` + helper-only `litenpu_layout_view.c`
  (declaration-only `litenpu_layout.h`/`litenpu_layout_view.h`; unapproved `litenpu_layout*.c/.h`
  paths rejected), plus `test/test_layout_runtime_residuals.py` for cross-module hand-layout
  static guards and wrapper delegation; B-01/B-02/B-04 pruned 6 stale source-list entries and
  removed 12 live `getenv`/weak/platform-macro baseline entries (27 narrow live baseline entries
  remain). Phase 6 adds active rules `descriptor_emitter_reintroduction`,
  `descriptor_bitfield_mirror`, and `kernel_handwritten_op_branch` (single legacy exemption
  `driver/kernel/core/npu_graph.c:npu_validate_and_account_desc` until Phase 7 table-driven
  rewrite; baseline `tools/architecture_baseline.json` unchanged at 27 entries) with
  `test/test_phase6_lint_rules.py`. Independent `V-STATIC-P6` fresh checks report
  `python3 tools/check_layers.py` `PASS: findings=103 baselined=103 non_baselined=0` and
  `python3 tools/gen_contracts.py --check` `Contract check OK` (Phase 5 independently verified
  PASS: `V-STATIC-P5` `build/refactor/verify/P5/static/report.md`, `V-SIM-P5`
  `build/refactor/verify/P5/sim/report.md`; Phase 6 independently verified PASS: `V-STATIC-P6`
  `build/refactor/verify/P6/static/report.md`, `V-SIM-P6` `build/refactor/verify/P6/sim/report.md`;
  strict host/RV32 30/30 compiles and prod/mock/kernel builds PASS; §5.7 raw grep 21/30 modules
  informational only).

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
`baremetal://` on bare-metal; test-only `mock://` requires `--allow-mock`). The clean-build tree
accepts only v6 packages (v4/v5/unknown rejected `LITENPU_ERR_BAD_ABI`) and has no compatibility
with pre-3B bitstreams or `.pkg.bin` packages; retained production boot ROM assets live in
`software/pcie_boot_rom/`. Board/hardware verification remains deferred to Phase 8 `V-HW-FINAL`.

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
