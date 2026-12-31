# `LiteNPU` Verification Suite & Reusable Harness (`test/`)

This directory contains the automated unit test suites, ABI/RTL contract checks, and the **reusable parameterized multi-tier 0-ULP verification harness (`test/harness/`)**.

Related contracts and references: [`docs/operator_support.md`](../docs/operator_support.md) §6 (frozen C CPU fallback surface, metadata single source, manual-mirror guard, operator intake) and [`docs/verification_guide.md`](../docs/verification_guide.md) (ownership rules/metrics and verification tiers).

> **Project status:** Phases P1–P9 are committed: P1 `4dcd0dc`, P2 `141e6cf`, P3 `3671062`, P4 `45b2a1b`, P5 `6fea21c`, P6 `81be8df`, P7 `2e5d7ab`, P8 `b785924`, P9 `c5d2920`. Phase 10 cleanup (P10.S1 guard/test/dead-code/rule-dedup cleanup) and documentation closeout (P10.S2) are complete and staged for the final Phase 10 commit of this refactor series; final phase-exit verification (`V-STATIC-P10`/`V-SIM-P10`/`PERF-P10`) and the Phase 10 commit remain integrator-owned (see git history and phase reports; no P10 commit hash is claimed here). Current tree: 193 root `test/test_*.py` files; 42 `driver/common/*.c` modules; informational raw `stride|STRIDED|PAD64` grep 25/42; profiling source-pattern audit 27 patterns across 9 files; 11 generated artifacts (`GENERATED_RELS=11`, including `adapters/onnxruntime/_ep_context_gen.py` and adapter-local `adapters/onnxruntime/_ep_context_gen.h`); 22 baseline entries in `tools/architecture_baseline.json`; `python3 tools/check_layers.py` → `PASS: findings=98 baselined=98 non_baselined=0`; `python3 tools/gen_contracts.py --check` → `Contract check OK`. See [`../docs/software_stack_cleanup_audit.md`](../docs/software_stack_cleanup_audit.md) for the P1–P9 phase table, P10.S1 dead-code deletion list, rule/check dedup table, kept/rejected surfaces, and updated guard/test index.
>
> **Runtime boundary:** The C runtime executes v6 packages through the production mechanical serial ExecutionPlan executor and runner/context APIs (declared step order only, real 64B `HWTileDesc` templates patched via loader/binder relocations, `engine_id` classification-only resource selection, static `waits_on` validation, approved pure `lp_layout_*` modules owning runtime transforms, `litenpu_exec_io.c` user-tensor boundary inside the five-owner split execution core, split runner owner modules behind declaration-only headers, and runtime caller-allocated types in `litenpu_runtime.h` accessed through narrow accessors). Kernel `driver/kernel/core/npu_queue.c` uses narrow scheduler lifecycle APIs and does not include `litenpu_internal.h` or touch userspace scheduler/device state; kernel-shared source/header/internal-header lists are explicit (`driver/sources.mk`), bounded by the kernel shared/ownership guards. `-9 LITENPU_ERR_UNSUPPORTED_OP` is reserved for genuine capability/contract gates, not blanket execution deferral. Host/software verification is host-only; final phase-exit gate status is integrator-owned and not asserted here. Board/hardware testing is out of scope and not claimed.
>
> **Harness tier guardrails:**
> - `--tiers all` is rejected; pass explicit canonical tiers (`--tiers ir,emulator` or `--tiers ir,emulator,mockplan`); at least two tiers are required for 0-ULP comparison.
> - The registered `mockplan` tier is the v6 ExecutionPlan mechanical mock/host runtime (`test/harness/mock_plan_runtime.py`), not a host C backend; it covers all CPU/layout opcodes including `CONV_TRANSPOSE2D`, `RESIZE_BILINEAR`, `GROUPNORM`, `WHERE_SELECT`, `PRELU`, and standalone `QUANTIZE_INPUT`/`DEQUANTIZE_OUTPUT`, and truly unknown/unsupported opcodes fail loudly (`MockPlanUnsupportedError`) rather than silently skipping.
>
> **Test economy & test-agent discipline:**
> - Do not rerun a test whose covered files/targets have not changed since its last green run; reuse the existing log/evidence with covered-file hashes or diff scope.
> - Implementation/migration agents run only the minimal affected tests for changed files (once) with logs under `build/`; full/matrix verification runs once at phase end via independent `V-STATIC-Pn`/`V-SIM-Pn` using the evidence registry (fresh vs reused-with-hash vs skipped with reason). Defect fixes use targeted delta re-verification only.
> - No slow large-graph multi-sample `migen.sim`; board-level tests are out of scope.
> - P10.S1 guard consolidation: `test_architecture_boundaries.py` caches one in-process real-repo `check_layers` scan for `test_00`/`test_07` plus one CLI smoke; `test_p3a_boundary_rules.py`/`test_phase6_lint_rules.py`/`test_perf_structures.py` keep cheap baseline/synthetic checks without duplicate full scans; `test_capability_matrix.py` keeps its compiler AST/import scan; ownership/operator suites cache immutable real-repo metrics payloads test-locally (synthetic roots never cached) and retain one real P10.S1 CLI smoke; `test/harness/contract_literals.py` is the single pure-data P8.S2 literal module (not exported by `test.harness.__init__`); `test_targets_contract.py` makes dependency skips explicit/warned and never hides failures; `test/profiling/baremetal_analysis.py` and four test modules reuse `tools/check_layers.py._strip_c_comments_and_strings`. Exact removed/kept items and reasons are in [`../docs/software_stack_cleanup_audit.md`](../docs/software_stack_cleanup_audit.md).

## 1. Responsibility Boundary: `test/` vs `bench/`

| Dimension | `test/` (This Directory) | `bench/` (`litenpu.bench`) |
|-----------|--------------------------|----------------------------|
| **Primary Goal** | **Correctness gate**: unit contracts, ABI/CSR invariants, feature gating, CPU fallbacks, and strict **0-ULP byte-for-byte parity** across canonical host tiers (`ir`, `emulator`, `mockplan`). | **Performance & accuracy evaluation**: `emulator` accuracy/latency evaluation, analytical Roofline modeling, real-dataset task accuracy, and production deployment-bundle preflight/telemetry. |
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
│   ├── backends.py                     # Retained host helpers: IR/emulator reference entry points, 64B `CHwTileDesc`/`CPackageIOBinding` ctypes + shared error constants, `retarget_hw_config`, Migen/LiteDRAM RTL harness helpers (old dead pre-v6 C structs/helpers removed)
│   ├── contract_literals.py            # Test-only pure P8.S2 op/wire contract literal tables (immutable tuples/read-only mappings) shared by ABI/capability/registry suites; not exported in `test.harness.__init__`
│   ├── validator_sources.py            # Shared `_validator_sources()` helper enumerating the five canonical `driver/common/litenpu_plan_validator*.c` owner modules for direct validator harnesses (P8.S5)
│   ├── mock_plan_runtime.py            # v6 ExecutionPlan mechanical mock/host runtime (`mockplan` tier: LCP2/OpRecord/IO, templates/relocs/tile-loop, full CPU/layout opcode coverage; unknown opcodes fail loudly)
│   ├── pipeline.py                     # Canonical-tier 0-ULP comparator (`TierMismatchError`), fallback & caps verifier
│   └── cli.py                          # CLI parser & batch runner (`python3 -m test.harness.cli ...`)
├── golden/                             # Frozen v6 numpy-oracle golden corpus (manifest + tiny .bin inputs/outputs + explicit refreeze script)
├── model_matrix/                       # v6 model matrix support artifacts (catalog, builders, verifier/runner/tests)
├── c_fixtures/                         # C11 `sizeof`/`offsetof` ABI checks, mock LiteX CSR headers, Phase 3A plan probe & Phase 4 `v6_loader_probe.c`/`v6_mock_ring_probe.c` (retained in Phase 5)
├── profiling/                          # Static structural/catalog/adapter/bare-metal profiling helpers
├── stage/                              # Local untracked archive of historical one-off scripts (NO `__init__.py`)
├── test_architecture_boundaries.py     # Canonical architecture guard gate backed by `tools/check_layers.py`: cached single real-repo scan (`test_00`/`test_07`), classification/dedup, all 8 exported rule groups zero+baseline-disjoint, baseline rules subset {absolute_path, source_list_duplicate}, synthetic rule-family tree, exact `RULE_NAMES`, single CLI smoke
├── test_ownership_rules.py             # Ownership manifest/field/include/header/session/error/runtime/runner/reloc/kernel/validator/operator guards + `tools/ownership_metrics.py` CLI/schema/activation synthetic positives/negatives and P10 real-repo test cache/15-key gate
├── test_phase1_guardrails.py           # Boundary/removal guard tests for the cleaned tree
├── test_oracle_independence.py         # Clean-room v6 oracle/golden import-independence + shared-math symbol guard over `compiler/emulator.py` and private `compiler/emulator_math.py` (mirrors `oracle_shared_math_symbol`; P8.S2 allows only pure generated plan-contract constants)
├── test_golden_corpus.py               # v6 frozen golden corpus read-only checks & manifest provenance
├── test_reloc_contract.py              # Real 64B `HWTileDesc` template/reloc contract & negative tests + P7.S1 shared reloc/binding helper probe/single-authority guard
├── test_plan_cardinality.py            # Single-plan cardinality/`PLAN_DIRECTORY`/clean-reject tests
├── test_hw_geometry_fingerprint.py     # `hw_geometry` fingerprint field/reject tests
├── test_layout_algebra.py              # Python/C/emulator layout algebra parity/property tests
├── test_step_kind_coverage.py          # Closed step-kind coverage on real emitted v6 plans + enum/accept/reject + P8.S2 32-canonical OpType/alias interface tests
├── test_plan_schedule.py               # Static waits/access conflict closure/schedule tests (not hardware overlap evidence)
├── test_tile_pipeline.py               # Tile-loop schema/conflict/copy + ABI v3 `pipe_depth>0` reject tests
├── test_p3a_boundary_rules.py          # Phase 3A/3B/4 boundary + frozen C CPU-fallback lint rule tests backed by `tools/check_layers.py` (`cpu_fallback_op_case_set`, `cpu_fallback_op_branch_set`, `cpu_fallback_file_set`, `cpu_fallback_symbol_set` via `CPU_FALLBACK_FREEZE_RULES` + synthetic negatives); cheap baseline-JSON integrity/disjoint checks plus full synthetic legacy/URI/removed-path coverage (no duplicate full-repo scan; canonical real-tree gate in `test_architecture_boundaries.py`)
├── test_harness_migen_guard.py         # Canonical-tier policy tests (`ir`, `emulator`, `mockplan`)
├── test_common_abi.py                  # DTypes, v6 `PkgV6Header`/`V6IoRecord` metadata, C ABI & requant; P8.S2 OpType 33/32 alias + strict C99 generated plan-contract probe (shared `contract_literals.py` tables)
├── test_abi_compat.py                  # v6-only ABI/header/capability/packaging contract & clean-reject tests
├── test_capability_matrix.py           # Geometry/capabilities/diagnostics/spec contract matrix tests + P8.S2 op/wire parity, shared `contract_literals.py` tables, generator negative superset, descriptor/golden byte invariants, 11-artifact tamper/fallback/--ops-spec fixture tests
├── test_operator_registry.py           # P8.S7/P8.S8 operator metadata registry parity/tamper/negative tests + manual-mirror guard: spec/ops.json <-> 11 generated artifacts <-> compiler/operators.py/consumers, P8.S2 OpType interface (generator negatives live in test_capability_matrix.py; shared `contract_literals.py`), frozen P3 fallback surfaces, liveness 256 codes, dispatch exception
├── test_pass_pipeline.py               # Explicit pass pipeline/context/diagnostics, metadata constraints, MF-02/07/11
├── test_layout_normalize_full.py       # Full v6 layout normalization + LCP2/OpRecord/V6IoRecord payloads
├── test_plan_emitter_full.py           # Full v6 plan emission: real 64B templates, width32/64 relocs, waits/stats
├── test_plan_buffer_bounds.py          # Compact-output/arena buffer bounds & MF-08 padded output contract
├── test_w4_layout_fix.py               # W4 GROUP_SYM/per-channel canonical quant + payload routing
├── test_plan_loader.py                 # C v6 loader/view/admission/binding/reloc probe contract tests (all five canonical validator owner modules via shared `_validator_sources()` helper)
├── test_validator_diag_parity.py       # Phase 2 single-pass validator/loader diagnostic/order parity + load-time payload & empty-CONSTANTS step/template negatives
├── test_load_time_payload_validation.py # Phase 2 production mock model_load deterministic rejection over all load-time payload negatives
├── test_schema_loader_parity.py        # Python schema vs C loader/validator parity + real-model C probe
├── test_plan_executor_serial.py        # Phase 4 minimal loader + real-HWTileDesc C mock CommandRing 0-ULP; Phase 5 production serial executor/runner 0-ULP, mechanical frozen-descriptor resolution, waits/conflict/hybrid/pipe_depth>0 checks
├── test_context_concurrency.py         # Phase 5 execution contexts: N-context 0-ULP, same-context BUSY, bind_io, async/poll/wait/cancel/timeout, batch flags, session sugar, workspace lifecycle recovery/reset/cancel/timeout/watchdog multi-thread stress
├── test_runtime_scheduler.py           # Phase 5 scheduler/BO: ring/deferred priority+aging, queue/pool backpressure, cancel/reset/watchdog, fence outcome retention/slot reuse, cap edges, ONCHIP binding, static pools
├── test_model_residency.py             # Phase 5 model/workspace admission, public load diagnostics, shared model BOs, multi-model residency, workspace isolation, cumulative ONCHIP reservation/affinity, baremetal profile
├── test_bo_pin_lifecycle.py            # Phase 5 BO pin/refcount free->BUSY, scheduler submit/retire/cancel/reset/close cleanup, static pool compile/run
├── test_layout_rows_copy.py            # Phase 5 pure layout row-copy/pad overlap and independent reference parity tests
├── test_layout_runtime_residuals.py    # Phase 5 approved layout ownership/declaration-only header + cross-module static hand-layout guards + P6.S2 runner single-layout-helper/worst-case static budget/dedicated `batch_state` lifecycle contract (Phase 6 single-emitter guards in test_phase6_lint_rules)
├── test_runtime_capabilities.py        # Phase 5/7 MF-14 runtime capability/diagnostic matrix (SPREAD reserved/removed UAPI v3, GROUP_WAIT mapping), context concurrency, placement/fallback gating, layout-only DISABLED acceptance
├── test_runtime_direct_io.py           # Phase 5 MF-15 def-use/liveness direct-IO eligibility, zero-copy external-BO paths, overlap rejects
├── test_runtime_pool_config.py         # Phase 5 B-03 + P6.S2 explicit pool policy/ops/regions, custom caller pool lifecycle + workspace recovery accounting, single runner scratch layout helper regions/offsets/capacities + unaligned-base absolute alignment/init-get parity + worst-case static 20,480 B budget/no-silent-shrink and oversized static arena rejection (LP64 aligned totals 10,880/20,288 B, required 11,064/20,472 B, max unaligned totals 10,943/20,351 B; RV32 worst required 15,832 B (P7.S1 cmd_graph reloc fields; <= 20,480 B static scratch)), zero business mutable globals, baremetal budget
├── test_onchip_reservation.py          # Phase 5 B-06 per-core ONCHIP mapping/alloc/cumulative reservation, affinity/diagnostics, rollback, binding, owner/epoch reset-preservation state machine, workspace lifecycle recovery (ONCHIP/DDR/mixed pair, grow/reinit/rollback/stress), 0-ULP execution
├── test_mixed_onchip_slot_fallback.py  # Mixed ONCHIP/DDR placement: slot4 ONCHIP subset + slot6 DDR sibling 0-ULP (emulator/mockplan) + capacity-limited partial + pure all-ONCHIP preservation
├── test_runner_destroy_dma_coherent.py # Phase 5 B-07/B-10 safe destroy lifetime with in-flight work; exact DMA_COHERENT_IO external-output sync-skip counts and 0-ULP
├── test_kernel_profile_consistency.py  # Phase 5 B-11 shared host/kernel policy probe + Phase 7 UAPI v3 graph-create v2 reloc/OP_SET_BASE/delta binding, BO range/pin, group wait
├── test_runner_row_resolution.py       # Phase 5 B-05 runner frozen-descriptor row-layout resolution (no heuristic ranking or hand row geometry; approved lp_layout_* delegation), static guard + conflict BAD_PLAN
├── test_executor_boundary_sync.py      # Phase 5 C-BLOCK-1 order/liveness-aware boundary sync (stale host TO_DEV preservation, partial exact ranges, hybrid/pure-HW 0-ULP)
├── test_adapter_io_limits.py           # Phase 6 ET/ORT >16 IO 0-ULP, BO/RAW passthrough, zero per-execute adapter heap allocation, one-time context view buffers
├── test_cpu_fallback_packed_weights.py # Phase 6 CPU-fallback packed-weight mapping (GEMM/CONV2D/DWCONV tile-packed; CONV_TRANSPOSE2D/PRELU/GROUPNORM/GATHER raw) 0-ULP mock runtime + raw descriptor API
├── test_descriptor_contract_gen.py     # Phase 6/7 generated HWTileDesc + Stage 3A EPContext contract: Python/C parity, rules/evaluator/span/feature/account, generator structural invariants/dynamic features, align metadata-only, schema negative, --check/tamper (11 artifacts + ops/ep_context tamper/fallback/missing + adapter-local pure C99 `_ep_context_gen.h` probe), emulator independence
├── test_grouped_im2col_plan_parity.py  # Phase 6 grouped CONV2D IM2COL_NEEDED per-group scratch reservation/relocs/templates + emulator 0-ULP
├── test_hw_im2col_prepass.py           # Phase 6 executor HW IM2COL_NEEDED prepass via lp_layout_* helpers, multi-layer split/sync, grouped scratch, direct BO 0-ULP
├── test_partitioner_capability_rules.py # Phase 6 single-source capability/fusion/constraint rules + ORT/ET deterministic split/diagnostics parity
├── test_phase6_lint_rules.py           # Phase 6/7 descriptor_emitter_reintroduction/descriptor_bitfield_mirror/kernel_handwritten_op_branch synthetic + cheap baseline-absence tests (real-tree clean gate consolidated in test_architecture_boundaries.py; Phase 7 kernel exemption set empty; 11 generated contract exemptions including `_op_registry_gen` and `_ep_context_gen`)
├── test_phase6_three_way_consistency.py # Phase 6 A-09 compiler/partitioner/runtime three-way capability/plan/0-ULP consistency tests
├── test_quant_layout_parity.py         # Phase 6 shared scalar FP32 quant/dequant semantics parity (CPU helpers vs fused layout primitives vs NumPy)
├── test_runtime_alloc_reuse.py         # Phase 6 staged sync/async/batch reuse, >16 batch item context buffer, >16 IO tracking reuse, 0-ULP allocation checks
├── test_runtime_direct_io_zero_copy.py # Phase 6 runner caller-BO direct-IO zero-copy: copy passes/bytes 2->0/256->0 for eligible RAW INT8 + fallback copy preservation 0-ULP
├── test_boot_rom_contract_parity.py     # P9 boot-ROM/HAL CSR-offset, ABI macro, requant, boot-magic/BAR parity (read-only; strict C99 probes + mutation negatives)
├── test_emitter_full_config_gate.py     # Phase 7 compiler emitter final evaluate_descriptor(check_config=True) gate over TILE/pseudo templates + failure path
├── test_loader_validation_context.py    # Phase 7 loader Option A context/full-config template validation, error mapping, diagnostics, structural-only context path
├── test_kernel_validator_parity_matrix.py # Phase 7 107-case/307-row Python/C/kernel/mock descriptor parity (ASAN/UBSAN; 301 mock rows + 6 documented uint8-caps overflow skips)
├── test_kernel_graph_reloc_binding.py   # Phase 7 kernel graph-create v2 address-free reloc/OP_SET_BASE/NOP matrix, bounds/error cleanup (ASAN/UBSAN)
├── test_kernel_graph_cache.py           # Phase 7 kernel graph handle cache/lifecycle/invalidate/destroy + pure/hybrid counts + P6.S2 dedicated batch-state attach/failure rollback (ASAN/UBSAN)
├── test_batch_flags_spread_group.py     # Phase 7 UAPI ABI v3 batch flags: SPREAD removed/reserved-rejected, unknown precedence, GROUP_WAIT->GROUP_FENCE, backend/session/runner
├── test_batch_group_submission.py       # Phase 7 MF-22 runtime W=4 kernel batch group submission, workspace grow slices, staging 0-ULP/warm 0-alloc/rollback, 5-item 4+1, P6.S2 dedicated batch-state allocation/failure rollback
├── test_mf22_kernel_queue.py            # Phase 7 MF-22 kernel queue inline fence/alloc/range coalescing/group batch/IRQ/timeout/watchdog ASAN/UBSAN suite
├── test_mf23_backend_kernel.py          # Phase 7 MF-23 backend scratch reuse/hash BO lookup/zero-size sync + runtime §5.7 metrics + kernel queue/mem real BO group batch
├── test_mf23_runtime_session.py         # Phase 7 MF-23 runtime/session metrics, grow rollback, allocation-failure sweep, missing submit_batch_ext serial fallback
├── test_baremetal_range_cache.py        # Phase 7 MF-24 baremetal range-aware D-cache/L2/fence matrix, capability fallback, custom arena + RV32 compile
├── test_baremetal_demo_mf25.py          # Phase 7 MF-25 deploy/baremetal 64B stride/BO, range sync, L2 policy, POST gate/scope, multi-IO, CRC protocol + RV32 compile
├── test_plan_cache_warm.py             # Immutable plan/decode cache warm counters, cached inspect_plan, plan-cache attach
├── test_exec_sync_cache.py             # Static-binding exact-range sync schedule cache, per-workspace sidecar ownership/reset, warm counter stability, stateless executor guard, P6.S2/P6.S3 runtime.h full types + narrow accessor/mutator declarations and accessor-only sidecar/probe use, generation invalidation/recovery, grow/reinit counters, pure-HW fast path
├── test_prepack_copy_fusion.py         # Bulk row copy, fused prepack/FP32 view path, native prepacked storage BO, session sync/async/batch 0-ULP
├── test_row_prepack_metadata_cache.py  # Cached row layout/prepack metadata + session shape cache binding revalidation parity
├── test_identity_layout_folding.py     # Compiler identity reshape/layout folding + segment recovery/0-ULP parity across tiers
├── test_p6_baremetal_batch.py          # P6/P8 baremetal multi-slot async + zero-copy direct-BO batch, coherent sync delta, staged fallback, guard bytes, 0-ULP
├── test_p10_context_residency.py       # P10 ET 8-context churn/async, ORT idle-pool burst/trim, public multi-context ONCHIP DDR fallback 0-ULP
├── test_adapter_raw_logical_layout.py  # ORT/ET RAW vs LOGICAL dense layout selection + 0-ULP view conversion coverage
├── test_baremetal_perf_fastpath.py     # P8 host probes: whole-cache range-plan coalescing matrix (null-host carriers), baremetal timer0/fixed-point/rdcycle/RV32/IRQ
├── test_baremetal_pool_attach_stream.py # P9/11b static-pool hardening probes: shared-template attach RELOC_FAILED state/release/recovery, lazy runner stream descriptor claim on direct-BO width64 fallback 0-ULP
├── test_rf_f1_runtime_perf.py          # RF-F1 runtime capacity/perf regression: demoted-ONCHIP shared baked descriptors/batch4 pool budget, FORCE_CPU ONCHIP->DDR 0-ULP, sync/direct-IO cache counters, batch/async sync budget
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
├── test_targets_contract.py            # Board-target contract checks across `targets/*.py`; explicit dependency-skip warnings/reasons (class SkipTest only when all targets skipped with no failures, pcie-only explicit skip, missing `.github/scripts` warns+skips)
├── test_targets_rk_xcku5p.py           # AliExpress RK-XCKU5P target elaboration checks
├── test_deploy_scripts.py              # Offline safety checks for `deploy/pcie_reload.sh` and `deploy/pcie_linux/build.sh`
├── test_mnist_demo.py                  # MNIST MLP & Conv+BN-fused CNN training + INT8 QDQ ONNX export
├── test_multi_output_e2e.py            # Multi-output & edge-case E2E verification suite (v6 package/IO/clean-reject; no slow `migen.sim`)
├── test_e2e_operator_matrix.py         # Canonical multi-scale × 6-distribution × fallback 0-ULP matrix (`ir`/`emulator`)
├── test_perf_structures.py             # Fast structural performance/architecture baseline invariants + capture-baseline checks (no duplicate full boundary scan)
├── test_v4_*.py                        # v6-migrated former v4 suites: driver, runner, Linux, kernel UAPI v3/graph v2, RTL/compiler extension, demo & bundle (Phase 7 extends kernel/UAPI/runner/backend/baremetal coverage)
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
# Run the full canonical unit test suite (v6 ABI/compiler/oracle/loader/harness,
# runtime/context/scheduler/executor, adapter/contract/lint/runtime, generator/loader/
# boot-ROM/emitter/kernel/UAPI/batch/baremetal, guard/ownership/operator, Core RTL, DMA,
# SoC & E2E Matrix).
# Current tree: 193 `test/test_*.py` files (canonical unittest suites);
# discover collects these plus `test/model_matrix/test_model_matrix.py`. No full-discovery
# collected-test count is claimed by this README. Phase P1–P9 commit/verification history
# and the P10 cleanup/closeout audit are in `docs/software_stack_cleanup_audit.md`.
python3 -m unittest discover -s test -v

# Runtime/context/scheduler/executor suites
python3 -m unittest \
  test.test_context_concurrency test.test_runtime_scheduler test.test_model_residency \
  test.test_bo_pin_lifecycle test.test_plan_executor_serial \
  test.test_layout_rows_copy test.test_layout_runtime_residuals \
  test.test_runtime_capabilities test.test_runtime_direct_io \
  test.test_runtime_pool_config test.test_onchip_reservation \
  test.test_mixed_onchip_slot_fallback \
  test.test_runner_destroy_dma_coherent test.test_kernel_profile_consistency \
  test.test_runner_row_resolution test.test_executor_boundary_sync -v

# Adapter/contract/lint/runtime suites
python3 -m unittest \
  test.test_adapter_io_limits test.test_cpu_fallback_packed_weights \
  test.test_descriptor_contract_gen test.test_grouped_im2col_plan_parity \
  test.test_hw_im2col_prepass test.test_partitioner_capability_rules \
  test.test_phase6_lint_rules test.test_phase6_three_way_consistency \
  test.test_quant_layout_parity test.test_runtime_alloc_reuse \
  test.test_runtime_direct_io_zero_copy -v

# Generator/loader/boot-ROM/emitter/kernel/UAPI/batch/baremetal suites
python3 -m unittest \
  test.test_boot_rom_contract_parity test.test_emitter_full_config_gate \
  test.test_loader_validation_context test.test_kernel_validator_parity_matrix \
  test.test_kernel_graph_reloc_binding test.test_kernel_graph_cache \
  test.test_batch_flags_spread_group test.test_batch_group_submission \
  test.test_mf22_kernel_queue test.test_mf23_backend_kernel \
  test.test_mf23_runtime_session test.test_baremetal_range_cache \
  test.test_baremetal_demo_mf25 -v

# Performance/hardening host suites added after Phase 7 (Stage 1-3 + RF-F1)
python3 -m unittest \
  test.test_plan_cache_warm test.test_exec_sync_cache \
  test.test_prepack_copy_fusion test.test_row_prepack_metadata_cache \
  test.test_identity_layout_folding test.test_p6_baremetal_batch \
  test.test_p10_context_residency test.test_adapter_raw_logical_layout \
  test.test_baremetal_perf_fastpath test.test_baremetal_pool_attach_stream \
  test.test_rf_f1_runtime_perf -v

# Descriptor/plan contract generator freshness and boundary lint checks
python3 tools/gen_contracts.py --check
python3 tools/check_layers.py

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
- Coverage: historical Phase 4 evidence (committed at `45b2a1b`; reports under
  `build/refactor/P4/` and `build/refactor/verify/P4/`) recorded required representative
  proxies (`resnet18`, `mobilenetv3_small`, `bert_base`, `vit_b16`, `yolov8n_w4`), W4 proxies
  (`vit_w4`, `resnet18_w4`, `smollm2_w4`, `yolov8n_w4`), and the full 41-row catalog 3-tier
  sweep passing 41/41 0-ULP (`failed_models=0`, `checked_bytes=37404`), including
  `micro_gemm_odd_m1`. One documented opt-in `LITENPU_MATRIX_SIM` skip remains for the slow
  full-sweep unittest. Required-5 3-tier 0-ULP was revalidated in later phase exits including
  P10.S1; see [`../docs/software_stack_cleanup_audit.md`](../docs/software_stack_cleanup_audit.md).
  Host/mock §5.7 targets: pure 3-run 13 ioctl-class, hybrid 39, 3-item batch cold core 9 / warm
  8, real-backend cold 19 with disclosed one-time workspace grow +10 and one-time
  `backend_heap_alloc=6` (warm 0), warm alloc 0, 3 model BOs shared / 3 workspace roots per
  context, explicit-range BO_SYNC (0 sentinel). Runtime/context/executor verification is
  performed by the C mock-backend suites below and in §2, not by a harness tier. Runtime
  layout/stride/tail/weight/tile/group geometry lives in approved `litenpu_layout.c`/
  `litenpu_layout_f32.c`/`litenpu_layout_runtime.c` + `litenpu_layout_view.c` helper modules with
  `litenpu_exec_io.c` user-tensor boundary (split execution core owners `litenpu_exec_core.c`,
  `litenpu_exec_io.c`, `litenpu_exec_shape_cache.c`, `litenpu_exec_async.c`,
  `litenpu_exec_error.c`); `litenpu_emit_*` and `litenpu_cmd_builder_ops.c`/
  `litenpu_cmd_builder_internal.h` are removed, `litenpu_cmd_builder.c` is a 149-line graph
  container/reloc/finalize module, and `compiler/plan_emitter.py` is the sole descriptor emitter.
- `TEMPLATES` are real 64-byte hardware `HWTileDesc` records (`<16I`, `addr_space_cfg` opcode
  `TILE`/`OP_SET_BASE`/`OP_NOP_FENCE` and per-slot `AddrSpaceID` bindings: input=INPUT(3),
  weights=WEIGHTS(1), epi=LUT(6), params=AUX_KV(5), arena=ARENA(2), output=OUTPUT(4)). Operand
  words `in_base`/`weight_base`/`epi_base`/`out_base` (and `in2_base`/`in2_stride`) are zero
  placeholders patched by 32-bit `BASE_PLUS_OFFSET` relocations relative to per-slot base-window
  offsets (`bo_bases`, default 0; 32-bit overflow rejected). Optional `OP_SET_BASE` width-64
  pseudo-descriptor templates are supported and ordered before dependent tiles; the C loader and
  mock CommandRing probe cover both width32 and width64 binding/apply; Phase 7 kernel UAPI ABI
  v3 graph-create v2 additionally binds address-free TILE/OP_SET_BASE/NOP templates through
  structural width32/width64 reloc records with kernel-resolved BO bases. Tile order is frozen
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
  `python3 test/golden/freeze_corpus.py --refreeze` in a dedicated commit (running without
  `--refreeze` refuses to write and exits non-zero). Phase 4 historically re-froze provenance
  (`package_abi_version=6`, new oracle source SHA); the Phase 6 grouped `IM2COL_NEEDED` refreeze
  (`44a003d4…`) and later post-Phase-7 hardening refreeze (`1ebb6ee5…`; mixed ONCHIP/DDR slot-6,
  padded `FLATTEN_RESHAPE`) are **superseded historical single-file `oracle.source_sha256`
  values**, not current manifest provenance. Current provenance is multi-file: Phase 3 P3.S1
  split the oracle into `compiler/emulator.py` + private `compiler/emulator_math.py`;
  `manifest.json` records `oracle.source_path` (`compiler/emulator.py`), `oracle.source_paths`
  (`compiler/emulator.py`, `compiler/emulator_math.py`), per-file `oracle.source_files` SHA-256
  entries (`fe91be59…` / `dd66d838…`), and composite `oracle.source_sha256` (`9519848f…`,
  SHA-256 over each declared path + NUL + file bytes + NUL in order; P8.S2 refreshed the
  emulator source provenance for generated-constants-only consumption). All frozen `.bin` bytes
  stayed unchanged; `test_golden_corpus`/`test_oracle_independence` validate the manifest
  source_path/source_paths/source_files/composite hash provenance plus tamper negatives.
- Boundary/ownership/operator lint rules live in `tools/check_layers.py` and
  `tools/ownership_metrics.py` (never-baselined `OWNERSHIP_RULES`, `OPERATOR_METADATA_RULES`,
  `CPU_FALLBACK_FREEZE_RULES`, plus phase3A/3B/4/6/legacy/oracle/ABI rules; see
  [`../docs/operator_support.md`](../docs/operator_support.md) §6 and
  [`../docs/software_stack_cleanup_audit.md`](../docs/software_stack_cleanup_audit.md)).
  `OWNERSHIP_MANIFEST` checks owner-group private structs/fields, pointer edges, fixed header
  matrix, shared-header allowlist, session shell, single per-core error/diag owner, runtime
  caller-allocated contract, runner split, representative call chains, validator submodules, and
  operator metadata. Key contracts: five-owner split execution core
  (`litenpu_exec_{core,io,shape_cache,async,error}.c`) with opaque `litenpu_exec_core.h`,
  declaration-only `litenpu_exec_core_internal.h` (only the five owners), core-private
  `litenpu_exec_core_private.h`, per-owner private headers, and `litenpu_model_internal.h`
  (model owner only); thin Session/Context shells (`litenpu_session.c`/`.h` only;
  `litenpu_session_internal.h` deleted) with fields `{core, owns_heap_struct, static_slot}`;
  unique public `char last_error[` in `struct litenpu_exec_error_state`
  (`litenpu_exec_error_internal.h`) with no public `litenpu_load_diag_t` copies and single
  converter `litenpu_exec_error_load_diag_convert()`; complete caller-allocated
  `litenpu_rt_sync_state_t`/`litenpu_rt_model_t`/`litenpu_rt_workspace_t` in
  `litenpu_runtime.h` with 88 narrow accessors/mutators and accessor-only probes
  (`runtime_probe_direct_field_access` scans `test/test_*.py`/`test/profiling/**/*.py` excluding
  the guard fixture suite); runner split `litenpu_runner.c`/`_io`/`_templates`/`_kg`/`_async`/`_rows`
  with declaration-only `litenpu_runner_internal.h` (runner modules + `litenpu_exec_{core,io,async}.c`)
  and owner-only declaration-only `litenpu_runner_private.h`; single runner graph-handle owner,
  kernel shared reloc/binding authority `litenpu_reloc_binding.c/.h`, narrow scheduler lifecycle
  APIs in `npu_queue.c`, raw UAPI reloc forwarding in `backend_npu_dev.c`, and five-file
  validator split behind declaration-only owner-only `litenpu_plan_validator_internal.h` with
  shared `_validator_sources()`.
  `tools/ownership_metrics.py --stage <id>` supports legal stages `P5.S2`/`P5.S3`/`P5.S4`/`P5`,
  `P6.S1`–`P6.S4`/`P6`, `P7.S1`–`P7.S3`/`P7`, `P8.S1`–`P8.S9`/`P8`, `P10.S1`/`P10.S2`/`P10`
  (`P5.S1`/unknown rc=2; threshold failure writes JSON rc=1); the full 15-key active set applies
  at `P8.S8`/`P8.S9`/`P8`/`P10.S1`/`P10.S2`/`P10` (`threshold_failures=[]`, `violations=[]`,
  `pending_legacy=[]`, 12/12 complete representative chains, `max_public_to_leaf_hops<=3`,
  `direct_bypass_calls=0`). Phase 3B/4 removal/URI/v5 guards (`test_v6_only_package.py`,
  `test_abi_compat.py`), `oracle_shared_math_symbol` (emulator/emulator_math allowlisted pure
  constants/types only), generated-contract exemptions, and CPU-fallback freeze 3-way parity
  remain active. Baseline `tools/architecture_baseline.json` holds 22 narrow entries; current
  tree checks log `check_layers.py` `PASS: findings=98 baselined=98 non_baselined=0` and
  `gen_contracts.py --check` `Contract check OK`.
- **P10.S1 test/guard consolidation:** canonical cached real-repo `check_layers` gate in
  `test_architecture_boundaries.py` (plus one CLI smoke); cheap baseline/synthetic checks in
  `test_p3a_boundary_rules.py`/`test_phase6_lint_rules.py`/`test_perf_structures.py`;
  `test/harness/contract_literals.py` pure-data shared literals; ownership/operator real-repo
  test-local caches; explicit targets-contract dependency skip/warn/fail policy
  (`test_targets_contract.py`); shared C comment/string stripper reuse. Exact kept/removed items
  and reasons are in [`../docs/software_stack_cleanup_audit.md`](../docs/software_stack_cleanup_audit.md);
  current-tree `check_layers.py` remains 98/98/0 with 22 baseline entries and 193 root
  `test/test_*.py` files.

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
`software/pcie_boot_rom/`. Board/hardware verification is out of scope and not claimed.

---

## 4. Guide for Phase `Stage B` Verification Subagents

Every Phase's independent **Stage B Verification Subagent** should reuse and extend `test.harness` rather than writing ad-hoc C ctypes bridges, RTL testbenches, or loaders from scratch.

### 4.1 Calling Parameterized Network Builders & Custom Dimensions in Python
`test/harness/models.py` re-exports the fluent ONNX QDQ/W4A8 builders (`OnnxQDQGraphBuilder`) and parametric architecture factories implemented in the non-test shared module `litenpu.model_builders` (same names and `ModelSpec` catalog) covering arbitrary dimensions (`M=1, 7, 29`, `C=3, 24, 40`, `S=50, 197`, `K=1024`, wide spatial `H/W`, multi-block depth). The MNIST trainer/exporter and dataset helpers live in the canonical fixture package `litenpu.bench.fixtures.mnist` (`bench/fixtures/mnist/train_export.py` and `bench/fixtures/mnist/dataset.py`), runnable via `python3 -m litenpu.bench.fixtures.mnist.train_export` or the direct script; there are no root-level `litenpu.mnist_demo` / `litenpu.mnist_dataset` modules. `model_builders.py` no longer top-level imports or re-exports the MNIST trainer; it only lazily uses the fixture for the MNIST CNN `ModelSpec`:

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
