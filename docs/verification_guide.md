# Verification Guide

LiteNPU targets **bit-exact equivalence** across the verification stack: for any supported operator and feature set, the Graph IR reference (`ir`), the independent v6 `GoldenTileEmulator` (`emulator`), and the v6 mechanical ExecutionPlan runtime (`mockplan`) should produce byte-identical quantized outputs (0 ULP, not a float tolerance). Phase 5 adds production C runtime/context/executor/scheduler host-mock verification paths (§4); Phase 6 adds thin-adapter, capability-consistency, generated-descriptor-contract, single-emitter, lint-rule, direct-IO/allocation-reuse, quant/CPU-fallback, and HW-im2col/grouped-scratch verification paths (§4.1); Phase 7 adds generator/loader/emitter/boot-ROM contract, kernel table-driven parity/UAPI/graph-cache, MF-22/23/24/25 runtime/backend/baremetal/demo suites and the split-verification evidence registry workflow (§4.2); Phase 8 adds the shared descriptor layout helper, generated op/wire/operator metadata contracts (`spec/ops.json`), five-module validator ownership, P8.S7 `compiler/operators.py` consumer migration plus `test/test_operator_registry.py` parity/tamper/negative coverage, P8.S8 `operator_metadata_manual_mirror` manual-mirror guard/allowlists/docs and 15-key metric activation, and P8.S9 docs/index closure (Phase 8 was committed at `b785924`; Phase 9 P9.S1, P9.S2 and P9.S3 implementations are complete in the working tree (Phase 9 exit V-STATIC-P9/V-SIM-P9/PERF-P9 and commit pending; no Phase 9 commit claimed)). RTL and board verification follow in later phases, with **final board verification planned for Phase 8** and not claimed by this document or any pre-Phase-8 test.

> **Current P9.S3 working-tree status (Phase 8 complete and committed at `b785924`; P9.S1, P9.S2 and P9.S3 implementations in the working tree: shared adapter pure IO helper, non-test model/MNIST/CSR helpers with test-harness/bench-fixture re-exports, public `derive_dtypes_for_features`, canonical 23-field `hw_config` manifest via `HW_CONFIG_MANIFEST_KEYS`/`serialize_hw_config_manifest` with mapping-driven loader (legacy manifest/CSR aliases preserved, unknown keys ignored, malformed inputs rejected), and both `production_test_import` baseline exceptions removed -> 22 baseline entries, boot-ROM HAL requantization reuse (`litenpu_requantize_scalar`) plus CSR-offset/ABI-macro/requant/boot-magic/BAR parity tests, `check_layers.py` PASS findings=98 baselined=98 non_baselined=0; Phase 9 P9.S3 complete in the working tree; Phase 9 exit and commit pending; no Phase 9 commit claimed; Phase 7 baseline independently verified PASS — `V-STATIC-P7` `build/refactor/verify/P7/static/report.md` and split reports under `build/refactor/verify/P7/static/`; `V-SIM-P7` `build/refactor/verify/P7/sim/report.md` and split reports under `build/refactor/verify/P7/sim/`: 169 fresh test-runs (51 contract + 64 kernel-uapi + 32 runtime-cache + 22 baremetal-queue), 0 failures/errors/executed skips, 4 reused-with-hash suites in `.contract`; host-only verification — no board/hardware test performed, ORCH post-P7 hardware test pending/separate, board timing remains Phase 8 `V-HW-FINAL`; no Phase 7 commit hash claimed):** Phase 0/1/2/3A/3B are committed (`899b0ec`/`126679b`/`1b68961`/`1cbdef5`/`3696a2a`); Phase 5 is committed at `0e4b5da` and independently verified PASS (`V-STATIC-P5` `build/refactor/verify/P5/static/report.md`, `V-SIM-P5` `build/refactor/verify/P5/sim/report.md`); Phase 6 was independently verified PASS at its exit (`V-STATIC-P6` `build/refactor/verify/P6/static/report.md`, `V-SIM-P6` `build/refactor/verify/P6/sim/report.md`: 48 suite-runs/47 distinct modules, 350 test-runs/344 distinct tests, 0 failures/errors/skips; no Phase 6 commit hash claimed). Phase 7 implementation (retained in the committed tree) adds: generator structural invariants and dynamic capability features from `spec/plan_contract.json` with `align_semantics: metadata_only` (hardcoded `_HWD_FEATURE_NAMES` removed; generated Python/C artifacts refreshed; templates/golden unchanged); loader Option A production context (`lp_plan_validate_v6_package_ctx()`/`lp_pkg_load_and_validate_ctx()`) evaluating every template with generated full-config rules and deterministic error mapping while structural-only validation is available by clearing `LP_PLAN_VALIDATION_FLAG_CHECK_DESC_CONFIG`; compiler emitter final `evaluate_descriptor(check_config=True)` self-check (`EMITTED_DESCRIPTOR_CONTRACT`, emitted bytes unchanged) and read-only boot-ROM contract-parity tests; kernel table-driven generated full-config validator with the legacy lint exemption removed (`_KERNEL_LEGACY_OP_BRANCH_EXEMPTIONS` empty; 107-case/307-row Python/C/kernel/mock parity matrix, 301 mock rows + 6 documented uint8-caps overflow skips); kernel UAPI ABI v3 + graph-create v2 structural relocs and address-free TILE/OP_SET_BASE/OP_NOP_FENCE binding (v1 remains TILE-only/zero-reloc reject), `NPU_BATCH_SPREAD` removed/reserved-rejected (`-EOPNOTSUPP`; unknown `-EINVAL`), `GROUP_WAIT` mapped to `NPU_BATCH_GROUP_FENCE`, kernel graph handle cache/lifecycle (warm create once, destroy/stale invalidation, 0 leaks); MF-22 kernel inline fence/allocation reduction + exact/coalesced range `BO_SYNC` + `wait_seq`/IRQ/10 ms wait slice preserved and bounded W=4 runtime kernel batch group submission (one `submit_batch_ext`/one group wait per chunk, in-place workspace root grow keeps 3 root BOs, warm heap/BO alloc 0, 5-item 4+1 chunks, bounded staged cold allocations 3 calls/1280 B, serial W=1 fallback without `submit_batch_ext`); MF-23 backend batch scratch reuse (warm alloc 0), hash BO lookup (2048 BOs ~1.16–1.21 probes/lookup), zero-size `BO_SYNC` skip, per-BO lifecycle unchanged at 3 ioctls + 1 mmap (`BO_MAP` retained for UAPI-safe mmap offset, disclosed), runtime/session metrics/rollback; MF-24 baremetal range-aware cache with full-flush fallback (reference LiteX VexRiscv exposes no range D-cache APIs) and optional L2 range/`flush_l2_cache`; MF-25 demo/baremetal 64B stride/BO, range sync, L2 policy, POST gate and multi-IO fixes. Measured host/mock §5.7 targets: pure 1-seg 3 sync runs 13 ioctl-class (1 graph create+3 submit+3 wait+6 sync; baseline 15), hybrid 3-seg 3 runs 39 (3+9+9+18; baseline 45), 3-item batch cold core 9 / warm 8; real-backend cold total 19 includes disclosed one-time workspace-slice grow (+10: 3 `BO_CREATE`+3 `BO_MAP`+3 `BO_DESTROY`+1 `QUERY_DEVICE`, 3 mmap; warm <=9) and one-time backend heap allocations (`backend_heap_alloc=6`: pre-P7.S1 historical 5 `graph_create` temp arrays + 1 batch scratch (P7.S1 removed graph-create temp arrays); warm 0); model BOs 3 shared across contexts (delta 0), workspace 3 roots/context, 0 leaks, explicit range `BO_SYNC` (0 full-BO/zero-size sentinel); board timing remains Phase 8 `V-HW-FINAL`. The tree has **117 root `test/test_*.py` files** (13 Phase 7 suites, 11 later performance/hardening suites, 2 Phase 2 validator/loader suites, and the P8.S7/P8.S8 `test_operator_registry.py` operator-registry parity/manual-mirror suite listed in `test/README.md`); `test/test_v4_mf01_runner_baking.py` has a minimal test-only correction for direct-BO binding-setup `OP_SET_BASE` mock cycles (0-ULP/stats assertions unchanged; fresh PASS in `V-SIM-P7` runtime-cache, superseding the earlier W6 log). Split-verification evidence registry: `build/refactor/P7/EVIDENCE_REGISTRY.md`. Per user directive, `doc/` was left untouched and excluded from this docs pass. This guide adds the Phase 7 test/verification commands and evidence-registry reuse workflow in §2/§4.2; RTL/board verification remains Phase 8 `V-HW-FINAL` (no board/hardware test performed in Phase 7 verification; ORCH post-P7 hardware test pending/separate).
>
> **Phase 5 historical baseline (committed at `0e4b5da`; independently verified PASS — `V-STATIC-P5` `build/refactor/verify/P5/static/report.md`, `V-SIM-P5` `build/refactor/verify/P5/sim/report.md`):** Phase 5 implements the production v6 runtime execution path in `driver/`: mechanical serial `ExecutionPlan` executor, runner sync/async/batch/baking/static descriptors, public `litenpu_context_*` execution contexts (session as 1-context sugar), immutable shared model-owned BOs and per-context workspace admission/isolation, BO pin/free `LITENPU_ERR_BUSY` lifecycle, exact workspace range sync, fused FP32 input layout+quant/output dequant+layout staging, per-core ONCHIP affinity/reservation/binding/reclaim, explicit pool/config/registry interfaces, and scheduler deferred cancel/priority/cap/reset/watchdog wiring; all non-legacy runtime layout/stride/tail/weight/tile/group geometry lives in approved `lp_layout_*` modules with the `litenpu_exec_io.c` user-tensor boundary (split execution-core IO owner). The Phase 5 static-verification fixes and local logs remain under `build/refactor/P5/` (implementation evidence); Phase 5 is committed at `0e4b5da`.
>
> **Phase 4 historical baseline (recorded at Phase 4 exit):** Phase 0/1/2/3A/3B were committed (`899b0ec`/`126679b`/`1b68961`/`1cbdef5`/`3696a2a`). The Phase 4 v6-only compiler/loader implementation was independently verified at Phase 4 exit: `V-STATIC-P4` PASS (`build/refactor/verify/P4/static/report_r2.md`, original `report.md`) and `V-SIM-P4` PASS (`build/refactor/verify/P4/sim/report_r2.md` and `report_r3.md`, original `report.md`; full 41/41 3-tier sweep, required-5/W4 proxies, C mock CommandRing 0-ULP, plan budget, build matrix; 63 test files, one documented opt-in skip; no board tests/no large `migen.sim`). Those reports cover the Phase 4 tree only, not Phase 5/6 changes. The reusable host harness registers exactly three canonical tiers: **`ir`**, **`emulator`**, and **`mockplan`**; all operate on v6-only packages (v4/v5/unknown cleanly rejected with `LITENPU_ERR_BAD_ABI`). Former hardware/software harness tiers were removed. Clean-build bitstreams and `.pkg.bin` packages have no compatibility with pre-3B artifacts.

This guide covers the canonical host verification tiers, the Phase 5 runtime/mock verification paths, the Phase 6 adapter/contract/runtime verification paths, the Phase 7 verification paths (independently verified PASS, host-only — no board/hardware test performed; ORCH post-P7 hardware test pending/separate), how the [model-matrix suite](../test/model_matrix/README.md) fits in, and the boundary before Phase 8 board verification.

**P8.S9 docs/index closure (committed at `b785924`):** P8.S1–P8.S9 implementation stages were completed and committed at `b785924`; P8.S9 docs/index closure reconciles all tracked docs/README/AGENTS with the single operator-metadata source `spec/ops.json` + 9 generated artifacts (`GENERATED_RELS=9`) queried via thin pure-query `compiler/operators.py` (32 canonical ops/33 `OpType.__members__` with `SOFTMAX -> SOFTMAX_FP32`; 86 detailed ONNX ops; `DequantizeLinear` sole `dispatch=false` exception with `dispatch_note`, handled by the `OnnxFrontendContext` prepass/constant-expression path and no `_NODE_DISPATCH` handler), the zero-baseline `operator_metadata_manual_mirror` guard (`OPERATOR_METADATA_RULES`, exact 7 `OPERATOR_METADATA_EXEMPT_SYMBOLS`, spec-derived `BOUNDARY_PASS_LAYER_OPS` not exempt, descriptor-opcode aliases `LITENPU_OP_SET_BASE`/`LITENPU_OP_NOP_FENCE`), the frozen C CPU fallback surface (30 / 27 / 30 / 28 / 6) with new-operator intake only via `compiler/onnx_frontend/` + `compiler/passes/*` composing existing primitives, and the P5/P6 fixed header matrix (five execution-core owner `.c` files, opaque `litenpu_exec_core.h`, declaration-only `litenpu_exec_core_internal.h`/`litenpu_runner_internal.h`/`litenpu_plan_validator_internal.h`, owner-only layout `litenpu_model_internal.h` (`litenpu_model.c` only), owner-only private headers), runtime caller-allocated complete types in `litenpu_runtime.h` with narrow accessor/mutator-only access, single per-core error/diag owner policy, P5–P8 ownership guards/scanners in `tools/check_layers.py`, `tools/ownership_metrics.py --stage <id>` grammar (legal IDs exactly `P5.S2`/`P5.S3`/`P5.S4`/`P5`, `P6.S1`/`P6.S2`/`P6.S3`/`P6.S4`/`P6`, `P7.S1`/`P7.S2`/`P7.S3`/`P7`, `P8.S1`–`P8.S9`/`P8`, `P10.S1`/`P10.S2`/`P10`; `P5.S1`/unknown exits rc=2; threshold failure still writes JSON and exits rc=1; 15-key active set at `P8.S8`/`P8.S9`/`P8`/`P10.S1`/`P10.S2`/`P10`), and `test/test_ownership_rules.py` + `test/test_operator_registry.py` indexes. Explicit non-goals/deferred (future independent ADR under `doc/adr/` + explicit user approval required): operator recipe split (`compiler/ops/*`, OE2), generic versioned `OpRecord`/`ComputePayload` envelope or schema bump (OE1), L3/L4 new hardware-primitive governance (OE3), dynamic plugins/hooks/callback tables or function-pointer dispatch, new `LITENPU_OP_*`/C CPU fallback ops, and opaque runtime creation APIs/mandatory heap allocation. P8.S9 changes docs only (no production/tools/tests/spec/generated/RTL/targets/v6 schema or ABI changes) and cleans stale current-state references; Phase 8 was committed at `b785924`; Phase 9 P9.S1, P9.S2 and P9.S3 implementations are complete in the working tree (Phase 9 exit V-STATIC-P9/V-SIM-P9/PERF-P9 and commit pending; no Phase 9 commit claimed).

---

## 1. Verification tiers

| Tier | What runs | Requires | Cost | Best for |
|---|---|---|---|---|
| `ir` | Pure-Python Graph IR evaluator (`evaluate_graph_ir`) | Python + ONNX | seconds | Golden reference for all other tiers |
| `emulator` | `GoldenTileEmulator` — clean-room v6 package reader/executor (`compiler/emulator.py` + private `compiler/emulator_math.py`; bytes-only API) | Python | seconds–minutes | v6 package/oracle checks, lowering bugs, feature gating |
| `mockplan` | v6 mechanical ExecutionPlan mock/host runtime (`test/harness/mock_plan_runtime.py`: LCP2/OpRecord/V6IoRecord, real 64B templates/relocs/tile-loop) | Python | seconds–minutes | Full v6 plan emission/execution contract checks, required/W4 proxies, relocation and mock stage replay |

- **`mockplan` scope caveat:** the `mockplan` tier is the v6 mechanical ExecutionPlan mock/host runtime. It is not the host C backend/runtime; the Phase 5 C runtime path is covered separately by host C probes over opt-in `mock://` (§4). `mockplan` implements full CPU/layout opcode coverage including `CONV_TRANSPOSE2D`, `RESIZE_BILINEAR`, `GROUPNORM`, `WHERE_SELECT`, `PRELU`, and standalone `QUANTIZE_INPUT`/`DEQUANTIZE_OUTPUT`; truly unknown/unsupported opcodes fail loudly (`MockPlanUnsupportedError`) rather than silently skipping. Required model-matrix proxies (`resnet18`, `mobilenetv3_small`, `bert_base`, `vit_b16`, `yolov8n_w4`) and W4 proxies passed 3-tier 0-ULP in Phase 4 implementation logs, and the **full 41-row catalog 3-tier sweep passed 41/41 (failed_models=0, checked_bytes=37404, 0-ULP)** in `build/refactor/P4/WP5C/full/report.json`; independent verification passed at Phase 4 exit (`V-STATIC-P4` zero remaining defects `build/refactor/verify/P4/static/report_r2.md`; `V-SIM-P4` PASS `build/refactor/verify/P4/sim/report_r2.md`/`report_r3.md`; historical Phase 4 record only; no commit hash claimed here). Phase 5 is independently verified PASS (`V-STATIC-P5` `build/refactor/verify/P5/static/report.md`; `V-SIM-P5` `build/refactor/verify/P5/sim/report.md`; Phase 5 committed at `0e4b5da`). Its stage/wave replay is deterministic mock replay, not a hardware overlap or pipelining claim (`mock_only=True`, `hardware_overlap_measured=False`).
- `--tiers all` is rejected; pass explicit canonical tiers. At least two tiers are required for 0-ULP comparison.
- Every requested tier is checked against the first requested tier using `assert_0ulp_byte_exact()`, which requires matching dtype, element count, and zero byte differences.
- Hardware-independent contract checks and directed RTL unit checks live in the canonical `unittest` suite (see [`test/README.md`](../test/README.md)); the reusable harness itself exposes only the three canonical host tiers above.

---

## 2. Common commands

```sh
source env.sh

# Canonical unit/regression suite (ABI, compiler, RTL, runtime, SoC, E2E matrix)
python3 -m unittest discover -s test -v

# Broad host 2-tier sweep (IR Reference == GoldenTileEmulator)
python3 test/verify_harness.py \
  --tiers ir,emulator \
  --scales all \
  --distributions all \
  --work-dir build/harness_sw

# Canonical 3-tier v6 minimal vertical slice (v6 package + mechanical mockplan runtime, 0-ULP)
python3 test/verify_harness.py \
  --tiers ir,emulator,mockplan \
  --models micro_gemm_odd_m1 \
  --distributions uniform,boundary \
  --work-dir build/harness_mockplan

# Required model-matrix proxies on all 3 canonical v6 tiers (0-ULP)
python3 test/verify_harness.py \
  --tiers ir,emulator,mockplan \
  --models resnet18,mobilenetv3_small,bert_base,vit_b16,yolov8n_w4 \
  --distributions uniform,boundary \
  --work-dir build/harness_v6_models

# Feature-compatibility matrix (v6 compile + feature coverage + minimality + gating + 0-ULP)
python3 test/model_matrix/run_matrix.py \
  --tiers ir,emulator,mockplan \
  --work-dir build/model_matrix \
  --out-json build/model_matrix/report.json

# Phase 5 production C runtime host-mock suites (fresh probes over mock:// + v6 fixtures)
python3 -m unittest \
  test.test_plan_executor_serial \
  test.test_context_concurrency \
  test.test_runtime_scheduler \
  test.test_model_residency \
  test.test_bo_pin_lifecycle \
  test.test_runtime_pool_config \
  test.test_onchip_reservation \
  test.test_mixed_onchip_slot_fallback \
  test.test_runner_destroy_dma_coherent \
  test.test_kernel_profile_consistency \
  test.test_runner_row_resolution \
  test.test_executor_boundary_sync \
  test.test_layout_runtime_residuals -v

# Phase 6 adapter / contract / runtime suites (historical Phase 6 verification PASS:
# V-STATIC-P6 build/refactor/verify/P6/static/report.md,
# V-SIM-P6 build/refactor/verify/P6/sim/report.md)
python3 -m unittest \
  test.test_adapter_io_limits \
  test.test_cpu_fallback_packed_weights \
  test.test_descriptor_contract_gen \
  test.test_grouped_im2col_plan_parity \
  test.test_hw_im2col_prepass \
  test.test_partitioner_capability_rules \
  test.test_phase6_lint_rules \
  test.test_phase6_three_way_consistency \
  test.test_quant_layout_parity \
  test.test_runtime_alloc_reuse \
  test.test_runtime_direct_io_zero_copy -v

# Phase 7 host-only suites (independently verified PASS:
# build/refactor/verify/P7/static/report.md and build/refactor/verify/P7/sim/report.md;
# split-verification evidence registry: build/refactor/P7/EVIDENCE_REGISTRY.md)
python3 -m unittest \
  test.test_boot_rom_contract_parity \
  test.test_emitter_full_config_gate \
  test.test_loader_validation_context \
  test.test_kernel_validator_parity_matrix \
  test.test_kernel_graph_reloc_binding \
  test.test_kernel_graph_cache \
  test.test_batch_flags_spread_group \
  test.test_batch_group_submission \
  test.test_mf22_kernel_queue \
  test.test_mf23_backend_kernel \
  test.test_mf23_runtime_session \
  test.test_baremetal_range_cache \
  test.test_baremetal_demo_mf25 -v

# Descriptor/plan contract generator freshness check and boundary lint
python3 tools/gen_contracts.py --check
python3 tools/check_layers.py

# P5.S2+/P6.S1+/P6.S2+/P6.S3+ ownership rules and deterministic ownership/complexity metrics gate
# (P5.S2 two metrics; P5.S3 adds session_shell_violations=0; P5.S4/P5 activates
# single-error/diag owner + last_error count + hop baseline/representative chains;
# P6.S1 activates runner split include-direction/restricted-header edges;
# P6.S2 activates runtime/runner/executor/liveness/layout/plan_cache/bo/backend/cmd_builder/
# cpu_fallback/diag_* owner-group fields + runtime contract; P6.S3 adds active
# runtime_probe_direct_field_accesses=0 for test/profiling embedded-C probes;
# scheduler/kernel_core/kernel_bus groups activate at P7.S2)
python3 tools/ownership_metrics.py --stage P5.S4 \
  --out "${LITENPU_BUILD_DIR:-build}/refactor/swstack2/P5/S4/static/ownership_metrics.json"
python3 tools/ownership_metrics.py --stage P5 \
  --out "${LITENPU_BUILD_DIR:-build}/refactor/swstack2/P5/static/ownership_metrics.json"
python3 tools/ownership_metrics.py --stage P6.S1 \
  --out "${LITENPU_BUILD_DIR:-build}/refactor/swstack2/P6/S1/static/ownership_metrics.json"
python3 tools/ownership_metrics.py --stage P6.S2 \
  --out "${LITENPU_BUILD_DIR:-build}/refactor/swstack2/P6/S2/static/ownership_metrics.json"
python3 tools/ownership_metrics.py --stage P6.S3 \
  --out "${LITENPU_BUILD_DIR:-build}/refactor/swstack2/P6/S3/static/ownership_metrics.json"
python3 tools/ownership_metrics.py --stage P6.S4 \
  --out "${LITENPU_BUILD_DIR:-build}/refactor/swstack2/P6/S4/static/ownership_metrics.json"
python3 tools/ownership_metrics.py --stage P6 \
  --out "${LITENPU_BUILD_DIR:-build}/refactor/swstack2/P6/static/ownership_metrics.json"
python3 tools/ownership_metrics.py --stage P7.S1 \
  --out "${LITENPU_BUILD_DIR:-build}/refactor/swstack2/P7/S1/static/ownership_metrics.json"
python3 tools/ownership_metrics.py --stage P7.S2 \
  --out "${LITENPU_BUILD_DIR:-build}/refactor/swstack2/P7/S2/static/ownership_metrics.json"
python3 tools/ownership_metrics.py --stage P7.S3 \
  --out "${LITENPU_BUILD_DIR:-build}/refactor/swstack2/P7/S3/static/ownership_metrics.json"
python3 tools/ownership_metrics.py --stage P7 \
  --out "${LITENPU_BUILD_DIR:-build}/refactor/swstack2/P7/static/ownership_metrics.json"
python3 tools/ownership_metrics.py --stage P8.S4 \
  --out "${LITENPU_BUILD_DIR:-build}/refactor/swstack2/P8/S4/static/ownership_metrics.json"
python3 tools/ownership_metrics.py --stage P8.S7 \
  --out "${LITENPU_BUILD_DIR:-build}/refactor/swstack2/P8/S7/static/ownership_metrics.json"
python3 tools/ownership_metrics.py --stage P8.S8 \
  --out "${LITENPU_BUILD_DIR:-build}/refactor/swstack2/P8/S8/static/ownership_metrics.json"
python3 tools/ownership_metrics.py --stage P8.S9 \
  --out "${LITENPU_BUILD_DIR:-build}/refactor/swstack2/P8/S9/static/ownership_metrics.json"
python3 -m unittest test.test_ownership_rules -v
python3 -m unittest test.test_operator_registry -v

# Build host driver libraries (production and opt-in mock backend)
make -C driver OUT_DIR="${LITENPU_BUILD_DIR:-build}/driver" all
make -C driver OUT_DIR="${LITENPU_BUILD_DIR:-build}/driver_mock" \
  LITENPU_ENABLE_MOCK_BACKEND=1 all
```

All outputs (models, packages, logs, JSON reports) go under `$LITENPU_BUILD_DIR` (default `build/`); the verifier never modifies `--hw-dir`.

### Ownership rules and metrics (P5.S2+ / P6.S1+ / P6.S2+ / P6.S3+ / P6.S4+ / P7.S1+ / P7.S2+ / P7.S3+ / P8.S4+ / P8.S7+ / P8.S8+ / P8.S9+)

`tools/check_layers.py` registers `OWNERSHIP_RULES` = `ownership_private_field_access`, `ownership_include_direction`, `session_shell_ownership`, `single_error_diag_owner_failures`, `runtime_probe_direct_field_access`, `prepared_graph_cross_layer_ptr`, `session_executor_direct_kops`, `graph_handle_owner_violation`, and `validator_submodule_ownership` (never baselined) backed by `OWNERSHIP_MANIFEST` (owner groups, private structs/fields, pointer edges, function return-type edges, fixed execution-core header matrix, shared-header allowlist, restricted private-header matrix, activation stages, P5.S3 session-shell allowlist/struct whitelist, P5.S4 single-error/diag owner contract, P6.S1 runner split owner/header matrix, P6.S2 `runtime_caller_allocated` complete-type/narrow-accessor contract with `readonly_fields` views, P6.S3 `runtime_probe_guard` test/profiling scope/exemptions, P6.S4 representative call-chain entries/tier map and `call_chain_forwarding_wrapper_allowlist`, P7.S3 `kernel_graph_boundary` single-owner scope/rules, P8.S4 `validator_submodule_ownership` with five validator owner groups `validator_main`/`validator_plan`/`validator_reloc`/`validator_payload`/`validator_hardening`, declaration-only owner-only `litenpu_plan_validator_internal.h`, and 9 narrow cross-module APIs). P6.S3 `runtime_probe_direct_field_access` parses embedded C harness strings in Python test/profiling sources under `test/test_*.py` and `test/profiling/**/*.py` (docstrings/comments/C strings excluded; only the guard's own synthetic-fixture suite `test/test_ownership_rules.py` is exempt) with declaration/parameter/cast/alias/chain/accessor-return binding and `*.sync_state->field` dereference detection; full-type declarations/stack/static allocation, accessor calls, and `litenpu_rt_workspace_cfg_t::sync_state` assignment remain allowed. Include-direction and restricted private-header rules apply to all production `driver/**` C/H files, mapped or unmapped (only exact allowed owner `.c` files may include each private header, except explicit `allowed_headers` private-header edges such as `litenpu_runner_private.h -> litenpu_runner_internal.h`; private-header-to-private-header includes are not implicitly allowed). The fixed execution core is split into `litenpu_exec_core.c`, `litenpu_exec_io.c` (user-tensor boundary), `litenpu_exec_shape_cache.c`, `litenpu_exec_async.c`, and `litenpu_exec_error.c` behind opaque `litenpu_exec_core.h`, declaration-only `litenpu_exec_core_internal.h` (only the five core owners), core-private `litenpu_exec_core_private.h`, per-owner `litenpu_exec_{io,shape_cache,async,error}_internal.h`, and `litenpu_model_internal.h` (`litenpu_model.c` only). P6.S1 splits the runner `runner` owner group into `litenpu_runner.c` (lifecycle/init/destroy, host/device helpers, introspection), `litenpu_runner_io.c` (IO/prepack/cache/direct-IO/pinning/copies plus hot IO stats/workspace-sync helpers), `litenpu_runner_templates.c` (templates/reloc/baking), `litenpu_runner_kg.c` (kernel graph cache/CRC/bindings), `litenpu_runner_async.c` (synchronous/async/batch execution orchestration, scratch layout/async slots/batch, hot execution helpers/flag validation), and retained `litenpu_runner_rows.c`; `litenpu_runner_internal.h` is declaration-only (allowed for runner modules plus existing core callers `litenpu_exec_{core,io,async}.c`), and owner-only `litenpu_runner_private.h` is declaration-only type layout (no function bodies/static inline logic/mutable globals; explicit `allowed_headers` edge to `litenpu_runner_internal.h`). All new runner `.c`/`.h` plus prefix `litenpu_runner_` are in kernel forbidden basename/prefix lists; the header body matrix rejects function bodies, static inline logic, and mutable globals (and named struct definitions in strict declaration-only headers). P5.S3 `session_shell_ownership` allows only `driver/common/litenpu_session.c` and `driver/include/internal/litenpu_session.h` for the session prefix (other `litenpu_session*` production files and the deleted `litenpu_session_internal.h` are forbidden), enforces the `struct litenpu_session`/`struct litenpu_context` field whitelist `{core, owns_heap_struct, static_slot}` (manifest fields must match exactly, extra/added fields fail), rejects function-like macros and object-like macros containing fields/calls (only include guards/pure constants), rejects shell `.c` business loops/state caches/error buffers/static storage/direct runner/scheduler/backend calls, enforces context bound IO/batch storage only in `litenpu_exec_io.c`/`litenpu_exec_async.c`, and enforces the necessary `litenpu_session.c` <=150-line limit (not sufficient alone). P5.S4 `single_error_diag_owner_failures` scans `driver/common/**/*.c` + `driver/include/internal/**/*.h` (excluding generated contract headers, tests, comments/strings with continuation-aware logical macro handling): the unique public `char last_error[` storage declaration must be the depth-1 per-core member of `struct litenpu_exec_error_state` in `driver/include/internal/litenpu_exec_error_internal.h` (the same per-core owner struct holds the internal `ctx_last_error[]` buffer and `err_spin`; global/static/by-value `litenpu_exec_error_state_t` objects, non-core pointer fields, context/session/runner/delegate copies, other `*last_error[` buffers, and duplicates fail); context/session/runner/delegate/core must not have public `litenpu_load_diag_t` struct fields/state copies (function args, caller out pointers, and non-static local temporaries are allowed); internal `lp_load_diag_t` state is allowed only as `litenpu_rt_model.load_diag` and `litenpu_rt_workspace.diag` owner fields in `litenpu_runtime.h` (plus the existing `litenpu_rt_workspace_cfg_t::diag_out` caller out pointer) with const read-only getters; `litenpu_exec_error.c` must define exactly one non-static pure conversion helper (`litenpu_exec_error_load_diag_convert`) taking a caller `litenpu_load_diag_t *out` and `const lp_load_diag_t *in`, with wrong-file/static/duplicate helpers, static public-diag helpers outside the owner, typedef/macro aliases, and multiline macro wrappers rejected. `tools/ownership_metrics.py --stage <id> --out <json>` emits deterministic, timestamp-free JSON with fixed keys (`schema_version`, `stage`, `base_commit`, `head_commit`, `active_metrics`, `active_thresholds`, `metrics`, `violations`, `include_closure_violations`, `call_chains`, `max_public_to_leaf_hops`, `direct_bypass_calls`, `unresolved_calls`, `pending_legacy`, `threshold_failures`). `--stage P5.S2` activates `ownership_include_direction=0` and `cross_layer_private_field_accesses=0`; `--stage P5.S3` adds `session_shell_violations=0` (active/threshold/violations unchanged at earlier stages); `--stage P5.S4` and phase-exit `--stage P5` activate `single_error_diag_owner_failures=0`, `last_error_storage_declarations==1` (exact-count check; metrics also exposes `single_error_diag_owner_conversion_helpers`), `call_chain_max_hops<=3` with recorded `call_chain_hop_baseline=3` (not increased), `direct_bypass_calls=0`, and `representative_call_chains_incomplete=0` alongside the P5.S3 metrics. `--stage P6.S1` keeps those P5 metrics active and adds the runner split include-direction/restricted-header matrix edges (runtime/runner private field thresholds stay informational `pending_legacy` until `--stage P6.S2`). `--stage P6.S2` keeps the same active metric keys/thresholds and activates the `runtime`/`runner`/`executor`/`liveness`/`layout`/`plan_cache`/`bo`/`backend`/`cmd_builder`/`cpu_fallback`/`diag_*` owner-group field rules (P7.S2 activates scheduler/kernel_core/kernel_bus groups and kernel-restricted device/core-state/session/context fields; scheduler pending_legacy is cleared) so non-owner direct mutable-private accesses to runner/workspace/runtime fields must be zero, adds `runtime_caller_allocated` to `OWNERSHIP_MANIFEST` (`runtime` owner group `litenpu_runtime.c`/`litenpu_runtime_diag.c`; `litenpu_rt_sync_state_t`/`litenpu_rt_model_t`/`litenpu_rt_workspace_t` complete definitions stay in shared internal `litenpu_runtime.h`; 88 required accessor/mutator declarations/definitions verified by `ownership_runtime_caller_allocated_contract_failures`; readonly views vs owner-private mutable fields), reports informational `metrics.runtime_caller_allocated_contract_failures`, and binds direct/value/deref/cast/alias/chained/accessor-return field accesses by module-level type binding while `litenpu_runtime.h` stays include-allowed. `--stage P6.S3` completes the runtime/workspace/model/sync probe migration and activates `runtime_probe_direct_field_accesses=0` in addition to all P5/P6.S2 thresholds (`runtime_caller_allocated_contract_failures=0` remains informational; runtime/workspace `pending_legacy=[]`); P6.S2 keeps its original active metric keys/thresholds unchanged. `--stage P6.S4`/`--stage P6` enforce the same 9-key P6 metric set and the final representative call-chain audit: public `litenpu_context_*`/`litenpu_session_*` entries resolve through Tier1 execution core (`litenpu_exec_*.c`) into Tier2 runner/executor/scheduler/runtime helpers and a Tier3 `backend_ops`/backend leaf, with `max_public_to_leaf_hops<=3` (recorded baseline 3), `direct_bypass_calls=0`, all 12 representative `call_chains[].complete=true`, and representative `unresolved_calls=[]`. Any unresolved non-ops/external symbol on the selected representative chain records `unresolved_calls` and fails `call_chain_incomplete:<entry>`; non-representative auxiliary unknown symbols remain informational only. The call-graph scanner resolves header-defined helpers (static inline and shared implementation headers), calls inside conditions/parenthesized expressions, and skips indirect function-pointer calls; `ownership_forwarding_only_wrapper_findings()` plus `OWNERSHIP_MANIFEST["call_chain_forwarding_wrapper_allowlist"]` rejects new forwarding-only wrappers on representative chains (existing same-tier adapter wrappers are explicitly allowlisted). Kernel graph-handle ownership is unified in the runner (`litenpu_runner_kernel_graph_bind_request`/`commit_prepared`/`invalidate_active`; prepared-graph/handle fields are never directly dereferenced by core/entry), and `test_ownership_rules.py` covers P6.S4 synthetic hop>3, incomplete/unresolved-representative, direct-bypass, auxiliary-info, scanner-regression, and forwarding-wrapper cases. P7.S1 adds no new ownership metric keys: `--stage P7.S1` retains the 9-key P6 active set/thresholds and passes rc=0/`threshold_failures=[]`; `--stage P7.S2` activates scheduler/kernel_core/kernel_bus groups and kernel-restricted scheduler/device/session/context fields with `pending_legacy=[]`; P7.S3 activates `prepared_graph_cross_layer_ptrs=0`/`session_executor_direct_kops=0`/`graph_handle_owner_violations=0` (12-key P7.S3/P7 active set), while P8.S4 activates `validator_submodule_violations=0` (13-key active set), P8.S7 activates `operator_registry_parity_failures=0` (14-key active set), P8.S8 activates `operator_metadata_manual_mirror_findings=0` (15-key active set) from the zero-baseline `operator_metadata_manual_mirror` guard, and P8/P10 are fully active with that 15-key set. P7.S1's shared `reloc_binding` owner group registers `driver/common/litenpu_reloc_binding.c` + shared header `litenpu_reloc_binding.h` (kernel shared subset, known source, manifest `reloc_binding_helper`) and is enforced by `test/test_reloc_contract.py` contract/static-authority tests, `test_kernel_graph_reloc_binding.py` kernel space-access derivation parity, `test_kernel_validator_parity_matrix.py`, `test_batch_flags_spread_group.py`, and `test/test_ownership_rules.py`. P8.S4 activates `validator_submodule_violations=0` from the shared `validator_submodule_ownership` scanner; P8.S4–S6 use the 13-key active set, P8.S7 activates `operator_registry_parity_failures=0` (14-key active set) from the real operator-registry parity scanner, P8.S8 activates `operator_metadata_manual_mirror_findings=0` (15-key active set) from the zero-baseline `operator_metadata_manual_mirror` guard, and P8/P10 are fully active with that 15-key set.

**P8.S7/P8.S8 operator metadata registry + manual-mirror guard:** `spec/ops.json` plus its 9 generated artifacts (`GENERATED_RELS=9`) are the single operator-metadata source queried through thin `compiler/operators.py` (32 canonical ops/33 `OpType.__members__` with `SOFTMAX -> SOFTMAX_FP32`; 86 detailed ONNX ops with `DequantizeLinear` the sole `dispatch=false`/`dispatch_note` prepass/constant-expression exception, not a handler; no numeric opcode copies in `spec/ops.json`); `compiler/capabilities.py`/`compiler/compiler_diagnostics.py`/`compiler/onnx_frontend/utils.py`/`compiler/frontend_onnx.py` and the C validator/liveness consumers derive from the generated registry, `BOUNDARY_PASS_LAYER_OPS` derives from spec `boundary_passthrough` (not exempt), and `compiler/operators.py` stays pure-query (no literals/callbacks/hooks). The zero-baseline `operator_metadata_manual_mirror` rule (`OPERATOR_METADATA_RULES`, in `RULE_NAMES`) scans the mirrored Python/C surfaces with only the exact 7 `OPERATOR_METADATA_EXEMPT_SYMBOLS` hand policy/fusion/lowering sets exempt (members enforced in spec/`OpType`) and the descriptor-opcode alias exception `LITENPU_HW_REGS_DESC_OPCODE_ALIASES = frozenset({"LITENPU_OP_SET_BASE", "LITENPU_OP_NOP_FENCE"})`. `tools/ownership_metrics.py --stage P8.S7` activates `operator_registry_parity_failures=0` as the 14-key active set; `--stage P8.S8` activates `operator_metadata_manual_mirror_findings=0` as the 15-key active set; `--stage P8.S8`/`P8.S9`/`P8`/`P10` enforce the full 15-key set. `test/test_operator_registry.py` adds parity/tamper/negative coverage (spec <-> generated Python/C <-> `OpType`/aliases <-> 32 `OperatorCapability`/86 ONNX metadata fields <-> diagnostic groups <-> liveness all 256 codes <-> frontend dispatch/exception `DequantizeLinear`/nonlinear/static-const <-> frozen P3 fallback sets <-> `BOUNDARY_PASS_LAYER_OPS` <-> 7 exempt policy sets <-> `test/model_matrix` 27 ops/`test_step_kind_coverage` maps plus the P8.S2 interface 33 members/32 codes/alias identity/strict C99 probe/generator negatives and P8.S8 synthetic manual-mirror positive/negative cases).

**P7.S2 kernel/userspace scheduler boundary:** `driver/kernel/core/npu_queue.c` no longer includes `litenpu_internal.h` or dereferences userspace scheduler/device state (`ldev->cores`/`deferred_queue`/`job_slots`/`reserved`/`retired_*`); kernel core uses the narrow scheduler lifecycle APIs (`litenpu_sched_default_timeout_ms`, `litenpu_sched_watchdog_poll`, `litenpu_sched_release_begin`/`release_fence_locked`/`release_finish`) plus `litenpu_get_core_caps`/`litenpu_get_num_cores`. Kernel-shared build inputs are explicit in `driver/sources.mk`: `LITENPU_DRIVER_KERNEL_SHARED_SRCS` (bo, reloc_binding, scheduler, scheduler_wait), `LITENPU_DRIVER_KERNEL_SHARED_HDRS` (`litenpu_internal.h`), and `LITENPU_DRIVER_KERNEL_SHARED_INTERNAL_HDRS` (19 explicit internal headers staged by `driver/kernel/Makefile`; no wildcard); `check_layers.py` `kernel_shared` manifest validates those lists, kernel core/bus direct includes use an explicit allowed-header list (forbidding `litenpu_internal.h`, scheduler-private, runner/session/context/exec/model headers), and `litenpu_scheduler_internal.h` is restricted to scheduler owner files. The ownership manifest registers kernel-restricted scheduler/device/core-state/deferred/job-slot and session/context handle fields with pointer edges (`npu_dev.ldev -> litenpu_device_t`) and activates `scheduler`/`kernel_core`/`kernel_bus` at P7.S2; `tools/architecture_baseline.json` was narrowed at P7.S2 (legacy `kernel_core_userspace_include` exception removed; P9.S1 later removed both `production_test_import` adapter/demo exceptions leaving 22 entries; current `check_layers.py` PASS findings=98 baselined=98 non_baselined=0). `tools/ownership_metrics.py --stage P7.S2` keeps the fixed 9-key P6 active metric set/thresholds unchanged, enforces kernel/scheduler private-field/include zero via the activated groups, and reports `pending_legacy=[]` (scheduler-owned pending cleared); `--stage P7.S1`/`--stage P7.S2` active semantics are unchanged (9-key set; P7 metrics populated informationally); P7.S3/P7 activate the 12-key set with `prepared_graph_cross_layer_ptrs=0`/`session_executor_direct_kops=0`/`graph_handle_owner_violations=0` and `pending_legacy=[]`. **P7.S3 kernel batch/fence/graph-handle single-owner boundary:** scheduler thin APIs `litenpu_sched_is_kernel_backend`, `litenpu_sched_kernel_batch_supported`, `litenpu_sched_submit_batch_ext`, and `litenpu_sched_wait_fence_ext` carry kernel batch/fence delegation (alongside `litenpu_sched_ensure_kernel_graph`/`litenpu_sched_kernel_graph_release`/`litenpu_sched_kernel_graph_release_handle`); `litenpu_exec_core.c` batch orchestration and `litenpu_session.c`/`litenpu_executor.c` contain no direct `litenpu_kernel_backend_ops_t`/`kops` references and no `prepared_graph`/`prepared_bindings`/`kernel_graph_handle` internal pointer use. The runner kg cache is the single graph-handle owner: `litenpu_kernel_graph_key_t`/`litenpu_kernel_graph_entry_t`/`kg_cache` live only in runner-owned `litenpu_runner.h`/`litenpu_runner_private.h`/`litenpu_runner*.c`; `litenpu_runner_kernel_graph_cache_prepare`/`litenpu_runner_kernel_graph_cache_commit`/`litenpu_runner_kernel_graph_cache_release_uncached` plus `bind_request`/`commit_prepared`/`invalidate_active` centralize cache/commit/invalidate/release (stateless executor uses `litenpu_runner_t *graph_cache_owner`, `litenpu_exec_build_hw_graph_cached` takes no caller handle, and `litenpu_runner_async_t` request fields remain runner-owned internal/test boundary only). `driver/backends/backend_npu_dev.c` dropped the residual `litenpu_runner.h` include and `driver/backends/linux_file_io.c` uses public `litenpu.h` instead of `litenpu_session.h`; backend include-direction rules are active at P7.S3 (P9.S1 later removed both `production_test_import` adapter/demo exceptions leaving 22 baseline entries; current `check_layers.py` PASS findings=98 baselined=98 non_baselined=0). `check_layers.py` registers rules `prepared_graph_cross_layer_ptr`, `session_executor_direct_kops`, and `graph_handle_owner_violation` in `OWNERSHIP_RULES`/`RULE_NAMES` (never baselined) plus manifest `kernel_graph_boundary` (activation P7.S3, owner runner); `tools/ownership_metrics.py --stage P7.S3`/`--stage P7` activates the 12-key metric set (9 P6 keys + `prepared_graph_cross_layer_ptrs=0`, `session_executor_direct_kops=0`, `graph_handle_owner_violations=0`, real scanner counts, no `null`), P7.S1/P7.S2 keep the 9-key active set with P7 counts populated informationally, and P8.S4 activates validator submodule ownership (`validator_submodule_violations=0`, 13-key active set), P8.S7 activates `operator_registry_parity_failures=0` (14-key active set), P8.S8 activates `operator_metadata_manual_mirror_findings=0` from the zero-baseline `operator_metadata_manual_mirror` mirror guard (15-key active set), and P8/P10 are fully active with that 15-key set (`pending_legacy=[]`, 12/12 representative chains complete, `call_chain_max_hops<=3`, `direct_bypass_calls=0`). `test/test_ownership_rules.py` adds P7.S3 activation/manifest/scanner positive-negative/CLI-rc1-JSON tests, `test_architecture_boundaries.py` updates the exact `RULE_NAMES` set, and `test_p3a_boundary_rules.py` adds baseline-disjoint synthetic rule triggers. **P8 status (committed at `b785924`):** P8.S1/S2/S3/S4/S5/S6/S7/S8/S9 were completed and committed at `b785924`; P8.S9 docs/index closure is complete; Phase 9 P9.S1, P9.S2 and P9.S3 implementations are complete in the working tree (Phase 9 exit V-STATIC-P9/V-SIM-P9/PERF-P9 and commit pending; no Phase 9 commit claimed). Phase 8 compiler-runtime contract de-mirroring: P8.S1 adds the pure shared descriptor layout helper `compiler/desc_layout.py` (forbidden to the oracle); P8.S2 adds `spec/plan_contract.json` `enums.op_type` (32 canonical codes, exact prior values) + `enum_aliases.op_type` (`SOFTMAX -> SOFTMAX_FP32`; 33 `OpType.__members__`, alias identity/order) plus closed flag/subflag/AUX/layout/IO enums and `wire` LCP2/LOP1/V6IoRecord/GemmParams/epilogue/compute-payload constants, generating `compiler/_plan_contract_gen.py` (`LP_OP_TYPE_*`, alias, `LP_OP_TYPE_CODES/ALIASES/MEMBERS` + wire/offset/format metadata) and `driver/include/internal/litenpu_plan_contract_gen.h` (numeric macros incl. alias; strict C99 static-assert probe); `common.py`, `litenpu_hw_regs.h`, `plan_decode.c/.h`, `cpu_step.h`, `plan_payload.py`, and `emulator.py` consume generated constants/aliases only (emulator remains constants-only with no shared math; oracle independence keeps `desc_layout` forbidden and allows only pure generated constants); P8.S2 interface/parity/negative tests live in `test/test_common_abi.py`, `test/test_capability_matrix.py`, and `test/test_step_kind_coverage.py` (including duplicate-code/unknown-alias/alias-conflict/missing/extra generator fixture negatives and unchanged descriptor/golden byte hashes). P8.S3 mechanically splits the single-pass v6 package validator into five owner modules (`litenpu_plan_validator.c` plus `litenpu_plan_validator_plan.c`/`_reloc.c`/`_payload.c`/`_hardening.c`) behind declaration-only owner-internal `driver/include/internal/litenpu_plan_validator_internal.h`; `check_layers.py` registers all five sources/header in Phase 3A and `_KNOWN_COMMON_SRC`, applies the `litenpu_plan_validator*.c` layout-derivation prefix guard across all five modules, and adds the four new `.c` files/private header plus `litenpu_plan_validator_` prefix to the kernel core/bus forbidden sets (no new ownership rule/metric; `ownership_metrics.py --stage P8.S3` keeps the 12-key P7.S3/P7 active set); all nine direct validator harnesses compile/link all five modules through the shared `test.harness.validator_sources._validator_sources()` helper (re-exported from `test.harness`; P8.S5), and `test_kernel_validator_parity_matrix.py`/`test_phase6_lint_rules.py` use it for their five-module static/real-file checks; stale single-file validator comments are cleaned (comment-only in production C, token-identical), `test_phase6_lint_rules.py` covers all five validator `.c` files, and `test_p3a_boundary_rules.py` covers five-source prefix snapshots plus declaration-only header guard readiness; P8.S4 adds the zero-baseline `validator_submodule_ownership` rule (registered in `OWNERSHIP_RULES`/`RULE_NAMES`; manifest section registers the five validator owner groups `validator_main`/`validator_plan`/`validator_reloc`/`validator_payload`/`validator_hardening`, declaration-only owner-only `litenpu_plan_validator_internal.h`, and the 9 narrow cross-module APIs), enforces owner-only private-header includes and declaration-only body/mutable-global/function-macro rules plus cross-submodule static-helper/private-state/undeclared-call bans across all five `litenpu_plan_validator*.c`, folds the validator prefix layout-derivation hits into the same scanner, activates `validator_submodule_violations=0` (13-key P8.S4–S6 active set; P8.S7 adds `operator_registry_parity_failures=0` (14-key active set) and P8.S8 adds the zero-baseline `operator_metadata_manual_mirror_findings=0` mirror guard/metric (15-key active set)) with `ownership_metrics.py --stage P8.S4` rc=0/`threshold_failures=[]`, and adds `test_ownership_rules.py` P8.S4 manifest/scanner/metrics positive/negative tests plus `RULE_NAMES`/baseline-disjoint updates; error order/diagnostics and v6 schema/descriptor/reloc/plan/golden bytes are unchanged. No v6 schema/descriptor/reloc/plan/golden bytes changed; P5-P7 active metrics are unchanged and P8.S4 activates `validator_submodule_violations=0` (13-key active set), P8.S7 activates `operator_registry_parity_failures=0` (14-key active set), P8.S8 activates `operator_metadata_manual_mirror_findings=0` from the zero-baseline `operator_metadata_manual_mirror` mirror guard (15-key active set), and P8/P10 are fully active with that 15-key set. **P8.S6 operator metadata spec + generated tables (committed at `b785924`):** `spec/ops.json` (`schema_version` 1; unique layout: top-level `aliases`, 32 canonical `ops[]` entries with member-name-only `onnx_ops` lists and boolean `boundary_passthrough`, and 86 detailed top-level `onnx_ops[]` entries with closed diagnostic/liveness/frozen/role enums and `DequantizeLinear` as the single `dispatch=false` exception carrying `dispatch_note`) is validated by `tools/gen_contracts.py` `load_ops_spec` / `validate_ops_spec` / `render_contracts` / `--ops-spec` (explicit missing paths raise; only an omitted path with a missing fixture-root `spec/ops.json` falls back to the repo spec, matching `load_plan_spec`). `GENERATED_RELS` is now 9 with `compiler/_op_registry_gen.py` (`OP_REGISTRY`, `OP_CODES` referencing P8.S2 generated constants, `OP_ALIASES`, `OP_ORDER`, `ONNX_REGISTRY`, `ONNX_DISPATCH_OPS` (85), `ONNX_DISPATCH_EXCEPTIONS` (`dict[str,str]`, 1), `ONNX_NONLINEAR_OPS`, `ONNX_STATIC_CONST_OPS`, `OP_FROZEN_TOKENS`, `DIAGNOSTIC_GROUP_OPS`, `LIVENESS_FAMILY_OPS`) and `driver/include/internal/litenpu_op_registry_gen.h` (freestanding C99 static const tables + read-only inline `lp_op_registry_op_known()` / `lp_op_registry_liveness_family()`; no dynamic hooks/callbacks), both `DO NOT EDIT`. `tools/check_layers.py` exempts both generated files in `_HWD_GENERATED_CONTRACT_RELS` (and scans `_op_registry_gen.py` as approved pure generated data), `test_phase6_lint_rules.py` lists both generated exemptions, and `test_descriptor_contract_gen.py` / `test_capability_matrix.py` copy all three spec JSON files into fixture roots and cover 9-artifact tamper, fixture `spec/ops.json` tamper, legacy-root fallback, and explicit missing `--ops-spec` negatives. **P8.S7 operator metadata consumer migration + parity tests (committed at `b785924`):** `spec/ops.json` plus its 9 generated artifacts (`GENERATED_RELS=9`: the 7 earlier generated files plus `compiler/_op_registry_gen.py` and `driver/include/internal/litenpu_op_registry_gen.h`) are the single operator-metadata source, and the new thin pure-query `compiler/operators.py` (lazy export `litenpu.compiler.operators`; listed in `PHASE3A_APPROVED_PYTHON_RELS` as approved pure Python) is the single query truth source over those generated tables (no hand-maintained op/ONNX lists, no business logic, callbacks/hooks, or dynamic dispatch; mutable lookups return copies). `compiler/capabilities.py` builds `OperatorCapability`/`OnnxOpCapability` dataclasses/mappings from generated metadata via `operators` while keeping only feature predicates/fusion policy and the 3 hand policy sets (`_W4_DTYPE_CAPABLE_ONNX_OPS`, `_CORE_BASE_EPILOGUE_PRODUCERS`, `_CORE_BASE_BIAS_PRODUCERS`); `BOUNDARY_PASS_LAYER_OPS` is derived from `spec/ops.json` `boundary_passthrough` (canonical codes `{0,16,17,21}`, no literal). `compiler/compiler_diagnostics.py` diagnostic groups (`MAC`/`NORM`/`POINTWISE_SIMPLE`/`METADATA_CPU`), `compiler/onnx_frontend/utils.py` `_NONLINEAR_OPS`/`_STATIC_CONST_OPS`, and `compiler/frontend_onnx.py` dispatch keys (`_NODE_DISPATCH` keeps its 85 hand key->handler bindings and matches generated `ONNX_DISPATCH_OPS`; `DequantizeLinear` remains the single `ONNX_DISPATCH_EXCEPTIONS` `dict[str,str]` entry with exact spec note; 86 detailed ONNX ops total) derive from the generated registry. In C, `driver/common/litenpu_plan_validator_payload.c` calls generated `lp_op_registry_op_known()` (32-case switch removed) and `driver/common/litenpu_liveness.c` calls generated `lp_op_registry_liveness_family()` (family switch removed; unknown -> `UNKNOWN`, enum values unchanged). `test/test_operator_registry.py` adds non-tautological parity/tamper/negative coverage: spec<->generated Python/C<->`OpType`/aliases<->32 `OperatorCapability`/86 ONNX metadata fields<->diagnostic groups<->liveness all 256 codes<->frontend roles/dispatch/exception/nonlinear/static-const<->frozen P3 fallback sets<->`BOUNDARY_PASS_LAYER_OPS`<->7 exempt policy sets in spec/`OpType`<->`test/model_matrix` 27 ops/`test_step_kind_coverage` maps, plus the P8.S2 interface segment (33 `OpType` members/32 codes/alias identity/strict C99 probe/duplicate-code+unknown-alias+alias-conflict generator negatives). `tools/ownership_metrics.py --stage P8.S7` activates `operator_registry_parity_failures=0` as the 14-key active set (P8.S4 13 keys + parity); P8.S8 adds the zero-baseline `operator_metadata_manual_mirror` guard/allowlists (exact 7 exempt policy sets; `BOUNDARY_PASS_LAYER_OPS` spec-derived and not exempt; descriptor-opcode alias exception `LITENPU_HW_REGS_DESC_OPCODE_ALIASES` = `SET_BASE`/`NOP_FENCE`) and activates `operator_metadata_manual_mirror_findings=0` as the 15-key active set (P8/P10 fully active); P8.S9 docs/index closure is complete (committed at `b785924`); Phase 9 P9.S1, P9.S2 and P9.S3 implementations are complete in the working tree (Phase 9 exit V-STATIC-P9/V-SIM-P9/PERF-P9 and commit pending; no Phase 9 commit claimed). Current counts: 117 root `test/test_*.py`, 42 `driver/common/*.c`, literal stride/STRIDED/PAD64 grep 25/42 informational, profiling source-pattern audit 27 patterns across 9 files, `tools/architecture_baseline.json` 22 entries, `check_layers.py` `findings=98 baselined=98 non_baselined=0`. P8.S7 changes no RTL/UAPI/v6 schema/descriptor/reloc/plan/golden bytes (P3 frozen four files zero diff). **P8.S8 operator metadata manual-mirror guard/allowlists/docs (committed at `b785924`):** `tools/check_layers.py` registers the zero-baseline `operator_metadata_manual_mirror` rule (`OPERATOR_METADATA_RULES`, in `RULE_NAMES`) scanning module-level assignments in `compiler/capabilities.py`/`compiler/compiler_diagnostics.py`/`compiler/frontend_onnx.py`/`compiler/operators.py` + all `compiler/onnx_frontend/**/*.py` + all `compiler/passes/**/*.py` (generated `_op_registry_gen.py` exempt) plus C checks on `litenpu_plan_validator*.c`/`litenpu_liveness.c`/`litenpu_hw_regs.h`; `OPERATOR_METADATA_EXEMPT_SYMBOLS` is the exact 7 hand-written policy/fusion/lowering sets (`capabilities.py::_W4_DTYPE_CAPABLE_ONNX_OPS`/`_CORE_BASE_EPILOGUE_PRODUCERS`/`_CORE_BASE_BIAS_PRODUCERS`, `passes/entry_binding.py::_FUSABLE_PRE_OPS`/`_SPATIAL_POOL_OPS`, `passes/pad_elimination.py::_STRIDED_ENTRY_CONSUMER_OPS`, `passes/fallback_diagnostics.py::_GLUE_CPU_OPS`) whose members are enforced in `spec/ops.json`/`OpType` by `test_operator_registry.py`, `BOUNDARY_PASS_LAYER_OPS` is spec-derived from `boundary_passthrough` and is not exempt, and `LITENPU_HW_REGS_DESC_OPCODE_ALIASES = frozenset({"LITENPU_OP_SET_BASE", "LITENPU_OP_NOP_FENCE"})` is the explicit descriptor-opcode alias exception (from `LITENPU_DESC_OP_*`, not `OpType`); `tools/ownership_metrics.py --stage P8.S8` activates `operator_metadata_manual_mirror_findings=0` as the 15-key active set (P8/P10 fully active with the same 15-key set; P8.S9 uses the same set and docs/index closure is complete), `test/test_operator_registry.py` adds synthetic manual-mirror positive/negative cases, and `test/test_ownership_rules.py` adds P8.S8 activation tests; P8.S9 docs/index closure is complete (committed at `b785924`); Phase 9 P9.S1, P9.S2 and P9.S3 implementations are complete in the working tree (Phase 9 exit V-STATIC-P9/V-SIM-P9/PERF-P9 and commit pending; no Phase 9 commit claimed). P6.S2 also locks the single runner scratch layout helper (`litenpu_runner_scratch_layout_calc()` with shared `runner_scratch_align_off()`/`runner_desc_strides()` arithmetic, explicit region offsets/capacities, and compile-time `LITENPU_RUNNER_SCRATCH_WORST_CASE_BYTES <= LITENPU_RUNNER_STATIC_SCRATCH_BYTES`), the dedicated `batch_state` host allocation/init/fini/recover lifecycle (independent of `kg_cache`), and explicit static-profile capacity behavior (full 4-slot async layout on valid static models; deterministic `LITENPU_ERR_ARENA_TOO_SMALL` instead of silent shrink) in `test_runtime_pool_config.py`, `test_layout_runtime_residuals.py`, `test_batch_group_submission.py`, `test_kernel_graph_cache.py`, and `test_exec_sync_cache.py`. P8.S8 `operator_metadata_manual_mirror_findings` uses the real zero-baseline `operator_metadata_manual_mirror` guard scanner (`null` before P8.S8, active 0 from P8.S8); P8.S7 `operator_registry_parity_failures` uses the real parity scanner (14-key active set) and P8.S4 `validator_submodule_violations` uses the real shared scanner (`null` before P8.S4, active 0 from P8.S4) and P7.S3/P7 metrics are populated by their real scanners, `--stage P5.S1`/unknown return rc=2, and threshold failures still write JSON with rc=1. `pending_legacy` is informational only (P6.S4/P6 had 8 scheduler-only `litenpu_sched_job_slot_t` entries — four `reserved` accesses in `driver/common/litenpu_internal.h` plus `status_rc`/`reserved` accesses in `driver/kernel/core/npu_queue.c`; P7.S2 migrated them to narrow scheduler APIs so current `--stage P7.S2` reports `pending_legacy=[]` and zero active field/include violations; runtime/workspace entries are empty); `include_closure_violations` is an informational transitive-closure report, while `unresolved_calls` on a selected representative chain is a threshold failure (`call_chain_incomplete:<entry>`) and only non-representative auxiliary unknown symbols are informational. `test/test_ownership_rules.py` covers manifest completeness/consistency/header matrix (including session/context handle structs, the single-error/runner-split owner manifests, and P6.S2 runtime caller-allocated complete-type/accessor/readonly-field validation), synthetic positive/negative field/alias/cast/chain/accessor-return/include/private-header/macro-continuation cases, session-shell field/macro/loop/direct-call/allowlist/context-storage/LOC cases, single-error duplicate or missing `last_error[]`, global, static, context, runner, or copy fields, runtime owner fields/getters and contract missing declaration/static definition/type-removal/tampered-manifest negatives, duplicate/wrong-file/static conversion helpers, aliases/multiline macros/comments/strings, P6.S1 runner split include/header-body/field-deferral negatives and kernel forbidden-prefix cases, P6.S2 runtime/runner/executor/entry/liveness/model_api field activation and informational accessor-contract metrics negatives, P6.S3 runtime manifest completeness/readonly-vs-mutable/accessor declaration/definition negatives, probe scanner positives/negatives (direct/value/deref/cast/alias/chain/accessor-return/wcfg sync deref/comment/string/docstring/scope/exempt fixture), and P6.S3 probe metric activation/fail-closed tests, metrics CLI schema/determinism/activation (P5.S2/P5.S3 unchanged, P5.S4/P5/P6.S1/P6.S2 active and fail-closed mutations, P6.S3/P6.S4/P6 thresholds including the active probe metric, P7.S3/P7 activate the 12-key metric set while P8.S4 activates `validator_submodule_violations=0` as the 13th active metric and P8.S7 activates `operator_registry_parity_failures=0` as the 14th active metric and P8.S8 activates `operator_metadata_manual_mirror_findings=0` as the 15th active metric; P8/P10 are fully active with that 15-key set), and kernel forbidden lists.


---

## 3. What the model-matrix suite checks

For each model family in [`docs/feature_compatibility_matrix.md`](feature_compatibility_matrix.md), the suite verifies:

1. **Clean compilation** for the declared minimum `HWFeature` mask on `16×16×16` tiles, `SIMD_K=8`, `LANES_N=8`, 128-bit DMA.
2. **No feature-gated CPU fallback:** Every compute layer is `HW_ACCELERATED`; only `FLATTEN_RESHAPE`/`PAD` glue may run on the soft core. Layers needing a CPU `im2col` prepass on stride/group edge cases are tracked separately as `im2col_layers`.
3. **Minimal mask** (optional probe): Any strictly smaller preset mask fails to compile, still requires missing bits, pushes a compute layer onto CPU, or increases `im2col_layers` (`IM2COL_NEEDED`).
4. **Capability gating:** Loading the package on a smaller mask fails with `LITENPU_ERR_HW_CAPS_MISMATCH` in the emulator.
5. **Bit-exact output (0 ULP)** across the requested canonical tiers on deterministic inputs (`uniform`, `boundary`).

The matrix suite's canonical tiers are `ir`, `emulator`, and `mockplan` (default CLI tiers). Required representative proxies and W4 proxies passed all three tiers in Phase 4 implementation logs; the **full 41-row 3-tier sweep passed 41/41 (failed_models=0, checked_bytes=37404, 0-ULP)** in `build/refactor/P4/WP5C/full/report.json` (see §1 caveat). `mockplan` implements full CPU/layout opcode coverage; truly unknown/unsupported opcodes fail loudly; no silent skip is allowed. The Phase 4 independent verification record is `V-STATIC-P4`/`V-SIM-P4` under `build/refactor/verify/P4/` (historical; Phase 5 independently verified PASS: `build/refactor/verify/P5/static/report.md`, `build/refactor/verify/P5/sim/report.md`). `test/model_matrix` retains one documented opt-in `LITENPU_MATRIX_SIM=1` skip for its slow full-sweep unittest.

*(Matrix proxies are compact versions of each architecture to keep host-tier simulation fast; real checkpoint quantization accuracy is evaluated separately in `bench/`.)*

### Runtime cost

The matrix proxies are deliberately small. The runner caches compiled artifacts per row/feature configuration, so a full software-tier sweep runs on a normal host without an FPGA toolchain. Use `--models` to restrict a run while iterating or to run the all-green required/W4 proxy set.

RTL and physical-board verification are planned for later phases, including final board verification in Phase 8. The current host-tier results are not RTL timing or board evidence.

---

## 4. Phase 5 runtime and host-mock verification (historical Phase 5 baseline, committed at `0e4b5da`; independently verified PASS — `build/refactor/verify/P5/static/report.md`, `build/refactor/verify/P5/sim/report.md`)

The Phase 5 production C runtime executes compiler-emitted v6 plans through the serial
`ExecutionPlan` executor (`driver/common/litenpu_executor.c`), the split runner owner modules
(`litenpu_runner.c` lifecycle/init/destroy, host/device helpers, introspection,
`litenpu_runner_io.c` IO/prepack/cache/direct-IO/copies plus hot IO stats/workspace-sync helpers,
`litenpu_runner_templates.c` templates/reloc/baking, `litenpu_runner_kg.c` graph cache/CRC/
bindings, `litenpu_runner_async.c` synchronous/async/batch execution/scratch/async slots/batch,
`litenpu_runner_rows.c` row layout) and
the split execution-core owner files
(`litenpu_exec_core.c` lifecycle/mode orchestration, `litenpu_exec_io.c` user-tensor/staging/
prepack boundary, `litenpu_exec_shape_cache.c` shape cache, `litenpu_exec_async.c` async slots/
batch, `litenpu_exec_error.c` per-core error state: unique public `last_error[]` storage plus internal `ctx_last_error[]`/`err_spin` in `struct litenpu_exec_error_state` (owner pointer in `litenpu_exec_core_private.h`, no global/static state), no public `litenpu_load_diag_t` snapshot, single `litenpu_exec_error_load_diag_convert()` helper), runtime
model/workspace foundation (`driver/common/litenpu_runtime.c`), context API
(`driver/common/litenpu_context.c`), range-sync module (`driver/common/litenpu_range_sync.c`),
approved pure layout/layout-quantization modules (`driver/common/litenpu_layout.c`,
`litenpu_layout_f32.c`, `litenpu_layout_runtime.c`, helper module `litenpu_layout_view.c`;
declarations only in `litenpu_layout.h`/`litenpu_layout_view.h`), runtime capability/diagnostic
matrix (`litenpu_runtime_diag.c`), explicit pool/config modules (`litenpu_pool.c`,
`litenpu_runtime_config.h`), and scheduler/BO pin lifecycle (`driver/common/litenpu_scheduler.c`,
`litenpu_scheduler_wait.c`, `litenpu_bo.c`). All runtime layout/stride/tail/weight/tile/group
transforms and geometry derivation are delegated to approved `lp_layout_*` helpers;
`litenpu_exec_io.c` remains the sole user-tensor boundary within the five-owner split execution
core. The Phase 5 legacy descriptor
emitter exclusion no longer applies in the current tree: `litenpu_emit_*` definitions/calls
and `litenpu_cmd_builder_ops.c`/`litenpu_cmd_builder_internal.h` were removed, and
`litenpu_cmd_builder.c` is now a 149-line graph container/reloc/finalize module (42
`driver/common/*.c` modules; literal §5.7 raw grep 25/42 informational only). These paths are
verified on the host using fresh C probes compiled against `driver/` sources, the
opt-in `mock://` backend (`LITENPU_ENABLE_MOCK_BACKEND=1`), real v6 package fixtures, and the
independent clean-room `GoldenTileEmulator` oracle for 0-ULP byte comparisons.

New/updated Phase 5 host-mock test paths (run individually via `unittest`; see §2):

* **`test/test_plan_executor_serial.py`** — keeps the Phase 4 minimal loader + real-`HWTileDesc`
  default `CommandRing` mock 0-ULP proof and extends it with the Phase 5 production
  executor/runner probe: declared-order serial execution through the real 64-byte `HWTileDesc`
  templates/CommandRing, contiguous HW segment coalescing, address-independent base maps,
  `OP_SET_BASE` width64 templates, `engine_id` classification-only (no reorder/overlap claim),
  static `waits_on` validation (cleared/malformed/out-of-range/self/forward waits rejected
  `BAD_PLAN`), conflict-closure rejection of uncovered WAW/WAR hazards, hybrid HW/CPU declared
  order 0-ULP, `FORCE_CPU`, and deterministic `tile_loop.pipe_depth > 0` `UNSUPPORTED_OP`
  rejection with no execution.
* **`test/test_context_concurrency.py`** — N contexts on one shared model concurrently 0-ULP
  with isolated workspaces; same-context concurrent submit returns `LITENPU_ERR_BUSY` atomically
  with no output mutation; context sync/async/poll/wait/timeout/cancel/destroy-inflight
  lifecycle; timeout retains pending job/pins and in-flight cancel returns `BUSY`; deferred
  cancel succeeds and retires non-success; named `bind_io` validation and bound-view execution;
  batch flags (`SPREAD` rejected, `GROUP_WAIT` accepted serially, `DMA_COHERENT_IO` accepted with
  exact external-output sync-skip semantics covered in `test_runner_destroy_dma_coherent.py`,
  unknown rejected); session 1-context sugar equivalence and negative API validation.
* **`test/test_runtime_scheduler.py`** — CommandRing FIFO ordering/fences/SET_BASE binding
  emission/stats; deferred priority (`HIGH > NORMAL > LOW`) and bounded aging; queue, deferred
  descriptor, job-slot, and BO metadata exhaustion rollback; core placement/preferred core/
  `CORE_ANY` round-robin/max-inflight caps (including M-01 preferred/incompatible-active cap
  edges); ONCHIP binding ownership/affinity; deferred cancel vs. in-flight `BUSY`; fence outcome
  retention across slot reuse with stale-handle `JOB_NOT_FOUND` (B-08); timeout retaining
  pending job/fence/pins; core reset/watchdog isolation and fault propagation; static
  bounded-pool compile/runtime checks.
* **`test/test_model_residency.py`** — model-load device-memory admission (`NO_MEM`) with
  required/available diagnostics and partial-BO rollback; multi-model residency with no implicit
  eviction; concurrent load admission atomicity (pthread rounds); shared immutable model-owned
  BOs across contexts/sessions with lifetime checks; context workspace admission/isolation and
  capacity; public `litenpu_load_diag_t` via `_ex` APIs/`litenpu_model_get_load_diag()` converted on demand by the single `litenpu_exec_error_load_diag_convert()` helper from runtime-internal `lp_load_diag_t` getters; cumulative
  per-core ONCHIP reservation/affinity/public `ONCHIP_OOM` diagnostics and per-core BO namespace
  checks; bare-metal static-profile compile and pool budget.
* **`test/test_bo_pin_lifecycle.py`** — direct BO pin/unpin/free `LITENPU_ERR_BUSY` semantics,
  subview root pin coupling, on-chip reset rejection; scheduler submit/completion unpin,
  submit-failure rollback, deferred cancel pin release, in-flight cancel `BUSY` and timeout pin
  retention, core-reset/device-close cleanup; bare-metal profile direct run.
* **`test/test_runtime_pool_config.py`** — explicit `litenpu_pool_policy_t`/`litenpu_pool_t`
  claim/release/usage/overflow and custom `litenpu_pool_ops_t` callbacks; full custom caller-pool
  open→model load→context create→destroy lifecycle; static audit that business TUs carry no
  hidden `g_static_*`, pool-spin, or registry globals and zero mutable global object symbols; bare-metal
  device+BO+job budget within 16 KiB.
* **`test/test_onchip_reservation.py`** — per-core ONCHIP mapping/alloc/cumulative reservation,
  template space rewrite/binding table, affinity fallback/diagnostics, partial DDR+ONCHIP
  rollback, scheduler ONCHIP accept/reject/pin, owner-aware core-reset preservation/reclaim with manually pinned
  preservation, two-context same-core 0-ULP execution, mixed slot-4 ONCHIP / slot-6 DDR
  runtime 0-ULP execution, and (Cases 13–14) transactional workspace BO lifecycle recovery
  (ONCHIP/DDR/mixed-pair reallocation, grow/reinit, OOM/pool rollback, pinned `BUSY`,
  destroy-with-inflight, multi-thread reset/recovery stress with 0-ULP).
* **`test/test_mixed_onchip_slot_fallback.py`** — compiler mixed ONCHIP/DDR slot placement:
  representative CNN emits exclusive ONCHIP slot 4 plus DDR sibling slot 6 (pure-HW TILE_BLOCKED
  root kept in ONCHIP slot 4 while the CPU-fallback root uses DDR slot 6, truthful `arena_plan`
  diagnostics, deterministic rebuild, 0-ULP vs GraphIR and identical all-DDR compile in emulator
  and mockplan); capacity-limited partial ONCHIP subset is
  deterministic and 0-ULP; pure all-ONCHIP MLP keeps the canonical 6-slot exclusive ONCHIP slot 4
  with nonzero `total_onchip_bytes` and 0-ULP.
* **`test/test_runner_destroy_dma_coherent.py`** — destroy with progressing/stalled in-flight
  work (bounded wait slices/reset/drain, pins/workspace held until retirement, terminal errors
  deterministic); `DMA_COHERENT_IO` external-output-BO sync counts on runner async/batch,
  context/session pure-HW and non-pure fallback/runner flags paths with internal workspace sync
  preserved and 0-ULP; flag rejection checks.
* **`test/test_runner_row_resolution.py`** — runner frozen-descriptor row-layout resolution
  regression gate: static source guard forbidding heuristic candidate ranking / hand
  row-geometry derivation (row geometry/copy delegated to approved `lp_layout_*` helpers),
  exact descriptor/IO metadata resolution across Models A/B/C/D
  (dense, padded-row, non-aligned UINT8/INT8, INT32, prepack input, multi-input/aliased
  multi-output) in AUTO_CPU/FORCE_CPU, deterministic `BAD_PLAN` for conflicting aliased
  descriptors.
* **`test/test_kernel_profile_consistency.py`** — shared kernel/user subset policy probe
  compiled in both hosted and kernel profiles (BO pin/free `BUSY`, fence timeout/cancel/recycled
  fence outcomes, priority/aging, cap/reset/close consistency) plus kernel UAPI probe
  (`GRAPH_CREATE` validation, BO range/pin release, group wait timeout/reset).
* **`test/test_executor_boundary_sync.py`** — C-BLOCK-1 order/liveness-aware boundary sync
  regressions: stale host-dirty bytes are not copied `TO_DEV` over newer device data after
  arena reuse across a non-HW boundary; exact partial-subrange TO/FROM syncs; pure-HW
  boundary-only sync savings; access-less fallback and hybrid runner 0-ULP on device-local and
  shared mock memory.
* **`test/test_layout_runtime_residuals.py`** — strict approved layout ownership/declaration-only
  header guards (including rogue `litenpu_layout*.c/.h` path negatives), cross-module
  comment-stripped static hand-layout pattern guards across the split runner modules
  (`litenpu_runner.c`/`_io`/`_templates`/`_kg`/`_async`/`_rows`), liveness/
  cpu_fallback*/cpu_step*, required approved helper calls per module, and wrapper-body delegation
  checks for direct-prepare/prepack/liveness. (The Phase 5 test docstring still mentions the
  historical legacy cmd_builder exclusion; in the current tree the legacy emitter/files
  are removed and guarded by `test/test_phase6_lint_rules.py`.)

Related Phase 5 implementation tests/updates also exercise fused layout+FP32 quantization/output
dequantization (`test/test_layout_rows_copy.py`, session layout tests), compiler mixed ONCHIP/DDR
slot-4 ONCHIP + slot-6 DDR placement and pure all-ONCHIP preservation
(`test/test_mixed_onchip_slot_fallback.py`), multi-output/endpoint paths
(`test/test_multi_output_e2e.py`), layout-only `LITENPU_FALLBACK_DISABLED` acceptance and genuine
CPU-operator rejection (`test/test_runtime_capabilities.py`), and the migrated v4/ExecuTorch
runtime suite where `test/test_v4_executorch_aot_and_runtime.py::test_07_real_et_venv_export_and_runner_0ulp`
now asserts positive delegated `q_pte` (`fallback_policy='disabled'`, layout-only
Flatten/`COPY_STRIDED`) execution alongside `q_auto_pte` (FALLBACK_CLASSIFY resolution;
implementation evidence under `build/refactor/P5/FALLBACK_CLASSIFY/` and
`build/refactor/P5/MIGRATE_ET/`). Implementation-local logs live under `build/refactor/P5/`
as implementation evidence; Phase 5 independent verification is PASS (`V-STATIC-P5`
`build/refactor/verify/P5/static/report.md`; `V-SIM-P5` `build/refactor/verify/P5/sim/report.md`);
Phase 5 is committed at `0e4b5da`.

**Scope and non-claims for this phase:**

* Host/mock verification only (no board-level tests before Phase 8 `V-HW-FINAL`). `mock://` is a
  test-only opt-in build; production bundles still target `npu://` / `baremetal://`.
* Execution is serial declared-order with no hardware overlap/pipelining claim; `engine_id` is
  classification metadata only and `pipe_depth > 0` remains deterministically unsupported on ABI
  v3.
* The runner starts with one workspace root slot (`num_arena_slots() == 1`) and lazily grows
  bounded per-slot slice views on eligible pure-HW single-segment runners (including kernel
  graph-cache and ONCHIP-layout models) up to `LITENPU_RUNNER_ASYNC_MAX_SLOTS` (4 in-flight async
  slots; root workspace BO count unchanged; ONCHIP workspaces may demote to DDR fallback on grow
  when admitted with fallback enabled, including mixed slot-4 ONCHIP / slot-6 DDR shared-root
  views; width-64 relocation plans, strict ONCHIP workspaces without fallback admission, and
  non-host-visible workspace roots do not grow and stay depth-1/single-item). Per-context async
  remains single-flight (one active in-flight pure-HW single-segment request; non-pure-HW plans
  use sync fallback in the async slot), while public session `run_async()` lazily requests up to
  its async-slot cap (capped at 4) on first use and can keep multiple pure-HW single-segment
  requests in flight across distinct arena slots (deterministic `LITENPU_ERR_BUSY` when
  exhausted; kernel graph-cache and ONCHIP/mixed shared-root models share the single baked
  descriptor copy and one graph handle for compatible width-32 windows, including demoted-ONCHIP
  batch4, with per-item bindings, while shifted/mixed shared-root windows use independent
  per-slot stream templates and graph handles per distinct window; memory-tight growth achieves
  fewer slices deterministically); concurrency across contexts comes from multiple contexts.
  Phase 7's kernel batch path additionally uses bounded up-to-W=4 per-item slices over
  grown-in-place workspace roots (root BO count unchanged; warm heap/BO alloc 0; memory-tight
  2-item batches grow only 2 slices) on eligible pure-HW single-segment width-32 plans with one
  group submission/wait per chunk (`litenpu_runner_batch_capacity()` returns 1 for ineligible
  models, falling back to serial W=1).
* `LITENPU_FALLBACK_FORCE_CPU` on public runner/context/session paths sets
  `litenpu_rt_workspace_cfg_t.force_ddr_workspace`, admitting plan-declared ONCHIP workspace
  slots directly as host-visible DDR ARENA up front even when per-core ONCHIP capacity is free
  (0-ULP CPU execution); `AUTO_CPU` preserves ONCHIP placement and only demotes on capacity
  exhaustion or slice growth when fallback admission is enabled. Plan-declared ONCHIP slots skip
  host BO cache maintenance even after slice-grow demotion (keyed on model slot `space_id ==
  ONCHIP`), and warm sync schedules are cached per workspace with in-place range coalescing.
  The sync cache/binding snapshot lives in a runtime/workspace-owner-owned
  `litenpu_rt_sync_state_t` sidecar linked from `litenpu_rt_workspace_t.sync_state` and passed
  explicitly to the stateless executor; warm inference does not increment sidecar version/range
  counters. Workspace init/reinit/fini zero-reset the sidecar; recovery instead invalidates the
  binding snapshot (`bind_valid`/`bind_epoch_valid` cleared, `bind_slot_count` reset) and bumps
  `bind_version`/`mutation_generation`, leaving the cached sync schedule/ranges logically stale
  until the next sync resets them lazily via `cache_bind_version != bind_version`. Runner scratch
  regions are computed by the single `litenpu_runner_scratch_layout_calc()` helper with explicit
  non-overlapping cache/async-header/slot/slice/descriptor offsets and bounds; every region start
  is absolutely 64-byte aligned for arbitrary (including unaligned) scratch bases
  (`async_off = cache_off + ceil64(cache_bytes)`, matching the async header fast path and
  init/get address parity; LP64 aligned `total_bytes` 10,880 B (1/1/6/4) / 20,288 B
  (32/32/16/4), `required_bytes` 11,064 B / 20,472 B, max unaligned `total_bytes` 10,943 B /
  20,351 B <= required; RV32 worst-case `required_bytes` 15,832 B, all <= 20,480 B
  (P7.S1 `litenpu_cmd_graph_t` raw-reloc fields);
  `test_runtime_pool_config.py` test_04/05 verifies the residue loop and RV32 logic,
  `test_exec_sync_cache.py` test_01/06/07).
* ONCHIP limitations remain explicit: pure all-ONCHIP and all-DDR graphs keep the canonical
  6-slot plan, while mixed graphs place the pure-HW subset that fits ONCHIP capacity in slot 4 and
  all remaining arena roots plus host scratch in the optional DDR sibling slot 6
  (`BUFFER_SLOT_ARENA_DDR`, same `ARENA` logical space 2); capacity-excluded pure-HW roots stay
  DDR deterministically. `layout_normalize` final-plan validation rejects a slot mixing
  ONCHIP/non-ONCHIP layouts or multiple ONCHIP slots, and the runtime enforces the B-06
  single-slot-space invariant (a slot mixing ONCHIP+DDR spans — canonical mixed plans keep ONCHIP
  slot 4 plus a separate slot 6 DDR ARENA sibling — multiple ONCHIP slots, multiple non-ONCHIP
  arena slots, and model-owned ONCHIP slots are rejected deterministically); the demo
  `mlp_gemm_chain`
  binds its ONCHIP intermediate BO to space 7 and checks binding errors; ONCHIP allocation is
  high-water/non-LIFO (hole reuse requires the higher reservation to be freed or the per-core
  bump high-water to be rebuilt after safe reclaim); core reset/watchdog recovery and public
  `litenpu_onchip_reset()` use the explicit ONCHIP ownership/lifecycle state machine: live
  workspace `ACTIVE` BOs (plus pinned BOs and roots with live subviews) are preserved across
  reset with their bump reservation and bindings valid, while only unpinned manual `ACTIVE` and
  workspace `RELEASED`/`ABANDONED` root BOs are reclaimed and the bump high-water is rebuilt
  from remaining live roots; BO metadata generation + scheduler binding `onchip_generation` and
  `ACTIVE`-state checks reject stale/reused-slot/detached bindings deterministically; public
  context ONCHIP OOM diagnostics are reconstructed post-rollback from model slot metadata/device availability
  rather than forwarding the exact internal workspace diagnostic. Workspace BO loss/release uses
  an explicit recoverable `READY`/`INVALIDATED` lifecycle (no permanent stale latch): the next
  workspace use transactionally preserves live BOs and rebuilds dead slots (and mixed fallback
  root/subview pairs) with fresh generations/ONCHIP owner token/epoch under the admission lock,
  rolls back cleanly and stays retryable on `NO_MEM`/`ARENA_TOO_SMALL`/`POOL_EXHAUSTED`/`BUSY`,
  refreshes runner binding tables/caches, and remains 0-ULP with unchanged warm counters;
  `test_onchip_reservation.py` Cases 13–14, `test_context_concurrency.py` Mode 10,
  `test_exec_sync_cache.py` test_06 and `test_runtime_pool_config.py` test_04 cover pure/mixed
  ONCHIP/DDR recovery, cross-context reset/cancel/timeout/watchdog, grow/reinit, admission
  rollback, destroy-with-inflight and multi-thread stress; kernel ONCHIP space-7
  binding/UAPI and kernel batch coherent-IO/group-fence semantics were deferred at Phase 5 exit;
  Phase 7 implements graph-create v2 address-free reloc/OP_SET_BASE/NOP binding, UAPI ABI v3,
  GROUP_WAIT->GROUP_FENCE mapping, bounded W=4 kernel batch group submission, and kernel queue
  range sync (see §4.2); kernel ONCHIP space-7 binding remains unimplemented/unclaimed.
* Kernel-backend destroy limitation: `litenpu_soft_reset_core()`/`litenpu_device_reset()` return
  `LITENPU_ERR_UNSUPPORTED_OP` (`driver/common/litenpu_bo.c:745-764,854-875`), so a kernel fence
  that never completes and only returns `LITENPU_ERR_HAL_TIMEOUT` can leave runner/session/context
  destroy waiting without a bound (no use-after-free; host/mock/bare-metal paths retire via
  watchdog/reset/drain). See `docs/api_software.md` §3.6/§8.5.
* The former layout-only `COPY_STRIDED` disabled-policy ExecuTorch issue is resolved by
  FALLBACK_CLASSIFY and covered by the positive `q_pte` assertion noted above (no longer an
  outstanding caveat).

### 4.1 Phase 6 adapter / contract / runtime verification (historical Phase 6 independently verified PASS — `V-STATIC-P6` `build/refactor/verify/P6/static/report.md`, `V-SIM-P6` `build/refactor/verify/P6/sim/report.md`; retained in the current P9.S3 working tree)

Phase 6 verification in the current working tree adds the following host-only suites and checks,
independently verified PASS by `V-STATIC-P6` (zero blocking defects; static report
`build/refactor/verify/P6/static/report.md`) and `V-SIM-P6` (48 suite-runs across 47 distinct
unittest modules, 350 test-runs / 344 distinct tests, 0 failures/errors/skips; reports
`build/refactor/verify/P6/sim/report.md` plus `part1`/`part2`/`part3`; no board tests):

* **`test/test_adapter_io_limits.py`** — ET/ORT adapters on 17-in/17-out models (>16 IO):
  standalone `LiteNPUBackend` 0-ULP (sync, async, BO/RAW views, threads), ET wrapper 34-arg
  `BackendInterface::execute` via context-owned wrapper view buffer, ORT direct C API and
  kernel-pool `KernelComputeV2` slot-owned view buffer 0-ULP; allocation-wrapper probes confirm
  0 per-execute adapter heap allocation and one-time per-context view allocation.
* **`test/test_partitioner_capability_rules.py`** — capability/constraint/fusion tables derived
  from `spec/ops.json` via `compiler/operators.py` with single-source feature/fusion predicates in
  `compiler/capabilities.py`, policy normalization, CORE_BASE Add/ReLU/Clip fusion
  predicate, deterministic `disabled`/`auto_cpu` split/diagnostics parity for ORT
  `ep_partitioner.py` and ET `aot_partitioner.py`.
* **`test/test_phase6_three_way_consistency.py`** — A-09 unified compiler plan/capability,
  partitioner decisions/diagnostics, and public C runtime (mock backend) load admission/0-ULP
  consistency, including layer flags/steps/features, fusion parity, standalone disabled/auto_cpu,
  CPU-only boundary splits, UINT8 dtype capability, and unsupported-attr deterministic rejects.
* **`test/test_descriptor_contract_gen.py`** — generated 64B `HWTileDesc` contract
  (`spec/plan_contract.json` -> `compiler/_hw_desc_contract_gen.py` /
  `driver/include/internal/litenpu_hw_desc_contract_gen.h`): Python/C field/bitfield parity,
  pack/unpack helpers, closed per-op/submode rule/feature/span/align/accounting evaluators,
  positive/negative/config cases, spec schema rejection and generator `--check`/tamper
  protection; `compiler/emulator.py` / private `compiler/emulator_math.py` read-only independence
  (guarded by `oracle_shared_math_symbol`).
* **`test/test_phase6_lint_rules.py`** — synthetic positive/negative tests for
  `tools/check_layers.py` rules `descriptor_emitter_reintroduction`,
  `descriptor_bitfield_mirror`, and `kernel_handwritten_op_branch` (at Phase 6 exit a single
  grandfathered `driver/kernel/core/npu_graph.c:npu_validate_and_account_desc` exemption was still
  present; Phase 7 removed it — see §4.2; zero new baseline entries).
* **`test/test_quant_layout_parity.py`** — shared scalar FP32 quant/dequant semantics in
  `litenpu_layout_f32.c` (`lp_layout_quantize_f32_scalar`/`lp_layout_dequantize_f32_scalar`)
  parity with `litenpu_cpu_quantize_f32`/`dequantize_f32`, fused strided/layout transforms, and
  independent NumPy reference.
* **`test/test_cpu_fallback_packed_weights.py`** — CPU-fallback packed-weight descriptor mapping
  (GEMM/CONV2D/DWCONV tile-packed; CONV_TRANSPOSE2D/PRELU/GROUPNORM/GATHER raw) with W8/W4/
  group-quant/depthwise/fused-LUT/deconv 0-ULP through the public mock runtime and preserved
  low-level raw `litenpu_cpu_exec_op` descriptor API.
* **`test/test_grouped_im2col_plan_parity.py`** — grouped CONV2D `IM2COL_NEEDED` per-group
  scratch reservation/reloc/template contract, emulator 0-ULP and per-group materialization.
* **`test/test_hw_im2col_prepass.py`** — executor HW `IM2COL_NEEDED` activation prepass
  materialization via approved `lp_layout_hw_input_prepass` +
  `lp_layout_hw_scratch_geom`/`_group_offset` helpers, multi-layer segment split/sync,
  grouped convoy per-group scratch, `pure_hw_single_seg=false`, async fallback/`prepare_async`
  reject, malformed flag rejection, direct-IO BO 0-ULP.
* **`test/test_runtime_direct_io_zero_copy.py`** — runner true direct-IO caller-BO bindings for
  eligible 1-in/1-out RAW INT8: runner staging copy passes/bytes 2→0 / 256→0 (and 0 for session
  batch) via `litenpu_runner_get_io_copy_stats`/`reset`; fallbacks (data pointers, aliased BOs,
  padded-row output) retain staging copies and 0-ULP. Framework wrapper LOGICAL paths still total
  4 boundary passes (2 staging + 2 runner workspace copies) and are not claimed as 0.
* **`test/test_runtime_alloc_reuse.py`** — staged sync/async/batch reuse, context-owned >16
  batch item buffer, >16 IO session tracking-list reuse, cache-disabled async staging reuse,
  0-ULP and all hook allocations released. Disclosed one-time allocations remain cold staging
  256 B, lazy >16 context capacity growth 544/768 B, and one-time async slot tracking 7616 B;
  no "zero on every first call" claim is made.
* **Demo/test v6 package migration** — `demo/app_common/gen_demo_models.py` compiles deterministic
  small ONNX models (mlp/mc/cnn/vit/post_gemm/post_w4) into v6 packages with clean-room
  `GoldenTileEmulator` golden vectors embedded in a generated header under `build/` (never
  committed); `demo/app_common/litenpu_demo_suite.c` executes them through
  `litenpu_model_load_buffer` + `litenpu_context_*`/runner APIs (no `litenpu_cmd_builder_t`/
  `litenpu_emit_*`/raw graph submission). Build wiring: `demo/baremetal/Makefile` (plus mock
  harness fixture generation in `test/test_v4_step2_driver_baremetal.py`),
  `demo/pcie_linux/build.sh --with-legacy-post`, `demo/zynq_linux/build.sh`; local test logs
  retain 0-ULP, multi-core >4GB, fault-recovery, and >2500-descriptor ring-streaming coverage.
* **Golden provenance** — historical single-file provenance refreezes after the Phase 6 grouped
  `IM2COL_NEEDED` change (`44a003d4…`) and later post-Phase-7 hardening (`1ebb6ee5…`; mixed
  ONCHIP/DDR slot-6, padded `FLATTEN_RESHAPE` identity-view compaction) are **superseded
  historical single-file `oracle.source_sha256` values**, not current manifest provenance, with
  frozen `.bin` files unchanged. Phase 3 P3.S1 split the clean-room oracle into
  `compiler/emulator.py` + private `compiler/emulator_math.py`; `test/golden/manifest.json` now
  records `oracle.source_path` (`compiler/emulator.py`), `oracle.source_paths` (both files),
  per-file `oracle.source_files` SHA-256 entries (`fe91be59…` / `dd66d838…`), and composite
  `oracle.source_sha256` (`9519848fef86b3170e1e6c3c86a370ac864d7426edccc162bd6aa6ca30981e0f`,
  SHA-256 over each declared path + NUL + file bytes + NUL in declared order; P8.S2 refreshed
  the oracle source provenance for generated-constants-only consumption while frozen `.bin`
  bytes stayed unchanged). `test_golden_corpus` validates all provenance fields plus tamper
  negatives (and explicit `python3 test/golden/freeze_corpus.py --refreeze` is required to
  rewrite the corpus). Fresh `test_golden_corpus`/`test_oracle_independence` runs PASS.
* **Structural/static checks** — independent `V-STATIC-P6` fresh checks report
  `python3 tools/gen_contracts.py --check` `Contract check OK` and `python3 tools/check_layers.py`
  `PASS: findings=103 baselined=103 non_baselined=0` with `tools/architecture_baseline.json`
  holding the same 27 entries (Phase 6 added no baseline exceptions); strict host/hosted/RV32
  freestanding 30/30 module compiles and prod/mock/kernel builds PASS; no RTL/kernel/UAPI/public
  API changes.
* **Adapter/profile limitations kept explicit** — ORT `OrtCustomOp::KernelComputeV2` is a
  synchronous callback (no ORT async API; additive direct `compute_batch` only); ORT/ET framework
  wrappers construct LOGICAL host views without BO/RAW so their CPU staging boundary remains,
  while standalone C/ET tensor-view APIs forward caller views (including BO/RAW) unchanged; ET
  async handles are context-local (same-thread lifecycle) and keep active async eviction
  protection until a matching terminal outcome/cancel (wrong/stale handles and timeouts do not
  clear it); its per-thread TLS cache has 16 slot mappings, and each handle retains at most
  `kMaxRetainedContexts = 8` contexts with token/lease-protected idle reuse/eviction (TLS
  eviction does not destroy contexts; handle destroy does); ET/ORT `last_error()` returns a
  mutex-protected per-thread snapshot. CPU-fallback
  packed-weight and HW-im2col/grouped fixes are exercised on the mock backend only; at Phase 6
  exit no kernel UAPI/behavior change had been made (Phase 7 later implemented the kernel
  table-driven validator, graph-create v2 reloc/OP_SET_BASE/NOP binding, UAPI ABI v3 and related
  runtime/backend/baremetal work — see §4.2).
* **Non-blocking verification notes** — pre-existing RV32 `__udivdi3`/`__umoddi3`/`__divdi3`
  helper refs in unchanged `litenpu_layout.o`/`litenpu_exec_io.o` were not introduced by Phase 6;
  at Phase 6 exit the kernel table-driven descriptor validator migration and its legacy lint
  exemption `driver/kernel/core/npu_graph.c:npu_validate_and_account_desc` were still pending
  (removed by Phase 7 §4.2); 3 Phase 6 suites carry conditional host-compiler skip guards
  (0 unconditional, 0 executed skips); unrelated `.gitignore` + an unrelated untracked
  coupling-plan note were excluded from the Phase 6 commit.

### 4.2 Phase 7 verification (independently verified PASS, host-only — no Phase 7 commit hash claimed)

Phase 7 wraps up software/backend/kernel implementation without changing RTL/targets/soc/frontend/
package ABI v6 or golden corpus. The Phase 7 tree contains (independently verified PASS by `V-STATIC-P7`
and `V-SIM-P7`; host-only, no board/hardware tests):

* **Generator / contract:** `tools/gen_contracts.py` enforces structural spec invariants (unique
  power-of-two dynamic feature bits derived from `spec/plan_contract.json`; no hardcoded
  `_HWD_FEATURE_NAMES`; closed enum/field invariants; `align_semantics: metadata_only` so
  `operand.align` is computed metadata, not enforced) and regenerates
  `compiler/_hw_desc_contract_gen.py` / `driver/include/internal/litenpu_hw_desc_contract_gen.h`;
  emitted templates/golden bytes are unchanged.
* **Loader Option A / emitter / boot ROM:** production `lp_pkg_load_and_validate_ctx()` /
  `lp_plan_validate_v6_package_ctx()` evaluates every template with the generated full-config
  evaluator (deterministic `ARENA_TOO_SMALL`/`HW_CAPS_MISMATCH`/`BAD_PACKAGE`/`INVALID_ARG`
  mapping; structural-only validation keeps fixture behavior via a context with
  `LP_PLAN_VALIDATION_FLAG_CHECK_DESC_CONFIG` clear, and loader view hardening is
  folded into the same single-pass validator call).
  `compiler/plan_emitter.py` runs a final `evaluate_descriptor(..., check_config=True)` gate over
  every emitted 64B template (TILE and pseudo descriptors; `PlanEmitterError` code
  `EMITTED_DESCRIPTOR_CONTRACT`); emitted outputs match pre-edit hashes. Read-only boot-ROM parity
  tests compare Python/C/boot-ROM enums/constants/packers without modifying `software/`.
* **Kernel / UAPI:** `driver/kernel/core/npu_graph.c` is a generic table-driven wrapper over the
  generated full-config evaluator; the legacy `npu_validate_and_account_desc` exemption set in
  `tools/check_layers.py` is empty. UAPI ABI is **v3**; graph-create v2 (`NPU_IOC_GRAPH_CREATE_V2`,
  24B `npu_graph_reloc_v2`) accepts address-free TILE/OP_SET_BASE/OP_NOP_FENCE templates and
  structural width32/width64 relocs, resolves BO bases/reloc deltas/bounds kernel-side, and keeps
  v1 graph create TILE-only/zero-reloc deterministic rejects. `NPU_BATCH_SPREAD` is removed/
  reserved-rejected (`-EOPNOTSUPP`; unknown `-EINVAL`), `GROUP_WAIT` maps to
  `NPU_BATCH_GROUP_FENCE`; batch/queue sync uses exact/coalesced ranges, inline fence/BO-ref
  storage, and `wait_seq`/IRQ wake while preserving the 10 ms wait slice. Kernel graph handles are
  cached per runner/segment (create once warm, destroy/teardown, stale-handle invalidation, 0
  leaks).
  P7.S1 shares the freestanding `litenpu_reloc_binding.c/.h` helper across kernel graph-create/queue validation and userspace validator/loader/runtime/scheduler/backends: kernel `npu_graph.c` independently validates every user descriptor/reloc and derives per-space `space_access_flags`; `npu_queue.c` derives binding READ/WRITE/NO_SYNC flags via `lp_reloc_binding_binding_flags_for_space` for validated graphs; `backend_npu_dev.c` forwards raw canonical UAPI relocs and BO handle/offset without flag synthesis; UAPI/v6 plan bytes/RTL are unchanged. Kernel-mode plan graph production (`litenpu_executor.c` graph builder + runner-owned canonical reloc scratch in `litenpu_runner_kg.c`, bounded `template_count * 24 B` for kernel-ops width64 plans) populates canonical raw width64 UAPI relocations for every `OP_SET_BASE` descriptor with plan `ABS_BASE`/`BASE_PLUS_OFFSET` kind/delta preserved and strips the template address payload to address-free zero before graph-key CRC computation (stable warm cached handles for non-cacheable caller static descriptor buffers); runtime-relocated width32 TILE fields are not re-emitted (no double translation), base-reg/no-reloc plans carry zero relocations, and legacy scheduler `graph->relocs` is still rejected by the kernel backend. Exact-capacity caller `static_desc_buf` (`static_desc_cap == desc_need`) allocates a dedicated bounded create-time host reloc scratch for kernel width64 plans (create-time host bytes + `template_count * 24 B`, warm allocation 0, caller buffer never overflowed); regression coverage in `test_kernel_graph_cache.py` exercises exact-cap static-desc width64 `OP_SET_BASE` first-run, warm cached-handle/CRC reuse, and strict fake-kernel reloc validation. `npu_queue.c` validated-graph flag derivation (including device-local NO_SYNC) and `test_kernel_graph_reloc_binding.py` independent fixed-role access tables are covered in the fresh suite.
* **Runtime/backend/baremetal/demo:** MF-22 bounded W=4 kernel batch group submission (one
  `submit_batch_ext`/one group wait per chunk; in-place workspace root grow keeps 3 root BOs; warm
  heap/BO alloc 0; 5-item 4+1 chunks; bounded staged cold allocations 3 calls/1280 B; serial W=1
  fallback when `submit_batch_ext` is absent); MF-23 backend per-batch scratch reuse (warm alloc 0),
  hash BO lookup (2048 BOs ~1.16–1.21 probes/lookup), zero-size `BO_SYNC` skip, per-BO lifecycle
  unchanged at 3 ioctls + 1 mmap (disclosed), runtime/session rollback; MF-24 baremetal range-aware
  cache with full-flush fallback on current LiteX VexRiscv and optional L2 range/`flush_l2_cache`;
  MF-25 demo/baremetal 64B stride/BO, range sync, L2 policy, POST gate, multi-IO fixes.
* **Measured §5.7 host/mock targets (board timing remains Phase 8):** pure 1-seg 3 sync runs 13
  ioctl-class (1 create+3 submit+3 wait+6 sync; baseline 15); hybrid 3-seg 3 runs 39
  (3+9+9+18; baseline 45); 3-item batch cold core 9 / warm 8; real-backend cold total 19 includes
  disclosed one-time workspace-slice grow (+10 ioctls: 3 `BO_CREATE`+3 `BO_MAP`+3 `BO_DESTROY`+
  1 `QUERY_DEVICE`, 3 mmap; warm <=9 ioctl-class) and one-time backend heap allocations
  (`backend_heap_alloc=6`: pre-P7.S1 historical 5 `graph_create` temp arrays + 1 batch scratch (P7.S1 removed graph-create temp arrays); warm 0); 3 model BOs
  shared across contexts (delta 0), 3 workspace roots/context, 0 leaked, warm alloc 0, explicit
  range BO_SYNC (0 full-BO/zero-size sentinel).
* **Tests / registry:** 13 new host-only suites (`test_boot_rom_contract_parity.py`,
  `test_emitter_full_config_gate.py`, `test_loader_validation_context.py`,
  `test_kernel_validator_parity_matrix.py`, `test_kernel_graph_reloc_binding.py`,
  `test_kernel_graph_cache.py`, `test_batch_flags_spread_group.py`,
  `test_batch_group_submission.py`, `test_mf22_kernel_queue.py`, `test_mf23_backend_kernel.py`,
  `test_mf23_runtime_session.py`, `test_baremetal_range_cache.py`, `test_baremetal_demo_mf25.py`)
  plus extended contract/kernel/runtime suites; current tree root count is **117
  `test/test_*.py`** (Phase 7 recorded 103 before the 11 later performance/hardening suites plus 2 Phase 2 validator/loader suites plus the P8.S7/P8.S8 `test_operator_registry.py` operator-registry parity/manual-mirror suite,
  including the RF-F1 regression `test/test_rf_f1_runtime_perf.py`: demoted-ONCHIP shared
  baked descriptors/batch4 pool budget, FORCE_CPU ONCHIP->DDR 0-ULP, sync/direct-IO cache
  counters, and batch/async sync budgets).
  `test_descriptor_contract_gen`/`test_kernel_validator_parity_matrix` cover the 107-case/307-row
  Python/C/kernel/mock matrix (301 mock-executed rows + 6 documented uint8-caps overflow skips).
  `test/test_v4_mf01_runner_baking.py` got a minimal test-only correction for legitimate one-time
  direct-BO `OP_SET_BASE` binding-setup cycles (repeated direct-BO steady cycles equal workspace
  cycles; <=2 setup cycles allowed; 0-ULP/stats/pin assertions unchanged; fresh PASS in `V-SIM-P7`
  runtime-cache `build/refactor/verify/P7/sim/runtime-cache/report.md`, superseding the earlier
  W6 log `build/refactor/P7/W6/test_v4_mf01_runner_baking.log`).
* **Independent verification PASS (host-only; no board/hardware tests):** per the P7 progress
  directive, `V-STATIC-P7` was split into `.contract`, `.kernel-uapi`, `.runtime-mf` and
  `V-SIM-P7` into `.contract`, `.kernel-uapi`, `.runtime-cache`, `.baremetal-queue`. All split
  reports PASS with zero blocking defects/failures/errors/executed skips:
  `build/refactor/verify/P7/static/{contract,kernel-uapi,runtime-mf}/report.md` (consolidated
  `build/refactor/verify/P7/static/report.md`) and
  `build/refactor/verify/P7/sim/{contract,kernel-uapi,runtime-cache,baremetal-queue}/report.md`
  (consolidated `build/refactor/verify/P7/sim/report.md`). Fresh totals: 51 contract tests
  (23 descriptor/loader/boot-ROM/emitter + 11 kernel parity matrix + 7 lint + 10 capability) +
  64 kernel-uapi (9+9+18+28) + 32 runtime-cache (3+23+6) + 22 baremetal-queue (10+6+6) =
  **169 fresh test-runs, 0 failures/errors/executed skips**, plus 4 unchanged suites
  (`test_plan_loader`, `test_schema_loader_parity`, `test_v6_clean_reject_e2e`,
  `test_plan_emitter_full`) reused-with-hash in `.contract`. Final-tree global gate logs
  (`build/refactor/verify/P7/static/global/`): `gen_contracts.py --check` `Contract check OK`,
  `check_layers.py` `PASS: findings=103 baselined=103 non_baselined=0`, `git diff --check` clean.
  No board/hardware test was performed in Phase 7 verification (ORCH post-P7 hardware test
  pending/separate; Phase 8 `V-HW-FINAL` remains board sign-off); per user directive `doc/` was
  not modified by this docs pass. Split-verification evidence registry:
  `build/refactor/P7/EVIDENCE_REGISTRY.md`.
* **Non-blocking residuals:** latent demo `FROM_DEV` direction risk on future invalidate-only
  range CPUs (current LiteX VexRiscv full-flush fallback is safe; revisit when range-invalidate
  CPUs are enabled); pre-existing kernel ONCHIP space-7 binding remains unimplemented/unclaimed;
  pre-existing `.gitignore`/`doc/` working-tree dirt is outside Phase 7 docs/verification edits.

---

## 5. Adding a new model or operator

1. Add the architecture proxy and catalog entry in `test/model_matrix/` (see its README).
2. Run `python3 test/model_matrix/run_matrix.py --models <name> --tiers ir,emulator,mockplan` and adjust the graph until required features match and no compute layer falls back; `mockplan` covers full CPU/layout opcodes, while truly unknown/unsupported opcodes fail loudly rather than silently skipping.
3. Also validate the proxy through the direct harness if needed: `python3 test/verify_harness.py --tiers ir,emulator,mockplan --models <name>`.
4. Update `docs/feature_compatibility_matrix.md` (and `docs/performance_estimation.md` if canonical MACs/weights changed).
5. For a new operator, follow the frozen C CPU fallback policy (`docs/operator_support.md` §6): extend `compiler/onnx_frontend/` and decompose/lower in `compiler/passes/*` into existing HW primitives/step kinds or existing frozen CPU ops; do **not** add new `LITENPU_OP_*` cases/branches/handlers/files/exports in `driver/common/litenpu_cpu_fallback*.c` / `litenpu_cpu_step*.c` (guarded by `tools/check_layers.py` `cpu_fallback_op_case_set`, `cpu_fallback_op_branch_set`, `cpu_fallback_file_set`, `cpu_fallback_symbol_set` — grouped `CPU_FALLBACK_FREEZE_RULES`, never baselined — and `test/test_p3a_boundary_rules.py`). Any exception requires a separate ADR + explicit user approval + an intentional whitelist/docs/test update; then add a `ModelSpec` to the harness so it gets swept automatically.

---

## 6. RTL and board verification (later phases)

The current P9.S3 working tree (atop the committed Phase 8 `b785924`) provides the
canonical host verification tiers (`ir`, `emulator`, `mockplan`), the Phase 5 production C
runtime/context/executor/scheduler host-mock suites (§4; Phase 5 independently verified PASS at
`V-STATIC-P5` `build/refactor/verify/P5/static/report.md` and `V-SIM-P5`
`build/refactor/verify/P5/sim/report.md`; committed at `0e4b5da`), the historical Phase 6
adapter/contract/runtime verification paths (§4.1; `V-STATIC-P6`/`V-SIM-P6` independently verified
PASS), the Phase 7 implementation paths/suites (§4.2; independently verified PASS by
`V-STATIC-P7`/`V-SIM-P7` host-only — 169 fresh test-runs, 0 failures/errors/executed skips, 4
reused-with-hash suites; no Phase 7 commit hash claimed; no board/hardware test performed), and
the retained C mock CommandRing 0-ULP proof (`test_plan_executor_serial.py`). RTL and
physical-board verification are added in later phases, with **final board verification planned
for Phase 8**; no board-level test is run or claimed before then. Do not interpret passes from `ir`, `emulator`, `mockplan`, or
host-mock C probes as RTL cycle/timing evidence or as a completed board sign-off.

For the production build/compile/bundle/preflight artifact workflow and board bring-up commands, see [`deployment_workflow.md`](deployment_workflow.md) and [`test/README.md`](../test/README.md).
