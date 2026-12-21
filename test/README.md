# `LiteNPU` Verification Suite & Reusable Harness (`test/`)

This directory contains the automated unit test suites, ABI/RTL contract checks, and the **reusable parameterized multi-tier 0-ULP verification harness (`test/harness/`)**.

Related contracts and references: [`docs/operator_support.md`](../docs/operator_support.md) §6 (frozen C CPU fallback surface, metadata single source, manual-mirror guard, operator intake) and [`docs/verification_guide.md`](../docs/verification_guide.md) (ownership rules/metrics and verification tiers).

> **Current P9.S3 working-tree status (Phase 8 complete and committed at `b785924`; P9.S1, P9.S2 and P9.S3 implementations in the working tree: shared adapter pure IO helper, non-test model/MNIST/CSR helpers with test-harness/bench-fixture re-exports, public `derive_dtypes_for_features`, canonical 23-field `hw_config` manifest via `HW_CONFIG_MANIFEST_KEYS`/`serialize_hw_config_manifest` with mapping-driven loader (legacy manifest/CSR aliases preserved, unknown keys ignored, malformed inputs rejected), and both `production_test_import` baseline exceptions removed -> 22 baseline entries, boot-ROM HAL requantization reuse (`litenpu_requantize_scalar`) plus CSR-offset/ABI-macro/requant/boot-magic/BAR parity tests, `check_layers.py` PASS findings=98 baselined=98 non_baselined=0; Phase 9 P9.S3 complete in the working tree; Phase 9 exit and commit pending; no Phase 9 commit claimed; Phase 7 baseline independently verified PASS — `V-STATIC-P7` `build/refactor/verify/P7/static/report.md` and split reports under `build/refactor/verify/P7/static/`; `V-SIM-P7` `build/refactor/verify/P7/sim/report.md` and split reports under `build/refactor/verify/P7/sim/`: 169 fresh test-runs (51 contract + 64 kernel-uapi + 32 runtime-cache + 22 baremetal-queue), 0 failures/errors/executed skips, 4 reused-with-hash suites in `.contract`; host-only verification — no board/hardware test performed, ORCH post-P7 hardware test pending/separate, board timing remains Phase 8 `V-HW-FINAL`; no Phase 7 commit hash claimed):** Phase 0/1/2/3A/3B are committed (`899b0ec`/`126679b`/`1b68961`/`1cbdef5`/`3696a2a`); Phase 5 is committed at `0e4b5da` and independently verified PASS (`V-STATIC-P5` `build/refactor/verify/P5/static/report.md`, `V-SIM-P5` `build/refactor/verify/P5/sim/report.md`); Phase 6 was independently verified PASS at its exit (`V-STATIC-P6` `build/refactor/verify/P6/static/report.md`, `V-SIM-P6` `build/refactor/verify/P6/sim/report.md`: 48 suite-runs/47 distinct modules, 350 test-runs/344 distinct tests, 0 failures/errors/skips; no Phase 6 commit hash claimed). Phase 7 implementation (retained in the committed tree) adds: generator structural invariants and dynamic capability features from `spec/plan_contract.json` with `align_semantics: metadata_only` (hardcoded `_HWD_FEATURE_NAMES` removed; generated Python/C artifacts refreshed; templates/golden unchanged); loader Option A production context (`lp_plan_validate_v6_package_ctx()`/`lp_pkg_load_and_validate_ctx()`) evaluating every template with generated full-config rules and deterministic error mapping while structural-only validation is available by clearing `LP_PLAN_VALIDATION_FLAG_CHECK_DESC_CONFIG`; compiler emitter final `evaluate_descriptor(check_config=True)` self-check (`EMITTED_DESCRIPTOR_CONTRACT`, emitted bytes unchanged) and read-only boot-ROM contract-parity tests; kernel table-driven generated full-config validator with the legacy lint exemption removed (`_KERNEL_LEGACY_OP_BRANCH_EXEMPTIONS` empty; 107-case/307-row Python/C/kernel/mock parity matrix, 301 mock rows + 6 documented uint8-caps overflow skips); kernel UAPI ABI v3 + graph-create v2 structural relocs and address-free TILE/OP_SET_BASE/OP_NOP_FENCE binding (v1 remains TILE-only/zero-reloc reject), `NPU_BATCH_SPREAD` removed/reserved-rejected (`-EOPNOTSUPP`; unknown `-EINVAL`), `GROUP_WAIT` mapped to `NPU_BATCH_GROUP_FENCE`, kernel graph handle cache/lifecycle (warm create once, destroy/stale invalidation, 0 leaks); MF-22 kernel inline fence/allocation reduction + exact/coalesced range `BO_SYNC` + `wait_seq`/IRQ/10 ms wait slice preserved and bounded W=4 runtime kernel batch group submission (one `submit_batch_ext`/one group wait per chunk, in-place workspace root grow keeps 3 root BOs, warm heap/BO alloc 0, 5-item 4+1 chunks, bounded staged cold allocations 3 calls/1280 B, serial W=1 fallback without `submit_batch_ext`); MF-23 backend batch scratch reuse (warm alloc 0), hash BO lookup (2048 BOs ~1.16–1.21 probes/lookup), zero-size `BO_SYNC` skip, per-BO lifecycle unchanged at 3 ioctls + 1 mmap (`BO_MAP` retained for UAPI-safe mmap offset, disclosed), runtime/session metrics/rollback; MF-24 baremetal range-aware cache with full-flush fallback (reference LiteX VexRiscv exposes no range D-cache APIs) and optional L2 range/`flush_l2_cache`; MF-25 demo/baremetal 64B stride/BO, range sync, L2 policy, POST gate and multi-IO fixes. Measured host/mock §5.7 targets: pure 1-seg 3 sync runs 13 ioctl-class (1 graph create+3 submit+3 wait+6 sync; baseline 15), hybrid 3-seg 3 runs 39 (3+9+9+18; baseline 45), 3-item batch cold core 9 / warm 8; real-backend cold total 19 includes disclosed one-time workspace-slice grow (+10: 3 `BO_CREATE`+3 `BO_MAP`+3 `BO_DESTROY`+1 `QUERY_DEVICE`, 3 mmap; warm <=9) and one-time backend heap allocations (`backend_heap_alloc=6`: pre-P7.S1 historical 5 `graph_create` temp arrays + 1 batch scratch (P7.S1 removed graph-create temp arrays); warm 0); model BOs 3 shared across contexts (delta 0), workspace 3 roots/context, 0 leaks, explicit range `BO_SYNC` (0 full-BO/zero-size sentinel); board timing remains Phase 8 `V-HW-FINAL`. The tree has **117 root `test/test_*.py` files** (13 Phase 7 suites, 11 later performance/hardening suites, 2 Phase 2 validator/loader suites, and the P8.S7/P8.S8 `test_operator_registry.py` operator-registry parity/manual-mirror suite listed in `test/README.md`); `test/test_v4_mf01_runner_baking.py` has a minimal test-only correction for direct-BO binding-setup `OP_SET_BASE` mock cycles (0-ULP/stats assertions unchanged; fresh PASS in `V-SIM-P7` runtime-cache, superseding the earlier W6 log). Split-verification evidence registry: `build/refactor/P7/EVIDENCE_REGISTRY.md`. Per user directive, `doc/` was left untouched and excluded from this docs pass. Host-only verification performed no board/hardware test (ORCH post-P7 hardware test pending/separate). Phase 7 adds 13 new host-only suites and extends existing contract/runtime/kernel suites; see §2/§3 and `build/refactor/P7/EVIDENCE_REGISTRY.md` for the split `V-STATIC-P7`/`V-SIM-P7` reuse map.
>
> **Runtime boundary (Phase 7 implementation, retained in the current P9.S3 working tree):** The C runtime executes v6 packages through the production mechanical serial ExecutionPlan executor and runner/context APIs (declared step order only, real 64B `HWTileDesc` templates patched via loader/binder relocations, `engine_id` classification-only resource selection, static `waits_on` validation, approved pure layout modules owning runtime transforms with `litenpu_exec_io.c` as sole user-tensor boundary in the split five-owner execution core, and order/liveness-aware coalesced exact-range boundary sync). Phase 7 implementation adds loader Option A full-config context validation, kernel table-driven full-config descriptor validation with no legacy exemption, address-free kernel graph-create v2 relocs/OP_SET_BASE/NOP binding, UAPI ABI v3 (SPREAD removed/reserved-rejected, GROUP_WAIT mapped to GROUP_FENCE), cached kernel graph handles, MF-22 bounded W=4 kernel batch group submission/range sync/wait semantics, MF-23 backend scratch reuse/hash BO lookup/zero-size sync skip/runtime rollback, MF-24 baremetal range-aware cache with documented full-flush fallback, and MF-25 baremetal demo fixes. `-9 LITENPU_ERR_UNSUPPORTED_OP` remains only for genuine unsupported capability/contract gates (for example active `tile_loop.pipe_depth > 0`, `LITENPU_BATCH_FLAG_SPREAD` reserved/removed bit, or unsupported op/dtype/layout combinations), not general production execution. **P7.S1 shared reloc/binding authority:** the freestanding helper `driver/common/litenpu_reloc_binding.c` + `driver/include/internal/litenpu_reloc_binding.h` (kernel shared subset `LITENPU_DRIVER_KERNEL_SHARED_SRCS`, `check_layers.py` owner group `reloc_binding`/shared-header/known-source registration and manifest `reloc_binding_helper`) is the single relocation/binding semantic implementation for width32 TILE field whitelist/field-space mapping, width64 address-free `OP_SET_BASE` resolution/payload-zero checks, base/offset/bias value resolution/template patching, bounds/span/address-fit checks, table validation, and per-space READ/WRITE/NO_SYNC derivation consuming generated `lp_hwd_*` contract constants. Kernel `npu_graph.c` still independently validates every user descriptor/reloc and derives `space_access_flags`; `npu_queue.c` derives binding sync flags from validated descriptor access; `backend_npu_dev.c` forwards raw canonical UAPI `npu_graph_reloc_v2`-layout relocs plus BO handle/offset only (no runtime->v2 dialect translation or READ/WRITE/NO_SYNC flag synthesis); validator, loader, runtime, scheduler, baremetal, and mock share the same helper. Kernel-mode plan graph production (`litenpu_executor.c` graph builder + runner-owned canonical reloc scratch in `litenpu_runner_kg.c`, bounded `template_count * 24 B` for kernel-ops width64 plans) populates canonical raw width64 UAPI relocations for every `OP_SET_BASE` descriptor with plan `ABS_BASE`/`BASE_PLUS_OFFSET` kind/delta preserved and strips the template address payload to address-free zero before graph-key CRC computation (stable warm cached handles for non-cacheable caller static descriptor buffers); exact-capacity caller `static_desc_buf` (`static_desc_cap == desc_need`) allocates a dedicated bounded create-time host reloc scratch (warm allocation 0, caller buffer never overflowed); runtime-relocated width32 TILE fields are not re-emitted (no double translation), base-reg/no-reloc plans carry zero relocations, and legacy scheduler `graph->relocs` is still rejected by the kernel backend. UAPI (`driver/kernel/include/uapi/litenpu.h`), v6 plan/schema/descriptor/reloc bytes, golden bytes, and RTL are unchanged. P7.S1 adds no new ownership metric keys (`tools/ownership_metrics.py --stage P7.S1` retains the 9-key P6 active set, rc=0, `threshold_failures=[]`); P7.S2 activates scheduler/kernel_core/kernel_bus field/include rules with `pending_legacy=[]` while keeping the same active set/thresholds, P7.S3 activates the 3 single-owner metrics (12-key P7.S3/P7 active set) and P8.S4 activates `validator_submodule_violations=0` (13-key active set), P8.S7 activates `operator_registry_parity_failures=0` (14-key active set), P8.S8 activates `operator_metadata_manual_mirror_findings=0` from the zero-baseline `operator_metadata_manual_mirror` mirror guard (15-key active set), and P8/P10 are fully active with that 15-key set. P7.S1 contract/static-authority/kernel-parity tests extend existing root suites and explicit probe compile lists include `litenpu_reloc_binding.c`; root test file count is now 117. **P7.S2 kernel/userspace scheduler boundary:** `driver/kernel/core/npu_queue.c` no longer includes `litenpu_internal.h` or dereferences userspace scheduler/device state (`ldev->cores`/`deferred_queue`/`job_slots`/`reserved`/`retired_*`); kernel core uses the narrow scheduler lifecycle APIs (`litenpu_sched_default_timeout_ms`, `litenpu_sched_watchdog_poll`, `litenpu_sched_release_begin`/`release_fence_locked`/`release_finish`) plus `litenpu_get_core_caps`/`litenpu_get_num_cores`. Kernel-shared build inputs are explicit in `driver/sources.mk`: `LITENPU_DRIVER_KERNEL_SHARED_SRCS` (bo, reloc_binding, scheduler, scheduler_wait), `LITENPU_DRIVER_KERNEL_SHARED_HDRS` (`litenpu_internal.h`), and `LITENPU_DRIVER_KERNEL_SHARED_INTERNAL_HDRS` (19 explicit internal headers staged by `driver/kernel/Makefile`; no wildcard); `check_layers.py` `kernel_shared` manifest validates those lists, kernel core/bus direct includes use an explicit allowed-header list (forbidding `litenpu_internal.h`, scheduler-private, runner/session/context/exec/model headers), and `litenpu_scheduler_internal.h` is restricted to scheduler owner files. The ownership manifest registers kernel-restricted scheduler/device/core-state/deferred/job-slot and session/context handle fields with pointer edges (`npu_dev.ldev -> litenpu_device_t`) and activates `scheduler`/`kernel_core`/`kernel_bus` at P7.S2; `tools/architecture_baseline.json` was narrowed at P7.S2 (legacy `kernel_core_userspace_include` exception removed; P9.S1 later removed both `production_test_import` adapter/demo exceptions leaving 22 entries; current `check_layers.py` PASS findings=98 baselined=98 non_baselined=0). `tools/ownership_metrics.py --stage P7.S2` keeps the fixed 9-key P6 active metric set/thresholds unchanged, enforces kernel/scheduler private-field/include zero via the activated groups, and reports `pending_legacy=[]` (scheduler-owned pending cleared); `--stage P7.S1`/`--stage P7.S2` active semantics are unchanged (9-key set; P7 metrics populated informationally); P7.S3/P7 activate the 12-key set with `prepared_graph_cross_layer_ptrs=0`/`session_executor_direct_kops=0`/`graph_handle_owner_violations=0` and `pending_legacy=[]`. **P7.S3 kernel batch/fence/graph-handle single-owner boundary:** scheduler thin APIs `litenpu_sched_is_kernel_backend`, `litenpu_sched_kernel_batch_supported`, `litenpu_sched_submit_batch_ext`, and `litenpu_sched_wait_fence_ext` carry kernel batch/fence delegation (alongside `litenpu_sched_ensure_kernel_graph`/`litenpu_sched_kernel_graph_release`/`litenpu_sched_kernel_graph_release_handle`); `litenpu_exec_core.c` batch orchestration and `litenpu_session.c`/`litenpu_executor.c` contain no direct `litenpu_kernel_backend_ops_t`/`kops` references and no `prepared_graph`/`prepared_bindings`/`kernel_graph_handle` internal pointer use. The runner kg cache is the single graph-handle owner: `litenpu_kernel_graph_key_t`/`litenpu_kernel_graph_entry_t`/`kg_cache` live only in runner-owned `litenpu_runner.h`/`litenpu_runner_private.h`/`litenpu_runner*.c`; `litenpu_runner_kernel_graph_cache_prepare`/`litenpu_runner_kernel_graph_cache_commit`/`litenpu_runner_kernel_graph_cache_release_uncached` plus `bind_request`/`commit_prepared`/`invalidate_active` centralize cache/commit/invalidate/release (stateless executor uses `litenpu_runner_t *graph_cache_owner`, `litenpu_exec_build_hw_graph_cached` takes no caller handle, and `litenpu_runner_async_t` request fields remain runner-owned internal/test boundary only). `driver/backends/backend_npu_dev.c` dropped the residual `litenpu_runner.h` include and `driver/backends/linux_file_io.c` uses public `litenpu.h` instead of `litenpu_session.h`; backend include-direction rules are active at P7.S3 (P9.S1 later removed both `production_test_import` adapter/demo exceptions leaving 22 baseline entries; current `check_layers.py` PASS findings=98 baselined=98 non_baselined=0). `check_layers.py` registers rules `prepared_graph_cross_layer_ptr`, `session_executor_direct_kops`, and `graph_handle_owner_violation` in `OWNERSHIP_RULES`/`RULE_NAMES` (never baselined) plus manifest `kernel_graph_boundary` (activation P7.S3, owner runner); `tools/ownership_metrics.py --stage P7.S3`/`--stage P7` activates the 12-key metric set (9 P6 keys + `prepared_graph_cross_layer_ptrs=0`, `session_executor_direct_kops=0`, `graph_handle_owner_violations=0`, real scanner counts, no `null`), P7.S1/P7.S2 keep the 9-key active set with P7 counts populated informationally, and P8.S4 activates validator submodule ownership (`validator_submodule_violations=0`, 13-key active set), P8.S7 activates `operator_registry_parity_failures=0` (14-key active set), P8.S8 activates `operator_metadata_manual_mirror_findings=0` from the zero-baseline `operator_metadata_manual_mirror` mirror guard (15-key active set), and P8/P10 are fully active with that 15-key set (`pending_legacy=[]`, 12/12 representative chains complete, `call_chain_max_hops<=3`, `direct_bypass_calls=0`). `test/test_ownership_rules.py` adds P7.S3 activation/manifest/scanner positive-negative/CLI-rc1-JSON tests, `test_architecture_boundaries.py` updates the exact `RULE_NAMES` set, and `test_p3a_boundary_rules.py` adds baseline-disjoint synthetic rule triggers. **P8 status (committed at `b785924`):** P8.S1/S2/S3/S4/S5/S6/S7/S8/S9 were completed and committed at `b785924`; P8.S9 docs/index closure is complete; Phase 9 P9.S1, P9.S2 and P9.S3 implementations are complete in the working tree (Phase 9 exit V-STATIC-P9/V-SIM-P9/PERF-P9 and commit pending; no Phase 9 commit claimed). Phase 8 compiler-runtime contract de-mirroring: P8.S1 adds the pure shared descriptor layout helper `compiler/desc_layout.py` (forbidden to the oracle); P8.S2 adds `spec/plan_contract.json` `enums.op_type` (32 canonical codes, exact prior values) + `enum_aliases.op_type` (`SOFTMAX -> SOFTMAX_FP32`; 33 `OpType.__members__`, alias identity/order) plus closed flag/subflag/AUX/layout/IO enums and `wire` LCP2/LOP1/V6IoRecord/GemmParams/epilogue/compute-payload constants, generating `compiler/_plan_contract_gen.py` (`LP_OP_TYPE_*`, alias, `LP_OP_TYPE_CODES/ALIASES/MEMBERS` + wire/offset/format metadata) and `driver/include/internal/litenpu_plan_contract_gen.h` (numeric macros incl. alias; strict C99 static-assert probe); `common.py`, `litenpu_hw_regs.h`, `plan_decode.c/.h`, `cpu_step.h`, `plan_payload.py`, and `emulator.py` consume generated constants/aliases only (emulator remains constants-only with no shared math; oracle independence keeps `desc_layout` forbidden and allows only pure generated constants); P8.S2 interface/parity/negative tests live in `test/test_common_abi.py`, `test/test_capability_matrix.py`, and `test/test_step_kind_coverage.py` (including duplicate-code/unknown-alias/alias-conflict/missing/extra generator fixture negatives and unchanged descriptor/golden byte hashes). P8.S3 mechanically splits the single-pass v6 package validator into five owner modules (`litenpu_plan_validator.c` plus `litenpu_plan_validator_plan.c`/`_reloc.c`/`_payload.c`/`_hardening.c`) behind declaration-only owner-internal `driver/include/internal/litenpu_plan_validator_internal.h`; `check_layers.py` registers all five sources/header in Phase 3A and `_KNOWN_COMMON_SRC`, applies the `litenpu_plan_validator*.c` layout-derivation prefix guard across all five modules, and adds the four new `.c` files/private header plus `litenpu_plan_validator_` prefix to the kernel core/bus forbidden sets (no new ownership rule/metric; `ownership_metrics.py --stage P8.S3` keeps the 12-key P7.S3/P7 active set); all nine direct validator harnesses compile/link all five modules through the shared `test.harness.validator_sources._validator_sources()` helper (re-exported from `test.harness`; P8.S5), and `test_kernel_validator_parity_matrix.py`/`test_phase6_lint_rules.py` use it for their five-module static/real-file checks (the shared `_validator_sources()` helper is also imported by `test_operator_registry.py` for frozen-surface probes); stale single-file validator comments are cleaned (comment-only in production C, token-identical), `test_phase6_lint_rules.py` covers all five validator `.c` files, and `test_p3a_boundary_rules.py` covers five-source prefix snapshots plus declaration-only header guard readiness; P8.S4 adds the zero-baseline `validator_submodule_ownership` rule (registered in `OWNERSHIP_RULES`/`RULE_NAMES`; manifest section registers the five validator owner groups `validator_main`/`validator_plan`/`validator_reloc`/`validator_payload`/`validator_hardening`, declaration-only owner-only `litenpu_plan_validator_internal.h`, and the 9 narrow cross-module APIs), enforces owner-only private-header includes and declaration-only body/mutable-global/function-macro rules plus cross-submodule static-helper/private-state/undeclared-call bans across all five `litenpu_plan_validator*.c`, folds the validator prefix layout-derivation hits into the same scanner, activates `validator_submodule_violations=0` (13-key P8.S4–S6 active set; P8.S7 adds `operator_registry_parity_failures=0` (14-key active set) and P8.S8 adds the zero-baseline `operator_metadata_manual_mirror_findings=0` mirror guard/metric (15-key active set)) with `ownership_metrics.py --stage P8.S4` rc=0/`threshold_failures=[]`, and adds `test_ownership_rules.py` P8.S4 manifest/scanner/metrics positive/negative tests plus `RULE_NAMES`/baseline-disjoint updates; error order/diagnostics and v6 schema/descriptor/reloc/plan/golden bytes are unchanged. No v6 schema/descriptor/reloc/plan/golden bytes changed; P5-P7 active metrics are unchanged and P8.S4 activates `validator_submodule_violations=0` (13-key active set), P8.S7 activates `operator_registry_parity_failures=0` (14-key active set), P8.S8 activates `operator_metadata_manual_mirror_findings=0` from the zero-baseline `operator_metadata_manual_mirror` mirror guard (15-key active set), and P8/P10 are fully active with that 15-key set. **P8.S6 operator metadata spec + generated tables (committed at `b785924`):** `spec/ops.json` (`schema_version` 1; unique layout: top-level `aliases`, 32 canonical `ops[]` entries with member-name-only `onnx_ops` lists and boolean `boundary_passthrough`, and 86 detailed top-level `onnx_ops[]` entries with closed diagnostic/liveness/frozen/role enums and `DequantizeLinear` as the single `dispatch=false` exception carrying `dispatch_note`) is validated by `tools/gen_contracts.py` `load_ops_spec` / `validate_ops_spec` / `render_contracts` / `--ops-spec` (explicit missing paths raise; only an omitted path with a missing fixture-root `spec/ops.json` falls back to the repo spec, matching `load_plan_spec`). `GENERATED_RELS` is now 9 with `compiler/_op_registry_gen.py` (`OP_REGISTRY`, `OP_CODES` referencing P8.S2 generated constants, `OP_ALIASES`, `OP_ORDER`, `ONNX_REGISTRY`, `ONNX_DISPATCH_OPS` (85), `ONNX_DISPATCH_EXCEPTIONS` (`dict[str,str]`, 1), `ONNX_NONLINEAR_OPS`, `ONNX_STATIC_CONST_OPS`, `OP_FROZEN_TOKENS`, `DIAGNOSTIC_GROUP_OPS`, `LIVENESS_FAMILY_OPS`) and `driver/include/internal/litenpu_op_registry_gen.h` (freestanding C99 static const tables + read-only inline `lp_op_registry_op_known()` / `lp_op_registry_liveness_family()`; no dynamic hooks/callbacks), both `DO NOT EDIT`. `tools/check_layers.py` exempts both generated files in `_HWD_GENERATED_CONTRACT_RELS` (and scans `_op_registry_gen.py` as approved pure generated data), `test_phase6_lint_rules.py` lists both generated exemptions, and `test_descriptor_contract_gen.py` / `test_capability_matrix.py` copy all three spec JSON files into fixture roots and cover 9-artifact tamper, fixture `spec/ops.json` tamper, legacy-root fallback, and explicit missing `--ops-spec` negatives. **P8.S7 operator metadata consumer migration + parity tests (committed at `b785924`):** `spec/ops.json` plus its 9 generated artifacts (`GENERATED_RELS=9`: the 7 earlier generated files plus `compiler/_op_registry_gen.py` and `driver/include/internal/litenpu_op_registry_gen.h`) are the single operator-metadata source, and the new thin pure-query `compiler/operators.py` (lazy export `litenpu.compiler.operators`; listed in `PHASE3A_APPROVED_PYTHON_RELS` as approved pure Python) is the single query truth source over those generated tables (no hand-maintained op/ONNX lists, no business logic, callbacks/hooks, or dynamic dispatch; mutable lookups return copies). `compiler/capabilities.py` builds `OperatorCapability`/`OnnxOpCapability` dataclasses/mappings from generated metadata via `operators` while keeping only feature predicates/fusion policy and the 3 hand policy sets (`_W4_DTYPE_CAPABLE_ONNX_OPS`, `_CORE_BASE_EPILOGUE_PRODUCERS`, `_CORE_BASE_BIAS_PRODUCERS`); `BOUNDARY_PASS_LAYER_OPS` is derived from `spec/ops.json` `boundary_passthrough` (canonical codes `{0,16,17,21}`, no literal). `compiler/compiler_diagnostics.py` diagnostic groups (`MAC`/`NORM`/`POINTWISE_SIMPLE`/`METADATA_CPU`), `compiler/onnx_frontend/utils.py` `_NONLINEAR_OPS`/`_STATIC_CONST_OPS`, and `compiler/frontend_onnx.py` dispatch keys (`_NODE_DISPATCH` keeps its 85 hand key->handler bindings and matches generated `ONNX_DISPATCH_OPS`; `DequantizeLinear` remains the single `ONNX_DISPATCH_EXCEPTIONS` `dict[str,str]` entry with exact spec note; 86 detailed ONNX ops total) derive from the generated registry. In C, `driver/common/litenpu_plan_validator_payload.c` calls generated `lp_op_registry_op_known()` (32-case switch removed) and `driver/common/litenpu_liveness.c` calls generated `lp_op_registry_liveness_family()` (family switch removed; unknown -> `UNKNOWN`, enum values unchanged). `test/test_operator_registry.py` adds non-tautological parity/tamper/negative coverage: spec<->generated Python/C<->`OpType`/aliases<->32 `OperatorCapability`/86 ONNX metadata fields<->diagnostic groups<->liveness all 256 codes<->frontend roles/dispatch/exception/nonlinear/static-const<->frozen P3 fallback sets<->`BOUNDARY_PASS_LAYER_OPS`<->7 exempt policy sets in spec/`OpType`<->`test/model_matrix` 27 ops/`test_step_kind_coverage` maps, plus the P8.S2 interface segment (33 `OpType` members/32 codes/alias identity/strict C99 probe/duplicate-code+unknown-alias+alias-conflict generator negatives). `tools/ownership_metrics.py --stage P8.S7` activates `operator_registry_parity_failures=0` as the 14-key active set (P8.S4 13 keys + parity); P8.S8 adds the zero-baseline `operator_metadata_manual_mirror` guard/allowlists (exact 7 exempt policy sets; `BOUNDARY_PASS_LAYER_OPS` spec-derived and not exempt; descriptor-opcode alias exception `LITENPU_HW_REGS_DESC_OPCODE_ALIASES` = `SET_BASE`/`NOP_FENCE`) and activates `operator_metadata_manual_mirror_findings=0` as the 15-key active set (P8/P10 fully active); P8.S9 docs/index closure is complete (committed at `b785924`); Phase 9 P9.S1, P9.S2 and P9.S3 implementations are complete in the working tree (Phase 9 exit V-STATIC-P9/V-SIM-P9/PERF-P9 and commit pending; no Phase 9 commit claimed). Current counts: 117 root `test/test_*.py`, 42 `driver/common/*.c`, literal stride/STRIDED/PAD64 grep 25/42 informational, profiling source-pattern audit 27 patterns across 9 files, `tools/architecture_baseline.json` 22 entries, `check_layers.py` `findings=98 baselined=98 non_baselined=0`. P8.S7 changes no RTL/UAPI/v6 schema/descriptor/reloc/plan/golden bytes (P3 frozen four files zero diff). **P8.S8 operator metadata manual-mirror guard/allowlists/docs (committed at `b785924`):** `tools/check_layers.py` registers the zero-baseline `operator_metadata_manual_mirror` rule (`OPERATOR_METADATA_RULES`, in `RULE_NAMES`) scanning module-level assignments in `compiler/capabilities.py`/`compiler/compiler_diagnostics.py`/`compiler/frontend_onnx.py`/`compiler/operators.py` + all `compiler/onnx_frontend/**/*.py` + all `compiler/passes/**/*.py` (generated `_op_registry_gen.py` exempt) plus C checks on `litenpu_plan_validator*.c`/`litenpu_liveness.c`/`litenpu_hw_regs.h`; `OPERATOR_METADATA_EXEMPT_SYMBOLS` is the exact 7 hand-written policy/fusion/lowering sets (`capabilities.py::_W4_DTYPE_CAPABLE_ONNX_OPS`/`_CORE_BASE_EPILOGUE_PRODUCERS`/`_CORE_BASE_BIAS_PRODUCERS`, `passes/entry_binding.py::_FUSABLE_PRE_OPS`/`_SPATIAL_POOL_OPS`, `passes/pad_elimination.py::_STRIDED_ENTRY_CONSUMER_OPS`, `passes/fallback_diagnostics.py::_GLUE_CPU_OPS`) whose members are enforced in `spec/ops.json`/`OpType` by `test_operator_registry.py`, `BOUNDARY_PASS_LAYER_OPS` is spec-derived from `boundary_passthrough` and is not exempt, and `LITENPU_HW_REGS_DESC_OPCODE_ALIASES = frozenset({"LITENPU_OP_SET_BASE", "LITENPU_OP_NOP_FENCE"})` is the explicit descriptor-opcode alias exception (from `LITENPU_DESC_OP_*`, not `OpType`); `tools/ownership_metrics.py --stage P8.S8` activates `operator_metadata_manual_mirror_findings=0` as the 15-key active set (P8/P10 fully active with the same 15-key set; P8.S9 uses the same set and docs/index closure is complete), `test/test_operator_registry.py` adds synthetic manual-mirror positive/negative cases, and `test/test_ownership_rules.py` adds P8.S8 activation tests; P8.S9 docs/index closure is complete (committed at `b785924`); Phase 9 P9.S1, P9.S2 and P9.S3 implementations are complete in the working tree (Phase 9 exit V-STATIC-P9/V-SIM-P9/PERF-P9 and commit pending; no Phase 9 commit claimed). Phase 6 single-emitter state is retained (`litenpu_emit_*`/`litenpu_cmd_builder_ops.c`/`litenpu_cmd_builder_internal.h` removed; `litenpu_cmd_builder.c` is a 149-line graph container/reloc/finalize module; `compiler/plan_emitter.py` sole op→64B `HWTileDesc` emitter; 42 `driver/common/*.c` modules including the P6.S1 split runner owner modules `litenpu_runner.c`/`_io`/`_templates`/`_kg`/`_async`/`_rows`). Phase 5/6 independent verification PASS reports remain historical; Phase 7 was independently verified PASS host-only (`V-STATIC-P7` `build/refactor/verify/P7/static/report.md`; `V-SIM-P7` `build/refactor/verify/P7/sim/report.md`: 169 fresh test-runs, 0 failures/errors/executed skips, 4 reused-with-hash suites; no Phase 7 commit hash claimed; no board/hardware test performed, ORCH post-P7 hardware test pending/separate).
> **P7.S2 kernel/userspace scheduler boundary (retained in current P9.S3 working tree):** kernel `npu_queue.c` uses narrow scheduler lifecycle APIs and no longer includes `litenpu_internal.h` or touches `ldev->cores`/`job_slots`/`deferred_queue`/`retired_*`; kernel-shared source/header/internal-header lists are explicit (`driver/sources.mk`), `kernel_shared` manifest + explicit direct-header allowlist + restricted `litenpu_scheduler_internal.h` are active, ownership baseline is 22 entries (98/98/0 check_layers; P9.S1 removed both `production_test_import` adapter/demo exceptions), and `--stage P7.S2` passes with `pending_legacy=[]`; P7.S3 activates `prepared_graph_cross_layer_ptrs=0`/`session_executor_direct_kops=0`/`graph_handle_owner_violations=0` (12-key P7.S3/P7 active set) and removes both residual include-direction violations (`backend_npu_dev.c` no `litenpu_runner.h`; `linux_file_io.c` uses public `litenpu.h`), with `pending_legacy=[]`. Host kernel harnesses that `#include "npu_queue.c"` (`test_mf22_kernel_queue`, `test_mf23_backend_kernel`, `test_v4_kernel_graph_and_uapi`) include `litenpu_internal.h` explicitly after it and stub the narrow scheduler lifecycle APIs with harness-local semantics (test-only include; kernel production core/bus remain forbidden from including `litenpu_internal.h`).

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

**P8.S9 docs/index closure (committed at `b785924`):** P8.S1–P8.S9 implementation stages were completed and committed at `b785924`; P8.S9 docs/index closure reconciles all tracked docs/README/AGENTS with the single operator-metadata source `spec/ops.json` + 9 generated artifacts (`GENERATED_RELS=9`) queried via thin pure-query `compiler/operators.py` (32 canonical ops/33 `OpType.__members__` with `SOFTMAX -> SOFTMAX_FP32`; 86 detailed ONNX ops; `DequantizeLinear` sole `dispatch=false` exception with `dispatch_note`, handled by the `OnnxFrontendContext` prepass/constant-expression path and no `_NODE_DISPATCH` handler), the zero-baseline `operator_metadata_manual_mirror` guard (`OPERATOR_METADATA_RULES`, exact 7 `OPERATOR_METADATA_EXEMPT_SYMBOLS`, spec-derived `BOUNDARY_PASS_LAYER_OPS` not exempt, descriptor-opcode aliases `LITENPU_OP_SET_BASE`/`LITENPU_OP_NOP_FENCE`), the frozen C CPU fallback surface (30 / 27 / 30 / 28 / 6) with new-operator intake only via `compiler/onnx_frontend/` + `compiler/passes/*` composing existing primitives, and the P5/P6 fixed header matrix (five execution-core owner `.c` files, opaque `litenpu_exec_core.h`, declaration-only `litenpu_exec_core_internal.h`/`litenpu_runner_internal.h`/`litenpu_plan_validator_internal.h`, owner-only layout `litenpu_model_internal.h` (`litenpu_model.c` only), owner-only private headers), runtime caller-allocated complete types in `litenpu_runtime.h` with narrow accessor/mutator-only access, single per-core error/diag owner policy, P5–P8 ownership guards/scanners in `tools/check_layers.py`, `tools/ownership_metrics.py --stage <id>` grammar (legal IDs exactly `P5.S2`/`P5.S3`/`P5.S4`/`P5`, `P6.S1`/`P6.S2`/`P6.S3`/`P6.S4`/`P6`, `P7.S1`/`P7.S2`/`P7.S3`/`P7`, `P8.S1`–`P8.S9`/`P8`, `P10.S1`/`P10.S2`/`P10`; `P5.S1`/unknown exits rc=2; threshold failure still writes JSON and exits rc=1; 15-key active set at `P8.S8`/`P8.S9`/`P8`/`P10.S1`/`P10.S2`/`P10`), and `test/test_ownership_rules.py` + `test/test_operator_registry.py` indexes. Explicit non-goals/deferred (future independent ADR under `doc/adr/` + explicit user approval required): operator recipe split (`compiler/ops/*`, OE2), generic versioned `OpRecord`/`ComputePayload` envelope or schema bump (OE1), L3/L4 new hardware-primitive governance (OE3), dynamic plugins/hooks/callback tables or function-pointer dispatch, new `LITENPU_OP_*`/C CPU fallback ops, and opaque runtime creation APIs/mandatory heap allocation. P8.S9 changes docs only (no production/tools/tests/spec/generated/RTL/targets/v6 schema or ABI changes) and cleans stale current-state references; Phase 8 was committed at `b785924`; Phase 9 P9.S1, P9.S2 and P9.S3 implementations are complete in the working tree (Phase 9 exit V-STATIC-P9/V-SIM-P9/PERF-P9 and commit pending; no Phase 9 commit claimed).

---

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
│   ├── backends.py                     # Host helpers: IR/emulator references, 64B v6 `V6IoRecord` ctypes, Migen RTL harness helpers
│   ├── validator_sources.py            # Shared `_validator_sources()` helper enumerating the five canonical `driver/common/litenpu_plan_validator*.c` owner modules for direct validator harnesses (P8.S5)
│   ├── mock_plan_runtime.py            # v6 ExecutionPlan mechanical mock/host runtime (`mockplan` tier: LCP2/OpRecord/IO, templates/relocs/tile-loop, full CPU/layout opcode coverage; unknown opcodes fail loudly)
│   ├── pipeline.py                     # Canonical-tier 0-ULP comparator (`TierMismatchError`), fallback & caps verifier
│   └── cli.py                          # CLI parser & batch runner (`python3 -m test.harness.cli ...`)
├── golden/                             # Frozen v6 numpy-oracle golden corpus (manifest + tiny .bin inputs/outputs + explicit refreeze script)
├── model_matrix/                       # v6 model matrix support artifacts (catalog, builders, verifier/runner/tests)
├── c_fixtures/                         # C11 `sizeof`/`offsetof` ABI checks, mock LiteX CSR headers, Phase 3A plan probe & Phase 4 `v6_loader_probe.c`/`v6_mock_ring_probe.c` (retained in Phase 5)
├── profiling/                          # Static structural/catalog/adapter/bare-metal profiling helpers
├── stage/                              # Local untracked archive of historical one-off scripts (NO `__init__.py`)
├── test_architecture_boundaries.py     # Architecture boundary guard tests backed by `tools/check_layers.py`
├── test_ownership_rules.py             # Ownership manifest/field/include-direction/header-matrix/session-shell/single-error-diag-owner/runner-split/runtime-caller-allocated-accessor/P6.S3-runtime-probe/P6.S4-call-chain/P7.S1-reloc-binding-registration/P7.S2-kernel-boundary/P7.S3-kernel-graph-boundary/P8.S4-validator-submodule-ownership/P8.S7-operator-parity/P8.S8-manual-mirror-metric guards + `tools/ownership_metrics.py` CLI/schema/activation tests (`OWNERSHIP_RULES`/`OPERATOR_METADATA_RULES`, synthetic positive/negative; P5.S2–P5.S4, P6.S1, P6.S2, P6.S3, P6.S4, P7.S1, P7.S2, P7.S3, P8.S4, P8.S7, P8.S8 15-key/P8/P10 active)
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
├── test_p3a_boundary_rules.py          # Phase 3A/3B/4 boundary + frozen C CPU-fallback lint rule tests backed by `tools/check_layers.py` (`cpu_fallback_op_case_set`, `cpu_fallback_op_branch_set`, `cpu_fallback_file_set`, `cpu_fallback_symbol_set` via `CPU_FALLBACK_FREEZE_RULES` + synthetic negatives)
├── test_harness_migen_guard.py         # Canonical-tier policy tests (`ir`, `emulator`, `mockplan`)
├── test_common_abi.py                  # DTypes, v6 `PkgV6Header`/`V6IoRecord` metadata, C ABI & requant; P8.S2 OpType 33/32 alias + strict C99 generated plan-contract probe
├── test_abi_compat.py                  # v6-only ABI/header/capability/packaging contract & clean-reject tests
├── test_capability_matrix.py           # Geometry/capabilities/diagnostics/spec contract matrix tests + P8.S2 op/wire parity, generator negative fixtures, descriptor/golden byte invariants, P8.S6 9-artifact tamper/fallback/--ops-spec fixture tests
├── test_operator_registry.py           # P8.S7/P8.S8 operator metadata registry parity/tamper/negative tests + manual-mirror guard: spec/ops.json <-> 9 generated artifacts <-> compiler/operators.py/consumers, P8.S2 OpType interface (33 members/32 codes/alias identity/strict C99 probe/generator negatives), frozen P3 fallback surfaces, liveness all 256 codes, dispatch/exception DequantizeLinear/nonlinear/static-const, diagnostic groups, BOUNDARY_PASS_LAYER_OPS, exact 7 exempt policy sets, model_matrix 27 ops/step-kind coverage; P8.S8 `operator_metadata_manual_mirror` positive/negative synthetic cases (legal calls/generated module/7 exempt symbols/LITENPU_OP_SET_BASE+NOP_FENCE pass; reintroduced literals/validator-liveness switches/hw_regs topology enum fail; comments/strings/tests/frozen untouched)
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
├── test_runner_row_resolution.py       # Phase 5 B-05 runner frozen-descriptor row-layout resolution (no heuristic ranking or hand row geometry; approved lp_layout_* delegation), Models A/B/C/D 0-ULP + conflict BAD_PLAN
├── test_executor_boundary_sync.py      # Phase 5 C-BLOCK-1 order/liveness-aware boundary sync (stale host TO_DEV preservation, partial exact ranges, hybrid/pure-HW 0-ULP)
├── test_adapter_io_limits.py           # Phase 6 ET/ORT >16 IO 0-ULP, BO/RAW passthrough, zero per-execute adapter heap allocation, one-time context view buffers
├── test_cpu_fallback_packed_weights.py # Phase 6 CPU-fallback packed-weight mapping (GEMM/CONV2D/DWCONV tile-packed; CONV_TRANSPOSE2D/PRELU/GROUPNORM/GATHER raw) 0-ULP mock runtime + raw descriptor API
├── test_descriptor_contract_gen.py     # Phase 6/7 generated HWTileDesc contract: Python/C parity, rules/evaluator/span/feature/account, generator structural invariants/dynamic features, align metadata-only, schema negative, --check/tamper (P8.S6 9 artifacts + ops-spec tamper/fallback/missing), emulator independence
├── test_grouped_im2col_plan_parity.py  # Phase 6 grouped CONV2D IM2COL_NEEDED per-group scratch reservation/relocs/templates + emulator 0-ULP
├── test_hw_im2col_prepass.py           # Phase 6 executor HW IM2COL_NEEDED prepass via lp_layout_* helpers, multi-layer split/sync, grouped scratch, direct BO 0-ULP
├── test_partitioner_capability_rules.py # Phase 6 single-source capability/fusion/constraint rules + ORT/ET deterministic split/diagnostics parity
├── test_phase6_lint_rules.py           # Phase 6/7 descriptor_emitter_reintroduction/descriptor_bitfield_mirror/kernel_handwritten_op_branch synthetic + real-tree guard tests (Phase 7 kernel exemption set empty; P8.S6 generated `_op_registry_gen` exemptions)
├── test_phase6_three_way_consistency.py # Phase 6 A-09 compiler/partitioner/runtime three-way capability/plan/0-ULP consistency tests
├── test_quant_layout_parity.py         # Phase 6 shared scalar FP32 quant/dequant semantics parity (CPU helpers vs fused layout primitives vs NumPy)
├── test_runtime_alloc_reuse.py         # Phase 6 staged sync/async/batch reuse, >16 batch item context buffer, >16 IO tracking reuse, 0-ULP allocation checks
├── test_runtime_direct_io_zero_copy.py # Phase 6 runner caller-BO direct-IO zero-copy: copy passes/bytes 2->0/256->0 for eligible RAW INT8 + fallback copy preservation 0-ULP
├── test_boot_rom_contract_parity.py     # P9.S3 boot-ROM/HAL CSR-offset, ABI macro, requant, boot-magic/BAR parity (read-only; strict C99 probes + mutation negatives)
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
├── test_baremetal_demo_mf25.py          # Phase 7 MF-25 demo/baremetal 64B stride/BO, range sync, L2 policy, POST gate/scope, multi-IO, CRC protocol + RV32 compile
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
├── test_targets_contract.py            # Board-target contract check across `targets/*.py`
├── test_targets_rk_xcku5p.py           # AliExpress RK-XCKU5P target elaboration checks
├── test_deploy_scripts.py              # Offline safety checks for `deploy/pcie_reload.sh` and `demo/pcie_linux/build.sh`
├── test_mnist_demo.py                  # MNIST MLP & Conv+BN-fused CNN training + INT8 QDQ ONNX export
├── test_multi_output_e2e.py            # Multi-output & edge-case E2E verification suite (v6 package/IO/clean-reject; no slow `migen.sim`)
├── test_e2e_operator_matrix.py         # Canonical multi-scale × 6-distribution × fallback 0-ULP matrix (`ir`/`emulator`)
├── test_perf_structures.py             # Fast structural performance/architecture baseline invariants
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
# Run the full canonical unit test suite (v6 ABI/compiler/oracle/loader/harness, Phase 5
# runtime/context/scheduler/executor suites, Phase 6 adapter/contract/lint/runtime suites,
# Phase 7 generator/loader/boot-ROM/emitter/kernel/UAPI/MF-22/23/24/25 suites, Core RTL, DMA,
# SoC & E2E Matrix)
# Current tree: 117 `test/test_*.py` files, all canonical unittest suites
# (13 Phase 7 suites plus 11 later performance/hardening suites plus 2 Phase 2 validator/loader suites plus the P8.S7/P8.S8 `test_operator_registry.py` operator-registry parity/manual-mirror suite listed in §2); discover collects these plus
# `test/model_matrix/test_model_matrix.py`. No full-discovery collected-test count is claimed by
# this README. Historical independent verification PASS: Phase 5 (build/refactor/verify/P5/static/
# report.md, build/refactor/verify/P5/sim/report.md; committed at 0e4b5da) and Phase 6
# (V-STATIC-P6 build/refactor/verify/P6/static/report.md zero blocking defects; V-SIM-P6
# build/refactor/verify/P6/sim/report.md 48 suite-runs/47 distinct modules, 350 test-runs/344
# distinct tests, 0 failures/errors/skips). Phase 7 implementation (retained in the committed tree)
# was independently verified PASS host-only (V-STATIC-P7 build/refactor/verify/P7/static/report.md;
# V-SIM-P7 build/refactor/verify/P7/sim/report.md: 169 fresh test-runs, 0 failures/errors/executed
# skips, 4 reused-with-hash suites; no Phase 7 commit hash claimed; no board/hardware test
# performed, ORCH post-P7 hardware test pending/separate); split-verification evidence registry:
# build/refactor/P7/EVIDENCE_REGISTRY.md.
python3 -m unittest discover -s test -v

# Phase 5 runtime/context/scheduler/executor targeted suites (local implementation logs exist;
# Phase 5 independently verified PASS: build/refactor/verify/P5/static/report.md and
# build/refactor/verify/P5/sim/report.md)
python3 -m unittest \
  test.test_context_concurrency test.test_runtime_scheduler test.test_model_residency \
  test.test_bo_pin_lifecycle test.test_plan_executor_serial \
  test.test_layout_rows_copy test.test_layout_runtime_residuals \
  test.test_runtime_capabilities test.test_runtime_direct_io \
  test.test_runtime_pool_config test.test_onchip_reservation \
  test.test_mixed_onchip_slot_fallback \
  test.test_runner_destroy_dma_coherent test.test_kernel_profile_consistency \
  test.test_runner_row_resolution test.test_executor_boundary_sync -v

# Phase 6 adapter/contract/lint/runtime suites (historical Phase 6 verification PASS:
# build/refactor/verify/P6/static/report.md, build/refactor/verify/P6/sim/report.md)
python3 -m unittest \
  test.test_adapter_io_limits test.test_cpu_fallback_packed_weights \
  test.test_descriptor_contract_gen test.test_grouped_im2col_plan_parity \
  test.test_hw_im2col_prepass test.test_partitioner_capability_rules \
  test.test_phase6_lint_rules test.test_phase6_three_way_consistency \
  test.test_quant_layout_parity test.test_runtime_alloc_reuse \
  test.test_runtime_direct_io_zero_copy -v

# Phase 7 host-only suites (independently verified PASS:
# build/refactor/verify/P7/static/report.md, build/refactor/verify/P7/sim/report.md;
# split-verification reuse map: build/refactor/P7/EVIDENCE_REGISTRY.md)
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
  Phase 6 implementation (11 suites: adapter IO limits, capability/partitioner rules,
  three-way consistency, descriptor contract generation, lint rules, quant/layout parity,
  CPU-fallback packed weights, HW im2col prepass, grouped im2col plan parity, runtime allocation
  reuse, direct-IO zero-copy) was independently verified PASS at Phase 6 exit (`V-STATIC-P6`
  `build/refactor/verify/P6/static/report.md` zero blocking defects; `V-SIM-P6`
  `build/refactor/verify/P6/sim/report.md`: 48 suite-runs/47 distinct modules, 350 test-runs/344
  distinct tests, 0 failures/errors/skips); implementation logs remain under `build/refactor/P6/`.
  Phase 7 implementation adds 13 host-only suites (generator/loader/boot-ROM/emitter contract,
  kernel parity/UAPI v3 graph v2 reloc-binding/graph cache, batch flags SPREAD removal/GROUP_WAIT
  mapping, MF-22 kernel queue + W=4 runtime batch group submission, MF-23 backend/runtime session
  metrics, MF-24 baremetal range cache, MF-25 demo/baremetal) and 107-case/307-row parity matrix
  (301 mock rows + 6 documented uint8-caps overflow skips); independently verified PASS host-only
  by `V-STATIC-P7` (`build/refactor/verify/P7/static/report.md`) and `V-SIM-P7`
  (`build/refactor/verify/P7/sim/report.md`: 169 fresh test-runs, 0 failures/errors/executed skips,
  4 reused-with-hash suites; no Phase 7 commit hash claimed; no board/hardware test performed,
  ORCH post-P7 hardware test pending/separate; logs under `build/refactor/P7/`, reuse map
  `build/refactor/P7/EVIDENCE_REGISTRY.md`). Measured host/mock
  §5.7 targets: pure 3-run 13 ioctl-class, hybrid 39, 3-item batch cold core 9 / warm 8,
  real-backend cold 19 with disclosed one-time workspace grow +10 and one-time
  `backend_heap_alloc=6` (pre-P7.S1 historical 5 `graph_create` temp arrays + 1 batch scratch (P7.S1 removed graph-create temp arrays); warm 0), warm alloc 0,
  3 model BOs shared / 3 workspace roots per context, explicit-range BO_SYNC (0 sentinel). One existing documented opt-in
  `LITENPU_MATRIX_SIM` skip remains for the slow full-sweep unittest. No silent fallback is
  claimed. Phase 5 production runtime/context/executor verification is performed by root C
  mock-backend suites (`test_context_concurrency.py`, `test_runtime_scheduler.py`,
  `test_model_residency.py`, `test_bo_pin_lifecycle.py`, `test_plan_executor_serial.py`,
  `test_layout_rows_copy.py`, `test_runtime_capabilities.py`,
  `test_runtime_direct_io.py`, `test_runtime_pool_config.py`, `test_onchip_reservation.py`, `test_mixed_onchip_slot_fallback.py`,
  `test_runner_destroy_dma_coherent.py`, `test_kernel_profile_consistency.py`,
  `test_runner_row_resolution.py`, `test_executor_boundary_sync.py`,
  `test_layout_runtime_residuals.py`) plus Phase 6 suites listed above, not by a harness tier;
  runtime layout/stride/tail/weight/tile/group geometry lives in approved `litenpu_layout.c`/
  `litenpu_layout_f32.c`/`litenpu_layout_runtime.c` + `litenpu_layout_view.c` helper modules with
  `litenpu_exec_io.c` user-tensor boundary (split execution core owners `litenpu_exec_core.c`,
  `litenpu_exec_io.c`, `litenpu_exec_shape_cache.c`, `litenpu_exec_async.c`,
  `litenpu_exec_error.c`); Phase 6 single-emitter state removes `litenpu_emit_*` and
  `litenpu_cmd_builder_ops.c`/`litenpu_cmd_builder_internal.h`, shrinks `litenpu_cmd_builder.c` to
  a 149-line graph container/reloc/finalize module, and makes `compiler/plan_emitter.py` the sole
  emitter (§5.7 raw grep informational).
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
- Boundary lint rules live in `tools/check_layers.py`
  (`ownership_private_field_access`, `ownership_include_direction`,
  `session_shell_ownership`, `single_error_diag_owner_failures`,
  `validator_submodule_ownership` — grouped `OWNERSHIP_RULES`,
  never baselined, with `OWNERSHIP_MANIFEST` field/pointer-edge/header-matrix checks for the
  five-owner split execution core (`litenpu_exec_{core,io,shape_cache,async,error}.c` and fixed
  header matrix), P5.S3 session/context shell allowlist (`litenpu_session.c`/`.h` only;
  `litenpu_session_internal.h` deleted), handle field whitelist
  `{core, owns_heap_struct, static_slot}`, macro/loop/direct-call/context-bound-storage/LOC
  checks, P5.S4 single error/diag owner (unique public `char last_error[]` in
  `litenpu_exec_error_internal.h` `struct litenpu_exec_error_state`, which also holds the
  internal `ctx_last_error[]` + `err_spin`; no global/static/by-value owner-state objects,
  non-core pointer fields, or context/session/runner/delegate copies; no public
  `litenpu_load_diag_t` fields/copies in context/session/runner/delegate/core; runtime internal
  `lp_load_diag_t` only `litenpu_rt_model.load_diag`/`litenpu_rt_workspace.diag` owner fields with
  const getters; one non-static pure converter `litenpu_exec_error_load_diag_convert()` in
  `litenpu_exec_error.c`; duplicate/wrong-file/static helpers, aliases, comments/strings and
  multiline macro handling), P6.S1 runner split ownership (`runner` owner group covers
  `litenpu_runner.c`, `litenpu_runner_io.c`, `litenpu_runner_templates.c`,
  `litenpu_runner_kg.c`, `litenpu_runner_async.c`, `litenpu_runner_rows.c`; declaration-only
  `litenpu_runner_internal.h` allowed for runner modules plus existing core callers
  `litenpu_exec_{core,io,async}.c`; owner-only declaration-only type layout
  `litenpu_runner_private.h` with explicit `allowed_headers` edge to
  `litenpu_runner_internal.h`; no function bodies/static inline logic/mutable globals; all new
  runner `.c`/`.h` plus prefix `litenpu_runner_` covered by kernel forbidden basename/prefix
  rules), P6.S2 runtime caller-allocated ownership (`runtime` owner group
  `litenpu_runtime.c`/`litenpu_runtime_diag.c`; complete `litenpu_rt_sync_state_t`/
  `litenpu_rt_model_t`/`litenpu_rt_workspace_t` definitions remain in shared internal
  `litenpu_runtime.h` with accessor-backed `readonly_fields` vs owner-private mutable fields;
  `runtime_caller_allocated` manifest verifies 88 required narrow accessor/mutator declarations in
  `litenpu_runtime.h` and non-static definitions in `litenpu_runtime.c`; production non-owner
  direct/value/deref/cast/alias/chained/accessor-return field accesses are rejected by
  module-level type binding while `litenpu_runtime.h` remains include-allowed), P6.S3 runtime
  probe guard (`runtime_probe_direct_field_access` scans embedded C harness strings in
  `test/test_*.py`/`test/profiling/**/*.py` excluding `test/test_ownership_rules.py`; direct
  field accesses on `litenpu_rt_model_t`/`litenpu_rt_workspace_t`/`litenpu_rt_sync_state_t`
  including `*.sync_state->field` fail while full-type stack/static declarations, accessor
  calls, and `litenpu_rt_workspace_cfg_t::sync_state` assignment are allowed; all §4.1 runtime
  probes are migrated), P6.S4 representative call-chain audit (`call_chain_max_hops<=3`,
  `direct_bypass_calls=0`, all 12 representative `call_chains[].complete=true`, no representative
  `unresolved_calls`; selected-chain unresolved non-ops/external symbols fail
  `call_chain_incomplete:<entry>`, auxiliary unknown symbols remain informational only;
  `ownership_forwarding_only_wrapper_findings()` with
  `OWNERSHIP_MANIFEST["call_chain_forwarding_wrapper_allowlist"]` rejects new forwarding-only
  wrappers on representative chains; kernel graph handles are owned solely by the runner
  (`litenpu_runner_kernel_graph_bind_request`/`commit_prepared`/`invalidate_active`)), and
  P7.S1 registers the shared freestanding relocation/binding authority `driver/common/litenpu_reloc_binding.c` + `driver/include/internal/litenpu_reloc_binding.h` (kernel shared subset, `reloc_binding` owner group activation P7.S1, shared header, manifest `reloc_binding_helper`) and adds no new active metric keys: `--stage P7.S1` keeps the 9-key P6 active set/thresholds (P7.S2 activates scheduler/kernel_core/kernel_bus field/include rules with `pending_legacy=[]` while keeping the same active set/thresholds; P7.S3 activates `prepared_graph_cross_layer_ptrs=0`/`session_executor_direct_kops=0`/`graph_handle_owner_violations=0` (12-key P7.S3/P7 active set), P8.S4 activates `validator_submodule_violations=0` (13-key active set), P8.S7 activates `operator_registry_parity_failures=0` (14-key active set), P8.S8 activates `operator_metadata_manual_mirror_findings=0` from the zero-baseline `operator_metadata_manual_mirror` mirror guard (15-key active set), and P8/P10 are fully active with that 15-key set), while `test_reloc_contract.py` adds the shared helper C contract probe + single-authority static guard, `test_kernel_graph_reloc_binding.py` adds kernel space-access derivation parity, and `test_kernel_validator_parity_matrix.py`/`test_batch_flags_spread_group.py`/`test_ownership_rules.py` add delegation/registration/activation checks; explicit C probe compile lists include `litenpu_reloc_binding.c`, and root test file count is now 117.
  `tools/ownership_metrics.py --stage <id>` stage JSON gates
  (`P5.S2` two metrics; `P5.S3` adds `session_shell_violations=0`; `P5.S4`/`P5` add
  `single_error_diag_owner_failures=0`, `last_error_storage_declarations==1`,
  `single_error_diag_owner_conversion_helpers`, recorded `call_chain_hop_baseline=3` with
  `call_chain_max_hops<=3`, `direct_bypass_calls=0`, and complete representative chains;
  `P6.S1` activates runner split include-direction/restricted-header edges while runner/runtime
  private fields remain informational `pending_legacy` until `P6.S2`; `P6.S2` keeps the same
  active metric keys/thresholds while activating runtime/runner/executor/liveness/layout/plan_cache/bo/backend/cmd_builder/cpu_fallback/diag_* owner-group field rules (P7.S2 activates scheduler/kernel_core/kernel_bus groups and kernel-restricted device/core-state/session/context fields, clearing scheduler pending_legacy) and reporting informational
  `metrics.runtime_caller_allocated_contract_failures`; `P6.S3` completes the runtime/workspace/
  model/sync probe migration and activates `runtime_probe_direct_field_accesses=0` with
  runtime/workspace `pending_legacy=[]`, `cross_layer_private_field_accesses=0`, and
  `ownership_include_direction=0`; P6.S3/S4/P6/P7/P8/P10 retain it, P6.S2 keeps its original
  active keys/thresholds, `P6.S4`/`P6` enforce the same 9-key P6 active set plus the final
  representative call-chain audit (public Context/Session -> Tier1 execution core -> Tier2
  runner/executor/scheduler/runtime helpers -> Tier3 `backend_ops`/backend leaf; scanner resolves
  header-defined helpers, calls inside conditions/parentheses, and skips indirect function-pointer
  calls; `ownership_forwarding_only_wrapper_findings()` rejects unallowlisted forwarding-only
  wrappers on representative chains), and P5.S2/P5.S3 activation remains unchanged); `legacy_hardware_template_marker`, `phase3a_dynamic_hook_dispatch`,
  `layout_primitive_ownership`, `validator_layout_derivation`,
  `mock_hardware_overlap_claim`, `loader_layout_derivation`, `oracle_independence_import`,
  `oracle_shared_math_symbol`, `legacy_pkg_abi_version_min`, `legacy_v5_package_surface`,
  `cpu_fallback_op_case_set`, `cpu_fallback_op_branch_set`, `cpu_fallback_file_set`,
  `cpu_fallback_symbol_set` (the four grouped as `CPU_FALLBACK_FREEZE_RULES`; never baselined),
  plus Phase 3B removal/URI rules); `oracle_shared_math_symbol` locks the clean-room oracle
  modules (`compiler/emulator.py`, private `compiler/emulator_math.py`) to allowlisted pure
  `litenpu.common` constants/types while rejecting shared math/packing/geometry symbols,
  aliases/relative imports/`getattr`/string references (`test/test_oracle_independence.py` +
  synthetic cases in `test/test_p3a_boundary_rules.py`). The baseline JSON tracks existing
  exceptions and new non-baselined findings must remain zero.
  Removed v5 paths are guarded against reintroduction (`test/pkg_compiler/`,
  `test/c_fixtures/pkg_header_check.c`; `test/test_v6_only_package.py` and `test/test_abi_compat.py`
  cover the current v6-only contract). Phase 5 added
  `litenpu_scheduler_wait.c`/`litenpu_scheduler_internal.h` to the kernel-shared common set plus
  approved layout ownership/header rules for explicit pure primitive modules `litenpu_layout.c`/
  `litenpu_layout_f32.c`/`litenpu_layout_runtime.c` + helper-only `litenpu_layout_view.c`
  (declaration-only `litenpu_layout.h`/`litenpu_layout_view.h`; unapproved `litenpu_layout*.c/.h`
  paths rejected), plus `test/test_layout_runtime_residuals.py` for cross-module hand-layout
  static guards and wrapper delegation; B-01/B-02/B-04 pruned 6 stale source-list entries and
  removed 12 live `getenv`/weak/platform-macro baseline entries (22 narrow live baseline entries remain; P9.S1 removed both `production_test_import` adapter/demo exceptions, P7.S2 removed the legacy `kernel_core_userspace_include` exception from the 25 baseline exceptions left after the P6.S1 profiling-probe source-list cleanup, and P6.S1 also migrated the profiling probe backend list to `driver/sources.mk`). Phase 6 added active rules `descriptor_emitter_reintroduction`,
  `descriptor_bitfield_mirror`, and `kernel_handwritten_op_branch`; Phase 7 W1 rewrote
  `driver/kernel/core/npu_graph.c` table-driven so `_KERNEL_LEGACY_OP_BRANCH_EXEMPTIONS` is now
  empty and the full no-op-branch rule applies to all kernel sources (baseline
  `tools/architecture_baseline.json` now 22 entries (P9.S1 removed both `production_test_import` adapter/demo exceptions from the 24 exceptions left at P7.S2; P7.S2 had removed legacy `kernel_core_userspace_include` from 25 at P6.S1); `check_layers.py` `PASS: findings=98 baselined=98 non_baselined=0`) with
  `test/test_phase6_lint_rules.py`. Phase 7 W0 made the generated contract consume dynamic
  capability features/structural spec invariants (`align_semantics: metadata_only`). Current-tree
  checks log `python3 tools/check_layers.py` `PASS: findings=98 baselined=98
  non_baselined=0` and `python3 tools/gen_contracts.py --check` `Contract check OK` (historical
  Phase 7 per-WP checks under `build/refactor/P7/W6/` and `build/refactor/verify/P7/static/global/`;
  independent `V-STATIC-P7`/`V-SIM-P7` PASS host-only: 169 fresh test-runs, 0 failures/errors/
  executed skips, 4 reused-with-hash suites; no Phase 7 commit hash claimed; no board/hardware
  test performed, ORCH post-P7 hardware test pending/separate).
  Phase 5/6 independent PASS reports remain historical; strict host/RV32 30/30 compiles and
  prod/mock/kernel builds were verified at Phase 6 exit; §5.7 raw grep modules informational only. Per user directive `doc/` was left untouched/excluded.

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
`test/harness/models.py` re-exports the fluent ONNX QDQ/W4A8 builders (`OnnxQDQGraphBuilder`) and parametric architecture factories implemented in the non-test shared module `litenpu.model_builders` (same names and `ModelSpec` catalog) covering arbitrary dimensions (`M=1, 7, 29`, `C=3, 24, 40`, `S=50, 197`, `K=1024`, wide spatial `H/W`, multi-block depth). The MNIST trainer/exporter and dataset helpers live in `litenpu.mnist_demo` / `litenpu.mnist_dataset`, with compatibility re-exports under `bench/fixtures/mnist/`:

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
