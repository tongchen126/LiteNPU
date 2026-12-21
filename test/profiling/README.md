# `test/profiling` — Static Structural, Driver & Bare-Metal Profiling Helpers

Fast, host-only profiling helpers for models in `test/onnx_models/`. The toolkit
performs compile/structural analysis, static adapter/driver boundary analysis,
current bare-metal main static/RV32 audits, and an optional host `mock://` runner
probe. No RTL simulation, Vivado/FPGA execution, or kernel driver is required.

All generated artifacts belong under relative `build/` (for example
`build/refactor/baseline/` or `build/profiling/_cache/`). No production source
files are modified; all toolkit code lives under `test/profiling/`.

> **Current P9.S3 working-tree status (Phase 8 complete and committed at `b785924`; P9.S1, P9.S2 and P9.S3 implementations in the working tree: shared adapter pure IO helper, non-test model/MNIST/CSR helpers with test-harness/bench-fixture re-exports, public `derive_dtypes_for_features`, canonical 23-field `hw_config` manifest via `HW_CONFIG_MANIFEST_KEYS`/`serialize_hw_config_manifest` with mapping-driven loader (legacy manifest/CSR aliases preserved, unknown keys ignored, malformed inputs rejected), and both `production_test_import` baseline exceptions removed -> 22 baseline entries, boot-ROM HAL requantization reuse (`litenpu_requantize_scalar`) plus CSR-offset/ABI-macro/requant/boot-magic/BAR parity tests, `check_layers.py` PASS findings=98 baselined=98 non_baselined=0; Phase 9 P9.S3 complete in the working tree; Phase 9 exit and commit pending; no Phase 9 commit claimed; Phase 7 baseline independently verified PASS — `V-STATIC-P7` `build/refactor/verify/P7/static/report.md` and split reports under `build/refactor/verify/P7/static/`; `V-SIM-P7` `build/refactor/verify/P7/sim/report.md` and split reports under `build/refactor/verify/P7/sim/`: 169 fresh test-runs, 0 failures/errors/executed skips, 4 reused-with-hash suites in `.contract`; host-only verification — no board/hardware test performed, ORCH post-P7 hardware test pending/separate, board timing remains Phase 8 `V-HW-FINAL`; no Phase 7 commit hash claimed):**
> Phase 4 v6-only compiler/loader/oracle/harness baseline remains in tree; Phase 5 is committed at `0e4b5da` and independently verified PASS (`V-STATIC-P5` `build/refactor/verify/P5/static/report.md`, `V-SIM-P5` `build/refactor/verify/P5/sim/report.md`); Phase 6 was independently verified PASS at its exit (`V-STATIC-P6` `build/refactor/verify/P6/static/report.md`, `V-SIM-P6` `build/refactor/verify/P6/sim/report.md`: 48 suite-runs/47 distinct modules, 350 test-runs/344 distinct tests, 0 failures/errors/skips) and its profiling updates remain: `adapter_analysis.py` models the thin-adapter boundary (ORT shared model + per-request context pool; ET shared model + per-thread TLS context; both execute via public `litenpu_context_*`; framework wrappers still build LOGICAL host views without BOs so the structural copy-pass model is unchanged; `direct_io_eligibility.adapter_path_zero_copy_bo_possible` is `True` for direct C/ET standalone tensor-view APIs forwarding caller BO/RAW views, not framework wrappers); source-pattern audit has 27 patterns across 9 files and all hit >0 (P6.S1 retargeted `runner_async_requires_pure_hw` to `litenpu_runner_async.c`). Phase 7 implementation present in the working tree adds: generator structural invariants/dynamic capability features from `spec/plan_contract.json` (`align_semantics: metadata_only`, no hardcoded `_HWD_FEATURE_NAMES`), loader Option A full-config context validation (structural-only validation selected by clearing `LP_PLAN_VALIDATION_FLAG_CHECK_DESC_CONFIG`), compiler emitter `check_config` self-check and read-only boot-ROM parity tests, kernel table-driven generated full-config validator with the legacy lint exemption removed (`_KERNEL_LEGACY_OP_BRANCH_EXEMPTIONS` empty; current `check_layers` PASS findings=98 baselined=98 non_baselined=0; 22 baseline entries after P7.S2 removed the legacy kernel_core_userspace_include exception from the 25 entries left after the P6.S1 profiling-probe source-list cleanup), kernel UAPI ABI v3 + graph-create v2 address-free reloc/OP_SET_BASE/NOP binding, SPREAD removed/reserved-rejected and GROUP_WAIT mapped to GROUP_FENCE, graph handle cache/lifecycle, MF-22 kernel queue + W=4 batch group submission, MF-23 backend scratch/hash-BO/zero-size sync skip, MF-24 baremetal range-aware cache with full-flush fallback on current LiteX VexRiscv, and MF-25 demo/baremetal fixes. Measured host/mock §5.7 targets are recorded in the Phase 7 WP reports and evidence registry (`build/refactor/P7/EVIDENCE_REGISTRY.md`): pure 3-run 13 ioctl-class, hybrid 39, 3-item batch cold core 9 / warm 8, real-backend cold 19 with disclosed one-time workspace grow +10 and one-time `backend_heap_alloc=6` (pre-P7.S1 historical 5 `graph_create` temp arrays + 1 batch scratch (P7.S1 removed graph-create temp arrays); warm 0), warm alloc 0, 3 model BOs shared / 3 workspace roots per context, explicit-range BO_SYNC (0 sentinel). Production execution/baking goes through the runtime/executor paths; `-9 LITENPU_ERR_UNSUPPORTED_OP` remains only for genuine unsupported capability/contract gates (for example active `tile_loop.pipe_depth > 0`, `LITENPU_BATCH_FLAG_SPREAD` reserved/removed bit, unsupported op/dtype/layout combinations), not general runner/session execution. The tree has **117 root `test/test_*.py` files** (13 Phase 7 suites, 11 later performance/hardening suites, 2 Phase 2 validator/loader suites, and the P8.S7/P8.S8 `test_operator_registry.py` operator-registry parity/manual-mirror suite; `test/test_v4_mf01_runner_baking.py` has a minimal test-only direct-BO binding-setup cycle correction, fresh PASS in `V-SIM-P7` runtime-cache, superseding the earlier W6 log). Phase 8 board verification remains planned/not claimed; no board/hardware test was performed in Phase 7 verification (ORCH post-P7 hardware test pending/separate); `doc/` was left untouched/excluded per user directive.
P5.S2–P5.S4, P6.S1, P6.S2, P6.S3, P6.S4, P7.S1, P7.S2, P7.S3, P8.S4/P8.S5/P8.S6/P8.S7/P8.S8 ownership/complexity gates (`tools/check_layers.py` `OWNERSHIP_RULES` including `session_shell_ownership`, `single_error_diag_owner_failures`, runner-split header rules, runtime caller-allocated `runtime_caller_allocated` field/accessor contract, P6.S3 `runtime_probe_direct_field_access`, P6.S4 representative call-chain/wrapper audit `ownership_forwarding_only_wrapper_findings()`, P7.S3 `prepared_graph_cross_layer_ptr`/`session_executor_direct_kops`/`graph_handle_owner_violation`, and P8.S4 `validator_submodule_ownership` (five validator owner groups, declaration-only owner-only `litenpu_plan_validator_internal.h`, 9 narrow cross-module APIs, prefix layout-derivation folded into `validator_submodule_violations=0`); `tools/ownership_metrics.py --stage P5.S2`/`--stage P5.S3`/`--stage P5.S4`/`--stage P5`/`--stage P6.S1`/`--stage P6.S2`/`--stage P6.S3`/`--stage P6.S4`/`--stage P6`/`--stage P7.S1`/`--stage P7.S2`/`--stage P7.S3`/`--stage P7`/`--stage P8.S4`/`--stage P8.S5`/`--stage P8.S6`/`--stage P8.S7`/`--stage P8.S8`/`--stage P8.S9`/`--stage P8`/`--stage P10.S1`/`--stage P10.S2`/`--stage P10`; `test/test_ownership_rules.py` plus `test/test_operator_registry.py` operator-metadata registry parity/tamper/negative + P8.S8 manual-mirror guard checks) are host-only static checks and do not modify profiling methodology; session/context thin-shell checks, the single per-core error/diag owner (`litenpu_exec_error.c`), and the P6.S1 runner split (`litenpu_runner.c`, `litenpu_runner_io.c`, `litenpu_runner_templates.c`, `litenpu_runner_kg.c`, `litenpu_runner_async.c`, `litenpu_runner_rows.c` behind declaration-only `litenpu_runner_internal.h` plus owner-only `litenpu_runner_private.h`) leave the profiling static source manifests tracking all split core/runner owner files through the derived common glob and explicit static scan lists. P6.S3 completes the runtime/workspace/model/sync probe migration to narrow accessors (full-type stack/static allocation and `litenpu_rt_workspace_cfg_t::sync_state` remain allowed; no test field-exposing headers/macros) and activates `runtime_probe_direct_field_accesses=0`; the guard scans embedded C harness strings in `test/test_*.py` and `test/profiling/**/*.py` (excluding the guard fixture suite `test/test_ownership_rules.py`), and the profiling helper modules carry no direct runtime-struct field accesses. P6.S4 completes the forwarding-wrapper/call-chain audit (`--stage P6.S4`/`--stage P6`): public Context/Session entries resolve through Tier1 execution core into Tier2 runner/executor/scheduler/runtime helpers and a Tier3 `backend_ops`/backend leaf with `max_public_to_leaf_hops<=3`, `direct_bypass_calls=0`, all 12 representative `call_chains[].complete=true`, and no representative `unresolved_calls`; unallowlisted forwarding-only wrappers on representative chains are rejected by `ownership_forwarding_only_wrapper_findings()` (existing same-tier adapter wrappers remain allowlisted), and profiling methodology/read-only static analysis are unchanged. **P7.S2 kernel/userspace scheduler boundary:** `driver/kernel/core/npu_queue.c` no longer includes `litenpu_internal.h` or dereferences userspace scheduler/device state (`ldev->cores`/`deferred_queue`/`job_slots`/`reserved`/`retired_*`); kernel core uses the narrow scheduler lifecycle APIs (`litenpu_sched_default_timeout_ms`, `litenpu_sched_watchdog_poll`, `litenpu_sched_release_begin`/`release_fence_locked`/`release_finish`) plus `litenpu_get_core_caps`/`litenpu_get_num_cores`. Kernel-shared build inputs are explicit in `driver/sources.mk`: `LITENPU_DRIVER_KERNEL_SHARED_SRCS` (bo, reloc_binding, scheduler, scheduler_wait), `LITENPU_DRIVER_KERNEL_SHARED_HDRS` (`litenpu_internal.h`), and `LITENPU_DRIVER_KERNEL_SHARED_INTERNAL_HDRS` (19 explicit internal headers staged by `driver/kernel/Makefile`; no wildcard); `check_layers.py` `kernel_shared` manifest validates those lists, kernel core/bus direct includes use an explicit allowed-header list (forbidding `litenpu_internal.h`, scheduler-private, runner/session/context/exec/model headers), and `litenpu_scheduler_internal.h` is restricted to scheduler owner files. The ownership manifest registers kernel-restricted scheduler/device/core-state/deferred/job-slot and session/context handle fields with pointer edges (`npu_dev.ldev -> litenpu_device_t`) and activates `scheduler`/`kernel_core`/`kernel_bus` at P7.S2; `tools/architecture_baseline.json` was narrowed at P7.S2 (legacy `kernel_core_userspace_include` exception removed; P9.S1 later removed both `production_test_import` adapter/demo exceptions leaving 22 entries; current `check_layers.py` PASS findings=98 baselined=98 non_baselined=0). `tools/ownership_metrics.py --stage P7.S2` keeps the fixed 9-key P6 active metric set/thresholds unchanged, enforces kernel/scheduler private-field/include zero via the activated groups, and reports `pending_legacy=[]` (scheduler-owned pending cleared); `--stage P7.S1`/`--stage P7.S2` active semantics are unchanged (9-key set; P7 metrics populated informationally); P7.S3/P7 activate the 12-key set with `prepared_graph_cross_layer_ptrs=0`/`session_executor_direct_kops=0`/`graph_handle_owner_violations=0` and `pending_legacy=[]`. **P7.S3 kernel batch/fence/graph-handle single-owner boundary:** scheduler thin APIs `litenpu_sched_is_kernel_backend`, `litenpu_sched_kernel_batch_supported`, `litenpu_sched_submit_batch_ext`, and `litenpu_sched_wait_fence_ext` carry kernel batch/fence delegation (alongside `litenpu_sched_ensure_kernel_graph`/`litenpu_sched_kernel_graph_release`/`litenpu_sched_kernel_graph_release_handle`); `litenpu_exec_core.c` batch orchestration and `litenpu_session.c`/`litenpu_executor.c` contain no direct `litenpu_kernel_backend_ops_t`/`kops` references and no `prepared_graph`/`prepared_bindings`/`kernel_graph_handle` internal pointer use. The runner kg cache is the single graph-handle owner: `litenpu_kernel_graph_key_t`/`litenpu_kernel_graph_entry_t`/`kg_cache` live only in runner-owned `litenpu_runner.h`/`litenpu_runner_private.h`/`litenpu_runner*.c`; `litenpu_runner_kernel_graph_cache_prepare`/`litenpu_runner_kernel_graph_cache_commit`/`litenpu_runner_kernel_graph_cache_release_uncached` plus `bind_request`/`commit_prepared`/`invalidate_active` centralize cache/commit/invalidate/release (stateless executor uses `litenpu_runner_t *graph_cache_owner`, `litenpu_exec_build_hw_graph_cached` takes no caller handle, and `litenpu_runner_async_t` request fields remain runner-owned internal/test boundary only). `driver/backends/backend_npu_dev.c` dropped the residual `litenpu_runner.h` include and `driver/backends/linux_file_io.c` uses public `litenpu.h` instead of `litenpu_session.h`; backend include-direction rules are active at P7.S3 (P9.S1 later removed both `production_test_import` adapter/demo exceptions leaving 22 baseline entries; current `check_layers.py` PASS findings=98 baselined=98 non_baselined=0). `check_layers.py` registers rules `prepared_graph_cross_layer_ptr`, `session_executor_direct_kops`, and `graph_handle_owner_violation` in `OWNERSHIP_RULES`/`RULE_NAMES` (never baselined) plus manifest `kernel_graph_boundary` (activation P7.S3, owner runner); `tools/ownership_metrics.py --stage P7.S3`/`--stage P7` activates the 12-key metric set (9 P6 keys + `prepared_graph_cross_layer_ptrs=0`, `session_executor_direct_kops=0`, `graph_handle_owner_violations=0`, real scanner counts, no `null`), P7.S1/P7.S2 keep the 9-key active set with P7 counts populated informationally, and P8.S4 activates validator submodule ownership (`validator_submodule_violations=0`, 13-key active set), P8.S7 activates `operator_registry_parity_failures=0` (14-key active set), P8.S8 activates `operator_metadata_manual_mirror_findings=0` from the zero-baseline `operator_metadata_manual_mirror` mirror guard (15-key active set), and P8/P10 are fully active with that 15-key set (`pending_legacy=[]`, 12/12 representative chains complete, `call_chain_max_hops<=3`, `direct_bypass_calls=0`). `test/test_ownership_rules.py` adds P7.S3 activation/manifest/scanner positive-negative/CLI-rc1-JSON tests, `test_architecture_boundaries.py` updates the exact `RULE_NAMES` set, and `test_p3a_boundary_rules.py` adds baseline-disjoint synthetic rule triggers. **P8 status (committed at `b785924`):** P8.S1/S2/S3/S4/S5/S6/S7/S8/S9 were completed and committed at `b785924`; P8.S9 docs/index closure is complete; Phase 9 P9.S1, P9.S2 and P9.S3 implementations are complete in the working tree (Phase 9 exit V-STATIC-P9/V-SIM-P9/PERF-P9 and commit pending; no Phase 9 commit claimed). P8.S1 adds the pure shared descriptor layout helper `compiler/desc_layout.py` (shared by `layout_normalize.py`/`plan_emitter.py`, forbidden to the oracle); P8.S2 adds `spec/plan_contract.json` `enums.op_type` (32 canonical names/codes, exact prior values) + `enum_aliases.op_type` (`SOFTMAX -> SOFTMAX_FP32`; 33 `OpType.__members__`, alias identity/order) plus closed operator flag/subflag/AUX/layout/IO enums and `wire` LCP2/LOP1/V6IoRecord/GemmParams/epilogue/compute-payload constants, with `tools/gen_contracts.py --check` validating uniqueness/aliases/closed wire layout and generating `compiler/_plan_contract_gen.py` (`LP_OP_TYPE_<CANONICAL>`, `LP_OP_TYPE_SOFTMAX` alias, `LP_OP_TYPE_CODES/ALIASES/MEMBERS` + wire/offset/format metadata) and `driver/include/internal/litenpu_plan_contract_gen.h` (numeric macros incl. alias; strict C99 static-assert probe); `common.py`, `litenpu_hw_regs.h`, `plan_decode.c/.h`, `cpu_step.h`, `plan_payload.py`, and `emulator.py` consume generated constants/aliases only (emulator remains constants-only with no shared math; oracle independence keeps `desc_layout` forbidden and allows only pure generated constants); P8.S2 interface/parity/negative tests live in `test/test_common_abi.py` (33 members/32 codes/alias identity, strict C99 static-assert probe over generated + consumer headers, flags/subflags/wire parity), `test/test_capability_matrix.py` (spec/generated/Python/C/consumer parity, duplicate-code/unknown-alias/alias-conflict/missing/extra generator fixture negatives, unchanged descriptor/golden byte hashes), and `test/test_step_kind_coverage.py` (32 canonical OpType map coverage/alias). P8.S3 mechanically splits the single-pass v6 package validator into five owner modules (`litenpu_plan_validator.c` plus `litenpu_plan_validator_plan.c`/`_reloc.c`/`_payload.c`/`_hardening.c`) behind declaration-only owner-internal `driver/include/internal/litenpu_plan_validator_internal.h`; `check_layers.py` registers all five sources/header in Phase 3A and `_KNOWN_COMMON_SRC`, applies the `litenpu_plan_validator*.c` layout-derivation prefix guard across all five modules, and adds the four new `.c` files/private header plus `litenpu_plan_validator_` prefix to the kernel core/bus forbidden sets (no new ownership rule/metric; `ownership_metrics.py --stage P8.S3` keeps the 12-key P7.S3/P7 active set); all nine direct validator harnesses compile/link all five modules through the shared `test.harness.validator_sources._validator_sources()` helper (re-exported from `test.harness`; P8.S5), and `test_kernel_validator_parity_matrix.py`/`test_phase6_lint_rules.py` use it for their five-module static/real-file checks; stale single-file validator comments are cleaned (comment-only in production C, token-identical), `test_phase6_lint_rules.py` covers all five validator `.c` files, and `test_p3a_boundary_rules.py` covers five-source prefix snapshots plus declaration-only header guard readiness; P8.S4 adds the zero-baseline `validator_submodule_ownership` rule (registered in `OWNERSHIP_RULES`/`RULE_NAMES`; manifest section registers the five validator owner groups `validator_main`/`validator_plan`/`validator_reloc`/`validator_payload`/`validator_hardening`, declaration-only owner-only `litenpu_plan_validator_internal.h`, and the 9 narrow cross-module APIs), enforces owner-only private-header includes and declaration-only body/mutable-global/function-macro rules plus cross-submodule static-helper/private-state/undeclared-call bans across all five `litenpu_plan_validator*.c`, folds the validator prefix layout-derivation hits into the same scanner, activates `validator_submodule_violations=0` (13-key P8.S4–S6 active set; P8.S7 adds `operator_registry_parity_failures=0` (14-key active set) and P8.S8 adds the zero-baseline `operator_metadata_manual_mirror_findings=0` mirror guard/metric (15-key active set)) with `ownership_metrics.py --stage P8.S4` rc=0/`threshold_failures=[]`, and adds `test_ownership_rules.py` P8.S4 manifest/scanner/metrics positive/negative tests plus `RULE_NAMES`/baseline-disjoint updates; error order/diagnostics and v6 schema/descriptor/reloc/plan/golden bytes are unchanged. No v6 schema/descriptor/reloc/plan/golden bytes changed; P8.S2 adds no new active ownership/operator metrics (existing P5–P7 active set unchanged; P8.S4 activates `validator_submodule_violations=0` (13-key active set), P8.S7 activates `operator_registry_parity_failures=0` (14-key active set), P8.S8 activates `operator_metadata_manual_mirror_findings=0` from the zero-baseline `operator_metadata_manual_mirror` mirror guard (15-key active set), and P8/P10 are fully active with that 15-key set). **P8.S6 operator metadata spec + generated tables (committed at `b785924`):** `spec/ops.json` (`schema_version` 1; unique layout: top-level `aliases`, 32 canonical `ops[]` entries with member-name-only `onnx_ops` lists and boolean `boundary_passthrough`, and 86 detailed top-level `onnx_ops[]` entries with closed diagnostic/liveness/frozen/role enums and `DequantizeLinear` as the single `dispatch=false` exception carrying `dispatch_note`) is validated by `tools/gen_contracts.py` `load_ops_spec` / `validate_ops_spec` / `render_contracts` / `--ops-spec` (explicit missing paths raise; only an omitted path with a missing fixture-root `spec/ops.json` falls back to the repo spec, matching `load_plan_spec`). `GENERATED_RELS` is now 9 with `compiler/_op_registry_gen.py` (`OP_REGISTRY`, `OP_CODES` referencing P8.S2 generated constants, `OP_ALIASES`, `OP_ORDER`, `ONNX_REGISTRY`, `ONNX_DISPATCH_OPS` (85), `ONNX_DISPATCH_EXCEPTIONS` (`dict[str,str]`, 1), `ONNX_NONLINEAR_OPS`, `ONNX_STATIC_CONST_OPS`, `OP_FROZEN_TOKENS`, `DIAGNOSTIC_GROUP_OPS`, `LIVENESS_FAMILY_OPS`) and `driver/include/internal/litenpu_op_registry_gen.h` (freestanding C99 static const tables + read-only inline `lp_op_registry_op_known()` / `lp_op_registry_liveness_family()`; no dynamic hooks/callbacks), both `DO NOT EDIT`. `tools/check_layers.py` exempts both generated files in `_HWD_GENERATED_CONTRACT_RELS` (and scans `_op_registry_gen.py` as approved pure generated data), `test_phase6_lint_rules.py` lists both generated exemptions, and `test_descriptor_contract_gen.py` / `test_capability_matrix.py` copy all three spec JSON files into fixture roots and cover 9-artifact tamper, fixture `spec/ops.json` tamper, legacy-root fallback, and explicit missing `--ops-spec` negatives. **P8.S7 operator metadata consumer migration + parity tests (committed at `b785924`):** `spec/ops.json` plus its 9 generated artifacts (`GENERATED_RELS=9`: the 7 earlier generated files plus `compiler/_op_registry_gen.py` and `driver/include/internal/litenpu_op_registry_gen.h`) are the single operator-metadata source, and the new thin pure-query `compiler/operators.py` (lazy export `litenpu.compiler.operators`; listed in `PHASE3A_APPROVED_PYTHON_RELS` as approved pure Python) is the single query truth source over those generated tables (no hand-maintained op/ONNX lists, no business logic, callbacks/hooks, or dynamic dispatch; mutable lookups return copies). `compiler/capabilities.py` builds `OperatorCapability`/`OnnxOpCapability` dataclasses/mappings from generated metadata via `operators` while keeping only feature predicates/fusion policy and the 3 hand policy sets (`_W4_DTYPE_CAPABLE_ONNX_OPS`, `_CORE_BASE_EPILOGUE_PRODUCERS`, `_CORE_BASE_BIAS_PRODUCERS`); `BOUNDARY_PASS_LAYER_OPS` is derived from `spec/ops.json` `boundary_passthrough` (canonical codes `{0,16,17,21}`, no literal). `compiler/compiler_diagnostics.py` diagnostic groups (`MAC`/`NORM`/`POINTWISE_SIMPLE`/`METADATA_CPU`), `compiler/onnx_frontend/utils.py` `_NONLINEAR_OPS`/`_STATIC_CONST_OPS`, and `compiler/frontend_onnx.py` dispatch keys (`_NODE_DISPATCH` keeps its 85 hand key->handler bindings and matches generated `ONNX_DISPATCH_OPS`; `DequantizeLinear` remains the single `ONNX_DISPATCH_EXCEPTIONS` `dict[str,str]` entry with exact spec note; 86 detailed ONNX ops total) derive from the generated registry. In C, `driver/common/litenpu_plan_validator_payload.c` calls generated `lp_op_registry_op_known()` (32-case switch removed) and `driver/common/litenpu_liveness.c` calls generated `lp_op_registry_liveness_family()` (family switch removed; unknown -> `UNKNOWN`, enum values unchanged). `test/test_operator_registry.py` adds non-tautological parity/tamper/negative coverage: spec<->generated Python/C<->`OpType`/aliases<->32 `OperatorCapability`/86 ONNX metadata fields<->diagnostic groups<->liveness all 256 codes<->frontend roles/dispatch/exception/nonlinear/static-const<->frozen P3 fallback sets<->`BOUNDARY_PASS_LAYER_OPS`<->7 exempt policy sets in spec/`OpType`<->`test/model_matrix` 27 ops/`test_step_kind_coverage` maps, plus the P8.S2 interface segment (33 `OpType` members/32 codes/alias identity/strict C99 probe/duplicate-code+unknown-alias+alias-conflict generator negatives). `tools/ownership_metrics.py --stage P8.S7` activates `operator_registry_parity_failures=0` as the 14-key active set (P8.S4 13 keys + parity); P8.S8 adds the zero-baseline `operator_metadata_manual_mirror` guard/allowlists (exact 7 exempt policy sets; `BOUNDARY_PASS_LAYER_OPS` spec-derived and not exempt; descriptor-opcode alias exception `LITENPU_HW_REGS_DESC_OPCODE_ALIASES` = `SET_BASE`/`NOP_FENCE`) and activates `operator_metadata_manual_mirror_findings=0` as the 15-key active set (P8/P10 fully active); P8.S9 docs/index closure is complete (committed at `b785924`); Phase 9 P9.S1, P9.S2 and P9.S3 implementations are complete in the working tree (Phase 9 exit V-STATIC-P9/V-SIM-P9/PERF-P9 and commit pending; no Phase 9 commit claimed). Current counts: 117 root `test/test_*.py`, 42 `driver/common/*.c`, literal stride/STRIDED/PAD64 grep 25/42 informational, profiling source-pattern audit 27 patterns across 9 files, `tools/architecture_baseline.json` 22 entries, `check_layers.py` `findings=98 baselined=98 non_baselined=0`. P8.S7 changes no RTL/UAPI/v6 schema/descriptor/reloc/plan/golden bytes (P3 frozen four files zero diff). **P8.S8 operator metadata manual-mirror guard/allowlists/docs (committed at `b785924`):** `tools/check_layers.py` registers the zero-baseline `operator_metadata_manual_mirror` rule (`OPERATOR_METADATA_RULES`, in `RULE_NAMES`) scanning module-level assignments in `compiler/capabilities.py`/`compiler/compiler_diagnostics.py`/`compiler/frontend_onnx.py`/`compiler/operators.py` + all `compiler/onnx_frontend/**/*.py` + all `compiler/passes/**/*.py` (generated `_op_registry_gen.py` exempt) plus C checks on `litenpu_plan_validator*.c`/`litenpu_liveness.c`/`litenpu_hw_regs.h`; `OPERATOR_METADATA_EXEMPT_SYMBOLS` is the exact 7 hand-written policy/fusion/lowering sets (`capabilities.py::_W4_DTYPE_CAPABLE_ONNX_OPS`/`_CORE_BASE_EPILOGUE_PRODUCERS`/`_CORE_BASE_BIAS_PRODUCERS`, `passes/entry_binding.py::_FUSABLE_PRE_OPS`/`_SPATIAL_POOL_OPS`, `passes/pad_elimination.py::_STRIDED_ENTRY_CONSUMER_OPS`, `passes/fallback_diagnostics.py::_GLUE_CPU_OPS`) whose members are enforced in `spec/ops.json`/`OpType` by `test_operator_registry.py`, `BOUNDARY_PASS_LAYER_OPS` is spec-derived from `boundary_passthrough` and is not exempt, and `LITENPU_HW_REGS_DESC_OPCODE_ALIASES = frozenset({"LITENPU_OP_SET_BASE", "LITENPU_OP_NOP_FENCE"})` is the explicit descriptor-opcode alias exception (from `LITENPU_DESC_OP_*`, not `OpType`); `tools/ownership_metrics.py --stage P8.S8` activates `operator_metadata_manual_mirror_findings=0` as the 15-key active set (P8/P10 fully active with the same 15-key set; P8.S9 uses the same set and docs/index closure is complete), `test/test_operator_registry.py` adds synthetic manual-mirror positive/negative cases, and `test/test_ownership_rules.py` adds P8.S8 activation tests; P8.S9 docs/index closure is complete (committed at `b785924`); Phase 9 P9.S1, P9.S2 and P9.S3 implementations are complete in the working tree (Phase 9 exit V-STATIC-P9/V-SIM-P9/PERF-P9 and commit pending; no Phase 9 commit claimed).

**P8.S9 docs/index closure (committed at `b785924`):** P8.S1–P8.S9 implementation stages were completed and committed at `b785924`; P8.S9 docs/index closure reconciles all tracked docs/README/AGENTS with the single operator-metadata source `spec/ops.json` + 9 generated artifacts (`GENERATED_RELS=9`) queried via thin pure-query `compiler/operators.py` (32 canonical ops/33 `OpType.__members__` with `SOFTMAX -> SOFTMAX_FP32`; 86 detailed ONNX ops; `DequantizeLinear` sole `dispatch=false` exception with `dispatch_note`, handled by the `OnnxFrontendContext` prepass/constant-expression path and no `_NODE_DISPATCH` handler), the zero-baseline `operator_metadata_manual_mirror` guard (`OPERATOR_METADATA_RULES`, exact 7 `OPERATOR_METADATA_EXEMPT_SYMBOLS`, spec-derived `BOUNDARY_PASS_LAYER_OPS` not exempt, descriptor-opcode aliases `LITENPU_OP_SET_BASE`/`LITENPU_OP_NOP_FENCE`), the frozen C CPU fallback surface (30 / 27 / 30 / 28 / 6) with new-operator intake only via `compiler/onnx_frontend/` + `compiler/passes/*` composing existing primitives, and the P5/P6 fixed header matrix (five execution-core owner `.c` files, opaque `litenpu_exec_core.h`, declaration-only `litenpu_exec_core_internal.h`/`litenpu_runner_internal.h`/`litenpu_plan_validator_internal.h`, owner-only layout `litenpu_model_internal.h` (`litenpu_model.c` only), owner-only private headers), runtime caller-allocated complete types in `litenpu_runtime.h` with narrow accessor/mutator-only access, single per-core error/diag owner policy, P5–P8 ownership guards/scanners in `tools/check_layers.py`, `tools/ownership_metrics.py --stage <id>` grammar (legal IDs exactly `P5.S2`/`P5.S3`/`P5.S4`/`P5`, `P6.S1`/`P6.S2`/`P6.S3`/`P6.S4`/`P6`, `P7.S1`/`P7.S2`/`P7.S3`/`P7`, `P8.S1`–`P8.S9`/`P8`, `P10.S1`/`P10.S2`/`P10`; `P5.S1`/unknown exits rc=2; threshold failure still writes JSON and exits rc=1; 15-key active set at `P8.S8`/`P8.S9`/`P8`/`P10.S1`/`P10.S2`/`P10`), and `test/test_ownership_rules.py` + `test/test_operator_registry.py` indexes. Explicit non-goals/deferred (future independent ADR under `doc/adr/` + explicit user approval required): operator recipe split (`compiler/ops/*`, OE2), generic versioned `OpRecord`/`ComputePayload` envelope or schema bump (OE1), L3/L4 new hardware-primitive governance (OE3), dynamic plugins/hooks/callback tables or function-pointer dispatch, new `LITENPU_OP_*`/C CPU fallback ops, and opaque runtime creation APIs/mandatory heap allocation. P8.S9 changes docs only (no production/tools/tests/spec/generated/RTL/targets/v6 schema or ABI changes) and cleans stale current-state references; Phase 8 was committed at `b785924`; Phase 9 P9.S1, P9.S2 and P9.S3 implementations are complete in the working tree (Phase 9 exit V-STATIC-P9/V-SIM-P9/PERF-P9 and commit pending; no Phase 9 commit claimed).

---

## Retained Modules

| Module | Purpose |
|---|---|
| `catalog.py` | Manifest-driven model catalog/filters (`test/onnx_models/manifest.json`), `baseline`/`sensitivity` geometry presets, and `build_hw_config()`. |
| `structural.py` | `compile_entry()` + `profile_structure()`: compiles ONNX into a `CompiledPackage`, reports per-layer op/dtype/shape/padding/quant metadata, execution class, fallback/hybrid reasons, runner-plan segmentation, logical/padded ops, and memory footprint. |
| `adapter_analysis.py` | Host-side ORT/ExecuTorch partitioner analysis, static boundary IO layout/FP32/copy model, static runner/session fast-path and direct-IO eligibility, and a source-pattern audit over current adapter/driver sources (`adapters/...`, `driver/common/...`). |
| `baremetal_analysis.py` | Current bare-metal main static audit (`demo/baremetal/main.c`, shared `driver/common`, `backend_baremetal.c`), cached RV32 freestanding cross-compile/zero-heap audit, and model-level blocker/path comparison. |
| `baremetal_runner_probe.py` / `.c` | Compiles and runs a host `mock://` runner/batch probe using the `driver/common` glob + `driver/sources.mk` `LITENPU_DRIVER_BACKEND_MOCK_SRCS` (no duplicated backend list) with `-DLITENPU_PROFILE_BAREMETAL=1` static pools, checking runner/batch 0-ULP output against a golden vector. |

---

## Scope & Canonical Production Paths

- **Linux production path**: kernel driver + Linux-specific library + shared
  `driver/common` session/runner + ORT/ExecuTorch adapters, canonical URI `npu://`
  (`backend_npu_dev.c`).
- **Current bare-metal main path**: `demo/baremetal/main.c` + shared `driver/common`
  (with `LITENPU_PROFILE_BAREMETAL=1` static pools and raw quantized views) +
  `driver/backends/backend_baremetal.c`, canonical URI `baremetal://0`.
- **Host probe**: test-only opt-in `mock://` backend via `backend_mock.c` +
  `mock_tile_exec.c`; it replaces `backend_baremetal.c`, so MMIO, IRQ/WFI, D-cache
  and L2 flush costs are not included. Timings are host wall-clock only.
- **Out of scope**: RTL simulation, FPGA/Vivado execution, and removed software
  tiers/harness paths.

---

## Quick Usage

Deterministic structural baseline (representative models across baseline and
sensitivity configs):

```sh
python3 tools/capture_structural_baseline.py
```

This writes `build/refactor/baseline/structural_baseline.json` using
`test/profiling/{catalog,structural,adapter_analysis}.py`.

Python API:

```python
from pathlib import Path

from litenpu.compiler import GoldenTileEmulator
from test.profiling.adapter_analysis import (
    analyze_adapters,
    analyze_boundary_io,
    analyze_driver_static,
    source_pattern_audit,
)
from test.profiling.baremetal_analysis import (
    analyze_baremetal,
    baremetal_cross_compile_audit,
    baremetal_static_audit,
    baremetal_topology,
)
from test.profiling.baremetal_runner_probe import run_baremetal_runner_probe
from test.profiling.catalog import (
    CONFIG_PRESETS,
    build_hw_config,
    list_categories,
    list_families,
    load_models,
    resolve_onnx_path,
    select_models,
)
from test.profiling.structural import compile_entry, profile_structure

# 1) Select a model and build a validated HardwareConfig (baseline/sensitivity).
entry = select_models(models=["resnet18"])[0]
hw_cfg, cfg_desc = build_hw_config(entry, config="baseline")

# 2) Compile and capture structural / runner-plan metrics.
compiled, compile_elapsed_s, onnx_path = compile_entry(entry, hw_cfg)
structure = profile_structure(
    compiled,
    hw_cfg,
    entry=entry,
    compile_elapsed_s=compile_elapsed_s,
    onnx_path=onnx_path,
    config_desc=cfg_desc,
)

# 3) Static adapter / boundary / driver analysis.
boundary = analyze_boundary_io(compiled, hw_cfg)
driver_static = analyze_driver_static(compiled, hw_cfg, structure)
adapter = analyze_adapters(
    compiled,
    hw_cfg,
    model_entry=entry,
    onnx_path=onnx_path,
    structure=structure,
)
patterns = source_pattern_audit()

# 4) Current bare-metal main static audit and optional RV32 cross-check.
topology = baremetal_topology()
static_audit = baremetal_static_audit()
cross_audit = baremetal_cross_compile_audit()
bm_summary = analyze_baremetal(
    compiled,
    hw_cfg,
    structure=structure,
    adapter=adapter,
    run_cross_check=False,
)
```

Host mock runner probe (requires a quantized input and optional golden output):

```python
import numpy as np

q_in = np.zeros(int(compiled.header.input_bytes), dtype=np.uint8)
expected = GoldenTileEmulator(compiled.pkg_bytes, hw_config=hw_cfg).run(q_in)
probe = run_baremetal_runner_probe(
    compiled,
    hw_cfg,
    q_in,
    expected,
    cache_dir=Path("build/profiling/runner_probe"),
)
```

---

## Notes

- `compile_entry()` / `profile_structure()` are deterministic and depend only on
  the ONNX model, `HardwareConfig`, and compiler/lowering code.
- `analyze_boundary_io()` and `analyze_driver_static()` are static mirrors of the
  session/runner runtime contracts; their scan patterns are keyed to the current module layout
  (`driver/common/litenpu_exec_io.c` for layout/FP32/staging/prepack patterns,
  `driver/common/litenpu_exec_shape_cache.c` for shape-cache ownership,
  `driver/common/litenpu_session.c` for public session shell entry points,
  `driver/common/litenpu_exec_async.c` for batch/async fast-path guards,
  the P6.S1 split runner modules (`litenpu_runner.c` lifecycle/init/destroy, host/device helpers,
  introspection, `litenpu_runner_io.c` IO/prepack/cache/copies plus hot IO stats/workspace-sync
  helpers, `litenpu_runner_templates.c` templates/reloc/baking, `litenpu_runner_kg.c` graph
  cache/CRC/bindings, `litenpu_runner_async.c` synchronous/async/batch execution/scratch/async
  slots/batch including the pure-HW async guard, and `litenpu_runner_rows.c` row layout/copies;
  with P6.S2 single scratch-layout helper, compile-time worst-case/static scratch assertions,
  dedicated `batch_state` substructure and explicit static-profile capacity),
  and the P6.S2 runtime accessor contract (`litenpu_runtime.h` complete caller-allocated types +
  narrow accessors; `litenpu_runtime.c` owner; P6.S3 probes use accessors only, with the
  embedded-C probe guard active at `--stage P6.S3`)). Execution-core lifecycle and
  orchestration live in `litenpu_exec_core.c`, while the user-tensor boundary lives in
  `litenpu_exec_io.c`. P7.S1 adds the shared freestanding relocation/binding authority `driver/common/litenpu_reloc_binding.c` + `driver/include/internal/litenpu_reloc_binding.h` (kernel shared subset, `reloc_binding` owner group); Kernel-mode plan graph production (`litenpu_executor.c` graph builder + runner-owned canonical reloc scratch in `litenpu_runner_kg.c`, bounded `template_count * 24 B` for kernel-ops width64 plans) populates canonical raw width64 UAPI relocations for every `OP_SET_BASE` descriptor with plan `ABS_BASE`/`BASE_PLUS_OFFSET` kind/delta preserved and strips the template address payload to address-free zero before graph-key CRC computation (stable warm cached handles); exact-capacity caller `static_desc_buf` allocates dedicated bounded create-time host reloc scratch (warm allocation 0, caller buffer never overflowed); runtime-relocated width32 TILE fields are not re-emitted (no double translation), base-reg/no-reloc plans carry zero relocations, and legacy scheduler `graph->relocs` is still rejected by the kernel backend. The derived `driver/common/*.c` glob in `baremetal_analysis.py` and the runner probe now include all 42 common modules (zero-malloc/freestanding audit covers the helper automatically), and the source-pattern audit remains unchanged. The source-pattern audit currently has 27 patterns across 9 files
  and all hit >0. They model the
  framework-wrapper LOGICAL host-view path through the Phase 6 thin adapters (`litenpu_context_*`
  -> `litenpu_exec_io.c` staging boundaries); the static `adapter_path_zero_copy_bo_possible=True` flag
  refers to direct C/ET standalone tensor-view APIs forwarding caller BO/RAW views unchanged, not
  to framework wrappers (which build LOGICAL host views without a BO). Actual direct-IO zero-copy
  copy counts (eligible 1-in/1-out RAW INT8 caller-BO path: 0 passes / 0 bytes via
  `litenpu_runner_get_io_copy_stats`; framework LOGICAL wrappers retain 4 total boundary passes —
  2 staging + 2 runner workspace copies — and are not claimed 0) are measured in
  `test/test_runtime_direct_io_zero_copy.py`, not by this structural mirror. They do not execute hardware or allocate runtime buffers.
- `analyze_baremetal()` reports static pool checks, path comparison for `npu://`
  vs `baremetal://0`, and active blockers (`linux_only`, `baremetal_only`, `shared`).
- `baremetal_cross_compile_audit()` uses `riscv64-unknown-elf-gcc`/`nm` when
  available and caches results under `build/profiling/_cache/baremetal_cross/`.
- `run_baremetal_runner_probe()` compiles/runs the host `mock://` runner/batch probe through the
  current production runtime path with `LITENPU_PROFILE_BAREMETAL=1` static pools and baked graph
  descriptors (`enable_hw_baking=true`, `static_desc_buf`), exercising
  `litenpu_model_load_buffer` -> `litenpu_runner_create` -> `litenpu_runner_run` and
  `litenpu_runner_run_batch_bo` on the shared `driver/common/*.c` sources. The mock backend
  replaces `backend_baremetal.c`, so MMIO, IRQ/WFI, D-cache/L2 costs are not included and host
  timings are wall-clock only. Local Phase 5 implementation/fix logs under
  `build/refactor/P5/MIGRATE_MF01/` and `build/refactor/P5/FIX_*/` exercise this baked execution
  path and explicit pool/config static scans (B-03 updated `baremetal_analysis.py` patterns to
  `litenpu_pool`/`litenpu_runtime_config.h`); Phase 5 was independently verified PASS
  (`V-STATIC-P5` `build/refactor/verify/P5/static/report.md`, `V-SIM-P5`
  `build/refactor/verify/P5/sim/report.md`; committed at `0e4b5da`). Phase 6
  profiling/adapter implementation evidence (`build/refactor/P6/PROFILING_ADAPTER/`, `METRICS/`,
  `DIRECT_IO/`, `ALLOC_FIX/`, `QUANT_CONSOLIDATE/`) was validated at Phase 6 exit by independent
  `V-STATIC-P6` (`build/refactor/verify/P6/static/report.md`, zero blocking defects) and
  `V-SIM-P6` (`build/refactor/verify/P6/sim/report.md`: 48 suite-runs across 47 distinct modules,
  350 test-runs / 344 distinct tests, 0 failures/errors/skips). Phase 7 implementation in the
  working tree was independently verified PASS host-only (`V-STATIC-P7`
  `build/refactor/verify/P7/static/report.md`; `V-SIM-P7` `build/refactor/verify/P7/sim/report.md`:
  169 fresh test-runs, 0 failures/errors/executed skips, 4 reused-with-hash suites; no Phase 7
  commit hash claimed; no board/hardware test performed, ORCH post-P7 hardware test
  pending/separate; evidence registry `build/refactor/P7/EVIDENCE_REGISTRY.md`). This README
  claims no independent full-discovery test count.
- `tools/capture_structural_baseline.py` and `test/test_perf_structures.py` rely
  on the structural/catalog/adapter modules; `test/test_v4_mf01_runner_baking.py`
  exercises `baremetal_analysis` + `baremetal_runner_probe` (v6 baked execution 0-ULP, batch
  flags including deterministic `SPREAD` rejection, static/heap profiles);
  `test/test_v4_mf02_input_prepack.py` exercises `adapter_analysis` + `structural` (v6 prepack
  metadata/binding, clean rejects, and production execution paths). Phase 5 pure layout/copy
  parity is covered by `test/test_layout_rows_copy.py`;
  host mock-backend runtime capability diagnostics and direct-IO/liveness coverage live in
  `test/test_runtime_capabilities.py` and `test/test_runtime_direct_io.py`; explicit pool config,
  per-core ONCHIP reservation, destroy/DMA-coherent, kernel-profile consistency, runner
  frozen-descriptor row resolution, and order/liveness-aware boundary sync coverage live in
  `test/test_runtime_pool_config.py`, `test/test_onchip_reservation.py`,
  `test/test_runner_destroy_dma_coherent.py`, `test/test_kernel_profile_consistency.py`,
  `test/test_runner_row_resolution.py`, `test/test_executor_boundary_sync.py`,
  `test/test_layout_runtime_residuals.py`, and `test/test_mixed_onchip_slot_fallback.py`
  (compiler mixed ONCHIP/DDR slot4 deterministic all-DDR fallback 0-ULP and pure all-ONCHIP
  preservation). Phase 6 adds `test/test_adapter_io_limits.py` (ET/ORT >16 IO 0-ULP and 0
  per-execute adapter alloc), `test/test_partitioner_capability_rules.py`,
  `test/test_phase6_three_way_consistency.py`, `test/test_descriptor_contract_gen.py`,
  `test/test_phase6_lint_rules.py`, `test/test_quant_layout_parity.py`,
  `test/test_cpu_fallback_packed_weights.py`, `test/test_hw_im2col_prepass.py`,
  `test/test_grouped_im2col_plan_parity.py`, `test/test_runtime_alloc_reuse.py`, and
  `test/test_runtime_direct_io_zero_copy.py`.
  Static analysis lists remain explicitly test-only/baselined (`baremetal_analysis.py` scans the
  current runtime/config files; the runner probe compiles the `driver/common/*.c` glob, which
  includes all 42 current common modules, including the P7.S1 shared reloc/binding helper); P8.S5
  adds the shared test helper `test/harness/validator_sources.py` `_validator_sources()`
  enumerating the five canonical `driver/common/litenpu_plan_validator*.c` owner modules (used by
  all nine direct validator harnesses, which compile/link all five sources, and for the
  five-module static/real-file checks in `test_kernel_validator_parity_matrix.py`/
  `test_phase6_lint_rules.py`, eliminating inline duplicated validator source lists; profiling
  methodology, source-pattern audit 27 patterns across 9 files, and raw `stride|STRIDED|PAD64`
  grep 25/42 are unchanged); P7.S2 added no new `.c` module (scheduler shared subset remains bo/reloc_binding/scheduler/scheduler_wait with explicit internal-header staging in `driver/sources.mk`/kernel Makefile, kernel core `npu_queue.c` uses narrow scheduler lifecycle APIs, and the kernel/scheduler ownership boundary is active under `--stage P7.S2` with zero violations/pending_legacy; P7.S3 added no new `.c` module, activates the runner kg cache single graph-handle owner boundary under `--stage P7.S3`/`--stage P7` with zero violations/pending_legacy and `prepared_graph_cross_layer_ptrs=0`/`session_executor_direct_kops=0`/`graph_handle_owner_violations=0`).
  Runtime layout/stride/tail/weight/tile/group geometry lives in approved
  `litenpu_layout.c`/`litenpu_layout_f32.c`/`litenpu_layout_runtime.c` + `litenpu_layout_view.c`
  helper modules (`litenpu_exec_io.c` user-tensor boundary in the split execution core); the Phase 6 single-emitter state leaves
  `litenpu_cmd_builder.c` as a 149-line graph container/reloc/finalize module only and
  `compiler/plan_emitter.py` as the sole descriptor emitter; literal `grep -l -e stride -e
  STRIDED -e PAD64 driver/common/*.c` now matches 25/42 modules and remains informational only.
