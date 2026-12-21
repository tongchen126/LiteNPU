# LiteNPU FPGA / Hardware Integration API

Reference for integrating the LiteNPU accelerator into a LiteX SoC: the `add_litenpu()` helper, the
`LiteNPUCore` wrapper, hardware capability selection (`HWFeature`), the validated `HardwareConfig`,
the CSR / `CommandRing v2` programming model, and the build artifacts that connect a bitstream to the
compiler and runtime.

**Audience:** SoC / board-target integrators who own clocks, memory, buses and pins, and who need to
know exactly what the core exposes and what must be connected. Model compilation, the C runtime and
host tooling are covered by the [SoC guide](../soc/README.md), the [targets guide](../targets/README.md)
and the [core guide](../core/README.md).

Everything here is board-independent. A target never imports the compiler, runtime or benchmarks, and
they never import a target; the only interface between the two halves is the LiteX output directory
(`csr.csv`, `soc.json`, `hw_manifest.json`).

> **Current P9.S3 working-tree status (Phase 8 complete and committed at `b785924`; P9.S1, P9.S2 and P9.S3 implementations in the working tree: shared adapter pure IO helper, non-test model/MNIST/CSR helpers with test-harness/bench-fixture re-exports, public `derive_dtypes_for_features`, canonical 23-field `hw_config` manifest via `HW_CONFIG_MANIFEST_KEYS`/`serialize_hw_config_manifest` with mapping-driven loader (legacy manifest/CSR aliases preserved, unknown keys ignored, malformed inputs rejected), and both `production_test_import` baseline exceptions removed -> 22 baseline entries, boot-ROM HAL requantization reuse (`litenpu_requantize_scalar`) plus CSR-offset/ABI-macro/requant/boot-magic/BAR parity tests, `check_layers.py` PASS findings=98 baselined=98 non_baselined=0; Phase 9 P9.S3 complete in the working tree; Phase 9 exit and commit pending; no Phase 9 commit claimed; Phase 7 baseline independently verified PASS — `V-STATIC-P7` `build/refactor/verify/P7/static/report.md` and split reports under `build/refactor/verify/P7/static/`; `V-SIM-P7` `build/refactor/verify/P7/sim/report.md` and split reports under `build/refactor/verify/P7/sim/`: 169 fresh test-runs, 0 failures/errors/executed skips, 4 reused-with-hash suites in `.contract`; host-only verification — no board/hardware test performed, ORCH post-P7 hardware test pending/separate, board timing remains Phase 8 `V-HW-FINAL`; no Phase 7 commit hash claimed):** Phase 0/1/2/3A/3B are committed (`899b0ec`/`126679b`/`1b68961`/`1cbdef5`/`3696a2a`); Phase 5 is committed at `0e4b5da` and independently verified PASS (`V-STATIC-P5` `build/refactor/verify/P5/static/report.md`, `V-SIM-P5` `build/refactor/verify/P5/sim/report.md`); Phase 6 was independently verified PASS at its exit (`V-STATIC-P6` `build/refactor/verify/P6/static/report.md`, `V-SIM-P6` `build/refactor/verify/P6/sim/report.md`: 48 suite-runs/47 distinct modules, 350 test-runs/344 distinct tests, 0 failures/errors/skips; no Phase 6 commit hash claimed). Phase 7 implementation (retained in the committed tree) adds: generator structural invariants and dynamic capability features from `spec/plan_contract.json` with `align_semantics: metadata_only` (hardcoded `_HWD_FEATURE_NAMES` removed; generated Python/C artifacts refreshed; templates/golden unchanged); loader Option A production context (`lp_plan_validate_v6_package_ctx()`/`lp_pkg_load_and_validate_ctx()`) evaluating every template with generated full-config rules and deterministic error mapping while structural-only validation is available by clearing `LP_PLAN_VALIDATION_FLAG_CHECK_DESC_CONFIG`; compiler emitter final `evaluate_descriptor(check_config=True)` self-check (`EMITTED_DESCRIPTOR_CONTRACT`, emitted bytes unchanged) and read-only boot-ROM contract-parity tests; kernel table-driven generated full-config validator with the legacy lint exemption removed (`_KERNEL_LEGACY_OP_BRANCH_EXEMPTIONS` empty; 107-case/307-row Python/C/kernel/mock parity matrix, 301 mock rows + 6 documented uint8-caps overflow skips); kernel UAPI ABI v3 + graph-create v2 structural relocs and address-free TILE/OP_SET_BASE/OP_NOP_FENCE binding (v1 remains TILE-only/zero-reloc reject), `NPU_BATCH_SPREAD` removed/reserved-rejected (`-EOPNOTSUPP`; unknown `-EINVAL`), `GROUP_WAIT` mapped to `NPU_BATCH_GROUP_FENCE`, kernel graph handle cache/lifecycle (warm create once, destroy/stale invalidation, 0 leaks); MF-22 kernel inline fence/allocation reduction + exact/coalesced range `BO_SYNC` + `wait_seq`/IRQ/10 ms wait slice preserved and bounded W=4 runtime kernel batch group submission (one `submit_batch_ext`/one group wait per chunk, in-place workspace root grow keeps 3 root BOs, warm heap/BO alloc 0, 5-item 4+1 chunks, bounded staged cold allocations 3 calls/1280 B, serial W=1 fallback without `submit_batch_ext`); MF-23 backend batch scratch reuse (warm alloc 0), hash BO lookup (2048 BOs ~1.16–1.21 probes/lookup), zero-size `BO_SYNC` skip, per-BO lifecycle unchanged at 3 ioctls + 1 mmap (`BO_MAP` retained for UAPI-safe mmap offset, disclosed), runtime/session metrics/rollback; MF-24 baremetal range-aware cache with full-flush fallback (reference LiteX VexRiscv exposes no range D-cache APIs) and optional L2 range/`flush_l2_cache`; MF-25 demo/baremetal 64B stride/BO, range sync, L2 policy, POST gate and multi-IO fixes. Measured host/mock §5.7 targets: pure 1-seg 3 sync runs 13 ioctl-class (1 graph create+3 submit+3 wait+6 sync; baseline 15), hybrid 3-seg 3 runs 39 (3+9+9+18; baseline 45), 3-item batch cold core 9 / warm 8; real-backend cold total 19 includes disclosed one-time workspace-slice grow (+10: 3 `BO_CREATE`+3 `BO_MAP`+3 `BO_DESTROY`+1 `QUERY_DEVICE`, 3 mmap; warm <=9) and one-time backend heap allocations (`backend_heap_alloc=6`: pre-P7.S1 historical 5 `graph_create` temp arrays + 1 batch scratch (P7.S1 removed graph-create temp arrays); warm 0); model BOs 3 shared across contexts (delta 0), workspace 3 roots/context, 0 leaks, explicit range `BO_SYNC` (0 full-BO/zero-size sentinel); board timing remains Phase 8 `V-HW-FINAL`. The tree has **117 root `test/test_*.py` files** (13 Phase 7 suites, 11 later performance/hardening suites, 2 Phase 2 validator/loader suites, and the P8.S7/P8.S8 `test_operator_registry.py` operator-registry parity/manual-mirror suite listed in `test/README.md`); `test/test_v4_mf01_runner_baking.py` has a minimal test-only correction for direct-BO binding-setup `OP_SET_BASE` mock cycles (0-ULP/stats assertions unchanged; fresh PASS in `V-SIM-P7` runtime-cache, superseding the earlier W6 log). Split-verification evidence registry: `build/refactor/P7/EVIDENCE_REGISTRY.md`. Per user directive, `doc/` was left untouched and excluded from this docs pass. Host-only verification performed no board/hardware test (ORCH post-P7 hardware test pending/separate). For FPGA/SoC integration the Phase 7 contract changes are: the descriptor `operand.align` field is metadata-only (computed, not enforced), loader production validation uses the explicit context/full-config evaluator (structural-only validation via cleared `LP_PLAN_VALIDATION_FLAG_CHECK_DESC_CONFIG`), kernel graph-create v2 binds address-free templates/relocs, and baremetal cache sync uses exact ranges when CPU range APIs exist with documented full-flush fallback otherwise; CSR/CommandRing/RTL behavior is unchanged.

Host-side ownership guards (`tools/check_layers.py` `OWNERSHIP_RULES` including P5.S3 `session_shell_ownership`, P5.S4 `single_error_diag_owner_failures`, P6.S1 runner-split include-direction/declaration-only header/kernel-prefix rules, P6.S2 runtime caller-allocated `runtime_caller_allocated` accessor/field-ownership rules, P6.S3 `runtime_probe_direct_field_access` test/profiling embedded-C probe guard, P6.S4 representative call-chain/wrapper audit (`ownership_forwarding_only_wrapper_findings()`), P7.S3 `prepared_graph_cross_layer_ptr`/`session_executor_direct_kops`/`graph_handle_owner_violation`, P8.S4 `validator_submodule_ownership` (five validator owner groups, declaration-only owner-only `litenpu_plan_validator_internal.h`, 9 narrow cross-module APIs, cross-submodule static-helper/private-state/undeclared-call bans, prefix layout-derivation folded into `validator_submodule_violations`), P8.S7 operator-registry parity scanner/rule data (`operator_registry_parity_failures`), and P8.S8 `operator_metadata_manual_mirror` (zero-baseline `OPERATOR_METADATA_RULES`, exact 7 `OPERATOR_METADATA_EXEMPT_SYMBOLS`, spec-derived `BOUNDARY_PASS_LAYER_OPS` not exempt, C validator/liveness generated-query checks, `litenpu_hw_regs.h` topological-op checks with descriptor-opcode alias exception `LITENPU_HW_REGS_DESC_OPCODE_ALIASES = frozenset({"LITENPU_OP_SET_BASE", "LITENPU_OP_NOP_FENCE"})`); `tools/ownership_metrics.py --stage P5.S2`/`P5.S3`/`P5.S4`/`P5`/`P6.S1`/`P6.S2`/`P6.S3`/`P6.S4`/`P6`/`P7.S1`/`P7.S2`/`P7.S3`/`P7`/`P8.S4`/`P8.S5`/`P8.S6`/`P8.S7`/`P8.S8`/`P8.S9`/`P8`/`P10`; `test/test_ownership_rules.py` + `test/test_operator_registry.py`) validate the C runtime source/header ownership boundaries and single per-core error/diag owner only and do not change CSR, `CommandRing`, or RTL contract behavior. P6.S1 covers the `runner` owner group (`litenpu_runner.c`, `litenpu_runner_io.c`, `litenpu_runner_templates.c`, `litenpu_runner_kg.c`, `litenpu_runner_async.c`, `litenpu_runner_rows.c`), declaration-only `litenpu_runner_internal.h` (runner modules plus existing core callers `litenpu_exec_{core,io,async}.c`) and owner-only declaration-only type-layout `litenpu_runner_private.h` (explicit `allowed_headers` edge to `internal.h`; no function bodies/static inline/mutable globals), all runner `.c`/`.h` plus prefix `litenpu_runner_` in kernel forbidden sets, and `--stage P6.S1` activation (runner private fields remain `pending_legacy` until `--stage P6.S2`). `--stage P6.S2` activates the runtime/runner/executor/liveness/layout/plan_cache/bo/backend/cmd_builder/cpu_fallback/diag_* owner-group field rules (`cross_layer_private_field_accesses=0`, `ownership_include_direction=0`; P5-active entry/core/model_api remain active; P7.S2 activates scheduler/kernel_core/kernel_bus groups and kernel-restricted device/core-state/session/context fields with `pending_legacy=[]`) and reports informational `metrics.runtime_caller_allocated_contract_failures`: `litenpu_rt_sync_state_t`/`litenpu_rt_model_t`/`litenpu_rt_workspace_t` remain complete caller-allocated definitions in shared internal `litenpu_runtime.h` with 88 required narrow accessor/mutator declarations/definitions in `litenpu_runtime.h`/`litenpu_runtime.c` (`runtime` owner group), readonly accessor views vs owner-private mutable fields, module-level type binding for direct/value/deref/cast/alias/chained/accessor-return field accesses, and shared-include allowance for `litenpu_runtime.h`; `litenpu_runner` scratch layout uses the single layout helper with compile-time worst-case/static-scratch assertions, kernel batch state is a dedicated explicit `batch_state` substructure with independent lifecycle, and static-profile capacity behavior is explicit/tested. `--stage P6.S3` completes the runtime/workspace/model/sync test-probe migration (full-type stack/static allocation and `litenpu_rt_workspace_cfg_t::sync_state` remain allowed) and activates `runtime_probe_direct_field_accesses=0`; the `runtime_probe_direct_field_access` rule parses embedded C harness strings in `test/test_*.py`/`test/profiling/**/*.py` (excluding the guard fixture suite; docstrings/comments/strings ignored; direct/value/deref/cast/alias/chain/accessor-return/wcfg sync deref detected), runtime/workspace `pending_legacy=[]`, and `runtime_caller_allocated_contract_failures=0` remains informational; P6.S2 keeps its original active metric keys/thresholds. `--stage P6.S4`/`--stage P6` complete the forwarding-wrapper/jump-chain convergence, graph-handle ownership unification, and final call-chain audit: the 9-key P6 metric set is active with `call_chain_max_hops<=3` (baseline 3), `direct_bypass_calls=0`, all 12 representative `call_chains[].complete=true` (public Context/Session -> Tier1 execution core -> Tier2 runner/executor/scheduler/runtime helpers -> Tier3 `backend_ops`/backend leaf), and representative `unresolved_calls=[]`; selected-chain unresolved non-ops/external symbols record `unresolved_calls` and fail `call_chain_incomplete:<entry>`, while non-representative auxiliary unknown symbols remain informational only. `tools/check_layers.py` resolves header-defined helpers, calls in conditions/parentheses, and skips indirect function-pointer calls; `ownership_forwarding_only_wrapper_findings()` with `OWNERSHIP_MANIFEST["call_chain_forwarding_wrapper_allowlist"]` rejects new forwarding-only wrapper functions on representative chains, and kernel graph handles are owned solely by the runner (`litenpu_runner_kernel_graph_bind_request`/`commit_prepared`/`invalidate_active`; core/entry never directly dereference `prepared_graph`/`kernel_graph_handle`). **P7.S1 shared reloc/binding authority:** the freestanding helper `driver/common/litenpu_reloc_binding.c` + `driver/include/internal/litenpu_reloc_binding.h` (kernel shared subset via `driver/sources.mk` `LITENPU_DRIVER_KERNEL_SHARED_SRCS`; registered in `check_layers.py` `_KNOWN_COMMON_SRC`/`KERNEL_SHARED_COMMON_BASENAMES`/`OWNERSHIP_SHARED_HEADERS`, owner group `reloc_binding`, manifest `reloc_binding_helper`) is the single relocation/binding semantic implementation for width32 TILE fields/field-space mapping (`in2_stride` -> LUT), width64 address-free `OP_SET_BASE` resolution/payload-zero checks, value/bias/template patching, bounds/span/address-fit checks, table validation, and per-space READ/WRITE/NO_SYNC derivation consuming generated `lp_hwd_*` contract constants. Kernel `npu_graph.c` still independently validates every user descriptor/reloc and derives `space_access_flags`; `npu_queue.c` derives binding sync flags from validated descriptor access; `backend_npu_dev.c` forwards raw canonical UAPI `npu_graph_reloc_v2`-layout relocs plus BO handle/offset only (no runtime->v2 dialect translation or READ/WRITE/NO_SYNC flag synthesis); validator, loader, runtime, scheduler, baremetal, and mock delegate to the same helper. Kernel-mode plan graph production (`litenpu_executor.c` graph builder + runner-owned canonical reloc scratch in `litenpu_runner_kg.c`, bounded `template_count * 24 B` for kernel-ops width64 plans) populates canonical raw width64 UAPI relocations for every `OP_SET_BASE` descriptor with plan `ABS_BASE`/`BASE_PLUS_OFFSET` kind/delta preserved and strips the template address payload to address-free zero before graph-key CRC computation (stable warm cached handles); exact-capacity caller `static_desc_buf` allocates dedicated bounded create-time host reloc scratch (warm allocation 0, caller buffer never overflowed); runtime-relocated width32 TILE fields are not re-emitted (no double translation), base-reg/no-reloc plans carry zero relocations, and legacy scheduler `graph->relocs` is still rejected by the kernel backend. UAPI (`driver/kernel/include/uapi/litenpu.h`), v6 plan/schema/descriptor/reloc bytes, golden bytes, and RTL are unchanged. P7.S1 adds no new ownership metric keys: `tools/ownership_metrics.py --stage P7.S1` retains the 9-key P6 active set, rc=0, `threshold_failures=[]`; P7.S2 activates scheduler/kernel_core/kernel_bus field/include rules with `pending_legacy=[]` while keeping the same active set/thresholds; P7.S3 activates `prepared_graph_cross_layer_ptrs=0`/`session_executor_direct_kops=0`/`graph_handle_owner_violations=0` (12-key P7.S3/P7 active set; P8.S4 activates `validator_submodule_violations=0` (13-key active set), P8.S7 activates `operator_registry_parity_failures=0` (14-key active set), P8.S8 activates `operator_metadata_manual_mirror_findings=0` from the zero-baseline `operator_metadata_manual_mirror` mirror guard (15-key active set), and P8/P10 are fully active with that 15-key set). P7.S1 contract/parity/static-authority tests extend `test_reloc_contract.py` (helper C probe + no-duplicate guard), `test_kernel_graph_reloc_binding.py` (kernel space-access/flag derivation parity), `test_kernel_validator_parity_matrix.py`, `test_batch_flags_spread_group.py`, and `test_ownership_rules.py`; explicit probe compile lists include `litenpu_reloc_binding.c`; root test file count is now 117. Current counts: 42 `driver/common/*.c` modules; literal stride/STRIDED/PAD64 grep 25/42 informational; profiling source-pattern audit 27 patterns across 9 files; `tools/architecture_baseline.json` 22 entries and `check_layers.py` PASS findings=98 baselined=98 non_baselined=0; 117 root `test/test_*.py` files.

**P7.S2 kernel/userspace scheduler boundary:** `driver/kernel/core/npu_queue.c` no longer includes `litenpu_internal.h` or dereferences userspace scheduler/device state (`ldev->cores`/`deferred_queue`/`job_slots`/`reserved`/`retired_*`); kernel core uses the narrow scheduler lifecycle APIs (`litenpu_sched_default_timeout_ms`, `litenpu_sched_watchdog_poll`, `litenpu_sched_release_begin`/`release_fence_locked`/`release_finish`) plus `litenpu_get_core_caps`/`litenpu_get_num_cores`. Kernel-shared build inputs are explicit in `driver/sources.mk`: `LITENPU_DRIVER_KERNEL_SHARED_SRCS` (bo, reloc_binding, scheduler, scheduler_wait), `LITENPU_DRIVER_KERNEL_SHARED_HDRS` (`litenpu_internal.h`), and `LITENPU_DRIVER_KERNEL_SHARED_INTERNAL_HDRS` (19 explicit internal headers staged by `driver/kernel/Makefile`; no wildcard); `check_layers.py` `kernel_shared` manifest validates those lists, kernel core/bus direct includes use an explicit allowed-header list (forbidding `litenpu_internal.h`, scheduler-private, runner/session/context/exec/model headers), and `litenpu_scheduler_internal.h` is restricted to scheduler owner files. The ownership manifest registers kernel-restricted scheduler/device/core-state/deferred/job-slot and session/context handle fields with pointer edges (`npu_dev.ldev -> litenpu_device_t`) and activates `scheduler`/`kernel_core`/`kernel_bus` at P7.S2; `tools/architecture_baseline.json` was narrowed at P7.S2 (legacy `kernel_core_userspace_include` exception removed; P9.S1 later removed both `production_test_import` adapter/demo exceptions leaving 22 entries; current `check_layers.py` PASS findings=98 baselined=98 non_baselined=0). `tools/ownership_metrics.py --stage P7.S2` keeps the fixed 9-key P6 active metric set/thresholds unchanged, enforces kernel/scheduler private-field/include zero via the activated groups, and reports `pending_legacy=[]` (scheduler-owned pending cleared); `--stage P7.S1`/`--stage P7.S2` active semantics are unchanged (9-key set; P7 metrics populated informationally); P7.S3/P7 activate the 12-key set with `prepared_graph_cross_layer_ptrs=0`/`session_executor_direct_kops=0`/`graph_handle_owner_violations=0` and `pending_legacy=[]`. **P7.S3 kernel batch/fence/graph-handle single-owner boundary:** scheduler thin APIs `litenpu_sched_is_kernel_backend`, `litenpu_sched_kernel_batch_supported`, `litenpu_sched_submit_batch_ext`, and `litenpu_sched_wait_fence_ext` carry kernel batch/fence delegation (alongside `litenpu_sched_ensure_kernel_graph`/`litenpu_sched_kernel_graph_release`/`litenpu_sched_kernel_graph_release_handle`); `litenpu_exec_core.c` batch orchestration and `litenpu_session.c`/`litenpu_executor.c` contain no direct `litenpu_kernel_backend_ops_t`/`kops` references and no `prepared_graph`/`prepared_bindings`/`kernel_graph_handle` internal pointer use. The runner kg cache is the single graph-handle owner: `litenpu_kernel_graph_key_t`/`litenpu_kernel_graph_entry_t`/`kg_cache` live only in runner-owned `litenpu_runner.h`/`litenpu_runner_private.h`/`litenpu_runner*.c`; `litenpu_runner_kernel_graph_cache_prepare`/`litenpu_runner_kernel_graph_cache_commit`/`litenpu_runner_kernel_graph_cache_release_uncached` plus `bind_request`/`commit_prepared`/`invalidate_active` centralize cache/commit/invalidate/release (stateless executor uses `litenpu_runner_t *graph_cache_owner`, `litenpu_exec_build_hw_graph_cached` takes no caller handle, and `litenpu_runner_async_t` request fields remain runner-owned internal/test boundary only). `driver/backends/backend_npu_dev.c` dropped the residual `litenpu_runner.h` include and `driver/backends/linux_file_io.c` uses public `litenpu.h` instead of `litenpu_session.h`; backend include-direction rules are active at P7.S3 (P9.S1 later removed both `production_test_import` adapter/demo exceptions leaving 22 baseline entries; current `check_layers.py` PASS findings=98 baselined=98 non_baselined=0). `check_layers.py` registers rules `prepared_graph_cross_layer_ptr`, `session_executor_direct_kops`, and `graph_handle_owner_violation` in `OWNERSHIP_RULES`/`RULE_NAMES` (never baselined) plus manifest `kernel_graph_boundary` (activation P7.S3, owner runner); `tools/ownership_metrics.py --stage P7.S3`/`--stage P7` activates the 12-key metric set (9 P6 keys + `prepared_graph_cross_layer_ptrs=0`, `session_executor_direct_kops=0`, `graph_handle_owner_violations=0`, real scanner counts, no `null`), P7.S1/P7.S2 keep the 9-key active set with P7 counts populated informationally, and P8.S4 activates validator submodule ownership (`validator_submodule_violations=0`, 13-key active set), P8.S7 activates `operator_registry_parity_failures=0` (14-key active set), P8.S8 activates `operator_metadata_manual_mirror_findings=0` from the zero-baseline `operator_metadata_manual_mirror` mirror guard (15-key active set), and P8/P10 are fully active with that 15-key set (`pending_legacy=[]`, 12/12 representative chains complete, `call_chain_max_hops<=3`, `direct_bypass_calls=0`). `test/test_ownership_rules.py` adds P7.S3 activation/manifest/scanner positive-negative/CLI-rc1-JSON tests, `test_architecture_boundaries.py` updates the exact `RULE_NAMES` set, and `test_p3a_boundary_rules.py` adds baseline-disjoint synthetic rule triggers. **P8 status (committed at `b785924`):** P8.S1/S2/S3/S4/S5/S6/S7/S8/S9 were completed and committed at `b785924`; P8.S9 docs/index closure is complete; Phase 9 P9.S1, P9.S2 and P9.S3 implementations are complete in the working tree (Phase 9 exit V-STATIC-P9/V-SIM-P9/PERF-P9 and commit pending; no Phase 9 commit claimed). P8.S1 adds the pure shared descriptor layout helper `compiler/desc_layout.py` (shared by `layout_normalize.py`/`plan_emitter.py`, forbidden to the oracle); P8.S2 adds `spec/plan_contract.json` `enums.op_type` (32 canonical names/codes, exact prior values) + `enum_aliases.op_type` (`SOFTMAX -> SOFTMAX_FP32`; 33 `OpType.__members__`, alias identity/order) plus closed operator flag/subflag/AUX/layout/IO enums and `wire` LCP2/LOP1/V6IoRecord/GemmParams/epilogue/compute-payload constants, with `tools/gen_contracts.py --check` validating uniqueness/aliases/closed wire layout and generating `compiler/_plan_contract_gen.py` (`LP_OP_TYPE_<CANONICAL>`, `LP_OP_TYPE_SOFTMAX` alias, `LP_OP_TYPE_CODES/ALIASES/MEMBERS` + wire/offset/format metadata) and `driver/include/internal/litenpu_plan_contract_gen.h` (numeric macros incl. alias; strict C99 static-assert probe); `common.py`, `litenpu_hw_regs.h`, `plan_decode.c/.h`, `cpu_step.h`, `plan_payload.py`, and `emulator.py` consume generated constants/aliases only (emulator remains constants-only with no shared math; oracle independence keeps `desc_layout` forbidden and allows only pure generated constants); P8.S2 interface/parity/negative tests live in `test/test_common_abi.py` (33 members/32 codes/alias identity, strict C99 static-assert probe over generated + consumer headers, flags/subflags/wire parity), `test/test_capability_matrix.py` (spec/generated/Python/C/consumer parity, duplicate-code/unknown-alias/alias-conflict/missing/extra generator fixture negatives, unchanged descriptor/golden byte hashes), and `test/test_step_kind_coverage.py` (32 canonical OpType map coverage/alias). P8.S3 mechanically splits the single-pass v6 package validator into five owner modules (`litenpu_plan_validator.c` plus `litenpu_plan_validator_plan.c`/`_reloc.c`/`_payload.c`/`_hardening.c`) behind declaration-only owner-internal `driver/include/internal/litenpu_plan_validator_internal.h`; `check_layers.py` registers all five sources/header in Phase 3A and `_KNOWN_COMMON_SRC`, applies the `litenpu_plan_validator*.c` layout-derivation prefix guard across all five modules, and adds the four new `.c` files/private header plus `litenpu_plan_validator_` prefix to the kernel core/bus forbidden sets (no new ownership rule/metric; `ownership_metrics.py --stage P8.S3` keeps the 12-key P7.S3/P7 active set); all nine direct validator harnesses compile/link all five modules through the shared `test.harness.validator_sources._validator_sources()` helper (re-exported from `test.harness`; P8.S5), and `test_kernel_validator_parity_matrix.py`/`test_phase6_lint_rules.py` use it for their five-module static/real-file checks; stale single-file validator comments are cleaned (comment-only in production C, token-identical), `test_phase6_lint_rules.py` covers all five validator `.c` files, and `test_p3a_boundary_rules.py` covers five-source prefix snapshots plus declaration-only header guard readiness; P8.S4 adds the zero-baseline `validator_submodule_ownership` rule (registered in `OWNERSHIP_RULES`/`RULE_NAMES`; manifest section registers the five validator owner groups `validator_main`/`validator_plan`/`validator_reloc`/`validator_payload`/`validator_hardening`, declaration-only owner-only `litenpu_plan_validator_internal.h`, and the 9 narrow cross-module APIs), enforces owner-only private-header includes and declaration-only body/mutable-global/function-macro rules plus cross-submodule static-helper/private-state/undeclared-call bans across all five `litenpu_plan_validator*.c`, folds the validator prefix layout-derivation hits into the same scanner, activates `validator_submodule_violations=0` (13-key P8.S4–S6 active set; P8.S7 adds `operator_registry_parity_failures=0` (14-key active set) and P8.S8 adds the zero-baseline `operator_metadata_manual_mirror_findings=0` mirror guard/metric (15-key active set)) with `ownership_metrics.py --stage P8.S4` rc=0/`threshold_failures=[]`, and adds `test_ownership_rules.py` P8.S4 manifest/scanner/metrics positive/negative tests plus `RULE_NAMES`/baseline-disjoint updates; error order/diagnostics and v6 schema/descriptor/reloc/plan/golden bytes are unchanged. No v6 schema/descriptor/reloc/plan/golden bytes changed; P8.S2 adds no new active ownership/operator metrics (existing P5–P7 active set unchanged; P8.S4 activates `validator_submodule_violations=0` (13-key active set), P8.S7 activates `operator_registry_parity_failures=0` (14-key active set), P8.S8 activates `operator_metadata_manual_mirror_findings=0` from the zero-baseline `operator_metadata_manual_mirror` mirror guard (15-key active set), and P8/P10 are fully active with that 15-key set). **P8.S6 operator metadata spec + generated tables (committed at `b785924`):** `spec/ops.json` (`schema_version` 1; unique layout: top-level `aliases`, 32 canonical `ops[]` entries with member-name-only `onnx_ops` lists and boolean `boundary_passthrough`, and 86 detailed top-level `onnx_ops[]` entries with closed diagnostic/liveness/frozen/role enums and `DequantizeLinear` as the single `dispatch=false` exception carrying `dispatch_note`) is validated by `tools/gen_contracts.py` `load_ops_spec` / `validate_ops_spec` / `render_contracts` / `--ops-spec` (explicit missing paths raise; only an omitted path with a missing fixture-root `spec/ops.json` falls back to the repo spec, matching `load_plan_spec`). `GENERATED_RELS` is now 9 with `compiler/_op_registry_gen.py` (`OP_REGISTRY`, `OP_CODES` referencing P8.S2 generated constants, `OP_ALIASES`, `OP_ORDER`, `ONNX_REGISTRY`, `ONNX_DISPATCH_OPS` (85), `ONNX_DISPATCH_EXCEPTIONS` (`dict[str,str]`, 1), `ONNX_NONLINEAR_OPS`, `ONNX_STATIC_CONST_OPS`, `OP_FROZEN_TOKENS`, `DIAGNOSTIC_GROUP_OPS`, `LIVENESS_FAMILY_OPS`) and `driver/include/internal/litenpu_op_registry_gen.h` (freestanding C99 static const tables + read-only inline `lp_op_registry_op_known()` / `lp_op_registry_liveness_family()`; no dynamic hooks/callbacks), both `DO NOT EDIT`. `tools/check_layers.py` exempts both generated files in `_HWD_GENERATED_CONTRACT_RELS` (and scans `_op_registry_gen.py` as approved pure generated data), `test_phase6_lint_rules.py` lists both generated exemptions, and `test_descriptor_contract_gen.py` / `test_capability_matrix.py` copy all three spec JSON files into fixture roots and cover 9-artifact tamper, fixture `spec/ops.json` tamper, legacy-root fallback, and explicit missing `--ops-spec` negatives. **P8.S7 operator metadata consumer migration + parity tests (committed at `b785924`):** `spec/ops.json` plus its 9 generated artifacts (`GENERATED_RELS=9`: the 7 earlier generated files plus `compiler/_op_registry_gen.py` and `driver/include/internal/litenpu_op_registry_gen.h`) are the single operator-metadata source, and the new thin pure-query `compiler/operators.py` (lazy export `litenpu.compiler.operators`; listed in `PHASE3A_APPROVED_PYTHON_RELS` as approved pure Python) is the single query truth source over those generated tables (no hand-maintained op/ONNX lists, no business logic, callbacks/hooks, or dynamic dispatch; mutable lookups return copies). `compiler/capabilities.py` builds `OperatorCapability`/`OnnxOpCapability` dataclasses/mappings from generated metadata via `operators` while keeping only feature predicates/fusion policy and the 3 hand policy sets (`_W4_DTYPE_CAPABLE_ONNX_OPS`, `_CORE_BASE_EPILOGUE_PRODUCERS`, `_CORE_BASE_BIAS_PRODUCERS`); `BOUNDARY_PASS_LAYER_OPS` is derived from `spec/ops.json` `boundary_passthrough` (canonical codes `{0,16,17,21}`, no literal). `compiler/compiler_diagnostics.py` diagnostic groups (`MAC`/`NORM`/`POINTWISE_SIMPLE`/`METADATA_CPU`), `compiler/onnx_frontend/utils.py` `_NONLINEAR_OPS`/`_STATIC_CONST_OPS`, and `compiler/frontend_onnx.py` dispatch keys (`_NODE_DISPATCH` keeps its 85 hand key->handler bindings and matches generated `ONNX_DISPATCH_OPS`; `DequantizeLinear` remains the single `ONNX_DISPATCH_EXCEPTIONS` `dict[str,str]` entry with exact spec note; 86 detailed ONNX ops total) derive from the generated registry. In C, `driver/common/litenpu_plan_validator_payload.c` calls generated `lp_op_registry_op_known()` (32-case switch removed) and `driver/common/litenpu_liveness.c` calls generated `lp_op_registry_liveness_family()` (family switch removed; unknown -> `UNKNOWN`, enum values unchanged). `test/test_operator_registry.py` adds non-tautological parity/tamper/negative coverage: spec<->generated Python/C<->`OpType`/aliases<->32 `OperatorCapability`/86 ONNX metadata fields<->diagnostic groups<->liveness all 256 codes<->frontend roles/dispatch/exception/nonlinear/static-const<->frozen P3 fallback sets<->`BOUNDARY_PASS_LAYER_OPS`<->7 exempt policy sets in spec/`OpType`<->`test/model_matrix` 27 ops/`test_step_kind_coverage` maps, plus the P8.S2 interface segment (33 `OpType` members/32 codes/alias identity/strict C99 probe/duplicate-code+unknown-alias+alias-conflict generator negatives). `tools/ownership_metrics.py --stage P8.S7` activates `operator_registry_parity_failures=0` as the 14-key active set (P8.S4 13 keys + parity); P8.S8 adds the zero-baseline `operator_metadata_manual_mirror` guard/allowlists (exact 7 exempt policy sets; `BOUNDARY_PASS_LAYER_OPS` spec-derived and not exempt; descriptor-opcode alias exception `LITENPU_HW_REGS_DESC_OPCODE_ALIASES` = `SET_BASE`/`NOP_FENCE`) and activates `operator_metadata_manual_mirror_findings=0` as the 15-key active set (P8/P10 fully active); P8.S9 docs/index closure is complete (committed at `b785924`); Phase 9 P9.S1, P9.S2 and P9.S3 implementations are complete in the working tree (Phase 9 exit V-STATIC-P9/V-SIM-P9/PERF-P9 and commit pending; no Phase 9 commit claimed). Current counts: 117 root `test/test_*.py`, 42 `driver/common/*.c`, literal stride/STRIDED/PAD64 grep 25/42 informational, profiling source-pattern audit 27 patterns across 9 files, `tools/architecture_baseline.json` 22 entries, `check_layers.py` `findings=98 baselined=98 non_baselined=0`. P8.S7 changes no RTL/UAPI/v6 schema/descriptor/reloc/plan/golden bytes (P3 frozen four files zero diff). **P8.S8 operator metadata manual-mirror guard/allowlists/docs (committed at `b785924`):** `tools/check_layers.py` registers the zero-baseline `operator_metadata_manual_mirror` rule (`OPERATOR_METADATA_RULES`, in `RULE_NAMES`) scanning module-level assignments in `compiler/capabilities.py`/`compiler/compiler_diagnostics.py`/`compiler/frontend_onnx.py`/`compiler/operators.py` + all `compiler/onnx_frontend/**/*.py` + all `compiler/passes/**/*.py` (generated `_op_registry_gen.py` exempt) plus C checks on `litenpu_plan_validator*.c`/`litenpu_liveness.c`/`litenpu_hw_regs.h`; `OPERATOR_METADATA_EXEMPT_SYMBOLS` is the exact 7 hand-written policy/fusion/lowering sets (`capabilities.py::_W4_DTYPE_CAPABLE_ONNX_OPS`/`_CORE_BASE_EPILOGUE_PRODUCERS`/`_CORE_BASE_BIAS_PRODUCERS`, `passes/entry_binding.py::_FUSABLE_PRE_OPS`/`_SPATIAL_POOL_OPS`, `passes/pad_elimination.py::_STRIDED_ENTRY_CONSUMER_OPS`, `passes/fallback_diagnostics.py::_GLUE_CPU_OPS`) whose members are enforced in `spec/ops.json`/`OpType` by `test_operator_registry.py`, `BOUNDARY_PASS_LAYER_OPS` is spec-derived from `boundary_passthrough` and is not exempt, and `LITENPU_HW_REGS_DESC_OPCODE_ALIASES = frozenset({"LITENPU_OP_SET_BASE", "LITENPU_OP_NOP_FENCE"})` is the explicit descriptor-opcode alias exception (from `LITENPU_DESC_OP_*`, not `OpType`); `tools/ownership_metrics.py --stage P8.S8` activates `operator_metadata_manual_mirror_findings=0` as the 15-key active set (P8/P10 fully active with the same 15-key set; P8.S9 uses the same set and docs/index closure is complete), `test/test_operator_registry.py` adds synthetic manual-mirror positive/negative cases, and `test/test_ownership_rules.py` adds P8.S8 activation tests; P8.S9 docs/index closure is complete (committed at `b785924`); Phase 9 P9.S1, P9.S2 and P9.S3 implementations are complete in the working tree (Phase 9 exit V-STATIC-P9/V-SIM-P9/PERF-P9 and commit pending; no Phase 9 commit claimed).

**P8.S9 docs/index closure (committed at `b785924`):** P8.S1–P8.S9 implementation stages were completed and committed at `b785924`; P8.S9 docs/index closure reconciles all tracked docs/README/AGENTS with the single operator-metadata source `spec/ops.json` + 9 generated artifacts (`GENERATED_RELS=9`) queried via thin pure-query `compiler/operators.py` (32 canonical ops/33 `OpType.__members__` with `SOFTMAX -> SOFTMAX_FP32`; 86 detailed ONNX ops; `DequantizeLinear` sole `dispatch=false` exception with `dispatch_note`, handled by the `OnnxFrontendContext` prepass/constant-expression path and no `_NODE_DISPATCH` handler), the zero-baseline `operator_metadata_manual_mirror` guard (`OPERATOR_METADATA_RULES`, exact 7 `OPERATOR_METADATA_EXEMPT_SYMBOLS`, spec-derived `BOUNDARY_PASS_LAYER_OPS` not exempt, descriptor-opcode aliases `LITENPU_OP_SET_BASE`/`LITENPU_OP_NOP_FENCE`), the frozen C CPU fallback surface (30 / 27 / 30 / 28 / 6) with new-operator intake only via `compiler/onnx_frontend/` + `compiler/passes/*` composing existing primitives, and the P5/P6 fixed header matrix (five execution-core owner `.c` files, opaque `litenpu_exec_core.h`, declaration-only `litenpu_exec_core_internal.h`/`litenpu_runner_internal.h`/`litenpu_plan_validator_internal.h`, owner-only layout `litenpu_model_internal.h` (`litenpu_model.c` only), owner-only private headers), runtime caller-allocated complete types in `litenpu_runtime.h` with narrow accessor/mutator-only access, single per-core error/diag owner policy, P5–P8 ownership guards/scanners in `tools/check_layers.py`, `tools/ownership_metrics.py --stage <id>` grammar (legal IDs exactly `P5.S2`/`P5.S3`/`P5.S4`/`P5`, `P6.S1`/`P6.S2`/`P6.S3`/`P6.S4`/`P6`, `P7.S1`/`P7.S2`/`P7.S3`/`P7`, `P8.S1`–`P8.S9`/`P8`, `P10.S1`/`P10.S2`/`P10`; `P5.S1`/unknown exits rc=2; threshold failure still writes JSON and exits rc=1; 15-key active set at `P8.S8`/`P8.S9`/`P8`/`P10.S1`/`P10.S2`/`P10`), and `test/test_ownership_rules.py` + `test/test_operator_registry.py` indexes. Explicit non-goals/deferred (future independent ADR under `doc/adr/` + explicit user approval required): operator recipe split (`compiler/ops/*`, OE2), generic versioned `OpRecord`/`ComputePayload` envelope or schema bump (OE1), L3/L4 new hardware-primitive governance (OE3), dynamic plugins/hooks/callback tables or function-pointer dispatch, new `LITENPU_OP_*`/C CPU fallback ops, and opaque runtime creation APIs/mandatory heap allocation. P8.S9 changes docs only (no production/tools/tests/spec/generated/RTL/targets/v6 schema or ABI changes) and cleans stale current-state references; Phase 8 was committed at `b785924`; Phase 9 P9.S1, P9.S2 and P9.S3 implementations are complete in the working tree (Phase 9 exit V-STATIC-P9/V-SIM-P9/PERF-P9 and commit pending; no Phase 9 commit claimed).

---

## 1. Architecture contract

LiteNPU is an **overlay**: a fixed, parameterised tile engine in the FPGA fabric plus a dynamic model
package in memory. Model topology, layer sizes and weights live in `litenpu_pkg.bin`, so re-targeting
a different network regenerates the package only — never the bitstream.

| Lives in hardware (bitstream) | Lives in the soft-core (firmware) |
|---|---|
| Tile geometry, SIMD width, lanes, DMA width (`HardwareConfig`) | Layer graph, tile iteration order, address arithmetic |
| Optional feature blocks selected by `HWFeature` | Dtype/quantisation dispatch, CPU fallback for unsupported ops |
| `TensorDMA` engine (2D strided bursts, on-chip arena routing) | Package load, CRC32 and `HW_CAPS` verification |
| Descriptor ring fetch/dispatch (`CommandRing v2`) | Descriptor ring construction and doorbell updates |
| Requantise / clamp / LUT epilogue, accumulator | Cache maintenance and ownership hand-off |
| 32-bit CSR slave, W1C interrupt register | Interrupt enable policy, job scheduling |

Two consequences shape everything below:

1. **`--features` is bitstream-time.** It selects which optional datapath blocks are synthesized into
   this bitstream (`HWFeature`, `common.py:599`). It is *not* a runtime switch — changing it requires a
   new synthesis run and a new `.bit`.
2. **Capabilities are self-describing.** The synthesized configuration is readable at runtime
   (`caps0`/`caps1`/`dtype_mask`/`feature_mask`/`topology_info`) and is also written to `csr.csv`, so
   the compiler can lower a model for exactly one bitstream and the loader can refuse to run a package
   built for a different one.

---

## 2. `add_litenpu()` reference

`soc/integration.py:1164`. Call it after the CSR bus and memory controller exist (so `mode="auto"` can
see `soc.sdram`) and before the build step.

```python
def add_litenpu(
    soc,
    name: str = "litenpu",
    mode: str = "auto",
    tile_m: int = 16,
    tile_n: int = 16,
    tile_k: int = 16,
    simd_k: int = 8,
    lanes_n: int = 8,
    fifo_depth: int = 32,
    features: HWFeature | str | int = HWFeature.CNN,
    supported_dtypes: tuple[DType, ...] | None = None,
    onchip_arena_kb: int = 0,
    clock_domain: str = "sys",
    npu_clk_freq: int | float | None = None,
    with_irq: bool = False,
    vram_bytes: int | None = None,
    mem_is_device_local: bool = False,
    dma_phys_offset: int | None = None,
    phys_addr_width: int = PHYS_ADDR_BITS,      # 48
    w4_dsp_lanes: int | str = "auto",
    small_ram_style: str = "auto",
    m_axi = None,
    dma_bus_width: int | None = None,
    axi_id_width: int = 1,
    norm_max_row_bytes: int = 4096,
    resize_max_pixel_bytes: int = 1024,
) -> LiteNPUCore
```

### 2.1 Parameters

| Parameter | Type | Default | Meaning | Constraints |
|---|---|---|---|---|
| `soc` | `SoCCore`/`SoCMini` | — | Host SoC. Needs `soc.bus` (Wishbone mode) or `soc.sdram` (native mode); CSR data width must be 32. | Non-32-bit CSR data width raises `ValueError` (`integration.py:1193`) |
| `name` | `str` | `"litenpu"` | Module name and CSR bank prefix (`<NAME>_engine_*`, `<NAME>_cmdq_*`). | Unique in the SoC; second core is conventionally `litenpu1` … `litenpu7` |
| `mode` | `str` | `"auto"` | DMA backend: `auto`, `native`, `wishbone`, `axi`. | Any other value raises `ValueError` |
| `tile_m` | `int` | `16` | Output tile rows (M). | `> 0`; the v6 package stores tile/simd geometry as `uint32` fields in the 40-byte `lp_hw_geometry_t` within `lp_pkg_v6_header_t` (no legacy packed header fields); hardware `CAPS1` fields are 8-bit and CPU fallback/software-HAL buffers cap tile dimensions at `LITENPU_MAX_TILE_DIM` (64) |
| `tile_n` | `int` | `16` | Output tile columns/channels (N). | Multiple of `lanes_n`; also multiple of DMA bytes (`core/engine.py:103`) |
| `tile_k` | `int` | `16` | Reduction depth sub-tile (K). | Multiple of `simd_k`; multiple of DMA bytes; even when `LOWBIT` |
| `simd_k` | `int` | `8` | INT8 SIMD dot-product width per PE lane. | Clamped to `dma_bus_width // 8`; `simd_k * 8 ≤ dma_bus_width` |
| `lanes_n` | `int` | `8` | Parallel output-channel PE lanes. | `tile_n % lanes_n == 0` |
| `fifo_depth` | `int` | `32` | `TensorDMA` read/write stream FIFO depth. | `None` falls back to the DMA default (`32` AXI/native, `16` Wishbone) |
| `features` | `HWFeature`/`str`/`int` | `HWFeature.CNN` | Feature mask or expression (see §3). | Parsed by `HWFeature.parse()`; out-of-range masks raise |
| `supported_dtypes` | `tuple[DType, ...]`/`None` | derived | Explicit dtype override; `None` derives from `features`. | Derivation: INT8 always, `+UINT8` with `POINTWISE`, `+INT4/UINT4` with `LOWBIT` |
| `onchip_arena_kb` | `int` | `0` | On-chip Block-RAM activation scratchpad in KiB. | `≥ 0`; `0` disables; size must be 64B-aligned and ≤ `0xFFFF` KiB |
| `clock_domain` | `str` | `"sys"` | Clock domain the engine + DMA run in. | Non-`sys` requires AXI or NativePort, never Wishbone |
| `npu_clk_freq` | `int`/`float`/`None` | `soc.sys_clk_freq` | Engine clock **reported** to tools (constant `<NAME>_NPU_CLK_FREQ`). | Clock generation stays the target's job |
| `with_irq` | `bool` | `False` | Connect `core.irq` to `soc.irq` (only if `soc.irq.enabled`). | W1C `irq_status`/`irq_enable` CSRs always exist |
| `vram_bytes` | `int`/`None` | inferred | Physical DRAM capacity in bytes, exported as lo/hi constants. | `≥ 0`; `0` = unbounded |
| `mem_is_device_local` | `bool` | `False` | `False`: engine memory is the host/CPU-visible RAM (apply `dma_phys_offset`). `True`: device-local memory (PCIe card DDR). | Affects `dma_phys_offset` inference and the `topology_info` bit 0 |
| `dma_phys_offset` | `int`/`None` | inferred | `cpu_phys_addr = dma_addr + dma_phys_offset`. | `[0 .. 2^64-1]` |
| `phys_addr_width` | `int` | `48` | Physical DMA byte-address width. | `[32..64]` |
| `w4_dsp_lanes` | `int`/`str` | `"auto"` | W4A8 high-half DSP lane mapping. | `"auto"` or `[0..lanes_n]` |
| `small_ram_style` | `str` | `"auto"` | `ram_style` for small ≤2-port sync RAMs. | `auto`, `block`, `distributed` |
| `m_axi` | `AXIInterface`/`None` | `None` | AXI4 master for DMA. | Must be an `AXIInterface`; supplying it forces `mode="axi"` |
| `dma_bus_width` | `int`/`None` | `128` for AXI | DMA data width. Ignored/clamped in native and Wishbone modes. | `32`, `64`, `128`, `256` |
| `axi_id_width` | `int` | `1` | AXI ID width when the interface is created internally. | — |
| `norm_max_row_bytes` | `int` | `4096` | Row buffer size for LayerNorm/RMSNorm/Softmax. | `[256..16384]`, multiple of DMA bytes |
| `resize_max_pixel_bytes` | `int` | `1024` | Pixel buffer for `RESIZE_NN`. | `[256..4096]`, multiple of DMA bytes |

### 2.2 Mode resolution

`auto` picks the fastest available path (`integration.py:1203`):

| Condition | Resolved mode | DMA interface created |
|---|---|---|
| `m_axi is not None` | `axi` | Uses the given `AXIInterface`, or builds one (`data_width=dma_bus_width or 128`, `address_width=phys_addr_width`, `version="axi4"`) |
| `hasattr(soc, "sdram")` | `native` | One `mode="read"` + one `mode="write"` port from `soc.sdram.crossbar` |
| otherwise | `wishbone` | Two `wishbone.Interface` masters on `soc.bus` (`<name>_rd`, `<name>_wr`) |

Mode-specific effects worth knowing before choosing:

- **`native`** takes `dma_bus_width` from the crossbar port, not from the argument, and requests
  `clock_domain="sys"` ports. With `clock_domain != "sys"` it instead creates ports in that domain plus
  `LiteDRAMNativePortCDC` bridges (`cmd_depth=16`, `wdata_depth=32`, `rdata_depth=32`) registered as
  submodules `<name>_rd_cdc` / `<name>_wr_cdc`, and a `_NativeWriteCDCDrainTracker` so `wr_done` waits
  for the write FIFO to drain into `cd_sys` (`integration.py:1277`).
- **`axi`** sets `dma_bus_width` from `m_axi.data_width` and `phys_addr_width` from
  `m_axi.address_width` when a pre-built interface is supplied. `vram_bytes` defaults to `0`
  (unbounded) in this mode.
- **`wishbone`** uses `soc.bus.data_width` — typically 32 bits — which clamps `simd_k` to `4` and caps
  throughput far below the DRAM path. It refuses `clock_domain != "sys"` outright.
- In every mode `simd_k` is **silently clamped** to `dma_bus_width // 8`. Since weight packing depends
  on `simd_k`, the compiler must be fed this target's `csr.csv`, not a default config.

### 2.3 What you get back

`LiteNPUCore` (`integration.py:976`) is a `LiteXModule` with `AutoCSR`; its two CSR sub-banks are laid
out as `engine` (offsets `0x00..0xB4`) and `cmdq` (`0xB8..0xD8`).

| Attribute | Type | Purpose |
|---|---|---|
| `cfg` | `HardwareConfig` | Resolved (post-clamp/validation) configuration |
| `clock_domain` | `str` | Effective engine clock domain |
| `engine` | `TileEngine` or `_EngineCDCBridge` | CSR bank + status/IRQ; the bridge mirrors all CSRs into `cd_npu` when asynchronous |
| `npu_engine` | `TileEngine` | The datapath instance itself (renamed into `cd_npu` when asynchronous) |
| `dma` | `TensorDMA` | Memory-side DMA engine; expose `.m_axi` for AXI, ports are already wired otherwise |
| `m_axi` | `AXIInterface`/`None` | Master to wire to pads/interconnect (AXI mode only) |
| `irq` | `Signal` | `= (engine.irq_status & engine.irq_enable) != 0`; level, W1C-cleared |

Constants added to `soc` (visible in `csr.csv` as lowercase `constant` rows) are listed in §6.

### 2.4 Minimal target

```python
# $TARGET (e.g. targets/<board>_litenpu_baremetal.py) — relative layout only.
from litex.soc.cores.xadc import S7SystemMonitor        # board-dependent monitor core
from litex.soc.integration.soc_core import SoCCore

from litenpu.common import HWFeature
from litenpu.soc import add_litenpu, add_litenpu_jtag_cable, add_litenpu_sysmon_constants


class MySoC(SoCCore):
    def __init__(self, platform, sys_clk_freq=100e6, **kwargs):
        kwargs.setdefault("uart_name", "serial")
        SoCCore.__init__(self, platform, sys_clk_freq,
                         ident="LiteNPU SoC", **kwargs)

        add_litenpu_jtag_cable(self, "digilent_hs2")       # -> LITENPU_JTAG_CABLE

        # Memory MUST exist before add_litenpu() for mode="auto" to select NativePort.
        self.add_sdram("sdram", phy=..., module=..., l2_cache_size=0)

        self.xadc = S7SystemMonitor()
        add_litenpu_sysmon_constants(self)                 # -> LITENPU_XADC_*

        self.litenpu = add_litenpu(
            self,
            name            = "litenpu",
            mode            = "auto",
            features        = HWFeature.parse("CNN+LOWBIT"),
            tile_m=16, tile_n=16, tile_k=16,
            simd_k=8, lanes_n=8,
            onchip_arena_kb = 64,
            with_irq        = True,
        )
```

---

## 3. `HWFeature` reference

`common.py:599`, an `IntFlag`. Bit 0..3 are orthogonal datapath blocks; presets are simply OR-ed
combinations living in the same namespace.

| Name | Value | Synthesizes | Principal operators |
|---|---:|---|---|
| `CORE_BASE` | `0x00` | PE array, accumulator, epilogue, ping-pong buffers, `CommandRing`, tile FSM | INT8 GEMM/linear, symmetric weights |
| `POINTWISE` | `0x01` | `PointwiseEngine`, `LutTableBuffer`, `DMA2DOpEngine`, stream mux | UINT8/asymmetric quant, Add/Mul, 256B LUT activation, 2D copy/fill/resize/gather |
| `SPATIAL2D` | `0x02` | `Spatial2DUnit` + line buffers | On-the-fly im2col / dilated Conv2D, depthwise Conv2D, Max/Avg/GlobalAvgPool |
| `TRANSFORMER` | `0x04` | `TileTransposeUnit`, `NormReduceEngine` | Dynamic activation BMM, transpose, LayerNorm, RMSNorm, row Softmax |
| `LOWBIT` | `0x08` | `WeightUnpacker` | W4A8 INT4/UINT4, per-channel and group quant |

| Preset | Value | Composition |
|---|---:|---|
| `CORE_BASE` | `0x00` | — (base datapath only) |
| `CNN` *(default)* | `0x03` | `POINTWISE \| SPATIAL2D` |
| `SEQ_TF` | `0x05` | `POINTWISE \| TRANSFORMER` |
| `VIT` | `0x07` | `POINTWISE \| SPATIAL2D \| TRANSFORMER` |
| `FULL` | `0x0F` | `POINTWISE \| SPATIAL2D \| TRANSFORMER \| LOWBIT` |

### 3.1 Expression grammar

`HWFeature.parse()` (`common.py:613`) accepts an `HWFeature`, an `int`, a hex/numeric string, a preset
name, or a `+`/`-` expression. `|` and `,` are aliases for `+`. Names are case-insensitive and tolerate
the prefixes `litenpu_feat_`, `hwfeature.` and `feat_`.

| Input | Result | Note |
|---|---|---|
| `"CNN"` | `0x03` | Preset |
| `"CNN+LOWBIT"` | `0x0B` | Preset plus one block |
| `"FULL-TRANSFORMER"` | `0x0B` | Subtraction: `0x0F & ~0x04` |
| `"POINTWISE\|SPATIAL2D"` | `0x03` | `\|` alias |
| `"pointwise"` | `0x01` | Case-insensitive |
| `"0x0F"`, `"15"` | `0x0F` | Numeric form |
| `"none"`, `"base"`, `"0"` | `0x00` | `CORE_BASE` aliases |

Invalid tokens, empty strings and masks outside `0x00..0x0F` raise `ValueError`.
`HWFeature.format_expr()` produces the canonical form used in `csr.csv`
(`<NAME>_FEATURES_EXPR`) and in `hw_manifest.json` (`hw_config.features`): a preset name when the mask
matches one exactly, otherwise `+`-joined atomic block names. Note the round trip is not always the
input string — `"CNN+LOWBIT"` and `"FULL-TRANSFORMER"` both normalize to
`"POINTWISE+SPATIAL2D+LOWBIT"` (`0x0B`), which is not itself a preset. Compare masks, not strings.

### 3.2 How required features and package geometry are recorded and checked

1. **Compiler** emits the v6-only package (`LITENPU_PKG_ABI_VERSION=6`; no minimum-accepted-version
   constant). The 128-byte `lp_pkg_v6_header_t` carries **`required_features`** at offset 24 (rather than
   legacy header flag bytes), a 40-byte `lp_hw_geometry_t` (`uint32` `tile_m`/`tile_n`/`tile_k`/`simd_k`/
   `lanes_n`/`dma_bus_width`/`onchip_arena_bytes` plus FNV-1a64 `hash`), and a versioned section
   directory/TLV (`EXEC_PLAN`, `TENSORS`, `STEPS`, `BUFFERS`, `TEMPLATES`, `RELOCS`, `NAMES`,
   `CONSTANTS`) holding exactly one immutable `ExecutionPlan`. Header `flags` and reserved bytes
   must be zero. `CONSTANTS` uses the LCP2 header/regions (weights, epilogue, params, aux, 128-byte
   `LOP1` `OpRecord` records, 64-byte `V6IoRecord` I/O records) and `TEMPLATES` holds real 64-byte
   `HWTileDesc` descriptors patched by `lp_reloc_t`. v4/v5/unknown ABI versions are rejected before
   payload parsing with `LITENPU_ERR_BAD_ABI`; legacy v5 header/descriptor readers and v4/v5
   acceptance paths are removed.
2. **Hardware** reports its synthesized mask in `engine.feature_mask` (`0x40`) and its tile/DMA/
   on-chip geometry in the `CAPS0`/`CAPS1`/capability registers and `csr.csv`.
3. **Loader** (`lp_pkg_load_and_validate_ctx` / `lp_plan_validate_v6_package_ctx` production context
   path; `driver/common/litenpu_plan_loader.c`, the five `driver/common/litenpu_plan_validator*.c` owner modules behind declaration-only `driver/include/internal/litenpu_plan_validator_internal.h`) builds an explicit
   validation context from device capabilities (`hw_geometry`, available features, dtype mask,
   on-chip bytes), runs the single-pass validator with structured diagnostics (including all
   view-hardening checks), and evaluates every template with the generated full-config descriptor
   rules. Structural-only validation is selected by clearing
   `LP_PLAN_VALIDATION_FLAG_CHECK_DESC_CONFIG` in that context. It rejects the
   package with `LITENPU_ERR_HW_CAPS_MISMATCH` when `(required_features & ~available_features) != 0`
   (or a template lacks a required feature), `LITENPU_ERR_BAD_PACKAGE` for other descriptor/config
   contract violations, `LITENPU_ERR_ARENA_TOO_SMALL` for evaluator on-chip capacity/overflow
   (`EACCES`), and `LITENPU_ERR_INVALID_ARG` for unknown context flags; any `hw_geometry` field
   (`tile_m`, `tile_n`, `tile_k`, `simd_k`, `lanes_n`, `dma_bus_width`, `onchip_arena_bytes`)
   mismatch is rejected and the stored FNV-1a64 geometry hash must match the fields. Admission
   separately rejects model-resident memory shortfalls (`NO_MEM`) or a plan whose
   `total_onchip_bytes` exceeds on-chip capacity (`ARENA_TOO_SMALL`). Descriptor `operand.align` is
   metadata-only (computed/reported, not enforced).
4. **CPU fallback** is explicit in the v6 plan (`COMPUTE_CPU` steps chosen at compile time); the
   loader does not silently fall back when a required feature bit or geometry field is missing.

So a `CNN` bitstream cannot run a package compiled for `FULL`, and lowering with `--features` that
differ from the target's `csr.csv` produces a package that the loader refuses at load time (not at the
first wrong tile).

In the current P9.S3 working tree the C runtime supports v6 load, model/IO metadata,
capability/geometry/admission validation through loader Option A context/full-config evaluation
(including public `litenpu_load_diag_t` required/available diagnostics and cumulative per-core
ONCHIP admission/affinity/binding/reclaim), zero-allocation binding/reloc patching, and production
inference execution through the mechanical serial ExecutionPlan executor/runner/context paths,
including context scheduler/BO ownership, coalesced exact-range sync, fused input/output staging,
direct-IO caller-BO zero-copy bindings for eligible RAW plans, CPU-fallback packed-weight mapping,
and HW `IM2COL_NEEDED` prepass/grouped scratch support. `-9 LITENPU_ERR_UNSUPPORTED_OP` remains only
for genuinely unsupported capability/contract gates (for example active `tile_loop.pipe_depth > 0`,
the reserved/removed `LITENPU_BATCH_FLAG_SPREAD` bit, and unsupported op/dtype/layout
combinations), not blanket execution deferral. The 64B `HWTileDesc` field/bitfield/evaluator/rule
contract is generated from `spec/plan_contract.json` by `tools/gen_contracts.py` into
`compiler/_hw_desc_contract_gen.py` and
`driver/include/internal/litenpu_hw_desc_contract_gen.h`; Phase 7 enforces generator structural
invariants and dynamic capability feature bits from the spec (no hardcoded `_HWD_FEATURE_NAMES`;
`align_semantics: metadata_only`), adds `compiler/plan_emitter.py`'s final `check_config`
self-check over every emitted descriptor (`EMITTED_DESCRIPTOR_CONTRACT`, emitted bytes unchanged),
and keeps read-only boot-ROM contract-parity tests over `software/` headers/code. The kernel
table-driven full-config validator replaces the handwritten branch in `driver/kernel/core/npu_graph.c`
(legacy lint exemption removed; `_KERNEL_LEGACY_OP_BRANCH_EXEMPTIONS` empty), consumes generated
helpers, accepts address-free TILE/OP_SET_BASE/OP_NOP_FENCE templates via UAPI ABI v3 graph-create v2
structural relocs, caches per-segment graph handles, maps `GROUP_WAIT` to `NPU_BATCH_GROUP_FENCE`,
and removes/reserved-rejects `NPU_BATCH_SPREAD` (`-EOPNOTSUPP`; unknown `-EINVAL`). Kernel UAPI v1/v2
structure layouts remain versioned; the active ABI is v3 (device reports `abi_version = 3`). `compiler/plan_emitter.py` remains the
sole op→descriptor emitter (`litenpu_emit_*` removed; `litenpu_cmd_builder.c` is a 149-line graph
container/reloc/finalize module; shared P7.S1 relocation/binding helper `litenpu_reloc_binding.c` is in the kernel shared subset and 42 `driver/common/*.c` modules including the P6.S1 split
runner owner modules `litenpu_runner.c`/`_io`/`_templates`/`_kg`/`_async`/`_rows` behind
declaration-only `litenpu_runner_internal.h` and owner-only `litenpu_runner_private.h`). Non-legacy runtime
layout/stride/tail/weight/tile/group geometry is consolidated in approved `lp_layout_*` modules
(`litenpu_layout.c`/`litenpu_layout_f32.c`/`litenpu_layout_runtime.c` + `litenpu_layout_view.c`
helper) with `litenpu_exec_io.c` user-tensor boundary (split execution core: `litenpu_exec_core.c`,
`litenpu_exec_io.c`, `litenpu_exec_shape_cache.c`, `litenpu_exec_async.c`,
`litenpu_exec_error.c`), with the P6.S3 runtime probe guard active over test/profiling embedded-C harness strings (`runtime_probe_direct_field_access`). Phase 5 was independently verified PASS and is
committed at `0e4b5da` (`V-STATIC-P5` `build/refactor/verify/P5/static/report.md`; `V-SIM-P5`
`build/refactor/verify/P5/sim/report.md`); Phase 6 was independently verified PASS at its exit
(`V-STATIC-P6` `build/refactor/verify/P6/static/report.md`; `V-SIM-P6`
`build/refactor/verify/P6/sim/report.md`: 48 suite-runs/47 distinct modules, 350 test-runs/344
distinct tests, 0 failures/errors/skips). Phase 7 implementation (retained in the committed tree)
was independently verified PASS (host-only: `V-STATIC-P7`
`build/refactor/verify/P7/static/report.md`; `V-SIM-P7`
`build/refactor/verify/P7/sim/report.md`: 169 fresh test-runs, 0 failures/errors/executed skips,
4 reused-with-hash suites; no Phase 7 commit hash claimed; no board/hardware test performed,
ORCH post-P7 hardware test pending/separate; evidence registry
`build/refactor/P7/EVIDENCE_REGISTRY.md`). See
[`api_software.md`](api_software.md#5-package-binary-abi-guarantees) for the full package ABI.

---

## 4. `HardwareConfig`

`common.py`, frozen dataclass — the single source of truth for one engine instance. It is built
inside `add_litenpu()`, exported to `csr.csv` / `hw_manifest.json` via
`serialize_hw_config_manifest()` (keys are exactly `dataclasses.fields(HardwareConfig)` in
dataclass order, driven by the single `HW_CONFIG_MANIFEST_KEYS` mapping), and reconstructed by
`load_hw_config_from_dir()` (`common.py`) through that same mapping.

| Field | Type | Default | Meaning |
|---|---|---:|---|
| `abi_version` | `int` | `3` | HW ABI (CSR + `HWTileDesc` layout), exposed in `CAPS0[31:24]`. Distinct from the package ABI: v6-only (`LITENPU_PKG_ABI_VERSION=6`), with v4/v5/unknown rejected `LITENPU_ERR_BAD_ABI` |
| `tile_m` | `int` | `16` | Output tile rows |
| `tile_n` | `int` | `16` | Output tile columns |
| `tile_k` | `int` | `16` | Reduction sub-tile depth |
| `simd_k` | `int` | `8` | SIMD dot-product width |
| `lanes_n` | `int` | `8` | Parallel output lanes |
| `dma_bus_width` | `int` | `128` | DMA data width in bits |
| `num_engines` | `int` | `1` | Engines described by this config (`≥ 1`) |
| `features` | `HWFeature` | `CNN` | Feature mask (parsed in `__post_init__`) |
| `supported_dtypes` | `tuple[DType, ...]` | derived | Derived from `features` unless overridden |
| `sp_linebuf_bytes` | `int` | `16384` | `Spatial2DUnit` line-buffer budget; `0` or a DMA-multiple |
| `pw_chunk_bytes` | `int` | `1024` | Pointwise streaming chunk |
| `onchip_arena_bytes` | `int` | `0` | On-chip scratchpad capacity |
| `phys_addr_width` | `int` | `48` | Physical DMA byte-address width |
| `mem_is_device_local` | `bool` | `False` | Device-local memory (PCIe card DDR) |
| `vram_bytes` | `int` | `0` | Physical memory capacity (`0` = unbounded) |
| `dma_phys_offset` | `int` | `0` | CPU→DMA address offset |
| `cmdq_fifo_depth` | `int` | `32` | Descriptor prefetch FIFO |
| `max_ring_order` | `int` | `16` | Largest accepted `ring_order` |
| `w4_dsp_lanes` | `int`/`"auto"` | `"auto"` | W4A8 DSP lane mapping |
| `small_ram_style` | `str` | `"auto"` | `ram_style` for small sync RAMs |
| `norm_max_row_bytes` | `int` | `4096` | Norm/Softmax row buffer |
| `resize_max_pixel_bytes` | `int` | `1024` | `RESIZE_NN` pixel buffer |

Derived properties used throughout the ABI: `onchip_arena_kb`, `vram_bytes_lo/hi`,
`dma_phys_offset_lo/hi`, `feature_mask`, `features_expr`, `dtype_mask`, `topology_info_word`,
`hw_caps_word0` / `hw_caps_word1`.

### 4.1 Validation rules (`HardwareConfig.validate()`, `common.py:911`)

| Rule | Failure |
|---|---|
| `tile_m`, `tile_n`, `tile_k` positive; `num_engines ≥ 1` | `ValueError` |
| `tile_k % simd_k == 0` | `ValueError` |
| `tile_n % lanes_n == 0` | `ValueError` |
| `dma_bus_width ∈ {32, 64, 128, 256}` **and** `≥ simd_k * 8` | `ValueError` |
| `LOWBIT` ⇒ `tile_k` even | `ValueError` |
| `sp_linebuf_bytes == 0` or a positive multiple of `dma_bus_width // 8` | `ValueError` |
| `pw_chunk_bytes` positive multiple of DMA bytes | `ValueError` |
| `onchip_arena_bytes == 0` or a multiple of `max(dma_bytes, 64)`, and `≤ 0xFFFF KiB` | `ValueError` |
| `phys_addr_width ∈ [32..64]` | `ValueError` |
| `vram_bytes ≥ 0`; `dma_phys_offset ∈ [0..2^64-1]` | `ValueError` |
| `cmdq_fifo_depth` a power of two in `[2..128]` | `ValueError` |
| `max_ring_order ∈ [5..31]` | `ValueError` |
| `w4_dsp_lanes == "auto"` or `∈ [0..lanes_n]` | `ValueError` |
| `small_ram_style ∈ {auto, block, distributed}` | `ValueError` |
| `norm_max_row_bytes ∈ [256..16384]` **and** a multiple of DMA bytes | `ValueError` |
| `resize_max_pixel_bytes ∈ [256..4096]` **and** a multiple of DMA bytes | `ValueError` |

> The v6 **package ABI** stores geometry as `uint32` fields in the 40-byte `lp_hw_geometry_t`
> inside `lp_pkg_v6_header_t` (with an FNV-1a64 `hash`); there is no legacy packed tile/simd header
> encoding. The loader validates every geometry field against device capabilities and
> rejects mismatches with `LITENPU_ERR_HW_CAPS_MISMATCH`. `HardwareConfig.validate()` itself does
> not enforce the hardware `CAPS1` 8-bit field / `LITENPU_MAX_TILE_DIM` (64) practical ceiling.

`TileEngine` adds four more geometry checks at construction (`core/engine.py:88`):
`dma_bus_width % (simd_k * 8) == 0`, `tile_k % dma_bytes == 0`, `tile_n % dma_bytes == 0`, and the
weight-step width `lanes_n * simd_k * 8` must be an integer multiple of (or divide) `dma_bus_width`.

Practical defaults that satisfy all of the above: `tile_m=16, tile_n=16, tile_k=16, simd_k=8,
lanes_n=8, dma_bus_width=128`. With `--dma-bus-width 256` prefer `tile_n`/`tile_k` multiples of `32`
(the RK-XCKU5P reference targets use `16/32/32`).

---

## 5. CSR programming model

### 5.1 Bank layout

One `LiteNPUCore` contributes exactly two 32-bit CSR banks:

| Bank | CSR prefix | Offsets | Contents |
|---|---|---|---|
| `engine` | `<name>_engine_*` | `0x00 .. 0xB4` | Capabilities, single-tile config, telemetry, `BASE_REG[0..7]`, watchdog, W1C IRQ, topology |
| `cmdq` | `<name>_cmdq_*` | `0xB8 .. 0xD8` | `CommandRing v2` ring base/order, `wptr` doorbell, `rptr`, fence sequence, error index |

The engine bank is declared once in `core/csr_defs.py:62` (`attach_engine_csrs`) and used by both the
synchronous `TileEngine` and the asynchronous `_EngineCDCBridge`, so names, resets and offsets are
identical in both cases (`core/csr_defs.py:204` attaches the queue ports).

### 5.2 Engine bank (`0x00 .. 0xB4`)

| Offset | Register | R/W | Content |
|---:|---|---|---|
| `0x00` | `caps0` | ro | `[31:24]` abi, `[23:16]` `simd_k`, `[15:8]` `lanes_n`, `[7:0]` DMA bytes |
| `0x04` | `caps1` | ro | `[31:24]` `tile_m`, `[23:16]` `tile_n`, `[15:8]` `tile_k`, `[7:0]` `num_engines` |
| `0x08` | `dtype_mask` | ro | bit `d` = `DType d` supported |
| `0x0C` | `ctrl` | rw | `[0]` `start` (pulse), `[1]` `soft_reset` (pulse) |
| `0x10` | `status` | ro | `[0]` `busy`, `[1]` `done`, `[2]` `dma_err`, `[3]` `cfg_err`, `[4]` `dma_timeout` |
| `0x14` | `flags` | rw | tile flags, see below |
| `0x18` | `in_base` | rw | Primary input byte base (or `AddrSpaceID`-relative offset) |
| `0x1C` | `weight_base` | rw | Packed weight tile base |
| `0x20` | `epi_base` | rw | Channel epilogue table (`12 * TN` bytes) base |
| `0x24` | `out_base` | rw | Output base |
| `0x28` | `in_row_stride` | rw | Input row byte stride |
| `0x2C` | `out_row_stride` | rw | Output row byte stride |
| `0x30` | `k_len` | rw | Reduction depth `K`, or `row_bytes` / `pixel_bytes` for pointwise/DMA ops |
| `0x34` | `quant_cfg` | rw | requant/clamp/residency flags, see below |
| `0x38` | `perf_cycles` | ro | NPU cycles of the last execution (whole ring batch if the ring ran, else the last single tile) |
| `0x3C` | `perf_stall_cycles` | ro | DMA stall cycles for the last execution |
| `0x40` | `feature_mask` | ro | Synthesized `HWFeature` mask |
| `0x44` | `in2_base` | rw | Secondary input base (`ADD`/`MUL`, `BMM`, spatial `c_blocks`) |
| `0x48` | `in2_stride` | rw | Secondary input row stride, or 256B `lut_base` for GEMM/`SPATIAL2D`/`LUT_ACT` |
| `0x4C` | `spatial_cfg` | rw | `[31:16]` `in_h`, `[15:0]` `in_w` or streaming `num_rows` |
| `0x50` | `window_cfg` | rw | `[31:28]` kh, `[27:24]` kw, `[23:20]` sh, `[19:16]` sw, `[15:12]` dh, `[11:8]` dw, `[7:0]` aux mode |
| `0x54` | `pad_zp_cfg` | rw | `[31:24]` pad_t, `[23:16]` pad_l, `[15:8]` in2_zp, `[7:0]` in_zp |
| `0x58` | `tile_coord` | rw | `[31:16]` `out_w`, `[15:0]` `oh_start` |
| `0x5C` | `addr_space_cfg` | rw | single-tile `w15` word: `[2:0]` in, `[5:3]` w, `[8:6]` epi, `[11:9]` out, `[14:12]` in2, `[17:15]` lut |
| `0x60`+`8k` / `0x64`+`8k` | `base_reg{k}_lo` / `_hi` | rw | 64-bit physical base for `AddrSpaceID k`, `k = 0..7` |
| `0xA0` | `dma_timeout_cycles` | rw | Watchdog threshold in NPU cycles (`0` = disabled; reset `0x00100000`) |
| `0xA4` | `irq_status` | rw (W1C) | `[0]` `fence_done`, `[1]` `err_halt` |
| `0xA8` | `irq_enable` | rw | `[0]` enable `fence_done`, `[1]` enable `err_halt` |
| `0xAC` | `topology_info` | ro | `[0]` device-local, `[7:1]` `phys_addr_bits`, `[15:8]` `cmdq_fifo_depth`, `[20:16]` `max_ring_order`, `[31:21]` `onchip_kb` |
| `0xB0`/`0xB4` | `vram_bytes_lo` / `_hi` | ro | 64-bit physical memory capacity |

`flags` (`0x14`) bitfields:

| Bits | Field | Meaning |
|---:|---|---|
| `0` | `accum_init` | Overwrite accumulator on the first K step (reset `1`) |
| `1` | `accum_out` | Run epilogue and write the output tile (reset `1`) |
| `2` | `per_channel` | Index epilogue record `n` instead of broadcasting record `0` (reset `1`) |
| `7:3` | `op_mode` | `HWOpMode`: 0 GEMM, 1 DW_CONV, 2 MAXPOOL, 3 AVGPOOL, 4 ADD, 5 MUL, 6 LUT_ACT, 7 DMA_2D_OP, 8 TRANSPOSE_2D, 9 BMM_DYN, 10 LAYERNORM, 11 RMSNORM, 12 ROW_SOFTMAX |
| `11:8` | `in_dtype` | Input 1 `DType` code |
| `15:12` | `w_dtype` | Weight / input 2 `DType` code |
| `23:16` | `m_valid` | Active rows `[1..tile_m]`; `0` = full tile |
| `27:24` | `out_dtype` | Output `DType` code |
| `28` | `fused_lut` | Pass epilogue bytes through the 256B LUT |
| `29` | `asym_w_zp` | Apply `- w_zp * row_sum_x` compensation |
| `30` | `modifier_flag` | `BROADCAST_IN2`, `TRANSPOSE_B`, or `GROUP_QUANT` |
| `31` | `spatial_im2col` | On-the-fly spatial sliding window |

`quant_cfg` (`0x34`) bitfields: `[7:0]` `out_zp`, `[15:8]` `clamp_min` (reset `0x80`), `[23:16]`
`clamp_max` (reset `0x7F`), `[24]` `reuse_epi`, `[25]` `sp_cache_reset`, `[26]` `tile_blocked_in`,
`[27]` `reuse_lut`, `[28..31]` 5th bits of `sw`/`sh`/`kw`/`kh`.

### 5.3 Command queue bank (`0xB8 .. 0xD8`)

| Offset | Register | R/W | Content |
|---:|---|---|---|
| `0xB8` | `ctrl` | rw | `[0]` `abort` (pulse): drain in-flight DMA, reset `wptr`/`rptr`/`completed_seq`/errors |
| `0xBC` | `status` | ro | `[0]` `busy`, `[1]` `idle`, `[2]` `err`, `[3]` `dma_err`, `[4]` `cfg_err`, `[5]` `dma_timeout`, `[15:8]` `fifo_depth`, `[31:16]` `onchip_kb` |
| `0xC0`/`0xC4` | `ring_base_lo` / `_hi` | rw | 64B-aligned physical base of the descriptor ring |
| `0xC8` | `ring_order` | rw | `log2(descriptors)`, valid `[5..16]`, reset `10` (`1024` × 64B = 64 KiB) |
| `0xCC` | `wptr` | rw | Monotonic producer pointer; **writing it is the doorbell** |
| `0xD0` | `rptr` | ro | Monotonic consumer/retire pointer |
| `0xD4` | `completed_seq` | ro | Count of completed `IRQ_FENCE` descriptors |
| `0xD8` | `err_idx` | ro | Faulting `rptr`; slot = `err_idx & ((1 << ring_order) - 1)` |

`wptr` is a device-readback register: reads return the last value written by the CPU (or `0` after an
abort/soft reset), while `rptr`/`completed_seq` are hardware status. A ring is "caught up" when
`wptr == rptr` and `status.idle == 1`; more than `2^ring_order` outstanding descriptors raises
`cfg_err` and halts.

### 5.4 Single-tile flow (`ctrl.start`)

Used by the `LITENPU_SUBMIT_FLAG_SINGLE_TILE` debug dispatch path (`driver/common/litenpu_scheduler.c`)
for one descriptor at a time and by debug tooling. Program every config register first, then pulse
`start`; the engine latches the whole configuration atomically at tile start.

```python
# One tile, one engine. `eng` is a little accessor over the <name>_engine_* bank.
eng.write_flags(        op_mode=HWOpMode.GEMM, in_dtype=DType.INT8, w_dtype=DType.INT8,
                        out_dtype=DType.INT8, m_valid=m_valid)
eng.write_quant(        out_zp=out_zp, clamp_min=clamp_min, clamp_max=clamp_max)
eng.write_addr(         in_base=in_off, weight_base=w_off, epi_base=epi_off,
                        out_base=out_off, in_row_stride=in_stride, out_row_stride=out_stride)
eng.write(word_off=0x30, k_len=k_len)
eng.write(word_off=0x5C, addr_space_cfg)      # AddrSpaceID nibbles; 0 = raw BASE_REG[0]
eng.write(word_off=0x0C, 1 << 0)              # ctrl.start

while True:
    st = eng.read(word_off=0x10)               # status
    if st & (1 << 3): raise ConfigError(st)    # cfg_err
    if st & (1 << 4): raise TimeoutError(st)   # dma_timeout
    if st & (1 << 2): raise DmaError(st)       # dma_err
    if st & (1 << 1): break                    # done (writes already drained)
cyc, stall = eng.read(0x38), eng.read(0x3C)
```

Notes:
- `ctrl.start` is a pulse; a second `start` while `busy` is ignored, so poll `done` before reprogramming.
- `done` is asserted only after the write path has drained, so a following CPU read needs only cache
  maintenance (`sync_for_cpu`), not a separate fence.
- `perf_cycles`/`perf_stall_cycles` are per-execution and reset at `start`/`soft_reset`.
- In `CommandRing v2` mode they report the current/most recent ring activation's
  `batch_cycles`/`batch_stall_cycles`: they restart from 0 on every `IDLE -> ACTIVE`
  activation (and clear on `cmdq.ctrl.abort`/`soft_reset`), so software must accumulate
  across activations. The Linux kernel driver samples around doorbell/reset writes and
  wait/poll boundaries to maintain cumulative per-core totals across deferred batches.

### 5.5 `CommandRing v2` flow

Hardware prefetches 64B descriptors (`HWTileDesc`, `common.py:1879`: `16 × uint32`) from a circular ring
and dispatches them back-to-back with a two-cycle inter-tile gap — including while earlier tiles are
still executing. Descriptor word 15 carries `addr_space_cfg`, including the 4-bit opcode
(`DescOpcode`, `common.py:405`):

| Opcode | Name | Behaviour |
|---:|---|---|
| `0x0` | `TILE` | Execute a standard operator descriptor |
| `0x1` | `OP_SET_BASE` | `BASE_REG[w15[27:25]] = {w2, w1}` in one cycle + cache invalidate; `cfg_err` for space `7` |
| `0x2` | `OP_NOP_FENCE` | No-op barrier: advance `rptr`, honour `IRQ_FENCE` |
| `0x3..0xF` | — | Halt with `cfg_err` |

`w15[24]` (`IRQ_FENCE`) makes completion of that descriptor increment `completed_seq` and set
`irq_status.fence_done`, but only after `wr_done` (writes drained, across `cd_npu → cd_sys` when
asynchronous).

```python
# Pseudocode over the cmdq bank; `tile_desc(...)` stands for a fully populated HWTileDesc.
ring = alloc_aligned(64 * (1 << ring_order), align=64)   # 64B-aligned, DMA-visible
descs = [
    HWTileDesc.make_set_base(AddrSpaceID.WEIGHTS, weights_pa),
    HWTileDesc.make_set_base(AddrSpaceID.INPUT,   input_pa),
    tile_desc(..., irq_fence=0),
    tile_desc(..., irq_fence=0),
    HWTileDesc.make_nop_fence(irq_fence=1),              # fence at the end of the batch
]
write_ring(ring, descs)
sync_for_device(ring, len(descs) * 64)                   # flush D$ (+ L2) before the doorbell

cmdq.write(0xC0, ring_pa & 0xFFFFFFFF)                    # ring_base_lo
cmdq.write(0xC4, ring_pa >> 32)                           # ring_base_hi
cmdq.write(0xC8, ring_order)                              # 5..16
cmdq.write(0xCC, len(descs))                              # wptr doorbell (monotonic)

while cmdq.read(0xD4) < target_fence_seq:                 # completed_seq
    if cmdq.read(0xBC) & (1 << 2):
        raise RingHalt(cmdq.read(0xD8))                   # err + err_idx
```

Operational rules:
- Advance `wptr` monotonically; never rewrite it backwards. `rptr` is hardware-owned.
- Keep `wptr - rptr ≤ 2^ring_order`, otherwise the ring halts with `cfg_err`.
- Prefer one fence descriptor per batch over per-tile fences: each fence waits for write drain and
  therefore serialises.
- `cmdq.ctrl.abort` is the recovery path: it drains in-flight DMA reads, zeroes the pointers and clears
  latched errors; `engine.ctrl.soft_reset` does the same plus engine counters/caches.

### 5.6 Interrupts (W1C)

`core.irq = (irq_status & irq_enable) != 0` — a level, so it works with `LitePCIeMSI`, the VexRiscv CSR
IRQ controller and Linux `generic-uio`. `irq_status` is write-1-to-clear, and hardware set wins over a
simultaneous software clear, so no event is lost (`build_w1c_irq_logic`, `core/csr_defs.py:276`).

- Clear by writing the observed bit back: `write(0xA4, 1 << 0)` for fence, `1 << 1` for error halt.
- On error, read `status`/`cmdq.status`, then `err_idx`, then clear.
- The registers exist in every build; `with_irq=True` only connects the signal to `soc.irq`. PCIe targets
  additionally insert `MSIPulseRearmAdapter` (`soc/pcie_bridge.py`) to convert the level into an MSI
  pulse and re-arm it.

### 5.7 `BASE_REG` and address spaces

The eight 64-bit `BASE_REG[0..7]` registers map logical `AddrSpaceID`s (`common.py:393`) to physical
bases, so descriptors carry 32-bit offsets instead of 48-bit addresses:

| ID | Space | Typical use |
|---:|---|---|
| `0` | `RAW` | Raw physical offsets; resets to `0` (backwards-compatible) |
| `1` | `WEIGHTS` | Resident weights and parameter tables |
| `2` | `ARENA` | Dynamic activation scratch arena |
| `3` | `INPUT` | Primary input buffer |
| `4` | `OUTPUT` | Primary output buffer |
| `5` | `AUX_KV` | Persistent auxiliary / KV state |
| `6` | `LUT` | Lookup tables / auxiliary parameters |
| `7` | `ONCHIP` | On-chip Block RAM scratchpad (bypasses DRAM) |

Spaces are selected per operand in `addr_space_cfg` (CSR `0x5C` for single-tile, `w15` for ring
descriptors). `OP_SET_BASE` descriptors can update spaces `0..6` inline; space `7` is rejected with
`cfg_err` because the on-chip arena has no physical base.

### 5.8 On-chip arena

`--onchip-arena-kb N` (or `onchip_arena_kb=`) instantiates a synchronous Block-RAM
`OnChipArenaScratchpad` next to `TensorDMA`:

- `N = 0` synthesizes no BRAM; any descriptor targeting space `7` then fails with `dma_err`.
- Size is reported in `cmdq.status[31:16]` (`onchip_kb`) and `topology_info[31:21]`.
- The compiler packs the highest-traffic pure-HW tensors into the arena while capacity allows
  (`compiler/passes/arena_plan.py` static arena planner), marking them `AddrSpaceID.ONCHIP`;
  everything else stays in DRAM. Pure-HW `TILE_BLOCKED` roots are also ONCHIP-eligible: their
  v6 descriptor uses the `ONCHIP` storage-layout kind while tile-blocked physical semantics stay
  encoded in `OpRecord.layer_flags`, spans, and offsets (the loader-rejected `TILED_BLOCKED`
  layout kind is never emitted). Pure all-ONCHIP and all-DDR graphs keep the canonical 6-slot
  plan (slot 4 exclusively ONCHIP or exclusively DDR) and the plan header
  `total_arena_bytes` reports lowered DDR arena bytes separately from the ONCHIP slot 4 size.
  When a graph mixes eligible pure-HW roots with non-pure / CPU-fallback / capacity-excluded roots
  (or host IM2COL scratch), `compiler/layout_normalize.py` emits a 7-slot mixed plan: slot 4
  (`ARENA`) carries the single exclusive ONCHIP slot and slot 6 (`BUFFER_SLOT_ARENA_DDR`,
  owner `ARENA`, same logical space 2) carries the single DDR arena sibling. No slot mixes ONCHIP
  and non-ONCHIP layouts and at most one slot is ONCHIP; final-plan validation rejects mixed-slot
  or multiple-ONCHIP layouts deterministically (`test/test_mixed_onchip_slot_fallback.py`).
- A package whose v6 header `hw_geometry.onchip_arena_bytes` does not match the synthesized arena
  is rejected with `LITENPU_ERR_HW_CAPS_MISMATCH`; admission also rejects a plan whose
  `total_onchip_bytes` exceeds synthesized capacity with `LITENPU_ERR_ARENA_TOO_SMALL`.
- On the software side the arena is a distinct pointer tag (`LITENPU_ONCHIP_VIRT_BASE` in
  `software/include/litenpu_hal.h`, retained production ABI/HAL header), translated to
  `(space_id = 7, 32-bit offset)` in `w15`. No DMA address word ever carries an "on-chip" address bit.
- Phase 5 runtime ONCHIP handling maps the single all-ONCHIP slot to `SPACE_ONCHIP (7)` and
  allocates it per core through the cumulative ONCHIP bump arena with per-context affinity,
  space-7 binding/pinning (no `BASE_REG`/`OP_SET_BASE`), and core-reset/workspace-destroy reclaim.
  In mixed 7-slot plans slot 4 maps to space 7 (ONCHIP BO) while slot 6 maps to host-accessible
  DDR `ARENA` (space 2 BO), so each slot still has exactly one binding space. This is the runtime
  B-06 single-slot-space invariant: mixed ONCHIP+DDR spans in one slot, multiple ONCHIP slots,
  multiple non-ONCHIP arena slots, and model-owned ONCHIP slots are rejected deterministically at
  model load (`LITENPU_ERR_UNSUPPORTED_OP`); slots accessed by non-`COMPUTE_HW` CPU/layout steps
  are demoted to canonical host-accessible DDR space (pure in-place `FLATTEN_RESHAPE` alias steps
  are no-ops and do not demote); hole reuse is high-water only (non-LIFO). The demo
  `mlp_gemm_chain` binds its ONCHIP intermediate BO to space 7 (`LITENPU_SPACE_ONCHIP`) and checks
  every `litenpu_binding_set_bo` result. Kernel ONCHIP space-7 binding/UAPI is not implemented by
  Phase 7 and remains unclaimed. See
  [`api_software.md`](api_software.md#811-bare-metal-static-capacity-formula-and-worst-case-worksheet-phase-5).

---

## 6. Build artifacts contract

`add_litenpu()` writes SoC constants, LiteX writes them into `<soc-dir>/csr.csv`, and
`deploy/build_hw.py` copies them into `hw_manifest.json`. Downstream code reads those files only.

### 6.1 `csr.csv` constants

| Constant (lowercase in `csr.csv`) | Source | Meaning |
|---|---|---|
| `<name>_dma_axi` / `_dma_native` / `_dma_wishbone` | `integration.py:1276` | Selected backend marker (value `None`) |
| `<name>_hw_abi_version` | `cfg.abi_version` | HW ABI (`3`) |
| `<name>_tile_m` / `_tile_n` / `_tile_k` | `cfg` | Tile geometry |
| `<name>_simd_k` / `_lanes_n` | `cfg` | Array shape |
| `<name>_dma_bus_width` | `cfg` | DMA width in bits |
| `<name>_num_engines` | `cfg` | Engines per config |
| `<name>_dtype_mask` / `_feature_mask` | `cfg` | Capability masks |
| `<name>_features_expr` | `cfg.features_expr` | Canonical expression (`"VIT"`, `"POINTWISE+SPATIAL2D+LOWBIT"`) |
| `<name>_cmdq_depth` / `_max_ring_order` | engine / config | Prefetch depth, max ring order |
| `<name>_sp_linebuf_bytes` / `_pw_chunk_bytes` | `cfg` | Sub-engine buffer budgets |
| `<name>_norm_max_row_bytes` / `_resize_max_pixel_bytes` | `cfg` | Norm / resize buffers |
| `<name>_onchip_arena_bytes` / `_onchip_arena_kb` | `cfg` | On-chip arena size |
| `<name>_phys_addr_bits` | `cfg.phys_addr_width` | DMA address width |
| `<name>_mem_is_device_local` | `cfg` | `0`/`1` |
| `<name>_vram_bytes_lo` / `_hi` | `cfg` | Physical memory capacity |
| `<name>_dma_phys_offset_lo` / `_hi` | `cfg` | CPU→DMA offset |
| `<name>_clock_domain` / `_npu_clk_freq` | `add_litenpu()` | Engine domain and reported frequency |
| `litenpu_num_cores` | target | Number of instantiated cores (target-owned) |
| `litenpu_jtag_cable` | `add_litenpu_jtag_cable()` | `openFPGALoader` cable name |

### 6.2 `hw_manifest.json`

Written by `deploy/build_hw.py` (and emitted identically by `deploy/bundle.py`). Top level:
`version`, `output_dir`, `soc_dir`, `platform_name`, `device`, `sys_clk_freq`, `npu_clk_freq`,
`clock_domain`, `dma_mode`, `main_ram_base`, `main_ram_size`, `jtag_cable`, plus:

- `hw_config`: the 23 `HardwareConfig` dataclass fields in dataclass order, emitted by
  `serialize_hw_config_manifest()` from the unique `HW_CONFIG_MANIFEST_KEYS` mapping: `abi_version`,
  `tile_m`, `tile_n`, `tile_k`, `simd_k`, `lanes_n`, `dma_bus_width`, `num_engines`, `features`
  (canonical `features_expr` string, e.g. `"CNN"` / `"POINTWISE+SPATIAL2D+LOWBIT"`),
  `supported_dtypes` (ordered dtype-name list, e.g. `["INT8", "UINT8"]`), `sp_linebuf_bytes`,
  `pw_chunk_bytes`, `onchip_arena_bytes`, `phys_addr_width`, `mem_is_device_local`, `vram_bytes`,
  `dma_phys_offset`, `cmdq_fifo_depth`, `max_ring_order`, `w4_dsp_lanes` (`"auto"` or integer),
  `small_ram_style`, `norm_max_row_bytes`, `resize_max_pixel_bytes`. New manifests emit no legacy
  extra keys (`feature_mask`, `dtype_mask`, `onchip_arena_kb`, `vram_bytes_lo/hi`,
  `dma_phys_offset_lo/hi`).
- `files`: `csr_csv`, `bitstream`, `spi_bitstream`, `bios_bin`, `boot_rom_bin` (production PCIe boot
  ROM when built/present under `software/pcie_boot_rom/`).

`load_hw_config_from_dir()` is driven by the same `HW_CONFIG_MANIFEST_KEYS` mapping. Missing fields
fall back to `csr.csv` constants then `HardwareConfig` defaults; legacy manifest keys (`feature_mask`,
`dtype_mask`, `onchip_arena_kb`, `vram_bytes_lo/hi`, `dma_phys_offset_lo/hi`) and legacy `csr.csv`
constants keep their prior precedence (e.g. `feature_mask` ahead of `features` when both exist);
unknown `hw_config` keys are ignored; malformed values raise via the explicit field converters /
`HardwareConfig.__post_init__` / `validate()` instead of silently selecting a wrong default. Flat
manifests (`tile_m` at top level) remain accepted. `bench/run_hw_test.py` capability preflight derives
expected feature/dtype masks from the canonical `features`/`supported_dtypes` keys or legacy
`feature_mask`/`dtype_mask` keys.

### 6.3 Consumers

| Consumer | Reads | Entry point |
|---|---|---|
| Compiler | `csr.csv` / `hw_manifest.json` | `compiler/cli.py --hw-dir <dir>` → `load_hw_config_from_dir()` |
| Bare-metal demo / firmware | generated `csr.h` / `soc.h` (`LITENPU_*` macros) | `demo/baremetal/` (`driver/` public API over `baremetal://`) |
| Board hardware builder | target `--output-dir`, then `csr.csv` + `build_info.json` | `deploy/build_hw.py --target`/`--soc-dir` |
| Bundle generator | `hw_manifest.json` + package | `deploy/bundle.py` |
| Bench / transport | `hw_manifest.json`, `csr.csv` constants (`jtag_cable`, `xadc_hwmon_*`) | `bench/run_hw_test.py`, `deploy/transport.py` |
| Kernel driver | BAR0 map + `csr.csv` offsets | `driver/kernel/bus/npu_pci.c` |
| Production PCIe boot ROM | generated CSR/memory headers | `software/pcie_boot_rom/` (archived as `pcie_boot_rom.bin`) |

> **Clean-build note (Phase 3B/Phase 4; retained in current P9.S3 working tree):** bitstreams and
> `.pkg.bin` packages built before Phase 3B are not compatible with this tree; rebuild them from the
> current source. In the current tree packages are v6-only: v4/v5/unknown ABI versions reject before payload parsing with
> `LITENPU_ERR_BAD_ABI` (no legacy v5 header/reader acceptance). Retained production
> `software/` assets are `software/include/litenpu_abi.h`, `software/include/litenpu_hal.h`, and
> `software/pcie_boot_rom/`; the `litenpu.software` package exposes only `get_include_dir()` and
> `get_boot_rom_dir()`. Device URIs are canonical: `npu://` (Linux), `baremetal://` (bare-metal),
> and test-only opt-in `mock://`.

> **Hard rule:** `compiler/`, `core/`, `frontend/`, `soc/`, `software/`, `driver/`, `demo/`, `deploy/`,
> `bench/` and `test/` never import a `targets/` module. Targets may import each other and
> `litenpu.soc`. `test/test_soc_u7.py` statically enforces this for `import`,
> `from … import`, `importlib.import_module` and `spec_from_file_location`.

```sh
source env.sh          # Python env, toolchain paths, optional .env.local
# Vivado is either on PATH already or exported via LITEX_ENV_VIVADO:
#   . "${LITEX_ENV_VIVADO}/settings64.sh"

# 1) Bitstream + BIOS (+ optional production boot ROM) + hw_manifest.json
python3 deploy/build_hw.py --target "${TARGET:-targets/xc7k70t_litenpu_baremetal.py}" \
  --features CNN --output-dir build/hw_bundle

# 2) Compile a model for exactly that bitstream
python3 compiler/cli.py --model build/model_int8_qdq.onnx \
  --hw-dir build/hw_bundle --output build/model.pkg.bin

# 3) Package bitstream + metadata + model into a production deployment bundle
python3 deploy/bundle.py --hw-dir build/hw_bundle \
  --model build/model.pkg.bin --output-dir build/deploy_bundle
```

---

## 7. Bus paths, multi-core and asynchronous `cd_npu`

### 7.1 Choosing a DMA path

| Path | When | Wiring the target still owns |
|---|---|---|
| **LiteDRAM NativePort** (`native`) | Any SoC with `soc.sdram`; the recommended production path (128-bit @ 100 MHz ≈ 1.35 GiB/s measured on the reference XC7K70T build) | Nothing for DMA — ports are requested internally. Cache policy: NativePort bypasses the CPU D-Cache and the Wishbone L2; flush at graph boundaries |
| **AXI4** (`axi`) | Zynq PS DDR, PL DDR via MIG, or any AXI interconnect | `core.m_axi` → pads/interconnect, address width, cache/`AxPROT` policy, coherency (`mem_is_device_local`), `vram_bytes` |
| **Wishbone** (`wishbone`) | Small demos, no DRAM controller | Nothing for DMA (two masters added); expect tens of MiB/s and a clamped `simd_k` |
| **PCIe** | Host-controlled card: `native` DMA inside the device plus `VRAMDMABridge` for host↔device copies | `LitePCIe` endpoint, MSI mapping (`MSIPulseRearmAdapter`), BAR0 CSR map (`litenpu_pcie_csr_map()`), host-side cache/IOMMU policy |

Never route tensor traffic only through the 32-bit CSR/Wishbone fabric: the CSR slave is a control path
(single-beat writes), not a bulk data path.

### 7.2 Multi-core

`add_litenpu()` has no core-count argument; a target instantiates N cores and publishes the count:

```python
self.litenpu_cores = []
for idx in range(num_cores):                       # 1..8 in the reference targets
    core_name = "litenpu" if idx == 0 else f"litenpu{idx}"
    core = add_litenpu(self, name=core_name, mode=litenpu_mode, features=features, ...)
    self.litenpu_cores.append(core)
self.litenpu = self.litenpu_cores[0]
self.add_constant("LITENPU_NUM_CORES", num_cores)
```

- Each core is fully independent: its own CSR banks, ring, DMA ports and interrupt.
- Register the CSR banks so offsets stay predictable. PCIe targets use
  `litenpu_pcie_csr_map(board_gpio=...)` (`soc/board.py:114`), which pins core 0 at slot 4
  (`0x2000`) and cores 1..7 from slot 16 (`0x8000`) with a `0x800` stride.
- AXI targets export one `m_axi_dmaN` port and one IRQ per core.
- Area and memory bandwidth scale with core count; a shared DRAM path becomes the limit quickly.

### 7.3 Asynchronous engine clock (`cd_npu`)

Pass `clock_domain="npu"` (or any name) plus `npu_clk_freq=...` and let `add_litenpu()` build the
bridge:

- The engine + DMA are renamed into that domain; `LiteNPUCore.engine` becomes `_EngineCDCBridge`
  (`integration.py:151`) with a byte-identical CSR map at `0x00..0xD8`.
- `wptr`, ring base/order, `BASE_REG`, timeout and tile config are forwarded tear-free in one
  handshake (hold registers + toggle synchroniser) and may be updated **while** descriptors execute.
- `rptr`, `completed_seq`, `err_idx`, queue status and telemetry come back the same way, with
  `fence_done`/`err_halt` pulsed on the exact `cd_sys` edge that updates the status counters.
- `soft_reset`/`abort` wait for in-flight NativePort reads (and write-FIFO drain) before releasing
  `busy`, so you cannot observe a half-drained ring.
- The target must generate the clock and a CDC-safe reset, and add false-path constraints between
  `cd_sys` and `cd_npu` (see the `_CRG` in the reference targets). Wishbone mode is rejected for
  asynchronous operation; AXI and NativePort are accepted.

---

## 8. Reference resource / throughput

**Reference example results only** — one full-SoC XC7K70T build at 100 MHz with a 16×16×16 tile,
`SIMD_K=8`, `LANES_N=8`, external DDR. Counts include CPU, DDR controller/PHY and other SoC logic, and
are percentages of that device's 41,000 LUTs / 240 DSP48E1s. They show the cost of adding feature
coverage to one complete system; they are not reusable per-block costs and will differ on another
board, tile geometry, FPGA family or tool version.

| Preset (`--features`) | Mask | Slice LUTs | DSP48E1 | FFs | BRAM36 / 18 | Peak array rate @100 MHz |
|---|---:|---:|---:|---:|---:|---:|
| `CORE_BASE` | `0x00` | 13,325 (32.5%) | 116 (48.3%) | 7,143 | 11 / 8 | 12.8 GOPS INT8 |
| `CNN` (default) | `0x03` | 22,901 (55.9%) | 157 (65.4%) | 10,650 | 11 / 8 | 12.8 GOPS INT8 |
| `SEQ_TF` | `0x05` | 25,577 (62.4%) | 171 (71.3%) | 11,140 | 15 / 9 | 12.8 GOPS INT8 |
| `VIT` | `0x07` | 29,250 (71.3%) | 189 (78.8%) | 12,801 | 15 / 9 | 12.8 GOPS INT8 |
| `CNN+LOWBIT` | `0x0B` | 29,498 (72.0%) | 195 (81.3%) | 13,002 | 11 / 8 | up to 25.6 GOPS W4A8 |
| `FULL` | `0x0F` | 35,054 (85.5%) | 227 (94.6%) | 14,598 | 15 / 9 | up to 25.6 GOPS W4A8 |

Throughput convention: one MAC = two integer operations. The reference array (`SIMD_K=8`,
`LANES_N=8`) does 64 MAC/cycle → **12.8 GOPS INT8 at 100 MHz**; the `LOWBIT` W4A8 path does
128 MAC/cycle → **25.6 GOPS** theoretical. These are compute-array peaks excluding dispatch, DMA
stalls, padding and CPU fallback. One separately timed `FULL` build on the reference board closed at
133.33 MHz with 206 DSP48E1 (≈34.13 GOPS W4A8 peak) — again a reference result, not a prediction.

Approximate `CORE_BASE` → preset deltas for the same builds are +9,576 LUTs / +41 DSPs (`CNN`),
+12,252 / +55 (`SEQ_TF`), +15,925 / +73 (`VIT`), +16,173 / +79 (`CNN+LOWBIT`) and +21,729 / +111
(`FULL`). Optional-engine costs are not strictly additive because they share the DMA, epilogue and
control fabric; treat these as configuration-specific differences, not reusable per-block costs. As
a first-order whole-SoC area ratio (array peak ÷ SoC LUTs/DSPs, not a measured efficiency), the
builds range from 0.44 to 0.96 GOPS/k LUT and 0.068 to 0.131 GOPS/DSP. The analytical throughput
model, tile-padding utilisation and measured end-to-end speedups are in
[`performance_estimation.md`](performance_estimation.md).

---

## 9. Pitfalls and constraints

1. **32-bit CSR is mandatory.** `add_litenpu()` raises if `soc.csr.data_width != 32`, because the
   `cmdq.wptr` doorbell and every config word must be written atomically; 8-bit subword writes could
   tear a pointer.
2. **Use dedicated DRAM ports for tensor DMA.** NativePort read + write ports are requested for you;
   do not additionally route tensors over the 32-bit CSR/Wishbone fabric (~tens of MiB/s).
3. **Cache maintenance happens at graph boundaries only.** Use `litenpu_bo_sync()` /
   `litenpu_bo_sync_range()` when ownership changes between CPU and device. The bare-metal backend
   (`bm_mem_sync64()` in `driver/backends/backend_baremetal.c`) computes the exact clipped range and
   performs D-cache clean/invalidate using true range APIs when `<system.h>` advertises
   `HAS_*_CPU_DCACHE_RANGE`, otherwise falling back to full `flush_cpu_dcache()`; optional L2
   maintenance runs only when `CONFIG_L2_SIZE > 0` (`flush_l2_cache_range()` when advertised, else
   `flush_l2_cache()`), followed by the memory fence; `NULL`/zero-size performs no cache call. The
   reference LiteX VexRiscv exposes no range D-cache APIs, so those builds use the full-flush
   fallback. Never flush inside a tile loop, and never assume the DMA is coherent with CPU caches.
   Reference targets build DLL/DDR SoCs with `l2_size=0` precisely to avoid flush cost.
4. **`m_axi` wiring is the target's job.** `add_litenpu(mode="axi")` creates or accepts the interface
   and stops there: pads/interconnect, `AxPROT`/cache policy, IOMMU or cache-coherent HP ports, and the
   `vram_bytes`/`mem_is_device_local` mapping are target decisions.
5. **`simd_k` is silently clamped** to `dma_bus_width // 8`. A 32-bit Wishbone bus gives `simd_k=4`, and
   weight packing depends on `simd_k`, so always compile against this target's `csr.csv`.
6. **Never edit generated files.** Change Python targets and re-elaborate; `csr.csv`, `soc.json`,
   `*.v`, `*.xdc`, `csr.h` are outputs.
7. **`--features` must match at compile time.** Compiling with `--features FULL` and programming a
   `CNN` bitstream produces a package rejected at load (`LITENPU_ERR_HW_CAPS_MISMATCH`), not a partial
   run.
8. **Keep tile dimensions small.** `CAPS1` carries 8-bit tile fields, and CPU fallback/software-HAL
   buffers are sized by `LITENPU_MAX_TILE_DIM` (64). Treat 64 as the practical ceiling.
9. **Respect ring discipline.** Monotonic `wptr`, `wptr - rptr ≤ 2^ring_order`, fences only at batch
   ends. Overflow or a bad `ring_order` halts with `cfg_err` and requires `abort`.
10. **Alignment.** Tensors, weights, epilogue tables and ring descriptors are 64B-aligned
    (`LITENPU_ALIGN_BYTES`); packages and arenas must be 64B-aligned or `litenpu_pkg_load` returns
    `LITENPU_ERR_ALIGNMENT`. The descriptor `operand.align` field is metadata-only (computed and
    reported by the generated evaluator, not enforced as a runtime constraint).
11. **On-chip arena is not an address bit.** Select space `7` via `addr_space_cfg`/`w15`; the C runtime
    tags such pointers with `LITENPU_ONCHIP_VIRT_BASE`. Space `7` is rejected in `OP_SET_BASE`.
12. **Interrupts are level + W1C.** Clear the bit you serviced; do not disable `irq_enable` as a
    substitute for clearing, or the next event is lost.
13. **Board contract helpers are not optional.** Call `add_litenpu_jtag_cable()` and, when a System
    Monitor exists, `add_litenpu_sysmon_constants()`; PCIe targets must also use
    `litenpu_pcie_csr_map()`. `test/test_targets_contract.py` elaborates every target and checks the
    resulting artifacts.
