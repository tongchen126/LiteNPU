# Software Stack Cleanup & Flattening Audit (Phases 1–10)

This document records the tracked outcome of the LiteNPU software-stack cleanup and flattening
program: the committed refactor phases P1–P9, the Phase 10 guard/test/dead-code/rule-dedup
cleanup (P10.S1), and the Phase 10 documentation closeout (P10.S2). It is the tracked
home for the P10.S1 dead-code deletion list and the rule/check deduplication audit table; raw
evidence logs live in the gitignored `build/` tree.

- **Status:** Phases P1–P9 are committed (hashes below). Phase 10 cleanup (P10.S1) and
  documentation closeout (P10.S2) are complete and staged for the final Phase 10 commit of this
  refactor series; final phase-exit verification (`V-STATIC-P10`/`V-SIM-P10`/`PERF-P10`) and the
  Phase 10 commit remain integrator-owned (see git history and phase reports) (no P10 commit
  hash or gate-pass claim is asserted here).
- **Scope:** software stack cleanup, C runtime flattening, validator/loader single-pass and
  ownership split, oracle independence and frozen C CPU fallback, runtime lifecycle and kernel
  delegation boundaries, compiler↔runtime contract de-mirroring and operator-metadata single
  source, entry-layer/config/boot-ROM cleanup, guard/test consolidation, dead-code/rule cleanup,
  and final closeout/verification.
- **Non-goals respected throughout:** no RTL edits (`core/**`, `soc/**`, `targets/**`,
  `frontend/**` unchanged); no v6 package/schema/descriptor/reloc/plan byte changes; no public
  `litenpu.h`/UAPI ABI changes; no CPU-fallback expansion; no operator recipe split
  (`compiler/ops/*`, OE2), generic versioned `OpRecord`/`ComputePayload` envelope or schema bump
  (OE1), L3/L4 hardware-primitive governance (OE3), dynamic plugins/hooks/callback tables,
  opaque runtime creation API, or mandatory heap allocation. See
  [`operator_support.md`](operator_support.md) §6.
- **Current tree counts:** 193 root `test/test_*.py` files; 42 `driver/common/*.c` modules;
  informational raw `stride|STRIDED|PAD64` grep matches 25/42 modules; profiling source-pattern
  audit 27 patterns across 9 files; 11 generated contract artifacts (`GENERATED_RELS=11`,
  adding `adapters/onnxruntime/_ep_context_gen.py` and adapter-local
  `adapters/onnxruntime/_ep_context_gen.h` from `spec/ep_context.json` in Stage 3A);
  `tools/architecture_baseline.json` 22 entries (21 `absolute_path` + 1
  `source_list_duplicate`); `python3 tools/check_layers.py` → `PASS: findings=98 baselined=98
  non_baselined=0`.

---

## 1. Refactor Phase Summary (P1–P9 committed; P10 final)

Prior clean-build commits `899b0ec`/`126679b`/`1b68961`/`1cbdef5`/`3696a2a` (Phase
0/1/2/3A/3B) remain the base of the tree.

| Phase | Commit | Title | Primary delivered scope |
|---|---|---|---|
| P1 | `4dcd0dc` | `P1: baseline guardrails and low-risk cleanup` | Reproducible P0 baseline; legacy R1 layout-normalize aliases and `__setattr__` shim removed; dead bench helpers/exports removed; ORT include/flag fragment shared; packaging/test/check_layers allowlist fixes. |
| P2 | `141e6cf` | `P2: merge validator diagnostics and load-time validation` | Single-pass validator with optional `lp_load_diag_t` diagnostics; `litenpu_plan_loader_diag.c` and duplicate loader checks removed; LCP2/OpRecord/V6IoRecord/GEMM params validated at load time; decoder reduced to pure unpacker; error order/diagnostics preserved. |
| P3 | `3671062` | `P3: isolate oracle math and freeze CPU fallback` | Clean-room oracle split into independent `compiler/emulator.py` + private `compiler/emulator_math.py`; oracle independence guard; four-file C CPU fallback frozen with `CPU_FALLBACK_FREEZE_RULES`; unused `litenpu_weight_pack.c` removed. |
| P4 | `45b2a1b` | `P4: fix runtime lifecycle ownership` | Explicit ONCHIP owner/epoch/free-list/reset lifecycle; recoverable workspace stale lifecycle; sync-cache ownership sidecar and single scratch layout helper. |
| P5 | `6fea21c` | `P5: flatten session onto shared context core` | Five-owner execution core (`exec_core`/`exec_io`/`exec_shape_cache`/`exec_async`/`exec_error`) behind the fixed header matrix; thin Session/Context shells; single per-core error/diag owner; P5 ownership guards and `ownership_metrics.py`. |
| P6 | `81be8df` | `P6: flatten runner runtime executor glue` | Runner split into `litenpu_runner.c` + `_io`/`_templates`/`_kg`/`_async`/`_rows`; caller-allocated runtime types kept complete in `litenpu_runtime.h` with narrow accessor/mutator contract and migrated probes; scratch/batch layout and call-chain/hop convergence; forwarding-wrapper guard. |
| P7 | `2e5d7ab` | `P7: unify kernel delegation and reloc binding` | Shared freestanding `litenpu_reloc_binding.c/.h` authority; kernel uses narrow scheduler lifecycle APIs instead of userspace scheduler internals; single runner graph-handle owner and scheduler batch/fence delegation; UAPI/v6 bytes unchanged. |
| P8 | `b785924` | `P8: deduplicate compiler-runtime contracts` | Pure `compiler/desc_layout.py`; generated op/wire constants with `enums.op_type`/alias; five-file validator + declaration-only owner header + validator ownership guard; `spec/ops.json` + 9 generated artifacts, `compiler/operators.py`, operator-registry parity and zero-baseline manual-mirror guard. |
| P9 | `c5d2920` | `P9: clean entry layer config and boot contracts` | Shared header-only `adapters/common/litenpu_adapter_io.h`; non-test `model_builders.py`/`mnist_demo.py`/`mnist_dataset.py` with test/bench re-export shims (root MNIST modules later consolidated into `bench/fixtures/mnist/{train_export,dataset}.py`); public `derive_dtypes_for_features`; canonical 23-field `HW_CONFIG_MANIFEST_KEYS`/`serialize_hw_config_manifest()` and mapping-driven loader; boot ROM reuses HAL `litenpu_requantize_scalar` with CSR/ABI/requant/boot-magic/BAR parity tests; 24→22 baseline exceptions. |
| P10 | staged for final Phase 10 commit (integrator-owned) | `P10: test guard cleanup and final verification` | P10.S1 guard/test/dead-code/rule-dedup cleanup (below); P10.S2 tracked documentation/index closeout. Full-stack verification (`V-STATIC-P10`/`V-SIM-P10`/`PERF-P10`) and the Phase 10 commit remain integrator-owned (see git history and phase reports; not asserted here). |

Summary documentation for the live contracts lives in [`operator_support.md`](operator_support.md)
§6 (operator metadata single source, guard, frozen fallback, non-goals),
[`verification_guide.md`](verification_guide.md) (tiers, runtime/guard suites, ownership metrics),
[`api_software.md`](api_software.md) (software/package ABI and runtime contracts),
[`api_fpga.md`](api_fpga.md) (hardware integration and hardware-config manifest), and
[`../test/README.md`](../test/README.md) (file map and test economy).

---

## 2. P10.S1 Review & Approval Process

P10.S1 used an independent pre-cleanup inventory plus three read-only reviews and cross-reviews;
only the dual-approved intersection was implemented.

1. **Inventory (read-only):** 75 candidate entries in `build/refactor/swstack2/P10/S1/inventory/`
   classified by caller/consumer evidence (AST, repo-wide token scan, embedded C strings,
   dynamic-access and guard checks). `compiler/emulator.py` candidates were flagged and later
   rejected due to the golden-manifest oracle SHA pin.
2. **RV1 (`dead_code_review_RV1.md`):** independent Python/harness/bench/compiler/common/tools
   review; approved precise Python/tool/test candidates, kept exported harness error constants
   and P9 re-export shims, deferred public-ish convenience APIs.
3. **RV2 (`dead_code_review_RV2.md`):** independent C-side review plus an isolated deletion
   simulation (`git archive` copy, prod/mock builds, public/static `nm` diff, strict header probes,
   guard gates and targeted tests). Confirmed zero public export change and the golden-manifest
   pin on `compiler/emulator.py`; issued the approved C symbol list and deferred public/compat
   items.
4. **RV3 (`rule_guard_review_RV3.md`):** independent rule/guard/test audit; approved baseline
   numeric-assertion removal, single canonical cached real-repo scan + one CLI smoke, p3a case
   porting, `contract_literals.py` pure-data consolidation, D8 stripper reuse, ownership/operator
   test cache, targets-contract skip-policy fix, and fail-closed preservation.
5. **Cross-reviews and integration:** RV2 cross-checked the RV3 plan and `rv2_decisions.json`
   resolved every inventory row; part implementations (C, Python, guard dedup, targets policy)
   were merged, then independently verified by `V-STATIC-P10.S1` (PASS, zero blocking issues) and
   the fresh P10.S1 integration report. Integration fixes removed one tautological cached
   self-comparison and corrected the D8 stripper wording.
6. **Final P10.S1 evidence:** `build/refactor/swstack2/P10/S1/report.md`,
   `static_stage_report.md`, `static/dead_code_inventory.md` (and `.json`),
   `static/rule_dedup_audit.md` (and `.json`), `static/scope_and_counts.json`,
   `static/removed_name_scan.json` (119 removed names checked, 0 unresolved non-fixture hits).
   `V-STATIC-P10.S1` verdict PASS; `ownership_metrics.py --stage P10.S1` and `--stage P10` both
   rc=0 with the fully active 15-key set and `threshold_failures=[]`; `check_layers.py`
   `findings=98 baselined=98 non_baselined=0`; `gen_contracts.py --check` `Contract check OK`.

---

## 3. P10.S1 Dead-Code Deletions

All removals were proven to have zero active production/test/CLI callers (or were duplicate
assignments) and were dual-reviewed. Protected files had empty diffs: `core/**`, `soc/**`,
`targets/**`, `frontend/**`, `software/**`, public ABI/UAPI/map, `spec/**` + 9 generated
artifacts, `test/golden/**`, P3 frozen four fallback files, `compiler/emulator.py` +
`compiler/emulator_math.py` (SHAs `fe91be59…`/`dd66d838…`, golden manifest `9d405f58…`).

### 3.1 C / headers / fixture removals (`dead_c_driver_fixture`: 16 files, 4 ins / 285 del, net −281 LOC)

| File | Removed symbols / changes |
|---|---|
| `driver/common/litenpu_internal.h` | `litenpu_v6_rd16`, `litenpu_v6_rd64`, `litenpu_drv_v6_admit_for_device`, `litenpu_drv_v6_load_for_device`, `LITENPU_V6_LCP2_MAGIC`, `LITENPU_V6_LCP2_VERSION`, `LITENPU_V6_LCP2_HEADER_BYTES`, `LITENPU_V6_OP_RECORD_BYTES`; stale admission comment. Kept active `litenpu_v6_rd32`, `litenpu_drv_v6_validate_for_device()`/`litenpu_drv_v6_load_for_device_impl()` (with `check_admission=true` branch left as documented by RV1/RV2), `lp_pkg_check_admission()`. |
| `driver/include/internal/litenpu_bo.h` | `litenpu_anti_conflict_stride64`, `litenpu_bo_sub_offset`, `litenpu_bo_partition`, `litenpu_bo_space_id`; section label updated to Opaque Device Handle & Alignment Helpers. Kept `LITENPU_PAD64*`/`LITENPU_ALIGN_UP64`. |
| `driver/include/internal/litenpu_hw_regs.h` | `litenpu_pack_quant_cfg_word`, `litenpu_pack_pad_zp_cfg_word`. Kept generated `lp_hwd_*` helpers and active `litenpu_pack_flags_word`/`litenpu_pack_window_cfg_word`/addr-space helper and topological generated op aliases. |
| `driver/include/internal/litenpu_package.h` | `litenpu_io_dtype_bytes` (dead block/comment). |
| `driver/include/internal/litenpu_plan_loader_internal.h` | `lp_ldi_wr32`, `lp_ldi_wr64`, `lp_ldi_crc32`, `lp_ldi_fnv1a64`; docstring/section label updated to active wire reads/CRC32/UTF-8 helpers. Kept `lp_ldi_rd16/32/64`, `lp_ldi_crc32_update`/table, UTF-8 and unpack helpers. |
| `driver/include/internal/litenpu_liveness.h` | `litenpu_liveness_family_str` declaration. |
| `driver/include/internal/litenpu_plan.h` | `lp_plan_validate_cardinality` declaration. |
| `driver/include/internal/litenpu_plan_loader.h` | `lp_load_unpack_header`/`lp_load_unpack_plan_header` declarations. |
| `driver/common/litenpu_liveness.c` | `litenpu_liveness_family_str` definition. Kept generated `lp_op_registry_liveness_family()` path. |
| `driver/common/litenpu_plan_loader.c` | `lp_load_unpack_header`, `lp_load_unpack_plan_header` wrappers. |
| `driver/common/litenpu_plan_validator.c` | `lp_plan_validate_cardinality` and stale Section Cardinality Validation banner. Single-pass validation/static asserts intact. |
| `driver/kernel/core/npu_graph.c` + `driver/kernel/core/npu_drv.h` | `npu_graph_get` definition/prototype only; kernel descriptor/reloc validation and `npu_graph_put` untouched. Kernel build symbol delta only `npu_graph_get`/`__pfx_npu_graph_get`. |
| `driver/common/litenpu_exec_core.c` | `LITENPU_CTX_MAX_SHAPE_DIM`, `LITENPU_CTX_COUNT_LIMIT`, `LITENPU_CTX_DIM_LIMIT_4`, `LITENPU_CTX_DIM_LIMIT_3`, `LITENPU_CTX_PACKED_SHIFT`, plus RV2-approved `LITENPU_CTX_IO_ALLOC_ALIGN`. |
| `driver/common/litenpu_executor.c` | `EXEC_KERNEL_PACK_MASK`, `EXEC_KERNEL_EXT_ADD`, `EXEC_KERNEL_KH_SHIFT`, `EXEC_KERNEL_KW_SHIFT`, `EXEC_KERNEL_SH_SHIFT`, `EXEC_KERNEL_EXT_KH_BIT`, `EXEC_KERNEL_EXT_KW_BIT`, `EXEC_KERNEL_EXT_SH_BIT`, `EXEC_KERNEL_EXT_SW_BIT`. |
| `test/c_fixtures/abi_check.c` | Compile-only dead helpers `litenpu_abi_ok`, `litenpu_pkg_abi_ok`; static ABI assertions retained. |

Fresh driver builds (prod/mock) shrank from removing non-exported dead code while the public
dynamic export list stayed identical (56 lines / 55 `litenpu_*` symbols; `liblitenpu.map`
unchanged). Four internal non-public static-archive symbols disappeared:
`litenpu_liveness_family_str`, `lp_load_unpack_header`, `lp_load_unpack_plan_header`,
`lp_plan_validate_cardinality`.

### 3.2 Python / harness / test removals (Part PY: 21 files, 4 ins / 292 del, net −288 LOC)

| File | Removed symbols / changes |
|---|---|
| `common.py` | 11 unused `W15_*` descriptor aliases (`W15_IN_SPACE_SHIFT`, `W15_WEIGHT_SPACE_SHIFT`, `W15_EPI_SPACE_SHIFT`, `W15_OUT_SPACE_SHIFT`, `W15_IN2_SPACE_SHIFT`, `W15_LUT_SPACE_SHIFT`, `W15_SPACE_MASK`, `W15_IRQ_FENCE`, `W15_OP_SPACE_ID_SHIFT`, `W15_DESC_OPCODE_SHIFT`, `W15_DESC_OPCODE_MASK`; generated `HWD_*`/`LP_HWD_*` names remain active). |
| `compiler/lowering_context.py` | `PassDiagnostics.total_fallback_count` only. Kept public `LoweringContext.allocate_name`/`lookup_provenance`/`reserved_names` (rejected/deferred). |
| `compiler/plan_emitter.py` | `DEFAULT_NORM_MAX_ROW_BYTES`, `ADDR_SPACE_COUNT`. |
| `compiler/plan_schema.py` | `LITENPU_PKG_V6_MAGIC`, `LITENPU_PKG_V6_ABI_VERSION`, `LP_ERR_ALIGNMENT`, `PLAN_HEADER_RESERVED_WORDS`; duplicate `NAME_REF_NONE = LP_NAME_REF_NONE` assignment (first definition retained). |
| `adapters/executorch/aot_partitioner.py` | `_FALLBACK_POLICY_CODES`, `_FALLBACK_POLICY_NAMES`. |
| `model_builders.py` | `OnnxQDQGraphBuilder._np_act_dt`, `_default_zp`. |
| `deploy/baremetal/default_model_pkg.py` | `_eval_single_io_golden`. |
| `test/harness/backends.py` | Dead pre-v6 ctypes bridge/helpers: `CHwCaps`, `CLayerProf`, `CRunStats`, `CContext`, `CTileDesc`, `CV6IoRecord` alias, `AlignedBuffer`, `hw_caps_from_config`, `pack_win_cfg`, `pack_pad_zp`, and four unexported constants (`LITENPU_ERR_NULL_PTR`, `LITENPU_ERR_UNSUPPORTED_OP`, `LITENPU_ERR_UNSUPPORTED_DTYPE`, `LITENPU_ERR_HAL_TIMEOUT`); unused imports `LITENPU_ALIGN_BYTES`/`HWOpMode` and docstring updated to retained symbols (`CPackageIOBinding`, `CHwTileDesc`, `EngineDMAHarness`, monitors/DRAM sim, `retarget_hw_config`, `run_ir_reference`, `run_golden_emulator`, `pack_flags_word`/`pack_quant_word` re-exports). Kept six exported error constants (`LITENPU_OK`, `LITENPU_ERR_ALIGNMENT`, `LITENPU_ERR_HW_CAPS_MISMATCH`, `LITENPU_ERR_BOUNDS`, `LITENPU_ERR_HAL_CFG`, `LITENPU_ERR_HAL_DMA`). |
| `test/harness/__init__.py` | Removed old ctypes/helper re-exports for `AlignedBuffer`, `CContext`, `CHwCaps`, `CLayerProf`, `CRunStats`, `CTileDesc`, `hw_caps_from_config`, `pack_pad_zp`, `pack_win_cfg`. |
| `test/harness/mock_plan_runtime.py` | Private `_MAX_U32`, `_tensor_for_span` only; public `MockPlanRuntime.from_package`/`run_package` kept. |
| `test/profiling/structural.py` | `_runner_total_in_rows`. |
| `test/test_boot_rom_contract_parity.py` | `_PLAN_GEN_H`. |
| `test/test_descriptor_contract_gen.py` | `_base_flags`. |
| `test/test_executor_boundary_sync.py` | `_HW_FEATURES`. |
| `test/test_layout_algebra.py` | `_DTYPE_BF16`, `_TDP`, `_QDP`. |
| `test/test_layout_normalize_full.py` | `_GEMM_MODELS`. |
| `test/test_oracle_independence.py` | `_ORACLE_RELS`. |
| `test/test_plan_emitter_full.py` | `_parse_model`. |
| `test/test_runtime_direct_io.py` | `_HDR_WORDS`. |
| `test/test_v4_executorch_aot_and_runtime.py` | `_ET_MOCK_URI`, `_ET_THREAD_COUNT`, `_ET_ITER_COUNT`. |
| `test/test_v4_step3_riscv_linux.py` | `_APP_COMMON_DIR`. |

The Part PY scope is exactly **21 modified files, 4 insertions / 292 deletions, net −288 LOC**
(including `test/harness/backends.py` and `test/harness/__init__.py`). `test/profiling/baremetal_analysis.py`
(−11 LOC: `_bool_markers` removal + D8 shared-stripper reuse) and docs are counted with the
guard/dedup group below.

### 3.3 Guard / tool / test cleanup exact items (counted in guard/dedup and tools groups)

- **`tools/check_layers.py` dead aliases/helpers removed (−112 LOC per file diff):** the eight
  `RULES_*` compatibility aliases (`RULES_PHASE3A`, `RULES_PHASE3B`, `RULES_PHASE4`,
  `RULES_PHASE6`, `RULES_CPU_FALLBACK_FREEZE`, `RULES_OWNERSHIP`, `RULES_OPERATOR_METADATA`,
  `RULES_LEGACY_BAN` and their comment); `_OPERATOR_PARITY_LIVENESS_ASSIGNABLE`,
  `_OPERATOR_PARITY_DIAG_GROUPS`, `_OPERATOR_PARITY_FROZEN_FLAGS`; `_SESSION_SHELL_RULE_NAME`,
  `_SINGLE_ERROR_DIAG_RULE_NAME`, `_OWNERSHIP_FILE_GROUP_CACHE`; `_c_matching_bracket`;
  `scan_graph_handle_owner_boundary`; `_c_skip_brace_block`; `_SESSION_SHELL_FIELD_ALLOWLIST`,
  `_SESSION_SHELL_ALLOWED_FILES`, `_SHELL_FORBIDDEN_STATE_FIELDS`; `_DIAG_PUBLIC_WRITE_RE`,
  `_DIAG_INTERNAL_READ_RE`; `scan_absolute_paths_in_text`, `scan_absolute_paths_in_files`; and
  the dead legacy-scan target compatibility helper. Active rule constants/scanners/wrappers
  (`CPU_FALLBACK_FREEZE_RULES`, `LEGACY_BAN_RULES`, ownership/validator/operator scanners,
  `find_absolute_paths_in_text`, etc.) and shared imports used by `ownership_metrics.py` remain.
  The removed legacy-scan target compatibility helper is a one-line alias of
  `is_legacy_source_scan_target`; its literal name is omitted here because the guarded legacy
  marker is rejected in tracked docs by `check_layers.py`.
- **`tools/capture_baseline.py` (−8 LOC):** removed duplicate importlib package fallback and
  unused import; `_load_litenpu_common()` reuses
  `capture_structural_baseline._ensure_litenpu_package()` with `sys.modules` reset.
- **`tools/architecture_baseline.json`:** commentary-only update (3/3 lines); 22 entries
  (21 `absolute_path` + 1 `source_list_duplicate`), 0 added / 0 removed.
- **Guard/test consolidation (exact tests/helpers):**
  - `test/test_architecture_boundaries.py`: cached single in-process real-repo `check_repo` in
    `setUpClass` reused by `test_00`/`test_07`; `test_00` asserts zero non-baselined, `result.ok`,
    classification invariants, all 8 exported rule groups baseline-disjoint/zero, baseline rules
    subset `{absolute_path, source_list_duplicate}`, zero findings for other active `RULE_NAMES`,
    explicit kernel core/bus zero; retained exact `RULE_NAMES` test; removed `test_02b`/`test_02c`
    legacy/URI synthetic copies after porting 14 unique cases to p3a; added one CLI subprocess
    smoke `test_09`; added `driver/bad.py: import test.harness` synthetic probe.
  - `test/test_p3a_boundary_rules.py`: removed duplicate full-repo scan and numeric caps
    (`len(findings) <= 143`, `len(baseline_entries) <= 50`); kept cheap baseline JSON
    integrity/disjoint/absence/path checks and all synthetic cases including the 14 ported cases.
  - `test/test_phase6_lint_rules.py`: removed duplicate full scan and manual working-file scanner
    loops; kept cheap baseline-absence checks and all synthetic positive/negative cases; removed
    exact `findings==98`/`baselined==98` assertions.
  - `test/test_perf_structures.py`: removed duplicate `test_03` full `run_check` and 4 probes;
    kept structural/capture-baseline and baseline absolute-path tests.
  - `test/test_capability_matrix.py`: removed duplicate real-repo `run_check`+CLI gate;
    retained compiler AST/import scan and `test_12` generator-negative superset (8 cases + CLI
    `--check`); imports shared `contract_literals.py`.
  - `test/test_common_abi.py`, `test/test_operator_registry.py`: import shared
    `test/harness/contract_literals.py`; operator_registry dropped 3 duplicate generator
    negatives and received test-local real-repo metric caching; `test_ownership_rules.py` deleted
    dead `_codespan`, removed the numeric `len(baseline["exceptions"]) == 22` assertion, received
    test-local real-repo metric caching, and dropped one tautological cached P8.S4
    self-comparison.
  - `test/test_targets_contract.py`: corrected class skip condition to
    `if not out and not failures and skipped`; deterministic `RuntimeWarning` for partial/all
    skips; `test_01` validates `_TARGETS`/output and skip map/reasons; explicit `pcie_only`
    skip/fail policy; missing `.github/scripts` warns+skips naming it; `test_09_dependency_skip_policy`
    covers the skip/warn/fail decision matrix (module total 12 tests).
  - D8: five local C comment/string strippers in `test/profiling/baremetal_analysis.py` and four
    test modules (`test_baremetal_demo_mf25.py`, `test_v4_step2_driver_baremetal.py`,
    `test_layout_runtime_residuals.py`, `test_runner_row_resolution.py`) replaced by shared
    `tools/check_layers.py._strip_c_comments_and_strings`; layout/runner identical
    `_c_function_body` copies kept (documented); demo body-only `_c_function_body` kept unchanged.
  - New `test/harness/contract_literals.py` (+259 lines): pure test-only immutable data module
    (29 annotated tables, 0 functions/classes/lambdas, stdlib-only imports, not exported by
    `test.harness.__init__`), single independent P8.S2 literal copy shared by 3 suites.

### 3.4 Explicitly kept / rejected / deferred (not cleaned)

- **Emulator frozen provenance:** `compiler/emulator.py` `_V6_HW_GEOMETRY_BYTES`,
  `_v6_parse_u32_section`, `_StepView.tile_loop_active` — rejected because
  `test/golden/manifest.json` pins the oracle SHA-256; changing it would require golden provenance
  churn for a 15-LOC cleanup. `compiler/emulator.py`/`compiler/emulator_math.py` remain untouched.
- **Public/compat API aliases:** `compiler/geometry.py::GeometryRules.from_hw_config`;
  `compiler/lowering_context.py::LoweringContext.allocate_name`/`lookup_provenance`;
  `compiler/plan_ir.py::NormalizedStep.has_input2`/`NormalizedPlan.gemm_steps`/`tensor_by_name`;
  `compiler/plan_payload.py::OpRecord.from_desc`; `deploy/transport.py::SFL_CMD_ABORT` and
  `DDRMemoryStager.sfl_segments`; `test/harness/backends.py` six exported error constants
  (`LITENPU_OK`, `LITENPU_ERR_ALIGNMENT`, `LITENPU_ERR_HW_CAPS_MISMATCH`, `LITENPU_ERR_BOUNDS`,
  `LITENPU_ERR_HAL_CFG`, `LITENPU_ERR_HAL_DMA`) and `test/harness/pipeline.py` import; `MockPlanRuntime.from_package`/
  `run_package`; profiling policy sets (`CPU_ONLY_OPS`, `BOUNDARY_OP_TYPES`, `_COMPACT_OPS`).
- **P9 compatibility re-export shims (current state):** `test/harness/models.py` private re-exports
  kept intact. The MNIST implementation now lives canonically in
  `bench/fixtures/mnist/{train_export,dataset}.py` (shared fixture/CLI package, runnable via
  `python3 -m litenpu.bench.fixtures.mnist.train_export` or the direct script), and the root-level
  `mnist_demo.py`/`mnist_dataset.py` modules were removed (no `litenpu.mnist_demo` /
  `litenpu.mnist_dataset`); `model_builders.py` only lazily uses the fixture for the MNIST CNN
  `ModelSpec`.
- **Protected surfaces:** public ABI/UAPI/map, `software/`, `spec/**` + 9 generated artifacts,
  golden corpus/manifest, P3 frozen four fallback files, `core/`/`soc/`/`targets/`/`frontend/`,
  `tools/ownership_metrics.py` shared-scanner imports, and all active rules/scanners/wrappers in
  `tools/check_layers.py`.
- `tools/check_layers.py` dead aliases/helpers and `tools/capture_baseline.py` duplicate package
  fallback were removed under the rule/dedup work (see D9 below).

---

## 4. Rule / Guard / Test Dedup Audit (P10.S1)

| ID | Area | Before | Action | Kept / reason |
|---|---|---|---|---|
| A1–A8 | Exact baseline-number assertions | `<=143` findings cap, `<=50` baseline caps (×2), `findings==98`, `baselined==98`, `baseline["exceptions"]==22` across p3a/phase6/ownership | Removed the seven numeric assertions | Zero-non-baselined, classification/dedup, exact `RULE_NAMES`, baseline liveness, and synthetic detection invariants kept in the canonical gate. |
| D2 | Duplicate full real-repo `check_layers` scans | 6+ full scans/CLI subprocesses across architecture/p3a/phase6/perf/capability plus phase6 manual loops | One cached in-process `check_repo` in `test_architecture_boundaries.setUpClass` reused by `test_00`/`test_07` + one CLI subprocess smoke `test_09`; p3a/phase6/perf keep cheap baseline/synthetic checks; capability keeps compiler AST/import scan only | Canonical fail-closed gate: `non_baselined==[]`, `result.ok`, classification invariants, all 8 exported rule groups zero+baseline-disjoint, baseline rules ⊆ `{absolute_path, source_list_duplicate}`, zero findings for all other active `RULE_NAMES`, explicit kernel core/bus zero, exact `RULE_NAMES` test; synthetic tree includes `driver/bad.py: import test.harness`. |
| D3 | Legacy/URI/removed-path synthetic overlap | Architecture `test_02b`/`test_02c` (~242 lines) overlapped p3a `test_09/10/11` | Removed architecture copies after porting all 14 unique cases (legacy scheduler/job-state tokens, debug variant, comments/docs guide, transport, canonical URIs, combined 3-alias help) | p3a synthetic coverage remains a superset (scan targets 24/24 + 11/11); architecture synthetic repo integration stays. |
| D6 | Duplicated P8.S2 op/wire literals | 29 table copies each in `test_common_abi.py` and `test_capability_matrix.py` + subset in `test_operator_registry.py`; 3 duplicate generator negatives | New test-only pure-data `test/harness/contract_literals.py` (259 lines, 29 annotated immutable tables, 0 functions/classes/lambdas, stdlib-only imports, values verified equal to removed tables, not exported by `test.harness.__init__`); 3 suites import it; capability `test_12` keeps generator negative superset (8 cases + CLI `--check`) | Independent literal copy preserved (not derived from spec/generated/common); P8.S2 parity/C99/tamper checks kept. |
| D8 | Private C comment/string strippers | 5 local strippers in profiling/baremetal tests | Reuse `tools/check_layers.py._strip_c_comments_and_strings` (blanks comments/strings while preserving line breaks and handling continuations); no new public export | Layout/runner identical `_c_function_body` local copies kept documented; demo body-only helper semantics preserved; token/identifier scanning unchanged. |
| D9 | Dead tool aliases/helpers + duplicate fallback | 8 `RULES_*` aliases, dead parity/session/diag aliases, `_c_matching_bracket`, `scan_graph_handle_owner_boundary`, `_c_skip_brace_block`, shell/diag aliases, `scan_absolute_paths_in_text`/`_in_files`, the dead legacy-scan alias, duplicate `capture_baseline` package fallback | Removed dead `check_layers.py` aliases/helpers (keep active rules/scanners/wrappers and shared imports); `capture_baseline._load_litenpu_common()` reuses `capture_structural_baseline._ensure_litenpu_package()` with `sys.modules` reset; docs cite `CPU_FALLBACK_FREEZE_RULES` | `tools/ownership_metrics.py` still imports shared scanners/rules (no rule-code duplication); `_single_error_owner_group`/`_read_source_files` kept; active kernels/validators/fallback rule helpers kept. |
| D10/D16 | Repeated real-repo ownership metrics scans | ~22 in-process + 5 real CLI metric builds in ownership/operator suites; repeated alias-stage loops | Module-local real-repo-only cache keyed `(resolved repo root, stage)` returning `copy.deepcopy`; synthetic roots never cached; alias-stage loops reduced to `STAGE_THRESHOLDS` equality + representative payload; one real P10.S1 15-key payload + CLI JSON equality smoke | Both semantic suites kept distinct; all synthetic mutation/threshold/rc=1 JSON/rc=2/determinism tests kept. Recorded test-economy runtime: ownership suite 588.6s→265.8s (−54.8%), operator_registry 134.1s→60.5s (−54.9%) in partG1b runs (parallel-load final timings in P10.S1 report). |
| D17/D18 | Duplicate baseline-absence checks + rule-group lists | Baseline absence checks duplicated across ownership/p3a; rule families listed three times | Canonical absence/liveness in architecture `test_07`; architecture `test_00` iterates all 8 exported rule groups and all other active `RULE_NAMES`; p3a keeps cheap baseline JSON integrity/disjoint/absence/path checks | Exact `RULE_NAMES` contract, 8 exported groups, baseline liveness/no-unused kept; no numeric baseline locks. |
| TARGETS | `test/test_targets_contract.py` dependency skip policy | All-skipped/test-partial skip could hide failures or emit generic pseudo-PASS; missing `.github/scripts` silently skipped | Fixed class skip condition to `if not out and not failures and skipped`; deterministic `RuntimeWarning` for partial/all skips; `test_01` requires `_TARGETS`/output and validates skip map/reasons; explicit `pcie_only` skip only when all matching PCIe targets skipped, no matching failures, and non-PCIe output present (stricter fail-closed); missing `.github/scripts` warns+skips naming it; `test_09_dependency_skip_policy` covers the skip/warn/fail decision matrix (module total 12 tests) | Failures never hidden; `targets/**` untouched. |
| CAPABILITY_D2 | Duplicate capability check_layers gate | capability `test_07` ran real `run_check` + CLI in addition to compiler AST/import scan | Dropped duplicate real-tree gate/CLI; kept compiler AST/import scan + `scan_python_source` | Single canonical gate + CLI smoke owns real-tree scan; `test_12` generator-negative superset retained. |
| D4/D5/D7/D11–D15 | Kept distinct fail-closed policies | phase1 unique guardrails/removed-path checks; CPU freeze 3-way parity; mutation-heavy ownership fixture maps; synthetic tree helpers; `check_layers` single authority; profiling audits; structural policy sets | Unchanged | Different failure surfaces / deliberate 3-way parity / single-scanner authority / mutation-test risk; not deduplicated. |

Kept explicitly fail-closed: `tools/check_layers.py` active rules/scanners/wrappers and
ownership manifest; `tools/ownership_metrics.py` 15-key active set, stage activation matrix,
deterministic JSON, CLI rc 0/1/2; validator five-file/declaration-only/9-API ownership; operator
registry parity + zero-baseline manual-mirror guard; CPU fallback freeze; kernel
`npu_graph.c` validation; synthetic positive/negative suites; no new baseline exceptions.

---

## 5. Actual LOC / Net Effect

P10.S1 actual tracked change (before P10.S2 documentation edits; base `c5d2920`):

| Part (P10.S1 report split) | Files | Ins | Del | Net |
|---|---:|---:|---:|---:|
| Part C — C/headers/fixture | 16 | 4 | 285 | −281 |
| Part PY — Python/harness/test constants | 21 | 4 | 292 | −288 |
| Part G1a — guards/dedup/docs/baseline | 11 | 303 | 663 | −360 |
| Part G1b — D6/D8/D10/targets tests (tracked) | 9 | 528 | 805 | −277 |
| Part G2 — targets contract policy | 1 | 317 | 9 | +308 |
| **Tracked modified total** | **58** | **1156** | **2054** | **−898** |
| New `test/harness/contract_literals.py` (test-only) | 1 | 259 | 0 | +259 |
| **Total including new file** | **59** | **1415** | **2054** | **−639** |

(As an independent inventory rollup over the same tree: `dead_c_driver_fixture` −281;
`dead_python_compiler_adapter_demo` −299; `dead_tools_aliases_helpers` −120;
`rule_dedup_guard_tests` −574; `targets_contract_policy_tests` +308;
`docs_and_baseline_commentary` +68; new `contract_literals.py` +259; tracked −898,
including-new −639.)

The plan estimated net −1,500～−2,300 LOC. The actual approved cleanup is **net −639 LOC**
(tracked-only −898). The shortfall is honest and explained by the dual reviews: dead-code/tool/
driver deletion groups total −700 net; rule/test dedup excluding the targets policy/docs totals
−315 net; the targets dependency-skip fix adds +308 net (mostly the 12-case decision matrix);
docs/baseline adds +68; the new pure-data contract module adds +259; and reviews rejected or
deferred zero-caller public/compat/frozen items (emulator 15 LOC pinned by golden SHA, public
API/convenience helpers ~48, compatibility re-export shims ~20, exported harness error constants
15, protocol/public transport items 3, fixture mappings, and P9 shims). No unapproved deletions
were made to chase the estimate. Test/build/protocol guarantees: 0-ULP, package/plan/golden bytes,
public exports (56 lines / 55 `litenpu_*` symbols), struct/pool/layout probes, and P3 frozen
files are unchanged.

P10.S1 final fresh verification summary (details in `build/refactor/swstack2/P10/S1/report.md`):
`check_layers.py` 98/98/0; `gen_contracts.py --check` OK; `ownership_metrics.py --stage P10.S1`
and `--stage P10` rc=0 with 15 active metrics, `threshold_failures=[]`, empty
violations/pending_legacy/unresolved_calls, 12/12 complete representative call chains, max hops
3, direct bypass 0; driver prod/mock, kernel, adapters/demos, strict host/RV32 freestanding
probes, RV32 audit (`RV32_AUDIT_PASS` 43/43), boot ROM cross-build and 5-model package byte
comparisons all passed; PERF-P10.S1 `all_ok=true` with no reproducible >5% regression vs P0/P9.
Two pre-existing failing root test modules (`test_runner_row_resolution`,
`test_v4_driver_linux_and_runner`) remain reported honestly as FAILED with the same signatures as
P8/P9 controls; six untouched RTL/SoC/target-heavy modules were skipped with reasons (no RTL/
target changes).

---

## 6. Updated Test / Guard Index

- Root tests: **193** `test/test_*.py` files in the current tree (117 at historical P10.S1;
  `test/harness/contract_literals.py` is a test-only helper module, not a root test file, and is
  not exported from `test.harness.__init__`). Full file map and commands are in
  [`../test/README.md`](../test/README.md).
- Canonical architecture gate: `test/test_architecture_boundaries.py` (one cached real-repo
  `check_layers` scan + one CLI smoke, exact `RULE_NAMES`, synthetic rule-family tree).
- Cheap guard suites: `test/test_p3a_boundary_rules.py` (baseline JSON integrity + full
  synthetic legacy/URI/removed-path coverage including ported cases),
  `test/test_phase6_lint_rules.py` (synthetic descriptor/kernel rules + generated exemptions),
  `test/test_perf_structures.py` (structural/capture-baseline invariants + baseline path checks).
- Ownership/metrics and operator suites: `test/test_ownership_rules.py` and
  `test/test_operator_registry.py` (module-local real-repo cache with deep copy; all synthetic
  mutation/threshold/CLI tests kept; one real P10.S1 15-key CLI smoke; see
  [`verification_guide.md`](verification_guide.md) and [`operator_support.md`](operator_support.md)
  §6).
- Targets policy: `test/test_targets_contract.py` (`test_09_dependency_skip_policy` skip/warn/fail
  decision matrix, module total 12 tests; failures never hidden; `targets/**` untouched).
- Shared literal module: `test/harness/contract_literals.py` (pure immutable data shared by
  `test_common_abi.py`, `test_capability_matrix.py`, and `test_operator_registry.py`).
- Profiling index: [`../test/profiling/README.md`](../test/profiling/README.md) (D8 shared
  comment/string stripper note; 27 patterns across 9 files; 42 `driver/common/*.c` modules;
  25/42 informational raw stride grep).

---

## 7. Local Evidence Pointers (gitignored)

These paths are workspace evidence only (not tracked, not required to resolve at checkout):
`build/refactor/swstack2/P1/`–`P9/` phase reports/static/sim/perf; for P10.S1:
`build/refactor/swstack2/P10/S1/report.md`, `static_stage_report.md`,
`inventory/` + `review/` (RV1/RV2/RV3 manifests and decisions), `partC/`, `partPY/`,
`partG1a/`, `partG1b/`, `partG2/`, `impl/final/`, `static/` (dead-code inventory, rule-dedup
audit, ownership/scope scans), and `build/refactor/swstack2/P10/S2/docs/` for the P10.S2
documentation audit report/logs.
