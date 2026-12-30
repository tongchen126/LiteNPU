# Verification Guide

LiteNPU targets **bit-exact equivalence** across the verification stack: for any supported
operator and feature set, the Graph IR reference (`ir`), the independent v6 `GoldenTileEmulator`
(`emulator`), and the v6 mechanical ExecutionPlan runtime (`mockplan`) produce byte-identical
quantized outputs (0 ULP, not a float tolerance). The production C runtime executes v6 packages
through the mechanical serial ExecutionPlan executor/runner/context path and is verified on the
host with fresh C probes, opt-in `mock://` tests, and directed suites. RTL/SoC/target and board
verification are out of scope for the software-stack cleanup (no RTL/target changes and no board
test is run or claimed).

> **Project status:** Phases P1–P9 are committed: P1 `4dcd0dc`, P2 `141e6cf`, P3 `3671062`,
> P4 `45b2a1b`, P5 `6fea21c`, P6 `81be8df`, P7 `2e5d7ab`, P8 `b785924`, P9 `c5d2920`. Phase 10
> cleanup (P10.S1 guard/test/dead-code/rule-dedup cleanup) and documentation closeout (P10.S2) are
> complete and staged for the final Phase 10 commit of this refactor series; final phase-exit
> verification (`V-STATIC-P10`/`V-SIM-P10`/`PERF-P10`) and the Phase 10 commit remain integrator-owned
> (see git history and phase reports; no P10 commit hash is claimed here). Current tree: 193 root
> `test/test_*.py`, 42 `driver/common/*.c`, raw `stride|STRIDED|PAD64` grep 25/42
> (informational), profiling source-pattern audit 27 patterns across 9 files, 11 generated
> artifacts (`GENERATED_RELS=11`, including `adapters/onnxruntime/_ep_context_gen.py` and
> adapter-local `adapters/onnxruntime/_ep_context_gen.h`), 22 baseline entries, `check_layers.py`
> `PASS: findings=98 baselined=98 non_baselined=0`, `gen_contracts.py --check` OK. See
> [`software_stack_cleanup_audit.md`](software_stack_cleanup_audit.md) for the P1–P9 phase table,
> P10.S1 dead-code deletion list, rule/check dedup table, kept/rejected surfaces, updated test
> index, and local evidence paths (including historical per-phase verification reports under
> `build/refactor/verify/P*` and `build/refactor/swstack2/P*`).

This guide covers the canonical host verification tiers, the production C runtime/adapter/
contract/guard suites (§4), the model-matrix suite, reproduction commands, and Phase 10
consolidation/closeout notes (§4.3).

---

## 1. Verification tiers

| Tier | What runs | Requires | Cost | Best for |
|---|---|---|---|---|
| `ir` | Pure-Python Graph IR evaluator (`evaluate_graph_ir`) | Python + ONNX | seconds | Golden reference for all other tiers |
| `emulator` | `GoldenTileEmulator` — clean-room v6 package reader/executor (`compiler/emulator.py` + private `compiler/emulator_math.py`; bytes-only API) | Python | seconds–minutes | v6 package/oracle checks, lowering bugs, feature gating |
| `mockplan` | v6 mechanical ExecutionPlan mock/host runtime (`test/harness/mock_plan_runtime.py`: LCP2/OpRecord/V6IoRecord, real 64B templates/relocs/tile-loop) | Python | seconds–minutes | Full v6 plan emission/execution contract checks, required/W4 proxies, relocation and mock stage replay |

- **`mockplan` scope caveat:** the `mockplan` tier is the v6 mechanical ExecutionPlan mock/host runtime. It is not the host C backend/runtime; the production C runtime path is covered separately by host C probes over opt-in `mock://` (§4). `mockplan` implements full CPU/layout opcode coverage including `CONV_TRANSPOSE2D`, `RESIZE_BILINEAR`, `GROUPNORM`, `WHERE_SELECT`, `PRELU`, and standalone `QUANTIZE_INPUT`/`DEQUANTIZE_OUTPUT`; truly unknown/unsupported opcodes fail loudly (`MockPlanUnsupportedError`) rather than silently skipping. Historical Phase 4 evidence (committed at `45b2a1b`) recorded required representative proxies (`resnet18`, `mobilenetv3_small`, `bert_base`, `vit_b16`, `yolov8n_w4`), W4 proxies, and the **full 41-row catalog 3-tier sweep passing 41/41 (failed_models=0, checked_bytes=37404, 0-ULP)**; subsequent phase exits including P10.S1 revalidated required-5 3-tier 0-ULP with frozen golden/emulator bytes (see [`software_stack_cleanup_audit.md`](software_stack_cleanup_audit.md)). Its stage/wave replay is deterministic mock replay, not a hardware overlap or pipelining claim (`mock_only=True`, `hardware_overlap_measured=False`).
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

# Ownership/operator rules and deterministic metrics gate (all legal stages accepted:
# P5.S2/P5.S3/P5.S4/P5, P6.S1-S4/P6, P7.S1-S3/P7, P8.S1-S9/P8, P10.S1/P10.S2/P10;
# the full 15-key active set applies at P8.S8/P8.S9/P8/P10.S1/P10.S2/P10)
python3 tools/ownership_metrics.py --stage P5.S4 \
  --out "${LITENPU_BUILD_DIR:-build}/refactor/swstack2/P5/S4/static/ownership_metrics.json"
python3 tools/ownership_metrics.py --stage P6.S4 \
  --out "${LITENPU_BUILD_DIR:-build}/refactor/swstack2/P6/S4/static/ownership_metrics.json"
python3 tools/ownership_metrics.py --stage P7.S3 \
  --out "${LITENPU_BUILD_DIR:-build}/refactor/swstack2/P7/S3/static/ownership_metrics.json"
python3 tools/ownership_metrics.py --stage P8.S8 \
  --out "${LITENPU_BUILD_DIR:-build}/refactor/swstack2/P8/S8/static/ownership_metrics.json"
# P10.S1, P10.S2 and final P10 all use the fully-active 15-key threshold set.
python3 tools/ownership_metrics.py --stage P10.S1 \
  --out "${LITENPU_BUILD_DIR:-build}/refactor/swstack2/P10/S1/static/ownership_metrics.json"
python3 tools/ownership_metrics.py --stage P10.S2 \
  --out "${LITENPU_BUILD_DIR:-build}/refactor/swstack2/P10/S2/static/ownership_metrics.json"
python3 tools/ownership_metrics.py --stage P10 \
  --out "${LITENPU_BUILD_DIR:-build}/refactor/swstack2/P10/static/ownership_metrics.json"
python3 -m unittest test.test_ownership_rules -v
python3 -m unittest test.test_operator_registry -v

# Build host driver libraries (production and opt-in mock backend)
make -C driver OUT_DIR="${LITENPU_BUILD_DIR:-build}/driver" all
make -C driver OUT_DIR="${LITENPU_BUILD_DIR:-build}/driver_mock" \
  LITENPU_ENABLE_MOCK_BACKEND=1 all
```

All outputs (models, packages, logs, JSON reports) go under `$LITENPU_BUILD_DIR` (default `build/`); the verifier never modifies `--hw-dir`.

### Ownership rules, runtime contracts and metrics (P5.S2+ / current 15-key active set)

`tools/check_layers.py` registers `OWNERSHIP_RULES` (`ownership_private_field_access`,
`ownership_include_direction`, `session_shell_ownership`, `single_error_diag_owner_failures`,
`runtime_probe_direct_field_access`, `prepared_graph_cross_layer_ptr`,
`session_executor_direct_kops`, `graph_handle_owner_violation`, `validator_submodule_ownership`;
never baselined) and `OPERATOR_METADATA_RULES` (`operator_metadata_manual_mirror`; never
baselined), backed by `OWNERSHIP_MANIFEST` and synthetic/completeness tests in
`test/test_ownership_rules.py` and `test/test_operator_registry.py`. Fixed execution-core header
matrix: five owner `.c` files (`litenpu_exec_core.c`, `litenpu_exec_io.c`,
`litenpu_exec_shape_cache.c`, `litenpu_exec_async.c`, `litenpu_exec_error.c`), opaque
`litenpu_exec_core.h`, declaration-only `litenpu_exec_core_internal.h` (only the five owners),
core-private `litenpu_exec_core_private.h`, per-owner `litenpu_exec_{io,shape_cache,async,error}_internal.h`,
`litenpu_model_internal.h` (model owner only), declaration-only `litenpu_runner_internal.h` /
owner-only declaration-only type-layout `litenpu_runner_private.h`, and declaration-only
owner-only `litenpu_plan_validator_internal.h`. Session/Context are thin shells on the shared core
(`litenpu_session.c`/`.h` only; `litenpu_session_internal.h` deleted; handle fields
`{core, owns_heap_struct, static_slot}`; `litenpu_session.c` ≤150 lines; context bound IO/batch
storage in `exec_io`/`exec_async`). Single per-core error/diag owner: unique public
`char last_error[` in `struct litenpu_exec_error_state` (`litenpu_exec_error_internal.h`), no
public `litenpu_load_diag_t` copies in context/session/runner/delegate/core, internal
`lp_load_diag_t` only in `litenpu_rt_model.load_diag`/`litenpu_rt_workspace.diag` with const
getters, single pure converter `litenpu_exec_error_load_diag_convert()`. Runtime caller-allocated
types `litenpu_rt_sync_state_t`/`litenpu_rt_model_t`/`litenpu_rt_workspace_t` remain complete
definitions in shared internal `litenpu_runtime.h` (stack/static allocation,
`litenpu_rt_workspace_cfg_t::sync_state`, zero heap/static pool/RV32, no opaque creation API)
with 88 narrow accessor/mutator declarations/definitions and readonly views vs owner-private
mutable fields; production non-owners and test/profiling embedded-C probes use accessors only
(`runtime_probe_direct_field_access` scans `test/test_*.py` and `test/profiling/**/*.py`,
excluding the guard's synthetic fixture suite). Runner owner group spans
`litenpu_runner.c`/`_io`/`_templates`/`_kg`/`_async`/`_rows` with single
`litenpu_runner_scratch_layout_calc()` helper, dedicated `batch_state`, explicit static-profile
capacity, representative call-chain audit (`max_public_to_leaf_hops<=3`,
`direct_bypass_calls=0`, 12/12 complete chains, no representative `unresolved_calls`;
`ownership_forwarding_only_wrapper_findings()` with the forwarding-wrapper allowlist rejects new
forwarding-only wrappers). Shared freestanding `driver/common/litenpu_reloc_binding.c` + `.h` is
the single relocation/binding authority across kernel/userspace/mock/baremetal; kernel
`npu_graph.c` independently validates every descriptor/reloc; `npu_queue.c` uses narrow scheduler
lifecycle APIs; `backend_npu_dev.c` forwards raw canonical UAPI relocs plus BO handle/offset only;
kernel graph handles are owned solely by the runner
(`litenpu_runner_kernel_graph_bind_request`/`commit_prepared`/`invalidate_active`); scheduler
batch/fence delegation uses `litenpu_sched_submit_batch_ext`/`wait_fence_ext`. Validator has five
owner modules behind declaration-only `litenpu_plan_validator_internal.h` with 9 narrow APIs and
shared `_validator_sources()`. Operator metadata single source is `spec/ops.json` (part of the
11 generated contract artifacts, `GENERATED_RELS=11`, including
`adapters/onnxruntime/_ep_context_gen.py` and adapter-local
`adapters/onnxruntime/_ep_context_gen.h` from `spec/ep_context.json`) queried via
`compiler/operators.py` with exact 7
`OPERATOR_METADATA_EXEMPT_SYMBOLS`, spec-derived `BOUNDARY_PASS_LAYER_OPS`, descriptor aliases
`LITENPU_OP_SET_BASE`/`LITENPU_OP_NOP_FENCE`, and `DequantizeLinear` as the sole `dispatch=false`
ONNX op.

`tools/ownership_metrics.py --stage <id> [--out <json>] [--repo-root <path>]` (stdlib-only;
imports shared scanners/rules from `tools/check_layers.py`; deterministic timestamp-free JSON;
threshold failure writes JSON and exits 1; unknown/unsupported stage exits 2) emits stage JSON at
`${LITENPU_BUILD_DIR:-build}/refactor/swstack2/P<p>/S<s>/static/ownership_metrics.json` (phase
exit at `P<p>/static/ownership_metrics.json`). Legal stages are `P5.S2`/`P5.S3`/`P5.S4`/`P5`,
`P6.S1`–`P6.S4`/`P6`, `P7.S1`–`P7.S3`/`P7`, `P8.S1`–`P8.S9`/`P8`, `P10.S1`/`P10.S2`/`P10`
(`P5.S1`/unknown rc=2). Active sets progress P5.S2 2 keys -> P5.S3 `session_shell_violations=0` ->
P5.S4/P5 8 keys -> P6.S3/S4/P6 9 keys (`runtime_probe_direct_field_accesses=0`) -> P7.S3/P7 and
P8.S1–S3 12 keys (graph/kops/handle) -> P8.S4–S6 13 keys (`validator_submodule_violations=0`) ->
P8.S7 14 keys (`operator_registry_parity_failures=0`) -> P8.S8/P8.S9/P8/P10.S1/P10.S2/P10 15 keys
(`operator_metadata_manual_mirror_findings=0`). All thresholds are 0 except
`last_error_storage_declarations==1` and `call_chain_max_hops<=3`. See
[`software_stack_cleanup_audit.md`](software_stack_cleanup_audit.md) for P10.S1 guard cleanup
(canonical cached architecture gate + one CLI smoke, cheap baseline/synthetic guard suites,
ownership/operator test cache, targets-contract skip policy, `contract_literals.py`).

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

RTL and physical-board verification are out of scope for the software-stack cleanup; the host-tier results are not RTL timing or board evidence, and no board test is run or claimed.

---

## 4. C runtime and host-mock verification (P5–P7; committed at `6fea21c`/`81be8df`/`2e5d7ab`)

The production C runtime executes compiler-emitted v6 plans through the serial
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

Host-mock runtime test paths (run individually via `unittest`; see §2):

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
  deterministic `BAD_PLAN` for conflicting aliased descriptors.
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

Related runtime tests/updates also exercise fused layout+FP32 quantization/output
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
the pre-cleanup historical Phase 5 baseline is committed at `0e4b5da` (distinct from refactor phase P5 `6fea21c`).

**Scope and non-claims for this phase:**

* Host/mock verification only (no board-level tests are run or claimed). `mock://` is a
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

### 4.1 Phase 6 adapter / contract / runtime verification (committed at `81be8df`; historical verification reports under `build/refactor/verify/P6/`)

Phase 6 adds the following host-only suites and checks (historical `V-STATIC-P6`/`V-SIM-P6`
reports under `build/refactor/verify/P6/`; no board tests):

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
  present; Phase 7 removed it — see §4.2; zero new baseline entries; P10.S1 keeps these synthetic
  tests and cheap baseline-absence checks while the real-tree clean gate is consolidated in
  `test/test_architecture_boundaries.py` — see §4.3).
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
  `PASS` (historical Phase 6 count; current tree is 22 baseline entries and
  `findings=98 baselined=98 non_baselined=0`); strict host/hosted/RV32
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
  exemption `driver/kernel/core/npu_graph.c:npu_validate_and_account_desc` were still present
  at Phase 6 exit (removed by Phase 7 §4.2); 3 Phase 6 suites carry conditional host-compiler skip guards
  (0 unconditional, 0 executed skips); unrelated `.gitignore` + an unrelated untracked
  coupling-plan note were excluded from the Phase 6 commit.

### 4.2 Phase 7 verification (committed at `2e5d7ab`; host-only)

Phase 7 wraps up software/backend/kernel implementation without changing RTL/targets/soc/frontend/
package ABI v6 or golden corpus. The Phase 7 tree contains (historical `V-STATIC-P7`/`V-SIM-P7`
reports under `build/refactor/verify/P7/`; host-only, no board/hardware tests):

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
* **Measured §5.7 host/mock targets (board timing not claimed):** pure 1-seg 3 sync runs 13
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
  plus extended contract/kernel/runtime suites; current tree root count is **193
  `test/test_*.py`** (including 13 Phase 7 suites, the 11 later performance/hardening suites,
  2 Phase 2 validator/loader suites, the P8.S7/P8.S8 `test_operator_registry.py`
  operator-registry parity/manual-mirror suite, and the RF-F1 regression
  `test/test_rf_f1_runtime_perf.py`: demoted-ONCHIP shared
  baked descriptors/batch4 pool budget, FORCE_CPU ONCHIP->DDR 0-ULP, sync/direct-IO cache
  counters, and batch/async sync budgets).
  `test_descriptor_contract_gen`/`test_kernel_validator_parity_matrix` cover the 107-case/307-row
  Python/C/kernel/mock matrix (301 mock-executed rows + 6 documented uint8-caps overflow skips).
  `test/test_v4_mf01_runner_baking.py` got a minimal test-only correction for legitimate one-time
  direct-BO `OP_SET_BASE` binding-setup cycles (repeated direct-BO steady cycles equal workspace
  cycles; <=2 setup cycles allowed; 0-ULP/stats/pin assertions unchanged; fresh PASS in `V-SIM-P7`
  runtime-cache `build/refactor/verify/P7/sim/runtime-cache/report.md`, superseding the earlier
  W6 log `build/refactor/P7/W6/test_v4_mf01_runner_baking.log`).
* **Historical Phase 7 verification (host-only; no board/hardware tests):** split
  `V-STATIC-P7`/`V-SIM-P7` reports PASSed with 169 fresh test-runs, 0 failures/errors/executed
  skips, 4 unchanged suites reused-with-hash; evidence under `build/refactor/verify/P7/` and
  `build/refactor/P7/EVIDENCE_REGISTRY.md`. Current-tree `check_layers.py` is
  `findings=98 baselined=98 non_baselined=0` (22 baseline entries) and
  `gen_contracts.py --check` is `Contract check OK`; no board/hardware test is performed or
  claimed.
* **Non-blocking residuals:** latent demo `FROM_DEV` direction risk on future invalidate-only
  range CPUs (current LiteX VexRiscv full-flush fallback is safe; revisit when range-invalidate
  CPUs are enabled); pre-existing kernel ONCHIP space-7 binding remains unimplemented/unclaimed.

### 4.3 P10 guard/test-suite consolidation and final documentation closeout

P10.S1 consolidates repeated guard/rule test scans without weakening fail-closed coverage
(dual-approved scope: `build/refactor/swstack2/P10/S1/review/rule_guard_review_RV3.md` and
`dead_code_review_RV2.md`; implementation records under `build/refactor/swstack2/P10/S1/`):

* **`test/test_architecture_boundaries.py`** is the canonical single in-process real-repo
  `check_layers` gate: `setUpClass` caches baseline + one `check_repo` result reused by `test_00`
  (zero non-baselined, `result.ok`, classification/dedup invariants, all 8 exported rule groups
  zero findings and baseline-disjoint, baseline rules subset `{absolute_path,
  source_list_duplicate}`, zero findings for every other active `RULE_NAMES` rule, explicit
  kernel core/bus zero checks) and `test_07` (baseline liveness/no unused/duplicate entries);
  `test_08` keeps the exact `RULE_NAMES` contract and `test_09` runs one CLI subprocess smoke
  (`tools/check_layers.py` rc=0/PASS). The synthetic temp-tree case covers
  `production_test_import` alongside the other rule families.
* **`test/test_p3a_boundary_rules.py`** keeps `cls.baseline` and cheap baseline-JSON
  integrity/disjointness/removed-path/legacy/kernel assertions only (no duplicate full-repo
  scan or numeric counts) plus all synthetic legacy/URI/removed-path rule cases (including
  cases ported from the former architecture `test_02b`/`test_02c`).
* **`test/test_phase6_lint_rules.py`** keeps cheap baseline-absence checks and all synthetic
  positive/negative cases; the duplicate real-repo scan and manual working-file scanner loops are
  removed (equivalent rows are scanned by `check_repo` in the canonical architecture gate).
* **`test/test_perf_structures.py`** keeps structural/capture-baseline invariants and baseline
  absolute-path checks; the duplicate full `run_check` and duplicate synthetic probes are removed.
* **`test/test_targets_contract.py`** makes dependency skips explicit: partial or full skips emit
  a deterministic `RuntimeWarning` with per-target reasons; class-level `SkipTest` occurs only
  when all targets are dependency-skipped and no elaboration failed (`not out and not failures
  and skipped`); failures are never hidden; `pcie_only` skips explicitly with reasons; missing
  `.github/scripts` warns and skips with `.github/scripts` in the reason.
* **Backends/contract helpers:** `test/harness/backends.py` removes dead pre-v6 ctypes structs and
  helpers while retaining IR/emulator reference entry points, 64B
  `CHwTileDesc`/`CPackageIOBinding`, shared error constants, `retarget_hw_config`, and Migen/
  LiteDRAM RTL harness helpers; `test/harness/contract_literals.py` holds the single pure
  test-only P8.S2 literal tables (not exported from `test.harness.__init__`) shared by
  `test_common_abi.py`, `test_capability_matrix.py`, and `test_operator_registry.py`.
* **Test economy:** ownership/operator registry suites cache immutable real-repo
  `ownership_metrics` payloads test-locally (keyed by resolved repo root + stage, returning deep
  copies; synthetic temp roots are never cached) and retain one real P10.S1 CLI gate plus all
  synthetic stage/tamper/threshold/CLI rc=1/rc=2 tests. Current-tree root test file count is 193
  (117 at P10.S1);
  `tools/check_layers.py` remains `PASS: findings=98 baselined=98 non_baselined=0` with 22
  baseline entries (no added exceptions).

P10.S2 closes out the tracked documentation/index: the P1–P9 phase table, itemized P10.S1
dead-code deletions, rule/check dedup table (kept/merged/removed with reasons), actual LOC/net
effect (−639 net vs −1,500～−2,300 estimate), kept/rejected compatibility surfaces, and updated
test/guard index are recorded in [`software_stack_cleanup_audit.md`](software_stack_cleanup_audit.md).
Phase 10 verification commands follow §2 (`check_layers.py`, `gen_contracts.py --check`,
`ownership_metrics.py --stage P10.S2` and `--stage P10`, `git diff --check`, affected suites and
`PERF-P10`); stage/phase reports live under
`build/refactor/swstack2/P10/{S2,static,sim,perf}/` and `build/refactor/swstack2/P10/S2/docs/`.

---

## 5. Adding a new model or operator

1. Add the architecture proxy and catalog entry in `test/model_matrix/` (see its README).
2. Run `python3 test/model_matrix/run_matrix.py --models <name> --tiers ir,emulator,mockplan` and adjust the graph until required features match and no compute layer falls back; `mockplan` covers full CPU/layout opcodes, while truly unknown/unsupported opcodes fail loudly rather than silently skipping.
3. Also validate the proxy through the direct harness if needed: `python3 test/verify_harness.py --tiers ir,emulator,mockplan --models <name>`.
4. Update `docs/feature_compatibility_matrix.md` (and `docs/performance_estimation.md` if canonical MACs/weights changed).
5. For a new operator, follow the frozen C CPU fallback policy (`docs/operator_support.md` §6): extend `compiler/onnx_frontend/` and decompose/lower in `compiler/passes/*` into existing HW primitives/step kinds or existing frozen CPU ops; do **not** add new `LITENPU_OP_*` cases/branches/handlers/files/exports in `driver/common/litenpu_cpu_fallback*.c` / `litenpu_cpu_step*.c` (guarded by `tools/check_layers.py` `cpu_fallback_op_case_set`, `cpu_fallback_op_branch_set`, `cpu_fallback_file_set`, `cpu_fallback_symbol_set` — grouped `CPU_FALLBACK_FREEZE_RULES`, never baselined — and `test/test_p3a_boundary_rules.py`). Any exception requires a separate ADR + explicit user approval + an intentional whitelist/docs/test update; then add a `ModelSpec` to the harness so it gets swept automatically.

---

## 6. RTL and board verification (out of scope for this cleanup)

The software-stack cleanup provides the canonical host verification tiers (`ir`, `emulator`,
`mockplan`), the production C runtime/context/executor/scheduler host-mock suites (§4), the
adapter/contract/runtime suites (§4.1), the Phase 7 generator/loader/kernel/UAPI/runtime suites
(§4.2), the P10 guard consolidation and final closeout (§4.3), and the retained C mock
CommandRing 0-ULP proof (`test_plan_executor_serial.py`). No RTL/target files were modified, and
no board-level/hardware test is run or claimed; do not interpret passes from `ir`, `emulator`,
`mockplan`, or host-mock C probes as RTL cycle/timing evidence or as a board sign-off. The
project status and commit history are summarized in §2 and
[`software_stack_cleanup_audit.md`](software_stack_cleanup_audit.md).

For the production build/compile/bundle/preflight artifact workflow and board bring-up commands, see [`deployment_workflow.md`](deployment_workflow.md) and [`test/README.md`](../test/README.md).
