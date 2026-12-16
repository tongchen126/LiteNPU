# Verification Guide

LiteNPU targets **bit-exact equivalence** across the verification stack: for any supported operator and feature set, the Graph IR reference (`ir`), the independent v6 `GoldenTileEmulator` (`emulator`), and the v6 mechanical ExecutionPlan runtime (`mockplan`) should produce byte-identical quantized outputs (0 ULP, not a float tolerance). Phase 5 adds production C runtime/context/executor/scheduler host-mock verification paths (§4); RTL and board verification follow in later phases, with **final board verification planned for Phase 8** and not claimed by this document or any pre-Phase-8 test.

> **Phase 5 implementation status (implementation complete and independently verified PASS — `V-STATIC-P5` `build/refactor/verify/P5/static/report.md`, `V-SIM-P5` `build/refactor/verify/P5/sim/report.md`; ready for the Phase 5 commit — commit hash not claimed in docs; static-verification fixes from initial B-01..B-11/M-01..M-03 through post-rerun delta/final layout LOC splits/consolidation, doc/metric truthfulness, and latest compiler mixed-ONCHIP/DDR slot fallback + demo ONCHIP binding fixes applied in the working tree):** Phase 5 implements the production v6 runtime execution path in `driver/`: mechanical serial `ExecutionPlan` executor, runner sync/async/batch/baking/static descriptors, public `litenpu_context_*` execution contexts (session as 1-context sugar), immutable shared model-owned BOs and per-context workspace admission/isolation, BO pin/free `LITENPU_ERR_BUSY` lifecycle, exact workspace range sync, fused FP32 input layout+quant/output dequant+layout staging, per-core ONCHIP affinity/reservation/binding/reclaim, explicit pool/config/registry interfaces, and scheduler deferred cancel/priority/cap/reset/watchdog wiring. The static-verification fix set (initial B-01..B-11/M-01..M-03 plus post-rerun delta fixes B-05/B-06/C-BLOCK-1/docs-metric plus final layout LOC splits/consolidation (`FIX_LAYOUT_LOC`/`FIX_CPU_FALLBACK_LOC`/`FIX_LAYOUT_RESIDUAL`), doc/metric truthfulness fixes, and latest compiler mixed-ONCHIP/DDR slot fallback + demo ONCHIP binding fixes; see `build/refactor/P5/FIX_*/report.md`, with prior read-only static rerun reports under `build/refactor/verify/P5/static/rerun/` for earlier snapshots) is in the current working tree, which has **79 root `test/test_*.py` files**. Independent final verification is **PASS**: `V-STATIC-P5` (`build/refactor/verify/P5/static/report.md`) and `V-SIM-P5` (`build/refactor/verify/P5/sim/report.md`); ready for the Phase 5 commit — commit hash not claimed in docs. Targeted implementation-local test logs exist under `build/refactor/P5/` as implementation evidence.
>
> **Phase 4 historical baseline (recorded at Phase 4 exit):** Phase 0/1/2/3A/3B were committed (`899b0ec`/`126679b`/`1b68961`/`1cbdef5`/`3696a2a`). The Phase 4 v6-only compiler/loader implementation was independently verified at Phase 4 exit: `V-STATIC-P4` PASS (`build/refactor/verify/P4/static/report_r2.md`, original `report.md`) and `V-SIM-P4` PASS (`build/refactor/verify/P4/sim/report_r2.md` and `report_r3.md`, original `report.md`; full 41/41 3-tier sweep, required-5/W4 proxies, C mock CommandRing 0-ULP, plan budget, build matrix; 63 test files, one documented opt-in skip; no board tests/no large `migen.sim`). Those reports cover the Phase 4 tree only, not Phase 5 changes. The reusable host harness registers exactly three canonical tiers: **`ir`**, **`emulator`**, and **`mockplan`**; all operate on v6-only packages (v4/v5/unknown cleanly rejected with `LITENPU_ERR_BAD_ABI`). Former hardware/software harness tiers were removed. Clean-build bitstreams and `.pkg.bin` packages have no compatibility with pre-3B artifacts.

This guide covers the canonical host verification tiers, the Phase 5 runtime/mock verification paths, how the [model-matrix suite](../test/model_matrix/README.md) fits in, and the boundary before Phase 8 board verification.

---

## 1. Verification tiers

| Tier | What runs | Requires | Cost | Best for |
|---|---|---|---|---|
| `ir` | Pure-Python Graph IR evaluator (`evaluate_graph_ir`) | Python + ONNX | seconds | Golden reference for all other tiers |
| `emulator` | `GoldenTileEmulator` — clean-room v6 package reader/executor (`compiler/emulator.py`; bytes-only API) | Python | seconds–minutes | v6 package/oracle checks, lowering bugs, feature gating |
| `mockplan` | v6 mechanical ExecutionPlan mock/host runtime (`test/harness/mock_plan_runtime.py`: LCP2/OpRecord/V6IoRecord, real 64B templates/relocs/tile-loop) | Python | seconds–minutes | Full v6 plan emission/execution contract checks, required/W4 proxies, relocation and mock stage replay |

- **`mockplan` scope caveat:** the `mockplan` tier is the v6 mechanical ExecutionPlan mock/host runtime. It is not the host C backend/runtime; the Phase 5 C runtime path is covered separately by host C probes over opt-in `mock://` (§4). `mockplan` implements full CPU/layout opcode coverage including `CONV_TRANSPOSE2D`, `RESIZE_BILINEAR`, `GROUPNORM`, `WHERE_SELECT`, `PRELU`, and standalone `QUANTIZE_INPUT`/`DEQUANTIZE_OUTPUT`; truly unknown/unsupported opcodes fail loudly (`MockPlanUnsupportedError`) rather than silently skipping. Required model-matrix proxies (`resnet18`, `mobilenetv3_small`, `bert_base`, `vit_b16`, `yolov8n_w4`) and W4 proxies passed 3-tier 0-ULP in Phase 4 implementation logs, and the **full 41-row catalog 3-tier sweep passed 41/41 (failed_models=0, checked_bytes=37404, 0-ULP)** in `build/refactor/P4/WP5C/full/report.json`; independent verification passed at Phase 4 exit (`V-STATIC-P4` zero remaining defects `build/refactor/verify/P4/static/report_r2.md`; `V-SIM-P4` PASS `build/refactor/verify/P4/sim/report_r2.md`/`report_r3.md`; historical Phase 4 record only; no commit hash claimed here). Phase 5 is independently verified PASS (`V-STATIC-P5` `build/refactor/verify/P5/static/report.md`; `V-SIM-P5` `build/refactor/verify/P5/sim/report.md`; ready for the Phase 5 commit — commit hash not claimed in docs). Its stage/wave replay is deterministic mock replay, not a hardware overlap or pipelining claim (`mock_only=True`, `hardware_overlap_measured=False`).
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

# Build host driver libraries (production and opt-in mock backend)
make -C driver OUT_DIR="${LITENPU_BUILD_DIR:-build}/driver" all
make -C driver OUT_DIR="${LITENPU_BUILD_DIR:-build}/driver_mock" \
  LITENPU_ENABLE_MOCK_BACKEND=1 all
```

All outputs (models, packages, logs, JSON reports) go under `$LITENPU_BUILD_DIR` (default `build/`); the verifier never modifies `--hw-dir`.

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

## 4. Phase 5 runtime and host-mock verification (implementation complete; independently verified PASS — `build/refactor/verify/P5/static/report.md`, `build/refactor/verify/P5/sim/report.md`)

The Phase 5 production C runtime executes compiler-emitted v6 plans through the serial
`ExecutionPlan` executor (`driver/common/litenpu_executor.c`), runner
(`driver/common/litenpu_runner.c`) and user-tensor boundary (`litenpu_session_io.c`), runtime
model/workspace foundation (`driver/common/litenpu_runtime.c`), context API
(`driver/common/litenpu_context.c`), range-sync module (`driver/common/litenpu_range_sync.c`),
approved pure layout/layout-quantization modules (`driver/common/litenpu_layout.c`,
`litenpu_layout_f32.c`, `litenpu_layout_runtime.c`, helper module `litenpu_layout_view.c`;
declarations only in `litenpu_layout.h`/`litenpu_layout_view.h`), runtime capability/diagnostic
matrix (`litenpu_runtime_diag.c`), explicit pool/config modules (`litenpu_pool.c`,
`litenpu_runtime_config.h`), and scheduler/BO pin lifecycle (`driver/common/litenpu_scheduler.c`,
`litenpu_scheduler_wait.c`, `litenpu_bo.c`). All non-legacy runtime layout/stride/tail/weight/
tile/group transforms and geometry derivation are delegated to approved `lp_layout_*` helpers;
`litenpu_session_io.c` remains the sole user-tensor boundary. **Explicit exclusion**: legacy
`litenpu_cmd_builder.c`/`litenpu_cmd_builder_ops.c` descriptor emitter still contains layout/stride
arithmetic but is frozen for Phase 6 removal; §5.7 raw grep 22/31 modules is informational only.
These paths are
verified on the host using fresh C probes compiled against current-tree `driver/` sources, the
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
  capacity; public `litenpu_load_diag_t` via `_ex` APIs/`litenpu_model_get_load_diag()`; cumulative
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
  rollback, scheduler ONCHIP accept/reject/pin, core-reset reclaim with manually pinned
  preservation, and two-context same-core 0-ULP execution.
* **`test/test_mixed_onchip_slot_fallback.py`** — compiler mixed ONCHIP/DDR slot-4 policy:
  representative CNN with arena capacity deterministically falls back to all-DDR
  (`total_onchip_bytes == 0`, truthful `arena_plan` diagnostics, no mixed ONCHIP/non-ONCHIP slot
  layouts, 0-ULP vs GraphIR and identical all-DDR compile); pure all-ONCHIP MLP is preserved
  (exclusively ONCHIP slot 4, nonzero `total_onchip_bytes`, 0-ULP).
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
  comment-stripped static hand-layout pattern guards across runner/runner_rows/liveness/
  cpu_fallback*/cpu_step*, required approved helper calls per module, and wrapper-body delegation
  checks for direct-prepare/prepack/liveness; legacy `litenpu_cmd_builder*.c` is explicitly
  excluded Phase 6 removal scope.

Related Phase 5 implementation tests/updates also exercise fused layout+FP32 quantization/output
dequantization (`test/test_layout_rows_copy.py`, session layout tests), compiler mixed ONCHIP/DDR
slot-4 deterministic all-DDR fallback and pure all-ONCHIP preservation
(`test/test_mixed_onchip_slot_fallback.py`), weight/epilogue packer
parity (`test/test_weight_pack_parity.py`), multi-output/endpoint paths
(`test/test_multi_output_e2e.py`), layout-only `LITENPU_FALLBACK_DISABLED` acceptance and genuine
CPU-operator rejection (`test/test_runtime_capabilities.py`), and the migrated v4/ExecuTorch
runtime suite where `test/test_v4_executorch_aot_and_runtime.py::test_07_real_et_venv_export_and_runner_0ulp`
now asserts positive delegated `q_pte` (`fallback_policy='disabled'`, layout-only
Flatten/`COPY_STRIDED`) execution alongside `q_auto_pte` (FALLBACK_CLASSIFY resolution;
implementation evidence under `build/refactor/P5/FALLBACK_CLASSIFY/` and
`build/refactor/P5/MIGRATE_ET/`). Implementation-local logs live under `build/refactor/P5/`
as implementation evidence; independent final verification is PASS (`V-STATIC-P5`
`build/refactor/verify/P5/static/report.md`; `V-SIM-P5` `build/refactor/verify/P5/sim/report.md`).

**Scope and non-claims for this phase:**

* Host/mock verification only (no board-level tests before Phase 8 `V-HW-FINAL`). `mock://` is a
  test-only opt-in build; production bundles still target `npu://` / `baremetal://`.
* Execution is serial declared-order with no hardware overlap/pipelining claim; `engine_id` is
  classification metadata only and `pipe_depth > 0` remains deterministically unsupported on ABI
  v3.
* The current production runner exposes one workspace slot, so per-context/session async is
  limited to one in-flight pure-HW single-segment request (non-pure-HW plans use sync fallback in
  the async slot); concurrency comes from multiple contexts.
* ONCHIP limitations remain explicit: the compiler emits ONCHIP allocations only when slot 4 can be exclusively ONCHIP and otherwise
  falls back deterministically to all-DDR (`total_onchip_bytes=0`, preserving pure all-ONCHIP
  plans), `layout_normalize` final-plan validation rejects mixed/multiple ONCHIP slots, and the
  runtime enforces the B-06 single-slot-space invariant (mixed ONCHIP/DDR slots, multiple ONCHIP
  slots, and model-owned ONCHIP slots are rejected deterministically); the demo `mlp_gemm_chain`
  binds its ONCHIP intermediate BO to space 7 and checks binding errors; ONCHIP allocation is high-water/non-LIFO (hole reuse requires the
  higher reservation to be freed or the core to reset); core reset invalidates a still-live idle
  context's reclaimed ONCHIP workspace BO and its bindings fail deterministically (destroy/
  recreate it; BO metadata generation + scheduler binding `onchip_generation` checks isolate a new
  context reusing the slot); public context ONCHIP
  OOM diagnostics are reconstructed post-rollback from model slot metadata/device availability
  rather than forwarding the exact internal workspace diagnostic; kernel ONCHIP space-7
  binding/UAPI and kernel batch coherent-IO/group-fence semantics remain Phase 7 work.
* Kernel-backend destroy limitation: `litenpu_soft_reset_core()`/`litenpu_device_reset()` return
  `LITENPU_ERR_UNSUPPORTED_OP` (`driver/common/litenpu_bo.c:745-764,854-875`), so a kernel fence
  that never completes and only returns `LITENPU_ERR_HAL_TIMEOUT` can leave runner/session/context
  destroy waiting without a bound (no use-after-free; host/mock/bare-metal paths retire via
  watchdog/reset/drain). See `docs/api_software.md` §3.6/§8.5.
* The former layout-only `COPY_STRIDED` disabled-policy ExecuTorch issue is resolved by
  FALLBACK_CLASSIFY and covered by the positive `q_pte` assertion noted above (no longer an
  outstanding caveat).

---

## 5. Adding a new model or operator

1. Add the architecture proxy and catalog entry in `test/model_matrix/` (see its README).
2. Run `python3 test/model_matrix/run_matrix.py --models <name> --tiers ir,emulator,mockplan` and adjust the graph until required features match and no compute layer falls back; `mockplan` covers full CPU/layout opcodes, while truly unknown/unsupported opcodes fail loudly rather than silently skipping.
3. Also validate the proxy through the direct harness if needed: `python3 test/verify_harness.py --tiers ir,emulator,mockplan --models <name>`.
4. Update `docs/feature_compatibility_matrix.md` (and `docs/performance_estimation.md` if canonical MACs/weights changed).
5. For a new operator, extend `compiler/onnx_frontend/`, implement the RTL/CPU path, and add a `ModelSpec` to the harness so it gets swept automatically.

---

## 6. RTL and board verification (later phases)

The current Phase 5 working tree provides the canonical host verification tiers (`ir`, `emulator`,
`mockplan`), the Phase 5 production C runtime/context/executor/scheduler host-mock suites (§4),
and the retained C mock CommandRing 0-ULP proof (`test_plan_executor_serial.py`). Static fixes
(initial + post-rerun delta + final layout LOC splits/consolidation, doc/metric truthfulness, and
latest compiler mixed-ONCHIP/DDR slot fallback + demo ONCHIP binding fixes) are applied in the working tree; Phase 5 is independently verified PASS (`V-STATIC-P5`
`build/refactor/verify/P5/static/report.md`; `V-SIM-P5` `build/refactor/verify/P5/sim/report.md`; ready for the Phase 5 commit — commit hash not claimed in docs). RTL and physical-board verification are added in
later phases, with **final board verification planned for Phase 8**; no board-level test is run or
claimed before then. Do not interpret passes from `ir`, `emulator`, `mockplan`, or host-mock C
probes as RTL cycle/timing evidence or as a completed board sign-off.

For the production build/compile/bundle/preflight artifact workflow and board bring-up commands, see [`deployment_workflow.md`](deployment_workflow.md) and [`test/README.md`](../test/README.md).
