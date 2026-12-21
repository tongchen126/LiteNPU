# Model Deployment Workflow

This guide walks through taking a quantized ONNX model from compilation to a board-ready deployment bundle using LiteNPU's decoupled stages:

```text
board target  ──►  hardware artifacts   (fpga.bit, fpga.bin, bios.bin,
                                         pcie_boot_rom.bin, csr.csv, hw_manifest.json)
                         │
quantized ONNX ──►  litenpu_pkg.bin     (v6 ExecutionPlan + LCP2 constants/weights + IO records)
                         │
                         ▼
              deployment bundle  ──►  board (Linux/PCIe/bare-metal production flows)
```

Each stage only talks to the next through the LiteX output directory (`csr.csv`, `soc.json`) and `hw_manifest.json`—no stage imports another stage's Python modules.

> **Phase 3B clean-build note:** This tree has no backward compatibility with bitstreams or `.pkg.bin` packages produced before Phase 3B; rebuild hardware and models from this tree. Only canonical device URIs are accepted (`npu://` on Linux, `baremetal://` on bare-metal; test-only opt-in `mock://`). Retained production software assets are `software/include/litenpu_abi.h`, `software/include/litenpu_hal.h`, and the PCIe boot ROM source in `software/pcie_boot_rom/` (`litenpu.software.get_include_dir()` / `get_boot_rom_dir()`).

> **Current P9.S3 working-tree status (Phase 8 complete and committed at `b785924`; P9.S1, P9.S2 and P9.S3 implementations in the working tree: shared adapter pure IO helper, non-test model/MNIST/CSR helpers with test-harness/bench-fixture re-exports, public `derive_dtypes_for_features`, canonical 23-field `hw_config` manifest via `HW_CONFIG_MANIFEST_KEYS`/`serialize_hw_config_manifest` with mapping-driven loader (legacy manifest/CSR aliases preserved, unknown keys ignored, malformed inputs rejected), and both `production_test_import` baseline exceptions removed -> 22 baseline entries, boot-ROM HAL requantization reuse (`litenpu_requantize_scalar`) plus CSR-offset/ABI-macro/requant/boot-magic/BAR parity tests, `check_layers.py` PASS findings=98 baselined=98 non_baselined=0; Phase 9 P9.S3 complete in the working tree; Phase 9 exit and commit pending; no Phase 9 commit claimed; Phase 7 baseline independently verified PASS — `V-STATIC-P7` `build/refactor/verify/P7/static/report.md` and split reports under `build/refactor/verify/P7/static/`; `V-SIM-P7` `build/refactor/verify/P7/sim/report.md` and split reports under `build/refactor/verify/P7/sim/`: 169 fresh test-runs, 0 failures/errors/executed skips, 4 reused-with-hash suites in `.contract`; host-only verification — no board/hardware test performed, ORCH post-P7 hardware test pending/separate, board timing remains Phase 8 `V-HW-FINAL`; no Phase 7 commit hash claimed):** Phase 0/1/2/3A/3B are committed (`899b0ec`/`126679b`/`1b68961`/`1cbdef5`/`3696a2a`); Phase 5 is committed at `0e4b5da` and independently verified PASS (`V-STATIC-P5` `build/refactor/verify/P5/static/report.md`, `V-SIM-P5` `build/refactor/verify/P5/sim/report.md`); Phase 6 was independently verified PASS at its exit (`V-STATIC-P6` `build/refactor/verify/P6/static/report.md`, `V-SIM-P6` `build/refactor/verify/P6/sim/report.md`: 48 suite-runs/47 distinct modules, 350 test-runs/344 distinct tests, 0 failures/errors/skips; no Phase 6 commit hash claimed). Phase 7 implementation (retained in the committed tree) adds: generator structural invariants and dynamic capability features from `spec/plan_contract.json` with `align_semantics: metadata_only` (hardcoded `_HWD_FEATURE_NAMES` removed; generated Python/C artifacts refreshed; templates/golden unchanged); loader Option A production context (`lp_plan_validate_v6_package_ctx()`/`lp_pkg_load_and_validate_ctx()`) evaluating every template with generated full-config rules and deterministic error mapping while structural-only validation is available by clearing `LP_PLAN_VALIDATION_FLAG_CHECK_DESC_CONFIG`; compiler emitter final `evaluate_descriptor(check_config=True)` self-check (`EMITTED_DESCRIPTOR_CONTRACT`, emitted bytes unchanged) and read-only boot-ROM contract-parity tests; kernel table-driven generated full-config validator with the legacy lint exemption removed (`_KERNEL_LEGACY_OP_BRANCH_EXEMPTIONS` empty; 107-case/307-row Python/C/kernel/mock parity matrix, 301 mock rows + 6 documented uint8-caps overflow skips); kernel UAPI ABI v3 + graph-create v2 structural relocs and address-free TILE/OP_SET_BASE/OP_NOP_FENCE binding (v1 remains TILE-only/zero-reloc reject), `NPU_BATCH_SPREAD` removed/reserved-rejected (`-EOPNOTSUPP`; unknown `-EINVAL`), `GROUP_WAIT` mapped to `NPU_BATCH_GROUP_FENCE`, kernel graph handle cache/lifecycle (warm create once, destroy/stale invalidation, 0 leaks); MF-22 kernel inline fence/allocation reduction + exact/coalesced range `BO_SYNC` + `wait_seq`/IRQ/10 ms wait slice preserved and bounded W=4 runtime kernel batch group submission (one `submit_batch_ext`/one group wait per chunk, in-place workspace root grow keeps 3 root BOs, warm heap/BO alloc 0, 5-item 4+1 chunks, bounded staged cold allocations 3 calls/1280 B, serial W=1 fallback without `submit_batch_ext`); MF-23 backend batch scratch reuse (warm alloc 0), hash BO lookup (2048 BOs ~1.16–1.21 probes/lookup), zero-size `BO_SYNC` skip, per-BO lifecycle unchanged at 3 ioctls + 1 mmap (`BO_MAP` retained for UAPI-safe mmap offset, disclosed), runtime/session metrics/rollback; MF-24 baremetal range-aware cache with full-flush fallback (reference LiteX VexRiscv exposes no range D-cache APIs) and optional L2 range/`flush_l2_cache`; MF-25 demo/baremetal 64B stride/BO, range sync, L2 policy, POST gate and multi-IO fixes. Measured host/mock §5.7 targets: pure 1-seg 3 sync runs 13 ioctl-class (1 graph create+3 submit+3 wait+6 sync; baseline 15), hybrid 3-seg 3 runs 39 (3+9+9+18; baseline 45), 3-item batch cold core 9 / warm 8; real-backend cold total 19 includes disclosed one-time workspace-slice grow (+10: 3 `BO_CREATE`+3 `BO_MAP`+3 `BO_DESTROY`+1 `QUERY_DEVICE`, 3 mmap; warm <=9) and one-time backend heap allocations (`backend_heap_alloc=6`: pre-P7.S1 historical 5 `graph_create` temp arrays + 1 batch scratch (P7.S1 removed graph-create temp arrays); warm 0); model BOs 3 shared across contexts (delta 0), workspace 3 roots/context, 0 leaks, explicit range `BO_SYNC` (0 full-BO/zero-size sentinel); board timing remains Phase 8 `V-HW-FINAL`. The tree has **117 root `test/test_*.py` files** (13 Phase 7 suites, 11 later performance/hardening suites, 2 Phase 2 validator/loader suites, and the P8.S7/P8.S8 `test_operator_registry.py` operator-registry parity/manual-mirror suite listed in `test/README.md`); `test/test_v4_mf01_runner_baking.py` has a minimal test-only correction for direct-BO binding-setup `OP_SET_BASE` mock cycles (0-ULP/stats assertions unchanged; fresh PASS in `V-SIM-P7` runtime-cache, superseding the earlier W6 log). Split-verification evidence registry: `build/refactor/P7/EVIDENCE_REGISTRY.md`. Per user directive, `doc/` was left untouched and excluded from this docs pass. Host-only verification performed no board/hardware test (ORCH post-P7 hardware test pending/separate). Deployment/model-compile implications: production model load validates every template with the target hardware context (full-config gate), package ABI stays v6-only, and kernel UAPI ABI v3 requires matching kernel/userspace headers rebuilt from this tree.
>
> **Phase 5 historical baseline (committed at `0e4b5da`; independently verified PASS — `V-STATIC-P5` `build/refactor/verify/P5/static/report.md`, `V-SIM-P5` `build/refactor/verify/P5/sim/report.md`):** Phase 5 implements the production v6 runtime execution path in `driver/`: mechanical serial `ExecutionPlan` executor over real 64-byte `HWTileDesc` templates and the default `CommandRing`, runner sync/async/batch/baking/static-descriptor execution, public `litenpu_context_*` contexts (session as 1-context sugar), shared immutable model-owned BOs, per-context workspace admission/isolation with public load diagnostics (`litenpu_load_diag_t`) and per-core ONCHIP affinity/reservation/binding/reclaim plus BO metadata generation/binding `onchip_generation` reset isolation, BO pin/free `BUSY` lifecycle and safe destroy lifetime, exact range sync, fused FP32 input layout+quantization/output dequant+layout staging via approved pure layout modules (`litenpu_layout.c`/`litenpu_layout_f32.c`/`litenpu_layout_runtime.c` + `litenpu_layout_view.c` helper, `litenpu_exec_io.c` user-tensor boundary in the split execution core), exact `DMA_COHERENT_IO` external-output publish-sync skip semantics, explicit pool/config/registry interfaces (`litenpu_pool.c`, `litenpu_runtime_config.h`), and FALLBACK_CLASSIFY layout-only fallback separation. Public execution APIs no longer return a generic `-9 LITENPU_ERR_UNSUPPORTED_OP`; `-9` remains only for genuinely unsupported features/capability gates (e.g. `tile_loop.pipe_depth > 0`, `COMPACT_ROWS`, `LITENPU_BATCH_FLAG_SPREAD`, direct runner async on non-pure-HW plans). Phase 4 historical record: the v6-only compiler/loader implementation was independently verified at Phase 4 exit (`V-STATIC-P4`/`V-SIM-P4` reports under `build/refactor/verify/P4/`; full 41/41 3-tier sweep, 63 test files, one documented opt-in skip) — that covers the Phase 4 tree only. `mockplan` remains the v6 mechanical ExecutionPlan mock/host runtime, not the host C runtime; truly unknown/unsupported opcodes fail loudly.

> **P8.S9 docs/index closure (committed at `b785924`):** P8.S1–P8.S9 implementation stages were completed and committed at `b785924`; P8.S9 docs/index closure reconciles all tracked docs/README/AGENTS with the single operator-metadata source `spec/ops.json` + 9 generated artifacts (`GENERATED_RELS=9`) queried via thin pure-query `compiler/operators.py` (32 canonical ops/33 `OpType.__members__` with `SOFTMAX -> SOFTMAX_FP32`; 86 detailed ONNX ops; `DequantizeLinear` sole `dispatch=false` exception with `dispatch_note`, handled by the `OnnxFrontendContext` prepass/constant-expression path and no `_NODE_DISPATCH` handler), the zero-baseline `operator_metadata_manual_mirror` guard (`OPERATOR_METADATA_RULES`, exact 7 `OPERATOR_METADATA_EXEMPT_SYMBOLS`, spec-derived `BOUNDARY_PASS_LAYER_OPS` not exempt, descriptor-opcode aliases `LITENPU_OP_SET_BASE`/`LITENPU_OP_NOP_FENCE`), the frozen C CPU fallback surface (30 / 27 / 30 / 28 / 6) with new-operator intake only via `compiler/onnx_frontend/` + `compiler/passes/*` composing existing primitives, and the P5/P6 fixed header matrix (five execution-core owner `.c` files, opaque `litenpu_exec_core.h`, declaration-only `litenpu_exec_core_internal.h`/`litenpu_runner_internal.h`/`litenpu_plan_validator_internal.h`, owner-only layout `litenpu_model_internal.h` (`litenpu_model.c` only), owner-only private headers), runtime caller-allocated complete types in `litenpu_runtime.h` with narrow accessor/mutator-only access, single per-core error/diag owner policy, P5–P8 ownership guards/scanners in `tools/check_layers.py`, `tools/ownership_metrics.py --stage <id>` grammar (legal IDs exactly `P5.S2`/`P5.S3`/`P5.S4`/`P5`, `P6.S1`/`P6.S2`/`P6.S3`/`P6.S4`/`P6`, `P7.S1`/`P7.S2`/`P7.S3`/`P7`, `P8.S1`–`P8.S9`/`P8`, `P10.S1`/`P10.S2`/`P10`; `P5.S1`/unknown exits rc=2; threshold failure still writes JSON and exits rc=1; 15-key active set at `P8.S8`/`P8.S9`/`P8`/`P10.S1`/`P10.S2`/`P10`), and `test/test_ownership_rules.py` + `test/test_operator_registry.py` indexes. Explicit non-goals/deferred (future independent ADR under `doc/adr/` + explicit user approval required): operator recipe split (`compiler/ops/*`, OE2), generic versioned `OpRecord`/`ComputePayload` envelope or schema bump (OE1), L3/L4 new hardware-primitive governance (OE3), dynamic plugins/hooks/callback tables or function-pointer dispatch, new `LITENPU_OP_*`/C CPU fallback ops, and opaque runtime creation APIs/mandatory heap allocation. P8.S9 changes docs only (no production/tools/tests/spec/generated/RTL/targets/v6 schema or ABI changes) and cleans stale current-state references; Phase 8 was committed at `b785924`; Phase 9 P9.S1, P9.S2 and P9.S3 implementations are complete in the working tree (Phase 9 exit V-STATIC-P9/V-SIM-P9/PERF-P9 and commit pending; no Phase 9 commit claimed).

## Prerequisites

- An active Python venv with the LiteX ecosystem installed (`litex`, `litedram`, `litex-boards`, and `pythondata-*`). See [Getting started](../README.md#getting-started).
- `source env.sh` from the repo root so outputs land under `${LITENPU_BUILD_DIR:-build}`.
- Your vendor FPGA toolchain on `PATH` (or configured via its env vars) for bitstream synthesis, or use `--no-compile-gateware` to elaborate only.
- A RISC-V GCC toolchain on `PATH` for building the LiteX BIOS, bare-metal demos/firmware, and the PCIe boot ROM.

*(Substitute `$TARGET`, `$UART_PORT`, and `$JTAG_CABLE` for your board below, for example `TARGET=targets/rk_xcku5p_litenpu_baremetal.py`, `UART_PORT=<serial-device>`, and `JTAG_CABLE=ft2232`.)*

---

## 1. Pick your hardware features

`--features` is baked into the bitstream at synthesis time. Pick the smallest preset that covers your model family (see [`feature_compatibility_matrix.md`](feature_compatibility_matrix.md)):

```sh
export FEATURES=CNN          # CORE_BASE | POINTWISE | SPATIAL2D | CNN | SEQ_TF | VIT | CNN+LOWBIT | SEQ_TF+LOWBIT | FULL
export TILE_ARGS="--tile-m 16 --tile-n 16 --tile-k 16 --simd-k 8 --lanes-n 8"
```

Changing `--features` later requires a new bitstream, whereas swapping models does not.

---

## 2. Build hardware artifacts

`deploy/build_hw.py` runs a board target (or packages an existing SoC build) and outputs the bitstream, ROM BIOS, optional production PCIe boot ROM, CSR metadata, and `hw_manifest.json`:

```sh
source env.sh

python3 deploy/build_hw.py \
  --target "$TARGET" \
  --output-dir build/hw/my_board \
  --features "$FEATURES" \
  $TILE_ARGS
```

Common variations:

```sh
# Elaborate SoC + compile BIOS without Vivado synthesis (fast sanity check)
python3 deploy/build_hw.py --target "$TARGET" --output-dir build/hw/my_board \
  --features "$FEATURES" --no-compile-gateware

# Package an existing LiteX SoC build instead of rebuilding gateware
python3 deploy/build_hw.py --soc-dir build/soc --output-dir build/hw/my_board

# Optional: async NPU clock and on-chip activation scratchpad
python3 deploy/build_hw.py --target "$TARGET" --output-dir build/hw/my_board \
  --features "$FEATURES" --npu-clk-freq 125e6 --onchip-arena-kb 64
```

Key outputs:

| File | Purpose |
|---|---|
| `fpga.bit` | Volatile SRAM bitstream |
| `fpga.bin` | SPI-flash image (only flash when explicitly intended) |
| `bios.bin` | LiteX ROM BIOS |
| `pcie_boot_rom.bin` | Production PCIe boot ROM when built/present (`software/pcie_boot_rom/`) |
| `csr.csv` | CSR map + LiteNPU constants (tile geometry, feature mask, memory map) |
| `hw_manifest.json` | Machine-readable hardware config and file inventory |

Downstream tools read `litenpu_tile_m/n/k`, `simd_k`, `lanes_n`, `feature_mask`, `onchip_arena_bytes`, DMA offsets, and clocks straight from `csr.csv` / `hw_manifest.json`—never hardcode them. New `hw_manifest.json` / `bundle_manifest.json` `hw_config` blocks are the canonical 23 `HardwareConfig` fields emitted by `serialize_hw_config_manifest()` (`HW_CONFIG_MANIFEST_KEYS` in `common.py`); `load_hw_config_from_dir()` also accepts legacy manifest aliases and `csr.csv` constants, ignores unknown `hw_config` keys, and raises on malformed values.

---

## 3. Compile the model

Your input should be a statically quantized ONNX graph (INT8/UINT8 QDQ/QAT, or W4A8 `MatMulNBits`/group-quant). Compile it against `--hw-dir` so it inherits the bitstream's exact tile geometry and feature mask:

```sh
python3 compiler/cli.py \
  --model path/to/model_int8_qdq.onnx \
  --hw-dir build/hw/my_board \
  --output build/models/model.pkg.bin \
  --meta-json build/models/model.meta.json
```

Check the compiler summary for `required_features`, HW vs. CPU layer counts, arena bytes, and logical/padded MACs. The compiler emitter runs a final full-config `evaluate_descriptor(check_config=True)` self-check over every emitted template (`EMITTED_DESCRIPTOR_CONTRACT` on failure; emitted bytes unchanged). If a package needs features missing from the bitstream, the runtime rejects it at load time; production load uses loader Option A context/full-config template evaluation (structural-only validation is selected by clearing `LP_PLAN_VALIDATION_FLAG_CHECK_DESC_CONFIG`), and descriptor `operand.align` is metadata-only.

Quick pre-hardware checks using the canonical v6 harness tiers (`ir`, `emulator`, and `mockplan` — the v6 mechanical ExecutionPlan mock/host runtime covering LCP2/OpRecord/V6IoRecord, real 64B templates/relocs/tile-loop, and full CPU/layout opcode coverage with mock-only labels; not a host C backend, and truly unknown/unsupported opcodes fail loudly):

```sh
python3 test/verify_harness.py \
  --models micro_gemm_odd_m1 \
  --tiers ir,emulator,mockplan \
  --distributions uniform,boundary \
  --work-dir build/harness_mockplan
```

Phase 5 production C runtime/mock checks (host-only; opt-in `mock://` backend, real v6 package fixtures and real `HWTileDesc`/`CommandRing` mock path). These targeted runtime tests were aggregated in the independent `V-SIM-P5` PASS (`build/refactor/verify/P5/sim/report.md`; Phase 5 committed at `0e4b5da`). Phase 6 added 11 host-only suites (adapters >16 IO, capability/partitioner rules, three-way consistency, generated descriptor contract, lint rules, quant/layout parity, CPU-fallback packed weights, HW im2col prepass, grouped im2col parity, allocation reuse, direct-IO zero-copy; see `test/README.md` and `docs/verification_guide.md` §4.1), independently verified PASS at Phase 6 exit by `V-STATIC-P6` (`build/refactor/verify/P6/static/report.md`) and `V-SIM-P6` (`build/refactor/verify/P6/sim/report.md`: 48 suite-runs/47 distinct modules, 350 test-runs/344 distinct tests, 0 failures/errors/skips). Phase 7 adds 13 host-only suites (generator/loader/emitter/boot-ROM contract, kernel table-driven parity, UAPI v3 graph-create v2 reloc/OP_SET_BASE/NOP binding, batch flags/SPREAD removal/GROUP_WAIT mapping, kernel graph cache, MF-22 kernel queue/batch group submission, MF-23 backend/runtime session metrics, MF-24 baremetal range cache, MF-25 demo/baremetal; current tree 117 root `test/test_*.py` total = 13 Phase 7 + 11 later performance/hardening suites + 2 Phase 2 validator/loader suites + P8.S7/P8.S8 operator-registry parity/manual-mirror suite). Phase 7 implementation in the working tree was independently verified PASS (host-only: `V-STATIC-P7` `build/refactor/verify/P7/static/report.md`; `V-SIM-P7` `build/refactor/verify/P7/sim/report.md`: 169 fresh test-runs, 0 failures/errors/executed skips, 4 reused-with-hash suites; no Phase 7 commit hash claimed; no board/hardware test performed, ORCH post-P7 hardware test pending/separate; split reuse map `build/refactor/P7/EVIDENCE_REGISTRY.md`):

```sh
make -C driver OUT_DIR="${LITENPU_BUILD_DIR:-build}/driver_mock" \
  LITENPU_ENABLE_MOCK_BACKEND=1 all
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

python3 -m unittest \
  test.test_adapter_io_limits test.test_cpu_fallback_packed_weights \
  test.test_descriptor_contract_gen test.test_grouped_im2col_plan_parity \
  test.test_hw_im2col_prepass test.test_partitioner_capability_rules \
  test.test_phase6_lint_rules test.test_phase6_three_way_consistency \
  test.test_quant_layout_parity test.test_runtime_alloc_reuse \
  test.test_runtime_direct_io_zero_copy -v

# Phase 7 host-only suites (independently verified PASS: build/refactor/verify/P7/static/report.md, build/refactor/verify/P7/sim/report.md)
python3 -m unittest \
  test.test_boot_rom_contract_parity test.test_emitter_full_config_gate \
  test.test_loader_validation_context test.test_kernel_validator_parity_matrix \
  test.test_kernel_graph_reloc_binding test.test_kernel_graph_cache \
  test.test_batch_flags_spread_group test.test_batch_group_submission \
  test.test_mf22_kernel_queue test.test_mf23_backend_kernel \
  test.test_mf23_runtime_session test.test_baremetal_range_cache \
  test.test_baremetal_demo_mf25 -v

python3 tools/gen_contracts.py --check
# check_layers enforces OWNERSHIP_RULES including single_error_diag_owner_failures (P5.S4) and validator_submodule_ownership (P8.S4)
python3 tools/check_layers.py
python3 tools/ownership_metrics.py --stage P5.S4 --out build/refactor/swstack2/P5/S4/static/ownership_metrics.json
python3 tools/ownership_metrics.py --stage P5 --out build/refactor/swstack2/P5/static/ownership_metrics.json
# P6.S1 runner-split, P6.S2 runtime/runner field thresholds + runtime accessor contract,
# P6.S3 runtime probe migration/probe-guard metric, and P6.S4 final representative call-chain audit
python3 tools/ownership_metrics.py --stage P6.S1 --out build/refactor/swstack2/P6/S1/static/ownership_metrics.json
python3 tools/ownership_metrics.py --stage P6.S2 --out build/refactor/swstack2/P6/S2/static/ownership_metrics.json
python3 tools/ownership_metrics.py --stage P6.S3 --out build/refactor/swstack2/P6/S3/static/ownership_metrics.json
python3 tools/ownership_metrics.py --stage P6.S4 --out build/refactor/swstack2/P6/S4/static/ownership_metrics.json
python3 tools/ownership_metrics.py --stage P6 --out build/refactor/swstack2/P6/static/ownership_metrics.json
# P7.S1 shared reloc/binding authority, P7.S2 kernel/userspace scheduler boundary, and P7.S3 kernel graph single owner
python3 tools/ownership_metrics.py --stage P7.S1 --out build/refactor/swstack2/P7/S1/static/ownership_metrics.json
python3 tools/ownership_metrics.py --stage P7.S2 --out build/refactor/swstack2/P7/S2/static/ownership_metrics.json
python3 tools/ownership_metrics.py --stage P7.S3 --out build/refactor/swstack2/P7/S3/static/ownership_metrics.json
python3 tools/ownership_metrics.py --stage P7 --out build/refactor/swstack2/P7/static/ownership_metrics.json
# P8.S4 validator submodule ownership, P8.S7 operator registry parity metric, P8.S8 manual-mirror guard metric activation (P8/P10 fully active 15-key set)
python3 tools/ownership_metrics.py --stage P8.S4 --out build/refactor/swstack2/P8/S4/static/ownership_metrics.json
python3 tools/ownership_metrics.py --stage P8.S7 --out build/refactor/swstack2/P8/S7/static/ownership_metrics.json
python3 tools/ownership_metrics.py --stage P8.S8 --out build/refactor/swstack2/P8/S8/static/ownership_metrics.json
python3 tools/ownership_metrics.py --stage P8.S9 --out build/refactor/swstack2/P8/S9/static/ownership_metrics.json
```

`--stage P6.S2` keeps the P5/P6.S1 active metric keys/thresholds and activates the
runtime/runner/executor/liveness/layout/plan_cache/bo/backend/cmd_builder/cpu_fallback/diag_* owner-group private-field guards (P7.S2 activates scheduler/kernel_core/kernel_bus groups and kernel-restricted device/core-state/session/context fields, clearing scheduler pending_legacy)
(`cross_layer_private_field_accesses=0`, `ownership_include_direction=0`) plus the informational
`metrics.runtime_caller_allocated_contract_failures` check: the complete caller-allocated
`litenpu_rt_sync_state_t`/`litenpu_rt_model_t`/`litenpu_rt_workspace_t` definitions remain in
the shared internal `litenpu_runtime.h`, non-owners must use the 88 narrow accessor/mutator
APIs implemented by the `runtime` owner (`litenpu_runtime.c`/`litenpu_runtime_diag.c`), and
runner scratch layout/kernel batch state/static-profile capacity have explicit single definitions
(`litenpu_runner_scratch_layout_calc()` + compile-time worst-case assertions, dedicated
`batch_state`, no silent capacity reduction). `--stage P6.S3` adds the active
`runtime_probe_direct_field_accesses=0` threshold after completing the runtime/workspace/
model/sync test-probe migration: embedded C harness strings in `test/test_*.py` and
`test/profiling/**/*.py` are scanned by `runtime_probe_direct_field_access` (only the guard's
synthetic-fixture suite `test/test_ownership_rules.py` is exempt) while full-type stack/static
allocation, accessor calls, and `litenpu_rt_workspace_cfg_t::sync_state` assignment remain
allowed; runtime/workspace `pending_legacy=[]`, `cross_layer_private_field_accesses=0`, and
`ownership_include_direction=0`. P6.S2 active keys/thresholds stay unchanged. `--stage P6.S4`/`--stage P6`
enforce the same 9-key P6 active set and final representative call-chain audit:
`call_chain_max_hops<=3` (recorded baseline 3), `direct_bypass_calls=0`, all 12 representative
`call_chains[].complete=true` (public Context/Session -> Tier1 execution core -> Tier2
runner/executor/scheduler/runtime helpers -> Tier3 `backend_ops`/backend leaf), and representative
`unresolved_calls=[]`; selected-chain unresolved non-ops/external symbols record `unresolved_calls`
and fail `call_chain_incomplete:<entry>`, while non-representative auxiliary unknown symbols remain
informational only. `tools/check_layers.py` resolves header-defined helpers, calls in
conditions/parentheses, and skips indirect function-pointer calls; `ownership_forwarding_only_wrapper_findings()`
with `OWNERSHIP_MANIFEST["call_chain_forwarding_wrapper_allowlist"]` rejects new forwarding-only
wrappers on representative chains, and kernel graph handles are owned solely by the runner
(`litenpu_runner_kernel_graph_bind_request`/`commit_prepared`/`invalidate_active`; core/entry never
directly dereference `prepared_graph`/`kernel_graph_handle`).

**P7.S1 shared reloc/binding authority:** the freestanding helper `driver/common/litenpu_reloc_binding.c` + `driver/include/internal/litenpu_reloc_binding.h` (kernel shared subset `LITENPU_DRIVER_KERNEL_SHARED_SRCS`, `check_layers.py` owner group `reloc_binding`/shared-header/known-source registration and manifest `reloc_binding_helper`) is the single relocation/binding semantic implementation for width32 TILE field whitelist/field-space mapping, width64 address-free `OP_SET_BASE` resolution/payload-zero checks, base/offset/bias value resolution/template patching, bounds/span/address-fit checks, table validation, and per-space READ/WRITE/NO_SYNC derivation consuming generated `lp_hwd_*` contract constants. Kernel `npu_graph.c` still independently validates every user descriptor/reloc and derives `space_access_flags`; `npu_queue.c` derives binding sync flags from validated descriptor access; `backend_npu_dev.c` forwards raw canonical UAPI `npu_graph_reloc_v2`-layout relocs plus BO handle/offset only (no runtime->v2 dialect translation or READ/WRITE/NO_SYNC flag synthesis); validator, loader, runtime, scheduler, baremetal, and mock share the same helper. Kernel-mode plan graph production (`litenpu_executor.c` graph builder + runner-owned canonical reloc scratch in `litenpu_runner_kg.c`, bounded `template_count * 24 B` for kernel-ops width64 plans) populates canonical raw width64 UAPI relocations for every `OP_SET_BASE` descriptor with plan `ABS_BASE`/`BASE_PLUS_OFFSET` kind/delta preserved and strips the template address payload to address-free zero before graph-key CRC computation (stable warm cached handles); exact-capacity caller `static_desc_buf` allocates dedicated bounded create-time host reloc scratch (warm allocation 0, caller buffer never overflowed); runtime-relocated width32 TILE fields are not re-emitted (no double translation), base-reg/no-reloc plans carry zero relocations, and legacy scheduler `graph->relocs` is still rejected by the kernel backend. UAPI (`driver/kernel/include/uapi/litenpu.h`), v6 plan/schema/descriptor/reloc bytes, golden bytes, and RTL are unchanged. P7.S1 adds no new ownership metric keys (`tools/ownership_metrics.py --stage P7.S1` retains the 9-key P6 active set, rc=0, `threshold_failures=[]`); P7.S2 activates scheduler/kernel_core/kernel_bus field/include rules with `pending_legacy=[]` while keeping the same active set/thresholds, P7.S3 activates the 3 single-owner metrics (12-key P7.S3/P7 active set) and P8.S4 activates `validator_submodule_violations=0` (13-key active set), P8.S7 activates `operator_registry_parity_failures=0` (14-key active set), P8.S8 activates `operator_metadata_manual_mirror_findings=0` from the zero-baseline `operator_metadata_manual_mirror` mirror guard (15-key active set), and P8/P10 are fully active with that 15-key set. P7.S1 contract/static-authority/kernel-parity tests extend existing root suites and explicit probe compile lists include `litenpu_reloc_binding.c`; root test file count is now 117.

**P7.S2 kernel/userspace scheduler boundary:** `driver/kernel/core/npu_queue.c` no longer includes `litenpu_internal.h` or dereferences userspace scheduler/device state (`ldev->cores`/`deferred_queue`/`job_slots`/`reserved`/`retired_*`); kernel core uses the narrow scheduler lifecycle APIs (`litenpu_sched_default_timeout_ms`, `litenpu_sched_watchdog_poll`, `litenpu_sched_release_begin`/`release_fence_locked`/`release_finish`) plus `litenpu_get_core_caps`/`litenpu_get_num_cores`. Kernel-shared build inputs are explicit in `driver/sources.mk`: `LITENPU_DRIVER_KERNEL_SHARED_SRCS` (bo, reloc_binding, scheduler, scheduler_wait), `LITENPU_DRIVER_KERNEL_SHARED_HDRS` (`litenpu_internal.h`), and `LITENPU_DRIVER_KERNEL_SHARED_INTERNAL_HDRS` (19 explicit internal headers staged by `driver/kernel/Makefile`; no wildcard); `check_layers.py` `kernel_shared` manifest validates those lists, kernel core/bus direct includes use an explicit allowed-header list (forbidding `litenpu_internal.h`, scheduler-private, runner/session/context/exec/model headers), and `litenpu_scheduler_internal.h` is restricted to scheduler owner files. The ownership manifest registers kernel-restricted scheduler/device/core-state/deferred/job-slot and session/context handle fields with pointer edges (`npu_dev.ldev -> litenpu_device_t`) and activates `scheduler`/`kernel_core`/`kernel_bus` at P7.S2; `tools/architecture_baseline.json` was narrowed at P7.S2 (legacy `kernel_core_userspace_include` exception removed; P9.S1 later removed both `production_test_import` adapter/demo exceptions leaving 22 entries; current `check_layers.py` PASS findings=98 baselined=98 non_baselined=0). `tools/ownership_metrics.py --stage P7.S2` keeps the fixed 9-key P6 active metric set/thresholds unchanged, enforces kernel/scheduler private-field/include zero via the activated groups, and reports `pending_legacy=[]` (scheduler-owned pending cleared); `--stage P7.S1`/`--stage P7.S2` active semantics are unchanged (9-key set; P7 metrics populated informationally); P7.S3/P7 activate the 12-key set with `prepared_graph_cross_layer_ptrs=0`/`session_executor_direct_kops=0`/`graph_handle_owner_violations=0` and `pending_legacy=[]`. **P7.S3 kernel batch/fence/graph-handle single-owner boundary:** scheduler thin APIs `litenpu_sched_is_kernel_backend`, `litenpu_sched_kernel_batch_supported`, `litenpu_sched_submit_batch_ext`, and `litenpu_sched_wait_fence_ext` carry kernel batch/fence delegation (alongside `litenpu_sched_ensure_kernel_graph`/`litenpu_sched_kernel_graph_release`/`litenpu_sched_kernel_graph_release_handle`); `litenpu_exec_core.c` batch orchestration and `litenpu_session.c`/`litenpu_executor.c` contain no direct `litenpu_kernel_backend_ops_t`/`kops` references and no `prepared_graph`/`prepared_bindings`/`kernel_graph_handle` internal pointer use. The runner kg cache is the single graph-handle owner: `litenpu_kernel_graph_key_t`/`litenpu_kernel_graph_entry_t`/`kg_cache` live only in runner-owned `litenpu_runner.h`/`litenpu_runner_private.h`/`litenpu_runner*.c`; `litenpu_runner_kernel_graph_cache_prepare`/`litenpu_runner_kernel_graph_cache_commit`/`litenpu_runner_kernel_graph_cache_release_uncached` plus `bind_request`/`commit_prepared`/`invalidate_active` centralize cache/commit/invalidate/release (stateless executor uses `litenpu_runner_t *graph_cache_owner`, `litenpu_exec_build_hw_graph_cached` takes no caller handle, and `litenpu_runner_async_t` request fields remain runner-owned internal/test boundary only). `driver/backends/backend_npu_dev.c` dropped the residual `litenpu_runner.h` include and `driver/backends/linux_file_io.c` uses public `litenpu.h` instead of `litenpu_session.h`; backend include-direction rules are active at P7.S3 (P9.S1 later removed both `production_test_import` adapter/demo exceptions leaving 22 baseline entries; current `check_layers.py` PASS findings=98 baselined=98 non_baselined=0). `check_layers.py` registers rules `prepared_graph_cross_layer_ptr`, `session_executor_direct_kops`, and `graph_handle_owner_violation` in `OWNERSHIP_RULES`/`RULE_NAMES` (never baselined) plus manifest `kernel_graph_boundary` (activation P7.S3, owner runner); `tools/ownership_metrics.py --stage P7.S3`/`--stage P7` activates the 12-key metric set (9 P6 keys + `prepared_graph_cross_layer_ptrs=0`, `session_executor_direct_kops=0`, `graph_handle_owner_violations=0`, real scanner counts, no `null`), P7.S1/P7.S2 keep the 9-key active set with P7 counts populated informationally, and P8.S4 activates validator submodule ownership (`validator_submodule_violations=0`, 13-key active set), P8.S7 activates `operator_registry_parity_failures=0` (14-key active set), P8.S8 activates `operator_metadata_manual_mirror_findings=0` from the zero-baseline `operator_metadata_manual_mirror` mirror guard (15-key active set), and P8/P10 are fully active with that 15-key set (`pending_legacy=[]`, 12/12 representative chains complete, `call_chain_max_hops<=3`, `direct_bypass_calls=0`). `test/test_ownership_rules.py` adds P7.S3 activation/manifest/scanner positive-negative/CLI-rc1-JSON tests, `test_architecture_boundaries.py` updates the exact `RULE_NAMES` set, and `test_p3a_boundary_rules.py` adds baseline-disjoint synthetic rule triggers. **P8 status (committed at `b785924`):** P8.S1/S2/S3/S4/S5/S6/S7/S8/S9 were completed and committed at `b785924`; P8.S9 docs/index closure is complete; Phase 9 P9.S1, P9.S2 and P9.S3 implementations are complete in the working tree (Phase 9 exit V-STATIC-P9/V-SIM-P9/PERF-P9 and commit pending; no Phase 9 commit claimed). P8.S1 adds the pure shared descriptor layout helper `compiler/desc_layout.py` (shared by `layout_normalize.py`/`plan_emitter.py`, forbidden to the oracle); P8.S2 adds `spec/plan_contract.json` `enums.op_type` (32 canonical names/codes, exact prior values) + `enum_aliases.op_type` (`SOFTMAX -> SOFTMAX_FP32`; 33 `OpType.__members__`, alias identity/order) plus closed operator flag/subflag/AUX/layout/IO enums and `wire` LCP2/LOP1/V6IoRecord/GemmParams/epilogue/compute-payload constants, with `tools/gen_contracts.py --check` validating uniqueness/aliases/closed wire layout and generating `compiler/_plan_contract_gen.py` (`LP_OP_TYPE_<CANONICAL>`, `LP_OP_TYPE_SOFTMAX` alias, `LP_OP_TYPE_CODES/ALIASES/MEMBERS` + wire/offset/format metadata) and `driver/include/internal/litenpu_plan_contract_gen.h` (numeric macros incl. alias; strict C99 static-assert probe); `common.py`, `litenpu_hw_regs.h`, `plan_decode.c/.h`, `cpu_step.h`, `plan_payload.py`, and `emulator.py` consume generated constants/aliases only (emulator remains constants-only with no shared math; oracle independence keeps `desc_layout` forbidden and allows only pure generated constants); P8.S2 interface/parity/negative tests live in `test/test_common_abi.py` (33 members/32 codes/alias identity, strict C99 static-assert probe over generated + consumer headers, flags/subflags/wire parity), `test/test_capability_matrix.py` (spec/generated/Python/C/consumer parity, duplicate-code/unknown-alias/alias-conflict/missing/extra generator fixture negatives, unchanged descriptor/golden byte hashes), and `test/test_step_kind_coverage.py` (32 canonical OpType map coverage/alias). P8.S3 mechanically splits the single-pass v6 package validator into five owner modules (`litenpu_plan_validator.c` plus `litenpu_plan_validator_plan.c`/`_reloc.c`/`_payload.c`/`_hardening.c`) behind declaration-only owner-internal `driver/include/internal/litenpu_plan_validator_internal.h`; `check_layers.py` registers all five sources/header in Phase 3A and `_KNOWN_COMMON_SRC`, applies the `litenpu_plan_validator*.c` layout-derivation prefix guard across all five modules, and adds the four new `.c` files/private header plus `litenpu_plan_validator_` prefix to the kernel core/bus forbidden sets (no new ownership rule/metric; `ownership_metrics.py --stage P8.S3` keeps the 12-key P7.S3/P7 active set); all nine direct validator harnesses compile/link all five modules through the shared `test.harness.validator_sources._validator_sources()` helper (re-exported from `test.harness`; P8.S5), and `test_kernel_validator_parity_matrix.py`/`test_phase6_lint_rules.py` use it for their five-module static/real-file checks; stale single-file validator comments are cleaned (comment-only in production C, token-identical), `test_phase6_lint_rules.py` covers all five validator `.c` files, and `test_p3a_boundary_rules.py` covers five-source prefix snapshots plus declaration-only header guard readiness; P8.S4 adds the zero-baseline `validator_submodule_ownership` rule (registered in `OWNERSHIP_RULES`/`RULE_NAMES`; manifest section registers the five validator owner groups `validator_main`/`validator_plan`/`validator_reloc`/`validator_payload`/`validator_hardening`, declaration-only owner-only `litenpu_plan_validator_internal.h`, and the 9 narrow cross-module APIs), enforces owner-only private-header includes and declaration-only body/mutable-global/function-macro rules plus cross-submodule static-helper/private-state/undeclared-call bans across all five `litenpu_plan_validator*.c`, folds the validator prefix layout-derivation hits into the same scanner, activates `validator_submodule_violations=0` (13-key P8.S4–S6 active set; P8.S7 adds `operator_registry_parity_failures=0` (14-key active set) and P8.S8 adds the zero-baseline `operator_metadata_manual_mirror_findings=0` mirror guard/metric (15-key active set)) with `ownership_metrics.py --stage P8.S4` rc=0/`threshold_failures=[]`, and adds `test_ownership_rules.py` P8.S4 manifest/scanner/metrics positive/negative tests plus `RULE_NAMES`/baseline-disjoint updates; error order/diagnostics and v6 schema/descriptor/reloc/plan/golden bytes are unchanged. No v6 schema/descriptor/reloc/plan/golden bytes changed; P8.S2 adds no new active ownership/operator metrics (existing P5–P7 active set unchanged; P8.S4 activates `validator_submodule_violations=0` (13-key active set), P8.S7 activates `operator_registry_parity_failures=0` (14-key active set), P8.S8 activates `operator_metadata_manual_mirror_findings=0` from the zero-baseline `operator_metadata_manual_mirror` mirror guard (15-key active set), and P8/P10 are fully active with that 15-key set). **P8.S6 operator metadata spec + generated tables (committed at `b785924`):** `spec/ops.json` (`schema_version` 1; unique layout: top-level `aliases`, 32 canonical `ops[]` entries with member-name-only `onnx_ops` lists and boolean `boundary_passthrough`, and 86 detailed top-level `onnx_ops[]` entries with closed diagnostic/liveness/frozen/role enums and `DequantizeLinear` as the single `dispatch=false` exception carrying `dispatch_note`) is validated by `tools/gen_contracts.py` `load_ops_spec` / `validate_ops_spec` / `render_contracts` / `--ops-spec` (explicit missing paths raise; only an omitted path with a missing fixture-root `spec/ops.json` falls back to the repo spec, matching `load_plan_spec`). `GENERATED_RELS` is now 9 with `compiler/_op_registry_gen.py` (`OP_REGISTRY`, `OP_CODES` referencing P8.S2 generated constants, `OP_ALIASES`, `OP_ORDER`, `ONNX_REGISTRY`, `ONNX_DISPATCH_OPS` (85), `ONNX_DISPATCH_EXCEPTIONS` (`dict[str,str]`, 1), `ONNX_NONLINEAR_OPS`, `ONNX_STATIC_CONST_OPS`, `OP_FROZEN_TOKENS`, `DIAGNOSTIC_GROUP_OPS`, `LIVENESS_FAMILY_OPS`) and `driver/include/internal/litenpu_op_registry_gen.h` (freestanding C99 static const tables + read-only inline `lp_op_registry_op_known()` / `lp_op_registry_liveness_family()`; no dynamic hooks/callbacks), both `DO NOT EDIT`. `tools/check_layers.py` exempts both generated files in `_HWD_GENERATED_CONTRACT_RELS` (and scans `_op_registry_gen.py` as approved pure generated data), `test_phase6_lint_rules.py` lists both generated exemptions, and `test_descriptor_contract_gen.py` / `test_capability_matrix.py` copy all three spec JSON files into fixture roots and cover 9-artifact tamper, fixture `spec/ops.json` tamper, legacy-root fallback, and explicit missing `--ops-spec` negatives. **P8.S7 operator metadata consumer migration + parity tests (committed at `b785924`):** `spec/ops.json` plus its 9 generated artifacts (`GENERATED_RELS=9`: the 7 earlier generated files plus `compiler/_op_registry_gen.py` and `driver/include/internal/litenpu_op_registry_gen.h`) are the single operator-metadata source, and the new thin pure-query `compiler/operators.py` (lazy export `litenpu.compiler.operators`; listed in `PHASE3A_APPROVED_PYTHON_RELS` as approved pure Python) is the single query truth source over those generated tables (no hand-maintained op/ONNX lists, no business logic, callbacks/hooks, or dynamic dispatch; mutable lookups return copies). `compiler/capabilities.py` builds `OperatorCapability`/`OnnxOpCapability` dataclasses/mappings from generated metadata via `operators` while keeping only feature predicates/fusion policy and the 3 hand policy sets (`_W4_DTYPE_CAPABLE_ONNX_OPS`, `_CORE_BASE_EPILOGUE_PRODUCERS`, `_CORE_BASE_BIAS_PRODUCERS`); `BOUNDARY_PASS_LAYER_OPS` is derived from `spec/ops.json` `boundary_passthrough` (canonical codes `{0,16,17,21}`, no literal). `compiler/compiler_diagnostics.py` diagnostic groups (`MAC`/`NORM`/`POINTWISE_SIMPLE`/`METADATA_CPU`), `compiler/onnx_frontend/utils.py` `_NONLINEAR_OPS`/`_STATIC_CONST_OPS`, and `compiler/frontend_onnx.py` dispatch keys (`_NODE_DISPATCH` keeps its 85 hand key->handler bindings and matches generated `ONNX_DISPATCH_OPS`; `DequantizeLinear` remains the single `ONNX_DISPATCH_EXCEPTIONS` `dict[str,str]` entry with exact spec note; 86 detailed ONNX ops total) derive from the generated registry. In C, `driver/common/litenpu_plan_validator_payload.c` calls generated `lp_op_registry_op_known()` (32-case switch removed) and `driver/common/litenpu_liveness.c` calls generated `lp_op_registry_liveness_family()` (family switch removed; unknown -> `UNKNOWN`, enum values unchanged). `test/test_operator_registry.py` adds non-tautological parity/tamper/negative coverage: spec<->generated Python/C<->`OpType`/aliases<->32 `OperatorCapability`/86 ONNX metadata fields<->diagnostic groups<->liveness all 256 codes<->frontend roles/dispatch/exception/nonlinear/static-const<->frozen P3 fallback sets<->`BOUNDARY_PASS_LAYER_OPS`<->7 exempt policy sets in spec/`OpType`<->`test/model_matrix` 27 ops/`test_step_kind_coverage` maps, plus the P8.S2 interface segment (33 `OpType` members/32 codes/alias identity/strict C99 probe/duplicate-code+unknown-alias+alias-conflict generator negatives). `tools/ownership_metrics.py --stage P8.S7` activates `operator_registry_parity_failures=0` as the 14-key active set (P8.S4 13 keys + parity); P8.S8 adds the zero-baseline `operator_metadata_manual_mirror` guard/allowlists (exact 7 exempt policy sets; `BOUNDARY_PASS_LAYER_OPS` spec-derived and not exempt; descriptor-opcode alias exception `LITENPU_HW_REGS_DESC_OPCODE_ALIASES` = `SET_BASE`/`NOP_FENCE`) and activates `operator_metadata_manual_mirror_findings=0` as the 15-key active set (P8/P10 fully active); P8.S9 docs/index closure is complete (committed at `b785924`); Phase 9 P9.S1, P9.S2 and P9.S3 implementations are complete in the working tree (Phase 9 exit V-STATIC-P9/V-SIM-P9/PERF-P9 and commit pending; no Phase 9 commit claimed). Current counts: 117 root `test/test_*.py`, 42 `driver/common/*.c`, literal stride/STRIDED/PAD64 grep 25/42 informational, profiling source-pattern audit 27 patterns across 9 files, `tools/architecture_baseline.json` 22 entries, `check_layers.py` `findings=98 baselined=98 non_baselined=0`. P8.S7 changes no RTL/UAPI/v6 schema/descriptor/reloc/plan/golden bytes (P3 frozen four files zero diff). **P8.S8 operator metadata manual-mirror guard/allowlists/docs (committed at `b785924`):** `tools/check_layers.py` registers the zero-baseline `operator_metadata_manual_mirror` rule (`OPERATOR_METADATA_RULES`, in `RULE_NAMES`) scanning module-level assignments in `compiler/capabilities.py`/`compiler/compiler_diagnostics.py`/`compiler/frontend_onnx.py`/`compiler/operators.py` + all `compiler/onnx_frontend/**/*.py` + all `compiler/passes/**/*.py` (generated `_op_registry_gen.py` exempt) plus C checks on `litenpu_plan_validator*.c`/`litenpu_liveness.c`/`litenpu_hw_regs.h`; `OPERATOR_METADATA_EXEMPT_SYMBOLS` is the exact 7 hand-written policy/fusion/lowering sets (`capabilities.py::_W4_DTYPE_CAPABLE_ONNX_OPS`/`_CORE_BASE_EPILOGUE_PRODUCERS`/`_CORE_BASE_BIAS_PRODUCERS`, `passes/entry_binding.py::_FUSABLE_PRE_OPS`/`_SPATIAL_POOL_OPS`, `passes/pad_elimination.py::_STRIDED_ENTRY_CONSUMER_OPS`, `passes/fallback_diagnostics.py::_GLUE_CPU_OPS`) whose members are enforced in `spec/ops.json`/`OpType` by `test_operator_registry.py`, `BOUNDARY_PASS_LAYER_OPS` is spec-derived from `boundary_passthrough` and is not exempt, and `LITENPU_HW_REGS_DESC_OPCODE_ALIASES = frozenset({"LITENPU_OP_SET_BASE", "LITENPU_OP_NOP_FENCE"})` is the explicit descriptor-opcode alias exception (from `LITENPU_DESC_OP_*`, not `OpType`); `tools/ownership_metrics.py --stage P8.S8` activates `operator_metadata_manual_mirror_findings=0` as the 15-key active set (P8/P10 fully active with the same 15-key set; P8.S9 uses the same set and docs/index closure is complete), `test/test_operator_registry.py` adds synthetic manual-mirror positive/negative cases, and `test/test_ownership_rules.py` adds P8.S8 activation tests; P8.S9 docs/index closure is complete (committed at `b785924`); Phase 9 P9.S1, P9.S2 and P9.S3 implementations are complete in the working tree (Phase 9 exit V-STATIC-P9/V-SIM-P9/PERF-P9 and commit pending; no Phase 9 commit claimed).

The Phase 5 tests cover declared-order serial executor/CommandRing 0-ULP execution, `engine_id` classification-only and static `waits_on`/conflict-closure validation, context concurrency/lifecycle/bound `IO`, exact `DMA_COHERENT_IO` external output-BO publish-sync skipping with internal workspace sync preserved, runtime scheduler queues/priority/aging/cancel/reset/watchdog/fence-outcome retention/cap edges, model residency/shared model-owned BO admission/public load diagnostics, cumulative per-core ONCHIP reservation/affinity/binding/reclaim with BO metadata generation/binding `onchip_generation` reset isolation (ONCHIP allocations emitted only when slot 4 can be exclusively ONCHIP, otherwise deterministic all-DDR fallback with `total_onchip_bytes=0` preserving pure all-ONCHIP plans; `layout_normalize` rejects mixed/multiple ONCHIP slots; runtime B-06 single-slot-space invariant; demo `mlp_gemm_chain` space-7 ONCHIP BO binding/error checks), context workspace isolation, BO pin/free `BUSY` lifecycle and destroy-with-inflight safety, explicit pool configuration, kernel shared-subset/UAPI consistency, runner frozen-descriptor row resolution, order/liveness-aware boundary sync, compiler mixed ONCHIP/DDR slot4 deterministic all-DDR fallback/pure all-ONCHIP preservation (`test_mixed_onchip_slot_fallback.py`), and approved layout ownership/residual static guards. Phase 5 was independently verified PASS (`V-STATIC-P5` `build/refactor/verify/P5/static/report.md`; `V-SIM-P5` `build/refactor/verify/P5/sim/report.md`) and is committed at `0e4b5da`. Phase 6 tests exercise the thin adapters/partitioner rules/three-way consistency/generated descriptor contract/lint rules/quant parity/CPU-fallback packed weights/HW im2col prepass/grouped scratch/alloc reuse/direct-IO zero-copy; they were independently verified PASS at Phase 6 exit (`V-STATIC-P6` `build/refactor/verify/P6/static/report.md`; `V-SIM-P6` `build/refactor/verify/P6/sim/report.md`). Phase 7 tests exercise generator structural invariants/dynamic features/align metadata-only, loader Option A/full-config context, emitter self-check, read-only boot-ROM parity, kernel table-driven parity/UAPI v3 graph v2 reloc/address-free binding, SPREAD removal/GROUP_WAIT mapping, graph cache, MF-22/23/24/25 and §5.7 host/mock metrics; independently verified PASS by `V-STATIC-P7` (`build/refactor/verify/P7/static/report.md`) and `V-SIM-P7` (`build/refactor/verify/P7/sim/report.md`: 169 fresh test-runs, 0 failures/errors/executed skips, 4 reused-with-hash suites; no Phase 7 commit hash claimed; host-only, no board/hardware test performed, ORCH post-P7 hardware test pending/separate; evidence registry `build/refactor/P7/EVIDENCE_REGISTRY.md`). No board tests are performed before Phase 8 `V-HW-FINAL`.

For real-checkpoint accuracy (INT8/W4 quantization error), evaluate the same package under `bench/`.

---

## 4. Build a deployment bundle

`deploy/bundle.py` packs production artifacts—the bitstream, optional BIOS and production boot ROM, `csr.csv`, one or more models, and optional staged input tensors—into a board-ready directory with `bundle_manifest.json`:

```sh
python3 deploy/bundle.py \
  --hw-dir build/hw/my_board \
  --output-dir build/bundles/my_board \
  --model model=build/models/model.pkg.bin \
  --input model=build/models/sample.npy \
  --port "$UART_PORT" --baud 115200
```

`--model` and `--input` are repeatable (`--model name=path` stages named models; `--input` stages optional initial input tensors into `payload.bin`). The bundle contains `fpga.bit`, `fpga.bin` (when available), `bios.bin` (when available), `pcie_boot_rom.bin` (when available), `csr.csv` (when available), `models/*`, optional `payload.bin`, and `bundle_manifest.json`. The bundler also prints manual debug/bring-up commands (`deploy/transport.py commands --dir <bundle>`).

---

## 5. Program and run

### 5.1 Load hardware and preflight the bundle

```sh
# Volatile SRAM load only; avoid flashing SPI unless you mean to
openFPGALoader -c "$JTAG_CABLE" build/bundles/my_board/fpga.bit

python3 bench/run_hw_test.py \
  --bundle build/bundles/my_board \
  --uri npu:// \
  --out-json build/bench/my_board_report.json
```

The preflight validates `bundle_manifest.json`, checks hardware capability metadata, reconstructs expected outputs with `GoldenTileEmulator`, and records cycle/GOPS metadata. Add `--load` to program the bundle bitstream before preflight; use `--uri baremetal://` for bare-metal firmware flows. Raw UART console access is available through `litex_term "$UART_PORT" --speed 115200`.

### 5.2 RISC-V Linux

Build the Linux image and use `liblitenpu` (`npu://`, the sole Linux production backend; test-only `mock://` is opt-in with `LITENPU_ENABLE_MOCK_BACKEND=1`) — see [`api_software.md`](api_software.md) and [`demo/riscv_linux/README.md`](../demo/riscv_linux/README.md).

### 5.3 PCIe host

Build the PCIe target (which builds the production boot ROM from `software/pcie_boot_rom/`), load the bitstream, `insmod litenpu_npu.ko`, and open `npu://<bdf>` from host apps — see [`demo/pcie_linux/README.md`](../demo/pcie_linux/README.md).

### 5.4 Bare-metal

Use the self-contained bare-metal demo flow in [`demo/baremetal/README.md`](../demo/baremetal/README.md): the demo targets build the bitstream + BIOS + freestanding `driver/` firmware and exercise the public API over `baremetal://`. Demo POST workloads are compiled into deterministic v6 packages at build/test time by `demo/app_common/gen_demo_models.py` into a generated header under `build/` (wired into `demo/baremetal/Makefile`, `demo/pcie_linux/build.sh --with-legacy-post`, and `demo/zynq_linux/build.sh`); no generated binaries/headers are committed.

---

## 6. Verify on hardware

`bench/run_hw_test.py` validates the production bundle and reconstructs golden outputs from `GoldenTileEmulator`; it reports `passed`, bundle issues, capabilities, and performance metadata:

```sh
python3 bench/run_hw_test.py \
  --bundle build/bundles/my_board \
  --uri npu:// \
  --out-json build/bench/my_board_report.json
```

Use `--hw-dir build/hw/my_board` instead of `--bundle` to assemble and preflight a fresh benchmark bundle from the hardware directory. For host-only checks, use `test/verify_harness.py` with explicit canonical v6 tiers (`ir,emulator` for broad sweeps, or `ir,emulator,mockplan` for full v6 mechanical ExecutionPlan replay covering all required and CPU/layout ops; `mockplan` is not the host C runtime, and truly unknown/unsupported opcodes fail loudly rather than silently skipping). Phase 5 production runtime behavior is checked on the host through the C mock-backend suites listed in §3 (`test_plan_executor_serial.py`, `test_context_concurrency.py`, `test_runtime_scheduler.py`, `test_model_residency.py`, `test_bo_pin_lifecycle.py`, `test_runtime_pool_config.py`, `test_onchip_reservation.py`, `test_mixed_onchip_slot_fallback.py`, `test_runner_destroy_dma_coherent.py`, `test_kernel_profile_consistency.py`); Phase 6 checks added the 11 suites listed in §3 and were independently verified PASS at Phase 6 exit (`V-STATIC-P6` `build/refactor/verify/P6/static/report.md`; `V-SIM-P6` `build/refactor/verify/P6/sim/report.md`); Phase 7 adds the 13 suites listed in §3 plus `python3 tools/gen_contracts.py --check`, `python3 tools/check_layers.py` and `git diff --check`, independently verified PASS (host-only: `V-STATIC-P7` `build/refactor/verify/P7/static/report.md`; `V-SIM-P7` `build/refactor/verify/P7/sim/report.md`: 169 fresh test-runs, 0 failures/errors/executed skips, 4 reused-with-hash suites; no Phase 7 commit hash claimed; reuse map `build/refactor/P7/EVIDENCE_REGISTRY.md`). `bench/run_hw_test.py` preflight is bundle/artifact validation and host-side golden reconstruction; it is not a substitute for independent phase verification or Phase 8 board sign-off. No board/hardware tests were performed in Phase 7 verification (ORCH post-P7 hardware test pending/separate) and no board tests are run before Phase 8 `V-HW-FINAL`.

---

## 7. Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `LITENPU_ERR_HW_CAPS_MISMATCH` | Package needs feature bits, tile geometry, or arena not in the bitstream | Recompile against the matching `--hw-dir`, or rebuild hardware with the required features |
| `LITENPU_ERR_CRC_MISMATCH` / `BAD_MAGIC` / `BAD_ABI` | Truncated/corrupted package, ABI mismatch, or artifact from an older tree | Rebuild the package and hardware from the current clean tree and check transfer sizes |
| `LITENPU_ERR_BAD_PLAN` | Malformed plan/step/payload, cleared/malformed/forward `waits_on`, or uncovered static WAW/WAR/RAW conflict closure | Recompile with the current compiler/schema; do not hand-edit plans |
| `LITENPU_ERR_UNSUPPORTED_OP` (-9) | A genuine unsupported feature/capability gate (e.g. `tile_loop.pipe_depth > 0`, `COMPACT_ROWS`, reserved/removed `SPREAD` batch bit — UAPI v3 removed `NPU_BATCH_SPREAD` and rejects `-EOPNOTSUPP`, direct runner async on non-pure-HW plans) — not a generic Phase 4 deferral | Recompile with supported features/plan; do not enable `pipe_depth > 0` on frozen ABI v3 or set the removed SPREAD bit |
| `LITENPU_ERR_NO_MEM` / `LITENPU_ERR_ARENA_TOO_SMALL` | Model load or context/session workspace admission exceeds device memory, on-chip capacity, or static scratch | Release unused contexts/models (no implicit eviction), increase `--onchip-arena-kb`/DDR arena or static scratch sizes, and check required vs. available diagnostics |
| `LITENPU_ERR_BUSY` (-23) | Same-context concurrent submit or submit while async is in flight; freeing a pinned BO; double wait; in-flight cancel | Use one context per infer-request/worker; wait/poll/cancel outstanding work before freeing BOs; retry deferred cancel for queued jobs |
| `LITENPU_ERR_HAL_TIMEOUT` (-13) | Async wait timeout with the request still pending/pins retained | Retry wait/poll (context stays busy) or cancel a queued/deferred request; check core progress/watchdog settings |
| Runs, but slow / low HW layer count | Layers fell back to CPU | Check per-layer HW flags and `cpu_fallback_layers`; 16B-align Concat/Slice/Resize channels; check the matrix mask |
| DMA error or timeout | Address offset/alignment mismatch, or on-chip arena disabled | Check `dma_phys_offset`/`MAIN_RAM_BASE`, 64-byte alignment, and `onchip_arena_bytes` |
| No UART output | Wrong `--uart-name`/pins or cable | Check the target's UART config and board JTAG/UART wiring |

For model-family masks and known limitations, check [`feature_compatibility_matrix.md`](feature_compatibility_matrix.md).
