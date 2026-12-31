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

> **Project status:** Phases P1–P9 are committed (P1 `4dcd0dc` … P9 `c5d2920`); Phase 10 cleanup (P10.S1) and documentation closeout (P10.S2) are complete and staged for the final Phase 10 commit of this refactor series; final phase-exit verification and the Phase 10 commit remain integrator-owned (see git history and phase reports; no P10 commit hash is claimed here). Current tree: 193 root `test/test_*.py`, 42 `driver/common/*.c`, 11 generated artifacts (`GENERATED_RELS=11`, including `adapters/onnxruntime/_ep_context_gen.py` and adapter-local `adapters/onnxruntime/_ep_context_gen.h`), 22 baseline entries, `check_layers.py` `PASS: findings=98 baselined=98 non_baselined=0`. Ownership/header/runtime/operator contracts are summarized in [`operator_support.md`](operator_support.md) §6 and [`verification_guide.md`](verification_guide.md); P10.S1 dead-code/rule-dedup audit is in [`software_stack_cleanup_audit.md`](software_stack_cleanup_audit.md). Verification is host/software-only; board-level hardware testing is out of scope and not claimed.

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

Offline/deploy-time tools read `litenpu_tile_m/n/k`, `simd_k`, `lanes_n`, `feature_mask`, `onchip_arena_bytes`, DMA offsets, and build-time clock metadata (`npu_clk_freq` reported from the target's `--npu-clk-freq`, or system clock default) straight from `csr.csv` / `hw_manifest.json`—never hardcode them. At runtime, applications resolve the actual NPU/system clocks through the hardware-info API `litenpu_get_hw_info()` (the monitor uses its cached per-device `litenpu_monitor_get_hw_info()`), checking `LITENPU_HW_INFO_FLAG_CLOCKS_VALID` before using `npu_clk_hz`/`sys_clk_hz`; P2a demo/post/diagnostic hosts query this automatically, with `LITENPU_NPU_HZ` (or monitor `--npu-hz`) only as an explicit override or legacy fallback when hardware-info clocks are unavailable. The build-time `--npu-clk-freq` target flag remains the configured clock source reported through the hardware-info CSRs. New `hw_manifest.json` / `bundle_manifest.json` `hw_config` blocks are the canonical 23 `HardwareConfig` fields emitted by `serialize_hw_config_manifest()` (`HW_CONFIG_MANIFEST_KEYS` in `common.py`); `load_hw_config_from_dir()` also accepts legacy manifest aliases and `csr.csv` constants, ignores unknown `hw_config` keys, and raises on malformed values.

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

Host runtime/adapter/kernel contract checks (opt-in `mock://` backend, real v6 package fixtures, real 64B `HWTileDesc`/`CommandRing` mock path; no FPGA required):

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

# Kernel/UAPI/batch/baremetal host suites
python3 -m unittest \
  test.test_boot_rom_contract_parity test.test_emitter_full_config_gate \
  test.test_loader_validation_context test.test_kernel_validator_parity_matrix \
  test.test_kernel_graph_reloc_binding test.test_kernel_graph_cache \
  test.test_batch_flags_spread_group test.test_batch_group_submission \
  test.test_mf22_kernel_queue test.test_mf23_backend_kernel \
  test.test_mf23_runtime_session test.test_baremetal_range_cache \
  test.test_baremetal_demo_mf25 -v

python3 tools/gen_contracts.py --check
python3 tools/check_layers.py
python3 tools/ownership_metrics.py --stage P10.S1 \
  --out build/refactor/swstack2/P10/S1/static/ownership_metrics.json
python3 tools/ownership_metrics.py --stage P10.S2 \
  --out build/refactor/swstack2/P10/S2/static/ownership_metrics.json
python3 tools/ownership_metrics.py --stage P10 \
  --out build/refactor/swstack2/P10/static/ownership_metrics.json
```

`tools/check_layers.py` enforces `OWNERSHIP_RULES` (private field/include direction, session shell,
single error/diag owner, runtime probe, prepared-graph/kops/graph-handle ownership, validator
submodule ownership; never baselined), `OPERATOR_METADATA_RULES` (`operator_metadata_manual_mirror`;
never baselined), descriptor/CPU-fallback/oracle/ABI rules and generated-contract exemptions.
`tools/ownership_metrics.py --stage <id> [--out <json>]` accepts legal stages
`P5.S2`/`P5.S3`/`P5.S4`/`P5`, `P6.S1`–`P6.S4`/`P6`, `P7.S1`–`P7.S3`/`P7`, `P8.S1`–`P8.S9`/`P8`,
`P10.S1`/`P10.S2`/`P10`; `P5.S1`/unknown exits rc=2; a threshold failure writes JSON and exits
rc=1. The full 15-key active set applies at `P8.S8`/`P8.S9`/`P8`/`P10.S1`/`P10.S2`/`P10`
(`threshold_failures=[]`, 12/12 complete representative call chains, `max_public_to_leaf_hops<=3`,
`direct_bypass_calls=0`). Fixed execution-core header matrix: five owner `.c` files
(`litenpu_exec_core.c`, `litenpu_exec_io.c`, `litenpu_exec_shape_cache.c`,
`litenpu_exec_async.c`, `litenpu_exec_error.c`), opaque `litenpu_exec_core.h`, declaration-only
`litenpu_exec_core_internal.h` (only the five owners), `litenpu_exec_core_private.h` (core only),
per-owner `litenpu_exec_{io,shape_cache,async,error}_internal.h`, `litenpu_model_internal.h`
(model only), declaration-only `litenpu_runner_internal.h`/`litenpu_runner_private.h`, and
declaration-only owner-only `litenpu_plan_validator_internal.h`. Runtime caller-allocated types
`litenpu_rt_sync_state_t`/`litenpu_rt_model_t`/`litenpu_rt_workspace_t` remain complete definitions
in shared internal `litenpu_runtime.h` (stack/static allocation, `litenpu_rt_workspace_cfg_t::sync_state`,
zero heap/static pool/RV32, no opaque creation API); non-owners use the 88 narrow accessor/mutator
APIs and test/profiling probes use accessors only (`runtime_probe_direct_field_access`). Single
per-core error/diag owner: unique `char last_error[` in `struct litenpu_exec_error_state`
(`litenpu_exec_error_internal.h`), no public `litenpu_load_diag_t` copies, internal `lp_load_diag_t`
only in runtime owner fields with const getters, single converter
`litenpu_exec_error_load_diag_convert()`. Session/Context are thin shells (`{core, owns_heap_struct,
static_slot}` fields; `litenpu_session_internal.h` deleted; `litenpu_session.c` ≤150 lines).
Runner split covers `litenpu_runner.c`/`_io`/`_templates`/`_kg`/`_async`/`_rows` with single
scratch-layout helper, dedicated `batch_state`, explicit static-profile capacity, and call-chain
audit (`12/12` complete chains, hops ≤3, direct bypass 0); kernel graph handles are owned solely
by the runner (`litenpu_runner_kernel_graph_bind_request`/`commit_prepared`/`invalidate_active`).
Shared freestanding `driver/common/litenpu_reloc_binding.c` + `.h` is the single relocation/binding
authority across kernel/userspace/mock/baremetal; `npu_queue.c` uses narrow scheduler lifecycle
APIs; `backend_npu_dev.c` forwards raw canonical UAPI relocs plus BO handle/offset only.
`spec/ops.json` (part of the 11 generated contract artifacts, `GENERATED_RELS=11`, including
`adapters/onnxruntime/_ep_context_gen.py` and adapter-local
`adapters/onnxruntime/_ep_context_gen.h` from `spec/ep_context.json`) is the single
operator-metadata source queried through
`compiler/operators.py` with exact 7 `OPERATOR_METADATA_EXEMPT_SYMBOLS`; the four-file C CPU
fallback surface is frozen (`CPU_FALLBACK_FREEZE_RULES`). See
[`operator_support.md`](operator_support.md) §6 and
[`software_stack_cleanup_audit.md`](software_stack_cleanup_audit.md) for full tables and
kept/rejected detail.

The host runtime/adapter/guard tests cover declared-order serial executor/CommandRing 0-ULP
execution, `engine_id` classification-only and static `waits_on`/conflict-closure validation,
context concurrency/lifecycle/bound IO, exact `DMA_COHERENT_IO` external output-BO publish-sync
skipping with internal workspace sync preserved, scheduler queues/priority/aging/cancel/reset/
watchdog/fence-outcome retention, model residency/shared model-owned BO admission/public load
diagnostics, cumulative per-core ONCHIP admission/affinity/reservation/binding/reclaim, workspace
lifecycle recovery, mixed ONCHIP/DDR fallback, packed-weight CPU fallback, HW `IM2COL_NEEDED`
prepass, adapter >16 IO/zero per-execute allocation, and the kernel/UAPI/v6 contract matrices.
See [`verification_guide.md`](verification_guide.md) and [`../test/README.md`](../test/README.md)
for the suite index and canonical commands.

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

Build the Linux image and use `liblitenpu` (`npu://`, the sole Linux production backend; test-only `mock://` is opt-in with `LITENPU_ENABLE_MOCK_BACKEND=1`) — see [`api_software.md`](api_software.md) and [`deploy/riscv_linux/README.md`](../deploy/riscv_linux/README.md).

### 5.3 PCIe host

Build the PCIe target (which builds the production boot ROM from `software/pcie_boot_rom/`), load the bitstream, `insmod litenpu_npu.ko`, and open `npu://<bdf>` from host apps — see [`deploy/pcie_linux/README.md`](../deploy/pcie_linux/README.md).

### 5.4 Bare-metal

Use the self-contained bare-metal deployment flow in [`deploy/baremetal/README.md`](../deploy/baremetal/README.md): the target build generates the bitstream + BIOS + freestanding `driver/` firmware and exercises the public API over `baremetal://`. Demo POST workloads are compiled into deterministic v6 packages at build/test time by `software/gen_demo_models.py` into a generated header under `build/` (wired into `deploy/baremetal/Makefile`, `deploy/pcie_linux/build.sh --with-legacy-post`, and `deploy/zynq_linux/build.sh`); no generated binaries/headers are committed.

---

## 6. Verify on hardware

`bench/run_hw_test.py` validates the production bundle and reconstructs golden outputs from `GoldenTileEmulator`; it reports `passed`, bundle issues, capabilities, and performance metadata:

```sh
python3 bench/run_hw_test.py \
  --bundle build/bundles/my_board \
  --uri npu:// \
  --out-json build/bench/my_board_report.json
```

Use `--hw-dir build/hw/my_board` instead of `--bundle` to assemble and preflight a fresh benchmark bundle from the hardware directory. For host-only checks, use `test/verify_harness.py` with explicit canonical v6 tiers (`ir,emulator` for broad sweeps, or `ir,emulator,mockplan` for full v6 mechanical ExecutionPlan replay covering all required and CPU/layout ops; `mockplan` is not the host C runtime, and truly unknown/unsupported opcodes fail loudly rather than silently skipping). Host runtime/adapter/kernel contract suites are listed in §3 and [`test/README.md`](../test/README.md); `python3 tools/gen_contracts.py --check`, `python3 tools/check_layers.py`, and `git diff --check` are the static gates. `bench/run_hw_test.py` preflight is bundle/artifact validation and host-side golden reconstruction; it is not a substitute for independent verification or board sign-off. No board/hardware tests are performed or claimed by the software-stack cleanup.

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
