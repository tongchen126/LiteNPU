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

> **Phase 6 working-tree status (implementation, tests, and docs complete and independently verified PASS in the uncommitted working tree atop Phase 5 commit `0e4b5da` — `V-STATIC-P6` `build/refactor/verify/P6/static/report.md`, `V-SIM-P6` `build/refactor/verify/P6/sim/report.md`; ready for the Phase 6 commit — commit hash not claimed):** package ABI remains v6-only (`LITENPU_PKG_ABI_VERSION=6`; v4/v5/unknown cleanly reject `LITENPU_ERR_BAD_ABI`). Phase 6 implementation present in the tree: thin ORT/ET runtime adapters over public `litenpu.h` only (shared immutable model + per-request ORT context pool / per-thread ET TLS `litenpu_context_t`, fixed stack IO views with slot/context-owned >16 IO buffers, no per-execute adapter heap allocation; framework wrappers still use LOGICAL host views without BO/RAW direct, so CPU staging boundaries remain; ORT has no async callback; deterministic fallback policy propagation/rejection); partitioner capability/fusion predicates unified in `compiler/capabilities.py` shared by ORT/ET partitioners with deterministic disabled/auto_cpu splitting/diagnostics and A-09 three-way consistency tests; generated 64B `HWTileDesc` contract single source `spec/plan_contract.json` + `tools/gen_contracts.py` -> `compiler/_hw_desc_contract_gen.py` / `driver/include/internal/litenpu_hw_desc_contract_gen.h` (`--check` OK; no kernel behavior/UAPI change; kernel table-driven validator remains Phase 7 planned; `compiler/emulator.py` independent); single emitter `compiler/plan_emitter.py` (`litenpu_emit_*` removed, `driver/common/litenpu_cmd_builder_ops.c`/`litenpu_cmd_builder_internal.h` deleted, `litenpu_cmd_builder.c` 132-line graph container/reloc/finalize; 30 `driver/common/*.c` modules); demo/tests use deterministic compiler-generated v6 packages (`demo/app_common/gen_demo_models.py`, generated header under `build/`; `demo/baremetal/Makefile`, `demo/pcie_linux/build.sh --with-legacy-post`, `demo/zynq_linux/build.sh`); new lint rules `descriptor_emitter_reintroduction`/`descriptor_bitfield_mirror`/`kernel_handwritten_op_branch` (single legacy exemption `driver/kernel/core/npu_graph.c:npu_validate_and_account_desc` until Phase 7; baseline 27 entries unchanged; independent `check_layers` `PASS: findings=103 baselined=103 non_baselined=0`, `gen_contracts --check` OK, strict host/RV32 30/30 compiles, prod/mock/kernel builds PASS, no RTL/kernel/UAPI/public API changes); runtime metrics/fixes independently verified PASS by `V-STATIC-P6` (`build/refactor/verify/P6/static/report.md`, zero blocking defects) and `V-SIM-P6` (`build/refactor/verify/P6/sim/report.md`: 48 suite-runs across 47 distinct modules, 350 test-runs / 344 distinct tests, 0 failures/errors/skips): eligible RAW INT8 caller-BO direct-IO copy passes/bytes 2→0 / 0 B while framework LOGICAL wrappers retain 4 total boundary passes (2 staging + 2 runner workspace copies, not claimed 0), staged per-direction transform ≤1, warm sync/async/batch and per-item batch allocation 0 with disclosed one-time cold staging 256 B / lazy >16 context growth 544/768 B / one-time async slot tracking 7616 B (no "zero on every first call" claim), ET/ORT >16 IO 0 per-execute adapter allocation, shared FP32 quant/dequant scalar primitives, CPU-fallback packed-weight mapping, HW `IM2COL_NEEDED` prepass + grouped scratch contract, golden manifest only `oracle.source_sha256` refrozen (`44a003d4…`) after intentional emulator grouped support with frozen `.bin` unchanged and fresh `test_golden_corpus`/`test_oracle_independence` PASS. Non-blocking notes: pre-existing RV32 div helpers in unchanged `litenpu_layout.o`/`litenpu_session_io.o` are not introduced by Phase 6; kernel table-driven validator migration/exemption remains Phase 7; 3 new suites carry conditional host-compiler skip guards (0 executed skips); unrelated `.gitignore` + an unrelated untracked coupling-plan note are excluded from the commit. The tree has **90 root `test/test_*.py` files** including the 11 new Phase 6 suites (listed in `test/README.md`).
>
> **Phase 5 historical baseline (committed at `0e4b5da`; independently verified PASS — `V-STATIC-P5` `build/refactor/verify/P5/static/report.md`, `V-SIM-P5` `build/refactor/verify/P5/sim/report.md`):** Phase 5 implements the production v6 runtime execution path in `driver/`: mechanical serial `ExecutionPlan` executor over real 64-byte `HWTileDesc` templates and the default `CommandRing`, runner sync/async/batch/baking/static-descriptor execution, public `litenpu_context_*` contexts (session as 1-context sugar), shared immutable model-owned BOs, per-context workspace admission/isolation with public load diagnostics (`litenpu_load_diag_t`) and per-core ONCHIP affinity/reservation/binding/reclaim plus BO metadata generation/binding `onchip_generation` reset isolation, BO pin/free `BUSY` lifecycle and safe destroy lifetime, exact range sync, fused FP32 input layout+quantization/output dequant+layout staging via approved pure layout modules (`litenpu_layout.c`/`litenpu_layout_f32.c`/`litenpu_layout_runtime.c` + `litenpu_layout_view.c` helper, `litenpu_session_io.c` user-tensor boundary), exact `DMA_COHERENT_IO` external-output publish-sync skip semantics, explicit pool/config/registry interfaces (`litenpu_pool.c`, `litenpu_runtime_config.h`), and FALLBACK_CLASSIFY layout-only fallback separation. Public execution APIs no longer return a generic `-9 LITENPU_ERR_UNSUPPORTED_OP`; `-9` remains only for genuinely unsupported features/capability gates (e.g. `tile_loop.pipe_depth > 0`, `COMPACT_ROWS`, `LITENPU_BATCH_FLAG_SPREAD`, direct runner async on non-pure-HW plans). Phase 4 historical record: the v6-only compiler/loader implementation was independently verified at Phase 4 exit (`V-STATIC-P4`/`V-SIM-P4` reports under `build/refactor/verify/P4/`; full 41/41 3-tier sweep, 63 test files, one documented opt-in skip) — that covers the Phase 4 tree only. `mockplan` remains the v6 mechanical ExecutionPlan mock/host runtime, not the host C runtime; truly unknown/unsupported opcodes fail loudly.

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

Downstream tools read `litenpu_tile_m/n/k`, `simd_k`, `lanes_n`, `feature_mask`, `onchip_arena_bytes`, DMA offsets, and clocks straight from `csr.csv` / `hw_manifest.json`—never hardcode them.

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

Check the compiler summary for `required_features`, HW vs. CPU layer counts, arena bytes, and logical/padded MACs. If a package needs features missing from the bitstream, the runtime rejects it at load time.

Quick pre-hardware checks using the canonical v6 harness tiers (`ir`, `emulator`, and `mockplan` — the v6 mechanical ExecutionPlan mock/host runtime covering LCP2/OpRecord/V6IoRecord, real 64B templates/relocs/tile-loop, and full CPU/layout opcode coverage with mock-only labels; not a host C backend, and truly unknown/unsupported opcodes fail loudly):

```sh
python3 test/verify_harness.py \
  --models micro_gemm_odd_m1 \
  --tiers ir,emulator,mockplan \
  --distributions uniform,boundary \
  --work-dir build/harness_mockplan
```

Phase 5 production C runtime/mock checks (host-only; opt-in `mock://` backend, real v6 package fixtures and real `HWTileDesc`/`CommandRing` mock path). These targeted runtime tests were aggregated in the independent `V-SIM-P5` PASS (`build/refactor/verify/P5/sim/report.md`; Phase 5 committed at `0e4b5da`). Phase 6 adds 11 working-tree host-only suites (adapters >16 IO, capability/partitioner rules, three-way consistency, generated descriptor contract, lint rules, quant/layout parity, CPU-fallback packed weights, HW im2col prepass, grouped im2col parity, allocation reuse, direct-IO zero-copy; see `test/README.md` and `docs/verification_guide.md` §4.1), independently verified PASS by `V-STATIC-P6` (`build/refactor/verify/P6/static/report.md`) and `V-SIM-P6` (`build/refactor/verify/P6/sim/report.md`: 48 suite-runs/47 distinct modules, 350 test-runs/344 distinct tests, 0 failures/errors/skips):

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
```

The Phase 5 tests cover declared-order serial executor/CommandRing 0-ULP execution, `engine_id` classification-only and static `waits_on`/conflict-closure validation, context concurrency/lifecycle/bound `IO`, exact `DMA_COHERENT_IO` external output-BO publish-sync skipping with internal workspace sync preserved, runtime scheduler queues/priority/aging/cancel/reset/watchdog/fence-outcome retention/cap edges, model residency/shared model-owned BO admission/public load diagnostics, cumulative per-core ONCHIP reservation/affinity/binding/reclaim with BO metadata generation/binding `onchip_generation` reset isolation (ONCHIP allocations emitted only when slot 4 can be exclusively ONCHIP, otherwise deterministic all-DDR fallback with `total_onchip_bytes=0` preserving pure all-ONCHIP plans; `layout_normalize` rejects mixed/multiple ONCHIP slots; runtime B-06 single-slot-space invariant; demo `mlp_gemm_chain` space-7 ONCHIP BO binding/error checks), context workspace isolation, BO pin/free `BUSY` lifecycle and destroy-with-inflight safety, explicit pool configuration, kernel shared-subset/UAPI consistency, runner frozen-descriptor row resolution, order/liveness-aware boundary sync, compiler mixed ONCHIP/DDR slot4 deterministic all-DDR fallback/pure all-ONCHIP preservation (`test_mixed_onchip_slot_fallback.py`), and approved layout ownership/residual static guards. Phase 5 was independently verified PASS (`V-STATIC-P5` `build/refactor/verify/P5/static/report.md`; `V-SIM-P5` `build/refactor/verify/P5/sim/report.md`) and is committed at `0e4b5da`. Phase 6 tests exercise the thin adapters/partitioner rules/three-way consistency/generated descriptor contract/lint rules/quant parity/CPU-fallback packed weights/HW im2col prepass/grouped scratch/alloc reuse/direct-IO zero-copy; they are independently verified PASS (`V-STATIC-P6` `build/refactor/verify/P6/static/report.md`; `V-SIM-P6` `build/refactor/verify/P6/sim/report.md`). No board tests are performed before Phase 8.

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

Use `--hw-dir build/hw/my_board` instead of `--bundle` to assemble and preflight a fresh benchmark bundle from the hardware directory. For host-only checks, use `test/verify_harness.py` with explicit canonical v6 tiers (`ir,emulator` for broad sweeps, or `ir,emulator,mockplan` for full v6 mechanical ExecutionPlan replay covering all required and CPU/layout ops; `mockplan` is not the host C runtime, and truly unknown/unsupported opcodes fail loudly rather than silently skipping). Phase 5 production runtime behavior is checked on the host through the C mock-backend suites listed in §3 (`test_plan_executor_serial.py`, `test_context_concurrency.py`, `test_runtime_scheduler.py`, `test_model_residency.py`, `test_bo_pin_lifecycle.py`, `test_runtime_pool_config.py`, `test_onchip_reservation.py`, `test_mixed_onchip_slot_fallback.py`, `test_runner_destroy_dma_coherent.py`, `test_kernel_profile_consistency.py`); Phase 6 working-tree checks add the 11 suites listed in §3 and `python3 tools/gen_contracts.py --check`, independently verified PASS (`V-STATIC-P6` `build/refactor/verify/P6/static/report.md`; `V-SIM-P6` `build/refactor/verify/P6/sim/report.md`). `bench/run_hw_test.py` preflight is bundle/artifact validation and host-side golden reconstruction; it is not a substitute for independent phase verification or Phase 8 board sign-off. No board tests are run before Phase 8 `V-HW-FINAL`.

---

## 7. Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `LITENPU_ERR_HW_CAPS_MISMATCH` | Package needs feature bits, tile geometry, or arena not in the bitstream | Recompile against the matching `--hw-dir`, or rebuild hardware with the required features |
| `LITENPU_ERR_CRC_MISMATCH` / `BAD_MAGIC` / `BAD_ABI` | Truncated/corrupted package, ABI mismatch, or artifact from an older tree | Rebuild the package and hardware from the current clean tree and check transfer sizes |
| `LITENPU_ERR_BAD_PLAN` | Malformed plan/step/payload, cleared/malformed/forward `waits_on`, or uncovered static WAW/WAR/RAW conflict closure | Recompile with the current compiler/schema; do not hand-edit plans |
| `LITENPU_ERR_UNSUPPORTED_OP` (-9) | A genuine unsupported feature/capability gate (e.g. `tile_loop.pipe_depth > 0`, `COMPACT_ROWS`, `SPREAD` batch flag, direct runner async on non-pure-HW plans) — not a generic Phase 4 deferral | Recompile with supported features/plan; do not enable `pipe_depth > 0` on frozen ABI v3 |
| `LITENPU_ERR_NO_MEM` / `LITENPU_ERR_ARENA_TOO_SMALL` | Model load or context/session workspace admission exceeds device memory, on-chip capacity, or static scratch | Release unused contexts/models (no implicit eviction), increase `--onchip-arena-kb`/DDR arena or static scratch sizes, and check required vs. available diagnostics |
| `LITENPU_ERR_BUSY` (-23) | Same-context concurrent submit or submit while async is in flight; freeing a pinned BO; double wait; in-flight cancel | Use one context per infer-request/worker; wait/poll/cancel outstanding work before freeing BOs; retry deferred cancel for queued jobs |
| `LITENPU_ERR_HAL_TIMEOUT` (-13) | Async wait timeout with the request still pending/pins retained | Retry wait/poll (context stays busy) or cancel a queued/deferred request; check core progress/watchdog settings |
| Runs, but slow / low HW layer count | Layers fell back to CPU | Check per-layer HW flags and `cpu_fallback_layers`; 16B-align Concat/Slice/Resize channels; check the matrix mask |
| DMA error or timeout | Address offset/alignment mismatch, or on-chip arena disabled | Check `dma_phys_offset`/`MAIN_RAM_BASE`, 64-byte alignment, and `onchip_arena_bytes` |
| No UART output | Wrong `--uart-name`/pins or cable | Check the target's UART config and board JTAG/UART wiring |

For model-family masks and known limitations, check [`feature_compatibility_matrix.md`](feature_compatibility_matrix.md).
