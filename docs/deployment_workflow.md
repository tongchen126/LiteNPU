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

> **Phase 4 status (working tree; independently verified PASS; ready for the Phase 4 commit — no commit hash claimed):** package ABI is v6-only (`LITENPU_PKG_ABI_VERSION=6`; v4/v5/unknown cleanly reject `LITENPU_ERR_BAD_ABI`; no legacy v5 header/acceptance readers). Compiler/loader implementation is complete and independently verified: `V-STATIC-P4` PASS zero remaining defects (`build/refactor/verify/P4/static/report_r2.md`, original `report.md`; static gates `git diff --check`, `gen_contracts --check`, `check_layers` 138/138/0, strict C99/key py_compile, no RTL/target changes all PASS) and `V-SIM-P4` PASS (`build/refactor/verify/P4/sim/report_r2.md` and `report_r3.md`, original `report.md`; final emulator-flags delta fresh 19/19 tests 0 skips, manifest SHA matches emulator, frozen `.bin` unchanged; prior fresh reused per policy: core gate 238 pass + one documented opt-in `LITENPU_MATRIX_SIM` skip, R1/R2-SIM 3-tier 0-ULP 2 samples/24B, required-5/full-41 matrix 3-tier 0-ULP 41/41, C mock CommandRing 0-ULP, plan budget, build matrix; no board tests/no large `migen.sim`). Full 41/41 3-tier sweep passes, required-5/W4 proxies pass, 63 test files, one documented opt-in skip. Production inference execution is deferred to Phase 5 (execution APIs return deterministic `-9 LITENPU_ERR_UNSUPPORTED_OP`); `mockplan` is the v6 mechanical ExecutionPlan mock/host runtime, not a host C backend, and truly unknown/unsupported opcodes fail loudly.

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

Use the self-contained bare-metal demo flow in [`demo/baremetal/README.md`](../demo/baremetal/README.md): the demo targets build the bitstream + BIOS + freestanding `driver/` firmware and exercise the public API over `baremetal://`.

---

## 6. Verify on hardware

`bench/run_hw_test.py` validates the production bundle and reconstructs golden outputs from `GoldenTileEmulator`; it reports `passed`, bundle issues, capabilities, and performance metadata:

```sh
python3 bench/run_hw_test.py \
  --bundle build/bundles/my_board \
  --uri npu:// \
  --out-json build/bench/my_board_report.json
```

Use `--hw-dir build/hw/my_board` instead of `--bundle` to assemble and preflight a fresh benchmark bundle from the hardware directory. For host-only checks, use `test/verify_harness.py` with explicit canonical v6 tiers (`ir,emulator` for broad sweeps, or `ir,emulator,mockplan` for full v6 mechanical ExecutionPlan replay covering all required and CPU/layout ops; `mockplan` is not a host C backend, and truly unknown/unsupported opcodes fail loudly rather than silently skipping).

---

## 7. Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `LITENPU_ERR_HW_CAPS_MISMATCH` | Package needs feature bits, tile geometry, or arena not in the bitstream | Recompile against the matching `--hw-dir`, or rebuild hardware with the required features |
| `LITENPU_ERR_CRC_MISMATCH` / `BAD_MAGIC` / `BAD_ABI` | Truncated/corrupted package, ABI mismatch, or artifact from an older tree | Rebuild the package and hardware from the current clean tree and check transfer sizes |
| `LITENPU_ERR_ARENA_TOO_SMALL` | Scratchpad/arena smaller than the package requires | Increase `--onchip-arena-kb` (hardware) or the DDR arena (runtime) |
| Runs, but slow / low HW layer count | Layers fell back to CPU | Check per-layer HW flags and `cpu_fallback_layers`; 16B-align Concat/Slice/Resize channels; check the matrix mask |
| DMA error or timeout | Address offset/alignment mismatch, or on-chip arena disabled | Check `dma_phys_offset`/`MAIN_RAM_BASE`, 64-byte alignment, and `onchip_arena_bytes` |
| No UART output | Wrong `--uart-name`/pins or cable | Check the target's UART config and board JTAG/UART wiring |

For model-family masks and known limitations, check [`feature_compatibility_matrix.md`](feature_compatibility_matrix.md).
