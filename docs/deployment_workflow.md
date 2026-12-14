# Model Deployment Workflow

This guide walks a model from a quantized ONNX file to a running FPGA deployment. It uses the
three decoupled stages:

```text
board target  ──►  hardware artifacts        (bitstream, BIOS, scheduler FW, manifests)
                         │
quantized ONNX ──►  litenpu_pkg.bin         (schedule + packed weights + IO metadata)
                         │
                         ▼
              deployment bundle  ──►  board (UART/SD/Linux/PCIe)
```

No stage imports another stage's Python modules. The contract is the LiteX build directory
(`csr.csv`, `soc.json`) and `hw_manifest.json`.

## Prerequisites

- An active Python virtual environment with the LiteX ecosystem installed (`litex`, `litedram`,
  `litex-boards`, and the required `pythondata-*` packages). See
  [Prepare the environment](../README.md#1-prepare-the-environment).
- `source env.sh` from the repository root so build outputs default under
  `${LITENPU_BUILD_DIR:-build}`.
- The vendor FPGA toolchain on `PATH` (or configured through its standard environment variables)
  for gateware synthesis. Without it, use `--no-compile-gateware` to elaborate only.
- A RISC-V GCC toolchain on `PATH` to build the BIOS and firmware.

Commands below use `$TARGET`, `$UART_PORT`, and similar variables as placeholders; substitute
values for your system.

---

## 1. Choose the hardware capability

`--features` is a **bitstream-time** decision. Pick the smallest preset that covers the model
family (see [`feature_compatibility_matrix.md`](feature_compatibility_matrix.md)):

```sh
export FEATURES=CNN          # CORE_BASE | POINTWISE | SPATIAL2D | CNN | SEQ_TF | VIT | CNN+LOWBIT | SEQ_TF+LOWBIT | FULL
export TILE_ARGS="--tile-m 16 --tile-n 16 --tile-k 16 --simd-k 8 --lanes-n 8"
```

Changing features later requires a new bitstream, but changing the model does not.

---

## 2. Build the hardware artifacts

`deploy/build_hw.py` runs a board target (or reuses an existing SoC build) and emits a bitstream,
ROM BIOS, the persistent RV32 scheduler firmware and `hw_manifest.json`:

```sh
source env.sh

python3 deploy/build_hw.py \
  --target "$TARGET" \
  --output-dir build/hw/my_board \
  --features "$FEATURES" \
  $TILE_ARGS
```

Useful variants:

```sh
# Elaborate + compile BIOS/scheduler FW without Vivado synthesis (fast sanity check)
python3 deploy/build_hw.py --target "$TARGET" --output-dir build/hw/my_board \
  --features "$FEATURES" --no-compile-gateware

# Package an existing LiteX SoC build instead of rebuilding gateware
python3 deploy/build_hw.py --soc-dir build/soc --output-dir build/hw/my_board

# Optional: asynchronous NPU clock and on-chip activation scratchpad
python3 deploy/build_hw.py --target "$TARGET" --output-dir build/hw/my_board \
  --features "$FEATURES" --npu-clk-freq 125e6 --onchip-arena-kb 64
```

Artifacts:

| File | Purpose |
|---|---|
| `fpga.bit` | Volatile SRAM bitstream |
| `fpga_spi.bin` | SPI-flash image (only write when explicitly intended) |
| `bios.bin` | LiteX ROM BIOS |
| `litenpu_scheduler_fw.bin` | Model-agnostic persistent LXSL scheduler firmware |
| `csr.csv` | CSR map + LiteNPU constants (tile geometry, feature mask, memory map) |
| `hw_manifest.json` | Machine-readable hardware configuration and file inventory |

The manifest/csr.csv carry `litenpu_tile_m/n/k`, `simd_k`, `lanes_n`, `feature_mask`,
`onchip_arena_bytes`, DMA mode/offsets and clock frequencies. Downstream stages consume these —
never hardcode board geometry.

---

## 3. Compile the model

The input must be a quantized ONNX graph: static QDQ/QAT INT8/UINT8, or W4A8
`MatMulNBits`/group-quant forms. Compile against the hardware directory so tile geometry and
feature mask are inherited:

```sh
python3 compiler/cli.py \
  --model path/to/model_int8_qdq.onnx \
  --hw-dir build/hw/my_board \
  --output build/models/model.pkg.bin \
  --meta-json build/models/model.meta.json
```

Inspect the printed summary and per-layer hardware flags: `required_features`, HW vs CPU layers,
arena bytes, logical/padded MACs. A package that requires bits outside the bitstream is rejected
at load time by design.

Quick pre-hardware checks:

```sh
# Compile-time feature/tile mismatch is reported here
python3 compiler/cli.py --model model.onnx --hw-dir build/hw/my_board --output build/model.pkg.bin

# Optional Python reference execution / emulator comparison
python3 test/verify_harness.py --models micro_gemm_aligned --tiers ir,emulator,c_sw
```

For real-checkpoint accuracy (INT8/W4 error), use `bench/` with the same package.

---

## 4. Build a deployment bundle

`deploy/bundle.py` combines the bitstream, BIOS, scheduler firmware and one or more models into a
board-ready directory with `boot.json` (serial-boot and FAT32/SD-card compatible):

```sh
python3 deploy/bundle.py \
  --hw-dir build/hw/my_board \
  --output-dir build/bundles/my_board \
  --model model=build/models/model.pkg.bin \
  --input model=build/models/sample.npy \
  --port "$UART_PORT" --baud 115200
```

`--model` and `--input` are repeatable; `--model name=path` stages a named model and optional
initial jobs. Omit `--input` for an empty job table. The bundler prints copy-pasteable transport
commands (including `python3 deploy/transport.py ...`).

---

## 5. Program and run

### 5.1 UART serial boot (bare-metal / RISC-V Linux)

```sh
# Volatile SRAM load only; do not flash SPI unless explicitly intended
openFPGALoader -c "$JTAG_CABLE" build/bundles/my_board/fpga.bit

litex_term "$UART_PORT" --speed 115200 --serial-boot \
  --images build/bundles/my_board/boot.json
```

The persistent scheduler accepts live `LXSL` add/remove/run commands; the bundle's pre-staged jobs
start automatically.

### 5.2 SD card (boards with a card slot)

Copy `boot.json`, `boot.bin` and the model files to the FAT32 card as documented by the board
target. Use `bench/run_hw_test.py --export-sdcard <dir>` to produce the exact set.

### 5.3 RISC-V Linux

Follow the target's build flow to create the Linux image, then use the userspace library
(`npu://` or `uio://`) — see [`api_software.md`](api_software.md) and
[`demo/riscv_linux/README.md`](../demo/riscv_linux/README.md).

### 5.4 PCIe-attached host

Build the PCIe target, load the bitstream, insert `litenpu_npu.ko`, then use `npu://<bdf>` from
host applications. See [`demo/pcie_linux/README.md`](../demo/pcie_linux/README.md).

---

## 6. Verify on hardware

`bench/run_hw_test.py` downloads a bundle, parses the serial log, checks 0-ULP against the golden
emulator, exercises live `LXSL` operations and records GOPS/cycle telemetry:

```sh
python3 bench/run_hw_test.py \
  --bundle build/bundles/my_board \
  --port "$UART_PORT" --baud 115200 \
  --load \
  --out-json build/bench/my_board_report.json
```

For a full silicon pass with the reusable harness tiers (`ir,emulator,c_sw,fpga`) use
`test/verify_harness.py --hw-dir build/hw/my_board --load --port ... --baud ...`; run board access
serially when sharing a programmer or UART.

---

## 7. Troubleshooting checklist

| Symptom at load/run | Likely cause | Fix |
|---|---|---|
| `LITENPU_ERR_HW_CAPS_MISMATCH` | Package needs feature bits/tile geometry/arena not present | Recompile against the matching `--hw-dir`, or rebuild hardware with the required features |
| `LITENPU_ERR_CRC_MISMATCH` / `BAD_MAGIC` / `BAD_ABI` | Truncated/corrupted package or ABI drift | Re-run the compiler; check transport sizes |
| `LITENPU_ERR_ARENA_TOO_SMALL` | Scratchpad/arena smaller than package requirement | Increase `--onchip-arena-kb` (hardware) or the DDR arena (runtime) |
| Runs but slow / low HW layer count | Graph fell back to CPU | Inspect per-layer HW flags and `cpu_fallback_layers`; align Concat/Slice/Resize channels; check the matrix row's mask |
| DMA error/timeout | Address offset or alignment mismatch, or on-chip arena disabled | Check `dma_phys_offset`/`MAIN_RAM_BASE`, 64-byte alignment, `onchip_arena_bytes` |
| No UART output | Wrong `--uart-name`/pins or cable | Check the target's serial configuration and the board's JTAG/UART wiring |

For model-family-specific minimum masks and known limitations, always start from
[`feature_compatibility_matrix.md`](feature_compatibility_matrix.md).
