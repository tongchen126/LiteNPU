# LiteNPU Bare-Metal & External Wishbone Integration (`deploy/baremetal`)

If you're building a **non-Linux FPGA system** (like a camera, ISP, or industrial vision pipeline) where custom RTL peripherals share a **32-bit Wishbone bus** and DDR/SRAM with a VexRiscv soft core and 1..N `TileEngine` cores, this is the reference setup to start from.

This demo drives the production freestanding `driver/` stack directly from a bare-metal LiteX SoC and puts three stages together:

1. **Hardware POST (`Phase 1`)** — Runs `litenpu_demo_run_all()` across every synthesized `LiteNPUCore`, printing bit-exact verification results, per-core job splits, and measured `GOPS`.
2. **Model Load & Self-Test (`Phase 2`)** — Loads either your quantized `--onnx` / `.pkg.bin` model from DDR (`model_payload.bin`) or the built-in default model (`generated_default_pkg.h`), and checks its output bit-for-bit against `GoldenTileEmulator`.
3. **Continuous Wishbone Batch Loop (`Phase 3`)** — Enables `FPGAImageBatchFeeder` (`deploy/baremetal/fpga_img_batch_feeder.py`), a synthesizable Migen Wishbone master that streams frame batches into shared DDR/SRAM, rings a CSR doorbell, waits for inference to finish, reads the outputs back, checks a 32-bit RTL checksum, waits 5 seconds (`period_cycles`), and repeats.

## Architecture & Wishbone Handshake

```text
+----------------------------------+        32-bit Wishbone Bus (`soc.bus`)
|  External FPGA Component         |========================================+
|  (`FPGAImageBatchFeeder` Master) |                                        |
+----------------------------------+                                        |
        |  1. Write batch inputs (`WRITE_IN`)                               v
        |  2. Write `doorbell_seq = seq` (`RING_CSR`)            +---------------------+
        |  5. Read batch outputs (`READ_OUT`)                    |  Shared DDR / SRAM  |
        |  6. Compute RTL `last_result_checksum` & wait 5s       |  (`main_ram`)       |
        v                                                        +---------------------+
+----------------------------------+                                        ^
|  `NPUBatchBridgeCSR`             |                                        |
|  (`soc.npu_bridge`)              |<---> VexRiscv Bare-Metal Firmware      |
|   - svc_ctrl (bit0=ready)        |      (`deploy/baremetal/main.c`)       |
|   - in_buf_addr / out_buf_addr   |       3. D-Cache invalidation          |
|   - doorbell_wb_addr             |       4. `litenpu_runner_run()` -------+--> LiteNPU 1..N `TileEngine`
|   - doorbell_seq / done_seq      |          (+ CPU fallback if needed)         (target DMA interface)
|   - batches_completed            |       5. D-Cache flush & `done_seq`
|   - last_result_checksum         |
+----------------------------------+
```

### How each batch runs

1. **Setup (Firmware)**: Allocates 64B-aligned `in_bo` and `out_bo` in DDR, programs `in_buf_addr`, `out_buf_addr`, `doorbell_wb_addr = CSR_NPU_BRIDGE_DOORBELL_SEQ_ADDR`, `sample_in_bytes`, `sample_out_bytes`, `batch_size`, clears `done_seq = 0`, and sets `svc_ctrl = 1` (`ready`).
2. **Input Burst (`WRITE_IN`)**: `FPGAImageBatchFeeder` writes `total_in_words = ((batch_size * sample_in_bytes) + 3) >> 2` 32-bit words over Wishbone to `in_buf_addr`.
3. **Doorbell (`RING_CSR`)**: `FPGAImageBatchFeeder` writes `cur_seq` to `doorbell_wb_addr` (`npu_bridge.doorbell_seq`).
4. **Inference (Firmware + NPU)**: Firmware sees `doorbell_seq != last_seq`, invalidates the VexRiscv D-Cache via `litenpu_bo_sync(dev, in_bo, LITENPU_SYNC_FROM_DEV)`, runs all `batch_size` frames with `litenpu_runner_run()`, zero-pads any trailing `< 4B` tail, computes `sw_crc`, flushes the D-Cache with `litenpu_bo_sync(dev, out_bo, LITENPU_SYNC_TO_DEV)`, and writes `done_seq = cur_seq`.
5. **Readback & Checksum (`READ_OUT`)**: `FPGAImageBatchFeeder` reads `total_out_words = ((batch_size * sample_out_bytes) + 3) >> 2` words from `out_buf_addr`, computes a 1-cycle-per-word rolling hash:
   ```text
   h_0 = 0x811C9DC5
   h_{i+1} = (rotl32(h_i, 5) ^ word_i) + 0x9E3779B9   (mod 2^32)
   ```
   and latches `last_result_checksum`, `last_sample0_word0`, `last_batch_lat_cycles`, and `batches_completed`. Firmware checks `rtl_crc == sw_crc` (`wb_crc_match=PASS`).
6. **Wait (`WAIT_5S`)**: `FPGAImageBatchFeeder` waits `period_cycles` `sys_clk` cycles (`500,000,000` by default = 5.0 s at 100 MHz) and loops to the next batch.

## Prerequisites

Make sure you've completed the [Getting started](../../README.md#getting-started) setup and have the virtual environment activated:

- LiteX ecosystem (LiteX, LiteDRAM, your board's platform package, and `pythondata-*` packages like VexRiscv).
- `riscv64-unknown-elf-gcc` on `PATH` for the LiteX BIOS and bare-metal firmware.
- `litex_term` in the virtual environment for serial boot.
- `openFPGALoader` (optional, for JTAG SRAM loading) and your vendor FPGA toolchain for bitstream builds (see [`targets/README.md`](../../targets/README.md)).

## `build.sh` Reference

By default, outputs go to `${LITENPU_BUILD_DIR:-build}/demo_baremetal` (run from the repo root so relative paths like `build/...` line up cleanly).

| Flag | Default | Description |
|------|---------|-------------|
| `--target <PATH>` | *(required)* | Bare-metal LiteX target script (unless `--reuse-soc-dir` is given) |
| `--output-dir <DIR>` | `${LITENPU_BUILD_DIR:-build}/demo_baremetal` | Output directory (`fpga.bit`, `bios.bin`, `demo_baremetal.{elf,bin}`, `boot.json`, `csr.csv`) |
| `--reuse-soc-dir <DIR>` | — | Reuse an existing LiteX SoC build dir and skip RTL elaboration/synthesis |
| `--no-compile-gateware` | off | Elaborate RTL and build BIOS + firmware + `boot.json`, skipping bitstream synthesis |
| `--no-compile` | off | Elaborate RTL/metadata only (`WANT_GATEWARE=0`, `SKIP_SOFTWARE=1`; stops after staging `csr.csv`/`soc.json` without building BIOS/firmware) |
| `--features <EXPR>` | `CNN` | `HWFeature` preset or expression (`CORE_BASE`, `CNN`, `SEQ_TF`, `VIT`, `CNN+LOWBIT`, `FULL`) |
| `--num-cores <N>` | `1` | Number of parallel `TileEngine` cores (`1..8`) |
| `--tile-m / --tile-n / --tile-k` | target-defined | Tile `M`, `N`, `K` dimensions (defaults depend on the target's DMA width; check `python3 "${TARGET}" --help` or `csr.csv`) |
| `--simd-k / --lanes-n` | `8` | Inner SIMD dot-product width and parallel output lanes |
| `--onchip-arena-kb <KB>` | `64` | On-chip BRAM scratchpad size in KiB |
| `--norm-max-row-bytes <B>` | `4096` | `NormReduceEngine` row buffer capacity in bytes |
| `--npu-clk-freq <HZ>` | — | Optional async `cd_npu` clock frequency in Hz |
| `--sys-clk-freq <HZ>` | — | Optional system clock frequency in Hz |
| `--onnx <PATH>` | — | Compile a quantized `.onnx` or stage a `.pkg.bin` as `model_payload.bin` (`boot.json` sets the load address) |
| `--batch-size <N>` | `4` | Frames per batch sent by `FPGAImageBatchFeeder` |
| `--interval-ms <MS>` | `5000` | Wait time between batches in milliseconds |
| `--without-wb-feeder` | off | Skip `fpga_img_batch_feeder.py` injection (POST + self-test only) |

> **Tip:** `--no-compile-gateware` still builds the BIOS and `demo_baremetal.bin`/`boot.bin`/`boot.json`, whereas `--no-compile` only elaborates gateware metadata.

## Quickstart

### 1. Run the Migen RTL Simulation (No FPGA needed)

Test `FPGAImageBatchFeeder` + `NPUBatchBridgeCSR` + `LiteNPUCore` (`CommandRing v2`) end-to-end across 3 batches and verify exact RTL checksums:

```sh
source env.sh
python3 deploy/baremetal/fpga_img_batch_feeder.py --sim --batches 3 --period-cycles 200
```

### 2. Build Bitstream + Firmware (Default Model)

Point `TARGET` to your bare-metal target script (see [`targets/README.md`](../../targets/README.md)):

```sh
source env.sh
./deploy/baremetal/build.sh \
    --target "${TARGET:?Set TARGET to your bare-metal target script, for example targets/rk_xcku5p_litenpu_baremetal.py}" \
    --features CNN \
    --num-cores 1 \
    --batch-size 4 \
    --interval-ms 5000
```

Add `--no-compile-gateware` if you just want to test firmware compilation without running FPGA synthesis.

### 3. Build with a Custom Quantized ONNX Model

Pass `--onnx` with any quantized INT8/UINT8 QDQ/QLinear `.onnx` (or precompiled `.pkg.bin`). It compiles against `csr.csv` (unsupported ops fall back to CPU via `LITENPU_FALLBACK_AUTO_CPU`) and gets staged in DDR alongside `demo_baremetal.bin`:

```sh
source env.sh
./deploy/baremetal/build.sh \
    --target "${TARGET:?Set TARGET to your bare-metal target script, for example targets/rk_xcku5p_litenpu_baremetal.py}" \
    --onnx path/to/model_int8_qdq.onnx \
    --features CNN \
    --batch-size 4 \
    --interval-ms 5000
```

Already have a bitstream? Swap `--target ...` for `--reuse-soc-dir build/demo_baremetal/soc` to rebuild only `model_payload.bin` and `demo_baremetal.bin` in a few seconds.

### 4. Load the Bitstream & Boot Over Serial

```sh
openFPGALoader -c "${JTAG_CABLE:?Set JTAG_CABLE to your openFPGALoader cable, for example ft2232}" build/demo_baremetal/fpga.bit
litex_term "${UART_PORT:?Set UART_PORT to your serial port, for example <serial-device>}" --speed "${UART_BAUD:-115200}" \
    --serial-boot --images build/demo_baremetal/boot.json
```

You should see:
- `[BAREMETAL-DEMO] NPU clock hz=... source=hw-info|build-macro|sync-clock-fallback`
  (resolved via `litenpu_get_hw_info()` first; falls back to `LITENPU_NPU_CLK_FREQ` build macro, or to the synchronous system clock / 100 MHz with a warning when `source=sync-clock-fallback`)
- `[BAREMETAL-DEMO] SUMMARY ...` / `PER_CORE_JOBS ...` / `GOPS ...` / `RESULT: PASS (0-ULP)`
- `[MODEL-LOAD] ...` and `[MODEL-SELFTEST] PASS (0-ULP) ...`
- `[WB-BRIDGE] ready ...`
- `[WB-BATCH #1] batch=4 ... wb_crc_match=PASS (next FPGA batch in 5s)` every 5 seconds.

## Plugging in Your Own FPGA Logic

To swap `fpga_img_batch_feeder.py` for your real RTL producer:

1. Replace the `synth_word` generator in `FPGAImageBatchFeeder`'s `WRITE_IN` state with your camera / AXI-Stream / ISP DMA writer targeting `bridge.in_buf_addr.storage`.
2. Keep the `RING_CSR` doorbell write (`wb.adr = bridge.doorbell_wb_addr.storage >> 2`, `wb.dat_w = cur_seq`), poll `bridge.done_seq.storage == cur_seq`, and read results from `bridge.out_buf_addr.storage`.
3. Call `add_fpga_img_batch_feeder(soc)` inside your target, or use `fpga_img_batch_feeder.py --inject-target <your_target.py>` to attach the bridge without touching `targets/`.

## Package I/O Bindings & Raw NHWC Layout

- **v6 IO records (LCP2 CONSTANTS):** `compiler/packer.py` (`compile_onnx_to_package`) emits the v6 `PKG_V6` package with 64-byte IO binding records stored inside the LCP2 `CONSTANTS` section (no package trailer; `include_io_bindings` is accepted only for call compatibility). `parse_package` returns a validated v6 `ParsedPackage` and rejects legacy v4/v5/unknown ABIs with `BAD_ABI`.
- **Zero-copy raw NHWC:** `deploy/baremetal/main.c` passes raw quantized DDR buffers straight to `litenpu_runner_run()` / `litenpu_runner_run_multi()` / `litenpu_runner_run_batch_bo()` without host-side transposes (and `litenpu_tensor_view_init()` defaults `layout` to `LITENPU_IO_LAYOUT_RAW`). External FPGA producers writing to `in_buf_addr` should output native hardware-packed NHWC/row-major tensors matching the compiled `.pkg.bin`.
