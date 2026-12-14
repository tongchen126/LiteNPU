# LiteNPU Bare-Metal Platform Demo & External FPGA Wishbone Integration

`demo/baremetal` is the standalone reference integration for deploying LiteNPU
inside **non-Linux FPGA systems** (for example, camera / ISP / industrial vision
boards) where custom FPGA RTL peripherals share a **32-bit Wishbone bus** and
DDR/SRAM with a VexRiscv soft-core and 1..N LiteNPU `TileEngine` cores.

Unlike the standalone `LXSL` UART scheduler, this demo pairs:

1. **BIOS-style Hardware POST (`Phase 1`)** — Runs `litenpu_demo_run_all()`
   across all synthesized `LiteNPUCore` instances, printing 0-ULP verification
   results, per-core job distribution, and measured `GOPS`.
2. **Model Load & Golden Self-Test (`Phase 2`)** — Loads either a user-supplied
   quantized `--onnx` / `.pkg.bin` model staged in DDR (`model_payload.bin`) or
   the compact built-in model (`generated_default_pkg.h`), and verifies 0-ULP
   against `GoldenTileEmulator`.
3. **Continuous External FPGA Wishbone Service Loop (`Phase 3`)** — Enables
   `FPGAImageBatchFeeder` (`demo/baremetal/fpga_img_batch_feeder.py`), a clean
   synthesizable Migen Wishbone Master IP that continuously writes batches of
   frames into shared DDR/SRAM, rings a CSR doorbell over the Wishbone bus,
   waits for LiteNPU inference completion, reads back results over Wishbone,
   verifies a 32-bit RTL checksum, waits 5 seconds (`period_cycles`), and loops.

---

## Architecture & Wishbone Handshake Protocol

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
|   - svc_ctrl (bit0=ready)        |      (`demo/baremetal/main.c`)         |
|   - in_buf_addr / out_buf_addr   |       3. D-Cache invalidation          |
|   - doorbell_wb_addr             |       4. `litenpu_runner_run()` -------+--> LiteNPU 1..N `TileEngine`
|   - doorbell_seq / done_seq      |          (+ CPU fallback if needed)         (target DMA interface)
|   - batches_completed            |       5. D-Cache flush & `done_seq`
|   - last_result_checksum         |
+----------------------------------+
```

### Step-by-Step Handshake

1. **Initialization (Firmware)**: Firmware allocates 64B-aligned `in_bo` and
   `out_bo` in DDR, programs `in_buf_addr`, `out_buf_addr`,
   `doorbell_wb_addr = CSR_NPU_BRIDGE_DOORBELL_SEQ_ADDR`, `sample_in_bytes`,
   `sample_out_bytes`, `batch_size`, clears `done_seq = 0`, and sets
   `svc_ctrl = 1` (`ready`).
2. **Input Burst (`WRITE_IN`)**: `FPGAImageBatchFeeder` writes
   `total_in_words = ((batch_size * sample_in_bytes) + 3) >> 2` deterministic
   32-bit words over Wishbone to `in_buf_addr`.
3. **Wishbone Doorbell (`RING_CSR`)**: `FPGAImageBatchFeeder` performs a 32-bit
   Wishbone write of `cur_seq` to `doorbell_wb_addr` (`npu_bridge.doorbell_seq`).
4. **Coherent Inference (NPU Subsystem)**: Firmware detects `doorbell_seq != last_seq`,
   calls `litenpu_bo_sync(in_bo, LITENPU_SYNC_FROM_DEV)` (invalidating VexRiscv
   D-Cache), executes all `batch_size` frames with `litenpu_runner_run()`,
   zero-pads any trailing `< 4B` tail, computes `sw_crc`, calls
   `litenpu_bo_sync(out_bo, LITENPU_SYNC_TO_DEV)` (flushing VexRiscv D-Cache),
   and writes `done_seq = cur_seq`.
5. **Output Readback & RTL Checksum (`READ_OUT`)**: `FPGAImageBatchFeeder` reads
   all `total_out_words = ((batch_size * sample_out_bytes) + 3) >> 2` words from
   `out_buf_addr`, computes the 1-cycle-per-word rolling hash:
   ```text
   h_0 = 0x811C9DC5
   h_{i+1} = (rotl32(h_i, 5) ^ word_i) + 0x9E3779B9   (mod 2^32)
   ```
   and latches `last_result_checksum`, `last_sample0_word0`,
   `last_batch_lat_cycles`, and `batches_completed`. Firmware asserts
   `rtl_crc == sw_crc` (`wb_crc_match=PASS`).
6. **Continuous Interval Wait (`WAIT_5S`)**: `FPGAImageBatchFeeder` waits
   `period_cycles` `sys_clk` cycles (default `500,000,000` cycles = 5.0 s at
   100 MHz) and loops continuously to the next batch.

---

## Prerequisites

Complete the repository [environment bootstrap](../../README.md#1-prepare-the-environment), then verify the following in the same activated virtual environment:

- The LiteX ecosystem (LiteX, LiteDRAM, and the platform package required by the target) and matching `pythondata-*` packages such as the VexRiscv CPU are installed.
- `riscv64-unknown-elf-gcc` is on `PATH` for the LiteX BIOS and bare-metal firmware.
- `litex_term` is available from the virtual environment for serial boot.
- `openFPGALoader` is optional; install it only if you program volatile SRAM over JTAG with that tool. A bitstream still requires a vendor FPGA toolchain (see the [target guide](../../targets/README.md)).

## `build.sh` Parameter Reference

All artifacts default under `${LITENPU_BUILD_DIR:-build}/demo_baremetal`
(controlled by `env.sh` and `--output-dir`). Relative `LITENPU_BUILD_DIR` values are resolved against the repository root, not against the current working directory. `--output-dir` and `--reuse-soc-dir` are resolved by the shell, so their relative values depend on where you run the script; the `build/...` examples below assume the repository root.

| Flag | Default | Description |
|------|---------|-------------|
| `--target <PATH>` | *(required)* | Compatible LiteX bare-metal target script, unless `--reuse-soc-dir` is given |
| `--output-dir <DIR>` | `${LITENPU_BUILD_DIR:-build}/demo_baremetal` | Output bundle directory (`fpga.bit`, `bios.bin`, `demo_baremetal.{elf,bin}`, `boot.json`, `csr.csv`) |
| `--reuse-soc-dir <DIR>` | — | Reuse an existing LiteX SoC build dir (skips target elaboration/synthesis) |
| `--no-compile-gateware` | off | Elaborate RTL, build the BIOS, and build the demo firmware/`boot.json`; skip bitstream generation |
| `--no-compile` | off | Gateware elaboration only. Sets both `WANT_GATEWARE=0` and `SKIP_SOFTWARE=1` and forwards `--no-compile-gateware --no-compile-software`; when building from `--target`, it exits after staging `csr.csv`/`soc.json` without building the BIOS/firmware or writing `boot.bin`/`boot.json` |
| `--features <EXPR>` | `CNN` | `HWFeature` preset/expression (`CORE_BASE`, `CNN`, `SEQ_TF`, `VIT`, `CNN+LOWBIT`, `FULL`) |
| `--num-cores <N>` | `1` | Parallel `TileEngine` core count (`1..8`) |
| `--tile-m / --tile-n / --tile-k` | target-defined | TileEngine `M`, `N`, `K` tile dimensions; the wrapper only forwards them, and each target chooses its own defaults (not universally `16`) |
| `--simd-k / --lanes-n` | `8` | Inner SIMD dot-product width and parallel output lanes |
| `--onchip-arena-kb <KB>` | `64` | On-chip BRAM activation scratchpad size in KiB |
| `--norm-max-row-bytes <B>` | `4096` | `NormReduceEngine` row buffer capacity in bytes |
| `--npu-clk-freq <HZ>` | — | Optional asynchronous `cd_npu` frequency in Hz |
| `--sys-clk-freq <HZ>` | — | Optional system clock frequency in Hz |
| `--onnx <PATH>` | — | Compile a supported quantized `.onnx` or stage a `.pkg.bin` as `model_payload.bin`. `boot.json` records the load address for the target's memory layout. |
| `--batch-size <N>` | `4` | Frames per batch sent by `FPGAImageBatchFeeder` |
| `--interval-ms <MS>` | `5000` | Inter-batch wait interval in milliseconds (`5000` = 5 s) |
| `--without-wb-feeder` | off | Disable `fpga_img_batch_feeder.py` injection (POST + self-test only) |

`--no-compile` is not an alias for `--no-compile-gateware` in this wrapper. Use `--no-compile-gateware` to elaborate the SoC and still build the BIOS plus the bare-metal firmware, including `demo_baremetal.bin`, `boot.bin`, and `boot.json`. Use `--no-compile` only for a gateware/metadata-only elaboration pass.

The tile geometry defaults come from the selected target, not from this wrapper. Run `python3 "${TARGET}" --help` and inspect the resulting `csr.csv` rather than assuming `--tile-m/--tile-n/--tile-k` are `16`; see the [target guide](../../targets/README.md) for how geometry depends on the target's DMA width and memory path.

---

## Quickstart Commands

### 1. Fast Migen RTL Simulation (No FPGA Required)

Verify `FPGAImageBatchFeeder` + `NPUBatchBridgeCSR` + `LiteNPUCore` (`CommandRing v2`)
end-to-end across 3 consecutive batches with 0-ULP output and exact RTL checksums:

```sh
source env.sh
python3 demo/baremetal/fpga_img_batch_feeder.py --sim --batches 3 --period-cycles 200
```

### 2. Build Bitstream + Bare-Metal Firmware (Default Model)

Set `TARGET` to a compatible bare-metal target script. A target either builds on a platform provided by `litex-boards` or supplies its own platform; the [target guide](../../targets/README.md) lists the reference examples and their dependencies.

```sh
source env.sh
./demo/baremetal/build.sh \
    --target "${TARGET:?Set TARGET to your bare-metal target script}" \
    --features CNN \
    --num-cores 1 \
    --batch-size 4 \
    --interval-ms 5000
```

To test firmware compilation without running FPGA synthesis, add `--no-compile-gateware`.

### 3. Build with a Custom Quantized ONNX Model (`--onnx`)

Any quantized INT8/UINT8 QDQ/QLinear `.onnx` model (or `.pkg.bin`) is compiled
against the generated `csr.csv` (unsupported ops automatically fall back to CPU
via `LITENPU_FALLBACK_AUTO_CPU`) and staged in DDR before `demo_baremetal.bin`:

```sh
source env.sh
./demo/baremetal/build.sh \
    --target "${TARGET:?Set TARGET to your bare-metal target script}" \
    --onnx path/to/model_int8_qdq.onnx \
    --features CNN \
    --batch-size 4 \
    --interval-ms 5000
```

If you already built the bitstream, swap `--target ...` for `--reuse-soc-dir build/demo_baremetal/soc`
to recompile only `model_payload.bin` + `demo_baremetal.bin` in seconds. Run this from the repository root: `--reuse-soc-dir` is resolved relative to the current working directory, while a relative `LITENPU_BUILD_DIR` is rooted at the repository.

### 4. Load Volatile SRAM Bitstream & Boot Over Serial

Program the bitstream into volatile SRAM with the programmer for your target. For example, if your target uses `openFPGALoader`, set `JTAG_CABLE` to its cable name. Set `UART_PORT` to the host serial device and `UART_BAUD` to the target's console rate:

```sh
openFPGALoader -c "${JTAG_CABLE:?Set JTAG_CABLE}" build/demo_baremetal/fpga.bit
litex_term "${UART_PORT:?Set UART_PORT}" --speed "${UART_BAUD:?Set UART_BAUD}" \
    --serial-boot --images build/demo_baremetal/boot.json
```

Expected serial output:
- `[BAREMETAL-DEMO] SUMMARY ...` / `PER_CORE_JOBS ...` / `GOPS ...` / `RESULT: PASS (0-ULP)`
- `[MODEL-LOAD] ...` and `[MODEL-SELFTEST] PASS (0-ULP) ...`
- `[WB-BRIDGE] ready ...`
- `[WB-BATCH #1] batch=4 ... wb_crc_match=PASS (next FPGA batch in 5s)` repeating every 5 seconds.

---

## Adapting `fpga_img_batch_feeder.py` to Your Own FPGA IP

1. Replace the `synth_word` generator in `FPGAImageBatchFeeder`'s `WRITE_IN` state
   with your camera / AXI-Stream / ISP DMA burst producer writing frames into
   `bridge.in_buf_addr.storage`.
2. Keep the `RING_CSR` write (`wb.adr = bridge.doorbell_wb_addr.storage >> 2`,
   `wb.dat_w = cur_seq`), wait for `bridge.done_seq.storage == cur_seq`, and
   read results from `bridge.out_buf_addr.storage`.
3. Use `add_fpga_img_batch_feeder(soc)` directly inside your board target, or
   keep using `fpga_img_batch_feeder.py --inject-target <your_target.py>` to
   attach the Wishbone bridge to any LiteX SoC without modifying `targets/`.

---

## Package I/O Bindings & Raw NHWC Layout Invariant

- **1-IO `PackageIOBinding` trailer by default**: `compiler/packer.py` (`compile_onnx_to_package` / `serialize_package`) defaults to `include_io_bindings=True`, appending the 64-byte `litenpu_pkg_io_binding_t` trailer (`byte_size`, `dtype`, `zp`, `scale`, `shape`, and `IO_LAYOUT_*` metadata) even for 1-input/1-output `.pkg.bin` bundles. Pass `include_io_bindings=False` in Python only if a legacy bare-metal consumer requires the header-only format without an I/O trailer.
- **Zero-copy raw NHWC/native DMA preserved**: `demo/baremetal/main.c` passes raw quantized DDR buffers directly to `litenpu_runner_run()` / `litenpu_runner_run_multi()` / `litenpu_runner_run_batch_bo()` with zero host-side layout transposition (and in the unified `litenpu.h` session API, `litenpu_tensor_view_init()` likewise defaults `layout` to `LITENPU_IO_LAYOUT_RAW`). External FPGA producers writing to `in_buf_addr` should continue supplying native hardware-packed NHWC/row-major tensors matching the compiled `.pkg.bin`.
