# LiteNPU RISC-V Soft-Core Linux Demo (Mode 4)

`demo/riscv_linux` provides the complete, self-contained **Mode 4** FPGA
deployment stack for running **Linux 6.6 LTS** on a single-core, zero-`sbt`
**VexRiscv-SMP** (`rv32ima_zicsr_zifencei`, Sv32 MMU) soft-core inside a LiteX
SoC alongside 1..8 parallel `LiteNPUCore` (`CommandRing v2`) engines.

---

## Architecture Overview

```text
+-----------------------------------------------------------------------------+
|  User Space (RV32IMA musl-1.2.5 + BusyBox)                                  |
|   - Boot-time POST: `/usr/bin/demo_post --uri uio://`                       |
|   - Interactive  : `demo_riscv_linux --uri uio://`, `litenpu_diag --uri uio://`
|   - Runtime lib  : `/usr/lib/liblitenpu.so` (`backend_linux_uio.c`)         |
|       * Discovers `/dev/uio*` & `/proc/device-tree/reserved-memory`         |
|       * Translates `dma-ranges` (`phys_addr - 0x40000000` NativePort offset)|
|       * VexRiscv D-Cache flush (`.word 0x0000500f; fence iorw, iorw`)       |
|       * `poll()` + `read()`/`write(1)` interrupt waiting via UIO            |
+------------------------------------+----------------------------------------+
                                     |  mmap(/dev/uioX, /dev/mem) + PLIC IRQ
+------------------------------------v----------------------------------------+
|  Linux 6.6 LTS Kernel (Sv32, OpenSBI FW_JUMP @ 0x40f00000)                  |
|   - `liteuart` (`ttyLXU0`), `litex_soc_controller`, `sifive_plic`           |
|   - Loadable modules: `uio.ko` + `uio_pdrv_genirq.ko of_id=generic-uio`     |
|   - Device Tree (`rv32.dtb`): `litenpu0..N-1`, `dma-ranges`, `no-map` pool  |
+------------------------------------+----------------------------------------+
                                     |  32-bit CSRs + 128-bit LiteDRAM NativePort
+------------------------------------v----------------------------------------+
|  FPGA SoC (`targets/xc7k70t_litenpu_riscv_linux.py` or any board target)    |
|   - `VexRiscvSMP` (`Cc1_..._Ldw128_Ood`) + DDR2/DDR3 + 1..8 `LiteNPUCore`   |
+-----------------------------------------------------------------------------+
```

### Boot & Execution Flow

1. **LiteX BIOS** initializes DDR2, receives `boot.json` artifacts over serial
   (or SDCard), and jumps to **OpenSBI** at `0x40f00000`.
2. **OpenSBI (`FW_JUMP`)** installs SBI runtime services and jumps to the Linux
   6.6 `Image` at `0x40000000` with `rv32.dtb` at `0x40ef0000`.
3. **PID 1 (`/init` in `rootfs_overlay/init`)**:
   - Mounts `/proc`, `/sys`, `/dev` (`devtmpfs`), `/tmp`, and `/dev/pts`.
   - Inserts `/lib/modules/uio.ko` and `/lib/modules/uio_pdrv_genirq.ko of_id=generic-uio`.
   - Lists discovered `/dev/uio*` and `/sys/class/uio/uio*/name`.
   - Automatically runs `/usr/bin/demo_post --uri uio://` (BIOS-style Power-On
     Self-Test verifying 0-ULP + GOPS across all synthesized cores).
   - Prints the staged model paths (`/usr/share/litenpu/model.pkg.bin`,
     `/usr/share/litenpu/samples.bin`) and interactive commands, then drops to
     an interactive `/bin/sh` prompt without auto-running `demo_riscv_linux`.

---

## Memory Map (`boot.json` & `reserved-memory`)

For a 256 MiB DDR2 target (`MAIN_RAM_BASE = 0x40000000`, `size = 0x10000000`)
with default `--dma-pool-mb 64`:

| Physical Address Range | Artifact / Region | Notes |
|---|---|---|
| `0x40000000 .. 0x40eeffff` | `Image` | Linux 6.6 `rv32ima` kernel (`< 14.9 MiB`) |
| `0x40ef0000 .. 0x40efffff` | `rv32.dtb` | Patched Device Tree (`64 KiB` slot) |
| `0x40f00000 .. 0x40ffffff` | `opensbi.bin` | OpenSBI `fw_jump.bin` (loaded **last** in `boot.json`) |
| `0x41000000 .. 0x4bffffff` | `rootfs.cpio.gz` | Initramfs (`BusyBox` + `musl` + `liblitenpu.so` + model) |
| `0x4c000000 .. 0x4fffffff` | `litenpu_dma` (`no-map`) | Zero-copy `reserved-memory` DMA pool (`64 MiB`) |

`gen_dts.py` injects `dma-ranges = <0x00000000 0x40000000 0x10000000>;` into
`soc { ... }` so `backend_linux_uio.c` automatically converts CPU physical
addresses in `0x4c000000..` into 128-bit `LiteDRAMNativePort` DMA offsets
(`0x0c000000..`), and issues VexRiscv `.word 0x0000500f` D-Cache writeback /
invalidate instructions at DMA boundaries.

---

## `build.sh` Parameter Reference

All outputs default under `${LITENPU_BUILD_DIR:-build}/demo_riscv_linux`
(override with `--output-dir` or `OUTPUT_DIR`). Cached OpenSBI, Linux, musl,
and BusyBox artifacts live under `${LITENPU_RISCV_CACHE_DIR:-${LITENPU_BUILD_DIR:-build}/riscv_linux_cache}`.

| Flag | Default | Description |
|---|---|---|
| `--target <PATH>` | *(required)* | LiteX RISC-V Linux SoC target script (e.g. `targets/xc7k70t_litenpu_riscv_linux.py`), unless `--reuse-soc-dir` is given |
| `--reuse-soc-dir <DIR>` | — | Reuse an existing LiteX build directory (`csr.csv`, `soc.json`, `bios.bin`, `fpga.bit`) |
| `--output-dir <DIR>` | `${LITENPU_BUILD_DIR:-build}/demo_riscv_linux` | Output bundle directory |
| `--no-compile-gateware` | off | Elaborate SoC Verilog + `csr.csv` + `soc.json` + BIOS only; skip Vivado PnR |
| `--no-compile` | off | Alias for `--no-compile-gateware` |
| `--skip-host-build` | off | Skip software compilation in `--skip-linux-image` mode |
| `--skip-linux-image` | off | Skip OpenSBI/Linux/rootfs assembly; build SoC + userspace SW + `rv32.dts`/`.dtb` + model bundle only |
| `--onnx <PATH>` | *(auto CNN/MLP)* | Custom quantized `.onnx` or `.pkg.bin` staged into `/usr/share/litenpu/model.pkg.bin` |
| `--samples <N>` | `4` | Number of deterministic golden samples generated into `samples.bin` |
| `--dma-pool-mb <MB>` | `64` | Device-Tree `reserved-memory` zero-copy NPU DMA pool size in MiB |
| `--baudrate <N>` | `115200` | LiteUART console baud rate injected into DT `bootargs` |
| `--features <EXPR>` | `CNN` | `HWFeature` preset/expression (`CORE_BASE`, `CNN`, `SEQ_TF`, `VIT`, `CNN+LOWBIT`, `FULL`) |
| `--num-cores <N>` | `1` | Parallel `LiteNPUCore` instances (`1..8`) |
| `--tile-m / --tile-n / --tile-k` | `16` | TileEngine `M`, `N`, `K` tile dimensions |
| `--simd-k / --lanes-n` | `8` | Inner SIMD width and output-channel lanes |
| `--onchip-arena-kb <KB>` | `64` | Per-core synchronous BRAM scratchpad in KiB (`AddrSpaceID=7`) |
| `--norm-max-row-bytes <B>` | `4096` | `NormReduceEngine` maximum row buffer width in bytes |
| `--npu-clk-freq <HZ>` | — | Optional async `TileEngine` clock frequency in Hz |
| `--sys-clk-freq <HZ>` | `100e6` | System / Wishbone clock frequency in Hz |

---

## Environment Variable Overrides

Used by `build_system_images.sh` and `build.sh`:

| Variable | Effect |
|---|---|
| `LITENPU_BUILD_DIR` | Base relative build directory (default: `build`, configured via `env.sh`) |
| `LITENPU_RISCV_CACHE_DIR` | Override cache directory for downloaded sources & prebuilt system images |
| `LITENPU_RISCV_OPENSBI_BIN` | Use a prebuilt `opensbi.bin` instead of building OpenSBI |
| `LITENPU_RISCV_KERNEL_IMAGE` | Use a prebuilt Linux `Image` (pair with `LITENPU_RISCV_MODULES_DIR`) |
| `LITENPU_RISCV_MODULES_DIR` | Directory containing prebuilt `uio.ko` and `uio_pdrv_genirq.ko` |
| `LITENPU_RISCV_SYSROOT` | Prebuilt RV32IMA `musl` sysroot directory |
| `LITENPU_RISCV_BUSYBOX_ROOT` | Prebuilt BusyBox rootfs base directory |
| `RISCV_LINUX_CROSS_COMPILE` | Prebuilt userspace cross-compiler prefix (skips `musl` toolchain wrapper build) |
| `CROSS_CC` / `CC`, `CROSS_AR` / `AR` | Compiler/archiver override when `--skip-linux-image` is set |

---

## Quickstart Commands

### 1. Build Full FPGA Bitstream + Linux Bundle

```sh
source env.sh
./demo/riscv_linux/build.sh \
    --target targets/xc7k70t_litenpu_riscv_linux.py \
    --features CNN \
    --num-cores 1
```

To iterate rapidly on a custom `.onnx` model or `demo_riscv_linux.c` without
re-running Vivado synthesis, reuse the elaborated/synthesized SoC directory:

```sh
./demo/riscv_linux/build.sh \
    --reuse-soc-dir build/demo_riscv_linux \
    --onnx path/to/model_int8_qdq.onnx \
    --samples 8
```

For fast host-side software + DTS smoke builds without downloading/building Linux:

```sh
./demo/riscv_linux/build.sh \
    --target targets/xc7k70t_litenpu_riscv_linux.py \
    --no-compile-gateware \
    --skip-linux-image
```

### 2. Load Bitstream & Boot Linux Over Serial

```sh
openFPGALoader -c digilent_hs2 build/demo_riscv_linux/fpga.bit
litex_term /dev/ttyUSB0 --speed 115200 --serial-boot --images build/demo_riscv_linux/boot.json
```

### 3. Interactive Commands Inside FPGA Linux Shell

After `/init` finishes loading UIO modules and running `demo_post --uri uio://`:

```sh
demo_riscv_linux --uri uio://
demo_riscv_linux --uri uio:// --user-buf
demo_riscv_linux --uri uio:// --no-irq
litenpu_diag --uri uio://
demo_post --uri uio://
```

---

## Walkthrough of `demo_riscv_linux.c`

`demo/riscv_linux/demo_riscv_linux.c` is a clean C11 reference application
linked dynamically against `liblitenpu.so` (`Makefile`):

1. **Backend Initialization & Device Open**: Calls `litenpu_linux_init()` and
   `litenpu_open_uri(uri, &dev_cfg, &dev)` (default `uio://`; also supports
   `mock://` on host) with `enable_irqs = true` unless `--no-irq` is passed.
2. **Hardware Capability Discovery**: Queries `litenpu_get_num_cores(dev)` and
   `litenpu_get_core_caps(dev, core, &caps)` to inspect `tile_m/n/k`,
   `simd_k x lanes_n`, `feature_mask`, `onchip_arena_bytes`, and `dma_phys_offset`.
3. **Model Load & Session Creation**: Loads `/usr/share/litenpu/model.pkg.bin`
   via `litenpu_model_load_file()` with `LITENPU_FALLBACK_AUTO_CPU` (or
   `LITENPU_FALLBACK_DISABLED` under `--strict-hw`), inspects input/output
   `litenpu_io_info_t` descriptors, and creates a `litenpu_session_t`.
4. **Zero-Copy BO vs. User-Space Buffer Binding**:
   - `--zero-copy` (default): Allocates 64B-aligned DMA Buffer Objects via
     `litenpu_bo_alloc()` backed by the `reserved-memory` pool and passes both
     `litenpu_bo_host_ptr()` and `litenpu_bo_dev_addr()` in `litenpu_tensor_view_t`.
   - `--user-buf`: Allocates normal heap buffers (`calloc`) and sets
     `phys_addr = LITENPU_DEV_ADDR_INVALID` so the runtime stages/syncs tensors.
5. **Inference & 0-ULP Verification**: Parses `samples.bin` (`"LNSM"` v1),
   executes `litenpu_session_run()`, measures per-sample latency / `hw_cycles` /
   `stall_cycles` / `GOPS` + PLIC `irq_wakeups`, and asserts `max_ulp == 0`
   element-by-element against the `GoldenTileEmulator` outputs.
