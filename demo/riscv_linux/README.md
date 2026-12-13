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

---

## `/dev/npu` Driver, Multi-Card Addressing, Layout Semantics & Framework Adapters

### 1. Unified `litenpu_npu.ko` (`/dev/npu`) & Multi-Device URI Addressing

- **`--npu-driver npu` (default)**: `demo/riscv_linux/build.sh` defaults to `--npu-driver npu`, emitting `litex,npu` Device-Tree bindings and compiling `litenpu_npu.ko` (`driver/kernel/bus/npu_platform.c` + shared `driver/kernel/core/`). Pass `--npu-driver uio` only for legacy `uio://` (`/dev/uio*`) bring-up.
- **Multi-device / URI addressing**: `litenpu_diag --list` enumerates active `/dev/npu*` character devices and `/sys/class/npu/npu*/device`. Applications and adapters accept `npu://`, `npu://0`, `npu://1`, `npu:///dev/npu0`, or `LITENPU_DEVICE_URI`. Explicit absent indices (e.g., `npu://1` on a single-core/single-device SoC) strictly return `LITENPU_ERR_NOT_FOUND` without silent fallback.
- **Shared kernel arbitration**: `litenpu_npu.ko` enforces per-fd BO isolation, runtime-tunable `per_fd_quota_bytes` via sysfs, multi-process concurrency (`--multiprocess`), and deterministic resource cleanup on `SIGKILL` (`--test-kill9`).

### 2. Transparent `litenpu_tensor_view_t.layout` (`RAW` vs. `LOGICAL`)

- `litenpu_tensor_view_init()` defaults `view.layout` to `LITENPU_IO_LAYOUT_RAW` (`0`), preserving **zero-copy raw NHWC/native** quantized buffer semantics for `demo_riscv_linux`, `post_linux`, and `demo_post`.
- Framework adapters (`liblitenpu_ort.so` and `liblitenpu_et.a`) set `view.layout = LITENPU_IO_LAYOUT_LOGICAL` (`4`), enabling `litenpu_session` to perform transparent FP32 quantization/dequantization and `NCHW <-> NHWC` (4D) or `NCL <-> NLC` (3D) layout transposes driven by each `.pkg.bin` package's 64-byte `PackageIOBinding` metadata.

### 3. ONNX Runtime Adapter (`liblitenpu_ort.so` & `ort_plugin_runner_c`) on RV32IMA

Cross-compile `liblitenpu.so`, `liblitenpu_ort.so`, and the pure C99 `ort_plugin_runner_c` (`dlopen`s `liblitenpu_ort.so` and invokes `RegisterCustomOps` over a real-ABI `OrtApiBase`/`OrtApi` table without external ORT headers) using the cached `rv32ima-linux-musl-gcc` toolchain:

```sh
source env.sh
make -C driver OUT_DIR=build/rv32_drv \
    CC=build/riscv_linux_cache/bin/rv32ima-linux-musl-gcc \
    AR=build/riscv_linux_cache/bin/rv32ima-linux-musl-ar \
    all ort_plugin

make -C adapters/onnxruntime OUT_DIR=build/rv32_ort DRV_DIR=build/rv32_drv \
    CC=build/riscv_linux_cache/bin/rv32ima-linux-musl-gcc \
    AR=build/riscv_linux_cache/bin/rv32ima-linux-musl-ar \
    runner_c
```

Run under host `qemu-riscv32` (`mock://`) or inside FPGA RISC-V Linux (`npu://` after staging `liblitenpu.so`, `liblitenpu_ort.so`, `ort_plugin_runner_c`, and test vectors):

```sh
# Host qemu-riscv32 emulation check
LD_LIBRARY_PATH=build/rv32_drv qemu-riscv32 -L build/riscv_linux_cache/sysroot \
    build/rv32_ort/ort_plugin_runner_c \
    --plugin build/rv32_drv/liblitenpu_ort.so \
    --pkg build/rv32_ort/sub.pkg.bin \
    --in build/rv32_ort/in_fp32.bin \
    --ref build/rv32_ort/ref_fp32.bin \
    --uri mock:// --tol 0.0

# On-board FPGA RISC-V Linux execution
LITENPU_DEVICE_URI=npu:// ./ort_plugin_runner_c \
    --plugin ./liblitenpu_ort.so \
    --pkg model.pkg.bin \
    --in in_fp32.bin --ref ref_fp32.bin --tol 0.0
```

### 4. ExecuTorch Adapter (`liblitenpu_et.a` & `et_runner_rv32`) on RV32IMA

Export `.pte` models on the host using `adapters/executorch/aot_partitioner.py` (`LiteNPUPartitioner` / `export_to_litenpu_pte` inside an isolated `${LITENPU_BUILD_DIR:-build}/et_venv`), then cross-compile ExecuTorch portable kernels, `liblitenpu_et.a`, and zero-RVC pure RV32IMA `et_runner_rv32` (backed by `adapters/executorch/rv32_cxx_abi.cpp` + `musl-rv32ima.specs` + pure `rv32ia` `libgcc.a`):

```sh
source env.sh
./adapters/executorch/build_et_runtime.sh \
    --arch rv32ima \
    --driver-dir build/rv32_drv \
    --output-dir build/rv32_et \
    --rv32-cache-dir build/riscv_linux_cache \
    --executorch-src build/executorch_src \
    --python build/et_venv/bin/python
```

*(Requires the `build_system_images.sh` `rv32ima` sysroot/wrappers, `riscv64-unknown-elf-gcc`, and `riscv32-amd-linux-gnu-g++` via `LITEX_ENV_VIVADO` / `litenpu_source_vivado`.)*

Run under host `qemu-riscv32` or on-board FPGA RISC-V Linux:

```sh
# Host qemu-riscv32 emulation check
LITENPU_ALLOW_MOCK_FALLBACK=1 qemu-riscv32 -L build/riscv_linux_cache/sysroot \
    build/rv32_et/et_runner_rv32 \
    --pte build/rv32_et/model.pte \
    --in build/rv32_et/in_0.bin \
    --ref build/rv32_et/ref_0.bin \
    --tol 0.0

# On-board FPGA RISC-V Linux execution
LITENPU_DEVICE_URI=npu:// ./et_runner_rv32 \
    --pte model.pte --in in_0.bin --ref ref_0.bin --tol 0.0
```

- **Transcendental CPU fallback `libm` tolerance**: Delegated LiteNPU subgraphs remain strictly `0-ULP` across x86_64 and RV32IMA. On hybrid graphs whose ExecuTorch portable CPU fallback nodes invoke transcendental `libm` routines (such as `tanhf` for `aten::tanh.out`), RV32IMA `musl` `libm` and x86_64 `glibc` `libm` can differ by up to `1 ULP` (`~1e-7` float32) — pass `--tol 1e-6` when verifying against x86_64-generated FP32 golden references.
