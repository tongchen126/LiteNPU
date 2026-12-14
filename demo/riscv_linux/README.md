# LiteNPU RISC-V Soft-Core Linux Demo (Mode 4)

`demo/riscv_linux` provides the complete, self-contained **Mode 4** FPGA
deployment stack for running **Linux 6.6 LTS** on a single-core, zero-`sbt`
**VexRiscv-SMP** (`rv32ima_zicsr_zifencei`, Sv32 MMU) soft-core inside a LiteX
SoC alongside 1..8 parallel `LiteNPUCore` (`CommandRing v2`) engines.

---

## Architecture Overview

This diagram shows the optional UIO path. The default `--npu-driver npu` build uses `/dev/npu*` instead. Both paths use the memory map exported by the selected LiteX target.

```text
+-----------------------------------------------------------------------------+
|  User Space (RV32IMA musl-1.2.5 + BusyBox)                                  |
|   - Boot-time POST: `/usr/bin/demo_post --uri uio://`                       |
|   - Interactive  : `demo_riscv_linux --uri uio://`, `litenpu_diag --uri uio://`
|   - Runtime lib  : `/usr/lib/liblitenpu.so` (`backend_linux_uio.c`)         |
|       * Discovers `/dev/uio*` & `/proc/device-tree/reserved-memory`         |
|       * Uses device-tree `dma-ranges` to translate DMA addresses          |
|       * VexRiscv D-Cache flush (`.word 0x0000500f; fence iorw, iorw`)       |
|       * `poll()` + `read()`/`write(1)` interrupt waiting via UIO            |
+------------------------------------+----------------------------------------+
                                     |  mmap(/dev/uioX, /dev/mem) + PLIC IRQ
+------------------------------------v----------------------------------------+
|  Linux 6.6 LTS Kernel (Sv32, booted via OpenSBI FW_JUMP)                    |
|   - `liteuart` (`ttyLXU0`), `litex_soc_controller`, `sifive_plic`           |
|   - Loadable modules: `uio.ko` + `uio_pdrv_genirq.ko of_id=generic-uio`     |
|   - Device Tree (`rv32.dtb`): `litenpu0..N-1`, `dma-ranges`, `no-map` pool  |
+------------------------------------+----------------------------------------+
                                     |  32-bit CSRs + target DMA interface
+------------------------------------v----------------------------------------+
|  FPGA SoC selected by `--target`                                          |
|   - VexRiscv-SMP, system memory, and one or more `LiteNPUCore` instances    |
+-----------------------------------------------------------------------------+
```

### Boot & Execution Flow

1. **LiteX BIOS** initializes memory, loads the artifacts listed in `boot.json`
   via serial boot (or SD card if supported by the target), and jumps to **OpenSBI**.
2. **OpenSBI (`FW_JUMP`)** installs SBI runtime services and jumps to the Linux
   kernel `Image` with the generated `rv32.dtb`. The build derives the load
   addresses from `main_ram` in `soc.json`.
3. **PID 1 (`/init` in `rootfs_overlay/init`)**:
   - Mounts `/proc`, `/sys`, `/dev` (`devtmpfs`), `/tmp`, and `/dev/pts`.
   - Loads the NPU or UIO driver selected by the build and lists the device nodes.
   - Automatically runs `/usr/bin/demo_post` against the selected driver (Power-On
     Self-Test verifying 0-ULP + GOPS across all synthesized cores).
   - Prints the staged model paths (`/usr/share/litenpu/model.pkg.bin`,
     `/usr/share/litenpu/samples.bin`) and interactive commands, then drops to
     an interactive `/bin/sh` prompt without auto-running `demo_riscv_linux`.

---

## Memory Map (`boot.json` & `reserved-memory`)

The build uses the target's `main_ram` region and reserves the DMA pool at its
upper end. **Example:** for 256 MiB of RAM at `0x40000000` with a 64 MiB DMA pool:

| Physical Address Range | Artifact / Region | Notes |
|---|---|---|
| `0x40000000 .. 0x40eeffff` | `Image` | Linux 6.6 `rv32ima` kernel (`< 14.9 MiB`) |
| `0x40ef0000 .. 0x40efffff` | `rv32.dtb` | Patched Device Tree (`64 KiB` slot) |
| `0x40f00000 .. 0x40ffffff` | `opensbi.bin` | OpenSBI `fw_jump.bin` (loaded **last** in `boot.json`) |
| `0x41000000 .. 0x4bffffff` | `rootfs.cpio.gz` | Initramfs (`BusyBox` + `musl` + `liblitenpu.so` + model) |
| `0x4c000000 .. 0x4fffffff` | `litenpu_dma` (`no-map`) | Zero-copy `reserved-memory` DMA pool (`64 MiB`) |

`gen_dts.py` sets `dma-ranges` from the exported memory and DMA configuration.
For example, if NativePort DMA addresses start at zero in the layout above,
CPU physical address `0x4c000000` maps to DMA address `0x0c000000`. The UIO
backend uses this mapping and handles cache maintenance at DMA boundaries.

---

## Prerequisites

Complete the repository [environment bootstrap](../../README.md#1-prepare-the-environment) and `source env.sh` in every shell. The active virtual environment must contain LiteX, the platform package used by your target (`litex-boards` or a target-supplied platform), and matching `pythondata-*` packages.

A full build needs **two different RISC-V compilers**:

- `riscv64-unknown-elf-gcc` builds the LiteX BIOS, OpenSBI, the Linux kernel, and bare-metal firmware; `build_system_images.sh` also uses its pure rv32ia `libgcc.a` when assembling the musl toolchain. Debian/Ubuntu package: `gcc-riscv64-unknown-elf` (plus `binutils-riscv64-unknown-elf`).
- `riscv64-linux-gnu-gcc` is the host RISC-V Linux compiler used to build the musl sysroot/toolchain wrapper and the userspace stack. Debian/Ubuntu package: `gcc-riscv64-linux-gnu` (plus `binutils-riscv64-linux-gnu`). `build_system_images.sh` also accepts `riscv32-linux-gnu-gcc`, `riscv32-amd-linux-gnu-gcc`, or `riscv64-unknown-linux-gnu-gcc`.

`build_system_images.sh` downloads and builds OpenSBI, Linux, musl, and BusyBox on the first full build, so also install the host build dependencies (Debian/Ubuntu names):

```sh
sudo apt install gcc-riscv64-unknown-elf binutils-riscv64-unknown-elf \
    gcc-riscv64-linux-gnu binutils-riscv64-linux-gnu \
    build-essential bison flex bc libssl-dev libelf-dev libncurses-dev \
    device-tree-compiler cpio curl xz-utils gzip
```

The `device-tree-compiler` package provides `dtc`, which compiles `rv32.dtb`; `cpio` packs `rootfs.cpio.gz`. Network access to the pinned source URLs is required unless you pre-populate the cache or use the prebuilt-artifact variables below.

## `build.sh` Parameter Reference

All outputs default under `${LITENPU_BUILD_DIR:-build}/demo_riscv_linux`
(override with `--output-dir` or `OUTPUT_DIR`). Cached OpenSBI, Linux, musl,
and BusyBox artifacts live under `${LITENPU_RISCV_CACHE_DIR:-${LITENPU_BUILD_DIR:-build}/riscv_linux_cache}`.

| Flag | Default | Description |
|---|---|---|
| `--target <PATH>` | *(required)* | Compatible LiteX RISC-V Linux target script, unless `--reuse-soc-dir` is given |
| `--reuse-soc-dir <DIR>` | — | Reuse an existing LiteX build directory (`csr.csv`, `soc.json`, `bios.bin`, `fpga.bit`) |
| `--output-dir <DIR>` | `${LITENPU_BUILD_DIR:-build}/demo_riscv_linux` | Output bundle directory |
| `--no-compile-gateware` | off | Elaborate RTL and build the BIOS without generating a bitstream |
| `--no-compile` | off | Alias for `--no-compile-gateware` |
| `--skip-host-build` | off | Skip software compilation in `--skip-linux-image` mode |
| `--skip-linux-image` | off | Skip OpenSBI/Linux/rootfs assembly; build SoC + userspace SW + optional `rv32.dts`/`.dtb` + model bundle (see conditions below) |
| `--onnx <PATH>` | *(auto CNN/MLP)* | Custom quantized `.onnx` or `.pkg.bin` staged into `/usr/share/litenpu/model.pkg.bin` |
| `--samples <N>` | `4` | Number of deterministic golden samples generated into `samples.bin` |
| `--dma-pool-mb <MB>` | `64` | Device-Tree `reserved-memory` zero-copy NPU DMA pool size in MiB |
| `--baudrate <N>` | `115200` | LiteUART console baud rate written into the DT `bootargs` only; not forwarded as the target's `--uart-baudrate` |
| `--features <EXPR>` | `CNN` | `HWFeature` preset/expression (`CORE_BASE`, `CNN`, `SEQ_TF`, `VIT`, `CNN+LOWBIT`, `FULL`) |
| `--num-cores <N>` | `1` | Parallel `LiteNPUCore` instances (`1..8`) |
| `--tile-m / --tile-n / --tile-k` | target-defined | TileEngine `M`, `N`, `K` tile dimensions; each target chooses its own defaults (not universally `16`) |
| `--simd-k / --lanes-n` | `8` | Inner SIMD width and output-channel lanes |
| `--onchip-arena-kb <KB>` | `64` | Per-core synchronous BRAM scratchpad in KiB (`AddrSpaceID=7`) |
| `--norm-max-row-bytes <B>` | `4096` | `NormReduceEngine` maximum row buffer width in bytes |
| `--npu-clk-freq <HZ>` | — | Optional async `TileEngine` clock frequency in Hz |
| `--sys-clk-freq <HZ>` | `100e6` | System / Wishbone clock frequency in Hz |

`--skip-linux-image` is a partial build. It emits artifacts conditionally instead of failing when a dependency is absent:

- Model artifacts require a `csr.csv` plus a Python environment that can `import numpy, onnx`; post packages require `csr.csv` or `soc.json` plus the same imports.
- `rv32.dts` requires `soc.json` and an importable `litex.tools.litex_json2dts_linux`.
- `rv32.dtb` is compiled only when `dtc` is also on `PATH`.

The script still exits successfully when one of these is missing, so inspect the output directory rather than assuming a complete partial bundle.

`--baudrate` only writes the console speed into the device-tree `bootargs`. It is **not** forwarded to the target's `--uart-baudrate`. When changing the console speed, pass both in the same command, for example `--baudrate 57600 --uart-baudrate 57600` (the latter is forwarded verbatim to `$TARGET`).

---

## Environment Variable Overrides

Used by `build_system_images.sh` and `build.sh`:

| Variable | Effect |
|---|---|
| `LITENPU_BUILD_DIR` | Base build directory (default: `build`, configured via `env.sh`); relative values are resolved against the repository root |
| `LITENPU_RISCV_CACHE_DIR` | Override cache directory for downloaded sources & prebuilt system images |
| `LITENPU_LINUX_URL` | Override the Linux source tarball URL; must be version-exact and extract to the pinned `linux-${LINUX_VER}` directory (see below) |
| `LITENPU_RISCV_OPENSBI_BIN` | Use a prebuilt `opensbi.bin` instead of building OpenSBI |
| `LITENPU_RISCV_KERNEL_IMAGE` | Use a prebuilt Linux `Image` (pair with `LITENPU_RISCV_MODULES_DIR`) |
| `LITENPU_RISCV_MODULES_DIR` | Directory containing prebuilt `uio.ko`, `uio_pdrv_genirq.ko`, and optionally `litenpu_npu.ko` |
| `LITENPU_RISCV_KERNEL_BUILD_DIR` | Kernel build directory (with `.config` and generated headers) used to build `litenpu_npu.ko`; defaults to the cache's `build/linux-${LINUX_VER}` |
| `LITENPU_RISCV_SYSROOT` | Prebuilt RV32IMA `musl` sysroot directory |
| `LITENPU_RISCV_BUSYBOX_ROOT` | Prebuilt BusyBox rootfs base directory |
| `RISCV_LINUX_CROSS_COMPILE` | Prebuilt userspace cross-compiler prefix (skips `musl` toolchain wrapper build) |
| `CROSS_CC` / `CC`, `CROSS_AR` / `AR` | Compiler/archiver override when `--skip-linux-image` is set |

### Linux source URL and cache

`build_system_images.sh` pins `LINUX_VER=6.6.63` (unless overridden with `LITENPU_LINUX_VER`) and derives the default download URL from that version. If you use a mirror or an internal archive, set `LITENPU_LINUX_URL` to a **version-exact** tarball whose top-level directory is `linux-6.6.63`:

```sh
LITENPU_LINUX_URL=https://example.invalid/linux-6.6.63.tar.xz \
    ./demo/riscv_linux/build.sh --target "$TARGET" ...
```

The script extracts into `${LITENPU_RISCV_CACHE_DIR}/src/linux-6.6.63` and requires that directory to exist. A series alias such as `linux-6.6.tar.xz` extracts to `linux-6.6` and fails with `Expected extracted directory not found`. The archive is cached in the cache directory as `dl/linux-6.6.63.tar.xz`; after correcting the URL, remove that cached archive (and any stale `src/linux-6.6*` directory), because a valid-but-wrong archive is reused and the same error repeats.

When reusing a prebuilt kernel module, put `litenpu_npu.ko` in `LITENPU_RISCV_MODULES_DIR`. To build the module instead, point `LITENPU_RISCV_KERNEL_BUILD_DIR` at a matching configured kernel tree; when supplying a prebuilt kernel `Image`, also provide `LITENPU_RISCV_MODULES_DIR` with the matching `uio.ko`/`uio_pdrv_genirq.ko`. With the default `--npu-driver npu`, the full build fails if no `litenpu_npu.ko` can be built or found.

---

## Quickstart Commands

### 1. Build Full FPGA Bitstream + Linux Bundle

Set `TARGET` to a compatible LiteX RISC-V Linux target. A target either uses a platform provided by `litex-boards` or supplies its own platform; the [target guide](../../targets/README.md) lists the reference examples and their dependencies.

```sh
source env.sh
./demo/riscv_linux/build.sh \
    --target "${TARGET:?Set TARGET to your RISC-V Linux target script}" \
    --features CNN \
    --num-cores 1
```

To iterate rapidly on a custom `.onnx` model or `demo_riscv_linux.c` without
re-running FPGA synthesis, reuse the SoC build directory:

```sh
./demo/riscv_linux/build.sh \
    --reuse-soc-dir build/demo_riscv_linux \
    --onnx path/to/model_int8_qdq.onnx \
    --samples 8
```

Run the command from the repository root: `--reuse-soc-dir` is resolved relative to the current working directory. A relative `LITENPU_BUILD_DIR` is resolved against the repository root.

For fast host-side software + DTS smoke builds without downloading/building Linux:

```sh
./demo/riscv_linux/build.sh \
    --target "${TARGET:?Set TARGET to your RISC-V Linux target script}" \
    --no-compile-gateware \
    --skip-linux-image
```

### 2. Load Bitstream & Boot Linux Over Serial

Use the programmer for your target. This example assumes `openFPGALoader` and
LiteX serial boot. Set `JTAG_CABLE` to the programmer's cable name, `UART_PORT`
to the host serial device, and `UART_BAUD` to the target's console rate.

```sh
openFPGALoader -c "${JTAG_CABLE:?Set JTAG_CABLE}" build/demo_riscv_linux/fpga.bit
litex_term "${UART_PORT:?Set UART_PORT}" --speed "${UART_BAUD:?Set UART_BAUD}" \
    --serial-boot --images build/demo_riscv_linux/boot.json
```

### 3. Interactive Commands Inside FPGA Linux Shell

After `/init` finishes the power-on self-test, use `npu://` for the default
build or `uio://` if you built with `--npu-driver uio`. For the default build:

```sh
demo_riscv_linux --uri npu://
demo_riscv_linux --uri npu:// --user-buf
demo_riscv_linux --uri npu:// --no-irq
litenpu_diag --uri npu://
demo_post --uri npu://
```

---

## Walkthrough of `demo_riscv_linux.c`

`demo/riscv_linux/demo_riscv_linux.c` is a clean C11 reference application
linked dynamically against `liblitenpu.so` (`Makefile`):

1. **Backend Initialization & Device Open**: Calls `litenpu_linux_init()` and
   `litenpu_open_uri(uri, &dev_cfg, &dev)` (`npu://`, `uio://`, or `mock://`
   on a host) with `enable_irqs = true` unless `--no-irq` is passed.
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
