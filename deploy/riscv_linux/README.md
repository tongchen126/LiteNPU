# LiteNPU RISC-V Soft-Core Linux Demo (Mode 4)

This demo puts together the full **Mode 4** stack for running **Linux 6.6 LTS** on a single-core, zero-`sbt` **VexRiscv-SMP** (`rv32ima_zicsr_zifencei`, Sv32 MMU) soft core inside a LiteX SoC alongside 1..8 parallel `LiteNPUCore` (`CommandRing v2`) engines.

## Architecture Overview

The diagram below shows the `npu://` runtime path through `litenpu_npu.ko` using the memory map exported by your LiteX target.

```text
+-----------------------------------------------------------------------------+
|  User Space (RV32IMA musl-1.2.5 + BusyBox)                                  |
|   - Boot-time POST: `litenpu_post --uri npu://`                             |
|   - Interactive  : `litenpu_demo --uri npu://`, `litenpu_diag --uri npu://`, `litenpu_monitor --uri npu://` |
|   - Runtime lib  : `liblitenpu.so` (`backend_npu_dev.c`)                    |
|       * Opens NPU character devices through the versioned kernel UAPI     |
|       * Uses device-tree `dma-ranges` to translate DMA addresses          |
|       * VexRiscv D-Cache flush (`.word 0x0000500f; fence iorw, iorw`)       |
|       * `poll()` + kernel IRQ/fence waiting via NPU character devices      |
+------------------------------------+----------------------------------------+
                                     |  ioctl / mmap / poll (NPU device)
+------------------------------------v----------------------------------------+
|  Linux 6.6 LTS Kernel (Sv32, booted via OpenSBI FW_JUMP)                    |
|   - `liteuart` (`ttyLXU0`), `litex_soc_controller`, `sifive_plic`           |
|   - Loadable module: `litenpu_npu.ko` (`litex,npu` platform binding)        |
|   - Device Tree (`rv32.dtb`): single `npu` node (`litex,npu`), `dma-ranges`,|
|     `no-map` pool                                                           |
+------------------------------------+----------------------------------------+
                                     |  32-bit CSRs + target DMA interface
+------------------------------------v----------------------------------------+
|  FPGA SoC selected by `--target`                                          |
|   - VexRiscv-SMP, system memory, and one or more `LiteNPUCore` instances    |
+-----------------------------------------------------------------------------+
```

### How it boots

1. **LiteX BIOS** initializes memory, loads the images in `boot.json` over serial (or SD card if supported), and jumps to **OpenSBI**.
2. **OpenSBI (`FW_JUMP`)** sets up SBI runtime services and boots the Linux `Image` with `rv32.dtb` (load addresses are derived from `main_ram` in `soc.json`).
3. **PID 1 (`/init` in `rootfs_overlay/init`)**:
   - Mounts procfs, sysfs, devtmpfs, tmpfs, and devpts.
   - Loads `litenpu_npu.ko` and lists NPU character-device nodes.
   - Runs `litenpu_post` for a power-on self-test (checking bit-exact results and GOPS across all cores).
   - Prints the staged model/sample bundle paths in the userspace share directory and example commands, then drops you into an interactive shell prompt.

## Memory Map (`boot.json` & `reserved-memory`)

The build places Linux at the base of `main_ram` and carves out the DMA pool at the top. For example, with 256 MiB RAM at `0x40000000` and a 64 MiB DMA pool:

| Physical Address Range | Artifact / Region | Notes |
|---|---|---|
| `0x40000000 .. 0x40eeffff` | `Image` | Linux 6.6 `rv32ima` kernel (`< 14.9 MiB`) |
| `0x40ef0000 .. 0x40efffff` | `rv32.dtb` | Patched Device Tree (`64 KiB` slot) |
| `0x40f00000 .. 0x40ffffff` | `opensbi.bin` | OpenSBI `fw_jump.bin` (loaded **last** in `boot.json`) |
| `0x41000000 .. 0x4bffffff` | `rootfs.cpio.gz` | Initramfs (`BusyBox` + `musl` + `liblitenpu.so` + model) |
| `0x4c000000 .. 0x4fffffff` | `litenpu_dma` (`no-map`) | Zero-copy `reserved-memory` DMA pool (`64 MiB`) |

`gen_dts.py` computes `dma-ranges` from the target's memory layout. When NativePort DMA addresses start at `0`, CPU physical address `0x4c000000` maps to DMA address `0x0c000000`, and the backend handles address translation and cache maintenance automatically. By default (`--dma-pool-mode carveout`), `litenpu_dma` uses `compatible = "litex,litenpu-dma"` with `no-map;`. Pass `--dma-pool-mode cma` to opt into a 4 MiB-aligned `compatible = "shared-dma-pool"` + `reusable;` CMA region (omitting `no-map;`) paired with the optional `configs/linux_rv32_litex_cma_dmabuf.config` kernel fragment (`CONFIG_CMA`, `CONFIG_DMA_CMA`, `CONFIG_OF_RESERVED_MEM`, `CONFIG_DMA_SHARED_BUFFER`, `CONFIG_GENERIC_ALLOCATOR`; DRM, V4L2/media, and test-only `CONFIG_UDMABUF` remain disabled in production configs).

## Prerequisites

Complete [Getting started](../../README.md#getting-started) and `source env.sh` in your shell so LiteX, your board platform, and `pythondata-*` are active.

A full Linux image build uses **two RISC-V cross-compilers**:
- `riscv64-unknown-elf-gcc` — builds LiteX BIOS, OpenSBI, the Linux kernel, and provides the pure `rv32ia` `libgcc.a` used when assembling the musl toolchain (`gcc-riscv64-unknown-elf`, `binutils-riscv64-unknown-elf`).
- `riscv64-linux-gnu-gcc` — builds the musl sysroot/wrapper and userspace apps (`gcc-riscv64-linux-gnu`, `binutils-riscv64-linux-gnu`; `build_system_images.sh` also accepts `riscv32-linux-gnu-gcc`, `riscv32-amd-linux-gnu-gcc`, or `riscv64-unknown-linux-gnu-gcc`).

On the first full build, `build_system_images.sh` downloads and compiles OpenSBI, Linux, musl, and BusyBox, so make sure these host tools are installed (Debian/Ubuntu):

```sh
sudo apt install gcc-riscv64-unknown-elf binutils-riscv64-unknown-elf \
    gcc-riscv64-linux-gnu binutils-riscv64-linux-gnu \
    build-essential bison flex bc libssl-dev libelf-dev libncurses-dev \
    device-tree-compiler cpio curl xz-utils gzip
```

## `build.sh` Reference

Outputs default to `${LITENPU_BUILD_DIR:-build}/demo_riscv_linux`, and downloaded/built OpenSBI, Linux, musl, and BusyBox artifacts are cached under `${LITENPU_RISCV_CACHE_DIR:-${LITENPU_BUILD_DIR:-build}/riscv_linux_cache}`.

| Flag | Default | Description |
|---|---|---|
| `--target <PATH>` | *(required)* | RISC-V Linux target script (unless `--reuse-soc-dir` is given) |
| `--reuse-soc-dir <DIR>` | — | Reuse an existing LiteX build dir (`csr.csv`, `soc.json`, `bios.bin`, `fpga.bit`) |
| `--output-dir <DIR>` | `${LITENPU_BUILD_DIR:-build}/demo_riscv_linux` | Output bundle directory |
| `--no-compile-gateware` | off | Elaborate RTL and build BIOS without generating a bitstream |
| `--no-compile` | off | Alias for `--no-compile-gateware` |
| `--skip-host-build` | off | Skip userspace compilation in `--skip-linux-image` mode |
| `--skip-linux-image` | off | Skip OpenSBI/Linux/rootfs build; emit SoC + userspace + optional DTS/DTB + model bundle |
| `--onnx <PATH>` | *(auto CNN/MLP)* | Custom quantized `.onnx` or `.pkg.bin` staged as the rootfs `model.pkg.bin` |
| `--samples <N>` | `4` | Number of golden samples written to `samples.bin` |
| `--dma-pool-mb <MB>` | `64` | `reserved-memory` zero-copy DMA pool size in MiB |
| `--dma-pool-mode <MODE>` | `carveout` | Reserved-memory binding mode: `carveout` (`no-map`, default) or `cma` (`shared-dma-pool` + `reusable`, layers `configs/linux_rv32_litex_cma_dmabuf.config`) |
| `--baudrate <N>` | `115200` | Console baud rate written to DT `bootargs` only (pass `--uart-baudrate` too if changing target UART speed) |
| `--features <EXPR>` | `CNN` | `HWFeature` preset/expression (`CORE_BASE`, `CNN`, `SEQ_TF`, `VIT`, `CNN+LOWBIT`, `FULL`) |
| `--num-cores <N>` | `1` | Parallel `LiteNPUCore` instances (`1..8`) |
| `--tile-m / --tile-n / --tile-k` | target-defined | Tile dimensions (defaults depend on the target) |
| `--simd-k / --lanes-n` | `8` | Inner SIMD width and output-channel lanes |
| `--onchip-arena-kb <KB>` | `64` | Per-core synchronous BRAM scratchpad in KiB (`AddrSpaceID=7`) |
| `--norm-max-row-bytes <B>` | `4096` | `NormReduceEngine` max row buffer width in bytes |
| `--npu-clk-freq <HZ>` | — | Optional async `TileEngine` clock frequency in Hz |
| `--sys-clk-freq <HZ>` | `100e6` | System / Wishbone clock frequency in Hz |

> **Partial build note (`--skip-linux-image`):** This mode emits whatever artifacts its available dependencies allow without failing if one piece is missing (e.g., `rv32.dts` needs `soc.json` + `litex_json2dts_linux`, `rv32.dtb` also needs `dtc`, and models need `csr.csv` + `numpy`/`onnx`). Check the output directory to confirm everything you need was generated.

## Environment Variable Overrides

Used by `build_system_images.sh` and `build.sh` (handy for offline/mirrored builds or reusing prebuilt images):

| Variable | Effect |
|---|---|
| `LITENPU_BUILD_DIR` | Base build directory (default `build`, relative to repo root) |
| `LITENPU_RISCV_CACHE_DIR` | Override cache directory for downloaded sources & prebuilt system images |
| `LITENPU_LINUX_URL` | Override Linux tarball URL (must be version-exact for `LINUX_VER=6.6.63` and extract to `linux-6.6.63`) |
| `LITENPU_RISCV_OPENSBI_BIN` | Use a prebuilt `opensbi.bin` |
| `LITENPU_RISCV_KERNEL_IMAGE` | Use a prebuilt Linux `Image` (pair with `LITENPU_RISCV_MODULES_DIR`) |
| `LITENPU_RISCV_ENABLE_CMA_DMABUF` | Set to `1` to layer `configs/linux_rv32_litex_cma_dmabuf.config` onto `configs/linux_rv32_litex.config` (default `0`; auto-enabled by `--dma-pool-mode cma`) |
| `LITENPU_RISCV_MODULES_DIR` | Directory containing prebuilt `litenpu_npu.ko` |
| `LITENPU_RISCV_KERNEL_BUILD_DIR` | Configured kernel build dir used to compile `litenpu_npu.ko` (defaults to cache `build/linux-${LINUX_VER}`) |
| `LITENPU_RISCV_SYSROOT` | Prebuilt RV32IMA `musl` sysroot directory |
| `LITENPU_RISCV_BUSYBOX_ROOT` | Prebuilt BusyBox rootfs base directory |
| `RISCV_LINUX_CROSS_COMPILE` | Prebuilt userspace cross-compiler prefix (skips building the `musl` wrapper) |
| `CROSS_CC` / `CC`, `CROSS_AR` / `AR` | Compiler/archiver overrides when `--skip-linux-image` is set |

> **Linux tarball cache tip:** `build_system_images.sh` expects the tarball to extract to `${LITENPU_RISCV_CACHE_DIR}/src/linux-6.6.63`. Don't use a series alias like `linux-6.6.tar.xz`—and if a wrong archive was already cached as `dl/linux-6.6.63.tar.xz`, delete both that file and any `src/linux-6.6*` directory before retrying. Make sure `litenpu_npu.ko` is either buildable from `LITENPU_RISCV_KERNEL_BUILD_DIR` or provided in `LITENPU_RISCV_MODULES_DIR`.

## Quickstart

### 1. Build the Bitstream + Linux Bundle

Set `TARGET` to a compatible RISC-V Linux target (see [`targets/README.md`](../../targets/README.md)):

```sh
source env.sh
./deploy/riscv_linux/build.sh \
    --target "${TARGET:?Set TARGET to your RISC-V Linux target script, for example targets/rk_xcku5p_litenpu_riscv_linux.py}" \
    --features CNN \
    --num-cores 1
```

To swap in a custom `.onnx` model or iterate on `software/demo_linux/demo_linux_main.c` without re-running FPGA synthesis:

```sh
./deploy/riscv_linux/build.sh \
    --reuse-soc-dir build/demo_riscv_linux \
    --onnx path/to/model_int8_qdq.onnx \
    --samples 8
```

For a quick host-side software + DTS smoke test without building Linux or a bitstream:

```sh
./deploy/riscv_linux/build.sh \
    --target "${TARGET:?Set TARGET to your RISC-V Linux target script, for example targets/rk_xcku5p_litenpu_riscv_linux.py}" \
    --no-compile-gateware \
    --skip-linux-image
```

### 2. Load the Bitstream & Boot Linux Over Serial

```sh
openFPGALoader -c "${JTAG_CABLE:?Set JTAG_CABLE to your openFPGALoader cable, for example ft2232}" build/demo_riscv_linux/fpga.bit
litex_term "${UART_PORT:?Set UART_PORT to your serial device path}" --speed "${UART_BAUD:-115200}" \
    --serial-boot --images build/demo_riscv_linux/boot.json
```

### 3. Run Apps in the FPGA Linux Shell

Once `/init` finishes POST, use `npu://`:

```sh
litenpu_demo --uri npu://
litenpu_demo --uri npu:// --user-buf
litenpu_demo --uri npu:// --no-irq
litenpu_demo --uri npu:// --cpu-only      # force every layer onto CPU (no HW jobs)
litenpu_diag --uri npu://
litenpu_post --uri npu://
litenpu_monitor --uri npu://
```

Execution-path options: `--strict-hw` rejects models requiring CPU fallback
(`LITENPU_FALLBACK_DISABLED`), while `--cpu-only` forces every layer onto the CPU
(`LITENPU_FALLBACK_FORCE_CPU`, `hw_cycles=0`); the two options are mutually exclusive.
`mock://` selects the opt-in host software tile backend and is not the same as CPU-only.
`--verify-only` / `--perf-only` only control which run phases execute, not the execution path.

## Inside `demo_linux_main.c`

`software/demo_linux/demo_linux_main.c` is a concise C11 example linked against `liblitenpu.so` showing the standard lifecycle (the RISC-V build script compiles it to `litenpu_demo`):
1. **Open device:** `litenpu_open_uri(uri, &dev_cfg, &dev)` (`npu://`, or `mock://` in opt-in host test builds); Linux backends auto-register on `litenpu_open*` (no public init call; `litenpu_linux_init()` is internal-only).
2. **Inspect hardware:** `litenpu_get_num_cores()` and public `litenpu_get_device_info()` report `num_cores`, `tile_m/n/k`, `simd_k`/`lanes_n`, `feature_mask`/`dtype_mask`, `dma_bytes`, `onchip_total_bytes`, and memory totals. Per-core detailed caps (`litenpu_get_core_caps()`) are internal/static-link only, not public API.
3. **Load model & create session:** `litenpu_model_load_file()` loads the staged rootfs `model.pkg.bin` (`LITENPU_FALLBACK_AUTO_CPU`, `LITENPU_FALLBACK_DISABLED` with `--strict-hw`, or `LITENPU_FALLBACK_FORCE_CPU` with `--cpu-only`) and inspects `litenpu_io_info_t`.
4. **Bind buffers:** `--zero-copy` (default) allocates 64B-aligned BOs via `litenpu_bo_alloc()` from `reserved-memory`; `--user-buf` uses plain `calloc` buffers (no BO; the runtime stages/syncs them).
5. **Run & verify:** Reads `samples.bin` (`"LNSM"` v1), runs `litenpu_session_run()`, logs latency / `hw_cycles` / `stall_cycles` / `GOPS` + PLIC `irq_wakeups`, and checks `max_ulp == 0` against `GoldenTileEmulator`. NPU clock frequency for GOPS/duty telemetry is resolved automatically via `litenpu_get_hw_info()` (with `LITENPU_NPU_HZ` as an explicit override/legacy fallback; `[NPU-PERF]` prints `clk_src=hw-info|env-override|fallback-100MHz`).

## Driver, Layouts & Framework Adapters on RV32IMA

### 1. NPU Character Device (`litenpu_npu.ko`) & URI Addressing

`build.sh` emits a single combined `litex,npu` DT node and builds `litenpu_npu.ko` from `driver/kernel/bus/npu_platform.c`, which is the supported Linux runtime path.

`litenpu_diag --list` lists active NPU character devices. Apps accept `npu://`, `npu://0`, `npu://1`, an explicit device-node URI suffix, or `LITENPU_DEVICE_URI`, and explicit missing indices return `LITENPU_ERR_NOT_FOUND` rather than falling back. The kernel module handles per-fd BO quotas (`per_fd_quota_bytes`), multi-process access (`--multiprocess`), and cleanup on `SIGKILL` (`--test-kill9`).

### 2. Tensor Layouts (`RAW` vs. `LOGICAL`)

`litenpu_tensor_view_init()` defaults to `LITENPU_IO_LAYOUT_RAW` (`0`) for zero-copy raw NHWC/native buffers in `litenpu_demo` and `litenpu_post`. The ORT and ExecuTorch adapters set `LITENPU_IO_LAYOUT_LOGICAL` (`4`), so `litenpu_session` handles FP32 quant/dequant and `NCHW <-> NHWC` / `NCL <-> NLC` transposes using the package's v6 64-byte IO records in the LCP2 `CONSTANTS` section.

### 3. ONNX Runtime Adapter (`liblitenpu_ort.so` + `ort_plugin_runner_c`)

Cross-compile `liblitenpu.so`, `liblitenpu_ort.so`, and the pure C99 `ort_plugin_runner_c` (no external ORT headers required) with the cached `rv32ima-linux-musl-gcc` toolchain:

```sh
source env.sh
make -C driver OUT_DIR=build/rv32_drv \
    CC=build/riscv_linux_cache/bin/rv32ima-linux-musl-gcc \
    AR=build/riscv_linux_cache/bin/rv32ima-linux-musl-ar \
    LITENPU_ENABLE_MOCK_BACKEND=1 \
    all ort_plugin

make -C adapters/onnxruntime OUT_DIR=build/rv32_ort DRV_DIR=build/rv32_drv \
    CC=build/riscv_linux_cache/bin/rv32ima-linux-musl-gcc \
    AR=build/riscv_linux_cache/bin/rv32ima-linux-musl-ar \
    runner_c
```

> **Mock backend is opt-in:** `mock://` is excluded from the default production library
> (`LITENPU_ENABLE_MOCK_BACKEND=0`). Pass `LITENPU_ENABLE_MOCK_BACKEND=1` only for host/test and
> `qemu-riscv32` mock runs as shown above; omit it for on-board `npu://` builds.

Test on the host with `qemu-riscv32` (`mock://`) or on the FPGA (`npu://`):

```sh
# Host qemu-riscv32 emulation check (requires the LITENPU_ENABLE_MOCK_BACKEND=1 build above)
LD_LIBRARY_PATH=build/rv32_drv qemu-riscv32 -L build/riscv_linux_cache/sysroot \
    build/rv32_ort/ort_plugin_runner_c \
    --plugin build/rv32_drv/liblitenpu_ort.so \
    --pkg build/rv32_ort/sub.pkg.bin \
    --in build/rv32_ort/in_fp32.bin \
    --ref build/rv32_ort/ref_fp32.bin \
    --uri mock:// --tol 0.0

# On-board FPGA RISC-V Linux
LITENPU_DEVICE_URI=npu:// ./ort_plugin_runner_c \
    --plugin ./liblitenpu_ort.so \
    --pkg model.pkg.bin \
    --in in_fp32.bin --ref ref_fp32.bin --tol 0.0
```

### 4. ExecuTorch Adapter (`liblitenpu_et.a` + `et_runner_rv32`)

Export `.pte` models on the host using `adapters/executorch/aot_partitioner.py` inside `${LITENPU_BUILD_DIR:-build}/et_venv`, then cross-compile ExecuTorch portable kernels, `liblitenpu_et.a`, and `et_runner_rv32`:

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

Run on `qemu-riscv32` or on-board FPGA Linux:

```sh
# Host qemu-riscv32 emulation check
LITENPU_ALLOW_MOCK_FALLBACK=1 qemu-riscv32 -L build/riscv_linux_cache/sysroot \
    build/rv32_et/et_runner_rv32 \
    --pte build/rv32_et/model.pte \
    --in build/rv32_et/in_0.bin \
    --ref build/rv32_et/ref_0.bin \
    --tol 0.0

# On-board FPGA RISC-V Linux
LITENPU_DEVICE_URI=npu:// ./et_runner_rv32 \
    --pte model.pte --in in_0.bin --ref ref_0.bin --tol 0.0
```

> **Note on CPU fallback `libm` precision:** Subgraphs running on LiteNPU are bit-exact (`0-ULP`) across x86_64 and RV32IMA. However, if a hybrid graph falls back to CPU for transcendental ops like `tanhf` (`aten::tanh.out`), `musl` `libm` on RV32IMA and `glibc` `libm` on x86_64 can differ by 1 ULP (`~1e-7` float32)—pass `--tol 1e-6` when comparing against x86_64-generated FP32 references.
