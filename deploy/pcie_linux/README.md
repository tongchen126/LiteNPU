# LiteNPU PCIe Linux Accelerator Demo (`deploy/pcie_linux`)

This demo turns a host Linux machine (`x86_64` or `ARM64`) and a LiteNPU PCIe FPGA endpoint into a complete accelerator stack: it builds the PCIe bitstream, kernel driver, C runtime, diagnostics, hardware self-test, and native/framework inference runners. Host apps also support opt-in `mock://` test builds for development without an FPGA plugged in. See [`targets/README.md`](../../targets/README.md) for supported PCIe board targets and dependencies.

## Architecture Overview

Any custom PCIe target needs to match the kernel driver's PCI IDs, register map, DMA engine, and interrupt wiring; link width, DRAM size, clocks, and tile configuration are up to your target.

```text
+-----------------------------------------------------------------------------+
|  Host User Space (x86_64 / ARM64 Linux)                                     |
|   - Apps      : `litenpu_diag`, `litenpu_post`, `litenpu_demo`, `litenpu_monitor`, `run_onnx.py` |
|   - Frameworks: ONNX Runtime (`liblitenpu_ort.so`, `ort_runner`)            |
|                 ExecuTorch (`liblitenpu_et.a`, `et_runner`)                 |
|   - Runtime   : `liblitenpu.so` (`driver/include/litenpu.h`)                |
|       * Production `npu://` (`backend_npu_dev.c` ioctl/mmap/poll on NPU character devices)
|       * Opt-in host/test emulation `mock://` (`backend_mock.c`, `LITENPU_ENABLE_MOCK_BACKEND=1`) |
+------------------------------------+----------------------------------------+
                                     |  ioctl / mmap / poll (NPU character device)
+------------------------------------v----------------------------------------+
|  Unified Kernel Driver (`litenpu_npu.ko` -> `driver/kernel/bus/npu_pci.c`)  |
|   - Binds endpoints listed in the driver's PCI device ID table            |
|   - Exposes NPU character devices (card 0..15) + sysfs class entries       |
|   - Pins 64 KiB BAR0 MMIO (`0x0000..0xFFFF`) covering Boot ROM handoff,      |
|     Core0..7 CSRs, `pcie_dma0`, `pcie_msi`, `pcie_phy`, and `vram_dma`      |
|   - Allocates device-local memory and page-backed host buffers             |
|   - Drives 64-bit batched H2C/C2H DMA + PCIe MSI (`litenpu-<BDF>`)          |
+------------------------------------+----------------------------------------+
                                     |  PCIe (BAR0 MMIO + DMA + MSI)
+------------------------------------v----------------------------------------+
|  Reference FPGA endpoint                                                   |
|   - PCIe PHY + `LitePCIeDMA` (`pcie_dma0`) + MSI                            |
|   - `VRAMDMABridge` <-> `LiteDRAMNativePort` and device-local memory        |
|   - One or more `LiteNPUCore` instances with `CommandRing v2`               |
|   - Minimal cacheless VexRiscv production Boot ROM (`software/pcie_boot_rom/`) |
|       * Initializes memory and runs the `CommandRing v2` self-test         |
|       * Writes `ctrl_scratch = 0x4c4e5052` ("LNPR") & self-parks (`cpu_rst`)
|       * SoC Wishbone uses `bus_arbiter="transaction"` for clean host takeover |
+-----------------------------------------------------------------------------+
```

A few important design invariants:
- **Boot ROM handshake (`0x4c4e5052` / `"LNPR"`):** On power-up/reload, the tiny cacheless Boot ROM initializes device memory, runs an onboard `CommandRing v2` self-test, resets the accelerator and PCIe DMA/MSI state, writes `0x4c4e5052` to `ctrl_scratch`, and parks the soft CPU. The kernel driver waits for this handshake before registering NPU character-device nodes.
- **Transaction-level Wishbone arbitration (`bus_arbiter="transaction"`):** Keeps host BAR0 MMIO accesses from colliding mid-burst with Boot ROM transactions.
- **Pinned 64 KiB BAR0 window:** `npu_pci.c` maps `0x10000` (64 KiB) of BAR0 (`0x0000` `ctrl`, `0x2000` `litenpu`, `0x2800` `pcie_dma0`, `0x3000` `pcie_msi`, `0x3800` `pcie_phy`, `0x5800` `vram_dma`, `0x8000+` multi-core banks).
- **Shared app sources:** `litenpu_demo`, `litenpu_post`, and `litenpu_monitor` compile straight from `software/demo_linux/demo_linux_main.c`, `software/post_linux/post_linux_main.c`, and `software/monitor/litenpu_monitor_main.c` against `liblitenpu.so`.

## Prerequisites

Set up the base Python/LiteX environment from [Getting started](../../README.md#getting-started), then source `env.sh` from the repo root (loads `.env.local`, sets `LITENPU_BUILD_DIR=build`, and defines `litenpu_source_vivado`):

```sh
source env.sh
```

You'll also want:
- **Host C/C++ toolchain:** `gcc`, `g++`, `make`, `ar`, `cmake`, `pkg-config`.
- **Kernel headers** (for `litenpu_npu.ko`): the running kernel's module build directory (or pass `KDIR=<path>`, or `--skip-kmod` for userspace only).
- **JTAG & PCIe tools:** `openFPGALoader` and `lspci` (`pciutils`).
- **Gateware / Boot ROM tools** *(skip if using `--reuse-soc-dir`)*: your target's vendor FPGA toolchain on `PATH` (or via `LITEX_ENV_VIVADO`) plus `riscv64-unknown-elf-gcc` for `software/pcie_boot_rom/`.
- **Python 3.10+ ML stack:** `numpy`, `onnx`, and `onnxruntime` in the same venv (for `run_onnx.py` and `run_ort_litenpu.py`).
- **Optional C++ ONNX Runtime SDK:** `libonnxruntime-dev` via `pkg-config libonnxruntime` (or `ORT_INCLUDE_DIR` + `ORT_LIB_DIR`) for `ort_runner`. *(Building `liblitenpu_ort.so` and the C99 `ort_plugin_runner_c` needs no external ORT headers.)*
- **Optional ExecuTorch `.pte` stack:** Keep PyTorch + ExecuTorch isolated in `${LITENPU_BUILD_DIR:-build}/et_venv` and `${LITENPU_BUILD_DIR:-build}/executorch_src`.

## `build.sh` Reference

`./deploy/pcie_linux/build.sh` is the main entry point. It builds the PCIe bitstream (or reuses an existing SoC build), compiles the host driver/apps/kernel module, and stages the model and POST bundles. By default, outputs go to `${LITENPU_BUILD_DIR:-build}/demo_pcie_linux`.

| Option | Default | Description |
|---|---|---|
| `--target <PATH>` | *(required unless `--reuse-soc-dir`)* | Compatible LiteX PCIe SoC target script |
| `--reuse-soc-dir <DIR>` | — | Copy `csr.csv`, `soc.json`, `fpga.bit` from existing SoC build dir and skip gateware build |
| `--output-dir <DIR>` | `${LITENPU_BUILD_DIR:-build}/demo_pcie_linux` | Output staging directory (or `OUTPUT_DIR=...`) |
| `--no-compile-gateware` / `--no-compile` | off | Elaborate RTL and metadata without FPGA synthesis or place-and-route |
| `--skip-host-build` | off | Skip building userspace driver, apps, `litenpu_npu.ko`, and packages |
| `--skip-kmod` | off | Skip building `litenpu_npu.ko` |
| `--skip-packages` | off | Skip generating `post/` and `models/` packages |
| `--with-legacy-post` | off | Also build legacy static `demo_post` binary (defaults to `--uri npu://`; build with `LITENPU_ENABLE_MOCK_BACKEND=1` and pass `--uri mock://` for mock runs) |
| `--onnx <PATH>` | *(auto QDQ model)* | Quantized `.onnx` or precompiled `.pkg.bin` staged in `models/model.pkg.bin` |
| `--samples <N>` | `4` | Number of golden samples generated in `samples.bin` |
| `--features <EXPR>` | `CNN` | `HWFeature` preset/expression (`CORE_BASE`, `CNN`, `SEQ_TF`, `VIT`, `CNN+LOWBIT`, `FULL`) |
| `--num-cores <N>` | `1` | Parallel `TileEngine` instances (`1..8`) forwarded to `<TARGET_PY>` |
| `--tile-m` / `--tile-n` / `--tile-k` | target-defined | Output-stationary tile dimensions (target-specific defaults) |
| `--simd-k` / `--lanes-n` | `8` | Inner SIMD width and parallel PE lanes |
| `--onchip-arena-kb <KB>` | `64` | On-chip BRAM activation scratchpad in KiB (`0` disables) |
| `--norm-max-row-bytes <BYTES>` | `4096` | `NormReduceEngine` max row buffer width in bytes |
| `--npu-clk-freq <HZ>` | Target default | Accelerator clock frequency |
| `--sys-clk-freq <HZ>` | Target default | System clock frequency |

Unrecognized flags (such as `--csr-csv`, `--csr-json`, or extra target-specific options) are forwarded to `<TARGET_PY>`. Host build environment variables: `CROSS_CC` / `CC`, `CROSS_AR` / `AR`, `KDIR` (default: running kernel's module build directory), `ARCH`, `CROSS_COMPILE`, `OUTPUT_DIR`, and `PYTHON_BIN`. When the selected compiler does not target the build host, `litenpu_npu.ko` is built only if `KDIR` plus `ARCH` or `CROSS_COMPILE` are set; otherwise it is skipped so a host-arch module is never staged beside cross-built userspace.

Staged artifacts in `build/demo_pcie_linux/`:
- `liblitenpu.so`, `liblitenpu.a`, `litenpu_diag`, `litenpu_demo`, `litenpu_post`, `litenpu_monitor`
- `litenpu_npu.ko` (when `KDIR` is present and `--skip-kmod` is unset)
- `models/` (`model.pkg.bin`, `samples.bin`, `model_info.json`)
- `post/` (`manifest.txt`, capability-filtered `.pkg.bin` + `.samples.bin` suites)
- `csr.csv`, `soc.json`, `fpga.bit`

## Quickstart

### 1. Build the Bitstream + Host Bundle

Set `TARGET` to your PCIe target script (check `python3 "$TARGET" --help` for clock, link, and memory flags; see [`targets/README.md`](../../targets/README.md) for examples):

```sh
source env.sh
./deploy/pcie_linux/build.sh \
    --target "${TARGET:?Set TARGET to your PCIe target script, for example targets/rk_xcku5p_litenpu_pcie.py}" \
    --features CNN
```

To swap in a custom `.onnx` model or rebuild host software without running FPGA synthesis, reuse the existing SoC build:

```sh
./deploy/pcie_linux/build.sh \
    --reuse-soc-dir build/demo_pcie_linux \
    --onnx path/to/model_int8_qdq.onnx \
    --samples 8
```

For a fast metadata + host software smoke test without synthesis:

```sh
./deploy/pcie_linux/build.sh \
    --target "${TARGET:?Set TARGET to your PCIe target script, for example targets/rk_xcku5p_litenpu_pcie.py}" \
    --no-compile-gateware
```

### 2. Program the FPGA

The build stages `build/demo_pcie_linux/fpga.bit`. For Xilinx `10ee:*` endpoints using the LitePCIe reload flow, `deploy/pcie_reload.sh` reprograms the FPGA over JTAG without rebooting the host: it finds the endpoint (or uses `--bdf`), unbinds the driver and removes the PCIe device, loads the bitstream via `openFPGALoader`, waits `--settle-sec` seconds for DDR init and link training, and triggers a PCI bus rescan through sysfs.

```sh
# Dry run first to preview what will happen
bash deploy/pcie_reload.sh \
    --dry-run \
    --bitstream build/demo_pcie_linux/fpga.bit \
    --bdf "${PCI_BDF:?Set PCI_BDF to the LiteNPU endpoint, for example 0000:1f:00.0}"

# Reload SRAM and re-enumerate PCIe
sudo bash deploy/pcie_reload.sh \
    --bitstream build/demo_pcie_linux/fpga.bit \
    --bdf "$PCI_BDF" \
    --cable "${JTAG_CABLE:?Set JTAG_CABLE to your openFPGALoader cable, for example ft2232}" \
    --settle-sec 3
```

> **Multi-card safety:** If the host has more than one `10ee:*` endpoint, `pcie_reload.sh` refuses to guess and requires an explicit `--bdf` (`0000:1f:00.0` or `1f:00.0`).

`pcie_reload.sh` only loads volatile SRAM. For cold-boot enumeration by the host BIOS/UEFI, program the bitstream into your board's boot flash/storage so link training completes before POST.

### 3. Load the Kernel Driver

```sh
sudo rmmod litenpu_npu 2>/dev/null || true
sudo insmod build/demo_pcie_linux/litenpu_npu.ko

dmesg | grep -iE "litenpu|LNPR|Boot ROM" | tail -n 20
```

Inspect the NPU sysfs class entries (including the `device` symlink to the PCI BDF) and the kernel interrupt table for `litenpu` entries. The kernel driver creates the NPU character-device nodes in the host device directory; inspect them with `ls -l` alongside the class entries.

Healthy probe markers:
- `Boot ROM ready magic=0x4c4e5052`
- `registered NPU device ...` showing core count, tile geometry, and memory pool size
- An MSI IRQ named `litenpu-<BDF>` (e.g., `litenpu-0000:1f:00.0`) in the kernel interrupt table

*(If the NPU character-device nodes are `root`-owned, add a udev rule or run with appropriate permissions.)*

### 4. Run Diagnostics, POST & Inference

```sh
# Capabilities, VRAM totals, and 64 KiB H2C/C2H DMA round-trip
./build/demo_pcie_linux/litenpu_diag --uri npu://0

# Capability-filtered bit-exact functional POST
./build/demo_pcie_linux/litenpu_post \
    --uri npu://0 \
    --post-dir build/demo_pcie_linux/post

# Direct model runner (zero-copy BOs)
./build/demo_pcie_linux/litenpu_demo \
    --uri npu://0 \
    --pkg build/demo_pcie_linux/models/model.pkg.bin \
    --samples build/demo_pcie_linux/models/samples.bin \
    --zero-copy

# Built-in MNIST INT8 QDQ CNN (or --onnx <PATH>; mock:// works offline with an
# opt-in LITENPU_ENABLE_MOCK_BACKEND=1 library build and explicit --uri mock://)
python3 deploy/pcie_linux/run_onnx.py --default-mnist --uri npu://0
```

`litenpu_post` and `litenpu_demo` query the NPU clock automatically via `litenpu_get_hw_info()`. Set `LITENPU_NPU_HZ=<Hz>` only as an explicit override or legacy fallback when running against old binaries/hardware without valid hardware-info clocks (the apps warn and assume 100 MHz if no clock source is available). `run_onnx.py` uses the API clock and only injects `LITENPU_NPU_HZ` when falling back for legacy binaries/hardware.

## Building Gateware Directly

`./deploy/pcie_linux/build.sh --target "$TARGET"` is the normal all-in-one path. If you only need the bitstream and CSR metadata, run the target script directly:

```sh
source env.sh
python3 "${TARGET:?Set TARGET to your PCIe target script, for example targets/rk_xcku5p_litenpu_pcie.py}" \
    --build --features CNN \
    --output-dir build/pcie_soc \
    --csr-csv build/pcie_soc/csr.csv --csr-json build/pcie_soc/soc.json
```

Then hand the build directory to `build.sh` to build the host stack:

```sh
./deploy/pcie_linux/build.sh --reuse-soc-dir build/pcie_soc
```

## Fast C/Driver Iteration with `Makefile`

When tweaking the driver or C apps without re-running Python packaging:

```sh
source env.sh
make -C deploy/pcie_linux all       # driver + apps + kmod_if_avail
make -C deploy/pcie_linux driver    # liblitenpu.{so,a} and litenpu_diag
make -C deploy/pcie_linux apps      # litenpu_demo, litenpu_post, and litenpu_monitor
make -C deploy/pcie_linux kmod      # litenpu_npu.ko (requires KDIR)
make -C deploy/pcie_linux clean
```

Supported Make variables: `OUT_DIR`, `KDIR` (default: kernel build directory for the running kernel), `SKIP_KMOD=1`, `LITENPU_ENABLE_MOCK_BACKEND=1` (opt-in host/test mock library build; default production library exposes only `npu://`), `CC` / `CROSS_CC`, `AR` / `CROSS_AR`, `ARCH`, `CROSS_COMPILE`, `KERNEL_CC`, `KERNEL_LD`.

## Multi-Card Addressing (`npu0`, `npu1`, PCIe BDF)

`litenpu_npu.ko` supports up to 16 cards (default card 0 plus indexed cards 1..15), each with its own VRAM pool, job queue, sysfs class entries, and MSI vector.

```sh
./build/demo_pcie_linux/litenpu_diag --list
```

| URI Form | Resolution Behavior |
|---|---|
| `npu://` | Default: opens the default NPU character device (falling back across indexed device nodes 0..15 only for bare `npu://`) |
| `npu://0`, `npu://npu`, `npu://npu0` (or explicit device-node suffix) | Opens card 0 (default or indexed NPU character device) |
| `npu://1`, `npu://npu1` (or explicit device-node suffix) | Opens card 1 (indexed NPU character device, up to `15`) |
| `npu://0000:1f:00.0`, `npu://1f:00.0`, `npu://?bdf=0000:1f:00.0`, `npu://bdf=1f:00.0` | Matches the kernel NPU sysfs class device symlink to the canonical lowercase PCIe BDF |
| `LITENPU_DEVICE_URI=<uri>` | Env override used by ORT & ExecuTorch adapters when no URI is embedded in the model |

Explicit missing indices (`npu://1` on a 1-card box) or missing BDFs always return `LITENPU_ERR_NOT_FOUND` (`-22`)—never silent fallback. Multiple processes or threads can share cards safely with per-fd BO quotas (`per_fd_quota_bytes`) and automatic cleanup on exit or `SIGKILL`.

## Diagnostics, Hardware POST & Native Apps

### Diagnostics (`litenpu_diag`)

Prints capabilities, VRAM totals, runs a 64 KiB H2C + C2H VRAM DMA round-trip test, and checks device stats:

```sh
./build/demo_pcie_linux/litenpu_diag --uri npu://0
./build/demo_pcie_linux/litenpu_diag --uri npu://0 --memtest-kb 256
./build/demo_pcie_linux/litenpu_diag --uri npu://0 --memtest-kb 0 --no-irq
```

### Hardware POST (`litenpu_post`)

```sh
# Capability-filtered bit-exact functional POST + short batched perf sweep
./build/demo_pcie_linux/litenpu_post \
    --uri npu://0 \
    --post-dir build/demo_pcie_linux/post

# Multi-process concurrency (4 workers) + SIGKILL cleanup stress test
./build/demo_pcie_linux/litenpu_post \
    --uri npu://0 \
    --post-dir build/demo_pcie_linux/post \
    --perf short --batch 4 --iters 20 --multiprocess 4 --test-kill9
```

### Direct Model Runner (`litenpu_demo`)

```sh
# Zero-copy BOs (recommended)
./build/demo_pcie_linux/litenpu_demo \
    --uri npu://0 \
    --pkg build/demo_pcie_linux/models/model.pkg.bin \
    --samples build/demo_pcie_linux/models/samples.bin \
    --zero-copy

# User-space calloc buffer path
./build/demo_pcie_linux/litenpu_demo \
    --uri npu://0 \
    --pkg build/demo_pcie_linux/models/model.pkg.bin \
    --samples build/demo_pcie_linux/models/samples.bin \
    --user-buf

# Async pipelining + group-wait batched benchmark
./build/demo_pcie_linux/litenpu_demo \
    --uri npu://0 \
    --pkg build/demo_pcie_linux/models/model.pkg.bin \
    --samples build/demo_pcie_linux/models/samples.bin \
    --async --group-wait --batch 4 --iters 50 --warmup 5

# Stress run: strict hardware, batch=8, 200 timed async iterations (also shown in --help)
./build/demo_pcie_linux/litenpu_demo \
    --uri npu://0 \
    --pkg build/demo_pcie_linux/models/model.pkg.bin \
    --samples build/demo_pcie_linux/models/samples.bin \
    --strict-hw --batch 8 --iters 200 --warmup 10 --async --perf-only

# Force every layer onto CPU (LITENPU_FALLBACK_FORCE_CPU, no hardware jobs)
./build/demo_pcie_linux/litenpu_demo \
    --uri npu://0 \
    --pkg build/demo_pcie_linux/models/model.pkg.bin \
    --samples build/demo_pcie_linux/models/samples.bin \
    --cpu-only --verify-only
```

Execution-path options: `--strict-hw` rejects models requiring CPU fallback
(`LITENPU_FALLBACK_DISABLED`), while `--cpu-only` forces every layer onto the CPU
(`LITENPU_FALLBACK_FORCE_CPU`, `hw_cycles=0`); the two options are mutually exclusive.
`mock://` selects the opt-in host software tile backend and is not the same as CPU-only.
`--verify-only` / `--perf-only` only control which run phases execute, not the execution path.

### One-Command ONNX Runner (`deploy/pcie_linux/run_onnx.py`)

Compiles a quantized ONNX model against `csr.csv`/manifest hardware metadata, generates golden `"LNSM"` vectors with `GoldenTileEmulator`, resolves the runtime NPU clock via `litenpu_get_hw_info()` (with `LITENPU_NPU_HZ` as an optional override/legacy fallback), and runs `litenpu_demo`:

```sh
# Built-in MNIST INT8 QDQ CNN on card 0
python3 deploy/pcie_linux/run_onnx.py --default-mnist --uri npu://0

# Custom quantized QDQ ONNX model with async batched benchmark
python3 deploy/pcie_linux/run_onnx.py \
    --onnx path/to/model_int8_qdq.onnx \
    --csr-csv build/demo_pcie_linux/csr.csv \
    --uri npu://0 \
    --samples 4 --batch 4 --iters 20 --warmup 2 --async --group-wait

# Offline check without FPGA hardware (requires an opt-in mock-enabled library build)
python3 deploy/pcie_linux/run_onnx.py --default-mnist --uri mock:// --verify-only

# Force every layer onto CPU via the shared demo binary
python3 deploy/pcie_linux/run_onnx.py --default-mnist --uri npu://0 --cpu-only --verify-only
```

## ONNX Runtime Integration (`liblitenpu_ort.so`)

The ORT adapter partitions supported subgraphs into `com.litenpu::LiteNPUSubgraph` custom ops while leaving unsupported ops (like `PRelu`) on ORT's `CPUExecutionProvider`.

### 1. Build `liblitenpu_ort.so` and `ort_runner`

```sh
source env.sh

# Build liblitenpu.so + liblitenpu_ort.so (no external ORT headers needed)
make -C driver OUT_DIR=build/demo_pcie_linux all ort_plugin

# Build C++17 ort_runner (auto-detects ORT via pkg-config libonnxruntime)
make -C adapters/onnxruntime \
    OUT_DIR=build/pcie_ort \
    DRV_DIR=build/demo_pcie_linux \
    runner_cpp
```

*(If `pkg-config` can't find your ORT C++ SDK, pass `ORT_INCLUDE_DIR=... ORT_LIB_DIR=...`. Use `all` or `runner_c` to build the zero-ORT-SDK C99 runner `ort_plugin_runner_c`.)*

### 2. Run Python ONNX Runtime (`adapters/onnxruntime/run_ort_litenpu.py`)

```sh
# Hybrid Conv+Relu+Flatten+Gemm (FPGA) + trailing PRelu (ORT CPU EP)
python3 adapters/onnxruntime/run_ort_litenpu.py \
    --mixed \
    --uri npu://0 \
    --plugin build/demo_pcie_linux/liblitenpu_ort.so \
    --csr-csv build/demo_pcie_linux/csr.csv \
    --save-partitioned build/pcie_ort/mixed_part.onnx \
    --save-io-dir build/pcie_ort/io_mixed

# Built-in MNIST INT8 QDQ CNN (also exports partitioned ONNX + FP32 vectors for C++ ort_runner)
python3 adapters/onnxruntime/run_ort_litenpu.py \
    --default-mnist \
    --uri npu://0 \
    --plugin build/demo_pcie_linux/liblitenpu_ort.so \
    --csr-csv build/demo_pcie_linux/csr.csv \
    --samples 8 \
    --save-partitioned build/pcie_ort/mnist_part.onnx \
    --save-io-dir build/pcie_ort/io_mnist

# Custom quantized ONNX model on a specific PCIe BDF
python3 adapters/onnxruntime/run_ort_litenpu.py \
    --model path/to/model_int8_qdq.onnx \
    --uri npu://0000:1f:00.0 \
    --fallback-policy disabled \
    --plugin build/demo_pcie_linux/liblitenpu_ort.so \
    --csr-csv build/demo_pcie_linux/csr.csv
```

### 3. Run C++ ONNX Runtime (`ort_runner`)

```sh
LITENPU_DEVICE_URI=npu://0 ./build/pcie_ort/ort_runner \
    --plugin build/demo_pcie_linux/liblitenpu_ort.so \
    --model build/pcie_ort/mnist_part.onnx \
    --input build/pcie_ort/io_mnist/in_0.bin \
    --ref build/pcie_ort/io_mnist/ref_0.bin \
    --tol 0.0 \
    --warmup 2 \
    --iters 20
```

*(You can also pass `--uri npu://0` directly instead of `LITENPU_DEVICE_URI`.)*

### 4. Runtime Notes

- **`LITENPU_DEVICE_URI`**: Picks the card (`npu://0`, `npu://1`, `npu://0000:1f:00.0`, etc.) when `device_uri` isn't embedded via `--embed-uri`.
- **No silent `mock://` fallback**: `liblitenpu_ort.so` probes `npu://` -> `baremetal://` and errors out if no hardware is present. Set `LITENPU_ALLOW_MOCK_FALLBACK=1` only when intentionally testing with an opt-in `LITENPU_ENABLE_MOCK_BACKEND=1` build on the emulator.
- **Automatic quant & layout handling (`LITENPU_IO_LAYOUT_LOGICAL`)**: `litenpu_session` handles FP32 quant/dequant and `NCHW <-> NHWC` (4D) / `NCL <-> NLC` (3D) transposes from each v6 `.pkg.bin`'s 64-byte IO records in the LCP2 `CONSTANTS` section.

## ExecuTorch Integration (`liblitenpu_et.a` + `.pte`)

### 1. Isolated ExecuTorch Environment

Keep PyTorch and ExecuTorch inside `${LITENPU_BUILD_DIR:-build}/et_venv` and `${LITENPU_BUILD_DIR:-build}/executorch_src` so your base venv stays clean:

```sh
source env.sh
python3 -m venv build/et_venv
build/et_venv/bin/pip install --upgrade pip
# Install PyTorch, torchao, pyyaml, and ExecuTorch matching your checkout in build/executorch_src
```

Make sure `build/et_venv/bin/python` can import `torch`, `torchao`, `executorch`, and `yaml`.

### 2. Export a `.pte` Model (`LiteNPUPartitioner` / `export_to_litenpu_pte`)

`adapters/executorch/aot_partitioner.py` quantizes via PT2E, delegates supported subgraphs to `LiteNPUBackend` (`ETLT`-framed `.pkg.bin`), and leaves unsupported ops on portable CPU kernels:

```sh
mkdir -p build/pcie_et
build/et_venv/bin/python - <<'PY'
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

from litenpu.common import load_hw_config_from_dir
from litenpu.adapters.executorch.aot_partitioner import export_to_litenpu_pte

class TinyCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(8, 16, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc   = nn.Linear(16, 10)

    def forward(self, x):
        x = self.pool(self.relu(self.conv(x))).flatten(1)
        return self.fc(x)

hw_cfg = load_hw_config_from_dir("build/demo_pcie_linux/csr.csv")
torch.manual_seed(0)
model = TinyCNN().eval()
x = torch.randn(1, 8, 8, 8, dtype=torch.float32)

pte_bytes = export_to_litenpu_pte(
    model,
    (x,),
    output_path="build/pcie_et/model.pte",
    hw_config=hw_cfg,
    fallback_policy="disabled",
    quantize=True,
    calibration_inputs=[(x,)],
)
Path("build/pcie_et/in_0.bin").write_bytes(np.ascontiguousarray(x.numpy(), dtype=np.float32).tobytes())
print(f"Exported build/pcie_et/model.pte ({len(pte_bytes)} bytes)")
PY
```

### 3. Build `liblitenpu_et.a` and `et_runner` (`x86_64`)

```sh
source env.sh
./adapters/executorch/build_et_runtime.sh \
    --arch x86_64 \
    --driver-dir build/demo_pcie_linux \
    --output-dir build/pcie_et \
    --executorch-src build/executorch_src \
    --python build/et_venv/bin/python
```

*(Use `--select-ops all` to link every portable kernel, and `-j <N>` to control CMake parallelism.)*

### 4. Run C++ `et_runner` on FPGA

```sh
# Target card 0 (or BDF: LITENPU_DEVICE_URI=npu://0000:1f:00.0)
LITENPU_DEVICE_URI=npu://0 ./build/pcie_et/et_runner \
    --pte build/pcie_et/model.pte \
    --in build/pcie_et/in_0.bin \
    --out build/pcie_et/out_0.bin \
    --repeat 10

# Verify bit-exact against a golden FP32 reference (--ref)
LITENPU_DEVICE_URI=npu://0 ./build/pcie_et/et_runner \
    --pte build/pcie_et/model.pte \
    --in build/pcie_et/in_0.bin \
    --ref build/pcie_et/ref_0.bin \
    --tol 0.0
```

Expected output: `PASS ET_RUNNER pte=... delegated=1 ... max_abs_diff=0 ulp_mismatches=0 ... 0-ULP`. Like the ORT plugin, `LiteNPUETBackend` uses `LITENPU_IO_LAYOUT_LOGICAL` and won't fall back to `mock://` unless `LITENPU_ALLOW_MOCK_FALLBACK=1` is set.

## Troubleshooting & Quick Checks

1. **Boot ROM `0x4c4e5052` (`"LNPR"`) handshake** — check `dmesg | grep -iE "litenpu|LNPR|Boot ROM"`:
   - `0x4c4e5052` (`LNPR`): Memory init and Boot ROM self-test passed.
   - `0x4c4e4230` (`LNB0` timeout): Boot ROM is still running or hung.
   - `0x4c4e4544` (`LNED`) / `0x4c4e4553` (`LNES`): Memory init or onboard self-test failed.
   - `0xffffffff`: PCIe BAR0 link is down — run `sudo bash deploy/pcie_reload.sh --bitstream build/demo_pcie_linux/fpga.bit --bdf <BDF> --settle-sec 3` and reload `litenpu_npu.ko`.
2. **PCIe Link & BAR0:**
   ```sh
   lspci -nn -d 10ee:
   lspci -vv -s 0000:1f:00.0 | grep -E "LnkCap:|LnkSta:|Region 0:"
   ```
3. **MSI interrupts:**
   Inspect the kernel interrupt table for the `litenpu` entry and confirm the `litenpu-<BDF>` count increments after running `litenpu_diag`, `litenpu_post`, or `litenpu_demo`.
4. **Strict absent-card check:**
   ```sh
   ./build/demo_pcie_linux/litenpu_diag --uri npu://15
   ```
   Should fail immediately with `rc=-22 (Not found)` rather than opening card 0 or `mock://`.
5. **VRAM leak check:**
   Read the card's `mem_total_bytes` and `mem_free_bytes` sysfs attributes and verify `mem_free_bytes` returns to its pre-run value when nothing else is using the card.
6. **GOPS scaling:** `litenpu_diag`, `litenpu_post`, and `litenpu_demo` read the NPU/system clocks via `litenpu_get_hw_info()`; set `LITENPU_NPU_HZ` only as an explicit override or legacy fallback.
