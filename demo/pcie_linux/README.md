# LiteNPU PCIe Linux Accelerator Demo (`demo/pcie_linux`)

`demo/pcie_linux` builds and runs the production host Linux PCIe kernel driver, userspace C11 runtime, diagnostics, Hardware POST, ONNX runner, ONNX Runtime CustomOp plugin, and ExecuTorch delegate stack against LiteNPU PCIe FPGA accelerator cards (`targets/xc7k70t_litenpu_pcie.py`).

---

## Architecture Overview

```text
+-----------------------------------------------------------------------------+
|  Host User Space (x86_64 / ARM64 Linux)                                     |
|   - Apps      : `litenpu_diag`, `post_linux`, `demo_pcie_linux`, `run_onnx.py`
|   - Frameworks: ONNX Runtime (`liblitenpu_ort.so`, `ort_runner`)            |
|                 ExecuTorch (`liblitenpu_et.a`, `et_runner`)                 |
|   - Runtime   : `liblitenpu.so` (`driver/include/litenpu.h`)                |
|       * Default `npu://` (`backend_npu_dev.c` ioctl/mmap/poll on `/dev/npu*`)
|       * Debug fallback `pcie://` (`backend_pcie.c` via sysfs `resource0`; BAR0 CSR inspection only — BO/DMA memtest & inference require `npu://`)   |
|       * Offline emulation `mock://` (`backend_mock.c`)                      |
+------------------------------------+----------------------------------------+
                                     |  ioctl / mmap / poll (`/dev/npu*`)
+------------------------------------v----------------------------------------+
|  Unified Kernel Driver (`litenpu_npu.ko` -> `driver/kernel/bus/npu_pci.c`)  |
|   - Binds Xilinx PCIe Gen2 Endpoints (`0x10ee:7024/7022/7021`)             |
|   - Exposes `/dev/npu` (card 0) .. `/dev/npu15` + `/sys/class/npu/npu*/`    |
|   - Pins 64 KiB BAR0 MMIO (`0x0000..0xFFFF`) covering Boot ROM handoff,      |
|     Core0..7 CSRs, `pcie_dma0`, `pcie_msi`, `pcie_phy`, and `vram_dma`      |
|   - Allocates 256 MiB device-local DDR2 VRAM + page-backed host BOs (`vmap`) |
|   - Drives 64-bit batched H2C/C2H DMA + PCIe MSI (`litenpu-<BDF>`)          |
+------------------------------------+----------------------------------------+
                                     |  PCIe Gen2 x4 (BAR0 MMIO + DMA + MSI)
+------------------------------------v----------------------------------------+
|  FPGA Endpoint (`XC7K70T-FBG676-1`, HyVision `HVS PCIe-OPT01 REV.F`)        |
|   - `S7PCIEPHY` (128-bit, 1 MiB BAR0) + `LitePCIeDMA` (`pcie_dma0`) + MSI   |
|   - 64-bit `VRAMDMABridge` <-> 128-bit `LiteDRAMNativePort` (256 MiB DDR2)  |
|   - `LiteNPUCore` 1..8 `TileEngine` (`CommandRing v2`, async `cd_npu` 125 MHz)
|   - Minimal cacheless VexRiscv Boot ROM (`software/pcie_boot_rom/`)         |
|       * Calibrates DDR2, runs 0-ULP `CommandRing v2` self-test, scrubs VRAM |
|       * Writes `ctrl_scratch = 0x4c4e5052` ("LNPR") & self-parks (`cpu_rst`)
|       * SoC Wishbone uses `bus_arbiter="transaction"` for clean host takeover |
+-----------------------------------------------------------------------------+
```

Key hardware/driver invariants:
- **Boot ROM Self-Park & Handshake (`magic=0x4c4e5052`)**: At power-on or volatile SRAM JTAG load, the minimal cacheless VexRiscv Boot ROM calibrates 32-bit DDR2-800, runs an onboard `CommandRing v2` 0-ULP self-test, resets `LiteNPUCore` / `VRAMDMABridge` / `LitePCIeMSI`, writes `0x4c4e5052` (`"LNPR"`) to `ctrl_scratch`, and asserts `cpu_rst` to self-park passively. `litenpu_npu.ko` polls `ctrl_scratch` on `probe()` before registering `/dev/npu*`.
- **Transaction-Level Bus Arbitration (`bus_arbiter="transaction"`)**: Ensures Host PCIe BAR0 MMIO accesses never collide mid-burst with onboard Boot ROM transactions.
- **Pinned 64 KiB BAR0 Window**: `npu_pci.c` maps strictly `0x10000` (64 KiB) of BAR0 (`0x0000` `ctrl`, `0x2000` `litenpu`, `0x2800` `pcie_dma0`, `0x3000` `pcie_msi`, `0x3800` `pcie_phy`, `0x5800` `vram_dma`, `0x8000+` multi-core banks).
- **Zero Source Duplication**: `demo_pcie_linux` and `post_linux` compile directly from `demo/riscv_linux/{demo_riscv_linux.c,post_linux_main.c}` against `driver/include/litenpu.h` and `liblitenpu.so`.

---

## Prerequisites & Environment

Always start by sourcing `env.sh` from the repository root (loads optional `.env.local`, defaults `LITENPU_BUILD_DIR=build`, and defines `litenpu_source_vivado`):

```sh
source env.sh
```

- **Host C/C++ toolchain**: `gcc`, `g++`, `make`, `ar`, `cmake`, `pkg-config`.
- **Linux kernel headers** (required for `litenpu_npu.ko`):
  - Verify `/lib/modules/$(uname -r)/build` exists (or pass `KDIR=<path>` to `make` / `build.sh`, or `--skip-kmod` when building userspace only).
- **FPGA JTAG & PCIe utilities**: `openFPGALoader` and `lspci` (`pciutils`).
- **Gateware / Boot ROM toolchain** *(only needed when building gateware from `targets/xc7k70t_litenpu_pcie.py`, skipped with `--reuse-soc-dir`)*:
  - `riscv64-unknown-elf-gcc` on `PATH` (for `software/pcie_boot_rom/`).
  - Vivado via `vivado` on `PATH` or `LITEX_ENV_VIVADO` in `.env.local` (sourced automatically via `litenpu_source_vivado` inside `build.sh`).
- **Python 3.10+ ML stack**: `numpy`, `onnx`, and `onnxruntime` (required for `run_onnx.py`, package generation, and Python `run_ort_litenpu.py`).
- **Optional C++ ONNX Runtime SDK**: `libonnxruntime-dev` discoverable via `pkg-config libonnxruntime`, or set `ORT_INCLUDE_DIR` + `ORT_LIB_DIR` when building `ort_runner`. *(Note: building `liblitenpu_ort.so` and the C99 runner `ort_plugin_runner_c` does **not** require external ORT headers.)*
- **Optional ExecuTorch `.pte` environment**: Isolate PyTorch + ExecuTorch inside `${LITENPU_BUILD_DIR:-build}/et_venv` and checkout ExecuTorch under `${LITENPU_BUILD_DIR:-build}/executorch_src` so the base environment remains untouched.

Keep all temporary, cache, and build outputs under `${LITENPU_BUILD_DIR:-build}` with zero hardcoded host paths.

---

## Stage A — Bitstream Build, Volatile SRAM Hot-Reload & SPI Flash Cold Boot

### 1. Build the 125 MHz CNN PCIe Bitstream

`targets/xc7k70t_litenpu_pcie.py` defaults to `--features CNN`, `--npu-clk-freq 125e6`, `--sys-clk-freq 100e6`, `--nlanes 4`, and `--ddram-width 32` (256 MiB DDR2 VRAM):

```sh
source env.sh
python3 targets/xc7k70t_litenpu_pcie.py \
    --build \
    --features CNN \
    --npu-clk-freq 125000000 \
    --output-dir build/pcie_prod_cnn_125m
```

*(Alternatively, `deploy/build_hw.py --target targets/xc7k70t_litenpu_pcie.py --features CNN --npu-clk-freq 125000000 --output-dir build/pcie_hw` or `./demo/pcie_linux/build.sh --target targets/xc7k70t_litenpu_pcie.py` drives the target build directly. Pass `--no-compile-gateware` to elaborate RTL + `csr.csv` + `soc.json` without running Vivado PnR.)*

### 2. Volatile SRAM Hot-Reload Without Host Reboot (`deploy/pcie_reload.sh`)

Never write SPI flash during normal development. `deploy/pcie_reload.sh` safely hot-reloads the FPGA over JTAG into **volatile SRAM** (`openFPGALoader` without `-f/--flash`) while keeping the host OS running:

1. Finds the Xilinx PCIe endpoint (`10ee:*`, strictly excluding `06xx` bridges) or uses `--bdf <BDF>`.
2. Unbinds any attached driver (such as `litenpu`) and removes the PCIe device via `/sys/bus/pci/devices/<BDF>/remove`.
3. Programs volatile SRAM via `openFPGALoader -c <cable> <bitstream>`.
4. Sleeps `--settle-sec` seconds (use `3` so DDR2 calibration, Boot ROM 0-ULP self-test, and PCIe link training finish before rescan).
5. Triggers `/sys/bus/pci/rescan` and verifies link speed/BAR0 with `lspci`.

```sh
# Preview planned unbind / SRAM load / rescan steps without touching hardware
bash deploy/pcie_reload.sh \
    --dry-run \
    --bitstream build/demo_pcie_linux/fpga.bit \
    --bdf 0000:1f:00.0

# Hot-reload FPGA volatile SRAM and re-enumerate PCIe endpoint
sudo bash deploy/pcie_reload.sh \
    --bitstream build/demo_pcie_linux/fpga.bit \
    --bdf 0000:1f:00.0 \
    --cable digilent_hs2 \
    --settle-sec 3
```

**Multi-card safety guard**: If more than one `10ee:*` PCIe endpoint is present on the host, `deploy/pcie_reload.sh` intentionally aborts unless `--bdf <BDF>` (canonical `0000:1f:00.0` or short `1f:00.0`) is specified explicitly.

### 3. SPI Flash Cold-Boot Note

`targets/xc7k70t_litenpu_pcie.py` configures x2 SPI bitstream properties (`SPI_BUSWIDTH 2`, `CONFIGRATE 66`, `SPI_FALL_EDGE YES`). For cold power-on enumeration during host BIOS/UEFI POST (before Linux boots), a board must already have a valid gateware image in SPI flash. Keep `deploy/pcie_reload.sh` strictly for volatile SRAM iteration; flash only intentionally outside automated workflows.

---

## Stage B — Kernel Driver & Userspace Build (`build.sh` & `Makefile`)

### 1. Build via `demo/pcie_linux/build.sh`

Reuse an existing synthesized SoC directory (`csr.csv`, `soc.json`, `fpga.bit`):

```sh
source env.sh
./demo/pcie_linux/build.sh --reuse-soc-dir build/pcie_prod_cnn_125m
```

Or run the full SoC + software + package pipeline in one invocation:

```sh
source env.sh
./demo/pcie_linux/build.sh \
    --target targets/xc7k70t_litenpu_pcie.py \
    --features CNN \
    --npu-clk-freq 125000000
```

#### `demo/pcie_linux/build.sh` Options

| Option | Default | Description |
|---|---|---|
| `--target <PATH>` | *(required unless `--reuse-soc-dir`)* | LiteX PCIe SoC target script (e.g., `targets/xc7k70t_litenpu_pcie.py`) |
| `--reuse-soc-dir <DIR>` | — | Copy `csr.csv`, `soc.json`, `fpga.bit` from existing SoC build dir and skip gateware build |
| `--output-dir <DIR>` | `${LITENPU_BUILD_DIR:-build}/demo_pcie_linux` | Output staging directory (or `OUTPUT_DIR=...`) |
| `--no-compile-gateware` / `--no-compile` | off | Elaborate Verilog + `csr.csv` + `soc.json` only; skip Vivado synthesis/PnR |
| `--skip-host-build` | off | Skip building userspace driver, apps, `litenpu_npu.ko`, and packages |
| `--skip-kmod` | off | Skip building `litenpu_npu.ko` |
| `--skip-packages` | off | Skip generating `post/` and `models/` packages |
| `--with-legacy-post` | off | Also build legacy static `demo_post` binary |
| `--onnx <PATH>` | *(auto QDQ model)* | Quantized `.onnx` or precompiled `.pkg.bin` staged in `models/model.pkg.bin` |
| `--samples <N>` | `4` | Number of golden samples generated in `samples.bin` |
| `--features <EXPR>` | `CNN` | `HWFeature` preset/expression (`CORE_BASE`, `CNN`, `SEQ_TF`, `VIT`, `CNN+LOWBIT`, `FULL`) |
| `--num-cores <N>` | `1` | Parallel `TileEngine` instances (`1..8`) forwarded to `<TARGET_PY>` |
| `--tile-m` / `--tile-n` / `--tile-k` | `16` | Output-stationary tile dimensions forwarded to `<TARGET_PY>` |
| `--simd-k` / `--lanes-n` | `8` | Inner SIMD width and parallel PE lanes forwarded to `<TARGET_PY>` |
| `--onchip-arena-kb <KB>` | `64` | On-chip BRAM activation scratchpad in KiB (`0` disables) |
| `--norm-max-row-bytes <BYTES>` | `4096` | `NormReduceEngine` max row buffer width in bytes |
| `--npu-clk-freq <HZ>` | `125000000.0` | Async `TileEngine` clock domain frequency (`0` = synchronous) |
| `--sys-clk-freq <HZ>` | `100e6` | System / DDR2 / AXI clock domain frequency |

Staged artifacts in `build/demo_pcie_linux/`:
- `liblitenpu.so`, `liblitenpu.a`, `litenpu_diag`, `demo_pcie_linux`, `post_linux`
- `litenpu_npu.ko` (when `KDIR` is present and `--skip-kmod` is unset)
- `models/` (`model.pkg.bin`, `samples.bin`, `model_info.json`)
- `post/` (`manifest.txt`, capability-filtered `.pkg.bin` + `.samples.bin` suites)
- `csr.csv`, `soc.json`, `fpga.bit`

### 2. Direct `demo/pcie_linux/Makefile` Targets

When iterating on driver or C applications without re-running Python packaging:

```sh
source env.sh
make -C demo/pcie_linux all       # builds driver + apps + kmod_if_avail
make -C demo/pcie_linux driver    # builds liblitenpu.{so,a} and litenpu_diag
make -C demo/pcie_linux apps      # builds demo_pcie_linux and post_linux
make -C demo/pcie_linux kmod      # builds litenpu_npu.ko (requires KDIR)
make -C demo/pcie_linux clean
```

Supported Make variables: `OUT_DIR`, `KDIR` (default `/lib/modules/$(uname -r)/build`), `SKIP_KMOD=1`, `CC` / `CROSS_CC`, `AR` / `CROSS_AR`, `ARCH`, `CROSS_COMPILE`, `KERNEL_CC`, `KERNEL_LD`.

### 3. Load & Inspect `litenpu_npu.ko`

```sh
sudo rmmod litenpu_npu 2>/dev/null || true
sudo insmod build/demo_pcie_linux/litenpu_npu.ko

ls -l /dev/npu*
readlink -f /sys/class/npu/npu/device
cat /proc/interrupts | grep litenpu
dmesg | grep -iE "litenpu|LNPR|Boot ROM" | tail -n 20
```

Expected kernel log markers on healthy probe:
- `Boot ROM ready magic=0x4c4e5052`
- `registered /dev/npu (1 cores, feat=..., tile=16x16x16, pool=268435456B)`
- `/proc/interrupts` shows an MSI IRQ named `litenpu-<BDF>` (e.g., `litenpu-0000:1f:00.0`).

*(If `/dev/npu*` is owned by `root`, configure a udev rule or run inference commands with appropriate device permissions.)*

---

## Stage C — Multi-Card Addressing (`npu0`, `npu1`, ..., PCIe BDF)

`litenpu_npu.ko` registers up to 16 devices as `/dev/npu` (card 0) and `/dev/npu1`..`/dev/npu15`, each with its own VRAM pool, job queue, sysfs class directory (`/sys/class/npu/npu*/`), and PCIe MSI vector (`litenpu-<BDF>`).

```sh
# Enumerate every active /dev/npu* node, PCIe BDF, tile config, VRAM free/total, and job count
./build/demo_pcie_linux/litenpu_diag --list
```

Supported `npu://` (and `npu_dev://`) URIs in `liblitenpu.so` (`backend_npu_dev.c`):

| URI Form | Resolution Behavior |
|---|---|
| `npu://` | Bare default: opens `/dev/npu` (falling back across `/dev/npu0`..`/dev/npu15` only if bare `npu://`) |
| `npu://0`, `npu://npu`, `npu://npu0`, `npu:///dev/npu0` | Opens card 0 (`/dev/npu` or `/dev/npu0`) |
| `npu://1`, `npu://npu1`, `npu:///dev/npu1` | Opens card 1 (`/dev/npu1`, up to index `15`) |
| `npu://0000:1f:00.0`, `npu://1f:00.0`, `npu://?bdf=0000:1f:00.0`, `npu://bdf=1f:00.0` | Resolves `/sys/class/npu/npu*/device` symlink matching canonical lowercase PCIe BDF |
| `LITENPU_DEVICE_URI=<uri>` | Environment override used by ONNX Runtime & ExecuTorch adapters when no node/spec URI is embedded |

- **Strict non-fallback**: An explicit absent card index (`npu://1` on a 1-card host) or absent BDF (`npu://0000:ff:1f.7`) returns `LITENPU_ERR_NOT_FOUND` (`-22`) — it never silently falls back to card 0 or `mock://`.
- **Concurrent multi-card / multi-session safety**: Multiple processes or threads can open `npu://0` and `npu://1` (or open separate file descriptors on the same card) concurrently with kernel-arbitrated BO isolation, per-fd BO quotas (`per_fd_quota_bytes`), and automatic cleanup on process exit or `SIGKILL`.

---

## Stage D — Diagnostics, Hardware POST & ONNX Applications

Always pass `LITENPU_NPU_HZ=125000000` (matching `--npu-clk-freq`) when invoking `post_linux` or `demo_pcie_linux` directly so `[NPU-PERF]` GOPS telemetry uses the synthesized `cd_npu` frequency (`run_onnx.py` reads `csr.csv` and sets `LITENPU_NPU_HZ` automatically).

### 1. Diagnostics (`litenpu_diag`)

```sh
./build/demo_pcie_linux/litenpu_diag --uri npu://0
# Skip BO DMA round-trip test or override size:
./build/demo_pcie_linux/litenpu_diag --uri npu://0 --memtest-kb 256
./build/demo_pcie_linux/litenpu_diag --uri npu://0 --memtest-kb 0 --no-irq
```

`litenpu_diag` prints capabilities, VRAM totals, performs a 64 KiB host-staging-poisoned H2C + C2H VRAM DMA round-trip test, and verifies device stats.

### 2. Hardware POST (`post_linux`)

```sh
# Capability-filtered 0-ULP functional POST + short batched perf sweep
LITENPU_NPU_HZ=125000000 ./build/demo_pcie_linux/post_linux \
    --uri npu://0 \
    --post-dir build/demo_pcie_linux/post

# Multi-process concurrency (4 workers) + SIGKILL resource-reclamation resilience test
LITENPU_NPU_HZ=125000000 ./build/demo_pcie_linux/post_linux \
    --uri npu://0 \
    --post-dir build/demo_pcie_linux/post \
    --perf short \
    --batch 4 \
    --iters 20 \
    --multiprocess 4 \
    --test-kill9
```

### 3. Direct Model Runner (`demo_pcie_linux`)

```sh
# Default zero-copy BOs (recommended)
LITENPU_NPU_HZ=125000000 ./build/demo_pcie_linux/demo_pcie_linux \
    --uri npu://0 \
    --pkg build/demo_pcie_linux/models/model.pkg.bin \
    --samples build/demo_pcie_linux/models/samples.bin \
    --zero-copy

# User-space calloc buffer path (--user-buf)
LITENPU_NPU_HZ=125000000 ./build/demo_pcie_linux/demo_pcie_linux \
    --uri npu://0 \
    --pkg build/demo_pcie_linux/models/model.pkg.bin \
    --samples build/demo_pcie_linux/models/samples.bin \
    --user-buf

# Async pipelining + group-wait batched throughput benchmark
LITENPU_NPU_HZ=125000000 ./build/demo_pcie_linux/demo_pcie_linux \
    --uri npu://0 \
    --pkg build/demo_pcie_linux/models/model.pkg.bin \
    --samples build/demo_pcie_linux/models/samples.bin \
    --async \
    --group-wait \
    --batch 4 \
    --iters 50 \
    --warmup 5
```

### 4. One-Command ONNX Runner (`demo/pcie_linux/run_onnx.py`)

`run_onnx.py` compiles quantized ONNX models against `csr.csv` (auto-detecting `build/demo_pcie_linux/csr.csv` or `build/pcie_prod_cnn_125m/csr.csv`), generates deterministic golden `"LNSM"` vectors (`GoldenTileEmulator`), sets `LITENPU_NPU_HZ`, and runs `demo_pcie_linux`:

```sh
# Built-in MNIST INT8 QDQ CNN on card 0
python3 demo/pcie_linux/run_onnx.py --default-mnist --uri npu://0

# Custom quantized QDQ ONNX model with async batched benchmark
python3 demo/pcie_linux/run_onnx.py \
    --onnx path/to/model_int8_qdq.onnx \
    --csr-csv build/demo_pcie_linux/csr.csv \
    --uri npu://0 \
    --samples 4 \
    --batch 4 \
    --iters 20 \
    --warmup 2 \
    --async \
    --group-wait

# Offline verification without FPGA hardware
python3 demo/pcie_linux/run_onnx.py --default-mnist --uri mock:// --verify-only
```

---

## Stage E — Real ONNX Runtime Integration (`liblitenpu_ort.so`)

The ONNX Runtime adapter partitions supported subgraphs into `com.litenpu::LiteNPUSubgraph` custom op nodes while keeping unsupported operators (such as `PRelu`) on ONNX Runtime's `CPUExecutionProvider`.

### 1. Build `liblitenpu_ort.so` and `ort_runner`

```sh
source env.sh

# Build liblitenpu.so + liblitenpu_ort.so (requires no external ORT headers)
make -C driver OUT_DIR=build/demo_pcie_linux all ort_plugin

# Build C++17 `ort_runner` (auto-detects ORT via pkg-config libonnxruntime)
make -C adapters/onnxruntime \
    OUT_DIR=build/pcie_ort \
    DRV_DIR=build/demo_pcie_linux \
    runner_cpp
```

*(If your ONNX Runtime C++ SDK is not installed for `pkg-config`, pass `ORT_INCLUDE_DIR=<path/to/include> ORT_LIB_DIR=<path/to/lib>` to `make -C adapters/onnxruntime`. To also build the zero-ORT-SDK C99 runner `ort_plugin_runner_c`, run target `all` or `runner_c`.)*

### 2. Run Python ONNX Runtime (`adapters/onnxruntime/run_ort_litenpu.py`)

```sh
# Hybrid Conv+Relu+Flatten+Gemm (LiteNPUSubgraph on FPGA) + trailing PRelu (ORT CPU EP)
python3 adapters/onnxruntime/run_ort_litenpu.py \
    --mixed \
    --uri npu://0 \
    --plugin build/demo_pcie_linux/liblitenpu_ort.so \
    --csr-csv build/demo_pcie_linux/csr.csv \
    --save-partitioned build/pcie_ort/mixed_part.onnx \
    --save-io-dir build/pcie_ort/io_mixed

# Built-in MNIST INT8 QDQ CNN (also exports partitioned ONNX + raw FP32 input/ref for C++ ort_runner)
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

*(You can also pass `--uri npu://0` directly to `ort_runner` instead of exporting `LITENPU_DEVICE_URI`.)*

### 4. Key Runtime Semantics

- **`LITENPU_DEVICE_URI`**: Selects the target NPU card (`npu://0`, `npu://1`, `npu://0000:1f:00.0`, etc.) whenever `device_uri` is not embedded as an op attribute (`--embed-uri`).
- **No silent `mock://` fallback**: `liblitenpu_ort.so` probes `npu://` -> `uio://` -> `pcie://` -> `baremetal://` and fails with an error if hardware is unavailable. Set `LITENPU_ALLOW_MOCK_FALLBACK=1` only when intentionally testing against the software emulator.
- **Transparent layout & quant handling (`LITENPU_IO_LAYOUT_LOGICAL`)**: `litenpu_ort_custom_op.c` tags tensor views with `LITENPU_IO_LAYOUT_LOGICAL`, so `litenpu_session` automatically quantizes/dequantizes FP32 tensors and transposes `NCHW <-> NHWC` (4D) and `NCL <-> NLC` (3D) according to each package's 64-byte `PackageIOBinding` trailer.

---

## Stage F — Real ExecuTorch Integration (`liblitenpu_et.a` + `.pte`)

### 1. Isolated ExecuTorch Environment Under `build/`

Keep PyTorch and ExecuTorch isolated inside `${LITENPU_BUILD_DIR:-build}/et_venv` and `${LITENPU_BUILD_DIR:-build}/executorch_src` so the global Python environment remains unmodified:

```sh
source env.sh
python3 -m venv build/et_venv
build/et_venv/bin/pip install --upgrade pip
# Install PyTorch, torchao, pyyaml, and ExecuTorch matching your checkout in build/executorch_src
```

Ensure `build/executorch_src` contains the matching ExecuTorch source tree and `build/et_venv/bin/python` can import `torch`, `torchao`, `executorch`, and `yaml`.

### 2. Export a `.pte` Model (`LiteNPUPartitioner` / `export_to_litenpu_pte`)

`adapters/executorch/aot_partitioner.py` provides `LiteNPUPartitioner` and `export_to_litenpu_pte()`, which quantizes via PT2E, delegates LiteNPU-supported subgraphs to `LiteNPUBackend` (`ETLT`-framed `.pkg.bin`), and leaves unsupported ops on portable CPU kernels:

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

*(Pass `--select-ops all` to link all portable kernels or keep the default `--select-ops` list of common fallback ATen ops; pass `-j <N>` to control parallel CMake jobs.)*

### 4. Run C++ `et_runner` on FPGA

```sh
# Target card 0 by index (or target PCIe BDF: LITENPU_DEVICE_URI=npu://0000:1f:00.0)
LITENPU_DEVICE_URI=npu://0 ./build/pcie_et/et_runner \
    --pte build/pcie_et/model.pte \
    --in build/pcie_et/in_0.bin \
    --out build/pcie_et/out_0.bin \
    --repeat 10

# Verify 0-ULP against a golden FP32 reference file (--ref)
LITENPU_DEVICE_URI=npu://0 ./build/pcie_et/et_runner \
    --pte build/pcie_et/model.pte \
    --in build/pcie_et/in_0.bin \
    --ref build/pcie_et/ref_0.bin \
    --tol 0.0
```

Expected output: `PASS ET_RUNNER pte=... delegated=1 ... max_abs_diff=0 ulp_mismatches=0 ... 0-ULP`. Like the ORT plugin, `LiteNPUETBackend` uses `LITENPU_IO_LAYOUT_LOGICAL` and refuses `mock://` fallback unless `LITENPU_ALLOW_MOCK_FALLBACK=1` is set.

---

## Stage G — Verification & Troubleshooting

1. **Boot ROM `0x4c4e5052` (`"LNPR"`) Ready Magic**:
   - Check `dmesg | grep -iE "litenpu|LNPR|Boot ROM"`:
     - `0x4c4e5052` (`LNPR`): DDR2 calibrated and Boot ROM 0-ULP self-test passed.
     - `0x4c4e4230` (`LNB0` timeout): Boot ROM is still running or hung.
     - `0x4c4e4544` (`LNED`) / `0x4c4e4553` (`LNES`): DDR2 calibration or onboard self-test failed.
     - `0xffffffff`: PCIe BAR0 MMIO link down — run `sudo bash deploy/pcie_reload.sh --bitstream build/demo_pcie_linux/fpga.bit --bdf <BDF> --settle-sec 3` and reload `litenpu_npu.ko`.
2. **PCIe Link & BAR0 Check**:
   ```sh
   lspci -nn -d 10ee:
   lspci -vv -s 0000:1f:00.0 | grep -E "LnkCap:|LnkSta:|Region 0:"
   ```
3. **MSI Interrupt Delivery**:
   ```sh
   cat /proc/interrupts | grep litenpu
   ```
   Confirm the `litenpu-<BDF>` MSI interrupt count increments after running `litenpu_diag`, `post_linux`, or `demo_pcie_linux`.
4. **Strict `LITENPU_ERR_NOT_FOUND` on Absent Cards**:
   ```sh
   ./build/demo_pcie_linux/litenpu_diag --uri npu://15
   ```
   Must fail immediately with `rc=-22 (Not found)` rather than opening card 0 or `mock://`.
5. **VRAM Leak Check (`mem_free_bytes`)**:
   ```sh
   cat /sys/class/npu/npu/mem_total_bytes
   cat /sys/class/npu/npu/mem_free_bytes
   ```
   After `post_linux --test-kill9` or normal app exit, `mem_free_bytes` must equal `mem_total_bytes` (`268435456` for 256 MiB DDR2).
6. **Direct `pcie://` Debug Fallback**:
   If testing without `litenpu_npu.ko`, `litenpu_diag --uri pcie://0 --memtest-kb 0` accesses `/sys/bus/pci/devices/<BDF>/resource0` directly (`backend_pcie.c`, requires root/CAP_SYS_RAWIO) for BAR0 CSR inspection only; BO/DMA memtest (`--memtest-kb > 0`) and inference require `litenpu_npu.ko` (`npu://0`).
7. **Perf GOPS Scaling**:
   When running `demo_pcie_linux` or `post_linux` directly against a 125 MHz bitstream, export `LITENPU_NPU_HZ=125000000` (otherwise perf reporting defaults to `100.0 MHz`).
