# LiteNPU

**LiteNPU is a configurable, quantized neural-network accelerator and deployment stack for LiteX FPGA systems.** It combines an ONNX model compiler, a reusable Migen/LiteX tile engine, a C inference runtime, and reference integrations for bare-metal, Linux, PCIe, and AXI-based systems.

The hardware is built once for a selected tile geometry and feature set. Changing model topology, parameters, or weights normally means compiling a new `litenpu_pkg.bin` package; it does not require synthesizing a model-specific accelerator. The fixed hardware executes a model schedule loaded at runtime, and can fall back to CPU implementations for supported graph operations that are not accelerated by the selected bitstream.

## Why LiteNPU

- **Portable LiteX integration.** `add_litenpu(soc, ...)` attaches the engine to a LiteX SoC. It can use LiteDRAM NativePort, Wishbone, or an AXI master interface, so a board port generally consists of a target and its memory/interrupt wiring.
- **Model and bitstream separation.** The compiler emits a checked package with a schedule and packed weights. Hardware capabilities are recorded in SoC build artifacts and checked when the package is loaded.
- **Configurable area and operator coverage.** `--features` selects optional pointwise, spatial, transformer, and low-bit blocks. Tile dimensions, SIMD width, output lanes, scratchpad size, and clocks are also configurable.
- **Framework entry points.** The compiler consumes quantized ONNX graphs. The Linux C API can be used directly, and adapters are provided for ONNX Runtime and ExecuTorch to delegate supported graph regions while leaving other regions to the framework's CPU path.
- **Multiple deployment styles.** Examples cover a bare-metal soft-core SoC, a RISC-V Linux SoC, a PCIe-attached accelerator, and standalone AXI IP export. A mock backend supports host-side software development without an FPGA.
- **Bit-exact reference path.** The Python `GoldenTileEmulator`, C runtime, RTL simulations, and hardware tests provide accuracy comparisons for supported operators and configurations.

LiteNPU is an integer dataflow engine. The compiler targets statically quantized ONNX graphs, including INT8/UINT8 QDQ and QLinear forms and W4A8 INT4/UINT4 weight patterns such as supported `MatMulNBits` models. The tile compute path targets INT8/UINT8 activations and INT8 or packed INT4/UINT4 weights, not general FP32/FP16 execution. Actual model compatibility depends on quantization, static shape and the operators present in the exported graph. Consult the feature matrix below and test the exact ONNX file you intend to deploy.

`INT32` tensor outputs are available for selected runtime operations; FP16, BF16 and FP32 dtype codes are reserved in the ABI and are not executed by the tile. Framework adapters can accept framework tensors at their boundary, but quantize/convert them according to package IO metadata before the integer runtime executes.

## Architecture

```mermaid
flowchart TB
    subgraph HOST[Host or model development]
      ONNX[Quantized ONNX graph]
      COMP["Python compiler<br/>parse → IR → lower → pack"]
      PKG["litenpu_pkg.bin<br/>schedule + packed weights + IO metadata"]
      ORT["ONNX Runtime adapter"]
      ET["ExecuTorch AOT partitioner / backend"]
      ONNX --> COMP --> PKG
      ORT --> PKG
      ET --> PKG
    end

    subgraph SOC[LiteX SoC software]
      APP["Application / Linux userspace"]
      LIB["liblitenpu C runtime and driver"]
      SCHED["C99 runtime or persistent scheduler"]
      APP --> LIB --> SCHED
      PKG --> SCHED
    end

    subgraph FPGA[FPGA fabric: configured tile engine]
      DMA["Strided burst TensorDMA"]
      RING["CommandRing and CSR control"]
      CORE["Output-stationary tile<br/>SIMD MAC → INT32 accumulator → requantize"]
      PW["POINTWISE<br/>LUT, elementwise, 2D DMA ops"]
      SP["SPATIAL2D<br/>sliding window, Conv, Pool"]
      TF["TRANSFORMER<br/>transpose, BMM, norm, softmax"]
      LB["LOWBIT<br/>INT4/UINT4 unpack and group scale"]
      DMA <--> CORE
      RING --> CORE
      CORE --- PW
      CORE --- SP
      CORE --- TF
      CORE --- LB
    end

    MEM[(DDR / PS memory / SRAM)]
    SCHED --> RING
    DMA <--> MEM
    CORE --> DMA
```

The main matrix path is output-stationary: activation and weight tiles feed a SIMD processing array, partial sums remain in an INT32 accumulator, and a requantization/activation epilogue writes results through burst DMA. Optional engines share the streaming/DMA fabric. The soft CPU owns graph execution, package validation, tile scheduling, cache synchronization, and fallback operations; the FPGA owns the accelerated tensor dataflow.

### Model deployment path

```text
board target → LiteX build artifacts (csr.csv, soc.json, bitstream)
                                      ↓
                    compiler / deploy bundle builder
                                      ↓
             package + scheduler firmware + boot artifacts
                                      ↓
             UART / SD card / Linux driver / PCIe transport
```

The compiler can read `csr.csv` or a hardware manifest so generated packages match the chosen tile dimensions and feature mask. `deploy/build_hw.py`, `deploy/bundle.py`, and `deploy/transport.py` separate hardware builds, model packaging, and host transport.

## Deployment scenarios

| Scenario | Reference | What it is for | Status in this repository |
|---|---|---|---|
| Bare-metal FPGA SoC | [`demo/baremetal`](demo/baremetal/README.md) | Small, deterministic embedded inference; external Wishbone masters can feed batches through the demo bridge. | Firmware build, hardware self-test, and batch-feeder demo. |
| RISC-V Linux on FPGA | [`demo/riscv_linux`](demo/riscv_linux/README.md) | Linux userspace, C library, UIO or platform driver, model sessions, and framework adapters. | Linux image and demo build flow. |
| Linux host over PCIe | [`demo/pcie_linux`](demo/pcie_linux/README.md) | Host-controlled accelerator, DMA buffer objects, multi-session inference, ONNX Runtime and ExecuTorch integrations. | Reference endpoint, kernel driver, and host applications. |
| Processor/FPGA AXI integration | [AXI export demo](demo/zynq_linux/build.sh) | Export standalone AXI4 accelerator IP for integration with a processor memory system. | RTL exporter; the platform integration supplies clocks, memory, interrupt wiring, and device tree. |
| Host development | `driver/backends/backend_mock.c`, `bench/` | Compile packages, exercise the runtime API, and compare outputs without programming hardware. | Mock backend and software verification tools are present. |

All platform walkthroughs and feature-specific demo options are collected in [`demo/README.md`](demo/README.md).

## Getting started

### 1. Prepare the environment

LiteNPU is a Python package in a flat repository layout (`import litenpu`). The compiler needs Python 3.10+, LiteX/Migen, NumPy, ONNX, and ONNX Runtime. FPGA builds additionally need a LiteX platform/target for the selected system and its vendor toolchain. Targets use platforms from `litex-boards` where available; a target that needs an extra platform says so in [`targets/README.md`](targets/README.md). BIOS and firmware builds also need a RISC-V GCC toolchain. Linux driver builds need a C toolchain and, for the kernel module, matching Linux kernel headers.

#### System packages (Debian/Ubuntu)

```sh
sudo apt-get update
sudo apt-get install -y \
  build-essential git python3-venv python3-dev pkg-config \
  libssl-dev libffi-dev libreadline-dev libgmp-dev libmpfr-dev libmpc-dev \
  zlib1g-dev libelf-dev libncurses-dev device-tree-compiler bison flex bc \
  cpio rsync unzip curl wget xz-utils \
  gcc-riscv64-unknown-elf gcc-riscv64-linux-gnu g++-riscv64-linux-gnu \
  qemu-user-static
```

Package names differ on other distributions; install the equivalents. `device-tree-compiler` provides `dtc` for Linux device trees, and `qemu-user-static` runs RISC-V userspace binaries on the host.

#### Python environment

Debian/Ubuntu mark the system Python as externally managed (PEP 668), so `python3 -m pip install -e .` fails with `externally-managed-environment`. Use a virtual environment:

```sh
git clone https://github.com/tongchen126/LiteNPU.git
cd LiteNPU
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
source env.sh
```

If the repository is private, substitute your authenticated clone URL for the `https://` URL above.

#### LiteNPU and the LiteX ecosystem

`setup.py` declares the compiler/runtime baseline (`migen`, `litex`, `numpy`, `onnx`, `onnxruntime`). The FPGA targets need a newer LiteX ecosystem than the PyPI releases provide: some required packages (`litedsp`, `pythondata-cpu-vexriscv-smp`) have no PyPI release, and PyPI `litex-boards` does not contain every platform. Install the ecosystem from git checkouts:

```sh
mkdir -p third_party
git -C third_party clone --depth 1 https://github.com/enjoy-digital/litex.git
git -C third_party clone --depth 1 https://github.com/enjoy-digital/litedram.git
git -C third_party clone --depth 1 https://github.com/enjoy-digital/litepcie.git
git -C third_party clone --depth 1 https://github.com/enjoy-digital/liteeth.git
git -C third_party clone --depth 1 https://github.com/enjoy-digital/liteiclink.git
git -C third_party clone --depth 1 https://github.com/litex-hub/litespi.git
git -C third_party clone --depth 1 https://github.com/enjoy-digital/litesdcard.git
git -C third_party clone --depth 1 https://github.com/enjoy-digital/litescope.git
git -C third_party clone --depth 1 https://github.com/enjoy-digital/litedsp.git
git -C third_party clone --depth 1 https://github.com/litex-hub/litex-boards.git
git -C third_party clone --depth 1 --recursive https://github.com/litex-hub/pythondata-cpu-vexriscv.git
git -C third_party clone --depth 1 --recursive https://github.com/litex-hub/pythondata-cpu-vexriscv-smp.git
git -C third_party clone --depth 1 --recursive https://github.com/litex-hub/pythondata-software-picolibc.git
git -C third_party clone --depth 1 https://github.com/litex-hub/pythondata-software-compiler_rt.git
```

Install the ecosystem before the LiteNPU package so `pip` does not pull the older PyPI releases:

```sh
python3 -m pip install "migen==0.10.0" \
  pyyaml pyelftools requests packaging pyserial
for pkg in litex litedram litepcie liteeth liteiclink litespi litesdcard litescope litedsp litex-boards; do
  python3 -m pip install -e "third_party/${pkg}"
done
python3 -m pip install -e .
for pkg in pythondata-cpu-vexriscv pythondata-cpu-vexriscv-smp \
           pythondata-software-picolibc pythondata-software-compiler_rt; do
  python3 -m pip install -e "third_party/${pkg}"
done
python3 -m pip install meson ninja
```

`litex-boards` supplies the board platforms used by the targets; choose a revision that contains your board's platform. If a target needs a platform maintained outside `litex-boards`, install that package the same way and follow the dependency note in the target file. `pythondata-software-picolibc` carries its payload as a git submodule; the `--recursive` clone above initializes it (or run `git -C third_party/pythondata-software-picolibc submodule update --init --recursive`). The VexRiscv pythondata checkouts are cloned recursively as well because non-default cluster configurations may need their submodules.

`meson` and `ninja` build the LiteX BIOS; LiteX also needs `dtc` and a RISC-V GCC for BIOS/firmware builds.

#### Known-good versions

`migen==0.10.0` from PyPI is the recommended pin for this tree. Migen `master` can break the canonical tests with `AttributeError: 'NoneType' object has no attribute 'eq'` in `migen/fhdl/simplify.py`. The reference environment was validated with the LiteX ecosystem at `2026.8` (editable git checkouts) plus `migen==0.10.0`; there is no single LiteX version that is correct for every target, so pin a mutually compatible set: keep `litex`, `litedram`, `litex-boards`, `litepcie`, `liteeth`, `liteiclink`, and the `pythondata-*` packages from the same release wave (or record the commit of every editable checkout) instead of mixing dates.

For optional FPGA synthesis, make the vendor tools available on `PATH` or configure the environment as described in `env.sh`. Keep generated models and build products under `build/` (or set `LITENPU_BUILD_DIR`).

#### Troubleshooting the environment

| Symptom | Cause | Fix |
|---|---|---|
| `error: externally-managed-environment` | PEP 668 system Python | Create and activate a virtual environment as shown above. |
| Missing `pythondata_cpu_*` / libc data during a BIOS build | A `pythondata-*` package is absent, or its git submodule is empty | Install the package; for a git checkout run `git submodule update --init --recursive`. |
| `meson: command not found` / `ninja: command not found` | BIOS build tools missing | `python3 -m pip install meson ninja`. |
| `dtc: command not found` | Device-tree compiler missing | Install `device-tree-compiler`. |
| `riscv64-unknown-elf-gcc: command not found` | RISC-V toolchain missing | Install `gcc-riscv64-unknown-elf` (plus the Linux cross compiler for userspace). |
| UART not found / no console output | The host selected a UART the design does not expose | Use the UART exposed by your target/platform; pass `--uart-name` where supported and the matching host serial device. |

### 2. Build a LiteX target

Choose a target for your system from the [reference examples](targets/README.md), or integrate `add_litenpu()` into your own LiteX target. Set `TARGET` to the path of that target script. This command illustrates a target that exposes LiteNPU's tile geometry options:

```sh
python3 "${TARGET:?Set TARGET to your LiteX target script}" \
  --features CNN \
  --tile-m 16 --tile-n 16 --tile-k 16 \
  --simd-k 8 --lanes-n 8 \
  --build --output-dir build/soc --csr-csv build/soc/csr.csv
```

For elaboration only (RTL, `csr.csv`, and the CSR JSON `csr.json`/`soc.json` selected by the target or `--csr-json`, without a bitstream), use `--no-compile-gateware`. `--no-compile` is **not** a universal quick-elaboration flag; its meaning depends on the demo wrapper:

- Bare-metal `build.sh`: `--no-compile` expands to `--no-compile-gateware --no-compile-software`, so software/`boot.json` generation is skipped as well.
- RISC-V Linux and PCIe Linux `build.sh`: `--no-compile` is an alias for `--no-compile-gateware`.

See the per-wrapper flag tables in [bare-metal](demo/baremetal/README.md#buildsh-parameter-reference), [RISC-V Linux](demo/riscv_linux/README.md#buildsh-parameter-reference), and [PCIe Linux](demo/pcie_linux/README.md). Run `python3 "$TARGET" --help` for the target's memory, clock, host interface, UART, and programming options.

### 3. Compile an ONNX model

The source model should be a quantized ONNX graph supported by the frontend (commonly static QDQ/QAT INT8 or UINT8). Compile against the target build directory to inherit its tile and feature capabilities:

```sh
python3 compiler/cli.py \
  --model path/to/model_int8_qdq.onnx \
  --hw-dir build/soc \
  --output build/model.pkg.bin \
  --meta-json build/model.meta.json
```

The compiler prints package metadata, including the operators/layers and required hardware capabilities. To build the host demo and run the included MNIST fixture against the software backend (no FPGA required):

```sh
make -C demo/pcie_linux driver apps
python3 demo/pcie_linux/run_onnx.py --default-mnist --uri mock:// --verify-only
```

### 4. Run on an FPGA

Pass the target script to the wrapper for your deployment scenario. For example, with `TARGET` set to a compatible bare-metal target:

```sh
./demo/baremetal/build.sh \
  --target "${TARGET:?Set TARGET to your bare-metal target script}" \
  --features CNN
```

Program the FPGA with the method your target exposes, then use the generated `boot.json` with LiteX serial boot. Choose the UART that your target/platform actually exposes; pass its name through `--uart-name` where the target supports that option, and use the matching host serial device. Generic builders such as `deploy/bundle.py` accept the port and baud rate as placeholders (`--port <device>` / `--baud <rate>`). The [target guide](targets/README.md) and `python3 "$TARGET" --help` list the UART and programming options for each target. For Linux, follow the [RISC-V Linux](demo/riscv_linux/README.md) or [PCIe Linux](demo/pcie_linux/README.md) guide for the corresponding boot and inference commands. See the [target guide](targets/README.md) for platform dependencies and porting details.

## Hardware feature and model mapping

`--features` is a static hardware capability selection. Expressions can use preset names and `+`/`-` composition (for example, `CNN+LOWBIT` or `FULL-TRANSFORMER`). `CORE_BASE` is the base matrix datapath; atomic feature bits add independently gated functions.

| Flag / bit | Hardware added | Common graph operations accelerated | Model families commonly mapped |
|---|---|---|---|
| `CORE_BASE` / `0x00` | INT8 output-stationary GEMM/linear core, INT32 accumulation, requantization and activation epilogue | Dense/linear and GEMM-based operations; 1×1 convolution can lower to GEMM | Small MLPs and linear-only graphs such as DLinear; most practical CNNs need additional flags |
| `POINTWISE` / `0x01` | UINT8 and asymmetric zero-point support, 256-byte programmable LUT, elementwise engine, 2D copy/fill/resize/gather datapaths | Add/Mul, LUT activations (for example ReLU-family and SiLU/GELU approximations where the graph maps to LUT), Concat, Slice, Pad, nearest Resize, Gather | Residual/activation/MLP blocks; commonly paired with spatial or transformer features |
| `SPATIAL2D` / `0x02` | On-the-fly 2D sliding-window and line-buffer engine | Spatial and dilated Conv2D, depthwise Conv2D, MaxPool, AvgPool and GlobalAvgPool | LeNet-like pooled CNNs, MobileNetV1-style depthwise graphs; pair with `POINTWISE` for common residual/activation CNNs |
| `TRANSFORMER` / `0x04` | Tile transpose/BMM and row reduction engine | Dynamic activation BMM, 2D transpose, LayerNorm, RMSNorm, row Softmax | Transformer primitives; practical sequence models normally use `SEQ_TF`, and vision-attention models normally use `VIT` |
| `LOWBIT` / `0x08` | Online packed-weight unpacker and group-wise scaling | W4A8 GEMM/Conv with INT4 or UINT4 weights, per-channel or supported group quantization | W4A8 MLP/CNN/Transformer blocks; combine with the other flags required by each model |

Representative trained/exported or benchmarked model families and their minimum feature sets are shown below. “Hardware accelerated” means the operators accepted by the compiler for the stated feature configuration; it does not imply every layer in every export runs in the tile. Exact graph patterns, static shapes, quantization, and any CPU fallback must be checked for the ONNX file being deployed.

| Example model/workload | Minimum feature set | Hardware-accelerated work in the mapped graph |
|---|---|---|
| DLinear / linear MLP | `CORE_BASE` (`0x00`) | Dense/GEMM layers and requantization. |
| LeNet / MNIST CNN | `SPATIAL2D` (`0x02`) or `CNN` (`0x03`) | Spatial convolution, pooling, and dense layers; `CNN` additionally covers pointwise glue/activation operations. |
| ResNet-18/34/50 | `CNN` (`0x03`) | Convolution, residual Add, pooling/GAP, and mapped LUT activations. |
| MobileNetV1 | `SPATIAL2D` (`0x02`) | Depthwise convolution, pooling and dense layers. |
| MobileNetV2/V3 | `CNN` (`0x03`) | Depthwise/pointwise convolution, residual/SE elementwise operations, and mapped activations. |
| YOLOv5/YOLOv8 supported exports | `CNN` (`0x03`) | Convolution, pooling, Concat/Slice/nearest-resize and mapped activation/head operations. |
| BERT / GPT-2 supported static exports | `SEQ_TF` (`0x05`) | Linear/BMM, transpose, LayerNorm, row Softmax, and pointwise activations. |
| ViT-Tiny / DETR-R50 supported exports | `VIT` (`0x07`) | Convolutional stem/patch operations and transformer attention/norm operations. |
| W4A8 BERT/LLaMA block or W4A8 CNN | `SEQ_TF+LOWBIT` (`0x0D`) or `CNN+LOWBIT` (`0x0B`) | Same respective graph operations with packed INT4/UINT4 weights on eligible layers. |

The model examples are compatibility guides, not a claim that every checkpoint or export in that family is fully hardware-executed. For instance, bilinear resize, dynamic shapes, unsupported normalizations, some multi-output graphs, and out-of-range row/window sizes can require graph changes or CPU work. Check each graph against the supported ONNX operator extractors under `compiler/onnx_frontend/`, then inspect the compiler's per-layer hardware flags and runtime fallback counts.

### Resource and throughput example: XC7K70T

These full-SoC measurements use an XC7K70T reference build at 100 MHz with a 16×16×16 tile, `SIMD_K=8`, `LANES_N=8`, and external DDR. Counts include the CPU, memory controller/PHY, and other SoC logic. Percentages are relative to the example device's 41,000 LUTs and 240 DSP48E1s; area and achievable clock depend on the selected platform, tile configuration, and toolchain.

| Preset (`--features`) | Mask | Typical models with hardware-accelerated supported layers | Slice LUTs (util.) | DSP48E1 (util.) | FFs | BRAM36 / BRAM18 | Peak array rate at 100 MHz | Array peak / SoC area (GOPS/k LUT, GOPS/DSP) |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `CORE_BASE` | `0x00` | Linear / MLP workloads; layers outside the core-base mapping use runtime fallback | 13,325 (32.5%) | 116 (48.3%) | 7,143 | 11 / 8 | 12.8 GOPS INT8 | 0.961, 0.110 |
| `CNN` (default) | `0x03` | ResNet, MobileNet, YOLO and supported U-Net variants | 22,901 (55.9%) | 157 (65.4%) | 10,650 | 11 / 8 | 12.8 GOPS INT8 | 0.559, 0.082 |
| `SEQ_TF` | `0x05` | BERT, GPT-2, and supported Transformer/LLM blocks | 25,577 (62.4%) | 171 (71.3%) | 11,140 | 15 / 9 | 12.8 GOPS INT8 | 0.500, 0.075 |
| `VIT` | `0x07` | ViT, DETR and hybrid CNN/attention graphs whose exported operators map | 29,250 (71.3%) | 189 (78.8%) | 12,801 | 15 / 9 | 12.8 GOPS INT8 | 0.438, 0.068 |
| `CNN+LOWBIT` | `0x0B` | CNN/MLP layers with supported W4A8 weights plus CNN operators | 29,498 (72.0%) | 195 (81.3%) | 13,002 | 11 / 8 | up to 25.6 GOPS W4A8 | 0.868, 0.131 |
| `FULL` | `0x0F` | Combination of supported CNN, Transformer, and W4A8 layers | 35,054 (85.5%) | 227 (94.6%) | 14,598 | 15 / 9 | up to 25.6 GOPS W4A8 | 0.730, 0.113 |

The final column is a first-order area ratio: theoretical array peak divided by the **whole-SoC** Slice-LUT and DSP counts, normalized per 1,000 LUTs. It is not a measured application efficiency and does not account for tile utilization, timing, memory, control, or model mix.

### Tile, LUT, and DSP efficiency

Tile efficiency is the fraction of padded MAC slots that perform useful model work. For a single GEMM layer, an approximate edge-tile utilization is:

```text
useful MACs / padded MAC slots
= (M × N × K) / (ceil(M/TM)×TM × ceil(N/TN)×TN × ceil(K/TK)×TK)
```

For example, one `13×10×11` GEMM on a `16×16×16` tile has `34.9%` useful MAC slots before accounting for memory, dispatch, or any additional sub-tile effects. Larger batches and matrix dimensions aligned to the tile generally improve this ratio. The compiler summary and hardware runner distinguish logical and padded operation counts.

For the reference `SIMD_K=8`, `LANES_N=8` array at 100 MHz, the INT8 peak is 12.8 GOPS. A measured hardware example reports 10.93–11.68 GOPS on W8A8 workloads (85–91% of that peak), and 13.71–14.43 GOPS on W4A8 workloads (54–56% of the 25.6 GOPS array peak). W4A8 exceeds the W8A8 absolute throughput while reducing weight storage/traffic. These are workload measurements on the reference implementation, not whole-model predictions for another platform.

The example builds had positive timing slack at the 100 MHz constraint. The `FULL` preset used 227 of 240 DSP48E1s on this device. Synthesize and time your target to check available resources and clock headroom.

Representative end-to-end measurements from the reference implementation at 100 MHz show the effect of selecting hardware blocks that match a workload. These are explicitly example-board results:

| Workload | `CORE_BASE` | Mapped feature set | Measured E2E | Speedup |
|---|---:|---|---:|---:|
| ResNet backbone | 30.46 ms | `CNN` | 5.56 ms | 5.47× |
| MobileNetV3-SE | 32.21 ms | `CNN` | 4.20 ms | 7.67× |
| YOLOv8 SPPF head | 13.03 ms | `CNN+LOWBIT` | 4.54 ms | 2.87× |
| 2-layer BERT (`S=37`) | 153.12 ms | `SEQ_TF` | 11.40 ms | 13.44× |
| 2-layer LLaMA (`UINT8`) | 135.02 ms | `SEQ_TF` | 11.93 ms | 11.32× |
| ViT-Tiny (`S=50`) | 98.89 ms | `VIT` | 10.79 ms | 9.16× |

These E2E figures use the reference benchmark workloads and baseline configuration; they are examples, not a prediction for a different ONNX export, board, clock, memory, or driver.

For the reference array (`SIMD_K=8`, `LANES_N=8`), INT8 performs 64 MACs/cycle, or 128 integer operations/cycle when multiply and add count as two operations: **12.8 GOPS at 100 MHz**. The LOWBIT W4A8 path can process 128 MACs/cycle, giving a theoretical **25.6 GOPS at 100 MHz** and half-size weight storage versus 8-bit weights. These are compute-array peaks, not end-to-end network throughput. DMA bandwidth, tile padding, dispatch, and CPU work reduce application rates. One separately timed `FULL` implementation on the reference XC7K70T example closed at 133.33 MHz with 206 DSP48E1 and 34.13 GOPS W4A8 peak; this is a reference result, not a requirement or prediction for other boards.

### Choosing a preset

- Choose **`CORE_BASE`** for the smallest feature set when linear/GEMM layers dominate.
- Choose **`CNN`** for common convolutional models with spatial layers, pointwise operations, residuals, and LUT activations.
- Choose **`SEQ_TF`** for sequence attention with matrix multiplication, normalization, softmax, and pointwise activations.
- Choose **`VIT`** for convolution plus attention in one image model.
- Add **`LOWBIT`** when the package uses packed INT4/UINT4 weights. `FULL` includes all four feature bits.

The compiler records the features actually required by the package, and the runtime checks them against hardware capabilities. The default fallback policy may execute unsupported layers in software; use the strict/disabled fallback policy when the application requires hardware-only execution. Confirm each exact graph against the operator extractors under `compiler/onnx_frontend/`, then inspect per-layer hardware flags and runtime fallback counts.

## SoC integration API

The LiteX integration API is `litenpu.soc.add_litenpu(soc, ...)`, exported from `litenpu.soc`. It attaches a `LiteNPUCore` and returns it. In `mode="auto"`, an explicit AXI master selects AXI, otherwise a SoC with LiteDRAM selects NativePort, and a SoC without SDRAM uses Wishbone.

```python
from litenpu.common import HWFeature
from litenpu.soc import add_litenpu

# Inside a LiteX SoCCore.__init__ after SoCCore initialization and SDRAM setup:
self.litenpu = add_litenpu(
    self,
    name="litenpu",
    mode="auto",                 # auto, native, wishbone, or axi
    features=HWFeature.CNN,
    tile_m=16, tile_n=16, tile_k=16,
    simd_k=8, lanes_n=8,
    fifo_depth=32,
    onchip_arena_kb=64,
    with_irq=False,
)
```

| Parameter | Purpose |
|---|---|
| `name` | LiteX module/CSR name; also prefixes exported constants. |
| `mode` | DMA integration: `auto`, `native` (LiteDRAM crossbar), `wishbone`, or `axi`. |
| `tile_m`, `tile_n`, `tile_k` | Output tile and reduction tile dimensions. `tile_n` must align with `lanes_n`; `tile_k` with `simd_k`; bus constraints also apply. |
| `simd_k`, `lanes_n` | INT8 reduction parallelism and output-channel PE lanes. Their product sets MACs/cycle. |
| `features` | `HWFeature`, bitmask, preset, or expression such as `CNN+LOWBIT`. |
| `fifo_depth` | DMA stream buffering depth. |
| `onchip_arena_kb` | Optional synchronous block-RAM activation scratchpad size; zero disables it. |
| `clock_domain`, `npu_clk_freq` | Engine clock domain and exported frequency. NativePort mode can bridge an asynchronous engine clock. |
| `with_irq` | Attach the completion interrupt to the SoC IRQ controller when available. |
| `m_axi`, `dma_bus_width`, `axi_id_width` | AXI mode master interface and bus parameters. |
| `vram_bytes`, `mem_is_device_local`, `dma_phys_offset`, `phys_addr_width` | Explicit memory capacity/address interpretation for device-local or nonstandard memory maps. |
| `w4_dsp_lanes`, `small_ram_style` | Low-bit multiplier implementation and inferred small-RAM style. |
| `norm_max_row_bytes`, `resize_max_pixel_bytes` | Capacity limits for transformer row operations and nearest-resize buffering. |

The helper requires 32-bit atomic CSRs. It publishes tile geometry, feature mask, dtype mask, DMA width, scratchpad capacity, clock, and memory-address metadata as LiteX constants that appear in `csr.csv`/manifests. The compiler and runtime use these artifacts rather than importing a target module.

## Linux C runtime API

The public C11 API is in [`driver/include/litenpu.h`](driver/include/litenpu.h); the driver build creates `liblitenpu.so` and `liblitenpu.a`. The common lifecycle is: open a device URI, load a package, create a session, bind input/output tensor views, run, then destroy the objects.

```c
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "litenpu.h"

int run_model(const char *device_uri, const char *package_path)
{
    litenpu_device_t *dev = NULL;
    litenpu_model_t *model = NULL;
    litenpu_session_t *session = NULL;
    litenpu_device_cfg_t device_cfg;
    litenpu_model_cfg_t model_cfg;
    litenpu_session_cfg_t session_cfg;
    litenpu_model_info_t model_info;
    litenpu_io_info_t input_info, output_info;
    litenpu_tensor_view_t input, output;
    litenpu_run_stats_t stats;
    int rc;
    void *input_data = NULL, *output_data = NULL;

    rc = litenpu_linux_init();
    if (rc != LITENPU_OK) goto done;
    litenpu_device_cfg_init_default(&device_cfg);
    rc = litenpu_open_uri(device_uri, &device_cfg, &dev);
    if (rc != LITENPU_OK) goto done;

    litenpu_model_cfg_init_default(&model_cfg);
    model_cfg.fallback_policy = LITENPU_FALLBACK_AUTO_CPU;
    rc = litenpu_model_load_file(dev, package_path, &model_cfg, &model);
    if (rc != LITENPU_OK) goto done;
    rc = litenpu_model_get_info(model, &model_info);
    if (rc != LITENPU_OK) goto done;
    if (model_info.num_inputs != 1 || model_info.num_outputs != 1) {
        rc = LITENPU_ERR_INVALID_ARG;
        goto done;
    }
    rc = litenpu_model_get_input_info(model, 0, &input_info);
    if (rc != LITENPU_OK) goto done;
    rc = litenpu_model_get_output_info(model, 0, &output_info);
    if (rc != LITENPU_OK) goto done;

    input_data = calloc(1, input_info.byte_size);
    output_data = calloc(1, output_info.byte_size);
    if (input_data == NULL || output_data == NULL) { rc = LITENPU_ERR_NO_MEM; goto done; }

    litenpu_tensor_view_init(&input);
    input.data = input_data;
    input.dtype = input_info.dtype;
    input.layout = LITENPU_IO_LAYOUT_RAW; /* supply quantized bytes in package-native layout */
    input.ndim = input_info.ndim;
    input.scale = input_info.scale;
    input.zero_point = input_info.zp;
    for (uint32_t d = 0; d < input.ndim && d < 4; ++d) input.shape[d] = input_info.shape[d];

    litenpu_tensor_view_init(&output);
    output.data = output_data;
    output.dtype = output_info.dtype;
    output.layout = LITENPU_IO_LAYOUT_RAW;
    output.ndim = output_info.ndim;
    output.scale = output_info.scale;
    output.zero_point = output_info.zp;
    for (uint32_t d = 0; d < output.ndim && d < 4; ++d) output.shape[d] = output_info.shape[d];

    litenpu_session_cfg_init_default(&session_cfg);
    rc = litenpu_session_create(model, &session_cfg, &session);
    if (rc != LITENPU_OK) goto done;
    rc = litenpu_session_run(session, &input, 1, &output, 1, &stats);
    if (rc == LITENPU_OK)
        printf("elapsed=%llu us, hardware=%llu cycles, fallback layers=%u\n",
               (unsigned long long)stats.elapsed_us,
               (unsigned long long)stats.hw_cycles,
               stats.cpu_fallback_layers);

done:
    if (session) litenpu_session_destroy(session);
    if (model) litenpu_model_destroy(model);
    if (dev) litenpu_close(dev);
    free(input_data);
    free(output_data);
    return rc;
}
```

Replace the zero-filled input with data in the input dtype/layout described by the package. Framework integrations can use `LITENPU_IO_LAYOUT_LOGICAL` for automatic supported quantization/layout conversion. For high-throughput Linux use, allocate device buffer objects with `litenpu_bo_alloc()` and synchronize them with `litenpu_bo_sync()` as needed. The API also includes async run/poll/wait and batched session execution. Useful device URIs include `npu://` (kernel device), `uio://`, `pcie://` (debug path), and `mock://` (software backend); `baremetal://` is used by the bare-metal HAL.

## Repository guide

| Directory | Contents |
|---|---|
| `compiler/` | ONNX frontend, graph IR, feature-aware lowering, package writer, emulator, and compiler CLI. |
| [`core/`](core/README.md) | Migen/LiteX tile datapath, optional compute engines, command ring, and CSR definitions. |
| `frontend/` | Strided TensorDMA interfaces and bus adapters. |
| [`soc/`](soc/README.md) | LiteX integration helper, accelerator wrapper, and PCIe memory/interrupt bridges. |
| [`targets/`](targets/README.md) | Example LiteX SoC scripts, AXI export, and porting guide. |
| `software/` | Portable C runtime and scheduler sources, HALs, and PCIe boot ROM. |
| [`driver/`](driver/README.md) | Public C library, Linux backends, kernel driver, diagnostics, and driver build files. |
| `adapters/` | ONNX Runtime custom-op/partitioning and ExecuTorch AOT/runtime integrations. |
| `demo/` | End-to-end bare-metal, RISC-V Linux, PCIe Linux, and AXI integration examples. |
| `deploy/` | Hardware artifact collection, model bundling, UART transport, and PCIe reload helper. |
| `bench/` | Model/workload fixtures, cross-backend runners, hardware tests, and profiler. |
| `test/` | Unit/regression tests, multi-tier verification harness, and scheduler firmware source. |
| `docs/` | User-facing guides: FPGA/software APIs, deployment workflow, feature/operator matrices, performance estimation, and verification strategy. Optional local notes under `doc/` are gitignored and are not part of a checkout. |

## Validation and performance evaluation

Use the verification paths that match the stage of development: Python compiler/emulator checks, native C runtime/mock backend, Migen simulation, Vivado `xsim`, then a board run. This helps separate model/compiler mismatches from RTL, memory, and board integration problems. The repository's tiered harness is `test/verify_harness.py`; hardware performance runs use `bench/run_hw_test.py` and `bench/analyze_bottlenecks.py`.

For each model, evaluate at least:

1. **Correctness:** Compare package/emulator/runtime/hardware outputs against the reference and check fallback counts. A pass with CPU fallback is not proof that every layer was accelerated.
2. **Tile utilization:** Compare useful `M×N×K` work with tile-padded dimensions. Small or irregular layers can leave SIMD lanes idle.
3. **Memory behavior:** Measure DMA stalls, scratchpad hits/spills, activation layout, row strides, and DDR/native-port bandwidth.
4. **System overhead:** Include package load, cache maintenance, CPU operator fallbacks, command dispatch, framework boundaries, and I/O. Report both tile-engine and end-to-end latency.
5. **Area and timing:** Synthesize the exact target and feature set. Record LUT, FF, BRAM, DSP, achieved frequency, and timing slack; shared-resource interactions mean optional-engine costs are not always additive.

The tables above give full-SoC resource comparisons, array roofline efficiency, tile-padding utilization, and representative model latency. The approximate `CORE_BASE` to feature-preset LUT/DSP deltas are +9,576/+41 (`CNN`), +12,252/+55 (`SEQ_TF`), +15,925/+73 (`VIT`), +16,173/+79 (`CNN+LOWBIT`), and +21,729/+111 (`FULL`); these are configuration-specific differences, not reusable block costs. Treat GOPS as a measurement with a declared convention (one MAC = two operations) and always include workload shape and whether the figure is padded, logical, tile-only, or end-to-end.

## Project conventions and contributions

LiteNPU follows the LiteX platform/target split: board wiring and clocks live in target/platform code, reusable hardware in `core/`/`soc/`, and runtime/model tooling consumes build metadata. New target work should avoid board-specific imports in the compiler, driver, runtime, bundler, and benchmark layers. Keep generated model files, bitstreams, compiler outputs, and tool logs under `build/`.

The source package is versioned separately from its hardware and model formats. At this source snapshot, `setup.py` declares package version `0.2.0`, `common.py` defines hardware ABI v3, and the package header uses package ABI v4. Preserve compatibility or document migrations when changing these independently versioned interfaces.

Before contributing, check the operator mapping and limitations, keep package/CSR ABI changes synchronized across Python, C, and RTL, and add verification at the layer affected by the change. The canonical Python suite is run with `python3 -m unittest discover -s test -v`; see [`test/README.md`](test/README.md) for the tiered harness. Hardware changes should include synthesis/timing and, when available, board results. Issues and pull requests should include the target, feature mask, tile geometry, toolchain, build artifacts or logs needed to reproduce, and whether fallback was enabled. LiteX documentation and project links are available from the [LiteX project](https://github.com/enjoy-digital/litex); target ports should also check the selected board's LiteX-Boards platform implementation.

## Related projects

- [LiteX](https://github.com/enjoy-digital/litex) provides the SoC builder and interconnect; [LiteX-Boards](https://github.com/litex-hub/litex-boards) provides board platforms and targets.
- [FINN](https://github.com/Xilinx/finn) is another open FPGA inference project with a network-customized dataflow approach. LiteNPU instead emphasizes a reusable configurable tile and runtime model packages.
- [ONNX Runtime](https://github.com/microsoft/onnxruntime) and [ExecuTorch](https://github.com/pytorch/executorch) provide framework-level runtime/partitioning integration points.

## License

LiteNPU is distributed under the BSD 2-Clause license. See [`LICENSE`](LICENSE).
