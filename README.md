# LiteNPU

**LiteNPU is a configurable, quantized neural-network accelerator and deployment stack for LiteX FPGA systems.** It combines an ONNX model compiler, a reusable Migen/LiteX tile engine, a C inference runtime, and reference integrations for bare-metal, Linux, PCIe, and Zynq-class systems.

The hardware is built once for a selected tile geometry and feature set. Changing model topology, parameters, or weights normally means compiling a new `litenpu_pkg.bin` package; it does not require synthesizing a model-specific accelerator. The fixed hardware executes a model schedule loaded at runtime, and can fall back to CPU implementations for supported graph operations that are not accelerated by the selected bitstream.

## Why LiteNPU

- **Portable LiteX integration.** `add_litenpu(soc, ...)` attaches the engine to a LiteX SoC. It can use LiteDRAM NativePort, Wishbone, or an AXI master interface, so a board port generally consists of a target and its memory/interrupt wiring.
- **Model and bitstream separation.** The compiler emits a checked package with a schedule and packed weights. Hardware capabilities are recorded in SoC build artifacts and checked when the package is loaded.
- **Configurable area and operator coverage.** `--features` selects optional pointwise, spatial, transformer, and low-bit blocks. Tile dimensions, SIMD width, output lanes, scratchpad size, and clocks are also configurable.
- **Framework entry points.** The compiler consumes quantized ONNX graphs. The Linux C API can be used directly, and adapters are provided for ONNX Runtime and ExecuTorch to delegate supported graph regions while leaving other regions to the framework's CPU path.
- **Multiple deployment styles.** Examples cover a bare-metal VexRiscv SoC, a RISC-V Linux SoC, a PCIe-attached accelerator, and a Zynq AXI IP export. A mock backend supports host-side software development without an FPGA.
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
| Bare-metal FPGA SoC | [`demo/baremetal`](demo/baremetal/README.md), [`targets/xc7k70t_litenpu_baremetal.py`](targets/xc7k70t_litenpu_baremetal.py) | Small, deterministic embedded inference; VexRiscv runtime; external Wishbone masters can feed batches through the demo bridge. | Reference build and demo are present. |
| RISC-V Linux on FPGA | [`demo/riscv_linux`](demo/riscv_linux/README.md), [`targets/xc7k70t_litenpu_riscv_linux.py`](targets/xc7k70t_litenpu_riscv_linux.py) | Self-contained Linux userspace, C library, UIO or platform driver, model sessions, and framework adapters. | Linux image and demo build flows are present. |
| Linux host over PCIe | [`demo/pcie_linux`](demo/pcie_linux/README.md), [`targets/xc7k70t_litenpu_pcie.py`](targets/xc7k70t_litenpu_pcie.py) | Host-controlled FPGA card, kernel driver, DMA buffer objects, multi-session inference, ONNX Runtime and ExecuTorch integrations. | Reference XC7K70T target and host stack are present; board/host PCIe setup is platform dependent. |
| Zynq PS/PL | [`demo/zynq_linux/build.sh`](demo/zynq_linux/build.sh), [`targets/zynq_litenpu_axi.py`](targets/zynq_litenpu_axi.py) | Export a standalone AXI4 accelerator IP for integration with Zynq PS DDR or PL-local DDR. | Generic IP exporter is present; Vivado block design, device tree, and board validation depend on the chosen Zynq board. |
| Host development | `driver/backends/backend_mock.c`, `bench/` | Compile packages, exercise the runtime API, and compare outputs without programming hardware. | Mock backend and software verification tools are present. |

All platform walkthroughs and feature-specific demo options are collected in [`demo/README.md`](demo/README.md).

## Getting started

### 1. Prepare the environment

LiteNPU is a Python package in a flat repository layout (`import litenpu`). The compiler needs Python 3.10+, LiteX/Migen, NumPy, ONNX, and ONNX Runtime. FPGA builds additionally need the selected vendor toolchain and the relevant LiteX board/platform dependencies. The three XC7K70T targets in this repository import the companion `boards.platforms.xc7k70t_hyvision_pcie_opt01` platform, which is maintained in the parent workspace and is not included here; provide that platform or adapt the targets to a board available in your LiteX installation. BIOS builds also need RISC-V GCC. Linux driver builds need a C toolchain and, for the kernel module, matching Linux kernel headers.

```sh
git clone https://github.com/tongchen126/LiteNPU.git
cd LiteNPU
source env.sh
python3 -m pip install -e .
```

For optional FPGA synthesis, make the vendor tools available on `PATH` or configure the environment as described in `env.sh`. Keep generated models and build products under `build/` (or set `LITENPU_BUILD_DIR`).

### 2. Build a LiteX target

Choose the target that matches the system you are building. This example elaborates/builds the bare-metal XC7K70T SoC with the default CNN feature preset and a 16×16×16 tile:

```sh
python3 targets/xc7k70t_litenpu_baremetal.py \
  --features CNN \
  --tile-m 16 --tile-n 16 --tile-k 16 \
  --simd-k 8 --lanes-n 8 \
  --build --output-dir build/soc_xc7k70t
```

For a quick elaboration without running the vendor synthesis flow, use LiteX's `--no-compile` option as supported by the target. Board-specific clock, DDR, UART, PCIe, and programmer settings belong to the selected target script. Inspect `python3 targets/<target>.py --help` for the exact options.

### 3. Compile an ONNX model

The source model should be a quantized ONNX graph supported by the frontend (commonly static QDQ/QAT INT8 or UINT8). Compile against the target build directory to inherit its tile and feature capabilities:

```sh
python3 compiler/cli.py \
  --model path/to/model_int8_qdq.onnx \
  --hw-dir build/soc_xc7k70t \
  --output build/model.pkg.bin \
  --meta-json build/model.meta.json
```

The compiler prints package metadata, including the operators/layers and required hardware capabilities. To build the host demo and run the included MNIST fixture against the software backend (no FPGA required):

```sh
make -C demo/pcie_linux driver apps
python3 demo/pcie_linux/run_onnx.py --default-mnist --uri mock:// --verify-only
```

### 4. Run on an FPGA

For the Linux PCIe reference flow, build the target and userspace stack, load the bitstream into volatile FPGA SRAM, bind the kernel module, then run the example model. Exact PCIe device and kernel-module steps are in the [PCIe demo guide](demo/pcie_linux/README.md).

```sh
./demo/pcie_linux/build.sh \
  --target targets/xc7k70t_litenpu_pcie.py \
  --features CNN

# Reload the bitstream into volatile SRAM, selecting the endpoint BDF shown by lspci:
PCI_BDF="0000:01:00.0" # replace with the LiteNPU endpoint from lspci
sudo bash deploy/pcie_reload.sh \
  --bitstream build/demo_pcie_linux/fpga.bit \
  --bdf "${PCI_BDF}"
sudo insmod build/demo_pcie_linux/litenpu_npu.ko
python3 demo/pcie_linux/run_onnx.py --default-mnist --uri npu://0
```

For a bare-metal workflow (no Linux host driver), build with the demo script and load using LiteX serial boot:

```sh
./demo/baremetal/build.sh \
  --target targets/xc7k70t_litenpu_baremetal.py \
  --features CNN

openFPGALoader -c digilent_hs2 build/demo_baremetal/fpga.bit
litex_term /dev/ttyUSB0 --speed 115200 --serial-boot \
  --images build/demo_baremetal/boot.json
```

The build script's actual output directory and required board arguments can be changed with `--output-dir` and target options. See [`demo/baremetal/README.md`](demo/baremetal/README.md) before adapting its UART and memory assumptions.

### Selecting or adding a target

Use `--target <path/to/target.py>` with deployment/demo build scripts, or directly invoke the selected target. The repository targets are:

| Target file | System form | Key options |
|---|---|---|
| `targets/xc7k70t_litenpu_baremetal.py` | XC7K70T, bare-metal VexRiscv, DDR2 NativePort | `--ddram-width`, `--features`, tile geometry, `--num-cores`, `--npu-clk-freq` |
| `targets/xc7k70t_litenpu_riscv_linux.py` | XC7K70T, VexRiscv-SMP/Linux, DDR2 NativePort | Same accelerator settings plus Linux CPU/interrupt configuration |
| `targets/xc7k70t_litenpu_pcie.py` | XC7K70T, PCIe Gen2 host endpoint and DDR2 | `--nlanes`, `--features`, `--num-cores`, `--npu-clk-freq` |
| `targets/zynq_litenpu_axi.py` | Generic Zynq/ZynqMP AXI4 IP export | `--dma-bus-width`, `--mem-is-device-local`, `--features`, tile geometry |

To port to another LiteX SoC, call `add_litenpu()` from its target, connect the suitable memory/DMA path, and build into an output directory. The compiler, package format, runtime, and bundler consume the generated build metadata; they do not need to import the board target.

## Hardware feature and model mapping

`--features` is a static hardware capability selection. Expressions can use preset names and `+`/`-` composition (for example, `CNN+LOWBIT` or `FULL-TRANSFORMER`). `CORE_BASE` is the base matrix datapath; atomic feature bits add independently gated functions.

| Flag / bit | Hardware added | Common graph operations accelerated | Model families commonly mapped |
|---|---|---|---|
| `CORE_BASE` / `0x00` | INT8 output-stationary GEMM/linear core, INT32 accumulation, requantization and activation epilogue | Dense/linear and GEMM-based operations; 1×1 convolution can lower to GEMM | Small MLPs and linear-only graphs such as DLinear; most practical CNNs need additional flags |
| `POINTWISE` / `0x01` | UINT8 and asymmetric zero-point support, 256-byte programmable LUT, elementwise engine, 2D copy/fill/resize/gather datapaths | Add/Mul, LUT activations (for example ReLU-family and SiLU/GELU approximations where the graph maps to LUT), Concat, Slice, Pad, nearest Resize, Gather | Residual/activation/MLP blocks; commonly paired with spatial or transformer features |
| `SPATIAL2D` / `0x02` | On-the-fly 2D sliding-window and line-buffer engine | Spatial and dilated Conv2D, depthwise Conv2D, MaxPool, AvgPool and GlobalAvgPool | LeNet-like pooled CNNs, MobileNetV1-style depthwise graphs; pair with `POINTWISE` for common residual/activation CNNs |
| `TRANSFORMER` / `0x04` | Tile transpose/BMM and row reduction engine | Dynamic activation BMM, 2D transpose, LayerNorm, RMSNorm, row Softmax | Transformer primitives; practical sequence models normally use `SEQ_TF`, and vision-attention models normally use `VIT` |
| `LOWBIT` / `0x08` | Online packed-weight unpacker and group-wise scaling | W4A8 GEMM/Conv with INT4 or UINT4 weights, per-channel or supported group quantization | W4A8 MLP/CNN/Transformer blocks; combine with the other flags required by each model |

The rows below are commonly used presets. Resource counts are from a **full LiteX XC7K70T-FBG676 SoC build at 100 MHz** with DDR2 and the reference tile/PE configuration. Counts include the SoC, memory controller/PHY, CPU, and enabled logic; they are not portable per-feature costs and will change with tool version, target, clocks, scratchpad, and tile geometry. Percentages use that XC7K70T device's 41,000 Slice LUT and 240 DSP48E1 budgets.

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

For the XC7K70T `SIMD_K=8`, `LANES_N=8` array at 100 MHz, the INT8 peak is 12.8 GOPS. The project reports 10.93–11.68 GOPS on W8A8 hardware workloads (85–91% of that peak), and 13.71–14.43 GOPS on W4A8 workloads (54–56% of the 25.6 GOPS array peak). W4A8 exceeds the W8A8 absolute throughput while reducing weight storage/traffic. These are measured hardware workload rates, not whole-model throughput; each range depends on matrix shape and memory behavior.

For physical-area context, the full-SoC synthesis counts correspond to the following share of the XC7K70T's 41,000 Slice LUT and 240 DSP48E1 budgets:

| Feature set | Full SoC Slice LUTs (% device) | DSP48E1 (% device) |
|---|---:|---:|
| `CORE_BASE` | 13,325 (32.5%) | 116 (48.3%) |
| `CNN` | 22,901 (55.9%) | 157 (65.4%) |
| `SEQ_TF` | 25,577 (62.4%) | 171 (71.3%) |
| `VIT` | 29,250 (71.3%) | 189 (78.8%) |
| `CNN+LOWBIT` | 29,498 (72.0%) | 195 (81.3%) |
| `FULL` | 35,054 (85.5%) | 227 (94.6%) |

The same build set used the FF and BRAM counts shown above, with positive timing slack at the 100 MHz constraint. The `FULL` case used 227 of 240 DSP48E1s, leaving little DSP headroom. These numbers represent the reference full-SoC builds; synthesize and time the exact target to determine fit.

Representative end-to-end measurements on the XC7K70T at 100 MHz show the effect of selecting hardware blocks that match a workload:

| Workload | `CORE_BASE` | Mapped feature set | Measured E2E | Speedup |
|---|---:|---|---:|---:|
| ResNet backbone | 30.46 ms | `CNN` | 5.56 ms | 5.47× |
| MobileNetV3-SE | 32.21 ms | `CNN` | 4.20 ms | 7.67× |
| YOLOv8 SPPF head | 13.03 ms | `CNN+LOWBIT` | 4.54 ms | 2.87× |
| 2-layer BERT (`S=37`) | 153.12 ms | `SEQ_TF` | 11.40 ms | 13.44× |
| 2-layer LLaMA (`UINT8`) | 135.02 ms | `SEQ_TF` | 11.93 ms | 11.32× |
| ViT-Tiny (`S=50`) | 98.89 ms | `VIT` | 10.79 ms | 9.16× |

These E2E figures use the reference benchmark workloads and baseline configuration; they are examples, not a prediction for a different ONNX export, board, clock, memory, or driver.

For the reference array (`SIMD_K=8`, `LANES_N=8`), INT8 performs 64 MACs/cycle, or 128 integer operations/cycle when multiply and add count as two operations: **12.8 GOPS at 100 MHz**. The LOWBIT W4A8 path can process 128 MACs/cycle, giving a theoretical **25.6 GOPS at 100 MHz** and half-size weight storage versus 8-bit weights. These are compute-array peaks, not end-to-end network throughput. DMA bandwidth, tile padding, dispatch, and CPU work reduce application rates. On XC7K70T, a separate `FULL` 133.33 MHz implementation was reported with 206 DSP48E1 and 34.13 GOPS W4A8 array peak; reproduce results for your exact build before using them as a design budget.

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
| `core/` | Migen/LiteX tile datapath, optional compute engines, command ring, and CSR definitions. |
| `frontend/` | Strided TensorDMA interfaces and bus adapters. |
| `soc/` | LiteX integration helper, accelerator wrapper, and PCIe memory/interrupt bridges. |
| `targets/` | Board/system-specific LiteX SoC scripts; outputs form the build contract for other tools. |
| `software/` | Portable C runtime and scheduler sources, HALs, and PCIe boot ROM. |
| `driver/` | Public C library, Linux backends, kernel driver, diagnostics, and driver build files. |
| `adapters/` | ONNX Runtime custom-op/partitioning and ExecuTorch AOT/runtime integrations. |
| `demo/` | End-to-end bare-metal, RISC-V Linux, PCIe Linux, and Zynq-oriented examples. |
| `deploy/` | Hardware artifact collection, model bundling, UART transport, and PCIe reload helper. |
| `bench/` | Model/workload fixtures, cross-backend runners, hardware tests, and profiler. |
| `test/` | Unit/regression tests, multi-tier verification harness, and scheduler firmware source. |
| `doc/` | Optional local design notes/reports; this directory is gitignored and its contents are not included in a repository checkout. Public usage and API documentation lives in this README and the subsystem guides. |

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
