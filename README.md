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

LiteNPU is an integer dataflow engine. The compiler targets statically quantized ONNX graphs, including INT8/UINT8 QDQ and QLinear forms and W4A8 INT4/UINT4 weight patterns such as supported `MatMulNBits` models. The tile compute path targets INT8/UINT8 activations and INT8 or packed INT4/UINT4 weights, not general FP32/FP16 execution. Actual model compatibility depends on quantization, static shape and the operators present in the exported graph. Consult the [feature matrix](docs/feature_compatibility_matrix.md) and test the exact ONNX file you intend to deploy.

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

| Scenario | Reference | When you need it | What the demo implements |
|---|---|---|---|
| Bare-metal FPGA SoC | [`demo/baremetal`](demo/baremetal/README.md) | Other FPGA peripherals need to feed the NPU directly: a custom Wishbone master streams batches in, with no host software in the data path. | `FPGAImageBatchFeeder` is a reference design for the external peripheral — it stands in for a camera/ISP/DMA master, streaming frame batches into shared DDR, ringing the CSR doorbell and reading results back with an RTL rolling checksum. `NPUBatchBridgeCSR` is the matching doorbell, buffer-address and status CSR slave (`npu_bridge`). Bare-metal firmware runs a 0-ULP POST across all cores, then services the doorbell continuously with D-cache sync. |
| RISC-V Linux on FPGA | [`demo/riscv_linux`](demo/riscv_linux/README.md) | The FPGA's RISC-V soft core runs Linux and needs to call the NPU: the kernel driver or UIO path, model sessions and framework adapters. | A VexRiscv-SMP SoC booting Linux 6.6 through OpenSBI, with `liteuart`/PLIC, a device tree that maps `litenpu0..N-1` and a `no-map` DMA pool, and either `litenpu_npu.ko` or UIO. The rootfs overlay ships `liblitenpu.so`, a boot-time POST and an interactive demo binary. |
| Linux host over PCIe | [`demo/pcie_linux`](demo/pcie_linux/README.md) | A host CPU drives the FPGA accelerator over PCIe and needs to call the NPU: driver, DMA buffer objects, MSI and multi-session inference. | A PCIe endpoint with LitePCIe DMA + MSI and a `VRAMDMABridge` onto a LiteDRAM NativePort, plus a cacheless boot ROM that initializes DDR, self-tests `CommandRing v2`, publishes the `0x4c4e5052` handshake and parks the CPU. The host driver pins the 64 KiB BAR0 window, allocates device BOs, runs batched H2C/C2H DMA with MSI and exposes `/dev/npu*`. |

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
mkdir -p litex_source
git -C litex_source clone --depth 1 https://github.com/enjoy-digital/litex.git
git -C litex_source clone --depth 1 https://github.com/enjoy-digital/litedram.git
git -C litex_source clone --depth 1 https://github.com/enjoy-digital/litepcie.git
git -C litex_source clone --depth 1 https://github.com/enjoy-digital/liteeth.git
git -C litex_source clone --depth 1 https://github.com/enjoy-digital/liteiclink.git
git -C litex_source clone --depth 1 https://github.com/litex-hub/litespi.git
git -C litex_source clone --depth 1 https://github.com/enjoy-digital/litesdcard.git
git -C litex_source clone --depth 1 https://github.com/enjoy-digital/litescope.git
git -C litex_source clone --depth 1 https://github.com/enjoy-digital/litedsp.git
git -C litex_source clone --depth 1 https://github.com/litex-hub/litex-boards.git
git -C litex_source clone --depth 1 --recursive https://github.com/litex-hub/pythondata-cpu-vexriscv.git
git -C litex_source clone --depth 1 --recursive https://github.com/litex-hub/pythondata-cpu-vexriscv-smp.git
git -C litex_source clone --depth 1 --recursive https://github.com/litex-hub/pythondata-software-picolibc.git
git -C litex_source clone --depth 1 https://github.com/litex-hub/pythondata-software-compiler_rt.git
```

Install the ecosystem before the LiteNPU package so `pip` does not pull the older PyPI releases:

```sh
python3 -m pip install "migen==0.10.0" \
  pyyaml pyelftools requests packaging pyserial
for pkg in litex litedram litepcie liteeth liteiclink litespi litesdcard litescope litedsp litex-boards; do
  python3 -m pip install -e "litex_source/${pkg}"
done
python3 -m pip install -e .
for pkg in pythondata-cpu-vexriscv pythondata-cpu-vexriscv-smp \
           pythondata-software-picolibc pythondata-software-compiler_rt; do
  python3 -m pip install -e "litex_source/${pkg}"
done
python3 -m pip install meson ninja
```

`litex-boards` supplies the board platforms used by the targets; choose a revision that contains your board's platform. If a target needs a platform maintained outside `litex-boards`, install that package the same way and follow the dependency note in the target file. `pythondata-software-picolibc` carries its payload as a git submodule; the `--recursive` clone above initializes it (or run `git -C litex_source/pythondata-software-picolibc submodule update --init --recursive`). The VexRiscv pythondata checkouts are cloned recursively as well because non-default cluster configurations may need their submodules.

`meson` and `ninja` build the LiteX BIOS; LiteX also needs `dtc` and a RISC-V GCC for BIOS/firmware builds.

#### Known-good versions

`migen==0.10.0` from PyPI is the recommended pin for this tree.

For optional FPGA synthesis, make the vendor tools available on `PATH` or configure the environment as described in `env.sh`. Keep generated models and build products under `build/` (or set `LITENPU_BUILD_DIR`).

### 2. Pick the demo that matches your system

Each demo `build.sh` runs the whole chain for one deployment style — bitstream, model package and
boot artifacts — so start from the one that matches where the NPU will live:

- **NPU inside your own FPGA logic, not a Linux system** — an external Wishbone master feeds it
  frames and reads results back: [`demo/baremetal`](demo/baremetal/README.md).
- **Linux already runs on the FPGA's RISC-V soft core** — userspace calls the NPU through
  `liblitenpu`: [`demo/riscv_linux`](demo/riscv_linux/README.md).
- **A host CPU drives the board over PCIe** — host userspace calls the NPU through the kernel
  driver: [`demo/pcie_linux`](demo/pcie_linux/README.md).
- **The NPU ships as AXI4 IP inside someone else's block design** — export
  [`zynq_litenpu_axi.v`](targets/zynq_litenpu_axi.py) with [`demo/zynq_linux/build.sh`](demo/zynq_linux/build.sh).
- **No board yet** — `mock://` runs packages on the host, and [`bench/`](bench/README.md) compares
  outputs.

[`demo/README.md`](demo/README.md) maps demos to drivers, HALs and model-integration options. The
generic build → compile → bundle → program flow, the artifact contract, the `--no-compile-gateware`
and `--uart-name` flags, and troubleshooting live in
[`docs/deployment_workflow.md`](docs/deployment_workflow.md); target memory/clock/UART options are in
[`targets/README.md`](targets/README.md) and `python3 "$TARGET" --help`.

## Hardware feature and model mapping

`--features` is a static, bitstream-time selection, not a runtime option. `CORE_BASE` supplies the
INT8 output-stationary GEMM/Conv array, INT32 accumulator, requantize/activation epilogue and
CommandRing. Four optional bits add independently gated blocks: `POINTWISE` (`0x01`, 256-byte LUT
activations, elementwise Add/Mul, 2D copy/slice/pad/resize/gather), `SPATIAL2D` (`0x02`,
sliding-window and depthwise Conv, pooling), `TRANSFORMER` (`0x04`, transpose, dynamic BMM,
LayerNorm/RMSNorm, row Softmax) and `LOWBIT` (`0x08`, INT4/UINT4 unpack with per-channel or group
scales). Presets compose these bits — `CNN` (`0x03`, default), `SEQ_TF` (`0x05`), `VIT` (`0x07`),
`CNN+LOWBIT` (`0x0B`), `FULL` (`0x0F`) — and expressions such as `CNN+LOWBIT` or `FULL-TRANSFORMER`
are accepted.

The compiler records the features a package actually requires, and the runtime rejects a package
whose requirements the bitstream cannot cover (`LITENPU_ERR_HW_CAPS_MISMATCH`) instead of running a
partial model.

| Question | Document |
|---|---|
| Which mask does a model family need, and what was verified at 0-ULP? | [`docs/feature_compatibility_matrix.md`](docs/feature_compatibility_matrix.md) |
| How does each ONNX operator map to hardware or CPU, and what shape constraints apply? | [`docs/operator_support.md`](docs/operator_support.md) |

The family rows in that matrix are compatibility guides, not a claim that every checkpoint or export
in the family runs fully in hardware. Bilinear resize, dynamic shapes, unsupported normalizations,
some multi-output graphs and out-of-range row/window sizes can need graph changes or CPU work; check
the exact ONNX file against the operator extractors under `compiler/onnx_frontend/`, then inspect the
compiler's per-layer hardware flags and runtime fallback counts.

## Resource and throughput example: XC7K70T

The reference full-SoC XC7K70T build at 100 MHz with a `16×16×16` tile, `SIMD_K=8` and `LANES_N=8`
spans roughly 13.3k–35.1k Slice LUTs (32.5–85.5 %) and 116–227 DSP48E1s (48.3–94.6 %) from
`CORE_BASE` to `FULL`. Those counts include the CPU, memory controller/PHY and other SoC logic, so
they show the cost of adding feature coverage to one complete system rather than reusable block
costs. The per-preset table, the GOPS convention and the preset-to-preset LUT/DSP deltas are in
[`docs/api_fpga.md`](docs/api_fpga.md#8-reference-resource--throughput); area and achievable clock
depend on platform, tile configuration and toolchain.

## Tile, LUT, and DSP efficiency

Tile efficiency is the fraction of tile-padded MAC slots that do useful model work, roughly
`(M×N×K) / (ceil(M/TM)·TM × ceil(N/TN)·TN × ceil(K/TK)·TK)` for one GEMM layer. A `13×10×11` GEMM on
a `16×16×16` tile reaches about 35 % before any memory or dispatch effect, so small or irregular
layers leave SIMD lanes idle while aligned batches approach 100 %. On the reference array the INT8
peak is 12.8 GOPS and the W4A8 peak 25.6 GOPS at 100 MHz; measured silicon reached 85–91 % (W8A8)
and 54–56 % (W4A8) of those array peaks.

The throughput model, per-family efficiency factors, estimated FPS table and measured end-to-end
speedups are in [`docs/performance_estimation.md`](docs/performance_estimation.md).

## SoC integration API

`litenpu.soc.add_litenpu(soc, ...)` attaches the engine to a LiteX SoC and returns the
`LiteNPUCore`; `mode="auto"` resolves to AXI, LiteDRAM NativePort or Wishbone. Parameter meanings,
mode resolution, the CSR / `CommandRing` programming model, clock-domain and address-space caveats,
and the constants exported to `csr.csv` are in [`docs/api_fpga.md`](docs/api_fpga.md); the helper
source is in [`soc/`](soc/README.md).

## Linux C runtime API

The driver build produces `liblitenpu.so` and `liblitenpu.a` behind the C11 header
[`driver/include/litenpu.h`](driver/include/litenpu.h). The lifecycle is fixed: open a device URI
(`npu://`, `uio://`, `pcie://`, `mock://`), load a `.pkg.bin` package, create a session, bind tensor
views or buffer objects, run (sync, async or batched), then destroy. Signatures, run statistics,
threading/zero-copy rules and worked recipes are in [`docs/api_software.md`](docs/api_software.md);
backend and kernel-driver details are in [`driver/README.md`](driver/README.md).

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

Reference numbers live in the docs rather than in this overview: full-SoC resource comparisons and the GOPS convention are in [`docs/api_fpga.md`](docs/api_fpga.md#8-reference-resource--throughput), and the throughput model, tile-padding math, estimated FPS and measured end-to-end speedups are in [`docs/performance_estimation.md`](docs/performance_estimation.md). Treat GOPS as a measurement with a declared convention (one MAC = two operations) and always include workload shape and whether the figure is padded, logical, tile-only, or end-to-end.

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

## Troubleshooting the environment

| Symptom | Cause | Fix |
|---|---|---|
| `error: externally-managed-environment` | PEP 668 system Python | Create and activate a virtual environment as shown above. |
| Missing `pythondata_cpu_*` / libc data during a BIOS build | A `pythondata-*` package is absent, or its git submodule is empty | Install the package; for a git checkout run `git submodule update --init --recursive`. |
| `meson: command not found` / `ninja: command not found` | BIOS build tools missing | `python3 -m pip install meson ninja`. |
| `dtc: command not found` | Device-tree compiler missing | Install `device-tree-compiler`. |
| `riscv64-unknown-elf-gcc: command not found` | RISC-V toolchain missing | Install `gcc-riscv64-unknown-elf` (plus the Linux cross compiler for userspace). |
| UART not found / no console output | The host selected a UART the design does not expose | Use the UART exposed by your target/platform; pass `--uart-name` where supported and the matching host serial device. |
