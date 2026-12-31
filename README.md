```text
 _     _ _       _   _ ____  _   _
| |   (_) |_ ___| \ | |  _ \| | | |
| |   | | __/ _ \  \| | |_) | | | |
| |___| | ||  __/ |\  |  __/| |_| |
|_____|_|\__\___|_| \_|_|    \___/

  Quantized Neural-Network Accelerator & Deployment Stack for LiteX
```

[![License](https://img.shields.io/badge/License-BSD%202--Clause-orange.svg)](LICENSE)
![Precision](https://img.shields.io/badge/Precision-INT8%20%7C%20UINT8%20%7C%20W4A8-blue.svg)
![Package ABI](https://img.shields.io/badge/Package%20ABI-v6-informational.svg)
![Built on LiteX](https://img.shields.io/badge/Built%20on-LiteX%20%2F%20Migen-brightgreen.svg)

# Welcome to LiteNPU!

LiteNPU is a configurable neural-network accelerator and deployment stack built on [LiteX](https://github.com/enjoy-digital/litex). It pairs a reusable Migen/LiteX tile engine with an ONNX compiler and a C99 runtime so you can **synthesize your FPGA bitstream once** and deploy different quantized models by compiling and loading a new `.pkg.bin` package.

**Looking for documentation?** Start at the **[Docs Index](docs/README.md)** or the **[Deployment Workflow](docs/deployment_workflow.md)**.

**Want to build and run right away?** Pick a setup under **[Deployment styles](#deployment-styles)** or follow **[Getting started](#getting-started)**.

**Checking model or operator support?** See the **[Feature Compatibility Matrix](docs/feature_compatibility_matrix.md)** and **[Operator Support](docs/operator_support.md)**.

**Working with an AI agent?** LiteNPU is agent-ready with [`AGENTS.md`](AGENTS.md) and [`targets/AGENTS.md`](targets/AGENTS.md).

LiteNPU provides the full stack from quantized ONNX to FPGA silicon:

- **Fixed tile engine, dynamic model packages:** Output-stationary SIMD MAC array, `CommandRing`, and 2D `TensorDMA`; swap models in seconds by loading a verified v6 `.pkg.bin` with automatic capability checks.
- **Pay-as-you-go `--features`:** Every build includes `CORE_BASE` (INT8 GEMM/Conv + epilogue), with optional `POINTWISE`, `SPATIAL2D`, `TRANSFORMER`, and `LOWBIT` blocks (`CNN` default, `SEQ_TF`, `VIT`, `FULL`) and automatic CPU fallback for ops left out of the bitstream.
- **Integer-only quantized dataflow:** Statically quantized ONNX graphs — `INT8`/`UINT8` (QDQ / QLinear) and `W4A8` (`INT4`/`UINT4` per-channel & group-quant / `MatMulNBits`).
- **Native LiteX integration:** Wire into a SoC with `add_litenpu(soc, ...)` over `LiteDRAMNativePort`, AXI4, or Wishbone; board wiring stays isolated in [`targets/`](targets/README.md).
- **Multiple runtimes & ML frameworks:** Freestanding C99 bare-metal runtime (`baremetal://`), Linux `liblitenpu` + `litenpu_npu.ko` (`npu://`), plus ONNX Runtime and ExecuTorch subgraph adapters.
- **Bit-exact without a board:** Results match bit-for-bit across the clean-room Python `GoldenTileEmulator`, host C runtime (`mock://`), RTL simulation, and hardware.

# Typical LiteNPU flow

```text
     Quantized ONNX                    LiteX Board Target
    (INT8 / UINT8 / W4A8)                (targets/*.py)
             |                                 |
             v                                 v
    +------------------+  csr.csv     +------------------+
    | LiteNPU Compiler |<-------------|  Hardware Build  |
    |  IR · Tiling     |  hw_manifest |  (fpga.bit +     |
    +--------+---------+              |   optional BIOS) |
             |                        +--------+---------+
             v                                 |
      litenpu_pkg.bin                          |  Build once,
    (v6 plan & weights)                        |  swap models freely
             |                                 |
             v                                 v
    +------------------+  CommandRing +------------------+
    | Runtime / Adapter|------------->| FPGA Tile Engine |
    | Bare-metal · C   |  DMA / IRQ   | Unpack->MAC->Req |
    | Linux · ORT · ET |<-------------| + --features     |
    +------------------+              +------------------+
```

The board target generates the bitstream and hardware metadata (`csr.csv`, `hw_manifest.json`); the compiler consumes that metadata to emit a v6 package image (`litenpu_pkg.bin`, or embedded subgraph bytes for ONNX Runtime / ExecuTorch); the runtime loads and executes it on the tile engine. See [`docs/arch.md`](docs/arch.md) for the detailed architecture diagram.

# Deployment styles

Each demo ships a `build.sh` covering bitstream, model package, and runtime artifacts for one target architecture:

| Scenario | Entry point | Summary |
|---|---|---|
| **Bare-metal FPGA SoC** | [`deploy/baremetal`](deploy/baremetal/README.md) | Freestanding C99 runtime (`baremetal://`) on VexRiscv with optional RTL batch feeder. |
| **RISC-V Linux on FPGA** | [`deploy/riscv_linux`](deploy/riscv_linux/README.md) | VexRiscv-SMP running Linux with `litenpu_npu.ko` (`npu://`), `liblitenpu.so`, and framework adapters. |
| **Linux host over PCIe** | [`deploy/pcie_linux`](deploy/pcie_linux/README.md) | Host x86/ARM over LitePCIe DMA/MSI, boot ROM (`0x4c4e5052` handshake), and `litenpu_npu.ko` (64 KiB BAR0 window). |
| **Zynq / AXI IP export** | [`deploy/zynq_linux/build.sh`](deploy/zynq_linux/build.sh) | Standalone AXI4 Verilog IP export plus static `liblitenpu.a` ([`deploy/README.md`](deploy/README.md)). |
| **No FPGA (host only)** | [`bench/`](bench/README.md) / [`test/`](test/README.md) | Clean-room Python `GoldenTileEmulator` and opt-in C `mock://` backend (`LITENPU_ENABLE_MOCK_BACKEND=1`). |

# Getting started

LiteNPU requires Python 3.10+, standard build tools, RISC-V GCC (for BIOS/firmware), and `dtc` (for Linux device trees), plus your vendor FPGA toolchain (e.g. Vivado) when synthesizing bitstreams.

### 1. System packages (Debian/Ubuntu)

```sh
sudo apt-get update && sudo apt-get install -y \
  build-essential git python3-venv python3-dev pkg-config \
  libssl-dev libffi-dev libreadline-dev libgmp-dev libmpfr-dev libmpc-dev \
  zlib1g-dev libelf-dev libncurses-dev device-tree-compiler bison flex bc \
  cpio rsync unzip curl wget xz-utils \
  gcc-riscv64-unknown-elf gcc-riscv64-linux-gnu g++-riscv64-linux-gnu \
  qemu-user-static
```

### 2. Clone, create a venv, and install LiteX + LiteNPU

Install the LiteX ecosystem in editable mode before installing LiteNPU so `pip` uses up-to-date `litex-boards`, `litedsp`, and `pythondata-*` packages:

```sh
git clone https://github.com/tongchen126/LiteNPU.git && cd LiteNPU
python3 -m venv .venv && source .venv/bin/activate
python3 -m pip install --upgrade pip
source env.sh

mkdir -p litex_source
for repo in \
  enjoy-digital/litex enjoy-digital/litedram enjoy-digital/litepcie \
  enjoy-digital/liteeth enjoy-digital/liteiclink litex-hub/litespi \
  enjoy-digital/litesdcard enjoy-digital/litescope enjoy-digital/litedsp \
  litex-hub/litex-boards; do
  git -C litex_source clone --depth 1 "https://github.com/${repo}.git"
done
for repo in \
  pythondata-cpu-vexriscv pythondata-cpu-vexriscv-smp \
  pythondata-software-picolibc pythondata-software-compiler_rt; do
  git -C litex_source clone --depth 1 --recursive "https://github.com/litex-hub/${repo}.git"
done

python3 -m pip install "migen==0.10.0" pyyaml pyelftools requests packaging pyserial meson ninja
for pkg in litex litedram litepcie liteeth liteiclink litespi litesdcard litescope litedsp litex-boards; do
  python3 -m pip install -e "litex_source/${pkg}"
done
python3 -m pip install -e .
for pkg in pythondata-cpu-vexriscv pythondata-cpu-vexriscv-smp \
           pythondata-software-picolibc pythondata-software-compiler_rt; do
  python3 -m pip install -e "litex_source/${pkg}"
done
```

### 3. Try it without a board (or jump into a demo)

```sh
# Compile and verify a v6 model package across IR, emulator, and mockplan (no FPGA needed)
python3 test/verify_harness.py --tiers ir,emulator,mockplan \
  --models micro_gemm_odd_m1 --features FULL --work-dir build/harness_run
```

Next, open the deployment package matching your hardware in [`deploy/`](deploy/README.md) (`deploy/baremetal`, `deploy/riscv_linux`, `deploy/pcie_linux`, or `deploy/zynq_linux`) and run its `build.sh`.

# Where to go next

| | |
|---|---|
| **Run & deploy** | [Deployment overview](deploy/README.md), [Deployment workflow](docs/deployment_workflow.md), [Bare-metal](deploy/baremetal/README.md), [RISC-V Linux](deploy/riscv_linux/README.md), [PCIe Linux](deploy/pcie_linux/README.md), [Troubleshooting](docs/deployment_workflow.md#7-troubleshooting) |
| **Hardware & SoC** | [FPGA & SoC API](docs/api_fpga.md), [Tile engine (`core/`)](core/README.md), [SoC integration (`soc/`)](soc/README.md), [Targets & board porting](targets/README.md), [Architecture diagram](docs/arch.md) |
| **Software & ML** | [Software & C runtime API](docs/api_software.md), [Driver & kernel module (`driver/`)](driver/README.md), [Feature compatibility matrix](docs/feature_compatibility_matrix.md), [Operator support](docs/operator_support.md) |
| **Performance & verification** | [Performance estimation](docs/performance_estimation.md), [Profiling & RTL duty](docs/software_stack_profiling_and_rtl_duty.md), [Benchmarks & model zoo](bench/README.md), [Verification guide](docs/verification_guide.md), [Test suite (`test/`)](test/README.md) |
| **Reference & AI agents** | [Docs index](docs/README.md), [Refactor audit & status](docs/software_stack_cleanup_audit.md), [`AGENTS.md`](AGENTS.md), [`targets/AGENTS.md`](targets/AGENTS.md) |

# License & contributing

LiteNPU is released under the permissive **BSD 2-Clause License** — see [`LICENSE`](LICENSE). Keep board-specific wiring inside `targets/` and write all generated models, logs, and bitstreams under `build/` (via `source env.sh` / `$LITENPU_BUILD_DIR`).

Built on [LiteX](https://github.com/enjoy-digital/litex) & [LiteX-Boards](https://github.com/litex-hub/litex-boards), with integration support for [ONNX Runtime](https://github.com/microsoft/onnxruntime) and [ExecuTorch](https://github.com/pytorch/executorch).
