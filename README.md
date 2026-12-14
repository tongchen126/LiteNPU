# <img src="docs/icon.jpeg" width="44" height="44" alt="LiteNPU icon" align="absmiddle"> LiteNPU

**A configurable, quantized neural-network accelerator and deployment stack for LiteX FPGA systems.**

LiteNPU gives you a reusable Migen/LiteX tile engine, an ONNX model compiler, a C inference runtime, and ready-to-run integrations for bare-metal, RISC-V Linux, PCIe, and AXI-based designs.

Instead of re-synthesizing a new FPGA bitstream every time you tweak a model or retrain weights, you build the hardware once for a chosen tile size and feature set. From there, deploying a different network means compiling a new LiteNPU package image (standalone `.pkg.bin`, or package bytes embedded by a framework adapter) and loading it at runtime—with automatic CPU fallbacks for any supported graph ops left out of your bitstream.

**Where to start:**
- **Pick a demo for your setup:** [Pick your deployment style](#pick-your-deployment-style)
- **Bring LiteNPU up on your board:** [Porting to a new board](#porting-to-a-new-board)
- **Check supported models & verified ops:** [`docs/feature_compatibility_matrix.md`](docs/feature_compatibility_matrix.md)
- **Integrate LiteNPU into your existing FPGA design:** [`docs/api_fpga.md`](docs/api_fpga.md)
- **Call LiteNPU directly from Linux (without ONNX Runtime or ExecuTorch):** [`docs/api_software.md`](docs/api_software.md)

## Architecture

```mermaid
flowchart LR
    subgraph COMPILE["1. Compile"]
        direction TB
        ONNX["Quantized ONNX<br/>INT8 · UINT8 · W4A8"]
        COMP["LiteNPU Compiler<br/>IR · Tiling · Packing"]
        PKG(["Compiled package image<br/>Schedule · Weights · IO · HW Caps"])
        ONNX --> COMP --> PKG
    end

    subgraph PACKAGE["2. Integration & packaging"]
        direction TB
        FILE["Standalone .pkg.bin<br/>or linked / payload image"]
        ORT["Partitioned ONNX<br/>LiteNPUSubgraph node(s) with<br/>embedded package bytes"]
        ET["ExecuTorch .pte / blob<br/>ETLT-framed package bytes"]
        PKG --> FILE
        PKG -->|"per supported subgraph"| ORT
        PKG -->|"per delegated subgraph"| ET
    end

    subgraph RUNTIME["3. Runtime"]
        direction TB
        BM["Bare-Metal SoC<br/>C99 Runtime · Optional RTL Feeder"]
        LINUX["Linux (liblitenpu)<br/>RISC-V SoC · PCIe Host · Zynq/AXI"]
        ORTRT["ONNX Runtime +<br/>liblitenpu_ort.so"]
        ETRT["ExecuTorch Runtime +<br/>LiteNPU Backend"]
        MOCK["No FPGA<br/>mock:// Golden Emulator"]
    end

    subgraph HARDWARE["4. FPGA Tile Engine (LiteX SoC)"]
        direction TB
        CTRL["Control & Dispatch<br/>CSRs · CommandRing"]
        PIPE["Compute Pipeline<br/>Unpack → SIMD MAC → INT32 → Requant"]
        OPT["Optional (--features)<br/>Pointwise · Spatial 2D · Transformer · Low-Bit"]
        MEM[("2D TensorDMA<br/>On-Chip Arena · DDR / AXI RAM")]
        CTRL --> PIPE
        OPT -.-> PIPE
        PIPE <--> MEM
    end

    FILE --> BM
    FILE --> LINUX
    FILE -.-> MOCK
    ORT --> ORTRT
    ET --> ETRT

    BM <-->|"CSR · NativePort"| CTRL
    LINUX <-->|"Driver · UIO · PCIe · AXI"| CTRL
    ORTRT -.->|"supported subgraphs via liblitenpu"| CTRL
    ETRT -.->|"delegated subgraphs via liblitenpu"| CTRL

    classDef compile fill:#eef2ff,stroke:#6366f1,stroke-width:1.5px,color:#1e1b4b
    classDef pkg fill:#fff1f2,stroke:#e11d48,stroke-width:2px,color:#881337
    classDef bm fill:#fffbeb,stroke:#d97706,stroke-width:1.5px,color:#451a03
    classDef linux fill:#ecfdf5,stroke:#059669,stroke-width:1.5px,color:#064e3b
    classDef mock fill:#f3f4f6,stroke:#6b7280,stroke-width:1.5px,color:#1f2937
    classDef hw fill:#ecfeff,stroke:#0891b2,stroke-width:1.5px,color:#164e63
    classDef opt fill:#f5f3ff,stroke:#7c3aed,stroke-width:1.5px,color:#3b0764

    class ONNX,COMP compile
    class PKG pkg
    class BM bm
    class LINUX linux
    class MOCK mock
    class CTRL,PIPE,MEM hw
    class OPT opt

    style COMPILE fill:#f8fafc,stroke:#cbd5e1,stroke-width:1px,color:#334155
    style PACKAGE fill:#f8fafc,stroke:#cbd5e1,stroke-width:1px,color:#334155
    style RUNTIME fill:#f8fafc,stroke:#cbd5e1,stroke-width:1px,color:#334155
    style HARDWARE fill:#f8fafc,stroke:#cbd5e1,stroke-width:1px,color:#334155
```

1. **Compile:** The compiler lowers a quantized ONNX graph into a package image containing the execution schedule, packed weights, I/O metadata, and required hardware capability mask. For the direct runtimes this is a standalone `.pkg.bin` (or an embedded byte array/payload in bare-metal firmware); for framework adapters, eligible subgraphs are compiled individually and the package bytes are embedded in the partitioned ONNX model or ExecuTorch `.pte`/blob.
2. **Package and deliver:** Standalone packages are loaded directly by the C runtime; partitioned ONNX models carry package bytes on `LiteNPUSubgraph` nodes for `liblitenpu_ort.so`; ExecuTorch delegate blobs carry `ETLT`-framed package bytes. Unsupported operators remain on the framework CPU path.
3. **Choose your runtime:** Run the **Bare-Metal** C99 runtime directly on the SoC (with optional RTL Wishbone feeder), use **Linux** (`liblitenpu` over `litenpu_npu.ko`/UIO, PCIe, or AXI) with optional CPU fallback, run ONNX Runtime or ExecuTorch with the LiteNPU adapter, or develop locally without an FPGA using `mock://`.
4. **Reuse one bitstream:** The LiteNPU tile engine streams tensors between DDR/AXI RAM (or the on-chip scratchpad) and its SIMD compute pipeline via `CommandRing`, with modular `--features` blocks synthesized only when needed.


## Why LiteNPU

- **Build the bitstream once, swap models in seconds.** The compiler packs the execution schedule, weights, IO metadata, and hardware capability requirements into a verified package image (`litenpu_pkg.bin` when written as a standalone file). Bare-metal/Linux runtimes load that package directly, while the ONNX Runtime and ExecuTorch adapters compile and embed a package per supported/delegated subgraph. When a package loads, the runtime checks it against the bitstream's recorded hardware capabilities so incompatible combinations fail fast.
- **Fits naturally into LiteX.** `add_litenpu(soc, ...)` wires the engine into your SoC over LiteDRAM NativePort, Wishbone, or AXI. Porting to a new board mostly comes down to a target script and memory/interrupt wiring.
- **Pay only for the logic you need.** Use `--features` to toggle pointwise, spatial 2D, transformer, and low-bit blocks, and tune tile dimensions, SIMD width, output lanes, scratchpad size, and clock frequency to fit your FPGA.
- **Works with real ML frameworks.** Compile quantized ONNX graphs with the standalone compiler, call the C library from bare-metal or Linux, or use the ONNX Runtime and ExecuTorch adapters to offload supported subgraphs while keeping the rest on the CPU.
- **Deploy anywhere—or test without a board.** Reference setups cover bare-metal soft-core SoCs, RISC-V Linux, PCIe-attached accelerators, and standalone AXI IP export, plus a `mock://` backend for host-side development.
- **Bit-exact across the whole stack.** Results match bit-for-bit from the Python `GoldenTileEmulator` through the C runtime, RTL simulations, and real hardware.

> **Integer-only dataflow:** LiteNPU targets statically quantized ONNX graphs—specifically INT8/UINT8 (QDQ and QLinear) and W4A8 INT4/UINT4 weight patterns like `MatMulNBits`. The tile engine executes INT8/UINT8 activations with INT8 or packed INT4/UINT4 weights, not general FP32/FP16. `INT32` outputs are supported for selected ops, and framework adapters handle any boundary quantization/conversion based on the package metadata. Check the [feature compatibility matrix](docs/feature_compatibility_matrix.md) and test your exact ONNX export early.

## Pick your deployment style

Each demo includes a `build.sh` that runs the full flow—bitstream, model package, and boot artifacts—for one target architecture:

| Scenario | Demo | Best when... | What's inside |
|---|---|---|---|
| **Bare-metal FPGA SoC** | [`demo/baremetal`](demo/baremetal/README.md) | Your FPGA logic (camera/ISP/DMA) feeds the NPU directly with no host OS in the loop. | `FPGAImageBatchFeeder` streams frames into DDR, rings `NPUBatchBridgeCSR` (`npu_bridge`), and checks results via an RTL rolling checksum. Firmware runs a 0-ULP POST across all cores and services the doorbell with D-cache sync. |
| **RISC-V Linux on FPGA** | [`demo/riscv_linux`](demo/riscv_linux/README.md) | Linux runs on the FPGA's RISC-V soft core and userspace apps call the NPU. | VexRiscv-SMP booting Linux 6.6 via OpenSBI, `liteuart`/PLIC, device tree with `litenpu0..N-1` and a `no-map` DMA pool, `litenpu_npu.ko` or UIO, plus `liblitenpu.so` and a boot POST in rootfs. |
| **Linux host over PCIe** | [`demo/pcie_linux`](demo/pcie_linux/README.md) | A host x86/ARM machine drives the FPGA board over PCIe. | LitePCIe DMA + MSI with `VRAMDMABridge` to LiteDRAM NativePort, a cacheless boot ROM (`0x4c4e5052` handshake), and a host driver mapping the 64 KiB BAR0 window, device BOs, and `/dev/npu*`. |
| **Zynq w/o PL RAM(TBD)** | [`demo/zynq_linux/build.sh`](demo/zynq_linux/build.sh) | TBD | TBD |
| **No FPGA yet** | [`bench/`](bench/README.md) | You're developing software or checking accuracy on your host machine. | `mock://` backend runs compiled packages locally and compares outputs against the golden emulator. |

See [`demo/README.md`](demo/README.md) for a map of drivers, HALs, and framework adapters, [`docs/deployment_workflow.md`](docs/deployment_workflow.md) for flags like `--no-compile-gateware` and `--uart-name`, and [`targets/README.md`](targets/README.md) (or `python3 "$TARGET" --help`) for board-specific clock, memory, and UART options.

## Getting started

### 1. System packages (Debian/Ubuntu)

LiteNPU needs Python 3.10+, RISC-V GCC (for BIOS/firmware), `dtc` (for Linux device trees), and standard build tools. For FPGA bitstreams, you'll also need your vendor toolchain (e.g. Vivado) on `PATH` or configured via `env.sh`.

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

*(On other distros, install the equivalent packages. `qemu-user-static` is handy for running RISC-V userspace binaries on your host.)*

### 2. Clone and set up a Python venv

Modern Debian/Ubuntu block global `pip install` (PEP 668), so use a virtual environment:

```sh
git clone https://github.com/tongchen126/LiteNPU.git
cd LiteNPU
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
source env.sh
```

### 3. Install the LiteX ecosystem and LiteNPU

FPGA targets rely on packages (`litedsp`, `pythondata-cpu-vexriscv-smp`, and newer `litex-boards` platforms) that aren't all up to date on PyPI. Clone and install the LiteX ecosystem in editable mode **before** installing LiteNPU so `pip` doesn't pull stale PyPI wheels:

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

> **A few quick notes:**
> - `migen==0.10.0` is the known-good pin for this tree.
> - Keep `--recursive` on the `pythondata-*` clones so `picolibc` and VexRiscv submodules are populated.
> - If your board platform lives outside `litex-boards`, install it the same way and check the note in [`targets/README.md`](targets/README.md).
> - Keep generated models, logs, and bitstreams under `build/` (or set `LITENPU_BUILD_DIR`) to keep the repo clean.

### 4. Run a demo

Once the environment is ready, jump into whichever [`demo/`](demo/README.md) matches your setup (`demo/baremetal`, `demo/riscv_linux`, `demo/pcie_linux`, or `demo/zynq_linux`) and run its `build.sh`.

## Hardware features & model compatibility

`--features` is baked into the bitstream at synthesis time. Every build includes `CORE_BASE` (the INT8 output-stationary GEMM/Conv array, INT32 accumulator, requantize/activation epilogue, and `CommandRing`), and you can mix in four optional blocks:

- `POINTWISE` (`0x01`): 256-byte LUT activations, elementwise Add/Mul, 2D copy/slice/pad/resize/gather
- `SPATIAL2D` (`0x02`): sliding-window and depthwise Conv, pooling
- `TRANSFORMER` (`0x04`): transpose, dynamic BMM, LayerNorm/RMSNorm, row Softmax
- `LOWBIT` (`0x08`): INT4/UINT4 unpack with per-channel or group scales

Common presets compose these bits—`CNN` (`0x03`, default), `SEQ_TF` (`0x05`), `VIT` (`0x07`), `CNN+LOWBIT` (`0x0B`), `FULL` (`0x0F`)—and expressions like `CNN+LOWBIT` or `FULL-TRANSFORMER` work too.

If you try to load a package that needs a block your bitstream doesn't have, the runtime rejects it cleanly with `LITENPU_ERR_HW_CAPS_MISMATCH` rather than silently misbehaving.

- Want to know which feature mask a model needs and which models are verified bit-exact? See [`docs/feature_compatibility_matrix.md`](docs/feature_compatibility_matrix.md).
- Want exact ONNX operator mappings and shape limits? See [`docs/operator_support.md`](docs/operator_support.md).

Keep in mind that model family tables are a guide, not a blanket guarantee for every checkpoint—things like bilinear resize, dynamic shapes, or out-of-range window sizes may need graph tweaks or CPU fallbacks. Always check your specific `.onnx` file against `compiler/onnx_frontend/` and inspect the compiler's per-layer flags.

## Resource usage & tile efficiency (XC7K70T example)

On a full-SoC XC7K70T build at 100 MHz (`16×16×16` tile, `SIMD_K=8`, `LANES_N=8`), resource usage scales from roughly **13.3k–35.1k Slice LUTs** (32.5–85.5%) and **116–227 DSP48E1s** (48.3–94.6%) as you go from `CORE_BASE` to `FULL` (including CPU, DDR controller/PHY, and SoC glue).

A useful rule of thumb when profiling: **tile efficiency** matters a lot. For a single GEMM layer, useful work vs. padded MAC slots is roughly:

`(M×N×K) / (ceil(M/TM)·TM × ceil(N/TN)·TN × ceil(K/TK)·TK)`

For example, a `13×10×11` GEMM on a `16×16×16` tile only hits ~35% tile efficiency before memory or dispatch even enter the picture, whereas aligned batches get close to 100%. At 100 MHz, the reference array peaks at **12.8 GOPS (INT8)** and **25.6 GOPS (W4A8)**, with measured silicon reaching **85–91% (W8A8)** and **54–56% (W4A8)** of array peak.

Full per-preset tables, GOPS conventions (1 MAC = 2 ops), and throughput/FPS models live in [`docs/api_fpga.md`](docs/api_fpga.md#8-reference-resource--throughput) and [`docs/performance_estimation.md`](docs/performance_estimation.md).

## Integration APIs

- **SoC integration:** `litenpu.soc.add_litenpu(soc, ...)` attaches the engine to a LiteX SoC and returns `LiteNPUCore` (`mode="auto"` picks AXI, LiteDRAM NativePort, or Wishbone). Details on CSRs, `CommandRing`, clock domains, and `csr.csv` constants are in [`docs/api_fpga.md`](docs/api_fpga.md) and [`soc/README.md`](soc/README.md).
- **Linux C runtime:** Building the driver produces `liblitenpu.so` and `liblitenpu.a` behind [`driver/include/litenpu.h`](driver/include/litenpu.h). The flow is straightforward: open a device URI (`npu://`, `uio://`, `pcie://`, `mock://`), load a `.pkg.bin`, create a session, bind tensor views or BOs, run (sync, async, or batched), and destroy. Full API docs and recipes are in [`docs/api_software.md`](docs/api_software.md) and [`driver/README.md`](driver/README.md).

## Porting to a new board

Board-specific SoCs live in [`targets/`](targets/README.md). To bring up a new board, copy the closest reference target (`xc7k70t_*` or `rk_xcku5p_*`) for your deployment style:

- **Bare-metal (`targets/<board>_litenpu_baremetal.py`):** Initialize your LiteX platform, clocks, UART, and DDR/SDRAM, then call `add_litenpu(self, mode="auto", ...)` (preferring `LiteDRAMNativePort` for tensor DMA). Export board metadata with `add_litenpu_jtag_cable()` and (if using XADC/SYSMON) `add_litenpu_sysmon_constants()`.
- **RISC-V Linux (`targets/<board>_litenpu_riscv_linux.py`):** Start from a Linux-capable `VexRiscv-SMP` SoC with PLIC interrupts, LiteUART, and DDR, attach LiteNPU with completion IRQ enabled, and export `soc.json` for device-tree generation (`litenpu0..N-1` and `no-map` DMA pool).
- **PCIe (`targets/<board>_litenpu_pcie.py`):** Use `csr_map = litenpu_pcie_csr_map(...)` so BAR0 offsets match `driver/kernel/bus/npu_pci.c`, connect `VRAMDMABridge` to LiteDRAM NativePort, and ensure your PHY's PCIe Device ID is listed in `npu_pci_ids[]`.

Validate your new target against the repository contract (elaborates with `--no-compile`, no Vivado required):

```sh
python3 -m unittest test.test_targets_contract -v
```

See [`targets/README.md`](targets/README.md#adding-a-new-board) for the full board-porting checklist.

## Repository layout

| Directory | What's in it |
|---|---|
| `compiler/` | ONNX frontend, graph IR, feature-aware lowering, package writer, emulator, and CLI. |
| [`core/`](core/README.md) | Migen/LiteX tile datapath, optional compute engines, `CommandRing`, and CSRs. |
| `frontend/` | Strided `TensorDMA` interfaces and bus adapters. |
| [`soc/`](soc/README.md) | LiteX integration helper, accelerator wrapper, and PCIe memory/interrupt bridges. |
| [`targets/`](targets/README.md) | Board-specific LiteX SoC scripts, AXI export, and porting guide. |
| `software/` | Portable C99 runtime and scheduler, HALs, and PCIe boot ROM. |
| [`driver/`](driver/README.md) | Public C library, Linux backends, kernel module, diagnostics, and build files. |
| `adapters/` | ONNX Runtime custom-op/partitioning and ExecuTorch AOT/runtime integrations. |
| `demo/` | End-to-end bare-metal, RISC-V Linux, PCIe Linux, and AXI examples. |
| `deploy/` | Hardware artifact collection, model bundling, UART transport, and PCIe reload helper. |
| `bench/` | Workloads, cross-backend runners, hardware tests, and profiler. |
| `test/` | Unit/regression tests, multi-tier verification harness, and scheduler firmware source. |
| `docs/` | User guides: FPGA/software APIs, deployment workflow, compatibility matrices, and performance modeling. |

## Verification & benchmarking

The easiest way to isolate bugs is to step through the stack in order: Python compiler/emulator → native C runtime (`mock://`) → Migen sim → Vivado `xsim` → FPGA board.

```sh
# Offline Python unit + simulation suite
python3 -m unittest discover -s test -v
```

For multi-tier 0-ULP checks across configurations, use `test/verify_harness.py` (see [`test/README.md`](test/README.md)). For hardware runs and bottleneck analysis, use `bench/run_hw_test.py` and `bench/analyze_bottlenecks.py`.

When evaluating a model, check both **correctness** (including CPU fallback counts—a passing run with fallbacks doesn't mean every layer ran in hardware) and **end-to-end performance** (tile utilization, DMA stalls, cache sync, and actual synthesized area/timing). When reporting GOPS, always note the workload shape and whether the number is padded, logical, tile-only, or end-to-end.

## Contributing & conventions

- **Keep board code out of core layers:** Board wiring and clocks belong in `targets/` and platforms. Compiler, driver, runtime, bundler, and benchmark code should only consume build metadata (`csr.csv` / manifests).
- **Versioning:** `setup.py` is currently at package version `0.2.0`, `common.py` defines hardware ABI v3, and the package header uses package ABI v4. Keep Python, C, and RTL in sync when touching ABIs.
- **Keep the tree clean:** Put all generated `.onnx`, `.bin`, logs, and bitstreams under `build/`.
- **PRs and issues:** Please include your target, `--features` mask, tile geometry, toolchain version, whether fallback was enabled, and synthesis/timing results for hardware changes.

## Related projects

- [LiteX](https://github.com/enjoy-digital/litex) & [LiteX-Boards](https://github.com/litex-hub/litex-boards) — the SoC builder, interconnect, and board platforms underneath LiteNPU.
- [FINN](https://github.com/Xilinx/finn) — an open FPGA inference project focused on network-customized streaming dataflow; LiteNPU takes the opposite "fixed reusable tile + runtime model package" approach.
- [ONNX Runtime](https://github.com/microsoft/onnxruntime) & [ExecuTorch](https://github.com/pytorch/executorch) — supported framework integration points.

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `error: externally-managed-environment` | PEP 668 system Python | Create and activate a `.venv` as shown in Getting Started. |
| Missing `pythondata_cpu_*` / libc data during BIOS build | Missing package or uninitialized git submodule | Install the package or run `git submodule update --init --recursive`. |
| `meson: command not found` / `ninja: command not found` | BIOS build tools missing | `python3 -m pip install meson ninja` |
| `dtc: command not found` | Device-tree compiler missing | `sudo apt-get install device-tree-compiler` |
| `riscv64-unknown-elf-gcc: command not found` | RISC-V toolchain missing | Install `gcc-riscv64-unknown-elf` (and `gcc-riscv64-linux-gnu` for Linux userspace). |
| UART not found / no console output | Host opened a UART the SoC doesn't expose | Check your target's exposed UART, pass `--uart-name` where supported, and match the host serial device. |

## License

BSD 2-Clause. See [`LICENSE`](LICENSE).
