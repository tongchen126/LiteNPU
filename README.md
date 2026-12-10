# LiteNPU (`litenpu`)

**`LiteNPU`** is an open-source, single-maintainer-friendly FPGA neural network deployment library built on the **[LiteX](https://github.com/enjoy-digital/litex)** framework.

It compiles quantized **ONNX** models into a dynamic execution schedule + packed weights package (`litenpu_pkg.bin`) executed by a **VexRiscv RV32 soft-core + Migen/LiteX Output-Stationary Tile Engine** with high-bandwidth burst DMA — **without re-synthesizing FPGA bitstreams when models change**.

- **Zero Bitstream Re-Synthesis per Model**: Swapping model architectures, layer dimensions, or trained weights only regenerates `litenpu_pkg.bin` (or a deployment bundle), never the FPGA gateware.
- **Modular `HWFeature` Capability System (`--features`)**: Statically tailor hardware area vs. operator coverage from a single source of truth (`CORE_BASE`, `POINTWISE`, `SPATIAL2D`, `TRANSFORMER`, `LOWBIT` and presets **`CNN`** *(default)*, `SEQ_TF`, `VIT`, `FULL`) — exported automatically into `csr.csv` / `hw_manifest.json` and checked against `PackageHeader.required_features` at runtime.
- **Broad Quantized ONNX Coverage**: Supports **`INT8` & `UINT8` QDQ / QAT** (symmetric & asymmetric zero-points) plus **`W4A8` (`INT4` / `UINT4` Per-Channel & Group-Quant `16/32/64/128` + ORT `MatMulNBits`)** with **2× hardware compute throughput (`128 MAC/cycle` = `25.6 GOPS` array rate @ `100 MHz`)** and `0.5×` weight footprint across CNNs, ResNet, MobileNet, U-Net, YOLOv8, BERT/LLaMA Transformers, and Hybrid ViTs.
- **Clean Control / Dataflow Split**:
  - **VexRiscv C99 Runtime**: Package loading, CRC32 & `HW_CAPS` / `feature_mask` verification, topological graph execution, tile dispatch, cache coherency at CPU/HW boundaries, and automatic bit-exact CPU fallback whenever an optional `HWFeature` block is synthesized out.
  - **Modular Migen/LiteX Hardware Tile Engine**: Parameterizable `[TM, TN]` output-stationary matrix core (`SIMDPEArray` + `WeightUnpacker` 2× W4A8 + `TileAccumulator` + 8-lane 64-bit `RequantEpilogue` + `256B` programmable LUT + streaming `ElemwiseAdd/Mul`), `Spatial2DUnit` (on-the-fly `3D im2col`, dilated conv, `DepthwiseConv2D`, `Max/Avg/GlobalAvgPool`), `TileTransposeUnit` (dynamic `Act×Act BatchedMatMul` & `2D Transpose`), plus peer streaming sub-engines behind `DMAStreamMux`: `DMA2DOpEngine` (`Concat/Slice/Pad/ResizeNearest`) and `NormReduceEngine` (`LayerNorm/RMSNorm/Row-Softmax`).
- **Multi-Layer Memory & High-Frequency `cd_npu` Optimizations (`P2-1` + `P3-1`)**:
  - Compile-time `$2^k$`/`512B`-multiple (`>= 1024B`) row-stride `+64B` anti-conflict padding (`PAD64_IN/OUT`) and contiguous `256B` `[ceil(M/TM), ceil(K/TK), TM, TK]` tile-blocked activation layout (`TILE_BLOCKED_IN/OUT`) eliminating short strided bursts and DDR2 same-bank page thrashing.
  - Parameterized vendor-agnostic 1-beat/cycle synchronous Block RAM activation scratchpad (`--onchip-arena-kb 0/64/128`, `0x80000000` DMA bit) with priority liveness placement, DDR spill, and in-place residual `ElemwiseAdd` reuse.
  - Optional decoupled high-frequency `cd_npu` (`--npu-clk-freq`, e.g. `133.33 / 150+ MHz`) via `LiteDRAMNativePortCDC` + `_EngineCDCBridge`, plus live 7-Series XADC die temperature & `VCCINT` telemetry over UART `LXSL` (`python3 deploy/transport.py xadc`).
- **Zero Board-Target Code Coupling**: Downstream compiler, bundler, transport, and benchmark tools **never `import` board target Python files**; stages communicate strictly through LiteX `--output-dir` artifacts (`csr.csv`, `hw_manifest.json`, `bundle_manifest.json`).

---

## 1. End-to-End Decoupled Pipeline Architecture

```text
                        [Quantized ONNX (.onnx)]
                                   │
                                   ▼  (python3 compiler/cli.py — optional standalone step)
                           [litenpu_pkg.bin]
                                   │
┌──────────────────────────────────┼───────────────────────────────────────────────┐
│ Stage 0: Board SoC Target        │                                               │
│   targets/<board>.py             │  Pure LiteX SoCCore + add_litenpu(soc)        │
│          │                       │  Zero Python import coupling downstream!      │
│          ▼ --output-dir          │  Sole contract: csr.csv + gateware + bios.bin │
│   [LiteX SoC Build Dir]          │                                               │
│          │                       │                                               │
│ Stage 1: Hardware & FW Builder   │  python3 deploy/build_hw.py                   │
│          ▼ --hw-dir              │  Builds/collects fpga.bit, bios.bin,          │
│   [HW Artifact Dir]              │  litenpu_scheduler_fw.bin & hw_manifest.json  │
│          │                       │                                               │
│ Stage 2: Deployment Bundler      │  python3 deploy/bundle.py                     │
│          ├───────────────────────┘  Packs FW + models + optional initial jobs    │
│          ▼ --bundle                 into a standalone, board-ready directory:    │
│   [Deployment Bundle Dir]           fpga.bit, boot.bin, job_table.bin,           │
│     ├── boot.json ───────────────►  payload.bin, boot.json (SDCard & SFL ready!) │
│     ├── models/*.pkg.bin                                                         │
│     └── bundle_manifest.json                                                     │
└──────────┬───────────────────────┬───────────────────────────────────────────────┘
           │                       │
           ▼ Manual / Live UART    ▼ Automated CI / Telemetry
  python3 deploy/transport.py  python3 bench/run_hw_test.py
  - SFL serialboot upload      - Downloads bundle to FPGA
  - Live "LXSL" UART cmds      - Verifies 0-ULP bit-exactness vs GoldenTileEmulator
    (status/add/remove/mem)    - Tests live LXSL job submission & slot reclamation
                               - Reports E2E ms, HW Tile ms, Stall% & GOPS JSON/table
```

### Stage Breakdown

1. **Stage 0 — Board SoC Target (`targets/<board>.py`, e.g. `targets/xc7k70t_litenpu.py`)**:
   - Standard LiteX `SoCCore` script calling `add_litenpu(soc, ...)`.
   - Exports hardware tile geometry and capabilities (`LITENPU_TILE_M/N/K`, `SIMD_K`, `LANES_N`, `DMA_BUS_WIDTH`, `NUM_ENGINES`, `DTYPE_MASK`, `main_ram` base/size) directly into `csr.csv` constants alongside `build_info.json`, `gateware/*.bit`, and `software/bios/bios.bin`.
2. **Stage 1 (File 1) — Universal Hardware & Scheduler Firmware Builder (`deploy/build_hw.py`)**:
   - Invokes any board target script via subprocess (`--target ...`) or consumes an existing `--soc-dir`.
   - Compiles the model-agnostic persistent RV32 scheduler firmware (`test/baremetal_lxsl/firmware/` -> `litenpu_scheduler_fw.bin` & `.elf`) against the generated LiteX headers and collects `fpga.bit` (SRAM), `fpga.bin` (SPI, if generated), `bios.bin` (ROM BIOS), `csr.csv`, and a self-describing `hw_manifest.json`.
3. **Stage 2 (File 2) — Board-Ready Deployment Bundle Generator (`deploy/bundle.py`)**:
   - Combines `--hw-dir` (or explicit `--bitstream`, `--firmware`, `--bios`, `--csr-csv`) with one or more `--model <[name=]path.onnx|.pkg.bin>` and optional initial `--input <[model=]path.npy|.npz|.bin>` into a standalone deployment folder used identically for production boot and hardware benchmarking:
     - `fpga.bit`, `bios.bin`, `boot.bin` (`0x40000000` scheduler FW), `job_table.bin` (`0x40040000`), `payload.bin` (`0x40100000` contiguous models + optional I/O tensors), `models/<name>.pkg.bin` + `<name>_meta.json`, `bundle_manifest.json`, and `boot.json`.
     - `boot.json` (`{"job_table.bin": "0x40040000", "payload.bin": "0x40100000", "boot.bin": "0x40000000", "bootargs": {"addr": "0x40000000"}}`) works out-of-the-box with **both** FAT32 MicroSD auto-boot and upstream `litex_term --images boot.json`.
   - Prints the exact DDR memory map and copy-pasteable manual bring-up / `python3 deploy/transport.py` debug commands on completion.
4. **Host Transport & Live Debug Helper (`deploy/transport.py`)**:
   - Provides `load`, `status`, `read-mem`, `reboot`, and `commands` subcommands speaking LiteX BIOS `serialboot` (SFL) and the live framed `"LXSL"` UART protocol (`PING`, `QUERY_STATUS`, `ADD_JOB`, `REMOVE_JOB`, `READ_MEM`, `WRITE_MEM`, `REBOOT`).
5. **Stage 3 (File 3) — Automated Hardware Verification & Benchmark Runner (`bench/run_hw_test.py`)**:
   - Loads any pre-built `--bundle <dir>` (or auto-builds the default multi-model MNIST MLP + CNN benchmark bundle from `--hw-dir`), parses `[LITENPU_SCHED_BOOT]`, `[HW_CAPS]`, and `[LITENPU_SCHED_READY]` serial logs, checks **0-ULP byte-for-byte exactness** against `GoldenTileEmulator`, exercises live `LXSL` dynamic job submission and slot reclamation, and writes a performance table (`E2E ms`, `HW Tile ms`, `CPU Ovh%`, `Stall%`, `Padded GOPS`, `Logical GOPS`) + JSON report.

---

## 2. Repository Layout & Subsystems

`LiteNPU` uses a clean, flat LiteX-style root package (`package_dir={"litenpu": "."}` — no redundant nested `litenpu/litenpu/` folder):

```text
LiteNPU/                                    # Package root (`import litenpu`)
├── AGENTS.md                               # Agent & contributor engineering guide
├── README.md                               # Project documentation & usage guide
├── LICENSE                                 # BSD-2-Clause license
├── env.sh                                  # Default environment variables & `litenpu_source_vivado` helper
├── pyproject.toml                          # Setuptools build configuration
├── setup.py                                # Flat package mapping (`package_dir={"litenpu": "."}`)
├── __init__.py                             # Top-level package exports
├── common.py                               # DType/OpType/ActType enums, 64B ABI structs, fixed-point math
├── compiler/                               # ONNX QDQ frontend -> IR -> tile lowering -> packer -> emulator
│   ├── ir.py                               # Tensor/Op graph IR & quantization metadata
│   ├── frontend_onnx.py                    # Quantized ONNX QDQ orchestrator & public facade
│   ├── onnx_frontend/                      # Modular operator-family ONNX extractors & IR evaluator
│   ├── lowering.py                         # Tile blocking [TM, TN, TK], weight packing & `LayerDesc` builder
│   ├── lowering_passes.py                  # Pre-lowering graph passes, HW predicates & static arena planner
│   ├── packer.py                           # Binary `litenpu_pkg.bin` serializer + CRC32
│   ├── emulator.py                         # Bit-exact `GoldenTileEmulator` reference
│   └── cli.py                              # Standalone compiler script (`python3 compiler/cli.py`)
├── core/                                   # Parameterizable Migen/LiteX compute datapath & sub-engines
│   ├── pe.py                               # `SIMD_K x LANES_N` parallel INT8 MAC array
│   ├── accum.py                            # Output-stationary `[TM, TN]` INT32 accumulator bank
│   ├── epilogue.py                         # 64-bit requantization, zero-point offset, clamp/ReLU
│   ├── buffers.py                          # `EpilogueParamBuffer`, `LutTableBuffer`, Ping-Pong & `OutputWordPacker`
│   ├── zp_comp.py                          # `ZeroPointCompensator` (`row_sum_x` & `col_sum_b` ZP math)
│   ├── subengine.py                        # Shared 2D DMA command helpers & registered `DMAStreamMux`
│   ├── pointwise.py                        # `PointwiseEngine` (`ELEMWISE_ADD/MUL` & standalone `LUT_ACT`)
│   ├── dma_ops.py                          # `DMA2DOpEngine` (`Concat`, `Slice`, `Pad`, `ResizeNearest`)
│   ├── spatial2d.py                        # `Spatial2DUnit` (on-the-fly `im2col`, dilated, `DWConv`, `Pool`)
│   ├── transpose.py                        # `TileTransposeUnit` (dynamic `BMM_DYN` & `TRANSPOSE_2D`)
│   ├── norm_reduce.py                      # `NormReduceEngine` (`LayerNorm`, `RMSNorm`, `Row-Softmax`)
│   ├── unpack.py                           # `WeightUnpacker` (`W4A8` `128 MAC/cyc` 2x-K + `GROUP_QUANT`)
│   ├── cmd_ring.py                         # `CommandRing` 64B burst descriptor ring & 2-cyc auto-dispatch
│   └── engine.py                           # Top-level `TileEngine` matrix FSM & CSRs
├── frontend/                               # High-bandwidth memory movers
│   └── dma.py                              # 2D strided `TensorDMA` (`LiteDRAMNativePort` / Wishbone)
├── software/                               # Bare-metal C99 runtime, scheduler & PCIe boot ROM
│   ├── include/                            # C99 runtime ABI, HAL & scheduler headers
│   ├── src/                                # Graph executor, HW tile dispatchers, CPU fallback ops & HALs
│   └── pcie_boot_rom/                      # Freestanding RV32 PCIe DDR2 calibration & CommandRing v2 self-test ROM
├── driver/                                 # Unified C driver & hardware backends
├── demo/                                   # Multi-platform demos & `litenpu_demo_suite`
├── soc/                                    # LiteX SoC integration wrapper
│   └── integration.py                      # `LiteNPUCore` CSRs, interrupts & `add_litenpu(soc)`
├── targets/                                # Board-specific LiteX SoC targets (coupled ONLY via --output-dir)
│   ├── xc7k70t_litenpu.py                  # HyVision XC7K70T-FBG676-1 32-bit DDR2 NativePort target
│   ├── xc7k70t_litenpu_baremetal.py        # HyVision XC7K70T bare-metal CommandRing SoC target
│   ├── xc7k70t_litenpu_pcie.py             # HyVision XC7K70T PCIe DMA/MMIO bridge target
│   ├── xc7k70t_litenpu_riscv_linux.py      # HyVision XC7K70T Linux-capable RISC-V SoC target
│   └── zynq_litenpu_axi.py                 # Zynq PS/PL AXI integration target
├── deploy/                                 # Hardware build, bundler & UART/JTAG transport scripts
│   ├── build_hw.py                         # [File 1] `python3 deploy/build_hw.py`
│   ├── bundle.py                           # [File 2] `python3 deploy/bundle.py`
│   └── transport.py                        # `python3 deploy/transport.py` (SFL + live `LXSL` UART protocol)
├── bench/                                  # Modular cross-platform accuracy, profiler & roofline suite (`bench/README.md`)
│   ├── README.md                           # `bench/` subpackage architecture, Level 1–3 model zoo & CLI guide
│   ├── run_hw_test.py                      # [File 3] `python3 bench/run_hw_test.py`
│   ├── analyze_bottlenecks.py              # Comprehensive silicon operator, W4A8, CommandRing A/B & roofline CLI
│   ├── workloads.py                        # Parametric operator, W4A8 scaling & E2E ONNX benchmark builders
│   ├── fixtures/
│   │   └── mnist/                          # Self-contained MNIST trainer -> FP32 & INT8 QDQ ONNX + goldens
│   ├── profiler/                           # `[SCHED]` log parser, linear K-tile fitter & Roofline analyzer
│   ├── bottlenecks/                        # Operator microbenches, W4A8 scaling, CommandRing A/B & ablation suites
│   ├── models/                             # Cached Level 1–3 real trained models & datasets (`build/bench_cache`)
│   └── runners/                            # Unified `emulator`/`c_sw`/`fpga` runner (`python3 bench/runners/cli.py`)
├── doc/                                    # Architecture & operator extensibility design / silicon reports
│   ├── 20261206_operator-extensibility-impl.md
│   └── 20261206_operator-extensibility-final-report.md
└── test/                                   # Canonical unit tests & reusable 0-ULP verification harness (`test/README.md`)
    ├── README.md                           # `test/` vs `bench/` guide, file map & multi-tier CLI/API reference
    ├── verify_harness.py                   # Parameterized multi-tier 0-ULP CLI (`python3 test/verify_harness.py`)
    ├── harness/                            # Reusable `ir`/`emulator`/`c_sw`/`migen_sim`/`xsim`/`fpga` harness
    ├── baremetal_lxsl/firmware/            # Model-agnostic scheduler FW (`litenpu_scheduler_fw.bin`)
    ├── pkg_compiler/                       # Compatibility re-export shim of `litenpu.compiler` for v4 package tests
    ├── c_fixtures/                         # C11 ABI layout checks & mock LiteX headers
    └── test_*.py                           # ABI, Compiler, Core RTL, DMA, C99 Runtime, SoC, v4 & E2E Matrix suites
```

| Subsystem | Role |
|-----------|------|
| `litenpu.compiler` | Parses ONNX QDQ graphs, packs weights to `[ceil(N/TN), ceil(K/TK), TK/SIMD_K, TN, SIMD_K]`, plans static arenas, emits `litenpu_pkg.bin`, and runs `GoldenTileEmulator`. |
| `litenpu.core` | Hardware tile engine (`Unpack -> SIMD MAC -> INT32 Accum -> 64-bit Requant/Act Epilogue`) with cycle and memory-stall telemetry CSRs. |
| `litenpu.frontend` | 2D strided `TensorDMA` binding directly to `LiteDRAMNativePort` (`128-bit` @ 100 MHz on 32-bit DDR2) with write-FIFO drain synchronization. |
| `litenpu.software` | Portable C99 runtime (compiles for both host `gcc` native testing and `riscv64-unknown-elf-gcc` bare-metal), PCIe boot micro-core ROM (`software/pcie_boot_rom/`), and `LXSL` scheduler firmware builder (`test/baremetal_lxsl/firmware/`). |
| `litenpu.driver` | Unified C driver, command builder, and hardware backends (`baremetal`, `pcie`, `zynq`, `riscv_linux`, `mock`). |
| `litenpu.demo` | Multi-platform demo runners and shared `litenpu_demo_suite`. |
| `litenpu.soc` | `LiteNPUCore` LiteX module & `add_litenpu(soc)` helper exporting hardware geometry CSRs (`csr.csv`). |
| `litenpu.targets` | Pure LiteX board SoC definitions (`xc7k70t_litenpu*.py`, `zynq_litenpu_axi.py`). |
| `litenpu.deploy` | `deploy/build_hw.py`, `deploy/bundle.py`, and `deploy/transport.py` host deployment and live UART control scripts. |
| `litenpu.bench` | `bench/run_hw_test.py` automated FPGA download, 0-ULP verification, live `LXSL` stress test, and GOPS profiler. |
| `test` / `test.harness` | Canonical `unittest` regression gate + reusable multi-scale, multi-distribution, multi-tier (`ir`, `emulator`, `c_sw`, `migen_sim`, `xsim`, `fpga`) 0-ULP verification harness (see [`test/README.md`](./test/README.md)). |

---

## 3. Command-Line Scripts Reference

All tools are invoked directly as standard Python scripts (`python3 <script>.py <arguments>` from the `LiteNPU/` root — no custom console wrapper commands required):

| Script Invocation | Module | Purpose |
|-------------------|--------|---------|
| `python3 compiler/cli.py` | `litenpu.compiler.cli` | Compile a quantized `.onnx` model into `.pkg.bin` (auto-reads hardware capabilities via `--hw-dir <dir>` or explicit `--features <EXPR>`). |
| `python3 deploy/build_hw.py` | `litenpu.deploy.build_hw` | **Stage 1**: Build/collect board gateware (`fpga.bit`, `--features {CNN,SEQ_TF,VIT,FULL,...}`), LiteX `bios.bin`, `litenpu_scheduler_fw.bin` (`--sched-debug {info,profile,silent}`), and `hw_manifest.json`. |
| `python3 deploy/bundle.py` | `litenpu.deploy.bundle` | **Stage 2**: Pack hardware artifacts + `.onnx`/`.pkg.bin` models (+ optional initial inputs) into a bootable bundle (`boot.json`, `job_table.bin`, `payload.bin`). |
| `python3 deploy/transport.py` | `litenpu.deploy.transport` | Upload bundles via BIOS `serialboot`, inspect live scheduler `status`, read/write DDR (`read-mem`), `reboot`, or print manual helper `commands`. |
| `python3 bench/run_hw_test.py` | `litenpu.bench.run_hw_test` | **Stage 3**: Program FPGA, boot bundle, verify 0-ULP bit-exactness vs `GoldenTileEmulator`, test dynamic `LXSL` jobs, and record GOPS telemetry. |
| `python3 bench/analyze_bottlenecks.py` | `litenpu.bench.analyze_bottlenecks` | Run multi-bitstream operator speedups, `W4A8` vs `W8A8` scaling, `CommandRing` ON vs OFF A/B comparison, and roofline profiling (`--suite {step10,models,cmd_ring_ab,legacy}`). |
| `python3 bench/runners/cli.py` | `litenpu.bench.runners.cli` | Unified cross-backend (`emulator,c_sw,fpga`) Level 1–3 real model accuracy (Top-1 / IoU / Cosine vs FP32) + Roofline GOPS runner (see [`bench/README.md`](./bench/README.md)). |
| `python3 test/verify_harness.py` | `test.harness.cli` | Reusable parameterized 0-ULP verification harness across scales, odd dimensions, 6 distributions, `xsim`, and FPGA `--load` (see [`test/README.md`](./test/README.md)). |

---

## 4. DDR Memory Map (`MAIN_RAM` @ `0x40000000`)

Both `deploy/bundle.py` and `litenpu_scheduler_fw.bin` share a deterministic, self-describing DDR layout (while `LiteDRAMNativePort` DMA addresses `dram_offset = cpu_phys_addr - 0x40000000` directly):

| CPU Physical Address | NativePort Offset | Artifact | Contents |
|----------------------|-------------------|----------|----------|
| `0x40000000` | `0x00000000` | `boot.bin` | Persistent RV32 `litenpu_scheduler_fw.bin` code, `.rodata`, `.bss`, stack |
| `0x40040000` | `0x00040000` | `job_table.bin` | JobTable header (`LXJB`), pre-queued boot jobs (`boot_pending`), dynamic job slots |
| `0x40080000` | `0x00080000` | *(runtime arena)* | Default 64B-aligned activation & `im2col` scratchpad arena (`512 KiB` default, auto-grown if needed) |
| `0x40100000` | `0x00100000` | `payload.bin` | Contiguous 64B-aligned `litenpu_pkg.bin` model packages + pre-staged job input/output buffers |

> **Cache Coherency Note**: `LiteDRAMNativePort` bypasses VexRiscv `D-Cache` and LiteX Wishbone `L2 Cache`. The C99 runtime executes `flush_cpu_dcache()` + `flush_l2_cache()` strictly at CPU<->HW graph and fallback boundaries — never inside inner hardware tile loops.

---

## 5. Step-by-Step Usage Guide

### 5.0 Environment Setup & Offline Unit Tests

```sh
# 1. Load environment defaults (Conda Python 3.11 + LiteX + ONNX/ORT + Vivado paths)
source env.sh
# (Optional) Load Vivado 2026.1 into PATH when running FPGA synthesis/bitstream or xsim RTL tests
litenpu_source_vivado

# 2. Run the canonical offline unit test suite (ABI, compiler, Migen/xsim core RTL, DMA, C99 runtime, SoC, E2E matrix)
python3 -m unittest discover -s test -v

# 3. (Optional) Run the reusable multi-scale / multi-distribution / multi-tier 0-ULP harness (see test/README.md)
python3 test/verify_harness.py \
  --tiers ir,emulator,c_sw,xsim \
  --features FULL \
  --work-dir build/harness_run
```

---

### 5.1 Phase A — Build SoC Gateware & Persistent Scheduler Firmware (`targets/` -> `deploy/build_hw.py`)

You can run Stage 0 and Stage 1 as **two explicit steps** or as a **single wrapper command**:

#### Option 1: Explicit Two-Step Build (`targets/<board>.py` -> `python3 deploy/build_hw.py --soc-dir`)
```sh
# Step A1: Elaborate & synthesize the HyVision XC7K70T LiteNPU SoC
python3 targets/xc7k70t_litenpu.py \
  --ddram-width=32 \
  --sys-clk-freq=100e6 \
  --tile-m=16 --tile-n=16 --tile-k=16 \
  --simd-k=8 --lanes-n=8 \
  --build \
  --output-dir build/soc_xc7k70t

# Step A2: Compile persistent RV32 scheduler FW & package hw_manifest.json
python3 deploy/build_hw.py \
  --soc-dir build/soc_xc7k70t \
  --output-dir build/hw_xc7k70t
```

#### Optional: One-Step Target + Firmware Build (`python3 deploy/build_hw.py --target`)
```sh
python3 deploy/build_hw.py \
  --target targets/xc7k70t_litenpu.py \
  --output-dir build/hw_xc7k70t \
  -- --ddram-width=32 --sys-clk-freq=100e6 --tile-m=16 --tile-n=16 --tile-k=16 --simd-k=8 --lanes-n=8
```

#### Optional: Fast Software / BIOS Iteration (Skip Vivado Gateware Re-Synthesis)
When iterating on BIOS or scheduler firmware without changing RTL parameters:
```sh
# Elaborate SoC + compile BIOS & scheduler firmware without running Vivado synthesis:
python3 deploy/build_hw.py \
  --target targets/xc7k70t_litenpu.py \
  --no-compile-gateware \
  --output-dir build/hw_xc7k70t_sw \
  -- --ddram-width=32 --sys-clk-freq=100e6

# Or rebuild scheduler firmware in-place while reusing an existing <output-dir>/soc/gateware/*.bit:
python3 deploy/build_hw.py \
  --target targets/xc7k70t_litenpu.py \
  --reuse-bitstream \
  --sched-debug info \
  --output-dir build/hw_xc7k70t
```

#### Scheduler Debug & Bottleneck Profiling Modes (`--sched-debug` / `LITENPU_SCHED_DEBUG`)
`deploy/build_hw.py` controls the firmware's compile-time `LITENPU_SCHED_DEBUG` macro via `--sched-debug {0,1,2,silent,info,profile}` (enabled at `LITENPU_SCHED_DEBUG_INFO` by default):
- **`LITENPU_SCHED_DEBUG_INFO` (`--sched-debug info` / `1`, *default*)**: Prints lifecycle stage transitions (`ATTACH`/`INIT_TABLE`, `DISPATCH`, `MODEL_INIT`, `INFER`, `DONE`/`ERROR`, `IDLE`, `ENQUEUE`, `REMOVE`, `SET_TABLE`, `REBOOT`), completion progress (`done=X/Y`), fine-grained cycle breakdown (`e2e`, `hw`, `stall%`, `im2col%`, `cpu_op%`, `compact%`, `sync%`, `io`, `mmio`, `tiles`), and automatic bottleneck classification (`bound=HW_COMPUTE | DRAM_STALL | CPU_IM2COL | CPU_FALLBACK | CACHE_SYNC | CPU_COMPACT | CPU_DISPATCH`). UART TX is flushed prior to inference timing so cycle counters remain unperturbed.
- **`LITENPU_SCHED_DEBUG_PROFILE` (`--sched-debug profile` / `2`)**: Adds per-layer execution profiling (`shape`, logical vs. tile-padded `MxNxK` utilization `util%`, per-layer cycles, DMA stalls, `im2col`, compaction, and cache syncs) for pinpointing layer-level bottlenecks.
- **`LITENPU_SCHED_DEBUG_SILENT` (`--sched-debug silent` / `0`)**: Silent mode — compiles out all boot banners and `[SCHED]` console strings for minimal firmware size and pure binary `LXSL` operation.

```sh
# Rebuild scheduler firmware with per-layer bottleneck profiling (`LITENPU_SCHED_DEBUG_PROFILE`):
python3 deploy/build_hw.py --soc-dir build/soc_xc7k70t --sched-debug profile --output-dir build/hw_xc7k70t

# Rebuild scheduler firmware in silent mode (`LITENPU_SCHED_DEBUG_SILENT`):
python3 deploy/build_hw.py --soc-dir build/soc_xc7k70t --sched-debug silent  --output-dir build/hw_xc7k70t
```

Example UART console output (`info` + `profile` layer lines):
```text
[SCHED] stage=ATTACH table=0x40040000 cap=64 pending=2 done=0 fail=0 arena=0x40080000(524288B)
[SCHED] stage=DISPATCH job=1 slot=0 prio=0 seq=0 pkg=0x40100000 pending=2
[SCHED] stage=MODEL_INIT job=1 pkg=0x40100000 bytes=33792 layers=4(hw=2,cpu=2) arena=16384B/524288B tile=16x16x16 init_cyc=18420
[SCHED] stage=INFER job=1 ctx=LOAD layers=4 k_chunk=65536
[SCHED] stage=DONE job=1 slot=0 rc=0(OK) done=1/2 (total_ok=1 fail=0 cancel=0 rem=1) lat=544.2us | cyc: e2e=54420 hw=46100(84.7%) stall=5120(11.1%) im2col=5200(9.6%) cpu_op=1100(2.0%) compact=420(0.8%) sync=1180(2.2%,n=4) io=190 mmio=230 tiles=12 | bound=HW_COMPUTE
[SCHED]   layer[0] op=CONV2D(HW) shape=28x28x1->26x26x8 mnk=676x8x9(pad=688x16x16,util=27.6%) tiles=43 cyc=29400 hw=21200 stall=2800(13.2%) im2col=6900 compact=420 sync=880
[SCHED] stage=IDLE completed=2/2 (ok=2 fail=0 total_ok=2 cancel=0) | sum_cyc: e2e=108840 init=18420 hw=92200(84.7%) stall=10240(11.1%) ... | bound=HW_COMPUTE
```

---

### 5.2 Phase B — Export/Compile ONNX Models & Build Deployment Bundle (`deploy/bundle.py`)

#### Step B1: Generate INT8 QDQ ONNX Models (and Optional Standalone `.pkg.bin`)
```sh
# Train/export reference FP32 + INT8 QDQ MNIST MLP & CNN models + golden vectors
python3 bench/fixtures/mnist/train_export.py --arch mlp --output-dir build/mnist_mlp
python3 bench/fixtures/mnist/train_export.py --arch cnn --output-dir build/mnist_cnn

# (Optional) How to compile a single ONNX model to .pkg.bin (+ C99 header)
python3 compiler/cli.py \
  --model build/mnist_cnn/mnist_cnn_int8_qdq.onnx \
  --output build/mnist_cnn/mnist_cnn.pkg.bin \
  --tile-m 16 --tile-n 16 --tile-k 16 --simd-k 8 --lanes-n 8 --dma-bus-width 128
```

#### Step B2 (Mode 1): Bundle from `--hw-dir` with Pre-Queued Boot Jobs
Packs multiple models + initial test inputs (`boot_pending > 0`) so the board executes them immediately upon boot and then enters the live `LXSL` daemon loop:
```sh
python3 deploy/bundle.py \
  --hw-dir build/hw_xc7k70t \
  --model mlp=build/mnist_mlp/mnist_mlp_int8_qdq.onnx \
  --model cnn=build/mnist_cnn/mnist_cnn_int8_qdq.onnx \
  --input mlp=build/mnist_mlp/mnist_mlp_golden.npz \
  --input cnn=build/mnist_cnn/mnist_cnn_golden.npz \
  --samples 8 \
  --output-dir build/bundle_mnist
```

#### Step B2 (Mode 2): Bundle via Explicit File Paths (Pure Daemon Mode, `boot_pending=0`)
Omitting `--input` stages model weights in DDR and boots directly into `[LITENPU_SCHED_READY]`, waiting for live UART `LXSL` job submissions:
```sh
python3 deploy/bundle.py \
  --bitstream build/hw_xc7k70t/fpga.bit \
  --firmware  build/hw_xc7k70t/litenpu_scheduler_fw.bin \
  --bios      build/hw_xc7k70t/bios.bin \
  --csr-csv   build/hw_xc7k70t/csr.csv \
  --model     cnn=build/mnist_cnn/mnist_cnn.pkg.bin \
  --output-dir build/bundle_daemon
```

---

### 5.3 Phase C — Manual Bring-Up, Live UART Debugging & Automated Benchmarking

#### 1. Manual FPGA Programming + Interactive `litex_term` Serial Boot
Every generated bundle includes a standard `boot.json`, so you can bring up and inspect the board manually with standard LiteX tools:
```sh
# 1. Load bitstream into volatile FPGA SRAM over JTAG (default 6 MHz on digilent_hs2)
openFPGALoader -c digilent_hs2 build/bundle_mnist/fpga.bit

# 2. Attach litex_term with boot.json staged for SFL upload
litex_term /dev/ttyUSB0 --speed 115200 --images build/bundle_mnist/boot.json
```
> **Interactive Prompt Tip**: Once `litex_term` opens, press **Enter** to get the `litex>` BIOS prompt, then type **`serialboot`** and press **Enter** to upload `job_table.bin`, `payload.bin`, and `boot.bin` over UART and jump to `0x40000000`. Press **`Ctrl+C` twice** to exit `litex_term`.
> *(For boards with MicroSD slots, copying the contents of `bundle_mnist/` onto a FAT32 SD card boots the exact same `boot.json` automatically without a host PC.)*

#### 2. Scripted Upload & Live `"LXSL"` UART Debugging (`deploy/transport.py`)
```sh
# Print copy-pasteable helper commands for any bundle or hardware directory
python3 deploy/transport.py commands --dir build/bundle_mnist --port /dev/ttyUSB0

# Program SRAM (optional --load-bitstream) and upload bundle via SFL serialboot (auto-reboots if running)
python3 deploy/transport.py load --bundle build/bundle_mnist --load-bitstream --port /dev/ttyUSB0

# Query live scheduler status, active slots, and completed/failed job counts
python3 deploy/transport.py status --port /dev/ttyUSB0

# Read JobTable or output tensor bytes directly from DDR over live LXSL protocol
python3 deploy/transport.py read-mem --port /dev/ttyUSB0 --addr 0x40040000 --length 128

# Soft-reboot the scheduler back to the LiteX BIOS `litex>` prompt
python3 deploy/transport.py reboot --port /dev/ttyUSB0
```

#### 3. Automated End-to-End Verification & GOPS Benchmarking (`bench/run_hw_test.py`)
```sh
# Verify an existing deployment bundle (0-ULP check + live LXSL dynamic job test + GOPS report)
python3 bench/run_hw_test.py \
  --bundle build/bundle_mnist \
  --load --port /dev/ttyUSB0 \
  --out-json build/bundle_mnist/hw_test_report.json

# Or auto-generate and run the full multi-model benchmark suite directly from --hw-dir
python3 bench/run_hw_test.py \
  --hw-dir build/hw_xc7k70t \
  --work-dir build/bench_run \
  --load --port /dev/ttyUSB0
```

---

## 6. Extending `LiteNPU` to a New FPGA Board (Zero Coupling)

Adding a new LiteX-supported FPGA board requires **zero edits** to `compiler/`, `core/`, `frontend/`, `software/`, `deploy/`, or `bench/`:

1. **Create a LiteX Target Script** (e.g. `targets/my_new_board_litenpu.py`):
   Instantiate your board's `SoCCore` + `LiteDRAM` (or SRAM) and call `add_litenpu(soc)`:
   ```python
   from litenpu.soc import add_litenpu

   # Inside BaseSoC.__init__(...):
   add_litenpu(
       self,
       mode    = "auto",  # Uses LiteDRAMNativePort if `self.sdram` exists, else Wishbone
       tile_m  = 16,
       tile_n  = 16,
       tile_k  = 16,
       simd_k  = 8,
       lanes_n = 8,
   )
   ```
   `add_litenpu(soc)` automatically allocates dedicated `LiteDRAMNativePort` DMA channels (when `soc.sdram` is present), registers CSRs, and exports `LITENPU_TILE_M/N/K`, `SIMD_K`, `LANES_N`, `DMA_BUS_WIDTH`, and `main_ram` geometry into `csr.csv`.
2. **Build Hardware & Scheduler Firmware** into a fresh `--output-dir`:
   ```sh
   python3 deploy/build_hw.py --target targets/my_new_board_litenpu.py --output-dir build/hw_new_board
   ```
3. **Bundle & Test**:
   Pass `--hw-dir build/hw_new_board` directly to `python3 deploy/bundle.py` and `python3 bench/run_hw_test.py`. Models are automatically compiled and tiled to match the new board's `csr.csv` hardware geometry.

---

## 7. Verified Hardware Results (`XC7K70T-FBG676-1` @ `100.0 MHz`)

Verified on **HyVision System `HVS PCIe-OPT01 REV.F`** (`Xilinx Kintex-7 XC7K70T-FBG676-1`: `41,000` LUTs, `82,000` FFs, `135` BRAM36, `240` DSP48E1; Vivado 2026.1, VexRiscv @ `100.0 MHz`, 256 MiB 32-bit DDR2-800 via `128-bit` `LiteDRAMNativePort`, `TM=16, TN=16, TK=16, SIMD_K=8, LANES_N=8`):

### 7.1 Modular `HWFeature` Synthesis & Timing Closure (`100.0 MHz`, `0` Failing Endpoints)

| `--features` Preset | `feature_mask` | Supported DTypes | Slice LUTs (`%`) | Slice FFs (`%`) | BRAM36 / 18 (`%`) | DSP48E1 (`%`) | WNS (ns) | Est. $F_{\max}$ |
|---------------------|:--------------:|------------------|:----------------:|:---------------:|:-----------------:|:-------------:|:--------:|:---------------:|
| **`CORE_BASE`** | `0x00` | `INT8` | `13,325` (`32.5%`) | `7,143` (`8.7%`) | `11 / 8` (`11.1%`) | `116` (`48.3%`) | **`+1.145`** | `112.9 MHz` |
| **`CNN`** *(default)* | `0x03` | `INT8, UINT8` | `22,901` (`55.9%`) | `10,650` (`13.0%`) | `11 / 8` (`11.1%`) | `157` (`65.4%`) | **`+0.761`** | `108.2 MHz` |
| **`SEQ_TF`** | `0x05` | `INT8, UINT8` | `25,577` (`62.4%`) | `11,140` (`13.6%`) | `15 / 9` (`14.4%`) | `171` (`71.3%`) | **`+0.264`** | `102.7 MHz` |
| **`VIT`** | `0x07` | `INT8, UINT8` | `29,250` (`71.3%`) | `12,801` (`15.6%`) | `15 / 9` (`14.4%`) | `189` (`78.8%`) | **`+0.356`** | `103.7 MHz` |
| **`CNN+LOWBIT`** | `0x0B` | `INT8, UINT8, INT4, UINT4` | `29,498` (`72.0%`) | `13,002` (`15.9%`) | `11 / 8` (`11.1%`) | `195` (`81.3%`) | **`+0.321`** | `103.3 MHz` |
| **`FULL`** | `0x0F` | `INT8, UINT8, INT4, UINT4` | `35,054` (`85.5%`) | `14,598` (`17.8%`) | `15 / 9` (`14.4%`) | `227` (`94.6%`) | **`+0.017`** | `100.2 MHz` |

### 7.2 Real-Silicon Accuracy, Throughput & End-to-End Network Speedups
- **Silicon Bit-Exactness**: **`0 ULP` (`max_abs_diff == 0`) across `2,559,676+` checked output bytes** on physical `XC7K70T` silicon vs. `GoldenTileEmulator` & `evaluate_graph_ir` across all 6 bitstreams, 15+ CNN / Transformer / ViT / W4A8 LLM architectures, and 6 input distributions.
- **Peak Compute & Bandwidth**:
  - `W8A8` (`64 MAC/cycle` = `12.80 GOPS` array peak): sustains **`10.93–11.68 GOPS`** on real 32-bit DDR2-800 silicon (`19.31 GOPS` padded on MNIST MLP).
  - `W4A8` (`128 MAC/cycle` = **`25.60 GOPS`** array peak, `32.0` cycles/K-tile in `xsim`, `0.5×` weight footprint): reaches **`13.71–14.43 GOPS`** on real DDR2-800 silicon (**exceeding the `12.80 GOPS` `W8A8` hardware ceiling**) with **`1.85×–1.96×` smaller `.pkg.bin` packages**.
  - `DMA2DOpEngine` (`Concat` / `Slice` / `Pad` / `SWAP_MID`): sustains **`1.28–1.34 GB/s` (`91%–95%` of physical `128-bit` DDR2 NativePort bandwidth)**, **`31×–75×`** faster than VexRiscv CPU `memcpy`.

| Workload / Architecture | Baseline (`CORE_BASE`) | Target Preset (`--features`) | Target Silicon E2E | End-to-End Speedup | Key Hardware Gain |
|-------------------------|-----------------------:|-----------------------------:|-------------------:|-------------------:|-------------------|
| `ResNet` Backbone | `30.46 ms` | `CNN` / `FULL` | **`5.56 ms`** | **`5.47×`** | `im2col: 20% -> 0%`, Arena **`3.82×` smaller** |
| `MobileNetV3-SE` | `32.21 ms` | `CNN` / `FULL` | **`4.20 ms`** | **`7.67×`** | HW `DWConv` (`66×`) + SE Broadcast `Mul` (`55×`) + `FUSED_LUT` |
| `YOLOv8-SPPF` Head | `13.03 ms` | `CNN+LOWBIT` | **`4.54 ms`** | **`2.87×`** | HW `MaxPool 3x3` + `Concat` + **`1.46×` smaller pkg** |
| `2-Layer BERT` (`S=37`) | `153.12 ms` | `SEQ_TF` / `FULL` | **`11.40 ms`** | **`13.44×`** | HW `BMM` (`190×`) + `LayerNorm` + `Row-Softmax` (`cpu_op=0%`) |
| `2-Layer LLaMA` (`UINT8`) | `135.02 ms` | `SEQ_TF` / `FULL` | **`11.93 ms`** | **`11.32×`** | HW `RMSNorm` + `SwiGLU` + `BMM` (`cpu_op=0%`) |
| `ViT-Tiny` (`S=50` CLS) | `98.89 ms` | `VIT` / `FULL` | **`10.79 ms`** | **`9.16×`** | Patch-Conv + non-aligned `S=50` HW `Norm/Softmax/BMM` |
| `MobileViT-PSA` Hybrid | `110.49 ms` | `VIT` / `FULL` | **`9.92 ms`** | **`11.14×`** | Simultaneous `POINTWISE + SPATIAL2D + TRANSFORMER`, Arena **`3.47×` smaller** |
| `W4A8 LLM Block` (`M=29`) | `123.33 ms` | `FULL` (`W4A8`) | **`8.86 ms`** | **`13.93×`** | `MatMulNBits` 2× W4A8 + `RMSNorm` + `BMM`, Pkg **`1.63×` smaller** |

For full per-submodule LUT/DSP breakdowns, operator microbenchmarks, and roofline analyses, see [`doc/20261206_operator-extensibility-final-report.md`](./doc/20261206_operator-extensibility-final-report.md) and [`doc/20261206_operator-extensibility-impl.md`](./doc/20261206_operator-extensibility-impl.md).

---

## 8. License

Released under the permissive **BSD-2-Clause License** (matching the LiteX ecosystem). See [`LICENSE`](./LICENSE) for full terms.
