# AGENTS.md — `LiteXNN` Guide

`LiteXNN` (`litexnn`) is an open-source, single-maintainer-friendly FPGA neural network deployment library built on the **LiteX** framework. It compiles quantized **ONNX** models (starting with **INT8 QDQ**, architected to extend cleanly to `UINT8`, `INT4/W4A8`, `INT16`, `FP16`/`BF16`) into a dynamic schedule + packed weights bundle (`litexnn_pkg.bin`) executed by a **VexRiscv soft-core + Migen/LiteX Hardware Tile Engine** without re-synthesizing FPGA bitstreams per model.

---

## 1. Environment & Toolchain Map

| Item | Path / Version | Notes |
|------|----------------|-------|
| Project root | `/root/workspace/fpga/litex_test/litexNN` | Editable Python package `litexnn` mapped directly to `.` (`package_dir={"litexnn": "."}`) — **no redundant inner `litexnn/` directory** |
| Parent board repo | `/root/workspace/fpga/litex_test` | Custom `boards.platforms` & `boards.targets` (`xc7k70t_hyvision_pcie_opt01`, `xc7a50t_i9plus_baseboard`) |
| Conda Python | `/root/conda_envs/litexR1/bin/python3` (`3.11.18`) | **Always** use this interpreter; prepend `/root/conda_envs/litexR1/bin` to `PATH` when building LiteX BIOS/firmware |
| ML / ONNX stack | `numpy 2.4.6`, `onnx 1.23.2`, `onnxruntime 1.32.0` | Installed in `litexR1`; pass `skip_symbolic_shape=True` to `quant_pre_process()`, and use `ORT_DISABLE_ALL` when evaluating QDQ reference models (avoids an `onnxruntime 1.32.0` x86 fused-QGemm bug on `ActivationSymmetric=True` + `per_channel=True`) |
| LiteX ecosystem | `/root/workspace/fpga/litex_repo` -> `/root/conda_envs/litexR1/git_repo/` | Editable installs of `migen`, `litex`, `litex-boards`, `litedram`, `litespi`, `litesdcard`, `litescope`, `litedsp`, `litepcie`, `liteeth` |
| Vivado & `xsim` | `/root/workspace/fpga/storage_500G/Vivado/2026.1/Vivado/settings64.sh` | Synthesis, implementation, bitstream gen, and `xvlog`/`xelab`/`xsim` RTL simulation (GOLD license at `/root/.Xilinx/Xlnx_2026_1.lic`) |
| RISC-V GCC | `/usr/bin/riscv64-unknown-elf-gcc` (`14.2.0`) | Compiles LiteX BIOS and bare-metal `litexnn` C99 runtime |
| Host GCC | `/usr/bin/gcc` | Compiles C99 runtime with software-emulated Tile HAL for fast native bit-exact verification |
| JTAG & Serial | `/usr/bin/openFPGALoader` (`v0.13.1`), `/dev/ttyUSB0` (FT232 `0403:6001`) | `openFPGALoader -c digilent_hs2` (default 6 MHz) for `--load`; external USB-UART `/dev/ttyUSB0` (`--uart-name=serial`, 115200) or `jtag_uart` (`openocd_xc7_ft232.cfg`) |
| Primary FPGA board | HyVision `HVS PCIe-OPT01 REV.F` (`XC7K70T-FBG676-1`) | 240 DSP48E1, 135 BRAM36 (4.86 Mb), 256 MiB 32-bit DDR2 (`128-bit` NativePort @ 100 MHz = 1.41 GB/s measured), 8 MiB SPI Flash, JTAG + J7 UART (`/dev/ttyUSB0`). **No onboard SD card slot.** |
| Secondary FPGA board | ColorLight `i9+` + Baseboard v1.0 (`XC7A50T-FGG484-1`) | 120 DSP48E1, 75 BRAM36, 8 MiB SDRAM, 16 MiB SPI Flash, CH340 USB-C UART, **MicroSD (`sdcard`/`spisdcard`)**, Dual GbE |
| Missing optional tools | `verilator`, `yosys`, `pytest`, `torch` | Do **not** rely on them; use `python3 -m unittest`, `migen.sim.run_simulation`, and Vivado `xsim` |
| Temp build / test dir | `/tmp/opencode/litexnn/` | **Always** redirect `--output-dir` and generated test/model artifacts here to keep `litexNN/` clean |

---

## 2. Project Objective & Core Design Principles (v2)

1. **Overlay Architecture ("Fixed Tile Engine + Dynamic Model Package")**:
   - Hardware implements a parameterizable, high-density **Output-Stationary GEMM/Conv Tile Engine** (`Unpack -> SIMD MAC Array -> INT32 Accumulator -> Requant/Activation Epilogue`) with burst DMA.
   - Changing model topology, layer sizes, or weights **only regenerates `litexnn_pkg.bin`**, never the FPGA bitstream.
2. **Control Flow in Soft-Core (C), Dataflow Math in Hardware (Migen/LiteX)**:
   - **VexRiscv C runtime** owns package loading, CRC32 & `HW_CAPS` verification, topological graph execution, output-tile address calculation, `NHWC im2col` lowering, cache maintenance, and non-MAC fallback ops (`MaxPool`, `AveragePool`, `GlobalAveragePool`, `Flatten`, `Reshape`, `Add`, `Softmax`, `ArgMax`).
   - **FPGA Tile Engine** owns the entire inner $K$-reduction loop over `[TM, TN]` output tiles, INT32 accumulation, per-channel/per-tensor 64-bit fixed-point requantization, clamping/ReLU, and strided burst DDR read/write.
3. **Standard ONNX INT8 First, Multi-Format Extensible by Construction**:
   - **Tier 1 (Initial Target)**: Standard ONNX **QDQ INT8** (`QuantFormat.QDQ`, `INT8` activations symmetric or asymmetric + symmetric `INT8` weights per-tensor or per-channel, `INT32` bias & accumulation). Zero-point cross terms $-zp_x \sum_k w_{n,k}$ are folded offline into `effective_bias_i32[n]`.
   - **Built-in Extension Seams**: Explicit `DType` (`INT8`, `UINT8`, `INT16`, `INT32`, `INT4`, `UINT4`, `FP16`, `BF16`, `FP32`), `QuantScheme`, and `ActType` across Python IR, 64-byte binary `LayerDesc` ABI, `HW_CAPS` CSR handshake, and decoupled stream stages (`UnpackAdapter -> PEArray -> Epilogue`).
4. **High-Bandwidth Memory Access Discipline (`example_custom_ip_dma.py`)**:
   - **Never** attach production tensor DMA solely to 32-bit Wishbone (`~40–80 MiB/s`). In DDR SoCs, allocate dedicated `LiteDRAMNativePort`s via `self.sdram.crossbar.get_port()` (`128-bit` on 32-bit DDR2 @ 100 MHz -> `~1.35 GiB/s` measured) with `fifo_depth >= 32` on `LiteDRAMDMAReader` and `fifo_buffered=False` on `LiteDRAMDMAWriter`.
   - **Native Port Base Offset**: CPU Wishbone sees `MAIN_RAM` at `0x40000000`, whereas `LiteDRAMNativePort` starts at byte offset `0x00000000` (`dram_offset = cpu_phys_addr - MAIN_RAM_BASE`). Wait for both command done AND write-FIFO drain (`~writer.fifo.source.valid`) before signaling tile `done`.
   - **Dual-Cache Coherency**: Native ports bypass both VexRiscv `D-Cache` and LiteX Wishbone `L2 Cache`. Software calls `flush_cpu_dcache()` + `flush_l2_cache()` **only at CPU<->HW graph/fallback boundaries**, never inside inner tile loops.
   - `TensorDMA` (`frontend/dma.py`) provides both `LiteDRAMNativePort` (FPGA DDR) and `Wishbone` (unit sim & SRAM SoCs) backends behind an identical stream contract.
5. **Board-Agnostic Model Loading (`ModelSource`)**:
   - Single 64B-aligned self-contained bundle `litexnn_pkg.bin` loadable via: `EMBEDDED_C_ARRAY` (0), `HOST_UPLOAD` (1), `SPI_FLASH_MMAP` (2), `SDCARD_FAT32` (3), or `SERIAL_UART` (4: BIOS `serialboot` or framed `LXSL` runtime hot-load).
6. **Multi-Tile Scheduling & Multi-Engine Scaling (`doc/ONNX-LiteX-FPGA-v2.md` §3.6)**:
   - Supports **Temporal Multi-Tile Scheduling** (`(m_tile, n_tile)` output-stationary grid, `accum_init`/`accum_out` multi-$K$ chunk lock) and scales cleanly to **Spatial Multi-Tile Clusters** (`CAPS1[7:0] = NUM_ENGINES`, `N-Split` / `M-Split` without cross-core `K-Split`).

---

## 3. Open-Source Ecosystem Decisions (Stage-by-Stage)

| Pipeline Stage | Candidate Open-Source Tools | Decision in `LiteXNN` | Rationale |
|----------------|-----------------------------|-----------------------|-----------|
| Demo Training & Export | `numpy` + `onnx.helper` vs `PyTorch` | **Use `numpy` + `onnx`** (keep `PyTorch` optional) | Zero-download, deterministic ~2s CPU training in `litexR1` without 2 GB PyTorch dependency; still accepts any PyTorch-exported `.onnx` |
| Pre-Quant Fusion & Shape Inference | `onnx.shape_inference` + `onnxruntime.quantization.shape_inference.quant_pre_process` vs `onnxsim` / `onnx-graphsurgeon` | **Use `onnx` + `quant_pre_process(..., skip_symbolic_shape=True)`** | Already in `onnxruntime`; fuses `Conv+BN` and infers shapes cleanly with zero C++ build friction |
| PTQ INT8 Quantization | `onnxruntime.quantization.quantize_static` (`QuantFormat.QDQ`) vs `QOperator` / `Brevitas` | **Use `quantize_static` (`QuantFormat.QDQ`, `WeightSymmetric=True`)** | Standard `ai.onnx` ops (`QuantizeLinear`/`DequantizeLinear`/`Conv`/`Gemm`); avoids deprecated `com.microsoft::QGemm`; directly compatible with PyTorch PT2E & Brevitas QDQ |
| Graph Lowering & Packing | Custom `litexnn.compiler` (~800 LOC Python) vs `Apache TVM/VTA` / `FINN` / `hls4ml` | **Build lightweight `litexnn.compiler`** (inspired by VTA & TFLite Micro) | FINN/hls4ml re-synthesize HLS per model; TVM adds massive C++ maintenance overhead. A compact Python compiler gives 100% transparency & bit-exactness |
| Integer Requantization Math | TFLite Micro / CMSIS-NN `MultiplyByQuantizedMultiplier` (`mult_i32` + rounding right-shift) | **Adopt exact fixed-point multiplier convention** | Handles arbitrary real ONNX scales $M = \frac{S_x S_w}{S_y}$ accurately (unlike naive power-of-2 bit shifts) and guarantees 0-ULP match across Python, C, and RTL |
| Hardware Bus / DMA / Debug | `LiteDRAM`, `LiteSPI`, `LiteSDCard`, `LiteScope`, `WishboneDMAReader/Writer` | **Reuse upstream LiteX cores directly** | Follows LiteX `architectural_style.md`: never duplicate bus/DMA/storage infrastructure |

---

## 4. Clean LiteX-Style Repository Layout (Flat Root Package)

Because the repository folder is already `litexNN/` (inside `litex_test/`), `setup.py` maps package `litexnn` directly to `.` (`package_dir={"litexnn": "."}`), avoiding a redundant `litexNN/litexnn/` nesting while preserving clean `from litexnn.<subpkg> import ...` imports everywhere:

```text
litexNN/                                    # Package root (`import litexnn`)
├── AGENTS.md                               # Agent & developer reference (this file)
├── README.md                               # Project overview & quickstart commands
├── LICENSE                                 # BSD-2-Clause
├── pyproject.toml                          # Setuptools build config
├── setup.py                                # Flat package mapping (`package_dir={"litexnn": "."}`) + CLI
├── __init__.py                             # Top-level exports (`litexnn`)
├── common.py                               # Shared DType/OpType/ActType enums, 64B ABI structs, fixed-point math
├── example_custom_ip_dma.py                # Standalone LiteDRAM NativePort high-speed DMA reference
├── doc/
│   ├── ONNX-LiteX-FPGA.docx                # Original v1 draft (keep intact)
│   ├── ONNX-LiteX-FPGA-v2.md               # Refined v2 architecture & unit verification spec
│   └── ONNX-LiteX-FPGA-v2.docx             # Word (.docx) edition of v2 design spec
├── compiler/                               # [U1-U3] `litexnn.compiler`: ONNX QDQ -> IR -> lowering -> pkg -> emulator
│   ├── __init__.py
│   ├── ir.py                               # Typed GraphIR, LayerIR, TensorIR
│   ├── frontend_onnx.py                    # ONNX QDQ pattern extractor, NCHW->NHWC, zero-point folding
│   ├── lowering.py                         # Tile padding (TM, TN, TK), weight packing, liveness arena planner
│   ├── packer.py                           # Binary `litexnn_pkg.bin` + C header (`model_pkg.h`) serializer
│   ├── emulator.py                         # 100% bit-exact Golden Tile Emulator (sole truth for RTL & C)
│   └── cli.py                              # `litexnn_compile` CLI glue
├── core/                                   # [U4] `litexnn.core`: Portable Migen/LiteX compute datapath (bus-independent)
│   ├── __init__.py
│   ├── pe.py                               # Parameterizable `SIMD_K x LANES_N` INT8xINT8->INT32 MAC array
│   ├── accum.py                            # On-chip `[TM, TN]` INT32 tile accumulator
│   ├── epilogue.py                         # 64-bit fixed-point requantization + effective_bias + clamp/ReLU
│   └── engine.py                           # TileEngine CSR bank, K-loop FSM & performance counters
├── frontend/                               # [U5] `litexnn.frontend`: Memory bus & burst DMA stream adapters
│   ├── __init__.py
│   └── dma.py                              # Strided 2D `TensorDMA` (`LiteDRAMNativePort` + `Wishbone` backends)
├── software/                               # [U6] `litexnn.software`: VexRiscv bare-metal C99 runtime, scheduler & FW
│   ├── __init__.py                         # Python helper locating C paths & building `litexnn_scheduler_fw.bin`
│   ├── include/
│   │   ├── litexnn_abi.h                   # 64B binary package/layer/job structs (`_Static_assert` checked)
│   │   ├── litexnn_hal.h                   # Pluggable Tile + Scheduler CSR HAL (Host SW vs LiteX CSR + Cache)
│   │   ├── litexnn_runtime.h               # Public graph runtime API (`litexnn_init`, `litexnn_run`, loaders)
│   │   └── litexnn_scheduler.h             # Persistent job-table scheduler & framed `LXSL` control server API
│   ├── src/
│   │   ├── litexnn_runtime.c               # CRC32, HW_CAPS check, topological graph & tile scheduler
│   │   ├── litexnn_scheduler.c             # Persistent `sched_pending` poller, dynamic job add/cancel, ctx cache
│   │   ├── litexnn_ops_cpu.c               # C99 `im2col_nhwc`, `MaxPool2D`, `AvgPool2D`, `Flatten`, `ArgMax`
│   │   ├── litexnn_loader.c                # `EMBEDDED_C_ARRAY`, `SERIAL_UART` (`LXSL`), `SPI_FLASH`, `HOST_UPLOAD`
│   │   ├── litexnn_hal_sw.c                # Host GCC bit-exact software Tile + Scheduler CSR backend
│   │   └── litexnn_hal_litex.c             # Bare-metal LiteX CSR + `flush_cpu_dcache`/`flush_l2_cache` backend
│   └── firmware/                           # Standalone model-agnostic persistent RV32 scheduler firmware
│       ├── Makefile
│       ├── linker.ld
│       └── main.c
├── soc/                                    # [U7] `litexnn.soc`: LiteX SoC integration wrapper
│   ├── __init__.py
│   └── integration.py                      # `LiteXNNCore` (`TileEngine` + `TensorDMA` + `SchedulerCSR`) & `add_litexnn`
├── examples/
│   └── mnist_int8/                         # [U0] Self-contained MNIST training -> FP32 & INT8 QDQ ONNX + golden vectors
├── bench/                                  # [U7] Board target, DDR staging loader & hardware test runner
│   ├── __init__.py
│   ├── xc7k70t_litexnn.py                  # LiteXNN SoC target for HyVision XC7K70T (DDR2 NativePort + UART/JTAG)
│   ├── loader.py                           # Multi-segment BIOS `serialboot`, SDCard `boot.json` & `LXSLClient`
│   └── run_hw_test.py                      # Stages models/jobs into DDR & verifies live scheduler execution on FPGA
└── test/                                   # Automated unit tests (`python3 -m unittest discover -s test -v`)
```

---

## 5. Verifiable Units Contracts (`U0` – `U7`)

Each unit is independently testable and locked together by bit-exact invariants:

- **`U0` — Self-Contained ONNX Model & Golden Vector Generator (`examples/mnist_int8/`)**:
  Trains MLP & Conv+BN+MaxPool digit classifiers offline, exports FP32 & INT8 QDQ `.onnx`, verifies `Conv+BN` fusion and accuracy with `onnxruntime`, and emits `golden.npz`.
- **`U1` — ONNX QDQ Graph Extractor & Canonical IR (`compiler/{ir,frontend_onnx}.py`)**:
  Parses QDQ `.onnx` into `GraphIR`, converts NCHW -> NHWC (`spatial_pad = zp_x`, `channel_pad = 0`), folds $-zp_x \sum_k w_{n,k}$ into `effective_bias_i32[n]`, and decomposes $M_n = \frac{S_x S_{w,n}}{S_y}$ into `(mult_i32[n], rshift_u8[n])`. Tested against `onnxruntime` (`<= 1 ULP` per layer, `>= 99%` top-1 agreement).
- **`U2` — Tile Lowering, Weight Packing & Binary Bundle (`compiler/{lowering,packer}.py`)**:
  Pads dimensions to `(TM, TN, TK)`, packs weights in hardware burst order `[N/TN, K/SIMD_K, TN, SIMD_K]`, plans non-overlapping static `arena` offsets, and emits `litexnn_pkg.bin` + optional C header. Tested via round-trip unpack, 64B alignment, liveness non-overlap, and CRC32 checks.
- **`U3` — Bit-Exact Python Golden Tile Emulator (`compiler/emulator.py`)**:
  Executes **only** `litexnn_pkg.bin` + input tensor using exact `[TM, TN]` tiled INT8 MAC -> INT32 accum -> 64-bit fixed-point requant -> clamp math, and exports single-tile/single-layer test vectors. Serves as the **0-ULP bit-exact golden reference** for `U4`, `U5`, `U6`, and `U7`.
- **`U4` — Hardware Compute Datapath (`core/{pe,accum,epilogue,engine}.py`)**:
  Bus-agnostic `LiteXModule` implementing `SIMD_K x LANES_N` signed INT8 MACs, `[TM, TN]` INT32 accumulator, 64-bit requantization epilogue, and Tile Engine CSR/FSM. Verified via `migen.sim` (and optional Vivado `xsim`) to be **100% bit-exact** with `U3` across multi-chunk $K$, negative zero-points, and stream backpressure.
- **`U5` — Strided `TensorDMA` Subsystem (`frontend/dma.py`)**:
  2D row-strided burst reader/writer supporting both `LiteDRAMNativePort` (following `example_custom_ip_dma.py` golden rules) and `Wishbone` backends. Verified in `migen.sim` with realistic DRAM latency/backpressure + `U4` engine against `U3` full-layer memory images (`100% bit-exact`).
- **`U6` — Bare-Metal C99 Runtime, Loader & CPU Fallbacks (`software/`)**:
  Zero-malloc C99 runtime reading `litexnn_pkg.bin`, checking `HW_CAPS` & CRC32, running `NHWC im2col` + fallback ops (`MaxPool2D`, `Flatten`, `ArgMax`), and dispatching tiles through `litexnn_hal.h`. Verified natively via host `gcc` (`100% bit-exact` with `U3` on MLP & CNN) and cross-compiled cleanly with `riscv64-unknown-elf-gcc`.
- **`U7` — Full LiteX SoC Integration & XC7K70T Hardware Verification (`soc/`, `bench/`)**:
  `LiteXNNCore` + `add_litexnn(soc)` integrated into `bench/xc7k70t_litexnn.py`. Verified via LiteX gateware+BIOS elaboration, Vivado 2026.1 synthesis/timing closure at 100 MHz, volatile SRAM load (`openFPGALoader -c digilent_hs2`), and live MNIST INT8 inference on the connected `XC7K70T` FPGA board (`100% bit-exact` with `U3`).

---

## 6. Coding Style & Guardrails

1. **LiteX Style** (`/root/workspace/fpga/litex_repo/litex/doc/{coding_style.md,architectural_style.md}`):
   - BSD-2-Clause header, `# Section ---` banners, `# # #` separator inside `LiteXModule.__init__`, named `CSRField` descriptions, explicit bit-widths on sums/shifts/products, and zero combinational `sink.ready <- sink.valid` loops.
2. **Test Runner**:
   ```sh
   /root/conda_envs/litexR1/bin/python3 -m unittest discover -s test -v
   ```
3. **Workspace Hygiene**: Never leave generated `.onnx`, `.bin`, `build/`, or Vivado logs in `litexNN/`; write all test and build artifacts under `/tmp/opencode/litexnn/`.
4. **Hardware Safety**: Never modify `/root/workspace/fpga/litex_repo` or `/root/workspace/fpga/litex_test/boards/`; never write SPI flash (`--flash`) unless explicitly requested — always use volatile SRAM `--load`.
