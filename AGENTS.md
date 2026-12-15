# AGENTS.md — `LiteNPU` Guide

`LiteNPU` (`litenpu`) is an open-source, single-maintainer-friendly FPGA neural network deployment library built on the **LiteX** framework. It compiles quantized **ONNX** models (**`INT8` & `UINT8` QDQ / QAT** plus **`W4A8` `INT4`/`UINT4` Per-Channel & Group-Quant / `MatMulNBits`**) into a dynamic schedule + packed weights bundle (`litenpu_pkg.bin`) executed by a **VexRiscv soft-core + Modular Migen/LiteX Hardware Tile Engine** (`HWFeature`: `CORE_BASE`, `POINTWISE`, `SPATIAL2D`, `TRANSFORMER`, `LOWBIT`; presets **`CNN`** default, `SEQ_TF`, `VIT`, `FULL`) without re-synthesizing FPGA bitstreams per model.

---

## 1. Environment & Toolchain Map

| Item | Path / Version | Notes |
|------|----------------|-------|
| Project root | `.` (package root) | Editable Python package `litenpu` mapped directly to `.` (`package_dir={"litenpu": "."}`) — **no redundant inner `litenpu/` directory** |
| Parent board repo | `..` (parent workspace directory) | Custom `boards.platforms` & `boards.targets` (`xc7k70t_hyvision_pcie_opt01`, `xc7a50t_i9plus_baseboard`) |
| Python environment | Standard Python on `PATH` (`3.10+`) | LiteX + ONNX + ONNXRuntime; use `common.get_tool_env()` in Python or `source env.sh` (loads optional `.env.local`) |
| ML / ONNX stack | `numpy 2.4.6`, `onnx 1.23.2`, `onnxruntime 1.32.0` | Pass `skip_symbolic_shape=True` to `quant_pre_process()`, and use `ORT_DISABLE_ALL` when evaluating QDQ reference models (avoids an `onnxruntime 1.32.0` x86 fused-QGemm bug on `ActivationSymmetric=True` + `per_channel=True`) |
| LiteX ecosystem | Upstream LiteX on `PATH` / Python site-packages | Installs of `migen`, `litex`, `litex-boards`, `litedram`, `litespi`, `litesdcard`, `litescope`, `litedsp`, `litepcie`, `liteeth` |
| Vivado & `xsim` | `vivado` on `PATH` / `LITEX_ENV_VIVADO` | Upstream LiteX standard `LITEX_ENV_VIVADO` or `vivado` on `PATH` (`litenpu_source_vivado` in `env.sh`); synthesis, implementation, bitstream gen, and `xvlog`/`xelab`/`xsim` RTL simulation |
| RISC-V GCC | `riscv64-unknown-elf-gcc` (via `PATH`) | Compiles LiteX BIOS and bare-metal `litenpu` C99 runtime |
| Host GCC | `gcc` (via `PATH` / `CC`) | Compiles C99 runtime with software-emulated Tile HAL for fast native bit-exact verification |
| JTAG & Serial | `openFPGALoader` (via `PATH`), USB-UART (e.g. `<serial-device>` / `$UART_PORT`) | `openFPGALoader -c digilent_hs2` (default 6 MHz) for `--load`; external USB-UART (`--uart-name=serial`, 115200) or `jtag_uart` (`openocd_xc7_ft232.cfg`) |
| Primary FPGA board | HyVision `HVS PCIe-OPT01 REV.F` (`XC7K70T-FBG676-1`) | 240 DSP48E1, 135 BRAM36 (4.86 Mb), 256 MiB 32-bit DDR2 (`128-bit` NativePort @ 100 MHz = 1.41 GB/s measured), 8 MiB SPI Flash, JTAG + J7 UART. **No onboard SD card slot.** |
| Secondary FPGA board | ColorLight `i9+` + Baseboard v1.0 (`XC7A50T-FGG484-1`) | 120 DSP48E1, 75 BRAM36, 8 MiB SDRAM, 16 MiB SPI Flash, CH340 USB-C UART, **MicroSD (`sdcard`/`spisdcard`)**, Dual GbE |
| Third FPGA board | AliExpress RK-XCKU5P (`XCKU5P-FFVB676-2-I`) | 1824 DSP48E2, 480 BRAM36 + 64 URAM, 2 GiB 32-bit DDR4 (256-bit NativePort), 64 MiB SPI Flash (MX25U51245G), microSD, RGMII GbE, PCIe Gen3 x4, FT2232 JTAG (`openFPGALoader -c ft2232`), serial UART; platform from litex-boards `aliexpress_rk_xcku5p` |
| Missing optional tools | `verilator`, `yosys`, `pytest`, `torch` | Do **not** rely on them; use `python3 -m unittest`, `migen.sim.run_simulation`, and Vivado `xsim` |
| Build / cache / test dir | `build/` (`$LITENPU_BUILD_DIR`, default `"build"`) | **Always** redirect `--output-dir`, `--work-dir`, and generated test/model artifacts under `build/` (via `common.get_build_dir()`) to keep the repo clean |

---

## 2. Project Objective & Core Design Principles (v2)

1. **Overlay Architecture ("Fixed Tile Engine + Dynamic Model Package")**:
   - Hardware implements a parameterizable, high-density **Output-Stationary GEMM/Conv Tile Engine** (`Unpack -> SIMD MAC Array -> INT32 Accumulator -> Requant/Activation Epilogue`) with burst DMA.
   - Changing model topology, layer sizes, or weights **only regenerates `litenpu_pkg.bin`**, never the FPGA bitstream.
2. **Control Flow in Soft-Core (C), Dataflow Math in Hardware (Migen/LiteX)**:
   - **Single Source of Truth (`HWFeature` in `common.py` & `load_hw_config_from_dir()`)**: Hardware capabilities are controlled via `--features <EXPR>` (default `CNN = POINTWISE | SPATIAL2D`, plus `CORE_BASE`, `SEQ_TF`, `VIT`, `CNN+LOWBIT`, `FULL`), exported into `csr.csv` / `hw_manifest.json` (`LITENPU_FEATURE_MASK`), exposed in silicon via `feature_mask` CSR, and verified against `PackageHeader.required_features` (`LITENPU_ERR_HW_CAPS_MISMATCH` on incompatible bitstreams).
   - **VexRiscv C runtime** owns package loading, CRC32 & `HW_CAPS` verification, topological graph execution, tile address calculation, cache maintenance, and bit-exact CPU fallbacks whenever optional `HWFeature` blocks are synthesized out.
   - **FPGA Tile Engine (`core/`)** combines a shared compute pipeline (`SIMDPEArray` + `WeightUnpacker` `128 MAC/cycle` 2× `W4A8` + `TileAccumulator` + 8× 64-bit `RequantEpilogue` + `256B` `FUSED_LUT` + `Spatial2DUnit` + `TileTransposeUnit`) with isolated peer streaming sub-engines behind `DMAStreamMux` (`DMA2DOpEngine` for `Concat/Slice/Pad/ResizeNearest` and `NormReduceEngine` for `LayerNorm/RMSNorm/Row-Softmax`), paired with a parameterized synchronous Block RAM `OnChipArenaScratchpad` (`--onchip-arena-kb`, `0x80000000` DMA bit) and optional asynchronous high-frequency `cd_npu` (`--npu-clk-freq`, `_EngineCDCBridge` + `LiteDRAMNativePortCDC`).
3. **Decoupled Three-Stage Deployment Pipeline (`targets/` -> `deploy/` -> `bench/`)**:
   - **Board SoC Targets (`targets/`)**: Pure LiteX SoC definitions (`xc7k70t_litenpu.py`, `xc7k70t_litenpu_baremetal.py`, `xc7k70t_litenpu_pcie.py`, `xc7k70t_litenpu_riscv_linux.py`, `rk_xcku5p_litenpu_baremetal.py`, `rk_xcku5p_litenpu_pcie.py`, `rk_xcku5p_litenpu_riscv_linux.py`, `zynq_litenpu_axi.py`, etc.). Downstream code **never `import`s board target files**; the sole interface is the LiteX `--output-dir` (`csr.csv` carries `LITENPU_TILE_M/N/K`, `SIMD_K`, `LANES_N`, `DMA_BUS_WIDTH`, `ONCHIP_ARENA_BYTES`, `NPU_CLK_FREQ`, `xadc` CSRs, `main_ram` base/size, and `build_info.json`).
   - **File 1 — Universal Hardware & Firmware Builder (`deploy/build_hw.py`)**: Runs any board target script (or reuses `--soc-dir`) to generate FPGA bitstream (`fpga.bit`), ROM `bios.bin`, generic persistent scheduler firmware (`litenpu_scheduler_fw.bin`), and `hw_manifest.json`.
   - **File 2 — Deployment Bundle Generator (`deploy/bundle.py`)**: Combines bitstream + scheduler firmware + ONNX/`.pkg.bin` models (+ optional initial inputs/jobs) into a standalone, board-ready directory (`fpga.bit`, `boot.bin`, `job_table.bin`, `payload.bin`, `boot.json` compatible with both `litex_term --serial-boot --images` and FAT32 SDCard boot, `models/*`, `bundle_manifest.json`) and prints copy-pasteable manual debug/UART helper commands (`python3 deploy/transport.py`).
   - **File 3 — Hardware Verification & Performance Runner (`bench/run_hw_test.py`)**: Downloads any deployment bundle to FPGA, parses serial output, checks 0-ULP bit-exactness against `GoldenTileEmulator`, tests live `LXSL` dynamic job operations, and records cycle/stall/GOPS telemetry.
4. **High-Bandwidth Memory Access Discipline**:
   - **Never** attach production tensor DMA solely to 32-bit Wishbone (`~40–80 MiB/s`). In DDR SoCs, allocate dedicated `LiteDRAMNativePort`s via `self.sdram.crossbar.get_port()` (`128-bit` on 32-bit DDR2 @ 100 MHz -> `~1.35 GiB/s` measured) with `fifo_depth >= 32` on `LiteDRAMDMAReader` and `fifo_buffered=False` on `LiteDRAMDMAWriter`.
   - **Native Port Base Offset**: CPU Wishbone sees `MAIN_RAM` at `0x40000000`, whereas `LiteDRAMNativePort` starts at byte offset `0x00000000` (`dram_offset = cpu_phys_addr - MAIN_RAM_BASE`). Wait for both command done AND write-FIFO drain (`~writer.fifo.source.valid`) before signaling tile `done`.
   - **Dual-Cache Coherency**: Native ports bypass both VexRiscv `D-Cache` and LiteX Wishbone `L2 Cache`. Software calls `flush_cpu_dcache()` + `flush_l2_cache()` **only at CPU<->HW graph/fallback boundaries**, never inside inner tile loops.

---

## 3. Clean LiteX-Style Repository Layout (Flat Root Package)

```text
LiteNPU/                                    # Package root (`import litenpu`)
├── AGENTS.md                               # Agent & developer reference (this file)
├── README.md                               # Project overview & quickstart commands
├── LICENSE                                 # BSD-2-Clause
├── env.sh                                  # Default environment variables & `litenpu_source_vivado` helper
├── pyproject.toml                          # Setuptools build config
├── setup.py                                # Flat package mapping (`package_dir={"litenpu": "."}`)
├── __init__.py                             # Top-level exports (`litenpu`)
├── common.py                               # Shared DType/OpType/ActType enums, 64B ABI structs, fixed-point math
├── compiler/                               # [U1-U3] `litenpu.compiler`: ONNX QDQ -> IR -> lowering -> pkg -> emulator
│   ├── __init__.py
│   ├── ir.py
│   ├── frontend_onnx.py                    # ONNX QDQ/QLinear/W4A8 orchestrator & backward-compatible facade
│   ├── onnx_frontend/                      # Modular operator-family ONNX parsers, context & IR evaluator
│   ├── lowering.py                         # Tile blocking, weight packing & `LayerDesc` lowering
│   ├── lowering_passes.py                  # Pre-lowering graph passes, HW predicates & static arena planner
│   ├── packer.py
│   ├── emulator.py
│   └── cli.py                              # Standalone compiler script (`python3 compiler/cli.py`)
├── core/                                   # [U4] `litenpu.core`: Modular Migen/LiteX compute datapath & sub-engines
│   ├── __init__.py
│   ├── pe.py
│   ├── accum.py
│   ├── epilogue.py
│   ├── buffers.py                          # `EpilogueParamBuffer`, `LutTableBuffer`, Ping-Pong & `OutputWordPacker`
│   ├── zp_comp.py                          # `ZeroPointCompensator` (`row_sum_x` & `col_sum_b` ZP correction)
│   ├── subengine.py                        # Shared 2D DMA command helpers & registered `DMAStreamMux`
│   ├── pointwise.py                        # `PointwiseEngine` (`ELEMWISE_ADD/MUL` & standalone `LUT_ACT`)
│   ├── dma_ops.py                          # `DMA2DOpEngine` (`Concat/Slice/Pad/ResizeNearest`)
│   ├── spatial2d.py                        # `Spatial2DUnit` (on-the-fly `im2col`/dilated, `DWConv`, `Pool`)
│   ├── transpose.py                        # `TileTransposeUnit` (dynamic `BMM_DYN` & `TRANSPOSE_2D`)
│   ├── norm_reduce.py                      # `NormReduceEngine` (`LayerNorm`, `RMSNorm`, `Row-Softmax`)
│   ├── unpack.py                           # `WeightUnpacker` (`W4A8` 2x-K `128 MAC/cycle` + `GROUP_QUANT`)
│   ├── cmd_ring.py                         # `CommandRing` 64B burst descriptor ring & 2-cyc auto-dispatch
│   └── engine.py                           # Top-level `TileEngine` matrix FSM & CSRs
├── frontend/                               # [U5] `litenpu.frontend`: 2D strided `TensorDMA`
│   ├── __init__.py
│   └── dma.py
├── software/                               # [U6] `litenpu.software`: deprecated legacy reference C runtime & production PCIe boot ROM
│   ├── __init__.py
│   ├── include/
│   ├── src/                                # DEPRECATED legacy (`litenpu_runtime.c`, `litenpu_hw_dispatch.c`, CPU ops, loader & HALs; Phase 4 migration)
│   └── pcie_boot_rom/                      # Freestanding RV32 PCIe DDR2 calibration & CommandRing v2 self-test ROM (production)
├── firmware/                               # Isolated legacy assets (not part of production packaging)
│   └── legacy_lxsl/firmware/               # LEGACY/DEPRECATED LXSL scheduler firmware (`litenpu_scheduler_fw.bin`; transitional only)
├── driver/                                 # `litenpu.driver`: Unified C driver & hardware backends
├── demo/                                   # `litenpu.demo`: Multi-platform demos & `litenpu_demo_suite`
├── soc/                                    # [U7] `litenpu.soc`: `LiteNPUCore` & `add_litenpu(soc)`
│   ├── __init__.py
│   └── integration.py
├── targets/                                # [U7] Decoupled board-specific LiteX SoC targets (coupled ONLY via `--output-dir`)
│   ├── __init__.py
│   ├── xc7k70t_litenpu.py                  # HyVision XC7K70T DDR2 NativePort SoC target
│   ├── xc7k70t_litenpu_baremetal.py        # HyVision XC7K70T bare-metal CommandRing SoC target
│   ├── xc7k70t_litenpu_pcie.py             # HyVision XC7K70T PCIe DMA/MMIO bridge target
│   ├── xc7k70t_litenpu_riscv_linux.py      # HyVision XC7K70T Linux-capable RISC-V SoC target
│   ├── rk_xcku5p_litenpu_baremetal.py      # AliExpress RK-XCKU5P bare-metal CommandRing SoC target (DDR4)
│   ├── rk_xcku5p_litenpu_pcie.py           # AliExpress RK-XCKU5P PCIe Gen3/Gen2 x4 DMA/MMIO bridge target
│   ├── rk_xcku5p_litenpu_riscv_linux.py    # AliExpress RK-XCKU5P Linux-capable RISC-V SoC target
│   └── zynq_litenpu_axi.py                 # Zynq PS/PL AXI integration target
├── deploy/                                 # [U7] Core FPGA build, deployment bundler & host transport scripts
│   ├── __init__.py
│   ├── build_hw.py                         # [File 1] `python3 deploy/build_hw.py`: bitstream + BIOS + legacy scheduler FW builder
│   ├── bundle.py                           # [File 2] `python3 deploy/bundle.py`: ready-to-load FPGA deployment bundle builder
│   ├── legacy_lxsl.py                      # LEGACY/DEPRECATED LXSL scheduler firmware build helper (`firmware/legacy_lxsl/firmware/`)
│   └── transport.py                        # `python3 deploy/transport.py`: SFL/JTAG/UART/legacy `LXSL` debug transport & manual helpers
├── bench/                                  # [U7] Modular benchmark, profiler & Level 1–3 model suite (`bench/README.md`)
│   ├── __init__.py
│   ├── README.md                           # `bench/` subpackage guide, Level 1–3 model zoo & CLI commands
│   ├── run_hw_test.py                      # [File 3] `python3 bench/run_hw_test.py`: download bundle, analyze serial & record GOPS
│   ├── analyze_bottlenecks.py              # Multi-bitstream operator speedup, W4A8 scaling, CommandRing A/B & roofline runner
│   ├── workloads.py                        # Synthetic & ONNX benchmark workload generators
│   ├── fixtures/
│   │   └── mnist/                          # [U0] Self-contained MNIST training -> FP32 & INT8 QDQ ONNX + golden vectors
│   ├── profiler/                           # `[SCHED]` log parser, cycle split & analytical Roofline models
│   ├── bottlenecks/                        # Operator microbenchmarks, W4A8 scaling, CommandRing A/B & ablation suites
│   ├── models/                             # Cached Level 1–3 real trained models & datasets (`build/bench_cache`)
│   └── runners/                            # Unified `emulator`/`c_sw`/`fpga` runner (`python3 bench/runners/cli.py`)
├── doc/                                    # Architecture & operator extensibility documentation
│   ├── 20261206_operator-extensibility-impl.md
│   └── 20261206_operator-extensibility-final-report.md
└── test/                                   # Canonical unit tests & reusable 0-ULP verification harness (`test/README.md`)
    ├── README.md                           # `test/` vs `bench/` boundary, file map, tiered commands & Stage B cookbook
    ├── verify_harness.py                   # Parameterized multi-tier CLI (`python3 test/verify_harness.py`)
    ├── harness/                            # Reusable `ir`/`emulator`/`c_sw`/`migen_sim`/`xsim`/`fpga` 0-ULP harness
    ├── pkg_compiler/                       # Compatibility re-export shim of `litenpu.compiler` for v4 package test harnesses
    ├── c_fixtures/                         # C11 ABI layout checks & mock LiteX headers
    └── test_*.py                           # Canonical ABI, Compiler, Core RTL, DMA, Runtime, SoC, v4 & E2E Matrix suites
```

---

## 4. Coding Style & Guardrails

1. **LiteX Style** (upstream `litex/doc/{coding_style.md,architectural_style.md}`):
   - BSD-2-Clause header, `# Section ---` banners, `# # #` separator inside `LiteXModule.__init__`, named `CSRField` descriptions, explicit bit-widths on sums/shifts/products, and zero combinational `sink.ready <- sink.valid` loops.
2. **Board Target Decoupling**:
   - Never `import` anything from `targets/` inside `compiler/`, `core/`, `frontend/`, `soc/`, `software/`, `driver/`, `demo/`, `deploy/`, `bench/`, or `test/`. Always pass the LiteX build `--output-dir` (`csr.csv` / `hw_manifest.json`) between stages.
3. **Test Runner & Reusable Verification Harness** (see [`test/README.md`](./test/README.md) for full details & Stage B usage):
   ```sh
   source env.sh
   # Canonical offline unit + Migen/xsim regression suite (never scans untracked `test/stage/`)
   python3 -m unittest discover -s test -v

   # Multi-scale × multi-distribution × multi-tier 0-ULP harness (`ir,emulator,c_sw,migen_sim,xsim,fpga`)
   python3 test/verify_harness.py --tiers ir,emulator,c_sw,xsim --features FULL --work-dir build/harness_run
   ```
4. **Workspace Hygiene**: Never commit generated `.onnx`, `.bin`, `build/`, or Vivado logs; write all test, cache, and build artifacts under relative `build/` (gitignored, via `LITENPU_BUILD_DIR` / `common.get_build_dir()`).
5. **Hardware Safety**: Never modify external LiteX ecosystem repos or parent `boards/`; never write SPI flash (`--flash`) unless explicitly requested — always use volatile SRAM `--load`.
6. **No Hardcoded Absolute Paths**: Never hardcode absolute home/workspace, temporary, or system-binary paths in Python, shell scripts, tests, or docs; define environment defaults in `env.sh` (sourced in shell or loaded via `common.py` helpers / `shutil.which` / `sys.executable`), and use relative `build/` (or `$LITENPU_BUILD_DIR`) for all work, cache, and test directories.
