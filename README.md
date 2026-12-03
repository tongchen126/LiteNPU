# LiteXNN (`litexnn`)

**`LiteXNN`** is an open-source, single-maintainer-friendly FPGA neural network deployment library built on the **[LiteX](https://github.com/enjoy-digital/litex)** framework.

It compiles quantized **ONNX** models into a dynamic execution schedule + packed weights package (`litexnn_pkg.bin`) executed by a **VexRiscv RV32 soft-core + Migen/LiteX Output-Stationary Tile Engine** with high-bandwidth burst DMA — **without re-synthesizing FPGA bitstreams when models change**.

- **Zero Bitstream Re-Synthesis per Model**: Swapping model architectures, layer dimensions, or trained weights only regenerates `litexnn_pkg.bin` (or a deployment bundle), never the FPGA gateware.
- **Standard Quantized ONNX Frontend**: Tier-1 support for **INT8 QDQ** (`QuantizeLinear` / `DequantizeLinear` graphs produced by `onnxruntime.quantization`, PyTorch PT2E, or Brevitas `QuantFormat.QDQ`), architected cleanly to extend to `UINT8`, `INT4`/`W4A8`, `INT16`, and `FP16`/`BF16`.
- **Clean Control / Dataflow Split**:
  - **VexRiscv C99 Runtime**: Package loading, CRC32 & `HW_CAPS` verification, topological graph execution, output-tile address calculation, `NHWC im2col` lowering, cache coherency at CPU/HW boundaries, and non-MAC fallback ops (`MaxPool`, `AveragePool`, `GlobalAveragePool`, `Flatten`, `Reshape`, `Add`, `Softmax`, `ArgMax`).
  - **Migen/LiteX Hardware Tile Engine**: Parameterizable `[TM, TN]` output-stationary GEMM/Conv tile reduction over `K`, `SIMD_K x LANES_N` parallel MAC array, INT32 accumulation, 64-bit fixed-point per-channel/per-tensor requantization, clamping/ReLU epilogue, and 2D strided burst DDR DMA (`LiteDRAMNativePort`).
- **Zero Board-Target Code Coupling**: Downstream compiler, bundler, transport, and benchmark tools **never `import` board target Python files**; stages communicate strictly through LiteX `--output-dir` artifacts (`csr.csv`, `hw_manifest.json`, `bundle_manifest.json`).

---

## 1. End-to-End Decoupled Pipeline Architecture

```text
                        [Quantized ONNX (.onnx)]
                                   │
                                   ▼  (python3 compiler/cli.py — optional standalone step)
                           [litexnn_pkg.bin]
                                   │
┌──────────────────────────────────┼───────────────────────────────────────────────┐
│ Stage 0: Board SoC Target        │                                               │
│   targets/<board>.py             │  Pure LiteX SoCCore + add_litexnn(soc)        │
│          │                       │  Zero Python import coupling downstream!      │
│          ▼ --output-dir          │  Sole contract: csr.csv + gateware + bios.bin │
│   [LiteX SoC Build Dir]          │                                               │
│          │                       │                                               │
│ Stage 1: Hardware & FW Builder   │  python3 deploy/build_hw.py                   │
│          ▼ --hw-dir              │  Builds/collects fpga.bit, bios.bin,          │
│   [HW Artifact Dir]              │  litexnn_scheduler_fw.bin & hw_manifest.json  │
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

1. **Stage 0 — Board SoC Target (`targets/<board>.py`, e.g. `targets/xc7k70t_litexnn.py`)**:
   - Standard LiteX `SoCCore` script calling `add_litexnn(soc, ...)`.
   - Exports hardware tile geometry and capabilities (`LITEXNN_TILE_M/N/K`, `SIMD_K`, `LANES_N`, `DMA_BUS_WIDTH`, `NUM_ENGINES`, `DTYPE_MASK`, `main_ram` base/size) directly into `csr.csv` constants alongside `build_info.json`, `gateware/*.bit`, and `software/bios/bios.bin`.
2. **Stage 1 (File 1) — Universal Hardware & Scheduler Firmware Builder (`deploy/build_hw.py`)**:
   - Invokes any board target script via subprocess (`--target ...`) or consumes an existing `--soc-dir`.
   - Compiles the model-agnostic persistent RV32 scheduler firmware (`software/firmware/` -> `litexnn_scheduler_fw.bin` & `.elf`) against the generated LiteX headers and collects `fpga.bit` (SRAM), `fpga.bin` (SPI, if generated), `bios.bin` (ROM BIOS), `csr.csv`, and a self-describing `hw_manifest.json`.
3. **Stage 2 (File 2) — Board-Ready Deployment Bundle Generator (`deploy/bundle.py`)**:
   - Combines `--hw-dir` (or explicit `--bitstream`, `--firmware`, `--bios`, `--csr-csv`) with one or more `--model <[name=]path.onnx|.pkg.bin>` and optional initial `--input <[model=]path.npy|.npz|.bin>` into a standalone deployment folder used identically for production boot and hardware benchmarking:
     - `fpga.bit`, `bios.bin`, `boot.bin` (`0x40000000` scheduler FW), `job_table.bin` (`0x40040000`), `payload.bin` (`0x40100000` contiguous models + optional I/O tensors), `models/<name>.pkg.bin` + `<name>_meta.json`, `bundle_manifest.json`, and `boot.json`.
     - `boot.json` (`{"job_table.bin": "0x40040000", "payload.bin": "0x40100000", "boot.bin": "0x40000000", "bootargs": {"addr": "0x40000000"}}`) works out-of-the-box with **both** FAT32 MicroSD auto-boot and upstream `litex_term --images boot.json`.
   - Prints the exact DDR memory map and copy-pasteable manual bring-up / `python3 deploy/transport.py` debug commands on completion.
4. **Host Transport & Live Debug Helper (`deploy/transport.py`)**:
   - Provides `load`, `status`, `read-mem`, `reboot`, and `commands` subcommands speaking LiteX BIOS `serialboot` (SFL) and the live framed `"LXSL"` UART protocol (`PING`, `QUERY_STATUS`, `ADD_JOB`, `REMOVE_JOB`, `READ_MEM`, `WRITE_MEM`, `REBOOT`).
5. **Stage 3 (File 3) — Automated Hardware Verification & Benchmark Runner (`bench/run_hw_test.py`)**:
   - Loads any pre-built `--bundle <dir>` (or auto-builds the default multi-model MNIST MLP + CNN benchmark bundle from `--hw-dir`), parses `[LITEXNN_SCHED_BOOT]`, `[HW_CAPS]`, and `[LITEXNN_SCHED_READY]` serial logs, checks **0-ULP byte-for-byte exactness** against `GoldenTileEmulator`, exercises live `LXSL` dynamic job submission and slot reclamation, and writes a performance table (`E2E ms`, `HW Tile ms`, `CPU Ovh%`, `Stall%`, `Padded GOPS`, `Logical GOPS`) + JSON report.

---

## 2. Repository Layout & Subsystems

`LiteXNN` uses a clean, flat LiteX-style root package (`package_dir={"litexnn": "."}` — no redundant nested `litexnn/litexnn/` folder):

```text
litexNN/                                    # Package root (`import litexnn`)
├── AGENTS.md                               # Agent & contributor engineering guide
├── README.md                               # Project documentation & usage guide
├── LICENSE                                 # BSD-2-Clause license
├── pyproject.toml                          # Setuptools build configuration
├── setup.py                                # Flat package mapping (`package_dir={"litexnn": "."}`)
├── __init__.py                             # Top-level package exports
├── common.py                               # DType/OpType/ActType enums, 64B ABI structs, fixed-point math
├── example_custom_ip_dma.py                # Standalone LiteDRAM NativePort burst DMA reference
├── compiler/                               # ONNX QDQ frontend -> IR -> tile lowering -> packer -> emulator
│   ├── ir.py                               # Tensor/Op graph IR & quantization metadata
│   ├── frontend_onnx.py                    # Quantized ONNX QDQ parser & constant folder
│   ├── lowering.py                         # Tile blocking [TM, TN, TK], weight packing & arena planner
│   ├── packer.py                           # Binary `litexnn_pkg.bin` serializer + CRC32
│   ├── emulator.py                         # Bit-exact `GoldenTileEmulator` reference
│   └── cli.py                              # Standalone compiler script (`python3 compiler/cli.py`)
├── core/                                   # Parameterizable Migen/LiteX compute datapath
│   ├── pe.py                               # Unpack & `SIMD_K x LANES_N` parallel MAC array
│   ├── accum.py                            # Output-stationary `[TM, TN]` INT32 accumulator bank
│   ├── epilogue.py                         # 64-bit requantization, zero-point offset, clamp/ReLU
│   └── engine.py                           # Tile sequencing FSM & performance counters
├── frontend/                               # High-bandwidth memory movers
│   └── dma.py                              # 2D strided `TensorDMA` (`LiteDRAMNativePort` / Wishbone)
├── software/                               # Bare-metal C99 runtime & persistent RV32 firmware
│   ├── include/                            # C99 runtime ABI, HAL & scheduler headers
│   ├── src/                                # Graph executor, `im2col`, CPU fallback ops & host HAL
│   └── firmware/                           # Model-agnostic scheduler FW (`litexnn_scheduler_fw.bin`)
├── soc/                                    # LiteX SoC integration wrapper
│   └── integration.py                      # `LiteXNNCore` CSRs, interrupts & `add_litexnn(soc)`
├── targets/                                # Board-specific LiteX SoC targets (coupled ONLY via --output-dir)
│   └── xc7k70t_litexnn.py                  # HyVision XC7K70T-FBG676-1 32-bit DDR2 NativePort target
├── deploy/                                 # Hardware build, bundler & UART/JTAG transport scripts
│   ├── build_hw.py                         # [File 1] `python3 deploy/build_hw.py`
│   ├── bundle.py                           # [File 2] `python3 deploy/bundle.py`
│   └── transport.py                        # `python3 deploy/transport.py` (SFL + live `LXSL` UART protocol)
├── bench/                                  # Hardware verification & telemetry runner
│   └── run_hw_test.py                      # [File 3] `python3 bench/run_hw_test.py`
├── examples/
│   └── mnist_int8/                         # Self-contained MNIST trainer -> FP32 & INT8 QDQ ONNX + goldens
└── test/                                   # Offline unit & RTL simulation suite (`unittest`)
```

| Subsystem | Role |
|-----------|------|
| `litexnn.compiler` | Parses ONNX QDQ graphs, packs weights to `[ceil(N/TN), ceil(K/TK), TK/SIMD_K, TN, SIMD_K]`, plans static arenas, emits `litexnn_pkg.bin`, and runs `GoldenTileEmulator`. |
| `litexnn.core` | Hardware tile engine (`Unpack -> SIMD MAC -> INT32 Accum -> 64-bit Requant/Act Epilogue`) with cycle and memory-stall telemetry CSRs. |
| `litexnn.frontend` | 2D strided `TensorDMA` binding directly to `LiteDRAMNativePort` (`128-bit` @ 100 MHz on 32-bit DDR2) with write-FIFO drain synchronization. |
| `litexnn.software` | Portable C99 runtime (compiles for both host `gcc` native testing and `riscv64-unknown-elf-gcc` bare-metal) + persistent `LXSL` job scheduler firmware. |
| `litexnn.soc` | `LiteXNNCore` LiteX module & `add_litexnn(soc)` helper exporting hardware geometry CSRs (`csr.csv`). |
| `litexnn.targets` | Pure LiteX board SoC definitions (`xc7k70t_litexnn.py`). |
| `litexnn.deploy` | `deploy/build_hw.py`, `deploy/bundle.py`, and `deploy/transport.py` host deployment and live UART control scripts. |
| `litexnn.bench` | `bench/run_hw_test.py` automated FPGA download, 0-ULP verification, live `LXSL` stress test, and GOPS profiler. |

---

## 3. Command-Line Scripts Reference

All tools are invoked directly as standard Python scripts (`python3 <script>.py <arguments>` from the `litexNN/` root — no custom console wrapper commands required):

| Script Invocation | Module | Purpose |
|-------------------|--------|---------|
| `python3 compiler/cli.py` | `litexnn.compiler.cli` | Compile a quantized `.onnx` model into a standalone `.pkg.bin` (+ optional C99 header & JSON metadata). |
| `python3 deploy/build_hw.py` | `litexnn.deploy.build_hw` | **Stage 1**: Build/collect board gateware (`fpga.bit`), LiteX `bios.bin`, persistent `litexnn_scheduler_fw.bin` (`--sched-debug {info,profile,silent}`), and `hw_manifest.json`. |
| `python3 deploy/bundle.py` | `litexnn.deploy.bundle` | **Stage 2**: Pack hardware artifacts + `.onnx`/`.pkg.bin` models (+ optional initial inputs) into a bootable bundle (`boot.json`, `job_table.bin`, `payload.bin`). |
| `python3 deploy/transport.py` | `litexnn.deploy.transport` | Upload bundles via BIOS `serialboot`, inspect live scheduler `status`, read/write DDR (`read-mem`), `reboot`, or print manual helper `commands`. |
| `python3 bench/run_hw_test.py` | `litexnn.bench.run_hw_test` | **Stage 3**: Program FPGA, boot bundle, verify 0-ULP bit-exactness vs `GoldenTileEmulator`, test dynamic `LXSL` jobs, and record GOPS telemetry. |

---

## 4. DDR Memory Map (`MAIN_RAM` @ `0x40000000`)

Both `deploy/bundle.py` and `litexnn_scheduler_fw.bin` share a deterministic, self-describing DDR layout (while `LiteDRAMNativePort` DMA addresses `dram_offset = cpu_phys_addr - 0x40000000` directly):

| CPU Physical Address | NativePort Offset | Artifact | Contents |
|----------------------|-------------------|----------|----------|
| `0x40000000` | `0x00000000` | `boot.bin` | Persistent RV32 `litexnn_scheduler_fw.bin` code, `.rodata`, `.bss`, stack |
| `0x40040000` | `0x00040000` | `job_table.bin` | JobTable header (`LXJB`), pre-queued boot jobs (`boot_pending`), dynamic job slots |
| `0x40080000` | `0x00080000` | *(runtime arena)* | Default 64B-aligned activation & `im2col` scratchpad arena (`512 KiB` default, auto-grown if needed) |
| `0x40100000` | `0x00100000` | `payload.bin` | Contiguous 64B-aligned `litexnn_pkg.bin` model packages + pre-staged job input/output buffers |

> **Cache Coherency Note**: `LiteDRAMNativePort` bypasses VexRiscv `D-Cache` and LiteX Wishbone `L2 Cache`. The C99 runtime executes `flush_cpu_dcache()` + `flush_l2_cache()` strictly at CPU<->HW graph and fallback boundaries — never inside inner hardware tile loops.

---

## 5. Step-by-Step Usage Guide

### 5.0 Environment Setup & Offline Unit Tests

```sh
# 1. Load Vivado 2026.1 (needed for FPGA synthesis/bitstream or xsim RTL tests)
source /root/workspace/fpga/storage_500G/Vivado/2026.1/Vivado/settings64.sh

# 2. Prepend Conda environment (Python 3.11 + LiteX + ONNX/ORT)
export PATH="/root/conda_envs/litexR1/bin:$PATH"

cd /root/workspace/fpga/litex_test/litexNN

# 3. Run the offline unit test suite (compiler, Migen/xsim tile engine, DMA, C99 host HAL, bundler)
/root/conda_envs/litexR1/bin/python3 -m unittest discover -s test -v
```

---

### 5.1 Phase A — Build SoC Gateware & Persistent Scheduler Firmware (`targets/` -> `deploy/build_hw.py`)

You can run Stage 0 and Stage 1 as **two explicit steps** or as a **single wrapper command**:

#### Option 1: Explicit Two-Step Build (`targets/<board>.py` -> `python3 deploy/build_hw.py --soc-dir`)
```sh
# Step A1: Elaborate & synthesize the HyVision XC7K70T LiteXNN SoC
python3 targets/xc7k70t_litexnn.py \
  --ddram-width=32 \
  --sys-clk-freq=100e6 \
  --tile-m=16 --tile-n=16 --tile-k=16 \
  --simd-k=8 --lanes-n=8 \
  --build \
  --output-dir /tmp/opencode/litexnn/soc_xc7k70t

# Step A2: Compile persistent RV32 scheduler FW & package hw_manifest.json
python3 deploy/build_hw.py \
  --soc-dir /tmp/opencode/litexnn/soc_xc7k70t \
  --output-dir /tmp/opencode/litexnn/hw_xc7k70t
```

#### Optional: One-Step Target + Firmware Build (`python3 deploy/build_hw.py --target`)
```sh
python3 deploy/build_hw.py \
  --target targets/xc7k70t_litexnn.py \
  --output-dir /tmp/opencode/litexnn/hw_xc7k70t \
  -- --ddram-width=32 --sys-clk-freq=100e6 --tile-m=16 --tile-n=16 --tile-k=16 --simd-k=8 --lanes-n=8
```

#### Optional: Fast Software / BIOS Iteration (Skip Vivado Gateware Re-Synthesis)
When iterating on BIOS or scheduler firmware without changing RTL parameters:
```sh
# Elaborate SoC + compile BIOS & scheduler firmware without running Vivado synthesis:
python3 deploy/build_hw.py \
  --target targets/xc7k70t_litexnn.py \
  --no-compile-gateware \
  --output-dir /tmp/opencode/litexnn/hw_xc7k70t_sw \
  -- --ddram-width=32 --sys-clk-freq=100e6

# Or rebuild scheduler firmware in-place while reusing an existing <output-dir>/soc/gateware/*.bit:
python3 deploy/build_hw.py \
  --target targets/xc7k70t_litexnn.py \
  --reuse-bitstream \
  --sched-debug info \
  --output-dir /tmp/opencode/litexnn/hw_xc7k70t
```

#### Scheduler Debug & Bottleneck Profiling Modes (`--sched-debug` / `LITEXNN_SCHED_DEBUG`)
`deploy/build_hw.py` controls the firmware's compile-time `LITEXNN_SCHED_DEBUG` macro via `--sched-debug {0,1,2,silent,info,profile}` (enabled at `LITEXNN_SCHED_DEBUG_INFO` by default):
- **`LITEXNN_SCHED_DEBUG_INFO` (`--sched-debug info` / `1`, *default*)**: Prints lifecycle stage transitions (`ATTACH`/`INIT_TABLE`, `DISPATCH`, `MODEL_INIT`, `INFER`, `DONE`/`ERROR`, `IDLE`, `ENQUEUE`, `REMOVE`, `SET_TABLE`, `REBOOT`), completion progress (`done=X/Y`), fine-grained cycle breakdown (`e2e`, `hw`, `stall%`, `im2col%`, `cpu_op%`, `compact%`, `sync%`, `io`, `mmio`, `tiles`), and automatic bottleneck classification (`bound=HW_COMPUTE | DRAM_STALL | CPU_IM2COL | CPU_FALLBACK | CACHE_SYNC | CPU_COMPACT | CPU_DISPATCH`). UART TX is flushed prior to inference timing so cycle counters remain unperturbed.
- **`LITEXNN_SCHED_DEBUG_PROFILE` (`--sched-debug profile` / `2`)**: Adds per-layer execution profiling (`shape`, logical vs. tile-padded `MxNxK` utilization `util%`, per-layer cycles, DMA stalls, `im2col`, compaction, and cache syncs) for pinpointing layer-level bottlenecks.
- **`LITEXNN_SCHED_DEBUG_SILENT` (`--sched-debug silent` / `0`)**: Silent mode — compiles out all boot banners and `[SCHED]` console strings for minimal firmware size and pure binary `LXSL` operation.

```sh
# Rebuild scheduler firmware with per-layer bottleneck profiling (`LITEXNN_SCHED_DEBUG_PROFILE`):
python3 deploy/build_hw.py --soc-dir /tmp/opencode/litexnn/soc_xc7k70t --sched-debug profile --output-dir /tmp/opencode/litexnn/hw_xc7k70t

# Rebuild scheduler firmware in silent mode (`LITEXNN_SCHED_DEBUG_SILENT`):
python3 deploy/build_hw.py --soc-dir /tmp/opencode/litexnn/soc_xc7k70t --sched-debug silent  --output-dir /tmp/opencode/litexnn/hw_xc7k70t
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
python3 examples/mnist_int8/train_export.py --arch mlp --output-dir /tmp/opencode/litexnn/mnist_mlp
python3 examples/mnist_int8/train_export.py --arch cnn --output-dir /tmp/opencode/litexnn/mnist_cnn

# (Optional) How to compile a single ONNX model to .pkg.bin (+ C99 header)
python3 compiler/cli.py \
  --model /tmp/opencode/litexnn/mnist_cnn/mnist_cnn_int8_qdq.onnx \
  --output /tmp/opencode/litexnn/mnist_cnn/mnist_cnn.pkg.bin \
  --tile-m 16 --tile-n 16 --tile-k 16 --simd-k 8 --lanes-n 8 --dma-bus-width 128
```

#### Step B2 (Mode 1): Bundle from `--hw-dir` with Pre-Queued Boot Jobs
Packs multiple models + initial test inputs (`boot_pending > 0`) so the board executes them immediately upon boot and then enters the live `LXSL` daemon loop:
```sh
python3 deploy/bundle.py \
  --hw-dir /tmp/opencode/litexnn/hw_xc7k70t \
  --model mlp=/tmp/opencode/litexnn/mnist_mlp/mnist_mlp_int8_qdq.onnx \
  --model cnn=/tmp/opencode/litexnn/mnist_cnn/mnist_cnn_int8_qdq.onnx \
  --input mlp=/tmp/opencode/litexnn/mnist_mlp/mnist_mlp_golden.npz \
  --input cnn=/tmp/opencode/litexnn/mnist_cnn/mnist_cnn_golden.npz \
  --samples 8 \
  --output-dir /tmp/opencode/litexnn/bundle_mnist
```

#### Step B2 (Mode 2): Bundle via Explicit File Paths (Pure Daemon Mode, `boot_pending=0`)
Omitting `--input` stages model weights in DDR and boots directly into `[LITEXNN_SCHED_READY]`, waiting for live UART `LXSL` job submissions:
```sh
python3 deploy/bundle.py \
  --bitstream /tmp/opencode/litexnn/hw_xc7k70t/fpga.bit \
  --firmware  /tmp/opencode/litexnn/hw_xc7k70t/litexnn_scheduler_fw.bin \
  --bios      /tmp/opencode/litexnn/hw_xc7k70t/bios.bin \
  --csr-csv   /tmp/opencode/litexnn/hw_xc7k70t/csr.csv \
  --model     cnn=/tmp/opencode/litexnn/mnist_cnn/mnist_cnn.pkg.bin \
  --output-dir /tmp/opencode/litexnn/bundle_daemon
```

---

### 5.3 Phase C — Manual Bring-Up, Live UART Debugging & Automated Benchmarking

#### 1. Manual FPGA Programming + Interactive `litex_term` Serial Boot
Every generated bundle includes a standard `boot.json`, so you can bring up and inspect the board manually with standard LiteX tools:
```sh
# 1. Load bitstream into volatile FPGA SRAM over JTAG (default 6 MHz on digilent_hs2)
openFPGALoader -c digilent_hs2 /tmp/opencode/litexnn/bundle_mnist/fpga.bit

# 2. Attach litex_term with boot.json staged for SFL upload
litex_term /dev/ttyUSB0 --speed 115200 --images /tmp/opencode/litexnn/bundle_mnist/boot.json
```
> **Interactive Prompt Tip**: Once `litex_term` opens, press **Enter** to get the `litex>` BIOS prompt, then type **`serialboot`** and press **Enter** to upload `job_table.bin`, `payload.bin`, and `boot.bin` over UART and jump to `0x40000000`. Press **`Ctrl+C` twice** to exit `litex_term`.
> *(For boards with MicroSD slots, copying the contents of `bundle_mnist/` onto a FAT32 SD card boots the exact same `boot.json` automatically without a host PC.)*

#### 2. Scripted Upload & Live `"LXSL"` UART Debugging (`deploy/transport.py`)
```sh
# Print copy-pasteable helper commands for any bundle or hardware directory
python3 deploy/transport.py commands --dir /tmp/opencode/litexnn/bundle_mnist --port /dev/ttyUSB0

# Program SRAM (optional --load-bitstream) and upload bundle via SFL serialboot (auto-reboots if running)
python3 deploy/transport.py load --bundle /tmp/opencode/litexnn/bundle_mnist --load-bitstream --port /dev/ttyUSB0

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
  --bundle /tmp/opencode/litexnn/bundle_mnist \
  --load --port /dev/ttyUSB0 \
  --out-json /tmp/opencode/litexnn/bundle_mnist/hw_test_report.json

# Or auto-generate and run the full multi-model benchmark suite directly from --hw-dir
python3 bench/run_hw_test.py \
  --hw-dir /tmp/opencode/litexnn/hw_xc7k70t \
  --work-dir /tmp/opencode/litexnn/bench_run \
  --load --port /dev/ttyUSB0
```

---

## 6. Extending `LiteXNN` to a New FPGA Board (Zero Coupling)

Adding a new LiteX-supported FPGA board requires **zero edits** to `compiler/`, `core/`, `frontend/`, `software/`, `deploy/`, or `bench/`:

1. **Create a LiteX Target Script** (e.g. `targets/my_new_board_litexnn.py`):
   Instantiate your board's `SoCCore` + `LiteDRAM` (or SRAM) and call `add_litexnn(soc)`:
   ```python
   from litexnn.soc import add_litexnn

   # Inside BaseSoC.__init__(...):
   add_litexnn(
       self,
       mode    = "auto",  # Uses LiteDRAMNativePort if `self.sdram` exists, else Wishbone
       tile_m  = 16,
       tile_n  = 16,
       tile_k  = 16,
       simd_k  = 8,
       lanes_n = 8,
   )
   ```
   `add_litexnn(soc)` automatically allocates dedicated `LiteDRAMNativePort` DMA channels (when `soc.sdram` is present), registers CSRs, and exports `LITEXNN_TILE_M/N/K`, `SIMD_K`, `LANES_N`, `DMA_BUS_WIDTH`, and `main_ram` geometry into `csr.csv`.
2. **Build Hardware & Scheduler Firmware** into a fresh `--output-dir`:
   ```sh
   python3 deploy/build_hw.py --target targets/my_new_board_litexnn.py --output-dir /tmp/opencode/litexnn/hw_new_board
   ```
3. **Bundle & Test**:
   Pass `--hw-dir /tmp/opencode/litexnn/hw_new_board` directly to `python3 deploy/bundle.py` and `python3 bench/run_hw_test.py`. Models are automatically compiled and tiled to match the new board's `csr.csv` hardware geometry.

---

## 7. Verified Hardware Results (`XC7K70T-FBG676-1`)

Verified on **HyVision System `HVS PCIe-OPT01 REV.F`** (`Xilinx Kintex-7 XC7K70T-FBG676-1`, Vivado 2026.1, VexRiscv @ `100 MHz`, 256 MiB 32-bit DDR2-800 via `128-bit` `LiteDRAMNativePort`):

### Gateware Configuration & Resource Utilization
| Parameter / Metric | Verified Value |
|--------------------|----------------|
| Tile Geometry | `TM = 16`, `TN = 16`, `TK = 16` (`SIMD_K = 8`, `LANES_N = 8`, `64` INT8 MACs/cycle = `12.8 GOPS` peak @ 100 MHz) |
| Tensor DMA Bus | `128-bit` `LiteDRAMNativePort` @ `100 MHz` (`~1.35–1.41 GB/s` burst bandwidth) |
| Timing Closure (`100 MHz`) | `WNS = +0.804 ns`, `WHS = +0.044 ns` (`0` failing endpoints) |
| FPGA Utilization (`XC7K70T`) | `13,362` LUTs, `6,197` FFs, `23.5` BRAM36, `8` DSP48E1 (full SoC + DDR2 PHY + VexRiscv + L2 + `LiteXNNCore`) |

### End-to-End Accuracy & On-Board Telemetry
- **Bit-Exactness**: **`480 / 480` output bytes = `0 ULP` exact match** against `GoldenTileEmulator` across static boot jobs and live `LXSL` dynamic jobs (`mnist_mlp`, `mnist_cnn`, and multi-chunk `K` stress `mnist_cnn_multik32` with `max_k_chunk = 32`).

| Model Workload | Tile / `K`-Chunk Config | HW Tile Time | Effective HW Throughput (Padded) | Effective HW Throughput (Logical) | Accuracy vs Emulator |
|----------------|-------------------------|--------------|----------------------------------|-----------------------------------|----------------------|
| `mnist_mlp` (INT8 QDQ, batch=1) | `16x16x16` | `0.331 ms` | **`4.95 GOPS`** | `0.31 GOPS` | **`0 ULP` (100% exact)** |
| `mnist_cnn` (INT8 QDQ, batch=1) | `16x16x16` | `0.544 ms` | **`3.22 GOPS`** | **`1.13 GOPS`** | **`0 ULP` (100% exact)** |
| `mnist_cnn_multik32` | `16x16x16` (`max_k_chunk=32`) | `0.558 ms` | **`3.14 GOPS`** | **`1.10 GOPS`** | **`0 ULP` (100% exact)** |

---

## 8. License

Released under the permissive **BSD-2-Clause License** (matching the LiteX ecosystem). See [`LICENSE`](./LICENSE) for full terms.
