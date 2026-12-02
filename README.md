# LiteXNN

**LiteXNN** (`litexnn`) is an open-source, single-maintainer-friendly neural network deployment library for **LiteX** FPGA SoCs. It compiles quantized **ONNX** models (starting with **INT8 QDQ**, architected to extend cleanly to `UINT8`, `INT4/W4A8`, `INT16`, and `FP16`/`BF16`) into a self-contained dynamic schedule + packed weights bundle (`litexnn_pkg.bin`) executed by a **VexRiscv soft-core + Migen/LiteX Hardware Tile Engine** — swapping models or weights never requires re-synthesizing FPGA bitstreams.

---

## Key Architecture & Features (v2)

1. **Standard ONNX QDQ Frontend (`U1` — `compiler/frontend_onnx.py`)**:
   - Directly ingests standard `onnxruntime` / PyTorch PT2E / Brevitas `QuantFormat.QDQ` models (`Conv`, `BatchNormalization`, `Gemm`, `MatMul`, `Relu`, `Clip`, `Add`, `MaxPool`, `AveragePool`, `GlobalAveragePool`, `Flatten`, `Reshape`, `ArgMax`).
   - Folds input zero-point cross terms $-zp_x \sum_k w_{n,k}$ offline into `effective_bias_i32[n]`, converts `NCHW -> NHWC`, permutes post-`Flatten` `Gemm` weights so `Flatten` is zero-copy at runtime, and decomposes real scale ratios into TFLite/CMSIS-NN `(mult_i32, rshift_u8)` fixed-point multipliers.
2. **Offline Tile Lowering, Static Arena & Binary Bundle (`U2`–`U3` — `compiler/{lowering,packer,emulator}.py`)**:
   - Pads dimensions to `(TM, TN, TK)`, packs weights into hardware burst order `[N/TN, K/SIMD_K, TN, SIMD_K]`, plans non-overlapping 64-byte-aligned static DDR `arena` buffers (zero `malloc` on soft-core), and emits `litexnn_pkg.bin` (with IEEE CRC32) or a C99 array header (`model_pkg.h`).
   - Includes a **0-ULP bit-exact `GoldenTileEmulator`** (`compiler/emulator.py`) operating solely on `litexnn_pkg.bin`.
3. **Portable Migen/LiteX Tile Engine & High-Speed `TensorDMA` (`U4`–`U5` — `core/`, `frontend/`)**:
   - Output-stationary `[TM, TN]` Tile Engine owning the full inner $K$-reduction loop, `SIMD_K x LANES_N` signed `INT8xINT8 -> INT32` MAC array, on-chip `INT32` accumulator (supporting multi-chunk $K$ partial sums), and 4-stage pipelined 64-bit requantization epilogue.
   - 2D strided `TensorDMA` (`frontend/dma.py`) supporting dedicated **`128-bit`/`64-bit` `LiteDRAMNativePort`** (`fifo_depth >= 32`, `fifo_buffered=False`, full write-FIFO drain tracking per [example_custom_ip_dma.py](example_custom_ip_dma.py)) as well as **`Wishbone`** for unit simulation and SRAM-only SoCs.
4. **Zero-Malloc Bare-Metal C99 Runtime, Persistent Job Scheduler & Pluggable HAL (`U6` — `software/`)**:
   - Verifies `PackageHeader`, IEEE CRC32, and hardware `CAPS0`/`CAPS1`/`DTYPE_MASK`, schedules Weight-Stationary or Activation-Stationary tile loops, enforces boundary-only dual-cache coherency (`flush_cpu_dcache()` + `flush_l2_cache()`), and runs `NHWC im2col` + CPU fallback ops.
   - Includes a **model-agnostic persistent soft-core job scheduler** (`software/src/litexnn_scheduler.c`, standalone firmware in `software/firmware/`) that continuously polls the hardware `sched_pending` CSR (`SchedulerCSR`), executes queued 64-byte `JobDesc` slots across arbitrary models in DDR (caching initialized `litexnn_context_t` across consecutive same-model jobs), and supports live dynamic job addition and non-running job cancellation over SDCard `boot.json`, BIOS `serialboot`, or framed `"LXSL"` UART commands.
5. **Turnkey SoC Integration & Clean Hardware Benchmark Loader (`U7` — `soc/`, `bench/`)**:
   - Single-call `add_litexnn(soc)` helper (`soc/integration.py` pairing `TileEngine`, `TensorDMA`, and atomic `SchedulerCSR`), `XC7K70T` DDR2 target (`bench/xc7k70t_litexnn.py`), multi-segment DDR/SDCard staging & `"LXSL"` host client (`bench/loader.py`), and slim hardware verification runner (`bench/run_hw_test.py`).

---

## Repository Layout (Flat LiteX-Style Package)

Because the root directory is already `litexNN`, `setup.py` maps Python package `litexnn` directly to `.` (`package_dir={"litexnn": "."}`), avoiding a redundant `litexNN/litexnn/` nesting:

```text
litexNN/                        # Top-level package (`import litexnn`)
├── AGENTS.md                   # Environment, toolchain, guardrails & U0-U7 contracts
├── common.py                   # DType/OpType/ActType enums, 64B ABI structs, fixed-point math
├── example_custom_ip_dma.py    # Standalone LiteDRAM NativePort high-speed DMA reference
├── doc/                        # Original v1 draft + refined v2 architecture spec (.md / .docx)
├── compiler/                   # [U1-U3] ONNX QDQ extractor, lowering, packer, CLI & golden emulator
├── core/                       # [U4] Portable Migen/LiteX SIMD PE, INT32 accum, epilogue & TileEngine
├── frontend/                   # [U5] 2D strided TensorDMA (LiteDRAMNativePort + Wishbone backends)
├── software/                   # [U6] Bare-metal C99 runtime, CPU fallbacks, loaders & SW/LiteX HALs
├── soc/                        # [U7] LiteXNNCore wrapper & `add_litexnn(soc)` helper
├── examples/mnist_int8/        # [U0] Zero-download MNIST MLP & CNN trainer + INT8 QDQ ONNX exporter
├── bench/                      # [U7] XC7K70T LiteXNN SoC target & automated JTAG+UART hardware runner
└── test/                       # Automated unit test suite (`U0` through `U7`)
```

---

## Quickstart

```sh
# 1. Run the complete unit test suite (U0-U7: ONNX, Compiler, Migen+Vivado xsim RTL, DMA, Host/RV32 C, SoC)
/root/conda_envs/litexR1/bin/python3 -m unittest discover -s test -v

# 2. Train & export a self-contained MNIST CNN (FP32 + INT8 QDQ ONNX + Golden vectors)
/root/conda_envs/litexR1/bin/python3 examples/mnist_int8/train_export.py \
  --arch cnn --output-dir /tmp/opencode/litexnn/mnist_cnn

# 3. Compile INT8 QDQ ONNX into a dynamic binary bundle + C header
/root/conda_envs/litexR1/bin/litexnn_compile \
  --model /tmp/opencode/litexnn/mnist_cnn/mnist_cnn_int8_qdq.onnx \
  --output /tmp/opencode/litexnn/mnist_cnn/mnist_cnn.pkg.bin \
  --c-header /tmp/opencode/litexnn/mnist_cnn/mnist_cnn_pkg.h \
  --dma-bus-width 128

# 4. Build XC7K70T bitstream (Vivado 2026.1) & run live on-board verification over JTAG + UART
source /root/workspace/fpga/storage_500G/Vivado/2026.1/Vivado/settings64.sh
export PATH="/root/conda_envs/litexR1/bin:$PATH"
python3 bench/xc7k70t_litexnn.py --build --output-dir /tmp/opencode/litexnn/soc_xc7k70t
python3 bench/run_hw_test.py --build-dir /tmp/opencode/litexnn/soc_xc7k70t --load --port /dev/ttyUSB0
```

---

## Verified Hardware Results (`XC7K70T-FBG676-1`, `100 MHz`, 32-bit DDR2-800)

- **Configuration**: `TM=16, TN=16, TK=16, SIMD_K=8, LANES_N=8` (64 INT8 MACs/cycle), `128-bit` `LiteDRAMNativePort`.
- **Timing & Utilization (Vivado 2026.1)**: `WNS = +0.804 ns`, `WHS = +0.044 ns` (`0` failing endpoints); `13,362` LUTs (`32.6%`), `6,197` FFs (`7.6%`), `23.5` BRAM36 (`17.4%`), `8` DSP48E1 (`3.3%`, full SoC + VexRiscv + DDR2 PHY + LiteXNN).
- **On-Board End-to-End Inference**: **`480 / 480` output bytes bit-exact (`0 ULP` error)** vs Python `GoldenTileEmulator` across `mnist_mlp` (`0.326 ms` HW tile time, `5.03 GOPS` padded), `mnist_cnn` (`0.546 ms` HW tile time, `3.21 GOPS` padded / `1.13 GOPS` logical, `100%` accuracy), and multi-$K$-chunk (`max_k_chunk=32`) runs.

## License

BSD-2-Clause (matching the LiteX ecosystem).
