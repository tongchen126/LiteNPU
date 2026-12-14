# Verification Guide

LiteNPU targets **bit-exact equivalence** across the entire stack: for any supported operator and feature set, the Graph IR reference, `GoldenTileEmulator`, C99 runtime, RTL simulation, and silicon should all produce byte-identical quantized outputs (0 ULP, not a float tolerance).

This guide covers the verification tiers, when to use each, and how the [model-matrix suite](../test/model_matrix/README.md) fits in.

---

## 1. Verification tiers

| Tier | What runs | Requires | Cost | Best for |
|---|---|---|---|---|
| `ir` | Pure-Python Graph IR evaluator (`evaluate_graph_ir`) | Python + ONNX | seconds | Golden reference for all other tiers |
| `emulator` | `GoldenTileEmulator` — package loader + tile/CPU semantics | Python | seconds–minutes | Lowering bugs, feature gating |
| `c_sw` | Real C99 runtime + software tile HAL (host `gcc`) | `gcc` | seconds–minutes | Runtime, scheduler, and CPU fallback bugs |
| `xsim` | Compiled Vivado RTL simulation (`xvlog`/`xelab`/`xsim`) | Vivado | tens of seconds–minutes per model | Real `TileEngine` + `TensorDMA` cycles, stalls, `CommandRing` |
| `fpga` | Physical board over SFL/JTAG UART | board + programmer | minutes | Final silicon sign-off |

`migen_sim` is also available in the harness for tiny directed RTL checks, but **avoid it for real graphs**—Python event-driven simulation is orders of magnitude slower than compiled `xsim`, and the matrix suite rejects it.

Every tier is checked against the first requested tier using `assert_0ulp_byte_exact()`, which requires matching dtype, element count, and zero byte differences.

---

## 2. Common commands

```sh
source env.sh

# Canonical unit/regression suite (ABI, compiler, RTL, runtime, SoC, E2E matrix)
python3 -m unittest discover -s test -v

# Quick software tiers via the reusable harness
python3 test/verify_harness.py \
  --tiers ir,emulator,c_sw \
  --work-dir build/harness_sw

# RTL tiers on selected harness models
python3 test/verify_harness.py \
  --tiers ir,emulator,c_sw,xsim \
  --features FULL \
  --models micro_gemm_aligned,medium_resnet_c3_c24_c40 \
  --work-dir build/harness_xsim

# Feature-compatibility matrix (compile + feature coverage + minimality + gating + bit-exact)
python3 test/model_matrix/run_matrix.py \
  --tiers ir,emulator,c_sw \
  --work-dir build/model_matrix_sw \
  --out-json build/model_matrix_sw/report.json
```

All outputs (models, packages, logs, JSON reports) go under `$LITENPU_BUILD_DIR` (default `build/`); the verifier never modifies `--hw-dir`.

---

## 3. What the model-matrix suite checks

For each model family in [`docs/feature_compatibility_matrix.md`](feature_compatibility_matrix.md), the suite verifies:

1. **Clean compilation** for the declared minimum `HWFeature` mask on `16×16×16` tiles, `SIMD_K=8`, `LANES_N=8`, 128-bit DMA.
2. **No feature-gated CPU fallback:** Every compute layer is `HW_ACCELERATED`; only `FLATTEN_RESHAPE`/`PAD` glue may run on the soft core. Layers needing a CPU `im2col` prepass on stride/group edge cases are tracked separately as `im2col_layers`.
3. **Minimal mask** (optional probe): Any strictly smaller preset mask fails to compile, still requires missing bits, pushes a compute layer onto CPU, or increases `im2col_layers` (`IM2COL_NEEDED`).
4. **Capability gating:** Loading the package on a smaller mask fails with `LITENPU_ERR_HW_CAPS_MISMATCH` in both the emulator and C runtime.
5. **Bit-exact output (0 ULP)** across `ir`, `emulator`, `c_sw` (and `xsim` when requested) on deterministic inputs (`uniform`, `boundary`; one sample for `xsim`).

*(Matrix proxies are compact versions of each architecture to keep simulation fast; real checkpoint quantization accuracy is evaluated separately in `bench/`.)*

### Runtime cost

Because the runner caches one C-runtime build and one `xsim` snapshot per `HardwareConfig`, the full 41-row software sweep takes well under a minute on a modern 8-core host. `xsim` time is mostly one elaborated snapshot per distinct feature mask plus one sim per row—use `--models` to pick a representative RTL subset when iterating.

---

## 4. `xsim` notes

- The runner caches one elaborated snapshot per `HardwareConfig`, so only the first model in a mask pays elaboration time.
- The current `xsim` DRAM model caps images at **4 MiB** for 128-bit DMA (`1<<18` words). Matrix proxies are well under that; for larger real packages, use `emulator`/`c_sw` for functional checks.
- Each sample spawns a simulator process, so keep distribution sweeps on `ir`/`emulator`/`c_sw` and use `xsim` for structural confirmation.

---

## 5. Silicon sign-off

Use the harness `fpga` tier or `bench/run_hw_test.py` on a deployment bundle:

- Pass `--hw-dir` from the exact target/feature build you programmed.
- Stick to volatile SRAM loads (`--load` / `openFPGALoader`); don't flash SPI unless explicitly intended.
- Serialize board runs when sharing a programmer or UART.
- Check `hw_layers`/`cpu_layers`—a passing run with CPU fallback doesn't prove hardware acceleration.

---

## 6. Adding a new model or operator

1. Add the architecture proxy and catalog entry in `test/model_matrix/` (see its README).
2. Run `--tiers ir,emulator,c_sw` and adjust the graph until required features match and no compute layer falls back.
3. Run `xsim` once for the row (or its feature-class representative).
4. Update `docs/feature_compatibility_matrix.md` (and `docs/performance_estimation.md` if canonical MACs/weights changed).
5. For a new operator, extend `compiler/onnx_frontend/`, implement the RTL/CPU path, and add a `ModelSpec` to the harness so it gets swept automatically.
