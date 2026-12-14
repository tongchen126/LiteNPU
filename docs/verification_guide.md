# Verification Guide

LiteNPU's correctness claim is **bit-exact equivalence**: for every supported operator and
feature configuration, the Graph IR reference, the golden tile emulator, the C99 runtime, the RTL
simulation and (when available) silicon must produce *byte-identical quantized outputs* — 0 ULP,
not a float tolerance.

This guide explains the tiers, when to use each, and how the new
[feature-compatibility matrix suite](../test/model_matrix/README.md) fits in.

---

## 1. Tier ladder

| Tier | What runs | Requires | Cost | Use for |
|---|---|---|---|---|
| `ir` | Pure-Python Graph IR evaluator (`evaluate_graph_ir`) | Python + ONNX | seconds | Golden reference for every other tier |
| `emulator` | `GoldenTileEmulator` — package loader + tile/CPU semantics | Python | seconds–minutes | Package/lowering bugs, feature gating |
| `c_sw` | Real C99 runtime + software tile HAL (host `gcc`) | `gcc` | seconds–minutes | Runtime/scheduler/CPU fallback bugs |
| `xsim` | Compiled Vivado RTL simulation (`xvlog`/`xelab`/`xsim`) | Vivado | tens of seconds–minutes per model | Real `TileEngine` + `TensorDMA` cycles, stalls, CommandRing |
| `fpga` | Physical board over SFL/JTAG UART | board + programmer | minutes | Final silicon sign-off |

`migen_sim` exists in the harness for tiny directed RTL checks, but it is **not used by the
matrix suite** and should not be used for real graph sizes: Python event-driven simulation is
orders of magnitude slower than compiled `xsim`. The matrix suite rejects it explicitly.

All tiers compare against the first requested tier; the harness's
`assert_0ulp_byte_exact()` requires identical dtype, identical element count, and zero non-zero
integer differences.

---

## 2. Commands

```sh
source env.sh

# Canonical unit/regression suite (ABI, compiler, RTL, runtime, SoC, E2E matrix)
python3 -m unittest discover -s test -v

# Reusable harness CLI: quick software tiers
python3 test/verify_harness.py \
  --tiers ir,emulator,c_sw \
  --work-dir build/harness_sw

# RTL tiers on selected harness models
python3 test/verify_harness.py \
  --tiers ir,emulator,c_sw,xsim \
  --features FULL \
  --models micro_gemm_aligned,medium_resnet_c3_c24_c40 \
  --work-dir build/harness_xsim

# Feature-compatibility matrix (compile + feature coverage + minimality + gating + 0-ULP)
python3 test/model_matrix/run_matrix.py \
  --tiers ir,emulator,c_sw \
  --work-dir build/model_matrix_sw \
  --out-json build/model_matrix_sw/report.json
```

Outputs (models, packages, logs, JSON reports) stay under `$LITENPU_BUILD_DIR` (default
`build/`); the verifier never mutates a `--hw-dir`.

---

## 3. What the matrix suite proves

For each model family row (see [`docs/feature_compatibility_matrix.md`](feature_compatibility_matrix.md)):

1. **It compiles** for the declared minimum `HWFeature` mask on `16×16×16` tiles, `SIMD_K=8`,
   `LANES_N=8`, 128-bit DMA.
2. **No feature-gated CPU fallback** remains: every compute layer is `HW_ACCELERATED`; only
   `FLATTEN_RESHAPE`/`PAD` glue may run on the soft core. Hardware layers that still need a CPU
   `im2col` prepass on stride/group edge cases are reported separately as `im2col_layers`.
3. **The mask is minimal** (optional probe): every strictly smaller preset mask either fails to
   compile, still requires bits the mask lacks, leaves at least one compute layer on the CPU, or
   increases the number of layers that need a CPU `im2col` prepass (`IM2COL_NEEDED`).
4. **The capability gate works**: loading the same package on a reduced mask returns
   `LITENPU_ERR_HW_CAPS_MISMATCH` from both the emulator and the C runtime.
5. **0-ULP** across `ir`, `emulator`, `c_sw` (and `xsim` when requested) on deterministic input
   distributions (`uniform`, `boundary`; one sample for `xsim`).

The proxies are compact versions of the architectures, not the pretrained checkpoints. They keep
the operator/feature profile and layout patterns; numeric accuracy of a real quantized checkpoint
is a separate evaluation using `bench/`.

### Typical cost

Because the runner now shares one C-runtime build and one `xsim` snapshot cache per
`HardwareConfig`, the full 41-row software sweep with minimality and gating takes well under a
minute on a modern 8-core host (the first row pays the one-time host C build). `xsim` is dominated
by one elaborated snapshot per distinct feature configuration plus one simulator run per row; use
`--models` to select a representative RTL subset per feature class if wall time matters.

---

## 4. RTL (xsim) notes

- The runner caches one elaborated snapshot per `HardwareConfig`; the first model pays the
  elaboration cost.
- The current xsim DRAM model caps the image at **4 MiB** for 128-bit DMA (`1<<18` words). The
  matrix proxies are far below this. If a real package exceeds it, reduce the model or use the
  emulator/C tiers for functional checks.
- Each sample starts a simulator process; the matrix runner uses one sample when `xsim` is
  requested. Do not sweep many distributions on large graphs — use `ir`/`emulator`/`c_sw` for the
  distribution sweep and `xsim` for structural confirmation.

---

## 5. Silicon

Use the harness's `fpga` tier or `bench/run_hw_test.py` on a deployment bundle. Rules:

- Pass `--hw-dir` produced by the same target/feature configuration (the compiler and runtime
  check the feature mask, tile geometry and on-chip arena).
- Prefer volatile SRAM load (`--load` / `openFPGALoader`); never write SPI flash unless the user
  explicitly asks.
- Run board access **serially** when sharing a programmer/UART.
- A passing result with CPU fallback is not proof that every layer was accelerated; check
  `hw_layers`/`cpu_layers` and the matrix suite's no-gated-fallback rule.

---

## 6. Adding a model or operator

1. Add the architecture proxy + catalog row in `test/model_matrix/` (see its README).
2. Run the row with `--tiers ir,emulator,c_sw`; fix the graph until required features are
   covered and no compute layer falls back.
3. Run `xsim` once for the row (or its closest feature-class representative).
4. Update `docs/feature_compatibility_matrix.md` and, if the canonical MACs/weights changed,
   `docs/performance_estimation.md`.
5. For a new operator, extend `compiler/onnx_frontend/` and add the corresponding RTL/CPU
   behavior; then add a harness `ModelSpec` so the operator gets the same 0-ULP sweep.
