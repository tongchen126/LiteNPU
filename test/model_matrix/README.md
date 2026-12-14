# `test/model_matrix` — Feature-Compatibility Matrix Verification

This folder owns the **executable evidence** behind [`docs/feature_compatibility_matrix.md`](../../docs/feature_compatibility_matrix.md):
a catalog of common edge/vision/language models, a compact ONNX proxy per model, a minimum
`HWFeature` mask per model, and a runner that compiles + simulates every row with **0-ULP
byte-exact** checks.

It deliberately does **not** modify any existing test or library code: it consumes the public
`test.harness` builders, `litenpu.compiler`, and `litenpu.common`.

**Current baseline (verified on the reference 8x8 configuration):** 41/41 rows pass the
`ir`/`emulator`/`c_sw` tiers with minimality and capability gating enabled, and 41/41 rows also
pass compiled Vivado `xsim` (one sample per row). See
[`docs/feature_compatibility_matrix.md`](../../docs/feature_compatibility_matrix.md#5-verification-evidence-snapshot)
for the evidence snapshot.

> **Two different geometries.** Verification (compile/0-ULP simulation) runs on the 8x8 @ 100 MHz
> array described below; the throughput/FPS estimates in `fps.py` and
> [`docs/performance_estimation.md`](../../docs/performance_estimation.md) are computed for a
> single **16x16 @ 133 MHz** array (256 MAC/cycle W8A8, 68.096 GOPS; 512 MAC/cycle and
> 136.192 GOPS with the W4A8 2x-K path). Only the estimator changed — the RTL evidence was not
> re-run on the wider array.

---

## 1. What is verified

For every catalog row the runner (`verify.py`):

1. **Builds** the compact ONNX QDQ proxy (architecture-faithful operator mix, scaled down so it
   simulates in seconds).
2. **Compiles** it for the declared minimum feature mask on the reference geometry:
   `tile 16x16x16`, `SIMD_K=8`, `LANES_N=8`, `DMA 128-bit` — the `8x8 @ 100 MHz` verification
   array (throughput estimates use 16x16 @ 133 MHz, see the note above).
3. **Checks feature coverage**: `package.required_features ⊆ declared mask`.
4. **Checks acceleration**: every compute layer has `LayerFlags.HW_ACCELERATED`; only structural
   glue (`FLATTEN_RESHAPE`, `PAD`) may stay on the soft core. The report also counts
   `im2col_layers`: HW layers that still need a CPU im2col materialization prepass (possible on
   stride/group edge cases). The minimality proof requires a lower mask not to *increase* that
   count.
5. **Proves minimality** (optional): every strictly smaller preset mask either fails to compile,
   still requires missing bits, or leaves a feature-gated layer on the CPU.
6. **Proves capability gating** (optional): loading the same package on a reduced mask raises
   `LITENPU_ERR_HW_CAPS_MISMATCH` in both `GoldenTileEmulator` and the C runtime.
7. **Runs simulation tiers** through `test.harness.pipeline.VerificationPipeline`:
   `ir`, `emulator`, `c_sw`, and optionally compiled Vivado `xsim`; all outputs must be
   byte-identical (0 ULP) to the IR reference.

> **No Python `migen.sim`.** `migen_sim` is intentionally rejected by this suite: it is far too
> slow for real graph sizes and multi-sample sweeps. Use `ir`/`emulator`/`c_sw` for fast logic
> and compiled Vivado `xsim` for RTL evidence. Every `xsim` row runs a **single** sample.

---

## 2. Commands

All artifacts go under `$LITENPU_BUILD_DIR` (default `build/`); no source file is written.

```sh
source env.sh

# List catalog rows
python3 test/model_matrix/run_matrix.py --list

# Print the 16x16 @ 133 MHz throughput table (JSON lines)
python3 test/model_matrix/run_matrix.py --throughput

# Fast full sweep (compile + ir/emulator/c_sw + minimality + gating)
python3 test/model_matrix/run_matrix.py \
  --tiers ir,emulator,c_sw \
  --work-dir build/model_matrix_sw \
  --out-json build/model_matrix_sw/report.json

# Selective RTL sweep (one sample per model; requires Vivado xsim)
python3 test/model_matrix/run_matrix.py \
  --models resnet18,mobilenetv3_small,bert_base,vit_b16,yolov8n_w4 \
  --tiers ir,emulator,c_sw,xsim \
  --work-dir build/model_matrix_xsim

# Only CNN rows
python3 test/model_matrix/run_matrix.py --cnn-only --tiers ir,emulator,c_sw
```

Useful flags: `--models`, `--families`, `--cnn-only`, `--no-minimal-check`, `--no-gating`,
`--seed`, `--quiet`. `LITEX_ENV_VIVADO` (or `vivado` on `PATH`) selects the xsim installation;
`LITENPU_BUILD_DIR` redirects all artifacts.

The fast unit gate (catalog/FPS invariants + representative compiles) is part of the canonical
suite:

```sh
python3 -m unittest test.model_matrix.test_model_matrix -v

# Opt in to the full software-tier sweep inside unittest
LITENPU_MATRIX_SIM=1 python3 -m unittest test.model_matrix.test_model_matrix -v
```

---

## 3. Files

| File | Purpose |
|---|---|
| `catalog.py` | `MatrixModel` rows: reference family, declared feature mask, input shape, proxy builder, canonical MACs/weights/layers/efficiency, source row in the reference study. |
| `models.json` | Shareable model-collection manifest generated from the catalog (features, shape, proxy builder, canonical costs, estimated throughput). A unit test keeps it in sync. |
| `builders.py` | Compact ONNX QDQ proxies built on `test.harness.models.OnnxQDQGraphBuilder`. |
| `fps.py` | Transparent 16x16 @ 133 MHz first-order throughput model. |
| `verify.py` | Per-row compile/feature/gating/0-ULP verifier + JSON report + CLI. |
| `run_matrix.py` | Thin CLI wrapper that works from any working directory. |
| `test_model_matrix.py` | Fast invariants + optional full-sweep unittest. |

---

## 4. Proxies vs. real checkpoints

The proxies are **not** the pretrained checkpoints. They preserve:

- the operator/feature profile of the family (conv/pool/DW/SE/residual/concat/resize/attention/
  norm/W4 group quant),
- the tensor-rank and layout patterns that trigger hardware paths,
- odd/unaligned boundaries where they matter.

They reduce spatial resolution, width, depth and sequence length so that a full row compiles and
simulates quickly. Numeric accuracy of a real INT8/W4 checkpoint is a separate evaluation
(see `bench/`); the matrix answers *"does this architecture map to this feature set and run
bit-exactly?"*.

The throughput numbers use the **canonical reference model** (e.g. ResNet-18 at 224x224), not the
small proxy shape. Camera-ready MAC counts and bandwidth assumptions are documented in
`fps.py` and `docs/performance_estimation.md`.

---

## 5. Adding a model

1. Add a builder in `builders.py` using `OnnxQDQGraphBuilder` (or reuse an existing parametric
   builder).
2. Add a `MatrixModel` row in `catalog.py` with the declared mask, proxy input shape, canonical
   MACs/weights/layers, efficiency, `is_cnn`, `w4`, reference and notes.
3. Run the CLI for that row and adjust the graph until:
   - `required_features ⊆ declared mask`,
   - no feature-gated CPU fallback,
   - the lower-mask probe reports the declared mask as minimal,
   - `ir == emulator == c_sw` (and `xsim` when required) at 0 ULP.
4. Update `docs/feature_compatibility_matrix.md` and `docs/performance_estimation.md`.
