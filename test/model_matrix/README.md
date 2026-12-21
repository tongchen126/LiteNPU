# `test/model_matrix` — Feature-Compatibility Matrix Verification

This folder owns the **executable evidence** behind [`docs/feature_compatibility_matrix.md`](../../docs/feature_compatibility_matrix.md):
a catalog of common edge/vision/language models, a compact ONNX proxy per model, a minimum
`HWFeature` mask per model, and a runner that compiles + simulates every row with **0-ULP
byte-exact** checks.

It deliberately does **not** modify any existing test or library code: it consumes the public
`test.harness` builders, `litenpu.compiler`, and `litenpu.common`.

**Current baseline (reference 8x8 configuration):** matrix rows are compiled through the v6
single-plan package API; the runner supports the canonical `ir` / `emulator` / `mockplan` v6
software tiers with minimality and capability gating enabled. Required representative proxies,
W4 proxies, and the **full 41-row catalog 3-tier sweep pass 41/41 0-ULP** in Phase 4
implementation logs (see the Phase 4 coverage note below and
[`docs/feature_compatibility_matrix.md`](../../docs/feature_compatibility_matrix.md#5-verification-evidence-snapshot)).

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
2. **Compiles** it through the v6 `compile_onnx_to_package` / `CompiledPackage` compiler API
   for the declared minimum feature mask on the reference geometry:
   `tile 16x16x16`, `SIMD_K=8`, `LANES_N=8`, `DMA 128-bit` — the `8x8 @ 100 MHz` verification
   array (throughput estimates use 16x16 @ 133 MHz, see the note above).
3. **Checks feature coverage**: `parsed_package.required_features ⊆ declared mask` and the
   emitted v6 `Plan`/wire package step kinds/engines/payload kinds agree with the normalized
   layout, with valid payload/OpRecord references into LCP2 `CONSTANTS`.
4. **Checks acceleration**: every compute layer is a `COMPUTE_HW` v6 step (with its
   `LayerFlags.HW_ACCELERATED` flag); only structural glue (`FLATTEN_RESHAPE`, `PAD`) may stay
   on the soft core. The report also counts `im2col_layers`: HW layers that still need a CPU
   im2col materialization prepass (possible on stride/group edge cases). The minimality proof
   requires a lower mask not to *increase* that count.
5. **Proves minimality** (optional): every strictly smaller preset mask either fails to compile,
   still requires missing bits, or leaves a feature-gated layer on the CPU.
6. **Proves capability gating** (optional): loading the same v6 package on a reduced mask is
   rejected by the v6 `GoldenTileEmulator` (runtime capability gating is verified separately).
7. **Runs the canonical v6 software tiers** through `test.harness.pipeline.VerificationPipeline`:
   `ir`, `emulator`, and `mockplan`; all outputs must be byte-identical (0 ULP) to the IR
   reference.

> **Canonical software tiers only.** This suite supports `ir`, `emulator`, and `mockplan`;
> removed legacy tiers (e.g. `c_sw`, `migen_sim`, `xsim`, `fpga`) and unknown tiers are rejected
> deterministically with `ValueError`.
>
> **Phase 4 coverage note (working tree; independently verified PASS `V-STATIC-P4`/`V-SIM-P4`;
> ready for the Phase 4 commit — no commit hash claimed):** default CLI tiers are
> `ir,emulator,mockplan`. Required proxies (`resnet18`, `mobilenetv3_small`, `bert_base`,
> `vit_b16`, `yolov8n_w4`) and W4 proxies (`vit_w4`, `resnet18_w4`, `smollm2_w4`, `yolov8n_w4`)
> pass 3-tier 0-ULP in evidence (`build/refactor/P4/TESTC/matrix/report.json`,
> `build/refactor/P4/WP5C/models*/report.json`). **Full 41-row catalog 3-tier sweep passes 41/41
> (failed_models=0, checked_bytes=37404, 0-ULP)** in `build/refactor/P4/WP5C/full/report.json`.
> `mockplan` implements full CPU/layout opcode coverage including `CONV_TRANSPOSE2D`,
> `RESIZE_BILINEAR`, `GROUPNORM`, `WHERE_SELECT`, `PRELU`, and standalone
> `QUANTIZE_INPUT`/`DEQUANTIZE_OUTPUT`; truly unknown/unsupported opcodes fail loudly
> (`MockPlanUnsupportedError`) rather than silently skipping. Independent verification PASSED:
> `V-STATIC-P4` zero remaining defects (`build/refactor/verify/P4/static/report_r2.md`, original
> `report.md`) and `V-SIM-P4` PASS (`build/refactor/verify/P4/sim/report_r2.md` and `report_r3.md`,
> original `report.md`; final delta 19/19 tests 0 skips, manifest SHA matches emulator, frozen
> `.bin` unchanged); 63 root `test/test_*.py` files; one existing documented opt-in
> `LITENPU_MATRIX_SIM=1` skip remains.

---

## 2. Commands

All artifacts go under `$LITENPU_BUILD_DIR` (default `build/`); no source file is written.

```sh
source env.sh

# List catalog rows
python3 test/model_matrix/run_matrix.py --list

# Print the 16x16 @ 133 MHz throughput table (JSON lines)
python3 test/model_matrix/run_matrix.py --throughput

# Full sweep (v6 compile + ir/emulator/mockplan + minimality + gating)
python3 test/model_matrix/run_matrix.py \
  --tiers ir,emulator,mockplan \
  --work-dir build/model_matrix_sw \
  --out-json build/model_matrix_sw/report.json

# Selective sweep
python3 test/model_matrix/run_matrix.py \
  --models resnet18,mobilenetv3_small,bert_base,vit_b16,yolov8n_w4 \
  --tiers ir,emulator,mockplan \
  --work-dir build/model_matrix_sel

# Only CNN rows
python3 test/model_matrix/run_matrix.py --cnn-only --tiers ir,emulator,mockplan
```

Useful flags: `--models`, `--families`, `--cnn-only`, `--no-minimal-check`, `--no-gating`,
`--seed`, `--quiet`. `LITENPU_BUILD_DIR` redirects all artifacts.

The fast unit gate (catalog/FPS invariants + representative compiles) is part of the canonical
suite:

```sh
python3 -m unittest test.model_matrix.test_model_matrix -v

# Opt in to the full software-tier sweep inside unittest (one existing opt-in skip without this flag)
LITENPU_MATRIX_SIM=1 python3 -m unittest test.model_matrix.test_model_matrix -v
```

---

## 3. Files

| File | Purpose |
|---|---|
| `catalog.py` | `MatrixModel` rows: reference family, declared feature mask, input shape, proxy builder, canonical MACs/weights/layers/efficiency, source row in the reference study. |
| `models.json` | Shareable model-collection manifest generated from the catalog (features, shape, proxy builder, canonical costs, estimated throughput). A unit test keeps it in sync. |
| `builders.py` | Compact ONNX QDQ proxies built on `litenpu.model_builders.OnnxQDQGraphBuilder` (re-exported as `test.harness.models.OnnxQDQGraphBuilder`). |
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
   - `ir == emulator == mockplan` at 0 ULP via the v6 pipeline.
4. Update `docs/feature_compatibility_matrix.md` and `docs/performance_estimation.md`.
