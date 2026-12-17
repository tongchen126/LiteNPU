# Feature Compatibility Matrix

Use this guide to pick the smallest `--features` mask for a model family, see which architectures are verified bit-exact in host-tier checks, and check expected throughput on the reference `16×16 @ 133 MHz` array.

Every supported row below has a compact ONNX proxy in [`test/model_matrix/`](../test/model_matrix/README.md) compiled for that mask and checked bit-for-bit across the canonical v6 host software tiers (`ir`, `emulator`, `mockplan`; see §2/§5 for the historical Phase 4 sweep record), extending the architecture study in local `doc/20261211_edge_model_feature_matrix.md` (which isn't shipped in public checkouts). Phase 7 implementation in the working tree was independently verified PASS host-only (`V-STATIC-P7` `build/refactor/verify/P7/static/report.md`; `V-SIM-P7` `build/refactor/verify/P7/sim/report.md`: 169 fresh test-runs, 0 failures/errors/executed skips, 4 reused-with-hash suites; no Phase 7 commit hash claimed; see [`README.md`](README.md)); Phase 7's generator/loader/kernel/runtime/backend work does not change the model rows or host-tier evidence claimed here. No board/hardware test was performed in Phase 7 verification (ORCH post-P7 hardware test pending/separate). RTL simulation and physical-board evidence are deferred to later phases (final board verification is planned for Phase 8 `V-HW-FINAL`) and are not claimed as current evidence here.

> **Note on model accuracy:** A verified row means the architecture's ops map to hardware and run bit-exact—not that every INT8/W4 checkpoint or quantization recipe will meet your task accuracy target.

---

## 1. What `HWFeature` is

`HWFeature` is a **static hardware capability mask** chosen when the FPGA gateware is built
(`--features`). It is not a runtime option and cannot change without a new bitstream. The compiler
records the features a package actually requires, and the runtime rejects a package whose
requirements are not covered by the bitstream (`LITENPU_ERR_HW_CAPS_MISMATCH`).

| Bit | Name | Hardware added | Typical graph operations |
|---:|---|---|---|
| `0x00` | `CORE_BASE` | Output-stationary INT8 GEMM/Conv array, INT32 accumulator, requant/activation epilogue, CommandRing | Dense/Linear/MatMul, 1×1 Conv lowered to GEMM |
| `0x01` | `POINTWISE` | 256-byte programmable LUT, UINT8/asymmetric zero-point, elementwise Add/Mul, 2D DMA ops | GELU/SiLU/HardSwish/Mish, residual Add, SE broadcast Mul, Concat, Slice, Pad, nearest Resize, Gather |
| `0x02` | `SPATIAL2D` | On-the-fly im2col / dilated window, depthwise Conv, pooling | k>1 Conv2D, DWConv, Max/Avg/GlobalAvgPool |
| `0x04` | `TRANSFORMER` | 2D transpose, dynamic activation×activation BMM, LayerNorm/RMSNorm, row Softmax | Attention, BMM, LayerNorm, RMSNorm, Softmax |
| `0x08` | `LOWBIT` | Online INT4/UINT4 unpack, per-channel/group scales | W4A8 GEMM/Conv, `MatMulNBits`, group quantization |

Composite presets (the ones users should normally select):

| Preset | Mask | Meaning |
|---|---:|---|
| `CORE_BASE` | `0x0` | Smallest array; linear-only graphs |
| `POINTWISE` | `0x1` | Core + LUT/elementwise/DMA2D |
| `SPATIAL2D` | `0x2` | Core + convolution/pooling |
| `CNN` | `0x3` | Default; convolution + pointwise glue |
| `SEQ_TF` | `0x5` | Sequence attention + pointwise |
| `VIT` | `0x7` | Convolution + attention + pointwise |
| `CNN+LOWBIT` | `0xB` | CNN with W4A8 weights |
| `SEQ_TF+LOWBIT` | `0xD` | Sequence model with W4A8 weights |
| `FULL` | `0xF` | Everything |

Expressions are accepted by `--features` and `HWFeature.parse()`: `CNN`, `CNN+LOWBIT`,
`FULL-TRANSFORMER`, `POINTWISE+SPATIAL2D`, `0x7`, etc. `CORE_BASE` is the absence of optional
bits; adding a bit is monotonic.

> Build manifests may spell a composite mask as its atomic bits (for example
> `POINTWISE+SPATIAL2D+LOWBIT` instead of `CNN+LOWBIT`) because `HWFeature.format_expr()` only
> canonicalizes the four stock presets. Compare masks numerically (`0x0…0xF`) when in doubt; the
> matrix uses preset names for readability.

### Minimum-mask rule used here

A row's mask is the **smallest preset that compiles the graph with every compute layer
accelerated**. Concretely, the matrix suite verifies:

- `package.required_features ⊆ declared mask`,
- no feature-gated layer (`CONV2D`, `DEPTHWISE_CONV2D`, `GEMM`, `BATCHED_MATMUL`, `LAYERNORM`,
  `RMSNORM`, `SOFTMAX`, `LUT_ACT`, `ELEMWISE_*`, `CONCAT`, `SLICE`, `RESIZE_NEAREST`, `GATHER`,
  `MAXPOOL2D`, …) is left on the CPU; only `FLATTEN_RESHAPE`/`PAD` glue may fall back. Some
  hardware layers can still require a CPU `im2col` materialization prepass on stride/group edge
  cases (`IM2COL_NEEDED`); the runner reports them as `im2col_layers`,
- a lower-mask probe either fails to compile, still requires missing bits, leaves at least one
  compute layer on the CPU, **or increases the number of hardware layers that need a soft-core
  `im2col` materialization prepass** (`LayerFlags.IM2COL_NEEDED`). The last rule is what makes
  `SPATIAL2D` necessary for k>1 convolutions even though the GEMM itself can still run on the
  array.

Some graphs need explicit layout hygiene to reach hardware paths: channel strides/counts on
`Concat`/`Slice`/`Resize`/`Pad`/pooling must be 16-byte aligned on this DMA width. That is an
export/lowering detail, not a new feature bit.

---

## 2. Verification method (summary)

> **Phase 4 implementation status (working tree; independently verified PASS `V-STATIC-P4`/`V-SIM-P4`;
> ready for the Phase 4 commit — no commit hash claimed):** the matrix suite compiles v6-only
> packages and supports the canonical `ir`,
> `emulator`, and `mockplan` tiers. Required representative proxies and W4 proxies pass all three
> tiers 0-ULP in implementation logs, and the **full 41-row 3-tier sweep passes 41/41
> (failed_models=0, checked_bytes=37404, 0-ULP)** in `build/refactor/P4/WP5C/full/report.json`
> (one existing opt-in `LITENPU_MATRIX_SIM` skip remains). `mockplan` implements full CPU/layout
> opcode coverage; truly unknown/unsupported opcodes fail loudly rather than silently skipping.
> RTL and hardware/board evidence is deferred to later phases (final board verification is planned
> for Phase 8) and is not claimed as current here.

- **Proxies, not checkpoints.** Each row has a compact ONNX QDQ proxy that preserves the family's
  operator mix, ranks and layout patterns, scaled down so it compiles and simulates quickly.
- **Reference geometry:** `tile_m=n=k=16`, `SIMD_K=8`, `LANES_N=8`, 128-bit DMA — the 8×8 array.
- **Tiers:** `ir` (Graph IR), `emulator` (independent v6 `GoldenTileEmulator`), and `mockplan`
  (v6 mechanical ExecutionPlan runtime with full CPU/layout opcode coverage including
  `CONV_TRANSPOSE2D`, `RESIZE_BILINEAR`, `GROUPNORM`, `WHERE_SELECT`, `PRELU`, standalone
  `QUANTIZE_INPUT`/`DEQUANTIZE_OUTPUT`). All quantized outputs must be byte-identical (0-ULP) for
  the requested tiers. Truly unknown/unsupported operations in `mockplan` fail loudly; no silent skip.
- **Gating:** the same package loaded on a reduced mask must be rejected with
  `LITENPU_ERR_HW_CAPS_MISMATCH` by the v6 emulator.

Reproduce:

```sh
source env.sh
python3 test/model_matrix/run_matrix.py --tiers ir,emulator,mockplan \
  --work-dir build/model_matrix --out-json build/model_matrix/report.json

# Selective all-tier sweep for the required representative rows
python3 test/model_matrix/run_matrix.py \
  --models resnet18,mobilenetv3_small,bert_base,vit_b16,yolov8n_w4 \
  --tiers ir,emulator,mockplan --work-dir build/model_matrix_selective
```

---

## 3. Verified model matrix

Legend: **Mask** = minimum feature preset; **Verified** lists the host software tiers that passed bit-exact checks for the proxy; **Est.** is the first-order **16×16 @ 133 MHz** estimate (FPS for CNN rows, inferences/s otherwise; LLM decode tok/s is in [`performance_estimation.md`](performance_estimation.md)). Reference row numbers point to `doc/20261211_edge_model_feature_matrix.md`. **The speed is only an estimate, as actual performance is limited by both the hardware and software stacks.**

| # | Family | Representative models | Mask | Proxy graph | Verified | Est. @16×16/133 MHz | Notes |
|---:|---|---|---|---|---|---:|---|
| 1 | Linear/MLP | DLinear, N-BEATS | `CORE_BASE` | 2-layer MLP | ir/emulator | 5,054 inf/s | Pure GEMM + ReLU; reference row 88 |
| 2 | Recommender | DLRM, Wide&Deep | `POINTWISE` | Embedding Gather + MLP | ir/emulator | 1,917 inf/s | Gather is a DMA2D row gather; row 94 |
| 3 | Classification | LeNet-5, MNIST-8 | `SPATIAL2D` | Conv/MaxPool/FC | ir/emulator | 3,822 FPS | ReLU only; canonical 32² MACs; row 1 |
| 4 | Classification | MobileNetV1 | `SPATIAL2D` | DW/PW stack | ir/emulator | 23.6 FPS | No residual, ReLU; row 4 |
| 5 | KWS | DS-CNN | `SPATIAL2D` | DW/PW + pool + FC | ir/emulator | 915 FPS | Small speech CNN; row 65 |
| 6 | Classification | VGG16/19 | `SPATIAL2D` | Conv stacks + MaxPool | ir/emulator | 1.21 FPS | No pointwise ops required; row 2 |
| 7 | Classification | ResNet-18/34/50 | `CNN` | Residual stages + GAP | ir/emulator | 11.2 FPS | Reference CNN preset; row 3 |
| 8 | Classification | MobileNetV2 | `CNN` | Inverted residuals | ir/emulator | 43.1 FPS | DW + residual Add + ReLU6; row 5 |
| 9 | Classification | MobileNetV3-S/EfficientNet | `CNN` | MBConv + SE + HardSwish/Swish | ir/emulator | 170 / 32.9 FPS | SE broadcast Mul + LUT; rows 6, 8 |
| 10 | Classification | ShuffleNetV2 | `CNN` | Split branches + Slice/Concat shuffle | ir/emulator | 94.1 FPS | Channel permutation via Slice+Concat; row 9 |
| 11 | Classification | DenseNet-121 | `CNN` | Dense concat blocks | ir/emulator | 5.84 FPS | 16-channel-aligned concat; row 11 |
| 12 | Detection | YOLOv5n/YOLOv5s | `CNN` | SiLU + SPPF + nearest + Concat | ir/emulator | 3.39 FPS | 640×640 MACs; row 21 |
| 13 | Detection | YOLOv8n/s/m, YOLOv10n, YOLO11n | `CNN` | Same neck/SPPF primitives | ir/emulator | 3.49 FPS | 640×640 MACs; rows 22–23 |
| 14 | Detection | YOLOX-Nano/Tiny | `CNN` | Focus Slice/Concat + SPP | ir/emulator | 14.8 FPS | 416×416; row 24 |
| 15 | Detection | SSDLite-MobileNetV3 | `CNN` | DW backbone + multi-scale heads | ir/emulator | 22.0 FPS | Stride-preserving feature maps; row 26 |
| 16 | Segmentation | U-Net (nearest/conv up) | `CNN` | Encoder/decoder + skip Concat | ir/emulator | 0.56 FPS | 256×256; row 38 |
| 17 | Depth | FastDepth | `CNN` | MobileNet encoder + nearest decoder | ir/emulator | 33.0 FPS | 224×224; row 99 |
| 18 | Enhancement | Zero-DCE/++ | `CNN` | Conv stack + long skips | ir/emulator | 83.4 FPS | 256×256; row 48 |
| 19 | Speech ASR | Citrinet | `CNN` | Conv TDS + SE + GAP | ir/emulator | 3.40 FPS | ~30 s utterance MACs; row 64 |
| 20 | NLP | BERT-base/large, RoBERTa, ALBERT | `SEQ_TF` | LayerNorm + MHSA + GELU FFN | ir/emulator | 0.45 inf/s | S=128 canonical; row 70 |
| 21 | NLP | GPT-2 small | `SEQ_TF` | Learned pos + causal MHSA + GELU | ir/emulator | 0.32 inf/s | S=128; row 75 |
| 22 | NLP | T5-small, BART-base | `SEQ_TF` | Additive rel-pos + attention + FFN | ir/emulator | 0.66 inf/s | Cross-attention uses the same BMM/softmax; row 76 |
| 23 | LLM | Llama-3.2-1B, TinyLlama, Qwen2.5-0.5B | `SEQ_TF` | RMSNorm + causal MHSA + SwiGLU | ir/emulator | 0.16 inf/s · 4.87 tok/s | UINT8 prefill S=32; row 78 |
| 24 | LLM | SmolLM2-135M/360M W4 | `SEQ_TF+LOWBIT` | W4 group-quant causal decoder | ir/emulator | 2.37 inf/s · 72.16 tok/s | Native W4 LLaMA block; row 77 |
| 25 | Vision Transformer | ViT-B/16, DeiT-Small | `VIT` | Patch Conv + CLS + MHSA/MLP | ir/emulator | 0.58 inf/s | S=197 canonical; row 16 |
| 26 | ConvNet+LN | ConvNeXt-Tiny/Small | `VIT` | Patch Conv + LN + GELU MLP | ir/emulator | 3.05 FPS | 7×7 DW + LayerNorm; row 15 |
| 27 | Detection | DETR-R50 | `VIT` | ResNet backbone + transformer encoder | ir/emulator | 0.17 inf/s | Standard (non-deformable) attention; row 29 |
| 28 | Speech ASR | Whisper-tiny/base/small | `VIT` | Conv1d front-end + MHSA encoder/decoder | ir/emulator | 3.40 inf/s | KV-cache path; row 61 |
| 29 | Speech | wav2vec2/HuBERT/WavLM-base | `VIT` | Conv feature extractor + MHSA | ir/emulator | 1.28 inf/s | k≤10, s≤5 conv; row 62 |
| 30 | Multimodal | CLIP ViT-B/32 (vision tower) | `VIT` | Coarse patch Conv + attention | ir/emulator | 2.32 inf/s | Patch assembly; row 85 |
| 31 | Time series | PatchTST | `SEQ_TF` | Channel tokens + patches + MHSA | ir/emulator | 25.4 inf/s | Reference study says VIT; graph needs only SEQ_TF; row 89 |
| 32 | Classification | ResNet-18 W4A8 | `CNN+LOWBIT` | Residual CNN with INT4 weights | ir/emulator | 20.4 FPS | 2× array rate vs W8; row 3 + W4 |
| 33 | Detection | YOLOv8n W4A8 | `CNN+LOWBIT` | SPPF/nearest neck + W4 Conv | ir/emulator | 6.94 FPS | 640×640; row 22 + W4 |
| 34 | Vision Transformer | Hybrid ViT W8/W4 | `FULL` | ViT with W4 attention/MLP | ir/emulator | 1.16 inf/s | Exercises all four bits; row 16 + W4 |
| 35 | Classification | SqueezeNet1.1 | `CNN` | Fire modules (squeeze/expand + Concat) | ir/emulator | 20.1 FPS | Multi-way Concat; row 10 |
| 36 | Detection | RetinaNet-R50, FCOS-R50 | `CNN` | Backbone + nearest FPN Concat | ir/emulator | 0.45 FPS | Multi-scale FPN; row 27 |
| 37 | Pose/face | MoveNet, BlazePose, BlazeFace | `CNN` | Two-scale DW backbone + nearest fuse | ir/emulator | 71.9 FPS | 17-keypoint head; row 33 |
| 38 | OCR | PP-OCRv4 det (DBNet) | `CNN` | Conv encoder + nearest FPN decoder | ir/emulator | 6.78 FPS | 1-channel probability head; row 54 |
| 39 | OCR | PP-OCRv4 rec (SVTR-LCNet) | `VIT` | LCNet conv stem + SVTR attention | ir/emulator | 49.8 inf/s | CTC-style per-token head; row 55 |
| 40 | Speech ASR | Conformer (WeNet) | `VIT` | Conv subsampling + transformer encoder | ir/emulator | 2.55 inf/s | ~30 s utterance MACs; row 63 |

> Rows 35–40 extend the catalog to multi-scale detection, pose/face, OCR and Conformer-style
> speech, so every supported category in the reference study has at least one simulated proxy.

> The catalog contains 41 proxies arranged in 40 rows (MobileNetV3 and EfficientNet share one
> row). It is generated from the catalog in `test/model_matrix/catalog.py`. The same rows are
> available as JSON via `python3 test/model_matrix/run_matrix.py --throughput`; verification
> evidence (tiers, checked bytes, required features, HW/CPU layer counts, timings) is in the
> report JSON written by the runner.

### Coverage by mask

| Mask | Rows | Model roles |
|---|---:|---|
| `CORE_BASE` | 1 | Linear/MLP forecasting |
| `POINTWISE` | 1 | Embedding/recommender MLP |
| `SPATIAL2D` | 4 | LeNet, MobileNetV1, DS-CNN, VGG |
| `CNN` | 18 | ResNet, MobileNetV2/V3, EfficientNet, ShuffleNet, DenseNet, SqueezeNet, YOLO family, RetinaNet/FCOS, SSD, U-Net, FastDepth, Zero-DCE, Citrinet, MoveNet, PP-OCR det |
| `SEQ_TF` | 5 | BERT, GPT-2, T5, Llama-1B, PatchTST |
| `SEQ_TF+LOWBIT` | 1 | SmolLM2 W4 |
| `VIT` | 8 | ViT-B/16, ConvNeXt, DETR, Whisper, wav2vec2, CLIP, PP-OCR rec, Conformer |
| `CNN+LOWBIT` | 2 | ResNet-18 W4, YOLOv8n W4 |
| `FULL` | 1 | Hybrid ViT W8/W4 |

---

## 4. Families that need a graph rewrite or new hardware

These are not in the verified catalog. They appear in the reference study with `⚠`/`❌`; the
reasons are architectural, not tuning issues. They can still run by falling back to the soft core,
but the fallback is not "hardware acceleration".

| Family (examples) | Reference verdict | Root cause | Practical path |
|---|---|---|---|
| Swin-T/S/B, SwinIR, Donut | ❌ | Window attention with relative-position bias needs broadcast-add and per-window roll/copy; dispatch count explodes | Rewrite to global/local attention, or add a window-bias primitive |
| SegFormer, DeepLabV3+, BiSeNetV2, PP-LiteSeg | ❌ | Bilinear/trilinear resize (column direction needs +1-byte offsets; DMA is 16 B aligned) | Export with nearest resize, or add an interpolating DMA engine |
| Stable Diffusion UNet/VAE | ❌ | GroupNorm + 512² self-attention (S=4096) + transposed conv + no FP16 path | Large architectural change; not a feature-bit fix |
| SAM, MobileSAM mask decoder | ⚠ | Patch-16 assembly + deconvolution/pixel-shuffle reorder | Fuse sub-pixel writes into the producer; graph rewrite |
| Pix2Pix-style generators (modulated conv) | ❌ | Per-sample dynamic weights; the NPU weight path is static | Keep generator on CPU/GPU |
| CRNN/DeepSpeech2, Mamba/RWKV | ❌ | Recurrent/SSM state updated per time step; no sequential state hardware | Use transformer variants, or host-side loop |
| Mixtral/MoE, Qwen-MoE | ❌ | Router top-k + token scatter; hardware reads but does not write indices | Dense model or host-side routing |
| XGBoost/LightGBM (TreeEnsemble) | ❌ | Branching tree traversal, not dataflow | Keep on CPU |
| PointNet/PointNet++, PointPillars/VoxelNet | ❌ | Global max + set abstraction / voxel scatter | Not a tile-dataflow workload |
| PatchCore, RT-DETR, EfficientDet-Lite | ❌ | Nearest-neighbor memory search, deformable attention/`grid_sample`, bilinear BiFPN | New sampling/search primitives |
| Deconvolution-heavy segmentation (ConvTranspose stride-2) | ⚠ | Sub-pixel interleave needs byte-granular scatter | Producer `out_row_stride` fusion + per-row dispatch, or nearest/conv decode |
| PReLU-heavy face models (ArcFace, RetinaFace) | ⚠ | PReLU is not a single-pass LUT; needs multi-pass clamp + per-channel Mul | Convert to LeakyReLU, or add a PReLU primitive |
| Very long context (Llama-3.1 128K) | ❌ | Softmax row width > 4096-byte row buffer | FlashAttention-style tiled online reduction |

For the complete architecture-level verdict on ~190 models, see the local design note
`doc/20261211_edge_model_feature_matrix.md` and the hardware-constraint study
`doc/20261211_hw_capability_and_frontend_integration_study.md` (not part of a public checkout).
The executable, maintained subset is the table above and `test/model_matrix/`.

---

## 5. Verification evidence snapshot

Host-tier results use the **verification** geometry: reference `16×16×16` tile / `SIMD_K=8` /
`LANES_N=8`. The *throughput estimates* in §3 use a different, wider **estimation** geometry
(`SIMD_K=LANES_N=16` @ 133 MHz, see [`performance_estimation.md`](performance_estimation.md));
the two must not be conflated.

- **Historical 2-tier snapshot (`ir`, `emulator`; pre-Phase-4 baseline):** **41/41 rows pass**,
  74,808 checked output bytes bit-exact (0 ULP), with minimality and capability-gating proofs
  enabled. This remains the prior two-tier reference, not a fresh 3-tier claim.
- **Current Phase 4 implementation/verification evidence (working tree; `V-STATIC-P4`/`V-SIM-P4` independently verified PASS; ready for the Phase 4 commit — no commit hash claimed):**
  - Required representative proxies (`resnet18`, `mobilenetv3_small`, `bert_base`, `vit_b16`,
    `yolov8n_w4`): **5/5 pass** across `ir`/`emulator`/`mockplan` on `uniform,boundary`
    (6,524 checked bytes, 0-ULP; `build/refactor/P4/TESTC/matrix/report.json`).
  - W4 proxies (`vit_w4`, `resnet18_w4`, `smollm2_w4`, `yolov8n_w4`): **4/4 pass** across all
    three tiers on `uniform` (3,540 checked bytes, 0-ULP; `build/refactor/P4/WP5C/models_w4/report.json`).
  - Full 41-row **3-tier** sweep: **41/41 pass** (`failed_models=0`, `checked_bytes=37404`,
    `uniform`, 0-ULP across `ir`/`emulator`/`mockplan`;
    `build/refactor/P4/WP5C/full/report.json`). `mockplan` implements full CPU/layout opcode
    coverage including `CONV_TRANSPOSE2D`, `RESIZE_BILINEAR`, `GROUPNORM`, `WHERE_SELECT`,
    `PRELU`, and standalone `QUANTIZE_INPUT`/`DEQUANTIZE_OUTPUT`; truly unknown/unsupported
    opcodes fail loudly (`MockPlanUnsupportedError`), never silently skip. Independent Phase 4
    verification PASSED: `V-STATIC-P4` zero remaining defects
    (`build/refactor/verify/P4/static/report_r2.md`, original `report.md`; static gates
    `git diff --check`, `gen_contracts --check`, `check_layers` 138/138/0, strict C99/key py_compile,
    no RTL/target changes all PASS) and `V-SIM-P4` PASS
    (`build/refactor/verify/P4/sim/report_r2.md` and `report_r3.md`, original `report.md`; final
    emulator-flags delta fresh 19/19 tests 0 skips, manifest SHA matches emulator, frozen `.bin`
    unchanged; prior fresh reused per policy: core gate 238 pass + one documented opt-in
    `LITENPU_MATRIX_SIM` skip, R1/R2-SIM 3-tier 0-ULP 2 samples/24B, required-5/full-41 matrix
    3-tier 0-ULP, C mock CommandRing 0-ULP, plan budget, build matrix; no board tests/no large
    `migen.sim`). Full 41/41 3-tier sweep passes, required-5/W4 proxies pass, 63 test files, one
    documented opt-in skip; ready for the Phase 4 commit (no commit hash claimed).
- **RTL and board evidence:** deferred to later phases. Final board verification is planned for
  Phase 8; no current RTL cycle/stall telemetry or physical-board sign-off is claimed by this
  host-tier snapshot.
- Evidence is reproducible from the checkout: the runner prints a one-line
  `[MATRIX PASS] models=… checked_bytes=…` summary and writes a machine-readable report with
  `required_features`, `hw_layers`, `glue_layers`, `im2col_layers`, `minimal_mask_ok`,
  `gating_masks_rejected`, per-tier telemetry and timings.

> Generated reports and models are build artifacts and are intentionally not committed. The
> command above is the source of truth; re-run it on your machine and compare the summary. The
> machine-readable model collection (features, input shape, proxy builder, canonical cost and
> estimated throughput per row) is committed as
> [`test/model_matrix/models.json`](../test/model_matrix/models.json).

---

## 6. Caveats

1. **Proxy shapes differ from production shapes.** A proxy uses e.g. 16×16 images and small
   channel counts. It proves the operator/feature mapping and bit-exact execution, not the
   throughput of the full-resolution checkpoint. FPS uses canonical MACs, not proxy MACs.
2. **Alignment matters.** The verified graphs keep `Concat`/`Slice`/`Resize`/pooling channel
   strides 16-byte aligned. Unaligned exports can lose hardware acceleration even when the
   feature mask is sufficient; inspect per-layer HW flags before deployment.
3. **Quantization accuracy is out of scope.** INT8/W4 error, calibration and per-channel schemes
   must be evaluated on the real checkpoint with `bench/`.
4. **CPU fallback is allowed by the default runtime policy.** A model can "run" with fallback layers
   on a smaller mask; the matrix's no-gated-fallback rule is stricter and is what the "minimum
   mask" column means.
5. **The 16×16/133 MHz estimate is first-order.** See
   [`performance_estimation.md`](performance_estimation.md) for formulas, assumptions and how to
   re-run for another array/clock. The verification evidence above was collected at 8×8/100 MHz.
