# Feature Compatibility Matrix

This document answers two questions:

1. **Which hardware feature set does a given model family need?**
2. **What was actually verified on that feature set — and how fast is it expected to run on the
   reference 16×16 array at 133 MHz?**

It extends the architecture-level study in the local design note
`doc/20261211_edge_model_feature_matrix.md` (design notes under `doc/` are not shipped in a public
checkout) with an executable catalog: every supported row below has a compact ONNX proxy in
[`test/model_matrix/`](../test/model_matrix/README.md) that is compiled for the declared mask and
simulated with **0-ULP byte-exact** checks.

> Accuracy of a real INT8/W4 checkpoint is a separate question. A row marked verified means the
> architecture's operator/feature profile maps to hardware and runs bit-exactly; it does not mean
> every export or quantization recipe achieves acceptable task accuracy.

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

- **Proxies, not checkpoints.** Each row has a compact ONNX QDQ proxy that preserves the family's
  operator mix, ranks and layout patterns, scaled down so it compiles and simulates quickly.
- **Reference geometry:** `tile_m=n=k=16`, `SIMD_K=8`, `LANES_N=8`, 128-bit DMA — the 8×8 array.
- **Tiers:** `ir` (Graph IR), `emulator` (`GoldenTileEmulator`), `c_sw` (real C99 runtime + SW
  tile HAL), and compiled Vivado `xsim` (real `TileEngine` + `TensorDMA`). All quantized outputs
  must be byte-identical.
- **No Python `migen.sim`:** it is too slow for real graph sizes; the matrix suite rejects it.
  `xsim` rows run a single deterministic sample; the distribution sweep uses the fast tiers.
- **Gating:** the same package loaded on a reduced mask must be rejected with
  `LITENPU_ERR_HW_CAPS_MISMATCH` by both the emulator and the C runtime.

Reproduce:

```sh
source env.sh
python3 test/model_matrix/run_matrix.py --tiers ir,emulator,c_sw \
  --work-dir build/model_matrix_sw --out-json build/model_matrix_sw/report.json

# RTL confirmation for one row per feature class
python3 test/model_matrix/run_matrix.py \
  --models lenet5_mnist,resnet18,bert_base,vit_b16,yolov8n_w4 \
  --tiers ir,emulator,c_sw,xsim --work-dir build/model_matrix_xsim
```

---

## 3. Verified model matrix

Legend: **Mask** = minimum feature preset; **Verified** lists the simulation tiers that passed
0-ULP for the proxy; **Est.** is the first-order **16×16 @ 133 MHz** estimate (FPS for CNN rows,
inferences/s otherwise; LLM decode tok/s is in
[`performance_estimation.md`](performance_estimation.md)). Reference row numbers point to
`doc/20261211_edge_model_feature_matrix.md`.

| # | Family | Representative models | Mask | Proxy graph | Verified | Est. @16×16/133 MHz | Notes |
|---:|---|---|---|---|---|---:|---|
| 1 | Linear/MLP | DLinear, N-BEATS | `CORE_BASE` | 2-layer MLP | ir/emu/c_sw/xsim | 5,054 inf/s | Pure GEMM + ReLU; reference row 88 |
| 2 | Recommender | DLRM, Wide&Deep | `POINTWISE` | Embedding Gather + MLP | ir/emu/c_sw/xsim | 1,917 inf/s | Gather is a DMA2D row gather; row 94 |
| 3 | Classification | LeNet-5, MNIST-8 | `SPATIAL2D` | Conv/MaxPool/FC | ir/emu/c_sw/xsim | 3,822 FPS | ReLU only; canonical 32² MACs; row 1 |
| 4 | Classification | MobileNetV1 | `SPATIAL2D` | DW/PW stack | ir/emu/c_sw/xsim | 23.6 FPS | No residual, ReLU; row 4 |
| 5 | KWS | DS-CNN | `SPATIAL2D` | DW/PW + pool + FC | ir/emu/c_sw/xsim | 915 FPS | Small speech CNN; row 65 |
| 6 | Classification | VGG16/19 | `SPATIAL2D` | Conv stacks + MaxPool | ir/emu/c_sw/xsim | 1.21 FPS | No pointwise ops required; row 2 |
| 7 | Classification | ResNet-18/34/50 | `CNN` | Residual stages + GAP | ir/emu/c_sw/xsim | 11.2 FPS | Reference CNN preset; row 3 |
| 8 | Classification | MobileNetV2 | `CNN` | Inverted residuals | ir/emu/c_sw/xsim | 43.1 FPS | DW + residual Add + ReLU6; row 5 |
| 9 | Classification | MobileNetV3-S/EfficientNet | `CNN` | MBConv + SE + HardSwish/Swish | ir/emu/c_sw/xsim | 170 / 32.9 FPS | SE broadcast Mul + LUT; rows 6, 8 |
| 10 | Classification | ShuffleNetV2 | `CNN` | Split branches + Slice/Concat shuffle | ir/emu/c_sw/xsim | 94.1 FPS | Channel permutation via Slice+Concat; row 9 |
| 11 | Classification | DenseNet-121 | `CNN` | Dense concat blocks | ir/emu/c_sw/xsim | 5.84 FPS | 16-channel-aligned concat; row 11 |
| 12 | Detection | YOLOv5n/YOLOv5s | `CNN` | SiLU + SPPF + nearest + Concat | ir/emu/c_sw/xsim | 3.39 FPS | 640×640 MACs; row 21 |
| 13 | Detection | YOLOv8n/s/m, YOLOv10n, YOLO11n | `CNN` | Same neck/SPPF primitives | ir/emu/c_sw/xsim | 3.49 FPS | 640×640 MACs; rows 22–23 |
| 14 | Detection | YOLOX-Nano/Tiny | `CNN` | Focus Slice/Concat + SPP | ir/emu/c_sw/xsim | 14.8 FPS | 416×416; row 24 |
| 15 | Detection | SSDLite-MobileNetV3 | `CNN` | DW backbone + multi-scale heads | ir/emu/c_sw/xsim | 22.0 FPS | Stride-preserving feature maps; row 26 |
| 16 | Segmentation | U-Net (nearest/conv up) | `CNN` | Encoder/decoder + skip Concat | ir/emu/c_sw/xsim | 0.56 FPS | 256×256; row 38 |
| 17 | Depth | FastDepth | `CNN` | MobileNet encoder + nearest decoder | ir/emu/c_sw/xsim | 33.0 FPS | 224×224; row 99 |
| 18 | Enhancement | Zero-DCE/++ | `CNN` | Conv stack + long skips | ir/emu/c_sw/xsim | 83.4 FPS | 256×256; row 48 |
| 19 | Speech ASR | Citrinet | `CNN` | Conv TDS + SE + GAP | ir/emu/c_sw/xsim | 3.40 FPS | ~30 s utterance MACs; row 64 |
| 20 | NLP | BERT-base/large, RoBERTa, ALBERT | `SEQ_TF` | LayerNorm + MHSA + GELU FFN | ir/emu/c_sw/xsim | 0.45 inf/s | S=128 canonical; row 70 |
| 21 | NLP | GPT-2 small | `SEQ_TF` | Learned pos + causal MHSA + GELU | ir/emu/c_sw/xsim | 0.32 inf/s | S=128; row 75 |
| 22 | NLP | T5-small, BART-base | `SEQ_TF` | Additive rel-pos + attention + FFN | ir/emu/c_sw/xsim | 0.66 inf/s | Cross-attention uses the same BMM/softmax; row 76 |
| 23 | LLM | Llama-3.2-1B, TinyLlama, Qwen2.5-0.5B | `SEQ_TF` | RMSNorm + causal MHSA + SwiGLU | ir/emu/c_sw/xsim | 0.16 inf/s · 4.87 tok/s | UINT8 prefill S=32; row 78 |
| 24 | LLM | SmolLM2-135M/360M W4 | `SEQ_TF+LOWBIT` | W4 group-quant causal decoder | ir/emu/c_sw/xsim | 2.37 inf/s · 72.16 tok/s | Native W4 LLaMA block; row 77 |
| 25 | Vision Transformer | ViT-B/16, DeiT-Small | `VIT` | Patch Conv + CLS + MHSA/MLP | ir/emu/c_sw/xsim | 0.58 inf/s | S=197 canonical; row 16 |
| 26 | ConvNet+LN | ConvNeXt-Tiny/Small | `VIT` | Patch Conv + LN + GELU MLP | ir/emu/c_sw/xsim | 3.05 FPS | 7×7 DW + LayerNorm; row 15 |
| 27 | Detection | DETR-R50 | `VIT` | ResNet backbone + transformer encoder | ir/emu/c_sw/xsim | 0.17 inf/s | Standard (non-deformable) attention; row 29 |
| 28 | Speech ASR | Whisper-tiny/base/small | `VIT` | Conv1d front-end + MHSA encoder/decoder | ir/emu/c_sw/xsim | 3.40 inf/s | KV-cache path; row 61 |
| 29 | Speech | wav2vec2/HuBERT/WavLM-base | `VIT` | Conv feature extractor + MHSA | ir/emu/c_sw/xsim | 1.28 inf/s | k≤10, s≤5 conv; row 62 |
| 30 | Multimodal | CLIP ViT-B/32 (vision tower) | `VIT` | Coarse patch Conv + attention | ir/emu/c_sw/xsim | 2.32 inf/s | Patch assembly; row 85 |
| 31 | Time series | PatchTST | `SEQ_TF` | Channel tokens + patches + MHSA | ir/emu/c_sw/xsim | 25.4 inf/s | Reference study says VIT; graph needs only SEQ_TF; row 89 |
| 32 | Classification | ResNet-18 W4A8 | `CNN+LOWBIT` | Residual CNN with INT4 weights | ir/emu/c_sw/xsim | 20.4 FPS | 2× array rate vs W8; row 3 + W4 |
| 33 | Detection | YOLOv8n W4A8 | `CNN+LOWBIT` | SPPF/nearest neck + W4 Conv | ir/emu/c_sw/xsim | 6.94 FPS | 640×640; row 22 + W4 |
| 34 | Vision Transformer | Hybrid ViT W8/W4 | `FULL` | ViT with W4 attention/MLP | ir/emu/c_sw/xsim | 1.16 inf/s | Exercises all four bits; row 16 + W4 |
| 35 | Classification | SqueezeNet1.1 | `CNN` | Fire modules (squeeze/expand + Concat) | ir/emu/c_sw/xsim | 20.1 FPS | Multi-way Concat; row 10 |
| 36 | Detection | RetinaNet-R50, FCOS-R50 | `CNN` | Backbone + nearest FPN Concat | ir/emu/c_sw/xsim | 0.45 FPS | Multi-scale FPN; row 27 |
| 37 | Pose/face | MoveNet, BlazePose, BlazeFace | `CNN` | Two-scale DW backbone + nearest fuse | ir/emu/c_sw/xsim | 71.9 FPS | 17-keypoint head; row 33 |
| 38 | OCR | PP-OCRv4 det (DBNet) | `CNN` | Conv encoder + nearest FPN decoder | ir/emu/c_sw/xsim | 6.78 FPS | 1-channel probability head; row 54 |
| 39 | OCR | PP-OCRv4 rec (SVTR-LCNet) | `VIT` | LCNet conv stem + SVTR attention | ir/emu/c_sw/xsim | 49.8 inf/s | CTC-style per-token head; row 55 |
| 40 | Speech ASR | Conformer (WeNet) | `VIT` | Conv subsampling + transformer encoder | ir/emu/c_sw/xsim | 2.55 inf/s | ~30 s utterance MACs; row 63 |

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

Verified on 2026-12-14 with the **verification** geometry: reference `16×16×16` tile /
`SIMD_K=8` / `LANES_N=8`. The *throughput estimates* in §3 use a different, wider
**estimation** geometry (`SIMD_K=LANES_N=16` @ 133 MHz, see
[`performance_estimation.md`](performance_estimation.md)); the two must not be conflated.

- **Software tiers** (`ir`, `emulator`, `c_sw`): **41/41 rows pass**, 74,808 checked output bytes
  at 0 ULP, with minimality and capability-gating proofs enabled.
  Command: `python3 test/model_matrix/run_matrix.py --tiers ir,emulator,c_sw` (artifacts under
  `$LITENPU_BUILD_DIR/model_matrix_final_sw2`, default `build/`).
- **RTL tier** (`xsim`): **41/41 rows pass** with compiled Vivado RTL in addition to the software
  tiers, 37,404 checked bytes (one deterministic sample per row). The sweep is split by feature
  mask so one elaborated snapshot is reused across rows; per-row `rtl_cycles`, `rtl_stalls` and
  `dispatched_tiles` are recorded in the report JSON. Slowest proxy in RTL was `wav2vec2_base`
  (~1.08 M cycles); smallest was `dlinear_mlp` (~2.3 K cycles).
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
