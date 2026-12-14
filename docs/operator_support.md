# Operator Support Reference

This table describes how quantized ONNX operators are mapped by the compiler. "Hardware" means
the compiler emits a `HW_ACCELERATED` layer; "CPU" means the layer still executes on the soft core
(VexRiscv or the host-side runtime) and must be counted as fallback.

Feature requirements below are **incremental**: a layer only needs the listed optional bit on top
of `CORE_BASE`. Missing bits do not necessarily fail compilation — the default policy falls back
to the CPU — but the matrix suite's compatibility claims require zero feature-gated fallback.

Source of truth: [`compiler/onnx_frontend/`](../compiler/onnx_frontend/) and
[`compiler/lowering.py`](../compiler/lowering.py). This document is a map, not a second
implementation; if it disagrees with source, source wins.

---

## 1. Matrix / convolution

| ONNX op(s) | Hardware path | Required feature | Notes / constraints |
|---|---|---|---|
| `Conv` (regular, grouped, dilated) | `CONV2D` via on-the-fly im2col or tiled im2col | `SPATIAL2D` for k>1 / stride / padding / dilation; `CORE_BASE` for 1×1 | `groups` must divide `in_c`/`out_c`; dilation ≤ 15; `UINT8`/asymmetric-ZP/fused LUT adds `POINTWISE` |
| `Conv` with `group == in_c == out_c` | `DEPTHWISE_CONV2D` | `SPATIAL2D` | Only for 8-bit weights; 4-bit depthwise lowers to grouped `CONV2D` + `LOWBIT` |
| `ConvTranspose` / `QLinearConvTranspose` | Rewritten to `CONV2D` + sub-pixel interleave (`SUBFLAG_DECONV_INTERLEAVE`) when `dilation=1`, `group=1`, stride ≤ 15, sub-kernel ≤ 31 | Same as `CONV2D` (usually `SPATIAL2D`) | Non-eligible forms have **no hardware path** and fall back to CPU |
| `Gemm` / `MatMul` with static RHS | `GEMM` (1×1 conv/linear) | `CORE_BASE` | `transA=0`, `alpha>0`; 2D weight; `transB` supported |
| `MatMul` with dynamic activation RHS, `QLinearMatMul` | `BATCHED_MATMUL` (BMM) | `TRANSFORMER` | Batched broadcast rules; KV-head repeat (`batch_a % batch_b == 0`) supported |
| `MatMulNBits` (`com.microsoft`) | `GEMM` with group scales | `LOWBIT` | `bits=4`; `block_size ∈ {16,32,64,128}`; static packed B/scales/ZP |
| Decomposed `(Cast(Wq)-Cast(zp))*scale → Reshape → MatMul` | `GEMM` with `GROUP_QUANT` | `LOWBIT` | Recognized W4 pattern |

## 2. Pooling / shape / data movement

| ONNX op(s) | Hardware path | Required feature | Notes |
|---|---|---|---|
| `MaxPool`, `AveragePool`, `GlobalAveragePool`, `GlobalMaxPool` | `MAXPOOL2D`, `AVGPOOL2D`, `GLOBAL_AVGPOOL2D`, `GLOBAL_MAXPOOL2D` | `SPATIAL2D` | `ceil_mode=1` rejected; `AveragePool` dilation must be 1; `count_include_pad` honored |
| `Flatten`, `Reshape`, `Squeeze`, `Unsqueeze` | `FLATTEN_RESHAPE` alias / memcpy | none | Structural glue; zero-copy when contiguous |
| `Concat` | `CONCAT` (per-branch DMA writes) | `POINTWISE` | Hardware only when channel/row offsets and strides are 16-byte aligned; otherwise CPU |
| `Slice` / `Split` | `SLICE` | `POINTWISE` | Constant starts/ends/steps; negative step rejected; same 16-byte alignment rule |
| `Pad` | `PAD` | `POINTWISE` | Constant mode, no channel padding, row stride 16-byte aligned |
| `Resize` / `Upsample` (nearest, integer scale) | `RESIZE_NEAREST` | `POINTWISE` | Scale 1..15 per axis; input extent ≤ 65535; row stride ≤ `resize_max_pixel_bytes` (default 1024) |
| `Resize` (linear/bilinear) | — | none | **Always CPU**; a common cause of "everything the model needs is present but FPS is low" |
| `DepthToSpace` / `SpaceToDepth` | — | none | **Always CPU** (sub-pixel scatter not a DMA primitive) |
| `Gather` (embedding / row gather) | `GATHER` (`GATHER_ROWS`) | `POINTWISE` | INT32/INT64 index; axis-0 static table or leading-row dynamic gather |
| `Expand` / `Tile` | `FLATTEN_RESHAPE` + repeated `CONCAT` | `POINTWISE` | Constant repeats; 1→N broadcast only |
| `Transpose` | `TRANSPOSE_2D` (`MAT2D`) or `SWAP_MID` | `TRANSFORMER` for 2D matrix transpose; `POINTWISE` for NCHW↔NHWC-style mid-swap | Some transposes fold into GEMM RHS; identity is an alias |

## 3. Normalization / attention / activations

| ONNX op(s) | Hardware path | Required feature | Notes |
|---|---|---|---|
| `LayerNormalization`, `SimplifiedLayerNormalization` | `LAYERNORM` | `TRANSFORMER` | Last axis only; for 4D NCHW only when `H*W==1`; γ/β constant; row bytes ≤ `norm_max_row_bytes` (default 4096) |
| `RMSNormalization` | `RMSNORM` | `TRANSFORMER` | Same row/axis constraints |
| `Softmax` | `SOFTMAX` | `TRANSFORMER` | Last axis (NHWC) or channel axis when `H=W=1`; causal mask folded |
| `GroupNormalization`, `InstanceNormalization` | — | none | **Always CPU** |
| `BatchNormalization` | Folded into per-channel Mul/Add or LUT | `POINTWISE` | Inference-only folding |
| `Relu`, `Clip`, `Sigmoid`, `Tanh`, `Erf`, `Gelu`, `Silu`/`Swish`, `HardSwish`, `HardSigmoid`, `LeakyRelu`, `Elu`, `Selu`, `Celu`, `Softplus`, `Mish`, `Neg`, `Abs`, `Exp`, `Log`, `Sqrt`, `Reciprocal`, trig, floor/ceil/sign | `LUT_ACT` (256-byte LUT) or fused epilogue activation | `POINTWISE` for standalone LUT; ReLU/ReLU6/clamp fuse into the epilogue without it | Fused activation into a producer is preferred when single-consumer |
| `PRelu` | `LUT_ACT` for scalar/uniform slope; otherwise — | `POINTWISE` for scalar | Per-channel PReLU has no single-pass path (CPU) |
| `Add`, `Mul`, `Sub`, `Div` | `ELEMWISE_ADD` / `ELEMWISE_MUL` | `POINTWISE` | Same-shape or `[1,1,C]` broadcast; scalar constant folds to LUT |
| `Where` | — | none | **Always CPU** |
| `QuantizeLinear` / `DequantizeLinear` | Folded into layer quantization metadata; standalone rescale becomes `LUT_ACT` | none / `POINTWISE` | QDQ pairs are consumed by the frontend, not executed as separate layers |

## 4. Reductions / output

| ONNX op(s) | Hardware path | Required feature | Notes |
|---|---|---|---|
| `ReduceMean` over H,W | `GLOBAL_AVGPOOL2D` | `SPATIAL2D` | Global spatial mean |
| `ReduceMax` over H,W | `GLOBAL_MAXPOOL2D` | `SPATIAL2D` | Global spatial max |
| Other `ReduceMean/Max/Min/Sum` | `REDUCE_OP` | none (CPU) | Axis-specific reductions beyond global spatial |
| `ArgMax` | `ARGMAX` | none (CPU) | Channel-axis only; useful on the last layer |
| `Identity`, `Dropout`, index `Cast` | Alias / no layer | none | Integer index casts only (INT32↔INT64) |

---

## 5. Practical rules

1. **ReLU is free.** It fuses into the requant epilogue; don't add `POINTWISE` just for ReLU.
2. **Any non-ReLU activation needs `POINTWISE`.** GELU/SiLU/HardSwish/Mish/Tanh are LUTs.
3. **Residual Add, SE, Concat, Slice, Pad, nearest Resize, Gather need `POINTWISE`.**
4. **Concatenation/alignment:** keep channel counts and offsets 16-byte aligned for the selected
   DMA width; unaligned `Concat`/`Slice`/`Resize`/pooling rows lose hardware acceleration even
   with the right feature mask.
5. **Any k>1 convolution/pool needs `SPATIAL2D`.** A single 1×1/linear stack does not.
6. **Attention/norm/softmax need `TRANSFORMER`**, and practical sequence models also need
   `POINTWISE` (GELU/Add), hence `SEQ_TF`/`VIT`.
7. **W4 weights need `LOWBIT`** in addition to whichever compute bits the graph uses.
8. **Bilinear resize, DepthToSpace, GroupNorm, non-decomposed ConvTranspose, Where, ArgMax,
   per-channel PReLU and general reductions are CPU-only.** Check the per-layer HW flags after
   compiling; if these dominate the graph, rewrite the export or plan a new primitive.

See [`feature_compatibility_matrix.md`](feature_compatibility_matrix.md) for model-level
consequences and [`verification_guide.md`](verification_guide.md) for how to prove the mapping on
your exact ONNX file.
