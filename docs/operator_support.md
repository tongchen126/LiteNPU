# Operator Support Reference

How quantized ONNX operators map in the compiler: **Hardware** means the compiler emits a `HW_ACCELERATED` layer; **CPU** means it runs on the soft core (or host runtime) as a fallback.

Feature requirements below are incremental on top of `CORE_BASE`. Missing a feature bit doesn't necessarily fail compilation—the default policy falls back to CPU—but full hardware acceleration requires every listed bit.

Source of truth: [`compiler/onnx_frontend/`](../compiler/onnx_frontend/) and [`compiler/lowering.py`](../compiler/lowering.py).

---

## 1. Matrix / convolution

| ONNX op(s) | Hardware path | Required feature | Notes / constraints |
|---|---|---|---|
| `Conv` (regular, grouped, dilated) | `CONV2D` via on-the-fly im2col or tiled im2col | `SPATIAL2D` for k>1 / stride / padding / dilation; `CORE_BASE` for 1×1 | `groups` must divide `in_c`/`out_c`; dilation ≤ 15; `UINT8`/asymmetric-ZP/fused LUT adds `POINTWISE` |
| `Conv` with `group == in_c == out_c` | `DEPTHWISE_CONV2D` | `SPATIAL2D` | 8-bit weights only; 4-bit depthwise lowers to grouped `CONV2D` + `LOWBIT` |
| `ConvTranspose` / `QLinearConvTranspose` | Rewritten to `CONV2D` + sub-pixel interleave (`SUBFLAG_DECONV_INTERLEAVE`) when `dilation=1`, `group=1`, stride ≤ 15, sub-kernel ≤ 31 | Same as `CONV2D` (usually `SPATIAL2D`) | Other forms have **no hardware path** and fall back to CPU |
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
| `Resize` (linear/bilinear) | — | none | **Always CPU** — a frequent culprit when everything seems supported but FPS is low |
| `DepthToSpace` / `SpaceToDepth` | — | none | **Always CPU** (sub-pixel scatter isn't a DMA primitive) |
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

## 5. Rules of thumb

1. **ReLU is free.** It fuses into the requant epilogue, so you don't need `POINTWISE` just for ReLU.
2. **Non-ReLU activations need `POINTWISE`.** GELU, SiLU, HardSwish, Mish, and Tanh all run through the 256-byte LUT.
3. **Residual Add, SE, Concat, Slice, Pad, nearest Resize, and Gather need `POINTWISE`.**
4. **Watch 16-byte alignment.** Keep channel counts and offsets 16-byte aligned for `Concat`/`Slice`/`Resize`/pooling—unaligned rows silently fall back to CPU even when `POINTWISE` is enabled.
5. **Any k>1 convolution or pooling needs `SPATIAL2D`.** Pure 1×1/linear models don't.
6. **Attention/norm/softmax need `TRANSFORMER`** (plus `POINTWISE` for GELU/Add in practice, i.e., `SEQ_TF` or `VIT`).
7. **W4 weights need `LOWBIT`** on top of the model's compute bits.
8. **CPU-only ops:** Bilinear resize, `DepthToSpace`, `GroupNorm`, non-decomposed `ConvTranspose`, `Where`, `ArgMax`, per-channel `PRelu`, and general reductions always run on CPU. Check the compiler's per-layer HW flags after compiling.

See [`feature_compatibility_matrix.md`](feature_compatibility_matrix.md) for model-level masks and [`verification_guide.md`](verification_guide.md) to verify your ONNX file.

---

## 6. Frozen C CPU fallback surface and future operator intake

### 6.1 Freeze policy

The C CPU fallback/step execution surface is **frozen** (plan §0.1 / P3.S2). Its files, op case/branch sets, function definitions, and exports are locked by `tools/check_layers.py`:

- `cpu_fallback_op_case_set` — exact `cf_exec_op_with_layout` op case whitelist (30 cases; no added/removed/duplicated case or extra op token).
- `cpu_fallback_op_branch_set` — exact `cs_build_desc_impl` / `cs_validate_operands` op case/branch/token whitelists plus allowed per-file op tokens.
- `cpu_fallback_file_set` — exact frozen `.c` file set under `driver/`; any new `litenpu_cpu_fallback*.c` or `litenpu_cpu_step*.c` file fails.
- `cpu_fallback_symbol_set` — exact top-level function (static + non-static) whitelist per frozen file; new handlers, static helpers, or unregistered exports fail.

The four rules are grouped as `CPU_FALLBACK_FREEZE_RULES` (`RULES_CPU_FALLBACK_FREEZE`), have **no baseline exceptions**, and are exercised with synthetic negatives in `test/test_p3a_boundary_rules.py`.

### 6.2 Frozen file set (exactly four)

- `driver/common/litenpu_cpu_fallback.c`
- `driver/common/litenpu_cpu_fallback_ops.c`
- `driver/common/litenpu_cpu_step.c`
- `driver/common/litenpu_cpu_step_helpers.c`

### 6.3 Frozen op dispatch whitelists

- **`cf_exec_op_with_layout`** (`driver/common/litenpu_cpu_fallback.c`): 30 unique `case LITENPU_OP_*:` labels, one each, no other op tokens:
  `LITENPU_OP_NOP`, `LITENPU_OP_GEMM`, `LITENPU_OP_CONV2D`, `LITENPU_OP_DEPTHWISE_CONV2D`, `LITENPU_OP_CONV_TRANSPOSE2D`, `LITENPU_OP_MAXPOOL2D`, `LITENPU_OP_GLOBAL_MAXPOOL2D`, `LITENPU_OP_AVGPOOL2D`, `LITENPU_OP_GLOBAL_AVGPOOL2D`, `LITENPU_OP_FLATTEN_RESHAPE`, `LITENPU_OP_ELEMWISE_ADD`, `LITENPU_OP_ARGMAX`, `LITENPU_OP_ELEMWISE_MUL`, `LITENPU_OP_LUT_ACT`, `LITENPU_OP_BATCHED_MATMUL`, `LITENPU_OP_TRANSPOSE_2D`, `LITENPU_OP_LAYERNORM`, `LITENPU_OP_RMSNORM`, `LITENPU_OP_SOFTMAX`, `LITENPU_OP_GATHER`, `LITENPU_OP_CONCAT`, `LITENPU_OP_SLICE`, `LITENPU_OP_PAD`, `LITENPU_OP_RESIZE_NEAREST`, `LITENPU_OP_RESIZE_BILINEAR`, `LITENPU_OP_DEPTH_TO_SPACE`, `LITENPU_OP_GROUPNORM`, `LITENPU_OP_REDUCE_OP`, `LITENPU_OP_WHERE_SELECT`, `LITENPU_OP_PRELU`.
- **`cs_build_desc_impl`** (`driver/common/litenpu_cpu_step.c`):
  - Switch cases (27): `LITENPU_OP_GEMM`, `LITENPU_OP_CONV2D`, `LITENPU_OP_DEPTHWISE_CONV2D`, `LITENPU_OP_CONV_TRANSPOSE2D`, `LITENPU_OP_MAXPOOL2D`, `LITENPU_OP_GLOBAL_MAXPOOL2D`, `LITENPU_OP_AVGPOOL2D`, `LITENPU_OP_GLOBAL_AVGPOOL2D`, `LITENPU_OP_ELEMWISE_ADD`, `LITENPU_OP_ELEMWISE_MUL`, `LITENPU_OP_LUT_ACT`, `LITENPU_OP_CONCAT`, `LITENPU_OP_SLICE`, `LITENPU_OP_PAD`, `LITENPU_OP_RESIZE_NEAREST`, `LITENPU_OP_GATHER`, `LITENPU_OP_BATCHED_MATMUL`, `LITENPU_OP_TRANSPOSE_2D`, `LITENPU_OP_LAYERNORM`, `LITENPU_OP_RMSNORM`, `LITENPU_OP_SOFTMAX`, `LITENPU_OP_RESIZE_BILINEAR`, `LITENPU_OP_DEPTH_TO_SPACE`, `LITENPU_OP_GROUPNORM`, `LITENPU_OP_REDUCE_OP`, `LITENPU_OP_WHERE_SELECT`, `LITENPU_OP_PRELU`.
  - Pre-switch op-type if/else chain (8): `LITENPU_OP_NOP`, `LITENPU_OP_WHERE_SELECT`, `LITENPU_OP_BATCHED_MATMUL`, `LITENPU_OP_ELEMWISE_ADD`, `LITENPU_OP_ELEMWISE_MUL`, `LITENPU_OP_QUANTIZE_INPUT`, `LITENPU_OP_DEQUANTIZE_OUTPUT`, `LITENPU_OP_GATHER`.
  - Existing condition/pre-switch references elsewhere in the body all repeat existing switch-case tokens (`LITENPU_OP_CONV2D` 8 total, `LITENPU_OP_WHERE_SELECT` 5, `LITENPU_OP_GEMM` 4, `LITENPU_OP_BATCHED_MATMUL`/`LITENPU_OP_ELEMWISE_ADD`/`LITENPU_OP_ELEMWISE_MUL` 3 each, `LITENPU_OP_CONV_TRANSPOSE2D` 2, `LITENPU_OP_GATHER` 2; exact per-token map frozen).
  - Frozen total op token set (30 unique): the 27 switch cases plus `LITENPU_OP_NOP`, `LITENPU_OP_QUANTIZE_INPUT`, `LITENPU_OP_DEQUANTIZE_OUTPUT` (`FLATTEN_RESHAPE`/`ARGMAX` are not referenced here). Exact occurrence counts total 52 tokens and are locked in `CPU_FALLBACK_FROZEN_CS_BUILD_DESC_OP_COUNTS`.
- **`cs_validate_operands`** (`driver/common/litenpu_cpu_step.c`):
  - Switch cases (28): `LITENPU_OP_NOP`, `LITENPU_OP_GEMM`, `LITENPU_OP_CONV2D`, `LITENPU_OP_DEPTHWISE_CONV2D`, `LITENPU_OP_CONV_TRANSPOSE2D`, `LITENPU_OP_MAXPOOL2D`, `LITENPU_OP_GLOBAL_MAXPOOL2D`, `LITENPU_OP_AVGPOOL2D`, `LITENPU_OP_GLOBAL_AVGPOOL2D`, `LITENPU_OP_ELEMWISE_ADD`, `LITENPU_OP_ELEMWISE_MUL`, `LITENPU_OP_LUT_ACT`, `LITENPU_OP_CONCAT`, `LITENPU_OP_PAD`, `LITENPU_OP_RESIZE_NEAREST`, `LITENPU_OP_GATHER`, `LITENPU_OP_BATCHED_MATMUL`, `LITENPU_OP_TRANSPOSE_2D`, `LITENPU_OP_LAYERNORM`, `LITENPU_OP_RMSNORM`, `LITENPU_OP_SOFTMAX`, `LITENPU_OP_RESIZE_BILINEAR`, `LITENPU_OP_DEPTH_TO_SPACE`, `LITENPU_OP_GROUPNORM`, `LITENPU_OP_REDUCE_OP`, `LITENPU_OP_WHERE_SELECT`, `LITENPU_OP_PRELU`, `LITENPU_OP_ARGMAX`.
  - Condition references repeat existing case tokens (`LITENPU_OP_CONV2D`, `LITENPU_OP_GEMM`, `LITENPU_OP_MAXPOOL2D`, `LITENPU_OP_GLOBAL_MAXPOOL2D`, `LITENPU_OP_ELEMWISE_MUL`); exact occurrence counts total 34 tokens and are locked in `CPU_FALLBACK_FROZEN_CS_VALIDATE_OP_COUNTS`. `FLATTEN_RESHAPE`/`QUANTIZE_INPUT`/`DEQUANTIZE_OUTPUT`/`SLICE` use dedicated execution paths and the default fallthrough, not switch branches here.
- **Other per-file op token allowlists**: `litenpu_cpu_fallback.c` = the 30 exec cases; `litenpu_cpu_fallback_ops.c` = none; `litenpu_cpu_step.c` = the 30 exec cases plus `LITENPU_OP_QUANTIZE_INPUT` and `LITENPU_OP_DEQUANTIZE_OUTPUT`; `litenpu_cpu_step_helpers.c` = `LITENPU_OP_AVGPOOL2D`, `LITENPU_OP_CONV2D`, `LITENPU_OP_DEPTHWISE_CONV2D`, `LITENPU_OP_FLATTEN_RESHAPE`, `LITENPU_OP_MAXPOOL2D`, `LITENPU_OP_SLICE`.

### 6.4 Frozen function/export whitelist

All top-level functions in each frozen file are whitelisted (static helpers included); new functions, static handlers, exports, duplicate definitions, removed frozen functions, or visibility changes fail `cpu_fallback_symbol_set`.

| Frozen file | Non-static exports (declared in) | Frozen static/internal functions |
|---|---|---|
| `litenpu_cpu_fallback.c` | `cf_memcpy`, `cf_memset`, `cf_load_le32`, `cf_store_le32`, `cf_udiv64`, `cf_load_epilogue`, `cf_decode_elem`, `cf_requantize_scalar`, `cf_requantize_to_byte`, `cf_isqrt_u64`, `cf_decode_nibble_s4`, `cf_decode_group_param_u16`, `cf_setup_out_quant`, `cf_out_tail_byte`, `cf_get_epi`, `cf_is_w4_dtype`, `cf_is_valid_act_dtype`, `cf_is_valid_w_dtype`, `cf_exec_op_with_layout` (above declared in `driver/include/internal/litenpu_cpu_fallback_ops.h`); `litenpu_cpu_quantize_f32`, `litenpu_cpu_dequantize_f32`, `litenpu_cpu_pad_2d`, `litenpu_cpu_compact_rows_inplace`, `litenpu_cpu_exec_op` (`driver/include/internal/litenpu_cmd_builder.h`) | `cf_load_le16`, `cf_sdiv64`, `cf_read_packed_w_diff_and_mult`, `cf_read_raw_w_diff`, `cf_exec_gemm`, `cf_exec_conv2d`, `cf_exec_dwconv2d`, `cf_exec_maxpool2d`, `cf_exec_avgpool2d`, `cf_exec_elemwise`, `cf_exec_lut_act`, `cf_exec_bmm`, `cf_exec_transpose2d`, `cf_exec_gather` |
| `litenpu_cpu_fallback_ops.c` | `cf_effective_pre_dt`, `cf_exec_concat`, `cf_exec_slice`, `cf_exec_pad`, `cf_exec_resize_nearest`, `cf_exec_conv_transpose2d`, `cf_exec_flatten_reshape`, `cf_exec_argmax`, `cf_exec_resize_bilinear`, `cf_exec_depth_to_space`, `cf_exec_groupnorm`, `cf_exec_reduce_op`, `cf_exec_where_select`, `cf_exec_prelu`, `cf_exec_norm`, `cf_exec_softmax` (`driver/include/internal/litenpu_cpu_fallback_ops.h`) | `cf_reflect_coord`, `cf_resize_coord_q16`, `cf_softmax_exp_q16` |
| `litenpu_cpu_step.c` | `litenpu_cpu_step_build_desc`, `litenpu_cpu_step_flatten_in_place_identity`, `litenpu_cpu_step_exec` (`driver/include/internal/litenpu_cpu_step.h`); `litenpu_cpu_exec_prepare_layout` (`driver/include/internal/litenpu_cpu_fallback_ops.h`) | `cs_bcast_rows_cols`, `cs_build_desc_impl`, `cs_validate_operands` |
| `litenpu_cpu_step_helpers.c` | `cs_zero`, `cs_i8_from_u8`, `cs_mul_u32`, `cs_mul_u32_3`, `cs_lut_ptr`, `cs_unpack_kernel_5b`, `cs_ptr_at`, `cs_check_span`, `cs_check_rows`, `cs_check_epi_common`, `cs_check_weights`, `cs_resolve_operand_layout`, `cs_flatten_identity_view`, `cs_exec_slice`, `cs_exec_flatten`, `cs_exec_quant_boundary` (`driver/include/internal/litenpu_cpu_step_helpers.h`) | `cs_rd_le16`, `cs_rd_le32`, `cs_rd_le64`, `cs_slot_lookup`, `cs_step_access_span_len`, `cs_desc_shape_from_raw`, `cs_step_require_access`, `cs_flatten_layouts_identical` |

### 6.5 Future operator intake flow (no C fallback expansion)

1. Parse the ONNX operator/QDQ pattern in `compiler/onnx_frontend/` (pure frontend lowering; no C fallback change).
2. Decompose/lower in `compiler/passes/*` (`compiler/lowering.py` / `compiler/layout_normalize.py`) into existing hardware primitives/step kinds (or an existing frozen CPU op if genuinely unavoidable and already supported).
3. Keep the independent clean-room oracle in `compiler/emulator.py` / `compiler/emulator_math.py` updated separately and follow the golden-corpus provenance policy.
4. Add/update model-matrix proxies, harness/catalog tests, and docs (`docs/feature_compatibility_matrix.md` / `docs/performance_estimation.md`).
5. Do **not** add `LITENPU_OP_*` enums to the C CPU fallback switch/validator, new handler functions/files, or new exports. If a genuinely new C fallback op is unavoidable, use the exception process below.

### 6.6 Exception process

Any addition or change to the frozen C CPU fallback surface requires:

1. a separate ADR documenting the need and rejected alternatives (under `doc/adr/`);
2. explicit user approval;
3. an intentional, reviewable update to the frozen whitelists in `tools/check_layers.py` (`CPU_FALLBACK_FROZEN_*`), this document, and the synthetic negative/positive guard tests;
4. preserving freestanding C99, no public ABI changes, no dynamic hooks, and no new baseline exceptions. Silent edits or baseline additions are forbidden (`cpu_fallback_*` rule findings can never be baselined).
