# Operator Support Reference

How quantized ONNX operators map in the compiler: **Hardware** means the compiler emits a `HW_ACCELERATED` layer; **CPU** means it runs on the soft core (or host runtime) as a fallback.

Feature requirements below are incremental on top of `CORE_BASE`. Missing a feature bit doesn't necessarily fail compilation—the default policy falls back to CPU—but full hardware acceleration requires every listed bit.

**Operator metadata single source of truth:** [`spec/ops.json`](../spec/ops.json) (`schema_version` 1: `aliases`, 32 canonical `ops[]` entries with member-name-only `onnx_ops` lists and boolean `boundary_passthrough`, and 86 detailed top-level `onnx_ops[]` entries) plus [`spec/plan_contract.json`](../spec/plan_contract.json) `enums.op_type` / `enum_aliases.op_type` (32 canonical names/codes; `SOFTMAX -> SOFTMAX_FP32` alias; 33 `OpType.__members__`), alongside [`spec/ep_context.json`](../spec/ep_context.json) (Stage 3A `com.microsoft::EPContext` node/binary-envelope contract). `python3 tools/gen_contracts.py --write` generates the 11 artifacts (`GENERATED_RELS=11`: `compiler/_contract_gen.py`, `driver/include/internal/litenpu_capability_gen.h`, `driver/kernel/include/uapi/litenpu_contract_gen.h`, `compiler/_plan_contract_gen.py`, `driver/include/internal/litenpu_plan_contract_gen.h`, `compiler/_hw_desc_contract_gen.py`, `driver/include/internal/litenpu_hw_desc_contract_gen.h`, `compiler/_op_registry_gen.py`, `driver/include/internal/litenpu_op_registry_gen.h`, `adapters/onnxruntime/_ep_context_gen.py`, and adapter-local `adapters/onnxruntime/_ep_context_gen.h`), and `--check` guards freshness/tamper. Thin pure-query [`compiler/operators.py`](../compiler/operators.py) is the single truth source used by capabilities/diagnostics/frontend/C registry consumers (`DequantizeLinear` is the sole `dispatch=false` ONNX op with an explicit `dispatch_note`, handled by the prepass/constant-expression path; no `_NODE_DISPATCH` handler).

The zero-baseline `operator_metadata_manual_mirror` rule (`OPERATOR_METADATA_RULES` in [`tools/check_layers.py`](../tools/check_layers.py)) guards this split, `tools/ownership_metrics.py --stage P8.S8` activates `operator_metadata_manual_mirror_findings=0` as the 15-key active set (P8/P10 fully active), and the frozen C CPU fallback surface (§6) remains unchanged. `test/test_operator_registry.py` enforces spec/generated/consumer parity, tamper/negative mutations, frozen fallback sets, liveness over all 256 codes, dispatch exception, model-matrix/step-kind parity, the P8.S2 interface segment, and the P8.S8 manual-mirror guard.

**Project status:** Phases P1–P9 are committed (P1 `4dcd0dc` … P9 `c5d2920`); Phase 10 cleanup (P10.S1) and documentation closeout (P10.S2) are complete and staged for the final Phase 10 commit of this refactor series; final phase-exit verification and the Phase 10 commit remain integrator-owned (see git history and phase reports; no P10 commit hash is claimed here). Current tree: 180 root `test/test_*.py`, 42 `driver/common/*.c`, raw `stride|STRIDED|PAD64` grep 25/42 informational, 27 profiling source patterns across 9 files, 11 generated artifacts (`GENERATED_RELS=11`, including `adapters/onnxruntime/_ep_context_gen.py` and adapter-local `adapters/onnxruntime/_ep_context_gen.h`), 22 baseline entries, `check_layers.py` `PASS: findings=98 baselined=98 non_baselined=0`. The P9 entry-layer cleanup added shared adapter IO helper [`adapters/common/litenpu_adapter_io.h`](../adapters/common/litenpu_adapter_io.h), non-test model/CSR helpers with test-harness re-exports and the canonical `bench/fixtures/mnist` fixture/CLI package (`train_export.py`/`dataset.py`, no root-level `litenpu.mnist_demo`/`litenpu.mnist_dataset`; `model_builders.py` lazily uses the fixture only for the MNIST CNN `ModelSpec`), public `derive_dtypes_for_features`, the canonical 23-field `hw_config` manifest mapping (`HW_CONFIG_MANIFEST_KEYS`/`serialize_hw_config_manifest`) and mapping-driven loader, PCIe boot ROM HAL requant reuse (`litenpu_requantize_scalar`) with CSR/ABI/requant/boot-magic/BAR parity tests, and removed both `production_test_import` baseline exceptions, leaving 22 baseline entries. See [`software_stack_cleanup_audit.md`](software_stack_cleanup_audit.md) and [`verification_guide.md`](verification_guide.md).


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

The four rules are grouped as `CPU_FALLBACK_FREEZE_RULES`, have **no baseline exceptions**, and are exercised with synthetic negatives in `test/test_p3a_boundary_rules.py`.

### 6.2 Frozen file set (exactly four)

- `driver/common/litenpu_cpu_fallback.c`
- `driver/common/litenpu_cpu_fallback_ops.c`
- `driver/common/litenpu_cpu_step.c`
- `driver/common/litenpu_cpu_step_helpers.c`

### 6.3 Frozen op dispatch whitelists (unchanged and frozen)

**Frozen surface summary: 30 / 27 / 30 / 28 / 6** — 30 `cf_exec_op_with_layout` cases; 27 `cs_build_desc_impl` switch cases / 30 unique `cs_build_desc_impl` op tokens (52 total token occurrences); 28 `cs_validate_operands` cases (34 total token occurrences); and 6 allowed op tokens in `litenpu_cpu_step_helpers.c`, across the four frozen files (`litenpu_cpu_fallback.c` = 30 allowed tokens; `litenpu_cpu_fallback_ops.c` = none; `litenpu_cpu_step.c` = 32 allowed tokens; `litenpu_cpu_step_helpers.c` = 6). `spec/ops.json` `frozen_cpu_surface` flags mirror these exact sets and `test/test_operator_registry.py` verifies spec/manifest/C-file parity and frozen C file hashes alongside the P3 rules. P8.S8 introduces no C fallback changes.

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

1. Parse the ONNX operator/QDQ pattern in `compiler/onnx_frontend/` and record its capability/ONNX constraint/dispatch/liveness/frozen metadata in `spec/ops.json` (single metadata source; regenerate the 11 generated artifacts via `python3 tools/gen_contracts.py --write`; query only through `compiler/operators.py`; never hand-maintain op/ONNX lists — the P8.S8 `operator_metadata_manual_mirror` guard is active). A `dispatch=false` entry requires an explicit `dispatch_note` and must be handled by the prepass/constant-expression path (the current sole exception is `DequantizeLinear`), never by adding a `_NODE_DISPATCH` handler; any extra exception is a contract change requiring explicit review (`ONNX_DISPATCH_EXCEPTIONS` stays `dict[str,str]`).
2. Decompose/lower in `compiler/passes/*` (`compiler/lowering.py` / `compiler/layout_normalize.py`) into existing hardware primitives/step kinds (or an existing frozen CPU op if genuinely unavoidable and already supported).
3. Keep the independent clean-room oracle in `compiler/emulator.py` / `compiler/emulator_math.py` updated separately and follow the golden-corpus provenance policy.
4. Add/update model-matrix proxies, harness/catalog tests (`test/test_operator_registry.py` parity/tamper/negative cases), and docs (`docs/feature_compatibility_matrix.md` / `docs/performance_estimation.md`).
5. Do **not** add `LITENPU_OP_*` enums to the C CPU fallback switch/validator, new handler functions/files, or new exports. If a genuinely new C fallback op is unavoidable, use the exception process below (`§6.7`).

### 6.6 Operator metadata guard, ownership metrics, and non-goals

- **Guard:** `tools/check_layers.py` registers the zero-baseline `operator_metadata_manual_mirror` rule in `OPERATOR_METADATA_RULES` (and `RULE_NAMES`; never baselined). It scans module-level assignments in `compiler/capabilities.py`, `compiler/compiler_diagnostics.py`, `compiler/frontend_onnx.py`, `compiler/operators.py`, all `compiler/onnx_frontend/**/*.py`, and all `compiler/passes/**/*.py` for hand-written op/ONNX-list/capability-field literal mirrors (generated `_op_registry_gen.py` and contract headers are exempt; `frontend_onnx._NODE_DISPATCH` literal handler table is allowed with no extra op-list literal; `operators.py` forbids `Callable`/function-pointer/register/hook constructs). The Python scanner folds statically-known string concatenations/f-strings, nested numeric opcode collections, and rejects underived `BOUNDARY_PASS_LAYER_OPS` expressions, imported hook/register/wildcard constructs in `operators.py`, and unexpected op-name re-exports; C checks require generated queries in `litenpu_plan_validator_payload.c` (`lp_op_registry_op_known()`; no `lp_pv_op_type_known`/opcode-switch mirror across all five validator modules) and `litenpu_liveness.c` (`lp_op_registry_liveness_family()`; no family switch/`LITENPU_OP_*`/`LP_OP_TYPE_*` or numeric opcode-case mirror), and `litenpu_hw_regs.h` must consume generated `LP_OP_TYPE_*` without a topological `LITENPU_OP_*` enum/numeric/extra-alias mirror (all generated canonical/alias macro names plus the exact two descriptor aliases). The explicit descriptor-opcode alias exception is `LITENPU_HW_REGS_DESC_OPCODE_ALIASES = frozenset({"LITENPU_OP_SET_BASE", "LITENPU_OP_NOP_FENCE"})` (present and consuming `LITENPU_DESC_OP_*`, not `OpType`). Tests/docs/tools, the four frozen C fallback files, and generated contract files are exempt.
- **Exact 7 policy exemptions:** `OPERATOR_METADATA_EXEMPT_SYMBOLS` contains only hand-written semantic/fusion/lowering policy sets, not metadata mirrors: `capabilities.py::_W4_DTYPE_CAPABLE_ONNX_OPS`, `capabilities.py::_CORE_BASE_EPILOGUE_PRODUCERS`, `capabilities.py::_CORE_BASE_BIAS_PRODUCERS`, `passes/entry_binding.py::_FUSABLE_PRE_OPS`, `passes/entry_binding.py::_SPATIAL_POOL_OPS`, `passes/pad_elimination.py::_STRIDED_ENTRY_CONSUMER_OPS`, and `passes/fallback_diagnostics.py::_GLUE_CPU_OPS`. `test/test_operator_registry.py` enforces that every member of each exempt set is a member of `spec/ops.json`/`OpType`. `BOUNDARY_PASS_LAYER_OPS` is derived from `spec/ops.json` `boundary_passthrough` and is not exempt.
- **Metrics / CLI:** `python3 tools/ownership_metrics.py --stage <id> [--out <json>] [--repo-root <path>]` (stdlib-only; imports shared scanners/rules from `tools/check_layers.py`; deterministic timestamp-free JSON; threshold failure writes JSON and exits 1; unknown/unsupported stage exits 2). Valid stages: `P5.S2`, `P5.S3`, `P5.S4`, `P5`, `P6.S1`, `P6.S2`, `P6.S3`, `P6.S4`, `P6`, `P7.S1`, `P7.S2`, `P7.S3`, `P7`, `P8.S1`–`P8.S9`, `P8`, `P10.S1`, `P10.S2`, `P10`. Active sets progress as: P5.S2 2 keys (`ownership_include_direction`, `cross_layer_private_field_accesses`); P5.S3 adds `session_shell_violations=0`; P5.S4/P5 8 keys (adds `single_error_diag_owner_failures=0`, `last_error_storage_declarations==1`, `call_chain_max_hops<=3` with baseline 3, `direct_bypass_calls=0`, `representative_call_chains_incomplete=0`); P6.S1/P6.S2 keep the 8-key P5 set while activating owner-group/runner/runtime/header rules; P6.S3/P6.S4/P6 9 keys (adds `runtime_probe_direct_field_accesses=0`); P7.S1/P7.S2 keep 9 keys; P7.S3/P7 and P8.S1–S3 12 keys (adds `prepared_graph_cross_layer_ptrs=0`, `session_executor_direct_kops=0`, `graph_handle_owner_violations=0`); P8.S4–S6 13 keys (adds `validator_submodule_violations=0`); P8.S7 14 keys (adds `operator_registry_parity_failures=0`); P8.S8/P8.S9/P8 and P10.S1/P10.S2/P10 15 keys (adds `operator_metadata_manual_mirror_findings=0`; P8/P10 fully active). All 15 active thresholds are 0 except `last_error_storage_declarations==1` and `call_chain_max_hops<=3`.
- **Tests / references:** `test/test_operator_registry.py` (spec/generated/consumer parity, tamper/negative mutations, frozen fallback, liveness 256 codes, dispatch exception, model matrix/step-kind, P8.S2 interface, P8.S8 mirror positive/negative cases), `test/test_ownership_rules.py` (manifest/scanner/CLI/activation coverage including the P8.S8 15-key/P8/P10 active set and rc=1 threshold-failure JSON tests), `test/test_architecture_boundaries.py` (exact `RULE_NAMES`), `test/test_p3a_boundary_rules.py` (baseline-disjoint rules), and `test/test_phase6_lint_rules.py` (generated exemptions). See [`verification_guide.md`](verification_guide.md) for the ownership/metrics section and [`../test/README.md`](../test/README.md) for the suite index.
- **Cross-cutting ownership/header/runtime contracts (P5–P8):** fixed execution-core header matrix: five owner `.c` files `litenpu_exec_core.c`/`litenpu_exec_io.c`/`litenpu_exec_shape_cache.c`/`litenpu_exec_async.c`/`litenpu_exec_error.c`, opaque `litenpu_exec_core.h`, declaration-only `litenpu_exec_core_internal.h` (only the five core owners), core-private `litenpu_exec_core_private.h` (`litenpu_exec_core.c` only), per-owner `litenpu_exec_{io,shape_cache,async,error}_internal.h`, owner-only layout `litenpu_model_internal.h` (`litenpu_model.c` only; defines `struct litenpu_model`/`struct litenpu_delegate`, not declaration-only), declaration-only `litenpu_runner_internal.h` (runner modules + existing core callers `litenpu_exec_{core,io,async}.c`), owner-only `litenpu_runner_private.h` (declaration-only type layout), and declaration-only owner-only `litenpu_plan_validator_internal.h` (five validator `litenpu_plan_validator*.c` owners only). Runtime caller-allocated types `litenpu_rt_sync_state_t`/`litenpu_rt_model_t`/`litenpu_rt_workspace_t` remain complete caller-allocated definitions in shared internal `litenpu_runtime.h` (stack/static allocation, `litenpu_rt_workspace_cfg_t::sync_state`, zero heap/static pool, no opaque creation API); production non-owners and test/profiling probes use only narrow accessors/mutators (88 required accessor/mutator declarations/definitions, readonly views vs owner-private mutable fields, informational `runtime_caller_allocated_contract_failures`, active `runtime_probe_direct_field_access` over test/profiling embedded-C harness strings). Single per-core error/diag owner policy: the unique public `char last_error[` storage member lives in `struct litenpu_exec_error_state` (`litenpu_exec_error_internal.h`, with internal `ctx_last_error[]`/`err_spin`); context/session/runner/delegate/core hold no public `litenpu_load_diag_t` copies; internal `lp_load_diag_t` exists only in `litenpu_rt_model.load_diag`/`litenpu_rt_workspace.diag` with const getters; `litenpu_exec_error.c` defines the single non-static pure converter `litenpu_exec_error_load_diag_convert()`. Ownership guards/scanners in `tools/check_layers.py` (`OWNERSHIP_RULES`: `ownership_private_field_access`, `ownership_include_direction`, `session_shell_ownership`, `single_error_diag_owner_failures`, `runtime_probe_direct_field_access`, `prepared_graph_cross_layer_ptr`, `session_executor_direct_kops`, `graph_handle_owner_violation`, `validator_submodule_ownership`; plus `OPERATOR_METADATA_RULES`/`operator_metadata_manual_mirror`; never baselined) and the `tools/ownership_metrics.py --stage <id>` CLI grammar: legal IDs are exactly `P5.S2`/`P5.S3`/`P5.S4`/`P5`, `P6.S1`/`P6.S2`/`P6.S3`/`P6.S4`/`P6`, `P7.S1`/`P7.S2`/`P7.S3`/`P7`, `P8.S1`–`P8.S9`/`P8`, `P10.S1`/`P10.S2`/`P10`; `P5.S1`/unknown exits rc=2; threshold failure still writes JSON and exits rc=1; the 15-key active set applies at `P8.S8`/`P8.S9`/`P8`/`P10.S1`/`P10.S2`/`P10`. Test indexes: `test/test_ownership_rules.py` (manifest/scanner/CLI/determinism/threshold-failure/activation synthetic positives and negatives) and `test/test_operator_registry.py` (spec/generated/consumer parity, tamper/negative, frozen P3 fallback, liveness, dispatch exception, P8.S2 interface, P8.S8 manual-mirror cases); P10.S1 consolidated guard scans (cached canonical architecture gate + one CLI smoke; ownership/operator real-repo test caches) without weakening fail-closed rules — see [`software_stack_cleanup_audit.md`](software_stack_cleanup_audit.md).
- **Explicit non-goals / deferred (this round, future independent ADR/plan required):** recipe split (`compiler/ops/*`, OE2), generic versioned `OpRecord`/`ComputePayload` envelope or schema version bump (OE1), L3/L4 new hardware-primitive governance (OE3), dynamic plugins/hooks/callback tables or function-pointer dispatch, new `LITENPU_OP_*` or C CPU fallback ops, opaque runtime creation APIs or mandatory heap allocation (caller-allocated runtime types stay complete in `litenpu_runtime.h`). Future exceptions/changes require a separate ADR under `doc/adr/` and explicit user approval; silent edits or new baseline exceptions are forbidden.

### 6.7 Exception process

Any addition or change to the frozen C CPU fallback surface or the operator metadata contract requires:

1. a separate ADR documenting the need and rejected alternatives (under `doc/adr/`);
2. explicit user approval;
3. an intentional, reviewable update to the frozen whitelists/allowlists in `tools/check_layers.py` (`CPU_FALLBACK_FROZEN_*` / `OPERATOR_METADATA_*`), `spec/ops.json` + regenerated artifacts, this document, and the synthetic negative/positive guard tests;
4. preserving freestanding C99, no public ABI changes, no dynamic hooks/callbacks, and no new baseline exceptions. Silent edits or baseline additions are forbidden (`cpu_fallback_*` and `operator_metadata_manual_mirror` rule findings can never be baselined).
