/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Phase 3A pure layout primitives API declarations (ADR-0011 §7). These primitives
 * are typed, deterministic, side-effect-free, and backend/OS independent:
 *   - no global/static mutable state, no allocation, no I/O, no OS/backend calls;
 *   - no dynamic hooks/callbacks or dispatch tables; only closed enums and static
 *     compiled-in behavior;
 *   - all layout/stride/tail/pad/quant decisions are frozen by the compiler in
 *     canonical `lp_tensor_desc_t` / `lp_quant_desc_t` records; runtime executes them
 *     mechanically and never derives geometry/layout from model shapes.
 *
 * These are Phase 3A declarations only; full implementations land in Phase 5.
 */

#ifndef LITENPU_DRV_LAYOUT_H
#define LITENPU_DRV_LAYOUT_H

#include "litenpu_plan.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Canonical descriptor validation (bounds / closed enum / dimensions / quant refs). */
int lp_layout_validate_desc(
    const lp_tensor_desc_t *desc,
    uint32_t                constants_bytes);

/* Copy elements between two canonical descriptors (strided/blocked/padded layouts). */
int lp_layout_copy_strided(
    const uint8_t          *src,
    const lp_tensor_desc_t *src_desc,
    uint8_t                *dst,
    const lp_tensor_desc_t *dst_desc);

/* Pad tail extents of `dst_desc` (M/N/K tails) with deterministic fill `pad_value`. */
int lp_layout_pad_tail(
    const lp_tensor_desc_t *dst_desc,
    uint8_t                *dst,
    int32_t                 pad_value);

/* Deterministic transpose between canonical descriptors (layout-kind closed set). */
int lp_layout_transpose(
    const uint8_t          *src,
    const lp_tensor_desc_t *src_desc,
    uint8_t                *dst,
    const lp_tensor_desc_t *dst_desc);

/* Compact padded/strided rows into canonical compact row-major representation. */
int lp_layout_compact_rows(
    const uint8_t          *src,
    const lp_tensor_desc_t *src_desc,
    uint8_t                *dst,
    const lp_tensor_desc_t *dst_desc);

/*
 * Copy `rows` logical rows of `row_bytes` from a physical source row stride
 * (`src_row_stride_bytes >= row_bytes`) into contiguous destination rows.
 * Bounds/overflow and in-place overlap direction are validated deterministically;
 * zero rows/row bytes or impossible overlapping directions return INVALID_ARG.
 */
int lp_layout_copy_rows_compact(
    const uint8_t *src,
    uint32_t       src_row_stride_bytes,
    uint8_t       *dst,
    uint32_t       rows,
    uint32_t       row_bytes);

/*
 * Copy `rows` logical rows of `row_bytes` from a physical source row stride into
 * padded destination rows (`dst_row_stride_bytes >= row_bytes`), filling each
 * destination row's trailing bytes with `pad_byte`. Same deterministic
 * validation and in-place overlap handling as `lp_layout_copy_rows_compact`.
 */
int lp_layout_copy_rows_pad(
    const uint8_t *src,
    uint32_t       src_row_stride_bytes,
    uint8_t       *dst,
    uint32_t       dst_row_stride_bytes,
    uint32_t       rows,
    uint32_t       row_bytes,
    uint8_t        pad_byte);

/*
 * Single-source FP32 quantization/dequantization scalar semantics shared by
 * `litenpu_cpu_quantize_f32` / `litenpu_cpu_dequantize_f32` and the fused
 * strided/permuted primitives below.
 *
 * `lp_layout_f32_scale_valid` returns nonzero iff `scale` is finite, strictly
 * positive and nonzero (positive subnormals are valid). `lp_layout_quantize_f32_scalar`
 * computes `round_ties_to_even(x / scale)` (NaN -> 0, saturating to INT32),
 * adds `zero_point` in 64-bit and clamps to the closed INT8/UINT8 destination
 * range. `lp_layout_dequantize_f32_scalar` evaluates
 * `(float)((int32_t)q - zero_point) * scale` with INT8 sign extension for
 * `src_dtype == INT8` and zero extension for `src_dtype == UINT8`.
 */
int lp_layout_f32_scale_valid(float scale);

uint8_t lp_layout_quantize_f32_scalar(
    float    x,
    float    scale,
    int32_t  zero_point,
    uint8_t  dst_dtype);

float lp_layout_dequantize_f32_scalar(
    uint8_t q_byte,
    uint8_t src_dtype,
    float   scale,
    int32_t zero_point);

/* Closed FP32 source-order transform for fused layout+quantization staging. */
typedef enum {
    LP_LAYOUT_XFORM_NONE      = 0, /* destination follows source logical row-major order */
    LP_LAYOUT_XFORM_NCHW_NHWC = 1, /* rank-4 [N,C,H,W] source -> contiguous [N,H,W,C] order */
    LP_LAYOUT_XFORM_NCL_NLC   = 2  /* rank-3 [N,C,L] source   -> contiguous [N,L,C] order */
} lp_layout_xform_t;

/*
 * Fused strided/permuted FP32 -> INT8/UINT8 quantization (MF-17 input staging).
 *
 * `src` addresses a little-endian FP32 logical view of rank `ndim` (`dims[0..ndim-1]`,
 * outermost first) with `src_byte_strides[0..ndim-1]`. When all source byte strides
 * are zero the view is dense C-contiguous FP32; otherwise the supplied strides are
 * used literally (zero strides alias elements). `layout_xform` selects the output
 * element order; `LP_LAYOUT_XFORM_NONE` writes source logical row-major traversal,
 * `LP_LAYOUT_XFORM_NCHW_NHWC` requires rank 4, and `LP_LAYOUT_XFORM_NCL_NLC` requires
 * rank 3. Each quantized output element is one byte in `LP_LAYOUT_XFORM` order.
 *
 * `dst_dtype` is the closed `litenpu_dtype_t` code for INT8 or UINT8. `scale` must be
 * finite and positive; `zero_point` is added after fixed-point ties-to-even rounding
 * via `lp_layout_quantize_f32_scalar` (shared with `litenpu_cpu_quantize_f32`) and
 * the result is clamped to the closed destination dtype range. `dst_bytes` is the
 * destination buffer capacity in bytes;
 * it must be at least the product of `dims[]`, and exactly that many bytes are written.
 *
 * Deterministic validation order/errors: NULL required pointers -> NULL_PTR; invalid
 * layout transform, scale, ndim/layout rank, or zero dimension -> INVALID_ARG;
 * destination dtype other than INT8/UINT8 -> UNSUPPORTED_DTYPE (scale is validated
 * before dtype); shape/stride/source/destination span or capacity failure -> BOUNDS.
 * Validation completes before any write.
 */
int lp_layout_quantize_f32_strided(
    const uint8_t    *src,
    uint32_t          ndim,
    const uint32_t   *dims,
    const uint64_t   *src_byte_strides,
    lp_layout_xform_t layout_xform,
    uint8_t          *dst,
    uint64_t          dst_bytes,
    uint8_t           dst_dtype,
    float             scale,
    int32_t           zero_point);

/*
 * Fused strided/permuted INT8/UINT8 -> FP32 dequantization (MF-17 output staging).
 *
 * `src` holds `count = product(dims[0..ndim-1])` contiguous INT8/UINT8 bytes in
 * `layout_xform` stream order: `LP_LAYOUT_XFORM_NONE` is logical row-major source order,
 * `LP_LAYOUT_XFORM_NCHW_NHWC` is the rank-4 `[N,H,W,C]` stream destined for logical
 * `[N,C,H,W]`, and `LP_LAYOUT_XFORM_NCL_NLC` is the rank-3 `[N,L,C]` stream destined
 * for logical `[N,C,L]`. `src_bytes` is the source buffer capacity in bytes and must be
 * at least `count`.
 *
 * `dst` addresses a little-endian FP32 logical view of rank `ndim` (`dims[0..ndim-1]`,
 * outermost first) with `dst_byte_strides[0..ndim-1]` in bytes. When all destination
 * byte strides are zero the view is dense C-contiguous FP32; otherwise the supplied
 * strides are used literally (zero strides alias elements). `src_dtype` is the closed
 * `litenpu_dtype_t` code for INT8 or UINT8. `scale` must be finite and positive; each
 * element is `(float)((int32_t)q - zero_point) * scale` via
 * `lp_layout_dequantize_f32_scalar` (shared with `litenpu_cpu_dequantize_f32`; `q`
 * sign-extended for INT8, zero-extended for UINT8).
 * `dst_bytes` is the destination buffer capacity in bytes; it must be at least the
 * dense byte span `count * 4` when all strides are zero, or the strided byte span
 * `max_offset + 4` otherwise. Exactly the addressed FP32 elements are written; gap bytes
 * in strided destinations are untouched.
 *
 * Deterministic validation order/errors: NULL required pointers -> NULL_PTR; invalid
 * layout transform, scale, ndim/layout rank, or zero dimension -> INVALID_ARG; source
 * dtype other than INT8/UINT8 -> UNSUPPORTED_DTYPE (scale is validated before dtype);
 * shape/stride/source/destination span or capacity failure -> BOUNDS. Validation
 * completes before any write.
 */
int lp_layout_dequantize_f32_strided(
    const uint8_t    *src,
    uint64_t          src_bytes,
    uint32_t          ndim,
    const uint32_t   *dims,
    const uint64_t   *dst_byte_strides,
    lp_layout_xform_t layout_xform,
    uint8_t          *dst,
    uint64_t          dst_bytes,
    uint8_t           src_dtype,
    float             scale,
    int32_t           zero_point);

/* Deterministic affine/symmetric quantization to canonical output dtype/layout. */
int lp_layout_quantize(
    const int32_t          *src,
    const lp_tensor_desc_t *dst_desc,
    uint8_t                *dst,
    const lp_quant_desc_t  *quant);

/* Deterministic dequantization from canonical input dtype/layout to INT32. */
int lp_layout_dequantize(
    const uint8_t          *src,
    const lp_tensor_desc_t *src_desc,
    int32_t                *dst,
    const lp_quant_desc_t  *quant);

/* Deterministic sliding-window im2col using frozen geometry/padding attributes. */
int lp_layout_im2col(
    const uint8_t          *src,
    const lp_tensor_desc_t *src_desc,
    uint8_t                *dst,
    const lp_tensor_desc_t *dst_desc,
    uint32_t                kh,
    uint32_t                kw,
    uint32_t                stride_h,
    uint32_t                stride_w,
    uint32_t                pad_t,
    uint32_t                pad_l,
    uint32_t                dil_h,
    uint32_t                dil_w);

/* Deterministic spatial/channel padding using frozen pad values and descriptor extents. */
int lp_layout_pad(
    const uint8_t          *src,
    const lp_tensor_desc_t *src_desc,
    uint8_t                *dst,
    const lp_tensor_desc_t *dst_desc,
    uint32_t                pad_t,
    uint32_t                pad_l,
    uint32_t                pad_b,
    uint32_t                pad_r,
    int32_t                 pad_value);


/*
 * Pure row-geometry helpers for CPU step mechanical execution.
 *
 * `lp_layout_dtype_elem_bytes` maps a closed non-packed dtype code to its
 * element size in bytes; packed 4-bit dtypes are rejected with
 * LITENPU_ERR_UNSUPPORTED_DTYPE. `lp_layout_row_stride_elems` validates a frozen
 * descriptor row stride in bytes against the dtype and logical columns and
 * returns the exact element stride. `lp_layout_rows_span_bytes` computes the
 * byte span of `rows` rows with `cols_bytes` logical row bytes and
 * `row_stride_bytes` physical row stride (0 means dense `cols_bytes`); when
 * `fill_row_tail` is nonzero, each row's trailing bytes up to the physical
 * stride are included in the last row. All helpers reject overflow and
 * impossible geometry deterministically with LITENPU_ERR_BOUNDS /
 * LITENPU_ERR_INVALID_ARG.
 */
int lp_layout_dtype_elem_bytes(
    uint8_t   dtype_code,
    uint32_t *elem_bytes_out);

int lp_layout_row_stride_elems(
    uint32_t row_stride_bytes,
    uint8_t  dtype_code,
    uint32_t cols,
    uint32_t *row_stride_elems_out);

int lp_layout_rows_span_bytes(
    uint32_t  rows,
    uint32_t  cols_bytes,
    uint32_t  row_stride_bytes,
    int       fill_row_tail,
    uint64_t *span_out);

/*
 * Pure CPU-step layout mechanics (ADR-0011 §7):
 *   - `lp_layout_slice_copy_bytes`: strided 2-D spatial/channel slice window copy
 *     between byte rows with frozen start/step indices.
 *   - `lp_layout_reshape_copy_2d`: element-wise reshape/compact copy between two
 *     strided 2-D views (element bytes 1, 2 or 4), with in-place overlap direction
 *     validation and dense flat identity handling.
 *   - `lp_layout_convert_rows_2d`: deterministic row-wise INT8/UINT8/INT32 dtype
 *     conversion with clamp bounds and strided source/destination rows, including
 *     deterministic in-place overlap direction handling.
 * All three validate pointers, strides, extents and span overflow before writes;
 * they contain no operator math beyond the closed conversion/saturation rules.
 */
int lp_layout_slice_copy_bytes(
    const uint8_t *src,
    uint32_t       src_row_stride_bytes,
    uint8_t       *dst,
    uint32_t       dst_row_stride_bytes,
    uint32_t       in_h,
    uint32_t       in_w,
    uint32_t       in_c,
    uint32_t       out_h,
    uint32_t       out_w,
    uint32_t       out_c,
    uint32_t       start_h,
    uint32_t       start_w,
    uint32_t       start_c,
    uint32_t       step_h,
    uint32_t       step_w,
    uint32_t       step_c);

int lp_layout_reshape_copy_2d(
    const uint8_t *src,
    uint32_t       src_row_stride_bytes,
    uint8_t       *dst,
    uint32_t       dst_row_stride_bytes,
    uint32_t       in_rows,
    uint32_t       in_cols,
    uint32_t       out_rows,
    uint32_t       out_cols,
    uint32_t       elem_bytes);

int lp_layout_convert_rows_2d(
    const uint8_t *src,
    uint8_t        src_dtype,
    uint32_t       src_row_stride_elems,
    uint8_t       *dst,
    uint8_t        dst_dtype,
    uint32_t       dst_row_stride_elems,
    uint32_t       rows,
    uint32_t       in_cols,
    uint32_t       out_cols,
    int32_t        clamp_min,
    int32_t        clamp_max);

/*
 * Pure layout matrix/access mechanics for CPU fallback operators (ADR-0011 §7).
 *
 * `lp_layout_matrix_t` describes either a row-major canonical tensor view
 * (`RAW`/`PADDED_ROW`/`ONCHIP`) or the legacy tile-blocked view described by frozen
 * hardware tile geometry. It carries only validated layout facts frozen by the
 * compiler/runtime binding path; operators perform no row-stride/default/tile
 * arithmetic themselves. `row_pitch_bytes == 0` selects the canonical dense byte
 * layout (`cols * elem_bytes`) for standalone direct-API callers.
 *
 * Primitives validate pointers, closed layout/dtype values, bounds and overflow
 * before any access. `lp_layout_matrix_finish_row` performs deterministic output
 * tail/tile-slot byte padding; `lp_layout_matrix_write_group_byte` maps grouped
 * convolution channel coordinates through the frozen group layout.
 */
typedef struct {
    uint32_t rows;              /* logical rows */
    uint32_t cols;              /* logical columns */
    uint32_t padded_rows;       /* tile-blocked padded rows (>= rows, multiple tile_rows) */
    uint32_t padded_cols;       /* tile-blocked/group padded columns */
    uint32_t elem_bytes;        /* element size in bytes (1, 2 or 4) */
    uint32_t row_pitch_bytes;   /* row-major physical row pitch bytes */
    uint32_t tile_rows;         /* tile-blocked tile height */
    uint32_t tile_cols;         /* tile-blocked tile width */
    uint32_t group_count;       /* grouped channel blocks (>= 1) */
    uint32_t group_valid_cols;  /* logical columns per group */
    uint32_t group_padded_cols; /* tile-blocked padded columns per group */
    uint8_t  dtype;             /* closed litenpu_dtype_t code */
    uint8_t  layout_kind;       /* closed lp_layout_kind_t */
    uint8_t  fill_tail;         /* row-major tail-byte fill enable */
    uint8_t  reserved;
} lp_layout_matrix_t;

/*
 * Initialize a matrix view. For non-tile-blocked layouts, `rows == 0` derives the
 * physical row capacity `ceil(span_bytes / row_pitch)` when `span_bytes > 0`;
 * `row_pitch_bytes == 0` selects canonical dense rows. Tile-blocked layouts require
 * `tile_rows > 0`, `tile_cols > 0`, `rows > 0`, `cols > 0`, and use frozen
 * `padded_rows`/`padded_cols` (0 selects minimal ceil-to-tile padding). Group fields
 * are normalized to at least one full logical group.
 */
int lp_layout_matrix_init(
    lp_layout_matrix_t *m,
    uint8_t             dtype,
    uint32_t            rows,
    uint32_t            cols,
    uint32_t            row_pitch_bytes,
    uint32_t            padded_rows,
    uint32_t            padded_cols,
    uint32_t            tile_rows,
    uint32_t            tile_cols,
    uint32_t            group_count,
    uint32_t            group_valid_cols,
    uint32_t            group_padded_cols,
    uint8_t             layout_kind,
    uint8_t             fill_tail,
    uint64_t            span_bytes);

int lp_layout_matrix_row_ptr(
    const lp_layout_matrix_t *m,
    uint8_t                  *base,
    uint32_t                  row,
    uint8_t                 **row_ptr_out);

int lp_layout_matrix_crow_ptr(
    const lp_layout_matrix_t *m,
    const uint8_t            *base,
    uint32_t                  row,
    const uint8_t           **row_ptr_out);

int lp_layout_matrix_read_byte(
    const lp_layout_matrix_t *m,
    const uint8_t            *base,
    uint32_t                  row,
    uint32_t                  col,
    uint8_t                  *value_out);

int lp_layout_matrix_write_byte(
    const lp_layout_matrix_t *m,
    uint8_t                  *base,
    uint32_t                  row,
    uint32_t                  col,
    uint8_t                   value);

int lp_layout_matrix_write_group_byte(
    const lp_layout_matrix_t *m,
    uint8_t                  *base,
    uint32_t                  row,
    uint32_t                  group,
    uint32_t                  col,
    uint8_t                   value);

int lp_layout_matrix_write_elem(
    const lp_layout_matrix_t *m,
    uint8_t                  *base,
    uint32_t                  row,
    uint32_t                  col,
    uint32_t                  value);

int lp_layout_matrix_finish_row(
    const lp_layout_matrix_t *m,
    uint8_t                  *base,
    uint32_t                  row,
    uint8_t                   pad_byte);

int lp_layout_broadcast_offset(
    const lp_layout_matrix_t *m,
    uint8_t                   bcast_code,
    uint32_t                  h,
    uint32_t                  w,
    uint32_t                  out_w,
    uint32_t                  col,
    uint64_t                 *offset_out);

uint32_t lp_layout_align_up_u32(uint32_t value, uint32_t align);

int lp_layout_tile_count(
    uint32_t  padded_extent,
    uint32_t  tile_extent,
    uint32_t *tile_count_out);

int lp_layout_tile_split(
    uint32_t  index,
    uint32_t  tile_extent,
    uint32_t *tile_index_out,
    uint32_t *lane_index_out);

int lp_layout_pad_rows_2d(
    const uint8_t *src,
    uint32_t       src_row_pitch_bytes,
    uint32_t       rows,
    uint32_t       cols,
    uint8_t       *dst,
    uint32_t       dst_row_pitch_bytes,
    uint32_t       padded_rows,
    uint32_t       padded_cols,
    uint8_t        pad_byte);

/*
 * Per-group dense `IM2COL_NEEDED` HW activation scratch geometry
 * (`CONV2D` grouped channels or single-group `GEMM`). The 8-bit dense leaf is
 * `[m_padded, k_padded]` bytes, so:
 *   - `group_stride_bytes = m_padded * k_padded`;
 *   - `total_bytes = groups * group_stride_bytes` (all channel groups);
 *   - group `g` occupies `[base_offset + g * group_stride_bytes,
 *     base_offset + (g + 1) * group_stride_bytes)`.
 * All arithmetic is checked (zero dims/groups or overflow -> BOUNDS).
 */
typedef struct {
    uint32_t groups;
    uint64_t group_stride_bytes;
    uint64_t total_bytes;
} lp_layout_hw_scratch_geom_t;

int lp_layout_hw_scratch_geom(
    uint32_t                   m_padded,
    uint32_t                   k_padded,
    uint32_t                   groups,
    lp_layout_hw_scratch_geom_t *out);

int lp_layout_hw_scratch_group_offset(
    uint64_t                     base_offset_bytes,
    const lp_layout_hw_scratch_geom_t *geom,
    uint32_t                     group_idx,
    uint64_t                    *offset_out);

/*
 * Mechanical CPU materialization of the dense `[m_padded, k_padded]` activation
 * scratch buffer required by a wire `IM2COL_NEEDED` HW layer (`CONV2D` im2col
 * NHWC sliding-window patch matrix or `GEMM` padded row copy). This mirrors the
 * compiler emulator's `materialize_hw_input_buffer` exactly:
 *   - spatial out-of-bounds taps are filled with `in_zp` (raw byte);
 *   - K-tail and M-padding bytes are filled with `in_zp` when `k_pad_is_zp`
 *     is nonzero (`ASYM_WEIGHT_ZP`/`GROUP_QUANT`/UINT8 input), else zero;
 *   - `src_row_stride_bytes == 0` defaults to `in_c`; input dtype is 8-bit.
 * Pure layout primitive: no allocation/global state/backend calls.
 */
typedef struct {
    uint8_t  is_conv2d;             /* 1: CONV2D im2col, 0: GEMM padded row copy */
    uint8_t  in_dtype;              /* `INT8` or `UINT8` */
    uint8_t  in_zp;                 /* raw zero-point byte */
    uint8_t  k_pad_is_zp;           /* nonzero: K-tail/M-pad fill = in_zp */
    uint32_t in_h;
    uint32_t in_w;
    uint32_t in_c;
    uint32_t out_h;
    uint32_t out_w;
    uint32_t m_padded;
    uint32_t k_padded;
    uint32_t kh;
    uint32_t kw;
    uint32_t stride_h;
    uint32_t stride_w;
    uint32_t dil_h;
    uint32_t dil_w;
    uint32_t pad_t;
    uint32_t pad_l;
    uint32_t group_idx;
    uint32_t groups;
    uint32_t src_row_stride_bytes;  /* 0 -> in_c */
} lp_layout_hw_prepass_t;

int lp_layout_hw_input_prepass(
    const lp_layout_hw_prepass_t *req,
    const uint8_t                *src,
    uint64_t                      src_bytes,
    uint8_t                      *dst,
    uint64_t                      dst_bytes);

int lp_layout_packed_weight_tile_bytes(
    uint32_t  tile_n,
    uint32_t  tile_k,
    uint32_t  dma_bytes,
    uint32_t  k_padded,
    int       w_is_4b,
    int       grp_quant,
    uint32_t  group_size,
    uint64_t *bytes_out);

int lp_layout_w4_nibble_index(
    uint32_t  tile_n,
    uint32_t  simd_k,
    uint32_t  lanes_n,
    int       double_k,
    uint32_t  nl,
    uint32_t  kl,
    uint64_t *nibble_index_out);

/*
 * Pure runtime layout derivatives shared by runner/liveness/CPU fallback/step
 * execution paths (ADR-0011 §7). All geometry/stride/tile/group decisions are
 * computed only in approved layout modules; runtime modules consume these
 * deterministic primitives instead of hand-deriving layout arithmetic.
 */

/* Row byte-width / element-span helpers (32-bit checked byte arithmetic). */
int lp_layout_row_logical_bytes(
    uint32_t  cols,
    uint32_t  elem_bytes,
    uint32_t *bytes_out);

int lp_layout_row_stride_bytes(
    uint32_t  stride_elems,
    uint32_t  elem_bytes,
    uint32_t *bytes_out);

int lp_layout_rows_span_elems(
    uint32_t  rows,
    uint32_t  cols,
    uint32_t  elem_bytes,
    uint32_t  row_stride_elems,
    int       fill_row_tail,
    uint64_t *span_out);

int lp_layout_row_has_tail(
    uint32_t row_stride_bytes,
    uint32_t cols,
    uint32_t elem_bytes,
    int     *has_tail_out);

/* Rank-1 packed 4-bit row bytes = ceil(count / 2) with overflow validation. */
int lp_layout_packed4_row_bytes(
    uint64_t  count,
    uint64_t *row_bytes_out);

/* Broadcast-row byte span (`bcast`: 0 full, 1 single row [1,1,C], 2 single col, 3 scalar). */
int lp_layout_where_row_span(
    uint32_t  rows,
    uint32_t  cols,
    uint32_t  elem_bytes,
    uint32_t  row_stride_bytes,
    uint32_t  bcast_code,
    uint64_t *span_out);

/* Pure normalized tensor-descriptor row geometry (liveness/direct-IO view boundary). */
typedef struct {
    uint64_t row_bytes;
    uint64_t row_stride;
    int      row_padded;
    int      tail_padded;
    int      requires_canonicalize;
} lp_layout_row_geom_t;

int lp_layout_row_geom_from_desc(
    const lp_tensor_desc_t *td,
    uint64_t                span_byte_len,
    uint64_t                logical_byte_size,
    lp_layout_row_geom_t   *out);

/* IO prepack logical channel/row/storage geometry and two-phase row copy/pad. */
int lp_layout_io_logical_channels(
    uint32_t       ndim,
    const uint32_t *shape,
    uint8_t        layout,
    uint32_t      *ch_out);

int lp_layout_io_logical_rows(
    uint32_t       ndim,
    const uint32_t *shape,
    uint8_t        layout,
    uint32_t      *rows_out);

int lp_layout_io_storage_bytes(
    uint32_t       prepack_kind,
    uint8_t        dtype,
    uint32_t       ndim,
    const uint32_t *shape,
    uint8_t        layout,
    uint32_t       row_stride_bytes,
    uint32_t       byte_size,
    uint32_t      *storage_bytes_out);

void lp_layout_compact_rows_inplace(
    void    *buf,
    uint32_t num_rows,
    uint32_t valid_cols,
    uint32_t src_row_stride);

int lp_layout_prepack_rows_u8(
    const uint8_t *src,
    uint8_t       *dst,
    uint32_t       rows,
    uint32_t       logical_ch,
    uint32_t       row_stride,
    uint8_t        pad_value);

/*
 * Full view-aware v6 input prepack (layout/quantization/channel-pad fusion).
 * Consumes a validated logical view descriptor (`shape`/`byte_strides` may be
 * NULL only for contiguous NONE-layout inputs) and writes `rows * row_stride`
 * bytes into `dst`. Covers NONE contiguous/strided, NCHW->NHWC and NCL->NLC
 * permutations, FP32 boundary quantization, and trailing-channel pad fill.
 * Invalid metadata returns BAD_ABI/BOUNDS/INVALID_ARG/NULL_PTR; overlap-free
 * and in-place-safe row copies preserve deterministic destination bytes.
 */
typedef struct {
    const int64_t *shape;
    const int64_t *byte_strides;
    uint32_t       rows;
    uint32_t       channels;
    uint32_t       row_stride_bytes;
    uint32_t       src_elem_bytes;
    uint32_t       ndim;
    uint8_t        prepack_kind;
    uint8_t        dst_dtype;
    uint8_t        pad_value;
    uint8_t        layout_xform;
    uint8_t        needs_quant;
    uint8_t        is_contiguous;
    uint8_t        reserved[2];
    float          scale;
    int32_t        zero_point;
} lp_prepack_view_t;

int lp_layout_prepack_view_u8(
    const lp_prepack_view_t *view,
    const uint8_t           *src,
    uint8_t                 *dst,
    uint64_t                 dst_bytes);

/* Planner-row view geometry derived mechanically from a frozen tensor descriptor. */
typedef struct {
    uint32_t rows;
    uint32_t row_bytes;
    uint32_t row_stride_bytes;
    uint64_t logical_bytes;
    uint8_t  layout_kind;
    uint8_t  dtype;
} lp_layout_desc_row_view_t;

int lp_layout_desc_row_view(
    const lp_tensor_desc_t      *td,
    lp_layout_desc_row_view_t   *out);

/* Epilogue record/byte-count layout (closed MAX/SELECT count mode). */
typedef enum {
    LP_LAYOUT_EPI_MAX    = 0, /* count = max(valid_cols, padded_cols) */
    LP_LAYOUT_EPI_SELECT = 1  /* count = use_padded ? padded_cols : valid_cols */
} lp_layout_epi_mode_t;

int lp_layout_epi_plan(
    uint32_t              valid_cols,
    uint32_t              padded_cols,
    lp_layout_epi_mode_t  mode,
    int                   use_padded,
    int                   per_channel,
    uint32_t              record_bytes,
    uint32_t             *record_count_out,
    uint64_t             *bytes_out);

int lp_layout_epi_bytes(
    uint32_t  record_count,
    uint32_t  record_bytes,
    uint64_t *bytes_out);

/* Packed-weight / grouped-convolution layout geometry helpers. */
int lp_layout_weight_block_offset(
    uint32_t  index,
    uint64_t  block_bytes,
    uint64_t *byte_offset_out);

int lp_layout_group_channels(
    uint32_t  in_c,
    uint32_t  out_c,
    uint32_t  groups,
    uint32_t *c_in_g_out,
    uint32_t *c_out_g_out);

int lp_layout_group_extent(
    uint32_t  total,
    uint32_t  groups,
    uint32_t *per_group_out);

int lp_layout_group_layout(
    uint32_t  out_cols,
    uint32_t  n_padded,
    uint32_t  groups,
    uint32_t  tile_n,
    int       compute_tiles,
    uint32_t *group_valid_out,
    uint32_t *group_padded_out,
    uint32_t *group_tiles_out);

int lp_layout_group_channel_index(
    uint32_t  group,
    uint32_t  per_group,
    uint32_t  local,
    uint32_t *index_out);

int lp_layout_conv_weight_k_total(
    uint32_t  kh,
    uint32_t  kw,
    uint32_t  c_in_g,
    uint32_t *k_total_out);

int lp_layout_conv_group_k_step(
    uint32_t  c_in_g,
    uint32_t  tile_k,
    int       weights_packed,
    int       spatial_im2col_packed,
    uint32_t *k_step_out);

int lp_layout_conv_tap_k_index(
    uint32_t  kh_i,
    uint32_t  kw,
    uint32_t  kw_i,
    uint32_t  c_stride,
    uint32_t *k_tap_out);

int lp_layout_conv_group_weight_base(
    uint32_t  group,
    uint32_t  c_out_g,
    uint32_t  k_total_raw,
    uint32_t  n_tiles_g,
    uint64_t  nt_bytes,
    int       weights_packed,
    uint64_t *byte_offset_out);

int lp_layout_packed_weight_tile_ok(
    uint32_t  tile_n,
    uint32_t  tile_k,
    uint32_t  simd_k,
    uint32_t  lanes_n,
    uint32_t  dma_bytes,
    int      *ok_out);

int lp_layout_packed_weight_group_ok(
    uint32_t  tile_k,
    uint32_t  group_size,
    int      *ok_out);

int lp_layout_w4_is_double_k(
    uint32_t  tile_k,
    uint32_t  simd_k,
    uint32_t  lanes_n,
    uint32_t  dma_bytes,
    int      *is_double_out);

typedef struct {
    uint64_t elem_byte_offset;   /* byte offset relative to tile base */
    uint64_t group_param_offset; /* byte offset relative to tile base (when has_group_param) */
    uint8_t  high_nibble;
    uint8_t  has_group_param;
    uint8_t  valid;
    uint8_t  reserved;
} lp_layout_weight_loc_t;

int lp_layout_packed_weight_locate(
    uint32_t  tile_n,
    uint32_t  tile_k,
    uint32_t  simd_k,
    uint32_t  lanes_n,
    uint32_t  dma_bytes,
    int       double_k,
    int       w_is_4b,
    int       grp_quant,
    uint32_t  group_size,
    uint32_t  nl,
    uint32_t  k_idx,
    lp_layout_weight_loc_t *loc_out);

/* Per-output-channel W4/raw W4A8 weight row layout (CONV_TRANSPOSE2D fallback/validation). */
typedef struct {
    uint32_t k_per_oc;
    uint32_t group_size;
    uint32_t oc_stride;
    uint32_t header_bytes;
    uint32_t nibble_bytes;
    uint8_t  w_is_4b;
    uint8_t  grp_quant;
    uint8_t  reserved[2];
} lp_layout_wrow_t;

int lp_layout_wrow_init(
    uint32_t          k_per_oc,
    int               w_is_4b,
    int               grp_quant,
    uint32_t          group_size,
    lp_layout_wrow_t *out);

int lp_layout_wrow_locate(
    const lp_layout_wrow_t *geom,
    uint32_t                oc,
    uint32_t                k_idx,
    uint64_t               *byte_offset_out,
    int                    *high_nibble_out,
    uint64_t               *group_param_offset_out);

int lp_layout_wrow_total_bytes(
    const lp_layout_wrow_t *geom,
    uint32_t                rows,
    uint64_t               *bytes_out);

/* Frozen package hw_geometry field extraction/validation. */
typedef struct {
    uint32_t tile_m;
    uint32_t tile_n;
    uint32_t tile_k;
    uint32_t simd_k;
    uint32_t lanes_n;
    uint32_t dma_bytes;
} lp_layout_hw_geom_t;

int lp_layout_hw_geometry_extract(
    const lp_hw_geometry_t *geo,
    lp_layout_hw_geom_t    *out);

/* Legacy direct-API layout preparation (pure caps/frozen-field derivation). */
typedef struct {
    uint32_t batch;
    uint32_t in_h;
    uint32_t in_w;
    uint32_t in_c;
    uint32_t out_h;
    uint32_t out_w;
    uint32_t out_c;
    uint32_t kh;
    uint32_t kw;
    uint32_t groups;
    uint32_t in1_row_stride;
    uint32_t in2_row_stride;
    uint32_t out_row_stride;
    uint32_t where_y_row_stride;
    uint32_t k_padded_override;
    uint32_t where_bcast_mask;
    uint32_t cap_tile_m;
    uint32_t cap_tile_n;
    uint32_t cap_tile_k;
    uint32_t cap_simd_k;
    uint32_t cap_lanes_n;
    uint32_t cap_dma_bytes;
    uint8_t  in1_dtype;
    uint8_t  in2_dtype;
    uint8_t  out_dtype;
    uint8_t  where_sflags;
    uint8_t  is_nop;
    uint8_t  is_conv2d;
    uint8_t  is_conv_transpose2d;
    uint8_t  is_gemm;
    uint8_t  is_batched_matmul;
    uint8_t  is_elemwise;
    uint8_t  is_where;
    uint8_t  has_caps;
    uint8_t  in2_present;
    uint8_t  where_y_present;
    uint8_t  transpose_b;
    uint8_t  weights_packed;
    uint8_t  tile_blocked_in;
    uint8_t  tile_blocked_out;
    uint8_t  spatial_im2col_packed;
    uint8_t  strided_out_pad_zp;
} lp_layout_direct_op_t;

typedef struct {
    lp_layout_matrix_t in1;
    lp_layout_matrix_t in2;
    lp_layout_matrix_t out;
    lp_layout_matrix_t where_y;
    uint32_t           m_padded;
    uint32_t           n_padded;
    uint32_t           k_padded;
    uint32_t           tile_m;
    uint32_t           tile_n;
    uint32_t           tile_k;
    uint32_t           simd_k;
    uint32_t           lanes_n;
    uint32_t           dma_bytes;
    uint32_t           groups;
    uint32_t           group_padded_cols;
    uint32_t           group_valid_cols;
    uint32_t           group_tiles;
} lp_layout_direct_exec_t;

int lp_layout_direct_prepare(
    const lp_layout_direct_op_t *src,
    lp_layout_direct_exec_t     *out);


#ifdef __cplusplus
}
#endif

#endif /* LITENPU_DRV_LAYOUT_H */
