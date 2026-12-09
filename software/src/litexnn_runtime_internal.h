/*
 * This file is part of LiteXNN.
 *
 * Copyright (c) 2026 LiteXNN Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Shared internal inline helpers & hardware dispatcher prototypes for the LiteXNN C99 runtime.
 */

#ifndef LITEXNN_RUNTIME_INTERNAL_H_
#define LITEXNN_RUNTIME_INTERNAL_H_

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "litexnn_runtime.h"

/* Alignment, DType & Clamping Helpers ---------------------------------------------------------- */

static inline size_t rt_align_up_size(size_t val, size_t align)
{
    return ((val + align - 1u) / align) * align;
}

static inline uint32_t rt_align_up_u32(uint32_t val, uint32_t align)
{
    return ((val + align - 1u) / align) * align;
}

static inline uint16_t rt_aux_u16(const litexnn_layer_desc_t *layer)
{
    return (uint16_t)((uint16_t)layer->reserved3 | ((uint16_t)layer->reserved4 << 8));
}

static inline uint8_t rt_out_dtype_code(const litexnn_layer_desc_t *layer)
{
    uint8_t dt = (uint8_t)(layer->out_dtype & 0xFFu);
    return (dt == 0u) ? (uint8_t)LITEXNN_DTYPE_INT8 : dt;
}

static inline uint8_t rt_in2_dtype_code(const litexnn_layer_desc_t *layer)
{
    if ((layer->reserved5 & LITEXNN_SUBFLAG_IN2_UINT8) != 0u) {
        return (uint8_t)LITEXNN_DTYPE_UINT8;
    }
    if (layer->w_dtype == (uint8_t)LITEXNN_DTYPE_UINT8) {
        return (uint8_t)LITEXNN_DTYPE_UINT8;
    }
    return (uint8_t)LITEXNN_DTYPE_INT8;
}

static inline uint8_t rt_pre_lut_dtype_code(const litexnn_layer_desc_t *layer)
{
    if ((layer->flags & LITEXNN_LAYER_FLAG_FUSED_LUT) != 0u) {
        return ((layer->reserved5 & LITEXNN_SUBFLAG_PRE_LUT_UINT8) != 0u)
            ? (uint8_t)LITEXNN_DTYPE_UINT8
            : (uint8_t)LITEXNN_DTYPE_INT8;
    }
    return rt_out_dtype_code(layer);
}

static inline int8_t rt_pack_clamp_byte(int16_t val, uint8_t dt_code)
{
    if (dt_code == (uint8_t)LITEXNN_DTYPE_UINT8) {
        if (val < 0) {
            return (int8_t)0;
        }
        if (val > 255) {
            return (int8_t)(uint8_t)255u;
        }
        return (int8_t)(uint8_t)val;
    }
    if (val < -128) {
        return -128;
    }
    if (val > 127) {
        return 127;
    }
    return (int8_t)val;
}

/* Layer Geometry, Stride & Weight Footprint Helpers -------------------------------------------- */

static inline uint32_t rt_layer_bmm_src2_cols(const litexnn_layer_desc_t *layer)
{
    return ((layer->flags & LITEXNN_LAYER_FLAG_TRANSPOSE_B) != 0u)
        ? (uint32_t)layer->in_c
        : (uint32_t)layer->out_c;
}

static inline uint32_t rt_layer_bmm_src2_rows_per_batch(const litexnn_layer_desc_t *layer)
{
    return ((layer->flags & LITEXNN_LAYER_FLAG_TRANSPOSE_B) != 0u)
        ? (uint32_t)layer->out_c
        : (uint32_t)layer->in_c;
}

static inline void rt_layer_bmm_dims(
    const litexnn_layer_desc_t *layer,
    uint32_t                   *batch_out,
    uint32_t                   *m_per_batch_out)
{
    uint32_t aux_b = (uint32_t)rt_aux_u16(layer);
    uint32_t batch = (aux_b > 0u) ? aux_b : 1u;
    uint32_t m_per = (batch > 1u && layer->in_h == batch && layer->out_h == batch)
        ? (uint32_t)layer->in_w
        : ((uint32_t)layer->out_h * (uint32_t)layer->out_w);
    *batch_out       = batch;
    *m_per_batch_out = m_per;
}

static inline int rt_layer_transpose_dims(
    const litexnn_layer_desc_t *layer,
    uint32_t                   *batch_out,
    uint32_t                   *in_rows_per_b_out,
    uint32_t                   *out_rows_per_b_out)
{
    uint8_t subop = layer->reserved0;
    if (subop == (uint8_t)LITEXNN_TRANSPOSE_SUBOP_MAT2D) {
        uint32_t m_rows = (uint32_t)layer->out_c;
        uint32_t n_cols = (uint32_t)layer->in_c;
        if (m_rows == 0u || n_cols == 0u) {
            return LITEXNN_ERR_BOUNDS;
        }
        uint32_t aux_b   = (uint32_t)rt_aux_u16(layer);
        uint32_t in_tot  = (uint32_t)layer->in_h  * (uint32_t)layer->in_w;
        uint32_t out_tot = (uint32_t)layer->out_h * (uint32_t)layer->out_w;
        uint32_t batch   = 1u;
        if (aux_b > 1u) {
            batch = aux_b;
        } else if (in_tot >= m_rows && out_tot >= n_cols &&
                   (in_tot % m_rows) == 0u && (out_tot % n_cols) == 0u &&
                   (in_tot / m_rows) == (out_tot / n_cols)) {
            batch = in_tot / m_rows;
        }
        if ((in_tot != m_rows && in_tot != (batch * m_rows)) ||
            (out_tot != n_cols && out_tot != (batch * n_cols))) {
            return LITEXNN_ERR_BOUNDS;
        }
        *batch_out          = batch;
        *in_rows_per_b_out  = m_rows;
        *out_rows_per_b_out = n_cols;
        return LITEXNN_OK;
    }

    if (subop == (uint8_t)LITEXNN_TRANSPOSE_SUBOP_SWAP_MID) {
        uint32_t ch = (uint32_t)layer->in_c;
        uint32_t d1 = (uint32_t)layer->out_w;
        uint32_t d2 = (uint32_t)layer->in_w;
        if (ch == 0u || ch != (uint32_t)layer->out_c || d1 == 0u || d2 == 0u) {
            return LITEXNN_ERR_BOUNDS;
        }
        uint32_t aux_b = (uint32_t)rt_aux_u16(layer);
        uint32_t batch = 1u;
        if (layer->in_h == d1 && layer->out_h == d2) {
            batch = (aux_b > 0u) ? aux_b : 1u;
        } else if ((layer->in_h % d1) == 0u && (layer->out_h % d2) == 0u &&
                   (layer->in_h / d1) == (layer->out_h / d2) && (layer->in_h / d1) > 0u) {
            batch = (uint32_t)layer->in_h / d1;
        } else {
            return LITEXNN_ERR_BOUNDS;
        }
        *batch_out          = batch;
        *in_rows_per_b_out  = d1 * d2;
        *out_rows_per_b_out = d2 * d1;
        return LITEXNN_OK;
    }

    return LITEXNN_ERR_UNSUPPORTED_OP;
}

static inline uint32_t rt_layer_norm_total_rows(const litexnn_layer_desc_t *layer)
{
    uint32_t base_m    = (uint32_t)layer->out_h * (uint32_t)layer->out_w;
    bool     is_causal = (layer->op_type == (uint8_t)LITEXNN_OP_SOFTMAX) &&
                         ((layer->reserved0 & LITEXNN_SOFTMAX_R0_CAUSAL_MASK) != 0u);
    uint32_t batch     = (!is_causal && rt_aux_u16(layer) > 1u && layer->m_padded != base_m)
        ? (uint32_t)rt_aux_u16(layer)
        : 1u;
    return base_m * batch;
}

static inline uint32_t rt_layer_total_in_rows(const litexnn_layer_desc_t *layer)
{
    if (layer->op_type == (uint8_t)LITEXNN_OP_BATCHED_MATMUL) {
        uint32_t b = 1u, m = 0u;
        rt_layer_bmm_dims(layer, &b, &m);
        return b * m;
    }
    if (layer->op_type == (uint8_t)LITEXNN_OP_TRANSPOSE_2D) {
        uint32_t b = 1u, ir = 0u, orows = 0u;
        if (rt_layer_transpose_dims(layer, &b, &ir, &orows) == LITEXNN_OK) {
            return b * ir;
        }
    }
    if (layer->op_type == (uint8_t)LITEXNN_OP_LAYERNORM ||
        layer->op_type == (uint8_t)LITEXNN_OP_RMSNORM ||
        layer->op_type == (uint8_t)LITEXNN_OP_SOFTMAX) {
        return rt_layer_norm_total_rows(layer);
    }
    return (uint32_t)layer->in_h * (uint32_t)layer->in_w;
}

static inline uint32_t rt_layer_total_out_rows(const litexnn_layer_desc_t *layer)
{
    if (layer->op_type == (uint8_t)LITEXNN_OP_BATCHED_MATMUL) {
        uint32_t b = 1u, m = 0u;
        rt_layer_bmm_dims(layer, &b, &m);
        return b * m;
    }
    if (layer->op_type == (uint8_t)LITEXNN_OP_TRANSPOSE_2D) {
        uint32_t b = 1u, ir = 0u, orows = 0u;
        if (rt_layer_transpose_dims(layer, &b, &ir, &orows) == LITEXNN_OK) {
            return b * orows;
        }
    }
    if (layer->op_type == (uint8_t)LITEXNN_OP_LAYERNORM ||
        layer->op_type == (uint8_t)LITEXNN_OP_RMSNORM ||
        layer->op_type == (uint8_t)LITEXNN_OP_SOFTMAX) {
        return rt_layer_norm_total_rows(layer);
    }
    return (uint32_t)layer->out_h * (uint32_t)layer->out_w;
}

static inline uint32_t rt_anti_conflict_stride(uint32_t row_bytes)
{
    if (row_bytes >= LITEXNN_PAD64_MIN_STRIDE && (row_bytes % LITEXNN_PAD64_CONFLICT_MOD) == 0u) {
        return rt_align_up_u32(row_bytes, LITEXNN_ALIGN_BYTES) + LITEXNN_PAD64_EXTRA_BYTES;
    }
    return row_bytes;
}

static inline bool rt_layer_in_onchip(const litexnn_layer_desc_t *layer)
{
    return (layer->out_dtype & LITEXNN_LAYER_SPACE_IN_ONCHIP) != 0u;
}

static inline bool rt_layer_in2_onchip(const litexnn_layer_desc_t *layer)
{
    return (layer->out_dtype & LITEXNN_LAYER_SPACE_IN2_ONCHIP) != 0u;
}

static inline bool rt_layer_out_onchip(const litexnn_layer_desc_t *layer)
{
    return (layer->out_dtype & LITEXNN_LAYER_SPACE_OUT_ONCHIP) != 0u;
}

static inline int8_t *rt_arena_ptr(const litexnn_context_t *ctx, uint32_t arena_off, bool is_onchip)
{
    if (is_onchip) {
        return (int8_t *)litexnn_onchip_ptr_from_off(arena_off);
    }
    return (int8_t *)(ctx->arena + arena_off);
}

static inline const int8_t *rt_arena_const_ptr(const litexnn_context_t *ctx, uint32_t arena_off, bool is_onchip)
{
    if (is_onchip) {
        return (const int8_t *)litexnn_onchip_ptr_from_off(arena_off);
    }
    return (const int8_t *)(ctx->arena + arena_off);
}

static inline uint32_t rt_layer_src1_stride(
    const litexnn_context_t    *ctx,
    const litexnn_layer_desc_t *layer)
{
    uint32_t base = ((layer->flags & LITEXNN_LAYER_FLAG_STRIDED_IN) != 0u)
        ? rt_align_up_u32(layer->in_c, ctx->hw_caps.tile_n)
        : (uint32_t)layer->in_c;
    return ((layer->flags & LITEXNN_LAYER_FLAG_PAD64_IN) != 0u)
        ? rt_anti_conflict_stride(base)
        : base;
}

static inline uint32_t rt_layer_src2_stride(
    const litexnn_context_t    *ctx,
    const litexnn_layer_desc_t *layer)
{
    uint32_t cols = (layer->op_type == (uint8_t)LITEXNN_OP_BATCHED_MATMUL)
        ? rt_layer_bmm_src2_cols(layer)
        : (uint32_t)layer->in_c;
    uint32_t base = ((layer->reserved5 & LITEXNN_SUBFLAG_STRIDED_IN2) != 0u)
        ? rt_align_up_u32(cols, ctx->hw_caps.tile_n)
        : cols;
    bool has_p64_in2 = (layer->op_type == (uint8_t)LITEXNN_OP_ELEMWISE_ADD ||
                        layer->op_type == (uint8_t)LITEXNN_OP_ELEMWISE_MUL ||
                        layer->op_type == (uint8_t)LITEXNN_OP_BATCHED_MATMUL) &&
                       ((layer->reserved0 & LITEXNN_R0_PAD64_IN2) != 0u);
    return has_p64_in2 ? rt_anti_conflict_stride(base) : base;
}

static inline uint32_t rt_layer_dst_stride(
    const litexnn_context_t    *ctx,
    const litexnn_layer_desc_t *layer)
{
    uint32_t base = ((layer->flags & LITEXNN_LAYER_FLAG_STRIDED_OUT) != 0u)
        ? rt_align_up_u32(layer->out_c, ctx->hw_caps.tile_n)
        : (uint32_t)layer->out_c;
    return ((layer->flags & LITEXNN_LAYER_FLAG_PAD64_OUT) != 0u)
        ? rt_anti_conflict_stride(base)
        : base;
}

static inline uint32_t rt_u32_log2_pow2(uint32_t v)
{
    uint32_t sh = 0u;
    while ((v >> 1) != 0u) {
        v >>= 1;
        sh += 1u;
    }
    return sh;
}

static inline size_t rt_gemm_ntile_weight_bytes(
    const litexnn_context_t    *ctx,
    const litexnn_layer_desc_t *layer,
    uint32_t                    k_span)
{
    uint32_t tn        = (ctx->hw_caps.tile_n > 0u)    ? (uint32_t)ctx->hw_caps.tile_n    : 16u;
    uint32_t tk        = (ctx->hw_caps.tile_k > 0u)    ? (uint32_t)ctx->hw_caps.tile_k    : 16u;
    uint32_t dma_bytes = (ctx->hw_caps.dma_bytes > 0u) ? (uint32_t)ctx->hw_caps.dma_bytes : 16u;
    if (k_span == 0u) {
        return 0u;
    }
    bool w_is_4b = (layer->w_dtype == (uint8_t)LITEXNN_DTYPE_INT4 ||
                    layer->w_dtype == (uint8_t)LITEXNN_DTYPE_UINT4);
    if (!w_is_4b) {
        return (size_t)k_span * (size_t)tn;
    }
    size_t num_kt  = (size_t)(k_span / tk);
    size_t ktile_b = (size_t)((tn * tk) / 2u);
    if ((layer->flags & LITEXNN_LAYER_FLAG_GROUP_QUANT) == 0u) {
        return num_kt * ktile_b;
    }
    uint32_t group_size = 1u << layer->reserved1;
    size_t   num_grps   = (size_t)((k_span + group_size - 1u) / group_size);
    size_t   hdr_b      = (size_t)rt_align_up_u32(2u * tn, dma_bytes);
    return (num_grps * hdr_b) + (num_kt * ktile_b);
}

/* Hardware Layer-Family Dispatchers & CommandRing Batch Queue (`litexnn_hw_dispatch.c`) ------ */

typedef struct {
    uint16_t start_layer;
    uint16_t end_layer;
    uint32_t desc_off;
    uint32_t desc_cnt;
    uint32_t hw_dirty_lo;
    uint32_t hw_dirty_hi;
    uint32_t hw_layers;
} litexnn_baked_seg_t;

void     litexnn_hw_reset_batch(void);
uint32_t litexnn_hw_pending_batch_count(void);
int      litexnn_hw_flush_batch(litexnn_context_t *ctx);
bool     litexnn_hw_cmd_ring_active(const litexnn_context_t *ctx);

void     litexnn_hw_begin_bake_capture(litexnn_hw_tile_desc_t *dst_buf, uint32_t cap);
uint32_t litexnn_hw_end_bake_capture(bool *overflow_out);
int      litexnn_hw_lookup_or_alloc_bake_slot(
    const litexnn_context_t     *ctx,
    uint8_t                      io_mode_flags,
    int                         *is_hit_out,
    litexnn_hw_tile_desc_t     **pool_out,
    uint32_t                    *pool_cap_out,
    litexnn_baked_seg_t        **segs_out,
    uint32_t                   **num_segs_out);
void     litexnn_hw_commit_bake_slot(int slot_idx, uint32_t total_descs);

int litexnn_hw_run_gemm_group(
    litexnn_context_t          *ctx,
    const litexnn_layer_desc_t *layer,
    const int8_t               *act_base_ptr,
    uint32_t                    act_row_stride,
    const int8_t               *w_group_ptr,
    const uint8_t              *epi_group_ptr,
    const uint8_t              *lut_ptr,
    int8_t                     *out_group_ptr,
    uint32_t                    out_row_stride,
    uint32_t                    n_pad_group,
    uint8_t                    *eng_lut_loaded_mask);

int litexnn_hw_run_spatial2d_layer(
    litexnn_context_t          *ctx,
    const litexnn_layer_desc_t *layer,
    const int8_t               *src_ptr,
    int8_t                     *out_ptr);

int litexnn_hw_run_pointwise_or_dma_layer(
    litexnn_context_t          *ctx,
    const litexnn_layer_desc_t *layer,
    const int8_t               *src1_ptr,
    int8_t                     *out_ptr);

int litexnn_hw_run_bmm_layer(
    litexnn_context_t          *ctx,
    const litexnn_layer_desc_t *layer,
    const int8_t               *src1_ptr,
    int8_t                     *out_ptr,
    uint32_t                   *hw_out_bytes_out,
    uint32_t                   *hw_out_stride_out);

int litexnn_hw_run_transpose_layer(
    litexnn_context_t          *ctx,
    const litexnn_layer_desc_t *layer,
    const int8_t               *src1_ptr,
    int8_t                     *out_ptr,
    uint32_t                   *hw_out_bytes_out,
    uint32_t                   *hw_out_stride_out);

int litexnn_hw_run_norm_or_softmax_layer(
    litexnn_context_t          *ctx,
    const litexnn_layer_desc_t *layer,
    const int8_t               *src1_ptr,
    int8_t                     *out_ptr,
    uint32_t                   *hw_out_bytes_out,
    uint32_t                   *hw_out_stride_out);

#endif /* LITEXNN_RUNTIME_INTERNAL_H_ */
