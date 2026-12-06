/*
 * This file is part of LiteXNN.
 *
 * Copyright (c) 2026 LiteXNN Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * LiteXNN IEEE CRC32, HW_CAPS & HWFeature verification, topological graph executor,
 * multi-tile scheduler, and boundary-only cache coherency state machine (Unit U6).
 */

#include <stdbool.h>
#include <stddef.h>

#include "litexnn_runtime.h"

/* Compact 16-entry nibble IEEE 802.3 CRC32 lookup table (64 bytes .rodata) */
static const uint32_t k_crc32_nibble_tbl[16] = {
    0x00000000u, 0x1DB71064u, 0x3B6E20C8u, 0x26D930ACu,
    0x76DC4190u, 0x6B6B51F4u, 0x4DB26158u, 0x5005713Cu,
    0xEDB88320u, 0xF00F9344u, 0xD6D6A3E8u, 0xCB61B38Cu,
    0x9B64C2B0u, 0x86D3D2D4u, 0xA00AE278u, 0xBDBDF21Cu
};

uint32_t litexnn_crc32(const void *data, size_t len)
{
    if (data == NULL || len == 0u) {
        return 0u;
    }
    const uint8_t *p = (const uint8_t *)data;
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
        crc = (crc >> 4) ^ k_crc32_nibble_tbl[(crc ^ p[i]) & 0x0Fu];
        crc = (crc >> 4) ^ k_crc32_nibble_tbl[(crc ^ (p[i] >> 4)) & 0x0Fu];
    }
    return ~crc;
}

static inline size_t align_up_size(size_t val, size_t align)
{
    return ((val + align - 1u) / align) * align;
}

static inline uint32_t align_up_u32(uint32_t val, uint32_t align)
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

static inline int8_t pack_clamp_byte(int16_t val, uint8_t dt_code)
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

static inline uint32_t layer_bmm_src2_cols(const litexnn_layer_desc_t *layer)
{
    return ((layer->flags & LITEXNN_LAYER_FLAG_TRANSPOSE_B) != 0u)
        ? (uint32_t)layer->in_c
        : (uint32_t)layer->out_c;
}

static inline uint32_t layer_bmm_src2_rows_per_batch(const litexnn_layer_desc_t *layer)
{
    return ((layer->flags & LITEXNN_LAYER_FLAG_TRANSPOSE_B) != 0u)
        ? (uint32_t)layer->out_c
        : (uint32_t)layer->in_c;
}

static inline void layer_bmm_dims(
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

static inline int layer_transpose_dims(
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

static inline uint32_t layer_norm_total_rows(const litexnn_layer_desc_t *layer)
{
    uint32_t base_m = (uint32_t)layer->out_h * (uint32_t)layer->out_w;
    uint32_t batch  = (rt_aux_u16(layer) > 1u && layer->m_padded != base_m)
        ? (uint32_t)rt_aux_u16(layer)
        : 1u;
    return base_m * batch;
}

static inline uint32_t layer_total_in_rows(const litexnn_layer_desc_t *layer)
{
    if (layer->op_type == (uint8_t)LITEXNN_OP_BATCHED_MATMUL) {
        uint32_t b = 1u, m = 0u;
        layer_bmm_dims(layer, &b, &m);
        return b * m;
    }
    if (layer->op_type == (uint8_t)LITEXNN_OP_TRANSPOSE_2D) {
        uint32_t b = 1u, ir = 0u, orows = 0u;
        if (layer_transpose_dims(layer, &b, &ir, &orows) == LITEXNN_OK) {
            return b * ir;
        }
    }
    if (layer->op_type == (uint8_t)LITEXNN_OP_LAYERNORM ||
        layer->op_type == (uint8_t)LITEXNN_OP_RMSNORM ||
        layer->op_type == (uint8_t)LITEXNN_OP_SOFTMAX) {
        return layer_norm_total_rows(layer);
    }
    return (uint32_t)layer->in_h * (uint32_t)layer->in_w;
}

static inline uint32_t layer_total_out_rows(const litexnn_layer_desc_t *layer)
{
    if (layer->op_type == (uint8_t)LITEXNN_OP_BATCHED_MATMUL) {
        uint32_t b = 1u, m = 0u;
        layer_bmm_dims(layer, &b, &m);
        return b * m;
    }
    if (layer->op_type == (uint8_t)LITEXNN_OP_TRANSPOSE_2D) {
        uint32_t b = 1u, ir = 0u, orows = 0u;
        if (layer_transpose_dims(layer, &b, &ir, &orows) == LITEXNN_OK) {
            return b * orows;
        }
    }
    if (layer->op_type == (uint8_t)LITEXNN_OP_LAYERNORM ||
        layer->op_type == (uint8_t)LITEXNN_OP_RMSNORM ||
        layer->op_type == (uint8_t)LITEXNN_OP_SOFTMAX) {
        return layer_norm_total_rows(layer);
    }
    return (uint32_t)layer->out_h * (uint32_t)layer->out_w;
}

static inline uint32_t layer_src1_stride(const litexnn_context_t *ctx, const litexnn_layer_desc_t *layer)
{
    if ((layer->flags & LITEXNN_LAYER_FLAG_STRIDED_IN) != 0u) {
        return align_up_u32(layer->in_c, ctx->hw_caps.tile_n);
    }
    return (uint32_t)layer->in_c;
}

static inline uint32_t layer_src2_stride(const litexnn_context_t *ctx, const litexnn_layer_desc_t *layer)
{
    uint32_t cols = (layer->op_type == (uint8_t)LITEXNN_OP_BATCHED_MATMUL)
        ? layer_bmm_src2_cols(layer)
        : (uint32_t)layer->in_c;
    if ((layer->reserved5 & LITEXNN_SUBFLAG_STRIDED_IN2) != 0u) {
        return align_up_u32(cols, ctx->hw_caps.tile_n);
    }
    return cols;
}

static inline uint32_t layer_dst_stride(const litexnn_context_t *ctx, const litexnn_layer_desc_t *layer)
{
    if ((layer->flags & LITEXNN_LAYER_FLAG_STRIDED_OUT) != 0u) {
        return align_up_u32(layer->out_c, ctx->hw_caps.tile_n);
    }
    return (uint32_t)layer->out_c;
}

static inline uint32_t u32_log2_pow2(uint32_t v)
{
    uint32_t sh = 0u;
    while ((v >> 1) != 0u) {
        v >>= 1;
        sh += 1u;
    }
    return sh;
}

static inline size_t gemm_ntile_weight_bytes(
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
    size_t   hdr_b      = (size_t)align_up_u32(2u * tn, dma_bytes);
    return (num_grps * hdr_b) + (num_kt * ktile_b);
}

size_t litexnn_pkg_expected_bytes(const litexnn_pkg_header_t *hdr)
{
    if (hdr == NULL || hdr->num_layers > 65536u) {
        return 0u;
    }
    size_t layers_end = sizeof(litexnn_pkg_header_t) +
        ((size_t)hdr->num_layers * sizeof(litexnn_layer_desc_t));

    uint32_t max_u32_aligned = 0xFFFFFFFFu - LITEXNN_ALIGN_BYTES;
    if (hdr->weights_offset > max_u32_aligned ||
        hdr->weights_bytes > (max_u32_aligned - hdr->weights_offset)) {
        return 0u;
    }
    if (hdr->epilogue_offset > max_u32_aligned ||
        hdr->epilogue_bytes > (max_u32_aligned - hdr->epilogue_offset)) {
        return 0u;
    }

    size_t w_end   = (size_t)hdr->weights_offset  + (size_t)hdr->weights_bytes;
    size_t epi_end = (size_t)hdr->epilogue_offset + (size_t)hdr->epilogue_bytes;

    size_t max_end = layers_end;
    if (w_end > max_end) {
        max_end = w_end;
    }
    if (epi_end > max_end) {
        max_end = epi_end;
    }
    return align_up_size(max_end, LITEXNN_ALIGN_BYTES);
}

static int validate_layer_bounds(const litexnn_context_t *ctx, const litexnn_layer_desc_t *layer)
{
    if (layer->op_type == (uint8_t)LITEXNN_OP_NOP) {
        return LITEXNN_OK;
    }

    uint32_t arena_sz = ctx->hdr->arena_bytes;
    if (layer->op_type == (uint8_t)LITEXNN_OP_TRANSPOSE_2D) {
        uint32_t tb = 0u, tir = 0u, tor = 0u;
        int trc = layer_transpose_dims(layer, &tb, &tir, &tor);
        if (trc != LITEXNN_OK) {
            return trc;
        }
    }

    size_t   in_rows  = (size_t)layer_total_in_rows(layer);
    size_t   out_rows = (size_t)layer_total_out_rows(layer);
    size_t   s1_str   = (size_t)layer_src1_stride(ctx, layer);
    size_t   dst_str  = (size_t)layer_dst_stride(ctx, layer);

    size_t in_span  = (in_rows > 0u)  ? ((in_rows - 1u)  * s1_str  + (size_t)layer->in_c)  : 0u;
    size_t out_span = (out_rows > 0u) ? ((out_rows - 1u) * dst_str + (size_t)layer->out_c) : 0u;

    if ((size_t)layer->in_arena_off + in_span > (size_t)arena_sz) {
        return LITEXNN_ERR_BOUNDS;
    }
    if ((size_t)layer->out_arena_off + out_span > (size_t)arena_sz) {
        return LITEXNN_ERR_BOUNDS;
    }

    if (layer->op_type == (uint8_t)LITEXNN_OP_ELEMWISE_ADD ||
        layer->op_type == (uint8_t)LITEXNN_OP_ELEMWISE_MUL) {
        size_t s2_str   = (size_t)layer_src2_stride(ctx, layer);
        size_t in2_rows = ((layer->flags & LITEXNN_LAYER_FLAG_BROADCAST_IN2) != 0u) ? 1u : in_rows;
        size_t in2_span = (in2_rows > 0u) ? ((in2_rows - 1u) * s2_str + (size_t)layer->in_c) : 0u;
        if ((size_t)layer->in2_arena_off + in2_span > (size_t)arena_sz) {
            return LITEXNN_ERR_BOUNDS;
        }
    } else if (layer->op_type == (uint8_t)LITEXNN_OP_BATCHED_MATMUL) {
        uint32_t batch = 1u, m_per_b = 0u;
        layer_bmm_dims(layer, &batch, &m_per_b);
        if (layer->in_c == 0u || layer->out_c == 0u || m_per_b == 0u) {
            return LITEXNN_ERR_BOUNDS;
        }
        size_t s2_str    = (size_t)layer_src2_stride(ctx, layer);
        size_t b_cols    = (size_t)layer_bmm_src2_cols(layer);
        size_t b_rows_pb = (size_t)layer_bmm_src2_rows_per_batch(layer);
        size_t b_batches = ((layer->flags & LITEXNN_LAYER_FLAG_BROADCAST_IN2) != 0u) ? 1u : (size_t)batch;
        size_t in2_rows  = b_batches * b_rows_pb;
        size_t in2_span  = (in2_rows > 0u) ? ((in2_rows - 1u) * s2_str + b_cols) : 0u;
        if ((size_t)layer->in2_arena_off + in2_span > (size_t)arena_sz) {
            return LITEXNN_ERR_BOUNDS;
        }
    }

    if ((layer->flags & LITEXNN_LAYER_FLAG_HW_ACCEL) != 0u) {
        uint8_t  tm        = ctx->hw_caps.tile_m;
        uint8_t  tn        = ctx->hw_caps.tile_n;
        uint8_t  tk        = ctx->hw_caps.tile_k;
        uint32_t dma_bytes = (ctx->hw_caps.dma_bytes > 0u) ? (uint32_t)ctx->hw_caps.dma_bytes : 16u;

        if (layer->op_type == (uint8_t)LITEXNN_OP_GEMM ||
            layer->op_type == (uint8_t)LITEXNN_OP_CONV2D) {
            if (layer->m_padded == 0u || layer->n_padded == 0u || layer->k_padded == 0u ||
                (layer->m_padded % tm) != 0u ||
                (layer->n_padded % tn) != 0u ||
                (layer->k_padded % tk) != 0u) {
                return LITEXNN_ERR_BOUNDS;
            }

            uint8_t pre_dt = rt_pre_lut_dtype_code(layer);
            bool    w_is_4b = (layer->w_dtype == (uint8_t)LITEXNN_DTYPE_INT4 ||
                               layer->w_dtype == (uint8_t)LITEXNN_DTYPE_UINT4);
            bool    grp_q   = ((layer->flags & LITEXNN_LAYER_FLAG_GROUP_QUANT) != 0u);
            if (w_is_4b || grp_q) {
                if ((ctx->hw_caps.feature_mask & LITEXNN_FEAT_LOWBIT) == 0u || (tk % 2u) != 0u) {
                    return LITEXNN_ERR_HW_CAPS_MISMATCH;
                }
            }
            if (grp_q) {
                if (!w_is_4b || layer->reserved1 < 4u || layer->reserved1 > 7u) {
                    return LITEXNN_ERR_BOUNDS;
                }
                uint32_t gsz = 1u << layer->reserved1;
                if (gsz < tk || (gsz % tk) != 0u || (gsz / tk) > 16u) {
                    return LITEXNN_ERR_BOUNDS;
                }
            }
            if ((ctx->hw_caps.dtype_mask & (1u << layer->in_dtype)) == 0u ||
                (ctx->hw_caps.dtype_mask & (1u << layer->w_dtype))  == 0u ||
                (ctx->hw_caps.dtype_mask & (1u << pre_dt))          == 0u) {
                return LITEXNN_ERR_HW_CAPS_MISMATCH;
            }
            if ((ctx->hw_caps.feature_mask & LITEXNN_FEAT_POINTWISE) == 0u) {
                if (layer->in_dtype != (uint8_t)LITEXNN_DTYPE_INT8 ||
                    pre_dt          != (uint8_t)LITEXNN_DTYPE_INT8 ||
                    (layer->flags & LITEXNN_LAYER_FLAG_FUSED_LUT) != 0u ||
                    (!w_is_4b && (layer->flags & LITEXNN_LAYER_FLAG_ASYM_WEIGHT_ZP) != 0u)) {
                    return LITEXNN_ERR_HW_CAPS_MISMATCH;
                }
            }

            size_t hw_out_bytes = (size_t)layer->m_padded * (size_t)layer->n_padded;
            if ((size_t)layer->out_arena_off + hw_out_bytes > (size_t)arena_sz) {
                return LITEXNN_ERR_BOUNDS;
            }

            if ((layer->flags & LITEXNN_LAYER_FLAG_SPATIAL_IM2COL) != 0u) {
                if ((ctx->hw_caps.feature_mask & LITEXNN_FEAT_SPATIAL2D) == 0u ||
                    layer->op_type != (uint8_t)LITEXNN_OP_CONV2D ||
                    (layer->flags & LITEXNN_LAYER_FLAG_IM2COL_NEEDED) != 0u) {
                    return LITEXNN_ERR_HW_CAPS_MISMATCH;
                }
                if ((s1_str % dma_bytes) != 0u || s1_str < tk) {
                    return LITEXNN_ERR_BOUNDS;
                }
            } else if ((layer->flags & LITEXNN_LAYER_FLAG_IM2COL_NEEDED) != 0u) {
                size_t scratch_req = (size_t)layer->m_padded * (size_t)layer->k_padded;
                if ((size_t)layer->in2_arena_off + scratch_req > (size_t)arena_sz) {
                    return LITEXNN_ERR_BOUNDS;
                }
            } else {
                size_t m_eff = (out_rows > 0u && out_rows <= (size_t)layer->m_padded)
                    ? out_rows
                    : (size_t)layer->m_padded;
                size_t direct_in_req = (m_eff > 0u)
                    ? ((m_eff - 1u) * s1_str + (size_t)layer->k_padded)
                    : 0u;
                if ((size_t)layer->in_arena_off + direct_in_req > (size_t)arena_sz) {
                    return LITEXNN_ERR_BOUNDS;
                }
            }

            size_t w_req = (size_t)(layer->n_padded / tn) *
                           gemm_ntile_weight_bytes(ctx, layer, layer->k_padded);
            if ((size_t)layer->weight_pkg_off + w_req > (size_t)ctx->hdr->weights_bytes) {
                return LITEXNN_ERR_BOUNDS;
            }

            size_t epi_records_bytes = ((layer->flags & LITEXNN_LAYER_FLAG_PER_CHANNEL_REQ) != 0u)
                ? ((size_t)layer->n_padded * sizeof(litexnn_channel_epilogue_t))
                : sizeof(litexnn_channel_epilogue_t);
            size_t epi_req = epi_records_bytes;
            if ((layer->flags & LITEXNN_LAYER_FLAG_FUSED_LUT) != 0u) {
                epi_req = align_up_size(epi_records_bytes, LITEXNN_ALIGN_BYTES) + 256u;
            }
            if ((size_t)layer->epilogue_pkg_off + epi_req > (size_t)ctx->hdr->epilogue_bytes) {
                return LITEXNN_ERR_BOUNDS;
            }
        } else if (layer->op_type == (uint8_t)LITEXNN_OP_DEPTHWISE_CONV2D ||
                   layer->op_type == (uint8_t)LITEXNN_OP_MAXPOOL2D ||
                   layer->op_type == (uint8_t)LITEXNN_OP_AVGPOOL2D ||
                   layer->op_type == (uint8_t)LITEXNN_OP_GLOBAL_AVGPOOL2D) {
            if ((ctx->hw_caps.feature_mask & LITEXNN_FEAT_SPATIAL2D) == 0u) {
                return LITEXNN_ERR_HW_CAPS_MISMATCH;
            }
            if (layer->m_padded == 0u || layer->n_padded == 0u ||
                (layer->m_padded % tm) != 0u ||
                (layer->n_padded % tn) != 0u ||
                (s1_str % dma_bytes) != 0u ||
                s1_str < tn) {
                return LITEXNN_ERR_BOUNDS;
            }
            uint8_t pre_dt = rt_pre_lut_dtype_code(layer);
            if ((ctx->hw_caps.dtype_mask & (1u << layer->in_dtype)) == 0u ||
                (ctx->hw_caps.dtype_mask & (1u << pre_dt))          == 0u) {
                return LITEXNN_ERR_HW_CAPS_MISMATCH;
            }
            if (layer->op_type == (uint8_t)LITEXNN_OP_DEPTHWISE_CONV2D &&
                (ctx->hw_caps.dtype_mask & (1u << layer->w_dtype)) == 0u) {
                return LITEXNN_ERR_HW_CAPS_MISMATCH;
            }
            size_t hw_out_bytes = (size_t)layer->m_padded * (size_t)layer->n_padded;
            if ((size_t)layer->out_arena_off + hw_out_bytes > (size_t)arena_sz) {
                return LITEXNN_ERR_BOUNDS;
            }
            if (layer->op_type == (uint8_t)LITEXNN_OP_DEPTHWISE_CONV2D) {
                uint32_t kh = (uint32_t)((layer->kernel_packed >> 12) & 0x0Fu);
                uint32_t kw = (uint32_t)((layer->kernel_packed >> 8)  & 0x0Fu);
                size_t   w_req = (size_t)layer->n_padded * (size_t)kh * (size_t)kw;
                if ((size_t)layer->weight_pkg_off + w_req > (size_t)ctx->hdr->weights_bytes) {
                    return LITEXNN_ERR_BOUNDS;
                }
            }
            bool bypass_epi = (layer->op_type == (uint8_t)LITEXNN_OP_MAXPOOL2D &&
                               layer->reserved1 == 0u &&
                               !(layer->reserved0 == 1u && layer->reserved1 == 0u));
            size_t epi_records_bytes = bypass_epi
                ? 0u
                : (((layer->flags & LITEXNN_LAYER_FLAG_PER_CHANNEL_REQ) != 0u)
                   ? ((size_t)layer->n_padded * sizeof(litexnn_channel_epilogue_t))
                   : sizeof(litexnn_channel_epilogue_t));
            size_t epi_req = epi_records_bytes;
            if ((layer->flags & LITEXNN_LAYER_FLAG_FUSED_LUT) != 0u) {
                epi_req = align_up_size(epi_records_bytes, LITEXNN_ALIGN_BYTES) + 256u;
            }
            if (epi_req > 0u &&
                (size_t)layer->epilogue_pkg_off + epi_req > (size_t)ctx->hdr->epilogue_bytes) {
                return LITEXNN_ERR_BOUNDS;
            }
        } else if (layer->op_type == (uint8_t)LITEXNN_OP_ELEMWISE_ADD ||
                   layer->op_type == (uint8_t)LITEXNN_OP_ELEMWISE_MUL) {
            if ((ctx->hw_caps.feature_mask & LITEXNN_FEAT_POINTWISE) == 0u) {
                return LITEXNN_ERR_HW_CAPS_MISMATCH;
            }
            size_t epi_req = (layer->op_type == (uint8_t)LITEXNN_OP_ELEMWISE_ADD)
                ? (2u * sizeof(litexnn_channel_epilogue_t))
                : sizeof(litexnn_channel_epilogue_t);
            epi_req = align_up_size(epi_req, dma_bytes);
            if ((layer->flags & LITEXNN_LAYER_FLAG_FUSED_LUT) != 0u) {
                epi_req = 64u + 256u;
            }
            if ((size_t)layer->epilogue_pkg_off + epi_req > (size_t)ctx->hdr->epilogue_bytes) {
                return LITEXNN_ERR_BOUNDS;
            }
        } else if (layer->op_type == (uint8_t)LITEXNN_OP_LUT_ACT) {
            if ((ctx->hw_caps.feature_mask & LITEXNN_FEAT_POINTWISE) == 0u) {
                return LITEXNN_ERR_HW_CAPS_MISMATCH;
            }
            if ((size_t)layer->epilogue_pkg_off + 256u > (size_t)ctx->hdr->epilogue_bytes) {
                return LITEXNN_ERR_BOUNDS;
            }
        } else if (layer->op_type == (uint8_t)LITEXNN_OP_CONCAT ||
                   layer->op_type == (uint8_t)LITEXNN_OP_SLICE ||
                   layer->op_type == (uint8_t)LITEXNN_OP_PAD ||
                   layer->op_type == (uint8_t)LITEXNN_OP_RESIZE_NEAREST) {
            if ((ctx->hw_caps.feature_mask & LITEXNN_FEAT_POINTWISE) == 0u) {
                return LITEXNN_ERR_HW_CAPS_MISMATCH;
            }
            if (layer->op_type == (uint8_t)LITEXNN_OP_CONCAT &&
                (layer->flags & LITEXNN_LAYER_FLAG_FUSED_LUT) != 0u &&
                (size_t)layer->epilogue_pkg_off + 256u > (size_t)ctx->hdr->epilogue_bytes) {
                return LITEXNN_ERR_BOUNDS;
            }
            if (layer->op_type == (uint8_t)LITEXNN_OP_RESIZE_NEAREST) {
                uint32_t sh = (uint32_t)((layer->reserved1 >> 4) & 0x0Fu);
                uint32_t sw = (uint32_t)(layer->reserved1 & 0x0Fu);
                if (sh == 0u && layer->in_h > 0u) {
                    sh = (uint32_t)layer->out_h / (uint32_t)layer->in_h;
                }
                if (sw == 0u && layer->in_w > 0u) {
                    sw = (uint32_t)layer->out_w / (uint32_t)layer->in_w;
                }
                if (s1_str == 0u || s1_str != dst_str ||
                    s1_str > ((size_t)tm * (size_t)tk) ||
                    (s1_str % (size_t)dma_bytes) != 0u ||
                    sh == 0u || sh > 15u || sw == 0u || sw > 15u ||
                    ((size_t)layer->in_h * sh) != (size_t)layer->out_h ||
                    ((size_t)layer->in_w * sw) != (size_t)layer->out_w) {
                    return LITEXNN_ERR_BOUNDS;
                }
            }
        } else if (layer->op_type == (uint8_t)LITEXNN_OP_BATCHED_MATMUL) {
            if ((ctx->hw_caps.feature_mask & LITEXNN_FEAT_TRANSFORMER) == 0u) {
                return LITEXNN_ERR_HW_CAPS_MISMATCH;
            }
            if ((layer->flags & LITEXNN_LAYER_FLAG_FUSED_LUT) != 0u &&
                (ctx->hw_caps.feature_mask & LITEXNN_FEAT_POINTWISE) == 0u) {
                return LITEXNN_ERR_HW_CAPS_MISMATCH;
            }
            uint8_t b_dt   = rt_in2_dtype_code(layer);
            uint8_t pre_dt = rt_pre_lut_dtype_code(layer);
            if ((ctx->hw_caps.dtype_mask & (1u << layer->in_dtype)) == 0u ||
                (ctx->hw_caps.dtype_mask & (1u << b_dt))            == 0u ||
                (ctx->hw_caps.dtype_mask & (1u << pre_dt))          == 0u) {
                return LITEXNN_ERR_HW_CAPS_MISMATCH;
            }
            if ((ctx->hw_caps.feature_mask & LITEXNN_FEAT_POINTWISE) == 0u &&
                (layer->in_dtype != (uint8_t)LITEXNN_DTYPE_INT8 ||
                 b_dt            != (uint8_t)LITEXNN_DTYPE_INT8 ||
                 pre_dt          != (uint8_t)LITEXNN_DTYPE_INT8)) {
                return LITEXNN_ERR_HW_CAPS_MISMATCH;
            }
            if (layer->m_padded == 0u || layer->n_padded == 0u || layer->k_padded == 0u ||
                (layer->m_padded % tm) != 0u ||
                (layer->n_padded % tn) != 0u ||
                (layer->k_padded % tk) != 0u ||
                layer->n_padded < layer->out_c ||
                layer->k_padded < layer->in_c) {
                return LITEXNN_ERR_BOUNDS;
            }

            uint32_t batch = 1u, m_per_b = 0u;
            layer_bmm_dims(layer, &batch, &m_per_b);
            size_t tot_m  = (size_t)batch * (size_t)m_per_b;
            size_t s2_str = (size_t)layer_src2_stride(ctx, layer);
            bool   trans_b = ((layer->flags & LITEXNN_LAYER_FLAG_TRANSPOSE_B) != 0u);
            size_t b_min_s = trans_b ? (size_t)tk : (size_t)tn;

            if (tot_m > 1u && ((s1_str % (size_t)dma_bytes) != 0u || s1_str < (size_t)layer->k_padded)) {
                return LITEXNN_ERR_BOUNDS;
            }
            if ((s2_str % (size_t)dma_bytes) != 0u || s2_str < b_min_s) {
                return LITEXNN_ERR_BOUNDS;
            }

            size_t in1_hw_req = (tot_m > 0u) ? ((tot_m - 1u) * s1_str + (size_t)layer->k_padded) : 0u;
            if ((size_t)layer->in_arena_off + in1_hw_req > (size_t)arena_sz) {
                return LITEXNN_ERR_BOUNDS;
            }

            size_t b_batches  = ((layer->flags & LITEXNN_LAYER_FLAG_BROADCAST_IN2) != 0u) ? 1u : (size_t)batch;
            size_t b_tot_rows = b_batches * (size_t)layer_bmm_src2_rows_per_batch(layer);
            size_t b_row_tail = trans_b ? (size_t)layer->k_padded : (size_t)layer->n_padded;
            size_t in2_hw_req = (b_tot_rows > 0u) ? ((b_tot_rows - 1u) * s2_str + b_row_tail) : 0u;
            if ((size_t)layer->in2_arena_off + in2_hw_req > (size_t)arena_sz) {
                return LITEXNN_ERR_BOUNDS;
            }

            size_t out_hw_req = tot_m * (size_t)layer->n_padded;
            if ((size_t)layer->out_arena_off + out_hw_req > (size_t)arena_sz) {
                return LITEXNN_ERR_BOUNDS;
            }

            size_t epi_rec = ((layer->flags & LITEXNN_LAYER_FLAG_PER_CHANNEL_REQ) != 0u)
                ? ((size_t)layer->n_padded * sizeof(litexnn_channel_epilogue_t))
                : sizeof(litexnn_channel_epilogue_t);
            size_t epi_req = ((layer->flags & LITEXNN_LAYER_FLAG_FUSED_LUT) != 0u)
                ? (align_up_size(epi_rec, LITEXNN_ALIGN_BYTES) + 256u)
                : epi_rec;
            if ((size_t)layer->epilogue_pkg_off + epi_req > (size_t)ctx->hdr->epilogue_bytes) {
                return LITEXNN_ERR_BOUNDS;
            }
        } else if (layer->op_type == (uint8_t)LITEXNN_OP_TRANSPOSE_2D) {
            uint32_t batch = 1u, in_r = 0u, out_r = 0u;
            int trc = layer_transpose_dims(layer, &batch, &in_r, &out_r);
            if (trc != LITEXNN_OK) {
                return trc;
            }
            if ((layer->flags & LITEXNN_LAYER_FLAG_FUSED_LUT) != 0u) {
                return LITEXNN_ERR_HW_CAPS_MISMATCH;
            }
            if (layer->reserved0 == (uint8_t)LITEXNN_TRANSPOSE_SUBOP_MAT2D) {
                if ((ctx->hw_caps.feature_mask & LITEXNN_FEAT_TRANSFORMER) == 0u) {
                    return LITEXNN_ERR_HW_CAPS_MISMATCH;
                }
                uint8_t out_dt = rt_out_dtype_code(layer);
                if ((ctx->hw_caps.dtype_mask & (1u << layer->in_dtype)) == 0u ||
                    (ctx->hw_caps.dtype_mask & (1u << out_dt))          == 0u) {
                    return LITEXNN_ERR_HW_CAPS_MISMATCH;
                }
                if ((ctx->hw_caps.feature_mask & LITEXNN_FEAT_POINTWISE) == 0u &&
                    (layer->in_dtype != (uint8_t)LITEXNN_DTYPE_INT8 ||
                     out_dt          != (uint8_t)LITEXNN_DTYPE_INT8)) {
                    return LITEXNN_ERR_HW_CAPS_MISMATCH;
                }
                if ((tm % dma_bytes) != 0u || (tn % dma_bytes) != 0u ||
                    (s1_str % (size_t)dma_bytes) != 0u ||
                    s1_str < (size_t)align_up_u32(layer->in_c, tn)) {
                    return LITEXNN_ERR_BOUNDS;
                }
                uint32_t hw_out_str = ((layer->flags & LITEXNN_LAYER_FLAG_STRIDED_OUT) != 0u &&
                                       dst_str >= (size_t)align_up_u32(layer->out_c, tm) &&
                                       (dst_str % (size_t)dma_bytes) == 0u)
                    ? (uint32_t)dst_str
                    : align_up_u32(layer->out_c, tm);
                size_t in_hw_req  = (((size_t)batch * in_r) - 1u) * s1_str +
                                    (size_t)align_up_u32(layer->in_c, tn);
                size_t out_hw_req = (size_t)batch * (size_t)out_r * (size_t)hw_out_str;
                if ((size_t)layer->in_arena_off + in_hw_req > (size_t)arena_sz ||
                    (size_t)layer->out_arena_off + out_hw_req > (size_t)arena_sz) {
                    return LITEXNN_ERR_BOUNDS;
                }
            } else {
                if ((ctx->hw_caps.feature_mask & LITEXNN_FEAT_POINTWISE) == 0u) {
                    return LITEXNN_ERR_HW_CAPS_MISMATCH;
                }
                size_t row_b = (size_t)align_up_u32(layer->in_c, dma_bytes);
                if ((s1_str % (size_t)dma_bytes) != 0u || s1_str < row_b ||
                    (dst_str % (size_t)dma_bytes) != 0u || dst_str < row_b) {
                    return LITEXNN_ERR_BOUNDS;
                }
                size_t in_hw_req  = (((size_t)batch * in_r) - 1u)  * s1_str  + row_b;
                size_t out_hw_req = (((size_t)batch * out_r) - 1u) * dst_str + row_b;
                if ((size_t)layer->in_arena_off + in_hw_req > (size_t)arena_sz ||
                    (size_t)layer->out_arena_off + out_hw_req > (size_t)arena_sz) {
                    return LITEXNN_ERR_BOUNDS;
                }
            }
        } else if (layer->op_type == (uint8_t)LITEXNN_OP_LAYERNORM ||
                   layer->op_type == (uint8_t)LITEXNN_OP_RMSNORM ||
                   layer->op_type == (uint8_t)LITEXNN_OP_SOFTMAX) {
            if ((ctx->hw_caps.feature_mask & LITEXNN_FEAT_TRANSFORMER) == 0u ||
                (layer->flags & LITEXNN_LAYER_FLAG_FUSED_LUT) != 0u) {
                return LITEXNN_ERR_HW_CAPS_MISMATCH;
            }
            uint8_t out_dt = rt_out_dtype_code(layer);
            if ((ctx->hw_caps.dtype_mask & (1u << layer->in_dtype)) == 0u ||
                (ctx->hw_caps.dtype_mask & (1u << out_dt))          == 0u) {
                return LITEXNN_ERR_HW_CAPS_MISMATCH;
            }
            if ((ctx->hw_caps.feature_mask & LITEXNN_FEAT_POINTWISE) == 0u &&
                (layer->in_dtype != (uint8_t)LITEXNN_DTYPE_INT8 ||
                 out_dt          != (uint8_t)LITEXNN_DTYPE_INT8)) {
                return LITEXNN_ERR_HW_CAPS_MISMATCH;
            }
            uint32_t row_bytes = align_up_u32(layer->in_c, dma_bytes);
            if (layer->in_c == 0u || layer->in_c != layer->out_c ||
                out_rows == 0u || row_bytes > 2048u) {
                return LITEXNN_ERR_BOUNDS;
            }
            size_t hw_out_str = ((layer->flags & LITEXNN_LAYER_FLAG_STRIDED_OUT) == 0u &&
                                 layer->n_padded >= row_bytes &&
                                 (layer->n_padded % dma_bytes) == 0u)
                ? (size_t)layer->n_padded
                : ((out_rows > 1u) ? dst_str : (size_t)row_bytes);
            if (out_rows > 1u &&
                ((s1_str % (size_t)dma_bytes) != 0u || s1_str < (size_t)row_bytes ||
                 (hw_out_str % (size_t)dma_bytes) != 0u || hw_out_str < (size_t)row_bytes)) {
                return LITEXNN_ERR_BOUNDS;
            }
            size_t in_hw_req  = (out_rows - 1u) * s1_str     + (size_t)row_bytes;
            size_t out_hw_req = (out_rows - 1u) * hw_out_str + (size_t)row_bytes;
            if ((size_t)layer->in_arena_off + in_hw_req > (size_t)arena_sz ||
                (size_t)layer->out_arena_off + out_hw_req > (size_t)arena_sz) {
                return LITEXNN_ERR_BOUNDS;
            }
            size_t n_recs = (layer->op_type == (uint8_t)LITEXNN_OP_SOFTMAX)
                ? 1u
                : (1u + (((layer->flags & LITEXNN_LAYER_FLAG_PER_CHANNEL_REQ) != 0u)
                         ? (size_t)layer->in_c
                         : 1u));
            size_t epi_req = n_recs * sizeof(litexnn_channel_epilogue_t);
            if ((size_t)layer->epilogue_pkg_off + epi_req > (size_t)ctx->hdr->epilogue_bytes) {
                return LITEXNN_ERR_BOUNDS;
            }
        } else {
            return LITEXNN_ERR_UNSUPPORTED_OP;
        }
    } else {
        if (layer->op_type == (uint8_t)LITEXNN_OP_ELEMWISE_ADD) {
            size_t epi_req = ((layer->flags & LITEXNN_LAYER_FLAG_FUSED_LUT) != 0u)
                ? (64u + 256u)
                : (2u * sizeof(litexnn_channel_epilogue_t));
            if ((size_t)layer->epilogue_pkg_off + epi_req > (size_t)ctx->hdr->epilogue_bytes) {
                return LITEXNN_ERR_BOUNDS;
            }
        } else if (layer->op_type == (uint8_t)LITEXNN_OP_ELEMWISE_MUL) {
            size_t epi_req = ((layer->flags & LITEXNN_LAYER_FLAG_FUSED_LUT) != 0u)
                ? (64u + 256u)
                : sizeof(litexnn_channel_epilogue_t);
            if ((size_t)layer->epilogue_pkg_off + epi_req > (size_t)ctx->hdr->epilogue_bytes) {
                return LITEXNN_ERR_BOUNDS;
            }
        } else if (layer->op_type == (uint8_t)LITEXNN_OP_LUT_ACT) {
            if ((size_t)layer->epilogue_pkg_off + 256u > (size_t)ctx->hdr->epilogue_bytes) {
                return LITEXNN_ERR_BOUNDS;
            }
        } else if (layer->op_type == (uint8_t)LITEXNN_OP_CONCAT &&
                   (layer->flags & LITEXNN_LAYER_FLAG_FUSED_LUT) != 0u) {
            if ((size_t)layer->epilogue_pkg_off + 256u > (size_t)ctx->hdr->epilogue_bytes) {
                return LITEXNN_ERR_BOUNDS;
            }
        } else if (layer->op_type == (uint8_t)LITEXNN_OP_SOFTMAX) {
            size_t epi_rec = sizeof(litexnn_channel_epilogue_t);
            size_t epi_req = ((layer->flags & LITEXNN_LAYER_FLAG_FUSED_LUT) != 0u)
                ? (align_up_size(epi_rec, LITEXNN_ALIGN_BYTES) + 256u)
                : epi_rec;
            if ((size_t)layer->epilogue_pkg_off + epi_req > (size_t)ctx->hdr->epilogue_bytes) {
                return LITEXNN_ERR_BOUNDS;
            }
        } else if (layer->op_type == (uint8_t)LITEXNN_OP_LAYERNORM ||
                   layer->op_type == (uint8_t)LITEXNN_OP_RMSNORM) {
            size_t n_recs  = 1u + (((layer->flags & LITEXNN_LAYER_FLAG_PER_CHANNEL_REQ) != 0u)
                                   ? (size_t)layer->in_c
                                   : 1u);
            size_t epi_rec = n_recs * sizeof(litexnn_channel_epilogue_t);
            size_t epi_req = ((layer->flags & LITEXNN_LAYER_FLAG_FUSED_LUT) != 0u)
                ? (align_up_size(epi_rec, LITEXNN_ALIGN_BYTES) + 256u)
                : epi_rec;
            if ((size_t)layer->epilogue_pkg_off + epi_req > (size_t)ctx->hdr->epilogue_bytes) {
                return LITEXNN_ERR_BOUNDS;
            }
        } else if (layer->op_type == (uint8_t)LITEXNN_OP_GEMM ||
                   layer->op_type == (uint8_t)LITEXNN_OP_CONV2D) {
            uint32_t tn = (ctx->hw_caps.tile_n > 0u) ? (uint32_t)ctx->hw_caps.tile_n : 16u;
            uint32_t tk = (ctx->hw_caps.tile_k > 0u) ? (uint32_t)ctx->hw_caps.tile_k : 16u;
            if ((layer->flags & LITEXNN_LAYER_FLAG_GROUP_QUANT) != 0u) {
                if ((layer->w_dtype != (uint8_t)LITEXNN_DTYPE_INT4 &&
                     layer->w_dtype != (uint8_t)LITEXNN_DTYPE_UINT4) ||
                    layer->reserved1 < 4u || layer->reserved1 > 7u) {
                    return LITEXNN_ERR_BOUNDS;
                }
                uint32_t gsz = 1u << layer->reserved1;
                if (gsz < tk || (gsz % tk) != 0u) {
                    return LITEXNN_ERR_BOUNDS;
                }
            }
            uint32_t groups = (layer->op_type == (uint8_t)LITEXNN_OP_CONV2D && rt_aux_u16(layer) > 1u)
                ? (uint32_t)rt_aux_u16(layer)
                : 1u;
            if (layer->in_c == 0u || layer->out_c == 0u ||
                (layer->in_c % groups) != 0u || (layer->out_c % groups) != 0u) {
                return LITEXNN_ERR_BOUNDS;
            }
            uint32_t n_pad = (layer->n_padded >= layer->out_c)
                ? (uint32_t)layer->n_padded
                : (groups * align_up_u32((uint32_t)layer->out_c / groups, tn));
            uint32_t k_pad = (uint32_t)layer->k_padded;
            if (k_pad == 0u) {
                if (layer->op_type == (uint8_t)LITEXNN_OP_CONV2D) {
                    uint32_t kh = (uint32_t)((layer->kernel_packed >> 12) & 0x0Fu);
                    uint32_t kw = (uint32_t)((layer->kernel_packed >> 8)  & 0x0Fu);
                    k_pad = align_up_u32(kh * kw * ((uint32_t)layer->in_c / groups), tk);
                } else {
                    k_pad = align_up_u32(layer->in_c, tk);
                }
            }
            size_t w_req = (size_t)(n_pad / tn) * gemm_ntile_weight_bytes(ctx, layer, k_pad);
            if ((size_t)layer->weight_pkg_off + w_req > (size_t)ctx->hdr->weights_bytes) {
                return LITEXNN_ERR_BOUNDS;
            }
            size_t epi_rec = ((layer->flags & LITEXNN_LAYER_FLAG_PER_CHANNEL_REQ) != 0u)
                ? ((size_t)layer->out_c * sizeof(litexnn_channel_epilogue_t))
                : sizeof(litexnn_channel_epilogue_t);
            size_t epi_req = ((layer->flags & LITEXNN_LAYER_FLAG_FUSED_LUT) != 0u)
                ? (align_up_size(epi_rec, LITEXNN_ALIGN_BYTES) + 256u)
                : epi_rec;
            if ((size_t)layer->epilogue_pkg_off + epi_req > (size_t)ctx->hdr->epilogue_bytes) {
                return LITEXNN_ERR_BOUNDS;
            }
        } else if (layer->op_type == (uint8_t)LITEXNN_OP_BATCHED_MATMUL ||
                   layer->op_type == (uint8_t)LITEXNN_OP_DEPTHWISE_CONV2D ||
                   layer->op_type == (uint8_t)LITEXNN_OP_CONV_TRANSPOSE2D) {
            if (layer->op_type == (uint8_t)LITEXNN_OP_CONV_TRANSPOSE2D &&
                (layer->reserved5 & LITEXNN_SUBFLAG_DECONV_INTERLEAVE) != 0u) {
                return LITEXNN_OK;
            }
            size_t epi_rec = ((layer->flags & LITEXNN_LAYER_FLAG_PER_CHANNEL_REQ) != 0u)
                ? ((size_t)layer->out_c * sizeof(litexnn_channel_epilogue_t))
                : sizeof(litexnn_channel_epilogue_t);
            size_t epi_req = ((layer->flags & LITEXNN_LAYER_FLAG_FUSED_LUT) != 0u)
                ? (align_up_size(epi_rec, LITEXNN_ALIGN_BYTES) + 256u)
                : epi_rec;
            if ((size_t)layer->epilogue_pkg_off + epi_req > (size_t)ctx->hdr->epilogue_bytes) {
                return LITEXNN_ERR_BOUNDS;
            }
        }
    }
    return LITEXNN_OK;
}

int litexnn_init(
    litexnn_context_t *ctx,
    const void        *pkg_addr,
    size_t             pkg_max_bytes,
    void              *arena_addr,
    size_t             arena_capacity)
{
    if (ctx == NULL || pkg_addr == NULL || arena_addr == NULL) {
        return LITEXNN_ERR_NULL_PTR;
    }

    if ((((uintptr_t)pkg_addr   & (LITEXNN_ALIGN_BYTES - 1u)) != 0u) ||
        (((uintptr_t)arena_addr & (LITEXNN_ALIGN_BYTES - 1u)) != 0u)) {
        return LITEXNN_ERR_ALIGNMENT;
    }

    if (pkg_max_bytes != 0u && pkg_max_bytes < sizeof(litexnn_pkg_header_t)) {
        return LITEXNN_ERR_PKG_TRUNCATED;
    }

    litexnn_memset(ctx, 0, sizeof(*ctx));
    const litexnn_pkg_header_t *hdr = (const litexnn_pkg_header_t *)pkg_addr;

    if (hdr->magic != LITEXNN_PKG_MAGIC) {
        return LITEXNN_ERR_BAD_MAGIC;
    }
    if (hdr->abi_version != LITEXNN_ABI_VERSION) {
        return LITEXNN_ERR_BAD_ABI;
    }

    size_t total_pkg_bytes = litexnn_pkg_expected_bytes(hdr);
    if (total_pkg_bytes < sizeof(litexnn_pkg_header_t)) {
        return LITEXNN_ERR_PKG_TRUNCATED;
    }
    if (pkg_max_bytes != 0u && total_pkg_bytes > pkg_max_bytes) {
        return LITEXNN_ERR_PKG_TRUNCATED;
    }

    const uint8_t *pkg_u8 = (const uint8_t *)pkg_addr;
    uint32_t calc_crc = litexnn_crc32(
        pkg_u8 + sizeof(litexnn_pkg_header_t),
        total_pkg_bytes - sizeof(litexnn_pkg_header_t)
    );
    if (calc_crc != hdr->payload_crc32) {
        return LITEXNN_ERR_CRC_MISMATCH;
    }

    if (arena_capacity < (size_t)hdr->arena_bytes) {
        return LITEXNN_ERR_ARENA_TOO_SMALL;
    }
    if ((size_t)hdr->input_offset + (size_t)hdr->input_bytes > (size_t)hdr->arena_bytes ||
        (size_t)hdr->output_offset + (size_t)hdr->output_bytes > (size_t)hdr->arena_bytes) {
        return LITEXNN_ERR_BOUNDS;
    }

    int rc = litexnn_hal_read_caps(&ctx->hw_caps);
    if (rc != LITEXNN_OK) {
        return rc;
    }

    if (ctx->hw_caps.abi_version != (uint8_t)LITEXNN_ABI_VERSION ||
        hdr->tile_m <= 0 || (uint8_t)hdr->tile_m != ctx->hw_caps.tile_m ||
        hdr->tile_n <= 0 || (uint8_t)hdr->tile_n != ctx->hw_caps.tile_n ||
        hdr->tile_k <= 0 || (uint8_t)hdr->tile_k != ctx->hw_caps.tile_k) {
        return LITEXNN_ERR_HW_CAPS_MISMATCH;
    }

    if (hdr->reserved_u8 > 0 && (uint8_t)hdr->reserved_u8 != ctx->hw_caps.simd_k) {
        return LITEXNN_ERR_HW_CAPS_MISMATCH;
    }

    /* Enforce required HWFeature bitmask stored in `hdr->flags[15:0]` */
    uint32_t req_features = hdr->flags & 0xFFFFu;
    if ((req_features & ~ctx->hw_caps.feature_mask) != 0u) {
        return LITEXNN_ERR_HW_CAPS_MISMATCH;
    }

    if (hdr->input_dtype != (uint8_t)LITEXNN_DTYPE_INT8 &&
        hdr->input_dtype != (uint8_t)LITEXNN_DTYPE_UINT8) {
        return LITEXNN_ERR_UNSUPPORTED_DTYPE;
    }
    if (hdr->output_dtype != (uint8_t)LITEXNN_DTYPE_INT8 &&
        hdr->output_dtype != (uint8_t)LITEXNN_DTYPE_UINT8) {
        return LITEXNN_ERR_UNSUPPORTED_DTYPE;
    }
    if ((ctx->hw_caps.dtype_mask & (1u << hdr->input_dtype)) == 0u) {
        return LITEXNN_ERR_HW_CAPS_MISMATCH;
    }

    ctx->hdr                = hdr;
    ctx->layers             = (const litexnn_layer_desc_t *)(pkg_u8 + sizeof(litexnn_pkg_header_t));
    ctx->weights_blob       = (const int8_t *)(pkg_u8 + hdr->weights_offset);
    ctx->epilogue_blob      = pkg_u8 + hdr->epilogue_offset;
    ctx->arena              = (uint8_t *)arena_addr;
    ctx->arena_capacity     = (uint32_t)arena_capacity;
    ctx->pkg_total_bytes    = (uint32_t)total_pkg_bytes;
    ctx->max_k_chunk        = LITEXNN_DEFAULT_MAX_K_CHUNK;
    ctx->arena_dirty_cpu_lo = 0u;
    ctx->arena_dirty_cpu_hi = 0u;

    for (uint32_t i = 0; i < hdr->num_layers; ++i) {
        rc = validate_layer_bounds(ctx, &ctx->layers[i]);
        if (rc != LITEXNN_OK) {
            return rc;
        }
    }

    litexnn_hal_sync_for_device(pkg_addr, (uint32_t)total_pkg_bytes);
    if (hdr->arena_bytes > 0u) {
        litexnn_hal_sync_for_device(arena_addr, hdr->arena_bytes);
    }
    return LITEXNN_OK;
}

void litexnn_set_max_k_chunk(litexnn_context_t *ctx, uint32_t max_k_chunk)
{
    if (ctx == NULL) {
        return;
    }
    ctx->max_k_chunk = (max_k_chunk == 0u) ? LITEXNN_DEFAULT_MAX_K_CHUNK : max_k_chunk;
}

void litexnn_set_layer_prof_buffer(
    litexnn_context_t    *ctx,
    litexnn_layer_prof_t *prof_buf,
    uint32_t              prof_capacity)
{
    if (ctx == NULL) {
        return;
    }
    ctx->layer_prof     = prof_buf;
    ctx->layer_prof_cap = (prof_buf != NULL) ? prof_capacity : 0u;
}

static inline void mark_interval(uint32_t *lo, uint32_t *hi, uint32_t off, uint32_t len)
{
    if (len == 0u) {
        return;
    }
    uint32_t end = off + len;
    if (*lo >= *hi) {
        *lo = off;
        *hi = end;
    } else {
        if (off < *lo) {
            *lo = off;
        }
        if (end > *hi) {
            *hi = end;
        }
    }
}

static inline void sync_arena_cpu_to_device(
    litexnn_context_t    *ctx,
    litexnn_layer_prof_t *lprof)
{
    if (ctx->arena_dirty_cpu_lo < ctx->arena_dirty_cpu_hi) {
        uint32_t lo = ctx->arena_dirty_cpu_lo;
        uint32_t hi = ctx->arena_dirty_cpu_hi;
        uint32_t t_s = litexnn_hal_read_cycles32();
        litexnn_hal_sync_for_device(ctx->arena + lo, hi - lo);
        uint32_t dt_s = litexnn_hal_read_cycles32() - t_s;
        ctx->last_stats.cache_sync_cycles += dt_s;
        ctx->last_stats.cache_sync_count  += 1u;
        if (lprof != NULL) {
            lprof->cache_sync_cycles += dt_s;
        }
        ctx->arena_dirty_cpu_lo = 0u;
        ctx->arena_dirty_cpu_hi = 0u;
    }
}

static inline void sync_arena_hw_to_cpu(
    litexnn_context_t    *ctx,
    uint32_t             *hw_lo,
    uint32_t             *hw_hi,
    litexnn_layer_prof_t *lprof)
{
    if (*hw_lo < *hw_hi) {
        uint32_t lo = *hw_lo;
        uint32_t hi = *hw_hi;
        uint32_t t_s = litexnn_hal_read_cycles32();
        litexnn_hal_sync_for_cpu(ctx->arena + lo, hi - lo);
        uint32_t dt_s = litexnn_hal_read_cycles32() - t_s;
        ctx->last_stats.cache_sync_cycles += dt_s;
        ctx->last_stats.cache_sync_count  += 1u;
        if (lprof != NULL) {
            lprof->cache_sync_cycles += dt_s;
        }
        *hw_lo = 0u;
        *hw_hi = 0u;
    }
}

static inline int run_single_hal_op(
    litexnn_context_t         *ctx,
    uint8_t                    engine_id,
    const litexnn_tile_desc_t *tdesc)
{
    uint32_t cyc    = 0u;
    uint32_t stalls = 0u;
    int rc = litexnn_hal_run_tile(engine_id, tdesc, &cyc, &stalls);
    if (rc != LITEXNN_OK) {
        return rc;
    }
    ctx->last_stats.hw_cycles       += cyc;
    ctx->last_stats.hw_stall_cycles += stalls;
    ctx->last_stats.tile_dispatches += 1u;
    return LITEXNN_OK;
}

static inline uint32_t build_spatial_window_cfg(
    const litexnn_layer_desc_t *layer,
    uint8_t                     aux_bits)
{
    uint32_t kh = (uint32_t)((layer->kernel_packed >> 12) & 0x0Fu);
    uint32_t kw = (uint32_t)((layer->kernel_packed >> 8)  & 0x0Fu);
    uint32_t sh = (uint32_t)((layer->kernel_packed >> 4)  & 0x0Fu);
    uint32_t sw = (uint32_t)(layer->kernel_packed         & 0x0Fu);
    uint32_t dh = (uint32_t)((layer->reserved0 >> 4)      & 0x0Fu);
    uint32_t dw = (uint32_t)(layer->reserved0             & 0x0Fu);
    if (sh == 0u) {
        sh = 1u;
    }
    if (sw == 0u) {
        sw = 1u;
    }
    if (dh == 0u) {
        dh = 1u;
    }
    if (dw == 0u) {
        dw = 1u;
    }
    return ((kh & 0x0Fu) << 28) |
           ((kw & 0x0Fu) << 24) |
           ((sh & 0x0Fu) << 20) |
           ((sw & 0x0Fu) << 16) |
           ((dh & 0x0Fu) << 12) |
           ((dw & 0x0Fu) << 8)  |
           ((uint32_t)aux_bits);
}

static inline uint32_t build_spatial_pad_zp_cfg(const litexnn_layer_desc_t *layer)
{
    uint32_t pad_t = (layer->pads_packed >> 24) & 0xFFu;
    uint32_t pad_l = (layer->pads_packed >> 16) & 0xFFu;
    return (pad_t << 24) | (pad_l << 16) | ((uint32_t)(uint8_t)layer->in_zp);
}

static int dispatch_single_gemm_tile(
    litexnn_context_t          *ctx,
    const litexnn_layer_desc_t *layer,
    const int8_t               *act_base_ptr,
    uint32_t                    act_row_stride,
    const int8_t               *w_group_ptr,
    const uint8_t              *epi_group_ptr,
    const uint8_t              *lut_ptr,
    int8_t                     *out_group_ptr,
    uint32_t                    out_row_stride,
    uint32_t                    m_tiles,
    uint32_t                    n_tiles,
    uint32_t                    mt,
    uint32_t                    nt,
    uint8_t                     m_valid,
    uint32_t                    k_step_max,
    uint8_t                    *eng_lut_loaded_mask)
{
    uint32_t tm        = ctx->hw_caps.tile_m;
    uint32_t tn        = ctx->hw_caps.tile_n;
    uint32_t tk        = ctx->hw_caps.tile_k;
    uint32_t k_padded  = layer->k_padded;
    uint8_t  per_ch    = ((layer->flags & LITEXNN_LAYER_FLAG_PER_CHANNEL_REQ) != 0u) ? 1u : 0u;
    uint8_t  fused_l   = ((layer->flags & LITEXNN_LAYER_FLAG_FUSED_LUT) != 0u) ? 1u : 0u;
    uint8_t  asym_wzp  = ((layer->flags & LITEXNN_LAYER_FLAG_ASYM_WEIGHT_ZP) != 0u) ? 1u : 0u;
    uint8_t  grp_quant = ((layer->flags & LITEXNN_LAYER_FLAG_GROUP_QUANT) != 0u) ? 1u : 0u;
    uint8_t  sp_im2col = ((layer->flags & LITEXNN_LAYER_FLAG_SPATIAL_IM2COL) != 0u) ? 1u : 0u;
    uint8_t  pre_dt    = rt_pre_lut_dtype_code(layer);
    uint8_t  num_eng   = (ctx->hw_caps.num_engines == 0u) ? 1u : ctx->hw_caps.num_engines;
    uint32_t grp_win_b = 0u;
    if (grp_quant != 0u) {
        uint32_t grp_sz    = 1u << layer->reserved1;
        uint32_t grp_kt_sh = u32_log2_pow2(grp_sz / tk);
        grp_win_b = LITEXNN_WINDOW_GRP_KT_SHIFT(grp_kt_sh);
    }

    size_t nt_w_bytes = gemm_ntile_weight_bytes(ctx, layer, k_padded);

    uint8_t engine_id = (uint8_t)(((m_tiles >= n_tiles) ? mt : nt) % num_eng);

    const uint8_t *epi_ptr = epi_group_ptr +
        ((per_ch != 0u) ? ((size_t)nt * tn * sizeof(litexnn_channel_epilogue_t)) : 0u);
    int8_t *out_ptr = out_group_ptr +
        ((size_t)(mt * tm) * out_row_stride) + (size_t)(nt * tn);

    if (sp_im2col != 0u) {
        uint32_t kh      = (uint32_t)((layer->kernel_packed >> 12) & 0x0Fu);
        uint32_t kw      = (uint32_t)((layer->kernel_packed >> 8)  & 0x0Fu);
        uint32_t taps    = kh * kw;
        uint32_t c_blks  = (taps > 0u && tk > 0u) ? ((k_padded / taps) / tk) : 0u;
        uint32_t m0      = mt * tm;
        uint32_t out_w   = (layer->out_w > 0u) ? (uint32_t)layer->out_w : 1u;
        uint32_t oh0     = m0 / out_w;
        uint32_t ow0     = m0 % out_w;

        litexnn_tile_desc_t tdesc;
        litexnn_memset(&tdesc, 0, sizeof(tdesc));
        tdesc.in_base        = act_base_ptr;
        tdesc.weight_base    = w_group_ptr + ((size_t)nt * nt_w_bytes);
        tdesc.epi_base       = epi_ptr;
        tdesc.out_base       = out_ptr;
        tdesc.lut_base       = lut_ptr;
        tdesc.in_row_stride  = act_row_stride;
        tdesc.out_row_stride = out_row_stride;
        tdesc.k_len          = k_padded;
        tdesc.spatial_cfg    = (((uint32_t)layer->in_h) << 16) | ((uint32_t)layer->in_w);
        tdesc.window_cfg     = build_spatial_window_cfg(layer, (uint8_t)grp_win_b);
        tdesc.pad_zp_cfg     = build_spatial_pad_zp_cfg(layer);
        tdesc.tile_coord     = (out_w << 16) | (oh0 & 0xFFFFu);
        tdesc.in2_raw_u32    = ((ow0 & 0xFFFFu) << 16) | (c_blks & 0xFFFFu);
        tdesc.op_mode        = (uint8_t)LITEXNN_HW_OP_GEMM;
        tdesc.accum_init     = 1u;
        tdesc.accum_out      = 1u;
        tdesc.per_channel    = per_ch;
        tdesc.in_dtype       = layer->in_dtype;
        tdesc.w_dtype        = layer->w_dtype;
        tdesc.out_dtype      = pre_dt;
        tdesc.fused_lut      = fused_l;
        tdesc.asym_w_zp      = asym_wzp;
        tdesc.modifier_flag  = grp_quant;
        tdesc.spatial_im2col = 1u;
        tdesc.out_zp         = layer->out_zp;
        tdesc.clamp_min      = pack_clamp_byte(layer->clamp_min, pre_dt);
        tdesc.clamp_max      = pack_clamp_byte(layer->clamp_max, pre_dt);
        tdesc.m_valid        = m_valid;
        return run_single_hal_op(ctx, engine_id, &tdesc);
    }

    for (uint32_t k_off = 0u; k_off < k_padded; k_off += k_step_max) {
        uint32_t k_rem   = k_padded - k_off;
        uint32_t k_chunk = (k_rem > k_step_max) ? k_step_max : k_rem;
        uint8_t  is_out  = ((k_off + k_chunk) >= k_padded) ? 1u : 0u;
        size_t   k_w_off = gemm_ntile_weight_bytes(ctx, layer, k_off);

        litexnn_tile_desc_t tdesc;
        litexnn_memset(&tdesc, 0, sizeof(tdesc));
        tdesc.in_base        = act_base_ptr + ((size_t)(mt * tm) * act_row_stride) + (size_t)k_off;
        tdesc.weight_base    = w_group_ptr + ((size_t)nt * nt_w_bytes) + k_w_off;
        tdesc.epi_base       = epi_ptr;
        tdesc.out_base       = out_ptr;
        tdesc.lut_base       = lut_ptr;
        tdesc.in_row_stride  = act_row_stride;
        tdesc.out_row_stride = out_row_stride;
        tdesc.k_len          = k_chunk;
        tdesc.window_cfg     = grp_win_b;
        tdesc.op_mode        = (uint8_t)LITEXNN_HW_OP_GEMM;
        tdesc.accum_init     = (k_off == 0u) ? 1u : 0u;
        tdesc.accum_out      = is_out;
        tdesc.per_channel    = per_ch;
        tdesc.in_dtype       = layer->in_dtype;
        tdesc.w_dtype        = layer->w_dtype;
        tdesc.out_dtype      = pre_dt;
        tdesc.fused_lut      = fused_l;
        tdesc.asym_w_zp      = asym_wzp;
        tdesc.modifier_flag  = grp_quant;
        tdesc.out_zp         = layer->out_zp;
        tdesc.clamp_min      = pack_clamp_byte(layer->clamp_min, pre_dt);
        tdesc.clamp_max      = pack_clamp_byte(layer->clamp_max, pre_dt);
        tdesc.m_valid        = m_valid;

        if (is_out != 0u && fused_l != 0u) {
            if ((*eng_lut_loaded_mask & (uint8_t)(1u << engine_id)) != 0u) {
                tdesc.window_cfg |= LITEXNN_WINDOW_REUSE_LUT;
            } else {
                *eng_lut_loaded_mask |= (uint8_t)(1u << engine_id);
            }
        }

        int rc = run_single_hal_op(ctx, engine_id, &tdesc);
        if (rc != LITEXNN_OK) {
            return rc;
        }
    }
    return LITEXNN_OK;
}

static int run_hw_gemm_group(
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
    uint8_t                    *eng_lut_loaded_mask)
{
    uint32_t tm        = ctx->hw_caps.tile_m;
    uint32_t tn        = ctx->hw_caps.tile_n;
    uint32_t tk        = ctx->hw_caps.tile_k;
    uint32_t m_logical = (uint32_t)layer->out_h * (uint32_t)layer->out_w;
    if (m_logical == 0u || m_logical > layer->m_padded) {
        m_logical = layer->m_padded;
    }
    uint32_t m_tiles = (m_logical + tm - 1u) / tm;
    uint32_t n_tiles = n_pad_group / tn;

    uint32_t k_unit = tk;
    if ((layer->flags & LITEXNN_LAYER_FLAG_GROUP_QUANT) != 0u) {
        uint32_t grp_sz = 1u << layer->reserved1;
        if (grp_sz > k_unit) {
            k_unit = grp_sz;
        }
    }
    uint32_t k_step_max = (ctx->max_k_chunk / k_unit) * k_unit;
    if (k_step_max < k_unit) {
        k_step_max = k_unit;
    }

    if (m_tiles >= n_tiles) {
        for (uint32_t nt = 0; nt < n_tiles; ++nt) {
            for (uint32_t mt = 0; mt < m_tiles; ++mt) {
                uint32_t rem_m = m_logical - (mt * tm);
                uint8_t  m_val = (rem_m < tm) ? (uint8_t)rem_m : (uint8_t)tm;
                int rc = dispatch_single_gemm_tile(
                    ctx, layer, act_base_ptr, act_row_stride,
                    w_group_ptr, epi_group_ptr, lut_ptr,
                    out_group_ptr, out_row_stride,
                    m_tiles, n_tiles, mt, nt, m_val, k_step_max, eng_lut_loaded_mask
                );
                if (rc != LITEXNN_OK) {
                    return rc;
                }
            }
        }
    } else {
        for (uint32_t mt = 0; mt < m_tiles; ++mt) {
            uint32_t rem_m = m_logical - (mt * tm);
            uint8_t  m_val = (rem_m < tm) ? (uint8_t)rem_m : (uint8_t)tm;
            for (uint32_t nt = 0; nt < n_tiles; ++nt) {
                int rc = dispatch_single_gemm_tile(
                    ctx, layer, act_base_ptr, act_row_stride,
                    w_group_ptr, epi_group_ptr, lut_ptr,
                    out_group_ptr, out_row_stride,
                    m_tiles, n_tiles, mt, nt, m_val, k_step_max, eng_lut_loaded_mask
                );
                if (rc != LITEXNN_OK) {
                    return rc;
                }
            }
        }
    }
    return LITEXNN_OK;
}

static int run_hw_spatial2d_layer(
    litexnn_context_t          *ctx,
    const litexnn_layer_desc_t *layer,
    const int8_t               *src_ptr,
    int8_t                     *out_ptr)
{
    uint32_t tm        = ctx->hw_caps.tile_m;
    uint32_t tn        = ctx->hw_caps.tile_n;
    uint32_t s1_str    = layer_src1_stride(ctx, layer);
    uint32_t m_logical = (uint32_t)layer->out_h * (uint32_t)layer->out_w;
    if (m_logical == 0u || m_logical > layer->m_padded) {
        m_logical = layer->m_padded;
    }
    uint32_t m_tiles = (m_logical + tm - 1u) / tm;
    uint32_t n_tiles = (uint32_t)layer->n_padded / tn;
    uint32_t out_w   = (layer->out_w > 0u) ? (uint32_t)layer->out_w : 1u;
    uint8_t  per_ch  = ((layer->flags & LITEXNN_LAYER_FLAG_PER_CHANNEL_REQ) != 0u) ? 1u : 0u;
    uint8_t  fused_l = ((layer->flags & LITEXNN_LAYER_FLAG_FUSED_LUT) != 0u) ? 1u : 0u;
    uint8_t  asym_wz = ((layer->flags & LITEXNN_LAYER_FLAG_ASYM_WEIGHT_ZP) != 0u) ? 1u : 0u;
    uint8_t  pre_dt  = rt_pre_lut_dtype_code(layer);

    uint8_t hw_op   = (uint8_t)LITEXNN_HW_OP_DW_CONV;
    uint8_t aux_b   = 0u;
    uint32_t taps   = 1u;

    if (layer->op_type == (uint8_t)LITEXNN_OP_DEPTHWISE_CONV2D) {
        hw_op = (uint8_t)LITEXNN_HW_OP_DW_CONV;
        uint32_t kh = (uint32_t)((layer->kernel_packed >> 12) & 0x0Fu);
        uint32_t kw = (uint32_t)((layer->kernel_packed >> 8)  & 0x0Fu);
        taps = kh * kw;
    } else if (layer->op_type == (uint8_t)LITEXNN_OP_MAXPOOL2D) {
        hw_op = (uint8_t)LITEXNN_HW_OP_MAXPOOL;
        bool has_epi = (layer->reserved1 != 0u) || (layer->reserved0 == 1u && layer->reserved1 == 0u);
        if (!has_epi) {
            aux_b |= LITEXNN_SPATIAL_AUX_POOL_BYPASS;
        }
    } else if (layer->op_type == (uint8_t)LITEXNN_OP_AVGPOOL2D) {
        hw_op = (uint8_t)LITEXNN_HW_OP_AVGPOOL;
        if ((layer->reserved5 & LITEXNN_SUBFLAG_POOL_EXCLUDE_PAD) != 0u) {
            aux_b |= LITEXNN_SPATIAL_AUX_EXCLUDE_PAD;
        }
    } else {
        hw_op = (uint8_t)LITEXNN_HW_OP_AVGPOOL;
        aux_b |= LITEXNN_SPATIAL_AUX_GLOBAL_POOL;
    }

    bool bypass_epi = ((aux_b & LITEXNN_SPATIAL_AUX_POOL_BYPASS) != 0u);
    const uint8_t *epi_base_blob = bypass_epi ? NULL : (ctx->epilogue_blob + layer->epilogue_pkg_off);
    const uint8_t *lut_ptr       = NULL;
    if (fused_l != 0u) {
        size_t epi_rec_b = bypass_epi
            ? 0u
            : ((per_ch != 0u)
               ? ((size_t)layer->n_padded * sizeof(litexnn_channel_epilogue_t))
               : sizeof(litexnn_channel_epilogue_t));
        lut_ptr = ctx->epilogue_blob + layer->epilogue_pkg_off +
                  align_up_size(epi_rec_b, LITEXNN_ALIGN_BYTES);
    }

    uint32_t win_cfg = build_spatial_window_cfg(layer, aux_b);
    uint32_t pad_cfg = build_spatial_pad_zp_cfg(layer);
    uint32_t sp_cfg  = (((uint32_t)layer->in_h) << 16) | ((uint32_t)layer->in_w);

    for (uint32_t nt = 0u; nt < n_tiles; ++nt) {
        const uint8_t *epi_ptr = (epi_base_blob == NULL)
            ? NULL
            : (epi_base_blob + ((per_ch != 0u) ? ((size_t)nt * tn * sizeof(litexnn_channel_epilogue_t)) : 0u));
        const int8_t *w_ptr = (layer->op_type == (uint8_t)LITEXNN_OP_DEPTHWISE_CONV2D)
            ? (ctx->weights_blob + layer->weight_pkg_off + ((size_t)nt * taps * tn))
            : NULL;

        for (uint32_t mt = 0u; mt < m_tiles; ++mt) {
            uint32_t rem_m = m_logical - (mt * tm);
            uint8_t  m_val = (rem_m < tm) ? (uint8_t)rem_m : (uint8_t)tm;
            uint32_t m0    = mt * tm;
            uint32_t oh0   = m0 / out_w;
            uint32_t ow0   = m0 % out_w;

            litexnn_tile_desc_t tdesc;
            litexnn_memset(&tdesc, 0, sizeof(tdesc));
            tdesc.in_base        = src_ptr + ((size_t)nt * tn);
            tdesc.weight_base    = w_ptr;
            tdesc.epi_base       = epi_ptr;
            tdesc.out_base       = out_ptr + ((size_t)m0 * layer->n_padded) + ((size_t)nt * tn);
            tdesc.lut_base       = lut_ptr;
            tdesc.in_row_stride  = s1_str;
            tdesc.out_row_stride = layer->n_padded;
            tdesc.k_len          = tn;
            tdesc.spatial_cfg    = sp_cfg;
            tdesc.window_cfg     = win_cfg;
            tdesc.pad_zp_cfg     = pad_cfg;
            tdesc.tile_coord     = (out_w << 16) | (oh0 & 0xFFFFu);
            tdesc.in2_raw_u32    = ((ow0 & 0xFFFFu) << 16);
            tdesc.op_mode        = hw_op;
            tdesc.accum_init     = 1u;
            tdesc.accum_out      = 1u;
            tdesc.per_channel    = per_ch;
            tdesc.in_dtype       = layer->in_dtype;
            tdesc.w_dtype        = layer->w_dtype;
            tdesc.out_dtype      = pre_dt;
            tdesc.fused_lut      = fused_l;
            tdesc.asym_w_zp      = asym_wz;
            tdesc.out_zp         = layer->out_zp;
            tdesc.clamp_min      = pack_clamp_byte(layer->clamp_min, pre_dt);
            tdesc.clamp_max      = pack_clamp_byte(layer->clamp_max, pre_dt);
            tdesc.m_valid        = m_val;

            int rc = run_single_hal_op(ctx, 0u, &tdesc);
            if (rc != LITEXNN_OK) {
                return rc;
            }
        }
    }
    return LITEXNN_OK;
}

static int run_hw_pointwise_or_dma_layer(
    litexnn_context_t          *ctx,
    const litexnn_layer_desc_t *layer,
    const int8_t               *src1_ptr,
    int8_t                     *out_ptr)
{
    uint32_t dma_bytes = (ctx->hw_caps.dma_bytes > 0u) ? (uint32_t)ctx->hw_caps.dma_bytes : 16u;
    uint32_t m_rows    = (uint32_t)layer->out_h * (uint32_t)layer->out_w;
    uint32_t s1_str    = layer_src1_stride(ctx, layer);
    uint32_t dst_str   = layer_dst_stride(ctx, layer);

    litexnn_tile_desc_t tdesc;
    litexnn_memset(&tdesc, 0, sizeof(tdesc));

    if (layer->op_type == (uint8_t)LITEXNN_OP_ELEMWISE_ADD ||
        layer->op_type == (uint8_t)LITEXNN_OP_ELEMWISE_MUL) {
        const int8_t  *src2_ptr = (const int8_t *)(ctx->arena + layer->in2_arena_off);
        const uint8_t *epi_ptr  = ctx->epilogue_blob + layer->epilogue_pkg_off;
        uint32_t       s2_str   = layer_src2_stride(ctx, layer);
        uint8_t        pre_dt   = rt_pre_lut_dtype_code(layer);
        bool           bcast    = ((layer->flags & LITEXNN_LAYER_FLAG_BROADCAST_IN2) != 0u);
        bool           flat     = ((layer->reserved5 & LITEXNN_SUBFLAG_FLAT_STREAM) != 0u) ||
                                  (!bcast &&
                                   (layer->flags & (LITEXNN_LAYER_FLAG_STRIDED_IN | LITEXNN_LAYER_FLAG_STRIDED_OUT)) == 0u &&
                                   (layer->reserved5 & LITEXNN_SUBFLAG_STRIDED_IN2) == 0u &&
                                   (layer->out_c % dma_bytes) != 0u);

        tdesc.op_mode       = (layer->op_type == (uint8_t)LITEXNN_OP_ELEMWISE_ADD)
            ? (uint8_t)LITEXNN_HW_OP_ELEMWISE_ADD
            : (uint8_t)LITEXNN_HW_OP_ELEMWISE_MUL;
        tdesc.epi_base      = epi_ptr;
        tdesc.lut_base      = ((layer->flags & LITEXNN_LAYER_FLAG_FUSED_LUT) != 0u) ? (epi_ptr + 64u) : NULL;
        tdesc.in_dtype      = layer->in_dtype;
        tdesc.w_dtype       = rt_in2_dtype_code(layer);
        tdesc.out_dtype     = pre_dt;
        tdesc.fused_lut     = ((layer->flags & LITEXNN_LAYER_FLAG_FUSED_LUT) != 0u) ? 1u : 0u;
        tdesc.modifier_flag = bcast ? 1u : 0u;
        tdesc.out_zp        = layer->out_zp;
        tdesc.clamp_min     = pack_clamp_byte(layer->clamp_min, pre_dt);
        tdesc.clamp_max     = pack_clamp_byte(layer->clamp_max, pre_dt);
        tdesc.pad_zp_cfg    = ((uint32_t)(uint8_t)layer->in_zp) |
                              (((uint32_t)layer->reserved2) << 8);

        if (flat) {
            uint32_t total_aligned = align_up_u32(m_rows * (uint32_t)layer->out_c, dma_bytes);
            tdesc.in_base        = src1_ptr;
            tdesc.in2_base       = src2_ptr;
            tdesc.out_base       = out_ptr;
            tdesc.in_row_stride  = total_aligned;
            tdesc.in2_stride     = total_aligned;
            tdesc.out_row_stride = total_aligned;
            tdesc.k_len          = total_aligned;
            tdesc.spatial_cfg    = 1u;
            return run_single_hal_op(ctx, 0u, &tdesc);
        }

        uint32_t row_bytes = align_up_u32((uint32_t)layer->out_c, dma_bytes);
        for (uint32_t r0 = 0u; r0 < m_rows; r0 += 32768u) {
            uint32_t r_chunk = ((m_rows - r0) > 32768u) ? 32768u : (m_rows - r0);
            tdesc.in_base        = src1_ptr + ((size_t)r0 * s1_str);
            tdesc.in2_base       = src2_ptr + (bcast ? 0u : ((size_t)r0 * s2_str));
            tdesc.out_base       = out_ptr  + ((size_t)r0 * dst_str);
            tdesc.in_row_stride  = s1_str;
            tdesc.in2_stride     = s2_str;
            tdesc.out_row_stride = dst_str;
            tdesc.k_len          = row_bytes;
            tdesc.spatial_cfg    = r_chunk;
            tdesc.window_cfg     = (r0 > 0u && tdesc.fused_lut != 0u) ? LITEXNN_WINDOW_REUSE_LUT : 0u;
            int rc = run_single_hal_op(ctx, 0u, &tdesc);
            if (rc != LITEXNN_OK) {
                return rc;
            }
        }
        return LITEXNN_OK;
    }

    if (layer->op_type == (uint8_t)LITEXNN_OP_LUT_ACT) {
        const uint8_t *lut_ptr = ctx->epilogue_blob + layer->epilogue_pkg_off;
        bool flat = ((layer->reserved5 & LITEXNN_SUBFLAG_FLAT_STREAM) != 0u) ||
                    ((layer->flags & (LITEXNN_LAYER_FLAG_STRIDED_IN | LITEXNN_LAYER_FLAG_STRIDED_OUT)) == 0u &&
                     (layer->out_c % dma_bytes) != 0u);

        tdesc.op_mode  = (uint8_t)LITEXNN_HW_OP_LUT_ACT;
        tdesc.lut_base = lut_ptr;
        tdesc.epi_base = lut_ptr;

        if (flat) {
            uint32_t total_aligned = align_up_u32(m_rows * (uint32_t)layer->out_c, dma_bytes);
            tdesc.in_base        = src1_ptr;
            tdesc.out_base       = out_ptr;
            tdesc.in_row_stride  = total_aligned;
            tdesc.out_row_stride = total_aligned;
            tdesc.k_len          = total_aligned;
            tdesc.spatial_cfg    = 1u;
            return run_single_hal_op(ctx, 0u, &tdesc);
        }

        uint32_t row_bytes = align_up_u32((uint32_t)layer->out_c, dma_bytes);
        for (uint32_t r0 = 0u; r0 < m_rows; r0 += 32768u) {
            uint32_t r_chunk = ((m_rows - r0) > 32768u) ? 32768u : (m_rows - r0);
            tdesc.in_base        = src1_ptr + ((size_t)r0 * s1_str);
            tdesc.out_base       = out_ptr  + ((size_t)r0 * dst_str);
            tdesc.in_row_stride  = s1_str;
            tdesc.out_row_stride = dst_str;
            tdesc.k_len          = row_bytes;
            tdesc.spatial_cfg    = r_chunk;
            tdesc.window_cfg     = (r0 > 0u) ? LITEXNN_WINDOW_REUSE_LUT : 0u;
            int rc = run_single_hal_op(ctx, 0u, &tdesc);
            if (rc != LITEXNN_OK) {
                return rc;
            }
        }
        return LITEXNN_OK;
    }

    if (layer->op_type == (uint8_t)LITEXNN_OP_CONCAT) {
        uint32_t offset  = (uint32_t)rt_aux_u16(layer);
        bool     use_lut = ((layer->flags & LITEXNN_LAYER_FLAG_FUSED_LUT) != 0u);
        const uint8_t *lut_ptr = use_lut ? (ctx->epilogue_blob + layer->epilogue_pkg_off) : NULL;

        tdesc.op_mode  = use_lut ? (uint8_t)LITEXNN_HW_OP_LUT_ACT : (uint8_t)LITEXNN_HW_OP_DMA_2D_OP;
        tdesc.lut_base = lut_ptr;
        tdesc.epi_base = lut_ptr;

        if ((layer->reserved5 & LITEXNN_SUBFLAG_AXIS_H) != 0u) {
            uint32_t in_rows   = (uint32_t)layer->in_h * (uint32_t)layer->in_w;
            uint32_t row_off   = offset * (uint32_t)layer->out_w;
            int8_t  *dst_start = out_ptr + ((size_t)row_off * dst_str);
            if (s1_str == dst_str && s1_str == (uint32_t)layer->in_c &&
                ((in_rows * s1_str) % dma_bytes) == 0u) {
                uint32_t tot_b       = in_rows * s1_str;
                tdesc.in_base        = src1_ptr;
                tdesc.out_base       = dst_start;
                tdesc.in_row_stride  = tot_b;
                tdesc.out_row_stride = tot_b;
                tdesc.k_len          = tot_b;
                tdesc.spatial_cfg    = 1u;
                tdesc.window_cfg     = use_lut ? 0u : (uint32_t)LITEXNN_DMA_OP_COPY_2D;
                return run_single_hal_op(ctx, 0u, &tdesc);
            }
            uint32_t row_bytes = align_up_u32((uint32_t)layer->in_c, dma_bytes);
            for (uint32_t r0 = 0u; r0 < in_rows; r0 += 32768u) {
                uint32_t r_chunk = ((in_rows - r0) > 32768u) ? 32768u : (in_rows - r0);
                tdesc.in_base        = src1_ptr  + ((size_t)r0 * s1_str);
                tdesc.out_base       = dst_start + ((size_t)r0 * dst_str);
                tdesc.in_row_stride  = s1_str;
                tdesc.out_row_stride = dst_str;
                tdesc.k_len          = row_bytes;
                tdesc.spatial_cfg    = r_chunk;
                tdesc.window_cfg     = use_lut
                    ? ((r0 > 0u) ? LITEXNN_WINDOW_REUSE_LUT : 0u)
                    : (uint32_t)LITEXNN_DMA_OP_COPY_2D;
                int rc = run_single_hal_op(ctx, 0u, &tdesc);
                if (rc != LITEXNN_OK) {
                    return rc;
                }
            }
            return LITEXNN_OK;
        }

        if ((layer->reserved5 & LITEXNN_SUBFLAG_AXIS_W) != 0u) {
            uint32_t row_bytes = (uint32_t)layer->in_w * s1_str;
            tdesc.in_base        = src1_ptr;
            tdesc.out_base       = out_ptr + ((size_t)offset * dst_str);
            tdesc.in_row_stride  = row_bytes;
            tdesc.out_row_stride = (uint32_t)layer->out_w * dst_str;
            tdesc.k_len          = row_bytes;
            tdesc.spatial_cfg    = (uint32_t)layer->in_h;
            tdesc.window_cfg     = use_lut ? 0u : (uint32_t)LITEXNN_DMA_OP_COPY_2D;
            return run_single_hal_op(ctx, 0u, &tdesc);
        }

        uint32_t row_bytes = align_up_u32((uint32_t)layer->in_c, dma_bytes);
        for (uint32_t r0 = 0u; r0 < m_rows; r0 += 32768u) {
            uint32_t r_chunk = ((m_rows - r0) > 32768u) ? 32768u : (m_rows - r0);
            tdesc.in_base        = src1_ptr + ((size_t)r0 * s1_str);
            tdesc.out_base       = out_ptr  + ((size_t)r0 * dst_str) + offset;
            tdesc.in_row_stride  = s1_str;
            tdesc.out_row_stride = dst_str;
            tdesc.k_len          = row_bytes;
            tdesc.spatial_cfg    = r_chunk;
            tdesc.window_cfg     = use_lut
                ? ((r0 > 0u) ? LITEXNN_WINDOW_REUSE_LUT : 0u)
                : (uint32_t)LITEXNN_DMA_OP_COPY_2D;
            int rc = run_single_hal_op(ctx, 0u, &tdesc);
            if (rc != LITEXNN_OK) {
                return rc;
            }
        }
        return LITEXNN_OK;
    }

    if (layer->op_type == (uint8_t)LITEXNN_OP_SLICE) {
        uint32_t start_h = ((layer->pads_packed >> 24) & 0xFFu) |
                           (((layer->pads_packed >> 8) & 0xFFu) << 8);
        uint32_t start_w = ((layer->pads_packed >> 16) & 0xFFu) |
                           ((layer->pads_packed & 0xFFu) << 8);
        uint32_t start_c = (uint32_t)rt_aux_u16(layer);

        tdesc.op_mode    = (uint8_t)LITEXNN_HW_OP_DMA_2D_OP;
        tdesc.window_cfg = (uint32_t)LITEXNN_DMA_OP_COPY_2D;

        if (start_c == 0u && layer->out_c == layer->in_c && s1_str == dst_str) {
            uint32_t row_bytes = (uint32_t)layer->out_w * dst_str;
            tdesc.in_base        = src1_ptr + (((size_t)start_h * layer->in_w + start_w) * s1_str);
            tdesc.out_base       = out_ptr;
            tdesc.in_row_stride  = (uint32_t)layer->in_w * s1_str;
            tdesc.out_row_stride = row_bytes;
            tdesc.k_len          = row_bytes;
            tdesc.spatial_cfg    = (uint32_t)layer->out_h;
            return run_single_hal_op(ctx, 0u, &tdesc);
        }

        uint32_t row_bytes = align_up_u32((uint32_t)layer->out_c, dma_bytes);
        for (uint32_t r0 = 0u; r0 < m_rows; r0 += 32768u) {
            uint32_t r_chunk = ((m_rows - r0) > 32768u) ? 32768u : (m_rows - r0);
            tdesc.in_base        = src1_ptr + ((size_t)r0 * s1_str) + start_c;
            tdesc.out_base       = out_ptr  + ((size_t)r0 * dst_str);
            tdesc.in_row_stride  = s1_str;
            tdesc.out_row_stride = dst_str;
            tdesc.k_len          = row_bytes;
            tdesc.spatial_cfg    = r_chunk;
            int rc = run_single_hal_op(ctx, 0u, &tdesc);
            if (rc != LITEXNN_OK) {
                return rc;
            }
        }
        return LITEXNN_OK;
    }

    if (layer->op_type == (uint8_t)LITEXNN_OP_PAD) {
        uint32_t pad_t = (layer->pads_packed >> 24) & 0xFFu;
        uint32_t pad_l = (layer->pads_packed >> 16) & 0xFFu;

        /* Pass 1: Constant fill entire output tensor with `pad_byte = layer->reserved2` */
        uint32_t out_row_b   = (uint32_t)layer->out_w * dst_str;
        tdesc.op_mode        = (uint8_t)LITEXNN_HW_OP_DMA_2D_OP;
        tdesc.out_base       = out_ptr;
        tdesc.out_row_stride = out_row_b;
        tdesc.k_len          = out_row_b;
        tdesc.spatial_cfg    = (uint32_t)layer->out_h;
        tdesc.window_cfg     = (uint32_t)LITEXNN_DMA_OP_FILL_CONST;
        tdesc.pad_zp_cfg     = (uint32_t)layer->reserved2;
        int rc = run_single_hal_op(ctx, 0u, &tdesc);
        if (rc != LITEXNN_OK) {
            return rc;
        }

        /* Pass 2: Strided 2D copy of interior `[in_h, in_w * s1_str]` */
        uint32_t in_row_b    = (uint32_t)layer->in_w * s1_str;
        tdesc.in_base        = src1_ptr;
        tdesc.out_base       = out_ptr + (((size_t)pad_t * layer->out_w + pad_l) * dst_str);
        tdesc.in_row_stride  = in_row_b;
        tdesc.out_row_stride = out_row_b;
        tdesc.k_len          = in_row_b;
        tdesc.spatial_cfg    = (uint32_t)layer->in_h;
        tdesc.window_cfg     = (uint32_t)LITEXNN_DMA_OP_COPY_2D;
        return run_single_hal_op(ctx, 0u, &tdesc);
    }

    if (layer->op_type == (uint8_t)LITEXNN_OP_RESIZE_NEAREST) {
        uint32_t sh = (uint32_t)((layer->reserved1 >> 4) & 0x0Fu);
        uint32_t sw = (uint32_t)(layer->reserved1 & 0x0Fu);
        if (sh == 0u && layer->in_h > 0u) {
            sh = (uint32_t)layer->out_h / (uint32_t)layer->in_h;
        }
        if (sw == 0u && layer->in_w > 0u) {
            sw = (uint32_t)layer->out_w / (uint32_t)layer->in_w;
        }

        tdesc.op_mode        = (uint8_t)LITEXNN_HW_OP_DMA_2D_OP;
        tdesc.in_base        = src1_ptr;
        tdesc.out_base       = out_ptr;
        tdesc.in_row_stride  = (uint32_t)layer->in_w  * s1_str;
        tdesc.out_row_stride = (uint32_t)layer->out_w * dst_str;
        tdesc.k_len          = s1_str;
        tdesc.spatial_cfg    = (((uint32_t)layer->in_h) << 16) | ((uint32_t)layer->in_w);
        tdesc.window_cfg     = ((sh & 0x0Fu) << 20) | ((sw & 0x0Fu) << 16) | (uint32_t)LITEXNN_DMA_OP_RESIZE_NN;
        return run_single_hal_op(ctx, 0u, &tdesc);
    }

    return LITEXNN_ERR_UNSUPPORTED_OP;
}

static int run_hw_bmm_layer(
    litexnn_context_t          *ctx,
    const litexnn_layer_desc_t *layer,
    const int8_t               *src1_ptr,
    int8_t                     *out_ptr,
    uint32_t                   *hw_out_bytes_out,
    uint32_t                   *hw_out_stride_out)
{
    uint32_t tm        = ctx->hw_caps.tile_m;
    uint32_t tn        = ctx->hw_caps.tile_n;
    uint32_t tk        = ctx->hw_caps.tile_k;
    uint32_t dma_bytes = (ctx->hw_caps.dma_bytes > 0u) ? (uint32_t)ctx->hw_caps.dma_bytes : 16u;
    uint8_t  num_eng   = (ctx->hw_caps.num_engines == 0u) ? 1u : ctx->hw_caps.num_engines;

    uint32_t batch = 1u, m_per_b = 0u;
    layer_bmm_dims(layer, &batch, &m_per_b);

    uint32_t k_cols   = (uint32_t)layer->in_c;
    uint32_t n_cols   = (uint32_t)layer->out_c;
    uint32_t k_padded = (uint32_t)layer->k_padded;
    uint32_t n_padded = (uint32_t)layer->n_padded;
    uint32_t s1_str   = layer_src1_stride(ctx, layer);
    uint32_t s2_str   = layer_src2_stride(ctx, layer);
    uint32_t b_rows   = layer_bmm_src2_rows_per_batch(layer);
    uint32_t m_tiles  = (m_per_b + tm - 1u) / tm;
    uint32_t n_tiles  = n_padded / tn;

    uint8_t  trans_b  = ((layer->flags & LITEXNN_LAYER_FLAG_TRANSPOSE_B) != 0u) ? 1u : 0u;
    bool     bcast_b  = ((layer->flags & LITEXNN_LAYER_FLAG_BROADCAST_IN2) != 0u);
    uint8_t  per_ch   = ((layer->flags & LITEXNN_LAYER_FLAG_PER_CHANNEL_REQ) != 0u) ? 1u : 0u;
    uint8_t  fused_l  = ((layer->flags & LITEXNN_LAYER_FLAG_FUSED_LUT) != 0u) ? 1u : 0u;
    uint8_t  b_dt     = rt_in2_dtype_code(layer);
    uint8_t  pre_dt   = rt_pre_lut_dtype_code(layer);

    const int8_t  *src2_base = (const int8_t *)(ctx->arena + layer->in2_arena_off);
    const uint8_t *epi_base  = ctx->epilogue_blob + layer->epilogue_pkg_off;
    const uint8_t *lut_ptr   = NULL;
    if (fused_l != 0u) {
        size_t epi_rec_b = (per_ch != 0u)
            ? ((size_t)n_padded * sizeof(litexnn_channel_epilogue_t))
            : sizeof(litexnn_channel_epilogue_t);
        lut_ptr = epi_base + align_up_size(epi_rec_b, LITEXNN_ALIGN_BYTES);
    }

    uint32_t k_step_max = (ctx->max_k_chunk / tk) * tk;
    if (k_step_max < tk) {
        k_step_max = tk;
    }

    uint32_t pad_zp_word         = ((uint32_t)(uint8_t)layer->in_zp) | (((uint32_t)layer->reserved2) << 8);
    uint8_t  eng_lut_loaded_mask = 0u;

    for (uint32_t b = 0u; b < batch; ++b) {
        const int8_t *a_mat = src1_ptr + ((size_t)b * m_per_b * s1_str);
        const int8_t *b_mat = src2_base + (bcast_b ? 0u : ((size_t)b * b_rows * s2_str));
        int8_t       *c_mat = out_ptr + ((size_t)b * m_per_b * n_padded);

        for (uint32_t nt = 0u; nt < n_tiles; ++nt) {
            uint32_t rem_n   = (n_cols > (nt * tn)) ? (n_cols - (nt * tn)) : 0u;
            uint8_t  n_val   = (rem_n < tn) ? (uint8_t)rem_n : 0u;
            const uint8_t *epi_ptr = epi_base +
                ((per_ch != 0u) ? ((size_t)nt * tn * sizeof(litexnn_channel_epilogue_t)) : 0u);

            for (uint32_t mt = 0u; mt < m_tiles; ++mt) {
                uint32_t rem_m     = m_per_b - (mt * tm);
                uint8_t  m_val     = (rem_m < tm) ? (uint8_t)rem_m : (uint8_t)tm;
                uint8_t  engine_id = (uint8_t)(((m_tiles >= n_tiles) ? mt : nt) % num_eng);
                int8_t  *tile_out  = c_mat + ((size_t)(mt * tm) * n_padded) + (size_t)(nt * tn);

                for (uint32_t k_off = 0u; k_off < k_padded; k_off += k_step_max) {
                    uint32_t k_rem   = k_padded - k_off;
                    uint32_t k_chunk = (k_rem > k_step_max) ? k_step_max : k_rem;
                    uint8_t  is_out  = ((k_off + k_chunk) >= k_padded) ? 1u : 0u;
                    uint32_t k_val   = 0u;
                    if (k_cols < (k_off + k_chunk)) {
                        k_val = (k_cols > k_off) ? (k_cols - k_off) : 0u;
                    }

                    litexnn_tile_desc_t tdesc;
                    litexnn_memset(&tdesc, 0, sizeof(tdesc));
                    tdesc.in_base        = a_mat + ((size_t)(mt * tm) * s1_str) + (size_t)k_off;
                    tdesc.in2_base       = (trans_b != 0u)
                        ? (b_mat + ((size_t)(nt * tn) * s2_str) + (size_t)k_off)
                        : (b_mat + ((size_t)k_off * s2_str) + (size_t)(nt * tn));
                    tdesc.epi_base       = epi_ptr;
                    tdesc.out_base       = tile_out;
                    tdesc.lut_base       = lut_ptr;
                    tdesc.in_row_stride  = (m_val > 1u) ? s1_str : align_up_u32(s1_str, dma_bytes);
                    tdesc.in2_stride     = s2_str;
                    tdesc.out_row_stride = n_padded;
                    tdesc.k_len          = k_chunk;
                    tdesc.spatial_cfg    = k_val;
                    tdesc.pad_zp_cfg     = pad_zp_word;
                    tdesc.tile_coord     = (uint32_t)n_val;
                    tdesc.op_mode        = (uint8_t)LITEXNN_HW_OP_BMM_DYN;
                    tdesc.accum_init     = (k_off == 0u) ? 1u : 0u;
                    tdesc.accum_out      = is_out;
                    tdesc.per_channel    = per_ch;
                    tdesc.in_dtype       = layer->in_dtype;
                    tdesc.w_dtype        = b_dt;
                    tdesc.out_dtype      = pre_dt;
                    tdesc.fused_lut      = fused_l;
                    tdesc.modifier_flag  = trans_b;
                    tdesc.out_zp         = layer->out_zp;
                    tdesc.clamp_min      = pack_clamp_byte(layer->clamp_min, pre_dt);
                    tdesc.clamp_max      = pack_clamp_byte(layer->clamp_max, pre_dt);
                    tdesc.m_valid        = (m_val == tm) ? 0u : m_val;

                    if (is_out != 0u && fused_l != 0u) {
                        if ((eng_lut_loaded_mask & (uint8_t)(1u << engine_id)) != 0u) {
                            tdesc.window_cfg = LITEXNN_WINDOW_REUSE_LUT;
                        } else {
                            eng_lut_loaded_mask |= (uint8_t)(1u << engine_id);
                        }
                    }

                    int rc = run_single_hal_op(ctx, engine_id, &tdesc);
                    if (rc != LITEXNN_OK) {
                        return rc;
                    }
                }
            }
        }
    }

    *hw_out_bytes_out  = align_up_u32(batch * m_per_b * n_padded, dma_bytes);
    *hw_out_stride_out = n_padded;
    return LITEXNN_OK;
}

static int run_hw_transpose_layer(
    litexnn_context_t          *ctx,
    const litexnn_layer_desc_t *layer,
    const int8_t               *src1_ptr,
    int8_t                     *out_ptr,
    uint32_t                   *hw_out_bytes_out,
    uint32_t                   *hw_out_stride_out)
{
    uint32_t tm        = ctx->hw_caps.tile_m;
    uint32_t tn        = ctx->hw_caps.tile_n;
    uint32_t dma_bytes = (ctx->hw_caps.dma_bytes > 0u) ? (uint32_t)ctx->hw_caps.dma_bytes : 16u;
    uint32_t s1_str    = layer_src1_stride(ctx, layer);
    uint32_t dst_str   = layer_dst_stride(ctx, layer);

    uint32_t batch = 1u, in_r = 0u, out_r = 0u;
    int trc = layer_transpose_dims(layer, &batch, &in_r, &out_r);
    if (trc != LITEXNN_OK) {
        return trc;
    }

    if (layer->reserved0 == (uint8_t)LITEXNN_TRANSPOSE_SUBOP_MAT2D) {
        uint32_t m_rows  = (uint32_t)layer->out_c;
        uint32_t n_cols  = (uint32_t)layer->in_c;
        uint32_t m_tiles = (m_rows + tm - 1u) / tm;
        uint32_t n_tiles = (n_cols + tn - 1u) / tn;
        uint32_t hw_out_str = ((layer->flags & LITEXNN_LAYER_FLAG_STRIDED_OUT) != 0u &&
                               dst_str >= align_up_u32(m_rows, tm) &&
                               (dst_str % dma_bytes) == 0u)
            ? dst_str
            : align_up_u32(m_rows, tm);
        uint8_t out_dt = rt_out_dtype_code(layer);

        for (uint32_t b = 0u; b < batch; ++b) {
            const int8_t *b_src = src1_ptr + ((size_t)b * m_rows * s1_str);
            int8_t       *b_dst = out_ptr  + ((size_t)b * n_cols * hw_out_str);

            for (uint32_t nt = 0u; nt < n_tiles; ++nt) {
                uint32_t rem_n = n_cols - (nt * tn);
                uint32_t eff_n = (rem_n < tn) ? rem_n : tn;

                for (uint32_t mt = 0u; mt < m_tiles; ++mt) {
                    uint32_t rem_m = m_rows - (mt * tm);
                    uint32_t eff_m = (rem_m < tm) ? rem_m : tm;

                    litexnn_tile_desc_t tdesc;
                    litexnn_memset(&tdesc, 0, sizeof(tdesc));
                    tdesc.op_mode        = (uint8_t)LITEXNN_HW_OP_TRANSPOSE_2D;
                    tdesc.in_base        = b_src + ((size_t)(mt * tm) * s1_str) + (size_t)(nt * tn);
                    tdesc.out_base       = b_dst + ((size_t)(nt * tn) * hw_out_str) + (size_t)(mt * tm);
                    tdesc.in_row_stride  = s1_str;
                    tdesc.out_row_stride = hw_out_str;
                    tdesc.in_dtype       = layer->in_dtype;
                    tdesc.out_dtype      = out_dt;
                    tdesc.pad_zp_cfg     = (uint32_t)(uint8_t)layer->in_zp;
                    tdesc.m_valid        = (eff_m < tm) ? (uint8_t)eff_m : 0u;
                    tdesc.tile_coord     = (eff_n < tn) ? eff_n : 0u;

                    int rc = run_single_hal_op(ctx, 0u, &tdesc);
                    if (rc != LITEXNN_OK) {
                        return rc;
                    }
                }
            }
        }

        *hw_out_bytes_out  = align_up_u32(batch * n_cols * hw_out_str, dma_bytes);
        *hw_out_stride_out = hw_out_str;
        return LITEXNN_OK;
    }

    uint32_t d1        = (uint32_t)layer->out_w;
    uint32_t d2        = (uint32_t)layer->in_w;
    uint32_t row_bytes = align_up_u32(layer->in_c, dma_bytes);

    litexnn_tile_desc_t tdesc;
    litexnn_memset(&tdesc, 0, sizeof(tdesc));
    tdesc.op_mode    = (uint8_t)LITEXNN_HW_OP_DMA_2D_OP;
    tdesc.window_cfg = (uint32_t)LITEXNN_DMA_OP_COPY_2D;
    tdesc.k_len      = row_bytes;

    for (uint32_t b = 0u; b < batch; ++b) {
        const int8_t *b_src = src1_ptr + ((size_t)b * d1 * d2 * s1_str);
        int8_t       *b_dst = out_ptr  + ((size_t)b * d2 * d1 * dst_str);

        if (d1 <= d2) {
            for (uint32_t i1 = 0u; i1 < d1; ++i1) {
                for (uint32_t r0 = 0u; r0 < d2; r0 += 32768u) {
                    uint32_t r_chunk     = ((d2 - r0) > 32768u) ? 32768u : (d2 - r0);
                    tdesc.in_base        = b_src + (((size_t)i1 * d2 + r0) * s1_str);
                    tdesc.out_base       = b_dst + (((size_t)r0 * d1 + i1) * dst_str);
                    tdesc.in_row_stride  = s1_str;
                    tdesc.out_row_stride = d1 * dst_str;
                    tdesc.spatial_cfg    = r_chunk;
                    int rc = run_single_hal_op(ctx, 0u, &tdesc);
                    if (rc != LITEXNN_OK) {
                        return rc;
                    }
                }
            }
        } else {
            for (uint32_t i2 = 0u; i2 < d2; ++i2) {
                for (uint32_t r0 = 0u; r0 < d1; r0 += 32768u) {
                    uint32_t r_chunk     = ((d1 - r0) > 32768u) ? 32768u : (d1 - r0);
                    tdesc.in_base        = b_src + (((size_t)r0 * d2 + i2) * s1_str);
                    tdesc.out_base       = b_dst + (((size_t)i2 * d1 + r0) * dst_str);
                    tdesc.in_row_stride  = d2 * s1_str;
                    tdesc.out_row_stride = dst_str;
                    tdesc.spatial_cfg    = r_chunk;
                    int rc = run_single_hal_op(ctx, 0u, &tdesc);
                    if (rc != LITEXNN_OK) {
                        return rc;
                    }
                }
            }
        }
    }

    *hw_out_bytes_out  = align_up_u32(batch * out_r * dst_str, dma_bytes);
    *hw_out_stride_out = dst_str;
    return LITEXNN_OK;
}

static int run_hw_norm_or_softmax_layer(
    litexnn_context_t          *ctx,
    const litexnn_layer_desc_t *layer,
    const int8_t               *src1_ptr,
    int8_t                     *out_ptr,
    uint32_t                   *hw_out_bytes_out,
    uint32_t                   *hw_out_stride_out)
{
    uint32_t dma_bytes = (ctx->hw_caps.dma_bytes > 0u) ? (uint32_t)ctx->hw_caps.dma_bytes : 16u;
    uint32_t ch        = (uint32_t)layer->in_c;
    uint32_t m_rows    = layer_norm_total_rows(layer);
    uint32_t s1_str    = layer_src1_stride(ctx, layer);
    uint32_t dst_str   = layer_dst_stride(ctx, layer);
    uint32_t row_bytes = align_up_u32(ch, dma_bytes);
    uint32_t hw_out_str = ((layer->flags & LITEXNN_LAYER_FLAG_STRIDED_OUT) == 0u &&
                           layer->n_padded >= row_bytes &&
                           (layer->n_padded % dma_bytes) == 0u)
        ? (uint32_t)layer->n_padded
        : ((m_rows > 1u) ? dst_str : row_bytes);

    uint8_t out_dt = rt_out_dtype_code(layer);
    uint8_t per_ch = ((layer->flags & LITEXNN_LAYER_FLAG_PER_CHANNEL_REQ) != 0u) ? 1u : 0u;
    uint8_t hw_op  = (uint8_t)LITEXNN_HW_OP_ROW_SOFTMAX;
    if (layer->op_type == (uint8_t)LITEXNN_OP_LAYERNORM) {
        hw_op = (uint8_t)LITEXNN_HW_OP_LAYERNORM;
    } else if (layer->op_type == (uint8_t)LITEXNN_OP_RMSNORM) {
        hw_op = (uint8_t)LITEXNN_HW_OP_RMSNORM;
    }

    litexnn_tile_desc_t tdesc;
    litexnn_memset(&tdesc, 0, sizeof(tdesc));
    tdesc.op_mode     = hw_op;
    tdesc.per_channel = per_ch;
    tdesc.in_dtype    = layer->in_dtype;
    tdesc.w_dtype     = (uint8_t)LITEXNN_DTYPE_INT8;
    tdesc.out_dtype   = out_dt;
    tdesc.epi_base    = ctx->epilogue_blob + layer->epilogue_pkg_off;
    tdesc.k_len       = row_bytes;
    tdesc.pad_zp_cfg  = (uint32_t)(uint8_t)layer->in_zp;
    tdesc.out_zp      = layer->out_zp;
    tdesc.clamp_min   = pack_clamp_byte(layer->clamp_min, out_dt);
    tdesc.clamp_max   = pack_clamp_byte(layer->clamp_max, out_dt);

    for (uint32_t r0 = 0u; r0 < m_rows; r0 += 32768u) {
        uint32_t r_chunk     = ((m_rows - r0) > 32768u) ? 32768u : (m_rows - r0);
        tdesc.in_base        = src1_ptr + ((size_t)r0 * s1_str);
        tdesc.out_base       = out_ptr  + ((size_t)r0 * hw_out_str);
        tdesc.in_row_stride  = (r_chunk > 1u) ? s1_str     : row_bytes;
        tdesc.out_row_stride = (r_chunk > 1u) ? hw_out_str : row_bytes;
        tdesc.spatial_cfg    = ((ch & 0xFFFFu) << 16) | (r_chunk & 0xFFFFu);
        int rc = run_single_hal_op(ctx, 0u, &tdesc);
        if (rc != LITEXNN_OK) {
            return rc;
        }
    }

    *hw_out_bytes_out  = align_up_u32(((m_rows - 1u) * hw_out_str) + row_bytes, dma_bytes);
    *hw_out_stride_out = hw_out_str;
    return LITEXNN_OK;
}

static int run_cpu_layer(
    litexnn_context_t          *ctx,
    const litexnn_layer_desc_t *layer,
    const int8_t               *src_override,
    int8_t                     *dst_override)
{
    const int8_t *src = (src_override != NULL)
        ? src_override
        : (const int8_t *)(ctx->arena + layer->in_arena_off);
    int8_t       *dst = (dst_override != NULL)
        ? dst_override
        : (int8_t *)(ctx->arena + layer->out_arena_off);

    uint32_t s1_str  = layer_src1_stride(ctx, layer);
    uint32_t s2_str  = layer_src2_stride(ctx, layer);
    uint32_t dst_str = layer_dst_stride(ctx, layer);

    const void *epi = (ctx->hdr->epilogue_bytes >=
                       (layer->epilogue_pkg_off + sizeof(litexnn_channel_epilogue_t)))
        ? (const void *)(ctx->epilogue_blob + layer->epilogue_pkg_off)
        : NULL;

    switch (layer->op_type) {
    case LITEXNN_OP_GEMM:
    case LITEXNN_OP_CONV2D: {
        uint32_t tn = (ctx->hw_caps.tile_n > 0u) ? (uint32_t)ctx->hw_caps.tile_n : 16u;
        uint32_t n_rec_cnt = (layer->n_padded >= layer->out_c)
            ? (uint32_t)layer->n_padded
            : align_up_u32(layer->out_c, tn);
        size_t epi_rec = ((layer->flags & LITEXNN_LAYER_FLAG_PER_CHANNEL_REQ) != 0u)
            ? ((size_t)n_rec_cnt * sizeof(litexnn_channel_epilogue_t))
            : sizeof(litexnn_channel_epilogue_t);
        size_t epi_rec_min = ((layer->flags & LITEXNN_LAYER_FLAG_PER_CHANNEL_REQ) != 0u)
            ? ((size_t)layer->out_c * sizeof(litexnn_channel_epilogue_t))
            : sizeof(litexnn_channel_epilogue_t);
        size_t lut_off_pad = layer->epilogue_pkg_off + align_up_size(epi_rec, LITEXNN_ALIGN_BYTES);
        size_t lut_off_min = layer->epilogue_pkg_off + align_up_size(epi_rec_min, LITEXNN_ALIGN_BYTES);
        const uint8_t *lut = NULL;
        if ((layer->flags & LITEXNN_LAYER_FLAG_FUSED_LUT) != 0u) {
            if (ctx->hdr->epilogue_bytes >= (lut_off_pad + 256u)) {
                lut = ctx->epilogue_blob + lut_off_pad;
            } else if (ctx->hdr->epilogue_bytes >= (lut_off_min + 256u)) {
                lut = ctx->epilogue_blob + lut_off_min;
            }
        }
        if (layer->op_type == (uint8_t)LITEXNN_OP_GEMM) {
            return litexnn_gemm_ex(
                layer, &ctx->hw_caps, s1_str, dst_str,
                src, ctx->weights_blob + layer->weight_pkg_off, dst, epi, lut
            );
        }
        return litexnn_conv2d_nhwc_ex(
            layer, &ctx->hw_caps, s1_str, dst_str,
            src, ctx->weights_blob + layer->weight_pkg_off, dst, epi, lut
        );
    }

    case LITEXNN_OP_MAXPOOL2D: {
        int rc = litexnn_maxpool2d_nhwc_ex(layer, s1_str, src, dst, epi);
        if (rc == LITEXNN_OK && (layer->flags & LITEXNN_LAYER_FLAG_FUSED_LUT) != 0u) {
            size_t epi_rec = (layer->reserved1 != 0u || (layer->reserved0 == 1u && layer->reserved1 == 0u))
                ? sizeof(litexnn_channel_epilogue_t) : 0u;
            size_t lut_off = layer->epilogue_pkg_off + align_up_size(epi_rec, LITEXNN_ALIGN_BYTES);
            if (ctx->hdr->epilogue_bytes >= (lut_off + 256u)) {
                const uint8_t *lut = ctx->epilogue_blob + lut_off;
                uint32_t m_rows = (uint32_t)layer->out_h * (uint32_t)layer->out_w;
                for (uint32_t m = 0u; m < m_rows; ++m) {
                    uint8_t *drow = (uint8_t *)dst + ((size_t)m * dst_str);
                    for (uint32_t c = 0u; c < layer->out_c; ++c) {
                        drow[c] = lut[drow[c]];
                    }
                }
            }
        }
        return rc;
    }

    case LITEXNN_OP_AVGPOOL2D:
    case LITEXNN_OP_GLOBAL_AVGPOOL2D: {
        int rc = (layer->op_type == (uint8_t)LITEXNN_OP_AVGPOOL2D)
            ? litexnn_avgpool2d_nhwc_ex(layer, s1_str, src, dst, epi)
            : litexnn_global_avgpool2d_nhwc_ex(layer, s1_str, src, dst, epi);
        if (rc == LITEXNN_OK && (layer->flags & LITEXNN_LAYER_FLAG_FUSED_LUT) != 0u) {
            size_t lut_off = layer->epilogue_pkg_off + LITEXNN_ALIGN_BYTES;
            if (ctx->hdr->epilogue_bytes >= (lut_off + 256u)) {
                const uint8_t *lut = ctx->epilogue_blob + lut_off;
                uint32_t m_rows = (uint32_t)layer->out_h * (uint32_t)layer->out_w;
                for (uint32_t m = 0u; m < m_rows; ++m) {
                    uint8_t *drow = (uint8_t *)dst + ((size_t)m * dst_str);
                    for (uint32_t c = 0u; c < layer->out_c; ++c) {
                        drow[c] = lut[drow[c]];
                    }
                }
            }
        }
        return rc;
    }

    case LITEXNN_OP_DEPTHWISE_CONV2D: {
        size_t epi_rec = ((layer->flags & LITEXNN_LAYER_FLAG_PER_CHANNEL_REQ) != 0u)
            ? ((size_t)layer->n_padded * sizeof(litexnn_channel_epilogue_t))
            : sizeof(litexnn_channel_epilogue_t);
        const uint8_t *lut = (((layer->flags & LITEXNN_LAYER_FLAG_FUSED_LUT) != 0u) &&
                              (ctx->hdr->epilogue_bytes >=
                               (layer->epilogue_pkg_off + align_up_size(epi_rec, LITEXNN_ALIGN_BYTES) + 256u)))
            ? (ctx->epilogue_blob + layer->epilogue_pkg_off + align_up_size(epi_rec, LITEXNN_ALIGN_BYTES))
            : NULL;
        return litexnn_depthwise_conv2d_nhwc_ex(
            layer, s1_str, dst_str, src, ctx->weights_blob + layer->weight_pkg_off, dst, epi, lut
        );
    }

    case LITEXNN_OP_CONV_TRANSPOSE2D: {
        if ((layer->reserved5 & LITEXNN_SUBFLAG_DECONV_INTERLEAVE) != 0u) {
            return litexnn_deconv_interleave_ex(layer, s1_str, dst_str, src, dst);
        }
        size_t epi_rec = ((layer->flags & LITEXNN_LAYER_FLAG_PER_CHANNEL_REQ) != 0u)
            ? ((size_t)layer->out_c * sizeof(litexnn_channel_epilogue_t))
            : sizeof(litexnn_channel_epilogue_t);
        const uint8_t *lut = (((layer->flags & LITEXNN_LAYER_FLAG_FUSED_LUT) != 0u) &&
                              (ctx->hdr->epilogue_bytes >=
                               (layer->epilogue_pkg_off + align_up_size(epi_rec, LITEXNN_ALIGN_BYTES) + 256u)))
            ? (ctx->epilogue_blob + layer->epilogue_pkg_off + align_up_size(epi_rec, LITEXNN_ALIGN_BYTES))
            : NULL;
        return litexnn_conv_transpose2d_nhwc_ex(
            layer, s1_str, dst_str, src, ctx->weights_blob + layer->weight_pkg_off, dst, epi, lut
        );
    }

    case LITEXNN_OP_FLATTEN_RESHAPE: {
        size_t nbytes = (size_t)layer->out_h * (size_t)layer->out_w * (size_t)layer->out_c;
        if (dst != src && nbytes > 0u) {
            litexnn_memmove(dst, src, nbytes);
        }
        return LITEXNN_OK;
    }

    case LITEXNN_OP_ELEMWISE_ADD: {
        const int8_t  *src2 = (const int8_t *)(ctx->arena + layer->in2_arena_off);
        const void    *epi2 = (ctx->hdr->epilogue_bytes >=
                               (layer->epilogue_pkg_off + (2u * sizeof(litexnn_channel_epilogue_t))))
            ? (const void *)(ctx->epilogue_blob + layer->epilogue_pkg_off)
            : NULL;
        const uint8_t *lut  = (((layer->flags & LITEXNN_LAYER_FLAG_FUSED_LUT) != 0u) &&
                               (ctx->hdr->epilogue_bytes >= (layer->epilogue_pkg_off + 64u + 256u)))
            ? (ctx->epilogue_blob + layer->epilogue_pkg_off + 64u)
            : NULL;
        return litexnn_elemwise_add_ex(layer, s1_str, s2_str, dst_str, src, src2, dst, epi2, lut);
    }

    case LITEXNN_OP_ELEMWISE_MUL: {
        const int8_t  *src2 = (const int8_t *)(ctx->arena + layer->in2_arena_off);
        const uint8_t *lut  = (((layer->flags & LITEXNN_LAYER_FLAG_FUSED_LUT) != 0u) &&
                               (ctx->hdr->epilogue_bytes >= (layer->epilogue_pkg_off + 64u + 256u)))
            ? (ctx->epilogue_blob + layer->epilogue_pkg_off + 64u)
            : NULL;
        return litexnn_elemwise_mul_ex(layer, s1_str, s2_str, dst_str, src, src2, dst, epi, lut);
    }

    case LITEXNN_OP_LUT_ACT: {
        const uint8_t *lut = (ctx->hdr->epilogue_bytes >= (layer->epilogue_pkg_off + 256u))
            ? (ctx->epilogue_blob + layer->epilogue_pkg_off)
            : NULL;
        return litexnn_lut_act_ex(layer, s1_str, dst_str, src, dst, lut);
    }

    case LITEXNN_OP_CONCAT: {
        const uint8_t *lut = (((layer->flags & LITEXNN_LAYER_FLAG_FUSED_LUT) != 0u) &&
                              (ctx->hdr->epilogue_bytes >= (layer->epilogue_pkg_off + 256u)))
            ? (ctx->epilogue_blob + layer->epilogue_pkg_off)
            : NULL;
        return litexnn_concat_ex(layer, s1_str, dst_str, src, dst, lut);
    }

    case LITEXNN_OP_SLICE:
        return litexnn_slice_ex(layer, s1_str, dst_str, src, dst);

    case LITEXNN_OP_PAD:
        return litexnn_pad_nhwc_ex(layer, s1_str, dst_str, src, dst);

    case LITEXNN_OP_RESIZE_NEAREST:
        return litexnn_resize_nearest_ex(layer, s1_str, dst_str, src, dst);

    case LITEXNN_OP_BATCHED_MATMUL: {
        const int8_t *src2 = (const int8_t *)(ctx->arena + layer->in2_arena_off);
        size_t epi_rec = ((layer->flags & LITEXNN_LAYER_FLAG_PER_CHANNEL_REQ) != 0u)
            ? ((size_t)layer->out_c * sizeof(litexnn_channel_epilogue_t))
            : sizeof(litexnn_channel_epilogue_t);
        const uint8_t *lut = (((layer->flags & LITEXNN_LAYER_FLAG_FUSED_LUT) != 0u) &&
                              (ctx->hdr->epilogue_bytes >=
                               (layer->epilogue_pkg_off + align_up_size(epi_rec, LITEXNN_ALIGN_BYTES) + 256u)))
            ? (ctx->epilogue_blob + layer->epilogue_pkg_off + align_up_size(epi_rec, LITEXNN_ALIGN_BYTES))
            : NULL;
        return litexnn_bmm_ex(layer, s1_str, s2_str, dst_str, src, src2, dst, epi, lut);
    }

    case LITEXNN_OP_TRANSPOSE_2D:
        return litexnn_transpose_2d_ex(layer, s1_str, dst_str, src, dst);

    case LITEXNN_OP_LAYERNORM:
        return litexnn_layernorm_ex(layer, s1_str, dst_str, src, dst, epi);

    case LITEXNN_OP_RMSNORM:
        return litexnn_rmsnorm_ex(layer, s1_str, dst_str, src, dst, epi);

    case LITEXNN_OP_SOFTMAX:
        return litexnn_softmax_ex(layer, s1_str, dst_str, src, dst, epi);

    case LITEXNN_OP_ARGMAX:
        return litexnn_argmax_ex(layer, s1_str, src, dst);

    default:
        return LITEXNN_ERR_UNSUPPORTED_OP;
    }
}

static inline bool is_noop_alias_layer(const litexnn_layer_desc_t *layer)
{
    if (layer->op_type == (uint8_t)LITEXNN_OP_NOP) {
        return true;
    }
    if (layer->op_type == (uint8_t)LITEXNN_OP_FLATTEN_RESHAPE &&
        (layer->flags & LITEXNN_LAYER_FLAG_IN_PLACE_ALIAS) != 0u &&
        layer->in_arena_off == layer->out_arena_off) {
        return true;
    }
    return false;
}

static inline bool layer_uses_in2_tensor(const litexnn_layer_desc_t *layer)
{
    return (layer->op_type == (uint8_t)LITEXNN_OP_ELEMWISE_ADD ||
            layer->op_type == (uint8_t)LITEXNN_OP_ELEMWISE_MUL ||
            layer->op_type == (uint8_t)LITEXNN_OP_BATCHED_MATMUL);
}

static inline bool ranges_overlap(
    const void *a,
    size_t      a_bytes,
    const void *b,
    size_t      b_bytes)
{
    if (a == NULL || b == NULL || a_bytes == 0u || b_bytes == 0u) {
        return false;
    }
    uintptr_t a0 = (uintptr_t)a;
    uintptr_t b0 = (uintptr_t)b;
    return (a0 < (b0 + b_bytes)) && (b0 < (a0 + a_bytes));
}

static inline bool ptr_is_dma_accessible(const litexnn_context_t *ctx, const void *ptr)
{
    if (sizeof(uintptr_t) == 4u &&
        (uintptr_t)ctx->arena >= (uintptr_t)0x40000000UL &&
        (uintptr_t)ptr < (uintptr_t)0x40000000UL) {
        return false;
    }
    return true;
}

int litexnn_run(
    litexnn_context_t *ctx,
    const void        *input_data,
    void              *output_data)
{
    if (ctx == NULL || ctx->hdr == NULL || ctx->arena == NULL) {
        return LITEXNN_ERR_NULL_PTR;
    }

    const litexnn_pkg_header_t *hdr = ctx->hdr;
    litexnn_memset(&ctx->last_stats, 0, sizeof(ctx->last_stats));

    uint32_t prof_cnt = 0u;
    if (ctx->layer_prof != NULL && ctx->layer_prof_cap > 0u) {
        prof_cnt = (hdr->num_layers < ctx->layer_prof_cap) ? hdr->num_layers : ctx->layer_prof_cap;
        litexnn_memset(ctx->layer_prof, 0, (size_t)prof_cnt * sizeof(litexnn_layer_prof_t));
    }

    uint32_t  t_run0      = litexnn_hal_read_cycles32();
    uintptr_t dma_align   = (ctx->hw_caps.dma_bytes > 0u) ? (uintptr_t)ctx->hw_caps.dma_bytes : 16u;
    uint32_t  dirty_hw_lo = 0u;
    uint32_t  dirty_hw_hi = 0u;

    int32_t first_idx = -1;
    int32_t last_idx  = -1;
    for (uint32_t l = 0u; l < hdr->num_layers; ++l) {
        if (!is_noop_alias_layer(&ctx->layers[l])) {
            if (first_idx < 0) {
                first_idx = (int32_t)l;
            }
            last_idx = (int32_t)l;
        }
    }

    bool direct_in_cpu = false;
    bool direct_in_hw  = false;
    if (input_data != NULL && hdr->input_bytes > 0u && first_idx >= 0 &&
        !ranges_overlap(input_data, (size_t)hdr->input_bytes, ctx->arena, (size_t)hdr->arena_bytes)) {
        const litexnn_layer_desc_t *l0 = &ctx->layers[first_idx];
        size_t l0_in_bytes = (size_t)layer_total_in_rows(l0) * (size_t)l0->in_c;
        bool sole_consumer = (l0->in_arena_off == hdr->input_offset) &&
                             (l0->out_arena_off != hdr->input_offset) &&
                             (hdr->output_offset != hdr->input_offset) &&
                             ((l0->flags & LITEXNN_LAYER_FLAG_STRIDED_IN) == 0u) &&
                             (l0_in_bytes <= (size_t)hdr->input_bytes);
        if (sole_consumer && layer_uses_in2_tensor(l0) && l0->in2_arena_off == hdr->input_offset) {
            sole_consumer = false;
        }
        if (sole_consumer) {
            for (uint32_t li = (uint32_t)first_idx + 1u; li < hdr->num_layers; ++li) {
                const litexnn_layer_desc_t *lk = &ctx->layers[li];
                if (is_noop_alias_layer(lk)) {
                    continue;
                }
                if (lk->in_arena_off == hdr->input_offset ||
                    (layer_uses_in2_tensor(lk) && lk->in2_arena_off == hdr->input_offset)) {
                    sole_consumer = false;
                    break;
                }
            }
        }

        if (sole_consumer) {
            if ((l0->flags & LITEXNN_LAYER_FLAG_HW_ACCEL) == 0u ||
                ((l0->op_type == (uint8_t)LITEXNN_OP_GEMM || l0->op_type == (uint8_t)LITEXNN_OP_CONV2D) &&
                 (l0->flags & LITEXNN_LAYER_FLAG_IM2COL_NEEDED) != 0u)) {
                direct_in_cpu = true;
            } else if ((l0->op_type == (uint8_t)LITEXNN_OP_GEMM || l0->op_type == (uint8_t)LITEXNN_OP_CONV2D) &&
                       (l0->flags & LITEXNN_LAYER_FLAG_SPATIAL_IM2COL) == 0u &&
                       rt_aux_u16(l0) <= 1u) {
                uint32_t m_log0 = (uint32_t)l0->out_h * (uint32_t)l0->out_w;
                if (m_log0 == 0u || m_log0 > l0->m_padded) {
                    m_log0 = l0->m_padded;
                }
                if ((((uintptr_t)input_data & (dma_align - 1u)) == 0u) &&
                    ptr_is_dma_accessible(ctx, input_data) &&
                    l0->k_padded == l0->in_c &&
                    ((size_t)m_log0 * (size_t)l0->k_padded) <= (size_t)hdr->input_bytes) {
                    direct_in_hw = true;
                }
            }
        }
    }

    bool direct_out_cpu = false;
    bool direct_out_hw  = false;
    if (output_data != NULL && hdr->output_bytes > 0u && last_idx >= 0 &&
        !ranges_overlap(output_data, (size_t)hdr->output_bytes, ctx->arena, (size_t)hdr->arena_bytes)) {
        const litexnn_layer_desc_t *ll = &ctx->layers[last_idx];
        bool valid_last_out = (ll->out_arena_off == hdr->output_offset) &&
                              (ll->op_type != (uint8_t)LITEXNN_OP_CONCAT) &&
                              ((ll->flags & LITEXNN_LAYER_FLAG_STRIDED_OUT) == 0u) &&
                              (ll->in_arena_off != ll->out_arena_off) &&
                              (!layer_uses_in2_tensor(ll) || ll->in2_arena_off != ll->out_arena_off);
        if (valid_last_out) {
            for (uint32_t li = 0u; li < (uint32_t)last_idx; ++li) {
                const litexnn_layer_desc_t *lk = &ctx->layers[li];
                if (!is_noop_alias_layer(lk) && lk->out_arena_off == hdr->output_offset) {
                    valid_last_out = false;
                    break;
                }
            }
        }
        if (valid_last_out && (direct_in_cpu || direct_in_hw) &&
            ranges_overlap(
                input_data, (size_t)hdr->input_bytes,
                output_data, (size_t)hdr->output_bytes)) {
            valid_last_out = false;
        }
        if (valid_last_out) {
            size_t ll_out_bytes = (size_t)layer_total_out_rows(ll) * (size_t)ll->out_c;
            if ((ll->flags & LITEXNN_LAYER_FLAG_HW_ACCEL) == 0u) {
                if (ll_out_bytes == (size_t)hdr->output_bytes) {
                    direct_out_cpu = true;
                }
            } else if ((ll->op_type == (uint8_t)LITEXNN_OP_GEMM || ll->op_type == (uint8_t)LITEXNN_OP_CONV2D) &&
                       rt_aux_u16(ll) <= 1u) {
                uint32_t m_log_last = (uint32_t)ll->out_h * (uint32_t)ll->out_w;
                if (m_log_last == 0u || m_log_last > ll->m_padded) {
                    m_log_last = ll->m_padded;
                }
                if ((((uintptr_t)output_data & (dma_align - 1u)) == 0u) &&
                    ptr_is_dma_accessible(ctx, output_data) &&
                    ll->n_padded == ll->out_c &&
                    ((size_t)m_log_last * (size_t)ll->n_padded) == (size_t)hdr->output_bytes) {
                    direct_out_hw = true;
                }
            }
        }
    }

    if (input_data != NULL && hdr->input_bytes > 0u && !direct_in_cpu && !direct_in_hw) {
        if ((uintptr_t)input_data != (uintptr_t)(ctx->arena + hdr->input_offset)) {
            uint32_t t_io = litexnn_hal_read_cycles32();
            litexnn_memcpy(ctx->arena + hdr->input_offset, input_data, (size_t)hdr->input_bytes);
            ctx->last_stats.io_copy_cycles += (litexnn_hal_read_cycles32() - t_io);
        }
        mark_interval(
            &ctx->arena_dirty_cpu_lo,
            &ctx->arena_dirty_cpu_hi,
            hdr->input_offset,
            hdr->input_bytes
        );
    } else if (input_data == NULL && hdr->input_bytes > 0u) {
        mark_interval(
            &ctx->arena_dirty_cpu_lo,
            &ctx->arena_dirty_cpu_hi,
            hdr->input_offset,
            hdr->input_bytes
        );
    }

    for (uint32_t l = 0; l < hdr->num_layers; ++l) {
        const litexnn_layer_desc_t *layer = &ctx->layers[l];
        litexnn_layer_prof_t *lprof = (l < prof_cnt) ? &ctx->layer_prof[l] : NULL;
        if (layer->op_type == (uint8_t)LITEXNN_OP_NOP) {
            continue;
        }

        bool is_first = ((int32_t)l == first_idx);
        bool is_last  = ((int32_t)l == last_idx);
        uint32_t t_layer0 = litexnn_hal_read_cycles32();

        if ((layer->flags & LITEXNN_LAYER_FLAG_HW_ACCEL) != 0u) {
            if (layer->op_type == (uint8_t)LITEXNN_OP_GEMM ||
                layer->op_type == (uint8_t)LITEXNN_OP_CONV2D) {
                uint32_t m_logical = (uint32_t)layer->out_h * (uint32_t)layer->out_w;
                if (m_logical == 0u || m_logical > layer->m_padded) {
                    m_logical = layer->m_padded;
                }

                uint32_t groups = (layer->op_type == (uint8_t)LITEXNN_OP_CONV2D && rt_aux_u16(layer) > 1u)
                    ? (uint32_t)rt_aux_u16(layer)
                    : 1u;
                if (layer->out_c == 0u || (layer->out_c % groups) != 0u ||
                    layer->in_c  == 0u || (layer->in_c  % groups) != 0u ||
                    (layer->n_padded % groups) != 0u) {
                    return LITEXNN_ERR_BOUNDS;
                }

                uint32_t c_in_g      = (uint32_t)layer->in_c  / groups;
                uint32_t c_out_g     = (uint32_t)layer->out_c / groups;
                uint32_t n_pad_g     = (uint32_t)layer->n_padded / groups;
                uint32_t s1_str      = layer_src1_stride(ctx, layer);
                bool     im2col_need = ((layer->flags & LITEXNN_LAYER_FLAG_IM2COL_NEEDED) != 0u);
                bool     out_in_arena = !(is_last && direct_out_hw);

                const int8_t *raw_src = (is_first && (direct_in_cpu || direct_in_hw))
                    ? (const int8_t *)input_data
                    : (const int8_t *)(ctx->arena + layer->in_arena_off);

                if (is_first && direct_in_hw && !im2col_need) {
                    uint32_t t_s = litexnn_hal_read_cycles32();
                    litexnn_hal_sync_for_device(input_data, hdr->input_bytes);
                    uint32_t dt_s = litexnn_hal_read_cycles32() - t_s;
                    ctx->last_stats.cache_sync_cycles += dt_s;
                    ctx->last_stats.cache_sync_count  += 1u;
                    if (lprof != NULL) {
                        lprof->cache_sync_cycles += dt_s;
                    }
                }

                if (!out_in_arena) {
                    uint32_t t_s = litexnn_hal_read_cycles32();
                    litexnn_hal_sync_for_device(output_data, hdr->output_bytes);
                    uint32_t dt_s = litexnn_hal_read_cycles32() - t_s;
                    ctx->last_stats.cache_sync_cycles += dt_s;
                    ctx->last_stats.cache_sync_count  += 1u;
                    if (lprof != NULL) {
                        lprof->cache_sync_cycles += dt_s;
                    }
                }

                int8_t *out_ptr = !out_in_arena
                    ? (int8_t *)output_data
                    : (int8_t *)(ctx->arena + layer->out_arena_off);

                const uint8_t *lut_ptr = NULL;
                if ((layer->flags & LITEXNN_LAYER_FLAG_FUSED_LUT) != 0u) {
                    size_t epi_records_bytes = ((layer->flags & LITEXNN_LAYER_FLAG_PER_CHANNEL_REQ) != 0u)
                        ? ((size_t)layer->n_padded * sizeof(litexnn_channel_epilogue_t))
                        : sizeof(litexnn_channel_epilogue_t);
                    lut_ptr = ctx->epilogue_blob + layer->epilogue_pkg_off +
                              align_up_size(epi_records_bytes, LITEXNN_ALIGN_BYTES);
                }

                uint64_t hw_cyc_b4           = ctx->last_stats.hw_cycles;
                uint64_t hw_stall_b4         = ctx->last_stats.hw_stall_cycles;
                uint32_t tiles_b4            = ctx->last_stats.tile_dispatches;
                uint8_t  eng_lut_loaded_mask = 0u;
                uint8_t  k_pad_byte          = (((layer->flags & (LITEXNN_LAYER_FLAG_ASYM_WEIGHT_ZP |
                                                                  LITEXNN_LAYER_FLAG_GROUP_QUANT)) != 0u) ||
                                                (layer->in_dtype == (uint8_t)LITEXNN_DTYPE_UINT8))
                                               ? (uint8_t)layer->in_zp
                                               : 0u;

                for (uint32_t g = 0u; g < groups; ++g) {
                    const int8_t *act_group_ptr;
                    uint32_t      act_row_stride;

                    if (im2col_need) {
                        if (!(is_first && direct_in_cpu) && g == 0u) {
                            sync_arena_hw_to_cpu(ctx, &dirty_hw_lo, &dirty_hw_hi, lprof);
                        }
                        int8_t  *im_dst = (int8_t *)(ctx->arena + layer->in2_arena_off);
                        uint32_t t_im   = litexnn_hal_read_cycles32();
                        int rc;
                        if (layer->op_type == (uint8_t)LITEXNN_OP_CONV2D) {
                            rc = litexnn_im2col_nhwc_ex(layer, raw_src, s1_str, g, groups, im_dst);
                        } else {
                            rc = litexnn_pad_2d_ex(
                                m_logical,
                                layer->in_c,
                                s1_str,
                                layer->m_padded,
                                layer->k_padded,
                                k_pad_byte,
                                raw_src,
                                im_dst
                            );
                        }
                        uint32_t dt_im = litexnn_hal_read_cycles32() - t_im;
                        ctx->last_stats.im2col_cycles += dt_im;
                        if (lprof != NULL) {
                            lprof->im2col_cycles += dt_im;
                        }
                        if (rc != LITEXNN_OK) {
                            return rc;
                        }
                        mark_interval(
                            &ctx->arena_dirty_cpu_lo,
                            &ctx->arena_dirty_cpu_hi,
                            layer->in2_arena_off,
                            (uint32_t)layer->m_padded * (uint32_t)layer->k_padded
                        );
                        act_group_ptr  = im_dst;
                        act_row_stride = layer->k_padded;
                    } else {
                        uint32_t g_in_step = ((layer->flags & LITEXNN_LAYER_FLAG_SPATIAL_IM2COL) != 0u)
                            ? align_up_u32(c_in_g, ctx->hw_caps.tile_k)
                            : c_in_g;
                        act_group_ptr  = raw_src + ((size_t)g * g_in_step);
                        act_row_stride = s1_str;
                    }

                    bool act_in_arena = !(is_first && direct_in_hw) || im2col_need;
                    if (act_in_arena || out_in_arena) {
                        sync_arena_cpu_to_device(ctx, lprof);
                    }

                    size_t w_grp_bytes = (size_t)(n_pad_g / ctx->hw_caps.tile_n) *
                        gemm_ntile_weight_bytes(ctx, layer, layer->k_padded);
                    const int8_t  *w_group_ptr   = ctx->weights_blob + layer->weight_pkg_off +
                        ((size_t)g * w_grp_bytes);
                    const uint8_t *epi_group_ptr = ctx->epilogue_blob + layer->epilogue_pkg_off +
                        (((layer->flags & LITEXNN_LAYER_FLAG_PER_CHANNEL_REQ) != 0u)
                         ? ((size_t)g * n_pad_g * sizeof(litexnn_channel_epilogue_t))
                         : 0u);
                    int8_t *out_group_ptr = out_ptr + ((size_t)g * n_pad_g);

                    uint32_t t_hw = litexnn_hal_read_cycles32();
                    int rc = run_hw_gemm_group(
                        ctx,
                        layer,
                        act_group_ptr,
                        act_row_stride,
                        w_group_ptr,
                        epi_group_ptr,
                        lut_ptr,
                        out_group_ptr,
                        layer->n_padded,
                        n_pad_g,
                        &eng_lut_loaded_mask
                    );
                    uint32_t dt_hw = litexnn_hal_read_cycles32() - t_hw;
                    ctx->last_stats.hw_wall_cycles += dt_hw;
                    if (rc != LITEXNN_OK) {
                        return rc;
                    }
                }

                if (lprof != NULL) {
                    lprof->hw_cycles       = (uint32_t)(ctx->last_stats.hw_cycles - hw_cyc_b4);
                    lprof->hw_stall_cycles = (uint32_t)(ctx->last_stats.hw_stall_cycles - hw_stall_b4);
                    lprof->tile_dispatches = ctx->last_stats.tile_dispatches - tiles_b4;
                }
                ctx->last_stats.hw_layers += 1u;

                if (!out_in_arena) {
                    uint32_t t_s = litexnn_hal_read_cycles32();
                    litexnn_hal_sync_for_cpu(output_data, hdr->output_bytes);
                    uint32_t dt_s = litexnn_hal_read_cycles32() - t_s;
                    ctx->last_stats.cache_sync_cycles += dt_s;
                    ctx->last_stats.cache_sync_count  += 1u;
                    if (lprof != NULL) {
                        lprof->cache_sync_cycles += dt_s;
                    }
                } else {
                    mark_interval(
                        &dirty_hw_lo,
                        &dirty_hw_hi,
                        layer->out_arena_off,
                        m_logical * (uint32_t)layer->n_padded
                    );
                }

                uint32_t m_rows  = (uint32_t)layer->out_h * (uint32_t)layer->out_w;
                uint32_t dst_str = layer_dst_stride(ctx, layer);
                if (groups > 1u && n_pad_g > c_out_g) {
                    sync_arena_hw_to_cpu(ctx, &dirty_hw_lo, &dirty_hw_hi, lprof);
                    uint32_t t_cp = litexnn_hal_read_cycles32();
                    int8_t  *obuf = (int8_t *)(ctx->arena + layer->out_arena_off);
                    for (uint32_t m = 0u; m < m_rows; ++m) {
                        for (uint32_t g = 0u; g < groups; ++g) {
                            int8_t       *d_p = obuf + ((size_t)m * dst_str) + ((size_t)g * c_out_g);
                            const int8_t *s_p = obuf + ((size_t)m * layer->n_padded) + ((size_t)g * n_pad_g);
                            if (d_p != s_p) {
                                litexnn_memmove(d_p, s_p, (size_t)c_out_g);
                            }
                        }
                    }
                    uint32_t dt_cp = litexnn_hal_read_cycles32() - t_cp;
                    ctx->last_stats.compact_cycles += dt_cp;
                    if (lprof != NULL) {
                        lprof->compact_cycles += dt_cp;
                    }
                    mark_interval(
                        &ctx->arena_dirty_cpu_lo,
                        &ctx->arena_dirty_cpu_hi,
                        layer->out_arena_off,
                        m_rows * dst_str
                    );
                } else if ((layer->flags & LITEXNN_LAYER_FLAG_STRIDED_OUT) == 0u &&
                           layer->n_padded > layer->out_c &&
                           m_rows > 1u) {
                    sync_arena_hw_to_cpu(ctx, &dirty_hw_lo, &dirty_hw_hi, lprof);
                    uint32_t t_cp = litexnn_hal_read_cycles32();
                    litexnn_compact_rows_inplace(
                        (int8_t *)(ctx->arena + layer->out_arena_off),
                        m_rows,
                        layer->n_padded,
                        layer->out_c
                    );
                    uint32_t dt_cp = litexnn_hal_read_cycles32() - t_cp;
                    ctx->last_stats.compact_cycles += dt_cp;
                    if (lprof != NULL) {
                        lprof->compact_cycles += dt_cp;
                    }
                    mark_interval(
                        &ctx->arena_dirty_cpu_lo,
                        &ctx->arena_dirty_cpu_hi,
                        layer->out_arena_off,
                        m_rows * (uint32_t)layer->out_c
                    );
                }
            } else if (layer->op_type == (uint8_t)LITEXNN_OP_DEPTHWISE_CONV2D ||
                       layer->op_type == (uint8_t)LITEXNN_OP_MAXPOOL2D ||
                       layer->op_type == (uint8_t)LITEXNN_OP_AVGPOOL2D ||
                       layer->op_type == (uint8_t)LITEXNN_OP_GLOBAL_AVGPOOL2D) {
                sync_arena_cpu_to_device(ctx, lprof);

                const int8_t *src1_ptr = (const int8_t *)(ctx->arena + layer->in_arena_off);
                int8_t       *out_ptr  = (int8_t *)(ctx->arena + layer->out_arena_off);

                uint64_t hw_cyc_b4   = ctx->last_stats.hw_cycles;
                uint64_t hw_stall_b4 = ctx->last_stats.hw_stall_cycles;
                uint32_t tiles_b4    = ctx->last_stats.tile_dispatches;
                uint32_t t_hw        = litexnn_hal_read_cycles32();
                int rc = run_hw_spatial2d_layer(ctx, layer, src1_ptr, out_ptr);
                uint32_t dt_hw = litexnn_hal_read_cycles32() - t_hw;
                ctx->last_stats.hw_wall_cycles += dt_hw;
                if (lprof != NULL) {
                    lprof->hw_cycles       = (uint32_t)(ctx->last_stats.hw_cycles - hw_cyc_b4);
                    lprof->hw_stall_cycles = (uint32_t)(ctx->last_stats.hw_stall_cycles - hw_stall_b4);
                    lprof->tile_dispatches = ctx->last_stats.tile_dispatches - tiles_b4;
                }
                if (rc != LITEXNN_OK) {
                    return rc;
                }
                ctx->last_stats.hw_layers += 1u;

                uint32_t m_rows    = (uint32_t)layer->out_h * (uint32_t)layer->out_w;
                uint32_t m_eff     = (m_rows > 0u && m_rows <= layer->m_padded) ? m_rows : (uint32_t)layer->m_padded;
                uint32_t dma_bytes = (ctx->hw_caps.dma_bytes > 0u) ? (uint32_t)ctx->hw_caps.dma_bytes : 16u;
                uint32_t dirty_len = align_up_u32(m_eff * (uint32_t)layer->n_padded, dma_bytes);
                mark_interval(&dirty_hw_lo, &dirty_hw_hi, layer->out_arena_off, dirty_len);

                if ((layer->flags & LITEXNN_LAYER_FLAG_STRIDED_OUT) == 0u &&
                    layer->n_padded > layer->out_c &&
                    m_rows > 1u) {
                    sync_arena_hw_to_cpu(ctx, &dirty_hw_lo, &dirty_hw_hi, lprof);
                    uint32_t t_cp = litexnn_hal_read_cycles32();
                    litexnn_compact_rows_inplace(
                        out_ptr,
                        m_rows,
                        layer->n_padded,
                        layer->out_c
                    );
                    uint32_t dt_cp = litexnn_hal_read_cycles32() - t_cp;
                    ctx->last_stats.compact_cycles += dt_cp;
                    if (lprof != NULL) {
                        lprof->compact_cycles += dt_cp;
                    }
                    mark_interval(
                        &ctx->arena_dirty_cpu_lo,
                        &ctx->arena_dirty_cpu_hi,
                        layer->out_arena_off,
                        m_rows * (uint32_t)layer->out_c
                    );
                }
            } else if (layer->op_type == (uint8_t)LITEXNN_OP_BATCHED_MATMUL ||
                       layer->op_type == (uint8_t)LITEXNN_OP_TRANSPOSE_2D ||
                       layer->op_type == (uint8_t)LITEXNN_OP_LAYERNORM ||
                       layer->op_type == (uint8_t)LITEXNN_OP_RMSNORM ||
                       layer->op_type == (uint8_t)LITEXNN_OP_SOFTMAX) {
                sync_arena_cpu_to_device(ctx, lprof);

                const int8_t *src1_ptr = (const int8_t *)(ctx->arena + layer->in_arena_off);
                int8_t       *out_ptr  = (int8_t *)(ctx->arena + layer->out_arena_off);

                uint64_t hw_cyc_b4     = ctx->last_stats.hw_cycles;
                uint64_t hw_stall_b4   = ctx->last_stats.hw_stall_cycles;
                uint32_t tiles_b4      = ctx->last_stats.tile_dispatches;
                uint32_t hw_dirty_len  = 0u;
                uint32_t hw_out_stride = 0u;
                uint32_t t_hw          = litexnn_hal_read_cycles32();
                int rc;
                if (layer->op_type == (uint8_t)LITEXNN_OP_BATCHED_MATMUL) {
                    rc = run_hw_bmm_layer(ctx, layer, src1_ptr, out_ptr, &hw_dirty_len, &hw_out_stride);
                } else if (layer->op_type == (uint8_t)LITEXNN_OP_TRANSPOSE_2D) {
                    rc = run_hw_transpose_layer(ctx, layer, src1_ptr, out_ptr, &hw_dirty_len, &hw_out_stride);
                } else {
                    rc = run_hw_norm_or_softmax_layer(ctx, layer, src1_ptr, out_ptr, &hw_dirty_len, &hw_out_stride);
                }
                uint32_t dt_hw = litexnn_hal_read_cycles32() - t_hw;
                ctx->last_stats.hw_wall_cycles += dt_hw;
                if (lprof != NULL) {
                    lprof->hw_cycles       = (uint32_t)(ctx->last_stats.hw_cycles - hw_cyc_b4);
                    lprof->hw_stall_cycles = (uint32_t)(ctx->last_stats.hw_stall_cycles - hw_stall_b4);
                    lprof->tile_dispatches = ctx->last_stats.tile_dispatches - tiles_b4;
                }
                if (rc != LITEXNN_OK) {
                    return rc;
                }
                ctx->last_stats.hw_layers += 1u;

                mark_interval(&dirty_hw_lo, &dirty_hw_hi, layer->out_arena_off, hw_dirty_len);

                uint32_t out_rows = layer_total_out_rows(layer);
                if ((layer->flags & LITEXNN_LAYER_FLAG_STRIDED_OUT) == 0u &&
                    hw_out_stride > (uint32_t)layer->out_c &&
                    out_rows > 1u) {
                    sync_arena_hw_to_cpu(ctx, &dirty_hw_lo, &dirty_hw_hi, lprof);
                    uint32_t t_cp = litexnn_hal_read_cycles32();
                    litexnn_compact_rows_inplace(
                        out_ptr,
                        out_rows,
                        hw_out_stride,
                        layer->out_c
                    );
                    uint32_t dt_cp = litexnn_hal_read_cycles32() - t_cp;
                    ctx->last_stats.compact_cycles += dt_cp;
                    if (lprof != NULL) {
                        lprof->compact_cycles += dt_cp;
                    }
                    mark_interval(
                        &ctx->arena_dirty_cpu_lo,
                        &ctx->arena_dirty_cpu_hi,
                        layer->out_arena_off,
                        out_rows * (uint32_t)layer->out_c
                    );
                }
            } else {
                sync_arena_cpu_to_device(ctx, lprof);

                const int8_t *src1_ptr = (const int8_t *)(ctx->arena + layer->in_arena_off);
                int8_t       *out_ptr  = (int8_t *)(ctx->arena + layer->out_arena_off);

                uint64_t hw_cyc_b4   = ctx->last_stats.hw_cycles;
                uint64_t hw_stall_b4 = ctx->last_stats.hw_stall_cycles;
                uint32_t tiles_b4    = ctx->last_stats.tile_dispatches;
                uint32_t t_hw        = litexnn_hal_read_cycles32();
                int rc = run_hw_pointwise_or_dma_layer(ctx, layer, src1_ptr, out_ptr);
                uint32_t dt_hw = litexnn_hal_read_cycles32() - t_hw;
                ctx->last_stats.hw_wall_cycles += dt_hw;
                if (lprof != NULL) {
                    lprof->hw_cycles       = (uint32_t)(ctx->last_stats.hw_cycles - hw_cyc_b4);
                    lprof->hw_stall_cycles = (uint32_t)(ctx->last_stats.hw_stall_cycles - hw_stall_b4);
                    lprof->tile_dispatches = ctx->last_stats.tile_dispatches - tiles_b4;
                }
                if (rc != LITEXNN_OK) {
                    return rc;
                }
                ctx->last_stats.hw_layers += 1u;

                uint32_t m_rows    = layer_total_out_rows(layer);
                uint32_t dst_str   = layer_dst_stride(ctx, layer);
                uint32_t dma_bytes = (ctx->hw_caps.dma_bytes > 0u) ? (uint32_t)ctx->hw_caps.dma_bytes : 16u;
                uint32_t dirty_len = align_up_u32(m_rows * dst_str, dma_bytes);
                mark_interval(&dirty_hw_lo, &dirty_hw_hi, layer->out_arena_off, dirty_len);
            }
        } else {
            if (layer->op_type == (uint8_t)LITEXNN_OP_FLATTEN_RESHAPE &&
                (layer->flags & LITEXNN_LAYER_FLAG_IN_PLACE_ALIAS) != 0u &&
                layer->in_arena_off == layer->out_arena_off) {
                ctx->last_stats.cpu_layers += 1u;
                continue;
            }

            const int8_t *src_ovr = (is_first && direct_in_cpu)
                ? (const int8_t *)input_data
                : NULL;
            int8_t *dst_ovr = (is_last && direct_out_cpu)
                ? (int8_t *)output_data
                : NULL;

            if (src_ovr == NULL || layer_uses_in2_tensor(layer) ||
                layer->op_type == (uint8_t)LITEXNN_OP_CONCAT) {
                sync_arena_hw_to_cpu(ctx, &dirty_hw_lo, &dirty_hw_hi, lprof);
            }

            uint32_t t_op = litexnn_hal_read_cycles32();
            int rc = run_cpu_layer(ctx, layer, src_ovr, dst_ovr);
            uint32_t dt_op = litexnn_hal_read_cycles32() - t_op;
            ctx->last_stats.cpu_op_cycles += dt_op;
            if (lprof != NULL) {
                lprof->cpu_op_cycles += dt_op;
            }
            if (rc != LITEXNN_OK) {
                return rc;
            }
            if (dst_ovr == NULL) {
                uint32_t m_rows  = layer_total_out_rows(layer);
                uint32_t dst_str = layer_dst_stride(ctx, layer);
                mark_interval(
                    &ctx->arena_dirty_cpu_lo,
                    &ctx->arena_dirty_cpu_hi,
                    layer->out_arena_off,
                    m_rows * dst_str
                );
            }
            ctx->last_stats.cpu_layers += 1u;
        }

        if (lprof != NULL) {
            lprof->total_cycles = litexnn_hal_read_cycles32() - t_layer0;
        }
    }

    if (output_data != NULL && hdr->output_bytes > 0u && !direct_out_cpu && !direct_out_hw) {
        sync_arena_hw_to_cpu(ctx, &dirty_hw_lo, &dirty_hw_hi, NULL);
        if ((uintptr_t)output_data != (uintptr_t)(ctx->arena + hdr->output_offset)) {
            uint32_t t_io = litexnn_hal_read_cycles32();
            litexnn_memcpy(output_data, ctx->arena + hdr->output_offset, (size_t)hdr->output_bytes);
            ctx->last_stats.io_copy_cycles += (litexnn_hal_read_cycles32() - t_io);
        }
    } else if (output_data == NULL && hdr->output_bytes > 0u) {
        sync_arena_hw_to_cpu(ctx, &dirty_hw_lo, &dirty_hw_hi, NULL);
    }

    ctx->last_stats.total_cycles    = litexnn_hal_read_cycles32() - t_run0;
    ctx->last_stats.profiled_layers = prof_cnt;
    return LITEXNN_OK;
}

void litexnn_get_last_stats(const litexnn_context_t *ctx, litexnn_run_stats_t *stats_out)
{
    if (ctx != NULL && stats_out != NULL) {
        *stats_out = ctx->last_stats;
    }
}
