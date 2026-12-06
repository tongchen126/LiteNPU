/*
 * This file is part of LiteXNN.
 *
 * Copyright (c) 2026 LiteXNN Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Hardware tile-descriptor setup & layer-family dispatchers for `TileEngine` (Unit U6).
 */

#include "litexnn_runtime_internal.h"

#define LITEXNN_MAX_STREAM_ROWS_PER_OP 32768u

/* Shared Tile-Descriptor & Streaming Dispatch Helpers ------------------------------------------ */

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

static inline void init_tile_quant_fields(
    litexnn_tile_desc_t        *tdesc,
    const litexnn_layer_desc_t *layer,
    uint8_t                     op_mode,
    uint8_t                     w_dtype,
    uint8_t                     out_dtype)
{
    tdesc->op_mode   = op_mode;
    tdesc->in_dtype  = layer->in_dtype;
    tdesc->w_dtype   = w_dtype;
    tdesc->out_dtype = out_dtype;
    tdesc->out_zp    = layer->out_zp;
    tdesc->clamp_min = rt_pack_clamp_byte(layer->clamp_min, out_dtype);
    tdesc->clamp_max = rt_pack_clamp_byte(layer->clamp_max, out_dtype);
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

static inline int run_flat_1d_stream_op(
    litexnn_context_t   *ctx,
    litexnn_tile_desc_t *tdesc,
    const int8_t        *src1_ptr,
    const int8_t        *src2_ptr,
    int8_t              *out_ptr,
    uint32_t             total_bytes,
    uint32_t             window_cfg)
{
    tdesc->in_base        = src1_ptr;
    tdesc->in2_base       = src2_ptr;
    tdesc->out_base       = out_ptr;
    tdesc->in_row_stride  = total_bytes;
    tdesc->in2_stride     = (src2_ptr != NULL) ? total_bytes : tdesc->in2_stride;
    tdesc->out_row_stride = total_bytes;
    tdesc->k_len          = total_bytes;
    tdesc->spatial_cfg    = 1u;
    tdesc->window_cfg     = window_cfg;
    return run_single_hal_op(ctx, 0u, tdesc);
}

static int run_chunked_2d_rows_op(
    litexnn_context_t   *ctx,
    litexnn_tile_desc_t *tdesc,
    uint32_t             m_rows,
    const int8_t        *src1_base,
    uint32_t             s1_str,
    const int8_t        *src2_base,
    uint32_t             s2_str,
    bool                 bcast_src2,
    int8_t              *out_base,
    uint32_t             dst_str,
    uint32_t             row_bytes,
    uint32_t             base_window_cfg,
    bool                 reuse_lut_after_first)
{
    tdesc->in_row_stride  = s1_str;
    tdesc->out_row_stride = dst_str;
    tdesc->k_len          = row_bytes;
    if (src2_base != NULL) {
        tdesc->in2_stride = s2_str;
    }

    for (uint32_t r0 = 0u; r0 < m_rows; r0 += LITEXNN_MAX_STREAM_ROWS_PER_OP) {
        uint32_t r_chunk = ((m_rows - r0) > LITEXNN_MAX_STREAM_ROWS_PER_OP)
            ? LITEXNN_MAX_STREAM_ROWS_PER_OP
            : (m_rows - r0);
        tdesc->in_base  = src1_base + ((size_t)r0 * s1_str);
        tdesc->out_base = out_base  + ((size_t)r0 * dst_str);
        if (src2_base != NULL) {
            tdesc->in2_base = src2_base + (bcast_src2 ? 0u : ((size_t)r0 * s2_str));
        }
        tdesc->spatial_cfg = r_chunk;
        tdesc->window_cfg  = base_window_cfg |
            ((r0 > 0u && reuse_lut_after_first) ? LITEXNN_WINDOW_REUSE_LUT : 0u);
        int rc = run_single_hal_op(ctx, 0u, tdesc);
        if (rc != LITEXNN_OK) {
            return rc;
        }
    }
    return LITEXNN_OK;
}

/* 1. Matrix / Conv GEMM Group Dispatcher ------------------------------------------------------- */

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
        uint32_t grp_kt_sh = rt_u32_log2_pow2(grp_sz / tk);
        grp_win_b = LITEXNN_WINDOW_GRP_KT_SHIFT(grp_kt_sh);
    }

    size_t  nt_w_bytes = rt_gemm_ntile_weight_bytes(ctx, layer, k_padded);
    uint8_t engine_id  = (uint8_t)(((m_tiles >= n_tiles) ? mt : nt) % num_eng);

    const uint8_t *epi_ptr = epi_group_ptr +
        ((per_ch != 0u) ? ((size_t)nt * tn * sizeof(litexnn_channel_epilogue_t)) : 0u);
    int8_t *out_ptr = out_group_ptr +
        ((size_t)(mt * tm) * out_row_stride) + (size_t)(nt * tn);

    if (sp_im2col != 0u) {
        uint32_t kh     = (uint32_t)((layer->kernel_packed >> 12) & 0x0Fu);
        uint32_t kw     = (uint32_t)((layer->kernel_packed >> 8)  & 0x0Fu);
        uint32_t taps   = kh * kw;
        uint32_t c_blks = (taps > 0u && tk > 0u) ? ((k_padded / taps) / tk) : 0u;
        uint32_t m0     = mt * tm;
        uint32_t out_w  = (layer->out_w > 0u) ? (uint32_t)layer->out_w : 1u;
        uint32_t oh0    = m0 / out_w;
        uint32_t ow0    = m0 % out_w;

        litexnn_tile_desc_t tdesc;
        litexnn_memset(&tdesc, 0, sizeof(tdesc));
        init_tile_quant_fields(&tdesc, layer, (uint8_t)LITEXNN_HW_OP_GEMM, layer->w_dtype, pre_dt);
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
        tdesc.accum_init     = 1u;
        tdesc.accum_out      = 1u;
        tdesc.per_channel    = per_ch;
        tdesc.fused_lut      = fused_l;
        tdesc.asym_w_zp      = asym_wzp;
        tdesc.modifier_flag  = grp_quant;
        tdesc.spatial_im2col = 1u;
        tdesc.m_valid        = m_valid;
        return run_single_hal_op(ctx, engine_id, &tdesc);
    }

    for (uint32_t k_off = 0u; k_off < k_padded; k_off += k_step_max) {
        uint32_t k_rem   = k_padded - k_off;
        uint32_t k_chunk = (k_rem > k_step_max) ? k_step_max : k_rem;
        uint8_t  is_out  = ((k_off + k_chunk) >= k_padded) ? 1u : 0u;
        size_t   k_w_off = rt_gemm_ntile_weight_bytes(ctx, layer, k_off);

        litexnn_tile_desc_t tdesc;
        litexnn_memset(&tdesc, 0, sizeof(tdesc));
        init_tile_quant_fields(&tdesc, layer, (uint8_t)LITEXNN_HW_OP_GEMM, layer->w_dtype, pre_dt);
        tdesc.in_base        = act_base_ptr + ((size_t)(mt * tm) * act_row_stride) + (size_t)k_off;
        tdesc.weight_base    = w_group_ptr + ((size_t)nt * nt_w_bytes) + k_w_off;
        tdesc.epi_base       = epi_ptr;
        tdesc.out_base       = out_ptr;
        tdesc.lut_base       = lut_ptr;
        tdesc.in_row_stride  = act_row_stride;
        tdesc.out_row_stride = out_row_stride;
        tdesc.k_len          = k_chunk;
        tdesc.window_cfg     = grp_win_b;
        tdesc.accum_init     = (k_off == 0u) ? 1u : 0u;
        tdesc.accum_out      = is_out;
        tdesc.per_channel    = per_ch;
        tdesc.fused_lut      = fused_l;
        tdesc.asym_w_zp      = asym_wzp;
        tdesc.modifier_flag  = grp_quant;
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

    uint32_t outer_lim = (m_tiles >= n_tiles) ? n_tiles : m_tiles;
    uint32_t inner_lim = (m_tiles >= n_tiles) ? m_tiles : n_tiles;
    for (uint32_t outer = 0u; outer < outer_lim; ++outer) {
        for (uint32_t inner = 0u; inner < inner_lim; ++inner) {
            uint32_t mt    = (m_tiles >= n_tiles) ? inner : outer;
            uint32_t nt    = (m_tiles >= n_tiles) ? outer : inner;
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
    return LITEXNN_OK;
}

/* 2. Spatial2D (`DW_CONV`, `MAXPOOL`, `AVGPOOL`, `GLOBAL_AVGPOOL`) Dispatcher ------------------ */

int litexnn_hw_run_spatial2d_layer(
    litexnn_context_t          *ctx,
    const litexnn_layer_desc_t *layer,
    const int8_t               *src_ptr,
    int8_t                     *out_ptr)
{
    uint32_t tm        = ctx->hw_caps.tile_m;
    uint32_t tn        = ctx->hw_caps.tile_n;
    uint32_t s1_str    = rt_layer_src1_stride(ctx, layer);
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

    uint8_t  hw_op = (uint8_t)LITEXNN_HW_OP_DW_CONV;
    uint8_t  aux_b = 0u;
    uint32_t taps  = 1u;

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
        hw_op  = (uint8_t)LITEXNN_HW_OP_AVGPOOL;
        aux_b |= LITEXNN_SPATIAL_AUX_GLOBAL_POOL;
    }

    bool bypass_epi              = ((aux_b & LITEXNN_SPATIAL_AUX_POOL_BYPASS) != 0u);
    const uint8_t *epi_base_blob = bypass_epi ? NULL : (ctx->epilogue_blob + layer->epilogue_pkg_off);
    const uint8_t *lut_ptr       = NULL;
    if (fused_l != 0u) {
        size_t epi_rec_b = bypass_epi
            ? 0u
            : ((per_ch != 0u)
               ? ((size_t)layer->n_padded * sizeof(litexnn_channel_epilogue_t))
               : sizeof(litexnn_channel_epilogue_t));
        lut_ptr = ctx->epilogue_blob + layer->epilogue_pkg_off +
                  rt_align_up_size(epi_rec_b, LITEXNN_ALIGN_BYTES);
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
            init_tile_quant_fields(&tdesc, layer, hw_op, layer->w_dtype, pre_dt);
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
            tdesc.accum_init     = 1u;
            tdesc.accum_out      = 1u;
            tdesc.per_channel    = per_ch;
            tdesc.fused_lut      = fused_l;
            tdesc.asym_w_zp      = asym_wz;
            tdesc.m_valid        = m_val;

            int rc = run_single_hal_op(ctx, 0u, &tdesc);
            if (rc != LITEXNN_OK) {
                return rc;
            }
        }
    }
    return LITEXNN_OK;
}

/* 3. Pointwise (`ADD`, `MUL`, `LUT_ACT`) & 2D DMA (`CONCAT`, `SLICE`, `PAD`, `RESIZE`) -------- */

int litexnn_hw_run_pointwise_or_dma_layer(
    litexnn_context_t          *ctx,
    const litexnn_layer_desc_t *layer,
    const int8_t               *src1_ptr,
    int8_t                     *out_ptr)
{
    uint32_t dma_bytes = (ctx->hw_caps.dma_bytes > 0u) ? (uint32_t)ctx->hw_caps.dma_bytes : 16u;
    uint32_t m_rows    = (uint32_t)layer->out_h * (uint32_t)layer->out_w;
    uint32_t s1_str    = rt_layer_src1_stride(ctx, layer);
    uint32_t dst_str   = rt_layer_dst_stride(ctx, layer);

    litexnn_tile_desc_t tdesc;
    litexnn_memset(&tdesc, 0, sizeof(tdesc));

    if (layer->op_type == (uint8_t)LITEXNN_OP_ELEMWISE_ADD ||
        layer->op_type == (uint8_t)LITEXNN_OP_ELEMWISE_MUL) {
        const int8_t  *src2_ptr = (const int8_t *)(ctx->arena + layer->in2_arena_off);
        const uint8_t *epi_ptr  = ctx->epilogue_blob + layer->epilogue_pkg_off;
        uint32_t       s2_str   = rt_layer_src2_stride(ctx, layer);
        uint8_t        pre_dt   = rt_pre_lut_dtype_code(layer);
        bool           bcast    = ((layer->flags & LITEXNN_LAYER_FLAG_BROADCAST_IN2) != 0u);
        bool           flat     = ((layer->reserved5 & LITEXNN_SUBFLAG_FLAT_STREAM) != 0u) ||
                                  (!bcast &&
                                   (layer->flags & (LITEXNN_LAYER_FLAG_STRIDED_IN | LITEXNN_LAYER_FLAG_STRIDED_OUT)) == 0u &&
                                   (layer->reserved5 & LITEXNN_SUBFLAG_STRIDED_IN2) == 0u &&
                                   (layer->out_c % dma_bytes) != 0u);
        uint8_t hw_op = (layer->op_type == (uint8_t)LITEXNN_OP_ELEMWISE_ADD)
            ? (uint8_t)LITEXNN_HW_OP_ELEMWISE_ADD
            : (uint8_t)LITEXNN_HW_OP_ELEMWISE_MUL;

        init_tile_quant_fields(&tdesc, layer, hw_op, rt_in2_dtype_code(layer), pre_dt);
        tdesc.epi_base      = epi_ptr;
        tdesc.lut_base      = ((layer->flags & LITEXNN_LAYER_FLAG_FUSED_LUT) != 0u) ? (epi_ptr + 64u) : NULL;
        tdesc.fused_lut     = ((layer->flags & LITEXNN_LAYER_FLAG_FUSED_LUT) != 0u) ? 1u : 0u;
        tdesc.modifier_flag = bcast ? 1u : 0u;
        tdesc.pad_zp_cfg    = ((uint32_t)(uint8_t)layer->in_zp) | (((uint32_t)layer->reserved2) << 8);

        if (flat) {
            uint32_t total_aligned = rt_align_up_u32(m_rows * (uint32_t)layer->out_c, dma_bytes);
            return run_flat_1d_stream_op(ctx, &tdesc, src1_ptr, src2_ptr, out_ptr, total_aligned, 0u);
        }
        return run_chunked_2d_rows_op(
            ctx, &tdesc, m_rows, src1_ptr, s1_str, src2_ptr, s2_str, bcast,
            out_ptr, dst_str, rt_align_up_u32((uint32_t)layer->out_c, dma_bytes),
            0u, (tdesc.fused_lut != 0u)
        );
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
            uint32_t total_aligned = rt_align_up_u32(m_rows * (uint32_t)layer->out_c, dma_bytes);
            return run_flat_1d_stream_op(ctx, &tdesc, src1_ptr, NULL, out_ptr, total_aligned, 0u);
        }
        return run_chunked_2d_rows_op(
            ctx, &tdesc, m_rows, src1_ptr, s1_str, NULL, 0u, false,
            out_ptr, dst_str, rt_align_up_u32((uint32_t)layer->out_c, dma_bytes),
            0u, true
        );
    }

    if (layer->op_type == (uint8_t)LITEXNN_OP_CONCAT) {
        uint32_t       offset   = (uint32_t)rt_aux_u16(layer);
        bool           use_lut  = ((layer->flags & LITEXNN_LAYER_FLAG_FUSED_LUT) != 0u);
        const uint8_t *lut_ptr  = use_lut ? (ctx->epilogue_blob + layer->epilogue_pkg_off) : NULL;
        uint32_t       base_win = use_lut ? 0u : (uint32_t)LITEXNN_DMA_OP_COPY_2D;

        tdesc.op_mode  = use_lut ? (uint8_t)LITEXNN_HW_OP_LUT_ACT : (uint8_t)LITEXNN_HW_OP_DMA_2D_OP;
        tdesc.lut_base = lut_ptr;
        tdesc.epi_base = lut_ptr;

        if ((layer->reserved5 & LITEXNN_SUBFLAG_AXIS_H) != 0u) {
            uint32_t in_rows   = (uint32_t)layer->in_h * (uint32_t)layer->in_w;
            uint32_t row_off   = offset * (uint32_t)layer->out_w;
            int8_t  *dst_start = out_ptr + ((size_t)row_off * dst_str);
            if (s1_str == dst_str && s1_str == (uint32_t)layer->in_c &&
                ((in_rows * s1_str) % dma_bytes) == 0u) {
                return run_flat_1d_stream_op(ctx, &tdesc, src1_ptr, NULL, dst_start, in_rows * s1_str, base_win);
            }
            return run_chunked_2d_rows_op(
                ctx, &tdesc, in_rows, src1_ptr, s1_str, NULL, 0u, false,
                dst_start, dst_str, rt_align_up_u32((uint32_t)layer->in_c, dma_bytes),
                base_win, use_lut
            );
        }

        if ((layer->reserved5 & LITEXNN_SUBFLAG_AXIS_W) != 0u) {
            uint32_t row_bytes    = (uint32_t)layer->in_w * s1_str;
            tdesc.in_base         = src1_ptr;
            tdesc.out_base        = out_ptr + ((size_t)offset * dst_str);
            tdesc.in_row_stride   = row_bytes;
            tdesc.out_row_stride  = (uint32_t)layer->out_w * dst_str;
            tdesc.k_len           = row_bytes;
            tdesc.spatial_cfg     = (uint32_t)layer->in_h;
            tdesc.window_cfg      = base_win;
            return run_single_hal_op(ctx, 0u, &tdesc);
        }

        return run_chunked_2d_rows_op(
            ctx, &tdesc, m_rows, src1_ptr, s1_str, NULL, 0u, false,
            out_ptr + offset, dst_str, rt_align_up_u32((uint32_t)layer->in_c, dma_bytes),
            base_win, use_lut
        );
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
            uint32_t row_bytes   = (uint32_t)layer->out_w * dst_str;
            tdesc.in_base        = src1_ptr + (((size_t)start_h * layer->in_w + start_w) * s1_str);
            tdesc.out_base       = out_ptr;
            tdesc.in_row_stride  = (uint32_t)layer->in_w * s1_str;
            tdesc.out_row_stride = row_bytes;
            tdesc.k_len          = row_bytes;
            tdesc.spatial_cfg    = (uint32_t)layer->out_h;
            return run_single_hal_op(ctx, 0u, &tdesc);
        }

        return run_chunked_2d_rows_op(
            ctx, &tdesc, m_rows, src1_ptr + start_c, s1_str, NULL, 0u, false,
            out_ptr, dst_str, rt_align_up_u32((uint32_t)layer->out_c, dma_bytes),
            (uint32_t)LITEXNN_DMA_OP_COPY_2D, false
        );
    }

    if (layer->op_type == (uint8_t)LITEXNN_OP_PAD) {
        uint32_t pad_t     = (layer->pads_packed >> 24) & 0xFFu;
        uint32_t pad_l     = (layer->pads_packed >> 16) & 0xFFu;
        uint32_t out_row_b = (uint32_t)layer->out_w * dst_str;

        /* Pass 1: Constant fill entire output tensor with `pad_byte = layer->reserved2` */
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

/* 4. Transformer (`BMM_DYN`, `TRANSPOSE_2D`, `LAYERNORM`, `RMSNORM`, `ROW_SOFTMAX`) ------------ */

int litexnn_hw_run_bmm_layer(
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
    rt_layer_bmm_dims(layer, &batch, &m_per_b);

    uint32_t k_cols   = (uint32_t)layer->in_c;
    uint32_t n_cols   = (uint32_t)layer->out_c;
    uint32_t k_padded = (uint32_t)layer->k_padded;
    uint32_t n_padded = (uint32_t)layer->n_padded;
    uint32_t s1_str   = rt_layer_src1_stride(ctx, layer);
    uint32_t s2_str   = rt_layer_src2_stride(ctx, layer);
    uint32_t b_rows   = rt_layer_bmm_src2_rows_per_batch(layer);
    uint32_t m_tiles  = (m_per_b + tm - 1u) / tm;
    uint32_t n_tiles  = n_padded / tn;

    uint8_t trans_b = ((layer->flags & LITEXNN_LAYER_FLAG_TRANSPOSE_B) != 0u) ? 1u : 0u;
    bool    bcast_b = ((layer->flags & LITEXNN_LAYER_FLAG_BROADCAST_IN2) != 0u);
    uint8_t per_ch  = ((layer->flags & LITEXNN_LAYER_FLAG_PER_CHANNEL_REQ) != 0u) ? 1u : 0u;
    uint8_t fused_l = ((layer->flags & LITEXNN_LAYER_FLAG_FUSED_LUT) != 0u) ? 1u : 0u;
    uint8_t b_dt    = rt_in2_dtype_code(layer);
    uint8_t pre_dt  = rt_pre_lut_dtype_code(layer);

    const int8_t  *src2_base = (const int8_t *)(ctx->arena + layer->in2_arena_off);
    const uint8_t *epi_base  = ctx->epilogue_blob + layer->epilogue_pkg_off;
    const uint8_t *lut_ptr   = NULL;
    if (fused_l != 0u) {
        size_t epi_rec_b = (per_ch != 0u)
            ? ((size_t)n_padded * sizeof(litexnn_channel_epilogue_t))
            : sizeof(litexnn_channel_epilogue_t);
        lut_ptr = epi_base + rt_align_up_size(epi_rec_b, LITEXNN_ALIGN_BYTES);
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
            uint32_t rem_n         = (n_cols > (nt * tn)) ? (n_cols - (nt * tn)) : 0u;
            uint8_t  n_val         = (rem_n < tn) ? (uint8_t)rem_n : 0u;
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
                    init_tile_quant_fields(&tdesc, layer, (uint8_t)LITEXNN_HW_OP_BMM_DYN, b_dt, pre_dt);
                    tdesc.in_base        = a_mat + ((size_t)(mt * tm) * s1_str) + (size_t)k_off;
                    tdesc.in2_base       = (trans_b != 0u)
                        ? (b_mat + ((size_t)(nt * tn) * s2_str) + (size_t)k_off)
                        : (b_mat + ((size_t)k_off * s2_str) + (size_t)(nt * tn));
                    tdesc.epi_base       = epi_ptr;
                    tdesc.out_base       = tile_out;
                    tdesc.lut_base       = lut_ptr;
                    tdesc.in_row_stride  = (m_val > 1u) ? s1_str : rt_align_up_u32(s1_str, dma_bytes);
                    tdesc.in2_stride     = s2_str;
                    tdesc.out_row_stride = n_padded;
                    tdesc.k_len          = k_chunk;
                    tdesc.spatial_cfg    = k_val;
                    tdesc.pad_zp_cfg     = pad_zp_word;
                    tdesc.tile_coord     = (uint32_t)n_val;
                    tdesc.accum_init     = (k_off == 0u) ? 1u : 0u;
                    tdesc.accum_out      = is_out;
                    tdesc.per_channel    = per_ch;
                    tdesc.fused_lut      = fused_l;
                    tdesc.modifier_flag  = trans_b;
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

    *hw_out_bytes_out  = rt_align_up_u32(batch * m_per_b * n_padded, dma_bytes);
    *hw_out_stride_out = n_padded;
    return LITEXNN_OK;
}

int litexnn_hw_run_transpose_layer(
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
    uint32_t s1_str    = rt_layer_src1_stride(ctx, layer);
    uint32_t dst_str   = rt_layer_dst_stride(ctx, layer);

    uint32_t batch = 1u, in_r = 0u, out_r = 0u;
    int trc = rt_layer_transpose_dims(layer, &batch, &in_r, &out_r);
    if (trc != LITEXNN_OK) {
        return trc;
    }

    if (layer->reserved0 == (uint8_t)LITEXNN_TRANSPOSE_SUBOP_MAT2D) {
        uint32_t m_rows     = (uint32_t)layer->out_c;
        uint32_t n_cols     = (uint32_t)layer->in_c;
        uint32_t m_tiles    = (m_rows + tm - 1u) / tm;
        uint32_t n_tiles    = (n_cols + tn - 1u) / tn;
        uint32_t hw_out_str = ((layer->flags & LITEXNN_LAYER_FLAG_STRIDED_OUT) != 0u &&
                               dst_str >= rt_align_up_u32(m_rows, tm) &&
                               (dst_str % dma_bytes) == 0u)
            ? dst_str
            : rt_align_up_u32(m_rows, tm);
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

        *hw_out_bytes_out  = rt_align_up_u32(batch * n_cols * hw_out_str, dma_bytes);
        *hw_out_stride_out = hw_out_str;
        return LITEXNN_OK;
    }

    uint32_t d1        = (uint32_t)layer->out_w;
    uint32_t d2        = (uint32_t)layer->in_w;
    uint32_t row_bytes = rt_align_up_u32(layer->in_c, dma_bytes);

    litexnn_tile_desc_t tdesc;
    litexnn_memset(&tdesc, 0, sizeof(tdesc));
    tdesc.op_mode = (uint8_t)LITEXNN_HW_OP_DMA_2D_OP;

    for (uint32_t b = 0u; b < batch; ++b) {
        const int8_t *b_src = src1_ptr + ((size_t)b * d1 * d2 * s1_str);
        int8_t       *b_dst = out_ptr  + ((size_t)b * d2 * d1 * dst_str);

        if (d1 <= d2) {
            for (uint32_t i1 = 0u; i1 < d1; ++i1) {
                int rc = run_chunked_2d_rows_op(
                    ctx, &tdesc, d2,
                    b_src + (((size_t)i1 * d2) * s1_str), s1_str,
                    NULL, 0u, false,
                    b_dst + ((size_t)i1 * dst_str), d1 * dst_str,
                    row_bytes, (uint32_t)LITEXNN_DMA_OP_COPY_2D, false
                );
                if (rc != LITEXNN_OK) {
                    return rc;
                }
            }
        } else {
            for (uint32_t i2 = 0u; i2 < d2; ++i2) {
                int rc = run_chunked_2d_rows_op(
                    ctx, &tdesc, d1,
                    b_src + ((size_t)i2 * s1_str), d2 * s1_str,
                    NULL, 0u, false,
                    b_dst + (((size_t)i2 * d1) * dst_str), dst_str,
                    row_bytes, (uint32_t)LITEXNN_DMA_OP_COPY_2D, false
                );
                if (rc != LITEXNN_OK) {
                    return rc;
                }
            }
        }
    }

    *hw_out_bytes_out  = rt_align_up_u32(batch * out_r * dst_str, dma_bytes);
    *hw_out_stride_out = dst_str;
    return LITEXNN_OK;
}

int litexnn_hw_run_norm_or_softmax_layer(
    litexnn_context_t          *ctx,
    const litexnn_layer_desc_t *layer,
    const int8_t               *src1_ptr,
    int8_t                     *out_ptr,
    uint32_t                   *hw_out_bytes_out,
    uint32_t                   *hw_out_stride_out)
{
    uint32_t dma_bytes  = (ctx->hw_caps.dma_bytes > 0u) ? (uint32_t)ctx->hw_caps.dma_bytes : 16u;
    uint32_t ch         = (uint32_t)layer->in_c;
    uint32_t m_rows     = rt_layer_norm_total_rows(layer);
    uint32_t s1_str     = rt_layer_src1_stride(ctx, layer);
    uint32_t dst_str    = rt_layer_dst_stride(ctx, layer);
    uint32_t row_bytes  = rt_align_up_u32(ch, dma_bytes);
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
    init_tile_quant_fields(&tdesc, layer, hw_op, (uint8_t)LITEXNN_DTYPE_INT8, out_dt);
    tdesc.per_channel = per_ch;
    tdesc.epi_base    = ctx->epilogue_blob + layer->epilogue_pkg_off;
    tdesc.k_len       = row_bytes;
    tdesc.pad_zp_cfg  = (uint32_t)(uint8_t)layer->in_zp;

    for (uint32_t r0 = 0u; r0 < m_rows; r0 += LITEXNN_MAX_STREAM_ROWS_PER_OP) {
        uint32_t r_chunk = ((m_rows - r0) > LITEXNN_MAX_STREAM_ROWS_PER_OP)
            ? LITEXNN_MAX_STREAM_ROWS_PER_OP
            : (m_rows - r0);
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

    *hw_out_bytes_out  = rt_align_up_u32(((m_rows - 1u) * hw_out_str) + row_bytes, dma_bytes);
    *hw_out_stride_out = hw_out_str;
    return LITEXNN_OK;
}
