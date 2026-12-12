/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Layer-hoisted zero-overhead Hardware CommandRing emitters, prebaked multi-layer
 * descriptor segment cache, and layer-family dispatchers for `TileEngine` (Unit U6).
 */

#include "litenpu_runtime_internal.h"

#define LITENPU_MAX_STREAM_ROWS_PER_OP 32768u

/* CommandRing Batch Queue & Prebaked Graph Descriptor Segment Cache ---------------------------- */

static litenpu_hw_tile_desc_t *s_cmd_ring_buf    = NULL;
static uint32_t                s_cmd_ring_cap    = 0u;
static uint32_t                s_cmd_ring_used   = 0u;
static uint8_t                 s_cmd_ring_custom = 0u;
static uint8_t                 s_scratch_inited  = 0u;
static int                     s_cmd_ring_en     = 1;
static litenpu_hw_tile_desc_t *s_bake_pools_base = NULL;
static uint32_t                s_bake_slot_cap   = 0u;

/*
 * Compact `.bss` metadata per prebaked model slot (`< 2 KiB` total for all 4 slots).
 * The 64B descriptor backing arrays themselves are supplied by `litenpu_hal_get_desc_scratch()`
 * (top 1 MiB of `MAIN_RAM` on RV32 bare-metal so `.bss` stays tiny and well below `0x40040000`,
 * or static `.bss` on Host software emulation).
 */
typedef struct {
    litenpu_baked_seg_t segs[LITENPU_BAKED_MAX_SEGMENTS];
    uintptr_t           hdr_addr;
    uintptr_t           arena_addr;
    uint32_t            pkg_crc32;
    uint32_t            num_layers;
    uint32_t            max_k_chunk;
    uint32_t            feature_mask;
    uint32_t            num_segs;
    uint32_t            total_descs;
    uint32_t            lru_tick;
    uint8_t             valid;
    uint8_t             io_mode_flags;
    uint8_t             pad[2];
} litenpu_baked_cache_slot_t;

static litenpu_baked_cache_slot_t s_baked_slots[LITENPU_BAKED_CACHE_SLOTS];
static uint32_t                   s_baked_lru_tick = 0u;

/* Optional capture sink used while baking contiguous pure-HW graph segments */
static litenpu_hw_tile_desc_t *s_bake_dst      = NULL;
static uint32_t                s_bake_cap      = 0u;
static uint32_t                s_bake_cnt      = 0u;
static bool                    s_bake_overflow = false;

static inline void ensure_desc_scratch_init(void)
{
    if (s_scratch_inited != 0u) {
        return;
    }
    litenpu_hw_tile_desc_t *def_ring = NULL;
    uint32_t                def_cap  = 0u;
    litenpu_hal_get_desc_scratch(&def_ring, &def_cap, &s_bake_pools_base, &s_bake_slot_cap);
    if (s_cmd_ring_custom == 0u) {
        s_cmd_ring_buf  = def_ring;
        s_cmd_ring_cap  = def_cap;
        s_cmd_ring_used = 0u;
    }
    s_scratch_inited = 1u;
}

void litenpu_invalidate_baked_cache(void)
{
    for (uint32_t i = 0u; i < LITENPU_BAKED_CACHE_SLOTS; ++i) {
        s_baked_slots[i].valid = 0u;
    }
}

void litenpu_set_cmd_ring_enabled(int enabled)
{
    s_cmd_ring_en = (enabled != 0) ? 1 : 0;
}

int litenpu_get_cmd_ring_enabled(void)
{
    return s_cmd_ring_en;
}

int litenpu_set_cmd_ring_buffer(litenpu_hw_tile_desc_t *buf_64b_aligned, uint32_t capacity)
{
    ensure_desc_scratch_init();
    litenpu_invalidate_baked_cache();
    if (buf_64b_aligned == NULL) {
        litenpu_hal_get_desc_scratch(&s_cmd_ring_buf, &s_cmd_ring_cap, &s_bake_pools_base, &s_bake_slot_cap);
        s_cmd_ring_custom = 0u;
        s_cmd_ring_used   = 0u;
        return LITENPU_OK;
    }
    if (((uintptr_t)buf_64b_aligned & (LITENPU_ALIGN_BYTES - 1u)) != 0u) {
        return LITENPU_ERR_ALIGNMENT;
    }
    if (capacity == 0u) {
        return LITENPU_ERR_BOUNDS;
    }
    s_cmd_ring_buf    = buf_64b_aligned;
    s_cmd_ring_cap    = capacity;
    s_cmd_ring_custom = 1u;
    s_cmd_ring_used   = 0u;
    return LITENPU_OK;
}

void litenpu_hw_reset_batch(void)
{
    ensure_desc_scratch_init();
    s_cmd_ring_used = 0u;
    s_bake_dst      = NULL;
    s_bake_cap      = 0u;
    s_bake_cnt      = 0u;
    s_bake_overflow = false;
}

uint32_t litenpu_hw_pending_batch_count(void)
{
    return s_cmd_ring_used;
}

bool litenpu_hw_cmd_ring_active(const litenpu_context_t *ctx)
{
    ensure_desc_scratch_init();
    return (s_cmd_ring_en != 0) &&
           (s_cmd_ring_buf != NULL) &&
           (s_cmd_ring_cap > 0u) &&
           (ctx != NULL) &&
           (ctx->hw_caps.num_engines <= 1u) &&
           (litenpu_hal_get_cmd_ring_depth(0u) > 0u);
}

void litenpu_hw_begin_bake_capture(litenpu_hw_tile_desc_t *dst_buf, uint32_t cap)
{
    ensure_desc_scratch_init();
    s_bake_dst      = dst_buf;
    s_bake_cap      = cap;
    s_bake_cnt      = 0u;
    s_bake_overflow = false;
}

uint32_t litenpu_hw_end_bake_capture(bool *overflow_out)
{
    if (overflow_out != NULL) {
        *overflow_out = s_bake_overflow;
    }
    uint32_t n      = s_bake_cnt;
    s_bake_dst      = NULL;
    s_bake_cap      = 0u;
    s_bake_cnt      = 0u;
    s_bake_overflow = false;
    return n;
}

int litenpu_hw_lookup_or_alloc_bake_slot(
    const litenpu_context_t     *ctx,
    uint8_t                      io_mode_flags,
    int                         *is_hit_out,
    litenpu_hw_tile_desc_t     **pool_out,
    uint32_t                    *pool_cap_out,
    litenpu_baked_seg_t        **segs_out,
    uint32_t                   **num_segs_out)
{
    ensure_desc_scratch_init();
    if (ctx == NULL || ctx->hdr == NULL) {
        return -1;
    }
    /* Disable prebaked pool when an explicit custom DRAM ring buffer is active or no pool exists */
    if (s_cmd_ring_custom != 0u || s_bake_pools_base == NULL || s_bake_slot_cap == 0u) {
        return -1;
    }

    uintptr_t h_addr = (uintptr_t)ctx->hdr;
    uintptr_t a_addr = (uintptr_t)ctx->arena;
    uint32_t  crc    = ctx->hdr->payload_crc32;
    uint32_t  nl     = ctx->hdr->num_layers;
    uint32_t  mkc    = ctx->max_k_chunk;
    uint32_t  fmask  = ctx->hw_caps.feature_mask;

    for (uint32_t i = 0u; i < LITENPU_BAKED_CACHE_SLOTS; ++i) {
        litenpu_baked_cache_slot_t *sl = &s_baked_slots[i];
        if (sl->valid != 0u &&
            sl->hdr_addr      == h_addr &&
            sl->arena_addr    == a_addr &&
            sl->pkg_crc32     == crc    &&
            sl->num_layers    == nl     &&
            sl->max_k_chunk   == mkc    &&
            sl->feature_mask  == fmask  &&
            sl->io_mode_flags == io_mode_flags) {
            sl->lru_tick  = ++s_baked_lru_tick;
            *is_hit_out   = 1;
            *pool_out     = s_bake_pools_base + ((size_t)i * (size_t)s_bake_slot_cap);
            *pool_cap_out = s_bake_slot_cap;
            *segs_out     = sl->segs;
            *num_segs_out = &sl->num_segs;
            return (int)i;
        }
    }

    uint32_t victim   = 0u;
    uint32_t best_age = 0u;
    for (uint32_t i = 0u; i < LITENPU_BAKED_CACHE_SLOTS; ++i) {
        if (s_baked_slots[i].valid == 0u) {
            victim = i;
            break;
        }
        uint32_t age = s_baked_lru_tick - s_baked_slots[i].lru_tick;
        if (i == 0u || age > best_age) {
            best_age = age;
            victim   = i;
        }
    }

    litenpu_baked_cache_slot_t *sl = &s_baked_slots[victim];
    sl->valid         = 0u;
    sl->io_mode_flags = io_mode_flags;
    sl->hdr_addr      = h_addr;
    sl->arena_addr    = a_addr;
    sl->pkg_crc32     = crc;
    sl->num_layers    = nl;
    sl->max_k_chunk   = mkc;
    sl->feature_mask  = fmask;
    sl->num_segs      = 0u;
    sl->total_descs   = 0u;
    sl->lru_tick      = ++s_baked_lru_tick;

    *is_hit_out   = 0;
    *pool_out     = s_bake_pools_base + ((size_t)victim * (size_t)s_bake_slot_cap);
    *pool_cap_out = s_bake_slot_cap;
    *segs_out     = sl->segs;
    *num_segs_out = &sl->num_segs;
    return (int)victim;
}

void litenpu_hw_commit_bake_slot(int slot_idx, uint32_t total_descs)
{
    ensure_desc_scratch_init();
    if (slot_idx < 0 || (uint32_t)slot_idx >= LITENPU_BAKED_CACHE_SLOTS || s_bake_pools_base == NULL) {
        return;
    }
    litenpu_baked_cache_slot_t *sl   = &s_baked_slots[slot_idx];
    litenpu_hw_tile_desc_t     *pool = s_bake_pools_base + ((size_t)(uint32_t)slot_idx * (size_t)s_bake_slot_cap);
    for (uint32_t s = 0u; s < sl->num_segs; ++s) {
        if (sl->segs[s].desc_cnt > 0u) {
            uint32_t last_idx = sl->segs[s].desc_off + sl->segs[s].desc_cnt - 1u;
            if (last_idx < total_descs) {
                pool[last_idx].addr_space_cfg |= LITENPU_W15_IRQ_FENCE;
            }
        }
    }
    if (total_descs > 0u) {
        litenpu_hal_sync_for_device(pool, total_descs * (uint32_t)sizeof(litenpu_hw_tile_desc_t));
    }
    sl->total_descs = total_descs;
    sl->valid       = 1u;
}

int litenpu_hw_flush_batch(litenpu_context_t *ctx)
{
    if (s_cmd_ring_used == 0u) {
        return LITENPU_OK;
    }
    if (ctx == NULL) {
        s_cmd_ring_used = 0u;
        return LITENPU_ERR_NULL_PTR;
    }

    uint32_t count     = s_cmd_ring_used;
    s_cmd_ring_used    = 0u;
    uint32_t completed = 0u;
    uint32_t err_idx   = 0u;
    uint32_t cyc       = 0u;
    uint32_t stalls    = 0u;

    s_cmd_ring_buf[count - 1u].addr_space_cfg |= LITENPU_W15_IRQ_FENCE;
    int rc = litenpu_hal_submit_desc_batch(
        0u, s_cmd_ring_buf, count, &completed, &err_idx, &cyc, &stalls
    );
    ctx->last_stats.hw_cycles       += cyc;
    ctx->last_stats.hw_stall_cycles += stalls;
    ctx->last_stats.tile_dispatches += completed;
    return rc;
}

/* Inline Zero-Overhead Descriptor Allocation & Address Helpers --------------------------------- */

static inline int resolve_base_dma_once(const void *ptr, uint32_t *dma_out, uint8_t *space_out)
{
    if (ptr == NULL) {
        *dma_out   = 0u;
        *space_out = (uint8_t)LITENPU_SPACE_RAW;
        return LITENPU_OK;
    }
    return litenpu_hal_ptr_to_dma_loc(ptr, dma_out, space_out);
}

static inline bool fast_dma_emit_available(
    const litenpu_context_t *ctx,
    const void              *p0,
    const void              *p1,
    const void              *p2,
    const void              *p3,
    const void              *p4)
{
    if (!litenpu_hw_cmd_ring_active(ctx)) {
        return false;
    }
    if (sizeof(uintptr_t) == 4u) {
        return true;
    }
    uint32_t tmp = 0u;
    uint8_t  sp  = 0u;
    if (p0 != NULL && litenpu_hal_ptr_to_dma_loc(p0, &tmp, &sp) != LITENPU_OK) {
        return false;
    }
    if (p1 != NULL && litenpu_hal_ptr_to_dma_loc(p1, &tmp, &sp) != LITENPU_OK) {
        return false;
    }
    if (p2 != NULL && litenpu_hal_ptr_to_dma_loc(p2, &tmp, &sp) != LITENPU_OK) {
        return false;
    }
    if (p3 != NULL && litenpu_hal_ptr_to_dma_loc(p3, &tmp, &sp) != LITENPU_OK) {
        return false;
    }
    if (p4 != NULL && litenpu_hal_ptr_to_dma_loc(p4, &tmp, &sp) != LITENPU_OK) {
        return false;
    }
    return true;
}

static inline int reserve_ring_slot(
    litenpu_context_t       *ctx,
    litenpu_hw_tile_desc_t **slot_out)
{
    if (s_bake_dst != NULL) {
        if (s_bake_cnt < s_bake_cap) {
            *slot_out = &s_bake_dst[s_bake_cnt++];
            return LITENPU_OK;
        }
        s_bake_overflow = true;
        *slot_out       = NULL;
        return LITENPU_ERR_BOUNDS;
    }
    if (s_cmd_ring_used >= s_cmd_ring_cap) {
        int frc = litenpu_hw_flush_batch(ctx);
        if (frc != LITENPU_OK) {
            return frc;
        }
    }
    *slot_out = &s_cmd_ring_buf[s_cmd_ring_used++];
    return LITENPU_OK;
}

static inline uint32_t make_quant_word(const litenpu_layer_desc_t *layer, uint8_t out_dt)
{
    uint8_t cmin = (uint8_t)rt_pack_clamp_byte(layer->clamp_min, out_dt);
    uint8_t cmax = (uint8_t)rt_pack_clamp_byte(layer->clamp_max, out_dt);
    return ((uint32_t)(uint8_t)layer->out_zp) |
           (((uint32_t)cmin) << 8) |
           (((uint32_t)cmax) << 16);
}

static inline uint32_t make_flags_base(
    uint8_t op_mode,
    uint8_t in_dtype,
    uint8_t w_dtype,
    uint8_t out_dtype,
    uint8_t per_ch,
    uint8_t fused_lut,
    uint8_t asym_wzp,
    uint8_t mod_flag,
    uint8_t sp_im2col)
{
    return ((per_ch    != 0u) ? LITENPU_FLAG_PER_CHANNEL    : 0u) |
           (((uint32_t)op_mode   & 0x1Fu) << 3)  |
           (((uint32_t)in_dtype  & 0x0Fu) << 8)  |
           (((uint32_t)w_dtype   & 0x0Fu) << 12) |
           (((uint32_t)out_dtype & 0x0Fu) << 24) |
           ((fused_lut != 0u) ? LITENPU_FLAG_FUSED_LUT      : 0u) |
           ((asym_wzp  != 0u) ? LITENPU_FLAG_ASYM_W_ZP      : 0u) |
           ((mod_flag  != 0u) ? LITENPU_FLAG_MODIFIER       : 0u) |
           ((sp_im2col != 0u) ? LITENPU_FLAG_SPATIAL_IM2COL : 0u);
}

static inline int run_single_hal_op(
    litenpu_context_t         *ctx,
    uint8_t                    engine_id,
    const litenpu_tile_desc_t *tdesc)
{
    if (engine_id == 0u && litenpu_hw_cmd_ring_active(ctx)) {
        litenpu_hw_tile_desc_t *slot = NULL;
        int rrc = reserve_ring_slot(ctx, &slot);
        if (rrc != LITENPU_OK) {
            return rrc;
        }
        int prc = litenpu_hal_pack_hw_desc(0u, tdesc, slot);
        if (prc != LITENPU_OK) {
            return prc;
        }
        if (s_bake_dst == NULL && s_cmd_ring_used >= s_cmd_ring_cap) {
            return litenpu_hw_flush_batch(ctx);
        }
        return LITENPU_OK;
    }

    if (s_cmd_ring_used > 0u) {
        int frc = litenpu_hw_flush_batch(ctx);
        if (frc != LITENPU_OK) {
            return frc;
        }
    }

    uint32_t cyc    = 0u;
    uint32_t stalls = 0u;
    int rc = litenpu_hal_run_tile(engine_id, tdesc, &cyc, &stalls);
    if (rc != LITENPU_OK) {
        return rc;
    }
    ctx->last_stats.hw_cycles       += cyc;
    ctx->last_stats.hw_stall_cycles += stalls;
    ctx->last_stats.tile_dispatches += 1u;
    return LITENPU_OK;
}

static inline void init_tile_quant_fields(
    litenpu_tile_desc_t        *tdesc,
    const litenpu_layer_desc_t *layer,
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

static inline void decode_spatial_window_5b(
    const litenpu_layer_desc_t *layer,
    uint32_t                   *kh_out,
    uint32_t                   *kw_out,
    uint32_t                   *sh_out,
    uint32_t                   *sw_out)
{
    uint32_t kh = (uint32_t)((layer->kernel_packed >> 12) & 0x0Fu);
    uint32_t kw = (uint32_t)((layer->kernel_packed >> 8)  & 0x0Fu);
    uint32_t sh = (uint32_t)((layer->kernel_packed >> 4)  & 0x0Fu);
    uint32_t sw = (uint32_t)(layer->kernel_packed         & 0x0Fu);
    if (layer->op_type == (uint8_t)LITENPU_OP_CONV2D ||
        layer->op_type == (uint8_t)LITENPU_OP_DEPTHWISE_CONV2D ||
        layer->op_type == (uint8_t)LITENPU_OP_MAXPOOL2D ||
        layer->op_type == (uint8_t)LITENPU_OP_AVGPOOL2D) {
        uint32_t hi = (uint32_t)layer->reserved1;
        kh |= ((hi >> 7) & 1u) << 4;
        kw |= ((hi >> 6) & 1u) << 4;
        sh |= ((hi >> 5) & 1u) << 4;
        sw |= ((hi >> 4) & 1u) << 4;
    }
    *kh_out = kh;
    *kw_out = kw;
    *sh_out = (sh == 0u) ? 1u : sh;
    *sw_out = (sw == 0u) ? 1u : sw;
}

static inline uint32_t build_spatial_quant_hi(const litenpu_layer_desc_t *layer)
{
    if (layer->op_type != (uint8_t)LITENPU_OP_CONV2D &&
        layer->op_type != (uint8_t)LITENPU_OP_DEPTHWISE_CONV2D &&
        layer->op_type != (uint8_t)LITENPU_OP_MAXPOOL2D &&
        layer->op_type != (uint8_t)LITENPU_OP_AVGPOOL2D) {
        return 0u;
    }
    uint32_t kh = 0u, kw = 0u, sh = 0u, sw = 0u;
    decode_spatial_window_5b(layer, &kh, &kw, &sh, &sw);
    return (((kh >> 4) & 1u) << 31) |
           (((kw >> 4) & 1u) << 30) |
           (((sh >> 4) & 1u) << 29) |
           (((sw >> 4) & 1u) << 28);
}

static inline uint32_t build_spatial_window_cfg(
    const litenpu_layer_desc_t *layer,
    uint8_t                     aux_bits)
{
    uint32_t kh = 0u, kw = 0u, sh = 1u, sw = 1u;
    decode_spatial_window_5b(layer, &kh, &kw, &sh, &sw);
    uint32_t dh = (uint32_t)((layer->reserved0 >> 4)      & 0x0Fu);
    uint32_t dw = (uint32_t)(layer->reserved0             & 0x0Fu);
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

static inline uint32_t build_spatial_pad_zp_cfg(const litenpu_layer_desc_t *layer)
{
    uint32_t pad_t = (layer->pads_packed >> 24) & 0xFFu;
    uint32_t pad_l = (layer->pads_packed >> 16) & 0xFFu;
    return (pad_t << 24) | (pad_l << 16) | ((uint32_t)(uint8_t)layer->in_zp);
}

static inline int run_flat_1d_stream_op(
    litenpu_context_t   *ctx,
    litenpu_tile_desc_t *tdesc,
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
    litenpu_context_t   *ctx,
    litenpu_tile_desc_t *tdesc,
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
    bool                 reuse_lut_after_first,
    bool                 reuse_epi_after_first)
{
    tdesc->in_row_stride  = s1_str;
    tdesc->out_row_stride = dst_str;
    tdesc->k_len          = row_bytes;
    if (src2_base != NULL) {
        tdesc->in2_stride = s2_str;
    }

    for (uint32_t r0 = 0u; r0 < m_rows; r0 += LITENPU_MAX_STREAM_ROWS_PER_OP) {
        uint32_t r_chunk = ((m_rows - r0) > LITENPU_MAX_STREAM_ROWS_PER_OP)
            ? LITENPU_MAX_STREAM_ROWS_PER_OP
            : (m_rows - r0);
        tdesc->in_base  = src1_base + ((size_t)r0 * s1_str);
        tdesc->out_base = out_base  + ((size_t)r0 * dst_str);
        if (src2_base != NULL) {
            tdesc->in2_base = src2_base + (bcast_src2 ? 0u : ((size_t)r0 * s2_str));
        }
        tdesc->spatial_cfg = r_chunk;
        tdesc->reuse_epi   = (r0 > 0u && reuse_epi_after_first) ? 1u : 0u;
        tdesc->reuse_lut   = (r0 > 0u && reuse_lut_after_first) ? 1u : 0u;
        tdesc->window_cfg  = base_window_cfg;
        int rc = run_single_hal_op(ctx, 0u, tdesc);
        if (rc != LITENPU_OK) {
            return rc;
        }
    }
    tdesc->reuse_epi = 0u;
    tdesc->reuse_lut = 0u;
    return LITENPU_OK;
}

/* 1. Matrix / Conv GEMM Group Dispatcher (Layer-Hoisted Fast Path + Legacy Fallback) ----------- */

int litenpu_hw_run_gemm_group(
    litenpu_context_t          *ctx,
    const litenpu_layer_desc_t *layer,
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
    uint32_t k_padded  = layer->k_padded;
    uint32_t m_logical = (uint32_t)layer->out_h * (uint32_t)layer->out_w;
    if (m_logical == 0u || m_logical > layer->m_padded) {
        m_logical = layer->m_padded;
    }
    uint32_t m_tiles = (m_logical + tm - 1u) / tm;
    uint32_t n_tiles = n_pad_group / tn;

    uint8_t  per_ch    = ((layer->flags & LITENPU_LAYER_FLAG_PER_CHANNEL_REQ) != 0u) ? 1u : 0u;
    uint8_t  fused_l   = ((layer->flags & LITENPU_LAYER_FLAG_FUSED_LUT) != 0u) ? 1u : 0u;
    uint8_t  asym_wzp  = ((layer->flags & LITENPU_LAYER_FLAG_ASYM_WEIGHT_ZP) != 0u) ? 1u : 0u;
    uint8_t  grp_quant = ((layer->flags & LITENPU_LAYER_FLAG_GROUP_QUANT) != 0u) ? 1u : 0u;
    uint8_t  sp_im2col = ((layer->flags & LITENPU_LAYER_FLAG_SPATIAL_IM2COL) != 0u) ? 1u : 0u;
    uint8_t  pre_dt    = rt_pre_lut_dtype_code(layer);
    uint8_t  num_eng   = (ctx->hw_caps.num_engines == 0u) ? 1u : ctx->hw_caps.num_engines;

    uint32_t k_unit    = tk;
    uint32_t grp_win_b = 0u;
    if (grp_quant != 0u) {
        uint32_t grp_sz    = 1u << (layer->reserved1 & 0x0Fu);
        uint32_t grp_kt_sh = rt_u32_log2_pow2(grp_sz / tk);
        grp_win_b = LITENPU_WINDOW_GRP_KT_SHIFT(grp_kt_sh);
        if (grp_sz > k_unit) {
            k_unit = grp_sz;
        }
    }
    uint32_t k_step_max = (ctx->max_k_chunk / k_unit) * k_unit;
    if (k_step_max < k_unit) {
        k_step_max = k_unit;
    }

    size_t   nt_w_bytes  = (size_t)rt_gemm_ntile_weight_bytes(ctx, layer, k_padded);
    uint32_t epi_nt_step = (per_ch != 0u) ? (tn * (uint32_t)sizeof(litenpu_channel_epilogue_t)) : 0u;
    bool     in_tb       = (sp_im2col == 0u) &&
                           ((layer->flags & LITENPU_LAYER_FLAG_IM2COL_NEEDED) == 0u) &&
                           ((layer->flags & LITENPU_LAYER_FLAG_TILE_BLOCKED_IN) != 0u);
    bool     out_tb      = ((layer->flags & LITENPU_LAYER_FLAG_TILE_BLOCKED_OUT) != 0u);
    uint32_t eff_in_str  = in_tb  ? tk                 : act_row_stride;
    uint32_t eff_out_str = out_tb ? tn                 : out_row_stride;
    uint32_t act_mt_step = in_tb  ? (tm * k_padded)    : (tm * act_row_stride);
    uint32_t out_mt_step = out_tb ? (n_tiles * tm * tn): (tm * out_row_stride);
    uint32_t out_nt_step = out_tb ? (tm * tn)          : tn;
    uint32_t k_in_mult   = in_tb  ? tm                 : 1u;
    bool     m_outer_n   = (m_tiles >= n_tiles);
    uint32_t outer_lim   = m_outer_n ? n_tiles : m_tiles;
    uint32_t inner_lim   = m_outer_n ? m_tiles : n_tiles;

    if (fused_l != 0u && lut_ptr == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }

    /* Fast Layer-Hoisted CommandRing Emitter: 0 memset, 0 inner division, 0 struct copy */
    if (fast_dma_emit_available(
            ctx, act_base_ptr, w_group_ptr, epi_group_ptr, out_group_ptr,
            (fused_l != 0u) ? lut_ptr : NULL)) {
        uint32_t act_dma = 0u, w_dma = 0u, epi_dma = 0u, out_dma = 0u, lut_dma = 0u;
        uint8_t  act_sp  = 0u, w_sp  = 0u, epi_sp  = 0u, out_sp  = 0u, lut_sp  = 0u;
        int rc = resolve_base_dma_once(act_base_ptr, &act_dma, &act_sp);
        if (rc == LITENPU_OK) rc = resolve_base_dma_once(w_group_ptr,   &w_dma,   &w_sp);
        if (rc == LITENPU_OK) rc = resolve_base_dma_once(epi_group_ptr, &epi_dma, &epi_sp);
        if (rc == LITENPU_OK) rc = resolve_base_dma_once(out_group_ptr, &out_dma, &out_sp);
        if (rc == LITENPU_OK && fused_l != 0u) {
            rc = resolve_base_dma_once(lut_ptr, &lut_dma, &lut_sp);
        }
        if (rc != LITENPU_OK) {
            return rc;
        }

        uint32_t w15_base = litenpu_pack_addr_space_cfg(
            act_sp, w_sp, epi_sp, out_sp, 0u, (fused_l != 0u) ? lut_sp : 0u,
            0u, 0u, (uint8_t)LITENPU_DESC_OP_TILE
        );
        uint32_t base_flags = make_flags_base(
            (uint8_t)LITENPU_HW_OP_GEMM, layer->in_dtype, layer->w_dtype, pre_dt,
            per_ch, fused_l, asym_wzp, grp_quant, sp_im2col
        );
        uint32_t quant_w    = make_quant_word(layer, pre_dt) |
                              (in_tb ? LITENPU_QUANT_TILE_BLOCKED_IN : 0u) |
                              ((sp_im2col != 0u) ? build_spatial_quant_hi(layer) : 0u);
        uint32_t in2_str_w  = (fused_l != 0u) ? lut_dma : 0u;

        if (sp_im2col != 0u) {
            uint32_t kh = 0u, kw = 0u, sh = 1u, sw = 1u;
            decode_spatial_window_5b(layer, &kh, &kw, &sh, &sw);
            uint32_t taps      = kh * kw;
            uint32_t c_blks    = (taps > 0u && tk > 0u) ? ((k_padded / taps) / tk) : 0u;
            uint32_t out_w     = (layer->out_w > 0u) ? (uint32_t)layer->out_w : 1u;
            uint32_t sp_cfg    = (((uint32_t)layer->in_h) << 16) | ((uint32_t)layer->in_w);
            uint32_t win_cfg   = build_spatial_window_cfg(layer, (uint8_t)grp_win_b);
            uint32_t pad_cfg   = build_spatial_pad_zp_cfg(layer);
            uint32_t fl_full   = base_flags | LITENPU_FLAG_ACCUM_INIT | LITENPU_FLAG_ACCUM_OUT | ((tm & 0xFFu) << 16);
            /*
             * When the entire `in_w * act_row_stride` fits inside a 2 KiB Line-Buffer slot (`16 KiB / 8`),
             * loop `(mt_outer, nt_inner)` so all `nt` weight tiles hit 100% in on-chip Block RAM with zero
             * DDR re-reads AND consecutive `mt` tiles reuse overlapping `ih` rows! When ultra-wide rows
             * only fit `c_blk` slices, loop `(nt_outer, mt_inner)` to maximize `REUSE_EPI`.
             */
            bool     sp_m_out  = (((uint32_t)layer->in_w * act_row_stride) <= 2048u) && (n_tiles > 1u);
            uint32_t sp_outer  = sp_m_out ? m_tiles : n_tiles;
            uint32_t sp_inner  = sp_m_out ? n_tiles : m_tiles;
            bool     first_sp  = true;

            for (uint32_t outer = 0u; outer < sp_outer; ++outer) {
                for (uint32_t inner = 0u; inner < sp_inner; ++inner) {
                    uint32_t mt      = sp_m_out ? outer : inner;
                    uint32_t nt      = sp_m_out ? inner : outer;
                    uint32_t rem_m   = m_logical - (mt * tm);
                    uint32_t m_val   = (rem_m < tm) ? rem_m : tm;
                    uint32_t m0      = mt * tm;
                    uint32_t oh0     = m0 / out_w;
                    uint32_t ow0     = m0 - (oh0 * out_w);
                    uint32_t q_flags = quant_w |
                        (first_sp ? LITENPU_QUANT_SP_CACHE_RESET : 0u) |
                        (((!sp_m_out && inner > 0u) || (per_ch == 0u && !first_sp)) ? LITENPU_QUANT_REUSE_EPI : 0u);
                    first_sp = false;
                    if (fused_l != 0u) {
                        if ((*eng_lut_loaded_mask & 1u) != 0u) {
                            q_flags |= LITENPU_QUANT_REUSE_LUT;
                        } else {
                            *eng_lut_loaded_mask |= 1u;
                        }
                    }

                    litenpu_hw_tile_desc_t *d = NULL;
                    rc = reserve_ring_slot(ctx, &d);
                    if (rc != LITENPU_OK) {
                        return rc;
                    }
                    d->flags          = (m_val == tm) ? fl_full
                                                      : ((base_flags | LITENPU_FLAG_ACCUM_INIT | LITENPU_FLAG_ACCUM_OUT) | ((m_val & 0xFFu) << 16));
                    d->in_base        = act_dma;
                    d->weight_base    = w_dma   + (nt * (uint32_t)nt_w_bytes);
                    d->epi_base       = epi_dma + (nt * epi_nt_step);
                    d->out_base       = out_dma + (mt * out_mt_step) + (nt * out_nt_step);
                    d->in_row_stride  = act_row_stride;
                    d->out_row_stride = eff_out_str;
                    d->k_len          = k_padded;
                    d->quant_cfg      = q_flags;
                    d->in2_base       = ((ow0 & 0xFFFFu) << 16) | (c_blks & 0xFFFFu);
                    d->in2_stride     = in2_str_w;
                    d->spatial_cfg    = sp_cfg;
                    d->window_cfg     = win_cfg;
                    d->pad_zp_cfg     = pad_cfg;
                    d->tile_coord     = (out_w << 16) | (oh0 & 0xFFFFu);
                    d->addr_space_cfg = w15_base;
                }
            }
            return LITENPU_OK;
        }

        if (k_padded <= k_step_max) {
            /* Single K-pass per output tile: loop `(nt_outer, mt_inner)` so each `nt`'s `epi_table`
             * is loaded ONCE on `mt == 0` and reused via `REUSE_EPI` across `mt = 1 .. m_tiles - 1`! */
            uint32_t fl_full  = base_flags | LITENPU_FLAG_ACCUM_INIT | LITENPU_FLAG_ACCUM_OUT | ((tm & 0xFFu) << 16);
            bool     first_gm = true;
            for (uint32_t nt = 0u; nt < n_tiles; ++nt) {
                uint32_t w_nt  = w_dma   + (nt * (uint32_t)nt_w_bytes);
                uint32_t ep_nt = epi_dma + (nt * epi_nt_step);
                for (uint32_t mt = 0u; mt < m_tiles; ++mt) {
                    uint32_t rem_m   = m_logical - (mt * tm);
                    uint32_t m_val   = (rem_m < tm) ? rem_m : tm;
                    uint32_t win_w   = grp_win_b;
                    uint32_t q_flags = quant_w |
                        (((mt > 0u) || (per_ch == 0u && !first_gm)) ? LITENPU_QUANT_REUSE_EPI : 0u);
                    first_gm = false;
                    if (fused_l != 0u) {
                        if ((*eng_lut_loaded_mask & 1u) != 0u) {
                            q_flags |= LITENPU_QUANT_REUSE_LUT;
                        } else {
                            *eng_lut_loaded_mask |= 1u;
                        }
                    }

                    litenpu_hw_tile_desc_t *d = NULL;
                    rc = reserve_ring_slot(ctx, &d);
                    if (rc != LITENPU_OK) {
                        return rc;
                    }
                    d->flags          = (m_val == tm) ? fl_full
                                                      : ((base_flags | LITENPU_FLAG_ACCUM_INIT | LITENPU_FLAG_ACCUM_OUT) | ((m_val & 0xFFu) << 16));
                    d->in_base        = act_dma + (mt * act_mt_step);
                    d->weight_base    = w_nt;
                    d->epi_base       = ep_nt;
                    d->out_base       = out_dma + (mt * out_mt_step) + (nt * out_nt_step);
                    d->in_row_stride  = eff_in_str;
                    d->out_row_stride = eff_out_str;
                    d->k_len          = k_padded;
                    d->quant_cfg      = q_flags;
                    d->in2_base       = 0u;
                    d->in2_stride     = in2_str_w;
                    d->spatial_cfg    = 0u;
                    d->window_cfg     = win_w;
                    d->pad_zp_cfg     = 0u;
                    d->tile_coord     = 0u;
                    d->addr_space_cfg = w15_base;
                }
            }
            return LITENPU_OK;
        }

        uint32_t k_w_step = (uint32_t)rt_gemm_ntile_weight_bytes(ctx, layer, k_step_max);
        bool     first_mk = true;
        for (uint32_t nt = 0u; nt < n_tiles; ++nt) {
            uint32_t w_nt  = w_dma   + (nt * (uint32_t)nt_w_bytes);
            uint32_t ep_nt = epi_dma + (nt * epi_nt_step);
            for (uint32_t mt = 0u; mt < m_tiles; ++mt) {
                uint32_t rem_m  = m_logical - (mt * tm);
                uint32_t m_val  = (rem_m < tm) ? rem_m : tm;
                uint32_t fl_m   = base_flags | ((m_val & 0xFFu) << 16);
                uint32_t in_m   = act_dma + (mt * act_mt_step);
                uint32_t out_mn = out_dma + (mt * out_mt_step) + (nt * out_nt_step);
                uint32_t kw_off = 0u;

                for (uint32_t k_off = 0u; k_off < k_padded; k_off += k_step_max, kw_off += k_w_step) {
                    uint32_t k_rem   = k_padded - k_off;
                    uint32_t k_chunk = (k_rem > k_step_max) ? k_step_max : k_rem;
                    uint8_t  is_out  = ((k_off + k_chunk) >= k_padded) ? 1u : 0u;
                    uint32_t win_w   = grp_win_b;
                    uint32_t q_flags = quant_w;
                    if (is_out != 0u) {
                        if ((mt > 0u) || (per_ch == 0u && !first_mk)) {
                            q_flags |= LITENPU_QUANT_REUSE_EPI;
                        }
                        first_mk = false;
                        if (fused_l != 0u) {
                            if ((*eng_lut_loaded_mask & 1u) != 0u) {
                                q_flags |= LITENPU_QUANT_REUSE_LUT;
                            } else {
                                *eng_lut_loaded_mask |= 1u;
                            }
                        }
                    }

                    litenpu_hw_tile_desc_t *d = NULL;
                    rc = reserve_ring_slot(ctx, &d);
                    if (rc != LITENPU_OK) {
                        return rc;
                    }
                    d->flags          = fl_m |
                        ((k_off == 0u) ? LITENPU_FLAG_ACCUM_INIT : 0u) |
                        ((is_out != 0u) ? LITENPU_FLAG_ACCUM_OUT : 0u);
                    d->in_base        = in_m  + (k_off * k_in_mult);
                    d->weight_base    = w_nt  + kw_off;
                    d->epi_base       = ep_nt;
                    d->out_base       = out_mn;
                    d->in_row_stride  = eff_in_str;
                    d->out_row_stride = eff_out_str;
                    d->k_len          = k_chunk;
                    d->quant_cfg      = q_flags;
                    d->in2_base       = 0u;
                    d->in2_stride     = in2_str_w;
                    d->spatial_cfg    = 0u;
                    d->window_cfg     = win_w;
                    d->pad_zp_cfg     = 0u;
                    d->tile_coord     = 0u;
                    d->addr_space_cfg = w15_base;
                }
            }
        }
        return LITENPU_OK;
    }

    /* Legacy Single-Tile CSR / Multi-Engine Path */
    litenpu_tile_desc_t tdesc;
    litenpu_memset(&tdesc, 0, sizeof(tdesc));
    init_tile_quant_fields(&tdesc, layer, (uint8_t)LITENPU_HW_OP_GEMM, layer->w_dtype, pre_dt);
    tdesc.lut_base        = lut_ptr;
    tdesc.in_row_stride   = eff_in_str;
    tdesc.out_row_stride  = eff_out_str;
    tdesc.per_channel     = per_ch;
    tdesc.fused_lut       = fused_l;
    tdesc.asym_w_zp       = asym_wzp;
    tdesc.modifier_flag   = grp_quant;
    tdesc.spatial_im2col  = sp_im2col;
    tdesc.tile_blocked_in = in_tb ? 1u : 0u;

    if (sp_im2col != 0u) {
        uint32_t kh = 0u, kw = 0u, sh = 1u, sw = 1u;
        decode_spatial_window_5b(layer, &kh, &kw, &sh, &sw);
        uint32_t taps   = kh * kw;
        uint32_t c_blks = (taps > 0u && tk > 0u) ? ((k_padded / taps) / tk) : 0u;
        uint32_t out_w  = (layer->out_w > 0u) ? (uint32_t)layer->out_w : 1u;
        bool     sp_m_o = (num_eng <= 1u) && (((uint32_t)layer->in_w * act_row_stride) <= 2048u) && (n_tiles > 1u);
        uint32_t s_out  = (num_eng <= 1u) ? (sp_m_o ? m_tiles : n_tiles) : outer_lim;
        uint32_t s_in   = (num_eng <= 1u) ? (sp_m_o ? n_tiles : m_tiles) : inner_lim;
        uint8_t  eng_rst_mask = 0u;

        tdesc.in_base     = act_base_ptr;
        tdesc.k_len       = k_padded;
        tdesc.spatial_cfg = (((uint32_t)layer->in_h) << 16) | ((uint32_t)layer->in_w);
        tdesc.window_cfg  = build_spatial_window_cfg(layer, (uint8_t)grp_win_b);
        tdesc.win_hi4     = (uint8_t)((build_spatial_quant_hi(layer) >> 28) & 0x0Fu);
        tdesc.pad_zp_cfg  = build_spatial_pad_zp_cfg(layer);
        tdesc.accum_init  = 1u;
        tdesc.accum_out   = 1u;

        for (uint32_t outer = 0u; outer < s_out; ++outer) {
            for (uint32_t inner = 0u; inner < s_in; ++inner) {
                uint32_t mt = (num_eng <= 1u) ? (sp_m_o ? outer : inner) : (m_outer_n ? inner : outer);
                uint32_t nt = (num_eng <= 1u) ? (sp_m_o ? inner : outer) : (m_outer_n ? outer : inner);
                uint8_t  engine_id = (num_eng <= 1u) ? 0u : (uint8_t)((m_outer_n ? mt : nt) % num_eng);
                uint32_t rem_m     = m_logical - (mt * tm);
                uint32_t m0        = mt * tm;
                uint32_t oh0       = m0 / out_w;
                uint32_t ow0       = m0 - (oh0 * out_w);

                tdesc.weight_base    = w_group_ptr   + ((size_t)nt * nt_w_bytes);
                tdesc.epi_base       = epi_group_ptr + ((size_t)nt * epi_nt_step);
                tdesc.out_base       = out_group_ptr + ((size_t)mt * out_mt_step) + (size_t)(nt * out_nt_step);
                tdesc.tile_coord     = (out_w << 16) | (oh0 & 0xFFFFu);
                tdesc.in2_raw_u32    = ((ow0 & 0xFFFFu) << 16) | (c_blks & 0xFFFFu);
                tdesc.m_valid        = (rem_m < tm) ? (uint8_t)rem_m : (uint8_t)tm;
                tdesc.sp_cache_reset = ((eng_rst_mask & (uint8_t)(1u << engine_id)) == 0u) ? 1u : 0u;
                tdesc.reuse_epi      = ((num_eng <= 1u) && ((!sp_m_o && inner > 0u) ||
                                        (per_ch == 0u && tdesc.sp_cache_reset == 0u))) ? 1u : 0u;
                tdesc.reuse_lut      = 0u;
                if (fused_l != 0u) {
                    if ((*eng_lut_loaded_mask & (uint8_t)(1u << engine_id)) != 0u) {
                        tdesc.reuse_lut = 1u;
                    } else {
                        *eng_lut_loaded_mask |= (uint8_t)(1u << engine_id);
                    }
                }
                eng_rst_mask |= (uint8_t)(1u << engine_id);
                int rc = run_single_hal_op(ctx, engine_id, &tdesc);
                if (rc != LITENPU_OK) {
                    return rc;
                }
            }
        }
        return LITENPU_OK;
    }

    size_t   k_w_step = (size_t)rt_gemm_ntile_weight_bytes(ctx, layer, k_step_max);
    bool     leg_nt_o = (num_eng <= 1u);
    uint32_t g_out    = leg_nt_o ? n_tiles : outer_lim;
    uint32_t g_in     = leg_nt_o ? m_tiles : inner_lim;
    bool     first_lg = true;
    for (uint32_t outer = 0u; outer < g_out; ++outer) {
        for (uint32_t inner = 0u; inner < g_in; ++inner) {
            uint32_t mt        = leg_nt_o ? inner : (m_outer_n ? inner : outer);
            uint32_t nt        = leg_nt_o ? outer : (m_outer_n ? outer : inner);
            uint8_t  engine_id = leg_nt_o ? 0u : (uint8_t)((m_outer_n ? mt : nt) % num_eng);
            uint32_t rem_m     = m_logical - (mt * tm);
            tdesc.epi_base     = epi_group_ptr + ((size_t)nt * epi_nt_step);
            tdesc.out_base     = out_group_ptr + ((size_t)mt * out_mt_step) + (size_t)(nt * out_nt_step);
            tdesc.m_valid      = (rem_m < tm) ? (uint8_t)rem_m : (uint8_t)tm;

            size_t kw_off = 0u;
            for (uint32_t k_off = 0u; k_off < k_padded; k_off += k_step_max, kw_off += k_w_step) {
                uint32_t k_rem   = k_padded - k_off;
                uint32_t k_chunk = (k_rem > k_step_max) ? k_step_max : k_rem;
                uint8_t  is_out  = ((k_off + k_chunk) >= k_padded) ? 1u : 0u;
                tdesc.in_base     = act_base_ptr + ((size_t)mt * act_mt_step) + ((size_t)k_off * k_in_mult);
                tdesc.weight_base = w_group_ptr  + ((size_t)nt * nt_w_bytes)  + kw_off;
                tdesc.k_len       = k_chunk;
                tdesc.window_cfg  = grp_win_b;
                tdesc.accum_init  = (k_off == 0u) ? 1u : 0u;
                tdesc.accum_out   = is_out;
                tdesc.reuse_epi   = (is_out != 0u && leg_nt_o &&
                                     ((mt > 0u) || (per_ch == 0u && !first_lg))) ? 1u : 0u;
                tdesc.reuse_lut   = 0u;
                if (is_out != 0u) {
                    first_lg = false;
                }
                if (is_out != 0u && fused_l != 0u) {
                    if ((*eng_lut_loaded_mask & (uint8_t)(1u << engine_id)) != 0u) {
                        tdesc.reuse_lut = 1u;
                    } else {
                        *eng_lut_loaded_mask |= (uint8_t)(1u << engine_id);
                    }
                }
                int rc = run_single_hal_op(ctx, engine_id, &tdesc);
                if (rc != LITENPU_OK) {
                    return rc;
                }
            }
        }
    }
    return LITENPU_OK;
}

/* 2. Spatial2D (`DW_CONV`, `MAXPOOL`, `AVGPOOL`, `GLOBAL_AVGPOOL`) Dispatcher ------------------ */

int litenpu_hw_run_spatial2d_layer(
    litenpu_context_t          *ctx,
    const litenpu_layer_desc_t *layer,
    const int8_t               *src_ptr,
    int8_t                     *out_ptr)
{
    uint32_t tm        = ctx->hw_caps.tile_m;
    uint32_t tn        = ctx->hw_caps.tile_n;
    uint32_t s1_str    = rt_layer_src1_stride(ctx, layer);
    uint32_t out_str   = ((layer->flags & LITENPU_LAYER_FLAG_PAD64_OUT) != 0u)
        ? rt_layer_dst_stride(ctx, layer)
        : (uint32_t)layer->n_padded;
    uint32_t m_logical = (uint32_t)layer->out_h * (uint32_t)layer->out_w;
    if (m_logical == 0u || m_logical > layer->m_padded) {
        m_logical = layer->m_padded;
    }
    uint32_t m_tiles = (m_logical + tm - 1u) / tm;
    uint32_t n_tiles = (uint32_t)layer->n_padded / tn;
    uint32_t out_w   = (layer->out_w > 0u) ? (uint32_t)layer->out_w : 1u;
    uint8_t  per_ch  = ((layer->flags & LITENPU_LAYER_FLAG_PER_CHANNEL_REQ) != 0u) ? 1u : 0u;
    uint8_t  fused_l = ((layer->flags & LITENPU_LAYER_FLAG_FUSED_LUT) != 0u) ? 1u : 0u;
    uint8_t  asym_wz = ((layer->flags & LITENPU_LAYER_FLAG_ASYM_WEIGHT_ZP) != 0u) ? 1u : 0u;
    uint8_t  pre_dt  = rt_pre_lut_dtype_code(layer);

    uint8_t  hw_op = (uint8_t)LITENPU_HW_OP_DW_CONV;
    uint8_t  aux_b = 0u;
    uint32_t taps  = 1u;

    if (layer->op_type == (uint8_t)LITENPU_OP_DEPTHWISE_CONV2D) {
        hw_op = (uint8_t)LITENPU_HW_OP_DW_CONV;
        uint32_t kh = 0u, kw = 0u, sh = 1u, sw = 1u;
        decode_spatial_window_5b(layer, &kh, &kw, &sh, &sw);
        taps = kh * kw;
    } else if (layer->op_type == (uint8_t)LITENPU_OP_MAXPOOL2D ||
               layer->op_type == (uint8_t)LITENPU_OP_GLOBAL_MAXPOOL2D) {
        hw_op = (uint8_t)LITENPU_HW_OP_MAXPOOL;
        if (layer->op_type == (uint8_t)LITENPU_OP_GLOBAL_MAXPOOL2D) {
            aux_b |= LITENPU_SPATIAL_AUX_GLOBAL_POOL;
        }
        uint8_t r1_lo = (uint8_t)(layer->reserved1 & 0x0Fu);
        bool has_epi = (r1_lo != 0u) || (layer->reserved0 == 1u && r1_lo == 0u);
        if (!has_epi) {
            aux_b |= LITENPU_SPATIAL_AUX_POOL_BYPASS;
        }
    } else if (layer->op_type == (uint8_t)LITENPU_OP_AVGPOOL2D) {
        hw_op = (uint8_t)LITENPU_HW_OP_AVGPOOL;
        if ((layer->reserved5 & LITENPU_SUBFLAG_POOL_EXCLUDE_PAD) != 0u) {
            aux_b |= LITENPU_SPATIAL_AUX_EXCLUDE_PAD;
        }
    } else {
        hw_op  = (uint8_t)LITENPU_HW_OP_AVGPOOL;
        aux_b |= LITENPU_SPATIAL_AUX_GLOBAL_POOL;
    }

    bool           bypass_epi    = ((aux_b & LITENPU_SPATIAL_AUX_POOL_BYPASS) != 0u);
    const uint8_t *epi_base_blob = bypass_epi ? NULL : (ctx->epilogue_blob + layer->epilogue_pkg_off);
    const int8_t  *w_base_blob   = (layer->op_type == (uint8_t)LITENPU_OP_DEPTHWISE_CONV2D)
        ? (ctx->weights_blob + layer->weight_pkg_off)
        : NULL;
    const uint8_t *lut_ptr       = NULL;
    if (fused_l != 0u) {
        size_t epi_rec_b = bypass_epi
            ? 0u
            : ((per_ch != 0u)
               ? ((size_t)layer->n_padded * sizeof(litenpu_channel_epilogue_t))
               : sizeof(litenpu_channel_epilogue_t));
        lut_ptr = ctx->epilogue_blob + layer->epilogue_pkg_off +
                  rt_align_up_size(epi_rec_b, LITENPU_ALIGN_BYTES);
    }

    uint32_t win_cfg     = build_spatial_window_cfg(layer, aux_b);
    uint32_t pad_cfg     = build_spatial_pad_zp_cfg(layer);
    uint32_t sp_cfg      = (((uint32_t)layer->in_h) << 16) | ((uint32_t)layer->in_w);
    uint32_t epi_nt_step = (epi_base_blob != NULL && per_ch != 0u)
        ? (tn * (uint32_t)sizeof(litenpu_channel_epilogue_t))
        : 0u;
    uint32_t w_nt_step   = (w_base_blob != NULL) ? (taps * tn) : 0u;

    if (fast_dma_emit_available(
            ctx, src_ptr, w_base_blob, epi_base_blob, out_ptr,
            (fused_l != 0u) ? lut_ptr : NULL)) {
        uint32_t src_dma = 0u, w_dma = 0u, epi_dma = 0u, out_dma = 0u, lut_dma = 0u;
        uint8_t  src_sp  = 0u, w_sp  = 0u, epi_sp  = 0u, out_sp  = 0u, lut_sp  = 0u;
        int rc = resolve_base_dma_once(src_ptr, &src_dma, &src_sp);
        if (rc == LITENPU_OK && w_base_blob   != NULL) rc = resolve_base_dma_once(w_base_blob,   &w_dma,   &w_sp);
        if (rc == LITENPU_OK && epi_base_blob != NULL) rc = resolve_base_dma_once(epi_base_blob, &epi_dma, &epi_sp);
        if (rc == LITENPU_OK)                          rc = resolve_base_dma_once(out_ptr,       &out_dma, &out_sp);
        if (rc == LITENPU_OK && fused_l       != 0u)   rc = resolve_base_dma_once(lut_ptr,       &lut_dma, &lut_sp);
        if (rc != LITENPU_OK) {
            return rc;
        }

        uint32_t w15_base = litenpu_pack_addr_space_cfg(
            src_sp, w_sp, epi_sp, out_sp, 0u, (fused_l != 0u) ? lut_sp : 0u,
            0u, 0u, (uint8_t)LITENPU_DESC_OP_TILE
        );
        uint32_t base_fl = make_flags_base(hw_op, layer->in_dtype, layer->w_dtype, pre_dt,
                                           per_ch, fused_l, asym_wz, 0u, 0u) |
                           LITENPU_FLAG_ACCUM_INIT | LITENPU_FLAG_ACCUM_OUT;
        uint32_t fl_full = base_fl | ((tm & 0xFFu) << 16);
        uint32_t quant_w = make_quant_word(layer, pre_dt);

        for (uint32_t nt = 0u; nt < n_tiles; ++nt) {
            uint32_t in_nt  = src_dma + (nt * tn);
            uint32_t w_nt   = (w_base_blob   != NULL) ? (w_dma   + nt * w_nt_step)   : 0u;
            uint32_t epi_nt = (epi_base_blob != NULL) ? (epi_dma + nt * epi_nt_step) : 0u;
            uint32_t out_nt = out_dma + (nt * tn);

            for (uint32_t mt = 0u; mt < m_tiles; ++mt) {
                uint32_t m0      = mt * tm;
                uint32_t rem_m   = m_logical - m0;
                uint32_t m_val   = (rem_m < tm) ? rem_m : tm;
                uint32_t oh0     = m0 / out_w;
                uint32_t ow0     = m0 - (oh0 * out_w);
                uint32_t q_flags = quant_w |
                    ((nt == 0u && mt == 0u) ? LITENPU_QUANT_SP_CACHE_RESET : 0u) |
                    ((!bypass_epi && ((mt > 0u) || (per_ch == 0u && nt > 0u))) ? LITENPU_QUANT_REUSE_EPI : 0u) |
                    ((fused_l != 0u && !(nt == 0u && mt == 0u)) ? LITENPU_QUANT_REUSE_LUT : 0u);

                litenpu_hw_tile_desc_t *d = NULL;
                rc = reserve_ring_slot(ctx, &d);
                if (rc != LITENPU_OK) {
                    return rc;
                }
                d->flags          = (m_val == tm) ? fl_full : (base_fl | ((m_val & 0xFFu) << 16));
                d->in_base        = in_nt;
                d->weight_base    = w_nt;
                d->epi_base       = epi_nt;
                d->out_base       = out_nt + (m0 * out_str);
                d->in_row_stride  = s1_str;
                d->out_row_stride = out_str;
                d->k_len          = tn;
                d->quant_cfg      = q_flags;
                d->in2_base       = (ow0 & 0xFFFFu) << 16;
                d->in2_stride     = (fused_l != 0u) ? lut_dma : 0u;
                d->spatial_cfg    = sp_cfg;
                d->window_cfg     = win_cfg;
                d->pad_zp_cfg     = pad_cfg;
                d->tile_coord     = (out_w << 16) | (oh0 & 0xFFFFu);
                d->addr_space_cfg = w15_base;
            }
        }
        return LITENPU_OK;
    }

    litenpu_tile_desc_t tdesc;
    litenpu_memset(&tdesc, 0, sizeof(tdesc));
    init_tile_quant_fields(&tdesc, layer, hw_op, layer->w_dtype, pre_dt);
    tdesc.lut_base       = lut_ptr;
    tdesc.in_row_stride  = s1_str;
    tdesc.out_row_stride = out_str;
    tdesc.k_len          = tn;
    tdesc.spatial_cfg    = sp_cfg;
    tdesc.window_cfg     = win_cfg;
    tdesc.win_hi4        = (uint8_t)((build_spatial_quant_hi(layer) >> 28) & 0x0Fu);
    tdesc.pad_zp_cfg     = pad_cfg;
    tdesc.accum_init     = 1u;
    tdesc.accum_out      = 1u;
    tdesc.per_channel    = per_ch;
    tdesc.fused_lut      = fused_l;
    tdesc.asym_w_zp      = asym_wz;

    for (uint32_t nt = 0u; nt < n_tiles; ++nt) {
        tdesc.in_base     = src_ptr + ((size_t)nt * tn);
        tdesc.weight_base = (w_base_blob != NULL) ? (w_base_blob + ((size_t)nt * w_nt_step)) : NULL;
        tdesc.epi_base    = (epi_base_blob != NULL) ? (epi_base_blob + ((size_t)nt * epi_nt_step)) : NULL;

        for (uint32_t mt = 0u; mt < m_tiles; ++mt) {
            uint32_t m0          = mt * tm;
            uint32_t rem_m       = m_logical - m0;
            uint32_t oh0         = m0 / out_w;
            uint32_t ow0         = m0 - (oh0 * out_w);
            tdesc.out_base       = out_ptr + ((size_t)m0 * out_str) + ((size_t)nt * tn);
            tdesc.tile_coord     = (out_w << 16) | (oh0 & 0xFFFFu);
            tdesc.in2_raw_u32    = ((ow0 & 0xFFFFu) << 16);
            tdesc.m_valid        = (rem_m < tm) ? (uint8_t)rem_m : (uint8_t)tm;
            tdesc.sp_cache_reset = (nt == 0u && mt == 0u) ? 1u : 0u;
            tdesc.reuse_epi      = (!bypass_epi && ((mt > 0u) || (per_ch == 0u && nt > 0u))) ? 1u : 0u;
            tdesc.reuse_lut      = (fused_l != 0u && !(nt == 0u && mt == 0u)) ? 1u : 0u;

            int rc = run_single_hal_op(ctx, 0u, &tdesc);
            if (rc != LITENPU_OK) {
                return rc;
            }
        }
    }
    return LITENPU_OK;
}

/* 3. Pointwise (`ADD`, `MUL`, `LUT_ACT`) & 2D DMA (`CONCAT`, `SLICE`, `PAD`, `RESIZE`) -------- */

int litenpu_hw_run_pointwise_or_dma_layer(
    litenpu_context_t          *ctx,
    const litenpu_layer_desc_t *layer,
    const int8_t               *src1_ptr,
    int8_t                     *out_ptr)
{
    uint32_t dma_bytes = (ctx->hw_caps.dma_bytes > 0u) ? (uint32_t)ctx->hw_caps.dma_bytes : 16u;
    uint32_t m_rows    = (uint32_t)layer->out_h * (uint32_t)layer->out_w;
    uint32_t s1_str    = rt_layer_src1_stride(ctx, layer);
    uint32_t dst_str   = rt_layer_dst_stride(ctx, layer);

    litenpu_tile_desc_t tdesc;
    litenpu_memset(&tdesc, 0, sizeof(tdesc));

    if (layer->op_type == (uint8_t)LITENPU_OP_ELEMWISE_ADD ||
        layer->op_type == (uint8_t)LITENPU_OP_ELEMWISE_MUL) {
        const int8_t  *src2_ptr = rt_arena_const_ptr(ctx, layer->in2_arena_off, rt_layer_in2_onchip(layer));
        const uint8_t *epi_ptr  = ctx->epilogue_blob + layer->epilogue_pkg_off;
        uint32_t       s2_str   = rt_layer_src2_stride(ctx, layer);
        uint8_t        pre_dt   = rt_pre_lut_dtype_code(layer);
        bool           bcast    = ((layer->flags & LITENPU_LAYER_FLAG_BROADCAST_IN2) != 0u);
        bool           flat     = ((layer->reserved5 & LITENPU_SUBFLAG_FLAT_STREAM) != 0u) ||
                                  (!bcast &&
                                   (layer->flags & (LITENPU_LAYER_FLAG_STRIDED_IN | LITENPU_LAYER_FLAG_STRIDED_OUT |
                                                    LITENPU_LAYER_FLAG_PAD64_IN   | LITENPU_LAYER_FLAG_PAD64_OUT)) == 0u &&
                                   (layer->reserved5 & LITENPU_SUBFLAG_STRIDED_IN2) == 0u &&
                                   (layer->reserved0 & LITENPU_R0_PAD64_IN2) == 0u &&
                                   (layer->out_c % dma_bytes) != 0u);
        uint8_t hw_op = (layer->op_type == (uint8_t)LITENPU_OP_ELEMWISE_ADD)
            ? (uint8_t)LITENPU_HW_OP_ELEMWISE_ADD
            : (uint8_t)LITENPU_HW_OP_ELEMWISE_MUL;

        init_tile_quant_fields(&tdesc, layer, hw_op, rt_in2_dtype_code(layer), pre_dt);
        tdesc.epi_base      = epi_ptr;
        tdesc.lut_base      = ((layer->flags & LITENPU_LAYER_FLAG_FUSED_LUT) != 0u) ? (epi_ptr + 64u) : NULL;
        tdesc.fused_lut     = ((layer->flags & LITENPU_LAYER_FLAG_FUSED_LUT) != 0u) ? 1u : 0u;
        tdesc.modifier_flag = bcast ? 1u : 0u;
        tdesc.pad_zp_cfg    = ((uint32_t)(uint8_t)layer->in_zp) | (((uint32_t)layer->reserved2) << 8);

        if (flat) {
            uint32_t total_aligned = rt_align_up_u32(m_rows * (uint32_t)layer->out_c, dma_bytes);
            return run_flat_1d_stream_op(ctx, &tdesc, src1_ptr, src2_ptr, out_ptr, total_aligned, 0u);
        }
        return run_chunked_2d_rows_op(
            ctx, &tdesc, m_rows, src1_ptr, s1_str, src2_ptr, s2_str, bcast,
            out_ptr, dst_str, rt_align_up_u32((uint32_t)layer->out_c, dma_bytes),
            0u, (tdesc.fused_lut != 0u), true
        );
    }

    if (layer->op_type == (uint8_t)LITENPU_OP_LUT_ACT) {
        const uint8_t *lut_ptr = ctx->epilogue_blob + layer->epilogue_pkg_off;
        bool flat = ((layer->reserved5 & LITENPU_SUBFLAG_FLAT_STREAM) != 0u) ||
                    ((layer->flags & (LITENPU_LAYER_FLAG_STRIDED_IN | LITENPU_LAYER_FLAG_STRIDED_OUT |
                                      LITENPU_LAYER_FLAG_PAD64_IN   | LITENPU_LAYER_FLAG_PAD64_OUT)) == 0u &&
                     (layer->out_c % dma_bytes) != 0u);

        tdesc.op_mode  = (uint8_t)LITENPU_HW_OP_LUT_ACT;
        tdesc.lut_base = lut_ptr;
        tdesc.epi_base = lut_ptr;

        if (flat) {
            uint32_t total_aligned = rt_align_up_u32(m_rows * (uint32_t)layer->out_c, dma_bytes);
            return run_flat_1d_stream_op(ctx, &tdesc, src1_ptr, NULL, out_ptr, total_aligned, 0u);
        }
        return run_chunked_2d_rows_op(
            ctx, &tdesc, m_rows, src1_ptr, s1_str, NULL, 0u, false,
            out_ptr, dst_str, rt_align_up_u32((uint32_t)layer->out_c, dma_bytes),
            0u, true, false
        );
    }

    if (layer->op_type == (uint8_t)LITENPU_OP_CONCAT) {
        uint32_t       offset   = (uint32_t)rt_aux_u16(layer);
        bool           use_lut  = ((layer->flags & LITENPU_LAYER_FLAG_FUSED_LUT) != 0u);
        const uint8_t *lut_ptr  = use_lut ? (ctx->epilogue_blob + layer->epilogue_pkg_off) : NULL;
        uint32_t       base_win = use_lut ? 0u : (uint32_t)LITENPU_DMA_OP_COPY_2D;

        tdesc.op_mode  = use_lut ? (uint8_t)LITENPU_HW_OP_LUT_ACT : (uint8_t)LITENPU_HW_OP_DMA_2D_OP;
        tdesc.lut_base = lut_ptr;
        tdesc.epi_base = lut_ptr;

        if ((layer->reserved5 & LITENPU_SUBFLAG_AXIS_H) != 0u) {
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
                base_win, use_lut, false
            );
        }

        if ((layer->reserved5 & LITENPU_SUBFLAG_AXIS_W) != 0u) {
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
            base_win, use_lut, false
        );
    }

    if (layer->op_type == (uint8_t)LITENPU_OP_SLICE) {
        uint32_t start_h = ((layer->pads_packed >> 24) & 0xFFu) |
                           (((layer->pads_packed >> 8) & 0xFFu) << 8);
        uint32_t start_w = ((layer->pads_packed >> 16) & 0xFFu) |
                           ((layer->pads_packed & 0xFFu) << 8);
        uint32_t start_c = (uint32_t)rt_aux_u16(layer);

        tdesc.op_mode    = (uint8_t)LITENPU_HW_OP_DMA_2D_OP;
        tdesc.window_cfg = (uint32_t)LITENPU_DMA_OP_COPY_2D;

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
            (uint32_t)LITENPU_DMA_OP_COPY_2D, false, false
        );
    }

    if (layer->op_type == (uint8_t)LITENPU_OP_PAD) {
        uint32_t pad_t     = (layer->pads_packed >> 24) & 0xFFu;
        uint32_t pad_l     = (layer->pads_packed >> 16) & 0xFFu;
        uint32_t out_row_b = (uint32_t)layer->out_w * dst_str;

        tdesc.op_mode        = (uint8_t)LITENPU_HW_OP_DMA_2D_OP;
        tdesc.out_base       = out_ptr;
        tdesc.out_row_stride = out_row_b;
        tdesc.k_len          = out_row_b;
        tdesc.spatial_cfg    = (uint32_t)layer->out_h;
        tdesc.window_cfg     = (uint32_t)LITENPU_DMA_OP_FILL_CONST;
        tdesc.pad_zp_cfg     = (uint32_t)layer->reserved2;
        int rc = run_single_hal_op(ctx, 0u, &tdesc);
        if (rc != LITENPU_OK) {
            return rc;
        }

        uint32_t in_row_b    = (uint32_t)layer->in_w * s1_str;
        tdesc.in_base        = src1_ptr;
        tdesc.out_base       = out_ptr + (((size_t)pad_t * layer->out_w + pad_l) * dst_str);
        tdesc.in_row_stride  = in_row_b;
        tdesc.out_row_stride = out_row_b;
        tdesc.k_len          = in_row_b;
        tdesc.spatial_cfg    = (uint32_t)layer->in_h;
        tdesc.window_cfg     = (uint32_t)LITENPU_DMA_OP_COPY_2D;
        return run_single_hal_op(ctx, 0u, &tdesc);
    }

    if (layer->op_type == (uint8_t)LITENPU_OP_RESIZE_NEAREST) {
        uint32_t sh = (uint32_t)((layer->reserved1 >> 4) & 0x0Fu);
        uint32_t sw = (uint32_t)(layer->reserved1 & 0x0Fu);
        if (sh == 0u && layer->in_h > 0u) {
            sh = (uint32_t)layer->out_h / (uint32_t)layer->in_h;
        }
        if (sw == 0u && layer->in_w > 0u) {
            sw = (uint32_t)layer->out_w / (uint32_t)layer->in_w;
        }

        tdesc.op_mode        = (uint8_t)LITENPU_HW_OP_DMA_2D_OP;
        tdesc.in_base        = src1_ptr;
        tdesc.out_base       = out_ptr;
        tdesc.in_row_stride  = (uint32_t)layer->in_w  * s1_str;
        tdesc.out_row_stride = (uint32_t)layer->out_w * dst_str;
        tdesc.k_len          = s1_str;
        tdesc.spatial_cfg    = (((uint32_t)layer->in_h) << 16) | ((uint32_t)layer->in_w);
        tdesc.window_cfg     = ((sh & 0x0Fu) << 20) | ((sw & 0x0Fu) << 16) | (uint32_t)LITENPU_DMA_OP_RESIZE_NN;
        return run_single_hal_op(ctx, 0u, &tdesc);
    }

    if (layer->op_type == (uint8_t)LITENPU_OP_GATHER) {
        const int8_t  *tbl_ptr = NULL;
        const uint8_t *idx_b   = NULL;
        uint32_t       tbl_str = 0u;
        uint32_t       row_bytes  = rt_align_up_u32(layer->out_c, dma_bytes);
        uint32_t       hw_out_str = ((layer->flags & (LITENPU_LAYER_FLAG_STRIDED_OUT | LITENPU_LAYER_FLAG_PAD64_OUT)) == 0u &&
                                     layer->n_padded >= row_bytes &&
                                     (layer->n_padded % dma_bytes) == 0u)
            ? (uint32_t)layer->n_padded
            : ((m_rows > 1u) ? dst_str : row_bytes);

        if ((layer->reserved0 & LITENPU_GATHER_R0_WEIGHT_TABLE) != 0u) {
            tbl_ptr = ctx->weights_blob + layer->weight_pkg_off;
            tbl_str = (layer->k_padded > 0u) ? (uint32_t)layer->k_padded : row_bytes;
            idx_b   = (const uint8_t *)src1_ptr;
        } else if ((layer->reserved0 & LITENPU_GATHER_R0_CONST_INDICES) != 0u) {
            tbl_ptr = src1_ptr;
            tbl_str = s1_str;
            idx_b   = (const uint8_t *)(ctx->weights_blob + layer->weight_pkg_off);
        } else {
            tbl_ptr = src1_ptr;
            tbl_str = s1_str;
            idx_b   = (const uint8_t *)rt_arena_const_ptr(ctx, layer->in2_arena_off, rt_layer_in2_onchip(layer));
        }

        uint32_t chunk_align  = dma_bytes / 4u;
        uint32_t max_gath_chk = (LITENPU_MAX_STREAM_ROWS_PER_OP / chunk_align) * chunk_align;
        if (max_gath_chk == 0u) {
            max_gath_chk = chunk_align;
        }

        uint32_t vocab_rows = layer->pads_packed;
        if (vocab_rows == 0u && (layer->reserved0 & LITENPU_GATHER_R0_WEIGHT_TABLE) == 0u) {
            vocab_rows = (uint32_t)layer->in_h * (uint32_t)layer->in_w;
        }
        tdesc.op_mode        = (uint8_t)LITENPU_HW_OP_DMA_2D_OP;
        tdesc.in_base        = tbl_ptr;
        tdesc.in_row_stride  = tbl_str;
        tdesc.out_row_stride = hw_out_str;
        tdesc.k_len          = row_bytes;
        tdesc.window_cfg     = (uint32_t)LITENPU_DMA_OP_GATHER_ROWS;
        tdesc.tile_coord     = vocab_rows;

        for (uint32_t r0 = 0u; r0 < m_rows; r0 += max_gath_chk) {
            uint32_t r_chunk     = ((m_rows - r0) > max_gath_chk) ? max_gath_chk : (m_rows - r0);
            tdesc.in2_base       = idx_b   + ((size_t)r0 * 4u);
            tdesc.out_base       = out_ptr + ((size_t)r0 * hw_out_str);
            tdesc.out_row_stride = (r_chunk > 1u) ? hw_out_str : row_bytes;
            tdesc.spatial_cfg    = r_chunk & 0xFFFFu;
            int rc = run_single_hal_op(ctx, 0u, &tdesc);
            if (rc != LITENPU_OK) {
                return rc;
            }
        }
        return LITENPU_OK;
    }

    return LITENPU_ERR_UNSUPPORTED_OP;
}

/* 4. Transformer (`BMM_DYN`, `TRANSPOSE_2D`, `LAYERNORM`, `RMSNORM`, `ROW_SOFTMAX`) ------------ */

int litenpu_hw_run_bmm_layer(
    litenpu_context_t          *ctx,
    const litenpu_layer_desc_t *layer,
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
    uint32_t out_str  = ((layer->flags & LITENPU_LAYER_FLAG_PAD64_OUT) != 0u)
        ? rt_layer_dst_stride(ctx, layer)
        : n_padded;
    uint32_t b_rows   = rt_layer_bmm_src2_rows_per_batch(layer);
    uint32_t m_tiles  = (m_per_b + tm - 1u) / tm;
    uint32_t n_tiles  = n_padded / tn;

    uint8_t trans_b = ((layer->flags & LITENPU_LAYER_FLAG_TRANSPOSE_B) != 0u) ? 1u : 0u;
    bool    bcast_b = ((layer->flags & LITENPU_LAYER_FLAG_BROADCAST_IN2) != 0u);
    uint8_t per_ch  = ((layer->flags & LITENPU_LAYER_FLAG_PER_CHANNEL_REQ) != 0u) ? 1u : 0u;
    uint8_t fused_l = ((layer->flags & LITENPU_LAYER_FLAG_FUSED_LUT) != 0u) ? 1u : 0u;
    uint8_t b_dt    = rt_in2_dtype_code(layer);
    uint8_t pre_dt  = rt_pre_lut_dtype_code(layer);

    const int8_t  *src2_base = rt_arena_const_ptr(ctx, layer->in2_arena_off, rt_layer_in2_onchip(layer));
    const uint8_t *epi_base  = ctx->epilogue_blob + layer->epilogue_pkg_off;
    const uint8_t *lut_ptr   = NULL;
    if (fused_l != 0u) {
        size_t epi_rec_b = (per_ch != 0u)
            ? ((size_t)n_padded * sizeof(litenpu_channel_epilogue_t))
            : sizeof(litenpu_channel_epilogue_t);
        lut_ptr = epi_base + rt_align_up_size(epi_rec_b, LITENPU_ALIGN_BYTES);
    }

    uint32_t k_step_max = (ctx->max_k_chunk / tk) * tk;
    if (k_step_max < tk) {
        k_step_max = tk;
    }

    uint32_t pad_zp_word         = ((uint32_t)(uint8_t)layer->in_zp) | (((uint32_t)layer->reserved2) << 8);
    uint8_t  eng_lut_loaded_mask = 0u;
    uint32_t epi_nt_step         = (per_ch != 0u) ? (tn * (uint32_t)sizeof(litenpu_channel_epilogue_t)) : 0u;
    uint32_t s1_m1_str           = rt_align_up_u32(s1_str, dma_bytes);

    if (fast_dma_emit_available(
            ctx, src1_ptr, src2_base, epi_base, out_ptr,
            (fused_l != 0u) ? lut_ptr : NULL)) {
        uint32_t a_dma0 = 0u, b_dma0 = 0u, epi_dma = 0u, c_dma0 = 0u, lut_dma = 0u;
        uint8_t  a_sp   = 0u, b_sp   = 0u, epi_sp  = 0u, c_sp   = 0u, lut_sp  = 0u;
        int rc = resolve_base_dma_once(src1_ptr,  &a_dma0,  &a_sp);
        if (rc == LITENPU_OK) rc = resolve_base_dma_once(src2_base, &b_dma0,  &b_sp);
        if (rc == LITENPU_OK) rc = resolve_base_dma_once(epi_base,  &epi_dma, &epi_sp);
        if (rc == LITENPU_OK) rc = resolve_base_dma_once(out_ptr,   &c_dma0,  &c_sp);
        if (rc == LITENPU_OK && fused_l != 0u) rc = resolve_base_dma_once(lut_ptr, &lut_dma, &lut_sp);
        if (rc != LITENPU_OK) {
            return rc;
        }

        uint32_t w15_base = litenpu_pack_addr_space_cfg(
            a_sp, (fused_l != 0u) ? lut_sp : 0u, epi_sp, c_sp, b_sp, 0u,
            0u, 0u, (uint8_t)LITENPU_DESC_OP_TILE
        );
        uint32_t base_fl = make_flags_base((uint8_t)LITENPU_HW_OP_BMM_DYN, layer->in_dtype, b_dt, pre_dt,
                                           per_ch, fused_l, 0u, trans_b, 0u);
        uint32_t quant_w = make_quant_word(layer, pre_dt);

        uint32_t kv_rep = (layer->kernel_packed > 1u) ? (uint32_t)layer->kernel_packed : 1u;
        bool first_bmm = true;
        for (uint32_t b = 0u; b < batch; ++b) {
            uint32_t b_head = bcast_b ? 0u : (b / kv_rep);
            uint32_t a_mat = a_dma0 + (b * m_per_b * s1_str);
            uint32_t b_mat = b_dma0 + (b_head * b_rows * s2_str);
            uint32_t c_mat = c_dma0 + (b * m_per_b * out_str);

            for (uint32_t nt = 0u; nt < n_tiles; ++nt) {
                uint32_t rem_n  = (n_cols > (nt * tn)) ? (n_cols - (nt * tn)) : 0u;
                uint32_t n_val  = (rem_n < tn) ? rem_n : 0u;
                uint32_t epi_nt = epi_dma + (nt * epi_nt_step);

                for (uint32_t mt = 0u; mt < m_tiles; ++mt) {
                    uint32_t rem_m   = m_per_b - (mt * tm);
                    uint32_t m_val   = (rem_m < tm) ? rem_m : tm;
                    uint32_t m_field = (m_val == tm) ? 0u : ((m_val & 0xFFu) << 16);
                    uint32_t in_str  = (m_val > 1u) ? s1_str : s1_m1_str;
                    uint32_t c_tile  = c_mat + (mt * tm * out_str) + (nt * tn);

                    for (uint32_t k_off = 0u; k_off < k_padded; k_off += k_step_max) {
                        uint32_t k_rem   = k_padded - k_off;
                        uint32_t k_chunk = (k_rem > k_step_max) ? k_step_max : k_rem;
                        uint8_t  is_out  = ((k_off + k_chunk) >= k_padded) ? 1u : 0u;
                        uint32_t k_val   = (k_cols < (k_off + k_chunk))
                            ? ((k_cols > k_off) ? (k_cols - k_off) : 0u)
                            : 0u;
                        uint32_t q_flags = quant_w;
                        if (is_out != 0u) {
                            if ((mt > 0u) || (per_ch == 0u && !first_bmm)) {
                                q_flags |= LITENPU_QUANT_REUSE_EPI;
                            }
                            first_bmm = false;
                            if (fused_l != 0u) {
                                if ((eng_lut_loaded_mask & 1u) != 0u) {
                                    q_flags |= LITENPU_QUANT_REUSE_LUT;
                                } else {
                                    eng_lut_loaded_mask |= 1u;
                                }
                            }
                        }

                        litenpu_hw_tile_desc_t *d = NULL;
                        rc = reserve_ring_slot(ctx, &d);
                        if (rc != LITENPU_OK) {
                            return rc;
                        }
                        d->flags          = base_fl | m_field |
                            ((k_off == 0u) ? LITENPU_FLAG_ACCUM_INIT : 0u) |
                            ((is_out != 0u) ? LITENPU_FLAG_ACCUM_OUT : 0u);
                        d->in_base        = a_mat + (mt * tm * s1_str) + k_off;
                        d->weight_base    = (fused_l != 0u) ? lut_dma : 0u;
                        d->epi_base       = epi_nt;
                        d->out_base       = c_tile;
                        d->in_row_stride  = in_str;
                        d->out_row_stride = out_str;
                        d->k_len          = k_chunk;
                        d->quant_cfg      = q_flags;
                        d->in2_base       = (trans_b != 0u)
                            ? (b_mat + (nt * tn * s2_str) + k_off)
                            : (b_mat + (k_off * s2_str) + (nt * tn));
                        d->in2_stride     = s2_str;
                        d->spatial_cfg    = k_val;
                        d->window_cfg     = 0u;
                        d->pad_zp_cfg     = pad_zp_word;
                        d->tile_coord     = n_val;
                        d->addr_space_cfg = w15_base;
                    }
                }
            }
        }
        *hw_out_bytes_out  = rt_align_up_u32(batch * m_per_b * out_str, dma_bytes);
        *hw_out_stride_out = out_str;
        return LITENPU_OK;
    }

    litenpu_tile_desc_t tdesc;
    litenpu_memset(&tdesc, 0, sizeof(tdesc));
    init_tile_quant_fields(&tdesc, layer, (uint8_t)LITENPU_HW_OP_BMM_DYN, b_dt, pre_dt);
    tdesc.lut_base       = lut_ptr;
    tdesc.in2_stride     = s2_str;
    tdesc.out_row_stride = out_str;
    tdesc.pad_zp_cfg     = pad_zp_word;
    tdesc.per_channel    = per_ch;
    tdesc.fused_lut      = fused_l;
    tdesc.modifier_flag  = trans_b;

    uint32_t kv_rep = (layer->kernel_packed > 1u) ? (uint32_t)layer->kernel_packed : 1u;
    for (uint32_t b = 0u; b < batch; ++b) {
        uint32_t      b_head = bcast_b ? 0u : (b / kv_rep);
        const int8_t *a_mat  = src1_ptr + ((size_t)b * m_per_b * s1_str);
        const int8_t *b_mat  = src2_base + ((size_t)b_head * b_rows * s2_str);
        int8_t       *c_mat  = out_ptr + ((size_t)b * m_per_b * out_str);

        for (uint32_t nt = 0u; nt < n_tiles; ++nt) {
            uint32_t rem_n    = (n_cols > (nt * tn)) ? (n_cols - (nt * tn)) : 0u;
            uint8_t  n_val    = (rem_n < tn) ? (uint8_t)rem_n : 0u;
            tdesc.epi_base    = epi_base + ((size_t)nt * epi_nt_step);
            tdesc.tile_coord  = (uint32_t)n_val;

            for (uint32_t mt = 0u; mt < m_tiles; ++mt) {
                uint32_t rem_m        = m_per_b - (mt * tm);
                uint8_t  m_val        = (rem_m < tm) ? (uint8_t)rem_m : (uint8_t)tm;
                uint8_t  engine_id    = (uint8_t)(((m_tiles >= n_tiles) ? mt : nt) % num_eng);
                tdesc.out_base        = c_mat + ((size_t)(mt * tm) * out_str) + (size_t)(nt * tn);
                tdesc.in_row_stride   = (m_val > 1u) ? s1_str : s1_m1_str;
                tdesc.m_valid         = (m_val == tm) ? 0u : m_val;

                for (uint32_t k_off = 0u; k_off < k_padded; k_off += k_step_max) {
                    uint32_t k_rem   = k_padded - k_off;
                    uint32_t k_chunk = (k_rem > k_step_max) ? k_step_max : k_rem;
                    uint8_t  is_out  = ((k_off + k_chunk) >= k_padded) ? 1u : 0u;
                    uint32_t k_val   = (k_cols < (k_off + k_chunk))
                        ? ((k_cols > k_off) ? (k_cols - k_off) : 0u)
                        : 0u;

                    tdesc.in_base     = a_mat + ((size_t)(mt * tm) * s1_str) + (size_t)k_off;
                    tdesc.in2_base    = (trans_b != 0u)
                        ? (b_mat + ((size_t)(nt * tn) * s2_str) + (size_t)k_off)
                        : (b_mat + ((size_t)k_off * s2_str) + (size_t)(nt * tn));
                    tdesc.k_len       = k_chunk;
                    tdesc.spatial_cfg = k_val;
                    tdesc.accum_init  = (k_off == 0u) ? 1u : 0u;
                    tdesc.accum_out   = is_out;
                    tdesc.reuse_epi   = (is_out != 0u && num_eng <= 1u &&
                                         ((mt > 0u) || (per_ch == 0u && (b > 0u || nt > 0u)))) ? 1u : 0u;
                    tdesc.reuse_lut   = 0u;
                    tdesc.window_cfg  = 0u;
                    if (is_out != 0u && fused_l != 0u) {
                        if ((eng_lut_loaded_mask & (uint8_t)(1u << engine_id)) != 0u) {
                            tdesc.reuse_lut = 1u;
                        } else {
                            eng_lut_loaded_mask |= (uint8_t)(1u << engine_id);
                        }
                    }

                    int rc = run_single_hal_op(ctx, engine_id, &tdesc);
                    if (rc != LITENPU_OK) {
                        return rc;
                    }
                }
            }
        }
    }

    *hw_out_bytes_out  = rt_align_up_u32(batch * m_per_b * out_str, dma_bytes);
    *hw_out_stride_out = out_str;
    return LITENPU_OK;
}

int litenpu_hw_run_transpose_layer(
    litenpu_context_t          *ctx,
    const litenpu_layer_desc_t *layer,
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
    if (trc != LITENPU_OK) {
        return trc;
    }

    if (layer->reserved0 == (uint8_t)LITENPU_TRANSPOSE_SUBOP_MAT2D) {
        uint32_t m_rows     = (uint32_t)layer->out_c;
        uint32_t n_cols     = (uint32_t)layer->in_c;
        uint32_t m_tiles    = (m_rows + tm - 1u) / tm;
        uint32_t n_tiles    = (n_cols + tn - 1u) / tn;
        uint32_t hw_out_str = ((layer->flags & (LITENPU_LAYER_FLAG_STRIDED_OUT | LITENPU_LAYER_FLAG_PAD64_OUT)) != 0u &&
                               dst_str >= rt_align_up_u32(m_rows, tm) &&
                               (dst_str % dma_bytes) == 0u)
            ? dst_str
            : rt_align_up_u32(m_rows, tm);
        uint8_t out_dt = rt_out_dtype_code(layer);

        if (fast_dma_emit_available(ctx, src1_ptr, out_ptr, NULL, NULL, NULL)) {
            uint32_t src_dma = 0u, dst_dma = 0u;
            uint8_t  src_sp  = 0u, dst_sp  = 0u;
            int rc = resolve_base_dma_once(src1_ptr, &src_dma, &src_sp);
            if (rc == LITENPU_OK) rc = resolve_base_dma_once(out_ptr, &dst_dma, &dst_sp);
            if (rc != LITENPU_OK) {
                return rc;
            }
            uint32_t w15_base = litenpu_pack_addr_space_cfg(
                src_sp, 0u, 0u, dst_sp, 0u, 0u,
                0u, 0u, (uint8_t)LITENPU_DESC_OP_TILE
            );
            uint32_t base_fl = make_flags_base((uint8_t)LITENPU_HW_OP_TRANSPOSE_2D, layer->in_dtype,
                                               (uint8_t)LITENPU_DTYPE_INT8, out_dt, 0u, 0u, 0u, 0u, 0u);
            uint32_t pad_w   = (uint32_t)(uint8_t)layer->in_zp;

            for (uint32_t b = 0u; b < batch; ++b) {
                uint32_t b_src = src_dma + (b * m_rows * s1_str);
                uint32_t b_dst = dst_dma + (b * n_cols * hw_out_str);

                for (uint32_t nt = 0u; nt < n_tiles; ++nt) {
                    uint32_t rem_n  = n_cols - (nt * tn);
                    uint32_t eff_n  = (rem_n < tn) ? rem_n : 0u;
                    uint32_t dst_nt = b_dst + (nt * tn * hw_out_str);

                    for (uint32_t mt = 0u; mt < m_tiles; ++mt) {
                        uint32_t rem_m = m_rows - (mt * tm);
                        uint32_t eff_m = (rem_m < tm) ? rem_m : 0u;

                        litenpu_hw_tile_desc_t *d = NULL;
                        rc = reserve_ring_slot(ctx, &d);
                        if (rc != LITENPU_OK) {
                            return rc;
                        }
                        d->flags          = base_fl | ((eff_m & 0xFFu) << 16);
                        d->in_base        = b_src + (mt * tm * s1_str) + (nt * tn);
                        d->weight_base    = 0u;
                        d->epi_base       = 0u;
                        d->out_base       = dst_nt + (mt * tm);
                        d->in_row_stride  = s1_str;
                        d->out_row_stride = hw_out_str;
                        d->k_len          = 0u;
                        d->quant_cfg      = 0u;
                        d->in2_base       = 0u;
                        d->in2_stride     = 0u;
                        d->spatial_cfg    = 0u;
                        d->window_cfg     = 0u;
                        d->pad_zp_cfg     = pad_w;
                        d->tile_coord     = eff_n;
                        d->addr_space_cfg = w15_base;
                    }
                }
            }
            *hw_out_bytes_out  = rt_align_up_u32(batch * n_cols * hw_out_str, dma_bytes);
            *hw_out_stride_out = hw_out_str;
            return LITENPU_OK;
        }

        litenpu_tile_desc_t tdesc;
        litenpu_memset(&tdesc, 0, sizeof(tdesc));
        tdesc.op_mode        = (uint8_t)LITENPU_HW_OP_TRANSPOSE_2D;
        tdesc.in_row_stride  = s1_str;
        tdesc.out_row_stride = hw_out_str;
        tdesc.in_dtype       = layer->in_dtype;
        tdesc.out_dtype      = out_dt;
        tdesc.pad_zp_cfg     = (uint32_t)(uint8_t)layer->in_zp;

        for (uint32_t b = 0u; b < batch; ++b) {
            const int8_t *b_src = src1_ptr + ((size_t)b * m_rows * s1_str);
            int8_t       *b_dst = out_ptr  + ((size_t)b * n_cols * hw_out_str);

            for (uint32_t nt = 0u; nt < n_tiles; ++nt) {
                uint32_t rem_n   = n_cols - (nt * tn);
                uint32_t eff_n   = (rem_n < tn) ? rem_n : tn;
                tdesc.tile_coord = (eff_n < tn) ? eff_n : 0u;

                for (uint32_t mt = 0u; mt < m_tiles; ++mt) {
                    uint32_t rem_m = m_rows - (mt * tm);
                    uint32_t eff_m = (rem_m < tm) ? rem_m : tm;
                    tdesc.in_base  = b_src + ((size_t)(mt * tm) * s1_str) + (size_t)(nt * tn);
                    tdesc.out_base = b_dst + ((size_t)(nt * tn) * hw_out_str) + (size_t)(mt * tm);
                    tdesc.m_valid  = (eff_m < tm) ? (uint8_t)eff_m : 0u;

                    int rc = run_single_hal_op(ctx, 0u, &tdesc);
                    if (rc != LITENPU_OK) {
                        return rc;
                    }
                }
            }
        }

        *hw_out_bytes_out  = rt_align_up_u32(batch * n_cols * hw_out_str, dma_bytes);
        *hw_out_stride_out = hw_out_str;
        return LITENPU_OK;
    }

    uint32_t d1        = (uint32_t)layer->out_w;
    uint32_t d2        = (uint32_t)layer->in_w;
    uint32_t row_bytes = rt_align_up_u32(layer->in_c, dma_bytes);

    litenpu_tile_desc_t tdesc;
    litenpu_memset(&tdesc, 0, sizeof(tdesc));
    tdesc.op_mode = (uint8_t)LITENPU_HW_OP_DMA_2D_OP;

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
                    row_bytes, (uint32_t)LITENPU_DMA_OP_COPY_2D, false, false
                );
                if (rc != LITENPU_OK) {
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
                    row_bytes, (uint32_t)LITENPU_DMA_OP_COPY_2D, false, false
                );
                if (rc != LITENPU_OK) {
                    return rc;
                }
            }
        }
    }

    *hw_out_bytes_out  = rt_align_up_u32(batch * out_r * dst_str, dma_bytes);
    *hw_out_stride_out = dst_str;
    return LITENPU_OK;
}

int litenpu_hw_run_norm_or_softmax_layer(
    litenpu_context_t          *ctx,
    const litenpu_layer_desc_t *layer,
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
    uint32_t hw_out_str = ((layer->flags & (LITENPU_LAYER_FLAG_STRIDED_OUT | LITENPU_LAYER_FLAG_PAD64_OUT)) == 0u &&
                           layer->n_padded >= row_bytes &&
                           (layer->n_padded % dma_bytes) == 0u)
        ? (uint32_t)layer->n_padded
        : ((m_rows > 1u) ? dst_str : row_bytes);

    uint8_t out_dt = rt_out_dtype_code(layer);
    uint8_t per_ch = ((layer->flags & LITENPU_LAYER_FLAG_PER_CHANNEL_REQ) != 0u) ? 1u : 0u;
    uint8_t hw_op  = (uint8_t)LITENPU_HW_OP_ROW_SOFTMAX;
    if (layer->op_type == (uint8_t)LITENPU_OP_LAYERNORM) {
        hw_op = (uint8_t)LITENPU_HW_OP_LAYERNORM;
    } else if (layer->op_type == (uint8_t)LITENPU_OP_RMSNORM) {
        hw_op = (uint8_t)LITENPU_HW_OP_RMSNORM;
    }

    litenpu_tile_desc_t tdesc;
    litenpu_memset(&tdesc, 0, sizeof(tdesc));
    init_tile_quant_fields(&tdesc, layer, hw_op, (uint8_t)LITENPU_DTYPE_INT8, out_dt);
    tdesc.per_channel = per_ch;
    tdesc.epi_base    = ctx->epilogue_blob + layer->epilogue_pkg_off;
    tdesc.k_len       = row_bytes;
    tdesc.pad_zp_cfg  = (uint32_t)(uint8_t)layer->in_zp;

    bool causal_sm = (layer->op_type == (uint8_t)LITENPU_OP_SOFTMAX) &&
                     ((layer->reserved0 & LITENPU_SOFTMAX_R0_CAUSAL_MASK) != 0u);
    if (causal_sm) {
        uint32_t num_heads = (layer->out_h > 0u) ? (uint32_t)layer->out_h : 1u;
        uint32_t s_q       = (layer->out_w > 0u) ? (uint32_t)layer->out_w : 1u;
        uint32_t c_base    = (rt_aux_u16(layer) > 0u) ? (uint32_t)rt_aux_u16(layer) : 1u;
        tdesc.window_cfg   = LITENPU_NORM_AUX_CAUSAL_ROW_INC;
        tdesc.tile_coord   = ch & 0xFFFFu;

        for (uint32_t h = 0u; h < num_heads; ++h) {
            uint32_t head_r0 = h * s_q;
            for (uint32_t r0 = 0u; r0 < s_q; r0 += LITENPU_MAX_STREAM_ROWS_PER_OP) {
                uint32_t r_chunk = ((s_q - r0) > LITENPU_MAX_STREAM_ROWS_PER_OP)
                    ? LITENPU_MAX_STREAM_ROWS_PER_OP
                    : (s_q - r0);
                uint32_t c_start = c_base + r0;
                if (c_start > ch) {
                    c_start = ch;
                }
                uint32_t g_row       = head_r0 + r0;
                tdesc.in_base        = src1_ptr + ((size_t)g_row * s1_str);
                tdesc.out_base       = out_ptr  + ((size_t)g_row * hw_out_str);
                tdesc.in_row_stride  = (r_chunk > 1u) ? s1_str     : row_bytes;
                tdesc.out_row_stride = (r_chunk > 1u) ? hw_out_str : row_bytes;
                tdesc.spatial_cfg    = ((c_start & 0xFFFFu) << 16) | (r_chunk & 0xFFFFu);
                int rc = run_single_hal_op(ctx, 0u, &tdesc);
                if (rc != LITENPU_OK) {
                    return rc;
                }
            }
        }
    } else {
        for (uint32_t r0 = 0u; r0 < m_rows; r0 += LITENPU_MAX_STREAM_ROWS_PER_OP) {
            uint32_t r_chunk = ((m_rows - r0) > LITENPU_MAX_STREAM_ROWS_PER_OP)
                ? LITENPU_MAX_STREAM_ROWS_PER_OP
                : (m_rows - r0);
            tdesc.in_base        = src1_ptr + ((size_t)r0 * s1_str);
            tdesc.out_base       = out_ptr  + ((size_t)r0 * hw_out_str);
            tdesc.in_row_stride  = (r_chunk > 1u) ? s1_str     : row_bytes;
            tdesc.out_row_stride = (r_chunk > 1u) ? hw_out_str : row_bytes;
            tdesc.spatial_cfg    = ((ch & 0xFFFFu) << 16) | (r_chunk & 0xFFFFu);
            int rc = run_single_hal_op(ctx, 0u, &tdesc);
            if (rc != LITENPU_OK) {
                return rc;
            }
        }
    }

    *hw_out_bytes_out  = rt_align_up_u32(((m_rows - 1u) * hw_out_str) + row_bytes, dma_bytes);
    *hw_out_stride_out = hw_out_str;
    return LITENPU_OK;
}
