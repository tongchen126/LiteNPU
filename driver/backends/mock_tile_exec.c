/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Freestanding, thread-safe, per-core ABI v3 `HWTileDesc` tile math executor
 * for `backend_mock.c` (0-ULP bit-exact with RTL and `litenpu_hal_sw.c`).
 */

#include "mock_tile_exec.h"

/* Internal Freestanding Helpers ---------------------------------------------------------------- */

static void mte_memset(void *dst, uint8_t val, size_t n)
{
    uint8_t *d = (uint8_t *)dst;
    size_t i;
    for (i = 0u; i < n; ++i) {
        d[i] = val;
    }
}

static void mte_memcpy(void *dst, const void *src, size_t n)
{
    uint8_t       *d = (uint8_t *)dst;
    const uint8_t *s = (const uint8_t *)src;
    size_t i;
    for (i = 0u; i < n; ++i) {
        d[i] = s[i];
    }
}

static void mte_memmove(void *dst, const void *src, size_t n)
{
    uint8_t       *d = (uint8_t *)dst;
    const uint8_t *s = (const uint8_t *)src;
    size_t i;
    if (d == s || n == 0u) {
        return;
    }
    if (d < s || d >= (s + n)) {
        for (i = 0u; i < n; ++i) {
            d[i] = s[i];
        }
    } else {
        for (i = n; i > 0u; --i) {
            d[i - 1u] = s[i - 1u];
        }
    }
}

static uint16_t mte_load_le16(const uint8_t *p)
{
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static uint32_t mte_load_le32(const uint8_t *p)
{
    return (uint32_t)p[0] |
           ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

static litenpu_channel_epilogue_t mte_read_epi_buf(const uint8_t *buf, uint32_t index)
{
    litenpu_channel_epilogue_t rec;
    const uint8_t *p = buf + ((size_t)index * LITENPU_CHANNEL_EPILOGUE_BYTES);
    rec.effective_bias = (int32_t)mte_load_le32(p + 0u);
    rec.mult           = (int32_t)mte_load_le32(p + 4u);
    rec.rshift         = p[8];
    rec.w_zp           = (int8_t)p[9];
    rec.reserved[0]    = p[10];
    rec.reserved[1]    = p[11];
    return rec;
}

static int8_t mte_requantize_scalar(
    int32_t acc_i32,
    int32_t effective_bias,
    int32_t mult,
    uint8_t rshift,
    int8_t  out_zp,
    int16_t clamp_min,
    int16_t clamp_max)
{
    int64_t acc    = (int64_t)acc_i32 + (int64_t)effective_bias;
    int64_t prod   = (rshift > 62u) ? 0 : (acc * (int64_t)mult);
    uint8_t sh     = (rshift > 62u) ? 0u : rshift;
    int64_t nudged = (sh > 0u) ? (prod + ((int64_t)1 << (sh - 1u))) : prod;
    int64_t scaled = ((sh > 0u) ? (nudged >> sh) : nudged) + (int64_t)out_zp;

    if (scaled < (int64_t)clamp_min) {
        scaled = (int64_t)clamp_min;
    }
    if (scaled > (int64_t)clamp_max) {
        scaled = (int64_t)clamp_max;
    }
    return (int8_t)(int32_t)scaled;
}

static uint64_t mte_isqrt_u64(uint64_t n)
{
    uint64_t x   = n;
    uint64_t res = 0u;
    uint64_t bit = (uint64_t)1u << 60;

    while (bit > x) {
        bit >>= 2;
    }
    while (bit != 0u) {
        if (x >= (res + bit)) {
            x   -= (res + bit);
            res  = (res >> 1) + bit;
        } else {
            res >>= 1;
        }
        bit >>= 2;
    }
    return res;
}

static const uint16_t k_mte_softmax_exp_lut_tail[377] = {
    63520u, 61565u, 59671u, 57835u, 56056u, 54331u, 52660u, 51039u, 49469u, 47947u, 46472u, 45042u,
    43656u, 42313u, 41011u, 39750u, 38527u, 37341u, 36192u, 35079u, 34000u, 32954u, 31940u, 30957u,
    30005u, 29081u, 28187u, 27319u, 26479u, 25664u, 24875u, 24109u, 23368u, 22649u, 21952u, 21276u,
    20622u, 19987u, 19372u, 18776u, 18199u, 17639u, 17096u, 16570u, 16060u, 15566u, 15087u, 14623u,
    14173u, 13737u, 13314u, 12905u, 12508u, 12123u, 11750u, 11388u, 11038u, 10698u, 10369u, 10050u,
     9741u,  9441u,  9151u,  8869u,  8596u,  8332u,  8076u,  7827u,  7586u,  7353u,  7127u,  6907u,
     6695u,  6489u,  6289u,  6096u,  5908u,  5726u,  5550u,  5380u,  5214u,  5054u,  4898u,  4747u,
     4601u,  4460u,  4323u,  4190u,  4061u,  3936u,  3815u,  3697u,  3584u,  3473u,  3366u,  3263u,
     3162u,  3065u,  2971u,  2879u,  2791u,  2705u,  2622u,  2541u,  2463u,  2387u,  2314u,  2243u,
     2174u,  2107u,  2042u,  1979u,  1918u,  1859u,  1802u,  1746u,  1693u,  1641u,  1590u,  1541u,
     1494u,  1448u,  1403u,  1360u,  1318u,  1278u,  1238u,  1200u,  1163u,  1128u,  1093u,  1059u,
     1027u,   995u,   964u,   935u,   906u,   878u,   851u,   825u,   800u,   775u,   751u,   728u,
      706u,   684u,   663u,   642u,   623u,   604u,   585u,   567u,   550u,   533u,   516u,   500u,
      485u,   470u,   456u,   442u,   428u,   415u,   402u,   390u,   378u,   366u,   355u,   344u,
      333u,   323u,   313u,   303u,   294u,   285u,   276u,   268u,   260u,   252u,   244u,   236u,
      229u,   222u,   215u,   209u,   202u,   196u,   190u,   184u,   178u,   173u,   168u,   162u,
      157u,   153u,   148u,   143u,   139u,   135u,   131u,   127u,   123u,   119u,   115u,   112u,
      108u,   105u,   102u,    99u,    95u,    93u,    90u,    87u,    84u,    82u,    79u,    77u,
       74u,    72u,    70u,    68u,    66u,    64u,    62u,    60u,    58u,    56u,    54u,    53u,
       51u,    50u,    48u,    47u,    45u,    44u,    42u,    41u,    40u,    39u,    37u,    36u,
       35u,    34u,    33u,    32u,    31u,    30u,    29u,    28u,    27u,    27u,    26u,    25u,
       24u,    23u,    23u,    22u,    21u,    21u,    20u,    19u,    19u,    18u,    18u,    17u,
       17u,    16u,    16u,    15u,    15u,    14u,    14u,    13u,    13u,    13u,    12u,    12u,
       11u,    11u,    11u,    10u,    10u,    10u,     9u,     9u,     9u,     9u,     8u,     8u,
        8u,     8u,     7u,     7u,     7u,     7u,     6u,     6u,     6u,     6u,     6u,     6u,
        5u,     5u,     5u,     5u,     5u,     5u,     4u,     4u,     4u,     4u,     4u,     4u,
        4u,     4u,     3u,     3u,     3u,     3u,     3u,     3u,     3u,     3u,     3u,     3u,
        3u,     2u,     2u,     2u,     2u,     2u,     2u,     2u,     2u,     2u,     2u,     2u,
        2u,     2u,     2u,     2u,     2u,     1u,     1u,     1u,     1u,     1u,     1u,     1u,
        1u,     1u,     1u,     1u,     1u,     1u,     1u,     1u,     1u,     1u,     1u,     1u,
        1u,     1u,     1u,     1u,     1u,     1u,     1u,     1u,     1u,     1u,     1u,     1u,
        1u,     1u,     1u,     1u,     1u
};

static uint32_t mte_softmax_exp_q16(uint64_t idx)
{
    if (idx == 0u) {
        return 65536u;
    }
    if (idx >= 378u) {
        return 0u;
    }
    return (uint32_t)k_mte_softmax_exp_lut_tail[(size_t)(idx - 1u)];
}

static int mte_is_valid_8bit_dtype(uint8_t dt, uint32_t dtype_mask)
{
    if (dt != (uint8_t)LITENPU_DTYPE_INT8 && dt != (uint8_t)LITENPU_DTYPE_UINT8) {
        return 0;
    }
    return ((dtype_mask & (1u << dt)) != 0u) ? 1 : 0;
}

static int mte_w4_is_double_k(uint32_t tk, uint32_t sk, uint32_t ln, uint32_t dma_bytes)
{
    if (sk == 0u || dma_bytes == 0u) {
        return 0;
    }
    return ((((tk / sk) % 2u) == 0u) &&
            ((dma_bytes / sk) >= 2u) &&
            ((ln * sk) >= dma_bytes)) ? 1 : 0;
}

static int32_t mte_decode_nibble_s4(uint8_t nib_u4, int is_u4)
{
    uint8_t x = (uint8_t)((nib_u4 & 0x0Fu) ^ (is_u4 ? 0x08u : 0x00u));
    return (x >= 8u) ? ((int32_t)x - 16) : (int32_t)x;
}

static void mte_decode_group_param_u16(const uint8_t *p, uint32_t *g_mult_out, int32_t *g_wzp_out)
{
    uint16_t w16 = mte_load_le16(p);
    uint16_t r6  = (uint16_t)((w16 >> 10) & 0x3Fu);
    *g_mult_out  = (uint32_t)(w16 & 0x03FFu);
    *g_wzp_out   = (r6 >= 32u) ? ((int32_t)r6 - 64) : (int32_t)r6;
}

static int32_t mte_read_packed_w4_elem(
    const uint8_t *ktile_bytes,
    uint32_t       tn,
    uint32_t       tk,
    uint32_t       simd_k,
    uint32_t       lanes_n,
    int            double_k,
    int            is_u4,
    uint32_t       nl,
    uint32_t       kl)
{
    uint32_t n_groups   = tn / lanes_n;
    uint32_t ng         = nl / lanes_n;
    uint32_t lane       = nl % lanes_n;
    uint32_t ks         = kl / simd_k;
    uint32_t s          = kl % simd_k;
    uint32_t nibble_idx = double_k
        ? ((((((ks >> 1) * n_groups + ng) * lanes_n + lane) * 2u + (ks & 1u)) * simd_k) + s)
        : ((((ks * n_groups + ng) * lanes_n + lane) * simd_k) + s);
    uint8_t raw_b = ktile_bytes[nibble_idx >> 1];
    uint8_t nib   = ((nibble_idx & 1u) != 0u) ? (uint8_t)(raw_b >> 4) : (uint8_t)(raw_b & 0x0Fu);
    (void)tk;
    return mte_decode_nibble_s4(nib, is_u4);
}

static int mte_fail_cfg(uint32_t *hw_err_mask_out)
{
    if (hw_err_mask_out != NULL) {
        *hw_err_mask_out = LITENPU_STATUS_CFG_ERR;
    }
    return LITENPU_ERR_HAL_CFG;
}

static int mte_fail_dma(uint32_t *hw_err_mask_out, uint32_t err_st)
{
    if (hw_err_mask_out != NULL) {
        *hw_err_mask_out = (err_st != 0u) ? err_st : LITENPU_STATUS_DMA_ERR;
    }
    return LITENPU_ERR_HAL_DMA;
}

static void *mte_resolve_ptr(
    litenpu_mock_resolve_fn resolve_fn,
    void                   *resolve_ctx,
    uint32_t                core_id,
    uint8_t                 space_id,
    uint32_t                offset32,
    uint64_t                access_bytes,
    bool                    is_write,
    uint32_t               *hw_err_mask_out)
{
    uint32_t err_st = 0u;
    void *p = resolve_fn(resolve_ctx, core_id, space_id, offset32, access_bytes, is_write, &err_st);
    if (p == NULL) {
        (void)mte_fail_dma(hw_err_mask_out, err_st);
        return NULL;
    }
    return p;
}

static int mte_load_epi_if_needed(
    litenpu_mock_tile_state_t *st,
    litenpu_mock_resolve_fn    resolve_fn,
    void                      *resolve_ctx,
    uint32_t                   core_id,
    uint8_t                    epi_sp,
    uint32_t                   epi_off,
    uint8_t                    op_mode,
    uint8_t                    per_channel,
    uint8_t                    reuse_epi,
    uint32_t                   tn,
    uint32_t                  *hw_err_mask_out)
{
    uint8_t is_bmm_sc = (op_mode == (uint8_t)LITENPU_HW_OP_BMM_DYN && per_channel == 0u) ? 1u : 0u;
    uint8_t is_pw_epi = (op_mode == (uint8_t)LITENPU_HW_OP_ELEMWISE_ADD ||
                         op_mode == (uint8_t)LITENPU_HW_OP_ELEMWISE_MUL) ? 1u : 0u;
    uint64_t epi_tag  = ((uint64_t)epi_sp << 32) | (uint64_t)epi_off;

    if (reuse_epi != 0u &&
        st->epi_valid &&
        st->cached_epi_tag == epi_tag &&
        st->epi_bmm_sc == is_bmm_sc &&
        st->epi_pw_mode == is_pw_epi) {
        return LITENPU_OK;
    }

    /* Match `core/buffers.py` `EpilogueParamBuffer.cmd_bytes`: RTL always bursts `12 * tn` bytes
     * unless `is_bmm_scalar` (`BMM_DYN` with `per_channel == 0`) or `is_pw_epi` (`ELEMWISE_*`). */
    uint32_t n_rec = is_bmm_sc ? 1u : (is_pw_epi ? (tn < 2u ? tn : 2u) : tn);
    uint64_t bytes = (uint64_t)n_rec * (uint64_t)LITENPU_CHANNEL_EPILOGUE_BYTES;
    const uint8_t *p_epi = (const uint8_t *)mte_resolve_ptr(
        resolve_fn, resolve_ctx, core_id, epi_sp, epi_off, bytes, false, hw_err_mask_out
    );
    if (p_epi == NULL) {
        return LITENPU_ERR_HAL_DMA;
    }

    mte_memcpy(st->epi_buf, p_epi, (size_t)bytes);
    st->cached_epi_tag = epi_tag;
    st->epi_bmm_sc     = is_bmm_sc;
    st->epi_pw_mode    = is_pw_epi;
    st->epi_valid      = true;
    return LITENPU_OK;
}

static int mte_load_lut_if_needed(
    litenpu_mock_tile_state_t *st,
    litenpu_mock_resolve_fn    resolve_fn,
    void                      *resolve_ctx,
    uint32_t                   core_id,
    uint8_t                    lut_sp,
    uint32_t                   lut_off,
    uint8_t                    reuse_lut,
    uint32_t                  *hw_err_mask_out)
{
    uint64_t lut_tag = ((uint64_t)lut_sp << 32) | (uint64_t)lut_off;
    if (reuse_lut != 0u && st->lut_valid) {
        return LITENPU_OK;
    }
    const uint8_t *p_lut = (const uint8_t *)mte_resolve_ptr(
        resolve_fn, resolve_ctx, core_id, lut_sp, lut_off, (uint64_t)LITENPU_LUT_BYTES, false, hw_err_mask_out
    );
    if (p_lut == NULL) {
        return LITENPU_ERR_HAL_DMA;
    }
    mte_memcpy(st->lut_buf, p_lut, LITENPU_LUT_BYTES);
    st->cached_lut_tag = lut_tag;
    st->lut_valid      = true;
    return LITENPU_OK;
}

/* Public API ----------------------------------------------------------------------------------- */

void litenpu_mock_tile_state_reset(litenpu_mock_tile_state_t *st, bool invalidate_only)
{
    if (st == NULL) {
        return;
    }
    st->cached_epi_tag = 0ULL;
    st->epi_valid      = false;
    st->epi_bmm_sc     = 0u;
    st->epi_pw_mode    = 0u;
    st->cached_lut_tag = 0ULL;
    st->lut_valid      = false;
    if (!invalidate_only) {
        mte_memset(st->acc,       0u, sizeof(st->acc));
        mte_memset(st->row_sum_x, 0u, sizeof(st->row_sum_x));
        mte_memset(st->col_sum_b, 0u, sizeof(st->col_sum_b));
        mte_memset(st->epi_buf,   0u, sizeof(st->epi_buf));
        mte_memset(st->lut_buf,   0u, sizeof(st->lut_buf));
    }
}

int litenpu_mock_exec_tile_desc(
    litenpu_mock_tile_state_t    *st,
    const litenpu_core_caps_t    *caps,
    uint32_t                      core_id,
    const litenpu_hw_tile_desc_t *hwd,
    litenpu_mock_resolve_fn       resolve_fn,
    void                         *resolve_ctx,
    uint32_t                     *hw_err_mask_out,
    uint32_t                     *cycles_out)
{
    if (hw_err_mask_out != NULL) {
        *hw_err_mask_out = 0u;
    }
    if (cycles_out != NULL) {
        *cycles_out = 0u;
    }
    if (st == NULL || caps == NULL || hwd == NULL || resolve_fn == NULL) {
        (void)mte_fail_cfg(hw_err_mask_out);
        return LITENPU_ERR_NULL_PTR;
    }

    uint32_t w15         = hwd->addr_space_cfg;
    uint8_t  desc_opcode = (uint8_t)((w15 >> LITENPU_W15_DESC_OPCODE_SHIFT) & LITENPU_W15_DESC_OPCODE_MASK);
    if (desc_opcode != (uint8_t)LITENPU_DESC_OP_TILE) {
        return mte_fail_cfg(hw_err_mask_out);
    }

    uint32_t tm        = (uint32_t)caps->tile_m;
    uint32_t tn        = (uint32_t)caps->tile_n;
    uint32_t tk        = (caps->tile_k == 0u) ? tm : (uint32_t)caps->tile_k;
    uint32_t simd_k    = (uint32_t)caps->simd_k;
    uint32_t lanes     = (caps->lanes_n == 0u) ? 1u : (uint32_t)caps->lanes_n;
    uint32_t dma_bytes = (caps->dma_bytes == 0u) ? 16u : (uint32_t)caps->dma_bytes;

    if (tm == 0u || tn == 0u || tk == 0u || simd_k == 0u ||
        tm > LITENPU_MOCK_MAX_TILE_DIM || tn > LITENPU_MOCK_MAX_TILE_DIM || tk > LITENPU_MOCK_MAX_TILE_DIM) {
        return mte_fail_cfg(hw_err_mask_out);
    }

    uint32_t fl             = hwd->flags;
    uint8_t  op_mode        = (uint8_t)((fl >> LITENPU_FLAG_OP_MODE_SHIFT)   & LITENPU_FLAG_OP_MODE_MASK);
    uint8_t  in_dtype       = (uint8_t)((fl >> LITENPU_FLAG_IN_DTYPE_SHIFT)  & LITENPU_FLAG_IN_DTYPE_MASK);
    uint8_t  w_dtype        = (uint8_t)((fl >> LITENPU_FLAG_W_DTYPE_SHIFT)   & LITENPU_FLAG_W_DTYPE_MASK);
    uint8_t  m_valid        = (uint8_t)((fl >> LITENPU_FLAG_M_VALID_SHIFT)   & LITENPU_FLAG_M_VALID_MASK);
    uint8_t  raw_out_dtype  = (uint8_t)((fl >> LITENPU_FLAG_OUT_DTYPE_SHIFT) & LITENPU_FLAG_OUT_DTYPE_MASK);
    uint8_t  out_dt_eff     = (raw_out_dtype == 0u) ? (uint8_t)LITENPU_DTYPE_INT8 : raw_out_dtype;
    uint8_t  accum_init     = ((fl & LITENPU_FLAG_ACCUM_INIT)     != 0u) ? 1u : 0u;
    uint8_t  accum_out      = ((fl & LITENPU_FLAG_ACCUM_OUT)      != 0u) ? 1u : 0u;
    uint8_t  per_channel    = ((fl & LITENPU_FLAG_PER_CHANNEL)    != 0u) ? 1u : 0u;
    uint8_t  fused_lut      = ((fl & LITENPU_FLAG_FUSED_LUT)      != 0u) ? 1u : 0u;
    uint8_t  asym_w_zp      = ((fl & LITENPU_FLAG_ASYM_W_ZP)      != 0u) ? 1u : 0u;
    uint8_t  modifier_flag  = ((fl & LITENPU_FLAG_MODIFIER)       != 0u) ? 1u : 0u;
    uint8_t  spatial_im2col = ((fl & LITENPU_FLAG_SPATIAL_IM2COL) != 0u) ? 1u : 0u;

    int8_t   out_zp          = (int8_t)(uint8_t)(hwd->quant_cfg & 0xFFu);
    int8_t   clamp_min       = (int8_t)(uint8_t)((hwd->quant_cfg >> 8)  & 0xFFu);
    int8_t   clamp_max       = (int8_t)(uint8_t)((hwd->quant_cfg >> 16) & 0xFFu);
    uint8_t  reuse_epi       = ((hwd->quant_cfg & LITENPU_QUANT_REUSE_EPI)       != 0u) ? 1u : 0u;
    uint8_t  tile_blocked_in = ((hwd->quant_cfg & LITENPU_QUANT_TILE_BLOCKED_IN) != 0u) ? 1u : 0u;
    uint8_t  reuse_lut       = ((hwd->quant_cfg & LITENPU_QUANT_REUSE_LUT)       != 0u) ? 1u : 0u;

    uint8_t  in_sp  = (uint8_t)((w15 >> LITENPU_W15_IN_SPACE_SHIFT)     & LITENPU_W15_SPACE_MASK);
    uint8_t  w_sp   = (uint8_t)((w15 >> LITENPU_W15_WEIGHT_SPACE_SHIFT) & LITENPU_W15_SPACE_MASK);
    uint8_t  epi_sp = (uint8_t)((w15 >> LITENPU_W15_EPI_SPACE_SHIFT)    & LITENPU_W15_SPACE_MASK);
    uint8_t  out_sp = (uint8_t)((w15 >> LITENPU_W15_OUT_SPACE_SHIFT)    & LITENPU_W15_SPACE_MASK);
    uint8_t  in2_sp = (uint8_t)((w15 >> LITENPU_W15_IN2_SPACE_SHIFT)    & LITENPU_W15_SPACE_MASK);
    uint8_t  lut_sp = (uint8_t)((w15 >> LITENPU_W15_LUT_SPACE_SHIFT)    & LITENPU_W15_SPACE_MASK);

    uint32_t eff_m           = (m_valid == 0u) ? tm : (uint32_t)m_valid;
    int      has_pointwise   = ((caps->feature_mask & LITENPU_FEAT_POINTWISE)   != 0u) ? 1 : 0;
    int      has_spatial2d   = ((caps->feature_mask & LITENPU_FEAT_SPATIAL2D)   != 0u) ? 1 : 0;
    int      has_transformer = ((caps->feature_mask & LITENPU_FEAT_TRANSFORMER) != 0u) ? 1 : 0;
    int      has_lowbit      = ((caps->feature_mask & LITENPU_FEAT_LOWBIT)      != 0u) ? 1 : 0;

    int w_is_4b   = (w_dtype == (uint8_t)LITENPU_DTYPE_INT4 || w_dtype == (uint8_t)LITENPU_DTYPE_UINT4) ? 1 : 0;
    int is_sp_red = (op_mode == (uint8_t)LITENPU_HW_OP_DW_CONV ||
                     op_mode == (uint8_t)LITENPU_HW_OP_MAXPOOL ||
                     op_mode == (uint8_t)LITENPU_HW_OP_AVGPOOL) ? 1 : 0;
    int is_trans  = (op_mode == (uint8_t)LITENPU_HW_OP_TRANSPOSE_2D) ? 1 : 0;
    int is_bmm    = (op_mode == (uint8_t)LITENPU_HW_OP_BMM_DYN)      ? 1 : 0;
    int is_norm   = (op_mode == (uint8_t)LITENPU_HW_OP_LAYERNORM ||
                     op_mode == (uint8_t)LITENPU_HW_OP_RMSNORM   ||
                     op_mode == (uint8_t)LITENPU_HW_OP_ROW_SOFTMAX) ? 1 : 0;

    if (spatial_im2col != 0u && (!has_spatial2d || op_mode != (uint8_t)LITENPU_HW_OP_GEMM)) {
        return mte_fail_cfg(hw_err_mask_out);
    }
    if (is_sp_red && !has_spatial2d) {
        return mte_fail_cfg(hw_err_mask_out);
    }
    if ((is_trans || is_bmm || is_norm) && !has_transformer) {
        return mte_fail_cfg(hw_err_mask_out);
    }

    if (!has_pointwise) {
        int is_allowed_no_pw = (op_mode == (uint8_t)LITENPU_HW_OP_GEMM ||
                                is_sp_red || is_trans || is_bmm || is_norm) ? 1 : 0;
        if (!is_allowed_no_pw ||
            in_dtype  != (uint8_t)LITENPU_DTYPE_INT8 ||
            out_dt_eff != (uint8_t)LITENPU_DTYPE_INT8 ||
            fused_lut != 0u) {
            return mte_fail_cfg(hw_err_mask_out);
        }
        if (op_mode == (uint8_t)LITENPU_HW_OP_GEMM) {
            int w_ok = (w_dtype == (uint8_t)LITENPU_DTYPE_INT8) || (has_lowbit && w_is_4b);
            if (!w_ok) {
                return mte_fail_cfg(hw_err_mask_out);
            }
            if (!(has_lowbit && w_is_4b) && (asym_w_zp != 0u || modifier_flag != 0u)) {
                return mte_fail_cfg(hw_err_mask_out);
            }
        } else if ((is_sp_red || is_bmm) && w_dtype != (uint8_t)LITENPU_DTYPE_INT8) {
            return mte_fail_cfg(hw_err_mask_out);
        }
        if (is_sp_red && (asym_w_zp != 0u || modifier_flag != 0u)) {
            return mte_fail_cfg(hw_err_mask_out);
        }
    }

    uint32_t sim_cycles = 1u;

    /* 1. GEMM / Conv Tile Reduction (Direct or On-the-Fly spatial_im2col, W8A8 & W4A8) */
    if (op_mode == (uint8_t)LITENPU_HW_OP_GEMM) {
        if (eff_m > tm || hwd->k_len == 0u || hwd->k_len < tk ||
            (hwd->k_len % tk) != 0u || (hwd->k_len % simd_k) != 0u) {
            return mte_fail_cfg(hw_err_mask_out);
        }
        if (!mte_is_valid_8bit_dtype(in_dtype, caps->dtype_mask) ||
            !mte_is_valid_8bit_dtype(out_dt_eff, caps->dtype_mask)) {
            return mte_fail_cfg(hw_err_mask_out);
        }

        int      double_k       = mte_w4_is_double_k(tk, simd_k, lanes, dma_bytes);
        int      lowbit_geom_ok = (double_k || ((lanes * simd_k) >= (2u * dma_bytes))) && ((tk % 2u) == 0u);
        int      grp_quant      = (modifier_flag != 0u) ? 1 : 0;
        uint32_t grp_kt_sh      = (hwd->window_cfg >> LITENPU_WIN_GRP_KT_SHIFT_OFF) & LITENPU_WIN_GRP_KT_SHIFT_MASK;

        if (w_is_4b) {
            if (!has_lowbit || !lowbit_geom_ok || ((caps->dtype_mask & (1u << w_dtype)) == 0u)) {
                return mte_fail_cfg(hw_err_mask_out);
            }
            if (grp_quant && grp_kt_sh > 4u) {
                return mte_fail_cfg(hw_err_mask_out);
            }
        } else {
            if (!mte_is_valid_8bit_dtype(w_dtype, caps->dtype_mask) || grp_quant) {
                return mte_fail_cfg(hw_err_mask_out);
            }
        }

        uint32_t sp_in_h = (hwd->spatial_cfg >> 16) & 0xFFFFu;
        uint32_t sp_in_w = hwd->spatial_cfg & 0xFFFFu;
        uint32_t sp_kh   = ((hwd->window_cfg >> 28) & 0x0Fu) | (((hwd->quant_cfg & LITENPU_QUANT_WIN_KH_HI) != 0u) ? 0x10u : 0u);
        uint32_t sp_kw   = ((hwd->window_cfg >> 24) & 0x0Fu) | (((hwd->quant_cfg & LITENPU_QUANT_WIN_KW_HI) != 0u) ? 0x10u : 0u);
        uint32_t sp_sh_r = ((hwd->window_cfg >> 20) & 0x0Fu) | (((hwd->quant_cfg & LITENPU_QUANT_WIN_SH_HI) != 0u) ? 0x10u : 0u);
        uint32_t sp_sw_r = ((hwd->window_cfg >> 16) & 0x0Fu) | (((hwd->quant_cfg & LITENPU_QUANT_WIN_SW_HI) != 0u) ? 0x10u : 0u);
        uint32_t sp_sh   = (sp_sh_r != 0u) ? sp_sh_r : 1u;
        uint32_t sp_sw   = (sp_sw_r != 0u) ? sp_sw_r : 1u;
        uint32_t sp_dh   = ((hwd->window_cfg >> 12) & 0x0Fu) ? ((hwd->window_cfg >> 12) & 0x0Fu) : 1u;
        uint32_t sp_dw   = ((hwd->window_cfg >>  8) & 0x0Fu) ? ((hwd->window_cfg >>  8) & 0x0Fu) : 1u;
        uint32_t sp_aux  = hwd->window_cfg & 0xFFu;
        uint32_t out_w   = (hwd->tile_coord >> 16) & 0xFFFFu;
        uint32_t oh0     = hwd->tile_coord & 0xFFFFu;
        uint32_t ow0     = (hwd->in2_base >> 16) & 0xFFFFu;
        uint32_t c_blks  = hwd->in2_base & 0xFFFFu;
        int32_t  pad_t   = (int32_t)((hwd->pad_zp_cfg >> 24) & 0xFFu);
        int32_t  pad_l   = (int32_t)((hwd->pad_zp_cfg >> 16) & 0xFFu);
        uint8_t  in_zp_b = (uint8_t)(hwd->pad_zp_cfg & 0xFFu);

        if (spatial_im2col != 0u) {
            if (sp_in_h == 0u || sp_in_w == 0u || sp_kh == 0u || sp_kw == 0u ||
                out_w == 0u || ow0 >= out_w ||
                (hwd->in_row_stride % dma_bytes) != 0u || hwd->in_row_stride < tk ||
                c_blks == 0u || (c_blks * tk) > hwd->in_row_stride ||
                hwd->k_len != (sp_kh * sp_kw * c_blks * tk) ||
                (sp_aux & LITENPU_SPATIAL_AUX_GLOBAL_POOL) != 0u) {
                return mte_fail_cfg(hw_err_mask_out);
            }
        }

        uint32_t num_ktiles = hwd->k_len / tk;
        uint32_t k_steps    = hwd->k_len / simd_k;
        uint32_t ks_per_tk  = tk / simd_k;

        uint64_t in_bytes;
        if (spatial_im2col != 0u) {
            in_bytes = (uint64_t)sp_in_h * (uint64_t)sp_in_w * (uint64_t)hwd->in_row_stride;
        } else if (tile_blocked_in != 0u) {
            in_bytes = ((uint64_t)num_ktiles * (uint64_t)tm * (uint64_t)tk);
            if (eff_m > 1u && hwd->in_row_stride > 0u) {
                uint64_t strided_span = ((uint64_t)(eff_m - 1u) * (uint64_t)hwd->in_row_stride) +
                                        ((uint64_t)(num_ktiles - 1u) * (uint64_t)tm * (uint64_t)tk) + (uint64_t)tk;
                if (strided_span > in_bytes) {
                    in_bytes = strided_span;
                }
            }
        } else {
            in_bytes = (eff_m > 1u)
                ? (((uint64_t)(eff_m - 1u) * (uint64_t)hwd->in_row_stride) + (uint64_t)hwd->k_len)
                : (uint64_t)hwd->k_len;
        }

        uint64_t w_bytes;
        if (w_is_4b) {
            uint64_t kt_per_grp    = 1ULL << grp_kt_sh;
            uint64_t grp_hdr_bytes = (uint64_t)((((2u * tn) + dma_bytes - 1u) / dma_bytes) * dma_bytes);
            uint64_t num_grps      = grp_quant ? (((uint64_t)num_ktiles + kt_per_grp - 1ULL) / kt_per_grp) : 0ULL;
            w_bytes = (num_grps * grp_hdr_bytes) + ((uint64_t)num_ktiles * (uint64_t)((tn * tk) / 2u));
        } else {
            w_bytes = (uint64_t)hwd->k_len * (uint64_t)tn;
        }

        const uint8_t *p_in = (const uint8_t *)mte_resolve_ptr(
            resolve_fn, resolve_ctx, core_id, in_sp, hwd->in_base, in_bytes, false, hw_err_mask_out
        );
        if (p_in == NULL) {
            return LITENPU_ERR_HAL_DMA;
        }
        const uint8_t *p_w = (const uint8_t *)mte_resolve_ptr(
            resolve_fn, resolve_ctx, core_id, w_sp, hwd->weight_base, w_bytes, false, hw_err_mask_out
        );
        if (p_w == NULL) {
            return LITENPU_ERR_HAL_DMA;
        }

        uint8_t *p_out = NULL;
        if (accum_out != 0u) {
            uint64_t out_bytes = (eff_m > 1u)
                ? (((uint64_t)(eff_m - 1u) * (uint64_t)hwd->out_row_stride) + (uint64_t)tn)
                : (uint64_t)tn;
            p_out = (uint8_t *)mte_resolve_ptr(
                resolve_fn, resolve_ctx, core_id, out_sp, hwd->out_base, out_bytes, true, hw_err_mask_out
            );
            if (p_out == NULL) {
                return LITENPU_ERR_HAL_DMA;
            }
            if (mte_load_epi_if_needed(st, resolve_fn, resolve_ctx, core_id, epi_sp, hwd->epi_base,
                                       op_mode, per_channel, reuse_epi, tn, hw_err_mask_out) != LITENPU_OK) {
                return LITENPU_ERR_HAL_DMA;
            }
            if (fused_lut != 0u) {
                if (mte_load_lut_if_needed(st, resolve_fn, resolve_ctx, core_id, lut_sp, hwd->in2_stride,
                                           reuse_lut, hw_err_mask_out) != LITENPU_OK) {
                    return LITENPU_ERR_HAL_DMA;
                }
            }
        }

        int in_is_u8  = (in_dtype   == (uint8_t)LITENPU_DTYPE_UINT8) ? 1 : 0;
        int w_is_u8   = (w_dtype    == (uint8_t)LITENPU_DTYPE_UINT8) ? 1 : 0;
        int w_is_u4   = (w_dtype    == (uint8_t)LITENPU_DTYPE_UINT4) ? 1 : 0;
        int out_is_u8 = (out_dt_eff == (uint8_t)LITENPU_DTYPE_UINT8) ? 1 : 0;

        if (accum_init != 0u) {
            for (uint32_t m = 0u; m < eff_m; ++m) {
                st->row_sum_x[m] = 0;
                for (uint32_t nl = 0u; nl < tn; ++nl) {
                    st->acc[m][nl] = 0;
                }
            }
        }

        if (w_is_4b) {
            uint32_t kt_per_grp    = 1u << grp_kt_sh;
            uint32_t grp_hdr_bytes = (((2u * tn) + dma_bytes - 1u) / dma_bytes) * dma_bytes;
            uint32_t w4_kt_bytes   = (tn * tk) / 2u;
            uint32_t cur_gmult[LITENPU_MOCK_MAX_TILE_DIM];
            int32_t  cur_gwzp[LITENPU_MOCK_MAX_TILE_DIM];
            mte_memset(cur_gmult, 0u, sizeof(cur_gmult));
            mte_memset(cur_gwzp,  0u, sizeof(cur_gwzp));

            const uint8_t *w_cursor = p_w;
            for (uint32_t kt = 0u; kt < num_ktiles; ++kt) {
                if (grp_quant && ((kt % kt_per_grp) == 0u)) {
                    for (uint32_t nl = 0u; nl < tn; ++nl) {
                        mte_decode_group_param_u16(
                            w_cursor + ((size_t)nl * 2u), &cur_gmult[nl], &cur_gwzp[nl]
                        );
                    }
                    w_cursor += grp_hdr_bytes;
                }
                const uint8_t *ktile_w = w_cursor;
                w_cursor += w4_kt_bytes;

                uint32_t cur_oh = oh0;
                uint32_t cur_ow = ow0;
                for (uint32_t m = 0u; m < eff_m; ++m) {
                    int8_t  act_s8[LITENPU_MOCK_MAX_TILE_DIM];
                    int32_t tile_rsum = 0;

                    if (spatial_im2col != 0u) {
                        uint32_t tap_idx   = kt / c_blks;
                        uint32_t c_blk_idx = kt % c_blks;
                        uint32_t kh_i      = tap_idx / sp_kw;
                        uint32_t kw_i      = tap_idx % sp_kw;
                        int32_t  ih        = (int32_t)(cur_oh * sp_sh + kh_i * sp_dh) - pad_t;
                        int32_t  iw        = (int32_t)(cur_ow * sp_sw + kw_i * sp_dw) - pad_l;

                        if (ih < 0 || ih >= (int32_t)sp_in_h || iw < 0 || iw >= (int32_t)sp_in_w) {
                            uint8_t zb = in_is_u8 ? (uint8_t)(in_zp_b ^ 0x80u) : in_zp_b;
                            for (uint32_t kl = 0u; kl < tk; ++kl) {
                                act_s8[kl] = (int8_t)zb;
                                tile_rsum  = (int32_t)((uint32_t)tile_rsum + (uint32_t)(int32_t)act_s8[kl]);
                            }
                        } else {
                            const uint8_t *pix = p_in +
                                ((((size_t)(uint32_t)ih * sp_in_w) + (size_t)(uint32_t)iw) * hwd->in_row_stride) +
                                ((size_t)c_blk_idx * tk);
                            for (uint32_t kl = 0u; kl < tk; ++kl) {
                                uint8_t ab = in_is_u8 ? (uint8_t)(pix[kl] ^ 0x80u) : pix[kl];
                                act_s8[kl] = (int8_t)ab;
                                tile_rsum  = (int32_t)((uint32_t)tile_rsum + (uint32_t)(int32_t)act_s8[kl]);
                            }
                        }

                        if ((cur_ow + 1u) >= out_w) {
                            cur_oh += 1u;
                            cur_ow  = 0u;
                        } else {
                            cur_ow += 1u;
                        }
                    } else {
                        size_t kt_off = (tile_blocked_in != 0u)
                            ? ((size_t)kt * tm * tk)
                            : ((size_t)kt * tk);
                        const uint8_t *act_ptr = p_in + ((size_t)m * hwd->in_row_stride) + kt_off;
                        for (uint32_t kl = 0u; kl < tk; ++kl) {
                            uint8_t ab = in_is_u8 ? (uint8_t)(act_ptr[kl] ^ 0x80u) : act_ptr[kl];
                            act_s8[kl] = (int8_t)ab;
                            tile_rsum  = (int32_t)((uint32_t)tile_rsum + (uint32_t)(int32_t)act_s8[kl]);
                        }
                    }

                    st->row_sum_x[m] = (int32_t)((uint32_t)st->row_sum_x[m] + (uint32_t)tile_rsum);

                    for (uint32_t nl = 0u; nl < tn; ++nl) {
                        int32_t wzp_g = grp_quant ? cur_gwzp[nl] : 0;
                        int32_t dot   = 0;
                        for (uint32_t kl = 0u; kl < tk; ++kl) {
                            int32_t w_s4 = mte_read_packed_w4_elem(
                                ktile_w, tn, tk, simd_k, lanes, double_k, w_is_u4, nl, kl
                            );
                            dot += (int32_t)act_s8[kl] * (w_s4 - wzp_g);
                        }
                        int32_t contrib = grp_quant ? (dot * (int32_t)cur_gmult[nl]) : dot;
                        st->acc[m][nl] = (int32_t)((uint32_t)st->acc[m][nl] + (uint32_t)contrib);
                    }
                }
            }
        } else {
            for (uint32_t ks = 0u; ks < k_steps; ++ks) {
                uint32_t kt     = ks / ks_per_tk;
                uint32_t sub_ks = ks % ks_per_tk;
                uint32_t cur_oh = oh0;
                uint32_t cur_ow = ow0;

                for (uint32_t m = 0u; m < eff_m; ++m) {
                    int8_t  act_s8[LITENPU_MOCK_MAX_TILE_DIM];
                    int32_t step_sum = 0;

                    if (spatial_im2col != 0u) {
                        uint32_t tap_idx   = kt / c_blks;
                        uint32_t c_blk_idx = kt % c_blks;
                        uint32_t kh_i      = tap_idx / sp_kw;
                        uint32_t kw_i      = tap_idx % sp_kw;
                        int32_t  ih        = (int32_t)(cur_oh * sp_sh + kh_i * sp_dh) - pad_t;
                        int32_t  iw        = (int32_t)(cur_ow * sp_sw + kw_i * sp_dw) - pad_l;

                        if (ih < 0 || ih >= (int32_t)sp_in_h || iw < 0 || iw >= (int32_t)sp_in_w) {
                            uint8_t zb = in_is_u8 ? (uint8_t)(in_zp_b ^ 0x80u) : in_zp_b;
                            for (uint32_t s = 0u; s < simd_k; ++s) {
                                act_s8[s] = (int8_t)zb;
                                step_sum  = (int32_t)((uint32_t)step_sum + (uint32_t)(int32_t)act_s8[s]);
                            }
                        } else {
                            const uint8_t *pix = p_in +
                                ((((size_t)(uint32_t)ih * sp_in_w) + (size_t)(uint32_t)iw) * hwd->in_row_stride) +
                                ((size_t)c_blk_idx * tk) + ((size_t)sub_ks * simd_k);
                            for (uint32_t s = 0u; s < simd_k; ++s) {
                                uint8_t ab = in_is_u8 ? (uint8_t)(pix[s] ^ 0x80u) : pix[s];
                                act_s8[s]  = (int8_t)ab;
                                step_sum   = (int32_t)((uint32_t)step_sum + (uint32_t)(int32_t)act_s8[s]);
                            }
                        }

                        if ((cur_ow + 1u) >= out_w) {
                            cur_oh += 1u;
                            cur_ow  = 0u;
                        } else {
                            cur_ow += 1u;
                        }
                    } else {
                        size_t ks_off = (tile_blocked_in != 0u)
                            ? (((size_t)kt * tm * tk) + ((size_t)sub_ks * simd_k))
                            : ((size_t)ks * simd_k);
                        const uint8_t *act_ptr = p_in + ((size_t)m * hwd->in_row_stride) + ks_off;
                        for (uint32_t s = 0u; s < simd_k; ++s) {
                            uint8_t ab = in_is_u8 ? (uint8_t)(act_ptr[s] ^ 0x80u) : act_ptr[s];
                            act_s8[s] = (int8_t)ab;
                            step_sum  = (int32_t)((uint32_t)step_sum + (uint32_t)(int32_t)act_s8[s]);
                        }
                    }

                    st->row_sum_x[m] = (int32_t)((uint32_t)st->row_sum_x[m] + (uint32_t)step_sum);

                    for (uint32_t nl = 0u; nl < tn; ++nl) {
                        const uint8_t *w_ptr = p_w + ((((size_t)ks * tn) + (size_t)nl) * simd_k);
                        int32_t dot = 0;
                        for (uint32_t s = 0u; s < simd_k; ++s) {
                            uint8_t wb = w_is_u8 ? (uint8_t)(w_ptr[s] ^ 0x80u) : w_ptr[s];
                            dot += (int32_t)act_s8[s] * (int32_t)(int8_t)wb;
                        }
                        st->acc[m][nl] = (int32_t)((uint32_t)st->acc[m][nl] + (uint32_t)dot);
                    }
                }
            }
        }

        if (accum_out != 0u) {
            litenpu_channel_epilogue_t broadcast_epi = mte_read_epi_buf(st->epi_buf, 0u);
            int8_t  zp_s8  = (int8_t)(out_is_u8 ? ((uint8_t)out_zp    ^ 0x80u) : (uint8_t)out_zp);
            int16_t cmin_s = (int16_t)(int8_t)(out_is_u8 ? ((uint8_t)clamp_min ^ 0x80u) : (uint8_t)clamp_min);
            int16_t cmax_s = (int16_t)(int8_t)(out_is_u8 ? ((uint8_t)clamp_max ^ 0x80u) : (uint8_t)clamp_max);

            for (uint32_t nl = 0u; nl < tn; ++nl) {
                litenpu_channel_epilogue_t epi = (per_channel != 0u)
                    ? mte_read_epi_buf(st->epi_buf, nl)
                    : broadcast_epi;
                for (uint32_t m = 0u; m < eff_m; ++m) {
                    int32_t acc_val = st->acc[m][nl];
                    if (asym_w_zp != 0u && !grp_quant) {
                        int32_t corr = (int32_t)epi.w_zp * st->row_sum_x[m];
                        acc_val = (int32_t)((uint32_t)acc_val - (uint32_t)corr);
                    }
                    int8_t q_s8 = mte_requantize_scalar(
                        acc_val, epi.effective_bias, epi.mult, epi.rshift, zp_s8, cmin_s, cmax_s
                    );
                    uint8_t pre_b = out_is_u8 ? (uint8_t)((uint8_t)q_s8 ^ 0x80u) : (uint8_t)q_s8;
                    uint8_t out_b = (fused_lut != 0u) ? st->lut_buf[pre_b] : pre_b;
                    uint8_t *out_row = p_out + ((size_t)m * hwd->out_row_stride);
                    out_row[nl] = out_b;
                }
            }
        }

        uint32_t n_groups = (tn + lanes - 1u) / lanes;
        sim_cycles = (w_is_4b && double_k)
            ? ((k_steps / 2u) * eff_m * n_groups)
            : (k_steps * eff_m * n_groups);
    }
    /* 2. Spatial2D Window Reduction (DW_CONV, MAXPOOL, AVGPOOL) */
    else if (is_sp_red) {
        if (eff_m > tm || modifier_flag != 0u) {
            return mte_fail_cfg(hw_err_mask_out);
        }
        if (!mte_is_valid_8bit_dtype(in_dtype, caps->dtype_mask) ||
            !mte_is_valid_8bit_dtype(w_dtype,  caps->dtype_mask) ||
            !mte_is_valid_8bit_dtype(out_dt_eff, caps->dtype_mask)) {
            return mte_fail_cfg(hw_err_mask_out);
        }

        uint32_t in_h   = (hwd->spatial_cfg >> 16) & 0xFFFFu;
        uint32_t in_w   = hwd->spatial_cfg & 0xFFFFu;
        uint32_t aux    = hwd->window_cfg & 0xFFu;
        int      is_glb = ((aux & LITENPU_SPATIAL_AUX_GLOBAL_POOL) != 0u) ? 1 : 0;
        int      excl_p = ((aux & LITENPU_SPATIAL_AUX_EXCLUDE_PAD) != 0u) ? 1 : 0;
        int      bypass = ((aux & LITENPU_SPATIAL_AUX_POOL_BYPASS) != 0u) ? 1 : 0;

        uint32_t kh_r = ((hwd->window_cfg >> 28) & 0x0Fu) | (((hwd->quant_cfg & LITENPU_QUANT_WIN_KH_HI) != 0u) ? 0x10u : 0u);
        uint32_t kw_r = ((hwd->window_cfg >> 24) & 0x0Fu) | (((hwd->quant_cfg & LITENPU_QUANT_WIN_KW_HI) != 0u) ? 0x10u : 0u);
        uint32_t sh_r = ((hwd->window_cfg >> 20) & 0x0Fu) | (((hwd->quant_cfg & LITENPU_QUANT_WIN_SH_HI) != 0u) ? 0x10u : 0u);
        uint32_t sw_r = ((hwd->window_cfg >> 16) & 0x0Fu) | (((hwd->quant_cfg & LITENPU_QUANT_WIN_SW_HI) != 0u) ? 0x10u : 0u);
        uint32_t kh = is_glb ? in_h : kh_r;
        uint32_t kw = is_glb ? in_w : kw_r;
        uint32_t sh = is_glb ? 1u : ((sh_r != 0u) ? sh_r : 1u);
        uint32_t sw = is_glb ? 1u : ((sw_r != 0u) ? sw_r : 1u);
        uint32_t dh = is_glb ? 1u : (((hwd->window_cfg >> 12) & 0x0Fu) ? ((hwd->window_cfg >> 12) & 0x0Fu) : 1u);
        uint32_t dw = is_glb ? 1u : (((hwd->window_cfg >>  8) & 0x0Fu) ? ((hwd->window_cfg >>  8) & 0x0Fu) : 1u);
        int32_t  pad_t   = is_glb ? 0 : (int32_t)((hwd->pad_zp_cfg >> 24) & 0xFFu);
        int32_t  pad_l   = is_glb ? 0 : (int32_t)((hwd->pad_zp_cfg >> 16) & 0xFFu);
        uint8_t  in_zp_b = (uint8_t)(hwd->pad_zp_cfg & 0xFFu);

        uint32_t out_w = (hwd->tile_coord >> 16) & 0xFFFFu;
        uint32_t oh0   = hwd->tile_coord & 0xFFFFu;
        uint32_t ow0   = (hwd->in2_base >> 16) & 0xFFFFu;

        if (in_h == 0u || in_w == 0u || kh == 0u || kw == 0u ||
            out_w == 0u || ow0 >= out_w ||
            (hwd->in_row_stride % dma_bytes) != 0u || hwd->in_row_stride < tn ||
            (bypass && op_mode != (uint8_t)LITENPU_HW_OP_MAXPOOL) ||
            (excl_p && op_mode != (uint8_t)LITENPU_HW_OP_AVGPOOL)) {
            return mte_fail_cfg(hw_err_mask_out);
        }

        uint64_t in_bytes = (((uint64_t)in_h * (uint64_t)in_w - 1ULL) * (uint64_t)hwd->in_row_stride) + (uint64_t)tn;
        const uint8_t *p_in = (const uint8_t *)mte_resolve_ptr(
            resolve_fn, resolve_ctx, core_id, in_sp, hwd->in_base, in_bytes, false, hw_err_mask_out
        );
        if (p_in == NULL) {
            return LITENPU_ERR_HAL_DMA;
        }

        const uint8_t *p_w = NULL;
        if (op_mode == (uint8_t)LITENPU_HW_OP_DW_CONV) {
            uint64_t w_bytes = (uint64_t)kh * (uint64_t)kw * (uint64_t)tn;
            p_w = (const uint8_t *)mte_resolve_ptr(
                resolve_fn, resolve_ctx, core_id, w_sp, hwd->weight_base, w_bytes, false, hw_err_mask_out
            );
            if (p_w == NULL) {
                return LITENPU_ERR_HAL_DMA;
            }
        }

        uint8_t *p_out = NULL;
        if (accum_out != 0u) {
            uint64_t out_bytes = (eff_m > 1u)
                ? (((uint64_t)(eff_m - 1u) * (uint64_t)hwd->out_row_stride) + (uint64_t)tn)
                : (uint64_t)tn;
            p_out = (uint8_t *)mte_resolve_ptr(
                resolve_fn, resolve_ctx, core_id, out_sp, hwd->out_base, out_bytes, true, hw_err_mask_out
            );
            if (p_out == NULL) {
                return LITENPU_ERR_HAL_DMA;
            }
            if (!bypass) {
                if (mte_load_epi_if_needed(st, resolve_fn, resolve_ctx, core_id, epi_sp, hwd->epi_base,
                                           op_mode, per_channel, reuse_epi, tn, hw_err_mask_out) != LITENPU_OK) {
                    return LITENPU_ERR_HAL_DMA;
                }
            }
            if (fused_lut != 0u) {
                if (mte_load_lut_if_needed(st, resolve_fn, resolve_ctx, core_id, lut_sp, hwd->in2_stride,
                                           reuse_lut, hw_err_mask_out) != LITENPU_OK) {
                    return LITENPU_ERR_HAL_DMA;
                }
            }
        }

        int in_is_u8  = (in_dtype   == (uint8_t)LITENPU_DTYPE_UINT8) ? 1 : 0;
        int w_is_u8   = (w_dtype    == (uint8_t)LITENPU_DTYPE_UINT8) ? 1 : 0;
        int out_is_u8 = (out_dt_eff == (uint8_t)LITENPU_DTYPE_UINT8) ? 1 : 0;
        int32_t in_zp_val = in_is_u8 ? (int32_t)in_zp_b : (int32_t)(int8_t)in_zp_b;

        int8_t dw_wzp[LITENPU_MOCK_MAX_TILE_DIM];
        mte_memset(dw_wzp, 0u, sizeof(dw_wzp));
        if (op_mode == (uint8_t)LITENPU_HW_OP_DW_CONV && asym_w_zp != 0u) {
            if (accum_out != 0u && !bypass) {
                litenpu_channel_epilogue_t b_rec = mte_read_epi_buf(st->epi_buf, 0u);
                for (uint32_t nl = 0u; nl < tn; ++nl) {
                    litenpu_channel_epilogue_t r = (per_channel != 0u)
                        ? mte_read_epi_buf(st->epi_buf, nl)
                        : b_rec;
                    dw_wzp[nl] = r.w_zp;
                }
            } else {
                uint64_t ebytes = (per_channel != 0u)
                    ? ((uint64_t)tn * (uint64_t)LITENPU_CHANNEL_EPILOGUE_BYTES)
                    : (uint64_t)LITENPU_CHANNEL_EPILOGUE_BYTES;
                const uint8_t *raw_epi = (const uint8_t *)mte_resolve_ptr(
                    resolve_fn, resolve_ctx, core_id, epi_sp, hwd->epi_base, ebytes, false, hw_err_mask_out
                );
                if (raw_epi == NULL) {
                    return LITENPU_ERR_HAL_DMA;
                }
                litenpu_channel_epilogue_t b_rec = mte_read_epi_buf(raw_epi, 0u);
                for (uint32_t nl = 0u; nl < tn; ++nl) {
                    litenpu_channel_epilogue_t r = (per_channel != 0u)
                        ? mte_read_epi_buf(raw_epi, nl)
                        : b_rec;
                    dw_wzp[nl] = r.w_zp;
                }
            }
        }

        if (accum_init != 0u || op_mode == (uint8_t)LITENPU_HW_OP_MAXPOOL) {
            for (uint32_t m = 0u; m < eff_m; ++m) {
                for (uint32_t nl = 0u; nl < tn; ++nl) {
                    st->acc[m][nl] = 0;
                }
            }
        }

        uint32_t valid_cnt[LITENPU_MOCK_MAX_TILE_DIM];
        mte_memset(valid_cnt, 0u, sizeof(valid_cnt));

        uint32_t tap_idx = 0u;
        for (uint32_t kh_i = 0u; kh_i < kh; ++kh_i) {
            for (uint32_t kw_i = 0u; kw_i < kw; ++kw_i, ++tap_idx) {
                const uint8_t *w_tap = (op_mode == (uint8_t)LITENPU_HW_OP_DW_CONV)
                    ? (p_w + ((size_t)tap_idx * tn))
                    : NULL;
                uint32_t cur_oh = oh0;
                uint32_t cur_ow = ow0;

                for (uint32_t m = 0u; m < eff_m; ++m) {
                    int32_t ih  = (int32_t)(cur_oh * sh + kh_i * dh) - pad_t;
                    int32_t iw  = (int32_t)(cur_ow * sw + kw_i * dw) - pad_l;
                    int     inb = (ih >= 0 && ih < (int32_t)in_h && iw >= 0 && iw < (int32_t)in_w) ? 1 : 0;
                    if (inb) {
                        valid_cnt[m] += 1u;
                    }
                    const uint8_t *pix = inb
                        ? (p_in + ((((size_t)(uint32_t)ih * in_w) + (size_t)(uint32_t)iw) * hwd->in_row_stride))
                        : NULL;

                    for (uint32_t nl = 0u; nl < tn; ++nl) {
                        uint8_t oob_b = (op_mode == (uint8_t)LITENPU_HW_OP_MAXPOOL)
                            ? (in_is_u8 ? 0x00u : 0x80u)
                            : in_zp_b;
                        uint8_t raw_b = inb ? pix[nl] : oob_b;
                        uint8_t s8_b  = in_is_u8 ? (uint8_t)(raw_b ^ 0x80u) : raw_b;
                        int32_t x_s8  = (int32_t)(int8_t)s8_b;
                        int32_t x_dec = in_is_u8 ? (int32_t)raw_b : x_s8;

                        if (op_mode == (uint8_t)LITENPU_HW_OP_DW_CONV) {
                            uint8_t wb = w_is_u8 ? (uint8_t)(w_tap[nl] ^ 0x80u) : w_tap[nl];
                            int32_t wd = (int32_t)(int8_t)wb - (int32_t)dw_wzp[nl];
                            int32_t pr = x_s8 * wd;
                            st->acc[m][nl] = (int32_t)((uint32_t)st->acc[m][nl] + (uint32_t)pr);
                        } else if (op_mode == (uint8_t)LITENPU_HW_OP_MAXPOOL) {
                            if (tap_idx == 0u || x_dec > st->acc[m][nl]) {
                                st->acc[m][nl] = x_dec;
                            }
                        } else {
                            if (!excl_p || inb) {
                                st->acc[m][nl] = (int32_t)((uint32_t)st->acc[m][nl] + (uint32_t)x_dec);
                            }
                        }
                    }

                    if ((cur_ow + 1u) >= out_w) {
                        cur_oh += 1u;
                        cur_ow  = 0u;
                    } else {
                        cur_ow += 1u;
                    }
                }
            }
        }

        if (op_mode == (uint8_t)LITENPU_HW_OP_AVGPOOL && excl_p) {
            int32_t denom = (int32_t)(kh * kw);
            for (uint32_t m = 0u; m < eff_m; ++m) {
                int32_t eff_den = (valid_cnt[m] > 0u) ? (int32_t)valid_cnt[m] : 1;
                if (eff_den == denom) {
                    continue;
                }
                for (uint32_t nl = 0u; nl < tn; ++nl) {
                    int32_t s_val      = st->acc[m][nl];
                    int32_t diff       = s_val - (eff_den * in_zp_val);
                    int64_t num_scaled = (int64_t)diff * (int64_t)denom;
                    int32_t adj_diff   = (num_scaled >= 0)
                        ? (int32_t)((num_scaled + (eff_den / 2)) / eff_den)
                        : (int32_t)-(((-num_scaled) + (eff_den / 2)) / eff_den);
                    st->acc[m][nl] = adj_diff + (denom * in_zp_val);
                }
            }
        }

        if (accum_out != 0u) {
            int8_t  zp_s8  = (int8_t)(out_is_u8 ? ((uint8_t)out_zp    ^ 0x80u) : (uint8_t)out_zp);
            int16_t cmin_s = (int16_t)(int8_t)(out_is_u8 ? ((uint8_t)clamp_min ^ 0x80u) : (uint8_t)clamp_min);
            int16_t cmax_s = (int16_t)(int8_t)(out_is_u8 ? ((uint8_t)clamp_max ^ 0x80u) : (uint8_t)clamp_max);
            litenpu_channel_epilogue_t broadcast_epi = { 0, 0, 0u, 0, { 0u, 0u } };
            if (!bypass) {
                broadcast_epi = mte_read_epi_buf(st->epi_buf, 0u);
            }

            for (uint32_t nl = 0u; nl < tn; ++nl) {
                litenpu_channel_epilogue_t epi = broadcast_epi;
                if (bypass) {
                    epi.effective_bias = -(int32_t)zp_s8;
                    epi.mult           = 1;
                    epi.rshift         = 0u;
                } else if (per_channel != 0u) {
                    epi = mte_read_epi_buf(st->epi_buf, nl);
                }

                for (uint32_t m = 0u; m < eff_m; ++m) {
                    int32_t acc_in = st->acc[m][nl];
                    if (bypass && out_is_u8) {
                        acc_in -= 128;
                    }
                    int8_t q_s8 = mte_requantize_scalar(
                        acc_in, epi.effective_bias, epi.mult, epi.rshift, zp_s8, cmin_s, cmax_s
                    );
                    uint8_t pre_b = out_is_u8 ? (uint8_t)((uint8_t)q_s8 ^ 0x80u) : (uint8_t)q_s8;
                    uint8_t out_b = (fused_lut != 0u) ? st->lut_buf[pre_b] : pre_b;
                    uint8_t *out_row = p_out + ((size_t)m * hwd->out_row_stride);
                    out_row[nl] = out_b;
                }
            }
        }

        uint32_t n_groups = (tn + lanes - 1u) / lanes;
        sim_cycles = kh * kw * eff_m * n_groups;
    }
    /* 3. Streaming Pointwise ELEMWISE_ADD / ELEMWISE_MUL */
    else if (op_mode == (uint8_t)LITENPU_HW_OP_ELEMWISE_ADD ||
             op_mode == (uint8_t)LITENPU_HW_OP_ELEMWISE_MUL) {
        uint32_t sp_low  = hwd->spatial_cfg & 0xFFFFu;
        uint32_t pw_rows = (sp_low == 0u) ? eff_m : sp_low;
        if (sp_low == 0u && eff_m > tm) {
            return mte_fail_cfg(hw_err_mask_out);
        }
        if (pw_rows == 0u || hwd->k_len == 0u || (hwd->k_len % dma_bytes) != 0u) {
            return mte_fail_cfg(hw_err_mask_out);
        }
        if (!mte_is_valid_8bit_dtype(in_dtype, caps->dtype_mask) ||
            !mte_is_valid_8bit_dtype(w_dtype,  caps->dtype_mask) ||
            !mte_is_valid_8bit_dtype(out_dt_eff, caps->dtype_mask)) {
            return mte_fail_cfg(hw_err_mask_out);
        }

        int bcast_in2 = (modifier_flag != 0u) ? 1 : 0;
        uint64_t in_bytes  = (pw_rows > 1u)
            ? (((uint64_t)(pw_rows - 1u) * (uint64_t)hwd->in_row_stride) + (uint64_t)hwd->k_len)
            : (uint64_t)hwd->k_len;
        uint64_t in2_bytes = (!bcast_in2 && pw_rows > 1u)
            ? (((uint64_t)(pw_rows - 1u) * (uint64_t)hwd->in2_stride) + (uint64_t)hwd->k_len)
            : (uint64_t)hwd->k_len;
        uint64_t out_bytes = (pw_rows > 1u)
            ? (((uint64_t)(pw_rows - 1u) * (uint64_t)hwd->out_row_stride) + (uint64_t)hwd->k_len)
            : (uint64_t)hwd->k_len;

        const uint8_t *p_in = (const uint8_t *)mte_resolve_ptr(
            resolve_fn, resolve_ctx, core_id, in_sp, hwd->in_base, in_bytes, false, hw_err_mask_out
        );
        if (p_in == NULL) {
            return LITENPU_ERR_HAL_DMA;
        }
        const uint8_t *p_in2 = (const uint8_t *)mte_resolve_ptr(
            resolve_fn, resolve_ctx, core_id, in2_sp, hwd->in2_base, in2_bytes, false, hw_err_mask_out
        );
        if (p_in2 == NULL) {
            return LITENPU_ERR_HAL_DMA;
        }
        uint8_t *p_out = (uint8_t *)mte_resolve_ptr(
            resolve_fn, resolve_ctx, core_id, out_sp, hwd->out_base, out_bytes, true, hw_err_mask_out
        );
        if (p_out == NULL) {
            return LITENPU_ERR_HAL_DMA;
        }

        if (mte_load_epi_if_needed(st, resolve_fn, resolve_ctx, core_id, epi_sp, hwd->epi_base,
                                   op_mode, per_channel, reuse_epi, tn, hw_err_mask_out) != LITENPU_OK) {
            return LITENPU_ERR_HAL_DMA;
        }
        if (fused_lut != 0u) {
            if (mte_load_lut_if_needed(st, resolve_fn, resolve_ctx, core_id, epi_sp, hwd->epi_base + 64u,
                                       reuse_lut, hw_err_mask_out) != LITENPU_OK) {
                return LITENPU_ERR_HAL_DMA;
            }
        }

        int in1_is_u8 = (in_dtype   == (uint8_t)LITENPU_DTYPE_UINT8) ? 1 : 0;
        int in2_is_u8 = (w_dtype    == (uint8_t)LITENPU_DTYPE_UINT8) ? 1 : 0;
        int out_is_u8 = (out_dt_eff == (uint8_t)LITENPU_DTYPE_UINT8) ? 1 : 0;
        int8_t  zp_s8  = (int8_t)(out_is_u8 ? ((uint8_t)out_zp    ^ 0x80u) : (uint8_t)out_zp);
        int16_t cmin_s = (int16_t)(int8_t)(out_is_u8 ? ((uint8_t)clamp_min ^ 0x80u) : (uint8_t)clamp_min);
        int16_t cmax_s = (int16_t)(int8_t)(out_is_u8 ? ((uint8_t)clamp_max ^ 0x80u) : (uint8_t)clamp_max);
        litenpu_channel_epilogue_t rec0 = mte_read_epi_buf(st->epi_buf, 0u);

        if (op_mode == (uint8_t)LITENPU_HW_OP_ELEMWISE_ADD) {
            litenpu_channel_epilogue_t rec1 = mte_read_epi_buf(st->epi_buf, (tn < 2u) ? 0u : 1u);
            uint8_t r0 = (rec0.rshift > 62u) ? 0u : rec0.rshift;
            uint8_t r1 = (rec1.rshift > 62u) ? 0u : rec1.rshift;

            for (uint32_t r = 0u; r < pw_rows; ++r) {
                const uint8_t *s1  = p_in + ((size_t)r * hwd->in_row_stride);
                const uint8_t *s2  = p_in2 + (bcast_in2 ? 0u : ((size_t)r * hwd->in2_stride));
                uint8_t       *dst = p_out + ((size_t)r * hwd->out_row_stride);

                for (uint32_t c = 0u; c < hwd->k_len; ++c) {
                    int8_t a1 = (int8_t)(in1_is_u8 ? (uint8_t)(s1[c] ^ 0x80u) : s1[c]);
                    int8_t a2 = (int8_t)(in2_is_u8 ? (uint8_t)(s2[c] ^ 0x80u) : s2[c]);
                    int64_t d1 = (int64_t)a1 + (int64_t)rec0.effective_bias;
                    int64_t d2 = (int64_t)a2 + (int64_t)rec1.effective_bias;
                    int64_t p1 = (rec0.rshift > 62u) ? 0 : (d1 * (int64_t)rec0.mult);
                    int64_t p2 = (rec1.rshift > 62u) ? 0 : (d2 * (int64_t)rec1.mult);
                    int64_t sh1 = (r0 > 0u) ? ((p1 + ((int64_t)1 << (r0 - 1u))) >> r0) : p1;
                    int64_t sh2 = (r1 > 0u) ? ((p2 + ((int64_t)1 << (r1 - 1u))) >> r1) : p2;
                    int64_t y_s = sh1 + sh2 + (int64_t)zp_s8;
                    if (y_s < (int64_t)cmin_s) {
                        y_s = (int64_t)cmin_s;
                    }
                    if (y_s > (int64_t)cmax_s) {
                        y_s = (int64_t)cmax_s;
                    }
                    uint8_t pre_b = out_is_u8 ? (uint8_t)((uint8_t)(int8_t)y_s ^ 0x80u) : (uint8_t)(int8_t)y_s;
                    dst[c] = (fused_lut != 0u) ? st->lut_buf[pre_b] : pre_b;
                }
            }
            sim_cycles = (pw_rows * hwd->k_len * 2u) / lanes;
        } else {
            uint8_t zp1_raw = (uint8_t)(hwd->pad_zp_cfg & 0xFFu);
            uint8_t zp2_raw = (uint8_t)((hwd->pad_zp_cfg >> 8) & 0xFFu);
            int32_t zp1_s   = (int32_t)(int8_t)(in1_is_u8 ? (uint8_t)(zp1_raw ^ 0x80u) : zp1_raw);
            int32_t zp2_s   = (int32_t)(int8_t)(in2_is_u8 ? (uint8_t)(zp2_raw ^ 0x80u) : zp2_raw);

            for (uint32_t r = 0u; r < pw_rows; ++r) {
                const uint8_t *s1  = p_in + ((size_t)r * hwd->in_row_stride);
                const uint8_t *s2  = p_in2 + (bcast_in2 ? 0u : ((size_t)r * hwd->in2_stride));
                uint8_t       *dst = p_out + ((size_t)r * hwd->out_row_stride);

                for (uint32_t c = 0u; c < hwd->k_len; ++c) {
                    int32_t a1   = (int32_t)(int8_t)(in1_is_u8 ? (uint8_t)(s1[c] ^ 0x80u) : s1[c]);
                    int32_t a2   = (int32_t)(int8_t)(in2_is_u8 ? (uint8_t)(s2[c] ^ 0x80u) : s2[c]);
                    int32_t prod = (a1 - zp1_s) * (a2 - zp2_s);
                    int8_t  q_s8 = mte_requantize_scalar(
                        prod, rec0.effective_bias, rec0.mult, rec0.rshift, zp_s8, cmin_s, cmax_s
                    );
                    uint8_t pre_b = out_is_u8 ? (uint8_t)((uint8_t)q_s8 ^ 0x80u) : (uint8_t)q_s8;
                    dst[c] = (fused_lut != 0u) ? st->lut_buf[pre_b] : pre_b;
                }
            }
            sim_cycles = (pw_rows * hwd->k_len) / lanes;
        }
    }
    /* 4. Standalone 256B Programmable Lookup Table (LUT_ACT) */
    else if (op_mode == (uint8_t)LITENPU_HW_OP_LUT_ACT) {
        uint32_t sp_low  = hwd->spatial_cfg & 0xFFFFu;
        uint32_t pw_rows = (sp_low == 0u) ? eff_m : sp_low;
        if (sp_low == 0u && eff_m > tm) {
            return mte_fail_cfg(hw_err_mask_out);
        }
        if (pw_rows == 0u || hwd->k_len == 0u || (hwd->k_len % dma_bytes) != 0u) {
            return mte_fail_cfg(hw_err_mask_out);
        }

        uint64_t in_bytes  = (pw_rows > 1u)
            ? (((uint64_t)(pw_rows - 1u) * (uint64_t)hwd->in_row_stride) + (uint64_t)hwd->k_len)
            : (uint64_t)hwd->k_len;
        uint64_t out_bytes = (pw_rows > 1u)
            ? (((uint64_t)(pw_rows - 1u) * (uint64_t)hwd->out_row_stride) + (uint64_t)hwd->k_len)
            : (uint64_t)hwd->k_len;

        const uint8_t *p_in = (const uint8_t *)mte_resolve_ptr(
            resolve_fn, resolve_ctx, core_id, in_sp, hwd->in_base, in_bytes, false, hw_err_mask_out
        );
        if (p_in == NULL) {
            return LITENPU_ERR_HAL_DMA;
        }
        uint8_t *p_out = (uint8_t *)mte_resolve_ptr(
            resolve_fn, resolve_ctx, core_id, out_sp, hwd->out_base, out_bytes, true, hw_err_mask_out
        );
        if (p_out == NULL) {
            return LITENPU_ERR_HAL_DMA;
        }
        if (mte_load_lut_if_needed(st, resolve_fn, resolve_ctx, core_id, lut_sp, hwd->in2_stride,
                                   reuse_lut, hw_err_mask_out) != LITENPU_OK) {
            return LITENPU_ERR_HAL_DMA;
        }

        for (uint32_t r = 0u; r < pw_rows; ++r) {
            const uint8_t *src = p_in  + ((size_t)r * hwd->in_row_stride);
            uint8_t       *dst = p_out + ((size_t)r * hwd->out_row_stride);
            for (uint32_t c = 0u; c < hwd->k_len; ++c) {
                dst[c] = st->lut_buf[src[c]];
            }
        }
        sim_cycles = (pw_rows * hwd->k_len) / lanes;
    }
    /* 5. 2D Streaming DMA Operations (COPY_2D, FILL_CONST, RESIZE_NN, GATHER_ROWS) */
    else if (op_mode == (uint8_t)LITENPU_HW_OP_DMA_2D_OP) {
        if (hwd->k_len == 0u || (hwd->k_len % dma_bytes) != 0u) {
            return mte_fail_cfg(hw_err_mask_out);
        }
        uint8_t submode = (uint8_t)(hwd->window_cfg & 0xFFu);

        if (submode == (uint8_t)LITENPU_DMA_OP_COPY_2D) {
            uint32_t sp_low  = hwd->spatial_cfg & 0xFFFFu;
            uint32_t pw_rows = (sp_low == 0u) ? eff_m : sp_low;
            if ((sp_low == 0u && eff_m > tm) || pw_rows == 0u) {
                return mte_fail_cfg(hw_err_mask_out);
            }
            uint64_t in_bytes  = (pw_rows > 1u)
                ? (((uint64_t)(pw_rows - 1u) * (uint64_t)hwd->in_row_stride) + (uint64_t)hwd->k_len)
                : (uint64_t)hwd->k_len;
            uint64_t out_bytes = (pw_rows > 1u)
                ? (((uint64_t)(pw_rows - 1u) * (uint64_t)hwd->out_row_stride) + (uint64_t)hwd->k_len)
                : (uint64_t)hwd->k_len;
            const uint8_t *p_in = (const uint8_t *)mte_resolve_ptr(
                resolve_fn, resolve_ctx, core_id, in_sp, hwd->in_base, in_bytes, false, hw_err_mask_out
            );
            if (p_in == NULL) {
                return LITENPU_ERR_HAL_DMA;
            }
            uint8_t *p_out = (uint8_t *)mte_resolve_ptr(
                resolve_fn, resolve_ctx, core_id, out_sp, hwd->out_base, out_bytes, true, hw_err_mask_out
            );
            if (p_out == NULL) {
                return LITENPU_ERR_HAL_DMA;
            }
            for (uint32_t r = 0u; r < pw_rows; ++r) {
                mte_memmove(p_out + ((size_t)r * hwd->out_row_stride),
                            p_in  + ((size_t)r * hwd->in_row_stride),
                            (size_t)hwd->k_len);
            }
            sim_cycles = (pw_rows * hwd->k_len) / dma_bytes;
        } else if (submode == (uint8_t)LITENPU_DMA_OP_FILL_CONST) {
            uint32_t sp_low  = hwd->spatial_cfg & 0xFFFFu;
            uint32_t pw_rows = (sp_low == 0u) ? eff_m : sp_low;
            if ((sp_low == 0u && eff_m > tm) || pw_rows == 0u) {
                return mte_fail_cfg(hw_err_mask_out);
            }
            uint64_t out_bytes = (pw_rows > 1u)
                ? (((uint64_t)(pw_rows - 1u) * (uint64_t)hwd->out_row_stride) + (uint64_t)hwd->k_len)
                : (uint64_t)hwd->k_len;
            uint8_t *p_out = (uint8_t *)mte_resolve_ptr(
                resolve_fn, resolve_ctx, core_id, out_sp, hwd->out_base, out_bytes, true, hw_err_mask_out
            );
            if (p_out == NULL) {
                return LITENPU_ERR_HAL_DMA;
            }
            uint8_t fill_b = (uint8_t)(hwd->pad_zp_cfg & 0xFFu);
            for (uint32_t r = 0u; r < pw_rows; ++r) {
                mte_memset(p_out + ((size_t)r * hwd->out_row_stride), fill_b, (size_t)hwd->k_len);
            }
            sim_cycles = (pw_rows * hwd->k_len) / dma_bytes;
        } else if (submode == (uint8_t)LITENPU_DMA_OP_RESIZE_NN) {
            uint32_t rsz_h  = (hwd->spatial_cfg >> 16) & 0xFFFFu;
            uint32_t rsz_w  = hwd->spatial_cfg & 0xFFFFu;
            uint32_t rsz_sh = (hwd->window_cfg >> 20) & 0x0Fu;
            uint32_t rsz_sw = (hwd->window_cfg >> 16) & 0x0Fu;
            uint32_t max_px = ((tm * tk) > LITENPU_DEFAULT_RESIZE_MAX_PIXEL_BYTES)
                ? (tm * tk)
                : LITENPU_DEFAULT_RESIZE_MAX_PIXEL_BYTES;
            if (rsz_h == 0u || rsz_w == 0u || rsz_sh == 0u || rsz_sw == 0u ||
                hwd->k_len > max_px) {
                return mte_fail_cfg(hw_err_mask_out);
            }
            uint32_t pix_bytes = hwd->k_len;
            uint64_t in_bytes  = (rsz_h > 1u)
                ? (((uint64_t)(rsz_h - 1u) * (uint64_t)hwd->in_row_stride) + ((uint64_t)rsz_w * pix_bytes))
                : ((uint64_t)rsz_w * pix_bytes);
            uint32_t out_h     = rsz_h * rsz_sh;
            uint64_t out_bytes = (out_h > 1u)
                ? (((uint64_t)(out_h - 1u) * (uint64_t)hwd->out_row_stride) + ((uint64_t)rsz_w * rsz_sw * pix_bytes))
                : ((uint64_t)rsz_w * rsz_sw * pix_bytes);
            const uint8_t *p_in = (const uint8_t *)mte_resolve_ptr(
                resolve_fn, resolve_ctx, core_id, in_sp, hwd->in_base, in_bytes, false, hw_err_mask_out
            );
            if (p_in == NULL) {
                return LITENPU_ERR_HAL_DMA;
            }
            uint8_t *p_out = (uint8_t *)mte_resolve_ptr(
                resolve_fn, resolve_ctx, core_id, out_sp, hwd->out_base, out_bytes, true, hw_err_mask_out
            );
            if (p_out == NULL) {
                return LITENPU_ERR_HAL_DMA;
            }
            for (uint32_t ih = 0u; ih < rsz_h; ++ih) {
                const uint8_t *src_row = p_in + ((size_t)ih * hwd->in_row_stride);
                for (uint32_t rh = 0u; rh < rsz_sh; ++rh) {
                    uint32_t out_y = ih * rsz_sh + rh;
                    uint8_t *dst_row = p_out + ((size_t)out_y * hwd->out_row_stride);
                    for (uint32_t iw = 0u; iw < rsz_w; ++iw) {
                        const uint8_t *pix = src_row + ((size_t)iw * pix_bytes);
                        for (uint32_t rw = 0u; rw < rsz_sw; ++rw) {
                            uint8_t *dst_pix = dst_row + ((size_t)(iw * rsz_sw + rw) * pix_bytes);
                            mte_memcpy(dst_pix, pix, (size_t)pix_bytes);
                        }
                    }
                }
            }
            sim_cycles = (rsz_h * rsz_sh * rsz_w * rsz_sw * pix_bytes) / dma_bytes;
        } else if (submode == (uint8_t)LITENPU_DMA_OP_GATHER_ROWS) {
            uint32_t sp_low  = hwd->spatial_cfg & 0xFFFFu;
            uint32_t pw_rows = (sp_low == 0u) ? eff_m : sp_low;
            if ((sp_low == 0u && eff_m > tm) || pw_rows == 0u) {
                return mte_fail_cfg(hw_err_mask_out);
            }
            if ((hwd->in_row_stride % dma_bytes) != 0u ||
                (pw_rows > 1u && (hwd->out_row_stride % dma_bytes) != 0u)) {
                return mte_fail_cfg(hw_err_mask_out);
            }
            const uint8_t *p_in2 = (const uint8_t *)mte_resolve_ptr(
                resolve_fn, resolve_ctx, core_id, in2_sp, hwd->in2_base, (uint64_t)pw_rows * 4ULL, false, hw_err_mask_out
            );
            if (p_in2 == NULL) {
                return LITENPU_ERR_HAL_DMA;
            }
            uint64_t out_bytes = (pw_rows > 1u)
                ? (((uint64_t)(pw_rows - 1u) * (uint64_t)hwd->out_row_stride) + (uint64_t)hwd->k_len)
                : (uint64_t)hwd->k_len;
            uint8_t *p_out = (uint8_t *)mte_resolve_ptr(
                resolve_fn, resolve_ctx, core_id, out_sp, hwd->out_base, out_bytes, true, hw_err_mask_out
            );
            if (p_out == NULL) {
                return LITENPU_ERR_HAL_DMA;
            }
            for (uint32_t r = 0u; r < pw_rows; ++r) {
                uint32_t idx_u32 = mte_load_le32(p_in2 + ((size_t)r * 4u));
                if ((idx_u32 >> 31) != 0u ||
                    (hwd->tile_coord != 0u && idx_u32 >= hwd->tile_coord)) {
                    return mte_fail_dma(hw_err_mask_out, LITENPU_STATUS_DMA_ERR);
                }
                uint64_t off64 = (uint64_t)idx_u32 * (uint64_t)hwd->in_row_stride;
                if ((off64 >> LITENPU_PHYS_ADDR_BITS) != 0ULL) {
                    return mte_fail_dma(hw_err_mask_out, LITENPU_STATUS_DMA_ERR);
                }
                const uint8_t *p_in_row = (const uint8_t *)mte_resolve_ptr(
                    resolve_fn, resolve_ctx, core_id, in_sp, hwd->in_base, off64 + (uint64_t)hwd->k_len, false, hw_err_mask_out
                );
                if (p_in_row == NULL) {
                    return LITENPU_ERR_HAL_DMA;
                }
                mte_memmove(p_out + ((size_t)r * hwd->out_row_stride),
                            p_in_row + (size_t)off64,
                            (size_t)hwd->k_len);
            }
            sim_cycles = (pw_rows * hwd->k_len) / dma_bytes + ((pw_rows + (dma_bytes / 4u) - 1u) / (dma_bytes / 4u));
        } else {
            return mte_fail_cfg(hw_err_mask_out);
        }
    }
    /* 6. On-Chip [eff_m, eff_n] -> [eff_n, TM] 2D Tile Transpose (TRANSPOSE_2D) */
    else if (is_trans) {
        if (tm < dma_bytes || (tm % dma_bytes) != 0u ||
            tn < dma_bytes || (tn % dma_bytes) != 0u ||
            fused_lut != 0u || spatial_im2col != 0u) {
            return mte_fail_cfg(hw_err_mask_out);
        }
        if (!mte_is_valid_8bit_dtype(in_dtype, caps->dtype_mask) ||
            !mte_is_valid_8bit_dtype(out_dt_eff, caps->dtype_mask)) {
            return mte_fail_cfg(hw_err_mask_out);
        }
        uint32_t req_n = hwd->tile_coord & 0xFFu;
        uint32_t eff_n = (req_n == 0u) ? tn : req_n;
        if (eff_m == 0u || eff_m > tm || eff_n == 0u || req_n > tn) {
            return mte_fail_cfg(hw_err_mask_out);
        }
        if ((hwd->in_row_stride % dma_bytes) != 0u || hwd->in_row_stride < tn ||
            (hwd->out_row_stride % dma_bytes) != 0u || hwd->out_row_stride < tm) {
            return mte_fail_cfg(hw_err_mask_out);
        }

        uint64_t in_bytes  = (eff_m > 1u)
            ? (((uint64_t)(eff_m - 1u) * (uint64_t)hwd->in_row_stride) + (uint64_t)eff_n)
            : (uint64_t)eff_n;
        uint64_t out_bytes = (eff_n > 1u)
            ? (((uint64_t)(eff_n - 1u) * (uint64_t)hwd->out_row_stride) + (uint64_t)tm)
            : (uint64_t)tm;
        const uint8_t *p_in = (const uint8_t *)mte_resolve_ptr(
            resolve_fn, resolve_ctx, core_id, in_sp, hwd->in_base, in_bytes, false, hw_err_mask_out
        );
        if (p_in == NULL) {
            return LITENPU_ERR_HAL_DMA;
        }
        uint8_t *p_out = (uint8_t *)mte_resolve_ptr(
            resolve_fn, resolve_ctx, core_id, out_sp, hwd->out_base, out_bytes, true, hw_err_mask_out
        );
        if (p_out == NULL) {
            return LITENPU_ERR_HAL_DMA;
        }

        uint8_t fill_b = (uint8_t)(hwd->pad_zp_cfg & 0xFFu);
        uint8_t mat[LITENPU_MOCK_MAX_TILE_DIM][LITENPU_MOCK_MAX_TILE_DIM];
        for (uint32_t r = 0u; r < tm; ++r) {
            mte_memset(mat[r], fill_b, (size_t)tn);
        }
        for (uint32_t r = 0u; r < eff_m; ++r) {
            const uint8_t *srow = p_in + ((size_t)r * hwd->in_row_stride);
            for (uint32_t c = 0u; c < eff_n; ++c) {
                mat[r][c] = srow[c];
            }
        }
        for (uint32_t c = 0u; c < eff_n; ++c) {
            uint8_t *drow = p_out + ((size_t)c * hwd->out_row_stride);
            for (uint32_t r = 0u; r < tm; ++r) {
                drow[r] = mat[r][c];
            }
        }
        sim_cycles = ((eff_m * tn) + (eff_n * tm)) / dma_bytes;
    }
    /* 7. Dynamic Activation x Activation Batched MatMul (BMM_DYN: A @ B or A @ B^T) */
    else if (is_bmm) {
        if (eff_m == 0u || eff_m > tm || spatial_im2col != 0u) {
            return mte_fail_cfg(hw_err_mask_out);
        }
        if (hwd->k_len == 0u || hwd->k_len < tk ||
            (hwd->k_len % tk) != 0u || (hwd->k_len % simd_k) != 0u) {
            return mte_fail_cfg(hw_err_mask_out);
        }
        if (!mte_is_valid_8bit_dtype(in_dtype, caps->dtype_mask) ||
            !mte_is_valid_8bit_dtype(w_dtype,  caps->dtype_mask) ||
            !mte_is_valid_8bit_dtype(out_dt_eff, caps->dtype_mask)) {
            return mte_fail_cfg(hw_err_mask_out);
        }
        uint32_t req_n     = hwd->tile_coord & 0xFFu;
        uint32_t eff_n     = (req_n == 0u) ? tn : req_n;
        uint32_t b_min_str = (modifier_flag != 0u) ? tk : tn;
        if (req_n > tn || (hwd->in2_stride % dma_bytes) != 0u || hwd->in2_stride < b_min_str) {
            return mte_fail_cfg(hw_err_mask_out);
        }
        if (hwd->spatial_cfg != 0u && hwd->spatial_cfg > hwd->k_len) {
            return mte_fail_cfg(hw_err_mask_out);
        }

        uint32_t k_valid = (hwd->spatial_cfg == 0u) ? hwd->k_len : hwd->spatial_cfg;
        int      trans_b = (modifier_flag != 0u) ? 1 : 0;
        uint64_t in_bytes = (eff_m > 1u)
            ? (((uint64_t)(eff_m - 1u) * (uint64_t)hwd->in_row_stride) + (uint64_t)hwd->k_len)
            : (uint64_t)hwd->k_len;
        uint64_t in2_bytes;
        if (trans_b) {
            in2_bytes = (eff_n > 1u)
                ? (((uint64_t)(eff_n - 1u) * (uint64_t)hwd->in2_stride) + (uint64_t)k_valid)
                : (uint64_t)k_valid;
        } else {
            in2_bytes = (k_valid > 1u)
                ? (((uint64_t)(k_valid - 1u) * (uint64_t)hwd->in2_stride) + (uint64_t)eff_n)
                : (uint64_t)eff_n;
        }
        if (k_valid == 0u) {
            in2_bytes = 0u;
        }

        const uint8_t *p_in = (const uint8_t *)mte_resolve_ptr(
            resolve_fn, resolve_ctx, core_id, in_sp, hwd->in_base, in_bytes, false, hw_err_mask_out
        );
        if (p_in == NULL) {
            return LITENPU_ERR_HAL_DMA;
        }
        const uint8_t *p_in2 = (const uint8_t *)mte_resolve_ptr(
            resolve_fn, resolve_ctx, core_id, in2_sp, hwd->in2_base, in2_bytes, false, hw_err_mask_out
        );
        if (p_in2 == NULL) {
            return LITENPU_ERR_HAL_DMA;
        }

        uint8_t *p_out = NULL;
        if (accum_out != 0u) {
            uint64_t out_bytes = (eff_m > 1u)
                ? (((uint64_t)(eff_m - 1u) * (uint64_t)hwd->out_row_stride) + (uint64_t)tn)
                : (uint64_t)tn;
            p_out = (uint8_t *)mte_resolve_ptr(
                resolve_fn, resolve_ctx, core_id, out_sp, hwd->out_base, out_bytes, true, hw_err_mask_out
            );
            if (p_out == NULL) {
                return LITENPU_ERR_HAL_DMA;
            }
            if (mte_load_epi_if_needed(st, resolve_fn, resolve_ctx, core_id, epi_sp, hwd->epi_base,
                                       op_mode, per_channel, reuse_epi, tn, hw_err_mask_out) != LITENPU_OK) {
                return LITENPU_ERR_HAL_DMA;
            }
            if (fused_lut != 0u) {
                if (mte_load_lut_if_needed(st, resolve_fn, resolve_ctx, core_id, w_sp, hwd->weight_base,
                                           reuse_lut, hw_err_mask_out) != LITENPU_OK) {
                    return LITENPU_ERR_HAL_DMA;
                }
            }
        }

        int     in_is_u8  = (in_dtype   == (uint8_t)LITENPU_DTYPE_UINT8) ? 1 : 0;
        int     w_is_u8   = (w_dtype    == (uint8_t)LITENPU_DTYPE_UINT8) ? 1 : 0;
        int     out_is_u8 = (out_dt_eff == (uint8_t)LITENPU_DTYPE_UINT8) ? 1 : 0;
        uint8_t zpa_raw   = (uint8_t)(hwd->pad_zp_cfg & 0xFFu);
        uint8_t zpb_raw   = (uint8_t)((hwd->pad_zp_cfg >> 8) & 0xFFu);
        int8_t  zpa_s8    = (int8_t)(in_is_u8 ? (uint8_t)(zpa_raw ^ 0x80u) : zpa_raw);
        int8_t  zpb_s8    = (int8_t)(w_is_u8  ? (uint8_t)(zpb_raw ^ 0x80u) : zpb_raw);

        if (accum_init != 0u) {
            for (uint32_t nl = 0u; nl < tn; ++nl) {
                st->col_sum_b[nl] = 0;
            }
            for (uint32_t m = 0u; m < eff_m; ++m) {
                st->row_sum_x[m] = 0;
                for (uint32_t nl = 0u; nl < tn; ++nl) {
                    st->acc[m][nl] = 0;
                }
            }
        }

        uint32_t k_tiles = hwd->k_len / tk;
        for (uint32_t kt = 0u; kt < k_tiles; ++kt) {
            uint32_t k_base    = kt * tk;
            uint32_t cur_eff_k = (k_valid >= (k_base + tk))
                ? tk
                : ((k_valid > k_base) ? (k_valid - k_base) : 0u);

            int8_t b_s8[LITENPU_MOCK_MAX_TILE_DIM][LITENPU_MOCK_MAX_TILE_DIM];
            for (uint32_t kl = 0u; kl < tk; ++kl) {
                mte_memset(b_s8[kl], (uint8_t)zpb_s8, (size_t)tn);
            }

            if (cur_eff_k > 0u) {
                if (trans_b) {
                    for (uint32_t nl = 0u; nl < eff_n; ++nl) {
                        const uint8_t *brow = p_in2 + ((size_t)nl * hwd->in2_stride) + (size_t)k_base;
                        for (uint32_t kl = 0u; kl < cur_eff_k; ++kl) {
                            uint8_t wb = w_is_u8 ? (uint8_t)(brow[kl] ^ 0x80u) : brow[kl];
                            b_s8[kl][nl] = (int8_t)wb;
                        }
                    }
                } else {
                    for (uint32_t kl = 0u; kl < cur_eff_k; ++kl) {
                        const uint8_t *brow = p_in2 + ((size_t)(k_base + kl) * hwd->in2_stride);
                        for (uint32_t nl = 0u; nl < eff_n; ++nl) {
                            uint8_t wb = w_is_u8 ? (uint8_t)(brow[nl] ^ 0x80u) : brow[nl];
                            b_s8[kl][nl] = (int8_t)wb;
                        }
                    }
                }
            }

            for (uint32_t nl = 0u; nl < tn; ++nl) {
                int32_t c_step = 0;
                for (uint32_t kl = 0u; kl < tk; ++kl) {
                    c_step = (int32_t)((uint32_t)c_step + (uint32_t)(int32_t)b_s8[kl][nl]);
                }
                st->col_sum_b[nl] = (int32_t)((uint32_t)st->col_sum_b[nl] + (uint32_t)c_step);
            }

            for (uint32_t m = 0u; m < eff_m; ++m) {
                const uint8_t *arow = p_in + ((size_t)m * hwd->in_row_stride) + (size_t)k_base;
                int8_t  a_vec[LITENPU_MOCK_MAX_TILE_DIM];
                int32_t r_step = 0;
                for (uint32_t kl = 0u; kl < tk; ++kl) {
                    int8_t av = ((k_base + kl) >= k_valid)
                        ? zpa_s8
                        : (int8_t)(in_is_u8 ? (uint8_t)(arow[kl] ^ 0x80u) : arow[kl]);
                    a_vec[kl] = av;
                    r_step = (int32_t)((uint32_t)r_step + (uint32_t)(int32_t)av);
                }
                st->row_sum_x[m] = (int32_t)((uint32_t)st->row_sum_x[m] + (uint32_t)r_step);

                for (uint32_t nl = 0u; nl < tn; ++nl) {
                    int32_t dot = 0;
                    for (uint32_t kl = 0u; kl < tk; ++kl) {
                        dot += (int32_t)a_vec[kl] * (int32_t)b_s8[kl][nl];
                    }
                    st->acc[m][nl] = (int32_t)((uint32_t)st->acc[m][nl] + (uint32_t)dot);
                }
            }
        }

        if (accum_out != 0u) {
            litenpu_channel_epilogue_t broadcast_epi = mte_read_epi_buf(st->epi_buf, 0u);
            int32_t zpa_s32 = (int32_t)zpa_s8;
            int32_t zpb_s32 = (int32_t)zpb_s8;
            int8_t  zp_s8   = (int8_t)(out_is_u8 ? ((uint8_t)out_zp    ^ 0x80u) : (uint8_t)out_zp);
            int16_t cmin_s  = (int16_t)(int8_t)(out_is_u8 ? ((uint8_t)clamp_min ^ 0x80u) : (uint8_t)clamp_min);
            int16_t cmax_s  = (int16_t)(int8_t)(out_is_u8 ? ((uint8_t)clamp_max ^ 0x80u) : (uint8_t)clamp_max);

            for (uint32_t nl = 0u; nl < tn; ++nl) {
                litenpu_channel_epilogue_t epi = (per_channel != 0u)
                    ? mte_read_epi_buf(st->epi_buf, nl)
                    : broadcast_epi;
                int32_t c_corr = (int32_t)((uint32_t)zpa_s32 * (uint32_t)st->col_sum_b[nl]);

                for (uint32_t m = 0u; m < eff_m; ++m) {
                    int32_t r_corr  = (int32_t)((uint32_t)zpb_s32 * (uint32_t)st->row_sum_x[m]);
                    int32_t acc_val = (int32_t)(
                        (uint32_t)st->acc[m][nl] - (uint32_t)r_corr - (uint32_t)c_corr
                    );
                    int8_t q_s8 = mte_requantize_scalar(
                        acc_val, epi.effective_bias, epi.mult, epi.rshift, zp_s8, cmin_s, cmax_s
                    );
                    uint8_t pre_b = out_is_u8 ? (uint8_t)((uint8_t)q_s8 ^ 0x80u) : (uint8_t)q_s8;
                    uint8_t out_b = (fused_lut != 0u) ? st->lut_buf[pre_b] : pre_b;
                    uint8_t *out_row = p_out + ((size_t)m * hwd->out_row_stride);
                    out_row[nl] = out_b;
                }
            }
        }

        uint32_t k_steps  = hwd->k_len / simd_k;
        uint32_t n_groups = (tn + lanes - 1u) / lanes;
        sim_cycles = k_steps * eff_m * n_groups;
    }
    /* 8. Row Normalization & Softmax Peer Engine (LAYERNORM, RMSNORM, ROW_SOFTMAX) */
    else if (is_norm) {
        if (spatial_im2col != 0u || fused_lut != 0u) {
            return mte_fail_cfg(hw_err_mask_out);
        }
        if (!mte_is_valid_8bit_dtype(in_dtype, caps->dtype_mask) ||
            !mte_is_valid_8bit_dtype(out_dt_eff, caps->dtype_mask)) {
            return mte_fail_cfg(hw_err_mask_out);
        }
        uint32_t row_bytes = hwd->k_len;
        if (row_bytes == 0u || row_bytes > LITENPU_DEFAULT_NORM_MAX_ROW_BYTES || (row_bytes % dma_bytes) != 0u) {
            return mte_fail_cfg(hw_err_mask_out);
        }
        uint32_t sp_hi       = (hwd->spatial_cfg >> 16) & 0xFFFFu;
        uint32_t sp_lo       = hwd->spatial_cfg & 0xFFFFu;
        uint8_t  aux_low8    = (uint8_t)(hwd->window_cfg & 0xFFu);
        int      causal_inc  = ((aux_low8 & LITENPU_NORM_AUX_CAUSAL_ROW_INC) != 0u) ? 1 : 0;
        uint32_t tc_lo16     = hwd->tile_coord & 0xFFFFu;
        uint32_t max_c_valid = (tc_lo16 == 0u) ? row_bytes : tc_lo16;
        uint32_t c_valid     = (sp_hi == 0u) ? row_bytes : sp_hi;
        if ((aux_low8 & (uint8_t)~LITENPU_NORM_AUX_CAUSAL_ROW_INC) != 0u) {
            return mte_fail_cfg(hw_err_mask_out);
        }
        if (causal_inc) {
            if (op_mode != (uint8_t)LITENPU_HW_OP_ROW_SOFTMAX ||
                sp_hi == 0u || sp_hi > max_c_valid || max_c_valid > row_bytes) {
                return mte_fail_cfg(hw_err_mask_out);
            }
        } else if (c_valid == 0u || c_valid > row_bytes) {
            return mte_fail_cfg(hw_err_mask_out);
        }
        if (sp_lo == 0u && eff_m > tm) {
            return mte_fail_cfg(hw_err_mask_out);
        }
        uint32_t num_rows = (sp_lo == 0u) ? eff_m : sp_lo;
        if (num_rows == 0u) {
            return mte_fail_cfg(hw_err_mask_out);
        }
        if (num_rows > 1u) {
            if ((hwd->in_row_stride % dma_bytes) != 0u || hwd->in_row_stride < row_bytes ||
                (hwd->out_row_stride % dma_bytes) != 0u || hwd->out_row_stride < row_bytes) {
                return mte_fail_cfg(hw_err_mask_out);
            }
        }

        uint64_t in_bytes  = (num_rows > 1u)
            ? (((uint64_t)(num_rows - 1u) * (uint64_t)hwd->in_row_stride) + (uint64_t)row_bytes)
            : (uint64_t)row_bytes;
        uint64_t out_bytes = (num_rows > 1u)
            ? (((uint64_t)(num_rows - 1u) * (uint64_t)hwd->out_row_stride) + (uint64_t)row_bytes)
            : (uint64_t)row_bytes;
        uint32_t epi_recs  = (op_mode == (uint8_t)LITENPU_HW_OP_ROW_SOFTMAX)
            ? 1u
            : ((per_channel != 0u) ? (c_valid + 1u) : 2u);
        uint64_t epi_bytes = (uint64_t)epi_recs * (uint64_t)LITENPU_CHANNEL_EPILOGUE_BYTES;

        const uint8_t *p_in = (const uint8_t *)mte_resolve_ptr(
            resolve_fn, resolve_ctx, core_id, in_sp, hwd->in_base, in_bytes, false, hw_err_mask_out
        );
        if (p_in == NULL) {
            return LITENPU_ERR_HAL_DMA;
        }
        const uint8_t *p_epi = (const uint8_t *)mte_resolve_ptr(
            resolve_fn, resolve_ctx, core_id, epi_sp, hwd->epi_base, epi_bytes, false, hw_err_mask_out
        );
        if (p_epi == NULL) {
            return LITENPU_ERR_HAL_DMA;
        }
        uint8_t *p_out = (uint8_t *)mte_resolve_ptr(
            resolve_fn, resolve_ctx, core_id, out_sp, hwd->out_base, out_bytes, true, hw_err_mask_out
        );
        if (p_out == NULL) {
            return LITENPU_ERR_HAL_DMA;
        }

        int     in_is_u8   = (in_dtype   == (uint8_t)LITENPU_DTYPE_UINT8) ? 1 : 0;
        int     out_is_u8  = (out_dt_eff == (uint8_t)LITENPU_DTYPE_UINT8) ? 1 : 0;
        uint8_t in_zp_raw  = (uint8_t)(hwd->pad_zp_cfg & 0xFFu);
        uint8_t out_zp_raw = (uint8_t)out_zp;
        int32_t in_zp_val  = in_is_u8  ? (int32_t)in_zp_raw  : (int32_t)(int8_t)in_zp_raw;
        int32_t out_zp_s32 = out_is_u8 ? (int32_t)out_zp_raw : (int32_t)(int8_t)out_zp_raw;
        int32_t cmin_s32   = out_is_u8 ? (int32_t)(uint8_t)clamp_min : (int32_t)clamp_min;
        int32_t cmax_s32   = out_is_u8 ? (int32_t)(uint8_t)clamp_max : (int32_t)clamp_max;
        int32_t mz_s32     = (out_zp_s32 < cmin_s32)
            ? cmin_s32
            : ((out_zp_s32 > cmax_s32) ? cmax_s32 : out_zp_s32);
        uint8_t tail_pad_b = causal_inc ? (uint8_t)mz_s32 : out_zp_raw;

        litenpu_channel_epilogue_t hdr_rec = mte_read_epi_buf(p_epi, 0u);
        uint8_t rbuf[LITENPU_DEFAULT_NORM_MAX_ROW_BYTES];

        if (op_mode == (uint8_t)LITENPU_HW_OP_ROW_SOFTMAX) {
            uint64_t inv_out_q16 = (uint64_t)(uint32_t)hdr_rec.effective_bias;
            uint32_t exp_mult    = (hdr_rec.mult < 0 || hdr_rec.rshift > 62u) ? 0u : (uint32_t)hdr_rec.mult;
            uint8_t  exp_rsh     = hdr_rec.rshift;
            uint32_t row_cv      = c_valid;

            for (uint32_t r = 0u; r < num_rows; ++r) {
                const uint8_t *srow = p_in  + ((size_t)r * hwd->in_row_stride);
                uint8_t       *drow = p_out + ((size_t)r * hwd->out_row_stride);
                mte_memcpy(rbuf, srow, (size_t)row_bytes);

                int32_t r_max = in_is_u8 ? (int32_t)rbuf[0] : (int32_t)(int8_t)rbuf[0];
                for (uint32_t c = 1u; c < row_cv; ++c) {
                    int32_t v = in_is_u8 ? (int32_t)rbuf[c] : (int32_t)(int8_t)rbuf[c];
                    if (v > r_max) {
                        r_max = v;
                    }
                }

                uint64_t sum_w = 0u;
                for (uint32_t c = 0u; c < row_cv; ++c) {
                    int32_t  v    = in_is_u8 ? (int32_t)rbuf[c] : (int32_t)(int8_t)rbuf[c];
                    uint64_t diff = (r_max > v) ? (uint64_t)(uint32_t)(r_max - v) : 0u;
                    uint64_t prod = diff * (uint64_t)exp_mult;
                    uint64_t idx  = (exp_rsh == 0u)
                        ? prod
                        : ((exp_rsh <= 47u) ? ((prod + (1ULL << (exp_rsh - 1u))) >> exp_rsh) : 0u);
                    if (idx > 512u) {
                        idx = 512u;
                    }
                    sum_w += (uint64_t)mte_softmax_exp_q16(idx);
                }

                uint64_t den = sum_w << 16;
                for (uint32_t c = 0u; c < row_bytes; ++c) {
                    if (c >= row_cv) {
                        drow[c] = tail_pad_b;
                        continue;
                    }
                    int32_t  v    = in_is_u8 ? (int32_t)rbuf[c] : (int32_t)(int8_t)rbuf[c];
                    uint64_t diff = (r_max > v) ? (uint64_t)(uint32_t)(r_max - v) : 0u;
                    uint64_t prod = diff * (uint64_t)exp_mult;
                    uint64_t idx  = (exp_rsh == 0u)
                        ? prod
                        : ((exp_rsh <= 47u) ? ((prod + (1ULL << (exp_rsh - 1u))) >> exp_rsh) : 0u);
                    if (idx > 512u) {
                        idx = 512u;
                    }
                    uint64_t w_c  = (uint64_t)mte_softmax_exp_q16(idx);
                    uint64_t rem0 = (w_c * inv_out_q16) + (den >> 1);
                    uint64_t q_in = (rem0 < den)
                        ? 0u
                        : ((rem0 >= (den << 9)) ? 512u : (rem0 / den));
                    int32_t q_s32 = (int32_t)q_in + out_zp_s32;
                    if (q_s32 < cmin_s32) {
                        q_s32 = cmin_s32;
                    }
                    if (q_s32 > cmax_s32) {
                        q_s32 = cmax_s32;
                    }
                    drow[c] = (uint8_t)q_s32;
                }
                if (causal_inc && row_cv < max_c_valid) {
                    row_cv += 1u;
                }
            }
        } else {
            int      is_ln     = (op_mode == (uint8_t)LITENPU_HW_OP_LAYERNORM) ? 1 : 0;
            uint32_t raw_eps   = (uint32_t)hdr_rec.effective_bias;
            uint32_t eff_eps   = (raw_eps == 0u) ? 1u : raw_eps;
            litenpu_channel_epilogue_t bcast_aff = mte_read_epi_buf(p_epi, 1u);

            for (uint32_t r = 0u; r < num_rows; ++r) {
                const uint8_t *srow = p_in  + ((size_t)r * hwd->in_row_stride);
                uint8_t       *drow = p_out + ((size_t)r * hwd->out_row_stride);
                mte_memcpy(rbuf, srow, (size_t)row_bytes);

                int64_t mean_q8 = 0;
                if (is_ln) {
                    int64_t sum_d = 0;
                    for (uint32_t c = 0u; c < c_valid; ++c) {
                        int32_t v = in_is_u8 ? (int32_t)rbuf[c] : (int32_t)(int8_t)rbuf[c];
                        sum_d += (int64_t)(v - in_zp_val);
                    }
                    int64_t num_m  = sum_d * (int64_t)256;
                    int64_t half_c = (int64_t)(c_valid >> 1);
                    mean_q8 = (num_m >= 0)
                        ? ((num_m + half_c) / (int64_t)c_valid)
                        : -(((-num_m) + half_c) / (int64_t)c_valid);
                }

                uint64_t sum_sq = 0u;
                for (uint32_t c = 0u; c < c_valid; ++c) {
                    int32_t  v        = in_is_u8 ? (int32_t)rbuf[c] : (int32_t)(int8_t)rbuf[c];
                    int64_t  diff_q8  = ((int64_t)(v - in_zp_val) * (int64_t)256) - mean_q8;
                    uint64_t abs_diff = (diff_q8 < 0) ? (uint64_t)(-diff_q8) : (uint64_t)diff_q8;
                    sum_sq += abs_diff * abs_diff;
                }

                uint64_t var_q16     = ((sum_sq + (uint64_t)(c_valid >> 1)) / (uint64_t)c_valid) + (uint64_t)eff_eps;
                uint64_t std_q16     = mte_isqrt_u64(var_q16 << 16);
                if (std_q16 == 0u) {
                    std_q16 = 1u;
                }
                uint64_t inv_std_q20 = (((uint64_t)1u << 36) + (std_q16 >> 1)) / std_q16;

                for (uint32_t c = 0u; c < row_bytes; ++c) {
                    if (c >= c_valid) {
                        drow[c] = out_zp_raw;
                        continue;
                    }
                    litenpu_channel_epilogue_t aff = (per_channel != 0u)
                        ? mte_read_epi_buf(p_epi, c + 1u)
                        : bcast_aff;
                    int64_t gamma_q16 = (int64_t)aff.mult;
                    int64_t beta_q16  = is_ln ? (int64_t)aff.effective_bias : 0;
                    int32_t v         = in_is_u8 ? (int32_t)rbuf[c] : (int32_t)(int8_t)rbuf[c];
                    int64_t diff_q8   = ((int64_t)(v - in_zp_val) * (int64_t)256) - mean_q8;
                    int64_t prod_norm = diff_q8 * (int64_t)inv_std_q20;
                    int64_t norm_q16  = (prod_norm + ((int64_t)1 << 11)) >> 12;
                    int64_t acc_q32   = (norm_q16 * gamma_q16) + (beta_q16 * (int64_t)65536);
                    int64_t scaled    = ((acc_q32 + ((int64_t)1 << 31)) >> 32) + (int64_t)out_zp_s32;
                    if (scaled < (int64_t)cmin_s32) {
                        scaled = (int64_t)cmin_s32;
                    }
                    if (scaled > (int64_t)cmax_s32) {
                        scaled = (int64_t)cmax_s32;
                    }
                    drow[c] = (uint8_t)scaled;
                }
            }
        }
        sim_cycles = num_rows * (row_bytes + (c_valid * 2u) + 80u);
    } else {
        return mte_fail_cfg(hw_err_mask_out);
    }

    if (sim_cycles == 0u) {
        sim_cycles = 1u;
    }
    if (cycles_out != NULL) {
        *cycles_out = sim_cycles;
    }
    return LITENPU_OK;
}
