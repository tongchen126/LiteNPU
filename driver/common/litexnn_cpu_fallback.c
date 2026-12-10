/*
 * This file is part of LiteXNN.
 *
 * Copyright (c) 2026 LiteXNN Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Strictly Freestanding C99 bit-exact CPU quantization, dequantization, and
 * operator fallback implementations (`litexnn_cpu_fallback.c`).
 *
 * Zero OS/POSIX/libc/<math.h>/<string.h> dependencies and zero `malloc`/`free`.
 */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "litexnn_cmd_builder.h"

/* Internal Freestanding Byte, Bit & Fixed-Point Helpers ---------------------------------------- */

static void cf_memcpy(void *dst, const void *src, size_t n)
{
    uint8_t       *d = (uint8_t *)dst;
    const uint8_t *s = (const uint8_t *)src;
    size_t         i;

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

static void cf_memset(void *dst, uint8_t val, size_t n)
{
    uint8_t *d = (uint8_t *)dst;
    size_t   i;

    for (i = 0u; i < n; ++i) {
        d[i] = val;
    }
}

static uint32_t cf_f32_to_bits(float v)
{
    const uint8_t *p = (const uint8_t *)&v;
    return (uint32_t)p[0] |
           ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

static bool cf_f32_is_valid_pos_scale(float s)
{
    uint32_t u       = cf_f32_to_bits(s);
    uint32_t sign    = (u >> 31) & 1u;
    uint32_t exp_raw = (u >> 23) & 0xFFu;

    if (exp_raw == 0xFFu || (u & 0x7FFFFFFFu) == 0u || sign != 0u) {
        return false;
    }
    return true;
}

static int32_t cf_round_f32_to_i32(float x)
{
    int32_t t;
    float   frac;

    /* NaN check */
    if (x != x) {
        return 0;
    }
    if (x >= 2147483520.0f) {
        return 2147483647;
    }
    if (x <= -2147483648.0f) {
        return (-2147483647 - 1);
    }

    t    = (int32_t)x;
    frac = x - (float)t;
    if (frac > 0.5f) {
        t += 1;
    } else if (frac < -0.5f) {
        t -= 1;
    } else if (frac == 0.5f) {
        if ((t & 1) != 0) {
            t += 1;
        }
    } else if (frac == -0.5f) {
        if ((t & 1) != 0) {
            t -= 1;
        }
    }
    return t;
}

static uint32_t cf_load_le32(const uint8_t *p)
{
    return (uint32_t)p[0] |
           ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

static uint16_t cf_load_le16(const uint8_t *p)
{
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static litexnn_channel_epilogue_t cf_load_epilogue(const void *ptr)
{
    litexnn_channel_epilogue_t rec;
    const uint8_t             *p = (const uint8_t *)ptr;

    rec.effective_bias = (int32_t)cf_load_le32(p + 0u);
    rec.mult           = (int32_t)cf_load_le32(p + 4u);
    rec.rshift         = p[8];
    rec.w_zp           = (int8_t)p[9];
    rec.reserved[0]    = p[10];
    rec.reserved[1]    = p[11];
    return rec;
}

static int32_t cf_decode_elem(uint8_t raw_byte, bool is_u8)
{
    return is_u8 ? (int32_t)raw_byte : (int32_t)(int8_t)raw_byte;
}

static int8_t cf_requantize_scalar(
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

static uint8_t cf_requantize_to_byte(
    int32_t acc_i32,
    int32_t effective_bias,
    int32_t mult,
    uint8_t rshift,
    int32_t out_zp_val,
    int32_t clamp_min,
    int32_t clamp_max)
{
    int64_t acc    = (int64_t)acc_i32 + (int64_t)effective_bias;
    int64_t prod   = (rshift > 62u) ? 0 : (acc * (int64_t)mult);
    uint8_t sh     = (rshift > 62u) ? 0u : rshift;
    int64_t nudged = (sh > 0u) ? (prod + ((int64_t)1 << (sh - 1u))) : prod;
    int64_t scaled = ((sh > 0u) ? (nudged >> sh) : nudged) + (int64_t)out_zp_val;

    if (scaled < (int64_t)clamp_min) {
        scaled = (int64_t)clamp_min;
    }
    if (scaled > (int64_t)clamp_max) {
        scaled = (int64_t)clamp_max;
    }
    return (uint8_t)(int32_t)scaled;
}

static uint64_t cf_isqrt_u64(uint64_t n)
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

/* Deterministic Q16 exp(-i / 32.0) LUT for i = 1..377 (i = 0 -> 65536, i >= 378 -> 0) */
static const uint16_t k_cf_softmax_exp_lut_tail[377] = {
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

static uint32_t cf_softmax_exp_q16(int64_t idx)
{
    if (idx <= 0) {
        return 65536u;
    }
    if (idx >= 378) {
        return 0u;
    }
    return (uint32_t)k_cf_softmax_exp_lut_tail[(size_t)(idx - 1)];
}

/* W4A8 & Tile-Packed Weight Helpers ------------------------------------------------------------ */

static void cf_resolve_caps(
    const litexnn_core_caps_t *caps,
    uint32_t                  *tm,
    uint32_t                  *tn,
    uint32_t                  *tk,
    uint32_t                  *simd_k,
    uint32_t                  *lanes_n,
    uint32_t                  *dma_bytes)
{
    *tm        = (caps != NULL && caps->tile_m > 0u)    ? (uint32_t)caps->tile_m    : 16u;
    *tn        = (caps != NULL && caps->tile_n > 0u)    ? (uint32_t)caps->tile_n    : 16u;
    *tk        = (caps != NULL && caps->tile_k > 0u)    ? (uint32_t)caps->tile_k    : 16u;
    *simd_k    = (caps != NULL && caps->simd_k > 0u)    ? (uint32_t)caps->simd_k    : 8u;
    *lanes_n   = (caps != NULL && caps->lanes_n > 0u)   ? (uint32_t)caps->lanes_n   : 8u;
    *dma_bytes = (caps != NULL && caps->dma_bytes > 0u) ? (uint32_t)caps->dma_bytes : 16u;
}

static bool cf_w4_is_double_k(uint32_t tk, uint32_t sk, uint32_t ln, uint32_t dma_bytes)
{
    if (sk == 0u || dma_bytes == 0u) {
        return false;
    }
    return (((tk / sk) % 2u) == 0u) &&
           ((dma_bytes / sk) >= 2u) &&
           ((ln * sk) >= dma_bytes);
}

static int32_t cf_decode_nibble_s4(uint8_t nib_u4, bool is_u4)
{
    uint8_t x = (uint8_t)((nib_u4 & 0x0Fu) ^ (is_u4 ? 0x08u : 0x00u));
    return (x >= 8u) ? ((int32_t)x - 16) : (int32_t)x;
}

static void cf_decode_group_param_u16(const uint8_t *p, uint32_t *g_mult_out, int32_t *g_wzp_out)
{
    uint16_t w16 = cf_load_le16(p);
    uint16_t r6  = (uint16_t)((w16 >> 10) & 0x3Fu);

    *g_mult_out = (uint32_t)(w16 & 0x03FFu);
    *g_wzp_out  = (r6 >= 32u) ? ((int32_t)r6 - 64) : (int32_t)r6;
}

static int32_t cf_read_packed_w4_elem(
    const uint8_t *ktile_bytes,
    uint32_t       tn,
    uint32_t       simd_k,
    uint32_t       lanes_n,
    bool           double_k,
    bool           is_u4,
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

    return cf_decode_nibble_s4(nib, is_u4);
}

static size_t cf_gemm_ntile_bytes(
    uint32_t tn,
    uint32_t tk,
    uint32_t dma_bytes,
    uint32_t k_padded,
    bool     w_is_4b,
    bool     grp_quant,
    uint32_t group_size)
{
    size_t num_kt;
    size_t ktile_b;
    size_t num_grps;
    size_t hdr_b;

    if (!w_is_4b) {
        return (size_t)k_padded * (size_t)tn;
    }
    num_kt  = (size_t)(k_padded / tk);
    ktile_b = (size_t)((tn * tk) / 2u);
    if (!grp_quant) {
        return num_kt * ktile_b;
    }
    num_grps = (size_t)((k_padded + group_size - 1u) / group_size);
    hdr_b    = (size_t)((((2u * tn) + dma_bytes - 1u) / dma_bytes) * dma_bytes);
    return (num_grps * hdr_b) + (num_kt * ktile_b);
}

static int32_t cf_read_packed_w_diff_and_mult(
    const uint8_t *w_nt_base,
    uint32_t       tn,
    uint32_t       tk,
    uint32_t       simd_k,
    uint32_t       lanes_n,
    uint32_t       dma_bytes,
    bool           double_k,
    bool           w_is_4b,
    bool           w_is_u4,
    bool           w_is_u8,
    bool           grp_quant,
    uint32_t       group_size,
    int32_t        per_ch_wzp,
    uint32_t       nl,
    uint32_t       k_idx,
    uint32_t      *g_mult_out)
{
    uint32_t kt;
    uint32_t kl;
    size_t   ktile_b;
    uint32_t kt_per_grp;
    uint32_t g_idx;
    uint32_t sub_kt;
    size_t   hdr_b;
    size_t   grp_stride;
    const uint8_t *hdr_ptr;
    const uint8_t *kt_ptr;
    uint32_t g_mult;
    int32_t  g_wzp;
    int32_t  w_s4;

    if (!w_is_4b) {
        uint32_t ks  = k_idx / simd_k;
        uint32_t s   = k_idx % simd_k;
        uint8_t  raw = w_nt_base[((((size_t)ks * tn) + nl) * simd_k) + s];
        int32_t  ws8 = (int32_t)(int8_t)(w_is_u8 ? (uint8_t)(raw ^ 0x80u) : raw);
        *g_mult_out  = 1u;
        return ws8 - per_ch_wzp;
    }

    kt      = k_idx / tk;
    kl      = k_idx % tk;
    ktile_b = (size_t)((tn * tk) / 2u);

    if (!grp_quant) {
        kt_ptr      = w_nt_base + ((size_t)kt * ktile_b);
        w_s4        = cf_read_packed_w4_elem(kt_ptr, tn, simd_k, lanes_n, double_k, w_is_u4, nl, kl);
        *g_mult_out = 1u;
        return w_s4 - per_ch_wzp;
    }

    kt_per_grp = group_size / tk;
    g_idx      = kt / kt_per_grp;
    sub_kt     = kt % kt_per_grp;
    hdr_b      = (size_t)((((2u * tn) + dma_bytes - 1u) / dma_bytes) * dma_bytes);
    grp_stride = hdr_b + ((size_t)kt_per_grp * ktile_b);
    hdr_ptr    = w_nt_base + ((size_t)g_idx * grp_stride);
    g_mult     = 0u;
    g_wzp      = 0;
    cf_decode_group_param_u16(hdr_ptr + ((size_t)nl * 2u), &g_mult, &g_wzp);

    kt_ptr      = hdr_ptr + hdr_b + ((size_t)sub_kt * ktile_b);
    w_s4        = cf_read_packed_w4_elem(kt_ptr, tn, simd_k, lanes_n, double_k, w_is_u4, nl, kl);
    *g_mult_out = g_mult;
    return w_s4 - g_wzp;
}

static int32_t cf_read_raw_w_diff(
    const uint8_t *w_row,
    uint32_t       k_idx,
    bool           w_is_4b,
    bool           w_is_u4,
    bool           w_is_u8,
    int32_t        wzp)
{
    uint8_t raw = w_row[k_idx];
    if (w_is_4b) {
        int32_t ws4 = cf_decode_nibble_s4((uint8_t)(raw & 0x0Fu), w_is_u4);
        return ws4 - wzp;
    }
    return (int32_t)(int8_t)(w_is_u8 ? (uint8_t)(raw ^ 0x80u) : raw) - wzp;
}

static void cf_setup_out_quant(
    const litexnn_cpu_op_desc_t *op,
    bool                        *out_is_u8,
    int8_t                      *zp_s8,
    int16_t                     *cmin_s,
    int16_t                     *cmax_s)
{
    bool u8 = (op->out_dtype == LITEXNN_DTYPE_UINT8);
    *out_is_u8 = u8;
    *zp_s8     = (int8_t)(u8 ? ((uint8_t)op->out_zp ^ 0x80u) : (uint8_t)op->out_zp);
    *cmin_s    = (int16_t)(u8 ? (op->clamp_min - 128) : op->clamp_min);
    *cmax_s    = (int16_t)(u8 ? (op->clamp_max - 128) : op->clamp_max);
}

static litexnn_channel_epilogue_t cf_get_epi(const litexnn_cpu_op_desc_t *op, uint32_t idx)
{
    litexnn_channel_epilogue_t def_epi = { 0, 1, 0u, 0, { 0u, 0u } };
    const uint8_t             *eb;

    if (op->epilogue == NULL) {
        return def_epi;
    }
    eb = (const uint8_t *)op->epilogue;
    return cf_load_epilogue(eb + ((size_t)(op->per_channel ? idx : 0u) * LITEXNN_CHANNEL_EPILOGUE_BYTES));
}

static bool cf_is_w4_dtype(litexnn_dtype_t dt)
{
    return (dt == LITEXNN_DTYPE_INT4 || dt == LITEXNN_DTYPE_UINT4);
}

static bool cf_is_valid_act_dtype(litexnn_dtype_t dt)
{
    return (dt == LITEXNN_DTYPE_INT8 || dt == LITEXNN_DTYPE_UINT8);
}

static bool cf_is_valid_w_dtype(litexnn_dtype_t dt)
{
    return (dt == LITEXNN_DTYPE_INT8 || dt == LITEXNN_DTYPE_UINT8 ||
            dt == LITEXNN_DTYPE_INT4 || dt == LITEXNN_DTYPE_UINT4);
}

/* Public Quantization & Dequantization APIs ---------------------------------------------------- */

int litexnn_cpu_quantize_f32(
    const float    *src_f32,
    void           *dst_q,
    size_t          num_elems,
    float           scale,
    int32_t         zero_point,
    litexnn_dtype_t dst_dtype)
{
    size_t i;

    if (src_f32 == NULL || dst_q == NULL) {
        return LITEXNN_ERR_NULL_PTR;
    }
    if (!cf_f32_is_valid_pos_scale(scale)) {
        return LITEXNN_ERR_INVALID_ARG;
    }
    if (!cf_is_valid_act_dtype(dst_dtype)) {
        return LITEXNN_ERR_UNSUPPORTED_DTYPE;
    }

    if (dst_dtype == LITEXNN_DTYPE_UINT8) {
        uint8_t *dst = (uint8_t *)dst_q;
        for (i = 0u; i < num_elems; ++i) {
            int64_t q = (int64_t)cf_round_f32_to_i32(src_f32[i] / scale) + (int64_t)zero_point;
            if (q < 0) {
                q = 0;
            } else if (q > 255) {
                q = 255;
            }
            dst[i] = (uint8_t)q;
        }
    } else {
        int8_t *dst = (int8_t *)dst_q;
        for (i = 0u; i < num_elems; ++i) {
            int64_t q = (int64_t)cf_round_f32_to_i32(src_f32[i] / scale) + (int64_t)zero_point;
            if (q < -128) {
                q = -128;
            } else if (q > 127) {
                q = 127;
            }
            dst[i] = (int8_t)q;
        }
    }
    return LITEXNN_OK;
}

int litexnn_cpu_dequantize_f32(
    const void     *src_q,
    float          *dst_f32,
    size_t          num_elems,
    float           scale,
    int32_t         zero_point,
    litexnn_dtype_t src_dtype)
{
    size_t i;

    if (src_q == NULL || dst_f32 == NULL) {
        return LITEXNN_ERR_NULL_PTR;
    }
    if (!cf_f32_is_valid_pos_scale(scale)) {
        return LITEXNN_ERR_INVALID_ARG;
    }
    if (!cf_is_valid_act_dtype(src_dtype)) {
        return LITEXNN_ERR_UNSUPPORTED_DTYPE;
    }

    if (src_dtype == LITEXNN_DTYPE_UINT8) {
        const uint8_t *src = (const uint8_t *)src_q;
        for (i = 0u; i < num_elems; ++i) {
            dst_f32[i] = (float)((int32_t)src[i] - zero_point) * scale;
        }
    } else {
        const int8_t *src = (const int8_t *)src_q;
        for (i = 0u; i < num_elems; ++i) {
            dst_f32[i] = (float)((int32_t)src[i] - zero_point) * scale;
        }
    }
    return LITEXNN_OK;
}

/* Individual Operator Fallbacks ---------------------------------------------------------------- */

static int cf_exec_gemm(const litexnn_cpu_op_desc_t *op)
{
    uint32_t b;
    uint32_t oh;
    uint32_t ow;
    uint32_t m_rows;
    uint32_t k_cols;
    uint32_t n_cols;
    uint32_t s_str;
    uint32_t d_str;
    uint32_t tm;
    uint32_t tn;
    uint32_t tk;
    uint32_t simd_k;
    uint32_t lanes_n;
    uint32_t dma_bytes;
    uint32_t k_padded;
    bool     in_is_u8;
    bool     w_is_u8;
    bool     w_is_4b;
    bool     w_is_u4;
    bool     grp_quant;
    bool     double_k;
    size_t   nt_bytes;
    bool     out_is_u8;
    int8_t   zp_s8;
    int16_t  cmin_s;
    int16_t  cmax_s;
    uint32_t m;

    if (op->in1 == NULL || op->weights == NULL || op->out == NULL) {
        return LITEXNN_ERR_NULL_PTR;
    }
    if (!cf_is_valid_act_dtype(op->in1_dtype) || !cf_is_valid_act_dtype(op->out_dtype) ||
        !cf_is_valid_w_dtype(op->w_dtype)) {
        return LITEXNN_ERR_UNSUPPORTED_DTYPE;
    }

    b      = (op->batch > 0u) ? op->batch : 1u;
    oh     = (op->out_h > 0u) ? op->out_h : ((op->in_h > 0u) ? op->in_h : 1u);
    ow     = (op->out_w > 0u) ? op->out_w : ((op->in_w > 0u) ? op->in_w : 1u);
    m_rows = b * oh * ow;
    k_cols = op->in_c;
    n_cols = op->out_c;
    if (k_cols == 0u || n_cols == 0u) {
        return LITEXNN_ERR_BOUNDS;
    }

    s_str = (op->in1_row_stride == 0u) ? k_cols : op->in1_row_stride;
    d_str = (op->out_row_stride == 0u) ? n_cols : op->out_row_stride;
    if (s_str < k_cols || d_str < n_cols) {
        return LITEXNN_ERR_BOUNDS;
    }

    cf_resolve_caps(op->caps, &tm, &tn, &tk, &simd_k, &lanes_n, &dma_bytes);
    if ((tk % simd_k) != 0u || (tn % lanes_n) != 0u) {
        return LITEXNN_ERR_INVALID_ARG;
    }

    in_is_u8  = (op->in1_dtype == LITEXNN_DTYPE_UINT8);
    w_is_u8   = (op->w_dtype == LITEXNN_DTYPE_UINT8);
    w_is_4b   = cf_is_w4_dtype(op->w_dtype);
    w_is_u4   = (op->w_dtype == LITEXNN_DTYPE_UINT4);
    grp_quant = (op->group_size > 0u);
    if (grp_quant) {
        if (!op->weights_packed || !w_is_4b ||
            (op->group_size != 16u && op->group_size != 32u &&
             op->group_size != 64u && op->group_size != 128u) ||
            (op->group_size < tk) || ((op->group_size % tk) != 0u)) {
            return LITEXNN_ERR_INVALID_ARG;
        }
    }

    k_padded = ((k_cols + tk - 1u) / tk) * tk;
    double_k = cf_w4_is_double_k(tk, simd_k, lanes_n, dma_bytes);
    nt_bytes = op->weights_packed
        ? cf_gemm_ntile_bytes(tn, tk, dma_bytes, k_padded, w_is_4b, grp_quant, op->group_size)
        : 0u;
    cf_setup_out_quant(op, &out_is_u8, &zp_s8, &cmin_s, &cmax_s);

    for (m = 0u; m < m_rows; ++m) {
        const uint8_t *srow = (const uint8_t *)op->in1 + ((size_t)m * s_str);
        uint8_t       *drow = (uint8_t *)op->out + ((size_t)m * d_str);
        uint32_t       oc;

        for (oc = 0u; oc < n_cols; ++oc) {
            litexnn_channel_epilogue_t epi = cf_get_epi(op, oc);
            int32_t wzp_ch = (op->asym_w_zp && !grp_quant) ? (int32_t)epi.w_zp : 0;
            int32_t acc    = 0;

            if (op->weights_packed) {
                uint32_t       nt   = oc / tn;
                uint32_t       nl   = oc % tn;
                const uint8_t *w_nt = (const uint8_t *)op->weights + ((size_t)nt * nt_bytes);

                if (!grp_quant) {
                    uint32_t k;
                    for (k = 0u; k < k_cols; ++k) {
                        int32_t  xs = (int32_t)(int8_t)(in_is_u8 ? (uint8_t)(srow[k] ^ 0x80u) : srow[k]);
                        uint32_t gm = 1u;
                        int32_t  wd = cf_read_packed_w_diff_and_mult(
                            w_nt, tn, tk, simd_k, lanes_n, dma_bytes, double_k,
                            w_is_4b, w_is_u4, w_is_u8, false, 0u, wzp_ch, nl, k, &gm);
                        acc = (int32_t)((uint32_t)acc + (uint32_t)(xs * wd));
                    }
                } else {
                    uint32_t g0;
                    for (g0 = 0u; g0 < k_cols; g0 += op->group_size) {
                        uint32_t g_end = ((g0 + op->group_size) < k_cols) ? (g0 + op->group_size) : k_cols;
                        int32_t  dot_g = 0;
                        uint32_t gm    = 0u;
                        uint32_t k;
                        for (k = g0; k < g_end; ++k) {
                            int32_t xs = (int32_t)(int8_t)(in_is_u8 ? (uint8_t)(srow[k] ^ 0x80u) : srow[k]);
                            int32_t wd = cf_read_packed_w_diff_and_mult(
                                w_nt, tn, tk, simd_k, lanes_n, dma_bytes, double_k,
                                w_is_4b, w_is_u4, w_is_u8, true, op->group_size, 0, nl, k, &gm);
                            dot_g += xs * wd;
                        }
                        acc = (int32_t)((uint32_t)acc + (uint32_t)(dot_g * (int32_t)gm));
                    }
                }
            } else {
                const uint8_t *w_row = (const uint8_t *)op->weights + ((size_t)oc * k_cols);
                uint32_t       k;
                for (k = 0u; k < k_cols; ++k) {
                    int32_t xs = (int32_t)(int8_t)(in_is_u8 ? (uint8_t)(srow[k] ^ 0x80u) : srow[k]);
                    int32_t wd = cf_read_raw_w_diff(w_row, k, w_is_4b, w_is_u4, w_is_u8, wzp_ch);
                    acc = (int32_t)((uint32_t)acc + (uint32_t)(xs * wd));
                }
            }

            {
                int8_t  q_s8  = cf_requantize_scalar(acc, epi.effective_bias, epi.mult, epi.rshift, zp_s8, cmin_s, cmax_s);
                uint8_t pre_b = out_is_u8 ? (uint8_t)((uint8_t)q_s8 ^ 0x80u) : (uint8_t)q_s8;
                drow[oc] = (op->lut256 != NULL) ? op->lut256[pre_b] : pre_b;
            }
        }
    }
    return LITEXNN_OK;
}

static int cf_exec_conv2d(const litexnn_cpu_op_desc_t *op)
{
    uint32_t batch;
    uint32_t kh;
    uint32_t kw;
    uint32_t sh;
    uint32_t sw;
    uint32_t dh;
    uint32_t dw;
    int32_t  pad_t;
    int32_t  pad_l;
    uint32_t in_h;
    uint32_t in_w;
    uint32_t in_c;
    uint32_t out_h;
    uint32_t out_w;
    uint32_t out_c;
    uint32_t s_str;
    uint32_t d_str;
    uint32_t tm;
    uint32_t tn;
    uint32_t tk;
    uint32_t simd_k;
    uint32_t lanes_n;
    uint32_t dma_bytes;
    uint32_t k_total;
    uint32_t k_padded;
    bool     in_is_u8;
    bool     w_is_u8;
    bool     w_is_4b;
    bool     w_is_u4;
    bool     grp_quant;
    bool     double_k;
    size_t   nt_bytes;
    uint8_t  in_zp_b;
    bool     out_is_u8;
    int8_t   zp_s8;
    int16_t  cmin_s;
    int16_t  cmax_s;
    uint32_t b;

    if (op->in1 == NULL || op->weights == NULL || op->out == NULL) {
        return LITEXNN_ERR_NULL_PTR;
    }
    if (!cf_is_valid_act_dtype(op->in1_dtype) || !cf_is_valid_act_dtype(op->out_dtype) ||
        !cf_is_valid_w_dtype(op->w_dtype)) {
        return LITEXNN_ERR_UNSUPPORTED_DTYPE;
    }

    batch = (op->batch > 0u) ? op->batch : 1u;
    kh    = (op->kh > 0u) ? (uint32_t)op->kh : 1u;
    kw    = (op->kw > 0u) ? (uint32_t)op->kw : 1u;
    sh    = (op->stride_h > 0u) ? (uint32_t)op->stride_h : 1u;
    sw    = (op->stride_w > 0u) ? (uint32_t)op->stride_w : 1u;
    dh    = (op->dilation_h > 0u) ? (uint32_t)op->dilation_h : 1u;
    dw    = (op->dilation_w > 0u) ? (uint32_t)op->dilation_w : 1u;
    pad_t = (int32_t)op->pad_top;
    pad_l = (int32_t)op->pad_left;
    in_h  = op->in_h;
    in_w  = op->in_w;
    in_c  = op->in_c;
    out_h = op->out_h;
    out_w = op->out_w;
    out_c = op->out_c;
    if (in_h == 0u || in_w == 0u || in_c == 0u || out_h == 0u || out_w == 0u || out_c == 0u) {
        return LITEXNN_ERR_BOUNDS;
    }

    s_str = (op->in1_row_stride == 0u) ? in_c : op->in1_row_stride;
    d_str = (op->out_row_stride == 0u) ? out_c : op->out_row_stride;
    if (s_str < in_c || d_str < out_c) {
        return LITEXNN_ERR_BOUNDS;
    }

    cf_resolve_caps(op->caps, &tm, &tn, &tk, &simd_k, &lanes_n, &dma_bytes);
    if ((tk % simd_k) != 0u || (tn % lanes_n) != 0u) {
        return LITEXNN_ERR_INVALID_ARG;
    }

    in_is_u8  = (op->in1_dtype == LITEXNN_DTYPE_UINT8);
    w_is_u8   = (op->w_dtype == LITEXNN_DTYPE_UINT8);
    w_is_4b   = cf_is_w4_dtype(op->w_dtype);
    w_is_u4   = (op->w_dtype == LITEXNN_DTYPE_UINT4);
    grp_quant = (op->group_size > 0u);
    if (grp_quant) {
        if (!op->weights_packed || !w_is_4b ||
            (op->group_size != 16u && op->group_size != 32u &&
             op->group_size != 64u && op->group_size != 128u) ||
            (op->group_size < tk) || ((op->group_size % tk) != 0u)) {
            return LITEXNN_ERR_INVALID_ARG;
        }
    }

    k_total  = kh * kw * in_c;
    k_padded = ((k_total + tk - 1u) / tk) * tk;
    double_k = cf_w4_is_double_k(tk, simd_k, lanes_n, dma_bytes);
    nt_bytes = op->weights_packed
        ? cf_gemm_ntile_bytes(tn, tk, dma_bytes, k_padded, w_is_4b, grp_quant, op->group_size)
        : 0u;
    in_zp_b  = (uint8_t)op->in1_zp;
    cf_setup_out_quant(op, &out_is_u8, &zp_s8, &cmin_s, &cmax_s);

    for (b = 0u; b < batch; ++b) {
        const uint8_t *src_b = (const uint8_t *)op->in1 + ((size_t)b * in_h * in_w * s_str);
        uint8_t       *dst_b = (uint8_t *)op->out + ((size_t)b * out_h * out_w * d_str);
        uint32_t       oh_i;

        for (oh_i = 0u; oh_i < out_h; ++oh_i) {
            uint32_t ow_i;
            for (ow_i = 0u; ow_i < out_w; ++ow_i) {
                uint8_t *dpix = dst_b + ((((size_t)oh_i * out_w) + ow_i) * d_str);
                uint32_t oc;

                for (oc = 0u; oc < out_c; ++oc) {
                    litexnn_channel_epilogue_t epi = cf_get_epi(op, oc);
                    int32_t        wzp_ch = (op->asym_w_zp && !grp_quant) ? (int32_t)epi.w_zp : 0;
                    const uint8_t *w_nt   = op->weights_packed
                        ? ((const uint8_t *)op->weights + ((size_t)(oc / tn) * nt_bytes))
                        : ((const uint8_t *)op->weights + ((size_t)oc * k_total));
                    uint32_t       nl     = oc % tn;
                    int32_t        acc    = 0;
                    uint32_t       kh_i;

                    for (kh_i = 0u; kh_i < kh; ++kh_i) {
                        int32_t  ih = (int32_t)(oh_i * sh + kh_i * dh) - pad_t;
                        uint32_t kw_i;
                        for (kw_i = 0u; kw_i < kw; ++kw_i) {
                            int32_t        iw    = (int32_t)(ow_i * sw + kw_i * dw) - pad_l;
                            bool           inb   = (ih >= 0 && ih < (int32_t)in_h && iw >= 0 && iw < (int32_t)in_w);
                            uint32_t       k_tap = (kh_i * kw + kw_i) * in_c;
                            const uint8_t *spix  = inb
                                ? (src_b + ((((size_t)(uint32_t)ih * in_w) + (size_t)(uint32_t)iw) * s_str))
                                : NULL;
                            uint32_t       ic;

                            for (ic = 0u; ic < in_c; ++ic) {
                                uint8_t rx = inb ? spix[ic] : in_zp_b;
                                int32_t xs = (int32_t)(int8_t)(in_is_u8 ? (uint8_t)(rx ^ 0x80u) : rx);
                                int32_t contrib;
                                if (op->weights_packed) {
                                    uint32_t gm = 1u;
                                    int32_t  wd = cf_read_packed_w_diff_and_mult(
                                        w_nt, tn, tk, simd_k, lanes_n, dma_bytes, double_k,
                                        w_is_4b, w_is_u4, w_is_u8, grp_quant, op->group_size,
                                        wzp_ch, nl, k_tap + ic, &gm);
                                    contrib = grp_quant ? ((xs * wd) * (int32_t)gm) : (xs * wd);
                                } else {
                                    int32_t wd = cf_read_raw_w_diff(
                                        w_nt, k_tap + ic, w_is_4b, w_is_u4, w_is_u8, wzp_ch);
                                    contrib = xs * wd;
                                }
                                acc = (int32_t)((uint32_t)acc + (uint32_t)contrib);
                            }
                        }
                    }

                    {
                        int8_t  q_s8  = cf_requantize_scalar(acc, epi.effective_bias, epi.mult, epi.rshift, zp_s8, cmin_s, cmax_s);
                        uint8_t pre_b = out_is_u8 ? (uint8_t)((uint8_t)q_s8 ^ 0x80u) : (uint8_t)q_s8;
                        dpix[oc] = (op->lut256 != NULL) ? op->lut256[pre_b] : pre_b;
                    }
                }
            }
        }
    }
    return LITEXNN_OK;
}

static int cf_exec_dwconv2d(const litexnn_cpu_op_desc_t *op)
{
    uint32_t batch;
    uint32_t kh;
    uint32_t kw;
    uint32_t sh;
    uint32_t sw;
    uint32_t dh;
    uint32_t dw;
    int32_t  pad_t;
    int32_t  pad_l;
    uint32_t ch;
    uint32_t in_h;
    uint32_t in_w;
    uint32_t out_h;
    uint32_t out_w;
    uint32_t s_str;
    uint32_t d_str;
    uint32_t tm;
    uint32_t tn;
    uint32_t tk;
    uint32_t simd_k;
    uint32_t lanes_n;
    uint32_t dma_bytes;
    uint32_t taps;
    bool     in_is_u8;
    bool     w_is_u8;
    uint8_t  in_zp_b;
    bool     out_is_u8;
    int8_t   zp_s8;
    int16_t  cmin_s;
    int16_t  cmax_s;
    uint32_t b;

    if (op->in1 == NULL || op->weights == NULL || op->out == NULL) {
        return LITEXNN_ERR_NULL_PTR;
    }
    if (!cf_is_valid_act_dtype(op->in1_dtype) || !cf_is_valid_act_dtype(op->out_dtype) ||
        !cf_is_valid_act_dtype(op->w_dtype)) {
        return LITEXNN_ERR_UNSUPPORTED_DTYPE;
    }

    batch = (op->batch > 0u) ? op->batch : 1u;
    kh    = (op->kh > 0u) ? (uint32_t)op->kh : 1u;
    kw    = (op->kw > 0u) ? (uint32_t)op->kw : 1u;
    sh    = (op->stride_h > 0u) ? (uint32_t)op->stride_h : 1u;
    sw    = (op->stride_w > 0u) ? (uint32_t)op->stride_w : 1u;
    dh    = (op->dilation_h > 0u) ? (uint32_t)op->dilation_h : 1u;
    dw    = (op->dilation_w > 0u) ? (uint32_t)op->dilation_w : 1u;
    pad_t = (int32_t)op->pad_top;
    pad_l = (int32_t)op->pad_left;
    ch    = op->in_c;
    in_h  = op->in_h;
    in_w  = op->in_w;
    out_h = op->out_h;
    out_w = op->out_w;
    if (ch == 0u || ch != op->out_c || in_h == 0u || in_w == 0u || out_h == 0u || out_w == 0u) {
        return LITEXNN_ERR_BOUNDS;
    }

    s_str = (op->in1_row_stride == 0u) ? ch : op->in1_row_stride;
    d_str = (op->out_row_stride == 0u) ? ch : op->out_row_stride;
    if (s_str < ch || d_str < ch) {
        return LITEXNN_ERR_BOUNDS;
    }

    cf_resolve_caps(op->caps, &tm, &tn, &tk, &simd_k, &lanes_n, &dma_bytes);
    taps     = kh * kw;
    in_is_u8 = (op->in1_dtype == LITEXNN_DTYPE_UINT8);
    w_is_u8  = (op->w_dtype == LITEXNN_DTYPE_UINT8);
    in_zp_b  = (uint8_t)op->in1_zp;
    cf_setup_out_quant(op, &out_is_u8, &zp_s8, &cmin_s, &cmax_s);

    for (b = 0u; b < batch; ++b) {
        const uint8_t *src_b = (const uint8_t *)op->in1 + ((size_t)b * in_h * in_w * s_str);
        uint8_t       *dst_b = (uint8_t *)op->out + ((size_t)b * out_h * out_w * d_str);
        uint32_t       c;

        for (c = 0u; c < ch; ++c) {
            uint32_t nt = c / tn;
            uint32_t nl = c % tn;
            litexnn_channel_epilogue_t epi = cf_get_epi(op, c);
            int32_t  wzp = op->asym_w_zp ? (int32_t)epi.w_zp : 0;
            uint32_t oh_i;

            for (oh_i = 0u; oh_i < out_h; ++oh_i) {
                uint32_t ow_i;
                for (ow_i = 0u; ow_i < out_w; ++ow_i) {
                    int32_t  acc     = 0;
                    uint32_t tap_idx = 0u;
                    uint32_t r;

                    for (r = 0u; r < kh; ++r) {
                        int32_t  ih = (int32_t)(oh_i * sh + r * dh) - pad_t;
                        uint32_t s;
                        for (s = 0u; s < kw; ++s, ++tap_idx) {
                            int32_t iw    = (int32_t)(ow_i * sw + s * dw) - pad_l;
                            uint8_t raw_x = (ih < 0 || ih >= (int32_t)in_h || iw < 0 || iw >= (int32_t)in_w)
                                ? in_zp_b
                                : src_b[((((size_t)(uint32_t)ih * in_w) + (size_t)(uint32_t)iw) * s_str) + c];
                            int32_t x_s8  = (int32_t)(int8_t)(in_is_u8 ? (uint8_t)(raw_x ^ 0x80u) : raw_x);
                            uint8_t raw_w = op->weights_packed
                                ? ((const uint8_t *)op->weights)[((((size_t)nt * taps) + tap_idx) * tn) + nl]
                                : ((const uint8_t *)op->weights)[((size_t)c * taps) + tap_idx];
                            int32_t w_s8  = (int32_t)(int8_t)(w_is_u8 ? (uint8_t)(raw_w ^ 0x80u) : raw_w);
                            acc += x_s8 * (w_s8 - wzp);
                        }
                    }

                    {
                        int8_t  q_s8  = cf_requantize_scalar(acc, epi.effective_bias, epi.mult, epi.rshift, zp_s8, cmin_s, cmax_s);
                        uint8_t pre_b = out_is_u8 ? (uint8_t)((uint8_t)q_s8 ^ 0x80u) : (uint8_t)q_s8;
                        uint8_t *dpix = dst_b + ((((size_t)oh_i * out_w) + ow_i) * d_str);
                        dpix[c] = (op->lut256 != NULL) ? op->lut256[pre_b] : pre_b;
                    }
                }
            }
        }
    }
    return LITEXNN_OK;
}

static int cf_exec_maxpool2d(const litexnn_cpu_op_desc_t *op)
{
    uint32_t batch;
    uint32_t kh;
    uint32_t kw;
    uint32_t sh;
    uint32_t sw;
    uint32_t dh;
    uint32_t dw;
    int32_t  pad_t;
    int32_t  pad_l;
    uint32_t ch;
    uint32_t in_h;
    uint32_t in_w;
    uint32_t out_h;
    uint32_t out_w;
    uint32_t s_str;
    uint32_t d_str;
    bool     in_is_u8;
    int32_t  min_init;
    bool     do_rescale;
    litexnn_channel_epilogue_t epi;
    uint32_t b;

    if (op->in1 == NULL || op->out == NULL) {
        return LITEXNN_ERR_NULL_PTR;
    }
    if (!cf_is_valid_act_dtype(op->in1_dtype) || !cf_is_valid_act_dtype(op->out_dtype)) {
        return LITEXNN_ERR_UNSUPPORTED_DTYPE;
    }

    batch = (op->batch > 0u) ? op->batch : 1u;
    kh    = (op->kh > 0u) ? (uint32_t)op->kh : 1u;
    kw    = (op->kw > 0u) ? (uint32_t)op->kw : 1u;
    sh    = (op->stride_h > 0u) ? (uint32_t)op->stride_h : 1u;
    sw    = (op->stride_w > 0u) ? (uint32_t)op->stride_w : 1u;
    dh    = (op->dilation_h > 0u) ? (uint32_t)op->dilation_h : 1u;
    dw    = (op->dilation_w > 0u) ? (uint32_t)op->dilation_w : 1u;
    pad_t = (int32_t)op->pad_top;
    pad_l = (int32_t)op->pad_left;
    ch    = op->in_c;
    in_h  = op->in_h;
    in_w  = op->in_w;
    out_h = op->out_h;
    out_w = op->out_w;
    if (ch == 0u || ch != op->out_c || in_h == 0u || in_w == 0u || out_h == 0u || out_w == 0u) {
        return LITEXNN_ERR_BOUNDS;
    }

    s_str = (op->in1_row_stride == 0u) ? ch : op->in1_row_stride;
    d_str = (op->out_row_stride == 0u) ? ch : op->out_row_stride;
    if (s_str < ch || d_str < ch) {
        return LITEXNN_ERR_BOUNDS;
    }

    in_is_u8   = (op->in1_dtype == LITEXNN_DTYPE_UINT8);
    min_init   = in_is_u8 ? 0 : -128;
    do_rescale = false;
    epi.effective_bias = 0;
    epi.mult           = 0;
    epi.rshift         = 0u;
    epi.w_zp           = 0;
    epi.reserved[0]    = 0u;
    epi.reserved[1]    = 0u;
    if (op->epilogue != NULL) {
        epi = cf_load_epilogue(op->epilogue);
        if (epi.mult != 0) {
            do_rescale = true;
        }
    }

    for (b = 0u; b < batch; ++b) {
        const uint8_t *src_b = (const uint8_t *)op->in1 + ((size_t)b * in_h * in_w * s_str);
        uint8_t       *dst_b = (uint8_t *)op->out + ((size_t)b * out_h * out_w * d_str);
        uint32_t       oh_i;

        for (oh_i = 0u; oh_i < out_h; ++oh_i) {
            uint32_t ow_i;
            for (ow_i = 0u; ow_i < out_w; ++ow_i) {
                uint8_t *dpix = dst_b + ((((size_t)oh_i * out_w) + ow_i) * d_str);
                uint32_t c;

                for (c = 0u; c < ch; ++c) {
                    int32_t  max_val = min_init;
                    uint32_t r;

                    for (r = 0u; r < kh; ++r) {
                        int32_t  ih = (int32_t)(oh_i * sh + r * dh) - pad_t;
                        uint32_t s;
                        for (s = 0u; s < kw; ++s) {
                            int32_t iw = (int32_t)(ow_i * sw + s * dw) - pad_l;
                            int32_t v;
                            if (ih < 0 || ih >= (int32_t)in_h || iw < 0 || iw >= (int32_t)in_w) {
                                v = min_init;
                            } else {
                                uint8_t raw = src_b[((((size_t)(uint32_t)ih * in_w) + (size_t)(uint32_t)iw) * s_str) + c];
                                v = cf_decode_elem(raw, in_is_u8);
                            }
                            if (v > max_val) {
                                max_val = v;
                            }
                        }
                    }

                    {
                        uint8_t pre_b;
                        if (do_rescale) {
                            int32_t out_zp_v = (op->out_dtype == LITEXNN_DTYPE_UINT8)
                                ? (int32_t)(uint8_t)op->out_zp
                                : op->out_zp;
                            pre_b = cf_requantize_to_byte(
                                max_val, epi.effective_bias, epi.mult, epi.rshift,
                                out_zp_v, op->clamp_min, op->clamp_max);
                        } else {
                            int32_t clamped = max_val;
                            if (clamped < op->clamp_min) {
                                clamped = op->clamp_min;
                            }
                            if (clamped > op->clamp_max) {
                                clamped = op->clamp_max;
                            }
                            pre_b = (uint8_t)clamped;
                        }
                        dpix[c] = (op->lut256 != NULL) ? op->lut256[pre_b] : pre_b;
                    }
                }
            }
        }
    }
    return LITEXNN_OK;
}

static int cf_exec_avgpool2d(const litexnn_cpu_op_desc_t *op, bool is_global)
{
    uint32_t batch;
    uint32_t kh;
    uint32_t kw;
    uint32_t sh;
    uint32_t sw;
    int32_t  pad_t;
    int32_t  pad_l;
    uint32_t ch;
    uint32_t in_h;
    uint32_t in_w;
    uint32_t out_h;
    uint32_t out_w;
    uint32_t s_str;
    uint32_t d_str;
    int32_t  denom;
    bool     in_is_u8;
    bool     out_is_u8;
    int32_t  in_zp_v;
    int32_t  out_zp_v;
    bool     has_epi;
    litexnn_channel_epilogue_t epi;
    uint32_t b;

    if (op->in1 == NULL || op->out == NULL) {
        return LITEXNN_ERR_NULL_PTR;
    }
    if (!cf_is_valid_act_dtype(op->in1_dtype) || !cf_is_valid_act_dtype(op->out_dtype)) {
        return LITEXNN_ERR_UNSUPPORTED_DTYPE;
    }

    batch = (op->batch > 0u) ? op->batch : 1u;
    in_h  = op->in_h;
    in_w  = op->in_w;
    ch    = op->in_c;
    out_h = op->out_h;
    out_w = op->out_w;
    if (in_h == 0u || in_w == 0u || ch == 0u || ch != op->out_c || out_h == 0u || out_w == 0u) {
        return LITEXNN_ERR_BOUNDS;
    }

    if (is_global) {
        if (out_h != 1u || out_w != 1u) {
            return LITEXNN_ERR_BOUNDS;
        }
        kh    = in_h;
        kw    = in_w;
        sh    = 1u;
        sw    = 1u;
        pad_t = 0;
        pad_l = 0;
    } else {
        kh    = (op->kh > 0u) ? (uint32_t)op->kh : 1u;
        kw    = (op->kw > 0u) ? (uint32_t)op->kw : 1u;
        sh    = (op->stride_h > 0u) ? (uint32_t)op->stride_h : 1u;
        sw    = (op->stride_w > 0u) ? (uint32_t)op->stride_w : 1u;
        pad_t = (int32_t)op->pad_top;
        pad_l = (int32_t)op->pad_left;
    }

    s_str = (op->in1_row_stride == 0u) ? ch : op->in1_row_stride;
    d_str = (op->out_row_stride == 0u) ? ch : op->out_row_stride;
    if (s_str < ch || d_str < ch) {
        return LITEXNN_ERR_BOUNDS;
    }

    denom     = (int32_t)(kh * kw);
    in_is_u8  = (op->in1_dtype == LITEXNN_DTYPE_UINT8);
    out_is_u8 = (op->out_dtype == LITEXNN_DTYPE_UINT8);
    in_zp_v   = in_is_u8 ? (int32_t)(uint8_t)op->in1_zp : op->in1_zp;
    out_zp_v  = out_is_u8 ? (int32_t)(uint8_t)op->out_zp : op->out_zp;
    has_epi   = (op->epilogue != NULL);
    epi.effective_bias = 0;
    epi.mult           = 0;
    epi.rshift         = 0u;
    epi.w_zp           = 0;
    epi.reserved[0]    = 0u;
    epi.reserved[1]    = 0u;
    if (has_epi) {
        epi = cf_load_epilogue(op->epilogue);
    }

    for (b = 0u; b < batch; ++b) {
        const uint8_t *src_b = (const uint8_t *)op->in1 + ((size_t)b * in_h * in_w * s_str);
        uint8_t       *dst_b = (uint8_t *)op->out + ((size_t)b * out_h * out_w * d_str);
        uint32_t       oh_i;

        for (oh_i = 0u; oh_i < out_h; ++oh_i) {
            uint32_t ow_i;
            for (ow_i = 0u; ow_i < out_w; ++ow_i) {
                uint8_t *dpix = dst_b + ((((size_t)oh_i * out_w) + ow_i) * d_str);
                uint32_t c;

                for (c = 0u; c < ch; ++c) {
                    int32_t  sum_i32   = 0;
                    int32_t  valid_cnt = 0;
                    uint32_t r;

                    for (r = 0u; r < kh; ++r) {
                        int32_t  ih = (int32_t)(oh_i * sh + r) - pad_t;
                        uint32_t s;
                        for (s = 0u; s < kw; ++s) {
                            int32_t iw = (int32_t)(ow_i * sw + s) - pad_l;
                            if (ih < 0 || ih >= (int32_t)in_h || iw < 0 || iw >= (int32_t)in_w) {
                                if (!op->exclude_pad) {
                                    sum_i32   += in_zp_v;
                                    valid_cnt += 1;
                                }
                            } else {
                                uint8_t raw = src_b[((((size_t)(uint32_t)ih * in_w) + (size_t)(uint32_t)iw) * s_str) + c];
                                sum_i32   += cf_decode_elem(raw, in_is_u8);
                                valid_cnt += 1;
                            }
                        }
                    }

                    {
                        uint8_t pre_b;
                        if (has_epi && (!op->exclude_pad || valid_cnt == denom)) {
                            pre_b = cf_requantize_to_byte(
                                sum_i32, epi.effective_bias, epi.mult, epi.rshift,
                                out_zp_v, op->clamp_min, op->clamp_max);
                        } else {
                            int32_t eff_den = (valid_cnt > 0) ? valid_cnt : 1;
                            int32_t diff    = sum_i32 - (eff_den * in_zp_v);
                            if (has_epi) {
                                int64_t num_scaled = (int64_t)diff * (int64_t)denom;
                                int32_t adj_diff   = (num_scaled >= 0)
                                    ? (int32_t)((num_scaled + (eff_den / 2)) / eff_den)
                                    : (int32_t)-(((-num_scaled) + (eff_den / 2)) / eff_den);
                                pre_b = cf_requantize_to_byte(
                                    adj_diff - epi.effective_bias,
                                    epi.effective_bias, epi.mult, epi.rshift,
                                    out_zp_v, op->clamp_min, op->clamp_max);
                            } else {
                                int32_t avg = (diff >= 0)
                                    ? ((diff + (eff_den / 2)) / eff_den)
                                    : -(((-diff) + (eff_den / 2)) / eff_den);
                                int32_t y = avg + out_zp_v;
                                if (y < op->clamp_min) {
                                    y = op->clamp_min;
                                }
                                if (y > op->clamp_max) {
                                    y = op->clamp_max;
                                }
                                pre_b = (uint8_t)y;
                            }
                        }
                        dpix[c] = (op->lut256 != NULL) ? op->lut256[pre_b] : pre_b;
                    }
                }
            }
        }
    }
    return LITEXNN_OK;
}

static int cf_exec_elemwise(const litexnn_cpu_op_desc_t *op, bool is_mul)
{
    uint32_t b;
    uint32_t oh;
    uint32_t ow;
    uint32_t m_rows;
    uint32_t ch;
    uint32_t s1_str;
    uint32_t s2_str;
    uint32_t d_str;
    bool     in1_is_u8;
    bool     in2_is_u8;
    bool     out_is_u8;
    int8_t   zp_s8;
    int16_t  cmin_s;
    int16_t  cmax_s;
    litexnn_channel_epilogue_t rec0;
    litexnn_channel_epilogue_t rec1;
    uint32_t m;

    if (op->in1 == NULL || op->in2 == NULL || op->out == NULL || op->epilogue == NULL) {
        return LITEXNN_ERR_NULL_PTR;
    }
    if (!cf_is_valid_act_dtype(op->in1_dtype) || !cf_is_valid_act_dtype(op->in2_dtype) ||
        !cf_is_valid_act_dtype(op->out_dtype)) {
        return LITEXNN_ERR_UNSUPPORTED_DTYPE;
    }

    b      = (op->batch > 0u) ? op->batch : 1u;
    oh     = (op->out_h > 0u) ? op->out_h : ((op->in_h > 0u) ? op->in_h : 1u);
    ow     = (op->out_w > 0u) ? op->out_w : ((op->in_w > 0u) ? op->in_w : 1u);
    m_rows = b * oh * ow;
    ch     = (op->out_c > 0u) ? op->out_c : op->in_c;
    if (ch == 0u) {
        return LITEXNN_ERR_BOUNDS;
    }

    s1_str = (op->in1_row_stride == 0u) ? ch : op->in1_row_stride;
    s2_str = (op->in2_row_stride == 0u) ? ch : op->in2_row_stride;
    d_str  = (op->out_row_stride == 0u) ? ch : op->out_row_stride;
    if (s1_str < ch || s2_str < ch || d_str < ch) {
        return LITEXNN_ERR_BOUNDS;
    }

    in1_is_u8 = (op->in1_dtype == LITEXNN_DTYPE_UINT8);
    in2_is_u8 = (op->in2_dtype == LITEXNN_DTYPE_UINT8);
    cf_setup_out_quant(op, &out_is_u8, &zp_s8, &cmin_s, &cmax_s);

    rec0 = cf_load_epilogue(op->epilogue);
    rec1 = cf_load_epilogue((const uint8_t *)op->epilogue + LITEXNN_CHANNEL_EPILOGUE_BYTES);

    if (!is_mul) {
        uint8_t r1 = (rec0.rshift > 62u) ? 0u : rec0.rshift;
        uint8_t r2 = (rec1.rshift > 62u) ? 0u : rec1.rshift;

        for (m = 0u; m < m_rows; ++m) {
            const uint8_t *row1 = (const uint8_t *)op->in1 + ((size_t)m * s1_str);
            const uint8_t *row2 = (const uint8_t *)op->in2 + (op->broadcast_in2 ? 0u : ((size_t)m * s2_str));
            uint8_t       *drow = (uint8_t *)op->out + ((size_t)m * d_str);
            uint32_t       c;

            for (c = 0u; c < ch; ++c) {
                int8_t  a1  = (int8_t)(in1_is_u8 ? (uint8_t)(row1[c] ^ 0x80u) : row1[c]);
                int8_t  a2  = (int8_t)(in2_is_u8 ? (uint8_t)(row2[c] ^ 0x80u) : row2[c]);
                int64_t d1  = (int64_t)a1 + (int64_t)rec0.effective_bias;
                int64_t d2  = (int64_t)a2 + (int64_t)rec1.effective_bias;
                int64_t p1  = (rec0.rshift > 62u) ? 0 : (d1 * (int64_t)rec0.mult);
                int64_t p2  = (rec1.rshift > 62u) ? 0 : (d2 * (int64_t)rec1.mult);
                int64_t sh1 = (r1 > 0u) ? ((p1 + ((int64_t)1 << (r1 - 1u))) >> r1) : p1;
                int64_t sh2 = (r2 > 0u) ? ((p2 + ((int64_t)1 << (r2 - 1u))) >> r2) : p2;
                int64_t y_s = sh1 + sh2 + (int64_t)zp_s8;
                uint8_t pre_b;

                if (y_s < (int64_t)cmin_s) {
                    y_s = (int64_t)cmin_s;
                }
                if (y_s > (int64_t)cmax_s) {
                    y_s = (int64_t)cmax_s;
                }
                pre_b   = out_is_u8 ? (uint8_t)((uint8_t)(int8_t)y_s ^ 0x80u) : (uint8_t)(int8_t)y_s;
                drow[c] = (op->lut256 != NULL) ? op->lut256[pre_b] : pre_b;
            }
        }
    } else {
        int32_t zp1_v = in1_is_u8 ? (int32_t)(uint8_t)op->in1_zp : op->in1_zp;
        int32_t zp2_v = in2_is_u8 ? (int32_t)(uint8_t)op->in2_zp : op->in2_zp;

        for (m = 0u; m < m_rows; ++m) {
            const uint8_t *row1 = (const uint8_t *)op->in1 + ((size_t)m * s1_str);
            const uint8_t *row2 = (const uint8_t *)op->in2 + (op->broadcast_in2 ? 0u : ((size_t)m * s2_str));
            uint8_t       *drow = (uint8_t *)op->out + ((size_t)m * d_str);
            uint32_t       c;

            for (c = 0u; c < ch; ++c) {
                int32_t x1_v  = cf_decode_elem(row1[c], in1_is_u8);
                int32_t x2_v  = cf_decode_elem(row2[c], in2_is_u8);
                int32_t prod  = (x1_v - zp1_v) * (x2_v - zp2_v);
                int8_t  q_s8  = cf_requantize_scalar(prod, rec0.effective_bias, rec0.mult, rec0.rshift, zp_s8, cmin_s, cmax_s);
                uint8_t pre_b = out_is_u8 ? (uint8_t)((uint8_t)q_s8 ^ 0x80u) : (uint8_t)q_s8;
                drow[c] = (op->lut256 != NULL) ? op->lut256[pre_b] : pre_b;
            }
        }
    }
    return LITEXNN_OK;
}

static int cf_exec_lut_act(const litexnn_cpu_op_desc_t *op)
{
    uint32_t b;
    uint32_t oh;
    uint32_t ow;
    uint32_t m_rows;
    uint32_t ch;
    uint32_t s_str;
    uint32_t d_str;
    uint32_t m;

    if (op->in1 == NULL || op->lut256 == NULL || op->out == NULL) {
        return LITEXNN_ERR_NULL_PTR;
    }

    b      = (op->batch > 0u) ? op->batch : 1u;
    oh     = (op->out_h > 0u) ? op->out_h : ((op->in_h > 0u) ? op->in_h : 1u);
    ow     = (op->out_w > 0u) ? op->out_w : ((op->in_w > 0u) ? op->in_w : 1u);
    m_rows = b * oh * ow;
    ch     = (op->out_c > 0u) ? op->out_c : op->in_c;
    if (ch == 0u) {
        return LITEXNN_ERR_BOUNDS;
    }

    s_str = (op->in1_row_stride == 0u) ? ch : op->in1_row_stride;
    d_str = (op->out_row_stride == 0u) ? ch : op->out_row_stride;
    if (s_str < ch || d_str < ch) {
        return LITEXNN_ERR_BOUNDS;
    }

    for (m = 0u; m < m_rows; ++m) {
        const uint8_t *srow = (const uint8_t *)op->in1 + ((size_t)m * s_str);
        uint8_t       *drow = (uint8_t *)op->out + ((size_t)m * d_str);
        uint32_t       c;
        for (c = 0u; c < ch; ++c) {
            drow[c] = op->lut256[srow[c]];
        }
    }
    return LITEXNN_OK;
}

static int cf_exec_bmm(const litexnn_cpu_op_desc_t *op)
{
    uint32_t batch;
    uint32_t oh;
    uint32_t ow;
    uint32_t m_per_batch;
    uint32_t k_cols;
    uint32_t n_cols;
    uint32_t b_cols;
    uint32_t b_rows;
    uint32_t s1_str;
    uint32_t s2_str;
    uint32_t d_str;
    uint32_t kv_repeat;
    bool     in1_is_u8;
    bool     in2_is_u8;
    int32_t  zp1_v;
    int32_t  zp2_v;
    bool     out_is_u8;
    int8_t   zp_s8;
    int16_t  cmin_s;
    int16_t  cmax_s;
    uint32_t b;

    if (op->in1 == NULL || op->in2 == NULL || op->out == NULL) {
        return LITEXNN_ERR_NULL_PTR;
    }
    if (!cf_is_valid_act_dtype(op->in1_dtype) || !cf_is_valid_act_dtype(op->in2_dtype) ||
        !cf_is_valid_act_dtype(op->out_dtype)) {
        return LITEXNN_ERR_UNSUPPORTED_DTYPE;
    }

    batch       = (op->batch > 0u) ? op->batch : 1u;
    oh          = (op->out_h > 0u) ? op->out_h : ((op->in_h > 0u) ? op->in_h : 1u);
    ow          = (op->out_w > 0u) ? op->out_w : ((op->in_w > 0u) ? op->in_w : 1u);
    m_per_batch = oh * ow;
    k_cols      = op->in_c;
    n_cols      = op->out_c;
    if (k_cols == 0u || n_cols == 0u) {
        return LITEXNN_ERR_BOUNDS;
    }

    b_cols = op->transpose_b ? k_cols : n_cols;
    b_rows = op->transpose_b ? n_cols : k_cols;
    s1_str = (op->in1_row_stride == 0u) ? k_cols : op->in1_row_stride;
    s2_str = (op->in2_row_stride == 0u) ? b_cols : op->in2_row_stride;
    d_str  = (op->out_row_stride == 0u) ? n_cols : op->out_row_stride;
    if (s1_str < k_cols || s2_str < b_cols || d_str < n_cols) {
        return LITEXNN_ERR_BOUNDS;
    }

    kv_repeat = (op->aux_param > 1u) ? op->aux_param : 1u;
    in1_is_u8 = (op->in1_dtype == LITEXNN_DTYPE_UINT8);
    in2_is_u8 = (op->in2_dtype == LITEXNN_DTYPE_UINT8);
    zp1_v     = in1_is_u8 ? (int32_t)(uint8_t)op->in1_zp : op->in1_zp;
    zp2_v     = in2_is_u8 ? (int32_t)(uint8_t)op->in2_zp : op->in2_zp;
    cf_setup_out_quant(op, &out_is_u8, &zp_s8, &cmin_s, &cmax_s);

    for (b = 0u; b < batch; ++b) {
        uint32_t       b_idx = op->broadcast_in2 ? 0u : (b / kv_repeat);
        const uint8_t *a_mat = (const uint8_t *)op->in1 + ((size_t)b * m_per_batch * s1_str);
        const uint8_t *b_mat = (const uint8_t *)op->in2 + ((size_t)b_idx * b_rows * s2_str);
        uint8_t       *c_mat = (uint8_t *)op->out + ((size_t)b * m_per_batch * d_str);
        uint32_t       m;

        for (m = 0u; m < m_per_batch; ++m) {
            const uint8_t *arow = a_mat + ((size_t)m * s1_str);
            uint8_t       *crow = c_mat + ((size_t)m * d_str);
            uint32_t       n;

            for (n = 0u; n < n_cols; ++n) {
                litexnn_channel_epilogue_t epi = cf_get_epi(op, n);
                int32_t dot = 0;
                uint32_t k;

                if (op->transpose_b) {
                    const uint8_t *brow = b_mat + ((size_t)n * s2_str);
                    for (k = 0u; k < k_cols; ++k) {
                        int32_t av = cf_decode_elem(arow[k], in1_is_u8) - zp1_v;
                        int32_t bv = cf_decode_elem(brow[k], in2_is_u8) - zp2_v;
                        dot += av * bv;
                    }
                } else {
                    for (k = 0u; k < k_cols; ++k) {
                        int32_t av = cf_decode_elem(arow[k], in1_is_u8) - zp1_v;
                        int32_t bv = cf_decode_elem(b_mat[(size_t)k * s2_str + n], in2_is_u8) - zp2_v;
                        dot += av * bv;
                    }
                }

                {
                    int8_t  q_s8  = cf_requantize_scalar(dot, epi.effective_bias, epi.mult, epi.rshift, zp_s8, cmin_s, cmax_s);
                    uint8_t pre_b = out_is_u8 ? (uint8_t)((uint8_t)q_s8 ^ 0x80u) : (uint8_t)q_s8;
                    crow[n] = (op->lut256 != NULL) ? op->lut256[pre_b] : pre_b;
                }
            }
        }
    }
    return LITEXNN_OK;
}

static int cf_exec_transpose2d(const litexnn_cpu_op_desc_t *op)
{
    uint32_t batch;
    uint32_t m_rows;
    uint32_t n_cols;
    uint32_t s_str;
    uint32_t d_str;
    uint32_t b;

    if (op->in1 == NULL || op->out == NULL) {
        return LITEXNN_ERR_NULL_PTR;
    }

    batch = (op->batch > 0u) ? op->batch : 1u;
    if (op->in_c > 0u && op->out_c > 0u && op->in_h <= 1u && op->in_w <= 1u) {
        m_rows = op->out_c;
        n_cols = op->in_c;
    } else if (op->in_h > 0u && op->in_c > 0u && op->out_c > 0u && op->in_w <= 1u) {
        m_rows = op->in_h;
        n_cols = op->in_c;
    } else {
        m_rows = (op->in_h > 0u) ? op->in_h : 1u;
        n_cols = (op->in_w > 0u) ? op->in_w : 1u;
    }
    if (m_rows == 0u || n_cols == 0u) {
        return LITEXNN_ERR_BOUNDS;
    }

    s_str = (op->in1_row_stride == 0u) ? n_cols : op->in1_row_stride;
    d_str = (op->out_row_stride == 0u) ? m_rows : op->out_row_stride;
    if (s_str < n_cols || d_str < m_rows) {
        return LITEXNN_ERR_BOUNDS;
    }

    for (b = 0u; b < batch; ++b) {
        const uint8_t *b_src = (const uint8_t *)op->in1 + ((size_t)b * m_rows * s_str);
        uint8_t       *b_dst = (uint8_t *)op->out + ((size_t)b * n_cols * d_str);
        uint32_t       n;

        for (n = 0u; n < n_cols; ++n) {
            uint8_t *drow = b_dst + ((size_t)n * d_str);
            uint32_t m;
            for (m = 0u; m < m_rows; ++m) {
                drow[m] = b_src[(size_t)m * s_str + n];
            }
        }
    }
    return LITEXNN_OK;
}

static int cf_exec_norm(const litexnn_cpu_op_desc_t *op, bool subtract_mean)
{
    uint32_t b;
    uint32_t oh;
    uint32_t ow;
    uint32_t m_rows;
    uint32_t ch;
    uint32_t s_str;
    uint32_t d_str;
    bool     in_is_u8;
    bool     out_is_u8;
    int32_t  in_zp_v;
    int32_t  out_zp_v;
    const uint8_t *epi_bytes;
    litexnn_channel_epilogue_t hdr_rec;
    litexnn_channel_epilogue_t bcast_aff;
    uint32_t raw_eps;
    uint32_t eff_eps;
    uint32_t m;

    if (op->in1 == NULL || op->out == NULL || op->epilogue == NULL) {
        return LITEXNN_ERR_NULL_PTR;
    }
    if (!cf_is_valid_act_dtype(op->in1_dtype) || !cf_is_valid_act_dtype(op->out_dtype)) {
        return LITEXNN_ERR_UNSUPPORTED_DTYPE;
    }

    b      = (op->batch > 0u) ? op->batch : 1u;
    oh     = (op->out_h > 0u) ? op->out_h : ((op->in_h > 0u) ? op->in_h : 1u);
    ow     = (op->out_w > 0u) ? op->out_w : ((op->in_w > 0u) ? op->in_w : 1u);
    m_rows = b * oh * ow;
    ch     = (op->in_c > 0u) ? op->in_c : op->out_c;
    if (ch == 0u || (op->out_c != 0u && op->out_c != ch)) {
        return LITEXNN_ERR_BOUNDS;
    }

    s_str = (op->in1_row_stride == 0u) ? ch : op->in1_row_stride;
    d_str = (op->out_row_stride == 0u) ? ch : op->out_row_stride;
    if (s_str < ch || d_str < ch) {
        return LITEXNN_ERR_BOUNDS;
    }

    in_is_u8  = (op->in1_dtype == LITEXNN_DTYPE_UINT8);
    out_is_u8 = (op->out_dtype == LITEXNN_DTYPE_UINT8);
    in_zp_v   = in_is_u8 ? (int32_t)(uint8_t)op->in1_zp : op->in1_zp;
    out_zp_v  = out_is_u8 ? (int32_t)(uint8_t)op->out_zp : op->out_zp;

    epi_bytes = (const uint8_t *)op->epilogue;
    hdr_rec   = cf_load_epilogue(epi_bytes);
    bcast_aff = cf_load_epilogue(epi_bytes + LITEXNN_CHANNEL_EPILOGUE_BYTES);
    raw_eps   = (uint32_t)hdr_rec.effective_bias;
    eff_eps   = (raw_eps == 0u) ? 1u : raw_eps;

    for (m = 0u; m < m_rows; ++m) {
        const uint8_t *srow = (const uint8_t *)op->in1 + ((size_t)m * s_str);
        uint8_t       *drow = (uint8_t *)op->out + ((size_t)m * d_str);
        int64_t        mean_q8 = 0;
        uint64_t       sum_sq  = 0u;
        uint64_t       var_q16;
        uint64_t       std_q16;
        uint64_t       inv_std_q20;
        uint32_t       c;

        if (subtract_mean) {
            int64_t sum_d = 0;
            int64_t num_m;
            int64_t half_c;
            for (c = 0u; c < ch; ++c) {
                sum_d += (int64_t)(cf_decode_elem(srow[c], in_is_u8) - in_zp_v);
            }
            num_m   = sum_d * 256LL;
            half_c  = (int64_t)(ch >> 1);
            mean_q8 = (num_m >= 0)
                ? ((num_m + half_c) / (int64_t)ch)
                : -(((-num_m) + half_c) / (int64_t)ch);
        }

        for (c = 0u; c < ch; ++c) {
            int64_t  d_c      = (int64_t)(cf_decode_elem(srow[c], in_is_u8) - in_zp_v);
            int64_t  diff_q8  = (d_c * 256LL) - mean_q8;
            uint64_t abs_diff = (diff_q8 < 0) ? (uint64_t)(-diff_q8) : (uint64_t)diff_q8;
            sum_sq += abs_diff * abs_diff;
        }

        var_q16 = ((sum_sq + (uint64_t)(ch >> 1)) / (uint64_t)ch) + (uint64_t)eff_eps;
        std_q16 = cf_isqrt_u64(var_q16 << 16);
        if (std_q16 == 0u) {
            std_q16 = 1u;
        }
        inv_std_q20 = (((uint64_t)1u << 36) + (std_q16 >> 1)) / std_q16;

        for (c = 0u; c < ch; ++c) {
            litexnn_channel_epilogue_t aff = op->per_channel
                ? cf_load_epilogue(epi_bytes + ((size_t)(c + 1u) * LITEXNN_CHANNEL_EPILOGUE_BYTES))
                : bcast_aff;
            int64_t gamma_q16 = (int64_t)aff.mult;
            int64_t beta_q16  = subtract_mean ? (int64_t)aff.effective_bias : 0;
            int64_t d_c       = (int64_t)(cf_decode_elem(srow[c], in_is_u8) - in_zp_v);
            int64_t diff_q8   = (d_c * 256LL) - mean_q8;
            int64_t prod_norm = diff_q8 * (int64_t)inv_std_q20;
            int64_t norm_q16  = (prod_norm + (1LL << 11)) >> 12;
            int64_t acc_q32   = (norm_q16 * gamma_q16) + (beta_q16 * 65536LL);
            int64_t q_sc      = ((acc_q32 + (1LL << 31)) >> 32) + (int64_t)out_zp_v;
            uint8_t pre_b;

            if (q_sc < (int64_t)op->clamp_min) {
                q_sc = (int64_t)op->clamp_min;
            }
            if (q_sc > (int64_t)op->clamp_max) {
                q_sc = (int64_t)op->clamp_max;
            }
            pre_b   = (uint8_t)(int32_t)q_sc;
            drow[c] = (op->lut256 != NULL) ? op->lut256[pre_b] : pre_b;
        }
    }
    return LITEXNN_OK;
}

static int cf_exec_softmax(const litexnn_cpu_op_desc_t *op)
{
    uint32_t batch;
    uint32_t oh;
    uint32_t ow;
    uint32_t s_q;
    uint32_t m_rows;
    uint32_t ch;
    uint32_t c_base;
    uint32_t s_str;
    uint32_t d_str;
    bool     in_is_u8;
    bool     out_is_u8;
    int32_t  out_zp_v;
    int32_t  mz_s32;
    uint8_t  masked_b;
    litexnn_channel_epilogue_t rec;
    uint64_t inv_out_q16;
    int64_t  exp_mult;
    uint8_t  exp_rshift;
    uint32_t m;

    if (op->in1 == NULL || op->out == NULL || op->epilogue == NULL) {
        return LITEXNN_ERR_NULL_PTR;
    }
    if (!cf_is_valid_act_dtype(op->in1_dtype) || !cf_is_valid_act_dtype(op->out_dtype)) {
        return LITEXNN_ERR_UNSUPPORTED_DTYPE;
    }

    batch  = (op->batch > 0u) ? op->batch : 1u;
    oh     = (op->out_h > 0u) ? op->out_h : ((op->in_h > 0u) ? op->in_h : 1u);
    ow     = (op->out_w > 0u) ? op->out_w : ((op->in_w > 0u) ? op->in_w : 1u);
    s_q    = oh * ow;
    m_rows = batch * s_q;
    ch     = (op->in_c > 0u) ? op->in_c : op->out_c;
    if (ch == 0u || (op->out_c != 0u && op->out_c != ch)) {
        return LITEXNN_ERR_BOUNDS;
    }

    c_base = (op->aux_param > 0u) ? op->aux_param : 1u;
    if (op->causal_mask && c_base > ch) {
        return LITEXNN_ERR_BOUNDS;
    }

    s_str = (op->in1_row_stride == 0u) ? ch : op->in1_row_stride;
    d_str = (op->out_row_stride == 0u) ? ch : op->out_row_stride;
    if (s_str < ch || d_str < ch) {
        return LITEXNN_ERR_BOUNDS;
    }

    in_is_u8  = (op->in1_dtype == LITEXNN_DTYPE_UINT8);
    out_is_u8 = (op->out_dtype == LITEXNN_DTYPE_UINT8);
    out_zp_v  = out_is_u8 ? (int32_t)(uint8_t)op->out_zp : op->out_zp;
    mz_s32    = (out_zp_v < op->clamp_min)
        ? op->clamp_min
        : ((out_zp_v > op->clamp_max) ? op->clamp_max : out_zp_v);
    masked_b  = (op->lut256 != NULL) ? op->lut256[(uint8_t)mz_s32] : (uint8_t)mz_s32;

    rec         = cf_load_epilogue(op->epilogue);
    inv_out_q16 = (uint64_t)(uint32_t)rec.effective_bias;
    exp_mult    = (rec.mult < 0 || rec.rshift > 62u) ? 0 : (int64_t)rec.mult;
    exp_rshift  = (rec.rshift > 62u) ? 0u : rec.rshift;

    for (m = 0u; m < m_rows; ++m) {
        const uint8_t *srow  = (const uint8_t *)op->in1 + ((size_t)m * s_str);
        uint8_t       *drow  = (uint8_t *)op->out + ((size_t)m * d_str);
        uint32_t       c_lim = op->causal_mask ? (c_base + (m % s_q)) : ch;
        int32_t        r_max;
        uint64_t       sum_w;
        uint64_t       den;
        uint32_t       c;

        if (c_lim > ch) {
            c_lim = ch;
        }

        r_max = cf_decode_elem(srow[0], in_is_u8);
        for (c = 1u; c < c_lim; ++c) {
            int32_t v = cf_decode_elem(srow[c], in_is_u8);
            if (v > r_max) {
                r_max = v;
            }
        }

        sum_w = 0u;
        for (c = 0u; c < c_lim; ++c) {
            int64_t diff = (int64_t)(r_max - cf_decode_elem(srow[c], in_is_u8));
            int64_t prod = diff * exp_mult;
            int64_t idx  = (exp_rshift > 0u)
                ? ((prod + ((int64_t)1 << (exp_rshift - 1u))) >> exp_rshift)
                : prod;
            sum_w += (uint64_t)cf_softmax_exp_q16(idx);
        }

        den = (sum_w > 0u) ? (sum_w << 16) : 1ULL;
        for (c = 0u; c < c_lim; ++c) {
            int64_t  diff = (int64_t)(r_max - cf_decode_elem(srow[c], in_is_u8));
            int64_t  prod = diff * exp_mult;
            int64_t  idx  = (exp_rshift > 0u)
                ? ((prod + ((int64_t)1 << (exp_rshift - 1u))) >> exp_rshift)
                : prod;
            uint64_t w_c  = (uint64_t)cf_softmax_exp_q16(idx);
            uint64_t num  = w_c * inv_out_q16;
            int64_t  q_sc = (int64_t)((num + (den >> 1)) / den) + (int64_t)out_zp_v;
            uint8_t  pre_b;

            if (q_sc < (int64_t)op->clamp_min) {
                q_sc = (int64_t)op->clamp_min;
            }
            if (q_sc > (int64_t)op->clamp_max) {
                q_sc = (int64_t)op->clamp_max;
            }
            pre_b   = (uint8_t)(int32_t)q_sc;
            drow[c] = (op->lut256 != NULL) ? op->lut256[pre_b] : pre_b;
        }
        if (c_lim < ch) {
            cf_memset(drow + c_lim, masked_b, (size_t)(ch - c_lim));
        }
    }
    return LITEXNN_OK;
}

static int cf_exec_gather(const litexnn_cpu_op_desc_t *op)
{
    uint32_t       b;
    uint32_t       oh;
    uint32_t       ow;
    uint32_t       out_rows;
    uint32_t       out_c;
    uint32_t       vocab_rows;
    uint32_t       t_str;
    uint32_t       d_str;
    const uint8_t *ip_b;
    uint32_t       r;

    if (op->in1 == NULL || op->in2 == NULL || op->out == NULL) {
        return LITEXNN_ERR_NULL_PTR;
    }

    b          = (op->batch > 0u) ? op->batch : 1u;
    oh         = (op->out_h > 0u) ? op->out_h : ((op->in_h > 0u) ? op->in_h : 1u);
    ow         = (op->out_w > 0u) ? op->out_w : ((op->in_w > 0u) ? op->in_w : 1u);
    out_rows   = b * oh * ow;
    out_c      = (op->out_c > 0u) ? op->out_c : op->in_c;
    vocab_rows = op->aux_param;
    if (out_c == 0u) {
        return LITEXNN_ERR_BOUNDS;
    }

    t_str = (op->in1_row_stride == 0u) ? out_c : op->in1_row_stride;
    d_str = (op->out_row_stride == 0u) ? out_c : op->out_row_stride;
    if (t_str < out_c || d_str < out_c) {
        return LITEXNN_ERR_BOUNDS;
    }

    ip_b = (const uint8_t *)op->in2;
    for (r = 0u; r < out_rows; ++r) {
        uint32_t       idx_u32 = cf_load_le32(ip_b + ((size_t)r * 4u));
        const uint8_t *srow;
        uint8_t       *drow;

        if ((idx_u32 >> 31) != 0u || (vocab_rows != 0u && idx_u32 >= vocab_rows)) {
            return LITEXNN_ERR_HAL_DMA;
        }
        srow = (const uint8_t *)op->in1 + ((size_t)idx_u32 * t_str);
        drow = (uint8_t *)op->out + ((size_t)r * d_str);
        cf_memcpy(drow, srow, (size_t)out_c);
    }
    return LITEXNN_OK;
}

static int cf_exec_concat(const litexnn_cpu_op_desc_t *op)
{
    uint32_t batch;
    uint32_t in_h;
    uint32_t in_w;
    uint32_t in_c;
    uint32_t out_h;
    uint32_t out_w;
    uint32_t out_c;
    uint32_t s_str;
    uint32_t d_str;
    uint32_t offset;
    uint32_t b;

    if (op->in1 == NULL || op->out == NULL) {
        return LITEXNN_ERR_NULL_PTR;
    }

    batch  = (op->batch > 0u) ? op->batch : 1u;
    in_h   = (op->in_h > 0u) ? op->in_h : 1u;
    in_w   = (op->in_w > 0u) ? op->in_w : 1u;
    in_c   = op->in_c;
    out_h  = (op->out_h > 0u) ? op->out_h : in_h;
    out_w  = (op->out_w > 0u) ? op->out_w : in_w;
    out_c  = (op->out_c > 0u) ? op->out_c : in_c;
    offset = op->aux_param;
    if (in_c == 0u || out_c == 0u) {
        return LITEXNN_ERR_BOUNDS;
    }

    s_str = (op->in1_row_stride == 0u) ? in_c : op->in1_row_stride;
    d_str = (op->out_row_stride == 0u) ? out_c : op->out_row_stride;
    if (s_str < in_c || d_str < out_c) {
        return LITEXNN_ERR_BOUNDS;
    }

    for (b = 0u; b < batch; ++b) {
        const uint8_t *src_b = (const uint8_t *)op->in1 + ((size_t)b * in_h * in_w * s_str);
        uint8_t       *dst_b = (uint8_t *)op->out + ((size_t)b * out_h * out_w * d_str);

        if (in_h != out_h) {
            uint32_t m_rows  = in_h * in_w;
            uint32_t row_off = offset * out_w;
            uint32_t m;
            if (in_w != out_w || in_c != out_c || (offset + in_h) > out_h) {
                return LITEXNN_ERR_BOUNDS;
            }
            for (m = 0u; m < m_rows; ++m) {
                const uint8_t *srow = src_b + ((size_t)m * s_str);
                uint8_t       *drow = dst_b + ((size_t)(row_off + m) * d_str);
                if (op->lut256 != NULL) {
                    uint32_t c;
                    for (c = 0u; c < in_c; ++c) {
                        drow[c] = op->lut256[srow[c]];
                    }
                } else {
                    cf_memcpy(drow, srow, (size_t)in_c);
                }
            }
        } else if (in_w != out_w) {
            uint32_t h;
            if (in_c != out_c || (offset + in_w) > out_w) {
                return LITEXNN_ERR_BOUNDS;
            }
            for (h = 0u; h < in_h; ++h) {
                uint32_t w;
                for (w = 0u; w < in_w; ++w) {
                    const uint8_t *srow = src_b + ((((size_t)h * in_w) + w) * s_str);
                    uint8_t       *drow = dst_b + ((((size_t)h * out_w) + offset + w) * d_str);
                    if (op->lut256 != NULL) {
                        uint32_t c;
                        for (c = 0u; c < in_c; ++c) {
                            drow[c] = op->lut256[srow[c]];
                        }
                    } else {
                        cf_memcpy(drow, srow, (size_t)in_c);
                    }
                }
            }
        } else {
            uint32_t m_rows = out_h * out_w;
            uint32_t m;
            if ((offset + in_c) > out_c) {
                return LITEXNN_ERR_BOUNDS;
            }
            for (m = 0u; m < m_rows; ++m) {
                const uint8_t *srow = src_b + ((size_t)m * s_str);
                uint8_t       *drow = dst_b + ((size_t)m * d_str) + offset;
                if (op->lut256 != NULL) {
                    uint32_t c;
                    for (c = 0u; c < in_c; ++c) {
                        drow[c] = op->lut256[srow[c]];
                    }
                } else {
                    cf_memcpy(drow, srow, (size_t)in_c);
                }
            }
        }
    }
    return LITEXNN_OK;
}

static int cf_exec_slice(const litexnn_cpu_op_desc_t *op)
{
    uint32_t batch;
    uint32_t in_h;
    uint32_t in_w;
    uint32_t in_c;
    uint32_t out_h;
    uint32_t out_w;
    uint32_t out_c;
    uint32_t s_str;
    uint32_t d_str;
    uint32_t start_h;
    uint32_t start_w;
    uint32_t start_c;
    uint32_t step_h;
    uint32_t step_w;
    uint32_t step_c;
    uint32_t b;

    if (op->in1 == NULL || op->out == NULL) {
        return LITEXNN_ERR_NULL_PTR;
    }

    batch = (op->batch > 0u) ? op->batch : 1u;
    in_h  = (op->in_h > 0u) ? op->in_h : 1u;
    in_w  = (op->in_w > 0u) ? op->in_w : 1u;
    in_c  = op->in_c;
    out_h = (op->out_h > 0u) ? op->out_h : 1u;
    out_w = (op->out_w > 0u) ? op->out_w : 1u;
    out_c = op->out_c;
    if (in_c == 0u || out_c == 0u) {
        return LITEXNN_ERR_BOUNDS;
    }

    s_str = (op->in1_row_stride == 0u) ? in_c : op->in1_row_stride;
    d_str = (op->out_row_stride == 0u) ? out_c : op->out_row_stride;
    if (s_str < in_c || d_str < out_c) {
        return LITEXNN_ERR_BOUNDS;
    }

    start_h = (uint32_t)op->pad_top;
    start_w = (uint32_t)op->pad_left;
    start_c = op->aux_param;
    step_h  = (op->stride_h > 0u) ? (uint32_t)op->stride_h : 1u;
    step_w  = (op->stride_w > 0u) ? (uint32_t)op->stride_w : 1u;
    step_c  = (op->dilation_h > 0u) ? (uint32_t)op->dilation_h : 1u;

    for (b = 0u; b < batch; ++b) {
        const uint8_t *src_b = (const uint8_t *)op->in1 + ((size_t)b * in_h * in_w * s_str);
        uint8_t       *dst_b = (uint8_t *)op->out + ((size_t)b * out_h * out_w * d_str);
        uint32_t       oh_i;

        for (oh_i = 0u; oh_i < out_h; ++oh_i) {
            uint32_t ih = start_h + oh_i * step_h;
            uint32_t ow_i;
            if (ih >= in_h) {
                return LITEXNN_ERR_BOUNDS;
            }
            for (ow_i = 0u; ow_i < out_w; ++ow_i) {
                uint32_t iw = start_w + ow_i * step_w;
                const uint8_t *spix;
                uint8_t       *dpix;
                if (iw >= in_w) {
                    return LITEXNN_ERR_BOUNDS;
                }
                spix = src_b + ((((size_t)ih * in_w) + iw) * s_str);
                dpix = dst_b + ((((size_t)oh_i * out_w) + ow_i) * d_str);
                if (step_c == 1u) {
                    if ((start_c + out_c) > in_c) {
                        return LITEXNN_ERR_BOUNDS;
                    }
                    cf_memcpy(dpix, spix + start_c, (size_t)out_c);
                } else {
                    uint32_t oc;
                    for (oc = 0u; oc < out_c; ++oc) {
                        uint32_t ic = start_c + oc * step_c;
                        if (ic >= in_c) {
                            return LITEXNN_ERR_BOUNDS;
                        }
                        dpix[oc] = spix[ic];
                    }
                }
            }
        }
    }
    return LITEXNN_OK;
}

static int cf_exec_pad(const litexnn_cpu_op_desc_t *op)
{
    uint32_t batch;
    uint32_t in_h;
    uint32_t in_w;
    uint32_t in_c;
    uint32_t out_h;
    uint32_t out_w;
    uint32_t out_c;
    uint32_t s_str;
    uint32_t d_str;
    uint32_t pad_t;
    uint32_t pad_l;
    uint32_t pad_c0;
    uint8_t  pad_b8;
    uint32_t b;

    if (op->in1 == NULL || op->out == NULL) {
        return LITEXNN_ERR_NULL_PTR;
    }

    batch  = (op->batch > 0u) ? op->batch : 1u;
    in_h   = (op->in_h > 0u) ? op->in_h : 1u;
    in_w   = (op->in_w > 0u) ? op->in_w : 1u;
    in_c   = op->in_c;
    out_h  = (op->out_h > 0u) ? op->out_h : 1u;
    out_w  = (op->out_w > 0u) ? op->out_w : 1u;
    out_c  = op->out_c;
    pad_t  = (uint32_t)op->pad_top;
    pad_l  = (uint32_t)op->pad_left;
    pad_c0 = op->aux_param;
    pad_b8 = (uint8_t)op->in1_zp;
    if (in_c == 0u || out_c == 0u ||
        (pad_c0 + in_c) > out_c || (pad_t + in_h) > out_h || (pad_l + in_w) > out_w) {
        return LITEXNN_ERR_BOUNDS;
    }

    s_str = (op->in1_row_stride == 0u) ? in_c : op->in1_row_stride;
    d_str = (op->out_row_stride == 0u) ? out_c : op->out_row_stride;
    if (s_str < in_c || d_str < out_c) {
        return LITEXNN_ERR_BOUNDS;
    }

    for (b = 0u; b < batch; ++b) {
        const uint8_t *src_b          = (const uint8_t *)op->in1 + ((size_t)b * in_h * in_w * s_str);
        uint8_t       *dst_b          = (uint8_t *)op->out + ((size_t)b * out_h * out_w * d_str);
        uint32_t       total_out_rows = out_h * out_w;
        uint32_t       m;
        uint32_t       ih;

        for (m = 0u; m < total_out_rows; ++m) {
            cf_memset(dst_b + ((size_t)m * d_str), pad_b8, (size_t)out_c);
        }
        for (ih = 0u; ih < in_h; ++ih) {
            uint32_t oh_i = ih + pad_t;
            uint32_t iw;
            for (iw = 0u; iw < in_w; ++iw) {
                uint32_t       ow_i = iw + pad_l;
                const uint8_t *spix = src_b + ((((size_t)ih * in_w) + iw) * s_str);
                uint8_t       *dpix = dst_b + ((((size_t)oh_i * out_w) + ow_i) * d_str) + pad_c0;
                cf_memcpy(dpix, spix, (size_t)in_c);
            }
        }
    }
    return LITEXNN_OK;
}

static int cf_exec_resize_nearest(const litexnn_cpu_op_desc_t *op)
{
    uint32_t batch;
    uint32_t in_h;
    uint32_t in_w;
    uint32_t in_c;
    uint32_t out_h;
    uint32_t out_w;
    uint32_t out_c;
    uint32_t sh;
    uint32_t sw;
    uint32_t s_str;
    uint32_t d_str;
    uint32_t b;

    if (op->in1 == NULL || op->out == NULL) {
        return LITEXNN_ERR_NULL_PTR;
    }

    batch = (op->batch > 0u) ? op->batch : 1u;
    in_h  = op->in_h;
    in_w  = op->in_w;
    in_c  = op->in_c;
    out_h = op->out_h;
    out_w = op->out_w;
    out_c = (op->out_c > 0u) ? op->out_c : in_c;
    if (in_h == 0u || in_w == 0u || in_c == 0u || in_c != out_c || out_h == 0u || out_w == 0u) {
        return LITEXNN_ERR_BOUNDS;
    }

    sh = (op->stride_h > 0u) ? (uint32_t)op->stride_h : (out_h / in_h);
    sw = (op->stride_w > 0u) ? (uint32_t)op->stride_w : (out_w / in_w);
    if (sh == 0u || sw == 0u || (in_h * sh) != out_h || (in_w * sw) != out_w) {
        return LITEXNN_ERR_BOUNDS;
    }

    s_str = (op->in1_row_stride == 0u) ? in_c : op->in1_row_stride;
    d_str = (op->out_row_stride == 0u) ? out_c : op->out_row_stride;
    if (s_str < in_c || d_str < out_c) {
        return LITEXNN_ERR_BOUNDS;
    }

    for (b = 0u; b < batch; ++b) {
        const uint8_t *src_b = (const uint8_t *)op->in1 + ((size_t)b * in_h * in_w * s_str);
        uint8_t       *dst_b = (uint8_t *)op->out + ((size_t)b * out_h * out_w * d_str);
        uint32_t       ih;

        for (ih = 0u; ih < in_h; ++ih) {
            uint32_t rh;
            for (rh = 0u; rh < sh; ++rh) {
                uint32_t oh_i = ih * sh + rh;
                uint32_t iw;
                for (iw = 0u; iw < in_w; ++iw) {
                    const uint8_t *spix = src_b + ((((size_t)ih * in_w) + iw) * s_str);
                    uint32_t       rw;
                    for (rw = 0u; rw < sw; ++rw) {
                        uint32_t ow_i = iw * sw + rw;
                        uint8_t *dpix = dst_b + ((((size_t)oh_i * out_w) + ow_i) * d_str);
                        cf_memcpy(dpix, spix, (size_t)out_c);
                    }
                }
            }
        }
    }
    return LITEXNN_OK;
}

/* Public Operator Fallback Dispatcher ---------------------------------------------------------- */

int litexnn_cpu_exec_op(const litexnn_cpu_op_desc_t *op)
{
    if (op == NULL) {
        return LITEXNN_ERR_NULL_PTR;
    }

    switch (op->op_type) {
    case LITEXNN_OP_NOP:
        return LITEXNN_OK;
    case LITEXNN_OP_GEMM:
        return cf_exec_gemm(op);
    case LITEXNN_OP_CONV2D:
        return cf_exec_conv2d(op);
    case LITEXNN_OP_DEPTHWISE_CONV2D:
        return cf_exec_dwconv2d(op);
    case LITEXNN_OP_MAXPOOL2D:
        return cf_exec_maxpool2d(op);
    case LITEXNN_OP_AVGPOOL2D:
        return cf_exec_avgpool2d(op, false);
    case LITEXNN_OP_GLOBAL_AVGPOOL2D:
        return cf_exec_avgpool2d(op, true);
    case LITEXNN_OP_ELEMWISE_ADD:
        return cf_exec_elemwise(op, false);
    case LITEXNN_OP_ELEMWISE_MUL:
        return cf_exec_elemwise(op, true);
    case LITEXNN_OP_LUT_ACT:
        return cf_exec_lut_act(op);
    case LITEXNN_OP_BATCHED_MATMUL:
        return cf_exec_bmm(op);
    case LITEXNN_OP_TRANSPOSE_2D:
        return cf_exec_transpose2d(op);
    case LITEXNN_OP_LAYERNORM:
        return cf_exec_norm(op, true);
    case LITEXNN_OP_RMSNORM:
        return cf_exec_norm(op, false);
    case LITEXNN_OP_SOFTMAX:
        return cf_exec_softmax(op);
    case LITEXNN_OP_GATHER:
        return cf_exec_gather(op);
    case LITEXNN_OP_CONCAT:
        return cf_exec_concat(op);
    case LITEXNN_OP_SLICE:
        return cf_exec_slice(op);
    case LITEXNN_OP_PAD:
        return cf_exec_pad(op);
    case LITEXNN_OP_RESIZE_NEAREST:
        return cf_exec_resize_nearest(op);
    default:
        return LITEXNN_ERR_UNSUPPORTED_OP;
    }
}
