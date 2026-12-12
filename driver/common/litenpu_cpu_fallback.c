/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Strictly Freestanding C99 bit-exact CPU quantization, dequantization, and
 * operator fallback implementations (`litenpu_cpu_fallback.c`).
 *
 * Zero OS/POSIX/libc/<math.h>/<string.h> dependencies and zero `malloc`/`free`.
 */

#include "litenpu_types.h"

#include "litenpu_cmd_builder.h"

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

static void cf_store_le32(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

/* Freestanding binary long division (avoids `__udivdi3`/`__umoddi3`/`__divdi3` on RV32IM) */
static inline uint64_t cf_udiv64(uint64_t num, uint64_t den, uint64_t *rem_out)
{
    uint64_t q = 0u;
    uint64_t r = 0u;
    int      i;

    if (den == 0u) {
        if (rem_out != NULL) {
            *rem_out = 0u;
        }
        return 0u;
    }
    for (i = 63; i >= 0; --i) {
        r = (r << 1) | ((num >> (uint32_t)i) & 1ULL);
        if (r >= den) {
            r -= den;
            q |= (1ULL << (uint32_t)i);
        }
    }
    if (rem_out != NULL) {
        *rem_out = r;
    }
    return q;
}

static inline int64_t cf_sdiv64(int64_t num, int64_t den)
{
    bool     neg_n;
    bool     neg_d;
    uint64_t un;
    uint64_t ud;
    uint64_t uq;

    if (den == 0) {
        return 0;
    }
    neg_n = (num < 0);
    neg_d = (den < 0);
    un = neg_n ? ((uint64_t)(-(num + 1)) + 1ULL) : (uint64_t)num;
    ud = neg_d ? ((uint64_t)(-(den + 1)) + 1ULL) : (uint64_t)den;
    uq = cf_udiv64(un, ud, NULL);
    return (neg_n != neg_d) ? -(int64_t)uq : (int64_t)uq;
}

static litenpu_channel_epilogue_t cf_load_epilogue(const void *ptr)
{
    litenpu_channel_epilogue_t rec;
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
    const litenpu_core_caps_t *caps,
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

static litenpu_dtype_t cf_effective_pre_dt(const litenpu_cpu_op_desc_t *op)
{
    return (op->pre_lut_dtype != (litenpu_dtype_t)0) ? op->pre_lut_dtype : op->out_dtype;
}

static void cf_setup_out_quant(
    const litenpu_cpu_op_desc_t *op,
    bool                        *out_is_u8,
    int8_t                      *zp_s8,
    int16_t                     *cmin_s,
    int16_t                     *cmax_s)
{
    bool    u8     = (cf_effective_pre_dt(op) == LITENPU_DTYPE_UINT8);
    int32_t cmin_v = op->clamp_min;
    int32_t cmax_v = op->clamp_max;

    *out_is_u8 = u8;
    if (u8) {
        if (cmin_v < 0) {
            cmin_v = 0;
        }
        if (cmin_v > 255) {
            cmin_v = 255;
        }
        if (cmax_v < 0) {
            cmax_v = 0;
        }
        if (cmax_v > 255) {
            cmax_v = 255;
        }
        *zp_s8  = (int8_t)((uint8_t)op->out_zp ^ 0x80u);
        *cmin_s = (int16_t)(cmin_v - 128);
        *cmax_s = (int16_t)(cmax_v - 128);
    } else {
        if (cmin_v < -128) {
            cmin_v = -128;
        }
        if (cmin_v > 127) {
            cmin_v = 127;
        }
        if (cmax_v < -128) {
            cmax_v = -128;
        }
        if (cmax_v > 127) {
            cmax_v = 127;
        }
        *zp_s8  = (int8_t)op->out_zp;
        *cmin_s = (int16_t)cmin_v;
        *cmax_s = (int16_t)cmax_v;
    }
}

static uint8_t cf_strided_out_tail_byte(const litenpu_cpu_op_desc_t *op)
{
    uint8_t z = (uint8_t)op->out_zp;
    return (op->lut256 != NULL) ? op->lut256[z] : z;
}

static void cf_fill_strided_out_tail(
    const litenpu_cpu_op_desc_t *op,
    uint8_t                     *row_ptr,
    uint32_t                     valid_cols,
    uint32_t                     d_str)
{
    if (op->strided_out_pad_zp && d_str > valid_cols) {
        cf_memset(row_ptr + valid_cols, cf_strided_out_tail_byte(op), (size_t)(d_str - valid_cols));
    }
}

static uint32_t cf_align_up_u32(uint32_t v, uint32_t align)
{
    return (align > 1u) ? (((v + align - 1u) / align) * align) : v;
}

static uint8_t cf_read_tile_blocked_elem(
    const uint8_t *base,
    uint32_t       m_idx,
    uint32_t       k_idx,
    uint32_t       k_tiles,
    uint32_t       tm,
    uint32_t       tk)
{
    uint32_t mt = m_idx / tm;
    uint32_t ml = m_idx % tm;
    uint32_t kt = k_idx / tk;
    uint32_t kl = k_idx % tk;
    size_t   off = (((size_t)mt * k_tiles + kt) * ((size_t)tm * tk)) + ((size_t)ml * tk) + kl;
    return base[off];
}

static void cf_write_tile_blocked_elem(
    uint8_t *base,
    uint32_t m_idx,
    uint32_t n_idx,
    uint32_t n_tiles,
    uint32_t tm,
    uint32_t tn,
    uint8_t  val)
{
    uint32_t mt = m_idx / tm;
    uint32_t ml = m_idx % tm;
    uint32_t nt = n_idx / tn;
    uint32_t nl = n_idx % tn;
    size_t   off = (((size_t)mt * n_tiles + nt) * ((size_t)tm * tn)) + ((size_t)ml * tn) + nl;
    base[off] = val;
}

static litenpu_channel_epilogue_t cf_get_epi(const litenpu_cpu_op_desc_t *op, uint32_t idx)
{
    litenpu_channel_epilogue_t def_epi = { 0, 1, 0u, 0, { 0u, 0u } };
    const uint8_t             *eb;

    if (op->epilogue == NULL) {
        return def_epi;
    }
    eb = (const uint8_t *)op->epilogue;
    return cf_load_epilogue(eb + ((size_t)(op->per_channel ? idx : 0u) * LITENPU_CHANNEL_EPILOGUE_BYTES));
}

static bool cf_is_w4_dtype(litenpu_dtype_t dt)
{
    return (dt == LITENPU_DTYPE_INT4 || dt == LITENPU_DTYPE_UINT4);
}

static bool cf_is_valid_act_dtype(litenpu_dtype_t dt)
{
    return (dt == LITENPU_DTYPE_INT8 || dt == LITENPU_DTYPE_UINT8);
}

static bool cf_is_valid_w_dtype(litenpu_dtype_t dt)
{
    return (dt == LITENPU_DTYPE_INT8 || dt == LITENPU_DTYPE_UINT8 ||
            dt == LITENPU_DTYPE_INT4 || dt == LITENPU_DTYPE_UINT4);
}

/* Public Quantization & Dequantization APIs ---------------------------------------------------- */

int litenpu_cpu_quantize_f32(
    const float    *src_f32,
    void           *dst_q,
    size_t          num_elems,
    float           scale,
    int32_t         zero_point,
    litenpu_dtype_t dst_dtype)
{
    size_t i;

    if (src_f32 == NULL || dst_q == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (!cf_f32_is_valid_pos_scale(scale)) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (!cf_is_valid_act_dtype(dst_dtype)) {
        return LITENPU_ERR_UNSUPPORTED_DTYPE;
    }

    if (dst_dtype == LITENPU_DTYPE_UINT8) {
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
    return LITENPU_OK;
}

int litenpu_cpu_dequantize_f32(
    const void     *src_q,
    float          *dst_f32,
    size_t          num_elems,
    float           scale,
    int32_t         zero_point,
    litenpu_dtype_t src_dtype)
{
    size_t i;

    if (src_q == NULL || dst_f32 == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (!cf_f32_is_valid_pos_scale(scale)) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (!cf_is_valid_act_dtype(src_dtype)) {
        return LITENPU_ERR_UNSUPPORTED_DTYPE;
    }

    if (src_dtype == LITENPU_DTYPE_UINT8) {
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
    return LITENPU_OK;
}

/* Individual Operator Fallbacks ---------------------------------------------------------------- */

static int cf_exec_gemm(const litenpu_cpu_op_desc_t *op)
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
        return LITENPU_ERR_NULL_PTR;
    }
    if (!cf_is_valid_act_dtype(op->in1_dtype) || !cf_is_valid_act_dtype(op->out_dtype) ||
        !cf_is_valid_w_dtype(op->w_dtype)) {
        return LITENPU_ERR_UNSUPPORTED_DTYPE;
    }

    b      = (op->batch > 0u) ? op->batch : 1u;
    oh     = (op->out_h > 0u) ? op->out_h : ((op->in_h > 0u) ? op->in_h : 1u);
    ow     = (op->out_w > 0u) ? op->out_w : ((op->in_w > 0u) ? op->in_w : 1u);
    m_rows = b * oh * ow;
    k_cols = op->in_c;
    n_cols = op->out_c;
    if (k_cols == 0u || n_cols == 0u) {
        return LITENPU_ERR_BOUNDS;
    }

    s_str = (op->in1_row_stride == 0u) ? k_cols : op->in1_row_stride;
    d_str = (op->out_row_stride == 0u) ? n_cols : op->out_row_stride;
    if (!op->tile_blocked_in && s_str < k_cols) {
        return LITENPU_ERR_BOUNDS;
    }
    if (!op->tile_blocked_out && d_str < n_cols) {
        return LITENPU_ERR_BOUNDS;
    }

    cf_resolve_caps(op->caps, &tm, &tn, &tk, &simd_k, &lanes_n, &dma_bytes);
    if ((tk % simd_k) != 0u || (tn % lanes_n) != 0u) {
        return LITENPU_ERR_INVALID_ARG;
    }

    in_is_u8  = (op->in1_dtype == LITENPU_DTYPE_UINT8);
    w_is_u8   = (op->w_dtype == LITENPU_DTYPE_UINT8);
    w_is_4b   = cf_is_w4_dtype(op->w_dtype);
    w_is_u4   = (op->w_dtype == LITENPU_DTYPE_UINT4);
    grp_quant = (op->group_size > 0u);
    if (grp_quant) {
        if (!op->weights_packed || !w_is_4b ||
            (op->group_size != 16u && op->group_size != 32u &&
             op->group_size != 64u && op->group_size != 128u) ||
            (op->group_size < tk) || ((op->group_size % tk) != 0u)) {
            return LITENPU_ERR_INVALID_ARG;
        }
    }

    k_padded = (op->k_padded_override > 0u) ? op->k_padded_override : (((k_cols + tk - 1u) / tk) * tk);
    double_k = cf_w4_is_double_k(tk, simd_k, lanes_n, dma_bytes);
    nt_bytes = op->weights_packed
        ? cf_gemm_ntile_bytes(tn, tk, dma_bytes, k_padded, w_is_4b, grp_quant, op->group_size)
        : 0u;
    cf_setup_out_quant(op, &out_is_u8, &zp_s8, &cmin_s, &cmax_s);

    {
        uint32_t k_tiles_in = k_padded / tk;
        uint32_t n_padded   = cf_align_up_u32(n_cols, tn);
        uint32_t n_tiles_o  = n_padded / tn;
        uint8_t  tail_b     = cf_strided_out_tail_byte(op);

        for (m = 0u; m < m_rows; ++m) {
            const uint8_t *srow = op->tile_blocked_in
                ? (const uint8_t *)op->in1
                : ((const uint8_t *)op->in1 + ((size_t)m * s_str));
            uint8_t       *drow = op->tile_blocked_out
                ? (uint8_t *)op->out
                : ((uint8_t *)op->out + ((size_t)m * d_str));
            uint32_t       oc;

            for (oc = 0u; oc < n_cols; ++oc) {
                litenpu_channel_epilogue_t epi = cf_get_epi(op, oc);
                int32_t wzp_ch = (op->asym_w_zp && !grp_quant) ? (int32_t)epi.w_zp : 0;
                int32_t acc    = 0;

                if (op->weights_packed) {
                    uint32_t       nt   = oc / tn;
                    uint32_t       nl   = oc % tn;
                    const uint8_t *w_nt = (const uint8_t *)op->weights + ((size_t)nt * nt_bytes);

                    if (!grp_quant) {
                        uint32_t k;
                        for (k = 0u; k < k_cols; ++k) {
                            uint8_t  rx = op->tile_blocked_in
                                ? cf_read_tile_blocked_elem(srow, m, k, k_tiles_in, tm, tk)
                                : srow[k];
                            int32_t  xs = (int32_t)(int8_t)(in_is_u8 ? (uint8_t)(rx ^ 0x80u) : rx);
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
                                uint8_t rx = op->tile_blocked_in
                                    ? cf_read_tile_blocked_elem(srow, m, k, k_tiles_in, tm, tk)
                                    : srow[k];
                                int32_t xs = (int32_t)(int8_t)(in_is_u8 ? (uint8_t)(rx ^ 0x80u) : rx);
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
                        uint8_t rx = op->tile_blocked_in
                            ? cf_read_tile_blocked_elem(srow, m, k, k_tiles_in, tm, tk)
                            : srow[k];
                        int32_t xs = (int32_t)(int8_t)(in_is_u8 ? (uint8_t)(rx ^ 0x80u) : rx);
                        int32_t wd = cf_read_raw_w_diff(w_row, k, w_is_4b, w_is_u4, w_is_u8, wzp_ch);
                        acc = (int32_t)((uint32_t)acc + (uint32_t)(xs * wd));
                    }
                }

                {
                    int8_t  q_s8  = cf_requantize_scalar(acc, epi.effective_bias, epi.mult, epi.rshift, zp_s8, cmin_s, cmax_s);
                    uint8_t pre_b = out_is_u8 ? (uint8_t)((uint8_t)q_s8 ^ 0x80u) : (uint8_t)q_s8;
                    uint8_t out_b = (op->lut256 != NULL) ? op->lut256[pre_b] : pre_b;
                    if (op->tile_blocked_out) {
                        cf_write_tile_blocked_elem(drow, m, oc, n_tiles_o, tm, tn, out_b);
                    } else {
                        drow[oc] = out_b;
                    }
                }
            }
            if (op->tile_blocked_out) {
                for (oc = n_cols; oc < n_padded; ++oc) {
                    cf_write_tile_blocked_elem(drow, m, oc, n_tiles_o, tm, tn, tail_b);
                }
            } else {
                cf_fill_strided_out_tail(op, drow, n_cols, d_str);
            }
        }
    }
    return LITENPU_OK;
}

static int cf_exec_conv2d(const litenpu_cpu_op_desc_t *op)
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
        return LITENPU_ERR_NULL_PTR;
    }
    if (!cf_is_valid_act_dtype(op->in1_dtype) || !cf_is_valid_act_dtype(op->out_dtype) ||
        !cf_is_valid_w_dtype(op->w_dtype)) {
        return LITENPU_ERR_UNSUPPORTED_DTYPE;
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
        return LITENPU_ERR_BOUNDS;
    }

    s_str = (op->in1_row_stride == 0u) ? in_c : op->in1_row_stride;
    d_str = (op->out_row_stride == 0u) ? out_c : op->out_row_stride;
    if (!op->tile_blocked_in && s_str < in_c) {
        return LITENPU_ERR_BOUNDS;
    }
    if (!op->tile_blocked_out && d_str < out_c) {
        return LITENPU_ERR_BOUNDS;
    }

    cf_resolve_caps(op->caps, &tm, &tn, &tk, &simd_k, &lanes_n, &dma_bytes);
    if ((tk % simd_k) != 0u || (tn % lanes_n) != 0u) {
        return LITENPU_ERR_INVALID_ARG;
    }

    {
        uint32_t groups = (op->groups > 0u) ? op->groups : 1u;
        uint32_t c_in_g;
        uint32_t c_out_g;
        uint32_t n_pad_g;
        uint32_t n_tiles_g;
        uint32_t n_tiles_tot;
        uint32_t c_k_step;
        uint32_t k_total_raw;
        uint32_t k_tiles_in;
        uint8_t  tail_b;

        if ((in_c % groups) != 0u || (out_c % groups) != 0u) {
            return LITENPU_ERR_BOUNDS;
        }
        c_in_g      = in_c / groups;
        c_out_g     = out_c / groups;
        n_pad_g     = cf_align_up_u32(c_out_g, tn);
        n_tiles_g   = n_pad_g / tn;
        n_tiles_tot = groups * n_tiles_g;
        c_k_step    = (op->weights_packed && op->spatial_im2col_packed) ? cf_align_up_u32(c_in_g, tk) : c_in_g;

        in_is_u8  = (op->in1_dtype == LITENPU_DTYPE_UINT8);
        w_is_u8   = (op->w_dtype == LITENPU_DTYPE_UINT8);
        w_is_4b   = cf_is_w4_dtype(op->w_dtype);
        w_is_u4   = (op->w_dtype == LITENPU_DTYPE_UINT4);
        grp_quant = (op->group_size > 0u);
        if (grp_quant) {
            if (!op->weights_packed || !w_is_4b ||
                (op->group_size != 16u && op->group_size != 32u &&
                 op->group_size != 64u && op->group_size != 128u) ||
                (op->group_size < tk) || ((op->group_size % tk) != 0u)) {
                return LITENPU_ERR_INVALID_ARG;
            }
        }

        k_total     = kh * kw * c_k_step;
        k_total_raw = kh * kw * c_in_g;
        k_padded    = (op->k_padded_override > 0u) ? op->k_padded_override : (((k_total + tk - 1u) / tk) * tk);
        k_tiles_in  = cf_align_up_u32(in_c, tk) / tk;
        double_k    = cf_w4_is_double_k(tk, simd_k, lanes_n, dma_bytes);
        nt_bytes    = op->weights_packed
            ? cf_gemm_ntile_bytes(tn, tk, dma_bytes, k_padded, w_is_4b, grp_quant, op->group_size)
            : 0u;
        in_zp_b     = (uint8_t)op->in1_zp;
        cf_setup_out_quant(op, &out_is_u8, &zp_s8, &cmin_s, &cmax_s);
        tail_b      = cf_strided_out_tail_byte(op);

        for (b = 0u; b < batch; ++b) {
            const uint8_t *src_b = (const uint8_t *)op->in1 + ((size_t)b * in_h * in_w * s_str);
            uint8_t       *dst_b = (uint8_t *)op->out + ((size_t)b * out_h * out_w * d_str);
            uint32_t       oh_i;

            for (oh_i = 0u; oh_i < out_h; ++oh_i) {
                uint32_t ow_i;
                for (ow_i = 0u; ow_i < out_w; ++ow_i) {
                    uint32_t m_pix = (oh_i * out_w) + ow_i;
                    uint8_t *dpix  = dst_b + ((size_t)m_pix * d_str);
                    uint32_t g;

                    for (g = 0u; g < groups; ++g) {
                        const uint8_t *w_g_base = op->weights_packed
                            ? ((const uint8_t *)op->weights + ((size_t)g * n_tiles_g * nt_bytes))
                            : ((const uint8_t *)op->weights + ((size_t)g * c_out_g * k_total_raw));
                        uint32_t c_in_off = op->spatial_im2col_packed ? (g * c_k_step) : (g * c_in_g);
                        uint32_t oc_g;

                        for (oc_g = 0u; oc_g < c_out_g; ++oc_g) {
                            uint32_t                   epi_idx = op->epi_group_padded
                                ? (g * n_pad_g + oc_g)
                                : (g * c_out_g + oc_g);
                            litenpu_channel_epilogue_t epi    = cf_get_epi(op, epi_idx);
                            int32_t                    wzp_ch = (op->asym_w_zp && !grp_quant) ? (int32_t)epi.w_zp : 0;
                            const uint8_t             *w_nt   = op->weights_packed
                                ? (w_g_base + ((size_t)(oc_g / tn) * nt_bytes))
                                : (w_g_base + ((size_t)oc_g * k_total_raw));
                            uint32_t                   nl     = oc_g % tn;
                            int32_t                    acc    = 0;
                            uint32_t                   kh_i;

                            for (kh_i = 0u; kh_i < kh; ++kh_i) {
                                int32_t  ih = (int32_t)(oh_i * sh + kh_i * dh) - pad_t;
                                uint32_t kw_i;
                                for (kw_i = 0u; kw_i < kw; ++kw_i) {
                                    int32_t        iw    = (int32_t)(ow_i * sw + kw_i * dw) - pad_l;
                                    bool           inb   = (ih >= 0 && ih < (int32_t)in_h && iw >= 0 && iw < (int32_t)in_w);
                                    uint32_t       k_tap = (kh_i * kw + kw_i) * (op->weights_packed ? c_k_step : c_in_g);
                                    uint32_t       m_in  = inb ? (((uint32_t)ih * in_w) + (uint32_t)iw) : 0u;
                                    const uint8_t *spix  = (inb && !op->tile_blocked_in)
                                        ? (src_b + ((size_t)m_in * s_str) + c_in_off)
                                        : NULL;
                                    uint32_t       ic;

                                    for (ic = 0u; ic < c_in_g; ++ic) {
                                        uint8_t rx;
                                        int32_t xs;
                                        int32_t contrib;
                                        if (!inb) {
                                            rx = in_zp_b;
                                        } else if (op->tile_blocked_in) {
                                            rx = cf_read_tile_blocked_elem(
                                                (const uint8_t *)op->in1, m_in, (g * c_in_g) + ic,
                                                k_tiles_in, tm, tk);
                                        } else {
                                            rx = spix[ic];
                                        }
                                        xs = (int32_t)(int8_t)(in_is_u8 ? (uint8_t)(rx ^ 0x80u) : rx);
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
                                uint8_t out_b = (op->lut256 != NULL) ? op->lut256[pre_b] : pre_b;
                                if (op->tile_blocked_out) {
                                    cf_write_tile_blocked_elem(
                                        (uint8_t *)op->out, m_pix, (g * n_pad_g) + oc_g, n_tiles_tot, tm, tn, out_b);
                                } else {
                                    dpix[g * c_out_g + oc_g] = out_b;
                                }
                            }
                        }
                        if (op->tile_blocked_out) {
                            uint32_t pad_oc;
                            for (pad_oc = c_out_g; pad_oc < n_pad_g; ++pad_oc) {
                                cf_write_tile_blocked_elem(
                                    (uint8_t *)op->out, m_pix, (g * n_pad_g) + pad_oc, n_tiles_tot, tm, tn, tail_b);
                            }
                        }
                    }
                    if (!op->tile_blocked_out) {
                        cf_fill_strided_out_tail(op, dpix, out_c, d_str);
                    }
                }
            }
        }
    }
    return LITENPU_OK;
}

static int cf_exec_dwconv2d(const litenpu_cpu_op_desc_t *op)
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
        return LITENPU_ERR_NULL_PTR;
    }
    if (!cf_is_valid_act_dtype(op->in1_dtype) || !cf_is_valid_act_dtype(op->out_dtype) ||
        !cf_is_valid_act_dtype(op->w_dtype)) {
        return LITENPU_ERR_UNSUPPORTED_DTYPE;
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
        return LITENPU_ERR_BOUNDS;
    }

    s_str = (op->in1_row_stride == 0u) ? ch : op->in1_row_stride;
    d_str = (op->out_row_stride == 0u) ? ch : op->out_row_stride;
    if (s_str < ch || d_str < ch) {
        return LITENPU_ERR_BOUNDS;
    }

    cf_resolve_caps(op->caps, &tm, &tn, &tk, &simd_k, &lanes_n, &dma_bytes);
    taps     = kh * kw;
    in_is_u8 = (op->in1_dtype == LITENPU_DTYPE_UINT8);
    w_is_u8  = (op->w_dtype == LITENPU_DTYPE_UINT8);
    in_zp_b  = (uint8_t)op->in1_zp;
    cf_setup_out_quant(op, &out_is_u8, &zp_s8, &cmin_s, &cmax_s);

    for (b = 0u; b < batch; ++b) {
        const uint8_t *src_b = (const uint8_t *)op->in1 + ((size_t)b * in_h * in_w * s_str);
        uint8_t       *dst_b = (uint8_t *)op->out + ((size_t)b * out_h * out_w * d_str);
        uint32_t       c;

        for (c = 0u; c < ch; ++c) {
            uint32_t nt = c / tn;
            uint32_t nl = c % tn;
            litenpu_channel_epilogue_t epi = cf_get_epi(op, c);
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
        if (op->strided_out_pad_zp && d_str > ch) {
            uint32_t m_tot = out_h * out_w;
            uint32_t m_i;
            for (m_i = 0u; m_i < m_tot; ++m_i) {
                cf_fill_strided_out_tail(op, dst_b + ((size_t)m_i * d_str), ch, d_str);
            }
        }
    }
    return LITENPU_OK;
}

static int cf_exec_maxpool2d(const litenpu_cpu_op_desc_t *op, bool is_global)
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
    bool     pre_is_u8;
    int32_t  min_init;
    bool     do_rescale;
    litenpu_channel_epilogue_t epi;
    uint32_t b;

    if (op->in1 == NULL || op->out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (!cf_is_valid_act_dtype(op->in1_dtype) || !cf_is_valid_act_dtype(op->out_dtype)) {
        return LITENPU_ERR_UNSUPPORTED_DTYPE;
    }

    batch = (op->batch > 0u) ? op->batch : 1u;
    ch    = op->in_c;
    in_h  = op->in_h;
    in_w  = op->in_w;
    out_h = op->out_h;
    out_w = op->out_w;
    if (ch == 0u || ch != op->out_c || in_h == 0u || in_w == 0u || out_h == 0u || out_w == 0u) {
        return LITENPU_ERR_BOUNDS;
    }
    if (is_global) {
        if (out_h != 1u || out_w != 1u) {
            return LITENPU_ERR_BOUNDS;
        }
        kh    = in_h;
        kw    = in_w;
        sh    = 1u;
        sw    = 1u;
        dh    = 1u;
        dw    = 1u;
        pad_t = 0;
        pad_l = 0;
    } else {
        kh    = (op->kh > 0u) ? (uint32_t)op->kh : 1u;
        kw    = (op->kw > 0u) ? (uint32_t)op->kw : 1u;
        sh    = (op->stride_h > 0u) ? (uint32_t)op->stride_h : 1u;
        sw    = (op->stride_w > 0u) ? (uint32_t)op->stride_w : 1u;
        dh    = (op->dilation_h > 0u) ? (uint32_t)op->dilation_h : 1u;
        dw    = (op->dilation_w > 0u) ? (uint32_t)op->dilation_w : 1u;
        pad_t = (int32_t)op->pad_top;
        pad_l = (int32_t)op->pad_left;
    }

    s_str = (op->in1_row_stride == 0u) ? ch : op->in1_row_stride;
    d_str = (op->out_row_stride == 0u) ? ch : op->out_row_stride;
    if (s_str < ch || d_str < ch) {
        return LITENPU_ERR_BOUNDS;
    }

    in_is_u8   = (op->in1_dtype == LITENPU_DTYPE_UINT8);
    pre_is_u8  = (cf_effective_pre_dt(op) == LITENPU_DTYPE_UINT8);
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
                            int32_t out_zp_v = pre_is_u8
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
                cf_fill_strided_out_tail(op, dpix, ch, d_str);
            }
        }
    }
    return LITENPU_OK;
}

static int cf_exec_avgpool2d(const litenpu_cpu_op_desc_t *op, bool is_global)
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
    litenpu_channel_epilogue_t epi;
    uint32_t b;

    if (op->in1 == NULL || op->out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (!cf_is_valid_act_dtype(op->in1_dtype) || !cf_is_valid_act_dtype(op->out_dtype)) {
        return LITENPU_ERR_UNSUPPORTED_DTYPE;
    }

    batch = (op->batch > 0u) ? op->batch : 1u;
    in_h  = op->in_h;
    in_w  = op->in_w;
    ch    = op->in_c;
    out_h = op->out_h;
    out_w = op->out_w;
    if (in_h == 0u || in_w == 0u || ch == 0u || ch != op->out_c || out_h == 0u || out_w == 0u) {
        return LITENPU_ERR_BOUNDS;
    }

    if (is_global) {
        if (out_h != 1u || out_w != 1u) {
            return LITENPU_ERR_BOUNDS;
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
        return LITENPU_ERR_BOUNDS;
    }

    denom     = (int32_t)(kh * kw);
    in_is_u8  = (op->in1_dtype == LITENPU_DTYPE_UINT8);
    out_is_u8 = (cf_effective_pre_dt(op) == LITENPU_DTYPE_UINT8);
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
                                int64_t  num_scaled = (int64_t)diff * (int64_t)denom;
                                uint64_t abs_num    = (num_scaled >= 0) ? (uint64_t)num_scaled : (uint64_t)(-num_scaled);
                                uint64_t q_abs      = cf_udiv64(abs_num + (uint64_t)(eff_den / 2), (uint64_t)eff_den, NULL);
                                int32_t  adj_diff   = (num_scaled >= 0) ? (int32_t)q_abs : -(int32_t)q_abs;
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
                cf_fill_strided_out_tail(op, dpix, ch, d_str);
            }
        }
    }
    return LITENPU_OK;
}

static int cf_exec_elemwise(const litenpu_cpu_op_desc_t *op, bool is_mul)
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
    litenpu_channel_epilogue_t rec0;
    litenpu_channel_epilogue_t rec1;
    uint32_t m;

    if (op->in1 == NULL || op->in2 == NULL || op->out == NULL || op->epilogue == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (!cf_is_valid_act_dtype(op->in1_dtype) || !cf_is_valid_act_dtype(op->in2_dtype) ||
        !cf_is_valid_act_dtype(op->out_dtype)) {
        return LITENPU_ERR_UNSUPPORTED_DTYPE;
    }

    b      = (op->batch > 0u) ? op->batch : 1u;
    oh     = (op->out_h > 0u) ? op->out_h : ((op->in_h > 0u) ? op->in_h : 1u);
    ow     = (op->out_w > 0u) ? op->out_w : ((op->in_w > 0u) ? op->in_w : 1u);
    m_rows = b * oh * ow;
    ch     = (op->out_c > 0u) ? op->out_c : op->in_c;
    if (ch == 0u) {
        return LITENPU_ERR_BOUNDS;
    }

    s1_str = (op->in1_row_stride == 0u) ? ch : op->in1_row_stride;
    s2_str = (op->in2_row_stride == 0u) ? ch : op->in2_row_stride;
    d_str  = (op->out_row_stride == 0u) ? ch : op->out_row_stride;
    if (s1_str < ch || s2_str < ch || d_str < ch) {
        return LITENPU_ERR_BOUNDS;
    }

    in1_is_u8 = (op->in1_dtype == LITENPU_DTYPE_UINT8);
    in2_is_u8 = (op->in2_dtype == LITENPU_DTYPE_UINT8);
    cf_setup_out_quant(op, &out_is_u8, &zp_s8, &cmin_s, &cmax_s);

    rec0 = cf_load_epilogue(op->epilogue);
    rec1 = cf_load_epilogue((const uint8_t *)op->epilogue + LITENPU_CHANNEL_EPILOGUE_BYTES);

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
            cf_fill_strided_out_tail(op, drow, ch, d_str);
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
            cf_fill_strided_out_tail(op, drow, ch, d_str);
        }
    }
    return LITENPU_OK;
}

static int cf_exec_lut_act(const litenpu_cpu_op_desc_t *op)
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
        return LITENPU_ERR_NULL_PTR;
    }

    b      = (op->batch > 0u) ? op->batch : 1u;
    oh     = (op->out_h > 0u) ? op->out_h : ((op->in_h > 0u) ? op->in_h : 1u);
    ow     = (op->out_w > 0u) ? op->out_w : ((op->in_w > 0u) ? op->in_w : 1u);
    m_rows = b * oh * ow;
    ch     = (op->out_c > 0u) ? op->out_c : op->in_c;
    if (ch == 0u) {
        return LITENPU_ERR_BOUNDS;
    }

    s_str = (op->in1_row_stride == 0u) ? ch : op->in1_row_stride;
    d_str = (op->out_row_stride == 0u) ? ch : op->out_row_stride;
    if (s_str < ch || d_str < ch) {
        return LITENPU_ERR_BOUNDS;
    }

    for (m = 0u; m < m_rows; ++m) {
        const uint8_t *srow = (const uint8_t *)op->in1 + ((size_t)m * s_str);
        uint8_t       *drow = (uint8_t *)op->out + ((size_t)m * d_str);
        uint32_t       c;
        for (c = 0u; c < ch; ++c) {
            drow[c] = op->lut256[srow[c]];
        }
        cf_fill_strided_out_tail(op, drow, ch, d_str);
    }
    return LITENPU_OK;
}

static int cf_exec_bmm(const litenpu_cpu_op_desc_t *op)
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
        return LITENPU_ERR_NULL_PTR;
    }
    if (!cf_is_valid_act_dtype(op->in1_dtype) || !cf_is_valid_act_dtype(op->in2_dtype) ||
        !cf_is_valid_act_dtype(op->out_dtype)) {
        return LITENPU_ERR_UNSUPPORTED_DTYPE;
    }

    batch       = (op->batch > 0u) ? op->batch : 1u;
    oh          = (op->out_h > 0u) ? op->out_h : ((op->in_h > 0u) ? op->in_h : 1u);
    ow          = (op->out_w > 0u) ? op->out_w : ((op->in_w > 0u) ? op->in_w : 1u);
    m_per_batch = oh * ow;
    k_cols      = op->in_c;
    n_cols      = op->out_c;
    if (k_cols == 0u || n_cols == 0u) {
        return LITENPU_ERR_BOUNDS;
    }

    b_cols = op->transpose_b ? k_cols : n_cols;
    b_rows = op->transpose_b ? n_cols : k_cols;
    s1_str = (op->in1_row_stride == 0u) ? k_cols : op->in1_row_stride;
    s2_str = (op->in2_row_stride == 0u) ? b_cols : op->in2_row_stride;
    d_str  = (op->out_row_stride == 0u) ? n_cols : op->out_row_stride;
    if (s1_str < k_cols || s2_str < b_cols || d_str < n_cols) {
        return LITENPU_ERR_BOUNDS;
    }

    kv_repeat = (op->aux_param > 1u) ? op->aux_param : 1u;
    in1_is_u8 = (op->in1_dtype == LITENPU_DTYPE_UINT8);
    in2_is_u8 = (op->in2_dtype == LITENPU_DTYPE_UINT8);
    zp1_v     = in1_is_u8 ? (int32_t)(uint8_t)op->in1_zp : op->in1_zp;
    zp2_v     = in2_is_u8 ? (int32_t)(uint8_t)op->in2_zp : op->in2_zp;
    cf_setup_out_quant(op, &out_is_u8, &zp_s8, &cmin_s, &cmax_s);

    {
        int32_t zp_bias = 0;
        if (op->bmm_zp_bias_already_in_epi) {
            uint32_t k_eff = (op->k_padded_override > 0u) ? op->k_padded_override : k_cols;
            int32_t  za_s8 = (int32_t)(int8_t)(in1_is_u8 ? ((uint8_t)op->in1_zp ^ 0x80u) : (uint8_t)op->in1_zp);
            int32_t  zb_s8 = (int32_t)(int8_t)(in2_is_u8 ? ((uint8_t)op->in2_zp ^ 0x80u) : (uint8_t)op->in2_zp);
            zp_bias = (int32_t)((uint32_t)k_eff * (uint32_t)(za_s8 * zb_s8));
        }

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
                    litenpu_channel_epilogue_t epi = cf_get_epi(op, n);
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
                        int32_t acc_adj = (int32_t)((uint32_t)dot - (uint32_t)zp_bias);
                        int8_t  q_s8    = cf_requantize_scalar(acc_adj, epi.effective_bias, epi.mult, epi.rshift, zp_s8, cmin_s, cmax_s);
                        uint8_t pre_b   = out_is_u8 ? (uint8_t)((uint8_t)q_s8 ^ 0x80u) : (uint8_t)q_s8;
                        crow[n] = (op->lut256 != NULL) ? op->lut256[pre_b] : pre_b;
                    }
                }
                cf_fill_strided_out_tail(op, crow, n_cols, d_str);
            }
        }
    }
    return LITENPU_OK;
}

static int cf_exec_transpose2d(const litenpu_cpu_op_desc_t *op)
{
    uint32_t batch;
    uint32_t m_rows;
    uint32_t n_cols;
    uint32_t s_str;
    uint32_t d_str;
    uint8_t  fill_b;
    uint32_t b;

    if (op->in1 == NULL || op->out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }

    batch  = (op->batch > 0u) ? op->batch : 1u;
    fill_b = (uint8_t)op->in1_zp;

    if (op->transpose_subop == (uint8_t)LITENPU_TRANSPOSE_SUBOP_SWAP_MID) {
        uint32_t d1 = op->swap_d1;
        uint32_t d2 = op->swap_d2;
        uint32_t ch = op->in_c;
        if (d1 == 0u || d2 == 0u || ch == 0u) {
            return LITENPU_ERR_BOUNDS;
        }
        s_str = (op->in1_row_stride == 0u) ? ch : op->in1_row_stride;
        d_str = (op->out_row_stride == 0u) ? ch : op->out_row_stride;
        if (s_str < ch || d_str < ch) {
            return LITENPU_ERR_BOUNDS;
        }
        for (b = 0u; b < batch; ++b) {
            const uint8_t *b_src = (const uint8_t *)op->in1 + ((size_t)b * d1 * d2 * s_str);
            uint8_t       *b_dst = (uint8_t *)op->out + ((size_t)b * d2 * d1 * d_str);
            uint32_t       i2;
            for (i2 = 0u; i2 < d2; ++i2) {
                uint32_t i1;
                for (i1 = 0u; i1 < d1; ++i1) {
                    const uint8_t *srow = b_src + (((size_t)i1 * d2 + i2) * s_str);
                    uint8_t       *drow = b_dst + (((size_t)i2 * d1 + i1) * d_str);
                    cf_memcpy(drow, srow, (size_t)ch);
                    if (op->strided_out_pad_zp && d_str > ch) {
                        cf_memset(drow + ch, fill_b, (size_t)(d_str - ch));
                    }
                }
            }
        }
        return LITENPU_OK;
    }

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
        return LITENPU_ERR_BOUNDS;
    }

    s_str = (op->in1_row_stride == 0u) ? n_cols : op->in1_row_stride;
    d_str = (op->out_row_stride == 0u) ? m_rows : op->out_row_stride;
    if (s_str < n_cols || d_str < m_rows) {
        return LITENPU_ERR_BOUNDS;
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
            if (op->strided_out_pad_zp && d_str > m_rows) {
                cf_memset(drow + m_rows, fill_b, (size_t)(d_str - m_rows));
            }
        }
    }
    return LITENPU_OK;
}

static int cf_exec_norm(const litenpu_cpu_op_desc_t *op, bool subtract_mean)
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
    litenpu_channel_epilogue_t hdr_rec;
    litenpu_channel_epilogue_t bcast_aff;
    uint32_t raw_eps;
    uint32_t eff_eps;
    uint32_t m;

    if (op->in1 == NULL || op->out == NULL || op->epilogue == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (!cf_is_valid_act_dtype(op->in1_dtype) || !cf_is_valid_act_dtype(op->out_dtype)) {
        return LITENPU_ERR_UNSUPPORTED_DTYPE;
    }

    b      = (op->batch > 0u) ? op->batch : 1u;
    oh     = (op->out_h > 0u) ? op->out_h : ((op->in_h > 0u) ? op->in_h : 1u);
    ow     = (op->out_w > 0u) ? op->out_w : ((op->in_w > 0u) ? op->in_w : 1u);
    m_rows = b * oh * ow;
    ch     = (op->in_c > 0u) ? op->in_c : op->out_c;
    if (ch == 0u || (op->out_c != 0u && op->out_c != ch)) {
        return LITENPU_ERR_BOUNDS;
    }

    s_str = (op->in1_row_stride == 0u) ? ch : op->in1_row_stride;
    d_str = (op->out_row_stride == 0u) ? ch : op->out_row_stride;
    if (s_str < ch || d_str < ch) {
        return LITENPU_ERR_BOUNDS;
    }

    in_is_u8  = (op->in1_dtype == LITENPU_DTYPE_UINT8);
    out_is_u8 = (cf_effective_pre_dt(op) == LITENPU_DTYPE_UINT8);
    in_zp_v   = in_is_u8 ? (int32_t)(uint8_t)op->in1_zp : op->in1_zp;
    out_zp_v  = out_is_u8 ? (int32_t)(uint8_t)op->out_zp : op->out_zp;

    epi_bytes = (const uint8_t *)op->epilogue;
    hdr_rec   = cf_load_epilogue(epi_bytes);
    bcast_aff = cf_load_epilogue(epi_bytes + LITENPU_CHANNEL_EPILOGUE_BYTES);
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
            int64_t  sum_d = 0;
            int64_t  num_m;
            uint64_t abs_m;
            uint64_t q_m;
            uint64_t half_c;
            for (c = 0u; c < ch; ++c) {
                sum_d += (int64_t)(cf_decode_elem(srow[c], in_is_u8) - in_zp_v);
            }
            num_m  = sum_d * 256LL;
            half_c = (uint64_t)(ch >> 1);
            abs_m  = (num_m >= 0) ? (uint64_t)num_m : (uint64_t)(-num_m);
            q_m    = cf_udiv64(abs_m + half_c, (uint64_t)ch, NULL);
            mean_q8 = (num_m >= 0) ? (int64_t)q_m : -(int64_t)q_m;
        }

        for (c = 0u; c < ch; ++c) {
            int64_t  d_c      = (int64_t)(cf_decode_elem(srow[c], in_is_u8) - in_zp_v);
            int64_t  diff_q8  = (d_c * 256LL) - mean_q8;
            uint64_t abs_diff = (diff_q8 < 0) ? (uint64_t)(-diff_q8) : (uint64_t)diff_q8;
            sum_sq += abs_diff * abs_diff;
        }

        var_q16 = cf_udiv64(sum_sq + (uint64_t)(ch >> 1), (uint64_t)ch, NULL) + (uint64_t)eff_eps;
        std_q16 = cf_isqrt_u64(var_q16 << 16);
        if (std_q16 == 0u) {
            std_q16 = 1u;
        }
        inv_std_q20 = cf_udiv64(((uint64_t)1u << 36) + (std_q16 >> 1), std_q16, NULL);

        for (c = 0u; c < ch; ++c) {
            litenpu_channel_epilogue_t aff = op->per_channel
                ? cf_load_epilogue(epi_bytes + ((size_t)(c + 1u) * LITENPU_CHANNEL_EPILOGUE_BYTES))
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
        cf_fill_strided_out_tail(op, drow, ch, d_str);
    }
    return LITENPU_OK;
}

static int cf_exec_softmax(const litenpu_cpu_op_desc_t *op)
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
    litenpu_channel_epilogue_t rec;
    uint64_t inv_out_q16;
    int64_t  exp_mult;
    uint8_t  exp_rshift;
    uint32_t m;

    if (op->in1 == NULL || op->out == NULL || op->epilogue == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (!cf_is_valid_act_dtype(op->in1_dtype) || !cf_is_valid_act_dtype(op->out_dtype)) {
        return LITENPU_ERR_UNSUPPORTED_DTYPE;
    }

    batch  = (op->batch > 0u) ? op->batch : 1u;
    oh     = (op->out_h > 0u) ? op->out_h : ((op->in_h > 0u) ? op->in_h : 1u);
    ow     = (op->out_w > 0u) ? op->out_w : ((op->in_w > 0u) ? op->in_w : 1u);
    s_q    = (op->softmax_seq_rows_per_head > 0u) ? op->softmax_seq_rows_per_head : (oh * ow);
    m_rows = batch * (oh * ow);
    ch     = (op->in_c > 0u) ? op->in_c : op->out_c;
    if (ch == 0u || (op->out_c != 0u && op->out_c != ch)) {
        return LITENPU_ERR_BOUNDS;
    }

    c_base = (op->aux_param > 0u) ? op->aux_param : 1u;
    if (op->causal_mask && c_base > ch) {
        return LITENPU_ERR_BOUNDS;
    }

    s_str = (op->in1_row_stride == 0u) ? ch : op->in1_row_stride;
    d_str = (op->out_row_stride == 0u) ? ch : op->out_row_stride;
    if (s_str < ch || d_str < ch) {
        return LITENPU_ERR_BOUNDS;
    }

    in_is_u8  = (op->in1_dtype == LITENPU_DTYPE_UINT8);
    out_is_u8 = (cf_effective_pre_dt(op) == LITENPU_DTYPE_UINT8);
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
            int64_t  q_sc = (int64_t)cf_udiv64(num + (den >> 1), den, NULL) + (int64_t)out_zp_v;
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
        if (op->strided_out_pad_zp && d_str > ch) {
            uint8_t tail_b = op->causal_mask ? masked_b : cf_strided_out_tail_byte(op);
            cf_memset(drow + ch, tail_b, (size_t)(d_str - ch));
        }
    }
    return LITENPU_OK;
}

static int cf_exec_gather(const litenpu_cpu_op_desc_t *op)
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
        return LITENPU_ERR_NULL_PTR;
    }

    b          = (op->batch > 0u) ? op->batch : 1u;
    oh         = (op->out_h > 0u) ? op->out_h : ((op->in_h > 0u) ? op->in_h : 1u);
    ow         = (op->out_w > 0u) ? op->out_w : ((op->in_w > 0u) ? op->in_w : 1u);
    out_rows   = b * oh * ow;
    out_c      = (op->out_c > 0u) ? op->out_c : op->in_c;
    vocab_rows = op->aux_param;
    if (out_c == 0u) {
        return LITENPU_ERR_BOUNDS;
    }

    t_str = (op->in1_row_stride == 0u) ? out_c : op->in1_row_stride;
    d_str = (op->out_row_stride == 0u) ? out_c : op->out_row_stride;
    if (t_str < out_c || d_str < out_c) {
        return LITENPU_ERR_BOUNDS;
    }

    ip_b = (const uint8_t *)op->in2;
    for (r = 0u; r < out_rows; ++r) {
        uint32_t       idx_u32 = cf_load_le32(ip_b + ((size_t)r * 4u));
        const uint8_t *srow;
        uint8_t       *drow;

        if ((idx_u32 >> 31) != 0u || (vocab_rows != 0u && idx_u32 >= vocab_rows)) {
            return LITENPU_ERR_HAL_DMA;
        }
        srow = (const uint8_t *)op->in1 + ((size_t)idx_u32 * t_str);
        drow = (uint8_t *)op->out + ((size_t)r * d_str);
        cf_memcpy(drow, srow, (size_t)out_c);
        cf_fill_strided_out_tail(op, drow, out_c, d_str);
    }
    return LITENPU_OK;
}

static int cf_exec_concat(const litenpu_cpu_op_desc_t *op)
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
        return LITENPU_ERR_NULL_PTR;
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
        return LITENPU_ERR_BOUNDS;
    }

    s_str = (op->in1_row_stride == 0u) ? in_c : op->in1_row_stride;
    d_str = (op->out_row_stride == 0u) ? out_c : op->out_row_stride;
    if (s_str < in_c || d_str < out_c) {
        return LITENPU_ERR_BOUNDS;
    }

    for (b = 0u; b < batch; ++b) {
        const uint8_t *src_b = (const uint8_t *)op->in1 + ((size_t)b * (size_t)in_h * (size_t)in_w * (size_t)s_str);
        uint8_t       *dst_b = (uint8_t *)op->out + ((size_t)b * (size_t)out_h * (size_t)out_w * (size_t)d_str);

        if (in_h != out_h) {
            uint64_t m_rows  = (uint64_t)in_h * (uint64_t)in_w;
            uint64_t row_off = (uint64_t)offset * (uint64_t)out_w;
            uint64_t m;
            if (in_w != out_w || in_c != out_c || ((uint64_t)offset + (uint64_t)in_h) > (uint64_t)out_h) {
                return LITENPU_ERR_BOUNDS;
            }
            for (m = 0ULL; m < m_rows; ++m) {
                const uint8_t *srow = src_b + ((size_t)m * (size_t)s_str);
                uint8_t       *drow = dst_b + ((size_t)(row_off + m) * (size_t)d_str);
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
            if (in_c != out_c || ((uint64_t)offset + (uint64_t)in_w) > (uint64_t)out_w) {
                return LITENPU_ERR_BOUNDS;
            }
            for (h = 0u; h < in_h; ++h) {
                uint32_t w;
                for (w = 0u; w < in_w; ++w) {
                    const uint8_t *srow = src_b + ((((size_t)h * (size_t)in_w) + (size_t)w) * (size_t)s_str);
                    uint8_t       *drow = dst_b + ((((size_t)h * (size_t)out_w) + (size_t)offset + (size_t)w) * (size_t)d_str);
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
            uint64_t m_rows = (uint64_t)out_h * (uint64_t)out_w;
            uint64_t m;
            if (((uint64_t)offset + (uint64_t)in_c) > (uint64_t)out_c) {
                return LITENPU_ERR_BOUNDS;
            }
            for (m = 0ULL; m < m_rows; ++m) {
                const uint8_t *srow = src_b + ((size_t)m * (size_t)s_str);
                uint8_t       *drow = dst_b + ((size_t)m * (size_t)d_str) + (size_t)offset;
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
    return LITENPU_OK;
}

static int cf_exec_slice(const litenpu_cpu_op_desc_t *op)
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
        return LITENPU_ERR_NULL_PTR;
    }

    batch = (op->batch > 0u) ? op->batch : 1u;
    in_h  = (op->in_h > 0u) ? op->in_h : 1u;
    in_w  = (op->in_w > 0u) ? op->in_w : 1u;
    in_c  = op->in_c;
    out_h = (op->out_h > 0u) ? op->out_h : 1u;
    out_w = (op->out_w > 0u) ? op->out_w : 1u;
    out_c = op->out_c;
    if (in_c == 0u || out_c == 0u) {
        return LITENPU_ERR_BOUNDS;
    }

    s_str = (op->in1_row_stride == 0u) ? in_c : op->in1_row_stride;
    d_str = (op->out_row_stride == 0u) ? out_c : op->out_row_stride;
    if (s_str < in_c || d_str < out_c) {
        return LITENPU_ERR_BOUNDS;
    }

    start_h = (uint32_t)op->pad_top;
    start_w = (uint32_t)op->pad_left;
    start_c = op->aux_param;
    step_h  = (op->stride_h > 0u) ? (uint32_t)op->stride_h : 1u;
    step_w  = (op->stride_w > 0u) ? (uint32_t)op->stride_w : 1u;
    step_c  = (op->dilation_h > 0u) ? (uint32_t)op->dilation_h : 1u;
    if (((uint64_t)start_h + ((uint64_t)(out_h - 1u) * (uint64_t)step_h)) >= (uint64_t)in_h ||
        ((uint64_t)start_w + ((uint64_t)(out_w - 1u) * (uint64_t)step_w)) >= (uint64_t)in_w ||
        ((uint64_t)start_c + ((uint64_t)(out_c - 1u) * (uint64_t)step_c)) >= (uint64_t)in_c) {
        return LITENPU_ERR_BOUNDS;
    }

    for (b = 0u; b < batch; ++b) {
        const uint8_t *src_b = (const uint8_t *)op->in1 + ((size_t)b * in_h * in_w * s_str);
        uint8_t       *dst_b = (uint8_t *)op->out + ((size_t)b * out_h * out_w * d_str);
        uint32_t       oh_i;

        for (oh_i = 0u; oh_i < out_h; ++oh_i) {
            uint32_t ih = start_h + oh_i * step_h;
            uint32_t ow_i;
            if (ih >= in_h) {
                return LITENPU_ERR_BOUNDS;
            }
            for (ow_i = 0u; ow_i < out_w; ++ow_i) {
                uint32_t iw = start_w + ow_i * step_w;
                const uint8_t *spix;
                uint8_t       *dpix;
                if (iw >= in_w) {
                    return LITENPU_ERR_BOUNDS;
                }
                spix = src_b + ((((size_t)ih * in_w) + iw) * s_str);
                dpix = dst_b + ((((size_t)oh_i * out_w) + ow_i) * d_str);
                if (step_c == 1u) {
                    if ((start_c + out_c) > in_c) {
                        return LITENPU_ERR_BOUNDS;
                    }
                    cf_memcpy(dpix, spix + start_c, (size_t)out_c);
                } else {
                    uint32_t oc;
                    for (oc = 0u; oc < out_c; ++oc) {
                        uint32_t ic = start_c + oc * step_c;
                        if (ic >= in_c) {
                            return LITENPU_ERR_BOUNDS;
                        }
                        dpix[oc] = spix[ic];
                    }
                }
            }
        }
    }
    return LITENPU_OK;
}

static uint32_t cf_reflect_coord(int32_t idx, uint32_t in_sz)
{
    int32_t n = (int32_t)in_sz;
    if (n <= 1) {
        return 0u;
    }
    while (idx < 0 || idx >= n) {
        if (idx < 0) {
            idx = -idx;
        }
        if (idx >= n) {
            idx = (2 * (n - 1)) - idx;
        }
    }
    return (uint32_t)idx;
}

static int cf_exec_pad(const litenpu_cpu_op_desc_t *op)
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
    uint8_t  pad_mode;
    uint32_t b;

    if (op->in1 == NULL || op->out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }

    batch    = (op->batch > 0u) ? op->batch : 1u;
    in_h     = (op->in_h > 0u) ? op->in_h : 1u;
    in_w     = (op->in_w > 0u) ? op->in_w : 1u;
    in_c     = op->in_c;
    out_h    = (op->out_h > 0u) ? op->out_h : 1u;
    out_w    = (op->out_w > 0u) ? op->out_w : 1u;
    out_c    = op->out_c;
    pad_t    = (uint32_t)op->pad_top;
    pad_l    = (uint32_t)op->pad_left;
    pad_c0   = op->aux_param;
    pad_b8   = (uint8_t)op->in1_zp;
    pad_mode = op->pad_mode;
    if (in_c == 0u || out_c == 0u ||
        pad_mode > (uint8_t)LITENPU_PAD_MODE_REFLECT ||
        ((uint64_t)pad_c0 + (uint64_t)in_c) > (uint64_t)out_c ||
        ((uint64_t)pad_t  + (uint64_t)in_h) > (uint64_t)out_h ||
        ((uint64_t)pad_l  + (uint64_t)in_w) > (uint64_t)out_w) {
        return LITENPU_ERR_BOUNDS;
    }

    s_str = (op->in1_row_stride == 0u) ? in_c : op->in1_row_stride;
    d_str = (op->out_row_stride == 0u) ? out_c : op->out_row_stride;
    if (s_str < in_c || d_str < out_c) {
        return LITENPU_ERR_BOUNDS;
    }

    for (b = 0u; b < batch; ++b) {
        const uint8_t *src_b = (const uint8_t *)op->in1 + ((size_t)b * in_h * in_w * s_str);
        uint8_t       *dst_b = (uint8_t *)op->out + ((size_t)b * out_h * out_w * d_str);

        if (pad_mode == (uint8_t)LITENPU_PAD_MODE_EDGE ||
            pad_mode == (uint8_t)LITENPU_PAD_MODE_REFLECT) {
            uint32_t oh_i;
            for (oh_i = 0u; oh_i < out_h; ++oh_i) {
                int32_t  rel_h = (int32_t)oh_i - (int32_t)pad_t;
                uint32_t ih    = (pad_mode == (uint8_t)LITENPU_PAD_MODE_EDGE)
                    ? (uint32_t)((rel_h < 0) ? 0 : ((rel_h >= (int32_t)in_h) ? ((int32_t)in_h - 1) : rel_h))
                    : cf_reflect_coord(rel_h, in_h);
                uint32_t ow_i;
                for (ow_i = 0u; ow_i < out_w; ++ow_i) {
                    int32_t  rel_w = (int32_t)ow_i - (int32_t)pad_l;
                    uint32_t iw    = (pad_mode == (uint8_t)LITENPU_PAD_MODE_EDGE)
                        ? (uint32_t)((rel_w < 0) ? 0 : ((rel_w >= (int32_t)in_w) ? ((int32_t)in_w - 1) : rel_w))
                        : cf_reflect_coord(rel_w, in_w);
                    const uint8_t *spix = src_b + ((((size_t)ih * in_w) + iw) * s_str);
                    uint8_t       *dpix = dst_b + ((((size_t)oh_i * out_w) + ow_i) * d_str);
                    if (pad_c0 > 0u) {
                        cf_memset(dpix, pad_b8, (size_t)pad_c0);
                    }
                    cf_memcpy(dpix + pad_c0, spix, (size_t)in_c);
                    if ((pad_c0 + in_c) < out_c) {
                        cf_memset(dpix + pad_c0 + in_c, pad_b8, (size_t)(out_c - (pad_c0 + in_c)));
                    }
                }
            }
        } else {
            uint64_t total_out_rows = (uint64_t)out_h * (uint64_t)out_w;
            uint64_t m;
            uint32_t ih;

            for (m = 0ULL; m < total_out_rows; ++m) {
                cf_memset(dst_b + ((size_t)m * (size_t)d_str), pad_b8, (size_t)out_c);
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
    }
    return LITENPU_OK;
}

static int cf_exec_resize_nearest(const litenpu_cpu_op_desc_t *op)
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
        return LITENPU_ERR_NULL_PTR;
    }

    batch = (op->batch > 0u) ? op->batch : 1u;
    in_h  = op->in_h;
    in_w  = op->in_w;
    in_c  = op->in_c;
    out_h = op->out_h;
    out_w = op->out_w;
    out_c = (op->out_c > 0u) ? op->out_c : in_c;
    if (in_h == 0u || in_w == 0u || in_c == 0u || in_c != out_c || out_h == 0u || out_w == 0u) {
        return LITENPU_ERR_BOUNDS;
    }

    sh = (op->stride_h > 0u) ? (uint32_t)op->stride_h : (out_h / in_h);
    sw = (op->stride_w > 0u) ? (uint32_t)op->stride_w : (out_w / in_w);
    if (sh == 0u || sw == 0u ||
        ((uint64_t)in_h * (uint64_t)sh) != (uint64_t)out_h ||
        ((uint64_t)in_w * (uint64_t)sw) != (uint64_t)out_w) {
        return LITENPU_ERR_BOUNDS;
    }

    s_str = (op->in1_row_stride == 0u) ? in_c : op->in1_row_stride;
    d_str = (op->out_row_stride == 0u) ? out_c : op->out_row_stride;
    if (s_str < in_c || d_str < out_c) {
        return LITENPU_ERR_BOUNDS;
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
    return LITENPU_OK;
}

static uint32_t cf_resize_coord_q16(uint32_t out_i, uint32_t in_sz, uint32_t out_sz, uint8_t coord_mode)
{
    uint64_t num;
    int64_t  q16;
    int64_t  max_q16;

    if (in_sz <= 1u || out_sz == 0u) {
        return 0u;
    }
    max_q16 = (int64_t)((uint64_t)(in_sz - 1u) << 16);
    if (coord_mode == (uint8_t)LITENPU_RESIZE_COORD_ALIGN_CORNERS) {
        if (out_sz <= 1u) {
            return 0u;
        }
        num = (uint64_t)out_i * (uint64_t)(in_sz - 1u) * 65536ULL;
        q16 = (int64_t)cf_udiv64(num, (uint64_t)(out_sz - 1u), NULL);
    } else if (coord_mode == (uint8_t)LITENPU_RESIZE_COORD_ASYMMETRIC) {
        num = (uint64_t)out_i * (uint64_t)in_sz * 65536ULL;
        q16 = (int64_t)cf_udiv64(num, (uint64_t)out_sz, NULL);
    } else {
        num = ((uint64_t)out_i * 2ULL + 1ULL) * (uint64_t)in_sz * 32768ULL;
        q16 = (int64_t)cf_udiv64(num, (uint64_t)out_sz, NULL) - 32768LL;
    }
    if (q16 < 0) {
        return 0u;
    }
    if (q16 > max_q16) {
        return (uint32_t)max_q16;
    }
    return (uint32_t)q16;
}

static int cf_exec_conv_transpose2d(const litenpu_cpu_op_desc_t *op)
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
    uint32_t sh;
    uint32_t sw;
    uint32_t b;

    if (op->in1 == NULL || op->out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }

    batch = (op->batch > 0u) ? op->batch : 1u;
    in_h  = op->in_h;
    in_w  = op->in_w;
    in_c  = op->in_c;
    out_h = op->out_h;
    out_w = op->out_w;
    out_c = op->out_c;
    if (in_h == 0u || in_w == 0u || in_c == 0u || out_h == 0u || out_w == 0u || out_c == 0u) {
        return LITENPU_ERR_BOUNDS;
    }

    s_str = (op->in1_row_stride == 0u) ? in_c : op->in1_row_stride;
    d_str = (op->out_row_stride == 0u) ? out_c : op->out_row_stride;
    if (s_str < in_c || d_str < out_c) {
        return LITENPU_ERR_BOUNDS;
    }

    sh = (op->stride_h > 0u) ? (uint32_t)op->stride_h : 1u;
    sw = (op->stride_w > 0u) ? (uint32_t)op->stride_w : 1u;

    if (op->deconv_interleave) {
        uint32_t crop_t = (uint32_t)op->pad_top;
        uint32_t crop_l = (uint32_t)op->pad_left;
        uint8_t  zp_b   = (uint8_t)op->out_zp;
        if (in_c != (sh * sw * out_c)) {
            return LITENPU_ERR_BOUNDS;
        }
        for (b = 0u; b < batch; ++b) {
            const uint8_t *src_b = (const uint8_t *)op->in1 + ((size_t)b * in_h * in_w * s_str);
            uint8_t       *dst_b = (uint8_t *)op->out + ((size_t)b * out_h * out_w * d_str);
            uint32_t       m_out = out_h * out_w;
            uint32_t       m_i;
            uint32_t       ih;

            for (m_i = 0u; m_i < m_out; ++m_i) {
                uint8_t *drow = dst_b + ((size_t)m_i * d_str);
                cf_memset(drow, zp_b, (size_t)out_c);
                cf_fill_strided_out_tail(op, drow, out_c, d_str);
            }
            for (ih = 0u; ih < in_h; ++ih) {
                uint32_t iw;
                for (iw = 0u; iw < in_w; ++iw) {
                    const uint8_t *spix = src_b + ((((size_t)ih * in_w) + iw) * s_str);
                    uint32_t       rh;
                    for (rh = 0u; rh < sh; ++rh) {
                        uint32_t gh = ih * sh + rh;
                        uint32_t rw;
                        if (gh < crop_t || (gh - crop_t) >= out_h) {
                            continue;
                        }
                        for (rw = 0u; rw < sw; ++rw) {
                            uint32_t gw = iw * sw + rw;
                            if (gw >= crop_l && (gw - crop_l) < out_w) {
                                uint32_t oh_i = gh - crop_t;
                                uint32_t ow_i = gw - crop_l;
                                const uint8_t *sub_s = spix + ((size_t)(rh * sw + rw) * out_c);
                                uint8_t       *dpix  = dst_b + ((((size_t)oh_i * out_w) + ow_i) * d_str);
                                cf_memcpy(dpix, sub_s, (size_t)out_c);
                            }
                        }
                    }
                }
            }
        }
        return LITENPU_OK;
    }

    if (op->weights == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (!cf_is_valid_act_dtype(op->in1_dtype) || !cf_is_valid_act_dtype(op->out_dtype) ||
        !cf_is_valid_w_dtype(op->w_dtype)) {
        return LITENPU_ERR_UNSUPPORTED_DTYPE;
    }

    {
        uint32_t groups   = (op->groups > 0u) ? op->groups : 1u;
        uint32_t kh       = (op->kh > 0u) ? (uint32_t)op->kh : 1u;
        uint32_t kw       = (op->kw > 0u) ? (uint32_t)op->kw : 1u;
        uint32_t dh       = (op->dilation_h > 0u) ? (uint32_t)op->dilation_h : 1u;
        uint32_t dw       = (op->dilation_w > 0u) ? (uint32_t)op->dilation_w : 1u;
        int32_t  pad_t    = (int32_t)op->pad_top;
        int32_t  pad_l    = (int32_t)op->pad_left;
        uint32_t c_in_g;
        uint32_t c_out_g;
        uint32_t k_per_oc;
        bool     in_is_u8 = (op->in1_dtype == LITENPU_DTYPE_UINT8);
        bool     w_is_u8  = (op->w_dtype == LITENPU_DTYPE_UINT8);
        bool     w_is_4b  = cf_is_w4_dtype(op->w_dtype);
        bool     w_is_u4  = (op->w_dtype == LITENPU_DTYPE_UINT4);
        bool     grp_q    = (op->group_size > 0u);
        int32_t  zx_s8    = (int32_t)(int8_t)(in_is_u8 ? ((uint8_t)op->in1_zp ^ 0x80u) : (uint8_t)op->in1_zp);
        bool     out_is_u8;
        int8_t   zp_s8;
        int16_t  cmin_s;
        int16_t  cmax_s;
        uint32_t nib_bytes;
        uint32_t hdr_b;
        uint32_t oc_stride;

        if ((in_c % groups) != 0u || (out_c % groups) != 0u) {
            return LITENPU_ERR_BOUNDS;
        }
        c_in_g    = in_c / groups;
        c_out_g   = out_c / groups;
        k_per_oc  = kh * kw * c_in_g;
        if (grp_q && !w_is_4b) {
            return LITENPU_ERR_INVALID_ARG;
        }
        nib_bytes = (k_per_oc + 1u) / 2u;
        hdr_b     = grp_q ? (((k_per_oc + op->group_size - 1u) / op->group_size) * 2u) : 0u;
        oc_stride = w_is_4b ? (hdr_b + nib_bytes) : k_per_oc;
        cf_setup_out_quant(op, &out_is_u8, &zp_s8, &cmin_s, &cmax_s);

        for (b = 0u; b < batch; ++b) {
            const uint8_t *src_b = (const uint8_t *)op->in1 + ((size_t)b * in_h * in_w * s_str);
            uint8_t       *dst_b = (uint8_t *)op->out + ((size_t)b * out_h * out_w * d_str);
            uint32_t       oh_i;

            for (oh_i = 0u; oh_i < out_h; ++oh_i) {
                uint32_t ow_i;
                for (ow_i = 0u; ow_i < out_w; ++ow_i) {
                    uint8_t *dpix = dst_b + ((((size_t)oh_i * out_w) + ow_i) * d_str);
                    uint32_t g;

                    for (g = 0u; g < groups; ++g) {
                        uint32_t oc_g;
                        for (oc_g = 0u; oc_g < c_out_g; ++oc_g) {
                            uint32_t                   oc     = g * c_out_g + oc_g;
                            litenpu_channel_epilogue_t epi    = cf_get_epi(op, oc);
                            int32_t                    wzp_ch = (op->asym_w_zp && !grp_q) ? (int32_t)epi.w_zp : 0;
                            const uint8_t             *w_oc   = (const uint8_t *)op->weights + ((size_t)oc * oc_stride);
                            int32_t                    w_sum  = 0;
                            int32_t                    acc    = 0;
                            uint32_t                   k_i;

                            for (k_i = 0u; k_i < k_per_oc; ++k_i) {
                                int32_t w_eff;
                                if (w_is_4b) {
                                    uint8_t pb  = w_oc[hdr_b + (k_i >> 1)];
                                    uint8_t nib = ((k_i & 1u) != 0u) ? (uint8_t)(pb >> 4) : (uint8_t)(pb & 0x0Fu);
                                    int32_t ws4 = cf_decode_nibble_s4(nib, w_is_u4);
                                    if (grp_q) {
                                        uint32_t g_col  = k_i / op->group_size;
                                        uint32_t gm     = 0u;
                                        int32_t  gz     = 0;
                                        cf_decode_group_param_u16(w_oc + ((size_t)g_col * 2u), &gm, &gz);
                                        w_eff = (ws4 - gz) * (int32_t)gm;
                                    } else {
                                        w_eff = ws4 - wzp_ch;
                                    }
                                } else {
                                    uint8_t raw_w = w_oc[k_i];
                                    int32_t ws8   = (int32_t)(int8_t)(w_is_u8 ? (uint8_t)(raw_w ^ 0x80u) : raw_w);
                                    w_eff = ws8 - wzp_ch;
                                }
                                w_sum += w_eff;
                            }
                            acc = (int32_t)((uint32_t)zx_s8 * (uint32_t)w_sum);

                            {
                                uint32_t kh_i;
                                for (kh_i = 0u; kh_i < kh; ++kh_i) {
                                    int32_t th = (int32_t)oh_i + pad_t - (int32_t)(kh_i * dh);
                                    uint32_t ih;
                                    uint32_t kw_i;
                                    if (th < 0 || ((uint32_t)th % sh) != 0u) {
                                        continue;
                                    }
                                    ih = (uint32_t)th / sh;
                                    if (ih >= in_h) {
                                        continue;
                                    }
                                    for (kw_i = 0u; kw_i < kw; ++kw_i) {
                                        int32_t tw = (int32_t)ow_i + pad_l - (int32_t)(kw_i * dw);
                                        uint32_t iw;
                                        const uint8_t *spix;
                                        uint32_t k_tap;
                                        uint32_t ic;
                                        if (tw < 0 || ((uint32_t)tw % sw) != 0u) {
                                            continue;
                                        }
                                        iw = (uint32_t)tw / sw;
                                        if (iw >= in_w) {
                                            continue;
                                        }
                                        spix  = src_b + ((((size_t)ih * in_w) + iw) * s_str) + (g * c_in_g);
                                        k_tap = (kh_i * kw + kw_i) * c_in_g;
                                        for (ic = 0u; ic < c_in_g; ++ic) {
                                            uint32_t k_idx = k_tap + ic;
                                            uint8_t  rx    = spix[ic];
                                            int32_t  xs    = (int32_t)(int8_t)(in_is_u8 ? (uint8_t)(rx ^ 0x80u) : rx);
                                            int32_t  x_zc  = xs - zx_s8;
                                            int32_t  w_eff;
                                            if (w_is_4b) {
                                                uint8_t pb  = w_oc[hdr_b + (k_idx >> 1)];
                                                uint8_t nib = ((k_idx & 1u) != 0u) ? (uint8_t)(pb >> 4) : (uint8_t)(pb & 0x0Fu);
                                                int32_t ws4 = cf_decode_nibble_s4(nib, w_is_u4);
                                                if (grp_q) {
                                                    uint32_t g_col = k_idx / op->group_size;
                                                    uint32_t gm    = 0u;
                                                    int32_t  gz    = 0;
                                                    cf_decode_group_param_u16(w_oc + ((size_t)g_col * 2u), &gm, &gz);
                                                    w_eff = (ws4 - gz) * (int32_t)gm;
                                                } else {
                                                    w_eff = ws4 - wzp_ch;
                                                }
                                            } else {
                                                uint8_t raw_w = w_oc[k_idx];
                                                int32_t ws8   = (int32_t)(int8_t)(w_is_u8 ? (uint8_t)(raw_w ^ 0x80u) : raw_w);
                                                w_eff = ws8 - wzp_ch;
                                            }
                                            acc = (int32_t)((uint32_t)acc + (uint32_t)(x_zc * w_eff));
                                        }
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
                    cf_fill_strided_out_tail(op, dpix, out_c, d_str);
                }
            }
        }
    }
    return LITENPU_OK;
}

static int cf_exec_flatten_reshape(const litenpu_cpu_op_desc_t *op)
{
    uint32_t batch;
    uint32_t oh;
    uint32_t ow;
    uint32_t oc;
    size_t   elem_b;
    size_t   nbytes;

    if (op->in1 == NULL || op->out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (op->in1 == op->out) {
        return LITENPU_OK;
    }
    batch  = (op->batch > 0u) ? op->batch : 1u;
    oh     = (op->out_h > 0u) ? op->out_h : ((op->in_h > 0u) ? op->in_h : 1u);
    ow     = (op->out_w > 0u) ? op->out_w : ((op->in_w > 0u) ? op->in_w : 1u);
    oc     = (op->out_c > 0u) ? op->out_c : op->in_c;
    elem_b = (op->in1_dtype == LITENPU_DTYPE_INT32) ? 4u : 1u;
    nbytes = (size_t)batch * oh * ow * oc * elem_b;
    cf_memcpy(op->out, op->in1, nbytes);
    return LITENPU_OK;
}

static int cf_exec_argmax(const litenpu_cpu_op_desc_t *op)
{
    uint32_t batch;
    uint32_t ih;
    uint32_t iw;
    uint32_t m_rows;
    uint32_t ch;
    uint32_t s_str;
    bool     in_is_u8;
    bool     out_i32;
    uint32_t m;

    if (op->in1 == NULL || op->out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (!cf_is_valid_act_dtype(op->in1_dtype)) {
        return LITENPU_ERR_UNSUPPORTED_DTYPE;
    }

    batch  = (op->batch > 0u) ? op->batch : 1u;
    ih     = (op->in_h > 0u) ? op->in_h : 1u;
    iw     = (op->in_w > 0u) ? op->in_w : 1u;
    m_rows = batch * ih * iw;
    ch     = op->in_c;
    if (ch == 0u) {
        return LITENPU_ERR_BOUNDS;
    }
    s_str = (op->in1_row_stride == 0u) ? ch : op->in1_row_stride;
    if (s_str < ch) {
        return LITENPU_ERR_BOUNDS;
    }

    in_is_u8 = (op->in1_dtype == LITENPU_DTYPE_UINT8);
    out_i32  = (op->out_dtype == LITENPU_DTYPE_INT32) || op->argmax_out_i32;

    for (m = 0u; m < m_rows; ++m) {
        const uint8_t *row      = (const uint8_t *)op->in1 + ((size_t)m * s_str);
        int32_t        best_val = cf_decode_elem(row[0], in_is_u8);
        uint32_t       best_idx = 0u;
        uint32_t       c;
        for (c = 1u; c < ch; ++c) {
            int32_t v = cf_decode_elem(row[c], in_is_u8);
            if (v > best_val) {
                best_val = v;
                best_idx = c;
            }
        }
        if (out_i32) {
            cf_store_le32((uint8_t *)op->out + ((size_t)m * 4u), best_idx);
        } else {
            ((int8_t *)op->out)[m] = (int8_t)((best_idx > 127u) ? 127u : best_idx);
        }
    }
    return LITENPU_OK;
}

static int cf_exec_resize_bilinear(const litenpu_cpu_op_desc_t *op)
{
    uint32_t batch;
    uint32_t in_h;
    uint32_t in_w;
    uint32_t ch;
    uint32_t out_h;
    uint32_t out_w;
    uint32_t s_str;
    uint32_t d_str;
    bool     is_bilinear;
    uint8_t  coord_mode;
    bool     in_is_u8;
    bool     out_is_u8;
    int32_t  out_zp_v;
    bool     do_req;
    litenpu_channel_epilogue_t epi;
    uint32_t b;

    if (op->in1 == NULL || op->out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (!cf_is_valid_act_dtype(op->in1_dtype) || !cf_is_valid_act_dtype(op->out_dtype)) {
        return LITENPU_ERR_UNSUPPORTED_DTYPE;
    }

    batch = (op->batch > 0u) ? op->batch : 1u;
    in_h  = op->in_h;
    in_w  = op->in_w;
    ch    = op->in_c;
    out_h = op->out_h;
    out_w = op->out_w;
    if (in_h == 0u || in_w == 0u || ch == 0u || op->out_c == 0u || op->out_c != ch ||
        out_h == 0u || out_w == 0u) {
        return LITENPU_ERR_BOUNDS;
    }

    s_str = (op->in1_row_stride == 0u) ? ch : op->in1_row_stride;
    d_str = (op->out_row_stride == 0u) ? ch : op->out_row_stride;
    if (s_str < ch || d_str < ch) {
        return LITENPU_ERR_BOUNDS;
    }

    is_bilinear = ((op->resize_mode & (uint8_t)LITENPU_RESIZE_MODE_BILINEAR) != 0u);
    coord_mode  = (uint8_t)(op->resize_mode & (uint8_t)~LITENPU_RESIZE_MODE_BILINEAR);
    in_is_u8    = (op->in1_dtype == LITENPU_DTYPE_UINT8);
    out_is_u8   = (op->out_dtype == LITENPU_DTYPE_UINT8);
    out_zp_v    = out_is_u8 ? (int32_t)(uint8_t)op->out_zp : op->out_zp;
    do_req      = op->resize_requant && (op->epilogue != NULL);
    epi.effective_bias = -(in_is_u8 ? (int32_t)(uint8_t)op->in1_zp : op->in1_zp);
    epi.mult           = 1;
    epi.rshift         = 0u;
    epi.w_zp           = 0;
    epi.reserved[0]    = 0u;
    epi.reserved[1]    = 0u;
    if (do_req) {
        epi = cf_load_epilogue(op->epilogue);
    }

    for (b = 0u; b < batch; ++b) {
        const uint8_t *src_b = (const uint8_t *)op->in1 + ((size_t)b * in_h * in_w * s_str);
        uint8_t       *dst_b = (uint8_t *)op->out + ((size_t)b * out_h * out_w * d_str);
        uint32_t       oh_i;

        for (oh_i = 0u; oh_i < out_h; ++oh_i) {
            uint32_t y_q16 = cf_resize_coord_q16(oh_i, in_h, out_h, coord_mode);
            uint32_t ow_i;

            for (ow_i = 0u; ow_i < out_w; ++ow_i) {
                uint32_t x_q16 = cf_resize_coord_q16(ow_i, in_w, out_w, coord_mode);
                uint8_t *dpix  = dst_b + ((((size_t)oh_i * out_w) + ow_i) * d_str);

                if (is_bilinear) {
                    uint32_t y0   = y_q16 >> 16;
                    uint32_t y1   = ((y0 + 1u) < in_h) ? (y0 + 1u) : (in_h - 1u);
                    int64_t  wy   = (int64_t)(y_q16 & 0xFFFFu);
                    int64_t  w0_y = 65536LL - wy;
                    uint32_t x0   = x_q16 >> 16;
                    uint32_t x1   = ((x0 + 1u) < in_w) ? (x0 + 1u) : (in_w - 1u);
                    int64_t  wx   = (int64_t)(x_q16 & 0xFFFFu);
                    int64_t  w0_x = 65536LL - wx;
                    const uint8_t *p00 = src_b + ((((size_t)y0 * in_w) + x0) * s_str);
                    const uint8_t *p01 = src_b + ((((size_t)y0 * in_w) + x1) * s_str);
                    const uint8_t *p10 = src_b + ((((size_t)y1 * in_w) + x0) * s_str);
                    const uint8_t *p11 = src_b + ((((size_t)y1 * in_w) + x1) * s_str);
                    uint32_t c;

                    for (c = 0u; c < ch; ++c) {
                        int64_t v00  = (int64_t)cf_decode_elem(p00[c], in_is_u8);
                        int64_t v01  = (int64_t)cf_decode_elem(p01[c], in_is_u8);
                        int64_t v10  = (int64_t)cf_decode_elem(p10[c], in_is_u8);
                        int64_t v11  = (int64_t)cf_decode_elem(p11[c], in_is_u8);
                        int64_t row0 = (((v00 * w0_x) + (v01 * wx)) + 32768LL) >> 16;
                        int64_t row1 = (((v10 * w0_x) + (v11 * wx)) + 32768LL) >> 16;
                        int64_t outv = (((row0 * w0_y) + (row1 * wy)) + 32768LL) >> 16;
                        if (do_req) {
                            dpix[c] = cf_requantize_to_byte(
                                (int32_t)outv, epi.effective_bias, epi.mult, epi.rshift,
                                out_zp_v, op->clamp_min, op->clamp_max);
                        } else {
                            if (outv < (int64_t)op->clamp_min) {
                                outv = (int64_t)op->clamp_min;
                            }
                            if (outv > (int64_t)op->clamp_max) {
                                outv = (int64_t)op->clamp_max;
                            }
                            dpix[c] = (uint8_t)(int32_t)outv;
                        }
                    }
                } else {
                    uint32_t yi = (coord_mode == (uint8_t)LITENPU_RESIZE_COORD_ASYMMETRIC)
                        ? (y_q16 >> 16)
                        : ((y_q16 + 32768u) >> 16);
                    uint32_t xi = (coord_mode == (uint8_t)LITENPU_RESIZE_COORD_ASYMMETRIC)
                        ? (x_q16 >> 16)
                        : ((x_q16 + 32768u) >> 16);
                    const uint8_t *spix;
                    uint32_t c;
                    if (yi >= in_h) {
                        yi = in_h - 1u;
                    }
                    if (xi >= in_w) {
                        xi = in_w - 1u;
                    }
                    spix = src_b + ((((size_t)yi * in_w) + xi) * s_str);
                    for (c = 0u; c < ch; ++c) {
                        int32_t v = cf_decode_elem(spix[c], in_is_u8);
                        if (do_req) {
                            dpix[c] = cf_requantize_to_byte(
                                v, epi.effective_bias, epi.mult, epi.rshift,
                                out_zp_v, op->clamp_min, op->clamp_max);
                        } else {
                            if (v < op->clamp_min) {
                                v = op->clamp_min;
                            }
                            if (v > op->clamp_max) {
                                v = op->clamp_max;
                            }
                            dpix[c] = (uint8_t)v;
                        }
                    }
                }
            }
        }
    }
    return LITENPU_OK;
}

static int cf_exec_depth_to_space(const litenpu_cpu_op_desc_t *op)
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
    uint32_t bs;
    bool     is_crd;
    bool     is_s2d;
    uint32_t b;

    if (op->in1 == NULL || op->out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }

    batch  = (op->batch > 0u) ? op->batch : 1u;
    in_h   = op->in_h;
    in_w   = op->in_w;
    in_c   = op->in_c;
    out_h  = op->out_h;
    out_w  = op->out_w;
    out_c  = op->out_c;
    bs     = (op->blocksize > 0u) ? (uint32_t)op->blocksize : ((op->aux_param > 0u) ? op->aux_param : 1u);
    is_crd = ((op->d2s_flags & (uint8_t)LITENPU_D2S_FLAG_CRD) != 0u);
    is_s2d = ((op->d2s_flags & (uint8_t)LITENPU_D2S_FLAG_S2D) != 0u);
    if (in_h == 0u || in_w == 0u || in_c == 0u || out_h == 0u || out_w == 0u || out_c == 0u || bs == 0u) {
        return LITENPU_ERR_BOUNDS;
    }

    s_str = (op->in1_row_stride == 0u) ? in_c : op->in1_row_stride;
    d_str = (op->out_row_stride == 0u) ? out_c : op->out_row_stride;
    if (s_str < in_c || d_str < out_c) {
        return LITENPU_ERR_BOUNDS;
    }

    if (is_s2d) {
        if ((in_h % bs) != 0u || (in_w % bs) != 0u ||
            out_h != (in_h / bs) || out_w != (in_w / bs) || out_c != (in_c * bs * bs)) {
            return LITENPU_ERR_BOUNDS;
        }
        for (b = 0u; b < batch; ++b) {
            const uint8_t *src_b = (const uint8_t *)op->in1 + ((size_t)b * in_h * in_w * s_str);
            uint8_t       *dst_b = (uint8_t *)op->out + ((size_t)b * out_h * out_w * d_str);
            uint32_t       oh_i;
            for (oh_i = 0u; oh_i < out_h; ++oh_i) {
                uint32_t ow_i;
                for (ow_i = 0u; ow_i < out_w; ++ow_i) {
                    uint8_t *dpix = dst_b + ((((size_t)oh_i * out_w) + ow_i) * d_str);
                    uint32_t rh;
                    for (rh = 0u; rh < bs; ++rh) {
                        uint32_t ih = oh_i * bs + rh;
                        uint32_t rw;
                        for (rw = 0u; rw < bs; ++rw) {
                            uint32_t       iw   = ow_i * bs + rw;
                            const uint8_t *spix = src_b + ((((size_t)ih * in_w) + iw) * s_str);
                            cf_memcpy(dpix + ((size_t)(rh * bs + rw) * in_c), spix, (size_t)in_c);
                        }
                    }
                }
            }
        }
        return LITENPU_OK;
    }

    if ((in_c % (bs * bs)) != 0u ||
        out_h != (in_h * bs) || out_w != (in_w * bs) || out_c != (in_c / (bs * bs))) {
        return LITENPU_ERR_BOUNDS;
    }
    for (b = 0u; b < batch; ++b) {
        const uint8_t *src_b = (const uint8_t *)op->in1 + ((size_t)b * in_h * in_w * s_str);
        uint8_t       *dst_b = (uint8_t *)op->out + ((size_t)b * out_h * out_w * d_str);
        uint32_t       ih;
        for (ih = 0u; ih < in_h; ++ih) {
            uint32_t iw;
            for (iw = 0u; iw < in_w; ++iw) {
                const uint8_t *spix = src_b + ((((size_t)ih * in_w) + iw) * s_str);
                uint32_t       rh;
                for (rh = 0u; rh < bs; ++rh) {
                    uint32_t oh_i = ih * bs + rh;
                    uint32_t rw;
                    for (rw = 0u; rw < bs; ++rw) {
                        uint32_t ow_i = iw * bs + rw;
                        uint8_t *dpix = dst_b + ((((size_t)oh_i * out_w) + ow_i) * d_str);
                        uint32_t c;
                        for (c = 0u; c < out_c; ++c) {
                            uint32_t sc = is_crd
                                ? (((c * bs + rh) * bs) + rw)
                                : ((((rh * bs + rw) * out_c) + c));
                            dpix[c] = spix[sc];
                        }
                    }
                }
            }
        }
    }
    return LITENPU_OK;
}

static int cf_exec_groupnorm(const litenpu_cpu_op_desc_t *op)
{
    uint32_t       batch;
    uint32_t       in_h;
    uint32_t       in_w;
    uint32_t       in_c;
    uint32_t       hw;
    uint32_t       s_str;
    uint32_t       d_str;
    uint32_t       g_cnt;
    uint32_t       c_per_g;
    uint64_t       n_elems;
    bool           in_is_u8;
    bool           out_is_u8;
    int32_t        in_zp_v;
    int32_t        out_zp_v;
    const uint8_t *p_gn;
    uint32_t       raw_eps;
    uint32_t       eff_eps;
    const uint8_t *gb_base;
    uint32_t       b;

    p_gn = (const uint8_t *)((op->groupnorm_params != NULL) ? op->groupnorm_params : op->weights);
    if (op->in1 == NULL || op->out == NULL || p_gn == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (!cf_is_valid_act_dtype(op->in1_dtype) || !cf_is_valid_act_dtype(op->out_dtype)) {
        return LITENPU_ERR_UNSUPPORTED_DTYPE;
    }

    batch = (op->batch > 0u) ? op->batch : 1u;
    in_h  = (op->in_h > 0u) ? op->in_h : 1u;
    in_w  = (op->in_w > 0u) ? op->in_w : 1u;
    in_c  = (op->in_c > 0u) ? op->in_c : op->out_c;
    g_cnt = (op->num_groups > 0u) ? (uint32_t)op->num_groups : ((op->aux_param > 0u) ? op->aux_param : 1u);
    if (in_c == 0u || (op->out_c != 0u && op->out_c != in_c) || (in_c % g_cnt) != 0u) {
        return LITENPU_ERR_BOUNDS;
    }

    hw      = in_h * in_w;
    c_per_g = in_c / g_cnt;
    n_elems = (uint64_t)hw * (uint64_t)c_per_g;
    if (n_elems == 0u) {
        return LITENPU_ERR_BOUNDS;
    }

    s_str = (op->in1_row_stride == 0u) ? in_c : op->in1_row_stride;
    d_str = (op->out_row_stride == 0u) ? in_c : op->out_row_stride;
    if (s_str < in_c || d_str < in_c) {
        return LITENPU_ERR_BOUNDS;
    }

    in_is_u8  = (op->in1_dtype == LITENPU_DTYPE_UINT8);
    out_is_u8 = (op->out_dtype == LITENPU_DTYPE_UINT8);
    in_zp_v   = in_is_u8  ? (int32_t)(uint8_t)op->in1_zp : op->in1_zp;
    out_zp_v  = out_is_u8 ? (int32_t)(uint8_t)op->out_zp : op->out_zp;
    raw_eps   = cf_load_le32(p_gn + 0u);
    eff_eps   = (raw_eps == 0u) ? 1u : raw_eps;
    gb_base   = p_gn + 16u;

    for (b = 0u; b < batch; ++b) {
        const uint8_t *src_b = (const uint8_t *)op->in1 + ((size_t)b * hw * s_str);
        uint8_t       *dst_b = (uint8_t *)op->out + ((size_t)b * hw * d_str);
        uint32_t       g;

        for (g = 0u; g < g_cnt; ++g) {
            uint32_t c0      = g * c_per_g;
            uint32_t c1      = c0 + c_per_g;
            int64_t  sum_d   = 0;
            int64_t  num_m;
            uint64_t abs_m;
            uint64_t q_m;
            int64_t  mean_q8;
            uint64_t sum_sq  = 0u;
            uint64_t var_q16;
            uint64_t std_q16;
            uint64_t inv_std_q20;
            uint32_t p;

            for (p = 0u; p < hw; ++p) {
                const uint8_t *srow = src_b + ((size_t)p * s_str);
                uint32_t       c;
                for (c = c0; c < c1; ++c) {
                    sum_d += (int64_t)(cf_decode_elem(srow[c], in_is_u8) - in_zp_v);
                }
            }
            num_m   = sum_d * 256LL;
            abs_m   = (num_m >= 0) ? (uint64_t)num_m : (uint64_t)(-num_m);
            q_m     = cf_udiv64(abs_m + (n_elems >> 1), n_elems, NULL);
            mean_q8 = (num_m >= 0) ? (int64_t)q_m : -(int64_t)q_m;

            for (p = 0u; p < hw; ++p) {
                const uint8_t *srow = src_b + ((size_t)p * s_str);
                uint32_t       c;
                for (c = c0; c < c1; ++c) {
                    int64_t  d_c      = (int64_t)(cf_decode_elem(srow[c], in_is_u8) - in_zp_v);
                    int64_t  diff_q8  = (d_c * 256LL) - mean_q8;
                    uint64_t abs_diff = (diff_q8 < 0) ? (uint64_t)(-diff_q8) : (uint64_t)diff_q8;
                    sum_sq += abs_diff * abs_diff;
                }
            }

            var_q16 = cf_udiv64(sum_sq + (n_elems >> 1), n_elems, NULL) + (uint64_t)eff_eps;
            std_q16 = cf_isqrt_u64(var_q16 << 16);
            if (std_q16 == 0u) {
                std_q16 = 1u;
            }
            inv_std_q20 = cf_udiv64((1ULL << 36) + (std_q16 >> 1), std_q16, NULL);

            for (p = 0u; p < hw; ++p) {
                const uint8_t *srow = src_b + ((size_t)p * s_str);
                uint8_t       *drow = dst_b + ((size_t)p * d_str);
                uint32_t       c;
                for (c = c0; c < c1; ++c) {
                    int64_t gamma_q16 = (int64_t)(int32_t)cf_load_le32(gb_base + ((size_t)c * 8u));
                    int64_t beta_q16  = (int64_t)(int32_t)cf_load_le32(gb_base + ((size_t)c * 8u) + 4u);
                    int64_t d_c       = (int64_t)(cf_decode_elem(srow[c], in_is_u8) - in_zp_v);
                    int64_t diff_q8   = (d_c * 256LL) - mean_q8;
                    int64_t prod_norm = diff_q8 * (int64_t)inv_std_q20;
                    int64_t norm_q16  = (prod_norm + (1LL << 11)) >> 12;
                    int64_t acc_q32   = (norm_q16 * gamma_q16) + (beta_q16 * 65536LL);
                    int64_t q_sc      = ((acc_q32 + (1LL << 31)) >> 32) + (int64_t)out_zp_v;
                    if (q_sc < (int64_t)op->clamp_min) {
                        q_sc = (int64_t)op->clamp_min;
                    }
                    if (q_sc > (int64_t)op->clamp_max) {
                        q_sc = (int64_t)op->clamp_max;
                    }
                    drow[c] = (uint8_t)(int32_t)q_sc;
                }
            }
        }
    }
    return LITENPU_OK;
}

static int cf_exec_reduce_op(const litenpu_cpu_op_desc_t *op)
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
    uint8_t  rmode;
    uint8_t  amask;
    bool     ax_h;
    bool     ax_w;
    bool     ax_c;
    bool     in_is_u8;
    bool     out_is_u8;
    int32_t  out_zp_v;
    uint64_t count;
    litenpu_channel_epilogue_t epi;
    uint32_t b;

    if (op->in1 == NULL || op->out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (!cf_is_valid_act_dtype(op->in1_dtype) || !cf_is_valid_act_dtype(op->out_dtype)) {
        return LITENPU_ERR_UNSUPPORTED_DTYPE;
    }

    batch = (op->batch > 0u) ? op->batch : 1u;
    in_h  = (op->in_h > 0u) ? op->in_h : 1u;
    in_w  = (op->in_w > 0u) ? op->in_w : 1u;
    in_c  = op->in_c;
    out_h = (op->out_h > 0u) ? op->out_h : 1u;
    out_w = (op->out_w > 0u) ? op->out_w : 1u;
    out_c = op->out_c;
    if (in_c == 0u || out_c == 0u) {
        return LITENPU_ERR_BOUNDS;
    }

    s_str = (op->in1_row_stride == 0u) ? in_c : op->in1_row_stride;
    d_str = (op->out_row_stride == 0u) ? out_c : op->out_row_stride;
    if (s_str < in_c || d_str < out_c) {
        return LITENPU_ERR_BOUNDS;
    }

    rmode = op->reduce_mode;
    amask = op->reduce_axis_mask;
    ax_h  = ((amask & 1u) != 0u);
    ax_w  = ((amask & 2u) != 0u);
    ax_c  = ((amask & 4u) != 0u);
    count = (uint64_t)(ax_h ? in_h : 1u) * (uint64_t)(ax_w ? in_w : 1u) * (uint64_t)(ax_c ? in_c : 1u);

    in_is_u8  = (op->in1_dtype == LITENPU_DTYPE_UINT8);
    out_is_u8 = (op->out_dtype == LITENPU_DTYPE_UINT8);
    out_zp_v  = out_is_u8 ? (int32_t)(uint8_t)op->out_zp : op->out_zp;
    if (op->epilogue != NULL) {
        epi = cf_load_epilogue(op->epilogue);
    } else {
        int32_t in_zp_v = in_is_u8 ? (int32_t)(uint8_t)op->in1_zp : op->in1_zp;
        epi.effective_bias = (rmode == (uint8_t)LITENPU_REDUCE_MODE_MEAN || rmode == (uint8_t)LITENPU_REDUCE_MODE_SUM)
            ? -(int32_t)((int64_t)count * (int64_t)in_zp_v)
            : -in_zp_v;
        epi.mult        = 1;
        epi.rshift      = 0u;
        epi.w_zp        = 0;
        epi.reserved[0] = 0u;
        epi.reserved[1] = 0u;
    }

    for (b = 0u; b < batch; ++b) {
        const uint8_t *src_b = (const uint8_t *)op->in1 + ((size_t)b * in_h * in_w * s_str);
        uint8_t       *dst_b = (uint8_t *)op->out + ((size_t)b * out_h * out_w * d_str);
        uint32_t       oh_i;

        for (oh_i = 0u; oh_i < out_h; ++oh_i) {
            uint32_t h_s = ax_h ? 0u : oh_i;
            uint32_t h_e = ax_h ? in_h : (oh_i + 1u);
            uint32_t ow_i;

            for (ow_i = 0u; ow_i < out_w; ++ow_i) {
                uint32_t w_s  = ax_w ? 0u : ow_i;
                uint32_t w_e  = ax_w ? in_w : (ow_i + 1u);
                uint8_t *dpix = dst_b + ((((size_t)oh_i * out_w) + ow_i) * d_str);
                uint32_t oc_i;

                for (oc_i = 0u; oc_i < out_c; ++oc_i) {
                    uint32_t c_s   = ax_c ? 0u : oc_i;
                    uint32_t c_e   = ax_c ? in_c : (oc_i + 1u);
                    int64_t  val   = (rmode == (uint8_t)LITENPU_REDUCE_MODE_MAX)
                        ? -2147483647LL
                        : ((rmode == (uint8_t)LITENPU_REDUCE_MODE_MIN) ? 2147483647LL : 0LL);
                    uint32_t h_i;

                    for (h_i = h_s; h_i < h_e; ++h_i) {
                        uint32_t w_i;
                        for (w_i = w_s; w_i < w_e; ++w_i) {
                            const uint8_t *spix = src_b + ((((size_t)h_i * in_w) + w_i) * s_str);
                            uint32_t       c_i;
                            for (c_i = c_s; c_i < c_e; ++c_i) {
                                int64_t v = (int64_t)cf_decode_elem(spix[c_i], in_is_u8);
                                if (rmode == (uint8_t)LITENPU_REDUCE_MODE_MAX) {
                                    if (v > val) {
                                        val = v;
                                    }
                                } else if (rmode == (uint8_t)LITENPU_REDUCE_MODE_MIN) {
                                    if (v < val) {
                                        val = v;
                                    }
                                } else {
                                    val += v;
                                }
                            }
                        }
                    }

                    {
                        int64_t acc    = val + (int64_t)epi.effective_bias;
                        uint8_t sh     = (epi.rshift > 62u) ? 0u : epi.rshift;
                        int64_t prod   = (epi.rshift > 62u) ? 0 : (acc * (int64_t)epi.mult);
                        int64_t nudged = (sh > 0u) ? (prod + ((int64_t)1 << (sh - 1u))) : prod;
                        int64_t scaled = ((sh > 0u) ? (nudged >> sh) : nudged) + (int64_t)out_zp_v;
                        if (scaled < (int64_t)op->clamp_min) {
                            scaled = (int64_t)op->clamp_min;
                        }
                        if (scaled > (int64_t)op->clamp_max) {
                            scaled = (int64_t)op->clamp_max;
                        }
                        dpix[oc_i] = (uint8_t)(int32_t)scaled;
                    }
                }
            }
        }
    }
    return LITENPU_OK;
}

static size_t cf_where_elem_offset(
    uint32_t h,
    uint32_t w,
    uint32_t c,
    uint32_t out_w,
    uint32_t bcode,
    uint32_t row_str,
    uint32_t elem_b)
{
    if (bcode == 1u) {
        return (size_t)c * elem_b;
    }
    if (bcode == 2u) {
        return (((size_t)h * out_w) + w) * row_str;
    }
    if (bcode == 3u) {
        return 0u;
    }
    return ((((size_t)h * out_w) + w) * row_str) + ((size_t)c * elem_b);
}

static int cf_exec_where_select(const litenpu_cpu_op_desc_t *op)
{
    uint32_t       batch;
    uint32_t       out_h;
    uint32_t       out_w;
    uint32_t       out_c;
    uint8_t        sflags;
    uint16_t       bmask;
    uint32_t       cond_bcast;
    uint32_t       x_bcast;
    uint32_t       y_bcast;
    bool           cond_i32;
    bool           x_scalar;
    bool           y_scalar;
    uint32_t       cond_eb;
    uint32_t       cond_c;
    uint32_t       c_str;
    uint32_t       x_c;
    uint32_t       x_str;
    uint32_t       y_c;
    uint32_t       y_str;
    uint32_t       d_str;
    const uint8_t *cond_p;
    const uint8_t *x_p;
    const uint8_t *y_p;
    uint32_t       h;

    if (op->in1 == NULL || op->out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    sflags   = op->where_sflags;
    x_scalar = ((sflags & 1u) != 0u);
    y_scalar = ((sflags & 2u) != 0u);
    cond_i32 = ((sflags & 4u) != 0u);
    if ((!x_scalar && op->in2 == NULL) || (!y_scalar && op->where_y == NULL)) {
        return LITENPU_ERR_NULL_PTR;
    }

    batch = (op->batch > 0u) ? op->batch : 1u;
    out_h = (op->out_h > 0u) ? op->out_h : 1u;
    out_w = (op->out_w > 0u) ? op->out_w : 1u;
    out_c = op->out_c;
    if (out_c == 0u) {
        return LITENPU_ERR_BOUNDS;
    }

    bmask      = op->where_bcast_mask;
    cond_bcast = (uint32_t)(bmask & 0x3u);
    x_bcast    = (uint32_t)((bmask >> 2) & 0x3u);
    y_bcast    = (uint32_t)((bmask >> 4) & 0x3u);

    cond_eb = cond_i32 ? 4u : 1u;
    cond_c  = (cond_bcast == 2u || cond_bcast == 3u) ? 1u : out_c;
    c_str   = (op->in1_row_stride > (cond_c * cond_eb)) ? op->in1_row_stride : (cond_c * cond_eb);

    x_c     = (x_bcast == 2u || x_bcast == 3u) ? 1u : out_c;
    x_str   = (op->in2_row_stride > 0u) ? op->in2_row_stride : x_c;
    y_c     = (y_bcast == 2u || y_bcast == 3u) ? 1u : out_c;
    y_str   = (op->where_y_row_stride > 0u) ? op->where_y_row_stride : y_c;
    d_str   = (op->out_row_stride > 0u) ? op->out_row_stride : out_c;
    if (d_str < out_c) {
        return LITENPU_ERR_BOUNDS;
    }

    cond_p = (const uint8_t *)op->in1;
    x_p    = (const uint8_t *)op->in2;
    y_p    = (const uint8_t *)op->where_y;

    for (h = 0u; h < (batch * out_h); ++h) {
        uint32_t ow_i;
        for (ow_i = 0u; ow_i < out_w; ++ow_i) {
            uint8_t *dpix = (uint8_t *)op->out + ((((size_t)h * out_w) + ow_i) * d_str);
            uint32_t c;
            for (c = 0u; c < out_c; ++c) {
                size_t coff = cf_where_elem_offset(h, ow_i, c, out_w, cond_bcast, c_str, cond_eb);
                bool   pick_x = cond_i32 ? (cf_load_le32(cond_p + coff) != 0u) : (cond_p[coff] != 0u);
                if (pick_x) {
                    uint8_t xv;
                    if (x_scalar) {
                        xv = op->where_x_scalar_b;
                    } else {
                        size_t xoff = cf_where_elem_offset(h, ow_i, c, out_w, x_bcast, x_str, 1u);
                        xv = x_p[xoff];
                        if (op->lut256 != NULL) {
                            xv = op->lut256[xv];
                        }
                    }
                    dpix[c] = xv;
                } else {
                    uint8_t yv;
                    if (y_scalar) {
                        yv = op->where_y_scalar_b;
                    } else {
                        size_t yoff = cf_where_elem_offset(h, ow_i, c, out_w, y_bcast, y_str, 1u);
                        yv = y_p[yoff];
                        if (op->where_y_lut256 != NULL) {
                            yv = op->where_y_lut256[yv];
                        }
                    }
                    dpix[c] = yv;
                }
            }
        }
    }
    return LITENPU_OK;
}

static int cf_exec_prelu(const litenpu_cpu_op_desc_t *op)
{
    uint32_t       batch;
    uint32_t       oh;
    uint32_t       ow;
    uint32_t       m_rows;
    uint32_t       ch;
    uint32_t       s_str;
    uint32_t       d_str;
    bool           in_is_u8;
    bool           out_is_u8;
    int64_t        eff_in_zp;
    int64_t        out_zp_v;
    int64_t        pos_mult;
    uint8_t        pos_rsh;
    int64_t        rnd_pos;
    const uint8_t *slopes_raw;
    uint32_t       m;

    slopes_raw = (const uint8_t *)((op->prelu_slopes_q16 != NULL) ? (const void *)op->prelu_slopes_q16 : op->weights);
    if (op->in1 == NULL || op->out == NULL || slopes_raw == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (!cf_is_valid_act_dtype(op->in1_dtype) || !cf_is_valid_act_dtype(op->out_dtype)) {
        return LITENPU_ERR_UNSUPPORTED_DTYPE;
    }

    batch  = (op->batch > 0u) ? op->batch : 1u;
    oh     = (op->out_h > 0u) ? op->out_h : ((op->in_h > 0u) ? op->in_h : 1u);
    ow     = (op->out_w > 0u) ? op->out_w : ((op->in_w > 0u) ? op->in_w : 1u);
    m_rows = batch * oh * ow;
    ch     = (op->out_c > 0u) ? op->out_c : op->in_c;
    if (ch == 0u || (op->in_c != 0u && op->in_c != ch)) {
        return LITENPU_ERR_BOUNDS;
    }

    s_str = (op->in1_row_stride == 0u) ? ch : op->in1_row_stride;
    d_str = (op->out_row_stride == 0u) ? ch : op->out_row_stride;
    if (s_str < ch || d_str < ch) {
        return LITENPU_ERR_BOUNDS;
    }

    in_is_u8  = (op->in1_dtype == LITENPU_DTYPE_UINT8);
    out_is_u8 = (op->out_dtype == LITENPU_DTYPE_UINT8);
    out_zp_v  = (int64_t)(out_is_u8 ? (int32_t)(uint8_t)op->out_zp : op->out_zp);
    if (op->epilogue != NULL) {
        litenpu_channel_epilogue_t rec = cf_load_epilogue(op->epilogue);
        eff_in_zp = -(int64_t)rec.effective_bias;
        pos_mult  = (int64_t)rec.mult;
        pos_rsh   = rec.rshift;
    } else {
        eff_in_zp = (int64_t)(in_is_u8 ? (int32_t)(uint8_t)op->in1_zp : op->in1_zp);
        pos_mult  = 1;
        pos_rsh   = 0u;
    }
    rnd_pos = (pos_rsh > 0u) ? ((int64_t)1 << (pos_rsh - 1u)) : 0;

    for (m = 0u; m < m_rows; ++m) {
        const uint8_t *srow = (const uint8_t *)op->in1 + ((size_t)m * s_str);
        uint8_t       *drow = (uint8_t *)op->out + ((size_t)m * d_str);
        uint32_t       c;
        for (c = 0u; c < ch; ++c) {
            int64_t d = (int64_t)cf_decode_elem(srow[c], in_is_u8) - eff_in_zp;
            int64_t q_val;
            if (d >= 0) {
                int64_t prod = d * pos_mult;
                q_val = ((pos_rsh > 0u) ? ((prod + rnd_pos) >> pos_rsh) : prod) + out_zp_v;
            } else {
                int64_t sl_q16 = (int64_t)(int32_t)cf_load_le32(slopes_raw + ((size_t)c * 4u));
                if (pos_rsh <= 46u) {
                    uint8_t rsh_neg = (uint8_t)(pos_rsh + 16u);
                    int64_t rnd_neg = (rsh_neg > 0u) ? ((int64_t)1 << (rsh_neg - 1u)) : 0;
                    int64_t prod    = (d * sl_q16) * pos_mult;
                    q_val = ((rsh_neg > 0u) ? ((prod + rnd_neg) >> rsh_neg) : prod) + out_zp_v;
                } else {
                    int64_t d_sl = ((d * sl_q16) + 32768LL) >> 16;
                    int64_t prod = d_sl * pos_mult;
                    q_val = ((pos_rsh > 0u) ? ((prod + rnd_pos) >> pos_rsh) : prod) + out_zp_v;
                }
            }
            if (q_val < (int64_t)op->clamp_min) {
                q_val = (int64_t)op->clamp_min;
            }
            if (q_val > (int64_t)op->clamp_max) {
                q_val = (int64_t)op->clamp_max;
            }
            drow[c] = (uint8_t)(int32_t)q_val;
        }
    }
    return LITENPU_OK;
}

/* Public Operator Fallback & Package Layer Dispatchers ------------------------------------------- */

int litenpu_cpu_pad_2d(
    uint32_t    m_rows,
    uint32_t    k_cols,
    uint32_t    src_row_stride,
    uint32_t    m_padded,
    uint32_t    k_padded,
    uint8_t     pad_byte,
    const void *src,
    void       *dst)
{
    uint32_t eff_s_str;
    uint32_t k_tail;
    uint32_t m;

    if (src == NULL || dst == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (m_padded < m_rows || k_padded < k_cols) {
        return LITENPU_ERR_BOUNDS;
    }
    eff_s_str = (src_row_stride == 0u) ? k_cols : src_row_stride;
    k_tail    = k_padded - k_cols;

    for (m = 0u; m < m_rows; ++m) {
        const uint8_t *srow = (const uint8_t *)src + ((size_t)m * eff_s_str);
        uint8_t       *drow = (uint8_t *)dst + ((size_t)m * k_padded);
        if (k_cols > 0u) {
            cf_memcpy(drow, srow, (size_t)k_cols);
        }
        if (k_tail > 0u) {
            cf_memset(drow + k_cols, pad_byte, (size_t)k_tail);
        }
    }
    if (m_padded > m_rows && k_padded > 0u) {
        cf_memset((uint8_t *)dst + ((size_t)m_rows * k_padded), pad_byte, (size_t)(m_padded - m_rows) * k_padded);
    }
    return LITENPU_OK;
}

static void cf_pkg_unpack_kernel_5b(
    const litenpu_layer_desc_t *layer,
    uint32_t                   *kh_out,
    uint32_t                   *kw_out,
    uint32_t                   *sh_out,
    uint32_t                   *sw_out)
{
    uint16_t kp = layer->kernel_packed;
    bool ext5 = (layer->op_type == (uint8_t)LITENPU_OP_CONV2D ||
                 layer->op_type == (uint8_t)LITENPU_OP_DEPTHWISE_CONV2D ||
                 layer->op_type == (uint8_t)LITENPU_OP_MAXPOOL2D ||
                 layer->op_type == (uint8_t)LITENPU_OP_AVGPOOL2D);
    uint8_t  r1 = ext5 ? layer->reserved1 : 0u;
    uint32_t kh = (uint32_t)((kp >> 12) & 0x0Fu) | (((r1 & 0x80u) != 0u) ? 0x10u : 0u);
    uint32_t kw = (uint32_t)((kp >> 8)  & 0x0Fu) | (((r1 & 0x40u) != 0u) ? 0x10u : 0u);
    uint32_t sh = (uint32_t)((kp >> 4)  & 0x0Fu) | (((r1 & 0x20u) != 0u) ? 0x10u : 0u);
    uint32_t sw = (uint32_t)(kp         & 0x0Fu) | (((r1 & 0x10u) != 0u) ? 0x10u : 0u);
    *kh_out = kh;
    *kw_out = kw;
    *sh_out = (sh == 0u) ? 1u : sh;
    *sw_out = (sw == 0u) ? 1u : sw;
}

int litenpu_cpu_im2col_nhwc(
    const litenpu_layer_desc_t *layer,
    const void                 *src,
    uint32_t                    src_c_stride,
    uint32_t                    group_idx,
    uint32_t                    num_groups,
    void                       *dst)
{
    uint32_t kh = 0u, kw = 0u, sh = 0u, sw = 0u;
    uint32_t groups;
    uint32_t dh;
    uint32_t dw;
    uint32_t eff_s_str;
    uint32_t c_in_g;
    uint32_t c_grp_off;
    uint8_t  zp_b;
    uint8_t  k_pad_b;
    int32_t  pad_t;
    int32_t  pad_l;
    int32_t  in_h;
    int32_t  in_w;
    uint32_t out_h;
    uint32_t out_w;
    uint32_t m_rows;
    uint32_t k_cols;
    uint32_t m_padded;
    uint32_t k_padded;
    uint32_t k_tail;
    size_t   src_row_str;
    uint32_t oh;

    if (layer == NULL || src == NULL || dst == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    cf_pkg_unpack_kernel_5b(layer, &kh, &kw, &sh, &sw);
    if (kh == 0u || kw == 0u || sh == 0u || sw == 0u) {
        return LITENPU_ERR_BOUNDS;
    }
    groups = (num_groups == 0u) ? 1u : num_groups;
    if (group_idx >= groups || layer->in_c == 0u || (layer->in_c % groups) != 0u) {
        return LITENPU_ERR_BOUNDS;
    }
    dh = (uint32_t)((layer->reserved0 >> 4) & 0x0Fu);
    dw = (uint32_t)(layer->reserved0 & 0x0Fu);
    if (dh == 0u) {
        dh = 1u;
    }
    if (dw == 0u) {
        dw = 1u;
    }

    eff_s_str = (src_c_stride == 0u) ? (uint32_t)layer->in_c : src_c_stride;
    c_in_g    = (uint32_t)layer->in_c / groups;
    c_grp_off = group_idx * c_in_g;
    zp_b      = (uint8_t)layer->in_zp;
    k_pad_b   = (((layer->flags & (LITENPU_LAYER_FLAG_ASYM_WEIGHT_ZP | LITENPU_LAYER_FLAG_GROUP_QUANT)) != 0u) ||
                 (layer->in_dtype == (uint8_t)LITENPU_DTYPE_UINT8))
        ? zp_b
        : 0u;

    if (kh == 1u && kw == 1u && sh == 1u && sw == 1u && dh == 1u && dw == 1u &&
        layer->pads_packed == 0u && layer->out_h == layer->in_h && layer->out_w == layer->in_w) {
        return litenpu_cpu_pad_2d(
            (uint32_t)layer->out_h * (uint32_t)layer->out_w,
            c_in_g, eff_s_str, layer->m_padded, layer->k_padded, k_pad_b,
            (const uint8_t *)src + c_grp_off, dst);
    }

    pad_t    = (int32_t)((layer->pads_packed >> 24) & 0xFFu);
    pad_l    = (int32_t)((layer->pads_packed >> 16) & 0xFFu);
    in_h     = (int32_t)layer->in_h;
    in_w     = (int32_t)layer->in_w;
    out_h    = (uint32_t)layer->out_h;
    out_w    = (uint32_t)layer->out_w;
    m_rows   = out_h * out_w;
    k_cols   = kh * kw * c_in_g;
    m_padded = (uint32_t)layer->m_padded;
    k_padded = (uint32_t)layer->k_padded;
    if (m_padded < m_rows || k_padded < k_cols) {
        return LITENPU_ERR_BOUNDS;
    }

    k_tail      = k_padded - k_cols;
    src_row_str = (size_t)layer->in_w * eff_s_str;
    for (oh = 0u; oh < out_h; ++oh) {
        int32_t  ih0 = (int32_t)(oh * sh) - pad_t;
        uint32_t ow;
        for (ow = 0u; ow < out_w; ++ow) {
            uint32_t m       = oh * out_w + ow;
            uint8_t *dst_row = (uint8_t *)dst + ((size_t)m * k_padded);
            int32_t  iw0     = (int32_t)(ow * sw) - pad_l;
            size_t   col_off = 0u;
            uint32_t r;

            for (r = 0u; r < kh; ++r) {
                int32_t ih = ih0 + (int32_t)(r * dh);
                if (ih < 0 || ih >= in_h) {
                    cf_memset(dst_row + col_off, zp_b, (size_t)kw * c_in_g);
                    col_off += (size_t)kw * c_in_g;
                } else {
                    const uint8_t *src_h = (const uint8_t *)src + ((size_t)(uint32_t)ih * src_row_str) + c_grp_off;
                    uint32_t s;
                    for (s = 0u; s < kw; ++s) {
                        int32_t iw = iw0 + (int32_t)(s * dw);
                        if (iw < 0 || iw >= in_w) {
                            cf_memset(dst_row + col_off, zp_b, (size_t)c_in_g);
                        } else {
                            const uint8_t *pix = src_h + ((size_t)(uint32_t)iw * eff_s_str);
                            cf_memcpy(dst_row + col_off, pix, (size_t)c_in_g);
                        }
                        col_off += (size_t)c_in_g;
                    }
                }
            }
            if (k_tail > 0u) {
                cf_memset(dst_row + k_cols, k_pad_b, (size_t)k_tail);
            }
        }
    }
    if (m_padded > m_rows && k_padded > 0u) {
        cf_memset((uint8_t *)dst + ((size_t)m_rows * k_padded), k_pad_b, (size_t)(m_padded - m_rows) * k_padded);
    }
    return LITENPU_OK;
}

void litenpu_cpu_compact_rows_inplace(
    void    *buf,
    uint32_t num_rows,
    uint32_t valid_cols,
    uint32_t src_row_stride)
{
    uint8_t *b = (uint8_t *)buf;
    uint32_t r;

    if (b == NULL || num_rows <= 1u || valid_cols == 0u || src_row_stride <= valid_cols) {
        return;
    }
    for (r = 1u; r < num_rows; ++r) {
        cf_memcpy(b + ((size_t)r * valid_cols), b + ((size_t)r * src_row_stride), (size_t)valid_cols);
    }
}

int litenpu_cpu_exec_op(const litenpu_cpu_op_desc_t *op)
{
    if (op == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }

    switch (op->op_type) {
    case LITENPU_OP_NOP:
        return LITENPU_OK;
    case LITENPU_OP_GEMM:
        return cf_exec_gemm(op);
    case LITENPU_OP_CONV2D:
        return cf_exec_conv2d(op);
    case LITENPU_OP_DEPTHWISE_CONV2D:
        return cf_exec_dwconv2d(op);
    case LITENPU_OP_CONV_TRANSPOSE2D:
        return cf_exec_conv_transpose2d(op);
    case LITENPU_OP_MAXPOOL2D:
        return cf_exec_maxpool2d(op, false);
    case LITENPU_OP_GLOBAL_MAXPOOL2D:
        return cf_exec_maxpool2d(op, true);
    case LITENPU_OP_AVGPOOL2D:
        return cf_exec_avgpool2d(op, false);
    case LITENPU_OP_GLOBAL_AVGPOOL2D:
        return cf_exec_avgpool2d(op, true);
    case LITENPU_OP_FLATTEN_RESHAPE:
        return cf_exec_flatten_reshape(op);
    case LITENPU_OP_ELEMWISE_ADD:
        return cf_exec_elemwise(op, false);
    case LITENPU_OP_ARGMAX:
        return cf_exec_argmax(op);
    case LITENPU_OP_ELEMWISE_MUL:
        return cf_exec_elemwise(op, true);
    case LITENPU_OP_LUT_ACT:
        return cf_exec_lut_act(op);
    case LITENPU_OP_BATCHED_MATMUL:
        return cf_exec_bmm(op);
    case LITENPU_OP_TRANSPOSE_2D:
        return cf_exec_transpose2d(op);
    case LITENPU_OP_LAYERNORM:
        return cf_exec_norm(op, true);
    case LITENPU_OP_RMSNORM:
        return cf_exec_norm(op, false);
    case LITENPU_OP_SOFTMAX:
        return cf_exec_softmax(op);
    case LITENPU_OP_GATHER:
        return cf_exec_gather(op);
    case LITENPU_OP_CONCAT:
        return cf_exec_concat(op);
    case LITENPU_OP_SLICE:
        return cf_exec_slice(op);
    case LITENPU_OP_PAD:
        return cf_exec_pad(op);
    case LITENPU_OP_RESIZE_NEAREST:
        return cf_exec_resize_nearest(op);
    case LITENPU_OP_RESIZE_BILINEAR:
        return cf_exec_resize_bilinear(op);
    case LITENPU_OP_DEPTH_TO_SPACE:
        return cf_exec_depth_to_space(op);
    case LITENPU_OP_GROUPNORM:
        return cf_exec_groupnorm(op);
    case LITENPU_OP_REDUCE_OP:
        return cf_exec_reduce_op(op);
    case LITENPU_OP_WHERE_SELECT:
        return cf_exec_where_select(op);
    case LITENPU_OP_PRELU:
        return cf_exec_prelu(op);
    default:
        return LITENPU_ERR_UNSUPPORTED_OP;
    }
}

static uint32_t cf_pkg_anti_conflict_stride(uint32_t row_bytes)
{
    if (row_bytes >= LITENPU_PAD64_MIN_STRIDE && (row_bytes % LITENPU_PAD64_CONFLICT_MOD) == 0u) {
        return cf_align_up_u32(row_bytes, LITENPU_ALIGN_BYTES) + LITENPU_PAD64_EXTRA_BYTES;
    }
    return row_bytes;
}

static uint32_t cf_pkg_src1_stride(const litenpu_layer_desc_t *layer, uint32_t tn)
{
    uint32_t base = ((layer->flags & LITENPU_LAYER_FLAG_STRIDED_IN) != 0u)
        ? cf_align_up_u32(layer->in_c, tn)
        : (uint32_t)layer->in_c;
    return ((layer->flags & LITENPU_LAYER_FLAG_PAD64_IN) != 0u)
        ? cf_pkg_anti_conflict_stride(base)
        : base;
}

static uint32_t cf_pkg_src2_stride(const litenpu_layer_desc_t *layer, uint32_t tn)
{
    uint32_t cols = (layer->op_type == (uint8_t)LITENPU_OP_BATCHED_MATMUL)
        ? (((layer->flags & LITENPU_LAYER_FLAG_TRANSPOSE_B) != 0u) ? (uint32_t)layer->in_c : (uint32_t)layer->out_c)
        : (uint32_t)layer->in_c;
    uint32_t base = ((layer->reserved5 & LITENPU_SUBFLAG_STRIDED_IN2) != 0u)
        ? cf_align_up_u32(cols, tn)
        : cols;
    bool has_p64_in2 = (layer->op_type == (uint8_t)LITENPU_OP_ELEMWISE_ADD ||
                        layer->op_type == (uint8_t)LITENPU_OP_ELEMWISE_MUL ||
                        layer->op_type == (uint8_t)LITENPU_OP_BATCHED_MATMUL) &&
                       ((layer->reserved0 & LITENPU_R0_PAD64_IN2) != 0u);
    return has_p64_in2 ? cf_pkg_anti_conflict_stride(base) : base;
}

static uint32_t cf_pkg_dst_stride(const litenpu_layer_desc_t *layer, uint32_t tn)
{
    uint32_t base = ((layer->flags & LITENPU_LAYER_FLAG_STRIDED_OUT) != 0u)
        ? cf_align_up_u32(layer->out_c, tn)
        : (uint32_t)layer->out_c;
    return ((layer->flags & LITENPU_LAYER_FLAG_PAD64_OUT) != 0u)
        ? cf_pkg_anti_conflict_stride(base)
        : base;
}

static const uint8_t *cf_pkg_lut_ptr(
    const litenpu_layer_desc_t *layer,
    const uint8_t              *epi_base,
    size_t                      epi_rec_bytes)
{
    if (epi_base == NULL || (layer->flags & LITENPU_LAYER_FLAG_FUSED_LUT) == 0u) {
        return NULL;
    }
    return epi_base + (((epi_rec_bytes + LITENPU_ALIGN_BYTES - 1u) / LITENPU_ALIGN_BYTES) * LITENPU_ALIGN_BYTES);
}

int litenpu_cpu_exec_pkg_layer(
    const litenpu_layer_desc_t *layer,
    const void                 *in1,
    const void                 *in2,
    void                       *out,
    const void                 *weights_blob,
    const void                 *epilogue_blob,
    const void                 *arena_base,
    uint32_t                    tile_m,
    uint32_t                    tile_n,
    uint32_t                    tile_k,
    uint32_t                    simd_k,
    uint32_t                    lanes_n,
    uint32_t                    dma_bytes,
    void                       *im2col_scratch)
{
    litenpu_core_caps_t    caps;
    litenpu_cpu_op_desc_t  op;
    uint32_t               tm = (tile_m > 0u)    ? tile_m    : 16u;
    uint32_t               tn = (tile_n > 0u)    ? tile_n    : 16u;
    uint32_t               tk = (tile_k > 0u)    ? tile_k    : 16u;
    uint32_t               sk = (simd_k > 0u)    ? simd_k    : 8u;
    uint32_t               ln = (lanes_n > 0u)   ? lanes_n   : 8u;
    uint32_t               db = (dma_bytes > 0u) ? dma_bytes : 16u;
    uint16_t               aux_u16;
    uint8_t                out_dt;
    uint8_t                pre_dt;
    bool                   fused_lut;
    bool                   per_ch;
    bool                   hw_accel;
    const uint8_t         *w_ptr;
    const uint8_t         *epi_ptr;
    uint32_t               s1_str;
    uint32_t               s2_str;
    uint32_t               dst_str;

    (void)im2col_scratch;
    if (layer == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (layer->op_type == (uint8_t)LITENPU_OP_NOP) {
        return LITENPU_OK;
    }

    cf_memset(&caps, 0u, sizeof(caps));
    caps.tile_m    = (uint8_t)tm;
    caps.tile_n    = (uint8_t)tn;
    caps.tile_k    = (uint8_t)tk;
    caps.simd_k    = (uint8_t)sk;
    caps.lanes_n   = (uint8_t)ln;
    caps.dma_bytes = (uint8_t)db;

    cf_memset(&op, 0u, sizeof(op));
    aux_u16   = (uint16_t)((uint16_t)layer->reserved3 | ((uint16_t)layer->reserved4 << 8));
    out_dt    = (uint8_t)(layer->out_dtype & 0xFFu);
    if (out_dt == 0u) {
        out_dt = (uint8_t)LITENPU_DTYPE_INT8;
    }
    fused_lut = ((layer->flags & LITENPU_LAYER_FLAG_FUSED_LUT) != 0u);
    pre_dt    = fused_lut
        ? (((layer->reserved5 & LITENPU_SUBFLAG_PRE_LUT_UINT8) != 0u)
           ? (uint8_t)LITENPU_DTYPE_UINT8
           : (uint8_t)LITENPU_DTYPE_INT8)
        : out_dt;
    per_ch   = ((layer->flags & LITENPU_LAYER_FLAG_PER_CHANNEL_REQ) != 0u);
    hw_accel = ((layer->flags & LITENPU_LAYER_FLAG_HW_ACCEL) != 0u);

    w_ptr   = (weights_blob != NULL)  ? ((const uint8_t *)weights_blob  + layer->weight_pkg_off)   : NULL;
    epi_ptr = (epilogue_blob != NULL) ? ((const uint8_t *)epilogue_blob + layer->epilogue_pkg_off) : NULL;

    s1_str  = cf_pkg_src1_stride(layer, tn);
    s2_str  = cf_pkg_src2_stride(layer, tn);
    dst_str = cf_pkg_dst_stride(layer, tn);

    op.op_type        = (litenpu_op_t)layer->op_type;
    op.caps           = &caps;
    op.in1            = in1;
    op.in2            = in2;
    op.weights        = w_ptr;
    op.epilogue       = epi_ptr;
    op.out            = out;
    op.batch          = 1u;
    op.in_h           = layer->in_h;
    op.in_w           = layer->in_w;
    op.in_c           = layer->in_c;
    op.out_h          = layer->out_h;
    op.out_w          = layer->out_w;
    op.out_c          = layer->out_c;
    op.in1_row_stride = s1_str;
    op.in2_row_stride = s2_str;
    op.out_row_stride = dst_str;
    op.in1_dtype      = (litenpu_dtype_t)layer->in_dtype;
    op.in2_dtype      = (litenpu_dtype_t)(((layer->reserved5 & LITENPU_SUBFLAG_IN2_UINT8) != 0u ||
                                           layer->w_dtype == (uint8_t)LITENPU_DTYPE_UINT8)
                                          ? LITENPU_DTYPE_UINT8
                                          : LITENPU_DTYPE_INT8);
    op.w_dtype        = (litenpu_dtype_t)layer->w_dtype;
    op.out_dtype      = (litenpu_dtype_t)out_dt;
    op.pre_lut_dtype  = (litenpu_dtype_t)pre_dt;
    op.in1_zp         = (int32_t)layer->in_zp;
    op.in2_zp         = (int32_t)(int8_t)layer->reserved2;
    op.out_zp         = (int32_t)layer->out_zp;
    op.clamp_min      = layer->clamp_min;
    op.clamp_max      = layer->clamp_max;
    op.weights_packed = hw_accel;
    op.per_channel    = per_ch;
    op.asym_w_zp      = ((layer->flags & LITENPU_LAYER_FLAG_ASYM_WEIGHT_ZP) != 0u);
    op.transpose_b    = ((layer->flags & LITENPU_LAYER_FLAG_TRANSPOSE_B) != 0u);
    op.broadcast_in2  = ((layer->flags & LITENPU_LAYER_FLAG_BROADCAST_IN2) != 0u);
    op.exclude_pad    = ((layer->reserved5 & LITENPU_SUBFLAG_POOL_EXCLUDE_PAD) != 0u);
    op.strided_out_pad_zp = ((layer->flags & (LITENPU_LAYER_FLAG_STRIDED_OUT | LITENPU_LAYER_FLAG_PAD64_OUT)) != 0u);

    if ((layer->flags & LITENPU_LAYER_FLAG_GROUP_QUANT) != 0u) {
        op.group_size = 1u << (uint32_t)(layer->reserved1 & 0x0Fu);
    }

    switch (layer->op_type) {
    case LITENPU_OP_GEMM:
    case LITENPU_OP_CONV2D: {
        uint32_t n_rec_cnt = (layer->n_padded >= layer->out_c)
            ? (uint32_t)layer->n_padded
            : cf_align_up_u32(layer->out_c, tn);
        size_t epi_rec = per_ch
            ? ((size_t)n_rec_cnt * LITENPU_CHANNEL_EPILOGUE_BYTES)
            : LITENPU_CHANNEL_EPILOGUE_BYTES;
        op.lut256            = cf_pkg_lut_ptr(layer, epi_ptr, epi_rec);
        op.k_padded_override = layer->k_padded;
        op.tile_blocked_in   = ((layer->flags & LITENPU_LAYER_FLAG_TILE_BLOCKED_IN) != 0u) &&
                               ((layer->flags & (LITENPU_LAYER_FLAG_IM2COL_NEEDED | LITENPU_LAYER_FLAG_SPATIAL_IM2COL)) == 0u);
        op.tile_blocked_out  = ((layer->flags & LITENPU_LAYER_FLAG_TILE_BLOCKED_OUT) != 0u);
        if (layer->op_type == (uint8_t)LITENPU_OP_CONV2D) {
            uint32_t kh = 0u, kw = 0u, sh = 0u, sw = 0u;
            uint32_t groups = (aux_u16 > 0u) ? (uint32_t)aux_u16 : 1u;
            uint32_t n_pad_g;
            cf_pkg_unpack_kernel_5b(layer, &kh, &kw, &sh, &sw);
            op.kh                    = (uint8_t)kh;
            op.kw                    = (uint8_t)kw;
            op.stride_h              = (uint8_t)sh;
            op.stride_w              = (uint8_t)sw;
            op.dilation_h            = (uint8_t)(((layer->reserved0 >> 4) & 0x0Fu) ? ((layer->reserved0 >> 4) & 0x0Fu) : 1u);
            op.dilation_w            = (uint8_t)((layer->reserved0 & 0x0Fu) ? (layer->reserved0 & 0x0Fu) : 1u);
            op.pad_top               = (uint8_t)((layer->pads_packed >> 24) & 0xFFu);
            op.pad_left              = (uint8_t)((layer->pads_packed >> 16) & 0xFFu);
            op.groups                = groups;
            op.spatial_im2col_packed = ((layer->flags & LITENPU_LAYER_FLAG_SPATIAL_IM2COL) != 0u);
            n_pad_g                  = cf_align_up_u32(layer->out_c / groups, tn);
            op.epi_group_padded      = (groups > 1u && layer->n_padded >= (groups * n_pad_g));
        }
        return litenpu_cpu_exec_op(&op);
    }

    case LITENPU_OP_DEPTHWISE_CONV2D: {
        uint32_t kh = 0u, kw = 0u, sh = 0u, sw = 0u;
        uint32_t n_pad   = cf_align_up_u32(layer->out_c, tn);
        size_t   epi_rec = per_ch ? ((size_t)n_pad * LITENPU_CHANNEL_EPILOGUE_BYTES) : LITENPU_CHANNEL_EPILOGUE_BYTES;
        cf_pkg_unpack_kernel_5b(layer, &kh, &kw, &sh, &sw);
        op.kh         = (uint8_t)kh;
        op.kw         = (uint8_t)kw;
        op.stride_h   = (uint8_t)sh;
        op.stride_w   = (uint8_t)sw;
        op.dilation_h = (uint8_t)(((layer->reserved0 >> 4) & 0x0Fu) ? ((layer->reserved0 >> 4) & 0x0Fu) : 1u);
        op.dilation_w = (uint8_t)((layer->reserved0 & 0x0Fu) ? (layer->reserved0 & 0x0Fu) : 1u);
        op.pad_top    = (uint8_t)((layer->pads_packed >> 24) & 0xFFu);
        op.pad_left   = (uint8_t)((layer->pads_packed >> 16) & 0xFFu);
        op.lut256     = cf_pkg_lut_ptr(layer, epi_ptr, epi_rec);
        return cf_exec_dwconv2d(&op);
    }

    case LITENPU_OP_CONV_TRANSPOSE2D: {
        op.deconv_interleave = ((layer->reserved5 & LITENPU_SUBFLAG_DECONV_INTERLEAVE) != 0u);
        op.pad_top           = (uint8_t)((layer->pads_packed >> 24) & 0xFFu);
        op.pad_left          = (uint8_t)((layer->pads_packed >> 16) & 0xFFu);
        if (op.deconv_interleave) {
            op.stride_h = (uint8_t)((layer->reserved1 >> 4) & 0x0Fu);
            op.stride_w = (uint8_t)(layer->reserved1 & 0x0Fu);
        } else {
            uint32_t kh = 0u, kw = 0u, sh = 0u, sw = 0u;
            size_t   epi_rec = per_ch ? ((size_t)layer->out_c * LITENPU_CHANNEL_EPILOGUE_BYTES) : LITENPU_CHANNEL_EPILOGUE_BYTES;
            cf_pkg_unpack_kernel_5b(layer, &kh, &kw, &sh, &sw);
            op.kh         = (uint8_t)kh;
            op.kw         = (uint8_t)kw;
            op.stride_h   = (uint8_t)sh;
            op.stride_w   = (uint8_t)sw;
            op.dilation_h = (uint8_t)(((layer->reserved0 >> 4) & 0x0Fu) ? ((layer->reserved0 >> 4) & 0x0Fu) : 1u);
            op.dilation_w = (uint8_t)((layer->reserved0 & 0x0Fu) ? (layer->reserved0 & 0x0Fu) : 1u);
            op.groups     = (aux_u16 > 0u) ? (uint32_t)aux_u16 : 1u;
            op.lut256     = cf_pkg_lut_ptr(layer, epi_ptr, epi_rec);
        }
        return cf_exec_conv_transpose2d(&op);
    }

    case LITENPU_OP_MAXPOOL2D:
    case LITENPU_OP_GLOBAL_MAXPOOL2D: {
        uint8_t r1_lo    = (uint8_t)(layer->reserved1 & 0x0Fu);
        bool    req_flag = (r1_lo != 0u || (layer->reserved0 == 1u && r1_lo == 0u));
        int32_t in_zpv   = (layer->in_dtype == (uint8_t)LITENPU_DTYPE_UINT8) ? (int32_t)(uint8_t)layer->in_zp : (int32_t)layer->in_zp;
        int32_t pre_zpv  = (pre_dt == (uint8_t)LITENPU_DTYPE_UINT8) ? (int32_t)(uint8_t)layer->out_zp : (int32_t)layer->out_zp;
        bool    has_epi  = req_flag || (in_zpv != pre_zpv) || (layer->in_dtype != pre_dt);
        size_t  epi_rec  = req_flag ? LITENPU_CHANNEL_EPILOGUE_BYTES : 0u;
        uint32_t kh = 0u, kw = 0u, sh = 0u, sw = 0u;
        cf_pkg_unpack_kernel_5b(layer, &kh, &kw, &sh, &sw);
        op.kh         = (uint8_t)kh;
        op.kw         = (uint8_t)kw;
        op.stride_h   = (uint8_t)sh;
        op.stride_w   = (uint8_t)sw;
        op.dilation_h = (uint8_t)(((layer->reserved0 >> 4) & 0x0Fu) ? ((layer->reserved0 >> 4) & 0x0Fu) : 1u);
        op.dilation_w = (uint8_t)((layer->reserved0 & 0x0Fu) ? (layer->reserved0 & 0x0Fu) : 1u);
        op.pad_top    = (uint8_t)((layer->pads_packed >> 24) & 0xFFu);
        op.pad_left   = (uint8_t)((layer->pads_packed >> 16) & 0xFFu);
        op.epilogue   = has_epi ? epi_ptr : NULL;
        op.lut256     = cf_pkg_lut_ptr(layer, epi_ptr, epi_rec);
        return cf_exec_maxpool2d(&op, layer->op_type == (uint8_t)LITENPU_OP_GLOBAL_MAXPOOL2D);
    }

    case LITENPU_OP_AVGPOOL2D:
    case LITENPU_OP_GLOBAL_AVGPOOL2D: {
        uint8_t r1_lo    = (uint8_t)(layer->reserved1 & 0x0Fu);
        bool    req_flag = (r1_lo != 0u || (layer->reserved0 == 1u && r1_lo == 0u));
        int32_t in_zpv   = (layer->in_dtype == (uint8_t)LITENPU_DTYPE_UINT8) ? (int32_t)(uint8_t)layer->in_zp : (int32_t)layer->in_zp;
        int32_t pre_zpv  = (pre_dt == (uint8_t)LITENPU_DTYPE_UINT8) ? (int32_t)(uint8_t)layer->out_zp : (int32_t)layer->out_zp;
        bool    has_epi  = req_flag || (in_zpv != pre_zpv) || (layer->in_dtype != pre_dt);
        uint32_t kh = 0u, kw = 0u, sh = 0u, sw = 0u;
        cf_pkg_unpack_kernel_5b(layer, &kh, &kw, &sh, &sw);
        op.kh       = (uint8_t)kh;
        op.kw       = (uint8_t)kw;
        op.stride_h = (uint8_t)sh;
        op.stride_w = (uint8_t)sw;
        op.pad_top  = (uint8_t)((layer->pads_packed >> 24) & 0xFFu);
        op.pad_left = (uint8_t)((layer->pads_packed >> 16) & 0xFFu);
        op.epilogue = has_epi ? epi_ptr : NULL;
        op.lut256   = cf_pkg_lut_ptr(layer, epi_ptr, LITENPU_CHANNEL_EPILOGUE_BYTES);
        return cf_exec_avgpool2d(&op, layer->op_type == (uint8_t)LITENPU_OP_GLOBAL_AVGPOOL2D);
    }

    case LITENPU_OP_ELEMWISE_ADD:
        op.lut256 = cf_pkg_lut_ptr(layer, epi_ptr, 2u * LITENPU_CHANNEL_EPILOGUE_BYTES);
        return cf_exec_elemwise(&op, false);

    case LITENPU_OP_ELEMWISE_MUL:
        op.lut256 = cf_pkg_lut_ptr(layer, epi_ptr, LITENPU_CHANNEL_EPILOGUE_BYTES);
        return cf_exec_elemwise(&op, true);

    case LITENPU_OP_LUT_ACT:
        op.lut256 = epi_ptr;
        return cf_exec_lut_act(&op);

    case LITENPU_OP_CONCAT: {
        uint8_t axis_flags = (uint8_t)(layer->reserved5 & (LITENPU_SUBFLAG_AXIS_H | LITENPU_SUBFLAG_AXIS_W));
        if (axis_flags == (LITENPU_SUBFLAG_AXIS_H | LITENPU_SUBFLAG_AXIS_W)) {
            return LITENPU_ERR_BOUNDS;
        }
        op.aux_param = (uint32_t)aux_u16;
        op.lut256    = fused_lut ? epi_ptr : NULL;
        if ((layer->reserved5 & LITENPU_SUBFLAG_AXIS_H) != 0u) {
            if (layer->in_h == 0u || layer->in_w == 0u || layer->in_c == 0u ||
                layer->out_h == 0u || layer->in_w != layer->out_w ||
                (layer->out_c != 0u && layer->out_c != layer->in_c) ||
                ((uint64_t)aux_u16 + (uint64_t)layer->in_h) > (uint64_t)layer->out_h) {
                return LITENPU_ERR_BOUNDS;
            }
            op.out_c = layer->in_c;
        } else if ((layer->reserved5 & LITENPU_SUBFLAG_AXIS_W) != 0u) {
            if (layer->in_h == 0u || layer->in_w == 0u || layer->in_c == 0u ||
                layer->out_w == 0u || layer->in_h != layer->out_h ||
                (layer->out_c != 0u && layer->out_c != layer->in_c) ||
                ((uint64_t)aux_u16 + (uint64_t)layer->in_w) > (uint64_t)layer->out_w) {
                return LITENPU_ERR_BOUNDS;
            }
            op.out_c = layer->in_c;
        } else {
            if (layer->in_c == 0u || layer->out_h == 0u || layer->out_w == 0u || layer->out_c == 0u ||
                (layer->in_h != 0u && layer->in_h != layer->out_h) ||
                (layer->in_w != 0u && layer->in_w != layer->out_w) ||
                ((uint64_t)aux_u16 + (uint64_t)layer->in_c) > (uint64_t)layer->out_c) {
                return LITENPU_ERR_BOUNDS;
            }
            op.in_h = layer->out_h;
            op.in_w = layer->out_w;
        }
        return cf_exec_concat(&op);
    }

    case LITENPU_OP_SLICE: {
        uint32_t h0 = ((layer->pads_packed >> 24) & 0xFFu) | (((layer->pads_packed >> 8) & 0xFFu) << 8);
        uint32_t w0 = ((layer->pads_packed >> 16) & 0xFFu) | ((layer->pads_packed & 0xFFu) << 8);
        uint32_t hs = ((layer->kernel_packed >> 12) & 0x0Fu) ? ((layer->kernel_packed >> 12) & 0x0Fu) : 1u;
        uint32_t ws = ((layer->kernel_packed >> 8)  & 0x0Fu) ? ((layer->kernel_packed >> 8)  & 0x0Fu) : 1u;
        uint32_t cs = ((layer->kernel_packed >> 4)  & 0x0Fu) ? ((layer->kernel_packed >> 4)  & 0x0Fu) : 1u;
        uint32_t oh_i;
        if (in1 == NULL || out == NULL) {
            return LITENPU_ERR_NULL_PTR;
        }
        if (layer->in_h == 0u || layer->in_w == 0u || layer->in_c == 0u ||
            layer->out_h == 0u || layer->out_w == 0u || layer->out_c == 0u ||
            s1_str < (uint32_t)layer->in_c || dst_str < (uint32_t)layer->out_c ||
            ((uint64_t)h0 + ((uint64_t)(layer->out_h - 1u) * (uint64_t)hs)) >= (uint64_t)layer->in_h ||
            ((uint64_t)w0 + ((uint64_t)(layer->out_w - 1u) * (uint64_t)ws)) >= (uint64_t)layer->in_w ||
            ((uint64_t)aux_u16 + ((uint64_t)(layer->out_c - 1u) * (uint64_t)cs)) >= (uint64_t)layer->in_c) {
            return LITENPU_ERR_BOUNDS;
        }
        for (oh_i = 0u; oh_i < layer->out_h; ++oh_i) {
            uint32_t ih = h0 + oh_i * hs;
            uint32_t ow_i;
            for (ow_i = 0u; ow_i < layer->out_w; ++ow_i) {
                uint32_t       iw   = w0 + ow_i * ws;
                const uint8_t *spix = (const uint8_t *)in1 + ((((size_t)ih * (size_t)layer->in_w) + (size_t)iw) * (size_t)s1_str);
                uint8_t       *dpix = (uint8_t *)out + ((((size_t)oh_i * (size_t)layer->out_w) + (size_t)ow_i) * (size_t)dst_str);
                if (cs == 1u) {
                    cf_memcpy(dpix, spix + aux_u16, (size_t)layer->out_c);
                } else {
                    uint32_t oc_i;
                    for (oc_i = 0u; oc_i < layer->out_c; ++oc_i) {
                        dpix[oc_i] = spix[aux_u16 + oc_i * cs];
                    }
                }
            }
        }
        return LITENPU_OK;
    }

    case LITENPU_OP_PAD:
        op.pad_top   = (uint8_t)((layer->pads_packed >> 24) & 0xFFu);
        op.pad_left  = (uint8_t)((layer->pads_packed >> 16) & 0xFFu);
        op.aux_param = (uint32_t)aux_u16;
        op.in1_zp    = (int32_t)(uint8_t)layer->reserved2;
        op.pad_mode  = layer->reserved0;
        return cf_exec_pad(&op);

    case LITENPU_OP_RESIZE_NEAREST:
        if (layer->out_c == 0u || layer->out_c != layer->in_c) {
            return LITENPU_ERR_BOUNDS;
        }
        op.stride_h = (uint8_t)((layer->reserved1 >> 4) & 0x0Fu);
        op.stride_w = (uint8_t)(layer->reserved1 & 0x0Fu);
        return cf_exec_resize_nearest(&op);

    case LITENPU_OP_GATHER:
        op.aux_param      = layer->pads_packed;
        op.in1_row_stride = ((layer->reserved0 & LITENPU_GATHER_R0_WEIGHT_TABLE) != 0u)
            ? ((layer->k_padded > 0u) ? (uint32_t)layer->k_padded : (uint32_t)layer->out_c)
            : s1_str;
        if ((layer->reserved0 & LITENPU_GATHER_R0_WEIGHT_TABLE) != 0u) {
            op.in1 = w_ptr;
            op.in2 = in1;
        } else if ((layer->reserved0 & LITENPU_GATHER_R0_CONST_INDICES) != 0u) {
            op.in1 = in1;
            op.in2 = w_ptr;
        } else {
            op.in1 = in1;
            op.in2 = in2;
        }
        return cf_exec_gather(&op);

    case LITENPU_OP_BATCHED_MATMUL: {
        uint32_t bmm_b = (aux_u16 > 0u) ? (uint32_t)aux_u16 : 1u;
        uint32_t bmm_m = (bmm_b > 1u && layer->in_h == bmm_b && layer->out_h == bmm_b)
            ? (uint32_t)layer->in_w
            : ((uint32_t)layer->out_h * (uint32_t)layer->out_w);
        uint32_t n_epi_b = hw_accel ? (uint32_t)layer->n_padded : (uint32_t)layer->out_c;
        size_t   epi_rec = per_ch ? ((size_t)n_epi_b * LITENPU_CHANNEL_EPILOGUE_BYTES) : LITENPU_CHANNEL_EPILOGUE_BYTES;
        op.batch                      = bmm_b;
        op.out_h                      = bmm_m;
        op.out_w                      = 1u;
        op.aux_param                  = (layer->kernel_packed > 1u) ? (uint32_t)layer->kernel_packed : 1u;
        op.lut256                     = cf_pkg_lut_ptr(layer, epi_ptr, epi_rec);
        op.bmm_zp_bias_already_in_epi = true;
        op.k_padded_override          = layer->k_padded;
        return cf_exec_bmm(&op);
    }

    case LITENPU_OP_TRANSPOSE_2D:
        op.transpose_subop = layer->reserved0;
        if (op.transpose_subop == (uint8_t)LITENPU_TRANSPOSE_SUBOP_MAT2D) {
            uint32_t m_rows  = layer->out_c;
            uint32_t n_cols  = layer->in_c;
            uint32_t in_tot  = (uint32_t)layer->in_h * (uint32_t)layer->in_w;
            uint32_t b_t     = (aux_u16 > 1u) ? (uint32_t)aux_u16 : ((m_rows > 0u && in_tot >= m_rows) ? (in_tot / m_rows) : 1u);
            op.batch         = b_t;
            op.in_h          = 1u;
            op.in_w          = 1u;
            op.in_c          = n_cols;
            op.out_c         = m_rows;
        } else if (op.transpose_subop == (uint8_t)LITENPU_TRANSPOSE_SUBOP_SWAP_MID) {
            uint32_t d1 = layer->out_w;
            uint32_t d2 = layer->in_w;
            uint32_t b_t = (layer->in_h == d1 && layer->out_h == d2)
                ? ((aux_u16 > 0u) ? (uint32_t)aux_u16 : 1u)
                : ((d1 > 0u) ? ((uint32_t)layer->in_h / d1) : 1u);
            op.batch   = b_t;
            op.swap_d1 = d1;
            op.swap_d2 = d2;
            op.in_c    = layer->in_c;
            op.out_c   = layer->in_c;
        }
        return cf_exec_transpose2d(&op);

    case LITENPU_OP_LAYERNORM:
    case LITENPU_OP_RMSNORM: {
        uint32_t base_m  = (uint32_t)layer->out_h * (uint32_t)layer->out_w;
        uint32_t b_n     = (aux_u16 > 1u && layer->m_padded != base_m) ? (uint32_t)aux_u16 : 1u;
        uint32_t n_aff   = per_ch ? (uint32_t)layer->in_c : 1u;
        size_t   epi_rec = (size_t)(1u + n_aff) * LITENPU_CHANNEL_EPILOGUE_BYTES;
        op.batch  = b_n;
        op.lut256 = cf_pkg_lut_ptr(layer, epi_ptr, epi_rec);
        return cf_exec_norm(&op, layer->op_type == (uint8_t)LITENPU_OP_LAYERNORM);
    }

    case LITENPU_OP_SOFTMAX: {
        bool     is_causal = ((layer->reserved0 & LITENPU_SOFTMAX_R0_CAUSAL_MASK) != 0u);
        uint32_t base_m    = (uint32_t)layer->out_h * (uint32_t)layer->out_w;
        uint32_t b_s       = (!is_causal && aux_u16 > 1u && layer->m_padded != base_m) ? (uint32_t)aux_u16 : 1u;
        op.batch                    = b_s;
        op.causal_mask              = is_causal;
        op.aux_param                = is_causal ? ((aux_u16 > 0u) ? (uint32_t)aux_u16 : 1u) : 1u;
        op.softmax_seq_rows_per_head = (layer->out_w > 0u) ? (uint32_t)layer->out_w : 1u;
        op.lut256                   = cf_pkg_lut_ptr(layer, epi_ptr, LITENPU_CHANNEL_EPILOGUE_BYTES);
        return cf_exec_softmax(&op);
    }

    case LITENPU_OP_RESIZE_BILINEAR:
        op.resize_mode    = layer->reserved0;
        op.resize_requant = ((layer->reserved1 & 0x0Fu) != 0u);
        return cf_exec_resize_bilinear(&op);

    case LITENPU_OP_DEPTH_TO_SPACE:
        op.d2s_flags = layer->reserved0;
        op.blocksize = (aux_u16 > 0u) ? aux_u16 : (uint16_t)layer->reserved1;
        return cf_exec_depth_to_space(&op);

    case LITENPU_OP_GROUPNORM:
        op.num_groups       = (aux_u16 > 0u) ? aux_u16 : 1u;
        op.groupnorm_params = w_ptr;
        return cf_exec_groupnorm(&op);

    case LITENPU_OP_REDUCE_OP:
        op.reduce_mode      = layer->reserved0;
        op.reduce_axis_mask = layer->reserved1;
        return cf_exec_reduce_op(&op);

    case LITENPU_OP_WHERE_SELECT: {
        uint8_t  w_sub = layer->reserved5;
        const uint8_t *epi_c = epi_ptr;
        op.where_sflags     = layer->reserved0;
        op.where_x_scalar_b = layer->reserved1;
        op.where_y_scalar_b = layer->reserved2;
        op.where_bcast_mask = aux_u16;
        op.in2_row_stride   = (uint32_t)layer->kernel_packed;
        op.where_y_row_stride = layer->weight_pkg_off;
        op.where_y          = ((op.where_sflags & 2u) == 0u && arena_base != NULL)
            ? ((const uint8_t *)arena_base + layer->pads_packed)
            : NULL;
        if (epi_c != NULL) {
            if ((w_sub & 1u) != 0u) {
                op.lut256 = epi_c;
                epi_c    += LITENPU_LUT_BYTES;
            }
            if ((w_sub & 2u) != 0u) {
                op.where_y_lut256 = epi_c;
            }
        }
        return cf_exec_where_select(&op);
    }

    case LITENPU_OP_PRELU:
        op.prelu_slopes_q16 = (const int32_t *)w_ptr;
        return cf_exec_prelu(&op);

    default:
        return litenpu_cpu_exec_op(&op);
    }
}
