/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Strictly Freestanding C99 fixed-point scale multiplier quantizer and
 * hardware-aligned `INT8`, `UINT8`, `W4A8` (`INT4`/`UINT4` + `GROUP_QUANT`),
 * `DWConv`, and `ChannelEpilogue` packers (`litenpu_weight_pack.c`).
 *
 * Zero OS/POSIX/libc/<math.h> dependencies and zero `malloc`/`free`.
 */

#include "litenpu_types.h"

#include "litenpu_cmd_builder.h"

/* Internal Freestanding Byte & Geometry Helpers ------------------------------------------------ */

static void wp_memzero(void *dst, size_t n)
{
    uint8_t *d = (uint8_t *)dst;
    size_t i;
    for (i = 0u; i < n; ++i) {
        d[i] = 0u;
    }
}

static void wp_store_le16(uint8_t *dst, uint16_t val)
{
    dst[0] = (uint8_t)(val & 0xFFu);
    dst[1] = (uint8_t)((val >> 8) & 0xFFu);
}

static void wp_store_le32(uint8_t *dst, uint32_t val)
{
    dst[0] = (uint8_t)(val & 0xFFu);
    dst[1] = (uint8_t)((val >> 8) & 0xFFu);
    dst[2] = (uint8_t)((val >> 16) & 0xFFu);
    dst[3] = (uint8_t)((val >> 24) & 0xFFu);
}

static uint32_t wp_f32_to_bits(float v)
{
    const uint8_t *p = (const uint8_t *)&v;
    return (uint32_t)p[0] |
           ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

static uint64_t wp_udiv64_u32(uint64_t num, uint32_t den)
{
    uint64_t q = 0ULL;
    uint64_t rem = 0ULL;
    uint64_t d = (den > 0u) ? (uint64_t)den : 1ULL;
    int      bit;

    if ((num >> 32) == 0ULL) {
        return (uint64_t)((uint32_t)num / (uint32_t)d);
    }
    for (bit = 63; bit >= 0; --bit) {
        rem = (rem << 1) | ((num >> (unsigned)bit) & 1ULL);
        if (rem >= d) {
            rem -= d;
            q |= (1ULL << (unsigned)bit);
        }
    }
    return q;
}

static uint64_t wp_align_up64(uint64_t val, uint32_t align)
{
    uint64_t a = (align > 0u) ? (uint64_t)align : 1ULL;
    if ((a & (a - 1ULL)) == 0ULL) {
        return (val + a - 1ULL) & ~(a - 1ULL);
    }
    return wp_udiv64_u32(val + a - 1ULL, (uint32_t)a) * a;
}

static bool wp_caps_valid_tile(const litenpu_core_caps_t *caps)
{
    if (caps == NULL) {
        return false;
    }
    if (caps->tile_n == 0u || caps->tile_k == 0u ||
        caps->simd_k == 0u || caps->lanes_n == 0u || caps->dma_bytes == 0u) {
        return false;
    }
    if ((caps->tile_k % caps->simd_k) != 0u || (caps->tile_n % caps->lanes_n) != 0u) {
        return false;
    }
    return true;
}

static bool wp_w4_group_size_valid(uint32_t group_size, uint32_t tk)
{
    if (group_size == 0u) {
        return true;
    }
    if (group_size != 16u && group_size != 32u && group_size != 64u && group_size != 128u) {
        return false;
    }
    if (tk == 0u || (group_size % tk) != 0u || (group_size / tk) > 16u) {
        return false;
    }
    return true;
}

static bool wp_w4_is_double_k(const litenpu_core_caps_t *caps)
{
    uint32_t tk        = (uint32_t)caps->tile_k;
    uint32_t sk        = (uint32_t)caps->simd_k;
    uint32_t ln        = (uint32_t)caps->lanes_n;
    uint32_t dma_bytes = (uint32_t)caps->dma_bytes;

    return (((tk / sk) % 2u) == 0u) &&
           ((dma_bytes / sk) >= 2u) &&
           ((ln * sk) >= dma_bytes);
}

/* Fixed-Point Scale Multiplier Quantization (0-ULP vs `common.py:quantize_multiplier`) --------- */

int litenpu_quantize_multiplier_f32(
    float    real_multiplier,
    int32_t *mult_out,
    uint8_t *rshift_out)
{
    uint32_t u;
    uint32_t sign;
    int32_t  exp_raw;
    uint32_t frac;
    uint32_t sig24;
    int32_t  exp2;
    uint64_t q_fixed;
    int32_t  total_rshift;

    if (mult_out == NULL || rshift_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }

    u       = wp_f32_to_bits(real_multiplier);
    sign    = (u >> 31) & 1u;
    exp_raw = (int32_t)((u >> 23) & 0xFFu);
    frac    = u & 0x7FFFFFu;

    /* Reject NaN / Inf. */
    if (exp_raw == 0xFF) {
        return LITENPU_ERR_INVALID_ARG;
    }

    /* Handle +0.0f and -0.0f before checking sign bit. */
    if ((u & 0x7FFFFFFFu) == 0u) {
        *mult_out   = 0;
        *rshift_out = 0u;
        return LITENPU_OK;
    }

    if (sign != 0u) {
        return LITENPU_ERR_INVALID_ARG;
    }

    /*
     * Decompose `val = mantissa * 2^exp2` with `mantissa = sig24 / 2^24` in `[0.5, 1.0)`:
     *   - Normal (`exp_raw > 0`):     `(2^23 + frac) * 2^(exp_raw - 127 - 23) = (sig24 / 2^24) * 2^(exp_raw - 126)`
     *   - Subnormal (`exp_raw == 0`): `frac * 2^(-126 - 23) = (frac / 2^24) * 2^(-125)`, normalized left.
     */
    if (exp_raw > 0) {
        sig24 = (1u << 23) | frac;
        exp2  = exp_raw - 126;
    } else {
        sig24 = frac;
        exp2  = -125;
        while ((sig24 & (1u << 23)) == 0u) {
            sig24 <<= 1;
            exp2   -= 1;
        }
    }

    /* `mantissa * 2^31 == (sig24 / 2^24) * 2^31 == sig24 * 2^7`, exact integer in `[2^30, 2^31 - 128]`. */
    q_fixed = (uint64_t)sig24 << 7;
    if (q_fixed == (1ULL << 31)) {
        q_fixed >>= 1;
        exp2     += 1;
    }

    total_rshift = 31 - exp2;
    if (total_rshift < 0) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (total_rshift > 62) {
        *mult_out   = 0;
        *rshift_out = 0u;
        return LITENPU_OK;
    }

    *mult_out   = (int32_t)q_fixed;
    *rshift_out = (uint8_t)total_rshift;
    return LITENPU_OK;
}

/* Packed Weight & Epilogue Byte Size Calculators ----------------------------------------------- */

uint64_t litenpu_packed_weights_i8_bytes(
    const litenpu_core_caps_t *caps,
    uint32_t                   n_channels,
    uint32_t                   k_depth)
{
    uint64_t n_pad;
    uint64_t k_pad;

    if (!wp_caps_valid_tile(caps) || n_channels == 0u || k_depth == 0u) {
        return 0ULL;
    }
    n_pad = wp_align_up64((uint64_t)n_channels, (uint32_t)caps->tile_n);
    k_pad = wp_align_up64((uint64_t)k_depth,    (uint32_t)caps->tile_k);
    return wp_align_up64(n_pad * k_pad, (uint32_t)caps->dma_bytes);
}

uint64_t litenpu_packed_weights_u8_bytes(
    const litenpu_core_caps_t *caps,
    uint32_t                   n_channels,
    uint32_t                   k_depth)
{
    return litenpu_packed_weights_i8_bytes(caps, n_channels, k_depth);
}

uint64_t litenpu_packed_weights_w4_bytes(
    const litenpu_core_caps_t *caps,
    uint32_t                   n_channels,
    uint32_t                   k_depth,
    uint32_t                   group_size)
{
    uint32_t tn;
    uint32_t tk;
    uint32_t dma_bytes;
    uint64_t n_pad;
    uint64_t k_pad;
    uint64_t n_tiles;
    uint64_t num_kt;
    uint64_t ktile_b;
    uint64_t ntile_b;

    if (!wp_caps_valid_tile(caps) || n_channels == 0u || k_depth == 0u) {
        return 0ULL;
    }
    tn        = (uint32_t)caps->tile_n;
    tk        = (uint32_t)caps->tile_k;
    dma_bytes = (uint32_t)caps->dma_bytes;
    if ((tk % 2u) != 0u || !wp_w4_group_size_valid(group_size, tk)) {
        return 0ULL;
    }

    n_pad   = wp_align_up64((uint64_t)n_channels, tn);
    k_pad   = wp_align_up64((uint64_t)k_depth,    tk);
    n_tiles = wp_udiv64_u32(n_pad, tn);
    num_kt  = wp_udiv64_u32(k_pad, tk);
    ktile_b = ((uint64_t)tn * (uint64_t)tk) >> 1;

    if (group_size == 0u) {
        ntile_b = num_kt * ktile_b;
    } else {
        uint64_t num_groups = wp_udiv64_u32(k_pad + (uint64_t)group_size - 1ULL, group_size);
        uint64_t hdr_bytes  = wp_align_up64((uint64_t)LITENPU_LOWBIT_GROUP_ENTRY_BYTES * (uint64_t)tn, dma_bytes);
        ntile_b = (num_groups * hdr_bytes) + (num_kt * ktile_b);
    }

    return wp_align_up64(n_tiles * ntile_b, dma_bytes);
}

uint64_t litenpu_packed_dwconv_weights_bytes(
    const litenpu_core_caps_t *caps,
    uint32_t                   channels,
    uint32_t                   kh,
    uint32_t                   kw)
{
    uint64_t n_pad;
    uint64_t taps;

    if (!wp_caps_valid_tile(caps) || channels == 0u || kh == 0u || kw == 0u) {
        return 0ULL;
    }
    n_pad = wp_align_up64((uint64_t)channels, (uint32_t)caps->tile_n);
    taps  = (uint64_t)kh * (uint64_t)kw;
    return wp_align_up64(n_pad * taps, (uint32_t)caps->dma_bytes);
}

uint64_t litenpu_packed_epilogue_bytes(
    const litenpu_core_caps_t *caps,
    uint32_t                   n_channels,
    bool                       per_channel)
{
    uint64_t n_recs;

    if (caps == NULL || caps->tile_n == 0u || caps->dma_bytes == 0u) {
        return 0ULL;
    }
    if (per_channel) {
        if (n_channels == 0u) {
            return 0ULL;
        }
        n_recs = wp_align_up64((uint64_t)n_channels, (uint32_t)caps->tile_n);
    } else {
        /*
         * Hardware `EpilogueParamBuffer` fetches a full `tile_n` record bank
         * (`12 * tile_n` bytes, e.g. 192B for `tile_n=16`) for GEMM/CONV/POOL
         * even when `per_channel == 0` (only `BMM_DYN` scalar & `ELEMWISE` fetch
         * fewer). Reserve `tile_n` records so non-BMM broadcast BOs never
         * under-allocate vs hardware DMA burst size.
         */
        n_recs = (uint64_t)caps->tile_n;
    }
    return wp_align_up64(n_recs * (uint64_t)LITENPU_CHANNEL_EPILOGUE_BYTES, (uint32_t)caps->dma_bytes);
}

/* Weight & Epilogue Table Packers -------------------------------------------------------------- */

int litenpu_pack_weights_i8(
    const litenpu_core_caps_t *caps,
    const int8_t              *w_nk,
    uint32_t                   n_channels,
    uint32_t                   k_depth,
    void                      *dst_packed,
    uint64_t                   dst_cap,
    int32_t                   *col_sum_out)
{
    uint64_t need;
    uint32_t tn;
    uint32_t tk;
    uint32_t sk;
    uint32_t n_pad;
    uint32_t k_pad;
    uint32_t n_tiles;
    uint32_t k_steps;
    int8_t  *dst;
    uint32_t nt;

    if (caps == NULL || w_nk == NULL || dst_packed == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    need = litenpu_packed_weights_i8_bytes(caps, n_channels, k_depth);
    if (need == 0ULL) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (dst_cap < need || need > (uint64_t)(~(size_t)0u)) {
        return LITENPU_ERR_BOUNDS;
    }

    tn      = (uint32_t)caps->tile_n;
    tk      = (uint32_t)caps->tile_k;
    sk      = (uint32_t)caps->simd_k;
    n_pad   = (uint32_t)wp_align_up64((uint64_t)n_channels, tn);
    k_pad   = (uint32_t)wp_align_up64((uint64_t)k_depth,    tk);
    n_tiles = n_pad / tn;
    k_steps = k_pad / sk;
    dst     = (int8_t *)dst_packed;

    wp_memzero(dst, (size_t)need);

    for (nt = 0u; nt < n_tiles; ++nt) {
        uint32_t ks;
        for (ks = 0u; ks < k_steps; ++ks) {
            uint32_t nl;
            for (nl = 0u; nl < tn; ++nl) {
                uint32_t n = nt * tn + nl;
                if (n < n_channels) {
                    size_t   dst_base = ((((size_t)nt * (size_t)k_steps + (size_t)ks) * (size_t)tn + (size_t)nl) * (size_t)sk);
                    size_t   src_row  = (size_t)n * (size_t)k_depth;
                    uint32_t s;
                    for (s = 0u; s < sk; ++s) {
                        uint32_t k = ks * sk + s;
                        if (k < k_depth) {
                            dst[dst_base + (size_t)s] = w_nk[src_row + (size_t)k];
                        }
                    }
                }
            }
        }
    }

    if (col_sum_out != NULL) {
        uint32_t n;
        for (n = 0u; n < n_channels; ++n) {
            size_t   src_row = (size_t)n * (size_t)k_depth;
            int32_t  acc     = 0;
            uint32_t k;
            for (k = 0u; k < k_depth; ++k) {
                acc = (int32_t)((uint32_t)acc + (uint32_t)(int32_t)w_nk[src_row + (size_t)k]);
            }
            col_sum_out[n] = acc;
        }
    }

    return LITENPU_OK;
}

int litenpu_pack_weights_u8(
    const litenpu_core_caps_t *caps,
    const uint8_t             *w_nk,
    uint32_t                   n_channels,
    uint32_t                   k_depth,
    uint8_t                    w_zp_u8,
    void                      *dst_packed,
    uint64_t                   dst_cap,
    int32_t                   *col_sum_shifted_out)
{
    uint64_t need;
    uint32_t tn;
    uint32_t tk;
    uint32_t sk;
    uint32_t n_pad;
    uint32_t k_pad;
    uint32_t n_tiles;
    uint32_t k_steps;
    int8_t   zp_raw_s8;
    int8_t  *dst;
    uint32_t nt;

    if (caps == NULL || w_nk == NULL || dst_packed == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    need = litenpu_packed_weights_u8_bytes(caps, n_channels, k_depth);
    if (need == 0ULL) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (dst_cap < need || need > (uint64_t)(~(size_t)0u)) {
        return LITENPU_ERR_BOUNDS;
    }

    tn        = (uint32_t)caps->tile_n;
    tk        = (uint32_t)caps->tile_k;
    sk        = (uint32_t)caps->simd_k;
    n_pad     = (uint32_t)wp_align_up64((uint64_t)n_channels, tn);
    k_pad     = (uint32_t)wp_align_up64((uint64_t)k_depth,    tk);
    n_tiles   = n_pad / tn;
    k_steps   = k_pad / sk;
    zp_raw_s8 = (int8_t)(uint8_t)w_zp_u8;
    dst       = (int8_t *)dst_packed;

    wp_memzero(dst, (size_t)need);

    for (nt = 0u; nt < n_tiles; ++nt) {
        uint32_t ks;
        for (ks = 0u; ks < k_steps; ++ks) {
            uint32_t nl;
            for (nl = 0u; nl < tn; ++nl) {
                uint32_t n = nt * tn + nl;
                if (n < n_channels) {
                    size_t   dst_base = ((((size_t)nt * (size_t)k_steps + (size_t)ks) * (size_t)tn + (size_t)nl) * (size_t)sk);
                    size_t   src_row  = (size_t)n * (size_t)k_depth;
                    uint32_t s;
                    for (s = 0u; s < sk; ++s) {
                        uint32_t k = ks * sk + s;
                        if (k < k_depth) {
                            /*
                             * Compiler/hardware contract for UINT8 weights: tile payload stores raw
                             * UINT8 bytes unshifted; `WeightPingPongBuffer`, the CPU fallback, and
                             * the emulator apply the `^ 0x80` signed shift when consuming weights.
                             */
                            dst[dst_base + (size_t)s] = (int8_t)(uint8_t)w_nk[src_row + (size_t)k];
                        } else {
                            /* Pad tail K columns with the raw UINT8 weight ZP byte. */
                            dst[dst_base + (size_t)s] = zp_raw_s8;
                        }
                    }
                }
            }
        }
    }

    if (col_sum_shifted_out != NULL) {
        uint32_t n;
        for (n = 0u; n < n_channels; ++n) {
            size_t   src_row = (size_t)n * (size_t)k_depth;
            int32_t  acc     = 0;
            uint32_t k;
            for (k = 0u; k < k_depth; ++k) {
                int32_t ws = (int32_t)w_nk[src_row + (size_t)k] - 128;
                acc = (int32_t)((uint32_t)acc + (uint32_t)ws);
            }
            col_sum_shifted_out[n] = acc;
        }
    }

    return LITENPU_OK;
}

int litenpu_pack_weights_w4(
    const litenpu_core_caps_t *caps,
    const void                *w_src,
    bool                       input_is_packed_nibbles,
    bool                       is_uint4,
    uint32_t                   n_channels,
    uint32_t                   k_depth,
    uint32_t                   group_size,
    const uint16_t            *group_params_ng,
    void                      *dst_packed,
    uint64_t                   dst_cap)
{
    uint64_t need;
    uint32_t tn;
    uint32_t tk;
    uint32_t sk;
    uint32_t ln;
    uint32_t dma_bytes;
    uint32_t n_pad;
    uint32_t k_pad;
    uint32_t n_tiles;
    uint32_t num_kt;
    uint32_t n_groups;
    uint32_t ktile_bytes;
    uint32_t kt_per_grp;
    uint32_t num_k_groups;
    uint32_t grp_hdr_bytes;
    uint32_t row_nib_bytes;
    bool     double_k;
    uint8_t  neutral_nib;
    uint8_t *dst;
    size_t   cursor;
    uint32_t nt;

    /*
     * `group_params_ng` carries `[n_channels, num_k_groups]` packed 16-bit group headers when
     * `group_size > 0`. When `group_size == 0`, a non-NULL `group_params_ng` is interpreted as an
     * optional `[n_channels]` uint16 per-channel raw W4 zero-point array used for K-tail padding
     * (matching compiler `pack_weights_w4_to_tiles(..., w_zp_raw=...)`); NULL keeps neutral-nibble
     * padding.
     */
    if (caps == NULL || w_src == NULL || dst_packed == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (group_size > 0u && group_params_ng == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    need = litenpu_packed_weights_w4_bytes(caps, n_channels, k_depth, group_size);
    if (need == 0ULL) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (dst_cap < need || need > (uint64_t)(~(size_t)0u)) {
        return LITENPU_ERR_BOUNDS;
    }

    if (!input_is_packed_nibbles) {
        size_t total_elems = (size_t)n_channels * (size_t)k_depth;
        size_t idx;
        if (is_uint4) {
            const uint8_t *u8_src = (const uint8_t *)w_src;
            for (idx = 0u; idx < total_elems; ++idx) {
                if (u8_src[idx] > 15u) {
                    return LITENPU_ERR_INVALID_ARG;
                }
            }
        } else {
            const int8_t *i8_src = (const int8_t *)w_src;
            for (idx = 0u; idx < total_elems; ++idx) {
                if (i8_src[idx] < -8 || i8_src[idx] > 7) {
                    return LITENPU_ERR_INVALID_ARG;
                }
            }
        }
    }

    tn            = (uint32_t)caps->tile_n;
    tk            = (uint32_t)caps->tile_k;
    sk            = (uint32_t)caps->simd_k;
    ln            = (uint32_t)caps->lanes_n;
    dma_bytes     = (uint32_t)caps->dma_bytes;
    n_pad         = (uint32_t)wp_align_up64((uint64_t)n_channels, tn);
    k_pad         = (uint32_t)wp_align_up64((uint64_t)k_depth,    tk);
    n_tiles       = n_pad / tn;
    num_kt        = k_pad / tk;
    n_groups      = tn / ln;
    ktile_bytes   = (tn * tk) / 2u;
    kt_per_grp    = (group_size > 0u) ? (group_size / tk) : 0u;
    num_k_groups  = (group_size > 0u) ? ((k_pad + group_size - 1u) / group_size) : 0u;
    grp_hdr_bytes = (group_size > 0u)
        ? (uint32_t)wp_align_up64((uint64_t)LITENPU_LOWBIT_GROUP_ENTRY_BYTES * (uint64_t)tn, dma_bytes)
        : 0u;
    row_nib_bytes = (k_depth + 1u) / 2u;
    double_k      = wp_w4_is_double_k(caps);
    neutral_nib   = is_uint4 ? 0x08u : 0x00u;
    dst           = (uint8_t *)dst_packed;
    cursor        = 0u;

    wp_memzero(dst, (size_t)need);

    for (nt = 0u; nt < n_tiles; ++nt) {
        uint32_t kt;
        for (kt = 0u; kt < num_kt; ++kt) {
            uint32_t g_idx = 0u;
            uint8_t *kt_out;
            uint32_t nl;

            if (group_size > 0u) {
                g_idx = kt / kt_per_grp;
                if ((kt % kt_per_grp) == 0u) {
                    for (nl = 0u; nl < tn; ++nl) {
                        uint32_t n  = nt * tn + nl;
                        uint16_t gp = (n < n_channels)
                            ? group_params_ng[(size_t)n * (size_t)num_k_groups + (size_t)g_idx]
                            : 0u;
                        wp_store_le16(dst + cursor + ((size_t)nl * 2u), gp);
                    }
                    cursor += (size_t)grp_hdr_bytes;
                }
            }

            kt_out = dst + cursor;
            for (nl = 0u; nl < tn; ++nl) {
                uint32_t n    = nt * tn + nl;
                uint32_t ng   = nl / ln;
                uint32_t lane = nl % ln;
                uint32_t kl;

                for (kl = 0u; kl < tk; ++kl) {
                    uint32_t k   = kt * tk + kl;
                    uint32_t ks  = kl / sk;
                    uint32_t s   = kl % sk;
                    uint32_t nib_idx;
                    uint8_t  nib;

                    if (n >= n_channels) {
                        nib = neutral_nib;
                    } else if (k < k_depth) {
                        if (input_is_packed_nibbles) {
                            const uint8_t *p_src = (const uint8_t *)w_src;
                            uint8_t rb = p_src[(size_t)n * (size_t)row_nib_bytes + (size_t)(k >> 1)];
                            nib = ((k & 1u) != 0u) ? (uint8_t)((rb >> 4) & 0x0Fu) : (uint8_t)(rb & 0x0Fu);
                        } else if (is_uint4) {
                            const uint8_t *u_src = (const uint8_t *)w_src;
                            nib = (uint8_t)(u_src[(size_t)n * (size_t)k_depth + (size_t)k] & 0x0Fu);
                        } else {
                            const int8_t *i_src = (const int8_t *)w_src;
                            nib = (uint8_t)((uint32_t)(int32_t)i_src[(size_t)n * (size_t)k_depth + (size_t)k] & 0x0Fu);
                        }
                    } else if (group_size > 0u) {
                        /* Pad tail K columns with group's raw ZP nibble so `(w_s4 - g_wzp) == 0`. */
                        uint16_t gp     = group_params_ng[(size_t)n * (size_t)num_k_groups + (size_t)g_idx];
                        uint16_t r6     = (uint16_t)((gp >> 10) & 0x3Fu);
                        int32_t  gz     = (r6 >= 32u) ? ((int32_t)r6 - 64) : (int32_t)r6;
                        int32_t  raw_zp = is_uint4 ? (gz + 8) : gz;
                        nib = (uint8_t)((uint32_t)raw_zp & 0x0Fu);
                    } else if (group_params_ng != NULL) {
                        /*
                         * Optional non-group per-channel raw ZP tail padding: when `group_size == 0`
                         * and `group_params_ng != NULL`, treat it as `[n_channels]` per-channel raw
                         * weight zero-point nibbles (matching compiler `w_zp_raw` K-tail padding so
                         * padded K columns contribute `(w_s4 - wzp) == 0`).
                         */
                        uint16_t zp_word = group_params_ng[(size_t)n];
                        nib = (uint8_t)((uint32_t)zp_word & 0x0Fu);
                    } else {
                        nib = neutral_nib;
                    }

                    nib_idx = double_k
                        ? ((((((ks >> 1) * n_groups + ng) * ln + lane) * 2u + (ks & 1u)) * sk) + s)
                        : ((((ks * n_groups + ng) * ln + lane) * sk) + s);

                    if ((nib_idx & 1u) != 0u) {
                        kt_out[nib_idx >> 1] = (uint8_t)(kt_out[nib_idx >> 1] | (uint8_t)(nib << 4));
                    } else {
                        kt_out[nib_idx >> 1] = (uint8_t)((kt_out[nib_idx >> 1] & 0xF0u) | nib);
                    }
                }
            }
            cursor += (size_t)ktile_bytes;
        }
    }

    return LITENPU_OK;
}

int litenpu_pack_dwconv_weights_i8(
    const litenpu_core_caps_t *caps,
    const int8_t              *w_ckhkw,
    uint32_t                   channels,
    uint32_t                   kh,
    uint32_t                   kw,
    int8_t                     w_zp_shifted,
    void                      *dst_packed,
    uint64_t                   dst_cap)
{
    uint64_t need;
    uint32_t tn;
    uint32_t taps;
    uint32_t n_pad;
    uint32_t n_tiles;
    int8_t  *dst;
    uint32_t nt;

    if (caps == NULL || w_ckhkw == NULL || dst_packed == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    need = litenpu_packed_dwconv_weights_bytes(caps, channels, kh, kw);
    if (need == 0ULL) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (dst_cap < need || need > (uint64_t)(~(size_t)0u)) {
        return LITENPU_ERR_BOUNDS;
    }

    tn      = (uint32_t)caps->tile_n;
    taps    = kh * kw;
    n_pad   = (uint32_t)wp_align_up64((uint64_t)channels, tn);
    n_tiles = n_pad / tn;
    dst     = (int8_t *)dst_packed;

    wp_memzero(dst, (size_t)need);

    for (nt = 0u; nt < n_tiles; ++nt) {
        uint32_t tap;
        for (tap = 0u; tap < taps; ++tap) {
            size_t   dst_base = (((size_t)nt * (size_t)taps) + (size_t)tap) * (size_t)tn;
            uint32_t nl;
            for (nl = 0u; nl < tn; ++nl) {
                uint32_t c = nt * tn + nl;
                if (c < channels) {
                    dst[dst_base + (size_t)nl] = w_ckhkw[(size_t)c * (size_t)taps + (size_t)tap];
                } else {
                    dst[dst_base + (size_t)nl] = w_zp_shifted;
                }
            }
        }
    }

    return LITENPU_OK;
}

int litenpu_pack_epilogue(
    const litenpu_core_caps_t *caps,
    const int32_t             *effective_bias,
    const int32_t             *mult,
    const uint8_t             *rshift,
    const int8_t              *w_zp,
    uint32_t                   n_channels,
    bool                       per_channel,
    void                      *dst_packed,
    uint64_t                   dst_cap)
{
    uint64_t need;
    uint32_t active_recs;
    uint8_t *dst;
    uint32_t i;

    if (caps == NULL || mult == NULL || rshift == NULL || dst_packed == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    need = litenpu_packed_epilogue_bytes(caps, n_channels, per_channel);
    if (need == 0ULL) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (dst_cap < need || need > (uint64_t)(~(size_t)0u)) {
        return LITENPU_ERR_BOUNDS;
    }

    active_recs = per_channel ? n_channels : 1u;
    dst         = (uint8_t *)dst_packed;

    wp_memzero(dst, (size_t)need);

    for (i = 0u; i < active_recs; ++i) {
        uint8_t *rec = dst + ((size_t)i * (size_t)LITENPU_CHANNEL_EPILOGUE_BYTES);
        int32_t  eb  = (effective_bias != NULL) ? effective_bias[i] : 0;
        int32_t  mu  = mult[i];
        uint8_t  rs  = rshift[i];
        int8_t   wz  = (w_zp != NULL) ? w_zp[i] : 0;

        wp_store_le32(rec + 0u, (uint32_t)eb);
        wp_store_le32(rec + 4u, (uint32_t)mu);
        rec[8]  = rs;
        rec[9]  = (uint8_t)wz;
        rec[10] = 0u;
        rec[11] = 0u;
    }

    return LITENPU_OK;
}
