/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Strictly Freestanding C99 bit-exact CPU quantization, dequantization, and
 * operator fallback implementations (`litenpu_cpu_fallback.c`; secondary
 * layout/shape/reduction operators live in `litenpu_cpu_fallback_ops.c`).
 *
 * Zero OS/POSIX/libc/<math.h>/<string.h> dependencies and zero `malloc`/`free`.
 */

#include "litenpu_types.h"

#include "litenpu_cmd_builder.h"
#include "litenpu_cpu_fallback_ops.h"

/* Internal Freestanding Byte, Bit & Fixed-Point Helpers ---------------------------------------- */

/* CPU fallback transpose sub-op id (matches compiler `TRANSPOSE_SUBOP_SWAP_MID`). */
#define CF_TRANSPOSE_SUBOP_SWAP_MID 1u

void cf_memcpy(void *dst, const void *src, size_t n)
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

void cf_memset(void *dst, uint8_t val, size_t n)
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

uint32_t cf_load_le32(const uint8_t *p)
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

void cf_store_le32(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

/* Freestanding binary long division (avoids `__udivdi3`/`__umoddi3`/`__divdi3` on RV32IM) */
uint64_t cf_udiv64(uint64_t num, uint64_t den, uint64_t *rem_out)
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

litenpu_channel_epilogue_t cf_load_epilogue(const void *ptr)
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

int32_t cf_decode_elem(uint8_t raw_byte, bool is_u8)
{
    return is_u8 ? (int32_t)raw_byte : (int32_t)(int8_t)raw_byte;
}

int8_t cf_requantize_scalar(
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

uint8_t cf_requantize_to_byte(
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

uint64_t cf_isqrt_u64(uint64_t n)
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

/* W4A8 & Tile-Packed Weight Helpers ------------------------------------------------------------ */

int32_t cf_decode_nibble_s4(uint8_t nib_u4, bool is_u4)
{
    uint8_t x = (uint8_t)((nib_u4 & 0x0Fu) ^ (is_u4 ? 0x08u : 0x00u));
    return (x >= 8u) ? ((int32_t)x - 16) : (int32_t)x;
}

void cf_decode_group_param_u16(const uint8_t *p, uint32_t *g_mult_out, int32_t *g_wzp_out)
{
    uint16_t w16 = cf_load_le16(p);
    uint16_t r6  = (uint16_t)((w16 >> 10) & 0x3Fu);

    *g_mult_out = (uint32_t)(w16 & 0x03FFu);
    *g_wzp_out  = (r6 >= 32u) ? ((int32_t)r6 - 64) : (int32_t)r6;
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
    lp_layout_weight_loc_t loc;
    uint8_t                raw_b;
    int32_t                ws;
    uint32_t               g_mult = 1u;
    int32_t                g_wzp = 0;
    int                    rc;

    rc = lp_layout_packed_weight_locate(
        tn, tk, simd_k, lanes_n, dma_bytes, double_k ? 1 : 0,
        w_is_4b ? 1 : 0, grp_quant ? 1 : 0, group_size, nl, k_idx, &loc);
    if (rc != LITENPU_OK || loc.valid == 0u) {
        *g_mult_out = 1u;
        return 0;
    }
    raw_b = w_nt_base[(size_t)loc.elem_byte_offset];
    if (!w_is_4b) {
        ws = (int32_t)(int8_t)(w_is_u8 ? (uint8_t)(raw_b ^ 0x80u) : raw_b);
        *g_mult_out = 1u;
        return ws - per_ch_wzp;
    }
    {
        uint8_t nib = (loc.high_nibble != 0u)
            ? (uint8_t)(raw_b >> 4) : (uint8_t)(raw_b & 0x0Fu);
        ws = cf_decode_nibble_s4(nib, w_is_u4);
    }
    if (!grp_quant) {
        *g_mult_out = 1u;
        return ws - per_ch_wzp;
    }
    cf_decode_group_param_u16(w_nt_base + (size_t)loc.group_param_offset,
                              &g_mult, &g_wzp);
    *g_mult_out = g_mult;
    return ws - g_wzp;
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

void cf_setup_out_quant(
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

uint8_t cf_out_tail_byte(const litenpu_cpu_op_desc_t *op)
{
    uint8_t z = (uint8_t)op->out_zp;
    return (op->lut256 != NULL) ? op->lut256[z] : z;
}

litenpu_channel_epilogue_t cf_get_epi(const litenpu_cpu_op_desc_t *op, uint32_t idx)
{
    litenpu_channel_epilogue_t def_epi = { 0, 1, 0u, 0, { 0u, 0u } };
    const uint8_t             *eb;

    if (op->epilogue == NULL) {
        return def_epi;
    }
    eb = (const uint8_t *)op->epilogue;
    return cf_load_epilogue(eb + ((size_t)(op->per_channel ? idx : 0u) * LITENPU_CHANNEL_EPILOGUE_BYTES));
}

bool cf_is_w4_dtype(litenpu_dtype_t dt)
{
    return (dt == LITENPU_DTYPE_INT4 || dt == LITENPU_DTYPE_UINT4);
}

bool cf_is_valid_act_dtype(litenpu_dtype_t dt)
{
    return (dt == LITENPU_DTYPE_INT8 || dt == LITENPU_DTYPE_UINT8);
}

bool cf_is_valid_w_dtype(litenpu_dtype_t dt)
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

static int cf_exec_gemm(
    const litenpu_cpu_op_desc_t *op,
    const litenpu_cpu_exec_layout_t *lay)
{
    uint32_t b;
    uint32_t oh;
    uint32_t ow;
    uint32_t m_rows;
    uint32_t k_cols;
    uint32_t n_cols;
    uint32_t tn;
    uint32_t tk;
    uint32_t simd_k;
    uint32_t lanes_n;
    uint32_t dma_bytes;
    uint32_t k_padded;
    uint32_t nt_id;
    uint32_t nl;
    bool     in_is_u8;
    bool     w_is_u8;
    bool     w_is_4b;
    bool     w_is_u4;
    bool     grp_quant;
    bool     double_k;
    uint64_t nt_bytes;
    bool     out_is_u8;
    int8_t   zp_s8;
    int16_t  cmin_s;
    int16_t  cmax_s;
    uint32_t m;
    int      rc;

    if (op->in1 == NULL || op->weights == NULL || op->out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (!cf_is_valid_act_dtype(op->in1_dtype) || !cf_is_valid_act_dtype(op->out_dtype) ||
        !cf_is_valid_w_dtype(op->w_dtype)) {
        return LITENPU_ERR_UNSUPPORTED_DTYPE;
    }
    if (op->batch == 0u || op->out_h == 0u || op->out_w == 0u) {
        return LITENPU_ERR_BOUNDS;
    }

    b      = op->batch;
    oh     = op->out_h;
    ow     = op->out_w;
    if ((uint64_t)b * (uint64_t)oh * (uint64_t)ow > 0xFFFFFFFFULL) {
        return LITENPU_ERR_BOUNDS;
    }
    m_rows = b * oh * ow;
    k_cols = op->in_c;
    n_cols = op->out_c;
    if (k_cols == 0u || n_cols == 0u) {
        return LITENPU_ERR_BOUNDS;
    }

    tn        = lay->tile_n;
    tk        = lay->tile_k;
    simd_k    = lay->simd_k;
    lanes_n   = lay->lanes_n;
    dma_bytes = lay->dma_bytes;
    if (op->weights_packed) {
        int tile_ok = 0;
        (void)lp_layout_packed_weight_tile_ok(tn, tk, simd_k, lanes_n,
                                              dma_bytes, &tile_ok);
        if (tile_ok == 0) {
            return LITENPU_ERR_INVALID_ARG;
        }
    }

    in_is_u8  = (op->in1_dtype == LITENPU_DTYPE_UINT8);
    w_is_u8   = (op->w_dtype == LITENPU_DTYPE_UINT8);
    w_is_4b   = cf_is_w4_dtype(op->w_dtype);
    w_is_u4   = (op->w_dtype == LITENPU_DTYPE_UINT4);
    grp_quant = (op->group_size > 0u);
    if (grp_quant) {
        int group_ok = 0;
        (void)lp_layout_packed_weight_group_ok(tk, op->group_size,
                                                &group_ok);
        if (!op->weights_packed || !w_is_4b || group_ok == 0) {
            return LITENPU_ERR_INVALID_ARG;
        }
    }

    k_padded = lay->k_padded;
    if (op->weights_packed && k_padded == 0u) {
        return LITENPU_ERR_BAD_PLAN;
    }
    {
        int dk = 0;
        (void)lp_layout_w4_is_double_k(tk, simd_k, lanes_n, dma_bytes, &dk);
        double_k = (dk != 0);
    }
    nt_bytes = 0ULL;
    if (op->weights_packed) {
        rc = lp_layout_packed_weight_tile_bytes(
            tn, tk, dma_bytes, k_padded, w_is_4b ? 1 : 0,
            grp_quant ? 1 : 0, op->group_size, &nt_bytes);
        if (rc != LITENPU_OK) {
            return rc;
        }
    }
    cf_setup_out_quant(op, &out_is_u8, &zp_s8, &cmin_s, &cmax_s);

    {
        uint8_t tail_b = cf_out_tail_byte(op);

        for (m = 0u; m < m_rows; ++m) {
            uint32_t oc;

            for (oc = 0u; oc < n_cols; ++oc) {
                litenpu_channel_epilogue_t epi = cf_get_epi(op, oc);
                int32_t wzp_ch = (op->asym_w_zp && !grp_quant) ? (int32_t)epi.w_zp : 0;
                int32_t acc    = 0;
                uint64_t weight_off = 0ULL;
                int      has_weight_off = 0;

                if (op->weights_packed) {
                    const uint8_t *w_nt;
                    uint64_t off_mul;
                    rc = lp_layout_tile_split(oc, tn, &nt_id, &nl);
                    if (rc != LITENPU_OK) {
                        return rc;
                    }
                    rc = lp_layout_weight_block_offset(nt_id, nt_bytes,
                                                       &off_mul);
                    if (rc != LITENPU_OK) {
                        return rc;
                    }
                    w_nt = (const uint8_t *)op->weights + (size_t)off_mul;
                    weight_off = off_mul;
                    has_weight_off = 1;

                    if (!grp_quant) {
                        uint32_t k;
                        for (k = 0u; k < k_cols; ++k) {
                            uint8_t rx = 0u;
                            int32_t xs;
                            uint32_t gm = 1u;
                            int32_t  wd;
                            rc = lp_layout_matrix_read_byte(&lay->in1,
                                (const uint8_t *)op->in1, m, k, &rx);
                            if (rc != LITENPU_OK) {
                                return rc;
                            }
                            xs = (int32_t)(int8_t)(in_is_u8 ? (uint8_t)(rx ^ 0x80u) : rx);
                            wd = cf_read_packed_w_diff_and_mult(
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
                                uint8_t rx = 0u;
                                int32_t xs;
                                int32_t wd;
                                rc = lp_layout_matrix_read_byte(&lay->in1,
                                    (const uint8_t *)op->in1, m, k, &rx);
                                if (rc != LITENPU_OK) {
                                    return rc;
                                }
                                xs = (int32_t)(int8_t)(in_is_u8 ? (uint8_t)(rx ^ 0x80u) : rx);
                                wd = cf_read_packed_w_diff_and_mult(
                                    w_nt, tn, tk, simd_k, lanes_n, dma_bytes, double_k,
                                    w_is_4b, w_is_u4, w_is_u8, true, op->group_size, 0, nl, k, &gm);
                                dot_g += xs * wd;
                            }
                            acc = (int32_t)((uint32_t)acc + (uint32_t)(dot_g * (int32_t)gm));
                        }
                    }
                    (void)weight_off;
                    (void)has_weight_off;
                } else {
                    const uint8_t *w_row;
                    uint64_t       w_row_off = 0ULL;
                    uint32_t       k;
                    rc = lp_layout_weight_block_offset(oc, (uint64_t)k_cols,
                                                       &w_row_off);
                    if (rc != LITENPU_OK) {
                        return rc;
                    }
                    w_row = (const uint8_t *)op->weights + (size_t)w_row_off;
                    for (k = 0u; k < k_cols; ++k) {
                        uint8_t rx = 0u;
                        int32_t xs;
                        int32_t wd;
                        rc = lp_layout_matrix_read_byte(&lay->in1,
                            (const uint8_t *)op->in1, m, k, &rx);
                        if (rc != LITENPU_OK) {
                            return rc;
                        }
                        xs = (int32_t)(int8_t)(in_is_u8 ? (uint8_t)(rx ^ 0x80u) : rx);
                        wd = cf_read_raw_w_diff(w_row, k, w_is_4b, w_is_u4, w_is_u8, wzp_ch);
                        acc = (int32_t)((uint32_t)acc + (uint32_t)(xs * wd));
                    }
                }

                {
                    int8_t  q_s8  = cf_requantize_scalar(acc, epi.effective_bias, epi.mult, epi.rshift, zp_s8, cmin_s, cmax_s);
                    uint8_t pre_b = out_is_u8 ? (uint8_t)((uint8_t)q_s8 ^ 0x80u) : (uint8_t)q_s8;
                    uint8_t out_b = (op->lut256 != NULL) ? op->lut256[pre_b] : pre_b;
                    rc = lp_layout_matrix_write_group_byte(
                        &lay->out, (uint8_t *)op->out, m, 0u, oc, out_b);
                    if (rc != LITENPU_OK) {
                        return rc;
                    }
                }
            }
            rc = lp_layout_matrix_finish_row(
                &lay->out, (uint8_t *)op->out, m, tail_b);
            if (rc != LITENPU_OK) {
                return rc;
            }
        }
    }
    return LITENPU_OK;
}

static int cf_exec_conv2d(
    const litenpu_cpu_op_desc_t *op,
    const litenpu_cpu_exec_layout_t *lay)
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
    uint64_t nt_bytes;
    uint8_t  in_zp_b;
    bool     out_is_u8;
    int8_t   zp_s8;
    int16_t  cmin_s;
    int16_t  cmax_s;
    uint32_t b;
    int      rc;

    if (op->in1 == NULL || op->weights == NULL || op->out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (!cf_is_valid_act_dtype(op->in1_dtype) || !cf_is_valid_act_dtype(op->out_dtype) ||
        !cf_is_valid_w_dtype(op->w_dtype)) {
        return LITENPU_ERR_UNSUPPORTED_DTYPE;
    }
    if (op->batch == 0u) {
        return LITENPU_ERR_BOUNDS;
    }

    batch = op->batch;
    kh    = (uint32_t)op->kh;
    kw    = (uint32_t)op->kw;
    sh    = (uint32_t)op->stride_h;
    sw    = (uint32_t)op->stride_w;
    dh    = (uint32_t)op->dilation_h;
    dw    = (uint32_t)op->dilation_w;
    pad_t = (int32_t)op->pad_top;
    pad_l = (int32_t)op->pad_left;
    in_h  = op->in_h;
    in_w  = op->in_w;
    in_c  = op->in_c;
    out_h = op->out_h;
    out_w = op->out_w;
    out_c = op->out_c;
    if (kh == 0u || kw == 0u || sh == 0u || sw == 0u ||
        dh == 0u || dw == 0u ||
        in_h == 0u || in_w == 0u || in_c == 0u ||
        out_h == 0u || out_w == 0u || out_c == 0u) {
        return LITENPU_ERR_BOUNDS;
    }

    tn        = lay->tile_n;
    tk        = lay->tile_k;
    simd_k    = lay->simd_k;
    lanes_n   = lay->lanes_n;
    dma_bytes = lay->dma_bytes;
    if (op->weights_packed) {
        int tile_ok = 0;
        (void)lp_layout_packed_weight_tile_ok(tn, tk, simd_k, lanes_n,
                                              dma_bytes, &tile_ok);
        if (tile_ok == 0) {
            return LITENPU_ERR_INVALID_ARG;
        }
    }

    {
        uint32_t groups = (op->groups > 0u) ? op->groups : 1u;
        uint32_t c_in_g;
        uint32_t c_out_g;
        uint32_t n_pad_g;
        uint32_t n_tiles_g;
        uint32_t c_k_step;
        uint32_t k_total_raw;
        uint8_t  tail_b;

        if (lp_layout_group_channels(in_c, out_c, groups,
                                     &c_in_g, &c_out_g) != LITENPU_OK) {
            return LITENPU_ERR_BOUNDS;
        }
        n_pad_g     = lay->group_padded_cols;
        n_tiles_g   = lay->group_tiles;
        if (n_pad_g < c_out_g || n_tiles_g == 0u) {
            return LITENPU_ERR_BAD_PLAN;
        }
        if (lp_layout_conv_group_k_step(c_in_g, tk,
                                        op->weights_packed ? 1 : 0,
                                        op->spatial_im2col_packed ? 1 : 0,
                                        &c_k_step) != LITENPU_OK) {
            return LITENPU_ERR_INVALID_ARG;
        }

        in_is_u8  = (op->in1_dtype == LITENPU_DTYPE_UINT8);
        w_is_u8   = (op->w_dtype == LITENPU_DTYPE_UINT8);
        w_is_4b   = cf_is_w4_dtype(op->w_dtype);
        w_is_u4   = (op->w_dtype == LITENPU_DTYPE_UINT4);
        grp_quant = (op->group_size > 0u);
        if (grp_quant) {
            int group_ok = 0;
            (void)lp_layout_packed_weight_group_ok(tk, op->group_size,
                                                    &group_ok);
            if (!op->weights_packed || !w_is_4b || group_ok == 0) {
                return LITENPU_ERR_INVALID_ARG;
            }
        }

        if (lp_layout_conv_weight_k_total(kh, kw, c_in_g,
                                          &k_total_raw) != LITENPU_OK) {
            return LITENPU_ERR_BOUNDS;
        }
        k_padded    = lay->k_padded;
        if (op->weights_packed && k_padded == 0u) {
            return LITENPU_ERR_BAD_PLAN;
        }
        {
            int dk = 0;
            (void)lp_layout_w4_is_double_k(tk, simd_k, lanes_n, dma_bytes,
                                           &dk);
            double_k = (dk != 0);
        }
        nt_bytes    = 0ULL;
        if (op->weights_packed) {
            rc = lp_layout_packed_weight_tile_bytes(
                tn, tk, dma_bytes, k_padded, w_is_4b ? 1 : 0,
                grp_quant ? 1 : 0, op->group_size, &nt_bytes);
            if (rc != LITENPU_OK) {
                return rc;
            }
        }
        in_zp_b     = (uint8_t)op->in1_zp;
        cf_setup_out_quant(op, &out_is_u8, &zp_s8, &cmin_s, &cmax_s);
        tail_b      = cf_out_tail_byte(op);

        for (b = 0u; b < batch; ++b) {
            uint32_t oh_i;
            for (oh_i = 0u; oh_i < out_h; ++oh_i) {
                uint32_t ow_i;
                for (ow_i = 0u; ow_i < out_w; ++ow_i) {
                    uint32_t m_pix = (oh_i * out_w) + ow_i;
                    uint32_t out_row = b * (out_h * out_w) + m_pix;
                    uint32_t g;

                    for (g = 0u; g < groups; ++g) {
                        const uint8_t *w_g_base;
                        uint64_t       w_g_off = 0ULL;
                        uint64_t       c_in_off64 = 0ULL;
                        uint32_t       c_in_off;
                        uint32_t       oc_g;
                        rc = lp_layout_conv_group_weight_base(
                            g, c_out_g, k_total_raw, n_tiles_g, nt_bytes,
                            op->weights_packed ? 1 : 0, &w_g_off);
                        if (rc != LITENPU_OK) {
                            return rc;
                        }
                        w_g_base = (const uint8_t *)op->weights + (size_t)w_g_off;
                        rc = lp_layout_weight_block_offset(
                            g, op->spatial_im2col_packed
                                ? (uint64_t)c_k_step : (uint64_t)c_in_g,
                            &c_in_off64);
                        if (rc != LITENPU_OK || c_in_off64 > 0xFFFFFFFFULL) {
                            return LITENPU_ERR_BOUNDS;
                        }
                        c_in_off = (uint32_t)c_in_off64;

                        for (oc_g = 0u; oc_g < c_out_g; ++oc_g) {
                            uint32_t                   epi_idx = 0u;
                            litenpu_channel_epilogue_t epi;
                            int32_t                    wzp_ch;
                            const uint8_t             *w_nt;
                            uint32_t                   oc_nt = 0u;
                            uint32_t                   nl     = 0u;
                            int32_t                    acc    = 0;
                            uint32_t                   kh_i;

                            rc = lp_layout_group_channel_index(
                                g, op->epi_group_padded ? n_pad_g : c_out_g,
                                oc_g, &epi_idx);
                            if (rc != LITENPU_OK) {
                                return rc;
                            }
                            epi = cf_get_epi(op, epi_idx);
                            wzp_ch = (op->asym_w_zp && !grp_quant) ? (int32_t)epi.w_zp : 0;
                            if (op->weights_packed) {
                                uint64_t w_nt_off = 0ULL;
                                rc = lp_layout_tile_split(oc_g, tn, &oc_nt, &nl);
                                if (rc != LITENPU_OK) {
                                    return rc;
                                }
                                rc = lp_layout_weight_block_offset(oc_nt, nt_bytes,
                                                                   &w_nt_off);
                                if (rc != LITENPU_OK) {
                                    return rc;
                                }
                                w_nt = w_g_base + (size_t)w_nt_off;
                            } else {
                                uint64_t w_nt_off = 0ULL;
                                rc = lp_layout_weight_block_offset(
                                    oc_g, (uint64_t)k_total_raw, &w_nt_off);
                                if (rc != LITENPU_OK) {
                                    return rc;
                                }
                                w_nt = w_g_base + (size_t)w_nt_off;
                            }

                            for (kh_i = 0u; kh_i < kh; ++kh_i) {
                                int32_t  ih = (int32_t)(oh_i * sh + kh_i * dh) - pad_t;
                                uint32_t kw_i;
                                for (kw_i = 0u; kw_i < kw; ++kw_i) {
                                    int32_t        iw    = (int32_t)(ow_i * sw + kw_i * dw) - pad_l;
                                    bool           inb   = (ih >= 0 && ih < (int32_t)in_h && iw >= 0 && iw < (int32_t)in_w);
                                    uint32_t       k_tap = 0u;
                                    uint32_t       in_row = b * (in_h * in_w) +
                                        (inb ? (((uint32_t)ih * in_w) + (uint32_t)iw) : 0u);
                                    uint32_t       ic;
                                    rc = lp_layout_conv_tap_k_index(
                                        kh_i, kw, kw_i, c_k_step, &k_tap);
                                    if (rc != LITENPU_OK) {
                                        return rc;
                                    }

                                    for (ic = 0u; ic < c_in_g; ++ic) {
                                        uint8_t rx;
                                        int32_t xs;
                                        int32_t contrib;
                                        if (!inb) {
                                            rx = in_zp_b;
                                        } else {
                                            rc = lp_layout_matrix_read_byte(
                                                &lay->in1, (const uint8_t *)op->in1,
                                                in_row, c_in_off + ic, &rx);
                                            if (rc != LITENPU_OK) {
                                                return rc;
                                            }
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
                                rc = lp_layout_matrix_write_group_byte(
                                    &lay->out, (uint8_t *)op->out, out_row,
                                    g, oc_g, out_b);
                                if (rc != LITENPU_OK) {
                                    return rc;
                                }
                            }
                        }
                    }
                    rc = lp_layout_matrix_finish_row(
                        &lay->out, (uint8_t *)op->out, out_row, tail_b);
                    if (rc != LITENPU_OK) {
                        return rc;
                    }
                }
            }
        }
    }
    return LITENPU_OK;
}

static int cf_exec_dwconv2d(
    const litenpu_cpu_op_desc_t *op,
    const litenpu_cpu_exec_layout_t *lay)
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
    uint32_t tn;
    uint32_t taps;
    bool     in_is_u8;
    bool     w_is_u8;
    uint8_t  in_zp_b;
    bool     out_is_u8;
    int8_t   zp_s8;
    int16_t  cmin_s;
    int16_t  cmax_s;
    uint32_t b;
    int      rc;

    if (op->in1 == NULL || op->weights == NULL || op->out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (!cf_is_valid_act_dtype(op->in1_dtype) || !cf_is_valid_act_dtype(op->out_dtype) ||
        !cf_is_valid_act_dtype(op->w_dtype)) {
        return LITENPU_ERR_UNSUPPORTED_DTYPE;
    }
    if (op->batch == 0u) {
        return LITENPU_ERR_BOUNDS;
    }

    batch = op->batch;
    kh    = (uint32_t)op->kh;
    kw    = (uint32_t)op->kw;
    sh    = (uint32_t)op->stride_h;
    sw    = (uint32_t)op->stride_w;
    dh    = (uint32_t)op->dilation_h;
    dw    = (uint32_t)op->dilation_w;
    pad_t = (int32_t)op->pad_top;
    pad_l = (int32_t)op->pad_left;
    ch    = op->in_c;
    in_h  = op->in_h;
    in_w  = op->in_w;
    out_h = op->out_h;
    out_w = op->out_w;
    if (kh == 0u || kw == 0u || sh == 0u || sw == 0u ||
        dh == 0u || dw == 0u ||
        ch == 0u || ch != op->out_c || in_h == 0u || in_w == 0u ||
        out_h == 0u || out_w == 0u) {
        return LITENPU_ERR_BOUNDS;
    }

    tn       = lay->tile_n;
    if (op->weights_packed && tn == 0u) {
        return LITENPU_ERR_INVALID_ARG;
    }
    taps     = kh * kw;
    in_is_u8 = (op->in1_dtype == LITENPU_DTYPE_UINT8);
    w_is_u8  = (op->w_dtype == LITENPU_DTYPE_UINT8);
    in_zp_b  = (uint8_t)op->in1_zp;
    cf_setup_out_quant(op, &out_is_u8, &zp_s8, &cmin_s, &cmax_s);

    for (b = 0u; b < batch; ++b) {
        uint32_t c;
        for (c = 0u; c < ch; ++c) {
            uint32_t nt = 0u;
            uint32_t nl = 0u;
            litenpu_channel_epilogue_t epi;
            int32_t  wzp;
            uint32_t oh_i;
            if (op->weights_packed) {
                rc = lp_layout_tile_split(c, tn, &nt, &nl);
                if (rc != LITENPU_OK) {
                    return rc;
                }
            }
            epi = cf_get_epi(op, c);
            wzp = op->asym_w_zp ? (int32_t)epi.w_zp : 0;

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
                            uint8_t raw_x = in_zp_b;
                            int32_t x_s8;
                            uint8_t raw_w;
                            int32_t w_s8;
                            if (ih >= 0 && ih < (int32_t)in_h &&
                                iw >= 0 && iw < (int32_t)in_w) {
                                uint32_t in_row = b * (in_h * in_w) +
                                    ((uint32_t)ih * in_w) + (uint32_t)iw;
                                rc = lp_layout_matrix_read_byte(
                                    &lay->in1, (const uint8_t *)op->in1,
                                    in_row, c, &raw_x);
                                if (rc != LITENPU_OK) {
                                    return rc;
                                }
                            }
                            x_s8 = (int32_t)(int8_t)(in_is_u8 ? (uint8_t)(raw_x ^ 0x80u) : raw_x);
                            raw_w = op->weights_packed
                                ? ((const uint8_t *)op->weights)[((((size_t)nt * taps) + tap_idx) * tn) + nl]
                                : ((const uint8_t *)op->weights)[((size_t)c * taps) + tap_idx];
                            w_s8  = (int32_t)(int8_t)(w_is_u8 ? (uint8_t)(raw_w ^ 0x80u) : raw_w);
                            acc += x_s8 * (w_s8 - wzp);
                        }
                    }

                    {
                        int8_t  q_s8  = cf_requantize_scalar(acc, epi.effective_bias, epi.mult, epi.rshift, zp_s8, cmin_s, cmax_s);
                        uint8_t pre_b = out_is_u8 ? (uint8_t)((uint8_t)q_s8 ^ 0x80u) : (uint8_t)q_s8;
                        uint8_t out_b = (op->lut256 != NULL) ? op->lut256[pre_b] : pre_b;
                        uint32_t out_row = b * (out_h * out_w) + ((oh_i * out_w) + ow_i);
                        rc = lp_layout_matrix_write_group_byte(
                            &lay->out, (uint8_t *)op->out, out_row, 0u, c, out_b);
                        if (rc != LITENPU_OK) {
                            return rc;
                        }
                    }
                }
            }
        }
        {
            uint32_t m_tot = out_h * out_w;
            uint32_t m_i;
            uint8_t  tail_b = cf_out_tail_byte(op);
            for (m_i = 0u; m_i < m_tot; ++m_i) {
                uint32_t out_row = b * m_tot + m_i;
                rc = lp_layout_matrix_finish_row(
                    &lay->out, (uint8_t *)op->out, out_row, tail_b);
                if (rc != LITENPU_OK) {
                    return rc;
                }
            }
        }
    }
    return LITENPU_OK;
}

static int cf_exec_maxpool2d(
    const litenpu_cpu_op_desc_t *op,
    const litenpu_cpu_exec_layout_t *lay,
    bool is_global)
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
    bool     in_is_u8;
    bool     pre_is_u8;
    int32_t  min_init;
    bool     do_rescale;
    litenpu_channel_epilogue_t epi;
    uint32_t b;
    uint8_t  tail_b;
    int      rc;

    if (op->in1 == NULL || op->out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (!cf_is_valid_act_dtype(op->in1_dtype) || !cf_is_valid_act_dtype(op->out_dtype)) {
        return LITENPU_ERR_UNSUPPORTED_DTYPE;
    }
    if (op->batch == 0u) {
        return LITENPU_ERR_BOUNDS;
    }

    batch = op->batch;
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
        kh    = (uint32_t)op->kh;
        kw    = (uint32_t)op->kw;
        sh    = (uint32_t)op->stride_h;
        sw    = (uint32_t)op->stride_w;
        dh    = (uint32_t)op->dilation_h;
        dw    = (uint32_t)op->dilation_w;
        pad_t = (int32_t)op->pad_top;
        pad_l = (int32_t)op->pad_left;
        if (kh == 0u || kw == 0u || sh == 0u || sw == 0u || dh == 0u || dw == 0u) {
            return LITENPU_ERR_BOUNDS;
        }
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
    tail_b = cf_out_tail_byte(op);

    for (b = 0u; b < batch; ++b) {
        uint32_t oh_i;
        for (oh_i = 0u; oh_i < out_h; ++oh_i) {
            uint32_t ow_i;
            for (ow_i = 0u; ow_i < out_w; ++ow_i) {
                uint32_t out_row = b * (out_h * out_w) + ((oh_i * out_w) + ow_i);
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
                                uint8_t raw = 0u;
                                uint32_t in_row = b * (in_h * in_w) +
                                    ((uint32_t)ih * in_w) + (uint32_t)iw;
                                rc = lp_layout_matrix_read_byte(
                                    &lay->in1, (const uint8_t *)op->in1,
                                    in_row, c, &raw);
                                if (rc != LITENPU_OK) {
                                    return rc;
                                }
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
                        rc = lp_layout_matrix_write_group_byte(
                            &lay->out, (uint8_t *)op->out, out_row, 0u, c,
                            (op->lut256 != NULL) ? op->lut256[pre_b] : pre_b);
                        if (rc != LITENPU_OK) {
                            return rc;
                        }
                    }
                }
                rc = lp_layout_matrix_finish_row(
                    &lay->out, (uint8_t *)op->out, out_row, tail_b);
                if (rc != LITENPU_OK) {
                    return rc;
                }
            }
        }
    }
    return LITENPU_OK;
}

static int cf_exec_avgpool2d(
    const litenpu_cpu_op_desc_t *op,
    const litenpu_cpu_exec_layout_t *lay,
    bool is_global)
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
    int32_t  denom;
    bool     in_is_u8;
    bool     out_is_u8;
    int32_t  in_zp_v;
    int32_t  out_zp_v;
    bool     has_epi;
    litenpu_channel_epilogue_t epi;
    uint32_t b;
    uint8_t  tail_b;
    int      rc;

    if (op->in1 == NULL || op->out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (!cf_is_valid_act_dtype(op->in1_dtype) || !cf_is_valid_act_dtype(op->out_dtype)) {
        return LITENPU_ERR_UNSUPPORTED_DTYPE;
    }
    if (op->batch == 0u) {
        return LITENPU_ERR_BOUNDS;
    }

    batch = op->batch;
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
        kh    = (uint32_t)op->kh;
        kw    = (uint32_t)op->kw;
        sh    = (uint32_t)op->stride_h;
        sw    = (uint32_t)op->stride_w;
        pad_t = (int32_t)op->pad_top;
        pad_l = (int32_t)op->pad_left;
        if (kh == 0u || kw == 0u || sh == 0u || sw == 0u) {
            return LITENPU_ERR_BOUNDS;
        }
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
    tail_b = cf_out_tail_byte(op);

    for (b = 0u; b < batch; ++b) {
        uint32_t oh_i;
        for (oh_i = 0u; oh_i < out_h; ++oh_i) {
            uint32_t ow_i;
            for (ow_i = 0u; ow_i < out_w; ++ow_i) {
                uint32_t out_row = b * (out_h * out_w) + ((oh_i * out_w) + ow_i);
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
                                uint8_t raw = 0u;
                                uint32_t in_row = b * (in_h * in_w) +
                                    ((uint32_t)ih * in_w) + (uint32_t)iw;
                                rc = lp_layout_matrix_read_byte(
                                    &lay->in1, (const uint8_t *)op->in1,
                                    in_row, c, &raw);
                                if (rc != LITENPU_OK) {
                                    return rc;
                                }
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
                        rc = lp_layout_matrix_write_group_byte(
                            &lay->out, (uint8_t *)op->out, out_row, 0u, c,
                            (op->lut256 != NULL) ? op->lut256[pre_b] : pre_b);
                        if (rc != LITENPU_OK) {
                            return rc;
                        }
                    }
                }
                rc = lp_layout_matrix_finish_row(
                    &lay->out, (uint8_t *)op->out, out_row, tail_b);
                if (rc != LITENPU_OK) {
                    return rc;
                }
            }
        }
    }
    return LITENPU_OK;
}

static int cf_exec_elemwise(
    const litenpu_cpu_op_desc_t *op,
    const litenpu_cpu_exec_layout_t *lay,
    bool is_mul)
{
    uint32_t b;
    uint32_t oh;
    uint32_t ow;
    uint32_t m_rows;
    uint32_t ch;
    bool     in1_is_u8;
    bool     in2_is_u8;
    bool     out_is_u8;
    int8_t   zp_s8;
    int16_t  cmin_s;
    int16_t  cmax_s;
    litenpu_channel_epilogue_t rec0;
    litenpu_channel_epilogue_t rec1;
    uint32_t m;
    uint8_t  tail_b;
    int      rc;

    if (op->in1 == NULL || op->in2 == NULL || op->out == NULL || op->epilogue == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (!cf_is_valid_act_dtype(op->in1_dtype) || !cf_is_valid_act_dtype(op->in2_dtype) ||
        !cf_is_valid_act_dtype(op->out_dtype)) {
        return LITENPU_ERR_UNSUPPORTED_DTYPE;
    }
    if (op->batch == 0u || op->out_h == 0u || op->out_w == 0u) {
        return LITENPU_ERR_BOUNDS;
    }

    b      = op->batch;
    oh     = op->out_h;
    ow     = op->out_w;
    m_rows = b * oh * ow;
    ch     = op->out_c;
    if (ch == 0u) {
        return LITENPU_ERR_BOUNDS;
    }

    in1_is_u8 = (op->in1_dtype == LITENPU_DTYPE_UINT8);
    in2_is_u8 = (op->in2_dtype == LITENPU_DTYPE_UINT8);
    cf_setup_out_quant(op, &out_is_u8, &zp_s8, &cmin_s, &cmax_s);

    rec0 = cf_load_epilogue(op->epilogue);
    rec1 = cf_load_epilogue((const uint8_t *)op->epilogue + LITENPU_CHANNEL_EPILOGUE_BYTES);
    tail_b = cf_out_tail_byte(op);

    if (!is_mul) {
        uint8_t r1 = (rec0.rshift > 62u) ? 0u : rec0.rshift;
        uint8_t r2 = (rec1.rshift > 62u) ? 0u : rec1.rshift;

        for (m = 0u; m < m_rows; ++m) {
            uint32_t c;
            uint32_t r2_row = op->broadcast_in2 ? 0u : m;
            for (c = 0u; c < ch; ++c) {
                uint8_t raw1 = 0u;
                uint8_t raw2 = 0u;
                int8_t  a1;
                int8_t  a2;
                int64_t d1;
                int64_t d2;
                int64_t p1;
                int64_t p2;
                int64_t sh1;
                int64_t sh2;
                int64_t y_s;
                uint8_t pre_b;
                rc = lp_layout_matrix_read_byte(&lay->in1, (const uint8_t *)op->in1, m, c, &raw1);
                if (rc != LITENPU_OK) {
                    return rc;
                }
                rc = lp_layout_matrix_read_byte(&lay->in2, (const uint8_t *)op->in2, r2_row, c, &raw2);
                if (rc != LITENPU_OK) {
                    return rc;
                }
                a1  = (int8_t)(in1_is_u8 ? (uint8_t)(raw1 ^ 0x80u) : raw1);
                a2  = (int8_t)(in2_is_u8 ? (uint8_t)(raw2 ^ 0x80u) : raw2);
                d1  = (int64_t)a1 + (int64_t)rec0.effective_bias;
                d2  = (int64_t)a2 + (int64_t)rec1.effective_bias;
                p1  = (rec0.rshift > 62u) ? 0 : (d1 * (int64_t)rec0.mult);
                p2  = (rec1.rshift > 62u) ? 0 : (d2 * (int64_t)rec1.mult);
                sh1 = (r1 > 0u) ? ((p1 + ((int64_t)1 << (r1 - 1u))) >> r1) : p1;
                sh2 = (r2 > 0u) ? ((p2 + ((int64_t)1 << (r2 - 1u))) >> r2) : p2;
                y_s = sh1 + sh2 + (int64_t)zp_s8;

                if (y_s < (int64_t)cmin_s) {
                    y_s = (int64_t)cmin_s;
                }
                if (y_s > (int64_t)cmax_s) {
                    y_s = (int64_t)cmax_s;
                }
                pre_b   = out_is_u8 ? (uint8_t)((uint8_t)(int8_t)y_s ^ 0x80u) : (uint8_t)(int8_t)y_s;
                rc = lp_layout_matrix_write_group_byte(
                    &lay->out, (uint8_t *)op->out, m, 0u, c,
                    (op->lut256 != NULL) ? op->lut256[pre_b] : pre_b);
                if (rc != LITENPU_OK) {
                    return rc;
                }
            }
            rc = lp_layout_matrix_finish_row(&lay->out, (uint8_t *)op->out, m, tail_b);
            if (rc != LITENPU_OK) {
                return rc;
            }
        }
    } else {
        int32_t zp1_v = in1_is_u8 ? (int32_t)(uint8_t)op->in1_zp : op->in1_zp;
        int32_t zp2_v = in2_is_u8 ? (int32_t)(uint8_t)op->in2_zp : op->in2_zp;

        for (m = 0u; m < m_rows; ++m) {
            uint32_t c;
            uint32_t r2_row = op->broadcast_in2 ? 0u : m;
            for (c = 0u; c < ch; ++c) {
                uint8_t raw1 = 0u;
                uint8_t raw2 = 0u;
                int32_t x1_v;
                int32_t x2_v;
                int32_t prod;
                int8_t  q_s8;
                uint8_t pre_b;
                rc = lp_layout_matrix_read_byte(&lay->in1, (const uint8_t *)op->in1, m, c, &raw1);
                if (rc != LITENPU_OK) {
                    return rc;
                }
                rc = lp_layout_matrix_read_byte(&lay->in2, (const uint8_t *)op->in2, r2_row, c, &raw2);
                if (rc != LITENPU_OK) {
                    return rc;
                }
                x1_v  = cf_decode_elem(raw1, in1_is_u8);
                x2_v  = cf_decode_elem(raw2, in2_is_u8);
                prod  = (x1_v - zp1_v) * (x2_v - zp2_v);
                q_s8  = cf_requantize_scalar(prod, rec0.effective_bias, rec0.mult, rec0.rshift, zp_s8, cmin_s, cmax_s);
                pre_b = out_is_u8 ? (uint8_t)((uint8_t)q_s8 ^ 0x80u) : (uint8_t)q_s8;
                rc = lp_layout_matrix_write_group_byte(
                    &lay->out, (uint8_t *)op->out, m, 0u, c,
                    (op->lut256 != NULL) ? op->lut256[pre_b] : pre_b);
                if (rc != LITENPU_OK) {
                    return rc;
                }
            }
            rc = lp_layout_matrix_finish_row(&lay->out, (uint8_t *)op->out, m, tail_b);
            if (rc != LITENPU_OK) {
                return rc;
            }
        }
    }
    return LITENPU_OK;
}

static int cf_exec_lut_act(
    const litenpu_cpu_op_desc_t *op,
    const litenpu_cpu_exec_layout_t *lay)
{
    uint32_t b;
    uint32_t oh;
    uint32_t ow;
    uint32_t m_rows;
    uint32_t ch;
    uint32_t m;
    uint8_t  tail_b;
    int      rc;

    if (op->in1 == NULL || op->lut256 == NULL || op->out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (op->batch == 0u || op->out_h == 0u || op->out_w == 0u) {
        return LITENPU_ERR_BOUNDS;
    }

    b      = op->batch;
    oh     = op->out_h;
    ow     = op->out_w;
    m_rows = b * oh * ow;
    ch     = op->out_c;
    if (ch == 0u) {
        return LITENPU_ERR_BOUNDS;
    }
    tail_b = cf_out_tail_byte(op);

    for (m = 0u; m < m_rows; ++m) {
        uint32_t c;
        for (c = 0u; c < ch; ++c) {
            uint8_t raw = 0u;
            rc = lp_layout_matrix_read_byte(&lay->in1, (const uint8_t *)op->in1, m, c, &raw);
            if (rc != LITENPU_OK) {
                return rc;
            }
            rc = lp_layout_matrix_write_group_byte(
                &lay->out, (uint8_t *)op->out, m, 0u, c, op->lut256[raw]);
            if (rc != LITENPU_OK) {
                return rc;
            }
        }
        rc = lp_layout_matrix_finish_row(&lay->out, (uint8_t *)op->out, m, tail_b);
        if (rc != LITENPU_OK) {
            return rc;
        }
    }
    return LITENPU_OK;
}

static int cf_exec_bmm(
    const litenpu_cpu_op_desc_t *op,
    const litenpu_cpu_exec_layout_t *lay)
{
    uint32_t batch;
    uint32_t oh;
    uint32_t ow;
    uint32_t m_per_batch;
    uint32_t k_cols;
    uint32_t n_cols;
    uint32_t b_rows;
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
    uint8_t  tail_b;
    int      rc;

    if (op->in1 == NULL || op->in2 == NULL || op->out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (!cf_is_valid_act_dtype(op->in1_dtype) || !cf_is_valid_act_dtype(op->in2_dtype) ||
        !cf_is_valid_act_dtype(op->out_dtype)) {
        return LITENPU_ERR_UNSUPPORTED_DTYPE;
    }
    if (op->batch == 0u || op->out_h == 0u || op->out_w == 0u) {
        return LITENPU_ERR_BOUNDS;
    }

    batch       = op->batch;
    oh          = op->out_h;
    ow          = op->out_w;
    m_per_batch = oh * ow;
    k_cols      = op->in_c;
    n_cols      = op->out_c;
    if (k_cols == 0u || n_cols == 0u) {
        return LITENPU_ERR_BOUNDS;
    }

    b_rows = op->transpose_b ? n_cols : k_cols;
    kv_repeat = (op->aux_param > 1u) ? op->aux_param : 1u;
    in1_is_u8 = (op->in1_dtype == LITENPU_DTYPE_UINT8);
    in2_is_u8 = (op->in2_dtype == LITENPU_DTYPE_UINT8);
    zp1_v     = in1_is_u8 ? (int32_t)(uint8_t)op->in1_zp : op->in1_zp;
    zp2_v     = in2_is_u8 ? (int32_t)(uint8_t)op->in2_zp : op->in2_zp;
    cf_setup_out_quant(op, &out_is_u8, &zp_s8, &cmin_s, &cmax_s);
    tail_b    = cf_out_tail_byte(op);

    {
        int32_t zp_bias = 0;
        if (op->bmm_zp_bias_already_in_epi) {
            uint32_t k_eff = (op->k_padded_override > 0u) ? op->k_padded_override : k_cols;
            int32_t  za_s8 = (int32_t)(int8_t)(in1_is_u8 ? ((uint8_t)op->in1_zp ^ 0x80u) : (uint8_t)op->in1_zp);
            int32_t  zb_s8 = (int32_t)(int8_t)(in2_is_u8 ? ((uint8_t)op->in2_zp ^ 0x80u) : (uint8_t)op->in2_zp);
            zp_bias = (int32_t)((uint32_t)k_eff * (uint32_t)(za_s8 * zb_s8));
        }

        for (b = 0u; b < batch; ++b) {
            uint32_t b_idx = op->broadcast_in2 ? 0u : (b / kv_repeat);
            uint32_t m;

            for (m = 0u; m < m_per_batch; ++m) {
                uint32_t out_row = b * m_per_batch + m;
                uint32_t n;

                for (n = 0u; n < n_cols; ++n) {
                    litenpu_channel_epilogue_t epi = cf_get_epi(op, n);
                    int32_t dot = 0;
                    uint32_t k;

                    if (op->transpose_b) {
                        uint32_t brow_row = b_idx * b_rows + n;
                        for (k = 0u; k < k_cols; ++k) {
                            uint8_t ra = 0u;
                            uint8_t rb = 0u;
                            int32_t av;
                            int32_t bv;
                            rc = lp_layout_matrix_read_byte(&lay->in1, (const uint8_t *)op->in1,
                                                            out_row, k, &ra);
                            if (rc != LITENPU_OK) {
                                return rc;
                            }
                            rc = lp_layout_matrix_read_byte(&lay->in2, (const uint8_t *)op->in2,
                                                            brow_row, k, &rb);
                            if (rc != LITENPU_OK) {
                                return rc;
                            }
                            av = cf_decode_elem(ra, in1_is_u8) - zp1_v;
                            bv = cf_decode_elem(rb, in2_is_u8) - zp2_v;
                            dot += av * bv;
                        }
                    } else {
                        for (k = 0u; k < k_cols; ++k) {
                            uint8_t ra = 0u;
                            uint8_t rb = 0u;
                            int32_t av;
                            int32_t bv;
                            uint32_t brow_row = b_idx * b_rows + k;
                            rc = lp_layout_matrix_read_byte(&lay->in1, (const uint8_t *)op->in1,
                                                            out_row, k, &ra);
                            if (rc != LITENPU_OK) {
                                return rc;
                            }
                            rc = lp_layout_matrix_read_byte(&lay->in2, (const uint8_t *)op->in2,
                                                            brow_row, n, &rb);
                            if (rc != LITENPU_OK) {
                                return rc;
                            }
                            av = cf_decode_elem(ra, in1_is_u8) - zp1_v;
                            bv = cf_decode_elem(rb, in2_is_u8) - zp2_v;
                            dot += av * bv;
                        }
                    }

                    {
                        int32_t acc_adj = (int32_t)((uint32_t)dot - (uint32_t)zp_bias);
                        int8_t  q_s8    = cf_requantize_scalar(acc_adj, epi.effective_bias, epi.mult, epi.rshift, zp_s8, cmin_s, cmax_s);
                        uint8_t pre_b   = out_is_u8 ? (uint8_t)((uint8_t)q_s8 ^ 0x80u) : (uint8_t)q_s8;
                        rc = lp_layout_matrix_write_group_byte(
                            &lay->out, (uint8_t *)op->out, out_row, 0u, n,
                            (op->lut256 != NULL) ? op->lut256[pre_b] : pre_b);
                        if (rc != LITENPU_OK) {
                            return rc;
                        }
                    }
                }
                rc = lp_layout_matrix_finish_row(
                    &lay->out, (uint8_t *)op->out, out_row, tail_b);
                if (rc != LITENPU_OK) {
                    return rc;
                }
            }
        }
    }
    return LITENPU_OK;
}

static int cf_exec_transpose2d(
    const litenpu_cpu_op_desc_t *op,
    const litenpu_cpu_exec_layout_t *lay)
{
    uint32_t batch;
    uint8_t  fill_b;
    int      rc;

    if (op->in1 == NULL || op->out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (op->batch == 0u) {
        return LITENPU_ERR_BOUNDS;
    }
    batch  = op->batch;
    fill_b = (uint8_t)op->in1_zp;

    if (op->transpose_subop == (uint8_t)CF_TRANSPOSE_SUBOP_SWAP_MID) {
        uint32_t d1 = op->swap_d1;
        uint32_t d2 = op->swap_d2;
        uint32_t ch = op->in_c;
        uint32_t b;
        if (d1 == 0u || d2 == 0u || ch == 0u) {
            return LITENPU_ERR_BOUNDS;
        }
        for (b = 0u; b < batch; ++b) {
            uint32_t i2;
            for (i2 = 0u; i2 < d2; ++i2) {
                uint32_t i1;
                for (i1 = 0u; i1 < d1; ++i1) {
                    uint32_t in_row = b * (d1 * d2) + (i1 * d2) + i2;
                    uint32_t out_row = b * (d2 * d1) + (i2 * d1) + i1;
                    uint32_t c;
                    for (c = 0u; c < ch; ++c) {
                        uint8_t v = 0u;
                        rc = lp_layout_matrix_read_byte(
                            &lay->in1, (const uint8_t *)op->in1, in_row, c, &v);
                        if (rc != LITENPU_OK) {
                            return rc;
                        }
                        rc = lp_layout_matrix_write_group_byte(
                            &lay->out, (uint8_t *)op->out, out_row, 0u, c, v);
                        if (rc != LITENPU_OK) {
                            return rc;
                        }
                    }
                    rc = lp_layout_matrix_finish_row(
                        &lay->out, (uint8_t *)op->out, out_row, fill_b);
                    if (rc != LITENPU_OK) {
                        return rc;
                    }
                }
            }
        }
        return LITENPU_OK;
    }

    if (op->transpose_subop == (uint8_t)0u) {
        uint32_t m_rows = op->out_c;
        uint32_t n_cols = op->in_c;
        uint32_t b;
        if (m_rows == 0u || n_cols == 0u) {
            return LITENPU_ERR_BOUNDS;
        }
        for (b = 0u; b < batch; ++b) {
            uint32_t n;
            for (n = 0u; n < n_cols; ++n) {
                uint32_t out_row = b * n_cols + n;
                uint32_t m;
                for (m = 0u; m < m_rows; ++m) {
                    uint32_t in_row = b * m_rows + m;
                    uint8_t v = 0u;
                    rc = lp_layout_matrix_read_byte(
                        &lay->in1, (const uint8_t *)op->in1, in_row, n, &v);
                    if (rc != LITENPU_OK) {
                        return rc;
                    }
                    rc = lp_layout_matrix_write_group_byte(
                        &lay->out, (uint8_t *)op->out, out_row, 0u, m, v);
                    if (rc != LITENPU_OK) {
                        return rc;
                    }
                }
                rc = lp_layout_matrix_finish_row(
                    &lay->out, (uint8_t *)op->out, out_row, fill_b);
                if (rc != LITENPU_OK) {
                    return rc;
                }
            }
        }
        return LITENPU_OK;
    }
    return LITENPU_ERR_UNSUPPORTED_OP;
}

static int cf_exec_gather(
    const litenpu_cpu_op_desc_t *op,
    const litenpu_cpu_exec_layout_t *lay)
{
    uint32_t       b;
    uint32_t       oh;
    uint32_t       ow;
    uint32_t       out_rows;
    uint32_t       out_c;
    uint32_t       vocab_rows;
    const uint8_t *ip_b;
    uint32_t       r;
    uint8_t        tail_b;
    int            rc;

    if (op->in1 == NULL || op->in2 == NULL || op->out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (op->batch == 0u || op->out_h == 0u || op->out_w == 0u) {
        return LITENPU_ERR_BOUNDS;
    }

    b          = op->batch;
    oh         = op->out_h;
    ow         = op->out_w;
    out_rows   = b * oh * ow;
    out_c      = op->out_c;
    vocab_rows = op->aux_param;
    if (out_c == 0u) {
        return LITENPU_ERR_BOUNDS;
    }
    tail_b = cf_out_tail_byte(op);
    ip_b   = (const uint8_t *)op->in2;
    for (r = 0u; r < out_rows; ++r) {
        uint32_t       idx_u32 = cf_load_le32(ip_b + ((size_t)r * 4u));
        uint32_t       c;
        if ((idx_u32 >> 31) != 0u || (vocab_rows != 0u && idx_u32 >= vocab_rows)) {
            return LITENPU_ERR_HAL_DMA;
        }
        for (c = 0u; c < out_c; ++c) {
            uint8_t v = 0u;
            rc = lp_layout_matrix_read_byte(
                &lay->in1, (const uint8_t *)op->in1, idx_u32, c, &v);
            if (rc != LITENPU_OK) {
                return rc;
            }
            rc = lp_layout_matrix_write_group_byte(
                &lay->out, (uint8_t *)op->out, r, 0u, c, v);
            if (rc != LITENPU_OK) {
                return rc;
            }
        }
        rc = lp_layout_matrix_finish_row(&lay->out, (uint8_t *)op->out, r, tail_b);
        if (rc != LITENPU_OK) {
            return rc;
        }
    }
    return LITENPU_OK;
}

/* Public Operator Fallback Dispatch ------------------------------------------------------------- */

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
    return lp_layout_pad_rows_2d(
        (const uint8_t *)src, src_row_stride,
        m_rows, k_cols, (uint8_t *)dst, k_padded,
        m_padded, k_padded, pad_byte);
}

void litenpu_cpu_compact_rows_inplace(
    void    *buf,
    uint32_t num_rows,
    uint32_t valid_cols,
    uint32_t src_row_stride)
{
    lp_layout_compact_rows_inplace(buf, num_rows, valid_cols,
                                   src_row_stride);
}

int cf_exec_op_with_layout(
    const litenpu_cpu_op_desc_t     *op,
    const litenpu_cpu_exec_layout_t *lay)
{
    if (op == NULL || lay == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    switch (op->op_type) {
    case LITENPU_OP_NOP:
        return LITENPU_OK;
    case LITENPU_OP_GEMM:
        return cf_exec_gemm(op, lay);
    case LITENPU_OP_CONV2D:
        return cf_exec_conv2d(op, lay);
    case LITENPU_OP_DEPTHWISE_CONV2D:
        return cf_exec_dwconv2d(op, lay);
    case LITENPU_OP_CONV_TRANSPOSE2D:
        return cf_exec_conv_transpose2d(op, lay);
    case LITENPU_OP_MAXPOOL2D:
        return cf_exec_maxpool2d(op, lay, false);
    case LITENPU_OP_GLOBAL_MAXPOOL2D:
        return cf_exec_maxpool2d(op, lay, true);
    case LITENPU_OP_AVGPOOL2D:
        return cf_exec_avgpool2d(op, lay, false);
    case LITENPU_OP_GLOBAL_AVGPOOL2D:
        return cf_exec_avgpool2d(op, lay, true);
    case LITENPU_OP_FLATTEN_RESHAPE:
        return cf_exec_flatten_reshape(op, lay);
    case LITENPU_OP_ELEMWISE_ADD:
        return cf_exec_elemwise(op, lay, false);
    case LITENPU_OP_ARGMAX:
        return cf_exec_argmax(op, lay);
    case LITENPU_OP_ELEMWISE_MUL:
        return cf_exec_elemwise(op, lay, true);
    case LITENPU_OP_LUT_ACT:
        return cf_exec_lut_act(op, lay);
    case LITENPU_OP_BATCHED_MATMUL:
        return cf_exec_bmm(op, lay);
    case LITENPU_OP_TRANSPOSE_2D:
        return cf_exec_transpose2d(op, lay);
    case LITENPU_OP_LAYERNORM:
        return cf_exec_norm(op, lay, true);
    case LITENPU_OP_RMSNORM:
        return cf_exec_norm(op, lay, false);
    case LITENPU_OP_SOFTMAX:
        return cf_exec_softmax(op, lay);
    case LITENPU_OP_GATHER:
        return cf_exec_gather(op, lay);
    case LITENPU_OP_CONCAT:
        return cf_exec_concat(op, lay);
    case LITENPU_OP_SLICE:
        return cf_exec_slice(op, lay);
    case LITENPU_OP_PAD:
        return cf_exec_pad(op, lay);
    case LITENPU_OP_RESIZE_NEAREST:
        return cf_exec_resize_nearest(op, lay);
    case LITENPU_OP_RESIZE_BILINEAR:
        return cf_exec_resize_bilinear(op, lay);
    case LITENPU_OP_DEPTH_TO_SPACE:
        return cf_exec_depth_to_space(op, lay);
    case LITENPU_OP_GROUPNORM:
        return cf_exec_groupnorm(op, lay);
    case LITENPU_OP_REDUCE_OP:
        return cf_exec_reduce_op(op, lay);
    case LITENPU_OP_WHERE_SELECT:
        return cf_exec_where_select(op, lay);
    case LITENPU_OP_PRELU:
        return cf_exec_prelu(op, lay);
    default:
        return LITENPU_ERR_UNSUPPORTED_OP;
    }
}

int litenpu_cpu_exec_op(const litenpu_cpu_op_desc_t *op)
{
    litenpu_cpu_exec_layout_t lay;
    int                       rc;

    if (op == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    rc = litenpu_cpu_exec_prepare_layout(op, &lay);
    if (rc != LITENPU_OK) {
        return rc;
    }
    return cf_exec_op_with_layout(op, &lay);
}
