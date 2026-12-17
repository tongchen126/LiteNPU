/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Approved freestanding implementation module for the fused FP32 strided/permuted
 * quantization and dequantization layout primitives declared in `litenpu_layout.h`
 * (MF-17 input/output staging). The scalar FP32 scale validation, rounding, clamp
 * and dequantization primitives here are the single source of truth shared with
 * `litenpu_cpu_quantize_f32` / `litenpu_cpu_dequantize_f32`. No allocation, libc
 * I/O, OS/backend calls, mutable global state, or dynamic hooks.
 */

#include "litenpu_types.h"

#include "litenpu_package.h"
#include "litenpu_layout.h"
#include "litenpu_layout_view.h"

/* Fused FP32 Strided/Transformed Quantization (MF-17 Input Staging) ---------------------------- */

#define LP_F32_ELEM_BYTES          4u
#define LP_F32_SIGN_SHIFT          31u
#define LP_F32_EXP_SHIFT           23u
#define LP_F32_EXP_MASK            0xFFu
#define LP_F32_ABS_MASK            0x7FFFFFFFu
#define LP_F32_EXP_NONFINITE       0xFFu
#define LP_U64_LOW_MASK            0xFFFFFFFFULL
#define LP_U64_HALF_BITS           32u
#define LP_F32_ROUND_HALF          0.5f
#define LP_F32_ROUND_POS_LIMIT     2147483520.0f
#define LP_F32_ROUND_NEG_LIMIT     (-2147483648.0f)
#define LP_INT32_MAX_VALUE         2147483647
#define LP_INT32_MIN_VALUE         (-2147483647 - 1)
#define LP_QUANT_U8_MIN            0
#define LP_QUANT_U8_MAX            255
#define LP_QUANT_I8_MIN            (-128)
#define LP_QUANT_I8_MAX            127
#define LP_QUANT_U8_SIGN_BIT       0x80u
#define LP_QUANT_I8_BIAS           256
#define LP_LAYOUT_RANK_NCHW        4u
#define LP_LAYOUT_RANK_NCL         3u

static float lp_f32_load_le(const uint8_t *p)
{
    union {
        uint32_t u;
        float    f;
    } v;
    v.u = lp_ld32(p);
    return v.f;
}

static void lp_f32_store_le(uint8_t *p, float f)
{
    union {
        uint32_t u;
        float    f;
    } v;
    v.f = f;
    lp_st32(p, v.u);
}

int lp_layout_f32_scale_valid(float scale)
{
    union {
        uint32_t u;
        float    f;
    } v;
    uint32_t sign;
    uint32_t exp_raw;

    v.f     = scale;
    sign    = (v.u >> LP_F32_SIGN_SHIFT) & 1u;
    exp_raw = (v.u >> LP_F32_EXP_SHIFT) & LP_F32_EXP_MASK;
    if (exp_raw == LP_F32_EXP_NONFINITE || (v.u & LP_F32_ABS_MASK) == 0u || sign != 0u) {
        return 0;
    }
    return 1;
}

static int32_t lp_round_f32_to_i32(float x)
{
    int32_t t;
    float   frac;

    if (x != x) {
        return 0;
    }
    if (x >= LP_F32_ROUND_POS_LIMIT) {
        return LP_INT32_MAX_VALUE;
    }
    if (x <= LP_F32_ROUND_NEG_LIMIT) {
        return LP_INT32_MIN_VALUE;
    }
    t    = (int32_t)x;
    frac = x - (float)t;
    if (frac > LP_F32_ROUND_HALF) {
        t += 1;
    } else if (frac < -LP_F32_ROUND_HALF) {
        t -= 1;
    } else if (frac == LP_F32_ROUND_HALF) {
        if ((t & 1) != 0) {
            t += 1;
        }
    } else if (frac == -LP_F32_ROUND_HALF) {
        if ((t & 1) != 0) {
            t -= 1;
        }
    }
    return t;
}

uint8_t lp_layout_quantize_f32_scalar(
    float    x,
    float    scale,
    int32_t  zero_point,
    uint8_t  dst_dtype)
{
    int64_t q = (int64_t)lp_round_f32_to_i32(x / scale) + (int64_t)zero_point;

    if (dst_dtype == (uint8_t)LITENPU_DTYPE_UINT8) {
        if (q < (int64_t)LP_QUANT_U8_MIN) {
            q = LP_QUANT_U8_MIN;
        } else if (q > (int64_t)LP_QUANT_U8_MAX) {
            q = LP_QUANT_U8_MAX;
        }
        return (uint8_t)q;
    }
    if (q < (int64_t)LP_QUANT_I8_MIN) {
        q = LP_QUANT_I8_MIN;
    } else if (q > (int64_t)LP_QUANT_I8_MAX) {
        q = LP_QUANT_I8_MAX;
    }
    return (uint8_t)(int8_t)q;
}

static int lp_mul_u64_checked(uint64_t a, uint64_t b, uint64_t *out)
{
    uint64_t a_lo = a & LP_U64_LOW_MASK;
    uint64_t a_hi = a >> LP_U64_HALF_BITS;
    uint64_t b_lo = b & LP_U64_LOW_MASK;
    uint64_t b_hi = b >> LP_U64_HALF_BITS;
    uint64_t p0;
    uint64_t p1;
    uint64_t p2;
    uint64_t mid;

    if (out == NULL) {
        return 0;
    }
    if (a_hi != 0ULL && b_hi != 0ULL) {
        return 0;
    }
    p0  = a_lo * b_lo;
    p1  = a_hi * b_lo;
    p2  = a_lo * b_hi;
    mid = p1 + p2;
    if (mid < p1 || mid > LP_U64_LOW_MASK) {
        return 0;
    }
    mid <<= LP_U64_HALF_BITS;
    if (p0 + mid < p0) {
        return 0;
    }
    *out = p0 + mid;
    return 1;
}

int lp_layout_quantize_f32_strided(
    const uint8_t     *src,
    uint32_t           ndim,
    const uint32_t    *dims,
    const uint64_t    *src_byte_strides,
    lp_layout_xform_t  layout_xform,
    uint8_t           *dst,
    uint64_t           dst_bytes,
    uint8_t            dst_dtype,
    float              scale,
    int32_t            zero_point)
{
    uint64_t eff_strides[LP_MAX_DIMS];
    uint64_t count = 1ULL;
    uint64_t max_off = 0ULL;
    uint64_t span;
    uint64_t max_addr;
    uint32_t i;
    int      any_nonzero_stride = 0;

    if (src == NULL || dims == NULL || src_byte_strides == NULL || dst == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    switch (layout_xform) {
    case LP_LAYOUT_XFORM_NONE:
    case LP_LAYOUT_XFORM_NCHW_NHWC:
    case LP_LAYOUT_XFORM_NCL_NLC:
        break;
    default:
        return LITENPU_ERR_INVALID_ARG;
    }
    if (lp_layout_f32_scale_valid(scale) == 0) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (dst_dtype != (uint8_t)LITENPU_DTYPE_INT8 &&
        dst_dtype != (uint8_t)LITENPU_DTYPE_UINT8) {
        return LITENPU_ERR_UNSUPPORTED_DTYPE;
    }
    if (ndim == 0u || ndim > LP_MAX_DIMS) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (layout_xform == LP_LAYOUT_XFORM_NCHW_NHWC && ndim != 4u) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (layout_xform == LP_LAYOUT_XFORM_NCL_NLC && ndim != 3u) {
        return LITENPU_ERR_INVALID_ARG;
    }
    for (i = 0u; i < ndim; ++i) {
        uint64_t next_count;
        if (dims[i] == 0u) {
            return LITENPU_ERR_INVALID_ARG;
        }
        if (lp_mul_u64_checked(count, (uint64_t)dims[i], &next_count) == 0) {
            return LITENPU_ERR_BOUNDS;
        }
        count = next_count;
        if (src_byte_strides[i] != 0ULL) {
            any_nonzero_stride = 1;
        }
    }
    if (any_nonzero_stride == 0) {
        uint64_t stride = (uint64_t)LP_F32_ELEM_BYTES;
        for (i = ndim; i > 0u; --i) {
            eff_strides[i - 1u] = stride;
            if (i > 1u) {
                uint64_t next_stride;
                if (lp_mul_u64_checked(stride, (uint64_t)dims[i - 1u], &next_stride) == 0) {
                    return LITENPU_ERR_BOUNDS;
                }
                stride = next_stride;
            }
        }
    } else {
        for (i = 0u; i < ndim; ++i) {
            eff_strides[i] = src_byte_strides[i];
        }
    }
    for (i = 0u; i < ndim; ++i) {
        uint64_t term;
        if (lp_mul_u64_checked((uint64_t)(dims[i] - 1u), eff_strides[i], &term) == 0) {
            return LITENPU_ERR_BOUNDS;
        }
        if (max_off > (UINT64_MAX - term)) {
            return LITENPU_ERR_BOUNDS;
        }
        max_off += term;
    }
    if (max_off > (UINT64_MAX - (uint64_t)LP_F32_ELEM_BYTES)) {
        return LITENPU_ERR_BOUNDS;
    }
    span     = max_off + (uint64_t)LP_F32_ELEM_BYTES;
    max_addr = (uint64_t)(~(uintptr_t)0u);
    if (span > max_addr || (uint64_t)(uintptr_t)src > (max_addr - span)) {
        return LITENPU_ERR_BOUNDS;
    }
    if (dst_bytes < count) {
        return LITENPU_ERR_BOUNDS;
    }
    if (count > max_addr || (uint64_t)(uintptr_t)dst > (max_addr - count)) {
        return LITENPU_ERR_BOUNDS;
    }

    if (layout_xform == LP_LAYOUT_XFORM_NCHW_NHWC) {
        uint32_t n;
        uint32_t h;
        uint32_t w;
        uint32_t c;
        uint64_t s_n = eff_strides[0];
        uint64_t s_c = eff_strides[1];
        uint64_t s_h = eff_strides[2];
        uint64_t s_w = eff_strides[3];
        size_t   out = 0u;

        for (n = 0u; n < dims[0]; ++n) {
            uint64_t off_n = (uint64_t)n * s_n;
            for (h = 0u; h < dims[2]; ++h) {
                uint64_t off_nh = off_n + (uint64_t)h * s_h;
                for (w = 0u; w < dims[3]; ++w) {
                    uint64_t off_nhw = off_nh + (uint64_t)w * s_w;
                    for (c = 0u; c < dims[1]; ++c) {
                        uint64_t off = off_nhw + (uint64_t)c * s_c;
                        float    x   = lp_f32_load_le(src + (size_t)off);
                        dst[out] = lp_layout_quantize_f32_scalar(x, scale, zero_point, dst_dtype);
                        out += 1u;
                    }
                }
            }
        }
    } else if (layout_xform == LP_LAYOUT_XFORM_NCL_NLC) {
        uint32_t n;
        uint32_t l;
        uint32_t c;
        uint64_t s_n = eff_strides[0];
        uint64_t s_c = eff_strides[1];
        uint64_t s_l = eff_strides[2];
        size_t   out = 0u;

        for (n = 0u; n < dims[0]; ++n) {
            uint64_t off_n = (uint64_t)n * s_n;
            for (l = 0u; l < dims[2]; ++l) {
                uint64_t off_nl = off_n + (uint64_t)l * s_l;
                for (c = 0u; c < dims[1]; ++c) {
                    uint64_t off = off_nl + (uint64_t)c * s_c;
                    float    x   = lp_f32_load_le(src + (size_t)off);
                    dst[out] = lp_layout_quantize_f32_scalar(x, scale, zero_point, dst_dtype);
                    out += 1u;
                }
            }
        }
    } else {
        uint32_t idx[LP_MAX_DIMS];
        uint64_t off = 0ULL;
        uint64_t k;

        for (i = 0u; i < LP_MAX_DIMS; ++i) {
            idx[i] = 0u;
        }
        for (k = 0ULL; k < count; ++k) {
            float x = lp_f32_load_le(src + (size_t)off);
            dst[(size_t)k] = lp_layout_quantize_f32_scalar(x, scale, zero_point, dst_dtype);
            if (k + 1ULL < count) {
                uint32_t d;
                for (d = ndim; d > 0u; --d) {
                    uint32_t ax = d - 1u;
                    if (((uint64_t)idx[ax] + 1ULL) < (uint64_t)dims[ax]) {
                        idx[ax] += 1u;
                        off += eff_strides[ax];
                        break;
                    }
                    off -= (uint64_t)idx[ax] * eff_strides[ax];
                    idx[ax] = 0u;
                }
            }
        }
    }
    return LITENPU_OK;
}

/* Fused INT8/UINT8 Staged Output Dequantization & Layout/Stride Unpack (MF-17 Output) ---------- */

float lp_layout_dequantize_f32_scalar(
    uint8_t q_byte,
    uint8_t src_dtype,
    float   scale,
    int32_t zero_point)
{
    int32_t v;

    if (src_dtype == (uint8_t)LITENPU_DTYPE_UINT8) {
        v = (int32_t)q_byte;
    } else {
        v = (q_byte >= LP_QUANT_U8_SIGN_BIT)
                ? (int32_t)q_byte - LP_QUANT_I8_BIAS
                : (int32_t)q_byte;
    }
    return (float)(v - zero_point) * scale;
}

int lp_layout_dequantize_f32_strided(
    const uint8_t     *src,
    uint64_t           src_bytes,
    uint32_t           ndim,
    const uint32_t    *dims,
    const uint64_t    *dst_byte_strides,
    lp_layout_xform_t  layout_xform,
    uint8_t           *dst,
    uint64_t           dst_bytes,
    uint8_t            src_dtype,
    float              scale,
    int32_t            zero_point)
{
    uint64_t eff_strides[LP_MAX_DIMS];
    uint64_t count = 1ULL;
    uint64_t max_off = 0ULL;
    uint64_t span;
    uint64_t max_addr;
    uint32_t i;
    int      any_nonzero_stride = 0;

    if (src == NULL || dims == NULL || dst_byte_strides == NULL || dst == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    switch (layout_xform) {
    case LP_LAYOUT_XFORM_NONE:
    case LP_LAYOUT_XFORM_NCHW_NHWC:
    case LP_LAYOUT_XFORM_NCL_NLC:
        break;
    default:
        return LITENPU_ERR_INVALID_ARG;
    }
    if (lp_layout_f32_scale_valid(scale) == 0) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (src_dtype != (uint8_t)LITENPU_DTYPE_INT8 &&
        src_dtype != (uint8_t)LITENPU_DTYPE_UINT8) {
        return LITENPU_ERR_UNSUPPORTED_DTYPE;
    }
    if (ndim == 0u || ndim > (uint32_t)LP_MAX_DIMS) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (layout_xform == LP_LAYOUT_XFORM_NCHW_NHWC && ndim != LP_LAYOUT_RANK_NCHW) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (layout_xform == LP_LAYOUT_XFORM_NCL_NLC && ndim != LP_LAYOUT_RANK_NCL) {
        return LITENPU_ERR_INVALID_ARG;
    }
    for (i = 0u; i < ndim; ++i) {
        uint64_t next_count;
        if (dims[i] == 0u) {
            return LITENPU_ERR_INVALID_ARG;
        }
        if (lp_mul_u64_checked(count, (uint64_t)dims[i], &next_count) == 0) {
            return LITENPU_ERR_BOUNDS;
        }
        count = next_count;
        if (dst_byte_strides[i] != 0ULL) {
            any_nonzero_stride = 1;
        }
    }
    if (any_nonzero_stride == 0) {
        uint64_t stride = (uint64_t)LP_F32_ELEM_BYTES;
        for (i = ndim; i > 0u; --i) {
            eff_strides[i - 1u] = stride;
            if (i > 1u) {
                uint64_t next_stride;
                if (lp_mul_u64_checked(stride, (uint64_t)dims[i - 1u], &next_stride) == 0) {
                    return LITENPU_ERR_BOUNDS;
                }
                stride = next_stride;
            }
        }
    } else {
        for (i = 0u; i < ndim; ++i) {
            eff_strides[i] = dst_byte_strides[i];
        }
    }
    for (i = 0u; i < ndim; ++i) {
        uint64_t term;
        if (lp_mul_u64_checked((uint64_t)(dims[i] - 1u), eff_strides[i], &term) == 0) {
            return LITENPU_ERR_BOUNDS;
        }
        if (max_off > (UINT64_MAX - term)) {
            return LITENPU_ERR_BOUNDS;
        }
        max_off += term;
    }
    if (max_off > (UINT64_MAX - (uint64_t)LP_F32_ELEM_BYTES)) {
        return LITENPU_ERR_BOUNDS;
    }
    span     = max_off + (uint64_t)LP_F32_ELEM_BYTES;
    max_addr = (uint64_t)(~(uintptr_t)0u);
    if (src_bytes < count) {
        return LITENPU_ERR_BOUNDS;
    }
    if (count > max_addr || (uint64_t)(uintptr_t)src > (max_addr - count)) {
        return LITENPU_ERR_BOUNDS;
    }
    if (span > max_addr || (uint64_t)(uintptr_t)dst > (max_addr - span)) {
        return LITENPU_ERR_BOUNDS;
    }
    if (dst_bytes < span) {
        return LITENPU_ERR_BOUNDS;
    }

    if (layout_xform == LP_LAYOUT_XFORM_NCHW_NHWC) {
        uint32_t n;
        uint32_t h;
        uint32_t w;
        uint32_t c;
        uint64_t s_n = eff_strides[0];
        uint64_t s_c = eff_strides[1];
        uint64_t s_h = eff_strides[2];
        uint64_t s_w = eff_strides[3];
        uint64_t out = 0ULL;

        for (n = 0u; n < dims[0]; ++n) {
            uint64_t off_n = (uint64_t)n * s_n;
            for (h = 0u; h < dims[2]; ++h) {
                uint64_t off_nh = off_n + (uint64_t)h * s_h;
                for (w = 0u; w < dims[3]; ++w) {
                    uint64_t off_nhw = off_nh + (uint64_t)w * s_w;
                    for (c = 0u; c < dims[1]; ++c) {
                        uint64_t off = off_nhw + (uint64_t)c * s_c;
                        float    y   = lp_layout_dequantize_f32_scalar(
                            src[(size_t)out], src_dtype, scale, zero_point);
                        lp_f32_store_le(dst + (size_t)off, y);
                        out += 1ULL;
                    }
                }
            }
        }
    } else if (layout_xform == LP_LAYOUT_XFORM_NCL_NLC) {
        uint32_t n;
        uint32_t l;
        uint32_t c;
        uint64_t s_n = eff_strides[0];
        uint64_t s_c = eff_strides[1];
        uint64_t s_l = eff_strides[2];
        uint64_t out = 0ULL;

        for (n = 0u; n < dims[0]; ++n) {
            uint64_t off_n = (uint64_t)n * s_n;
            for (l = 0u; l < dims[2]; ++l) {
                uint64_t off_nl = off_n + (uint64_t)l * s_l;
                for (c = 0u; c < dims[1]; ++c) {
                    uint64_t off = off_nl + (uint64_t)c * s_c;
                    float    y   = lp_layout_dequantize_f32_scalar(
                        src[(size_t)out], src_dtype, scale, zero_point);
                    lp_f32_store_le(dst + (size_t)off, y);
                    out += 1ULL;
                }
            }
        }
    } else {
        uint32_t idx[LP_MAX_DIMS];
        uint64_t off = 0ULL;
        uint64_t k;

        for (i = 0u; i < (uint32_t)LP_MAX_DIMS; ++i) {
            idx[i] = 0u;
        }
        for (k = 0ULL; k < count; ++k) {
            float y = lp_layout_dequantize_f32_scalar(
                src[(size_t)k], src_dtype, scale, zero_point);
            lp_f32_store_le(dst + (size_t)off, y);
            if (k + 1ULL < count) {
                uint32_t d;
                for (d = ndim; d > 0u; --d) {
                    uint32_t ax = d - 1u;
                    if (((uint64_t)idx[ax] + 1ULL) < (uint64_t)dims[ax]) {
                        idx[ax] += 1u;
                        off += eff_strides[ax];
                        break;
                    }
                    off -= (uint64_t)idx[ax] * eff_strides[ax];
                    idx[ax] = 0u;
                }
            }
        }
    }
    return LITENPU_OK;
}
