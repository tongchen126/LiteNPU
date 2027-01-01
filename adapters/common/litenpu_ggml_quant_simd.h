/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Independent dynamic activation quantization (FP32 -> INT8) and INT32 -> FP32
 * output dequantization/reduction SIMD kernel for `adapters/ggml/` (Stage 4 / WP4B).
 *
 * Strictly isolated from `adapters/onnxruntime/litenpu_ort_simd.h` (never
 * modifies ORT SIMD). Header-only, pure/reentrant (zero global mutable state),
 * includes only public `litenpu.h`, standard C99 headers, and arch-guarded
 * SIMD intrinsics (`__AVX2__` / `__ARM_NEON`).
 */

#ifndef LITENPU_ADAPTERS_COMMON_LITENPU_GGML_QUANT_SIMD_H
#define LITENPU_ADAPTERS_COMMON_LITENPU_GGML_QUANT_SIMD_H

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "litenpu.h"

#if defined(__AVX2__)
#include <immintrin.h>
#define LITENPU_GGML_SIMD_AVX2 1
#elif defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define LITENPU_GGML_SIMD_NEON 1
#endif

#ifdef __cplusplus
extern "C" {
#endif

static inline int8_t litenpu_ggml_round_clamp_i8(float v)
{
    int32_t q;
    if (!(v == v)) {
        return (int8_t)0;
    }
    if (v >= 127.0f) {
        return (int8_t)127;
    }
    if (v <= -127.0f) {
        return (int8_t)(-127);
    }
    q = (int32_t)lrintf(v);
    if (q > 127) {
        q = 127;
    } else if (q < -127) {
        q = -127;
    }
    return (int8_t)q;
}

static inline float litenpu_ggml_row_absmax_f32(const float *src, uint32_t n)
{
    uint32_t i = 0u;
    float max_abs = 0.0f;

#if defined(LITENPU_GGML_SIMD_AVX2)
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    __m256 vmax = _mm256_setzero_ps();
    for (; i + 8u <= n; i += 8u) {
        __m256 v = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(src + i));
        /* Keep `vmax` as second operand so NaN lanes in `v` never overwrite it
         * (matches scalar `if (a > max_abs) max_abs = a;` while propagating +Inf). */
        vmax = _mm256_max_ps(v, vmax);
    }
    {
        __m128 hi = _mm256_extractf128_ps(vmax, 1);
        __m128 lo = _mm256_castps256_ps128(vmax);
        __m128 m4 = _mm_max_ps(lo, hi);
        __m128 m2 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        __m128 m1 = _mm_max_ss(m2, _mm_shuffle_ps(m2, m2, 1));
        max_abs = _mm_cvtss_f32(m1);
    }
#elif defined(LITENPU_GGML_SIMD_NEON)
    float32x4_t vmax = vdupq_n_f32(0.0f);
    for (; i + 4u <= n; i += 4u) {
        float32x4_t v = vabsq_f32(vld1q_f32(src + i));
        v = vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(v), vceqq_f32(v, v)));
        vmax = vmaxq_f32(vmax, v);
    }
    max_abs = vmaxvq_f32(vmax);
#endif

    for (; i < n; ++i) {
        float a = fabsf(src[i]);
        if (a > max_abs) {
            max_abs = a;
        }
    }
    return max_abs;
}

static inline int32_t litenpu_ggml_quant_chunk_f32_to_i8(
    const float *src,
    int8_t      *dst,
    uint32_t     count,
    float        inv_alpha)
{
    uint32_t i = 0u;
    int32_t  sum = 0;

#if defined(LITENPU_GGML_SIMD_AVX2)
    const __m256 vinv = _mm256_set1_ps(inv_alpha);
    const __m256 vmax = _mm256_set1_ps(127.0f);
    const __m256 vmin = _mm256_set1_ps(-127.0f);
    __m256i vsum32 = _mm256_setzero_si256();

    for (; i + 16u <= count; i += 16u) {
        __m256 f0 = _mm256_min_ps(vmax, _mm256_max_ps(vmin, _mm256_mul_ps(_mm256_loadu_ps(src + i), vinv)));
        __m256 f1 = _mm256_min_ps(vmax, _mm256_max_ps(vmin, _mm256_mul_ps(_mm256_loadu_ps(src + i + 8u), vinv)));
        /* Zero NaN lanes before cvtps_epi32 (avoids INT32_MIN sum corruption, matches scalar 0). */
        f0 = _mm256_and_ps(f0, _mm256_cmp_ps(f0, f0, _CMP_ORD_Q));
        f1 = _mm256_and_ps(f1, _mm256_cmp_ps(f1, f1, _CMP_ORD_Q));
        __m256i q0 = _mm256_cvtps_epi32(f0);
        __m256i q1 = _mm256_cvtps_epi32(f1);
        __m256i p16 = _mm256_packs_epi32(q0, q1);
        __m256i p16_ord = _mm256_permute4x64_epi64(p16, 0xD8);
        __m128i p8 = _mm_packs_epi16(_mm256_castsi256_si128(p16_ord), _mm256_extracti128_si256(p16_ord, 1));
        _mm_storeu_si128((__m128i *)(void *)(dst + i), p8);
        vsum32 = _mm256_add_epi32(vsum32, _mm256_add_epi32(q0, q1));
    }
    {
        __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(vsum32), _mm256_extracti128_si256(vsum32, 1));
        __m128i s2 = _mm_add_epi32(s4, _mm_srli_si128(s4, 8));
        __m128i s1 = _mm_add_epi32(s2, _mm_srli_si128(s2, 4));
        sum += _mm_cvtsi128_si32(s1);
    }
#endif

    for (; i < count; ++i) {
        int8_t q = litenpu_ggml_round_clamp_i8(src[i] * inv_alpha);
        dst[i] = q;
        sum += (int32_t)q;
    }
    return sum;
}

/*
 * Per-row symmetric dynamic quantization `FP32 -> INT8`.
 *   - Returns `alpha_x = max_abs / 127.0f` (`0.0f` for all-zero or non-finite rows).
 *   - Zero-pads `[k_cols, k_padded)` when `k_padded > k_cols`.
 *   - Optionally computes `row_sum_out` and per-subblock sums `subblock_sum_out[g]`
 *     (each over `group_size` elements, length `ceil(k_padded / group_size)`).
 */
static inline void litenpu_ggml_quant_f32_to_i8_row(
    const float *src_f32,
    uint32_t     k_cols,
    uint32_t     k_padded,
    int8_t      *dst_i8,
    float       *alpha_x_out,
    int32_t     *row_sum_out,
    uint32_t     group_size,
    int32_t     *subblock_sum_out)
{
    uint32_t eff_k_pad = (k_padded >= k_cols) ? k_padded : k_cols;
    uint32_t num_groups = (subblock_sum_out != NULL && group_size > 0u)
        ? ((eff_k_pad + group_size - 1u) / group_size)
        : 0u;
    float max_abs = 0.0f;

    if (src_f32 == NULL || dst_i8 == NULL || alpha_x_out == NULL) {
        return;
    }
    if (k_cols > 0u) {
        max_abs = litenpu_ggml_row_absmax_f32(src_f32, k_cols);
    }
    if (!(max_abs > 0.0f) || !isfinite(max_abs)) {
        *alpha_x_out = 0.0f;
        if (eff_k_pad > 0u) {
            memset(dst_i8, 0, (size_t)eff_k_pad);
        }
        if (row_sum_out != NULL) {
            *row_sum_out = 0;
        }
        if (num_groups > 0u) {
            memset(subblock_sum_out, 0, (size_t)num_groups * sizeof(int32_t));
        }
        return;
    }

    {
        float   inv_alpha = 127.0f / max_abs;
        int32_t total_sum = 0;
        *alpha_x_out = max_abs / 127.0f;

        if (num_groups > 0u) {
            for (uint32_t g = 0u; g < num_groups; ++g) {
                uint32_t k0 = g * group_size;
                int32_t  gsum = 0;
                if (k0 < k_cols) {
                    uint32_t rem = k_cols - k0;
                    uint32_t cnt = (rem < group_size) ? rem : group_size;
                    gsum = litenpu_ggml_quant_chunk_f32_to_i8(
                        src_f32 + k0, dst_i8 + k0, cnt, inv_alpha);
                }
                subblock_sum_out[g] = gsum;
                total_sum += gsum;
            }
        } else {
            total_sum = litenpu_ggml_quant_chunk_f32_to_i8(src_f32, dst_i8, k_cols, inv_alpha);
        }

        if (eff_k_pad > k_cols) {
            memset(dst_i8 + k_cols, 0, (size_t)(eff_k_pad - k_cols));
        }
        if (row_sum_out != NULL) {
            *row_sum_out = total_sum;
        }
    }
}

/* Matrix wrapper over `litenpu_ggml_quant_f32_to_i8_row()`. */
static inline void litenpu_ggml_quant_f32_to_i8_mat(
    const float *src_f32,
    uint32_t     m_rows,
    uint32_t     k_cols,
    uint32_t     src_row_stride_elems,
    uint32_t     dst_row_stride_bytes,
    int8_t      *dst_i8,
    float       *alpha_x_out,
    int32_t     *row_sum_out,
    uint32_t     group_size,
    int32_t     *subblock_sum_out)
{
    uint32_t s_stride = (src_row_stride_elems >= k_cols) ? src_row_stride_elems : k_cols;
    uint32_t d_stride = (dst_row_stride_bytes >= k_cols) ? dst_row_stride_bytes : k_cols;
    uint32_t num_groups = (subblock_sum_out != NULL && group_size > 0u)
        ? ((d_stride + group_size - 1u) / group_size)
        : 0u;

    for (uint32_t m = 0u; m < m_rows; ++m) {
        litenpu_ggml_quant_f32_to_i8_row(
            src_f32 + (size_t)m * s_stride,
            k_cols,
            d_stride,
            dst_i8 + (size_t)m * d_stride,
            alpha_x_out + m,
            (row_sum_out != NULL) ? (row_sum_out + m) : NULL,
            group_size,
            (num_groups > 0u) ? (subblock_sum_out + (size_t)m * num_groups) : NULL);
    }
}

static inline float litenpu_ggml_dot_f32_i32(
    const float   *w_f32,
    const int32_t *x_i32,
    uint32_t       n)
{
    uint32_t i = 0u;
    float    acc = 0.0f;

#if defined(LITENPU_GGML_SIMD_AVX2)
    __m256 vacc = _mm256_setzero_ps();
    for (; i + 8u <= n; i += 8u) {
        __m256 vw = _mm256_loadu_ps(w_f32 + i);
        __m256 vx = _mm256_cvtepi32_ps(_mm256_loadu_si256((const __m256i *)(const void *)(x_i32 + i)));
        vacc = _mm256_add_ps(vacc, _mm256_mul_ps(vw, vx));
    }
    {
        __m128 hi = _mm256_extractf128_ps(vacc, 1);
        __m128 lo = _mm256_castps256_ps128(vacc);
        __m128 s4 = _mm_add_ps(lo, hi);
        __m128 s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
        __m128 s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
        acc = _mm_cvtss_f32(s1);
    }
#endif

    for (; i < n; ++i) {
        acc += w_f32[i] * (float)x_i32[i];
    }
    return acc;
}

/*
 * Fused INT32 -> FP32 dequantization + optional subblock bias correction +
 * optional per-channel bias + optional Router-weighted accumulation (`+=`).
 *
 * Computes for each `(m, n)`:
 *   base = (float)src_i32[m, n] * (alpha_x[m] * super_scale[n])
 *   if subblock_bias && x_subblock_sum:
 *     base += alpha_x[m] * dot(subblock_bias[n, :], x_subblock_sum[m, :])
 *   if bias_f32:
 *     base += bias_f32[n]
 *   val = (row_weights ? row_weights[m] : 1.0f) * base
 *   dst_f32[m, n] = accumulate ? (dst_f32[m, n] + val) : val
 */
static inline void litenpu_ggml_dequant_i32_to_f32_mat(
    const int32_t *src_i32,
    uint32_t       m_rows,
    uint32_t       n_cols,
    uint32_t       src_row_stride_elems,
    const float   *alpha_x,
    const float   *super_scale,
    const float   *subblock_bias,
    const int32_t *x_subblock_sum,
    uint32_t       num_groups,
    const float   *bias_f32,
    const float   *row_weights,
    bool           accumulate,
    float         *dst_f32,
    uint32_t       dst_row_stride_elems)
{
    uint32_t s_stride = (src_row_stride_elems >= n_cols) ? src_row_stride_elems : n_cols;
    uint32_t d_stride = (dst_row_stride_elems >= n_cols) ? dst_row_stride_elems : n_cols;
    bool     has_sub  = (subblock_bias != NULL && x_subblock_sum != NULL && num_groups > 0u);

    if (src_i32 == NULL || alpha_x == NULL || super_scale == NULL || dst_f32 == NULL) {
        return;
    }

    for (uint32_t m = 0u; m < m_rows; ++m) {
        const int32_t *srow = src_i32 + (size_t)m * s_stride;
        float         *drow = dst_f32 + (size_t)m * d_stride;
        const float    ax   = alpha_x[m];
        const float    rw   = (row_weights != NULL) ? row_weights[m] : 1.0f;
        const float    axrw = ax * rw;
        uint32_t       n    = 0u;

        if (!has_sub) {
#if defined(LITENPU_GGML_SIMD_AVX2)
            const __m256 vaxrw = _mm256_set1_ps(axrw);
            const __m256 vrw   = _mm256_set1_ps(rw);
            for (; n + 8u <= n_cols; n += 8u) {
                __m256 vf = _mm256_cvtepi32_ps(_mm256_loadu_si256((const __m256i *)(const void *)(srow + n)));
                __m256 vs = _mm256_loadu_ps(super_scale + n);
                __m256 vy = _mm256_mul_ps(vf, _mm256_mul_ps(vs, vaxrw));
                if (bias_f32 != NULL) {
                    vy = _mm256_add_ps(vy, _mm256_mul_ps(_mm256_loadu_ps(bias_f32 + n), vrw));
                }
                if (accumulate) {
                    vy = _mm256_add_ps(_mm256_loadu_ps(drow + n), vy);
                }
                _mm256_storeu_ps(drow + n, vy);
            }
#endif
            for (; n < n_cols; ++n) {
                float val = (float)srow[n] * (super_scale[n] * axrw);
                if (bias_f32 != NULL) {
                    val += bias_f32[n] * rw;
                }
                drow[n] = accumulate ? (drow[n] + val) : val;
            }
        } else {
            const int32_t *xsum = x_subblock_sum + (size_t)m * num_groups;
            for (n = 0u; n < n_cols; ++n) {
                float corr = litenpu_ggml_dot_f32_i32(
                    subblock_bias + (size_t)n * num_groups, xsum, num_groups);
                float val = (((float)srow[n] * super_scale[n]) + corr) * axrw;
                if (bias_f32 != NULL) {
                    val += bias_f32[n] * rw;
                }
                drow[n] = accumulate ? (drow[n] + val) : val;
            }
        }
    }
}

#ifdef __cplusplus
}
#endif

#endif /* LITENPU_ADAPTERS_COMMON_LITENPU_GGML_QUANT_SIMD_H */
