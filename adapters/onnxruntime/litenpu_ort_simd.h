/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Multi-architecture SIMD + 4x-unrolled C99 scalar primitives for the ONNX Runtime
 * adapter (`liblitenpu_ort.so` and `liblitenpu_ort_ep.so`):
 *   - x86_64: AVX2 + F16C (runtime CPUID dispatch via `__builtin_cpu_supports`,
 *     per-function `__attribute__((target("avx2,f16c")))`, zero FMA contraction).
 *   - Arm64 / AArch64: NEON ASIMD (+ FP16 when `__ARM_FP & 2`).
 *   - RISC-V RV32 / RV64: RVV 1.0 VLA (`__riscv_v_intrinsic >= 12000`, plus Zvfh
 *     when `__riscv_zvfh` is defined), falling through to 4x-unrolled scalar on
 *     baseline RV32IM / RV64GC.
 *   - Portable 4x-unrolled inline C99 scalar reference/fallback.
 *
 * Strict 0-ULP bit-exact IEEE-754 contract:
 *   - FP contraction disabled (`fp-contract=off` / `STDC FP_CONTRACT OFF`).
 *   - Exact IEEE-754 float division (`x / scale`, `v / alpha`), never reciprocal mul.
 *   - Exact separate multiplications in dequant/denorm/scale order.
 *   - Exact ties-to-even rounding with safe zero-point clamping and NaN/Inf parity.
 *   - NaN row guard delegates NaN-containing rows to exact scalar reference.
 *   - Runtime kill-switch: `LITENPU_ORT_DISABLE_SIMD=1` (or `true`) forces scalar.
 *
 * Header-only, self-contained pure C99 + arch-gated SIMD headers only.
 */

#ifndef LITENPU_ORT_SIMD_H
#define LITENPU_ORT_SIMD_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#if defined(__has_include)
#  if __has_include(<stdlib.h>)
#    include <stdlib.h>
#    define ORT_SIMD_HAVE_STDLIB 1
#  endif
#  if __has_include(<string.h>)
#    include <string.h>
#    define ORT_SIMD_HAVE_STRING 1
#  endif
#else
#  include <stdlib.h>
#  include <string.h>
#  define ORT_SIMD_HAVE_STDLIB 1
#  define ORT_SIMD_HAVE_STRING 1
#endif

#if !defined(ORT_SIMD_HAVE_STRING)
static inline void ort_simd_memcpy(void *dst, const void *src, size_t n)
{
#if defined(__GNUC__) || defined(__clang__)
    __builtin_memcpy(dst, src, n);
#else
    unsigned char *d = (unsigned char *)dst;
    const unsigned char *s = (const unsigned char *)src;
    size_t i;
    for (i = 0u; i < n; ++i) {
        d[i] = s[i];
    }
#endif
}
#else
#define ort_simd_memcpy memcpy
#endif

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define ORT_SIMD_HAVE_X86_AVX2 1
#elif defined(__aarch64__)
#include <arm_neon.h>
#define ORT_SIMD_HAVE_AARCH64_NEON 1
#elif defined(__riscv) && defined(__riscv_v_intrinsic) && (__riscv_v_intrinsic >= 12000)
#include <riscv_vector.h>
#define ORT_SIMD_HAVE_RISCV_RVV 1
#endif

#define ORT_SIMD_BIAS_NONE         0
#define ORT_SIMD_BIAS_BEFORE_F32   1
#define ORT_SIMD_BIAS_AFTER_NATIVE 2

#define ORT_SIMD_SAFE_ZP_LIMIT     1048576

#if defined(__GNUC__) && !defined(__clang__)
#  pragma GCC push_options
#  pragma GCC optimize ("fp-contract=off")
#endif

/* Runtime Override & ISA Dispatch -------------------------------------------------------------- */

static inline bool ort_simd_disabled_by_env(void)
{
#if defined(ORT_SIMD_HAVE_STDLIB)
    const char *v = getenv("LITENPU_ORT_DISABLE_SIMD");
    if (v == NULL || v[0] == '\0') {
        return false;
    }
    if (v[0] == '1' && v[1] == '\0') {
        return true;
    }
    if ((v[0] == 't' || v[0] == 'T') &&
        (v[1] == 'r' || v[1] == 'R') &&
        (v[2] == 'u' || v[2] == 'U') &&
        (v[3] == 'e' || v[3] == 'E') &&
        v[4] == '\0') {
        return true;
    }
#endif
    return false;
}

#if defined(ORT_SIMD_HAVE_X86_AVX2)
static inline bool ort_simd_cpu_has_avx2_f16c(void)
{
    static int s_cpu_state = 0; /* 0 = unknown, 1 = no, 2 = yes */
    int st = __atomic_load_n(&s_cpu_state, __ATOMIC_ACQUIRE);
    if (st == 0) {
        bool ok = (__builtin_cpu_supports("avx2") != 0) &&
                  (__builtin_cpu_supports("f16c") != 0);
        st = ok ? 2 : 1;
        __atomic_store_n(&s_cpu_state, st, __ATOMIC_RELEASE);
    }
    return (st == 2);
}
#endif

static inline const char *ort_simd_active_arch(void)
{
    if (ort_simd_disabled_by_env()) {
        return "scalar_unrolled";
    }
#if defined(ORT_SIMD_HAVE_X86_AVX2)
    if (ort_simd_cpu_has_avx2_f16c()) {
        return "x86_64_avx2_f16c";
    }
#elif defined(ORT_SIMD_HAVE_AARCH64_NEON)
    return "aarch64_neon";
#elif defined(ORT_SIMD_HAVE_RISCV_RVV)
    return "riscv_rvv";
#endif
    return "scalar_unrolled";
}

/* Exact Bit-Exact IEEE-754 Scalar Primitives --------------------------------------------------- */

static inline uint32_t ort_simd_f32_to_bits(float v)
{
    uint32_t u;
    ort_simd_memcpy(&u, &v, sizeof(u));
    return u;
}

static inline float ort_simd_bits_to_f32(uint32_t u)
{
    float v;
    ort_simd_memcpy(&v, &u, sizeof(v));
    return v;
}

static inline float ort_simd_f32_fabs(float v)
{
    return ort_simd_bits_to_f32(ort_simd_f32_to_bits(v) & 0x7FFFFFFFu);
}

static inline float ort_simd_load_f32_unaligned(const void *p)
{
    float v;
    ort_simd_memcpy(&v, p, sizeof(v));
    return v;
}

static inline uint16_t ort_simd_load_u16_unaligned(const void *p)
{
    uint16_t v;
    ort_simd_memcpy(&v, p, sizeof(v));
    return v;
}

/* Exact IEEE-754 binary16 -> binary32 matching ONNX Runtime / NumPy bit-for-bit. */
static inline float ort_simd_fp16_to_fp32(uint16_t h)
{
    uint32_t s32  = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (uint32_t)(h >> 10) & 0x1Fu;
    uint32_t mant = (uint32_t)(h & 0x03FFu);

    if (exp == 0u) {
        uint32_t e;
        if (mant == 0u) {
            return ort_simd_bits_to_f32(s32);
        }
        e = 127u - 14u;
        while ((mant & 0x0400u) == 0u) {
            mant <<= 1;
            e -= 1u;
        }
        mant &= 0x03FFu;
        return ort_simd_bits_to_f32(s32 | (e << 23) | (mant << 13));
    }
    if (exp == 31u) {
        if (mant == 0u) {
            return ort_simd_bits_to_f32(s32 | 0x7F800000u);
        }
        return ort_simd_bits_to_f32(s32 | 0x7FC00000u | (mant << 13));
    }
    return ort_simd_bits_to_f32(s32 | ((exp + 112u) << 23) | (mant << 13));
}

/* Exact IEEE-754 binary32 -> binary16 RNE matching ONNX Runtime / NumPy bit-for-bit. */
static inline uint16_t ort_simd_fp32_to_fp16(float f)
{
    uint32_t u      = ort_simd_f32_to_bits(f);
    uint16_t sign16 = (uint16_t)((u >> 16) & 0x8000u);
    uint32_t exp32  = (u >> 23) & 0xFFu;
    uint32_t mant32 = u & 0x007FFFFFu;

    if (exp32 == 255u) {
        if (mant32 == 0u) {
            return (uint16_t)(sign16 | 0x7C00u);
        }
        return (uint16_t)(sign16 | 0x7E00u | (uint16_t)(mant32 >> 13));
    }
    if (exp32 > 142u) {
        return (uint16_t)(sign16 | 0x7C00u);
    }
    if (exp32 >= 113u) {
        uint32_t exp16  = exp32 - 112u;
        uint32_t mant16 = mant32 >> 13;
        uint32_t rem    = mant32 & 0x1FFFu;
        uint32_t h_body = (exp16 << 10) | mant16;
        if (rem > 0x1000u || (rem == 0x1000u && (mant16 & 1u) != 0u)) {
            h_body += 1u;
        }
        return (uint16_t)(sign16 | h_body);
    }
    if (exp32 >= 102u) {
        uint32_t sig    = 0x00800000u | mant32;
        uint32_t shift  = 126u - exp32; /* 14..24 */
        uint32_t mant16 = sig >> shift;
        uint32_t mask   = (1u << shift) - 1u;
        uint32_t half   = 1u << (shift - 1u);
        uint32_t rem    = sig & mask;
        if (rem > half || (rem == half && (mant16 & 1u) != 0u)) {
            mant16 += 1u;
        }
        return (uint16_t)(sign16 | mant16);
    }
    return sign16;
}

static inline int32_t ort_simd_round_f32_to_i32_ties_even(float x)
{
#if defined(__clang__)
#  pragma STDC FP_CONTRACT OFF
#endif
    int32_t t;
    float   frac;

    if (x != x) {
        return 0;
    }
    if (x >= 2147483520.0f) {
        return 2147483647;
    }
    if (x <= (-2147483648.0f)) {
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

static inline uint8_t ort_simd_quantize_f32_scalar(
    float   x,
    float   scale,
    int32_t zero_point,
    bool    dst_is_uint8)
{
#if defined(__clang__)
#  pragma STDC FP_CONTRACT OFF
#endif
    int64_t q = (int64_t)ort_simd_round_f32_to_i32_ties_even(x / scale) + (int64_t)zero_point;
    if (dst_is_uint8) {
        if (q < 0) {
            q = 0;
        } else if (q > 255) {
            q = 255;
        }
        return (uint8_t)q;
    }
    if (q < -128) {
        q = -128;
    } else if (q > 127) {
        q = 127;
    }
    return (uint8_t)(int8_t)q;
}

static inline bool ort_simd_zp_safe(int32_t zp)
{
    return (zp >= -ORT_SIMD_SAFE_ZP_LIMIT && zp <= ORT_SIMD_SAFE_ZP_LIMIT);
}

/* Portable 4x-Unrolled Inline C99 Scalar Reference/Fallback Implementations -------------------- */

static inline void ort_simd_quantize_f32_to_q8_scalar(
    const uint8_t *src_f32_bytes,
    uint8_t       *dst_q8,
    size_t         num_elems,
    float          scale,
    int32_t        zero_point,
    bool           dst_is_uint8)
{
#if defined(__clang__)
#  pragma STDC FP_CONTRACT OFF
#endif
    size_t i = 0u;
    for (; i + 4u <= num_elems; i += 4u) {
        float x0 = ort_simd_load_f32_unaligned(src_f32_bytes + (i + 0u) * sizeof(float));
        float x1 = ort_simd_load_f32_unaligned(src_f32_bytes + (i + 1u) * sizeof(float));
        float x2 = ort_simd_load_f32_unaligned(src_f32_bytes + (i + 2u) * sizeof(float));
        float x3 = ort_simd_load_f32_unaligned(src_f32_bytes + (i + 3u) * sizeof(float));
        dst_q8[i + 0u] = ort_simd_quantize_f32_scalar(x0, scale, zero_point, dst_is_uint8);
        dst_q8[i + 1u] = ort_simd_quantize_f32_scalar(x1, scale, zero_point, dst_is_uint8);
        dst_q8[i + 2u] = ort_simd_quantize_f32_scalar(x2, scale, zero_point, dst_is_uint8);
        dst_q8[i + 3u] = ort_simd_quantize_f32_scalar(x3, scale, zero_point, dst_is_uint8);
    }
    for (; i < num_elems; ++i) {
        float x = ort_simd_load_f32_unaligned(src_f32_bytes + i * sizeof(float));
        dst_q8[i] = ort_simd_quantize_f32_scalar(x, scale, zero_point, dst_is_uint8);
    }
}

static inline void ort_simd_wf_apply_input_row_scalar(
    bool         src_is_fp16,
    const void  *src_row,
    float       *dst_row,
    float       *alpha_out,
    size_t       cols,
    bool         has_in_scale,
    float        in_scale,
    const float *in_bias_f32,
    size_t       in_bias_len,
    bool         in_norm_absmax,
    float        norm_eps)
{
#if defined(__clang__)
#  pragma STDC FP_CONTRACT OFF
#endif
    const uint8_t *src_b = (const uint8_t *)src_row;
    size_t c;

    if (in_norm_absmax) {
        float max_abs = 0.0f;
        float alpha;
        for (c = 0u; c < cols; ++c) {
            float v = src_is_fp16
                          ? ort_simd_fp16_to_fp32(ort_simd_load_u16_unaligned(src_b + c * 2u))
                          : ort_simd_load_f32_unaligned(src_b + c * 4u);
            float a;
            if (has_in_scale) {
                v = v * in_scale;
            }
            if (in_bias_f32 != NULL) {
                v = v + in_bias_f32[(in_bias_len == 1u) ? 0u : c];
            }
            dst_row[c] = v;
            a = ort_simd_f32_fabs(v);
            if (c == 0u || a > max_abs || a != a) {
                max_abs = a;
            }
        }
        alpha = max_abs + norm_eps;
        *alpha_out = alpha;
        c = 0u;
        for (; c + 4u <= cols; c += 4u) {
            dst_row[c + 0u] = dst_row[c + 0u] / alpha;
            dst_row[c + 1u] = dst_row[c + 1u] / alpha;
            dst_row[c + 2u] = dst_row[c + 2u] / alpha;
            dst_row[c + 3u] = dst_row[c + 3u] / alpha;
        }
        for (; c < cols; ++c) {
            dst_row[c] = dst_row[c] / alpha;
        }
    } else {
        c = 0u;
        for (; c + 4u <= cols; c += 4u) {
            float v0 = src_is_fp16
                           ? ort_simd_fp16_to_fp32(ort_simd_load_u16_unaligned(src_b + (c + 0u) * 2u))
                           : ort_simd_load_f32_unaligned(src_b + (c + 0u) * 4u);
            float v1 = src_is_fp16
                           ? ort_simd_fp16_to_fp32(ort_simd_load_u16_unaligned(src_b + (c + 1u) * 2u))
                           : ort_simd_load_f32_unaligned(src_b + (c + 1u) * 4u);
            float v2 = src_is_fp16
                           ? ort_simd_fp16_to_fp32(ort_simd_load_u16_unaligned(src_b + (c + 2u) * 2u))
                           : ort_simd_load_f32_unaligned(src_b + (c + 2u) * 4u);
            float v3 = src_is_fp16
                           ? ort_simd_fp16_to_fp32(ort_simd_load_u16_unaligned(src_b + (c + 3u) * 2u))
                           : ort_simd_load_f32_unaligned(src_b + (c + 3u) * 4u);
            if (has_in_scale) {
                v0 = v0 * in_scale;
                v1 = v1 * in_scale;
                v2 = v2 * in_scale;
                v3 = v3 * in_scale;
            }
            if (in_bias_f32 != NULL) {
                if (in_bias_len == 1u) {
                    float b = in_bias_f32[0];
                    v0 = v0 + b;
                    v1 = v1 + b;
                    v2 = v2 + b;
                    v3 = v3 + b;
                } else {
                    v0 = v0 + in_bias_f32[c + 0u];
                    v1 = v1 + in_bias_f32[c + 1u];
                    v2 = v2 + in_bias_f32[c + 2u];
                    v3 = v3 + in_bias_f32[c + 3u];
                }
            }
            dst_row[c + 0u] = v0;
            dst_row[c + 1u] = v1;
            dst_row[c + 2u] = v2;
            dst_row[c + 3u] = v3;
        }
        for (; c < cols; ++c) {
            float v = src_is_fp16
                          ? ort_simd_fp16_to_fp32(ort_simd_load_u16_unaligned(src_b + c * 2u))
                          : ort_simd_load_f32_unaligned(src_b + c * 4u);
            if (has_in_scale) {
                v = v * in_scale;
            }
            if (in_bias_f32 != NULL) {
                v = v + in_bias_f32[(in_bias_len == 1u) ? 0u : c];
            }
            dst_row[c] = v;
        }
    }
}

static inline void ort_simd_wf_input_to_q8_row_scalar(
    bool         src_is_fp16,
    const void  *src_row,
    uint8_t     *dst_q8_row,
    float       *alpha_out,
    size_t       cols,
    bool         has_in_scale,
    float        in_scale,
    const float *in_bias_f32,
    size_t       in_bias_len,
    bool         in_norm_absmax,
    float        norm_eps,
    float        q_scale,
    int32_t      q_zp,
    bool         dst_is_uint8)
{
#if defined(__clang__)
#  pragma STDC FP_CONTRACT OFF
#endif
    const uint8_t *src_b = (const uint8_t *)src_row;
    size_t c;

    if (in_norm_absmax) {
        float max_abs = 0.0f;
        float alpha;
        for (c = 0u; c < cols; ++c) {
            float v = src_is_fp16
                          ? ort_simd_fp16_to_fp32(ort_simd_load_u16_unaligned(src_b + c * 2u))
                          : ort_simd_load_f32_unaligned(src_b + c * 4u);
            float a;
            if (has_in_scale) {
                v = v * in_scale;
            }
            if (in_bias_f32 != NULL) {
                v = v + in_bias_f32[(in_bias_len == 1u) ? 0u : c];
            }
            a = ort_simd_f32_fabs(v);
            if (c == 0u || a > max_abs || a != a) {
                max_abs = a;
            }
        }
        alpha = max_abs + norm_eps;
        *alpha_out = alpha;
        c = 0u;
        for (; c + 4u <= cols; c += 4u) {
            float v0 = src_is_fp16
                           ? ort_simd_fp16_to_fp32(ort_simd_load_u16_unaligned(src_b + (c + 0u) * 2u))
                           : ort_simd_load_f32_unaligned(src_b + (c + 0u) * 4u);
            float v1 = src_is_fp16
                           ? ort_simd_fp16_to_fp32(ort_simd_load_u16_unaligned(src_b + (c + 1u) * 2u))
                           : ort_simd_load_f32_unaligned(src_b + (c + 1u) * 4u);
            float v2 = src_is_fp16
                           ? ort_simd_fp16_to_fp32(ort_simd_load_u16_unaligned(src_b + (c + 2u) * 2u))
                           : ort_simd_load_f32_unaligned(src_b + (c + 2u) * 4u);
            float v3 = src_is_fp16
                           ? ort_simd_fp16_to_fp32(ort_simd_load_u16_unaligned(src_b + (c + 3u) * 2u))
                           : ort_simd_load_f32_unaligned(src_b + (c + 3u) * 4u);
            if (has_in_scale) {
                v0 = v0 * in_scale;
                v1 = v1 * in_scale;
                v2 = v2 * in_scale;
                v3 = v3 * in_scale;
            }
            if (in_bias_f32 != NULL) {
                if (in_bias_len == 1u) {
                    float b = in_bias_f32[0];
                    v0 = v0 + b;
                    v1 = v1 + b;
                    v2 = v2 + b;
                    v3 = v3 + b;
                } else {
                    v0 = v0 + in_bias_f32[c + 0u];
                    v1 = v1 + in_bias_f32[c + 1u];
                    v2 = v2 + in_bias_f32[c + 2u];
                    v3 = v3 + in_bias_f32[c + 3u];
                }
            }
            dst_q8_row[c + 0u] = ort_simd_quantize_f32_scalar(v0 / alpha, q_scale, q_zp, dst_is_uint8);
            dst_q8_row[c + 1u] = ort_simd_quantize_f32_scalar(v1 / alpha, q_scale, q_zp, dst_is_uint8);
            dst_q8_row[c + 2u] = ort_simd_quantize_f32_scalar(v2 / alpha, q_scale, q_zp, dst_is_uint8);
            dst_q8_row[c + 3u] = ort_simd_quantize_f32_scalar(v3 / alpha, q_scale, q_zp, dst_is_uint8);
        }
        for (; c < cols; ++c) {
            float v = src_is_fp16
                          ? ort_simd_fp16_to_fp32(ort_simd_load_u16_unaligned(src_b + c * 2u))
                          : ort_simd_load_f32_unaligned(src_b + c * 4u);
            if (has_in_scale) {
                v = v * in_scale;
            }
            if (in_bias_f32 != NULL) {
                v = v + in_bias_f32[(in_bias_len == 1u) ? 0u : c];
            }
            dst_q8_row[c] = ort_simd_quantize_f32_scalar(v / alpha, q_scale, q_zp, dst_is_uint8);
        }
    } else {
        c = 0u;
        for (; c + 4u <= cols; c += 4u) {
            float v0 = src_is_fp16
                           ? ort_simd_fp16_to_fp32(ort_simd_load_u16_unaligned(src_b + (c + 0u) * 2u))
                           : ort_simd_load_f32_unaligned(src_b + (c + 0u) * 4u);
            float v1 = src_is_fp16
                           ? ort_simd_fp16_to_fp32(ort_simd_load_u16_unaligned(src_b + (c + 1u) * 2u))
                           : ort_simd_load_f32_unaligned(src_b + (c + 1u) * 4u);
            float v2 = src_is_fp16
                           ? ort_simd_fp16_to_fp32(ort_simd_load_u16_unaligned(src_b + (c + 2u) * 2u))
                           : ort_simd_load_f32_unaligned(src_b + (c + 2u) * 4u);
            float v3 = src_is_fp16
                           ? ort_simd_fp16_to_fp32(ort_simd_load_u16_unaligned(src_b + (c + 3u) * 2u))
                           : ort_simd_load_f32_unaligned(src_b + (c + 3u) * 4u);
            if (has_in_scale) {
                v0 = v0 * in_scale;
                v1 = v1 * in_scale;
                v2 = v2 * in_scale;
                v3 = v3 * in_scale;
            }
            if (in_bias_f32 != NULL) {
                if (in_bias_len == 1u) {
                    float b = in_bias_f32[0];
                    v0 = v0 + b;
                    v1 = v1 + b;
                    v2 = v2 + b;
                    v3 = v3 + b;
                } else {
                    v0 = v0 + in_bias_f32[c + 0u];
                    v1 = v1 + in_bias_f32[c + 1u];
                    v2 = v2 + in_bias_f32[c + 2u];
                    v3 = v3 + in_bias_f32[c + 3u];
                }
            }
            dst_q8_row[c + 0u] = ort_simd_quantize_f32_scalar(v0, q_scale, q_zp, dst_is_uint8);
            dst_q8_row[c + 1u] = ort_simd_quantize_f32_scalar(v1, q_scale, q_zp, dst_is_uint8);
            dst_q8_row[c + 2u] = ort_simd_quantize_f32_scalar(v2, q_scale, q_zp, dst_is_uint8);
            dst_q8_row[c + 3u] = ort_simd_quantize_f32_scalar(v3, q_scale, q_zp, dst_is_uint8);
        }
        for (; c < cols; ++c) {
            float v = src_is_fp16
                          ? ort_simd_fp16_to_fp32(ort_simd_load_u16_unaligned(src_b + c * 2u))
                          : ort_simd_load_f32_unaligned(src_b + c * 4u);
            if (has_in_scale) {
                v = v * in_scale;
            }
            if (in_bias_f32 != NULL) {
                v = v + in_bias_f32[(in_bias_len == 1u) ? 0u : c];
            }
            dst_q8_row[c] = ort_simd_quantize_f32_scalar(v, q_scale, q_zp, dst_is_uint8);
        }
    }
}

static inline void ort_simd_wf_apply_output_scalar(
    bool            dst_is_fp16,
    const float    *src_f32,
    void           *dst_ort,
    const float    *alpha_f32,
    size_t          rows,
    size_t          cols,
    bool            do_denorm,
    bool            do_wf_scale,
    float           wf_out_scale,
    int32_t         bias_order,
    size_t          bias_len,
    const float    *bias_f32,
    const uint16_t *bias_f16)
{
#if defined(__clang__)
#  pragma STDC FP_CONTRACT OFF
#endif
    size_t r, c;

    for (r = 0u; r < rows; ++r) {
        const float alpha_r = do_denorm ? alpha_f32[r] : 1.0f;
        const float *row_in = src_f32 + r * cols;

        if (!dst_is_fp16) {
            float *row_out = (float *)dst_ort + r * cols;
            c = 0u;
            for (; c + 4u <= cols; c += 4u) {
                float v0 = row_in[c + 0u];
                float v1 = row_in[c + 1u];
                float v2 = row_in[c + 2u];
                float v3 = row_in[c + 3u];
                if (do_denorm) {
                    v0 = v0 * alpha_r;
                    v1 = v1 * alpha_r;
                    v2 = v2 * alpha_r;
                    v3 = v3 * alpha_r;
                }
                if (do_wf_scale) {
                    v0 = v0 * wf_out_scale;
                    v1 = v1 * wf_out_scale;
                    v2 = v2 * wf_out_scale;
                    v3 = v3 * wf_out_scale;
                }
                if (bias_order == ORT_SIMD_BIAS_BEFORE_F32) {
                    if (bias_len == 1u) {
                        float b = bias_f32[0];
                        v0 = v0 + b;
                        v1 = v1 + b;
                        v2 = v2 + b;
                        v3 = v3 + b;
                    } else {
                        v0 = v0 + bias_f32[c + 0u];
                        v1 = v1 + bias_f32[c + 1u];
                        v2 = v2 + bias_f32[c + 2u];
                        v3 = v3 + bias_f32[c + 3u];
                    }
                } else if (bias_order == ORT_SIMD_BIAS_AFTER_NATIVE) {
                    if (bias_len == 1u) {
                        float b = ort_simd_fp16_to_fp32(bias_f16[0]);
                        v0 = v0 + b;
                        v1 = v1 + b;
                        v2 = v2 + b;
                        v3 = v3 + b;
                    } else {
                        v0 = v0 + ort_simd_fp16_to_fp32(bias_f16[c + 0u]);
                        v1 = v1 + ort_simd_fp16_to_fp32(bias_f16[c + 1u]);
                        v2 = v2 + ort_simd_fp16_to_fp32(bias_f16[c + 2u]);
                        v3 = v3 + ort_simd_fp16_to_fp32(bias_f16[c + 3u]);
                    }
                }
                row_out[c + 0u] = v0;
                row_out[c + 1u] = v1;
                row_out[c + 2u] = v2;
                row_out[c + 3u] = v3;
            }
            for (; c < cols; ++c) {
                float v = row_in[c];
                if (do_denorm) {
                    v = v * alpha_r;
                }
                if (do_wf_scale) {
                    v = v * wf_out_scale;
                }
                if (bias_order == ORT_SIMD_BIAS_BEFORE_F32) {
                    v = v + bias_f32[(bias_len == 1u) ? 0u : c];
                } else if (bias_order == ORT_SIMD_BIAS_AFTER_NATIVE) {
                    v = v + ort_simd_fp16_to_fp32(bias_f16[(bias_len == 1u) ? 0u : c]);
                }
                row_out[c] = v;
            }
        } else {
            uint16_t *row_out = (uint16_t *)dst_ort + r * cols;
            c = 0u;
            for (; c + 4u <= cols; c += 4u) {
                float v0 = row_in[c + 0u];
                float v1 = row_in[c + 1u];
                float v2 = row_in[c + 2u];
                float v3 = row_in[c + 3u];
                uint16_t h0, h1, h2, h3;
                if (do_denorm) {
                    v0 = v0 * alpha_r;
                    v1 = v1 * alpha_r;
                    v2 = v2 * alpha_r;
                    v3 = v3 * alpha_r;
                }
                if (do_wf_scale) {
                    v0 = v0 * wf_out_scale;
                    v1 = v1 * wf_out_scale;
                    v2 = v2 * wf_out_scale;
                    v3 = v3 * wf_out_scale;
                }
                if (bias_order == ORT_SIMD_BIAS_BEFORE_F32) {
                    if (bias_len == 1u) {
                        float b = bias_f32[0];
                        v0 = v0 + b;
                        v1 = v1 + b;
                        v2 = v2 + b;
                        v3 = v3 + b;
                    } else {
                        v0 = v0 + bias_f32[c + 0u];
                        v1 = v1 + bias_f32[c + 1u];
                        v2 = v2 + bias_f32[c + 2u];
                        v3 = v3 + bias_f32[c + 3u];
                    }
                }
                h0 = ort_simd_fp32_to_fp16(v0);
                h1 = ort_simd_fp32_to_fp16(v1);
                h2 = ort_simd_fp32_to_fp16(v2);
                h3 = ort_simd_fp32_to_fp16(v3);
                if (bias_order == ORT_SIMD_BIAS_AFTER_NATIVE) {
                    if (bias_len == 1u) {
                        float b = ort_simd_fp16_to_fp32(bias_f16[0]);
                        h0 = ort_simd_fp32_to_fp16(ort_simd_fp16_to_fp32(h0) + b);
                        h1 = ort_simd_fp32_to_fp16(ort_simd_fp16_to_fp32(h1) + b);
                        h2 = ort_simd_fp32_to_fp16(ort_simd_fp16_to_fp32(h2) + b);
                        h3 = ort_simd_fp32_to_fp16(ort_simd_fp16_to_fp32(h3) + b);
                    } else {
                        h0 = ort_simd_fp32_to_fp16(ort_simd_fp16_to_fp32(h0) + ort_simd_fp16_to_fp32(bias_f16[c + 0u]));
                        h1 = ort_simd_fp32_to_fp16(ort_simd_fp16_to_fp32(h1) + ort_simd_fp16_to_fp32(bias_f16[c + 1u]));
                        h2 = ort_simd_fp32_to_fp16(ort_simd_fp16_to_fp32(h2) + ort_simd_fp16_to_fp32(bias_f16[c + 2u]));
                        h3 = ort_simd_fp32_to_fp16(ort_simd_fp16_to_fp32(h3) + ort_simd_fp16_to_fp32(bias_f16[c + 3u]));
                    }
                }
                row_out[c + 0u] = h0;
                row_out[c + 1u] = h1;
                row_out[c + 2u] = h2;
                row_out[c + 3u] = h3;
            }
            for (; c < cols; ++c) {
                float v = row_in[c];
                uint16_t h;
                if (do_denorm) {
                    v = v * alpha_r;
                }
                if (do_wf_scale) {
                    v = v * wf_out_scale;
                }
                if (bias_order == ORT_SIMD_BIAS_BEFORE_F32) {
                    v = v + bias_f32[(bias_len == 1u) ? 0u : c];
                }
                h = ort_simd_fp32_to_fp16(v);
                if (bias_order == ORT_SIMD_BIAS_AFTER_NATIVE) {
                    uint16_t bh = bias_f16[(bias_len == 1u) ? 0u : c];
                    h = ort_simd_fp32_to_fp16(ort_simd_fp16_to_fp32(h) + ort_simd_fp16_to_fp32(bh));
                }
                row_out[c] = h;
            }
        }
    }
}

static inline void ort_simd_dequant_scatter_q8_to_fp_scalar(
    const uint8_t  *src_q8,
    bool            src_is_uint8,
    float           q_scale,
    int32_t         q_zp,
    void           *dst_base,
    bool            dst_is_fp16,
    size_t          copy_rows,
    size_t          slice_cols,
    size_t          full_row_elems,
    size_t          slice_col_offset,
    const float    *alpha_f32,
    bool            do_denorm,
    bool            do_wf_scale,
    float           wf_out_scale,
    int32_t         bias_order,
    size_t          bias_len,
    size_t          bias_col_offset,
    const float    *bias_f32,
    const uint16_t *bias_f16)
{
#if defined(__clang__)
#  pragma STDC FP_CONTRACT OFF
#endif
    size_t r, c;

    for (r = 0u; r < copy_rows; ++r) {
        const uint8_t *src_row = src_q8 + r * slice_cols;
        const float alpha_r = do_denorm ? alpha_f32[r] : 1.0f;

        if (!dst_is_fp16) {
            float *dst_row = (float *)dst_base + r * full_row_elems + slice_col_offset;
            c = 0u;
            for (; c + 4u <= slice_cols; c += 4u) {
                int32_t q0 = src_is_uint8 ? (int32_t)src_row[c + 0u] : (int32_t)(int8_t)src_row[c + 0u];
                int32_t q1 = src_is_uint8 ? (int32_t)src_row[c + 1u] : (int32_t)(int8_t)src_row[c + 1u];
                int32_t q2 = src_is_uint8 ? (int32_t)src_row[c + 2u] : (int32_t)(int8_t)src_row[c + 2u];
                int32_t q3 = src_is_uint8 ? (int32_t)src_row[c + 3u] : (int32_t)(int8_t)src_row[c + 3u];
                float v0 = (float)(q0 - q_zp) * q_scale;
                float v1 = (float)(q1 - q_zp) * q_scale;
                float v2 = (float)(q2 - q_zp) * q_scale;
                float v3 = (float)(q3 - q_zp) * q_scale;
                if (do_denorm) {
                    v0 = v0 * alpha_r;
                    v1 = v1 * alpha_r;
                    v2 = v2 * alpha_r;
                    v3 = v3 * alpha_r;
                }
                if (do_wf_scale) {
                    v0 = v0 * wf_out_scale;
                    v1 = v1 * wf_out_scale;
                    v2 = v2 * wf_out_scale;
                    v3 = v3 * wf_out_scale;
                }
                if (bias_order == ORT_SIMD_BIAS_BEFORE_F32) {
                    if (bias_len == 1u) {
                        float b = bias_f32[0];
                        v0 = v0 + b;
                        v1 = v1 + b;
                        v2 = v2 + b;
                        v3 = v3 + b;
                    } else {
                        size_t bo = bias_col_offset + c;
                        v0 = v0 + bias_f32[bo + 0u];
                        v1 = v1 + bias_f32[bo + 1u];
                        v2 = v2 + bias_f32[bo + 2u];
                        v3 = v3 + bias_f32[bo + 3u];
                    }
                } else if (bias_order == ORT_SIMD_BIAS_AFTER_NATIVE) {
                    if (bias_len == 1u) {
                        float b = ort_simd_fp16_to_fp32(bias_f16[0]);
                        v0 = v0 + b;
                        v1 = v1 + b;
                        v2 = v2 + b;
                        v3 = v3 + b;
                    } else {
                        size_t bo = bias_col_offset + c;
                        v0 = v0 + ort_simd_fp16_to_fp32(bias_f16[bo + 0u]);
                        v1 = v1 + ort_simd_fp16_to_fp32(bias_f16[bo + 1u]);
                        v2 = v2 + ort_simd_fp16_to_fp32(bias_f16[bo + 2u]);
                        v3 = v3 + ort_simd_fp16_to_fp32(bias_f16[bo + 3u]);
                    }
                }
                dst_row[c + 0u] = v0;
                dst_row[c + 1u] = v1;
                dst_row[c + 2u] = v2;
                dst_row[c + 3u] = v3;
            }
            for (; c < slice_cols; ++c) {
                int32_t q = src_is_uint8 ? (int32_t)src_row[c] : (int32_t)(int8_t)src_row[c];
                float v = (float)(q - q_zp) * q_scale;
                if (do_denorm) {
                    v = v * alpha_r;
                }
                if (do_wf_scale) {
                    v = v * wf_out_scale;
                }
                if (bias_order == ORT_SIMD_BIAS_BEFORE_F32) {
                    v = v + bias_f32[(bias_len == 1u) ? 0u : (bias_col_offset + c)];
                } else if (bias_order == ORT_SIMD_BIAS_AFTER_NATIVE) {
                    v = v + ort_simd_fp16_to_fp32(bias_f16[(bias_len == 1u) ? 0u : (bias_col_offset + c)]);
                }
                dst_row[c] = v;
            }
        } else {
            uint16_t *dst_row = (uint16_t *)dst_base + r * full_row_elems + slice_col_offset;
            c = 0u;
            for (; c + 4u <= slice_cols; c += 4u) {
                int32_t q0 = src_is_uint8 ? (int32_t)src_row[c + 0u] : (int32_t)(int8_t)src_row[c + 0u];
                int32_t q1 = src_is_uint8 ? (int32_t)src_row[c + 1u] : (int32_t)(int8_t)src_row[c + 1u];
                int32_t q2 = src_is_uint8 ? (int32_t)src_row[c + 2u] : (int32_t)(int8_t)src_row[c + 2u];
                int32_t q3 = src_is_uint8 ? (int32_t)src_row[c + 3u] : (int32_t)(int8_t)src_row[c + 3u];
                float v0 = (float)(q0 - q_zp) * q_scale;
                float v1 = (float)(q1 - q_zp) * q_scale;
                float v2 = (float)(q2 - q_zp) * q_scale;
                float v3 = (float)(q3 - q_zp) * q_scale;
                uint16_t h0, h1, h2, h3;
                if (do_denorm) {
                    v0 = v0 * alpha_r;
                    v1 = v1 * alpha_r;
                    v2 = v2 * alpha_r;
                    v3 = v3 * alpha_r;
                }
                if (do_wf_scale) {
                    v0 = v0 * wf_out_scale;
                    v1 = v1 * wf_out_scale;
                    v2 = v2 * wf_out_scale;
                    v3 = v3 * wf_out_scale;
                }
                if (bias_order == ORT_SIMD_BIAS_BEFORE_F32) {
                    if (bias_len == 1u) {
                        float b = bias_f32[0];
                        v0 = v0 + b;
                        v1 = v1 + b;
                        v2 = v2 + b;
                        v3 = v3 + b;
                    } else {
                        size_t bo = bias_col_offset + c;
                        v0 = v0 + bias_f32[bo + 0u];
                        v1 = v1 + bias_f32[bo + 1u];
                        v2 = v2 + bias_f32[bo + 2u];
                        v3 = v3 + bias_f32[bo + 3u];
                    }
                }
                h0 = ort_simd_fp32_to_fp16(v0);
                h1 = ort_simd_fp32_to_fp16(v1);
                h2 = ort_simd_fp32_to_fp16(v2);
                h3 = ort_simd_fp32_to_fp16(v3);
                if (bias_order == ORT_SIMD_BIAS_AFTER_NATIVE) {
                    if (bias_len == 1u) {
                        float b = ort_simd_fp16_to_fp32(bias_f16[0]);
                        h0 = ort_simd_fp32_to_fp16(ort_simd_fp16_to_fp32(h0) + b);
                        h1 = ort_simd_fp32_to_fp16(ort_simd_fp16_to_fp32(h1) + b);
                        h2 = ort_simd_fp32_to_fp16(ort_simd_fp16_to_fp32(h2) + b);
                        h3 = ort_simd_fp32_to_fp16(ort_simd_fp16_to_fp32(h3) + b);
                    } else {
                        size_t bo = bias_col_offset + c;
                        h0 = ort_simd_fp32_to_fp16(ort_simd_fp16_to_fp32(h0) + ort_simd_fp16_to_fp32(bias_f16[bo + 0u]));
                        h1 = ort_simd_fp32_to_fp16(ort_simd_fp16_to_fp32(h1) + ort_simd_fp16_to_fp32(bias_f16[bo + 1u]));
                        h2 = ort_simd_fp32_to_fp16(ort_simd_fp16_to_fp32(h2) + ort_simd_fp16_to_fp32(bias_f16[bo + 2u]));
                        h3 = ort_simd_fp32_to_fp16(ort_simd_fp16_to_fp32(h3) + ort_simd_fp16_to_fp32(bias_f16[bo + 3u]));
                    }
                }
                dst_row[c + 0u] = h0;
                dst_row[c + 1u] = h1;
                dst_row[c + 2u] = h2;
                dst_row[c + 3u] = h3;
            }
            for (; c < slice_cols; ++c) {
                int32_t q = src_is_uint8 ? (int32_t)src_row[c] : (int32_t)(int8_t)src_row[c];
                float v = (float)(q - q_zp) * q_scale;
                uint16_t h;
                if (do_denorm) {
                    v = v * alpha_r;
                }
                if (do_wf_scale) {
                    v = v * wf_out_scale;
                }
                if (bias_order == ORT_SIMD_BIAS_BEFORE_F32) {
                    v = v + bias_f32[(bias_len == 1u) ? 0u : (bias_col_offset + c)];
                }
                h = ort_simd_fp32_to_fp16(v);
                if (bias_order == ORT_SIMD_BIAS_AFTER_NATIVE) {
                    uint16_t bh = bias_f16[(bias_len == 1u) ? 0u : (bias_col_offset + c)];
                    h = ort_simd_fp32_to_fp16(ort_simd_fp16_to_fp32(h) + ort_simd_fp16_to_fp32(bh));
                }
                dst_row[c] = h;
            }
        }
    }
}

/* ============================================================================================== */
/* Backend 1: x86_64 AVX2 + F16C (NO FMA in target attribute!)                                    */
/* ============================================================================================== */

#if defined(ORT_SIMD_HAVE_X86_AVX2)

#define ORT_SIMD_X86_FROUND_RNE_NO_EXC (_MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)

static __attribute__((target("avx2,f16c"), unused)) __m256i ort_avx2_quant8_vec(
    __m256  vx,
    __m256  vscale,
    __m256  vlo_f,
    __m256  vhi_f,
    __m256i vzp)
{
#if defined(__clang__)
#  pragma STDC FP_CONTRACT OFF
#endif
    __m256 qf  = _mm256_div_ps(vx, vscale);
    __m256 ord = _mm256_cmp_ps(qf, qf, _CMP_ORD_Q);
    __m256i qi;
    qf = _mm256_and_ps(qf, ord);
    qf = _mm256_max_ps(qf, vlo_f);
    qf = _mm256_min_ps(qf, vhi_f);
    qf = _mm256_round_ps(qf, ORT_SIMD_X86_FROUND_RNE_NO_EXC);
    qi = _mm256_cvttps_epi32(qf);
    return _mm256_add_epi32(qi, vzp);
}

static __attribute__((target("avx2,f16c"), unused)) void ort_avx2_store_q8_8(
    uint8_t *dst,
    __m256i  qi,
    bool     dst_is_uint8)
{
    __m128i lo  = _mm256_castsi256_si128(qi);
    __m128i hi  = _mm256_extracti128_si256(qi, 1);
    __m128i p16 = _mm_packs_epi32(lo, hi);
    __m128i p8  = dst_is_uint8 ? _mm_packus_epi16(p16, p16) : _mm_packs_epi16(p16, p16);
    uint64_t out8 = (uint64_t)_mm_cvtsi128_si64(p8);
    ort_simd_memcpy(dst, &out8, sizeof(out8));
}

static __attribute__((target("avx2,f16c"), unused)) void ort_avx2_store_q8_32(
    uint8_t *dst,
    __m256i  q0,
    __m256i  q1,
    __m256i  q2,
    __m256i  q3,
    bool     dst_is_uint8)
{
    __m256i p01  = _mm256_packs_epi32(q0, q1);
    __m256i p23  = _mm256_packs_epi32(q2, q3);
    __m256i pack = dst_is_uint8 ? _mm256_packus_epi16(p01, p23)
                                : _mm256_packs_epi16(p01, p23);
    __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    __m256i out  = _mm256_permutevar8x32_epi32(pack, perm);
    _mm256_storeu_si256((__m256i *)dst, out);
}

static __attribute__((target("avx2,f16c"), unused)) float ort_avx2_hmax_ps(__m256 v)
{
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 m  = _mm_max_ps(lo, hi);
    __m128 sh = _mm_movehl_ps(m, m);
    m = _mm_max_ps(m, sh);
    sh = _mm_shuffle_ps(m, m, 0x55);
    m = _mm_max_ps(m, sh);
    return _mm_cvtss_f32(m);
}

static __attribute__((target("avx2,f16c"), unused)) void ort_simd_quantize_f32_to_q8_avx2(
    const float *src_f32,
    uint8_t     *dst_q8,
    size_t       num_elems,
    float        scale,
    int32_t      zero_point,
    bool         dst_is_uint8)
{
#if defined(__clang__)
#  pragma STDC FP_CONTRACT OFF
#endif
    const int32_t qmin = dst_is_uint8 ? 0 : -128;
    const int32_t qmax = dst_is_uint8 ? 255 : 127;
    const __m256  vscale = _mm256_set1_ps(scale);
    const __m256  vlo_f  = _mm256_set1_ps((float)(qmin - zero_point));
    const __m256  vhi_f  = _mm256_set1_ps((float)(qmax - zero_point));
    const __m256i vzp    = _mm256_set1_epi32(zero_point);
    size_t i = 0u;

    for (; i + 32u <= num_elems; i += 32u) {
        __m256i q0 = ort_avx2_quant8_vec(_mm256_loadu_ps(src_f32 + i +  0u), vscale, vlo_f, vhi_f, vzp);
        __m256i q1 = ort_avx2_quant8_vec(_mm256_loadu_ps(src_f32 + i +  8u), vscale, vlo_f, vhi_f, vzp);
        __m256i q2 = ort_avx2_quant8_vec(_mm256_loadu_ps(src_f32 + i + 16u), vscale, vlo_f, vhi_f, vzp);
        __m256i q3 = ort_avx2_quant8_vec(_mm256_loadu_ps(src_f32 + i + 24u), vscale, vlo_f, vhi_f, vzp);
        ort_avx2_store_q8_32(dst_q8 + i, q0, q1, q2, q3, dst_is_uint8);
    }
    for (; i + 8u <= num_elems; i += 8u) {
        __m256i q0 = ort_avx2_quant8_vec(_mm256_loadu_ps(src_f32 + i), vscale, vlo_f, vhi_f, vzp);
        ort_avx2_store_q8_8(dst_q8 + i, q0, dst_is_uint8);
    }
    for (; i < num_elems; ++i) {
        dst_q8[i] = ort_simd_quantize_f32_scalar(src_f32[i], scale, zero_point, dst_is_uint8);
    }
}

static __attribute__((target("avx2,f16c"), unused)) __m256 ort_avx2_load_wf_in8(
    bool            src_is_fp16,
    const uint16_t *src16,
    const float    *src32,
    size_t          c,
    bool            has_in_scale,
    __m256          vin_scale,
    const float    *in_bias_f32,
    size_t          in_bias_len,
    __m256          vbias_scalar)
{
#if defined(__clang__)
#  pragma STDC FP_CONTRACT OFF
#endif
    __m256 v = src_is_fp16
                   ? _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(src16 + c)))
                   : _mm256_loadu_ps(src32 + c);
    if (has_in_scale) {
        v = _mm256_mul_ps(v, vin_scale);
    }
    if (in_bias_f32 != NULL) {
        __m256 vb = (in_bias_len == 1u) ? vbias_scalar : _mm256_loadu_ps(in_bias_f32 + c);
        v = _mm256_add_ps(v, vb);
    }
    return v;
}

static __attribute__((target("avx2,f16c"), unused)) void ort_simd_wf_apply_input_avx2(
    bool         src_is_fp16,
    const void  *src_raw,
    float       *dst_f32,
    float       *alpha_f32,
    size_t       rows,
    size_t       cols,
    bool         has_in_scale,
    float        in_scale,
    const float *in_bias_f32,
    size_t       in_bias_len,
    bool         in_norm_absmax,
    float        norm_eps)
{
#if defined(__clang__)
#  pragma STDC FP_CONTRACT OFF
#endif
    const uint16_t *src16 = (const uint16_t *)src_raw;
    const float    *src32 = (const float *)src_raw;
    const __m256 vin_scale    = _mm256_set1_ps(in_scale);
    const __m256 vbias_scalar = (in_bias_f32 != NULL && in_bias_len == 1u)
                                    ? _mm256_set1_ps(in_bias_f32[0])
                                    : _mm256_setzero_ps();
    const __m256 vabs_mask    = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    size_t r;

    for (r = 0u; r < rows; ++r) {
        const uint16_t *s16_row = src16 + r * cols;
        const float    *s32_row = src32 + r * cols;
        float          *dst_row = dst_f32 + r * cols;
        size_t c = 0u;

        if (in_norm_absmax) {
            __m256 vmax = _mm256_setzero_ps();
            __m256 vord = _mm256_castsi256_ps(_mm256_set1_epi32(-1));
            float  max_abs = 0.0f;
            bool   has_nan = false;

            for (; c + 8u <= cols; c += 8u) {
                __m256 v = ort_avx2_load_wf_in8(
                    src_is_fp16, s16_row, s32_row, c,
                    has_in_scale, vin_scale, in_bias_f32, in_bias_len, vbias_scalar);
                __m256 a = _mm256_and_ps(v, vabs_mask);
                _mm256_storeu_ps(dst_row + c, v);
                vord = _mm256_and_ps(vord, _mm256_cmp_ps(a, a, _CMP_ORD_Q));
                vmax = _mm256_max_ps(vmax, a);
            }
            if (_mm256_movemask_ps(vord) != 0xFF) {
                has_nan = true;
            } else if (cols >= 8u) {
                max_abs = ort_avx2_hmax_ps(vmax);
            }
            for (; c < cols && !has_nan; ++c) {
                float v = src_is_fp16 ? ort_simd_fp16_to_fp32(s16_row[c]) : s32_row[c];
                float a;
                if (has_in_scale) {
                    v = v * in_scale;
                }
                if (in_bias_f32 != NULL) {
                    v = v + in_bias_f32[(in_bias_len == 1u) ? 0u : c];
                }
                dst_row[c] = v;
                a = ort_simd_f32_fabs(v);
                if (a != a) {
                    has_nan = true;
                } else if (c == 0u || a > max_abs) {
                    max_abs = a;
                }
            }
            if (has_nan) {
                const void *srow = src_is_fp16 ? (const void *)s16_row : (const void *)s32_row;
                ort_simd_wf_apply_input_row_scalar(
                    src_is_fp16, srow, dst_row, &alpha_f32[r], cols,
                    has_in_scale, in_scale, in_bias_f32, in_bias_len,
                    true, norm_eps);
                continue;
            }
            {
                const float alpha = max_abs + norm_eps;
                const __m256 valpha = _mm256_set1_ps(alpha);
                alpha_f32[r] = alpha;
                c = 0u;
                for (; c + 8u <= cols; c += 8u) {
                    __m256 v = _mm256_loadu_ps(dst_row + c);
                    _mm256_storeu_ps(dst_row + c, _mm256_div_ps(v, valpha));
                }
                for (; c < cols; ++c) {
                    dst_row[c] = dst_row[c] / alpha;
                }
            }
        } else {
            for (; c + 8u <= cols; c += 8u) {
                __m256 v = ort_avx2_load_wf_in8(
                    src_is_fp16, s16_row, s32_row, c,
                    has_in_scale, vin_scale, in_bias_f32, in_bias_len, vbias_scalar);
                _mm256_storeu_ps(dst_row + c, v);
            }
            for (; c < cols; ++c) {
                float v = src_is_fp16 ? ort_simd_fp16_to_fp32(s16_row[c]) : s32_row[c];
                if (has_in_scale) {
                    v = v * in_scale;
                }
                if (in_bias_f32 != NULL) {
                    v = v + in_bias_f32[(in_bias_len == 1u) ? 0u : c];
                }
                dst_row[c] = v;
            }
        }
    }
}

static __attribute__((target("avx2,f16c"), unused)) void ort_simd_wf_input_to_q8_avx2(
    bool         src_is_fp16,
    const void  *src_raw,
    uint8_t     *dst_q8,
    float       *alpha_f32,
    size_t       rows,
    size_t       cols,
    bool         has_in_scale,
    float        in_scale,
    const float *in_bias_f32,
    size_t       in_bias_len,
    bool         in_norm_absmax,
    float        norm_eps,
    float        q_scale,
    int32_t      q_zp,
    bool         dst_is_uint8)
{
#if defined(__clang__)
#  pragma STDC FP_CONTRACT OFF
#endif
    const uint16_t *src16 = (const uint16_t *)src_raw;
    const float    *src32 = (const float *)src_raw;
    const int32_t   qmin  = dst_is_uint8 ? 0 : -128;
    const int32_t   qmax  = dst_is_uint8 ? 255 : 127;
    const __m256    vin_scale    = _mm256_set1_ps(in_scale);
    const __m256    vbias_scalar = (in_bias_f32 != NULL && in_bias_len == 1u)
                                       ? _mm256_set1_ps(in_bias_f32[0])
                                       : _mm256_setzero_ps();
    const __m256    vabs_mask    = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256    vq_scale     = _mm256_set1_ps(q_scale);
    const __m256    vlo_f        = _mm256_set1_ps((float)(qmin - q_zp));
    const __m256    vhi_f        = _mm256_set1_ps((float)(qmax - q_zp));
    const __m256i   vzp          = _mm256_set1_epi32(q_zp);
    size_t r;

    for (r = 0u; r < rows; ++r) {
        const uint16_t *s16_row = src16 + r * cols;
        const float    *s32_row = src32 + r * cols;
        uint8_t        *dst_row = dst_q8 + r * cols;
        size_t c = 0u;

        if (in_norm_absmax) {
            /* Pass 1 (row-local L1): find max_abs + NaN guard with ZERO wf_in_f32 buffer. */
            __m256 vmax = _mm256_setzero_ps();
            __m256 vord = _mm256_castsi256_ps(_mm256_set1_epi32(-1));
            float  max_abs = 0.0f;
            bool   has_nan = false;

            for (; c + 8u <= cols; c += 8u) {
                __m256 v = ort_avx2_load_wf_in8(
                    src_is_fp16, s16_row, s32_row, c,
                    has_in_scale, vin_scale, in_bias_f32, in_bias_len, vbias_scalar);
                __m256 a = _mm256_and_ps(v, vabs_mask);
                vord = _mm256_and_ps(vord, _mm256_cmp_ps(a, a, _CMP_ORD_Q));
                vmax = _mm256_max_ps(vmax, a);
            }
            if (_mm256_movemask_ps(vord) != 0xFF) {
                has_nan = true;
            } else if (cols >= 8u) {
                max_abs = ort_avx2_hmax_ps(vmax);
            }
            for (; c < cols && !has_nan; ++c) {
                float v = src_is_fp16 ? ort_simd_fp16_to_fp32(s16_row[c]) : s32_row[c];
                float a;
                if (has_in_scale) {
                    v = v * in_scale;
                }
                if (in_bias_f32 != NULL) {
                    v = v + in_bias_f32[(in_bias_len == 1u) ? 0u : c];
                }
                a = ort_simd_f32_fabs(v);
                if (a != a) {
                    has_nan = true;
                } else if (c == 0u || a > max_abs) {
                    max_abs = a;
                }
            }
            if (has_nan) {
                const void *srow = src_is_fp16 ? (const void *)s16_row : (const void *)s32_row;
                ort_simd_wf_input_to_q8_row_scalar(
                    src_is_fp16, srow, dst_row, &alpha_f32[r], cols,
                    has_in_scale, in_scale, in_bias_f32, in_bias_len,
                    true, norm_eps, q_scale, q_zp, dst_is_uint8);
                continue;
            }
            /* Pass 2 (row-local L1): normalize (/ alpha) + quantize (/ q_scale) -> dst_q8. */
            {
                const float alpha = max_abs + norm_eps;
                const __m256 valpha = _mm256_set1_ps(alpha);
                alpha_f32[r] = alpha;
                c = 0u;
                for (; c + 32u <= cols; c += 32u) {
                    __m256 v0 = _mm256_div_ps(ort_avx2_load_wf_in8(src_is_fp16, s16_row, s32_row, c +  0u, has_in_scale, vin_scale, in_bias_f32, in_bias_len, vbias_scalar), valpha);
                    __m256 v1 = _mm256_div_ps(ort_avx2_load_wf_in8(src_is_fp16, s16_row, s32_row, c +  8u, has_in_scale, vin_scale, in_bias_f32, in_bias_len, vbias_scalar), valpha);
                    __m256 v2 = _mm256_div_ps(ort_avx2_load_wf_in8(src_is_fp16, s16_row, s32_row, c + 16u, has_in_scale, vin_scale, in_bias_f32, in_bias_len, vbias_scalar), valpha);
                    __m256 v3 = _mm256_div_ps(ort_avx2_load_wf_in8(src_is_fp16, s16_row, s32_row, c + 24u, has_in_scale, vin_scale, in_bias_f32, in_bias_len, vbias_scalar), valpha);
                    __m256i q0 = ort_avx2_quant8_vec(v0, vq_scale, vlo_f, vhi_f, vzp);
                    __m256i q1 = ort_avx2_quant8_vec(v1, vq_scale, vlo_f, vhi_f, vzp);
                    __m256i q2 = ort_avx2_quant8_vec(v2, vq_scale, vlo_f, vhi_f, vzp);
                    __m256i q3 = ort_avx2_quant8_vec(v3, vq_scale, vlo_f, vhi_f, vzp);
                    ort_avx2_store_q8_32(dst_row + c, q0, q1, q2, q3, dst_is_uint8);
                }
                for (; c + 8u <= cols; c += 8u) {
                    __m256 v0 = _mm256_div_ps(ort_avx2_load_wf_in8(src_is_fp16, s16_row, s32_row, c, has_in_scale, vin_scale, in_bias_f32, in_bias_len, vbias_scalar), valpha);
                    __m256i q0 = ort_avx2_quant8_vec(v0, vq_scale, vlo_f, vhi_f, vzp);
                    ort_avx2_store_q8_8(dst_row + c, q0, dst_is_uint8);
                }
                for (; c < cols; ++c) {
                    float v = src_is_fp16 ? ort_simd_fp16_to_fp32(s16_row[c]) : s32_row[c];
                    if (has_in_scale) {
                        v = v * in_scale;
                    }
                    if (in_bias_f32 != NULL) {
                        v = v + in_bias_f32[(in_bias_len == 1u) ? 0u : c];
                    }
                    dst_row[c] = ort_simd_quantize_f32_scalar(v / alpha, q_scale, q_zp, dst_is_uint8);
                }
            }
        } else {
            for (; c + 32u <= cols; c += 32u) {
                __m256 v0 = ort_avx2_load_wf_in8(src_is_fp16, s16_row, s32_row, c +  0u, has_in_scale, vin_scale, in_bias_f32, in_bias_len, vbias_scalar);
                __m256 v1 = ort_avx2_load_wf_in8(src_is_fp16, s16_row, s32_row, c +  8u, has_in_scale, vin_scale, in_bias_f32, in_bias_len, vbias_scalar);
                __m256 v2 = ort_avx2_load_wf_in8(src_is_fp16, s16_row, s32_row, c + 16u, has_in_scale, vin_scale, in_bias_f32, in_bias_len, vbias_scalar);
                __m256 v3 = ort_avx2_load_wf_in8(src_is_fp16, s16_row, s32_row, c + 24u, has_in_scale, vin_scale, in_bias_f32, in_bias_len, vbias_scalar);
                __m256i q0 = ort_avx2_quant8_vec(v0, vq_scale, vlo_f, vhi_f, vzp);
                __m256i q1 = ort_avx2_quant8_vec(v1, vq_scale, vlo_f, vhi_f, vzp);
                __m256i q2 = ort_avx2_quant8_vec(v2, vq_scale, vlo_f, vhi_f, vzp);
                __m256i q3 = ort_avx2_quant8_vec(v3, vq_scale, vlo_f, vhi_f, vzp);
                ort_avx2_store_q8_32(dst_row + c, q0, q1, q2, q3, dst_is_uint8);
            }
            for (; c + 8u <= cols; c += 8u) {
                __m256 v0 = ort_avx2_load_wf_in8(src_is_fp16, s16_row, s32_row, c, has_in_scale, vin_scale, in_bias_f32, in_bias_len, vbias_scalar);
                __m256i q0 = ort_avx2_quant8_vec(v0, vq_scale, vlo_f, vhi_f, vzp);
                ort_avx2_store_q8_8(dst_row + c, q0, dst_is_uint8);
            }
            for (; c < cols; ++c) {
                float v = src_is_fp16 ? ort_simd_fp16_to_fp32(s16_row[c]) : s32_row[c];
                if (has_in_scale) {
                    v = v * in_scale;
                }
                if (in_bias_f32 != NULL) {
                    v = v + in_bias_f32[(in_bias_len == 1u) ? 0u : c];
                }
                dst_row[c] = ort_simd_quantize_f32_scalar(v, q_scale, q_zp, dst_is_uint8);
            }
        }
    }
}

static __attribute__((target("avx2,f16c"), unused)) void ort_avx2_store_out8(
    __m256          v,
    bool            dst_is_fp16,
    float          *dst32,
    uint16_t       *dst16,
    size_t          c,
    bool            do_denorm,
    __m256          valpha_r,
    bool            do_wf_scale,
    __m256          vwf_scale,
    int32_t         bias_order,
    size_t          bias_len,
    size_t          bias_col_offset,
    const float    *bias_f32,
    const uint16_t *bias_f16,
    __m256          vbias_scalar)
{
#if defined(__clang__)
#  pragma STDC FP_CONTRACT OFF
#endif
    if (do_denorm) {
        v = _mm256_mul_ps(v, valpha_r);
    }
    if (do_wf_scale) {
        v = _mm256_mul_ps(v, vwf_scale);
    }
    if (bias_order == ORT_SIMD_BIAS_BEFORE_F32) {
        __m256 vb = (bias_len == 1u) ? vbias_scalar : _mm256_loadu_ps(bias_f32 + bias_col_offset + c);
        v = _mm256_add_ps(v, vb);
    }
    if (!dst_is_fp16) {
        if (bias_order == ORT_SIMD_BIAS_AFTER_NATIVE) {
            __m256 vb = (bias_len == 1u)
                            ? vbias_scalar
                            : _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(bias_f16 + bias_col_offset + c)));
            v = _mm256_add_ps(v, vb);
        }
        _mm256_storeu_ps(dst32 + c, v);
    } else {
        __m128i vh = _mm256_cvtps_ph(v, ORT_SIMD_X86_FROUND_RNE_NO_EXC);
        if (bias_order == ORT_SIMD_BIAS_AFTER_NATIVE) {
            __m256 vf_h = _mm256_cvtph_ps(vh);
            __m256 vb   = (bias_len == 1u)
                              ? vbias_scalar
                              : _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(bias_f16 + bias_col_offset + c)));
            vh = _mm256_cvtps_ph(_mm256_add_ps(vf_h, vb), ORT_SIMD_X86_FROUND_RNE_NO_EXC);
        }
        _mm_storeu_si128((__m128i *)(dst16 + c), vh);
    }
}

static __attribute__((target("avx2,f16c"), unused)) void ort_simd_wf_apply_output_avx2(
    bool            dst_is_fp16,
    const float    *src_f32,
    void           *dst_ort,
    const float    *alpha_f32,
    size_t          rows,
    size_t          cols,
    bool            do_denorm,
    bool            do_wf_scale,
    float           wf_out_scale,
    int32_t         bias_order,
    size_t          bias_len,
    const float    *bias_f32,
    const uint16_t *bias_f16)
{
#if defined(__clang__)
#  pragma STDC FP_CONTRACT OFF
#endif
    const __m256 vwf_scale = _mm256_set1_ps(wf_out_scale);
    __m256 vbias_scalar = _mm256_setzero_ps();
    size_t r;

    if (bias_order == ORT_SIMD_BIAS_BEFORE_F32 && bias_len == 1u) {
        vbias_scalar = _mm256_set1_ps(bias_f32[0]);
    } else if (bias_order == ORT_SIMD_BIAS_AFTER_NATIVE && bias_len == 1u) {
        vbias_scalar = _mm256_set1_ps(ort_simd_fp16_to_fp32(bias_f16[0]));
    }

    for (r = 0u; r < rows; ++r) {
        const float   alpha_r  = do_denorm ? alpha_f32[r] : 1.0f;
        const __m256  valpha_r = _mm256_set1_ps(alpha_r);
        const float  *row_in   = src_f32 + r * cols;
        float        *dst32    = dst_is_fp16 ? NULL : ((float *)dst_ort + r * cols);
        uint16_t     *dst16    = dst_is_fp16 ? ((uint16_t *)dst_ort + r * cols) : NULL;
        size_t c = 0u;

        for (; c + 8u <= cols; c += 8u) {
            __m256 v = _mm256_loadu_ps(row_in + c);
            ort_avx2_store_out8(
                v, dst_is_fp16, dst32, dst16, c,
                do_denorm, valpha_r, do_wf_scale, vwf_scale,
                bias_order, bias_len, 0u, bias_f32, bias_f16, vbias_scalar);
        }
        for (; c < cols; ++c) {
            float v = row_in[c];
            if (do_denorm) {
                v = v * alpha_r;
            }
            if (do_wf_scale) {
                v = v * wf_out_scale;
            }
            if (bias_order == ORT_SIMD_BIAS_BEFORE_F32) {
                v = v + bias_f32[(bias_len == 1u) ? 0u : c];
            }
            if (!dst_is_fp16) {
                if (bias_order == ORT_SIMD_BIAS_AFTER_NATIVE) {
                    v = v + ort_simd_fp16_to_fp32(bias_f16[(bias_len == 1u) ? 0u : c]);
                }
                dst32[c] = v;
            } else {
                uint16_t h = ort_simd_fp32_to_fp16(v);
                if (bias_order == ORT_SIMD_BIAS_AFTER_NATIVE) {
                    uint16_t bh = bias_f16[(bias_len == 1u) ? 0u : c];
                    h = ort_simd_fp32_to_fp16(ort_simd_fp16_to_fp32(h) + ort_simd_fp16_to_fp32(bh));
                }
                dst16[c] = h;
            }
        }
    }
}

static __attribute__((target("avx2,f16c"), unused)) void ort_simd_dequant_scatter_q8_to_fp_avx2(
    const uint8_t  *src_q8,
    bool            src_is_uint8,
    float           q_scale,
    int32_t         q_zp,
    void           *dst_base,
    bool            dst_is_fp16,
    size_t          copy_rows,
    size_t          slice_cols,
    size_t          full_row_elems,
    size_t          slice_col_offset,
    const float    *alpha_f32,
    bool            do_denorm,
    bool            do_wf_scale,
    float           wf_out_scale,
    int32_t         bias_order,
    size_t          bias_len,
    size_t          bias_col_offset,
    const float    *bias_f32,
    const uint16_t *bias_f16)
{
#if defined(__clang__)
#  pragma STDC FP_CONTRACT OFF
#endif
    const __m256i vq_zp     = _mm256_set1_epi32(q_zp);
    const __m256  vq_scale  = _mm256_set1_ps(q_scale);
    const __m256  vwf_scale = _mm256_set1_ps(wf_out_scale);
    __m256 vbias_scalar     = _mm256_setzero_ps();
    size_t r;

    if (bias_order == ORT_SIMD_BIAS_BEFORE_F32 && bias_len == 1u) {
        vbias_scalar = _mm256_set1_ps(bias_f32[0]);
    } else if (bias_order == ORT_SIMD_BIAS_AFTER_NATIVE && bias_len == 1u) {
        vbias_scalar = _mm256_set1_ps(ort_simd_fp16_to_fp32(bias_f16[0]));
    }

    for (r = 0u; r < copy_rows; ++r) {
        const uint8_t *src_row  = src_q8 + r * slice_cols;
        const float    alpha_r  = do_denorm ? alpha_f32[r] : 1.0f;
        const __m256   valpha_r = _mm256_set1_ps(alpha_r);
        float         *dst32    = dst_is_fp16 ? NULL
                                              : ((float *)dst_base + r * full_row_elems + slice_col_offset);
        uint16_t      *dst16    = dst_is_fp16 ? ((uint16_t *)dst_base + r * full_row_elems + slice_col_offset)
                                              : NULL;
        size_t c = 0u;

        for (; c + 8u <= slice_cols; c += 8u) {
            __m128i raw8 = _mm_loadl_epi64((const __m128i *)(src_row + c));
            __m256i qi   = src_is_uint8 ? _mm256_cvtepu8_epi32(raw8)
                                        : _mm256_cvtepi8_epi32(raw8);
            __m256  vf   = _mm256_cvtepi32_ps(_mm256_sub_epi32(qi, vq_zp));
            __m256  v    = _mm256_mul_ps(vf, vq_scale);
            ort_avx2_store_out8(
                v, dst_is_fp16, dst32, dst16, c,
                do_denorm, valpha_r, do_wf_scale, vwf_scale,
                bias_order, bias_len, bias_col_offset, bias_f32, bias_f16, vbias_scalar);
        }
        for (; c < slice_cols; ++c) {
            int32_t q = src_is_uint8 ? (int32_t)src_row[c] : (int32_t)(int8_t)src_row[c];
            float v = (float)(q - q_zp) * q_scale;
            if (do_denorm) {
                v = v * alpha_r;
            }
            if (do_wf_scale) {
                v = v * wf_out_scale;
            }
            if (bias_order == ORT_SIMD_BIAS_BEFORE_F32) {
                v = v + bias_f32[(bias_len == 1u) ? 0u : (bias_col_offset + c)];
            }
            if (!dst_is_fp16) {
                if (bias_order == ORT_SIMD_BIAS_AFTER_NATIVE) {
                    v = v + ort_simd_fp16_to_fp32(bias_f16[(bias_len == 1u) ? 0u : (bias_col_offset + c)]);
                }
                dst32[c] = v;
            } else {
                uint16_t h = ort_simd_fp32_to_fp16(v);
                if (bias_order == ORT_SIMD_BIAS_AFTER_NATIVE) {
                    uint16_t bh = bias_f16[(bias_len == 1u) ? 0u : (bias_col_offset + c)];
                    h = ort_simd_fp32_to_fp16(ort_simd_fp16_to_fp32(h) + ort_simd_fp16_to_fp32(bh));
                }
                dst16[c] = h;
            }
        }
    }
}

/* ============================================================================================== */
/* Backend 2: Arm64 / AArch64 NEON (+ FP16 when __ARM_FP & 2)                                     */
/* ============================================================================================== */

#elif defined(ORT_SIMD_HAVE_AARCH64_NEON)

static inline int32x4_t ort_neon_quant4_vec(
    float32x4_t vx,
    float32x4_t vscale,
    float32x4_t vlo_f,
    float32x4_t vhi_f,
    int32x4_t   vzp)
{
#if defined(__clang__)
#  pragma STDC FP_CONTRACT OFF
#endif
    float32x4_t qf  = vdivq_f32(vx, vscale);
    uint32x4_t  ord = vceqq_f32(qf, qf);
    qf = vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(qf), ord));
    qf = vmaxq_f32(qf, vlo_f);
    qf = vminq_f32(qf, vhi_f);
    qf = vrndnq_f32(qf);
    return vaddq_s32(vcvtnq_s32_f32(qf), vzp);
}

static inline float32x4_t ort_neon_load_f16_4(const uint16_t *p)
{
#if defined(__ARM_FP) && (__ARM_FP & 2)
    uint16x4_t u16 = vld1_u16(p);
    uint16x4_t exp_m = vdup_n_u16(0x7C00u);
    uint16x4_t mant_m = vdup_n_u16(0x03FFu);
    uint16x4_t is_exp31 = vceq_u16(vand_u16(u16, exp_m), exp_m);
    uint16x4_t has_mant = vcgt_u16(vand_u16(u16, mant_m), vdup_n_u16(0u));
    uint16x4_t is_nan = vand_u16(is_exp31, has_mant);
    if (vmaxv_u16(is_nan) == 0u) {
        return vcvt_f32_f16(vreinterpret_f16_u16(u16));
    }
#endif
    {
        float tmp[4];
        tmp[0] = ort_simd_fp16_to_fp32(p[0]);
        tmp[1] = ort_simd_fp16_to_fp32(p[1]);
        tmp[2] = ort_simd_fp16_to_fp32(p[2]);
        tmp[3] = ort_simd_fp16_to_fp32(p[3]);
        return vld1q_f32(tmp);
    }
}

static inline uint16x4_t ort_neon_f32_to_f16_4(float32x4_t v)
{
#if defined(__ARM_FP) && (__ARM_FP & 2)
    uint32x4_t ord = vceqq_f32(v, v);
    if (vminvq_u32(ord) != 0u) {
        return vreinterpret_u16_f16(vcvt_f16_f32(v));
    }
#endif
    {
        float tf[4];
        uint16_t th[4];
        vst1q_f32(tf, v);
        th[0] = ort_simd_fp32_to_fp16(tf[0]);
        th[1] = ort_simd_fp32_to_fp16(tf[1]);
        th[2] = ort_simd_fp32_to_fp16(tf[2]);
        th[3] = ort_simd_fp32_to_fp16(tf[3]);
        return vld1_u16(th);
    }
}

static inline void ort_simd_quantize_f32_to_q8_neon(
    const float *src_f32,
    uint8_t     *dst_q8,
    size_t       num_elems,
    float        scale,
    int32_t      zero_point,
    bool         dst_is_uint8)
{
#if defined(__clang__)
#  pragma STDC FP_CONTRACT OFF
#endif
    const int32_t qmin = dst_is_uint8 ? 0 : -128;
    const int32_t qmax = dst_is_uint8 ? 255 : 127;
    const float32x4_t vscale = vdupq_n_f32(scale);
    const float32x4_t vlo_f  = vdupq_n_f32((float)(qmin - zero_point));
    const float32x4_t vhi_f  = vdupq_n_f32((float)(qmax - zero_point));
    const int32x4_t   vzp    = vdupq_n_s32(zero_point);
    size_t i = 0u;

    for (; i + 16u <= num_elems; i += 16u) {
        int32x4_t q0 = ort_neon_quant4_vec(vld1q_f32(src_f32 + i +  0u), vscale, vlo_f, vhi_f, vzp);
        int32x4_t q1 = ort_neon_quant4_vec(vld1q_f32(src_f32 + i +  4u), vscale, vlo_f, vhi_f, vzp);
        int32x4_t q2 = ort_neon_quant4_vec(vld1q_f32(src_f32 + i +  8u), vscale, vlo_f, vhi_f, vzp);
        int32x4_t q3 = ort_neon_quant4_vec(vld1q_f32(src_f32 + i + 12u), vscale, vlo_f, vhi_f, vzp);
        int16x8_t p01 = vcombine_s16(vmovn_s32(q0), vmovn_s32(q1));
        int16x8_t p23 = vcombine_s16(vmovn_s32(q2), vmovn_s32(q3));
        if (dst_is_uint8) {
            uint8x16_t out = vcombine_u8(vqmovun_s16(p01), vqmovun_s16(p23));
            vst1q_u8(dst_q8 + i, out);
        } else {
            int8x16_t out = vcombine_s8(vmovn_s16(p01), vmovn_s16(p23));
            vst1q_s8((int8_t *)(dst_q8 + i), out);
        }
    }
    for (; i < num_elems; ++i) {
        dst_q8[i] = ort_simd_quantize_f32_scalar(src_f32[i], scale, zero_point, dst_is_uint8);
    }
}

static inline float32x4_t ort_neon_load_wf_in4(
    bool            src_is_fp16,
    const uint16_t *src16,
    const float    *src32,
    size_t          c,
    bool            has_in_scale,
    float32x4_t     vin_scale,
    const float    *in_bias_f32,
    size_t          in_bias_len,
    float32x4_t     vbias_scalar)
{
#if defined(__clang__)
#  pragma STDC FP_CONTRACT OFF
#endif
    float32x4_t v = src_is_fp16 ? ort_neon_load_f16_4(src16 + c) : vld1q_f32(src32 + c);
    if (has_in_scale) {
        v = vmulq_f32(v, vin_scale);
    }
    if (in_bias_f32 != NULL) {
        float32x4_t vb = (in_bias_len == 1u) ? vbias_scalar : vld1q_f32(in_bias_f32 + c);
        v = vaddq_f32(v, vb);
    }
    return v;
}

static inline void ort_simd_wf_apply_input_neon(
    bool         src_is_fp16,
    const void  *src_raw,
    float       *dst_f32,
    float       *alpha_f32,
    size_t       rows,
    size_t       cols,
    bool         has_in_scale,
    float        in_scale,
    const float *in_bias_f32,
    size_t       in_bias_len,
    bool         in_norm_absmax,
    float        norm_eps)
{
#if defined(__clang__)
#  pragma STDC FP_CONTRACT OFF
#endif
    const uint16_t   *src16 = (const uint16_t *)src_raw;
    const float      *src32 = (const float *)src_raw;
    const float32x4_t vin_scale    = vdupq_n_f32(in_scale);
    const float32x4_t vbias_scalar = (in_bias_f32 != NULL && in_bias_len == 1u)
                                         ? vdupq_n_f32(in_bias_f32[0])
                                         : vdupq_n_f32(0.0f);
    size_t r;

    for (r = 0u; r < rows; ++r) {
        const uint16_t *s16_row = src16 + r * cols;
        const float    *s32_row = src32 + r * cols;
        float          *dst_row = dst_f32 + r * cols;
        size_t c = 0u;

        if (in_norm_absmax) {
            float32x4_t vmax = vdupq_n_f32(0.0f);
            uint32x4_t  vord = vdupq_n_u32(0xFFFFFFFFu);
            float max_abs = 0.0f;
            bool  has_nan = false;

            for (; c + 4u <= cols; c += 4u) {
                float32x4_t v = ort_neon_load_wf_in4(
                    src_is_fp16, s16_row, s32_row, c,
                    has_in_scale, vin_scale, in_bias_f32, in_bias_len, vbias_scalar);
                float32x4_t a = vabsq_f32(v);
                vst1q_f32(dst_row + c, v);
                vord = vandq_u32(vord, vceqq_f32(a, a));
                vmax = vmaxq_f32(vmax, a);
            }
            if (vminvq_u32(vord) == 0u) {
                has_nan = true;
            } else if (cols >= 4u) {
                max_abs = vmaxvq_f32(vmax);
            }
            for (; c < cols && !has_nan; ++c) {
                float v = src_is_fp16 ? ort_simd_fp16_to_fp32(s16_row[c]) : s32_row[c];
                float a;
                if (has_in_scale) {
                    v = v * in_scale;
                }
                if (in_bias_f32 != NULL) {
                    v = v + in_bias_f32[(in_bias_len == 1u) ? 0u : c];
                }
                dst_row[c] = v;
                a = ort_simd_f32_fabs(v);
                if (a != a) {
                    has_nan = true;
                } else if (c == 0u || a > max_abs) {
                    max_abs = a;
                }
            }
            if (has_nan) {
                const void *srow = src_is_fp16 ? (const void *)s16_row : (const void *)s32_row;
                ort_simd_wf_apply_input_row_scalar(
                    src_is_fp16, srow, dst_row, &alpha_f32[r], cols,
                    has_in_scale, in_scale, in_bias_f32, in_bias_len,
                    true, norm_eps);
                continue;
            }
            {
                const float alpha = max_abs + norm_eps;
                const float32x4_t valpha = vdupq_n_f32(alpha);
                alpha_f32[r] = alpha;
                c = 0u;
                for (; c + 4u <= cols; c += 4u) {
                    vst1q_f32(dst_row + c, vdivq_f32(vld1q_f32(dst_row + c), valpha));
                }
                for (; c < cols; ++c) {
                    dst_row[c] = dst_row[c] / alpha;
                }
            }
        } else {
            for (; c + 4u <= cols; c += 4u) {
                vst1q_f32(dst_row + c, ort_neon_load_wf_in4(
                    src_is_fp16, s16_row, s32_row, c,
                    has_in_scale, vin_scale, in_bias_f32, in_bias_len, vbias_scalar));
            }
            for (; c < cols; ++c) {
                float v = src_is_fp16 ? ort_simd_fp16_to_fp32(s16_row[c]) : s32_row[c];
                if (has_in_scale) {
                    v = v * in_scale;
                }
                if (in_bias_f32 != NULL) {
                    v = v + in_bias_f32[(in_bias_len == 1u) ? 0u : c];
                }
                dst_row[c] = v;
            }
        }
    }
}

static inline void ort_simd_wf_input_to_q8_neon(
    bool         src_is_fp16,
    const void  *src_raw,
    uint8_t     *dst_q8,
    float       *alpha_f32,
    size_t       rows,
    size_t       cols,
    bool         has_in_scale,
    float        in_scale,
    const float *in_bias_f32,
    size_t       in_bias_len,
    bool         in_norm_absmax,
    float        norm_eps,
    float        q_scale,
    int32_t      q_zp,
    bool         dst_is_uint8)
{
#if defined(__clang__)
#  pragma STDC FP_CONTRACT OFF
#endif
    const uint16_t   *src16 = (const uint16_t *)src_raw;
    const float      *src32 = (const float *)src_raw;
    const int32_t     qmin  = dst_is_uint8 ? 0 : -128;
    const int32_t     qmax  = dst_is_uint8 ? 255 : 127;
    const float32x4_t vin_scale    = vdupq_n_f32(in_scale);
    const float32x4_t vbias_scalar = (in_bias_f32 != NULL && in_bias_len == 1u)
                                         ? vdupq_n_f32(in_bias_f32[0])
                                         : vdupq_n_f32(0.0f);
    const float32x4_t vq_scale     = vdupq_n_f32(q_scale);
    const float32x4_t vlo_f        = vdupq_n_f32((float)(qmin - q_zp));
    const float32x4_t vhi_f        = vdupq_n_f32((float)(qmax - q_zp));
    const int32x4_t   vzp          = vdupq_n_s32(q_zp);
    size_t r;

    for (r = 0u; r < rows; ++r) {
        const uint16_t *s16_row = src16 + r * cols;
        const float    *s32_row = src32 + r * cols;
        uint8_t        *dst_row = dst_q8 + r * cols;
        size_t c = 0u;

        if (in_norm_absmax) {
            float32x4_t vmax = vdupq_n_f32(0.0f);
            uint32x4_t  vord = vdupq_n_u32(0xFFFFFFFFu);
            float max_abs = 0.0f;
            bool  has_nan = false;

            for (; c + 4u <= cols; c += 4u) {
                float32x4_t v = ort_neon_load_wf_in4(
                    src_is_fp16, s16_row, s32_row, c,
                    has_in_scale, vin_scale, in_bias_f32, in_bias_len, vbias_scalar);
                float32x4_t a = vabsq_f32(v);
                vord = vandq_u32(vord, vceqq_f32(a, a));
                vmax = vmaxq_f32(vmax, a);
            }
            if (vminvq_u32(vord) == 0u) {
                has_nan = true;
            } else if (cols >= 4u) {
                max_abs = vmaxvq_f32(vmax);
            }
            for (; c < cols && !has_nan; ++c) {
                float v = src_is_fp16 ? ort_simd_fp16_to_fp32(s16_row[c]) : s32_row[c];
                float a;
                if (has_in_scale) {
                    v = v * in_scale;
                }
                if (in_bias_f32 != NULL) {
                    v = v + in_bias_f32[(in_bias_len == 1u) ? 0u : c];
                }
                a = ort_simd_f32_fabs(v);
                if (a != a) {
                    has_nan = true;
                } else if (c == 0u || a > max_abs) {
                    max_abs = a;
                }
            }
            if (has_nan) {
                const void *srow = src_is_fp16 ? (const void *)s16_row : (const void *)s32_row;
                ort_simd_wf_input_to_q8_row_scalar(
                    src_is_fp16, srow, dst_row, &alpha_f32[r], cols,
                    has_in_scale, in_scale, in_bias_f32, in_bias_len,
                    true, norm_eps, q_scale, q_zp, dst_is_uint8);
                continue;
            }
            {
                const float alpha = max_abs + norm_eps;
                const float32x4_t valpha = vdupq_n_f32(alpha);
                alpha_f32[r] = alpha;
                c = 0u;
                for (; c + 16u <= cols; c += 16u) {
                    int32x4_t q0 = ort_neon_quant4_vec(vdivq_f32(ort_neon_load_wf_in4(src_is_fp16, s16_row, s32_row, c +  0u, has_in_scale, vin_scale, in_bias_f32, in_bias_len, vbias_scalar), valpha), vq_scale, vlo_f, vhi_f, vzp);
                    int32x4_t q1 = ort_neon_quant4_vec(vdivq_f32(ort_neon_load_wf_in4(src_is_fp16, s16_row, s32_row, c +  4u, has_in_scale, vin_scale, in_bias_f32, in_bias_len, vbias_scalar), valpha), vq_scale, vlo_f, vhi_f, vzp);
                    int32x4_t q2 = ort_neon_quant4_vec(vdivq_f32(ort_neon_load_wf_in4(src_is_fp16, s16_row, s32_row, c +  8u, has_in_scale, vin_scale, in_bias_f32, in_bias_len, vbias_scalar), valpha), vq_scale, vlo_f, vhi_f, vzp);
                    int32x4_t q3 = ort_neon_quant4_vec(vdivq_f32(ort_neon_load_wf_in4(src_is_fp16, s16_row, s32_row, c + 12u, has_in_scale, vin_scale, in_bias_f32, in_bias_len, vbias_scalar), valpha), vq_scale, vlo_f, vhi_f, vzp);
                    int16x8_t p01 = vcombine_s16(vmovn_s32(q0), vmovn_s32(q1));
                    int16x8_t p23 = vcombine_s16(vmovn_s32(q2), vmovn_s32(q3));
                    if (dst_is_uint8) {
                        vst1q_u8(dst_row + c, vcombine_u8(vqmovun_s16(p01), vqmovun_s16(p23)));
                    } else {
                        vst1q_s8((int8_t *)(dst_row + c), vcombine_s8(vmovn_s16(p01), vmovn_s16(p23)));
                    }
                }
                for (; c < cols; ++c) {
                    float v = src_is_fp16 ? ort_simd_fp16_to_fp32(s16_row[c]) : s32_row[c];
                    if (has_in_scale) {
                        v = v * in_scale;
                    }
                    if (in_bias_f32 != NULL) {
                        v = v + in_bias_f32[(in_bias_len == 1u) ? 0u : c];
                    }
                    dst_row[c] = ort_simd_quantize_f32_scalar(v / alpha, q_scale, q_zp, dst_is_uint8);
                }
            }
        } else {
            for (; c + 16u <= cols; c += 16u) {
                int32x4_t q0 = ort_neon_quant4_vec(ort_neon_load_wf_in4(src_is_fp16, s16_row, s32_row, c +  0u, has_in_scale, vin_scale, in_bias_f32, in_bias_len, vbias_scalar), vq_scale, vlo_f, vhi_f, vzp);
                int32x4_t q1 = ort_neon_quant4_vec(ort_neon_load_wf_in4(src_is_fp16, s16_row, s32_row, c +  4u, has_in_scale, vin_scale, in_bias_f32, in_bias_len, vbias_scalar), vq_scale, vlo_f, vhi_f, vzp);
                int32x4_t q2 = ort_neon_quant4_vec(ort_neon_load_wf_in4(src_is_fp16, s16_row, s32_row, c +  8u, has_in_scale, vin_scale, in_bias_f32, in_bias_len, vbias_scalar), vq_scale, vlo_f, vhi_f, vzp);
                int32x4_t q3 = ort_neon_quant4_vec(ort_neon_load_wf_in4(src_is_fp16, s16_row, s32_row, c + 12u, has_in_scale, vin_scale, in_bias_f32, in_bias_len, vbias_scalar), vq_scale, vlo_f, vhi_f, vzp);
                int16x8_t p01 = vcombine_s16(vmovn_s32(q0), vmovn_s32(q1));
                int16x8_t p23 = vcombine_s16(vmovn_s32(q2), vmovn_s32(q3));
                if (dst_is_uint8) {
                    vst1q_u8(dst_row + c, vcombine_u8(vqmovun_s16(p01), vqmovun_s16(p23)));
                } else {
                    vst1q_s8((int8_t *)(dst_row + c), vcombine_s8(vmovn_s16(p01), vmovn_s16(p23)));
                }
            }
            for (; c < cols; ++c) {
                float v = src_is_fp16 ? ort_simd_fp16_to_fp32(s16_row[c]) : s32_row[c];
                if (has_in_scale) {
                    v = v * in_scale;
                }
                if (in_bias_f32 != NULL) {
                    v = v + in_bias_f32[(in_bias_len == 1u) ? 0u : c];
                }
                dst_row[c] = ort_simd_quantize_f32_scalar(v, q_scale, q_zp, dst_is_uint8);
            }
        }
    }
}

static inline void ort_neon_store_out4(
    float32x4_t     v,
    bool            dst_is_fp16,
    float          *dst32,
    uint16_t       *dst16,
    size_t          c,
    bool            do_denorm,
    float32x4_t     valpha_r,
    bool            do_wf_scale,
    float32x4_t     vwf_scale,
    int32_t         bias_order,
    size_t          bias_len,
    size_t          bias_col_offset,
    const float    *bias_f32,
    const uint16_t *bias_f16,
    float32x4_t     vbias_scalar)
{
#if defined(__clang__)
#  pragma STDC FP_CONTRACT OFF
#endif
    if (do_denorm) {
        v = vmulq_f32(v, valpha_r);
    }
    if (do_wf_scale) {
        v = vmulq_f32(v, vwf_scale);
    }
    if (bias_order == ORT_SIMD_BIAS_BEFORE_F32) {
        float32x4_t vb = (bias_len == 1u) ? vbias_scalar : vld1q_f32(bias_f32 + bias_col_offset + c);
        v = vaddq_f32(v, vb);
    }
    if (!dst_is_fp16) {
        if (bias_order == ORT_SIMD_BIAS_AFTER_NATIVE) {
            float32x4_t vb = (bias_len == 1u)
                                 ? vbias_scalar
                                 : ort_neon_load_f16_4(bias_f16 + bias_col_offset + c);
            v = vaddq_f32(v, vb);
        }
        vst1q_f32(dst32 + c, v);
    } else {
        uint16x4_t vh = ort_neon_f32_to_f16_4(v);
        if (bias_order == ORT_SIMD_BIAS_AFTER_NATIVE) {
            uint16_t th[4];
            float32x4_t vf_h;
            float32x4_t vb;
            vst1_u16(th, vh);
            vf_h = ort_neon_load_f16_4(th);
            vb = (bias_len == 1u) ? vbias_scalar : ort_neon_load_f16_4(bias_f16 + bias_col_offset + c);
            vh = ort_neon_f32_to_f16_4(vaddq_f32(vf_h, vb));
        }
        vst1_u16(dst16 + c, vh);
    }
}

static inline void ort_simd_wf_apply_output_neon(
    bool            dst_is_fp16,
    const float    *src_f32,
    void           *dst_ort,
    const float    *alpha_f32,
    size_t          rows,
    size_t          cols,
    bool            do_denorm,
    bool            do_wf_scale,
    float           wf_out_scale,
    int32_t         bias_order,
    size_t          bias_len,
    const float    *bias_f32,
    const uint16_t *bias_f16)
{
#if defined(__clang__)
#  pragma STDC FP_CONTRACT OFF
#endif
    const float32x4_t vwf_scale = vdupq_n_f32(wf_out_scale);
    float32x4_t vbias_scalar = vdupq_n_f32(0.0f);
    size_t r;

    if (bias_order == ORT_SIMD_BIAS_BEFORE_F32 && bias_len == 1u) {
        vbias_scalar = vdupq_n_f32(bias_f32[0]);
    } else if (bias_order == ORT_SIMD_BIAS_AFTER_NATIVE && bias_len == 1u) {
        vbias_scalar = vdupq_n_f32(ort_simd_fp16_to_fp32(bias_f16[0]));
    }

    for (r = 0u; r < rows; ++r) {
        const float       alpha_r  = do_denorm ? alpha_f32[r] : 1.0f;
        const float32x4_t valpha_r = vdupq_n_f32(alpha_r);
        const float      *row_in   = src_f32 + r * cols;
        float            *dst32    = dst_is_fp16 ? NULL : ((float *)dst_ort + r * cols);
        uint16_t         *dst16    = dst_is_fp16 ? ((uint16_t *)dst_ort + r * cols) : NULL;
        size_t c = 0u;

        for (; c + 4u <= cols; c += 4u) {
            ort_neon_store_out4(
                vld1q_f32(row_in + c), dst_is_fp16, dst32, dst16, c,
                do_denorm, valpha_r, do_wf_scale, vwf_scale,
                bias_order, bias_len, 0u, bias_f32, bias_f16, vbias_scalar);
        }
        for (; c < cols; ++c) {
            float v = row_in[c];
            if (do_denorm) {
                v = v * alpha_r;
            }
            if (do_wf_scale) {
                v = v * wf_out_scale;
            }
            if (bias_order == ORT_SIMD_BIAS_BEFORE_F32) {
                v = v + bias_f32[(bias_len == 1u) ? 0u : c];
            }
            if (!dst_is_fp16) {
                if (bias_order == ORT_SIMD_BIAS_AFTER_NATIVE) {
                    v = v + ort_simd_fp16_to_fp32(bias_f16[(bias_len == 1u) ? 0u : c]);
                }
                dst32[c] = v;
            } else {
                uint16_t h = ort_simd_fp32_to_fp16(v);
                if (bias_order == ORT_SIMD_BIAS_AFTER_NATIVE) {
                    uint16_t bh = bias_f16[(bias_len == 1u) ? 0u : c];
                    h = ort_simd_fp32_to_fp16(ort_simd_fp16_to_fp32(h) + ort_simd_fp16_to_fp32(bh));
                }
                dst16[c] = h;
            }
        }
    }
}

static inline void ort_simd_dequant_scatter_q8_to_fp_neon(
    const uint8_t  *src_q8,
    bool            src_is_uint8,
    float           q_scale,
    int32_t         q_zp,
    void           *dst_base,
    bool            dst_is_fp16,
    size_t          copy_rows,
    size_t          slice_cols,
    size_t          full_row_elems,
    size_t          slice_col_offset,
    const float    *alpha_f32,
    bool            do_denorm,
    bool            do_wf_scale,
    float           wf_out_scale,
    int32_t         bias_order,
    size_t          bias_len,
    size_t          bias_col_offset,
    const float    *bias_f32,
    const uint16_t *bias_f16)
{
#if defined(__clang__)
#  pragma STDC FP_CONTRACT OFF
#endif
    const int32x4_t   vq_zp     = vdupq_n_s32(q_zp);
    const float32x4_t vq_scale  = vdupq_n_f32(q_scale);
    const float32x4_t vwf_scale = vdupq_n_f32(wf_out_scale);
    float32x4_t vbias_scalar    = vdupq_n_f32(0.0f);
    size_t r;

    if (bias_order == ORT_SIMD_BIAS_BEFORE_F32 && bias_len == 1u) {
        vbias_scalar = vdupq_n_f32(bias_f32[0]);
    } else if (bias_order == ORT_SIMD_BIAS_AFTER_NATIVE && bias_len == 1u) {
        vbias_scalar = vdupq_n_f32(ort_simd_fp16_to_fp32(bias_f16[0]));
    }

    for (r = 0u; r < copy_rows; ++r) {
        const uint8_t    *src_row  = src_q8 + r * slice_cols;
        const float       alpha_r  = do_denorm ? alpha_f32[r] : 1.0f;
        const float32x4_t valpha_r = vdupq_n_f32(alpha_r);
        float            *dst32    = dst_is_fp16 ? NULL
                                                 : ((float *)dst_base + r * full_row_elems + slice_col_offset);
        uint16_t         *dst16    = dst_is_fp16 ? ((uint16_t *)dst_base + r * full_row_elems + slice_col_offset)
                                                 : NULL;
        size_t c = 0u;

        for (; c + 8u <= slice_cols; c += 8u) {
            int32x4_t q0, q1;
            if (src_is_uint8) {
                uint16x8_t w16 = vmovl_u8(vld1_u8(src_row + c));
                q0 = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(w16)));
                q1 = vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(w16)));
            } else {
                int16x8_t w16 = vmovl_s8(vld1_s8((const int8_t *)(src_row + c)));
                q0 = vmovl_s16(vget_low_s16(w16));
                q1 = vmovl_s16(vget_high_s16(w16));
            }
            ort_neon_store_out4(
                vmulq_f32(vcvtq_f32_s32(vsubq_s32(q0, vq_zp)), vq_scale),
                dst_is_fp16, dst32, dst16, c,
                do_denorm, valpha_r, do_wf_scale, vwf_scale,
                bias_order, bias_len, bias_col_offset, bias_f32, bias_f16, vbias_scalar);
            ort_neon_store_out4(
                vmulq_f32(vcvtq_f32_s32(vsubq_s32(q1, vq_zp)), vq_scale),
                dst_is_fp16, dst32, dst16, c + 4u,
                do_denorm, valpha_r, do_wf_scale, vwf_scale,
                bias_order, bias_len, bias_col_offset, bias_f32, bias_f16, vbias_scalar);
        }
        for (; c < slice_cols; ++c) {
            int32_t q = src_is_uint8 ? (int32_t)src_row[c] : (int32_t)(int8_t)src_row[c];
            float v = (float)(q - q_zp) * q_scale;
            if (do_denorm) {
                v = v * alpha_r;
            }
            if (do_wf_scale) {
                v = v * wf_out_scale;
            }
            if (bias_order == ORT_SIMD_BIAS_BEFORE_F32) {
                v = v + bias_f32[(bias_len == 1u) ? 0u : (bias_col_offset + c)];
            }
            if (!dst_is_fp16) {
                if (bias_order == ORT_SIMD_BIAS_AFTER_NATIVE) {
                    v = v + ort_simd_fp16_to_fp32(bias_f16[(bias_len == 1u) ? 0u : (bias_col_offset + c)]);
                }
                dst32[c] = v;
            } else {
                uint16_t h = ort_simd_fp32_to_fp16(v);
                if (bias_order == ORT_SIMD_BIAS_AFTER_NATIVE) {
                    uint16_t bh = bias_f16[(bias_len == 1u) ? 0u : (bias_col_offset + c)];
                    h = ort_simd_fp32_to_fp16(ort_simd_fp16_to_fp32(h) + ort_simd_fp16_to_fp32(bh));
                }
                dst16[c] = h;
            }
        }
    }
}

/* ============================================================================================== */
/* Backend 3: RISC-V RV32 / RV64 RVV 1.0 VLA (+ Zvfh FP16 when __riscv_zvfh defined)              */
/* ============================================================================================== */

#elif defined(ORT_SIMD_HAVE_RISCV_RVV)

static inline void ort_rvv_quant_store(
    vfloat32m4_t vx,
    uint8_t     *dst,
    float        scale,
    float        lo_f,
    float        hi_f,
    int32_t      zero_point,
    bool         dst_is_uint8,
    size_t       vl)
{
#if defined(__clang__)
#  pragma STDC FP_CONTRACT OFF
#endif
    vfloat32m4_t qf     = __riscv_vfdiv_vf_f32m4(vx, scale, vl);
    vbool8_t     is_nan = __riscv_vmfne_vv_f32m4_b8(qf, qf, vl);
    vint32m4_t   qi;
    vint16m2_t   q16;

    qf  = __riscv_vfmerge_vfm_f32m4(qf, 0.0f, is_nan, vl);
    qf  = __riscv_vfmax_vf_f32m4(qf, lo_f, vl);
    qf  = __riscv_vfmin_vf_f32m4(qf, hi_f, vl);
    qi  = __riscv_vfcvt_x_f_v_i32m4_rm(qf, __RISCV_FRM_RNE, vl);
    qi  = __riscv_vadd_vx_i32m4(qi, zero_point, vl);
    q16 = __riscv_vncvt_x_x_w_i16m2(qi, vl);
    if (dst_is_uint8) {
        vuint8m1_t q8 = __riscv_vncvt_x_x_w_u8m1(__riscv_vreinterpret_v_i16m2_u16m2(q16), vl);
        __riscv_vse8_v_u8m1(dst, q8, vl);
    } else {
        vint8m1_t q8 = __riscv_vncvt_x_x_w_i8m1(q16, vl);
        __riscv_vse8_v_i8m1((int8_t *)dst, q8, vl);
    }
}

static inline void ort_simd_quantize_f32_to_q8_rvv(
    const float *src_f32,
    uint8_t     *dst_q8,
    size_t       num_elems,
    float        scale,
    int32_t      zero_point,
    bool         dst_is_uint8)
{
#if defined(__clang__)
#  pragma STDC FP_CONTRACT OFF
#endif
    const int32_t qmin = dst_is_uint8 ? 0 : -128;
    const int32_t qmax = dst_is_uint8 ? 255 : 127;
    const float   lo_f = (float)(qmin - zero_point);
    const float   hi_f = (float)(qmax - zero_point);
    size_t i = 0u;

    while (i < num_elems) {
        size_t vl = __riscv_vsetvl_e32m4(num_elems - i);
        vfloat32m4_t vx = __riscv_vle32_v_f32m4(src_f32 + i, vl);
        ort_rvv_quant_store(vx, dst_q8 + i, scale, lo_f, hi_f, zero_point, dst_is_uint8, vl);
        i += vl;
    }
}

#if defined(__riscv_zvfh)
static inline vfloat32m4_t ort_rvv_load_f16_as_f32(
    const uint16_t *src16,
    size_t          vl,
    bool           *saw_nan_out)
{
    vfloat16m2_t vh  = __riscv_vle16_v_f16m2((const _Float16 *)src16, vl);
    vbool8_t     nan = __riscv_vmfne_vv_f16m2_b8(vh, vh, vl);
    if (__riscv_vcpop_m_b8(nan, vl) != 0u) {
        *saw_nan_out = true;
    }
    return __riscv_vfwcvt_f_f_v_f32m4(vh, vl);
}
#endif

static inline void ort_simd_wf_apply_input_rvv(
    bool         src_is_fp16,
    const void  *src_raw,
    float       *dst_f32,
    float       *alpha_f32,
    size_t       rows,
    size_t       cols,
    bool         has_in_scale,
    float        in_scale,
    const float *in_bias_f32,
    size_t       in_bias_len,
    bool         in_norm_absmax,
    float        norm_eps)
{
#if defined(__clang__)
#  pragma STDC FP_CONTRACT OFF
#endif
    const uint16_t *src16 = (const uint16_t *)src_raw;
    const float    *src32 = (const float *)src_raw;
    size_t r;

#if !defined(__riscv_zvfh)
    if (src_is_fp16) {
        for (r = 0u; r < rows; ++r) {
            ort_simd_wf_apply_input_row_scalar(
                true, src16 + r * cols, dst_f32 + r * cols,
                in_norm_absmax ? &alpha_f32[r] : NULL, cols,
                has_in_scale, in_scale, in_bias_f32, in_bias_len,
                in_norm_absmax, norm_eps);
        }
        return;
    }
#endif

    for (r = 0u; r < rows; ++r) {
        const uint16_t *s16_row = src16 + r * cols;
        const float    *s32_row = src32 + r * cols;
        float          *dst_row = dst_f32 + r * cols;
        size_t c = 0u;
        float max_abs = 0.0f;
        bool has_nan = false;

        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m4(cols - c);
            vfloat32m4_t v;
#if defined(__riscv_zvfh)
            if (src_is_fp16) {
                v = ort_rvv_load_f16_as_f32(s16_row + c, vl, &has_nan);
            } else
#endif
            {
                v = __riscv_vle32_v_f32m4(s32_row + c, vl);
            }
            if (has_in_scale) {
                v = __riscv_vfmul_vf_f32m4(v, in_scale, vl);
            }
            if (in_bias_f32 != NULL) {
                if (in_bias_len == 1u) {
                    v = __riscv_vfadd_vf_f32m4(v, in_bias_f32[0], vl);
                } else {
                    v = __riscv_vfadd_vv_f32m4(v, __riscv_vle32_v_f32m4(in_bias_f32 + c, vl), vl);
                }
            }
            __riscv_vse32_v_f32m4(dst_row + c, v, vl);
            if (in_norm_absmax) {
                vfloat32m4_t va = __riscv_vfabs_v_f32m4(v, vl);
                if (__riscv_vcpop_m_b8(__riscv_vmfne_vv_f32m4_b8(va, va, vl), vl) != 0u) {
                    has_nan = true;
                } else {
                    vfloat32m1_t vm = __riscv_vfmv_s_f_f32m1(max_abs, 1u);
                    vm = __riscv_vfredmax_vs_f32m4_f32m1(va, vm, vl);
                    max_abs = __riscv_vfmv_f_s_f32m1_f32(vm);
                }
            }
            c += vl;
        }
        if (has_nan) {
            const void *srow = src_is_fp16 ? (const void *)s16_row : (const void *)s32_row;
            ort_simd_wf_apply_input_row_scalar(
                src_is_fp16, srow, dst_row,
                in_norm_absmax ? &alpha_f32[r] : NULL, cols,
                has_in_scale, in_scale, in_bias_f32, in_bias_len,
                in_norm_absmax, norm_eps);
            continue;
        }
        if (in_norm_absmax) {
            const float alpha = max_abs + norm_eps;
            alpha_f32[r] = alpha;
            c = 0u;
            while (c < cols) {
                size_t vl = __riscv_vsetvl_e32m4(cols - c);
                vfloat32m4_t v = __riscv_vle32_v_f32m4(dst_row + c, vl);
                __riscv_vse32_v_f32m4(dst_row + c, __riscv_vfdiv_vf_f32m4(v, alpha, vl), vl);
                c += vl;
            }
        }
    }
}

static inline void ort_simd_wf_input_to_q8_rvv(
    bool         src_is_fp16,
    const void  *src_raw,
    uint8_t     *dst_q8,
    float       *alpha_f32,
    size_t       rows,
    size_t       cols,
    bool         has_in_scale,
    float        in_scale,
    const float *in_bias_f32,
    size_t       in_bias_len,
    bool         in_norm_absmax,
    float        norm_eps,
    float        q_scale,
    int32_t      q_zp,
    bool         dst_is_uint8)
{
#if defined(__clang__)
#  pragma STDC FP_CONTRACT OFF
#endif
    const uint16_t *src16 = (const uint16_t *)src_raw;
    const float    *src32 = (const float *)src_raw;
    const int32_t   qmin  = dst_is_uint8 ? 0 : -128;
    const int32_t   qmax  = dst_is_uint8 ? 255 : 127;
    const float     lo_f  = (float)(qmin - q_zp);
    const float     hi_f  = (float)(qmax - q_zp);
    size_t r;

#if !defined(__riscv_zvfh)
    if (src_is_fp16) {
        for (r = 0u; r < rows; ++r) {
            ort_simd_wf_input_to_q8_row_scalar(
                true, src16 + r * cols, dst_q8 + r * cols,
                in_norm_absmax ? &alpha_f32[r] : NULL, cols,
                has_in_scale, in_scale, in_bias_f32, in_bias_len,
                in_norm_absmax, norm_eps, q_scale, q_zp, dst_is_uint8);
        }
        return;
    }
#endif

    for (r = 0u; r < rows; ++r) {
        const uint16_t *s16_row = src16 + r * cols;
        const float    *s32_row = src32 + r * cols;
        uint8_t        *dst_row = dst_q8 + r * cols;
        size_t c;
        float alpha = 1.0f;

        if (in_norm_absmax) {
            float max_abs = 0.0f;
            bool has_nan = false;
            c = 0u;
            while (c < cols) {
                size_t vl = __riscv_vsetvl_e32m4(cols - c);
                vfloat32m4_t v, va;
#if defined(__riscv_zvfh)
                if (src_is_fp16) {
                    v = ort_rvv_load_f16_as_f32(s16_row + c, vl, &has_nan);
                } else
#endif
                {
                    v = __riscv_vle32_v_f32m4(s32_row + c, vl);
                }
                if (has_in_scale) {
                    v = __riscv_vfmul_vf_f32m4(v, in_scale, vl);
                }
                if (in_bias_f32 != NULL) {
                    if (in_bias_len == 1u) {
                        v = __riscv_vfadd_vf_f32m4(v, in_bias_f32[0], vl);
                    } else {
                        v = __riscv_vfadd_vv_f32m4(v, __riscv_vle32_v_f32m4(in_bias_f32 + c, vl), vl);
                    }
                }
                va = __riscv_vfabs_v_f32m4(v, vl);
                if (__riscv_vcpop_m_b8(__riscv_vmfne_vv_f32m4_b8(va, va, vl), vl) != 0u) {
                    has_nan = true;
                    break;
                }
                {
                    vfloat32m1_t vm = __riscv_vfmv_s_f_f32m1(max_abs, 1u);
                    vm = __riscv_vfredmax_vs_f32m4_f32m1(va, vm, vl);
                    max_abs = __riscv_vfmv_f_s_f32m1_f32(vm);
                }
                c += vl;
            }
            if (has_nan) {
                const void *srow = src_is_fp16 ? (const void *)s16_row : (const void *)s32_row;
                ort_simd_wf_input_to_q8_row_scalar(
                    src_is_fp16, srow, dst_row, &alpha_f32[r], cols,
                    has_in_scale, in_scale, in_bias_f32, in_bias_len,
                    true, norm_eps, q_scale, q_zp, dst_is_uint8);
                continue;
            }
            alpha = max_abs + norm_eps;
            alpha_f32[r] = alpha;
        }

        c = 0u;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m4(cols - c);
            bool dummy_nan = false;
            vfloat32m4_t v;
#if defined(__riscv_zvfh)
            if (src_is_fp16) {
                v = ort_rvv_load_f16_as_f32(s16_row + c, vl, &dummy_nan);
            } else
#endif
            {
                (void)dummy_nan;
                v = __riscv_vle32_v_f32m4(s32_row + c, vl);
            }
            if (has_in_scale) {
                v = __riscv_vfmul_vf_f32m4(v, in_scale, vl);
            }
            if (in_bias_f32 != NULL) {
                if (in_bias_len == 1u) {
                    v = __riscv_vfadd_vf_f32m4(v, in_bias_f32[0], vl);
                } else {
                    v = __riscv_vfadd_vv_f32m4(v, __riscv_vle32_v_f32m4(in_bias_f32 + c, vl), vl);
                }
            }
            if (in_norm_absmax) {
                v = __riscv_vfdiv_vf_f32m4(v, alpha, vl);
            }
            ort_rvv_quant_store(v, dst_row + c, q_scale, lo_f, hi_f, q_zp, dst_is_uint8, vl);
            c += vl;
        }
    }
}

static inline void ort_rvv_store_out(
    vfloat32m4_t    v,
    bool            dst_is_fp16,
    float          *dst32,
    uint16_t       *dst16,
    size_t          c,
    size_t          vl,
    bool            do_denorm,
    float           alpha_r,
    bool            do_wf_scale,
    float           wf_out_scale,
    int32_t         bias_order,
    size_t          bias_len,
    size_t          bias_col_offset,
    const float    *bias_f32,
    const uint16_t *bias_f16)
{
#if defined(__clang__)
#  pragma STDC FP_CONTRACT OFF
#endif
    if (do_denorm) {
        v = __riscv_vfmul_vf_f32m4(v, alpha_r, vl);
    }
    if (do_wf_scale) {
        v = __riscv_vfmul_vf_f32m4(v, wf_out_scale, vl);
    }
    if (bias_order == ORT_SIMD_BIAS_BEFORE_F32) {
        if (bias_len == 1u) {
            v = __riscv_vfadd_vf_f32m4(v, bias_f32[0], vl);
        } else {
            v = __riscv_vfadd_vv_f32m4(v, __riscv_vle32_v_f32m4(bias_f32 + bias_col_offset + c, vl), vl);
        }
    }
    if (!dst_is_fp16) {
        if (bias_order == ORT_SIMD_BIAS_AFTER_NATIVE) {
            if (bias_len == 1u) {
                v = __riscv_vfadd_vf_f32m4(v, ort_simd_fp16_to_fp32(bias_f16[0]), vl);
            } else {
#if defined(__riscv_zvfh)
                bool bnan = false;
                vfloat32m4_t vb = ort_rvv_load_f16_as_f32(bias_f16 + bias_col_offset + c, vl, &bnan);
                (void)bnan;
                v = __riscv_vfadd_vv_f32m4(v, vb, vl);
#else
                size_t k;
                __riscv_vse32_v_f32m4(dst32 + c, v, vl);
                for (k = 0u; k < vl; ++k) {
                    dst32[c + k] = dst32[c + k] + ort_simd_fp16_to_fp32(bias_f16[bias_col_offset + c + k]);
                }
                return;
#endif
            }
        }
        __riscv_vse32_v_f32m4(dst32 + c, v, vl);
    } else {
#if defined(__riscv_zvfh)
        if (__riscv_vcpop_m_b8(__riscv_vmfne_vv_f32m4_b8(v, v, vl), vl) == 0u) {
            vfloat16m2_t vh = __riscv_vfncvt_f_f_w_f16m2_rm(v, __RISCV_FRM_RNE, vl);
            if (bias_order == ORT_SIMD_BIAS_AFTER_NATIVE) {
                vfloat32m4_t vf_h = __riscv_vfwcvt_f_f_v_f32m4(vh, vl);
                if (bias_len == 1u) {
                    vf_h = __riscv_vfadd_vf_f32m4(vf_h, ort_simd_fp16_to_fp32(bias_f16[0]), vl);
                } else {
                    bool bnan = false;
                    vfloat32m4_t vb = ort_rvv_load_f16_as_f32(bias_f16 + bias_col_offset + c, vl, &bnan);
                    (void)bnan;
                    vf_h = __riscv_vfadd_vv_f32m4(vf_h, vb, vl);
                }
                vh = __riscv_vfncvt_f_f_w_f16m2_rm(vf_h, __RISCV_FRM_RNE, vl);
            }
            __riscv_vse16_v_f16m2((_Float16 *)(dst16 + c), vh, vl);
            return;
        }
#endif
        {
            /* Scalar fallback for NaN quiet-payload preservation or non-Zvfh RVV. */
            float tmp_buf[64];
            size_t off = 0u;
            while (off < vl) {
                size_t chunk = (vl - off > 64u) ? 64u : (vl - off);
                size_t k;
                vfloat32m4_t vs = (off == 0u) ? v : __riscv_vslidedown_vx_f32m4(v, off, chunk);
                __riscv_vse32_v_f32m4(tmp_buf, vs, chunk);
                for (k = 0u; k < chunk; ++k) {
                    uint16_t h = ort_simd_fp32_to_fp16(tmp_buf[k]);
                    if (bias_order == ORT_SIMD_BIAS_AFTER_NATIVE) {
                        uint16_t bh = bias_f16[(bias_len == 1u) ? 0u : (bias_col_offset + c + off + k)];
                        h = ort_simd_fp32_to_fp16(ort_simd_fp16_to_fp32(h) + ort_simd_fp16_to_fp32(bh));
                    }
                    dst16[c + off + k] = h;
                }
                off += chunk;
            }
        }
    }
}

static inline void ort_simd_wf_apply_output_rvv(
    bool            dst_is_fp16,
    const float    *src_f32,
    void           *dst_ort,
    const float    *alpha_f32,
    size_t          rows,
    size_t          cols,
    bool            do_denorm,
    bool            do_wf_scale,
    float           wf_out_scale,
    int32_t         bias_order,
    size_t          bias_len,
    const float    *bias_f32,
    const uint16_t *bias_f16)
{
    size_t r;

    for (r = 0u; r < rows; ++r) {
        const float  alpha_r = do_denorm ? alpha_f32[r] : 1.0f;
        const float *row_in  = src_f32 + r * cols;
        float       *dst32   = dst_is_fp16 ? NULL : ((float *)dst_ort + r * cols);
        uint16_t    *dst16   = dst_is_fp16 ? ((uint16_t *)dst_ort + r * cols) : NULL;
        size_t c = 0u;

        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m4(cols - c);
            vfloat32m4_t v = __riscv_vle32_v_f32m4(row_in + c, vl);
            ort_rvv_store_out(
                v, dst_is_fp16, dst32, dst16, c, vl,
                do_denorm, alpha_r, do_wf_scale, wf_out_scale,
                bias_order, bias_len, 0u, bias_f32, bias_f16);
            c += vl;
        }
    }
}

static inline void ort_simd_dequant_scatter_q8_to_fp_rvv(
    const uint8_t  *src_q8,
    bool            src_is_uint8,
    float           q_scale,
    int32_t         q_zp,
    void           *dst_base,
    bool            dst_is_fp16,
    size_t          copy_rows,
    size_t          slice_cols,
    size_t          full_row_elems,
    size_t          slice_col_offset,
    const float    *alpha_f32,
    bool            do_denorm,
    bool            do_wf_scale,
    float           wf_out_scale,
    int32_t         bias_order,
    size_t          bias_len,
    size_t          bias_col_offset,
    const float    *bias_f32,
    const uint16_t *bias_f16)
{
    size_t r;

    for (r = 0u; r < copy_rows; ++r) {
        const uint8_t *src_row = src_q8 + r * slice_cols;
        const float    alpha_r = do_denorm ? alpha_f32[r] : 1.0f;
        float         *dst32   = dst_is_fp16 ? NULL
                                             : ((float *)dst_base + r * full_row_elems + slice_col_offset);
        uint16_t      *dst16   = dst_is_fp16 ? ((uint16_t *)dst_base + r * full_row_elems + slice_col_offset)
                                             : NULL;
        size_t c = 0u;

        while (c < slice_cols) {
            size_t vl = __riscv_vsetvl_e32m4(slice_cols - c);
            vint32m4_t qi;
            vfloat32m4_t v;
            if (src_is_uint8) {
                vuint8m1_t q8 = __riscv_vle8_v_u8m1(src_row + c, vl);
                qi = __riscv_vreinterpret_v_u32m4_i32m4(__riscv_vzext_vf4_u32m4(q8, vl));
            } else {
                vint8m1_t q8 = __riscv_vle8_v_i8m1((const int8_t *)(src_row + c), vl);
                qi = __riscv_vsext_vf4_i32m4(q8, vl);
            }
            v = __riscv_vfmul_vf_f32m4(
                __riscv_vfcvt_f_x_v_f32m4(__riscv_vsub_vx_i32m4(qi, q_zp, vl), vl),
                q_scale, vl);
            ort_rvv_store_out(
                v, dst_is_fp16, dst32, dst16, c, vl,
                do_denorm, alpha_r, do_wf_scale, wf_out_scale,
                bias_order, bias_len, bias_col_offset, bias_f32, bias_f16);
            c += vl;
        }
    }
}

#endif /* arch backend selector */

/* ============================================================================================== */
/* Public Dispatched Entry Points                                                                 */
/* ============================================================================================== */

static inline void ort_simd_quantize_f32_to_q8(
    const void *src_f32_bytes,
    uint8_t    *dst_q8,
    size_t      num_elems,
    float       scale,
    int32_t     zero_point,
    bool        dst_is_uint8)
{
    if (num_elems == 0u) {
        return;
    }
    if (!ort_simd_disabled_by_env() &&
        ort_simd_zp_safe(zero_point) &&
        (((uintptr_t)src_f32_bytes & 3u) == 0u)) {
#if defined(ORT_SIMD_HAVE_X86_AVX2)
        if (ort_simd_cpu_has_avx2_f16c()) {
            ort_simd_quantize_f32_to_q8_avx2(
                (const float *)src_f32_bytes, dst_q8, num_elems, scale, zero_point, dst_is_uint8);
            return;
        }
#elif defined(ORT_SIMD_HAVE_AARCH64_NEON)
        ort_simd_quantize_f32_to_q8_neon(
            (const float *)src_f32_bytes, dst_q8, num_elems, scale, zero_point, dst_is_uint8);
        return;
#elif defined(ORT_SIMD_HAVE_RISCV_RVV)
        ort_simd_quantize_f32_to_q8_rvv(
            (const float *)src_f32_bytes, dst_q8, num_elems, scale, zero_point, dst_is_uint8);
        return;
#endif
    }
    ort_simd_quantize_f32_to_q8_scalar(
        (const uint8_t *)src_f32_bytes, dst_q8, num_elems, scale, zero_point, dst_is_uint8);
}

static inline void ort_simd_wf_apply_input(
    bool         src_is_fp16,
    const void  *src_raw,
    float       *dst_f32,
    float       *alpha_f32,
    size_t       rows,
    size_t       cols,
    bool         has_in_scale,
    float        in_scale,
    const float *in_bias_f32,
    size_t       in_bias_len,
    bool         in_norm_absmax,
    float        norm_eps)
{
    const size_t src_align_mask = src_is_fp16 ? 1u : 3u;
    size_t r;

    if (rows == 0u || cols == 0u) {
        return;
    }
    if (!ort_simd_disabled_by_env() &&
        (((uintptr_t)src_raw & src_align_mask) == 0u)) {
#if defined(ORT_SIMD_HAVE_X86_AVX2)
        if (ort_simd_cpu_has_avx2_f16c()) {
            ort_simd_wf_apply_input_avx2(
                src_is_fp16, src_raw, dst_f32, alpha_f32, rows, cols,
                has_in_scale, in_scale, in_bias_f32, in_bias_len,
                in_norm_absmax, norm_eps);
            return;
        }
#elif defined(ORT_SIMD_HAVE_AARCH64_NEON)
        ort_simd_wf_apply_input_neon(
            src_is_fp16, src_raw, dst_f32, alpha_f32, rows, cols,
            has_in_scale, in_scale, in_bias_f32, in_bias_len,
            in_norm_absmax, norm_eps);
        return;
#elif defined(ORT_SIMD_HAVE_RISCV_RVV)
        ort_simd_wf_apply_input_rvv(
            src_is_fp16, src_raw, dst_f32, alpha_f32, rows, cols,
            has_in_scale, in_scale, in_bias_f32, in_bias_len,
            in_norm_absmax, norm_eps);
        return;
#endif
    }
    for (r = 0u; r < rows; ++r) {
        const size_t row_bytes = cols * (src_is_fp16 ? 2u : 4u);
        ort_simd_wf_apply_input_row_scalar(
            src_is_fp16, (const uint8_t *)src_raw + r * row_bytes,
            dst_f32 + r * cols, in_norm_absmax ? &alpha_f32[r] : NULL, cols,
            has_in_scale, in_scale, in_bias_f32, in_bias_len,
            in_norm_absmax, norm_eps);
    }
}

static inline void ort_simd_wf_input_to_q8(
    bool         src_is_fp16,
    const void  *src_raw,
    uint8_t     *dst_q8,
    float       *alpha_f32,
    size_t       rows,
    size_t       cols,
    bool         has_in_scale,
    float        in_scale,
    const float *in_bias_f32,
    size_t       in_bias_len,
    bool         in_norm_absmax,
    float        norm_eps,
    float        q_scale,
    int32_t      q_zp,
    bool         dst_is_uint8)
{
    const size_t src_align_mask = src_is_fp16 ? 1u : 3u;
    size_t r;

    if (rows == 0u || cols == 0u) {
        return;
    }
    if (!ort_simd_disabled_by_env() &&
        ort_simd_zp_safe(q_zp) &&
        (((uintptr_t)src_raw & src_align_mask) == 0u)) {
#if defined(ORT_SIMD_HAVE_X86_AVX2)
        if (ort_simd_cpu_has_avx2_f16c()) {
            ort_simd_wf_input_to_q8_avx2(
                src_is_fp16, src_raw, dst_q8, alpha_f32, rows, cols,
                has_in_scale, in_scale, in_bias_f32, in_bias_len,
                in_norm_absmax, norm_eps, q_scale, q_zp, dst_is_uint8);
            return;
        }
#elif defined(ORT_SIMD_HAVE_AARCH64_NEON)
        ort_simd_wf_input_to_q8_neon(
            src_is_fp16, src_raw, dst_q8, alpha_f32, rows, cols,
            has_in_scale, in_scale, in_bias_f32, in_bias_len,
            in_norm_absmax, norm_eps, q_scale, q_zp, dst_is_uint8);
        return;
#elif defined(ORT_SIMD_HAVE_RISCV_RVV)
        ort_simd_wf_input_to_q8_rvv(
            src_is_fp16, src_raw, dst_q8, alpha_f32, rows, cols,
            has_in_scale, in_scale, in_bias_f32, in_bias_len,
            in_norm_absmax, norm_eps, q_scale, q_zp, dst_is_uint8);
        return;
#endif
    }
    for (r = 0u; r < rows; ++r) {
        const size_t row_bytes = cols * (src_is_fp16 ? 2u : 4u);
        ort_simd_wf_input_to_q8_row_scalar(
            src_is_fp16, (const uint8_t *)src_raw + r * row_bytes,
            dst_q8 + r * cols, in_norm_absmax ? &alpha_f32[r] : NULL, cols,
            has_in_scale, in_scale, in_bias_f32, in_bias_len,
            in_norm_absmax, norm_eps, q_scale, q_zp, dst_is_uint8);
    }
}

static inline void ort_simd_wf_apply_output(
    bool            dst_is_fp16,
    const float    *src_f32,
    void           *dst_ort,
    const float    *alpha_f32,
    size_t          rows,
    size_t          cols,
    bool            do_denorm,
    bool            do_wf_scale,
    float           wf_out_scale,
    int32_t         bias_order,
    size_t          bias_len,
    const float    *bias_f32,
    const uint16_t *bias_f16)
{
    const size_t dst_align_mask = dst_is_fp16 ? 1u : 3u;

    if (rows == 0u || cols == 0u) {
        return;
    }
    if (!dst_is_fp16 && !do_denorm && !do_wf_scale && bias_order == ORT_SIMD_BIAS_NONE) {
        if ((const void *)src_f32 != dst_ort) {
            ort_simd_memcpy(dst_ort, src_f32, rows * cols * sizeof(float));
        }
        return;
    }
    if (!ort_simd_disabled_by_env() &&
        (((uintptr_t)dst_ort & dst_align_mask) == 0u)) {
#if defined(ORT_SIMD_HAVE_X86_AVX2)
        if (ort_simd_cpu_has_avx2_f16c()) {
            ort_simd_wf_apply_output_avx2(
                dst_is_fp16, src_f32, dst_ort, alpha_f32, rows, cols,
                do_denorm, do_wf_scale, wf_out_scale,
                bias_order, bias_len, bias_f32, bias_f16);
            return;
        }
#elif defined(ORT_SIMD_HAVE_AARCH64_NEON)
        ort_simd_wf_apply_output_neon(
            dst_is_fp16, src_f32, dst_ort, alpha_f32, rows, cols,
            do_denorm, do_wf_scale, wf_out_scale,
            bias_order, bias_len, bias_f32, bias_f16);
        return;
#elif defined(ORT_SIMD_HAVE_RISCV_RVV)
        ort_simd_wf_apply_output_rvv(
            dst_is_fp16, src_f32, dst_ort, alpha_f32, rows, cols,
            do_denorm, do_wf_scale, wf_out_scale,
            bias_order, bias_len, bias_f32, bias_f16);
        return;
#endif
    }
    ort_simd_wf_apply_output_scalar(
        dst_is_fp16, src_f32, dst_ort, alpha_f32, rows, cols,
        do_denorm, do_wf_scale, wf_out_scale,
        bias_order, bias_len, bias_f32, bias_f16);
}

static inline void ort_simd_dequant_scatter_q8_to_fp(
    const uint8_t  *src_q8,
    bool            src_is_uint8,
    float           q_scale,
    int32_t         q_zp,
    void           *dst_base,
    bool            dst_is_fp16,
    size_t          copy_rows,
    size_t          slice_cols,
    size_t          full_row_elems,
    size_t          slice_col_offset,
    const float    *alpha_f32,
    bool            do_denorm,
    bool            do_wf_scale,
    float           wf_out_scale,
    int32_t         bias_order,
    size_t          bias_len,
    size_t          bias_col_offset,
    const float    *bias_f32,
    const uint16_t *bias_f16)
{
    const size_t dst_align_mask = dst_is_fp16 ? 1u : 3u;

    if (copy_rows == 0u || slice_cols == 0u) {
        return;
    }
    if (!ort_simd_disabled_by_env() &&
        ort_simd_zp_safe(q_zp) &&
        (((uintptr_t)dst_base & dst_align_mask) == 0u)) {
#if defined(ORT_SIMD_HAVE_X86_AVX2)
        if (ort_simd_cpu_has_avx2_f16c()) {
            ort_simd_dequant_scatter_q8_to_fp_avx2(
                src_q8, src_is_uint8, q_scale, q_zp, dst_base, dst_is_fp16,
                copy_rows, slice_cols, full_row_elems, slice_col_offset,
                alpha_f32, do_denorm, do_wf_scale, wf_out_scale,
                bias_order, bias_len, bias_col_offset, bias_f32, bias_f16);
            return;
        }
#elif defined(ORT_SIMD_HAVE_AARCH64_NEON)
        ort_simd_dequant_scatter_q8_to_fp_neon(
            src_q8, src_is_uint8, q_scale, q_zp, dst_base, dst_is_fp16,
            copy_rows, slice_cols, full_row_elems, slice_col_offset,
            alpha_f32, do_denorm, do_wf_scale, wf_out_scale,
            bias_order, bias_len, bias_col_offset, bias_f32, bias_f16);
        return;
#elif defined(ORT_SIMD_HAVE_RISCV_RVV)
        ort_simd_dequant_scatter_q8_to_fp_rvv(
            src_q8, src_is_uint8, q_scale, q_zp, dst_base, dst_is_fp16,
            copy_rows, slice_cols, full_row_elems, slice_col_offset,
            alpha_f32, do_denorm, do_wf_scale, wf_out_scale,
            bias_order, bias_len, bias_col_offset, bias_f32, bias_f16);
        return;
#endif
    }
    ort_simd_dequant_scatter_q8_to_fp_scalar(
        src_q8, src_is_uint8, q_scale, q_zp, dst_base, dst_is_fp16,
        copy_rows, slice_cols, full_row_elems, slice_col_offset,
        alpha_f32, do_denorm, do_wf_scale, wf_out_scale,
        bias_order, bias_len, bias_col_offset, bias_f32, bias_f16);
}

#if defined(__GNUC__) && !defined(__clang__)
#  pragma GCC pop_options
#endif

#endif /* LITENPU_ORT_SIMD_H */
