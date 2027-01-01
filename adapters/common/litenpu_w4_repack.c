/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Pure C99 GGUF-to-LiteNPU tile weight repacking library (Stage 4 / WP4B).
 * Zero global mutable state; includes ONLY public `litenpu.h` (via
 * `litenpu_w4_repack.h`), standard C99 headers, and arch-guarded SIMD headers.
 */

#include "litenpu_w4_repack.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#if defined(__SSE2__) || defined(__AVX2__) || defined(__F16C__)
#include <immintrin.h>
#endif

/* Internal Constants & Pure Bit-Level Helpers -------------------------------------------------- */

#define REPACK_INT32_MAX_U64     2147483647ULL
#define REPACK_MAX_ACT_ABS_U64   128ULL
#define REPACK_STACK_MAX_GROUPS  1024u

static inline uint32_t repack_align_up_u32(uint32_t val, uint32_t align)
{
    return ((val + align - 1u) / align) * align;
}

static inline uint16_t repack_load_le16(const uint8_t *p)
{
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static inline uint32_t repack_load_le32(const uint8_t *p)
{
    uint32_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline void repack_store_le16(uint8_t *p, uint16_t v)
{
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
}

static inline float repack_bits_to_f32(uint32_t u)
{
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

/* Exact IEEE-754 binary16 -> binary32 (pure, zero mutable state). */
static inline float repack_fp16_to_f32(uint16_t h)
{
#if defined(__F16C__)
    return _cvtsh_ss(h);
#else
    uint32_t s32  = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (uint32_t)(h >> 10) & 0x1Fu;
    uint32_t mant = (uint32_t)(h & 0x03FFu);

    if (exp == 0u) {
        uint32_t e;
        if (mant == 0u) {
            return repack_bits_to_f32(s32);
        }
        e = 127u - 14u;
        while ((mant & 0x0400u) == 0u) {
            mant <<= 1;
            e -= 1u;
        }
        mant &= 0x03FFu;
        return repack_bits_to_f32(s32 | (e << 23) | (mant << 13));
    }
    if (exp == 31u) {
        if (mant == 0u) {
            return repack_bits_to_f32(s32 | 0x7F800000u);
        }
        return repack_bits_to_f32(s32 | 0x7FC00000u | (mant << 13));
    }
    return repack_bits_to_f32(s32 | ((exp + 112u) << 23) | (mant << 13));
#endif
}

static inline int32_t repack_round_finite_f32_to_i32(float v)
{
#if defined(__SSE2__)
    return _mm_cvtss_si32(_mm_set_ss(v));
#else
    return (int32_t)lrintf(v);
#endif
}

static inline int32_t repack_round_f32_to_i32(float v)
{
    if (!(v == v)) {
        return 0;
    }
    if (v >= 2147483520.0f) {
        return 2147483647;
    }
    if (v <= -2147483648.0f) {
        return (-2147483647 - 1);
    }
    return repack_round_finite_f32_to_i32(v);
}

static inline int8_t repack_round_clamp_i8(float v, int32_t max_q)
{
    int32_t q;
    if (!(v == v)) {
        return (int8_t)0;
    }
    if (v >= (float)max_q) {
        return (int8_t)max_q;
    }
    if (v <= (float)(-max_q)) {
        return (int8_t)(-max_q);
    }
    q = repack_round_finite_f32_to_i32(v);
    if (q > max_q) {
        q = max_q;
    } else if (q < -max_q) {
        q = -max_q;
    }
    return (int8_t)q;
}

static inline void repack_get_scale_min_k4(
    uint32_t       j,
    const uint8_t *q,
    uint8_t       *d_out,
    uint8_t       *m_out)
{
    if (j < 4u) {
        *d_out = (uint8_t)(q[j] & 63u);
        *m_out = (uint8_t)(q[j + 4u] & 63u);
    } else {
        *d_out = (uint8_t)((q[j + 4u] & 0x0Fu) | ((q[j - 4u] >> 6) << 4));
        *m_out = (uint8_t)((q[j + 4u] >> 4) | ((q[j] >> 6) << 4));
    }
}

static inline bool repack_w4_is_double_k(const litenpu_repack_geom_t *g)
{
    if (g->simd_k == 0u || g->dma_bytes == 0u) {
        return false;
    }
    return (((g->tile_k / g->simd_k) % 2u) == 0u) &&
           ((g->dma_bytes / g->simd_k) >= 2u) &&
           ((g->lanes_n * g->simd_k) >= g->dma_bytes);
}

static inline bool repack_qtype_is_w4(litenpu_gguf_qtype_t qtype)
{
    return (qtype == LITENPU_GGUF_QTYPE_Q4_0 ||
            qtype == LITENPU_GGUF_QTYPE_Q4_1 ||
            qtype == LITENPU_GGUF_QTYPE_Q4_K);
}

static inline bool repack_qtype_valid(litenpu_gguf_qtype_t qtype)
{
    return (qtype == LITENPU_GGUF_QTYPE_Q4_0 ||
            qtype == LITENPU_GGUF_QTYPE_Q4_1 ||
            qtype == LITENPU_GGUF_QTYPE_Q4_K ||
            qtype == LITENPU_GGUF_QTYPE_Q6_K ||
            qtype == LITENPU_GGUF_QTYPE_Q8_0);
}

static inline int repack_validate_geom_and_dims(
    litenpu_gguf_qtype_t         qtype,
    uint32_t                     n_rows,
    uint32_t                     k_cols,
    const litenpu_repack_geom_t *geom,
    uint32_t                    *eff_group_size_out)
{
    uint32_t blk_elems;
    uint32_t eff_gs = 0u;

    if (!repack_qtype_valid(qtype)) {
        return LITENPU_ERR_UNSUPPORTED_DTYPE;
    }
    if (geom == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (n_rows == 0u || k_cols == 0u ||
        geom->tile_n == 0u || geom->tile_k == 0u ||
        geom->simd_k == 0u || geom->lanes_n == 0u || geom->dma_bytes == 0u) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if ((geom->tile_n % geom->lanes_n) != 0u ||
        (geom->tile_k % geom->simd_k) != 0u) {
        return LITENPU_ERR_INVALID_ARG;
    }
    blk_elems = litenpu_repack_gguf_block_elems(qtype);
    if (blk_elems == 0u || (k_cols % blk_elems) != 0u) {
        return LITENPU_ERR_ALIGNMENT;
    }

    if (repack_qtype_is_w4(qtype)) {
        eff_gs = (geom->group_size == 0u) ? 32u : geom->group_size;
        if (eff_gs != 32u && eff_gs != 64u && eff_gs != 128u) {
            return LITENPU_ERR_INVALID_ARG;
        }
        if ((eff_gs % geom->tile_k) != 0u || ((geom->tile_n * geom->tile_k) % 2u) != 0u) {
            return LITENPU_ERR_INVALID_ARG;
        }
    }

    if (eff_group_size_out != NULL) {
        *eff_group_size_out = eff_gs;
    }
    return LITENPU_OK;
}

/* Public Query & Sizing Helpers ---------------------------------------------------------------- */

uint32_t litenpu_repack_gguf_block_elems(litenpu_gguf_qtype_t qtype)
{
    switch (qtype) {
    case LITENPU_GGUF_QTYPE_Q4_0: return LITENPU_GGUF_QK4_0;
    case LITENPU_GGUF_QTYPE_Q4_1: return LITENPU_GGUF_QK4_1;
    case LITENPU_GGUF_QTYPE_Q4_K: return LITENPU_GGUF_QK_K;
    case LITENPU_GGUF_QTYPE_Q6_K: return LITENPU_GGUF_QK_K;
    case LITENPU_GGUF_QTYPE_Q8_0: return LITENPU_GGUF_QK8_0;
    default: return 0u;
    }
}

size_t litenpu_repack_gguf_block_bytes(litenpu_gguf_qtype_t qtype)
{
    switch (qtype) {
    case LITENPU_GGUF_QTYPE_Q4_0: return LITENPU_GGUF_BLOCK_Q4_0_BYTES;
    case LITENPU_GGUF_QTYPE_Q4_1: return LITENPU_GGUF_BLOCK_Q4_1_BYTES;
    case LITENPU_GGUF_QTYPE_Q4_K: return LITENPU_GGUF_BLOCK_Q4_K_BYTES;
    case LITENPU_GGUF_QTYPE_Q6_K: return LITENPU_GGUF_BLOCK_Q6_K_BYTES;
    case LITENPU_GGUF_QTYPE_Q8_0: return LITENPU_GGUF_BLOCK_Q8_0_BYTES;
    default: return 0u;
    }
}

size_t litenpu_repack_gguf_row_bytes(litenpu_gguf_qtype_t qtype, uint32_t k_cols)
{
    uint32_t be = litenpu_repack_gguf_block_elems(qtype);
    size_t   bb = litenpu_repack_gguf_block_bytes(qtype);
    if (be == 0u || bb == 0u || k_cols == 0u || (k_cols % be) != 0u) {
        return 0u;
    }
    return ((size_t)(k_cols / be)) * bb;
}

uint8_t litenpu_repack_target_w_dtype(litenpu_gguf_qtype_t qtype)
{
    switch (qtype) {
    case LITENPU_GGUF_QTYPE_Q4_0:
    case LITENPU_GGUF_QTYPE_Q4_1:
    case LITENPU_GGUF_QTYPE_Q4_K:
        return (uint8_t)LITENPU_DTYPE_UINT4;
    case LITENPU_GGUF_QTYPE_Q6_K:
    case LITENPU_GGUF_QTYPE_Q8_0:
        return (uint8_t)LITENPU_DTYPE_INT8;
    default:
        return 0u;
    }
}

bool litenpu_repack_needs_subblock_bias(litenpu_gguf_qtype_t qtype)
{
    return (qtype == LITENPU_GGUF_QTYPE_Q4_1 || qtype == LITENPU_GGUF_QTYPE_Q4_K);
}

uint32_t litenpu_repack_effective_group_size(
    litenpu_gguf_qtype_t         qtype,
    const litenpu_repack_geom_t *geom)
{
    uint32_t gs;
    if (geom == NULL || !repack_qtype_is_w4(qtype)) {
        return 0u;
    }
    gs = (geom->group_size == 0u) ? 32u : geom->group_size;
    if (gs != 32u && gs != 64u && gs != 128u) {
        return 0u;
    }
    if (geom->tile_k == 0u || (gs % geom->tile_k) != 0u) {
        return 0u;
    }
    return gs;
}

uint32_t litenpu_repack_w4_gmult_cap_worstcase(uint32_t k_elems, uint32_t max_abs_w)
{
    uint64_t denom;
    uint64_t cap;
    if (k_elems == 0u || max_abs_w == 0u) {
        return LITENPU_REPACK_W4_GMULT_MAX;
    }
    denom = (uint64_t)k_elems * REPACK_MAX_ACT_ABS_U64 * (uint64_t)max_abs_w;
    if (denom == 0u) {
        return LITENPU_REPACK_W4_GMULT_MAX;
    }
    cap = REPACK_INT32_MAX_U64 / denom;
    if (cap > (uint64_t)LITENPU_REPACK_W4_GMULT_MAX) {
        cap = (uint64_t)LITENPU_REPACK_W4_GMULT_MAX;
    }
    return (uint32_t)cap;
}

int litenpu_repack_packed_bytes(
    litenpu_gguf_qtype_t         qtype,
    uint32_t                     n_rows,
    uint32_t                     k_cols,
    const litenpu_repack_geom_t *geom,
    size_t                      *packed_bytes_out,
    uint32_t                    *n_padded_out,
    uint32_t                    *k_padded_out,
    uint32_t                    *num_groups_out)
{
    uint32_t eff_gs = 0u;
    int      rc;
    uint32_t n_padded;
    uint32_t k_padded;
    uint32_t num_groups = 0u;
    uint64_t total_bytes;

    rc = repack_validate_geom_and_dims(qtype, n_rows, k_cols, geom, &eff_gs);
    if (rc != LITENPU_OK) {
        return rc;
    }

    n_padded = repack_align_up_u32(n_rows, geom->tile_n);
    k_padded = repack_align_up_u32(k_cols, repack_qtype_is_w4(qtype) ? eff_gs : geom->tile_k);

    if (repack_qtype_is_w4(qtype)) {
        uint32_t num_ktiles    = k_padded / geom->tile_k;
        uint32_t grp_hdr_bytes = repack_align_up_u32(2u * geom->tile_n, geom->dma_bytes);
        uint64_t ktile_bytes   = ((uint64_t)geom->tile_n * (uint64_t)geom->tile_k) / 2ULL;
        uint64_t ntile_bytes;
        num_groups  = (k_padded + eff_gs - 1u) / eff_gs;
        ntile_bytes = ((uint64_t)num_groups * (uint64_t)grp_hdr_bytes) +
                      ((uint64_t)num_ktiles * ktile_bytes);
        total_bytes = (uint64_t)(n_padded / geom->tile_n) * ntile_bytes;
    } else {
        total_bytes = (uint64_t)n_padded * (uint64_t)k_padded;
    }

    if (total_bytes > (uint64_t)SIZE_MAX) {
        return LITENPU_ERR_BOUNDS;
    }
    if (packed_bytes_out != NULL) {
        *packed_bytes_out = (size_t)total_bytes;
    }
    if (n_padded_out != NULL) {
        *n_padded_out = n_padded;
    }
    if (k_padded_out != NULL) {
        *k_padded_out = k_padded;
    }
    if (num_groups_out != NULL) {
        *num_groups_out = num_groups;
    }
    return LITENPU_OK;
}

int litenpu_repack_plan_n_shards(
    litenpu_gguf_qtype_t         qtype,
    uint32_t                     n_rows,
    uint32_t                     k_cols,
    const litenpu_repack_geom_t *geom,
    uint32_t                     num_shards,
    litenpu_repack_shard_info_t *shards_out)
{
    uint32_t eff_gs = 0u;
    uint32_t n_padded = 0u;
    uint32_t total_ntiles;
    uint32_t base_nt;
    uint32_t rem_nt;
    uint32_t cur_row = 0u;
    int      rc;

    if (shards_out == NULL || num_shards == 0u) {
        return LITENPU_ERR_INVALID_ARG;
    }
    rc = repack_validate_geom_and_dims(qtype, n_rows, k_cols, geom, &eff_gs);
    if (rc != LITENPU_OK) {
        return rc;
    }

    n_padded     = repack_align_up_u32(n_rows, geom->tile_n);
    total_ntiles = n_padded / geom->tile_n;
    base_nt      = total_ntiles / num_shards;
    rem_nt       = total_ntiles % num_shards;

    for (uint32_t s = 0u; s < num_shards; ++s) {
        uint32_t nt_s    = base_nt + ((s < rem_nt) ? 1u : 0u);
        uint32_t cap_row = nt_s * geom->tile_n;
        uint32_t rem_r   = (cur_row < n_rows) ? (n_rows - cur_row) : 0u;
        uint32_t cnt     = (rem_r < cap_row) ? rem_r : cap_row;

        shards_out[s].n_start = cur_row;
        shards_out[s].n_count = cnt;
        if (cnt > 0u) {
            size_t   pb = 0u;
            uint32_t np = 0u;
            uint32_t ng = 0u;
            rc = litenpu_repack_packed_bytes(qtype, cnt, k_cols, geom, &pb, &np, NULL, &ng);
            if (rc != LITENPU_OK) {
                return rc;
            }
            shards_out[s].n_padded     = np;
            shards_out[s].packed_bytes = pb;
            shards_out[s].num_groups   = ng;
        } else {
            shards_out[s].n_padded     = 0u;
            shards_out[s].packed_bytes = 0u;
            shards_out[s].num_groups   = 0u;
        }
        cur_row += cnt;
    }
    return LITENPU_OK;
}

/* W4 K-Tile Nibble Scatter Helpers ------------------------------------------------------------- */

static inline void repack_write_w4_ktile_row(
    uint8_t       *kt_ptr,
    const uint8_t *row_nib_bytes,
    uint32_t       tn,
    uint32_t       tk,
    uint32_t       sk,
    bool           double_k,
    uint32_t       nl)
{
    uint32_t chunk_k = double_k ? (2u * sk) : sk;

    if ((chunk_k & 1u) == 0u) {
        uint32_t chunk_bytes = chunk_k >> 1;
        uint32_t num_chunks  = tk / chunk_k;
        if (num_chunks == 2u && chunk_bytes == 8u) {
            memcpy(kt_ptr + (size_t)nl * 8u,              row_nib_bytes,      8u);
            memcpy(kt_ptr + (size_t)(tn + nl) * 8u,       row_nib_bytes + 8u, 8u);
        } else if (num_chunks == 2u && chunk_bytes == 4u) {
            memcpy(kt_ptr + (size_t)nl * 4u,              row_nib_bytes,      4u);
            memcpy(kt_ptr + (size_t)(tn + nl) * 4u,       row_nib_bytes + 4u, 4u);
        } else {
            for (uint32_t c = 0u; c < num_chunks; ++c) {
                memcpy(kt_ptr + ((size_t)c * tn + nl) * chunk_bytes,
                       row_nib_bytes + (size_t)c * chunk_bytes,
                       chunk_bytes);
            }
        }
        return;
    }

    /* Odd-simd_k general nibble fallback (rare). */
    for (uint32_t kl = 0u; kl < tk; ++kl) {
        uint8_t  b      = row_nib_bytes[kl >> 1];
        uint8_t  nib    = ((kl & 1u) != 0u) ? (uint8_t)(b >> 4) : (uint8_t)(b & 0x0Fu);
        uint32_t c      = kl / chunk_k;
        uint32_t r      = kl % chunk_k;
        uint32_t nib_ix = (c * tn + nl) * chunk_k + r;
        uint8_t *dst_b  = kt_ptr + (nib_ix >> 1);
        if ((nib_ix & 1u) != 0u) {
            *dst_b = (uint8_t)((*dst_b & 0x0Fu) | (uint8_t)(nib << 4));
        } else {
            *dst_b = (uint8_t)((*dst_b & 0xF0u) | nib);
        }
    }
}

/* Write a 32-element (16-byte) sub-block into its K-tile(s) for channel `nl` in N-tile `nt_base`. */
static inline void repack_store_subblock32_w4(
    uint8_t       *nt_base,
    uint32_t       sub_idx,
    const uint8_t  nib16[16],
    uint32_t       tn,
    uint32_t       tk,
    uint32_t       sk,
    bool           double_k,
    uint32_t       kt_per_grp,
    uint32_t       grp_hdr_bytes,
    uint32_t       ktile_bytes,
    uint32_t       nl)
{
    uint32_t kt0 = sub_idx * kt_per_grp;
    if (kt_per_grp == 1u) {
        /* Common fast path: tile_k == 32, group_size == 32. */
        size_t kt_off = ((size_t)(sub_idx + 1u) * grp_hdr_bytes) + ((size_t)sub_idx * ktile_bytes);
        repack_write_w4_ktile_row(nt_base + kt_off, nib16, tn, tk, sk, double_k, nl);
    } else {
        uint32_t row_kt_bytes = tk >> 1;
        for (uint32_t s = 0u; s < kt_per_grp; ++s) {
            uint32_t kt     = kt0 + s;
            size_t   kt_off = ((size_t)(sub_idx + 1u) * grp_hdr_bytes) + ((size_t)kt * ktile_bytes);
            repack_write_w4_ktile_row(
                nt_base + kt_off, nib16 + (size_t)s * row_kt_bytes, tn, tk, sk, double_k, nl);
        }
    }
}

/* Choose optimal signed 6-bit hardware zero-point in `[-8, 7]` so `q_zp = 8 + g_wzp in [0, 15]`. */
static inline int8_t repack_choose_gwzp(float d_pos, float off)
{
    float x;
    if (!(d_pos > 0.0f)) {
        return (int8_t)0;
    }
    x = (-off / d_pos) - 8.0f;
    if (x <= -8.0f) {
        return (int8_t)(-8);
    }
    if (x >= 7.0f) {
        return (int8_t)7;
    }
    return (int8_t)repack_round_finite_f32_to_i32(x);
}

/*
 * Exact per-channel INT32 anti-overflow headroom solver for 10-bit `g_mult`.
 * Guarantees `128 * sum_g (g_mult[g] * l1[g]) <= INT32_MAX` for every valid
 * channel, so NO input `x_s8 in [-128..127]^K` can ever wrap `TileAccumulator`.
 */
static int repack_solve_channel_gmult(
    uint32_t        num_groups,
    const float    *d_arr,
    const float    *off_arr,
    const int8_t   *gz_arr,
    const uint16_t *l1_arr,
    float           max_d,
    uint16_t       *gm_out,
    float          *super_scale_out,
    float          *subblock_bias_row_out)
{
    uint32_t g_cap;
    uint64_t worst_acc;

    if (!(max_d > 0.0f) || !isfinite(max_d)) {
        *super_scale_out = 0.0f;
        memset(gm_out, 0, (size_t)num_groups * sizeof(uint16_t));
        if (subblock_bias_row_out != NULL) {
            memcpy(subblock_bias_row_out, off_arr, (size_t)num_groups * sizeof(float));
        }
        return LITENPU_OK;
    }

    g_cap = LITENPU_REPACK_W4_GMULT_MAX;
    for (;;) {
        float    inv_step  = (float)g_cap / max_d;
        uint64_t sum_ql1   = 0ULL;
        uint32_t g         = 0u;

#if defined(__AVX2__)
        {
            const __m256  v_inv  = _mm256_set1_ps(inv_step);
            const __m256i v_zero = _mm256_setzero_si256();
            const __m256i v_cap  = _mm256_set1_epi32((int)g_cap);
            __m256i       v_acc  = _mm256_setzero_si256();

            for (; g + 8u <= num_groups; g += 8u) {
                __m256  vd  = _mm256_loadu_ps(d_arr + g);
                __m256i vq  = _mm256_cvtps_epi32(_mm256_mul_ps(vd, v_inv));
                __m256i vl1 = _mm256_cvtepu16_epi32(
                    _mm_loadu_si128((const __m128i *)(const void *)(l1_arr + g)));
                __m256i vpk;
                __m256i pe;
                __m256i po;

                vq  = _mm256_min_epi32(_mm256_max_epi32(vq, v_zero), v_cap);
                vpk = _mm256_packus_epi32(vq, v_zero);
                vpk = _mm256_permute4x64_epi64(vpk, 0xD8);
                _mm_storeu_si128((__m128i *)(void *)(gm_out + g), _mm256_castsi256_si128(vpk));

                pe    = _mm256_mul_epu32(vq, vl1);
                po    = _mm256_mul_epu32(_mm256_srli_epi64(vq, 32), _mm256_srli_epi64(vl1, 32));
                v_acc = _mm256_add_epi64(v_acc, _mm256_add_epi64(pe, po));
            }
            {
                __m128i lo = _mm256_castsi256_si128(v_acc);
                __m128i hi = _mm256_extracti128_si256(v_acc, 1);
                __m128i s2 = _mm_add_epi64(lo, hi);
                uint64_t a0, a1;
                memcpy(&a0, &s2, sizeof(a0));
                s2 = _mm_unpackhi_epi64(s2, s2);
                memcpy(&a1, &s2, sizeof(a1));
                sum_ql1 = a0 + a1;
            }
        }
#endif
        for (; g < num_groups; ++g) {
            int32_t q = repack_round_finite_f32_to_i32(d_arr[g] * inv_step);
            if (q < 0) {
                q = 0;
            } else if ((uint32_t)q > g_cap) {
                q = (int32_t)g_cap;
            }
            gm_out[g] = (uint16_t)q;
            sum_ql1 += (uint64_t)(uint32_t)q * (uint64_t)l1_arr[g];
        }

        worst_acc = REPACK_MAX_ACT_ABS_U64 * sum_ql1;
        if (worst_acc <= REPACK_INT32_MAX_U64) {
            break;
        }
        if (g_cap <= 1u) {
            /* Even g_cap == 1 overflows (only possible for extreme K > ~2M). */
            return LITENPU_ERR_BOUNDS;
        }
        {
            double   ratio    = (double)REPACK_INT32_MAX_U64 / (double)worst_acc;
            uint32_t next_cap = (uint32_t)floor((double)g_cap * ratio);
            if (next_cap >= g_cap) {
                next_cap = g_cap - 1u;
            }
            if (next_cap < 1u) {
                next_cap = 1u;
            }
            g_cap = next_cap;
        }
    }

    {
        float sscale = max_d / (float)g_cap;
        *super_scale_out = sscale;
        if (subblock_bias_row_out != NULL) {
            uint32_t g = 0u;
#if defined(__AVX2__)
            {
                const __m256  v_sc    = _mm256_set1_ps(sscale);
                const __m256i v_eight = _mm256_set1_epi32(8);
                for (; g + 8u <= num_groups; g += 8u) {
                    __m256 v_gm  = _mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(
                        _mm_loadu_si128((const __m128i *)(const void *)(gm_out + g))));
                    __m256 v_gz8 = _mm256_cvtepi32_ps(_mm256_add_epi32(
                        _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(const void *)(gz_arr + g))),
                        v_eight));
                    __m256 v_off = _mm256_loadu_ps(off_arr + g);
                    __m256 v_eff = _mm256_mul_ps(v_sc, v_gm);
                    __m256 v_res = _mm256_add_ps(v_off, _mm256_mul_ps(v_eff, v_gz8));
                    _mm256_storeu_ps(subblock_bias_row_out + g, v_res);
                }
            }
#endif
            for (; g < num_groups; ++g) {
                float d_eff = sscale * (float)gm_out[g];
                subblock_bias_row_out[g] = off_arr[g] + d_eff * (float)(8 + (int32_t)gz_arr[g]);
            }
        }
    }
    return LITENPU_OK;
}

/* Fast 32-Element Sub-Block Nibble Pack + Exact L1 Kernels ------------------------------------- */

static inline uint16_t repack_q4_01_subblock_nibs(
    const uint8_t qs[16],
    bool          invert_nibs,
    uint8_t       q_zp,
    uint8_t       out_nib16[16])
{
#if defined(__AVX2__)
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m128i mul16  = _mm_set1_epi16(0x1001);
    const __m128i vzp    = _mm_set1_epi8((char)q_zp);
    __m128i v    = _mm_loadu_si128((const __m128i *)(const void *)qs);
    __m128i v_lo = _mm_and_si128(v, mask0f);
    __m128i v_hi = _mm_and_si128(_mm_srli_epi16(v, 4), mask0f);
    if (invert_nibs) {
        const __m128i v15 = _mm_set1_epi8(15);
        v_lo = _mm_sub_epi8(v15, v_lo);
        v_hi = _mm_sub_epi8(v15, v_hi);
    }
    {
        __m128i p_lo = _mm_maddubs_epi16(v_lo, mul16);
        __m128i p_hi = _mm_maddubs_epi16(v_hi, mul16);
        __m128i pk   = _mm_packus_epi16(p_lo, p_hi);
        __m128i s0   = _mm_sad_epu8(v_lo, vzp);
        __m128i s1   = _mm_sad_epu8(v_hi, vzp);
        __m128i sum  = _mm_add_epi64(s0, s1);
        __m128i tot  = _mm_add_epi64(sum, _mm_unpackhi_epi64(sum, sum));
        _mm_storeu_si128((__m128i *)(void *)out_nib16, pk);
        return (uint16_t)_mm_cvtsi128_si32(tot);
    }
#else
    uint32_t l1 = 0u;
    int32_t  zp = (int32_t)q_zp;
    for (uint32_t j = 0u; j < 8u; ++j) {
        uint8_t b0 = qs[2u * j + 0u];
        uint8_t b1 = qs[2u * j + 1u];
        uint8_t lo0 = (uint8_t)(b0 & 0x0Fu);
        uint8_t lo1 = (uint8_t)(b1 & 0x0Fu);
        uint8_t hi0 = (uint8_t)(b0 >> 4);
        uint8_t hi1 = (uint8_t)(b1 >> 4);
        if (invert_nibs) {
            lo0 = (uint8_t)(15u - lo0);
            lo1 = (uint8_t)(15u - lo1);
            hi0 = (uint8_t)(15u - hi0);
            hi1 = (uint8_t)(15u - hi1);
        }
        out_nib16[j]      = (uint8_t)(lo0 | (uint8_t)(lo1 << 4));
        out_nib16[8u + j] = (uint8_t)(hi0 | (uint8_t)(hi1 << 4));
        l1 += (uint32_t)abs((int32_t)lo0 - zp) + (uint32_t)abs((int32_t)lo1 - zp) +
              (uint32_t)abs((int32_t)hi0 - zp) + (uint32_t)abs((int32_t)hi1 - zp);
    }
    return (uint16_t)l1;
#endif
}

static inline void repack_q4_k_pair64_nibs(
    const uint8_t qs32[32],
    bool          inv0,
    bool          inv1,
    uint8_t       q_zp0,
    uint8_t       q_zp1,
    uint8_t       out_nib0[16],
    uint8_t       out_nib1[16],
    uint16_t     *l1_0_out,
    uint16_t     *l1_1_out)
{
#if defined(__AVX2__)
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m256i mul16  = _mm256_set1_epi16(0x1001);
    __m256i v    = _mm256_loadu_si256((const __m256i *)(const void *)qs32);
    __m256i v_lo = _mm256_and_si256(v, mask0f);
    __m256i v_hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), mask0f);
    if (inv0) {
        v_lo = _mm256_sub_epi8(_mm256_set1_epi8(15), v_lo);
    }
    if (inv1) {
        v_hi = _mm256_sub_epi8(_mm256_set1_epi8(15), v_hi);
    }
    {
        __m256i p_lo = _mm256_maddubs_epi16(v_lo, mul16);
        __m256i p_hi = _mm256_maddubs_epi16(v_hi, mul16);
        __m256i pk   = _mm256_permute4x64_epi64(_mm256_packus_epi16(p_lo, p_hi), 0xD8);
        _mm_storeu_si128((__m128i *)(void *)out_nib0, _mm256_castsi256_si128(pk));
        _mm_storeu_si128((__m128i *)(void *)out_nib1, _mm256_extracti128_si256(pk, 1));
    }
    {
        __m256i sad0 = _mm256_sad_epu8(v_lo, _mm256_set1_epi8((char)q_zp0));
        __m256i sad1 = _mm256_sad_epu8(v_hi, _mm256_set1_epi8((char)q_zp1));
        __m128i a0   = _mm_add_epi64(_mm256_castsi256_si128(sad0), _mm256_extracti128_si256(sad0, 1));
        __m128i a1   = _mm_add_epi64(_mm256_castsi256_si128(sad1), _mm256_extracti128_si256(sad1, 1));
        *l1_0_out = (uint16_t)_mm_cvtsi128_si32(_mm_add_epi64(a0, _mm_unpackhi_epi64(a0, a0)));
        *l1_1_out = (uint16_t)_mm_cvtsi128_si32(_mm_add_epi64(a1, _mm_unpackhi_epi64(a1, a1)));
    }
#else
    uint32_t l1_0 = 0u;
    uint32_t l1_1 = 0u;
    int32_t  zp0  = (int32_t)q_zp0;
    int32_t  zp1  = (int32_t)q_zp1;
    for (uint32_t j = 0u; j < 16u; ++j) {
        uint8_t b0  = qs32[2u * j + 0u];
        uint8_t b1  = qs32[2u * j + 1u];
        uint8_t n00 = (uint8_t)(b0 & 0x0Fu);
        uint8_t n01 = (uint8_t)(b1 & 0x0Fu);
        uint8_t n10 = (uint8_t)(b0 >> 4);
        uint8_t n11 = (uint8_t)(b1 >> 4);
        if (inv0) {
            n00 = (uint8_t)(15u - n00);
            n01 = (uint8_t)(15u - n01);
        }
        if (inv1) {
            n10 = (uint8_t)(15u - n10);
            n11 = (uint8_t)(15u - n11);
        }
        out_nib0[j] = (uint8_t)(n00 | (uint8_t)(n01 << 4));
        out_nib1[j] = (uint8_t)(n10 | (uint8_t)(n11 << 4));
        l1_0 += (uint32_t)abs((int32_t)n00 - zp0) + (uint32_t)abs((int32_t)n01 - zp0);
        l1_1 += (uint32_t)abs((int32_t)n10 - zp1) + (uint32_t)abs((int32_t)n11 - zp1);
    }
    *l1_0_out = (uint16_t)l1_0;
    *l1_1_out = (uint16_t)l1_1;
#endif
}

/* Reference FP32 Row Dequantizer --------------------------------------------------------------- */

int litenpu_gguf_dequant_row_f32(
    litenpu_gguf_qtype_t qtype,
    const void          *src_row,
    uint32_t             k_cols,
    float               *dst_f32)
{
    uint32_t be;
    uint32_t nb;
    const uint8_t *src = (const uint8_t *)src_row;

    if (!repack_qtype_valid(qtype)) {
        return LITENPU_ERR_UNSUPPORTED_DTYPE;
    }
    if (src_row == NULL || dst_f32 == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    be = litenpu_repack_gguf_block_elems(qtype);
    if (k_cols == 0u || (k_cols % be) != 0u) {
        return LITENPU_ERR_ALIGNMENT;
    }
    nb = k_cols / be;

    switch (qtype) {
    case LITENPU_GGUF_QTYPE_Q4_0:
        for (uint32_t i = 0u; i < nb; ++i) {
            const uint8_t *bp = src + (size_t)i * LITENPU_GGUF_BLOCK_Q4_0_BYTES;
            const float    d  = repack_fp16_to_f32(repack_load_le16(bp));
            const uint8_t *qs = bp + 2u;
            float         *y  = dst_f32 + (size_t)i * 32u;
            for (uint32_t j = 0u; j < 16u; ++j) {
                int32_t x0 = (int32_t)(qs[j] & 0x0Fu) - 8;
                int32_t x1 = (int32_t)(qs[j] >> 4) - 8;
                y[j]       = (float)x0 * d;
                y[16u + j] = (float)x1 * d;
            }
        }
        return LITENPU_OK;

    case LITENPU_GGUF_QTYPE_Q4_1:
        for (uint32_t i = 0u; i < nb; ++i) {
            const uint8_t *bp = src + (size_t)i * LITENPU_GGUF_BLOCK_Q4_1_BYTES;
            const float    d  = repack_fp16_to_f32(repack_load_le16(bp));
            const float    m  = repack_fp16_to_f32(repack_load_le16(bp + 2u));
            const uint8_t *qs = bp + 4u;
            float         *y  = dst_f32 + (size_t)i * 32u;
            for (uint32_t j = 0u; j < 16u; ++j) {
                int32_t x0 = (int32_t)(qs[j] & 0x0Fu);
                int32_t x1 = (int32_t)(qs[j] >> 4);
                y[j]       = (float)x0 * d + m;
                y[16u + j] = (float)x1 * d + m;
            }
        }
        return LITENPU_OK;

    case LITENPU_GGUF_QTYPE_Q4_K:
        for (uint32_t i = 0u; i < nb; ++i) {
            const uint8_t *bp   = src + (size_t)i * LITENPU_GGUF_BLOCK_Q4_K_BYTES;
            const float    d    = repack_fp16_to_f32(repack_load_le16(bp));
            const float    dmin = repack_fp16_to_f32(repack_load_le16(bp + 2u));
            const uint8_t *sc_b = bp + 4u;
            const uint8_t *q    = bp + 16u;
            float         *y    = dst_f32 + (size_t)i * 256u;
            uint32_t       is   = 0u;
            for (uint32_t pair = 0u; pair < 4u; ++pair) {
                uint8_t sc0, m0, sc1, m1;
                float   d1, min1, d2, min2;
                repack_get_scale_min_k4(is + 0u, sc_b, &sc0, &m0);
                repack_get_scale_min_k4(is + 1u, sc_b, &sc1, &m1);
                d1   = d * (float)sc0;
                min1 = dmin * (float)m0;
                d2   = d * (float)sc1;
                min2 = dmin * (float)m1;
                for (uint32_t l = 0u; l < 32u; ++l) {
                    y[l]       = d1 * (float)(q[l] & 0x0Fu) - min1;
                    y[32u + l] = d2 * (float)(q[l] >> 4) - min2;
                }
                y  += 64u;
                q  += 32u;
                is += 2u;
            }
        }
        return LITENPU_OK;

    case LITENPU_GGUF_QTYPE_Q6_K:
        for (uint32_t i = 0u; i < nb; ++i) {
            const uint8_t *bp = src + (size_t)i * LITENPU_GGUF_BLOCK_Q6_K_BYTES;
            const uint8_t *ql = bp;
            const uint8_t *qh = bp + 128u;
            const int8_t  *sc = (const int8_t *)(bp + 192u);
            const float    d  = repack_fp16_to_f32(repack_load_le16(bp + 208u));
            float         *y  = dst_f32 + (size_t)i * 256u;
            for (uint32_t half = 0u; half < 2u; ++half) {
                for (uint32_t l = 0u; l < 32u; ++l) {
                    uint32_t is = l >> 4;
                    int32_t  q1 = (int32_t)((ql[l] & 0x0Fu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
                    int32_t  q2 = (int32_t)((ql[l + 32u] & 0x0Fu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
                    int32_t  q3 = (int32_t)((ql[l] >> 4) | (((qh[l] >> 4) & 3u) << 4)) - 32;
                    int32_t  q4 = (int32_t)((ql[l + 32u] >> 4) | (((qh[l] >> 6) & 3u) << 4)) - 32;
                    y[l + 0u]  = d * (float)sc[is + 0u] * (float)q1;
                    y[l + 32u] = d * (float)sc[is + 2u] * (float)q2;
                    y[l + 64u] = d * (float)sc[is + 4u] * (float)q3;
                    y[l + 96u] = d * (float)sc[is + 6u] * (float)q4;
                }
                y  += 128u;
                ql += 64u;
                qh += 32u;
                sc += 8u;
            }
        }
        return LITENPU_OK;

    case LITENPU_GGUF_QTYPE_Q8_0:
        for (uint32_t i = 0u; i < nb; ++i) {
            const uint8_t *bp = src + (size_t)i * LITENPU_GGUF_BLOCK_Q8_0_BYTES;
            const float    d  = repack_fp16_to_f32(repack_load_le16(bp));
            const int8_t  *qs = (const int8_t *)(bp + 2u);
            float         *y  = dst_f32 + (size_t)i * 32u;
            for (uint32_t j = 0u; j < 32u; ++j) {
                y[j] = (float)qs[j] * d;
            }
        }
        return LITENPU_OK;

    default:
        return LITENPU_ERR_UNSUPPORTED_DTYPE;
    }
}

/* W4A8 Repack Implementation (`Q4_0`, `Q4_1`, `Q4_K`) ------------------------------------------ */

typedef struct {
    float    *d_arr;
    float    *off_arr;
    uint16_t *gm_arr;
    uint16_t *l1_arr;
    int8_t   *gz_arr;
    bool      heap_allocated;
    float     stack_d[REPACK_STACK_MAX_GROUPS];
    float     stack_off[REPACK_STACK_MAX_GROUPS];
    uint16_t  stack_gm[REPACK_STACK_MAX_GROUPS];
    uint16_t  stack_l1[REPACK_STACK_MAX_GROUPS];
    int8_t    stack_gz[REPACK_STACK_MAX_GROUPS];
} repack_w4_scratch_t;

static int repack_w4_scratch_init(repack_w4_scratch_t *sc, uint32_t num_groups)
{
    if (num_groups <= REPACK_STACK_MAX_GROUPS) {
        sc->d_arr          = sc->stack_d;
        sc->off_arr        = sc->stack_off;
        sc->gm_arr         = sc->stack_gm;
        sc->l1_arr         = sc->stack_l1;
        sc->gz_arr         = sc->stack_gz;
        sc->heap_allocated = false;
        return LITENPU_OK;
    }
    sc->d_arr          = (float *)malloc((size_t)num_groups * sizeof(float));
    sc->off_arr        = (float *)malloc((size_t)num_groups * sizeof(float));
    sc->gm_arr         = (uint16_t *)malloc((size_t)num_groups * sizeof(uint16_t));
    sc->l1_arr         = (uint16_t *)malloc((size_t)num_groups * sizeof(uint16_t));
    sc->gz_arr         = (int8_t *)malloc((size_t)num_groups * sizeof(int8_t));
    sc->heap_allocated = true;
    if (sc->d_arr == NULL || sc->off_arr == NULL || sc->gm_arr == NULL ||
        sc->l1_arr == NULL || sc->gz_arr == NULL) {
        free(sc->d_arr);
        free(sc->off_arr);
        free(sc->gm_arr);
        free(sc->l1_arr);
        free(sc->gz_arr);
        sc->d_arr = NULL;
        return LITENPU_ERR_NO_MEM;
    }
    return LITENPU_OK;
}

static void repack_w4_scratch_free(repack_w4_scratch_t *sc)
{
    if (sc->heap_allocated) {
        free(sc->d_arr);
        free(sc->off_arr);
        free(sc->gm_arr);
        free(sc->l1_arr);
        free(sc->gz_arr);
    }
}

static int repack_w4_rows_impl(
    litenpu_gguf_qtype_t         qtype,
    const uint8_t               *src_base,
    uint32_t                     n_start,
    uint32_t                     n_count,
    uint32_t                     k_cols,
    const litenpu_repack_geom_t *geom,
    uint32_t                     eff_gs,
    uint8_t                     *dst_packed,
    float                       *super_scale_out,
    float                       *subblock_bias_out)
{
    const uint32_t tn            = geom->tile_n;
    const uint32_t tk            = geom->tile_k;
    const uint32_t sk            = geom->simd_k;
    const uint32_t dma_bytes     = geom->dma_bytes;
    const bool     double_k      = repack_w4_is_double_k(geom);
    const uint32_t n_padded      = repack_align_up_u32(n_count, tn);
    const uint32_t k_padded      = repack_align_up_u32(k_cols, eff_gs);
    const uint32_t nt_count      = n_padded / tn;
    const uint32_t num_ktiles    = k_padded / tk;
    const uint32_t kt_per_grp    = eff_gs / tk;
    const uint32_t num_groups    = (k_padded + eff_gs - 1u) / eff_gs;
    const uint32_t grp_hdr_bytes = repack_align_up_u32(2u * tn, dma_bytes);
    const uint32_t ktile_bytes   = (tn * tk) / 2u;
    const size_t   ntile_bytes   = ((size_t)num_groups * grp_hdr_bytes) +
                                   ((size_t)num_ktiles * ktile_bytes);
    const size_t   src_row_bytes = litenpu_repack_gguf_row_bytes(qtype, k_cols);
    const uint32_t hdr_pad_bytes = grp_hdr_bytes - (2u * tn);
    const bool     native_gs32   = (eff_gs == 32u);
    repack_w4_scratch_t sc;
    int rc;

    rc = repack_w4_scratch_init(&sc, num_groups);
    if (rc != LITENPU_OK) {
        return rc;
    }

    /* Optional scratch row buffer only needed when re-quantizing to group_size > 32. */
    float *f32_row = NULL;
    if (!native_gs32) {
        f32_row = (float *)malloc((size_t)k_cols * sizeof(float));
        if (f32_row == NULL) {
            repack_w4_scratch_free(&sc);
            return LITENPU_ERR_NO_MEM;
        }
    }

    for (uint32_t nt = 0u; nt < nt_count; ++nt) {
        uint8_t *nt_base = dst_packed + (size_t)nt * ntile_bytes;

        /* Zero trailing DMA alignment bytes of every group header if any. */
        if (hdr_pad_bytes > 0u) {
            for (uint32_t g = 0u; g < num_groups; ++g) {
                size_t hdr_off = (size_t)g * ((size_t)grp_hdr_bytes + (size_t)kt_per_grp * ktile_bytes);
                memset(nt_base + hdr_off + (size_t)(2u * tn), 0, hdr_pad_bytes);
            }
        }

        for (uint32_t nl = 0u; nl < tn; ++nl) {
            uint32_t local_row = nt * tn + nl;
            if (local_row >= n_count) {
                /* Padded output channel: g_mult=0, g_wzp=0, UINT4 neutral nibble 0x88. */
                uint8_t neutral_row[128];
                uint32_t rkb = tk >> 1;
                memset(neutral_row, 0x88, rkb);
                for (uint32_t g = 0u; g < num_groups; ++g) {
                    size_t hdr_off = (size_t)g * ((size_t)grp_hdr_bytes + (size_t)kt_per_grp * ktile_bytes);
                    repack_store_le16(nt_base + hdr_off + (size_t)nl * 2u, 0u);
                }
                for (uint32_t kt = 0u; kt < num_ktiles; ++kt) {
                    uint32_t g      = kt / kt_per_grp;
                    size_t   kt_off = ((size_t)(g + 1u) * grp_hdr_bytes) + ((size_t)kt * ktile_bytes);
                    repack_write_w4_ktile_row(nt_base + kt_off, neutral_row, tn, tk, sk, double_k, nl);
                }
                continue;
            }

            {
                const uint8_t *row_ptr = src_base + (size_t)(n_start + local_row) * src_row_bytes;
                float          max_d   = 0.0f;
                float         *bias_row = (subblock_bias_out != NULL)
                    ? (subblock_bias_out + (size_t)local_row * num_groups)
                    : NULL;

                if (native_gs32) {
                    /* 1:1 lossless nibble path for native GGUF block/sub-block size 32. */
                    if (qtype == LITENPU_GGUF_QTYPE_Q4_0) {
                        const uint32_t nb = k_cols / 32u;
                        for (uint32_t g = 0u; g < nb; ++g) {
                            const uint8_t *bp = row_ptr + (size_t)g * LITENPU_GGUF_BLOCK_Q4_0_BYTES;
                            float          d  = repack_fp16_to_f32(repack_load_le16(bp));
                            bool           neg = (d < 0.0f);
                            float          ad  = neg ? -d : d;
                            int8_t         gz  = neg ? (int8_t)(-1) : (int8_t)0;
                            uint8_t        nib16[16];
                            uint16_t       l1;

                            if (!isfinite(ad)) {
                                ad = 0.0f;
                                neg = false;
                                gz = 0;
                            }
                            l1 = repack_q4_01_subblock_nibs(
                                bp + 2u, neg, (uint8_t)(8 + (int32_t)gz), nib16);
                            repack_store_subblock32_w4(
                                nt_base, g, nib16, tn, tk, sk, double_k,
                                kt_per_grp, grp_hdr_bytes, ktile_bytes, nl);
                            sc.d_arr[g]   = ad;
                            sc.off_arr[g] = 0.0f;
                            sc.gz_arr[g]  = gz;
                            sc.l1_arr[g]  = l1;
                            if (ad > max_d) {
                                max_d = ad;
                            }
                        }
                    } else if (qtype == LITENPU_GGUF_QTYPE_Q4_1) {
                        const uint32_t nb = k_cols / 32u;
                        for (uint32_t g = 0u; g < nb; ++g) {
                            const uint8_t *bp  = row_ptr + (size_t)g * LITENPU_GGUF_BLOCK_Q4_1_BYTES;
                            float          d   = repack_fp16_to_f32(repack_load_le16(bp));
                            float          off = repack_fp16_to_f32(repack_load_le16(bp + 2u));
                            bool           neg = (d < 0.0f);
                            int8_t         gz;
                            uint8_t        nib16[16];
                            uint16_t       l1;

                            if (!isfinite(d)) {
                                d = 0.0f;
                                neg = false;
                            }
                            if (!isfinite(off)) {
                                off = 0.0f;
                            }
                            if (neg) {
                                off = off + 15.0f * d;
                                d   = -d;
                            }
                            gz = repack_choose_gwzp(d, off);
                            l1 = repack_q4_01_subblock_nibs(
                                bp + 4u, neg, (uint8_t)(8 + (int32_t)gz), nib16);
                            repack_store_subblock32_w4(
                                nt_base, g, nib16, tn, tk, sk, double_k,
                                kt_per_grp, grp_hdr_bytes, ktile_bytes, nl);
                            sc.d_arr[g]   = d;
                            sc.off_arr[g] = off;
                            sc.gz_arr[g]  = gz;
                            sc.l1_arr[g]  = l1;
                            if (d > max_d) {
                                max_d = d;
                            }
                        }
                    } else {
                        /* LITENPU_GGUF_QTYPE_Q4_K: 256-elem super-blocks = 4 pairs x 2 sub-blocks of 32. */
                        const uint32_t nb            = k_cols / 256u;
                        const size_t   grp_stride    = (size_t)grp_hdr_bytes + (size_t)kt_per_grp * ktile_bytes;
                        const bool     fast_kt_store = (kt_per_grp == 1u) && double_k && (tk == 32u) && (sk == 8u);
#if defined(__AVX2__)
                        const __m256   v_zero   = _mm256_setzero_ps();
                        const __m256   v_eight  = _mm256_set1_ps(8.0f);
                        const __m256   v_neg8   = _mm256_set1_ps(-8.0f);
                        const __m256   v_pos7   = _mm256_set1_ps(7.0f);
                        const __m256i  v_mask0f = _mm256_set1_epi8(0x0F);
                        const __m256i  v_mul16  = _mm256_set1_epi16(0x1001);
                        __m256         v_max_d  = _mm256_setzero_ps();
#endif
                        for (uint32_t sb = 0u; sb < nb; ++sb) {
                            const uint8_t *bp   = row_ptr + (size_t)sb * LITENPU_GGUF_BLOCK_Q4_K_BYTES;
                            const float    d    = repack_fp16_to_f32(repack_load_le16(bp));
                            const float    dmin = repack_fp16_to_f32(repack_load_le16(bp + 2u));
                            const uint8_t *sc_b = bp + 4u;
                            const uint8_t *q    = bp + 16u;
                            const uint32_t g_sb = sb * 8u;

#if defined(__AVX2__)
                            if (d >= 0.0f && isfinite(d) && isfinite(dmin)) {
                                /* Fast AVX2 path for standard non-negative Q4_K super-block. */
                                uint32_t u0    = repack_load_le32(sc_b + 0u);
                                uint32_t u1    = repack_load_le32(sc_b + 4u);
                                uint32_t u2    = repack_load_le32(sc_b + 8u);
                                uint32_t s_lo4 = u0 & 0x3F3F3F3Fu;
                                uint32_t m_lo4 = u1 & 0x3F3F3F3Fu;
                                uint32_t s_hi4 = (u2 & 0x0F0F0F0Fu) | ((u0 >> 2) & 0x30303030u);
                                uint32_t m_hi4 = ((u2 >> 4) & 0x0F0F0F0Fu) | ((u1 >> 2) & 0x30303030u);
                                uint64_t s_u64 = (uint64_t)s_lo4 | ((uint64_t)s_hi4 << 32);
                                uint64_t m_u64 = (uint64_t)m_lo4 | ((uint64_t)m_hi4 << 32);
                                __m128i  s_v8, m_v8;
                                __m256   v_sc, v_mn, v_d, v_off, v_pos, v_q, v_cl;
                                __m256i  v_gz32, v_gz16, v_gz8;
                                int8_t   gz_sb[8];
                                uint64_t gz_u64;

                                memcpy(&s_v8, &s_u64, sizeof(s_u64));
                                memcpy(&m_v8, &m_u64, sizeof(m_u64));
                                v_sc   = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(s_v8));
                                v_mn   = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(m_v8));
                                v_d    = _mm256_mul_ps(_mm256_set1_ps(d), v_sc);
                                v_off  = _mm256_mul_ps(_mm256_set1_ps(-dmin), v_mn);
                                v_max_d = _mm256_max_ps(v_max_d, v_d);

                                v_pos  = _mm256_cmp_ps(v_d, v_zero, _CMP_GT_OQ);
                                v_q    = _mm256_sub_ps(_mm256_div_ps(_mm256_sub_ps(v_zero, v_off), v_d), v_eight);
                                v_cl   = _mm256_max_ps(_mm256_min_ps(v_q, v_pos7), v_neg8);
                                v_gz32 = _mm256_and_si256(_mm256_castps_si256(v_pos), _mm256_cvtps_epi32(v_cl));
                                v_gz16 = _mm256_packs_epi32(v_gz32, v_gz32);
                                v_gz16 = _mm256_permute4x64_epi64(v_gz16, 0xD8);
                                v_gz8  = _mm256_packs_epi16(v_gz16, v_gz16);
                                memcpy(&gz_u64, &v_gz8, sizeof(gz_u64));
                                memcpy(gz_sb, &gz_u64, sizeof(gz_sb));

                                _mm256_storeu_ps(sc.d_arr + g_sb, v_d);
                                _mm256_storeu_ps(sc.off_arr + g_sb, v_off);
                                memcpy(sc.gz_arr + g_sb, gz_sb, 8u);

                                for (uint32_t pair = 0u; pair < 4u; ++pair) {
                                    uint32_t g0  = g_sb + pair * 2u;
                                    uint32_t g1  = g0 + 1u;
                                    __m256i  v   = _mm256_loadu_si256((const __m256i *)(const void *)(q + (size_t)pair * 32u));
                                    __m256i  vlo = _mm256_and_si256(v, v_mask0f);
                                    __m256i  vhi = _mm256_and_si256(_mm256_srli_epi16(v, 4), v_mask0f);
                                    __m256i  plo = _mm256_maddubs_epi16(vlo, v_mul16);
                                    __m256i  phi = _mm256_maddubs_epi16(vhi, v_mul16);
                                    __m256i  pk  = _mm256_permute4x64_epi64(_mm256_packus_epi16(plo, phi), 0xD8);
                                    __m128i  pk0 = _mm256_castsi256_si128(pk);
                                    __m128i  pk1 = _mm256_extracti128_si256(pk, 1);

                                    if (fast_kt_store) {
                                        uint8_t *kt0 = nt_base + (size_t)g0 * grp_stride + grp_hdr_bytes;
                                        uint8_t *kt1 = kt0 + grp_stride;
                                        _mm_storel_epi64((__m128i *)(void *)(kt0 + (size_t)nl * 8u), pk0);
                                        _mm_storel_epi64((__m128i *)(void *)(kt0 + (size_t)(tn + nl) * 8u), _mm_srli_si128(pk0, 8));
                                        _mm_storel_epi64((__m128i *)(void *)(kt1 + (size_t)nl * 8u), pk1);
                                        _mm_storel_epi64((__m128i *)(void *)(kt1 + (size_t)(tn + nl) * 8u), _mm_srli_si128(pk1, 8));
                                    } else {
                                        uint8_t nib0[16], nib1[16];
                                        _mm_storeu_si128((__m128i *)(void *)nib0, pk0);
                                        _mm_storeu_si128((__m128i *)(void *)nib1, pk1);
                                        repack_store_subblock32_w4(
                                            nt_base, g0, nib0, tn, tk, sk, double_k,
                                            kt_per_grp, grp_hdr_bytes, ktile_bytes, nl);
                                        repack_store_subblock32_w4(
                                            nt_base, g1, nib1, tn, tk, sk, double_k,
                                            kt_per_grp, grp_hdr_bytes, ktile_bytes, nl);
                                    }

                                    {
                                        __m256i sad0 = _mm256_sad_epu8(vlo, _mm256_set1_epi8((char)(8 + (int)gz_sb[pair * 2u])));
                                        __m256i sad1 = _mm256_sad_epu8(vhi, _mm256_set1_epi8((char)(8 + (int)gz_sb[pair * 2u + 1u])));
                                        __m128i a0   = _mm_add_epi64(_mm256_castsi256_si128(sad0), _mm256_extracti128_si256(sad0, 1));
                                        __m128i a1   = _mm_add_epi64(_mm256_castsi256_si128(sad1), _mm256_extracti128_si256(sad1, 1));
                                        sc.l1_arr[g0] = (uint16_t)_mm_cvtsi128_si32(_mm_add_epi64(a0, _mm_unpackhi_epi64(a0, a0)));
                                        sc.l1_arr[g1] = (uint16_t)_mm_cvtsi128_si32(_mm_add_epi64(a1, _mm_unpackhi_epi64(a1, a1)));
                                    }
                                }
                                continue;
                            }
#endif
                            for (uint32_t pair = 0u; pair < 4u; ++pair) {
                                uint32_t g0 = g_sb + pair * 2u;
                                uint32_t g1 = g0 + 1u;
                                uint8_t  s0, m0, s1, m1;
                                float    d0, off0, d1, off1;
                                bool     neg0, neg1;
                                int8_t   gz0, gz1;
                                uint8_t  nib0[16], nib1[16];
                                uint16_t l1_0 = 0u, l1_1 = 0u;

                                repack_get_scale_min_k4(pair * 2u + 0u, sc_b, &s0, &m0);
                                repack_get_scale_min_k4(pair * 2u + 1u, sc_b, &s1, &m1);
                                d0   = d * (float)s0;
                                off0 = -dmin * (float)m0;
                                d1   = d * (float)s1;
                                off1 = -dmin * (float)m1;

                                if (!isfinite(d0)) { d0 = 0.0f; }
                                if (!isfinite(off0)) { off0 = 0.0f; }
                                if (!isfinite(d1)) { d1 = 0.0f; }
                                if (!isfinite(off1)) { off1 = 0.0f; }

                                neg0 = (d0 < 0.0f);
                                if (neg0) { off0 += 15.0f * d0; d0 = -d0; }
                                neg1 = (d1 < 0.0f);
                                if (neg1) { off1 += 15.0f * d1; d1 = -d1; }

                                gz0 = repack_choose_gwzp(d0, off0);
                                gz1 = repack_choose_gwzp(d1, off1);

                                repack_q4_k_pair64_nibs(
                                    q + (size_t)pair * 32u,
                                    neg0, neg1,
                                    (uint8_t)(8 + (int32_t)gz0),
                                    (uint8_t)(8 + (int32_t)gz1),
                                    nib0, nib1, &l1_0, &l1_1);

                                if (fast_kt_store) {
                                    uint8_t *kt0 = nt_base + (size_t)g0 * grp_stride + grp_hdr_bytes;
                                    uint8_t *kt1 = kt0 + grp_stride;
                                    memcpy(kt0 + (size_t)nl * 8u,        nib0,      8u);
                                    memcpy(kt0 + (size_t)(tn + nl) * 8u, nib0 + 8u, 8u);
                                    memcpy(kt1 + (size_t)nl * 8u,        nib1,      8u);
                                    memcpy(kt1 + (size_t)(tn + nl) * 8u, nib1 + 8u, 8u);
                                } else {
                                    repack_store_subblock32_w4(
                                        nt_base, g0, nib0, tn, tk, sk, double_k,
                                        kt_per_grp, grp_hdr_bytes, ktile_bytes, nl);
                                    repack_store_subblock32_w4(
                                        nt_base, g1, nib1, tn, tk, sk, double_k,
                                        kt_per_grp, grp_hdr_bytes, ktile_bytes, nl);
                                }

                                sc.d_arr[g0]   = d0;
                                sc.off_arr[g0] = off0;
                                sc.gz_arr[g0]  = gz0;
                                sc.l1_arr[g0]  = l1_0;
                                sc.d_arr[g1]   = d1;
                                sc.off_arr[g1] = off1;
                                sc.gz_arr[g1]  = gz1;
                                sc.l1_arr[g1]  = l1_1;
                                if (d0 > max_d) { max_d = d0; }
                                if (d1 > max_d) { max_d = d1; }
                            }
                        }
#if defined(__AVX2__)
                        {
                            __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(v_max_d), _mm256_extractf128_ps(v_max_d, 1));
                            m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
                            m128 = _mm_max_ss(m128, _mm_shuffle_ps(m128, m128, 1));
                            {
                                float vm = _mm_cvtss_f32(m128);
                                if (vm > max_d) { max_d = vm; }
                            }
                        }
#endif
                    }

                    /* Zero-pad any trailing groups if k_padded > k_cols. */
                    for (uint32_t g = k_cols / 32u; g < num_groups; ++g) {
                        uint8_t neutral16[16];
                        memset(neutral16, 0x88, sizeof(neutral16));
                        repack_store_subblock32_w4(
                            nt_base, g, neutral16, tn, tk, sk, double_k,
                            kt_per_grp, grp_hdr_bytes, ktile_bytes, nl);
                        sc.d_arr[g]   = 0.0f;
                        sc.off_arr[g] = 0.0f;
                        sc.gz_arr[g]  = 0;
                        sc.l1_arr[g]  = 0u;
                    }
                } else {
                    /* General group_size in {64, 128}: dequantize row and re-quantize per hardware group. */
                    rc = litenpu_gguf_dequant_row_f32(qtype, row_ptr, k_cols, f32_row);
                    if (rc != LITENPU_OK) {
                        free(f32_row);
                        repack_w4_scratch_free(&sc);
                        return rc;
                    }
                    for (uint32_t k = 0u; k < k_cols; ++k) {
                        if (!isfinite(f32_row[k])) {
                            f32_row[k] = 0.0f;
                        }
                    }
                    for (uint32_t g = 0u; g < num_groups; ++g) {
                        uint32_t k0   = g * eff_gs;
                        uint32_t k1   = (k0 + eff_gs < k_cols) ? (k0 + eff_gs) : k_cols;
                        float    d_g  = 0.0f;
                        float    off_g = 0.0f;
                        int8_t   gz_g = 0;
                        uint32_t l1_g = 0u;
                        uint8_t  gnib[64]; /* up to 128 nibbles = 64 bytes */
                        uint8_t  q_zp;

                        if (k0 < k1) {
                            if (qtype == LITENPU_GGUF_QTYPE_Q4_0) {
                                float vmin = 0.0f;
                                float vmax = 0.0f;
                                float d_neg, d_pos;
                                for (uint32_t k = k0; k < k1; ++k) {
                                    float v = f32_row[k];
                                    if (v < vmin) { vmin = v; }
                                    if (v > vmax) { vmax = v; }
                                }
                                d_neg = (-vmin) / 8.0f;
                                d_pos = vmax / 7.0f;
                                d_g   = (d_neg > d_pos) ? d_neg : d_pos;
                                if (!isfinite(d_g) || d_g < 0.0f) {
                                    d_g = 0.0f;
                                }
                                off_g = 0.0f;
                                gz_g  = 0;
                            } else {
                                float vmin = f32_row[k0];
                                float vmax = f32_row[k0];
                                for (uint32_t k = k0 + 1u; k < k1; ++k) {
                                    if (f32_row[k] < vmin) { vmin = f32_row[k]; }
                                    if (f32_row[k] > vmax) { vmax = f32_row[k]; }
                                }
                                d_g = (vmax - vmin) / 15.0f;
                                if (!isfinite(d_g) || d_g < 0.0f) {
                                    d_g = (vmax / 15.0f) - (vmin / 15.0f);
                                    if (!isfinite(d_g) || d_g < 0.0f) {
                                        d_g = 0.0f;
                                    }
                                }
                                off_g = vmin;
                                gz_g  = repack_choose_gwzp(d_g, off_g);
                            }
                        }
                        q_zp = (uint8_t)(8 + (int32_t)gz_g);
                        memset(gnib, (int)(q_zp | (uint8_t)(q_zp << 4)), eff_gs >> 1);

                        if (k0 < k1) {
                            float inv_d = (d_g > 0.0f) ? (1.0f / d_g) : 0.0f;
                            for (uint32_t idx = 0u; idx < (k1 - k0); idx += 2u) {
                                float   v0 = f32_row[k0 + idx];
                                float   v1 = (idx + 1u < (k1 - k0)) ? f32_row[k0 + idx + 1u] : 0.0f;
                                int32_t q0, q1;
                                if (qtype == LITENPU_GGUF_QTYPE_Q4_0) {
                                    q0 = (d_g > 0.0f) ? (repack_round_f32_to_i32(v0 * inv_d) + 8) : 8;
                                    q1 = (d_g > 0.0f) ? (repack_round_f32_to_i32(v1 * inv_d) + 8) : 8;
                                    if (q0 < 0) { q0 = 0; } else if (q0 > 15) { q0 = 15; }
                                    if (q1 < 0) { q1 = 0; } else if (q1 > 15) { q1 = 15; }
                                } else {
                                    q0 = (d_g > 0.0f) ? repack_round_f32_to_i32((v0 - off_g) * inv_d) : (int32_t)q_zp;
                                    q1 = (d_g > 0.0f) ? repack_round_f32_to_i32((v1 - off_g) * inv_d) : (int32_t)q_zp;
                                    if (q0 < 0) { q0 = 0; } else if (q0 > 15) { q0 = 15; }
                                    if (q1 < 0) { q1 = 0; } else if (q1 > 15) { q1 = 15; }
                                }
                                if (idx + 1u >= (k1 - k0)) {
                                    q1 = (int32_t)q_zp;
                                }
                                gnib[idx >> 1] = (uint8_t)((uint8_t)q0 | (uint8_t)((uint8_t)q1 << 4));
                                l1_g += (uint32_t)abs(q0 - (int32_t)q_zp);
                                if (idx + 1u < (k1 - k0)) {
                                    l1_g += (uint32_t)abs(q1 - (int32_t)q_zp);
                                }
                            }
                        }

                        {
                            uint32_t kt0 = g * kt_per_grp;
                            uint32_t rkb = tk >> 1;
                            for (uint32_t s = 0u; s < kt_per_grp && (kt0 + s) < num_ktiles; ++s) {
                                uint32_t kt     = kt0 + s;
                                size_t   kt_off = ((size_t)(g + 1u) * grp_hdr_bytes) + ((size_t)kt * ktile_bytes);
                                repack_write_w4_ktile_row(
                                    nt_base + kt_off, gnib + (size_t)s * rkb, tn, tk, sk, double_k, nl);
                            }
                        }

                        sc.d_arr[g]   = d_g;
                        sc.off_arr[g] = off_g;
                        sc.gz_arr[g]  = gz_g;
                        sc.l1_arr[g]  = (uint16_t)l1_g;
                        if (d_g > max_d) {
                            max_d = d_g;
                        }
                    }
                }

                /* Solve exact per-channel anti-overflow g_mult and emit group headers. */
                rc = repack_solve_channel_gmult(
                    num_groups,
                    sc.d_arr,
                    sc.off_arr,
                    sc.gz_arr,
                    sc.l1_arr,
                    max_d,
                    sc.gm_arr,
                    super_scale_out + local_row,
                    (qtype == LITENPU_GGUF_QTYPE_Q4_0) ? NULL : bias_row);
                if (rc != LITENPU_OK) {
                    free(f32_row);
                    repack_w4_scratch_free(&sc);
                    return rc;
                }
                if (qtype == LITENPU_GGUF_QTYPE_Q4_0 && bias_row != NULL) {
                    memset(bias_row, 0, (size_t)num_groups * sizeof(float));
                }

                {
                    const size_t grp_stride = (size_t)grp_hdr_bytes + (size_t)kt_per_grp * ktile_bytes;
                    uint8_t     *hp         = nt_base + (size_t)nl * 2u;
                    for (uint32_t g = 0u; g < num_groups; ++g) {
                        uint16_t w16 = (uint16_t)((sc.gm_arr[g] & 0x03FFu) |
                                                  (((uint32_t)(uint8_t)sc.gz_arr[g] & 0x3Fu) << 10));
                        repack_store_le16(hp, w16);
                        hp += grp_stride;
                    }
                }
            }
        }
    }

    free(f32_row);
    repack_w4_scratch_free(&sc);
    return LITENPU_OK;
}

/* Native INT8 (`W8A8`) Repack Implementation (`Q6_K`, `Q8_0`) ---------------------------------- */

static inline void repack_scatter_i8_span(
    uint8_t      *nt_base,
    uint32_t      tn,
    uint32_t      sk,
    uint32_t      nl,
    uint32_t      k_base,
    const int8_t *vals,
    uint32_t      count)
{
    if ((k_base % sk) == 0u && (count % sk) == 0u) {
        uint32_t ks0   = k_base / sk;
        uint32_t steps = count / sk;
        for (uint32_t st = 0u; st < steps; ++st) {
            memcpy(nt_base + (((size_t)(ks0 + st) * tn) + nl) * sk,
                   vals + (size_t)st * sk,
                   sk);
        }
    } else {
        for (uint32_t i = 0u; i < count; ++i) {
            uint32_t k  = k_base + i;
            uint32_t ks = k / sk;
            uint32_t s  = k % sk;
            nt_base[(((size_t)ks * tn) + nl) * sk + s] = (uint8_t)vals[i];
        }
    }
}

static int repack_i8_rows_impl(
    litenpu_gguf_qtype_t         qtype,
    const uint8_t               *src_base,
    uint32_t                     n_start,
    uint32_t                     n_count,
    uint32_t                     k_cols,
    const litenpu_repack_geom_t *geom,
    uint8_t                     *dst_packed,
    float                       *super_scale_out)
{
    const uint32_t tn            = geom->tile_n;
    const uint32_t tk            = geom->tile_k;
    const uint32_t sk            = geom->simd_k;
    const uint32_t n_padded      = repack_align_up_u32(n_count, tn);
    const uint32_t k_padded      = repack_align_up_u32(k_cols, tk);
    const uint32_t nt_count      = n_padded / tn;
    const size_t   ntile_bytes   = (size_t)tn * (size_t)k_padded;
    const size_t   src_row_bytes = litenpu_repack_gguf_row_bytes(qtype, k_cols);

    /* Ensure INT32 accumulator safety even for astronomical K > 132104. */
    uint64_t max_q_u64 = REPACK_INT32_MAX_U64 / ((uint64_t)k_cols * REPACK_MAX_ACT_ABS_U64);
    int32_t  max_q     = (max_q_u64 >= 127ULL) ? 127 : (int32_t)max_q_u64;
    if (max_q < 1) {
        return LITENPU_ERR_BOUNDS;
    }

    /* Zero padded regions cleanly (fast path: only zero padded tails/channels). */
    for (uint32_t nt = 0u; nt < nt_count; ++nt) {
        uint8_t *nt_base = dst_packed + (size_t)nt * ntile_bytes;

        for (uint32_t nl = 0u; nl < tn; ++nl) {
            uint32_t local_row = nt * tn + nl;
            if (local_row >= n_count) {
                uint32_t k_steps = k_padded / sk;
                for (uint32_t ks = 0u; ks < k_steps; ++ks) {
                    memset(nt_base + (((size_t)ks * tn) + nl) * sk, 0, sk);
                }
                continue;
            }

            {
                const uint8_t *row_ptr = src_base + (size_t)(n_start + local_row) * src_row_bytes;
                float          max_abs = 0.0f;

                if (qtype == LITENPU_GGUF_QTYPE_Q8_0) {
                    const uint32_t nb = k_cols / 32u;
                    for (uint32_t b = 0u; b < nb; ++b) {
                        const uint8_t *bp = row_ptr + (size_t)b * LITENPU_GGUF_BLOCK_Q8_0_BYTES;
                        float          ad = fabsf(repack_fp16_to_f32(repack_load_le16(bp)));
                        const int8_t  *qs = (const int8_t *)(bp + 2u);
                        int32_t        qmax = 0;
                        if (!(ad > 0.0f) || !isfinite(ad)) {
                            continue;
                        }
                        for (uint32_t j = 0u; j < 32u; ++j) {
                            int32_t aq = abs((int32_t)qs[j]);
                            if (aq > qmax) {
                                qmax = aq;
                            }
                        }
                        if (ad * (float)qmax > max_abs) {
                            max_abs = ad * (float)qmax;
                        }
                    }

                    if (!(max_abs > 0.0f) || !isfinite(max_abs)) {
                        super_scale_out[local_row] = 0.0f;
                        for (uint32_t ks = 0u; ks < k_padded / sk; ++ks) {
                            memset(nt_base + (((size_t)ks * tn) + nl) * sk, 0, sk);
                        }
                    } else {
                        float inv_s = (float)max_q / max_abs;
                        super_scale_out[local_row] = max_abs / (float)max_q;
                        for (uint32_t b = 0u; b < nb; ++b) {
                            const uint8_t *bp = row_ptr + (size_t)b * LITENPU_GGUF_BLOCK_Q8_0_BYTES;
                            float          d  = repack_fp16_to_f32(repack_load_le16(bp));
                            const int8_t  *qs = (const int8_t *)(bp + 2u);
                            float          sc_b = isfinite(d) ? (d * inv_s) : 0.0f;
                            int8_t         tmp[32];
                            for (uint32_t j = 0u; j < 32u; ++j) {
                                tmp[j] = repack_round_clamp_i8((float)qs[j] * sc_b, max_q);
                            }
                            repack_scatter_i8_span(nt_base, tn, sk, nl, b * 32u, tmp, 32u);
                        }
                    }
                } else {
                    /* LITENPU_GGUF_QTYPE_Q6_K */
                    const uint32_t nb = k_cols / 256u;
                    for (uint32_t b = 0u; b < nb; ++b) {
                        const uint8_t *bp = row_ptr + (size_t)b * LITENPU_GGUF_BLOCK_Q6_K_BYTES;
                        const uint8_t *ql = bp;
                        const uint8_t *qh = bp + 128u;
                        const int8_t  *sc = (const int8_t *)(bp + 192u);
                        float          ad = fabsf(repack_fp16_to_f32(repack_load_le16(bp + 208u)));
                        if (!(ad > 0.0f) || !isfinite(ad)) {
                            continue;
                        }
                        for (uint32_t half = 0u; half < 2u; ++half) {
                            for (uint32_t l = 0u; l < 32u; ++l) {
                                uint32_t is = l >> 4;
                                int32_t  q1 = (int32_t)((ql[l] & 0x0Fu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
                                int32_t  q2 = (int32_t)((ql[l + 32u] & 0x0Fu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
                                int32_t  q3 = (int32_t)((ql[l] >> 4) | (((qh[l] >> 4) & 3u) << 4)) - 32;
                                int32_t  q4 = (int32_t)((ql[l + 32u] >> 4) | (((qh[l] >> 6) & 3u) << 4)) - 32;
                                float    v1 = ad * fabsf((float)sc[is + 0u] * (float)q1);
                                float    v2 = ad * fabsf((float)sc[is + 2u] * (float)q2);
                                float    v3 = ad * fabsf((float)sc[is + 4u] * (float)q3);
                                float    v4 = ad * fabsf((float)sc[is + 6u] * (float)q4);
                                if (v1 > max_abs) { max_abs = v1; }
                                if (v2 > max_abs) { max_abs = v2; }
                                if (v3 > max_abs) { max_abs = v3; }
                                if (v4 > max_abs) { max_abs = v4; }
                            }
                            ql += 64u;
                            qh += 32u;
                            sc += 8u;
                        }
                    }

                    if (!(max_abs > 0.0f) || !isfinite(max_abs)) {
                        super_scale_out[local_row] = 0.0f;
                        for (uint32_t ks = 0u; ks < k_padded / sk; ++ks) {
                            memset(nt_base + (((size_t)ks * tn) + nl) * sk, 0, sk);
                        }
                    } else {
                        float inv_s = (float)max_q / max_abs;
                        super_scale_out[local_row] = max_abs / (float)max_q;
                        for (uint32_t b = 0u; b < nb; ++b) {
                            const uint8_t *bp = row_ptr + (size_t)b * LITENPU_GGUF_BLOCK_Q6_K_BYTES;
                            const uint8_t *ql = bp;
                            const uint8_t *qh = bp + 128u;
                            const int8_t  *sc = (const int8_t *)(bp + 192u);
                            float          d  = repack_fp16_to_f32(repack_load_le16(bp + 208u));
                            float          ds = isfinite(d) ? (d * inv_s) : 0.0f;
                            int8_t         tmp[256];
                            int8_t        *dst_t = tmp;
                            for (uint32_t half = 0u; half < 2u; ++half) {
                                for (uint32_t l = 0u; l < 32u; ++l) {
                                    uint32_t is = l >> 4;
                                    int32_t  q1 = (int32_t)((ql[l] & 0x0Fu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
                                    int32_t  q2 = (int32_t)((ql[l + 32u] & 0x0Fu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
                                    int32_t  q3 = (int32_t)((ql[l] >> 4) | (((qh[l] >> 4) & 3u) << 4)) - 32;
                                    int32_t  q4 = (int32_t)((ql[l + 32u] >> 4) | (((qh[l] >> 6) & 3u) << 4)) - 32;
                                    dst_t[l + 0u]  = repack_round_clamp_i8(ds * (float)sc[is + 0u] * (float)q1, max_q);
                                    dst_t[l + 32u] = repack_round_clamp_i8(ds * (float)sc[is + 2u] * (float)q2, max_q);
                                    dst_t[l + 64u] = repack_round_clamp_i8(ds * (float)sc[is + 4u] * (float)q3, max_q);
                                    dst_t[l + 96u] = repack_round_clamp_i8(ds * (float)sc[is + 6u] * (float)q4, max_q);
                                }
                                dst_t += 128u;
                                ql    += 64u;
                                qh    += 32u;
                                sc    += 8u;
                            }
                            repack_scatter_i8_span(nt_base, tn, sk, nl, b * 256u, tmp, 256u);
                        }
                    }
                }

                /* Zero-pad trailing K-elements if k_padded > k_cols. */
                if (k_padded > k_cols) {
                    for (uint32_t k = k_cols; k < k_padded; ++k) {
                        uint32_t ks = k / sk;
                        uint32_t s  = k % sk;
                        nt_base[(((size_t)ks * tn) + nl) * sk + s] = 0u;
                    }
                }
            }
        }
    }
    return LITENPU_OK;
}

/* Public Repack Entry Points ------------------------------------------------------------------- */

int litenpu_repack_gguf_rows(
    litenpu_gguf_qtype_t         qtype,
    const void                  *src_gguf,
    uint32_t                     n_start,
    uint32_t                     n_count,
    uint32_t                     k_cols,
    const litenpu_repack_geom_t *geom,
    void                        *dst_packed,
    size_t                       dst_packed_bytes,
    float                       *super_scale_out,
    float                       *subblock_bias_out,
    size_t                       subblock_bias_floats)
{
    uint32_t eff_gs     = 0u;
    size_t   need_bytes = 0u;
    uint32_t num_groups = 0u;
    int      rc;

    if (src_gguf == NULL || dst_packed == NULL || super_scale_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    rc = repack_validate_geom_and_dims(qtype, n_count, k_cols, geom, &eff_gs);
    if (rc != LITENPU_OK) {
        return rc;
    }
    rc = litenpu_repack_packed_bytes(qtype, n_count, k_cols, geom, &need_bytes, NULL, NULL, &num_groups);
    if (rc != LITENPU_OK) {
        return rc;
    }
    if (dst_packed_bytes < need_bytes) {
        return LITENPU_ERR_BOUNDS;
    }
    if (subblock_bias_out != NULL && num_groups > 0u) {
        size_t need_floats = (size_t)n_count * (size_t)num_groups;
        if (subblock_bias_floats < need_floats) {
            return LITENPU_ERR_BOUNDS;
        }
    }

    if (repack_qtype_is_w4(qtype)) {
        return repack_w4_rows_impl(
            qtype,
            (const uint8_t *)src_gguf,
            n_start,
            n_count,
            k_cols,
            geom,
            eff_gs,
            (uint8_t *)dst_packed,
            super_scale_out,
            subblock_bias_out);
    }

    return repack_i8_rows_impl(
        qtype,
        (const uint8_t *)src_gguf,
        n_start,
        n_count,
        k_cols,
        geom,
        (uint8_t *)dst_packed,
        super_scale_out);
}

int litenpu_repack_gguf(
    litenpu_gguf_qtype_t         qtype,
    const void                  *src_gguf,
    uint32_t                     n_rows,
    uint32_t                     k_cols,
    const litenpu_repack_geom_t *geom,
    void                        *dst_packed,
    size_t                       dst_packed_bytes,
    float                       *super_scale_out,
    float                       *subblock_bias_out,
    size_t                       subblock_bias_floats)
{
    return litenpu_repack_gguf_rows(
        qtype, src_gguf, 0u, n_rows, k_cols, geom,
        dst_packed, dst_packed_bytes,
        super_scale_out, subblock_bias_out, subblock_bias_floats);
}

int litenpu_repack_gguf_sharded(
    litenpu_gguf_qtype_t         qtype,
    const void                  *src_gguf,
    uint32_t                     n_rows,
    uint32_t                     k_cols,
    const litenpu_repack_geom_t *geom,
    uint32_t                     num_shards,
    void *const                 *dst_packed_shards,
    const size_t                *dst_packed_shard_bytes,
    float                       *super_scale_out,
    float                       *subblock_bias_out,
    size_t                       subblock_bias_floats,
    litenpu_repack_shard_info_t *shards_out)
{
    litenpu_repack_shard_info_t  stack_shards[16];
    litenpu_repack_shard_info_t *shards = stack_shards;
    bool                         heap_shards = false;
    int                          rc;

    if (src_gguf == NULL || dst_packed_shards == NULL ||
        dst_packed_shard_bytes == NULL || super_scale_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (num_shards == 0u) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (num_shards > 16u) {
        shards = (litenpu_repack_shard_info_t *)malloc(
            (size_t)num_shards * sizeof(litenpu_repack_shard_info_t));
        if (shards == NULL) {
            return LITENPU_ERR_NO_MEM;
        }
        heap_shards = true;
    }

    rc = litenpu_repack_plan_n_shards(qtype, n_rows, k_cols, geom, num_shards, shards);
    if (rc != LITENPU_OK) {
        if (heap_shards) { free(shards); }
        return rc;
    }

    for (uint32_t s = 0u; s < num_shards; ++s) {
        if (shards[s].n_count == 0u) {
            continue;
        }
        if (dst_packed_shards[s] == NULL) {
            rc = LITENPU_ERR_NULL_PTR;
            break;
        }
        {
            float *bias_ptr = NULL;
            size_t bias_cap = 0u;
            if (subblock_bias_out != NULL && shards[s].num_groups > 0u) {
                size_t offset_floats = (size_t)shards[s].n_start * (size_t)shards[s].num_groups;
                size_t need_floats   = (size_t)shards[s].n_count * (size_t)shards[s].num_groups;
                if (offset_floats + need_floats > subblock_bias_floats) {
                    rc = LITENPU_ERR_BOUNDS;
                    break;
                }
                bias_ptr = subblock_bias_out + offset_floats;
                bias_cap = need_floats;
            }
            rc = litenpu_repack_gguf_rows(
                qtype,
                src_gguf,
                shards[s].n_start,
                shards[s].n_count,
                k_cols,
                geom,
                dst_packed_shards[s],
                dst_packed_shard_bytes[s],
                super_scale_out + shards[s].n_start,
                bias_ptr,
                bias_cap);
            if (rc != LITENPU_OK) {
                break;
            }
        }
    }

    if (rc == LITENPU_OK && shards_out != NULL) {
        memcpy(shards_out, shards, (size_t)num_shards * sizeof(litenpu_repack_shard_info_t));
    }
    if (heap_shards) {
        free(shards);
    }
    return rc;
}
