/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Freestanding C99 single-GEMM v6 package builder (`litenpu_gemm_build_pkg`).
 *
 * Synthesizes a complete, self-contained v6 `.pkg.bin` blob (header, 8-section
 * directory, EXEC_PLAN, TENSORS, STEPS, BUFFERS, TEMPLATES, RELOCS, NAMES,
 * CONSTANTS/LCP2) directly into a caller-supplied buffer with zero heap
 * allocation, zero libc/POSIX headers, and zero board-specific constants.
 *
 * All geometry and memory limits are derived dynamically from `spec->hw_info`.
 * Compatible with both `litenpu_model_load_buffer()` and
 * `litenpu_model_load_buffer_shared()` for zero-duplication weight sharing
 * across multiple row-count (M) tiers.
 */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "litenpu.h"
#include "litenpu_types.h"
#include "litenpu_plan_contract_gen.h"
#include "litenpu_hw_desc_contract_gen.h"
#include "litenpu_plan.h"
#include "litenpu_reloc.h"
#include "litenpu_plan_loader.h"
#include "litenpu_plan_loader_internal.h"

/* Constants ------------------------------------------------------------------------------------ */

#define GB_SECTION_COUNT           8u
#define GB_BUFFER_COUNT            6u
#define GB_DEFAULT_MAX_K_CHUNK     65536u
#define GB_COPY2D_MAX_STREAM_ROWS  32768u
#define GB_FLOAT32_ONE_BITS        0x3F800000u
#define GB_FLAGS_KNOWN_MASK        ((uint8_t)(LITENPU_GEMM_PKG_FLAG_PER_CHANNEL | \
                                              LITENPU_GEMM_PKG_FLAG_REUSE_EPI))

/* Freestanding Utility Helpers ----------------------------------------------------------------- */

static void gb_wr16(uint8_t *p, uint16_t v)
{
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
}

static void gb_wr32(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static void gb_wr64(uint8_t *p, uint64_t v)
{
    gb_wr32(p, (uint32_t)(v & 0xFFFFFFFFULL));
    gb_wr32(p + 4u, (uint32_t)((v >> 32) & 0xFFFFFFFFULL));
}

static void gb_memcpy(uint8_t *dst, const uint8_t *src, size_t n)
{
    size_t i;
    for (i = 0u; i < n; ++i) {
        dst[i] = src[i];
    }
}

static uint32_t gb_crc32(const uint8_t *data, size_t len)
{
    uint32_t crc;
    size_t   i;

    if (len == 0u) {
        return 0u;
    }
    crc = 0xFFFFFFFFu;
    for (i = 0u; i < len; ++i) {
        crc = lp_ldi_crc32_update(crc, data[i]);
    }
    return crc ^ 0xFFFFFFFFu;
}

static uint64_t gb_fnv1a64(const uint8_t *data, size_t len)
{
    uint64_t h = (uint64_t)LP_HW_GEOMETRY_HASH_FNV1A64_OFFSET_BASIS;
    size_t   i;

    for (i = 0u; i < len; ++i) {
        h ^= (uint64_t)data[i];
        h *= (uint64_t)LP_HW_GEOMETRY_HASH_FNV1A64_PRIME;
    }
    return h;
}

static bool gb_is_pow2_u32(uint32_t v)
{
    return (v != 0u) && ((v & (v - 1u)) == 0u);
}

static uint32_t gb_log2_pow2_u32(uint32_t v)
{
    uint32_t sh = 0u;
    while (v > 1u) {
        v >>= 1;
        sh += 1u;
    }
    return sh;
}

static bool gb_align_up_u32(uint32_t val, uint32_t align, uint32_t *out)
{
    uint32_t rem;
    uint32_t add;

    if (align <= 1u) {
        *out = val;
        return true;
    }
    rem = val % align;
    if (rem == 0u) {
        *out = val;
        return true;
    }
    add = align - rem;
    if (val > UINT32_MAX - add) {
        return false;
    }
    *out = val + add;
    return true;
}

static bool gb_add_u32(uint32_t a, uint32_t b, uint32_t *out)
{
    if (a > UINT32_MAX - b) {
        return false;
    }
    *out = a + b;
    return true;
}

static bool gb_mul_u32(uint32_t a, uint32_t b, uint32_t *out)
{
    uint64_t p = (uint64_t)a * (uint64_t)b;
    if (p > (uint64_t)UINT32_MAX) {
        return false;
    }
    *out = (uint32_t)p;
    return true;
}

static bool gb_add_u64(uint64_t a, uint64_t b, uint64_t *out)
{
    if (a > UINT64_MAX - b) {
        return false;
    }
    *out = a + b;
    return true;
}

static uint32_t gb_pack_clamp_byte(int32_t val, uint8_t out_dtype)
{
    if (out_dtype == (uint8_t)LITENPU_DTYPE_UINT8) {
        if (val < 0) {
            return 0u;
        }
        if (val > 255) {
            return 255u;
        }
        return (uint32_t)val & 0xFFu;
    }
    if (val < -128) {
        return 0x80u;
    }
    if (val > 127) {
        return 127u;
    }
    return (uint32_t)(val & 0xFF);
}

/* Derived Single-GEMM Plan Layout -------------------------------------------------------------- */

typedef struct {
    /* Hardware geometry */
    uint32_t tm;
    uint32_t tn;
    uint32_t tk;
    uint32_t simd_k;
    uint32_t lanes_n;
    uint32_t dma_bytes;
    uint32_t onchip_arena_bytes;

    /* Problem dimensions & tiling */
    uint32_t m;
    uint32_t k;
    uint32_t n;
    uint32_t m_padded;
    uint32_t k_padded;
    uint32_t n_padded;
    uint32_t m_tiles;
    uint32_t n_tiles;
    uint32_t k_step_max;
    uint32_t k_chunks;

    /* Modes & flags */
    uint8_t  in_dtype;
    uint8_t  w_dtype;
    uint8_t  out_dtype;
    uint16_t group_size;
    uint8_t  w_is_4b;
    uint8_t  out_is_i32;
    uint8_t  per_channel;
    uint8_t  reuse_epi;
    uint8_t  desc_asym_w_zp;
    uint8_t  use_onchip_in;
    uint32_t grp_win_cfg;
    uint32_t required_features;

    /* Buffer / stride geometry */
    uint32_t out_elem_bytes;
    uint32_t in_row_stride;
    uint32_t out_row_stride;
    uint32_t in_io_bytes;
    uint32_t out_io_bytes;
    uint32_t in_buf_bytes;
    uint32_t out_buf_bytes;
    uint32_t nt_w_bytes;
    uint32_t k_w_step_bytes;
    uint32_t total_w_raw_bytes;
    uint32_t w_slot_bytes;
    uint32_t const_weights_bytes;
    uint32_t epi_raw_bytes;
    uint32_t epi_slot_bytes;
    uint32_t arena_slot_bytes;
    uint32_t total_arena_bytes;

    /* Plan element counts */
    uint32_t tensor_count;
    uint32_t step_count;
    uint32_t access_count;
    uint32_t name_count;
    uint32_t gemm_desc_count;
    uint32_t template_count;
    uint32_t reloc_count;

    /* Section offsets & sizes */
    uint32_t sec_off[GB_SECTION_COUNT];
    uint32_t sec_size[GB_SECTION_COUNT];
    uint32_t total_pkg_bytes;

    /* LCP2 CONSTANTS internal layout */
    uint32_t lcp_weights_off;
    uint32_t lcp_weights_size;
    uint32_t lcp_epi_off;
    uint32_t lcp_epi_size;
    uint32_t lcp_params_off;
    uint32_t lcp_aux_off;
    uint32_t lcp_op_records_off;
    uint32_t lcp_op_records_size;
    uint32_t lcp_io_records_off;
    uint32_t lcp_io_records_size;
    uint32_t constants_size;
} gb_plan_layout_t;

static bool gb_compute_w_bytes(
    uint8_t   w_is_4b,
    uint16_t  group_size,
    uint32_t  k_len,
    uint32_t  tn,
    uint32_t  tk,
    uint32_t  dma_bytes,
    uint32_t *bytes_out)
{
    if (!w_is_4b) {
        return gb_mul_u32(k_len, tn, bytes_out);
    }
    {
        uint32_t num_ktiles = k_len / tk;
        uint32_t tn_tk = 0u;
        uint32_t w4_kt_bytes;
        uint32_t data_bytes = 0u;
        uint32_t hdr_bytes = 0u;

        if (!gb_mul_u32(tn, tk, &tn_tk)) {
            return false;
        }
        if ((tn_tk & 1u) != 0u) {
            return false;
        }
        w4_kt_bytes = tn_tk >> 1;
        if (!gb_mul_u32(num_ktiles, w4_kt_bytes, &data_bytes)) {
            return false;
        }
        if (group_size != 0u) {
            uint32_t kt_per_grp = (uint32_t)group_size / tk;
            uint32_t num_grps = (num_ktiles + kt_per_grp - 1u) / kt_per_grp;
            uint32_t two_tn = 0u;
            uint32_t grp_hdr_aligned = 0u;

            if (!gb_mul_u32(2u, tn, &two_tn) ||
                !gb_align_up_u32(two_tn, dma_bytes, &grp_hdr_aligned) ||
                !gb_mul_u32(num_grps, grp_hdr_aligned, &hdr_bytes)) {
                return false;
            }
        }
        return gb_add_u32(hdr_bytes, data_bytes, bytes_out);
    }
}

static uint32_t gb_names_section_bytes(uint8_t use_onchip_in)
{
    /* "X"(1), "Y"(1), "gemm"(4) [+ "X_onchip"(8), "stage_in"(8)] */
    uint32_t base = (4u + 1u) + (4u + 1u) + (4u + 4u);
    if (use_onchip_in != 0u) {
        base += (4u + 8u) + (4u + 8u);
    }
    return base;
}

static int gb_validate_and_plan(
    const litenpu_gemm_pkg_spec_t *spec,
    gb_plan_layout_t              *pl)
{
    const litenpu_hw_info_t *hw;
    uint32_t k_unit;
    uint32_t max_k;
    uint32_t n_tiles_m_tiles;
    uint32_t relocs_per_nt_mt;
    uint32_t gemm_relocs;
    uint32_t cursor;
    uint64_t total_dev_bytes;
    uint64_t mem_cap;
    uint32_t i;

    lp_ldi_zero_bytes(pl, sizeof(*pl));

    if (spec == NULL || spec->hw_info == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    hw = spec->hw_info;

    /* Reserved / boolean / flag checks */
    if (spec->reserved0[0] != 0u || spec->reserved0[1] != 0u) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (spec->use_onchip_in > 1u ||
        spec->tile_blocked_out > 1u ||
        spec->asym_w_zp > 1u ||
        spec->has_external_weights > 1u) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if ((spec->flags & (uint8_t)(~GB_FLAGS_KNOWN_MASK)) != 0u) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (spec->m == 0u || spec->k == 0u || spec->n == 0u) {
        return LITENPU_ERR_INVALID_ARG;
    }

    /* Hardware geometry validation */
    pl->tm        = hw->tile_m;
    pl->tn        = hw->tile_n;
    pl->tk        = (hw->tile_k != 0u) ? hw->tile_k : hw->tile_m;
    pl->simd_k    = hw->simd_k;
    pl->lanes_n   = (hw->lanes_n != 0u) ? hw->lanes_n : 1u;
    pl->dma_bytes = (hw->dma_bytes != 0u) ? hw->dma_bytes : 16u;

    if (pl->tm == 0u || pl->tn == 0u || pl->tk == 0u ||
        pl->simd_k == 0u || pl->lanes_n == 0u || pl->dma_bytes == 0u ||
        pl->tm > (uint32_t)LP_HWD_FLAGS_M_VALID_MASK ||
        (pl->tk % pl->simd_k) != 0u ||
        (pl->tn % pl->lanes_n) != 0u ||
        !gb_is_pow2_u32(pl->dma_bytes)) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (hw->onchip_per_core_bytes > (uint64_t)UINT32_MAX) {
        return LITENPU_ERR_INVALID_ARG;
    }
    pl->onchip_arena_bytes = (uint32_t)hw->onchip_per_core_bytes;

    /* Dtype validation */
    if (spec->in_dtype != (uint8_t)LITENPU_DTYPE_INT8 &&
        spec->in_dtype != (uint8_t)LITENPU_DTYPE_UINT8) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (spec->w_dtype != (uint8_t)LITENPU_DTYPE_INT8 &&
        spec->w_dtype != (uint8_t)LITENPU_DTYPE_INT4 &&
        spec->w_dtype != (uint8_t)LITENPU_DTYPE_UINT4) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (spec->out_dtype != (uint8_t)LITENPU_DTYPE_INT8 &&
        spec->out_dtype != (uint8_t)LITENPU_DTYPE_UINT8 &&
        spec->out_dtype != (uint8_t)LITENPU_DTYPE_INT32) {
        return LITENPU_ERR_INVALID_ARG;
    }

    pl->in_dtype   = spec->in_dtype;
    pl->w_dtype    = spec->w_dtype;
    pl->out_dtype  = spec->out_dtype;
    pl->w_is_4b    = (spec->w_dtype == (uint8_t)LITENPU_DTYPE_INT4 ||
                      spec->w_dtype == (uint8_t)LITENPU_DTYPE_UINT4) ? 1u : 0u;
    pl->out_is_i32 = (spec->out_dtype == (uint8_t)LITENPU_DTYPE_INT32) ? 1u : 0u;

    /* Single-GEMM writes directly to external OUTPUT slot 5: tile_blocked_out is forbidden
     * (both by external IO contract and by INT32 output RTL constraint). */
    if (spec->tile_blocked_out != 0u) {
        return LITENPU_ERR_INVALID_ARG;
    }

    /* Hardware capability checks (return LITENPU_ERR_HW_CAPS_MISMATCH) */
    if (pl->w_is_4b != 0u &&
        (hw->feature_mask & (uint32_t)LP_HWD_FEAT_LOWBIT) == 0u) {
        return LITENPU_ERR_HW_CAPS_MISMATCH;
    }
    if (hw->dtype_mask != 0u) {
        uint32_t req_dtypes = (1u << pl->in_dtype) |
                              (1u << pl->w_dtype) |
                              (1u << pl->out_dtype);
        if ((req_dtypes & ~hw->dtype_mask) != 0u) {
            return LITENPU_ERR_HW_CAPS_MISMATCH;
        }
    }

    /* Group quantization checks */
    pl->group_size = spec->group_size;
    pl->grp_win_cfg = 0u;
    k_unit = pl->tk;
    if (pl->group_size != 0u) {
        uint32_t gs = (uint32_t)pl->group_size;
        uint32_t grp_kt_sh;

        if (pl->w_is_4b == 0u) {
            return LITENPU_ERR_INVALID_ARG;
        }
        if (gs != 32u && gs != 64u && gs != 128u) {
            return LITENPU_ERR_INVALID_ARG;
        }
        if (gs < pl->tk || (gs % pl->tk) != 0u || !gb_is_pow2_u32(gs / pl->tk)) {
            return LITENPU_ERR_INVALID_ARG;
        }
        grp_kt_sh = gb_log2_pow2_u32(gs / pl->tk);
        if (grp_kt_sh > (uint32_t)LP_HWD_WINDOW_CFG_GRP_KT_SH_MASK) {
            return LITENPU_ERR_INVALID_ARG;
        }
        pl->grp_win_cfg = lp_hwd_set_window_cfg_grp_kt_sh(0u, grp_kt_sh);
        k_unit = gs;
    }

    /* INT32 vs INT8/UINT8 output parameter consistency */
    if (pl->out_is_i32 != 0u) {
        if (spec->epi_data != NULL || spec->epi_bytes != 0u) {
            return LITENPU_ERR_INVALID_ARG;
        }
        if ((spec->flags & (uint8_t)LITENPU_GEMM_PKG_FLAG_PER_CHANNEL) != 0u) {
            return LITENPU_ERR_INVALID_ARG;
        }
        if (spec->asym_w_zp != 0u && pl->group_size == 0u) {
            return LITENPU_ERR_INVALID_ARG;
        }
        pl->per_channel = 0u;
        pl->reuse_epi = 0u;
    } else {
        pl->per_channel = ((spec->flags & (uint8_t)LITENPU_GEMM_PKG_FLAG_PER_CHANNEL) != 0u)
                              ? 1u : 0u;
        pl->reuse_epi   = ((spec->flags & (uint8_t)LITENPU_GEMM_PKG_FLAG_REUSE_EPI) != 0u)
                              ? 1u : 0u;
        if (spec->epi_data == NULL && spec->epi_bytes != 0u) {
            return LITENPU_ERR_NULL_PTR;
        }
        if (spec->epi_data != NULL && spec->epi_bytes == 0u) {
            return LITENPU_ERR_INVALID_ARG;
        }
    }
    /* For W4A8 GROUP_QUANT, g_wzp_s8 lives inline in the weight group header so
     * flags.asym_w_zp remains 0 per compiler/lowering convention. */
    pl->desc_asym_w_zp = (pl->group_size != 0u) ? 0u : spec->asym_w_zp;

    /* Padded dimensions & OpRecord 16-bit dimension bounds */
    pl->m = spec->m;
    pl->k = spec->k;
    pl->n = spec->n;
    if (!gb_align_up_u32(pl->m, pl->tm, &pl->m_padded) ||
        !gb_align_up_u32(pl->k, k_unit, &pl->k_padded) ||
        !gb_align_up_u32(pl->n, pl->tn, &pl->n_padded)) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (pl->m_padded > 65535u || pl->k_padded > 65535u || pl->n_padded > 65535u) {
        return LITENPU_ERR_INVALID_ARG;
    }
    pl->m_tiles = (pl->m + pl->tm - 1u) / pl->tm;
    pl->n_tiles = pl->n_padded / pl->tn;

    /* K-chunk planning */
    max_k = (spec->max_k_chunk != 0u) ? spec->max_k_chunk : GB_DEFAULT_MAX_K_CHUNK;
    pl->k_step_max = (max_k / k_unit) * k_unit;
    if (pl->k_step_max < k_unit) {
        pl->k_step_max = k_unit;
    }
    pl->k_chunks = (pl->k_padded + pl->k_step_max - 1u) / pl->k_step_max;

    /* Strides & I/O spans */
    pl->out_elem_bytes = (pl->out_is_i32 != 0u) ? 4u : 1u;
    pl->in_row_stride  = pl->k_padded;
    if (!gb_mul_u32(pl->n_padded, pl->out_elem_bytes, &pl->out_row_stride)) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (!gb_mul_u32(pl->m, pl->k, &pl->in_io_bytes)) {
        return LITENPU_ERR_INVALID_ARG;
    }
    {
        uint32_t out_row_logical = 0u;
        if (!gb_mul_u32(pl->n, pl->out_elem_bytes, &out_row_logical) ||
            !gb_mul_u32(pl->m, out_row_logical, &pl->out_io_bytes)) {
            return LITENPU_ERR_INVALID_ARG;
        }
    }
    {
        uint32_t in_raw = 0u;
        uint32_t out_raw = 0u;
        if (!gb_mul_u32(pl->m, pl->in_row_stride, &in_raw) ||
            !gb_align_up_u32(in_raw, (uint32_t)LP_PKG_ALIGNMENT, &pl->in_buf_bytes) ||
            !gb_mul_u32(pl->m, pl->out_row_stride, &out_raw) ||
            !gb_align_up_u32(out_raw, (uint32_t)LP_PKG_ALIGNMENT, &pl->out_buf_bytes)) {
            return LITENPU_ERR_INVALID_ARG;
        }
    }

    /* Weight buffer sizing & validation */
    if (!gb_compute_w_bytes(pl->w_is_4b, pl->group_size, pl->k_padded,
                            pl->tn, pl->tk, pl->dma_bytes, &pl->nt_w_bytes) ||
        !gb_compute_w_bytes(pl->w_is_4b, pl->group_size, pl->k_step_max,
                            pl->tn, pl->tk, pl->dma_bytes, &pl->k_w_step_bytes) ||
        !gb_mul_u32(pl->n_tiles, pl->nt_w_bytes, &pl->total_w_raw_bytes) ||
        !gb_align_up_u32(pl->total_w_raw_bytes, (uint32_t)LP_PKG_ALIGNMENT, &pl->w_slot_bytes)) {
        return LITENPU_ERR_INVALID_ARG;
    }

    if (spec->has_external_weights != 0u) {
        if (spec->weights_data != NULL) {
            return LITENPU_ERR_INVALID_ARG;
        }
        if (spec->weights_bytes != 0u) {
            if (spec->weights_bytes < (size_t)pl->total_w_raw_bytes ||
                spec->weights_bytes > (size_t)UINT32_MAX) {
                return LITENPU_ERR_INVALID_ARG;
            }
            if (!gb_align_up_u32((uint32_t)spec->weights_bytes,
                                 (uint32_t)LP_PKG_ALIGNMENT, &pl->w_slot_bytes)) {
                return LITENPU_ERR_INVALID_ARG;
            }
        }
        pl->const_weights_bytes = 0u;
    } else if (spec->weights_data != NULL) {
        if (spec->weights_bytes < (size_t)pl->total_w_raw_bytes ||
            spec->weights_bytes > (size_t)pl->w_slot_bytes) {
            return LITENPU_ERR_INVALID_ARG;
        }
        pl->const_weights_bytes = pl->w_slot_bytes;
    } else {
        /* NULL inline weights without external flag: metadata-only zeroed weight BO. */
        if (spec->weights_bytes != 0u) {
            if (spec->weights_bytes < (size_t)pl->total_w_raw_bytes ||
                spec->weights_bytes > (size_t)UINT32_MAX) {
                return LITENPU_ERR_INVALID_ARG;
            }
            if (!gb_align_up_u32((uint32_t)spec->weights_bytes,
                                 (uint32_t)LP_PKG_ALIGNMENT, &pl->w_slot_bytes)) {
                return LITENPU_ERR_INVALID_ARG;
            }
        }
        pl->const_weights_bytes = 0u;
    }

    /* Epilogue buffer sizing & validation */
    if (pl->out_is_i32 != 0u) {
        pl->epi_raw_bytes  = 0u;
        pl->epi_slot_bytes = 0u;
    } else {
        /* Hardware epilogue DMA bursts `tile_n * 12` bytes even for per-tensor mode. */
        uint32_t min_epi_recs = (pl->per_channel != 0u) ? pl->n_padded : pl->tn;
        if (!gb_mul_u32(min_epi_recs, (uint32_t)LP_EPILOGUE_RECORD_BYTES, &pl->epi_raw_bytes) ||
            !gb_align_up_u32(pl->epi_raw_bytes, (uint32_t)LP_PKG_ALIGNMENT, &pl->epi_slot_bytes)) {
            return LITENPU_ERR_INVALID_ARG;
        }
        if (spec->epi_data != NULL) {
            uint32_t min_caller_bytes = (pl->per_channel != 0u)
                                            ? (pl->n * (uint32_t)LP_EPILOGUE_RECORD_BYTES)
                                            : (uint32_t)LP_EPILOGUE_RECORD_BYTES;
            if (spec->epi_bytes < (size_t)min_caller_bytes ||
                spec->epi_bytes > (size_t)pl->epi_slot_bytes) {
                return LITENPU_ERR_INVALID_ARG;
            }
        }
    }

    /* Optional ONCHIP input staging (enabled only if requested, supported, aligned, and fits) */
    pl->use_onchip_in = 0u;
    if (spec->use_onchip_in != 0u &&
        (hw->feature_mask & (uint32_t)LP_HWD_FEAT_POINTWISE) != 0u &&
        pl->onchip_arena_bytes >= pl->in_buf_bytes &&
        pl->m <= GB_COPY2D_MAX_STREAM_ROWS &&
        (pl->in_row_stride % pl->dma_bytes) == 0u) {
        pl->use_onchip_in = 1u;
    }
    pl->arena_slot_bytes = (pl->use_onchip_in != 0u) ? pl->in_buf_bytes : 0u;
    pl->total_arena_bytes = (pl->in_buf_bytes > pl->out_buf_bytes)
                                ? pl->in_buf_bytes
                                : pl->out_buf_bytes;

    /* Required feature mask */
    pl->required_features = 0u;
    if (pl->w_is_4b != 0u) {
        pl->required_features |= (uint32_t)LP_HWD_FEAT_LOWBIT;
    }
    if (pl->use_onchip_in != 0u) {
        pl->required_features |= (uint32_t)LP_HWD_FEAT_POINTWISE;
    }

    /* Dynamic device memory capacity check (zero hardcoded board sizes) */
    total_dev_bytes = 0ULL;
    if (!gb_add_u64(total_dev_bytes, (uint64_t)pl->in_buf_bytes, &total_dev_bytes) ||
        !gb_add_u64(total_dev_bytes, (uint64_t)pl->w_slot_bytes, &total_dev_bytes) ||
        !gb_add_u64(total_dev_bytes, (uint64_t)pl->epi_slot_bytes, &total_dev_bytes) ||
        !gb_add_u64(total_dev_bytes, (uint64_t)pl->out_buf_bytes, &total_dev_bytes)) {
        return LITENPU_ERR_NO_MEM;
    }
    mem_cap = (hw->mem_total_bytes != 0ULL) ? hw->mem_total_bytes : hw->vram_bytes;
    if (mem_cap != 0ULL && total_dev_bytes > mem_cap) {
        return LITENPU_ERR_NO_MEM;
    }

    /* Descriptor, relocation, tensor, step, and access counts */
    if (!gb_mul_u32(pl->n_tiles, pl->m_tiles, &n_tiles_m_tiles) ||
        !gb_mul_u32(n_tiles_m_tiles, pl->k_chunks, &pl->gemm_desc_count)) {
        return LITENPU_ERR_BOUNDS;
    }
    pl->template_count = pl->gemm_desc_count + ((pl->use_onchip_in != 0u) ? 1u : 0u);
    if (pl->template_count == 0u || pl->template_count > (uint32_t)LP_MAX_TEMPLATES) {
        return LITENPU_ERR_BOUNDS;
    }
    if ((uint64_t)pl->gemm_desc_count * (uint64_t)LP_HWD_BYTES > (uint64_t)LP_MAX_TEMPLATE_BYTES ||
        (uint64_t)pl->template_count * (uint64_t)LP_HWD_BYTES > (uint64_t)LP_MAX_TEMPLATES_BYTES) {
        return LITENPU_ERR_BOUNDS;
    }

    /* Per (nt, mt): each K-chunk has IN_BASE + WEIGHT_BASE (2 relocs), and the final
     * K-chunk adds OUT_BASE (+ EPI_BASE when out_dtype != INT32). */
    relocs_per_nt_mt = (pl->k_chunks * 2u) + ((pl->out_is_i32 != 0u) ? 1u : 2u);
    if (!gb_mul_u32(n_tiles_m_tiles, relocs_per_nt_mt, &gemm_relocs)) {
        return LITENPU_ERR_BOUNDS;
    }
    pl->reloc_count = gemm_relocs + ((pl->use_onchip_in != 0u) ? 2u : 0u);
    if (pl->reloc_count > (uint32_t)LP_MAX_RELOCS) {
        return LITENPU_ERR_BOUNDS;
    }

    pl->tensor_count = (pl->use_onchip_in != 0u) ? 3u : 2u;
    pl->step_count   = (pl->use_onchip_in != 0u) ? 2u : 1u;
    pl->name_count   = (pl->use_onchip_in != 0u) ? 5u : 3u;
    /* Access entries:
     *   [optional stage_in]: READ slot 0, WRITE slot 4 (2)
     *   gemm: READ in_slot, READ slot 1, [READ slot 2 if !out_is_i32], WRITE slot 5 (3 or 4) */
    pl->access_count = ((pl->use_onchip_in != 0u) ? 2u : 0u) +
                       ((pl->out_is_i32 != 0u) ? 3u : 4u);

    /* LCP2 CONSTANTS internal layout (all offsets/sizes 64B-aligned) */
    pl->lcp_weights_off     = (uint32_t)LP_CONSTANTS_HEADER_BYTES;
    pl->lcp_weights_size    = pl->const_weights_bytes;
    if (!gb_add_u32(pl->lcp_weights_off, pl->lcp_weights_size, &pl->lcp_epi_off)) {
        return LITENPU_ERR_BOUNDS;
    }
    pl->lcp_epi_size        = pl->epi_slot_bytes;
    if (!gb_add_u32(pl->lcp_epi_off, pl->lcp_epi_size, &pl->lcp_params_off)) {
        return LITENPU_ERR_BOUNDS;
    }
    pl->lcp_aux_off         = pl->lcp_params_off;
    pl->lcp_op_records_off  = pl->lcp_aux_off;
    pl->lcp_op_records_size = pl->step_count * (uint32_t)LP_OP_RECORD_BYTES;
    if (!gb_add_u32(pl->lcp_op_records_off, pl->lcp_op_records_size, &pl->lcp_io_records_off)) {
        return LITENPU_ERR_BOUNDS;
    }
    pl->lcp_io_records_size = 2u * (uint32_t)LP_V6_IO_RECORD_BYTES;
    if (!gb_add_u32(pl->lcp_io_records_off, pl->lcp_io_records_size, &pl->constants_size)) {
        return LITENPU_ERR_BOUNDS;
    }
    if (pl->constants_size > (uint32_t)LP_MAX_CONSTANTS_BYTES) {
        return LITENPU_ERR_BOUNDS;
    }

    /* Section sizes */
    pl->sec_size[0] = (uint32_t)LP_PLAN_HEADER_BYTES;
    pl->sec_size[1] = pl->tensor_count * (uint32_t)LP_TENSOR_DESC_BYTES;
    pl->sec_size[2] = (pl->step_count * (uint32_t)LP_STEP_BYTES) +
                      (pl->access_count * (uint32_t)LP_ACCESS_BYTES);
    pl->sec_size[3] = GB_BUFFER_COUNT * (uint32_t)LP_BUFFER_SLOT_BYTES;
    pl->sec_size[4] = pl->template_count * (uint32_t)LP_HWD_BYTES;
    pl->sec_size[5] = pl->reloc_count * (uint32_t)LP_RELOC_BYTES;
    pl->sec_size[6] = gb_names_section_bytes(pl->use_onchip_in);
    pl->sec_size[7] = pl->constants_size;

    /* 64B-aligned section placement right after 128B header + 8 * 32B directory = 384B */
    cursor = (uint32_t)LP_PKG_V6_HEADER_BYTES +
             (GB_SECTION_COUNT * (uint32_t)LP_SECTION_ENTRY_BYTES);
    for (i = 0u; i < GB_SECTION_COUNT; ++i) {
        uint32_t aligned_off = 0u;
        uint32_t next_cur = 0u;
        if (!gb_align_up_u32(cursor, (uint32_t)LP_PKG_ALIGNMENT, &aligned_off) ||
            !gb_add_u32(aligned_off, pl->sec_size[i], &next_cur)) {
            return LITENPU_ERR_BOUNDS;
        }
        pl->sec_off[i] = aligned_off;
        cursor = next_cur;
    }
    if (!gb_align_up_u32(cursor, (uint32_t)LP_PKG_ALIGNMENT, &pl->total_pkg_bytes)) {
        return LITENPU_ERR_BOUNDS;
    }
    return LITENPU_OK;
}

/* Section Writers ------------------------------------------------------------------------------ */

static void gb_write_geometry(uint8_t *dst, const gb_plan_layout_t *pl)
{
    lp_hw_geometry_t geom;
    lp_ldi_zero_bytes(&geom, sizeof(geom));
    geom.tile_m             = pl->tm;
    geom.tile_n             = pl->tn;
    geom.tile_k             = pl->tk;
    geom.simd_k             = pl->simd_k;
    geom.lanes_n            = pl->lanes_n;
    geom.dma_bus_width      = pl->dma_bytes * 8u;
    geom.onchip_arena_bytes = pl->onchip_arena_bytes;
    geom.reserved           = 0u;
    geom.hash               = lp_hw_geometry_compute_hash(&geom);

    gb_wr32(dst + LP_HW_GEOMETRY_OFFSET_TILE_M,             geom.tile_m);
    gb_wr32(dst + LP_HW_GEOMETRY_OFFSET_TILE_N,             geom.tile_n);
    gb_wr32(dst + LP_HW_GEOMETRY_OFFSET_TILE_K,             geom.tile_k);
    gb_wr32(dst + LP_HW_GEOMETRY_OFFSET_SIMD_K,             geom.simd_k);
    gb_wr32(dst + LP_HW_GEOMETRY_OFFSET_LANES_N,            geom.lanes_n);
    gb_wr32(dst + LP_HW_GEOMETRY_OFFSET_DMA_BUS_WIDTH,      geom.dma_bus_width);
    gb_wr32(dst + LP_HW_GEOMETRY_OFFSET_ONCHIP_ARENA_BYTES, geom.onchip_arena_bytes);
    gb_wr32(dst + LP_HW_GEOMETRY_OFFSET_RESERVED,           0u);
    gb_wr64(dst + LP_HW_GEOMETRY_OFFSET_HASH,               geom.hash);
}

static void gb_write_exec_plan(uint8_t *sec, const gb_plan_layout_t *pl)
{
    uint64_t workspace_bytes = (uint64_t)pl->in_buf_bytes + (uint64_t)pl->out_buf_bytes;
    uint64_t total_onchip    = (pl->use_onchip_in != 0u) ? (uint64_t)pl->in_buf_bytes : 0ULL;

    gb_wr32(sec + LP_PLAN_HEADER_OFFSET_SCHEMA_VERSION,      (uint32_t)LP_PLAN_SCHEMA_VERSION);
    gb_wr32(sec + LP_PLAN_HEADER_OFFSET_FLAGS,               0u);
    gb_wr32(sec + LP_PLAN_HEADER_OFFSET_TENSOR_COUNT,        pl->tensor_count);
    gb_wr32(sec + LP_PLAN_HEADER_OFFSET_STEP_COUNT,          pl->step_count);
    gb_wr32(sec + LP_PLAN_HEADER_OFFSET_BUFFER_COUNT,        GB_BUFFER_COUNT);
    gb_wr32(sec + LP_PLAN_HEADER_OFFSET_TEMPLATE_COUNT,      pl->template_count);
    gb_wr32(sec + LP_PLAN_HEADER_OFFSET_RELOC_COUNT,         pl->reloc_count);
    gb_wr32(sec + LP_PLAN_HEADER_OFFSET_NAME_COUNT,          pl->name_count);
    gb_wr32(sec + LP_PLAN_HEADER_OFFSET_WAITS_COUNT,         0u);
    gb_wr32(sec + LP_PLAN_HEADER_OFFSET_ACCESS_COUNT,        pl->access_count);
    gb_wr32(sec + LP_PLAN_HEADER_OFFSET_STAGE_COUNT,         0u);
    gb_wr32(sec + LP_PLAN_HEADER_OFFSET_NUM_IO,              2u);
    gb_wr16(sec + LP_PLAN_HEADER_OFFSET_TENSOR_SECTION_ID,   (uint16_t)LP_SECTION_ID_TENSORS);
    gb_wr16(sec + LP_PLAN_HEADER_OFFSET_STEP_SECTION_ID,     (uint16_t)LP_SECTION_ID_STEPS);
    gb_wr16(sec + LP_PLAN_HEADER_OFFSET_BUFFER_SECTION_ID,   (uint16_t)LP_SECTION_ID_BUFFERS);
    gb_wr16(sec + LP_PLAN_HEADER_OFFSET_TEMPLATE_SECTION_ID, (uint16_t)LP_SECTION_ID_TEMPLATES);
    gb_wr16(sec + LP_PLAN_HEADER_OFFSET_RELOC_SECTION_ID,    (uint16_t)LP_SECTION_ID_RELOCS);
    gb_wr16(sec + LP_PLAN_HEADER_OFFSET_NAME_SECTION_ID,     (uint16_t)LP_SECTION_ID_NAMES);
    gb_wr16(sec + LP_PLAN_HEADER_OFFSET_CONSTANT_SECTION_ID, (uint16_t)LP_SECTION_ID_CONSTANTS);
    gb_wr16(sec + LP_PLAN_HEADER_OFFSET_EXEC_PLAN_SECTION_ID,(uint16_t)LP_SECTION_ID_EXEC_PLAN);
    gb_wr32(sec + LP_PLAN_HEADER_OFFSET_NUM_INPUTS,          1u);
    gb_wr32(sec + LP_PLAN_HEADER_OFFSET_NUM_OUTPUTS,         1u);
    gb_wr64(sec + LP_PLAN_HEADER_OFFSET_TOTAL_ARENA_BYTES,   (uint64_t)pl->total_arena_bytes);
    gb_wr64(sec + LP_PLAN_HEADER_OFFSET_TOTAL_ONCHIP_BYTES,  total_onchip);
    gb_wr64(sec + LP_PLAN_HEADER_OFFSET_CONSTANT_BYTES,      (uint64_t)pl->constants_size);
    gb_wr64(sec + LP_PLAN_HEADER_OFFSET_WORKSPACE_BYTES,     workspace_bytes);
    gb_wr32(sec + LP_PLAN_HEADER_OFFSET_MAX_PIPE_DEPTH,      0u);
    gb_wr32(sec + LP_PLAN_HEADER_OFFSET_TILE_COUNT_TOTAL,    pl->template_count);
    gb_wr32(sec + LP_PLAN_HEADER_OFFSET_DIAGNOSTICS_FLAGS,   0u);
    gb_wr32(sec + LP_PLAN_HEADER_OFFSET_SOURCE_OP_COUNT,     0u);
    gb_wr64(sec + LP_PLAN_HEADER_OFFSET_RESERVED,            0ULL);
}

static void gb_write_tensor_2d(
    uint8_t  *dst,
    uint8_t   dtype,
    uint8_t   layout_kind,
    uint32_t  rows,
    uint32_t  cols,
    uint32_t  elem_bytes,
    uint32_t  row_stride_bytes,
    uint16_t  buf_slot,
    uint32_t  span_len,
    uint16_t  name_ref)
{
    uint8_t *sp0 = dst + LP_TENSOR_DESC_OFFSET_SPANS;

    gb_wr64(dst + LP_TENSOR_DESC_OFFSET_ADDR,             0ULL);
    gb_wr32(dst + LP_TENSOR_DESC_OFFSET_OFFSET_BYTES,     0u);
    gb_wr32(dst + LP_TENSOR_DESC_OFFSET_ROW_STRIDE_BYTES, row_stride_bytes);
    gb_wr32(dst + LP_TENSOR_DESC_OFFSET_VALID_M,          rows);
    gb_wr32(dst + LP_TENSOR_DESC_OFFSET_VALID_N,          cols);
    gb_wr32(dst + LP_TENSOR_DESC_OFFSET_VALID_K,          0u);
    dst[LP_TENSOR_DESC_OFFSET_DTYPE]       = dtype;
    dst[LP_TENSOR_DESC_OFFSET_LAYOUT_KIND] = layout_kind;
    dst[LP_TENSOR_DESC_OFFSET_NDIM]        = 2u;
    dst[LP_TENSOR_DESC_OFFSET_SPAN_COUNT]  = 1u;

    /* QuantDesc: LP_QUANT_NONE (0), all quant fields zeroed */
    dst[LP_TENSOR_DESC_OFFSET_QUANT + LP_QUANT_DESC_OFFSET_MODE] =
        (uint8_t)LP_QUANT_NONE;

    gb_wr32(dst + LP_TENSOR_DESC_OFFSET_FLAGS,           0u);
    gb_wr16(dst + LP_TENSOR_DESC_OFFSET_SOURCE_OP_INDEX, (uint16_t)LP_SOURCE_OP_INDEX_NONE);
    gb_wr16(dst + LP_TENSOR_DESC_OFFSET_NAME_REF,        name_ref);

    /* Dims: [rows, cols]; elem_strides: dense logical [cols, 1]; byte_strides: [row_stride_bytes, elem_bytes] */
    gb_wr32(dst + LP_TENSOR_DESC_OFFSET_DIMS + 0u,         rows);
    gb_wr32(dst + LP_TENSOR_DESC_OFFSET_DIMS + 4u,         cols);
    gb_wr32(dst + LP_TENSOR_DESC_OFFSET_ELEM_STRIDES + 0u, cols);
    gb_wr32(dst + LP_TENSOR_DESC_OFFSET_ELEM_STRIDES + 4u, 1u);
    gb_wr32(dst + LP_TENSOR_DESC_OFFSET_BYTE_STRIDES + 0u, row_stride_bytes);
    gb_wr32(dst + LP_TENSOR_DESC_OFFSET_BYTE_STRIDES + 4u, elem_bytes);

    /* MemorySpan[0] */
    gb_wr16(sp0 + LP_MEMORY_SPAN_OFFSET_BUFFER_SLOT, buf_slot);
    gb_wr16(sp0 + LP_MEMORY_SPAN_OFFSET_FLAGS,       0u);
    gb_wr32(sp0 + LP_MEMORY_SPAN_OFFSET_BYTE_OFFSET, 0u);
    gb_wr32(sp0 + LP_MEMORY_SPAN_OFFSET_BYTE_LEN,    span_len);
    gb_wr32(sp0 + LP_MEMORY_SPAN_OFFSET_RESERVED,    0u);
}

static void gb_write_tensors(uint8_t *sec, const gb_plan_layout_t *pl)
{
    uint8_t in_layout  = (pl->in_row_stride > pl->k)
                             ? (uint8_t)LP_LAYOUT_PADDED_ROW
                             : (uint8_t)LP_LAYOUT_RAW;
    uint8_t out_layout = (pl->out_row_stride > (pl->n * pl->out_elem_bytes))
                             ? (uint8_t)LP_LAYOUT_PADDED_ROW
                             : (uint8_t)LP_LAYOUT_RAW;

    /* Tensor 0: X (slot 0, RAW or PADDED_ROW) */
    gb_write_tensor_2d(sec + 0u * (size_t)LP_TENSOR_DESC_BYTES,
                       pl->in_dtype, in_layout,
                       pl->m, pl->k, 1u, pl->in_row_stride,
                       0u, pl->in_buf_bytes, 0u);
    /* Tensor 1: Y (slot 5, RAW or PADDED_ROW) */
    gb_write_tensor_2d(sec + 1u * (size_t)LP_TENSOR_DESC_BYTES,
                       pl->out_dtype, out_layout,
                       pl->m, pl->n, pl->out_elem_bytes, pl->out_row_stride,
                       5u, pl->out_buf_bytes, 1u);
    /* Optional Tensor 2: X_onchip (slot 4, ONCHIP) */
    if (pl->use_onchip_in != 0u) {
        gb_write_tensor_2d(sec + 2u * (size_t)LP_TENSOR_DESC_BYTES,
                           pl->in_dtype, (uint8_t)LP_LAYOUT_ONCHIP,
                           pl->m, pl->k_padded, 1u, pl->in_row_stride,
                           4u, pl->in_buf_bytes, 3u);
    }
}

static void gb_write_buffers(uint8_t *sec, const gb_plan_layout_t *pl)
{
    static const uint8_t k_owner_classes[GB_BUFFER_COUNT] = {
        (uint8_t)LP_BUF_OWNER_INPUT,
        (uint8_t)LP_BUF_OWNER_WEIGHTS,
        (uint8_t)LP_BUF_OWNER_CONSTANT,
        (uint8_t)LP_BUF_OWNER_CONSTANT,
        (uint8_t)LP_BUF_OWNER_ARENA,
        (uint8_t)LP_BUF_OWNER_OUTPUT
    };
    uint64_t sizes[GB_BUFFER_COUNT];
    uint32_t i;

    sizes[0] = (uint64_t)pl->in_buf_bytes;
    sizes[1] = (uint64_t)pl->w_slot_bytes;
    sizes[2] = (uint64_t)pl->epi_slot_bytes;
    sizes[3] = (uint64_t)pl->constants_size;
    sizes[4] = (uint64_t)pl->arena_slot_bytes;
    sizes[5] = (uint64_t)pl->out_buf_bytes;

    for (i = 0u; i < GB_BUFFER_COUNT; ++i) {
        uint8_t *p = sec + (size_t)i * (size_t)LP_BUFFER_SLOT_BYTES;
        gb_wr16(p + LP_BUFFER_SLOT_OFFSET_SLOT,        (uint16_t)i);
        gb_wr16(p + LP_BUFFER_SLOT_OFFSET_FLAGS,       0u);
        p[LP_BUFFER_SLOT_OFFSET_OWNER_CLASS] = k_owner_classes[i];
        p[LP_BUFFER_SLOT_OFFSET_COPIES]      = 1u;
        gb_wr16(p + LP_BUFFER_SLOT_OFFSET_RESERVED0,   0u);
        gb_wr64(p + LP_BUFFER_SLOT_OFFSET_SIZE,        sizes[i]);
        gb_wr32(p + LP_BUFFER_SLOT_OFFSET_ALIGNMENT,   (uint32_t)LP_PKG_ALIGNMENT);
        gb_wr32(p + LP_BUFFER_SLOT_OFFSET_RESERVED1,   0u);
    }
}

static void gb_write_access(
    uint8_t  *dst,
    uint16_t  slot,
    uint8_t   mode,
    uint32_t  byte_offset,
    uint32_t  byte_len)
{
    gb_wr16(dst + LP_ACCESS_OFFSET_BUFFER_SLOT, slot);
    dst[LP_ACCESS_OFFSET_MODE]  = mode;
    dst[LP_ACCESS_OFFSET_FLAGS] = 0u;
    gb_wr32(dst + LP_ACCESS_OFFSET_BYTE_OFFSET, byte_offset);
    gb_wr32(dst + LP_ACCESS_OFFSET_BYTE_LEN,    byte_len);
    gb_wr32(dst + LP_ACCESS_OFFSET_RESERVED,    0u);
}

static void gb_write_step(
    uint8_t  *dst,
    uint8_t   engine_id,
    uint16_t  name_ref,
    uint32_t  access_offset,
    uint32_t  access_count,
    uint32_t  payload_offset,
    uint32_t  template_offset,
    uint32_t  template_size)
{
    dst[LP_STEP_OFFSET_KIND]         = (uint8_t)LP_STEP_COMPUTE_HW;
    dst[LP_STEP_OFFSET_ENGINE_ID]    = engine_id;
    dst[LP_STEP_OFFSET_FLAGS]        = 0u;
    dst[LP_STEP_OFFSET_PAYLOAD_KIND] = (uint8_t)LP_PAYLOAD_NONE;
    gb_wr16(dst + LP_STEP_OFFSET_SOURCE_OP_INDEX, (uint16_t)LP_SOURCE_OP_INDEX_NONE);
    gb_wr16(dst + LP_STEP_OFFSET_NAME_REF,        name_ref);
    gb_wr32(dst + LP_STEP_OFFSET_WAITS_OFFSET,    0u);
    gb_wr32(dst + LP_STEP_OFFSET_WAITS_COUNT,     0u);
    gb_wr32(dst + LP_STEP_OFFSET_ACCESS_OFFSET,   access_offset);
    gb_wr32(dst + LP_STEP_OFFSET_ACCESS_COUNT,    access_count);
    gb_wr32(dst + LP_STEP_OFFSET_PAYLOAD_OFFSET,  payload_offset);
    gb_wr32(dst + LP_STEP_OFFSET_PAYLOAD_SIZE,    (uint32_t)LP_OP_RECORD_BYTES);
    gb_wr32(dst + LP_STEP_OFFSET_TEMPLATE_OFFSET, template_offset);
    gb_wr32(dst + LP_STEP_OFFSET_TEMPLATE_SIZE,   template_size);
    /* tile_loop (12B) + reserved (4B) stay zeroed */
}

static void gb_write_steps(uint8_t *sec, const gb_plan_layout_t *pl)
{
    uint8_t *acc_base = sec + (size_t)pl->step_count * (size_t)LP_STEP_BYTES;
    uint32_t step_idx = 0u;
    uint32_t acc_idx  = 0u;
    uint32_t tmpl_off = 0u;
    uint16_t gemm_in_slot = (pl->use_onchip_in != 0u) ? 4u : 0u;
    uint32_t gemm_acc_start;
    uint32_t gemm_acc_count;

    if (pl->use_onchip_in != 0u) {
        gb_write_access(acc_base + (size_t)acc_idx * (size_t)LP_ACCESS_BYTES,
                        0u, (uint8_t)LP_ACCESS_READ, 0u, pl->in_buf_bytes);
        acc_idx += 1u;
        gb_write_access(acc_base + (size_t)acc_idx * (size_t)LP_ACCESS_BYTES,
                        4u, (uint8_t)LP_ACCESS_WRITE, 0u, pl->in_buf_bytes);
        acc_idx += 1u;

        gb_write_step(sec + (size_t)step_idx * (size_t)LP_STEP_BYTES,
                      (uint8_t)LP_ENGINE_DMA2D,
                      4u, /* "stage_in" */
                      0u, 2u,
                      pl->lcp_op_records_off + step_idx * (uint32_t)LP_OP_RECORD_BYTES,
                      tmpl_off, (uint32_t)LP_HWD_BYTES);
        step_idx += 1u;
        tmpl_off += (uint32_t)LP_HWD_BYTES;
    }

    gemm_acc_start = acc_idx;
    gb_write_access(acc_base + (size_t)acc_idx * (size_t)LP_ACCESS_BYTES,
                    gemm_in_slot, (uint8_t)LP_ACCESS_READ, 0u, pl->in_buf_bytes);
    acc_idx += 1u;
    gb_write_access(acc_base + (size_t)acc_idx * (size_t)LP_ACCESS_BYTES,
                    1u, (uint8_t)LP_ACCESS_READ, 0u, pl->w_slot_bytes);
    acc_idx += 1u;
    if (pl->out_is_i32 == 0u) {
        gb_write_access(acc_base + (size_t)acc_idx * (size_t)LP_ACCESS_BYTES,
                        2u, (uint8_t)LP_ACCESS_READ, 0u, pl->epi_slot_bytes);
        acc_idx += 1u;
    }
    gb_write_access(acc_base + (size_t)acc_idx * (size_t)LP_ACCESS_BYTES,
                    5u, (uint8_t)LP_ACCESS_WRITE, 0u, pl->out_buf_bytes);
    acc_idx += 1u;
    gemm_acc_count = acc_idx - gemm_acc_start;

    gb_write_step(sec + (size_t)step_idx * (size_t)LP_STEP_BYTES,
                  (uint8_t)LP_ENGINE_TILE,
                  2u, /* "gemm" */
                  gemm_acc_start, gemm_acc_count,
                  pl->lcp_op_records_off + step_idx * (uint32_t)LP_OP_RECORD_BYTES,
                  tmpl_off, pl->gemm_desc_count * (uint32_t)LP_HWD_BYTES);
}

static void gb_write_reloc32(
    uint8_t  *relocs_sec,
    uint32_t *reloc_idx,
    uint32_t  desc_byte_off,
    uint32_t  field_off,
    uint16_t  bo_slot,
    uint32_t  bo_byte_off)
{
    uint8_t *p = relocs_sec + (size_t)(*reloc_idx) * (size_t)LP_RELOC_BYTES;
    gb_wr32(p + LP_RELOC_OFFSET_TEMPLATE_BYTE_OFFSET, desc_byte_off + field_off);
    gb_wr16(p + LP_RELOC_OFFSET_BO_SLOT,              bo_slot);
    /* bytes 6..7 reserved padding stay zeroed */
    gb_wr32(p + LP_RELOC_OFFSET_BO_BYTE_OFFSET,       bo_byte_off);
    p[LP_RELOC_OFFSET_WIDTH] = (uint8_t)LP_RELOC_WIDTH_32;
    p[LP_RELOC_OFFSET_KIND]  = (uint8_t)LP_RELOC_KIND_BASE_PLUS_OFFSET;
    gb_wr16(p + LP_RELOC_OFFSET_FLAGS,                0u);
    *reloc_idx += 1u;
}

static void gb_write_templates_and_relocs(
    uint8_t                       *tmpl_sec,
    uint8_t                       *relocs_sec,
    const litenpu_gemm_pkg_spec_t *spec,
    const gb_plan_layout_t        *pl)
{
    uint32_t desc_idx  = 0u;
    uint32_t reloc_idx = 0u;
    uint32_t words[LP_HWD_FIELD_COUNT];
    uint32_t base_flags;
    uint32_t quant_base;
    uint32_t act_mt_step;
    uint32_t out_mt_step;
    uint32_t out_nt_step;
    uint32_t epi_nt_step;
    uint8_t  in_space;
    uint16_t in_slot;
    uint32_t nt;

    /* Step 0 (optional): contiguous COPY_2D staging slot 0 (INPUT) -> slot 4 (ONCHIP) */
    if (pl->use_onchip_in != 0u) {
        uint32_t desc_off = desc_idx * (uint32_t)LP_HWD_BYTES;
        lp_hwd_words_zero(words);
        words[LP_HWD_FIELD_FLAGS_WORD] =
            lp_hwd_set_flags_op_mode(0u, (uint32_t)LP_HWD_OP_MODE_DMA_2D_OP);
        words[LP_HWD_FIELD_IN_ROW_STRIDE_WORD]  = pl->in_row_stride;
        words[LP_HWD_FIELD_OUT_ROW_STRIDE_WORD] = pl->in_row_stride;
        words[LP_HWD_FIELD_K_LEN_WORD]          = pl->in_row_stride;
        words[LP_HWD_FIELD_SPATIAL_CFG_WORD] =
            lp_hwd_set_spatial_cfg_lo16(0u, pl->m);
        words[LP_HWD_FIELD_WINDOW_CFG_WORD] =
            lp_hwd_set_window_cfg_aux(0u, (uint32_t)LP_HWD_DMA_SUBMODE_COPY_2D);
        words[LP_HWD_FIELD_ADDR_SPACE_CFG_WORD] = lp_hwd_pack_addr_space_cfg(
            (uint8_t)LP_HWD_SPACE_INPUT,
            0u, 0u,
            (uint8_t)LP_HWD_SPACE_ONCHIP,
            0u, 0u, 0u, 0u,
            (uint8_t)LP_HWD_DESC_OPCODE_TILE);
        lp_hwd_desc_pack(words, tmpl_sec + (size_t)desc_off);

        gb_write_reloc32(relocs_sec, &reloc_idx, desc_off,
                         (uint32_t)LP_HWD_FIELD_IN_BASE_OFFSET, 0u, 0u);
        gb_write_reloc32(relocs_sec, &reloc_idx, desc_off,
                         (uint32_t)LP_HWD_FIELD_OUT_BASE_OFFSET, 4u, 0u);
        desc_idx += 1u;
    }

    /* GEMM descriptor base words */
    base_flags = 0u;
    base_flags = lp_hwd_set_flags_per_channel(base_flags, pl->per_channel);
    base_flags = lp_hwd_set_flags_op_mode(base_flags, (uint32_t)LP_HWD_OP_MODE_GEMM);
    base_flags = lp_hwd_set_flags_in_dtype(base_flags, pl->in_dtype);
    base_flags = lp_hwd_set_flags_w_dtype(base_flags, pl->w_dtype);
    base_flags = lp_hwd_set_flags_out_dtype(base_flags, pl->out_dtype);
    base_flags = lp_hwd_set_flags_asym_w_zp(base_flags, pl->desc_asym_w_zp);
    base_flags = lp_hwd_set_flags_modifier(base_flags, (pl->group_size != 0u) ? 1u : 0u);

    quant_base = 0u;
    if (pl->out_is_i32 == 0u) {
        quant_base = lp_hwd_set_quant_cfg_out_zp(quant_base, (uint32_t)spec->out_zp & 0xFFu);
        quant_base = lp_hwd_set_quant_cfg_clamp_min(
            quant_base, gb_pack_clamp_byte(spec->clamp_min, pl->out_dtype));
        quant_base = lp_hwd_set_quant_cfg_clamp_max(
            quant_base, gb_pack_clamp_byte(spec->clamp_max, pl->out_dtype));
    }

    act_mt_step = pl->tm * pl->in_row_stride;
    out_mt_step = pl->tm * pl->out_row_stride;
    out_nt_step = pl->tn * pl->out_elem_bytes;
    epi_nt_step = (pl->out_is_i32 != 0u || pl->per_channel == 0u)
                      ? 0u
                      : (pl->tn * (uint32_t)LP_EPILOGUE_RECORD_BYTES);

    in_space = (pl->use_onchip_in != 0u)
                   ? (uint8_t)LP_HWD_SPACE_ONCHIP
                   : (uint8_t)LP_HWD_SPACE_INPUT;
    in_slot  = (pl->use_onchip_in != 0u) ? 4u : 0u;

    /* Emit N-tile -> M-tile -> K-chunk GEMM descriptors */
    {
        bool     epi_cached = false;
        uint32_t cached_epi_off = 0u;

        for (nt = 0u; nt < pl->n_tiles; ++nt) {
            uint32_t w_nt   = nt * pl->nt_w_bytes;
            uint32_t epi_nt = (pl->out_is_i32 != 0u) ? 0u : (nt * epi_nt_step);
            uint32_t mt;

            for (mt = 0u; mt < pl->m_tiles; ++mt) {
                uint32_t rem_m  = pl->m - (mt * pl->tm);
                uint32_t m_val  = (rem_m > pl->tm) ? pl->tm : rem_m;
                uint32_t in_m   = mt * act_mt_step;
                uint32_t out_mn = (mt * out_mt_step) + (nt * out_nt_step);
                uint32_t k_off  = 0u;
                uint32_t kw_off = 0u;

                while (k_off < pl->k_padded) {
                    uint32_t k_rem    = pl->k_padded - k_off;
                    uint32_t k_chunk  = (k_rem > pl->k_step_max) ? pl->k_step_max : k_rem;
                    bool     is_init  = (k_off == 0u);
                    bool     is_out   = (k_off + k_chunk >= pl->k_padded);
                    uint32_t d_flags  = base_flags;
                    uint32_t q_word   = quant_base;
                    uint32_t desc_off = desc_idx * (uint32_t)LP_HWD_BYTES;

                    d_flags = lp_hwd_set_flags_accum_init(d_flags, is_init ? 1u : 0u);
                    d_flags = lp_hwd_set_flags_accum_out(d_flags, is_out ? 1u : 0u);
                    d_flags = lp_hwd_set_flags_m_valid(d_flags, m_val);

                    if (is_out && pl->out_is_i32 == 0u) {
                        if (pl->reuse_epi != 0u && epi_cached && cached_epi_off == epi_nt) {
                            q_word = lp_hwd_set_quant_cfg_reuse_epi(q_word, 1u);
                        }
                        epi_cached = true;
                        cached_epi_off = epi_nt;
                    }

                    lp_hwd_words_zero(words);
                    words[LP_HWD_FIELD_FLAGS_WORD]          = d_flags;
                    words[LP_HWD_FIELD_IN_ROW_STRIDE_WORD]  = pl->in_row_stride;
                    words[LP_HWD_FIELD_OUT_ROW_STRIDE_WORD] = pl->out_row_stride;
                    words[LP_HWD_FIELD_K_LEN_WORD]          = k_chunk;
                    words[LP_HWD_FIELD_QUANT_CFG_WORD]      = q_word;
                    words[LP_HWD_FIELD_WINDOW_CFG_WORD]     = pl->grp_win_cfg;
                    words[LP_HWD_FIELD_ADDR_SPACE_CFG_WORD] = lp_hwd_pack_addr_space_cfg(
                        in_space,
                        (uint8_t)LP_HWD_SPACE_WEIGHTS,
                        (is_out && pl->out_is_i32 == 0u) ? (uint8_t)LP_HWD_SPACE_LUT : 0u,
                        is_out ? (uint8_t)LP_HWD_SPACE_OUTPUT : 0u,
                        0u, 0u, 0u, 0u,
                        (uint8_t)LP_HWD_DESC_OPCODE_TILE);
                    lp_hwd_desc_pack(words, tmpl_sec + (size_t)desc_off);

                    gb_write_reloc32(relocs_sec, &reloc_idx, desc_off,
                                     (uint32_t)LP_HWD_FIELD_IN_BASE_OFFSET,
                                     in_slot, in_m + k_off);
                    gb_write_reloc32(relocs_sec, &reloc_idx, desc_off,
                                     (uint32_t)LP_HWD_FIELD_WEIGHT_BASE_OFFSET,
                                     1u, w_nt + kw_off);
                    if (is_out) {
                        if (pl->out_is_i32 == 0u) {
                            gb_write_reloc32(relocs_sec, &reloc_idx, desc_off,
                                             (uint32_t)LP_HWD_FIELD_EPI_BASE_OFFSET,
                                             2u, epi_nt);
                        }
                        gb_write_reloc32(relocs_sec, &reloc_idx, desc_off,
                                         (uint32_t)LP_HWD_FIELD_OUT_BASE_OFFSET,
                                         5u, out_mn);
                    }

                    desc_idx += 1u;
                    k_off  += k_chunk;
                    kw_off += pl->k_w_step_bytes;
                }
            }
        }
    }
}

static uint8_t *gb_write_name_entry(uint8_t *dst, const char *s, uint32_t len)
{
    uint32_t i;
    gb_wr32(dst, len);
    dst += 4u;
    for (i = 0u; i < len; ++i) {
        dst[i] = (uint8_t)s[i];
    }
    return dst + len;
}

static void gb_write_names(uint8_t *sec, const gb_plan_layout_t *pl)
{
    uint8_t *p = sec;
    p = gb_write_name_entry(p, "X", 1u);
    p = gb_write_name_entry(p, "Y", 1u);
    p = gb_write_name_entry(p, "gemm", 4u);
    if (pl->use_onchip_in != 0u) {
        p = gb_write_name_entry(p, "X_onchip", 8u);
        p = gb_write_name_entry(p, "stage_in", 8u);
    }
}

static void gb_write_io_record(
    uint8_t    *dst,
    uint8_t     direction,
    uint8_t     dtype,
    int8_t      zp,
    uint32_t    dim0,
    uint32_t    dim1,
    uint32_t    byte_size,
    uint32_t    row_stride_bytes,
    const char *name,
    uint32_t    name_len)
{
    uint32_t i;
    dst[LP_V6_IO_RECORD_OFFSET_DIRECTION] = direction;
    dst[LP_V6_IO_RECORD_OFFSET_DTYPE]     = dtype;
    dst[LP_V6_IO_RECORD_OFFSET_ZP]        = (uint8_t)zp;
    dst[LP_V6_IO_RECORD_OFFSET_NDIM]      = 2u;
    gb_wr32(dst + LP_V6_IO_RECORD_OFFSET_ARENA_OFFSET,     0u);
    gb_wr32(dst + LP_V6_IO_RECORD_OFFSET_BYTE_SIZE,        byte_size);
    gb_wr32(dst + LP_V6_IO_RECORD_OFFSET_ROW_STRIDE_BYTES, row_stride_bytes);
    gb_wr32(dst + LP_V6_IO_RECORD_OFFSET_SCALE,            GB_FLOAT32_ONE_BITS);
    gb_wr32(dst + LP_V6_IO_RECORD_OFFSET_SHAPE0,           dim0);
    gb_wr32(dst + LP_V6_IO_RECORD_OFFSET_SHAPE1,           dim1);
    gb_wr32(dst + LP_V6_IO_RECORD_OFFSET_SHAPE2,           1u);
    gb_wr32(dst + LP_V6_IO_RECORD_OFFSET_SHAPE3,           1u);
    for (i = 0u; i < name_len && i < (uint32_t)LP_V6_IO_RECORD_NAME_BYTES; ++i) {
        dst[LP_V6_IO_RECORD_OFFSET_NAME + i] = (uint8_t)name[i];
    }
    dst[LP_V6_IO_RECORD_OFFSET_LAYOUT]       = (uint8_t)LITENPU_IO_LAYOUT_RAW;
    dst[LP_V6_IO_RECORD_OFFSET_PREPACK_KIND] = (uint8_t)LITENPU_IO_PREPACK_NONE;
}

static void gb_write_constants(
    uint8_t                       *sec,
    const litenpu_gemm_pkg_spec_t *spec,
    const gb_plan_layout_t        *pl)
{
    uint32_t op_idx = 0u;

    /* 1. 64-byte LCP2 header */
    gb_wr32(sec + LP_CONSTANTS_HEADER_OFFSET_MAGIC,             (uint32_t)LP_CONSTANTS_MAGIC);
    gb_wr32(sec + LP_CONSTANTS_HEADER_OFFSET_VERSION,           (uint32_t)LP_CONSTANTS_VERSION);
    gb_wr32(sec + LP_CONSTANTS_HEADER_OFFSET_RECORD_COUNT,      pl->step_count);
    gb_wr32(sec + LP_CONSTANTS_HEADER_OFFSET_WEIGHTS_OFFSET,    pl->lcp_weights_off);
    gb_wr32(sec + LP_CONSTANTS_HEADER_OFFSET_WEIGHTS_SIZE,      pl->lcp_weights_size);
    gb_wr32(sec + LP_CONSTANTS_HEADER_OFFSET_EPILOGUE_OFFSET,   pl->lcp_epi_off);
    gb_wr32(sec + LP_CONSTANTS_HEADER_OFFSET_EPILOGUE_SIZE,     pl->lcp_epi_size);
    gb_wr32(sec + LP_CONSTANTS_HEADER_OFFSET_PARAMS_OFFSET,     pl->lcp_params_off);
    gb_wr32(sec + LP_CONSTANTS_HEADER_OFFSET_PARAMS_SIZE,       0u);
    gb_wr32(sec + LP_CONSTANTS_HEADER_OFFSET_AUX_OFFSET,        pl->lcp_aux_off);
    gb_wr32(sec + LP_CONSTANTS_HEADER_OFFSET_AUX_SIZE,          0u);
    gb_wr32(sec + LP_CONSTANTS_HEADER_OFFSET_OP_RECORDS_OFFSET, pl->lcp_op_records_off);
    gb_wr32(sec + LP_CONSTANTS_HEADER_OFFSET_OP_RECORDS_SIZE,   pl->lcp_op_records_size);
    gb_wr32(sec + LP_CONSTANTS_HEADER_OFFSET_IO_RECORDS_OFFSET, pl->lcp_io_records_off);
    gb_wr32(sec + LP_CONSTANTS_HEADER_OFFSET_IO_RECORDS_SIZE,   pl->lcp_io_records_size);
    gb_wr32(sec + LP_CONSTANTS_HEADER_OFFSET_TOTAL_SIZE,        pl->constants_size);

    /* 2. Inline packed weights (when present) */
    if (pl->lcp_weights_size > 0u && spec->weights_data != NULL) {
        gb_memcpy(sec + pl->lcp_weights_off,
                  (const uint8_t *)spec->weights_data,
                  spec->weights_bytes);
    }

    /* 3. Epilogue records (for INT8/UINT8 output only) */
    if (pl->lcp_epi_size > 0u) {
        uint8_t *epi_dst = sec + pl->lcp_epi_off;
        if (spec->epi_data != NULL) {
            gb_memcpy(epi_dst, (const uint8_t *)spec->epi_data, spec->epi_bytes);
        } else {
            /* Default identity epilogue: effective_bias=0, mult=1, rshift=0, w_zp=0 */
            uint32_t n_recs = (pl->per_channel != 0u) ? pl->n_padded : pl->tn;
            uint32_t r;
            for (r = 0u; r < n_recs; ++r) {
                uint8_t *ep = epi_dst + (size_t)r * (size_t)LP_EPILOGUE_RECORD_BYTES;
                gb_wr32(ep + LP_EPILOGUE_RECORD_OFFSET_EFFECTIVE_BIAS, 0u);
                gb_wr32(ep + LP_EPILOGUE_RECORD_OFFSET_MULT,           1u);
                ep[LP_EPILOGUE_RECORD_OFFSET_RSHIFT] = 0u;
                ep[LP_EPILOGUE_RECORD_OFFSET_W_ZP]   = 0u;
            }
        }
    }

    /* 4. OpRecords */
    if (pl->use_onchip_in != 0u) {
        uint8_t *rec = sec + pl->lcp_op_records_off +
                       (size_t)op_idx * (size_t)LP_OP_RECORD_BYTES;
        uint16_t out_dt_enc = (uint16_t)((uint16_t)pl->in_dtype |
                                         (uint16_t)LP_LAYER_SPACE_OUT_ONCHIP);
        gb_wr32(rec + LP_OP_RECORD_OFFSET_MAGIC,       (uint32_t)LP_OP_RECORD_MAGIC);
        gb_wr16(rec + LP_OP_RECORD_OFFSET_VERSION,     (uint16_t)LP_OP_RECORD_VERSION);
        rec[LP_OP_RECORD_OFFSET_OP_TYPE]  = (uint8_t)LP_OP_TYPE_SLICE;
        rec[LP_OP_RECORD_OFFSET_ACT_TYPE] = 0u;
        rec[LP_OP_RECORD_OFFSET_IN_DTYPE] = pl->in_dtype;
        rec[LP_OP_RECORD_OFFSET_W_DTYPE]  = pl->in_dtype;
        gb_wr16(rec + LP_OP_RECORD_OFFSET_OUT_DTYPE,   out_dt_enc);
        gb_wr16(rec + LP_OP_RECORD_OFFSET_LAYER_FLAGS, (uint16_t)LP_LAYER_FLAG_HW_ACCELERATED);
        gb_wr16(rec + LP_OP_RECORD_OFFSET_IN_H,        (uint16_t)pl->m);
        gb_wr16(rec + LP_OP_RECORD_OFFSET_IN_W,        1u);
        gb_wr16(rec + LP_OP_RECORD_OFFSET_IN_C,        (uint16_t)pl->in_row_stride);
        gb_wr16(rec + LP_OP_RECORD_OFFSET_OUT_H,       (uint16_t)pl->m);
        gb_wr16(rec + LP_OP_RECORD_OFFSET_OUT_W,       1u);
        gb_wr16(rec + LP_OP_RECORD_OFFSET_OUT_C,       (uint16_t)pl->in_row_stride);
        gb_wr16(rec + LP_OP_RECORD_OFFSET_M_PADDED,    (uint16_t)pl->m_padded);
        gb_wr16(rec + LP_OP_RECORD_OFFSET_N_PADDED,    (uint16_t)pl->in_row_stride);
        gb_wr16(rec + LP_OP_RECORD_OFFSET_K_PADDED,    (uint16_t)pl->in_row_stride);
        gb_wr16(rec + LP_OP_RECORD_OFFSET_INPUT_SLOT,  0u);
        gb_wr16(rec + LP_OP_RECORD_OFFSET_INPUT2_SLOT, (uint16_t)LP_OP_RECORD_SLOT_NONE);
        gb_wr16(rec + LP_OP_RECORD_OFFSET_OUTPUT_SLOT, 4u);
        gb_wr16(rec + LP_OP_RECORD_OFFSET_WEIGHT_SLOT, 1u);
        gb_wr16(rec + LP_OP_RECORD_OFFSET_EPILOGUE_SLOT, 2u);
        op_idx += 1u;
    }

    {
        uint8_t *rec = sec + pl->lcp_op_records_off +
                       (size_t)op_idx * (size_t)LP_OP_RECORD_BYTES;
        uint16_t layer_flags = (uint16_t)LP_LAYER_FLAG_HW_ACCELERATED;
        uint16_t out_dt_enc  = (uint16_t)pl->out_dtype;
        int16_t  cmin16      = (pl->out_is_i32 != 0u) ? 0 : (int16_t)spec->clamp_min;
        int16_t  cmax16      = (pl->out_is_i32 != 0u) ? 0 : (int16_t)spec->clamp_max;
        uint8_t  out_zp8     = (pl->out_is_i32 != 0u) ? 0u : (uint8_t)(spec->out_zp & 0xFF);

        if (pl->per_channel != 0u) {
            layer_flags |= (uint16_t)LP_LAYER_FLAG_PER_CHANNEL_REQ;
        }
        if (pl->in_row_stride != pl->k) {
            layer_flags |= (uint16_t)LP_LAYER_FLAG_STRIDED_IN;
        }
        if (pl->n_padded != pl->n) {
            layer_flags |= (uint16_t)LP_LAYER_FLAG_STRIDED_OUT;
        }
        if (pl->desc_asym_w_zp != 0u) {
            layer_flags |= (uint16_t)LP_LAYER_FLAG_ASYM_WEIGHT_ZP;
        }
        if (pl->group_size != 0u) {
            layer_flags |= (uint16_t)LP_LAYER_FLAG_GROUP_QUANT;
        }
        if (pl->use_onchip_in != 0u) {
            out_dt_enc |= (uint16_t)LP_LAYER_SPACE_IN_ONCHIP;
        }

        gb_wr32(rec + LP_OP_RECORD_OFFSET_MAGIC,       (uint32_t)LP_OP_RECORD_MAGIC);
        gb_wr16(rec + LP_OP_RECORD_OFFSET_VERSION,     (uint16_t)LP_OP_RECORD_VERSION);
        rec[LP_OP_RECORD_OFFSET_OP_TYPE]  = (uint8_t)LP_OP_TYPE_GEMM;
        rec[LP_OP_RECORD_OFFSET_ACT_TYPE] = 0u;
        rec[LP_OP_RECORD_OFFSET_IN_DTYPE] = pl->in_dtype;
        rec[LP_OP_RECORD_OFFSET_W_DTYPE]  = pl->w_dtype;
        gb_wr16(rec + LP_OP_RECORD_OFFSET_OUT_DTYPE,   out_dt_enc);
        gb_wr16(rec + LP_OP_RECORD_OFFSET_LAYER_FLAGS, layer_flags);
        gb_wr16(rec + LP_OP_RECORD_OFFSET_IN_H,        (uint16_t)pl->m);
        gb_wr16(rec + LP_OP_RECORD_OFFSET_IN_W,        1u);
        gb_wr16(rec + LP_OP_RECORD_OFFSET_IN_C,        (uint16_t)pl->k);
        gb_wr16(rec + LP_OP_RECORD_OFFSET_OUT_H,       (uint16_t)pl->m);
        gb_wr16(rec + LP_OP_RECORD_OFFSET_OUT_W,       1u);
        gb_wr16(rec + LP_OP_RECORD_OFFSET_OUT_C,       (uint16_t)pl->n);
        gb_wr16(rec + LP_OP_RECORD_OFFSET_M_PADDED,    (uint16_t)pl->m_padded);
        gb_wr16(rec + LP_OP_RECORD_OFFSET_N_PADDED,    (uint16_t)pl->n_padded);
        gb_wr16(rec + LP_OP_RECORD_OFFSET_K_PADDED,    (uint16_t)pl->k_padded);
        gb_wr16(rec + LP_OP_RECORD_OFFSET_INPUT_SLOT,  (pl->use_onchip_in != 0u) ? 4u : 0u);
        gb_wr16(rec + LP_OP_RECORD_OFFSET_INPUT2_SLOT, (uint16_t)LP_OP_RECORD_SLOT_NONE);
        gb_wr16(rec + LP_OP_RECORD_OFFSET_OUTPUT_SLOT, 5u);
        gb_wr16(rec + LP_OP_RECORD_OFFSET_WEIGHT_SLOT, 1u);
        gb_wr16(rec + LP_OP_RECORD_OFFSET_EPILOGUE_SLOT, 2u);
        gb_wr16(rec + LP_OP_RECORD_OFFSET_CLAMP_MIN,   (uint16_t)cmin16);
        gb_wr16(rec + LP_OP_RECORD_OFFSET_CLAMP_MAX,   (uint16_t)cmax16);
        rec[LP_OP_RECORD_OFFSET_IN_ZP]  = 0u;
        rec[LP_OP_RECORD_OFFSET_OUT_ZP] = out_zp8;
        if (pl->group_size != 0u) {
            rec[LP_OP_RECORD_OFFSET_PARAM1] = (uint8_t)(gb_log2_pow2_u32(pl->group_size) & 0x0Fu);
        }
    }

    /* 5. V6IoRecords: [0]=X (INPUT), [1]=Y (OUTPUT).
     * V6IoRecord.row_stride_bytes records the logical host row byte width;
     * TensorDesc.row_stride_bytes records the device padded row stride. */
    gb_write_io_record(sec + pl->lcp_io_records_off + 0u * (size_t)LP_V6_IO_RECORD_BYTES,
                       (uint8_t)LITENPU_IO_DIR_INPUT,
                       pl->in_dtype, 0,
                       pl->m, pl->k,
                       pl->in_io_bytes, pl->k,
                       "X", 1u);
    gb_write_io_record(sec + pl->lcp_io_records_off + 1u * (size_t)LP_V6_IO_RECORD_BYTES,
                       (uint8_t)LITENPU_IO_DIR_OUTPUT,
                       pl->out_dtype,
                       (pl->out_is_i32 != 0u) ? 0 : (int8_t)(spec->out_zp & 0xFF),
                       pl->m, pl->n,
                       pl->out_io_bytes, pl->n * pl->out_elem_bytes,
                       "Y", 1u);
}

/* Public API Implementations ------------------------------------------------------------------- */

LITENPU_API void litenpu_gemm_pkg_spec_init_default(litenpu_gemm_pkg_spec_t *spec)
{
    if (spec == NULL) {
        return;
    }
    lp_ldi_zero_bytes(spec, sizeof(*spec));
    spec->in_dtype  = (uint8_t)LITENPU_DTYPE_INT8;
    spec->w_dtype   = (uint8_t)LITENPU_DTYPE_INT8;
    spec->out_dtype = (uint8_t)LITENPU_DTYPE_INT32;
    spec->clamp_min = -128;
    spec->clamp_max = 127;
}

LITENPU_API int litenpu_gemm_build_pkg(
    const litenpu_gemm_pkg_spec_t *spec,
    void                          *out_buf,
    size_t                         out_cap,
    size_t                        *out_size_required)
{
    static const uint16_t k_sec_ids[GB_SECTION_COUNT] = {
        (uint16_t)LP_SECTION_ID_EXEC_PLAN,
        (uint16_t)LP_SECTION_ID_TENSORS,
        (uint16_t)LP_SECTION_ID_STEPS,
        (uint16_t)LP_SECTION_ID_BUFFERS,
        (uint16_t)LP_SECTION_ID_TEMPLATES,
        (uint16_t)LP_SECTION_ID_RELOCS,
        (uint16_t)LP_SECTION_ID_NAMES,
        (uint16_t)LP_SECTION_ID_CONSTANTS
    };
    static const uint16_t k_sec_flags[GB_SECTION_COUNT] = {
        (uint16_t)LP_SECTION_FLAG_REQUIRED,
        (uint16_t)LP_SECTION_FLAG_REQUIRED,
        (uint16_t)LP_SECTION_FLAG_REQUIRED,
        (uint16_t)LP_SECTION_FLAG_REQUIRED,
        (uint16_t)LP_SECTION_FLAG_REQUIRED,
        (uint16_t)LP_SECTION_FLAG_REQUIRED,
        0u,
        (uint16_t)LP_SECTION_FLAG_REQUIRED
    };

    gb_plan_layout_t pl;
    uint8_t         *out;
    uint32_t         i;
    uint32_t         payload_crc;
    int              rc;

    if (out_size_required != NULL) {
        *out_size_required = 0u;
    }
    if (spec == NULL || spec->hw_info == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (out_buf == NULL && out_size_required == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }

    rc = gb_validate_and_plan(spec, &pl);
    if (rc != LITENPU_OK) {
        return rc;
    }

    if (out_size_required != NULL) {
        *out_size_required = (size_t)pl.total_pkg_bytes;
    }
    if (out_buf == NULL || out_cap == 0u) {
        return LITENPU_OK;
    }
    if (out_cap < (size_t)pl.total_pkg_bytes) {
        return LITENPU_ERR_BOUNDS;
    }

    out = (uint8_t *)out_buf;
    lp_ldi_zero_bytes(out, (size_t)pl.total_pkg_bytes);

    /* Emit all 8 sections */
    gb_write_exec_plan(out + pl.sec_off[0], &pl);
    gb_write_tensors(out + pl.sec_off[1], &pl);
    gb_write_steps(out + pl.sec_off[2], &pl);
    gb_write_buffers(out + pl.sec_off[3], &pl);
    gb_write_templates_and_relocs(out + pl.sec_off[4], out + pl.sec_off[5], spec, &pl);
    gb_write_names(out + pl.sec_off[6], &pl);
    gb_write_constants(out + pl.sec_off[7], spec, &pl);

    /* Emit 8-entry Section Directory (at byte 128) */
    for (i = 0u; i < GB_SECTION_COUNT; ++i) {
        uint8_t *ep = out + LP_PKG_V6_HEADER_BYTES +
                      (size_t)i * (size_t)LP_SECTION_ENTRY_BYTES;
        const uint8_t *sec_ptr = out + pl.sec_off[i];
        uint32_t sec_crc  = gb_crc32(sec_ptr, (size_t)pl.sec_size[i]);
        uint64_t sec_hash = gb_fnv1a64(sec_ptr, (size_t)pl.sec_size[i]);

        gb_wr16(ep + LP_SECTION_ENTRY_OFFSET_SECTION_ID, k_sec_ids[i]);
        gb_wr16(ep + LP_SECTION_ENTRY_OFFSET_FLAGS,      k_sec_flags[i]);
        gb_wr32(ep + LP_SECTION_ENTRY_OFFSET_OFFSET,     pl.sec_off[i]);
        gb_wr32(ep + LP_SECTION_ENTRY_OFFSET_SIZE,       pl.sec_size[i]);
        gb_wr32(ep + LP_SECTION_ENTRY_OFFSET_ALIGNMENT,  (uint32_t)LP_PKG_ALIGNMENT);
        gb_wr32(ep + LP_SECTION_ENTRY_OFFSET_CRC32,      sec_crc);
        gb_wr32(ep + LP_SECTION_ENTRY_OFFSET_RESERVED,   0u);
        gb_wr64(ep + LP_SECTION_ENTRY_OFFSET_HASH,       sec_hash);
    }

    /* Emit 128-byte v6 Package Header */
    payload_crc = gb_crc32(out + LP_PKG_V6_HEADER_BYTES,
                           (size_t)(pl.total_pkg_bytes - (uint32_t)LP_PKG_V6_HEADER_BYTES));
    gb_wr32(out + LP_PKG_V6_HEADER_OFFSET_MAGIC,                (uint32_t)LP_PKG_V6_MAGIC);
    gb_wr32(out + LP_PKG_V6_HEADER_OFFSET_ABI_VERSION,          (uint32_t)LP_PKG_V6_ABI_VERSION);
    gb_wr32(out + LP_PKG_V6_HEADER_OFFSET_HEADER_SIZE,          (uint32_t)LP_PKG_V6_HEADER_BYTES);
    gb_wr32(out + LP_PKG_V6_HEADER_OFFSET_TOTAL_SIZE,           pl.total_pkg_bytes);
    gb_wr32(out + LP_PKG_V6_HEADER_OFFSET_SECTION_COUNT,        GB_SECTION_COUNT);
    gb_wr32(out + LP_PKG_V6_HEADER_OFFSET_FLAGS,                0u);
    gb_wr32(out + LP_PKG_V6_HEADER_OFFSET_REQUIRED_FEATURES,    pl.required_features);
    gb_wr32(out + LP_PKG_V6_HEADER_OFFSET_PAYLOAD_CRC32,        payload_crc);
    gb_write_geometry(out + LP_PKG_V6_HEADER_OFFSET_HW_GEOMETRY, &pl);
    gb_wr32(out + LP_PKG_V6_HEADER_OFFSET_DIRECTORY_OFFSET,     (uint32_t)LP_PKG_V6_HEADER_BYTES);
    gb_wr32(out + LP_PKG_V6_HEADER_OFFSET_DIRECTORY_ENTRY_SIZE, (uint32_t)LP_SECTION_ENTRY_BYTES);

    return LITENPU_OK;
}
