/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Private cross-file helpers shared between `driver/common/litenpu_plan_loader.c`
 * and its diagnostic-pass sibling module. Not part of the public driver API.
 */

#ifndef LITENPU_DRV_PLAN_LOADER_INTERNAL_H
#define LITENPU_DRV_PLAN_LOADER_INTERNAL_H

#include "litenpu_plan_loader.h"
#include "litenpu_hw_desc_contract_gen.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Frozen dtype codes from the shared closed `litenpu_dtype_t` / descriptor contract. */
enum {
    LP_LD_DTYPE_INT8  = LP_HWD_DTYPE_INT8,
    LP_LD_DTYPE_UINT8 = LP_HWD_DTYPE_UINT8,
    LP_LD_DTYPE_INT16 = LP_HWD_DTYPE_INT16,
    LP_LD_DTYPE_INT32 = LP_HWD_DTYPE_INT32,
    LP_LD_DTYPE_INT4  = LP_HWD_DTYPE_INT4,
    LP_LD_DTYPE_UINT4 = LP_HWD_DTYPE_UINT4,
    LP_LD_DTYPE_FP16  = LP_HWD_DTYPE_FP16,
    LP_LD_DTYPE_BF16  = LP_HWD_DTYPE_BF16,
    LP_LD_DTYPE_FP32  = LP_HWD_DTYPE_FP32
};

typedef struct {
    uint16_t section_id;
    uint16_t flags;
    uint32_t offset;
    uint32_t size;
    uint32_t alignment;
    uint32_t crc32;
    uint32_t reserved;
    uint64_t hash;
} lp_ld_section_t;

/* Unaligned little-endian / hash helpers shared with the diagnostic pass. */
uint16_t lp_ld_rd16(const uint8_t *p);
uint32_t lp_ld_rd32(const uint8_t *p);
uint32_t lp_ld_crc32(const uint8_t *data, size_t len);
uint64_t lp_ld_fnv1a64(const uint8_t *data, size_t len);
int      lp_ld_validate_utf8(const uint8_t *s, uint32_t len);

/* Shared diagnostics / section / tensor-quant helpers. */
int lp_ld_fail(
    lp_load_diag_t *d,
    int             code,
    uint16_t        section_id,
    uint32_t        step_index,
    uint32_t        tile_index,
    uint32_t        field_offset,
    uint64_t        expected,
    uint64_t        actual);

void lp_ld_unpack_section(const uint8_t *ep, lp_ld_section_t *s);

const uint8_t *lp_ld_locate_section(
    const uint8_t         *pkg,
    const lp_ld_section_t *sections,
    uint32_t               section_count,
    uint16_t               section_id,
    uint32_t              *size_out,
    uint32_t              *offset_out);

uint64_t lp_ld_buffer_size(const uint8_t *buffers_raw, uint32_t slot);
uint32_t lp_ld_access_copy_index(const lp_access_t *access);

int lp_ld_check_tensor_quant(
    const lp_tensor_desc_t *t,
    uint32_t                tp_off,
    uint32_t                constants_size,
    lp_load_diag_t         *d);

/* Generated descriptor evaluator bridge shared by validator + diagnostic pass. */

static inline int lp_ld_map_hwd_eval_failure(
    int      eval_rc,
    uint32_t required_features,
    uint32_t available_features)
{
    if (eval_rc == LP_HWD_RULE_OK) {
        return LITENPU_OK;
    }
    if (eval_rc == LP_HWD_RULE_ERR_EACCES) {
        return LITENPU_ERR_ARENA_TOO_SMALL;
    }
    if ((required_features & ~available_features) != 0u) {
        return LITENPU_ERR_HW_CAPS_MISMATCH;
    }
    return LITENPU_ERR_BAD_PACKAGE;
}

static inline int lp_ld_eval_desc_full_ctx(
    const uint8_t                      *desc,
    const lp_plan_validation_context_t *ctx,
    lp_hwd_eval_result_t               *res_out,
    int                                *eval_rc_out)
{
    uint32_t                words[LP_HWD_FIELD_COUNT];
    lp_hwd_eval_inputs_t    in;
    lp_hwd_eval_result_t    local_res;
    lp_hwd_eval_result_t   *res = (res_out != NULL) ? res_out : &local_res;
    int                     rc;

    lp_hwd_desc_unpack(desc, words);
    in.tile_m       = ctx->hw_geometry.tile_m;
    in.tile_n       = ctx->hw_geometry.tile_n;
    in.tile_k       = ctx->hw_geometry.tile_k;
    in.simd_k       = ctx->hw_geometry.simd_k;
    in.lanes_n      = ctx->hw_geometry.lanes_n;
    in.dma_bytes    = ctx->hw_geometry.dma_bus_width / 8u;
    in.feature_mask = ctx->available_features;
    in.dtype_mask   = ctx->dtype_mask;
    in.onchip_bytes = ctx->onchip_bytes;
    rc = lp_hwd_eval_desc_ex(words, &in, res, LP_HWD_EVAL_FLAG_CHECK_CONFIG);
    if (eval_rc_out != NULL) {
        *eval_rc_out = rc;
    }
    return lp_ld_map_hwd_eval_failure(rc, res->required_features,
                                      ctx->available_features);
}

/* Diagnostic pass mirroring frozen Phase 3A validator order (legacy structural wrapper). */
int lp_ld_diag_pass(
    const uint8_t          *pkg,
    uint32_t                pkg_bytes,
    const lp_hw_geometry_t *expected_geometry,
    uint32_t                available_features,
    lp_load_diag_t         *d);

/* Context-aware diagnostic pass (mirrors lp_plan_validate_v6_package_ctx). */
int lp_ld_diag_pass_ctx(
    const uint8_t                      *pkg,
    uint32_t                            pkg_bytes,
    const lp_plan_validation_context_t *ctx,
    lp_load_diag_t                     *d);

#ifdef __cplusplus
}
#endif

#endif /* LITENPU_DRV_PLAN_LOADER_INTERNAL_H */
