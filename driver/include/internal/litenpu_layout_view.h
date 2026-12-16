/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Private internal view/helper declarations for the canonical layout primitives
 * (`driver/common/litenpu_layout.c` and its approved helper implementation module
 * `driver/common/litenpu_layout_view.c`). Not public API: no `lp_layout_*` primitive
 * is declared here, and this header is declaration-only (no function bodies or
 * static-inline implementations).
 */

#ifndef LITENPU_DRV_LAYOUT_VIEW_H
#define LITENPU_DRV_LAYOUT_VIEW_H

#include "litenpu_types.h"
#include "litenpu_package.h"
#include "litenpu_layout.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Dtype & Descriptor Validation Helpers -------------------------------------------------------- */

typedef struct {
    uint8_t bits;
    uint8_t elem_bytes;     /* 0 for packed 4-bit */
    uint8_t packed4;
    uint8_t is_signed;
    uint8_t is_int;
    uint8_t is_float;
} lp_dtype_info_t;

/* Canonical View Model ------------------------------------------------------------------------- */

typedef struct {
    uint32_t ndim;
    uint32_t dims[LP_MAX_DIMS];
    uint32_t valid[LP_MAX_DIMS];
    uint8_t  dtype;
    uint8_t  layout_kind;
    uint8_t  bits;
    uint8_t  elem_bytes;
    uint8_t  is_signed;
    uint8_t  is_int;
    uint8_t  is_float;
    uint8_t  packed4;
    uint8_t  custom_strides;
    uint8_t  has_row_padding;
    uint32_t row_stride_bytes;
    uint32_t row_padding_logical_bytes;
    uint64_t count;
    uint64_t offset_bytes;
    uint64_t byte_strides[LP_MAX_DIMS];
} lp_lview_t;

/* Helper Function Declarations ----------------------------------------------------------------- */

uint16_t lp_ld16(const uint8_t *p);
uint32_t lp_ld32(const uint8_t *p);
void lp_st16(uint8_t *p, uint16_t v);
void lp_st32(uint8_t *p, uint32_t v);
int lp_dtype_lookup(uint8_t dtype, lp_dtype_info_t *info);
int lp_quant_group_valid(uint32_t group_size);
int lp_desc_check_fields(
    const lp_tensor_desc_t *desc,
    uint32_t                constants_bytes,
    int                     check_constants);
int lp_quant_check_desc(const lp_quant_desc_t *quant);
int lp_prod_dims(
    const uint32_t *dims,
    uint32_t        start,
    uint32_t        ndim,
    uint64_t       *out);
int lp_view_build(
    const lp_tensor_desc_t *desc,
    lp_lview_t             *view);
int lp_view_require_layout(lp_lview_t *view);
int lp_view_coords_from_linear(
    const lp_lview_t *view,
    uint64_t          linear,
    uint32_t          coords[LP_MAX_DIMS]);
int lp_view_offset_coords(
    const lp_lview_t *view,
    const uint32_t    coords[LP_MAX_DIMS],
    uint64_t         *byte_off,
    uint32_t         *nibble_sel);
int lp_view_clear_packed(
    const lp_lview_t *view,
    uint8_t          *base);
int lp_view_read_int(
    const lp_lview_t *view,
    const uint8_t    *base,
    const uint32_t    coords[LP_MAX_DIMS],
    int64_t          *out);
int lp_view_write_int(
    const lp_lview_t *view,
    uint8_t          *base,
    const uint32_t    coords[LP_MAX_DIMS],
    int64_t           val);
int lp_view_write_zero(
    const lp_lview_t *view,
    uint8_t          *base,
    const uint32_t    coords[LP_MAX_DIMS]);
int lp_view_copy_elem(
    const lp_lview_t *sv,
    const uint8_t    *sb,
    const uint32_t    sc[LP_MAX_DIMS],
    const lp_lview_t *dv,
    uint8_t          *db,
    const uint32_t    dc[LP_MAX_DIMS]);
int lp_view_coords_equal(
    const lp_lview_t *a,
    const lp_lview_t *b);
int lp_view_encode_pad_bytes(
    const lp_lview_t *view,
    int32_t           pad_value,
    uint8_t           out[4],
    uint32_t         *out_len);
int lp_fill_row_padding(
    const lp_lview_t *view,
    uint8_t          *base,
    int32_t           pad_value);

#ifdef __cplusplus
}
#endif

#endif /* LITENPU_DRV_LAYOUT_VIEW_H */
