/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Approved freestanding implementation module for the private layout view/helper
 * layer declared by `litenpu_layout_view.h` (canonical descriptor validation,
 * view construction, coordinate/address/element helpers and row-padding fill).
 * Public `lp_layout_*` primitive definitions live solely in the approved
 * primitive modules `litenpu_layout.c` and `litenpu_layout_f32.c`.
 */

#include "litenpu_types.h"

#include "litenpu_package.h"
#include "litenpu_layout.h"
#include "litenpu_layout_view.h"

uint16_t lp_ld16(const uint8_t *p)
{
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

uint32_t lp_ld32(const uint8_t *p)
{
    return (uint32_t)p[0] |
           ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

void lp_st16(uint8_t *p, uint16_t v)
{
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
}

void lp_st32(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

int lp_dtype_lookup(uint8_t dtype, lp_dtype_info_t *info)
{
    if (info == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    info->bits       = 0u;
    info->elem_bytes = 0u;
    info->packed4    = 0u;
    info->is_signed  = 0u;
    info->is_int     = 0u;
    info->is_float   = 0u;
    switch (dtype) {
    case LITENPU_DTYPE_INT8:
        info->bits = 8u; info->elem_bytes = 1u; info->is_signed = 1u; info->is_int = 1u;
        return LITENPU_OK;
    case LITENPU_DTYPE_UINT8:
        info->bits = 8u; info->elem_bytes = 1u; info->is_int = 1u;
        return LITENPU_OK;
    case LITENPU_DTYPE_INT16:
        info->bits = 16u; info->elem_bytes = 2u; info->is_signed = 1u; info->is_int = 1u;
        return LITENPU_OK;
    case LITENPU_DTYPE_INT32:
        info->bits = 32u; info->elem_bytes = 4u; info->is_signed = 1u; info->is_int = 1u;
        return LITENPU_OK;
    case LITENPU_DTYPE_INT4:
        info->bits = 4u; info->packed4 = 1u; info->is_signed = 1u; info->is_int = 1u;
        return LITENPU_OK;
    case LITENPU_DTYPE_UINT4:
        info->bits = 4u; info->packed4 = 1u; info->is_int = 1u;
        return LITENPU_OK;
    case LITENPU_DTYPE_FP16:
    case LITENPU_DTYPE_BF16:
        info->bits = 16u; info->elem_bytes = 2u; info->is_float = 1u;
        return LITENPU_OK;
    case LITENPU_DTYPE_FP32:
        info->bits = 32u; info->elem_bytes = 4u; info->is_float = 1u;
        return LITENPU_OK;
    default:
        return LITENPU_ERR_UNSUPPORTED_DTYPE;
    }
}

int lp_quant_group_valid(uint32_t group_size)
{
    return group_size == 16u || group_size == 32u ||
           group_size == 64u || group_size == 128u;
}

int lp_desc_check_fields(
    const lp_tensor_desc_t *desc,
    uint32_t                constants_bytes,
    int                     check_constants)
{
    lp_dtype_info_t dt;
    uint32_t        i;
    int             rc;

    if (desc == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    rc = lp_dtype_lookup(desc->dtype, &dt);
    if (rc != LITENPU_OK) {
        return rc;
    }
    if (desc->layout_kind > (uint8_t)LP_LAYOUT_ONCHIP) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if (desc->ndim > (uint8_t)LP_MAX_DIMS) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if (desc->span_count > (uint8_t)LP_MAX_SPANS) {
        return LITENPU_ERR_BAD_PLAN;
    }
    for (i = 0u; i < (uint32_t)desc->span_count; ++i) {
        if (desc->spans[i].reserved != 0u) {
            return LITENPU_ERR_BAD_PLAN;
        }
    }
    if (desc->quant.reserved0 != 0u) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if (desc->quant.mode > (uint8_t)LP_QUANT_GROUP_SYM) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if (desc->quant.group_size != 0u && !lp_quant_group_valid(desc->quant.group_size)) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if (desc->quant.mode == (uint8_t)LP_QUANT_GROUP_SYM &&
        desc->quant.group_size == 0u) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if (check_constants != 0) {
        uint64_t end;
        if (desc->quant.scale_count > 0u) {
            end = (uint64_t)desc->quant.scale_ref +
                  (uint64_t)desc->quant.scale_count * 4ULL;
            if (end > (uint64_t)constants_bytes) {
                return LITENPU_ERR_BAD_PLAN;
            }
        } else if (desc->quant.scale_ref > constants_bytes) {
            return LITENPU_ERR_BAD_PLAN;
        }
        if (desc->quant.group_scale_ref > constants_bytes ||
            desc->quant.zp_ref > constants_bytes) {
            return LITENPU_ERR_BAD_PLAN;
        }
    }
    return LITENPU_OK;
}

int lp_quant_check_desc(const lp_quant_desc_t *quant)
{
    if (quant == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (quant->reserved0 != 0u) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if (quant->mode > (uint8_t)LP_QUANT_GROUP_SYM) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if (quant->group_size != 0u && !lp_quant_group_valid(quant->group_size)) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if (quant->mode == (uint8_t)LP_QUANT_GROUP_SYM &&
        quant->group_size == 0u) {
        return LITENPU_ERR_BAD_PLAN;
    }
    return LITENPU_OK;
}

int lp_prod_dims(
    const uint32_t *dims,
    uint32_t        start,
    uint32_t        ndim,
    uint64_t       *out)
{
    uint64_t p = 1ULL;
    uint32_t i;

    if (out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    for (i = start; i < ndim; ++i) {
        if (dims[i] != 0u && p > (UINT64_MAX / (uint64_t)dims[i])) {
            return LITENPU_ERR_BOUNDS;
        }
        p *= (uint64_t)dims[i];
    }
    *out = p;
    return LITENPU_OK;
}

int lp_view_build(
    const lp_tensor_desc_t *desc,
    lp_lview_t             *view)
{
    lp_dtype_info_t dt;
    uint32_t        i;
    uint32_t        ndim;
    uint32_t        dims[LP_MAX_DIMS];
    uint64_t        dense_stride[LP_MAX_DIMS];
    uint64_t        trailing_elems;
    uint64_t        row_logical_bytes;
    int             any_byte_stride;
    int             any_elem_stride;
    int             rc;

    if (desc == NULL || view == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    rc = lp_desc_check_fields(desc, 0u, 0);
    if (rc != LITENPU_OK) {
        return rc;
    }
    rc = lp_dtype_lookup(desc->dtype, &dt);
    if (rc != LITENPU_OK) {
        return rc;
    }

    /* Resolve logical dimensions and shape. */
    ndim = (uint32_t)desc->ndim;
    for (i = 0u; i < LP_MAX_DIMS; ++i) {
        dims[i] = 0u;
    }
    if (ndim > 0u) {
        for (i = 0u; i < ndim; ++i) {
            dims[i] = desc->dims[i];
        }
    } else {
        int any_dim = 0;
        for (i = 0u; i < LP_MAX_DIMS; ++i) {
            if (desc->dims[i] != 0u) {
                any_dim = 1;
                break;
            }
        }
        if (any_dim != 0) {
            ndim = 0u;
            while (ndim < (uint32_t)LP_MAX_DIMS && desc->dims[ndim] != 0u) {
                dims[ndim] = desc->dims[ndim];
                ndim += 1u;
            }
            if (ndim == 0u) {
                ndim = 1u;
                dims[0] = desc->dims[0];
            }
        } else if (desc->valid_m != 0u || desc->valid_n != 0u || desc->valid_k != 0u) {
            if (desc->valid_k != 0u) {
                ndim     = 3u;
                dims[0]  = (desc->valid_m != 0u) ? desc->valid_m : 1u;
                dims[1]  = (desc->valid_n != 0u) ? desc->valid_n : 1u;
                dims[2]  = desc->valid_k;
            } else if (desc->valid_n != 0u) {
                ndim    = 2u;
                dims[0] = (desc->valid_m != 0u) ? desc->valid_m : 1u;
                dims[1] = desc->valid_n;
            } else {
                ndim    = 1u;
                dims[0] = desc->valid_m;
            }
        }
    }

    view->ndim                 = ndim;
    view->dtype                = desc->dtype;
    view->layout_kind          = desc->layout_kind;
    view->bits                 = dt.bits;
    view->elem_bytes           = dt.elem_bytes;
    view->is_signed            = dt.is_signed;
    view->is_int               = dt.is_int;
    view->is_float             = dt.is_float;
    view->packed4              = dt.packed4;
    view->custom_strides       = 0u;
    view->has_row_padding      = 0u;
    view->row_stride_bytes     = desc->row_stride_bytes;
    view->row_padding_logical_bytes = 0u;
    view->offset_bytes         = (uint64_t)desc->offset_bytes;
    view->count                = 0u;
    for (i = 0u; i < LP_MAX_DIMS; ++i) {
        view->dims[i]          = dims[i];
        view->valid[i]         = dims[i];
        view->byte_strides[i]  = 0ULL;
    }

    if (ndim == 0u) {
        return LITENPU_OK;
    }
    if (ndim > (uint32_t)LP_MAX_DIMS) {
        return LITENPU_ERR_BAD_PLAN;
    }
    for (i = 0u; i < ndim; ++i) {
        view->dims[i] = dims[i];
    }

    rc = lp_prod_dims(dims, 0u, ndim, &view->count);
    if (rc != LITENPU_OK) {
        return rc;
    }

    /* Effective valid extents/tails. */
    if (desc->valid_m != 0u) {
        if (desc->valid_m > dims[0]) {
            return LITENPU_ERR_BOUNDS;
        }
        view->valid[0] = desc->valid_m;
    }
    if (ndim >= 2u) {
        if (desc->valid_n != 0u) {
            if (desc->valid_n > dims[1]) {
                return LITENPU_ERR_BOUNDS;
            }
            view->valid[1] = desc->valid_n;
        } else if (ndim == 2u && desc->valid_k != 0u) {
            if (desc->valid_k > dims[1]) {
                return LITENPU_ERR_BOUNDS;
            }
            view->valid[1] = desc->valid_k;
        }
    }
    if (ndim >= 3u && desc->valid_k != 0u) {
        if (desc->valid_k > dims[2]) {
            return LITENPU_ERR_BOUNDS;
        }
        view->valid[2] = desc->valid_k;
    }

    /* Dense strides (element byte addressing). */
    trailing_elems = 0ULL;
    if (ndim >= 2u) {
        rc = lp_prod_dims(dims, 1u, ndim, &trailing_elems);
        if (rc != LITENPU_OK) {
            return rc;
        }
    }

    if (view->packed4 != 0u) {
        if (ndim >= 2u) {
            if (trailing_elems > (UINT64_MAX - 1ULL)) {
                return LITENPU_ERR_BOUNDS;
            }
            row_logical_bytes = (trailing_elems + 1ULL) / 2ULL;
            if (row_logical_bytes > 0xFFFFFFFFULL) {
                return LITENPU_ERR_BOUNDS;
            }
            view->row_padding_logical_bytes = (uint32_t)row_logical_bytes;
            if (desc->row_stride_bytes != 0u &&
                (uint64_t)desc->row_stride_bytes < row_logical_bytes) {
                return LITENPU_ERR_BOUNDS;
            }
            if (desc->row_stride_bytes != 0u) {
                view->byte_strides[0] = (uint64_t)desc->row_stride_bytes;
                view->has_row_padding = (desc->row_stride_bytes > (uint32_t)row_logical_bytes) ? 1u : 0u;
            }
        }
        any_byte_stride = 0;
        any_elem_stride = 0;
        for (i = 0u; i < ndim; ++i) {
            if (desc->byte_strides[i] != 0u || desc->elem_strides[i] != 0u) {
                any_byte_stride = 1;
                break;
            }
        }
        if (any_byte_stride != 0 || any_elem_stride != 0) {
            view->custom_strides = 1u;
        }
        return LITENPU_OK;
    }

    /* Byte-addressed element sizes. */
    dense_stride[ndim - 1u] = (uint64_t)view->elem_bytes;
    for (i = ndim - 1u; i > 0u; --i) {
        uint32_t dim_next = dims[i];
        uint64_t prev     = dense_stride[i - 1u + 1u];
        if (dim_next != 0u &&
            prev > (0xFFFFFFFFULL / (uint64_t)dim_next)) {
            /* Still compute in 64-bit if within uint64 range; byte_strides fields are u32. */
            if (prev > (UINT64_MAX / (uint64_t)dim_next)) {
                return LITENPU_ERR_BOUNDS;
            }
        }
        dense_stride[i - 1u] = prev * (uint64_t)dim_next;
        if (dense_stride[i - 1u] > 0xFFFFFFFFULL) {
            return LITENPU_ERR_BOUNDS;
        }
    }
    row_logical_bytes = (ndim >= 2u) ? dense_stride[0] : (uint64_t)view->elem_bytes;
    if (view->ndim >= 2u) {
        if (ndim >= 2u && row_logical_bytes > 0xFFFFFFFFULL) {
            return LITENPU_ERR_BOUNDS;
        }
        view->row_padding_logical_bytes = (ndim >= 2u) ? (uint32_t)row_logical_bytes : 0u;
        if (desc->row_stride_bytes != 0u &&
            (uint64_t)desc->row_stride_bytes < row_logical_bytes) {
            return LITENPU_ERR_BOUNDS;
        }
    }

    any_byte_stride = 0;
    any_elem_stride = 0;
    for (i = 0u; i < ndim; ++i) {
        if (desc->byte_strides[i] != 0u) {
            any_byte_stride = 1;
        }
        if (desc->elem_strides[i] != 0u) {
            any_elem_stride = 1;
        }
    }

    if (any_byte_stride != 0) {
        for (i = 0u; i < ndim; ++i) {
            if (desc->byte_strides[i] != 0u) {
                view->byte_strides[i] = (uint64_t)desc->byte_strides[i];
            } else if (i == 0u && ndim >= 2u && desc->row_stride_bytes != 0u) {
                view->byte_strides[i] = (uint64_t)desc->row_stride_bytes;
            } else {
                view->byte_strides[i] = dense_stride[i];
            }
        }
        for (i = 0u; i < ndim; ++i) {
            if (view->byte_strides[i] != dense_stride[i]) {
                view->custom_strides = 1u;
            }
        }
    } else if (any_elem_stride != 0) {
        for (i = 0u; i < ndim; ++i) {
            if (desc->elem_strides[i] != 0u) {
                uint64_t cs = (uint64_t)desc->elem_strides[i] *
                              (uint64_t)view->elem_bytes;
                if (cs > 0xFFFFFFFFULL) {
                    return LITENPU_ERR_BOUNDS;
                }
                view->byte_strides[i] = cs;
            } else if (i == 0u && ndim >= 2u && desc->row_stride_bytes != 0u) {
                view->byte_strides[i] = (uint64_t)desc->row_stride_bytes;
            } else {
                view->byte_strides[i] = dense_stride[i];
            }
        }
        for (i = 0u; i < ndim; ++i) {
            if (view->byte_strides[i] != dense_stride[i]) {
                view->custom_strides = 1u;
            }
        }
    } else {
        for (i = 0u; i < ndim; ++i) {
            view->byte_strides[i] = dense_stride[i];
        }
        if (ndim >= 2u && desc->row_stride_bytes != 0u) {
            view->byte_strides[0] = (uint64_t)desc->row_stride_bytes;
            if (view->byte_strides[0] != dense_stride[0]) {
                view->custom_strides = 1u;
            }
        }
    }

    if (ndim >= 2u && desc->row_stride_bytes != 0u &&
        (uint64_t)desc->row_stride_bytes > row_logical_bytes) {
        int dense_tail_ok = 1;
        for (i = 1u; i < ndim; ++i) {
            if (view->byte_strides[i] != dense_stride[i]) {
                dense_tail_ok = 0;
                break;
            }
        }
        if (dense_tail_ok != 0 && desc->byte_strides[0] == 0u &&
            desc->elem_strides[0] == 0u) {
            view->has_row_padding = 1u;
        }
    }
    return LITENPU_OK;
}

int lp_view_require_layout(lp_lview_t *view)
{
    if (view == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    switch (view->layout_kind) {
    case LP_LAYOUT_RAW:
    case LP_LAYOUT_PADDED_ROW:
    case LP_LAYOUT_ONCHIP:
        return LITENPU_OK;
    case LP_LAYOUT_TILED_BLOCKED:
        return LITENPU_ERR_UNSUPPORTED_OP;
    default:
        return LITENPU_ERR_BAD_PLAN;
    }
}

int lp_view_coords_from_linear(
    const lp_lview_t *view,
    uint64_t          linear,
    uint32_t          coords[LP_MAX_DIMS])
{
    uint64_t rem = linear;
    uint32_t i;

    for (i = 0u; i < LP_MAX_DIMS; ++i) {
        coords[i] = 0u;
    }
    if (view == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    for (i = view->ndim; i > 0u; --i) {
        uint32_t d = view->dims[i - 1u];
        if (d == 0u) {
            return LITENPU_ERR_INVALID_ARG;
        }
        coords[i - 1u] = (uint32_t)(rem % (uint64_t)d);
        rem /= (uint64_t)d;
    }
    if (rem != 0ULL) {
        return LITENPU_ERR_BOUNDS;
    }
    return LITENPU_OK;
}

int lp_view_offset_coords(
    const lp_lview_t *view,
    const uint32_t    coords[LP_MAX_DIMS],
    uint64_t         *byte_off,
    uint32_t         *nibble_sel)
{
    uint64_t off;
    uint32_t i;

    if (view == NULL || coords == NULL || byte_off == NULL || nibble_sel == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *nibble_sel = 0u;
    if (view->packed4 != 0u) {
        if (view->custom_strides != 0u) {
            return LITENPU_ERR_UNSUPPORTED_OP;
        }
        if (view->ndim >= 2u && view->row_stride_bytes != 0u) {
            uint64_t inner = 0ULL;
            uint64_t row_idx = (uint64_t)coords[0];
            uint64_t row_off;
            uint64_t inner_stride = 1ULL;
            if (row_idx > (UINT64_MAX / (uint64_t)view->row_stride_bytes)) {
                return LITENPU_ERR_BOUNDS;
            }
            row_off = row_idx * (uint64_t)view->row_stride_bytes;
            for (i = view->ndim; i > 1u; --i) {
                uint32_t d = view->dims[i - 1u];
                inner += (uint64_t)coords[i - 1u] * inner_stride;
                if (d != 0u && inner_stride > (UINT64_MAX / (uint64_t)d)) {
                    return LITENPU_ERR_BOUNDS;
                }
                inner_stride *= (uint64_t)d;
            }
            if (row_off > (UINT64_MAX - inner / 2ULL)) {
                return LITENPU_ERR_BOUNDS;
            }
            off = view->offset_bytes + row_off + (inner / 2ULL);
            *nibble_sel = (uint32_t)(inner & 1ULL);
        } else {
            uint64_t linear = 0ULL;
            uint64_t stride = 1ULL;
            for (i = view->ndim; i > 0u; --i) {
                uint32_t d = view->dims[i - 1u];
                uint64_t term = (uint64_t)coords[i - 1u] * stride;
                if (linear > (UINT64_MAX - term)) {
                    return LITENPU_ERR_BOUNDS;
                }
                linear += term;
                if (d != 0u && stride > (UINT64_MAX / (uint64_t)d)) {
                    return LITENPU_ERR_BOUNDS;
                }
                stride *= (uint64_t)d;
            }
            if (view->offset_bytes > (UINT64_MAX - (linear / 2ULL))) {
                return LITENPU_ERR_BOUNDS;
            }
            off = view->offset_bytes + (linear / 2ULL);
            *nibble_sel = (uint32_t)(linear & 1ULL);
        }
    } else {
        off = view->offset_bytes;
        for (i = 0u; i < view->ndim; ++i) {
            uint64_t st = view->byte_strides[i];
            uint64_t c  = (uint64_t)coords[i];
            uint64_t term;
            if (st != 0ULL && c > (UINT64_MAX / st)) {
                return LITENPU_ERR_BOUNDS;
            }
            term = st * c;
            if (off > (UINT64_MAX - term)) {
                return LITENPU_ERR_BOUNDS;
            }
            off += term;
        }
        /* Convert an element address into a byte address; overflow is detected above. */
    }
    if (off > (uint64_t)(~(size_t)0u)) {
        return LITENPU_ERR_BOUNDS;
    }
    *byte_off = off;
    return LITENPU_OK;
}

int lp_view_clear_packed(
    const lp_lview_t *view,
    uint8_t          *base)
{
    uint64_t i;

    if (view == NULL || base == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (view->packed4 == 0u) {
        return LITENPU_OK;
    }
    if (view->custom_strides != 0u) {
        return LITENPU_ERR_UNSUPPORTED_OP;
    }
    if (view->ndim >= 2u && view->row_stride_bytes != 0u) {
        uint32_t row;
        uint32_t row_bytes = view->row_padding_logical_bytes;
        for (row = 0u; row < view->dims[0]; ++row) {
            uint64_t row_off = view->offset_bytes +
                               (uint64_t)row * (uint64_t)view->row_stride_bytes;
            if (row_off > (uint64_t)(~(size_t)0u)) {
                return LITENPU_ERR_BOUNDS;
            }
            for (i = 0u; i < (uint64_t)row_bytes; ++i) {
                if (row_off + i > (uint64_t)(~(size_t)0u)) {
                    return LITENPU_ERR_BOUNDS;
                }
                base[(size_t)(row_off + i)] = 0u;
            }
        }
    } else {
        uint64_t bytes = (view->count + 1ULL) / 2ULL;
        for (i = 0u; i < bytes; ++i) {
            if (view->offset_bytes + i > (uint64_t)(~(size_t)0u)) {
                return LITENPU_ERR_BOUNDS;
            }
            base[(size_t)(view->offset_bytes + i)] = 0u;
        }
    }
    return LITENPU_OK;
}

int lp_view_read_int(
    const lp_lview_t *view,
    const uint8_t    *base,
    const uint32_t    coords[LP_MAX_DIMS],
    int64_t          *out)
{
    uint64_t off;
    uint32_t nib;
    uint8_t  b;
    int      rc;

    if (view == NULL || base == NULL || coords == NULL || out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (view->is_int == 0u) {
        return LITENPU_ERR_UNSUPPORTED_DTYPE;
    }
    rc = lp_view_offset_coords(view, coords, &off, &nib);
    if (rc != LITENPU_OK) {
        return rc;
    }
    if (view->packed4 != 0u) {
        b = base[(size_t)off];
        if (nib != 0u) {
            b = (uint8_t)((b >> 4) & 0x0Fu);
        } else {
            b = (uint8_t)(b & 0x0Fu);
        }
        if (view->dtype == (uint8_t)LITENPU_DTYPE_INT4) {
            *out = (b >= 8u) ? (int64_t)b - 16LL : (int64_t)b;
        } else {
            *out = (int64_t)b;
        }
        return LITENPU_OK;
    }
    switch (view->dtype) {
    case LITENPU_DTYPE_INT8:
        b = base[(size_t)off];
        *out = (b >= 128u) ? (int64_t)b - 256LL : (int64_t)b;
        return LITENPU_OK;
    case LITENPU_DTYPE_UINT8:
        *out = (int64_t)base[(size_t)off];
        return LITENPU_OK;
    case LITENPU_DTYPE_INT16: {
        uint16_t u = lp_ld16(base + (size_t)off);
        *out = (u >= 0x8000u) ? (int64_t)u - 65536LL : (int64_t)u;
        return LITENPU_OK;
    }
    case LITENPU_DTYPE_INT32: {
        uint32_t u = lp_ld32(base + (size_t)off);
        *out = (u >= 0x80000000u) ? (int64_t)u - 4294967296LL : (int64_t)u;
        return LITENPU_OK;
    }
    default:
        return LITENPU_ERR_UNSUPPORTED_DTYPE;
    }
}

int lp_view_write_int(
    const lp_lview_t *view,
    uint8_t          *base,
    const uint32_t    coords[LP_MAX_DIMS],
    int64_t           val)
{
    uint64_t off;
    uint32_t nib;
    int      rc;

    if (view == NULL || base == NULL || coords == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (view->is_int == 0u) {
        return LITENPU_ERR_UNSUPPORTED_DTYPE;
    }
    rc = lp_view_offset_coords(view, coords, &off, &nib);
    if (rc != LITENPU_OK) {
        return rc;
    }
    if (view->packed4 != 0u) {
        uint8_t lo = 0u;
        uint8_t hi = 0u;
        uint8_t nv;
        if (view->dtype == (uint8_t)LITENPU_DTYPE_INT4) {
            if (val < -8LL) {
                val = -8LL;
            } else if (val > 7LL) {
                val = 7LL;
            }
            nv = (uint8_t)((uint32_t)((int32_t)val) & 0x0Fu);
        } else {
            if (val < 0LL) {
                val = 0LL;
            } else if (val > 15LL) {
                val = 15LL;
            }
            nv = (uint8_t)val;
        }
        if (nib != 0u) {
            hi = 1u;
            lo = 0u;
        } else {
            lo = 1u;
        }
        if (hi != 0u) {
            base[(size_t)off] = (uint8_t)((base[(size_t)off] & 0x0Fu) | (uint8_t)(nv << 4));
        } else if (lo != 0u) {
            base[(size_t)off] = (uint8_t)((base[(size_t)off] & 0xF0u) | nv);
        }
        return LITENPU_OK;
    }
    switch (view->dtype) {
    case LITENPU_DTYPE_INT8:
        if (val < -128LL) {
            val = -128LL;
        } else if (val > 127LL) {
            val = 127LL;
        }
        base[(size_t)off] = (uint8_t)((uint32_t)((int32_t)val) & 0xFFu);
        return LITENPU_OK;
    case LITENPU_DTYPE_UINT8:
        if (val < 0LL) {
            val = 0LL;
        } else if (val > 255LL) {
            val = 255LL;
        }
        base[(size_t)off] = (uint8_t)val;
        return LITENPU_OK;
    case LITENPU_DTYPE_INT16: {
        uint16_t u;
        if (val < -32768LL) {
            val = -32768LL;
        } else if (val > 32767LL) {
            val = 32767LL;
        }
        u = (uint16_t)((uint32_t)((int32_t)val) & 0xFFFFu);
        lp_st16(base + (size_t)off, u);
        return LITENPU_OK;
    }
    case LITENPU_DTYPE_INT32: {
        uint32_t u;
        if (val < -2147483648LL) {
            val = -2147483648LL;
        } else if (val > 2147483647LL) {
            val = 2147483647LL;
        }
        u = (uint32_t)((uint64_t)val & 0xFFFFFFFFULL);
        lp_st32(base + (size_t)off, u);
        return LITENPU_OK;
    }
    default:
        return LITENPU_ERR_UNSUPPORTED_DTYPE;
    }
}

int lp_view_write_zero(
    const lp_lview_t *view,
    uint8_t          *base,
    const uint32_t    coords[LP_MAX_DIMS])
{
    uint64_t off;
    uint32_t nib;
    uint32_t i;
    int      rc;

    if (view == NULL || base == NULL || coords == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    rc = lp_view_offset_coords(view, coords, &off, &nib);
    if (rc != LITENPU_OK) {
        return rc;
    }
    if (view->packed4 != 0u) {
        if (nib != 0u) {
            base[(size_t)off] = (uint8_t)(base[(size_t)off] & 0x0Fu);
        } else {
            base[(size_t)off] = (uint8_t)(base[(size_t)off] & 0xF0u);
        }
        return LITENPU_OK;
    }
    for (i = 0u; i < (uint32_t)view->elem_bytes; ++i) {
        base[(size_t)off + (size_t)i] = 0u;
    }
    return LITENPU_OK;
}

int lp_view_copy_elem(
    const lp_lview_t *sv,
    const uint8_t    *sb,
    const uint32_t    sc[LP_MAX_DIMS],
    const lp_lview_t *dv,
    uint8_t          *db,
    const uint32_t    dc[LP_MAX_DIMS])
{
    uint64_t soff;
    uint64_t doff;
    uint32_t snib;
    uint32_t dnb;
    int      rc;

    if (sv == NULL || sb == NULL || sc == NULL ||
        dv == NULL || db == NULL || dc == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    rc = lp_view_offset_coords(sv, sc, &soff, &snib);
    if (rc != LITENPU_OK) {
        return rc;
    }
    rc = lp_view_offset_coords(dv, dc, &doff, &dnb);
    if (rc != LITENPU_OK) {
        return rc;
    }
    if (sv->dtype == dv->dtype) {
        if (sv->packed4 != 0u) {
            uint8_t b = sb[(size_t)soff];
            uint8_t v = (snib != 0u) ? (uint8_t)((b >> 4) & 0x0Fu) : (uint8_t)(b & 0x0Fu);
            if (dnb != 0u) {
                db[(size_t)doff] = (uint8_t)((db[(size_t)doff] & 0x0Fu) | (uint8_t)(v << 4));
            } else {
                db[(size_t)doff] = (uint8_t)((db[(size_t)doff] & 0xF0u) | v);
            }
            return LITENPU_OK;
        }
        {
            uint32_t i;
            for (i = 0u; i < (uint32_t)sv->elem_bytes; ++i) {
                db[(size_t)doff + (size_t)i] = sb[(size_t)soff + (size_t)i];
            }
        }
        return LITENPU_OK;
    }
    if (sv->is_int != 0u && dv->is_int != 0u) {
        int64_t val = 0;
        rc = lp_view_read_int(sv, sb, sc, &val);
        if (rc != LITENPU_OK) {
            return rc;
        }
        return lp_view_write_int(dv, db, dc, val);
    }
    return LITENPU_ERR_UNSUPPORTED_DTYPE;
}

int lp_view_coords_equal(
    const lp_lview_t *a,
    const lp_lview_t *b)
{
    uint32_t i;
    if (a->ndim != b->ndim) {
        return 0;
    }
    for (i = 0u; i < a->ndim; ++i) {
        if (a->dims[i] != b->dims[i]) {
            return 0;
        }
    }
    return 1;
}

int lp_view_encode_pad_bytes(
    const lp_lview_t *view,
    int32_t           pad_value,
    uint8_t           out[4],
    uint32_t         *out_len)
{
    lp_lview_t tmp = *view;
    uint32_t   coords[LP_MAX_DIMS];
    uint32_t   i;
    int        rc;

    if (view == NULL || out == NULL || out_len == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (view->is_int == 0u) {
        return LITENPU_ERR_UNSUPPORTED_DTYPE;
    }
    if (view->packed4 != 0u) {
        uint8_t nib;
        if (view->dtype == (uint8_t)LITENPU_DTYPE_INT4) {
            int64_t v = (int64_t)pad_value;
            if (v < -8LL) {
                v = -8LL;
            } else if (v > 7LL) {
                v = 7LL;
            }
            nib = (uint8_t)((uint32_t)((int32_t)v) & 0x0Fu);
        } else {
            int64_t v = (int64_t)pad_value;
            if (v < 0LL) {
                v = 0LL;
            } else if (v > 15LL) {
                v = 15LL;
            }
            nib = (uint8_t)v;
        }
        out[0] = (uint8_t)(nib | (uint8_t)(nib << 4));
        *out_len = 1u;
        return LITENPU_OK;
    }
    for (i = 0u; i < LP_MAX_DIMS; ++i) {
        coords[i] = 0u;
    }
    /* Encode saturating value through a temporary one-element dense view. */
    tmp.ndim = 1u;
    tmp.dims[0] = 1u;
    tmp.count = 1u;
    tmp.packed4 = 0u;
    tmp.custom_strides = 0u;
    tmp.offset_bytes = 0u;
    tmp.byte_strides[0] = (uint64_t)tmp.elem_bytes;
    rc = lp_view_write_int(&tmp, out, coords, (int64_t)pad_value);
    if (rc != LITENPU_OK) {
        return rc;
    }
    *out_len = (uint32_t)tmp.elem_bytes;
    return LITENPU_OK;
}

int lp_fill_row_padding(
    const lp_lview_t *view,
    uint8_t          *base,
    int32_t           pad_value)
{
    uint8_t  pat[4];
    uint32_t plen = 0u;
    uint32_t row;
    int      rc;

    if (view == NULL || base == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (view->has_row_padding == 0u) {
        return LITENPU_OK;
    }
    if (view->layout_kind == (uint8_t)LP_LAYOUT_TILED_BLOCKED) {
        return LITENPU_ERR_UNSUPPORTED_OP;
    }
    rc = lp_view_encode_pad_bytes(view, pad_value, pat, &plen);
    if (rc != LITENPU_OK) {
        return rc;
    }
    if (view->packed4 != 0u) {
        uint32_t stride = view->row_stride_bytes;
        uint32_t logical = view->row_padding_logical_bytes;
        for (row = 0u; row < view->dims[0]; ++row) {
            uint64_t row_off = view->offset_bytes +
                               (uint64_t)row * (uint64_t)stride;
            uint32_t b;
            for (b = logical; b < stride; ++b) {
                if (row_off + (uint64_t)b > (uint64_t)(~(size_t)0u)) {
                    return LITENPU_ERR_BOUNDS;
                }
                base[(size_t)(row_off + (uint64_t)b)] = pat[0];
            }
        }
        return LITENPU_OK;
    }
    {
        uint64_t stride = view->byte_strides[0];
        uint64_t logical = (uint64_t)view->row_padding_logical_bytes;
        if (stride <= logical) {
            return LITENPU_OK;
        }
        for (row = 0u; row < view->dims[0]; ++row) {
            uint64_t row_off = view->offset_bytes +
                               (uint64_t)row * stride;
            uint64_t pos;
            for (pos = logical; pos < stride; ++pos) {
                uint32_t pi = (uint32_t)((pos - logical) % (uint64_t)plen);
                if (row_off + pos > (uint64_t)(~(size_t)0u)) {
                    return LITENPU_ERR_BOUNDS;
                }
                base[(size_t)(row_off + pos)] = pat[pi];
            }
        }
    }
    return LITENPU_OK;
}
