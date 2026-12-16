/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Pure canonical tensor layout primitives (ADR-0011 §7).
 *
 * Freestanding, deterministic, side-effect-free C99 implementation:
 *   - no allocation, no libc I/O, no OS/backend or POSIX headers;
 *   - no mutable global/static state and no dynamic hooks/callbacks;
 *   - all decisions are driven mechanically by frozen `lp_tensor_desc_t` /
 *     `lp_quant_desc_t` records and an explicit closed layout-kind enum.
 *
 * Canonical descriptor interpretation (documented for parity/probes):
 *   - `dtype` uses the closed `litenpu_dtype_t` set (INT8/UINT8/INT16/INT32/
 *     INT4/UINT4/FP16/BF16/FP32). INT4/UINT4 are packed two nibbles per byte in
 *     little-endian order (low nibble = even logical element index). INT16/INT32
 *     and FP16/BF16/FP32 are stored little-endian in memory.
 *   - `dims[0..ndim-1]` are logical C row-major dimensions (outermost first).
 *     When `ndim == 0`, leading nonzero `dims[]` entries are used if present;
 *     otherwise the matrix extents are derived from `valid_m`/`valid_n`/`valid_k`
 *     (`valid_k > 0` => 3-D `{M,N,K}`, `valid_n > 0` => 2-D `{M,N}`, else 1-D
 *     `{M}`). A completely zero shape has zero logical elements and operations
 *     are deterministic no-ops.
 *   - `valid_m`, `valid_n`, `valid_k` denote valid extents/tails in the first,
 *     second and third logical dimensions respectively (for 2-D descriptors a
 *     nonzero `valid_n`, or `valid_k` when `valid_n` is zero, maps to dimension 1).
 *     A zero valid field means "no tail" (the corresponding dims extent is valid).
 *     `valid_*` must not exceed the matching dimension.
 *   - `byte_strides[0..ndim-1]` (when any entry is nonzero) or
 *     `elem_strides[] * element_bytes` define byte addressing. Zero entries in a
 *     partially populated stride array fall back to dense C-contiguous strides.
 *     Otherwise memory is dense row-major, with `row_stride_bytes` (when nonzero
 *     and `ndim >= 2`) overriding the outermost row stride. `row_stride_bytes`
 *     must be at least the dense trailing-row byte span.
 *   - `offset_bytes` is added to the buffer base pointer supplied to the
 *     primitive; `addr`, `spans[]` and metadata flags are not dereferenced here.
 *   - `layout_kind`:
 *       RAW / PADDED_ROW / ONCHIP are handled as canonical row-major or strided
 *       views (`PADDED_ROW` uses `row_stride_bytes` for row padding; RAW/ONCHIP
 *       support dense or explicit strided descriptors);
 *       TILED_BLOCKED has no tile geometry fields in the frozen descriptor and
 *       is rejected with LITENPU_ERR_UNSUPPORTED_OP by layout transforms.
 *   - Packed 4-bit addressing is supported for dense/row-padded descriptors;
 *     custom byte/element strides on packed 4-bit descriptors reject with
 *     LITENPU_ERR_UNSUPPORTED_OP when addressed.
 *
 * Primitive semantics:
 *   - validate_desc: checks closed enums, ndim/span limits, quant enum/group/
 *     reserved fields and CONSTANTS reference bounds, shape product overflow,
 *     valid-tail bounds and row-stride lower bounds.
 *   - copy_strided: copies logical elements between equally shaped descriptors
 *     (RAW/PADDED_ROW/ONCHIP); matching dtypes copy raw element bits, differing
 *     integer dtypes use saturating integer conversion.
 *   - pad_tail: fills coordinates outside `valid_*` extents (and row padding bytes)
 *     with `pad_value` saturated to the destination integer dtype.
 *   - transpose: reverses the logical dimension order (2-D matrix transpose for
 *     rank 2); destination shape must equal reversed source shape.
 *   - compact_rows: copies logical elements into the destination descriptor; if
 *     the destination shape matches the source valid extent shape, only the valid
 *     region is compacted.
 *   - quantize / dequantize: deterministic integer zero-point transform with
 *     unit scale (scale bytes live in CONSTANTS and are not passed to these pure
 *     primitives; callers apply any non-unit scale before quantization). Affine
 *     modes add/subtract `quant->zero_point`; `LP_QUANT_NONE` uses zero point 0.
 *     Saturating clamp to the closed destination integer dtype; 4-bit outputs
 *     pack low/high nibbles deterministically.
 *   - im2col: NHWC (`[N,H,W,C]` or `[H,W,C]`) sliding window into a frozen output
 *     descriptor (`[M_rows,K_cols]`, `[OH,OW,K_cols]` or `[N,OH,OW,K_cols]` with
 *     `K_cols >= kh*kw*C`). For the 2-D output form, `M_rows` selects symmetric
 *     (`pad_t`/`pad_l` applied on both sides) vs leading-edge-only output geometry
 *     when they differ, and larger `M_rows` is treated as padded-M tiles. Out-of-window,
 *     padded-M and K-tail destinations are zero-filled.
 *   - pad: spatial/channel padding over `[H,W]`, `[H,W,C]` or `[N,H,W,C]`;
 *     destination is fully filled with `pad_value` then source elements are copied
 *     at the frozen top/left offsets.
 */

#include "litenpu_types.h"

#include "litenpu_package.h"
#include "litenpu_layout.h"

/* Freestanding Byte Helpers -------------------------------------------------------------------- */

static uint16_t lp_ld16(const uint8_t *p)
{
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static uint32_t lp_ld32(const uint8_t *p)
{
    return (uint32_t)p[0] |
           ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

static void lp_st16(uint8_t *p, uint16_t v)
{
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
}

static void lp_st32(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

/* Dtype & Descriptor Validation Helpers -------------------------------------------------------- */

typedef struct {
    uint8_t bits;
    uint8_t elem_bytes;     /* 0 for packed 4-bit */
    uint8_t packed4;
    uint8_t is_signed;
    uint8_t is_int;
    uint8_t is_float;
} lp_dtype_info_t;

static int lp_dtype_lookup(uint8_t dtype, lp_dtype_info_t *info)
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

static int lp_quant_group_valid(uint32_t group_size)
{
    return group_size == 16u || group_size == 32u ||
           group_size == 64u || group_size == 128u;
}

static int lp_layout_check_desc_fields(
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

static int lp_quant_check_desc(const lp_quant_desc_t *quant)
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

static int lp_prod_dims(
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

static int lp_layout_build_view(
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
    rc = lp_layout_check_desc_fields(desc, 0u, 0);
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

static int lp_view_require_layout(lp_lview_t *view)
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

/* Coordinate & Address Helpers ----------------------------------------------------------------- */

static int lp_view_coords_from_linear(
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

static int lp_view_offset_coords(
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

static int lp_view_clear_packed(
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

/* Element Read/Write Helpers ------------------------------------------------------------------- */

static int lp_view_read_int(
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

static int lp_view_write_int(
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

static int lp_view_write_zero(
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

static int lp_view_copy_elem(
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

static int lp_view_coords_equal(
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

static int lp_view_encode_pad_bytes(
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

static int lp_fill_row_padding(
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

/* Public Coordinate-Free Descriptor Validation ------------------------------------------------ */

int lp_layout_validate_desc(
    const lp_tensor_desc_t *desc,
    uint32_t                constants_bytes)
{
    lp_lview_t view;
    int        rc;

    if (desc == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    rc = lp_layout_check_desc_fields(desc, constants_bytes, 1);
    if (rc != LITENPU_OK) {
        return rc;
    }
    rc = lp_layout_build_view(desc, &view);
    if (rc != LITENPU_OK) {
        return rc;
    }
    return LITENPU_OK;
}

/* Public Layout Copy / Pad / Transpose / Compact ---------------------------------------------- */

int lp_layout_copy_strided(
    const uint8_t          *src,
    const lp_tensor_desc_t *src_desc,
    uint8_t                *dst,
    const lp_tensor_desc_t *dst_desc)
{
    lp_lview_t sv;
    lp_lview_t dv;
    uint64_t   i;
    int        rc;

    if (src_desc == NULL || dst_desc == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    rc = lp_layout_build_view(src_desc, &sv);
    if (rc != LITENPU_OK) {
        return rc;
    }
    rc = lp_layout_build_view(dst_desc, &dv);
    if (rc != LITENPU_OK) {
        return rc;
    }
    rc = lp_view_require_layout(&sv);
    if (rc != LITENPU_OK) {
        return rc;
    }
    rc = lp_view_require_layout(&dv);
    if (rc != LITENPU_OK) {
        return rc;
    }
    if (lp_view_coords_equal(&sv, &dv) == 0) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (sv.count == 0ULL) {
        return LITENPU_OK;
    }
    if (src == NULL || dst == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (src == dst && src_desc == dst_desc) {
        return LITENPU_OK;
    }
    if (dv.packed4 != 0u) {
        rc = lp_view_clear_packed(&dv, dst);
        if (rc != LITENPU_OK) {
            return rc;
        }
    }
    for (i = 0ULL; i < sv.count; ++i) {
        uint32_t sc[LP_MAX_DIMS];
        rc = lp_view_coords_from_linear(&sv, i, sc);
        if (rc != LITENPU_OK) {
            return rc;
        }
        rc = lp_view_copy_elem(&sv, src, sc, &dv, dst, sc);
        if (rc != LITENPU_OK) {
            return rc;
        }
    }
    return LITENPU_OK;
}

int lp_layout_pad_tail(
    const lp_tensor_desc_t *dst_desc,
    uint8_t                *dst,
    int32_t                 pad_value)
{
    lp_lview_t dv;
    uint64_t   i;
    int        rc;

    if (dst_desc == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    rc = lp_layout_build_view(dst_desc, &dv);
    if (rc != LITENPU_OK) {
        return rc;
    }
    rc = lp_view_require_layout(&dv);
    if (rc != LITENPU_OK) {
        return rc;
    }
    if (dv.is_int == 0u) {
        return LITENPU_ERR_UNSUPPORTED_DTYPE;
    }
    if (dv.count == 0ULL) {
        return LITENPU_OK;
    }
    if (dst == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    for (i = 0ULL; i < dv.count; ++i) {
        uint32_t c[LP_MAX_DIMS];
        uint32_t d;
        int      tail = 0;
        rc = lp_view_coords_from_linear(&dv, i, c);
        if (rc != LITENPU_OK) {
            return rc;
        }
        for (d = 0u; d < dv.ndim; ++d) {
            if (c[d] >= dv.valid[d]) {
                tail = 1;
                break;
            }
        }
        if (tail != 0) {
            rc = lp_view_write_int(&dv, dst, c, (int64_t)pad_value);
            if (rc != LITENPU_OK) {
                return rc;
            }
        }
    }
    return lp_fill_row_padding(&dv, dst, pad_value);
}

int lp_layout_transpose(
    const uint8_t          *src,
    const lp_tensor_desc_t *src_desc,
    uint8_t                *dst,
    const lp_tensor_desc_t *dst_desc)
{
    lp_lview_t sv;
    lp_lview_t dv;
    uint64_t   i;
    uint32_t   d;
    int        rc;

    if (src_desc == NULL || dst_desc == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    rc = lp_layout_build_view(src_desc, &sv);
    if (rc != LITENPU_OK) {
        return rc;
    }
    rc = lp_layout_build_view(dst_desc, &dv);
    if (rc != LITENPU_OK) {
        return rc;
    }
    rc = lp_view_require_layout(&sv);
    if (rc != LITENPU_OK) {
        return rc;
    }
    rc = lp_view_require_layout(&dv);
    if (rc != LITENPU_OK) {
        return rc;
    }
    if (sv.ndim != dv.ndim) {
        return LITENPU_ERR_INVALID_ARG;
    }
    for (d = 0u; d < sv.ndim; ++d) {
        if (dv.dims[d] != sv.dims[sv.ndim - 1u - d]) {
            return LITENPU_ERR_INVALID_ARG;
        }
    }
    if (sv.count == 0ULL) {
        return LITENPU_OK;
    }
    if (src == NULL || dst == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (src == dst && src_desc == dst_desc) {
        /* In-place square rank-2 transpose by symmetric coordinate swap. */
        if (sv.ndim != 2u || sv.dims[0] != sv.dims[1]) {
            return LITENPU_ERR_INVALID_ARG;
        }
        for (i = 0ULL; i < sv.count; ++i) {
            uint32_t sc[LP_MAX_DIMS];
            uint32_t dc[LP_MAX_DIMS];
            uint32_t row;
            uint32_t col;
            rc = lp_view_coords_from_linear(&sv, i, sc);
            if (rc != LITENPU_OK) {
                return rc;
            }
            row = sc[0];
            col = sc[1];
            if (row >= col) {
                continue;
            }
            dc[0] = col;
            dc[1] = row;
            {
                uint8_t tmp[4];
                uint64_t o1;
                uint64_t o2;
                uint32_t n1;
                uint32_t n2;
                uint32_t bi;
                rc = lp_view_offset_coords(&sv, sc, &o1, &n1);
                if (rc != LITENPU_OK) {
                    return rc;
                }
                rc = lp_view_offset_coords(&dv, dc, &o2, &n2);
                if (rc != LITENPU_OK) {
                    return rc;
                }
                if (sv.packed4 != 0u) {
                    uint8_t b1 = dst[(size_t)o1];
                    uint8_t b2 = dst[(size_t)o2];
                    uint8_t v1 = (n1 != 0u) ? (uint8_t)((b1 >> 4) & 0x0Fu) : (uint8_t)(b1 & 0x0Fu);
                    uint8_t v2 = (n2 != 0u) ? (uint8_t)((b2 >> 4) & 0x0Fu) : (uint8_t)(b2 & 0x0Fu);
                    if (n1 != 0u) {
                        dst[(size_t)o1] = (uint8_t)((dst[(size_t)o1] & 0x0Fu) | (uint8_t)(v2 << 4));
                    } else {
                        dst[(size_t)o1] = (uint8_t)((dst[(size_t)o1] & 0xF0u) | v2);
                    }
                    if (n2 != 0u) {
                        dst[(size_t)o2] = (uint8_t)((dst[(size_t)o2] & 0x0Fu) | (uint8_t)(v1 << 4));
                    } else {
                        dst[(size_t)o2] = (uint8_t)((dst[(size_t)o2] & 0xF0u) | v1);
                    }
                } else {
                    for (bi = 0u; bi < (uint32_t)sv.elem_bytes; ++bi) {
                        tmp[bi] = dst[(size_t)o1 + (size_t)bi];
                    }
                    for (bi = 0u; bi < (uint32_t)sv.elem_bytes; ++bi) {
                        dst[(size_t)o1 + (size_t)bi] = dst[(size_t)o2 + (size_t)bi];
                    }
                    for (bi = 0u; bi < (uint32_t)sv.elem_bytes; ++bi) {
                        dst[(size_t)o2 + (size_t)bi] = tmp[bi];
                    }
                }
            }
        }
        return LITENPU_OK;
    }
    if (dv.packed4 != 0u) {
        rc = lp_view_clear_packed(&dv, dst);
        if (rc != LITENPU_OK) {
            return rc;
        }
    }
    for (i = 0ULL; i < sv.count; ++i) {
        uint32_t sc[LP_MAX_DIMS];
        uint32_t dc[LP_MAX_DIMS];
        rc = lp_view_coords_from_linear(&sv, i, sc);
        if (rc != LITENPU_OK) {
            return rc;
        }
        for (d = 0u; d < sv.ndim; ++d) {
            dc[d] = sc[sv.ndim - 1u - d];
        }
        rc = lp_view_copy_elem(&sv, src, sc, &dv, dst, dc);
        if (rc != LITENPU_OK) {
            return rc;
        }
    }
    return LITENPU_OK;
}

int lp_layout_compact_rows(
    const uint8_t          *src,
    const lp_tensor_desc_t *src_desc,
    uint8_t                *dst,
    const lp_tensor_desc_t *dst_desc)
{
    lp_lview_t sv;
    lp_lview_t dv;
    uint32_t   shape[LP_MAX_DIMS];
    uint32_t   i;
    uint64_t   n;
    uint64_t   total;
    int        rc;

    if (src_desc == NULL || dst_desc == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    rc = lp_layout_build_view(src_desc, &sv);
    if (rc != LITENPU_OK) {
        return rc;
    }
    rc = lp_layout_build_view(dst_desc, &dv);
    if (rc != LITENPU_OK) {
        return rc;
    }
    rc = lp_view_require_layout(&sv);
    if (rc != LITENPU_OK) {
        return rc;
    }
    rc = lp_view_require_layout(&dv);
    if (rc != LITENPU_OK) {
        return rc;
    }
    if (sv.ndim != dv.ndim) {
        return LITENPU_ERR_INVALID_ARG;
    }
    for (i = 0u; i < sv.ndim; ++i) {
        shape[i] = sv.dims[i];
    }
    if (lp_view_coords_equal(&sv, &dv) == 0) {
        int valid_matches = 1;
        int valid_differs = 0;
        for (i = 0u; i < sv.ndim; ++i) {
            if (dv.dims[i] != sv.valid[i]) {
                valid_matches = 0;
                break;
            }
            if (sv.valid[i] != sv.dims[i]) {
                valid_differs = 1;
            }
        }
        if (valid_matches != 0 && valid_differs != 0) {
            for (i = 0u; i < sv.ndim; ++i) {
                shape[i] = sv.valid[i];
            }
        } else {
            return LITENPU_ERR_INVALID_ARG;
        }
    }
    rc = lp_prod_dims(shape, 0u, sv.ndim, &total);
    if (rc != LITENPU_OK) {
        return rc;
    }
    if (total == 0ULL) {
        return LITENPU_OK;
    }
    if (src == NULL || dst == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (dv.packed4 != 0u) {
        rc = lp_view_clear_packed(&dv, dst);
        if (rc != LITENPU_OK) {
            return rc;
        }
    }
    for (n = 0ULL; n < total; ++n) {
        uint32_t sc[LP_MAX_DIMS];
        uint32_t rem_lin[LP_MAX_DIMS];
        uint64_t rem = n;
        for (i = sv.ndim; i > 0u; --i) {
            uint32_t d = shape[i - 1u];
            if (d == 0u) {
                return LITENPU_ERR_INVALID_ARG;
            }
            rem_lin[i - 1u] = (uint32_t)(rem % (uint64_t)d);
            rem /= (uint64_t)d;
            sc[i - 1u] = rem_lin[i - 1u];
        }
        rc = lp_view_copy_elem(&sv, src, sc, &dv, dst, sc);
        if (rc != LITENPU_OK) {
            return rc;
        }
    }
    return LITENPU_OK;
}

/* Public Quantization / Dequantization --------------------------------------------------------- */

int lp_layout_quantize(
    const int32_t          *src,
    const lp_tensor_desc_t *dst_desc,
    uint8_t                *dst,
    const lp_quant_desc_t  *quant)
{
    lp_lview_t dv;
    int64_t    zp;
    uint64_t   i;
    int        rc;

    if (src == NULL || dst_desc == NULL || dst == NULL || quant == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    rc = lp_quant_check_desc(quant);
    if (rc != LITENPU_OK) {
        return rc;
    }
    rc = lp_layout_build_view(dst_desc, &dv);
    if (rc != LITENPU_OK) {
        return rc;
    }
    rc = lp_view_require_layout(&dv);
    if (rc != LITENPU_OK) {
        return rc;
    }
    if (dv.is_int == 0u) {
        return LITENPU_ERR_UNSUPPORTED_DTYPE;
    }
    if (dv.count == 0ULL) {
        return LITENPU_OK;
    }
    zp = (quant->mode == (uint8_t)LP_QUANT_NONE) ? 0LL : (int64_t)quant->zero_point;
    if (dv.packed4 != 0u) {
        rc = lp_view_clear_packed(&dv, dst);
        if (rc != LITENPU_OK) {
            return rc;
        }
    }
    for (i = 0ULL; i < dv.count; ++i) {
        uint32_t c[LP_MAX_DIMS];
        int64_t  val = (int64_t)src[(size_t)i] + zp;
        rc = lp_view_coords_from_linear(&dv, i, c);
        if (rc != LITENPU_OK) {
            return rc;
        }
        rc = lp_view_write_int(&dv, dst, c, val);
        if (rc != LITENPU_OK) {
            return rc;
        }
    }
    return LITENPU_OK;
}

int lp_layout_dequantize(
    const uint8_t          *src,
    const lp_tensor_desc_t *src_desc,
    int32_t                *dst,
    const lp_quant_desc_t  *quant)
{
    lp_lview_t sv;
    int64_t    zp;
    uint64_t   i;
    int        rc;

    if (src == NULL || src_desc == NULL || dst == NULL || quant == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    rc = lp_quant_check_desc(quant);
    if (rc != LITENPU_OK) {
        return rc;
    }
    rc = lp_layout_build_view(src_desc, &sv);
    if (rc != LITENPU_OK) {
        return rc;
    }
    rc = lp_view_require_layout(&sv);
    if (rc != LITENPU_OK) {
        return rc;
    }
    if (sv.is_int == 0u) {
        return LITENPU_ERR_UNSUPPORTED_DTYPE;
    }
    if (sv.count == 0ULL) {
        return LITENPU_OK;
    }
    zp = (quant->mode == (uint8_t)LP_QUANT_NONE) ? 0LL : (int64_t)quant->zero_point;
    for (i = 0ULL; i < sv.count; ++i) {
        uint32_t c[LP_MAX_DIMS];
        int64_t  val = 0;
        rc = lp_view_coords_from_linear(&sv, i, c);
        if (rc != LITENPU_OK) {
            return rc;
        }
        rc = lp_view_read_int(&sv, src, c, &val);
        if (rc != LITENPU_OK) {
            return rc;
        }
        val -= zp;
        if (val < -2147483648LL) {
            val = -2147483648LL;
        } else if (val > 2147483647LL) {
            val = 2147483647LL;
        }
        dst[(size_t)i] = (int32_t)val;
    }
    return LITENPU_OK;
}

/* Public Im2col & Spatial Padding -------------------------------------------------------------- */

static int lp_im2col_fill_zero_all(
    const lp_lview_t *dv,
    uint8_t          *dst)
{
    uint64_t i;
    int      rc;

    if (dv->packed4 != 0u) {
        rc = lp_view_clear_packed(dv, dst);
        if (rc != LITENPU_OK) {
            return rc;
        }
        return LITENPU_OK;
    }
    for (i = 0ULL; i < dv->count; ++i) {
        uint32_t dc[LP_MAX_DIMS];
        rc = lp_view_coords_from_linear(dv, i, dc);
        if (rc != LITENPU_OK) {
            return rc;
        }
        rc = lp_view_write_zero(dv, dst, dc);
        if (rc != LITENPU_OK) {
            return rc;
        }
    }
    return LITENPU_OK;
}

int lp_layout_im2col(
    const uint8_t          *src,
    const lp_tensor_desc_t *src_desc,
    uint8_t                *dst,
    const lp_tensor_desc_t *dst_desc,
    uint32_t                kh,
    uint32_t                kw,
    uint32_t                stride_h,
    uint32_t                stride_w,
    uint32_t                pad_t,
    uint32_t                pad_l,
    uint32_t                dil_h,
    uint32_t                dil_w)
{
    lp_lview_t sv;
    lp_lview_t dv;
    uint32_t   n_batch = 1u;
    uint32_t   in_h;
    uint32_t   in_w;
    uint32_t   in_c;
    uint64_t   span_h;
    uint64_t   span_w;
    uint32_t   out_h = 0u;
    uint32_t   out_w = 0u;
    uint32_t   k_cols;
    uint32_t   k_expected;
    uint32_t   dst_mode = 0u; /* 2: [M,K], 3: [OH,OW,K], 4: [N,OH,OW,K] */
    uint32_t   n_out;
    uint64_t   oh_i;
    uint64_t   ow_i;
    int        rc;

    if (src_desc == NULL || dst_desc == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (kh == 0u || kw == 0u || stride_h == 0u || stride_w == 0u ||
        dil_h == 0u || dil_w == 0u) {
        return LITENPU_ERR_INVALID_ARG;
    }
    rc = lp_layout_build_view(src_desc, &sv);
    if (rc != LITENPU_OK) {
        return rc;
    }
    rc = lp_layout_build_view(dst_desc, &dv);
    if (rc != LITENPU_OK) {
        return rc;
    }
    rc = lp_view_require_layout(&sv);
    if (rc != LITENPU_OK) {
        return rc;
    }
    rc = lp_view_require_layout(&dv);
    if (rc != LITENPU_OK) {
        return rc;
    }
    if (sv.ndim == 3u) {
        n_batch = 1u;
        in_h    = sv.dims[0];
        in_w    = sv.dims[1];
        in_c    = sv.dims[2];
    } else if (sv.ndim == 4u) {
        n_batch = sv.dims[0];
        in_h    = sv.dims[1];
        in_w    = sv.dims[2];
        in_c    = sv.dims[3];
    } else {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (in_h == 0u || in_w == 0u || in_c == 0u || n_batch == 0u) {
        return LITENPU_ERR_INVALID_ARG;
    }
    span_h = (uint64_t)(kh - 1u) * (uint64_t)dil_h + 1ULL;
    span_w = (uint64_t)(kw - 1u) * (uint64_t)dil_w + 1ULL;
    if ((uint64_t)kh * (uint64_t)kw > 0xFFFFFFFFULL / (uint64_t)in_c) {
        return LITENPU_ERR_BOUNDS;
    }
    k_expected = kh * kw * in_c;

    dst_mode = dv.ndim;
    if (dst_mode == 2u) {
        uint64_t rows = (uint64_t)dv.dims[0];
        uint64_t sym_num_h = (uint64_t)in_h + 2ULL * (uint64_t)pad_t;
        uint64_t sym_num_w = (uint64_t)in_w + 2ULL * (uint64_t)pad_l;
        uint64_t asym_num_h = (uint64_t)in_h + (uint64_t)pad_t;
        uint64_t asym_num_w = (uint64_t)in_w + (uint64_t)pad_l;
        uint64_t sym_oh;
        uint64_t sym_ow;
        uint64_t asym_oh;
        uint64_t asym_ow;
        uint64_t sym_rows;
        uint64_t asym_rows;

        sym_oh = (sym_num_h >= span_h) ? ((sym_num_h - span_h) / (uint64_t)stride_h + 1ULL) : 0ULL;
        sym_ow = (sym_num_w >= span_w) ? ((sym_num_w - span_w) / (uint64_t)stride_w + 1ULL) : 0ULL;
        asym_oh = (asym_num_h >= span_h) ? ((asym_num_h - span_h) / (uint64_t)stride_h + 1ULL) : 0ULL;
        asym_ow = (asym_num_w >= span_w) ? ((asym_num_w - span_w) / (uint64_t)stride_w + 1ULL) : 0ULL;
        if ((uint64_t)n_batch != 0ULL &&
            sym_oh > (UINT64_MAX / (uint64_t)n_batch)) {
            return LITENPU_ERR_BOUNDS;
        }
        sym_rows = (uint64_t)n_batch * sym_oh * sym_ow;
        asym_rows = (uint64_t)n_batch * asym_oh * asym_ow;
        if (rows == sym_rows) {
            out_h = (uint32_t)sym_oh;
            out_w = (uint32_t)sym_ow;
        } else if (rows == asym_rows) {
            out_h = (uint32_t)asym_oh;
            out_w = (uint32_t)asym_ow;
        } else if (rows >= sym_rows) {
            out_h = (uint32_t)sym_oh;
            out_w = (uint32_t)sym_ow;
        } else if (rows >= asym_rows) {
            out_h = (uint32_t)asym_oh;
            out_w = (uint32_t)asym_ow;
        } else {
            return LITENPU_ERR_BOUNDS;
        }
        k_cols = dv.dims[1];
        n_out  = 1u;
    } else if (dst_mode == 3u) {
        if (n_batch != 1u) {
            return LITENPU_ERR_INVALID_ARG;
        }
        out_h  = dv.dims[0];
        out_w  = dv.dims[1];
        k_cols = dv.dims[2];
        n_out  = 1u;
    } else if (dst_mode == 4u) {
        out_h  = dv.dims[1];
        out_w  = dv.dims[2];
        k_cols = dv.dims[3];
        if (dv.dims[0] < n_batch) {
            return LITENPU_ERR_BOUNDS;
        }
        n_out = n_batch;
    } else {
        return LITENPU_ERR_INVALID_ARG;
    }
    (void)n_out;
    if (k_cols < k_expected) {
        return LITENPU_ERR_BOUNDS;
    }
    if (sv.count == 0ULL || dv.count == 0ULL) {
        return LITENPU_OK;
    }
    if (src == NULL || dst == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    rc = lp_im2col_fill_zero_all(&dv, dst);
    if (rc != LITENPU_OK) {
        return rc;
    }
    for (oh_i = 0ULL; oh_i < (uint64_t)out_h; ++oh_i) {
        for (ow_i = 0ULL; ow_i < (uint64_t)out_w; ++ow_i) {
            uint32_t n;
            for (n = 0u; n < n_batch; ++n) {
                uint32_t r;
                for (r = 0u; r < kh; ++r) {
                    int64_t ih = (int64_t)oh_i * (int64_t)stride_h -
                                 (int64_t)pad_t +
                                 (int64_t)r * (int64_t)dil_h;
                    if (ih < 0 || ih >= (int64_t)in_h) {
                        continue;
                    }
                    {
                        uint32_t s;
                        for (s = 0u; s < kw; ++s) {
                            int64_t iw = (int64_t)ow_i * (int64_t)stride_w -
                                         (int64_t)pad_l +
                                         (int64_t)s * (int64_t)dil_w;
                            uint32_t c;
                            if (iw < 0 || iw >= (int64_t)in_w) {
                                continue;
                            }
                            for (c = 0u; c < in_c; ++c) {
                                uint32_t sc[LP_MAX_DIMS];
                                uint32_t dc[LP_MAX_DIMS];
                                uint32_t k_idx = (r * kw + s) * in_c + c;
                                if (sv.ndim == 4u) {
                                    sc[0] = n;
                                    sc[1] = (uint32_t)ih;
                                    sc[2] = (uint32_t)iw;
                                    sc[3] = c;
                                } else {
                                    sc[0] = (uint32_t)ih;
                                    sc[1] = (uint32_t)iw;
                                    sc[2] = c;
                                }
                                if (dst_mode == 2u) {
                                    uint64_t row = (uint64_t)n *
                                                   (uint64_t)out_h *
                                                   (uint64_t)out_w +
                                                   oh_i * (uint64_t)out_w + ow_i;
                                    dc[0] = (uint32_t)row;
                                    dc[1] = k_idx;
                                } else if (dst_mode == 3u) {
                                    dc[0] = (uint32_t)oh_i;
                                    dc[1] = (uint32_t)ow_i;
                                    dc[2] = k_idx;
                                } else {
                                    dc[0] = n;
                                    dc[1] = (uint32_t)oh_i;
                                    dc[2] = (uint32_t)ow_i;
                                    dc[3] = k_idx;
                                }
                                rc = lp_view_copy_elem(&sv, src, sc, &dv, dst, dc);
                                if (rc != LITENPU_OK) {
                                    return rc;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    return LITENPU_OK;
}

int lp_layout_pad(
    const uint8_t          *src,
    const lp_tensor_desc_t *src_desc,
    uint8_t                *dst,
    const lp_tensor_desc_t *dst_desc,
    uint32_t                pad_t,
    uint32_t                pad_l,
    uint32_t                pad_b,
    uint32_t                pad_r,
    int32_t                 pad_value)
{
    lp_lview_t sv;
    lp_lview_t dv;
    uint32_t   spatial_h_dim;
    uint32_t   spatial_w_dim;
    uint32_t   rank;
    uint32_t   in_h;
    uint32_t   in_w;
    uint64_t   out_h;
    uint64_t   out_w;
    uint64_t   i;
    int        rc;

    if (src_desc == NULL || dst_desc == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    rc = lp_layout_build_view(src_desc, &sv);
    if (rc != LITENPU_OK) {
        return rc;
    }
    rc = lp_layout_build_view(dst_desc, &dv);
    if (rc != LITENPU_OK) {
        return rc;
    }
    rc = lp_view_require_layout(&sv);
    if (rc != LITENPU_OK) {
        return rc;
    }
    rc = lp_view_require_layout(&dv);
    if (rc != LITENPU_OK) {
        return rc;
    }
    if (sv.is_int == 0u || dv.is_int == 0u) {
        return LITENPU_ERR_UNSUPPORTED_DTYPE;
    }
    if (sv.ndim != dv.ndim) {
        return LITENPU_ERR_INVALID_ARG;
    }
    rank = sv.ndim;
    if (rank == 2u) {
        spatial_h_dim = 0u;
        spatial_w_dim = 1u;
    } else if (rank == 3u) {
        spatial_h_dim = 0u;
        spatial_w_dim = 1u;
    } else if (rank == 4u) {
        spatial_h_dim = 1u;
        spatial_w_dim = 2u;
    } else {
        return LITENPU_ERR_INVALID_ARG;
    }
    in_h = sv.dims[spatial_h_dim];
    in_w = sv.dims[spatial_w_dim];
    out_h = (uint64_t)in_h + (uint64_t)pad_t + (uint64_t)pad_b;
    out_w = (uint64_t)in_w + (uint64_t)pad_l + (uint64_t)pad_r;
    if (out_h > 0xFFFFFFFFULL || out_w > 0xFFFFFFFFULL) {
        return LITENPU_ERR_BOUNDS;
    }
    if ((uint64_t)dv.dims[spatial_h_dim] < out_h ||
        (uint64_t)dv.dims[spatial_w_dim] < out_w) {
        return LITENPU_ERR_BOUNDS;
    }
    if (rank == 4u && (dv.dims[0] < sv.dims[0] || dv.dims[3] < sv.dims[3])) {
        return LITENPU_ERR_BOUNDS;
    }
    if (rank == 3u && dv.dims[2] < sv.dims[2]) {
        return LITENPU_ERR_BOUNDS;
    }
    if (sv.count == 0ULL || dv.count == 0ULL) {
        return LITENPU_OK;
    }
    if (src == NULL || dst == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (dv.packed4 != 0u) {
        rc = lp_view_clear_packed(&dv, dst);
        if (rc != LITENPU_OK) {
            return rc;
        }
    }
    for (i = 0ULL; i < dv.count; ++i) {
        uint32_t dc[LP_MAX_DIMS];
        rc = lp_view_coords_from_linear(&dv, i, dc);
        if (rc != LITENPU_OK) {
            return rc;
        }
        rc = lp_view_write_int(&dv, dst, dc, (int64_t)pad_value);
        if (rc != LITENPU_OK) {
            return rc;
        }
    }
    rc = lp_fill_row_padding(&dv, dst, pad_value);
    if (rc != LITENPU_OK) {
        return rc;
    }
    for (i = 0ULL; i < sv.count; ++i) {
        uint32_t sc[LP_MAX_DIMS];
        uint32_t dc[LP_MAX_DIMS];
        uint32_t d;
        rc = lp_view_coords_from_linear(&sv, i, sc);
        if (rc != LITENPU_OK) {
            return rc;
        }
        for (d = 0u; d < rank; ++d) {
            dc[d] = sc[d];
        }
        dc[spatial_h_dim] = (uint32_t)((uint64_t)sc[spatial_h_dim] + (uint64_t)pad_t);
        dc[spatial_w_dim] = (uint32_t)((uint64_t)sc[spatial_w_dim] + (uint64_t)pad_l);
        rc = lp_view_copy_elem(&sv, src, sc, &dv, dst, dc);
        if (rc != LITENPU_OK) {
            return rc;
        }
    }
    return LITENPU_OK;
}
