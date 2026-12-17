/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Approved freestanding pure layout primitives for runtime IO prepack, row
 * geometry, epilogue record layout, packed-weight/group geometry and legacy
 * direct-API layout preparation (ADR-0011 §7). No global/static mutable state,
 * no allocation, no libc/OS/backend I/O and no dynamic hooks/callbacks.
 */

#include "litenpu_types.h"

#include "litenpu_package.h"
#include "litenpu_layout.h"
#include "litenpu_layout_view.h"

/* Static Checked-Arithmetic Helpers ------------------------------------------------------------ */

static int lrt_mul_u64(uint64_t a, uint64_t b, uint64_t *out)
{
    if (out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (a != 0ULL && b > (UINT64_MAX / a)) {
        return LITENPU_ERR_BOUNDS;
    }
    *out = a * b;
    return LITENPU_OK;
}

static int lrt_add_u64(uint64_t a, uint64_t b, uint64_t *out)
{
    if (out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (a > (UINT64_MAX - b)) {
        return LITENPU_ERR_BOUNDS;
    }
    *out = a + b;
    return LITENPU_OK;
}

static int lrt_mul_u32_to_u64(uint32_t a, uint32_t b, uint64_t *out)
{
    return lrt_mul_u64((uint64_t)a, (uint64_t)b, out);
}

/* Row Byte-Width / Element-Span / Packed-4 Helpers --------------------------------------------- */

int lp_layout_row_logical_bytes(
    uint32_t  cols,
    uint32_t  elem_bytes,
    uint32_t *bytes_out)
{
    uint64_t bytes;

    if (bytes_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *bytes_out = 0u;
    if (lrt_mul_u32_to_u64(cols, elem_bytes, &bytes) != LITENPU_OK ||
        bytes > 0xFFFFFFFFULL) {
        return LITENPU_ERR_BOUNDS;
    }
    *bytes_out = (uint32_t)bytes;
    return LITENPU_OK;
}

int lp_layout_row_stride_bytes(
    uint32_t  stride_elems,
    uint32_t  elem_bytes,
    uint32_t *bytes_out)
{
    return lp_layout_row_logical_bytes(stride_elems, elem_bytes, bytes_out);
}

int lp_layout_rows_span_elems(
    uint32_t  rows,
    uint32_t  cols,
    uint32_t  elem_bytes,
    uint32_t  row_stride_elems,
    int       fill_row_tail,
    uint64_t *span_out)
{
    uint32_t cols_bytes = 0u;
    uint32_t stride_bytes = 0u;
    int      rc;

    if (span_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *span_out = 0ULL;
    rc = lp_layout_row_logical_bytes(cols, elem_bytes, &cols_bytes);
    if (rc != LITENPU_OK) {
        return rc;
    }
    if (row_stride_elems != 0u) {
        rc = lp_layout_row_stride_bytes(row_stride_elems, elem_bytes,
                                        &stride_bytes);
        if (rc != LITENPU_OK) {
            return rc;
        }
    }
    return lp_layout_rows_span_bytes(rows, cols_bytes, stride_bytes,
                                     fill_row_tail, span_out);
}

int lp_layout_row_has_tail(
    uint32_t row_stride_bytes,
    uint32_t cols,
    uint32_t elem_bytes,
    int     *has_tail_out)
{
    uint64_t logical;

    if (has_tail_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *has_tail_out = 0;
    logical = (uint64_t)cols * (uint64_t)elem_bytes;
    if ((uint64_t)row_stride_bytes > logical) {
        *has_tail_out = 1;
    }
    return LITENPU_OK;
}

int lp_layout_packed4_row_bytes(
    uint64_t  count,
    uint64_t *row_bytes_out)
{
    if (row_bytes_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *row_bytes_out = 0ULL;
    if (count > (UINT64_MAX - 1ULL)) {
        return LITENPU_ERR_BOUNDS;
    }
    *row_bytes_out = (count + 1ULL) >> 1;
    return LITENPU_OK;
}

int lp_layout_where_row_span(
    uint32_t  rows,
    uint32_t  cols,
    uint32_t  elem_bytes,
    uint32_t  row_stride_bytes,
    uint32_t  bcast_code,
    uint64_t *span_out)
{
    uint32_t cols_bytes = 0u;
    int      rc;

    if (span_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *span_out = 0ULL;
    rc = lp_layout_row_logical_bytes(cols, elem_bytes, &cols_bytes);
    if (rc != LITENPU_OK) {
        return rc;
    }
    switch (bcast_code) {
    case 0u:
        return lp_layout_rows_span_bytes(rows, cols_bytes,
                                         row_stride_bytes, 0, span_out);
    case 1u:
        *span_out = (uint64_t)cols_bytes;
        return LITENPU_OK;
    case 2u:
        return lp_layout_rows_span_bytes(rows, elem_bytes,
                                         row_stride_bytes, 0, span_out);
    default:
        *span_out = (uint64_t)elem_bytes;
        return LITENPU_OK;
    }
}

/* Normalized Row Geometry From Frozen Tensor Descriptor ---------------------------------------- */

int lp_layout_row_geom_from_desc(
    const lp_tensor_desc_t *td,
    uint64_t                span_byte_len,
    uint64_t                logical_byte_size,
    lp_layout_row_geom_t   *out)
{
    lp_dtype_info_t dt;
    uint64_t        cols;
    uint64_t        row_bytes;
    uint64_t        stride;
    int             rc;

    if (td == NULL || out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    out->row_bytes = 0ULL;
    out->row_stride = 0ULL;
    out->row_padded = 0;
    out->tail_padded = 0;
    out->requires_canonicalize = 0;
    if (td->layout_kind > (uint8_t)LP_LAYOUT_ONCHIP) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if (td->layout_kind == (uint8_t)LP_LAYOUT_TILED_BLOCKED ||
        td->layout_kind == (uint8_t)LP_LAYOUT_ONCHIP) {
        return LITENPU_ERR_UNSUPPORTED_OP;
    }
    if (td->layout_kind != (uint8_t)LP_LAYOUT_RAW &&
        td->layout_kind != (uint8_t)LP_LAYOUT_PADDED_ROW) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if (td->ndim >= 2u && td->dims[1] > 0u) {
        cols = (uint64_t)td->dims[1];
    } else if (td->valid_n > 0u) {
        cols = (uint64_t)td->valid_n;
    } else {
        cols = 0ULL;
    }
    if (cols > 0ULL) {
        rc = lp_dtype_lookup(td->dtype, &dt);
        if (rc != LITENPU_OK) {
            return LITENPU_ERR_UNSUPPORTED_DTYPE;
        }
        if (dt.packed4 != 0u) {
            rc = lp_layout_packed4_row_bytes(cols, &row_bytes);
            if (rc != LITENPU_OK) {
                return rc;
            }
        } else {
            if (dt.elem_bytes == 0u) {
                return LITENPU_ERR_UNSUPPORTED_DTYPE;
            }
            if (cols > (UINT64_MAX / (uint64_t)dt.elem_bytes)) {
                return LITENPU_ERR_BOUNDS;
            }
            row_bytes = cols * (uint64_t)dt.elem_bytes;
        }
    } else {
        row_bytes = 0ULL;
    }
    stride = (uint64_t)td->row_stride_bytes;
    if (stride == 0ULL) {
        stride = row_bytes;
    }
    if (row_bytes > 0ULL && stride < row_bytes) {
        return LITENPU_ERR_BAD_PLAN;
    }
    out->row_bytes = row_bytes;
    out->row_stride = stride;
    out->row_padded = (td->layout_kind == (uint8_t)LP_LAYOUT_PADDED_ROW) ||
                      (row_bytes > 0ULL && stride > row_bytes);
    out->tail_padded = (span_byte_len > logical_byte_size) ? 1 : 0;
    out->requires_canonicalize = (out->row_padded != 0 ||
                                  out->tail_padded != 0) ? 1 : 0;
    return LITENPU_OK;
}

/* IO Prepack Geometry & Two-Phase Row Copy/Pad ------------------------------------------------- */

int lp_layout_io_logical_channels(
    uint32_t       ndim,
    const uint32_t *shape,
    uint8_t        layout,
    uint32_t      *ch_out)
{
    if (shape == NULL || ch_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *ch_out = 0u;
    if (ndim == 0u || ndim > 4u) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if ((layout == (uint8_t)LITENPU_IO_LAYOUT_NCHW ||
         layout == (uint8_t)LITENPU_IO_LAYOUT_NCL) && ndim >= 2u) {
        *ch_out = shape[1];
        return LITENPU_OK;
    }
    *ch_out = shape[ndim - 1u];
    return LITENPU_OK;
}

int lp_layout_io_logical_rows(
    uint32_t       ndim,
    const uint32_t *shape,
    uint8_t        layout,
    uint32_t      *rows_out)
{
    uint64_t rows = 1ULL;
    uint32_t i;
    int      rc;

    if (shape == NULL || rows_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *rows_out = 0u;
    if (ndim == 0u || ndim > 4u) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (layout == (uint8_t)LITENPU_IO_LAYOUT_NCHW && ndim >= 4u) {
        rc = lrt_mul_u32_to_u64(shape[0], shape[2], &rows);
        if (rc == LITENPU_OK) {
            rc = lrt_mul_u32_to_u64((uint32_t)rows, shape[3], &rows);
        }
        if (rc != LITENPU_OK) {
            return rc;
        }
    } else if (layout == (uint8_t)LITENPU_IO_LAYOUT_NCHW && ndim == 3u) {
        rc = lrt_mul_u32_to_u64(shape[0], shape[2], &rows);
        if (rc != LITENPU_OK) {
            return rc;
        }
    } else if (layout == (uint8_t)LITENPU_IO_LAYOUT_NCL && ndim >= 3u) {
        rc = lrt_mul_u32_to_u64(shape[0], shape[2], &rows);
        if (rc != LITENPU_OK) {
            return rc;
        }
    } else {
        uint32_t ch = 0u;
        rc = lp_layout_io_logical_channels(ndim, shape, layout, &ch);
        if (rc != LITENPU_OK || ch == 0u) {
            return (rc != LITENPU_OK) ? rc : LITENPU_ERR_INVALID_ARG;
        }
        rows = 1ULL;
        for (i = 0u; i < (ndim - 1u); ++i) {
            rc = lrt_mul_u32_to_u64((uint32_t)rows, shape[i], &rows);
            if (rc != LITENPU_OK) {
                return rc;
            }
        }
    }
    if (rows == 0ULL || rows > 0xFFFFFFFFULL) {
        return LITENPU_ERR_BOUNDS;
    }
    *rows_out = (uint32_t)rows;
    return LITENPU_OK;
}

int lp_layout_io_storage_bytes(
    uint32_t       prepack_kind,
    uint8_t        dtype,
    uint32_t       ndim,
    const uint32_t *shape,
    uint8_t        layout,
    uint32_t       row_stride_bytes,
    uint32_t       byte_size,
    uint32_t      *storage_bytes_out)
{
    uint32_t ch = 0u;
    uint32_t rows = 0u;
    uint64_t logical;
    uint64_t storage;
    int      rc;

    if (shape == NULL || storage_bytes_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *storage_bytes_out = 0u;
    if (prepack_kind == (uint32_t)LITENPU_IO_PREPACK_NONE) {
        *storage_bytes_out = byte_size;
        return LITENPU_OK;
    }
    if (prepack_kind != (uint32_t)LITENPU_IO_PREPACK_CH_PAD_NHWC) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (dtype != (uint8_t)LITENPU_DTYPE_INT8 &&
        dtype != (uint8_t)LITENPU_DTYPE_UINT8) {
        return LITENPU_ERR_UNSUPPORTED_DTYPE;
    }
    rc = lp_layout_io_logical_rows(ndim, shape, layout, &rows);
    if (rc != LITENPU_OK) {
        return rc;
    }
    rc = lp_layout_io_logical_channels(ndim, shape, layout, &ch);
    if (rc != LITENPU_OK || ch == 0u || rows == 0u) {
        return (rc != LITENPU_OK) ? rc : LITENPU_ERR_INVALID_ARG;
    }
    if (row_stride_bytes < ch) {
        return LITENPU_ERR_BOUNDS;
    }
    logical = (uint64_t)rows * (uint64_t)ch;
    if ((uint64_t)byte_size != logical) {
        return LITENPU_ERR_BOUNDS;
    }
    storage = (uint64_t)rows * (uint64_t)row_stride_bytes;
    if (storage > 0xFFFFFFFFULL) {
        return LITENPU_ERR_BOUNDS;
    }
    *storage_bytes_out = (uint32_t)storage;
    return LITENPU_OK;
}

static void lrt_bulk_fill_u8(uint8_t *dst, uint8_t value, size_t count)
{
    size_t    i = 0u;
    size_t    w = sizeof(uintptr_t);
    uintptr_t a;
    uintptr_t word;

    if (dst == NULL || count == 0u) {
        return;
    }
    a = (uintptr_t)dst;
    word = (uintptr_t)value * ((~(uintptr_t)0u) / (uintptr_t)0xFFu);
    while (i < count && ((a + (uintptr_t)i) & (uintptr_t)(w - 1u)) != 0u) {
        dst[i] = value;
        ++i;
    }
    while ((count - i) >= w) {
        *(uintptr_t *)(void *)(dst + i) = word;
        i += w;
    }
    while (i < count) {
        dst[i] = value;
        ++i;
    }
}

static void lrt_bulk_copy_fwd_u8(uint8_t *dst, const uint8_t *src, size_t count)
{
    uintptr_t da = (uintptr_t)dst;
    uintptr_t sa = (uintptr_t)src;
    size_t    i = 0u;
    size_t    w = sizeof(uintptr_t);

    if (((da ^ sa) & (uintptr_t)(w - 1u)) == 0u) {
        while (i < count && ((da + (uintptr_t)i) & (uintptr_t)(w - 1u)) != 0u) {
            dst[i] = src[i];
            ++i;
        }
        while ((count - i) >= w) {
            uintptr_t v = *(const uintptr_t *)(const void *)(src + i);
            *(uintptr_t *)(void *)(dst + i) = v;
            i += w;
        }
    }
    while (i < count) {
        dst[i] = src[i];
        ++i;
    }
}

static void lrt_bulk_copy_bwd_u8(uint8_t *dst, const uint8_t *src, size_t count)
{
    uintptr_t da = (uintptr_t)dst;
    uintptr_t sa = (uintptr_t)src;
    size_t    i = count;
    size_t    w = sizeof(uintptr_t);

    if (((da ^ sa) & (uintptr_t)(w - 1u)) == 0u) {
        while (i > 0u && ((da + (uintptr_t)i) & (uintptr_t)(w - 1u)) != 0u) {
            --i;
            dst[i] = src[i];
        }
        while (i >= w) {
            uintptr_t v;
            i -= w;
            v = *(const uintptr_t *)(const void *)(src + i);
            *(uintptr_t *)(void *)(dst + i) = v;
        }
    }
    while (i > 0u) {
        --i;
        dst[i] = src[i];
    }
}

static void lrt_bulk_move_u8(uint8_t *dst, const uint8_t *src, size_t count)
{
    uintptr_t da;
    uintptr_t sa;
    size_t    i;

    if (dst == src || count == 0u) {
        return;
    }
    da = (uintptr_t)dst;
    sa = (uintptr_t)src;
    if (da > sa && ((da - sa) < (uintptr_t)count)) {
        for (i = count; i > 0u; --i) {
            dst[i - 1u] = src[i - 1u];
        }
        return;
    }
    if (da < sa && ((sa - da) < (uintptr_t)count)) {
        for (i = 0u; i < count; ++i) {
            dst[i] = src[i];
        }
        return;
    }
    lrt_bulk_copy_fwd_u8(dst, src, count);
}

int lp_layout_prepack_rows_u8(
    const uint8_t *src,
    uint8_t       *dst,
    uint32_t       rows,
    uint32_t       logical_ch,
    uint32_t       row_stride,
    uint8_t        pad_value)
{
    uintptr_t s_base;
    uintptr_t d_base;
    uint32_t  ri;
    uint64_t  s_span;
    uint64_t  d_span;
    uint64_t  s_end;
    uint64_t  d_end;

    if (src == NULL || dst == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (rows == 0u || logical_ch == 0u || row_stride < logical_ch) {
        return LITENPU_ERR_INVALID_ARG;
    }
    s_span = (uint64_t)rows * (uint64_t)logical_ch;
    d_span = (uint64_t)rows * (uint64_t)row_stride;
    if (s_span > (uint64_t)(~(size_t)0) ||
        d_span > (uint64_t)(~(size_t)0)) {
        return LITENPU_ERR_BOUNDS;
    }
    s_base = (uintptr_t)src;
    d_base = (uintptr_t)dst;
    s_end  = (uint64_t)s_base + s_span;
    d_end  = (uint64_t)d_base + d_span;
    if (s_end < (uint64_t)s_base || d_end < (uint64_t)d_base) {
        return LITENPU_ERR_BOUNDS;
    }
    if (s_end <= (uint64_t)d_base || d_end <= (uint64_t)s_base) {
        /* Overlap-free fast path: copy each logical row and fill its trailing
         * pad in one forward row-major pass. */
        for (ri = 0u; ri < rows; ++ri) {
            size_t s_off = (size_t)ri * (size_t)logical_ch;
            size_t d_off = (size_t)ri * (size_t)row_stride;
            lrt_bulk_copy_fwd_u8(dst + d_off, src + s_off,
                                 (size_t)logical_ch);
            if (row_stride > logical_ch) {
                lrt_bulk_fill_u8(dst + d_off + logical_ch, pad_value,
                                 (size_t)(row_stride - logical_ch));
            }
        }
        return LITENPU_OK;
    }
    for (ri = 0u; ri < rows; ++ri) {
        size_t    s_off = (size_t)ri * (size_t)logical_ch;
        size_t    d_off = (size_t)ri * (size_t)row_stride;
        uintptr_t s_row = s_base + (uintptr_t)s_off;
        uintptr_t d_row = d_base + (uintptr_t)d_off;
        if (d_row > s_row) {
            break;
        }
        if (d_row != s_row) {
            lrt_bulk_move_u8(dst + d_off, src + s_off, (size_t)logical_ch);
        }
    }
    for (ri = rows; ri > 0u; --ri) {
        uint32_t  r     = ri - 1u;
        size_t    s_off = (size_t)r * (size_t)logical_ch;
        size_t    d_off = (size_t)r * (size_t)row_stride;
        uintptr_t s_row = s_base + (uintptr_t)s_off;
        uintptr_t d_row = d_base + (uintptr_t)d_off;
        if (d_row <= s_row) {
            break;
        }
        lrt_bulk_copy_bwd_u8(dst + d_off, src + s_off, (size_t)logical_ch);
    }
    if (row_stride > logical_ch) {
        for (ri = 0u; ri < rows; ++ri) {
            size_t d_off = (size_t)ri * (size_t)row_stride;
            lrt_bulk_fill_u8(dst + d_off + logical_ch, pad_value,
                             (size_t)(row_stride - logical_ch));
        }
    }
    return LITENPU_OK;
}

static float lrt_prepack_ld_f32(const uint8_t *p)
{
    union {
        uint32_t u;
        float    f;
    } v;
    v.u = lp_ld32(p);
    return v.f;
}

static void lrt_prepack_write_elem(
    uint8_t       *dst_row,
    uint32_t       dst_c,
    const uint8_t *src_p,
    uint32_t       src_elem_b,
    uint8_t        dst_dtype,
    bool           needs_quant,
    float          scale,
    int32_t        zp)
{
    if (needs_quant) {
        float x = lrt_prepack_ld_f32(src_p);
        dst_row[dst_c] = lp_layout_quantize_f32_scalar(x, scale, zp, dst_dtype);
    } else if (src_elem_b == 1u) {
        dst_row[dst_c] = src_p[0];
    } else {
        uint32_t b;
        for (b = 0u; b < src_elem_b; ++b) {
            dst_row[dst_c + b] = src_p[b];
        }
    }
}

int lp_layout_prepack_view_u8(
    const lp_prepack_view_t *view,
    const uint8_t           *src,
    uint8_t                 *dst,
    uint64_t                 dst_bytes)
{
    uint32_t rows;
    uint32_t ch;
    uint32_t rs;
    uint32_t pad;
    uint32_t src_eb;
    uint8_t  dst_dt;
    bool     needs_quant;
    float    scale;
    int32_t  zp;
    uint64_t need;
    uint64_t span64;
    uint32_t r;

    if (view == NULL || src == NULL || dst == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (view->prepack_kind != (uint8_t)LITENPU_IO_PREPACK_CH_PAD_NHWC ||
        (view->dst_dtype != (uint8_t)LITENPU_DTYPE_INT8 &&
         view->dst_dtype != (uint8_t)LITENPU_DTYPE_UINT8)) {
        return LITENPU_ERR_BAD_ABI;
    }
    rows = view->rows;
    ch   = view->channels;
    rs   = view->row_stride_bytes;
    pad  = view->pad_value;
    src_eb = view->src_elem_bytes;
    dst_dt = view->dst_dtype;
    needs_quant = (view->needs_quant != 0u);
    scale = view->scale;
    zp    = view->zero_point;
    if (rows == 0u || ch == 0u || rs < ch || src_eb == 0u) {
        return LITENPU_ERR_BAD_ABI;
    }
    if (needs_quant) {
        if (src_eb != 4u || !lp_layout_f32_scale_valid(scale)) {
            return LITENPU_ERR_INVALID_ARG;
        }
    } else if (src_eb != 1u) {
        return LITENPU_ERR_BAD_ABI;
    }
    if (lrt_mul_u32_to_u64(rows, rs, &need) != LITENPU_OK ||
        need > dst_bytes || need > (uint64_t)(~(size_t)0)) {
        return LITENPU_ERR_BOUNDS;
    }
    if (lrt_mul_u32_to_u64(rows, ch, &span64) != LITENPU_OK ||
        (!needs_quant && span64 > (uint64_t)(~(size_t)0)) ||
        (needs_quant &&
         (span64 > ((uint64_t)(~(size_t)0) >> 2u)))) {
        return LITENPU_ERR_BOUNDS;
    }

    if (view->layout_xform == (uint8_t)LP_LAYOUT_XFORM_NONE) {
        if (view->is_contiguous != 0u) {
            if (!needs_quant) {
                return lp_layout_prepack_rows_u8(src, dst, rows, ch, rs,
                                                 (uint8_t)pad);
            }
            for (r = 0u; r < rows; ++r) {
                const uint8_t *srow = src + (size_t)r * (size_t)ch * 4u;
                uint8_t       *drow = dst + (size_t)r * (size_t)rs;
                uint32_t       c;
                for (c = 0u; c < ch; ++c) {
                    float x = lrt_prepack_ld_f32(srow + (size_t)c * 4u);
                    drow[c] = lp_layout_quantize_f32_scalar(x, scale, zp,
                                                            dst_dt);
                }
                if (rs > ch) {
                    lrt_bulk_fill_u8(drow + ch, (uint8_t)pad,
                                     (size_t)(rs - ch));
                }
            }
            return LITENPU_OK;
        }
        {
            const int64_t *shape = view->shape;
            const int64_t *strides = view->byte_strides;
            int64_t        idx[LP_MAX_DIMS];
            uint32_t       ndim = view->ndim;
            uint32_t       r2;
            uint32_t       c2;
            uint32_t       d;

            if (shape == NULL || strides == NULL ||
                ndim == 0u || ndim > (uint32_t)LP_MAX_DIMS) {
                return LITENPU_ERR_INVALID_ARG;
            }
            for (d = 0u; d < ndim; ++d) {
                if (shape[d] <= 0 || strides[d] < 0) {
                    return LITENPU_ERR_INVALID_ARG;
                }
                idx[d] = 0;
            }
            for (r2 = 0u; r2 < rows; ++r2) {
                uint8_t *drow = dst + (size_t)r2 * (size_t)rs;
                for (c2 = 0u; c2 < ch; ++c2) {
                    uint64_t off = 0ULL;
                    for (d = 0u; d < ndim; ++d) {
                        off += (uint64_t)idx[d] *
                               (uint64_t)strides[d];
                    }
                    lrt_prepack_write_elem(drow, c2,
                                           src + (size_t)off,
                                           src_eb, dst_dt, needs_quant,
                                           scale, zp);
                    for (d = ndim; d > 0u; --d) {
                        uint32_t ax = d - 1u;
                        idx[ax] += 1;
                        if (idx[ax] < shape[ax]) {
                            break;
                        }
                        idx[ax] = 0;
                    }
                }
                if (rs > ch) {
                    lrt_bulk_fill_u8(drow + ch, (uint8_t)pad,
                                     (size_t)(rs - ch));
                }
            }
        }
        return LITENPU_OK;
    }
    if (view->layout_xform == (uint8_t)LP_LAYOUT_XFORM_NCHW_NHWC) {
        const int64_t *shape = view->shape;
        const int64_t *strides = view->byte_strides;
        uint64_t       n_dim;
        uint64_t       c_dim;
        uint64_t       h_dim;
        uint64_t       w_dim;
        uint64_t       s0 = 0ULL;
        uint64_t       s1 = 0ULL;
        uint64_t       s2 = 0ULL;
        uint64_t       s3 = 0ULL;
        uint64_t       prod = 0ULL;
        uint64_t       max_off = 0ULL;
        uint64_t       tmp = 0ULL;
        size_t         n;
        size_t         h;
        size_t         w;
        uint64_t       rows64 = (uint64_t)rows;

        if (shape == NULL || strides == NULL) {
            return LITENPU_ERR_NULL_PTR;
        }
        if (view->ndim != 4u) {
            return LITENPU_ERR_INVALID_ARG;
        }
        if (shape[0] <= 0 || shape[1] <= 0 || shape[2] <= 0 ||
            shape[3] <= 0 || strides[0] < 0 || strides[1] < 0 ||
            strides[2] < 0 || strides[3] < 0) {
            return LITENPU_ERR_INVALID_ARG;
        }
        n_dim = (uint64_t)shape[0];
        c_dim = (uint64_t)shape[1];
        h_dim = (uint64_t)shape[2];
        w_dim = (uint64_t)shape[3];
        if (c_dim != (uint64_t)ch) {
            return LITENPU_ERR_BOUNDS;
        }
        {
            bool all_zero = (strides[0] == 0 && strides[1] == 0 &&
                             strides[2] == 0 && strides[3] == 0);
            if (all_zero) {
                s3 = (uint64_t)src_eb;
                if (lrt_mul_u64(w_dim, s3, &s2) != LITENPU_OK ||
                    lrt_mul_u64(h_dim, s2, &s1) != LITENPU_OK ||
                    lrt_mul_u64(c_dim, s1, &s0) != LITENPU_OK) {
                    return LITENPU_ERR_BOUNDS;
                }
            } else {
                s3 = (uint64_t)strides[3];
                s2 = (uint64_t)strides[2];
                s1 = (uint64_t)strides[1];
                s0 = (uint64_t)strides[0];
            }
        }
        if (lrt_mul_u64(n_dim, h_dim, &prod) != LITENPU_OK ||
            lrt_mul_u64(prod, w_dim, &prod) != LITENPU_OK ||
            prod != rows64) {
            return LITENPU_ERR_BOUNDS;
        }
        max_off = 0ULL;
        if (lrt_mul_u64(n_dim - 1ULL, s0, &tmp) != LITENPU_OK ||
            lrt_add_u64(max_off, tmp, &max_off) != LITENPU_OK ||
            lrt_mul_u64(h_dim - 1ULL, s2, &tmp) != LITENPU_OK ||
            lrt_add_u64(max_off, tmp, &max_off) != LITENPU_OK ||
            lrt_mul_u64(w_dim - 1ULL, s3, &tmp) != LITENPU_OK ||
            lrt_add_u64(max_off, tmp, &max_off) != LITENPU_OK ||
            lrt_mul_u64(c_dim - 1ULL, s1, &tmp) != LITENPU_OK ||
            lrt_add_u64(max_off, tmp, &max_off) != LITENPU_OK ||
            max_off > (uint64_t)(~(size_t)0)) {
            return LITENPU_ERR_BOUNDS;
        }
        r = 0u;
        for (n = 0u; n < (size_t)n_dim; ++n) {
            uint64_t off_n = (uint64_t)n * s0;
            for (h = 0u; h < (size_t)h_dim; ++h) {
                uint64_t off_nh = off_n + (uint64_t)h * s2;
                for (w = 0u; w < (size_t)w_dim; ++w) {
                    uint64_t       off_nhw = off_nh + (uint64_t)w * s3;
                    uint8_t       *drow = dst + (size_t)r * (size_t)rs;
                    const uint8_t *src_row;
                    src_row = src + (size_t)off_nhw;
                    if (!needs_quant && s1 == 1ULL) {
                        lrt_bulk_copy_fwd_u8(drow, src_row, (size_t)ch);
                    } else {
                        uint32_t c;
                        for (c = 0u; c < ch; ++c) {
                            lrt_prepack_write_elem(drow, c,
                                                   src_row + (size_t)c * (size_t)s1,
                                                   src_eb, dst_dt, needs_quant,
                                                   scale, zp);
                        }
                    }
                    if (rs > ch) {
                        lrt_bulk_fill_u8(drow + ch, (uint8_t)pad,
                                         (size_t)(rs - ch));
                    }
                    r += 1u;
                }
            }
        }
        return (r == rows) ? LITENPU_OK : LITENPU_ERR_BOUNDS;
    }
    if (view->layout_xform == (uint8_t)LP_LAYOUT_XFORM_NCL_NLC) {
        const int64_t *shape = view->shape;
        const int64_t *strides = view->byte_strides;
        uint64_t       n_dim;
        uint64_t       c_dim;
        uint64_t       l_dim;
        uint64_t       s0 = 0ULL;
        uint64_t       s1 = 0ULL;
        uint64_t       s2 = 0ULL;
        uint64_t       prod = 0ULL;
        uint64_t       max_off = 0ULL;
        uint64_t       tmp = 0ULL;
        size_t         n;
        size_t         l;

        if (shape == NULL || strides == NULL) {
            return LITENPU_ERR_NULL_PTR;
        }
        if (view->ndim != 3u) {
            return LITENPU_ERR_INVALID_ARG;
        }
        if (shape[0] <= 0 || shape[1] <= 0 || shape[2] <= 0 ||
            strides[0] < 0 || strides[1] < 0 || strides[2] < 0) {
            return LITENPU_ERR_INVALID_ARG;
        }
        n_dim = (uint64_t)shape[0];
        c_dim = (uint64_t)shape[1];
        l_dim = (uint64_t)shape[2];
        if (c_dim != (uint64_t)ch) {
            return LITENPU_ERR_BOUNDS;
        }
        {
            bool all_zero = (strides[0] == 0 && strides[1] == 0 &&
                             strides[2] == 0);
            if (all_zero) {
                s2 = (uint64_t)src_eb;
                if (lrt_mul_u64(l_dim, s2, &s1) != LITENPU_OK ||
                    lrt_mul_u64(c_dim, s1, &s0) != LITENPU_OK) {
                    return LITENPU_ERR_BOUNDS;
                }
            } else {
                s2 = (uint64_t)strides[2];
                s1 = (uint64_t)strides[1];
                s0 = (uint64_t)strides[0];
            }
        }
        if (lrt_mul_u64(n_dim, l_dim, &prod) != LITENPU_OK ||
            prod != (uint64_t)rows) {
            return LITENPU_ERR_BOUNDS;
        }
        max_off = 0ULL;
        if (lrt_mul_u64(n_dim - 1ULL, s0, &tmp) != LITENPU_OK ||
            lrt_add_u64(max_off, tmp, &max_off) != LITENPU_OK ||
            lrt_mul_u64(l_dim - 1ULL, s2, &tmp) != LITENPU_OK ||
            lrt_add_u64(max_off, tmp, &max_off) != LITENPU_OK ||
            lrt_mul_u64(c_dim - 1ULL, s1, &tmp) != LITENPU_OK ||
            lrt_add_u64(max_off, tmp, &max_off) != LITENPU_OK ||
            max_off > (uint64_t)(~(size_t)0)) {
            return LITENPU_ERR_BOUNDS;
        }
        r = 0u;
        for (n = 0u; n < (size_t)n_dim; ++n) {
            uint64_t off_n = (uint64_t)n * s0;
            for (l = 0u; l < (size_t)l_dim; ++l) {
                uint64_t       off_nl = off_n + (uint64_t)l * s2;
                uint8_t       *drow = dst + (size_t)r * (size_t)rs;
                const uint8_t *src_l;
                src_l = src + (size_t)off_nl;
                if (!needs_quant && s1 == 1ULL) {
                    lrt_bulk_copy_fwd_u8(drow, src_l, (size_t)ch);
                } else {
                    uint32_t c;
                    for (c = 0u; c < ch; ++c) {
                        lrt_prepack_write_elem(drow, c,
                                               src_l + (size_t)c * (size_t)s1,
                                               src_eb, dst_dt, needs_quant,
                                               scale, zp);
                    }
                }
                if (rs > ch) {
                    lrt_bulk_fill_u8(drow + ch, (uint8_t)pad,
                                     (size_t)(rs - ch));
                }
                r += 1u;
            }
        }
        return (r == rows) ? LITENPU_OK : LITENPU_ERR_BOUNDS;
    }
    return LITENPU_ERR_INVALID_ARG;
}

void lp_layout_compact_rows_inplace(
    void    *buf,
    uint32_t num_rows,
    uint32_t valid_cols,
    uint32_t src_row_stride)
{
    uint8_t *b = (uint8_t *)buf;
    if (b == NULL || num_rows <= 1u || valid_cols == 0u ||
        src_row_stride <= valid_cols) {
        return;
    }
    (void)lp_layout_copy_rows_compact(
        b + (size_t)src_row_stride, src_row_stride,
        b + (size_t)valid_cols, num_rows - 1u, valid_cols);
}

int lp_layout_desc_row_view(
    const lp_tensor_desc_t    *td,
    lp_layout_desc_row_view_t *out)
{
    lp_lview_t view;
    uint64_t   logical_bytes = 0ULL;
    uint32_t   rows;
    uint32_t   row_bytes;
    uint32_t   phys;
    int        rc;

    if (td == NULL || out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    out->rows = 0u;
    out->row_bytes = 0u;
    out->row_stride_bytes = 0u;
    out->logical_bytes = 0ULL;
    out->layout_kind = 0u;
    out->dtype = 0u;
    rc = lp_view_build(td, &view);
    if (rc != LITENPU_OK) {
        return (rc == LITENPU_ERR_BOUNDS) ? LITENPU_ERR_BOUNDS
                                          : LITENPU_ERR_BAD_PLAN;
    }
    if (view.ndim >= 2u) {
        rows = view.dims[0];
        row_bytes = view.row_padding_logical_bytes;
        if (rows == 0u || row_bytes == 0u) {
            return LITENPU_ERR_BAD_PLAN;
        }
        if (view.row_stride_bytes != 0u) {
            phys = view.row_stride_bytes;
        } else if (view.byte_strides[0] != 0ULL) {
            if (view.byte_strides[0] > 0xFFFFFFFFULL) {
                return LITENPU_ERR_BOUNDS;
            }
            phys = (uint32_t)view.byte_strides[0];
        } else {
            phys = row_bytes;
        }
    } else if (view.ndim == 1u) {
        if (view.packed4 != 0u) {
            rc = lp_layout_packed4_row_bytes(view.count, &logical_bytes);
            if (rc != LITENPU_OK) {
                return rc;
            }
        } else {
            if (view.elem_bytes == 0u || view.count == 0ULL ||
                view.count > 0xFFFFFFFFULL) {
                return LITENPU_ERR_BAD_PLAN;
            }
            rc = lp_layout_rows_span_bytes(
                (uint32_t)view.count,
                (uint32_t)view.elem_bytes,
                (uint32_t)view.elem_bytes,
                0, &logical_bytes);
            if (rc != LITENPU_OK) {
                return rc;
            }
        }
        if (logical_bytes == 0ULL || logical_bytes > 0xFFFFFFFFULL) {
            return LITENPU_ERR_BOUNDS;
        }
        rows = 1u;
        row_bytes = (uint32_t)logical_bytes;
        phys = row_bytes;
    } else {
        return LITENPU_ERR_BAD_PLAN;
    }
    if (phys < row_bytes) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if (td->layout_kind == (uint8_t)LP_LAYOUT_RAW && phys > row_bytes) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if (td->layout_kind == (uint8_t)LP_LAYOUT_PADDED_ROW && phys <= row_bytes) {
        return LITENPU_ERR_BAD_PLAN;
    }
    rc = lp_layout_rows_span_bytes(rows, row_bytes, row_bytes, 0,
                                   &logical_bytes);
    if (rc != LITENPU_OK) {
        return rc;
    }
    if (logical_bytes == 0ULL || logical_bytes > 0xFFFFFFFFULL) {
        return LITENPU_ERR_BOUNDS;
    }
    out->rows = rows;
    out->row_bytes = row_bytes;
    out->row_stride_bytes = phys;
    out->logical_bytes = logical_bytes;
    out->layout_kind = td->layout_kind;
    out->dtype = td->dtype;
    return LITENPU_OK;
}

/* Epilogue Record Layout Helpers --------------------------------------------------------------- */

int lp_layout_epi_plan(
    uint32_t              valid_cols,
    uint32_t              padded_cols,
    lp_layout_epi_mode_t  mode,
    int                   use_padded,
    int                   per_channel,
    uint32_t              record_bytes,
    uint32_t             *record_count_out,
    uint64_t             *bytes_out)
{
    uint32_t count;
    uint64_t total;

    if (record_count_out == NULL || bytes_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *record_count_out = 0u;
    *bytes_out = 0ULL;
    if (mode == LP_LAYOUT_EPI_MAX) {
        count = (padded_cols >= valid_cols) ? padded_cols : valid_cols;
    } else if (mode == LP_LAYOUT_EPI_SELECT) {
        count = (use_padded != 0) ? padded_cols : valid_cols;
    } else {
        return LITENPU_ERR_INVALID_ARG;
    }
    *record_count_out = count;
    if (per_channel != 0) {
        if (lrt_mul_u32_to_u64(count, record_bytes, &total) != LITENPU_OK) {
            return LITENPU_ERR_BOUNDS;
        }
    } else {
        total = (uint64_t)record_bytes;
    }
    *bytes_out = total;
    return LITENPU_OK;
}

int lp_layout_epi_bytes(
    uint32_t  record_count,
    uint32_t  record_bytes,
    uint64_t *bytes_out)
{
    if (bytes_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *bytes_out = 0ULL;
    return lrt_mul_u32_to_u64(record_count, record_bytes, bytes_out);
}

/* Packed-Weight / Grouped-Convolution Layout Helpers ------------------------------------------- */

int lp_layout_weight_block_offset(
    uint32_t  index,
    uint64_t  block_bytes,
    uint64_t *byte_offset_out)
{
    uint64_t off;

    if (byte_offset_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *byte_offset_out = 0ULL;
    if (lrt_mul_u64((uint64_t)index, block_bytes, &off) != LITENPU_OK) {
        return LITENPU_ERR_BOUNDS;
    }
    if (off > (uint64_t)(~(size_t)0)) {
        return LITENPU_ERR_BOUNDS;
    }
    *byte_offset_out = off;
    return LITENPU_OK;
}

int lp_layout_group_channels(
    uint32_t  in_c,
    uint32_t  out_c,
    uint32_t  groups,
    uint32_t *c_in_g_out,
    uint32_t *c_out_g_out)
{
    if (c_in_g_out == NULL || c_out_g_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *c_in_g_out = 0u;
    *c_out_g_out = 0u;
    if (groups == 0u) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if ((in_c % groups) != 0u || (out_c % groups) != 0u) {
        return LITENPU_ERR_BOUNDS;
    }
    *c_in_g_out = in_c / groups;
    *c_out_g_out = out_c / groups;
    return LITENPU_OK;
}

int lp_layout_group_extent(
    uint32_t  total,
    uint32_t  groups,
    uint32_t *per_group_out)
{
    if (per_group_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *per_group_out = 0u;
    if (groups == 0u) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if ((total % groups) != 0u) {
        return LITENPU_ERR_BOUNDS;
    }
    *per_group_out = total / groups;
    return LITENPU_OK;
}

int lp_layout_group_layout(
    uint32_t  out_cols,
    uint32_t  n_padded,
    uint32_t  groups,
    uint32_t  tile_n,
    int       compute_tiles,
    uint32_t *group_valid_out,
    uint32_t *group_padded_out,
    uint32_t *group_tiles_out)
{
    uint32_t gvalid;
    uint32_t gpadded;
    uint32_t gtiles = 0u;
    int      rc;

    if (group_valid_out == NULL || group_padded_out == NULL ||
        group_tiles_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *group_valid_out = 0u;
    *group_padded_out = 0u;
    *group_tiles_out = 0u;
    if (groups == 0u) {
        return LITENPU_ERR_BOUNDS;
    }
    rc = lp_layout_group_extent(out_cols, groups, &gvalid);
    if (rc != LITENPU_OK) {
        return rc;
    }
    if (n_padded > 0u) {
        rc = lp_layout_group_extent(n_padded, groups, &gpadded);
        if (rc != LITENPU_OK) {
            return rc;
        }
    } else {
        gpadded = gvalid;
    }
    if (compute_tiles != 0) {
        rc = lp_layout_tile_count(gpadded, tile_n, &gtiles);
        if (rc != LITENPU_OK) {
            return rc;
        }
    }
    *group_valid_out = gvalid;
    *group_padded_out = gpadded;
    *group_tiles_out = gtiles;
    return LITENPU_OK;
}

int lp_layout_group_channel_index(
    uint32_t  group,
    uint32_t  per_group,
    uint32_t  local,
    uint32_t *index_out)
{
    uint64_t idx;

    if (index_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *index_out = 0u;
    if (lrt_mul_u32_to_u64(group, per_group, &idx) != LITENPU_OK ||
        lrt_add_u64(idx, (uint64_t)local, &idx) != LITENPU_OK ||
        idx > 0xFFFFFFFFULL) {
        return LITENPU_ERR_BOUNDS;
    }
    *index_out = (uint32_t)idx;
    return LITENPU_OK;
}

int lp_layout_conv_weight_k_total(
    uint32_t  kh,
    uint32_t  kw,
    uint32_t  c_in_g,
    uint32_t *k_total_out)
{
    uint64_t total;

    if (k_total_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *k_total_out = 0u;
    if (lrt_mul_u32_to_u64(kh, kw, &total) != LITENPU_OK ||
        lrt_mul_u64(total, (uint64_t)c_in_g, &total) != LITENPU_OK ||
        total > 0xFFFFFFFFULL) {
        return LITENPU_ERR_BOUNDS;
    }
    *k_total_out = (uint32_t)total;
    return LITENPU_OK;
}

int lp_layout_conv_group_k_step(
    uint32_t  c_in_g,
    uint32_t  tile_k,
    int       weights_packed,
    int       spatial_im2col_packed,
    uint32_t *k_step_out)
{
    if (k_step_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *k_step_out = 0u;
    if (weights_packed != 0 && spatial_im2col_packed != 0) {
        if (tile_k == 0u) {
            return LITENPU_ERR_INVALID_ARG;
        }
        *k_step_out = lp_layout_align_up_u32(c_in_g, tile_k);
    } else {
        *k_step_out = c_in_g;
    }
    return LITENPU_OK;
}

int lp_layout_conv_tap_k_index(
    uint32_t  kh_i,
    uint32_t  kw,
    uint32_t  kw_i,
    uint32_t  c_stride,
    uint32_t *k_tap_out)
{
    uint64_t tap;
    uint64_t total;

    if (k_tap_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *k_tap_out = 0u;
    if (lrt_mul_u32_to_u64(kh_i, kw, &tap) != LITENPU_OK ||
        lrt_add_u64(tap, (uint64_t)kw_i, &tap) != LITENPU_OK ||
        lrt_mul_u64(tap, (uint64_t)c_stride, &total) != LITENPU_OK ||
        total > 0xFFFFFFFFULL) {
        return LITENPU_ERR_BOUNDS;
    }
    *k_tap_out = (uint32_t)total;
    return LITENPU_OK;
}

int lp_layout_conv_group_weight_base(
    uint32_t  group,
    uint32_t  c_out_g,
    uint32_t  k_total_raw,
    uint32_t  n_tiles_g,
    uint64_t  nt_bytes,
    int       weights_packed,
    uint64_t *byte_offset_out)
{
    uint64_t total;
    int      rc;

    if (byte_offset_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *byte_offset_out = 0ULL;
    if (weights_packed != 0) {
        rc = lrt_mul_u32_to_u64(group, n_tiles_g, &total);
        if (rc == LITENPU_OK) {
            rc = lrt_mul_u64(total, nt_bytes, &total);
        }
    } else {
        rc = lrt_mul_u32_to_u64(group, c_out_g, &total);
        if (rc == LITENPU_OK) {
            rc = lrt_mul_u64(total, (uint64_t)k_total_raw, &total);
        }
    }
    if (rc != LITENPU_OK || total > (uint64_t)(~(size_t)0)) {
        return LITENPU_ERR_BOUNDS;
    }
    *byte_offset_out = total;
    return LITENPU_OK;
}

int lp_layout_packed_weight_tile_ok(
    uint32_t  tile_n,
    uint32_t  tile_k,
    uint32_t  simd_k,
    uint32_t  lanes_n,
    uint32_t  dma_bytes,
    int      *ok_out)
{
    int ok = 0;

    if (ok_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (tile_n != 0u && tile_k != 0u && simd_k != 0u &&
        lanes_n != 0u && dma_bytes != 0u &&
        (tile_k % simd_k) == 0u && (tile_n % lanes_n) == 0u) {
        ok = 1;
    }
    *ok_out = ok;
    return LITENPU_OK;
}

int lp_layout_packed_weight_group_ok(
    uint32_t  tile_k,
    uint32_t  group_size,
    int      *ok_out)
{
    int ok = 0;

    if (ok_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if ((group_size == 16u || group_size == 32u ||
         group_size == 64u || group_size == 128u) &&
        tile_k != 0u && group_size >= tile_k &&
        (group_size % tile_k) == 0u) {
        ok = 1;
    }
    *ok_out = ok;
    return LITENPU_OK;
}

int lp_layout_w4_is_double_k(
    uint32_t  tile_k,
    uint32_t  simd_k,
    uint32_t  lanes_n,
    uint32_t  dma_bytes,
    int      *is_double_out)
{
    int dk = 0;

    if (is_double_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (simd_k != 0u && dma_bytes != 0u) {
        uint64_t lanes_bytes = (uint64_t)lanes_n * (uint64_t)simd_k;
        if ((((tile_k / simd_k) % 2u) == 0u) &&
            ((dma_bytes / simd_k) >= 2u) &&
            (lanes_bytes >= (uint64_t)dma_bytes)) {
            dk = 1;
        }
    }
    *is_double_out = dk;
    return LITENPU_OK;
}

int lp_layout_packed_weight_locate(
    uint32_t  tile_n,
    uint32_t  tile_k,
    uint32_t  simd_k,
    uint32_t  lanes_n,
    uint32_t  dma_bytes,
    int       double_k,
    int       w_is_4b,
    int       grp_quant,
    uint32_t  group_size,
    uint32_t  nl,
    uint32_t  k_idx,
    lp_layout_weight_loc_t *loc_out)
{
    uint64_t off;
    uint64_t tmp;
    uint64_t nib_idx;
    int      rc;

    if (loc_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    loc_out->elem_byte_offset = 0ULL;
    loc_out->group_param_offset = 0ULL;
    loc_out->high_nibble = 0u;
    loc_out->has_group_param = 0u;
    loc_out->valid = 0u;
    loc_out->reserved = 0u;
    if (tile_n == 0u || tile_k == 0u || simd_k == 0u ||
        lanes_n == 0u || dma_bytes == 0u || nl >= tile_n) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (w_is_4b == 0) {
        uint32_t ks = k_idx / simd_k;
        uint32_t s  = k_idx % simd_k;
        rc = lrt_mul_u32_to_u64(ks, tile_n, &off);
        if (rc == LITENPU_OK) {
            rc = lrt_add_u64(off, (uint64_t)nl, &off);
        }
        if (rc == LITENPU_OK) {
            rc = lrt_mul_u64(off, (uint64_t)simd_k, &off);
        }
        if (rc == LITENPU_OK) {
            rc = lrt_add_u64(off, (uint64_t)s, &off);
        }
        if (rc != LITENPU_OK || off > (uint64_t)(~(size_t)0)) {
            return LITENPU_ERR_BOUNDS;
        }
        loc_out->elem_byte_offset = off;
        loc_out->valid = 1u;
        return LITENPU_OK;
    }
    {
        uint32_t kt = k_idx / tile_k;
        uint32_t kl = k_idx % tile_k;
        uint64_t ktile_b;
        uint32_t kt_per_grp;
        uint32_t g_idx;
        uint32_t sub_kt;
        uint64_t hdr_b;
        uint64_t grp_stride;
        uint64_t hdr_off;
        uint64_t tile_off;
        uint64_t param_off = 0ULL;
        int      has_group = 0;

        rc = lrt_mul_u32_to_u64(tile_n, tile_k, &ktile_b);
        if (rc != LITENPU_OK) {
            return rc;
        }
        ktile_b >>= 1;
        if (grp_quant == 0) {
            rc = lrt_mul_u64((uint64_t)kt, ktile_b, &tile_off);
            if (rc != LITENPU_OK) {
                return rc;
            }
        } else {
            kt_per_grp = group_size / tile_k;
            if (kt_per_grp == 0u) {
                loc_out->valid = 0u;
                return LITENPU_OK;
            }
            g_idx  = kt / kt_per_grp;
            sub_kt = kt % kt_per_grp;
            hdr_b = (uint64_t)lp_layout_align_up_u32(2u * tile_n, dma_bytes);
            tmp = (uint64_t)kt_per_grp * ktile_b;
            rc = lrt_add_u64(hdr_b, tmp, &grp_stride);
            if (rc != LITENPU_OK) {
                return rc;
            }
            hdr_off = (uint64_t)g_idx * grp_stride;
            rc = lrt_mul_u32_to_u64(nl, 2u, &param_off);
            if (rc != LITENPU_OK) {
                return rc;
            }
            rc = lrt_add_u64(hdr_off, param_off, &param_off);
            if (rc != LITENPU_OK) {
                return rc;
            }
            tmp = (uint64_t)sub_kt * ktile_b;
            rc = lrt_add_u64(hdr_off, hdr_b, &tile_off);
            if (rc != LITENPU_OK) {
                return rc;
            }
            rc = lrt_add_u64(tile_off, tmp, &tile_off);
            if (rc != LITENPU_OK) {
                return rc;
            }
            has_group = 1;
        }
        rc = lp_layout_w4_nibble_index(tile_n, simd_k, lanes_n,
                                       double_k, nl, kl, &nib_idx);
        if (rc != LITENPU_OK) {
            return rc;
        }
        rc = lrt_add_u64(tile_off, (nib_idx >> 1), &off);
        if (rc != LITENPU_OK || off > (uint64_t)(~(size_t)0) ||
            param_off > (uint64_t)(~(size_t)0)) {
            return LITENPU_ERR_BOUNDS;
        }
        loc_out->elem_byte_offset = off;
        loc_out->high_nibble = (uint8_t)(nib_idx & 1ULL);
        loc_out->group_param_offset = param_off;
        loc_out->has_group_param = (uint8_t)has_group;
        loc_out->valid = 1u;
    }
    return LITENPU_OK;
}

/* Per-Output-Channel W4/raw Weight Row Layout -------------------------------------------------- */

int lp_layout_wrow_init(
    uint32_t          k_per_oc,
    int               w_is_4b,
    int               grp_quant,
    uint32_t          group_size,
    lp_layout_wrow_t *out)
{
    uint64_t nib;
    uint64_t hdr = 0ULL;
    uint64_t stride;

    if (out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    out->k_per_oc = k_per_oc;
    out->group_size = group_size;
    out->oc_stride = 0u;
    out->header_bytes = 0u;
    out->nibble_bytes = 0u;
    out->w_is_4b = (uint8_t)(w_is_4b != 0 ? 1u : 0u);
    out->grp_quant = (uint8_t)(grp_quant != 0 ? 1u : 0u);
    out->reserved[0] = 0u;
    out->reserved[1] = 0u;
    if (grp_quant != 0 && w_is_4b == 0) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (grp_quant != 0 && group_size == 0u) {
        return LITENPU_ERR_INVALID_ARG;
    }
    nib = ((uint64_t)k_per_oc + 1ULL) >> 1;
    if (nib > 0xFFFFFFFFULL) {
        return LITENPU_ERR_BOUNDS;
    }
    if (w_is_4b == 0) {
        stride = (uint64_t)k_per_oc;
    } else {
        if (grp_quant != 0) {
            uint32_t groups = (k_per_oc == 0u) ? 0u
                : ((k_per_oc - 1u) / group_size) + 1u;
            hdr = (uint64_t)groups * 2ULL;
        }
        stride = hdr + nib;
    }
    if (hdr > 0xFFFFFFFFULL || stride > 0xFFFFFFFFULL) {
        return LITENPU_ERR_BOUNDS;
    }
    out->header_bytes = (uint32_t)hdr;
    out->nibble_bytes = (uint32_t)nib;
    out->oc_stride = (uint32_t)stride;
    return LITENPU_OK;
}

int lp_layout_wrow_locate(
    const lp_layout_wrow_t *geom,
    uint32_t                oc,
    uint32_t                k_idx,
    uint64_t               *byte_offset_out,
    int                    *high_nibble_out,
    uint64_t               *group_param_offset_out)
{
    uint64_t base;
    uint64_t off;
    uint64_t g_off = 0ULL;
    int      rc;

    if (geom == NULL || byte_offset_out == NULL ||
        high_nibble_out == NULL || group_param_offset_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *byte_offset_out = 0ULL;
    *high_nibble_out = 0;
    *group_param_offset_out = 0ULL;
    if (k_idx >= geom->k_per_oc) {
        return LITENPU_ERR_BOUNDS;
    }
    rc = lrt_mul_u32_to_u64(oc, geom->oc_stride, &base);
    if (rc != LITENPU_OK) {
        return rc;
    }
    if (geom->w_is_4b == 0) {
        rc = lrt_add_u64(base, (uint64_t)k_idx, &off);
        if (rc != LITENPU_OK || off > (uint64_t)(~(size_t)0)) {
            return LITENPU_ERR_BOUNDS;
        }
        *byte_offset_out = off;
        return LITENPU_OK;
    }
    rc = lrt_add_u64(base, (uint64_t)geom->header_bytes, &off);
    if (rc == LITENPU_OK) {
        rc = lrt_add_u64(off, (uint64_t)(k_idx >> 1), &off);
    }
    if (rc != LITENPU_OK || off > (uint64_t)(~(size_t)0)) {
        return LITENPU_ERR_BOUNDS;
    }
    *byte_offset_out = off;
    *high_nibble_out = (int)(k_idx & 1u);
    if (geom->grp_quant != 0) {
        if (geom->group_size == 0u) {
            return LITENPU_ERR_INVALID_ARG;
        }
        rc = lrt_mul_u32_to_u64(k_idx / geom->group_size, 2u, &g_off);
        if (rc == LITENPU_OK) {
            rc = lrt_add_u64(base, g_off, &g_off);
        }
        if (rc != LITENPU_OK || g_off > (uint64_t)(~(size_t)0)) {
            return LITENPU_ERR_BOUNDS;
        }
        *group_param_offset_out = g_off;
    }
    return LITENPU_OK;
}

int lp_layout_wrow_total_bytes(
    const lp_layout_wrow_t *geom,
    uint32_t                rows,
    uint64_t               *bytes_out)
{
    if (geom == NULL || bytes_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *bytes_out = 0ULL;
    if (lrt_mul_u32_to_u64(rows, geom->oc_stride, bytes_out) != LITENPU_OK) {
        return LITENPU_ERR_BOUNDS;
    }
    return LITENPU_OK;
}

/* Frozen Package HW Geometry Extraction -------------------------------------------------------- */

int lp_layout_hw_geometry_extract(
    const lp_hw_geometry_t *geo,
    lp_layout_hw_geom_t    *out)
{
    if (geo == NULL || out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    out->tile_m = 0u;
    out->tile_n = 0u;
    out->tile_k = 0u;
    out->simd_k = 0u;
    out->lanes_n = 0u;
    out->dma_bytes = 0u;
    if (geo->tile_m == 0u || geo->tile_n == 0u || geo->tile_k == 0u ||
        geo->simd_k == 0u || geo->lanes_n == 0u ||
        geo->dma_bus_width < 8u || (geo->dma_bus_width % 8u) != 0u) {
        return LITENPU_ERR_BAD_PLAN;
    }
    out->tile_m = geo->tile_m;
    out->tile_n = geo->tile_n;
    out->tile_k = geo->tile_k;
    out->simd_k = geo->simd_k;
    out->lanes_n = geo->lanes_n;
    out->dma_bytes = geo->dma_bus_width / 8u;
    return LITENPU_OK;
}

/* Hardware IM2COL/GEMM Activation Prepass Materialization -------------------------------------- */

int lp_layout_hw_scratch_geom(
    uint32_t                     m_padded,
    uint32_t                     k_padded,
    uint32_t                     groups,
    lp_layout_hw_scratch_geom_t *out)
{
    uint64_t stride = 0ULL;
    uint64_t total = 0ULL;

    if (out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    out->groups = 0u;
    out->group_stride_bytes = 0ULL;
    out->total_bytes = 0ULL;
    if (m_padded == 0u || k_padded == 0u || groups == 0u) {
        return LITENPU_ERR_BOUNDS;
    }
    if (lrt_mul_u32_to_u64(m_padded, k_padded, &stride) != LITENPU_OK) {
        return LITENPU_ERR_BOUNDS;
    }
    if (lrt_mul_u64(stride, (uint64_t)groups, &total) != LITENPU_OK) {
        return LITENPU_ERR_BOUNDS;
    }
    out->groups = groups;
    out->group_stride_bytes = stride;
    out->total_bytes = total;
    return LITENPU_OK;
}

int lp_layout_hw_scratch_group_offset(
    uint64_t                     base_offset_bytes,
    const lp_layout_hw_scratch_geom_t *geom,
    uint32_t                     group_idx,
    uint64_t                    *offset_out)
{
    uint64_t expected_total = 0ULL;
    uint64_t rel = 0ULL;

    if (geom == NULL || offset_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *offset_out = 0ULL;
    if (geom->groups == 0u || geom->group_stride_bytes == 0ULL ||
        geom->total_bytes == 0ULL) {
        return LITENPU_ERR_BOUNDS;
    }
    if (lrt_mul_u64(geom->group_stride_bytes, (uint64_t)geom->groups,
                    &expected_total) != LITENPU_OK ||
        expected_total != geom->total_bytes) {
        return LITENPU_ERR_BOUNDS;
    }
    if (group_idx >= geom->groups) {
        return LITENPU_ERR_BOUNDS;
    }
    if (base_offset_bytes > (UINT64_MAX - geom->total_bytes)) {
        return LITENPU_ERR_BOUNDS;
    }
    if (lrt_mul_u64((uint64_t)group_idx, geom->group_stride_bytes,
                    &rel) != LITENPU_OK ||
        lrt_add_u64(base_offset_bytes, rel, offset_out) != LITENPU_OK) {
        *offset_out = 0ULL;
        return LITENPU_ERR_BOUNDS;
    }
    return LITENPU_OK;
}

static void lrt_fill_bytes(uint8_t *dst, uint8_t value, size_t count)
{
    lrt_bulk_fill_u8(dst, value, count);
}

static void lrt_copy_bytes(uint8_t *dst, const uint8_t *src, size_t count)
{
    lrt_bulk_move_u8(dst, src, count);
}

int lp_layout_hw_input_prepass(
    const lp_layout_hw_prepass_t *req,
    const uint8_t                *src,
    uint64_t                      src_bytes,
    uint8_t                      *dst,
    uint64_t                      dst_bytes)
{
    uint64_t m_logical64;
    uint64_t dst_need;
    uint64_t src_need;
    uint64_t src_rows64;
    uint64_t k_cols64;
    uint32_t m_logical;
    uint32_t src_rows;
    uint32_t groups;
    uint32_t c_in_g;
    uint32_t group_off;
    uint32_t stride;
    uint32_t k_cols;
    uint32_t k_tail;
    uint8_t  k_pad_b;
    int      rc;

    if (req == NULL || src == NULL || dst == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (req->in_dtype != (uint8_t)LITENPU_DTYPE_INT8 &&
        req->in_dtype != (uint8_t)LITENPU_DTYPE_UINT8) {
        return LITENPU_ERR_UNSUPPORTED_DTYPE;
    }
    if (req->is_conv2d > 1u) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (req->in_h == 0u || req->in_w == 0u || req->in_c == 0u ||
        req->out_h == 0u || req->out_w == 0u ||
        req->m_padded == 0u || req->k_padded == 0u) {
        return LITENPU_ERR_BOUNDS;
    }
    rc = lrt_mul_u32_to_u64(req->out_h, req->out_w, &m_logical64);
    if (rc != LITENPU_OK || m_logical64 > 0xFFFFFFFFULL ||
        m_logical64 > (uint64_t)req->m_padded) {
        return LITENPU_ERR_BOUNDS;
    }
    m_logical = (uint32_t)m_logical64;
    rc = lrt_mul_u32_to_u64(req->in_h, req->in_w, &src_rows64);
    if (rc != LITENPU_OK || src_rows64 > 0xFFFFFFFFULL) {
        return LITENPU_ERR_BOUNDS;
    }
    src_rows = (uint32_t)src_rows64;
    rc = lrt_mul_u32_to_u64(req->m_padded, req->k_padded, &dst_need);
    if (rc != LITENPU_OK || dst_need > dst_bytes ||
        dst_need > (uint64_t)(~(size_t)0)) {
        return LITENPU_ERR_BOUNDS;
    }
    groups = (req->groups == 0u) ? 1u : req->groups;
    if (req->group_idx >= groups || (req->in_c % groups) != 0u) {
        return LITENPU_ERR_BOUNDS;
    }
    c_in_g   = req->in_c / groups;
    group_off = req->group_idx * c_in_g;
    if (c_in_g == 0u) {
        return LITENPU_ERR_BOUNDS;
    }
    stride = (req->src_row_stride_bytes == 0u)
        ? req->in_c : req->src_row_stride_bytes;
    if (stride < req->in_c) {
        return LITENPU_ERR_BOUNDS;
    }
    k_pad_b = (req->k_pad_is_zp != 0u) ? req->in_zp : 0u;

    if (req->is_conv2d == 0u) {
        uint32_t m;
        uint64_t row_off_src;
        uint64_t row_off_dst;

        if (src_rows < m_logical || req->k_padded < req->in_c) {
            return LITENPU_ERR_BOUNDS;
        }
        rc = lrt_mul_u32_to_u64(m_logical - 1u, stride, &src_need);
        if (rc != LITENPU_OK) {
            return LITENPU_ERR_BOUNDS;
        }
        if (src_need > (UINT64_MAX - (uint64_t)req->in_c) ||
            (src_need + (uint64_t)req->in_c) > src_bytes) {
            return LITENPU_ERR_BOUNDS;
        }
        lrt_fill_bytes(dst, k_pad_b, (size_t)dst_need);
        row_off_src = 0ULL;
        row_off_dst = 0ULL;
        for (m = 0u; m < m_logical; ++m) {
            lrt_copy_bytes(dst + (size_t)row_off_dst,
                           src + (size_t)row_off_src,
                           (size_t)req->in_c);
            row_off_src += (uint64_t)stride;
            row_off_dst += (uint64_t)req->k_padded;
        }
        return LITENPU_OK;
    }

    if (req->kh == 0u || req->kw == 0u ||
        req->stride_h == 0u || req->stride_w == 0u ||
        req->dil_h == 0u || req->dil_w == 0u) {
        return LITENPU_ERR_BOUNDS;
    }
    if (lrt_mul_u32_to_u64(req->kh, req->kw, &k_cols64) != LITENPU_OK ||
        k_cols64 > 0xFFFFFFFFULL) {
        return LITENPU_ERR_BOUNDS;
    }
    if (lrt_mul_u32_to_u64((uint32_t)k_cols64, c_in_g, &k_cols64) != LITENPU_OK ||
        k_cols64 > 0xFFFFFFFFULL) {
        return LITENPU_ERR_BOUNDS;
    }
    k_cols = (uint32_t)k_cols64;
    if (req->k_padded < k_cols) {
        return LITENPU_ERR_BOUNDS;
    }
    k_tail = req->k_padded - k_cols;
    rc = lrt_mul_u32_to_u64(src_rows - 1u, stride, &src_need);
    if (rc != LITENPU_OK) {
        return LITENPU_ERR_BOUNDS;
    }
    if (src_need > (UINT64_MAX - (uint64_t)req->in_c) ||
        (src_need + (uint64_t)req->in_c) > src_bytes) {
        return LITENPU_ERR_BOUNDS;
    }
    lrt_fill_bytes(dst, k_pad_b, (size_t)dst_need);
    {
        uint32_t oh;
        uint32_t ow;
        uint64_t dst_row_off = 0ULL;

        for (oh = 0u; oh < req->out_h; ++oh) {
            for (ow = 0u; ow < req->out_w; ++ow) {
                uint8_t *dst_row = dst + (size_t)dst_row_off;
                uint32_t col_off = 0u;
                uint32_t r;

                for (r = 0u; r < req->kh; ++r) {
                    int64_t ih = (int64_t)oh * (int64_t)req->stride_h +
                                 (int64_t)r * (int64_t)req->dil_h -
                                 (int64_t)req->pad_t;
                    uint32_t s;

                    for (s = 0u; s < req->kw; ++s) {
                        int64_t iw = (int64_t)ow * (int64_t)req->stride_w +
                                     (int64_t)s * (int64_t)req->dil_w -
                                     (int64_t)req->pad_l;
                        uint8_t *cell = dst_row + (size_t)col_off;
                        if (ih < 0 || ih >= (int64_t)req->in_h ||
                            iw < 0 || iw >= (int64_t)req->in_w) {
                            lrt_fill_bytes(cell, req->in_zp, (size_t)c_in_g);
                        } else {
                            uint32_t row_idx = (uint32_t)ih * req->in_w +
                                               (uint32_t)iw;
                            uint64_t pix_off;
                            rc = lrt_mul_u32_to_u64(row_idx, stride, &pix_off);
                            if (rc != LITENPU_OK) {
                                return LITENPU_ERR_BOUNDS;
                            }
                            if (pix_off > (UINT64_MAX - (uint64_t)group_off) ||
                                (pix_off + (uint64_t)group_off) >
                                    (UINT64_MAX - (uint64_t)c_in_g) ||
                                (pix_off + (uint64_t)group_off +
                                 (uint64_t)c_in_g) > src_bytes) {
                                return LITENPU_ERR_BOUNDS;
                            }
                            lrt_copy_bytes(cell,
                                           src + (size_t)(pix_off +
                                                          (uint64_t)group_off),
                                           (size_t)c_in_g);
                        }
                        col_off += c_in_g;
                    }
                }
                if (k_tail > 0u) {
                    lrt_fill_bytes(dst_row + (size_t)k_cols, k_pad_b,
                                   (size_t)k_tail);
                }
                dst_row_off += (uint64_t)req->k_padded;
            }
        }
    }
    return LITENPU_OK;
}

/* Legacy Direct-API Layout Preparation --------------------------------------------------------- */

int lp_layout_direct_prepare(
    const lp_layout_direct_op_t *src,
    lp_layout_direct_exec_t     *out)
{
    uint32_t in_elem = 0u;
    uint32_t in2_elem = 0u;
    uint32_t out_elem = 0u;
    uint32_t in_cols;
    uint32_t in2_cols;
    uint32_t out_cols;
    uint32_t where_cols = 0u;
    uint32_t in_pitch = 0u;
    uint32_t in2_pitch = 0u;
    uint32_t out_pitch = 0u;
    uint32_t where_pitch = 0u;
    uint32_t groups;
    uint32_t gvalid;
    uint32_t gpadded;
    uint32_t n_padded;
    uint32_t k_padded = 0u;
    uint32_t m_padded = 0u;
    uint64_t rows64 = 0ULL;
    uint8_t  kin;
    uint8_t  kout;
    int      have_geom = 0;
    int      rc;

    if (src == NULL || out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    for (uint32_t i = 0u; i < (uint32_t)sizeof(*out); ++i) {
        ((uint8_t *)out)[i] = 0u;
    }
    if (src->is_nop != 0u) {
        return LITENPU_OK;
    }
    if (src->weights_packed != 0u || src->tile_blocked_in != 0u ||
        src->tile_blocked_out != 0u) {
        if (src->has_caps == 0u ||
            src->cap_tile_m == 0u || src->cap_tile_n == 0u ||
            src->cap_tile_k == 0u || src->cap_simd_k == 0u ||
            src->cap_lanes_n == 0u || src->cap_dma_bytes == 0u) {
            return LITENPU_ERR_INVALID_ARG;
        }
        have_geom = 1;
    } else if (src->has_caps != 0u &&
               src->cap_tile_m != 0u && src->cap_tile_n != 0u &&
               src->cap_tile_k != 0u && src->cap_simd_k != 0u &&
               src->cap_lanes_n != 0u && src->cap_dma_bytes != 0u) {
        have_geom = 1;
    }
    if (have_geom) {
        out->tile_m = src->cap_tile_m;
        out->tile_n = src->cap_tile_n;
        out->tile_k = src->cap_tile_k;
        out->simd_k = src->cap_simd_k;
        out->lanes_n = src->cap_lanes_n;
        out->dma_bytes = src->cap_dma_bytes;
    }
    if (lp_layout_dtype_elem_bytes(src->in1_dtype, &in_elem) != LITENPU_OK) {
        return LITENPU_ERR_UNSUPPORTED_DTYPE;
    }
    if (lp_layout_dtype_elem_bytes(src->out_dtype, &out_elem) != LITENPU_OK) {
        return LITENPU_ERR_UNSUPPORTED_DTYPE;
    }
    if (lp_layout_dtype_elem_bytes(src->in2_dtype, &in2_elem) != LITENPU_OK) {
        in2_elem = in_elem;
    }
    groups = (src->groups > 0u) ? src->groups : 1u;
    if (src->is_conv2d == 0u && src->is_conv_transpose2d == 0u) {
        groups = 1u;
    }
    if (groups == 0u) {
        return LITENPU_ERR_BOUNDS;
    }
    out_cols = src->out_c;
    if (out_cols == 0u || (out_cols % groups) != 0u) {
        return LITENPU_ERR_BOUNDS;
    }
    gvalid = out_cols / groups;
    if (have_geom) {
        gpadded = lp_layout_align_up_u32(gvalid, out->tile_n);
    } else {
        gpadded = gvalid;
    }
    if (gpadded == 0u || groups > (0xFFFFFFFFu / gpadded)) {
        return LITENPU_ERR_BOUNDS;
    }
    n_padded = groups * gpadded;
    if (have_geom) {
        if (lp_layout_tile_count(gpadded, out->tile_n,
                                 &out->group_tiles) != LITENPU_OK) {
            return LITENPU_ERR_BOUNDS;
        }
    } else {
        out->group_tiles = 1u;
    }
    out->group_valid_cols = gvalid;
    out->group_padded_cols = gpadded;
    out->n_padded = n_padded;
    out->groups = groups;

    if (src->k_padded_override > 0u) {
        k_padded = src->k_padded_override;
    } else if (have_geom &&
               (src->is_gemm != 0u || src->is_batched_matmul != 0u)) {
        k_padded = lp_layout_align_up_u32(src->in_c, out->tile_k);
    } else if (have_geom && src->is_conv2d != 0u) {
        uint32_t c_in_g = src->in_c / groups;
        uint32_t c_k = (src->spatial_im2col_packed != 0u)
            ? lp_layout_align_up_u32(c_in_g, out->tile_k) : c_in_g;
        uint64_t ktot;
        if (lrt_mul_u32_to_u64(src->kh, src->kw, &ktot) != LITENPU_OK ||
            lrt_mul_u64(ktot, (uint64_t)c_k, &ktot) != LITENPU_OK ||
            ktot > 0xFFFFFFFFULL) {
            return LITENPU_ERR_BOUNDS;
        }
        k_padded = lp_layout_align_up_u32((uint32_t)ktot, out->tile_k);
    }
    out->k_padded = k_padded;
    if (have_geom) {
        uint64_t mrows;
        if (lrt_mul_u32_to_u64(src->out_h, src->out_w, &mrows) != LITENPU_OK ||
            mrows > 0xFFFFFFFFULL) {
            return LITENPU_ERR_BOUNDS;
        }
        out->m_padded = lp_layout_align_up_u32((uint32_t)mrows, out->tile_m);
        m_padded = out->m_padded;
    }
    (void)m_padded;

    in_cols = src->in_c;
    if (in_cols == 0u) {
        return LITENPU_ERR_BOUNDS;
    }
    {
        uint32_t stride = src->in1_row_stride;
        if (src->is_where != 0u && (src->where_sflags & 4u) != 0u) {
            in_pitch = stride;
        } else {
            rc = lp_layout_row_stride_bytes(stride, in_elem, &in_pitch);
            if (rc != LITENPU_OK) {
                return rc;
            }
        }
        kin = (src->tile_blocked_in != 0u)
            ? (uint8_t)LP_LAYOUT_TILED_BLOCKED : (uint8_t)LP_LAYOUT_RAW;
        if (kin == (uint8_t)LP_LAYOUT_TILED_BLOCKED) {
            if (src->is_gemm != 0u) {
                rc = lrt_mul_u32_to_u64(src->out_h, src->out_w, &rows64);
            } else {
                rc = lrt_mul_u32_to_u64(src->batch, src->in_h, &rows64);
                if (rc == LITENPU_OK) {
                    rc = lrt_mul_u64(rows64, (uint64_t)src->in_w, &rows64);
                }
            }
            if (rc != LITENPU_OK || rows64 == 0ULL ||
                rows64 > 0xFFFFFFFFULL) {
                return LITENPU_ERR_BOUNDS;
            }
        }
    }
    if (kin == (uint8_t)LP_LAYOUT_TILED_BLOCKED) {
        rc = lp_layout_matrix_init(
            &out->in1, src->in1_dtype, (uint32_t)rows64,
            in_cols, in_pitch, 0u, 0u, out->tile_m, out->tile_k,
            1u, in_cols, 0u, kin, 0u, 0ULL);
    } else {
        rc = lp_layout_matrix_init(
            &out->in1, src->in1_dtype, 0xFFFFFFFFu,
            in_cols, in_pitch, 0u, 0u, 0u, 0u,
            1u, in_cols, 0u, kin, 0u, 0ULL);
    }
    if (rc != LITENPU_OK) {
        return rc;
    }
    in2_cols = 0u;
    if (src->is_elemwise != 0u) {
        in2_cols = (src->out_c > 0u) ? src->out_c : src->in_c;
    } else if (src->is_batched_matmul != 0u) {
        in2_cols = (src->transpose_b != 0u) ? src->in_c : src->out_c;
    } else if (src->is_where != 0u) {
        uint32_t xb = (src->where_bcast_mask >> 2) & 3u;
        in2_cols = (xb == 2u || xb == 3u) ? 1u : out_cols;
    } else if (src->in2_present != 0u) {
        in2_cols = src->in_c;
    }
    if (in2_cols > 0u) {
        rc = lp_layout_row_stride_bytes(src->in2_row_stride, in2_elem,
                                        &in2_pitch);
        if (rc != LITENPU_OK) {
            return rc;
        }
        rc = lp_layout_matrix_init(
            &out->in2, src->in2_dtype, 0xFFFFFFFFu, in2_cols,
            in2_pitch, 0u, 0u, 0u, 0u, 1u, in2_cols, 0u,
            (uint8_t)LP_LAYOUT_RAW, 0u, 0ULL);
        if (rc != LITENPU_OK) {
            return rc;
        }
    }
    if (src->is_where != 0u && (src->where_sflags & 2u) == 0u &&
        src->where_y_present != 0u) {
        uint32_t yb = (src->where_bcast_mask >> 4) & 3u;
        where_cols = (yb == 2u || yb == 3u) ? 1u : out_cols;
        rc = lp_layout_row_stride_bytes(src->where_y_row_stride, in2_elem,
                                        &where_pitch);
        if (rc != LITENPU_OK) {
            return rc;
        }
        rc = lp_layout_matrix_init(
            &out->where_y, src->in2_dtype, 0xFFFFFFFFu, where_cols,
            where_pitch, 0u, 0u, 0u, 0u, 1u, where_cols, 0u,
            (uint8_t)LP_LAYOUT_RAW, 0u, 0ULL);
        if (rc != LITENPU_OK) {
            return rc;
        }
    }
    if (src->out_c > 0u || src->out_h > 0u) {
        rc = lp_layout_row_stride_bytes(src->out_row_stride, out_elem,
                                        &out_pitch);
        if (rc != LITENPU_OK) {
            return rc;
        }
        kout = (src->tile_blocked_out != 0u)
            ? (uint8_t)LP_LAYOUT_TILED_BLOCKED : (uint8_t)LP_LAYOUT_RAW;
        if (kout == (uint8_t)LP_LAYOUT_TILED_BLOCKED) {
            rows64 = 0ULL;
            rc = lrt_mul_u32_to_u64(src->batch, src->out_h, &rows64);
            if (rc == LITENPU_OK) {
                rc = lrt_mul_u64(rows64, (uint64_t)src->out_w, &rows64);
            }
            if (rc != LITENPU_OK || rows64 == 0ULL ||
                rows64 > 0xFFFFFFFFULL) {
                return LITENPU_ERR_BOUNDS;
            }
            rc = lp_layout_matrix_init(
                &out->out, src->out_dtype, (uint32_t)rows64,
                out_cols, out_pitch, 0u, n_padded,
                out->tile_m, out->tile_n,
                groups, gvalid, gpadded, kout,
                (uint8_t)(src->strided_out_pad_zp != 0u ? 1u : 0u), 0ULL);
        } else {
            rc = lp_layout_matrix_init(
                &out->out, src->out_dtype, 0xFFFFFFFFu,
                out_cols, out_pitch, 0u, 0u, 0u, 0u,
                groups, gvalid, gvalid, kout,
                (uint8_t)(src->strided_out_pad_zp != 0u ? 1u : 0u), 0ULL);
        }
        if (rc != LITENPU_OK) {
            return rc;
        }
    }
    (void)where_cols;
    (void)where_pitch;
    return LITENPU_OK;
}
