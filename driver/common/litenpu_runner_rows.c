/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Freestanding C99 runner row-layout resolution and row-copy helpers split from
 * `litenpu_runner.c`. Layout mechanics are resolved mechanically from frozen
 * validated plan tensor descriptors through the approved layout view/span
 * helpers; no OS/POSIX/libc headers, no allocation, and no 64-bit `/` or `%`.
 */

#include "litenpu_types.h"

#include "litenpu_internal.h"
#include "litenpu_runner.h"
#include "litenpu_runner_internal.h"
#include "litenpu_executor.h"
#include "litenpu_layout.h"

/* Fixed-Point 64-Bit Division Helper ----------------------------------------------------------- */

uint64_t ltr_udiv64(uint64_t num, uint64_t den)
{
    uint64_t q = 0ULL;
    uint64_t r = 0ULL;
    int      i;

    if (den == 0ULL) {
        return 0ULL;
    }
    if (den > (1ULL << LITENPU_U64_HIGH_BIT)) {
        return (num >= den) ? 1ULL : 0ULL;
    }
    if ((num >> 32) == 0ULL && (den >> 32) == 0ULL) {
        uint32_t n32 = (uint32_t)num;
        uint32_t d32 = (uint32_t)den;
        uint32_t q32 = 0u;
        uint32_t r32 = 0u;
        for (i = 31; i >= 0; --i) {
            r32 = (r32 << 1) | ((n32 >> (uint32_t)i) & 1u);
            if (r32 >= d32) {
                r32 -= d32;
                q32 |= (1u << (uint32_t)i);
            }
        }
        return (uint64_t)q32;
    }
    for (i = (int)LITENPU_U64_HIGH_BIT; i >= 0; --i) {
        r = (r << 1) | ((num >> (uint32_t)i) & 1ULL);
        if (r >= den) {
            r -= den;
            q |= (1ULL << (uint32_t)i);
        }
    }
    return q;
}

/* Mechanical Plan Tensor Row-Layout Resolution & Copy Helpers ---------------------------------- */

/*
 * Build the copy-relevant row layout of one frozen tensor descriptor via the
 * approved layout view/span helpers. This performs no candidate scoring and no
 * shape/stride heuristic; all geometry comes from `lp_view_build()` and
 * `lp_layout_rows_span_bytes()`.
 */
static int ltr_desc_row_layout(
    const lp_tensor_desc_t *td,
    ltr_row_layout_t       *out)
{
    lp_layout_desc_row_view_t view_geom;
    int                       rc;

    if (td == NULL || out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    litenpu_drv_memzero(out, sizeof(*out));
    rc = lp_layout_desc_row_view(td, &view_geom);
    if (rc != LITENPU_OK) {
        return rc;
    }
    out->rows             = view_geom.rows;
    out->row_bytes        = view_geom.row_bytes;
    out->row_stride_bytes = view_geom.row_stride_bytes;
    out->span_bytes       = 0u;
    out->layout_kind      = view_geom.layout_kind;
    out->dtype            = view_geom.dtype;
    out->found            = true;
    return LITENPU_OK;
}

int ltr_resolve_row_layout(
    const litenpu_rt_model_t *rt,
    const litenpu_io_info_t  *info,
    uint8_t                   owner_class,
    ltr_row_layout_t         *out)
{
    const lp_loaded_package_t *loaded;
    ltr_row_layout_t           chosen;
    uint32_t                   i;
    uint32_t                   s;
    bool                       found = false;
    int                        rc;

    if (rt == NULL || info == NULL || out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    litenpu_drv_memzero(out, sizeof(*out));
    if (info->byte_size == 0u) {
        out->resolved = true;
        return LITENPU_OK;
    }
    loaded = litenpu_rt_model_get_loaded(rt);
    if (loaded->tensors_raw == NULL || loaded->tensor_count == 0u) {
        return LITENPU_ERR_BAD_PLAN;
    }
    litenpu_drv_memzero(&chosen, sizeof(chosen));
    for (i = 0u; i < loaded->tensor_count; ++i) {
        lp_tensor_desc_t td;

        rc = lp_load_read_tensor(loaded, i, &td);
        if (rc != LITENPU_OK) {
            return rc;
        }
        if (td.dtype != info->dtype || td.span_count == 0u) {
            continue;
        }
        for (s = 0u; s < (uint32_t)td.span_count; ++s) {
            const lp_memory_span_t *sp = &td.spans[s];
            lp_buffer_slot_t        buf;
            ltr_row_layout_t        cand;
            uint64_t                logical_bytes = 0ULL;
            uint64_t                need = 0ULL;

            if (sp->byte_offset != info->arena_offset ||
                sp->byte_len < info->byte_size) {
                continue;
            }
            if ((uint32_t)sp->buffer_slot >= loaded->buffer_count) {
                return LITENPU_ERR_BAD_PACKAGE;
            }
            rc = lp_load_read_buffer(loaded, (uint32_t)sp->buffer_slot, &buf);
            if (rc != LITENPU_OK) {
                return rc;
            }
            if (buf.owner_class != owner_class) {
                continue;
            }
            if (td.layout_kind == (uint8_t)LP_LAYOUT_TILED_BLOCKED) {
                return LITENPU_ERR_UNSUPPORTED_OP;
            }
            if (td.layout_kind > (uint8_t)LP_LAYOUT_ONCHIP) {
                return LITENPU_ERR_BAD_PLAN;
            }
            rc = ltr_desc_row_layout(&td, &cand);
            if (rc != LITENPU_OK) {
                return rc;
            }
            rc = lp_layout_rows_span_bytes(cand.rows, cand.row_bytes,
                                           cand.row_bytes, 0,
                                           &logical_bytes);
            if (rc != LITENPU_OK) {
                return rc;
            }
            if (logical_bytes != (uint64_t)info->byte_size) {
                continue;
            }
            if (info->row_stride_bytes != 0u &&
                cand.row_bytes != info->row_stride_bytes) {
                continue;
            }
            rc = lp_layout_rows_span_bytes(cand.rows, cand.row_bytes,
                                           cand.row_stride_bytes, 0, &need);
            if (rc != LITENPU_OK) {
                return rc;
            }
            if (need > (uint64_t)sp->byte_len) {
                return LITENPU_ERR_BAD_PLAN;
            }
            if (!found) {
                chosen = cand;
                chosen.span_bytes = sp->byte_len;
                found = true;
            } else {
                if (chosen.rows != cand.rows ||
                    chosen.row_bytes != cand.row_bytes ||
                    chosen.row_stride_bytes != cand.row_stride_bytes ||
                    chosen.layout_kind != cand.layout_kind ||
                    chosen.dtype != cand.dtype) {
                    return LITENPU_ERR_BAD_PLAN;
                }
                if (sp->byte_len > chosen.span_bytes) {
                    chosen.span_bytes = sp->byte_len;
                }
            }
        }
    }
    if (!found) {
        return LITENPU_ERR_BAD_PLAN;
    }
    chosen.resolved = true;
    *out = chosen;
    return LITENPU_OK;
}

int ltr_resolve_row_layout_cached(
    const litenpu_rt_model_t *rt,
    const litenpu_io_info_t  *info,
    uint8_t                   owner_class,
    ltr_io_cache_t           *cache,
    ltr_row_layout_t         *out)
{
    int rc;

    if (out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (cache != NULL && cache->layout.resolved) {
        *out = cache->layout;
        return LITENPU_OK;
    }
    rc = ltr_resolve_row_layout(rt, info, owner_class, out);
    if (rc == LITENPU_OK && cache != NULL) {
        cache->layout = *out;
        cache->layout.resolved = true;
    }
    return rc;
}

int ltr_prepack_meta_cached(
    const litenpu_io_info_t *info,
    ltr_io_cache_t          *cache,
    bool                    *requires_out,
    uint32_t                *storage_bytes_out,
    uint32_t                *rows_out,
    uint32_t                *channels_out)
{
    uint32_t storage = 0u;
    uint32_t rows    = 0u;
    uint32_t ch      = 0u;
    bool     requires;

    if (info == NULL) {
        return -1;
    }
    requires = litenpu_io_requires_prepack(info);
    if (requires_out != NULL) {
        *requires_out = requires;
    }
    if (storage_bytes_out != NULL) {
        *storage_bytes_out = info->byte_size;
    }
    if (rows_out != NULL) {
        *rows_out = 0u;
    }
    if (channels_out != NULL) {
        *channels_out = 0u;
    }
    if (!requires) {
        return 0;
    }
    if (cache != NULL && cache->prepack.storage_bytes != 0u) {
        if (storage_bytes_out != NULL) {
            *storage_bytes_out = cache->prepack.storage_bytes;
        }
        if (rows_out != NULL) {
            *rows_out = cache->prepack.rows;
        }
        if (channels_out != NULL) {
            *channels_out = cache->prepack.channels;
        }
        return 0;
    }
    if (litenpu_io_storage_bytes(info, &storage) != 0 || storage == 0u) {
        return -1;
    }
    if (litenpu_io_logical_rows(info, &rows) != 0 || rows == 0u) {
        return -1;
    }
    ch = litenpu_io_logical_channels(info);
    if (ch == 0u) {
        return -1;
    }
    if (cache != NULL) {
        cache->prepack.storage_bytes = storage;
        cache->prepack.rows          = rows;
        cache->prepack.channels      = ch;
    }
    if (storage_bytes_out != NULL) {
        *storage_bytes_out = storage;
    }
    if (rows_out != NULL) {
        *rows_out = rows;
    }
    if (channels_out != NULL) {
        *channels_out = ch;
    }
    return 0;
}

int ltr_row_span_bytes(
    const ltr_row_layout_t *layout,
    bool                    full_physical,
    uint64_t               *span_out)
{
    if (layout == NULL || span_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (!layout->found) {
        return LITENPU_ERR_BAD_PLAN;
    }
    return lp_layout_rows_span_bytes(
        layout->rows,
        layout->row_bytes,
        layout->row_stride_bytes,
        full_physical ? 1 : 0,
        span_out
    );
}

int ltr_copy_input_rows(
    const ltr_row_layout_t *layout,
    const uint8_t          *src,
    uint8_t                *dst,
    uint8_t                 pad_byte,
    uint64_t               *written_bytes_out)
{
    uint64_t span = 0ULL;
    int      rc;

    if (layout == NULL || src == NULL || dst == NULL ||
        written_bytes_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *written_bytes_out = 0ULL;
    if (layout->row_stride_bytes > layout->row_bytes) {
        rc = ltr_row_span_bytes(layout, true, &span);
        if (rc != LITENPU_OK) {
            return rc;
        }
        rc = lp_layout_copy_rows_pad(
            src,
            layout->row_bytes,
            dst,
            layout->row_stride_bytes,
            layout->rows,
            layout->row_bytes,
            pad_byte
        );
        if (rc != LITENPU_OK) {
            return rc;
        }
        *written_bytes_out = span;
        return LITENPU_OK;
    }
    rc = ltr_row_span_bytes(layout, false, &span);
    if (rc != LITENPU_OK) {
        return rc;
    }
    if (span > (uint64_t)LITENPU_RUNNER_U32_MAX) {
        return LITENPU_ERR_BOUNDS;
    }
    if (src != dst) {
        litenpu_drv_memcpy(dst, src, (size_t)span);
    }
    *written_bytes_out = span;
    return LITENPU_OK;
}

int ltr_copy_output_logical(
    const ltr_row_layout_t *layout,
    const uint8_t          *src,
    uint8_t                *dst)
{
    uint64_t span = 0ULL;
    int      rc;

    if (layout == NULL || src == NULL || dst == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (layout->row_stride_bytes > layout->row_bytes) {
        return lp_layout_copy_rows_compact(
            src,
            layout->row_stride_bytes,
            dst,
            layout->rows,
            layout->row_bytes
        );
    }
    if (src != dst) {
        rc = ltr_row_span_bytes(layout, false, &span);
        if (rc != LITENPU_OK) {
            return rc;
        }
        if (span > (uint64_t)LITENPU_RUNNER_U32_MAX) {
            return LITENPU_ERR_BOUNDS;
        }
        litenpu_drv_memcpy(dst, src, (size_t)span);
    }
    return LITENPU_OK;
}

void litenpu_drv_prepack_rows_u8(
    const uint8_t *src,
    uint8_t       *dst,
    uint32_t       rows,
    uint32_t       logical_ch,
    uint32_t       row_stride,
    uint8_t        pad_value)
{
    (void)lp_layout_prepack_rows_u8(src, dst, rows, logical_ch,
                                    row_stride, pad_value);
}

int ltr_prepack_input_apply(
    const litenpu_runner_prepack_binding_t *binding,
    const litenpu_io_info_t                *info,
    uint32_t                                rows,
    uint32_t                                channels,
    const uint8_t                          *src_base,
    uint8_t                                *dst)
{
    const litenpu_tensor_view_t *src_view;
    lp_prepack_view_t            pv;
    uint64_t                     need;
    uint32_t                     xform;

    if (binding == NULL || info == NULL || src_base == NULL || dst == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if ((binding->flags & LITENPU_RUNNER_PREPACK_VIEW) == 0u ||
        binding->view == NULL ||
        (binding->flags & ~LITENPU_RUNNER_PREPACK_KNOWN_MASK) != 0u ||
        (binding->flags & LITENPU_RUNNER_PREPACK_STORAGE) != 0u) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (info->prepack_kind != (uint8_t)LITENPU_IO_PREPACK_CH_PAD_NHWC ||
        (info->dtype != (uint8_t)LITENPU_DTYPE_INT8 &&
         info->dtype != (uint8_t)LITENPU_DTYPE_UINT8)) {
        return LITENPU_ERR_BAD_ABI;
    }
    need = (uint64_t)rows * (uint64_t)info->row_stride_bytes;
    if (rows == 0u || channels == 0u || need != (uint64_t)binding->storage_bytes) {
        return LITENPU_ERR_BAD_ABI;
    }
    xform = (binding->flags & LITENPU_RUNNER_PREPACK_XFORM_MASK) >>
            LITENPU_RUNNER_PREPACK_XFORM_SHIFT;
    if (xform > (uint32_t)LP_LAYOUT_XFORM_NCL_NLC) {
        return LITENPU_ERR_INVALID_ARG;
    }
    src_view = (const litenpu_tensor_view_t *)binding->view;
    litenpu_drv_memzero(&pv, sizeof(pv));
    pv.shape            = src_view->shape;
    pv.byte_strides     = src_view->byte_strides;
    pv.rows             = rows;
    pv.channels         = channels;
    pv.row_stride_bytes = info->row_stride_bytes;
    pv.src_elem_bytes   = binding->src_elem_bytes;
    pv.ndim             = src_view->ndim;
    pv.prepack_kind     = info->prepack_kind;
    pv.dst_dtype        = info->dtype;
    pv.pad_value        = info->prepack_pad_value;
    pv.layout_xform     = (uint8_t)xform;
    pv.needs_quant      = ((binding->flags & LITENPU_RUNNER_PREPACK_NEEDS_QUANT) != 0u)
                              ? 1u : 0u;
    pv.is_contiguous    = ((binding->flags & LITENPU_RUNNER_PREPACK_CONTIG) != 0u)
                              ? 1u : 0u;
    pv.scale            = binding->scale;
    pv.zero_point       = binding->zero_point;
    return lp_layout_prepack_view_u8(&pv, src_base, dst, need);
}
