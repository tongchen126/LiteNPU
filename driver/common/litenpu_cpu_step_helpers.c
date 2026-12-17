/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Phase 5 CPU step freestanding helpers and specialized-path split from
 * `litenpu_cpu_step.c`. All operand layout/stride resolution is mechanical over
 * frozen v6 plan tensor descriptors and step accesses; layout copy/window/reshape
 * mechanics are delegated to the pure `lp_layout_*` primitives in
 * `litenpu_layout.c`. Freestanding C99: no allocation, no POSIX/libc I/O, no
 * mutable global state, no dynamic hooks/callbacks, and no 64-bit `/` or `%`.
 */

#include "litenpu_types.h"
#include "litenpu_cmd_builder.h"
#include "litenpu_plan_decode.h"
#include "litenpu_layout.h"
#include "litenpu_cpu_step.h"
#include "litenpu_cpu_step_helpers.h"

/* Low-Level Freestanding Helpers ---------------------------------------------------------------- */

void cs_zero(void *dst, size_t n)
{
    uint8_t *p = (uint8_t *)dst;
    size_t   i;
    for (i = 0u; i < n; ++i) {
        p[i] = 0u;
    }
}

static uint16_t cs_rd_le16(const uint8_t *p)
{
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static uint32_t cs_rd_le32(const uint8_t *p)
{
    return (uint32_t)p[0] |
           ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

static uint64_t cs_rd_le64(const uint8_t *p)
{
    return (uint64_t)cs_rd_le32(p) | ((uint64_t)cs_rd_le32(p + 4) << 32);
}

int32_t cs_i8_from_u8(uint8_t u)
{
    if (u <= 0x7Fu) {
        return (int32_t)u;
    }
    return (int32_t)u - 256;
}

int cs_mul_u32(uint32_t a, uint32_t b, uint32_t *out)
{
    if (a != 0u && b > (0xFFFFFFFFu / a)) {
        return LITENPU_ERR_BOUNDS;
    }
    *out = a * b;
    return LITENPU_OK;
}

int cs_mul_u32_3(uint32_t a, uint32_t b, uint32_t c, uint32_t *out)
{
    uint32_t t;
    int      rc = cs_mul_u32(a, b, &t);
    if (rc != LITENPU_OK) {
        return rc;
    }
    return cs_mul_u32(t, c, out);
}

const uint8_t *cs_lut_ptr(
    const lp_op_record_t *rec,
    const uint8_t        *epi_base,
    uint32_t              epi_rec_bytes)
{
    if (epi_base == NULL || (rec->layer_flags & LITENPU_LAYER_FLAG_FUSED_LUT) == 0u) {
        return NULL;
    }
    return epi_base + lp_layout_align_up_u32(epi_rec_bytes, 64u);
}

void cs_unpack_kernel_5b(
    const lp_op_record_t *rec,
    uint32_t             *kh_out,
    uint32_t             *kw_out,
    uint32_t             *sh_out,
    uint32_t             *sw_out)
{
    uint16_t kp = rec->kernel_packed;
    int      ext5 = (rec->op_type == (uint8_t)LITENPU_OP_CONV2D ||
                     rec->op_type == (uint8_t)LITENPU_OP_DEPTHWISE_CONV2D ||
                     rec->op_type == (uint8_t)LITENPU_OP_MAXPOOL2D ||
                     rec->op_type == (uint8_t)LITENPU_OP_AVGPOOL2D);
    uint8_t  r1 = ext5 ? rec->param1 : 0u;
    uint32_t kh = (uint32_t)((kp >> 12) & 0x0Fu) | (((r1 & 0x80u) != 0u) ? 0x10u : 0u);
    uint32_t kw = (uint32_t)((kp >> 8)  & 0x0Fu) | (((r1 & 0x40u) != 0u) ? 0x10u : 0u);
    uint32_t sh = (uint32_t)((kp >> 4)  & 0x0Fu) | (((r1 & 0x20u) != 0u) ? 0x10u : 0u);
    uint32_t sw = (uint32_t)(kp         & 0x0Fu) | (((r1 & 0x10u) != 0u) ? 0x10u : 0u);

    *kh_out = kh;
    *kw_out = kw;
    *sh_out = (sh == 0u) ? 1u : sh;
    *sw_out = (sw == 0u) ? 1u : sw;
}

/* Slot / Span Validation Helpers ---------------------------------------------------------------- */

static int cs_slot_lookup(
    const litenpu_cpu_step_ctx_t *ctx,
    uint16_t                      slot,
    const uint8_t               **base_out,
    uint64_t                     *size_out,
    int                          *has_size_out)
{
    *base_out     = NULL;
    *size_out     = 0ULL;
    *has_size_out = 0;
    if (ctx == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if ((uint32_t)slot >= ctx->slot_count) {
        return LITENPU_ERR_BOUNDS;
    }
    if (ctx->slot_ptrs != NULL) {
        *base_out = ctx->slot_ptrs[slot];
    }
    if (ctx->loaded != NULL) {
        const uint8_t *raw;
        if (ctx->loaded->buffers_raw == NULL ||
            (uint32_t)slot >= ctx->loaded->buffer_count) {
            return LITENPU_ERR_BOUNDS;
        }
        raw = ctx->loaded->buffers_raw +
              (size_t)(uint32_t)slot * (size_t)LP_BUFFER_SLOT_BYTES;
        *size_out = cs_rd_le64(raw + LP_BUFFER_SLOT_OFFSET_SIZE);
        *has_size_out = 1;
    }
    return LITENPU_OK;
}

int cs_ptr_at(
    const litenpu_cpu_step_ctx_t *ctx,
    uint16_t                      slot,
    uint32_t                      off,
    const uint8_t               **ptr_out)
{
    const uint8_t *base;
    uint64_t       size;
    int            has_size;
    int            rc;

    *ptr_out = NULL;
    rc = cs_slot_lookup(ctx, slot, &base, &size, &has_size);
    if (rc != LITENPU_OK) {
        return rc;
    }
    if (has_size && (uint64_t)off > size) {
        return LITENPU_ERR_BOUNDS;
    }
    if (base != NULL) {
        *ptr_out = base + (size_t)off;
    }
    return LITENPU_OK;
}

int cs_check_span(
    const litenpu_cpu_step_ctx_t *ctx,
    uint16_t                      slot,
    uint32_t                      off,
    uint64_t                      need,
    int                           require_ptr)
{
    const uint8_t *base;
    uint64_t       size;
    int            has_size;
    uint64_t       max_size_t = (uint64_t)(~(size_t)0);
    int            rc;

    rc = cs_slot_lookup(ctx, slot, &base, &size, &has_size);
    if (rc != LITENPU_OK) {
        return rc;
    }
    if (require_ptr && base == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (has_size) {
        if ((uint64_t)off > size || need > (size - (uint64_t)off)) {
            return LITENPU_ERR_BOUNDS;
        }
    }
    if ((uint64_t)off > max_size_t ||
        need > (max_size_t - (uint64_t)off)) {
        return LITENPU_ERR_BOUNDS;
    }
    return LITENPU_OK;
}

int cs_check_rows(
    const litenpu_cpu_step_ctx_t *ctx,
    uint16_t                      slot,
    uint32_t                      off,
    uint32_t                      rows,
    uint32_t                      cols,
    uint32_t                      row_stride_elems,
    uint32_t                      elem_bytes,
    int                           tail_fill,
    int                           require_ptr)
{
    uint64_t span;
    int      rc;

    if (elem_bytes != 1u && elem_bytes != 2u && elem_bytes != 4u) {
        return LITENPU_ERR_UNSUPPORTED_DTYPE;
    }
    if (tail_fill && elem_bytes != 1u) {
        return LITENPU_ERR_BAD_PLAN;
    }
    rc = lp_layout_rows_span_elems(rows, cols, elem_bytes,
                                   row_stride_elems, tail_fill, &span);
    if (rc != LITENPU_OK) {
        return rc;
    }
    return cs_check_span(ctx, slot, off, span, require_ptr);
}

int cs_check_epi_common(
    const litenpu_cpu_step_ctx_t *ctx,
    const lp_op_record_t         *rec,
    uint32_t                      read_bytes,
    uint32_t                      lut_base_bytes,
    int                           require_ptr)
{
    int      fused = (rec->layer_flags & LITENPU_LAYER_FLAG_FUSED_LUT) != 0;
    uint64_t need  = (uint64_t)read_bytes;

    if (fused) {
        uint64_t lut_end = (uint64_t)lp_layout_align_up_u32(lut_base_bytes, 64u) + 256ULL;
        if (lut_end > need) {
            need = lut_end;
        }
    }
    if (need == 0ULL) {
        return LITENPU_OK;
    }
    if (require_ptr || fused) {
        return cs_check_span(ctx, rec->epilogue_slot, rec->epilogue_pkg_off,
                             need, 1);
    }
    if (ctx->slot_ptrs == NULL ||
        (uint32_t)rec->epilogue_slot >= ctx->slot_count ||
        ctx->slot_ptrs[rec->epilogue_slot] == NULL) {
        return LITENPU_OK;
    }
    return cs_check_span(ctx, rec->epilogue_slot, rec->epilogue_pkg_off,
                         need, 1);
}

static int cs_step_access_span_len(
    const litenpu_cpu_step_ctx_t *ctx,
    uint16_t                      slot,
    uint32_t                      byte_offset,
    uint8_t                       required_mode,
    uint32_t                     *len_out)
{
    const lp_step_t *step;
    uint32_t         i;

    if (ctx == NULL || len_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *len_out = 0u;
    step = ctx->step;
    if (step == NULL) {
        return LITENPU_ERR_UNSUPPORTED_OP;
    }
    if (ctx->loaded == NULL || ctx->loaded->access_raw == NULL) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if ((uint64_t)step->access_offset + (uint64_t)step->access_count >
        (uint64_t)ctx->loaded->access_count) {
        return LITENPU_ERR_BAD_PLAN;
    }
    for (i = 0u; i < step->access_count; ++i) {
        lp_access_t acc;
        int         rc;

        cs_zero(&acc, sizeof(acc));
        rc = lp_load_read_access(ctx->loaded, step->access_offset + i, &acc);
        if (rc != LITENPU_OK) {
            return rc;
        }
        if (acc.mode > (uint8_t)LP_ACCESS_RW) {
            return LITENPU_ERR_BAD_PLAN;
        }
        if (acc.buffer_slot == slot && acc.byte_offset == byte_offset &&
            (acc.mode == required_mode || acc.mode == (uint8_t)LP_ACCESS_RW)) {
            *len_out = acc.byte_len;
            return LITENPU_OK;
        }
    }
    return LITENPU_ERR_BAD_PLAN;
}

int cs_check_weights(
    const litenpu_cpu_step_ctx_t *ctx,
    const lp_op_record_t         *rec,
    uint64_t                      need,
    int                           require_ptr)
{
    uint32_t frozen_len = 0u;
    int      rc;

    if (ctx != NULL && ctx->step != NULL) {
        rc = cs_step_access_span_len(ctx, rec->weight_slot,
                                     rec->weight_pkg_off,
                                     (uint8_t)LP_ACCESS_READ, &frozen_len);
        if (rc != LITENPU_OK) {
            return rc;
        }
        if (need > (uint64_t)frozen_len) {
            return LITENPU_ERR_BOUNDS;
        }
        return cs_check_span(ctx, rec->weight_slot, rec->weight_pkg_off,
                             (uint64_t)frozen_len, require_ptr);
    }
    return cs_check_span(ctx, rec->weight_slot, rec->weight_pkg_off,
                         need, require_ptr);
}

/* Mechanical Frozen-Descriptor Operand Resolution ---------------------------------------------- */

static int cs_desc_shape_from_raw(
    const uint8_t *raw,
    uint32_t      *rows_out,
    uint32_t      *cols_out)
{
    uint32_t ndim;
    uint32_t rows;
    uint32_t cols;
    uint32_t d;

    ndim = (uint32_t)raw[LP_TENSOR_DESC_OFFSET_NDIM];
    if (ndim == 0u || ndim > (uint32_t)LP_MAX_DIMS) {
        return 0;
    }
    rows = cs_rd_le32(raw + LP_TENSOR_DESC_OFFSET_DIMS);
    if (rows == 0u) {
        return 0;
    }
    if (ndim == 1u) {
        cols = rows;
        rows = 1u;
    } else {
        cols = 1u;
        for (d = 1u; d < ndim; ++d) {
            uint32_t dim_v = cs_rd_le32(
                raw + LP_TENSOR_DESC_OFFSET_DIMS +
                (size_t)d * (size_t)sizeof(uint32_t));
            uint32_t prod;
            if (dim_v == 0u ||
                cs_mul_u32(cols, dim_v, &prod) != LITENPU_OK) {
                return 0;
            }
            cols = prod;
        }
    }
    if (cols == 0u) {
        return 0;
    }
    *rows_out = rows;
    *cols_out = cols;
    return 1;
}

static int cs_step_require_access(
    const litenpu_cpu_step_ctx_t *ctx,
    uint16_t                      slot,
    uint32_t                      byte_offset,
    uint32_t                      span_len,
    uint8_t                       required_mode)
{
    const lp_step_t *step;
    uint32_t         i;

    if (ctx->step == NULL) {
        return LITENPU_OK;
    }
    step = ctx->step;
    if (ctx->loaded == NULL || ctx->loaded->access_raw == NULL) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if ((uint64_t)step->access_offset + (uint64_t)step->access_count >
        (uint64_t)ctx->loaded->access_count) {
        return LITENPU_ERR_BAD_PLAN;
    }
    for (i = 0u; i < step->access_count; ++i) {
        lp_access_t acc;
        int         rc;

        cs_zero(&acc, sizeof(acc));
        rc = lp_load_read_access(ctx->loaded, step->access_offset + i, &acc);
        if (rc != LITENPU_OK) {
            return rc;
        }
        if (acc.mode > (uint8_t)LP_ACCESS_RW) {
            return LITENPU_ERR_BAD_PLAN;
        }
        if (acc.buffer_slot != slot || acc.byte_offset != byte_offset ||
            (span_len != 0u && acc.byte_len != span_len)) {
            continue;
        }
        if (acc.mode == required_mode || acc.mode == (uint8_t)LP_ACCESS_RW) {
            return LITENPU_OK;
        }
    }
    return LITENPU_ERR_BAD_PLAN;
}

int cs_resolve_operand_layout(
    const litenpu_cpu_step_ctx_t *ctx,
    uint16_t                      slot,
    uint32_t                      byte_offset,
    int                           dtype_any,
    uint8_t                       dtype_code,
    uint32_t                      rows,
    uint32_t                      cols,
    uint8_t                       required_access_mode,
    cs_operand_layout_t          *out)
{
    const lp_loaded_package_t *loaded;
    uint32_t                   ti;
    cs_operand_layout_t        found_layout;
    int                        found = 0;
    uint32_t                   phase;

    if (out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    cs_zero(out, sizeof(*out));
    if (ctx == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    loaded = ctx->loaded;
    if (loaded == NULL || loaded->tensors_raw == NULL ||
        loaded->tensor_count == 0u) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if (rows == 0u || cols == 0u) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if (!dtype_any) {
        uint32_t check_bytes = 0u;
        int      drc = lp_layout_dtype_elem_bytes(dtype_code, &check_bytes);
        if (drc != LITENPU_OK) {
            return (drc == LITENPU_ERR_UNSUPPORTED_DTYPE)
                ? LITENPU_ERR_BAD_PLAN
                : drc;
        }
    }
    for (phase = 0u; phase < 2u; ++phase) {
        found = 0;
        for (ti = 0u; ti < loaded->tensor_count; ++ti) {
            const uint8_t *raw = loaded->tensors_raw +
                (size_t)ti * (size_t)LP_TENSOR_DESC_BYTES;
            uint32_t span_count;
            uint32_t span_i;
            uint32_t desc_rows = 0u;
            uint32_t desc_cols = 0u;
            uint32_t desc_off;
            uint8_t  dt;
            uint8_t  layout_kind;

            dt = raw[LP_TENSOR_DESC_OFFSET_DTYPE];
            if (!dtype_any && dt != dtype_code) {
                continue;
            }
            layout_kind = raw[LP_TENSOR_DESC_OFFSET_LAYOUT_KIND];
            if (layout_kind > (uint8_t)LP_LAYOUT_ONCHIP) {
                continue;
            }
            desc_off = cs_rd_le32(raw + LP_TENSOR_DESC_OFFSET_OFFSET_BYTES);
            if (desc_off != byte_offset) {
                continue;
            }
            if (phase == 0u) {
                if (!cs_desc_shape_from_raw(raw, &desc_rows, &desc_cols)) {
                    continue;
                }
                if (desc_rows != rows || desc_cols != cols) {
                    continue;
                }
            }
            span_count = (uint32_t)raw[LP_TENSOR_DESC_OFFSET_SPAN_COUNT];
            if (span_count > (uint32_t)LP_MAX_SPANS) {
                return LITENPU_ERR_BAD_PLAN;
            }
            for (span_i = 0u; span_i < span_count; ++span_i) {
                const uint8_t *sp = raw + LP_TENSOR_DESC_OFFSET_SPANS +
                    (size_t)span_i * (size_t)LP_MEMORY_SPAN_BYTES;
                uint16_t sp_slot = cs_rd_le16(sp + LP_MEMORY_SPAN_OFFSET_BUFFER_SLOT);
                uint32_t sp_off  = cs_rd_le32(sp + LP_MEMORY_SPAN_OFFSET_BYTE_OFFSET);
                uint32_t sp_len  = cs_rd_le32(sp + LP_MEMORY_SPAN_OFFSET_BYTE_LEN);
                uint32_t elem_bytes = 0u;
                uint32_t stride_bytes;
                uint32_t stride_elems = 0u;
                uint64_t need;
                int      rc;

                if (slot != (uint16_t)CS_OPERAND_SLOT_ANY && sp_slot != slot) {
                    continue;
                }
                if (sp_off != byte_offset) {
                    continue;
                }
                if (loaded->buffers_raw != NULL &&
                    (uint32_t)sp_slot >= loaded->buffer_count) {
                    return LITENPU_ERR_BAD_PLAN;
                }
                if (ctx->slot_ptrs != NULL &&
                    (uint32_t)sp_slot >= ctx->slot_count) {
                    return LITENPU_ERR_BAD_PLAN;
                }
                rc = lp_layout_dtype_elem_bytes(dt, &elem_bytes);
                if (rc != LITENPU_OK) {
                    return LITENPU_ERR_BAD_PLAN;
                }
                stride_bytes = cs_rd_le32(raw + LP_TENSOR_DESC_OFFSET_ROW_STRIDE_BYTES);
                /* Validate the frozen physical row stride against the operand width. */
                rc = lp_layout_row_stride_elems(
                    stride_bytes, dt, cols, &stride_elems);
                if (rc != LITENPU_OK) {
                    continue;
                }
                rc = lp_layout_rows_span_elems(
                    rows, cols, elem_bytes, stride_elems, 0, &need);
                if (rc != LITENPU_OK) {
                    return rc;
                }
                if ((uint64_t)sp_len < need) {
                    continue;
                }
                if (required_access_mode != 0xFFu) {
                    rc = cs_step_require_access(ctx, sp_slot, sp_off,
                                                sp_len, required_access_mode);
                    if (rc != LITENPU_OK) {
                        continue;
                    }
                }
                if (found != 0) {
                    if (found_layout.dtype != dt ||
                        found_layout.layout_kind != layout_kind ||
                        found_layout.slot != sp_slot ||
                        found_layout.row_stride_bytes != stride_bytes ||
                        found_layout.row_stride_elems != stride_elems ||
                        found_layout.span_len != sp_len) {
                        return LITENPU_ERR_BAD_PLAN;
                    }
                } else {
                    found_layout.layout_kind = layout_kind;
                    found_layout.dtype = dt;
                    found_layout.slot = sp_slot;
                    found_layout.elem_bytes = elem_bytes;
                    found_layout.row_stride_bytes = stride_bytes;
                    found_layout.row_stride_elems = stride_elems;
                    found_layout.rows = rows;
                    found_layout.cols = cols;
                    found_layout.byte_offset = byte_offset;
                    found_layout.span_len = sp_len;
                    found = 1;
                }
                break;
            }
        }
        if (found != 0) {
            break;
        }
    }
    if (found == 0) {
        return LITENPU_ERR_BAD_PLAN;
    }
    *out = found_layout;
    return LITENPU_OK;
}

static int cs_flatten_layouts_identical(
    const cs_operand_layout_t *a,
    const cs_operand_layout_t *b)
{
    uint64_t a_total;
    uint64_t b_total;
    uint64_t a_row_bytes;
    uint64_t b_row_bytes;
    int      a_onchip;
    int      b_onchip;

    if (a == NULL || b == NULL) {
        return 0;
    }
    if (a->dtype != b->dtype || a->elem_bytes == 0u ||
        a->elem_bytes != b->elem_bytes) {
        return 0;
    }
    if (a->slot != b->slot || a->byte_offset != b->byte_offset) {
        return 0;
    }
    a_onchip = (a->layout_kind == (uint8_t)LP_LAYOUT_ONCHIP) ? 1 : 0;
    b_onchip = (b->layout_kind == (uint8_t)LP_LAYOUT_ONCHIP) ? 1 : 0;
    if (a_onchip != b_onchip) {
        return 0;
    }
    a_total = (uint64_t)a->rows * (uint64_t)a->cols;
    b_total = (uint64_t)b->rows * (uint64_t)b->cols;
    if (a_total == 0ULL || a_total != b_total) {
        return 0;
    }
    if (a->rows == 1u && b->rows == 1u) {
        return 1;
    }
    a_row_bytes = (uint64_t)a->cols * (uint64_t)a->elem_bytes;
    b_row_bytes = (uint64_t)b->cols * (uint64_t)b->elem_bytes;
    if (a->rows == 1u && (uint64_t)b->row_stride_bytes == b_row_bytes) {
        return 1;
    }
    if (b->rows == 1u && (uint64_t)a->row_stride_bytes == a_row_bytes) {
        return 1;
    }
    if (a->rows == b->rows && a->cols == b->cols &&
        a->row_stride_bytes == b->row_stride_bytes) {
        return 1;
    }
    if ((uint64_t)a->row_stride_bytes == a_row_bytes &&
        (uint64_t)b->row_stride_bytes == b_row_bytes) {
        return 1;
    }
    return 0;
}

int cs_flatten_identity_view(
    const lp_op_record_t         *rec,
    const litenpu_cpu_step_ctx_t *ctx)
{
    cs_operand_layout_t in_layout;
    cs_operand_layout_t out_layout;
    uint32_t            in_rows;
    uint32_t            out_rows;
    uint8_t             in_dt;
    uint8_t             out_dt;
    int                 rc;

    if (rec == NULL || ctx == NULL) {
        return 0;
    }
    if (rec->op_type != (uint8_t)LITENPU_OP_FLATTEN_RESHAPE) {
        return 0;
    }
    if ((rec->layer_flags &
         (uint16_t)LITENPU_LAYER_FLAG_IN_PLACE_ALIAS) == 0u) {
        return 0;
    }
    if (rec->input_slot == (uint16_t)LP_DEC_OP_RECORD_SLOT_NONE ||
        rec->output_slot == (uint16_t)LP_DEC_OP_RECORD_SLOT_NONE ||
        rec->input_slot != rec->output_slot ||
        rec->in_arena_off != rec->out_arena_off) {
        return 0;
    }
    in_dt = (uint8_t)rec->in_dtype;
    out_dt = (uint8_t)(rec->out_dtype & 0xFFu);
    if (out_dt == 0u) {
        out_dt = (uint8_t)LITENPU_DTYPE_INT8;
    }
    if (in_dt != out_dt) {
        return 0;
    }
    if (cs_mul_u32((uint32_t)rec->in_h, (uint32_t)rec->in_w, &in_rows) != LITENPU_OK ||
        cs_mul_u32((uint32_t)rec->out_h, (uint32_t)rec->out_w, &out_rows) != LITENPU_OK) {
        return 0;
    }
    if (in_rows == 0u || out_rows == 0u || rec->in_c == 0u || rec->out_c == 0u) {
        return 0;
    }
    if ((uint64_t)in_rows * (uint64_t)rec->in_c !=
        (uint64_t)out_rows * (uint64_t)rec->out_c) {
        return 0;
    }
    cs_zero(&in_layout, sizeof(in_layout));
    cs_zero(&out_layout, sizeof(out_layout));
    rc = cs_resolve_operand_layout(
        ctx, rec->input_slot, rec->in_arena_off, 0, in_dt,
        in_rows, (uint32_t)rec->in_c, (uint8_t)LP_ACCESS_MODE_READ,
        &in_layout);
    if (rc != LITENPU_OK) {
        return 0;
    }
    rc = cs_resolve_operand_layout(
        ctx, rec->output_slot, rec->out_arena_off, 0, out_dt,
        out_rows, (uint32_t)rec->out_c, (uint8_t)LP_ACCESS_MODE_WRITE,
        &out_layout);
    if (rc != LITENPU_OK) {
        return 0;
    }
    return cs_flatten_layouts_identical(&in_layout, &out_layout);
}

/* Dedicated Specialized Paths ------------------------------------------------------------------ */

int cs_exec_slice(
    const lp_op_record_t         *rec,
    const litenpu_cpu_step_ctx_t *ctx,
    const litenpu_cpu_op_desc_t  *op)
{
    uint32_t h0 = ((rec->pads_packed >> 24) & 0xFFu) |
                  (((rec->pads_packed >> 8) & 0xFFu) << 8);
    uint32_t w0 = ((rec->pads_packed >> 16) & 0xFFu) |
                  ((rec->pads_packed & 0xFFu) << 8);
    uint32_t c0 = (uint32_t)((uint16_t)rec->param3 |
                             ((uint16_t)rec->param4 << 8));
    uint32_t hs = ((rec->kernel_packed >> 12) & 0x0Fu)
        ? ((rec->kernel_packed >> 12) & 0x0Fu) : 1u;
    uint32_t ws = ((rec->kernel_packed >> 8) & 0x0Fu)
        ? ((rec->kernel_packed >> 8) & 0x0Fu) : 1u;
    uint32_t cs = ((rec->kernel_packed >> 4) & 0x0Fu)
        ? ((rec->kernel_packed >> 4) & 0x0Fu) : 1u;
    uint32_t in_rows;
    uint32_t out_rows;
    const uint8_t *in1;
    uint8_t       *out;
    int            rc;

    if (rec->op_type != (uint8_t)LITENPU_OP_SLICE) {
        return LITENPU_ERR_UNSUPPORTED_OP;
    }
    if (op->in1_row_stride == 0u || op->out_row_stride == 0u) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if (op->in_h == 0u || op->in_w == 0u || op->in_c == 0u ||
        op->out_h == 0u || op->out_w == 0u || op->out_c == 0u) {
        return LITENPU_ERR_BOUNDS;
    }
    if (op->in1_row_stride < op->in_c || op->out_row_stride < op->out_c) {
        return LITENPU_ERR_BOUNDS;
    }
    if (cs_mul_u32((uint32_t)op->in_h, (uint32_t)op->in_w, &in_rows) != LITENPU_OK ||
        cs_mul_u32((uint32_t)op->out_h, (uint32_t)op->out_w, &out_rows) != LITENPU_OK) {
        return LITENPU_ERR_BOUNDS;
    }
    rc = cs_check_rows(ctx, rec->input_slot, rec->in_arena_off,
                       in_rows, op->in_c, op->in1_row_stride, 1u, 0, 1);
    if (rc != LITENPU_OK) {
        return rc;
    }
    rc = cs_check_rows(ctx, rec->output_slot, rec->out_arena_off,
                       out_rows, op->out_c, op->out_row_stride, 1u, 0, 1);
    if (rc != LITENPU_OK) {
        return rc;
    }
    rc = cs_ptr_at(ctx, rec->input_slot, rec->in_arena_off, &in1);
    if (rc != LITENPU_OK) {
        return rc;
    }
    if (in1 == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    {
        const uint8_t *out_base = NULL;
        rc = cs_ptr_at(ctx, rec->output_slot, rec->out_arena_off, &out_base);
        if (rc != LITENPU_OK) {
            return rc;
        }
        if (out_base == NULL) {
            return LITENPU_ERR_NULL_PTR;
        }
        out = (uint8_t *)(uintptr_t)out_base;
    }
    return lp_layout_slice_copy_bytes(
        in1, op->in1_row_stride, out, op->out_row_stride,
        op->in_h, op->in_w, op->in_c,
        op->out_h, op->out_w, op->out_c,
        h0, w0, c0, hs, ws, cs);
}

int cs_exec_flatten(
    const lp_op_record_t         *rec,
    const litenpu_cpu_step_ctx_t *ctx,
    const litenpu_cpu_op_desc_t  *op)
{
    uint8_t  in_code = rec->in_dtype;
    uint8_t  out_code = (uint8_t)(rec->out_dtype & 0xFFu);
    uint32_t elem = 0u;
    uint32_t in_rows;
    uint32_t in_cols;
    uint32_t out_rows;
    uint32_t out_cols;
    uint32_t s1;
    uint32_t dstr;
    uint32_t s1_bytes = 0u;
    uint32_t dstr_bytes = 0u;
    uint64_t tot_in;
    uint64_t tot_out;
    const uint8_t *src = NULL;
    const uint8_t *out_const = NULL;
    int            rc;

    if (in_code == (uint8_t)LITENPU_DTYPE_INT32 ||
        out_code == (uint8_t)LITENPU_DTYPE_INT32) {
        if (in_code != out_code) {
            return LITENPU_ERR_UNSUPPORTED_DTYPE;
        }
        elem = 4u;
    } else if (in_code == (uint8_t)LITENPU_DTYPE_INT8 ||
               in_code == (uint8_t)LITENPU_DTYPE_UINT8) {
        if (out_code != (uint8_t)LITENPU_DTYPE_INT8 &&
            out_code != (uint8_t)LITENPU_DTYPE_UINT8) {
            return LITENPU_ERR_UNSUPPORTED_DTYPE;
        }
        elem = 1u;
    } else {
        return LITENPU_ERR_UNSUPPORTED_DTYPE;
    }
    in_rows  = (uint32_t)op->in_h * (uint32_t)op->in_w;
    in_cols  = op->in_c;
    out_rows = (uint32_t)op->out_h * (uint32_t)op->out_w;
    out_cols = op->out_c;
    tot_in   = (uint64_t)in_rows * (uint64_t)in_cols;
    tot_out  = (uint64_t)out_rows * (uint64_t)out_cols;
    if (tot_in != tot_out) {
        return LITENPU_ERR_BOUNDS;
    }
    if (tot_in == 0ULL) {
        return LITENPU_OK;
    }
    if (in_cols == 0u || out_cols == 0u) {
        return LITENPU_ERR_BOUNDS;
    }
    if (op->in1_row_stride == 0u || op->out_row_stride == 0u) {
        return LITENPU_ERR_BAD_PLAN;
    }
    s1 = op->in1_row_stride;
    dstr = op->out_row_stride;
    rc = cs_check_rows(ctx, rec->input_slot, rec->in_arena_off,
                       in_rows, in_cols, s1, elem, 0, 1);
    if (rc != LITENPU_OK) {
        return rc;
    }
    rc = cs_check_rows(ctx, rec->output_slot, rec->out_arena_off,
                       out_rows, out_cols, dstr, elem, 0, 1);
    if (rc != LITENPU_OK) {
        return rc;
    }
    rc = cs_ptr_at(ctx, rec->input_slot, rec->in_arena_off, &src);
    if (rc != LITENPU_OK) {
        return rc;
    }
    rc = cs_ptr_at(ctx, rec->output_slot, rec->out_arena_off, &out_const);
    if (rc != LITENPU_OK) {
        return rc;
    }
    if (src == NULL || out_const == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    rc = lp_layout_row_stride_bytes(s1, elem, &s1_bytes);
    if (rc != LITENPU_OK) {
        return rc;
    }
    rc = lp_layout_row_stride_bytes(dstr, elem, &dstr_bytes);
    if (rc != LITENPU_OK) {
        return rc;
    }
    return lp_layout_reshape_copy_2d(
        src, s1_bytes, (uint8_t *)(uintptr_t)out_const, dstr_bytes,
        in_rows, in_cols, out_rows, out_cols, elem);
}

int cs_exec_quant_boundary(
    const lp_op_record_t         *rec,
    const litenpu_cpu_step_ctx_t *ctx,
    const litenpu_cpu_op_desc_t  *op)
{
    uint8_t  in_code = rec->in_dtype;
    uint8_t  out_code = (uint8_t)(rec->out_dtype & 0xFFu);
    uint32_t in_elem = 0u;
    uint32_t out_elem = 0u;
    uint32_t rows;
    uint32_t cols = op->out_c;
    uint32_t in_cols = op->in_c;
    uint32_t s1;
    uint32_t dstr;
    const uint8_t *src = NULL;
    const uint8_t *out_const = NULL;
    int            rc;

    if (in_code != (uint8_t)LITENPU_DTYPE_INT8 &&
        in_code != (uint8_t)LITENPU_DTYPE_UINT8 &&
        in_code != (uint8_t)LITENPU_DTYPE_INT32) {
        return LITENPU_ERR_UNSUPPORTED_DTYPE;
    }
    if (out_code != (uint8_t)LITENPU_DTYPE_INT8 &&
        out_code != (uint8_t)LITENPU_DTYPE_UINT8 &&
        out_code != (uint8_t)LITENPU_DTYPE_INT32) {
        return LITENPU_ERR_UNSUPPORTED_DTYPE;
    }
    rc = lp_layout_dtype_elem_bytes(in_code, &in_elem);
    if (rc != LITENPU_OK) {
        return rc;
    }
    rc = lp_layout_dtype_elem_bytes(out_code, &out_elem);
    if (rc != LITENPU_OK) {
        return rc;
    }
    rows = (uint32_t)op->out_h * (uint32_t)op->out_w;
    if (cols == 0u || in_cols == 0u) {
        return LITENPU_ERR_BOUNDS;
    }
    if (rows == 0u) {
        return LITENPU_OK;
    }
    if (cols != in_cols && in_cols != 1u) {
        return LITENPU_ERR_BOUNDS;
    }
    if (op->in1_row_stride == 0u || op->out_row_stride == 0u) {
        return LITENPU_ERR_BAD_PLAN;
    }
    s1 = op->in1_row_stride;
    dstr = op->out_row_stride;
    rc = cs_check_rows(ctx, rec->input_slot, rec->in_arena_off,
                       rows, in_cols, s1, in_elem, 0, 1);
    if (rc != LITENPU_OK) {
        return rc;
    }
    rc = cs_check_rows(ctx, rec->output_slot, rec->out_arena_off,
                       rows, cols, dstr, out_elem, 0, 1);
    if (rc != LITENPU_OK) {
        return rc;
    }
    rc = cs_ptr_at(ctx, rec->input_slot, rec->in_arena_off, &src);
    if (rc != LITENPU_OK) {
        return rc;
    }
    rc = cs_ptr_at(ctx, rec->output_slot, rec->out_arena_off, &out_const);
    if (rc != LITENPU_OK) {
        return rc;
    }
    if (src == NULL || out_const == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    return lp_layout_convert_rows_2d(
        src, in_code, s1, (uint8_t *)(uintptr_t)out_const, out_code, dstr,
        rows, in_cols, cols, rec->clamp_min, rec->clamp_max);
}
