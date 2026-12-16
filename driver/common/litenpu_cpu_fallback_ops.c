/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Strictly Freestanding C99 bit-exact CPU fallback layout, shape, and reduction
 * operator implementations (`litenpu_cpu_fallback_ops.c`), split from
 * `litenpu_cpu_fallback.c`.
 *
 * Zero OS/POSIX/libc/<math.h>/<string.h> dependencies and zero `malloc`/`free`.
 */

#include "litenpu_types.h"

#include "litenpu_cmd_builder.h"
#include "litenpu_cpu_fallback_ops.h"

int cf_exec_concat(
    const litenpu_cpu_op_desc_t *op,
    const litenpu_cpu_exec_layout_t *lay)
{
    uint32_t batch;
    uint32_t in_h;
    uint32_t in_w;
    uint32_t in_c;
    uint32_t out_h;
    uint32_t out_w;
    uint32_t out_c;
    uint32_t offset;
    uint32_t b;
    int      rc;

    if (op->in1 == NULL || op->out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (op->batch == 0u) {
        return LITENPU_ERR_BOUNDS;
    }

    batch  = op->batch;
    in_h   = op->in_h;
    in_w   = op->in_w;
    in_c   = op->in_c;
    out_h  = op->out_h;
    out_w  = op->out_w;
    out_c  = op->out_c;
    offset = op->aux_param;
    if (in_h == 0u || in_w == 0u || in_c == 0u ||
        out_h == 0u || out_w == 0u || out_c == 0u) {
        return LITENPU_ERR_BOUNDS;
    }

    for (b = 0u; b < batch; ++b) {
        if (in_h != out_h) {
            uint64_t m_rows  = (uint64_t)in_h * (uint64_t)in_w;
            uint64_t row_off = (uint64_t)offset * (uint64_t)out_w;
            uint64_t m;
            if (in_w != out_w || in_c != out_c || ((uint64_t)offset + (uint64_t)in_h) > (uint64_t)out_h) {
                return LITENPU_ERR_BOUNDS;
            }
            for (m = 0ULL; m < m_rows; ++m) {
                uint32_t in_row = b * (in_h * in_w) + (uint32_t)m;
                uint32_t out_row = b * (out_h * out_w) + (uint32_t)(row_off + m);
                uint32_t c;
                for (c = 0u; c < in_c; ++c) {
                    uint8_t v = 0u;
                    rc = lp_layout_matrix_read_byte(&lay->in1, (const uint8_t *)op->in1, in_row, c, &v);
                    if (rc != LITENPU_OK) {
                        return rc;
                    }
                    if (op->lut256 != NULL) {
                        v = op->lut256[v];
                    }
                    rc = lp_layout_matrix_write_group_byte(&lay->out, (uint8_t *)op->out,
                                                          out_row, 0u, c, v);
                    if (rc != LITENPU_OK) {
                        return rc;
                    }
                }
            }
        } else if (in_w != out_w) {
            uint32_t h;
            if (in_c != out_c || ((uint64_t)offset + (uint64_t)in_w) > (uint64_t)out_w) {
                return LITENPU_ERR_BOUNDS;
            }
            for (h = 0u; h < in_h; ++h) {
                uint32_t w;
                for (w = 0u; w < in_w; ++w) {
                    uint32_t in_row = b * (in_h * in_w) + h * in_w + w;
                    uint32_t out_row = b * (out_h * out_w) + h * out_w + offset + w;
                    uint32_t c;
                    for (c = 0u; c < in_c; ++c) {
                        uint8_t v = 0u;
                        rc = lp_layout_matrix_read_byte(&lay->in1, (const uint8_t *)op->in1, in_row, c, &v);
                        if (rc != LITENPU_OK) {
                            return rc;
                        }
                        if (op->lut256 != NULL) {
                            v = op->lut256[v];
                        }
                        rc = lp_layout_matrix_write_group_byte(&lay->out, (uint8_t *)op->out,
                                                              out_row, 0u, c, v);
                        if (rc != LITENPU_OK) {
                            return rc;
                        }
                    }
                }
            }
        } else {
            uint64_t m_rows = (uint64_t)out_h * (uint64_t)out_w;
            uint64_t m;
            if (((uint64_t)offset + (uint64_t)in_c) > (uint64_t)out_c) {
                return LITENPU_ERR_BOUNDS;
            }
            for (m = 0ULL; m < m_rows; ++m) {
                uint32_t in_row = b * (in_h * in_w) + (uint32_t)m;
                uint32_t out_row = b * (out_h * out_w) + (uint32_t)m;
                uint32_t c;
                for (c = 0u; c < in_c; ++c) {
                    uint8_t v = 0u;
                    rc = lp_layout_matrix_read_byte(&lay->in1, (const uint8_t *)op->in1, in_row, c, &v);
                    if (rc != LITENPU_OK) {
                        return rc;
                    }
                    if (op->lut256 != NULL) {
                        v = op->lut256[v];
                    }
                    rc = lp_layout_matrix_write_group_byte(&lay->out, (uint8_t *)op->out,
                                                          out_row, 0u, offset + c, v);
                    if (rc != LITENPU_OK) {
                        return rc;
                    }
                }
            }
        }
    }
    return LITENPU_OK;
}

int cf_exec_slice(
    const litenpu_cpu_op_desc_t *op,
    const litenpu_cpu_exec_layout_t *lay)
{
    uint32_t batch;
    uint32_t in_h;
    uint32_t in_w;
    uint32_t in_c;
    uint32_t out_h;
    uint32_t out_w;
    uint32_t out_c;
    uint32_t start_h;
    uint32_t start_w;
    uint32_t start_c;
    uint32_t step_h;
    uint32_t step_w;
    uint32_t step_c;
    uint32_t b;
    int      rc;

    if (op->in1 == NULL || op->out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (op->batch == 0u) {
        return LITENPU_ERR_BOUNDS;
    }
    batch = op->batch;
    in_h  = op->in_h;
    in_w  = op->in_w;
    in_c  = op->in_c;
    out_h = op->out_h;
    out_w = op->out_w;
    out_c = op->out_c;
    if (in_h == 0u || in_w == 0u || in_c == 0u ||
        out_h == 0u || out_w == 0u || out_c == 0u) {
        return LITENPU_ERR_BOUNDS;
    }
    start_h = (uint32_t)op->pad_top;
    start_w = (uint32_t)op->pad_left;
    start_c = op->aux_param;
    step_h  = (uint32_t)op->stride_h;
    step_w  = (uint32_t)op->stride_w;
    step_c  = (uint32_t)op->dilation_h;
    if (step_h == 0u || step_w == 0u || step_c == 0u) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if (((uint64_t)start_h + ((uint64_t)(out_h - 1u) * (uint64_t)step_h)) >= (uint64_t)in_h ||
        ((uint64_t)start_w + ((uint64_t)(out_w - 1u) * (uint64_t)step_w)) >= (uint64_t)in_w ||
        ((uint64_t)start_c + ((uint64_t)(out_c - 1u) * (uint64_t)step_c)) >= (uint64_t)in_c) {
        return LITENPU_ERR_BOUNDS;
    }
    for (b = 0u; b < batch; ++b) {
        uint8_t *dst_row0 = NULL;
        const uint8_t *src_row0 = NULL;
        rc = lp_layout_matrix_crow_ptr(&lay->in1, (const uint8_t *)op->in1,
                                       b * (in_h * in_w), &src_row0);
        if (rc != LITENPU_OK) {
            return rc;
        }
        rc = lp_layout_matrix_row_ptr(&lay->out, (uint8_t *)op->out,
                                      b * (out_h * out_w), &dst_row0);
        if (rc != LITENPU_OK) {
            return rc;
        }
        rc = lp_layout_slice_copy_bytes(
            src_row0, lay->in1.row_pitch_bytes,
            dst_row0, lay->out.row_pitch_bytes,
            in_h, in_w, in_c, out_h, out_w, out_c,
            start_h, start_w, start_c, step_h, step_w, step_c);
        if (rc != LITENPU_OK) {
            return rc;
        }
    }
    return LITENPU_OK;
}

static uint32_t cf_reflect_coord(int32_t idx, uint32_t in_sz)
{
    int32_t n = (int32_t)in_sz;
    if (n <= 1) {
        return 0u;
    }
    while (idx < 0 || idx >= n) {
        if (idx < 0) {
            idx = -idx;
        }
        if (idx >= n) {
            idx = (2 * (n - 1)) - idx;
        }
    }
    return (uint32_t)idx;
}

int cf_exec_pad(
    const litenpu_cpu_op_desc_t *op,
    const litenpu_cpu_exec_layout_t *lay)
{
    uint32_t batch;
    uint32_t in_h;
    uint32_t in_w;
    uint32_t in_c;
    uint32_t out_h;
    uint32_t out_w;
    uint32_t out_c;
    uint32_t pad_t;
    uint32_t pad_l;
    uint32_t pad_c0;
    uint8_t  pad_b8;
    uint8_t  pad_mode;
    uint32_t b;
    int      rc;

    if (op->in1 == NULL || op->out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (op->batch == 0u) {
        return LITENPU_ERR_BOUNDS;
    }
    batch    = op->batch;
    in_h     = op->in_h;
    in_w     = op->in_w;
    in_c     = op->in_c;
    out_h    = op->out_h;
    out_w    = op->out_w;
    out_c    = op->out_c;
    pad_t    = (uint32_t)op->pad_top;
    pad_l    = (uint32_t)op->pad_left;
    pad_c0   = op->aux_param;
    pad_b8   = (uint8_t)op->in1_zp;
    pad_mode = op->pad_mode;
    if (in_h == 0u || in_w == 0u || in_c == 0u ||
        out_h == 0u || out_w == 0u || out_c == 0u ||
        pad_mode > (uint8_t)LITENPU_PAD_MODE_REFLECT ||
        ((uint64_t)pad_c0 + (uint64_t)in_c) > (uint64_t)out_c ||
        ((uint64_t)pad_t  + (uint64_t)in_h) > (uint64_t)out_h ||
        ((uint64_t)pad_l  + (uint64_t)in_w) > (uint64_t)out_w) {
        return LITENPU_ERR_BOUNDS;
    }

    for (b = 0u; b < batch; ++b) {
        if (pad_mode == (uint8_t)LITENPU_PAD_MODE_EDGE ||
            pad_mode == (uint8_t)LITENPU_PAD_MODE_REFLECT) {
            uint32_t oh_i;
            for (oh_i = 0u; oh_i < out_h; ++oh_i) {
                int32_t  rel_h = (int32_t)oh_i - (int32_t)pad_t;
                uint32_t ih    = (pad_mode == (uint8_t)LITENPU_PAD_MODE_EDGE)
                    ? (uint32_t)((rel_h < 0) ? 0 : ((rel_h >= (int32_t)in_h) ? ((int32_t)in_h - 1) : rel_h))
                    : cf_reflect_coord(rel_h, in_h);
                uint32_t ow_i;
                for (ow_i = 0u; ow_i < out_w; ++ow_i) {
                    int32_t  rel_w = (int32_t)ow_i - (int32_t)pad_l;
                    uint32_t iw    = (pad_mode == (uint8_t)LITENPU_PAD_MODE_EDGE)
                        ? (uint32_t)((rel_w < 0) ? 0 : ((rel_w >= (int32_t)in_w) ? ((int32_t)in_w - 1) : rel_w))
                        : cf_reflect_coord(rel_w, in_w);
                    uint32_t in_row = b * (in_h * in_w) + ih * in_w + iw;
                    uint32_t out_row = b * (out_h * out_w) + oh_i * out_w + ow_i;
                    const uint8_t *spix = NULL;
                    uint8_t       *dpix = NULL;
                    rc = lp_layout_matrix_crow_ptr(&lay->in1, (const uint8_t *)op->in1, in_row, &spix);
                    if (rc != LITENPU_OK) {
                        return rc;
                    }
                    rc = lp_layout_matrix_row_ptr(&lay->out, (uint8_t *)op->out, out_row, &dpix);
                    if (rc != LITENPU_OK) {
                        return rc;
                    }
                    if (pad_c0 > 0u) {
                        cf_memset(dpix, pad_b8, (size_t)pad_c0);
                    }
                    cf_memcpy(dpix + pad_c0, spix, (size_t)in_c);
                    if ((pad_c0 + in_c) < out_c) {
                        cf_memset(dpix + pad_c0 + in_c, pad_b8, (size_t)(out_c - (pad_c0 + in_c)));
                    }
                }
            }
        } else {
            uint64_t total_out_rows = (uint64_t)out_h * (uint64_t)out_w;
            uint64_t m;
            uint32_t ih;
            for (m = 0ULL; m < total_out_rows; ++m) {
                uint8_t *dpix = NULL;
                rc = lp_layout_matrix_row_ptr(&lay->out, (uint8_t *)op->out,
                                              b * (out_h * out_w) + (uint32_t)m, &dpix);
                if (rc != LITENPU_OK) {
                    return rc;
                }
                cf_memset(dpix, pad_b8, (size_t)out_c);
            }
            for (ih = 0u; ih < in_h; ++ih) {
                uint32_t oh_i = ih + pad_t;
                uint32_t iw;
                for (iw = 0u; iw < in_w; ++iw) {
                    uint32_t ow_i = iw + pad_l;
                    const uint8_t *spix = NULL;
                    uint8_t       *dpix = NULL;
                    rc = lp_layout_matrix_crow_ptr(&lay->in1, (const uint8_t *)op->in1,
                                                   b * (in_h * in_w) + ih * in_w + iw, &spix);
                    if (rc != LITENPU_OK) {
                        return rc;
                    }
                    rc = lp_layout_matrix_row_ptr(&lay->out, (uint8_t *)op->out,
                                                  b * (out_h * out_w) + oh_i * out_w + ow_i, &dpix);
                    if (rc != LITENPU_OK) {
                        return rc;
                    }
                    cf_memcpy(dpix + pad_c0, spix, (size_t)in_c);
                }
            }
        }
    }
    return LITENPU_OK;
}

int cf_exec_resize_nearest(
    const litenpu_cpu_op_desc_t *op,
    const litenpu_cpu_exec_layout_t *lay)
{
    uint32_t batch;
    uint32_t in_h;
    uint32_t in_w;
    uint32_t in_c;
    uint32_t out_h;
    uint32_t out_w;
    uint32_t out_c;
    uint32_t sh;
    uint32_t sw;
    uint32_t b;
    int      rc;

    if (op->in1 == NULL || op->out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (op->batch == 0u) {
        return LITENPU_ERR_BOUNDS;
    }
    batch = op->batch;
    in_h  = op->in_h;
    in_w  = op->in_w;
    in_c  = op->in_c;
    out_h = op->out_h;
    out_w = op->out_w;
    out_c = op->out_c;
    if (in_h == 0u || in_w == 0u || in_c == 0u || out_c == 0u ||
        in_c != out_c || out_h == 0u || out_w == 0u) {
        return LITENPU_ERR_BOUNDS;
    }
    sh = (uint32_t)op->stride_h;
    sw = (uint32_t)op->stride_w;
    if (sh == 0u || sw == 0u ||
        ((uint64_t)in_h * (uint64_t)sh) != (uint64_t)out_h ||
        ((uint64_t)in_w * (uint64_t)sw) != (uint64_t)out_w) {
        return LITENPU_ERR_BOUNDS;
    }

    for (b = 0u; b < batch; ++b) {
        uint32_t ih;
        for (ih = 0u; ih < in_h; ++ih) {
            uint32_t rh;
            for (rh = 0u; rh < sh; ++rh) {
                uint32_t oh_i = ih * sh + rh;
                uint32_t iw;
                for (iw = 0u; iw < in_w; ++iw) {
                    const uint8_t *spix = NULL;
                    uint32_t rw;
                    rc = lp_layout_matrix_crow_ptr(&lay->in1, (const uint8_t *)op->in1,
                                                   b * (in_h * in_w) + ih * in_w + iw, &spix);
                    if (rc != LITENPU_OK) {
                        return rc;
                    }
                    for (rw = 0u; rw < sw; ++rw) {
                        uint32_t ow_i = iw * sw + rw;
                        uint8_t *dpix = NULL;
                        rc = lp_layout_matrix_row_ptr(&lay->out, (uint8_t *)op->out,
                                                      b * (out_h * out_w) + oh_i * out_w + ow_i, &dpix);
                        if (rc != LITENPU_OK) {
                            return rc;
                        }
                        cf_memcpy(dpix, spix, (size_t)out_c);
                    }
                }
            }
        }
    }
    return LITENPU_OK;
}

static uint32_t cf_resize_coord_q16(uint32_t out_i, uint32_t in_sz, uint32_t out_sz, uint8_t coord_mode)
{
    uint64_t num;
    int64_t  q16;
    int64_t  max_q16;

    if (in_sz <= 1u || out_sz == 0u) {
        return 0u;
    }
    max_q16 = (int64_t)((uint64_t)(in_sz - 1u) << 16);
    if (coord_mode == (uint8_t)LITENPU_RESIZE_COORD_ALIGN_CORNERS) {
        if (out_sz <= 1u) {
            return 0u;
        }
        num = (uint64_t)out_i * (uint64_t)(in_sz - 1u) * 65536ULL;
        q16 = (int64_t)cf_udiv64(num, (uint64_t)(out_sz - 1u), NULL);
    } else if (coord_mode == (uint8_t)LITENPU_RESIZE_COORD_ASYMMETRIC) {
        num = (uint64_t)out_i * (uint64_t)in_sz * 65536ULL;
        q16 = (int64_t)cf_udiv64(num, (uint64_t)out_sz, NULL);
    } else {
        num = ((uint64_t)out_i * 2ULL + 1ULL) * (uint64_t)in_sz * 32768ULL;
        q16 = (int64_t)cf_udiv64(num, (uint64_t)out_sz, NULL) - 32768LL;
    }
    if (q16 < 0) {
        return 0u;
    }
    if (q16 > max_q16) {
        return (uint32_t)max_q16;
    }
    return (uint32_t)q16;
}

int cf_exec_conv_transpose2d(
    const litenpu_cpu_op_desc_t *op,
    const litenpu_cpu_exec_layout_t *lay)
{
    uint32_t batch;
    uint32_t in_h;
    uint32_t in_w;
    uint32_t in_c;
    uint32_t out_h;
    uint32_t out_w;
    uint32_t out_c;
    uint32_t sh;
    uint32_t sw;
    uint32_t b;
    int      rc;

    if (op->in1 == NULL || op->out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (op->batch == 0u) {
        return LITENPU_ERR_BOUNDS;
    }

    batch = op->batch;
    in_h  = op->in_h;
    in_w  = op->in_w;
    in_c  = op->in_c;
    out_h = op->out_h;
    out_w = op->out_w;
    out_c = op->out_c;
    if (in_h == 0u || in_w == 0u || in_c == 0u || out_h == 0u || out_w == 0u || out_c == 0u) {
        return LITENPU_ERR_BOUNDS;
    }

    sh = (uint32_t)op->stride_h;
    sw = (uint32_t)op->stride_w;
    if (sh == 0u || sw == 0u) {
        return LITENPU_ERR_BOUNDS;
    }

    if (op->deconv_interleave) {
        uint32_t crop_t = (uint32_t)op->pad_top;
        uint32_t crop_l = (uint32_t)op->pad_left;
        uint8_t  zp_b   = (uint8_t)op->out_zp;
        uint8_t  tail_b = cf_out_tail_byte(op);
        if (in_c != (sh * sw * out_c)) {
            return LITENPU_ERR_BOUNDS;
        }
        for (b = 0u; b < batch; ++b) {
            uint32_t m_out = out_h * out_w;
            uint32_t m_i;
            uint32_t ih;
            for (m_i = 0u; m_i < m_out; ++m_i) {
                uint8_t *drow = NULL;
                rc = lp_layout_matrix_row_ptr(&lay->out, (uint8_t *)op->out,
                                              b * m_out + m_i, &drow);
                if (rc != LITENPU_OK) {
                    return rc;
                }
                cf_memset(drow, zp_b, (size_t)out_c);
                rc = lp_layout_matrix_finish_row(&lay->out, (uint8_t *)op->out,
                                                 b * m_out + m_i, tail_b);
                if (rc != LITENPU_OK) {
                    return rc;
                }
            }
            for (ih = 0u; ih < in_h; ++ih) {
                uint32_t iw;
                for (iw = 0u; iw < in_w; ++iw) {
                    const uint8_t *spix = NULL;
                    uint32_t rh;
                    rc = lp_layout_matrix_crow_ptr(&lay->in1, (const uint8_t *)op->in1,
                                                   b * (in_h * in_w) + ih * in_w + iw, &spix);
                    if (rc != LITENPU_OK) {
                        return rc;
                    }
                    for (rh = 0u; rh < sh; ++rh) {
                        uint32_t gh = ih * sh + rh;
                        uint32_t rw;
                        if (gh < crop_t || (gh - crop_t) >= out_h) {
                            continue;
                        }
                        for (rw = 0u; rw < sw; ++rw) {
                            uint32_t gw = iw * sw + rw;
                            if (gw >= crop_l && (gw - crop_l) < out_w) {
                                uint32_t oh_i = gh - crop_t;
                                uint32_t ow_i = gw - crop_l;
                                const uint8_t *sub_s = spix + ((size_t)(rh * sw + rw) * out_c);
                                uint8_t       *dpix  = NULL;
                                rc = lp_layout_matrix_row_ptr(&lay->out, (uint8_t *)op->out,
                                                              b * (out_h * out_w) + oh_i * out_w + ow_i, &dpix);
                                if (rc != LITENPU_OK) {
                                    return rc;
                                }
                                cf_memcpy(dpix, sub_s, (size_t)out_c);
                            }
                        }
                    }
                }
            }
        }
        return LITENPU_OK;
    }

    if (op->weights == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (!cf_is_valid_act_dtype(op->in1_dtype) || !cf_is_valid_act_dtype(op->out_dtype) ||
        !cf_is_valid_w_dtype(op->w_dtype)) {
        return LITENPU_ERR_UNSUPPORTED_DTYPE;
    }

    {
        uint32_t groups   = (op->groups > 0u) ? op->groups : 1u;
        uint32_t kh       = (uint32_t)op->kh;
        uint32_t kw       = (uint32_t)op->kw;
        uint32_t dh       = (uint32_t)op->dilation_h;
        uint32_t dw       = (uint32_t)op->dilation_w;
        int32_t  pad_t    = (int32_t)op->pad_top;
        int32_t  pad_l    = (int32_t)op->pad_left;
        uint32_t c_in_g;
        uint32_t c_out_g;
        uint32_t k_per_oc;
        bool     in_is_u8 = (op->in1_dtype == LITENPU_DTYPE_UINT8);
        bool     w_is_u8  = (op->w_dtype == LITENPU_DTYPE_UINT8);
        bool     w_is_4b  = cf_is_w4_dtype(op->w_dtype);
        bool     w_is_u4  = (op->w_dtype == LITENPU_DTYPE_UINT4);
        bool     grp_q    = (op->group_size > 0u);
        int32_t  zx_s8    = (int32_t)(int8_t)(in_is_u8 ? ((uint8_t)op->in1_zp ^ 0x80u) : (uint8_t)op->in1_zp);
        bool     out_is_u8;
        int8_t   zp_s8;
        int16_t  cmin_s;
        int16_t  cmax_s;
        lp_layout_wrow_t wgeom;
        uint8_t  tail_b = cf_out_tail_byte(op);

        if (kh == 0u || kw == 0u || dh == 0u || dw == 0u) {
            return LITENPU_ERR_BOUNDS;
        }
        if (lp_layout_group_channels(in_c, out_c, groups,
                                     &c_in_g, &c_out_g) != LITENPU_OK) {
            return LITENPU_ERR_BOUNDS;
        }
        if (lp_layout_conv_weight_k_total(kh, kw, c_in_g,
                                          &k_per_oc) != LITENPU_OK) {
            return LITENPU_ERR_BOUNDS;
        }
        if (grp_q && !w_is_4b) {
            return LITENPU_ERR_INVALID_ARG;
        }
        rc = lp_layout_wrow_init(k_per_oc, w_is_4b ? 1 : 0,
                                 grp_q ? 1 : 0, op->group_size, &wgeom);
        if (rc != LITENPU_OK) {
            return rc;
        }
        cf_setup_out_quant(op, &out_is_u8, &zp_s8, &cmin_s, &cmax_s);

        for (b = 0u; b < batch; ++b) {
            uint32_t oh_i;
            for (oh_i = 0u; oh_i < out_h; ++oh_i) {
                uint32_t ow_i;
                for (ow_i = 0u; ow_i < out_w; ++ow_i) {
                    uint8_t *dpix = NULL;
                    uint32_t g;
                    rc = lp_layout_matrix_row_ptr(&lay->out, (uint8_t *)op->out,
                                                  b * (out_h * out_w) + oh_i * out_w + ow_i, &dpix);
                    if (rc != LITENPU_OK) {
                        return rc;
                    }

                    for (g = 0u; g < groups; ++g) {
                        uint32_t oc_g;
                        for (oc_g = 0u; oc_g < c_out_g; ++oc_g) {
                            uint32_t                   oc     = 0u;
                            litenpu_channel_epilogue_t epi;
                            int32_t                    wzp_ch;
                            const uint8_t             *w_buf = (const uint8_t *)op->weights;
                            int32_t                    w_sum  = 0;
                            int32_t                    acc    = 0;
                            uint32_t                   k_i;

                            rc = lp_layout_group_channel_index(g, c_out_g, oc_g,
                                                               &oc);
                            if (rc != LITENPU_OK) {
                                return rc;
                            }
                            epi = cf_get_epi(op, oc);
                            wzp_ch = (op->asym_w_zp && !grp_q) ? (int32_t)epi.w_zp : 0;

                            for (k_i = 0u; k_i < k_per_oc; ++k_i) {
                                uint64_t w_boff = 0ULL;
                                uint64_t w_goff = 0ULL;
                                int      w_high = 0;
                                int32_t  w_eff;
                                rc = lp_layout_wrow_locate(&wgeom, oc, k_i,
                                                           &w_boff, &w_high,
                                                           &w_goff);
                                if (rc != LITENPU_OK) {
                                    return rc;
                                }
                                if (w_is_4b) {
                                    uint8_t pb  = w_buf[(size_t)w_boff];
                                    uint8_t nib = (w_high != 0)
                                        ? (uint8_t)(pb >> 4)
                                        : (uint8_t)(pb & 0x0Fu);
                                    int32_t ws4 = cf_decode_nibble_s4(nib, w_is_u4);
                                    if (grp_q) {
                                        uint32_t gm     = 0u;
                                        int32_t  gz     = 0;
                                        cf_decode_group_param_u16(
                                            w_buf + (size_t)w_goff, &gm, &gz);
                                        w_eff = (ws4 - gz) * (int32_t)gm;
                                    } else {
                                        w_eff = ws4 - wzp_ch;
                                    }
                                } else {
                                    uint8_t raw_w = w_buf[(size_t)w_boff];
                                    int32_t ws8   = (int32_t)(int8_t)(w_is_u8 ? (uint8_t)(raw_w ^ 0x80u) : raw_w);
                                    w_eff = ws8 - wzp_ch;
                                }
                                w_sum += w_eff;
                            }
                            acc = (int32_t)((uint32_t)zx_s8 * (uint32_t)w_sum);

                            {
                                uint32_t kh_i;
                                for (kh_i = 0u; kh_i < kh; ++kh_i) {
                                    int32_t th = (int32_t)oh_i + pad_t - (int32_t)(kh_i * dh);
                                    uint32_t ih;
                                    uint32_t kw_i;
                                    if (th < 0 || ((uint32_t)th % sh) != 0u) {
                                        continue;
                                    }
                                    ih = (uint32_t)th / sh;
                                    if (ih >= in_h) {
                                        continue;
                                    }
                                    for (kw_i = 0u; kw_i < kw; ++kw_i) {
                                        int32_t tw = (int32_t)ow_i + pad_l - (int32_t)(kw_i * dw);
                                        uint32_t iw;
                                        const uint8_t *spix = NULL;
                                        uint32_t k_tap;
                                        uint32_t ic;
                                        if (tw < 0 || ((uint32_t)tw % sw) != 0u) {
                                            continue;
                                        }
                                        iw = (uint32_t)tw / sw;
                                        if (iw >= in_w) {
                                            continue;
                                        }
                                        uint32_t c_in_off = 0u;
                                        rc = lp_layout_matrix_crow_ptr(&lay->in1, (const uint8_t *)op->in1,
                                                                       b * (in_h * in_w) + ih * in_w + iw, &spix);
                                        if (rc != LITENPU_OK) {
                                            return rc;
                                        }
                                        rc = lp_layout_group_channel_index(g, c_in_g, 0u,
                                                                           &c_in_off);
                                        if (rc != LITENPU_OK) {
                                            return rc;
                                        }
                                        spix = spix + c_in_off;
                                        rc = lp_layout_conv_tap_k_index(kh_i, kw, kw_i,
                                                                        c_in_g, &k_tap);
                                        if (rc != LITENPU_OK) {
                                            return rc;
                                        }
                                        for (ic = 0u; ic < c_in_g; ++ic) {
                                            uint32_t k_idx = k_tap + ic;
                                            uint8_t  rx    = spix[ic];
                                            int32_t  xs    = (int32_t)(int8_t)(in_is_u8 ? (uint8_t)(rx ^ 0x80u) : rx);
                                            int32_t  x_zc  = xs - zx_s8;
                                            int32_t  w_eff;
                                            uint64_t w_boff = 0ULL;
                                            uint64_t w_goff = 0ULL;
                                            int      w_high = 0;
                                            rc = lp_layout_wrow_locate(&wgeom, oc, k_idx,
                                                                       &w_boff, &w_high,
                                                                       &w_goff);
                                            if (rc != LITENPU_OK) {
                                                return rc;
                                            }
                                            if (w_is_4b) {
                                                uint8_t pb  = w_buf[(size_t)w_boff];
                                                uint8_t nib = (w_high != 0)
                                                    ? (uint8_t)(pb >> 4)
                                                    : (uint8_t)(pb & 0x0Fu);
                                                int32_t ws4 = cf_decode_nibble_s4(nib, w_is_u4);
                                                if (grp_q) {
                                                    uint32_t gm    = 0u;
                                                    int32_t  gz    = 0;
                                                    cf_decode_group_param_u16(
                                                        w_buf + (size_t)w_goff,
                                                        &gm, &gz);
                                                    w_eff = (ws4 - gz) * (int32_t)gm;
                                                } else {
                                                    w_eff = ws4 - wzp_ch;
                                                }
                                            } else {
                                                uint8_t raw_w = w_buf[(size_t)w_boff];
                                                int32_t ws8   = (int32_t)(int8_t)(w_is_u8 ? (uint8_t)(raw_w ^ 0x80u) : raw_w);
                                                w_eff = ws8 - wzp_ch;
                                            }
                                            acc = (int32_t)((uint32_t)acc + (uint32_t)(x_zc * w_eff));
                                        }
                                    }
                                }
                            }

                            {
                                int8_t  q_s8  = cf_requantize_scalar(acc, epi.effective_bias, epi.mult, epi.rshift, zp_s8, cmin_s, cmax_s);
                                uint8_t pre_b = out_is_u8 ? (uint8_t)((uint8_t)q_s8 ^ 0x80u) : (uint8_t)q_s8;
                                dpix[oc] = (op->lut256 != NULL) ? op->lut256[pre_b] : pre_b;
                            }
                        }
                    }
                    rc = lp_layout_matrix_finish_row(&lay->out, (uint8_t *)op->out,
                                                     b * (out_h * out_w) + oh_i * out_w + ow_i,
                                                     tail_b);
                    if (rc != LITENPU_OK) {
                        return rc;
                    }
                }
            }
        }
    }
    return LITENPU_OK;
}

int cf_exec_flatten_reshape(
    const litenpu_cpu_op_desc_t *op,
    const litenpu_cpu_exec_layout_t *lay)
{
    uint32_t batch;
    uint32_t in_rows;
    uint32_t in_cols;
    uint32_t out_rows;
    uint32_t out_cols;
    uint32_t elem = 1u;
    const uint8_t *src;
    uint8_t       *dst;
    int            rc;

    if (op->in1 == NULL || op->out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (op->in1 == op->out) {
        return LITENPU_OK;
    }
    if (op->batch == 0u || op->in_h == 0u || op->in_w == 0u ||
        op->out_h == 0u || op->out_w == 0u ||
        op->in_c == 0u || op->out_c == 0u) {
        return LITENPU_ERR_BOUNDS;
    }
    batch = op->batch;
    if ((uint64_t)batch * (uint64_t)op->in_h * (uint64_t)op->in_w > 0xFFFFFFFFULL ||
        (uint64_t)batch * (uint64_t)op->out_h * (uint64_t)op->out_w > 0xFFFFFFFFULL) {
        return LITENPU_ERR_BOUNDS;
    }
    in_rows  = batch * op->in_h * op->in_w;
    in_cols  = op->in_c;
    out_rows = batch * op->out_h * op->out_w;
    out_cols = op->out_c;
    if (op->in1_dtype == LITENPU_DTYPE_INT32) {
        if (op->out_dtype != LITENPU_DTYPE_INT32) {
            return LITENPU_ERR_UNSUPPORTED_DTYPE;
        }
        elem = 4u;
    } else if (op->in1_dtype == LITENPU_DTYPE_INT8 ||
               op->in1_dtype == LITENPU_DTYPE_UINT8) {
        if (op->out_dtype != LITENPU_DTYPE_INT8 &&
            op->out_dtype != LITENPU_DTYPE_UINT8) {
            return LITENPU_ERR_UNSUPPORTED_DTYPE;
        }
        elem = 1u;
    } else {
        return LITENPU_ERR_UNSUPPORTED_DTYPE;
    }
    src = (const uint8_t *)op->in1;
    dst = (uint8_t *)op->out;
    rc = lp_layout_reshape_copy_2d(
        src, lay->in1.row_pitch_bytes,
        dst, lay->out.row_pitch_bytes,
        in_rows, in_cols, out_rows, out_cols, elem);
    return rc;
}

int cf_exec_argmax(
    const litenpu_cpu_op_desc_t *op,
    const litenpu_cpu_exec_layout_t *lay)
{
    uint32_t batch;
    uint32_t ih;
    uint32_t iw;
    uint32_t m_rows;
    uint32_t ch;
    bool     in_is_u8;
    bool     out_i32;
    uint32_t m;
    int      rc;

    if (op->in1 == NULL || op->out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (!cf_is_valid_act_dtype(op->in1_dtype)) {
        return LITENPU_ERR_UNSUPPORTED_DTYPE;
    }
    if (op->batch == 0u || op->in_h == 0u || op->in_w == 0u) {
        return LITENPU_ERR_BOUNDS;
    }

    batch  = op->batch;
    ih     = op->in_h;
    iw     = op->in_w;
    m_rows = batch * ih * iw;
    ch     = op->in_c;
    if (ch == 0u) {
        return LITENPU_ERR_BOUNDS;
    }

    in_is_u8 = (op->in1_dtype == LITENPU_DTYPE_UINT8);
    out_i32  = (op->out_dtype == LITENPU_DTYPE_INT32) || op->argmax_out_i32;

    for (m = 0u; m < m_rows; ++m) {
        int32_t  best_val;
        uint32_t best_idx = 0u;
        uint32_t c;
        uint8_t  raw0 = 0u;
        rc = lp_layout_matrix_read_byte(&lay->in1, (const uint8_t *)op->in1, m, 0u, &raw0);
        if (rc != LITENPU_OK) {
            return rc;
        }
        best_val = cf_decode_elem(raw0, in_is_u8);
        for (c = 1u; c < ch; ++c) {
            uint8_t raw = 0u;
            int32_t v;
            rc = lp_layout_matrix_read_byte(&lay->in1, (const uint8_t *)op->in1, m, c, &raw);
            if (rc != LITENPU_OK) {
                return rc;
            }
            v = cf_decode_elem(raw, in_is_u8);
            if (v > best_val) {
                best_val = v;
                best_idx = c;
            }
        }
        if (out_i32) {
            rc = lp_layout_matrix_write_elem(&lay->out, (uint8_t *)op->out, m, 0u, best_idx);
        } else {
            uint8_t ov = (uint8_t)(int8_t)((best_idx > 127u) ? 127u : best_idx);
            rc = lp_layout_matrix_write_group_byte(&lay->out, (uint8_t *)op->out, m, 0u, 0u, ov);
        }
        if (rc != LITENPU_OK) {
            return rc;
        }
    }
    return LITENPU_OK;
}

int cf_exec_resize_bilinear(
    const litenpu_cpu_op_desc_t *op,
    const litenpu_cpu_exec_layout_t *lay)
{
    uint32_t batch;
    uint32_t in_h;
    uint32_t in_w;
    uint32_t ch;
    uint32_t out_h;
    uint32_t out_w;
    bool     is_bilinear;
    uint8_t  coord_mode;
    bool     in_is_u8;
    bool     out_is_u8;
    int32_t  out_zp_v;
    bool     do_req;
    litenpu_channel_epilogue_t epi;
    uint32_t b;
    int      rc;

    if (op->in1 == NULL || op->out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (!cf_is_valid_act_dtype(op->in1_dtype) || !cf_is_valid_act_dtype(op->out_dtype)) {
        return LITENPU_ERR_UNSUPPORTED_DTYPE;
    }
    if (op->batch == 0u) {
        return LITENPU_ERR_BOUNDS;
    }

    batch = op->batch;
    in_h  = op->in_h;
    in_w  = op->in_w;
    ch    = op->in_c;
    out_h = op->out_h;
    out_w = op->out_w;
    if (in_h == 0u || in_w == 0u || ch == 0u || op->out_c == 0u || op->out_c != ch ||
        out_h == 0u || out_w == 0u) {
        return LITENPU_ERR_BOUNDS;
    }

    is_bilinear = ((op->resize_mode & (uint8_t)LITENPU_RESIZE_MODE_BILINEAR) != 0u);
    coord_mode  = (uint8_t)(op->resize_mode & (uint8_t)~LITENPU_RESIZE_MODE_BILINEAR);
    in_is_u8    = (op->in1_dtype == LITENPU_DTYPE_UINT8);
    out_is_u8   = (op->out_dtype == LITENPU_DTYPE_UINT8);
    out_zp_v    = out_is_u8 ? (int32_t)(uint8_t)op->out_zp : op->out_zp;
    do_req      = op->resize_requant && (op->epilogue != NULL);
    epi.effective_bias = -(in_is_u8 ? (int32_t)(uint8_t)op->in1_zp : op->in1_zp);
    epi.mult           = 1;
    epi.rshift         = 0u;
    epi.w_zp           = 0;
    epi.reserved[0]    = 0u;
    epi.reserved[1]    = 0u;
    if (do_req) {
        epi = cf_load_epilogue(op->epilogue);
    }

    for (b = 0u; b < batch; ++b) {
        uint32_t oh_i;
        for (oh_i = 0u; oh_i < out_h; ++oh_i) {
            uint32_t y_q16 = cf_resize_coord_q16(oh_i, in_h, out_h, coord_mode);
            uint32_t ow_i;
            for (ow_i = 0u; ow_i < out_w; ++ow_i) {
                uint32_t x_q16 = cf_resize_coord_q16(ow_i, in_w, out_w, coord_mode);
                uint32_t out_row = b * (out_h * out_w) + oh_i * out_w + ow_i;
                if (is_bilinear) {
                    uint32_t y0   = y_q16 >> 16;
                    uint32_t y1   = ((y0 + 1u) < in_h) ? (y0 + 1u) : (in_h - 1u);
                    int64_t  wy   = (int64_t)(y_q16 & 0xFFFFu);
                    int64_t  w0_y = 65536LL - wy;
                    uint32_t x0   = x_q16 >> 16;
                    uint32_t x1   = ((x0 + 1u) < in_w) ? (x0 + 1u) : (in_w - 1u);
                    int64_t  wx   = (int64_t)(x_q16 & 0xFFFFu);
                    int64_t  w0_x = 65536LL - wx;
                    uint32_t r00 = b * (in_h * in_w) + y0 * in_w + x0;
                    uint32_t r01 = b * (in_h * in_w) + y0 * in_w + x1;
                    uint32_t r10 = b * (in_h * in_w) + y1 * in_w + x0;
                    uint32_t r11 = b * (in_h * in_w) + y1 * in_w + x1;
                    uint32_t c;
                    for (c = 0u; c < ch; ++c) {
                        uint8_t b00 = 0u, b01 = 0u, b10 = 0u, b11 = 0u;
                        int64_t v00, v01, v10, v11, row0, row1, outv;
                        uint8_t outb;
                        rc = lp_layout_matrix_read_byte(&lay->in1, (const uint8_t *)op->in1, r00, c, &b00);
                        if (rc != LITENPU_OK) { return rc; }
                        rc = lp_layout_matrix_read_byte(&lay->in1, (const uint8_t *)op->in1, r01, c, &b01);
                        if (rc != LITENPU_OK) { return rc; }
                        rc = lp_layout_matrix_read_byte(&lay->in1, (const uint8_t *)op->in1, r10, c, &b10);
                        if (rc != LITENPU_OK) { return rc; }
                        rc = lp_layout_matrix_read_byte(&lay->in1, (const uint8_t *)op->in1, r11, c, &b11);
                        if (rc != LITENPU_OK) { return rc; }
                        v00  = (int64_t)cf_decode_elem(b00, in_is_u8);
                        v01  = (int64_t)cf_decode_elem(b01, in_is_u8);
                        v10  = (int64_t)cf_decode_elem(b10, in_is_u8);
                        v11  = (int64_t)cf_decode_elem(b11, in_is_u8);
                        row0 = (((v00 * w0_x) + (v01 * wx)) + 32768LL) >> 16;
                        row1 = (((v10 * w0_x) + (v11 * wx)) + 32768LL) >> 16;
                        outv = (((row0 * w0_y) + (row1 * wy)) + 32768LL) >> 16;
                        if (do_req) {
                            outb = cf_requantize_to_byte(
                                (int32_t)outv, epi.effective_bias, epi.mult, epi.rshift,
                                out_zp_v, op->clamp_min, op->clamp_max);
                        } else {
                            if (outv < (int64_t)op->clamp_min) {
                                outv = (int64_t)op->clamp_min;
                            }
                            if (outv > (int64_t)op->clamp_max) {
                                outv = (int64_t)op->clamp_max;
                            }
                            outb = (uint8_t)(int32_t)outv;
                        }
                        rc = lp_layout_matrix_write_group_byte(&lay->out, (uint8_t *)op->out,
                                                              out_row, 0u, c, outb);
                        if (rc != LITENPU_OK) { return rc; }
                    }
                } else {
                    uint32_t yi = (coord_mode == (uint8_t)LITENPU_RESIZE_COORD_ASYMMETRIC)
                        ? (y_q16 >> 16)
                        : ((y_q16 + 32768u) >> 16);
                    uint32_t xi = (coord_mode == (uint8_t)LITENPU_RESIZE_COORD_ASYMMETRIC)
                        ? (x_q16 >> 16)
                        : ((x_q16 + 32768u) >> 16);
                    uint32_t in_row;
                    uint32_t c;
                    if (yi >= in_h) { yi = in_h - 1u; }
                    if (xi >= in_w) { xi = in_w - 1u; }
                    in_row = b * (in_h * in_w) + yi * in_w + xi;
                    for (c = 0u; c < ch; ++c) {
                        uint8_t raw = 0u;
                        int32_t v;
                        uint8_t outb;
                        rc = lp_layout_matrix_read_byte(&lay->in1, (const uint8_t *)op->in1, in_row, c, &raw);
                        if (rc != LITENPU_OK) { return rc; }
                        v = cf_decode_elem(raw, in_is_u8);
                        if (do_req) {
                            outb = cf_requantize_to_byte(
                                v, epi.effective_bias, epi.mult, epi.rshift,
                                out_zp_v, op->clamp_min, op->clamp_max);
                        } else {
                            if (v < op->clamp_min) { v = op->clamp_min; }
                            if (v > op->clamp_max) { v = op->clamp_max; }
                            outb = (uint8_t)v;
                        }
                        rc = lp_layout_matrix_write_group_byte(&lay->out, (uint8_t *)op->out,
                                                              out_row, 0u, c, outb);
                        if (rc != LITENPU_OK) { return rc; }
                    }
                }
            }
        }
    }
    return LITENPU_OK;
}

int cf_exec_depth_to_space(
    const litenpu_cpu_op_desc_t *op,
    const litenpu_cpu_exec_layout_t *lay)
{
    uint32_t batch;
    uint32_t in_h;
    uint32_t in_w;
    uint32_t in_c;
    uint32_t out_h;
    uint32_t out_w;
    uint32_t out_c;
    uint32_t bs;
    bool     is_crd;
    bool     is_s2d;
    uint32_t b;
    int      rc;

    if (op->in1 == NULL || op->out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (op->batch == 0u) {
        return LITENPU_ERR_BOUNDS;
    }

    batch  = op->batch;
    in_h   = op->in_h;
    in_w   = op->in_w;
    in_c   = op->in_c;
    out_h  = op->out_h;
    out_w  = op->out_w;
    out_c  = op->out_c;
    bs     = (uint32_t)op->blocksize;
    is_crd = ((op->d2s_flags & (uint8_t)LITENPU_D2S_FLAG_CRD) != 0u);
    is_s2d = ((op->d2s_flags & (uint8_t)LITENPU_D2S_FLAG_S2D) != 0u);
    if (in_h == 0u || in_w == 0u || in_c == 0u || out_h == 0u || out_w == 0u ||
        out_c == 0u || bs == 0u) {
        return LITENPU_ERR_BOUNDS;
    }

    if (is_s2d) {
        if ((in_h % bs) != 0u || (in_w % bs) != 0u ||
            out_h != (in_h / bs) || out_w != (in_w / bs) || out_c != (in_c * bs * bs)) {
            return LITENPU_ERR_BOUNDS;
        }
        for (b = 0u; b < batch; ++b) {
            uint32_t oh_i;
            for (oh_i = 0u; oh_i < out_h; ++oh_i) {
                uint32_t ow_i;
                for (ow_i = 0u; ow_i < out_w; ++ow_i) {
                    uint8_t *dpix = NULL;
                    uint32_t rh;
                    rc = lp_layout_matrix_row_ptr(&lay->out, (uint8_t *)op->out,
                                                  b * (out_h * out_w) + oh_i * out_w + ow_i, &dpix);
                    if (rc != LITENPU_OK) { return rc; }
                    for (rh = 0u; rh < bs; ++rh) {
                        uint32_t ih = oh_i * bs + rh;
                        uint32_t rw;
                        for (rw = 0u; rw < bs; ++rw) {
                            uint32_t iw = ow_i * bs + rw;
                            const uint8_t *spix = NULL;
                            rc = lp_layout_matrix_crow_ptr(&lay->in1, (const uint8_t *)op->in1,
                                                           b * (in_h * in_w) + ih * in_w + iw, &spix);
                            if (rc != LITENPU_OK) { return rc; }
                            cf_memcpy(dpix + ((size_t)(rh * bs + rw) * in_c), spix, (size_t)in_c);
                        }
                    }
                }
            }
        }
        return LITENPU_OK;
    }

    if ((in_c % (bs * bs)) != 0u ||
        out_h != (in_h * bs) || out_w != (in_w * bs) || out_c != (in_c / (bs * bs))) {
        return LITENPU_ERR_BOUNDS;
    }
    for (b = 0u; b < batch; ++b) {
        uint32_t ih;
        for (ih = 0u; ih < in_h; ++ih) {
            uint32_t iw;
            for (iw = 0u; iw < in_w; ++iw) {
                const uint8_t *spix = NULL;
                uint32_t rh;
                rc = lp_layout_matrix_crow_ptr(&lay->in1, (const uint8_t *)op->in1,
                                               b * (in_h * in_w) + ih * in_w + iw, &spix);
                if (rc != LITENPU_OK) { return rc; }
                for (rh = 0u; rh < bs; ++rh) {
                    uint32_t oh_i = ih * bs + rh;
                    uint32_t rw;
                    for (rw = 0u; rw < bs; ++rw) {
                        uint32_t ow_i = iw * bs + rw;
                        uint32_t out_row = b * (out_h * out_w) + oh_i * out_w + ow_i;
                        uint8_t *dpix = NULL;
                        uint32_t c;
                        rc = lp_layout_matrix_row_ptr(&lay->out, (uint8_t *)op->out, out_row, &dpix);
                        if (rc != LITENPU_OK) { return rc; }
                        for (c = 0u; c < out_c; ++c) {
                            uint32_t sc = is_crd
                                ? (((c * bs + rh) * bs) + rw)
                                : ((((rh * bs + rw) * out_c) + c));
                            dpix[c] = spix[sc];
                        }
                    }
                }
            }
        }
    }
    return LITENPU_OK;
}

int cf_exec_groupnorm(
    const litenpu_cpu_op_desc_t *op,
    const litenpu_cpu_exec_layout_t *lay)
{
    uint32_t       batch;
    uint32_t       in_h;
    uint32_t       in_w;
    uint32_t       in_c;
    uint32_t       hw;
    uint32_t       g_cnt;
    uint32_t       c_per_g;
    uint64_t       n_elems;
    bool           in_is_u8;
    bool           out_is_u8;
    int32_t        in_zp_v;
    int32_t        out_zp_v;
    const uint8_t *p_gn;
    uint32_t       raw_eps;
    uint32_t       eff_eps;
    const uint8_t *gb_base;
    uint32_t       b;
    int            rc;

    p_gn = (const uint8_t *)((op->groupnorm_params != NULL) ? op->groupnorm_params : op->weights);
    if (op->in1 == NULL || op->out == NULL || p_gn == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (!cf_is_valid_act_dtype(op->in1_dtype) || !cf_is_valid_act_dtype(op->out_dtype)) {
        return LITENPU_ERR_UNSUPPORTED_DTYPE;
    }
    if (op->batch == 0u) {
        return LITENPU_ERR_BOUNDS;
    }

    batch = op->batch;
    in_h  = op->in_h;
    in_w  = op->in_w;
    in_c  = op->in_c;
    g_cnt = op->num_groups;
    if (in_h == 0u || in_w == 0u || in_c == 0u ||
        (op->out_c != 0u && op->out_c != in_c) ||
        g_cnt == 0u || (in_c % g_cnt) != 0u) {
        return LITENPU_ERR_BOUNDS;
    }

    hw      = in_h * in_w;
    c_per_g = in_c / g_cnt;
    n_elems = (uint64_t)hw * (uint64_t)c_per_g;
    if (n_elems == 0u) {
        return LITENPU_ERR_BOUNDS;
    }

    in_is_u8  = (op->in1_dtype == LITENPU_DTYPE_UINT8);
    out_is_u8 = (op->out_dtype == LITENPU_DTYPE_UINT8);
    in_zp_v   = in_is_u8  ? (int32_t)(uint8_t)op->in1_zp : op->in1_zp;
    out_zp_v  = out_is_u8 ? (int32_t)(uint8_t)op->out_zp : op->out_zp;
    raw_eps   = cf_load_le32(p_gn + 0u);
    eff_eps   = (raw_eps == 0u) ? 1u : raw_eps;
    gb_base   = p_gn + 16u;

    for (b = 0u; b < batch; ++b) {
        uint32_t g;
        for (g = 0u; g < g_cnt; ++g) {
            uint32_t c0      = g * c_per_g;
            uint32_t c1      = c0 + c_per_g;
            int64_t  sum_d   = 0;
            int64_t  num_m;
            uint64_t abs_m;
            uint64_t q_m;
            int64_t  mean_q8;
            uint64_t sum_sq  = 0u;
            uint64_t var_q16;
            uint64_t std_q16;
            uint64_t inv_std_q20;
            uint32_t p;

            for (p = 0u; p < hw; ++p) {
                const uint8_t *srow = NULL;
                uint32_t c;
                rc = lp_layout_matrix_crow_ptr(&lay->in1, (const uint8_t *)op->in1,
                                               b * hw + p, &srow);
                if (rc != LITENPU_OK) { return rc; }
                for (c = c0; c < c1; ++c) {
                    sum_d += (int64_t)(cf_decode_elem(srow[c], in_is_u8) - in_zp_v);
                }
            }
            num_m   = sum_d * 256LL;
            abs_m   = (num_m >= 0) ? (uint64_t)num_m : (uint64_t)(-num_m);
            q_m     = cf_udiv64(abs_m + (n_elems >> 1), n_elems, NULL);
            mean_q8 = (num_m >= 0) ? (int64_t)q_m : -(int64_t)q_m;

            for (p = 0u; p < hw; ++p) {
                const uint8_t *srow = NULL;
                uint32_t c;
                rc = lp_layout_matrix_crow_ptr(&lay->in1, (const uint8_t *)op->in1,
                                               b * hw + p, &srow);
                if (rc != LITENPU_OK) { return rc; }
                for (c = c0; c < c1; ++c) {
                    int64_t  d_c      = (int64_t)(cf_decode_elem(srow[c], in_is_u8) - in_zp_v);
                    int64_t  diff_q8  = (d_c * 256LL) - mean_q8;
                    uint64_t abs_diff = (diff_q8 < 0) ? (uint64_t)(-diff_q8) : (uint64_t)diff_q8;
                    sum_sq += abs_diff * abs_diff;
                }
            }

            var_q16 = cf_udiv64(sum_sq + (n_elems >> 1), n_elems, NULL) + (uint64_t)eff_eps;
            std_q16 = cf_isqrt_u64(var_q16 << 16);
            if (std_q16 == 0u) {
                std_q16 = 1u;
            }
            inv_std_q20 = cf_udiv64((1ULL << 36) + (std_q16 >> 1), std_q16, NULL);

            for (p = 0u; p < hw; ++p) {
                const uint8_t *srow = NULL;
                uint8_t       *drow = NULL;
                uint32_t c;
                rc = lp_layout_matrix_crow_ptr(&lay->in1, (const uint8_t *)op->in1,
                                               b * hw + p, &srow);
                if (rc != LITENPU_OK) { return rc; }
                rc = lp_layout_matrix_row_ptr(&lay->out, (uint8_t *)op->out,
                                              b * hw + p, &drow);
                if (rc != LITENPU_OK) { return rc; }
                for (c = c0; c < c1; ++c) {
                    int64_t gamma_q16 = (int64_t)(int32_t)cf_load_le32(gb_base + ((size_t)c * 8u));
                    int64_t beta_q16  = (int64_t)(int32_t)cf_load_le32(gb_base + ((size_t)c * 8u) + 4u);
                    int64_t d_c       = (int64_t)(cf_decode_elem(srow[c], in_is_u8) - in_zp_v);
                    int64_t diff_q8   = (d_c * 256LL) - mean_q8;
                    int64_t prod_norm = diff_q8 * (int64_t)inv_std_q20;
                    int64_t norm_q16  = (prod_norm + (1LL << 11)) >> 12;
                    int64_t acc_q32   = (norm_q16 * gamma_q16) + (beta_q16 * 65536LL);
                    int64_t q_sc      = ((acc_q32 + (1LL << 31)) >> 32) + (int64_t)out_zp_v;
                    if (q_sc < (int64_t)op->clamp_min) {
                        q_sc = (int64_t)op->clamp_min;
                    }
                    if (q_sc > (int64_t)op->clamp_max) {
                        q_sc = (int64_t)op->clamp_max;
                    }
                    drow[c] = (uint8_t)(int32_t)q_sc;
                }
            }
        }
    }
    return LITENPU_OK;
}

int cf_exec_reduce_op(
    const litenpu_cpu_op_desc_t *op,
    const litenpu_cpu_exec_layout_t *lay)
{
    uint32_t batch;
    uint32_t in_h;
    uint32_t in_w;
    uint32_t in_c;
    uint32_t out_h;
    uint32_t out_w;
    uint32_t out_c;
    uint8_t  rmode;
    uint8_t  amask;
    bool     ax_h;
    bool     ax_w;
    bool     ax_c;
    bool     in_is_u8;
    bool     out_is_u8;
    int32_t  out_zp_v;
    uint64_t count;
    litenpu_channel_epilogue_t epi;
    uint32_t b;
    int      rc;

    if (op->in1 == NULL || op->out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (!cf_is_valid_act_dtype(op->in1_dtype) || !cf_is_valid_act_dtype(op->out_dtype)) {
        return LITENPU_ERR_UNSUPPORTED_DTYPE;
    }
    if (op->batch == 0u) {
        return LITENPU_ERR_BOUNDS;
    }
    batch = op->batch;
    in_h  = op->in_h;
    in_w  = op->in_w;
    in_c  = op->in_c;
    out_h = op->out_h;
    out_w = op->out_w;
    out_c = op->out_c;
    if (in_h == 0u || in_w == 0u || in_c == 0u || out_h == 0u || out_w == 0u || out_c == 0u) {
        return LITENPU_ERR_BOUNDS;
    }

    rmode = op->reduce_mode;
    amask = op->reduce_axis_mask;
    ax_h  = ((amask & 1u) != 0u);
    ax_w  = ((amask & 2u) != 0u);
    ax_c  = ((amask & 4u) != 0u);
    count = (uint64_t)(ax_h ? in_h : 1u) * (uint64_t)(ax_w ? in_w : 1u) * (uint64_t)(ax_c ? in_c : 1u);

    in_is_u8  = (op->in1_dtype == LITENPU_DTYPE_UINT8);
    out_is_u8 = (op->out_dtype == LITENPU_DTYPE_UINT8);
    out_zp_v  = out_is_u8 ? (int32_t)(uint8_t)op->out_zp : op->out_zp;
    if (op->epilogue != NULL) {
        epi = cf_load_epilogue(op->epilogue);
    } else {
        int32_t in_zp_v = in_is_u8 ? (int32_t)(uint8_t)op->in1_zp : op->in1_zp;
        epi.effective_bias = (rmode == (uint8_t)LITENPU_REDUCE_MODE_MEAN || rmode == (uint8_t)LITENPU_REDUCE_MODE_SUM)
            ? -(int32_t)((int64_t)count * (int64_t)in_zp_v)
            : -in_zp_v;
        epi.mult        = 1;
        epi.rshift      = 0u;
        epi.w_zp        = 0;
        epi.reserved[0] = 0u;
        epi.reserved[1] = 0u;
    }

    for (b = 0u; b < batch; ++b) {
        uint32_t oh_i;
        for (oh_i = 0u; oh_i < out_h; ++oh_i) {
            uint32_t h_s = ax_h ? 0u : oh_i;
            uint32_t h_e = ax_h ? in_h : (oh_i + 1u);
            uint32_t ow_i;

            for (ow_i = 0u; ow_i < out_w; ++ow_i) {
                uint32_t w_s  = ax_w ? 0u : ow_i;
                uint32_t w_e  = ax_w ? in_w : (ow_i + 1u);
                uint8_t *dpix = NULL;
                uint32_t out_row = b * (out_h * out_w) + oh_i * out_w + ow_i;
                uint32_t oc_i;
                rc = lp_layout_matrix_row_ptr(&lay->out, (uint8_t *)op->out, out_row, &dpix);
                if (rc != LITENPU_OK) { return rc; }

                for (oc_i = 0u; oc_i < out_c; ++oc_i) {
                    uint32_t c_s   = ax_c ? 0u : oc_i;
                    uint32_t c_e   = ax_c ? in_c : (oc_i + 1u);
                    int64_t  val   = (rmode == (uint8_t)LITENPU_REDUCE_MODE_MAX)
                        ? -2147483647LL
                        : ((rmode == (uint8_t)LITENPU_REDUCE_MODE_MIN) ? 2147483647LL : 0LL);
                    uint32_t h_i;

                    for (h_i = h_s; h_i < h_e; ++h_i) {
                        uint32_t w_i;
                        for (w_i = w_s; w_i < w_e; ++w_i) {
                            const uint8_t *spix = NULL;
                            uint32_t in_row = b * (in_h * in_w) + h_i * in_w + w_i;
                            uint32_t c_i;
                            rc = lp_layout_matrix_crow_ptr(&lay->in1, (const uint8_t *)op->in1,
                                                           in_row, &spix);
                            if (rc != LITENPU_OK) { return rc; }
                            for (c_i = c_s; c_i < c_e; ++c_i) {
                                int64_t v = (int64_t)cf_decode_elem(spix[c_i], in_is_u8);
                                if (rmode == (uint8_t)LITENPU_REDUCE_MODE_MAX) {
                                    if (v > val) {
                                        val = v;
                                    }
                                } else if (rmode == (uint8_t)LITENPU_REDUCE_MODE_MIN) {
                                    if (v < val) {
                                        val = v;
                                    }
                                } else {
                                    val += v;
                                }
                            }
                        }
                    }

                    {
                        int64_t acc    = val + (int64_t)epi.effective_bias;
                        uint8_t sh     = (epi.rshift > 62u) ? 0u : epi.rshift;
                        int64_t prod   = (epi.rshift > 62u) ? 0 : (acc * (int64_t)epi.mult);
                        int64_t nudged = (sh > 0u) ? (prod + ((int64_t)1 << (sh - 1u))) : prod;
                        int64_t scaled = ((sh > 0u) ? (nudged >> sh) : nudged) + (int64_t)out_zp_v;
                        if (scaled < (int64_t)op->clamp_min) {
                            scaled = (int64_t)op->clamp_min;
                        }
                        if (scaled > (int64_t)op->clamp_max) {
                            scaled = (int64_t)op->clamp_max;
                        }
                        dpix[oc_i] = (uint8_t)(int32_t)scaled;
                    }
                }
            }
        }
    }
    return LITENPU_OK;
}

int cf_exec_where_select(
    const litenpu_cpu_op_desc_t *op,
    const litenpu_cpu_exec_layout_t *lay)
{
    uint32_t       batch;
    uint32_t       out_h;
    uint32_t       out_w;
    uint32_t       out_c;
    uint8_t        sflags;
    uint16_t       bmask;
    uint32_t       cond_bcast;
    uint32_t       x_bcast;
    uint32_t       y_bcast;
    bool           cond_i32;
    bool           x_scalar;
    bool           y_scalar;
    const uint8_t *cond_p;
    const uint8_t *x_p;
    const uint8_t *y_p;
    uint32_t       h;
    int            rc;

    if (op->in1 == NULL || op->out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (op->batch == 0u || op->out_h == 0u || op->out_w == 0u || op->out_c == 0u) {
        return LITENPU_ERR_BOUNDS;
    }
    sflags   = op->where_sflags;
    x_scalar = ((sflags & 1u) != 0u);
    y_scalar = ((sflags & 2u) != 0u);
    cond_i32 = ((sflags & 4u) != 0u);
    if ((!x_scalar && op->in2 == NULL) || (!y_scalar && op->where_y == NULL)) {
        return LITENPU_ERR_NULL_PTR;
    }

    batch = op->batch;
    out_h = op->out_h;
    out_w = op->out_w;
    out_c = op->out_c;
    bmask      = op->where_bcast_mask;
    cond_bcast = (uint32_t)(bmask & 0x3u);
    x_bcast    = (uint32_t)((bmask >> 2) & 0x3u);
    y_bcast    = (uint32_t)((bmask >> 4) & 0x3u);

    cond_p = (const uint8_t *)op->in1;
    x_p    = (const uint8_t *)op->in2;
    y_p    = (const uint8_t *)op->where_y;

    for (h = 0u; h < (batch * out_h); ++h) {
        uint32_t ow_i;
        for (ow_i = 0u; ow_i < out_w; ++ow_i) {
            uint32_t out_row = h * out_w + ow_i;
            uint32_t c;
            for (c = 0u; c < out_c; ++c) {
                uint64_t coff = 0ULL;
                bool     pick_x;
                uint8_t  outv;
                rc = lp_layout_broadcast_offset(&lay->in1, (uint8_t)cond_bcast,
                                                h, ow_i, out_w, c, &coff);
                if (rc != LITENPU_OK) {
                    return rc;
                }
                pick_x = cond_i32 ? (cf_load_le32(cond_p + (size_t)coff) != 0u)
                                  : (cond_p[(size_t)coff] != 0u);
                if (pick_x) {
                    if (x_scalar) {
                        outv = op->where_x_scalar_b;
                    } else {
                        uint64_t xoff = 0ULL;
                        rc = lp_layout_broadcast_offset(&lay->in2, (uint8_t)x_bcast,
                                                        h, ow_i, out_w, c, &xoff);
                        if (rc != LITENPU_OK) {
                            return rc;
                        }
                        outv = x_p[(size_t)xoff];
                        if (op->lut256 != NULL) {
                            outv = op->lut256[outv];
                        }
                    }
                } else {
                    if (y_scalar) {
                        outv = op->where_y_scalar_b;
                    } else {
                        uint64_t yoff = 0ULL;
                        rc = lp_layout_broadcast_offset(&lay->where_y, (uint8_t)y_bcast,
                                                        h, ow_i, out_w, c, &yoff);
                        if (rc != LITENPU_OK) {
                            return rc;
                        }
                        outv = y_p[(size_t)yoff];
                        if (op->where_y_lut256 != NULL) {
                            outv = op->where_y_lut256[outv];
                        }
                    }
                }
                rc = lp_layout_matrix_write_group_byte(
                    &lay->out, (uint8_t *)op->out, out_row, 0u, c, outv);
                if (rc != LITENPU_OK) {
                    return rc;
                }
            }
        }
    }
    return LITENPU_OK;
}

int cf_exec_prelu(
    const litenpu_cpu_op_desc_t *op,
    const litenpu_cpu_exec_layout_t *lay)
{
    uint32_t       batch;
    uint32_t       oh;
    uint32_t       ow;
    uint32_t       m_rows;
    uint32_t       ch;
    bool           in_is_u8;
    bool           out_is_u8;
    int64_t        eff_in_zp;
    int64_t        out_zp_v;
    int64_t        pos_mult;
    uint8_t        pos_rsh;
    int64_t        rnd_pos;
    const uint8_t *slopes_raw;
    uint32_t       m;
    int            rc;

    slopes_raw = (const uint8_t *)((op->prelu_slopes_q16 != NULL) ? (const void *)op->prelu_slopes_q16 : op->weights);
    if (op->in1 == NULL || op->out == NULL || slopes_raw == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (!cf_is_valid_act_dtype(op->in1_dtype) || !cf_is_valid_act_dtype(op->out_dtype)) {
        return LITENPU_ERR_UNSUPPORTED_DTYPE;
    }
    if (op->batch == 0u || op->out_h == 0u || op->out_w == 0u) {
        return LITENPU_ERR_BOUNDS;
    }

    batch  = op->batch;
    oh     = op->out_h;
    ow     = op->out_w;
    m_rows = batch * oh * ow;
    ch     = op->out_c;
    if (ch == 0u || (op->in_c != 0u && op->in_c != ch)) {
        return LITENPU_ERR_BOUNDS;
    }

    in_is_u8  = (op->in1_dtype == LITENPU_DTYPE_UINT8);
    out_is_u8 = (op->out_dtype == LITENPU_DTYPE_UINT8);
    out_zp_v  = (int64_t)(out_is_u8 ? (int32_t)(uint8_t)op->out_zp : op->out_zp);
    if (op->epilogue != NULL) {
        litenpu_channel_epilogue_t rec = cf_load_epilogue(op->epilogue);
        eff_in_zp = -(int64_t)rec.effective_bias;
        pos_mult  = (int64_t)rec.mult;
        pos_rsh   = rec.rshift;
    } else {
        eff_in_zp = (int64_t)(in_is_u8 ? (int32_t)(uint8_t)op->in1_zp : op->in1_zp);
        pos_mult  = 1;
        pos_rsh   = 0u;
    }
    rnd_pos = (pos_rsh > 0u) ? ((int64_t)1 << (pos_rsh - 1u)) : 0;

    for (m = 0u; m < m_rows; ++m) {
        uint32_t c;
        for (c = 0u; c < ch; ++c) {
            uint8_t raw = 0u;
            int64_t d;
            int64_t q_val;
            rc = lp_layout_matrix_read_byte(&lay->in1, (const uint8_t *)op->in1, m, c, &raw);
            if (rc != LITENPU_OK) {
                return rc;
            }
            d = (int64_t)cf_decode_elem(raw, in_is_u8) - eff_in_zp;
            if (d >= 0) {
                int64_t prod = d * pos_mult;
                q_val = ((pos_rsh > 0u) ? ((prod + rnd_pos) >> pos_rsh) : prod) + out_zp_v;
            } else {
                int64_t sl_q16 = (int64_t)(int32_t)cf_load_le32(slopes_raw + ((size_t)c * 4u));
                if (pos_rsh <= 46u) {
                    uint8_t rsh_neg = (uint8_t)(pos_rsh + 16u);
                    int64_t rnd_neg = (rsh_neg > 0u) ? ((int64_t)1 << (rsh_neg - 1u)) : 0;
                    int64_t prod    = (d * sl_q16) * pos_mult;
                    q_val = ((rsh_neg > 0u) ? ((prod + rnd_neg) >> rsh_neg) : prod) + out_zp_v;
                } else {
                    int64_t d_sl = ((d * sl_q16) + 32768LL) >> 16;
                    int64_t prod = d_sl * pos_mult;
                    q_val = ((pos_rsh > 0u) ? ((prod + rnd_pos) >> pos_rsh) : prod) + out_zp_v;
                }
            }
            if (q_val < (int64_t)op->clamp_min) {
                q_val = (int64_t)op->clamp_min;
            }
            if (q_val > (int64_t)op->clamp_max) {
                q_val = (int64_t)op->clamp_max;
            }
            rc = lp_layout_matrix_write_group_byte(
                &lay->out, (uint8_t *)op->out, m, 0u, c, (uint8_t)(int32_t)q_val);
            if (rc != LITENPU_OK) {
                return rc;
            }
        }
    }
    return LITENPU_OK;
}

/* Shared Pre-LUT Dtype Helper ------------------------------------------------------------------ */

litenpu_dtype_t cf_effective_pre_dt(const litenpu_cpu_op_desc_t *op)
{
    return (op->pre_lut_dtype != (litenpu_dtype_t)0) ? op->pre_lut_dtype : op->out_dtype;
}

/* Deterministic Q16 Softmax Exp LUT & Helper --------------------------------------------------- */

/* Deterministic Q16 exp(-i / 32.0) LUT for i = 1..377 (i = 0 -> 65536, i >= 378 -> 0) */
static const uint16_t k_cf_softmax_exp_lut_tail[377] = {
    63520u, 61565u, 59671u, 57835u, 56056u, 54331u, 52660u, 51039u, 49469u, 47947u, 46472u, 45042u,
    43656u, 42313u, 41011u, 39750u, 38527u, 37341u, 36192u, 35079u, 34000u, 32954u, 31940u, 30957u,
    30005u, 29081u, 28187u, 27319u, 26479u, 25664u, 24875u, 24109u, 23368u, 22649u, 21952u, 21276u,
    20622u, 19987u, 19372u, 18776u, 18199u, 17639u, 17096u, 16570u, 16060u, 15566u, 15087u, 14623u,
    14173u, 13737u, 13314u, 12905u, 12508u, 12123u, 11750u, 11388u, 11038u, 10698u, 10369u, 10050u,
     9741u,  9441u,  9151u,  8869u,  8596u,  8332u,  8076u,  7827u,  7586u,  7353u,  7127u,  6907u,
     6695u,  6489u,  6289u,  6096u,  5908u,  5726u,  5550u,  5380u,  5214u,  5054u,  4898u,  4747u,
     4601u,  4460u,  4323u,  4190u,  4061u,  3936u,  3815u,  3697u,  3584u,  3473u,  3366u,  3263u,
     3162u,  3065u,  2971u,  2879u,  2791u,  2705u,  2622u,  2541u,  2463u,  2387u,  2314u,  2243u,
     2174u,  2107u,  2042u,  1979u,  1918u,  1859u,  1802u,  1746u,  1693u,  1641u,  1590u,  1541u,
     1494u,  1448u,  1403u,  1360u,  1318u,  1278u,  1238u,  1200u,  1163u,  1128u,  1093u,  1059u,
     1027u,   995u,   964u,   935u,   906u,   878u,   851u,   825u,   800u,   775u,   751u,   728u,
      706u,   684u,   663u,   642u,   623u,   604u,   585u,   567u,   550u,   533u,   516u,   500u,
      485u,   470u,   456u,   442u,   428u,   415u,   402u,   390u,   378u,   366u,   355u,   344u,
      333u,   323u,   313u,   303u,   294u,   285u,   276u,   268u,   260u,   252u,   244u,   236u,
      229u,   222u,   215u,   209u,   202u,   196u,   190u,   184u,   178u,   173u,   168u,   162u,
      157u,   153u,   148u,   143u,   139u,   135u,   131u,   127u,   123u,   119u,   115u,   112u,
      108u,   105u,   102u,    99u,    95u,    93u,    90u,    87u,    84u,    82u,    79u,    77u,
       74u,    72u,    70u,    68u,    66u,    64u,    62u,    60u,    58u,    56u,    54u,    53u,
       51u,    50u,    48u,    47u,    45u,    44u,    42u,    41u,    40u,    39u,    37u,    36u,
       35u,    34u,    33u,    32u,    31u,    30u,    29u,    28u,    27u,    27u,    26u,    25u,
       24u,    23u,    23u,    22u,    21u,    21u,    20u,    19u,    19u,    18u,    18u,    17u,
       17u,    16u,    16u,    15u,    15u,    14u,    14u,    13u,    13u,    13u,    12u,    12u,
       11u,    11u,    11u,    10u,    10u,    10u,     9u,     9u,     9u,     9u,     8u,     8u,
        8u,     8u,     7u,     7u,     7u,     7u,     6u,     6u,     6u,     6u,     6u,     6u,
        5u,     5u,     5u,     5u,     5u,     5u,     4u,     4u,     4u,     4u,     4u,     4u,
        4u,     4u,     3u,     3u,     3u,     3u,     3u,     3u,     3u,     3u,     3u,     3u,
        3u,     2u,     2u,     2u,     2u,     2u,     2u,     2u,     2u,     2u,     2u,     2u,
        2u,     2u,     2u,     2u,     2u,     1u,     1u,     1u,     1u,     1u,     1u,     1u,
        1u,     1u,     1u,     1u,     1u,     1u,     1u,     1u,     1u,     1u,     1u,     1u,
        1u,     1u,     1u,     1u,     1u,     1u,     1u,     1u,     1u,     1u,     1u,     1u,
        1u,     1u,     1u,     1u,     1u
};

static uint32_t cf_softmax_exp_q16(int64_t idx)
{
    if (idx <= 0) {
        return 65536u;
    }
    if (idx >= 378) {
        return 0u;
    }
    return (uint32_t)k_cf_softmax_exp_lut_tail[(size_t)(idx - 1)];
}

/* Norm & Softmax Operator Fallbacks ------------------------------------------------------------ */

int cf_exec_norm(
    const litenpu_cpu_op_desc_t *op,
    const litenpu_cpu_exec_layout_t *lay,
    bool subtract_mean)
{
    uint32_t b;
    uint32_t oh;
    uint32_t ow;
    uint32_t m_rows;
    uint32_t ch;
    bool     in_is_u8;
    bool     out_is_u8;
    int32_t  in_zp_v;
    int32_t  out_zp_v;
    const uint8_t *epi_bytes;
    litenpu_channel_epilogue_t hdr_rec;
    litenpu_channel_epilogue_t bcast_aff;
    uint32_t raw_eps;
    uint32_t eff_eps;
    uint32_t m;
    uint8_t  tail_b;
    int      rc;

    if (op->in1 == NULL || op->out == NULL || op->epilogue == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (!cf_is_valid_act_dtype(op->in1_dtype) || !cf_is_valid_act_dtype(op->out_dtype)) {
        return LITENPU_ERR_UNSUPPORTED_DTYPE;
    }
    if (op->batch == 0u || op->out_h == 0u || op->out_w == 0u) {
        return LITENPU_ERR_BOUNDS;
    }

    b      = op->batch;
    oh     = op->out_h;
    ow     = op->out_w;
    m_rows = b * oh * ow;
    ch     = op->in_c;
    if (ch == 0u || (op->out_c != 0u && op->out_c != ch)) {
        return LITENPU_ERR_BOUNDS;
    }

    in_is_u8  = (op->in1_dtype == LITENPU_DTYPE_UINT8);
    out_is_u8 = (cf_effective_pre_dt(op) == LITENPU_DTYPE_UINT8);
    in_zp_v   = in_is_u8 ? (int32_t)(uint8_t)op->in1_zp : op->in1_zp;
    out_zp_v  = out_is_u8 ? (int32_t)(uint8_t)op->out_zp : op->out_zp;

    epi_bytes = (const uint8_t *)op->epilogue;
    hdr_rec   = cf_load_epilogue(epi_bytes);
    bcast_aff = cf_load_epilogue(epi_bytes + LITENPU_CHANNEL_EPILOGUE_BYTES);
    raw_eps   = (uint32_t)hdr_rec.effective_bias;
    eff_eps   = (raw_eps == 0u) ? 1u : raw_eps;
    tail_b    = cf_out_tail_byte(op);

    for (m = 0u; m < m_rows; ++m) {
        int64_t        mean_q8 = 0;
        uint64_t       sum_sq  = 0u;
        uint64_t       var_q16;
        uint64_t       std_q16;
        uint64_t       inv_std_q20;
        uint32_t       c;
        uint8_t        srow_byte = 0u;

        if (subtract_mean) {
            int64_t  sum_d = 0;
            int64_t  num_m;
            uint64_t abs_m;
            uint64_t q_m;
            uint64_t half_c;
            for (c = 0u; c < ch; ++c) {
                rc = lp_layout_matrix_read_byte(&lay->in1, (const uint8_t *)op->in1, m, c, &srow_byte);
                if (rc != LITENPU_OK) {
                    return rc;
                }
                sum_d += (int64_t)(cf_decode_elem(srow_byte, in_is_u8) - in_zp_v);
            }
            num_m  = sum_d * 256LL;
            half_c = (uint64_t)(ch >> 1);
            abs_m  = (num_m >= 0) ? (uint64_t)num_m : (uint64_t)(-num_m);
            q_m    = cf_udiv64(abs_m + half_c, (uint64_t)ch, NULL);
            mean_q8 = (num_m >= 0) ? (int64_t)q_m : -(int64_t)q_m;
        }

        for (c = 0u; c < ch; ++c) {
            int64_t  d_c;
            int64_t  diff_q8;
            uint64_t abs_diff;
            rc = lp_layout_matrix_read_byte(&lay->in1, (const uint8_t *)op->in1, m, c, &srow_byte);
            if (rc != LITENPU_OK) {
                return rc;
            }
            d_c      = (int64_t)(cf_decode_elem(srow_byte, in_is_u8) - in_zp_v);
            diff_q8  = (d_c * 256LL) - mean_q8;
            abs_diff = (diff_q8 < 0) ? (uint64_t)(-diff_q8) : (uint64_t)diff_q8;
            sum_sq += abs_diff * abs_diff;
        }

        var_q16 = cf_udiv64(sum_sq + (uint64_t)(ch >> 1), (uint64_t)ch, NULL) + (uint64_t)eff_eps;
        std_q16 = cf_isqrt_u64(var_q16 << 16);
        if (std_q16 == 0u) {
            std_q16 = 1u;
        }
        inv_std_q20 = cf_udiv64(((uint64_t)1u << 36) + (std_q16 >> 1), std_q16, NULL);

        for (c = 0u; c < ch; ++c) {
            litenpu_channel_epilogue_t aff = op->per_channel
                ? cf_load_epilogue(epi_bytes + ((size_t)(c + 1u) * LITENPU_CHANNEL_EPILOGUE_BYTES))
                : bcast_aff;
            int64_t gamma_q16 = (int64_t)aff.mult;
            int64_t beta_q16  = subtract_mean ? (int64_t)aff.effective_bias : 0;
            int64_t d_c;
            int64_t diff_q8;
            int64_t prod_norm;
            int64_t norm_q16;
            int64_t acc_q32;
            int64_t q_sc;
            uint8_t pre_b;
            rc = lp_layout_matrix_read_byte(&lay->in1, (const uint8_t *)op->in1, m, c, &srow_byte);
            if (rc != LITENPU_OK) {
                return rc;
            }
            d_c       = (int64_t)(cf_decode_elem(srow_byte, in_is_u8) - in_zp_v);
            diff_q8   = (d_c * 256LL) - mean_q8;
            prod_norm = diff_q8 * (int64_t)inv_std_q20;
            norm_q16  = (prod_norm + (1LL << 11)) >> 12;
            acc_q32   = (norm_q16 * gamma_q16) + (beta_q16 * 65536LL);
            q_sc      = ((acc_q32 + (1LL << 31)) >> 32) + (int64_t)out_zp_v;

            if (q_sc < (int64_t)op->clamp_min) {
                q_sc = (int64_t)op->clamp_min;
            }
            if (q_sc > (int64_t)op->clamp_max) {
                q_sc = (int64_t)op->clamp_max;
            }
            pre_b = (uint8_t)(int32_t)q_sc;
            rc = lp_layout_matrix_write_group_byte(
                &lay->out, (uint8_t *)op->out, m, 0u, c,
                (op->lut256 != NULL) ? op->lut256[pre_b] : pre_b);
            if (rc != LITENPU_OK) {
                return rc;
            }
        }
        rc = lp_layout_matrix_finish_row(&lay->out, (uint8_t *)op->out, m, tail_b);
        if (rc != LITENPU_OK) {
            return rc;
        }
    }
    return LITENPU_OK;
}

int cf_exec_softmax(
    const litenpu_cpu_op_desc_t *op,
    const litenpu_cpu_exec_layout_t *lay)
{
    uint32_t batch;
    uint32_t oh;
    uint32_t ow;
    uint32_t s_q;
    uint32_t m_rows;
    uint32_t ch;
    uint32_t c_base;
    bool     in_is_u8;
    bool     out_is_u8;
    int32_t  out_zp_v;
    int32_t  mz_s32;
    uint8_t  masked_b;
    litenpu_channel_epilogue_t rec;
    uint64_t inv_out_q16;
    int64_t  exp_mult;
    uint8_t  exp_rshift;
    uint32_t m;
    uint8_t  tail_b;
    int      rc;

    if (op->in1 == NULL || op->out == NULL || op->epilogue == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (!cf_is_valid_act_dtype(op->in1_dtype) || !cf_is_valid_act_dtype(op->out_dtype)) {
        return LITENPU_ERR_UNSUPPORTED_DTYPE;
    }
    if (op->batch == 0u || op->out_h == 0u || op->out_w == 0u) {
        return LITENPU_ERR_BOUNDS;
    }

    batch  = op->batch;
    oh     = op->out_h;
    ow     = op->out_w;
    s_q    = (op->softmax_seq_rows_per_head > 0u)
        ? op->softmax_seq_rows_per_head : (oh * ow);
    m_rows = batch * (oh * ow);
    ch     = op->in_c;
    if (ch == 0u || (op->out_c != 0u && op->out_c != ch) || s_q == 0u) {
        return LITENPU_ERR_BOUNDS;
    }

    c_base = op->aux_param;
    if (op->causal_mask && (c_base == 0u || c_base > ch)) {
        return LITENPU_ERR_BOUNDS;
    }

    in_is_u8  = (op->in1_dtype == LITENPU_DTYPE_UINT8);
    out_is_u8 = (cf_effective_pre_dt(op) == LITENPU_DTYPE_UINT8);
    out_zp_v  = out_is_u8 ? (int32_t)(uint8_t)op->out_zp : op->out_zp;
    mz_s32    = (out_zp_v < op->clamp_min)
        ? op->clamp_min
        : ((out_zp_v > op->clamp_max) ? op->clamp_max : out_zp_v);
    masked_b  = (op->lut256 != NULL) ? op->lut256[(uint8_t)mz_s32] : (uint8_t)mz_s32;

    rec         = cf_load_epilogue(op->epilogue);
    inv_out_q16 = (uint64_t)(uint32_t)rec.effective_bias;
    exp_mult    = (rec.mult < 0 || rec.rshift > 62u) ? 0 : (int64_t)rec.mult;
    exp_rshift  = (rec.rshift > 62u) ? 0u : rec.rshift;
    tail_b      = op->causal_mask ? masked_b : cf_out_tail_byte(op);

    for (m = 0u; m < m_rows; ++m) {
        uint32_t c_lim = op->causal_mask ? (c_base + (m % s_q)) : ch;
        int32_t  r_max;
        uint64_t sum_w;
        uint64_t den;
        uint32_t c;
        uint8_t  raw0 = 0u;

        if (c_lim > ch) {
            c_lim = ch;
        }
        rc = lp_layout_matrix_read_byte(&lay->in1, (const uint8_t *)op->in1, m, 0u, &raw0);
        if (rc != LITENPU_OK) {
            return rc;
        }
        r_max = cf_decode_elem(raw0, in_is_u8);
        for (c = 1u; c < c_lim; ++c) {
            uint8_t raw = 0u;
            int32_t v;
            rc = lp_layout_matrix_read_byte(&lay->in1, (const uint8_t *)op->in1, m, c, &raw);
            if (rc != LITENPU_OK) {
                return rc;
            }
            v = cf_decode_elem(raw, in_is_u8);
            if (v > r_max) {
                r_max = v;
            }
        }

        sum_w = 0u;
        for (c = 0u; c < c_lim; ++c) {
            uint8_t raw = 0u;
            int64_t diff;
            int64_t prod;
            int64_t idx;
            rc = lp_layout_matrix_read_byte(&lay->in1, (const uint8_t *)op->in1, m, c, &raw);
            if (rc != LITENPU_OK) {
                return rc;
            }
            diff = (int64_t)(r_max - cf_decode_elem(raw, in_is_u8));
            prod = diff * exp_mult;
            idx  = (exp_rshift > 0u)
                ? ((prod + ((int64_t)1 << (exp_rshift - 1u))) >> exp_rshift)
                : prod;
            sum_w += (uint64_t)cf_softmax_exp_q16(idx);
        }

        den = (sum_w > 0u) ? (sum_w << 16) : 1ULL;
        for (c = 0u; c < c_lim; ++c) {
            uint8_t raw = 0u;
            int64_t diff;
            int64_t prod;
            int64_t idx;
            uint64_t w_c;
            uint64_t num;
            int64_t  q_sc;
            uint8_t  pre_b;
            rc = lp_layout_matrix_read_byte(&lay->in1, (const uint8_t *)op->in1, m, c, &raw);
            if (rc != LITENPU_OK) {
                return rc;
            }
            diff = (int64_t)(r_max - cf_decode_elem(raw, in_is_u8));
            prod = diff * exp_mult;
            idx  = (exp_rshift > 0u)
                ? ((prod + ((int64_t)1 << (exp_rshift - 1u))) >> exp_rshift)
                : prod;
            w_c  = (uint64_t)cf_softmax_exp_q16(idx);
            num  = w_c * inv_out_q16;
            q_sc = (int64_t)cf_udiv64(num + (den >> 1), den, NULL) + (int64_t)out_zp_v;
            if (q_sc < (int64_t)op->clamp_min) {
                q_sc = (int64_t)op->clamp_min;
            }
            if (q_sc > (int64_t)op->clamp_max) {
                q_sc = (int64_t)op->clamp_max;
            }
            pre_b = (uint8_t)(int32_t)q_sc;
            rc = lp_layout_matrix_write_group_byte(
                &lay->out, (uint8_t *)op->out, m, 0u, c,
                (op->lut256 != NULL) ? op->lut256[pre_b] : pre_b);
            if (rc != LITENPU_OK) {
                return rc;
            }
        }
        for (c = c_lim; c < ch; ++c) {
            rc = lp_layout_matrix_write_group_byte(
                &lay->out, (uint8_t *)op->out, m, 0u, c, masked_b);
            if (rc != LITENPU_OK) {
                return rc;
            }
        }
        rc = lp_layout_matrix_finish_row(&lay->out, (uint8_t *)op->out, m, tail_b);
        if (rc != LITENPU_OK) {
            return rc;
        }
    }
    return LITENPU_OK;
}
