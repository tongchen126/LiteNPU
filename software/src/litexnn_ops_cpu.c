/*
 * This file is part of LiteXNN.
 *
 * Copyright (c) 2026 LiteXNN Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * C99 NHWC im2col lowering, padding/compaction, and CPU fallback operators (Unit U6).
 */

#include <stddef.h>

#include "litexnn_runtime.h"

static inline void unpack_kernel(
    uint16_t kernel_packed,
    uint32_t *kh,
    uint32_t *kw,
    uint32_t *sh,
    uint32_t *sw)
{
    *kh = (uint32_t)((kernel_packed >> 12) & 0x0Fu);
    *kw = (uint32_t)((kernel_packed >> 8)  & 0x0Fu);
    *sh = (uint32_t)((kernel_packed >> 4)  & 0x0Fu);
    *sw = (uint32_t)(kernel_packed         & 0x0Fu);
}

static inline void unpack_pads_tl(uint32_t pads_packed, int32_t *pad_t, int32_t *pad_l)
{
    *pad_t = (int32_t)((pads_packed >> 24) & 0xFFu);
    *pad_l = (int32_t)((pads_packed >> 16) & 0xFFu);
}

static inline litexnn_channel_epilogue_t load_epilogue(const void *ptr)
{
    litexnn_channel_epilogue_t rec;
    litexnn_memcpy(&rec, ptr, sizeof(rec));
    return rec;
}

int litexnn_pad_2d(
    uint32_t      m_rows,
    uint32_t      k_cols,
    uint32_t      m_padded,
    uint32_t      k_padded,
    const int8_t *src,
    int8_t       *dst)
{
    if (src == NULL || dst == NULL) {
        return LITEXNN_ERR_NULL_PTR;
    }
    if (m_padded < m_rows || k_padded < k_cols) {
        return LITEXNN_ERR_BOUNDS;
    }

    uint32_t k_tail = k_padded - k_cols;
    for (uint32_t m = 0; m < m_rows; ++m) {
        int8_t       *dst_row = dst + ((size_t)m * k_padded);
        const int8_t *src_row = src + ((size_t)m * k_cols);
        if (k_cols > 0u) {
            litexnn_memcpy(dst_row, src_row, (size_t)k_cols);
        }
        if (k_tail > 0u) {
            litexnn_memset(dst_row + k_cols, 0, (size_t)k_tail);
        }
    }

    if (m_padded > m_rows && k_padded > 0u) {
        litexnn_memset(
            dst + ((size_t)m_rows * k_padded),
            0,
            (size_t)(m_padded - m_rows) * (size_t)k_padded
        );
    }
    return LITEXNN_OK;
}

int litexnn_im2col_nhwc(const litexnn_layer_desc_t *layer, const int8_t *src, int8_t *dst)
{
    if (layer == NULL || src == NULL || dst == NULL) {
        return LITEXNN_ERR_NULL_PTR;
    }

    uint32_t kh = 0u, kw = 0u, sh = 0u, sw = 0u;
    unpack_kernel(layer->kernel_packed, &kh, &kw, &sh, &sw);
    if (kh == 0u || kw == 0u || sh == 0u || sw == 0u) {
        return LITEXNN_ERR_BOUNDS;
    }

    /* Fast path for 1x1 stride=1 unpadded Conv2D needing only tile-alignment zero-padding */
    if (kh == 1u && kw == 1u && sh == 1u && sw == 1u && layer->pads_packed == 0u &&
        layer->out_h == layer->in_h && layer->out_w == layer->in_w) {
        uint32_t m_rows = (uint32_t)layer->out_h * (uint32_t)layer->out_w;
        return litexnn_pad_2d(m_rows, layer->in_c, layer->m_padded, layer->k_padded, src, dst);
    }

    int32_t pad_t = 0, pad_l = 0;
    unpack_pads_tl(layer->pads_packed, &pad_t, &pad_l);

    int32_t  in_h     = (int32_t)layer->in_h;
    int32_t  in_w     = (int32_t)layer->in_w;
    uint32_t in_c     = (uint32_t)layer->in_c;
    uint32_t out_h    = (uint32_t)layer->out_h;
    uint32_t out_w    = (uint32_t)layer->out_w;
    uint32_t m_rows   = out_h * out_w;
    uint32_t k_cols   = kh * kw * in_c;
    uint32_t m_padded = (uint32_t)layer->m_padded;
    uint32_t k_padded = (uint32_t)layer->k_padded;

    if (m_padded < m_rows || k_padded < k_cols) {
        return LITEXNN_ERR_BOUNDS;
    }

    uint32_t k_tail         = k_padded - k_cols;
    uint8_t  zp_byte        = (uint8_t)layer->in_zp;
    size_t   kw_in_c        = (size_t)kw * (size_t)in_c;
    size_t   src_row_stride = (size_t)layer->in_w * (size_t)in_c;

    for (uint32_t oh = 0; oh < out_h; ++oh) {
        int32_t ih0         = (int32_t)(oh * sh) - pad_t;
        int     oh_interior = (ih0 >= 0) && ((ih0 + (int32_t)kh) <= in_h);

        for (uint32_t ow = 0; ow < out_w; ++ow) {
            uint32_t m       = oh * out_w + ow;
            int8_t  *dst_row = dst + ((size_t)m * k_padded);
            int32_t  iw0     = (int32_t)(ow * sw) - pad_l;

            if (oh_interior && iw0 >= 0 && (iw0 + (int32_t)kw) <= in_w) {
                /* Interior window: each kernel row is a contiguous `kw * in_c` NHWC span */
                const int8_t *src_base = src +
                    ((size_t)(uint32_t)ih0 * src_row_stride) +
                    ((size_t)(uint32_t)iw0 * (size_t)in_c);
                for (uint32_t r = 0; r < kh; ++r) {
                    litexnn_memcpy(
                        dst_row + ((size_t)r * kw_in_c),
                        src_base + ((size_t)r * src_row_stride),
                        kw_in_c
                    );
                }
            } else {
                size_t col_off = 0u;
                for (uint32_t r = 0; r < kh; ++r) {
                    int32_t ih = ih0 + (int32_t)r;
                    if (ih < 0 || ih >= in_h) {
                        /* Spatial out-of-bounds row pads with `in_zp` (real 0.0) */
                        litexnn_memset(dst_row + col_off, (int)zp_byte, kw_in_c);
                        col_off += kw_in_c;
                    } else {
                        const int8_t *src_h = src + ((size_t)(uint32_t)ih * src_row_stride);
                        for (uint32_t s = 0; s < kw; ++s) {
                            int32_t iw = iw0 + (int32_t)s;
                            if (iw < 0 || iw >= in_w) {
                                /* Spatial out-of-bounds tap pads with `in_zp` (real 0.0) */
                                if (in_c == 1u) {
                                    dst_row[col_off] = (int8_t)zp_byte;
                                } else {
                                    litexnn_memset(dst_row + col_off, (int)zp_byte, (size_t)in_c);
                                }
                            } else {
                                const int8_t *pix = src_h + ((size_t)(uint32_t)iw * (size_t)in_c);
                                if (in_c == 1u) {
                                    dst_row[col_off] = pix[0];
                                } else {
                                    litexnn_memcpy(dst_row + col_off, pix, (size_t)in_c);
                                }
                            }
                            col_off += (size_t)in_c;
                        }
                    }
                }
            }

            /* Channel / K-tile alignment tail pads strictly with `0` */
            if (k_tail > 0u) {
                litexnn_memset(dst_row + k_cols, 0, (size_t)k_tail);
            }
        }
    }

    /* M-tile alignment tail rows pad strictly with `0` */
    if (m_padded > m_rows && k_padded > 0u) {
        litexnn_memset(
            dst + ((size_t)m_rows * k_padded),
            0,
            (size_t)(m_padded - m_rows) * (size_t)k_padded
        );
    }
    return LITEXNN_OK;
}

void litexnn_compact_rows_inplace(
    int8_t  *buf,
    uint32_t m_rows,
    uint32_t src_stride,
    uint32_t dst_stride)
{
    if (buf == NULL || dst_stride >= src_stride || dst_stride == 0u) {
        return;
    }
    for (uint32_t m = 1u; m < m_rows; ++m) {
        litexnn_memmove(
            buf + ((size_t)m * dst_stride),
            buf + ((size_t)m * src_stride),
            (size_t)dst_stride
        );
    }
}

int litexnn_maxpool2d_nhwc(
    const litexnn_layer_desc_t *layer,
    const int8_t               *src,
    int8_t                     *dst,
    const void                 *epi_record)
{
    if (layer == NULL || src == NULL || dst == NULL) {
        return LITEXNN_ERR_NULL_PTR;
    }

    uint32_t kh = 0u, kw = 0u, sh = 0u, sw = 0u;
    unpack_kernel(layer->kernel_packed, &kh, &kw, &sh, &sw);
    if (kh == 0u || kw == 0u || sh == 0u || sw == 0u || layer->in_c != layer->out_c) {
        return LITEXNN_ERR_BOUNDS;
    }

    int32_t  pad_t = 0, pad_l = 0;
    unpack_pads_tl(layer->pads_packed, &pad_t, &pad_l);

    int32_t  in_h  = (int32_t)layer->in_h;
    int32_t  in_w  = (int32_t)layer->in_w;
    uint32_t ch    = (uint32_t)layer->in_c;
    uint32_t out_h = (uint32_t)layer->out_h;
    uint32_t out_w = (uint32_t)layer->out_w;

    int do_rescale = 0;
    litexnn_channel_epilogue_t epi = { 0, 0, 0u, { 0u, 0u, 0u } };
    if (layer->in_zp != layer->out_zp && epi_record != NULL) {
        epi = load_epilogue(epi_record);
        if (epi.mult != 0) {
            do_rescale = 1;
        }
    }

    for (uint32_t oh = 0; oh < out_h; ++oh) {
        for (uint32_t ow = 0; ow < out_w; ++ow) {
            int8_t *dst_pix = dst + ((((size_t)oh * out_w) + (size_t)ow) * ch);
            for (uint32_t c = 0; c < ch; ++c) {
                int8_t max_val = -128;
                for (uint32_t r = 0; r < kh; ++r) {
                    int32_t ih = (int32_t)(oh * sh + r) - pad_t;
                    for (uint32_t s = 0; s < kw; ++s) {
                        int32_t iw = (int32_t)(ow * sw + s) - pad_l;
                        int8_t v = (ih < 0 || ih >= in_h || iw < 0 || iw >= in_w)
                            ? layer->in_zp
                            : src[((((size_t)(uint32_t)ih * (size_t)layer->in_w) +
                                    (size_t)(uint32_t)iw) * ch) + c];
                        if (v > max_val) {
                            max_val = v;
                        }
                    }
                }

                if (do_rescale) {
                    max_val = litexnn_requantize_scalar(
                        (int32_t)max_val,
                        epi.effective_bias,
                        epi.mult,
                        epi.rshift,
                        layer->out_zp,
                        layer->clamp_min,
                        layer->clamp_max
                    );
                } else {
                    int16_t clamped = (int16_t)max_val;
                    if (clamped < layer->clamp_min) {
                        clamped = layer->clamp_min;
                    }
                    if (clamped > layer->clamp_max) {
                        clamped = layer->clamp_max;
                    }
                    max_val = (int8_t)clamped;
                }
                dst_pix[c] = max_val;
            }
        }
    }
    return LITEXNN_OK;
}

static int avgpool_common_nhwc(
    const litexnn_layer_desc_t *layer,
    uint32_t                    kh,
    uint32_t                    kw,
    uint32_t                    sh,
    uint32_t                    sw,
    int32_t                     pad_t,
    int32_t                     pad_l,
    const int8_t               *src,
    int8_t                     *dst,
    const void                 *epi_record)
{
    if (kh == 0u || kw == 0u || sh == 0u || sw == 0u || layer->in_c != layer->out_c) {
        return LITEXNN_ERR_BOUNDS;
    }

    int32_t  in_h  = (int32_t)layer->in_h;
    int32_t  in_w  = (int32_t)layer->in_w;
    uint32_t ch    = (uint32_t)layer->in_c;
    uint32_t out_h = (uint32_t)layer->out_h;
    uint32_t out_w = (uint32_t)layer->out_w;
    int32_t  denom = (int32_t)(kh * kw);

    int has_epi = (epi_record != NULL) ? 1 : 0;
    litexnn_channel_epilogue_t epi = { 0, 0, 0u, { 0u, 0u, 0u } };
    if (has_epi) {
        epi = load_epilogue(epi_record);
    }

    for (uint32_t oh = 0; oh < out_h; ++oh) {
        for (uint32_t ow = 0; ow < out_w; ++ow) {
            int8_t *dst_pix = dst + ((((size_t)oh * out_w) + (size_t)ow) * ch);
            for (uint32_t c = 0; c < ch; ++c) {
                int32_t sum_i32 = 0;
                for (uint32_t r = 0; r < kh; ++r) {
                    int32_t ih = (int32_t)(oh * sh + r) - pad_t;
                    for (uint32_t s = 0; s < kw; ++s) {
                        int32_t iw = (int32_t)(ow * sw + s) - pad_l;
                        int8_t v = (ih < 0 || ih >= in_h || iw < 0 || iw >= in_w)
                            ? layer->in_zp
                            : src[((((size_t)(uint32_t)ih * (size_t)layer->in_w) +
                                    (size_t)(uint32_t)iw) * ch) + c];
                        sum_i32 += (int32_t)v;
                    }
                }

                if (has_epi) {
                    dst_pix[c] = litexnn_requantize_scalar(
                        sum_i32,
                        epi.effective_bias,
                        epi.mult,
                        epi.rshift,
                        layer->out_zp,
                        layer->clamp_min,
                        layer->clamp_max
                    );
                } else {
                    int32_t diff = sum_i32 - (denom * (int32_t)layer->in_zp);
                    int32_t avg  = (diff >= 0)
                        ? ((diff + (denom / 2)) / denom)
                        : ((diff - (denom / 2)) / denom);
                    int32_t y = avg + (int32_t)layer->out_zp;
                    if (y < (int32_t)layer->clamp_min) {
                        y = (int32_t)layer->clamp_min;
                    }
                    if (y > (int32_t)layer->clamp_max) {
                        y = (int32_t)layer->clamp_max;
                    }
                    dst_pix[c] = (int8_t)y;
                }
            }
        }
    }
    return LITEXNN_OK;
}

int litexnn_avgpool2d_nhwc(
    const litexnn_layer_desc_t *layer,
    const int8_t               *src,
    int8_t                     *dst,
    const void                 *epi_record)
{
    if (layer == NULL || src == NULL || dst == NULL) {
        return LITEXNN_ERR_NULL_PTR;
    }
    uint32_t kh = 0u, kw = 0u, sh = 0u, sw = 0u;
    int32_t  pad_t = 0, pad_l = 0;
    unpack_kernel(layer->kernel_packed, &kh, &kw, &sh, &sw);
    unpack_pads_tl(layer->pads_packed, &pad_t, &pad_l);
    return avgpool_common_nhwc(layer, kh, kw, sh, sw, pad_t, pad_l, src, dst, epi_record);
}

int litexnn_global_avgpool2d_nhwc(
    const litexnn_layer_desc_t *layer,
    const int8_t               *src,
    int8_t                     *dst,
    const void                 *epi_record)
{
    if (layer == NULL || src == NULL || dst == NULL) {
        return LITEXNN_ERR_NULL_PTR;
    }
    if (layer->out_h != 1u || layer->out_w != 1u) {
        return LITEXNN_ERR_BOUNDS;
    }
    return avgpool_common_nhwc(
        layer,
        (uint32_t)layer->in_h,
        (uint32_t)layer->in_w,
        1u,
        1u,
        0,
        0,
        src,
        dst,
        epi_record
    );
}

int litexnn_elemwise_add_i8(
    const litexnn_layer_desc_t *layer,
    const int8_t               *src1,
    const int8_t               *src2,
    int8_t                     *dst,
    const void                 *epi_records)
{
    if (layer == NULL || src1 == NULL || src2 == NULL || dst == NULL || epi_records == NULL) {
        return LITEXNN_ERR_NULL_PTR;
    }

    size_t nbytes = (size_t)layer->out_h * (size_t)layer->out_w * (size_t)layer->out_c;
    const uint8_t *epi_bytes = (const uint8_t *)epi_records;
    litexnn_channel_epilogue_t rec0 = load_epilogue(epi_bytes);
    litexnn_channel_epilogue_t rec1 = load_epilogue(epi_bytes + sizeof(litexnn_channel_epilogue_t));

    uint8_t r1 = (rec0.rshift > 62u) ? 0u : rec0.rshift;
    uint8_t r2 = (rec1.rshift > 62u) ? 0u : rec1.rshift;

    for (size_t i = 0; i < nbytes; ++i) {
        int64_t d1 = (int64_t)src1[i] + (int64_t)rec0.effective_bias;
        int64_t d2 = (int64_t)src2[i] + (int64_t)rec1.effective_bias;
        int64_t p1 = (rec0.rshift > 62u) ? 0 : (d1 * (int64_t)rec0.mult);
        int64_t p2 = (rec1.rshift > 62u) ? 0 : (d2 * (int64_t)rec1.mult);
        int64_t s1 = (r1 > 0u) ? ((p1 + ((int64_t)1 << (r1 - 1u))) >> r1) : p1;
        int64_t s2 = (r2 > 0u) ? ((p2 + ((int64_t)1 << (r2 - 1u))) >> r2) : p2;
        int64_t y  = s1 + s2 + (int64_t)layer->out_zp;
        if (y < (int64_t)layer->clamp_min) {
            y = (int64_t)layer->clamp_min;
        }
        if (y > (int64_t)layer->clamp_max) {
            y = (int64_t)layer->clamp_max;
        }
        dst[i] = (int8_t)y;
    }
    return LITEXNN_OK;
}

uint32_t litexnn_argmax_1d_i8(const int8_t *vec, uint32_t len)
{
    if (vec == NULL || len == 0u) {
        return 0u;
    }
    int8_t   best_val = vec[0];
    uint32_t best_idx = 0u;
    for (uint32_t i = 1u; i < len; ++i) {
        if (vec[i] > best_val) {
            best_val = vec[i];
            best_idx = i;
        }
    }
    return best_idx;
}

int litexnn_argmax_i8(const litexnn_layer_desc_t *layer, const int8_t *src, int8_t *dst)
{
    if (layer == NULL || src == NULL || dst == NULL) {
        return LITEXNN_ERR_NULL_PTR;
    }
    if (layer->in_c == 0u) {
        return LITEXNN_ERR_BOUNDS;
    }

    uint32_t m_rows = (uint32_t)layer->in_h * (uint32_t)layer->in_w;
    uint32_t in_c   = (uint32_t)layer->in_c;
    for (uint32_t m = 0; m < m_rows; ++m) {
        uint32_t idx = litexnn_argmax_1d_i8(src + ((size_t)m * in_c), in_c);
        dst[m] = (int8_t)(idx > 127u ? 127u : idx);
    }
    return LITEXNN_OK;
}
