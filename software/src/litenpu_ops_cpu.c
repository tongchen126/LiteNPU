/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * C99 NHWC im2col lowering, padding/compaction, and CPU fallback operators (Unit U6).
 */

#include <stddef.h>

#include "litenpu_runtime_internal.h"

/* Deterministic Q16 exp(-i / 32.0) LUT for i = 1..377 (i = 0 -> 65536, i >= 378 -> 0) */
static const uint16_t k_softmax_exp_lut_tail[377] = {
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

uint32_t litenpu_softmax_exp_q16(int64_t idx)
{
    if (idx <= 0) {
        return 65536u;
    }
    if (idx >= 378) {
        return 0u;
    }
    return (uint32_t)k_softmax_exp_lut_tail[(size_t)(idx - 1)];
}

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

static inline void unpack_kernel_layer(
    const litenpu_layer_desc_t *layer,
    uint32_t                   *kh,
    uint32_t                   *kw,
    uint32_t                   *sh,
    uint32_t                   *sw)
{
    unpack_kernel(layer->kernel_packed, kh, kw, sh, sw);
    if (layer->op_type == (uint8_t)LITENPU_OP_CONV2D ||
        layer->op_type == (uint8_t)LITENPU_OP_DEPTHWISE_CONV2D ||
        layer->op_type == (uint8_t)LITENPU_OP_MAXPOOL2D ||
        layer->op_type == (uint8_t)LITENPU_OP_AVGPOOL2D) {
        uint32_t hi = (uint32_t)layer->reserved1;
        *kh |= ((hi >> 7) & 1u) << 4;
        *kw |= ((hi >> 6) & 1u) << 4;
        *sh |= ((hi >> 5) & 1u) << 4;
        *sw |= ((hi >> 4) & 1u) << 4;
    }
}

static inline uint32_t ops_load_le32(const uint8_t *p)
{
    return (uint32_t)p[0] |
           ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

static inline void ops_store_le32(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static uint64_t ops_udiv64(uint64_t num, uint64_t den)
{
    uint64_t q = 0u;
    uint64_t r = 0u;
    int      i;
    if (den == 0u) {
        return 0u;
    }
    for (i = 63; i >= 0; --i) {
        r = (r << 1) | ((num >> (uint32_t)i) & 1ULL);
        if (r >= den) {
            r -= den;
            q |= (1ULL << (uint32_t)i);
        }
    }
    return q;
}

static inline void unpack_pads_tl(uint32_t pads_packed, int32_t *pad_t, int32_t *pad_l)
{
    *pad_t = (int32_t)((pads_packed >> 24) & 0xFFu);
    *pad_l = (int32_t)((pads_packed >> 16) & 0xFFu);
}

static inline void unpack_pads_4(
    uint32_t  pads_packed,
    uint32_t *pad_t,
    uint32_t *pad_l,
    uint32_t *pad_b,
    uint32_t *pad_r)
{
    *pad_t = (pads_packed >> 24) & 0xFFu;
    *pad_l = (pads_packed >> 16) & 0xFFu;
    *pad_b = (pads_packed >> 8)  & 0xFFu;
    *pad_r = pads_packed         & 0xFFu;
}

static inline uint16_t layer_aux_u16(const litenpu_layer_desc_t *layer)
{
    return (uint16_t)((uint16_t)layer->reserved3 | ((uint16_t)layer->reserved4 << 8));
}

static inline litenpu_channel_epilogue_t load_epilogue(const void *ptr)
{
    litenpu_channel_epilogue_t rec;
    litenpu_memcpy(&rec, ptr, sizeof(rec));
    return rec;
}

static inline int32_t decode_elem(int8_t raw_byte, int is_u8)
{
    return is_u8 ? (int32_t)(uint8_t)raw_byte : (int32_t)raw_byte;
}

static inline uint8_t requantize_to_byte(
    int32_t acc_i32,
    int32_t effective_bias,
    int32_t mult,
    uint8_t rshift,
    int32_t out_zp_val,
    int16_t clamp_min,
    int16_t clamp_max)
{
    int64_t acc    = (int64_t)acc_i32 + (int64_t)effective_bias;
    int64_t prod   = (rshift > 62u) ? 0 : (acc * (int64_t)mult);
    uint8_t sh     = (rshift > 62u) ? 0u : rshift;
    int64_t nudged = (sh > 0u) ? (prod + ((int64_t)1 << (sh - 1u))) : prod;
    int64_t scaled = ((sh > 0u) ? (nudged >> sh) : nudged) + (int64_t)out_zp_val;
    if (scaled < (int64_t)clamp_min) {
        scaled = (int64_t)clamp_min;
    }
    if (scaled > (int64_t)clamp_max) {
        scaled = (int64_t)clamp_max;
    }
    return (uint8_t)(int32_t)scaled;
}

/* 1. 2D Padding & NHWC im2col Lowering --------------------------------------------------------- */

int litenpu_pad_2d_ex(
    uint32_t      m_rows,
    uint32_t      k_cols,
    uint32_t      src_row_stride,
    uint32_t      m_padded,
    uint32_t      k_padded,
    uint8_t       pad_byte,
    const int8_t *src,
    int8_t       *dst)
{
    if (src == NULL || dst == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (m_padded < m_rows || k_padded < k_cols) {
        return LITENPU_ERR_BOUNDS;
    }

    uint32_t eff_src_stride = (src_row_stride == 0u) ? k_cols : src_row_stride;
    uint32_t k_tail         = k_padded - k_cols;

    for (uint32_t m = 0; m < m_rows; ++m) {
        int8_t       *dst_row = dst + ((size_t)m * k_padded);
        const int8_t *src_row = src + ((size_t)m * eff_src_stride);
        if (k_cols > 0u) {
            litenpu_memcpy(dst_row, src_row, (size_t)k_cols);
        }
        if (k_tail > 0u) {
            litenpu_memset(dst_row + k_cols, (int)pad_byte, (size_t)k_tail);
        }
    }

    if (m_padded > m_rows && k_padded > 0u) {
        litenpu_memset(
            dst + ((size_t)m_rows * k_padded),
            (int)pad_byte,
            (size_t)(m_padded - m_rows) * (size_t)k_padded
        );
    }
    return LITENPU_OK;
}

int litenpu_pad_2d(
    uint32_t      m_rows,
    uint32_t      k_cols,
    uint32_t      m_padded,
    uint32_t      k_padded,
    const int8_t *src,
    int8_t       *dst)
{
    return litenpu_pad_2d_ex(m_rows, k_cols, k_cols, m_padded, k_padded, 0u, src, dst);
}

int litenpu_im2col_nhwc_ex(
    const litenpu_layer_desc_t *layer,
    const int8_t               *src,
    uint32_t                    src_c_stride,
    uint32_t                    group_idx,
    uint32_t                    num_groups,
    int8_t                     *dst)
{
    if (layer == NULL || src == NULL || dst == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }

    uint32_t kh = 0u, kw = 0u, sh = 0u, sw = 0u;
    unpack_kernel_layer(layer, &kh, &kw, &sh, &sw);
    if (kh == 0u || kw == 0u || sh == 0u || sw == 0u) {
        return LITENPU_ERR_BOUNDS;
    }

    uint32_t groups = (num_groups == 0u) ? 1u : num_groups;
    if (group_idx >= groups || layer->in_c == 0u || (layer->in_c % groups) != 0u) {
        return LITENPU_ERR_BOUNDS;
    }

    uint32_t dh = (uint32_t)((layer->reserved0 >> 4) & 0x0Fu);
    uint32_t dw = (uint32_t)(layer->reserved0 & 0x0Fu);
    if (dh == 0u) {
        dh = 1u;
    }
    if (dw == 0u) {
        dw = 1u;
    }

    uint32_t eff_c_stride = (src_c_stride == 0u) ? (uint32_t)layer->in_c : src_c_stride;
    uint32_t c_in_g       = (uint32_t)layer->in_c / groups;
    uint32_t c_grp_off    = group_idx * c_in_g;
    uint8_t  zp_byte      = (uint8_t)layer->in_zp;
    uint8_t  k_pad_byte   = (((layer->flags & (LITENPU_LAYER_FLAG_ASYM_WEIGHT_ZP |
                                               LITENPU_LAYER_FLAG_GROUP_QUANT)) != 0u) ||
                             (layer->in_dtype == (uint8_t)LITENPU_DTYPE_UINT8))
                            ? zp_byte
                            : 0u;

    /* Fast path for 1x1 stride=1 unpadded Conv2D needing only row/channel alignment padding */
    if (kh == 1u && kw == 1u && sh == 1u && sw == 1u && dh == 1u && dw == 1u &&
        layer->pads_packed == 0u &&
        layer->out_h == layer->in_h && layer->out_w == layer->in_w) {
        uint32_t m_rows = (uint32_t)layer->out_h * (uint32_t)layer->out_w;
        return litenpu_pad_2d_ex(
            m_rows,
            c_in_g,
            eff_c_stride,
            layer->m_padded,
            layer->k_padded,
            k_pad_byte,
            src + c_grp_off,
            dst
        );
    }

    int32_t pad_t = 0, pad_l = 0;
    unpack_pads_tl(layer->pads_packed, &pad_t, &pad_l);

    int32_t  in_h     = (int32_t)layer->in_h;
    int32_t  in_w     = (int32_t)layer->in_w;
    uint32_t out_h    = (uint32_t)layer->out_h;
    uint32_t out_w    = (uint32_t)layer->out_w;
    uint32_t m_rows   = out_h * out_w;
    uint32_t k_cols   = kh * kw * c_in_g;
    uint32_t m_padded = (uint32_t)layer->m_padded;
    uint32_t k_padded = (uint32_t)layer->k_padded;

    if (m_padded < m_rows || k_padded < k_cols) {
        return LITENPU_ERR_BOUNDS;
    }

    uint32_t k_tail         = k_padded - k_cols;
    size_t   kw_in_c        = (size_t)kw * (size_t)c_in_g;
    size_t   src_row_stride = (size_t)layer->in_w * (size_t)eff_c_stride;
    int      contig_pix     = (dh == 1u && dw == 1u && groups == 1u && eff_c_stride == c_in_g) ? 1 : 0;

    for (uint32_t oh = 0; oh < out_h; ++oh) {
        int32_t ih0     = (int32_t)(oh * sh) - pad_t;
        int32_t ih_last = ih0 + (int32_t)((kh - 1u) * dh);
        int     oh_in   = (ih0 >= 0) && (ih_last < in_h);

        for (uint32_t ow = 0; ow < out_w; ++ow) {
            uint32_t m       = oh * out_w + ow;
            int8_t  *dst_row = dst + ((size_t)m * k_padded);
            int32_t  iw0     = (int32_t)(ow * sw) - pad_l;
            int32_t  iw_last = iw0 + (int32_t)((kw - 1u) * dw);

            if (contig_pix && oh_in && iw0 >= 0 && iw_last < in_w) {
                const int8_t *src_base = src +
                    ((size_t)(uint32_t)ih0 * src_row_stride) +
                    ((size_t)(uint32_t)iw0 * (size_t)c_in_g);
                for (uint32_t r = 0; r < kh; ++r) {
                    litenpu_memcpy(
                        dst_row + ((size_t)r * kw_in_c),
                        src_base + ((size_t)r * src_row_stride),
                        kw_in_c
                    );
                }
            } else {
                size_t col_off = 0u;
                for (uint32_t r = 0; r < kh; ++r) {
                    int32_t ih = ih0 + (int32_t)(r * dh);
                    if (ih < 0 || ih >= in_h) {
                        litenpu_memset(dst_row + col_off, (int)zp_byte, kw_in_c);
                        col_off += kw_in_c;
                    } else {
                        const int8_t *src_h = src + ((size_t)(uint32_t)ih * src_row_stride) + c_grp_off;
                        for (uint32_t s = 0; s < kw; ++s) {
                            int32_t iw = iw0 + (int32_t)(s * dw);
                            if (iw < 0 || iw >= in_w) {
                                if (c_in_g == 1u) {
                                    dst_row[col_off] = (int8_t)zp_byte;
                                } else {
                                    litenpu_memset(dst_row + col_off, (int)zp_byte, (size_t)c_in_g);
                                }
                            } else {
                                const int8_t *pix = src_h + ((size_t)(uint32_t)iw * (size_t)eff_c_stride);
                                if (c_in_g == 1u) {
                                    dst_row[col_off] = pix[0];
                                } else {
                                    litenpu_memcpy(dst_row + col_off, pix, (size_t)c_in_g);
                                }
                            }
                            col_off += (size_t)c_in_g;
                        }
                    }
                }
            }

            if (k_tail > 0u) {
                litenpu_memset(dst_row + k_cols, (int)k_pad_byte, (size_t)k_tail);
            }
        }
    }

    if (m_padded > m_rows && k_padded > 0u) {
        litenpu_memset(
            dst + ((size_t)m_rows * k_padded),
            (int)k_pad_byte,
            (size_t)(m_padded - m_rows) * (size_t)k_padded
        );
    }
    return LITENPU_OK;
}

int litenpu_im2col_nhwc(const litenpu_layer_desc_t *layer, const int8_t *src, int8_t *dst)
{
    if (layer == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    return litenpu_im2col_nhwc_ex(layer, src, layer->in_c, 0u, 1u, dst);
}

void litenpu_compact_rows_inplace(
    int8_t  *buf,
    uint32_t m_rows,
    uint32_t src_stride,
    uint32_t dst_stride)
{
    if (buf == NULL || dst_stride >= src_stride || dst_stride == 0u) {
        return;
    }
    for (uint32_t m = 1u; m < m_rows; ++m) {
        litenpu_memmove(
            buf + ((size_t)m * dst_stride),
            buf + ((size_t)m * src_stride),
            (size_t)dst_stride
        );
    }
}

/* 2. Pooling Operators (`INT8` & `UINT8`, Stride-Aware) ---------------------------------------- */

int litenpu_maxpool2d_nhwc_ex(
    const litenpu_layer_desc_t *layer,
    uint32_t                    src_c_stride,
    const int8_t               *src,
    int8_t                     *dst,
    const void                 *epi_record)
{
    if (layer == NULL || src == NULL || dst == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }

    uint32_t kh = 0u, kw = 0u, sh = 0u, sw = 0u;
    unpack_kernel_layer(layer, &kh, &kw, &sh, &sw);
    if (kh == 0u || kw == 0u || sh == 0u || sw == 0u || layer->in_c != layer->out_c) {
        return LITENPU_ERR_BOUNDS;
    }

    uint32_t dh = (uint32_t)((layer->reserved0 >> 4) & 0x0Fu);
    uint32_t dw = (uint32_t)(layer->reserved0 & 0x0Fu);
    if (dh == 0u) {
        dh = 1u;
    }
    if (dw == 0u) {
        dw = 1u;
    }

    int32_t  pad_t = 0, pad_l = 0;
    unpack_pads_tl(layer->pads_packed, &pad_t, &pad_l);

    int32_t  in_h     = (int32_t)layer->in_h;
    int32_t  in_w     = (int32_t)layer->in_w;
    uint32_t ch       = (uint32_t)layer->in_c;
    uint32_t out_h    = (uint32_t)layer->out_h;
    uint32_t out_w    = (uint32_t)layer->out_w;
    uint32_t in_s     = (src_c_stride == 0u) ? ch : src_c_stride;
    uint32_t dst_base = ((layer->flags & LITENPU_LAYER_FLAG_STRIDED_OUT) != 0u && layer->n_padded >= ch)
                        ? (uint32_t)layer->n_padded
                        : ch;
    uint32_t dst_s    = ((layer->flags & LITENPU_LAYER_FLAG_PAD64_OUT) != 0u)
                        ? rt_anti_conflict_stride(dst_base)
                        : dst_base;

    int     in_is_u8  = (layer->in_dtype == (uint8_t)LITENPU_DTYPE_UINT8) ? 1 : 0;
    int     out_is_u8 = ((layer->flags & LITENPU_LAYER_FLAG_FUSED_LUT) != 0u)
                        ? (((layer->reserved5 & LITENPU_SUBFLAG_PRE_LUT_UINT8) != 0u) ? 1 : 0)
                        : (((layer->out_dtype & 0xFFu) == (uint16_t)LITENPU_DTYPE_UINT8) ? 1 : 0);
    int32_t in_zp_v   = in_is_u8  ? (int32_t)(uint8_t)layer->in_zp  : (int32_t)layer->in_zp;
    int32_t out_zp_v  = out_is_u8 ? (int32_t)(uint8_t)layer->out_zp : (int32_t)layer->out_zp;
    int32_t min_init  = in_is_u8  ? 0 : -128;

    int do_rescale = 0;
    litenpu_channel_epilogue_t epi = { 0, 0, 0u, 0, { 0u, 0u } };
    uint8_t r1_lo = (uint8_t)(layer->reserved1 & 0x0Fu);
    if ((r1_lo != 0u ||
         (layer->reserved0 == 1u && r1_lo == 0u) ||
         in_zp_v != out_zp_v ||
         in_is_u8 != out_is_u8) && epi_record != NULL) {
        epi = load_epilogue(epi_record);
        if (epi.mult != 0) {
            do_rescale = 1;
        }
    }

    for (uint32_t oh = 0; oh < out_h; ++oh) {
        for (uint32_t ow = 0; ow < out_w; ++ow) {
            uint8_t *dst_pix = (uint8_t *)dst + ((((size_t)oh * out_w) + (size_t)ow) * dst_s);
            for (uint32_t c = 0; c < ch; ++c) {
                int32_t max_val = min_init;
                for (uint32_t r = 0; r < kh; ++r) {
                    int32_t ih = (int32_t)(oh * sh + r * dh) - pad_t;
                    for (uint32_t s = 0; s < kw; ++s) {
                        int32_t iw = (int32_t)(ow * sw + s * dw) - pad_l;
                        int32_t v;
                        if (ih < 0 || ih >= in_h || iw < 0 || iw >= in_w) {
                            v = min_init;
                        } else {
                            int8_t raw = src[((((size_t)(uint32_t)ih * (size_t)layer->in_w) +
                                               (size_t)(uint32_t)iw) * in_s) + c];
                            v = decode_elem(raw, in_is_u8);
                        }
                        if (v > max_val) {
                            max_val = v;
                        }
                    }
                }

                if (do_rescale) {
                    dst_pix[c] = requantize_to_byte(
                        max_val,
                        epi.effective_bias,
                        epi.mult,
                        epi.rshift,
                        out_zp_v,
                        layer->clamp_min,
                        layer->clamp_max
                    );
                } else {
                    int32_t clamped = max_val;
                    if (clamped < (int32_t)layer->clamp_min) {
                        clamped = (int32_t)layer->clamp_min;
                    }
                    if (clamped > (int32_t)layer->clamp_max) {
                        clamped = (int32_t)layer->clamp_max;
                    }
                    dst_pix[c] = (uint8_t)clamped;
                }
            }
        }
    }
    return LITENPU_OK;
}

int litenpu_maxpool2d_nhwc(
    const litenpu_layer_desc_t *layer,
    const int8_t               *src,
    int8_t                     *dst,
    const void                 *epi_record)
{
    if (layer == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    return litenpu_maxpool2d_nhwc_ex(layer, layer->in_c, src, dst, epi_record);
}

static int avgpool_common_nhwc_ex(
    const litenpu_layer_desc_t *layer,
    uint32_t                    src_c_stride,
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
        return LITENPU_ERR_BOUNDS;
    }

    int32_t  in_h     = (int32_t)layer->in_h;
    int32_t  in_w     = (int32_t)layer->in_w;
    uint32_t ch       = (uint32_t)layer->in_c;
    uint32_t out_h    = (uint32_t)layer->out_h;
    uint32_t out_w    = (uint32_t)layer->out_w;
    uint32_t in_s     = (src_c_stride == 0u) ? ch : src_c_stride;
    uint32_t dst_base = ((layer->flags & LITENPU_LAYER_FLAG_STRIDED_OUT) != 0u && layer->n_padded >= ch)
                        ? (uint32_t)layer->n_padded
                        : ch;
    uint32_t dst_s    = ((layer->flags & LITENPU_LAYER_FLAG_PAD64_OUT) != 0u)
                        ? rt_anti_conflict_stride(dst_base)
                        : dst_base;
    int32_t  denom    = (int32_t)(kh * kw);

    int     in_is_u8  = (layer->in_dtype == (uint8_t)LITENPU_DTYPE_UINT8) ? 1 : 0;
    int     out_is_u8 = ((layer->flags & LITENPU_LAYER_FLAG_FUSED_LUT) != 0u)
                        ? (((layer->reserved5 & LITENPU_SUBFLAG_PRE_LUT_UINT8) != 0u) ? 1 : 0)
                        : (((layer->out_dtype & 0xFFu) == (uint16_t)LITENPU_DTYPE_UINT8) ? 1 : 0);
    int32_t in_zp_v   = in_is_u8  ? (int32_t)(uint8_t)layer->in_zp  : (int32_t)layer->in_zp;
    int32_t out_zp_v  = out_is_u8 ? (int32_t)(uint8_t)layer->out_zp : (int32_t)layer->out_zp;
    int     excl_pad  = ((layer->reserved5 & LITENPU_SUBFLAG_POOL_EXCLUDE_PAD) != 0u) ? 1 : 0;

    int has_epi = (epi_record != NULL) ? 1 : 0;
    litenpu_channel_epilogue_t epi = { 0, 0, 0u, 0, { 0u, 0u } };
    if (has_epi) {
        epi = load_epilogue(epi_record);
    }

    for (uint32_t oh = 0; oh < out_h; ++oh) {
        for (uint32_t ow = 0; ow < out_w; ++ow) {
            uint8_t *dst_pix = (uint8_t *)dst + ((((size_t)oh * out_w) + (size_t)ow) * dst_s);
            for (uint32_t c = 0; c < ch; ++c) {
                int32_t sum_i32   = 0;
                int32_t valid_cnt = 0;
                for (uint32_t r = 0; r < kh; ++r) {
                    int32_t ih = (int32_t)(oh * sh + r) - pad_t;
                    for (uint32_t s = 0; s < kw; ++s) {
                        int32_t iw = (int32_t)(ow * sw + s) - pad_l;
                        if (ih < 0 || ih >= in_h || iw < 0 || iw >= in_w) {
                            if (!excl_pad) {
                                sum_i32 += in_zp_v;
                                valid_cnt += 1;
                            }
                        } else {
                            int8_t raw = src[((((size_t)(uint32_t)ih * (size_t)layer->in_w) +
                                               (size_t)(uint32_t)iw) * in_s) + c];
                            sum_i32 += decode_elem(raw, in_is_u8);
                            valid_cnt += 1;
                        }
                    }
                }

                if (has_epi && (!excl_pad || valid_cnt == denom)) {
                    dst_pix[c] = requantize_to_byte(
                        sum_i32,
                        epi.effective_bias,
                        epi.mult,
                        epi.rshift,
                        out_zp_v,
                        layer->clamp_min,
                        layer->clamp_max
                    );
                } else {
                    int32_t eff_den = (valid_cnt > 0) ? valid_cnt : 1;
                    int32_t diff    = sum_i32 - (eff_den * in_zp_v);
                    /* Scale `(diff * denom) / eff_den` into epilogue when `has_epi` and border `valid_cnt < denom` */
                    if (has_epi) {
                        int64_t num_scaled = (int64_t)diff * (int64_t)denom;
                        int32_t adj_diff = (num_scaled >= 0)
                            ? (int32_t)((num_scaled + (eff_den / 2)) / eff_den)
                            : (int32_t)-(((-num_scaled) + (eff_den / 2)) / eff_den);
                        dst_pix[c] = requantize_to_byte(
                            adj_diff - epi.effective_bias,
                            epi.effective_bias,
                            epi.mult,
                            epi.rshift,
                            out_zp_v,
                            layer->clamp_min,
                            layer->clamp_max
                        );
                    } else {
                        int32_t avg = (diff >= 0)
                            ? ((diff + (eff_den / 2)) / eff_den)
                            : -(((-diff) + (eff_den / 2)) / eff_den);
                        int32_t y = avg + out_zp_v;
                        if (y < (int32_t)layer->clamp_min) {
                            y = (int32_t)layer->clamp_min;
                        }
                        if (y > (int32_t)layer->clamp_max) {
                            y = (int32_t)layer->clamp_max;
                        }
                        dst_pix[c] = (uint8_t)y;
                    }
                }
            }
        }
    }
    return LITENPU_OK;
}

int litenpu_avgpool2d_nhwc_ex(
    const litenpu_layer_desc_t *layer,
    uint32_t                    src_c_stride,
    const int8_t               *src,
    int8_t                     *dst,
    const void                 *epi_record)
{
    if (layer == NULL || src == NULL || dst == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    uint32_t kh = 0u, kw = 0u, sh = 0u, sw = 0u;
    int32_t  pad_t = 0, pad_l = 0;
    unpack_kernel_layer(layer, &kh, &kw, &sh, &sw);
    unpack_pads_tl(layer->pads_packed, &pad_t, &pad_l);
    return avgpool_common_nhwc_ex(layer, src_c_stride, kh, kw, sh, sw, pad_t, pad_l, src, dst, epi_record);
}

int litenpu_avgpool2d_nhwc(
    const litenpu_layer_desc_t *layer,
    const int8_t               *src,
    int8_t                     *dst,
    const void                 *epi_record)
{
    if (layer == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    return litenpu_avgpool2d_nhwc_ex(layer, layer->in_c, src, dst, epi_record);
}

int litenpu_global_avgpool2d_nhwc_ex(
    const litenpu_layer_desc_t *layer,
    uint32_t                    src_c_stride,
    const int8_t               *src,
    int8_t                     *dst,
    const void                 *epi_record)
{
    if (layer == NULL || src == NULL || dst == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (layer->out_h != 1u || layer->out_w != 1u) {
        return LITENPU_ERR_BOUNDS;
    }
    return avgpool_common_nhwc_ex(
        layer,
        src_c_stride,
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

int litenpu_global_avgpool2d_nhwc(
    const litenpu_layer_desc_t *layer,
    const int8_t               *src,
    int8_t                     *dst,
    const void                 *epi_record)
{
    if (layer == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    return litenpu_global_avgpool2d_nhwc_ex(layer, layer->in_c, src, dst, epi_record);
}

/* 3. Pointwise Add / Mul / LUT Operators ------------------------------------------------------- */

int litenpu_elemwise_add_ex(
    const litenpu_layer_desc_t *layer,
    uint32_t                    src1_c_stride,
    uint32_t                    src2_c_stride,
    uint32_t                    dst_c_stride,
    const int8_t               *src1,
    const int8_t               *src2,
    int8_t                     *dst,
    const void                 *epi_records,
    const uint8_t              *lut256)
{
    if (layer == NULL || src1 == NULL || src2 == NULL || dst == NULL || epi_records == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }

    uint32_t m_rows    = (uint32_t)layer->out_h * (uint32_t)layer->out_w;
    uint32_t out_c     = (uint32_t)layer->out_c;
    uint32_t s1_stride = (src1_c_stride == 0u) ? out_c : src1_c_stride;
    uint32_t s2_stride = (src2_c_stride == 0u) ? out_c : src2_c_stride;
    uint32_t d_stride  = (dst_c_stride  == 0u) ? out_c : dst_c_stride;

    int bcast_in2  = ((layer->flags & LITENPU_LAYER_FLAG_BROADCAST_IN2) != 0u) ? 1 : 0;
    int fused_lut  = (((layer->flags & LITENPU_LAYER_FLAG_FUSED_LUT) != 0u) && (lut256 != NULL)) ? 1 : 0;
    int in1_is_u8  = (layer->in_dtype == (uint8_t)LITENPU_DTYPE_UINT8) ? 1 : 0;
    int in2_is_u8  = (((layer->reserved5 & LITENPU_SUBFLAG_IN2_UINT8) != 0u) ||
                      (layer->w_dtype == (uint8_t)LITENPU_DTYPE_UINT8)) ? 1 : 0;
    int pre_lut_u8 = fused_lut
        ? (((layer->reserved5 & LITENPU_SUBFLAG_PRE_LUT_UINT8) != 0u) ? 1 : 0)
        : (((layer->out_dtype & 0xFFu) == (uint16_t)LITENPU_DTYPE_UINT8) ? 1 : 0);

    const uint8_t *epi_bytes = (const uint8_t *)epi_records;
    litenpu_channel_epilogue_t rec0 = load_epilogue(epi_bytes);
    litenpu_channel_epilogue_t rec1 = load_epilogue(epi_bytes + sizeof(litenpu_channel_epilogue_t));

    uint8_t r1     = (rec0.rshift > 62u) ? 0u : rec0.rshift;
    uint8_t r2     = (rec1.rshift > 62u) ? 0u : rec1.rshift;
    int8_t  zp_s8  = (int8_t)(pre_lut_u8 ? ((uint8_t)layer->out_zp ^ 0x80u) : (uint8_t)layer->out_zp);
    int32_t cmin_s = pre_lut_u8 ? ((int32_t)layer->clamp_min - 128) : (int32_t)layer->clamp_min;
    int32_t cmax_s = pre_lut_u8 ? ((int32_t)layer->clamp_max - 128) : (int32_t)layer->clamp_max;

    for (uint32_t m = 0; m < m_rows; ++m) {
        const uint8_t *row1 = (const uint8_t *)src1 + ((size_t)m * s1_stride);
        const uint8_t *row2 = (const uint8_t *)src2 + (bcast_in2 ? 0u : ((size_t)m * s2_stride));
        uint8_t       *drow = (uint8_t *)dst + ((size_t)m * d_stride);

        for (uint32_t c = 0; c < out_c; ++c) {
            int8_t  a1 = (int8_t)(in1_is_u8 ? (uint8_t)(row1[c] ^ 0x80u) : row1[c]);
            int8_t  a2 = (int8_t)(in2_is_u8 ? (uint8_t)(row2[c] ^ 0x80u) : row2[c]);
            int64_t d1 = (int64_t)a1 + (int64_t)rec0.effective_bias;
            int64_t d2 = (int64_t)a2 + (int64_t)rec1.effective_bias;
            int64_t p1 = (rec0.rshift > 62u) ? 0 : (d1 * (int64_t)rec0.mult);
            int64_t p2 = (rec1.rshift > 62u) ? 0 : (d2 * (int64_t)rec1.mult);
            int64_t sh1 = (r1 > 0u) ? ((p1 + ((int64_t)1 << (r1 - 1u))) >> r1) : p1;
            int64_t sh2 = (r2 > 0u) ? ((p2 + ((int64_t)1 << (r2 - 1u))) >> r2) : p2;
            int64_t y_s = sh1 + sh2 + (int64_t)zp_s8;
            if (y_s < (int64_t)cmin_s) {
                y_s = (int64_t)cmin_s;
            }
            if (y_s > (int64_t)cmax_s) {
                y_s = (int64_t)cmax_s;
            }
            uint8_t pre_b = pre_lut_u8 ? (uint8_t)((uint8_t)(int8_t)y_s ^ 0x80u) : (uint8_t)(int8_t)y_s;
            drow[c] = fused_lut ? lut256[pre_b] : pre_b;
        }
    }
    return LITENPU_OK;
}

int litenpu_elemwise_add_i8(
    const litenpu_layer_desc_t *layer,
    const int8_t               *src1,
    const int8_t               *src2,
    int8_t                     *dst,
    const void                 *epi_records)
{
    if (layer == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    return litenpu_elemwise_add_ex(
        layer,
        layer->out_c,
        layer->out_c,
        layer->out_c,
        src1,
        src2,
        dst,
        epi_records,
        NULL
    );
}

int litenpu_elemwise_mul_ex(
    const litenpu_layer_desc_t *layer,
    uint32_t                    src1_c_stride,
    uint32_t                    src2_c_stride,
    uint32_t                    dst_c_stride,
    const int8_t               *src1,
    const int8_t               *src2,
    int8_t                     *dst,
    const void                 *epi_record,
    const uint8_t              *lut256)
{
    if (layer == NULL || src1 == NULL || src2 == NULL || dst == NULL || epi_record == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }

    uint32_t m_rows    = (uint32_t)layer->out_h * (uint32_t)layer->out_w;
    uint32_t out_c     = (uint32_t)layer->out_c;
    uint32_t s1_stride = (src1_c_stride == 0u) ? out_c : src1_c_stride;
    uint32_t s2_stride = (src2_c_stride == 0u) ? out_c : src2_c_stride;
    uint32_t d_stride  = (dst_c_stride  == 0u) ? out_c : dst_c_stride;

    int bcast_in2  = ((layer->flags & LITENPU_LAYER_FLAG_BROADCAST_IN2) != 0u) ? 1 : 0;
    int fused_lut  = (((layer->flags & LITENPU_LAYER_FLAG_FUSED_LUT) != 0u) && (lut256 != NULL)) ? 1 : 0;
    int in1_is_u8  = (layer->in_dtype == (uint8_t)LITENPU_DTYPE_UINT8) ? 1 : 0;
    int in2_is_u8  = (((layer->reserved5 & LITENPU_SUBFLAG_IN2_UINT8) != 0u) ||
                      (layer->w_dtype == (uint8_t)LITENPU_DTYPE_UINT8)) ? 1 : 0;
    int pre_lut_u8 = fused_lut
        ? (((layer->reserved5 & LITENPU_SUBFLAG_PRE_LUT_UINT8) != 0u) ? 1 : 0)
        : (((layer->out_dtype & 0xFFu) == (uint16_t)LITENPU_DTYPE_UINT8) ? 1 : 0);

    litenpu_channel_epilogue_t rec0 = load_epilogue(epi_record);
    int32_t zp1_v  = in1_is_u8 ? (int32_t)(uint8_t)layer->in_zp     : (int32_t)layer->in_zp;
    int32_t zp2_v  = in2_is_u8 ? (int32_t)(uint8_t)layer->reserved2 : (int32_t)(int8_t)layer->reserved2;
    int8_t  zp_s8  = (int8_t)(pre_lut_u8 ? ((uint8_t)layer->out_zp ^ 0x80u) : (uint8_t)layer->out_zp);
    int16_t cmin_s = (int16_t)(pre_lut_u8 ? ((int32_t)layer->clamp_min - 128) : (int32_t)layer->clamp_min);
    int16_t cmax_s = (int16_t)(pre_lut_u8 ? ((int32_t)layer->clamp_max - 128) : (int32_t)layer->clamp_max);

    for (uint32_t m = 0; m < m_rows; ++m) {
        const int8_t *row1 = src1 + ((size_t)m * s1_stride);
        const int8_t *row2 = src2 + (bcast_in2 ? 0u : ((size_t)m * s2_stride));
        uint8_t      *drow = (uint8_t *)dst + ((size_t)m * d_stride);

        for (uint32_t c = 0; c < out_c; ++c) {
            int32_t x1_v = decode_elem(row1[c], in1_is_u8);
            int32_t x2_v = decode_elem(row2[c], in2_is_u8);
            int32_t prod = (x1_v - zp1_v) * (x2_v - zp2_v);
            int8_t  q_s8 = litenpu_requantize_scalar(
                prod,
                rec0.effective_bias,
                rec0.mult,
                rec0.rshift,
                zp_s8,
                cmin_s,
                cmax_s
            );
            uint8_t pre_b = pre_lut_u8 ? (uint8_t)((uint8_t)q_s8 ^ 0x80u) : (uint8_t)q_s8;
            drow[c] = fused_lut ? lut256[pre_b] : pre_b;
        }
    }
    return LITENPU_OK;
}

int litenpu_lut_act_ex(
    const litenpu_layer_desc_t *layer,
    uint32_t                    src_c_stride,
    uint32_t                    dst_c_stride,
    const int8_t               *src,
    int8_t                     *dst,
    const uint8_t              *lut256)
{
    if (layer == NULL || src == NULL || dst == NULL || lut256 == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }

    uint32_t m_rows   = (uint32_t)layer->out_h * (uint32_t)layer->out_w;
    uint32_t out_c    = (uint32_t)layer->out_c;
    uint32_t s_stride = (src_c_stride == 0u) ? out_c : src_c_stride;
    uint32_t d_stride = (dst_c_stride == 0u) ? out_c : dst_c_stride;

    for (uint32_t m = 0; m < m_rows; ++m) {
        const uint8_t *srow = (const uint8_t *)src + ((size_t)m * s_stride);
        uint8_t       *drow = (uint8_t *)dst + ((size_t)m * d_stride);
        for (uint32_t c = 0; c < out_c; ++c) {
            drow[c] = lut256[srow[c]];
        }
    }
    return LITENPU_OK;
}

/* 4. Tensor Manipulation Operators (`Concat`, `Slice`, `Pad`, `ResizeNearest`) ----------------- */

int litenpu_concat_ex(
    const litenpu_layer_desc_t *layer,
    uint32_t                    src_c_stride,
    uint32_t                    dst_c_stride,
    const int8_t               *src,
    int8_t                     *dst,
    const uint8_t              *lut256)
{
    if (layer == NULL || src == NULL || dst == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }

    uint32_t in_h   = (uint32_t)layer->in_h;
    uint32_t in_w   = (uint32_t)layer->in_w;
    uint32_t in_c   = (uint32_t)layer->in_c;
    uint32_t out_h  = (uint32_t)layer->out_h;
    uint32_t out_w  = (uint32_t)layer->out_w;
    uint32_t out_c  = (uint32_t)layer->out_c;
    uint32_t s_str  = (src_c_stride == 0u) ? in_c  : src_c_stride;
    uint32_t d_str  = (dst_c_stride == 0u) ? out_c : dst_c_stride;
    uint32_t offset = (uint32_t)layer_aux_u16(layer);
    int      use_lut = (((layer->flags & LITENPU_LAYER_FLAG_FUSED_LUT) != 0u) && (lut256 != NULL)) ? 1 : 0;

    if ((layer->reserved5 & LITENPU_SUBFLAG_AXIS_H) != 0u) {
        if (in_w != out_w || in_c != out_c || (offset + in_h) > out_h) {
            return LITENPU_ERR_BOUNDS;
        }
        uint32_t m_rows  = in_h * in_w;
        uint32_t row_off = offset * out_w;
        for (uint32_t m = 0; m < m_rows; ++m) {
            const uint8_t *srow = (const uint8_t *)src + ((size_t)m * s_str);
            uint8_t       *drow = (uint8_t *)dst + ((size_t)(row_off + m) * d_str);
            if (use_lut) {
                for (uint32_t c = 0; c < in_c; ++c) {
                    drow[c] = lut256[srow[c]];
                }
            } else {
                litenpu_memmove(drow, srow, (size_t)in_c);
            }
        }
    } else if ((layer->reserved5 & LITENPU_SUBFLAG_AXIS_W) != 0u) {
        if (in_h != out_h || in_c != out_c || (offset + in_w) > out_w) {
            return LITENPU_ERR_BOUNDS;
        }
        for (uint32_t h = 0; h < in_h; ++h) {
            for (uint32_t w = 0; w < in_w; ++w) {
                const uint8_t *srow = (const uint8_t *)src + (((size_t)h * in_w + w) * s_str);
                uint8_t       *drow = (uint8_t *)dst + (((size_t)h * out_w + offset + w) * d_str);
                if (use_lut) {
                    for (uint32_t c = 0; c < in_c; ++c) {
                        drow[c] = lut256[srow[c]];
                    }
                } else {
                    litenpu_memmove(drow, srow, (size_t)in_c);
                }
            }
        }
    } else {
        if (in_h != out_h || in_w != out_w || (offset + in_c) > out_c) {
            return LITENPU_ERR_BOUNDS;
        }
        uint32_t m_rows = out_h * out_w;
        for (uint32_t m = 0; m < m_rows; ++m) {
            const uint8_t *srow = (const uint8_t *)src + ((size_t)m * s_str);
            uint8_t       *drow = (uint8_t *)dst + ((size_t)m * d_str) + offset;
            if (use_lut) {
                for (uint32_t c = 0; c < in_c; ++c) {
                    drow[c] = lut256[srow[c]];
                }
            } else {
                litenpu_memmove(drow, srow, (size_t)in_c);
            }
        }
    }
    return LITENPU_OK;
}

int litenpu_slice_ex(
    const litenpu_layer_desc_t *layer,
    uint32_t                    src_c_stride,
    uint32_t                    dst_c_stride,
    const int8_t               *src,
    int8_t                     *dst)
{
    if (layer == NULL || src == NULL || dst == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }

    uint32_t in_h  = (uint32_t)layer->in_h;
    uint32_t in_w  = (uint32_t)layer->in_w;
    uint32_t in_c  = (uint32_t)layer->in_c;
    uint32_t out_h = (uint32_t)layer->out_h;
    uint32_t out_w = (uint32_t)layer->out_w;
    uint32_t out_c = (uint32_t)layer->out_c;
    uint32_t s_str = (src_c_stride == 0u) ? in_c  : src_c_stride;
    uint32_t d_str = (dst_c_stride == 0u) ? out_c : dst_c_stride;

    uint32_t start_h = ((layer->pads_packed >> 24) & 0xFFu) |
                       (((layer->pads_packed >> 8) & 0xFFu) << 8);
    uint32_t start_w = ((layer->pads_packed >> 16) & 0xFFu) |
                       ((layer->pads_packed & 0xFFu) << 8);
    uint32_t start_c = (uint32_t)layer_aux_u16(layer);

    uint32_t step_h = (uint32_t)((layer->kernel_packed >> 12) & 0x0Fu);
    uint32_t step_w = (uint32_t)((layer->kernel_packed >> 8)  & 0x0Fu);
    uint32_t step_c = (uint32_t)((layer->kernel_packed >> 4)  & 0x0Fu);
    if (step_h == 0u) {
        step_h = 1u;
    }
    if (step_w == 0u) {
        step_w = 1u;
    }
    if (step_c == 0u) {
        step_c = 1u;
    }

    for (uint32_t oh = 0; oh < out_h; ++oh) {
        uint32_t ih = start_h + oh * step_h;
        if (ih >= in_h) {
            return LITENPU_ERR_BOUNDS;
        }
        for (uint32_t ow = 0; ow < out_w; ++ow) {
            uint32_t iw = start_w + ow * step_w;
            if (iw >= in_w) {
                return LITENPU_ERR_BOUNDS;
            }
            const int8_t *spix = src + (((size_t)ih * in_w + iw) * s_str);
            int8_t       *dpix = dst + (((size_t)oh * out_w + ow) * d_str);
            if (step_c == 1u) {
                if ((start_c + out_c) > in_c) {
                    return LITENPU_ERR_BOUNDS;
                }
                litenpu_memmove(dpix, spix + start_c, (size_t)out_c);
            } else {
                for (uint32_t oc = 0; oc < out_c; ++oc) {
                    uint32_t ic = start_c + oc * step_c;
                    if (ic >= in_c) {
                        return LITENPU_ERR_BOUNDS;
                    }
                    dpix[oc] = spix[ic];
                }
            }
        }
    }
    return LITENPU_OK;
}

static uint32_t ops_reflect_coord(int32_t idx, uint32_t in_sz)
{
    if (in_sz <= 1u || in_sz > 65535u) {
        return 0u;
    }
    int32_t n      = (int32_t)in_sz;
    int32_t period = 2 * (n - 1);
    int32_t rem    = idx % period;
    if (rem < 0) {
        rem += period;
    }
    if (rem >= n) {
        rem = period - rem;
    }
    return (uint32_t)rem;
}

int litenpu_pad_nhwc_ex(
    const litenpu_layer_desc_t *layer,
    uint32_t                    src_c_stride,
    uint32_t                    dst_c_stride,
    const int8_t               *src,
    int8_t                     *dst)
{
    if (layer == NULL || src == NULL || dst == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }

    uint32_t pad_t = 0u, pad_l = 0u, pad_b = 0u, pad_r = 0u;
    unpack_pads_4(layer->pads_packed, &pad_t, &pad_l, &pad_b, &pad_r);
    (void)pad_b;
    (void)pad_r;

    uint32_t in_h     = (uint32_t)layer->in_h;
    uint32_t in_w     = (uint32_t)layer->in_w;
    uint32_t in_c     = (uint32_t)layer->in_c;
    uint32_t out_h    = (uint32_t)layer->out_h;
    uint32_t out_w    = (uint32_t)layer->out_w;
    uint32_t out_c    = (uint32_t)layer->out_c;
    uint32_t s_str    = (src_c_stride == 0u) ? in_c  : src_c_stride;
    uint32_t d_str    = (dst_c_stride == 0u) ? out_c : dst_c_stride;
    uint32_t pad_c0   = (uint32_t)layer_aux_u16(layer);
    uint8_t  pad_b8   = (uint8_t)layer->reserved2;
    uint8_t  pad_mode = layer->reserved0;

    if ((pad_c0 + in_c) > out_c || (pad_t + in_h) > out_h || (pad_l + in_w) > out_w) {
        return LITENPU_ERR_BOUNDS;
    }

    if (pad_mode == (uint8_t)LITENPU_PAD_MODE_EDGE ||
        pad_mode == (uint8_t)LITENPU_PAD_MODE_REFLECT) {
        if (in_h == 0u || in_w == 0u) {
            return LITENPU_ERR_BOUNDS;
        }
        for (uint32_t oh = 0u; oh < out_h; ++oh) {
            int32_t  rel_h = (int32_t)oh - (int32_t)pad_t;
            uint32_t ih    = (pad_mode == (uint8_t)LITENPU_PAD_MODE_EDGE)
                ? (uint32_t)((rel_h < 0) ? 0 : ((rel_h >= (int32_t)in_h) ? ((int32_t)in_h - 1) : rel_h))
                : ops_reflect_coord(rel_h, in_h);
            for (uint32_t ow = 0u; ow < out_w; ++ow) {
                int32_t  rel_w = (int32_t)ow - (int32_t)pad_l;
                uint32_t iw    = (pad_mode == (uint8_t)LITENPU_PAD_MODE_EDGE)
                    ? (uint32_t)((rel_w < 0) ? 0 : ((rel_w >= (int32_t)in_w) ? ((int32_t)in_w - 1) : rel_w))
                    : ops_reflect_coord(rel_w, in_w);
                const int8_t *spix = src + ((((size_t)ih * in_w) + iw) * s_str);
                int8_t       *dpix = dst + ((((size_t)oh * out_w) + ow) * d_str);
                if (pad_c0 > 0u) {
                    litenpu_memset(dpix, (int)pad_b8, (size_t)pad_c0);
                }
                litenpu_memcpy(dpix + pad_c0, spix, (size_t)in_c);
                if ((pad_c0 + in_c) < out_c) {
                    litenpu_memset(dpix + pad_c0 + in_c, (int)pad_b8, (size_t)(out_c - (pad_c0 + in_c)));
                }
            }
        }
        return LITENPU_OK;
    }

    uint32_t total_out_rows = out_h * out_w;
    for (uint32_t m = 0; m < total_out_rows; ++m) {
        litenpu_memset(dst + ((size_t)m * d_str), (int)pad_b8, (size_t)out_c);
    }

    for (uint32_t ih = 0; ih < in_h; ++ih) {
        uint32_t oh = ih + pad_t;
        for (uint32_t iw = 0; iw < in_w; ++iw) {
            uint32_t ow = iw + pad_l;
            const int8_t *spix = src + (((size_t)ih * in_w + iw) * s_str);
            int8_t       *dpix = dst + (((size_t)oh * out_w + ow) * d_str) + pad_c0;
            litenpu_memcpy(dpix, spix, (size_t)in_c);
        }
    }
    return LITENPU_OK;
}

int litenpu_resize_nearest_ex(
    const litenpu_layer_desc_t *layer,
    uint32_t                    src_c_stride,
    uint32_t                    dst_c_stride,
    const int8_t               *src,
    int8_t                     *dst)
{
    if (layer == NULL || src == NULL || dst == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }

    uint32_t in_h  = (uint32_t)layer->in_h;
    uint32_t in_w  = (uint32_t)layer->in_w;
    uint32_t in_c  = (uint32_t)layer->in_c;
    uint32_t out_h = (uint32_t)layer->out_h;
    uint32_t out_w = (uint32_t)layer->out_w;
    uint32_t out_c = (uint32_t)layer->out_c;

    if (in_h == 0u || in_w == 0u || in_c != out_c) {
        return LITENPU_ERR_BOUNDS;
    }

    uint32_t sh = (uint32_t)((layer->reserved1 >> 4) & 0x0Fu);
    uint32_t sw = (uint32_t)(layer->reserved1 & 0x0Fu);
    if (sh == 0u) {
        sh = out_h / in_h;
    }
    if (sw == 0u) {
        sw = out_w / in_w;
    }
    if (sh == 0u || sw == 0u || (in_h * sh) != out_h || (in_w * sw) != out_w) {
        return LITENPU_ERR_BOUNDS;
    }

    uint32_t s_str = (src_c_stride == 0u) ? in_c  : src_c_stride;
    uint32_t d_str = (dst_c_stride == 0u) ? out_c : dst_c_stride;

    for (uint32_t ih = 0; ih < in_h; ++ih) {
        for (uint32_t rh = 0; rh < sh; ++rh) {
            uint32_t oh = ih * sh + rh;
            for (uint32_t iw = 0; iw < in_w; ++iw) {
                const int8_t *spix = src + (((size_t)ih * in_w + iw) * s_str);
                for (uint32_t rw = 0; rw < sw; ++rw) {
                    uint32_t ow = iw * sw + rw;
                    int8_t *dpix = dst + (((size_t)oh * out_w + ow) * d_str);
                    litenpu_memcpy(dpix, spix, (size_t)out_c);
                }
            }
        }
    }
    return LITENPU_OK;
}

int litenpu_gather_ex(
    const litenpu_layer_desc_t *layer,
    uint32_t                    tbl_row_stride,
    uint32_t                    dst_c_stride,
    const int8_t               *tbl_base,
    const void                 *idx_base,
    int8_t                     *dst)
{
    if (layer == NULL || tbl_base == NULL || idx_base == NULL || dst == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (layer->out_c == 0u) {
        return LITENPU_ERR_BOUNDS;
    }

    uint32_t out_rows   = (uint32_t)layer->out_h * (uint32_t)layer->out_w;
    uint32_t out_c      = (uint32_t)layer->out_c;
    uint32_t vocab_rows = layer->pads_packed;
    if (vocab_rows == 0u && (layer->reserved0 & LITENPU_GATHER_R0_WEIGHT_TABLE) == 0u) {
        vocab_rows = (uint32_t)layer->in_h * (uint32_t)layer->in_w;
    }
    uint32_t t_str      = (tbl_row_stride == 0u) ? out_c : tbl_row_stride;
    uint32_t d_str      = (dst_c_stride == 0u)   ? out_c : dst_c_stride;
    int      pad_tail   = ((layer->flags & (LITENPU_LAYER_FLAG_STRIDED_OUT |
                                            LITENPU_LAYER_FLAG_PAD64_OUT)) != 0u && d_str > out_c) ? 1 : 0;
    const uint8_t *ip_b = (const uint8_t *)idx_base;

    for (uint32_t r = 0u; r < out_rows; ++r) {
        const uint8_t *ip = ip_b + ((size_t)r * 4u);
        uint32_t idx_u32  = (uint32_t)ip[0] |
                            ((uint32_t)ip[1] << 8) |
                            ((uint32_t)ip[2] << 16) |
                            ((uint32_t)ip[3] << 24);
        if ((idx_u32 >> 31) != 0u || (vocab_rows != 0u && idx_u32 >= vocab_rows)) {
            return LITENPU_ERR_HAL_DMA;
        }
        const int8_t *srow = tbl_base + ((size_t)idx_u32 * t_str);
        int8_t       *drow = dst      + ((size_t)r       * d_str);
        litenpu_memmove(drow, srow, (size_t)out_c);
        if (pad_tail) {
            litenpu_memset((uint8_t *)drow + out_c, (int)(uint8_t)layer->out_zp, (size_t)(d_str - out_c));
        }
    }
    return LITENPU_OK;
}

/* 5. Deterministic 0-Float Integer Softmax & ArgMax -------------------------------------------- */

int litenpu_softmax_ex(
    const litenpu_layer_desc_t *layer,
    uint32_t                    src_c_stride,
    uint32_t                    dst_c_stride,
    const int8_t               *src,
    int8_t                     *dst,
    const void                 *epi_records)
{
    if (layer == NULL || src == NULL || dst == NULL || epi_records == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (layer->in_c == 0u || layer->in_c != layer->out_c) {
        return LITENPU_ERR_BOUNDS;
    }

    int      causal_mask = ((layer->reserved0 & LITENPU_SOFTMAX_R0_CAUSAL_MASK) != 0u) ? 1 : 0;
    uint32_t base_m      = (uint32_t)layer->out_h * (uint32_t)layer->out_w;
    uint32_t batch       = (!causal_mask && layer_aux_u16(layer) > 1u && layer->m_padded != base_m)
                           ? (uint32_t)layer_aux_u16(layer)
                           : 1u;
    uint32_t m_rows      = base_m * batch;
    uint32_t ch          = (uint32_t)layer->in_c;
    uint32_t s_q         = (layer->out_w > 0u) ? (uint32_t)layer->out_w : 1u;
    uint32_t c_base      = (layer_aux_u16(layer) > 0u) ? (uint32_t)layer_aux_u16(layer) : 1u;
    if (causal_mask && c_base > ch) {
        return LITENPU_ERR_BOUNDS;
    }
    uint32_t s_str      = (src_c_stride == 0u) ? ch : src_c_stride;
    uint32_t d_str      = (dst_c_stride == 0u) ? ch : dst_c_stride;
    int      fused_lut  = ((layer->flags & LITENPU_LAYER_FLAG_FUSED_LUT) != 0u) ? 1 : 0;
    int      in_is_u8   = (layer->in_dtype == (uint8_t)LITENPU_DTYPE_UINT8) ? 1 : 0;
    int      pre_lut_u8 = fused_lut
        ? (((layer->reserved5 & LITENPU_SUBFLAG_PRE_LUT_UINT8) != 0u) ? 1 : 0)
        : (((layer->out_dtype & 0xFFu) == (uint16_t)LITENPU_DTYPE_UINT8) ? 1 : 0);
    int32_t  out_zp_v   = pre_lut_u8 ? (int32_t)(uint8_t)layer->out_zp : (int32_t)layer->out_zp;
    int32_t  mz_s32     = (out_zp_v < (int32_t)layer->clamp_min)
        ? (int32_t)layer->clamp_min
        : ((out_zp_v > (int32_t)layer->clamp_max) ? (int32_t)layer->clamp_max : out_zp_v);

    const uint8_t *epi_bytes = (const uint8_t *)epi_records;
    const uint8_t *lut256    = fused_lut ? (epi_bytes + LITENPU_ALIGN_BYTES) : NULL;
    uint8_t        masked_b  = fused_lut ? lut256[(uint8_t)mz_s32] : (uint8_t)mz_s32;

    litenpu_channel_epilogue_t rec = load_epilogue(epi_bytes);
    uint64_t inv_out_q16 = (uint64_t)(uint32_t)rec.effective_bias;
    int64_t  exp_mult    = (rec.mult < 0 || rec.rshift > 62u) ? 0 : (int64_t)rec.mult;
    uint8_t  exp_rshift  = (rec.rshift > 62u) ? 0u : rec.rshift;

    for (uint32_t m = 0; m < m_rows; ++m) {
        const int8_t *srow = src + ((size_t)m * s_str);
        uint8_t      *drow = (uint8_t *)dst + ((size_t)m * d_str);
        uint32_t      c_lim = causal_mask ? (c_base + (m % s_q)) : ch;
        if (c_lim > ch) {
            c_lim = ch;
        }

        int32_t r_max = decode_elem(srow[0], in_is_u8);
        for (uint32_t c = 1u; c < c_lim; ++c) {
            int32_t v = decode_elem(srow[c], in_is_u8);
            if (v > r_max) {
                r_max = v;
            }
        }

        uint64_t sum_w = 0u;
        for (uint32_t c = 0; c < c_lim; ++c) {
            int64_t diff = (int64_t)(r_max - decode_elem(srow[c], in_is_u8));
            int64_t prod = diff * exp_mult;
            int64_t idx  = (exp_rshift > 0u)
                ? ((prod + ((int64_t)1 << (exp_rshift - 1u))) >> exp_rshift)
                : prod;
            sum_w += (uint64_t)litenpu_softmax_exp_q16(idx);
        }

        uint64_t den = sum_w << 16;
        for (uint32_t c = 0; c < c_lim; ++c) {
            int64_t  diff = (int64_t)(r_max - decode_elem(srow[c], in_is_u8));
            int64_t  prod = diff * exp_mult;
            int64_t  idx  = (exp_rshift > 0u)
                ? ((prod + ((int64_t)1 << (exp_rshift - 1u))) >> exp_rshift)
                : prod;
            uint64_t w_c  = (uint64_t)litenpu_softmax_exp_q16(idx);
            uint64_t num  = w_c * inv_out_q16;
            int64_t  q_sc = (int64_t)((num + (den >> 1)) / den) + (int64_t)out_zp_v;
            if (q_sc < (int64_t)layer->clamp_min) {
                q_sc = (int64_t)layer->clamp_min;
            }
            if (q_sc > (int64_t)layer->clamp_max) {
                q_sc = (int64_t)layer->clamp_max;
            }
            uint8_t pre_b = (uint8_t)q_sc;
            drow[c] = fused_lut ? lut256[pre_b] : pre_b;
        }
        if (c_lim < ch) {
            litenpu_memset(drow + c_lim, (int)masked_b, (size_t)(ch - c_lim));
        }
        if ((layer->flags & (LITENPU_LAYER_FLAG_STRIDED_OUT | LITENPU_LAYER_FLAG_PAD64_OUT)) != 0u && d_str > ch) {
            uint8_t tail_b = causal_mask
                ? masked_b
                : (fused_lut ? lut256[(uint8_t)layer->out_zp] : (uint8_t)layer->out_zp);
            litenpu_memset(drow + ch, (int)tail_b, (size_t)(d_str - ch));
        }
    }
    return LITENPU_OK;
}

static int norm_common_ex(
    const litenpu_layer_desc_t *layer,
    uint32_t                    src_c_stride,
    uint32_t                    dst_c_stride,
    const int8_t               *src,
    int8_t                     *dst,
    const void                 *epi_records,
    int                         subtract_mean)
{
    if (layer == NULL || src == NULL || dst == NULL || epi_records == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (layer->in_c == 0u || layer->in_c != layer->out_c) {
        return LITENPU_ERR_BOUNDS;
    }

    uint32_t base_m     = (uint32_t)layer->out_h * (uint32_t)layer->out_w;
    uint32_t batch      = (layer_aux_u16(layer) > 1u && layer->m_padded != base_m)
                          ? (uint32_t)layer_aux_u16(layer)
                          : 1u;
    uint32_t m_rows     = base_m * batch;
    uint32_t ch         = (uint32_t)layer->in_c;
    uint32_t s_str      = (src_c_stride == 0u) ? ch : src_c_stride;
    uint32_t d_str      = (dst_c_stride == 0u) ? ch : dst_c_stride;
    int      per_ch     = ((layer->flags & LITENPU_LAYER_FLAG_PER_CHANNEL_REQ) != 0u) ? 1 : 0;
    int      fused_lut  = ((layer->flags & LITENPU_LAYER_FLAG_FUSED_LUT) != 0u) ? 1 : 0;
    int      in_is_u8   = (layer->in_dtype == (uint8_t)LITENPU_DTYPE_UINT8) ? 1 : 0;
    int      pre_lut_u8 = fused_lut
        ? (((layer->reserved5 & LITENPU_SUBFLAG_PRE_LUT_UINT8) != 0u) ? 1 : 0)
        : (((layer->out_dtype & 0xFFu) == (uint16_t)LITENPU_DTYPE_UINT8) ? 1 : 0);
    int32_t  in_zp_v    = in_is_u8   ? (int32_t)(uint8_t)layer->in_zp  : (int32_t)layer->in_zp;
    int32_t  out_zp_v   = pre_lut_u8 ? (int32_t)(uint8_t)layer->out_zp : (int32_t)layer->out_zp;

    const uint8_t *epi_bytes = (const uint8_t *)epi_records;
    size_t epi_rec_b = (size_t)(1u + (per_ch ? ch : 1u)) * sizeof(litenpu_channel_epilogue_t);
    size_t lut_off   = ((epi_rec_b + LITENPU_ALIGN_BYTES - 1u) / LITENPU_ALIGN_BYTES) * LITENPU_ALIGN_BYTES;
    const uint8_t *lut256 = fused_lut ? (epi_bytes + lut_off) : NULL;

    litenpu_channel_epilogue_t hdr_rec   = load_epilogue(epi_bytes);
    litenpu_channel_epilogue_t bcast_aff = load_epilogue(epi_bytes + sizeof(litenpu_channel_epilogue_t));
    uint32_t raw_eps = (uint32_t)hdr_rec.effective_bias;
    uint32_t eff_eps = (raw_eps == 0u) ? 1u : raw_eps;

    for (uint32_t m = 0u; m < m_rows; ++m) {
        const int8_t *srow = src + ((size_t)m * s_str);
        uint8_t      *drow = (uint8_t *)dst + ((size_t)m * d_str);

        int64_t mean_q8 = 0;
        if (subtract_mean) {
            int64_t sum_d = 0;
            for (uint32_t c = 0u; c < ch; ++c) {
                sum_d += (int64_t)(decode_elem(srow[c], in_is_u8) - in_zp_v);
            }
            int64_t num_m  = sum_d * 256LL;
            int64_t half_c = (int64_t)(ch >> 1);
            mean_q8 = (num_m >= 0)
                ? ((num_m + half_c) / (int64_t)ch)
                : -(((-num_m) + half_c) / (int64_t)ch);
        }

        uint64_t sum_sq = 0u;
        for (uint32_t c = 0u; c < ch; ++c) {
            int64_t  d_c      = (int64_t)(decode_elem(srow[c], in_is_u8) - in_zp_v);
            int64_t  diff_q8  = (d_c * 256LL) - mean_q8;
            uint64_t abs_diff = (diff_q8 < 0) ? (uint64_t)(-diff_q8) : (uint64_t)diff_q8;
            sum_sq += abs_diff * abs_diff;
        }

        uint64_t var_q16     = ((sum_sq + (uint64_t)(ch >> 1)) / (uint64_t)ch) + (uint64_t)eff_eps;
        uint64_t std_q16     = litenpu_isqrt_u64(var_q16 << 16);
        if (std_q16 == 0u) {
            std_q16 = 1u;
        }
        uint64_t inv_std_q20 = (((uint64_t)1u << 36) + (std_q16 >> 1)) / std_q16;

        for (uint32_t c = 0u; c < ch; ++c) {
            litenpu_channel_epilogue_t aff = per_ch
                ? load_epilogue(epi_bytes + ((size_t)(c + 1u) * sizeof(litenpu_channel_epilogue_t)))
                : bcast_aff;
            int64_t gamma_q16 = (int64_t)aff.mult;
            int64_t beta_q16  = subtract_mean ? (int64_t)aff.effective_bias : 0;
            int64_t d_c       = (int64_t)(decode_elem(srow[c], in_is_u8) - in_zp_v);
            int64_t diff_q8   = (d_c * 256LL) - mean_q8;
            int64_t prod_norm = diff_q8 * (int64_t)inv_std_q20;
            int64_t norm_q16  = (prod_norm + (1LL << 11)) >> 12;
            int64_t acc_q32   = (norm_q16 * gamma_q16) + (beta_q16 * 65536LL);
            int64_t q_sc      = ((acc_q32 + (1LL << 31)) >> 32) + (int64_t)out_zp_v;
            if (q_sc < (int64_t)layer->clamp_min) {
                q_sc = (int64_t)layer->clamp_min;
            }
            if (q_sc > (int64_t)layer->clamp_max) {
                q_sc = (int64_t)layer->clamp_max;
            }
            uint8_t pre_b = (uint8_t)q_sc;
            drow[c] = fused_lut ? lut256[pre_b] : pre_b;
        }
        if ((layer->flags & LITENPU_LAYER_FLAG_STRIDED_OUT) != 0u && d_str > ch) {
            uint8_t tail_b = fused_lut ? lut256[(uint8_t)layer->out_zp] : (uint8_t)layer->out_zp;
            litenpu_memset(drow + ch, (int)tail_b, (size_t)(d_str - ch));
        }
    }
    return LITENPU_OK;
}

int litenpu_layernorm_ex(
    const litenpu_layer_desc_t *layer,
    uint32_t                    src_c_stride,
    uint32_t                    dst_c_stride,
    const int8_t               *src,
    int8_t                     *dst,
    const void                 *epi_records)
{
    return norm_common_ex(layer, src_c_stride, dst_c_stride, src, dst, epi_records, 1);
}

int litenpu_rmsnorm_ex(
    const litenpu_layer_desc_t *layer,
    uint32_t                    src_c_stride,
    uint32_t                    dst_c_stride,
    const int8_t               *src,
    int8_t                     *dst,
    const void                 *epi_records)
{
    return norm_common_ex(layer, src_c_stride, dst_c_stride, src, dst, epi_records, 0);
}

int litenpu_bmm_ex(
    const litenpu_layer_desc_t *layer,
    uint32_t                    src1_c_stride,
    uint32_t                    src2_c_stride,
    uint32_t                    dst_c_stride,
    const int8_t               *src1,
    const int8_t               *src2,
    int8_t                     *dst,
    const void                 *epi_records,
    const uint8_t              *lut256)
{
    if (layer == NULL || src1 == NULL || src2 == NULL || dst == NULL || epi_records == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (layer->in_c == 0u || layer->out_c == 0u) {
        return LITENPU_ERR_BOUNDS;
    }

    uint32_t aux_b       = (uint32_t)layer_aux_u16(layer);
    uint32_t batch       = (aux_b > 0u) ? aux_b : 1u;
    uint32_t kv_rep      = (layer->kernel_packed > 1u) ? (uint32_t)layer->kernel_packed : 1u;
    uint32_t m_per_batch = (batch > 1u && layer->in_h == batch && layer->out_h == batch)
        ? (uint32_t)layer->in_w
        : ((uint32_t)layer->out_h * (uint32_t)layer->out_w);
    uint32_t k_cols      = (uint32_t)layer->in_c;
    uint32_t n_cols      = (uint32_t)layer->out_c;

    int trans_b   = ((layer->flags & LITENPU_LAYER_FLAG_TRANSPOSE_B) != 0u) ? 1 : 0;
    int bcast_b   = ((layer->flags & LITENPU_LAYER_FLAG_BROADCAST_IN2) != 0u) ? 1 : 0;
    if (!bcast_b && (batch % kv_rep) != 0u) {
        return LITENPU_ERR_BOUNDS;
    }
    int per_ch    = ((layer->flags & LITENPU_LAYER_FLAG_PER_CHANNEL_REQ) != 0u) ? 1 : 0;
    int fused_lut = (((layer->flags & LITENPU_LAYER_FLAG_FUSED_LUT) != 0u) && (lut256 != NULL)) ? 1 : 0;
    int in1_is_u8 = (layer->in_dtype == (uint8_t)LITENPU_DTYPE_UINT8) ? 1 : 0;
    int in2_is_u8 = (((layer->reserved5 & LITENPU_SUBFLAG_IN2_UINT8) != 0u) ||
                     (layer->w_dtype == (uint8_t)LITENPU_DTYPE_UINT8)) ? 1 : 0;
    int pre_lut_u8 = fused_lut
        ? (((layer->reserved5 & LITENPU_SUBFLAG_PRE_LUT_UINT8) != 0u) ? 1 : 0)
        : (((layer->out_dtype & 0xFFu) == (uint16_t)LITENPU_DTYPE_UINT8) ? 1 : 0);

    uint32_t b_cols = trans_b ? k_cols : n_cols;
    uint32_t b_rows = trans_b ? n_cols : k_cols;
    uint32_t s1_str = (src1_c_stride == 0u) ? k_cols : src1_c_stride;
    uint32_t s2_str = (src2_c_stride == 0u) ? b_cols : src2_c_stride;
    uint32_t d_str  = (dst_c_stride  == 0u) ? n_cols : dst_c_stride;
    if (s1_str < k_cols || s2_str < b_cols || d_str < n_cols) {
        return LITENPU_ERR_BOUNDS;
    }

    int32_t zp1_v   = in1_is_u8 ? (int32_t)(uint8_t)layer->in_zp     : (int32_t)layer->in_zp;
    int32_t zp2_v   = in2_is_u8 ? (int32_t)(uint8_t)layer->reserved2 : (int32_t)(int8_t)layer->reserved2;
    int32_t za_s8   = (int32_t)(int8_t)(in1_is_u8 ? ((uint8_t)layer->in_zp ^ 0x80u)     : (uint8_t)layer->in_zp);
    int32_t zb_s8   = (int32_t)(int8_t)(in2_is_u8 ? ((uint8_t)layer->reserved2 ^ 0x80u) : (uint8_t)layer->reserved2);
    int32_t zp_bias = (int32_t)((int64_t)layer->k_padded * (int64_t)za_s8 * (int64_t)zb_s8);

    int8_t  zp_s8  = (int8_t)(pre_lut_u8 ? ((uint8_t)layer->out_zp ^ 0x80u) : (uint8_t)layer->out_zp);
    int16_t cmin_s = (int16_t)(pre_lut_u8 ? ((int32_t)layer->clamp_min - 128) : (int32_t)layer->clamp_min);
    int16_t cmax_s = (int16_t)(pre_lut_u8 ? ((int32_t)layer->clamp_max - 128) : (int32_t)layer->clamp_max);

    const uint8_t *epi_bytes = (const uint8_t *)epi_records;
    litenpu_channel_epilogue_t bcast_epi = load_epilogue(epi_bytes);

    for (uint32_t b = 0u; b < batch; ++b) {
        uint32_t      b_kv  = b / kv_rep;
        const int8_t *a_mat = src1 + ((size_t)b * m_per_batch * s1_str);
        const int8_t *b_mat = src2 + (bcast_b ? 0u : ((size_t)b_kv * b_rows * s2_str));
        uint8_t      *c_mat = (uint8_t *)dst + ((size_t)b * m_per_batch * d_str);

        for (uint32_t m = 0u; m < m_per_batch; ++m) {
            const int8_t *arow = a_mat + ((size_t)m * s1_str);
            uint8_t      *crow = c_mat + ((size_t)m * d_str);

            for (uint32_t n = 0u; n < n_cols; ++n) {
                litenpu_channel_epilogue_t epi = per_ch
                    ? load_epilogue(epi_bytes + ((size_t)n * sizeof(litenpu_channel_epilogue_t)))
                    : bcast_epi;
                int32_t dot = 0;
                if (trans_b) {
                    const int8_t *brow = b_mat + ((size_t)n * s2_str);
                    for (uint32_t k = 0u; k < k_cols; ++k) {
                        int32_t av = decode_elem(arow[k], in1_is_u8) - zp1_v;
                        int32_t bv = decode_elem(brow[k], in2_is_u8) - zp2_v;
                        dot += av * bv;
                    }
                } else {
                    for (uint32_t k = 0u; k < k_cols; ++k) {
                        int32_t av = decode_elem(arow[k], in1_is_u8) - zp1_v;
                        int32_t bv = decode_elem(b_mat[(size_t)k * s2_str + n], in2_is_u8) - zp2_v;
                        dot += av * bv;
                    }
                }
                int32_t acc_hw = (int32_t)((uint32_t)dot - (uint32_t)zp_bias);
                int8_t  q_s8   = litenpu_requantize_scalar(
                    acc_hw, epi.effective_bias, epi.mult, epi.rshift, zp_s8, cmin_s, cmax_s
                );
                uint8_t pre_b = pre_lut_u8 ? (uint8_t)((uint8_t)q_s8 ^ 0x80u) : (uint8_t)q_s8;
                crow[n] = fused_lut ? lut256[pre_b] : pre_b;
            }
            if ((layer->flags & LITENPU_LAYER_FLAG_STRIDED_OUT) != 0u && d_str > n_cols) {
                uint8_t tail_b = fused_lut ? lut256[(uint8_t)layer->out_zp] : (uint8_t)layer->out_zp;
                litenpu_memset(crow + n_cols, (int)tail_b, (size_t)(d_str - n_cols));
            }
        }
    }
    return LITENPU_OK;
}

int litenpu_transpose_2d_ex(
    const litenpu_layer_desc_t *layer,
    uint32_t                    src_c_stride,
    uint32_t                    dst_c_stride,
    const int8_t               *src,
    int8_t                     *dst)
{
    if (layer == NULL || src == NULL || dst == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }

    uint8_t subop = layer->reserved0;
    if (subop == (uint8_t)LITENPU_TRANSPOSE_SUBOP_MAT2D) {
        uint32_t m_rows = (uint32_t)layer->out_c;
        uint32_t n_cols = (uint32_t)layer->in_c;
        if (m_rows == 0u || n_cols == 0u) {
            return LITENPU_ERR_BOUNDS;
        }

        uint32_t aux_b   = (uint32_t)layer_aux_u16(layer);
        uint32_t in_tot  = (uint32_t)layer->in_h  * (uint32_t)layer->in_w;
        uint32_t out_tot = (uint32_t)layer->out_h * (uint32_t)layer->out_w;
        uint32_t batch   = 1u;
        if (aux_b > 1u) {
            batch = aux_b;
        } else if (in_tot >= m_rows && out_tot >= n_cols &&
                   (in_tot % m_rows) == 0u && (out_tot % n_cols) == 0u &&
                   (in_tot / m_rows) == (out_tot / n_cols)) {
            batch = in_tot / m_rows;
        }
        if ((in_tot != m_rows && in_tot != (batch * m_rows)) ||
            (out_tot != n_cols && out_tot != (batch * n_cols))) {
            return LITENPU_ERR_BOUNDS;
        }

        uint32_t s_str = (src_c_stride == 0u) ? n_cols : src_c_stride;
        uint32_t d_str = (dst_c_stride == 0u) ? m_rows : dst_c_stride;
        if (s_str < n_cols || d_str < m_rows) {
            return LITENPU_ERR_BOUNDS;
        }

        uint8_t pad_b = (uint8_t)layer->in_zp;
        for (uint32_t b = 0u; b < batch; ++b) {
            const uint8_t *b_src = (const uint8_t *)src + ((size_t)b * m_rows * s_str);
            uint8_t       *b_dst = (uint8_t *)dst + ((size_t)b * n_cols * d_str);
            for (uint32_t n = 0u; n < n_cols; ++n) {
                uint8_t *drow = b_dst + ((size_t)n * d_str);
                for (uint32_t m = 0u; m < m_rows; ++m) {
                    drow[m] = b_src[(size_t)m * s_str + n];
                }
                if ((layer->flags & LITENPU_LAYER_FLAG_STRIDED_OUT) != 0u && d_str > m_rows) {
                    litenpu_memset(drow + m_rows, (int)pad_b, (size_t)(d_str - m_rows));
                }
            }
        }
        return LITENPU_OK;
    }

    if (subop == (uint8_t)LITENPU_TRANSPOSE_SUBOP_SWAP_MID) {
        uint32_t ch = (uint32_t)layer->in_c;
        uint32_t d1 = (uint32_t)layer->out_w;
        uint32_t d2 = (uint32_t)layer->in_w;
        if (ch == 0u || ch != (uint32_t)layer->out_c || d1 == 0u || d2 == 0u) {
            return LITENPU_ERR_BOUNDS;
        }

        uint32_t aux_b = (uint32_t)layer_aux_u16(layer);
        uint32_t batch = 1u;
        if (layer->in_h == d1 && layer->out_h == d2) {
            batch = (aux_b > 0u) ? aux_b : 1u;
        } else if ((layer->in_h % d1) == 0u && (layer->out_h % d2) == 0u &&
                   (layer->in_h / d1) == (layer->out_h / d2) && (layer->in_h / d1) > 0u) {
            batch = (uint32_t)layer->in_h / d1;
        } else {
            return LITENPU_ERR_BOUNDS;
        }

        uint32_t s_str = (src_c_stride == 0u) ? ch : src_c_stride;
        uint32_t d_str = (dst_c_stride == 0u) ? ch : dst_c_stride;
        if (s_str < ch || d_str < ch) {
            return LITENPU_ERR_BOUNDS;
        }

        uint8_t pad_b = (uint8_t)layer->in_zp;
        for (uint32_t b = 0u; b < batch; ++b) {
            const uint8_t *b_src = (const uint8_t *)src + ((size_t)b * d1 * d2 * s_str);
            uint8_t       *b_dst = (uint8_t *)dst + ((size_t)b * d2 * d1 * d_str);
            for (uint32_t i2 = 0u; i2 < d2; ++i2) {
                for (uint32_t i1 = 0u; i1 < d1; ++i1) {
                    const uint8_t *srow = b_src + (((size_t)i1 * d2 + i2) * s_str);
                    uint8_t       *drow = b_dst + (((size_t)i2 * d1 + i1) * d_str);
                    litenpu_memcpy(drow, srow, (size_t)ch);
                    if ((layer->flags & LITENPU_LAYER_FLAG_STRIDED_OUT) != 0u && d_str > ch) {
                        litenpu_memset(drow + ch, (int)pad_b, (size_t)(d_str - ch));
                    }
                }
            }
        }
        return LITENPU_OK;
    }

    return LITENPU_ERR_UNSUPPORTED_OP;
}

uint32_t litenpu_argmax_1d_i8(const int8_t *vec, uint32_t len)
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

int litenpu_argmax_ex(
    const litenpu_layer_desc_t *layer,
    uint32_t                    src_c_stride,
    const int8_t               *src,
    int8_t                     *dst)
{
    if (layer == NULL || src == NULL || dst == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (layer->in_c == 0u) {
        return LITENPU_ERR_BOUNDS;
    }

    uint32_t m_rows   = (uint32_t)layer->in_h * (uint32_t)layer->in_w;
    uint32_t out_rows = (uint32_t)layer->out_h * (uint32_t)layer->out_w;
    uint32_t in_c     = (uint32_t)layer->in_c;
    uint32_t s_str    = (src_c_stride == 0u) ? in_c : src_c_stride;
    if (m_rows == 0u || out_rows < m_rows || s_str < in_c) {
        return LITENPU_ERR_BOUNDS;
    }
    int      in_is_u8 = (layer->in_dtype == (uint8_t)LITENPU_DTYPE_UINT8) ? 1 : 0;
    uint8_t  out_dt   = (uint8_t)(layer->out_dtype & 0xFFu);
    int      out_i32  = (out_dt == (uint8_t)LITENPU_DTYPE_INT32) ? 1 : 0;
    int      out_u8   = (out_dt == (uint8_t)LITENPU_DTYPE_UINT8) ? 1 : 0;

    for (uint32_t m = 0; m < m_rows; ++m) {
        const int8_t *row      = src + ((size_t)m * s_str);
        int32_t       best_val = decode_elem(row[0], in_is_u8);
        uint32_t      best_idx = 0u;
        for (uint32_t i = 1u; i < in_c; ++i) {
            int32_t v = decode_elem(row[i], in_is_u8);
            if (v > best_val) {
                best_val = v;
                best_idx = i;
            }
        }
        if (out_i32) {
            ops_store_le32((uint8_t *)dst + ((size_t)m * 4u), best_idx);
        } else if (out_u8) {
            dst[m] = (int8_t)(uint8_t)((best_idx > 255u) ? 255u : best_idx);
        } else {
            dst[m] = (int8_t)((best_idx > 127u) ? 127u : best_idx);
        }
    }
    return LITENPU_OK;
}

int litenpu_argmax_i8(const litenpu_layer_desc_t *layer, const int8_t *src, int8_t *dst)
{
    if (layer == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    return litenpu_argmax_ex(layer, layer->in_c, src, dst);
}

/* 6. Depthwise Conv2D, ConvTranspose2D & Sub-Pixel Interleave ---------------------------------- */

int litenpu_depthwise_conv2d_nhwc_ex(
    const litenpu_layer_desc_t *layer,
    uint32_t                    src_c_stride,
    uint32_t                    dst_c_stride,
    const int8_t               *src,
    const int8_t               *weights,
    int8_t                     *dst,
    const void                 *epi_records,
    const uint8_t              *lut256)
{
    if (layer == NULL || src == NULL || weights == NULL || dst == NULL || epi_records == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }

    uint32_t kh = 0u, kw = 0u, sh = 0u, sw = 0u;
    unpack_kernel_layer(layer, &kh, &kw, &sh, &sw);
    if (kh == 0u || kw == 0u || sh == 0u || sw == 0u ||
        layer->in_c == 0u || layer->in_c != layer->out_c) {
        return LITENPU_ERR_BOUNDS;
    }

    uint32_t dh = (uint32_t)((layer->reserved0 >> 4) & 0x0Fu);
    uint32_t dw = (uint32_t)(layer->reserved0 & 0x0Fu);
    if (dh == 0u) {
        dh = 1u;
    }
    if (dw == 0u) {
        dw = 1u;
    }

    int32_t pad_t = 0, pad_l = 0;
    unpack_pads_tl(layer->pads_packed, &pad_t, &pad_l);

    int32_t  in_h   = (int32_t)layer->in_h;
    int32_t  in_w   = (int32_t)layer->in_w;
    uint32_t ch     = (uint32_t)layer->in_c;
    uint32_t out_h  = (uint32_t)layer->out_h;
    uint32_t out_w  = (uint32_t)layer->out_w;
    uint32_t n_pad  = (layer->n_padded >= ch) ? (uint32_t)layer->n_padded : ch;
    uint32_t s_str  = (src_c_stride == 0u) ? ch : src_c_stride;
    uint32_t d_str  = (dst_c_stride == 0u) ? ch : dst_c_stride;
    uint32_t tn     = (uint32_t)layer_aux_u16(layer);
    if (tn == 0u) {
        tn = 16u;
    }

    int in_is_u8   = (layer->in_dtype == (uint8_t)LITENPU_DTYPE_UINT8) ? 1 : 0;
    int w_is_u8    = (layer->w_dtype  == (uint8_t)LITENPU_DTYPE_UINT8) ? 1 : 0;
    int fused_lut  = (((layer->flags & LITENPU_LAYER_FLAG_FUSED_LUT) != 0u) && (lut256 != NULL)) ? 1 : 0;
    int per_ch     = ((layer->flags & LITENPU_LAYER_FLAG_PER_CHANNEL_REQ) != 0u) ? 1 : 0;
    int asym_wzp   = ((layer->flags & LITENPU_LAYER_FLAG_ASYM_WEIGHT_ZP) != 0u) ? 1 : 0;
    int pre_lut_u8 = fused_lut
        ? (((layer->reserved5 & LITENPU_SUBFLAG_PRE_LUT_UINT8) != 0u) ? 1 : 0)
        : (((layer->out_dtype & 0xFFu) == (uint16_t)LITENPU_DTYPE_UINT8) ? 1 : 0);

    uint8_t in_zp_b = (uint8_t)layer->in_zp;
    int8_t  zp_s8   = (int8_t)(pre_lut_u8 ? ((uint8_t)layer->out_zp ^ 0x80u) : (uint8_t)layer->out_zp);
    int16_t cmin_s  = (int16_t)(pre_lut_u8 ? ((int32_t)layer->clamp_min - 128) : (int32_t)layer->clamp_min);
    int16_t cmax_s  = (int16_t)(pre_lut_u8 ? ((int32_t)layer->clamp_max - 128) : (int32_t)layer->clamp_max);

    uint32_t taps = kh * kw;
    const uint8_t *epi_bytes = (const uint8_t *)epi_records;
    litenpu_channel_epilogue_t b_rec = load_epilogue(epi_bytes);

    /* Packed DW weights have layout `[n_pad // tn, kh * kw, tn]` */
    for (uint32_t c = 0; c < ch; ++c) {
        uint32_t nt = c / tn;
        uint32_t nl = c % tn;
        litenpu_channel_epilogue_t epi = per_ch
            ? load_epilogue(epi_bytes + ((size_t)c * sizeof(litenpu_channel_epilogue_t)))
            : b_rec;
        int32_t wzp = asym_wzp ? (int32_t)epi.w_zp : 0;

        for (uint32_t oh = 0; oh < out_h; ++oh) {
            for (uint32_t ow = 0; ow < out_w; ++ow) {
                int32_t acc = 0;
                uint32_t tap_idx = 0u;
                for (uint32_t r = 0; r < kh; ++r) {
                    int32_t ih = (int32_t)(oh * sh + r * dh) - pad_t;
                    for (uint32_t s = 0; s < kw; ++s, ++tap_idx) {
                        int32_t iw = (int32_t)(ow * sw + s * dw) - pad_l;
                        uint8_t raw_x = (ih < 0 || ih >= in_h || iw < 0 || iw >= in_w)
                            ? in_zp_b
                            : (uint8_t)src[((((size_t)(uint32_t)ih * (size_t)layer->in_w) +
                                             (size_t)(uint32_t)iw) * s_str) + c];
                        int32_t x_s8 = (int32_t)(int8_t)(in_is_u8 ? (uint8_t)(raw_x ^ 0x80u) : raw_x);
                        uint8_t raw_w = (uint8_t)weights[((((size_t)nt * taps) + tap_idx) * tn) + nl];
                        int32_t w_s8 = (int32_t)(int8_t)(w_is_u8 ? (uint8_t)(raw_w ^ 0x80u) : raw_w);
                        acc += x_s8 * (w_s8 - wzp);
                    }
                }
                int8_t q_s8 = litenpu_requantize_scalar(
                    acc, epi.effective_bias, epi.mult, epi.rshift, zp_s8, cmin_s, cmax_s
                );
                uint8_t pre_b = pre_lut_u8 ? (uint8_t)((uint8_t)q_s8 ^ 0x80u) : (uint8_t)q_s8;
                uint8_t *dpix = (uint8_t *)dst + ((((size_t)oh * out_w) + (size_t)ow) * d_str);
                dpix[c] = fused_lut ? lut256[pre_b] : pre_b;
            }
        }
    }
    (void)n_pad;
    return LITENPU_OK;
}

int litenpu_conv_transpose2d_nhwc_ex(
    const litenpu_layer_desc_t *layer,
    uint32_t                    src_c_stride,
    uint32_t                    dst_c_stride,
    const int8_t               *src,
    const int8_t               *weights,
    int8_t                     *dst,
    const void                 *epi_records,
    const uint8_t              *lut256)
{
    if (layer == NULL || src == NULL || weights == NULL || dst == NULL || epi_records == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }

    uint32_t kh = 0u, kw = 0u, sh = 0u, sw = 0u;
    unpack_kernel_layer(layer, &kh, &kw, &sh, &sw);
    if (kh == 0u || kw == 0u || sh == 0u || sw == 0u ||
        layer->in_c == 0u || layer->out_c == 0u) {
        return LITENPU_ERR_BOUNDS;
    }

    uint32_t dh = (uint32_t)((layer->reserved0 >> 4) & 0x0Fu);
    uint32_t dw = (uint32_t)(layer->reserved0 & 0x0Fu);
    if (dh == 0u) {
        dh = 1u;
    }
    if (dw == 0u) {
        dw = 1u;
    }

    uint32_t groups = (uint32_t)layer_aux_u16(layer);
    if (groups == 0u) {
        groups = 1u;
    }
    if ((layer->in_c % groups) != 0u || (layer->out_c % groups) != 0u) {
        return LITENPU_ERR_BOUNDS;
    }

    int32_t pad_t = 0, pad_l = 0;
    unpack_pads_tl(layer->pads_packed, &pad_t, &pad_l);

    int32_t  in_h   = (int32_t)layer->in_h;
    int32_t  in_w   = (int32_t)layer->in_w;
    uint32_t c_in_g = (uint32_t)layer->in_c / groups;
    uint32_t c_ot_g = (uint32_t)layer->out_c / groups;
    uint32_t out_h  = (uint32_t)layer->out_h;
    uint32_t out_w  = (uint32_t)layer->out_w;
    uint32_t s_str  = (src_c_stride == 0u) ? (uint32_t)layer->in_c  : src_c_stride;
    uint32_t d_str  = (dst_c_stride == 0u) ? (uint32_t)layer->out_c : dst_c_stride;

    int in_is_u8   = (layer->in_dtype == (uint8_t)LITENPU_DTYPE_UINT8) ? 1 : 0;
    int w_is_u8    = (layer->w_dtype  == (uint8_t)LITENPU_DTYPE_UINT8) ? 1 : 0;
    int w_is_4b    = (layer->w_dtype  == (uint8_t)LITENPU_DTYPE_INT4 ||
                      layer->w_dtype  == (uint8_t)LITENPU_DTYPE_UINT4) ? 1 : 0;
    int w_is_u4    = (layer->w_dtype  == (uint8_t)LITENPU_DTYPE_UINT4) ? 1 : 0;
    int grp_quant  = ((layer->flags & LITENPU_LAYER_FLAG_GROUP_QUANT) != 0u) ? 1 : 0;
    int fused_lut  = (((layer->flags & LITENPU_LAYER_FLAG_FUSED_LUT) != 0u) && (lut256 != NULL)) ? 1 : 0;
    int per_ch     = ((layer->flags & LITENPU_LAYER_FLAG_PER_CHANNEL_REQ) != 0u) ? 1 : 0;
    int asym_wzp   = ((layer->flags & LITENPU_LAYER_FLAG_ASYM_WEIGHT_ZP) != 0u) ? 1 : 0;
    int pre_lut_u8 = fused_lut
        ? (((layer->reserved5 & LITENPU_SUBFLAG_PRE_LUT_UINT8) != 0u) ? 1 : 0)
        : (((layer->out_dtype & 0xFFu) == (uint16_t)LITENPU_DTYPE_UINT8) ? 1 : 0);

    uint32_t group_size = 0u;
    if (grp_quant) {
        if (!w_is_4b || layer->reserved1 < 4u || layer->reserved1 > 7u) {
            return LITENPU_ERR_BOUNDS;
        }
        group_size = 1u << layer->reserved1;
    }

    uint8_t in_zp_b = (uint8_t)layer->in_zp;
    int32_t zx_s8   = (int32_t)(int8_t)(in_is_u8 ? (uint8_t)(in_zp_b ^ 0x80u) : in_zp_b);
    int8_t  zp_s8   = (int8_t)(pre_lut_u8 ? ((uint8_t)layer->out_zp ^ 0x80u) : (uint8_t)layer->out_zp);
    int16_t cmin_s  = (int16_t)(pre_lut_u8 ? ((int32_t)layer->clamp_min - 128) : (int32_t)layer->clamp_min);
    int16_t cmax_s  = (int16_t)(pre_lut_u8 ? ((int32_t)layer->clamp_max - 128) : (int32_t)layer->clamp_max);

    uint32_t k_per_oc  = kh * kw * c_in_g;
    size_t   nib_bytes = (size_t)((k_per_oc + 1u) / 2u);
    size_t   hdr_bytes = grp_quant ? ((size_t)((k_per_oc + group_size - 1u) / group_size) * 2u) : 0u;
    size_t   oc_stride = w_is_4b ? (hdr_bytes + nib_bytes) : (size_t)k_per_oc;
    const uint8_t *epi_bytes = (const uint8_t *)epi_records;
    litenpu_channel_epilogue_t b_rec = load_epilogue(epi_bytes);

    /*
     * Weights for `CONV_TRANSPOSE2D` fallback are stored per output channel `[out_c, kh, kw, c_in_g]`
     * (8-bit bytes, or 2-per-byte 4-bit nibbles with optional group header) so every kernel tap
     * `(kh_i, kw_i)` matching `(oh + pad_t - kh_i * dh) == ih * sh` contributes
     * `(x_s8 - zx_s8) * w_eff`; non-matching / OOB taps contribute `zx_s8 * w_eff`.
     */
    for (uint32_t oh = 0; oh < out_h; ++oh) {
        for (uint32_t ow = 0; ow < out_w; ++ow) {
            uint8_t *dpix = (uint8_t *)dst + ((((size_t)oh * out_w) + (size_t)ow) * d_str);
            for (uint32_t g = 0; g < groups; ++g) {
                for (uint32_t oc_g = 0; oc_g < c_ot_g; ++oc_g) {
                    uint32_t oc = g * c_ot_g + oc_g;
                    litenpu_channel_epilogue_t epi = per_ch
                        ? load_epilogue(epi_bytes + ((size_t)oc * sizeof(litenpu_channel_epilogue_t)))
                        : b_rec;
                    int32_t wzp = (asym_wzp && !grp_quant) ? (int32_t)epi.w_zp : 0;
                    const uint8_t *w_oc = (const uint8_t *)weights + ((size_t)oc * oc_stride);
                    const uint8_t *w_nib_base = w_oc + hdr_bytes;
                    int32_t acc = 0;

                    for (uint32_t kh_i = 0; kh_i < kh; ++kh_i) {
                        int32_t nh = (int32_t)oh + pad_t - (int32_t)(kh_i * dh);
                        int     vh = (nh >= 0) && (((uint32_t)nh % sh) == 0u) && ((nh / (int32_t)sh) < in_h);
                        int32_t ih = vh ? (nh / (int32_t)sh) : -1;

                        for (uint32_t kw_i = 0; kw_i < kw; ++kw_i) {
                            int32_t nw = (int32_t)ow + pad_l - (int32_t)(kw_i * dw);
                            int     vw = vh && (nw >= 0) && (((uint32_t)nw % sw) == 0u) && ((nw / (int32_t)sw) < in_w);
                            uint32_t k_tap_base = (kh_i * kw + kw_i) * c_in_g;
                            const int8_t *spix = vw
                                ? (src +
                                   ((((size_t)(uint32_t)ih * (size_t)layer->in_w) +
                                     (size_t)(uint32_t)(nw / (int32_t)sw)) * s_str) +
                                   ((size_t)g * c_in_g))
                                : NULL;

                            for (uint32_t ic = 0; ic < c_in_g; ++ic) {
                                int32_t xs = vw
                                    ? (int32_t)(int8_t)(in_is_u8 ? (uint8_t)((uint8_t)spix[ic] ^ 0x80u) : (uint8_t)spix[ic])
                                    : zx_s8;
                                uint32_t k_idx = k_tap_base + ic;
                                int32_t  w_eff = 0;
                                if (!w_is_4b) {
                                    uint8_t rw = w_oc[k_idx];
                                    int32_t ws = (int32_t)(int8_t)(w_is_u8 ? (uint8_t)(rw ^ 0x80u) : rw);
                                    w_eff = ws - wzp;
                                } else {
                                    uint8_t rb  = w_nib_base[k_idx >> 1];
                                    uint8_t nib = ((k_idx & 1u) != 0u) ? (uint8_t)(rb >> 4) : (uint8_t)(rb & 0x0Fu);
                                    int32_t ws4 = litenpu_decode_nibble_s4(nib, w_is_u4);
                                    if (grp_quant) {
                                        uint32_t g_col = k_idx / group_size;
                                        uint32_t gm    = 0u;
                                        int32_t  gz    = 0;
                                        litenpu_decode_group_param_u16(w_oc + ((size_t)g_col * 2u), &gm, &gz);
                                        w_eff = (ws4 - gz) * (int32_t)gm;
                                    } else {
                                        w_eff = ws4 - wzp;
                                    }
                                }
                                acc = (int32_t)((uint32_t)acc + (uint32_t)(xs * w_eff));
                            }
                        }
                    }

                    int8_t q_s8 = litenpu_requantize_scalar(
                        acc, epi.effective_bias, epi.mult, epi.rshift, zp_s8, cmin_s, cmax_s
                    );
                    uint8_t pre_b = pre_lut_u8 ? (uint8_t)((uint8_t)q_s8 ^ 0x80u) : (uint8_t)q_s8;
                    dpix[oc] = fused_lut ? lut256[pre_b] : pre_b;
                }
            }
            if ((layer->flags & LITENPU_LAYER_FLAG_STRIDED_OUT) != 0u && d_str > layer->out_c) {
                uint8_t tail_b = fused_lut ? lut256[(uint8_t)layer->out_zp] : (uint8_t)layer->out_zp;
                litenpu_memset(dpix + layer->out_c, (int)tail_b, (size_t)(d_str - layer->out_c));
            }
        }
    }
    return LITENPU_OK;
}

int litenpu_deconv_interleave_ex(
    const litenpu_layer_desc_t *layer,
    uint32_t                    src_c_stride,
    uint32_t                    dst_c_stride,
    const int8_t               *src,
    int8_t                     *dst)
{
    if (layer == NULL || src == NULL || dst == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }

    uint32_t sh = (uint32_t)((layer->reserved1 >> 4) & 0x0Fu);
    uint32_t sw = (uint32_t)(layer->reserved1 & 0x0Fu);
    if (sh == 0u || sw == 0u || layer->out_c == 0u) {
        return LITENPU_ERR_BOUNDS;
    }
    uint32_t sub_phases = sh * sw;
    if (layer->in_c != (layer->out_c * sub_phases)) {
        return LITENPU_ERR_BOUNDS;
    }

    uint32_t crop_t = (layer->pads_packed >> 24) & 0xFFu;
    uint32_t crop_l = (layer->pads_packed >> 16) & 0xFFu;
    uint32_t in_h   = (uint32_t)layer->in_h;
    uint32_t in_w   = (uint32_t)layer->in_w;
    uint32_t out_h  = (uint32_t)layer->out_h;
    uint32_t out_w  = (uint32_t)layer->out_w;
    uint32_t out_c  = (uint32_t)layer->out_c;
    uint32_t s_str  = (src_c_stride == 0u) ? (uint32_t)layer->in_c  : src_c_stride;
    uint32_t d_str  = (dst_c_stride == 0u) ? out_c                  : dst_c_stride;
    uint8_t  zp_b   = (uint8_t)layer->out_zp;

    uint32_t grid_h = in_h * sh;
    uint32_t grid_w = in_w * sw;

    for (uint32_t oh = 0; oh < out_h; ++oh) {
        uint32_t gh = oh + crop_t;
        for (uint32_t ow = 0; ow < out_w; ++ow) {
            uint32_t gw   = ow + crop_l;
            int8_t  *dpix = dst + ((((size_t)oh * out_w) + (size_t)ow) * d_str);
            if (gh >= grid_h || gw >= grid_w) {
                litenpu_memset(dpix, (int)zp_b, (size_t)out_c);
            } else {
                uint32_t ih  = gh / sh;
                uint32_t ph  = gh % sh;
                uint32_t iw  = gw / sw;
                uint32_t pw  = gw % sw;
                uint32_t p   = ph * sw + pw;
                const int8_t *spix = src +
                    ((((size_t)ih * in_w) + (size_t)iw) * s_str) +
                    ((size_t)p * out_c);
                litenpu_memcpy(dpix, spix, (size_t)out_c);
            }
        }
    }
    return LITENPU_OK;
}

/* 7. Dense GEMM & Conv2D CPU Fallback (`W8A8` & `W4A8` Per-Channel / `GROUP_QUANT`) ------------ */

static inline size_t cpu_gemm_ntile_bytes(
    uint32_t tn,
    uint32_t tk,
    uint32_t dma_bytes,
    uint32_t k_padded,
    int      w_is_4b,
    int      grp_quant,
    uint32_t group_size)
{
    if (!w_is_4b) {
        return (size_t)k_padded * (size_t)tn;
    }
    size_t num_kt  = (size_t)(k_padded / tk);
    size_t ktile_b = (size_t)((tn * tk) / 2u);
    if (!grp_quant) {
        return num_kt * ktile_b;
    }
    size_t num_grps = (size_t)((k_padded + group_size - 1u) / group_size);
    size_t hdr_b    = (size_t)((((2u * tn) + dma_bytes - 1u) / dma_bytes) * dma_bytes);
    return (num_grps * hdr_b) + (num_kt * ktile_b);
}

static inline int32_t cpu_read_gemm_w_diff_and_mult(
    const uint8_t *w_nt_base,
    uint32_t       tn,
    uint32_t       tk,
    uint32_t       simd_k,
    uint32_t       lanes_n,
    uint32_t       dma_bytes,
    int            double_k,
    int            w_is_4b,
    int            w_is_u4,
    int            w_is_u8,
    int            grp_quant,
    uint32_t       group_size,
    int32_t        per_ch_wzp,
    uint32_t       nl,
    uint32_t       k_idx,
    uint32_t      *g_mult_out)
{
    if (!w_is_4b) {
        uint32_t ks  = k_idx / simd_k;
        uint32_t s   = k_idx % simd_k;
        uint8_t  raw = w_nt_base[((((size_t)ks * tn) + nl) * simd_k) + s];
        int32_t  ws8 = (int32_t)(int8_t)(w_is_u8 ? (uint8_t)(raw ^ 0x80u) : raw);
        *g_mult_out  = 1u;
        return ws8 - per_ch_wzp;
    }

    uint32_t kt      = k_idx / tk;
    uint32_t kl      = k_idx % tk;
    size_t   ktile_b = (size_t)((tn * tk) / 2u);

    if (!grp_quant) {
        const uint8_t *kt_ptr = w_nt_base + ((size_t)kt * ktile_b);
        int32_t w_s4 = litenpu_read_packed_w4_elem(
            kt_ptr, tn, tk, simd_k, lanes_n, double_k, w_is_u4, nl, kl
        );
        *g_mult_out = 1u;
        return w_s4 - per_ch_wzp;
    }

    uint32_t kt_per_grp = group_size / tk;
    uint32_t g_idx      = kt / kt_per_grp;
    uint32_t sub_kt     = kt % kt_per_grp;
    size_t   hdr_b      = (size_t)((((2u * tn) + dma_bytes - 1u) / dma_bytes) * dma_bytes);
    size_t   grp_stride = hdr_b + ((size_t)kt_per_grp * ktile_b);

    const uint8_t *hdr_ptr = w_nt_base + ((size_t)g_idx * grp_stride);
    uint32_t g_mult = 0u;
    int32_t  g_wzp  = 0;
    litenpu_decode_group_param_u16(hdr_ptr + ((size_t)nl * 2u), &g_mult, &g_wzp);

    const uint8_t *kt_ptr = hdr_ptr + hdr_b + ((size_t)sub_kt * ktile_b);
    int32_t w_s4 = litenpu_read_packed_w4_elem(
        kt_ptr, tn, tk, simd_k, lanes_n, double_k, w_is_u4, nl, kl
    );
    *g_mult_out = g_mult;
    return w_s4 - g_wzp;
}

int litenpu_gemm_ex(
    const litenpu_layer_desc_t *layer,
    const litenpu_hw_caps_t    *caps,
    uint32_t                    src_c_stride,
    uint32_t                    dst_c_stride,
    const int8_t               *src,
    const int8_t               *weights,
    int8_t                     *dst,
    const void                 *epi_records,
    const uint8_t              *lut256)
{
    if (layer == NULL || src == NULL || weights == NULL || dst == NULL || epi_records == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (layer->in_c == 0u || layer->out_c == 0u) {
        return LITENPU_ERR_BOUNDS;
    }

    uint32_t tm        = (caps != NULL && caps->tile_m > 0u)    ? (uint32_t)caps->tile_m    : 16u;
    uint32_t tn        = (caps != NULL && caps->tile_n > 0u)    ? (uint32_t)caps->tile_n    : 16u;
    uint32_t tk        = (caps != NULL && caps->tile_k > 0u)    ? (uint32_t)caps->tile_k    : 16u;
    uint32_t simd_k    = (caps != NULL && caps->simd_k > 0u)    ? (uint32_t)caps->simd_k    : 8u;
    uint32_t lanes_n   = (caps != NULL && caps->lanes_n > 0u)   ? (uint32_t)caps->lanes_n   : 8u;
    uint32_t dma_bytes = (caps != NULL && caps->dma_bytes > 0u) ? (uint32_t)caps->dma_bytes : 16u;

    uint32_t m_rows   = (uint32_t)layer->out_h * (uint32_t)layer->out_w;
    uint32_t k_cols   = (uint32_t)layer->in_c;
    uint32_t out_c    = (uint32_t)layer->out_c;
    uint32_t k_padded = (layer->k_padded >= k_cols)
        ? (uint32_t)layer->k_padded
        : (((k_cols + tk - 1u) / tk) * tk);
    uint32_t n_padded = (layer->n_padded >= out_c)
        ? (uint32_t)layer->n_padded
        : (((out_c + tn - 1u) / tn) * tn);
    uint32_t s_str    = (src_c_stride == 0u) ? k_cols : src_c_stride;
    uint32_t d_str    = (dst_c_stride == 0u) ? out_c  : dst_c_stride;
    int      in_tb    = ((layer->flags & LITENPU_LAYER_FLAG_TILE_BLOCKED_IN)  != 0u) ? 1 : 0;
    int      out_tb   = ((layer->flags & LITENPU_LAYER_FLAG_TILE_BLOCKED_OUT) != 0u) ? 1 : 0;
    uint32_t k_tiles  = k_padded / tk;
    uint32_t n_tiles  = n_padded / tn;

    int in_is_u8   = (layer->in_dtype == (uint8_t)LITENPU_DTYPE_UINT8) ? 1 : 0;
    int w_is_u8    = (layer->w_dtype  == (uint8_t)LITENPU_DTYPE_UINT8) ? 1 : 0;
    int w_is_4b    = (layer->w_dtype  == (uint8_t)LITENPU_DTYPE_INT4 ||
                      layer->w_dtype  == (uint8_t)LITENPU_DTYPE_UINT4) ? 1 : 0;
    int w_is_u4    = (layer->w_dtype  == (uint8_t)LITENPU_DTYPE_UINT4) ? 1 : 0;
    int grp_quant  = ((layer->flags & LITENPU_LAYER_FLAG_GROUP_QUANT) != 0u) ? 1 : 0;
    int per_ch     = ((layer->flags & LITENPU_LAYER_FLAG_PER_CHANNEL_REQ) != 0u) ? 1 : 0;
    int asym_wzp   = ((layer->flags & LITENPU_LAYER_FLAG_ASYM_WEIGHT_ZP) != 0u) ? 1 : 0;
    int fused_lut  = (((layer->flags & LITENPU_LAYER_FLAG_FUSED_LUT) != 0u) && (lut256 != NULL)) ? 1 : 0;
    int pre_lut_u8 = fused_lut
        ? (((layer->reserved5 & LITENPU_SUBFLAG_PRE_LUT_UINT8) != 0u) ? 1 : 0)
        : (((layer->out_dtype & 0xFFu) == (uint16_t)LITENPU_DTYPE_UINT8) ? 1 : 0);

    uint32_t group_size = 0u;
    if (grp_quant) {
        uint8_t grp_shift = (uint8_t)(layer->reserved1 & 0x0Fu);
        if (!w_is_4b || grp_shift < 4u || grp_shift > 7u) {
            return LITENPU_ERR_BOUNDS;
        }
        group_size = 1u << grp_shift;
        if (group_size < tk || (group_size % tk) != 0u) {
            return LITENPU_ERR_BOUNDS;
        }
    }

    int    double_k = litenpu_w4_is_double_k(tk, simd_k, lanes_n, dma_bytes);
    size_t nt_bytes = cpu_gemm_ntile_bytes(tn, tk, dma_bytes, k_padded, w_is_4b, grp_quant, group_size);

    int8_t  zp_s8  = (int8_t)(pre_lut_u8 ? ((uint8_t)layer->out_zp ^ 0x80u) : (uint8_t)layer->out_zp);
    int16_t cmin_s = (int16_t)(pre_lut_u8 ? ((int32_t)layer->clamp_min - 128) : (int32_t)layer->clamp_min);
    int16_t cmax_s = (int16_t)(pre_lut_u8 ? ((int32_t)layer->clamp_max - 128) : (int32_t)layer->clamp_max);

    const uint8_t *epi_bytes = (const uint8_t *)epi_records;
    litenpu_channel_epilogue_t b_rec = load_epilogue(epi_bytes);

    for (uint32_t m = 0u; m < m_rows; ++m) {
        const uint8_t *srow  = (const uint8_t *)src + ((size_t)m * s_str);
        uint8_t       *drow  = (uint8_t *)dst + ((size_t)m * d_str);
        uint32_t       mt    = m / tm;
        uint32_t       mr    = m % tm;

        for (uint32_t oc = 0u; oc < out_c; ++oc) {
            uint32_t nt = oc / tn;
            uint32_t nl = oc % tn;
            const uint8_t *w_nt = (const uint8_t *)weights + ((size_t)nt * nt_bytes);

            litenpu_channel_epilogue_t epi = per_ch
                ? load_epilogue(epi_bytes + ((size_t)oc * sizeof(litenpu_channel_epilogue_t)))
                : b_rec;
            int32_t wzp_ch = (asym_wzp && !grp_quant) ? (int32_t)epi.w_zp : 0;

            int32_t acc = 0;
            if (!grp_quant) {
                for (uint32_t k = 0u; k < k_cols; ++k) {
                    uint8_t xb = in_tb
                        ? ((const uint8_t *)src)[(((size_t)mt * k_tiles + (k / tk)) * tm * tk) + ((size_t)mr * tk) + (k % tk)]
                        : srow[k];
                    int32_t  xs = (int32_t)(int8_t)(in_is_u8 ? (uint8_t)(xb ^ 0x80u) : xb);
                    uint32_t gm = 1u;
                    int32_t  wd = cpu_read_gemm_w_diff_and_mult(
                        w_nt, tn, tk, simd_k, lanes_n, dma_bytes, double_k,
                        w_is_4b, w_is_u4, w_is_u8, 0, 0u, wzp_ch, nl, k, &gm
                    );
                    acc = (int32_t)((uint32_t)acc + (uint32_t)(xs * wd));
                }
            } else {
                for (uint32_t g0 = 0u; g0 < k_cols; g0 += group_size) {
                    uint32_t g_end = ((g0 + group_size) < k_cols) ? (g0 + group_size) : k_cols;
                    int32_t  dot_g = 0;
                    uint32_t gm    = 0u;
                    for (uint32_t k = g0; k < g_end; ++k) {
                        uint8_t xb = in_tb
                            ? ((const uint8_t *)src)[(((size_t)mt * k_tiles + (k / tk)) * tm * tk) + ((size_t)mr * tk) + (k % tk)]
                            : srow[k];
                        int32_t xs = (int32_t)(int8_t)(in_is_u8 ? (uint8_t)(xb ^ 0x80u) : xb);
                        int32_t wd = cpu_read_gemm_w_diff_and_mult(
                            w_nt, tn, tk, simd_k, lanes_n, dma_bytes, double_k,
                            w_is_4b, w_is_u4, w_is_u8, 1, group_size, 0, nl, k, &gm
                        );
                        dot_g += xs * wd;
                    }
                    acc = (int32_t)((uint32_t)acc + (uint32_t)(dot_g * (int32_t)gm));
                }
            }

            int8_t q_s8 = litenpu_requantize_scalar(
                acc, epi.effective_bias, epi.mult, epi.rshift, zp_s8, cmin_s, cmax_s
            );
            uint8_t pre_b = pre_lut_u8 ? (uint8_t)((uint8_t)q_s8 ^ 0x80u) : (uint8_t)q_s8;
            uint8_t y_b   = fused_lut ? lut256[pre_b] : pre_b;
            if (out_tb) {
                ((uint8_t *)dst)[(((size_t)mt * n_tiles + nt) * tm * tn) + ((size_t)mr * tn) + nl] = y_b;
            } else {
                drow[oc] = y_b;
            }
        }
        if (out_tb == 0 && (layer->flags & LITENPU_LAYER_FLAG_STRIDED_OUT) != 0u && d_str > out_c) {
            uint8_t tail_b = fused_lut ? lut256[(uint8_t)layer->out_zp] : (uint8_t)layer->out_zp;
            litenpu_memset(drow + out_c, (int)tail_b, (size_t)(d_str - out_c));
        }
    }
    return LITENPU_OK;
}

int litenpu_conv2d_nhwc_ex(
    const litenpu_layer_desc_t *layer,
    const litenpu_hw_caps_t    *caps,
    uint32_t                    src_c_stride,
    uint32_t                    dst_c_stride,
    const int8_t               *src,
    const int8_t               *weights,
    int8_t                     *dst,
    const void                 *epi_records,
    const uint8_t              *lut256)
{
    if (layer == NULL || src == NULL || weights == NULL || dst == NULL || epi_records == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }

    uint32_t kh = 0u, kw = 0u, sh = 0u, sw = 0u;
    unpack_kernel_layer(layer, &kh, &kw, &sh, &sw);
    if (kh == 0u || kw == 0u || sh == 0u || sw == 0u ||
        layer->in_c == 0u || layer->out_c == 0u) {
        return LITENPU_ERR_BOUNDS;
    }

    uint32_t dh = (uint32_t)((layer->reserved0 >> 4) & 0x0Fu);
    uint32_t dw = (uint32_t)(layer->reserved0 & 0x0Fu);
    if (dh == 0u) {
        dh = 1u;
    }
    if (dw == 0u) {
        dw = 1u;
    }

    uint32_t groups = (uint32_t)layer_aux_u16(layer);
    if (groups == 0u) {
        groups = 1u;
    }
    if ((layer->in_c % groups) != 0u || (layer->out_c % groups) != 0u) {
        return LITENPU_ERR_BOUNDS;
    }

    uint32_t tn        = (caps != NULL && caps->tile_n > 0u)    ? (uint32_t)caps->tile_n    : 16u;
    uint32_t tk        = (caps != NULL && caps->tile_k > 0u)    ? (uint32_t)caps->tile_k    : 16u;
    uint32_t simd_k    = (caps != NULL && caps->simd_k > 0u)    ? (uint32_t)caps->simd_k    : 8u;
    uint32_t lanes_n   = (caps != NULL && caps->lanes_n > 0u)   ? (uint32_t)caps->lanes_n   : 8u;
    uint32_t dma_bytes = (caps != NULL && caps->dma_bytes > 0u) ? (uint32_t)caps->dma_bytes : 16u;

    int32_t pad_t = 0, pad_l = 0;
    unpack_pads_tl(layer->pads_packed, &pad_t, &pad_l);

    int32_t  in_h    = (int32_t)layer->in_h;
    int32_t  in_w    = (int32_t)layer->in_w;
    uint32_t c_in_g  = (uint32_t)layer->in_c  / groups;
    uint32_t c_out_g = (uint32_t)layer->out_c / groups;
    uint32_t n_pad_g = ((c_out_g + tn - 1u) / tn) * tn;
    uint32_t out_h   = (uint32_t)layer->out_h;
    uint32_t out_w   = (uint32_t)layer->out_w;
    uint32_t s_str   = (src_c_stride == 0u) ? (uint32_t)layer->in_c  : src_c_stride;
    uint32_t d_str   = (dst_c_stride == 0u) ? (uint32_t)layer->out_c : dst_c_stride;

    int sp_im2col  = ((layer->flags & LITENPU_LAYER_FLAG_SPATIAL_IM2COL) != 0u) ? 1 : 0;
    int in_is_u8   = (layer->in_dtype == (uint8_t)LITENPU_DTYPE_UINT8) ? 1 : 0;
    int w_is_u8    = (layer->w_dtype  == (uint8_t)LITENPU_DTYPE_UINT8) ? 1 : 0;
    int w_is_4b    = (layer->w_dtype  == (uint8_t)LITENPU_DTYPE_INT4 ||
                      layer->w_dtype  == (uint8_t)LITENPU_DTYPE_UINT4) ? 1 : 0;
    int w_is_u4    = (layer->w_dtype  == (uint8_t)LITENPU_DTYPE_UINT4) ? 1 : 0;
    int grp_quant  = ((layer->flags & LITENPU_LAYER_FLAG_GROUP_QUANT) != 0u) ? 1 : 0;
    int per_ch     = ((layer->flags & LITENPU_LAYER_FLAG_PER_CHANNEL_REQ) != 0u) ? 1 : 0;
    int asym_wzp   = ((layer->flags & LITENPU_LAYER_FLAG_ASYM_WEIGHT_ZP) != 0u) ? 1 : 0;
    int fused_lut  = (((layer->flags & LITENPU_LAYER_FLAG_FUSED_LUT) != 0u) && (lut256 != NULL)) ? 1 : 0;
    int pre_lut_u8 = fused_lut
        ? (((layer->reserved5 & LITENPU_SUBFLAG_PRE_LUT_UINT8) != 0u) ? 1 : 0)
        : (((layer->out_dtype & 0xFFu) == (uint16_t)LITENPU_DTYPE_UINT8) ? 1 : 0);

    uint32_t c_k_step = sp_im2col ? (((c_in_g + tk - 1u) / tk) * tk) : c_in_g;
    uint32_t k_total  = kh * kw * c_k_step;
    uint32_t k_padded = (layer->k_padded >= k_total)
        ? (uint32_t)layer->k_padded
        : (((k_total + tk - 1u) / tk) * tk);

    uint32_t group_size = 0u;
    if (grp_quant) {
        uint8_t grp_shift = (uint8_t)(layer->reserved1 & 0x0Fu);
        if (!w_is_4b || grp_shift < 4u || grp_shift > 7u) {
            return LITENPU_ERR_BOUNDS;
        }
        group_size = 1u << grp_shift;
        if (group_size < tk || (group_size % tk) != 0u) {
            return LITENPU_ERR_BOUNDS;
        }
    }

    int    double_k   = litenpu_w4_is_double_k(tk, simd_k, lanes_n, dma_bytes);
    size_t nt_bytes   = cpu_gemm_ntile_bytes(tn, tk, dma_bytes, k_padded, w_is_4b, grp_quant, group_size);
    size_t w_grp_step = (size_t)(n_pad_g / tn) * nt_bytes;

    uint8_t in_zp_b = (uint8_t)layer->in_zp;
    int8_t  zp_s8   = (int8_t)(pre_lut_u8 ? ((uint8_t)layer->out_zp ^ 0x80u) : (uint8_t)layer->out_zp);
    int16_t cmin_s  = (int16_t)(pre_lut_u8 ? ((int32_t)layer->clamp_min - 128) : (int32_t)layer->clamp_min);
    int16_t cmax_s  = (int16_t)(pre_lut_u8 ? ((int32_t)layer->clamp_max - 128) : (int32_t)layer->clamp_max);

    const uint8_t *epi_bytes = (const uint8_t *)epi_records;
    litenpu_channel_epilogue_t b_rec = load_epilogue(epi_bytes);

    for (uint32_t oh = 0u; oh < out_h; ++oh) {
        for (uint32_t ow = 0u; ow < out_w; ++ow) {
            uint8_t *dpix = (uint8_t *)dst + ((((size_t)oh * out_w) + ow) * d_str);

            for (uint32_t g = 0u; g < groups; ++g) {
                const uint8_t *w_grp = (const uint8_t *)weights + ((size_t)g * w_grp_step);
                uint32_t c_in_off = sp_im2col
                    ? (g * (((c_in_g + tk - 1u) / tk) * tk))
                    : (g * c_in_g);

                for (uint32_t oc_g = 0u; oc_g < c_out_g; ++oc_g) {
                    uint32_t nt = oc_g / tn;
                    uint32_t nl = oc_g % tn;
                    const uint8_t *w_nt = w_grp + ((size_t)nt * nt_bytes);

                    size_t epi_idx = (groups > 1u && layer->n_padded >= (groups * n_pad_g))
                        ? ((size_t)g * n_pad_g + oc_g)
                        : ((size_t)g * c_out_g + oc_g);
                    litenpu_channel_epilogue_t epi = per_ch
                        ? load_epilogue(epi_bytes + (epi_idx * sizeof(litenpu_channel_epilogue_t)))
                        : b_rec;
                    int32_t wzp_ch = (asym_wzp && !grp_quant) ? (int32_t)epi.w_zp : 0;

                    int32_t acc = 0;
                    for (uint32_t kh_i = 0u; kh_i < kh; ++kh_i) {
                        int32_t ih = (int32_t)(oh * sh + kh_i * dh) - pad_t;
                        for (uint32_t kw_i = 0u; kw_i < kw; ++kw_i) {
                            int32_t  iw    = (int32_t)(ow * sw + kw_i * dw) - pad_l;
                            int      inb   = (ih >= 0 && ih < in_h && iw >= 0 && iw < in_w) ? 1 : 0;
                            uint32_t k_tap = (kh_i * kw + kw_i) * c_k_step;
                            const uint8_t *spix = inb
                                ? ((const uint8_t *)src +
                                   ((((size_t)(uint32_t)ih * (size_t)layer->in_w) +
                                     (size_t)(uint32_t)iw) * s_str) + c_in_off)
                                : NULL;

                            for (uint32_t ic = 0u; ic < c_in_g; ++ic) {
                                uint8_t  rx = inb ? spix[ic] : in_zp_b;
                                int32_t  xs = (int32_t)(int8_t)(in_is_u8 ? (uint8_t)(rx ^ 0x80u) : rx);
                                uint32_t gm = 1u;
                                int32_t  wd = cpu_read_gemm_w_diff_and_mult(
                                    w_nt, tn, tk, simd_k, lanes_n, dma_bytes, double_k,
                                    w_is_4b, w_is_u4, w_is_u8, grp_quant, group_size, wzp_ch,
                                    nl, k_tap + ic, &gm
                                );
                                int32_t contrib = grp_quant ? ((xs * wd) * (int32_t)gm) : (xs * wd);
                                acc = (int32_t)((uint32_t)acc + (uint32_t)contrib);
                            }
                        }
                    }

                    int8_t q_s8 = litenpu_requantize_scalar(
                        acc, epi.effective_bias, epi.mult, epi.rshift, zp_s8, cmin_s, cmax_s
                    );
                    uint8_t pre_b = pre_lut_u8 ? (uint8_t)((uint8_t)q_s8 ^ 0x80u) : (uint8_t)q_s8;
                    dpix[g * c_out_g + oc_g] = fused_lut ? lut256[pre_b] : pre_b;
                }
            }

            if ((layer->flags & LITENPU_LAYER_FLAG_STRIDED_OUT) != 0u && d_str > layer->out_c) {
                uint8_t tail_b = fused_lut ? lut256[(uint8_t)layer->out_zp] : (uint8_t)layer->out_zp;
                litenpu_memset(dpix + layer->out_c, (int)tail_b, (size_t)(d_str - layer->out_c));
            }
        }
    }
    return LITENPU_OK;
}

/* 8. Extended Operators (`0x24..0x29`: ResizeBilinear, D2S, GroupNorm, Reduce, Where, PReLU) --- */

static uint32_t ops_resize_coord_q16(uint32_t out_i, uint32_t in_sz, uint32_t out_sz, uint8_t coord_mode)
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
        q16 = (int64_t)ops_udiv64(num, (uint64_t)(out_sz - 1u));
    } else if (coord_mode == (uint8_t)LITENPU_RESIZE_COORD_ASYMMETRIC) {
        num = (uint64_t)out_i * (uint64_t)in_sz * 65536ULL;
        q16 = (int64_t)ops_udiv64(num, (uint64_t)out_sz);
    } else {
        num = ((uint64_t)out_i * 2ULL + 1ULL) * (uint64_t)in_sz * 32768ULL;
        q16 = (int64_t)ops_udiv64(num, (uint64_t)out_sz) - 32768LL;
    }
    if (q16 < 0) {
        return 0u;
    }
    if (q16 > max_q16) {
        return (uint32_t)max_q16;
    }
    return (uint32_t)q16;
}

int litenpu_resize_bilinear_nhwc_ex(
    const litenpu_layer_desc_t *layer,
    uint32_t                    src_c_stride,
    uint32_t                    dst_c_stride,
    const int8_t               *src,
    int8_t                     *dst,
    const void                 *epi_record)
{
    if (layer == NULL || src == NULL || dst == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    uint32_t in_h   = (uint32_t)layer->in_h;
    uint32_t in_w   = (uint32_t)layer->in_w;
    uint32_t in_c   = (uint32_t)layer->in_c;
    uint32_t out_h  = (uint32_t)layer->out_h;
    uint32_t out_w  = (uint32_t)layer->out_w;
    if (layer->out_c == 0u || (uint32_t)layer->out_c != in_c) {
        return LITENPU_ERR_BOUNDS;
    }
    uint32_t out_c  = (uint32_t)layer->out_c;
    uint32_t s_str  = (src_c_stride == 0u) ? in_c  : src_c_stride;
    uint32_t d_str  = (dst_c_stride == 0u) ? out_c : dst_c_stride;
    if (in_h == 0u || in_w == 0u || in_c == 0u || out_h == 0u || out_w == 0u ||
        s_str < in_c || d_str < out_c) {
        return LITENPU_ERR_BOUNDS;
    }

    uint8_t rmode       = layer->reserved0;
    int     is_bilinear = ((rmode & (uint8_t)LITENPU_RESIZE_MODE_BILINEAR) != 0u) ? 1 : 0;
    uint8_t coord_mode  = (uint8_t)(rmode & (uint8_t)~LITENPU_RESIZE_MODE_BILINEAR);
    int     in_is_u8    = (layer->in_dtype == (uint8_t)LITENPU_DTYPE_UINT8) ? 1 : 0;
    uint8_t out_dt      = (uint8_t)(layer->out_dtype & 0xFFu);
    int     out_is_u8   = (out_dt == (uint8_t)LITENPU_DTYPE_UINT8) ? 1 : 0;
    int32_t out_zp_v    = out_is_u8 ? (int32_t)(uint8_t)layer->out_zp : (int32_t)layer->out_zp;
    int     do_req      = (((layer->reserved1 & 0x0Fu) != 0u) && (epi_record != NULL)) ? 1 : 0;
    litenpu_channel_epilogue_t epi = { 0, 1, 0u, 0, { 0u, 0u } };
    if (do_req) {
        epi = load_epilogue(epi_record);
    }

    for (uint32_t oh = 0u; oh < out_h; ++oh) {
        uint32_t y_q16 = ops_resize_coord_q16(oh, in_h, out_h, coord_mode);
        for (uint32_t ow = 0u; ow < out_w; ++ow) {
            uint32_t x_q16 = ops_resize_coord_q16(ow, in_w, out_w, coord_mode);
            uint8_t *dpix  = (uint8_t *)dst + ((((size_t)oh * out_w) + ow) * d_str);

            if (is_bilinear) {
                uint32_t y0   = y_q16 >> 16;
                uint32_t y1   = ((y0 + 1u) < in_h) ? (y0 + 1u) : (in_h - 1u);
                int64_t  wy   = (int64_t)(y_q16 & 0xFFFFu);
                int64_t  w0_y = 65536LL - wy;
                uint32_t x0   = x_q16 >> 16;
                uint32_t x1   = ((x0 + 1u) < in_w) ? (x0 + 1u) : (in_w - 1u);
                int64_t  wx   = (int64_t)(x_q16 & 0xFFFFu);
                int64_t  w0_x = 65536LL - wx;
                const int8_t *p00 = src + ((((size_t)y0 * in_w) + x0) * s_str);
                const int8_t *p01 = src + ((((size_t)y0 * in_w) + x1) * s_str);
                const int8_t *p10 = src + ((((size_t)y1 * in_w) + x0) * s_str);
                const int8_t *p11 = src + ((((size_t)y1 * in_w) + x1) * s_str);
                for (uint32_t c = 0u; c < in_c; ++c) {
                    int64_t v00  = (int64_t)decode_elem(p00[c], in_is_u8);
                    int64_t v01  = (int64_t)decode_elem(p01[c], in_is_u8);
                    int64_t v10  = (int64_t)decode_elem(p10[c], in_is_u8);
                    int64_t v11  = (int64_t)decode_elem(p11[c], in_is_u8);
                    int64_t row0 = (((v00 * w0_x) + (v01 * wx)) + 32768LL) >> 16;
                    int64_t row1 = (((v10 * w0_x) + (v11 * wx)) + 32768LL) >> 16;
                    int64_t outv = (((row0 * w0_y) + (row1 * wy)) + 32768LL) >> 16;
                    if (do_req) {
                        dpix[c] = requantize_to_byte(
                            (int32_t)outv, epi.effective_bias, epi.mult, epi.rshift,
                            out_zp_v, layer->clamp_min, layer->clamp_max);
                    } else {
                        if (outv < (int64_t)layer->clamp_min) {
                            outv = (int64_t)layer->clamp_min;
                        }
                        if (outv > (int64_t)layer->clamp_max) {
                            outv = (int64_t)layer->clamp_max;
                        }
                        dpix[c] = (uint8_t)(int32_t)outv;
                    }
                }
            } else {
                uint32_t yi = (coord_mode == (uint8_t)LITENPU_RESIZE_COORD_ASYMMETRIC)
                    ? (y_q16 >> 16)
                    : ((y_q16 + 32768u) >> 16);
                uint32_t xi = (coord_mode == (uint8_t)LITENPU_RESIZE_COORD_ASYMMETRIC)
                    ? (x_q16 >> 16)
                    : ((x_q16 + 32768u) >> 16);
                if (yi >= in_h) {
                    yi = in_h - 1u;
                }
                if (xi >= in_w) {
                    xi = in_w - 1u;
                }
                const int8_t *spix = src + ((((size_t)yi * in_w) + xi) * s_str);
                for (uint32_t c = 0u; c < in_c; ++c) {
                    int32_t v = decode_elem(spix[c], in_is_u8);
                    if (do_req) {
                        dpix[c] = requantize_to_byte(
                            v, epi.effective_bias, epi.mult, epi.rshift,
                            out_zp_v, layer->clamp_min, layer->clamp_max);
                    } else {
                        if (v < layer->clamp_min) {
                            v = layer->clamp_min;
                        }
                        if (v > layer->clamp_max) {
                            v = layer->clamp_max;
                        }
                        dpix[c] = (uint8_t)v;
                    }
                }
            }
        }
    }
    return LITENPU_OK;
}

int litenpu_depth_to_space_ex(
    const litenpu_layer_desc_t *layer,
    uint32_t                    src_c_stride,
    uint32_t                    dst_c_stride,
    const int8_t               *src,
    int8_t                     *dst)
{
    if (layer == NULL || src == NULL || dst == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    uint32_t in_h  = (uint32_t)layer->in_h;
    uint32_t in_w  = (uint32_t)layer->in_w;
    uint32_t in_c  = (uint32_t)layer->in_c;
    uint32_t out_h = (uint32_t)layer->out_h;
    uint32_t out_w = (uint32_t)layer->out_w;
    uint32_t out_c = (uint32_t)layer->out_c;
    uint32_t s_str = (src_c_stride == 0u) ? in_c : src_c_stride;
    uint32_t d_str = (dst_c_stride == 0u) ? out_c : dst_c_stride;
    uint32_t bs    = (layer_aux_u16(layer) > 0u) ? (uint32_t)layer_aux_u16(layer) : (uint32_t)layer->reserved1;
    int      is_crd = ((layer->reserved0 & (uint8_t)LITENPU_D2S_FLAG_CRD) != 0u) ? 1 : 0;
    int      is_s2d = ((layer->reserved0 & (uint8_t)LITENPU_D2S_FLAG_S2D) != 0u) ? 1 : 0;

    if (in_h == 0u || in_w == 0u || in_c == 0u || out_h == 0u || out_w == 0u || out_c == 0u ||
        bs == 0u || s_str < in_c || d_str < out_c) {
        return LITENPU_ERR_BOUNDS;
    }

    if (is_s2d) {
        if ((in_h % bs) != 0u || (in_w % bs) != 0u ||
            out_h != (in_h / bs) || out_w != (in_w / bs) || out_c != (in_c * bs * bs)) {
            return LITENPU_ERR_BOUNDS;
        }
        for (uint32_t oh = 0u; oh < out_h; ++oh) {
            for (uint32_t ow = 0u; ow < out_w; ++ow) {
                int8_t *dpix = dst + ((((size_t)oh * out_w) + ow) * d_str);
                for (uint32_t rh = 0u; rh < bs; ++rh) {
                    uint32_t ih = oh * bs + rh;
                    for (uint32_t rw = 0u; rw < bs; ++rw) {
                        uint32_t      iw   = ow * bs + rw;
                        const int8_t *spix = src + ((((size_t)ih * in_w) + iw) * s_str);
                        litenpu_memcpy(dpix + ((size_t)(rh * bs + rw) * in_c), spix, (size_t)in_c);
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
    for (uint32_t ih = 0u; ih < in_h; ++ih) {
        for (uint32_t iw = 0u; iw < in_w; ++iw) {
            const int8_t *spix = src + ((((size_t)ih * in_w) + iw) * s_str);
            for (uint32_t rh = 0u; rh < bs; ++rh) {
                uint32_t oh = ih * bs + rh;
                for (uint32_t rw = 0u; rw < bs; ++rw) {
                    uint32_t ow = iw * bs + rw;
                    int8_t  *dpix = dst + ((((size_t)oh * out_w) + ow) * d_str);
                    for (uint32_t c = 0u; c < out_c; ++c) {
                        uint32_t sc = is_crd
                            ? (((c * bs + rh) * bs) + rw)
                            : ((((rh * bs + rw) * out_c) + c));
                        dpix[c] = spix[sc];
                    }
                }
            }
        }
    }
    return LITENPU_OK;
}

int litenpu_groupnorm_ex(
    const litenpu_layer_desc_t *layer,
    uint32_t                    src_c_stride,
    uint32_t                    dst_c_stride,
    const int8_t               *src,
    const void                 *gn_params,
    int8_t                     *dst)
{
    if (layer == NULL || src == NULL || dst == NULL || gn_params == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    uint32_t in_h    = (layer->in_h > 0u) ? (uint32_t)layer->in_h : 1u;
    uint32_t in_w    = (layer->in_w > 0u) ? (uint32_t)layer->in_w : 1u;
    uint32_t in_c    = (uint32_t)layer->in_c;
    uint32_t g_cnt   = (layer_aux_u16(layer) > 0u) ? (uint32_t)layer_aux_u16(layer) : 1u;
    uint32_t s_str   = (src_c_stride == 0u) ? in_c : src_c_stride;
    uint32_t d_str   = (dst_c_stride == 0u) ? in_c : dst_c_stride;
    if (in_c == 0u || (in_c % g_cnt) != 0u || s_str < in_c || d_str < in_c) {
        return LITENPU_ERR_BOUNDS;
    }

    uint32_t hw       = in_h * in_w;
    uint32_t c_per_g  = in_c / g_cnt;
    uint64_t n_elems  = (uint64_t)hw * (uint64_t)c_per_g;
    int      in_is_u8 = (layer->in_dtype == (uint8_t)LITENPU_DTYPE_UINT8) ? 1 : 0;
    uint8_t  out_dt   = (uint8_t)(layer->out_dtype & 0xFFu);
    int      out_is_u8 = (out_dt == (uint8_t)LITENPU_DTYPE_UINT8) ? 1 : 0;
    int32_t  in_zp_v  = in_is_u8  ? (int32_t)(uint8_t)layer->in_zp  : (int32_t)layer->in_zp;
    int32_t  out_zp_v = out_is_u8 ? (int32_t)(uint8_t)layer->out_zp : (int32_t)layer->out_zp;
    const uint8_t *p_gn    = (const uint8_t *)gn_params;
    uint32_t       raw_eps = ops_load_le32(p_gn);
    uint32_t       eff_eps = (raw_eps == 0u) ? 1u : raw_eps;
    const uint8_t *gb_base = p_gn + 16u;

    for (uint32_t g = 0u; g < g_cnt; ++g) {
        uint32_t c0    = g * c_per_g;
        uint32_t c1    = c0 + c_per_g;
        int64_t  sum_d = 0;

        for (uint32_t p = 0u; p < hw; ++p) {
            const int8_t *srow = src + ((size_t)p * s_str);
            for (uint32_t c = c0; c < c1; ++c) {
                sum_d += (int64_t)(decode_elem(srow[c], in_is_u8) - in_zp_v);
            }
        }
        int64_t  num_m   = sum_d * 256LL;
        uint64_t abs_m   = (num_m >= 0) ? (uint64_t)num_m : (uint64_t)(-num_m);
        uint64_t q_m     = ops_udiv64(abs_m + (n_elems >> 1), n_elems);
        int64_t  mean_q8 = (num_m >= 0) ? (int64_t)q_m : -(int64_t)q_m;

        uint64_t sum_sq = 0u;
        for (uint32_t p = 0u; p < hw; ++p) {
            const int8_t *srow = src + ((size_t)p * s_str);
            for (uint32_t c = c0; c < c1; ++c) {
                int64_t  d_c      = (int64_t)(decode_elem(srow[c], in_is_u8) - in_zp_v);
                int64_t  diff_q8  = (d_c * 256LL) - mean_q8;
                uint64_t abs_diff = (diff_q8 < 0) ? (uint64_t)(-diff_q8) : (uint64_t)diff_q8;
                sum_sq += abs_diff * abs_diff;
            }
        }

        uint64_t var_q16 = ops_udiv64(sum_sq + (n_elems >> 1), n_elems) + (uint64_t)eff_eps;
        uint64_t std_q16 = litenpu_isqrt_u64(var_q16 << 16);
        if (std_q16 == 0u) {
            std_q16 = 1u;
        }
        uint64_t inv_std_q20 = ops_udiv64((1ULL << 36) + (std_q16 >> 1), std_q16);

        for (uint32_t p = 0u; p < hw; ++p) {
            const int8_t *srow = src + ((size_t)p * s_str);
            uint8_t      *drow = (uint8_t *)dst + ((size_t)p * d_str);
            for (uint32_t c = c0; c < c1; ++c) {
                int64_t gamma_q16 = (int64_t)(int32_t)ops_load_le32(gb_base + ((size_t)c * 8u));
                int64_t beta_q16  = (int64_t)(int32_t)ops_load_le32(gb_base + ((size_t)c * 8u) + 4u);
                int64_t d_c       = (int64_t)(decode_elem(srow[c], in_is_u8) - in_zp_v);
                int64_t diff_q8   = (d_c * 256LL) - mean_q8;
                int64_t prod_norm = diff_q8 * (int64_t)inv_std_q20;
                int64_t norm_q16  = (prod_norm + (1LL << 11)) >> 12;
                int64_t acc_q32   = (norm_q16 * gamma_q16) + (beta_q16 * 65536LL);
                int64_t q_sc      = ((acc_q32 + (1LL << 31)) >> 32) + (int64_t)out_zp_v;
                if (q_sc < (int64_t)layer->clamp_min) {
                    q_sc = (int64_t)layer->clamp_min;
                }
                if (q_sc > (int64_t)layer->clamp_max) {
                    q_sc = (int64_t)layer->clamp_max;
                }
                drow[c] = (uint8_t)(int32_t)q_sc;
            }
        }
    }
    return LITENPU_OK;
}

int litenpu_reduce_op_ex(
    const litenpu_layer_desc_t *layer,
    uint32_t                    src_c_stride,
    uint32_t                    dst_c_stride,
    const int8_t               *src,
    int8_t                     *dst,
    const void                 *epi_record)
{
    if (layer == NULL || src == NULL || dst == NULL || epi_record == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    uint32_t in_h   = (layer->in_h > 0u) ? (uint32_t)layer->in_h : 1u;
    uint32_t in_w   = (layer->in_w > 0u) ? (uint32_t)layer->in_w : 1u;
    uint32_t in_c   = (uint32_t)layer->in_c;
    uint32_t out_h  = (layer->out_h > 0u) ? (uint32_t)layer->out_h : 1u;
    uint32_t out_w  = (layer->out_w > 0u) ? (uint32_t)layer->out_w : 1u;
    uint32_t out_c  = (uint32_t)layer->out_c;
    uint32_t s_str  = (src_c_stride == 0u) ? in_c : src_c_stride;
    uint32_t d_str  = (dst_c_stride == 0u) ? out_c : dst_c_stride;
    if (in_c == 0u || out_c == 0u || s_str < in_c || d_str < out_c) {
        return LITENPU_ERR_BOUNDS;
    }

    uint8_t rmode = layer->reserved0;
    uint8_t amask = layer->reserved1;
    int     ax_h  = ((amask & 1u) != 0u) ? 1 : 0;
    int     ax_w  = ((amask & 2u) != 0u) ? 1 : 0;
    int     ax_c  = ((amask & 4u) != 0u) ? 1 : 0;
    int     in_is_u8  = (layer->in_dtype == (uint8_t)LITENPU_DTYPE_UINT8) ? 1 : 0;
    uint8_t out_dt    = (uint8_t)(layer->out_dtype & 0xFFu);
    int     out_is_u8 = (out_dt == (uint8_t)LITENPU_DTYPE_UINT8) ? 1 : 0;
    int32_t out_zp_v  = out_is_u8 ? (int32_t)(uint8_t)layer->out_zp : (int32_t)layer->out_zp;
    litenpu_channel_epilogue_t epi = load_epilogue(epi_record);

    for (uint32_t oh = 0u; oh < out_h; ++oh) {
        uint32_t h_s = ax_h ? 0u : oh;
        uint32_t h_e = ax_h ? in_h : (oh + 1u);
        for (uint32_t ow = 0u; ow < out_w; ++ow) {
            uint32_t w_s  = ax_w ? 0u : ow;
            uint32_t w_e  = ax_w ? in_w : (ow + 1u);
            uint8_t *dpix = (uint8_t *)dst + ((((size_t)oh * out_w) + ow) * d_str);
            for (uint32_t oc = 0u; oc < out_c; ++oc) {
                uint32_t c_s = ax_c ? 0u : oc;
                uint32_t c_e = ax_c ? in_c : (oc + 1u);
                int64_t  val = (rmode == (uint8_t)LITENPU_REDUCE_MODE_MAX)
                    ? -2147483647LL
                    : ((rmode == (uint8_t)LITENPU_REDUCE_MODE_MIN) ? 2147483647LL : 0LL);

                for (uint32_t h = h_s; h < h_e; ++h) {
                    for (uint32_t w = w_s; w < w_e; ++w) {
                        const int8_t *spix = src + ((((size_t)h * in_w) + w) * s_str);
                        for (uint32_t c = c_s; c < c_e; ++c) {
                            int64_t v = (int64_t)decode_elem(spix[c], in_is_u8);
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

                int64_t acc    = val + (int64_t)epi.effective_bias;
                uint8_t sh     = (epi.rshift > 62u) ? 0u : epi.rshift;
                int64_t prod   = (epi.rshift > 62u) ? 0 : (acc * (int64_t)epi.mult);
                int64_t nudged = (sh > 0u) ? (prod + ((int64_t)1 << (sh - 1u))) : prod;
                int64_t scaled = ((sh > 0u) ? (nudged >> sh) : nudged) + (int64_t)out_zp_v;
                if (scaled < (int64_t)layer->clamp_min) {
                    scaled = (int64_t)layer->clamp_min;
                }
                if (scaled > (int64_t)layer->clamp_max) {
                    scaled = (int64_t)layer->clamp_max;
                }
                dpix[oc] = (uint8_t)(int32_t)scaled;
            }
        }
    }
    return LITENPU_OK;
}

static size_t ops_where_offset(
    uint32_t h,
    uint32_t w,
    uint32_t c,
    uint32_t out_w,
    uint32_t bcode,
    uint32_t row_str,
    uint32_t elem_b)
{
    if (bcode == 1u) {
        return (size_t)c * elem_b;
    }
    if (bcode == 2u) {
        return (((size_t)h * out_w) + w) * row_str;
    }
    if (bcode == 3u) {
        return 0u;
    }
    return ((((size_t)h * out_w) + w) * row_str) + ((size_t)c * elem_b);
}

int litenpu_where_select_ex(
    const litenpu_layer_desc_t *layer,
    uint32_t                    cond_stride,
    const int8_t               *cond,
    const int8_t               *x_ptr,
    const int8_t               *y_ptr,
    const uint8_t              *x_lut,
    const uint8_t              *y_lut,
    uint32_t                    dst_c_stride,
    int8_t                     *dst)
{
    if (layer == NULL || cond == NULL || dst == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    uint8_t sflags   = layer->reserved0;
    int     x_scalar = ((sflags & 1u) != 0u) ? 1 : 0;
    int     y_scalar = ((sflags & 2u) != 0u) ? 1 : 0;
    int     cond_i32 = ((sflags & 4u) != 0u) ? 1 : 0;
    if ((!x_scalar && x_ptr == NULL) || (!y_scalar && y_ptr == NULL)) {
        return LITENPU_ERR_NULL_PTR;
    }

    uint32_t out_h = (layer->out_h > 0u) ? (uint32_t)layer->out_h : 1u;
    uint32_t out_w = (layer->out_w > 0u) ? (uint32_t)layer->out_w : 1u;
    uint32_t out_c = (uint32_t)layer->out_c;
    uint32_t d_str = (dst_c_stride == 0u) ? out_c : dst_c_stride;
    if (out_c == 0u || d_str < out_c) {
        return LITENPU_ERR_BOUNDS;
    }

    uint16_t bmask      = layer_aux_u16(layer);
    uint32_t cond_bcast = (uint32_t)(bmask & 0x3u);
    uint32_t x_bcast    = (uint32_t)((bmask >> 2) & 0x3u);
    uint32_t y_bcast    = (uint32_t)((bmask >> 4) & 0x3u);

    uint32_t cond_eb = cond_i32 ? 4u : 1u;
    uint32_t cond_c  = (cond_bcast == 2u || cond_bcast == 3u) ? 1u : out_c;
    if (cond_stride != 0u && cond_stride < (cond_c * cond_eb)) {
        return LITENPU_ERR_BOUNDS;
    }
    uint32_t c_str   = (cond_stride > 0u) ? cond_stride : (cond_c * cond_eb);

    uint32_t x_c     = (x_bcast == 2u || x_bcast == 3u) ? 1u : out_c;
    uint32_t x_str   = (layer->kernel_packed > 0u) ? (uint32_t)layer->kernel_packed : x_c;
    uint32_t y_c     = (y_bcast == 2u || y_bcast == 3u) ? 1u : out_c;
    uint32_t y_str   = (layer->weight_pkg_off > 0u) ? layer->weight_pkg_off : y_c;
    if ((!x_scalar && x_str < x_c) || (!y_scalar && y_str < y_c)) {
        return LITENPU_ERR_BOUNDS;
    }

    const uint8_t *cp = (const uint8_t *)cond;
    const uint8_t *xp = (const uint8_t *)x_ptr;
    const uint8_t *yp = (const uint8_t *)y_ptr;

    for (uint32_t h = 0u; h < out_h; ++h) {
        for (uint32_t w = 0u; w < out_w; ++w) {
            uint8_t *dpix = (uint8_t *)dst + ((((size_t)h * out_w) + w) * d_str);
            for (uint32_t c = 0u; c < out_c; ++c) {
                size_t coff   = ops_where_offset(h, w, c, out_w, cond_bcast, c_str, cond_eb);
                int    pick_x = cond_i32 ? (ops_load_le32(cp + coff) != 0u) : (cp[coff] != 0u);
                if (pick_x) {
                    uint8_t xv;
                    if (x_scalar) {
                        xv = layer->reserved1;
                    } else {
                        xv = xp[ops_where_offset(h, w, c, out_w, x_bcast, x_str, 1u)];
                        if (x_lut != NULL) {
                            xv = x_lut[xv];
                        }
                    }
                    dpix[c] = xv;
                } else {
                    uint8_t yv;
                    if (y_scalar) {
                        yv = layer->reserved2;
                    } else {
                        yv = yp[ops_where_offset(h, w, c, out_w, y_bcast, y_str, 1u)];
                        if (y_lut != NULL) {
                            yv = y_lut[yv];
                        }
                    }
                    dpix[c] = yv;
                }
            }
        }
    }
    return LITENPU_OK;
}

int litenpu_prelu_ex(
    const litenpu_layer_desc_t *layer,
    uint32_t                    src_c_stride,
    uint32_t                    dst_c_stride,
    const int8_t               *src,
    const void                 *slopes_q16,
    int8_t                     *dst,
    const void                 *epi_record)
{
    if (layer == NULL || src == NULL || dst == NULL || slopes_q16 == NULL || epi_record == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    uint32_t m_rows    = ((layer->out_h > 0u) ? (uint32_t)layer->out_h : 1u) *
                         ((layer->out_w > 0u) ? (uint32_t)layer->out_w : 1u);
    uint32_t ch        = (uint32_t)layer->out_c;
    uint32_t s_str     = (src_c_stride == 0u) ? ch : src_c_stride;
    uint32_t d_str     = (dst_c_stride == 0u) ? ch : dst_c_stride;
    if (ch == 0u || s_str < ch || d_str < ch) {
        return LITENPU_ERR_BOUNDS;
    }

    int      in_is_u8  = (layer->in_dtype == (uint8_t)LITENPU_DTYPE_UINT8) ? 1 : 0;
    uint8_t  out_dt    = (uint8_t)(layer->out_dtype & 0xFFu);
    int      out_is_u8 = (out_dt == (uint8_t)LITENPU_DTYPE_UINT8) ? 1 : 0;
    int64_t  out_zp_v  = (int64_t)(out_is_u8 ? (int32_t)(uint8_t)layer->out_zp : (int32_t)layer->out_zp);
    litenpu_channel_epilogue_t rec = load_epilogue(epi_record);
    int64_t  eff_in_zp = -(int64_t)rec.effective_bias;
    int64_t  pos_mult  = (int64_t)rec.mult;
    uint8_t  pos_rsh   = rec.rshift;
    if (pos_rsh > 62u) {
        return LITENPU_ERR_BOUNDS;
    }
    int64_t  rnd_pos   = (pos_rsh > 0u) ? ((int64_t)1 << (pos_rsh - 1u)) : 0;
    const uint8_t *sl_raw = (const uint8_t *)slopes_q16;

    for (uint32_t m = 0u; m < m_rows; ++m) {
        const int8_t *srow = src + ((size_t)m * s_str);
        uint8_t      *drow = (uint8_t *)dst + ((size_t)m * d_str);
        for (uint32_t c = 0u; c < ch; ++c) {
            int64_t d = (int64_t)decode_elem(srow[c], in_is_u8) - eff_in_zp;
            int64_t q_val;
            if (d >= 0) {
                int64_t prod = d * pos_mult;
                q_val = ((pos_rsh > 0u) ? ((prod + rnd_pos) >> pos_rsh) : prod) + out_zp_v;
            } else {
                int64_t sl_q16 = (int64_t)(int32_t)ops_load_le32(sl_raw + ((size_t)c * 4u));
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
            if (q_val < (int64_t)layer->clamp_min) {
                q_val = (int64_t)layer->clamp_min;
            }
            if (q_val > (int64_t)layer->clamp_max) {
                q_val = (int64_t)layer->clamp_max;
            }
            drow[c] = (uint8_t)(int32_t)q_val;
        }
    }
    return LITENPU_OK;
}
