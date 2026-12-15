/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * LiteNPU IEEE CRC32, HW_CAPS & HWFeature verification, CPU fallback dispatcher,
 * topological graph executor, and boundary-only cache coherency state machine (Unit U6).
 */

#include "litenpu_runtime_internal.h"

/* Compact 16-entry nibble IEEE 802.3 CRC32 lookup table (64 bytes .rodata) */
static const uint32_t k_crc32_nibble_tbl[16] = {
    0x00000000u, 0x1DB71064u, 0x3B6E20C8u, 0x26D930ACu,
    0x76DC4190u, 0x6B6B51F4u, 0x4DB26158u, 0x5005713Cu,
    0xEDB88320u, 0xF00F9344u, 0xD6D6A3E8u, 0xCB61B38Cu,
    0x9B64C2B0u, 0x86D3D2D4u, 0xA00AE278u, 0xBDBDF21Cu
};

uint32_t litenpu_crc32(const void *data, size_t len)
{
    if (data == NULL || len == 0u) {
        return 0u;
    }
    const uint8_t *p = (const uint8_t *)data;
    uint32_t crc     = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
        crc = (crc >> 4) ^ k_crc32_nibble_tbl[(crc ^ p[i]) & 0x0Fu];
        crc = (crc >> 4) ^ k_crc32_nibble_tbl[(crc ^ (p[i] >> 4)) & 0x0Fu];
    }
    return ~crc;
}

/*
 * Canonical package layout rule (single source of truth shared with `common.package_expected_bytes`,
 * the packer, the golden emulator and the unified driver):
 *   base_end    = max(64 + num_layers*64, weights_offset + weights_bytes, epilogue_offset + epilogue_bytes)
 *   trailer_off = align_up(base_end, 64)
 *   io_cnt      = (uint8_t)hdr->reserved_u8 (<= 127)
 *   total_bytes = trailer_off + io_cnt*64            (CRC32 covers [64, total_bytes))
 * All arithmetic is 64-bit with overflow checks. Returns LITENPU_OK or a negative LITENPU_ERR_*.
 */
int litenpu_pkg_layout(
    const litenpu_pkg_header_t *hdr,
    uint32_t                   *trailer_off_out,
    uint32_t                   *io_cnt_out,
    uint32_t                   *total_bytes_out)
{
    if (hdr == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    uint64_t layers_end = (uint64_t)sizeof(litenpu_pkg_header_t) +
        ((uint64_t)hdr->num_layers * (uint64_t)sizeof(litenpu_layer_desc_t));
    uint64_t w_end   = (uint64_t)hdr->weights_offset  + (uint64_t)hdr->weights_bytes;
    uint64_t epi_end = (uint64_t)hdr->epilogue_offset + (uint64_t)hdr->epilogue_bytes;

    if ((hdr->weights_bytes != 0u  && (uint64_t)hdr->weights_offset  < layers_end) ||
        (hdr->epilogue_bytes != 0u && (uint64_t)hdr->epilogue_offset < layers_end)) {
        return LITENPU_ERR_BOUNDS;
    }

    uint64_t base_end = layers_end;
    if (w_end > base_end) {
        base_end = w_end;
    }
    if (epi_end > base_end) {
        base_end = epi_end;
    }
    uint64_t trailer_off = (base_end + (LITENPU_ALIGN_BYTES - 1u)) & ~(uint64_t)(LITENPU_ALIGN_BYTES - 1u);

    uint32_t io_cnt = (uint32_t)(uint8_t)hdr->reserved_u8;
    if (io_cnt > LITENPU_PKG_MAX_IO_BINDINGS) {
        return LITENPU_ERR_PKG_TRUNCATED;
    }
    uint64_t total = trailer_off + ((uint64_t)io_cnt * (uint64_t)sizeof(litenpu_pkg_io_binding_t));
    if (total > 0xFFFFFFFFu) {
        return LITENPU_ERR_PKG_TRUNCATED;
    }
    if (trailer_off_out != NULL) {
        *trailer_off_out = (uint32_t)trailer_off;
    }
    if (io_cnt_out != NULL) {
        *io_cnt_out = io_cnt;
    }
    if (total_bytes_out != NULL) {
        *total_bytes_out = (uint32_t)total;
    }
    return LITENPU_OK;
}

static inline const litenpu_pkg_io_binding_t *rt_pkg_io_bindings(const litenpu_pkg_header_t *hdr)
{
    uint32_t trailer_off = 0u;
    uint32_t io_cnt      = 0u;
    if (hdr == NULL ||
        litenpu_pkg_layout(hdr, &trailer_off, &io_cnt, NULL) != LITENPU_OK ||
        io_cnt == 0u) {
        return NULL;
    }
    return (const litenpu_pkg_io_binding_t *)((const uint8_t *)hdr + trailer_off);
}

/* Package ABI v5 Input Prepack: write `rows` logical rows `[rows, logical_ch]` into padded `[rows, row_stride]`.
 * Overlap-safe in both directions (dst < src and dst > src) even with row expansion. The per-row
 * shift `(dst + r*row_stride) - (src + r*logical_ch)` is monotonic for `row_stride >= logical_ch`:
 * rows whose destination starts at/below the source are copied forward, remaining rows backward,
 * and padding is filled only after all source logical bytes have been consumed. */
static inline void rt_prepack_rows_u8(
    const uint8_t *src,
    uint8_t       *dst,
    uint32_t       rows,
    uint32_t       logical_ch,
    uint32_t       row_stride,
    uint8_t        pad_value)
{
    uintptr_t s_base = (uintptr_t)src;
    uintptr_t d_base = (uintptr_t)dst;
    uint32_t  ri;
    if (rows == 0u || logical_ch == 0u) {
        return;
    }
    for (ri = 0u; ri < rows; ++ri) {
        size_t    s_off = (size_t)ri * (size_t)logical_ch;
        size_t    d_off = (size_t)ri * (size_t)row_stride;
        uintptr_t s_row = s_base + (uintptr_t)s_off;
        uintptr_t d_row = d_base + (uintptr_t)d_off;
        uint32_t  k;
        if (d_row > s_row) {
            break;
        }
        if (d_row != s_row) {
            for (k = 0u; k < logical_ch; ++k) {
                dst[d_off + k] = src[s_off + k];
            }
        }
    }
    for (ri = rows; ri > 0u; --ri) {
        uint32_t  r     = ri - 1u;
        size_t    s_off = (size_t)r * (size_t)logical_ch;
        size_t    d_off = (size_t)r * (size_t)row_stride;
        uintptr_t s_row = s_base + (uintptr_t)s_off;
        uintptr_t d_row = d_base + (uintptr_t)d_off;
        uint32_t  k;
        if (d_row <= s_row) {
            break;
        }
        for (k = logical_ch; k > 0u; --k) {
            dst[d_off + k - 1u] = src[s_off + k - 1u];
        }
    }
    if (row_stride > logical_ch) {
        size_t pad = (size_t)(row_stride - logical_ch);
        for (ri = 0u; ri < rows; ++ri) {
            litenpu_memset(dst + (size_t)ri * (size_t)row_stride + logical_ch, (int)pad_value, pad);
        }
    }
}

/* Returns total expected package bytes (header + payload + trailer), or 0 if the header is malformed. */
size_t litenpu_pkg_expected_bytes(const litenpu_pkg_header_t *hdr)
{
    uint32_t total = 0u;
    if (litenpu_pkg_layout(hdr, NULL, NULL, &total) != LITENPU_OK) {
        return 0u;
    }
    return (size_t)total;
}

/* Shift-safe dtype capability lookup (`dtype` codes >= 32 are never supported). */
static inline bool rt_dtype_supported(uint32_t dtype_mask, uint32_t dtype)
{
    return (dtype < 32u) && ((dtype_mask & (1u << dtype)) != 0u);
}

/* Package Bounds & HW Capability Validation ---------------------------------------------------- */

static inline bool check_epi_with_optional_lut(
    const litenpu_context_t    *ctx,
    const litenpu_layer_desc_t *layer,
    uint64_t                    epi_rec_bytes)
{
    uint64_t req = ((layer->flags & LITENPU_LAYER_FLAG_FUSED_LUT) != 0u)
        ? (rt_align_up_u64(epi_rec_bytes, (uint64_t)LITENPU_ALIGN_BYTES) + 256u)
        : epi_rec_bytes;
    uint64_t end = 0u;
    if (!rt_add_u64((uint64_t)layer->epilogue_pkg_off, req, &end)) {
        return false;
    }
    return end <= (uint64_t)ctx->hdr->epilogue_bytes;
}

static inline bool check_pkg_region_bounds(
    uint32_t pkg_off,
    uint64_t req_bytes,
    uint32_t region_bytes)
{
    return ((uint64_t)pkg_off <= (uint64_t)region_bytes) &&
           (req_bytes <= ((uint64_t)region_bytes - (uint64_t)pkg_off));
}

static inline int check_arena_region_bounds(
    const litenpu_context_t *ctx,
    uint32_t                 arena_off,
    uint64_t                 req_bytes,
    bool                     is_onchip,
    bool                     allow_onchip)
{
    if (is_onchip) {
        if (!allow_onchip) {
            return LITENPU_ERR_BOUNDS;
        }
        uint64_t sc_off = (uint64_t)arena_off;
        uint64_t sc_lim = (uint64_t)ctx->hw_caps.onchip_arena_bytes;
        if (sc_lim == 0u || sc_off > sc_lim || req_bytes > (sc_lim - sc_off)) {
            return LITENPU_ERR_BOUNDS;
        }
        return LITENPU_OK;
    }
    uint64_t ddr_off = (uint64_t)arena_off;
    uint64_t ddr_lim = (uint64_t)ctx->hdr->arena_bytes;
    if (ddr_off > ddr_lim || req_bytes > (ddr_lim - ddr_off)) {
        return LITENPU_ERR_BOUNDS;
    }
    return LITENPU_OK;
}

static inline void rt_unpack_5b_kernel(
    const litenpu_layer_desc_t *layer,
    uint32_t                   *kh_out,
    uint32_t                   *kw_out,
    uint32_t                   *sh_out,
    uint32_t                   *sw_out)
{
    uint32_t kh = (uint32_t)((layer->kernel_packed >> 12) & 0x0Fu);
    uint32_t kw = (uint32_t)((layer->kernel_packed >> 8)  & 0x0Fu);
    uint32_t sh = (uint32_t)((layer->kernel_packed >> 4)  & 0x0Fu);
    uint32_t sw = (uint32_t)(layer->kernel_packed         & 0x0Fu);
    if (layer->op_type == (uint8_t)LITENPU_OP_CONV2D ||
        layer->op_type == (uint8_t)LITENPU_OP_DEPTHWISE_CONV2D ||
        layer->op_type == (uint8_t)LITENPU_OP_MAXPOOL2D ||
        layer->op_type == (uint8_t)LITENPU_OP_AVGPOOL2D) {
        kh |= (((uint32_t)layer->reserved1 >> 7) & 1u) << 4;
        kw |= (((uint32_t)layer->reserved1 >> 6) & 1u) << 4;
        sh |= (((uint32_t)layer->reserved1 >> 5) & 1u) << 4;
        sw |= (((uint32_t)layer->reserved1 >> 4) & 1u) << 4;
    }
    *kh_out = kh;
    *kw_out = kw;
    *sh_out = sh;
    *sw_out = sw;
}

static int validate_layer_bounds(const litenpu_context_t *ctx, const litenpu_layer_desc_t *layer)
{
    if (layer->op_type == (uint8_t)LITENPU_OP_NOP) {
        return LITENPU_OK;
    }

    bool     in_onchip  = rt_layer_in_onchip(layer);
    bool     in2_onchip = rt_layer_in2_onchip(layer);
    bool     out_onchip = rt_layer_out_onchip(layer);
    bool     is_hw      = ((layer->flags & LITENPU_LAYER_FLAG_HW_ACCEL) != 0u);
    bool     is_alias   = (layer->op_type == (uint8_t)LITENPU_OP_FLATTEN_RESHAPE &&
                           (layer->flags & LITENPU_LAYER_FLAG_IN_PLACE_ALIAS) != 0u &&
                           in_onchip == out_onchip &&
                           layer->in_arena_off == layer->out_arena_off);
    bool     in_allow_onchip = is_alias || (is_hw &&
                         !((layer->op_type == (uint8_t)LITENPU_OP_GEMM ||
                            layer->op_type == (uint8_t)LITENPU_OP_CONV2D) &&
                           (layer->flags & LITENPU_LAYER_FLAG_IM2COL_NEEDED) != 0u));
    bool     out_allow_onchip = is_alias || is_hw;

    if (layer->op_type == (uint8_t)LITENPU_OP_TRANSPOSE_2D) {
        uint32_t tb = 0u, tir = 0u, tor = 0u;
        int trc = rt_layer_transpose_dims(layer, &tb, &tir, &tor);
        if (trc != LITENPU_OK) {
            return trc;
        }
    }

    uint64_t in_rows  = rt_layer_total_in_rows64(layer);
    uint64_t out_rows = rt_layer_total_out_rows64(layer);
    uint64_t s1_str   = (uint64_t)rt_layer_src1_stride(ctx, layer);
    uint64_t dst_str  = (uint64_t)rt_layer_dst_stride(ctx, layer);
    bool     str_out  = ((layer->flags & (LITENPU_LAYER_FLAG_STRIDED_OUT |
                                          LITENPU_LAYER_FLAG_PAD64_OUT   |
                                          LITENPU_LAYER_FLAG_TILE_BLOCKED_OUT)) != 0u);

    switch (layer->op_type) {
    case LITENPU_OP_GEMM:
    case LITENPU_OP_CONV2D: {
        if (layer->in_h == 0u || layer->in_w == 0u || layer->in_c == 0u ||
            layer->out_h == 0u || layer->out_w == 0u || layer->out_c == 0u) {
            return LITENPU_ERR_BOUNDS;
        }
        uint32_t groups = (layer->op_type == (uint8_t)LITENPU_OP_CONV2D && rt_aux_u16(layer) > 1u)
            ? (uint32_t)rt_aux_u16(layer) : 1u;
        if ((layer->in_c % groups) != 0u || (layer->out_c % groups) != 0u) {
            return LITENPU_ERR_BOUNDS;
        }
        if (layer->op_type == (uint8_t)LITENPU_OP_CONV2D) {
            uint32_t kh = 0u, kw = 0u, sh = 0u, sw = 0u;
            rt_unpack_5b_kernel(layer, &kh, &kw, &sh, &sw);
            if (kh == 0u || kw == 0u || sh == 0u || sw == 0u) {
                return LITENPU_ERR_BOUNDS;
            }
        }
        break;
    }
    case LITENPU_OP_DEPTHWISE_CONV2D:
    case LITENPU_OP_MAXPOOL2D:
    case LITENPU_OP_AVGPOOL2D:
    case LITENPU_OP_GLOBAL_AVGPOOL2D:
    case LITENPU_OP_GLOBAL_MAXPOOL2D: {
        if (layer->in_h == 0u || layer->in_w == 0u || layer->in_c == 0u ||
            layer->out_h == 0u || layer->out_w == 0u || layer->out_c == 0u ||
            layer->in_c != layer->out_c) {
            return LITENPU_ERR_BOUNDS;
        }
        if (layer->op_type == (uint8_t)LITENPU_OP_DEPTHWISE_CONV2D ||
            layer->op_type == (uint8_t)LITENPU_OP_MAXPOOL2D ||
            layer->op_type == (uint8_t)LITENPU_OP_AVGPOOL2D) {
            uint32_t kh = 0u, kw = 0u, sh = 0u, sw = 0u;
            rt_unpack_5b_kernel(layer, &kh, &kw, &sh, &sw);
            if (kh == 0u || kw == 0u || sh == 0u || sw == 0u) {
                return LITENPU_ERR_BOUNDS;
            }
        }
        break;
    }
    case LITENPU_OP_CONCAT: {
        if (layer->in_h == 0u || layer->in_w == 0u || layer->in_c == 0u ||
            layer->out_h == 0u || layer->out_w == 0u || layer->out_c == 0u) {
            return LITENPU_ERR_BOUNDS;
        }
        if ((layer->reserved5 & (LITENPU_SUBFLAG_AXIS_H | LITENPU_SUBFLAG_AXIS_W)) ==
            (LITENPU_SUBFLAG_AXIS_H | LITENPU_SUBFLAG_AXIS_W)) {
            return LITENPU_ERR_BOUNDS;
        }
        uint64_t aux = (uint64_t)rt_aux_u16(layer);
        if ((layer->reserved5 & LITENPU_SUBFLAG_AXIS_H) != 0u) {
            if (layer->in_w != layer->out_w || layer->in_c != layer->out_c ||
                (aux + (uint64_t)layer->in_h) > (uint64_t)layer->out_h) {
                return LITENPU_ERR_BOUNDS;
            }
        } else if ((layer->reserved5 & LITENPU_SUBFLAG_AXIS_W) != 0u) {
            if (layer->in_h != layer->out_h || layer->in_c != layer->out_c ||
                (aux + (uint64_t)layer->in_w) > (uint64_t)layer->out_w) {
                return LITENPU_ERR_BOUNDS;
            }
        } else {
            if (layer->in_h != layer->out_h || layer->in_w != layer->out_w ||
                (aux + (uint64_t)layer->in_c) > (uint64_t)layer->out_c) {
                return LITENPU_ERR_BOUNDS;
            }
        }
        break;
    }
    case LITENPU_OP_SLICE: {
        if (layer->in_h == 0u || layer->in_w == 0u || layer->in_c == 0u ||
            layer->out_h == 0u || layer->out_w == 0u || layer->out_c == 0u) {
            return LITENPU_ERR_BOUNDS;
        }
        uint32_t start_h = ((layer->pads_packed >> 24) & 0xFFu) |
                           (((layer->pads_packed >> 8) & 0xFFu) << 8);
        uint32_t start_w = ((layer->pads_packed >> 16) & 0xFFu) |
                           ((layer->pads_packed & 0xFFu) << 8);
        uint32_t start_c = (uint32_t)rt_aux_u16(layer);
        uint32_t step_h  = (uint32_t)((layer->kernel_packed >> 12) & 0x0Fu);
        uint32_t step_w  = (uint32_t)((layer->kernel_packed >> 8)  & 0x0Fu);
        uint32_t step_c  = (uint32_t)((layer->kernel_packed >> 4)  & 0x0Fu);
        if (step_h == 0u) step_h = 1u;
        if (step_w == 0u) step_w = 1u;
        if (step_c == 0u) step_c = 1u;
        if (((uint64_t)start_h + (uint64_t)(layer->out_h - 1u) * (uint64_t)step_h) >= (uint64_t)layer->in_h ||
            ((uint64_t)start_w + (uint64_t)(layer->out_w - 1u) * (uint64_t)step_w) >= (uint64_t)layer->in_w ||
            ((uint64_t)start_c + (uint64_t)(layer->out_c - 1u) * (uint64_t)step_c) >= (uint64_t)layer->in_c) {
            return LITENPU_ERR_BOUNDS;
        }
        break;
    }
    case LITENPU_OP_PAD: {
        if (layer->in_h == 0u || layer->in_w == 0u || layer->in_c == 0u ||
            layer->out_h == 0u || layer->out_w == 0u || layer->out_c == 0u) {
            return LITENPU_ERR_BOUNDS;
        }
        uint32_t pad_t  = (layer->pads_packed >> 24) & 0xFFu;
        uint32_t pad_l  = (layer->pads_packed >> 16) & 0xFFu;
        uint32_t pad_c0 = (uint32_t)rt_aux_u16(layer);
        if (layer->reserved0 > (uint8_t)LITENPU_PAD_MODE_REFLECT ||
            ((uint64_t)pad_t  + (uint64_t)layer->in_h) > (uint64_t)layer->out_h ||
            ((uint64_t)pad_l  + (uint64_t)layer->in_w) > (uint64_t)layer->out_w ||
            ((uint64_t)pad_c0 + (uint64_t)layer->in_c) > (uint64_t)layer->out_c) {
            return LITENPU_ERR_BOUNDS;
        }
        break;
    }
    case LITENPU_OP_ELEMWISE_ADD:
    case LITENPU_OP_ELEMWISE_MUL:
    case LITENPU_OP_LUT_ACT: {
        if (layer->in_h == 0u || layer->in_w == 0u || layer->in_c == 0u ||
            layer->out_h == 0u || layer->out_w == 0u || layer->out_c == 0u ||
            in_rows < out_rows || layer->in_c < layer->out_c) {
            return LITENPU_ERR_BOUNDS;
        }
        break;
    }
    case LITENPU_OP_RESIZE_NEAREST:
    case LITENPU_OP_RESIZE_BILINEAR: {
        if (layer->in_h == 0u || layer->in_w == 0u || layer->in_c == 0u ||
            layer->out_h == 0u || layer->out_w == 0u || layer->out_c == 0u ||
            layer->out_c != layer->in_c) {
            return LITENPU_ERR_BOUNDS;
        }
        break;
    }
    case LITENPU_OP_ARGMAX: {
        if (layer->in_h == 0u || layer->in_w == 0u || layer->in_c == 0u ||
            layer->out_h == 0u || layer->out_w == 0u || layer->out_c == 0u ||
            in_rows > out_rows) {
            return LITENPU_ERR_BOUNDS;
        }
        break;
    }
    case LITENPU_OP_FLATTEN_RESHAPE: {
        if (layer->in_h == 0u || layer->in_w == 0u || layer->in_c == 0u ||
            layer->out_h == 0u || layer->out_w == 0u || layer->out_c == 0u) {
            return LITENPU_ERR_BOUNDS;
        }
        uint64_t in_el  = (uint64_t)layer->in_h  * (uint64_t)layer->in_w  * (uint64_t)layer->in_c;
        uint64_t out_el = (uint64_t)layer->out_h * (uint64_t)layer->out_w * (uint64_t)layer->out_c;
        if (in_el < out_el) {
            return LITENPU_ERR_BOUNDS;
        }
        break;
    }
    case LITENPU_OP_GROUPNORM: {
        if (layer->in_h == 0u || layer->in_w == 0u || layer->in_c == 0u ||
            layer->out_h == 0u || layer->out_w == 0u || layer->out_c == 0u ||
            layer->in_c != layer->out_c ||
            ((uint64_t)layer->in_h * (uint64_t)layer->in_w) != ((uint64_t)layer->out_h * (uint64_t)layer->out_w)) {
            return LITENPU_ERR_BOUNDS;
        }
        break;
    }
    case LITENPU_OP_REDUCE_OP: {
        if (layer->in_h == 0u || layer->in_w == 0u || layer->in_c == 0u ||
            layer->out_h == 0u || layer->out_w == 0u || layer->out_c == 0u) {
            return LITENPU_ERR_BOUNDS;
        }
        uint8_t amask = layer->reserved1;
        if ((((amask & 1u) == 0u) && (layer->out_h > layer->in_h)) ||
            (((amask & 2u) == 0u) && (layer->out_w > layer->in_w)) ||
            (((amask & 4u) == 0u) && (layer->out_c > layer->in_c))) {
            return LITENPU_ERR_BOUNDS;
        }
        break;
    }
    case LITENPU_OP_PRELU: {
        if (layer->in_h == 0u || layer->in_w == 0u || layer->in_c == 0u ||
            layer->out_h == 0u || layer->out_w == 0u || layer->out_c == 0u ||
            layer->in_c != layer->out_c || in_rows < out_rows) {
            return LITENPU_ERR_BOUNDS;
        }
        break;
    }
    case LITENPU_OP_WHERE_SELECT: {
        if (layer->out_h == 0u || layer->out_w == 0u || layer->out_c == 0u) {
            return LITENPU_ERR_BOUNDS;
        }
        break;
    }
    case LITENPU_OP_GATHER: {
        if (layer->out_h == 0u || layer->out_w == 0u || layer->out_c == 0u) {
            return LITENPU_ERR_BOUNDS;
        }
        break;
    }
    case LITENPU_OP_DEPTH_TO_SPACE: {
        if (layer->in_h == 0u || layer->in_w == 0u || layer->in_c == 0u ||
            layer->out_h == 0u || layer->out_w == 0u || layer->out_c == 0u) {
            return LITENPU_ERR_BOUNDS;
        }
        break;
    }
    default:
        break;
    }

    uint64_t in_span  = 0u;
    if ((layer->flags & LITENPU_LAYER_FLAG_TILE_BLOCKED_IN) != 0u) {
        if (!rt_mul_u64(
                rt_align_up_u64(in_rows, (uint64_t)ctx->hw_caps.tile_m),
                rt_align_up_u64((uint64_t)layer->in_c, (uint64_t)ctx->hw_caps.tile_k),
                &in_span)) {
            return LITENPU_ERR_BOUNDS;
        }
    } else if (in_rows > 0u) {
        if (!rt_mul_u64(in_rows - 1u, s1_str, &in_span) ||
            !rt_add_u64(in_span, (uint64_t)layer->in_c, &in_span)) {
            return LITENPU_ERR_BOUNDS;
        }
    }

    uint64_t out_span = 0u;
    if ((layer->flags & LITENPU_LAYER_FLAG_TILE_BLOCKED_OUT) != 0u) {
        if (!rt_mul_u64(
                rt_align_up_u64(out_rows, (uint64_t)ctx->hw_caps.tile_m),
                rt_align_up_u64((uint64_t)layer->out_c, (uint64_t)ctx->hw_caps.tile_n),
                &out_span)) {
            return LITENPU_ERR_BOUNDS;
        }
    } else if (out_rows > 0u) {
        if (!rt_mul_u64(out_rows - 1u, dst_str, &out_span) ||
            !rt_add_u64(out_span, (uint64_t)layer->out_c, &out_span)) {
            return LITENPU_ERR_BOUNDS;
        }
    }

    if (layer->op_type == (uint8_t)LITENPU_OP_GATHER) {
        if ((layer->reserved0 & LITENPU_GATHER_R0_WEIGHT_TABLE) != 0u) {
            if (!rt_mul_u64(out_rows, 4u, &in_span)) {
                return LITENPU_ERR_BOUNDS;
            }
        } else {
            uint64_t v_rows = (layer->pads_packed > 0u) ? (uint64_t)layer->pads_packed : in_rows;
            if (v_rows == 0u || s1_str < (uint64_t)layer->out_c) {
                return LITENPU_ERR_BOUNDS;
            }
            if (!rt_mul_u64(v_rows - 1u, s1_str, &in_span) ||
                !rt_add_u64(in_span, (uint64_t)layer->out_c, &in_span)) {
                return LITENPU_ERR_BOUNDS;
            }
        }
    } else if (layer->op_type == (uint8_t)LITENPU_OP_FLATTEN_RESHAPE &&
               layer->in_dtype == (uint8_t)LITENPU_DTYPE_INT32) {
        uint64_t in_el = 0u, out_el = 0u;
        if (!rt_mul_u64(in_rows, (uint64_t)layer->in_c, &in_el) ||
            !rt_mul_u64(in_el, 4u, &in_span) ||
            !rt_mul_u64(out_rows, (uint64_t)layer->out_c, &out_el) ||
            !rt_mul_u64(out_el, 4u, &out_span)) {
            return LITENPU_ERR_BOUNDS;
        }
    } else if (layer->op_type == (uint8_t)LITENPU_OP_ARGMAX &&
               rt_out_dtype_code(layer) == (uint8_t)LITENPU_DTYPE_INT32) {
        if (!rt_mul_u64(out_rows, 4u, &out_span)) {
            return LITENPU_ERR_BOUNDS;
        }
    } else if (layer->op_type == (uint8_t)LITENPU_OP_WHERE_SELECT) {
        uint16_t bmask      = rt_aux_u16(layer);
        uint32_t cond_bcast = (uint32_t)(bmask & 0x3u);
        uint32_t c_h        = (cond_bcast == 1u || cond_bcast == 3u) ? 1u : (uint32_t)layer->out_h;
        uint32_t c_w        = (cond_bcast == 1u || cond_bcast == 3u) ? 1u : (uint32_t)layer->out_w;
        uint32_t c_c        = (cond_bcast == 2u || cond_bcast == 3u) ? 1u : (uint32_t)layer->out_c;
        uint64_t c_rows     = (uint64_t)c_h * (uint64_t)c_w;
        uint64_t c_eb       = ((layer->reserved0 & 4u) != 0u) ? 4u : 1u;
        uint64_t c_prod     = (uint64_t)c_c * c_eb;
        if (s1_str > 0u && s1_str < c_prod) {
            return LITENPU_ERR_BOUNDS;
        }
        uint64_t c_str      = (s1_str > c_prod) ? s1_str : c_prod;
        in_span = 0u;
        if (c_rows > 0u) {
            if (!rt_mul_u64(c_rows - 1u, c_str, &in_span) ||
                !rt_add_u64(in_span, c_prod, &in_span)) {
                return LITENPU_ERR_BOUNDS;
            }
        }
    }

    if (check_arena_region_bounds(ctx, layer->in_arena_off,  in_span,  in_onchip,  in_allow_onchip)  != LITENPU_OK ||
        check_arena_region_bounds(ctx, layer->out_arena_off, out_span, out_onchip, out_allow_onchip) != LITENPU_OK) {
        return LITENPU_ERR_BOUNDS;
    }

    if (layer->op_type == (uint8_t)LITENPU_OP_WHERE_SELECT) {
        uint16_t bmask   = rt_aux_u16(layer);
        uint32_t x_bcast = (uint32_t)((bmask >> 2) & 0x3u);
        uint32_t y_bcast = (uint32_t)((bmask >> 4) & 0x3u);
        if ((layer->reserved0 & 1u) == 0u) {
            uint32_t x_h    = (x_bcast == 1u || x_bcast == 3u) ? 1u : (uint32_t)layer->out_h;
            uint32_t x_w    = (x_bcast == 1u || x_bcast == 3u) ? 1u : (uint32_t)layer->out_w;
            uint32_t x_c    = (x_bcast == 2u || x_bcast == 3u) ? 1u : (uint32_t)layer->out_c;
            uint64_t x_rows = (uint64_t)x_h * (uint64_t)x_w;
            uint64_t x_str  = (layer->kernel_packed > 0u) ? (uint64_t)layer->kernel_packed : (uint64_t)x_c;
            if (x_str < (uint64_t)x_c) {
                return LITENPU_ERR_BOUNDS;
            }
            uint64_t x_span = 0u;
            if (x_rows > 0u && (!rt_mul_u64(x_rows - 1u, x_str, &x_span) || !rt_add_u64(x_span, (uint64_t)x_c, &x_span))) {
                return LITENPU_ERR_BOUNDS;
            }
            if (check_arena_region_bounds(ctx, layer->in2_arena_off, x_span, in2_onchip, is_hw) != LITENPU_OK) {
                return LITENPU_ERR_BOUNDS;
            }
        }
        if ((layer->reserved0 & 2u) == 0u) {
            uint32_t y_h    = (y_bcast == 1u || y_bcast == 3u) ? 1u : (uint32_t)layer->out_h;
            uint32_t y_w    = (y_bcast == 1u || y_bcast == 3u) ? 1u : (uint32_t)layer->out_w;
            uint32_t y_c    = (y_bcast == 2u || y_bcast == 3u) ? 1u : (uint32_t)layer->out_c;
            uint64_t y_rows = (uint64_t)y_h * (uint64_t)y_w;
            uint64_t y_str  = (layer->weight_pkg_off > 0u) ? (uint64_t)layer->weight_pkg_off : (uint64_t)y_c;
            if (y_str < (uint64_t)y_c) {
                return LITENPU_ERR_BOUNDS;
            }
            uint64_t y_span = 0u;
            if (y_rows > 0u && (!rt_mul_u64(y_rows - 1u, y_str, &y_span) || !rt_add_u64(y_span, (uint64_t)y_c, &y_span))) {
                return LITENPU_ERR_BOUNDS;
            }
            if (check_arena_region_bounds(ctx, layer->pads_packed, y_span, false, is_hw) != LITENPU_OK) {
                return LITENPU_ERR_BOUNDS;
            }
        }
    }

    if (layer->op_type == (uint8_t)LITENPU_OP_GATHER &&
        (layer->reserved0 & (LITENPU_GATHER_R0_WEIGHT_TABLE | LITENPU_GATHER_R0_CONST_INDICES)) == 0u) {
        uint64_t idx_bytes = 0u;
        if (!rt_mul_u64(out_rows, 4u, &idx_bytes) ||
            check_arena_region_bounds(ctx, layer->in2_arena_off, idx_bytes, in2_onchip, is_hw) != LITENPU_OK) {
            return LITENPU_ERR_BOUNDS;
        }
    }

    if (layer->op_type == (uint8_t)LITENPU_OP_ELEMWISE_ADD ||
        layer->op_type == (uint8_t)LITENPU_OP_ELEMWISE_MUL) {
        uint64_t s2_str   = (uint64_t)rt_layer_src2_stride(ctx, layer);
        uint64_t in2_rows = ((layer->flags & LITENPU_LAYER_FLAG_BROADCAST_IN2) != 0u) ? 1u : out_rows;
        uint64_t in2_span = 0u;
        if (in2_rows > 0u && (!rt_mul_u64(in2_rows - 1u, s2_str, &in2_span) ||
                              !rt_add_u64(in2_span, (uint64_t)layer->out_c, &in2_span))) {
            return LITENPU_ERR_BOUNDS;
        }
        if (check_arena_region_bounds(ctx, layer->in2_arena_off, in2_span, in2_onchip, is_hw) != LITENPU_OK) {
            return LITENPU_ERR_BOUNDS;
        }
    } else if (layer->op_type == (uint8_t)LITENPU_OP_BATCHED_MATMUL) {
        uint32_t batch = 1u, m_per_b = 0u;
        rt_layer_bmm_dims(layer, &batch, &m_per_b);
        if (layer->in_c == 0u || layer->out_c == 0u || m_per_b == 0u) {
            return LITENPU_ERR_BOUNDS;
        }
        uint64_t s2_str    = (uint64_t)rt_layer_src2_stride(ctx, layer);
        uint64_t b_cols    = (uint64_t)rt_layer_bmm_src2_cols(layer);
        uint64_t b_rows_pb = (uint64_t)rt_layer_bmm_src2_rows_per_batch(layer);
        uint64_t kv_rep    = (layer->kernel_packed > 1u) ? (uint64_t)layer->kernel_packed : 1u;
        if ((batch % kv_rep) != 0u) {
            return LITENPU_ERR_BOUNDS;
        }
        uint64_t b_batches  = ((layer->flags & LITENPU_LAYER_FLAG_BROADCAST_IN2) != 0u) ? 1u : ((uint64_t)batch / kv_rep);
        uint64_t in2_rows   = 0u;
        uint64_t in2_span   = 0u;
        if (!rt_mul_u64(b_batches, b_rows_pb, &in2_rows)) {
            return LITENPU_ERR_BOUNDS;
        }
        if (in2_rows > 0u && (!rt_mul_u64(in2_rows - 1u, s2_str, &in2_span) ||
                              !rt_add_u64(in2_span, b_cols, &in2_span))) {
            return LITENPU_ERR_BOUNDS;
        }
        if (check_arena_region_bounds(ctx, layer->in2_arena_off, in2_span, in2_onchip, is_hw) != LITENPU_OK) {
            return LITENPU_ERR_BOUNDS;
        }
    }

    if ((layer->flags & LITENPU_LAYER_FLAG_HW_ACCEL) != 0u) {
        uint8_t  tm        = ctx->hw_caps.tile_m;
        uint8_t  tn        = ctx->hw_caps.tile_n;
        uint8_t  tk        = ctx->hw_caps.tile_k;
        uint64_t dma_bytes = (ctx->hw_caps.dma_bytes > 0u) ? (uint64_t)ctx->hw_caps.dma_bytes : 16u;

        if (layer->op_type == (uint8_t)LITENPU_OP_GEMM ||
            layer->op_type == (uint8_t)LITENPU_OP_CONV2D) {
            uint32_t groups = (layer->op_type == (uint8_t)LITENPU_OP_CONV2D && rt_aux_u16(layer) > 1u)
                ? (uint32_t)rt_aux_u16(layer) : 1u;
            if (layer->m_padded == 0u || layer->n_padded == 0u || layer->k_padded == 0u ||
                (layer->m_padded % tm) != 0u ||
                (layer->n_padded % tn) != 0u ||
                (layer->k_padded % tk) != 0u ||
                (layer->n_padded % groups) != 0u ||
                (uint64_t)layer->m_padded < out_rows ||
                layer->n_padded < layer->out_c) {
                return LITENPU_ERR_BOUNDS;
            }
            if (layer->op_type == (uint8_t)LITENPU_OP_GEMM && layer->k_padded < layer->in_c) {
                return LITENPU_ERR_BOUNDS;
            }
            if (layer->op_type == (uint8_t)LITENPU_OP_CONV2D) {
                uint32_t kh = 0u, kw = 0u, sh = 0u, sw = 0u;
                rt_unpack_5b_kernel(layer, &kh, &kw, &sh, &sw);
                uint64_t c_in_g = (uint64_t)layer->in_c / (uint64_t)groups;
                uint64_t k_min  = (uint64_t)kh * (uint64_t)kw * c_in_g;
                if ((uint64_t)layer->k_padded < k_min) {
                    return LITENPU_ERR_BOUNDS;
                }
            }

            uint8_t pre_dt = rt_pre_lut_dtype_code(layer);
            bool    w_is_4b = (layer->w_dtype == (uint8_t)LITENPU_DTYPE_INT4 ||
                               layer->w_dtype == (uint8_t)LITENPU_DTYPE_UINT4);
            bool    grp_q   = ((layer->flags & LITENPU_LAYER_FLAG_GROUP_QUANT) != 0u);
            if (w_is_4b || grp_q) {
                if ((ctx->hw_caps.feature_mask & LITENPU_FEAT_LOWBIT) == 0u || (tk % 2u) != 0u) {
                    return LITENPU_ERR_HW_CAPS_MISMATCH;
                }
            }
            if (grp_q) {
                uint8_t gsz_log2 = (uint8_t)(layer->reserved1 & 0x0Fu);
                if (!w_is_4b || gsz_log2 < 4u || gsz_log2 > 7u) {
                    return LITENPU_ERR_BOUNDS;
                }
                uint32_t gsz = 1u << gsz_log2;
                if (gsz < tk || (gsz % tk) != 0u || (gsz / tk) > 16u) {
                    return LITENPU_ERR_BOUNDS;
                }
            }
            if (!rt_dtype_supported(ctx->hw_caps.dtype_mask, (uint32_t)layer->in_dtype) ||
                !rt_dtype_supported(ctx->hw_caps.dtype_mask, (uint32_t)layer->w_dtype) ||
                !rt_dtype_supported(ctx->hw_caps.dtype_mask, (uint32_t)pre_dt)) {
                return LITENPU_ERR_HW_CAPS_MISMATCH;
            }
            if ((ctx->hw_caps.feature_mask & LITENPU_FEAT_POINTWISE) == 0u) {
                if (layer->in_dtype != (uint8_t)LITENPU_DTYPE_INT8 ||
                    pre_dt          != (uint8_t)LITENPU_DTYPE_INT8 ||
                    (layer->flags & LITENPU_LAYER_FLAG_FUSED_LUT) != 0u ||
                    (!w_is_4b && (layer->flags & LITENPU_LAYER_FLAG_ASYM_WEIGHT_ZP) != 0u)) {
                    return LITENPU_ERR_HW_CAPS_MISMATCH;
                }
            }

            uint64_t hw_out_str   = ((layer->flags & LITENPU_LAYER_FLAG_PAD64_OUT) != 0u)
                ? dst_str
                : (uint64_t)layer->n_padded;
            uint32_t c_out_g      = (uint32_t)layer->out_c / groups;
            uint32_t n_pad_g      = (uint32_t)layer->n_padded / groups;
            bool     will_compact = (groups > 1u && n_pad_g > c_out_g) ||
                                    (!str_out && hw_out_str > (uint64_t)layer->out_c && out_rows > 1u);
            if (out_onchip && will_compact) {
                return LITENPU_ERR_BOUNDS;
            }

            uint64_t hw_out_bytes = 0u;
            if ((layer->flags & LITENPU_LAYER_FLAG_TILE_BLOCKED_OUT) != 0u) {
                if (!rt_mul_u64((uint64_t)layer->m_padded, (uint64_t)layer->n_padded, &hw_out_bytes)) {
                    return LITENPU_ERR_BOUNDS;
                }
            } else {
                if (!rt_mul_u64((uint64_t)layer->m_padded - 1u, hw_out_str, &hw_out_bytes) ||
                    !rt_add_u64(hw_out_bytes, (uint64_t)layer->n_padded, &hw_out_bytes)) {
                    return LITENPU_ERR_BOUNDS;
                }
            }
            if (check_arena_region_bounds(ctx, layer->out_arena_off, hw_out_bytes, out_onchip, true) != LITENPU_OK) {
                return LITENPU_ERR_BOUNDS;
            }

            if ((layer->flags & LITENPU_LAYER_FLAG_SPATIAL_IM2COL) != 0u) {
                if ((ctx->hw_caps.feature_mask & LITENPU_FEAT_SPATIAL2D) == 0u ||
                    layer->op_type != (uint8_t)LITENPU_OP_CONV2D ||
                    (layer->flags & LITENPU_LAYER_FLAG_IM2COL_NEEDED) != 0u) {
                    return LITENPU_ERR_HW_CAPS_MISMATCH;
                }
                uint32_t kh = 0u, kw = 0u, sh = 0u, sw = 0u;
                rt_unpack_5b_kernel(layer, &kh, &kw, &sh, &sw);
                uint64_t taps   = (uint64_t)kh * (uint64_t)kw;
                uint64_t c_in_g = (uint64_t)layer->in_c / (uint64_t)groups;
                uint64_t c_step = rt_align_up_u64(c_in_g, (uint64_t)tk);
                uint64_t c_blks = c_step / (uint64_t)tk;
                if (taps == 0u || c_blks == 0u ||
                    (uint64_t)layer->k_padded != (taps * c_step) ||
                    (s1_str % dma_bytes) != 0u || s1_str < tk ||
                    c_step > s1_str ||
                    ((uint64_t)groups * c_step) > s1_str) {
                    return LITENPU_ERR_BOUNDS;
                }
                uint64_t sp_in_req = 0u;
                if (in_rows > 0u &&
                    (!rt_mul_u64(in_rows - 1u, s1_str, &sp_in_req) ||
                     !rt_add_u64(sp_in_req, (uint64_t)groups * c_step, &sp_in_req))) {
                    return LITENPU_ERR_BOUNDS;
                }
                if (check_arena_region_bounds(ctx, layer->in_arena_off, sp_in_req, in_onchip, true) != LITENPU_OK) {
                    return LITENPU_ERR_BOUNDS;
                }
            } else if ((layer->flags & LITENPU_LAYER_FLAG_IM2COL_NEEDED) != 0u) {
                uint64_t scratch_req = 0u;
                if (!rt_mul_u64((uint64_t)layer->m_padded, (uint64_t)layer->k_padded, &scratch_req) ||
                    in2_onchip ||
                    check_arena_region_bounds(ctx, layer->in2_arena_off, scratch_req, false, false) != LITENPU_OK) {
                    return LITENPU_ERR_BOUNDS;
                }
            } else if ((layer->flags & LITENPU_LAYER_FLAG_TILE_BLOCKED_IN) != 0u) {
                uint64_t tb_in_req = 0u;
                if (!rt_mul_u64((uint64_t)layer->m_padded, (uint64_t)layer->k_padded, &tb_in_req) ||
                    check_arena_region_bounds(ctx, layer->in_arena_off, tb_in_req, in_onchip, true) != LITENPU_OK) {
                    return LITENPU_ERR_BOUNDS;
                }
            } else {
                uint64_t m_eff         = (out_rows > 0u && out_rows <= (uint64_t)layer->m_padded) ? out_rows : (uint64_t)layer->m_padded;
                uint64_t direct_in_req = 0u;
                if (m_eff > 0u &&
                    (!rt_mul_u64(m_eff - 1u, s1_str, &direct_in_req) ||
                     !rt_add_u64(direct_in_req, (uint64_t)layer->k_padded, &direct_in_req))) {
                    return LITENPU_ERR_BOUNDS;
                }
                if (check_arena_region_bounds(ctx, layer->in_arena_off, direct_in_req, in_onchip, true) != LITENPU_OK) {
                    return LITENPU_ERR_BOUNDS;
                }
            }

            uint64_t nt_wb = rt_gemm_ntile_weight_bytes(ctx, layer, layer->k_padded);
            uint64_t w_req = 0u;
            if (!rt_mul_u64((uint64_t)(layer->n_padded / tn), nt_wb, &w_req) ||
                !check_pkg_region_bounds(layer->weight_pkg_off, w_req, ctx->hdr->weights_bytes)) {
                return LITENPU_ERR_BOUNDS;
            }

            uint64_t epi_records_bytes = ((layer->flags & LITENPU_LAYER_FLAG_PER_CHANNEL_REQ) != 0u)
                ? ((uint64_t)layer->n_padded * (uint64_t)sizeof(litenpu_channel_epilogue_t))
                : (uint64_t)sizeof(litenpu_channel_epilogue_t);
            if (!check_epi_with_optional_lut(ctx, layer, epi_records_bytes)) {
                return LITENPU_ERR_BOUNDS;
            }
        } else if (layer->op_type == (uint8_t)LITENPU_OP_DEPTHWISE_CONV2D ||
                   layer->op_type == (uint8_t)LITENPU_OP_MAXPOOL2D ||
                   layer->op_type == (uint8_t)LITENPU_OP_AVGPOOL2D ||
                   layer->op_type == (uint8_t)LITENPU_OP_GLOBAL_AVGPOOL2D ||
                   layer->op_type == (uint8_t)LITENPU_OP_GLOBAL_MAXPOOL2D) {
            if ((ctx->hw_caps.feature_mask & LITENPU_FEAT_SPATIAL2D) == 0u) {
                return LITENPU_ERR_HW_CAPS_MISMATCH;
            }
            if (layer->m_padded == 0u || layer->n_padded == 0u ||
                (layer->m_padded % tm) != 0u ||
                (layer->n_padded % tn) != 0u ||
                (uint64_t)layer->m_padded < out_rows ||
                layer->n_padded < layer->out_c ||
                (s1_str % dma_bytes) != 0u ||
                s1_str < (uint64_t)layer->n_padded) {
                return LITENPU_ERR_BOUNDS;
            }
            uint8_t pre_dt = rt_pre_lut_dtype_code(layer);
            if (!rt_dtype_supported(ctx->hw_caps.dtype_mask, (uint32_t)layer->in_dtype) ||
                !rt_dtype_supported(ctx->hw_caps.dtype_mask, (uint32_t)pre_dt)) {
                return LITENPU_ERR_HW_CAPS_MISMATCH;
            }
            if (layer->op_type == (uint8_t)LITENPU_OP_DEPTHWISE_CONV2D &&
                !rt_dtype_supported(ctx->hw_caps.dtype_mask, (uint32_t)layer->w_dtype)) {
                return LITENPU_ERR_HW_CAPS_MISMATCH;
            }
            uint64_t sp_out_str   = ((layer->flags & LITENPU_LAYER_FLAG_PAD64_OUT) != 0u)
                ? dst_str
                : (uint64_t)layer->n_padded;
            if (out_onchip && !str_out && sp_out_str > (uint64_t)layer->out_c && out_rows > 1u) {
                return LITENPU_ERR_BOUNDS;
            }
            uint64_t hw_in_bytes  = 0u;
            uint64_t hw_out_bytes = 0u;
            if (in_rows > 0u &&
                (!rt_mul_u64(in_rows - 1u, s1_str, &hw_in_bytes) ||
                 !rt_add_u64(hw_in_bytes, (uint64_t)layer->n_padded, &hw_in_bytes))) {
                return LITENPU_ERR_BOUNDS;
            }
            if (!rt_mul_u64((uint64_t)layer->m_padded - 1u, sp_out_str, &hw_out_bytes) ||
                !rt_add_u64(hw_out_bytes, (uint64_t)layer->n_padded, &hw_out_bytes)) {
                return LITENPU_ERR_BOUNDS;
            }
            if (check_arena_region_bounds(ctx, layer->in_arena_off,  hw_in_bytes,  in_onchip,  true) != LITENPU_OK ||
                check_arena_region_bounds(ctx, layer->out_arena_off, hw_out_bytes, out_onchip, true) != LITENPU_OK) {
                return LITENPU_ERR_BOUNDS;
            }
            if (layer->op_type == (uint8_t)LITENPU_OP_DEPTHWISE_CONV2D) {
                uint32_t kh = 0u, kw = 0u, sh = 0u, sw = 0u;
                rt_unpack_5b_kernel(layer, &kh, &kw, &sh, &sw);
                uint64_t w_req = (uint64_t)layer->n_padded * (uint64_t)kh * (uint64_t)kw;
                if (!check_pkg_region_bounds(layer->weight_pkg_off, w_req, ctx->hdr->weights_bytes)) {
                    return LITENPU_ERR_BOUNDS;
                }
            }
            uint8_t r1_lo = (uint8_t)(layer->reserved1 & 0x0Fu);
            bool bypass_epi = ((layer->op_type == (uint8_t)LITENPU_OP_MAXPOOL2D ||
                                layer->op_type == (uint8_t)LITENPU_OP_GLOBAL_MAXPOOL2D) &&
                               r1_lo == 0u &&
                               !(layer->reserved0 == 1u && r1_lo == 0u));
            uint64_t epi_records_bytes = bypass_epi
                ? 0u
                : (((layer->flags & LITENPU_LAYER_FLAG_PER_CHANNEL_REQ) != 0u)
                   ? ((uint64_t)layer->n_padded * (uint64_t)sizeof(litenpu_channel_epilogue_t))
                   : (uint64_t)sizeof(litenpu_channel_epilogue_t));
            if ((epi_records_bytes > 0u || (layer->flags & LITENPU_LAYER_FLAG_FUSED_LUT) != 0u) &&
                !check_epi_with_optional_lut(ctx, layer, epi_records_bytes)) {
                return LITENPU_ERR_BOUNDS;
            }
        } else if (layer->op_type == (uint8_t)LITENPU_OP_ELEMWISE_ADD ||
                   layer->op_type == (uint8_t)LITENPU_OP_ELEMWISE_MUL) {
            if ((ctx->hw_caps.feature_mask & LITENPU_FEAT_POINTWISE) == 0u) {
                return LITENPU_ERR_HW_CAPS_MISMATCH;
            }
            uint8_t in2_dt = rt_in2_dtype_code(layer);
            uint8_t pre_dt = rt_pre_lut_dtype_code(layer);
            if (!rt_dtype_supported(ctx->hw_caps.dtype_mask, (uint32_t)layer->in_dtype) ||
                !rt_dtype_supported(ctx->hw_caps.dtype_mask, (uint32_t)in2_dt) ||
                !rt_dtype_supported(ctx->hw_caps.dtype_mask, (uint32_t)pre_dt)) {
                return LITENPU_ERR_HW_CAPS_MISMATCH;
            }
            bool     bcast  = ((layer->flags & LITENPU_LAYER_FLAG_BROADCAST_IN2) != 0u);
            uint64_t s2_str = (uint64_t)rt_layer_src2_stride(ctx, layer);
            bool     flat   = ((layer->reserved5 & LITENPU_SUBFLAG_FLAT_STREAM) != 0u) ||
                              (!bcast &&
                               (layer->flags & (LITENPU_LAYER_FLAG_STRIDED_IN | LITENPU_LAYER_FLAG_STRIDED_OUT |
                                                LITENPU_LAYER_FLAG_PAD64_IN   | LITENPU_LAYER_FLAG_PAD64_OUT)) == 0u &&
                               (layer->reserved5 & LITENPU_SUBFLAG_STRIDED_IN2) == 0u &&
                               (layer->reserved0 & LITENPU_R0_PAD64_IN2) == 0u &&
                               ((uint64_t)layer->out_c % dma_bytes) != 0u);
            if (flat) {
                uint64_t tot_el  = 0u;
                uint64_t tot_aln = 0u;
                if (!rt_mul_u64(out_rows, (uint64_t)layer->out_c, &tot_el)) {
                    return LITENPU_ERR_BOUNDS;
                }
                tot_aln = rt_align_up_u64(tot_el, dma_bytes);
                if (check_arena_region_bounds(ctx, layer->in_arena_off,  tot_aln, in_onchip,  true) != LITENPU_OK ||
                    check_arena_region_bounds(ctx, layer->in2_arena_off, tot_aln, in2_onchip, true) != LITENPU_OK ||
                    check_arena_region_bounds(ctx, layer->out_arena_off, tot_aln, out_onchip, true) != LITENPU_OK) {
                    return LITENPU_ERR_BOUNDS;
                }
            } else {
                uint64_t row_b   = rt_align_up_u64((uint64_t)layer->out_c, dma_bytes);
                uint64_t in_req  = 0u;
                uint64_t in2_req = 0u;
                uint64_t out_req = 0u;
                if ((s1_str % dma_bytes) != 0u || s1_str < row_b ||
                    (dst_str % dma_bytes) != 0u || dst_str < row_b ||
                    (!bcast && ((s2_str % dma_bytes) != 0u || s2_str < row_b))) {
                    return LITENPU_ERR_BOUNDS;
                }
                if (!rt_mul_u64(out_rows - 1u, s1_str, &in_req)   || !rt_add_u64(in_req, row_b, &in_req) ||
                    !rt_mul_u64(out_rows - 1u, dst_str, &out_req) || !rt_add_u64(out_req, row_b, &out_req)) {
                    return LITENPU_ERR_BOUNDS;
                }
                in2_req = row_b;
                if (!bcast && (!rt_mul_u64(out_rows - 1u, s2_str, &in2_req) || !rt_add_u64(in2_req, row_b, &in2_req))) {
                    return LITENPU_ERR_BOUNDS;
                }
                if (check_arena_region_bounds(ctx, layer->in_arena_off,  in_req,  in_onchip,  true) != LITENPU_OK ||
                    check_arena_region_bounds(ctx, layer->in2_arena_off, in2_req, in2_onchip, true) != LITENPU_OK ||
                    check_arena_region_bounds(ctx, layer->out_arena_off, out_req, out_onchip, true) != LITENPU_OK) {
                    return LITENPU_ERR_BOUNDS;
                }
            }
            uint64_t epi_req = (layer->op_type == (uint8_t)LITENPU_OP_ELEMWISE_ADD)
                ? (2u * (uint64_t)sizeof(litenpu_channel_epilogue_t))
                : (uint64_t)sizeof(litenpu_channel_epilogue_t);
            epi_req = rt_align_up_u64(epi_req, dma_bytes);
            if ((layer->flags & LITENPU_LAYER_FLAG_FUSED_LUT) != 0u) {
                epi_req = 64u + 256u;
            }
            if (!check_pkg_region_bounds(layer->epilogue_pkg_off, epi_req, ctx->hdr->epilogue_bytes)) {
                return LITENPU_ERR_BOUNDS;
            }
        } else if (layer->op_type == (uint8_t)LITENPU_OP_LUT_ACT) {
            if ((ctx->hw_caps.feature_mask & LITENPU_FEAT_POINTWISE) == 0u) {
                return LITENPU_ERR_HW_CAPS_MISMATCH;
            }
            bool flat = ((layer->reserved5 & LITENPU_SUBFLAG_FLAT_STREAM) != 0u) ||
                        ((layer->flags & (LITENPU_LAYER_FLAG_STRIDED_IN | LITENPU_LAYER_FLAG_STRIDED_OUT |
                                          LITENPU_LAYER_FLAG_PAD64_IN   | LITENPU_LAYER_FLAG_PAD64_OUT)) == 0u &&
                         ((uint64_t)layer->out_c % dma_bytes) != 0u);
            if (flat) {
                uint64_t tot_el  = 0u;
                uint64_t tot_aln = 0u;
                if (!rt_mul_u64(out_rows, (uint64_t)layer->out_c, &tot_el)) {
                    return LITENPU_ERR_BOUNDS;
                }
                tot_aln = rt_align_up_u64(tot_el, dma_bytes);
                if (check_arena_region_bounds(ctx, layer->in_arena_off,  tot_aln, in_onchip,  true) != LITENPU_OK ||
                    check_arena_region_bounds(ctx, layer->out_arena_off, tot_aln, out_onchip, true) != LITENPU_OK) {
                    return LITENPU_ERR_BOUNDS;
                }
            } else {
                uint64_t row_b   = rt_align_up_u64((uint64_t)layer->out_c, dma_bytes);
                uint64_t in_req  = 0u;
                uint64_t out_req = 0u;
                if ((s1_str % dma_bytes) != 0u || s1_str < row_b ||
                    (dst_str % dma_bytes) != 0u || dst_str < row_b ||
                    !rt_mul_u64(out_rows - 1u, s1_str,  &in_req)  || !rt_add_u64(in_req,  row_b, &in_req) ||
                    !rt_mul_u64(out_rows - 1u, dst_str, &out_req) || !rt_add_u64(out_req, row_b, &out_req) ||
                    check_arena_region_bounds(ctx, layer->in_arena_off,  in_req,  in_onchip,  true) != LITENPU_OK ||
                    check_arena_region_bounds(ctx, layer->out_arena_off, out_req, out_onchip, true) != LITENPU_OK) {
                    return LITENPU_ERR_BOUNDS;
                }
            }
            if (!check_pkg_region_bounds(layer->epilogue_pkg_off, 256u, ctx->hdr->epilogue_bytes)) {
                return LITENPU_ERR_BOUNDS;
            }
        } else if (layer->op_type == (uint8_t)LITENPU_OP_CONCAT ||
                   layer->op_type == (uint8_t)LITENPU_OP_SLICE ||
                   layer->op_type == (uint8_t)LITENPU_OP_PAD ||
                   layer->op_type == (uint8_t)LITENPU_OP_RESIZE_NEAREST ||
                   layer->op_type == (uint8_t)LITENPU_OP_GATHER) {
            if ((ctx->hw_caps.feature_mask & LITENPU_FEAT_POINTWISE) == 0u) {
                return LITENPU_ERR_HW_CAPS_MISMATCH;
            }
            if (layer->op_type == (uint8_t)LITENPU_OP_GATHER) {
                uint64_t row_b      = rt_align_up_u64((uint64_t)layer->out_c, dma_bytes);
                uint64_t idx_el     = 0u;
                if (!rt_mul_u64(out_rows, 4u, &idx_el)) {
                    return LITENPU_ERR_BOUNDS;
                }
                uint64_t idx_hw_b   = rt_align_up_u64(idx_el, dma_bytes);
                uint64_t hw_out_str = ((layer->flags & (LITENPU_LAYER_FLAG_STRIDED_OUT | LITENPU_LAYER_FLAG_PAD64_OUT)) == 0u &&
                                       (uint64_t)layer->n_padded >= row_b &&
                                       ((uint64_t)layer->n_padded % dma_bytes) == 0u)
                    ? (uint64_t)layer->n_padded
                    : ((out_rows > 1u) ? dst_str : row_b);
                if (out_rows > 1u && ((hw_out_str % dma_bytes) != 0u || hw_out_str < row_b)) {
                    return LITENPU_ERR_BOUNDS;
                }
                if (out_onchip && !str_out && hw_out_str > (uint64_t)layer->out_c && out_rows > 1u) {
                    return LITENPU_ERR_BOUNDS;
                }
                uint64_t out_hw_req = 0u;
                if (!rt_mul_u64(out_rows - 1u, hw_out_str, &out_hw_req) ||
                    !rt_add_u64(out_hw_req, row_b, &out_hw_req) ||
                    check_arena_region_bounds(ctx, layer->out_arena_off, out_hw_req, out_onchip, true) != LITENPU_OK) {
                    return LITENPU_ERR_BOUNDS;
                }
                if ((layer->reserved0 & LITENPU_GATHER_R0_WEIGHT_TABLE) != 0u) {
                    uint64_t t_str  = (layer->k_padded > 0u) ? (uint64_t)layer->k_padded : row_b;
                    uint64_t v_rows = (uint64_t)layer->pads_packed;
                    uint64_t w_req  = 0u;
                    if (v_rows == 0u || (t_str % dma_bytes) != 0u || t_str < row_b ||
                        !rt_mul_u64(v_rows - 1u, t_str, &w_req) ||
                        !rt_add_u64(w_req, row_b, &w_req) ||
                        !check_pkg_region_bounds(layer->weight_pkg_off, w_req, ctx->hdr->weights_bytes)) {
                        return LITENPU_ERR_BOUNDS;
                    }
                    if (check_arena_region_bounds(ctx, layer->in_arena_off, idx_hw_b, in_onchip, true) != LITENPU_OK) {
                        return LITENPU_ERR_BOUNDS;
                    }
                } else if ((layer->reserved0 & LITENPU_GATHER_R0_CONST_INDICES) != 0u) {
                    uint64_t v_rows     = (layer->pads_packed > 0u) ? (uint64_t)layer->pads_packed : in_rows;
                    uint64_t tbl_hw_req = 0u;
                    if (v_rows == 0u || (s1_str % dma_bytes) != 0u || s1_str < row_b ||
                        !rt_mul_u64(v_rows - 1u, s1_str, &tbl_hw_req) ||
                        !rt_add_u64(tbl_hw_req, row_b, &tbl_hw_req) ||
                        check_arena_region_bounds(ctx, layer->in_arena_off, tbl_hw_req, in_onchip, true) != LITENPU_OK) {
                        return LITENPU_ERR_BOUNDS;
                    }
                    if (!check_pkg_region_bounds(layer->weight_pkg_off, idx_hw_b, ctx->hdr->weights_bytes)) {
                        return LITENPU_ERR_BOUNDS;
                    }
                } else {
                    uint64_t v_rows     = (layer->pads_packed > 0u) ? (uint64_t)layer->pads_packed : in_rows;
                    uint64_t tbl_hw_req = 0u;
                    if (v_rows == 0u || (s1_str % dma_bytes) != 0u || s1_str < row_b ||
                        !rt_mul_u64(v_rows - 1u, s1_str, &tbl_hw_req) ||
                        !rt_add_u64(tbl_hw_req, row_b, &tbl_hw_req)) {
                        return LITENPU_ERR_BOUNDS;
                    }
                    if (check_arena_region_bounds(ctx, layer->in_arena_off,  tbl_hw_req, in_onchip,  true) != LITENPU_OK ||
                        check_arena_region_bounds(ctx, layer->in2_arena_off, idx_hw_b,   in2_onchip, true) != LITENPU_OK) {
                        return LITENPU_ERR_BOUNDS;
                    }
                }
            } else if (layer->op_type == (uint8_t)LITENPU_OP_CONCAT) {
                uint64_t aux   = (uint64_t)rt_aux_u16(layer);
                uint64_t row_b = rt_align_up_u64((uint64_t)layer->in_c, dma_bytes);
                if ((layer->reserved5 & LITENPU_SUBFLAG_AXIS_H) != 0u) {
                    if (((aux * (uint64_t)layer->out_w * dst_str) % dma_bytes) != 0u) {
                        return LITENPU_ERR_BOUNDS;
                    }
                    bool flat_h = (s1_str == dst_str && s1_str == (uint64_t)layer->in_c &&
                                   ((in_rows * s1_str) % dma_bytes) == 0u);
                    if (flat_h) {
                        uint64_t in_req  = in_rows * s1_str;
                        uint64_t out_req = ((aux * (uint64_t)layer->out_w) + in_rows) * dst_str;
                        if (check_arena_region_bounds(ctx, layer->in_arena_off,  in_req,  in_onchip,  true) != LITENPU_OK ||
                            check_arena_region_bounds(ctx, layer->out_arena_off, out_req, out_onchip, true) != LITENPU_OK) {
                            return LITENPU_ERR_BOUNDS;
                        }
                    } else {
                        if ((s1_str % dma_bytes) != 0u || (dst_str % dma_bytes) != 0u ||
                            s1_str < row_b || dst_str < row_b) {
                            return LITENPU_ERR_BOUNDS;
                        }
                        uint64_t in_req  = (in_rows - 1u) * s1_str + row_b;
                        uint64_t out_req = ((aux * (uint64_t)layer->out_w) + in_rows - 1u) * dst_str + row_b;
                        if (check_arena_region_bounds(ctx, layer->in_arena_off,  in_req,  in_onchip,  true) != LITENPU_OK ||
                            check_arena_region_bounds(ctx, layer->out_arena_off, out_req, out_onchip, true) != LITENPU_OK) {
                            return LITENPU_ERR_BOUNDS;
                        }
                    }
                } else if ((layer->reserved5 & LITENPU_SUBFLAG_AXIS_W) != 0u) {
                    if (s1_str != (uint64_t)layer->in_c || dst_str != (uint64_t)layer->out_c ||
                        ((aux * dst_str) % dma_bytes) != 0u ||
                        (((uint64_t)layer->in_w  * s1_str)  % dma_bytes) != 0u ||
                        (((uint64_t)layer->out_w * dst_str) % dma_bytes) != 0u) {
                        return LITENPU_ERR_BOUNDS;
                    }
                    uint64_t in_req  = (uint64_t)layer->in_h * (uint64_t)layer->in_w * s1_str;
                    uint64_t out_req = (((uint64_t)(layer->in_h - 1u) * (uint64_t)layer->out_w) +
                                        aux + (uint64_t)layer->in_w) * dst_str;
                    if (check_arena_region_bounds(ctx, layer->in_arena_off,  in_req,  in_onchip,  true) != LITENPU_OK ||
                        check_arena_region_bounds(ctx, layer->out_arena_off, out_req, out_onchip, true) != LITENPU_OK) {
                        return LITENPU_ERR_BOUNDS;
                    }
                } else {
                    if ((aux % dma_bytes) != 0u || (s1_str % dma_bytes) != 0u ||
                        (dst_str % dma_bytes) != 0u || s1_str < row_b ||
                        (aux + row_b) > dst_str) {
                        return LITENPU_ERR_BOUNDS;
                    }
                    uint64_t in_req  = (out_rows - 1u) * s1_str + row_b;
                    uint64_t out_req = (out_rows - 1u) * dst_str + aux + row_b;
                    if (check_arena_region_bounds(ctx, layer->in_arena_off,  in_req,  in_onchip,  true) != LITENPU_OK ||
                        check_arena_region_bounds(ctx, layer->out_arena_off, out_req, out_onchip, true) != LITENPU_OK) {
                        return LITENPU_ERR_BOUNDS;
                    }
                }
                if ((layer->flags & LITENPU_LAYER_FLAG_FUSED_LUT) != 0u &&
                    !check_pkg_region_bounds(layer->epilogue_pkg_off, 256u, ctx->hdr->epilogue_bytes)) {
                    return LITENPU_ERR_BOUNDS;
                }
            } else if (layer->op_type == (uint8_t)LITENPU_OP_SLICE) {
                uint32_t start_h = ((layer->pads_packed >> 24) & 0xFFu) |
                                   (((layer->pads_packed >> 8) & 0xFFu) << 8);
                uint32_t start_w = ((layer->pads_packed >> 16) & 0xFFu) |
                                   ((layer->pads_packed & 0xFFu) << 8);
                uint32_t start_c = (uint32_t)rt_aux_u16(layer);
                uint32_t step_h  = (uint32_t)((layer->kernel_packed >> 12) & 0x0Fu);
                uint32_t step_w  = (uint32_t)((layer->kernel_packed >> 8)  & 0x0Fu);
                uint32_t step_c  = (uint32_t)((layer->kernel_packed >> 4)  & 0x0Fu);
                if (step_h == 0u) step_h = 1u;
                if (step_w == 0u) step_w = 1u;
                if (step_c == 0u) step_c = 1u;
                if (step_h != 1u || step_w != 1u || step_c != 1u) {
                    return LITENPU_ERR_BOUNDS;
                }
                if (start_c == 0u && layer->out_c == layer->in_c && s1_str == dst_str) {
                    if ((s1_str % dma_bytes) != 0u || s1_str < (uint64_t)layer->out_c) {
                        return LITENPU_ERR_BOUNDS;
                    }
                    uint64_t start_row = (uint64_t)start_h * (uint64_t)layer->in_w + (uint64_t)start_w;
                    uint64_t last_row  = start_row + ((uint64_t)(layer->out_h - 1u) * (uint64_t)layer->in_w) +
                                         (uint64_t)layer->out_w;
                    uint64_t in_req    = last_row * s1_str;
                    uint64_t out_req   = (uint64_t)layer->out_h * (uint64_t)layer->out_w * dst_str;
                    if (check_arena_region_bounds(ctx, layer->in_arena_off,  in_req,  in_onchip,  true) != LITENPU_OK ||
                        check_arena_region_bounds(ctx, layer->out_arena_off, out_req, out_onchip, true) != LITENPU_OK) {
                        return LITENPU_ERR_BOUNDS;
                    }
                } else if (start_h == 0u && start_w == 0u &&
                           layer->out_h == layer->in_h && layer->out_w == layer->in_w) {
                    uint64_t row_b = rt_align_up_u64((uint64_t)layer->out_c, dma_bytes);
                    if (((uint64_t)start_c % dma_bytes) != 0u ||
                        (s1_str % dma_bytes) != 0u || (dst_str % dma_bytes) != 0u ||
                        ((uint64_t)start_c + row_b) > s1_str || row_b > dst_str) {
                        return LITENPU_ERR_BOUNDS;
                    }
                    uint64_t in_req  = (in_rows - 1u)  * s1_str  + (uint64_t)start_c + row_b;
                    uint64_t out_req = (out_rows - 1u) * dst_str + row_b;
                    if (check_arena_region_bounds(ctx, layer->in_arena_off,  in_req,  in_onchip,  true) != LITENPU_OK ||
                        check_arena_region_bounds(ctx, layer->out_arena_off, out_req, out_onchip, true) != LITENPU_OK) {
                        return LITENPU_ERR_BOUNDS;
                    }
                } else {
                    return LITENPU_ERR_BOUNDS;
                }
            } else if (layer->op_type == (uint8_t)LITENPU_OP_PAD) {
                uint32_t pad_c0 = (uint32_t)rt_aux_u16(layer);
                if (layer->reserved0 != (uint8_t)LITENPU_PAD_MODE_CONSTANT ||
                    pad_c0 != 0u || layer->in_c != layer->out_c ||
                    s1_str != dst_str || (s1_str % dma_bytes) != 0u ||
                    s1_str < (uint64_t)layer->out_c) {
                    return LITENPU_ERR_BOUNDS;
                }
                uint64_t in_hw_req  = (uint64_t)layer->in_h  * (uint64_t)layer->in_w  * s1_str;
                uint64_t out_hw_req = (uint64_t)layer->out_h * (uint64_t)layer->out_w * dst_str;
                if (check_arena_region_bounds(ctx, layer->in_arena_off,  in_hw_req,  in_onchip,  true) != LITENPU_OK ||
                    check_arena_region_bounds(ctx, layer->out_arena_off, out_hw_req, out_onchip, true) != LITENPU_OK) {
                    return LITENPU_ERR_BOUNDS;
                }
            } else if (layer->op_type == (uint8_t)LITENPU_OP_RESIZE_NEAREST) {
                uint32_t sh = (uint32_t)((layer->reserved1 >> 4) & 0x0Fu);
                uint32_t sw = (uint32_t)(layer->reserved1 & 0x0Fu);
                if (sh == 0u && layer->in_h > 0u) {
                    sh = (uint32_t)layer->out_h / (uint32_t)layer->in_h;
                }
                if (sw == 0u && layer->in_w > 0u) {
                    sw = (uint32_t)layer->out_w / (uint32_t)layer->in_w;
                }
                uint64_t max_px = (((uint64_t)tm * (uint64_t)tk) > 1024u) ? ((uint64_t)tm * (uint64_t)tk) : 1024u;
                if (s1_str == 0u || s1_str != dst_str || s1_str < (uint64_t)layer->in_c ||
                    s1_str > max_px ||
                    (s1_str % dma_bytes) != 0u ||
                    sh == 0u || sh > 15u || sw == 0u || sw > 15u ||
                    ((uint64_t)layer->in_h * (uint64_t)sh) != (uint64_t)layer->out_h ||
                    ((uint64_t)layer->in_w * (uint64_t)sw) != (uint64_t)layer->out_w) {
                    return LITENPU_ERR_BOUNDS;
                }
                uint64_t in_hw_req  = (uint64_t)layer->in_h  * (uint64_t)layer->in_w  * s1_str;
                uint64_t out_hw_req = (uint64_t)layer->out_h * (uint64_t)layer->out_w * dst_str;
                if (check_arena_region_bounds(ctx, layer->in_arena_off,  in_hw_req,  in_onchip,  true) != LITENPU_OK ||
                    check_arena_region_bounds(ctx, layer->out_arena_off, out_hw_req, out_onchip, true) != LITENPU_OK) {
                    return LITENPU_ERR_BOUNDS;
                }
            }
        } else if (layer->op_type == (uint8_t)LITENPU_OP_BATCHED_MATMUL) {
            if ((ctx->hw_caps.feature_mask & LITENPU_FEAT_TRANSFORMER) == 0u) {
                return LITENPU_ERR_HW_CAPS_MISMATCH;
            }
            if ((layer->flags & LITENPU_LAYER_FLAG_FUSED_LUT) != 0u &&
                (ctx->hw_caps.feature_mask & LITENPU_FEAT_POINTWISE) == 0u) {
                return LITENPU_ERR_HW_CAPS_MISMATCH;
            }
            uint8_t b_dt   = rt_in2_dtype_code(layer);
            uint8_t pre_dt = rt_pre_lut_dtype_code(layer);
            if (!rt_dtype_supported(ctx->hw_caps.dtype_mask, (uint32_t)layer->in_dtype) ||
                !rt_dtype_supported(ctx->hw_caps.dtype_mask, (uint32_t)b_dt) ||
                !rt_dtype_supported(ctx->hw_caps.dtype_mask, (uint32_t)pre_dt)) {
                return LITENPU_ERR_HW_CAPS_MISMATCH;
            }
            if ((ctx->hw_caps.feature_mask & LITENPU_FEAT_POINTWISE) == 0u &&
                (layer->in_dtype != (uint8_t)LITENPU_DTYPE_INT8 ||
                 b_dt            != (uint8_t)LITENPU_DTYPE_INT8 ||
                 pre_dt          != (uint8_t)LITENPU_DTYPE_INT8)) {
                return LITENPU_ERR_HW_CAPS_MISMATCH;
            }
            if (layer->m_padded == 0u || layer->n_padded == 0u || layer->k_padded == 0u ||
                (layer->m_padded % tm) != 0u ||
                (layer->n_padded % tn) != 0u ||
                (layer->k_padded % tk) != 0u ||
                layer->n_padded < layer->out_c ||
                layer->k_padded < layer->in_c) {
                return LITENPU_ERR_BOUNDS;
            }

            uint32_t batch = 1u, m_per_b = 0u;
            rt_layer_bmm_dims(layer, &batch, &m_per_b);
            if ((uint64_t)layer->m_padded < (uint64_t)m_per_b) {
                return LITENPU_ERR_BOUNDS;
            }
            uint64_t tot_m   = (uint64_t)batch * (uint64_t)m_per_b;
            uint64_t s2_str  = (uint64_t)rt_layer_src2_stride(ctx, layer);
            bool     trans_b = ((layer->flags & LITENPU_LAYER_FLAG_TRANSPOSE_B) != 0u);
            uint64_t b_min_s = trans_b ? (uint64_t)tk : (uint64_t)tn;

            if (tot_m > 1u && ((s1_str % dma_bytes) != 0u || s1_str < (uint64_t)layer->k_padded)) {
                return LITENPU_ERR_BOUNDS;
            }
            if ((s2_str % dma_bytes) != 0u || s2_str < b_min_s) {
                return LITENPU_ERR_BOUNDS;
            }

            uint64_t in1_hw_req = 0u;
            if (tot_m > 0u && (!rt_mul_u64(tot_m - 1u, s1_str, &in1_hw_req) ||
                               !rt_add_u64(in1_hw_req, (uint64_t)layer->k_padded, &in1_hw_req))) {
                return LITENPU_ERR_BOUNDS;
            }
            uint64_t kv_rep     = (layer->kernel_packed > 1u) ? (uint64_t)layer->kernel_packed : 1u;
            uint64_t b_batches  = ((layer->flags & LITENPU_LAYER_FLAG_BROADCAST_IN2) != 0u) ? 1u : ((uint64_t)batch / kv_rep);
            uint64_t b_tot_rows = 0u;
            if (!rt_mul_u64(b_batches, (uint64_t)rt_layer_bmm_src2_rows_per_batch(layer), &b_tot_rows)) {
                return LITENPU_ERR_BOUNDS;
            }
            uint64_t b_row_tail = trans_b ? (uint64_t)layer->k_padded : (uint64_t)layer->n_padded;
            uint64_t in2_hw_req = 0u;
            if (b_tot_rows > 0u && (!rt_mul_u64(b_tot_rows - 1u, s2_str, &in2_hw_req) ||
                                    !rt_add_u64(in2_hw_req, b_row_tail, &in2_hw_req))) {
                return LITENPU_ERR_BOUNDS;
            }
            uint64_t bmm_out_s  = ((layer->flags & LITENPU_LAYER_FLAG_PAD64_OUT) != 0u)
                ? dst_str
                : (uint64_t)layer->n_padded;
            if (out_onchip && !str_out && bmm_out_s > (uint64_t)layer->out_c && tot_m > 1u) {
                return LITENPU_ERR_BOUNDS;
            }
            uint64_t out_hw_req = 0u;
            if (tot_m > 0u && (!rt_mul_u64(tot_m - 1u, bmm_out_s, &out_hw_req) ||
                               !rt_add_u64(out_hw_req, (uint64_t)layer->n_padded, &out_hw_req))) {
                return LITENPU_ERR_BOUNDS;
            }
            if (check_arena_region_bounds(ctx, layer->in_arena_off,  in1_hw_req, in_onchip,  true) != LITENPU_OK ||
                check_arena_region_bounds(ctx, layer->in2_arena_off, in2_hw_req, in2_onchip, true) != LITENPU_OK ||
                check_arena_region_bounds(ctx, layer->out_arena_off, out_hw_req, out_onchip, true) != LITENPU_OK) {
                return LITENPU_ERR_BOUNDS;
            }

            uint64_t epi_rec = ((layer->flags & LITENPU_LAYER_FLAG_PER_CHANNEL_REQ) != 0u)
                ? ((uint64_t)layer->n_padded * (uint64_t)sizeof(litenpu_channel_epilogue_t))
                : (uint64_t)sizeof(litenpu_channel_epilogue_t);
            if (!check_epi_with_optional_lut(ctx, layer, epi_rec)) {
                return LITENPU_ERR_BOUNDS;
            }
        } else if (layer->op_type == (uint8_t)LITENPU_OP_TRANSPOSE_2D) {
            uint32_t batch = 1u, in_r = 0u, out_r = 0u;
            int trc = rt_layer_transpose_dims(layer, &batch, &in_r, &out_r);
            if (trc != LITENPU_OK) {
                return trc;
            }
            if ((layer->flags & LITENPU_LAYER_FLAG_FUSED_LUT) != 0u) {
                return LITENPU_ERR_HW_CAPS_MISMATCH;
            }
            if (layer->reserved0 == (uint8_t)LITENPU_TRANSPOSE_SUBOP_MAT2D) {
                if ((ctx->hw_caps.feature_mask & LITENPU_FEAT_TRANSFORMER) == 0u) {
                    return LITENPU_ERR_HW_CAPS_MISMATCH;
                }
                uint8_t out_dt = rt_out_dtype_code(layer);
                if (!rt_dtype_supported(ctx->hw_caps.dtype_mask, (uint32_t)layer->in_dtype) ||
                    !rt_dtype_supported(ctx->hw_caps.dtype_mask, (uint32_t)out_dt)) {
                    return LITENPU_ERR_HW_CAPS_MISMATCH;
                }
                if ((ctx->hw_caps.feature_mask & LITENPU_FEAT_POINTWISE) == 0u &&
                    (layer->in_dtype != (uint8_t)LITENPU_DTYPE_INT8 ||
                     out_dt          != (uint8_t)LITENPU_DTYPE_INT8)) {
                    return LITENPU_ERR_HW_CAPS_MISMATCH;
                }
                if ((tm % dma_bytes) != 0u || (tn % dma_bytes) != 0u ||
                    (s1_str % dma_bytes) != 0u ||
                    s1_str < rt_align_up_u64((uint64_t)layer->in_c, (uint64_t)tn)) {
                    return LITENPU_ERR_BOUNDS;
                }
                uint64_t aligned_oc = rt_align_up_u64((uint64_t)layer->out_c, (uint64_t)tm);
                uint64_t hw_out_str = ((layer->flags & (LITENPU_LAYER_FLAG_STRIDED_OUT | LITENPU_LAYER_FLAG_PAD64_OUT)) != 0u &&
                                       dst_str >= aligned_oc &&
                                       (dst_str % dma_bytes) == 0u)
                    ? dst_str
                    : aligned_oc;
                if (out_onchip && !str_out && hw_out_str > (uint64_t)layer->out_c && out_rows > 1u) {
                    return LITENPU_ERR_BOUNDS;
                }
                uint64_t tot_in_r   = 0u;
                uint64_t in_hw_req  = 0u;
                uint64_t tot_out_r  = 0u;
                uint64_t out_hw_req = 0u;
                if (!rt_mul_u64((uint64_t)batch, (uint64_t)in_r, &tot_in_r) ||
                    tot_in_r == 0u ||
                    !rt_mul_u64(tot_in_r - 1u, s1_str, &in_hw_req) ||
                    !rt_add_u64(in_hw_req, rt_align_up_u64((uint64_t)layer->in_c, (uint64_t)tn), &in_hw_req) ||
                    !rt_mul_u64((uint64_t)batch, (uint64_t)out_r, &tot_out_r) ||
                    !rt_mul_u64(tot_out_r, hw_out_str, &out_hw_req)) {
                    return LITENPU_ERR_BOUNDS;
                }
                if (check_arena_region_bounds(ctx, layer->in_arena_off,  in_hw_req,  in_onchip,  true) != LITENPU_OK ||
                    check_arena_region_bounds(ctx, layer->out_arena_off, out_hw_req, out_onchip, true) != LITENPU_OK) {
                    return LITENPU_ERR_BOUNDS;
                }
            } else {
                if ((ctx->hw_caps.feature_mask & LITENPU_FEAT_POINTWISE) == 0u) {
                    return LITENPU_ERR_HW_CAPS_MISMATCH;
                }
                uint64_t row_b = rt_align_up_u64((uint64_t)layer->in_c, dma_bytes);
                if ((s1_str % dma_bytes) != 0u || s1_str < row_b ||
                    (dst_str % dma_bytes) != 0u || dst_str < row_b) {
                    return LITENPU_ERR_BOUNDS;
                }
                uint64_t tot_in_r   = 0u;
                uint64_t in_hw_req  = 0u;
                uint64_t tot_out_r  = 0u;
                uint64_t out_hw_req = 0u;
                if (!rt_mul_u64((uint64_t)batch, (uint64_t)in_r, &tot_in_r) ||
                    tot_in_r == 0u ||
                    !rt_mul_u64(tot_in_r - 1u, s1_str, &in_hw_req) ||
                    !rt_add_u64(in_hw_req, row_b, &in_hw_req) ||
                    !rt_mul_u64((uint64_t)batch, (uint64_t)out_r, &tot_out_r) ||
                    tot_out_r == 0u ||
                    !rt_mul_u64(tot_out_r - 1u, dst_str, &out_hw_req) ||
                    !rt_add_u64(out_hw_req, row_b, &out_hw_req)) {
                    return LITENPU_ERR_BOUNDS;
                }
                if (check_arena_region_bounds(ctx, layer->in_arena_off,  in_hw_req,  in_onchip,  true) != LITENPU_OK ||
                    check_arena_region_bounds(ctx, layer->out_arena_off, out_hw_req, out_onchip, true) != LITENPU_OK) {
                    return LITENPU_ERR_BOUNDS;
                }
            }
        } else if (layer->op_type == (uint8_t)LITENPU_OP_LAYERNORM ||
                   layer->op_type == (uint8_t)LITENPU_OP_RMSNORM ||
                   layer->op_type == (uint8_t)LITENPU_OP_SOFTMAX) {
            if ((ctx->hw_caps.feature_mask & LITENPU_FEAT_TRANSFORMER) == 0u ||
                (layer->flags & LITENPU_LAYER_FLAG_FUSED_LUT) != 0u) {
                return LITENPU_ERR_HW_CAPS_MISMATCH;
            }
            uint8_t out_dt = rt_out_dtype_code(layer);
            if (!rt_dtype_supported(ctx->hw_caps.dtype_mask, (uint32_t)layer->in_dtype) ||
                !rt_dtype_supported(ctx->hw_caps.dtype_mask, (uint32_t)out_dt)) {
                return LITENPU_ERR_HW_CAPS_MISMATCH;
            }
            if ((ctx->hw_caps.feature_mask & LITENPU_FEAT_POINTWISE) == 0u &&
                (layer->in_dtype != (uint8_t)LITENPU_DTYPE_INT8 ||
                 out_dt          != (uint8_t)LITENPU_DTYPE_INT8)) {
                return LITENPU_ERR_HW_CAPS_MISMATCH;
            }
            uint64_t row_bytes = rt_align_up_u64((uint64_t)layer->in_c, dma_bytes);
            if (layer->in_c == 0u || layer->in_c != layer->out_c || out_rows == 0u || row_bytes > 4096u) {
                return LITENPU_ERR_BOUNDS;
            }
            uint64_t hw_out_str = ((layer->flags & (LITENPU_LAYER_FLAG_STRIDED_OUT | LITENPU_LAYER_FLAG_PAD64_OUT)) == 0u &&
                                   (uint64_t)layer->n_padded >= row_bytes &&
                                   ((uint64_t)layer->n_padded % dma_bytes) == 0u)
                ? (uint64_t)layer->n_padded
                : ((out_rows > 1u) ? dst_str : row_bytes);
            if (out_rows > 1u &&
                ((s1_str % dma_bytes) != 0u || s1_str < row_bytes ||
                 (hw_out_str % dma_bytes) != 0u || hw_out_str < row_bytes)) {
                return LITENPU_ERR_BOUNDS;
            }
            if (out_onchip && !str_out && hw_out_str > (uint64_t)layer->out_c && out_rows > 1u) {
                return LITENPU_ERR_BOUNDS;
            }
            uint64_t in_hw_req  = 0u;
            uint64_t out_hw_req = 0u;
            if (!rt_mul_u64(out_rows - 1u, s1_str, &in_hw_req)     || !rt_add_u64(in_hw_req,  row_bytes, &in_hw_req) ||
                !rt_mul_u64(out_rows - 1u, hw_out_str, &out_hw_req) || !rt_add_u64(out_hw_req, row_bytes, &out_hw_req)) {
                return LITENPU_ERR_BOUNDS;
            }
            if (check_arena_region_bounds(ctx, layer->in_arena_off,  in_hw_req,  in_onchip,  true) != LITENPU_OK ||
                check_arena_region_bounds(ctx, layer->out_arena_off, out_hw_req, out_onchip, true) != LITENPU_OK) {
                return LITENPU_ERR_BOUNDS;
            }
            uint64_t n_recs = (layer->op_type == (uint8_t)LITENPU_OP_SOFTMAX)
                ? 1u
                : (1u + (((layer->flags & LITENPU_LAYER_FLAG_PER_CHANNEL_REQ) != 0u) ? (uint64_t)layer->in_c : 1u));
            if (layer->op_type == (uint8_t)LITENPU_OP_SOFTMAX &&
                (layer->reserved0 & LITENPU_SOFTMAX_R0_CAUSAL_MASK) != 0u) {
                uint32_t c_base = (rt_aux_u16(layer) > 0u) ? (uint32_t)rt_aux_u16(layer) : 1u;
                if (c_base > (uint32_t)layer->in_c) {
                    return LITENPU_ERR_BOUNDS;
                }
            }
            if (!check_pkg_region_bounds(
                    layer->epilogue_pkg_off,
                    n_recs * (uint64_t)sizeof(litenpu_channel_epilogue_t),
                    ctx->hdr->epilogue_bytes)) {
                return LITENPU_ERR_BOUNDS;
            }
        } else {
            return LITENPU_ERR_UNSUPPORTED_OP;
        }
    } else {
        if (layer->op_type == (uint8_t)LITENPU_OP_GATHER) {
            if ((layer->reserved0 & LITENPU_GATHER_R0_WEIGHT_TABLE) != 0u) {
                uint64_t t_str  = (layer->k_padded > 0u) ? (uint64_t)layer->k_padded : (uint64_t)layer->out_c;
                uint64_t v_rows = (uint64_t)layer->pads_packed;
                uint64_t w_req  = 0u;
                if (v_rows == 0u || t_str < (uint64_t)layer->out_c ||
                    !rt_mul_u64(v_rows - 1u, t_str, &w_req) ||
                    !rt_add_u64(w_req, (uint64_t)layer->out_c, &w_req) ||
                    !check_pkg_region_bounds(layer->weight_pkg_off, w_req, ctx->hdr->weights_bytes)) {
                    return LITENPU_ERR_BOUNDS;
                }
            } else if ((layer->reserved0 & LITENPU_GATHER_R0_CONST_INDICES) != 0u) {
                uint64_t w_req = 0u;
                if (!rt_mul_u64(out_rows, 4u, &w_req) ||
                    !check_pkg_region_bounds(layer->weight_pkg_off, w_req, ctx->hdr->weights_bytes)) {
                    return LITENPU_ERR_BOUNDS;
                }
            }
        } else if (layer->op_type == (uint8_t)LITENPU_OP_ELEMWISE_ADD ||
                   layer->op_type == (uint8_t)LITENPU_OP_ELEMWISE_MUL) {
            uint64_t base_epi = (layer->op_type == (uint8_t)LITENPU_OP_ELEMWISE_ADD)
                ? (2u * (uint64_t)sizeof(litenpu_channel_epilogue_t))
                : (uint64_t)sizeof(litenpu_channel_epilogue_t);
            uint64_t epi_req = ((layer->flags & LITENPU_LAYER_FLAG_FUSED_LUT) != 0u) ? (64u + 256u) : base_epi;
            if (!check_pkg_region_bounds(layer->epilogue_pkg_off, epi_req, ctx->hdr->epilogue_bytes)) {
                return LITENPU_ERR_BOUNDS;
            }
        } else if (layer->op_type == (uint8_t)LITENPU_OP_LUT_ACT ||
                   (layer->op_type == (uint8_t)LITENPU_OP_CONCAT &&
                    (layer->flags & LITENPU_LAYER_FLAG_FUSED_LUT) != 0u)) {
            if (!check_pkg_region_bounds(layer->epilogue_pkg_off, 256u, ctx->hdr->epilogue_bytes)) {
                return LITENPU_ERR_BOUNDS;
            }
        } else if (layer->op_type == (uint8_t)LITENPU_OP_SOFTMAX) {
            if (!check_epi_with_optional_lut(ctx, layer, (uint64_t)sizeof(litenpu_channel_epilogue_t))) {
                return LITENPU_ERR_BOUNDS;
            }
        } else if (layer->op_type == (uint8_t)LITENPU_OP_LAYERNORM ||
                   layer->op_type == (uint8_t)LITENPU_OP_RMSNORM) {
            uint64_t n_recs = 1u + (((layer->flags & LITENPU_LAYER_FLAG_PER_CHANNEL_REQ) != 0u) ? (uint64_t)layer->in_c : 1u);
            if (!check_epi_with_optional_lut(ctx, layer, n_recs * (uint64_t)sizeof(litenpu_channel_epilogue_t))) {
                return LITENPU_ERR_BOUNDS;
            }
        } else if (layer->op_type == (uint8_t)LITENPU_OP_GEMM ||
                   layer->op_type == (uint8_t)LITENPU_OP_CONV2D) {
            uint32_t tn = (ctx->hw_caps.tile_n > 0u) ? (uint32_t)ctx->hw_caps.tile_n : 16u;
            uint32_t tk = (ctx->hw_caps.tile_k > 0u) ? (uint32_t)ctx->hw_caps.tile_k : 16u;
            if ((layer->flags & LITENPU_LAYER_FLAG_GROUP_QUANT) != 0u) {
                uint8_t gsz_log2 = (uint8_t)(layer->reserved1 & 0x0Fu);
                if ((layer->w_dtype != (uint8_t)LITENPU_DTYPE_INT4 &&
                     layer->w_dtype != (uint8_t)LITENPU_DTYPE_UINT4) ||
                    gsz_log2 < 4u || gsz_log2 > 7u) {
                    return LITENPU_ERR_BOUNDS;
                }
                uint32_t gsz = 1u << gsz_log2;
                if (gsz < tk || (gsz % tk) != 0u) {
                    return LITENPU_ERR_BOUNDS;
                }
            }
            uint32_t groups = (layer->op_type == (uint8_t)LITENPU_OP_CONV2D && rt_aux_u16(layer) > 1u)
                ? (uint32_t)rt_aux_u16(layer)
                : 1u;
            uint32_t c_in_g  = (uint32_t)layer->in_c  / groups;
            uint32_t c_out_g = (uint32_t)layer->out_c / groups;
            uint32_t k_min   = c_in_g;
            if (layer->op_type == (uint8_t)LITENPU_OP_CONV2D) {
                uint32_t kh = 0u, kw = 0u, sh = 0u, sw = 0u;
                rt_unpack_5b_kernel(layer, &kh, &kw, &sh, &sw);
                uint32_t c_k_step = ((layer->flags & LITENPU_LAYER_FLAG_SPATIAL_IM2COL) != 0u)
                    ? rt_align_up_u32(c_in_g, tk)
                    : c_in_g;
                k_min = kh * kw * c_k_step;
            }
            if (layer->k_padded != 0u && layer->k_padded < k_min) {
                return LITENPU_ERR_BOUNDS;
            }
            if (layer->n_padded != 0u && layer->n_padded < layer->out_c) {
                return LITENPU_ERR_BOUNDS;
            }
            uint32_t n_pad = (layer->n_padded >= layer->out_c)
                ? (uint32_t)layer->n_padded
                : (groups * rt_align_up_u32(c_out_g, tn));
            uint32_t k_pad = (layer->k_padded >= k_min)
                ? (uint32_t)layer->k_padded
                : rt_align_up_u32(k_min, tk);
            uint64_t nt_wb = rt_gemm_ntile_weight_bytes(ctx, layer, k_pad);
            uint64_t w_req = 0u;
            if (!rt_mul_u64((uint64_t)(n_pad / tn), nt_wb, &w_req) ||
                !check_pkg_region_bounds(layer->weight_pkg_off, w_req, ctx->hdr->weights_bytes)) {
                return LITENPU_ERR_BOUNDS;
            }
            uint32_t n_pad_g = n_pad / groups;
            uint64_t epi_cnt = (groups > 1u && layer->n_padded >= (groups * n_pad_g) && n_pad_g > 0u)
                ? (((uint64_t)(groups - 1u) * (uint64_t)n_pad_g) + (uint64_t)c_out_g)
                : (uint64_t)layer->out_c;
            uint64_t epi_rec = ((layer->flags & LITENPU_LAYER_FLAG_PER_CHANNEL_REQ) != 0u)
                ? (epi_cnt * (uint64_t)sizeof(litenpu_channel_epilogue_t))
                : (uint64_t)sizeof(litenpu_channel_epilogue_t);
            if (!check_epi_with_optional_lut(ctx, layer, epi_rec)) {
                return LITENPU_ERR_BOUNDS;
            }
        } else if (layer->op_type == (uint8_t)LITENPU_OP_DEPTHWISE_CONV2D) {
            uint32_t kh = 0u, kw = 0u, sh = 0u, sw = 0u;
            rt_unpack_5b_kernel(layer, &kh, &kw, &sh, &sw);
            uint32_t tn   = (rt_aux_u16(layer) > 0u) ? (uint32_t)rt_aux_u16(layer) : 16u;
            uint32_t ch   = (uint32_t)layer->out_c;
            uint64_t taps = (uint64_t)kh * (uint64_t)kw;
            uint64_t nt_m = (uint64_t)((ch - 1u) / tn);
            uint64_t nl_m = (uint64_t)((ch - 1u) % tn);
            uint64_t w_req = (((nt_m * taps) + (taps - 1u)) * (uint64_t)tn) + nl_m + 1u;
            if (!check_pkg_region_bounds(layer->weight_pkg_off, w_req, ctx->hdr->weights_bytes)) {
                return LITENPU_ERR_BOUNDS;
            }
            uint64_t epi_cnt = (layer->n_padded >= ch) ? (uint64_t)layer->n_padded : (uint64_t)ch;
            uint64_t epi_rec = ((layer->flags & LITENPU_LAYER_FLAG_PER_CHANNEL_REQ) != 0u)
                ? (epi_cnt * (uint64_t)sizeof(litenpu_channel_epilogue_t))
                : (uint64_t)sizeof(litenpu_channel_epilogue_t);
            if (!check_epi_with_optional_lut(ctx, layer, epi_rec)) {
                return LITENPU_ERR_BOUNDS;
            }
        } else if (layer->op_type == (uint8_t)LITENPU_OP_CONV_TRANSPOSE2D) {
            if ((layer->reserved5 & LITENPU_SUBFLAG_DECONV_INTERLEAVE) != 0u) {
                uint32_t sh = (uint32_t)((layer->reserved1 >> 4) & 0x0Fu);
                uint32_t sw = (uint32_t)(layer->reserved1 & 0x0Fu);
                if (sh == 0u || sw == 0u || layer->out_c == 0u ||
                    (uint32_t)layer->in_c != ((uint32_t)layer->out_c * sh * sw)) {
                    return LITENPU_ERR_BOUNDS;
                }
                return LITENPU_OK;
            }
            uint32_t kh = 0u, kw = 0u, sh = 0u, sw = 0u;
            rt_unpack_5b_kernel(layer, &kh, &kw, &sh, &sw);
            uint32_t groups = (rt_aux_u16(layer) > 0u) ? (uint32_t)rt_aux_u16(layer) : 1u;
            if (kh == 0u || kw == 0u || sh == 0u || sw == 0u ||
                layer->in_c == 0u || layer->out_c == 0u ||
                (layer->in_c % groups) != 0u || (layer->out_c % groups) != 0u) {
                return LITENPU_ERR_BOUNDS;
            }
            bool     w_is_4b   = (layer->w_dtype == (uint8_t)LITENPU_DTYPE_INT4 ||
                                  layer->w_dtype == (uint8_t)LITENPU_DTYPE_UINT4);
            bool     grp_quant = ((layer->flags & LITENPU_LAYER_FLAG_GROUP_QUANT) != 0u);
            uint32_t grp_size  = 0u;
            if (grp_quant) {
                uint8_t gsz_log2 = (uint8_t)(layer->reserved1 & 0x0Fu);
                if (!w_is_4b || gsz_log2 < 4u || gsz_log2 > 7u) {
                    return LITENPU_ERR_BOUNDS;
                }
                grp_size = 1u << gsz_log2;
            }
            uint64_t c_in_g   = (uint64_t)layer->in_c / (uint64_t)groups;
            uint64_t k_per_oc = (uint64_t)kh * (uint64_t)kw * c_in_g;
            uint64_t nib_b    = (k_per_oc + 1u) / 2u;
            uint64_t hdr_b    = grp_quant ? (((k_per_oc + grp_size - 1u) / grp_size) * 2u) : 0u;
            uint64_t oc_str   = w_is_4b ? (hdr_b + nib_b) : k_per_oc;
            uint64_t w_req    = 0u;
            if (!rt_mul_u64((uint64_t)layer->out_c, oc_str, &w_req) ||
                !check_pkg_region_bounds(layer->weight_pkg_off, w_req, ctx->hdr->weights_bytes)) {
                return LITENPU_ERR_BOUNDS;
            }
            uint64_t epi_rec = ((layer->flags & LITENPU_LAYER_FLAG_PER_CHANNEL_REQ) != 0u)
                ? ((uint64_t)layer->out_c * (uint64_t)sizeof(litenpu_channel_epilogue_t))
                : (uint64_t)sizeof(litenpu_channel_epilogue_t);
            if (!check_epi_with_optional_lut(ctx, layer, epi_rec)) {
                return LITENPU_ERR_BOUNDS;
            }
        } else if (layer->op_type == (uint8_t)LITENPU_OP_BATCHED_MATMUL) {
            uint64_t epi_rec = ((layer->flags & LITENPU_LAYER_FLAG_PER_CHANNEL_REQ) != 0u)
                ? ((uint64_t)layer->out_c * (uint64_t)sizeof(litenpu_channel_epilogue_t))
                : (uint64_t)sizeof(litenpu_channel_epilogue_t);
            if (!check_epi_with_optional_lut(ctx, layer, epi_rec)) {
                return LITENPU_ERR_BOUNDS;
            }
        } else if (layer->op_type == (uint8_t)LITENPU_OP_AVGPOOL2D ||
                   layer->op_type == (uint8_t)LITENPU_OP_GLOBAL_AVGPOOL2D ||
                   layer->op_type == (uint8_t)LITENPU_OP_MAXPOOL2D ||
                   layer->op_type == (uint8_t)LITENPU_OP_GLOBAL_MAXPOOL2D) {
            uint8_t r1_lo = (uint8_t)(layer->reserved1 & 0x0Fu);
            bool bypass_epi = ((layer->op_type == (uint8_t)LITENPU_OP_MAXPOOL2D ||
                                layer->op_type == (uint8_t)LITENPU_OP_GLOBAL_MAXPOOL2D) &&
                               r1_lo == 0u &&
                               !(layer->reserved0 == 1u && r1_lo == 0u));
            uint64_t epi_rec = bypass_epi ? 0u : (uint64_t)sizeof(litenpu_channel_epilogue_t);
            if ((epi_rec > 0u || (layer->flags & LITENPU_LAYER_FLAG_FUSED_LUT) != 0u) &&
                !check_epi_with_optional_lut(ctx, layer, epi_rec)) {
                return LITENPU_ERR_BOUNDS;
            }
        } else if (layer->op_type == (uint8_t)LITENPU_OP_RESIZE_BILINEAR) {
            if ((layer->reserved1 & 0x0Fu) != 0u &&
                !check_pkg_region_bounds(
                    layer->epilogue_pkg_off,
                    (uint64_t)sizeof(litenpu_channel_epilogue_t),
                    ctx->hdr->epilogue_bytes)) {
                return LITENPU_ERR_BOUNDS;
            }
        } else if (layer->op_type == (uint8_t)LITENPU_OP_GROUPNORM) {
            uint32_t g_cnt = (rt_aux_u16(layer) > 0u) ? (uint32_t)rt_aux_u16(layer) : 1u;
            uint64_t w_req = 16u + ((uint64_t)layer->out_c * 8u);
            if (layer->in_c == 0u || (layer->in_c % g_cnt) != 0u ||
                !check_pkg_region_bounds(layer->weight_pkg_off, w_req, ctx->hdr->weights_bytes)) {
                return LITENPU_ERR_BOUNDS;
            }
        } else if (layer->op_type == (uint8_t)LITENPU_OP_REDUCE_OP) {
            if (!check_pkg_region_bounds(
                    layer->epilogue_pkg_off,
                    (uint64_t)sizeof(litenpu_channel_epilogue_t),
                    ctx->hdr->epilogue_bytes)) {
                return LITENPU_ERR_BOUNDS;
            }
        } else if (layer->op_type == (uint8_t)LITENPU_OP_WHERE_SELECT) {
            uint8_t  w_sub   = layer->reserved5;
            uint64_t lut_req = (((w_sub & 1u) != 0u) ? 256u : 0u) + (((w_sub & 2u) != 0u) ? 256u : 0u);
            if (lut_req > 0u &&
                !check_pkg_region_bounds(layer->epilogue_pkg_off, lut_req, ctx->hdr->epilogue_bytes)) {
                return LITENPU_ERR_BOUNDS;
            }
        } else if (layer->op_type == (uint8_t)LITENPU_OP_PRELU) {
            uint64_t w_req = (uint64_t)layer->out_c * 4u;
            if (!check_pkg_region_bounds(layer->weight_pkg_off, w_req, ctx->hdr->weights_bytes) ||
                !check_pkg_region_bounds(
                    layer->epilogue_pkg_off,
                    (uint64_t)sizeof(litenpu_channel_epilogue_t),
                    ctx->hdr->epilogue_bytes)) {
                return LITENPU_ERR_BOUNDS;
            }
        }
    }
    return LITENPU_OK;
}

/* Context Initialization & Configuration ------------------------------------------------------- */

int litenpu_init(
    litenpu_context_t *ctx,
    const void        *pkg_addr,
    size_t             pkg_max_bytes,
    void              *arena_addr,
    size_t             arena_capacity)
{
    if (ctx == NULL || pkg_addr == NULL || arena_addr == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if ((((uintptr_t)pkg_addr   & (LITENPU_ALIGN_BYTES - 1u)) != 0u) ||
        (((uintptr_t)arena_addr & (LITENPU_ALIGN_BYTES - 1u)) != 0u)) {
        return LITENPU_ERR_ALIGNMENT;
    }
    if (pkg_max_bytes < sizeof(litenpu_pkg_header_t)) { /* includes 0: unbounded length is not allowed */
        return LITENPU_ERR_PKG_TRUNCATED;
    }

    litenpu_memset(ctx, 0, sizeof(*ctx));
    const litenpu_pkg_header_t *hdr = (const litenpu_pkg_header_t *)pkg_addr;

    if (hdr->magic != LITENPU_PKG_MAGIC) {
        return LITENPU_ERR_BAD_MAGIC;
    }
    if (!litenpu_pkg_abi_supported(hdr->abi_version)) {
        return LITENPU_ERR_BAD_ABI;
    }

    uint32_t total_u32 = 0u;
    int layout_rc = litenpu_pkg_layout(hdr, NULL, NULL, &total_u32);
    if (layout_rc != LITENPU_OK) {
        return layout_rc;
    }
    size_t total_pkg_bytes = (size_t)total_u32;
    if (total_pkg_bytes < sizeof(litenpu_pkg_header_t) || total_pkg_bytes > pkg_max_bytes) {
        return LITENPU_ERR_PKG_TRUNCATED;
    }

    const uint8_t *pkg_u8 = (const uint8_t *)pkg_addr;
    uint32_t calc_crc = litenpu_crc32(
        pkg_u8 + sizeof(litenpu_pkg_header_t),
        total_pkg_bytes - sizeof(litenpu_pkg_header_t)
    );
    if (calc_crc != hdr->payload_crc32) {
        return LITENPU_ERR_CRC_MISMATCH;
    }

    if (arena_capacity < (size_t)hdr->arena_bytes) {
        return LITENPU_ERR_ARENA_TOO_SMALL;
    }
    if (((uint64_t)hdr->input_offset + (uint64_t)hdr->input_bytes) > (uint64_t)hdr->arena_bytes ||
        ((uint64_t)hdr->output_offset + (uint64_t)hdr->output_bytes) > (uint64_t)hdr->arena_bytes) {
        return LITENPU_ERR_BOUNDS;
    }

    uint8_t io_cnt = (uint8_t)hdr->reserved_u8;
    if (io_cnt > 0u) {
        const litenpu_pkg_io_binding_t *bindings = rt_pkg_io_bindings(hdr);
        if (bindings == NULL) {
            return LITENPU_ERR_PKG_TRUNCATED;
        }
        for (uint32_t i = 0u; i < (uint32_t)io_cnt; ++i) {
            const litenpu_pkg_io_binding_t *b = &bindings[i];
            uint32_t storage_bytes = 0u;
            if (b->direction > (uint8_t)LITENPU_IO_DIR_STATE_INOUT) {
                return LITENPU_ERR_BAD_ABI;
            }
            if (b->dtype != (uint8_t)LITENPU_DTYPE_INT8 &&
                b->dtype != (uint8_t)LITENPU_DTYPE_UINT8 &&
                b->dtype != (uint8_t)LITENPU_DTYPE_INT32) {
                return LITENPU_ERR_UNSUPPORTED_DTYPE;
            }
            if (litenpu_io_binding_storage_bytes(b, &storage_bytes) != 0) {
                return LITENPU_ERR_BAD_ABI;
            }
            if (litenpu_io_binding_prepack_kind(b) != (uint8_t)LITENPU_IO_PREPACK_NONE &&
                !(b->direction == (uint8_t)LITENPU_IO_DIR_INPUT ||
                  b->direction == (uint8_t)LITENPU_IO_DIR_STATE_INOUT)) {
                return LITENPU_ERR_BAD_ABI;
            }
            if (((uint64_t)b->arena_offset + (uint64_t)storage_bytes) > (uint64_t)hdr->arena_bytes) {
                return LITENPU_ERR_BOUNDS;
            }
        }
    }

    int rc = litenpu_hal_read_caps(&ctx->hw_caps);
    if (rc != LITENPU_OK) {
        return rc;
    }

    /* Hardware ABI (`CAPS0[31:24]`) is independent of the package ABI. */
    if (ctx->hw_caps.abi_version != (uint8_t)LITENPU_HW_ABI_VERSION ||
        hdr->tile_m <= 0 || (uint8_t)hdr->tile_m != ctx->hw_caps.tile_m ||
        hdr->tile_n <= 0 || (uint8_t)hdr->tile_n != ctx->hw_caps.tile_n ||
        hdr->tile_k <= 0 || (uint8_t)hdr->tile_k != ctx->hw_caps.tile_k) {
        return LITENPU_ERR_HW_CAPS_MISMATCH;
    }

    /* Geometry gate: weights are packed per `simd_k` lane groups; reject degenerate / inconsistent caps. */
    if (ctx->hw_caps.simd_k == 0u || ctx->hw_caps.lanes_n == 0u ||
        (ctx->hw_caps.tile_k % ctx->hw_caps.simd_k) != 0u ||
        (ctx->hw_caps.tile_n % ctx->hw_caps.lanes_n) != 0u) {
        return LITENPU_ERR_HW_CAPS_MISMATCH;
    }
    uint32_t pkg_simd_k = LITENPU_PKG_SIMD_K(hdr->flags);
    if (pkg_simd_k != 0u && pkg_simd_k != (uint32_t)ctx->hw_caps.simd_k) {
        return LITENPU_ERR_HW_CAPS_MISMATCH;
    }

    uint32_t req_features  = LITENPU_PKG_REQUIRED_FEATURES(hdr->flags);
    uint32_t req_onchip_kb = LITENPU_PKG_REQUIRED_ONCHIP_KB(hdr->flags);
    if ((req_features & ~ctx->hw_caps.feature_mask) != 0u) {
        return LITENPU_ERR_HW_CAPS_MISMATCH;
    }
    if (((uint64_t)req_onchip_kb * 1024u) > (uint64_t)ctx->hw_caps.onchip_arena_bytes) {
        return LITENPU_ERR_HW_CAPS_MISMATCH;
    }

    if ((hdr->input_dtype != (uint8_t)LITENPU_DTYPE_INT8  &&
         hdr->input_dtype != (uint8_t)LITENPU_DTYPE_UINT8 &&
         hdr->input_dtype != (uint8_t)LITENPU_DTYPE_INT32) ||
        (hdr->output_dtype != (uint8_t)LITENPU_DTYPE_INT8  &&
         hdr->output_dtype != (uint8_t)LITENPU_DTYPE_UINT8 &&
         hdr->output_dtype != (uint8_t)LITENPU_DTYPE_INT32)) {
        return LITENPU_ERR_UNSUPPORTED_DTYPE;
    }
    /*
     * HW dtype gate: INT8/UINT8 primary inputs must be supported by the synthesized datapath. A UINT8 input
     * on a bitstream without UINT8 support is only tolerated for pure CPU-fallback packages (no POINTWISE
     * requirement and no HW-accelerated layer, checked per layer below).
     */
    if (hdr->input_dtype != (uint8_t)LITENPU_DTYPE_INT32 &&
        hdr->input_dtype < 32u &&
        !rt_dtype_supported(ctx->hw_caps.dtype_mask, (uint32_t)hdr->input_dtype)) {
        bool u8_on_hw = (hdr->input_dtype != (uint8_t)LITENPU_DTYPE_UINT8) ||
                        ((req_features & LITENPU_FEAT_POINTWISE) != 0u);
        if (!u8_on_hw) {
            const litenpu_layer_desc_t *lyr = (const litenpu_layer_desc_t *)(pkg_u8 + sizeof(litenpu_pkg_header_t));
            for (uint32_t i = 0u; i < hdr->num_layers; ++i) {
                if ((lyr[i].flags & LITENPU_LAYER_FLAG_HW_ACCEL) != 0u &&
                    (lyr[i].in_dtype == (uint8_t)LITENPU_DTYPE_UINT8)) {
                    u8_on_hw = true;
                    break;
                }
            }
        }
        if (u8_on_hw) {
            return LITENPU_ERR_HW_CAPS_MISMATCH;
        }
    }

    ctx->hdr                = hdr;
    ctx->layers             = (const litenpu_layer_desc_t *)(pkg_u8 + sizeof(litenpu_pkg_header_t));
    ctx->weights_blob       = (const int8_t *)(pkg_u8 + hdr->weights_offset);
    ctx->epilogue_blob      = pkg_u8 + hdr->epilogue_offset;
    ctx->arena              = (uint8_t *)arena_addr;
    ctx->arena_capacity     = (uint32_t)arena_capacity;
    ctx->pkg_total_bytes    = (uint32_t)total_pkg_bytes;
    ctx->max_k_chunk        = LITENPU_DEFAULT_MAX_K_CHUNK;
    ctx->arena_dirty_cpu_lo = 0u;
    ctx->arena_dirty_cpu_hi = 0u;

    for (uint32_t i = 0; i < hdr->num_layers; ++i) {
        rc = validate_layer_bounds(ctx, &ctx->layers[i]);
        if (rc != LITENPU_OK) {
            return rc;
        }
    }

    litenpu_hal_sync_for_device(pkg_addr, (uint32_t)total_pkg_bytes);
    if (hdr->arena_bytes > 0u) {
        litenpu_hal_sync_for_device(arena_addr, hdr->arena_bytes);
    }
    litenpu_invalidate_baked_cache();
    return LITENPU_OK;
}

void litenpu_set_max_k_chunk(litenpu_context_t *ctx, uint32_t max_k_chunk)
{
    if (ctx == NULL) {
        return;
    }
    ctx->max_k_chunk = (max_k_chunk == 0u) ? LITENPU_DEFAULT_MAX_K_CHUNK : max_k_chunk;
}

void litenpu_set_layer_prof_buffer(
    litenpu_context_t    *ctx,
    litenpu_layer_prof_t *prof_buf,
    uint32_t              prof_capacity)
{
    if (ctx == NULL) {
        return;
    }
    ctx->layer_prof     = prof_buf;
    ctx->layer_prof_cap = (prof_buf != NULL) ? prof_capacity : 0u;
}

/* CPU Fallback Operator Dispatcher ------------------------------------------------------------- */

static inline const uint8_t *resolve_cpu_fused_lut(
    const litenpu_context_t    *ctx,
    const litenpu_layer_desc_t *layer,
    uint64_t                    epi_rec_bytes)
{
    if ((layer->flags & LITENPU_LAYER_FLAG_FUSED_LUT) == 0u) {
        return NULL;
    }
    uint64_t lut_off = 0u;
    uint64_t lut_end = 0u;
    uint64_t aligned_epi = rt_align_up_u64(epi_rec_bytes, (uint64_t)LITENPU_ALIGN_BYTES);
    if (!rt_add_u64((uint64_t)layer->epilogue_pkg_off, aligned_epi, &lut_off) ||
        !rt_add_u64(lut_off, 256u, &lut_end) ||
        lut_end > (uint64_t)ctx->hdr->epilogue_bytes) {
        return NULL;
    }
    return ctx->epilogue_blob + (size_t)lut_off;
}

static inline void apply_cpu_post_lut_rows(
    int8_t        *dst,
    uint32_t       m_rows,
    uint32_t       out_c,
    uint32_t       dst_str,
    const uint8_t *lut)
{
    if (lut == NULL) {
        return;
    }
    for (uint32_t m = 0u; m < m_rows; ++m) {
        uint8_t *drow = (uint8_t *)dst + ((size_t)m * dst_str);
        for (uint32_t c = 0u; c < out_c; ++c) {
            drow[c] = lut[drow[c]];
        }
    }
}

static int run_cpu_layer(
    litenpu_context_t          *ctx,
    const litenpu_layer_desc_t *layer,
    const int8_t               *src_override,
    int8_t                     *dst_override)
{
    const int8_t *src = (src_override != NULL)
        ? src_override
        : (const int8_t *)(ctx->arena + layer->in_arena_off);
    int8_t *dst = (dst_override != NULL)
        ? dst_override
        : (int8_t *)(ctx->arena + layer->out_arena_off);

    uint32_t s1_str  = rt_layer_src1_stride(ctx, layer);
    uint32_t s2_str  = rt_layer_src2_stride(ctx, layer);
    uint32_t dst_str = rt_layer_dst_stride(ctx, layer);

    const void *epi = check_pkg_region_bounds(
            layer->epilogue_pkg_off,
            (uint64_t)sizeof(litenpu_channel_epilogue_t),
            ctx->hdr->epilogue_bytes)
        ? (const void *)(ctx->epilogue_blob + layer->epilogue_pkg_off)
        : NULL;

    switch (layer->op_type) {
    case LITENPU_OP_GEMM:
    case LITENPU_OP_CONV2D: {
        uint32_t tn        = (ctx->hw_caps.tile_n > 0u) ? (uint32_t)ctx->hw_caps.tile_n : 16u;
        uint32_t n_rec_cnt = (layer->n_padded >= layer->out_c)
            ? (uint32_t)layer->n_padded
            : rt_align_up_u32(layer->out_c, tn);
        size_t epi_rec = ((layer->flags & LITENPU_LAYER_FLAG_PER_CHANNEL_REQ) != 0u)
            ? ((size_t)n_rec_cnt * sizeof(litenpu_channel_epilogue_t))
            : sizeof(litenpu_channel_epilogue_t);
        size_t epi_rec_min = ((layer->flags & LITENPU_LAYER_FLAG_PER_CHANNEL_REQ) != 0u)
            ? ((size_t)layer->out_c * sizeof(litenpu_channel_epilogue_t))
            : sizeof(litenpu_channel_epilogue_t);
        const uint8_t *lut = resolve_cpu_fused_lut(ctx, layer, epi_rec);
        if (lut == NULL) {
            lut = resolve_cpu_fused_lut(ctx, layer, epi_rec_min);
        }
        if (layer->op_type == (uint8_t)LITENPU_OP_GEMM) {
            return litenpu_gemm_ex(
                layer, &ctx->hw_caps, s1_str, dst_str,
                src, ctx->weights_blob + layer->weight_pkg_off, dst, epi, lut
            );
        }
        return litenpu_conv2d_nhwc_ex(
            layer, &ctx->hw_caps, s1_str, dst_str,
            src, ctx->weights_blob + layer->weight_pkg_off, dst, epi, lut
        );
    }

    case LITENPU_OP_MAXPOOL2D: {
        int rc = litenpu_maxpool2d_nhwc_ex(layer, s1_str, src, dst, epi);
        if (rc == LITENPU_OK && (layer->flags & LITENPU_LAYER_FLAG_FUSED_LUT) != 0u) {
            uint8_t r1_lo = (uint8_t)(layer->reserved1 & 0x0Fu);
            size_t epi_rec = (r1_lo != 0u || (layer->reserved0 == 1u && r1_lo == 0u))
                ? sizeof(litenpu_channel_epilogue_t) : 0u;
            apply_cpu_post_lut_rows(
                dst, (uint32_t)layer->out_h * (uint32_t)layer->out_w,
                layer->out_c, dst_str, resolve_cpu_fused_lut(ctx, layer, epi_rec)
            );
        }
        return rc;
    }

    case LITENPU_OP_GLOBAL_MAXPOOL2D: {
        uint32_t in_h      = (layer->in_h > 0u) ? (uint32_t)layer->in_h : 1u;
        uint32_t in_w      = (layer->in_w > 0u) ? (uint32_t)layer->in_w : 1u;
        uint32_t ch        = (layer->out_c > 0u) ? (uint32_t)layer->out_c : (uint32_t)layer->in_c;
        int      in_is_u8  = (layer->in_dtype == (uint8_t)LITENPU_DTYPE_UINT8) ? 1 : 0;
        int      out_is_u8 = ((layer->flags & LITENPU_LAYER_FLAG_FUSED_LUT) != 0u)
                             ? (((layer->reserved5 & LITENPU_SUBFLAG_PRE_LUT_UINT8) != 0u) ? 1 : 0)
                             : ((rt_out_dtype_code(layer) == (uint8_t)LITENPU_DTYPE_UINT8) ? 1 : 0);
        int32_t  in_zp_v   = in_is_u8  ? (int32_t)(uint8_t)layer->in_zp  : (int32_t)layer->in_zp;
        int32_t  out_zp_v  = out_is_u8 ? (int32_t)(uint8_t)layer->out_zp : (int32_t)layer->out_zp;
        int32_t  min_init  = in_is_u8  ? 0 : -128;
        uint8_t  r1_lo     = (uint8_t)(layer->reserved1 & 0x0Fu);
        bool     has_epi   = (r1_lo != 0u || (layer->reserved0 == 1u && r1_lo == 0u) ||
                              in_zp_v != out_zp_v || in_is_u8 != out_is_u8) && (epi != NULL);
        litenpu_channel_epilogue_t epi_rec = { 0, 0, 0u, 0, { 0u, 0u } };
        if (has_epi) {
            litenpu_memcpy(&epi_rec, epi, sizeof(epi_rec));
        }
        int      do_res    = (has_epi && epi_rec.mult != 0) ? 1 : 0;
        int8_t   zp_s8     = (int8_t)(out_is_u8 ? ((uint8_t)layer->out_zp ^ 0x80u) : (uint8_t)layer->out_zp);
        int16_t  cmin_s    = (int16_t)(out_is_u8 ? ((int32_t)layer->clamp_min - 128) : (int32_t)layer->clamp_min);
        int16_t  cmax_s    = (int16_t)(out_is_u8 ? ((int32_t)layer->clamp_max - 128) : (int32_t)layer->clamp_max);
        uint8_t *dst_u8    = (uint8_t *)dst;

        for (uint32_t c = 0u; c < ch; ++c) {
            int32_t max_val = min_init;
            for (uint32_t ih = 0u; ih < in_h; ++ih) {
                for (uint32_t iw = 0u; iw < in_w; ++iw) {
                    int8_t raw = src[((((size_t)ih * in_w) + iw) * s1_str) + c];
                    int32_t v  = in_is_u8 ? (int32_t)(uint8_t)raw : (int32_t)raw;
                    if (v > max_val) {
                        max_val = v;
                    }
                }
            }
            if (do_res) {
                int8_t q_s8 = litenpu_requantize_scalar(
                    max_val, epi_rec.effective_bias, epi_rec.mult, epi_rec.rshift, zp_s8, cmin_s, cmax_s
                );
                dst_u8[c] = out_is_u8 ? (uint8_t)((uint8_t)q_s8 ^ 0x80u) : (uint8_t)q_s8;
            } else {
                int32_t clamped = max_val;
                if (clamped < (int32_t)layer->clamp_min) clamped = (int32_t)layer->clamp_min;
                if (clamped > (int32_t)layer->clamp_max) clamped = (int32_t)layer->clamp_max;
                dst_u8[c] = (uint8_t)clamped;
            }
        }
        if ((layer->flags & LITENPU_LAYER_FLAG_FUSED_LUT) != 0u) {
            size_t epi_rec_bytes = (r1_lo != 0u || (layer->reserved0 == 1u && r1_lo == 0u))
                ? sizeof(litenpu_channel_epilogue_t) : 0u;
            apply_cpu_post_lut_rows(
                dst, (uint32_t)layer->out_h * (uint32_t)layer->out_w,
                layer->out_c, dst_str, resolve_cpu_fused_lut(ctx, layer, epi_rec_bytes)
            );
        }
        return LITENPU_OK;
    }

    case LITENPU_OP_AVGPOOL2D:
    case LITENPU_OP_GLOBAL_AVGPOOL2D: {
        int rc = (layer->op_type == (uint8_t)LITENPU_OP_AVGPOOL2D)
            ? litenpu_avgpool2d_nhwc_ex(layer, s1_str, src, dst, epi)
            : litenpu_global_avgpool2d_nhwc_ex(layer, s1_str, src, dst, epi);
        if (rc == LITENPU_OK && (layer->flags & LITENPU_LAYER_FLAG_FUSED_LUT) != 0u) {
            apply_cpu_post_lut_rows(
                dst, (uint32_t)layer->out_h * (uint32_t)layer->out_w,
                layer->out_c, dst_str, resolve_cpu_fused_lut(ctx, layer, sizeof(litenpu_channel_epilogue_t))
            );
        }
        return rc;
    }

    case LITENPU_OP_DEPTHWISE_CONV2D: {
        size_t epi_rec = ((layer->flags & LITENPU_LAYER_FLAG_PER_CHANNEL_REQ) != 0u)
            ? ((size_t)layer->n_padded * sizeof(litenpu_channel_epilogue_t))
            : sizeof(litenpu_channel_epilogue_t);
        return litenpu_depthwise_conv2d_nhwc_ex(
            layer, s1_str, dst_str, src, ctx->weights_blob + layer->weight_pkg_off,
            dst, epi, resolve_cpu_fused_lut(ctx, layer, epi_rec)
        );
    }

    case LITENPU_OP_CONV_TRANSPOSE2D: {
        if ((layer->reserved5 & LITENPU_SUBFLAG_DECONV_INTERLEAVE) != 0u) {
            return litenpu_deconv_interleave_ex(layer, s1_str, dst_str, src, dst);
        }
        size_t epi_rec = ((layer->flags & LITENPU_LAYER_FLAG_PER_CHANNEL_REQ) != 0u)
            ? ((size_t)layer->out_c * sizeof(litenpu_channel_epilogue_t))
            : sizeof(litenpu_channel_epilogue_t);
        return litenpu_conv_transpose2d_nhwc_ex(
            layer, s1_str, dst_str, src, ctx->weights_blob + layer->weight_pkg_off,
            dst, epi, resolve_cpu_fused_lut(ctx, layer, epi_rec)
        );
    }

    case LITENPU_OP_FLATTEN_RESHAPE: {
        size_t elem_b = (layer->in_dtype == (uint8_t)LITENPU_DTYPE_INT32) ? 4u : 1u;
        size_t nbytes = (size_t)layer->out_h * (size_t)layer->out_w * (size_t)layer->out_c * elem_b;
        if (dst != src && nbytes > 0u) {
            litenpu_memmove(dst, src, nbytes);
        }
        return LITENPU_OK;
    }

    case LITENPU_OP_ELEMWISE_ADD: {
        const int8_t  *src2 = (const int8_t *)(ctx->arena + layer->in2_arena_off);
        const void    *epi2 = check_pkg_region_bounds(
                layer->epilogue_pkg_off,
                2u * (uint64_t)sizeof(litenpu_channel_epilogue_t),
                ctx->hdr->epilogue_bytes)
            ? (const void *)(ctx->epilogue_blob + layer->epilogue_pkg_off)
            : NULL;
        const uint8_t *lut  = (((layer->flags & LITENPU_LAYER_FLAG_FUSED_LUT) != 0u) &&
                               check_pkg_region_bounds(layer->epilogue_pkg_off, 64u + 256u, ctx->hdr->epilogue_bytes))
            ? (ctx->epilogue_blob + layer->epilogue_pkg_off + 64u)
            : NULL;
        return litenpu_elemwise_add_ex(layer, s1_str, s2_str, dst_str, src, src2, dst, epi2, lut);
    }

    case LITENPU_OP_ELEMWISE_MUL: {
        const int8_t  *src2 = (const int8_t *)(ctx->arena + layer->in2_arena_off);
        const uint8_t *lut  = (((layer->flags & LITENPU_LAYER_FLAG_FUSED_LUT) != 0u) &&
                               check_pkg_region_bounds(layer->epilogue_pkg_off, 64u + 256u, ctx->hdr->epilogue_bytes))
            ? (ctx->epilogue_blob + layer->epilogue_pkg_off + 64u)
            : NULL;
        return litenpu_elemwise_mul_ex(layer, s1_str, s2_str, dst_str, src, src2, dst, epi, lut);
    }

    case LITENPU_OP_LUT_ACT: {
        const uint8_t *lut = check_pkg_region_bounds(layer->epilogue_pkg_off, 256u, ctx->hdr->epilogue_bytes)
            ? (ctx->epilogue_blob + layer->epilogue_pkg_off)
            : NULL;
        return litenpu_lut_act_ex(layer, s1_str, dst_str, src, dst, lut);
    }

    case LITENPU_OP_CONCAT: {
        const uint8_t *lut = (((layer->flags & LITENPU_LAYER_FLAG_FUSED_LUT) != 0u) &&
                              check_pkg_region_bounds(layer->epilogue_pkg_off, 256u, ctx->hdr->epilogue_bytes))
            ? (ctx->epilogue_blob + layer->epilogue_pkg_off)
            : NULL;
        return litenpu_concat_ex(layer, s1_str, dst_str, src, dst, lut);
    }

    case LITENPU_OP_SLICE:
        return litenpu_slice_ex(layer, s1_str, dst_str, src, dst);

    case LITENPU_OP_PAD:
        return litenpu_pad_nhwc_ex(layer, s1_str, dst_str, src, dst);

    case LITENPU_OP_RESIZE_NEAREST:
        return litenpu_resize_nearest_ex(layer, s1_str, dst_str, src, dst);

    case LITENPU_OP_GATHER: {
        const int8_t *tbl_ptr = NULL;
        const void   *idx_ptr = NULL;
        uint32_t      tbl_str = 0u;
        if ((layer->reserved0 & LITENPU_GATHER_R0_WEIGHT_TABLE) != 0u) {
            tbl_ptr = ctx->weights_blob + layer->weight_pkg_off;
            tbl_str = (layer->k_padded > 0u) ? (uint32_t)layer->k_padded : (uint32_t)layer->out_c;
            idx_ptr = (const void *)src;
        } else if ((layer->reserved0 & LITENPU_GATHER_R0_CONST_INDICES) != 0u) {
            tbl_ptr = src;
            tbl_str = s1_str;
            idx_ptr = (const void *)(ctx->weights_blob + layer->weight_pkg_off);
        } else {
            tbl_ptr = src;
            tbl_str = s1_str;
            idx_ptr = (const void *)(ctx->arena + layer->in2_arena_off);
        }
        return litenpu_gather_ex(layer, tbl_str, dst_str, tbl_ptr, idx_ptr, dst);
    }

    case LITENPU_OP_BATCHED_MATMUL: {
        const int8_t *src2 = (const int8_t *)(ctx->arena + layer->in2_arena_off);
        size_t epi_rec = ((layer->flags & LITENPU_LAYER_FLAG_PER_CHANNEL_REQ) != 0u)
            ? ((size_t)layer->out_c * sizeof(litenpu_channel_epilogue_t))
            : sizeof(litenpu_channel_epilogue_t);
        return litenpu_bmm_ex(
            layer, s1_str, s2_str, dst_str, src, src2, dst, epi,
            resolve_cpu_fused_lut(ctx, layer, epi_rec)
        );
    }

    case LITENPU_OP_TRANSPOSE_2D:
        return litenpu_transpose_2d_ex(layer, s1_str, dst_str, src, dst);

    case LITENPU_OP_LAYERNORM:
        return litenpu_layernorm_ex(layer, s1_str, dst_str, src, dst, epi);

    case LITENPU_OP_RMSNORM:
        return litenpu_rmsnorm_ex(layer, s1_str, dst_str, src, dst, epi);

    case LITENPU_OP_SOFTMAX:
        return litenpu_softmax_ex(layer, s1_str, dst_str, src, dst, epi);

    case LITENPU_OP_ARGMAX:
        return litenpu_argmax_ex(layer, s1_str, src, dst);

    case LITENPU_OP_RESIZE_BILINEAR:
        return litenpu_resize_bilinear_nhwc_ex(layer, s1_str, dst_str, src, dst, epi);

    case LITENPU_OP_DEPTH_TO_SPACE:
        return litenpu_depth_to_space_ex(layer, s1_str, dst_str, src, dst);

    case LITENPU_OP_GROUPNORM:
        return litenpu_groupnorm_ex(
            layer, s1_str, dst_str, src,
            (const void *)(ctx->weights_blob + layer->weight_pkg_off), dst
        );

    case LITENPU_OP_REDUCE_OP:
        return litenpu_reduce_op_ex(layer, s1_str, dst_str, src, dst, epi);

    case LITENPU_OP_WHERE_SELECT: {
        const int8_t  *x_ptr = ((layer->reserved0 & 1u) == 0u)
            ? (const int8_t *)(ctx->arena + layer->in2_arena_off)
            : NULL;
        const int8_t  *y_ptr = ((layer->reserved0 & 2u) == 0u)
            ? (const int8_t *)(ctx->arena + layer->pads_packed)
            : NULL;
        uint8_t        w_sub = layer->reserved5;
        const uint8_t *epi_c = ctx->epilogue_blob + layer->epilogue_pkg_off;
        const uint8_t *x_lut = ((w_sub & 1u) != 0u) ? epi_c : NULL;
        const uint8_t *y_lut = ((w_sub & 2u) != 0u) ? (epi_c + (((w_sub & 1u) != 0u) ? 256u : 0u)) : NULL;
        return litenpu_where_select_ex(
            layer, s1_str, src, x_ptr, y_ptr, x_lut, y_lut, dst_str, dst
        );
    }

    case LITENPU_OP_PRELU:
        return litenpu_prelu_ex(
            layer, s1_str, dst_str, src,
            (const void *)(ctx->weights_blob + layer->weight_pkg_off), dst, epi
        );

    default:
        return LITENPU_ERR_UNSUPPORTED_OP;
    }
}

/* Cache Coherency, Compaction & Graph Execution Helpers ---------------------------------------- */

static inline void mark_interval(uint32_t *lo, uint32_t *hi, uint32_t off, uint32_t len, bool is_onchip)
{
    if (len == 0u || is_onchip) {
        return;
    }
    uint32_t end = off + len;
    if (*lo >= *hi) {
        *lo = off;
        *hi = end;
    } else {
        if (off < *lo) {
            *lo = off;
        }
        if (end > *hi) {
            *hi = end;
        }
    }
}

static inline void timed_sync_for_device(
    litenpu_context_t    *ctx,
    const void           *addr,
    uint32_t              bytes,
    litenpu_layer_prof_t *lprof)
{
    uint32_t t_s  = litenpu_hal_read_cycles32();
    litenpu_hal_sync_for_device(addr, bytes);
    uint32_t dt_s = litenpu_hal_read_cycles32() - t_s;
    ctx->last_stats.cache_sync_cycles += dt_s;
    ctx->last_stats.cache_sync_count  += 1u;
    if (lprof != NULL) {
        lprof->cache_sync_cycles += dt_s;
    }
}

static inline void timed_sync_for_cpu(
    litenpu_context_t    *ctx,
    const void           *addr,
    uint32_t              bytes,
    litenpu_layer_prof_t *lprof)
{
    uint32_t t_s  = litenpu_hal_read_cycles32();
    litenpu_hal_sync_for_cpu(addr, bytes);
    uint32_t dt_s = litenpu_hal_read_cycles32() - t_s;
    ctx->last_stats.cache_sync_cycles += dt_s;
    ctx->last_stats.cache_sync_count  += 1u;
    if (lprof != NULL) {
        lprof->cache_sync_cycles += dt_s;
    }
}

static inline int flush_pending_hw_batch_timed(litenpu_context_t *ctx)
{
    if (litenpu_hw_pending_batch_count() == 0u) {
        return LITENPU_OK;
    }
    uint32_t t_fl = litenpu_hal_read_cycles32();
    int rc = litenpu_hw_flush_batch(ctx);
    ctx->last_stats.hw_wall_cycles += (litenpu_hal_read_cycles32() - t_fl);
    return rc;
}

static inline void sync_arena_cpu_to_device(
    litenpu_context_t    *ctx,
    litenpu_layer_prof_t *lprof)
{
    if (ctx->arena_dirty_cpu_lo < ctx->arena_dirty_cpu_hi) {
        uint32_t lo = ctx->arena_dirty_cpu_lo;
        uint32_t hi = ctx->arena_dirty_cpu_hi;
        timed_sync_for_device(ctx, ctx->arena + lo, hi - lo, lprof);
        ctx->arena_dirty_cpu_lo = 0u;
        ctx->arena_dirty_cpu_hi = 0u;
    }
}

static inline void sync_arena_hw_to_cpu(
    litenpu_context_t    *ctx,
    uint32_t             *hw_lo,
    uint32_t             *hw_hi,
    litenpu_layer_prof_t *lprof)
{
    if (*hw_lo < *hw_hi) {
        uint32_t lo = *hw_lo;
        uint32_t hi = *hw_hi;
        timed_sync_for_cpu(ctx, ctx->arena + lo, hi - lo, lprof);
        *hw_lo = 0u;
        *hw_hi = 0u;
    }
}

static inline int compact_hw_rows_if_needed(
    litenpu_context_t          *ctx,
    const litenpu_layer_desc_t *layer,
    int8_t                     *out_ptr,
    uint32_t                    m_rows,
    uint32_t                    hw_stride,
    uint32_t                   *dirty_hw_lo,
    uint32_t                   *dirty_hw_hi,
    litenpu_layer_prof_t       *lprof)
{
    if ((layer->flags & (LITENPU_LAYER_FLAG_STRIDED_OUT |
                         LITENPU_LAYER_FLAG_PAD64_OUT   |
                         LITENPU_LAYER_FLAG_TILE_BLOCKED_OUT)) == 0u &&
        hw_stride > (uint32_t)layer->out_c &&
        m_rows > 1u) {
        int frc = flush_pending_hw_batch_timed(ctx);
        if (frc != LITENPU_OK) {
            return frc;
        }
        sync_arena_hw_to_cpu(ctx, dirty_hw_lo, dirty_hw_hi, lprof);
        uint32_t t_cp  = litenpu_hal_read_cycles32();
        litenpu_compact_rows_inplace(out_ptr, m_rows, hw_stride, layer->out_c);
        uint32_t dt_cp = litenpu_hal_read_cycles32() - t_cp;
        ctx->last_stats.compact_cycles += dt_cp;
        if (lprof != NULL) {
            lprof->compact_cycles += dt_cp;
        }
        mark_interval(
            &ctx->arena_dirty_cpu_lo,
            &ctx->arena_dirty_cpu_hi,
            layer->out_arena_off,
            m_rows * (uint32_t)layer->out_c,
            rt_layer_out_onchip(layer)
        );
    }
    return LITENPU_OK;
}

static inline bool is_noop_alias_layer(const litenpu_layer_desc_t *layer)
{
    if (layer->op_type == (uint8_t)LITENPU_OP_NOP) {
        return true;
    }
    if (layer->op_type == (uint8_t)LITENPU_OP_FLATTEN_RESHAPE &&
        (layer->flags & LITENPU_LAYER_FLAG_IN_PLACE_ALIAS) != 0u &&
        rt_layer_in_onchip(layer) == rt_layer_out_onchip(layer) &&
        layer->in_arena_off == layer->out_arena_off) {
        return true;
    }
    return false;
}

static inline bool layer_uses_in2_tensor(const litenpu_layer_desc_t *layer)
{
    if (layer->op_type == (uint8_t)LITENPU_OP_GATHER) {
        return (layer->reserved0 & (LITENPU_GATHER_R0_WEIGHT_TABLE | LITENPU_GATHER_R0_CONST_INDICES)) == 0u;
    }
    if (layer->op_type == (uint8_t)LITENPU_OP_WHERE_SELECT) {
        return (layer->reserved0 & 1u) == 0u;
    }
    return (layer->op_type == (uint8_t)LITENPU_OP_ELEMWISE_ADD ||
            layer->op_type == (uint8_t)LITENPU_OP_ELEMWISE_MUL ||
            layer->op_type == (uint8_t)LITENPU_OP_BATCHED_MATMUL);
}

static inline bool ranges_overlap(
    const void *a,
    size_t      a_bytes,
    const void *b,
    size_t      b_bytes)
{
    if (a == NULL || b == NULL || a_bytes == 0u || b_bytes == 0u) {
        return false;
    }
    uintptr_t a0 = (uintptr_t)a;
    uintptr_t b0 = (uintptr_t)b;
    if (a0 < b0) {
        return (size_t)(b0 - a0) < a_bytes;
    }
    return (size_t)(a0 - b0) < b_bytes;
}

static inline bool arena_intervals_overlap(
    uint32_t off_a,
    uint64_t len_a,
    uint32_t off_b,
    uint64_t len_b)
{
    if (len_a == 0u || len_b == 0u) {
        return false;
    }
    uint64_t a0 = (uint64_t)off_a;
    uint64_t b0 = (uint64_t)off_b;
    if (a0 < b0) {
        return (b0 - a0) < len_a;
    }
    return (a0 - b0) < len_b;
}

static uint64_t rt_layer_in_span_u64(
    const litenpu_context_t    *ctx,
    const litenpu_layer_desc_t *layer)
{
    uint64_t in_rows = rt_layer_total_in_rows64(layer);
    uint64_t s1_str  = (uint64_t)rt_layer_src1_stride(ctx, layer);
    if ((layer->flags & LITENPU_LAYER_FLAG_TILE_BLOCKED_IN) != 0u) {
        return rt_align_up_u64(in_rows, (uint64_t)ctx->hw_caps.tile_m) *
               rt_align_up_u64((uint64_t)layer->in_c, (uint64_t)ctx->hw_caps.tile_k);
    }
    if (layer->op_type == (uint8_t)LITENPU_OP_GATHER) {
        if ((layer->reserved0 & LITENPU_GATHER_R0_WEIGHT_TABLE) != 0u) {
            return rt_layer_total_out_rows64(layer) * 4u;
        }
        uint64_t v_rows = (layer->pads_packed > 0u) ? (uint64_t)layer->pads_packed : in_rows;
        return (v_rows > 0u) ? ((v_rows - 1u) * s1_str + (uint64_t)layer->out_c) : 0u;
    }
    if (layer->op_type == (uint8_t)LITENPU_OP_FLATTEN_RESHAPE &&
        layer->in_dtype == (uint8_t)LITENPU_DTYPE_INT32) {
        return in_rows * (uint64_t)layer->in_c * 4u;
    }
    if (layer->op_type == (uint8_t)LITENPU_OP_WHERE_SELECT) {
        uint16_t bmask      = rt_aux_u16(layer);
        uint32_t cond_bcast = (uint32_t)(bmask & 0x3u);
        uint32_t c_h        = (cond_bcast == 1u || cond_bcast == 3u) ? 1u : (uint32_t)layer->out_h;
        uint32_t c_w        = (cond_bcast == 1u || cond_bcast == 3u) ? 1u : (uint32_t)layer->out_w;
        uint32_t c_c        = (cond_bcast == 2u || cond_bcast == 3u) ? 1u : (uint32_t)layer->out_c;
        uint64_t c_rows     = (uint64_t)c_h * (uint64_t)c_w;
        uint64_t c_eb       = ((layer->reserved0 & 4u) != 0u) ? 4u : 1u;
        uint64_t c_prod     = (uint64_t)c_c * c_eb;
        uint64_t c_str      = (s1_str > c_prod) ? s1_str : c_prod;
        return (c_rows > 0u) ? ((c_rows - 1u) * c_str + c_prod) : 0u;
    }
    if (in_rows == 0u) {
        return 0u;
    }
    uint64_t row_w = ((uint64_t)layer->in_c > s1_str) ? (uint64_t)layer->in_c : s1_str;
    return (in_rows - 1u) * s1_str + row_w;
}

static uint64_t rt_layer_in2_span_u64(
    const litenpu_context_t    *ctx,
    const litenpu_layer_desc_t *layer)
{
    if (layer->op_type == (uint8_t)LITENPU_OP_GATHER) {
        return rt_layer_total_out_rows64(layer) * 4u;
    }
    if (layer->op_type == (uint8_t)LITENPU_OP_WHERE_SELECT) {
        uint16_t bmask   = rt_aux_u16(layer);
        uint32_t x_bcast = (uint32_t)((bmask >> 2) & 0x3u);
        uint32_t x_h     = (x_bcast == 1u || x_bcast == 3u) ? 1u : (uint32_t)layer->out_h;
        uint32_t x_w     = (x_bcast == 1u || x_bcast == 3u) ? 1u : (uint32_t)layer->out_w;
        uint32_t x_c     = (x_bcast == 2u || x_bcast == 3u) ? 1u : (uint32_t)layer->out_c;
        uint64_t x_rows  = (uint64_t)x_h * (uint64_t)x_w;
        uint64_t x_str   = (layer->kernel_packed > 0u) ? (uint64_t)layer->kernel_packed : (uint64_t)x_c;
        return (x_rows > 0u) ? ((x_rows - 1u) * x_str + (uint64_t)x_c) : 0u;
    }
    if (layer->op_type == (uint8_t)LITENPU_OP_BATCHED_MATMUL) {
        uint32_t batch = 1u, m_per_b = 0u;
        rt_layer_bmm_dims(layer, &batch, &m_per_b);
        uint64_t s2_str    = (uint64_t)rt_layer_src2_stride(ctx, layer);
        uint64_t b_cols    = (uint64_t)rt_layer_bmm_src2_cols(layer);
        uint64_t kv_rep    = (layer->kernel_packed > 1u) ? (uint64_t)layer->kernel_packed : 1u;
        uint64_t b_batches = ((layer->flags & LITENPU_LAYER_FLAG_BROADCAST_IN2) != 0u) ? 1u : ((uint64_t)batch / kv_rep);
        uint64_t b_rows    = b_batches * (uint64_t)rt_layer_bmm_src2_rows_per_batch(layer);
        return (b_rows > 0u) ? ((b_rows - 1u) * s2_str + b_cols) : 0u;
    }
    uint64_t s2_str   = (uint64_t)rt_layer_src2_stride(ctx, layer);
    uint64_t in2_rows = ((layer->flags & LITENPU_LAYER_FLAG_BROADCAST_IN2) != 0u)
        ? 1u : rt_layer_total_out_rows64(layer);
    return (in2_rows > 0u) ? ((in2_rows - 1u) * s2_str + (uint64_t)layer->out_c) : 0u;
}

static uint64_t rt_layer_where_y_span_u64(const litenpu_layer_desc_t *layer)
{
    uint16_t bmask   = rt_aux_u16(layer);
    uint32_t y_bcast = (uint32_t)((bmask >> 4) & 0x3u);
    uint32_t y_h     = (y_bcast == 1u || y_bcast == 3u) ? 1u : (uint32_t)layer->out_h;
    uint32_t y_w     = (y_bcast == 1u || y_bcast == 3u) ? 1u : (uint32_t)layer->out_w;
    uint32_t y_c     = (y_bcast == 2u || y_bcast == 3u) ? 1u : (uint32_t)layer->out_c;
    uint64_t y_rows  = (uint64_t)y_h * (uint64_t)y_w;
    uint64_t y_str   = (layer->weight_pkg_off > 0u) ? (uint64_t)layer->weight_pkg_off : (uint64_t)y_c;
    return (y_rows > 0u) ? ((y_rows - 1u) * y_str + (uint64_t)y_c) : 0u;
}

static uint64_t rt_layer_out_span_u64(
    const litenpu_context_t    *ctx,
    const litenpu_layer_desc_t *layer)
{
    uint64_t out_rows = rt_layer_total_out_rows64(layer);
    uint64_t dst_str  = (uint64_t)rt_layer_dst_stride(ctx, layer);
    if ((layer->flags & LITENPU_LAYER_FLAG_TILE_BLOCKED_OUT) != 0u) {
        return rt_align_up_u64(out_rows, (uint64_t)ctx->hw_caps.tile_m) *
               rt_align_up_u64((uint64_t)layer->out_c, (uint64_t)ctx->hw_caps.tile_n);
    }
    if (layer->op_type == (uint8_t)LITENPU_OP_FLATTEN_RESHAPE &&
        layer->in_dtype == (uint8_t)LITENPU_DTYPE_INT32) {
        return out_rows * (uint64_t)layer->out_c * 4u;
    }
    if (layer->op_type == (uint8_t)LITENPU_OP_ARGMAX &&
        rt_out_dtype_code(layer) == (uint8_t)LITENPU_DTYPE_INT32) {
        return out_rows * 4u;
    }
    if (out_rows == 0u) {
        return 0u;
    }
    uint64_t row_w = ((uint64_t)layer->n_padded > dst_str &&
                      (layer->flags & LITENPU_LAYER_FLAG_HW_ACCEL) != 0u)
        ? (uint64_t)layer->n_padded : dst_str;
    return (out_rows - 1u) * dst_str + row_w;
}

static inline bool ptr_is_dma_accessible(const litenpu_context_t *ctx, const void *ptr)
{
    if (sizeof(uintptr_t) == 4u &&
        (uintptr_t)ctx->arena >= (uintptr_t)0x40000000UL &&
        (uintptr_t)ptr < (uintptr_t)0x40000000UL) {
        return false;
    }
    return true;
}

static inline int litenpu_hw_lookup_io_flags(bool direct_in_hw, bool direct_out_hw)
{
    return (direct_in_hw ? 1 : 0) | (direct_out_hw ? 2 : 0);
}

/*
 * Check whether layer `l` is a 100% pure-HW layer with static arena I/O (no CPU im2col,
 * no CPU row compaction, and never dynamically redirected to external `input_data`/`output_data`).
 *
 * `first_idx`, `last_idx`, and any layer reading `hdr->input_offset` or writing `hdr->output_offset`
 * are unconditionally excluded when `direct_in_hw` / `direct_out_hw` can apply, and `s_baked_slots`
 * is additionally keyed on `(direct_in_hw, direct_out_hw)` plus full segment range containment.
 */
static bool is_bakeable_static_hw_layer(
    const litenpu_context_t *ctx,
    uint32_t                 l,
    int32_t                  first_idx,
    int32_t                  last_idx,
    bool                     direct_in_hw,
    bool                     direct_out_hw)
{
    const litenpu_layer_desc_t *ly  = &ctx->layers[l];
    const litenpu_pkg_header_t *hdr = ctx->hdr;
    if (is_noop_alias_layer(ly)) {
        if ((first_idx >= 0 && (int32_t)l <= first_idx) ||
            (last_idx  >= 0 && (int32_t)l >= last_idx)) {
            return false;
        }
        return true;
    }
    if ((ly->flags & LITENPU_LAYER_FLAG_HW_ACCEL) == 0u) {
        return false;
    }
    if ((int32_t)l == first_idx || (int32_t)l == last_idx) {
        return false;
    }
    if (direct_in_hw) {
        uint32_t in_span_b = hdr->input_bytes;
        const litenpu_pkg_io_binding_t *pbds = rt_pkg_io_bindings(hdr);
        if (pbds != NULL && (uint8_t)hdr->reserved_u8 > 0u &&
            (pbds[0].direction == (uint8_t)LITENPU_IO_DIR_INPUT ||
             pbds[0].direction == (uint8_t)LITENPU_IO_DIR_STATE_INOUT)) {
            uint32_t sb = 0u;
            if (litenpu_io_binding_storage_bytes(&pbds[0], &sb) == 0 && sb > in_span_b) {
                in_span_b = sb;
            }
        }
        if ((!rt_layer_in_onchip(ly) &&
             arena_intervals_overlap(ly->in_arena_off, rt_layer_in_span_u64(ctx, ly), hdr->input_offset, in_span_b)) ||
            (layer_uses_in2_tensor(ly) && !rt_layer_in2_onchip(ly) &&
             arena_intervals_overlap(ly->in2_arena_off, rt_layer_in2_span_u64(ctx, ly), hdr->input_offset, in_span_b)) ||
            (!rt_layer_out_onchip(ly) &&
             arena_intervals_overlap(ly->out_arena_off, rt_layer_out_span_u64(ctx, ly), hdr->input_offset, in_span_b))) {
            return false;
        }
    }
    if (direct_out_hw &&
        ((!rt_layer_out_onchip(ly) &&
          arena_intervals_overlap(ly->out_arena_off, rt_layer_out_span_u64(ctx, ly), hdr->output_offset, hdr->output_bytes)) ||
         (!rt_layer_in_onchip(ly) &&
          arena_intervals_overlap(ly->in_arena_off, rt_layer_in_span_u64(ctx, ly), hdr->output_offset, hdr->output_bytes)) ||
         (layer_uses_in2_tensor(ly) && !rt_layer_in2_onchip(ly) &&
          arena_intervals_overlap(ly->in2_arena_off, rt_layer_in2_span_u64(ctx, ly), hdr->output_offset, hdr->output_bytes)))) {
        return false;
    }

    uint32_t dma_b    = (ctx->hw_caps.dma_bytes > 0u) ? (uint32_t)ctx->hw_caps.dma_bytes : 16u;
    uint32_t out_rows = rt_layer_total_out_rows(ly);
    bool     str_out  = ((ly->flags & (LITENPU_LAYER_FLAG_STRIDED_OUT |
                                       LITENPU_LAYER_FLAG_PAD64_OUT   |
                                       LITENPU_LAYER_FLAG_TILE_BLOCKED_OUT)) != 0u);

    if (ly->op_type == (uint8_t)LITENPU_OP_GEMM ||
        ly->op_type == (uint8_t)LITENPU_OP_CONV2D) {
        if ((ly->flags & LITENPU_LAYER_FLAG_IM2COL_NEEDED) != 0u) {
            return false;
        }
        uint32_t groups  = (ly->op_type == (uint8_t)LITENPU_OP_CONV2D && rt_aux_u16(ly) > 1u)
            ? (uint32_t)rt_aux_u16(ly) : 1u;
        uint32_t c_out_g = (uint32_t)ly->out_c / groups;
        uint32_t n_pad_g = (uint32_t)ly->n_padded / groups;
        if (groups > 1u && n_pad_g > c_out_g) {
            return false;
        }
        if (!str_out && ly->n_padded > ly->out_c && out_rows > 1u) {
            return false;
        }
        return true;
    }

    if (ly->op_type == (uint8_t)LITENPU_OP_DEPTHWISE_CONV2D ||
        ly->op_type == (uint8_t)LITENPU_OP_MAXPOOL2D ||
        ly->op_type == (uint8_t)LITENPU_OP_AVGPOOL2D ||
        ly->op_type == (uint8_t)LITENPU_OP_GLOBAL_AVGPOOL2D ||
        ly->op_type == (uint8_t)LITENPU_OP_GLOBAL_MAXPOOL2D ||
        ly->op_type == (uint8_t)LITENPU_OP_BATCHED_MATMUL) {
        if (!str_out && ly->n_padded > ly->out_c && out_rows > 1u) {
            return false;
        }
        return true;
    }

    if (ly->op_type == (uint8_t)LITENPU_OP_TRANSPOSE_2D) {
        if (ly->reserved0 == (uint8_t)LITENPU_TRANSPOSE_SUBOP_MAT2D) {
            uint32_t tm      = ctx->hw_caps.tile_m;
            uint32_t dst_str = rt_layer_dst_stride(ctx, ly);
            uint32_t hw_str  = (str_out && dst_str >= rt_align_up_u32(ly->out_c, tm) && (dst_str % dma_b) == 0u)
                ? dst_str
                : rt_align_up_u32(ly->out_c, tm);
            if (!str_out && hw_str > ly->out_c && out_rows > 1u) {
                return false;
            }
        }
        return true;
    }

    if (ly->op_type == (uint8_t)LITENPU_OP_LAYERNORM ||
        ly->op_type == (uint8_t)LITENPU_OP_RMSNORM ||
        ly->op_type == (uint8_t)LITENPU_OP_SOFTMAX ||
        ly->op_type == (uint8_t)LITENPU_OP_GATHER) {
        uint32_t ch_ref  = (ly->op_type == (uint8_t)LITENPU_OP_GATHER) ? (uint32_t)ly->out_c : (uint32_t)ly->in_c;
        uint32_t row_b   = rt_align_up_u32(ch_ref, dma_b);
        uint32_t dst_str = rt_layer_dst_stride(ctx, ly);
        uint32_t hw_str  = (!str_out && ly->n_padded >= row_b && (ly->n_padded % dma_b) == 0u)
            ? (uint32_t)ly->n_padded
            : ((out_rows > 1u) ? dst_str : row_b);
        if (!str_out && hw_str > ly->out_c && out_rows > 1u) {
            return false;
        }
        return true;
    }

    return true;
}

static int emit_static_hw_layer_into_ring(
    litenpu_context_t          *ctx,
    const litenpu_layer_desc_t *layer,
    uint32_t                   *dirty_hw_lo,
    uint32_t                   *dirty_hw_hi,
    uint32_t                   *hw_layers_cnt,
    uint32_t                   *alias_cpu_cnt)
{
    if (layer->op_type == (uint8_t)LITENPU_OP_NOP) {
        return LITENPU_OK;
    }
    if (layer->op_type == (uint8_t)LITENPU_OP_FLATTEN_RESHAPE &&
        (layer->flags & LITENPU_LAYER_FLAG_IN_PLACE_ALIAS) != 0u &&
        rt_layer_in_onchip(layer) == rt_layer_out_onchip(layer) &&
        layer->in_arena_off == layer->out_arena_off) {
        *alias_cpu_cnt += 1u;
        return LITENPU_OK;
    }

    uint32_t      dma_b    = (ctx->hw_caps.dma_bytes > 0u) ? (uint32_t)ctx->hw_caps.dma_bytes : 16u;
    const int8_t *src1_ptr = rt_arena_const_ptr(ctx, layer->in_arena_off, rt_layer_in_onchip(layer));
    int8_t       *out_ptr  = rt_arena_ptr(ctx, layer->out_arena_off, rt_layer_out_onchip(layer));

    if (layer->op_type == (uint8_t)LITENPU_OP_GEMM ||
        layer->op_type == (uint8_t)LITENPU_OP_CONV2D) {
        uint32_t m_logical = (uint32_t)layer->out_h * (uint32_t)layer->out_w;
        if (m_logical == 0u || m_logical > layer->m_padded) {
            m_logical = layer->m_padded;
        }
        uint32_t groups     = (layer->op_type == (uint8_t)LITENPU_OP_CONV2D && rt_aux_u16(layer) > 1u)
            ? (uint32_t)rt_aux_u16(layer) : 1u;
        uint32_t c_in_g     = (uint32_t)layer->in_c / groups;
        uint32_t n_pad_g    = (uint32_t)layer->n_padded / groups;
        uint32_t s1_str     = rt_layer_src1_stride(ctx, layer);
        uint32_t hw_out_str = ((layer->flags & LITENPU_LAYER_FLAG_PAD64_OUT) != 0u)
            ? rt_layer_dst_stride(ctx, layer)
            : (uint32_t)layer->n_padded;

        const uint8_t *lut_ptr = NULL;
        if ((layer->flags & LITENPU_LAYER_FLAG_FUSED_LUT) != 0u) {
            size_t epi_records_bytes = ((layer->flags & LITENPU_LAYER_FLAG_PER_CHANNEL_REQ) != 0u)
                ? ((size_t)layer->n_padded * sizeof(litenpu_channel_epilogue_t))
                : sizeof(litenpu_channel_epilogue_t);
            lut_ptr = ctx->epilogue_blob + layer->epilogue_pkg_off +
                      rt_align_up_size(epi_records_bytes, LITENPU_ALIGN_BYTES);
        }

        uint8_t eng_lut_loaded_mask = 0u;
        size_t  w_grp_bytes = (size_t)(n_pad_g / ctx->hw_caps.tile_n) *
            rt_gemm_ntile_weight_bytes(ctx, layer, layer->k_padded);
        uint32_t g_in_step = ((layer->flags & LITENPU_LAYER_FLAG_SPATIAL_IM2COL) != 0u)
            ? rt_align_up_u32(c_in_g, ctx->hw_caps.tile_k) : c_in_g;

        for (uint32_t g = 0u; g < groups; ++g) {
            const int8_t  *w_grp   = ctx->weights_blob + layer->weight_pkg_off + ((size_t)g * w_grp_bytes);
            const uint8_t *epi_grp = ctx->epilogue_blob + layer->epilogue_pkg_off +
                (((layer->flags & LITENPU_LAYER_FLAG_PER_CHANNEL_REQ) != 0u)
                 ? ((size_t)g * n_pad_g * sizeof(litenpu_channel_epilogue_t)) : 0u);
            int rc = litenpu_hw_run_gemm_group(
                ctx, layer, src1_ptr + ((size_t)g * g_in_step), s1_str,
                w_grp, epi_grp, lut_ptr, out_ptr + ((size_t)g * n_pad_g),
                hw_out_str, n_pad_g, &eng_lut_loaded_mask
            );
            if (rc != LITENPU_OK) {
                return rc;
            }
        }
        uint32_t gemm_dirty = ((layer->flags & LITENPU_LAYER_FLAG_TILE_BLOCKED_OUT) != 0u)
            ? ((uint32_t)layer->m_padded * (uint32_t)layer->n_padded)
            : (m_logical * hw_out_str);
        mark_interval(dirty_hw_lo, dirty_hw_hi, layer->out_arena_off, gemm_dirty, rt_layer_out_onchip(layer));
        *hw_layers_cnt += 1u;
        return LITENPU_OK;
    }

    uint32_t out_rows  = rt_layer_total_out_rows(layer);
    uint32_t dirty_len = 0u;
    uint32_t hw_str    = 0u;
    int      rc        = LITENPU_OK;

    if (layer->op_type == (uint8_t)LITENPU_OP_DEPTHWISE_CONV2D ||
        layer->op_type == (uint8_t)LITENPU_OP_MAXPOOL2D ||
        layer->op_type == (uint8_t)LITENPU_OP_AVGPOOL2D ||
        layer->op_type == (uint8_t)LITENPU_OP_GLOBAL_AVGPOOL2D ||
        layer->op_type == (uint8_t)LITENPU_OP_GLOBAL_MAXPOOL2D) {
        rc = litenpu_hw_run_spatial2d_layer(ctx, layer, src1_ptr, out_ptr);
        uint32_t m_eff      = (out_rows > 0u && out_rows <= layer->m_padded) ? out_rows : (uint32_t)layer->m_padded;
        uint32_t sp_out_str = ((layer->flags & LITENPU_LAYER_FLAG_PAD64_OUT) != 0u)
            ? rt_layer_dst_stride(ctx, layer)
            : (uint32_t)layer->n_padded;
        dirty_len = rt_align_up_u32(m_eff * sp_out_str, dma_b);
    } else if (layer->op_type == (uint8_t)LITENPU_OP_BATCHED_MATMUL) {
        rc = litenpu_hw_run_bmm_layer(ctx, layer, src1_ptr, out_ptr, &dirty_len, &hw_str);
    } else if (layer->op_type == (uint8_t)LITENPU_OP_TRANSPOSE_2D) {
        rc = litenpu_hw_run_transpose_layer(ctx, layer, src1_ptr, out_ptr, &dirty_len, &hw_str);
    } else if (layer->op_type == (uint8_t)LITENPU_OP_LAYERNORM ||
               layer->op_type == (uint8_t)LITENPU_OP_RMSNORM ||
               layer->op_type == (uint8_t)LITENPU_OP_SOFTMAX) {
        rc = litenpu_hw_run_norm_or_softmax_layer(ctx, layer, src1_ptr, out_ptr, &dirty_len, &hw_str);
    } else if (layer->op_type == (uint8_t)LITENPU_OP_GATHER) {
        rc = litenpu_hw_run_pointwise_or_dma_layer(ctx, layer, src1_ptr, out_ptr);
        uint32_t row_b   = rt_align_up_u32(layer->out_c, dma_b);
        uint32_t dst_str = rt_layer_dst_stride(ctx, layer);
        hw_str = ((layer->flags & (LITENPU_LAYER_FLAG_STRIDED_OUT | LITENPU_LAYER_FLAG_PAD64_OUT)) == 0u &&
                  layer->n_padded >= row_b &&
                  (layer->n_padded % dma_b) == 0u)
            ? (uint32_t)layer->n_padded
            : ((out_rows > 1u) ? dst_str : row_b);
        dirty_len = rt_align_up_u32(((out_rows - 1u) * hw_str) + row_b, dma_b);
    } else {
        rc        = litenpu_hw_run_pointwise_or_dma_layer(ctx, layer, src1_ptr, out_ptr);
        dirty_len = rt_align_up_u32(out_rows * rt_layer_dst_stride(ctx, layer), dma_b);
    }
    if (rc != LITENPU_OK) {
        return rc;
    }
    mark_interval(dirty_hw_lo, dirty_hw_hi, layer->out_arena_off, dirty_len, rt_layer_out_onchip(layer));
    *hw_layers_cnt += 1u;
    return LITENPU_OK;
}

static inline bool rt_is_input_dir(uint8_t dir)
{
    return (dir == (uint8_t)LITENPU_IO_DIR_INPUT || dir == (uint8_t)LITENPU_IO_DIR_STATE_INOUT);
}

static inline bool rt_is_output_dir(uint8_t dir)
{
    return (dir == (uint8_t)LITENPU_IO_DIR_OUTPUT || dir == (uint8_t)LITENPU_IO_DIR_STATE_INOUT);
}

static uint32_t rt_count_io_bindings(const litenpu_context_t *ctx, bool is_input)
{
    if (ctx == NULL || ctx->hdr == NULL) {
        return 0u;
    }
    uint8_t io_cnt = (uint8_t)ctx->hdr->reserved_u8;
    if (io_cnt == 0u) {
        return 1u;
    }
    const litenpu_pkg_io_binding_t *bindings = rt_pkg_io_bindings(ctx->hdr);
    if (bindings == NULL) {
        return 0u;
    }
    uint32_t count = 0u;
    for (uint32_t i = 0u; i < (uint32_t)io_cnt; ++i) {
        if (is_input ? rt_is_input_dir(bindings[i].direction) : rt_is_output_dir(bindings[i].direction)) {
            ++count;
        }
    }
    return count;
}

static int rt_get_io_binding(
    const litenpu_context_t  *ctx,
    uint32_t                  idx,
    bool                      is_input,
    litenpu_pkg_io_binding_t *out)
{
    if (ctx == NULL || ctx->hdr == NULL || out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    const litenpu_pkg_header_t *hdr = ctx->hdr;
    uint8_t io_cnt = (uint8_t)hdr->reserved_u8;
    if (io_cnt == 0u) {
        if (idx != 0u) {
            return LITENPU_ERR_BOUNDS;
        }
        litenpu_memset(out, 0, sizeof(*out));
        out->direction    = is_input ? (uint8_t)LITENPU_IO_DIR_INPUT : (uint8_t)LITENPU_IO_DIR_OUTPUT;
        out->dtype        = is_input ? hdr->input_dtype  : hdr->output_dtype;
        out->zp           = is_input ? hdr->input_zp     : hdr->output_zp;
        out->arena_offset = is_input ? hdr->input_offset : hdr->output_offset;
        out->byte_size    = is_input ? hdr->input_bytes  : hdr->output_bytes;
        out->scale        = 1.0f;
        return LITENPU_OK;
    }
    const litenpu_pkg_io_binding_t *bindings = rt_pkg_io_bindings(hdr);
    if (bindings == NULL) {
        return LITENPU_ERR_BAD_ABI;
    }
    uint32_t match = 0u;
    for (uint32_t i = 0u; i < (uint32_t)io_cnt; ++i) {
        bool hit = is_input ? rt_is_input_dir(bindings[i].direction) : rt_is_output_dir(bindings[i].direction);
        if (!hit) {
            continue;
        }
        if (match == idx) {
            *out = bindings[i];
            return LITENPU_OK;
        }
        ++match;
    }
    return LITENPU_ERR_BOUNDS;
}

uint32_t litenpu_get_num_inputs(const litenpu_context_t *ctx)
{
    return rt_count_io_bindings(ctx, true);
}

uint32_t litenpu_get_num_outputs(const litenpu_context_t *ctx)
{
    return rt_count_io_bindings(ctx, false);
}

int litenpu_get_input_binding(
    const litenpu_context_t  *ctx,
    uint32_t                  idx,
    litenpu_pkg_io_binding_t *out)
{
    return rt_get_io_binding(ctx, idx, true, out);
}

int litenpu_get_output_binding(
    const litenpu_context_t  *ctx,
    uint32_t                  idx,
    litenpu_pkg_io_binding_t *out)
{
    return rt_get_io_binding(ctx, idx, false, out);
}

static int rt_run_internal(
    litenpu_context_t *ctx,
    const void        *input_data,
    void              *output_data,
    bool               is_multi_io,
    uint32_t           num_inputs,
    const void *const *input_ptrs,
    uint32_t           num_outputs,
    void *const       *output_ptrs)
{
    const litenpu_pkg_header_t     *hdr         = ctx->hdr;
    const litenpu_pkg_io_binding_t *io_bindings = is_multi_io ? rt_pkg_io_bindings(hdr) : NULL;
    const litenpu_pkg_io_binding_t *all_bindings = rt_pkg_io_bindings(hdr);
    const litenpu_pkg_io_binding_t *prim_in_b   = NULL;
    uint32_t prim_in_logical_bytes = hdr->input_bytes;
    uint32_t prim_in_storage_bytes = hdr->input_bytes;
    uint8_t  prim_prepack_kind     = (uint8_t)LITENPU_IO_PREPACK_NONE;
    uint8_t  prim_prepack_pad      = 0u;
    uint32_t prim_rows = 0u, prim_ch = 0u, prim_rs = 0u;
    if (is_multi_io && io_bindings == NULL) {
        return LITENPU_ERR_BAD_ABI;
    }
    if (all_bindings != NULL) {
        uint32_t io_cnt_all = (uint32_t)(uint8_t)hdr->reserved_u8;
        for (uint32_t bi = 0u; bi < io_cnt_all; ++bi) {
            if (rt_is_input_dir(all_bindings[bi].direction)) {
                prim_in_b = &all_bindings[bi];
                break;
            }
        }
    }
    if (prim_in_b != NULL) {
        uint32_t st = 0u;
        prim_in_logical_bytes = prim_in_b->byte_size;
        if (litenpu_io_binding_storage_bytes(prim_in_b, &st) != 0) {
            return LITENPU_ERR_BAD_ABI;
        }
        prim_in_storage_bytes = st;
        prim_prepack_kind     = litenpu_io_binding_prepack_kind(prim_in_b);
        prim_prepack_pad      = litenpu_io_binding_prepack_pad(prim_in_b);
        if (prim_prepack_kind != (uint8_t)LITENPU_IO_PREPACK_NONE) {
            if (litenpu_io_binding_logical_rows(prim_in_b, &prim_rows) != 0) {
                return LITENPU_ERR_BAD_ABI;
            }
            prim_ch = litenpu_io_binding_logical_channels(prim_in_b);
            prim_rs = prim_in_b->row_stride_bytes;
        }
    }

    litenpu_memset(&ctx->last_stats, 0, sizeof(ctx->last_stats));
    litenpu_hw_reset_batch();

    uint32_t prof_cnt = 0u;
    if (ctx->layer_prof != NULL && ctx->layer_prof_cap > 0u) {
        prof_cnt = (hdr->num_layers < ctx->layer_prof_cap) ? hdr->num_layers : ctx->layer_prof_cap;
        litenpu_memset(ctx->layer_prof, 0, (size_t)prof_cnt * sizeof(litenpu_layer_prof_t));
    }

    uint32_t  t_run0      = litenpu_hal_read_cycles32();
    uintptr_t dma_align   = (ctx->hw_caps.dma_bytes > 0u) ? (uintptr_t)ctx->hw_caps.dma_bytes : 16u;
    uint32_t  dirty_hw_lo = 0u;
    uint32_t  dirty_hw_hi = 0u;

    int32_t first_idx = -1;
    int32_t last_idx  = -1;
    for (uint32_t l = 0u; l < hdr->num_layers; ++l) {
        if (!is_noop_alias_layer(&ctx->layers[l])) {
            if (first_idx < 0) {
                first_idx = (int32_t)l;
            }
            last_idx = (int32_t)l;
        }
    }

    bool direct_in_cpu = false;
    bool direct_in_hw  = false;
    if (input_data != NULL && prim_in_logical_bytes > 0u && first_idx >= 0 &&
        !ranges_overlap(input_data, (size_t)prim_in_logical_bytes, ctx->arena, (size_t)hdr->arena_bytes)) {
        const litenpu_layer_desc_t *l0 = &ctx->layers[first_idx];
        uint64_t l0_in_bytes = ((l0->op_type == (uint8_t)LITENPU_OP_GATHER &&
                                 (l0->reserved0 & LITENPU_GATHER_R0_WEIGHT_TABLE) != 0u))
            ? (rt_layer_total_out_rows64(l0) * 4u)
            : ((l0->op_type == (uint8_t)LITENPU_OP_FLATTEN_RESHAPE &&
                l0->in_dtype == (uint8_t)LITENPU_DTYPE_INT32)
               ? (rt_layer_total_in_rows64(l0) * (uint64_t)l0->in_c * 4u)
               : (rt_layer_total_in_rows64(l0) * (uint64_t)l0->in_c));
        bool sole_consumer = (l0->op_type != (uint8_t)LITENPU_OP_WHERE_SELECT) &&
                             (!rt_layer_in_onchip(l0) && l0->in_arena_off == hdr->input_offset) &&
                             (rt_layer_out_onchip(l0) ||
                              !arena_intervals_overlap(
                                  l0->out_arena_off, rt_layer_out_span_u64(ctx, l0),
                                  hdr->input_offset, prim_in_storage_bytes)) &&
                             !arena_intervals_overlap(
                                 hdr->output_offset, hdr->output_bytes,
                                 hdr->input_offset, prim_in_storage_bytes) &&
                             ((l0->flags & (LITENPU_LAYER_FLAG_STRIDED_IN |
                                            LITENPU_LAYER_FLAG_PAD64_IN   |
                                            LITENPU_LAYER_FLAG_TILE_BLOCKED_IN)) == 0u) &&
                             (l0_in_bytes <= (uint64_t)prim_in_storage_bytes);
        if (sole_consumer && layer_uses_in2_tensor(l0) && !rt_layer_in2_onchip(l0) &&
            arena_intervals_overlap(
                l0->in2_arena_off, rt_layer_in2_span_u64(ctx, l0),
                hdr->input_offset, prim_in_storage_bytes)) {
            sole_consumer = false;
        }
        if (sole_consumer) {
            for (uint32_t li = (uint32_t)first_idx + 1u; li < hdr->num_layers; ++li) {
                const litenpu_layer_desc_t *lk = &ctx->layers[li];
                if (is_noop_alias_layer(lk)) {
                    continue;
                }
                if ((!rt_layer_in_onchip(lk) &&
                     arena_intervals_overlap(
                         lk->in_arena_off, rt_layer_in_span_u64(ctx, lk),
                         hdr->input_offset, prim_in_storage_bytes)) ||
                    (layer_uses_in2_tensor(lk) && !rt_layer_in2_onchip(lk) &&
                     arena_intervals_overlap(
                         lk->in2_arena_off, rt_layer_in2_span_u64(ctx, lk),
                         hdr->input_offset, prim_in_storage_bytes)) ||
                    (lk->op_type == (uint8_t)LITENPU_OP_WHERE_SELECT && (lk->reserved0 & 2u) == 0u &&
                     arena_intervals_overlap(
                         lk->pads_packed, rt_layer_where_y_span_u64(lk),
                         hdr->input_offset, prim_in_storage_bytes))) {
                    sole_consumer = false;
                    break;
                }
            }
        }

        if (sole_consumer) {
            if ((l0->flags & LITENPU_LAYER_FLAG_HW_ACCEL) == 0u ||
                ((l0->op_type == (uint8_t)LITENPU_OP_GEMM || l0->op_type == (uint8_t)LITENPU_OP_CONV2D) &&
                 (l0->flags & LITENPU_LAYER_FLAG_IM2COL_NEEDED) != 0u)) {
                if (prim_prepack_kind == (uint8_t)LITENPU_IO_PREPACK_NONE) {
                    direct_in_cpu = true;
                }
            } else if ((l0->op_type == (uint8_t)LITENPU_OP_GEMM || l0->op_type == (uint8_t)LITENPU_OP_CONV2D) &&
                       (l0->flags & LITENPU_LAYER_FLAG_SPATIAL_IM2COL) == 0u &&
                       rt_aux_u16(l0) <= 1u) {
                uint32_t m_log0 = (uint32_t)l0->out_h * (uint32_t)l0->out_w;
                if (m_log0 == 0u || m_log0 > l0->m_padded) {
                    m_log0 = l0->m_padded;
                }
                if (prim_prepack_kind == (uint8_t)LITENPU_IO_PREPACK_NONE &&
                    (((uintptr_t)input_data & (dma_align - 1u)) == 0u) &&
                    ptr_is_dma_accessible(ctx, input_data) &&
                    l0->k_padded == l0->in_c &&
                    ((uint64_t)m_log0 * (uint64_t)l0->k_padded) <= (uint64_t)prim_in_storage_bytes) {
                    direct_in_hw = true;
                }
            }
        }
    }

    bool direct_out_cpu = false;
    bool direct_out_hw  = false;
    if (output_data != NULL && hdr->output_bytes > 0u && last_idx >= 0 &&
        !ranges_overlap(output_data, (size_t)hdr->output_bytes, ctx->arena, (size_t)hdr->arena_bytes)) {
        const litenpu_layer_desc_t *ll = &ctx->layers[last_idx];
        bool valid_last_out = (!rt_layer_out_onchip(ll) && ll->out_arena_off == hdr->output_offset) &&
                              (ll->op_type != (uint8_t)LITENPU_OP_CONCAT) &&
                              ((ll->flags & (LITENPU_LAYER_FLAG_STRIDED_OUT |
                                             LITENPU_LAYER_FLAG_PAD64_OUT   |
                                             LITENPU_LAYER_FLAG_TILE_BLOCKED_OUT)) == 0u) &&
                              (rt_layer_in_onchip(ll) ||
                               !arena_intervals_overlap(
                                   ll->in_arena_off, rt_layer_in_span_u64(ctx, ll),
                                   hdr->output_offset, hdr->output_bytes)) &&
                              (!layer_uses_in2_tensor(ll) || rt_layer_in2_onchip(ll) ||
                               !arena_intervals_overlap(
                                   ll->in2_arena_off, rt_layer_in2_span_u64(ctx, ll),
                                   hdr->output_offset, hdr->output_bytes)) &&
                              (!(ll->op_type == (uint8_t)LITENPU_OP_WHERE_SELECT && (ll->reserved0 & 2u) == 0u) ||
                               !arena_intervals_overlap(
                                   ll->pads_packed, rt_layer_where_y_span_u64(ll),
                                   hdr->output_offset, hdr->output_bytes));
        if (valid_last_out) {
            for (uint32_t li = 0u; li < (uint32_t)last_idx; ++li) {
                const litenpu_layer_desc_t *lk = &ctx->layers[li];
                if (!is_noop_alias_layer(lk) && !rt_layer_out_onchip(lk) &&
                    arena_intervals_overlap(
                        lk->out_arena_off, rt_layer_out_span_u64(ctx, lk),
                        hdr->output_offset, hdr->output_bytes)) {
                    valid_last_out = false;
                    break;
                }
            }
        }
        if (valid_last_out && (direct_in_cpu || direct_in_hw) &&
            ranges_overlap(input_data, (size_t)prim_in_logical_bytes, output_data, (size_t)hdr->output_bytes)) {
            valid_last_out = false;
        }
        if (valid_last_out) {
            uint64_t ll_out_bytes;
            if (ll->op_type == (uint8_t)LITENPU_OP_ARGMAX &&
                rt_out_dtype_code(ll) == (uint8_t)LITENPU_DTYPE_INT32) {
                ll_out_bytes = rt_layer_total_out_rows64(ll) * 4u;
            } else if (ll->op_type == (uint8_t)LITENPU_OP_FLATTEN_RESHAPE &&
                       ll->in_dtype == (uint8_t)LITENPU_DTYPE_INT32) {
                ll_out_bytes = rt_layer_total_out_rows64(ll) * (uint64_t)ll->out_c * 4u;
            } else {
                ll_out_bytes = rt_layer_total_out_rows64(ll) * (uint64_t)ll->out_c;
            }
            if ((ll->flags & LITENPU_LAYER_FLAG_HW_ACCEL) == 0u) {
                if (ll_out_bytes == (uint64_t)hdr->output_bytes) {
                    direct_out_cpu = true;
                }
            } else if ((ll->op_type == (uint8_t)LITENPU_OP_GEMM || ll->op_type == (uint8_t)LITENPU_OP_CONV2D) &&
                       rt_aux_u16(ll) <= 1u) {
                uint32_t m_log_last = (uint32_t)ll->out_h * (uint32_t)ll->out_w;
                if (m_log_last == 0u || m_log_last > ll->m_padded) {
                    m_log_last = ll->m_padded;
                }
                uintptr_t out_align = (dma_align < 32u) ? 32u : dma_align;
                if ((((uintptr_t)output_data & (out_align - 1u)) == 0u) &&
                    ptr_is_dma_accessible(ctx, output_data) &&
                    ll->n_padded == ll->out_c &&
                    ((uint64_t)m_log_last * (uint64_t)ll->n_padded) == (uint64_t)hdr->output_bytes) {
                    direct_out_hw = true;
                }
            }
        }
    }

    if (is_multi_io) {
        uint32_t io_cnt = (uint32_t)(uint8_t)hdr->reserved_u8;
        uint32_t in_idx = 0u;
        for (uint32_t i = 0u; i < io_cnt; ++i) {
            const litenpu_pkg_io_binding_t *b = &io_bindings[i];
            uint32_t storage_bytes = b->byte_size;
            uint8_t  pkind;
            if (!rt_is_input_dir(b->direction)) {
                continue;
            }
            pkind = litenpu_io_binding_prepack_kind(b);
            if (litenpu_io_binding_storage_bytes(b, &storage_bytes) != 0) {
                return LITENPU_ERR_BAD_ABI;
            }
            if (b->byte_size > 0u || storage_bytes > 0u) {
                if (input_ptrs != NULL && in_idx < num_inputs && input_ptrs[in_idx] != NULL) {
                    if (pkind != (uint8_t)LITENPU_IO_PREPACK_NONE &&
                        pkind != (uint8_t)LITENPU_IO_PREPACK_CH_PAD_NHWC) {
                        return LITENPU_ERR_BAD_ABI;
                    }
                    if (pkind == (uint8_t)LITENPU_IO_PREPACK_CH_PAD_NHWC ||
                        (uintptr_t)input_ptrs[in_idx] != (uintptr_t)(ctx->arena + b->arena_offset)) {
                        uint32_t t_io = litenpu_hal_read_cycles32();
                        if (pkind == (uint8_t)LITENPU_IO_PREPACK_CH_PAD_NHWC) {
                            uint32_t rows = 0u, ch = 0u;
                            uint8_t  pad_v = litenpu_io_binding_prepack_pad(b);
                            if (litenpu_io_binding_logical_rows(b, &rows) != 0) {
                                return LITENPU_ERR_BAD_ABI;
                            }
                            ch = litenpu_io_binding_logical_channels(b);
                            rt_prepack_rows_u8(
                                (const uint8_t *)input_ptrs[in_idx],
                                ctx->arena + b->arena_offset,
                                rows, ch, b->row_stride_bytes, pad_v);
                        } else {
                            litenpu_memmove(ctx->arena + b->arena_offset, input_ptrs[in_idx], (size_t)b->byte_size);
                        }
                        ctx->last_stats.io_copy_cycles += (litenpu_hal_read_cycles32() - t_io);
                    }
                }
                mark_interval(
                    &ctx->arena_dirty_cpu_lo,
                    &ctx->arena_dirty_cpu_hi,
                    b->arena_offset,
                    storage_bytes,
                    false
                );
            }
            ++in_idx;
        }
    } else if (input_data != NULL && prim_in_logical_bytes > 0u && !direct_in_cpu && !direct_in_hw) {
        if (prim_prepack_kind == (uint8_t)LITENPU_IO_PREPACK_CH_PAD_NHWC) {
            uint32_t t_io = litenpu_hal_read_cycles32();
            rt_prepack_rows_u8(
                (const uint8_t *)input_data,
                ctx->arena + hdr->input_offset,
                prim_rows, prim_ch, prim_rs, prim_prepack_pad);
            ctx->last_stats.io_copy_cycles += (litenpu_hal_read_cycles32() - t_io);
        } else if ((uintptr_t)input_data != (uintptr_t)(ctx->arena + hdr->input_offset)) {
            uint32_t t_io = litenpu_hal_read_cycles32();
            litenpu_memmove(ctx->arena + hdr->input_offset, input_data, (size_t)prim_in_logical_bytes);
            ctx->last_stats.io_copy_cycles += (litenpu_hal_read_cycles32() - t_io);
        }
        mark_interval(&ctx->arena_dirty_cpu_lo, &ctx->arena_dirty_cpu_hi, hdr->input_offset, prim_in_storage_bytes, false);
    } else if (input_data == NULL && prim_in_logical_bytes > 0u) {
        mark_interval(&ctx->arena_dirty_cpu_lo, &ctx->arena_dirty_cpu_hi, hdr->input_offset, prim_in_storage_bytes, false);
    }

    /* Prepare Prebaked Multi-Layer CommandRing Segment Cache when `PROFILE` is disabled */
    int                     bake_slot     = -1;
    int                     bake_is_hit   = 0;
    litenpu_hw_tile_desc_t *bake_pool     = NULL;
    uint32_t                bake_pool_cap = 0u;
    litenpu_baked_seg_t    *bake_segs     = NULL;
    uint32_t               *bake_num_segs = NULL;
    uint32_t                bake_cur_seg  = 0u;
    uint32_t                bake_used     = 0u;

    if (prof_cnt == 0u && litenpu_hw_cmd_ring_active(ctx)) {
        uint8_t io_mode_flags = (uint8_t)litenpu_hw_lookup_io_flags(direct_in_hw, direct_out_hw);
        bake_slot = litenpu_hw_lookup_or_alloc_bake_slot(
            ctx, io_mode_flags, &bake_is_hit, &bake_pool, &bake_pool_cap, &bake_segs, &bake_num_segs
        );
        if (bake_slot >= 0 && bake_is_hit == 0) {
            uint32_t scan_l = 0u;
            bool     ok_all = true;
            while (scan_l < hdr->num_layers) {
                if (!is_bakeable_static_hw_layer(ctx, scan_l, first_idx, last_idx, direct_in_hw, direct_out_hw)) {
                    ++scan_l;
                    continue;
                }
                uint32_t seg_start = scan_l;
                uint32_t real_hw   = 0u;
                uint32_t alias_c   = 0u;
                while (scan_l < hdr->num_layers &&
                       is_bakeable_static_hw_layer(ctx, scan_l, first_idx, last_idx, direct_in_hw, direct_out_hw)) {
                    if (!is_noop_alias_layer(&ctx->layers[scan_l])) {
                        real_hw += 1u;
                    }
                    ++scan_l;
                }
                uint32_t seg_end = scan_l - 1u;
                if (real_hw == 0u || *bake_num_segs >= LITENPU_BAKED_MAX_SEGMENTS) {
                    continue;
                }

                /* Descriptor base in `bake_pool` MUST be 64B-aligned (`sizeof(litenpu_hw_tile_desc_t) == 64`!) */
                uint32_t seg_off  = bake_used;
                uint32_t rem_cap  = (bake_pool_cap > seg_off) ? (bake_pool_cap - seg_off) : 0u;
                if (rem_cap == 0u) {
                    break;
                }

                uint32_t seg_dlo = 0u, seg_dhi = 0u, seg_hw_l = 0u;
                litenpu_hw_begin_bake_capture(&bake_pool[seg_off], rem_cap);
                for (uint32_t sl = seg_start; sl <= seg_end; ++sl) {
                    int brc = emit_static_hw_layer_into_ring(
                        ctx, &ctx->layers[sl], &seg_dlo, &seg_dhi, &seg_hw_l, &alias_c
                    );
                    if (brc != LITENPU_OK) {
                        ok_all = false;
                        break;
                    }
                }
                bool     ovf     = false;
                uint32_t seg_cnt = litenpu_hw_end_bake_capture(&ovf);
                litenpu_hw_reset_batch();
                if (!ok_all) {
                    if (ovf && *bake_num_segs > 0u) {
                        ok_all = true;
                    }
                    break;
                }
                if (!ovf && seg_cnt > 0u) {
                    litenpu_baked_seg_t *sg = &bake_segs[*bake_num_segs];
                    sg->start_layer = (uint16_t)seg_start;
                    sg->end_layer   = (uint16_t)seg_end;
                    sg->desc_off    = seg_off;
                    sg->desc_cnt    = seg_cnt;
                    sg->hw_dirty_lo = seg_dlo;
                    sg->hw_dirty_hi = seg_dhi;
                    sg->hw_layers   = (seg_hw_l & 0xFFFFu) | ((alias_c & 0xFFFFu) << 16);
                    *bake_num_segs += 1u;
                    bake_used      += seg_cnt;
                }
            }
            if (ok_all) {
                litenpu_hw_commit_bake_slot(bake_slot, bake_used);
                bake_is_hit = 1;
            } else {
                bake_slot = -1;
            }
        }
    }

    for (uint32_t l = 0; l < hdr->num_layers; ++l) {
        if (bake_slot >= 0 && bake_is_hit != 0 && bake_num_segs != NULL) {
            while (bake_cur_seg < *bake_num_segs && bake_segs[bake_cur_seg].start_layer < l) {
                bake_cur_seg++;
            }
            if (bake_cur_seg < *bake_num_segs && bake_segs[bake_cur_seg].start_layer == l) {
                const litenpu_baked_seg_t *sg = &bake_segs[bake_cur_seg];
                bool spans_first = (first_idx >= 0) &&
                                   (sg->start_layer <= (uint32_t)first_idx && (uint32_t)first_idx <= sg->end_layer);
                bool spans_last  = (last_idx >= 0) &&
                                   (sg->start_layer <= (uint32_t)last_idx  && (uint32_t)last_idx  <= sg->end_layer);
                if ((!direct_in_hw || !spans_first) && (!direct_out_hw || !spans_last)) {
                    if (ctx->arena_dirty_cpu_lo < ctx->arena_dirty_cpu_hi) {
                        int frc = flush_pending_hw_batch_timed(ctx);
                        if (frc != LITENPU_OK) {
                            return frc;
                        }
                        sync_arena_cpu_to_device(ctx, NULL);
                    }
                    int frc = flush_pending_hw_batch_timed(ctx);
                    if (frc != LITENPU_OK) {
                        return frc;
                    }

                    uint32_t completed = 0u, err_idx = 0u, cyc = 0u, stalls = 0u;
                    uint32_t t_hw = litenpu_hal_read_cycles32();
                    int rc = litenpu_hal_submit_desc_batch_ex(
                        0u, &bake_pool[sg->desc_off], sg->desc_cnt, 0,
                        &completed, &err_idx, &cyc, &stalls
                    );
                    ctx->last_stats.hw_wall_cycles  += (litenpu_hal_read_cycles32() - t_hw);
                    ctx->last_stats.hw_cycles       += cyc;
                    ctx->last_stats.hw_stall_cycles += stalls;
                    ctx->last_stats.tile_dispatches += completed;
                    if (rc != LITENPU_OK) {
                        return rc;
                    }
                    ctx->last_stats.hw_layers  += (sg->hw_layers & 0xFFFFu);
                    ctx->last_stats.cpu_layers += ((sg->hw_layers >> 16) & 0xFFFFu);
                    if (sg->hw_dirty_lo < sg->hw_dirty_hi) {
                        mark_interval(&dirty_hw_lo, &dirty_hw_hi, sg->hw_dirty_lo, sg->hw_dirty_hi - sg->hw_dirty_lo, false);
                    }
                    l = (uint32_t)sg->end_layer;
                    bake_cur_seg++;
                    continue;
                }
            }
        }
        const litenpu_layer_desc_t *layer = &ctx->layers[l];
        litenpu_layer_prof_t       *lprof = (l < prof_cnt) ? &ctx->layer_prof[l] : NULL;
        if (layer->op_type == (uint8_t)LITENPU_OP_NOP) {
            continue;
        }

        bool     is_first = ((int32_t)l == first_idx);
        bool     is_last  = ((int32_t)l == last_idx);
        uint32_t t_layer0 = litenpu_hal_read_cycles32();

        if ((layer->flags & LITENPU_LAYER_FLAG_HW_ACCEL) != 0u) {
            if (layer->op_type == (uint8_t)LITENPU_OP_GEMM ||
                layer->op_type == (uint8_t)LITENPU_OP_CONV2D) {
                uint32_t m_logical = (uint32_t)layer->out_h * (uint32_t)layer->out_w;
                if (m_logical == 0u || m_logical > layer->m_padded) {
                    m_logical = layer->m_padded;
                }

                uint32_t groups = (layer->op_type == (uint8_t)LITENPU_OP_CONV2D && rt_aux_u16(layer) > 1u)
                    ? (uint32_t)rt_aux_u16(layer)
                    : 1u;
                if (layer->out_c == 0u || (layer->out_c % groups) != 0u ||
                    layer->in_c  == 0u || (layer->in_c  % groups) != 0u ||
                    (layer->n_padded % groups) != 0u) {
                    return LITENPU_ERR_BOUNDS;
                }

                uint32_t c_in_g       = (uint32_t)layer->in_c  / groups;
                uint32_t c_out_g      = (uint32_t)layer->out_c / groups;
                uint32_t n_pad_g      = (uint32_t)layer->n_padded / groups;
                uint32_t s1_str       = rt_layer_src1_stride(ctx, layer);
                uint32_t hw_out_str   = ((layer->flags & LITENPU_LAYER_FLAG_PAD64_OUT) != 0u)
                    ? rt_layer_dst_stride(ctx, layer)
                    : (uint32_t)layer->n_padded;
                bool     im2col_need  = ((layer->flags & LITENPU_LAYER_FLAG_IM2COL_NEEDED) != 0u);
                bool     out_in_arena = !(is_last && direct_out_hw);

                const int8_t *raw_src = (is_first && (direct_in_cpu || direct_in_hw))
                    ? (const int8_t *)input_data
                    : rt_arena_const_ptr(ctx, layer->in_arena_off, rt_layer_in_onchip(layer));

                if (is_first && direct_in_hw && !im2col_need) {
                    timed_sync_for_device(ctx, input_data, prim_in_logical_bytes, lprof);
                }
                if (!out_in_arena) {
                    timed_sync_for_device(ctx, output_data, hdr->output_bytes, lprof);
                }

                int8_t *out_ptr = !out_in_arena
                    ? (int8_t *)output_data
                    : rt_arena_ptr(ctx, layer->out_arena_off, rt_layer_out_onchip(layer));

                const uint8_t *lut_ptr = NULL;
                if ((layer->flags & LITENPU_LAYER_FLAG_FUSED_LUT) != 0u) {
                    size_t epi_records_bytes = ((layer->flags & LITENPU_LAYER_FLAG_PER_CHANNEL_REQ) != 0u)
                        ? ((size_t)layer->n_padded * sizeof(litenpu_channel_epilogue_t))
                        : sizeof(litenpu_channel_epilogue_t);
                    lut_ptr = ctx->epilogue_blob + layer->epilogue_pkg_off +
                              rt_align_up_size(epi_records_bytes, LITENPU_ALIGN_BYTES);
                }

                uint64_t hw_cyc_b4           = ctx->last_stats.hw_cycles;
                uint64_t hw_stall_b4         = ctx->last_stats.hw_stall_cycles;
                uint32_t tiles_b4            = ctx->last_stats.tile_dispatches;
                uint8_t  eng_lut_loaded_mask = 0u;
                uint8_t  k_pad_byte          = (((layer->flags & (LITENPU_LAYER_FLAG_ASYM_WEIGHT_ZP |
                                                                  LITENPU_LAYER_FLAG_GROUP_QUANT)) != 0u) ||
                                                (layer->in_dtype == (uint8_t)LITENPU_DTYPE_UINT8))
                                               ? (uint8_t)layer->in_zp
                                               : 0u;

                for (uint32_t g = 0u; g < groups; ++g) {
                    const int8_t *act_group_ptr;
                    uint32_t      act_row_stride;

                    if (im2col_need) {
                        int frc = flush_pending_hw_batch_timed(ctx);
                        if (frc != LITENPU_OK) {
                            return frc;
                        }
                        if (!(is_first && direct_in_cpu) && g == 0u) {
                            sync_arena_hw_to_cpu(ctx, &dirty_hw_lo, &dirty_hw_hi, lprof);
                        }
                        int8_t  *im_dst = (int8_t *)(ctx->arena + layer->in2_arena_off);
                        uint32_t t_im   = litenpu_hal_read_cycles32();
                        int rc = (layer->op_type == (uint8_t)LITENPU_OP_CONV2D)
                            ? litenpu_im2col_nhwc_ex(layer, raw_src, s1_str, g, groups, im_dst)
                            : litenpu_pad_2d_ex(
                                m_logical, layer->in_c, s1_str,
                                layer->m_padded, layer->k_padded, k_pad_byte, raw_src, im_dst
                            );
                        uint32_t dt_im = litenpu_hal_read_cycles32() - t_im;
                        ctx->last_stats.im2col_cycles += dt_im;
                        if (lprof != NULL) {
                            lprof->im2col_cycles += dt_im;
                        }
                        if (rc != LITENPU_OK) {
                            return rc;
                        }
                        mark_interval(
                            &ctx->arena_dirty_cpu_lo,
                            &ctx->arena_dirty_cpu_hi,
                            layer->in2_arena_off,
                            (uint32_t)layer->m_padded * (uint32_t)layer->k_padded,
                            false
                        );
                        act_group_ptr  = im_dst;
                        act_row_stride = layer->k_padded;
                    } else {
                        uint32_t g_in_step = ((layer->flags & LITENPU_LAYER_FLAG_SPATIAL_IM2COL) != 0u)
                            ? rt_align_up_u32(c_in_g, ctx->hw_caps.tile_k)
                            : c_in_g;
                        act_group_ptr  = raw_src + ((size_t)g * g_in_step);
                        act_row_stride = s1_str;
                    }

                    bool act_in_arena = !(is_first && direct_in_hw) || im2col_need;
                    if ((act_in_arena || out_in_arena) &&
                        ctx->arena_dirty_cpu_lo < ctx->arena_dirty_cpu_hi) {
                        int frc = flush_pending_hw_batch_timed(ctx);
                        if (frc != LITENPU_OK) {
                            return frc;
                        }
                        sync_arena_cpu_to_device(ctx, lprof);
                    }

                    size_t w_grp_bytes = (size_t)(n_pad_g / ctx->hw_caps.tile_n) *
                        rt_gemm_ntile_weight_bytes(ctx, layer, layer->k_padded);
                    const int8_t  *w_group_ptr   = ctx->weights_blob + layer->weight_pkg_off + ((size_t)g * w_grp_bytes);
                    const uint8_t *epi_group_ptr = ctx->epilogue_blob + layer->epilogue_pkg_off +
                        (((layer->flags & LITENPU_LAYER_FLAG_PER_CHANNEL_REQ) != 0u)
                         ? ((size_t)g * n_pad_g * sizeof(litenpu_channel_epilogue_t))
                         : 0u);
                    int8_t *out_group_ptr = out_ptr + ((size_t)g * n_pad_g);

                    uint32_t t_hw = litenpu_hal_read_cycles32();
                    int rc = litenpu_hw_run_gemm_group(
                        ctx, layer, act_group_ptr, act_row_stride,
                        w_group_ptr, epi_group_ptr, lut_ptr,
                        out_group_ptr, hw_out_str, n_pad_g, &eng_lut_loaded_mask
                    );
                    ctx->last_stats.hw_wall_cycles += (litenpu_hal_read_cycles32() - t_hw);
                    if (rc != LITENPU_OK) {
                        litenpu_hw_reset_batch();
                        return rc;
                    }
                }

                if (lprof != NULL || !out_in_arena) {
                    int frc = flush_pending_hw_batch_timed(ctx);
                    if (frc != LITENPU_OK) {
                        return frc;
                    }
                }
                if (lprof != NULL) {
                    lprof->hw_cycles       = (uint32_t)(ctx->last_stats.hw_cycles - hw_cyc_b4);
                    lprof->hw_stall_cycles = (uint32_t)(ctx->last_stats.hw_stall_cycles - hw_stall_b4);
                    lprof->tile_dispatches = ctx->last_stats.tile_dispatches - tiles_b4;
                }
                ctx->last_stats.hw_layers += 1u;

                if (!out_in_arena) {
                    timed_sync_for_cpu(ctx, output_data, hdr->output_bytes, lprof);
                } else {
                    uint32_t gemm_dirty = ((layer->flags & LITENPU_LAYER_FLAG_TILE_BLOCKED_OUT) != 0u)
                        ? ((uint32_t)layer->m_padded * (uint32_t)layer->n_padded)
                        : (m_logical * hw_out_str);
                    mark_interval(&dirty_hw_lo, &dirty_hw_hi, layer->out_arena_off, gemm_dirty, rt_layer_out_onchip(layer));
                }

                uint32_t m_rows  = (uint32_t)layer->out_h * (uint32_t)layer->out_w;
                uint32_t dst_str = rt_layer_dst_stride(ctx, layer);
                if (groups > 1u && n_pad_g > c_out_g) {
                    int frc = flush_pending_hw_batch_timed(ctx);
                    if (frc != LITENPU_OK) {
                        return frc;
                    }
                    sync_arena_hw_to_cpu(ctx, &dirty_hw_lo, &dirty_hw_hi, lprof);
                    uint32_t t_cp = litenpu_hal_read_cycles32();
                    int8_t  *obuf = rt_arena_ptr(ctx, layer->out_arena_off, rt_layer_out_onchip(layer));
                    for (uint32_t m = 0u; m < m_rows; ++m) {
                        for (uint32_t g = 0u; g < groups; ++g) {
                            int8_t       *d_p = obuf + ((size_t)m * dst_str) + ((size_t)g * c_out_g);
                            const int8_t *s_p = obuf + ((size_t)m * layer->n_padded) + ((size_t)g * n_pad_g);
                            if (d_p != s_p) {
                                litenpu_memmove(d_p, s_p, (size_t)c_out_g);
                            }
                        }
                    }
                    uint32_t dt_cp = litenpu_hal_read_cycles32() - t_cp;
                    ctx->last_stats.compact_cycles += dt_cp;
                    if (lprof != NULL) {
                        lprof->compact_cycles += dt_cp;
                    }
                    mark_interval(&ctx->arena_dirty_cpu_lo, &ctx->arena_dirty_cpu_hi, layer->out_arena_off, m_rows * dst_str, rt_layer_out_onchip(layer));
                } else {
                    int crc = compact_hw_rows_if_needed(
                        ctx, layer, rt_arena_ptr(ctx, layer->out_arena_off, rt_layer_out_onchip(layer)),
                        m_rows, hw_out_str, &dirty_hw_lo, &dirty_hw_hi, lprof
                    );
                    if (crc != LITENPU_OK) {
                        return crc;
                    }
                }
            } else {
                if (ctx->arena_dirty_cpu_lo < ctx->arena_dirty_cpu_hi) {
                    int frc = flush_pending_hw_batch_timed(ctx);
                    if (frc != LITENPU_OK) {
                        return frc;
                    }
                    sync_arena_cpu_to_device(ctx, lprof);
                }

                const int8_t *src1_ptr = rt_arena_const_ptr(ctx, layer->in_arena_off, rt_layer_in_onchip(layer));
                int8_t       *out_ptr  = rt_arena_ptr(ctx, layer->out_arena_off, rt_layer_out_onchip(layer));
                uint32_t      dma_b    = (ctx->hw_caps.dma_bytes > 0u) ? (uint32_t)ctx->hw_caps.dma_bytes : 16u;

                uint64_t hw_cyc_b4     = ctx->last_stats.hw_cycles;
                uint64_t hw_stall_b4   = ctx->last_stats.hw_stall_cycles;
                uint32_t tiles_b4      = ctx->last_stats.tile_dispatches;
                uint32_t hw_dirty_len  = 0u;
                uint32_t hw_out_stride = 0u;
                bool     may_compact   = false;
                uint32_t out_rows      = rt_layer_total_out_rows(layer);
                uint32_t t_hw          = litenpu_hal_read_cycles32();
                int rc;

                if (layer->op_type == (uint8_t)LITENPU_OP_DEPTHWISE_CONV2D ||
                    layer->op_type == (uint8_t)LITENPU_OP_MAXPOOL2D ||
                    layer->op_type == (uint8_t)LITENPU_OP_AVGPOOL2D ||
                    layer->op_type == (uint8_t)LITENPU_OP_GLOBAL_AVGPOOL2D ||
                    layer->op_type == (uint8_t)LITENPU_OP_GLOBAL_MAXPOOL2D) {
                    rc = litenpu_hw_run_spatial2d_layer(ctx, layer, src1_ptr, out_ptr);
                    uint32_t m_eff      = (out_rows > 0u && out_rows <= layer->m_padded) ? out_rows : (uint32_t)layer->m_padded;
                    uint32_t sp_out_str = ((layer->flags & LITENPU_LAYER_FLAG_PAD64_OUT) != 0u)
                        ? rt_layer_dst_stride(ctx, layer)
                        : (uint32_t)layer->n_padded;
                    hw_dirty_len   = rt_align_up_u32(m_eff * sp_out_str, dma_b);
                    hw_out_stride  = sp_out_str;
                    may_compact    = true;
                } else if (layer->op_type == (uint8_t)LITENPU_OP_BATCHED_MATMUL) {
                    rc          = litenpu_hw_run_bmm_layer(ctx, layer, src1_ptr, out_ptr, &hw_dirty_len, &hw_out_stride);
                    may_compact = true;
                } else if (layer->op_type == (uint8_t)LITENPU_OP_TRANSPOSE_2D) {
                    rc          = litenpu_hw_run_transpose_layer(ctx, layer, src1_ptr, out_ptr, &hw_dirty_len, &hw_out_stride);
                    may_compact = true;
                } else if (layer->op_type == (uint8_t)LITENPU_OP_LAYERNORM ||
                           layer->op_type == (uint8_t)LITENPU_OP_RMSNORM ||
                           layer->op_type == (uint8_t)LITENPU_OP_SOFTMAX) {
                    rc          = litenpu_hw_run_norm_or_softmax_layer(ctx, layer, src1_ptr, out_ptr, &hw_dirty_len, &hw_out_stride);
                    may_compact = true;
                } else if (layer->op_type == (uint8_t)LITENPU_OP_GATHER) {
                    rc = litenpu_hw_run_pointwise_or_dma_layer(ctx, layer, src1_ptr, out_ptr);
                    uint32_t row_b   = rt_align_up_u32(layer->out_c, dma_b);
                    uint32_t dst_str = rt_layer_dst_stride(ctx, layer);
                    hw_out_stride = ((layer->flags & (LITENPU_LAYER_FLAG_STRIDED_OUT | LITENPU_LAYER_FLAG_PAD64_OUT)) == 0u &&
                                     layer->n_padded >= row_b &&
                                     (layer->n_padded % dma_b) == 0u)
                        ? (uint32_t)layer->n_padded
                        : ((out_rows > 1u) ? dst_str : row_b);
                    hw_dirty_len  = rt_align_up_u32(((out_rows - 1u) * hw_out_stride) + row_b, dma_b);
                    may_compact   = true;
                } else {
                    rc           = litenpu_hw_run_pointwise_or_dma_layer(ctx, layer, src1_ptr, out_ptr);
                    hw_dirty_len = rt_align_up_u32(out_rows * rt_layer_dst_stride(ctx, layer), dma_b);
                }

                ctx->last_stats.hw_wall_cycles += (litenpu_hal_read_cycles32() - t_hw);
                if (rc != LITENPU_OK) {
                    litenpu_hw_reset_batch();
                    return rc;
                }
                if (lprof != NULL) {
                    int frc = flush_pending_hw_batch_timed(ctx);
                    if (frc != LITENPU_OK) {
                        return frc;
                    }
                    lprof->hw_cycles       = (uint32_t)(ctx->last_stats.hw_cycles - hw_cyc_b4);
                    lprof->hw_stall_cycles = (uint32_t)(ctx->last_stats.hw_stall_cycles - hw_stall_b4);
                    lprof->tile_dispatches = ctx->last_stats.tile_dispatches - tiles_b4;
                }
                ctx->last_stats.hw_layers += 1u;

                mark_interval(&dirty_hw_lo, &dirty_hw_hi, layer->out_arena_off, hw_dirty_len, rt_layer_out_onchip(layer));
                if (may_compact) {
                    int crc = compact_hw_rows_if_needed(
                        ctx, layer, out_ptr, out_rows, hw_out_stride, &dirty_hw_lo, &dirty_hw_hi, lprof
                    );
                    if (crc != LITENPU_OK) {
                        return crc;
                    }
                }
            }
        } else {
            if (layer->op_type == (uint8_t)LITENPU_OP_FLATTEN_RESHAPE &&
                (layer->flags & LITENPU_LAYER_FLAG_IN_PLACE_ALIAS) != 0u &&
                rt_layer_in_onchip(layer) == rt_layer_out_onchip(layer) &&
                layer->in_arena_off == layer->out_arena_off) {
                ctx->last_stats.cpu_layers += 1u;
                continue;
            }

            int frc = flush_pending_hw_batch_timed(ctx);
            if (frc != LITENPU_OK) {
                return frc;
            }

            const int8_t *src_ovr = (is_first && direct_in_cpu) ? (const int8_t *)input_data : NULL;
            int8_t       *dst_ovr = (is_last  && direct_out_cpu) ? (int8_t *)output_data     : NULL;

            if (src_ovr == NULL || layer_uses_in2_tensor(layer) ||
                layer->op_type == (uint8_t)LITENPU_OP_CONCAT ||
                layer->op_type == (uint8_t)LITENPU_OP_WHERE_SELECT) {
                sync_arena_hw_to_cpu(ctx, &dirty_hw_lo, &dirty_hw_hi, lprof);
            }

            uint32_t t_op  = litenpu_hal_read_cycles32();
            int      rc    = run_cpu_layer(ctx, layer, src_ovr, dst_ovr);
            uint32_t dt_op = litenpu_hal_read_cycles32() - t_op;
            ctx->last_stats.cpu_op_cycles += dt_op;
            if (lprof != NULL) {
                lprof->cpu_op_cycles += dt_op;
            }
            if (rc != LITENPU_OK) {
                return rc;
            }
            if (dst_ovr == NULL) {
                uint32_t m_rows  = rt_layer_total_out_rows(layer);
                uint32_t dst_str = rt_layer_dst_stride(ctx, layer);
                uint32_t out_bytes;
                if (layer->op_type == (uint8_t)LITENPU_OP_ARGMAX &&
                    rt_out_dtype_code(layer) == (uint8_t)LITENPU_DTYPE_INT32) {
                    out_bytes = m_rows * 4u;
                } else if (layer->op_type == (uint8_t)LITENPU_OP_FLATTEN_RESHAPE &&
                           layer->in_dtype == (uint8_t)LITENPU_DTYPE_INT32) {
                    out_bytes = m_rows * dst_str * 4u;
                } else {
                    out_bytes = m_rows * dst_str;
                }
                mark_interval(&ctx->arena_dirty_cpu_lo, &ctx->arena_dirty_cpu_hi, layer->out_arena_off, out_bytes, false);
            }
            ctx->last_stats.cpu_layers += 1u;
        }

        if (lprof != NULL) {
            lprof->total_cycles = litenpu_hal_read_cycles32() - t_layer0;
        }
    }

    int final_frc = flush_pending_hw_batch_timed(ctx);
    if (final_frc != LITENPU_OK) {
        return final_frc;
    }

    if (is_multi_io) {
        sync_arena_hw_to_cpu(ctx, &dirty_hw_lo, &dirty_hw_hi, NULL);
        if (output_ptrs != NULL && num_outputs > 0u) {
            uint32_t io_cnt  = (uint32_t)(uint8_t)hdr->reserved_u8;
            uint32_t out_idx = 0u;
            for (uint32_t i = 0u; i < io_cnt; ++i) {
                const litenpu_pkg_io_binding_t *b = &io_bindings[i];
                if (!rt_is_output_dir(b->direction)) {
                    continue;
                }
                if (out_idx < num_outputs && output_ptrs[out_idx] != NULL && b->byte_size > 0u) {
                    if ((uintptr_t)output_ptrs[out_idx] != (uintptr_t)(ctx->arena + b->arena_offset)) {
                        uint32_t t_io = litenpu_hal_read_cycles32();
                        litenpu_memmove(output_ptrs[out_idx], ctx->arena + b->arena_offset, (size_t)b->byte_size);
                        ctx->last_stats.io_copy_cycles += (litenpu_hal_read_cycles32() - t_io);
                    }
                }
                ++out_idx;
            }
        }
    } else if (output_data != NULL && hdr->output_bytes > 0u && !direct_out_cpu && !direct_out_hw) {
        sync_arena_hw_to_cpu(ctx, &dirty_hw_lo, &dirty_hw_hi, NULL);
        if ((uintptr_t)output_data != (uintptr_t)(ctx->arena + hdr->output_offset)) {
            uint32_t t_io = litenpu_hal_read_cycles32();
            litenpu_memmove(output_data, ctx->arena + hdr->output_offset, (size_t)hdr->output_bytes);
            ctx->last_stats.io_copy_cycles += (litenpu_hal_read_cycles32() - t_io);
        }
    } else if (output_data == NULL && hdr->output_bytes > 0u) {
        sync_arena_hw_to_cpu(ctx, &dirty_hw_lo, &dirty_hw_hi, NULL);
    }

    ctx->last_stats.total_cycles    = litenpu_hal_read_cycles32() - t_run0;
    ctx->last_stats.profiled_layers = prof_cnt;
    return LITENPU_OK;
}

static bool rt_can_use_single_io_direct_path(const litenpu_context_t *ctx)
{
    if (ctx == NULL || ctx->hdr == NULL) {
        return false;
    }
    const litenpu_pkg_header_t *hdr    = ctx->hdr;
    uint32_t                    io_cnt = (uint32_t)(uint8_t)hdr->reserved_u8;
    if (io_cnt == 0u) {
        return true;
    }
    if (io_cnt != 2u) {
        return false;
    }
    const litenpu_pkg_io_binding_t *bindings = rt_pkg_io_bindings(hdr);
    if (bindings == NULL) {
        return false;
    }
    const litenpu_pkg_io_binding_t *in_b  = NULL;
    const litenpu_pkg_io_binding_t *out_b = NULL;
    for (uint32_t i = 0u; i < io_cnt; ++i) {
        const litenpu_pkg_io_binding_t *b = &bindings[i];
        if (b->direction == (uint8_t)LITENPU_IO_DIR_INPUT) {
            if (in_b != NULL) {
                return false;
            }
            in_b = b;
        } else if (b->direction == (uint8_t)LITENPU_IO_DIR_OUTPUT) {
            if (out_b != NULL) {
                return false;
            }
            out_b = b;
        } else {
            return false;
        }
    }
    if (in_b == NULL || out_b == NULL) {
        return false;
    }
    return (in_b->arena_offset  == hdr->input_offset  &&
            in_b->byte_size     == hdr->input_bytes   &&
            out_b->arena_offset == hdr->output_offset &&
            out_b->byte_size    == hdr->output_bytes);
}

int litenpu_run(
    litenpu_context_t *ctx,
    const void        *input_data,
    void              *output_data)
{
    if (ctx == NULL || ctx->hdr == NULL || ctx->arena == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if ((uint8_t)ctx->hdr->reserved_u8 > 0u) {
        uint32_t n_in  = litenpu_get_num_inputs(ctx);
        uint32_t n_out = litenpu_get_num_outputs(ctx);
        if (n_in != 1u || n_out != 1u) {
            if (input_data != NULL || output_data != NULL) {
                return LITENPU_ERR_INVALID_ARG;
            }
            return rt_run_internal(ctx, NULL, NULL, true, 0u, NULL, 0u, NULL);
        }
        /* Restore direct-I/O fast path when default single-I/O trailer matches legacy header spans. */
        if (rt_can_use_single_io_direct_path(ctx)) {
            return rt_run_internal(ctx, input_data, output_data, false, 0u, NULL, 0u, NULL);
        }
        const void *in_arr[1]  = { input_data };
        void       *out_arr[1] = { output_data };
        return rt_run_internal(ctx, NULL, NULL, true, 1u, in_arr, 1u, out_arr);
    }
    return rt_run_internal(ctx, input_data, output_data, false, 0u, NULL, 0u, NULL);
}

int litenpu_run_multi(
    litenpu_context_t *ctx,
    uint32_t           num_inputs,
    const void *const *input_ptrs,
    uint32_t           num_outputs,
    void *const       *output_ptrs)
{
    if (ctx == NULL || ctx->hdr == NULL || ctx->arena == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if ((num_inputs > 0u && input_ptrs == NULL) ||
        (num_outputs > 0u && output_ptrs == NULL)) {
        return LITENPU_ERR_NULL_PTR;
    }
    uint32_t n_in  = litenpu_get_num_inputs(ctx);
    uint32_t n_out = litenpu_get_num_outputs(ctx);
    if (num_inputs != n_in || num_outputs != n_out) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if ((uint8_t)ctx->hdr->reserved_u8 == 0u ||
        (num_inputs == 1u && num_outputs == 1u && rt_can_use_single_io_direct_path(ctx))) {
        return rt_run_internal(ctx, input_ptrs[0], output_ptrs[0], false, 0u, NULL, 0u, NULL);
    }
    return rt_run_internal(ctx, NULL, NULL, true, num_inputs, input_ptrs, num_outputs, output_ptrs);
}

void litenpu_get_last_stats(const litenpu_context_t *ctx, litenpu_run_stats_t *stats_out)
{
    if (ctx != NULL && stats_out != NULL) {
        *stats_out = ctx->last_stats;
    }
}
