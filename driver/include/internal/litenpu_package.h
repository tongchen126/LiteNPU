/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Single-source freestanding C99 model package ABI schema:
 *   - package header (`litenpu_pkg_header_t`, 64B),
 *   - per-layer descriptor (`litenpu_layer_desc_t`, 64B),
 *   - per-channel epilogue record (`litenpu_channel_epilogue_t`, 12B),
 *   - multi-IO trailer binding (`litenpu_pkg_io_binding_t`, 64B),
 *   - package flags / layout / IO prepack helpers.
 *
 * `litenpu_hw_regs.h` includes this header for backward compatibility so existing
 * includes keep all package declarations visible. This header is self-contained and
 * does not depend on hardware CSR or `HWTileDesc` definitions.
 *
 * Include-order compatibility: shared schema items are guarded by the same
 * `LITENPU_*_DEFINED` macros as `software/include/litenpu_abi.h`, so either include
 * order (`litenpu_package.h` -> `litenpu_abi.h` or the reverse) is valid and yields
 * byte-identical C ABI layouts/values. Package-only layout helpers
 * (`litenpu_pkg_layout64`, `LITENPU_PKG_LAYOUT_*`) are always provided here.
 */

#ifndef LITENPU_DRV_PACKAGE_H
#define LITENPU_DRV_PACKAGE_H

#include "litenpu_types.h"
#include "litenpu_capability_gen.h"

#ifdef __cplusplus
extern "C" {
#endif

/* C99 / C11 Freestanding Compile-Time Size & Layout Assertion Macro ---------------------------- */

#ifndef LITENPU_STATIC_ASSERT
#if defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)
#define LITENPU_STATIC_ASSERT(cond, ident) _Static_assert((cond), #ident)
#else
#define LITENPU_STATIC_ASSERT(cond, ident) typedef char litenpu_static_assert_##ident[(cond) ? 1 : -1]
#endif
#endif

/* Package Identity & Version Constants (`litenpu_capability_gen.h`) ---------------------------- */

/* Generated package ABI constants are included via `litenpu_capability_gen.h` above. */

/* Package IO View Layout Hints (also mirrored in public `litenpu.h`) --------------------------- */

#ifndef LITENPU_IO_LAYOUT_RAW
#define LITENPU_IO_LAYOUT_RAW     (0u)
#endif
#ifndef LITENPU_IO_LAYOUT_NCHW
#define LITENPU_IO_LAYOUT_NCHW    (1u)
#endif
#ifndef LITENPU_IO_LAYOUT_NCL
#define LITENPU_IO_LAYOUT_NCL     (2u)
#endif
#ifndef LITENPU_IO_LAYOUT_NHWC
#define LITENPU_IO_LAYOUT_NHWC    (3u)
#endif
#ifndef LITENPU_IO_LAYOUT_LOGICAL
#define LITENPU_IO_LAYOUT_LOGICAL (4u)
#endif

/* `LITENPU_CHANNEL_EPILOGUE_BYTES` is generated in `litenpu_capability_gen.h`. */

/*
 * Include-order compatibility with `software/include/litenpu_abi.h`: shared schema is guarded
 * per entity below so either include order compiles cleanly and keeps one definition.
 */

/* Element data types (matches `litenpu.common.DType`) */
#ifndef LITENPU_DTYPE_DEFINED
#define LITENPU_DTYPE_DEFINED
typedef enum {
    LITENPU_DTYPE_INT8  = 0x01,
    LITENPU_DTYPE_UINT8 = 0x02,
    LITENPU_DTYPE_INT16 = 0x03,
    LITENPU_DTYPE_INT32 = 0x04,
    LITENPU_DTYPE_INT4  = 0x05,
    LITENPU_DTYPE_UINT4 = 0x06,
    LITENPU_DTYPE_FP16  = 0x07,
    LITENPU_DTYPE_BF16  = 0x08,
    LITENPU_DTYPE_FP32  = 0x09
} litenpu_dtype_t;
#endif

#ifndef LITENPU_PKG_ABI_STRUCTS_DEFINED
#define LITENPU_PKG_ABI_STRUCTS_DEFINED

/* 12-byte per-output-channel requantization record in `EpilogueParamBuffer` (`12 * TN` bytes/tile) */
typedef struct {
    int32_t effective_bias;
    int32_t mult;
    uint8_t rshift;
    int8_t  w_zp;
    uint8_t reserved[2];
} litenpu_channel_epilogue_t;

/* 64-byte package header (matches `litenpu.common.PackageHeader`; layer table follows at offset 64) */
typedef struct {
    uint32_t magic;
    uint32_t abi_version;
    uint32_t flags;
    uint32_t num_layers;
    uint32_t arena_bytes;
    uint32_t input_offset;
    uint32_t input_bytes;
    uint32_t output_offset;
    uint32_t output_bytes;
    int8_t   tile_m;
    int8_t   tile_n;
    int8_t   tile_k;
    uint8_t  reserved_u8;   /* num_io_bindings (offset 39) */
    uint8_t  input_dtype;
    uint8_t  output_dtype;
    int8_t   input_zp;
    int8_t   output_zp;
    uint32_t weights_offset;
    uint32_t weights_bytes;
    uint32_t epilogue_offset;
    uint32_t epilogue_bytes;
    uint32_t payload_crc32;
} litenpu_pkg_header_t;

/* 64-byte per-layer descriptor (matches `litenpu.common.LayerDesc`) */
typedef struct {
    uint8_t  op_type;
    uint8_t  act_type;
    uint8_t  in_dtype;
    uint8_t  w_dtype;
    uint16_t out_dtype;
    uint16_t flags;
    uint16_t in_h;
    uint16_t in_w;
    uint16_t in_c;
    uint16_t out_h;
    uint16_t out_w;
    uint16_t out_c;
    uint16_t m_padded;
    uint16_t n_padded;
    uint16_t k_padded;
    uint16_t kernel_packed;
    uint32_t in_arena_off;
    uint32_t in2_arena_off;
    uint32_t out_arena_off;
    uint32_t weight_pkg_off;
    uint32_t epilogue_pkg_off;
    uint32_t pads_packed;
    int16_t  clamp_min;
    int16_t  clamp_max;
    int8_t   in_zp;
    int8_t   out_zp;
    uint8_t  reserved0;
    uint8_t  reserved1;
    uint8_t  reserved2;
    uint8_t  reserved3;
    uint8_t  reserved4;
    uint8_t  reserved5;
} litenpu_layer_desc_t;

/* 64-byte Multi-IO package trailer binding descriptor (matches `litenpu.common.PackageIOBinding`) */
typedef struct {
    uint8_t  direction;
    uint8_t  dtype;
    int8_t   zp;
    uint8_t  ndim;
    uint32_t arena_offset;
    uint32_t byte_size;
    uint32_t row_stride_bytes;
#ifdef __KERNEL__
    uint32_t scale_bits;
#else
    float    scale;
#endif
    uint32_t shape[4];
    char     name[24];
    uint8_t  reserved[4]; /* [0]=LITENPU_IO_LAYOUT_*, [1]=prepack_kind, [2]=prepack_pad_value, [3]=prepack_flags */
} litenpu_pkg_io_binding_t;

LITENPU_STATIC_ASSERT(sizeof(litenpu_pkg_header_t)     == LITENPU_PKG_HEADER_BYTES, pkg_header_must_be_64_bytes);
LITENPU_STATIC_ASSERT(sizeof(litenpu_layer_desc_t)     == LITENPU_LAYER_DESC_BYTES, layer_desc_must_be_64_bytes);
LITENPU_STATIC_ASSERT(sizeof(litenpu_pkg_io_binding_t) == LITENPU_PKG_IO_BINDING_BYTES, pkg_io_binding_must_be_64_bytes);
LITENPU_STATIC_ASSERT(sizeof(litenpu_channel_epilogue_t) == LITENPU_CHANNEL_EPILOGUE_BYTES, channel_epilogue_must_be_12_bytes);

#endif /* !LITENPU_PKG_ABI_STRUCTS_DEFINED */

/* Package ABI v5 IO-Binding Prepack Helpers (kept in lockstep with `software/include/litenpu_abi.h`) */
#ifndef LITENPU_IO_RESERVED_LAYOUT
#define LITENPU_IO_RESERVED_LAYOUT        0u
#endif
#ifndef LITENPU_IO_RESERVED_PREPACK_KIND
#define LITENPU_IO_RESERVED_PREPACK_KIND  1u
#endif
#ifndef LITENPU_IO_RESERVED_PREPACK_PAD
#define LITENPU_IO_RESERVED_PREPACK_PAD   2u
#endif
#ifndef LITENPU_IO_RESERVED_PREPACK_FLAGS
#define LITENPU_IO_RESERVED_PREPACK_FLAGS 3u
#endif
#ifndef LITENPU_IO_PREPACK_NONE
#define LITENPU_IO_PREPACK_NONE           0u
#endif
#ifndef LITENPU_IO_PREPACK_CH_PAD_NHWC
#define LITENPU_IO_PREPACK_CH_PAD_NHWC    1u
#endif

#ifndef LITENPU_PKG_IO_HELPERS_DEFINED
#define LITENPU_PKG_IO_HELPERS_DEFINED

static inline int litenpu_pkg_abi_supported(uint32_t abi_version)
{
    return (abi_version >= LITENPU_PKG_ABI_VERSION_MIN &&
            abi_version <= LITENPU_PKG_ABI_VERSION) ? 1 : 0;
}

static inline uint32_t litenpu_io_dtype_bytes(uint8_t dtype)
{
    switch (dtype) {
    case 1u: case 2u: case 5u: case 6u:
        return 1u;
    case 3u: case 7u: case 8u:
        return 2u;
    case 4u: case 9u:
        return 4u;
    default:
        return 0u;
    }
}

static inline uint8_t litenpu_io_binding_prepack_kind(const litenpu_pkg_io_binding_t *b)
{
    return (b != 0) ? (uint8_t)b->reserved[LITENPU_IO_RESERVED_PREPACK_KIND] : (uint8_t)0u;
}

static inline uint8_t litenpu_io_binding_prepack_pad(const litenpu_pkg_io_binding_t *b)
{
    return (b != 0) ? (uint8_t)b->reserved[LITENPU_IO_RESERVED_PREPACK_PAD] : (uint8_t)0u;
}

static inline uint32_t litenpu_io_binding_logical_channels(const litenpu_pkg_io_binding_t *b)
{
    uint32_t layout;
    if (b == 0 || b->ndim == 0u || b->ndim > 4u) {
        return 0u;
    }
    layout = (uint32_t)b->reserved[LITENPU_IO_RESERVED_LAYOUT];
    if ((layout == (uint32_t)LITENPU_IO_LAYOUT_NCHW ||
         layout == (uint32_t)LITENPU_IO_LAYOUT_NCL) && b->ndim >= 2u) {
        return b->shape[1];
    }
    return b->shape[(uint32_t)b->ndim - 1u];
}

static inline int litenpu_io_binding_logical_rows(const litenpu_pkg_io_binding_t *b, uint32_t *rows_out)
{
    uint32_t layout;
    uint64_t rows = 1ULL;
    uint32_t i;
    if (b == 0 || rows_out == 0 || b->ndim == 0u || b->ndim > 4u) {
        return -1;
    }
    layout = (uint32_t)b->reserved[LITENPU_IO_RESERVED_LAYOUT];
    if (layout == (uint32_t)LITENPU_IO_LAYOUT_NCHW && b->ndim >= 4u) {
        rows = (uint64_t)b->shape[0] * (uint64_t)b->shape[2] * (uint64_t)b->shape[3];
    } else if (layout == (uint32_t)LITENPU_IO_LAYOUT_NCHW && b->ndim == 3u) {
        rows = (uint64_t)b->shape[0] * (uint64_t)b->shape[2];
    } else if (layout == (uint32_t)LITENPU_IO_LAYOUT_NCL && b->ndim >= 3u) {
        rows = (uint64_t)b->shape[0] * (uint64_t)b->shape[2];
    } else {
        uint32_t ch = litenpu_io_binding_logical_channels(b);
        if (ch == 0u) {
            return -1;
        }
        for (i = 0u; i < (uint32_t)b->ndim; ++i) {
            rows *= (uint64_t)b->shape[i];
        }
        if ((rows % (uint64_t)ch) != 0ULL) {
            return -1;
        }
        rows /= (uint64_t)ch;
    }
    if (rows == 0ULL || rows > 0xFFFFFFFFULL) {
        return -1;
    }
    *rows_out = (uint32_t)rows;
    return 0;
}

static inline int litenpu_io_binding_storage_bytes(const litenpu_pkg_io_binding_t *b, uint32_t *out_bytes)
{
    uint8_t kind;
    uint32_t rows = 0u;
    uint32_t ch;
    uint32_t elem;
    uint32_t rs;
    uint64_t storage;
    uint64_t logical;
    if (b == 0 || out_bytes == 0) {
        return -1;
    }
    kind = litenpu_io_binding_prepack_kind(b);
    if (kind == (uint8_t)LITENPU_IO_PREPACK_NONE) {
        *out_bytes = b->byte_size;
        return 0;
    }
    if (kind != (uint8_t)LITENPU_IO_PREPACK_CH_PAD_NHWC) {
        return -1;
    }
    if (b->dtype != (uint8_t)LITENPU_DTYPE_INT8 &&
        b->dtype != (uint8_t)LITENPU_DTYPE_UINT8) {
        return -1;
    }
    elem = litenpu_io_dtype_bytes(b->dtype);
    if (elem != 1u) {
        return -1;
    }
    if (litenpu_io_binding_logical_rows(b, &rows) != 0) {
        return -1;
    }
    ch = litenpu_io_binding_logical_channels(b);
    rs = b->row_stride_bytes;
    if (ch == 0u || rs < (ch * elem) || rows == 0u) {
        return -1;
    }
    logical = (uint64_t)rows * (uint64_t)ch * (uint64_t)elem;
    if ((uint64_t)b->byte_size != logical) {
        return -1;
    }
    storage = (uint64_t)rows * (uint64_t)rs;
    if (storage > 0xFFFFFFFFULL) {
        return -1;
    }
    *out_bytes = (uint32_t)storage;
    return 0;
}

#endif /* !LITENPU_PKG_IO_HELPERS_DEFINED */

/*
 * `litenpu_pkg_header_t.flags` layout (package ABI v4/v5): [7:0]=required_features, [15:8]=simd_k
 * (0 = unspecified / wildcard, 1..127), [31:16]=required_onchip_kb.
 */
#ifndef LITENPU_PKG_FLAGS_FEATURES_MASK
#define LITENPU_PKG_FLAGS_FEATURES_MASK   0xFFu
#define LITENPU_PKG_FLAGS_SIMD_K_SHIFT    8u
#define LITENPU_PKG_FLAGS_SIMD_K_MASK     0xFFu
#define LITENPU_PKG_FLAGS_ONCHIP_KB_SHIFT 16u
#define LITENPU_PKG_FLAGS_ONCHIP_KB_MASK  0xFFFFu
#define LITENPU_PKG_REQUIRED_FEATURES(flags) ((uint32_t)(flags) & LITENPU_PKG_FLAGS_FEATURES_MASK)
#define LITENPU_PKG_SIMD_K(flags)            (((uint32_t)(flags) >> LITENPU_PKG_FLAGS_SIMD_K_SHIFT) & LITENPU_PKG_FLAGS_SIMD_K_MASK)
#define LITENPU_PKG_REQUIRED_ONCHIP_KB(flags) (((uint32_t)(flags) >> LITENPU_PKG_FLAGS_ONCHIP_KB_SHIFT) & LITENPU_PKG_FLAGS_ONCHIP_KB_MASK)
#define LITENPU_PKG_MAX_IO_BINDINGS       127u
#endif

/* Result codes of `litenpu_pkg_layout64()` (callers map them to `LITENPU_ERR_*`). */
#ifndef LITENPU_PKG_LAYOUT_OK
#define LITENPU_PKG_LAYOUT_OK        0
#define LITENPU_PKG_LAYOUT_BOUNDS   (-1) /* weights/epilogue blob overlaps the layer table */
#define LITENPU_PKG_LAYOUT_TRUNCATED (-2) /* io_cnt > 127 or total size exceeds 32 bits */
#endif

#ifndef LITENPU_PKG_LAYOUT_HELPERS_DEFINED
#define LITENPU_PKG_LAYOUT_HELPERS_DEFINED

/*
 * Canonical package layout rule (shared with `litenpu.common.package_expected_bytes`, the packer, the golden
 * emulator and the bare-metal runtime); all arithmetic is 64-bit:
 *   base_end    = max(LITENPU_PKG_HEADER_BYTES + num_layers*LITENPU_LAYER_DESC_BYTES,
 *                     weights_offset + weights_bytes, epilogue_offset + epilogue_bytes)
 *   trailer_off = align_up(base_end, LITENPU_ALIGN_BYTES)
 *   io_cnt      = (uint8_t)reserved_u8   (<= 127)
 *   total_bytes = trailer_off + io_cnt*LITENPU_PKG_IO_BINDING_BYTES
 *                 (payload CRC32 covers [LITENPU_PKG_HEADER_BYTES, total_bytes))
 */
static inline int litenpu_pkg_layout64(
    const litenpu_pkg_header_t *hdr,
    uint64_t                   *trailer_off_out,
    uint32_t                   *io_cnt_out,
    uint64_t                   *total_bytes_out)
{
    uint64_t layers_end = (uint64_t)LITENPU_PKG_HEADER_BYTES +
                          ((uint64_t)hdr->num_layers * (uint64_t)LITENPU_LAYER_DESC_BYTES);
    uint64_t w_end      = (uint64_t)hdr->weights_offset  + (uint64_t)hdr->weights_bytes;
    uint64_t epi_end    = (uint64_t)hdr->epilogue_offset + (uint64_t)hdr->epilogue_bytes;
    uint64_t base_end   = layers_end;
    uint64_t trailer_off;
    uint32_t io_cnt;
    uint64_t total;

    if ((hdr->weights_bytes  != 0u && (uint64_t)hdr->weights_offset  < layers_end) ||
        (hdr->epilogue_bytes != 0u && (uint64_t)hdr->epilogue_offset < layers_end)) {
        return LITENPU_PKG_LAYOUT_BOUNDS;
    }
    if (w_end > base_end) {
        base_end = w_end;
    }
    if (epi_end > base_end) {
        base_end = epi_end;
    }
    trailer_off = (base_end + ((uint64_t)LITENPU_ALIGN_BYTES - 1ULL)) &
                  ~((uint64_t)LITENPU_ALIGN_BYTES - 1ULL);
    io_cnt      = (uint32_t)(uint8_t)hdr->reserved_u8;
    if (io_cnt > LITENPU_PKG_MAX_IO_BINDINGS) {
        return LITENPU_PKG_LAYOUT_TRUNCATED;
    }
    total = trailer_off + ((uint64_t)io_cnt * (uint64_t)LITENPU_PKG_IO_BINDING_BYTES);
    if (total > 0xFFFFFFFFULL) {
        return LITENPU_PKG_LAYOUT_TRUNCATED;
    }
    if (trailer_off_out != 0) {
        *trailer_off_out = trailer_off;
    }
    if (io_cnt_out != 0) {
        *io_cnt_out = io_cnt;
    }
    if (total_bytes_out != 0) {
        *total_bytes_out = total;
    }
    return LITENPU_PKG_LAYOUT_OK;
}

#endif /* !LITENPU_PKG_LAYOUT_HELPERS_DEFINED */

#ifdef __cplusplus
}
#endif

#endif /* LITENPU_DRV_PACKAGE_H */
