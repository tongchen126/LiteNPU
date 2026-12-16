/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Compile-time C11 struct size/offset and public v6 ABI contract check against
 * `litenpu_abi.h` and `litenpu_hal.h`.
 */

#include <stddef.h>
#include <stdint.h>

#include "litenpu_abi.h"
#include "litenpu_hal.h"

/* Public v6-only package ABI and shared layout constants */
_Static_assert(LITENPU_ABI_VERSION                               ==  3u, "abi v3 (legacy alias of the HW ABI)");
_Static_assert(LITENPU_HW_ABI_VERSION                            ==  3u, "hw abi v3 (CAPS0[31:24])");
_Static_assert(LITENPU_PKG_ABI_VERSION                           ==  6u, "package abi v6");
#if defined(LITENPU_PKG_ABI_VERSION_MIN)
#error "legacy LITENPU_PKG_ABI_VERSION_MIN must not be defined"
#endif
_Static_assert(LITENPU_PKG_MAGIC                                 == 0x4E4E584Cu, "package magic LXNN");
_Static_assert(LITENPU_ALIGN_BYTES                               == 64u, "alignment bytes");
_Static_assert(LITENPU_PHYS_ADDR_BITS                            == 48u, "default 48-bit phys dma");

/* Epilogue requant record (12B v6 constants region format) */
_Static_assert(sizeof(litenpu_channel_epilogue_t)                == 12, "epilogue size");
_Static_assert(offsetof(litenpu_channel_epilogue_t, effective_bias) == 0, "epilogue effective_bias");
_Static_assert(offsetof(litenpu_channel_epilogue_t, mult)        ==  4, "epilogue mult");
_Static_assert(offsetof(litenpu_channel_epilogue_t, rshift)      ==  8, "epilogue rshift");
_Static_assert(offsetof(litenpu_channel_epilogue_t, w_zp)        ==  9, "epilogue w_zp");
_Static_assert(offsetof(litenpu_channel_epilogue_t, reserved)    == 10, "epilogue reserved");

/* Feature masks, op codes, and operator mode constants */
_Static_assert(LITENPU_FEAT_CNN                                  ==  3u, "feat cnn mask");
_Static_assert(LITENPU_FEAT_TRANSFORMER                          ==  4u, "feat transformer mask");
_Static_assert(LITENPU_FEAT_SEQ_TF                               ==  5u, "feat seq_tf mask");
_Static_assert(LITENPU_FEAT_VIT                                  ==  7u, "feat vit mask");
_Static_assert(LITENPU_FEAT_FULL                                 == 15u, "feat full mask");
_Static_assert(LITENPU_OP_BATCHED_MATMUL                         == 0x05, "op batched_matmul");
_Static_assert(LITENPU_OP_SOFTMAX                                == 0x18, "op softmax");
_Static_assert(LITENPU_OP_TRANSPOSE_2D                           == 0x1F, "op transpose_2d");
_Static_assert(LITENPU_OP_LAYERNORM                              == 0x20, "op layernorm");
_Static_assert(LITENPU_OP_RMSNORM                                == 0x21, "op rmsnorm");
_Static_assert(LITENPU_OP_GATHER                                 == 0x22, "op gather");
_Static_assert(LITENPU_OP_GLOBAL_MAXPOOL2D                       == 0x23, "op global_maxpool2d");
_Static_assert(LITENPU_OP_RESIZE_BILINEAR                        == 0x24, "op resize_bilinear");
_Static_assert(LITENPU_OP_DEPTH_TO_SPACE                         == 0x25, "op depth_to_space");
_Static_assert(LITENPU_OP_GROUPNORM                              == 0x26, "op groupnorm");
_Static_assert(LITENPU_OP_REDUCE_OP                              == 0x27, "op reduce_op");
_Static_assert(LITENPU_OP_WHERE_SELECT                           == 0x28, "op where_select");
_Static_assert(LITENPU_OP_PRELU                                  == 0x29, "op prelu");
_Static_assert(LITENPU_REDUCE_MODE_MEAN                          == 0u,   "reduce mode mean");
_Static_assert(LITENPU_REDUCE_MODE_MAX                           == 1u,   "reduce mode max");
_Static_assert(LITENPU_REDUCE_MODE_MIN                           == 2u,   "reduce mode min");
_Static_assert(LITENPU_REDUCE_MODE_SUM                           == 3u,   "reduce mode sum");
_Static_assert(LITENPU_RESIZE_MODE_BILINEAR                      == 1u,   "resize mode bilinear");
_Static_assert(LITENPU_RESIZE_COORD_HALF_PIXEL                   == 0u,   "resize coord half_pixel");
_Static_assert(LITENPU_RESIZE_COORD_ALIGN_CORNERS                == 2u,   "resize coord align_corners");
_Static_assert(LITENPU_RESIZE_COORD_ASYMMETRIC                   == 4u,   "resize coord asymmetric");
_Static_assert(LITENPU_PAD_MODE_CONSTANT                         == 0u,   "pad mode constant");
_Static_assert(LITENPU_PAD_MODE_EDGE                             == 1u,   "pad mode edge");
_Static_assert(LITENPU_PAD_MODE_REFLECT                          == 2u,   "pad mode reflect");
_Static_assert(LITENPU_D2S_FLAG_CRD                              == 1u,   "d2s flag crd");
_Static_assert(LITENPU_D2S_FLAG_S2D                              == 2u,   "d2s flag s2d");

/* Error codes, source kinds, and model package metadata */
_Static_assert(LITENPU_ERR_BAD_ABI                               == -4,   "err bad_abi");
_Static_assert(LITENPU_ERR_PKG_TRUNCATED                         == -5,   "err pkg_truncated");
_Static_assert(LITENPU_ERR_INVALID_ARG                           == -19,  "err invalid_arg");
_Static_assert(LITENPU_ERR_BAD_PACKAGE                           == -26,  "err bad_package");
_Static_assert(LITENPU_ERR_PLAN_COUNT                            == -28,  "err plan_count");
_Static_assert(LITENPU_SOURCE_EMBEDDED_C_ARRAY                   == 0,    "source embedded c array");
_Static_assert(LITENPU_SOURCE_SDCARD_FAT32                       == 3,    "source sdcard fat32");
_Static_assert(LITENPU_DMA_OP_GATHER_ROWS                        == 3,    "dma submode gather_rows");
_Static_assert(LITENPU_NORM_AUX_CAUSAL_ROW_INC                   == (1u << 0), "norm aux causal_row_inc");
_Static_assert(LITENPU_STATUS_DMA_TIMEOUT                        == (1u << 4),  "status dma_timeout bit");

/* Hardware CommandRing 64-byte tile descriptor binary layout (ABI v3) */
_Static_assert(LITENPU_QUANT_REUSE_EPI                           == (1u << 24), "quant reuse_epi bit");
_Static_assert(LITENPU_QUANT_SP_CACHE_RESET                      == (1u << 25), "quant sp_cache_reset bit");
_Static_assert(LITENPU_QUANT_TILE_BLOCKED_IN                     == (1u << 26), "quant tile_blocked_in bit");
_Static_assert(LITENPU_QUANT_REUSE_LUT                           == (1u << 27), "quant reuse_lut bit");
_Static_assert(LITENPU_SPATIAL_AUX_CACHE_RESET                   == (1u << 3),  "spatial aux cache_reset bit");
_Static_assert(LITENPU_SPACE_RAW                                 == 0,    "space raw");
_Static_assert(LITENPU_SPACE_WEIGHTS                             == 1,    "space weights");
_Static_assert(LITENPU_SPACE_ARENA                               == 2,    "space arena");
_Static_assert(LITENPU_SPACE_INPUT                               == 3,    "space input");
_Static_assert(LITENPU_SPACE_OUTPUT                              == 4,    "space output");
_Static_assert(LITENPU_SPACE_AUX_KV                              == 5,    "space aux_kv");
_Static_assert(LITENPU_SPACE_LUT                                 == 6,    "space lut");
_Static_assert(LITENPU_SPACE_ONCHIP                              == 7,    "space onchip");
_Static_assert(LITENPU_W15_IRQ_FENCE                             == (1u << 24), "w15 irq_fence bit");
_Static_assert(LITENPU_DESC_OP_TILE                              == 0x0,  "w15 desc_op tile");
_Static_assert(LITENPU_DESC_OP_SET_BASE                          == 0x1,  "w15 desc_op set_base");
_Static_assert(sizeof(litenpu_tile_desc_t)                       >= 64,   "sw tile desc valid");
_Static_assert(sizeof(litenpu_hw_tile_desc_t)                    == 64, "hw tile desc size");
_Static_assert(offsetof(litenpu_hw_tile_desc_t, flags)           ==  0, "hw desc flags");
_Static_assert(offsetof(litenpu_hw_tile_desc_t, in_base)         ==  4, "hw desc in_base");
_Static_assert(offsetof(litenpu_hw_tile_desc_t, weight_base)     ==  8, "hw desc weight_base");
_Static_assert(offsetof(litenpu_hw_tile_desc_t, epi_base)        == 12, "hw desc epi_base");
_Static_assert(offsetof(litenpu_hw_tile_desc_t, out_base)        == 16, "hw desc out_base");
_Static_assert(offsetof(litenpu_hw_tile_desc_t, in_row_stride)   == 20, "hw desc in_row_stride");
_Static_assert(offsetof(litenpu_hw_tile_desc_t, out_row_stride)  == 24, "hw desc out_row_stride");
_Static_assert(offsetof(litenpu_hw_tile_desc_t, k_len)           == 28, "hw desc k_len");
_Static_assert(offsetof(litenpu_hw_tile_desc_t, quant_cfg)       == 32, "hw desc quant_cfg");
_Static_assert(offsetof(litenpu_hw_tile_desc_t, in2_base)        == 36, "hw desc in2_base");
_Static_assert(offsetof(litenpu_hw_tile_desc_t, in2_stride)      == 40, "hw desc in2_stride");
_Static_assert(offsetof(litenpu_hw_tile_desc_t, spatial_cfg)     == 44, "hw desc spatial_cfg");
_Static_assert(offsetof(litenpu_hw_tile_desc_t, window_cfg)      == 48, "hw desc window_cfg");
_Static_assert(offsetof(litenpu_hw_tile_desc_t, pad_zp_cfg)      == 52, "hw desc pad_zp_cfg");
_Static_assert(offsetof(litenpu_hw_tile_desc_t, tile_coord)      == 56, "hw desc tile_coord");
_Static_assert(offsetof(litenpu_hw_tile_desc_t, addr_space_cfg)  == 60, "hw desc addr_space_cfg");
_Static_assert(offsetof(litenpu_hw_tile_desc_t, desc_meta)       == 60, "hw desc desc_meta alias");

int litenpu_abi_ok(void)
{
    return (int)LITENPU_ABI_VERSION;
}

int litenpu_pkg_abi_ok(void)
{
    return (LITENPU_PKG_ABI_VERSION == 6u) &&
           litenpu_pkg_abi_supported(4u) == 0 &&
           litenpu_pkg_abi_supported(5u) == 0 &&
           litenpu_pkg_abi_supported(6u) == 1 &&
           litenpu_pkg_abi_supported(7u) == 0;
}
