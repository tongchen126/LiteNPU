/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Compile-time C11 struct size and byte-offset ABI check against litenpu_abi.h.
 */

#include <stddef.h>

#include "litenpu_abi.h"
#include "litenpu_hal.h"

/* Package, layer, and channel epilogue binary layout */
_Static_assert(sizeof(litenpu_pkg_header_t)                      == 64, "pkg header size");
_Static_assert(sizeof(litenpu_layer_desc_t)                      == 64, "layer desc size");
_Static_assert(sizeof(litenpu_channel_epilogue_t)                == 12, "epilogue size");
_Static_assert(offsetof(litenpu_pkg_header_t, payload_crc32)     == 60, "pkg crc32 offset");
_Static_assert(offsetof(litenpu_layer_desc_t, in_arena_off)      == 28, "layer in_arena_off");
_Static_assert(offsetof(litenpu_layer_desc_t, clamp_min)         == 52, "layer clamp_min");
_Static_assert(offsetof(litenpu_layer_desc_t, reserved0)         == 58, "layer reserved0");
_Static_assert(offsetof(litenpu_layer_desc_t, reserved5)         == 63, "layer reserved5");
_Static_assert(offsetof(litenpu_channel_epilogue_t, w_zp)        ==  9, "epilogue w_zp");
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
_Static_assert(LITENPU_DMA_OP_GATHER_ROWS                        == 3,    "dma submode gather_rows");
_Static_assert(LITENPU_NORM_AUX_CAUSAL_ROW_INC                   == (1u << 0), "norm aux causal_row_inc");
_Static_assert(LITENPU_SOFTMAX_R0_CAUSAL_MASK                    == (1u << 0), "softmax r0 causal_mask");
_Static_assert(LITENPU_GATHER_R0_WEIGHT_TABLE                    == (1u << 0), "gather r0 weight_table");
_Static_assert(LITENPU_GATHER_R0_CONST_INDICES                   == (1u << 1), "gather r0 const_indices");
_Static_assert(LITENPU_LAYER_FLAG_TRANSPOSE_B                    == (1u << 10), "flag transpose_b");
_Static_assert(LITENPU_TRANSPOSE_SUBOP_MAT2D                     == 0u, "transpose subop mat2d");
_Static_assert(LITENPU_TRANSPOSE_SUBOP_SWAP_MID                  == 1u, "transpose subop swap_mid");

/* Job scheduler table header and slot descriptor binary layout */
_Static_assert(sizeof(litenpu_job_table_t)                       == 64, "job table size");
_Static_assert(sizeof(litenpu_job_desc_t)                        == 64, "job desc size");
_Static_assert(offsetof(litenpu_job_table_t, boot_pending)       == 12, "table boot_pending");
_Static_assert(offsetof(litenpu_job_table_t, default_arena_addr) == 16, "table default_arena_addr");
_Static_assert(offsetof(litenpu_job_table_t, active_slot)        == 24, "table active_slot");
_Static_assert(offsetof(litenpu_job_table_t, active_job_id)      == 28, "table active_job_id");
_Static_assert(offsetof(litenpu_job_table_t, next_seq)           == 32, "table next_seq");
_Static_assert(offsetof(litenpu_job_table_t, completed_jobs)     == 36, "table completed_jobs");
_Static_assert(offsetof(litenpu_job_table_t, failed_jobs)        == 40, "table failed_jobs");
_Static_assert(offsetof(litenpu_job_table_t, cancelled_jobs)     == 44, "table cancelled_jobs");

_Static_assert(offsetof(litenpu_job_desc_t, job_id)              ==  0, "job job_id");
_Static_assert(offsetof(litenpu_job_desc_t, state)               ==  4, "job state");
_Static_assert(offsetof(litenpu_job_desc_t, priority)            ==  5, "job priority");
_Static_assert(offsetof(litenpu_job_desc_t, flags)               ==  6, "job flags");
_Static_assert(offsetof(litenpu_job_desc_t, submit_seq)          ==  8, "job submit_seq");
_Static_assert(offsetof(litenpu_job_desc_t, pkg_addr)            == 12, "job pkg_addr");
_Static_assert(offsetof(litenpu_job_desc_t, input_addr)          == 20, "job input_addr");
_Static_assert(offsetof(litenpu_job_desc_t, output_addr)         == 24, "job output_addr");
_Static_assert(offsetof(litenpu_job_desc_t, arena_addr)          == 28, "job arena_addr");
_Static_assert(offsetof(litenpu_job_desc_t, max_k_chunk)         == 36, "job max_k_chunk");
_Static_assert(offsetof(litenpu_job_desc_t, result_rc)           == 40, "job result_rc");
_Static_assert(offsetof(litenpu_job_desc_t, cpu_cycles)          == 44, "job cpu_cycles");
_Static_assert(offsetof(litenpu_job_desc_t, hw_cycles)           == 48, "job hw_cycles");
_Static_assert(offsetof(litenpu_job_desc_t, hw_stall_cycles)     == 56, "job hw_stall_cycles");

/* Hardware CommandRing 64-byte tile descriptor binary layout (ABI v3) */
_Static_assert(LITENPU_ABI_VERSION               == 3u,        "abi v3");
_Static_assert(LITENPU_PHYS_ADDR_BITS            == 48u,       "default 48-bit phys dma");
_Static_assert(sizeof(litenpu_tile_desc_t)       >= 64,        "sw tile desc valid");
_Static_assert(LITENPU_QUANT_REUSE_EPI           == (1u << 24), "quant reuse_epi bit");
_Static_assert(LITENPU_QUANT_SP_CACHE_RESET      == (1u << 25), "quant sp_cache_reset bit");
_Static_assert(LITENPU_QUANT_TILE_BLOCKED_IN     == (1u << 26), "quant tile_blocked_in bit");
_Static_assert(LITENPU_QUANT_REUSE_LUT           == (1u << 27), "quant reuse_lut bit");
_Static_assert(LITENPU_SPATIAL_AUX_CACHE_RESET   == (1u << 3),  "spatial aux cache_reset bit");
_Static_assert(LITENPU_LAYER_FLAG_PAD64_IN       == (1u << 12), "flag pad64_in");
_Static_assert(LITENPU_LAYER_FLAG_PAD64_OUT      == (1u << 13), "flag pad64_out");
_Static_assert(LITENPU_LAYER_FLAG_TILE_BLOCKED_IN  == (1u << 14), "flag tile_blocked_in");
_Static_assert(LITENPU_LAYER_FLAG_TILE_BLOCKED_OUT == (1u << 15), "flag tile_blocked_out");
_Static_assert(LITENPU_SPACE_RAW                 == 0,          "space raw");
_Static_assert(LITENPU_SPACE_WEIGHTS             == 1,          "space weights");
_Static_assert(LITENPU_SPACE_ARENA               == 2,          "space arena");
_Static_assert(LITENPU_SPACE_INPUT               == 3,          "space input");
_Static_assert(LITENPU_SPACE_OUTPUT              == 4,          "space output");
_Static_assert(LITENPU_SPACE_AUX_KV              == 5,          "space aux_kv");
_Static_assert(LITENPU_SPACE_LUT                 == 6,          "space lut");
_Static_assert(LITENPU_SPACE_ONCHIP              == 7,          "space onchip");
_Static_assert(LITENPU_W15_IRQ_FENCE             == (1u << 24), "w15 irq_fence bit");
_Static_assert(LITENPU_DESC_OP_TILE              == 0x0,        "w15 desc_op tile");
_Static_assert(LITENPU_DESC_OP_SET_BASE          == 0x1,        "w15 desc_op set_base");
_Static_assert(LITENPU_STATUS_DMA_TIMEOUT        == (1u << 4),  "status dma_timeout bit");
_Static_assert(sizeof(litenpu_hw_tile_desc_t)                      == 64, "hw tile desc size");
_Static_assert(offsetof(litenpu_hw_tile_desc_t, flags)             ==  0, "hw desc flags");
_Static_assert(offsetof(litenpu_hw_tile_desc_t, in_base)           ==  4, "hw desc in_base");
_Static_assert(offsetof(litenpu_hw_tile_desc_t, weight_base)       ==  8, "hw desc weight_base");
_Static_assert(offsetof(litenpu_hw_tile_desc_t, epi_base)          == 12, "hw desc epi_base");
_Static_assert(offsetof(litenpu_hw_tile_desc_t, out_base)          == 16, "hw desc out_base");
_Static_assert(offsetof(litenpu_hw_tile_desc_t, in_row_stride)     == 20, "hw desc in_row_stride");
_Static_assert(offsetof(litenpu_hw_tile_desc_t, out_row_stride)    == 24, "hw desc out_row_stride");
_Static_assert(offsetof(litenpu_hw_tile_desc_t, k_len)             == 28, "hw desc k_len");
_Static_assert(offsetof(litenpu_hw_tile_desc_t, quant_cfg)         == 32, "hw desc quant_cfg");
_Static_assert(offsetof(litenpu_hw_tile_desc_t, in2_base)          == 36, "hw desc in2_base");
_Static_assert(offsetof(litenpu_hw_tile_desc_t, in2_stride)        == 40, "hw desc in2_stride");
_Static_assert(offsetof(litenpu_hw_tile_desc_t, spatial_cfg)       == 44, "hw desc spatial_cfg");
_Static_assert(offsetof(litenpu_hw_tile_desc_t, window_cfg)        == 48, "hw desc window_cfg");
_Static_assert(offsetof(litenpu_hw_tile_desc_t, pad_zp_cfg)        == 52, "hw desc pad_zp_cfg");
_Static_assert(offsetof(litenpu_hw_tile_desc_t, tile_coord)        == 56, "hw desc tile_coord");
_Static_assert(offsetof(litenpu_hw_tile_desc_t, addr_space_cfg)    == 60, "hw desc addr_space_cfg");
_Static_assert(offsetof(litenpu_hw_tile_desc_t, desc_meta)         == 60, "hw desc desc_meta alias");

int litenpu_abi_ok(void)
{
    return (int)LITENPU_ABI_VERSION;
}
