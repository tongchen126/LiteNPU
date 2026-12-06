/*
 * This file is part of LiteXNN.
 *
 * Copyright (c) 2026 LiteXNN Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Compile-time C11 struct size and byte-offset ABI check against litexnn_abi.h.
 */

#include <stddef.h>

#include "litexnn_abi.h"

/* Package, layer, and channel epilogue binary layout */
_Static_assert(sizeof(litexnn_pkg_header_t)                      == 64, "pkg header size");
_Static_assert(sizeof(litexnn_layer_desc_t)                      == 64, "layer desc size");
_Static_assert(sizeof(litexnn_channel_epilogue_t)                == 12, "epilogue size");
_Static_assert(offsetof(litexnn_pkg_header_t, payload_crc32)     == 60, "pkg crc32 offset");
_Static_assert(offsetof(litexnn_layer_desc_t, in_arena_off)      == 28, "layer in_arena_off");
_Static_assert(offsetof(litexnn_layer_desc_t, clamp_min)         == 52, "layer clamp_min");
_Static_assert(offsetof(litexnn_layer_desc_t, reserved0)         == 58, "layer reserved0");
_Static_assert(offsetof(litexnn_layer_desc_t, reserved5)         == 63, "layer reserved5");
_Static_assert(offsetof(litexnn_channel_epilogue_t, w_zp)        ==  9, "epilogue w_zp");
_Static_assert(LITEXNN_FEAT_CNN                                  ==  3u, "feat cnn mask");
_Static_assert(LITEXNN_FEAT_TRANSFORMER                          ==  4u, "feat transformer mask");
_Static_assert(LITEXNN_FEAT_SEQ_TF                               ==  5u, "feat seq_tf mask");
_Static_assert(LITEXNN_FEAT_VIT                                  ==  7u, "feat vit mask");
_Static_assert(LITEXNN_FEAT_FULL                                 == 15u, "feat full mask");
_Static_assert(LITEXNN_OP_BATCHED_MATMUL                         == 0x05, "op batched_matmul");
_Static_assert(LITEXNN_OP_SOFTMAX                                == 0x18, "op softmax");
_Static_assert(LITEXNN_OP_TRANSPOSE_2D                           == 0x1F, "op transpose_2d");
_Static_assert(LITEXNN_OP_LAYERNORM                              == 0x20, "op layernorm");
_Static_assert(LITEXNN_OP_RMSNORM                                == 0x21, "op rmsnorm");
_Static_assert(LITEXNN_LAYER_FLAG_TRANSPOSE_B                    == (1u << 10), "flag transpose_b");
_Static_assert(LITEXNN_TRANSPOSE_SUBOP_MAT2D                     == 0u, "transpose subop mat2d");
_Static_assert(LITEXNN_TRANSPOSE_SUBOP_SWAP_MID                  == 1u, "transpose subop swap_mid");

/* Job scheduler table header and slot descriptor binary layout */
_Static_assert(sizeof(litexnn_job_table_t)                       == 64, "job table size");
_Static_assert(sizeof(litexnn_job_desc_t)                        == 64, "job desc size");
_Static_assert(offsetof(litexnn_job_table_t, boot_pending)       == 12, "table boot_pending");
_Static_assert(offsetof(litexnn_job_table_t, default_arena_addr) == 16, "table default_arena_addr");
_Static_assert(offsetof(litexnn_job_table_t, active_slot)        == 24, "table active_slot");
_Static_assert(offsetof(litexnn_job_table_t, active_job_id)      == 28, "table active_job_id");
_Static_assert(offsetof(litexnn_job_table_t, next_seq)           == 32, "table next_seq");
_Static_assert(offsetof(litexnn_job_table_t, completed_jobs)     == 36, "table completed_jobs");
_Static_assert(offsetof(litexnn_job_table_t, failed_jobs)        == 40, "table failed_jobs");
_Static_assert(offsetof(litexnn_job_table_t, cancelled_jobs)     == 44, "table cancelled_jobs");

_Static_assert(offsetof(litexnn_job_desc_t, job_id)              ==  0, "job job_id");
_Static_assert(offsetof(litexnn_job_desc_t, state)               ==  4, "job state");
_Static_assert(offsetof(litexnn_job_desc_t, priority)            ==  5, "job priority");
_Static_assert(offsetof(litexnn_job_desc_t, flags)               ==  6, "job flags");
_Static_assert(offsetof(litexnn_job_desc_t, submit_seq)          ==  8, "job submit_seq");
_Static_assert(offsetof(litexnn_job_desc_t, pkg_addr)            == 12, "job pkg_addr");
_Static_assert(offsetof(litexnn_job_desc_t, input_addr)          == 20, "job input_addr");
_Static_assert(offsetof(litexnn_job_desc_t, output_addr)         == 24, "job output_addr");
_Static_assert(offsetof(litexnn_job_desc_t, arena_addr)          == 28, "job arena_addr");
_Static_assert(offsetof(litexnn_job_desc_t, max_k_chunk)         == 36, "job max_k_chunk");
_Static_assert(offsetof(litexnn_job_desc_t, result_rc)           == 40, "job result_rc");
_Static_assert(offsetof(litexnn_job_desc_t, cpu_cycles)          == 44, "job cpu_cycles");
_Static_assert(offsetof(litexnn_job_desc_t, hw_cycles)           == 48, "job hw_cycles");
_Static_assert(offsetof(litexnn_job_desc_t, hw_stall_cycles)     == 56, "job hw_stall_cycles");

int litexnn_abi_ok(void)
{
    return (int)LITEXNN_ABI_VERSION;
}
