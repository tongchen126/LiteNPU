/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Private cross-file helpers shared between `driver/common/litenpu_cmd_builder.c`
 * and its command-builder sibling modules. Not part of the public driver API.
 */

#ifndef LITENPU_DRV_CMD_BUILDER_INTERNAL_H
#define LITENPU_DRV_CMD_BUILDER_INTERNAL_H

#include "litenpu_cmd_builder.h"

#define LITENPU_CMD_MAX_STREAM_ROWS 32768u
#define LITENPU_CMD_MAX_NORM_BYTES  LITENPU_DEFAULT_NORM_MAX_ROW_BYTES

typedef struct {
    litenpu_ptr_ref_t ref;
    uint64_t          span;
} cmdb_operand_t;

uint32_t cmdb_cap_tm(const litenpu_cmd_builder_t *b);
uint32_t cmdb_cap_tk(const litenpu_cmd_builder_t *b);
uint32_t cmdb_cap_dma_bytes(const litenpu_cmd_builder_t *b);
uint32_t cmdb_align_up_u32(uint32_t val, uint32_t align);
uint8_t  cmdb_pack_clamp_byte(int32_t val, litenpu_dtype_t dt);
bool     cmdb_is_8bit_dtype(litenpu_dtype_t dt);
litenpu_ptr_ref_t cmdb_ptr_add(litenpu_ptr_ref_t base, uint64_t off);
int      cmdb_fail(litenpu_cmd_builder_t *b, int rc);
void     cmdb_record_features(litenpu_cmd_builder_t *b, uint32_t feats);

int cmdb_append_desc(
    litenpu_cmd_builder_t        *b,
    const litenpu_hw_tile_desc_t *desc,
    uint32_t                     *desc_index_out);

int cmdb_prepare_window_and_relocate(
    litenpu_cmd_builder_t *b,
    const cmdb_operand_t  *ops,
    size_t                 num_ops,
    uint32_t              *rel_offsets_out);

#endif /* LITENPU_DRV_CMD_BUILDER_INTERNAL_H */
