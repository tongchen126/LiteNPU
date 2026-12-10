/*
 * This file is part of LiteXNN.
 *
 * Copyright (c) 2026 LiteXNN Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Freestanding, thread-safe, per-core ABI v3 `HWTileDesc` tile math executor
 * for `backend_mock.c` (0-ULP bit-exact with RTL and `litexnn_hal_sw.c`).
 */

#ifndef LITEXNN_MOCK_TILE_EXEC_H
#define LITEXNN_MOCK_TILE_EXEC_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "litexnn_backend.h"
#include "litexnn_hw_regs.h"

#ifdef __cplusplus
extern "C" {
#endif

#define LITEXNN_MOCK_MAX_TILE_DIM  64u
#define LITEXNN_MOCK_EPI_BUF_BYTES (LITEXNN_MOCK_MAX_TILE_DIM * LITEXNN_CHANNEL_EPILOGUE_BYTES)

typedef struct {
    int32_t  acc[LITEXNN_MOCK_MAX_TILE_DIM][LITEXNN_MOCK_MAX_TILE_DIM];
    int32_t  row_sum_x[LITEXNN_MOCK_MAX_TILE_DIM];
    int32_t  col_sum_b[LITEXNN_MOCK_MAX_TILE_DIM];
    uint64_t cached_epi_tag;
    bool     epi_valid;
    uint8_t  epi_bmm_sc;
    uint8_t  epi_pw_mode;
    uint8_t  epi_buf[LITEXNN_MOCK_EPI_BUF_BYTES];
    uint64_t cached_lut_tag;
    bool     lut_valid;
    uint8_t  lut_buf[LITEXNN_LUT_BYTES];
} litexnn_mock_tile_state_t;

typedef void *(*litexnn_mock_resolve_fn)(
    void     *ctx,
    uint32_t  core_id,
    uint8_t   space_id,
    uint32_t  offset32,
    uint64_t  access_bytes,
    bool      is_write,
    uint32_t *err_status_out);

void litexnn_mock_tile_state_reset(litexnn_mock_tile_state_t *st, bool invalidate_only);

int litexnn_mock_exec_tile_desc(
    litexnn_mock_tile_state_t    *st,
    const litexnn_core_caps_t    *caps,
    uint32_t                      core_id,
    const litexnn_hw_tile_desc_t *hwd,
    litexnn_mock_resolve_fn       resolve_fn,
    void                         *resolve_ctx,
    uint32_t                     *hw_err_mask_out,
    uint32_t                     *cycles_out);

#ifdef __cplusplus
}
#endif

#endif /* LITEXNN_MOCK_TILE_EXEC_H */
