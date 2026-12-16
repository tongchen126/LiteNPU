/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Freestanding C99 driver compatibility umbrella. Device open/BO/pool/range-sync
 * contracts live in `litenpu_bo.h`; this header also provides core CSR snapshot
 * and freestanding descriptor formatting diagnostics declarations.
 */

#ifndef LITENPU_DRV_DRIVER_H
#define LITENPU_DRV_DRIVER_H

#include "litenpu_types.h"

#include "litenpu_backend.h"
#include "litenpu_bo.h"
#include "litenpu_hw_regs.h"

#ifdef __cplusplus
extern "C" {
#endif

#ifndef LITENPU_DRV_VERSION
#define LITENPU_DRV_VERSION 0x00040000u
#endif

LITENPU_API const char *litenpu_strerror(int err_code);

/* Core CSR Snapshot & Freestanding Descriptor Formatting Diagnostics --------------------------- */

typedef struct {
    uint32_t           core_id;
    uint32_t           status;
    uint32_t           flags;
    uint32_t           perf_cycles;
    uint32_t           perf_stall_cycles;
    uint32_t           dma_timeout_cycles;
    uint32_t           irq_status;
    uint32_t           irq_enable;
    uint32_t           cmdq_status;
    litenpu_dev_addr_t cmdq_ring_base;
    uint32_t           cmdq_ring_order;
    uint32_t           cmdq_wptr;
    uint32_t           cmdq_rptr;
    uint32_t           cmdq_completed_seq;
    uint32_t           cmdq_err_idx;
    litenpu_dev_addr_t base_regs[8];
} litenpu_core_snapshot_t;

int    litenpu_diag_core_snapshot(
    litenpu_device_t        *dev,
    uint32_t                 core_id,
    litenpu_core_snapshot_t *snap_out);

size_t litenpu_diag_format_desc(
    const litenpu_hw_tile_desc_t *desc,
    char                         *buf,
    size_t                        buf_cap);

size_t litenpu_diag_format_snapshot(
    const litenpu_core_snapshot_t *snap,
    char                          *buf,
    size_t                         buf_cap);

#ifdef __cplusplus
}
#endif

#endif /* LITENPU_DRV_DRIVER_H */
