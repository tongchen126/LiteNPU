/*
 * This file is part of LiteXNN.
 *
 * Copyright (c) 2026 LiteXNN Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Freestanding C99 unified device lifecycle, 64-bit Buffer Object (`litexnn_bo_t`)
 * management, On-Chip Scratchpad bump allocator, and CSR/descriptor diagnostics.
 */

#ifndef LITEXNN_DRV_DRIVER_H
#define LITEXNN_DRV_DRIVER_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "litexnn_backend.h"
#include "litexnn_hw_regs.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Opaque Device Handle & Alignment / Anti-Conflict Helpers ------------------------------------- */

typedef struct litexnn_device litexnn_device_t;

/* Round 64-bit byte count up to a multiple of `LITEXNN_ALIGN_BYTES` (`64` bytes). */
#define LITEXNN_PAD64(bytes) \
    (((uint64_t)(bytes) + ((uint64_t)LITEXNN_ALIGN_BYTES - 1ULL)) & ~((uint64_t)LITEXNN_ALIGN_BYTES - 1ULL))

#define LITEXNN_ALIGN_UP64(val, align) \
    (((uint64_t)(val) + ((uint64_t)(align) - 1ULL)) & ~((uint64_t)(align) - 1ULL))

/* Compute DDR anti-bank-conflict physical row stride (`>= 1024B` and `% 512 == 0` -> `+64B`). */
static inline uint64_t litexnn_anti_conflict_stride64(uint64_t row_bytes)
{
    if (row_bytes >= (uint64_t)LITEXNN_PAD64_MIN_STRIDE &&
        (row_bytes % (uint64_t)LITEXNN_PAD64_CONFLICT_MOD) == 0ULL) {
        return LITEXNN_PAD64(row_bytes) + (uint64_t)LITEXNN_PAD64_EXTRA_BYTES;
    }
    return row_bytes;
}

/* Logical Buffer Object Partitions (1:1 with `AddrSpaceID 0..7`, plus `CMDQ_RING`) ------------- */

typedef enum {
    LITEXNN_BO_RAW       = 0, /* `LITEXNN_SPACE_RAW`     (`0`) */
    LITEXNN_BO_WEIGHTS   = 1, /* `LITEXNN_SPACE_WEIGHTS` (`1`) */
    LITEXNN_BO_ARENA     = 2, /* `LITEXNN_SPACE_ARENA`   (`2`) */
    LITEXNN_BO_INPUT     = 3, /* `LITEXNN_SPACE_INPUT`   (`3`) */
    LITEXNN_BO_OUTPUT    = 4, /* `LITEXNN_SPACE_OUTPUT`  (`4`) */
    LITEXNN_BO_AUX_KV    = 5, /* `LITEXNN_SPACE_AUX_KV`  (`5`) */
    LITEXNN_BO_LUT       = 6, /* `LITEXNN_SPACE_LUT`     (`6`) */
    LITEXNN_BO_ONCHIP    = 7, /* `LITEXNN_SPACE_ONCHIP`  (`7`, on-chip BRAM scratchpad) */
    LITEXNN_BO_CMDQ_RING = 8  /* Circular `CommandRing v2` 64B descriptor buffer (`SPACE_RAW`) */
} litexnn_bo_partition_t;

/*
 * 64-bit Buffer Object metadata slot (`litexnn_bo_t`).
 * Exposed transparently so bare-metal callers can declare static `litexnn_bo_t` arrays in `.bss`
 * and pass them via `litexnn_pool_cfg_t.bo_slots` with zero `malloc`.
 */
typedef struct litexnn_bo {
    litexnn_dev_addr_t dev_addr;    /* 64-bit physical DMA byte address (or on-chip byte offset `[0..onchip_bytes)`) */
    uint64_t           size_bytes;  /* 64-bit logical buffer size in bytes */
    uint64_t           alloc_bytes; /* 64-bit padded backing allocation size in bytes */
    uint64_t           sub_offset;  /* 64-bit byte offset from root parent BO (`0` for root BO; supports >4GB!) */
    void              *host_ptr;    /* CPU virtual pointer (shared DRAM or host staging buffer; NULL for remote ONCHIP) */
    struct litexnn_bo *parent;      /* Root BO pointer when `is_subview != 0`, else NULL */
    uint32_t           ref_count;   /* Active subview reference count on root BO (`1` when allocated) */
    uint32_t           owner_core;  /* Target `core_id` for `LITEXNN_BO_ONCHIP` (`0` for global DRAM/VRAM) */
    uint16_t           slot_index;  /* Index in device BO metadata pool */
    uint8_t            partition;   /* `litexnn_bo_partition_t` */
    uint8_t            space_id;    /* Hardware `litexnn_addr_space_id_t` (`0..7`) */
    uint8_t            is_subview;  /* `1` if sliced from `parent` via `litexnn_bo_subview` */
    uint8_t            in_use;      /* `1` while slot is active */
    uint8_t            reserved[2];
} litexnn_bo_t;

/* Device Open Configuration (`litexnn_device_cfg_t`) ------------------------------------------- */

typedef struct {
    uint8_t            cmdq_ring_order;      /* `0` = `LITEXNN_CMDQ_DEFAULT_RING_ORDER` (`10` -> 1024 descs) */
    bool               enable_irqs;          /* Enable `IRQ_FENCE_DONE | IRQ_ERR_HALT` & `ops->wait_irq` */
    bool               override_dma_timeout; /* When true, program `REG_DMA_TIMEOUT_CYCLES` to `dma_timeout_cycles` */
    uint32_t           dma_timeout_cycles;   /* Custom DMA stall watchdog cycles (`0` = disable hardware watchdog) */
    uint32_t           default_timeout_ms;   /* Default scheduler/fence wait timeout in milliseconds (`0` = 5000 ms) */
    const void        *backend_cfg;          /* Optional backend-specific open parameters passed to `ops->open` */
    litexnn_pool_cfg_t pools;                /* Optional static zero-malloc metadata & ring pools */
} litexnn_device_cfg_t;

void litexnn_device_cfg_init_default(litexnn_device_cfg_t *cfg);

/* Unified Device Open / Close / Core Discovery & Soft Reset ------------------------------------ */

int  litexnn_open_uri(
    const char                 *uri,
    const litexnn_device_cfg_t *cfg,
    litexnn_device_t          **dev_out);

int  litexnn_open_with_backend(
    const litexnn_backend_ops_t *ops,
    void                        *bctx,
    bool                         take_ownership,
    const litexnn_device_cfg_t  *cfg,
    litexnn_device_t           **dev_out);

void litexnn_close(litexnn_device_t *dev);

uint32_t litexnn_get_num_cores(const litexnn_device_t *dev);

int  litexnn_get_core_caps(
    const litexnn_device_t *dev,
    uint32_t                core_id,
    litexnn_core_caps_t    *caps_out);

int  litexnn_soft_reset_core(litexnn_device_t *dev, uint32_t core_id);

/* 64-Bit Buffer Object (`litexnn_bo_t`) Allocation, Subview Slicing & Sync API ----------------- */

int  litexnn_bo_alloc(
    litexnn_device_t      *dev,
    litexnn_bo_partition_t partition,
    uint64_t               size_bytes,
    litexnn_bo_t         **bo_out);

int  litexnn_bo_alloc_aligned(
    litexnn_device_t      *dev,
    litexnn_bo_partition_t partition,
    uint64_t               size_bytes,
    uint64_t               align_bytes,
    litexnn_bo_t         **bo_out);

/*
 * Create a 64-bit zero-copy sub-buffer view `[offset_bytes, offset_bytes + size_bytes)` inside `parent`.
 * Supports `offset_bytes > 4 GiB` (`uint64_t`) and enforces `LITEXNN_ALIGN_BYTES` (`64B`) offset alignment.
 */
int  litexnn_bo_subview(
    litexnn_device_t *dev,
    litexnn_bo_t     *parent,
    uint64_t          offset_bytes,
    uint64_t          size_bytes,
    litexnn_bo_t    **sub_bo_out);

int  litexnn_bo_free(litexnn_device_t *dev, litexnn_bo_t *bo);

int  litexnn_bo_sync(litexnn_device_t *dev, litexnn_bo_t *bo, uint32_t dir);

int  litexnn_bo_sync_range(
    litexnn_device_t *dev,
    litexnn_bo_t     *bo,
    uint64_t          offset_bytes,
    uint64_t          size_bytes,
    uint32_t          dir);

static inline void *litexnn_bo_host_ptr(const litexnn_bo_t *bo)
{
    return (bo != NULL) ? bo->host_ptr : NULL;
}

static inline litexnn_dev_addr_t litexnn_bo_dev_addr(const litexnn_bo_t *bo)
{
    return (bo != NULL) ? bo->dev_addr : LITEXNN_DEV_ADDR_INVALID;
}

static inline uint64_t litexnn_bo_size(const litexnn_bo_t *bo)
{
    return (bo != NULL) ? bo->size_bytes : 0ULL;
}

static inline uint64_t litexnn_bo_sub_offset(const litexnn_bo_t *bo)
{
    return (bo != NULL) ? bo->sub_offset : 0ULL;
}

static inline litexnn_bo_partition_t litexnn_bo_partition(const litexnn_bo_t *bo)
{
    return (bo != NULL) ? (litexnn_bo_partition_t)bo->partition : LITEXNN_BO_RAW;
}

static inline uint8_t litexnn_bo_space_id(const litexnn_bo_t *bo)
{
    return (bo != NULL) ? bo->space_id : (uint8_t)LITEXNN_SPACE_RAW;
}

/* On-Chip Block RAM Scratchpad (`AddrSpaceID = 7`) Bump Allocator ------------------------------ */

int      litexnn_onchip_alloc(
    litexnn_device_t *dev,
    uint32_t          core_id,
    uint64_t          size_bytes,
    litexnn_bo_t    **bo_out);

int      litexnn_onchip_reset(litexnn_device_t *dev, uint32_t core_id);

uint64_t litexnn_onchip_avail_bytes(const litexnn_device_t *dev, uint32_t core_id);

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
    litexnn_dev_addr_t cmdq_ring_base;
    uint32_t           cmdq_ring_order;
    uint32_t           cmdq_wptr;
    uint32_t           cmdq_rptr;
    uint32_t           cmdq_completed_seq;
    uint32_t           cmdq_err_idx;
    litexnn_dev_addr_t base_regs[8];
} litexnn_core_snapshot_t;

int    litexnn_diag_core_snapshot(
    litexnn_device_t        *dev,
    uint32_t                 core_id,
    litexnn_core_snapshot_t *snap_out);

size_t litexnn_diag_format_desc(
    const litexnn_hw_tile_desc_t *desc,
    char                         *buf,
    size_t                        buf_cap);

size_t litexnn_diag_format_snapshot(
    const litexnn_core_snapshot_t *snap,
    char                          *buf,
    size_t                         buf_cap);

#ifdef __cplusplus
}
#endif

#endif /* LITEXNN_DRV_DRIVER_H */
