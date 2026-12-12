/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Freestanding C99 unified device lifecycle, 64-bit Buffer Object (`litenpu_bo_t`)
 * management, On-Chip Scratchpad bump allocator, and CSR/descriptor diagnostics.
 */

#ifndef LITENPU_DRV_DRIVER_H
#define LITENPU_DRV_DRIVER_H

#include "litenpu_types.h"

#include "litenpu_backend.h"
#include "litenpu_hw_regs.h"

#ifdef __cplusplus
extern "C" {
#endif

#ifndef LITENPU_DRV_VERSION
#define LITENPU_DRV_VERSION 0x00040000u
#endif

/* Opaque Device Handle & Alignment / Anti-Conflict Helpers ------------------------------------- */

typedef struct litenpu_device litenpu_device_t;

/* Round 64-bit byte count up to a multiple of `LITENPU_ALIGN_BYTES` (`64` bytes). */
#define LITENPU_PAD64(bytes) \
    (((uint64_t)(bytes) + ((uint64_t)LITENPU_ALIGN_BYTES - 1ULL)) & ~((uint64_t)LITENPU_ALIGN_BYTES - 1ULL))

#define LITENPU_ALIGN_UP64(val, align) \
    (((uint64_t)(val) + ((uint64_t)(align) - 1ULL)) & ~((uint64_t)(align) - 1ULL))

/* Compute DDR anti-bank-conflict physical row stride (`>= 1024B` and `% 512 == 0` -> `+64B`). */
static inline uint64_t litenpu_anti_conflict_stride64(uint64_t row_bytes)
{
    if (row_bytes >= (uint64_t)LITENPU_PAD64_MIN_STRIDE &&
        (row_bytes % (uint64_t)LITENPU_PAD64_CONFLICT_MOD) == 0ULL) {
        return LITENPU_PAD64(row_bytes) + (uint64_t)LITENPU_PAD64_EXTRA_BYTES;
    }
    return row_bytes;
}

/* Logical Buffer Object Partitions (1:1 with `AddrSpaceID 0..7`, plus `CMDQ_RING`) ------------- */

typedef enum {
    LITENPU_BO_RAW       = 0, /* `LITENPU_SPACE_RAW`     (`0`) */
    LITENPU_BO_WEIGHTS   = 1, /* `LITENPU_SPACE_WEIGHTS` (`1`) */
    LITENPU_BO_ARENA     = 2, /* `LITENPU_SPACE_ARENA`   (`2`) */
    LITENPU_BO_INPUT     = 3, /* `LITENPU_SPACE_INPUT`   (`3`) */
    LITENPU_BO_OUTPUT    = 4, /* `LITENPU_SPACE_OUTPUT`  (`4`) */
    LITENPU_BO_AUX_KV    = 5, /* `LITENPU_SPACE_AUX_KV`  (`5`) */
    LITENPU_BO_LUT       = 6, /* `LITENPU_SPACE_LUT`     (`6`) */
    LITENPU_BO_ONCHIP    = 7, /* `LITENPU_SPACE_ONCHIP`  (`7`, on-chip BRAM scratchpad) */
    LITENPU_BO_CMDQ_RING = 8  /* Circular `CommandRing v2` 64B descriptor buffer (`SPACE_RAW`) */
} litenpu_bo_partition_t;

typedef litenpu_bo_partition_t litenpu_mem_partition_t;

/*
 * 64-bit Buffer Object metadata slot (`litenpu_bo_t`).
 * Exposed transparently so bare-metal callers can declare static `litenpu_bo_t` arrays in `.bss`
 * and pass them via `litenpu_pool_cfg_t.bo_slots` with zero `malloc`.
 */
typedef struct litenpu_bo {
    litenpu_dev_addr_t dev_addr;    /* 64-bit physical DMA byte address (or on-chip byte offset `[0..onchip_bytes)`) */
    uint64_t           size_bytes;  /* 64-bit logical buffer size in bytes */
    uint64_t           alloc_bytes; /* 64-bit padded backing allocation size in bytes */
    uint64_t           sub_offset;  /* 64-bit byte offset from root parent BO (`0` for root BO; supports >4GB!) */
    void              *host_ptr;    /* CPU virtual pointer (shared DRAM or host staging buffer; NULL for remote ONCHIP) */
    struct litenpu_bo *parent;      /* Root BO pointer when `is_subview != 0`, else NULL */
    uint32_t           ref_count;   /* Active subview reference count on root BO (`1` when allocated) */
    uint32_t           owner_core;  /* Target `core_id` for `LITENPU_BO_ONCHIP` (`0` for global DRAM/VRAM) */
    uint16_t           slot_index;  /* Index in device BO metadata pool */
    uint8_t            partition;   /* `litenpu_bo_partition_t` */
    uint8_t            space_id;    /* Hardware `litenpu_addr_space_id_t` (`0..7`) */
    uint8_t            is_subview;  /* `1` if sliced from `parent` via `litenpu_bo_subview` */
    uint8_t            in_use;      /* `1` while slot is active */
    uint8_t            is_imported; /* `1` if external zero-copy BO via `litenpu_bo_import_external` */
    uint8_t            reserved;
} litenpu_bo_t;

/* Device Open Configuration (`litenpu_device_cfg_t`) ------------------------------------------- */

typedef struct {
    uint8_t                  cmdq_ring_order;        /* `0` = `LITENPU_CMDQ_DEFAULT_RING_ORDER` (`10` -> 1024 descs) */
    bool                     enable_irqs;            /* Enable `IRQ_FENCE_DONE | IRQ_ERR_HALT` & `ops->wait_irq` */
    bool                     override_dma_timeout;   /* When true, program `REG_DMA_TIMEOUT_CYCLES` to `dma_timeout_cycles` */
    uint32_t                 dma_timeout_cycles;     /* Custom DMA stall watchdog cycles (`0` = disable hardware watchdog) */
    uint32_t                 default_timeout_ms;     /* Default scheduler/fence wait timeout in milliseconds (`0` = 5000 ms) */
    uint32_t                 watchdog_stall_ms;      /* Progress-based watchdog stall threshold ms (`0` = use wait timeout_ms) */
    uint32_t                 max_inflight_dma_cores; /* Bandwidth cap: max concurrent active DMA cores (`0` = unlimited) */
    const void              *backend_cfg;            /* Optional backend-specific open parameters passed to `ops->open` */
    litenpu_pool_cfg_t       pools;                  /* Optional static zero-malloc metadata & ring pools */
    litenpu_platform_hooks_t platform_hooks;         /* Optional OS allocator/mutex hooks (auto-populated on Linux) */
} litenpu_device_cfg_t;

typedef struct {
    uint32_t abi_version;
    uint32_t drv_version;
    uint32_t num_cores;
    uint32_t tile_m;
    uint32_t tile_n;
    uint32_t tile_k;
    uint32_t simd_k;
    uint32_t lanes_n;
    uint32_t dma_bytes;
    uint32_t feature_mask;
    uint32_t feature_mask_any;
    uint32_t dtype_mask;
    uint8_t  mem_is_device_local;
    uint8_t  phys_addr_bits;
    uint8_t  reserved[6];
    uint64_t mem_total_bytes;
    uint64_t mem_free_bytes;
    uint64_t onchip_total_bytes;
    char     name[32];
} litenpu_device_info_t;

typedef struct {
    uint32_t num_cores;
    uint32_t watchdog_resets;
    uint64_t submitted_jobs;
    uint64_t completed_jobs;
    uint64_t failed_jobs;
    uint32_t active_jobs;
    uint32_t peak_qdepth;
    uint64_t total_hw_cycles;
    uint64_t total_stall_cycles;
    uint64_t per_core_completed[LITENPU_MAX_CORES];
} litenpu_device_stats_t;

LITENPU_API void litenpu_device_cfg_init_default(litenpu_device_cfg_t *cfg);

/* Unified Device Open / Close / Core Discovery & Soft Reset ------------------------------------ */

LITENPU_API int  litenpu_open(
    const char                 *uri,
    const litenpu_device_cfg_t *cfg,
    litenpu_device_t          **dev_out);

LITENPU_API int  litenpu_open_uri(
    const char                 *uri,
    const litenpu_device_cfg_t *cfg,
    litenpu_device_t          **dev_out);

int  litenpu_open_with_backend(
    const litenpu_backend_ops_t *ops,
    void                        *bctx,
    bool                         take_ownership,
    const litenpu_device_cfg_t  *cfg,
    litenpu_device_t           **dev_out);

LITENPU_API void litenpu_close(litenpu_device_t *dev);

LITENPU_API uint32_t litenpu_get_num_cores(const litenpu_device_t *dev);

int  litenpu_get_core_caps(
    const litenpu_device_t *dev,
    uint32_t                core_id,
    litenpu_core_caps_t    *caps_out);

int  litenpu_soft_reset_core(litenpu_device_t *dev, uint32_t core_id);

LITENPU_API int  litenpu_get_device_info(litenpu_device_t *dev, litenpu_device_info_t *info_out);
LITENPU_API int  litenpu_get_device_stats(litenpu_device_t *dev, litenpu_device_stats_t *stats_out);
int  litenpu_device_reset(litenpu_device_t *dev);

/* 64-Bit Buffer Object (`litenpu_bo_t`) Allocation, Subview Slicing & Sync API ----------------- */

LITENPU_API int  litenpu_bo_alloc(
    litenpu_device_t      *dev,
    litenpu_bo_partition_t partition,
    uint64_t               size_bytes,
    litenpu_bo_t         **bo_out);

int  litenpu_bo_alloc_aligned(
    litenpu_device_t      *dev,
    litenpu_bo_partition_t partition,
    uint64_t               size_bytes,
    uint64_t               align_bytes,
    litenpu_bo_t         **bo_out);

/*
 * Create a 64-bit zero-copy sub-buffer view `[offset_bytes, offset_bytes + size_bytes)` inside `parent`.
 * Supports `offset_bytes > 4 GiB` (`uint64_t`) and enforces `LITENPU_ALIGN_BYTES` (`64B`) offset alignment.
 */
int  litenpu_bo_subview(
    litenpu_device_t *dev,
    litenpu_bo_t     *parent,
    uint64_t          offset_bytes,
    uint64_t          size_bytes,
    litenpu_bo_t    **sub_bo_out);

/*
 * Wrap an externally allocated zero-copy DMA buffer (`dev_addr`, optional `host_ptr`) as a root BO.
 * Supports `litenpu_bo_subview` and `litenpu_bo_sync*`; `litenpu_bo_free` releases metadata only.
 */
int  litenpu_bo_import_external(
    litenpu_device_t      *dev,
    litenpu_bo_partition_t partition,
    litenpu_dev_addr_t     dev_addr,
    void                  *host_ptr,
    uint64_t               size_bytes,
    litenpu_bo_t         **bo_out);

LITENPU_API const char *litenpu_strerror(int err_code);

LITENPU_API int  litenpu_bo_free(litenpu_device_t *dev, litenpu_bo_t *bo);

LITENPU_API int  litenpu_bo_sync(litenpu_device_t *dev, litenpu_bo_t *bo, uint32_t dir);

LITENPU_API int  litenpu_bo_sync_range(
    litenpu_device_t *dev,
    litenpu_bo_t     *bo,
    uint64_t          offset_bytes,
    uint64_t          size_bytes,
    uint32_t          dir);

LITENPU_API void    *litenpu_bo_host_ptr(const litenpu_bo_t *bo);

static inline litenpu_dev_addr_t litenpu_bo_dev_addr(const litenpu_bo_t *bo)
{
    return (bo != NULL) ? bo->dev_addr : LITENPU_DEV_ADDR_INVALID;
}

LITENPU_API uint64_t litenpu_bo_size(const litenpu_bo_t *bo);

static inline uint64_t litenpu_bo_sub_offset(const litenpu_bo_t *bo)
{
    return (bo != NULL) ? bo->sub_offset : 0ULL;
}

static inline litenpu_bo_partition_t litenpu_bo_partition(const litenpu_bo_t *bo)
{
    return (bo != NULL) ? (litenpu_bo_partition_t)bo->partition : LITENPU_BO_RAW;
}

static inline uint8_t litenpu_bo_space_id(const litenpu_bo_t *bo)
{
    return (bo != NULL) ? bo->space_id : (uint8_t)LITENPU_SPACE_RAW;
}

/* On-Chip Block RAM Scratchpad (`AddrSpaceID = 7`) Bump Allocator ------------------------------ */

int      litenpu_onchip_alloc(
    litenpu_device_t *dev,
    uint32_t          core_id,
    uint64_t          size_bytes,
    litenpu_bo_t    **bo_out);

int      litenpu_onchip_reset(litenpu_device_t *dev, uint32_t core_id);

uint64_t litenpu_onchip_avail_bytes(const litenpu_device_t *dev, uint32_t core_id);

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
