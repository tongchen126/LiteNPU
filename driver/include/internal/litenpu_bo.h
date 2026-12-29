/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Freestanding C99 device open contract, 64-bit Buffer Object (`litenpu_bo_t`)
 * partitions/subviews/import/sync API, alignment helpers, and On-Chip Scratchpad
 * bump allocator declarations.
 *
 * Included by `litenpu_driver.h` as a compatibility umbrella.
 */

#ifndef LITENPU_DRV_BO_H
#define LITENPU_DRV_BO_H

#include "litenpu_types.h"

#include "litenpu_pool.h"
#include "litenpu_backend.h"
#include "litenpu_hw_regs.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Hardware Information Record (Internal Mirror of Public `litenpu_hw_info.h`, 176B) ------------- */

#ifndef LITENPU_HW_INFO_ABI_VERSION
#define LITENPU_HW_INFO_ABI_VERSION           1u
#endif
#ifndef LITENPU_HW_INFO_FLAG_CLOCKS_VALID
#define LITENPU_HW_INFO_FLAG_CLOCKS_VALID     (1u << 0)
#define LITENPU_HW_INFO_FLAG_MONOTONIC_TELEMETRY (1u << 1)
#define LITENPU_HW_INFO_FLAG_CLOCK_DOMAIN_ASYNC  (1u << 2)
#define LITENPU_HW_INFO_FLAG_CONFIG_ID_VALID  (1u << 3)
#define LITENPU_HW_INFO_FLAG_MASK             0x0Fu
#endif
#ifndef LITENPU_HW_INFO_T_DEFINED
#define LITENPU_HW_INFO_T_DEFINED
typedef struct {
    uint32_t abi_version;
    uint32_t struct_size;
    uint32_t info_flags;
    uint32_t num_cores;
    uint32_t hw_abi_version;
    uint32_t drv_version;
    uint32_t tile_m;
    uint32_t tile_n;
    uint32_t tile_k;
    uint32_t simd_k;
    uint32_t lanes_n;
    uint32_t dma_bytes;
    uint32_t feature_mask;
    uint32_t feature_mask_any;
    uint32_t dtype_mask;
    uint32_t cmdq_fifo_depth;
    uint32_t max_ring_order;
    uint32_t mem_is_device_local;
    uint32_t phys_addr_bits;
    uint32_t hw_config_id;
    uint32_t reserved0[2];
    uint64_t sys_clk_hz;
    uint64_t npu_clk_hz;
    uint64_t vram_bytes;
    uint64_t onchip_per_core_bytes;
    uint64_t onchip_total_bytes;
    uint64_t mem_total_bytes;
    uint64_t reserved[5];
} litenpu_hw_info_t;
#endif

/* Public/internal mirror layout parity (must match `driver/include/litenpu_hw_info.h` exactly). */
LITENPU_STATIC_ASSERT(sizeof(litenpu_hw_info_t) == 176u, hw_info_size_176);
LITENPU_STATIC_ASSERT(offsetof(litenpu_hw_info_t, abi_version) == 0u, hw_info_off_abi_version);
LITENPU_STATIC_ASSERT(offsetof(litenpu_hw_info_t, struct_size) == 4u, hw_info_off_struct_size);
LITENPU_STATIC_ASSERT(offsetof(litenpu_hw_info_t, info_flags) == 8u, hw_info_off_info_flags);
LITENPU_STATIC_ASSERT(offsetof(litenpu_hw_info_t, num_cores) == 12u, hw_info_off_num_cores);
LITENPU_STATIC_ASSERT(offsetof(litenpu_hw_info_t, hw_abi_version) == 16u, hw_info_off_hw_abi_version);
LITENPU_STATIC_ASSERT(offsetof(litenpu_hw_info_t, drv_version) == 20u, hw_info_off_drv_version);
LITENPU_STATIC_ASSERT(offsetof(litenpu_hw_info_t, tile_m) == 24u, hw_info_off_tile_m);
LITENPU_STATIC_ASSERT(offsetof(litenpu_hw_info_t, tile_n) == 28u, hw_info_off_tile_n);
LITENPU_STATIC_ASSERT(offsetof(litenpu_hw_info_t, tile_k) == 32u, hw_info_off_tile_k);
LITENPU_STATIC_ASSERT(offsetof(litenpu_hw_info_t, simd_k) == 36u, hw_info_off_simd_k);
LITENPU_STATIC_ASSERT(offsetof(litenpu_hw_info_t, lanes_n) == 40u, hw_info_off_lanes_n);
LITENPU_STATIC_ASSERT(offsetof(litenpu_hw_info_t, dma_bytes) == 44u, hw_info_off_dma_bytes);
LITENPU_STATIC_ASSERT(offsetof(litenpu_hw_info_t, feature_mask) == 48u, hw_info_off_feature_mask);
LITENPU_STATIC_ASSERT(offsetof(litenpu_hw_info_t, feature_mask_any) == 52u, hw_info_off_feature_mask_any);
LITENPU_STATIC_ASSERT(offsetof(litenpu_hw_info_t, dtype_mask) == 56u, hw_info_off_dtype_mask);
LITENPU_STATIC_ASSERT(offsetof(litenpu_hw_info_t, cmdq_fifo_depth) == 60u, hw_info_off_cmdq_fifo_depth);
LITENPU_STATIC_ASSERT(offsetof(litenpu_hw_info_t, max_ring_order) == 64u, hw_info_off_max_ring_order);
LITENPU_STATIC_ASSERT(offsetof(litenpu_hw_info_t, mem_is_device_local) == 68u, hw_info_off_mem_is_device_local);
LITENPU_STATIC_ASSERT(offsetof(litenpu_hw_info_t, phys_addr_bits) == 72u, hw_info_off_phys_addr_bits);
LITENPU_STATIC_ASSERT(offsetof(litenpu_hw_info_t, hw_config_id) == 76u, hw_info_off_hw_config_id);
LITENPU_STATIC_ASSERT(offsetof(litenpu_hw_info_t, reserved0) == 80u, hw_info_off_reserved0);
LITENPU_STATIC_ASSERT(offsetof(litenpu_hw_info_t, sys_clk_hz) == 88u, hw_info_off_sys_clk_hz);
LITENPU_STATIC_ASSERT(offsetof(litenpu_hw_info_t, npu_clk_hz) == 96u, hw_info_off_npu_clk_hz);
LITENPU_STATIC_ASSERT(offsetof(litenpu_hw_info_t, vram_bytes) == 104u, hw_info_off_vram_bytes);
LITENPU_STATIC_ASSERT(offsetof(litenpu_hw_info_t, onchip_per_core_bytes) == 112u, hw_info_off_onchip_per_core_bytes);
LITENPU_STATIC_ASSERT(offsetof(litenpu_hw_info_t, onchip_total_bytes) == 120u, hw_info_off_onchip_total_bytes);
LITENPU_STATIC_ASSERT(offsetof(litenpu_hw_info_t, mem_total_bytes) == 128u, hw_info_off_mem_total_bytes);
LITENPU_STATIC_ASSERT(offsetof(litenpu_hw_info_t, reserved) == 136u, hw_info_off_reserved);

/* Opaque Device Handle & Alignment Helpers ----------------------------------------------------- */

#ifndef LITENPU_DEVICE_T_DEFINED
#define LITENPU_DEVICE_T_DEFINED
typedef struct litenpu_device litenpu_device_t;
#endif

/* Round 64-bit byte count up to a multiple of `LITENPU_ALIGN_BYTES` (`64` bytes). */
#define LITENPU_PAD64(bytes) \
    (((uint64_t)(bytes) + ((uint64_t)LITENPU_ALIGN_BYTES - 1ULL)) & ~((uint64_t)LITENPU_ALIGN_BYTES - 1ULL))

#define LITENPU_ALIGN_UP64(val, align) \
    (((uint64_t)(val) + ((uint64_t)(align) - 1ULL)) & ~((uint64_t)(align) - 1ULL))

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

/* ONCHIP Allocation Ownership & Lifecycle State Machine ----------------------------------------- */

typedef enum {
    LITENPU_ONCHIP_OWNER_NONE      = 0, /* Non-ONCHIP or not-yet-classified allocation */
    LITENPU_ONCHIP_OWNER_MANUAL    = 1, /* Caller-owned `litenpu_onchip_alloc()` / `litenpu_bo_alloc()` */
    LITENPU_ONCHIP_OWNER_WORKSPACE = 2  /* Runtime context/runner workspace-owned allocation */
} litenpu_onchip_owner_t;

typedef enum {
    LITENPU_ONCHIP_STATE_FREE      = 0, /* Unallocated / reclaimed metadata slot */
    LITENPU_ONCHIP_STATE_ACTIVE    = 1, /* Live owner allocation; workspace ACTIVE is reset-protected */
    LITENPU_ONCHIP_STATE_RELEASED  = 2, /* Owner detached the allocation; safe to reclaim when unpinned */
    LITENPU_ONCHIP_STATE_ABANDONED = 3  /* Owner gone/invalidated; safe to reclaim when unpinned */
} litenpu_onchip_bo_state_t;

/*
 * 64-bit Buffer Object metadata slot (`litenpu_bo_t`).
 * Exposed transparently so bare-metal callers can declare static `litenpu_bo_t` arrays in `.bss`
 * and pass them via `litenpu_pool_cfg_t.bo_slots` with zero `malloc`.
 */
/* Reserved tag for session-owned temporary IO subviews: freeing an unpinned
 * session subview is safe even while the shared root BO is pinned elsewhere. */
#define LITENPU_BO_TAG_SESSION_SUBVIEW 0x54u
/* Reserved tags for runner-owned synthetic batch/async slice views and
 * direct-IO override bindings (no device BO pin ownership). */
#define LITENPU_RUNNER_BO_TAG_SLICE       0x51u
#define LITENPU_RUNNER_BO_TAG_DIRECT_IN   0x52u
#define LITENPU_RUNNER_BO_TAG_DIRECT_OUT  0x53u

struct litenpu_bo {
    litenpu_dev_addr_t dev_addr;    /* 64-bit physical DMA byte address (or on-chip byte offset `[0..onchip_bytes)`) */
    uint64_t           size_bytes;  /* 64-bit logical buffer size in bytes */
    uint64_t           alloc_bytes; /* 64-bit padded backing allocation size in bytes */
    uint64_t           sub_offset;  /* 64-bit byte offset from root parent BO (`0` for root BO; supports >4GB!) */
    void              *host_ptr;    /* CPU virtual pointer (shared DRAM or host staging buffer; NULL for remote ONCHIP) */
    struct litenpu_bo *parent;      /* Root BO pointer when `is_subview != 0`, else NULL */
    uint32_t           ref_count;   /* Active subview reference count on root BO (`1` when allocated) */
    uint32_t           pin_count;   /* In-flight scheduler/context pin count (`0` when unpinned) */
    uint32_t           owner_core;  /* Target `core_id` for `LITENPU_BO_ONCHIP` (`0` for global DRAM/VRAM) */
    uint32_t           generation;  /* Monotonic reuse incarnation per metadata slot (`0` = never allocated) */
    uint16_t           slot_index;  /* Index in device BO metadata pool */
    uint8_t            partition;   /* `litenpu_bo_partition_t` */
    uint8_t            space_id;    /* Hardware `litenpu_addr_space_id_t` (`0..7`) */
    uint8_t            is_subview;  /* `1` if sliced from `parent` via `litenpu_bo_subview` */
    uint8_t            in_use;      /* `1` while slot is active */
    uint8_t            is_imported; /* `1` if external zero-copy BO via `litenpu_bo_import_external` */
    uint8_t            reserved;
    uint32_t           onchip_owner_id;    /* Workspace owner token (`0` for manual/non-ONCHIP) */
    uint16_t           onchip_owner_epoch; /* Workspace owner incarnation epoch (`0` for manual) */
    uint8_t            onchip_owner;       /* `litenpu_onchip_owner_t` */
    uint8_t            onchip_state;       /* `litenpu_onchip_bo_state_t` */
    struct litenpu_device *owner_dev; /* Owning device pointer for O(1) scheduler ownership checks */
    void              *mem_handle;    /* Backend `mem_ext` opaque handle (NULL for legacy/ONCHIP/subview) */
    uint32_t           alloc_flags;   /* Public `LITENPU_BO_FLAG_*` or `LITENPU_BO_IMPORT_FLAG_*` */
    uint8_t            memory_kind;   /* Explicit `litenpu_mem_kind_t` classification (ADR-0016 §3) */
    uint8_t            mem_ext_owned; /* `1` if root backing uses `mem_ext` (`mem_free_ex`) */
    uint8_t            mem_ext_pad[2];/* Explicit zero padding for 8-byte alignment */
};

#ifndef LITENPU_BO_T_DEFINED
#define LITENPU_BO_T_DEFINED
typedef struct litenpu_bo litenpu_bo_t;
#endif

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

int  litenpu_open_uri_pool(
    const char                 *uri,
    const litenpu_device_cfg_t *cfg,
    litenpu_pool_t             *pool,
    litenpu_device_t          **dev_out);

int  litenpu_open_with_backend(
    const litenpu_backend_ops_t *ops,
    void                        *bctx,
    bool                         take_ownership,
    const litenpu_device_cfg_t  *cfg,
    litenpu_device_t           **dev_out);

int  litenpu_open_with_backend_pool(
    const litenpu_backend_ops_t *ops,
    void                        *bctx,
    bool                         take_ownership,
    const litenpu_device_cfg_t  *cfg,
    litenpu_pool_t             *pool,
    litenpu_device_t           **dev_out);

LITENPU_API void litenpu_close(litenpu_device_t *dev);

LITENPU_API uint32_t litenpu_get_num_cores(const litenpu_device_t *dev);

int  litenpu_get_core_caps(
    const litenpu_device_t *dev,
    uint32_t                core_id,
    litenpu_core_caps_t    *caps_out);

int  litenpu_soft_reset_core(litenpu_device_t *dev, uint32_t core_id);

LITENPU_API int  litenpu_get_device_info(litenpu_device_t *dev, litenpu_device_info_t *info_out);
LITENPU_API int  litenpu_get_hw_info(litenpu_device_t *dev, litenpu_hw_info_t *out);
LITENPU_API int  litenpu_get_device_stats(litenpu_device_t *dev, litenpu_device_stats_t *stats_out);
int  litenpu_device_reset(litenpu_device_t *dev);

/* 64-Bit Buffer Object (`litenpu_bo_t`) Allocation, Subview Slicing & Sync API ----------------- */

LITENPU_API int  litenpu_bo_alloc(
    litenpu_device_t      *dev,
    litenpu_bo_partition_t partition,
    uint64_t               size_bytes,
    litenpu_bo_t         **bo_out);

LITENPU_API int  litenpu_bo_alloc_ex(
    litenpu_device_t      *dev,
    litenpu_bo_partition_t partition,
    uint64_t               size_bytes,
    uint64_t               align_bytes,
    uint32_t               flags,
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
LITENPU_API int  litenpu_bo_subview(
    litenpu_device_t *dev,
    litenpu_bo_t     *parent,
    uint64_t          offset_bytes,
    uint64_t          size_bytes,
    litenpu_bo_t    **sub_bo_out);

LITENPU_API int  litenpu_bo_write(
    litenpu_device_t *dev,
    litenpu_bo_t     *bo,
    uint64_t          dst_offset,
    const void       *src_host,
    uint64_t          size_bytes);

LITENPU_API int  litenpu_bo_read(
    litenpu_device_t *dev,
    litenpu_bo_t     *bo,
    uint64_t          src_offset,
    void             *dst_host,
    uint64_t          size_bytes);

LITENPU_API int  litenpu_bo_alloc_caps(
    litenpu_device_t        *dev,
    litenpu_bo_alloc_caps_t *caps_out);

LITENPU_API int  litenpu_bo_import_userptr(
    litenpu_device_t      *dev,
    litenpu_bo_partition_t partition,
    void                  *host_ptr,
    uint64_t               size_bytes,
    uint32_t               flags,
    litenpu_bo_t         **bo_out);

/*
 * Stage 2B internal-only DMA-BUF import/export lifecycle entry points (ADR-0019).
 * Internal linkage/header ONLY — NEVER exported in `driver/include/litenpu.h`
 * or `driver/liblitenpu.map`.
 *
 * Imported DMA-BUF BOs carry `memory_kind == LITENPU_MEM_KIND_IMPORTED_DMABUF`,
 * `host_ptr == NULL` (never mmap'd), `is_imported == 1`, `mem_ext_owned == 1`,
 * and release their backend handle via `ext->mem_free_ex` on `litenpu_bo_free()`
 * / `litenpu_close()`. Unsupported backends (e.g. PCIe VRAM, baremetal) return
 * `LITENPU_ERR_UNSUPPORTED_OP`.
 */
int  litenpu_bo_import_dmabuf_internal(
    litenpu_device_t      *dev,
    litenpu_bo_partition_t partition,
    int                    dmabuf_fd,
    uint32_t               flags,
    litenpu_bo_t         **bo_out);

int  litenpu_bo_export_dmabuf_internal(
    litenpu_device_t *dev,
    litenpu_bo_t     *bo,
    uint32_t          flags,
    int              *dmabuf_fd_out);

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

/*
 * `litenpu_bo_free()` fails with `LITENPU_ERR_BUSY` while the BO or its root is pinned
 * (`pin_count > 0`) or while a root still has live subviews (`ref_count > 1`).
 */
LITENPU_API int  litenpu_bo_free(litenpu_device_t *dev, litenpu_bo_t *bo);

/*
 * In-flight BO pin/unpin helpers (scheduler job pin sets). `*_locked` require the caller to
 * hold the device lock. Pinning a subview pins both the subview and its root BO so the root
 * cannot be freed while the subview is in flight; unpinning mirrors that exactly once.
 */
int  litenpu_bo_pin_locked(litenpu_bo_t *bo);
void litenpu_bo_unpin_locked(litenpu_bo_t *bo);
int  litenpu_bo_pin(litenpu_device_t *dev, litenpu_bo_t *bo);
int  litenpu_bo_unpin(litenpu_device_t *dev, litenpu_bo_t *bo);

static inline uint32_t litenpu_bo_pin_count(const litenpu_bo_t *bo)
{
    return (bo != NULL) ? bo->pin_count : 0u;
}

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

/* Narrow Internal BO Memory-Kind / Flag Getters (ADR-0016 §3) ---------------------------------- */

static inline const litenpu_bo_t *litenpu_bo_root_const(const litenpu_bo_t *bo)
{
    if (bo == NULL) {
        return NULL;
    }
    return (bo->is_subview != 0u && bo->parent != NULL) ? bo->parent : bo;
}

static inline litenpu_mem_kind_t litenpu_bo_memory_kind(const litenpu_bo_t *bo)
{
    const litenpu_bo_t *root = litenpu_bo_root_const(bo);
    uint8_t raw;

    if (root == NULL) {
        return LITENPU_MEM_KIND_HOST_VISIBLE;
    }
    if (root->space_id == (uint8_t)LITENPU_SPACE_ONCHIP) {
        return LITENPU_MEM_KIND_ONCHIP;
    }
    raw = root->memory_kind;
    return litenpu_mem_kind_is_valid((litenpu_mem_kind_t)raw)
               ? (litenpu_mem_kind_t)raw
               : LITENPU_MEM_KIND_HOST_VISIBLE;
}

static inline uint32_t litenpu_bo_alloc_flags(const litenpu_bo_t *bo)
{
    const litenpu_bo_t *root = litenpu_bo_root_const(bo);
    return (root != NULL) ? root->alloc_flags : 0u;
}

static inline bool litenpu_bo_is_device_only(const litenpu_bo_t *bo)
{
    return (bo != NULL) &&
           (litenpu_bo_memory_kind(bo) == LITENPU_MEM_KIND_DEVICE_ONLY);
}

static inline bool litenpu_bo_is_imported(const litenpu_bo_t *bo)
{
    const litenpu_bo_t *root = litenpu_bo_root_const(bo);
    litenpu_mem_kind_t kind;

    if (root == NULL) {
        return false;
    }
    kind = litenpu_bo_memory_kind(root);
    return (root->is_imported != 0u) ||
           (kind == LITENPU_MEM_KIND_IMPORTED_USERPTR) ||
           (kind == LITENPU_MEM_KIND_IMPORTED_DMABUF);
}

static inline void *litenpu_bo_mem_handle(const litenpu_bo_t *bo)
{
    const litenpu_bo_t *root = litenpu_bo_root_const(bo);
    return (root != NULL) ? root->mem_handle : NULL;
}

/* On-Chip Block RAM Scratchpad (`AddrSpaceID = 7`) Bump Allocator ------------------------------ */

int      litenpu_onchip_alloc(
    litenpu_device_t *dev,
    uint32_t          core_id,
    uint64_t          size_bytes,
    litenpu_bo_t    **bo_out);

/*
 * Internal explicit-ownership ONCHIP allocation for runtime workspaces:
 * records the workspace owner token/epoch and starts in `ACTIVE` state. Manual
 * callers continue to use `litenpu_onchip_alloc()` (`OWNER_MANUAL`).
 */
int      litenpu_onchip_owner_claim(
    litenpu_device_t *dev,
    uint32_t         *owner_id_out,
    uint16_t         *owner_epoch_out);

int      litenpu_onchip_alloc_owned(
    litenpu_device_t *dev,
    uint32_t          core_id,
    uint64_t          size_bytes,
    uint32_t          owner_id,
    uint16_t          owner_epoch,
    litenpu_bo_t    **bo_out);

/*
 * Transition a live workspace-owned ONCHIP root BO to `RELEASED` or `ABANDONED`
 * after validating owner token/epoch. The BO stays allocated until the owner
 * frees it or a core reclaim pass observes it unpinned; pinned BOs are never
 * reclaimed, and a subsequent core reset reclaims the detached reservation.
 */
int      litenpu_onchip_bo_detach(
    litenpu_device_t *dev,
    litenpu_bo_t     *bo,
    uint32_t          owner_id,
    uint16_t          owner_epoch,
    bool              abandoned);

/*
 * Core ONCHIP reclaim state machine (caller holds device lock).
 * Reclaims only unpinned root BOs in safe states (manual ACTIVE, workspace
 * RELEASED/ABANDONED), preserves live workspace ACTIVE/pinned allocations,
 * rebuilds the per-core bump high-water mark, and advances the core reclaim
 * epoch. With `require_unpinned == true` any pinned allocation on the core
 * returns `LITENPU_ERR_BUSY` before mutation (public `litenpu_onchip_reset()`);
 * scheduler core-reset recovery passes `false` for selective reclaim.
 */
int      litenpu_onchip_reclaim_core_locked(
    litenpu_device_t *dev,
    uint32_t          core_id,
    bool              require_unpinned);

int      litenpu_onchip_reset(litenpu_device_t *dev, uint32_t core_id);

uint64_t litenpu_onchip_avail_bytes(const litenpu_device_t *dev, uint32_t core_id);

uint32_t litenpu_onchip_core_reclaim_epoch(
    const litenpu_device_t *dev,
    uint32_t                core_id);

#ifdef __cplusplus
}
#endif

#endif /* LITENPU_DRV_BO_H */
