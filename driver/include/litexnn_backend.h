/*
 * This file is part of LiteXNN.
 *
 * Copyright (c) 2026 LiteXNN Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Freestanding C99 multi-core backend abstraction (`litexnn_backend_ops_t`),
 * 64-bit physical device address type (`litexnn_dev_addr_t`), zero-malloc static
 * pool injection (`litexnn_pool_cfg_t`), and compile-time lock hooks.
 */

#ifndef LITEXNN_DRV_BACKEND_H
#define LITEXNN_DRV_BACKEND_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "litexnn_hw_regs.h"

#ifdef __cplusplus
extern "C" {
#endif

/* 64-Bit Physical Device DMA Address (NEVER `size_t` / `uintptr_t`!) --------------------------- */

typedef uint64_t litexnn_dev_addr_t;

#define LITEXNN_DEV_ADDR_INVALID (~(uint64_t)0ULL)

/* Multi-Core Cluster Limits & Memory Coherency Direction Flags --------------------------------- */

#ifndef LITEXNN_MAX_CORES
#define LITEXNN_MAX_CORES 8u
#endif

#define LITEXNN_SYNC_TO_DEV   (1u << 0) /* H2C DMA (discrete VRAM) or CPU D-Cache/L2 clean (shared DRAM) */
#define LITEXNN_SYNC_FROM_DEV (1u << 1) /* C2H DMA (discrete VRAM) or CPU L2/D-Cache invalidate (shared DRAM) */

/* Compile-Time Lock Abstraction Macros (Zero `pthread` Dependency in Freestanding) ------------- */

#ifndef LITEXNN_LOCK_T
typedef uint32_t litexnn_default_lock_t;
#define LITEXNN_LOCK_T               litexnn_default_lock_t
#define LITEXNN_LOCK_INIT(lk_ptr)    do { *(lk_ptr) = 0u; } while (0)
#define LITEXNN_LOCK_ACQUIRE(lk_ptr) do { (void)(lk_ptr); } while (0)
#define LITEXNN_LOCK_RELEASE(lk_ptr) do { (void)(lk_ptr); } while (0)
#define LITEXNN_LOCK_DESTROY(lk_ptr) do { *(lk_ptr) = 0u; } while (0)
#endif

/* Per-Core Hardware Capabilities & Self-Describing Memory Topology ----------------------------- */

typedef struct {
    uint32_t           core_id;
    uint8_t            abi_version;         /* `CAPS0[31:24]` (expected `LITEXNN_ABI_VERSION == 3`) */
    uint8_t            simd_k;              /* `CAPS0[23:16]` */
    uint8_t            lanes_n;             /* `CAPS0[15:8]` */
    uint8_t            dma_bytes;           /* `CAPS0[7:0]` (`dma_bus_width / 8`) */
    uint8_t            tile_m;              /* `CAPS1[31:24]` */
    uint8_t            tile_n;              /* `CAPS1[23:16]` */
    uint8_t            tile_k;              /* `CAPS1[15:8]` */
    uint8_t            num_engines;         /* `CAPS1[7:0]` */
    uint32_t           dtype_mask;          /* `DTYPE_MASK` (`0x08`) */
    uint32_t           feature_mask;        /* `FEATURE_MASK` (`0x40`) */
    uint8_t            mem_is_device_local; /* `TOPOLOGY_INFO[0]`: 1 = PCIe local VRAM, 0 = shared SoC DRAM */
    uint8_t            phys_addr_bits;      /* `TOPOLOGY_INFO[7:1]` (default 48) */
    uint8_t            cmdq_fifo_depth;     /* `TOPOLOGY_INFO[15:8]` (on-chip prefetch FIFO depth) */
    uint8_t            max_ring_order;      /* `TOPOLOGY_INFO[20:16]` (max `log2(ring_size)`, default 16) */
    uint32_t           onchip_kb;           /* `TOPOLOGY_INFO[31:21]` (or `CMDQ_STATUS[31:16]`) */
    uint64_t           onchip_bytes;        /* `onchip_kb * 1024ULL` */
    uint64_t           vram_bytes;          /* `{VRAM_BYTES_HI, VRAM_BYTES_LO}` (`0xB0..0xB4`) */
    litexnn_dev_addr_t dma_phys_offset;     /* CPU phys -> DMA offset (e.g. `0x40000000ULL` on LiteDRAM NativePort) */
} litexnn_core_caps_t;

static inline void litexnn_decode_core_caps_csrs(
    uint32_t            core_id,
    uint32_t            caps0,
    uint32_t            caps1,
    uint32_t            dtype_mask,
    uint32_t            feature_mask,
    uint32_t            topology_info,
    uint32_t            cmdq_status,
    uint32_t            vram_lo,
    uint32_t            vram_hi,
    litexnn_dev_addr_t  dma_phys_offset,
    litexnn_core_caps_t *out)
{
    uint32_t topo_kb = (topology_info >> LITEXNN_TOPOLOGY_ONCHIP_KB_SHIFT) & LITEXNN_TOPOLOGY_ONCHIP_KB_MASK;
    uint32_t cmdq_kb = (cmdq_status   >> LITEXNN_CMDQ_STATUS_ONCHIP_KB_SHIFT) & LITEXNN_CMDQ_STATUS_ONCHIP_KB_MASK;
    uint32_t eff_kb  = (cmdq_kb > topo_kb) ? cmdq_kb : topo_kb;

    out->core_id             = core_id;
    out->abi_version         = (uint8_t)((caps0 >> LITEXNN_CAPS0_ABI_VERSION_SHIFT) & 0xFFu);
    out->simd_k              = (uint8_t)((caps0 >> LITEXNN_CAPS0_SIMD_K_SHIFT)      & 0xFFu);
    out->lanes_n             = (uint8_t)((caps0 >> LITEXNN_CAPS0_LANES_N_SHIFT)     & 0xFFu);
    out->dma_bytes           = (uint8_t)((caps0 >> LITEXNN_CAPS0_DMA_BYTES_SHIFT)   & 0xFFu);
    out->tile_m              = (uint8_t)((caps1 >> LITEXNN_CAPS1_TILE_M_SHIFT)      & 0xFFu);
    out->tile_n              = (uint8_t)((caps1 >> LITEXNN_CAPS1_TILE_N_SHIFT)      & 0xFFu);
    out->tile_k              = (uint8_t)((caps1 >> LITEXNN_CAPS1_TILE_K_SHIFT)      & 0xFFu);
    out->num_engines         = (uint8_t)((caps1 >> LITEXNN_CAPS1_NUM_ENGINES_SHIFT) & 0xFFu);
    out->dtype_mask          = dtype_mask;
    out->feature_mask        = feature_mask;
    out->mem_is_device_local = (uint8_t)((topology_info & LITEXNN_TOPOLOGY_MEM_LOCAL_BIT) ? 1u : 0u);
    out->phys_addr_bits      = (uint8_t)((topology_info >> LITEXNN_TOPOLOGY_PHYS_ADDR_BITS_SHIFT) &
                                         LITEXNN_TOPOLOGY_PHYS_ADDR_BITS_MASK);
    out->cmdq_fifo_depth     = (uint8_t)((topology_info >> LITEXNN_TOPOLOGY_CMDQ_DEPTH_SHIFT) &
                                         LITEXNN_TOPOLOGY_CMDQ_DEPTH_MASK);
    out->max_ring_order      = (uint8_t)((topology_info >> LITEXNN_TOPOLOGY_MAX_RING_ORDER_SHIFT) &
                                         LITEXNN_TOPOLOGY_MAX_RING_ORDER_MASK);
    out->onchip_kb           = eff_kb;
    out->onchip_bytes        = (uint64_t)eff_kb * 1024ULL;
    out->vram_bytes          = (((uint64_t)vram_hi) << 32) | (uint64_t)vram_lo;
    out->dma_phys_offset     = dma_phys_offset;

    if (out->phys_addr_bits == 0u) {
        out->phys_addr_bits = (uint8_t)LITEXNN_PHYS_ADDR_BITS;
    }
    if (out->cmdq_fifo_depth == 0u) {
        out->cmdq_fifo_depth = (uint8_t)((cmdq_status >> LITEXNN_CMDQ_STATUS_DEPTH_SHIFT) &
                                         LITEXNN_CMDQ_STATUS_DEPTH_MASK);
    }
    if (out->max_ring_order == 0u) {
        out->max_ring_order = (uint8_t)LITEXNN_CMDQ_MAX_RING_ORDER;
    }
}

/* Forward Declarations for Static Zero-Malloc Pool Injection (`litexnn_pool_cfg_t`) ------------ */

struct litexnn_bo;
struct litexnn_sched_job_slot;

/*
 * Optional caller-supplied static memory pools enabling 100% zero-`malloc` operation on
 * freestanding bare-metal targets. Any NULL pointer falls back to the driver's built-in
 * default static slots (or backend `mem_alloc64` for `CommandRing v2` descriptor rings).
 */
typedef struct {
    void                          *device_storage;       /* Optional static buffer for `litexnn_device_t` */
    size_t                         device_storage_bytes; /* Byte size of `device_storage` */
    struct litexnn_bo             *bo_slots;             /* Static array of BO metadata slots */
    uint32_t                       bo_slot_cap;          /* Number of elements in `bo_slots` */
    struct litexnn_sched_job_slot *job_slots;            /* Static array of scheduler job/fence tracking slots */
    uint32_t                       job_slot_cap;         /* Number of elements in `job_slots` */
    litexnn_hw_tile_desc_t        *cmdq_ring_host[LITEXNN_MAX_CORES];      /* Optional pre-allocated 64B-aligned rings */
    litexnn_dev_addr_t             cmdq_ring_dev_addrs[LITEXNN_MAX_CORES]; /* Device DMA addresses of `cmdq_ring_host` */
    uint8_t                        cmdq_ring_order;      /* Ring order `[5..16]` when `cmdq_ring_host` is supplied */
} litexnn_pool_cfg_t;

/* Thin Multi-Core Backend Virtual Function Table (`litexnn_backend_ops_t`) --------------------- */

typedef struct litexnn_backend_ops {
    const char *name;

    /* Lifecycle: open/initialize backend instance from URI & optional backend config, or close it. */
    int  (*open)(const char *uri, const void *backend_cfg, void **bctx_out);
    void (*close)(void *bctx);

    /* Multi-core discovery (`1..LITEXNN_MAX_CORES`) & per-core capability/memory topology query. */
    uint32_t (*get_num_cores)(void *bctx);
    int      (*get_core_topology)(void *bctx, uint32_t core_id, litexnn_core_caps_t *out);

    /* 32-bit CSR MMIO accessors (`reg_offset` in `0x00..0xD8` from `litexnn_hw_regs.h`). */
    uint32_t (*reg_read32)(void *bctx, uint32_t core_id, uint32_t reg_offset);
    void     (*reg_write32)(void *bctx, uint32_t core_id, uint32_t reg_offset, uint32_t val);

    /*
     * 64-bit physical device memory allocation (`size` and `align` are 64-bit byte counts).
     * Sets `*dev_addr_out` to the 64-bit DMA physical address and `*host_ptr_out` to a CPU
     * virtual mapping (shared DRAM or host staging buffer).
     */
    int  (*mem_alloc64)(
        void               *bctx,
        uint64_t            size,
        uint64_t            align,
        litexnn_dev_addr_t *dev_addr_out,
        void              **host_ptr_out);

    void (*mem_free64)(
        void               *bctx,
        litexnn_dev_addr_t  dev_addr,
        void               *host_ptr,
        uint64_t            size);

    /*
     * Synchronize `[dev_addr, dev_addr + size)` with `host_ptr` along `dir` (`LITEXNN_SYNC_*`):
     *   - `mem_is_device_local == 1`: executes H2C (`TO_DEV`) or C2H (`FROM_DEV`) PCIe DMA.
     *   - `mem_is_device_local == 0`: flushes/invalidates CPU D-Cache and L2 cache.
     */
    int  (*mem_sync64)(
        void               *bctx,
        litexnn_dev_addr_t  dev_addr,
        void               *host_ptr,
        uint64_t            size,
        uint32_t            dir);

    /*
     * Wait up to `timeout_ms` for an interrupt on any core bit in `core_mask`.
     * Sets `*ready_mask_out` to the bitmask of cores needing `IRQ_STATUS` service.
     * Returns `LITEXNN_OK` when `>= 1` core asserted IRQ, or `LITEXNN_ERR_HAL_TIMEOUT` on timeout.
     */
    int      (*wait_irq)(void *bctx, uint32_t core_mask, uint32_t *ready_mask_out, uint32_t timeout_ms);

    /* Monotonic microsecond clock used for timeouts, polling backoff, and telemetry. */
    uint64_t (*now_us)(void *bctx);
} litexnn_backend_ops_t;

#ifdef __cplusplus
}
#endif

#endif /* LITEXNN_DRV_BACKEND_H */
