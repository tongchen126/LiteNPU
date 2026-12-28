/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Freestanding C99 multi-core backend abstraction (`litenpu_backend_ops_t`),
 * 64-bit physical device address type (`litenpu_dev_addr_t`), zero-malloc static
 * pool injection (`litenpu_pool_cfg_t`), and compile-time lock hooks.
 */

#ifndef LITENPU_DRV_BACKEND_H
#define LITENPU_DRV_BACKEND_H

#include "litenpu_types.h"

#include "litenpu_hw_regs.h"

#ifdef __cplusplus
extern "C" {
#endif

/* 64-Bit Physical Device DMA Address (NEVER `size_t` / `uintptr_t`!) --------------------------- */

typedef uint64_t litenpu_dev_addr_t;

#define LITENPU_DEV_ADDR_INVALID (~(uint64_t)0ULL)

/* Multi-Core Cluster Limits & Memory Coherency Direction Flags --------------------------------- */

/* `LITENPU_MAX_CORES` is generated in `litenpu_capability_gen.h` (included via `litenpu_hw_regs.h`). */

#define LITENPU_SYNC_TO_DEV   (1u << 0) /* H2C DMA (discrete VRAM) or CPU D-Cache/L2 clean (shared DRAM) */
#define LITENPU_SYNC_FROM_DEV (1u << 1) /* C2H DMA (discrete VRAM) or CPU L2/D-Cache invalidate (shared DRAM) */

/* Compile-Time Lock Abstraction Macros (Zero `pthread` Dependency in Freestanding) ------------- */

#ifndef LITENPU_LOCK_T
typedef uint32_t litenpu_default_lock_t;
#define LITENPU_LOCK_T               litenpu_default_lock_t
#define LITENPU_LOCK_INIT(lk_ptr)    do { *(lk_ptr) = 0u; } while (0)
#define LITENPU_LOCK_ACQUIRE(lk_ptr) do { (void)(lk_ptr); } while (0)
#define LITENPU_LOCK_RELEASE(lk_ptr) do { (void)(lk_ptr); } while (0)
#define LITENPU_LOCK_DESTROY(lk_ptr) do { *(lk_ptr) = 0u; } while (0)
#endif

/* Per-Core Hardware Capabilities & Self-Describing Memory Topology ----------------------------- */

typedef struct {
    uint32_t           core_id;
    uint8_t            abi_version;         /* `CAPS0[31:24]` (expected `LITENPU_ABI_VERSION == 3`) */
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
    litenpu_dev_addr_t dma_phys_offset;     /* CPU phys -> DMA offset (e.g. `0x40000000ULL` on LiteDRAM NativePort) */
    uint32_t           info_flags;          /* Decoded `INFO_HW_INFO` flags (0 = legacy/invalid) */
    uint64_t           npu_clk_hz;          /* `INFO_NPU_CLK_HZ` (0 when invalid) */
    uint64_t           sys_clk_hz;          /* `INFO_SYS_CLK_HZ` (0 when invalid) */
    uint32_t           hw_config_id;        /* `INFO_HW_CONFIG_ID` (0 when invalid) */
} litenpu_core_caps_t;

static inline void litenpu_decode_core_caps_csrs(
    uint32_t            core_id,
    uint32_t            caps0,
    uint32_t            caps1,
    uint32_t            dtype_mask,
    uint32_t            feature_mask,
    uint32_t            topology_info,
    uint32_t            cmdq_status,
    uint32_t            vram_lo,
    uint32_t            vram_hi,
    litenpu_dev_addr_t  dma_phys_offset,
    litenpu_core_caps_t *out)
{
    uint32_t topo_kb = (topology_info >> LITENPU_TOPOLOGY_ONCHIP_KB_SHIFT) & LITENPU_TOPOLOGY_ONCHIP_KB_MASK;
    uint32_t cmdq_kb = (cmdq_status   >> LITENPU_CMDQ_STATUS_ONCHIP_KB_SHIFT) & LITENPU_CMDQ_STATUS_ONCHIP_KB_MASK;
    uint32_t eff_kb  = (cmdq_kb > topo_kb) ? cmdq_kb : topo_kb;

    out->core_id             = core_id;
    out->abi_version         = (uint8_t)((caps0 >> LITENPU_CAPS0_ABI_VERSION_SHIFT) & 0xFFu);
    out->simd_k              = (uint8_t)((caps0 >> LITENPU_CAPS0_SIMD_K_SHIFT)      & 0xFFu);
    out->lanes_n             = (uint8_t)((caps0 >> LITENPU_CAPS0_LANES_N_SHIFT)     & 0xFFu);
    out->dma_bytes           = (uint8_t)((caps0 >> LITENPU_CAPS0_DMA_BYTES_SHIFT)   & 0xFFu);
    out->tile_m              = (uint8_t)((caps1 >> LITENPU_CAPS1_TILE_M_SHIFT)      & 0xFFu);
    out->tile_n              = (uint8_t)((caps1 >> LITENPU_CAPS1_TILE_N_SHIFT)      & 0xFFu);
    out->tile_k              = (uint8_t)((caps1 >> LITENPU_CAPS1_TILE_K_SHIFT)      & 0xFFu);
    out->num_engines         = (uint8_t)((caps1 >> LITENPU_CAPS1_NUM_ENGINES_SHIFT) & 0xFFu);
    out->dtype_mask          = dtype_mask;
    out->feature_mask        = feature_mask;
    out->mem_is_device_local = (uint8_t)((topology_info & LITENPU_TOPOLOGY_MEM_LOCAL_BIT) ? 1u : 0u);
    out->phys_addr_bits      = (uint8_t)((topology_info >> LITENPU_TOPOLOGY_PHYS_ADDR_BITS_SHIFT) &
                                         LITENPU_TOPOLOGY_PHYS_ADDR_BITS_MASK);
    out->cmdq_fifo_depth     = (uint8_t)((topology_info >> LITENPU_TOPOLOGY_CMDQ_DEPTH_SHIFT) &
                                         LITENPU_TOPOLOGY_CMDQ_DEPTH_MASK);
    out->max_ring_order      = (uint8_t)((topology_info >> LITENPU_TOPOLOGY_MAX_RING_ORDER_SHIFT) &
                                         LITENPU_TOPOLOGY_MAX_RING_ORDER_MASK);
    out->onchip_kb           = eff_kb;
    out->onchip_bytes        = (uint64_t)eff_kb * 1024ULL;
    out->vram_bytes          = (((uint64_t)vram_hi) << 32) | (uint64_t)vram_lo;
    out->dma_phys_offset     = dma_phys_offset;
    out->info_flags          = 0u;
    out->npu_clk_hz          = 0ULL;
    out->sys_clk_hz          = 0ULL;
    out->hw_config_id        = 0u;

    if (out->phys_addr_bits == 0u) {
        out->phys_addr_bits = (uint8_t)LITENPU_PHYS_ADDR_BITS;
    }
    if (out->cmdq_fifo_depth == 0u) {
        out->cmdq_fifo_depth = (uint8_t)((cmdq_status >> LITENPU_CMDQ_STATUS_DEPTH_SHIFT) &
                                         LITENPU_CMDQ_STATUS_DEPTH_MASK);
    }
    if (out->max_ring_order == 0u) {
        out->max_ring_order = (uint8_t)LITENPU_CMDQ_MAX_RING_ORDER;
    }
}

/*
 * Decode the read-only hardware INFO CSR block (`0xDC..0xE8`) into per-core caps.
 * ABI version != 1 (legacy bitstream / zero-initialized fake info) clears the info
 * fields to zero instead of guessing clocks or a configuration id.
 */
static inline void litenpu_decode_hw_info_csrs(
    uint32_t             info_hw_info,
    uint32_t             npu_clk_hz,
    uint32_t             sys_clk_hz,
    uint32_t             hw_config_id,
    litenpu_core_caps_t *out)
{
    uint32_t abi_version;

    if (out == NULL) {
        return;
    }
    abi_version = (info_hw_info >> LITENPU_INFO_ABI_VERSION_SHIFT) &
                  LITENPU_INFO_ABI_VERSION_MASK;
    if (abi_version == LITENPU_INFO_ABI_VERSION) {
        out->info_flags   = info_hw_info & LITENPU_INFO_FLAGS_MASK;
        out->npu_clk_hz   = (uint64_t)npu_clk_hz;
        out->sys_clk_hz   = (uint64_t)sys_clk_hz;
        out->hw_config_id = hw_config_id;
    } else {
        out->info_flags   = 0u;
        out->npu_clk_hz   = 0ULL;
        out->sys_clk_hz   = 0ULL;
        out->hw_config_id = 0u;
    }
}

/* Forward Declarations for Static Zero-Malloc Pool Injection (`litenpu_pool_cfg_t`) ------------ */

struct litenpu_bo;
struct litenpu_sched_job_slot;

/*
 * Optional caller-supplied static memory pools enabling 100% zero-`malloc` operation on
 * freestanding bare-metal targets. Any NULL pointer falls back to the driver's built-in
 * default static slots (or backend `mem_alloc64` for `CommandRing v2` descriptor rings).
 */
typedef struct {
    void                          *device_storage;       /* Optional static buffer for `litenpu_device_t` */
    size_t                         device_storage_bytes; /* Byte size of `device_storage` */
    struct litenpu_bo             *bo_slots;             /* Static array of BO metadata slots */
    uint32_t                       bo_slot_cap;          /* Number of elements in `bo_slots` */
    struct litenpu_sched_job_slot *job_slots;            /* Static array of scheduler job/fence tracking slots */
    uint32_t                       job_slot_cap;         /* Number of elements in `job_slots` */
    litenpu_hw_tile_desc_t        *cmdq_ring_host[LITENPU_MAX_CORES];      /* Optional pre-allocated 64B-aligned rings */
    litenpu_dev_addr_t             cmdq_ring_dev_addrs[LITENPU_MAX_CORES]; /* Device DMA addresses of `cmdq_ring_host` */
    uint8_t                        cmdq_ring_order;      /* Ring order `[5..16]` when `cmdq_ring_host` is supplied */
} litenpu_pool_cfg_t;

/* Optional OS Platform Hooks (Host Allocator & Mutex; NULL on Bare-Metal) -------------------- */

typedef struct {
    void  *user_ctx;
    void *(*host_alloc)(void *user_ctx, size_t size, size_t align);
    void  (*host_free)(void *user_ctx, void *ptr);
    int   (*mutex_init)(void *user_ctx, void **mtx_out);
    void  (*mutex_lock)(void *user_ctx, void *mtx);
    void  (*mutex_unlock)(void *user_ctx, void *mtx);
    void  (*mutex_destroy)(void *user_ctx, void *mtx);
} litenpu_platform_hooks_t;

/* Explicit link-time registry sections (no weak-symbol discovery in common). */
#if defined(__GNUC__) || defined(__clang__)
#define LITENPU_LINK_SECTION_ENTRY(section_name) \
    __attribute__((used, aligned(sizeof(void *)), section(section_name)))
#else
#define LITENPU_LINK_SECTION_ENTRY(section_name)
#endif

#define LITENPU_BACKEND_REG_SECTION     "litenpu_reg_backends"
#define LITENPU_PLATFORM_HOOK_SECTION   "litenpu_reg_platform_hooks"
#define LITENPU_PLATFORM_POLICY_SECTION "litenpu_reg_platform_policies"

typedef struct litenpu_platform_hooks_provider {
    int (*get_hooks)(litenpu_platform_hooks_t *out);
} litenpu_platform_hooks_provider_t;

typedef struct litenpu_platform_policy {
    const char *(*get_device_uri_env)(void);
    int        (*allow_mock_fallback_env)(void);
} litenpu_platform_policy_t;

int litenpu_get_default_platform_hooks(litenpu_platform_hooks_t *out);

/* Thin Multi-Core Backend Virtual Function Table (`litenpu_backend_ops_t`) --------------------- */

/*
 * Backend ops vtable ABI contract (`LITENPU_BACKEND_OPS_ABI_VERSION == 1`):
 *   - `name`, `open`, `close`, `get_num_cores`, `get_core_topology`, `mem_alloc64`,
 *     `mem_free64`, `mem_sync64`, and `now_us` are always required.
 *   - `reg_read32`/`reg_write32`/`wait_irq` are required for direct CSRs/IRQs but
 *     may be NULL for kernel-managed backends whose matching kernel ops table
 *     supplies graph submission/wait (see `litenpu_get_kernel_backend_ops()`).
 *   - The struct must remain a fixed-size table of `LITENPU_BACKEND_OPS_PTR_FIELDS`
 *     pointer slots for this ABI version. Adding/reordering fields or changing
 *     field semantics requires incrementing `LITENPU_BACKEND_OPS_ABI_VERSION` and
 *     updating all backend initializers (positional initializers must stay in sync).
 */
#ifndef LITENPU_BACKEND_OPS_ABI_VERSION
#define LITENPU_BACKEND_OPS_ABI_VERSION 1u
#endif
#define LITENPU_BACKEND_OPS_PTR_FIELDS  12u

typedef struct litenpu_backend_ops {
    const char *name;

    /* Lifecycle: open/initialize backend instance from URI & optional backend config, or close it. */
    int  (*open)(const char *uri, const void *backend_cfg, void **bctx_out);
    void (*close)(void *bctx);

    /* Multi-core discovery (`1..LITENPU_MAX_CORES`) & per-core capability/memory topology query. */
    uint32_t (*get_num_cores)(void *bctx);
    int      (*get_core_topology)(void *bctx, uint32_t core_id, litenpu_core_caps_t *out);

    /* 32-bit CSR MMIO accessors (`reg_offset` in `0x00..0xF8` from `litenpu_hw_regs.h`). */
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
        litenpu_dev_addr_t *dev_addr_out,
        void              **host_ptr_out);

    void (*mem_free64)(
        void               *bctx,
        litenpu_dev_addr_t  dev_addr,
        void               *host_ptr,
        uint64_t            size);

    /*
     * Synchronize `[dev_addr, dev_addr + size)` with `host_ptr` along `dir` (`LITENPU_SYNC_*`):
     *   - `mem_is_device_local == 1`: executes H2C (`TO_DEV`) or C2H (`FROM_DEV`) PCIe DMA.
     *   - `mem_is_device_local == 0`: flushes/invalidates CPU D-Cache and L2 cache.
     */
    int  (*mem_sync64)(
        void               *bctx,
        litenpu_dev_addr_t  dev_addr,
        void               *host_ptr,
        uint64_t            size,
        uint32_t            dir);

    /*
     * Wait up to `timeout_ms` for an interrupt on any core bit in `core_mask`.
     * Sets `*ready_mask_out` to the bitmask of cores needing `IRQ_STATUS` service.
     * Returns `LITENPU_OK` when `>= 1` core asserted IRQ, or `LITENPU_ERR_HAL_TIMEOUT` on timeout.
     */
    int      (*wait_irq)(void *bctx, uint32_t core_mask, uint32_t *ready_mask_out, uint32_t timeout_ms);

    /* Monotonic microsecond clock used for timeouts, polling backoff, and telemetry. */
    uint64_t (*now_us)(void *bctx);
} litenpu_backend_ops_t;

#define LITENPU_BACKEND_OPS_STRUCT_SIZE ((uint32_t)sizeof(litenpu_backend_ops_t))
LITENPU_STATIC_ASSERT(sizeof(litenpu_backend_ops_t) ==
                      (LITENPU_BACKEND_OPS_PTR_FIELDS * sizeof(void *)),
                      backend_ops_abi_v1_layout);

/* Optional Kernel-Managed Delegation Table (`backend_npu_dev.c`) ------------------------------- */

typedef struct litenpu_kernel_backend_ops {
    int  (*query_device_info)(void *bctx, void *info_out);
    int  (*query_device_stats)(void *bctx, void *stats_out);
    int  (*graph_create)(void *bctx, const void *cmd_graph, uint32_t *handle_out);
    void (*graph_destroy)(void *bctx, uint32_t handle);
    int  (*submit_graph_ext)(
        void       *bctx,
        uint32_t    graph_handle,
        const void *bindings,
        const void *submit_opts,
        void       *fence_out);
    int  (*submit_batch_ext)(
        void              *bctx,
        const uint32_t    *graph_handles,
        const void *const *bindings_arr,
        uint32_t           num_items,
        uint32_t           flags,
        void              *group_fence_out);
    int  (*poll_fence_ext)(void *bctx, const void *fence);
    int  (*wait_fence_ext)(
        void       *bctx,
        const void *fence,
        uint32_t    timeout_ms,
        uint64_t   *hw_cycles_out,
        uint64_t   *stall_cycles_out);
} litenpu_kernel_backend_ops_t;

const litenpu_kernel_backend_ops_t *litenpu_get_kernel_backend_ops(
    const litenpu_backend_ops_t *ops);

/* Link-time backend registration table entry (explicit versioned vtable registry). */
typedef struct litenpu_backend_registration {
    const char *scheme;
    const litenpu_backend_ops_t *(*get_ops)(void);
    const litenpu_kernel_backend_ops_t *(*match_kernel_ops)(
        const litenpu_backend_ops_t *ops);
} litenpu_backend_registration_t;

/*
 * Optional link-time backend sync-capability hints (separate section so the
 * frozen `litenpu_backend_ops_t` v1 layout stays unchanged). A backend whose
 * `mem_sync64` falls back to whole-cache maintenance (no range primitives)
 * advertises the affected direction(s) so a sync plan can coalesce many range
 * requests into one whole-cache operation. For a coalesced run the plan passes
 * the first range with a non-NULL host pointer (when one exists) as carrier;
 * NULL-host/zero-size calls still issue the ordering fence without cache
 * maintenance on backends that require a host span.
 */
#define LITENPU_SYNC_CAP_TO_FULL_CACHE    (1u << 0)
#define LITENPU_SYNC_CAP_FROM_FULL_CACHE  (1u << 1)
#define LITENPU_BACKEND_SYNC_CAPS_SECTION "litenpu_reg_backend_sync_caps"

typedef struct litenpu_backend_sync_caps_registration {
    const litenpu_backend_ops_t *ops;
    uint32_t                     sync_caps;
} litenpu_backend_sync_caps_registration_t;

/* Explicit platform-layer hooks: pull/register Linux backend objects and resolve policy. */
int litenpu_platform_register_defaults(void);
const litenpu_platform_policy_t *litenpu_get_platform_policy(void);

#ifdef __cplusplus
}
#endif

#endif /* LITENPU_DRV_BACKEND_H */
