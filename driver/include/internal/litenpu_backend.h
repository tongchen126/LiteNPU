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
 *
 * Stage 2B D2B.5b additive flags (ADR-0019 §5, zero v1 layout change):
 *   - `LITENPU_SYNC_CAP_KERNEL_SUBMIT_TO_FULL`: kernel `SUBMIT` guarantees 1x
 *     post-CommandRing-write / pre-doorbell whole-cache TO_DEV flush covering
 *     all bound inputs + CommandRing; userspace submit-bound range_sync TO_DEV
 *     may be suppressed while standalone non-submit syncs still execute.
 *   - `LITENPU_SYNC_CAP_KERNEL_WAIT_FROM_FULL`: kernel `WAIT` guarantees 1x
 *     post-fence whole-cache FROM_DEV flush covering all bound outputs + state;
 *     userspace wait-bound range_sync FROM_DEV may be suppressed while
 *     standalone non-submit syncs still execute.
 *   - `LITENPU_SYNC_CAP_UNCACHED_NO_FLUSH`: reserved for future Stage R2
 *     uncached/WC memory aliases (ordering fence only, 0 cache flushes).
 *   - `LITENPU_SYNC_CAP_COHERENT_NO_FLUSH`: hardware DMA-coherent memory
 *     (0 whole-cache flushes needed).
 *   - `LITENPU_SYNC_CAP_DYNAMIC_QUERY`: backend provides a per-instance
 *     `LITENPU_BACKEND_SYNC_QUERY_SECTION` hook reporting the live device's
 *     `litenpu_sync_model_t` and effective `LITENPU_SYNC_CAP_*` bitmask.
 */
#define LITENPU_SYNC_CAP_TO_FULL_CACHE         (1u << 0)
#define LITENPU_SYNC_CAP_FROM_FULL_CACHE       (1u << 1)
#define LITENPU_SYNC_CAP_KERNEL_SUBMIT_TO_FULL (1u << 2)
#define LITENPU_SYNC_CAP_KERNEL_WAIT_FROM_FULL (1u << 3)
#define LITENPU_SYNC_CAP_UNCACHED_NO_FLUSH     (1u << 4)
#define LITENPU_SYNC_CAP_COHERENT_NO_FLUSH     (1u << 5)
#define LITENPU_SYNC_CAP_DYNAMIC_QUERY         (1u << 6)
#define LITENPU_BACKEND_SYNC_CAPS_SECTION      "litenpu_reg_backend_sync_caps"

typedef struct litenpu_backend_sync_caps_registration {
    const litenpu_backend_ops_t *ops;
    uint32_t                     sync_caps;
} litenpu_backend_sync_caps_registration_t;

typedef enum {
    LITENPU_SYNC_MODEL_PER_BO      = 0,
    LITENPU_SYNC_MODEL_WHOLE_CACHE = 1,
    LITENPU_SYNC_MODEL_UNCACHED    = 2, /* Reserved for Stage R2 */
    LITENPU_SYNC_MODEL_COHERENT    = 3
} litenpu_sync_model_t;

#define LITENPU_BACKEND_SYNC_QUERY_SECTION "litenpu_reg_backend_sync_query"

typedef struct litenpu_backend_sync_query_registration {
    const litenpu_backend_ops_t *ops;
    uint32_t (*query_sync_caps)(void *bctx, litenpu_sync_model_t *model_out);
} litenpu_backend_sync_query_registration_t;

/* Public BO Flags, Capability Mirror & Explicit Memory-Kind Enum (`LITENPU_1.1` / ADR-0016) ---- */

/*
 * Freestanding internal mirrors of the additive public BO flags/capabilities in
 * `driver/include/litenpu.h` (guarded identically so public + internal headers can
 * be included in either order without redefinition).
 */
#ifndef LITENPU_BO_FLAG_DEVICE_ONLY
#define LITENPU_BO_FLAG_DEVICE_ONLY          (1u << 8)
#endif

#ifndef LITENPU_BO_IMPORT_FLAG_WRITE
#define LITENPU_BO_IMPORT_FLAG_WRITE         (1u << 16)
#endif

#ifndef LITENPU_BO_ALLOC_FLAGS_KNOWN_MASK
#define LITENPU_BO_ALLOC_FLAGS_KNOWN_MASK    LITENPU_BO_FLAG_DEVICE_ONLY
#endif
#ifndef LITENPU_BO_IMPORT_FLAGS_KNOWN_MASK
#define LITENPU_BO_IMPORT_FLAGS_KNOWN_MASK   LITENPU_BO_IMPORT_FLAG_WRITE
#endif

#ifndef LITENPU_BO_ALLOC_CAPS_ABI_VERSION
#define LITENPU_BO_ALLOC_CAPS_ABI_VERSION    1u
#endif

#ifndef LITENPU_BO_CAP_HOST_VISIBLE
#define LITENPU_BO_CAP_HOST_VISIBLE          (1u << 0)
#define LITENPU_BO_CAP_DEVICE_ONLY           (1u << 1)
#define LITENPU_BO_CAP_SUBVIEW               (1u << 2)
#define LITENPU_BO_CAP_BO_RW                 (1u << 3)
#define LITENPU_BO_CAP_IMPORT_USERPTR        (1u << 4)
#define LITENPU_BO_CAP_DEVICE_ONLY_DIRECT_IO (1u << 5)
#endif

#ifndef LITENPU_BO_ALLOC_CAPS_T_DEFINED
#define LITENPU_BO_ALLOC_CAPS_T_DEFINED
typedef struct {
    uint32_t abi_version;            /* `LITENPU_BO_ALLOC_CAPS_ABI_VERSION` (`1`) */
    uint32_t struct_size;            /* `sizeof(litenpu_bo_alloc_caps_t)` (`64`) */
    uint32_t caps;                   /* Bitmask of `LITENPU_BO_CAP_*` */
    uint32_t supported_alloc_flags;  /* Supported `LITENPU_BO_FLAG_*` for `litenpu_bo_alloc_ex` */
    uint32_t supported_import_flags; /* Supported `LITENPU_BO_IMPORT_FLAG_*` for `litenpu_bo_import_userptr` */
    uint32_t min_align_bytes;        /* Minimum BO/subview alignment in bytes (e.g. `64`) */
    uint32_t userptr_align_bytes;    /* Minimum alignment for `litenpu_bo_import_userptr` (`0` if unsupported) */
    uint32_t mem_is_device_local;    /* `1` = discrete VRAM, `0` = shared host/SoC DRAM */
    uint64_t max_alloc_bytes;        /* Max single-BO size in bytes (`0` = bounded by free memory) */
    uint64_t reserved[3];            /* Reserved for future additive fields (zero-initialized) */
} litenpu_bo_alloc_caps_t;
#endif /* !LITENPU_BO_ALLOC_CAPS_T_DEFINED */

LITENPU_STATIC_ASSERT(sizeof(litenpu_bo_alloc_caps_t) == 64u, backend_bo_alloc_caps_size_64);
LITENPU_STATIC_ASSERT(offsetof(litenpu_bo_alloc_caps_t, abi_version) == 0u, backend_bo_alloc_caps_off_abi);
LITENPU_STATIC_ASSERT(offsetof(litenpu_bo_alloc_caps_t, struct_size) == 4u, backend_bo_alloc_caps_off_sz);
LITENPU_STATIC_ASSERT(offsetof(litenpu_bo_alloc_caps_t, caps) == 8u, backend_bo_alloc_caps_off_caps);
LITENPU_STATIC_ASSERT(offsetof(litenpu_bo_alloc_caps_t, supported_alloc_flags) == 12u, backend_bo_alloc_caps_off_aflags);
LITENPU_STATIC_ASSERT(offsetof(litenpu_bo_alloc_caps_t, supported_import_flags) == 16u, backend_bo_alloc_caps_off_iflags);
LITENPU_STATIC_ASSERT(offsetof(litenpu_bo_alloc_caps_t, min_align_bytes) == 20u, backend_bo_alloc_caps_off_min_align);
LITENPU_STATIC_ASSERT(offsetof(litenpu_bo_alloc_caps_t, userptr_align_bytes) == 24u, backend_bo_alloc_caps_off_uptr_align);
LITENPU_STATIC_ASSERT(offsetof(litenpu_bo_alloc_caps_t, mem_is_device_local) == 28u, backend_bo_alloc_caps_off_mem_local);
LITENPU_STATIC_ASSERT(offsetof(litenpu_bo_alloc_caps_t, max_alloc_bytes) == 32u, backend_bo_alloc_caps_off_max_alloc);
LITENPU_STATIC_ASSERT(offsetof(litenpu_bo_alloc_caps_t, reserved) == 40u, backend_bo_alloc_caps_off_reserved);

/*
 * Explicit BO memory-kind classification (ADR-0016 §3). Runtime admission,
 * range-sync, and backend free/transfer paths MUST classify BOs via this enum
 * rather than inferring semantics from `host_ptr == NULL`.
 */
typedef enum {
    LITENPU_MEM_KIND_HOST_VISIBLE     = 0,
    LITENPU_MEM_KIND_ONCHIP           = 1,
    LITENPU_MEM_KIND_DEVICE_ONLY      = 2,
    LITENPU_MEM_KIND_IMPORTED_USERPTR = 3,
    LITENPU_MEM_KIND_IMPORTED_DMABUF  = 4,
    LITENPU_MEM_KIND_MODEL_OWNED      = 5
} litenpu_mem_kind_t;

#define LITENPU_MEM_KIND_COUNT 6u

static inline bool litenpu_mem_kind_is_valid(litenpu_mem_kind_t kind)
{
    return ((uint32_t)kind) < (uint32_t)LITENPU_MEM_KIND_COUNT;
}

static inline int litenpu_bo_alloc_flags_to_mem_kind(
    uint32_t            alloc_flags,
    litenpu_mem_kind_t *kind_out)
{
    if (kind_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if ((alloc_flags & ~((uint32_t)LITENPU_BO_ALLOC_FLAGS_KNOWN_MASK)) != 0u) {
        return LITENPU_ERR_INVALID_ARG;
    }
    *kind_out = ((alloc_flags & (uint32_t)LITENPU_BO_FLAG_DEVICE_ONLY) != 0u)
                    ? LITENPU_MEM_KIND_DEVICE_ONLY
                    : LITENPU_MEM_KIND_HOST_VISIBLE;
    return LITENPU_OK;
}

static inline void litenpu_bo_alloc_caps_init_legacy(
    litenpu_bo_alloc_caps_t *caps_out,
    uint32_t                 mem_is_device_local,
    uint64_t                 max_alloc_bytes)
{
    if (caps_out == NULL) {
        return;
    }
    caps_out->abi_version            = (uint32_t)LITENPU_BO_ALLOC_CAPS_ABI_VERSION;
    caps_out->struct_size            = (uint32_t)sizeof(litenpu_bo_alloc_caps_t);
    caps_out->caps                   = (uint32_t)(LITENPU_BO_CAP_HOST_VISIBLE |
                                                  LITENPU_BO_CAP_SUBVIEW);
    caps_out->supported_alloc_flags  = 0u;
    caps_out->supported_import_flags = 0u;
    caps_out->min_align_bytes        = (uint32_t)LITENPU_ALIGN_BYTES;
    caps_out->userptr_align_bytes    = 0u;
    caps_out->mem_is_device_local    = (mem_is_device_local != 0u) ? 1u : 0u;
    caps_out->max_alloc_bytes        = max_alloc_bytes;
    caps_out->reserved[0]            = 0ULL;
    caps_out->reserved[1]            = 0ULL;
    caps_out->reserved[2]            = 0ULL;
}

/* Versioned Backend Memory Extension (`litenpu_backend_mem_ext_ops_t`, ADR-0016 §2) ------------ */

/*
 * Independent, self-versioned backend memory extension table keeping the frozen
 * `litenpu_backend_ops_t` v1 layout (12 pointers) completely untouched.
 *   - Userspace / bare-metal (`LITENPU_CFG_USE_LINK_TIME_REGISTRY != 0`):
 *     backends may register via `LITENPU_BACKEND_MEM_EXT_SECTION` (mirroring
 *     `LITENPU_BACKEND_SYNC_CAPS_SECTION`) or via the fixed-size explicit table.
 *   - Kernel shared / non-section builds (`LITENPU_CFG_USE_LINK_TIME_REGISTRY == 0`):
 *     callers MUST use `litenpu_backend_mem_ext_register_explicit()` /
 *     `litenpu_backend_mem_ext_lookup()` (or pass an explicit pointer to
 *     `litenpu_backend_mem_ext_resolve()`) without any linker section dependency.
 *   - Absent or invalid extensions (NULL, `abi_version != 1`, mismatched
 *     `struct_size`, or non-zero `reserved0`) resolve to NULL so callers fall
 *     back to legacy host-visible v1 paths and return `LITENPU_ERR_UNSUPPORTED_OP`
 *     for extended operations.
 */
#ifndef LITENPU_BACKEND_MEM_EXT_ABI_VERSION
#define LITENPU_BACKEND_MEM_EXT_ABI_VERSION 1u
#endif
#define LITENPU_BACKEND_MEM_EXT_PTR_FIELDS  8u

typedef struct litenpu_backend_mem_ext_ops {
    uint32_t abi_version;   /* `LITENPU_BACKEND_MEM_EXT_ABI_VERSION` (`1u`) */
    uint32_t struct_size;   /* `sizeof(litenpu_backend_mem_ext_ops_t)` */
    uint32_t caps;          /* Bitmask of `LITENPU_BO_CAP_*` */
    uint32_t reserved0;     /* Must be `0u` */

    int  (*get_alloc_caps)(
        void                    *backend_ctx,
        litenpu_bo_alloc_caps_t *caps_out);

    int  (*mem_alloc_ex)(
        void               *backend_ctx,
        uint64_t            size,
        uint64_t            align,
        uint32_t            usage,
        uint32_t            flags,
        litenpu_mem_kind_t *kind_out,
        litenpu_dev_addr_t *dev_addr_out,
        void              **host_ptr_out,
        void              **mem_handle_out);

    void (*mem_free_ex)(
        void               *backend_ctx,
        void               *mem_handle,
        litenpu_mem_kind_t  kind);

    int  (*mem_write)(
        void       *backend_ctx,
        void       *mem_handle,
        uint64_t    dst_offset,
        const void *src_host,
        uint64_t    size_bytes);

    int  (*mem_read)(
        void     *backend_ctx,
        void     *mem_handle,
        uint64_t  src_offset,
        void     *dst_host,
        uint64_t  size_bytes);

    int  (*mem_import_userptr)(
        void               *backend_ctx,
        uint32_t            usage,
        void               *host_ptr,
        uint64_t            size_bytes,
        uint32_t            flags,
        litenpu_dev_addr_t *dev_addr_out,
        void              **mem_handle_out);

    /* Stage 2B internal DMA-BUF hooks (ADR-0019; internal-only, never exported publicly). */
    int  (*mem_import_dmabuf)(
        void               *backend_ctx,
        int                 fd,
        uint32_t            flags,
        uint64_t           *size_out,
        litenpu_dev_addr_t *dev_addr_out,
        void              **mem_handle_out);

    int  (*mem_export_dmabuf)(
        void     *backend_ctx,
        void     *mem_handle,
        uint32_t  flags,
        int      *fd_out);
} litenpu_backend_mem_ext_ops_t;

#define LITENPU_BACKEND_MEM_EXT_STRUCT_SIZE ((uint32_t)sizeof(litenpu_backend_mem_ext_ops_t))
LITENPU_STATIC_ASSERT(
    sizeof(litenpu_backend_mem_ext_ops_t) ==
        ((4u * sizeof(uint32_t)) + (LITENPU_BACKEND_MEM_EXT_PTR_FIELDS * sizeof(void *))),
    backend_mem_ext_ops_abi_v1_layout);

#define LITENPU_BACKEND_MEM_EXT_SECTION "litenpu_reg_backend_mem_ext"

#ifndef LITENPU_BACKEND_MEM_EXT_EXPLICIT_CAP
#define LITENPU_BACKEND_MEM_EXT_EXPLICIT_CAP 8u
#endif

typedef struct litenpu_backend_mem_ext_registration {
    const litenpu_backend_ops_t         *ops;
    const litenpu_backend_mem_ext_ops_t *ext;
} litenpu_backend_mem_ext_registration_t;

/*
 * Derive section-discovery enablement without redefining
 * `LITENPU_CFG_USE_LINK_TIME_REGISTRY` (owned by `litenpu_runtime_config.h`).
 */
#if defined(LITENPU_CFG_USE_LINK_TIME_REGISTRY)
#define LITENPU_BACKEND_MEM_EXT_USE_SECTION (LITENPU_CFG_USE_LINK_TIME_REGISTRY)
#elif defined(__KERNEL__)
#define LITENPU_BACKEND_MEM_EXT_USE_SECTION 0
#else
#define LITENPU_BACKEND_MEM_EXT_USE_SECTION 1
#endif

#if LITENPU_BACKEND_MEM_EXT_USE_SECTION
#define LITENPU_REGISTER_BACKEND_MEM_EXT(sym, ops_ptr, ext_ptr) \
    static const litenpu_backend_mem_ext_registration_t sym     \
        LITENPU_LINK_SECTION_ENTRY(LITENPU_BACKEND_MEM_EXT_SECTION) = { \
            (ops_ptr),                                          \
            (ext_ptr)                                           \
        }
#else
#define LITENPU_REGISTER_BACKEND_MEM_EXT(sym, ops_ptr, ext_ptr) \
    static inline const litenpu_backend_mem_ext_ops_t *         \
    litenpu_backend_mem_ext_noop_##sym(void)                    \
    {                                                           \
        (void)(ops_ptr);                                        \
        return (ext_ptr);                                       \
    }                                                           \
    typedef char litenpu_backend_mem_ext_reg_noop_##sym[1]
#endif

/* Validate a `litenpu_backend_mem_ext_ops_t` header; returns `ext` if valid, else `NULL`. */
static inline const litenpu_backend_mem_ext_ops_t *litenpu_backend_mem_ext_validate(
    const litenpu_backend_mem_ext_ops_t *ext)
{
    if (ext == NULL) {
        return NULL;
    }
    if (ext->abi_version != (uint32_t)LITENPU_BACKEND_MEM_EXT_ABI_VERSION) {
        return NULL;
    }
    if (ext->struct_size != (uint32_t)sizeof(litenpu_backend_mem_ext_ops_t)) {
        return NULL;
    }
    if (ext->reserved0 != 0u) {
        return NULL;
    }
    return ext;
}

/* Fixed-size, zero-heap explicit registry table for non-section and dynamic backends. */
typedef struct litenpu_backend_mem_ext_table {
    uint32_t                               spin;
    uint32_t                               count;
    litenpu_backend_mem_ext_registration_t entries[LITENPU_BACKEND_MEM_EXT_EXPLICIT_CAP];
} litenpu_backend_mem_ext_table_t;

static inline void litenpu_backend_mem_ext_spin_lock(uint32_t *sp)
{
#if (defined(__GNUC__) || defined(__clang__)) && defined(__GCC_HAVE_SYNC_COMPARE_AND_SWAP_4)
    while (__atomic_exchange_n(sp, 1u, __ATOMIC_ACQUIRE) != 0u) {
        while (__atomic_load_n(sp, __ATOMIC_RELAXED) != 0u) {
#if defined(__x86_64__) || defined(__i386__)
            __builtin_ia32_pause();
#endif
        }
    }
#else
    (void)sp;
#endif
}

static inline void litenpu_backend_mem_ext_spin_unlock(uint32_t *sp)
{
#if (defined(__GNUC__) || defined(__clang__)) && defined(__GCC_HAVE_SYNC_COMPARE_AND_SWAP_4)
    __atomic_store_n(sp, 0u, __ATOMIC_RELEASE);
#else
    (void)sp;
#endif
}

static inline void litenpu_backend_mem_ext_table_reset(
    litenpu_backend_mem_ext_table_t *table)
{
    uint32_t i;
    if (table == NULL) {
        return;
    }
    litenpu_backend_mem_ext_spin_lock(&table->spin);
    for (i = 0u; i < (uint32_t)LITENPU_BACKEND_MEM_EXT_EXPLICIT_CAP; ++i) {
        table->entries[i].ops = NULL;
        table->entries[i].ext = NULL;
    }
    table->count = 0u;
    litenpu_backend_mem_ext_spin_unlock(&table->spin);
}

static inline int litenpu_backend_mem_ext_table_register(
    litenpu_backend_mem_ext_table_t     *table,
    const litenpu_backend_ops_t         *ops,
    const litenpu_backend_mem_ext_ops_t *ext)
{
    uint32_t i;
    uint32_t limit;

    if (table == NULL || ops == NULL || ext == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (litenpu_backend_mem_ext_validate(ext) == NULL) {
        return LITENPU_ERR_BAD_ABI;
    }

    litenpu_backend_mem_ext_spin_lock(&table->spin);
    limit = (table->count < (uint32_t)LITENPU_BACKEND_MEM_EXT_EXPLICIT_CAP)
                ? table->count
                : (uint32_t)LITENPU_BACKEND_MEM_EXT_EXPLICIT_CAP;
    for (i = 0u; i < limit; ++i) {
        if (table->entries[i].ops == ops) {
            int rc = (table->entries[i].ext == ext)
                         ? LITENPU_OK
                         : LITENPU_ERR_INVALID_ARG;
            litenpu_backend_mem_ext_spin_unlock(&table->spin);
            return rc;
        }
    }
    if (limit >= (uint32_t)LITENPU_BACKEND_MEM_EXT_EXPLICIT_CAP) {
        litenpu_backend_mem_ext_spin_unlock(&table->spin);
        return LITENPU_ERR_POOL_EXHAUSTED;
    }
    table->entries[limit].ops = ops;
    table->entries[limit].ext = ext;
    table->count = limit + 1u;
    litenpu_backend_mem_ext_spin_unlock(&table->spin);
    return LITENPU_OK;
}

static inline int litenpu_backend_mem_ext_table_unregister(
    litenpu_backend_mem_ext_table_t *table,
    const litenpu_backend_ops_t     *ops)
{
    uint32_t i;
    uint32_t limit;

    if (table == NULL || ops == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }

    litenpu_backend_mem_ext_spin_lock(&table->spin);
    limit = (table->count < (uint32_t)LITENPU_BACKEND_MEM_EXT_EXPLICIT_CAP)
                ? table->count
                : (uint32_t)LITENPU_BACKEND_MEM_EXT_EXPLICIT_CAP;
    for (i = 0u; i < limit; ++i) {
        if (table->entries[i].ops == ops) {
            uint32_t last = limit - 1u;
            if (i != last) {
                table->entries[i] = table->entries[last];
            }
            table->entries[last].ops = NULL;
            table->entries[last].ext = NULL;
            table->count = last;
            litenpu_backend_mem_ext_spin_unlock(&table->spin);
            return LITENPU_OK;
        }
    }
    litenpu_backend_mem_ext_spin_unlock(&table->spin);
    return LITENPU_ERR_NOT_FOUND;
}

static inline bool litenpu_backend_mem_ext_table_find(
    litenpu_backend_mem_ext_table_t      *table,
    const litenpu_backend_ops_t          *ops,
    const litenpu_backend_mem_ext_ops_t **ext_out)
{
    uint32_t i;
    uint32_t limit;
    bool found = false;
    const litenpu_backend_mem_ext_ops_t *ext = NULL;

    if (ext_out != NULL) {
        *ext_out = NULL;
    }
    if (table == NULL || ops == NULL) {
        return false;
    }

    litenpu_backend_mem_ext_spin_lock(&table->spin);
    limit = (table->count < (uint32_t)LITENPU_BACKEND_MEM_EXT_EXPLICIT_CAP)
                ? table->count
                : (uint32_t)LITENPU_BACKEND_MEM_EXT_EXPLICIT_CAP;
    for (i = 0u; i < limit; ++i) {
        if (table->entries[i].ops == ops) {
            ext = table->entries[i].ext;
            found = true;
            break;
        }
    }
    litenpu_backend_mem_ext_spin_unlock(&table->spin);

    if (found && ext_out != NULL) {
        *ext_out = litenpu_backend_mem_ext_validate(ext);
    }
    return found;
}

static inline const litenpu_backend_mem_ext_ops_t *litenpu_backend_mem_ext_table_lookup(
    litenpu_backend_mem_ext_table_t *table,
    const litenpu_backend_ops_t     *ops)
{
    const litenpu_backend_mem_ext_ops_t *ext = NULL;
    (void)litenpu_backend_mem_ext_table_find(table, ops, &ext);
    return ext;
}

/* Process / module-wide explicit memory-extension registration & dual lookup API. */
int litenpu_backend_mem_ext_register_explicit(
    const litenpu_backend_ops_t         *ops,
    const litenpu_backend_mem_ext_ops_t *ext);

int litenpu_backend_mem_ext_unregister_explicit(
    const litenpu_backend_ops_t         *ops);

const litenpu_backend_mem_ext_ops_t *litenpu_backend_mem_ext_lookup(
    const litenpu_backend_ops_t         *ops);

/*
 * Resolve an extension pointer directly (when supplied explicitly by a kernel/open
 * path) or fall back to `litenpu_backend_mem_ext_lookup(ops)`. Always validates.
 */
static inline const litenpu_backend_mem_ext_ops_t *litenpu_backend_mem_ext_resolve(
    const litenpu_backend_ops_t         *ops,
    const litenpu_backend_mem_ext_ops_t *explicit_ext)
{
    if (explicit_ext != NULL) {
        return litenpu_backend_mem_ext_validate(explicit_ext);
    }
    return litenpu_backend_mem_ext_lookup(ops);
}

/*
 * Single-definition instantiation macro for the process/module-wide registry
 * backing storage and dual lookup functions. Invoked once by `litenpu_bo.c`
 * (strong linkage across Linux, bare-metal, and kernel shared builds) and as a
 * weak fallback in `linux_backends_init.c` for pre-D1.1b Linux links.
 */
#if LITENPU_BACKEND_MEM_EXT_USE_SECTION
#define LITENPU_DEFINE_BACKEND_MEM_EXT_REGISTRY_WITH_ATTR(linkage_attr) \
    static const litenpu_backend_mem_ext_registration_t \
        g_litenpu_backend_mem_ext_sentinel \
        LITENPU_LINK_SECTION_ENTRY(LITENPU_BACKEND_MEM_EXT_SECTION) = { NULL, NULL }; \
    extern const litenpu_backend_mem_ext_registration_t \
        __start_litenpu_reg_backend_mem_ext[]; \
    extern const litenpu_backend_mem_ext_registration_t \
        __stop_litenpu_reg_backend_mem_ext[]; \
    static litenpu_backend_mem_ext_table_t g_litenpu_backend_mem_ext_explicit_table; \
    linkage_attr int litenpu_backend_mem_ext_register_explicit( \
        const litenpu_backend_ops_t *ops, \
        const litenpu_backend_mem_ext_ops_t *ext) \
    { \
        return litenpu_backend_mem_ext_table_register( \
            &g_litenpu_backend_mem_ext_explicit_table, ops, ext); \
    } \
    linkage_attr int litenpu_backend_mem_ext_unregister_explicit( \
        const litenpu_backend_ops_t *ops) \
    { \
        return litenpu_backend_mem_ext_table_unregister( \
            &g_litenpu_backend_mem_ext_explicit_table, ops); \
    } \
    linkage_attr const litenpu_backend_mem_ext_ops_t *litenpu_backend_mem_ext_lookup( \
        const litenpu_backend_ops_t *ops) \
    { \
        const litenpu_backend_mem_ext_ops_t *found = NULL; \
        const litenpu_backend_mem_ext_registration_t *entry; \
        if (ops == NULL) { \
            return NULL; \
        } \
        if (litenpu_backend_mem_ext_table_find( \
                &g_litenpu_backend_mem_ext_explicit_table, ops, &found)) { \
            return found; \
        } \
        for (entry = __start_litenpu_reg_backend_mem_ext; \
             entry < __stop_litenpu_reg_backend_mem_ext; \
             ++entry) { \
            if (entry->ops == ops) { \
                return litenpu_backend_mem_ext_validate(entry->ext); \
            } \
        } \
        return NULL; \
    }
#else
#define LITENPU_DEFINE_BACKEND_MEM_EXT_REGISTRY_WITH_ATTR(linkage_attr) \
    static litenpu_backend_mem_ext_table_t g_litenpu_backend_mem_ext_explicit_table; \
    linkage_attr int litenpu_backend_mem_ext_register_explicit( \
        const litenpu_backend_ops_t *ops, \
        const litenpu_backend_mem_ext_ops_t *ext) \
    { \
        return litenpu_backend_mem_ext_table_register( \
            &g_litenpu_backend_mem_ext_explicit_table, ops, ext); \
    } \
    linkage_attr int litenpu_backend_mem_ext_unregister_explicit( \
        const litenpu_backend_ops_t *ops) \
    { \
        return litenpu_backend_mem_ext_table_unregister( \
            &g_litenpu_backend_mem_ext_explicit_table, ops); \
    } \
    linkage_attr const litenpu_backend_mem_ext_ops_t *litenpu_backend_mem_ext_lookup( \
        const litenpu_backend_ops_t *ops) \
    { \
        const litenpu_backend_mem_ext_ops_t *found = NULL; \
        if (ops == NULL) { \
            return NULL; \
        } \
        if (litenpu_backend_mem_ext_table_find( \
                &g_litenpu_backend_mem_ext_explicit_table, ops, &found)) { \
            return found; \
        } \
        return NULL; \
    }
#endif

#define LITENPU_DEFINE_BACKEND_MEM_EXT_REGISTRY() \
    LITENPU_DEFINE_BACKEND_MEM_EXT_REGISTRY_WITH_ATTR(extern)

/* Explicit platform-layer hooks: pull/register Linux backend objects and resolve policy. */
int litenpu_platform_register_defaults(void);
const litenpu_platform_policy_t *litenpu_get_platform_policy(void);

#ifdef __cplusplus
}
#endif

#endif /* LITENPU_DRV_BACKEND_H */
