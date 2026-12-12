/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Strictly Freestanding C99 internal shared state, zero-malloc static pool constants,
 * cross-unit lifecycle hooks, and mock backend configuration / fault-injection helpers.
 */

#ifndef LITENPU_DRV_INTERNAL_H
#define LITENPU_DRV_INTERNAL_H

#include "litenpu_types.h"

#include "litenpu_backend.h"
#include "litenpu_cmd_builder.h"
#include "litenpu_driver.h"
#include "litenpu_hw_regs.h"
#include "litenpu_scheduler.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Built-In Zero-Malloc Static Fallback Pool Capacities ----------------------------------------- */

#if defined(LITENPU_PROFILE_BAREMETAL) && (LITENPU_PROFILE_BAREMETAL > 0)
#ifndef LITENPU_DEFAULT_MAX_DEVICES
#define LITENPU_DEFAULT_MAX_DEVICES   1u
#endif
#ifndef LITENPU_DEFAULT_BO_SLOTS
#define LITENPU_DEFAULT_BO_SLOTS      64u
#endif
#ifndef LITENPU_DEFAULT_JOB_SLOTS
#define LITENPU_DEFAULT_JOB_SLOTS     32u
#endif
#ifndef LITENPU_DEFERRED_QUEUE_CAP
#define LITENPU_DEFERRED_QUEUE_CAP    4u
#endif
#ifndef LITENPU_DEFERRED_DESC_CAP
#define LITENPU_DEFERRED_DESC_CAP     0u
#endif
#endif

#ifndef LITENPU_DEFAULT_MAX_DEVICES
#define LITENPU_DEFAULT_MAX_DEVICES   4u
#endif

#ifndef LITENPU_DEFAULT_BO_SLOTS
#define LITENPU_DEFAULT_BO_SLOTS      128u
#endif

#ifndef LITENPU_DEFAULT_JOB_SLOTS
#define LITENPU_DEFAULT_JOB_SLOTS     128u
#endif

#ifndef LITENPU_MAX_BACKEND_SCHEMES
#define LITENPU_MAX_BACKEND_SCHEMES   8u
#endif

#ifndef LITENPU_DEFERRED_QUEUE_CAP
#define LITENPU_DEFERRED_QUEUE_CAP    16u
#endif

#ifndef LITENPU_DEFERRED_DESC_CAP
#define LITENPU_DEFERRED_DESC_CAP     1024u
#endif

#ifndef LITENPU_DEFAULT_DYN_BO_SLOTS
#define LITENPU_DEFAULT_DYN_BO_SLOTS  256u
#endif

#ifndef LITENPU_DEFAULT_DYN_JOB_SLOTS
#define LITENPU_DEFAULT_DYN_JOB_SLOTS 256u
#endif

#ifndef LITENPU_DEFAULT_DYN_DEF_QUEUE
#define LITENPU_DEFAULT_DYN_DEF_QUEUE 64u
#endif

#ifndef LITENPU_DEFAULT_WAIT_TIMEOUT_MS
#define LITENPU_DEFAULT_WAIT_TIMEOUT_MS 5000u
#endif

/* Job Slot Internal Dispatch State (`litenpu_sched_job_slot_t.reserved[0]`) -------------------- */

#define LITENPU_JOB_SLOT_DISPATCHED   0u
#define LITENPU_JOB_SLOT_QUEUED       1u
#define LITENPU_JOB_SLOT_STREAMING    2u

/* Freestanding Atomic Spinlock (Zero OS Headers, TSAN-Clean on Host, Safe on `rv32im`) --------- */

static inline void litenpu_drv_spin_init(uint32_t *sp)
{
#if (defined(__GNUC__) || defined(__clang__)) && defined(__GCC_HAVE_SYNC_COMPARE_AND_SWAP_4)
    __atomic_store_n(sp, 0u, __ATOMIC_RELAXED);
#else
    *sp = 0u;
#endif
}

static inline void litenpu_drv_spin_lock(uint32_t *sp)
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

static inline void litenpu_drv_spin_unlock(uint32_t *sp)
{
#if (defined(__GNUC__) || defined(__clang__)) && defined(__GCC_HAVE_SYNC_COMPARE_AND_SWAP_4)
    __atomic_store_n(sp, 0u, __ATOMIC_RELEASE);
#else
    (void)sp;
#endif
}

/* Freestanding Memory & ASCII Helpers (Zero `<string.h>` Dependency) --------------------------- */

static inline void litenpu_drv_memzero(void *dst, size_t n)
{
    uint8_t *d = (uint8_t *)dst;
    size_t i;
    for (i = 0u; i < n; ++i) {
        d[i] = 0u;
    }
}

static inline void litenpu_drv_memcpy(void *dst, const void *src, size_t n)
{
    uint8_t       *d = (uint8_t *)dst;
    const uint8_t *s = (const uint8_t *)src;
    size_t i;
    for (i = 0u; i < n; ++i) {
        d[i] = s[i];
    }
}

static inline char litenpu_drv_tolower(char c)
{
    if (c >= 'A' && c <= 'Z') {
        return (char)(c + ('a' - 'A'));
    }
    return c;
}

static inline bool litenpu_drv_scheme_eq(const char *s, size_t len, const char *target)
{
    size_t i;
    if (s == NULL || target == NULL || len == 0u) {
        return false;
    }
    for (i = 0u; i < len; ++i) {
        if (target[i] == '\0') {
            return false;
        }
        if (litenpu_drv_tolower(s[i]) != litenpu_drv_tolower(target[i])) {
            return false;
        }
    }
    return (target[len] == '\0');
}

/* Dynamic BO Metadata Chunk Node (Pointer-Stable Growth When `hooks.host_alloc != NULL`) ------ */

typedef struct litenpu_bo_chunk {
    struct litenpu_bo_chunk *next;
    uint32_t                 cap;
    litenpu_bo_t            *slots;
} litenpu_bo_chunk_t;

/* Deferred Software Priority Queue Entry (When Hardware `CommandRing v2` Is Backpressured) ----- */

typedef struct {
    uint64_t                job_id;
    uint32_t                job_slot_idx;
    uint32_t                core_id;
    uint32_t                desc_offset;  /* Offset inside `dev->deferred_descs` when `dyn_descs == NULL` */
    uint32_t                desc_count;   /* Number of 64B descriptors staged (relocs pre-applied) */
    litenpu_hw_tile_desc_t *dyn_descs;    /* Dynamically allocated copy when `hooks.host_alloc != NULL` */
    litenpu_binding_table_t bindings;
    bool                    has_bindings;
    uint8_t                 priority;     /* `litenpu_sched_prio_t` (`HIGH=2 > NORMAL=1 > LOW=0`) */
    uint8_t                 in_use;       /* `0` = free, `1` = queued, `2` = pinned for streaming */
} litenpu_deferred_job_t;

/* Per-Core Runtime & `CommandRing v2` State ---------------------------------------------------- */

typedef struct {
    litenpu_core_caps_t           caps;
    uint64_t                      onchip_bump_off;
    litenpu_hw_tile_desc_t       *ring_host;
    litenpu_dev_addr_t            ring_dev_addr;
    uint64_t                      ring_alloc_bytes;
    uint32_t                      ring_size;
    uint32_t                      ring_mask;
    uint8_t                       ring_order;
    bool                          ring_is_static_pool;
    uint32_t                      sw_wptr;
    uint32_t                      hw_rptr;
    uint32_t                      next_fence_seq;
    uint32_t                      hw_completed_seq;
    uint32_t                      queued_descs;
    uint32_t                      active_jobs;
    uint32_t                      reset_epoch;
    uint32_t                      wd_last_rptr;
    uint32_t                      wd_last_perf_cyc;
    uint64_t                      wd_last_progress_us;
    litenpu_dev_addr_t            cached_base_addrs[LITENPU_NUM_BINDABLE_SPACES];
    uint8_t                       cached_base_valid_mask;
    bool                          stream_active;
    uint64_t                      stream_job_id;
    uint32_t                      stream_job_slot_idx;
    litenpu_hw_tile_desc_t       *stream_descs_owned;
    const litenpu_hw_tile_desc_t *stream_descs_const;
    const litenpu_cmd_graph_t    *stream_graph;
    int32_t                       stream_deferred_q_idx;
    uint32_t                      stream_num_descs;
    uint32_t                      stream_cursor;
    litenpu_binding_table_t       stream_bindings;
    bool                          stream_has_bindings;
    bool                          stream_base_restore_raw0;
    uint8_t                       stream_base_pending_mask;
    bool                          stream_need_nop_fence;
    bool                          stream_nop_emitted;
    uint32_t                      stream_submit_flags;
    litenpu_core_sched_stats_t    stats;
} litenpu_core_state_t;

/* Unified Device Instance (`struct litenpu_device`) -------------------------------------------- */

struct litenpu_device {
    const litenpu_backend_ops_t *ops;
    void                        *bctx;
    bool                         owns_bctx;
    bool                         enable_irqs;
    bool                         override_dma_timeout;
    uint32_t                     dma_timeout_cycles;
    uint32_t                     default_timeout_ms;
    uint32_t                     watchdog_stall_ms;
    uint32_t                     max_inflight_dma_cores;
    uint8_t                      requested_ring_order;

    litenpu_platform_hooks_t     hooks;
    void                        *os_mtx;
    bool                         owns_heap_dev;
    bool                         bo_pools_dynamic;
    bool                         job_slots_dynamic;
    bool                         deferred_dynamic;
    litenpu_bo_chunk_t          *bo_chunks;

    int32_t                      static_dev_slot;
    int32_t                      static_bo_pool_slot;
    int32_t                      static_job_pool_slot;
    int32_t                      static_def_pool_slot;

    LITENPU_LOCK_T               lock;
    uint32_t                     spin;

    uint32_t                     num_cores;
    uint32_t                     rr_cursor;
    uint64_t                     next_job_id;
    uint32_t                     job_alloc_cursor;
    int32_t                      free_job_head;
    int32_t                      retired_job_head;
    int32_t                      retired_job_tail;

    uint32_t                     total_watchdog_resets;
    uint64_t                     total_submitted_jobs;
    uint64_t                     total_completed_jobs;
    uint64_t                     total_failed_jobs;

    litenpu_bo_t                *bo_slots;
    uint32_t                     bo_slot_cap;

    litenpu_sched_job_slot_t    *job_slots;
    uint32_t                     job_slot_cap;

    litenpu_hw_tile_desc_t      *deferred_descs;
    uint32_t                     deferred_desc_cap;
    uint32_t                     deferred_desc_head;
    uint32_t                     deferred_desc_used;
    litenpu_deferred_job_t      *deferred_queue;
    uint32_t                     deferred_queue_cap;
    litenpu_deferred_job_t       static_deferred_queue[LITENPU_DEFERRED_QUEUE_CAP];
    uint32_t                     deferred_job_count;

    litenpu_core_state_t         cores[LITENPU_MAX_CORES];
};

static inline void litenpu_dev_lock(litenpu_device_t *dev)
{
    if (dev->hooks.mutex_lock != NULL && dev->os_mtx != NULL) {
        dev->hooks.mutex_lock(dev->hooks.user_ctx, dev->os_mtx);
    } else {
        LITENPU_LOCK_ACQUIRE(&dev->lock);
        litenpu_drv_spin_lock(&dev->spin);
    }
}

static inline void litenpu_dev_unlock(litenpu_device_t *dev)
{
    if (dev->hooks.mutex_unlock != NULL && dev->os_mtx != NULL) {
        dev->hooks.mutex_unlock(dev->hooks.user_ctx, dev->os_mtx);
    } else {
        litenpu_drv_spin_unlock(&dev->spin);
        LITENPU_LOCK_RELEASE(&dev->lock);
    }
}

static inline int32_t litenpu_job_slot_get_next(const litenpu_sched_job_slot_t *slot)
{
    int32_t next_idx = -1;
    litenpu_drv_memcpy(&next_idx, &slot->reserved[2], sizeof(next_idx));
    return next_idx;
}

static inline void litenpu_job_slot_set_next(litenpu_sched_job_slot_t *slot, int32_t next_idx)
{
    litenpu_drv_memcpy(&slot->reserved[2], &next_idx, sizeof(next_idx));
}

/* Cross-Unit Internal Driver / Scheduler Hooks ------------------------------------------------- */

int  litenpu_register_backend(const char *scheme, const litenpu_backend_ops_t *ops);

int  litenpu_sched_init_device(litenpu_device_t *dev, const litenpu_device_cfg_t *cfg);
void litenpu_sched_shutdown_device(litenpu_device_t *dev);
int  litenpu_sched_ensure_kernel_graph(
    litenpu_device_t          *dev,
    const litenpu_cmd_graph_t *graph,
    uint32_t                  *handle_out);
int  litenpu_sched_reset_core_locked(
    litenpu_device_t *dev,
    uint32_t          core_id,
    bool              is_watchdog,
    int32_t           primary_err_rc,
    uint32_t          fault_wptr,
    bool              has_fault_wptr);

/* Mock Backend Configuration, Factory & Fault-Injection Hooks (`backend_mock.c`) --------------- */

/* Optional mock fault-injection CSR offset (`reg_write32(bctx, core_id, 0xDC, err_status_mask)`). */
#define LITENPU_MOCK_REG_FAULT_INJECT 0xDCu

typedef struct {
    uint32_t           num_cores;           /* `0` -> `1` (`1..LITENPU_MAX_CORES`) */
    litenpu_dev_addr_t dev_base_addr;       /* Simulated 64-bit VRAM physical start (e.g. `0x200000000ULL`) */
    bool               has_dev_base_addr;   /* When true, honors `dev_base_addr` even if `0` */
    uint64_t           vram_bytes;          /* `0` -> `4 GiB` (`0x100000000ULL`) */
    uint32_t           onchip_kb;           /* `0` -> `64` KiB (`use_zero_onchip` forces `0` KiB) */
    bool               use_zero_onchip;     /* Explicitly synthesize `0` KiB on-chip scratchpad */
    uint8_t            mem_is_device_local; /* `1` = separate host/dev buffers (`bo_sync`), `0` = shared */
    bool               has_mem_local;       /* When true, uses `mem_is_device_local` */
    uint32_t           feature_mask;        /* `0` -> `LITENPU_FEAT_FULL` unless `has_feature_mask` */
    bool               has_feature_mask;
    uint32_t           dtype_mask;          /* `0` -> derived from `feature_mask` */
    uint8_t            simd_k;              /* `0` -> `8` */
    uint8_t            lanes_n;             /* `0` -> `8` */
    uint8_t            dma_bytes;           /* `0` -> `16` */
    uint8_t            tile_m;              /* `0` -> `16` */
    uint8_t            tile_n;              /* `0` -> `16` */
    uint8_t            tile_k;              /* `0` -> `16` */
    uint8_t            cmdq_fifo_depth;     /* `0` -> `32` */
    uint8_t            max_ring_order;      /* `0` -> `16` */
    uint8_t            phys_addr_bits;      /* `0` -> `48` */
    litenpu_dev_addr_t dma_phys_offset;     /* CPU phys -> DMA offset */
} litenpu_mock_cfg_t;

static inline void litenpu_mock_cfg_init_default(litenpu_mock_cfg_t *mcfg)
{
    if (mcfg == NULL) {
        return;
    }
    litenpu_drv_memzero(mcfg, sizeof(*mcfg));
    mcfg->num_cores           = 1u;
    mcfg->dev_base_addr       = 0x10000000ULL;
    mcfg->has_dev_base_addr   = true;
    mcfg->vram_bytes          = 0x100000000ULL;
    mcfg->onchip_kb           = 64u;
    mcfg->mem_is_device_local = 0u;
    mcfg->has_mem_local       = true;
    mcfg->feature_mask        = LITENPU_FEAT_FULL;
    mcfg->has_feature_mask    = true;
    mcfg->simd_k              = 8u;
    mcfg->lanes_n             = 8u;
    mcfg->dma_bytes           = 16u;
    mcfg->tile_m              = 16u;
    mcfg->tile_n              = 16u;
    mcfg->tile_k              = 16u;
    mcfg->cmdq_fifo_depth     = 32u;
    mcfg->max_ring_order      = (uint8_t)LITENPU_CMDQ_MAX_RING_ORDER;
    mcfg->phys_addr_bits      = (uint8_t)LITENPU_PHYS_ADDR_BITS;
}

const litenpu_backend_ops_t *litenpu_backend_mock_ops(void);

int litenpu_mock_bctx_inject_error(
    void    *bctx,
    uint32_t core_id,
    uint32_t err_status_mask,
    uint32_t trigger_after_descs);

int litenpu_mock_inject_error(
    litenpu_device_t *dev,
    uint32_t          core_id,
    uint32_t          err_status_mask,
    uint32_t          trigger_after_descs);

#ifdef __cplusplus
}
#endif

#endif /* LITENPU_DRV_INTERNAL_H */
