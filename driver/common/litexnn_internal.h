/*
 * This file is part of LiteXNN.
 *
 * Copyright (c) 2026 LiteXNN Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Strictly Freestanding C99 internal shared state, zero-malloc static pool constants,
 * cross-unit lifecycle hooks, and mock backend configuration / fault-injection helpers.
 */

#ifndef LITEXNN_DRV_INTERNAL_H
#define LITEXNN_DRV_INTERNAL_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "litexnn_backend.h"
#include "litexnn_cmd_builder.h"
#include "litexnn_driver.h"
#include "litexnn_hw_regs.h"
#include "litexnn_scheduler.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Built-In Zero-Malloc Static Fallback Pool Capacities ----------------------------------------- */

#ifndef LITEXNN_DEFAULT_MAX_DEVICES
#define LITEXNN_DEFAULT_MAX_DEVICES   4u
#endif

#ifndef LITEXNN_DEFAULT_BO_SLOTS
#define LITEXNN_DEFAULT_BO_SLOTS      128u
#endif

#ifndef LITEXNN_DEFAULT_JOB_SLOTS
#define LITEXNN_DEFAULT_JOB_SLOTS     128u
#endif

#ifndef LITEXNN_MAX_BACKEND_SCHEMES
#define LITEXNN_MAX_BACKEND_SCHEMES   8u
#endif

#ifndef LITEXNN_DEFERRED_QUEUE_CAP
#define LITEXNN_DEFERRED_QUEUE_CAP    16u
#endif

#ifndef LITEXNN_DEFERRED_DESC_CAP
#define LITEXNN_DEFERRED_DESC_CAP     256u
#endif

#ifndef LITEXNN_DEFAULT_WAIT_TIMEOUT_MS
#define LITEXNN_DEFAULT_WAIT_TIMEOUT_MS 5000u
#endif

/* Job Slot Internal Dispatch State (`litexnn_sched_job_slot_t.reserved[0]`) -------------------- */

#define LITEXNN_JOB_SLOT_DISPATCHED   0u
#define LITEXNN_JOB_SLOT_QUEUED       1u

/* Freestanding Atomic Spinlock (Zero OS Headers, TSAN-Clean on Host, Safe on `rv32im`) --------- */

static inline void litexnn_drv_spin_init(uint32_t *sp)
{
#if (defined(__GNUC__) || defined(__clang__)) && defined(__GCC_HAVE_SYNC_COMPARE_AND_SWAP_4)
    __atomic_store_n(sp, 0u, __ATOMIC_RELAXED);
#else
    *sp = 0u;
#endif
}

static inline void litexnn_drv_spin_lock(uint32_t *sp)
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

static inline void litexnn_drv_spin_unlock(uint32_t *sp)
{
#if (defined(__GNUC__) || defined(__clang__)) && defined(__GCC_HAVE_SYNC_COMPARE_AND_SWAP_4)
    __atomic_store_n(sp, 0u, __ATOMIC_RELEASE);
#else
    (void)sp;
#endif
}

/* Freestanding Memory & ASCII Helpers (Zero `<string.h>` Dependency) --------------------------- */

static inline void litexnn_drv_memzero(void *dst, size_t n)
{
    uint8_t *d = (uint8_t *)dst;
    size_t i;
    for (i = 0u; i < n; ++i) {
        d[i] = 0u;
    }
}

static inline void litexnn_drv_memcpy(void *dst, const void *src, size_t n)
{
    uint8_t       *d = (uint8_t *)dst;
    const uint8_t *s = (const uint8_t *)src;
    size_t i;
    for (i = 0u; i < n; ++i) {
        d[i] = s[i];
    }
}

static inline char litexnn_drv_tolower(char c)
{
    if (c >= 'A' && c <= 'Z') {
        return (char)(c + ('a' - 'A'));
    }
    return c;
}

static inline bool litexnn_drv_scheme_eq(const char *s, size_t len, const char *target)
{
    size_t i;
    if (s == NULL || target == NULL || len == 0u) {
        return false;
    }
    for (i = 0u; i < len; ++i) {
        if (target[i] == '\0') {
            return false;
        }
        if (litexnn_drv_tolower(s[i]) != litexnn_drv_tolower(target[i])) {
            return false;
        }
    }
    return (target[len] == '\0');
}

/* Deferred Software Priority Queue Entry (When Hardware `CommandRing v2` Is Backpressured) ----- */

typedef struct {
    uint64_t                job_id;
    uint32_t                job_slot_idx;
    uint32_t                core_id;
    uint32_t                desc_offset;  /* Offset inside `dev->deferred_descs` */
    uint32_t                desc_count;   /* Number of 64B descriptors staged (relocs pre-applied) */
    litexnn_binding_table_t bindings;
    bool                    has_bindings;
    uint8_t                 priority;     /* `litexnn_sched_prio_t` (`HIGH=2 > NORMAL=1 > LOW=0`) */
    uint8_t                 in_use;
} litexnn_deferred_job_t;

/* Per-Core Runtime & `CommandRing v2` State ---------------------------------------------------- */

typedef struct {
    litexnn_core_caps_t        caps;
    uint64_t                   onchip_bump_off;
    litexnn_hw_tile_desc_t    *ring_host;
    litexnn_dev_addr_t         ring_dev_addr;
    uint64_t                   ring_alloc_bytes;
    uint32_t                   ring_size;
    uint32_t                   ring_mask;
    uint8_t                    ring_order;
    bool                       ring_is_static_pool;
    uint32_t                   sw_wptr;
    uint32_t                   hw_rptr;
    uint32_t                   next_fence_seq;
    uint32_t                   hw_completed_seq;
    uint32_t                   queued_descs;
    uint32_t                   reset_epoch;
    litexnn_dev_addr_t         cached_base_addrs[LITEXNN_NUM_BINDABLE_SPACES];
    uint8_t                    cached_base_valid_mask;
    litexnn_core_sched_stats_t stats;
} litexnn_core_state_t;

/* Unified Device Instance (`struct litexnn_device`) -------------------------------------------- */

struct litexnn_device {
    const litexnn_backend_ops_t *ops;
    void                        *bctx;
    bool                         owns_bctx;
    bool                         enable_irqs;
    bool                         override_dma_timeout;
    uint32_t                     dma_timeout_cycles;
    uint32_t                     default_timeout_ms;
    uint8_t                      requested_ring_order;

    int32_t                      static_dev_slot;
    int32_t                      static_bo_pool_slot;
    int32_t                      static_job_pool_slot;
    int32_t                      static_def_pool_slot;

    LITEXNN_LOCK_T               lock;
    uint32_t                     spin;

    uint32_t                     num_cores;
    uint32_t                     rr_cursor;
    uint64_t                     next_job_id;
    uint32_t                     job_alloc_cursor;

    uint32_t                     total_watchdog_resets;
    uint64_t                     total_submitted_jobs;
    uint64_t                     total_completed_jobs;
    uint64_t                     total_failed_jobs;

    litexnn_bo_t                *bo_slots;
    uint32_t                     bo_slot_cap;

    litexnn_sched_job_slot_t    *job_slots;
    uint32_t                     job_slot_cap;

    litexnn_hw_tile_desc_t      *deferred_descs;
    uint32_t                     deferred_desc_cap;
    uint32_t                     deferred_desc_head;
    uint32_t                     deferred_desc_used;
    litexnn_deferred_job_t       deferred_queue[LITEXNN_DEFERRED_QUEUE_CAP];
    uint32_t                     deferred_job_count;

    litexnn_core_state_t         cores[LITEXNN_MAX_CORES];
};

static inline void litexnn_dev_lock(litexnn_device_t *dev)
{
    LITEXNN_LOCK_ACQUIRE(&dev->lock);
    litexnn_drv_spin_lock(&dev->spin);
}

static inline void litexnn_dev_unlock(litexnn_device_t *dev)
{
    litexnn_drv_spin_unlock(&dev->spin);
    LITEXNN_LOCK_RELEASE(&dev->lock);
}

/* Cross-Unit Internal Driver / Scheduler Hooks ------------------------------------------------- */

int  litexnn_register_backend(const char *scheme, const litexnn_backend_ops_t *ops);

int  litexnn_sched_init_device(litexnn_device_t *dev, const litexnn_device_cfg_t *cfg);
void litexnn_sched_shutdown_device(litexnn_device_t *dev);
int  litexnn_sched_reset_core_locked(
    litexnn_device_t *dev,
    uint32_t          core_id,
    bool              is_watchdog,
    int32_t           primary_err_rc,
    uint32_t          fault_wptr,
    bool              has_fault_wptr);

/* Mock Backend Configuration, Factory & Fault-Injection Hooks (`backend_mock.c`) --------------- */

/* Optional mock fault-injection CSR offset (`reg_write32(bctx, core_id, 0xDC, err_status_mask)`). */
#define LITEXNN_MOCK_REG_FAULT_INJECT 0xDCu

typedef struct {
    uint32_t           num_cores;           /* `0` -> `1` (`1..LITEXNN_MAX_CORES`) */
    litexnn_dev_addr_t dev_base_addr;       /* Simulated 64-bit VRAM physical start (e.g. `0x200000000ULL`) */
    bool               has_dev_base_addr;   /* When true, honors `dev_base_addr` even if `0` */
    uint64_t           vram_bytes;          /* `0` -> `4 GiB` (`0x100000000ULL`) */
    uint32_t           onchip_kb;           /* `0` -> `64` KiB (`use_zero_onchip` forces `0` KiB) */
    bool               use_zero_onchip;     /* Explicitly synthesize `0` KiB on-chip scratchpad */
    uint8_t            mem_is_device_local; /* `1` = separate host/dev buffers (`bo_sync`), `0` = shared */
    bool               has_mem_local;       /* When true, uses `mem_is_device_local` */
    uint32_t           feature_mask;        /* `0` -> `LITEXNN_FEAT_FULL` unless `has_feature_mask` */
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
    litexnn_dev_addr_t dma_phys_offset;     /* CPU phys -> DMA offset */
} litexnn_mock_cfg_t;

static inline void litexnn_mock_cfg_init_default(litexnn_mock_cfg_t *mcfg)
{
    if (mcfg == NULL) {
        return;
    }
    litexnn_drv_memzero(mcfg, sizeof(*mcfg));
    mcfg->num_cores           = 1u;
    mcfg->dev_base_addr       = 0x10000000ULL;
    mcfg->has_dev_base_addr   = true;
    mcfg->vram_bytes          = 0x100000000ULL;
    mcfg->onchip_kb           = 64u;
    mcfg->mem_is_device_local = 0u;
    mcfg->has_mem_local       = true;
    mcfg->feature_mask        = LITEXNN_FEAT_FULL;
    mcfg->has_feature_mask    = true;
    mcfg->simd_k              = 8u;
    mcfg->lanes_n             = 8u;
    mcfg->dma_bytes           = 16u;
    mcfg->tile_m              = 16u;
    mcfg->tile_n              = 16u;
    mcfg->tile_k              = 16u;
    mcfg->cmdq_fifo_depth     = 32u;
    mcfg->max_ring_order      = (uint8_t)LITEXNN_CMDQ_MAX_RING_ORDER;
    mcfg->phys_addr_bits      = (uint8_t)LITEXNN_PHYS_ADDR_BITS;
}

const litexnn_backend_ops_t *litexnn_backend_mock_ops(void);

int litexnn_mock_bctx_inject_error(
    void    *bctx,
    uint32_t core_id,
    uint32_t err_status_mask,
    uint32_t trigger_after_descs);

int litexnn_mock_inject_error(
    litexnn_device_t *dev,
    uint32_t          core_id,
    uint32_t          err_status_mask,
    uint32_t          trigger_after_descs);

#ifdef __cplusplus
}
#endif

#endif /* LITEXNN_DRV_INTERNAL_H */
