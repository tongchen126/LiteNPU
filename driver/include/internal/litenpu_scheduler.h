/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Freestanding C99 multi-core `CommandRing v2` job scheduler, 64-bit `AddrSpaceID`
 * binding tables, wrap-safe `IRQ_FENCE` completion fences, load-balanced core
 * dispatch, and per-core watchdog `soft_reset` fault recovery telemetry.
 */

#ifndef LITENPU_DRV_SCHEDULER_H
#define LITENPU_DRV_SCHEDULER_H

#include "litenpu_types.h"

#include "litenpu_backend.h"
#include "litenpu_cmd_builder.h"
#include "litenpu_driver.h"
#include "litenpu_hw_regs.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Scheduler Priority Levels, Core Affinity & Poll Return States -------------------------------- */

typedef enum {
    LITENPU_PRIO_LOW    = 0,
    LITENPU_PRIO_NORMAL = 1,
    LITENPU_PRIO_HIGH   = 2
} litenpu_sched_prio_t;

#define LITENPU_CORE_ANY                 0xFFFFFFFFu

#define LITENPU_POLL_PENDING             0 /* Fence still in-flight on hardware `CommandRing v2` */
#define LITENPU_POLL_DONE                1 /* Fence retired and all DMA writes drained */

#define LITENPU_SUBMIT_FLAG_NONE         0u
#define LITENPU_SUBMIT_FLAG_SINGLE_TILE  (1u << 0) /* Force CSR single-tile dispatch (A/B debug) */
#define LITENPU_SUBMIT_FLAG_KEEP_BASES   (1u << 1) /* Elide `OP_SET_BASE` when `BASE_REG[s]` already matches */

/* 64-Bit Logical Address Space Binding Table (`AddrSpaceID 0..6`) ------------------------------ */

#define LITENPU_NUM_BINDABLE_SPACES      7u /* `SPACE_RAW (0)` .. `SPACE_LUT (6)`; `7` is internal `ONCHIP` */

typedef struct {
    litenpu_dev_addr_t base_addrs[LITENPU_NUM_BINDABLE_SPACES]; /* 64-bit DMA physical base per `AddrSpaceID 0..6` */
    uint8_t            valid_mask;                              /* Bit `s` = 1 when `base_addrs[s]` is bound */
    uint8_t            reserved[7];
} litenpu_binding_table_t;

static inline void litenpu_binding_init(litenpu_binding_table_t *bt)
{
    size_t i;
    if (bt == NULL) {
        return;
    }
    for (i = 0u; i < LITENPU_NUM_BINDABLE_SPACES; ++i) {
        bt->base_addrs[i] = 0ULL;
    }
    bt->valid_mask = 0u;
    for (i = 0u; i < 7u; ++i) {
        bt->reserved[i] = 0u;
    }
}

static inline int litenpu_binding_set_addr(
    litenpu_binding_table_t *bt,
    uint8_t                  space_id,
    litenpu_dev_addr_t       base_addr)
{
    if (bt == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (space_id >= LITENPU_NUM_BINDABLE_SPACES) {
        return LITENPU_ERR_INVALID_ARG;
    }
    bt->base_addrs[space_id] = base_addr;
    bt->valid_mask           = (uint8_t)(bt->valid_mask | (uint8_t)(1u << space_id));
    return LITENPU_OK;
}

static inline int litenpu_binding_set_bo(
    litenpu_binding_table_t *bt,
    uint8_t                  space_id,
    const litenpu_bo_t      *bo)
{
    if (bt == NULL || bo == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (bo->space_id == (uint8_t)LITENPU_SPACE_ONCHIP || space_id >= LITENPU_NUM_BINDABLE_SPACES) {
        return LITENPU_ERR_INVALID_ARG;
    }
    return litenpu_binding_set_addr(bt, space_id, bo->dev_addr);
}

/* Completion Fence, Static Job Tracking Slot & Submission Options ------------------------------ */

typedef struct {
    uint32_t core_id;     /* Assigned core `[0 .. num_cores - 1]` */
    uint32_t target_seq;  /* Monotonic `cmdq.completed_seq` value retired by this job's `IRQ_FENCE` */
    uint64_t job_id;      /* Monotonic driver-wide 64-bit job identifier */
    uint32_t reset_epoch; /* Core `soft_reset` epoch at submission time (detects watchdog recovery) */
    uint32_t reserved;
} litenpu_fence_t;

/*
 * Static job/fence tracking slot (`litenpu_sched_job_slot_t`).
 * Exposed transparently so bare-metal callers can inject static arrays via `litenpu_pool_cfg_t.job_slots`.
 */
struct litenpu_sched_job_slot {
    uint64_t job_id;
    uint64_t submit_time_us;
    uint32_t core_id;
    uint32_t target_seq;
    uint32_t start_wptr;
    uint32_t end_wptr;
    uint32_t reset_epoch;
    int32_t  status_rc;   /* `LITENPU_POLL_PENDING`, `LITENPU_POLL_DONE`, or `< 0` `LITENPU_ERR_*` */
    uint8_t  priority;    /* `litenpu_sched_prio_t` */
    uint8_t  in_use;
    uint8_t  reserved[6];
};

#ifndef LITENPU_SCHED_JOB_SLOT_T_DEFINED
#define LITENPU_SCHED_JOB_SLOT_T_DEFINED
typedef struct litenpu_sched_job_slot litenpu_sched_job_slot_t;
#endif

typedef struct {
    litenpu_sched_prio_t priority;       /* `LITENPU_PRIO_LOW`, `NORMAL` (default), or `HIGH` */
    uint32_t             preferred_core; /* `0..num_cores-1` or `LITENPU_CORE_ANY` (load-balanced) */
    uint32_t             flags;          /* `LITENPU_SUBMIT_FLAG_*` */
} litenpu_submit_opts_t;

static inline void litenpu_submit_opts_init_default(litenpu_submit_opts_t *opts)
{
    if (opts == NULL) {
        return;
    }
    opts->priority       = LITENPU_PRIO_NORMAL;
    opts->preferred_core = LITENPU_CORE_ANY;
    opts->flags          = LITENPU_SUBMIT_FLAG_NONE;
}

/* Non-Stop Streaming Job Submission & Fence Wait / Poll APIs ----------------------------------- */

/*
 * Submit a finalized `litenpu_cmd_graph_t` to `preferred_core` (or `LITENPU_CORE_ANY` least-loaded
 * core matching `graph->required_features`). Automatically prepends `OP_SET_BASE` descriptors for
 * `bindings`, patches any `>4GB` `graph->relocs`, appends an `IRQ_FENCE` completion barrier if
 * needed, advances `cmdq.wptr`, and returns `fence_out`.
 */
int litenpu_submit_graph(
    litenpu_device_t              *dev,
    const litenpu_cmd_graph_t     *graph,
    const litenpu_binding_table_t *bindings,
    const litenpu_submit_opts_t   *opts,
    litenpu_fence_t               *fence_out);

/*
 * Submit a raw array of `num_descs` 64-byte `litenpu_hw_tile_desc_t` descriptors with optional
 * `bindings` (`NULL` if descriptors already use `SPACE_RAW` or pre-bound `OP_SET_BASE`s).
 * Automatically ensures a trailing `IRQ_FENCE` completion barrier and returns `fence_out`.
 */
int litenpu_submit_descs(
    litenpu_device_t              *dev,
    const litenpu_hw_tile_desc_t  *descs,
    uint32_t                       num_descs,
    const litenpu_binding_table_t *bindings,
    const litenpu_submit_opts_t   *opts,
    litenpu_fence_t               *fence_out);

/*
 * Non-blocking completion check for `fence`:
 *   - Returns `LITENPU_POLL_DONE` (`1`) when `completed_seq` has passed `fence.target_seq`.
 *   - Returns `LITENPU_POLL_PENDING` (`0`) while still in-flight without error.
 *   - Returns `< 0` (`LITENPU_ERR_HAL_DMA`, `LITENPU_ERR_HAL_CFG`, `LITENPU_ERR_HAL_TIMEOUT`,
 *     or `LITENPU_ERR_CORE_RESET`) if the core faulted or underwent watchdog recovery.
 */
int litenpu_poll(litenpu_device_t *dev, litenpu_fence_t fence);

/*
 * Wait up to `timeout_ms` for `fence` to retire (using `ops->wait_irq` when interrupts are enabled,
 * else bounded polling). On hardware error or stall timeout, triggers automatic per-core
 * `soft_reset` + `CommandRing v2` re-initialization recovery and returns `< 0` `LITENPU_ERR_*`.
 */
int litenpu_wait(litenpu_device_t *dev, litenpu_fence_t fence, uint32_t timeout_ms);

/* Wait for `fence` and return per-job HW busy & stall cycle telemetry (`*out` optional). */
int litenpu_wait_with_stats(
    litenpu_device_t *dev,
    litenpu_fence_t   fence,
    uint32_t          timeout_ms,
    uint64_t         *hw_cycles_out,
    uint64_t         *stall_cycles_out);

/* Wait for `core_id` (or `LITENPU_CORE_ANY` = all cores) to drain all in-flight descriptors. */
int litenpu_wait_idle(litenpu_device_t *dev, uint32_t core_id, uint32_t timeout_ms);

/* Scheduler Throughput & Per-Core Watchdog Recovery Telemetry ---------------------------------- */

typedef struct {
    uint64_t submitted_jobs;
    uint64_t completed_jobs;
    uint64_t failed_jobs;
    uint64_t submitted_descs;
    uint64_t irq_wakeups;
    uint64_t poll_checks;
    uint32_t in_flight_descs;
    uint32_t peak_in_flight_descs;
    uint32_t peak_active_jobs;
    uint32_t watchdog_resets;   /* Count of automatic `soft_reset` recoveries on this core */
    uint32_t dma_err_count;
    uint32_t cfg_err_count;
    uint32_t dma_timeout_count;
    uint32_t last_err_idx;
    uint32_t last_cmdq_status;
    uint32_t reset_epoch;
} litenpu_core_sched_stats_t;

typedef struct {
    uint32_t                   num_cores;
    uint32_t                   total_watchdog_resets;
    uint64_t                   total_submitted_jobs;
    uint64_t                   total_completed_jobs;
    uint64_t                   total_failed_jobs;
    litenpu_core_sched_stats_t cores[LITENPU_MAX_CORES];
} litenpu_sched_stats_t;

int  litenpu_get_sched_stats(litenpu_device_t *dev, litenpu_sched_stats_t *stats_out);
void litenpu_reset_sched_stats(litenpu_device_t *dev);

#ifdef __cplusplus
}
#endif

#endif /* LITENPU_DRV_SCHEDULER_H */
