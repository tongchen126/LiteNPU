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
#include "litenpu_hw_desc_contract_gen.h"
#include "litenpu_reloc_binding.h"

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

/* Public session batch flags (mapped by backends; SPREAD removed in UAPI v3). */
#define LITENPU_BATCH_FLAG_DMA_COHERENT_IO (1u << 0)
/* Reserved/removed SPREAD bit (UAPI v3): explicitly rejected with UNSUPPORTED_OP. */
#define LITENPU_BATCH_FLAG_SPREAD          (1u << 1)
#define LITENPU_BATCH_FLAG_GROUP_WAIT      (1u << 2)

/* 64-Bit Logical Address Space Binding Table (`AddrSpaceID 0..7`, incl. per-core ONCHIP) ------- */

/* Binding table slots `0..6` map to hardware `BASE_REG[0..6]`/`OP_SET_BASE`; slot `7` is the
 * per-core ONCHIP arena (`SPACE_ONCHIP`) and never emits `OP_SET_BASE` (raw on-chip offsets). */
#define LITENPU_NUM_BINDABLE_SPACES      (LP_HWD_SPACE_ONCHIP + 1u) /* `SPACE_RAW (0)` .. `SPACE_ONCHIP (7)` */
#define LITENPU_NUM_BASE_REG_SPACES      (LP_HWD_MAX_SET_BASE_SPACE_ID + 1u) /* `OP_SET_BASE`/`BASE_REG` spaces `0..6` */

typedef struct {
    litenpu_dev_addr_t base_addrs[LITENPU_NUM_BASE_REG_SPACES]; /* 64-bit DMA physical base per `AddrSpaceID 0..6` */
    litenpu_bo_t      *bo_refs[LITENPU_NUM_BINDABLE_SPACES];    /* Optional BO refs (`0..6` plus `7` ONCHIP) for in-flight pinning */
    uint8_t            valid_mask;                              /* Bit `s` = 1 when space `s` is bound (incl. bit `7` ONCHIP) */
    uint8_t            reserved[3];                             /* `[0..1]` deferred submit flags; `[2]` reserved */
    uint32_t           onchip_generation;                       /* `bo->generation` captured for bound space-7 ONCHIP BO */
} litenpu_binding_table_t;

static inline void litenpu_binding_init(litenpu_binding_table_t *bt)
{
    size_t i;
    if (bt == NULL) {
        return;
    }
    for (i = 0u; i < LITENPU_NUM_BASE_REG_SPACES; ++i) {
        bt->base_addrs[i] = 0ULL;
    }
    for (i = 0u; i < LITENPU_NUM_BINDABLE_SPACES; ++i) {
        bt->bo_refs[i] = NULL;
    }
    bt->valid_mask = 0u;
    for (i = 0u; i < 3u; ++i) {
        bt->reserved[i] = 0u;
    }
    bt->onchip_generation = 0u;
}

static inline int litenpu_binding_set_addr(
    litenpu_binding_table_t *bt,
    uint8_t                  space_id,
    litenpu_dev_addr_t       base_addr)
{
    if (bt == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (!lp_reloc_binding_space_set_base_valid((uint32_t)space_id)) {
        return LITENPU_ERR_INVALID_ARG;
    }
    bt->base_addrs[space_id] = base_addr;
    bt->bo_refs[space_id]    = NULL; /* Raw address binding takes no in-flight BO pin. */
    bt->valid_mask           = (uint8_t)(bt->valid_mask | (uint8_t)(1u << space_id));
    return LITENPU_OK;
}

static inline int litenpu_binding_set_bo(
    litenpu_binding_table_t *bt,
    uint8_t                  space_id,
    const litenpu_bo_t      *bo)
{
    int rc;

    if (bt == NULL || bo == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (!lp_reloc_binding_space_valid((uint32_t)space_id)) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (bo->space_id == (uint8_t)LP_HWD_SPACE_ONCHIP) {
        /* ONCHIP BOs are per-core: only space 7 binding is valid; ownership is checked at submit.
         * The raw on-chip offset lives in `bo->dev_addr`; no `BASE_REG` slot is consumed.
         * Detached/non-active lifecycle states are never bindable. */
        if (space_id != (uint8_t)LP_HWD_SPACE_ONCHIP ||
            bo->partition != (uint8_t)LITENPU_BO_ONCHIP ||
            bo->onchip_state != (uint8_t)LITENPU_ONCHIP_STATE_ACTIVE) {
            return LITENPU_ERR_INVALID_ARG;
        }
        bt->bo_refs[space_id]  = (litenpu_bo_t *)bo;
        bt->valid_mask         = (uint8_t)(bt->valid_mask | (uint8_t)(1u << space_id));
        bt->onchip_generation  = bo->generation;
        return LITENPU_OK;
    }
    if (space_id == (uint8_t)LP_HWD_SPACE_ONCHIP) {
        return LITENPU_ERR_INVALID_ARG;
    }
    rc = litenpu_binding_set_addr(bt, space_id, bo->dev_addr);
    if (rc == LITENPU_OK) {
        bt->bo_refs[space_id] = (litenpu_bo_t *)bo;
    }
    return rc;
}

/*
 * Deferred priority fairness / anti-starvation policy (ADR-0013 §3.3):
 *   - Direct ring submissions are strictly FIFO in `CommandRing v2` order; no preemption.
 *   - Deferred jobs select `HIGH > NORMAL > LOW`, equal priority FIFO by admission `job_id`.
 *   - Bounded aging: each skipped queued job counts selections of a different job on the same
 *     core; once the oldest queued job reaches `LITENPU_SCHED_DEFERRED_AGING_THRESHOLD` skipped
 *     selections it is promoted/selected next regardless of priority. Counters saturate at the
 *     threshold so bounded wait is deterministic and cannot overflow.
 */
#define LITENPU_SCHED_DEFERRED_AGING_THRESHOLD 8u

/* Completion Fence, Static Job Tracking Slot & Submission Options ------------------------------ */

typedef struct {
    uint32_t core_id;     /* Assigned core `[0 .. num_cores - 1]` */
    uint32_t target_seq;  /* Monotonic `cmdq.completed_seq` value retired by this job's `IRQ_FENCE` */
    uint64_t job_id;      /* Monotonic driver-wide 64-bit job identifier */
    uint32_t reset_epoch; /* Core `soft_reset` epoch at submission time (detects watchdog recovery) */
    uint32_t reserved;
} litenpu_fence_t;

/* Job Slot Internal Dispatch State (`litenpu_sched_job_slot_t.reserved[0]`) -------------------- */

#define LITENPU_JOB_SLOT_DISPATCHED   0u
#define LITENPU_JOB_SLOT_QUEUED       1u
#define LITENPU_JOB_SLOT_STREAMING    2u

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
    uint8_t  reserved[6]; /* `[0]` dispatch state; `[1]` retired outcome observed/reusable; `[2..5]` free/retired next OR active pin-set id */
};

#ifndef LITENPU_SCHED_JOB_SLOT_T_DEFINED
#define LITENPU_SCHED_JOB_SLOT_T_DEFINED
typedef struct litenpu_sched_job_slot litenpu_sched_job_slot_t;
#endif

/*
 * Job-slot packed-link/pin-set helpers (`reserved[2..5]` packed byte storage).
 * Kept in the scheduler header so scheduler-owned state is not touched by the shared
 * userspace internal header; byte-wise copy preserves arbitrary aligned/unaligned storage.
 */
static inline int32_t litenpu_job_slot_get_next(const litenpu_sched_job_slot_t *slot)
{
    int32_t next_idx;
    uint8_t *p = (uint8_t *)&next_idx;
    size_t i;

    if (slot == NULL) {
        return -1;
    }
    for (i = 0u; i < sizeof(next_idx); ++i) {
        p[i] = slot->reserved[2u + i];
    }
    return next_idx;
}

static inline void litenpu_job_slot_set_next(litenpu_sched_job_slot_t *slot, int32_t next_idx)
{
    const uint8_t *p = (const uint8_t *)&next_idx;
    size_t i;

    if (slot == NULL) {
        return;
    }
    for (i = 0u; i < sizeof(next_idx); ++i) {
        slot->reserved[2u + i] = p[i];
    }
}

/*
 * In-use pending job slots reuse `reserved[2..5]` for the pin-set index while free/retired
 * slots use the same bytes for the free/retired intrusive `next` link. Encoding `0` = no pins
 * keeps zero-initialized pending slots safe; actual pin-set index `i` encodes as `i + 1`.
 */
static inline int32_t litenpu_job_slot_get_pin_set(const litenpu_sched_job_slot_t *slot)
{
    uint32_t enc;
    uint8_t *p = (uint8_t *)&enc;
    size_t i;

    if (slot == NULL) {
        return -1;
    }
    for (i = 0u; i < sizeof(enc); ++i) {
        p[i] = slot->reserved[2u + i];
    }
    if (enc == 0u) {
        return -1;
    }
    return (int32_t)(enc - 1u);
}

static inline void litenpu_job_slot_set_pin_set(litenpu_sched_job_slot_t *slot, int32_t pin_set_idx)
{
    uint32_t enc = (pin_set_idx < 0) ? 0u : ((uint32_t)pin_set_idx + 1u);
    const uint8_t *p = (const uint8_t *)&enc;
    size_t i;

    if (slot == NULL) {
        return;
    }
    for (i = 0u; i < sizeof(enc); ++i) {
        slot->reserved[2u + i] = p[i];
    }
}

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

/* True when `dev` exposes kernel backend ops (graph-create / kernel submit). */
bool litenpu_sched_is_kernel_backend(const litenpu_device_t *dev);

/* True when the kernel backend exposes both submit_batch_ext and wait_fence_ext. */
bool litenpu_sched_kernel_batch_supported(const litenpu_device_t *dev);

/*
 * Thin kernel-batch submission/wait wrappers used by execution-core batch
 * orchestration: forward to `kops->submit_batch_ext` / `kops->wait_fence_ext`
 * with argument validation and `LITENPU_ERR_BACKEND` when the backend hook is
 * unavailable, keeping userspace core/executor code free of direct kernel-ops
 * references.
 */
int litenpu_sched_submit_batch_ext(
    litenpu_device_t  *dev,
    const uint32_t    *graph_handles,
    const void *const *bindings_arr,
    uint32_t           num_items,
    uint32_t           flags,
    litenpu_fence_t   *group_fence_out);

int litenpu_sched_wait_fence_ext(
    litenpu_device_t      *dev,
    const litenpu_fence_t *fence,
    uint32_t               timeout_ms,
    uint64_t              *hw_cycles_out,
    uint64_t              *stall_cycles_out);

/*
 * Release a cached kernel-backend graph handle held in `graph->kernel_graph_handle`.
 * Atomically takes and clears the field under the device lock, then invokes
 * `kops->graph_destroy` once when the handle is non-zero. An empty (zero) handle is a
 * deterministic no-op returning `LITENPU_OK`; NULL arguments return `LITENPU_ERR_NULL_PTR`.
 * Safely callable repeatedly (second call is a no-op because the handle was cleared).
 */
int litenpu_sched_kernel_graph_release(
    litenpu_device_t    *dev,
    litenpu_cmd_graph_t *graph);

/*
 * Handle-only variant for runner/segment cache arrays: atomically takes and clears
 * `*handle_ptr` under the device lock and invokes `kops->graph_destroy` once when non-zero.
 */
int litenpu_sched_kernel_graph_release_handle(
    litenpu_device_t *dev,
    uint32_t         *handle_ptr);

/*
 * Submit a finalized `litenpu_cmd_graph_t` to `preferred_core` (or `LITENPU_CORE_ANY` least-loaded
 * core matching `graph->required_features`). Automatically prepends `OP_SET_BASE` descriptors for
 * `bindings`, patches any `>4GB` `graph->relocs`, appends an `IRQ_FENCE` completion barrier if
 * needed, advances `cmdq.wptr`, and returns `fence_out`.
 *
 * Placement respects `dev->max_inflight_dma_cores`: when the active-core cap is reached, work is
 * placed only on an already-active compatible core (or an active `preferred_core`). If the cap
 * would require activating a new core (explicit inactive `preferred_core`, or no active core
 * supports the required features), submission fails deterministically with `LITENPU_ERR_BUSY`
 * before mutating slots/pins/ring state; callers may retry after in-flight work retires.
 */
/* Standard scheduler binding/ownership validation (no submission side effects). */
int litenpu_sched_validate_binding_table(
    litenpu_device_t              *dev,
    const litenpu_binding_table_t *bindings);

int litenpu_submit_graph(
    litenpu_device_t              *dev,
    const litenpu_cmd_graph_t     *graph,
    const litenpu_binding_table_t *bindings,
    const litenpu_submit_opts_t   *opts,
    litenpu_fence_t               *fence_out);

/*
 * Single-fence multi-item CommandRing v2 batch submission item.
 * All `num_items` execute sequentially on 1 compatible core in a single
 * ring push (`OP_SET_BASE` emitted only for changed spaces between items)
 * terminated by 1 trailing `IRQ_FENCE` and 1 `REG_CMDQ_WPTR` doorbell write.
 */
typedef struct {
    const litenpu_cmd_graph_t     *graph;
    const litenpu_binding_table_t *bindings;
} litenpu_graph_batch_item_t;

int litenpu_submit_graph_batch(
    litenpu_device_t                 *dev,
    const litenpu_graph_batch_item_t *items,
    uint32_t                          num_items,
    const litenpu_submit_opts_t      *opts,
    litenpu_fence_t                  *fence_out);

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
 *   - Returns `LITENPU_ERR_JOB_NOT_FOUND` for unknown/stale fences after their retired outcome
 *     was observed and the job slot was reused; stale fences never report `DONE`/OK.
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

/*
 * Cancel a deferred/not-yet-ring-committed job (`fence` returned at submit):
 *   - Queued in the deferred software queue (`LITENPU_JOB_SLOT_QUEUED`): removes queue/descriptor
 *     storage accounting, retires the job slot/pins with deterministic cancelled error
 *     `LITENPU_ERR_BUSY` (subsequent poll/wait returns that non-success promptly), returns `LITENPU_OK`.
 *   - Already ring-committed, dispatched, streaming, or in-flight: returns `LITENPU_ERR_BUSY`
 *     without altering the job; core reset is required to abort it (ADR-0013 §3.4).
 *   - Unknown, already retired, or mismatched handle: `LITENPU_ERR_JOB_NOT_FOUND`; invalid
 *     arguments: `LITENPU_ERR_NULL_PTR` / `LITENPU_ERR_INVALID_ARG`.
 */
int litenpu_sched_cancel(litenpu_device_t *dev, litenpu_fence_t fence);

/*
 * Narrow kernel/host lifecycle accessors & transactional cleanup APIs (`P7.S2`).
 * These are the only supported way for the Linux kernel core wrapper to inspect runtime
 * scheduler policy/timeouts, progress-watchdog state, or cancel/reap/retire pending jobs on
 * file release without reaching into private `litenpu_device_t`/slot/queue state.
 */

/* Configured default fence wait timeout in milliseconds (`0` when unset; never locks). */
uint32_t litenpu_sched_default_timeout_ms(const litenpu_device_t *dev);

/*
 * Cooperative per-core progress-watchdog step (acquires/releases the device lock):
 *   - validates `dev`/`reset_out` (`LITENPU_ERR_NULL_PTR`) and `core_id`
 *     (`LITENPU_ERR_INVALID_ARG`), and requires a readable backend (`LITENPU_ERR_BACKEND`);
 *   - returns `LITENPU_OK` with `*reset_out == false` when the core is idle, made progress,
 *     or has not exceeded the stall threshold yet;
 *   - when stalled, records timeout telemetry, invokes the per-core watchdog soft reset
 *     (`is_watchdog=true`, `LITENPU_ERR_HAL_TIMEOUT`, fault wptr), and returns `LITENPU_OK`
 *     with `*reset_out == true` (caller wakes waiters/IRQ waiters).
 * Caller must not hold the device lock.
 */
int litenpu_sched_watchdog_poll(
    litenpu_device_t *dev,
    uint32_t          core_id,
    bool             *reset_out);

/*
 * Atomic file-release/kill cleanup transaction (device-lock ownership pair):
 *   1. `litenpu_sched_release_begin(dev)` acquires the device lock (`LITENPU_ERR_NULL_PTR`
 *      for NULL `dev`; on `LITENPU_OK` caller now owns the release transaction).
 *   2. For every still-pending fence, call `litenpu_sched_release_fence_locked(dev, fence,
 *      &dirty_core_mask)` while holding the lock:
 *        - a deferred/queued job is removed from queue/descriptor accounting, retired with
 *          `LITENPU_ERR_CORE_RESET`, BO pins released, and made recyclable immediately;
 *        - a ring-committed/dispatched/streaming pending job marks its core bit in
 *          `dirty_core_mask` (caller must reset those cores before unlocking);
 *        - unknown/already-retired fences are ignored.
 *   3. `litenpu_sched_release_finish(dev, dirty_core_mask)` resets every marked core with
 *      `is_watchdog=false`, `LITENPU_ERR_CORE_RESET`, then releases the device lock.
 * `litenpu_sched_release_finish` must be called exactly once for a successful begin, even
 * with a zero mask.
 */
int  litenpu_sched_release_begin(litenpu_device_t *dev);
void litenpu_sched_release_fence_locked(
    litenpu_device_t      *dev,
    const litenpu_fence_t *fence,
    uint32_t              *dirty_core_mask);
void litenpu_sched_release_finish(litenpu_device_t *dev, uint32_t dirty_core_mask);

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

/* Narrow per-core telemetry snapshot (`kernel_core` narrow accessor, device lock held inside). */
typedef struct {
    uint32_t active_jobs;
    uint32_t in_flight_descs;
    uint32_t queued_descs;
    uint32_t watchdog_resets;
    uint32_t reset_epoch;
    uint64_t completed_jobs;
} litenpu_sched_core_telemetry_t;

int litenpu_sched_core_telemetry(
    litenpu_device_t              *dev,
    uint32_t                       core_id,
    litenpu_sched_core_telemetry_t *out);

/*
 * Scheduler sync/flush instrumentation & per-device sync capability hints
 * (Stage 2B D2B.5a / D2B.5b, internal/debug only, zero public UAPI/ABI impact).
 */
typedef struct {
    uint64_t ring_sync_calls;          /* Actual `ops->mem_sync64(TO_DEV)` calls from scheduler */
    uint64_t ring_sync_bytes;          /* Logical CommandRing bytes synced */
    uint64_t ring_whole_cache_flushes; /* Whole-cache TO_DEV flushes at Point 1 (ring + inputs) */
    uint64_t ring_wrap_coalesced;      /* Wrapped ring second-half flushes suppressed on WHOLE_CACHE */
    uint64_t ring_coherent_skipped;    /* Ring syncs on COHERENT/UNCACHED requiring 0 cache flushes */
    uint64_t ring_submits;             /* CommandRing doorbells rung */
} litenpu_sched_sync_stats_t;

void     litenpu_sched_set_device_sync_caps(const litenpu_device_t *dev, uint32_t sync_caps);
uint32_t litenpu_sched_get_device_sync_caps(const litenpu_device_t *dev);
bool     litenpu_sched_get_sync_stats(const litenpu_device_t *dev, litenpu_sched_sync_stats_t *out);
void     litenpu_sched_reset_sync_stats(const litenpu_device_t *dev);

#ifdef __cplusplus
}
#endif

#endif /* LITENPU_DRV_SCHEDULER_H */
