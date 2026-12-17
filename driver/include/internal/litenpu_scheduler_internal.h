/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Private internal declarations shared between `driver/common/litenpu_scheduler.c`
 * and its wait/telemetry sibling `driver/common/litenpu_scheduler_wait.c`.
 * Not part of the public driver API.
 */

#ifndef LITENPU_DRV_SCHEDULER_INTERNAL_H
#define LITENPU_DRV_SCHEDULER_INTERNAL_H

#include "litenpu_types.h"

#include "litenpu_scheduler.h"
#include "litenpu_internal.h"

#ifdef __cplusplus
extern "C" {
#endif

#define LITENPU_DEAD_CLOCK_GUARD_SPINS   1000000u

static inline bool sched_seq_reached(uint32_t actual_seq, uint32_t target_seq)
{
    return ((int32_t)(actual_seq - target_seq)) >= 0;
}

/*
 * Record an observed RPTR/PERF progress transition against the last-seen
 * watchdog baseline. Returns true when either counter advanced; callers update
 * the stored baseline and `wd_last_progress_us` together so a job that makes
 * one progress step and then stalls is still detected on the next check.
 */
static inline bool sched_note_progress_locked(
    litenpu_core_state_t *core,
    uint32_t              cur_rptr,
    uint32_t              cur_perf_cyc,
    uint64_t              now_us)
{
    if (core == NULL) {
        return false;
    }
    if (cur_rptr != core->wd_last_rptr ||
        cur_perf_cyc != core->wd_last_perf_cyc) {
        core->wd_last_rptr        = cur_rptr;
        core->wd_last_perf_cyc    = cur_perf_cyc;
        core->wd_last_progress_us = now_us;
        return true;
    }
    return false;
}

/* Cross-file scheduler helpers (shared by `litenpu_scheduler.c` and `litenpu_scheduler_wait.c`) - */

litenpu_sched_job_slot_t *sched_find_job_slot_locked(
    litenpu_device_t *dev,
    uint64_t          job_id,
    uint32_t          hint_one_based);
litenpu_sched_job_slot_t *sched_alloc_job_slot_locked(
    litenpu_device_t *dev,
    uint32_t         *slot_idx_out);
void sched_free_slot_to_head_locked(
    litenpu_device_t         *dev,
    litenpu_sched_job_slot_t *slot,
    uint32_t                  slot_idx);
bool sched_bo_owned_locked(const litenpu_device_t *dev, const litenpu_bo_t *bo);
void sched_pin_set_release_locked(litenpu_device_t *dev, int32_t pin_set_idx);
void sched_release_slot_pin_set_locked(
    litenpu_device_t         *dev,
    litenpu_sched_job_slot_t *slot);
int sched_acquire_slot_pin_set_locked(
    litenpu_device_t              *dev,
    const litenpu_binding_table_t *bindings,
    int32_t                       *pin_set_idx_out);
int sched_acquire_pin_set_uniq_locked(
    litenpu_device_t *dev,
    litenpu_bo_t    **uniq,
    uint32_t          n_uniq,
    int32_t          *pin_set_idx_out);
void sched_retire_slot_locked(
    litenpu_device_t         *dev,
    litenpu_core_state_t     *core,
    litenpu_sched_job_slot_t *slot,
    uint32_t                  slot_idx,
    int32_t                   new_rc);
/*
 * Mark a retired slot outcome as observed/consumed by a poll/wait caller and make the
 * slot eligible for reuse. Retired slots keep their completion/cancel/fault outcome
 * (`status_rc`) and remain non-recyclable until this observation point (ADR-0013 §3.4/§3.5).
 */
void sched_observe_slot_locked(
    litenpu_device_t         *dev,
    litenpu_sched_job_slot_t *slot);
void sched_deferred_remove_at_locked(litenpu_device_t *dev, uint32_t q_idx);
bool sched_core_has_deferred_locked(const litenpu_device_t *dev, uint32_t core_id);
int  sched_refresh_core_locked(litenpu_device_t *dev, uint32_t core_id);
void sched_kernel_retire_fence(
    litenpu_device_t      *dev,
    const litenpu_fence_t *fence,
    int32_t                new_rc);

#ifdef __cplusplus
}
#endif

#endif /* LITENPU_DRV_SCHEDULER_INTERNAL_H */
