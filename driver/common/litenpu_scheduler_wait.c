/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Freestanding C99 scheduler job-slot lookup/allocation, in-flight BO pin-set tracking,
 * slot retirement/observation helpers, deferred cancellation, completion poll/wait,
 * idle drain, and scheduler throughput/watchdog telemetry APIs split from
 * `litenpu_scheduler.c`.
 *
 * Zero OS/POSIX/libc headers, zero `malloc`/`free`, and zero 64-bit software
 * division (`rv32im` libgcc-clean).
 */

#include "litenpu_types.h"

#include "litenpu_scheduler.h"
#include "litenpu_internal.h"
#include "litenpu_scheduler_internal.h"
#include "litenpu_hw_desc_contract_gen.h"

/* Job Tracking Slot Lookup & Allocation Helpers ------------------------------------------------ */

litenpu_sched_job_slot_t *sched_find_job_slot_locked(
    litenpu_device_t *dev,
    uint64_t          job_id,
    uint32_t          hint_one_based)
{
    uint32_t i;

    if (dev->job_slots == NULL || dev->job_slot_cap == 0u || job_id == 0ULL) {
        return NULL;
    }
    if (hint_one_based > 0u && hint_one_based <= dev->job_slot_cap) {
        litenpu_sched_job_slot_t *cand = &dev->job_slots[hint_one_based - 1u];
        if (cand->in_use != 0u && cand->job_id == job_id) {
            return cand;
        }
    }
    for (i = 0u; i < dev->job_slot_cap; ++i) {
        if (dev->job_slots[i].in_use != 0u && dev->job_slots[i].job_id == job_id) {
            return &dev->job_slots[i];
        }
    }
    return NULL;
}

litenpu_sched_job_slot_t *sched_alloc_job_slot_locked(
    litenpu_device_t *dev,
    uint32_t         *slot_idx_out)
{
    uint32_t i;
    uint32_t cap = dev->job_slot_cap;

    if (dev->job_slots == NULL || cap == 0u) {
        return NULL;
    }

    /* Pass 1: O(1) pop from intrusive free list (`free_job_head`). */
    if (dev->free_job_head >= 0 && (uint32_t)dev->free_job_head < cap) {
        uint32_t idx = (uint32_t)dev->free_job_head;
        litenpu_sched_job_slot_t *slot = &dev->job_slots[idx];
        dev->free_job_head = litenpu_job_slot_get_next(slot);
        litenpu_sched_active_bit_clear(dev, idx);
        *slot_idx_out = idx;
        return slot;
    }

    /* Pass 2: O(1) pop from oldest retired (`DONE` or `< 0`) FIFO (`retired_job_head`). */
    if (dev->retired_job_head >= 0 && (uint32_t)dev->retired_job_head < cap) {
        uint32_t idx = (uint32_t)dev->retired_job_head;
        litenpu_sched_job_slot_t *slot = &dev->job_slots[idx];
        dev->retired_job_head = litenpu_job_slot_get_next(slot);
        if (dev->retired_job_head < 0) {
            dev->retired_job_tail = -1;
        }
        litenpu_sched_active_bit_clear(dev, idx);
        *slot_idx_out = idx;
        return slot;
    }

    /* Pass 3: dynamically grow `job_slots` by 2x when OS host allocator is available. */
    if (dev->job_slots_dynamic && dev->hooks.host_alloc != NULL && cap < 1048576u) {
        uint32_t new_cap = cap * 2u;
        litenpu_sched_job_slot_t *new_arr = (litenpu_sched_job_slot_t *)dev->hooks.host_alloc(
            dev->hooks.user_ctx,
            (size_t)new_cap * sizeof(litenpu_sched_job_slot_t),
            64u
        );
        if (new_arr != NULL) {
            litenpu_drv_memcpy(new_arr, dev->job_slots, (size_t)cap * sizeof(litenpu_sched_job_slot_t));
            litenpu_drv_memzero(&new_arr[cap], (size_t)(new_cap - cap) * sizeof(litenpu_sched_job_slot_t));
            for (i = cap + 1u; i < new_cap; ++i) {
                int32_t next_idx = ((i + 1u) < new_cap) ? (int32_t)(i + 1u) : dev->free_job_head;
                litenpu_job_slot_set_next(&new_arr[i], next_idx);
            }
            if ((cap + 1u) < new_cap) {
                dev->free_job_head = (int32_t)(cap + 1u);
            }
            dev->hooks.host_free(dev->hooks.user_ctx, dev->job_slots);
            dev->job_slots    = new_arr;
            dev->job_slot_cap = new_cap;
            litenpu_sched_active_bit_clear(dev, cap);
            *slot_idx_out     = cap;
            return &new_arr[cap];
        }
    }

    return NULL;
}

void sched_free_slot_to_head_locked(
    litenpu_device_t         *dev,
    litenpu_sched_job_slot_t *slot,
    uint32_t                  slot_idx)
{
    litenpu_sched_active_bit_clear(dev, slot_idx);
    litenpu_drv_memzero(slot, sizeof(*slot));
    litenpu_job_slot_set_next(slot, dev->free_job_head);
    dev->free_job_head = (int32_t)slot_idx;
}

/* In-Flight BO Pin-Set Helpers (Caller Holds Device Lock) --------------------------------------- */

bool sched_bo_owned_locked(const litenpu_device_t *dev, const litenpu_bo_t *bo)
{
    if (dev == NULL || bo == NULL) {
        return false;
    }
    return (bo->owner_dev == dev);
}

void sched_pin_set_release_locked(litenpu_device_t *dev, int32_t pin_set_idx)
{
    uint32_t s;
    uint32_t idx;

    if (dev == NULL || pin_set_idx < 0 ||
        (uint32_t)pin_set_idx >= (uint32_t)LITENPU_SCHED_PIN_SETS) {
        return;
    }
    idx = (uint32_t)pin_set_idx;
    for (s = 0u; s < LITENPU_NUM_BINDABLE_SPACES; ++s) {
        litenpu_bo_t *bo = dev->pin_set_refs[idx][s];
        if (bo != NULL) {
            litenpu_bo_unpin_locked(bo);
            dev->pin_set_refs[idx][s] = NULL;
        }
    }
    dev->pin_set_free_bitmap[idx >> 5] |= (1u << (idx & 31u));
}

static int32_t sched_pin_set_alloc_locked(litenpu_device_t *dev)
{
    uint32_t w;
    for (w = 0u; w < (uint32_t)LITENPU_SCHED_PIN_SET_WORDS; ++w) {
        uint32_t bits = dev->pin_set_free_bitmap[w];
        if (w == ((uint32_t)LITENPU_SCHED_PIN_SET_WORDS - 1u) &&
            (((uint32_t)LITENPU_SCHED_PIN_SETS) & 31u) != 0u) {
            bits &= (1u << (((uint32_t)LITENPU_SCHED_PIN_SETS) & 31u)) - 1u;
        }
        if (bits != 0u) {
            uint32_t bit = w << 5;
            while ((bits & 1u) == 0u) {
                bits >>= 1;
                bit  += 1u;
            }
            dev->pin_set_free_bitmap[bit >> 5] &= ~(1u << (bit & 31u));
            return (int32_t)bit;
        }
    }
    return -1;
}

int sched_acquire_pin_set_uniq_locked(
    litenpu_device_t *dev,
    litenpu_bo_t    **uniq,
    uint32_t          n_uniq,
    int32_t          *pin_set_idx_out)
{
    int32_t set_idx;
    uint32_t j;

    if (pin_set_idx_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *pin_set_idx_out = -1;
    if (dev == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (n_uniq == 0u) {
        return LITENPU_OK;
    }
    if (uniq == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    set_idx = sched_pin_set_alloc_locked(dev);
    if (set_idx < 0) {
        return LITENPU_ERR_POOL_EXHAUSTED;
    }
    for (j = 0u; j < n_uniq; ++j) {
        int rc = litenpu_bo_pin_locked(uniq[j]);
        if (rc != LITENPU_OK) {
            uint32_t k;
            for (k = 0u; k < j; ++k) {
                litenpu_bo_unpin_locked(uniq[k]);
            }
            for (k = 0u; k < (uint32_t)LITENPU_NUM_BINDABLE_SPACES; ++k) {
                dev->pin_set_refs[(uint32_t)set_idx][k] = NULL;
            }
            dev->pin_set_free_bitmap[(uint32_t)set_idx >> 5] |=
                (1u << ((uint32_t)set_idx & 31u));
            return rc;
        }
        dev->pin_set_refs[(uint32_t)set_idx][j] = uniq[j];
    }
    *pin_set_idx_out = set_idx;
    return LITENPU_OK;
}

void sched_release_slot_pin_set_locked(
    litenpu_device_t         *dev,
    litenpu_sched_job_slot_t *slot)
{
    int32_t pin_set_idx;

    if (slot == NULL || slot->in_use == 0u || slot->status_rc != LITENPU_POLL_PENDING) {
        return;
    }
    pin_set_idx = litenpu_job_slot_get_pin_set(slot);
    if (pin_set_idx >= 0) {
        sched_pin_set_release_locked(dev, pin_set_idx);
        litenpu_job_slot_set_pin_set(slot, -1);
    }
}

void sched_retire_slot_locked(
    litenpu_device_t         *dev,
    litenpu_core_state_t     *core,
    litenpu_sched_job_slot_t *slot,
    uint32_t                  slot_idx,
    int32_t                   new_rc)
{
    if (slot == NULL || slot->in_use == 0u || slot->status_rc != LITENPU_POLL_PENDING) {
        return;
    }

    /* Release BO pins before the slot is marked retired or becomes reusable. */
    sched_release_slot_pin_set_locked(dev, slot);

    litenpu_sched_active_bit_clear(dev, slot_idx);
    slot->status_rc   = new_rc;
    slot->reserved[0] = LITENPU_JOB_SLOT_DISPATCHED;
    slot->reserved[1] = 0u; /* Outcome not yet observed/consumed; not recyclable yet. */
    litenpu_job_slot_set_next(slot, -1);

    if (core->active_jobs > 0u) {
        core->active_jobs -= 1u;
    }

    if (new_rc == LITENPU_POLL_DONE) {
        core->stats.completed_jobs += 1ULL;
        dev->total_completed_jobs  += 1ULL;
    } else if (new_rc < 0) {
        core->stats.failed_jobs += 1ULL;
        dev->total_failed_jobs  += 1ULL;
    }

    /*
     * Keep the retired slot out of the reusable FIFO until its outcome is observed by a
     * poll/wait/cancel-status consumer (`sched_observe_slot_locked`). This preserves
     * cancelled/faulted/completed outcomes across subsequent submissions and prevents a
     * recycled slot from mis-attributing a new job's success to an older fence (ADR-0013 §3.5).
     */
}

void sched_observe_slot_locked(
    litenpu_device_t         *dev,
    litenpu_sched_job_slot_t *slot)
{
    uint32_t slot_idx;

    if (dev == NULL || slot == NULL || dev->job_slots == NULL ||
        dev->job_slot_cap == 0u) {
        return;
    }
    if (slot->in_use == 0u || slot->status_rc == LITENPU_POLL_PENDING) {
        return;
    }
    slot_idx = (uint32_t)(slot - dev->job_slots);
    if (slot_idx >= dev->job_slot_cap) {
        return;
    }
    if (slot->reserved[1] != 0u) {
        return;
    }
    slot->reserved[1] = 1u;
    litenpu_job_slot_set_next(slot, -1);
    if (dev->retired_job_tail >= 0 && (uint32_t)dev->retired_job_tail < dev->job_slot_cap) {
        litenpu_job_slot_set_next(&dev->job_slots[(uint32_t)dev->retired_job_tail], (int32_t)slot_idx);
    } else {
        dev->retired_job_head = (int32_t)slot_idx;
    }
    dev->retired_job_tail = (int32_t)slot_idx;
}
/* Wait Slice Helper --------------------------------------------------------------------------- */

/* Convert remaining microseconds to milliseconds using strictly 32-bit division (`rv32im` `divu`). */
static uint32_t sched_rem_us_to_wait_ms(uint64_t rem_us, bool cap_slice)
{
    uint32_t ms;

    if (rem_us == 0ULL) {
        return 1u;
    }
    if (rem_us > 1000000000ULL) {
        ms = 1000000u;
    } else {
        uint32_t rem32 = (uint32_t)rem_us;
        ms = (rem32 / 1000u) + (((rem32 % 1000u) != 0u) ? 1u : 0u);
        if (ms == 0u) {
            ms = 1u;
        }
    }
    if (cap_slice && ms > 20u) {
        ms = 20u;
    }
    return ms;
}

/* Cancel, Poll, Wait & Telemetry APIs ----------------------------------------------------------- */

int litenpu_sched_cancel(litenpu_device_t *dev, litenpu_fence_t fence)
{
    litenpu_core_state_t *core;
    litenpu_sched_job_slot_t *slot;
    uint32_t slot_idx;
    uint32_t qi;
    int32_t q_idx = -1;

    if (dev == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (fence.job_id == 0ULL || fence.core_id >= dev->num_cores) {
        return LITENPU_ERR_INVALID_ARG;
    }

    litenpu_dev_lock(dev);
    slot = sched_find_job_slot_locked(dev, fence.job_id, fence.reserved);
    if (slot == NULL || slot->in_use == 0u ||
        slot->status_rc != LITENPU_POLL_PENDING) {
        litenpu_dev_unlock(dev);
        return LITENPU_ERR_JOB_NOT_FOUND;
    }
    slot_idx = (uint32_t)(slot - dev->job_slots);
    if (slot->core_id != fence.core_id) {
        litenpu_dev_unlock(dev);
        return LITENPU_ERR_INVALID_ARG;
    }

    /* Ring-committed, dispatched, streaming, or already-emitted work is non-cancellable. */
    if (slot->reserved[0] != LITENPU_JOB_SLOT_QUEUED) {
        litenpu_dev_unlock(dev);
        return LITENPU_ERR_BUSY;
    }

    core = &dev->cores[slot->core_id];
    if (dev->deferred_queue != NULL) {
        for (qi = 0u; qi < dev->deferred_queue_cap; ++qi) {
            const litenpu_deferred_job_t *dj = &dev->deferred_queue[qi];
            if (dj->in_use == 1u &&
                dj->job_id == slot->job_id &&
                dj->core_id == slot->core_id &&
                dj->job_slot_idx == slot_idx) {
                q_idx = (int32_t)qi;
                break;
            }
        }
    }
    if (q_idx >= 0) {
        uint32_t desc_count = dev->deferred_queue[(uint32_t)q_idx].desc_count;
        if (core->queued_descs >= desc_count) {
            core->queued_descs -= desc_count;
        } else {
            core->queued_descs = 0u;
        }
        sched_deferred_remove_at_locked(dev, (uint32_t)q_idx);
    }

    /* Deterministic cancelled outcome: slot retired with `LITENPU_ERR_BUSY`, pins released. */
    sched_retire_slot_locked(dev, core, slot, slot_idx, (int32_t)LITENPU_ERR_BUSY);
    litenpu_dev_unlock(dev);
    return LITENPU_OK;
}

/* Narrow Kernel/Host Lifecycle Accessors & Release Transaction APIs ---------------------------- */

uint32_t litenpu_sched_default_timeout_ms(const litenpu_device_t *dev)
{
    if (dev == NULL) {
        return 0u;
    }
    return dev->default_timeout_ms;
}

int litenpu_sched_watchdog_poll(
    litenpu_device_t *dev,
    uint32_t          core_id,
    bool             *reset_out)
{
    litenpu_core_state_t *core;
    uint64_t now_us;
    uint64_t stall_thresh_us;
    uint32_t cur_rptr;
    uint32_t cur_perf;

    if (dev == NULL || reset_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *reset_out = false;
    if (core_id >= dev->num_cores) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (dev->ops == NULL || dev->ops->reg_read32 == NULL || dev->ops->now_us == NULL) {
        return LITENPU_ERR_BACKEND;
    }

    litenpu_dev_lock(dev);
    core = &dev->cores[core_id];
    if (core->active_jobs == 0u) {
        litenpu_dev_unlock(dev);
        return LITENPU_OK;
    }

    cur_rptr = dev->ops->reg_read32(dev->bctx, core_id, LITENPU_REG_CMDQ_RPTR);
    cur_perf = dev->ops->reg_read32(dev->bctx, core_id, LITENPU_REG_PERF_CYCLES);
    now_us   = dev->ops->now_us(dev->bctx);

    if (cur_rptr != core->wd_last_rptr || cur_perf != core->wd_last_perf_cyc) {
        core->wd_last_rptr        = cur_rptr;
        core->wd_last_perf_cyc    = cur_perf;
        core->wd_last_progress_us = now_us;
        litenpu_dev_unlock(dev);
        return LITENPU_OK;
    }

    stall_thresh_us = (dev->watchdog_stall_ms > 0u)
        ? ((uint64_t)dev->watchdog_stall_ms * 1000ULL)
        : ((uint64_t)dev->default_timeout_ms * 1000ULL);
    if (stall_thresh_us == 0ULL) {
        stall_thresh_us = 5000000ULL;
    }

    if (now_us > core->wd_last_progress_us &&
        (now_us - core->wd_last_progress_us) >= stall_thresh_us) {
        core->stats.dma_timeout_count += 1u;
        core->stats.last_err_idx       = cur_rptr;
        core->stats.last_cmdq_status   = dev->ops->reg_read32(
            dev->bctx, core_id, LITENPU_REG_CMDQ_STATUS);
        (void)litenpu_sched_reset_core_locked(
            dev, core_id, true, LITENPU_ERR_HAL_TIMEOUT, cur_rptr, true);
        *reset_out = true;
    }
    litenpu_dev_unlock(dev);
    return LITENPU_OK;
}

int litenpu_sched_release_begin(litenpu_device_t *dev)
{
    if (dev == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    litenpu_dev_lock(dev);
    return LITENPU_OK;
}

void litenpu_sched_release_fence_locked(
    litenpu_device_t      *dev,
    const litenpu_fence_t *fence,
    uint32_t              *dirty_core_mask)
{
    litenpu_core_state_t *core;
    litenpu_sched_job_slot_t *slot;
    uint32_t slot_idx;
    uint32_t qi;
    int32_t q_idx = -1;

    if (dev == NULL || fence == NULL || dirty_core_mask == NULL) {
        return;
    }
    if (fence->job_id == 0ULL || fence->core_id >= dev->num_cores) {
        return;
    }
    slot = sched_find_job_slot_locked(dev, fence->job_id, 0u);
    if (slot == NULL || slot->status_rc != LITENPU_POLL_PENDING) {
        return;
    }
    slot_idx = (uint32_t)(slot - dev->job_slots);
    if (slot_idx >= dev->job_slot_cap) {
        return;
    }
    if (slot->reserved[0] != LITENPU_JOB_SLOT_QUEUED) {
        *dirty_core_mask |= (1u << fence->core_id);
        return;
    }

    core = &dev->cores[fence->core_id];
    if (dev->deferred_queue != NULL) {
        for (qi = 0u; qi < dev->deferred_queue_cap; ++qi) {
            const litenpu_deferred_job_t *dj = &dev->deferred_queue[qi];
            if (dj->in_use == 1u &&
                dj->job_id == slot->job_id &&
                dj->core_id == slot->core_id &&
                dj->job_slot_idx == slot_idx) {
                q_idx = (int32_t)qi;
                break;
            }
        }
    }
    if (q_idx >= 0) {
        uint32_t desc_count = dev->deferred_queue[(uint32_t)q_idx].desc_count;
        if (core->queued_descs >= desc_count) {
            core->queued_descs -= desc_count;
        } else {
            core->queued_descs = 0u;
        }
        sched_deferred_remove_at_locked(dev, (uint32_t)q_idx);
    }

    /* Retire queued work with the deterministic release outcome and make it recyclable now. */
    sched_retire_slot_locked(dev, core, slot, slot_idx, (int32_t)LITENPU_ERR_CORE_RESET);
    sched_observe_slot_locked(dev, slot);
}

void litenpu_sched_release_finish(litenpu_device_t *dev, uint32_t dirty_core_mask)
{
    uint32_t c;

    if (dev == NULL) {
        return;
    }
    for (c = 0u; c < dev->num_cores; ++c) {
        if ((dirty_core_mask & (1u << c)) != 0u) {
            (void)litenpu_sched_reset_core_locked(
                dev, c, false, LITENPU_ERR_CORE_RESET, 0u, false);
        }
    }
    litenpu_dev_unlock(dev);
}

static int sched_poll_locked(litenpu_device_t *dev, litenpu_fence_t fence)
{
    litenpu_core_state_t *core;
    litenpu_sched_job_slot_t *slot;

    if (fence.core_id >= dev->num_cores || fence.job_id == 0ULL) {
        return LITENPU_ERR_INVALID_ARG;
    }

    core = &dev->cores[fence.core_id];
    core->stats.poll_checks += 1ULL;

    (void)sched_refresh_core_locked(dev, fence.core_id);

    slot = sched_find_job_slot_locked(dev, fence.job_id, fence.reserved);
    if (slot != NULL) {
        if (slot->status_rc < 0) {
            int out_rc = (int)slot->status_rc;
            sched_observe_slot_locked(dev, slot);
            return out_rc;
        }
        if (slot->status_rc == LITENPU_POLL_DONE) {
            sched_observe_slot_locked(dev, slot);
            return LITENPU_POLL_DONE;
        }
        if (slot->reset_epoch != core->reset_epoch) {
            uint32_t sidx = (uint32_t)(slot - dev->job_slots);
            sched_retire_slot_locked(dev, core, slot, sidx, LITENPU_ERR_CORE_RESET);
            sched_observe_slot_locked(dev, slot);
            return LITENPU_ERR_CORE_RESET;
        }
        if (slot->reserved[0] == LITENPU_JOB_SLOT_QUEUED ||
            slot->reserved[0] == LITENPU_JOB_SLOT_STREAMING) {
            return LITENPU_POLL_PENDING;
        }
        if (sched_seq_reached(core->hw_completed_seq, slot->target_seq)) {
            uint32_t sidx = (uint32_t)(slot - dev->job_slots);
            sched_retire_slot_locked(dev, core, slot, sidx, LITENPU_POLL_DONE);
            sched_observe_slot_locked(dev, slot);
            return LITENPU_POLL_DONE;
        }
        return LITENPU_POLL_PENDING;
    }

    /*
     * No live/recycled slot matches this handle. Slots retain their outcome until observed,
     * and once observed/reused an old fence must never be reported as normal success.
     */
    return LITENPU_ERR_JOB_NOT_FOUND;
}

int litenpu_poll(litenpu_device_t *dev, litenpu_fence_t fence)
{
    const litenpu_kernel_backend_ops_t *kops;
    int rc;

    if (dev == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    kops = litenpu_get_kernel_backend_ops(dev->ops);
    if (kops != NULL) {
        if (kops->poll_fence_ext == NULL) {
            return LITENPU_ERR_BACKEND;
        }
        rc = kops->poll_fence_ext(dev->bctx, &fence);
        if (rc == LITENPU_POLL_DONE || rc < 0) {
            sched_kernel_retire_fence(dev, &fence, (int32_t)rc);
        }
        return rc;
    }

    litenpu_dev_lock(dev);
    rc = sched_poll_locked(dev, fence);
    litenpu_dev_unlock(dev);
    return rc;
}

int litenpu_wait(litenpu_device_t *dev, litenpu_fence_t fence, uint32_t timeout_ms)
{
    const litenpu_kernel_backend_ops_t *kops;
    uint32_t eff_timeout_ms;
    uint64_t start_us;
    uint64_t timeout_us;
    uint64_t prev_us;
    uint32_t dead_clock_spins = 0u;
    int rc;

    if (dev == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    kops = litenpu_get_kernel_backend_ops(dev->ops);
    if (kops != NULL) {
        if (kops->wait_fence_ext == NULL) {
            return LITENPU_ERR_BACKEND;
        }
        eff_timeout_ms = (timeout_ms != 0u)
            ? timeout_ms
            : ((dev->default_timeout_ms != 0u) ? dev->default_timeout_ms : LITENPU_DEFAULT_WAIT_TIMEOUT_MS);
        rc = kops->wait_fence_ext(dev->bctx, &fence, eff_timeout_ms, NULL, NULL);
        if (rc == LITENPU_OK) {
            sched_kernel_retire_fence(dev, &fence, LITENPU_POLL_DONE);
        } else if (rc != LITENPU_ERR_HAL_TIMEOUT && rc < 0) {
            sched_kernel_retire_fence(dev, &fence, (int32_t)rc);
        }
        return rc;
    }

    litenpu_dev_lock(dev);
    if (fence.core_id >= dev->num_cores || fence.job_id == 0ULL) {
        litenpu_dev_unlock(dev);
        return LITENPU_ERR_INVALID_ARG;
    }

    rc = sched_poll_locked(dev, fence);
    if (rc == LITENPU_POLL_DONE) {
        litenpu_dev_unlock(dev);
        return LITENPU_OK;
    }
    if (rc < 0) {
        litenpu_dev_unlock(dev);
        return rc;
    }

    eff_timeout_ms = (timeout_ms != 0u)
        ? timeout_ms
        : ((dev->default_timeout_ms != 0u) ? dev->default_timeout_ms : LITENPU_DEFAULT_WAIT_TIMEOUT_MS);

    start_us   = dev->ops->now_us(dev->bctx);
    prev_us    = start_us;
    timeout_us = (uint64_t)eff_timeout_ms * 1000ULL;
    /* Re-baseline the watchdog against current RPTR/PERF at wait entry so an
     * intervening PERF observation (e.g. device stats) cannot be misread as
     * progress during a later stalled timeout check. */
    {
        litenpu_core_state_t *core = &dev->cores[fence.core_id];
        if (core->active_jobs > 0u && dev->ops->reg_read32 != NULL) {
            uint32_t entry_rptr = core->hw_rptr;
            uint32_t entry_perf = dev->ops->reg_read32(
                dev->bctx, fence.core_id, LITENPU_REG_PERF_CYCLES
            );
            (void)sched_note_progress_locked(core, entry_rptr, entry_perf, start_us);
        }
    }

    for (;;) {
        uint64_t cur_us = dev->ops->now_us(dev->bctx);
        uint64_t elapsed_us;

        if (cur_us == prev_us) {
            dead_clock_spins += 1u;
            if (dead_clock_spins >= LITENPU_DEAD_CLOCK_GUARD_SPINS) {
                elapsed_us = timeout_us;
            } else {
                elapsed_us = (cur_us >= start_us) ? (cur_us - start_us) : 0ULL;
            }
        } else {
            dead_clock_spins = 0u;
            prev_us          = cur_us;
            elapsed_us       = (cur_us >= start_us) ? (cur_us - start_us) : 0ULL;
        }

        if (elapsed_us >= timeout_us) {
            rc = sched_poll_locked(dev, fence);
            if (rc == LITENPU_POLL_DONE) {
                litenpu_dev_unlock(dev);
                return LITENPU_OK;
            }
            if (rc < 0) {
                litenpu_dev_unlock(dev);
                return rc;
            }

            {
                litenpu_core_state_t *core = &dev->cores[fence.core_id];
                uint32_t cur_rptr = dev->ops->reg_read32(
                    dev->bctx, fence.core_id, LITENPU_REG_CMDQ_RPTR
                );
                uint32_t cur_perf = dev->ops->reg_read32(
                    dev->bctx, fence.core_id, LITENPU_REG_PERF_CYCLES
                );
                uint64_t check_us = dev->ops->now_us(dev->bctx);
                uint64_t stall_thresh_us = (dev->watchdog_stall_ms > 0u)
                    ? ((uint64_t)dev->watchdog_stall_ms * 1000ULL)
                    : timeout_us;
                bool progressed = sched_note_progress_locked(
                    core, cur_rptr, cur_perf, check_us);
                uint64_t no_prog_us = (check_us >= core->wd_last_progress_us)
                    ? (check_us - core->wd_last_progress_us)
                    : 0ULL;
                bool made_progress = (dead_clock_spins < LITENPU_DEAD_CLOCK_GUARD_SPINS) &&
                                     (progressed || no_prog_us < stall_thresh_us);

                if (!made_progress) {
                    litenpu_sched_job_slot_t *slot;

                    core->stats.dma_timeout_count += 1u;
                    core->stats.last_err_idx       = cur_rptr;
                    core->stats.last_cmdq_status   = dev->ops->reg_read32(
                        dev->bctx, fence.core_id, LITENPU_REG_CMDQ_STATUS
                    );

                    (void)litenpu_sched_reset_core_locked(
                        dev, fence.core_id, true, LITENPU_ERR_HAL_TIMEOUT, cur_rptr, true
                    );

                    slot = sched_find_job_slot_locked(dev, fence.job_id, fence.reserved);
                    if (slot != NULL && slot->status_rc < 0) {
                        slot->status_rc = LITENPU_ERR_HAL_TIMEOUT;
                        sched_observe_slot_locked(dev, slot);
                    }
                }
            }
            litenpu_dev_unlock(dev);
            return LITENPU_ERR_HAL_TIMEOUT;
        }

        if (dev->enable_irqs && dev->ops->wait_irq != NULL) {
            uint64_t rem_us     = timeout_us - elapsed_us;
            uint32_t slice_ms   = sched_rem_us_to_wait_ms(rem_us, true);
            uint32_t core_mask  = (1u << fence.core_id);
            uint32_t ready_mask = 0u;
            void *bctx          = dev->bctx;
            int (*wait_fn)(void *, uint32_t, uint32_t *, uint32_t) = dev->ops->wait_irq;
            int wrc;

            litenpu_dev_unlock(dev);
            wrc = wait_fn(bctx, core_mask, &ready_mask, slice_ms);
            litenpu_dev_lock(dev);

            if (wrc == LITENPU_OK && (ready_mask & core_mask) != 0u) {
                dev->cores[fence.core_id].stats.irq_wakeups += 1ULL;
            }
        }

        rc = sched_poll_locked(dev, fence);
        if (rc == LITENPU_POLL_DONE) {
            litenpu_dev_unlock(dev);
            return LITENPU_OK;
        }
        if (rc < 0) {
            litenpu_dev_unlock(dev);
            return rc;
        }
    }
}

static bool sched_core_is_idle_locked(litenpu_device_t *dev, uint32_t core_id, int *err_out)
{
    litenpu_core_state_t *core = &dev->cores[core_id];
    int rc = sched_refresh_core_locked(dev, core_id);
    uint32_t status;
    uint32_t cmdq_status;

    if (rc < 0) {
        if (*err_out == LITENPU_OK) {
            *err_out = rc;
        }
        return true;
    }

    if (core->stream_active || sched_core_has_deferred_locked(dev, core_id)) {
        return false;
    }
    if (core->sw_wptr != core->hw_rptr || core->hw_completed_seq != core->next_fence_seq) {
        return false;
    }

    status      = dev->ops->reg_read32(dev->bctx, core_id, LITENPU_REG_STATUS);
    cmdq_status = dev->ops->reg_read32(dev->bctx, core_id, LITENPU_REG_CMDQ_STATUS);
    if ((status & LITENPU_STATUS_BUSY) != 0u ||
        (cmdq_status & LITENPU_CMDQ_STATUS_BUSY) != 0u) {
        return false;
    }

    return true;
}

int litenpu_wait_with_stats(
    litenpu_device_t *dev,
    litenpu_fence_t   fence,
    uint32_t          timeout_ms,
    uint64_t         *hw_cycles_out,
    uint64_t         *stall_cycles_out)
{
    const litenpu_kernel_backend_ops_t *kops;
    int rc;

    if (hw_cycles_out != NULL) {
        *hw_cycles_out = 0ULL;
    }
    if (stall_cycles_out != NULL) {
        *stall_cycles_out = 0ULL;
    }
    if (dev == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    kops = litenpu_get_kernel_backend_ops(dev->ops);
    if (kops != NULL) {
        uint32_t eff_tmo;
        if (kops->wait_fence_ext == NULL) {
            return LITENPU_ERR_BACKEND;
        }
        eff_tmo = (timeout_ms != 0u)
            ? timeout_ms
            : ((dev->default_timeout_ms != 0u) ? dev->default_timeout_ms : LITENPU_DEFAULT_WAIT_TIMEOUT_MS);
        rc = kops->wait_fence_ext(dev->bctx, &fence, eff_tmo, hw_cycles_out, stall_cycles_out);
        if (rc == LITENPU_OK) {
            sched_kernel_retire_fence(dev, &fence, LITENPU_POLL_DONE);
        } else if (rc != LITENPU_ERR_HAL_TIMEOUT && rc < 0) {
            sched_kernel_retire_fence(dev, &fence, (int32_t)rc);
        }
        return rc;
    }

    rc = litenpu_wait(dev, fence, timeout_ms);
    if (rc == LITENPU_OK && dev->ops != NULL && dev->ops->reg_read32 != NULL) {
        if (hw_cycles_out != NULL) {
            *hw_cycles_out = (uint64_t)dev->ops->reg_read32(
                dev->bctx, fence.core_id, LITENPU_REG_PERF_CYCLES);
        }
        if (stall_cycles_out != NULL) {
            *stall_cycles_out = (uint64_t)dev->ops->reg_read32(
                dev->bctx, fence.core_id, LITENPU_REG_PERF_STALL_CYCLES);
        }
    }
    return rc;
}

static int sched_wait_idle_kernel(
    litenpu_device_t                   *dev,
    const litenpu_kernel_backend_ops_t *kops,
    uint32_t                            core_id,
    uint32_t                            timeout_ms)
{
    uint32_t eff_timeout_ms;
    uint64_t start_us;
    uint64_t timeout_us;
    int first_err = LITENPU_OK;

    if (core_id != LITENPU_CORE_ANY && core_id >= dev->num_cores) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (kops->wait_fence_ext == NULL && kops->poll_fence_ext == NULL) {
        return LITENPU_ERR_BACKEND;
    }

    eff_timeout_ms = (timeout_ms != 0u)
        ? timeout_ms
        : ((dev->default_timeout_ms != 0u) ? dev->default_timeout_ms : LITENPU_DEFAULT_WAIT_TIMEOUT_MS);
    start_us   = (dev->ops != NULL && dev->ops->now_us != NULL) ? dev->ops->now_us(dev->bctx) : 0ULL;
    timeout_us = (uint64_t)eff_timeout_ms * 1000ULL;

    for (;;) {
        litenpu_fence_t next_f;
        bool found = false;
        uint32_t i;
        uint64_t cur_us;
        uint64_t elapsed_us;
        uint32_t rem_ms;
        int rc;

        litenpu_drv_memzero(&next_f, sizeof(next_f));
        litenpu_dev_lock(dev);
        if (dev->job_slots != NULL) {
            if (dev->job_slot_cap <= (uint32_t)LITENPU_JOB_ACTIVE_BITMAP_SLOTS) {
                i = litenpu_sched_active_bit_next(dev, 0u);
                while (i < dev->job_slot_cap) {
                    const litenpu_sched_job_slot_t *s = &dev->job_slots[i];
                    if (s->in_use != 0u && s->status_rc == LITENPU_POLL_PENDING &&
                        (core_id == LITENPU_CORE_ANY || s->core_id == core_id)) {
                        next_f.core_id     = s->core_id;
                        next_f.target_seq  = s->target_seq;
                        next_f.job_id      = s->job_id;
                        next_f.reset_epoch = s->reset_epoch;
                        found = true;
                        break;
                    }
                    i = litenpu_sched_active_bit_next(dev, i + 1u);
                }
            } else {
                for (i = 0u; i < dev->job_slot_cap; ++i) {
                    const litenpu_sched_job_slot_t *s = &dev->job_slots[i];
                    if (s->in_use != 0u && s->status_rc == LITENPU_POLL_PENDING &&
                        (core_id == LITENPU_CORE_ANY || s->core_id == core_id)) {
                        next_f.core_id     = s->core_id;
                        next_f.target_seq  = s->target_seq;
                        next_f.job_id      = s->job_id;
                        next_f.reset_epoch = s->reset_epoch;
                        found = true;
                        break;
                    }
                }
            }
        }
        litenpu_dev_unlock(dev);

        if (!found) {
            return first_err;
        }

        cur_us     = (dev->ops != NULL && dev->ops->now_us != NULL) ? dev->ops->now_us(dev->bctx) : start_us;
        elapsed_us = (cur_us >= start_us) ? (cur_us - start_us) : 0ULL;

        if (elapsed_us >= timeout_us) {
            if (kops->poll_fence_ext != NULL) {
                rc = kops->poll_fence_ext(dev->bctx, &next_f);
                if (rc == LITENPU_POLL_DONE) {
                    sched_kernel_retire_fence(dev, &next_f, LITENPU_POLL_DONE);
                    continue;
                }
                if (rc < 0) {
                    sched_kernel_retire_fence(dev, &next_f, (int32_t)rc);
                    if (first_err == LITENPU_OK) {
                        first_err = rc;
                    }
                    continue;
                }
            }
            return LITENPU_ERR_HAL_TIMEOUT;
        }

        rem_ms = sched_rem_us_to_wait_ms(timeout_us - elapsed_us, false);
        if (kops->wait_fence_ext != NULL) {
            rc = kops->wait_fence_ext(dev->bctx, &next_f, rem_ms, NULL, NULL);
        } else {
            rc = kops->poll_fence_ext(dev->bctx, &next_f);
            if (rc == LITENPU_POLL_DONE) {
                rc = LITENPU_OK;
            } else if (rc == LITENPU_POLL_PENDING) {
                continue;
            }
        }

        if (rc == LITENPU_OK) {
            sched_kernel_retire_fence(dev, &next_f, LITENPU_POLL_DONE);
        } else if (rc == LITENPU_ERR_HAL_TIMEOUT) {
            return LITENPU_ERR_HAL_TIMEOUT;
        } else {
            sched_kernel_retire_fence(dev, &next_f, (int32_t)rc);
            if (first_err == LITENPU_OK) {
                first_err = rc;
            }
        }
    }
}

int litenpu_wait_idle(litenpu_device_t *dev, uint32_t core_id, uint32_t timeout_ms)
{
    const litenpu_kernel_backend_ops_t *kops;
    uint32_t c_begin;
    uint32_t c_end;
    uint32_t eff_timeout_ms;
    uint64_t start_us;
    uint64_t timeout_us;
    uint64_t prev_us;
    uint32_t dead_clock_spins = 0u;
    int first_err = LITENPU_OK;

    if (dev == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    kops = litenpu_get_kernel_backend_ops(dev->ops);
    if (kops != NULL) {
        return sched_wait_idle_kernel(dev, kops, core_id, timeout_ms);
    }

    litenpu_dev_lock(dev);
    if (core_id == LITENPU_CORE_ANY) {
        c_begin = 0u;
        c_end   = dev->num_cores;
    } else if (core_id < dev->num_cores) {
        c_begin = core_id;
        c_end   = core_id + 1u;
    } else {
        litenpu_dev_unlock(dev);
        return LITENPU_ERR_INVALID_ARG;
    }

    eff_timeout_ms = (timeout_ms != 0u)
        ? timeout_ms
        : ((dev->default_timeout_ms != 0u) ? dev->default_timeout_ms : LITENPU_DEFAULT_WAIT_TIMEOUT_MS);

    start_us   = dev->ops->now_us(dev->bctx);
    prev_us    = start_us;
    timeout_us = (uint64_t)eff_timeout_ms * 1000ULL;
    {
        uint32_t init_c;
        for (init_c = c_begin; init_c < c_end; ++init_c) {
            litenpu_core_state_t *core = &dev->cores[init_c];
            if (core->active_jobs > 0u && dev->ops->reg_read32 != NULL) {
                uint32_t entry_rptr = core->hw_rptr;
                uint32_t entry_perf = dev->ops->reg_read32(
                    dev->bctx, init_c, LITENPU_REG_PERF_CYCLES
                );
                (void)sched_note_progress_locked(core, entry_rptr, entry_perf, start_us);
            }
        }
    }

    for (;;) {
        uint32_t busy_mask = 0u;
        uint32_t c;
        uint64_t cur_us;
        uint64_t elapsed_us;

        for (c = c_begin; c < c_end; ++c) {
            dev->cores[c].stats.poll_checks += 1ULL;
            if (!sched_core_is_idle_locked(dev, c, &first_err)) {
                busy_mask |= (1u << c);
            }
        }

        if (first_err < 0) {
            litenpu_dev_unlock(dev);
            return first_err;
        }
        if (busy_mask == 0u) {
            litenpu_dev_unlock(dev);
            return LITENPU_OK;
        }

        cur_us = dev->ops->now_us(dev->bctx);
        if (cur_us == prev_us) {
            dead_clock_spins += 1u;
            if (dead_clock_spins >= LITENPU_DEAD_CLOCK_GUARD_SPINS) {
                elapsed_us = timeout_us;
            } else {
                elapsed_us = (cur_us >= start_us) ? (cur_us - start_us) : 0ULL;
            }
        } else {
            dead_clock_spins = 0u;
            prev_us          = cur_us;
            elapsed_us       = (cur_us >= start_us) ? (cur_us - start_us) : 0ULL;
        }

        if (elapsed_us >= timeout_us) {
            busy_mask = 0u;
            for (c = c_begin; c < c_end; ++c) {
                if (!sched_core_is_idle_locked(dev, c, &first_err)) {
                    busy_mask |= (1u << c);
                }
            }
            if (first_err < 0) {
                litenpu_dev_unlock(dev);
                return first_err;
            }
            if (busy_mask == 0u) {
                litenpu_dev_unlock(dev);
                return LITENPU_OK;
            }

            /* Reset ONLY still-stalled core(s) in `busy_mask` that made zero progress. */
            {
                uint64_t check_us = dev->ops->now_us(dev->bctx);
                uint64_t stall_thresh_us = (dev->watchdog_stall_ms > 0u)
                    ? ((uint64_t)dev->watchdog_stall_ms * 1000ULL)
                    : timeout_us;

                for (c = c_begin; c < c_end; ++c) {
                    if ((busy_mask & (1u << c)) != 0u) {
                        litenpu_core_state_t *core = &dev->cores[c];
                        uint32_t cur_rptr = dev->ops->reg_read32(
                            dev->bctx, c, LITENPU_REG_CMDQ_RPTR
                        );
                        uint32_t cur_perf = dev->ops->reg_read32(
                            dev->bctx, c, LITENPU_REG_PERF_CYCLES
                        );
                        bool progressed = sched_note_progress_locked(
                            core, cur_rptr, cur_perf, check_us);
                        uint64_t no_prog_us = (check_us >= core->wd_last_progress_us)
                            ? (check_us - core->wd_last_progress_us)
                            : 0ULL;
                        bool made_progress = (dead_clock_spins < LITENPU_DEAD_CLOCK_GUARD_SPINS) &&
                                             (progressed || no_prog_us < stall_thresh_us);
                        if (!made_progress) {
                            core->stats.dma_timeout_count += 1u;
                            core->stats.last_err_idx       = cur_rptr;
                            core->stats.last_cmdq_status   = dev->ops->reg_read32(
                                dev->bctx, c, LITENPU_REG_CMDQ_STATUS
                            );
                            (void)litenpu_sched_reset_core_locked(
                                dev, c, true, LITENPU_ERR_HAL_TIMEOUT, cur_rptr, true
                            );
                        }
                    }
                }
            }
            litenpu_dev_unlock(dev);
            return LITENPU_ERR_HAL_TIMEOUT;
        }

        if (dev->enable_irqs && dev->ops->wait_irq != NULL) {
            uint64_t rem_us     = timeout_us - elapsed_us;
            uint32_t slice_ms   = sched_rem_us_to_wait_ms(rem_us, true);
            uint32_t ready_mask = 0u;
            void *bctx          = dev->bctx;
            int (*wait_fn)(void *, uint32_t, uint32_t *, uint32_t) = dev->ops->wait_irq;
            int wrc;

            litenpu_dev_unlock(dev);
            wrc = wait_fn(bctx, busy_mask, &ready_mask, slice_ms);
            litenpu_dev_lock(dev);

            if (wrc == LITENPU_OK && ready_mask != 0u) {
                for (c = c_begin; c < c_end; ++c) {
                    if ((ready_mask & (1u << c)) != 0u) {
                        dev->cores[c].stats.irq_wakeups += 1ULL;
                    }
                }
            }
        }
    }
}

/* Scheduler Throughput & Watchdog Recovery Telemetry APIs -------------------------------------- */

int litenpu_get_sched_stats(litenpu_device_t *dev, litenpu_sched_stats_t *stats_out)
{
    uint32_t c;

    if (dev == NULL || stats_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }

    litenpu_dev_lock(dev);
    litenpu_drv_memzero(stats_out, sizeof(*stats_out));

    stats_out->num_cores             = dev->num_cores;
    stats_out->total_watchdog_resets = dev->total_watchdog_resets;
    stats_out->total_submitted_jobs  = dev->total_submitted_jobs;
    stats_out->total_completed_jobs  = dev->total_completed_jobs;
    stats_out->total_failed_jobs     = dev->total_failed_jobs;

    for (c = 0u; c < dev->num_cores; ++c) {
        litenpu_core_state_t *core  = &dev->cores[c];
        core->stats.in_flight_descs = core->sw_wptr - core->hw_rptr;
        core->stats.reset_epoch     = core->reset_epoch;
        litenpu_drv_memcpy(&stats_out->cores[c], &core->stats, sizeof(core->stats));
    }

    litenpu_dev_unlock(dev);
    return LITENPU_OK;
}

void litenpu_reset_sched_stats(litenpu_device_t *dev)
{
    uint32_t c;

    if (dev == NULL) {
        return;
    }

    litenpu_dev_lock(dev);
    dev->total_watchdog_resets = 0u;
    dev->total_submitted_jobs  = 0ULL;
    dev->total_completed_jobs  = 0ULL;
    dev->total_failed_jobs     = 0ULL;

    for (c = 0u; c < dev->num_cores; ++c) {
        litenpu_core_state_t *core = &dev->cores[c];
        uint32_t live_inflight     = core->sw_wptr - core->hw_rptr;
        uint32_t live_epoch        = core->reset_epoch;

        litenpu_drv_memzero(&core->stats, sizeof(core->stats));
        core->stats.in_flight_descs      = live_inflight;
        core->stats.peak_in_flight_descs = live_inflight;
        core->stats.peak_active_jobs     = core->active_jobs;
        core->stats.reset_epoch          = live_epoch;
    }

    litenpu_dev_unlock(dev);
}

int litenpu_sched_core_telemetry(
    litenpu_device_t               *dev,
    uint32_t                        core_id,
    litenpu_sched_core_telemetry_t *out)
{
    litenpu_core_state_t *core;

    if (dev == NULL || out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (core_id >= dev->num_cores || core_id >= LITENPU_MAX_CORES) {
        return LITENPU_ERR_INVALID_ARG;
    }

    litenpu_drv_memzero(out, sizeof(*out));
    litenpu_dev_lock(dev);
    core = &dev->cores[core_id];
    out->active_jobs     = core->active_jobs;
    out->in_flight_descs = core->sw_wptr - core->hw_rptr;
    out->queued_descs    = core->queued_descs;
    out->watchdog_resets = core->stats.watchdog_resets;
    out->reset_epoch     = core->reset_epoch;
    out->completed_jobs  = core->stats.completed_jobs;
    litenpu_dev_unlock(dev);
    return LITENPU_OK;
}

int litenpu_get_device_stats(litenpu_device_t *dev, litenpu_device_stats_t *stats_out)
{
    const litenpu_kernel_backend_ops_t *kops;
    uint32_t c;

    if (dev == NULL || stats_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    kops = litenpu_get_kernel_backend_ops(dev->ops);
    if (kops != NULL && kops->query_device_stats != NULL) {
        return kops->query_device_stats(dev->bctx, stats_out);
    }

    litenpu_dev_lock(dev);
    litenpu_drv_memzero(stats_out, sizeof(*stats_out));

    stats_out->num_cores       = dev->num_cores;
    stats_out->watchdog_resets = dev->total_watchdog_resets;
    stats_out->submitted_jobs  = dev->total_submitted_jobs;
    stats_out->completed_jobs  = dev->total_completed_jobs;
    stats_out->failed_jobs     = dev->total_failed_jobs;

    for (c = 0u; c < dev->num_cores; ++c) {
        litenpu_core_state_t *core = &dev->cores[c];
        stats_out->active_jobs          += core->active_jobs;
        if (core->stats.peak_in_flight_descs > stats_out->peak_qdepth) {
            stats_out->peak_qdepth = core->stats.peak_in_flight_descs;
        }
        if (dev->ops != NULL && dev->ops->reg_read32 != NULL) {
            uint32_t perf_cyc = dev->ops->reg_read32(
                dev->bctx, c, LITENPU_REG_PERF_CYCLES
            );
            stats_out->total_hw_cycles    += (uint64_t)perf_cyc;
            stats_out->total_stall_cycles += (uint64_t)dev->ops->reg_read32(
                dev->bctx, c, LITENPU_REG_PERF_STALL_CYCLES
            );
            if (core->active_jobs > 0u &&
                (perf_cyc != core->wd_last_perf_cyc ||
                 core->hw_rptr != core->wd_last_rptr)) {
                uint64_t now_us = (dev->ops->now_us != NULL)
                    ? dev->ops->now_us(dev->bctx)
                    : 0ULL;
                (void)sched_note_progress_locked(core, core->hw_rptr, perf_cyc, now_us);
            } else if (perf_cyc != core->wd_last_perf_cyc) {
                core->wd_last_perf_cyc = perf_cyc;
            }
        }
        stats_out->per_core_completed[c] = core->stats.completed_jobs;
    }

    litenpu_dev_unlock(dev);
    return LITENPU_OK;
}
