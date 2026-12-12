/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Strictly Freestanding C99 multi-core `CommandRing v2` job scheduler, 64-bit
 * `AddrSpaceID` base relocation & `>4GB` sliding-window fixups, priority
 * software backpressure queue (`HIGH > NORMAL > LOW`), wrap-safe `IRQ_FENCE`
 * completion tracking, and per-core watchdog `soft_reset` fault recovery.
 *
 * Zero OS/POSIX/libc headers, zero `malloc`/`free`, and zero 64-bit software
 * division (`rv32im` libgcc-clean).
 */

#include "litenpu_types.h"

#include "litenpu_scheduler.h"
#include "litenpu_internal.h"

/* Internal Constants & Wrap-Safe Arithmetic Helpers -------------------------------------------- */

#define LITENPU_DEFERRED_FLAG_KEEP_BASES (1u << 0)
#define LITENPU_RESET_DRAIN_POLLS        64u
#define LITENPU_DEAD_CLOCK_GUARD_SPINS   1000000u

static inline bool sched_seq_reached(uint32_t actual_seq, uint32_t target_seq)
{
    return ((int32_t)(actual_seq - target_seq)) >= 0;
}

static inline uint8_t sched_desc_opcode(const litenpu_hw_tile_desc_t *d)
{
    return (uint8_t)((d->addr_space_cfg >> LITENPU_W15_DESC_OPCODE_SHIFT) &
                     LITENPU_W15_DESC_OPCODE_MASK);
}

static inline uint8_t sched_desc_op_space(const litenpu_hw_tile_desc_t *d)
{
    return (uint8_t)((d->addr_space_cfg >> LITENPU_W15_OP_SPACE_ID_SHIFT) &
                     LITENPU_W15_SPACE_MASK);
}

static inline uint32_t sched_core_ring_free_slots(const litenpu_core_state_t *core)
{
    uint32_t max_usable;
    uint32_t inflight;

    if (core->ring_size <= 1u) {
        return 0u;
    }
    max_usable = core->ring_size - 1u;
    inflight   = core->sw_wptr - core->hw_rptr;
    return (inflight < max_usable) ? (max_usable - inflight) : 0u;
}

static bool sched_addr_fits_core(
    const litenpu_core_state_t *core,
    litenpu_dev_addr_t          addr,
    uint64_t                    byte_len)
{
    uint8_t bits = core->caps.phys_addr_bits;
    uint64_t limit;

    if (byte_len > 0ULL && addr > (~(uint64_t)0ULL - (byte_len - 1ULL))) {
        return false;
    }
    if (bits == 0u || bits >= 64u) {
        return true;
    }
    limit = (1ULL << bits);
    if (addr >= limit) {
        return false;
    }
    return (byte_len <= (limit - addr));
}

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

/* Hardware `CommandRing v2` Per-Core Programming Helper ---------------------------------------- */

static void sched_program_core_hw_locked(litenpu_device_t *dev, uint32_t core_id)
{
    litenpu_core_state_t *core = &dev->cores[core_id];
    void *bctx = dev->bctx;
    void (*wr)(void *, uint32_t, uint32_t, uint32_t) = dev->ops->reg_write32;
    uint32_t (*rd)(void *, uint32_t, uint32_t)       = dev->ops->reg_read32;
    uint32_t s;
    uint32_t spin;

    /* Mask interrupts during reset & ring reconfiguration. */
    wr(bctx, core_id, LITENPU_REG_IRQ_ENABLE, 0u);

    /* Pulse CommandRing abort and TileEngine soft_reset to drain DMA and clear pointers/errors. */
    wr(bctx, core_id, LITENPU_REG_CMDQ_CTRL, LITENPU_CMDQ_CTRL_ABORT);
    wr(bctx, core_id, LITENPU_REG_CTRL, LITENPU_CTRL_SOFT_RESET);

    for (spin = 0u; spin < LITENPU_RESET_DRAIN_POLLS; ++spin) {
        uint32_t cstat = rd(bctx, core_id, LITENPU_REG_CMDQ_STATUS);
        uint32_t estat = rd(bctx, core_id, LITENPU_REG_STATUS);
        if (((cstat & LITENPU_CMDQ_STATUS_BUSY) == 0u) &&
            ((estat & LITENPU_STATUS_BUSY) == 0u)) {
            break;
        }
    }

    /* Synchronize `wptr` CSR storage to 0 and acknowledge any latched W1C IRQ status bits. */
    wr(bctx, core_id, LITENPU_REG_CMDQ_WPTR, 0u);
    wr(bctx, core_id, LITENPU_REG_IRQ_STATUS, LITENPU_IRQ_ALL_MASK);

    /* Reset hardware 64-bit `BASE_REG[0..6]` and invalidate software base address cache. */
    for (s = 0u; s < LITENPU_NUM_BINDABLE_SPACES; ++s) {
        wr(bctx, core_id, LITENPU_REG_BASE_LO(s), 0u);
        wr(bctx, core_id, LITENPU_REG_BASE_HI(s), 0u);
        core->cached_base_addrs[s] = 0ULL;
    }
    core->cached_base_valid_mask = 0u;

    if (dev->override_dma_timeout) {
        wr(bctx, core_id, LITENPU_REG_DMA_TIMEOUT_CYCLES, dev->dma_timeout_cycles);
    }

    /* Program 64-bit ring base address, power-of-two order, and optional IRQ mask. */
    wr(bctx, core_id, LITENPU_REG_CMDQ_RING_BASE_LO,
       (uint32_t)(core->ring_dev_addr & 0xFFFFFFFFULL));
    wr(bctx, core_id, LITENPU_REG_CMDQ_RING_BASE_HI,
       (uint32_t)((core->ring_dev_addr >> 32) & 0xFFFFFFFFULL));
    wr(bctx, core_id, LITENPU_REG_CMDQ_RING_ORDER, (uint32_t)core->ring_order);
    wr(bctx, core_id, LITENPU_REG_CMDQ_WPTR, 0u);

    if (dev->enable_irqs) {
        wr(bctx, core_id, LITENPU_REG_IRQ_ENABLE, LITENPU_IRQ_ALL_MASK);
    }

    core->sw_wptr                    = 0u;
    core->hw_rptr                    = rd(bctx, core_id, LITENPU_REG_CMDQ_RPTR);
    core->hw_completed_seq           = rd(bctx, core_id, LITENPU_REG_CMDQ_COMPLETED_SEQ);
    core->next_fence_seq             = core->hw_completed_seq;
    core->stats.in_flight_descs      = 0u;
    core->wd_last_rptr               = core->hw_rptr;
    core->wd_last_perf_cyc           = rd(bctx, core_id, LITENPU_REG_PERF_CYCLES);
    core->wd_last_progress_us        = dev->ops->now_us(bctx);
}

/* Job Tracking Slot Lookup & Allocation Helpers ------------------------------------------------ */

static litenpu_sched_job_slot_t *sched_find_job_slot_locked(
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

static litenpu_sched_job_slot_t *sched_alloc_job_slot_locked(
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
            *slot_idx_out     = cap;
            return &new_arr[cap];
        }
    }

    return NULL;
}

static inline void sched_free_slot_to_head_locked(
    litenpu_device_t         *dev,
    litenpu_sched_job_slot_t *slot,
    uint32_t                  slot_idx)
{
    litenpu_drv_memzero(slot, sizeof(*slot));
    litenpu_job_slot_set_next(slot, dev->free_job_head);
    dev->free_job_head = (int32_t)slot_idx;
}

static void sched_retire_slot_locked(
    litenpu_device_t         *dev,
    litenpu_core_state_t     *core,
    litenpu_sched_job_slot_t *slot,
    uint32_t                  slot_idx,
    int32_t                   new_rc)
{
    if (slot == NULL || slot->in_use == 0u || slot->status_rc != LITENPU_POLL_PENDING) {
        return;
    }

    slot->status_rc   = new_rc;
    slot->reserved[0] = LITENPU_JOB_SLOT_DISPATCHED;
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

    if (dev->retired_job_tail >= 0 && (uint32_t)dev->retired_job_tail < dev->job_slot_cap) {
        litenpu_job_slot_set_next(&dev->job_slots[(uint32_t)dev->retired_job_tail], (int32_t)slot_idx);
    } else {
        dev->retired_job_head = (int32_t)slot_idx;
    }
    dev->retired_job_tail = (int32_t)slot_idx;
}

static inline void sched_update_inflight_locked(litenpu_core_state_t *core)
{
    core->stats.in_flight_descs = core->sw_wptr - core->hw_rptr;
    if (core->stats.in_flight_descs > core->stats.peak_in_flight_descs) {
        core->stats.peak_in_flight_descs = core->stats.in_flight_descs;
    }
}

/* Deferred Software Priority Queue & Ring Descriptor Emission Helpers -------------------------- */

static void sched_deferred_remove_at_locked(litenpu_device_t *dev, uint32_t q_idx)
{
    litenpu_deferred_job_t *entry = &dev->deferred_queue[q_idx];
    uint32_t off;
    uint32_t cnt;
    uint32_t i;
    uint8_t prev_use;

    if (entry->in_use == 0u) {
        return;
    }

    prev_use = entry->in_use;
    off      = entry->desc_offset;
    cnt      = entry->desc_count;

    if (entry->dyn_descs != NULL) {
        if (dev->hooks.host_free != NULL) {
            dev->hooks.host_free(dev->hooks.user_ctx, entry->dyn_descs);
        }
        entry->dyn_descs = NULL;
    } else if (cnt > 0u && dev->deferred_descs != NULL && (off + cnt) <= dev->deferred_desc_used) {
        uint32_t tail = dev->deferred_desc_used - (off + cnt);
        for (i = 0u; i < tail; ++i) {
            litenpu_drv_memcpy(
                &dev->deferred_descs[off + i],
                &dev->deferred_descs[off + cnt + i],
                sizeof(litenpu_hw_tile_desc_t)
            );
        }
        dev->deferred_desc_used -= cnt;
        dev->deferred_desc_head  = 0u;

        for (i = 0u; i < dev->deferred_queue_cap; ++i) {
            if (i != q_idx &&
                dev->deferred_queue[i].in_use != 0u &&
                dev->deferred_queue[i].dyn_descs == NULL &&
                dev->deferred_queue[i].desc_offset > off) {
                dev->deferred_queue[i].desc_offset -= cnt;
            }
        }
    }

    litenpu_drv_memzero(entry, sizeof(*entry));
    if (prev_use == 1u && dev->deferred_job_count > 0u) {
        dev->deferred_job_count -= 1u;
    }
}

static bool sched_core_has_deferred_locked(const litenpu_device_t *dev, uint32_t core_id)
{
    uint32_t i;

    if (dev->deferred_job_count == 0u || dev->deferred_queue == NULL) {
        return false;
    }
    for (i = 0u; i < dev->deferred_queue_cap; ++i) {
        if (dev->deferred_queue[i].in_use == 1u &&
            dev->deferred_queue[i].core_id == core_id) {
            return true;
        }
    }
    return false;
}

static uint32_t sched_count_set_base_needed(
    const litenpu_core_state_t    *core,
    const litenpu_binding_table_t *bindings,
    uint32_t                       submit_flags)
{
    bool keep_bases = ((submit_flags & LITENPU_SUBMIT_FLAG_KEEP_BASES) != 0u);
    uint32_t count = 0u;
    uint32_t s;

    if (bindings != NULL) {
        for (s = 0u; s < LITENPU_NUM_BINDABLE_SPACES; ++s) {
            uint8_t bit = (uint8_t)(1u << s);
            if ((bindings->valid_mask & bit) != 0u) {
                if (!keep_bases ||
                    (core->cached_base_valid_mask & bit) == 0u ||
                    core->cached_base_addrs[s] != bindings->base_addrs[s]) {
                    count += 1u;
                }
            }
        }
    }

    /* If `SPACE_RAW (0)` was previously shifted (or `!keep_bases`), restore to 0. */
    if ((bindings == NULL || (bindings->valid_mask & 0x01u) == 0u) &&
        (core->cached_base_valid_mask & 0x01u) != 0u &&
        (!keep_bases || core->cached_base_addrs[0] != 0ULL)) {
        count += 1u;
    }

    return count;
}

static bool sched_needs_trailing_nop_fence(
    const litenpu_hw_tile_desc_t *descs,
    uint32_t                      num_descs)
{
    if (num_descs == 0u) {
        return true;
    }
    return (sched_desc_opcode(&descs[num_descs - 1u]) == (uint8_t)LITENPU_DESC_OP_SET_BASE);
}

static void sched_track_inline_set_base(
    litenpu_core_state_t         *core,
    const litenpu_hw_tile_desc_t *d)
{
    if (sched_desc_opcode(d) == (uint8_t)LITENPU_DESC_OP_SET_BASE) {
        uint8_t sp = sched_desc_op_space(d);
        if (sp < LITENPU_NUM_BINDABLE_SPACES) {
            uint64_t addr64 = (((uint64_t)d->weight_base) << 32) | (uint64_t)d->in_base;
            core->cached_base_addrs[sp]   = addr64;
            core->cached_base_valid_mask  = (uint8_t)(core->cached_base_valid_mask | (uint8_t)(1u << sp));
        }
    }
}

static int sched_sync_ring_range_locked(
    litenpu_device_t     *dev,
    litenpu_core_state_t *core,
    uint32_t              start_wptr,
    uint32_t              emit_count)
{
    uint32_t start_slot = start_wptr & core->ring_mask;
    uint32_t first_cnt;
    int rc;

    if (emit_count == 0u) {
        return LITENPU_OK;
    }

    if ((start_slot + emit_count) <= core->ring_size) {
        return dev->ops->mem_sync64(
            dev->bctx,
            core->ring_dev_addr + ((uint64_t)start_slot * (uint64_t)LITENPU_HW_DESC_BYTES),
            &core->ring_host[start_slot],
            (uint64_t)emit_count * (uint64_t)LITENPU_HW_DESC_BYTES,
            LITENPU_SYNC_TO_DEV
        );
    }

    first_cnt = core->ring_size - start_slot;
    rc = dev->ops->mem_sync64(
        dev->bctx,
        core->ring_dev_addr + ((uint64_t)start_slot * (uint64_t)LITENPU_HW_DESC_BYTES),
        &core->ring_host[start_slot],
        (uint64_t)first_cnt * (uint64_t)LITENPU_HW_DESC_BYTES,
        LITENPU_SYNC_TO_DEV
    );
    if (rc != LITENPU_OK) {
        return rc;
    }

    return dev->ops->mem_sync64(
        dev->bctx,
        core->ring_dev_addr,
        &core->ring_host[0],
        (uint64_t)(emit_count - first_cnt) * (uint64_t)LITENPU_HW_DESC_BYTES,
        LITENPU_SYNC_TO_DEV
    );
}

/*
 * Apply `>4GB` `graph->relocs` to a single descriptor copy without mutating `graph->descs`.
 * Note: `relocs` may be unsorted or sorted; scanning `num_relocs` (typically 0 or tiny) is O(1)
 * in practice and handles arbitrary reloc ordering safely.
 */
static int sched_prepare_payload_desc(
    const litenpu_core_state_t    *core,
    const litenpu_hw_tile_desc_t  *src_descs,
    uint32_t                       desc_idx,
    const litenpu_cmd_graph_t     *graph,
    const litenpu_binding_table_t *bindings,
    litenpu_hw_tile_desc_t        *out_desc)
{
    litenpu_drv_memcpy(out_desc, &src_descs[desc_idx], sizeof(*out_desc));

    if (graph != NULL && graph->num_relocs > 0u && graph->relocs != NULL) {
        uint32_t r;
        for (r = 0u; r < graph->num_relocs; ++r) {
            const litenpu_graph_reloc_t *rel = &graph->relocs[r];
            if (rel->desc_index == desc_idx) {
                uint8_t sp = rel->space_id;
                uint8_t bit;
                uint64_t base_root;
                uint64_t relocated_base;

                if (sp >= LITENPU_NUM_BINDABLE_SPACES) {
                    return LITENPU_ERR_INVALID_ARG;
                }
                bit = (uint8_t)(1u << sp);
                if (bindings != NULL && (bindings->valid_mask & bit) != 0u) {
                    base_root = bindings->base_addrs[sp];
                } else if ((core->cached_base_valid_mask & bit) != 0u) {
                    base_root = core->cached_base_addrs[sp];
                } else if (sp == (uint8_t)LITENPU_SPACE_RAW) {
                    base_root = 0ULL;
                } else {
                    return LITENPU_ERR_INVALID_ARG;
                }

                if (base_root > (~(uint64_t)0ULL - rel->base_delta)) {
                    return LITENPU_ERR_BOUNDS;
                }
                relocated_base = base_root + rel->base_delta;
                if (!sched_addr_fits_core(core, relocated_base, 0ULL)) {
                    return LITENPU_ERR_BOUNDS;
                }

                litenpu_hw_desc_make_set_base(
                    out_desc,
                    sp,
                    relocated_base,
                    rel->irq_fence != 0u
                );
            }
        }
    }

    return LITENPU_OK;
}

/*
 * Emit `OP_SET_BASE` bindings + payload descriptors + trailing `IRQ_FENCE` barrier directly
 * into `core->ring_host`, sync memory, update `job_slot`, and ring the `REG_CMDQ_WPTR` doorbell.
 * Guarantees `REG_CMDQ_COMPLETED_SEQ` advances by EXACTLY 1 per job.
 */
static int sched_emit_job_to_ring_locked(
    litenpu_device_t              *dev,
    uint32_t                       core_id,
    const litenpu_hw_tile_desc_t  *src_descs,
    uint32_t                       num_descs,
    const litenpu_cmd_graph_t     *graph,
    const litenpu_binding_table_t *bindings,
    uint32_t                       submit_flags,
    litenpu_sched_job_slot_t      *slot)
{
    litenpu_core_state_t *core = &dev->cores[core_id];
    uint32_t start_wptr = core->sw_wptr;
    uint32_t cur_wptr   = start_wptr;
    bool need_nop_fence = sched_needs_trailing_nop_fence(src_descs, num_descs);
    bool keep_bases     = ((submit_flags & LITENPU_SUBMIT_FLAG_KEEP_BASES) != 0u);
    uint32_t emit_count;
    uint32_t s;
    uint32_t i;
    int rc;

    /* 1. Emit `OP_SET_BASE` descriptors for bound/changed `bindings` (with `IRQ_FENCE = 0`). */
    if ((bindings == NULL || (bindings->valid_mask & 0x01u) == 0u) &&
        (core->cached_base_valid_mask & 0x01u) != 0u &&
        (!keep_bases || core->cached_base_addrs[0] != 0ULL)) {
        litenpu_hw_tile_desc_t *dst = &core->ring_host[cur_wptr & core->ring_mask];
        litenpu_hw_desc_make_set_base(dst, (uint8_t)LITENPU_SPACE_RAW, 0ULL, false);
        core->cached_base_addrs[0]  = 0ULL;
        core->cached_base_valid_mask = (uint8_t)(core->cached_base_valid_mask | 0x01u);
        cur_wptr += 1u;
    }

    if (bindings != NULL) {
        for (s = 0u; s < LITENPU_NUM_BINDABLE_SPACES; ++s) {
            uint8_t bit = (uint8_t)(1u << s);
            if ((bindings->valid_mask & bit) != 0u) {
                if (!keep_bases ||
                    (core->cached_base_valid_mask & bit) == 0u ||
                    core->cached_base_addrs[s] != bindings->base_addrs[s]) {
                    litenpu_hw_tile_desc_t *dst = &core->ring_host[cur_wptr & core->ring_mask];
                    litenpu_hw_desc_make_set_base(dst, (uint8_t)s, bindings->base_addrs[s], false);
                    core->cached_base_addrs[s]   = bindings->base_addrs[s];
                    core->cached_base_valid_mask  = (uint8_t)(core->cached_base_valid_mask | bit);
                    cur_wptr += 1u;
                }
            }
        }
    }

    /* 2. Emit payload descriptors (patching relocs on copy & enforcing single trailing fence). */
    for (i = 0u; i < num_descs; ++i) {
        litenpu_hw_tile_desc_t *dst = &core->ring_host[cur_wptr & core->ring_mask];
        bool is_final_fence_carrier = (!need_nop_fence && (i == (num_descs - 1u)));

        rc = sched_prepare_payload_desc(core, src_descs, i, graph, bindings, dst);
        if (rc != LITENPU_OK) {
            /* Roll back base cache validity conservatively on mid-copy relocation failure. */
            core->cached_base_valid_mask = 0u;
            return rc;
        }

        /* Re-evaluate if a relocation turned the final descriptor into `OP_SET_BASE`. */
        if (i == (num_descs - 1u) &&
            sched_desc_opcode(dst) == (uint8_t)LITENPU_DESC_OP_SET_BASE) {
            need_nop_fence         = true;
            is_final_fence_carrier = false;
        }

        if (is_final_fence_carrier) {
            dst->addr_space_cfg |= LITENPU_W15_IRQ_FENCE;
        } else {
            dst->addr_space_cfg &= ~LITENPU_W15_IRQ_FENCE;
        }

        sched_track_inline_set_base(core, dst);
        cur_wptr += 1u;
    }

    /* 3. Append trailing `OP_NOP_FENCE` if `num_descs == 0` or final descriptor was `OP_SET_BASE`. */
    if (need_nop_fence) {
        litenpu_hw_tile_desc_t *dst = &core->ring_host[cur_wptr & core->ring_mask];
        litenpu_hw_desc_make_nop_fence(dst, true);
        cur_wptr += 1u;
    }

    emit_count = cur_wptr - start_wptr;

    /* 4. Sync modified ring slice(s) to device before writing the `REG_CMDQ_WPTR` doorbell. */
    rc = sched_sync_ring_range_locked(dev, core, start_wptr, emit_count);
    if (rc != LITENPU_OK) {
        core->cached_base_valid_mask = 0u;
        return rc;
    }

    core->sw_wptr          = cur_wptr;
    core->next_fence_seq  += 1u;

    slot->start_wptr       = start_wptr;
    slot->end_wptr         = cur_wptr;
    slot->target_seq       = core->next_fence_seq;
    slot->reserved[0]      = LITENPU_JOB_SLOT_DISPATCHED;

    core->stats.submitted_descs += (uint64_t)emit_count;
    sched_update_inflight_locked(core);

    /* 5. Ring hardware `REG_CMDQ_WPTR` doorbell (step-by-1 when `SINGLE_TILE` debug flag is set). */
    if ((submit_flags & LITENPU_SUBMIT_FLAG_SINGLE_TILE) != 0u) {
        uint32_t step;
        for (step = 1u; step <= emit_count; ++step) {
            dev->ops->reg_write32(dev->bctx, core_id, LITENPU_REG_CMDQ_WPTR, start_wptr + step);
        }
    } else {
        dev->ops->reg_write32(dev->bctx, core_id, LITENPU_REG_CMDQ_WPTR, cur_wptr);
    }

    return LITENPU_OK;
}

/* Multi-Chunk Streaming Ring Submission (>1023 Descriptors) ------------------------------------ */

static void sched_clear_core_stream_locked(litenpu_device_t *dev, uint32_t core_id)
{
    litenpu_core_state_t *core = &dev->cores[core_id];

    if (core->stream_descs_owned != NULL) {
        if (dev->hooks.host_free != NULL) {
            dev->hooks.host_free(dev->hooks.user_ctx, core->stream_descs_owned);
        }
        core->stream_descs_owned = NULL;
    }
    if (core->stream_deferred_q_idx >= 0 &&
        (uint32_t)core->stream_deferred_q_idx < dev->deferred_queue_cap) {
        sched_deferred_remove_at_locked(dev, (uint32_t)core->stream_deferred_q_idx);
    }

    core->stream_active            = false;
    core->stream_job_id            = 0ULL;
    core->stream_job_slot_idx      = 0u;
    core->stream_descs_const       = NULL;
    core->stream_graph             = NULL;
    core->stream_deferred_q_idx    = -1;
    core->stream_num_descs         = 0u;
    core->stream_cursor            = 0u;
    core->stream_has_bindings      = false;
    core->stream_base_restore_raw0 = false;
    core->stream_base_pending_mask = 0u;
    core->stream_need_nop_fence    = false;
    core->stream_nop_emitted       = false;
    core->stream_submit_flags      = 0u;
}

static int sched_stream_feed_locked(litenpu_device_t *dev, uint32_t core_id)
{
    litenpu_core_state_t *core = &dev->cores[core_id];
    uint32_t free_slots;
    uint32_t start_wptr;
    uint32_t cur_wptr;
    uint32_t emitted = 0u;
    litenpu_hw_tile_desc_t *last_dst = NULL;
    bool is_final_chunk;
    uint32_t s;
    int rc;

    if (!core->stream_active) {
        return LITENPU_OK;
    }

    free_slots = sched_core_ring_free_slots(core);
    if (free_slots == 0u) {
        return LITENPU_OK;
    }

    start_wptr = core->sw_wptr;
    cur_wptr   = start_wptr;

    if (emitted < free_slots && core->stream_base_restore_raw0) {
        litenpu_hw_tile_desc_t *dst = &core->ring_host[cur_wptr & core->ring_mask];
        litenpu_hw_desc_make_set_base(dst, (uint8_t)LITENPU_SPACE_RAW, 0ULL, false);
        core->cached_base_addrs[0]     = 0ULL;
        core->cached_base_valid_mask   = (uint8_t)(core->cached_base_valid_mask | 0x01u);
        core->stream_base_restore_raw0 = false;
        last_dst = dst;
        cur_wptr += 1u;
        emitted  += 1u;
    }

    for (s = 0u; s < LITENPU_NUM_BINDABLE_SPACES && emitted < free_slots; ++s) {
        uint8_t bit = (uint8_t)(1u << s);
        if ((core->stream_base_pending_mask & bit) != 0u) {
            litenpu_hw_tile_desc_t *dst = &core->ring_host[cur_wptr & core->ring_mask];
            litenpu_dev_addr_t baddr = core->stream_bindings.base_addrs[s];
            litenpu_hw_desc_make_set_base(dst, (uint8_t)s, baddr, false);
            core->cached_base_addrs[s]     = baddr;
            core->cached_base_valid_mask   = (uint8_t)(core->cached_base_valid_mask | bit);
            core->stream_base_pending_mask = (uint8_t)(core->stream_base_pending_mask & (uint8_t)(~bit));
            last_dst = dst;
            cur_wptr += 1u;
            emitted  += 1u;
        }
    }

    while (emitted < free_slots && core->stream_cursor < core->stream_num_descs) {
        litenpu_hw_tile_desc_t *dst = &core->ring_host[cur_wptr & core->ring_mask];
        uint32_t idx = core->stream_cursor;

        if (core->stream_descs_owned != NULL) {
            litenpu_drv_memcpy(dst, &core->stream_descs_owned[idx], sizeof(*dst));
        } else {
            const litenpu_hw_tile_desc_t *src_base = core->stream_descs_const;
            if (core->stream_deferred_q_idx >= 0) {
                const litenpu_deferred_job_t *dj =
                    &dev->deferred_queue[(uint32_t)core->stream_deferred_q_idx];
                src_base = &dev->deferred_descs[dj->desc_offset];
            }
            rc = sched_prepare_payload_desc(
                core,
                src_base,
                idx,
                core->stream_graph,
                core->stream_has_bindings ? &core->stream_bindings : NULL,
                dst
            );
            if (rc != LITENPU_OK) {
                core->cached_base_valid_mask = 0u;
                return rc;
            }
        }

        if (idx == (core->stream_num_descs - 1u) &&
            sched_desc_opcode(dst) == (uint8_t)LITENPU_DESC_OP_SET_BASE) {
            core->stream_need_nop_fence = true;
        }

        dst->addr_space_cfg &= ~LITENPU_W15_IRQ_FENCE;
        sched_track_inline_set_base(core, dst);

        core->stream_cursor += 1u;
        last_dst = dst;
        cur_wptr += 1u;
        emitted  += 1u;
    }

    if (emitted < free_slots &&
        core->stream_cursor == core->stream_num_descs &&
        core->stream_need_nop_fence &&
        !core->stream_nop_emitted) {
        litenpu_hw_tile_desc_t *dst = &core->ring_host[cur_wptr & core->ring_mask];
        litenpu_hw_desc_make_nop_fence(dst, true);
        core->stream_nop_emitted = true;
        last_dst = dst;
        cur_wptr += 1u;
        emitted  += 1u;
    }

    is_final_chunk =
        (!core->stream_base_restore_raw0) &&
        (core->stream_base_pending_mask == 0u) &&
        (core->stream_cursor == core->stream_num_descs) &&
        (!core->stream_need_nop_fence || core->stream_nop_emitted);

    if (emitted > 0u) {
        last_dst->addr_space_cfg |= LITENPU_W15_IRQ_FENCE;

        rc = sched_sync_ring_range_locked(dev, core, start_wptr, emitted);
        if (rc != LITENPU_OK) {
            core->cached_base_valid_mask = 0u;
            return rc;
        }

        core->sw_wptr               = cur_wptr;
        core->next_fence_seq       += 1u;
        core->stats.submitted_descs += (uint64_t)emitted;
        sched_update_inflight_locked(core);

        if ((core->stream_submit_flags & LITENPU_SUBMIT_FLAG_SINGLE_TILE) != 0u) {
            uint32_t step;
            for (step = 1u; step <= emitted; ++step) {
                dev->ops->reg_write32(dev->bctx, core_id, LITENPU_REG_CMDQ_WPTR, start_wptr + step);
            }
        } else {
            dev->ops->reg_write32(dev->bctx, core_id, LITENPU_REG_CMDQ_WPTR, cur_wptr);
        }
    }

    if (is_final_chunk) {
        litenpu_sched_job_slot_t *slot = sched_find_job_slot_locked(
            dev, core->stream_job_id, core->stream_job_slot_idx + 1u);
        if (slot != NULL) {
            slot->end_wptr    = cur_wptr;
            slot->target_seq  = core->next_fence_seq;
            slot->reserved[0] = LITENPU_JOB_SLOT_DISPATCHED;
        }
        sched_clear_core_stream_locked(dev, core_id);
    }

    return LITENPU_OK;
}

static int sched_start_streaming_locked(
    litenpu_device_t              *dev,
    uint32_t                       core_id,
    const litenpu_hw_tile_desc_t  *src_descs,
    uint32_t                       num_descs,
    const litenpu_cmd_graph_t     *graph,
    const litenpu_binding_table_t *bindings,
    uint32_t                       submit_flags,
    litenpu_hw_tile_desc_t        *pre_owned_descs,
    int32_t                        pinned_deferred_q_idx,
    litenpu_sched_job_slot_t      *slot,
    uint32_t                       slot_idx)
{
    litenpu_core_state_t *core = &dev->cores[core_id];
    litenpu_hw_tile_desc_t *owned = pre_owned_descs;
    uint32_t s;
    uint32_t i;
    int rc;

    if (owned == NULL && pinned_deferred_q_idx < 0 && num_descs > 0u && dev->hooks.host_alloc != NULL) {
        owned = (litenpu_hw_tile_desc_t *)dev->hooks.host_alloc(
            dev->hooks.user_ctx,
            (size_t)num_descs * sizeof(litenpu_hw_tile_desc_t),
            64u
        );
        if (owned == NULL) {
            return LITENPU_ERR_NO_MEM;
        }
        for (i = 0u; i < num_descs; ++i) {
            rc = sched_prepare_payload_desc(core, src_descs, i, graph, bindings, &owned[i]);
            if (rc != LITENPU_OK) {
                dev->hooks.host_free(dev->hooks.user_ctx, owned);
                return rc;
            }
        }
    }

    core->stream_active         = true;
    core->stream_job_id         = slot->job_id;
    core->stream_job_slot_idx   = slot_idx;
    core->stream_descs_owned    = owned;
    core->stream_descs_const    = (owned == NULL && pinned_deferred_q_idx < 0) ? src_descs : NULL;
    core->stream_graph          = (owned == NULL && pinned_deferred_q_idx < 0) ? graph : NULL;
    core->stream_deferred_q_idx = pinned_deferred_q_idx;
    core->stream_num_descs      = num_descs;
    core->stream_cursor         = 0u;
    core->stream_submit_flags   = submit_flags;
    core->stream_nop_emitted    = false;

    if (bindings != NULL) {
        litenpu_drv_memcpy(&core->stream_bindings, bindings, sizeof(*bindings));
        core->stream_has_bindings = true;
    } else {
        litenpu_binding_init(&core->stream_bindings);
        core->stream_has_bindings = false;
    }

    {
        bool keep_bases = ((submit_flags & LITENPU_SUBMIT_FLAG_KEEP_BASES) != 0u);
        core->stream_base_restore_raw0 =
            (bindings == NULL || (bindings->valid_mask & 0x01u) == 0u) &&
            (core->cached_base_valid_mask & 0x01u) != 0u &&
            (!keep_bases || core->cached_base_addrs[0] != 0ULL);

        core->stream_base_pending_mask = 0u;
        if (bindings != NULL) {
            for (s = 0u; s < LITENPU_NUM_BINDABLE_SPACES; ++s) {
                uint8_t bit = (uint8_t)(1u << s);
                if ((bindings->valid_mask & bit) != 0u) {
                    if (!keep_bases ||
                        (core->cached_base_valid_mask & bit) == 0u ||
                        core->cached_base_addrs[s] != bindings->base_addrs[s]) {
                        core->stream_base_pending_mask = (uint8_t)(core->stream_base_pending_mask | bit);
                    }
                }
            }
        }
    }

    if (owned != NULL) {
        core->stream_need_nop_fence = sched_needs_trailing_nop_fence(owned, num_descs);
    } else {
        core->stream_need_nop_fence = sched_needs_trailing_nop_fence(src_descs, num_descs);
    }

    slot->start_wptr  = core->sw_wptr;
    slot->end_wptr    = core->sw_wptr;
    slot->target_seq  = core->next_fence_seq + 1u;
    slot->reserved[0] = LITENPU_JOB_SLOT_STREAMING;

    rc = sched_stream_feed_locked(dev, core_id);
    if (rc != LITENPU_OK) {
        if (pinned_deferred_q_idx >= 0) {
            core->stream_deferred_q_idx = -1;
        }
        sched_clear_core_stream_locked(dev, core_id);
        return rc;
    }

    return LITENPU_OK;
}

static void sched_drain_deferred_for_core_locked(litenpu_device_t *dev, uint32_t core_id)
{
    litenpu_core_state_t *core = &dev->cores[core_id];

    if (core->stream_active) {
        return;
    }

    while (dev->deferred_job_count > 0u) {
        int32_t best_q = -1;
        uint8_t best_prio = 0u;
        uint64_t best_job_id = ~(uint64_t)0ULL;
        uint32_t i;
        litenpu_deferred_job_t *djob;
        const litenpu_binding_table_t *bt;
        const litenpu_hw_tile_desc_t *staged;
        uint32_t set_base_cnt;
        uint32_t nop_cnt;
        uint32_t needed_slots;
        uint32_t max_ring_usable;
        uint32_t free_slots;
        uint32_t submit_flags;
        litenpu_sched_job_slot_t *slot;
        int rc;

        /* Pick highest-priority queued job for `core_id` (`HIGH > NORMAL > LOW`, FIFO by `job_id`). */
        for (i = 0u; i < dev->deferred_queue_cap; ++i) {
            const litenpu_deferred_job_t *cand = &dev->deferred_queue[i];
            if (cand->in_use != 1u || cand->core_id != core_id) {
                continue;
            }
            if (best_q < 0 ||
                cand->priority > best_prio ||
                (cand->priority == best_prio && cand->job_id < best_job_id)) {
                best_q      = (int32_t)i;
                best_prio   = cand->priority;
                best_job_id = cand->job_id;
            }
        }

        if (best_q < 0) {
            break;
        }

        djob   = &dev->deferred_queue[(uint32_t)best_q];
        bt     = djob->has_bindings ? &djob->bindings : NULL;
        staged = (djob->dyn_descs != NULL)
            ? djob->dyn_descs
            : ((djob->desc_count > 0u && dev->deferred_descs != NULL)
                ? &dev->deferred_descs[djob->desc_offset]
                : NULL);

        submit_flags = ((djob->bindings.reserved[0] & LITENPU_DEFERRED_FLAG_KEEP_BASES) != 0u)
            ? LITENPU_SUBMIT_FLAG_KEEP_BASES
            : 0u;
        if ((djob->bindings.reserved[1] & 1u) != 0u) {
            submit_flags |= LITENPU_SUBMIT_FLAG_SINGLE_TILE;
        }

        max_ring_usable = (core->ring_size > 1u) ? (core->ring_size - 1u) : 0u;
        set_base_cnt    = sched_count_set_base_needed(core, bt, submit_flags);
        nop_cnt         = sched_needs_trailing_nop_fence(staged, djob->desc_count) ? 1u : 0u;
        needed_slots    = set_base_cnt + djob->desc_count + nop_cnt;
        free_slots      = sched_core_ring_free_slots(core);

        if (needed_slots > max_ring_usable) {
            if (free_slots == 0u) {
                break;
            }
        } else if (free_slots < needed_slots) {
            /* Head-of-line priority preservation: wait for more ring slots to retire. */
            break;
        }

        slot = sched_find_job_slot_locked(dev, djob->job_id, djob->job_slot_idx + 1u);
        if (slot == NULL) {
            if (core->queued_descs >= djob->desc_count) {
                core->queued_descs -= djob->desc_count;
            } else {
                core->queued_descs = 0u;
            }
            sched_deferred_remove_at_locked(dev, (uint32_t)best_q);
            continue;
        }

        if (needed_slots > max_ring_usable) {
            litenpu_hw_tile_desc_t *owned_copy = djob->dyn_descs;
            uint32_t dcnt = djob->desc_count;
            int32_t pinned_q = -1;

            if (owned_copy != NULL) {
                djob->dyn_descs = NULL; /* Transfer ownership to `core->stream_descs_owned`. */
                rc = sched_start_streaming_locked(
                    dev, core_id, owned_copy, dcnt, NULL, bt, submit_flags,
                    owned_copy, -1, slot, djob->job_slot_idx
                );
                if (core->queued_descs >= dcnt) {
                    core->queued_descs -= dcnt;
                } else {
                    core->queued_descs = 0u;
                }
                sched_deferred_remove_at_locked(dev, (uint32_t)best_q);
            } else {
                /* Static bare-metal staging: pin `djob` in place until streaming completes. */
                djob->in_use = 2u;
                if (dev->deferred_job_count > 0u) {
                    dev->deferred_job_count -= 1u;
                }
                if (core->queued_descs >= dcnt) {
                    core->queued_descs -= dcnt;
                } else {
                    core->queued_descs = 0u;
                }
                pinned_q = best_q;
                rc = sched_start_streaming_locked(
                    dev, core_id, staged, dcnt, NULL, bt, submit_flags,
                    NULL, pinned_q, slot, djob->job_slot_idx
                );
                if (rc != LITENPU_OK) {
                    sched_deferred_remove_at_locked(dev, (uint32_t)best_q);
                }
            }

            if (rc != LITENPU_OK) {
                sched_retire_slot_locked(dev, core, slot, djob->job_slot_idx, (int32_t)rc);
            }
            break;
        }

        rc = sched_emit_job_to_ring_locked(
            dev,
            core_id,
            staged,
            djob->desc_count,
            NULL,
            bt,
            submit_flags,
            slot
        );

        if (core->queued_descs >= djob->desc_count) {
            core->queued_descs -= djob->desc_count;
        } else {
            core->queued_descs = 0u;
        }

        if (rc != LITENPU_OK) {
            sched_retire_slot_locked(dev, core, slot, djob->job_slot_idx, (int32_t)rc);
        }

        sched_deferred_remove_at_locked(dev, (uint32_t)best_q);
    }
}

/* Per-Core Hardware Progress Refresh & Automatic Fault Recovery -------------------------------- */

static void sched_retire_completed_slots_locked(
    litenpu_device_t *dev,
    uint32_t          core_id,
    uint32_t          hw_seq)
{
    litenpu_core_state_t *core = &dev->cores[core_id];
    uint32_t i;

    if (core->active_jobs == 0u || dev->job_slots == NULL) {
        return;
    }

    for (i = 0u; i < dev->job_slot_cap; ++i) {
        litenpu_sched_job_slot_t *slot = &dev->job_slots[i];
        if (slot->in_use != 0u &&
            slot->core_id == core_id &&
            slot->status_rc == LITENPU_POLL_PENDING &&
            slot->reserved[0] == LITENPU_JOB_SLOT_DISPATCHED &&
            slot->reset_epoch == core->reset_epoch) {
            if (sched_seq_reached(hw_seq, slot->target_seq)) {
                sched_retire_slot_locked(dev, core, slot, i, LITENPU_POLL_DONE);
                if (core->active_jobs == 0u) {
                    break;
                }
            }
        }
    }
}

/*
 * Inspect hardware CSRs (`STATUS`, `IRQ_STATUS`, `CMDQ_STATUS`, `RPTR`, `COMPLETED_SEQ`),
 * acknowledge W1C IRQs, retire completed fences, drain deferred jobs, or trigger automatic
 * per-core watchdog `soft_reset` recovery if a hardware error bit is asserted.
 * Returns `LITENPU_OK` if healthy, or `< 0` primary hardware error code if a fault occurred.
 */
static int sched_refresh_core_locked(litenpu_device_t *dev, uint32_t core_id)
{
    litenpu_core_state_t *core = &dev->cores[core_id];
    void *bctx = dev->bctx;
    uint32_t (*rd)(void *, uint32_t, uint32_t)       = dev->ops->reg_read32;
    void (*wr)(void *, uint32_t, uint32_t, uint32_t) = dev->ops->reg_write32;
    uint32_t status;
    uint32_t irq_status;
    uint32_t cmdq_status;
    uint32_t hw_rptr;
    uint32_t hw_seq;
    uint32_t perf_cyc;
    bool has_fault;

    status     = rd(bctx, core_id, LITENPU_REG_STATUS);
    irq_status = rd(bctx, core_id, LITENPU_REG_IRQ_STATUS);
    if ((irq_status & LITENPU_IRQ_ALL_MASK) != 0u) {
        wr(bctx, core_id, LITENPU_REG_IRQ_STATUS, irq_status & LITENPU_IRQ_ALL_MASK);
    }

    cmdq_status = rd(bctx, core_id, LITENPU_REG_CMDQ_STATUS);
    hw_rptr     = rd(bctx, core_id, LITENPU_REG_CMDQ_RPTR);
    hw_seq      = rd(bctx, core_id, LITENPU_REG_CMDQ_COMPLETED_SEQ);
    perf_cyc    = rd(bctx, core_id, LITENPU_REG_PERF_CYCLES);

    core->hw_rptr                = hw_rptr;
    core->hw_completed_seq       = hw_seq;
    core->stats.last_cmdq_status = cmdq_status;
    sched_update_inflight_locked(core);

    if (hw_rptr != core->wd_last_rptr ||
        perf_cyc != core->wd_last_perf_cyc ||
        core->active_jobs == 0u) {
        core->wd_last_rptr        = hw_rptr;
        core->wd_last_perf_cyc    = perf_cyc;
        core->wd_last_progress_us = dev->ops->now_us(bctx);
    }

    /* First retire any earlier jobs whose `IRQ_FENCE` completed prior to any subsequent fault. */
    sched_retire_completed_slots_locked(dev, core_id, hw_seq);
    if (core->active_jobs == 0u) {
        core->wd_last_progress_us = dev->ops->now_us(bctx);
    }

    has_fault = ((status & LITENPU_STATUS_ERR_MASK) != 0u) ||
                ((irq_status & LITENPU_IRQ_ERR_HALT) != 0u) ||
                ((cmdq_status & (LITENPU_CMDQ_STATUS_ERR |
                                 LITENPU_CMDQ_STATUS_DMA_ERR |
                                 LITENPU_CMDQ_STATUS_CFG_ERR |
                                 LITENPU_CMDQ_STATUS_DMA_TIMEOUT)) != 0u);

    if (has_fault) {
        bool is_timeout = ((status & LITENPU_STATUS_DMA_TIMEOUT) != 0u) ||
                          ((cmdq_status & LITENPU_CMDQ_STATUS_DMA_TIMEOUT) != 0u);
        bool is_cfg_err = ((status & LITENPU_STATUS_CFG_ERR) != 0u) ||
                          ((cmdq_status & LITENPU_CMDQ_STATUS_CFG_ERR) != 0u);
        bool is_dma_err = ((status & LITENPU_STATUS_DMA_ERR) != 0u) ||
                          ((cmdq_status & LITENPU_CMDQ_STATUS_DMA_ERR) != 0u);
        uint32_t err_idx = rd(bctx, core_id, LITENPU_REG_CMDQ_ERR_IDX);
        int32_t primary_rc;

        if (is_timeout) {
            core->stats.dma_timeout_count += 1u;
        }
        if (is_cfg_err) {
            core->stats.cfg_err_count += 1u;
        }
        if (is_dma_err || (!is_timeout && !is_cfg_err)) {
            core->stats.dma_err_count += 1u;
        }

        if (is_timeout) {
            primary_rc = LITENPU_ERR_HAL_TIMEOUT;
        } else if (is_cfg_err) {
            primary_rc = LITENPU_ERR_HAL_CFG;
        } else {
            primary_rc = LITENPU_ERR_HAL_DMA;
        }

        core->stats.last_err_idx     = err_idx;
        core->stats.last_cmdq_status = cmdq_status;

        (void)litenpu_sched_reset_core_locked(
            dev, core_id, true, primary_rc, err_idx, true
        );
        return (int)primary_rc;
    }

    /* Continue feeding active multi-chunk streaming job before draining deferred queue. */
    if (core->stream_active) {
        int s_rc = sched_stream_feed_locked(dev, core_id);
        if (s_rc != LITENPU_OK) {
            litenpu_sched_job_slot_t *slot = sched_find_job_slot_locked(
                dev, core->stream_job_id, core->stream_job_slot_idx + 1u);
            if (slot != NULL && slot->status_rc == LITENPU_POLL_PENDING) {
                uint32_t sidx = (uint32_t)(slot - dev->job_slots);
                sched_retire_slot_locked(dev, core, slot, sidx, (int32_t)s_rc);
            }
            sched_clear_core_stream_locked(dev, core_id);
            return s_rc;
        }
        hw_rptr  = rd(bctx, core_id, LITENPU_REG_CMDQ_RPTR);
        hw_seq   = rd(bctx, core_id, LITENPU_REG_CMDQ_COMPLETED_SEQ);
        perf_cyc = rd(bctx, core_id, LITENPU_REG_PERF_CYCLES);
        core->hw_rptr          = hw_rptr;
        core->hw_completed_seq = hw_seq;
        sched_update_inflight_locked(core);
        if (hw_rptr != core->wd_last_rptr || perf_cyc != core->wd_last_perf_cyc) {
            core->wd_last_rptr        = hw_rptr;
            core->wd_last_perf_cyc    = perf_cyc;
            core->wd_last_progress_us = dev->ops->now_us(bctx);
        }
        sched_retire_completed_slots_locked(dev, core_id, hw_seq);
    }

    /* Advance any backpressured priority-queued jobs now that `hw_rptr` has progressed. */
    if (!core->stream_active && dev->deferred_job_count > 0u) {
        sched_drain_deferred_for_core_locked(dev, core_id);

        /* Re-sample `rptr` / `completed_seq` in case synchronous mock executed drained jobs. */
        hw_rptr  = rd(bctx, core_id, LITENPU_REG_CMDQ_RPTR);
        hw_seq   = rd(bctx, core_id, LITENPU_REG_CMDQ_COMPLETED_SEQ);
        perf_cyc = rd(bctx, core_id, LITENPU_REG_PERF_CYCLES);
        core->hw_rptr          = hw_rptr;
        core->hw_completed_seq = hw_seq;
        sched_update_inflight_locked(core);
        if (hw_rptr != core->wd_last_rptr || perf_cyc != core->wd_last_perf_cyc) {
            core->wd_last_rptr        = hw_rptr;
            core->wd_last_perf_cyc    = perf_cyc;
            core->wd_last_progress_us = dev->ops->now_us(bctx);
        }
        sched_retire_completed_slots_locked(dev, core_id, hw_seq);
    }

    return LITENPU_OK;
}

/* Cross-Unit Internal Lifecycle & Watchdog Recovery Hooks -------------------------------------- */

int litenpu_sched_init_device(litenpu_device_t *dev, const litenpu_device_cfg_t *cfg)
{
    uint32_t c;

    if (dev == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }

    for (c = 0u; c < dev->num_cores; ++c) {
        litenpu_core_state_t *core = &dev->cores[c];
        bool has_static_ring = (cfg != NULL && cfg->pools.cmdq_ring_host[c] != NULL);
        uint8_t max_hw_order = (core->caps.max_ring_order != 0u)
            ? core->caps.max_ring_order
            : (uint8_t)LITENPU_CMDQ_MAX_RING_ORDER;
        uint8_t order;
        uint32_t ring_size;
        uint64_t ring_bytes;

        if (max_hw_order < (uint8_t)LITENPU_CMDQ_MIN_RING_ORDER) {
            return LITENPU_ERR_INVALID_ARG;
        }
        if (max_hw_order > (uint8_t)LITENPU_CMDQ_MAX_RING_ORDER) {
            max_hw_order = (uint8_t)LITENPU_CMDQ_MAX_RING_ORDER;
        }

        if (has_static_ring) {
            order = (cfg->pools.cmdq_ring_order != 0u)
                ? cfg->pools.cmdq_ring_order
                : dev->requested_ring_order;
            if (order < (uint8_t)LITENPU_CMDQ_MIN_RING_ORDER || order > max_hw_order) {
                return LITENPU_ERR_INVALID_ARG;
            }
        } else if (cfg != NULL && cfg->cmdq_ring_order != 0u) {
            order = cfg->cmdq_ring_order;
            if (order < (uint8_t)LITENPU_CMDQ_MIN_RING_ORDER || order > max_hw_order) {
                return LITENPU_ERR_INVALID_ARG;
            }
        } else {
            order = dev->requested_ring_order;
            if (order < (uint8_t)LITENPU_CMDQ_MIN_RING_ORDER) {
                order = (uint8_t)LITENPU_CMDQ_MIN_RING_ORDER;
            }
            if (order > max_hw_order) {
                order = max_hw_order;
            }
        }

        ring_size  = (1u << order);
        ring_bytes = (uint64_t)ring_size * (uint64_t)LITENPU_HW_DESC_BYTES;

        if (has_static_ring) {
            litenpu_dev_addr_t sdev = cfg->pools.cmdq_ring_dev_addrs[c];
            void *shost             = (void *)cfg->pools.cmdq_ring_host[c];

            if (sdev == LITENPU_DEV_ADDR_INVALID) {
                return LITENPU_ERR_INVALID_ARG;
            }
            if (((sdev & ((uint64_t)LITENPU_ALIGN_BYTES - 1ULL)) != 0ULL) ||
                (((uintptr_t)shost & ((uintptr_t)LITENPU_ALIGN_BYTES - 1u)) != 0u)) {
                return LITENPU_ERR_ALIGNMENT;
            }
            if (!sched_addr_fits_core(core, sdev, ring_bytes)) {
                return LITENPU_ERR_BOUNDS;
            }

            core->ring_host           = (litenpu_hw_tile_desc_t *)shost;
            core->ring_dev_addr       = sdev;
            core->ring_alloc_bytes    = ring_bytes;
            core->ring_is_static_pool = true;
        } else {
            litenpu_dev_addr_t daddr = LITENPU_DEV_ADDR_INVALID;
            void *hptr               = NULL;
            int rc = dev->ops->mem_alloc64(
                dev->bctx,
                ring_bytes,
                (uint64_t)LITENPU_ALIGN_BYTES,
                &daddr,
                &hptr
            );
            if (rc != LITENPU_OK) {
                return rc;
            }
            if (hptr == NULL || daddr == LITENPU_DEV_ADDR_INVALID) {
                if (hptr != NULL || daddr != LITENPU_DEV_ADDR_INVALID) {
                    dev->ops->mem_free64(dev->bctx, daddr, hptr, ring_bytes);
                }
                return LITENPU_ERR_NO_MEM;
            }
            if ((daddr & ((uint64_t)LITENPU_ALIGN_BYTES - 1ULL)) != 0ULL) {
                dev->ops->mem_free64(dev->bctx, daddr, hptr, ring_bytes);
                return LITENPU_ERR_ALIGNMENT;
            }
            if (!sched_addr_fits_core(core, daddr, ring_bytes)) {
                dev->ops->mem_free64(dev->bctx, daddr, hptr, ring_bytes);
                return LITENPU_ERR_BOUNDS;
            }

            core->ring_host           = (litenpu_hw_tile_desc_t *)hptr;
            core->ring_dev_addr       = daddr;
            core->ring_alloc_bytes    = ring_bytes;
            core->ring_is_static_pool = false;
        }

        core->ring_order           = order;
        core->ring_size            = ring_size;
        core->ring_mask            = ring_size - 1u;
        core->queued_descs         = 0u;
        core->reset_epoch          = 0u;
        core->stats.reset_epoch    = 0u;
        core->stream_active        = false;
        core->stream_descs_owned   = NULL;
        core->stream_deferred_q_idx = -1;

        litenpu_drv_memzero(core->ring_host, (size_t)ring_bytes);
        (void)dev->ops->mem_sync64(
            dev->bctx,
            core->ring_dev_addr,
            core->ring_host,
            ring_bytes,
            LITENPU_SYNC_TO_DEV
        );

        sched_program_core_hw_locked(dev, c);
    }

    return LITENPU_OK;
}

void litenpu_sched_shutdown_device(litenpu_device_t *dev)
{
    uint32_t c;

    if (dev == NULL || dev->ops == NULL) {
        return;
    }

    for (c = 0u; c < dev->num_cores; ++c) {
        litenpu_core_state_t *core = &dev->cores[c];
        sched_clear_core_stream_locked(dev, c);
        if (core->ring_host != NULL || core->ring_alloc_bytes != 0ULL) {
            if (dev->ops->reg_write32 != NULL) {
                dev->ops->reg_write32(dev->bctx, c, LITENPU_REG_IRQ_ENABLE, 0u);
                dev->ops->reg_write32(dev->bctx, c, LITENPU_REG_CMDQ_CTRL, LITENPU_CMDQ_CTRL_ABORT);
                dev->ops->reg_write32(dev->bctx, c, LITENPU_REG_CTRL, LITENPU_CTRL_SOFT_RESET);
                dev->ops->reg_write32(dev->bctx, c, LITENPU_REG_CMDQ_WPTR, 0u);
                dev->ops->reg_write32(dev->bctx, c, LITENPU_REG_IRQ_STATUS, LITENPU_IRQ_ALL_MASK);
            }
            if (!core->ring_is_static_pool &&
                core->ring_host != NULL &&
                dev->ops->mem_free64 != NULL) {
                dev->ops->mem_free64(
                    dev->bctx,
                    core->ring_dev_addr,
                    core->ring_host,
                    core->ring_alloc_bytes
                );
            }
            core->ring_host           = NULL;
            core->ring_dev_addr       = 0ULL;
            core->ring_alloc_bytes    = 0ULL;
            core->ring_is_static_pool = false;
        }
    }

    if (dev->deferred_queue != NULL) {
        uint32_t qi;
        for (qi = 0u; qi < dev->deferred_queue_cap; ++qi) {
            if (dev->deferred_queue[qi].in_use != 0u) {
                sched_deferred_remove_at_locked(dev, qi);
            }
        }
    }
}

int litenpu_sched_reset_core_locked(
    litenpu_device_t *dev,
    uint32_t          core_id,
    bool              is_watchdog,
    int32_t           primary_err_rc,
    uint32_t          fault_wptr,
    bool              has_fault_wptr)
{
    litenpu_core_state_t *core;
    int32_t eff_err = (primary_err_rc < 0) ? primary_err_rc : LITENPU_ERR_CORE_RESET;
    int32_t primary_slot_idx = -1;
    uint32_t i;

    if (dev == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (core_id >= dev->num_cores) {
        return LITENPU_ERR_INVALID_ARG;
    }

    core = &dev->cores[core_id];

    /* 1. Identify which dispatched/streaming pending job slot on `core_id` owns `fault_wptr`. */
    if (has_fault_wptr && dev->job_slots != NULL) {
        for (i = 0u; i < dev->job_slot_cap; ++i) {
            const litenpu_sched_job_slot_t *slot = &dev->job_slots[i];
            if (slot->in_use != 0u &&
                slot->core_id == core_id &&
                slot->status_rc == LITENPU_POLL_PENDING &&
                (slot->reserved[0] == LITENPU_JOB_SLOT_DISPATCHED ||
                 slot->reserved[0] == LITENPU_JOB_SLOT_STREAMING)) {
                uint32_t span = slot->end_wptr - slot->start_wptr;
                uint32_t off  = fault_wptr - slot->start_wptr;
                if (off < span) {
                    primary_slot_idx = (int32_t)i;
                    break;
                }
            }
        }

        /* Fallback: if `fault_wptr` was masked or outside range, pick oldest dispatched/streaming slot. */
        if (primary_slot_idx < 0) {
            uint64_t oldest_id = ~(uint64_t)0ULL;
            for (i = 0u; i < dev->job_slot_cap; ++i) {
                const litenpu_sched_job_slot_t *slot = &dev->job_slots[i];
                if (slot->in_use != 0u &&
                    slot->core_id == core_id &&
                    slot->status_rc == LITENPU_POLL_PENDING &&
                    (slot->reserved[0] == LITENPU_JOB_SLOT_DISPATCHED ||
                     slot->reserved[0] == LITENPU_JOB_SLOT_STREAMING) &&
                    slot->job_id < oldest_id) {
                    oldest_id        = slot->job_id;
                    primary_slot_idx = (int32_t)i;
                }
            }
        }
    }

    /* 2. Cancel active stream & all deferred jobs targeting ONLY `core_id`. */
    sched_clear_core_stream_locked(dev, core_id);
    if (dev->deferred_queue != NULL) {
        for (i = 0u; i < dev->deferred_queue_cap; ++i) {
            if (dev->deferred_queue[i].in_use != 0u &&
                dev->deferred_queue[i].core_id == core_id) {
                sched_deferred_remove_at_locked(dev, i);
            }
        }
    }
    core->queued_descs = 0u;

    /* 3. Mark all pending (in-flight & queued) job slots on `core_id` as failed. */
    if (dev->job_slots != NULL) {
        for (i = 0u; i < dev->job_slot_cap; ++i) {
            litenpu_sched_job_slot_t *slot = &dev->job_slots[i];
            if (slot->in_use != 0u &&
                slot->core_id == core_id &&
                slot->status_rc == LITENPU_POLL_PENDING) {
                int32_t slot_err = (!has_fault_wptr || (int32_t)i == primary_slot_idx)
                    ? eff_err
                    : LITENPU_ERR_CORE_RESET;
                sched_retire_slot_locked(dev, core, slot, i, slot_err);
            }
        }
    }

    /* 4. Increment epoch & watchdog telemetry, soft-reset ONLY `core_id`, and re-enable ring. */
    core->reset_epoch      += 1u;
    core->stats.reset_epoch = core->reset_epoch;
    if (is_watchdog) {
        core->stats.watchdog_resets += 1u;
        dev->total_watchdog_resets  += 1u;
    }

    sched_program_core_hw_locked(dev, core_id);
    return LITENPU_OK;
}

/* Target Core Selection & Unified Job Submission Pipeline -------------------------------------- */

static uint32_t sched_core_active_jobs_locked(const litenpu_device_t *dev, uint32_t core_id)
{
    return dev->cores[core_id].active_jobs;
}

static bool sched_core_is_active_locked(const litenpu_device_t *dev, uint32_t core_id)
{
    const litenpu_core_state_t *core = &dev->cores[core_id];
    return (core->active_jobs > 0u) ||
           core->stream_active ||
           (core->sw_wptr != core->hw_rptr) ||
           sched_core_has_deferred_locked(dev, core_id);
}

static int sched_select_core_locked(
    litenpu_device_t *dev,
    uint32_t          preferred_core,
    uint32_t          required_features,
    uint32_t         *core_out)
{
    uint32_t i;
    int32_t best_core = -1;
    uint32_t best_descs = 0xFFFFFFFFu;
    uint32_t best_jobs  = 0xFFFFFFFFu;
    uint32_t active_cores = 0u;
    bool cap_active = false;

    if (preferred_core != LITENPU_CORE_ANY) {
        if (preferred_core >= dev->num_cores) {
            return LITENPU_ERR_INVALID_ARG;
        }
        if ((dev->cores[preferred_core].caps.feature_mask & required_features) != required_features) {
            return LITENPU_ERR_HW_CAPS_MISMATCH;
        }
        (void)sched_refresh_core_locked(dev, preferred_core);
        *core_out = preferred_core;
        return LITENPU_OK;
    }

    if (dev->max_inflight_dma_cores > 0u) {
        bool has_active_compat = false;
        for (i = 0u; i < dev->num_cores; ++i) {
            litenpu_core_state_t *core = &dev->cores[i];
            (void)sched_refresh_core_locked(dev, i);
            if (sched_core_is_active_locked(dev, i)) {
                active_cores += 1u;
                if ((core->caps.feature_mask & required_features) == required_features) {
                    has_active_compat = true;
                }
            }
        }
        if (active_cores >= dev->max_inflight_dma_cores && has_active_compat) {
            cap_active = true;
        }
    }

    for (i = 0u; i < dev->num_cores; ++i) {
        uint32_t c = (dev->rr_cursor + i) % dev->num_cores;
        litenpu_core_state_t *core = &dev->cores[c];
        uint32_t load_descs;
        uint32_t load_jobs;

        if ((core->caps.feature_mask & required_features) != required_features) {
            continue;
        }

        if (dev->max_inflight_dma_cores == 0u) {
            (void)sched_refresh_core_locked(dev, c);
        } else if (cap_active && !sched_core_is_active_locked(dev, c)) {
            continue;
        }

        load_descs = (core->sw_wptr - core->hw_rptr) + core->queued_descs;
        if (core->stream_active && core->stream_num_descs >= core->stream_cursor) {
            load_descs += (core->stream_num_descs - core->stream_cursor) + 1u;
        }
        load_jobs = sched_core_active_jobs_locked(dev, c);

        if (best_core < 0 ||
            (!core->stream_active && dev->cores[(uint32_t)best_core].stream_active) ||
            ((core->stream_active == dev->cores[(uint32_t)best_core].stream_active) &&
             (load_descs < best_descs ||
              (load_descs == best_descs && load_jobs < best_jobs)))) {
            best_core  = (int32_t)c;
            best_descs = load_descs;
            best_jobs  = load_jobs;
        }
    }

    if (best_core < 0) {
        return LITENPU_ERR_HW_CAPS_MISMATCH;
    }

    dev->rr_cursor = ((uint32_t)best_core + 1u) % dev->num_cores;
    *core_out      = (uint32_t)best_core;
    return LITENPU_OK;
}

static int sched_enqueue_deferred_locked(
    litenpu_device_t              *dev,
    uint32_t                       core_id,
    const litenpu_hw_tile_desc_t  *src_descs,
    uint32_t                       num_descs,
    const litenpu_cmd_graph_t     *graph,
    const litenpu_binding_table_t *bindings,
    const litenpu_submit_opts_t   *eff_opts,
    litenpu_sched_job_slot_t      *slot,
    uint32_t                       slot_idx)
{
    litenpu_core_state_t *core = &dev->cores[core_id];
    int32_t q_idx = -1;
    uint32_t i;
    uint32_t desc_off = 0u;
    litenpu_hw_tile_desc_t *dyn_descs = NULL;
    litenpu_deferred_job_t *djob;

    if (dev->deferred_queue == NULL || dev->deferred_queue_cap == 0u) {
        return LITENPU_ERR_POOL_EXHAUSTED;
    }

    for (i = 0u; i < dev->deferred_queue_cap; ++i) {
        if (dev->deferred_queue[i].in_use == 0u) {
            q_idx = (int32_t)i;
            break;
        }
    }
    if (q_idx < 0 && dev->deferred_dynamic && dev->hooks.host_alloc != NULL &&
        dev->deferred_queue_cap < 65536u) {
        uint32_t old_cap = dev->deferred_queue_cap;
        uint32_t new_cap = old_cap * 2u;
        litenpu_deferred_job_t *new_q = (litenpu_deferred_job_t *)dev->hooks.host_alloc(
            dev->hooks.user_ctx,
            (size_t)new_cap * sizeof(litenpu_deferred_job_t),
            64u
        );
        if (new_q != NULL) {
            litenpu_drv_memcpy(new_q, dev->deferred_queue, (size_t)old_cap * sizeof(litenpu_deferred_job_t));
            litenpu_drv_memzero(&new_q[old_cap], (size_t)(new_cap - old_cap) * sizeof(litenpu_deferred_job_t));
            dev->hooks.host_free(dev->hooks.user_ctx, dev->deferred_queue);
            dev->deferred_queue     = new_q;
            dev->deferred_queue_cap = new_cap;
            q_idx                   = (int32_t)old_cap;
        }
    }
    if (q_idx < 0) {
        return LITENPU_ERR_JOB_TABLE_FULL;
    }

    if (num_descs > 0u) {
        if (dev->hooks.host_alloc != NULL) {
            dyn_descs = (litenpu_hw_tile_desc_t *)dev->hooks.host_alloc(
                dev->hooks.user_ctx,
                (size_t)num_descs * sizeof(litenpu_hw_tile_desc_t),
                64u
            );
            if (dyn_descs == NULL) {
                return LITENPU_ERR_NO_MEM;
            }
            for (i = 0u; i < num_descs; ++i) {
                int rc = sched_prepare_payload_desc(
                    core, src_descs, i, graph, bindings, &dyn_descs[i]
                );
                if (rc != LITENPU_OK) {
                    dev->hooks.host_free(dev->hooks.user_ctx, dyn_descs);
                    return rc;
                }
            }
        } else {
            if (dev->deferred_descs == NULL ||
                num_descs > (dev->deferred_desc_cap - dev->deferred_desc_used)) {
                return LITENPU_ERR_POOL_EXHAUSTED;
            }
            desc_off = dev->deferred_desc_used;
            for (i = 0u; i < num_descs; ++i) {
                int rc = sched_prepare_payload_desc(
                    core,
                    src_descs,
                    i,
                    graph,
                    bindings,
                    &dev->deferred_descs[desc_off + i]
                );
                if (rc != LITENPU_OK) {
                    return rc;
                }
            }
            dev->deferred_desc_used += num_descs;
            dev->deferred_desc_head  = 0u;
        }
    }

    djob = &dev->deferred_queue[(uint32_t)q_idx];
    litenpu_drv_memzero(djob, sizeof(*djob));
    djob->job_id       = slot->job_id;
    djob->job_slot_idx = slot_idx;
    djob->core_id      = core_id;
    djob->desc_offset  = desc_off;
    djob->desc_count   = num_descs;
    djob->dyn_descs    = dyn_descs;
    if (bindings != NULL) {
        litenpu_drv_memcpy(&djob->bindings, bindings, sizeof(*bindings));
        djob->has_bindings = true;
    } else {
        litenpu_binding_init(&djob->bindings);
        djob->has_bindings = false;
    }
    djob->bindings.reserved[0] = ((eff_opts->flags & LITENPU_SUBMIT_FLAG_KEEP_BASES) != 0u)
        ? (uint8_t)LITENPU_DEFERRED_FLAG_KEEP_BASES
        : 0u;
    djob->bindings.reserved[1] = ((eff_opts->flags & LITENPU_SUBMIT_FLAG_SINGLE_TILE) != 0u)
        ? 1u
        : 0u;
    djob->priority = (uint8_t)eff_opts->priority;
    djob->in_use   = 1u;

    dev->deferred_job_count += 1u;
    core->queued_descs      += num_descs;

    slot->reserved[0] = LITENPU_JOB_SLOT_QUEUED;
    return LITENPU_OK;
}

static int sched_submit_common(
    litenpu_device_t              *dev,
    const litenpu_hw_tile_desc_t  *descs,
    uint32_t                       num_descs,
    const litenpu_cmd_graph_t     *graph,
    const litenpu_binding_table_t *bindings,
    const litenpu_submit_opts_t   *opts,
    litenpu_fence_t               *fence_out)
{
    litenpu_submit_opts_t eff_opts;
    uint32_t req_features = (graph != NULL) ? graph->required_features : 0u;
    uint32_t core_id = 0u;
    litenpu_core_state_t *core;
    uint32_t slot_idx = 0u;
    litenpu_sched_job_slot_t *slot;
    uint32_t set_base_cnt;
    uint32_t nop_cnt;
    uint32_t needed_slots;
    uint32_t worst_case_slots;
    uint32_t max_ring_usable;
    uint32_t free_slots;
    uint64_t job_id;
    int rc;

    if (dev == NULL || fence_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (num_descs > 0u && descs == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }

    if (opts != NULL) {
        litenpu_drv_memcpy(&eff_opts, opts, sizeof(eff_opts));
    } else {
        litenpu_submit_opts_init_default(&eff_opts);
    }

    if ((int)eff_opts.priority < (int)LITENPU_PRIO_LOW ||
        (int)eff_opts.priority > (int)LITENPU_PRIO_HIGH) {
        return LITENPU_ERR_INVALID_ARG;
    }

    if (bindings != NULL && (bindings->valid_mask & ~0x7Fu) != 0u) {
        return LITENPU_ERR_INVALID_ARG;
    }

    litenpu_dev_lock(dev);

    rc = sched_select_core_locked(dev, eff_opts.preferred_core, req_features, &core_id);
    if (rc != LITENPU_OK) {
        litenpu_dev_unlock(dev);
        return rc;
    }

    core = &dev->cores[core_id];

    /* Verify bindable spaces `1..6` referenced by `graph` are bound (or cached). */
    if (graph != NULL) {
        uint32_t s;
        for (s = 1u; s < LITENPU_NUM_BINDABLE_SPACES; ++s) {
            uint8_t bit = (uint8_t)(1u << s);
            if ((graph->used_space_mask & (uint32_t)bit) != 0u) {
                bool bound_now = (bindings != NULL) && ((bindings->valid_mask & bit) != 0u);
                bool cached_ok = ((core->cached_base_valid_mask & bit) != 0u);
                if (!bound_now && !cached_ok) {
                    litenpu_dev_unlock(dev);
                    return LITENPU_ERR_INVALID_ARG;
                }
            }
        }
    }

    /* Validate physical address range of bound base addresses on selected `core_id`. */
    if (bindings != NULL) {
        uint32_t s;
        for (s = 0u; s < LITENPU_NUM_BINDABLE_SPACES; ++s) {
            if ((bindings->valid_mask & (uint8_t)(1u << s)) != 0u) {
                if (!sched_addr_fits_core(core, bindings->base_addrs[s], 0ULL)) {
                    litenpu_dev_unlock(dev);
                    return LITENPU_ERR_BOUNDS;
                }
            }
        }
    }

    max_ring_usable  = (core->ring_size > 1u) ? (core->ring_size - 1u) : 0u;
    set_base_cnt     = sched_count_set_base_needed(core, bindings, eff_opts.flags);
    nop_cnt          = sched_needs_trailing_nop_fence(descs, num_descs) ? 1u : 0u;
    needed_slots     = set_base_cnt + num_descs + nop_cnt;
    (void)worst_case_slots;

    if (max_ring_usable == 0u) {
        litenpu_dev_unlock(dev);
        return LITENPU_ERR_BOUNDS;
    }

    slot = sched_alloc_job_slot_locked(dev, &slot_idx);
    if (slot == NULL) {
        /* Refresh all cores once in case retired jobs can release slots, then retry. */
        uint32_t c;
        for (c = 0u; c < dev->num_cores; ++c) {
            (void)sched_refresh_core_locked(dev, c);
        }
        slot = sched_alloc_job_slot_locked(dev, &slot_idx);
        if (slot == NULL) {
            litenpu_dev_unlock(dev);
            return LITENPU_ERR_JOB_TABLE_FULL;
        }
    }

    job_id = dev->next_job_id;
    dev->next_job_id += 1ULL;

    litenpu_drv_memzero(slot, sizeof(*slot));
    slot->job_id         = job_id;
    slot->submit_time_us = dev->ops->now_us(dev->bctx);
    slot->core_id        = core_id;
    slot->reset_epoch    = core->reset_epoch;
    slot->status_rc      = LITENPU_POLL_PENDING;
    slot->priority       = (uint8_t)eff_opts.priority;
    slot->in_use         = 1u;
    litenpu_job_slot_set_next(slot, -1);

    if (core->active_jobs == 0u) {
        core->wd_last_rptr        = core->hw_rptr;
        core->wd_last_perf_cyc    = dev->ops->reg_read32(dev->bctx, core_id, LITENPU_REG_PERF_CYCLES);
        core->wd_last_progress_us = slot->submit_time_us;
    }
    core->active_jobs += 1u;
    if (core->active_jobs > core->stats.peak_active_jobs) {
        core->stats.peak_active_jobs = core->active_jobs;
    }

    free_slots = sched_core_ring_free_slots(core);

    if (!core->stream_active &&
        !sched_core_has_deferred_locked(dev, core_id) &&
        free_slots >= needed_slots) {
        rc = sched_emit_job_to_ring_locked(
            dev,
            core_id,
            descs,
            num_descs,
            graph,
            bindings,
            eff_opts.flags,
            slot
        );
        if (rc != LITENPU_OK) {
            if (core->active_jobs > 0u) {
                core->active_jobs -= 1u;
            }
            sched_free_slot_to_head_locked(dev, slot, slot_idx);
            litenpu_dev_unlock(dev);
            return rc;
        }
    } else if (!core->stream_active &&
               !sched_core_has_deferred_locked(dev, core_id) &&
               needed_slots > max_ring_usable &&
               free_slots > 0u) {
        rc = sched_start_streaming_locked(
            dev,
            core_id,
            descs,
            num_descs,
            graph,
            bindings,
            eff_opts.flags,
            NULL,
            -1,
            slot,
            slot_idx
        );
        if (rc != LITENPU_OK) {
            if (core->active_jobs > 0u) {
                core->active_jobs -= 1u;
            }
            sched_free_slot_to_head_locked(dev, slot, slot_idx);
            litenpu_dev_unlock(dev);
            return rc;
        }
    } else {
        rc = sched_enqueue_deferred_locked(
            dev,
            core_id,
            descs,
            num_descs,
            graph,
            bindings,
            &eff_opts,
            slot,
            slot_idx
        );
        if (rc != LITENPU_OK) {
            if (core->active_jobs > 0u) {
                core->active_jobs -= 1u;
            }
            sched_free_slot_to_head_locked(dev, slot, slot_idx);
            litenpu_dev_unlock(dev);
            return rc;
        }

        /* Attempt immediate priority drain (e.g. small HIGH job overtaking blocked LOW job). */
        sched_drain_deferred_for_core_locked(dev, core_id);
        if (slot->reserved[0] == LITENPU_JOB_SLOT_QUEUED) {
            uint32_t queued_on_core = 0u;
            uint32_t qi;
            for (qi = 0u; qi < dev->deferred_queue_cap; ++qi) {
                if (dev->deferred_queue[qi].in_use == 1u &&
                    dev->deferred_queue[qi].core_id == core_id) {
                    queued_on_core += 1u;
                }
            }
            slot->target_seq = core->next_fence_seq + queued_on_core;
        } else if (slot->status_rc < 0) {
            int fail_rc = (int)slot->status_rc;
            litenpu_dev_unlock(dev);
            return fail_rc;
        }
    }

    core->stats.submitted_jobs += 1ULL;
    dev->total_submitted_jobs  += 1ULL;

    fence_out->core_id     = core_id;
    fence_out->target_seq  = slot->target_seq;
    fence_out->job_id      = job_id;
    fence_out->reset_epoch = slot->reset_epoch;
    fence_out->reserved    = slot_idx + 1u;

    litenpu_dev_unlock(dev);
    return LITENPU_OK;
}

/* Public Job Submission, Poll & Wait APIs ------------------------------------------------------ */

int litenpu_sched_ensure_kernel_graph(
    litenpu_device_t          *dev,
    const litenpu_cmd_graph_t *graph,
    uint32_t                  *handle_out)
{
    const litenpu_kernel_backend_ops_t *kops;
    uint32_t h = 0u;
    int rc;

    if (dev == NULL || graph == NULL || handle_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *handle_out = 0u;
    kops = litenpu_get_kernel_backend_ops(dev->ops);
    if (kops == NULL || kops->graph_create == NULL) {
        return LITENPU_ERR_BACKEND;
    }

    litenpu_dev_lock(dev);
    if (graph->kernel_graph_handle != 0u) {
        *handle_out = graph->kernel_graph_handle;
        litenpu_dev_unlock(dev);
        return LITENPU_OK;
    }
    litenpu_dev_unlock(dev);

    rc = kops->graph_create(dev->bctx, graph, &h);
    if (rc != LITENPU_OK) {
        return rc;
    }

    litenpu_dev_lock(dev);
    if (graph->kernel_graph_handle != 0u) {
        uint32_t existing = graph->kernel_graph_handle;
        litenpu_dev_unlock(dev);
        if (kops->graph_destroy != NULL && h != existing) {
            kops->graph_destroy(dev->bctx, h);
        }
        *handle_out = existing;
        return LITENPU_OK;
    }
    ((litenpu_cmd_graph_t *)graph)->kernel_graph_handle = h;
    litenpu_dev_unlock(dev);

    *handle_out = h;
    return LITENPU_OK;
}

static void sched_kernel_retire_fence(
    litenpu_device_t      *dev,
    const litenpu_fence_t *fence,
    int32_t                new_rc)
{
    uint32_t i;

    if (dev == NULL || fence == NULL || fence->job_id == 0ULL) {
        return;
    }

    litenpu_dev_lock(dev);
    if (dev->job_slots != NULL) {
        for (i = 0u; i < dev->job_slot_cap; ++i) {
            litenpu_sched_job_slot_t *slot = &dev->job_slots[i];
            if (slot->in_use != 0u &&
                slot->status_rc == LITENPU_POLL_PENDING &&
                slot->job_id == fence->job_id) {
                uint32_t cid = (slot->core_id < dev->num_cores) ? slot->core_id : 0u;
                sched_retire_slot_locked(dev, &dev->cores[cid], slot, i, new_rc);
                break;
            }
        }
    }
    litenpu_dev_unlock(dev);
}

static void sched_kernel_track_fence(
    litenpu_device_t                   *dev,
    const litenpu_kernel_backend_ops_t *kops,
    litenpu_fence_t                     fence)
{
    uint32_t slot_idx = 0u;
    litenpu_sched_job_slot_t *slot;
    uint32_t cid;

    if (dev == NULL || fence.job_id == 0ULL) {
        return;
    }

    litenpu_dev_lock(dev);
    slot = sched_alloc_job_slot_locked(dev, &slot_idx);
    if (slot == NULL && kops != NULL && kops->poll_fence_ext != NULL && dev->job_slots != NULL) {
        litenpu_fence_t pending[32];
        uint32_t npend = 0u;
        uint32_t i;
        for (i = 0u; i < dev->job_slot_cap && npend < 32u; ++i) {
            const litenpu_sched_job_slot_t *s = &dev->job_slots[i];
            if (s->in_use != 0u && s->status_rc == LITENPU_POLL_PENDING) {
                litenpu_drv_memzero(&pending[npend], sizeof(pending[npend]));
                pending[npend].core_id     = s->core_id;
                pending[npend].target_seq  = s->target_seq;
                pending[npend].job_id      = s->job_id;
                pending[npend].reset_epoch = s->reset_epoch;
                npend += 1u;
            }
        }
        litenpu_dev_unlock(dev);
        for (i = 0u; i < npend; ++i) {
            int prc = kops->poll_fence_ext(dev->bctx, &pending[i]);
            if (prc == LITENPU_POLL_DONE || prc < 0) {
                sched_kernel_retire_fence(dev, &pending[i], (int32_t)prc);
            }
        }
        litenpu_dev_lock(dev);
        slot = sched_alloc_job_slot_locked(dev, &slot_idx);
    }
    if (slot != NULL) {
        cid = (fence.core_id < dev->num_cores) ? fence.core_id : 0u;
        litenpu_drv_memzero(slot, sizeof(*slot));
        slot->job_id      = fence.job_id;
        slot->core_id     = cid;
        slot->target_seq  = fence.target_seq;
        slot->reset_epoch = fence.reset_epoch;
        slot->status_rc   = LITENPU_POLL_PENDING;
        slot->in_use      = 1u;
        dev->cores[cid].active_jobs += 1u;
    }
    litenpu_dev_unlock(dev);
}

int litenpu_submit_graph(
    litenpu_device_t              *dev,
    const litenpu_cmd_graph_t     *graph,
    const litenpu_binding_table_t *bindings,
    const litenpu_submit_opts_t   *opts,
    litenpu_fence_t               *fence_out)
{
    const litenpu_kernel_backend_ops_t *kops;
    uint32_t r;

    if (dev == NULL || graph == NULL || fence_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (!graph->finalized) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (graph->num_descs > 0u && graph->descs == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (graph->num_relocs > 0u && graph->relocs == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    for (r = 0u; r < graph->num_relocs; ++r) {
        if (graph->relocs[r].desc_index >= graph->num_descs ||
            graph->relocs[r].space_id >= LITENPU_NUM_BINDABLE_SPACES) {
            return LITENPU_ERR_INVALID_ARG;
        }
    }

    kops = litenpu_get_kernel_backend_ops(dev->ops);
    if (kops != NULL) {
        uint32_t kh = 0u;
        int rc;
        if (kops->submit_graph_ext == NULL) {
            return LITENPU_ERR_BACKEND;
        }
        rc = litenpu_sched_ensure_kernel_graph(dev, graph, &kh);
        if (rc != LITENPU_OK) {
            return rc;
        }
        rc = kops->submit_graph_ext(dev->bctx, kh, bindings, opts, fence_out);
        if (rc == LITENPU_OK) {
            sched_kernel_track_fence(dev, kops, *fence_out);
        }
        return rc;
    }

    return sched_submit_common(
        dev,
        graph->descs,
        graph->num_descs,
        graph,
        bindings,
        opts,
        fence_out
    );
}

int litenpu_submit_descs(
    litenpu_device_t              *dev,
    const litenpu_hw_tile_desc_t  *descs,
    uint32_t                       num_descs,
    const litenpu_binding_table_t *bindings,
    const litenpu_submit_opts_t   *opts,
    litenpu_fence_t               *fence_out)
{
    const litenpu_kernel_backend_ops_t *kops =
        (dev != NULL) ? litenpu_get_kernel_backend_ops(dev->ops) : NULL;

    if (kops != NULL) {
        litenpu_cmd_graph_t tmp;
        uint32_t kh = 0u;
        int rc;

        if (descs == NULL || fence_out == NULL || num_descs == 0u) {
            return (descs == NULL || fence_out == NULL) ? LITENPU_ERR_NULL_PTR : LITENPU_ERR_INVALID_ARG;
        }
        if (kops->graph_create == NULL || kops->submit_graph_ext == NULL) {
            return LITENPU_ERR_BACKEND;
        }
        litenpu_drv_memzero(&tmp, sizeof(tmp));
        tmp.descs     = (litenpu_hw_tile_desc_t *)descs;
        tmp.num_descs = num_descs;
        tmp.max_descs = num_descs;
        tmp.finalized = true;

        rc = kops->graph_create(dev->bctx, &tmp, &kh);
        if (rc != LITENPU_OK) {
            return rc;
        }
        rc = kops->submit_graph_ext(dev->bctx, kh, bindings, opts, fence_out);
        if (kops->graph_destroy != NULL) {
            kops->graph_destroy(dev->bctx, kh);
        }
        if (rc == LITENPU_OK) {
            sched_kernel_track_fence(dev, kops, *fence_out);
        }
        return rc;
    }

    return sched_submit_common(
        dev,
        descs,
        num_descs,
        NULL,
        bindings,
        opts,
        fence_out
    );
}

static int sched_poll_locked(litenpu_device_t *dev, litenpu_fence_t fence)
{
    litenpu_core_state_t *core;
    litenpu_sched_job_slot_t *slot;
    int refresh_rc;

    if (fence.core_id >= dev->num_cores || fence.job_id == 0ULL) {
        return LITENPU_ERR_INVALID_ARG;
    }

    core = &dev->cores[fence.core_id];
    core->stats.poll_checks += 1ULL;

    refresh_rc = sched_refresh_core_locked(dev, fence.core_id);

    slot = sched_find_job_slot_locked(dev, fence.job_id, fence.reserved);
    if (slot != NULL) {
        if (slot->status_rc < 0) {
            return (int)slot->status_rc;
        }
        if (slot->status_rc == LITENPU_POLL_DONE) {
            return LITENPU_POLL_DONE;
        }
        if (slot->reset_epoch != core->reset_epoch) {
            uint32_t sidx = (uint32_t)(slot - dev->job_slots);
            sched_retire_slot_locked(dev, core, slot, sidx, LITENPU_ERR_CORE_RESET);
            return LITENPU_ERR_CORE_RESET;
        }
        if (slot->reserved[0] == LITENPU_JOB_SLOT_QUEUED ||
            slot->reserved[0] == LITENPU_JOB_SLOT_STREAMING) {
            return LITENPU_POLL_PENDING;
        }
        if (sched_seq_reached(core->hw_completed_seq, slot->target_seq)) {
            uint32_t sidx = (uint32_t)(slot - dev->job_slots);
            sched_retire_slot_locked(dev, core, slot, sidx, LITENPU_POLL_DONE);
            return LITENPU_POLL_DONE;
        }
        return LITENPU_POLL_PENDING;
    }

    /* Slot was already retired & recycled (`PENDING` slots are never recycled). */
    if (fence.job_id >= dev->next_job_id) {
        return LITENPU_ERR_JOB_NOT_FOUND;
    }
    if (fence.reset_epoch != core->reset_epoch) {
        return (refresh_rc < 0) ? refresh_rc : LITENPU_ERR_CORE_RESET;
    }
    /* Deferred jobs may hold a speculative `fence.target_seq`; do not re-enter `PENDING` after slot retire. */
    (void)refresh_rc;
    return LITENPU_POLL_DONE;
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
    uint32_t start_rptr;
    uint32_t start_perf;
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
    start_rptr = dev->ops->reg_read32(dev->bctx, fence.core_id, LITENPU_REG_CMDQ_RPTR);
    start_perf = dev->ops->reg_read32(dev->bctx, fence.core_id, LITENPU_REG_PERF_CYCLES);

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
                uint64_t no_prog_us = (check_us >= core->wd_last_progress_us)
                    ? (check_us - core->wd_last_progress_us)
                    : 0ULL;
                bool made_progress = (dead_clock_spins < LITENPU_DEAD_CLOCK_GUARD_SPINS) &&
                                     ((cur_rptr != start_rptr) ||
                                      (cur_perf != start_perf) ||
                                      (no_prog_us < stall_thresh_us));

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
    uint32_t start_rptr[LITENPU_MAX_CORES];
    uint32_t start_perf[LITENPU_MAX_CORES];
    uint32_t init_c;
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

    for (init_c = c_begin; init_c < c_end; ++init_c) {
        start_rptr[init_c] = dev->ops->reg_read32(dev->bctx, init_c, LITENPU_REG_CMDQ_RPTR);
        start_perf[init_c] = dev->ops->reg_read32(dev->bctx, init_c, LITENPU_REG_PERF_CYCLES);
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
                        uint64_t no_prog_us = (check_us >= core->wd_last_progress_us)
                            ? (check_us - core->wd_last_progress_us)
                            : 0ULL;
                        bool made_progress = (dead_clock_spins < LITENPU_DEAD_CLOCK_GUARD_SPINS) &&
                                             ((cur_rptr != start_rptr[c]) ||
                                              (cur_perf != start_perf[c]) ||
                                              (no_prog_us < stall_thresh_us));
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
        const litenpu_core_state_t *core = &dev->cores[c];
        stats_out->active_jobs          += core->active_jobs;
        if (core->stats.peak_in_flight_descs > stats_out->peak_qdepth) {
            stats_out->peak_qdepth = core->stats.peak_in_flight_descs;
        }
        if (dev->ops != NULL && dev->ops->reg_read32 != NULL) {
            stats_out->total_hw_cycles    += (uint64_t)dev->ops->reg_read32(
                dev->bctx, c, LITENPU_REG_PERF_CYCLES
            );
            stats_out->total_stall_cycles += (uint64_t)dev->ops->reg_read32(
                dev->bctx, c, LITENPU_REG_PERF_STALL_CYCLES
            );
        }
        stats_out->per_core_completed[c] = core->stats.completed_jobs;
    }

    litenpu_dev_unlock(dev);
    return LITENPU_OK;
}
