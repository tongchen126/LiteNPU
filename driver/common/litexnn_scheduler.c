/*
 * This file is part of LiteXNN.
 *
 * Copyright (c) 2026 LiteXNN Contributors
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

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "litexnn_scheduler.h"
#include "litexnn_internal.h"

/* Internal Constants & Wrap-Safe Arithmetic Helpers -------------------------------------------- */

#define LITEXNN_DEFERRED_FLAG_KEEP_BASES (1u << 0)
#define LITEXNN_RESET_DRAIN_POLLS        64u
#define LITEXNN_DEAD_CLOCK_GUARD_SPINS   1000000u

static inline bool sched_seq_reached(uint32_t actual_seq, uint32_t target_seq)
{
    return ((int32_t)(actual_seq - target_seq)) >= 0;
}

static inline uint8_t sched_desc_opcode(const litexnn_hw_tile_desc_t *d)
{
    return (uint8_t)((d->addr_space_cfg >> LITEXNN_W15_DESC_OPCODE_SHIFT) &
                     LITEXNN_W15_DESC_OPCODE_MASK);
}

static inline uint8_t sched_desc_op_space(const litexnn_hw_tile_desc_t *d)
{
    return (uint8_t)((d->addr_space_cfg >> LITEXNN_W15_OP_SPACE_ID_SHIFT) &
                     LITEXNN_W15_SPACE_MASK);
}

static inline uint32_t sched_core_ring_free_slots(const litexnn_core_state_t *core)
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
    const litexnn_core_state_t *core,
    litexnn_dev_addr_t          addr,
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

static void sched_program_core_hw_locked(litexnn_device_t *dev, uint32_t core_id)
{
    litexnn_core_state_t *core = &dev->cores[core_id];
    void *bctx = dev->bctx;
    void (*wr)(void *, uint32_t, uint32_t, uint32_t) = dev->ops->reg_write32;
    uint32_t (*rd)(void *, uint32_t, uint32_t)       = dev->ops->reg_read32;
    uint32_t s;
    uint32_t spin;

    /* Mask interrupts during reset & ring reconfiguration. */
    wr(bctx, core_id, LITEXNN_REG_IRQ_ENABLE, 0u);

    /* Pulse CommandRing abort and TileEngine soft_reset to drain DMA and clear pointers/errors. */
    wr(bctx, core_id, LITEXNN_REG_CMDQ_CTRL, LITEXNN_CMDQ_CTRL_ABORT);
    wr(bctx, core_id, LITEXNN_REG_CTRL, LITEXNN_CTRL_SOFT_RESET);

    for (spin = 0u; spin < LITEXNN_RESET_DRAIN_POLLS; ++spin) {
        uint32_t cstat = rd(bctx, core_id, LITEXNN_REG_CMDQ_STATUS);
        uint32_t estat = rd(bctx, core_id, LITEXNN_REG_STATUS);
        if (((cstat & LITEXNN_CMDQ_STATUS_BUSY) == 0u) &&
            ((estat & LITEXNN_STATUS_BUSY) == 0u)) {
            break;
        }
    }

    /* Synchronize `wptr` CSR storage to 0 and acknowledge any latched W1C IRQ status bits. */
    wr(bctx, core_id, LITEXNN_REG_CMDQ_WPTR, 0u);
    wr(bctx, core_id, LITEXNN_REG_IRQ_STATUS, LITEXNN_IRQ_ALL_MASK);

    /* Reset hardware 64-bit `BASE_REG[0..6]` and invalidate software base address cache. */
    for (s = 0u; s < LITEXNN_NUM_BINDABLE_SPACES; ++s) {
        wr(bctx, core_id, LITEXNN_REG_BASE_LO(s), 0u);
        wr(bctx, core_id, LITEXNN_REG_BASE_HI(s), 0u);
        core->cached_base_addrs[s] = 0ULL;
    }
    core->cached_base_valid_mask = 0u;

    if (dev->override_dma_timeout) {
        wr(bctx, core_id, LITEXNN_REG_DMA_TIMEOUT_CYCLES, dev->dma_timeout_cycles);
    }

    /* Program 64-bit ring base address, power-of-two order, and optional IRQ mask. */
    wr(bctx, core_id, LITEXNN_REG_CMDQ_RING_BASE_LO,
       (uint32_t)(core->ring_dev_addr & 0xFFFFFFFFULL));
    wr(bctx, core_id, LITEXNN_REG_CMDQ_RING_BASE_HI,
       (uint32_t)((core->ring_dev_addr >> 32) & 0xFFFFFFFFULL));
    wr(bctx, core_id, LITEXNN_REG_CMDQ_RING_ORDER, (uint32_t)core->ring_order);
    wr(bctx, core_id, LITEXNN_REG_CMDQ_WPTR, 0u);

    if (dev->enable_irqs) {
        wr(bctx, core_id, LITEXNN_REG_IRQ_ENABLE, LITEXNN_IRQ_ALL_MASK);
    }

    core->sw_wptr               = 0u;
    core->hw_rptr               = rd(bctx, core_id, LITEXNN_REG_CMDQ_RPTR);
    core->hw_completed_seq      = rd(bctx, core_id, LITEXNN_REG_CMDQ_COMPLETED_SEQ);
    core->next_fence_seq        = core->hw_completed_seq;
    core->stats.in_flight_descs = 0u;
}

/* Job Tracking Slot Lookup & Allocation Helpers ------------------------------------------------ */

static litexnn_sched_job_slot_t *sched_find_job_slot_locked(
    litexnn_device_t *dev,
    uint64_t          job_id,
    uint32_t          hint_one_based)
{
    uint32_t i;

    if (dev->job_slots == NULL || dev->job_slot_cap == 0u || job_id == 0ULL) {
        return NULL;
    }
    if (hint_one_based > 0u && hint_one_based <= dev->job_slot_cap) {
        litexnn_sched_job_slot_t *cand = &dev->job_slots[hint_one_based - 1u];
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

static litexnn_sched_job_slot_t *sched_alloc_job_slot_locked(
    litexnn_device_t *dev,
    uint32_t         *slot_idx_out)
{
    uint32_t i;
    uint32_t cap = dev->job_slot_cap;

    if (dev->job_slots == NULL || cap == 0u) {
        return NULL;
    }

    /* Pass 1: prefer unused slots (`in_use == 0`). */
    for (i = 0u; i < cap; ++i) {
        uint32_t idx = (dev->job_alloc_cursor + i) % cap;
        if (dev->job_slots[idx].in_use == 0u) {
            dev->job_alloc_cursor = (idx + 1u) % cap;
            *slot_idx_out = idx;
            return &dev->job_slots[idx];
        }
    }

    /* Pass 2: recycle oldest already-retired (`DONE` or `< 0`) slot; NEVER evict `PENDING`. */
    for (i = 0u; i < cap; ++i) {
        uint32_t idx = (dev->job_alloc_cursor + i) % cap;
        if (dev->job_slots[idx].status_rc != LITEXNN_POLL_PENDING) {
            dev->job_alloc_cursor = (idx + 1u) % cap;
            *slot_idx_out = idx;
            return &dev->job_slots[idx];
        }
    }

    return NULL;
}

/* Deferred Software Priority Queue & Ring Descriptor Emission Helpers -------------------------- */

static void sched_deferred_remove_at_locked(litexnn_device_t *dev, uint32_t q_idx)
{
    litexnn_deferred_job_t *entry = &dev->deferred_queue[q_idx];
    uint32_t off;
    uint32_t cnt;
    uint32_t i;

    if (entry->in_use == 0u) {
        return;
    }

    off = entry->desc_offset;
    cnt = entry->desc_count;

    if (cnt > 0u && dev->deferred_descs != NULL && (off + cnt) <= dev->deferred_desc_used) {
        uint32_t tail = dev->deferred_desc_used - (off + cnt);
        for (i = 0u; i < tail; ++i) {
            litexnn_drv_memcpy(
                &dev->deferred_descs[off + i],
                &dev->deferred_descs[off + cnt + i],
                sizeof(litexnn_hw_tile_desc_t)
            );
        }
        dev->deferred_desc_used -= cnt;
        dev->deferred_desc_head  = 0u;

        for (i = 0u; i < LITEXNN_DEFERRED_QUEUE_CAP; ++i) {
            if (i != q_idx && dev->deferred_queue[i].in_use != 0u &&
                dev->deferred_queue[i].desc_offset > off) {
                dev->deferred_queue[i].desc_offset -= cnt;
            }
        }
    }

    litexnn_drv_memzero(entry, sizeof(*entry));
    if (dev->deferred_job_count > 0u) {
        dev->deferred_job_count -= 1u;
    }
}

static bool sched_core_has_deferred_locked(const litexnn_device_t *dev, uint32_t core_id)
{
    uint32_t i;

    if (dev->deferred_job_count == 0u) {
        return false;
    }
    for (i = 0u; i < LITEXNN_DEFERRED_QUEUE_CAP; ++i) {
        if (dev->deferred_queue[i].in_use != 0u &&
            dev->deferred_queue[i].core_id == core_id) {
            return true;
        }
    }
    return false;
}

static uint32_t sched_count_set_base_needed(
    const litexnn_core_state_t    *core,
    const litexnn_binding_table_t *bindings)
{
    uint32_t count = 0u;
    uint32_t s;

    if (bindings != NULL) {
        for (s = 0u; s < LITEXNN_NUM_BINDABLE_SPACES; ++s) {
            uint8_t bit = (uint8_t)(1u << s);
            if ((bindings->valid_mask & bit) != 0u) {
                if ((core->cached_base_valid_mask & bit) == 0u ||
                    core->cached_base_addrs[s] != bindings->base_addrs[s]) {
                    count += 1u;
                }
            }
        }
    }

    /* If `SPACE_RAW (0)` was previously shifted away from 0 and is not bound now, restore to 0. */
    if ((bindings == NULL || (bindings->valid_mask & 0x01u) == 0u) &&
        (core->cached_base_valid_mask & 0x01u) != 0u &&
        core->cached_base_addrs[0] != 0ULL) {
        count += 1u;
    }

    return count;
}

static bool sched_needs_trailing_nop_fence(
    const litexnn_hw_tile_desc_t *descs,
    uint32_t                      num_descs)
{
    if (num_descs == 0u) {
        return true;
    }
    return (sched_desc_opcode(&descs[num_descs - 1u]) == (uint8_t)LITEXNN_DESC_OP_SET_BASE);
}

static void sched_track_inline_set_base(
    litexnn_core_state_t         *core,
    const litexnn_hw_tile_desc_t *d)
{
    if (sched_desc_opcode(d) == (uint8_t)LITEXNN_DESC_OP_SET_BASE) {
        uint8_t sp = sched_desc_op_space(d);
        if (sp < LITEXNN_NUM_BINDABLE_SPACES) {
            uint64_t addr64 = (((uint64_t)d->weight_base) << 32) | (uint64_t)d->in_base;
            core->cached_base_addrs[sp]   = addr64;
            core->cached_base_valid_mask  = (uint8_t)(core->cached_base_valid_mask | (uint8_t)(1u << sp));
        }
    }
}

static int sched_sync_ring_range_locked(
    litexnn_device_t     *dev,
    litexnn_core_state_t *core,
    uint32_t              start_wptr,
    uint32_t              emit_count)
{
    uint32_t start_slot = start_wptr & core->ring_mask;
    uint32_t first_cnt;
    int rc;

    if (emit_count == 0u) {
        return LITEXNN_OK;
    }

    if ((start_slot + emit_count) <= core->ring_size) {
        return dev->ops->mem_sync64(
            dev->bctx,
            core->ring_dev_addr + ((uint64_t)start_slot * (uint64_t)LITEXNN_HW_DESC_BYTES),
            &core->ring_host[start_slot],
            (uint64_t)emit_count * (uint64_t)LITEXNN_HW_DESC_BYTES,
            LITEXNN_SYNC_TO_DEV
        );
    }

    first_cnt = core->ring_size - start_slot;
    rc = dev->ops->mem_sync64(
        dev->bctx,
        core->ring_dev_addr + ((uint64_t)start_slot * (uint64_t)LITEXNN_HW_DESC_BYTES),
        &core->ring_host[start_slot],
        (uint64_t)first_cnt * (uint64_t)LITEXNN_HW_DESC_BYTES,
        LITEXNN_SYNC_TO_DEV
    );
    if (rc != LITEXNN_OK) {
        return rc;
    }

    return dev->ops->mem_sync64(
        dev->bctx,
        core->ring_dev_addr,
        &core->ring_host[0],
        (uint64_t)(emit_count - first_cnt) * (uint64_t)LITEXNN_HW_DESC_BYTES,
        LITEXNN_SYNC_TO_DEV
    );
}

/*
 * Apply `>4GB` `graph->relocs` to a single descriptor copy without mutating `graph->descs`.
 * Note: `relocs` may be unsorted or sorted; scanning `num_relocs` (typically 0 or tiny) is O(1)
 * in practice and handles arbitrary reloc ordering safely.
 */
static int sched_prepare_payload_desc(
    const litexnn_core_state_t    *core,
    const litexnn_hw_tile_desc_t  *src_descs,
    uint32_t                       desc_idx,
    const litexnn_cmd_graph_t     *graph,
    const litexnn_binding_table_t *bindings,
    litexnn_hw_tile_desc_t        *out_desc)
{
    litexnn_drv_memcpy(out_desc, &src_descs[desc_idx], sizeof(*out_desc));

    if (graph != NULL && graph->num_relocs > 0u && graph->relocs != NULL) {
        uint32_t r;
        for (r = 0u; r < graph->num_relocs; ++r) {
            const litexnn_graph_reloc_t *rel = &graph->relocs[r];
            if (rel->desc_index == desc_idx) {
                uint8_t sp = rel->space_id;
                uint8_t bit;
                uint64_t base_root;
                uint64_t relocated_base;

                if (sp >= LITEXNN_NUM_BINDABLE_SPACES) {
                    return LITEXNN_ERR_INVALID_ARG;
                }
                bit = (uint8_t)(1u << sp);
                if (bindings != NULL && (bindings->valid_mask & bit) != 0u) {
                    base_root = bindings->base_addrs[sp];
                } else if ((core->cached_base_valid_mask & bit) != 0u) {
                    base_root = core->cached_base_addrs[sp];
                } else if (sp == (uint8_t)LITEXNN_SPACE_RAW) {
                    base_root = 0ULL;
                } else {
                    return LITEXNN_ERR_INVALID_ARG;
                }

                if (base_root > (~(uint64_t)0ULL - rel->base_delta)) {
                    return LITEXNN_ERR_BOUNDS;
                }
                relocated_base = base_root + rel->base_delta;
                if (!sched_addr_fits_core(core, relocated_base, 0ULL)) {
                    return LITEXNN_ERR_BOUNDS;
                }

                litexnn_hw_desc_make_set_base(
                    out_desc,
                    sp,
                    relocated_base,
                    rel->irq_fence != 0u
                );
            }
        }
    }

    return LITEXNN_OK;
}

/*
 * Emit `OP_SET_BASE` bindings + payload descriptors + trailing `IRQ_FENCE` barrier directly
 * into `core->ring_host`, sync memory, update `job_slot`, and ring the `REG_CMDQ_WPTR` doorbell.
 * Guarantees `REG_CMDQ_COMPLETED_SEQ` advances by EXACTLY 1 per job.
 */
static int sched_emit_job_to_ring_locked(
    litexnn_device_t              *dev,
    uint32_t                       core_id,
    const litexnn_hw_tile_desc_t  *src_descs,
    uint32_t                       num_descs,
    const litexnn_cmd_graph_t     *graph,
    const litexnn_binding_table_t *bindings,
    uint32_t                       submit_flags,
    litexnn_sched_job_slot_t      *slot)
{
    litexnn_core_state_t *core = &dev->cores[core_id];
    uint32_t start_wptr = core->sw_wptr;
    uint32_t cur_wptr   = start_wptr;
    bool need_nop_fence = sched_needs_trailing_nop_fence(src_descs, num_descs);
    uint32_t emit_count;
    uint32_t s;
    uint32_t i;
    int rc;

    /* 1. Emit `OP_SET_BASE` descriptors for changed `bindings` (with `IRQ_FENCE = 0`). */
    if ((bindings == NULL || (bindings->valid_mask & 0x01u) == 0u) &&
        (core->cached_base_valid_mask & 0x01u) != 0u &&
        core->cached_base_addrs[0] != 0ULL) {
        litexnn_hw_tile_desc_t *dst = &core->ring_host[cur_wptr & core->ring_mask];
        litexnn_hw_desc_make_set_base(dst, (uint8_t)LITEXNN_SPACE_RAW, 0ULL, false);
        core->cached_base_addrs[0]  = 0ULL;
        core->cached_base_valid_mask = (uint8_t)(core->cached_base_valid_mask | 0x01u);
        cur_wptr += 1u;
    }

    if (bindings != NULL) {
        for (s = 0u; s < LITEXNN_NUM_BINDABLE_SPACES; ++s) {
            uint8_t bit = (uint8_t)(1u << s);
            if ((bindings->valid_mask & bit) != 0u) {
                if ((core->cached_base_valid_mask & bit) == 0u ||
                    core->cached_base_addrs[s] != bindings->base_addrs[s]) {
                    litexnn_hw_tile_desc_t *dst = &core->ring_host[cur_wptr & core->ring_mask];
                    litexnn_hw_desc_make_set_base(dst, (uint8_t)s, bindings->base_addrs[s], false);
                    core->cached_base_addrs[s]   = bindings->base_addrs[s];
                    core->cached_base_valid_mask  = (uint8_t)(core->cached_base_valid_mask | bit);
                    cur_wptr += 1u;
                }
            }
        }
    }

    /* 2. Emit payload descriptors (patching relocs on copy & enforcing single trailing fence). */
    for (i = 0u; i < num_descs; ++i) {
        litexnn_hw_tile_desc_t *dst = &core->ring_host[cur_wptr & core->ring_mask];
        bool is_final_fence_carrier = (!need_nop_fence && (i == (num_descs - 1u)));

        rc = sched_prepare_payload_desc(core, src_descs, i, graph, bindings, dst);
        if (rc != LITEXNN_OK) {
            /* Roll back base cache validity conservatively on mid-copy relocation failure. */
            core->cached_base_valid_mask = 0u;
            return rc;
        }

        /* Re-evaluate if a relocation turned the final descriptor into `OP_SET_BASE`. */
        if (i == (num_descs - 1u) &&
            sched_desc_opcode(dst) == (uint8_t)LITEXNN_DESC_OP_SET_BASE) {
            need_nop_fence         = true;
            is_final_fence_carrier = false;
        }

        if (is_final_fence_carrier) {
            dst->addr_space_cfg |= LITEXNN_W15_IRQ_FENCE;
        } else {
            dst->addr_space_cfg &= ~LITEXNN_W15_IRQ_FENCE;
        }

        sched_track_inline_set_base(core, dst);
        cur_wptr += 1u;
    }

    /* 3. Append trailing `OP_NOP_FENCE` if `num_descs == 0` or final descriptor was `OP_SET_BASE`. */
    if (need_nop_fence) {
        litexnn_hw_tile_desc_t *dst = &core->ring_host[cur_wptr & core->ring_mask];
        litexnn_hw_desc_make_nop_fence(dst, true);
        cur_wptr += 1u;
    }

    emit_count = cur_wptr - start_wptr;

    /* 4. Sync modified ring slice(s) to device before writing the `REG_CMDQ_WPTR` doorbell. */
    rc = sched_sync_ring_range_locked(dev, core, start_wptr, emit_count);
    if (rc != LITEXNN_OK) {
        core->cached_base_valid_mask = 0u;
        return rc;
    }

    core->sw_wptr          = cur_wptr;
    core->next_fence_seq  += 1u;

    slot->start_wptr       = start_wptr;
    slot->end_wptr         = cur_wptr;
    slot->target_seq       = core->next_fence_seq;
    slot->reserved[0]      = LITEXNN_JOB_SLOT_DISPATCHED;

    core->stats.submitted_descs += (uint64_t)emit_count;
    core->stats.in_flight_descs  = core->sw_wptr - core->hw_rptr;

    /* 5. Ring hardware `REG_CMDQ_WPTR` doorbell (step-by-1 when `SINGLE_TILE` debug flag is set). */
    if ((submit_flags & LITEXNN_SUBMIT_FLAG_SINGLE_TILE) != 0u) {
        uint32_t step;
        for (step = 1u; step <= emit_count; ++step) {
            dev->ops->reg_write32(dev->bctx, core_id, LITEXNN_REG_CMDQ_WPTR, start_wptr + step);
        }
    } else {
        dev->ops->reg_write32(dev->bctx, core_id, LITEXNN_REG_CMDQ_WPTR, cur_wptr);
    }

    return LITEXNN_OK;
}

static void sched_drain_deferred_for_core_locked(litexnn_device_t *dev, uint32_t core_id)
{
    litexnn_core_state_t *core = &dev->cores[core_id];

    while (dev->deferred_job_count > 0u) {
        int32_t best_q = -1;
        uint8_t best_prio = 0u;
        uint64_t best_job_id = ~(uint64_t)0ULL;
        uint32_t i;
        litexnn_deferred_job_t *djob;
        const litexnn_binding_table_t *bt;
        const litexnn_hw_tile_desc_t *staged;
        uint32_t set_base_cnt;
        uint32_t nop_cnt;
        uint32_t needed_slots;
        uint32_t free_slots;
        uint32_t submit_flags;
        litexnn_sched_job_slot_t *slot;
        int rc;

        /* Pick highest-priority queued job for `core_id` (`HIGH > NORMAL > LOW`, FIFO by `job_id`). */
        for (i = 0u; i < LITEXNN_DEFERRED_QUEUE_CAP; ++i) {
            const litexnn_deferred_job_t *cand = &dev->deferred_queue[i];
            if (cand->in_use == 0u || cand->core_id != core_id) {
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
        staged = (djob->desc_count > 0u && dev->deferred_descs != NULL)
            ? &dev->deferred_descs[djob->desc_offset]
            : NULL;

        set_base_cnt = sched_count_set_base_needed(core, bt);
        nop_cnt      = sched_needs_trailing_nop_fence(staged, djob->desc_count) ? 1u : 0u;
        needed_slots = set_base_cnt + djob->desc_count + nop_cnt;
        free_slots   = sched_core_ring_free_slots(core);

        if (free_slots < needed_slots) {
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

        submit_flags = ((djob->bindings.reserved[0] & LITEXNN_DEFERRED_FLAG_KEEP_BASES) != 0u)
            ? LITEXNN_SUBMIT_FLAG_KEEP_BASES
            : 0u;
        if ((djob->bindings.reserved[1] & 1u) != 0u) {
            submit_flags |= LITEXNN_SUBMIT_FLAG_SINGLE_TILE;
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

        if (rc != LITEXNN_OK) {
            slot->status_rc         = (int32_t)rc;
            slot->reserved[0]       = LITEXNN_JOB_SLOT_DISPATCHED;
            core->stats.failed_jobs += 1ULL;
            dev->total_failed_jobs  += 1ULL;
        }

        sched_deferred_remove_at_locked(dev, (uint32_t)best_q);
    }
}

/* Per-Core Hardware Progress Refresh & Automatic Fault Recovery -------------------------------- */

static void sched_retire_completed_slots_locked(
    litexnn_device_t *dev,
    uint32_t          core_id,
    uint32_t          hw_seq)
{
    litexnn_core_state_t *core = &dev->cores[core_id];
    uint32_t i;

    for (i = 0u; i < dev->job_slot_cap; ++i) {
        litexnn_sched_job_slot_t *slot = &dev->job_slots[i];
        if (slot->in_use != 0u &&
            slot->core_id == core_id &&
            slot->status_rc == LITEXNN_POLL_PENDING &&
            slot->reserved[0] == LITEXNN_JOB_SLOT_DISPATCHED &&
            slot->reset_epoch == core->reset_epoch) {
            if (sched_seq_reached(hw_seq, slot->target_seq)) {
                slot->status_rc             = LITEXNN_POLL_DONE;
                core->stats.completed_jobs += 1ULL;
                dev->total_completed_jobs  += 1ULL;
            }
        }
    }
}

/*
 * Inspect hardware CSRs (`STATUS`, `IRQ_STATUS`, `CMDQ_STATUS`, `RPTR`, `COMPLETED_SEQ`),
 * acknowledge W1C IRQs, retire completed fences, drain deferred jobs, or trigger automatic
 * per-core watchdog `soft_reset` recovery if a hardware error bit is asserted.
 * Returns `LITEXNN_OK` if healthy, or `< 0` primary hardware error code if a fault occurred.
 */
static int sched_refresh_core_locked(litexnn_device_t *dev, uint32_t core_id)
{
    litexnn_core_state_t *core = &dev->cores[core_id];
    void *bctx = dev->bctx;
    uint32_t (*rd)(void *, uint32_t, uint32_t)       = dev->ops->reg_read32;
    void (*wr)(void *, uint32_t, uint32_t, uint32_t) = dev->ops->reg_write32;
    uint32_t status;
    uint32_t irq_status;
    uint32_t cmdq_status;
    uint32_t hw_rptr;
    uint32_t hw_seq;
    bool has_fault;

    status     = rd(bctx, core_id, LITEXNN_REG_STATUS);
    irq_status = rd(bctx, core_id, LITEXNN_REG_IRQ_STATUS);
    if ((irq_status & LITEXNN_IRQ_ALL_MASK) != 0u) {
        wr(bctx, core_id, LITEXNN_REG_IRQ_STATUS, irq_status & LITEXNN_IRQ_ALL_MASK);
    }

    cmdq_status = rd(bctx, core_id, LITEXNN_REG_CMDQ_STATUS);
    hw_rptr     = rd(bctx, core_id, LITEXNN_REG_CMDQ_RPTR);
    hw_seq      = rd(bctx, core_id, LITEXNN_REG_CMDQ_COMPLETED_SEQ);

    core->hw_rptr                = hw_rptr;
    core->hw_completed_seq       = hw_seq;
    core->stats.last_cmdq_status = cmdq_status;
    core->stats.in_flight_descs  = core->sw_wptr - hw_rptr;

    /* First retire any earlier jobs whose `IRQ_FENCE` completed prior to any subsequent fault. */
    sched_retire_completed_slots_locked(dev, core_id, hw_seq);

    has_fault = ((status & LITEXNN_STATUS_ERR_MASK) != 0u) ||
                ((irq_status & LITEXNN_IRQ_ERR_HALT) != 0u) ||
                ((cmdq_status & (LITEXNN_CMDQ_STATUS_ERR |
                                 LITEXNN_CMDQ_STATUS_DMA_ERR |
                                 LITEXNN_CMDQ_STATUS_CFG_ERR |
                                 LITEXNN_CMDQ_STATUS_DMA_TIMEOUT)) != 0u);

    if (has_fault) {
        bool is_timeout = ((status & LITEXNN_STATUS_DMA_TIMEOUT) != 0u) ||
                          ((cmdq_status & LITEXNN_CMDQ_STATUS_DMA_TIMEOUT) != 0u);
        bool is_cfg_err = ((status & LITEXNN_STATUS_CFG_ERR) != 0u) ||
                          ((cmdq_status & LITEXNN_CMDQ_STATUS_CFG_ERR) != 0u);
        bool is_dma_err = ((status & LITEXNN_STATUS_DMA_ERR) != 0u) ||
                          ((cmdq_status & LITEXNN_CMDQ_STATUS_DMA_ERR) != 0u);
        uint32_t err_idx = rd(bctx, core_id, LITEXNN_REG_CMDQ_ERR_IDX);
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
            primary_rc = LITEXNN_ERR_HAL_TIMEOUT;
        } else if (is_cfg_err) {
            primary_rc = LITEXNN_ERR_HAL_CFG;
        } else {
            primary_rc = LITEXNN_ERR_HAL_DMA;
        }

        core->stats.last_err_idx     = err_idx;
        core->stats.last_cmdq_status = cmdq_status;

        (void)litexnn_sched_reset_core_locked(
            dev, core_id, true, primary_rc, err_idx, true
        );
        return (int)primary_rc;
    }

    /* Advance any backpressured priority-queued jobs now that `hw_rptr` has progressed. */
    if (dev->deferred_job_count > 0u) {
        sched_drain_deferred_for_core_locked(dev, core_id);

        /* Re-sample `rptr` / `completed_seq` in case synchronous mock executed drained jobs. */
        hw_rptr = rd(bctx, core_id, LITEXNN_REG_CMDQ_RPTR);
        hw_seq  = rd(bctx, core_id, LITEXNN_REG_CMDQ_COMPLETED_SEQ);
        core->hw_rptr               = hw_rptr;
        core->hw_completed_seq      = hw_seq;
        core->stats.in_flight_descs = core->sw_wptr - hw_rptr;
        sched_retire_completed_slots_locked(dev, core_id, hw_seq);
    }

    return LITEXNN_OK;
}

/* Cross-Unit Internal Lifecycle & Watchdog Recovery Hooks -------------------------------------- */

int litexnn_sched_init_device(litexnn_device_t *dev, const litexnn_device_cfg_t *cfg)
{
    uint32_t c;

    if (dev == NULL) {
        return LITEXNN_ERR_NULL_PTR;
    }

    for (c = 0u; c < dev->num_cores; ++c) {
        litexnn_core_state_t *core = &dev->cores[c];
        bool has_static_ring = (cfg != NULL && cfg->pools.cmdq_ring_host[c] != NULL);
        uint8_t max_hw_order = (core->caps.max_ring_order != 0u)
            ? core->caps.max_ring_order
            : (uint8_t)LITEXNN_CMDQ_MAX_RING_ORDER;
        uint8_t order;
        uint32_t ring_size;
        uint64_t ring_bytes;

        if (max_hw_order < (uint8_t)LITEXNN_CMDQ_MIN_RING_ORDER) {
            return LITEXNN_ERR_INVALID_ARG;
        }
        if (max_hw_order > (uint8_t)LITEXNN_CMDQ_MAX_RING_ORDER) {
            max_hw_order = (uint8_t)LITEXNN_CMDQ_MAX_RING_ORDER;
        }

        if (has_static_ring) {
            order = (cfg->pools.cmdq_ring_order != 0u)
                ? cfg->pools.cmdq_ring_order
                : dev->requested_ring_order;
            if (order < (uint8_t)LITEXNN_CMDQ_MIN_RING_ORDER || order > max_hw_order) {
                return LITEXNN_ERR_INVALID_ARG;
            }
        } else if (cfg != NULL && cfg->cmdq_ring_order != 0u) {
            order = cfg->cmdq_ring_order;
            if (order < (uint8_t)LITEXNN_CMDQ_MIN_RING_ORDER || order > max_hw_order) {
                return LITEXNN_ERR_INVALID_ARG;
            }
        } else {
            order = dev->requested_ring_order;
            if (order < (uint8_t)LITEXNN_CMDQ_MIN_RING_ORDER) {
                order = (uint8_t)LITEXNN_CMDQ_MIN_RING_ORDER;
            }
            if (order > max_hw_order) {
                order = max_hw_order;
            }
        }

        ring_size  = (1u << order);
        ring_bytes = (uint64_t)ring_size * (uint64_t)LITEXNN_HW_DESC_BYTES;

        if (has_static_ring) {
            litexnn_dev_addr_t sdev = cfg->pools.cmdq_ring_dev_addrs[c];
            void *shost             = (void *)cfg->pools.cmdq_ring_host[c];

            if (sdev == LITEXNN_DEV_ADDR_INVALID) {
                return LITEXNN_ERR_INVALID_ARG;
            }
            if (((sdev & ((uint64_t)LITEXNN_ALIGN_BYTES - 1ULL)) != 0ULL) ||
                (((uintptr_t)shost & ((uintptr_t)LITEXNN_ALIGN_BYTES - 1u)) != 0u)) {
                return LITEXNN_ERR_ALIGNMENT;
            }
            if (!sched_addr_fits_core(core, sdev, ring_bytes)) {
                return LITEXNN_ERR_BOUNDS;
            }

            core->ring_host           = (litexnn_hw_tile_desc_t *)shost;
            core->ring_dev_addr       = sdev;
            core->ring_alloc_bytes    = ring_bytes;
            core->ring_is_static_pool = true;
        } else {
            litexnn_dev_addr_t daddr = LITEXNN_DEV_ADDR_INVALID;
            void *hptr               = NULL;
            int rc = dev->ops->mem_alloc64(
                dev->bctx,
                ring_bytes,
                (uint64_t)LITEXNN_ALIGN_BYTES,
                &daddr,
                &hptr
            );
            if (rc != LITEXNN_OK) {
                return rc;
            }
            if (hptr == NULL || daddr == LITEXNN_DEV_ADDR_INVALID) {
                if (hptr != NULL || daddr != LITEXNN_DEV_ADDR_INVALID) {
                    dev->ops->mem_free64(dev->bctx, daddr, hptr, ring_bytes);
                }
                return LITEXNN_ERR_NO_MEM;
            }
            if ((daddr & ((uint64_t)LITEXNN_ALIGN_BYTES - 1ULL)) != 0ULL) {
                dev->ops->mem_free64(dev->bctx, daddr, hptr, ring_bytes);
                return LITEXNN_ERR_ALIGNMENT;
            }
            if (!sched_addr_fits_core(core, daddr, ring_bytes)) {
                dev->ops->mem_free64(dev->bctx, daddr, hptr, ring_bytes);
                return LITEXNN_ERR_BOUNDS;
            }

            core->ring_host           = (litexnn_hw_tile_desc_t *)hptr;
            core->ring_dev_addr       = daddr;
            core->ring_alloc_bytes    = ring_bytes;
            core->ring_is_static_pool = false;
        }

        core->ring_order        = order;
        core->ring_size         = ring_size;
        core->ring_mask         = ring_size - 1u;
        core->queued_descs      = 0u;
        core->reset_epoch       = 0u;
        core->stats.reset_epoch = 0u;

        litexnn_drv_memzero(core->ring_host, (size_t)ring_bytes);
        (void)dev->ops->mem_sync64(
            dev->bctx,
            core->ring_dev_addr,
            core->ring_host,
            ring_bytes,
            LITEXNN_SYNC_TO_DEV
        );

        sched_program_core_hw_locked(dev, c);
    }

    return LITEXNN_OK;
}

void litexnn_sched_shutdown_device(litexnn_device_t *dev)
{
    uint32_t c;

    if (dev == NULL || dev->ops == NULL) {
        return;
    }

    for (c = 0u; c < dev->num_cores; ++c) {
        litexnn_core_state_t *core = &dev->cores[c];
        if (core->ring_host != NULL || core->ring_alloc_bytes != 0ULL) {
            if (dev->ops->reg_write32 != NULL) {
                dev->ops->reg_write32(dev->bctx, c, LITEXNN_REG_IRQ_ENABLE, 0u);
                dev->ops->reg_write32(dev->bctx, c, LITEXNN_REG_CMDQ_CTRL, LITEXNN_CMDQ_CTRL_ABORT);
                dev->ops->reg_write32(dev->bctx, c, LITEXNN_REG_CTRL, LITEXNN_CTRL_SOFT_RESET);
                dev->ops->reg_write32(dev->bctx, c, LITEXNN_REG_CMDQ_WPTR, 0u);
                dev->ops->reg_write32(dev->bctx, c, LITEXNN_REG_IRQ_STATUS, LITEXNN_IRQ_ALL_MASK);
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
}

int litexnn_sched_reset_core_locked(
    litexnn_device_t *dev,
    uint32_t          core_id,
    bool              is_watchdog,
    int32_t           primary_err_rc,
    uint32_t          fault_wptr,
    bool              has_fault_wptr)
{
    litexnn_core_state_t *core;
    int32_t eff_err = (primary_err_rc < 0) ? primary_err_rc : LITEXNN_ERR_CORE_RESET;
    int32_t primary_slot_idx = -1;
    uint32_t i;

    if (dev == NULL) {
        return LITEXNN_ERR_NULL_PTR;
    }
    if (core_id >= dev->num_cores) {
        return LITEXNN_ERR_INVALID_ARG;
    }

    core = &dev->cores[core_id];

    /* 1. Identify which dispatched pending job slot on `core_id` owns `fault_wptr`. */
    if (has_fault_wptr && dev->job_slots != NULL) {
        for (i = 0u; i < dev->job_slot_cap; ++i) {
            const litexnn_sched_job_slot_t *slot = &dev->job_slots[i];
            if (slot->in_use != 0u &&
                slot->core_id == core_id &&
                slot->status_rc == LITEXNN_POLL_PENDING &&
                slot->reserved[0] == LITEXNN_JOB_SLOT_DISPATCHED) {
                uint32_t span = slot->end_wptr - slot->start_wptr;
                uint32_t off  = fault_wptr - slot->start_wptr;
                if (off < span) {
                    primary_slot_idx = (int32_t)i;
                    break;
                }
            }
        }

        /* Fallback: if `fault_wptr` was masked or outside range, pick oldest dispatched slot. */
        if (primary_slot_idx < 0) {
            uint64_t oldest_id = ~(uint64_t)0ULL;
            for (i = 0u; i < dev->job_slot_cap; ++i) {
                const litexnn_sched_job_slot_t *slot = &dev->job_slots[i];
                if (slot->in_use != 0u &&
                    slot->core_id == core_id &&
                    slot->status_rc == LITEXNN_POLL_PENDING &&
                    slot->reserved[0] == LITEXNN_JOB_SLOT_DISPATCHED &&
                    slot->job_id < oldest_id) {
                    oldest_id        = slot->job_id;
                    primary_slot_idx = (int32_t)i;
                }
            }
        }
    }

    /* 2. Cancel all deferred jobs targeting ONLY `core_id` without disturbing other cores. */
    for (i = 0u; i < LITEXNN_DEFERRED_QUEUE_CAP; ++i) {
        if (dev->deferred_queue[i].in_use != 0u &&
            dev->deferred_queue[i].core_id == core_id) {
            sched_deferred_remove_at_locked(dev, i);
        }
    }
    core->queued_descs = 0u;

    /* 3. Mark all pending (in-flight & queued) job slots on `core_id` as failed. */
    if (dev->job_slots != NULL) {
        for (i = 0u; i < dev->job_slot_cap; ++i) {
            litexnn_sched_job_slot_t *slot = &dev->job_slots[i];
            if (slot->in_use != 0u &&
                slot->core_id == core_id &&
                slot->status_rc == LITEXNN_POLL_PENDING) {
                if (!has_fault_wptr) {
                    slot->status_rc = eff_err;
                } else if ((int32_t)i == primary_slot_idx) {
                    slot->status_rc = eff_err;
                } else {
                    slot->status_rc = LITEXNN_ERR_CORE_RESET;
                }
                slot->reserved[0]       = LITEXNN_JOB_SLOT_DISPATCHED;
                core->stats.failed_jobs += 1ULL;
                dev->total_failed_jobs  += 1ULL;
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
    return LITEXNN_OK;
}

/* Target Core Selection & Unified Job Submission Pipeline -------------------------------------- */

static uint32_t sched_core_active_jobs_locked(const litexnn_device_t *dev, uint32_t core_id)
{
    uint32_t count = 0u;
    uint32_t i;

    if (dev->job_slots == NULL) {
        return 0u;
    }
    for (i = 0u; i < dev->job_slot_cap; ++i) {
        const litexnn_sched_job_slot_t *slot = &dev->job_slots[i];
        if (slot->in_use != 0u &&
            slot->core_id == core_id &&
            slot->status_rc == LITEXNN_POLL_PENDING) {
            count += 1u;
        }
    }
    return count;
}

static int sched_select_core_locked(
    litexnn_device_t *dev,
    uint32_t          preferred_core,
    uint32_t          required_features,
    uint32_t         *core_out)
{
    uint32_t i;
    int32_t best_core = -1;
    uint32_t best_descs = 0xFFFFFFFFu;
    uint32_t best_jobs  = 0xFFFFFFFFu;

    if (preferred_core != LITEXNN_CORE_ANY) {
        if (preferred_core >= dev->num_cores) {
            return LITEXNN_ERR_INVALID_ARG;
        }
        if ((dev->cores[preferred_core].caps.feature_mask & required_features) != required_features) {
            return LITEXNN_ERR_HW_CAPS_MISMATCH;
        }
        (void)sched_refresh_core_locked(dev, preferred_core);
        *core_out = preferred_core;
        return LITEXNN_OK;
    }

    for (i = 0u; i < dev->num_cores; ++i) {
        uint32_t c = (dev->rr_cursor + i) % dev->num_cores;
        litexnn_core_state_t *core = &dev->cores[c];
        uint32_t load_descs;
        uint32_t load_jobs;

        if ((core->caps.feature_mask & required_features) != required_features) {
            continue;
        }

        (void)sched_refresh_core_locked(dev, c);
        load_descs = (core->sw_wptr - core->hw_rptr) + core->queued_descs;
        load_jobs  = sched_core_active_jobs_locked(dev, c);

        if (best_core < 0 ||
            load_descs < best_descs ||
            (load_descs == best_descs && load_jobs < best_jobs)) {
            best_core  = (int32_t)c;
            best_descs = load_descs;
            best_jobs  = load_jobs;
        }
    }

    if (best_core < 0) {
        return LITEXNN_ERR_HW_CAPS_MISMATCH;
    }

    dev->rr_cursor = ((uint32_t)best_core + 1u) % dev->num_cores;
    *core_out      = (uint32_t)best_core;
    return LITEXNN_OK;
}

static int sched_enqueue_deferred_locked(
    litexnn_device_t              *dev,
    uint32_t                       core_id,
    const litexnn_hw_tile_desc_t  *src_descs,
    uint32_t                       num_descs,
    const litexnn_cmd_graph_t     *graph,
    const litexnn_binding_table_t *bindings,
    const litexnn_submit_opts_t   *eff_opts,
    litexnn_sched_job_slot_t      *slot,
    uint32_t                       slot_idx)
{
    litexnn_core_state_t *core = &dev->cores[core_id];
    int32_t q_idx = -1;
    uint32_t i;
    uint32_t desc_off;
    litexnn_deferred_job_t *djob;

    for (i = 0u; i < LITEXNN_DEFERRED_QUEUE_CAP; ++i) {
        if (dev->deferred_queue[i].in_use == 0u) {
            q_idx = (int32_t)i;
            break;
        }
    }
    if (q_idx < 0) {
        return LITEXNN_ERR_JOB_TABLE_FULL;
    }

    if (num_descs > 0u) {
        if (dev->deferred_descs == NULL ||
            num_descs > (dev->deferred_desc_cap - dev->deferred_desc_used)) {
            return LITEXNN_ERR_POOL_EXHAUSTED;
        }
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
        if (rc != LITEXNN_OK) {
            return rc;
        }
    }

    dev->deferred_desc_used += num_descs;
    dev->deferred_desc_head  = 0u;

    djob = &dev->deferred_queue[(uint32_t)q_idx];
    litexnn_drv_memzero(djob, sizeof(*djob));
    djob->job_id       = slot->job_id;
    djob->job_slot_idx = slot_idx;
    djob->core_id      = core_id;
    djob->desc_offset  = desc_off;
    djob->desc_count   = num_descs;
    if (bindings != NULL) {
        litexnn_drv_memcpy(&djob->bindings, bindings, sizeof(*bindings));
        djob->has_bindings = true;
    } else {
        litexnn_binding_init(&djob->bindings);
        djob->has_bindings = false;
    }
    djob->bindings.reserved[0] = ((eff_opts->flags & LITEXNN_SUBMIT_FLAG_KEEP_BASES) != 0u)
        ? (uint8_t)LITEXNN_DEFERRED_FLAG_KEEP_BASES
        : 0u;
    djob->bindings.reserved[1] = ((eff_opts->flags & LITEXNN_SUBMIT_FLAG_SINGLE_TILE) != 0u)
        ? 1u
        : 0u;
    djob->priority = (uint8_t)eff_opts->priority;
    djob->in_use   = 1u;

    dev->deferred_job_count += 1u;
    core->queued_descs      += num_descs;

    slot->reserved[0] = LITEXNN_JOB_SLOT_QUEUED;
    return LITEXNN_OK;
}

static int sched_submit_common(
    litexnn_device_t              *dev,
    const litexnn_hw_tile_desc_t  *descs,
    uint32_t                       num_descs,
    const litexnn_cmd_graph_t     *graph,
    const litexnn_binding_table_t *bindings,
    const litexnn_submit_opts_t   *opts,
    litexnn_fence_t               *fence_out)
{
    litexnn_submit_opts_t eff_opts;
    uint32_t req_features = (graph != NULL) ? graph->required_features : 0u;
    uint32_t core_id = 0u;
    litexnn_core_state_t *core;
    uint32_t slot_idx = 0u;
    litexnn_sched_job_slot_t *slot;
    uint32_t set_base_cnt;
    uint32_t nop_cnt;
    uint32_t needed_slots;
    uint32_t worst_case_slots;
    uint32_t max_ring_usable;
    uint32_t free_slots;
    uint64_t job_id;
    int rc;

    if (dev == NULL || fence_out == NULL) {
        return LITEXNN_ERR_NULL_PTR;
    }
    if (num_descs > 0u && descs == NULL) {
        return LITEXNN_ERR_NULL_PTR;
    }

    if (opts != NULL) {
        litexnn_drv_memcpy(&eff_opts, opts, sizeof(eff_opts));
    } else {
        litexnn_submit_opts_init_default(&eff_opts);
    }

    if ((int)eff_opts.priority < (int)LITEXNN_PRIO_LOW ||
        (int)eff_opts.priority > (int)LITEXNN_PRIO_HIGH) {
        return LITEXNN_ERR_INVALID_ARG;
    }

    if (bindings != NULL && (bindings->valid_mask & ~0x7Fu) != 0u) {
        return LITEXNN_ERR_INVALID_ARG;
    }

    litexnn_dev_lock(dev);

    rc = sched_select_core_locked(dev, eff_opts.preferred_core, req_features, &core_id);
    if (rc != LITEXNN_OK) {
        litexnn_dev_unlock(dev);
        return rc;
    }

    core = &dev->cores[core_id];

    /* Verify bindable spaces `1..6` referenced by `graph` are bound (or cached). */
    if (graph != NULL) {
        uint32_t s;
        for (s = 1u; s < LITEXNN_NUM_BINDABLE_SPACES; ++s) {
            uint8_t bit = (uint8_t)(1u << s);
            if ((graph->used_space_mask & (uint32_t)bit) != 0u) {
                bool bound_now = (bindings != NULL) && ((bindings->valid_mask & bit) != 0u);
                bool cached_ok = ((core->cached_base_valid_mask & bit) != 0u);
                if (!bound_now && !cached_ok) {
                    litexnn_dev_unlock(dev);
                    return LITEXNN_ERR_INVALID_ARG;
                }
            }
        }
    }

    /* Validate physical address range of bound base addresses on selected `core_id`. */
    if (bindings != NULL) {
        uint32_t s;
        for (s = 0u; s < LITEXNN_NUM_BINDABLE_SPACES; ++s) {
            if ((bindings->valid_mask & (uint8_t)(1u << s)) != 0u) {
                if (!sched_addr_fits_core(core, bindings->base_addrs[s], 0ULL)) {
                    litexnn_dev_unlock(dev);
                    return LITEXNN_ERR_BOUNDS;
                }
            }
        }
    }

    max_ring_usable  = (core->ring_size > 1u) ? (core->ring_size - 1u) : 0u;
    set_base_cnt     = sched_count_set_base_needed(core, bindings);
    nop_cnt          = sched_needs_trailing_nop_fence(descs, num_descs) ? 1u : 0u;
    needed_slots     = set_base_cnt + num_descs + nop_cnt;
    worst_case_slots = (uint32_t)LITEXNN_NUM_BINDABLE_SPACES + num_descs + 1u;

    if (needed_slots > max_ring_usable) {
        litexnn_dev_unlock(dev);
        return LITEXNN_ERR_BOUNDS;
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
            litexnn_dev_unlock(dev);
            return LITEXNN_ERR_JOB_TABLE_FULL;
        }
    }

    job_id = dev->next_job_id;
    dev->next_job_id += 1ULL;

    litexnn_drv_memzero(slot, sizeof(*slot));
    slot->job_id         = job_id;
    slot->submit_time_us = dev->ops->now_us(dev->bctx);
    slot->core_id        = core_id;
    slot->reset_epoch    = core->reset_epoch;
    slot->status_rc      = LITEXNN_POLL_PENDING;
    slot->priority       = (uint8_t)eff_opts.priority;
    slot->in_use         = 1u;

    free_slots = sched_core_ring_free_slots(core);

    if (!sched_core_has_deferred_locked(dev, core_id) && free_slots >= needed_slots) {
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
        if (rc != LITEXNN_OK) {
            litexnn_drv_memzero(slot, sizeof(*slot));
            litexnn_dev_unlock(dev);
            return rc;
        }
    } else {
        if (worst_case_slots > max_ring_usable && needed_slots > max_ring_usable) {
            litexnn_drv_memzero(slot, sizeof(*slot));
            litexnn_dev_unlock(dev);
            return LITEXNN_ERR_BOUNDS;
        }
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
        if (rc != LITEXNN_OK) {
            litexnn_drv_memzero(slot, sizeof(*slot));
            litexnn_dev_unlock(dev);
            return rc;
        }

        /* Attempt immediate priority drain (e.g. small HIGH job overtaking blocked LOW job). */
        sched_drain_deferred_for_core_locked(dev, core_id);
        if (slot->reserved[0] == LITEXNN_JOB_SLOT_QUEUED) {
            uint32_t queued_on_core = 0u;
            uint32_t qi;
            for (qi = 0u; qi < LITEXNN_DEFERRED_QUEUE_CAP; ++qi) {
                if (dev->deferred_queue[qi].in_use != 0u &&
                    dev->deferred_queue[qi].core_id == core_id) {
                    queued_on_core += 1u;
                }
            }
            slot->target_seq = core->next_fence_seq + queued_on_core;
        } else if (slot->status_rc < 0) {
            int fail_rc = (int)slot->status_rc;
            litexnn_drv_memzero(slot, sizeof(*slot));
            litexnn_dev_unlock(dev);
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

    litexnn_dev_unlock(dev);
    return LITEXNN_OK;
}

/* Public Job Submission, Poll & Wait APIs ------------------------------------------------------ */

int litexnn_submit_graph(
    litexnn_device_t              *dev,
    const litexnn_cmd_graph_t     *graph,
    const litexnn_binding_table_t *bindings,
    const litexnn_submit_opts_t   *opts,
    litexnn_fence_t               *fence_out)
{
    uint32_t r;

    if (dev == NULL || graph == NULL || fence_out == NULL) {
        return LITEXNN_ERR_NULL_PTR;
    }
    if (!graph->finalized) {
        return LITEXNN_ERR_INVALID_ARG;
    }
    if (graph->num_descs > 0u && graph->descs == NULL) {
        return LITEXNN_ERR_NULL_PTR;
    }
    if (graph->num_relocs > 0u && graph->relocs == NULL) {
        return LITEXNN_ERR_NULL_PTR;
    }
    for (r = 0u; r < graph->num_relocs; ++r) {
        if (graph->relocs[r].desc_index >= graph->num_descs ||
            graph->relocs[r].space_id >= LITEXNN_NUM_BINDABLE_SPACES) {
            return LITEXNN_ERR_INVALID_ARG;
        }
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

int litexnn_submit_descs(
    litexnn_device_t              *dev,
    const litexnn_hw_tile_desc_t  *descs,
    uint32_t                       num_descs,
    const litexnn_binding_table_t *bindings,
    const litexnn_submit_opts_t   *opts,
    litexnn_fence_t               *fence_out)
{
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

static int sched_poll_locked(litexnn_device_t *dev, litexnn_fence_t fence)
{
    litexnn_core_state_t *core;
    litexnn_sched_job_slot_t *slot;
    int refresh_rc;

    if (fence.core_id >= dev->num_cores || fence.job_id == 0ULL) {
        return LITEXNN_ERR_INVALID_ARG;
    }

    core = &dev->cores[fence.core_id];
    core->stats.poll_checks += 1ULL;

    refresh_rc = sched_refresh_core_locked(dev, fence.core_id);

    slot = sched_find_job_slot_locked(dev, fence.job_id, fence.reserved);
    if (slot != NULL) {
        if (slot->status_rc < 0) {
            return (int)slot->status_rc;
        }
        if (slot->status_rc == LITEXNN_POLL_DONE) {
            return LITEXNN_POLL_DONE;
        }
        if (slot->reset_epoch != core->reset_epoch) {
            slot->status_rc         = LITEXNN_ERR_CORE_RESET;
            core->stats.failed_jobs += 1ULL;
            dev->total_failed_jobs  += 1ULL;
            return LITEXNN_ERR_CORE_RESET;
        }
        if (slot->reserved[0] == LITEXNN_JOB_SLOT_QUEUED) {
            return LITEXNN_POLL_PENDING;
        }
        if (sched_seq_reached(core->hw_completed_seq, slot->target_seq)) {
            slot->status_rc             = LITEXNN_POLL_DONE;
            core->stats.completed_jobs += 1ULL;
            dev->total_completed_jobs  += 1ULL;
            return LITEXNN_POLL_DONE;
        }
        return LITEXNN_POLL_PENDING;
    }

    /* Slot was already retired & recycled (`PENDING` slots are never recycled). */
    if (fence.job_id >= dev->next_job_id) {
        return LITEXNN_ERR_JOB_NOT_FOUND;
    }
    if (fence.reset_epoch != core->reset_epoch) {
        return (refresh_rc < 0) ? refresh_rc : LITEXNN_ERR_CORE_RESET;
    }
    if (sched_seq_reached(core->hw_completed_seq, fence.target_seq)) {
        return LITEXNN_POLL_DONE;
    }
    return LITEXNN_POLL_PENDING;
}

int litexnn_poll(litexnn_device_t *dev, litexnn_fence_t fence)
{
    int rc;

    if (dev == NULL) {
        return LITEXNN_ERR_NULL_PTR;
    }

    litexnn_dev_lock(dev);
    rc = sched_poll_locked(dev, fence);
    litexnn_dev_unlock(dev);
    return rc;
}

int litexnn_wait(litexnn_device_t *dev, litexnn_fence_t fence, uint32_t timeout_ms)
{
    uint32_t eff_timeout_ms;
    uint64_t start_us;
    uint64_t timeout_us;
    uint64_t prev_us;
    uint32_t dead_clock_spins = 0u;
    int rc;

    if (dev == NULL) {
        return LITEXNN_ERR_NULL_PTR;
    }

    litexnn_dev_lock(dev);
    if (fence.core_id >= dev->num_cores || fence.job_id == 0ULL) {
        litexnn_dev_unlock(dev);
        return LITEXNN_ERR_INVALID_ARG;
    }

    rc = sched_poll_locked(dev, fence);
    if (rc == LITEXNN_POLL_DONE) {
        litexnn_dev_unlock(dev);
        return LITEXNN_OK;
    }
    if (rc < 0) {
        litexnn_dev_unlock(dev);
        return rc;
    }

    eff_timeout_ms = (timeout_ms != 0u)
        ? timeout_ms
        : ((dev->default_timeout_ms != 0u) ? dev->default_timeout_ms : LITEXNN_DEFAULT_WAIT_TIMEOUT_MS);

    start_us   = dev->ops->now_us(dev->bctx);
    prev_us    = start_us;
    timeout_us = (uint64_t)eff_timeout_ms * 1000ULL;

    for (;;) {
        uint64_t cur_us = dev->ops->now_us(dev->bctx);
        uint64_t elapsed_us;

        if (cur_us == prev_us) {
            dead_clock_spins += 1u;
            if (dead_clock_spins >= LITEXNN_DEAD_CLOCK_GUARD_SPINS) {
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
            if (rc == LITEXNN_POLL_DONE) {
                litexnn_dev_unlock(dev);
                return LITEXNN_OK;
            }
            if (rc < 0) {
                litexnn_dev_unlock(dev);
                return rc;
            }

            /* Stall timeout expired: trigger per-core watchdog `soft_reset` on `fence.core_id`. */
            {
                litexnn_core_state_t *core = &dev->cores[fence.core_id];
                uint32_t cur_rptr = dev->ops->reg_read32(
                    dev->bctx, fence.core_id, LITEXNN_REG_CMDQ_RPTR
                );
                litexnn_sched_job_slot_t *slot;

                core->stats.dma_timeout_count += 1u;
                core->stats.last_err_idx       = cur_rptr;
                core->stats.last_cmdq_status   = dev->ops->reg_read32(
                    dev->bctx, fence.core_id, LITEXNN_REG_CMDQ_STATUS
                );

                (void)litexnn_sched_reset_core_locked(
                    dev, fence.core_id, true, LITEXNN_ERR_HAL_TIMEOUT, cur_rptr, true
                );

                slot = sched_find_job_slot_locked(dev, fence.job_id, fence.reserved);
                if (slot != NULL && slot->status_rc < 0) {
                    slot->status_rc = LITEXNN_ERR_HAL_TIMEOUT;
                }
            }
            litexnn_dev_unlock(dev);
            return LITEXNN_ERR_HAL_TIMEOUT;
        }

        if (dev->enable_irqs && dev->ops->wait_irq != NULL) {
            uint64_t rem_us     = timeout_us - elapsed_us;
            uint32_t slice_ms   = sched_rem_us_to_wait_ms(rem_us, true);
            uint32_t core_mask  = (1u << fence.core_id);
            uint32_t ready_mask = 0u;
            void *bctx          = dev->bctx;
            int (*wait_fn)(void *, uint32_t, uint32_t *, uint32_t) = dev->ops->wait_irq;
            int wrc;

            litexnn_dev_unlock(dev);
            wrc = wait_fn(bctx, core_mask, &ready_mask, slice_ms);
            litexnn_dev_lock(dev);

            if (wrc == LITEXNN_OK && (ready_mask & core_mask) != 0u) {
                dev->cores[fence.core_id].stats.irq_wakeups += 1ULL;
            }
        }

        rc = sched_poll_locked(dev, fence);
        if (rc == LITEXNN_POLL_DONE) {
            litexnn_dev_unlock(dev);
            return LITEXNN_OK;
        }
        if (rc < 0) {
            litexnn_dev_unlock(dev);
            return rc;
        }
    }
}

static bool sched_core_is_idle_locked(litexnn_device_t *dev, uint32_t core_id, int *err_out)
{
    litexnn_core_state_t *core = &dev->cores[core_id];
    int rc = sched_refresh_core_locked(dev, core_id);
    uint32_t status;
    uint32_t cmdq_status;

    if (rc < 0) {
        if (*err_out == LITEXNN_OK) {
            *err_out = rc;
        }
        return true;
    }

    if (sched_core_has_deferred_locked(dev, core_id)) {
        return false;
    }
    if (core->sw_wptr != core->hw_rptr || core->hw_completed_seq != core->next_fence_seq) {
        return false;
    }

    status      = dev->ops->reg_read32(dev->bctx, core_id, LITEXNN_REG_STATUS);
    cmdq_status = dev->ops->reg_read32(dev->bctx, core_id, LITEXNN_REG_CMDQ_STATUS);
    if ((status & LITEXNN_STATUS_BUSY) != 0u ||
        (cmdq_status & LITEXNN_CMDQ_STATUS_BUSY) != 0u) {
        return false;
    }

    return true;
}

int litexnn_wait_idle(litexnn_device_t *dev, uint32_t core_id, uint32_t timeout_ms)
{
    uint32_t c_begin;
    uint32_t c_end;
    uint32_t eff_timeout_ms;
    uint64_t start_us;
    uint64_t timeout_us;
    uint64_t prev_us;
    uint32_t dead_clock_spins = 0u;
    int first_err = LITEXNN_OK;

    if (dev == NULL) {
        return LITEXNN_ERR_NULL_PTR;
    }

    litexnn_dev_lock(dev);
    if (core_id == LITEXNN_CORE_ANY) {
        c_begin = 0u;
        c_end   = dev->num_cores;
    } else if (core_id < dev->num_cores) {
        c_begin = core_id;
        c_end   = core_id + 1u;
    } else {
        litexnn_dev_unlock(dev);
        return LITEXNN_ERR_INVALID_ARG;
    }

    eff_timeout_ms = (timeout_ms != 0u)
        ? timeout_ms
        : ((dev->default_timeout_ms != 0u) ? dev->default_timeout_ms : LITEXNN_DEFAULT_WAIT_TIMEOUT_MS);

    start_us   = dev->ops->now_us(dev->bctx);
    prev_us    = start_us;
    timeout_us = (uint64_t)eff_timeout_ms * 1000ULL;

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
            litexnn_dev_unlock(dev);
            return first_err;
        }
        if (busy_mask == 0u) {
            litexnn_dev_unlock(dev);
            return LITEXNN_OK;
        }

        cur_us = dev->ops->now_us(dev->bctx);
        if (cur_us == prev_us) {
            dead_clock_spins += 1u;
            if (dead_clock_spins >= LITEXNN_DEAD_CLOCK_GUARD_SPINS) {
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
                litexnn_dev_unlock(dev);
                return first_err;
            }
            if (busy_mask == 0u) {
                litexnn_dev_unlock(dev);
                return LITEXNN_OK;
            }

            /* Reset ONLY still-stalled core(s) in `busy_mask`. */
            for (c = c_begin; c < c_end; ++c) {
                if ((busy_mask & (1u << c)) != 0u) {
                    litexnn_core_state_t *core = &dev->cores[c];
                    uint32_t cur_rptr = dev->ops->reg_read32(
                        dev->bctx, c, LITEXNN_REG_CMDQ_RPTR
                    );
                    core->stats.dma_timeout_count += 1u;
                    core->stats.last_err_idx       = cur_rptr;
                    core->stats.last_cmdq_status   = dev->ops->reg_read32(
                        dev->bctx, c, LITEXNN_REG_CMDQ_STATUS
                    );
                    (void)litexnn_sched_reset_core_locked(
                        dev, c, true, LITEXNN_ERR_HAL_TIMEOUT, cur_rptr, true
                    );
                }
            }
            litexnn_dev_unlock(dev);
            return LITEXNN_ERR_HAL_TIMEOUT;
        }

        if (dev->enable_irqs && dev->ops->wait_irq != NULL) {
            uint64_t rem_us     = timeout_us - elapsed_us;
            uint32_t slice_ms   = sched_rem_us_to_wait_ms(rem_us, true);
            uint32_t ready_mask = 0u;
            void *bctx          = dev->bctx;
            int (*wait_fn)(void *, uint32_t, uint32_t *, uint32_t) = dev->ops->wait_irq;
            int wrc;

            litexnn_dev_unlock(dev);
            wrc = wait_fn(bctx, busy_mask, &ready_mask, slice_ms);
            litexnn_dev_lock(dev);

            if (wrc == LITEXNN_OK && ready_mask != 0u) {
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

int litexnn_get_sched_stats(litexnn_device_t *dev, litexnn_sched_stats_t *stats_out)
{
    uint32_t c;

    if (dev == NULL || stats_out == NULL) {
        return LITEXNN_ERR_NULL_PTR;
    }

    litexnn_dev_lock(dev);
    litexnn_drv_memzero(stats_out, sizeof(*stats_out));

    stats_out->num_cores             = dev->num_cores;
    stats_out->total_watchdog_resets = dev->total_watchdog_resets;
    stats_out->total_submitted_jobs  = dev->total_submitted_jobs;
    stats_out->total_completed_jobs  = dev->total_completed_jobs;
    stats_out->total_failed_jobs     = dev->total_failed_jobs;

    for (c = 0u; c < dev->num_cores; ++c) {
        litexnn_core_state_t *core  = &dev->cores[c];
        core->stats.in_flight_descs = core->sw_wptr - core->hw_rptr;
        core->stats.reset_epoch     = core->reset_epoch;
        litexnn_drv_memcpy(&stats_out->cores[c], &core->stats, sizeof(core->stats));
    }

    litexnn_dev_unlock(dev);
    return LITEXNN_OK;
}

void litexnn_reset_sched_stats(litexnn_device_t *dev)
{
    uint32_t c;

    if (dev == NULL) {
        return;
    }

    litexnn_dev_lock(dev);
    dev->total_watchdog_resets = 0u;
    dev->total_submitted_jobs  = 0ULL;
    dev->total_completed_jobs  = 0ULL;
    dev->total_failed_jobs     = 0ULL;

    for (c = 0u; c < dev->num_cores; ++c) {
        litexnn_core_state_t *core = &dev->cores[c];
        uint32_t live_inflight     = core->sw_wptr - core->hw_rptr;
        uint32_t live_epoch        = core->reset_epoch;

        litexnn_drv_memzero(&core->stats, sizeof(core->stats));
        core->stats.in_flight_descs = live_inflight;
        core->stats.reset_epoch     = live_epoch;
    }

    litexnn_dev_unlock(dev);
}
