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
#include "litenpu_scheduler_internal.h"
#include "litenpu_hw_desc_contract_gen.h"
#include "litenpu_reloc_binding.h"

/* Internal Constants & Wrap-Safe Arithmetic Helpers -------------------------------------------- */

#define LITENPU_DEFERRED_FLAG_KEEP_BASES (1u << 0)
#define LITENPU_RESET_DRAIN_POLLS        64u

#if defined(__GNUC__) || defined(__clang__)
#define LITENPU_SCHED_MAYBE_UNUSED __attribute__((unused))
#else
#define LITENPU_SCHED_MAYBE_UNUSED
#endif

#define SCHED_FNV1A_64_OFFSET            14695981039346656037ULL
#define SCHED_FNV1A_64_PRIME             1099511628211ULL

#ifdef __KERNEL__
#define SCHED_RING_REUSE_MAX_DEVS        16u
#else
#define SCHED_RING_REUSE_MAX_DEVS        LITENPU_DEFAULT_MAX_DEVICES
#endif

/*
 * CommandRing v2 Descriptor Reuse / Prebake Cache Key & Instrumentation (D1.11 + L1.5).
 *
 * All 6 key fields are mandatory and verified before any descriptor reuse:
 *   1. `graph_id`       (graph handle / identity / plan_generation)
 *   2. `bindings_hash`  (bindings fingerprint: spaces, base_addrs, BO identity/offset/gen)
 *   3. `flags`          (submit flags incl. KEEP_BASES/SINGLE_TILE + effective OP_SET_BASE mask)
 *   4. `reset_epoch`    (monotonic per-core reset counter; invalidated on watchdog/soft reset)
 *   5. `ring_order`     (log2 ring size; default unchanged)
 *   6. `payload_hash`   (FNV-1a 64-bit hash of descriptor payload template + relocs)
 *
 * Safety invariants:
 *   - NEVER overwrite or reuse an unconsumed ring slot (`hw_rptr` must have passed
 *     `cached_end_wptr`, `hw_completed_seq` must have retired `cached_target_seq`, target
 *     slots must be free, and cached slots must still be intact in `ring_host`).
 *   - ALWAYS complete `sched_sync_ring_range_locked()` BEFORE writing `LITENPU_REG_CMDQ_WPTR`.
 */
typedef struct {
    uint64_t graph_id;
    uint64_t bindings_hash;
    uint32_t flags;
    uint32_t reset_epoch;
    uint8_t  ring_order;
    uint8_t  reserved[7];
    uint64_t payload_hash;
} sched_ring_reuse_key_t;

typedef struct {
    uint64_t ring_rebuilds;
    uint64_t ring_desc_reused;
    uint64_t ring_relocs_applied;
    uint64_t ring_h2c_bytes;
    uint64_t staging_reuse_hits;
    uint64_t staging_bytes;
} sched_ring_reuse_counters_t;

typedef struct {
    sched_ring_reuse_key_t        key;
    const litenpu_hw_tile_desc_t *cached_ring_host;
    litenpu_dev_addr_t            cached_ring_dev_addr;
    uint32_t                      cached_start_wptr;
    uint32_t                      cached_end_wptr;
    uint32_t                      cached_emit_count;
    uint32_t                      cached_target_seq;
    uint8_t                       cached_post_base_valid_mask;
    uint8_t                       valid;
    uint8_t                       reserved[2];
    litenpu_dev_addr_t            cached_post_base_addrs[LITENPU_NUM_BASE_REG_SPACES];
} sched_ring_reuse_core_entry_t;

typedef struct {
    const litenpu_device_t       *dev;
    uint8_t                       in_use;
    uint8_t                       reserved[3];
    uint32_t                      sync_caps;
    litenpu_sched_sync_stats_t    sync_stats;
    sched_ring_reuse_counters_t   counters;
    sched_ring_reuse_core_entry_t cores[LITENPU_MAX_CORES];
} sched_ring_reuse_dev_slot_t;

/* Per-device cache/counter table (bound strictly per device init/shutdown lifecycle). */
static sched_ring_reuse_dev_slot_t g_sched_ring_reuse_devs[SCHED_RING_REUSE_MAX_DEVS];
static uint32_t                    g_sched_ring_reuse_spin;

static uint64_t sched_fnv1a_bytes(uint64_t h, const void *data, size_t len)
{
    const uint8_t *p = (const uint8_t *)data;
    size_t i;

    for (i = 0u; i < len; ++i) {
        h ^= (uint64_t)p[i];
        h *= SCHED_FNV1A_64_PRIME;
    }
    return h;
}

static uint64_t sched_fnv1a_u32(uint64_t h, uint32_t v)
{
    uint8_t b[4];

    b[0] = (uint8_t)(v & 0xFFu);
    b[1] = (uint8_t)((v >> 8) & 0xFFu);
    b[2] = (uint8_t)((v >> 16) & 0xFFu);
    b[3] = (uint8_t)((v >> 24) & 0xFFu);
    return sched_fnv1a_bytes(h, b, sizeof(b));
}

static uint64_t sched_fnv1a_u64(uint64_t h, uint64_t v)
{
    h = sched_fnv1a_u32(h, (uint32_t)(v & 0xFFFFFFFFULL));
    h = sched_fnv1a_u32(h, (uint32_t)(v >> 32));
    return h;
}

static sched_ring_reuse_dev_slot_t *sched_ring_reuse_slot_get(
    const litenpu_device_t *dev,
    bool                    create,
    bool                    reset_existing)
{
    uint32_t i;
    int32_t free_idx = -1;
    sched_ring_reuse_dev_slot_t *res = NULL;

    if (dev == NULL) {
        return NULL;
    }

    litenpu_drv_spin_lock(&g_sched_ring_reuse_spin);
    for (i = 0u; i < (uint32_t)SCHED_RING_REUSE_MAX_DEVS; ++i) {
        if (g_sched_ring_reuse_devs[i].in_use != 0u &&
            g_sched_ring_reuse_devs[i].dev == dev) {
            if (reset_existing) {
                litenpu_drv_memzero(&g_sched_ring_reuse_devs[i],
                                    sizeof(g_sched_ring_reuse_devs[i]));
                g_sched_ring_reuse_devs[i].dev    = dev;
                g_sched_ring_reuse_devs[i].in_use = 1u;
            }
            res = &g_sched_ring_reuse_devs[i];
            break;
        }
        if (free_idx < 0 && g_sched_ring_reuse_devs[i].in_use == 0u) {
            free_idx = (int32_t)i;
        }
    }
    if (res == NULL && create && free_idx >= 0) {
        res = &g_sched_ring_reuse_devs[(uint32_t)free_idx];
        litenpu_drv_memzero(res, sizeof(*res));
        res->dev    = dev;
        res->in_use = 1u;
    }
    litenpu_drv_spin_unlock(&g_sched_ring_reuse_spin);
    return res;
}

static void sched_ring_reuse_slot_release(const litenpu_device_t *dev)
{
    uint32_t i;

    if (dev == NULL) {
        return;
    }

    litenpu_drv_spin_lock(&g_sched_ring_reuse_spin);
    for (i = 0u; i < (uint32_t)SCHED_RING_REUSE_MAX_DEVS; ++i) {
        if (g_sched_ring_reuse_devs[i].in_use != 0u &&
            g_sched_ring_reuse_devs[i].dev == dev) {
            litenpu_drv_memzero(&g_sched_ring_reuse_devs[i],
                                sizeof(g_sched_ring_reuse_devs[i]));
            break;
        }
    }
    litenpu_drv_spin_unlock(&g_sched_ring_reuse_spin);
}

static void sched_ring_reuse_invalidate_core_locked(
    const litenpu_device_t *dev,
    uint32_t                core_id)
{
    sched_ring_reuse_dev_slot_t *rslot;

    if (dev == NULL || core_id >= (uint32_t)LITENPU_MAX_CORES) {
        return;
    }
    rslot = sched_ring_reuse_slot_get(dev, false, false);
    if (rslot != NULL) {
        litenpu_drv_memzero(&rslot->cores[core_id], sizeof(rslot->cores[core_id]));
    }
}

static LITENPU_SCHED_MAYBE_UNUSED bool sched_ring_reuse_get_counters(
    const litenpu_device_t      *dev,
    sched_ring_reuse_counters_t *out)
{
    sched_ring_reuse_dev_slot_t *rslot;

    if (out == NULL) {
        return false;
    }
    litenpu_drv_memzero(out, sizeof(*out));
    if (dev == NULL) {
        return false;
    }
    rslot = sched_ring_reuse_slot_get(dev, false, false);
    if (rslot == NULL) {
        return false;
    }
    *out = rslot->counters;
    return true;
}

static LITENPU_SCHED_MAYBE_UNUSED void sched_ring_reuse_reset_counters(
    const litenpu_device_t *dev)
{
    sched_ring_reuse_dev_slot_t *rslot = sched_ring_reuse_slot_get(dev, false, false);

    if (rslot != NULL) {
        litenpu_drv_memzero(&rslot->counters, sizeof(rslot->counters));
    }
}

void litenpu_sched_set_device_sync_caps(
    const litenpu_device_t *dev,
    uint32_t                sync_caps)
{
    sched_ring_reuse_dev_slot_t *rslot;

    if (dev == NULL) {
        return;
    }
    rslot = sched_ring_reuse_slot_get(dev, true, false);
    if (rslot != NULL) {
        litenpu_drv_spin_lock(&g_sched_ring_reuse_spin);
        rslot->sync_caps = sync_caps;
        litenpu_drv_spin_unlock(&g_sched_ring_reuse_spin);
    }
}

uint32_t litenpu_sched_get_device_sync_caps(const litenpu_device_t *dev)
{
    uint32_t caps = 0u;
    sched_ring_reuse_dev_slot_t *rslot;

    if (dev == NULL) {
        return 0u;
    }
    caps = litenpu_drv_backend_sync_caps(dev->ops);
    rslot = sched_ring_reuse_slot_get(dev, false, false);
    if (rslot != NULL) {
        litenpu_drv_spin_lock(&g_sched_ring_reuse_spin);
        caps |= rslot->sync_caps;
        litenpu_drv_spin_unlock(&g_sched_ring_reuse_spin);
    }
    return caps;
}

bool litenpu_sched_get_sync_stats(
    const litenpu_device_t     *dev,
    litenpu_sched_sync_stats_t *out)
{
    sched_ring_reuse_dev_slot_t *rslot;

    if (out == NULL) {
        return false;
    }
    litenpu_drv_memzero(out, sizeof(*out));
    if (dev == NULL) {
        return false;
    }
    rslot = sched_ring_reuse_slot_get(dev, false, false);
    if (rslot == NULL) {
        return false;
    }
    litenpu_drv_spin_lock(&g_sched_ring_reuse_spin);
    *out = rslot->sync_stats;
    litenpu_drv_spin_unlock(&g_sched_ring_reuse_spin);
    return true;
}

void litenpu_sched_reset_sync_stats(const litenpu_device_t *dev)
{
    sched_ring_reuse_dev_slot_t *rslot;

    if (dev == NULL) {
        return;
    }
    rslot = sched_ring_reuse_slot_get(dev, false, false);
    if (rslot != NULL) {
        litenpu_drv_spin_lock(&g_sched_ring_reuse_spin);
        litenpu_drv_memzero(&rslot->sync_stats, sizeof(rslot->sync_stats));
        litenpu_drv_spin_unlock(&g_sched_ring_reuse_spin);
    }
}

static LITENPU_SCHED_MAYBE_UNUSED bool sched_ring_reuse_get_cached_key(
    const litenpu_device_t *dev,
    uint32_t                core_id,
    sched_ring_reuse_key_t *out)
{
    sched_ring_reuse_dev_slot_t *rslot;

    if (out == NULL || core_id >= (uint32_t)LITENPU_MAX_CORES) {
        return false;
    }
    litenpu_drv_memzero(out, sizeof(*out));
    rslot = sched_ring_reuse_slot_get(dev, false, false);
    if (rslot == NULL || rslot->cores[core_id].valid == 0u) {
        return false;
    }
    *out = rslot->cores[core_id].key;
    return true;
}

static inline uint8_t sched_space_bit(uint32_t space)
{
    return (uint8_t)(1u << space);
}

static inline uint8_t sched_desc_opcode(const litenpu_hw_tile_desc_t *d)
{
    return (uint8_t)lp_hwd_get_addr_space_cfg_opcode(d->addr_space_cfg);
}

static inline uint8_t sched_desc_op_space(const litenpu_hw_tile_desc_t *d)
{
    return (uint8_t)lp_hwd_get_addr_space_cfg_op_space_id(d->addr_space_cfg);
}

static inline void sched_desc_set_irq_fence(litenpu_hw_tile_desc_t *d, bool irq_fence)
{
    d->addr_space_cfg = lp_hwd_set_addr_space_cfg_irq_fence(
        d->addr_space_cfg, irq_fence ? 1u : 0u);
}

static inline void sched_desc_make_nop_fence(litenpu_hw_tile_desc_t *d, bool irq_fence)
{
    lp_hwd_desc_make_nop_fence((uint32_t *)(void *)d, irq_fence ? 1u : 0u);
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
    return lp_reloc_binding_addr_fits(addr, byte_len,
                                      core->caps.phys_addr_bits) ? true : false;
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

    /* Reset hardware 64-bit `BASE_REG[0..6]` and invalidate software base address cache.
     * `SPACE_ONCHIP (7)` is not a `BASE_REG` space (raw on-chip offsets); leave it zeroed. */
    for (s = 0u; s < LITENPU_NUM_BASE_REG_SPACES; ++s) {
        wr(bctx, core_id, LITENPU_REG_BASE_LO(s), 0u);
        wr(bctx, core_id, LITENPU_REG_BASE_HI(s), 0u);
    }
    for (s = 0u; s < LITENPU_NUM_BINDABLE_SPACES; ++s) {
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
    sched_ring_reuse_invalidate_core_locked(dev, core_id);
}

static inline void sched_update_inflight_locked(litenpu_core_state_t *core)
{
    core->stats.in_flight_descs = core->sw_wptr - core->hw_rptr;
    if (core->stats.in_flight_descs > core->stats.peak_in_flight_descs) {
        core->stats.peak_in_flight_descs = core->stats.in_flight_descs;
    }
}

/* Deferred Software Priority Queue & Ring Descriptor Emission Helpers -------------------------- */

void sched_deferred_remove_at_locked(litenpu_device_t *dev, uint32_t q_idx)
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

bool sched_core_has_deferred_locked(const litenpu_device_t *dev, uint32_t core_id)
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
        /* Only spaces `0..6` map to `BASE_REG`/`OP_SET_BASE`; ONCHIP (7) is raw offsets. */
        for (s = 0u; s < LITENPU_NUM_BASE_REG_SPACES; ++s) {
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
    if ((bindings == NULL ||
         (bindings->valid_mask & sched_space_bit(LP_HWD_SPACE_RAW)) == 0u) &&
        (core->cached_base_valid_mask & sched_space_bit(LP_HWD_SPACE_RAW)) != 0u &&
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
    return (sched_desc_opcode(&descs[num_descs - 1u]) == (uint8_t)LP_HWD_DESC_OPCODE_OP_SET_BASE);
}

static void sched_track_inline_set_base(
    litenpu_core_state_t         *core,
    const litenpu_hw_tile_desc_t *d)
{
    if (sched_desc_opcode(d) == (uint8_t)LP_HWD_DESC_OPCODE_OP_SET_BASE) {
        uint8_t sp = sched_desc_op_space(d);
        if (sp < LITENPU_NUM_BASE_REG_SPACES) {
            uint64_t addr64 = (((uint64_t)d->weight_base) << 32) | (uint64_t)d->in_base;
            core->cached_base_addrs[sp]   = addr64;
            core->cached_base_valid_mask  = (uint8_t)(core->cached_base_valid_mask | sched_space_bit(sp));
        }
    }
}

static void sched_sync_stats_note_ring_sync(
    const litenpu_device_t *dev,
    uint64_t                calls,
    uint64_t                bytes,
    bool                    is_whole_cache,
    bool                    is_no_flush,
    bool                    wrap_coalesced)
{
    sched_ring_reuse_dev_slot_t *rslot = sched_ring_reuse_slot_get(dev, true, false);

    if (rslot == NULL) {
        return;
    }
    litenpu_drv_spin_lock(&g_sched_ring_reuse_spin);
    rslot->sync_stats.ring_sync_calls += calls;
    rslot->sync_stats.ring_sync_bytes += bytes;
    if (is_whole_cache) {
        rslot->sync_stats.ring_whole_cache_flushes += calls;
    } else if (is_no_flush) {
        rslot->sync_stats.ring_coherent_skipped += 1ULL;
    }
    if (wrap_coalesced) {
        rslot->sync_stats.ring_wrap_coalesced += 1ULL;
    }
    litenpu_drv_spin_unlock(&g_sched_ring_reuse_spin);
}

static int sched_sync_ring_range_locked(
    litenpu_device_t     *dev,
    litenpu_core_state_t *core,
    uint32_t              start_wptr,
    uint32_t              emit_count)
{
    uint32_t start_slot = start_wptr & core->ring_mask;
    uint32_t first_cnt;
    uint64_t total_bytes;
    uint32_t sync_caps;
    bool     is_whole_cache;
    bool     is_no_flush;
    int rc;

    if (emit_count == 0u) {
        return LITENPU_OK;
    }

    total_bytes    = (uint64_t)emit_count * (uint64_t)LP_HWD_BYTES;
    sync_caps      = litenpu_sched_get_device_sync_caps(dev);
    is_whole_cache = ((sync_caps & (uint32_t)LITENPU_SYNC_CAP_TO_FULL_CACHE) != 0u);
    is_no_flush    = ((sync_caps &
                       ((uint32_t)LITENPU_SYNC_CAP_COHERENT_NO_FLUSH |
                        (uint32_t)LITENPU_SYNC_CAP_UNCACHED_NO_FLUSH)) != 0u);

    if ((start_slot + emit_count) <= core->ring_size) {
        rc = dev->ops->mem_sync64(
            dev->bctx,
            core->ring_dev_addr + ((uint64_t)start_slot * (uint64_t)LP_HWD_BYTES),
            &core->ring_host[start_slot],
            total_bytes,
            LITENPU_SYNC_TO_DEV
        );
        if (rc == LITENPU_OK) {
            sched_sync_stats_note_ring_sync(
                dev, 1ULL, total_bytes, is_whole_cache, is_no_flush, false);
        }
        return rc;
    }

    first_cnt = core->ring_size - start_slot;
    rc = dev->ops->mem_sync64(
        dev->bctx,
        core->ring_dev_addr + ((uint64_t)start_slot * (uint64_t)LP_HWD_BYTES),
        &core->ring_host[start_slot],
        (uint64_t)first_cnt * (uint64_t)LP_HWD_BYTES,
        LITENPU_SYNC_TO_DEV
    );
    if (rc != LITENPU_OK) {
        return rc;
    }
    if (is_whole_cache || is_no_flush) {
        /* First call already performed whole-cache maintenance (or ordering fence) covering both spans. */
        sched_sync_stats_note_ring_sync(
            dev, 1ULL, total_bytes, is_whole_cache, is_no_flush, true);
        return LITENPU_OK;
    }

    rc = dev->ops->mem_sync64(
        dev->bctx,
        core->ring_dev_addr,
        &core->ring_host[0],
        (uint64_t)(emit_count - first_cnt) * (uint64_t)LP_HWD_BYTES,
        LITENPU_SYNC_TO_DEV
    );
    if (rc == LITENPU_OK) {
        sched_sync_stats_note_ring_sync(
            dev, 2ULL, total_bytes, false, false, false);
    }
    return rc;
}

static uint8_t sched_ring_reuse_compute_set_base_mask(
    const litenpu_core_state_t    *core,
    const litenpu_binding_table_t *bindings,
    uint32_t                       submit_flags)
{
    bool keep_bases = ((submit_flags & LITENPU_SUBMIT_FLAG_KEEP_BASES) != 0u);
    uint8_t mask = 0u;
    uint32_t s;

    if ((bindings == NULL ||
         (bindings->valid_mask & sched_space_bit(LP_HWD_SPACE_RAW)) == 0u) &&
        (core->cached_base_valid_mask & sched_space_bit(LP_HWD_SPACE_RAW)) != 0u &&
        (!keep_bases || core->cached_base_addrs[0] != 0ULL)) {
        mask = (uint8_t)(mask | (1u << 7));
    }

    if (bindings != NULL) {
        for (s = 0u; s < LITENPU_NUM_BASE_REG_SPACES; ++s) {
            uint8_t bit = (uint8_t)(1u << s);
            if ((bindings->valid_mask & bit) != 0u) {
                if (!keep_bases ||
                    (core->cached_base_valid_mask & bit) == 0u ||
                    core->cached_base_addrs[s] != bindings->base_addrs[s]) {
                    mask = (uint8_t)(mask | bit);
                }
            }
        }
    }
    return mask;
}

static uint64_t sched_ring_reuse_hash_bindings(
    const litenpu_core_state_t    *core,
    const litenpu_binding_table_t *bindings,
    bool                           has_relocs)
{
    uint64_t h = SCHED_FNV1A_64_OFFSET;
    uint32_t s;

    if (bindings != NULL) {
        h = sched_fnv1a_u32(h, 1u);
        h = sched_fnv1a_u32(h, (uint32_t)bindings->valid_mask);
        h = sched_fnv1a_u32(h, bindings->onchip_generation);
        for (s = 0u; s < LITENPU_NUM_BASE_REG_SPACES; ++s) {
            uint8_t bit = (uint8_t)(1u << s);
            if ((bindings->valid_mask & bit) != 0u) {
                h = sched_fnv1a_u32(h, s);
                h = sched_fnv1a_u64(h, bindings->base_addrs[s]);
            } else if (has_relocs && (core->cached_base_valid_mask & bit) != 0u) {
                h = sched_fnv1a_u32(h, 0x80u | s);
                h = sched_fnv1a_u64(h, core->cached_base_addrs[s]);
            }
        }
        for (s = 0u; s < LITENPU_NUM_BINDABLE_SPACES; ++s) {
            const litenpu_bo_t *bo = bindings->bo_refs[s];
            if (bo != NULL) {
                h = sched_fnv1a_u32(h, 0x100u | s);
                h = sched_fnv1a_u64(h, (uint64_t)(uintptr_t)bo);
                h = sched_fnv1a_u64(h, bo->dev_addr);
                h = sched_fnv1a_u64(h, bo->size_bytes);
                h = sched_fnv1a_u32(h, bo->generation);
                h = sched_fnv1a_u32(h, bo->owner_core);
                h = sched_fnv1a_u32(h, ((uint32_t)bo->space_id) |
                                       (((uint32_t)bo->is_subview) << 8));
                h = sched_fnv1a_u64(h, (uint64_t)(uintptr_t)bo->parent);
            }
        }
    } else {
        h = sched_fnv1a_u32(h, 0u);
        if (has_relocs) {
            h = sched_fnv1a_u32(h, (uint32_t)core->cached_base_valid_mask);
            for (s = 0u; s < LITENPU_NUM_BASE_REG_SPACES; ++s) {
                if ((core->cached_base_valid_mask & (uint8_t)(1u << s)) != 0u) {
                    h = sched_fnv1a_u32(h, 0x80u | s);
                    h = sched_fnv1a_u64(h, core->cached_base_addrs[s]);
                }
            }
        }
    }
    return h;
}

static uint64_t sched_ring_reuse_hash_payload(
    const litenpu_hw_tile_desc_t *src_descs,
    uint32_t                      num_descs,
    const litenpu_cmd_graph_t    *graph)
{
    uint64_t h = SCHED_FNV1A_64_OFFSET;
    uint32_t r;

    h = sched_fnv1a_u32(h, num_descs);
    if (src_descs != NULL && num_descs > 0u) {
        h = sched_fnv1a_bytes(
            h, src_descs, (size_t)num_descs * sizeof(litenpu_hw_tile_desc_t));
    }
    if (graph != NULL && graph->num_relocs > 0u && graph->relocs != NULL) {
        h = sched_fnv1a_u32(h, graph->num_relocs);
        for (r = 0u; r < graph->num_relocs; ++r) {
            const litenpu_graph_reloc_t *rel = &graph->relocs[r];
            h = sched_fnv1a_u32(h, rel->desc_index);
            h = sched_fnv1a_u32(h, ((uint32_t)rel->space_id) |
                                   (((uint32_t)rel->irq_fence) << 8));
            h = sched_fnv1a_u64(h, rel->base_delta);
        }
    } else {
        h = sched_fnv1a_u32(h, 0u);
    }
    return h;
}

static uint64_t sched_ring_reuse_compute_graph_id(
    const litenpu_hw_tile_desc_t *src_descs,
    uint32_t                      num_descs,
    const litenpu_cmd_graph_t    *graph,
    uint64_t                      plan_generation)
{
    uint64_t h = SCHED_FNV1A_64_OFFSET;

    if (graph != NULL) {
        h = sched_fnv1a_u32(h, 1u);
        h = sched_fnv1a_u64(h, plan_generation);
        h = sched_fnv1a_u64(h, (uint64_t)(uintptr_t)graph);
        h = sched_fnv1a_u32(h, graph->kernel_graph_handle);
        h = sched_fnv1a_u64(h, (uint64_t)(uintptr_t)graph->desc_bo);
        h = sched_fnv1a_u32(h, (graph->desc_bo != NULL) ? graph->desc_bo->generation : 0u);
        h = sched_fnv1a_u32(h, graph->num_descs);
        h = sched_fnv1a_u32(h, graph->num_relocs);
        h = sched_fnv1a_u32(h, graph->required_features);
        h = sched_fnv1a_u32(h, graph->used_space_mask);
    } else {
        h = sched_fnv1a_u32(h, 2u);
        h = sched_fnv1a_u64(h, plan_generation);
        h = sched_fnv1a_u64(h, (uint64_t)(uintptr_t)src_descs);
        h = sched_fnv1a_u32(h, num_descs);
    }
    return h;
}

static void sched_ring_reuse_build_key(
    const litenpu_core_state_t    *core,
    const litenpu_hw_tile_desc_t  *src_descs,
    uint32_t                       num_descs,
    const litenpu_cmd_graph_t     *graph,
    const litenpu_binding_table_t *bindings,
    uint32_t                       submit_flags,
    uint64_t                       plan_generation,
    sched_ring_reuse_key_t        *key_out)
{
    bool has_relocs = (graph != NULL && graph->num_relocs > 0u && graph->relocs != NULL);
    uint8_t set_base_mask;

    litenpu_drv_memzero(key_out, sizeof(*key_out));
    set_base_mask = sched_ring_reuse_compute_set_base_mask(core, bindings, submit_flags);
    key_out->graph_id      = sched_ring_reuse_compute_graph_id(
        src_descs, num_descs, graph, plan_generation);
    key_out->bindings_hash = sched_ring_reuse_hash_bindings(core, bindings, has_relocs);
    key_out->flags         = (submit_flags & 0xFFFFu) |
                             (((uint32_t)set_base_mask) << 16);
    key_out->reset_epoch   = core->reset_epoch;
    key_out->ring_order    = core->ring_order;
    key_out->payload_hash  = sched_ring_reuse_hash_payload(src_descs, num_descs, graph);
}

static bool sched_ring_reuse_keys_equal(
    const sched_ring_reuse_key_t *a,
    const sched_ring_reuse_key_t *b)
{
    if (a == NULL || b == NULL) {
        return false;
    }
    return (a->graph_id      == b->graph_id &&
            a->bindings_hash == b->bindings_hash &&
            a->flags         == b->flags &&
            a->reset_epoch   == b->reset_epoch &&
            a->ring_order    == b->ring_order &&
            a->payload_hash  == b->payload_hash);
}

static bool sched_ring_reuse_can_reuse(
    const litenpu_core_state_t          *core,
    const sched_ring_reuse_core_entry_t *entry,
    const sched_ring_reuse_key_t        *key,
    uint32_t                             start_wptr)
{
    uint32_t advance_since_cache;
    bool hw_rptr_passed;
    bool fence_retired;

    if (core == NULL || entry == NULL || key == NULL || entry->valid == 0u) {
        return false;
    }
    if (!sched_ring_reuse_keys_equal(&entry->key, key)) {
        return false;
    }
    if (entry->cached_emit_count == 0u ||
        entry->cached_emit_count >= core->ring_size) {
        return false;
    }
    if (entry->cached_ring_host != core->ring_host ||
        entry->cached_ring_dev_addr != core->ring_dev_addr) {
        return false;
    }

    /*
     * CRITICAL SAFETY INVARIANT: never reuse or overwrite an unconsumed ring slot.
     * Both hardware `rptr` and retired `completed_seq` must have passed the cached
     * submission, target destination slots `[start_wptr, start_wptr + emit_count)`
     * must be free, and the cached source slots must remain intact in `ring_host`.
     */
    hw_rptr_passed = (((int32_t)(core->hw_rptr - entry->cached_end_wptr)) >= 0);
    fence_retired  = sched_seq_reached(core->hw_completed_seq, entry->cached_target_seq);
    if (!hw_rptr_passed || !fence_retired) {
        return false;
    }
    if (sched_core_ring_free_slots(core) < entry->cached_emit_count) {
        return false;
    }
    advance_since_cache = start_wptr - entry->cached_start_wptr;
    if (advance_since_cache < entry->cached_emit_count ||
        advance_since_cache > core->ring_size) {
        return false;
    }
    return true;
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
    litenpu_hw_tile_desc_t        *out_desc,
    uint32_t                      *relocs_applied_out)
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

                if (!lp_reloc_binding_space_set_base_valid((uint32_t)sp)) {
                    return LITENPU_ERR_INVALID_ARG;
                }
                bit = sched_space_bit(sp);
                if (bindings != NULL && (bindings->valid_mask & bit) != 0u) {
                    base_root = bindings->base_addrs[sp];
                } else if ((core->cached_base_valid_mask & bit) != 0u) {
                    base_root = core->cached_base_addrs[sp];
                } else if (sp == (uint8_t)LP_HWD_SPACE_RAW) {
                    base_root = 0ULL;
                } else {
                    return LITENPU_ERR_INVALID_ARG;
                }

                if (lp_reloc_binding_resolve_value(
                        (uint8_t)LP_RELOC_WIDTH_64,
                        (uint8_t)LP_RELOC_KIND_BASE_PLUS_OFFSET,
                        base_root, rel->base_delta, 0, &relocated_base) !=
                    LP_RELOC_BINDING_OK) {
                    return LITENPU_ERR_BOUNDS;
                }
                if (!lp_reloc_binding_addr_fits(
                        relocated_base, 0ULL, core->caps.phys_addr_bits)) {
                    return LITENPU_ERR_BOUNDS;
                }

                lp_reloc_binding_emit_set_base(
                    (uint32_t *)(void *)out_desc,
                    sp,
                    relocated_base,
                    rel->irq_fence != 0u ? 1u : 0u
                );
                if (relocs_applied_out != NULL) {
                    *relocs_applied_out += 1u;
                }
            }
        }
    }

    return LITENPU_OK;
}

/*
 * Emit `OP_SET_BASE` bindings + payload descriptors + trailing `IRQ_FENCE` barrier directly
 * into `core->ring_host`, sync memory, update `job_slot`, and ring the `REG_CMDQ_WPTR` doorbell.
 * Guarantees `REG_CMDQ_COMPLETED_SEQ` advances by EXACTLY 1 per job.
 *
 * When a previous identical submission's prebaked ring slice is still intact in `core->ring_host`,
 * all 6 cache-key fields match, and every slot in the cached/target range is consumed, reuses the
 * prebaked descriptors directly without re-running `OP_SET_BASE`/reloc emission, while ALWAYS
 * completing `sched_sync_ring_range_locked()` BEFORE writing the hardware doorbell.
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
    sched_ring_reuse_dev_slot_t *rslot = sched_ring_reuse_slot_get(dev, true, false);
    sched_ring_reuse_core_entry_t *centry =
        (rslot != NULL && core_id < (uint32_t)LITENPU_MAX_CORES)
            ? &rslot->cores[core_id]
            : NULL;
    sched_ring_reuse_key_t key;
    uint64_t plan_gen = (graph != NULL && graph->desc_bo != NULL)
        ? (uint64_t)graph->desc_bo->generation
        : 0ULL;
    uint32_t start_wptr = core->sw_wptr;
    uint32_t cur_wptr   = start_wptr;
    bool need_nop_fence = sched_needs_trailing_nop_fence(src_descs, num_descs);
    bool keep_bases     = ((submit_flags & LITENPU_SUBMIT_FLAG_KEEP_BASES) != 0u);
    uint32_t emit_count = 0u;
    uint32_t relocs_applied = 0u;
    bool reused = false;
    uint32_t s;
    uint32_t i;
    int rc;

    sched_ring_reuse_build_key(
        core, src_descs, num_descs, graph, bindings, submit_flags, plan_gen, &key);

    if (centry != NULL &&
        sched_ring_reuse_can_reuse(core, centry, &key, start_wptr)) {
        uint32_t src_base_slot = centry->cached_start_wptr & core->ring_mask;
        uint32_t dst_base_slot = start_wptr & core->ring_mask;

        emit_count = centry->cached_emit_count;
        cur_wptr   = start_wptr + emit_count;

        /* Copy forward into `[start_wptr, cur_wptr)` unless ring wrapped onto exact same slots. */
        if (src_base_slot != dst_base_slot) {
            for (i = 0u; i < emit_count; ++i) {
                uint32_t src_slot = (centry->cached_start_wptr + i) & core->ring_mask;
                uint32_t dst_slot = (start_wptr + i) & core->ring_mask;
                litenpu_drv_memcpy(
                    &core->ring_host[dst_slot],
                    &core->ring_host[src_slot],
                    sizeof(litenpu_hw_tile_desc_t)
                );
            }
        }
        reused = true;
    } else {
        /* 1. Emit `OP_SET_BASE` descriptors for bound/changed `bindings` (with `IRQ_FENCE = 0`). */
        if ((bindings == NULL ||
             (bindings->valid_mask & sched_space_bit(LP_HWD_SPACE_RAW)) == 0u) &&
            (core->cached_base_valid_mask & sched_space_bit(LP_HWD_SPACE_RAW)) != 0u &&
            (!keep_bases || core->cached_base_addrs[0] != 0ULL)) {
            litenpu_hw_tile_desc_t *dst = &core->ring_host[cur_wptr & core->ring_mask];
            lp_reloc_binding_emit_set_base((uint32_t *)(void *)dst,
                                           (uint8_t)LP_HWD_SPACE_RAW, 0ULL, 0u);
            core->cached_base_addrs[0]   = 0ULL;
            core->cached_base_valid_mask = (uint8_t)(core->cached_base_valid_mask |
                                                     sched_space_bit(LP_HWD_SPACE_RAW));
            cur_wptr += 1u;
        }

        if (bindings != NULL) {
            for (s = 0u; s < LITENPU_NUM_BASE_REG_SPACES; ++s) {
                uint8_t bit = (uint8_t)(1u << s);
                if ((bindings->valid_mask & bit) != 0u) {
                    if (!keep_bases ||
                        (core->cached_base_valid_mask & bit) == 0u ||
                        core->cached_base_addrs[s] != bindings->base_addrs[s]) {
                        litenpu_hw_tile_desc_t *dst = &core->ring_host[cur_wptr & core->ring_mask];
                        lp_reloc_binding_emit_set_base(
                            (uint32_t *)(void *)dst, (uint8_t)s,
                            bindings->base_addrs[s], 0u);
                        core->cached_base_addrs[s]   = bindings->base_addrs[s];
                        core->cached_base_valid_mask = (uint8_t)(core->cached_base_valid_mask | bit);
                        cur_wptr += 1u;
                    }
                }
            }
        }

        /* 2. Emit payload descriptors (patching relocs on copy & enforcing single trailing fence). */
        for (i = 0u; i < num_descs; ++i) {
            litenpu_hw_tile_desc_t *dst = &core->ring_host[cur_wptr & core->ring_mask];
            bool is_final_fence_carrier = (!need_nop_fence && (i == (num_descs - 1u)));

            rc = sched_prepare_payload_desc(
                core, src_descs, i, graph, bindings, dst, &relocs_applied);
            if (rc != LITENPU_OK) {
                /* Roll back base cache validity & reuse cache conservatively on reloc failure. */
                core->cached_base_valid_mask = 0u;
                if (centry != NULL) {
                    centry->valid = 0u;
                }
                return rc;
            }

            /* Re-evaluate if a relocation turned the final descriptor into `OP_SET_BASE`. */
            if (i == (num_descs - 1u) &&
                sched_desc_opcode(dst) == (uint8_t)LP_HWD_DESC_OPCODE_OP_SET_BASE) {
                need_nop_fence         = true;
                is_final_fence_carrier = false;
            }

            sched_desc_set_irq_fence(dst, is_final_fence_carrier);

            sched_track_inline_set_base(core, dst);
            cur_wptr += 1u;
        }

        /* 3. Append trailing `OP_NOP_FENCE` if `num_descs == 0` or final descriptor was `OP_SET_BASE`. */
        if (need_nop_fence) {
            litenpu_hw_tile_desc_t *dst = &core->ring_host[cur_wptr & core->ring_mask];
            sched_desc_make_nop_fence(dst, true);
            cur_wptr += 1u;
        }

        emit_count = cur_wptr - start_wptr;
    }

    /* 4. Sync modified/reused ring slice(s) to device strictly BEFORE writing `REG_CMDQ_WPTR`. */
    rc = sched_sync_ring_range_locked(dev, core, start_wptr, emit_count);
    if (rc != LITENPU_OK) {
        core->cached_base_valid_mask = 0u;
        if (centry != NULL) {
            centry->valid = 0u;
        }
        return rc;
    }

    if (reused && centry != NULL) {
        for (s = 0u; s < LITENPU_NUM_BASE_REG_SPACES; ++s) {
            core->cached_base_addrs[s] = centry->cached_post_base_addrs[s];
        }
        core->cached_base_valid_mask = centry->cached_post_base_valid_mask;
    }

    core->sw_wptr          = cur_wptr;
    core->next_fence_seq  += 1u;

    slot->start_wptr       = start_wptr;
    slot->end_wptr         = cur_wptr;
    slot->target_seq       = core->next_fence_seq;
    slot->reserved[0]      = LITENPU_JOB_SLOT_DISPATCHED;

    core->stats.submitted_descs += (uint64_t)emit_count;
    sched_update_inflight_locked(core);

    if (rslot != NULL) {
        uint64_t sync_bytes = (uint64_t)emit_count * (uint64_t)LP_HWD_BYTES;

        rslot->counters.ring_h2c_bytes += sync_bytes;
        rslot->counters.staging_bytes  += sync_bytes;
        if (reused) {
            rslot->counters.ring_desc_reused   += (uint64_t)emit_count;
            rslot->counters.staging_reuse_hits += 1ULL;
            centry->cached_start_wptr           = start_wptr;
            centry->cached_end_wptr             = cur_wptr;
            centry->cached_target_seq           = core->next_fence_seq;
        } else {
            rslot->counters.ring_rebuilds       += 1ULL;
            rslot->counters.ring_relocs_applied += (uint64_t)relocs_applied;
            if (centry != NULL) {
                centry->key                         = key;
                centry->cached_ring_host            = core->ring_host;
                centry->cached_ring_dev_addr        = core->ring_dev_addr;
                centry->cached_start_wptr           = start_wptr;
                centry->cached_end_wptr             = cur_wptr;
                centry->cached_emit_count           = emit_count;
                centry->cached_target_seq           = core->next_fence_seq;
                centry->cached_post_base_valid_mask = core->cached_base_valid_mask;
                for (s = 0u; s < LITENPU_NUM_BASE_REG_SPACES; ++s) {
                    centry->cached_post_base_addrs[s] = core->cached_base_addrs[s];
                }
                centry->valid = 1u;
            }
        }
    }

    /* 5. Ring hardware `REG_CMDQ_WPTR` doorbell (step-by-1 when `SINGLE_TILE` debug flag is set). */
    if ((submit_flags & LITENPU_SUBMIT_FLAG_SINGLE_TILE) != 0u) {
        uint32_t step;
        for (step = 1u; step <= emit_count; ++step) {
            dev->ops->reg_write32(dev->bctx, core_id, LITENPU_REG_CMDQ_WPTR, start_wptr + step);
        }
    } else {
        dev->ops->reg_write32(dev->bctx, core_id, LITENPU_REG_CMDQ_WPTR, cur_wptr);
    }
    if (rslot != NULL) {
        litenpu_drv_spin_lock(&g_sched_ring_reuse_spin);
        rslot->sync_stats.ring_submits += 1ULL;
        litenpu_drv_spin_unlock(&g_sched_ring_reuse_spin);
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
    uint32_t chunk_relocs = 0u;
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
        lp_reloc_binding_emit_set_base((uint32_t *)(void *)dst,
                                       (uint8_t)LP_HWD_SPACE_RAW, 0ULL, 0u);
        core->cached_base_addrs[0]     = 0ULL;
        core->cached_base_valid_mask   = (uint8_t)(core->cached_base_valid_mask |
                                                     sched_space_bit(LP_HWD_SPACE_RAW));
        core->stream_base_restore_raw0 = false;
        last_dst = dst;
        cur_wptr += 1u;
        emitted  += 1u;
    }

    for (s = 0u; s < LITENPU_NUM_BASE_REG_SPACES && emitted < free_slots; ++s) {
        uint8_t bit = (uint8_t)(1u << s);
        if ((core->stream_base_pending_mask & bit) != 0u) {
            litenpu_hw_tile_desc_t *dst = &core->ring_host[cur_wptr & core->ring_mask];
            litenpu_dev_addr_t baddr = core->stream_bindings.base_addrs[s];
            lp_reloc_binding_emit_set_base((uint32_t *)(void *)dst,
                                           (uint8_t)s, baddr, 0u);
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
                dst,
                &chunk_relocs
            );
            if (rc != LITENPU_OK) {
                core->cached_base_valid_mask = 0u;
                return rc;
            }
        }

        if (idx == (core->stream_num_descs - 1u) &&
            sched_desc_opcode(dst) == (uint8_t)LP_HWD_DESC_OPCODE_OP_SET_BASE) {
            core->stream_need_nop_fence = true;
        }

        sched_desc_set_irq_fence(dst, false);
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
        sched_desc_make_nop_fence(dst, true);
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
        sched_ring_reuse_dev_slot_t *rslot = sched_ring_reuse_slot_get(dev, false, false);

        sched_desc_set_irq_fence(last_dst, true);
        sched_ring_reuse_invalidate_core_locked(dev, core_id);

        rc = sched_sync_ring_range_locked(dev, core, start_wptr, emitted);
        if (rc != LITENPU_OK) {
            core->cached_base_valid_mask = 0u;
            return rc;
        }

        core->sw_wptr               = cur_wptr;
        core->next_fence_seq       += 1u;
        core->stats.submitted_descs += (uint64_t)emitted;
        sched_update_inflight_locked(core);
        if (rslot != NULL) {
            uint64_t sync_bytes = (uint64_t)emitted * (uint64_t)LP_HWD_BYTES;
            rslot->counters.ring_rebuilds       += 1ULL;
            rslot->counters.ring_relocs_applied += (uint64_t)chunk_relocs;
            rslot->counters.ring_h2c_bytes      += sync_bytes;
            rslot->counters.staging_bytes       += sync_bytes;
        }

        if ((core->stream_submit_flags & LITENPU_SUBMIT_FLAG_SINGLE_TILE) != 0u) {
            uint32_t step;
            for (step = 1u; step <= emitted; ++step) {
                dev->ops->reg_write32(dev->bctx, core_id, LITENPU_REG_CMDQ_WPTR, start_wptr + step);
            }
        } else {
            dev->ops->reg_write32(dev->bctx, core_id, LITENPU_REG_CMDQ_WPTR, cur_wptr);
        }
        if (rslot != NULL) {
            litenpu_drv_spin_lock(&g_sched_ring_reuse_spin);
            rslot->sync_stats.ring_submits += 1ULL;
            litenpu_drv_spin_unlock(&g_sched_ring_reuse_spin);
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
            rc = sched_prepare_payload_desc(
                core, src_descs, i, graph, bindings, &owned[i], NULL);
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
            (bindings == NULL ||
             (bindings->valid_mask & sched_space_bit(LP_HWD_SPACE_RAW)) == 0u) &&
            (core->cached_base_valid_mask & sched_space_bit(LP_HWD_SPACE_RAW)) != 0u &&
            (!keep_bases || core->cached_base_addrs[0] != 0ULL);

        core->stream_base_pending_mask = 0u;
        if (bindings != NULL) {
            for (s = 0u; s < LITENPU_NUM_BASE_REG_SPACES; ++s) {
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
        int32_t oldest_q = -1;
        uint8_t best_prio = 0u;
        uint64_t best_job_id = ~(uint64_t)0ULL;
        uint64_t oldest_job_id = ~(uint64_t)0ULL;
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
        uint32_t djob_slot_idx;
        litenpu_sched_job_slot_t *slot;
        int rc;

        /*
         * Pick queued job for `core_id`: `HIGH > NORMAL > LOW`, equal priority FIFO by `job_id`.
         * Bounded aging promotes the oldest queued job once it has been skipped
         * `LITENPU_SCHED_DEFERRED_AGING_THRESHOLD` times (anti-starvation, ADR-0013 §3.3).
         */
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
            if (oldest_q < 0 || cand->job_id < oldest_job_id) {
                oldest_q      = (int32_t)i;
                oldest_job_id = cand->job_id;
            }
        }

        if (best_q < 0) {
            break;
        }
        if (oldest_q >= 0 && oldest_q != best_q &&
            dev->deferred_queue[(uint32_t)oldest_q].aging_skips >=
                (uint8_t)LITENPU_SCHED_DEFERRED_AGING_THRESHOLD) {
            best_q = oldest_q;
        }

        djob   = &dev->deferred_queue[(uint32_t)best_q];
        djob_slot_idx = djob->job_slot_idx;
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

        slot = sched_find_job_slot_locked(dev, djob->job_id, djob_slot_idx + 1u);
        if (slot == NULL) {
            if (core->queued_descs >= djob->desc_count) {
                core->queued_descs -= djob->desc_count;
            } else {
                core->queued_descs = 0u;
            }
            sched_deferred_remove_at_locked(dev, (uint32_t)best_q);
            continue;
        }

        /* Selection is committed: count this skipped turn against every other queued job. */
        for (i = 0u; i < dev->deferred_queue_cap; ++i) {
            litenpu_deferred_job_t *other = &dev->deferred_queue[i];
            if ((int32_t)i == best_q) {
                continue;
            }
            if (other->in_use == 1u && other->core_id == core_id &&
                other->aging_skips < (uint8_t)LITENPU_SCHED_DEFERRED_AGING_THRESHOLD) {
                other->aging_skips += 1u;
            }
        }

        if (needed_slots > max_ring_usable) {
            litenpu_hw_tile_desc_t *owned_copy = djob->dyn_descs;
            uint32_t dcnt = djob->desc_count;
            int32_t pinned_q = -1;

            if (owned_copy != NULL) {
                djob->dyn_descs = NULL; /* Transfer ownership to `core->stream_descs_owned`. */
                rc = sched_start_streaming_locked(
                    dev, core_id, owned_copy, dcnt, NULL, bt, submit_flags,
                    owned_copy, -1, slot, djob_slot_idx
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
                    NULL, pinned_q, slot, djob_slot_idx
                );
                if (rc != LITENPU_OK) {
                    sched_deferred_remove_at_locked(dev, (uint32_t)best_q);
                }
            }

            if (rc != LITENPU_OK) {
                sched_retire_slot_locked(dev, core, slot, djob_slot_idx, (int32_t)rc);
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
            sched_retire_slot_locked(dev, core, slot, djob_slot_idx, (int32_t)rc);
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

    if (dev->job_slot_cap <= (uint32_t)LITENPU_JOB_ACTIVE_BITMAP_SLOTS) {
        i = litenpu_sched_active_bit_next(dev, 0u);
        while (i < dev->job_slot_cap) {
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
            i = litenpu_sched_active_bit_next(dev, i + 1u);
        }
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
int sched_refresh_core_locked(litenpu_device_t *dev, uint32_t core_id)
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
    bool has_fault;

    status     = rd(bctx, core_id, LITENPU_REG_STATUS);
    irq_status = rd(bctx, core_id, LITENPU_REG_IRQ_STATUS);
    if ((irq_status & LITENPU_IRQ_ALL_MASK) != 0u) {
        wr(bctx, core_id, LITENPU_REG_IRQ_STATUS, irq_status & LITENPU_IRQ_ALL_MASK);
    }

    cmdq_status = rd(bctx, core_id, LITENPU_REG_CMDQ_STATUS);
    hw_rptr     = rd(bctx, core_id, LITENPU_REG_CMDQ_RPTR);
    hw_seq      = rd(bctx, core_id, LITENPU_REG_CMDQ_COMPLETED_SEQ);

    core->hw_rptr                = hw_rptr;
    core->hw_completed_seq       = hw_seq;
    core->stats.last_cmdq_status = cmdq_status;
    sched_update_inflight_locked(core);

    {
        bool progress_updated = false;
        if (hw_rptr != core->wd_last_rptr) {
            /*
             * Refresh the PERF watchdog baseline together with RPTR on actual
             * ring progress only; steady-state polls keep the reduced CSR set.
             */
            uint32_t perf_cyc = rd(bctx, core_id, LITENPU_REG_PERF_CYCLES);
            core->wd_last_rptr        = hw_rptr;
            core->wd_last_perf_cyc    = perf_cyc;
            core->wd_last_progress_us = dev->ops->now_us(bctx);
            progress_updated          = true;
        } else if (core->active_jobs == 0u) {
            core->wd_last_progress_us = dev->ops->now_us(bctx);
            progress_updated          = true;
        }

        /* First retire any earlier jobs whose `IRQ_FENCE` completed prior to any subsequent fault. */
        sched_retire_completed_slots_locked(dev, core_id, hw_seq);
        if (core->active_jobs == 0u && !progress_updated) {
            core->wd_last_progress_us = dev->ops->now_us(bctx);
        }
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
        core->hw_rptr          = hw_rptr;
        core->hw_completed_seq = hw_seq;
        sched_update_inflight_locked(core);
        if (hw_rptr != core->wd_last_rptr) {
            uint32_t perf_cyc = rd(bctx, core_id, LITENPU_REG_PERF_CYCLES);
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
        core->hw_rptr          = hw_rptr;
        core->hw_completed_seq = hw_seq;
        sched_update_inflight_locked(core);
        if (hw_rptr != core->wd_last_rptr) {
            uint32_t perf_cyc = rd(bctx, core_id, LITENPU_REG_PERF_CYCLES);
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

    (void)sched_ring_reuse_slot_get(dev, true, true);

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
        ring_bytes = (uint64_t)ring_size * (uint64_t)LP_HWD_BYTES;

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

    sched_ring_reuse_slot_release(dev);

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

    /* Release every pending job's BO pins and clear all pin sets (no orphan pins on close). */
    if (dev->job_slots != NULL) {
        uint32_t si;
        if (dev->job_slot_cap <= (uint32_t)LITENPU_JOB_ACTIVE_BITMAP_SLOTS) {
            si = litenpu_sched_active_bit_next(dev, 0u);
            while (si < dev->job_slot_cap) {
                litenpu_sched_job_slot_t *slot = &dev->job_slots[si];
                if (slot->in_use != 0u && slot->status_rc == LITENPU_POLL_PENDING) {
                    sched_release_slot_pin_set_locked(dev, slot);
                }
                si = litenpu_sched_active_bit_next(dev, si + 1u);
            }
        } else {
            for (si = 0u; si < dev->job_slot_cap; ++si) {
                litenpu_sched_job_slot_t *slot = &dev->job_slots[si];
                if (slot->in_use != 0u && slot->status_rc == LITENPU_POLL_PENDING) {
                    sched_release_slot_pin_set_locked(dev, slot);
                }
            }
        }
    }
    litenpu_drv_memzero(dev->job_active_bitmap, sizeof(dev->job_active_bitmap));
    {
        uint32_t ps;
        for (ps = 0u; ps < (uint32_t)LITENPU_SCHED_PIN_SETS; ++ps) {
            bool set_in_use =
                ((dev->pin_set_free_bitmap[ps >> 5] &
                  (1u << (ps & 31u))) == 0u);
            uint32_t s;

            for (s = 0u; s < (uint32_t)LITENPU_NUM_BINDABLE_SPACES; ++s) {
                if (dev->pin_set_refs[ps][s] != NULL) {
                    set_in_use = true;
                    break;
                }
            }
            if (set_in_use) {
                sched_pin_set_release_locked(dev, (int32_t)ps);
            }
        }
    }
}

/* Reclaim safe per-core ONCHIP allocations after work retirement (caller holds dev lock).
 * Uses the explicit BO ownership/state machine: live workspace `ACTIVE` reservations are
 * preserved across core reset; only unpinned manual allocations and workspace BOs detached
 * to `RELEASED`/`ABANDONED` are reclaimed, then the per-core bump high-water is rebuilt. */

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
        bool use_bitmap = (dev->job_slot_cap <= (uint32_t)LITENPU_JOB_ACTIVE_BITMAP_SLOTS);
        i = use_bitmap ? litenpu_sched_active_bit_next(dev, 0u) : 0u;
        while (i < dev->job_slot_cap) {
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
            if (use_bitmap) {
                i = litenpu_sched_active_bit_next(dev, i + 1u);
            } else {
                i += 1u;
            }
        }

        /* Fallback: if `fault_wptr` was masked or outside range, pick oldest dispatched/streaming slot. */
        if (primary_slot_idx < 0) {
            uint64_t oldest_id = ~(uint64_t)0ULL;
            i = use_bitmap ? litenpu_sched_active_bit_next(dev, 0u) : 0u;
            while (i < dev->job_slot_cap) {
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
                if (use_bitmap) {
                    i = litenpu_sched_active_bit_next(dev, i + 1u);
                } else {
                    i += 1u;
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
        bool kernel_owned = (litenpu_get_kernel_backend_ops(dev->ops) != NULL);
        bool use_bitmap = (dev->job_slot_cap <= (uint32_t)LITENPU_JOB_ACTIVE_BITMAP_SLOTS);
        i = use_bitmap ? litenpu_sched_active_bit_next(dev, 0u) : 0u;
        while (i < dev->job_slot_cap) {
            litenpu_sched_job_slot_t *slot = &dev->job_slots[i];
            if (slot->in_use != 0u &&
                slot->core_id == core_id &&
                slot->status_rc == LITENPU_POLL_PENDING) {
                int32_t slot_err = (!has_fault_wptr || (int32_t)i == primary_slot_idx)
                    ? eff_err
                    : LITENPU_ERR_CORE_RESET;
                sched_retire_slot_locked(dev, core, slot, i, slot_err);
                if (kernel_owned) {
                    /* Kernel fence entries own client-visible results; recycle slots promptly. */
                    sched_observe_slot_locked(dev, slot);
                }
            }
            if (use_bitmap) {
                i = litenpu_sched_active_bit_next(dev, i + 1u);
            } else {
                i += 1u;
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

    /* Reclaim safe ONCHIP state (preserves live workspace allocations; unpinned manual
     * and detached RELEASED/ABANDONED workspace BOs are reclaimed) and rebuild bump. */
    (void)litenpu_onchip_reclaim_core_locked(dev, core_id, false);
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

static uint32_t sched_count_active_cores_locked(
    const litenpu_device_t *dev)
{
    uint32_t i;
    uint32_t active = 0u;

    for (i = 0u; i < dev->num_cores; ++i) {
        if (sched_core_is_active_locked(dev, i)) {
            active += 1u;
        }
    }
    return active;
}

static void sched_refresh_all_cores_locked(litenpu_device_t *dev)
{
    uint32_t i;

    for (i = 0u; i < dev->num_cores; ++i) {
        (void)sched_refresh_core_locked(dev, i);
    }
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
    bool cap_enabled = (dev->max_inflight_dma_cores > 0u);
    bool cap_active = false;
    bool any_compat = false;

    if (preferred_core != LITENPU_CORE_ANY) {
        if (preferred_core >= dev->num_cores) {
            return LITENPU_ERR_INVALID_ARG;
        }
        if ((dev->cores[preferred_core].caps.feature_mask & required_features) != required_features) {
            return LITENPU_ERR_HW_CAPS_MISMATCH;
        }
        if (cap_enabled) {
            sched_refresh_all_cores_locked(dev);
            active_cores = sched_count_active_cores_locked(dev);
            if (!sched_core_is_active_locked(dev, preferred_core) &&
                active_cores >= dev->max_inflight_dma_cores) {
                /* Deterministic backpressure: cannot activate an extra core beyond the cap. */
                return LITENPU_ERR_BUSY;
            }
        } else {
            (void)sched_refresh_core_locked(dev, preferred_core);
        }
        *core_out = preferred_core;
        return LITENPU_OK;
    }

    for (i = 0u; i < dev->num_cores; ++i) {
        if ((dev->cores[i].caps.feature_mask & required_features) == required_features) {
            any_compat = true;
            break;
        }
    }

    if (cap_enabled) {
        sched_refresh_all_cores_locked(dev);
        active_cores = sched_count_active_cores_locked(dev);
        if (active_cores >= dev->max_inflight_dma_cores) {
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

        if (cap_enabled) {
            if (cap_active && !sched_core_is_active_locked(dev, c)) {
                continue;
            }
        } else {
            (void)sched_refresh_core_locked(dev, c);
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
        if (!any_compat) {
            return LITENPU_ERR_HW_CAPS_MISMATCH;
        }
        if (cap_enabled && cap_active) {
            /* Cap reached and no already-active core supports the required features. */
            return LITENPU_ERR_BUSY;
        }
        return LITENPU_ERR_HW_CAPS_MISMATCH;
    }

    dev->rr_cursor = ((uint32_t)best_core + 1u) % dev->num_cores;
    *core_out      = (uint32_t)best_core;
    return LITENPU_OK;
}

/* Validate binding table ownership/ONCHIP affinity before core selection (caller holds dev lock). */
static int sched_validate_bindings_locked(
    litenpu_device_t               *dev,
    const litenpu_binding_table_t  *bindings,
    bool                           *has_onchip_out,
    uint32_t                       *onchip_core_out,
    litenpu_bo_t                  **uniq_out,
    uint32_t                       *n_uniq_out)
{
    uint32_t s;
    uint32_t n_uniq = 0u;
    bool     has_onchip = false;
    uint32_t onchip_core = 0u;

    if (has_onchip_out != NULL) {
        *has_onchip_out = false;
    }
    if (onchip_core_out != NULL) {
        *onchip_core_out = 0u;
    }
    if (n_uniq_out != NULL) {
        *n_uniq_out = 0u;
    }
    if (bindings == NULL) {
        return LITENPU_OK;
    }
    for (s = 0u; s < LITENPU_NUM_BINDABLE_SPACES; ++s) {
        uint8_t       bit   = (uint8_t)(1u << s);
        bool          bound = ((bindings->valid_mask & bit) != 0u);
        litenpu_bo_t *bo    = bindings->bo_refs[s];

        if (!bound) {
            if (bo != NULL) {
                return LITENPU_ERR_INVALID_ARG;
            }
            continue;
        }
        if (s == (uint32_t)LP_HWD_SPACE_ONCHIP) {
            uint64_t start;
            uint64_t size;
            uint64_t cap;
            if (bo == NULL) {
                return LITENPU_ERR_INVALID_ARG;
            }
            if (bo->space_id != (uint8_t)LP_HWD_SPACE_ONCHIP ||
                bo->partition != (uint8_t)LITENPU_BO_ONCHIP ||
                bo->onchip_state != (uint8_t)LITENPU_ONCHIP_STATE_ACTIVE) {
                return LITENPU_ERR_INVALID_ARG;
            }
            if (bo->in_use == 0u || bo->generation == 0u ||
                bindings->onchip_generation != bo->generation ||
                !sched_bo_owned_locked(dev, bo)) {
                return LITENPU_ERR_INVALID_ARG;
            }
            if (bo->is_subview != 0u &&
                (bo->parent == NULL || !sched_bo_owned_locked(dev, bo->parent) ||
                 bo->parent->in_use == 0u)) {
                return LITENPU_ERR_INVALID_ARG;
            }
            if (bo->owner_core >= dev->num_cores) {
                return LITENPU_ERR_INVALID_ARG;
            }
            if (has_onchip && bo->owner_core != onchip_core) {
                /* Cross-core on-chip sharing is forbidden. */
                return LITENPU_ERR_INVALID_ARG;
            }
            start = bo->dev_addr;
            size  = bo->size_bytes;
            cap   = dev->cores[bo->owner_core].caps.onchip_bytes;
            if (start > cap || size > (cap - start)) {
                return LITENPU_ERR_BOUNDS;
            }
            has_onchip  = true;
            onchip_core = bo->owner_core;
        } else if (bo != NULL) {
            if (bo->space_id == (uint8_t)LP_HWD_SPACE_ONCHIP) {
                return LITENPU_ERR_INVALID_ARG;
            }
            if (bo->in_use == 0u || !sched_bo_owned_locked(dev, bo)) {
                return LITENPU_ERR_INVALID_ARG;
            }
            if (bo->is_subview != 0u &&
                (bo->parent == NULL || !sched_bo_owned_locked(dev, bo->parent) ||
                 bo->parent->in_use == 0u)) {
                return LITENPU_ERR_INVALID_ARG;
            }
        } else {
            continue;
        }

        /* Gather unique BOs once during validation; submit pins them without rescanning. */
        if (bo != NULL && uniq_out != NULL) {
            uint32_t j;
            for (j = 0u; j < n_uniq; ++j) {
                if (uniq_out[j] == bo) {
                    break;
                }
            }
            if (j == n_uniq) {
                uniq_out[n_uniq] = bo;
                n_uniq += 1u;
            }
        }
    }
    if (has_onchip_out != NULL) {
        *has_onchip_out = has_onchip;
    }
    if (onchip_core_out != NULL) {
        *onchip_core_out = onchip_core;
    }
    if (n_uniq_out != NULL) {
        *n_uniq_out = n_uniq;
    }
    return LITENPU_OK;
}

int litenpu_sched_validate_binding_table(
    litenpu_device_t              *dev,
    const litenpu_binding_table_t *bindings)
{
    litenpu_bo_t *uniq[LITENPU_NUM_BINDABLE_SPACES];
    bool          has_onchip = false;
    uint32_t      onchip_core = 0u;
    uint32_t      n_uniq = 0u;
    int           rc;

    if (dev == NULL || bindings == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    litenpu_dev_lock(dev);
    rc = sched_validate_bindings_locked(dev, bindings, &has_onchip,
                                        &onchip_core, uniq, &n_uniq);
    litenpu_dev_unlock(dev);
    return rc;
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
                    core, src_descs, i, graph, bindings, &dyn_descs[i], NULL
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
                    &dev->deferred_descs[desc_off + i],
                    NULL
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
    litenpu_bo_t *pin_uniq[LITENPU_NUM_BINDABLE_SPACES];
    uint32_t pin_n_uniq = 0u;
    int32_t pin_set_idx = -1;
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

    litenpu_dev_lock(dev);

    {
        bool     has_onchip = false;
        uint32_t onchip_core = 0u;
        rc = sched_validate_bindings_locked(dev, bindings, &has_onchip, &onchip_core,
                                            pin_uniq, &pin_n_uniq);
        if (rc != LITENPU_OK) {
            litenpu_dev_unlock(dev);
            return rc;
        }
        if (has_onchip) {
            if (eff_opts.preferred_core != LITENPU_CORE_ANY &&
                eff_opts.preferred_core != onchip_core) {
                /* ONCHIP workspace/BOs are affinity-bound to their owner core; no migration. */
                litenpu_dev_unlock(dev);
                return LITENPU_ERR_INVALID_ARG;
            }
            if (eff_opts.preferred_core == LITENPU_CORE_ANY) {
                eff_opts.preferred_core = onchip_core;
            }
        }
    }

    rc = sched_select_core_locked(dev, eff_opts.preferred_core, req_features, &core_id);
    if (rc != LITENPU_OK) {
        litenpu_dev_unlock(dev);
        return rc;
    }

    if (bindings != NULL &&
        (bindings->valid_mask & sched_space_bit(LP_HWD_SPACE_ONCHIP)) != 0u &&
        bindings->bo_refs[LP_HWD_SPACE_ONCHIP] != NULL &&
        bindings->bo_refs[LP_HWD_SPACE_ONCHIP]->owner_core != core_id) {
        litenpu_dev_unlock(dev);
        return LITENPU_ERR_INVALID_ARG;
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

    /* Validate physical address range of bound base addresses on selected `core_id`.
     * ONCHIP (space 7) was range-validated against its owner core's on-chip capacity. */
    if (bindings != NULL) {
        uint32_t s;
        for (s = 0u; s < LITENPU_NUM_BASE_REG_SPACES; ++s) {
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

    /*
     * Pin already-validated unique BO refs before committing any job-slot mutation. On any
     * subsequent allocation/emit failure, rollback releases the pin set and frees the slot.
     */
    rc = sched_acquire_pin_set_uniq_locked(dev, pin_uniq, pin_n_uniq, &pin_set_idx);
    if (rc != LITENPU_OK) {
        litenpu_dev_unlock(dev);
        return rc;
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
            sched_pin_set_release_locked(dev, pin_set_idx);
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
    litenpu_job_slot_set_pin_set(slot, pin_set_idx);
    litenpu_sched_active_bit_set(dev, slot_idx);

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
            sched_release_slot_pin_set_locked(dev, slot);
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
            sched_release_slot_pin_set_locked(dev, slot);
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
            sched_release_slot_pin_set_locked(dev, slot);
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
            /* Submission returns the error directly (no fence handed out): recycle the slot. */
            sched_observe_slot_locked(dev, slot);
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

/* Public Job Submission & Kernel Backend Dispatch APIs ----------------------------------------- */

bool litenpu_sched_is_kernel_backend(const litenpu_device_t *dev)
{
    if (dev == NULL || dev->ops == NULL) {
        return false;
    }
    return litenpu_get_kernel_backend_ops(dev->ops) != NULL;
}

bool litenpu_sched_kernel_batch_supported(const litenpu_device_t *dev)
{
    const litenpu_kernel_backend_ops_t *kops;

    if (dev == NULL || dev->ops == NULL) {
        return false;
    }
    kops = litenpu_get_kernel_backend_ops(dev->ops);
    return (kops != NULL &&
            kops->submit_batch_ext != NULL &&
            kops->wait_fence_ext != NULL);
}

int litenpu_sched_submit_batch_ext(
    litenpu_device_t  *dev,
    const uint32_t    *graph_handles,
    const void *const *bindings_arr,
    uint32_t           num_items,
    uint32_t           flags,
    litenpu_fence_t   *group_fence_out)
{
    const litenpu_kernel_backend_ops_t *kops;

    if (dev == NULL || graph_handles == NULL || bindings_arr == NULL ||
        group_fence_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (num_items == 0u) {
        return LITENPU_ERR_INVALID_ARG;
    }
    kops = litenpu_get_kernel_backend_ops(dev->ops);
    if (kops == NULL || kops->submit_batch_ext == NULL) {
        return LITENPU_ERR_BACKEND;
    }
    return kops->submit_batch_ext(dev->bctx, graph_handles, bindings_arr,
                                  num_items, flags, group_fence_out);
}

int litenpu_sched_wait_fence_ext(
    litenpu_device_t      *dev,
    const litenpu_fence_t *fence,
    uint32_t               timeout_ms,
    uint64_t              *hw_cycles_out,
    uint64_t              *stall_cycles_out)
{
    const litenpu_kernel_backend_ops_t *kops;

    if (dev == NULL || fence == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    kops = litenpu_get_kernel_backend_ops(dev->ops);
    if (kops == NULL || kops->wait_fence_ext == NULL) {
        return LITENPU_ERR_BACKEND;
    }
    return kops->wait_fence_ext(dev->bctx, fence, timeout_ms,
                                hw_cycles_out, stall_cycles_out);
}

int litenpu_sched_kernel_graph_release_handle(
    litenpu_device_t *dev,
    uint32_t         *handle_ptr)
{
    const litenpu_kernel_backend_ops_t *kops;
    uint32_t h;

    if (dev == NULL || handle_ptr == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    litenpu_dev_lock(dev);
    h = *handle_ptr;
    *handle_ptr = 0u;
    litenpu_dev_unlock(dev);
    if (h == 0u) {
        return LITENPU_OK;
    }
    kops = litenpu_get_kernel_backend_ops(dev->ops);
    if (kops != NULL && kops->graph_destroy != NULL) {
        kops->graph_destroy(dev->bctx, h);
    }
    return LITENPU_OK;
}

int litenpu_sched_kernel_graph_release(
    litenpu_device_t    *dev,
    litenpu_cmd_graph_t *graph)
{
    if (dev == NULL || graph == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    return litenpu_sched_kernel_graph_release_handle(dev, &graph->kernel_graph_handle);
}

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

void sched_kernel_retire_fence(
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
        litenpu_sched_job_slot_t *slot =
            sched_find_job_slot_locked(dev, fence->job_id, fence->reserved);
        if (slot != NULL && slot->in_use != 0u &&
            slot->status_rc == LITENPU_POLL_PENDING &&
            slot->job_id == fence->job_id) {
            i = (uint32_t)(slot - dev->job_slots);
            if (i < dev->job_slot_cap) {
                uint32_t cid = (slot->core_id < dev->num_cores) ? slot->core_id : 0u;
                sched_retire_slot_locked(dev, &dev->cores[cid], slot, i, new_rc);
                /* Kernel poll/wait already returned this outcome to the caller: recyclable. */
                sched_observe_slot_locked(dev, slot);
            }
        }
    }
    litenpu_dev_unlock(dev);
}

static void sched_kernel_track_fence(
    litenpu_device_t                   *dev,
    const litenpu_kernel_backend_ops_t *kops,
    litenpu_fence_t                    *fence)
{
    uint32_t slot_idx = 0u;
    litenpu_sched_job_slot_t *slot;
    uint32_t cid;

    if (dev == NULL || fence == NULL || fence->job_id == 0ULL) {
        return;
    }

    litenpu_dev_lock(dev);
    slot = sched_alloc_job_slot_locked(dev, &slot_idx);
    if (slot == NULL && kops != NULL && kops->poll_fence_ext != NULL && dev->job_slots != NULL) {
        litenpu_fence_t pending[32];
        uint32_t npend = 0u;
        uint32_t i;
        if (dev->job_slot_cap <= (uint32_t)LITENPU_JOB_ACTIVE_BITMAP_SLOTS) {
            i = litenpu_sched_active_bit_next(dev, 0u);
            while (i < dev->job_slot_cap && npend < 32u) {
                const litenpu_sched_job_slot_t *s = &dev->job_slots[i];
                if (s->in_use != 0u && s->status_rc == LITENPU_POLL_PENDING) {
                    litenpu_drv_memzero(&pending[npend], sizeof(pending[npend]));
                    pending[npend].core_id     = s->core_id;
                    pending[npend].target_seq  = s->target_seq;
                    pending[npend].job_id      = s->job_id;
                    pending[npend].reset_epoch = s->reset_epoch;
                    npend += 1u;
                }
                i = litenpu_sched_active_bit_next(dev, i + 1u);
            }
        } else {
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
        cid = (fence->core_id < dev->num_cores) ? fence->core_id : 0u;
        litenpu_drv_memzero(slot, sizeof(*slot));
        slot->job_id      = fence->job_id;
        slot->core_id     = cid;
        slot->target_seq  = fence->target_seq;
        slot->reset_epoch = fence->reset_epoch;
        slot->status_rc   = LITENPU_POLL_PENDING;
        slot->in_use      = 1u;
        fence->reserved   = slot_idx + 1u;
        litenpu_sched_active_bit_set(dev, slot_idx);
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
            !lp_reloc_binding_space_set_base_valid(
                (uint32_t)graph->relocs[r].space_id)) {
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
            sched_kernel_track_fence(dev, kops, fence_out);
        } else if (rc == LITENPU_ERR_NOT_FOUND || rc == LITENPU_ERR_INVALID_ARG) {
            /*
             * Stale/invalid kernel graph handle: atomically clear it from the graph
             * object and destroy it (best effort) so subsequent runs rebuild instead
             * of reusing a potentially recycled idr handle id.
             */
            uint32_t stale = 0u;
            litenpu_dev_lock(dev);
            if (((litenpu_cmd_graph_t *)graph)->kernel_graph_handle == kh) {
                ((litenpu_cmd_graph_t *)graph)->kernel_graph_handle = 0u;
                stale = kh;
            }
            litenpu_dev_unlock(dev);
            if (stale != 0u && kops->graph_destroy != NULL) {
                kops->graph_destroy(dev->bctx, stale);
            }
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

int litenpu_submit_graph_batch(
    litenpu_device_t                 *dev,
    const litenpu_graph_batch_item_t *items,
    uint32_t                          num_items,
    const litenpu_submit_opts_t      *opts,
    litenpu_fence_t                  *fence_out)
{
    litenpu_submit_opts_t eff_opts;
    litenpu_core_state_t *core;
    litenpu_sched_job_slot_t *slot;
    litenpu_bo_t *pin_uniq[LITENPU_NUM_BINDABLE_SPACES];
    uint32_t pin_n_uniq = 0u;
    int32_t pin_set_idx = -1;
    uint32_t req_features = 0u;
    uint32_t core_id = 0u;
    uint32_t slot_idx = 0u;
    uint32_t max_ring_usable;
    uint32_t total_needed = 0u;
    uint32_t free_slots;
    uint64_t job_id;
    uint32_t start_wptr;
    uint32_t cur_wptr;
    uint32_t emit_count;
    uint32_t relocs_applied = 0u;
    litenpu_hw_tile_desc_t *last_emitted_dst = NULL;
    sched_ring_reuse_dev_slot_t *rslot;
    bool has_onchip = false;
    uint32_t onchip_core = 0u;
    uint32_t k;
    int rc;

    if (dev == NULL || items == NULL || fence_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (num_items == 0u) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (num_items == 1u) {
        return litenpu_submit_graph(
            dev, items[0].graph, items[0].bindings, opts, fence_out);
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

    for (k = 0u; k < num_items; ++k) {
        const litenpu_cmd_graph_t *g = items[k].graph;
        uint32_t r;

        if (g == NULL) {
            return LITENPU_ERR_NULL_PTR;
        }
        if (!g->finalized) {
            return LITENPU_ERR_INVALID_ARG;
        }
        if (g->num_descs > 0u && g->descs == NULL) {
            return LITENPU_ERR_NULL_PTR;
        }
        if (g->num_relocs > 0u && g->relocs == NULL) {
            return LITENPU_ERR_NULL_PTR;
        }
        for (r = 0u; r < g->num_relocs; ++r) {
            if (g->relocs[r].desc_index >= g->num_descs ||
                !lp_reloc_binding_space_set_base_valid(
                    (uint32_t)g->relocs[r].space_id)) {
                return LITENPU_ERR_INVALID_ARG;
            }
        }
        req_features |= g->required_features;
    }

    if (litenpu_get_kernel_backend_ops(dev->ops) != NULL) {
        return LITENPU_ERR_UNSUPPORTED_OP;
    }

    litenpu_dev_lock(dev);

    /* 1. Validate bindings & gather unique BO pins across all items. */
    for (k = 0u; k < num_items; ++k) {
        litenpu_bo_t *item_uniq[LITENPU_NUM_BINDABLE_SPACES];
        uint32_t item_n_uniq = 0u;
        bool item_has_onchip = false;
        uint32_t item_onchip_core = 0u;
        uint32_t u;

        rc = sched_validate_bindings_locked(
            dev, items[k].bindings, &item_has_onchip, &item_onchip_core,
            item_uniq, &item_n_uniq);
        if (rc != LITENPU_OK) {
            litenpu_dev_unlock(dev);
            return rc;
        }
        if (item_has_onchip) {
            if (has_onchip && item_onchip_core != onchip_core) {
                litenpu_dev_unlock(dev);
                return LITENPU_ERR_INVALID_ARG;
            }
            has_onchip = true;
            onchip_core = item_onchip_core;
        }
        for (u = 0u; u < item_n_uniq; ++u) {
            uint32_t j;
            for (j = 0u; j < pin_n_uniq; ++j) {
                if (pin_uniq[j] == item_uniq[u]) {
                    break;
                }
            }
            if (j == pin_n_uniq) {
                if (pin_n_uniq >= (uint32_t)LITENPU_NUM_BINDABLE_SPACES) {
                    litenpu_dev_unlock(dev);
                    return LITENPU_ERR_POOL_EXHAUSTED;
                }
                pin_uniq[pin_n_uniq++] = item_uniq[u];
            }
        }
    }

    if (has_onchip) {
        if (eff_opts.preferred_core != LITENPU_CORE_ANY &&
            eff_opts.preferred_core != onchip_core) {
            litenpu_dev_unlock(dev);
            return LITENPU_ERR_INVALID_ARG;
        }
        eff_opts.preferred_core = onchip_core;
    }

    rc = sched_select_core_locked(dev, eff_opts.preferred_core, req_features, &core_id);
    if (rc != LITENPU_OK) {
        litenpu_dev_unlock(dev);
        return rc;
    }
    core = &dev->cores[core_id];

    /* 2. Validate bound spaces, address-width fit, and compute conservative ring slots. */
    {
        litenpu_dev_addr_t sim_addrs[LITENPU_NUM_BASE_REG_SPACES];
        uint8_t sim_valid = core->cached_base_valid_mask;
        uint32_t s;
        bool last_may_be_set_base = true;

        for (s = 0u; s < LITENPU_NUM_BASE_REG_SPACES; ++s) {
            sim_addrs[s] = core->cached_base_addrs[s];
        }

        for (k = 0u; k < num_items; ++k) {
            const litenpu_cmd_graph_t *g = items[k].graph;
            const litenpu_binding_table_t *bt = items[k].bindings;
            bool item_keep = (k == 0u)
                ? ((eff_opts.flags & LITENPU_SUBMIT_FLAG_KEEP_BASES) != 0u)
                : true;
            uint32_t item_slots = 0u;

            if (bt != NULL &&
                (bt->valid_mask & sched_space_bit(LP_HWD_SPACE_ONCHIP)) != 0u &&
                bt->bo_refs[LP_HWD_SPACE_ONCHIP] != NULL &&
                bt->bo_refs[LP_HWD_SPACE_ONCHIP]->owner_core != core_id) {
                litenpu_dev_unlock(dev);
                return LITENPU_ERR_INVALID_ARG;
            }
            for (s = 1u; s < LITENPU_NUM_BINDABLE_SPACES; ++s) {
                uint8_t bit = (uint8_t)(1u << s);
                if ((g->used_space_mask & (uint32_t)bit) != 0u) {
                    bool bound_now = (bt != NULL) && ((bt->valid_mask & bit) != 0u);
                    bool cached_ok = (s < LITENPU_NUM_BASE_REG_SPACES) &&
                                     ((sim_valid & bit) != 0u);
                    if (!bound_now && !cached_ok) {
                        litenpu_dev_unlock(dev);
                        return LITENPU_ERR_INVALID_ARG;
                    }
                }
            }
            if (bt != NULL) {
                for (s = 0u; s < LITENPU_NUM_BASE_REG_SPACES; ++s) {
                    if ((bt->valid_mask & (uint8_t)(1u << s)) != 0u) {
                        if (!sched_addr_fits_core(core, bt->base_addrs[s], 0ULL)) {
                            litenpu_dev_unlock(dev);
                            return LITENPU_ERR_BOUNDS;
                        }
                    }
                }
            }

            if ((bt == NULL ||
                 (bt->valid_mask & sched_space_bit(LP_HWD_SPACE_RAW)) == 0u) &&
                (sim_valid & sched_space_bit(LP_HWD_SPACE_RAW)) != 0u &&
                (!item_keep || sim_addrs[0] != 0ULL)) {
                item_slots += 1u;
                sim_addrs[0] = 0ULL;
                sim_valid = (uint8_t)(sim_valid | sched_space_bit(LP_HWD_SPACE_RAW));
            }
            if (bt != NULL) {
                for (s = 0u; s < LITENPU_NUM_BASE_REG_SPACES; ++s) {
                    uint8_t bit = (uint8_t)(1u << s);
                    if ((bt->valid_mask & bit) != 0u) {
                        if (!item_keep ||
                            (sim_valid & bit) == 0u ||
                            sim_addrs[s] != bt->base_addrs[s]) {
                            item_slots += 1u;
                            sim_addrs[s] = bt->base_addrs[s];
                            sim_valid = (uint8_t)(sim_valid | bit);
                        }
                    }
                }
            }
            if (g->num_descs > (UINT32_MAX - item_slots)) {
                litenpu_dev_unlock(dev);
                return LITENPU_ERR_BOUNDS;
            }
            item_slots += g->num_descs;
            if (total_needed > (UINT32_MAX - item_slots)) {
                litenpu_dev_unlock(dev);
                return LITENPU_ERR_BOUNDS;
            }
            total_needed += item_slots;

            if (g->num_descs > 0u) {
                last_may_be_set_base =
                    (sched_desc_opcode(&g->descs[g->num_descs - 1u]) ==
                     (uint8_t)LP_HWD_DESC_OPCODE_OP_SET_BASE) ||
                    (g->num_relocs > 0u);
            }
            if (g->num_relocs > 0u) {
                /* Conservative upper bound when inline reloc may mutate base regs. */
                sim_valid = 0u;
            }
        }
        if (last_may_be_set_base) {
            if (total_needed == UINT32_MAX) {
                litenpu_dev_unlock(dev);
                return LITENPU_ERR_BOUNDS;
            }
            total_needed += 1u;
        }
    }

    max_ring_usable = (core->ring_size > 1u) ? (core->ring_size - 1u) : 0u;
    if (max_ring_usable == 0u || total_needed > max_ring_usable) {
        litenpu_dev_unlock(dev);
        return LITENPU_ERR_BOUNDS;
    }

    if (core->stream_active || sched_core_has_deferred_locked(dev, core_id)) {
        litenpu_dev_unlock(dev);
        return LITENPU_ERR_BUSY;
    }

    free_slots = sched_core_ring_free_slots(core);
    if (free_slots < total_needed) {
        (void)sched_refresh_core_locked(dev, core_id);
        free_slots = sched_core_ring_free_slots(core);
        if (free_slots < total_needed ||
            core->stream_active ||
            sched_core_has_deferred_locked(dev, core_id)) {
            litenpu_dev_unlock(dev);
            return LITENPU_ERR_BUSY;
        }
    }

    /* 3. Acquire pin set and 1 job slot for the entire batch. */
    rc = sched_acquire_pin_set_uniq_locked(dev, pin_uniq, pin_n_uniq, &pin_set_idx);
    if (rc != LITENPU_OK) {
        litenpu_dev_unlock(dev);
        return rc;
    }

    slot = sched_alloc_job_slot_locked(dev, &slot_idx);
    if (slot == NULL) {
        uint32_t c;
        for (c = 0u; c < dev->num_cores; ++c) {
            (void)sched_refresh_core_locked(dev, c);
        }
        slot = sched_alloc_job_slot_locked(dev, &slot_idx);
        if (slot == NULL) {
            sched_pin_set_release_locked(dev, pin_set_idx);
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
    litenpu_job_slot_set_pin_set(slot, pin_set_idx);
    litenpu_sched_active_bit_set(dev, slot_idx);

    if (core->active_jobs == 0u) {
        core->wd_last_rptr        = core->hw_rptr;
        core->wd_last_perf_cyc    = dev->ops->reg_read32(dev->bctx, core_id, LITENPU_REG_PERF_CYCLES);
        core->wd_last_progress_us = slot->submit_time_us;
    }
    core->active_jobs += 1u;
    if (core->active_jobs > core->stats.peak_active_jobs) {
        core->stats.peak_active_jobs = core->active_jobs;
    }

    /* 4. Emit all items contiguously into CommandRing v2 with 1 trailing IRQ_FENCE. */
    start_wptr = core->sw_wptr;
    cur_wptr   = start_wptr;
    sched_ring_reuse_invalidate_core_locked(dev, core_id);

    for (k = 0u; k < num_items; ++k) {
        const litenpu_cmd_graph_t *g = items[k].graph;
        const litenpu_binding_table_t *bt = items[k].bindings;
        bool item_keep = (k == 0u)
            ? ((eff_opts.flags & LITENPU_SUBMIT_FLAG_KEEP_BASES) != 0u)
            : true;
        uint32_t s;
        uint32_t i;

        if ((bt == NULL ||
             (bt->valid_mask & sched_space_bit(LP_HWD_SPACE_RAW)) == 0u) &&
            (core->cached_base_valid_mask & sched_space_bit(LP_HWD_SPACE_RAW)) != 0u &&
            (!item_keep || core->cached_base_addrs[0] != 0ULL)) {
            litenpu_hw_tile_desc_t *dst = &core->ring_host[cur_wptr & core->ring_mask];
            lp_reloc_binding_emit_set_base((uint32_t *)(void *)dst,
                                           (uint8_t)LP_HWD_SPACE_RAW, 0ULL, 0u);
            core->cached_base_addrs[0]   = 0ULL;
            core->cached_base_valid_mask = (uint8_t)(core->cached_base_valid_mask |
                                                     sched_space_bit(LP_HWD_SPACE_RAW));
            last_emitted_dst = dst;
            cur_wptr += 1u;
        }
        if (bt != NULL) {
            for (s = 0u; s < LITENPU_NUM_BASE_REG_SPACES; ++s) {
                uint8_t bit = (uint8_t)(1u << s);
                if ((bt->valid_mask & bit) != 0u) {
                    if (!item_keep ||
                        (core->cached_base_valid_mask & bit) == 0u ||
                        core->cached_base_addrs[s] != bt->base_addrs[s]) {
                        litenpu_hw_tile_desc_t *dst = &core->ring_host[cur_wptr & core->ring_mask];
                        lp_reloc_binding_emit_set_base(
                            (uint32_t *)(void *)dst, (uint8_t)s,
                            bt->base_addrs[s], 0u);
                        core->cached_base_addrs[s]   = bt->base_addrs[s];
                        core->cached_base_valid_mask = (uint8_t)(core->cached_base_valid_mask | bit);
                        last_emitted_dst = dst;
                        cur_wptr += 1u;
                    }
                }
            }
        }
        for (i = 0u; i < g->num_descs; ++i) {
            litenpu_hw_tile_desc_t *dst = &core->ring_host[cur_wptr & core->ring_mask];

            rc = sched_prepare_payload_desc(
                core, g->descs, i, g, bt, dst, &relocs_applied);
            if (rc != LITENPU_OK) {
                core->cached_base_valid_mask = 0u;
                sched_release_slot_pin_set_locked(dev, slot);
                if (core->active_jobs > 0u) {
                    core->active_jobs -= 1u;
                }
                sched_free_slot_to_head_locked(dev, slot, slot_idx);
                litenpu_dev_unlock(dev);
                return rc;
            }
            sched_desc_set_irq_fence(dst, false);
            sched_track_inline_set_base(core, dst);
            last_emitted_dst = dst;
            cur_wptr += 1u;
        }
    }

    if (last_emitted_dst == NULL ||
        sched_desc_opcode(last_emitted_dst) == (uint8_t)LP_HWD_DESC_OPCODE_OP_SET_BASE) {
        litenpu_hw_tile_desc_t *dst = &core->ring_host[cur_wptr & core->ring_mask];
        sched_desc_make_nop_fence(dst, true);
        cur_wptr += 1u;
    } else {
        sched_desc_set_irq_fence(last_emitted_dst, true);
    }

    emit_count = cur_wptr - start_wptr;
    rc = sched_sync_ring_range_locked(dev, core, start_wptr, emit_count);
    if (rc != LITENPU_OK) {
        core->cached_base_valid_mask = 0u;
        sched_release_slot_pin_set_locked(dev, slot);
        if (core->active_jobs > 0u) {
            core->active_jobs -= 1u;
        }
        sched_free_slot_to_head_locked(dev, slot, slot_idx);
        litenpu_dev_unlock(dev);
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

    rslot = sched_ring_reuse_slot_get(dev, false, false);
    if (rslot != NULL) {
        uint64_t sync_bytes = (uint64_t)emit_count * (uint64_t)LP_HWD_BYTES;
        rslot->counters.ring_rebuilds       += 1ULL;
        rslot->counters.ring_relocs_applied += (uint64_t)relocs_applied;
        rslot->counters.ring_h2c_bytes      += sync_bytes;
        rslot->counters.staging_bytes       += sync_bytes;
    }

    if ((eff_opts.flags & LITENPU_SUBMIT_FLAG_SINGLE_TILE) != 0u) {
        uint32_t step;
        for (step = 1u; step <= emit_count; ++step) {
            dev->ops->reg_write32(dev->bctx, core_id, LITENPU_REG_CMDQ_WPTR, start_wptr + step);
        }
    } else {
        dev->ops->reg_write32(dev->bctx, core_id, LITENPU_REG_CMDQ_WPTR, cur_wptr);
    }
    if (rslot != NULL) {
        litenpu_drv_spin_lock(&g_sched_ring_reuse_spin);
        rslot->sync_stats.ring_submits += 1ULL;
        litenpu_drv_spin_unlock(&g_sched_ring_reuse_spin);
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
            sched_kernel_track_fence(dev, kops, fence_out);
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
