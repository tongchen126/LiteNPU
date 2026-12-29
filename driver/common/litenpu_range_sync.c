/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Phase 5 MF-16 precise range-sync plan and dirty-range coalescing module.
 *
 * Freestanding C99: zero OS/POSIX/libc headers, zero heap allocation, zero
 * hidden mutable global state, zero weak hooks, and no 64-bit division or
 * modulo. Every emitted sync is an exact merged range through
 * `litenpu_bo_sync_range()`.
 */

#include "litenpu_range_sync.h"

/* Optional Link-Time Per-Device Sync Capability Query & Instrumentation State ------------------ */

#if LITENPU_CFG_USE_LINK_TIME_REGISTRY
static const litenpu_backend_sync_query_registration_t g_rs_sync_query_sentinel
    LITENPU_LINK_SECTION_ENTRY(LITENPU_BACKEND_SYNC_QUERY_SECTION) = { NULL, NULL };

extern const litenpu_backend_sync_query_registration_t __start_litenpu_reg_backend_sync_query[];
extern const litenpu_backend_sync_query_registration_t __stop_litenpu_reg_backend_sync_query[];
#endif

#define RS_SYNC_INST_MAX_DEVS 8u

typedef struct {
    const litenpu_device_t   *dev;
    uint8_t                   in_use;
    uint8_t                   reserved[7];
    litenpu_sync_inst_stats_t stats;
} rs_sync_inst_slot_t;

static rs_sync_inst_slot_t g_rs_sync_inst_slots[RS_SYNC_INST_MAX_DEVS];
static uint32_t            g_rs_sync_inst_spin;

static rs_sync_inst_slot_t *rs_sync_inst_slot_locked(
    const litenpu_device_t *dev,
    bool                    create)
{
    uint32_t i;
    int32_t  free_idx = -1;

    if (dev == NULL) {
        return NULL;
    }
    for (i = 0u; i < (uint32_t)RS_SYNC_INST_MAX_DEVS; ++i) {
        if (g_rs_sync_inst_slots[i].in_use != 0u &&
            g_rs_sync_inst_slots[i].dev == dev) {
            return &g_rs_sync_inst_slots[i];
        }
        if (free_idx < 0 && g_rs_sync_inst_slots[i].in_use == 0u) {
            free_idx = (int32_t)i;
        }
    }
    if (create && free_idx >= 0) {
        rs_sync_inst_slot_t *slot = &g_rs_sync_inst_slots[(uint32_t)free_idx];
        litenpu_drv_memzero(slot, sizeof(*slot));
        slot->dev    = dev;
        slot->in_use = 1u;
        return slot;
    }
    return NULL;
}

static void rs_sync_inst_accum(
    const litenpu_device_t          *dev,
    const litenpu_sync_inst_stats_t *delta)
{
    rs_sync_inst_slot_t *slot;

    if (dev == NULL || delta == NULL) {
        return;
    }
    litenpu_drv_spin_lock(&g_rs_sync_inst_spin);
    slot = rs_sync_inst_slot_locked(dev, true);
    if (slot != NULL) {
        slot->stats.whole_cache_flush_to_dev   += delta->whole_cache_flush_to_dev;
        slot->stats.whole_cache_flush_from_dev += delta->whole_cache_flush_from_dev;
        slot->stats.bo_sync_calls              += delta->bo_sync_calls;
        slot->stats.bo_sync_to_dev_calls       += delta->bo_sync_to_dev_calls;
        slot->stats.bo_sync_from_dev_calls     += delta->bo_sync_from_dev_calls;
        slot->stats.bo_sync_bytes              += delta->bo_sync_bytes;
        slot->stats.h2c_staging_bytes          += delta->h2c_staging_bytes;
        slot->stats.c2h_staging_bytes          += delta->c2h_staging_bytes;
        slot->stats.coalesced_to_dev_flushes   += delta->coalesced_to_dev_flushes;
        slot->stats.coalesced_from_dev_flushes += delta->coalesced_from_dev_flushes;
        slot->stats.suppressed_kernel_to_dev   += delta->suppressed_kernel_to_dev;
        slot->stats.suppressed_kernel_from_dev += delta->suppressed_kernel_from_dev;
        slot->stats.suppressed_coherent_syncs  += delta->suppressed_coherent_syncs;
        slot->stats.plan_exec_calls            += delta->plan_exec_calls;
        slot->stats.run_count                  += delta->run_count;
    }
    litenpu_drv_spin_unlock(&g_rs_sync_inst_spin);
}

void litenpu_sync_inst_reset(const litenpu_device_t *dev)
{
    uint32_t i;

    litenpu_drv_spin_lock(&g_rs_sync_inst_spin);
    if (dev == NULL) {
        litenpu_drv_memzero(g_rs_sync_inst_slots, sizeof(g_rs_sync_inst_slots));
    } else {
        for (i = 0u; i < (uint32_t)RS_SYNC_INST_MAX_DEVS; ++i) {
            if (g_rs_sync_inst_slots[i].in_use != 0u &&
                g_rs_sync_inst_slots[i].dev == dev) {
                litenpu_drv_memzero(&g_rs_sync_inst_slots[i].stats,
                                    sizeof(g_rs_sync_inst_slots[i].stats));
                break;
            }
        }
    }
    litenpu_drv_spin_unlock(&g_rs_sync_inst_spin);
}

void litenpu_sync_inst_snapshot(
    const litenpu_device_t    *dev,
    litenpu_sync_inst_stats_t *out)
{
    uint32_t i;

    if (out == NULL) {
        return;
    }
    litenpu_drv_memzero(out, sizeof(*out));
    litenpu_drv_spin_lock(&g_rs_sync_inst_spin);
    if (dev == NULL) {
        for (i = 0u; i < (uint32_t)RS_SYNC_INST_MAX_DEVS; ++i) {
            if (g_rs_sync_inst_slots[i].in_use == 0u) {
                continue;
            }
            out->whole_cache_flush_to_dev   += g_rs_sync_inst_slots[i].stats.whole_cache_flush_to_dev;
            out->whole_cache_flush_from_dev += g_rs_sync_inst_slots[i].stats.whole_cache_flush_from_dev;
            out->bo_sync_calls              += g_rs_sync_inst_slots[i].stats.bo_sync_calls;
            out->bo_sync_to_dev_calls       += g_rs_sync_inst_slots[i].stats.bo_sync_to_dev_calls;
            out->bo_sync_from_dev_calls     += g_rs_sync_inst_slots[i].stats.bo_sync_from_dev_calls;
            out->bo_sync_bytes              += g_rs_sync_inst_slots[i].stats.bo_sync_bytes;
            out->h2c_staging_bytes          += g_rs_sync_inst_slots[i].stats.h2c_staging_bytes;
            out->c2h_staging_bytes          += g_rs_sync_inst_slots[i].stats.c2h_staging_bytes;
            out->coalesced_to_dev_flushes   += g_rs_sync_inst_slots[i].stats.coalesced_to_dev_flushes;
            out->coalesced_from_dev_flushes += g_rs_sync_inst_slots[i].stats.coalesced_from_dev_flushes;
            out->suppressed_kernel_to_dev   += g_rs_sync_inst_slots[i].stats.suppressed_kernel_to_dev;
            out->suppressed_kernel_from_dev += g_rs_sync_inst_slots[i].stats.suppressed_kernel_from_dev;
            out->suppressed_coherent_syncs  += g_rs_sync_inst_slots[i].stats.suppressed_coherent_syncs;
            out->plan_exec_calls            += g_rs_sync_inst_slots[i].stats.plan_exec_calls;
            out->run_count                  += g_rs_sync_inst_slots[i].stats.run_count;
        }
    } else {
        rs_sync_inst_slot_t *slot = rs_sync_inst_slot_locked(dev, false);
        if (slot != NULL) {
            *out = slot->stats;
        }
    }
    litenpu_drv_spin_unlock(&g_rs_sync_inst_spin);
}

void litenpu_sync_inst_record_io_run(
    const litenpu_device_t *dev,
    uint64_t                h2c_staging_bytes,
    uint64_t                c2h_staging_bytes)
{
    litenpu_sync_inst_stats_t delta;

    if (dev == NULL) {
        return;
    }
    litenpu_drv_memzero(&delta, sizeof(delta));
    delta.h2c_staging_bytes = h2c_staging_bytes;
    delta.c2h_staging_bytes = c2h_staging_bytes;
    delta.run_count         = 1ULL;
    rs_sync_inst_accum(dev, &delta);
}

uint32_t litenpu_range_sync_query_backend_caps(
    const litenpu_device_t *dev,
    litenpu_sync_model_t   *model_out)
{
    uint32_t caps;
    litenpu_sync_model_t model = LITENPU_SYNC_MODEL_PER_BO;

    if (dev == NULL || dev->ops == NULL) {
        if (model_out != NULL) {
            *model_out = LITENPU_SYNC_MODEL_PER_BO;
        }
        return 0u;
    }
    /* Discrete VRAM is always strictly PER_BO H2C/C2H DMA. */
    if (dev->num_cores > 0u && dev->cores[0].caps.mem_is_device_local != 0u) {
        if (model_out != NULL) {
            *model_out = LITENPU_SYNC_MODEL_PER_BO;
        }
        return 0u;
    }

    caps = litenpu_drv_backend_sync_caps(dev->ops);
#if LITENPU_CFG_USE_LINK_TIME_REGISTRY
    {
        const litenpu_backend_sync_query_registration_t *entry;
        for (entry = __start_litenpu_reg_backend_sync_query;
             entry < __stop_litenpu_reg_backend_sync_query;
             ++entry) {
            if (entry->ops == dev->ops && entry->query_sync_caps != NULL) {
                litenpu_sync_model_t dyn_model = LITENPU_SYNC_MODEL_PER_BO;
                uint32_t dyn_caps = entry->query_sync_caps(dev->bctx, &dyn_model);
                if (model_out != NULL) {
                    *model_out = dyn_model;
                }
                return dyn_caps;
            }
        }
    }
#endif
    if ((caps & ((uint32_t)LITENPU_SYNC_CAP_TO_FULL_CACHE |
                 (uint32_t)LITENPU_SYNC_CAP_FROM_FULL_CACHE)) != 0u) {
        model = LITENPU_SYNC_MODEL_WHOLE_CACHE;
    } else if ((caps & (uint32_t)LITENPU_SYNC_CAP_UNCACHED_NO_FLUSH) != 0u) {
        model = LITENPU_SYNC_MODEL_UNCACHED;
    } else if ((caps & (uint32_t)LITENPU_SYNC_CAP_COHERENT_NO_FLUSH) != 0u) {
        model = LITENPU_SYNC_MODEL_COHERENT;
    }
    if (model_out != NULL) {
        *model_out = model;
    }
    return caps;
}

/* Helpers -------------------------------------------------------------------------------------- */

static bool range_dir_valid(uint32_t dir)
{
    return (dir != 0u) && ((dir & ~LITENPU_RANGE_SYNC_DIR_MASK) == 0u);
}

static bool range_mem_kind_is_onchip(
    const litenpu_bo_t *bo,
    litenpu_mem_kind_t  kind)
{
    return (bo->space_id == (uint8_t)LITENPU_SPACE_ONCHIP) ||
           (kind == LITENPU_MEM_KIND_ONCHIP);
}

static bool range_mem_kind_is_device_only(litenpu_mem_kind_t kind)
{
    return (kind == LITENPU_MEM_KIND_DEVICE_ONLY);
}

static int range_bounds_check(
    const litenpu_bo_t *bo,
    uint64_t            offset_bytes,
    uint64_t            size_bytes)
{
    if (bo == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (offset_bytes > bo->size_bytes) {
        return LITENPU_ERR_BOUNDS;
    }
    /* Subtraction form rejects `offset + size` overflow deterministically. */
    if (size_bytes > (bo->size_bytes - offset_bytes)) {
        return LITENPU_ERR_BOUNDS;
    }
    /* For subviews, also verify parent root liveness and exact root containment
     * so per-subview range syncs never escape their parent BO or subview span. */
    if (bo->is_subview != 0u) {
        const litenpu_bo_t *parent = bo->parent;
        uint64_t            root_off;

        if (parent == NULL || parent->in_use == 0u) {
            return LITENPU_ERR_INVALID_ARG;
        }
        if (bo->sub_offset > parent->size_bytes ||
            bo->size_bytes > (parent->size_bytes - bo->sub_offset) ||
            offset_bytes > (UINT64_MAX - bo->sub_offset)) {
            return LITENPU_ERR_BOUNDS;
        }
        root_off = bo->sub_offset + offset_bytes;
        if (root_off > parent->size_bytes ||
            size_bytes > (parent->size_bytes - root_off)) {
            return LITENPU_ERR_BOUNDS;
        }
    }
    return LITENPU_OK;
}

static bool range_end_u64(
    const litenpu_range_sync_range_t *range,
    uint64_t                         *end_out)
{
    if (range == NULL || end_out == NULL) {
        return false;
    }
    if (range->offset_bytes > (UINT64_MAX - range->size_bytes)) {
        return false;
    }
    *end_out = range->offset_bytes + range->size_bytes;
    return true;
}

static bool plan_bo_is_model_owned(
    const litenpu_range_sync_plan_t *plan,
    const litenpu_bo_t              *bo)
{
    uint32_t i;

    if (plan == NULL || plan->model == NULL || bo == NULL) {
        return false;
    }
    uint32_t slot_count = litenpu_rt_model_slot_count(plan->model);
    for (i = 0u; i < slot_count; ++i) {
        const litenpu_rt_slot_t *ms = litenpu_rt_model_get_slot(plan->model, i);
        if (ms == NULL || ms->bo == NULL) {
            continue;
        }
        if (!litenpu_rt_owner_is_model_owned(ms->owner_class)) {
            continue;
        }
        if (ms->bo == bo) {
            return true;
        }
        if (bo->is_subview != 0u && bo->parent != NULL && ms->bo == bo->parent) {
            return true;
        }
    }
    return false;
}

static int plan_add_resolved_range(
    litenpu_range_sync_plan_t *plan,
    litenpu_bo_t              *bo,
    uint32_t                   slot,
    uint64_t                   offset_bytes,
    uint64_t                   size_bytes,
    uint32_t                   dir,
    bool                       model_owned)
{
    litenpu_mem_kind_t bo_kind;
    int rc;

    if (bo->in_use == 0u) {
        return LITENPU_ERR_INVALID_ARG;
    }
    rc = range_bounds_check(bo, offset_bytes, size_bytes);
    if (rc != LITENPU_OK) {
        return rc;
    }
    if (size_bytes == 0ULL) {
        plan->skipped_zero += 1ULL;
        return LITENPU_OK;
    }
    bo_kind = litenpu_bo_memory_kind(bo);
    if (model_owned || bo_kind == LITENPU_MEM_KIND_MODEL_OWNED) {
        plan->skipped_immutable += 1ULL;
        return LITENPU_OK;
    }
    if (range_mem_kind_is_onchip(bo, bo_kind)) {
        plan->skipped_onchip += 1ULL;
        return LITENPU_OK;
    }
    if (range_mem_kind_is_device_only(bo_kind)) {
        /* Explicit `DEVICE_ONLY` BOs (root or subview) have no host cache/staging
         * backing; skip host BO_SYNC cleanly instead of calling `bo_sync_range`
         * (`UNSUPPORTED_OP`). Exact range tracking for `HOST_VISIBLE` and
         * `IMPORTED_*` BOs is preserved below. */
        return LITENPU_OK;
    }
    if (plan->count >= LITENPU_RANGE_SYNC_MAX_RANGES) {
        return LITENPU_ERR_POOL_EXHAUSTED;
    }

    plan->ranges[plan->count].bo           = bo;
    plan->ranges[plan->count].offset_bytes = offset_bytes;
    plan->ranges[plan->count].size_bytes   = size_bytes;
    plan->ranges[plan->count].dir          = dir;
    plan->ranges[plan->count].slot         = slot;
    plan->count += 1u;
    plan->range_count_before += 1ULL;
    return LITENPU_OK;
}

/* Plan Lifecycle ------------------------------------------------------------------------------- */

void litenpu_range_sync_plan_init_ex(
    litenpu_range_sync_plan_t          *plan,
    litenpu_device_t                   *dev,
    const litenpu_rt_model_t           *model,
    const litenpu_rt_workspace_t       *ws,
    const litenpu_rt_slot_overrides_t  *overrides,
    uint32_t                            skip_slot_mask)
{
    if (plan == NULL) {
        return;
    }
    plan->dev                   = dev;
    plan->model                 = model;
    plan->ws                    = ws;
    plan->overrides             = overrides;
    plan->range_count_before    = 0ULL;
    plan->skipped_immutable     = 0ULL;
    plan->skipped_onchip        = 0ULL;
    plan->skipped_zero          = 0ULL;
    plan->skipped_unused        = 0ULL;
    plan->count                 = 0u;
    plan->skip_slot_mask        = skip_slot_mask;
    plan->flags                 = (uint32_t)LITENPU_RANGE_SYNC_FLAG_NONE;
    plan->reserved_pad          = 0u;
}

void litenpu_range_sync_plan_init(
    litenpu_range_sync_plan_t    *plan,
    litenpu_device_t             *dev,
    const litenpu_rt_model_t     *model,
    const litenpu_rt_workspace_t *ws)
{
    litenpu_range_sync_plan_init_ex(plan, dev, model, ws, NULL, 0u);
}

void litenpu_range_sync_plan_reset(litenpu_range_sync_plan_t *plan)
{
    if (plan == NULL) {
        return;
    }
    plan->range_count_before = 0ULL;
    plan->skipped_immutable  = 0ULL;
    plan->skipped_onchip     = 0ULL;
    plan->skipped_zero       = 0ULL;
    plan->skipped_unused     = 0ULL;
    plan->count              = 0u;
}

/* Range Accumulation --------------------------------------------------------------------------- */

static int plan_add_slot_impl(
    litenpu_range_sync_plan_t *plan,
    uint32_t                   slot,
    uint64_t                   offset_bytes,
    uint64_t                   size_bytes,
    uint32_t                   dir,
    bool                       ws_validated,
    bool                       check_ws_model)
{
    const litenpu_rt_slot_t *ms;
    litenpu_bo_t            *bo;
    bool                     model_owned;

    if (plan == NULL || plan->dev == NULL || plan->model == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (!range_dir_valid(dir)) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (check_ws_model && plan->ws != NULL &&
        litenpu_rt_workspace_get_model(plan->ws) != plan->model) {
        return LITENPU_ERR_INVALID_ARG;
    }
    ms = litenpu_rt_model_get_slot(plan->model, slot);
    if (ms == NULL) {
        return LITENPU_ERR_BOUNDS;
    }
    if (slot < 32u && (plan->skip_slot_mask & (1u << slot)) != 0u) {
        return LITENPU_OK;
    }
    model_owned = litenpu_rt_owner_is_model_owned(ms->owner_class);
    if (!model_owned && plan->ws == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (!model_owned && ms->space_id == (uint8_t)LP_HWD_SPACE_ONCHIP) {
        /* Plan-declared ONCHIP slots are host-invisible DMA scratch even when a
         * workspace slice-grow demoted the backing storage to DDR fallback;
         * never emit host BO cache maintenance for them. */
        plan->skipped_onchip += 1ULL;
        return LITENPU_OK;
    }
    if (ws_validated) {
        bo = litenpu_rt_slot_bo_ex_checked(plan->model, plan->ws, slot,
                                           plan->overrides, true);
    } else {
        bo = litenpu_rt_slot_bo_ex(plan->model, plan->ws, slot,
                                   plan->overrides);
    }
    if (bo == NULL) {
        plan->skipped_unused += 1ULL;
        return LITENPU_OK;
    }
    return plan_add_resolved_range(plan, bo, slot, offset_bytes, size_bytes, dir,
                                   model_owned);
}

int litenpu_range_sync_plan_add_slot_checked(
    litenpu_range_sync_plan_t *plan,
    uint32_t                   slot,
    uint64_t                   offset_bytes,
    uint64_t                   size_bytes,
    uint32_t                   dir,
    bool                       ws_validated)
{
    return plan_add_slot_impl(plan, slot, offset_bytes, size_bytes, dir,
                              ws_validated, true);
}

int litenpu_range_sync_plan_add_slot_prevalidated(
    litenpu_range_sync_plan_t *plan,
    uint32_t                   slot,
    uint64_t                   offset_bytes,
    uint64_t                   size_bytes,
    uint32_t                   dir,
    bool                       ws_validated)
{
    return plan_add_slot_impl(plan, slot, offset_bytes, size_bytes, dir,
                              ws_validated, false);
}

int litenpu_range_sync_plan_add_resolved_prevalidated(
    litenpu_range_sync_plan_t *plan,
    litenpu_bo_t              *bo,
    uint32_t                   slot,
    uint64_t                   offset_bytes,
    uint64_t                   size_bytes,
    uint32_t                   dir)
{
    litenpu_mem_kind_t bo_kind;
    int rc;

    if (plan == NULL || plan->dev == NULL || plan->model == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (!range_dir_valid(dir)) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (bo == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    bo_kind = litenpu_bo_memory_kind(bo);
    if (bo->in_use == 0u ||
        range_mem_kind_is_onchip(bo, bo_kind)) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (size_bytes == 0ULL) {
        return LITENPU_ERR_INVALID_ARG;
    }
    rc = range_bounds_check(bo, offset_bytes, size_bytes);
    if (rc != LITENPU_OK) {
        return rc;
    }
    if (range_mem_kind_is_device_only(bo_kind)) {
        return LITENPU_OK;
    }
    if (plan->count >= LITENPU_RANGE_SYNC_MAX_RANGES) {
        return LITENPU_ERR_POOL_EXHAUSTED;
    }
    plan->ranges[plan->count].bo           = bo;
    plan->ranges[plan->count].offset_bytes = offset_bytes;
    plan->ranges[plan->count].size_bytes   = size_bytes;
    plan->ranges[plan->count].dir          = dir;
    plan->ranges[plan->count].slot         = slot;
    plan->count += 1u;
    plan->range_count_before += 1ULL;
    return LITENPU_OK;
}

int litenpu_range_sync_plan_add_bo(
    litenpu_range_sync_plan_t *plan,
    litenpu_bo_t              *bo,
    uint64_t                   offset_bytes,
    uint64_t                   size_bytes,
    uint32_t                   dir)
{
    bool model_owned;

    if (plan == NULL || plan->dev == NULL || bo == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (!range_dir_valid(dir)) {
        return LITENPU_ERR_INVALID_ARG;
    }
    model_owned = plan_bo_is_model_owned(plan, bo);
    return plan_add_resolved_range(plan, bo, LITENPU_RANGE_SYNC_SLOT_DIRECT,
                                   offset_bytes, size_bytes, dir, model_owned);
}

/* Deterministic Sort / Coalesce ---------------------------------------------------------------- */

static bool range_entry_less(
    const litenpu_range_sync_range_t *a,
    const litenpu_range_sync_range_t *b)
{
    if (a->bo->dev_addr != b->bo->dev_addr) {
        return (a->bo->dev_addr < b->bo->dev_addr);
    }
    if (a->bo->slot_index != b->bo->slot_index) {
        return (a->bo->slot_index < b->bo->slot_index);
    }
    if ((uintptr_t)a->bo != (uintptr_t)b->bo) {
        return ((uintptr_t)a->bo < (uintptr_t)b->bo);
    }
    if (a->slot != b->slot) {
        return (a->slot < b->slot);
    }
    if (a->dir != b->dir) {
        return (a->dir < b->dir);
    }
    if (a->offset_bytes != b->offset_bytes) {
        return (a->offset_bytes < b->offset_bytes);
    }
    return (a->size_bytes < b->size_bytes);
}

static void plan_sort_ranges(litenpu_range_sync_plan_t *plan)
{
    uint32_t i;

    for (i = 1u; i < plan->count; ++i) {
        litenpu_range_sync_range_t key = plan->ranges[i];
        uint32_t j = i;
        while (j > 0u && range_entry_less(&key, &plan->ranges[j - 1u])) {
            plan->ranges[j] = plan->ranges[j - 1u];
            --j;
        }
        plan->ranges[j] = key;
    }
}

static int plan_coalesce_ranges(litenpu_range_sync_plan_t *plan)
{
    uint32_t i;
    uint32_t out;

    if (plan->count == 0u) {
        return LITENPU_OK;
    }
    plan_sort_ranges(plan);
    out = 1u;
    for (i = 1u; i < plan->count; ++i) {
        litenpu_range_sync_range_t cur = plan->ranges[i];
        litenpu_range_sync_range_t *prev = &plan->ranges[out - 1u];

        /* Coalesce only identical BO handle, plan slot, and direction when
         * overlapping or strictly contiguous. Distinct subviews of one root BO
         * (e.g. non-overlapping STATE_INOUT ping-pong subviews), disjoint gaps,
         * different directions, or different slots are never merged. */
        if (prev->bo == cur.bo && prev->slot == cur.slot &&
            prev->dir == cur.dir) {
            uint64_t prev_end = 0ULL;
            uint64_t cur_end = 0ULL;

            if (!range_end_u64(prev, &prev_end) ||
                !range_end_u64(&cur, &cur_end)) {
                return LITENPU_ERR_BOUNDS;
            }
            if (cur.offset_bytes <= prev_end) {
                /* Overlapping or exactly adjacent (`cur.offset == prev_end`). */
                if (cur_end > prev_end) {
                    prev->size_bytes = cur_end - prev->offset_bytes;
                }
                continue;
            }
        }
        plan->ranges[out] = cur;
        out += 1u;
    }
    plan->count = out;
    return LITENPU_OK;
}

static int plan_prevalidate_ranges(const litenpu_range_sync_plan_t *plan)
{
    uint32_t i;

    for (i = 0u; i < plan->count; ++i) {
        const litenpu_range_sync_range_t *r = &plan->ranges[i];
        int rc;

        if (r->bo == NULL) {
            return LITENPU_ERR_NULL_PTR;
        }
        if (!range_dir_valid(r->dir)) {
            return LITENPU_ERR_INVALID_ARG;
        }
        if (r->size_bytes == 0ULL) {
            return LITENPU_ERR_INVALID_ARG;
        }
        if (r->bo->in_use == 0u) {
            return LITENPU_ERR_INVALID_ARG;
        }
        if (range_mem_kind_is_onchip(r->bo, litenpu_bo_memory_kind(r->bo))) {
            return LITENPU_ERR_INVALID_ARG;
        }
        rc = range_bounds_check(r->bo, r->offset_bytes, r->size_bytes);
        if (rc != LITENPU_OK) {
            return rc;
        }
    }
    return LITENPU_OK;
}

/* Execution ------------------------------------------------------------------------------------ */

static int plan_execute_finish(
    litenpu_range_sync_metrics_t       *metrics_out,
    const litenpu_range_sync_metrics_t *metrics,
    int                                 rc)
{
    if (metrics_out != NULL) {
        litenpu_drv_memcpy(metrics_out, metrics, sizeof(*metrics_out));
        metrics_out->first_error = rc;
    }
    return rc;
}

int litenpu_range_sync_plan_execute(
    litenpu_range_sync_plan_t    *plan,
    litenpu_range_sync_metrics_t *metrics_out)
{
    litenpu_range_sync_metrics_t metrics;
    uint32_t i;
    int rc;

    litenpu_drv_memzero(&metrics, sizeof(metrics));
    if (metrics_out != NULL) {
        litenpu_drv_memzero(metrics_out, sizeof(*metrics_out));
    }
    if (plan == NULL || plan->dev == NULL) {
        if (metrics_out != NULL) {
            metrics_out->first_error = LITENPU_ERR_NULL_PTR;
        }
        return LITENPU_ERR_NULL_PTR;
    }
    if (plan->count > LITENPU_RANGE_SYNC_MAX_RANGES) {
        if (metrics_out != NULL) {
            metrics_out->first_error = LITENPU_ERR_INVALID_ARG;
        }
        return LITENPU_ERR_INVALID_ARG;
    }

    metrics.range_count_before = plan->range_count_before;
    metrics.skipped_immutable  = plan->skipped_immutable;
    metrics.skipped_onchip     = plan->skipped_onchip;
    metrics.skipped_zero       = plan->skipped_zero;
    metrics.skipped_unused     = plan->skipped_unused;

    rc = plan_coalesce_ranges(plan);
    metrics.range_count_after = (uint64_t)plan->count;
    if (rc != LITENPU_OK) {
        return plan_execute_finish(metrics_out, &metrics, rc);
    }
    rc = plan_prevalidate_ranges(plan);
    if (rc != LITENPU_OK) {
        return plan_execute_finish(metrics_out, &metrics, rc);
    }
    {
        litenpu_sync_model_t      sync_model = LITENPU_SYNC_MODEL_PER_BO;
        uint32_t                  backend_caps =
            litenpu_range_sync_query_backend_caps(plan->dev, &sync_model);
        bool                      is_submit_boundary =
            (plan->model != NULL && plan->ws != NULL &&
             (plan->flags & (uint32_t)LITENPU_RANGE_SYNC_FLAG_FORCE_SYNC) == 0u);
        bool                      is_dev_local =
            (plan->dev->num_cores > 0u &&
             plan->dev->cores[0].caps.mem_is_device_local != 0u);
        litenpu_sync_inst_stats_t inst_delta;

        litenpu_drv_memzero(&inst_delta, sizeof(inst_delta));
        inst_delta.plan_exec_calls = 1ULL;

        for (i = 0u; i < plan->count; ++i) {
            const litenpu_range_sync_range_t *r = &plan->ranges[i];
            uint32_t run_end = i + 1u;
            uint32_t dir_cap;
            litenpu_mem_kind_t bo_kind = litenpu_bo_memory_kind(r->bo);

            if (range_mem_kind_is_device_only(bo_kind)) {
                continue;
            }

            /*
             * Reserved Stage R2 uncached-alias / hardware-coherent skip path:
             * when a submit-bound slot sits on COHERENT or UNCACHED memory,
             * skip redundant whole-cache/per-BO userspace sync ioctls cleanly.
             */
            if (is_submit_boundary &&
                (backend_caps & ((uint32_t)LITENPU_SYNC_CAP_COHERENT_NO_FLUSH |
                                 (uint32_t)LITENPU_SYNC_CAP_UNCACHED_NO_FLUSH)) != 0u) {
                metrics.bytes_synced      += r->size_bytes;
                metrics.coalesced_flushes += 1ULL;
                inst_delta.suppressed_coherent_syncs += 1ULL;
                if ((r->dir & (uint32_t)LITENPU_SYNC_TO_DEV) != 0u) {
                    inst_delta.coalesced_to_dev_flushes += 1ULL;
                }
                if ((r->dir & (uint32_t)LITENPU_SYNC_FROM_DEV) != 0u) {
                    inst_delta.coalesced_from_dev_flushes += 1ULL;
                }
                continue;
            }

            /*
             * D2B.5b 2-point kernel submit/wait whole-cache coalescing:
             * when the backend guarantees kernel Point 1 (single post-CommandRing-write /
             * pre-doorbell TO_DEV whole-cache flush) and Point 2 (single post-fence
             * FROM_DEV whole-cache flush), suppress redundant userspace per-BO BO_SYNC
             * ioctls for submit-bound workspace/model slots while preserving standalone
             * non-submit syncs (`slot == DIRECT`, `plan->model == NULL`, `FORCE_SYNC`)
             * and exact per-BO sync on `PER_BO` / `VRAM` backends.
             */
            if (is_submit_boundary &&
                sync_model == LITENPU_SYNC_MODEL_WHOLE_CACHE) {
                if (r->dir == (uint32_t)LITENPU_SYNC_TO_DEV &&
                    (backend_caps & (uint32_t)LITENPU_SYNC_CAP_KERNEL_SUBMIT_TO_FULL) != 0u) {
                    metrics.bytes_synced             += r->size_bytes;
                    metrics.coalesced_flushes        += 1ULL;
                    metrics.suppressed_kernel_to_dev += 1ULL;
                    inst_delta.suppressed_kernel_to_dev += 1ULL;
                    inst_delta.coalesced_to_dev_flushes += 1ULL;
                    continue;
                }
                if (r->dir == (uint32_t)LITENPU_SYNC_FROM_DEV &&
                    (backend_caps & (uint32_t)LITENPU_SYNC_CAP_KERNEL_WAIT_FROM_FULL) != 0u) {
                    metrics.bytes_synced               += r->size_bytes;
                    metrics.coalesced_flushes          += 1ULL;
                    metrics.suppressed_kernel_from_dev += 1ULL;
                    inst_delta.suppressed_kernel_from_dev += 1ULL;
                    inst_delta.coalesced_from_dev_flushes += 1ULL;
                    continue;
                }
            }

            dir_cap = (r->dir == LITENPU_SYNC_TO_DEV)
                ? (uint32_t)LITENPU_SYNC_CAP_TO_FULL_CACHE
                : ((r->dir == LITENPU_SYNC_FROM_DEV)
                    ? (uint32_t)LITENPU_SYNC_CAP_FROM_FULL_CACHE : 0u);

            /*
             * Preserve exact per-BO cache maintenance for `IMPORTED_DMABUF`
             * ranges: never coalesce them into a neighbor BO's whole-cache
             * carrier so DMA-BUF sync calls are always emitted explicitly.
             */
            if (i + 1u < plan->count && dir_cap != 0u &&
                (backend_caps & dir_cap) != 0u &&
                bo_kind != LITENPU_MEM_KIND_IMPORTED_DMABUF) {
                while (run_end < plan->count &&
                       plan->ranges[run_end].dir == r->dir &&
                       litenpu_bo_memory_kind(plan->ranges[run_end].bo) !=
                           LITENPU_MEM_KIND_IMPORTED_DMABUF) {
                    run_end += 1u;
                }
            }

            if (run_end > (i + 1u)) {
                uint32_t carrier = i;
                uint32_t k;
                uint64_t merged_cnt = 0ULL;
                uint64_t run_bytes = 0ULL;

                /*
                 * Whole-cache fallback: one maintenance call covers every range in this run.
                 * Pick the first non-DEVICE_ONLY range in the run with a host pointer as the
                 * carrier so a leading NULL-host range (for example a device-local imported
                 * BO) cannot cause the backend to skip cache maintenance for following
                 * host-backed ranges. Explicit DEVICE_ONLY ranges are never synced.
                 */
                for (k = i; k < run_end; ++k) {
                    if (!range_mem_kind_is_device_only(
                            litenpu_bo_memory_kind(plan->ranges[k].bo)) &&
                        plan->ranges[k].bo->host_ptr != NULL) {
                        carrier = k;
                        break;
                    }
                }
                metrics.bo_sync_calls += 1ULL;
                inst_delta.bo_sync_calls += 1ULL;
                if ((r->dir & (uint32_t)LITENPU_SYNC_TO_DEV) != 0u) {
                    metrics.whole_cache_to_dev_calls   += 1ULL;
                    inst_delta.bo_sync_to_dev_calls    += 1ULL;
                    inst_delta.whole_cache_flush_to_dev += 1ULL;
                }
                if ((r->dir & (uint32_t)LITENPU_SYNC_FROM_DEV) != 0u) {
                    metrics.whole_cache_from_dev_calls   += 1ULL;
                    inst_delta.bo_sync_from_dev_calls    += 1ULL;
                    inst_delta.whole_cache_flush_from_dev += 1ULL;
                }
                rc = litenpu_bo_sync_range(
                    plan->dev,
                    plan->ranges[carrier].bo,
                    plan->ranges[carrier].offset_bytes,
                    plan->ranges[carrier].size_bytes,
                    r->dir
                );
                if (rc != LITENPU_OK) {
                    rs_sync_inst_accum(plan->dev, &inst_delta);
                    return plan_execute_finish(metrics_out, &metrics, rc);
                }
                while (i < run_end) {
                    if (!range_mem_kind_is_device_only(
                            litenpu_bo_memory_kind(plan->ranges[i].bo))) {
                        run_bytes += plan->ranges[i].size_bytes;
                        merged_cnt += 1ULL;
                    }
                    i += 1u;
                }
                metrics.bytes_synced     += run_bytes;
                inst_delta.bo_sync_bytes += run_bytes;
                if (merged_cnt > 1ULL) {
                    uint64_t saved = merged_cnt - 1ULL;
                    metrics.coalesced_flushes += saved;
                    if ((r->dir & (uint32_t)LITENPU_SYNC_TO_DEV) != 0u) {
                        inst_delta.coalesced_to_dev_flushes += saved;
                    }
                    if ((r->dir & (uint32_t)LITENPU_SYNC_FROM_DEV) != 0u) {
                        inst_delta.coalesced_from_dev_flushes += saved;
                    }
                }
                i -= 1u;
            } else {
                metrics.bo_sync_calls    += 1ULL;
                inst_delta.bo_sync_calls += 1ULL;
                if ((r->dir & (uint32_t)LITENPU_SYNC_TO_DEV) != 0u) {
                    inst_delta.bo_sync_to_dev_calls += 1ULL;
                    if (dir_cap != 0u && (backend_caps & dir_cap) != 0u) {
                        metrics.whole_cache_to_dev_calls    += 1ULL;
                        inst_delta.whole_cache_flush_to_dev += 1ULL;
                    }
                }
                if ((r->dir & (uint32_t)LITENPU_SYNC_FROM_DEV) != 0u) {
                    inst_delta.bo_sync_from_dev_calls += 1ULL;
                    if (dir_cap != 0u && (backend_caps & dir_cap) != 0u) {
                        metrics.whole_cache_from_dev_calls    += 1ULL;
                        inst_delta.whole_cache_flush_from_dev += 1ULL;
                    }
                }
                rc = litenpu_bo_sync_range(plan->dev, r->bo, r->offset_bytes,
                                           r->size_bytes, r->dir);
                if (rc != LITENPU_OK) {
                    rs_sync_inst_accum(plan->dev, &inst_delta);
                    return plan_execute_finish(metrics_out, &metrics, rc);
                }
                metrics.bytes_synced     += r->size_bytes;
                inst_delta.bo_sync_bytes += r->size_bytes;
                if (is_dev_local) {
                    if ((r->dir & (uint32_t)LITENPU_SYNC_TO_DEV) != 0u) {
                        inst_delta.h2c_staging_bytes += r->size_bytes;
                    }
                    if ((r->dir & (uint32_t)LITENPU_SYNC_FROM_DEV) != 0u) {
                        inst_delta.c2h_staging_bytes += r->size_bytes;
                    }
                }
            }
        }
        rs_sync_inst_accum(plan->dev, &inst_delta);
    }
    return plan_execute_finish(metrics_out, &metrics, LITENPU_OK);
}

/* Plan Inspection ------------------------------------------------------------------------------ */

const litenpu_range_sync_range_t *litenpu_range_sync_plan_get_range(
    const litenpu_range_sync_plan_t *plan,
    uint32_t                         index)
{
    if (plan == NULL || index >= plan->count) {
        return NULL;
    }
    return &plan->ranges[index];
}
