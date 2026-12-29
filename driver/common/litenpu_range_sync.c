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
        uint32_t backend_caps = litenpu_drv_backend_sync_caps(plan->dev->ops);
        for (i = 0u; i < plan->count; ++i) {
            const litenpu_range_sync_range_t *r = &plan->ranges[i];
            uint32_t run_end = i + 1u;
            uint32_t dir_cap;

            if (range_mem_kind_is_device_only(litenpu_bo_memory_kind(r->bo))) {
                continue;
            }
            dir_cap = (r->dir == LITENPU_SYNC_TO_DEV)
                ? (uint32_t)LITENPU_SYNC_CAP_TO_FULL_CACHE
                : ((r->dir == LITENPU_SYNC_FROM_DEV)
                    ? (uint32_t)LITENPU_SYNC_CAP_FROM_FULL_CACHE : 0u);

            if (i + 1u < plan->count && dir_cap != 0u &&
                (backend_caps & dir_cap) != 0u) {
                while (run_end < plan->count &&
                       plan->ranges[run_end].dir == r->dir) {
                    run_end += 1u;
                }
            }

            if (run_end > (i + 1u)) {
                uint32_t carrier = i;
                uint32_t k;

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
                rc = litenpu_bo_sync_range(
                    plan->dev,
                    plan->ranges[carrier].bo,
                    plan->ranges[carrier].offset_bytes,
                    plan->ranges[carrier].size_bytes,
                    r->dir
                );
                if (rc != LITENPU_OK) {
                    return plan_execute_finish(metrics_out, &metrics, rc);
                }
                while (i < run_end) {
                    if (!range_mem_kind_is_device_only(
                            litenpu_bo_memory_kind(plan->ranges[i].bo))) {
                        metrics.bytes_synced += plan->ranges[i].size_bytes;
                    }
                    i += 1u;
                }
                i -= 1u;
            } else {
                metrics.bo_sync_calls += 1ULL;
                rc = litenpu_bo_sync_range(plan->dev, r->bo, r->offset_bytes,
                                           r->size_bytes, r->dir);
                if (rc != LITENPU_OK) {
                    return plan_execute_finish(metrics_out, &metrics, rc);
                }
                metrics.bytes_synced += r->size_bytes;
            }
        }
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
