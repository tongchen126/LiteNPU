/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Phase 5 mechanical serial ExecutionPlan executor (declared step order only).
 * Freestanding C99: no allocation, no POSIX/libc I/O, no mutable global state,
 * no dynamic hooks/callbacks, and no 64-bit `/` or `%`.
 */

#include "litenpu_types.h"

#include "litenpu_internal.h"
#include "litenpu_plan_decode.h"
#include "litenpu_cpu_step.h"
#include "litenpu_cpu_step_helpers.h"
#include "litenpu_layout.h"
#include "litenpu_executor.h"
#include "litenpu_runner.h"

#define EXEC_DEFAULT_TIMEOUT_MS 5000u /* Device default timeout fallback when configured as zero */
#define EXEC_MAX_CPU_SLOTS      7u    /* DEC validates OpRecord slots <= 6 (0..6) */
/* Canonical v6 compiler buffer-slot index for `LP_BUF_OWNER_ARENA` (compiler BUFFER_SLOT_ARENA). */
#define EXEC_CANONICAL_ARENA_SLOT 4u
#define EXEC_SYNC_CACHE_DIR_PRESYNCED 0x100u

#ifdef LITENPU_TEST_EXEC_SYNC_COUNTERS
uint32_t litenpu_test_exec_sync_workspace_steps_calls = 0u;
uint32_t litenpu_test_exec_sync_cache_hits = 0u;
uint32_t litenpu_test_exec_sync_cache_misses = 0u;
uint32_t litenpu_test_exec_sync_first_validation_calls = 0u;
uint32_t litenpu_test_exec_trk_resolve_access_calls = 0u;
uint32_t litenpu_test_exec_trk_to_range_calls = 0u;
uint32_t litenpu_test_exec_trk_from_range_calls = 0u;
uint32_t litenpu_test_exec_sync_plan_add_slot_calls = 0u;
#endif

#define EXEC_GOPS_X100_MAX            ((uint32_t)UINT32_MAX)

/* Freestanding 64-bit Division Helper (shift-subtract, no libgcc `/` `%`) ----------------------- */

static uint64_t exec_udiv64(uint64_t num, uint64_t den)
{
    uint64_t q = 0ULL;
    uint64_t r = 0ULL;
    int      i;

    if (den == 0ULL) {
        return 0ULL;
    }
    if (den > (1ULL << LITENPU_U64_HIGH_BIT)) {
        return (num >= den) ? 1ULL : 0ULL;
    }
    if ((num >> 32) == 0ULL && (den >> 32) == 0ULL) {
        uint32_t n32 = (uint32_t)num;
        uint32_t d32 = (uint32_t)den;
        uint32_t q32 = 0u;
        uint32_t r32 = 0u;
        for (i = 31; i >= 0; --i) {
            r32 = (r32 << 1) | ((n32 >> (uint32_t)i) & 1u);
            if (r32 >= d32) {
                r32 -= d32;
                q32 |= (1u << (uint32_t)i);
            }
        }
        return (uint64_t)q32;
    }
    for (i = (int)LITENPU_U64_HIGH_BIT; i >= 0; --i) {
        r = (r << 1) | ((num >> (uint32_t)i) & 1ULL);
        if (r >= den) {
            r -= den;
            q |= (1ULL << (uint32_t)i);
        }
    }
    return q;
}

/* Immutable Plan-Cache Lookup Helpers ---------------------------------------------------------- */

static int exec_model_step_ref_loaded(
    const litenpu_rt_model_t   *model,
    const lp_loaded_package_t  *loaded,
    uint32_t                    index,
    const lp_step_t           **out,
    lp_step_t                  *scratch)
{
    (void)model;
    if (loaded == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (loaded->plan_cache != NULL &&
        index < loaded->plan_cache->step_count) {
        *out = &loaded->plan_cache->steps[index];
        return LITENPU_OK;
    }
    {
        int rc = lp_load_read_step(loaded, index, scratch);
        if (rc != LITENPU_OK) {
            return rc;
        }
        *out = scratch;
        return LITENPU_OK;
    }
}

static int exec_model_step_ref(
    const litenpu_rt_model_t *model,
    uint32_t                  index,
    const lp_step_t         **out,
    lp_step_t                *scratch)
{
    return exec_model_step_ref_loaded(model,
                                     litenpu_rt_model_get_loaded(model),
                                     index, out, scratch);
}

static int exec_model_access_ref(
    const litenpu_rt_model_t *model,
    uint32_t                  index,
    const lp_access_t       **out,
    lp_access_t              *scratch)
{
    const lp_loaded_package_t *loaded = litenpu_rt_model_get_loaded(model);
    if (loaded == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (loaded->plan_cache != NULL &&
        index < loaded->plan_cache->access_count) {
        *out = &loaded->plan_cache->accesses[index];
        return LITENPU_OK;
    }
    {
        int rc = lp_load_read_access(loaded, index, scratch);
        if (rc != LITENPU_OK) {
            return rc;
        }
        *out = scratch;
        return LITENPU_OK;
    }
}

static int exec_model_op_record_ref(
    const litenpu_rt_model_t *model,
    uint32_t                  step_index,
    const lp_op_record_t    **out,
    lp_op_record_t           *scratch)
{
    const lp_loaded_package_t *loaded = litenpu_rt_model_get_loaded(model);
    if (loaded == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (loaded->plan_cache != NULL &&
        step_index < loaded->plan_cache->step_count &&
        loaded->plan_cache->op_records[step_index].magic ==
            (uint32_t)LP_DEC_OP_RECORD_MAGIC) {
        *out = &loaded->plan_cache->op_records[step_index];
        return LITENPU_OK;
    }
    {
        int rc = lp_decode_step_op_record(loaded, step_index, scratch);
        if (rc != LITENPU_OK) {
            return rc;
        }
        *out = scratch;
        return LITENPU_OK;
    }
}

/* Plan Summary --------------------------------------------------------------------------------- */

int litenpu_exec_inspect_plan(
    const litenpu_rt_model_t *model,
    litenpu_exec_plan_info_t *info_out)
{
    const lp_loaded_package_t *loaded;
    uint32_t i;
    uint32_t hw_layers = 0u;
    uint32_t cpu_layers = 0u;
    uint32_t layout_layers = 0u;
    uint32_t segments = 0u;
    bool     in_seg = false;
    bool     has_prepass = false;
    uint32_t cur_end = 0u;
    uint32_t first_off = 0u;
    uint32_t first_len = 0u;
    uint64_t logical_ops = 0ULL;
    uint64_t padded_ops = 0ULL;
    uint32_t templates_len;
    int      rc;

    if (model == NULL || info_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    LITENPU_TEST_PLAN_CACHE_INC(litenpu_test_plan_inspect_plan_calls);
    litenpu_drv_memzero(info_out, sizeof(*info_out));
    loaded = litenpu_rt_model_get_loaded(model);
    if (!litenpu_rt_model_is_initialized(model) ||
        loaded == NULL || loaded->pkg == NULL) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (loaded->plan_cache != NULL) {
        *info_out = loaded->plan_cache->plan_info;
        return LITENPU_OK;
    }
    templates_len = loaded->templates_bytes;
    if (templates_len > 0u && loaded->templates_raw == NULL) {
        return LITENPU_ERR_BAD_PACKAGE;
    }

    for (i = 0u; i < loaded->step_count; ++i) {
        lp_step_t      step;
        lp_op_record_t oprec;
        bool           have_op = false;

        rc = lp_load_read_step(loaded, i, &step);
        if (rc != LITENPU_OK) {
            return rc;
        }
        litenpu_drv_memzero(&oprec, sizeof(oprec));
        if (step.kind != (uint8_t)LP_STEP_SYNC_RANGE) {
            rc = lp_decode_step_op_record(loaded, i, &oprec);
            if (rc != LITENPU_OK) {
                return rc;
            }
            have_op = true;
            litenpu_plan_accum_ops(&oprec, &logical_ops, &padded_ops);
        }
        if (step.kind == (uint8_t)LP_STEP_COMPUTE_HW) {
            uint32_t seg_end = step.template_offset + step.template_size;
            bool     needs_prepass = false;
            if (!have_op) {
                return LITENPU_ERR_BAD_PLAN;
            }
            rc = litenpu_exec_hw_prepass_needed(&oprec, &needs_prepass);
            if (rc != LITENPU_OK) {
                return rc;
            }
            if (needs_prepass) {
                has_prepass = true;
            }
            ++hw_layers;
            if (!in_seg) {
                ++segments;
                in_seg = true;
                cur_end = seg_end;
                if (segments == 1u) {
                    first_off = step.template_offset;
                    first_len = step.template_size;
                }
            } else if (step.template_offset == cur_end) {
                cur_end = seg_end;
                if (segments == 1u) {
                    first_len += step.template_size;
                }
            } else {
                ++segments;
                cur_end = seg_end;
            }
        } else {
            /* Only COMPUTE_CPU steps are genuine operator fallback layers. Explicit
             * non-compute layout/transform/sync kinds execute as frozen layout
             * mechanics on the host path and must not trigger CPU fallback gating. */
            if (step.kind == (uint8_t)LP_STEP_COMPUTE_CPU) {
                ++cpu_layers;
            } else {
                ++layout_layers;
            }
            in_seg = false;
        }
    }

    info_out->total_layers        = loaded->step_count;
    info_out->hw_layers           = hw_layers;
    info_out->cpu_fallback_layers = cpu_layers;
    info_out->layout_layers       = layout_layers;
    info_out->hw_segments         = segments;
    info_out->logical_ops         = logical_ops;
    info_out->padded_ops          = padded_ops;
    info_out->pure_hw_single_seg  =
        (hw_layers > 0u && cpu_layers == 0u && layout_layers == 0u &&
         segments == 1u && !has_prepass);
    info_out->first_segment_offset_bytes = first_off;
    info_out->first_segment_bytes        = first_len;
    return LITENPU_OK;
}

/* Workspace Coherency Sync ---------------------------------------------------------------------- */

#define EXEC_SYNC_DIR_MASK ((uint32_t)(LITENPU_SYNC_TO_DEV | LITENPU_SYNC_FROM_DEV))

static bool exec_bo_is_onchip(const litenpu_bo_t *bo)
{
    return (bo != NULL) &&
           ((bo->space_id == (uint8_t)LITENPU_SPACE_ONCHIP) ||
            (litenpu_bo_memory_kind(bo) == LITENPU_MEM_KIND_ONCHIP));
}

static bool exec_bo_skip_host_sync(const litenpu_bo_t *bo)
{
    return (bo == NULL) ||
           exec_bo_is_onchip(bo) ||
           (litenpu_bo_memory_kind(bo) == LITENPU_MEM_KIND_DEVICE_ONLY);
}

static int exec_sync_error(
    litenpu_range_sync_metrics_t *metrics_out,
    int                           rc)
{
    if (metrics_out != NULL) {
        litenpu_drv_memzero(metrics_out, sizeof(*metrics_out));
        metrics_out->first_error = rc;
    }
    return rc;
}

static void exec_sync_metrics_merge(
    litenpu_range_sync_metrics_t       *acc,
    const litenpu_range_sync_metrics_t *src,
    int                                 rc)
{
    if (acc == NULL || src == NULL) {
        return;
    }
    acc->range_count_before += src->range_count_before;
    acc->range_count_after  += src->range_count_after;
    acc->bytes_synced       += src->bytes_synced;
    acc->bo_sync_calls      += src->bo_sync_calls;
    acc->skipped_immutable  += src->skipped_immutable;
    acc->skipped_onchip     += src->skipped_onchip;
    acc->skipped_zero       += src->skipped_zero;
    acc->skipped_unused     += src->skipped_unused;
    if (rc != LITENPU_OK && acc->first_error == LITENPU_OK) {
        acc->first_error = rc;
    }
}

/* Precomputed Schedule Recording Context ------------------------------------------------------- */

typedef struct {
    litenpu_rt_sync_state_t *sync;
    uint32_t                 entry_idx;
    uint32_t                 range_start;
    uint32_t                 range_added;
    uint64_t                 skipped_immutable;
    uint64_t                 skipped_onchip;
    uint64_t                 skipped_zero;
    uint64_t                 skipped_unused;
    uint64_t                 range_count_before;
    bool                     active;
    bool                     overflow;
} exec_sync_recorder_t;

static void exec_sync_recorder_capture(
    exec_sync_recorder_t         *rec,
    const litenpu_range_sync_plan_t *plan)
{
    uint32_t i;

    if (rec == NULL || !rec->active || rec->sync == NULL) {
        return;
    }
    if (rec->overflow) {
        return;
    }
    rec->skipped_immutable += plan->skipped_immutable;
    rec->skipped_onchip    += plan->skipped_onchip;
    rec->skipped_zero      += plan->skipped_zero;
    rec->skipped_unused    += plan->skipped_unused;
    if (plan->range_count_before >
        (UINT64_MAX - rec->range_count_before)) {
        rec->overflow = true;
        return;
    }
    rec->range_count_before += plan->range_count_before;
    if (plan->count > (uint32_t)LITENPU_SYNC_CACHE_RANGES ||
        rec->range_start > (uint32_t)LITENPU_SYNC_CACHE_RANGES ||
        plan->count > ((uint32_t)LITENPU_SYNC_CACHE_RANGES -
                       rec->range_start) ||
        rec->range_added > (((uint32_t)LITENPU_SYNC_CACHE_RANGES -
                             rec->range_start) - plan->count)) {
        rec->overflow = true;
        return;
    }
    for (i = 0u; i < plan->count; ++i) {
        const litenpu_range_sync_range_t *src = &plan->ranges[i];
        litenpu_sync_cache_range_t        range;

        range.offset_bytes = src->offset_bytes;
        range.size_bytes   = src->size_bytes;
        range.slot         = src->slot;
        range.dir          = src->dir;
        litenpu_rt_sync_state_range_store(
            rec->sync, rec->range_start + rec->range_added + i, &range);
    }
    rec->range_added += plan->count;
}

static int exec_sync_plan_flush(
    litenpu_range_sync_plan_t    *plan,
    litenpu_range_sync_metrics_t *acc,
    bool                          collect_metrics,
    exec_sync_recorder_t         *rec)
{
    litenpu_range_sync_metrics_t chunk;
    int                          rc;

    exec_sync_recorder_capture(rec, plan);
    if (collect_metrics) {
        litenpu_drv_memzero(&chunk, sizeof(chunk));
    }
    rc = litenpu_range_sync_plan_execute(plan, collect_metrics ? &chunk : NULL);
    if (collect_metrics) {
        exec_sync_metrics_merge(acc, &chunk, rc);
    }
    if (rc != LITENPU_OK) {
        return rc;
    }
    litenpu_range_sync_plan_reset(plan);
    return LITENPU_OK;
}

static int exec_sync_plan_add_slot(
    litenpu_range_sync_plan_t    *plan,
    uint32_t                      slot,
    uint64_t                      offset_bytes,
    uint64_t                      size_bytes,
    uint32_t                      dir,
    bool                          ws_ok,
    litenpu_range_sync_metrics_t *acc,
    bool                          collect_metrics,
    exec_sync_recorder_t         *rec)
{
    int rc;

    LITENPU_TEST_EXEC_SYNC_INC(litenpu_test_exec_sync_plan_add_slot_calls);
    rc = litenpu_range_sync_plan_add_slot_checked(plan, slot, offset_bytes,
                                                  size_bytes, dir, ws_ok);
    if (rc == LITENPU_ERR_POOL_EXHAUSTED) {
        rc = exec_sync_plan_flush(plan, acc, collect_metrics, rec);
        if (rc != LITENPU_OK) {
            return rc;
        }
        rc = litenpu_range_sync_plan_add_slot_checked(plan, slot, offset_bytes,
                                                      size_bytes, dir, ws_ok);
    }
    return rc;
}

static int exec_sync_finish(
    litenpu_range_sync_metrics_t *metrics_out,
    const litenpu_range_sync_metrics_t *acc,
    int                           rc)
{
    if (metrics_out != NULL) {
        litenpu_drv_memcpy(metrics_out, acc, sizeof(*metrics_out));
        if (rc != LITENPU_OK) {
            metrics_out->first_error = rc;
        } else {
            metrics_out->first_error = LITENPU_OK;
        }
    }
    return rc;
}

static bool exec_ranges_overlap(
    uint64_t off_a,
    uint64_t len_a,
    uint64_t off_b,
    uint64_t len_b)
{
    if (len_a == 0ULL || len_b == 0ULL) {
        return false;
    }
    if (off_a >= off_b) {
        return (off_a - off_b) < len_b;
    }
    return (off_b - off_a) < len_a;
}

/* HW IM2COL Prepass Host Range Resolution & Materialization ------------------------------------ */

typedef struct {
    litenpu_bo_t *bo;
    uint64_t      bo_off;
    uint64_t      avail;
    uint8_t      *host;
} exec_slot_host_range_t;

static int exec_resolve_slot_host_range(
    const litenpu_rt_model_t             *model,
    const litenpu_rt_workspace_t         *ws,
    const litenpu_rt_slot_overrides_t    *overrides,
    bool                                  ws_ok,
    uint32_t                              slot,
    uint64_t                              logical_offset,
    uint64_t                              length,
    exec_slot_host_range_t               *out)
{
    const litenpu_rt_slot_t *ms;
    litenpu_bo_t            *bo;
    uint64_t                 override_off;
    uint64_t                 bo_off;
    uint64_t                 max_size_t = (uint64_t)(~(size_t)0);

    if (out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    litenpu_drv_memzero(out, sizeof(*out));
    if (model == NULL || ws == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (slot >= litenpu_rt_model_slot_count(model)) {
        return LITENPU_ERR_BOUNDS;
    }
    ms = litenpu_rt_model_get_slot(model, slot);
    if (ms == NULL) {
        return LITENPU_ERR_BOUNDS;
    }
    if (litenpu_rt_owner_is_model_owned(ms->owner_class)) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if (ms->space_id == (uint8_t)LITENPU_SPACE_ONCHIP ||
        ms->layout_onchip != 0u) {
        return LITENPU_ERR_UNSUPPORTED_OP;
    }
    bo = litenpu_rt_slot_bo_ex_checked(model, ws, slot, overrides, ws_ok);
    if (bo == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (exec_bo_skip_host_sync(bo)) {
        return LITENPU_ERR_UNSUPPORTED_OP;
    }
    if (bo->host_ptr == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    override_off = litenpu_rt_slot_override_offset(overrides, slot);
    if (logical_offset < override_off) {
        return LITENPU_ERR_BOUNDS;
    }
    bo_off = logical_offset - override_off;
    if (bo_off > bo->size_bytes ||
        length > (bo->size_bytes - bo_off)) {
        return LITENPU_ERR_BOUNDS;
    }
    if (bo_off > max_size_t || length > max_size_t) {
        return LITENPU_ERR_BOUNDS;
    }
    out->bo     = bo;
    out->bo_off = bo_off;
    out->avail  = bo->size_bytes - bo_off;
    out->host   = (uint8_t *)bo->host_ptr + (size_t)bo_off;
    return LITENPU_OK;
}

static int exec_find_arena_slot(
    const litenpu_rt_model_t *model,
    uint32_t                 *slot_out)
{
    uint32_t slot_count;
    uint32_t i;
    uint32_t count = 0u;
    uint32_t found = 0u;

    if (model == NULL || slot_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *slot_out = 0u;
    slot_count = litenpu_rt_model_slot_count(model);
    /* CPU IM2COL prepass needs the host-accessible DDR arena slot: in mixed plans
     * slot 4 is the ONCHIP slot and slot 6 is the DDR arena sibling. */
    for (i = 0u; i < slot_count; ++i) {
        const litenpu_rt_slot_t *ms = litenpu_rt_model_get_slot(model, i);
        if (ms == NULL) {
            return LITENPU_ERR_BAD_PLAN;
        }
        if (ms->owner_class == (uint8_t)LP_BUF_OWNER_ARENA &&
            ms->layout_onchip == 0u &&
            ms->space_id != (uint8_t)LP_HWD_SPACE_ONCHIP) {
            ++count;
            found = i;
        }
    }
    if (count == 1u) {
        *slot_out = found;
        return LITENPU_OK;
    }
    if (count == 0u) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if (EXEC_CANONICAL_ARENA_SLOT < slot_count) {
        const litenpu_rt_slot_t *ms =
            litenpu_rt_model_get_slot(model, EXEC_CANONICAL_ARENA_SLOT);
        if (ms != NULL &&
            ms->owner_class == (uint8_t)LP_BUF_OWNER_ARENA &&
            ms->layout_onchip == 0u &&
            ms->space_id != (uint8_t)LP_HWD_SPACE_ONCHIP) {
            *slot_out = EXEC_CANONICAL_ARENA_SLOT;
            return LITENPU_OK;
        }
    }
    return LITENPU_ERR_BAD_PLAN;
}

static int exec_input_last_writer_is_hw(
    const litenpu_rt_model_t *model,
    uint32_t                  step_index,
    uint16_t                  slot,
    uint64_t                  offset_bytes,
    uint64_t                  size_bytes,
    bool                     *is_hw_out)
{
    uint32_t j;

    if (model == NULL || is_hw_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *is_hw_out = false;
    for (j = step_index; j > 0u; --j) {
        const lp_step_t *prev;
        lp_step_t        prev_scratch;
        uint32_t         a;
        int              rc = exec_model_step_ref(model, j - 1u, &prev,
                                                  &prev_scratch);
        if (rc != LITENPU_OK) {
            return rc;
        }
        if (prev->kind == (uint8_t)LP_STEP_SYNC_RANGE) {
            continue;
        }
        for (a = 0u; a < prev->access_count; ++a) {
            const lp_access_t *acc;
            lp_access_t        acc_scratch;
            rc = exec_model_access_ref(model, prev->access_offset + a,
                                       &acc, &acc_scratch);
            if (rc != LITENPU_OK) {
                return rc;
            }
            if (acc->mode != (uint8_t)LP_ACCESS_WRITE &&
                acc->mode != (uint8_t)LP_ACCESS_RW) {
                continue;
            }
            if ((uint32_t)acc->buffer_slot != (uint32_t)slot) {
                continue;
            }
            if (!exec_ranges_overlap((uint64_t)acc->byte_offset,
                                     (uint64_t)acc->byte_len,
                                     offset_bytes, size_bytes)) {
                continue;
            }
            *is_hw_out =
                (prev->kind == (uint8_t)LP_STEP_COMPUTE_HW);
            return LITENPU_OK;
        }
    }
    return LITENPU_OK;
}

static int exec_hw_prepass_materialize(
    const litenpu_rt_model_t          *model,
    const litenpu_rt_workspace_t      *ws,
    const litenpu_rt_slot_overrides_t *overrides,
    bool                               ws_ok,
    uint32_t                           step_index,
    const lp_step_t                   *step,
    const lp_op_record_t              *rec)
{
    litenpu_device_t           *dev;
    lp_layout_hw_prepass_t      req;
    lp_layout_hw_scratch_geom_t scratch_geom;
    litenpu_cpu_step_ctx_t      ctx;
    cs_operand_layout_t         in_lay;
    exec_slot_host_range_t      in_rng;
    exec_slot_host_range_t      dst_rng;
    exec_slot_host_range_t      group_rng;
    bool                        needed = false;
    bool                        sync_from = false;
    uint32_t                    in_rows = 0u;
    uint32_t                    arena_slot = 0u;
    uint32_t                    kh = 0u;
    uint32_t                    kw = 0u;
    uint32_t                    sh = 0u;
    uint32_t                    sw = 0u;
    uint32_t                    aux_groups;
    uint32_t                    groups;
    uint32_t                    g;
    uint64_t                    in_need = 0ULL;
    uint64_t                    group_offset = 0ULL;
    int                         rc;

    if (model == NULL || ws == NULL || step == NULL || rec == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    dev = litenpu_rt_model_get_device(model);
    if (dev == NULL || !litenpu_rt_model_is_initialized(model) ||
        !litenpu_rt_workspace_is_initialized(ws) ||
        litenpu_rt_workspace_get_model(ws) != model) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (step->kind != (uint8_t)LP_STEP_COMPUTE_HW) {
        return LITENPU_ERR_BAD_PLAN;
    }
    rc = litenpu_exec_hw_prepass_needed(rec, &needed);
    if (rc != LITENPU_OK) {
        return rc;
    }
    if (!needed) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if (rec->in_h == 0u || rec->in_w == 0u || rec->in_c == 0u ||
        rec->out_h == 0u || rec->out_w == 0u ||
        rec->m_padded == 0u || rec->k_padded == 0u) {
        return LITENPU_ERR_BOUNDS;
    }

    rc = cs_mul_u32((uint32_t)rec->in_h, (uint32_t)rec->in_w, &in_rows);
    if (rc != LITENPU_OK || in_rows == 0u) {
        return (rc != LITENPU_OK) ? rc : LITENPU_ERR_BOUNDS;
    }
    litenpu_drv_memzero(&ctx, sizeof(ctx));
    ctx.caps       = litenpu_rt_workspace_get_caps(ws);
    ctx.loaded     = litenpu_rt_model_get_loaded(model);
    ctx.step       = step;
    ctx.slot_ptrs  = NULL;
    ctx.slot_count = litenpu_rt_model_slot_count(model);

    litenpu_drv_memzero(&in_lay, sizeof(in_lay));
    rc = cs_resolve_operand_layout(&ctx,
                                   rec->input_slot,
                                   rec->in_arena_off,
                                   0,
                                   rec->in_dtype,
                                   in_rows,
                                   (uint32_t)rec->in_c,
                                   (uint8_t)LP_ACCESS_READ,
                                   &in_lay);
    if (rc != LITENPU_OK) {
        return rc;
    }
    if (in_lay.slot != rec->input_slot ||
        in_lay.layout_kind == (uint8_t)LP_LAYOUT_ONCHIP) {
        return (in_lay.slot != rec->input_slot)
            ? LITENPU_ERR_BAD_PLAN : LITENPU_ERR_UNSUPPORTED_OP;
    }
    rc = lp_layout_rows_span_elems(in_lay.rows, in_lay.cols,
                                   in_lay.elem_bytes,
                                   in_lay.row_stride_elems, 0, &in_need);
    if (rc != LITENPU_OK || in_need == 0ULL) {
        return (rc != LITENPU_OK) ? rc : LITENPU_ERR_BOUNDS;
    }
    litenpu_drv_memzero(&in_rng, sizeof(in_rng));
    rc = exec_resolve_slot_host_range(model, ws, overrides, ws_ok,
                                      (uint32_t)rec->input_slot,
                                      (uint64_t)rec->in_arena_off,
                                      in_need, &in_rng);
    if (rc != LITENPU_OK) {
        return rc;
    }
    rc = exec_input_last_writer_is_hw(model, step_index,
                                      rec->input_slot,
                                      (uint64_t)rec->in_arena_off,
                                      in_need, &sync_from);
    if (rc != LITENPU_OK) {
        return rc;
    }
    if (sync_from) {
        rc = litenpu_bo_sync_range(dev, in_rng.bo, in_rng.bo_off,
                                   in_need, (uint32_t)LITENPU_SYNC_FROM_DEV);
        if (rc != LITENPU_OK) {
            return rc;
        }
    }

    aux_groups = (uint32_t)rec->param3 | ((uint32_t)rec->param4 << 8);
    if (rec->op_type == (uint8_t)LITENPU_OP_GEMM) {
        if (aux_groups > 1u) {
            return LITENPU_ERR_BAD_PLAN;
        }
        groups = 1u;
    } else {
        groups = (aux_groups == 0u) ? 1u : aux_groups;
    }
    litenpu_drv_memzero(&scratch_geom, sizeof(scratch_geom));
    rc = lp_layout_hw_scratch_geom((uint32_t)rec->m_padded,
                                   (uint32_t)rec->k_padded,
                                   groups, &scratch_geom);
    if (rc != LITENPU_OK) {
        return rc;
    }
    rc = exec_find_arena_slot(model, &arena_slot);
    if (rc != LITENPU_OK) {
        return rc;
    }
    litenpu_drv_memzero(&dst_rng, sizeof(dst_rng));
    rc = exec_resolve_slot_host_range(model, ws, overrides, ws_ok,
                                      arena_slot,
                                      (uint64_t)rec->in2_arena_off,
                                      scratch_geom.total_bytes, &dst_rng);
    if (rc != LITENPU_OK) {
        return rc;
    }

    litenpu_drv_memzero(&req, sizeof(req));
    req.is_conv2d = (rec->op_type == (uint8_t)LITENPU_OP_CONV2D) ? 1u : 0u;
    req.in_dtype = rec->in_dtype;
    req.in_zp = (uint8_t)rec->in_zp;
    req.k_pad_is_zp =
        (((rec->layer_flags &
           (uint16_t)(LITENPU_LAYER_FLAG_ASYM_WEIGHT_ZP |
                      LITENPU_LAYER_FLAG_GROUP_QUANT)) != 0u) ||
         rec->in_dtype == (uint8_t)LITENPU_DTYPE_UINT8) ? 1u : 0u;
    req.in_h      = rec->in_h;
    req.in_w      = rec->in_w;
    req.in_c      = rec->in_c;
    req.out_h     = rec->out_h;
    req.out_w     = rec->out_w;
    req.m_padded  = rec->m_padded;
    req.k_padded  = rec->k_padded;
    cs_unpack_kernel_5b(rec, &kh, &kw, &sh, &sw);
    req.kh       = kh;
    req.kw       = kw;
    req.stride_h = sh;
    req.stride_w = sw;
    req.dil_h = ((rec->param0 >> 4) & 0x0Fu)
        ? (uint32_t)((rec->param0 >> 4) & 0x0Fu) : 1u;
    req.dil_w = (rec->param0 & 0x0Fu)
        ? (uint32_t)(rec->param0 & 0x0Fu) : 1u;
    req.pad_t = ((uint32_t)rec->pads_packed >> 24) & 0xFFu;
    req.pad_l = ((uint32_t)rec->pads_packed >> 16) & 0xFFu;
    req.groups = groups;
    req.group_idx = 0u;
    req.src_row_stride_bytes = in_lay.row_stride_bytes;

    for (g = 0u; g < groups; ++g) {
        rc = lp_layout_hw_scratch_group_offset((uint64_t)rec->in2_arena_off,
                                               &scratch_geom, g,
                                               &group_offset);
        if (rc != LITENPU_OK) {
            return rc;
        }
        litenpu_drv_memzero(&group_rng, sizeof(group_rng));
        rc = exec_resolve_slot_host_range(model, ws, overrides, ws_ok,
                                          arena_slot, group_offset,
                                          scratch_geom.group_stride_bytes,
                                          &group_rng);
        if (rc != LITENPU_OK) {
            return rc;
        }
        req.group_idx = g;
        rc = lp_layout_hw_input_prepass(&req, in_rng.host, in_rng.avail,
                                        group_rng.host,
                                        scratch_geom.group_stride_bytes);
        if (rc != LITENPU_OK) {
            return rc;
        }
    }
    return litenpu_bo_sync_range(dev, dst_rng.bo, dst_rng.bo_off,
                                 scratch_geom.total_bytes,
                                 (uint32_t)LITENPU_SYNC_TO_DEV);
}

static int exec_cpu_boundary_overlap(
    const litenpu_rt_model_t *model,
    uint32_t                  hw_step_index,
    bool                      before,
    uint32_t                  slot,
    uint64_t                  offset_bytes,
    uint64_t                  size_bytes,
    bool                     *overlap_out)
{
    uint32_t start;
    uint32_t end;
    uint32_t j;
    int      rc;

    if (overlap_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *overlap_out = false;
    if (before) {
        start = 0u;
        end   = hw_step_index;
    } else {
        start = hw_step_index + 1u;
        end   = litenpu_rt_model_get_loaded(model)->step_count;
    }
    for (j = start; j < end; ++j) {
        const lp_step_t *step;
        lp_step_t        step_scratch;
        uint32_t         a;

        rc = exec_model_step_ref(model, j, &step, &step_scratch);
        if (rc != LITENPU_OK) {
            return rc;
        }
        if (step->kind == (uint8_t)LP_STEP_COMPUTE_HW ||
            step->kind == (uint8_t)LP_STEP_SYNC_RANGE) {
            continue;
        }
        for (a = 0u; a < step->access_count; ++a) {
            const lp_access_t *access;
            lp_access_t        access_scratch;
            bool               mode_match;

            rc = exec_model_access_ref(model, step->access_offset + a,
                                       &access, &access_scratch);
            if (rc != LITENPU_OK) {
                return rc;
            }
            if (before) {
                mode_match = (access->mode == (uint8_t)LP_ACCESS_WRITE ||
                              access->mode == (uint8_t)LP_ACCESS_RW);
            } else {
                mode_match = (access->mode == (uint8_t)LP_ACCESS_READ ||
                              access->mode == (uint8_t)LP_ACCESS_RW);
            }
            if (!mode_match || (uint32_t)access->buffer_slot != slot) {
                continue;
            }
            if (exec_ranges_overlap((uint64_t)access->byte_offset,
                                    (uint64_t)access->byte_len,
                                    offset_bytes, size_bytes)) {
                *overlap_out = true;
                return LITENPU_OK;
            }
        }
    }
    return LITENPU_OK;
}

static int exec_fallback_slots_for_owner(
    const litenpu_rt_model_t             *model,
    const litenpu_rt_workspace_t         *ws,
    const litenpu_rt_slot_overrides_t    *overrides,
    bool                                  ws_ok,
    uint8_t                               owner_class,
    uint32_t                              add_dir,
    litenpu_range_sync_plan_t            *plan,
    litenpu_range_sync_metrics_t         *acc,
    bool                                  collect_metrics,
    exec_sync_recorder_t                 *rec)
{
    uint32_t slot_count = litenpu_rt_model_slot_count(model);
    uint32_t i;

    for (i = 0u; i < slot_count; ++i) {
        const litenpu_rt_slot_t *ms = litenpu_rt_model_get_slot(model, i);
        litenpu_bo_t            *bo;
        int                      rc;

        if (ms == NULL) {
            return LITENPU_ERR_BAD_PLAN;
        }
        if (ms->owner_class != owner_class) {
            continue;
        }
        if (litenpu_rt_owner_is_model_owned(ms->owner_class) ||
            ms->space_id == (uint8_t)LITENPU_SPACE_ONCHIP) {
            continue;
        }
        bo = litenpu_rt_slot_bo_ex_checked(model, ws, i, overrides, ws_ok);
        if (bo == NULL || bo->size_bytes == 0ULL ||
            exec_bo_skip_host_sync(bo) || bo->host_ptr == NULL) {
            continue;
        }
        rc = exec_sync_plan_add_slot(plan, i, 0ULL, bo->size_bytes, add_dir,
                                     ws_ok, acc, collect_metrics, rec);
        if (rc != LITENPU_OK) {
            return rc;
        }
    }
    return LITENPU_OK;
}

static int exec_cpu_boundary_add_spans(
    const litenpu_rt_model_t     *model,
    uint32_t                      hw_step_index,
    bool                          before,
    uint32_t                      add_dir,
    bool                          ws_ok,
    litenpu_range_sync_plan_t    *plan,
    litenpu_range_sync_metrics_t *acc,
    bool                          collect_metrics,
    exec_sync_recorder_t         *rec)
{
    uint32_t slot_count = litenpu_rt_model_slot_count(model);
    uint32_t start;
    uint32_t end;
    uint32_t j;

    if (before) {
        start = 0u;
        end   = hw_step_index;
    } else {
        start = hw_step_index + 1u;
        end   = litenpu_rt_model_get_loaded(model)->step_count;
    }
    for (j = start; j < end; ++j) {
        const lp_step_t *step;
        lp_step_t        step_scratch;
        uint32_t         a;
        int              rc;

        rc = exec_model_step_ref(model, j, &step, &step_scratch);
        if (rc != LITENPU_OK) {
            return rc;
        }
        if (step->kind == (uint8_t)LP_STEP_COMPUTE_HW ||
            step->kind == (uint8_t)LP_STEP_SYNC_RANGE) {
            continue;
        }
        for (a = 0u; a < step->access_count; ++a) {
            const lp_access_t       *access;
            lp_access_t              access_scratch;
            const litenpu_rt_slot_t *ms;
            bool                     mode_match;

            rc = exec_model_access_ref(model, step->access_offset + a,
                                       &access, &access_scratch);
            if (rc != LITENPU_OK) {
                return rc;
            }
            if (before) {
                mode_match = (access->mode == (uint8_t)LP_ACCESS_WRITE ||
                              access->mode == (uint8_t)LP_ACCESS_RW);
            } else {
                mode_match = (access->mode == (uint8_t)LP_ACCESS_READ ||
                              access->mode == (uint8_t)LP_ACCESS_RW);
            }
            if (!mode_match) {
                continue;
            }
            if ((uint32_t)access->buffer_slot >= slot_count) {
                return LITENPU_ERR_BOUNDS;
            }
            ms = litenpu_rt_model_get_slot(model,
                                           (uint32_t)access->buffer_slot);
            if (ms == NULL) {
                return LITENPU_ERR_BOUNDS;
            }
            if (litenpu_rt_owner_is_model_owned(ms->owner_class) ||
                ms->space_id == (uint8_t)LITENPU_SPACE_ONCHIP) {
                continue;
            }
            rc = exec_sync_plan_add_slot(plan,
                                         (uint32_t)access->buffer_slot,
                                         (uint64_t)access->byte_offset,
                                         (uint64_t)access->byte_len,
                                         add_dir, ws_ok, acc, collect_metrics,
                                         rec);
            if (rc != LITENPU_OK) {
                return rc;
            }
        }
    }
    return LITENPU_OK;
}

/* Order/Liveness-Aware Boundary Provenance Tracker --------------------------------------------- */

#define EXEC_TRK_SPAN_MAX       8u   /* local provenance segments before exact-range split */
#define EXEC_TRK_SPLIT_STACK    68u  /* iterative subrange split depth for large BO/span queries */
#define EXEC_TRK_STATE_CLEAR    0u   /* host/device coherent or device-owned; TO_DEV not needed */
#define EXEC_TRK_STATE_HOST     1u   /* host copy authoritative (non-HW CPU write); TO_DEV needed */
#define EXEC_TRK_PEND_PENDING   0u   /* future producer value still live and not read by CPU */
#define EXEC_TRK_PEND_NEED      1u   /* future CPU read consumes producer value; FROM_DEV needed */
#define EXEC_TRK_PEND_DEAD      2u   /* future write overwrites producer value before CPU read */
#define EXEC_TRK_SPLIT_MIN_LEN  2ULL /* smallest range that can be split deterministically */

typedef struct {
    uint64_t start;
    uint64_t end;
    uint8_t  state;
} exec_trk_span_t;

typedef struct {
    uint32_t        count;
    exec_trk_span_t spans[EXEC_TRK_SPAN_MAX];
} exec_trk_spans_t;

typedef struct {
    const litenpu_rt_slot_t *ms;
    litenpu_bo_t            *bo;
    const litenpu_bo_t      *root;
    uint64_t                 slot_base;
    uint64_t                 root_start;
    uint64_t                 root_end;
    bool                     trackable;
} exec_trk_acc_t;

static bool exec_trk_append_span(
    exec_trk_spans_t *out,
    uint64_t          start,
    uint64_t          end,
    uint8_t           state)
{
    exec_trk_span_t *last;

    if (out == NULL || start >= end) {
        return true;
    }
    if (out->count > 0u) {
        last = &out->spans[out->count - 1u];
        if (last->state == state && last->end >= start) {
            if (end > last->end) {
                last->end = end;
            }
            return true;
        }
    }
    if (out->count >= EXEC_TRK_SPAN_MAX) {
        return false;
    }
    out->spans[out->count].start = start;
    out->spans[out->count].end   = end;
    out->spans[out->count].state = state;
    out->count += 1u;
    return true;
}

static void exec_trk_spans_init(
    exec_trk_spans_t *sp,
    uint64_t          start,
    uint64_t          end,
    uint8_t           state)
{
    sp->count = 0u;
    if (start < end) {
        sp->count = 1u;
        sp->spans[0].start = start;
        sp->spans[0].end   = end;
        sp->spans[0].state = state;
    }
}

static bool exec_trk_set_range(
    exec_trk_spans_t *sp,
    uint64_t          a,
    uint64_t          b,
    uint8_t           state)
{
    exec_trk_spans_t next;
    uint32_t         i;

    if (sp == NULL || a >= b) {
        return true;
    }
    next.count = 0u;
    for (i = 0u; i < sp->count; ++i) {
        exec_trk_span_t cur = sp->spans[i];
        uint64_t        is;
        uint64_t        ie;

        if (cur.end <= a || b <= cur.start) {
            if (!exec_trk_append_span(&next, cur.start, cur.end, cur.state)) {
                return false;
            }
            continue;
        }
        if (cur.start < a) {
            if (!exec_trk_append_span(&next, cur.start, a, cur.state)) {
                return false;
            }
        }
        is = (cur.start > a) ? cur.start : a;
        ie = (cur.end < b) ? cur.end : b;
        if (!exec_trk_append_span(&next, is, ie, state)) {
            return false;
        }
        if (cur.end > b) {
            if (!exec_trk_append_span(&next, b, cur.end, cur.state)) {
                return false;
            }
        }
    }
    *sp = next;
    return true;
}

static bool exec_trk_transition_range(
    exec_trk_spans_t *sp,
    uint64_t          a,
    uint64_t          b,
    uint8_t           from_state,
    uint8_t           to_state)
{
    exec_trk_spans_t next;
    uint32_t         i;

    if (sp == NULL || a >= b) {
        return true;
    }
    next.count = 0u;
    for (i = 0u; i < sp->count; ++i) {
        exec_trk_span_t cur = sp->spans[i];
        uint64_t        is;
        uint64_t        ie;
        uint8_t         mid_state;

        if (cur.end <= a || b <= cur.start) {
            if (!exec_trk_append_span(&next, cur.start, cur.end, cur.state)) {
                return false;
            }
            continue;
        }
        if (cur.start < a) {
            if (!exec_trk_append_span(&next, cur.start, a, cur.state)) {
                return false;
            }
        }
        is = (cur.start > a) ? cur.start : a;
        ie = (cur.end < b) ? cur.end : b;
        mid_state = (cur.state == from_state) ? to_state : cur.state;
        if (!exec_trk_append_span(&next, is, ie, mid_state)) {
            return false;
        }
        if (cur.end > b) {
            if (!exec_trk_append_span(&next, b, cur.end, cur.state)) {
                return false;
            }
        }
    }
    *sp = next;
    return true;
}

static bool exec_trk_spans_has_state(
    const exec_trk_spans_t *sp,
    uint8_t                 state)
{
    uint32_t i;

    if (sp == NULL) {
        return false;
    }
    for (i = 0u; i < sp->count; ++i) {
        if (sp->spans[i].state == state) {
            return true;
        }
    }
    return false;
}

static bool exec_trk_clip_range(
    uint64_t  start,
    uint64_t  end,
    uint64_t  clip_start,
    uint64_t  clip_end,
    uint64_t *out_start,
    uint64_t *out_end)
{
    uint64_t s = (start > clip_start) ? start : clip_start;
    uint64_t e = (end < clip_end) ? end : clip_end;

    if (s >= e) {
        return false;
    }
    *out_start = s;
    *out_end   = e;
    return true;
}

static int exec_trk_resolve_access(
    const litenpu_rt_model_t             *model,
    const litenpu_rt_workspace_t         *ws,
    const litenpu_rt_slot_overrides_t    *overrides,
    bool                                  ws_ok,
    const lp_access_t                    *access,
    exec_trk_acc_t                       *out)
{
    uint32_t                 slot;
    const litenpu_rt_slot_t *ms;
    litenpu_bo_t            *bo;

    LITENPU_TEST_EXEC_SYNC_INC(litenpu_test_exec_trk_resolve_access_calls);
    litenpu_drv_memzero(out, sizeof(*out));
    slot = (uint32_t)access->buffer_slot;
    if (slot >= litenpu_rt_model_slot_count(model)) {
        return LITENPU_ERR_BOUNDS;
    }
    ms = litenpu_rt_model_get_slot(model, slot);
    if (ms == NULL) {
        return LITENPU_ERR_BOUNDS;
    }
    out->ms = ms;
    if (litenpu_rt_owner_is_model_owned(ms->owner_class) ||
        ms->space_id == (uint8_t)LITENPU_SPACE_ONCHIP) {
        return LITENPU_OK;
    }
    bo = litenpu_rt_slot_bo_ex_checked(model, ws, slot, overrides, ws_ok);
    out->bo = bo;
    if (bo == NULL || exec_bo_is_onchip(bo)) {
        return LITENPU_OK;
    }
    if (bo->is_subview != 0u) {
        if (bo->parent == NULL || bo->parent->in_use == 0u) {
            return LITENPU_ERR_INVALID_ARG;
        }
        if (bo->sub_offset > bo->parent->size_bytes ||
            bo->size_bytes > (bo->parent->size_bytes - bo->sub_offset)) {
            return LITENPU_ERR_BOUNDS;
        }
        out->root      = bo->parent;
        out->slot_base = bo->sub_offset;
    } else {
        out->root      = bo;
        out->slot_base = 0ULL;
    }
    {
        uint64_t eff_off = (uint64_t)access->byte_offset;
        uint64_t base_off = litenpu_rt_slot_override_offset(overrides, slot);
        if (base_off != 0ULL) {
            if (eff_off < base_off ||
                (uint64_t)access->byte_len > bo->size_bytes ||
                (eff_off - base_off) > (bo->size_bytes - (uint64_t)access->byte_len)) {
                return LITENPU_ERR_BOUNDS;
            }
            eff_off -= base_off;
        } else if ((uint64_t)access->byte_len > bo->size_bytes ||
                   eff_off > (bo->size_bytes - (uint64_t)access->byte_len)) {
            return LITENPU_ERR_BOUNDS;
        }
        if (eff_off > (UINT64_MAX - out->slot_base)) {
            return LITENPU_ERR_BOUNDS;
        }
        out->root_start = out->slot_base + eff_off;
    }
    if ((uint64_t)access->byte_len > (UINT64_MAX - out->root_start)) {
        return LITENPU_ERR_BOUNDS;
    }
    out->root_end  = out->root_start + (uint64_t)access->byte_len;
    if (out->root_end > out->root->size_bytes) {
        return LITENPU_ERR_BOUNDS;
    }
    out->trackable = true;
    return LITENPU_OK;
}

static int exec_trk_to_chunk(
    const litenpu_rt_model_t             *model,
    const litenpu_rt_workspace_t         *ws,
    const litenpu_rt_slot_overrides_t    *overrides,
    bool                                  ws_ok,
    const litenpu_bo_t                   *target_root,
    uint32_t                              target_step,
    uint32_t                              target_slot,
    uint64_t                              target_slot_base,
    bool                                  initial_host,
    uint64_t                              chunk_start,
    uint64_t                              chunk_end,
    litenpu_range_sync_plan_t            *plan,
    litenpu_range_sync_metrics_t         *acc,
    bool                                  collect_metrics,
    bool                                 *need_split,
    exec_sync_recorder_t                 *rec)
{
    exec_trk_spans_t sp;
    uint32_t         j;
    uint32_t         idx;
    int              rc;

    exec_trk_spans_init(&sp, chunk_start, chunk_end,
                        initial_host ? (uint8_t)EXEC_TRK_STATE_HOST
                                     : (uint8_t)EXEC_TRK_STATE_CLEAR);
    for (j = 0u; j < target_step; ++j) {
        const lp_step_t *step;
        lp_step_t        step_scratch;
        uint32_t         a;

        rc = exec_model_step_ref(model, j, &step, &step_scratch);
        if (rc != LITENPU_OK) {
            return rc;
        }
        if (step->kind == (uint8_t)LP_STEP_SYNC_RANGE) {
            continue;
        }
        if (step->kind == (uint8_t)LP_STEP_COMPUTE_HW) {
            if (step->access_count == 0u) {
                if (!exec_trk_set_range(&sp, chunk_start, chunk_end,
                                        (uint8_t)EXEC_TRK_STATE_CLEAR)) {
                    *need_split = true;
                    return LITENPU_OK;
                }
                continue;
            }
            for (a = 0u; a < step->access_count; ++a) {
                const lp_access_t *access;
                lp_access_t        access_scratch;
                exec_trk_acc_t     info;
                uint64_t           os;
                uint64_t           oe;

                rc = exec_model_access_ref(model, step->access_offset + a,
                                           &access, &access_scratch);
                if (rc != LITENPU_OK) {
                    return rc;
                }
                rc = exec_trk_resolve_access(model, ws, overrides, ws_ok,
                                             access, &info);
                if (rc != LITENPU_OK) {
                    return rc;
                }
                if (!info.trackable || info.root != target_root ||
                    !exec_trk_clip_range(info.root_start, info.root_end,
                                         chunk_start, chunk_end, &os, &oe)) {
                    continue;
                }
                if (!exec_trk_set_range(&sp, os, oe,
                                        (uint8_t)EXEC_TRK_STATE_CLEAR)) {
                    *need_split = true;
                    return LITENPU_OK;
                }
            }
        } else {
            for (a = 0u; a < step->access_count; ++a) {
                const lp_access_t *access;
                lp_access_t        access_scratch;
                exec_trk_acc_t     info;
                uint64_t           os;
                uint64_t           oe;

                rc = exec_model_access_ref(model, step->access_offset + a,
                                           &access, &access_scratch);
                if (rc != LITENPU_OK) {
                    return rc;
                }
                rc = exec_trk_resolve_access(model, ws, overrides, ws_ok,
                                             access, &info);
                if (rc != LITENPU_OK) {
                    return rc;
                }
                if (!info.trackable || info.root != target_root ||
                    (access->mode != (uint8_t)LP_ACCESS_WRITE &&
                     access->mode != (uint8_t)LP_ACCESS_RW)) {
                    continue;
                }
                if (!exec_trk_clip_range(info.root_start, info.root_end,
                                         chunk_start, chunk_end, &os, &oe)) {
                    continue;
                }
                if (!exec_trk_set_range(&sp, os, oe,
                                        (uint8_t)EXEC_TRK_STATE_HOST)) {
                    *need_split = true;
                    return LITENPU_OK;
                }
            }
        }
    }
    for (idx = 0u; idx < sp.count; ++idx) {
        const exec_trk_span_t *s = &sp.spans[idx];
        if (s->state != (uint8_t)EXEC_TRK_STATE_HOST ||
            s->start < target_slot_base) {
            continue;
        }
        rc = exec_sync_plan_add_slot(plan, target_slot,
                                     s->start - target_slot_base,
                                     s->end - s->start,
                                     (uint32_t)LITENPU_SYNC_TO_DEV,
                                     ws_ok, acc, collect_metrics, rec);
        if (rc != LITENPU_OK) {
            return rc;
        }
    }
    return LITENPU_OK;
}

static int exec_trk_compute_to_range(
    const litenpu_rt_model_t             *model,
    const litenpu_rt_workspace_t         *ws,
    const litenpu_rt_slot_overrides_t    *overrides,
    bool                                  ws_ok,
    const litenpu_bo_t                   *target_root,
    uint32_t                              target_step,
    uint32_t                              target_slot,
    uint64_t                              target_slot_base,
    bool                                  initial_host,
    uint64_t                              qstart,
    uint64_t                              qend,
    litenpu_range_sync_plan_t            *plan,
    litenpu_range_sync_metrics_t         *acc,
    bool                                  collect_metrics,
    exec_sync_recorder_t                 *rec)
{
    uint64_t wl_start[EXEC_TRK_SPLIT_STACK];
    uint64_t wl_end[EXEC_TRK_SPLIT_STACK];
    uint32_t wl_count = 0u;
    int      rc;

    LITENPU_TEST_EXEC_SYNC_INC(litenpu_test_exec_trk_to_range_calls);
    if (qstart >= qend) {
        return LITENPU_OK;
    }
    wl_start[wl_count] = qstart;
    wl_end[wl_count]   = qend;
    wl_count += 1u;
    while (wl_count > 0u) {
        uint64_t cs;
        uint64_t ce;
        uint64_t len;
        uint64_t mid;
        bool     need_split = false;

        wl_count -= 1u;
        cs = wl_start[wl_count];
        ce = wl_end[wl_count];
        rc = exec_trk_to_chunk(model, ws, overrides, ws_ok, target_root,
                               target_step, target_slot, target_slot_base,
                               initial_host, cs, ce, plan, acc, collect_metrics,
                               &need_split, rec);
        if (rc != LITENPU_OK) {
            return rc;
        }
        if (!need_split) {
            continue;
        }
        len = ce - cs;
        if (len < EXEC_TRK_SPLIT_MIN_LEN) {
            return LITENPU_ERR_POOL_EXHAUSTED;
        }
        if (wl_count + 2u > EXEC_TRK_SPLIT_STACK) {
            return LITENPU_ERR_POOL_EXHAUSTED;
        }
        mid = cs + (len >> 1);
        wl_start[wl_count] = cs;
        wl_end[wl_count]   = mid;
        wl_count += 1u;
        wl_start[wl_count] = mid;
        wl_end[wl_count]   = ce;
        wl_count += 1u;
    }
    return LITENPU_OK;
}

static int exec_trk_from_chunk(
    const litenpu_rt_model_t             *model,
    const litenpu_rt_workspace_t         *ws,
    const litenpu_rt_slot_overrides_t    *overrides,
    bool                                  ws_ok,
    const litenpu_bo_t                   *target_root,
    uint32_t                              target_step,
    uint32_t                              target_slot,
    uint64_t                              target_slot_base,
    uint64_t                              chunk_start,
    uint64_t                              chunk_end,
    litenpu_range_sync_plan_t            *plan,
    litenpu_range_sync_metrics_t         *acc,
    bool                                  collect_metrics,
    bool                                 *need_split,
    exec_sync_recorder_t                 *rec)
{
    exec_trk_spans_t sp;
    uint32_t         j;
    uint32_t         idx;
    int              rc;

    exec_trk_spans_init(&sp, chunk_start, chunk_end,
                        (uint8_t)EXEC_TRK_PEND_PENDING);
    for (j = target_step + 1u;
         j < litenpu_rt_model_get_loaded(model)->step_count; ++j) {
        const lp_step_t *step;
        lp_step_t        step_scratch;
        uint32_t         a;

        if (!exec_trk_spans_has_state(&sp, (uint8_t)EXEC_TRK_PEND_PENDING)) {
            break;
        }
        rc = exec_model_step_ref(model, j, &step, &step_scratch);
        if (rc != LITENPU_OK) {
            return rc;
        }
        if (step->kind == (uint8_t)LP_STEP_SYNC_RANGE) {
            continue;
        }
        if (step->kind == (uint8_t)LP_STEP_COMPUTE_HW) {
            if (step->access_count == 0u) {
                continue;
            }
            for (a = 0u; a < step->access_count; ++a) {
                const lp_access_t *access;
                lp_access_t        access_scratch;
                exec_trk_acc_t     info;
                uint64_t           os;
                uint64_t           oe;

                rc = exec_model_access_ref(model, step->access_offset + a,
                                           &access, &access_scratch);
                if (rc != LITENPU_OK) {
                    return rc;
                }
                rc = exec_trk_resolve_access(model, ws, overrides, ws_ok,
                                             access, &info);
                if (rc != LITENPU_OK) {
                    return rc;
                }
                if (!info.trackable || info.root != target_root ||
                    (access->mode != (uint8_t)LP_ACCESS_WRITE &&
                     access->mode != (uint8_t)LP_ACCESS_RW)) {
                    continue;
                }
                if (!exec_trk_clip_range(info.root_start, info.root_end,
                                         chunk_start, chunk_end, &os, &oe)) {
                    continue;
                }
                if (!exec_trk_transition_range(&sp, os, oe,
                                               (uint8_t)EXEC_TRK_PEND_PENDING,
                                               (uint8_t)EXEC_TRK_PEND_DEAD)) {
                    *need_split = true;
                    return LITENPU_OK;
                }
            }
        } else {
            /* Host reads consume the device-produced value before same-step writes. */
            for (a = 0u; a < step->access_count; ++a) {
                const lp_access_t *access;
                lp_access_t        access_scratch;
                exec_trk_acc_t     info;
                uint64_t           os;
                uint64_t           oe;

                rc = exec_model_access_ref(model, step->access_offset + a,
                                           &access, &access_scratch);
                if (rc != LITENPU_OK) {
                    return rc;
                }
                rc = exec_trk_resolve_access(model, ws, overrides, ws_ok,
                                             access, &info);
                if (rc != LITENPU_OK) {
                    return rc;
                }
                if (!info.trackable || info.root != target_root ||
                    (access->mode != (uint8_t)LP_ACCESS_READ &&
                     access->mode != (uint8_t)LP_ACCESS_RW)) {
                    continue;
                }
                if (!exec_trk_clip_range(info.root_start, info.root_end,
                                         chunk_start, chunk_end, &os, &oe)) {
                    continue;
                }
                if (!exec_trk_transition_range(&sp, os, oe,
                                               (uint8_t)EXEC_TRK_PEND_PENDING,
                                               (uint8_t)EXEC_TRK_PEND_NEED)) {
                    *need_split = true;
                    return LITENPU_OK;
                }
            }
            for (a = 0u; a < step->access_count; ++a) {
                const lp_access_t *access;
                lp_access_t        access_scratch;
                exec_trk_acc_t     info;
                uint64_t           os;
                uint64_t           oe;

                rc = exec_model_access_ref(model, step->access_offset + a,
                                           &access, &access_scratch);
                if (rc != LITENPU_OK) {
                    return rc;
                }
                rc = exec_trk_resolve_access(model, ws, overrides, ws_ok,
                                             access, &info);
                if (rc != LITENPU_OK) {
                    return rc;
                }
                if (!info.trackable || info.root != target_root ||
                    (access->mode != (uint8_t)LP_ACCESS_WRITE &&
                     access->mode != (uint8_t)LP_ACCESS_RW)) {
                    continue;
                }
                if (!exec_trk_clip_range(info.root_start, info.root_end,
                                         chunk_start, chunk_end, &os, &oe)) {
                    continue;
                }
                if (!exec_trk_transition_range(&sp, os, oe,
                                               (uint8_t)EXEC_TRK_PEND_PENDING,
                                               (uint8_t)EXEC_TRK_PEND_DEAD)) {
                    *need_split = true;
                    return LITENPU_OK;
                }
            }
        }
    }
    for (idx = 0u; idx < sp.count; ++idx) {
        const exec_trk_span_t *s = &sp.spans[idx];
        if (s->state != (uint8_t)EXEC_TRK_PEND_NEED ||
            s->start < target_slot_base) {
            continue;
        }
        rc = exec_sync_plan_add_slot(plan, target_slot,
                                     s->start - target_slot_base,
                                     s->end - s->start,
                                     (uint32_t)LITENPU_SYNC_FROM_DEV,
                                     ws_ok, acc, collect_metrics, rec);
        if (rc != LITENPU_OK) {
            return rc;
        }
    }
    return LITENPU_OK;
}

static int exec_trk_compute_from_range(
    const litenpu_rt_model_t             *model,
    const litenpu_rt_workspace_t         *ws,
    const litenpu_rt_slot_overrides_t    *overrides,
    bool                                  ws_ok,
    const litenpu_bo_t                   *target_root,
    uint32_t                              target_step,
    uint32_t                              target_slot,
    uint64_t                              target_slot_base,
    uint64_t                              qstart,
    uint64_t                              qend,
    litenpu_range_sync_plan_t            *plan,
    litenpu_range_sync_metrics_t         *acc,
    bool                                  collect_metrics,
    exec_sync_recorder_t                 *rec)
{
    uint64_t wl_start[EXEC_TRK_SPLIT_STACK];
    uint64_t wl_end[EXEC_TRK_SPLIT_STACK];
    uint32_t wl_count = 0u;
    int      rc;

    LITENPU_TEST_EXEC_SYNC_INC(litenpu_test_exec_trk_from_range_calls);
    if (qstart >= qend) {
        return LITENPU_OK;
    }
    wl_start[wl_count] = qstart;
    wl_end[wl_count]   = qend;
    wl_count += 1u;
    while (wl_count > 0u) {
        uint64_t cs;
        uint64_t ce;
        uint64_t len;
        uint64_t mid;
        bool     need_split = false;

        wl_count -= 1u;
        cs = wl_start[wl_count];
        ce = wl_end[wl_count];
        rc = exec_trk_from_chunk(model, ws, overrides, ws_ok, target_root,
                                 target_step, target_slot, target_slot_base,
                                 cs, ce, plan, acc, collect_metrics,
                                 &need_split, rec);
        if (rc != LITENPU_OK) {
            return rc;
        }
        if (!need_split) {
            continue;
        }
        len = ce - cs;
        if (len < EXEC_TRK_SPLIT_MIN_LEN) {
            return LITENPU_ERR_POOL_EXHAUSTED;
        }
        if (wl_count + 2u > EXEC_TRK_SPLIT_STACK) {
            return LITENPU_ERR_POOL_EXHAUSTED;
        }
        mid = cs + (len >> 1);
        wl_start[wl_count] = cs;
        wl_end[wl_count]   = mid;
        wl_count += 1u;
        wl_start[wl_count] = mid;
        wl_end[wl_count]   = ce;
        wl_count += 1u;
    }
    return LITENPU_OK;
}

static int exec_fallback_input_to_dev(
    const litenpu_rt_model_t             *model,
    const litenpu_rt_workspace_t         *ws,
    const litenpu_rt_slot_overrides_t    *overrides,
    bool                                  ws_ok,
    uint32_t                              hw_step_index,
    litenpu_range_sync_plan_t            *plan,
    litenpu_range_sync_metrics_t         *acc,
    bool                                  collect_metrics,
    exec_sync_recorder_t                 *rec)
{
    uint32_t j;
    uint32_t slot_count = litenpu_rt_model_slot_count(model);
    int      rc;

    for (j = 0u; j < slot_count; ++j) {
        const litenpu_rt_slot_t *ms = litenpu_rt_model_get_slot(model, j);
        litenpu_bo_t            *bo;
        const litenpu_bo_t      *root;
        uint64_t                 slot_base;
        uint64_t                 end;

        if (ms == NULL) {
            return LITENPU_ERR_BAD_PLAN;
        }
        if (ms->owner_class != (uint8_t)LP_BUF_OWNER_INPUT ||
            litenpu_rt_owner_is_model_owned(ms->owner_class) ||
            ms->space_id == (uint8_t)LITENPU_SPACE_ONCHIP) {
            continue;
        }
        bo = litenpu_rt_slot_bo_ex_checked(model, ws, j, overrides, ws_ok);
        if (bo == NULL || bo->size_bytes == 0ULL ||
            exec_bo_skip_host_sync(bo) || bo->host_ptr == NULL) {
            continue;
        }
        if (bo->is_subview != 0u && bo->parent != NULL) {
            root      = bo->parent;
            slot_base = bo->sub_offset;
        } else {
            root      = bo;
            slot_base = 0ULL;
        }
        if (bo->size_bytes > (UINT64_MAX - slot_base)) {
            return LITENPU_ERR_BOUNDS;
        }
        end = slot_base + bo->size_bytes;
        rc = exec_trk_compute_to_range(
            model, ws, overrides, ws_ok, root, hw_step_index, j, slot_base,
            true, slot_base, end, plan, acc, collect_metrics, rec);
        if (rc != LITENPU_OK) {
            return rc;
        }
    }
    return LITENPU_OK;
}

static int exec_fallback_cpu_writes_to_dev(
    const litenpu_rt_model_t             *model,
    const litenpu_rt_workspace_t         *ws,
    const litenpu_rt_slot_overrides_t    *overrides,
    bool                                  ws_ok,
    uint32_t                              hw_step_index,
    litenpu_range_sync_plan_t            *plan,
    litenpu_range_sync_metrics_t         *acc,
    bool                                  collect_metrics,
    exec_sync_recorder_t                 *rec)
{
    uint32_t j;
    int      rc;

    for (j = 0u; j < hw_step_index; ++j) {
        const lp_step_t *step;
        lp_step_t        step_scratch;
        uint32_t         a;

        rc = exec_model_step_ref(model, j, &step, &step_scratch);
        if (rc != LITENPU_OK) {
            return rc;
        }
        if (step->kind == (uint8_t)LP_STEP_COMPUTE_HW ||
            step->kind == (uint8_t)LP_STEP_SYNC_RANGE) {
            continue;
        }
        for (a = 0u; a < step->access_count; ++a) {
            const lp_access_t       *access;
            lp_access_t              access_scratch;
            const litenpu_rt_slot_t *ms;
            litenpu_bo_t            *bo;
            uint32_t                 slot;

            rc = exec_model_access_ref(model, step->access_offset + a,
                                       &access, &access_scratch);
            if (rc != LITENPU_OK) {
                return rc;
            }
            if (access->mode != (uint8_t)LP_ACCESS_WRITE &&
                access->mode != (uint8_t)LP_ACCESS_RW) {
                continue;
            }
            slot = (uint32_t)access->buffer_slot;
            if (slot >= litenpu_rt_model_slot_count(model)) {
                return LITENPU_ERR_BOUNDS;
            }
            ms = litenpu_rt_model_get_slot(model, slot);
            if (ms == NULL) {
                return LITENPU_ERR_BOUNDS;
            }
            if (litenpu_rt_owner_is_model_owned(ms->owner_class) ||
                ms->space_id == (uint8_t)LITENPU_SPACE_ONCHIP) {
                continue;
            }
            bo = litenpu_rt_slot_bo_ex_checked(model, ws, slot, overrides,
                                                ws_ok);
            if (bo == NULL || exec_bo_is_onchip(bo) ||
                access->byte_len == 0u) {
                rc = exec_sync_plan_add_slot(
                    plan, slot, (uint64_t)access->byte_offset,
                    (uint64_t)access->byte_len,
                    (uint32_t)LITENPU_SYNC_TO_DEV,
                    ws_ok, acc, collect_metrics, rec);
                if (rc != LITENPU_OK) {
                    return rc;
                }
                continue;
            }
            if (litenpu_bo_is_device_only(bo)) {
                uint64_t base_off = litenpu_rt_slot_override_offset(overrides,
                                                                    slot);
                uint64_t bo_off = (uint64_t)access->byte_offset;
                if (bo_off < base_off) {
                    return LITENPU_ERR_BOUNDS;
                }
                rc = exec_sync_plan_add_slot(
                    plan, slot, bo_off - base_off,
                    (uint64_t)access->byte_len,
                    (uint32_t)LITENPU_SYNC_TO_DEV,
                    ws_ok, acc, collect_metrics, rec);
                if (rc != LITENPU_OK) {
                    return rc;
                }
                continue;
            }
            {
                const litenpu_bo_t *root;
                uint64_t            slot_base;
                uint64_t            start;
                uint64_t            end;

                if (bo->is_subview != 0u && bo->parent != NULL) {
                    root      = bo->parent;
                    slot_base = bo->sub_offset;
                } else {
                    root      = bo;
                    slot_base = 0ULL;
                }
                if ((uint64_t)access->byte_offset >
                    (UINT64_MAX - slot_base)) {
                    return LITENPU_ERR_BOUNDS;
                }
                start = slot_base + (uint64_t)access->byte_offset;
                if ((uint64_t)access->byte_len >
                    (UINT64_MAX - start)) {
                    return LITENPU_ERR_BOUNDS;
                }
                end = start + (uint64_t)access->byte_len;
                rc = exec_trk_compute_to_range(
                    model, ws, overrides, ws_ok, root, hw_step_index, slot,
                    slot_base, false, start, end, plan, acc, collect_metrics,
                    rec);
                if (rc != LITENPU_OK) {
                    return rc;
                }
            }
        }
    }
    return LITENPU_OK;
}

/* Precomputed Static-Binding Sync Cache Helpers ------------------------------------------------ */

static uint64_t exec_sync_sig_mix(uint64_t h, uint64_t v)
{
    h ^= v;
    h *= 1099511628211ULL;
    return h;
}

static uint64_t exec_sync_override_signature(
    const litenpu_rt_slot_overrides_t *overrides,
    uint32_t                           slot_count)
{
    uint64_t h = 14695981039346656037ULL;
    uint32_t limit = (uint32_t)LITENPU_RT_MAX_SLOTS;
    uint32_t i;

    if (overrides == NULL) {
        return h;
    }
    if (slot_count < limit) {
        limit = slot_count;
    }
    for (i = 0u; i < limit; ++i) {
        litenpu_bo_t *bo = overrides->slot_bos[i];

        if (bo == NULL) {
            continue;
        }
        h = exec_sync_sig_mix(h, (uint64_t)i + 1ULL);
        h = exec_sync_sig_mix(h, (uint64_t)(uintptr_t)bo);
        h = exec_sync_sig_mix(h, (uint64_t)bo->generation);
        h = exec_sync_sig_mix(h, (uint64_t)bo->in_use);
        h = exec_sync_sig_mix(h, (uint64_t)bo->space_id);
        h = exec_sync_sig_mix(h, bo->dev_addr);
        h = exec_sync_sig_mix(h, bo->size_bytes);
        h = exec_sync_sig_mix(h, bo->sub_offset);
        h = exec_sync_sig_mix(h, (uint64_t)(uintptr_t)bo->parent);
        h = exec_sync_sig_mix(
            h, (bo->is_subview != 0u && bo->parent != NULL)
                   ? (uint64_t)bo->parent->generation : 0ULL);
        h = exec_sync_sig_mix(h, (uint64_t)bo->is_subview);
        h = exec_sync_sig_mix(h, (uint64_t)bo->slot_index);
        h = exec_sync_sig_mix(h, (uint64_t)bo->partition);
        h = exec_sync_sig_mix(h, (uint64_t)litenpu_bo_memory_kind(bo));
        h = exec_sync_sig_mix(h, (uint64_t)litenpu_bo_alloc_flags(bo));
        h = exec_sync_sig_mix(h, overrides->slot_offsets[i]);
    }
    return h;
}

static litenpu_bo_t *exec_sync_slot_override_bo(
    const litenpu_rt_model_t          *model,
    const litenpu_rt_workspace_t      *ws,
    uint32_t                           slot,
    const litenpu_rt_slot_overrides_t *overrides,
    bool                               ws_ok)
{
    if (overrides != NULL && slot < (uint32_t)LITENPU_RT_MAX_SLOTS &&
        overrides->slot_bos[slot] != NULL) {
        return litenpu_rt_slot_bo_ex_checked(model, ws, slot, overrides,
                                             ws_ok);
    }
    return litenpu_rt_workspace_slot_bo_checked(ws, slot);
}

static bool exec_sync_cache_entry_live(
    const litenpu_rt_model_t          *model,
    const litenpu_rt_workspace_t      *ws,
    const litenpu_sync_cache_range_t  *ranges,
    const litenpu_rt_slot_overrides_t *overrides,
    bool                               ws_ok,
    const litenpu_sync_cache_entry_t  *entry)
{
    uint32_t i;

    if (entry->range_count > (uint32_t)LITENPU_SYNC_CACHE_RANGES ||
        entry->range_off > (uint32_t)LITENPU_SYNC_CACHE_RANGES ||
        entry->range_count > ((uint32_t)LITENPU_SYNC_CACHE_RANGES -
                              entry->range_off)) {
        return false;
    }
    if (ranges == NULL) {
        return false;
    }
    for (i = 0u; i < entry->range_count; ++i) {
        const litenpu_sync_cache_range_t *r =
            &ranges[entry->range_off + i];
        litenpu_bo_t *bo;

        if (r->size_bytes == 0ULL ||
            r->dir == 0u || (r->dir & ~EXEC_SYNC_DIR_MASK) != 0u) {
            return false;
        }
        bo = exec_sync_slot_override_bo(model, ws, r->slot, overrides, ws_ok);
        if (bo == NULL || bo->in_use == 0u ||
            exec_bo_skip_host_sync(bo) ||
            r->offset_bytes > bo->size_bytes ||
            r->size_bytes > (bo->size_bytes - r->offset_bytes)) {
            return false;
        }
        if (bo->is_subview != 0u) {
            if (bo->parent == NULL || bo->parent->in_use == 0u ||
                bo->sub_offset > bo->parent->size_bytes ||
                bo->size_bytes > (bo->parent->size_bytes - bo->sub_offset)) {
                return false;
            }
        }
    }
    return true;
}

static const litenpu_sync_cache_entry_t *exec_sync_cache_lookup(
    litenpu_rt_sync_state_t *sync,
    const litenpu_rt_model_t *model,
    const litenpu_rt_workspace_t *ws,
    const litenpu_rt_slot_overrides_t *overrides,
    bool ws_ok,
    uint64_t override_sig,
    uint32_t step_begin,
    uint32_t step_end,
    uint32_t dir_flags,
    uint32_t skip_slot_mask,
    const lp_loaded_package_t *loaded,
    const litenpu_rt_sync_cache_view_t *view,
    const litenpu_sync_cache_range_t **ranges_out)
{
    const litenpu_sync_cache_entry_t *cache;
    uint32_t                          bind_version;
    uint32_t                          i;

    if (ranges_out != NULL) {
        *ranges_out = view->ranges;
    }
    cache = view->entries;
    if (cache == NULL) {
        return NULL;
    }
    bind_version = view->bind_version;
    for (i = 0u; i < (uint32_t)LITENPU_SYNC_CACHE_ENTRIES; ++i) {
        const litenpu_sync_cache_entry_t *entry = &cache[i];

        if (entry->valid == 0u ||
            entry->model != model ||
            entry->pkg != (const void *)((loaded != NULL) ? loaded->pkg : NULL) ||
            entry->bind_version != bind_version ||
            entry->skip_sync_mask != skip_slot_mask ||
            entry->override_sig != override_sig ||
            entry->step_begin != step_begin ||
            entry->step_end != step_end ||
            entry->dir_flags != dir_flags) {
            continue;
        }
        if (!exec_sync_cache_entry_live(model, ws, view->ranges, overrides,
                                        ws_ok, entry)) {
            litenpu_rt_sync_state_cache_entry_invalidate(sync, i);
            return NULL;
        }
        return entry;
    }
    return NULL;
}

static void exec_sync_cache_reserve(
    litenpu_rt_sync_state_t *sync,
    exec_sync_recorder_t    *rec)
{
    uint32_t entry_idx = 0u;
    uint32_t range_start = 0u;

    if (sync == NULL ||
        !litenpu_rt_sync_state_cache_reserve(sync, &entry_idx, &range_start)) {
        litenpu_drv_memzero(rec, sizeof(*rec));
        return;
    }
    litenpu_drv_memzero(rec, sizeof(*rec));
    rec->sync        = sync;
    rec->entry_idx   = entry_idx;
    rec->range_start = range_start;
    rec->active      = true;
}

static void exec_sync_cache_abort(
    exec_sync_recorder_t *rec)
{
    if (rec != NULL && rec->active && rec->sync != NULL) {
        litenpu_rt_sync_state_set_range_used(rec->sync, rec->range_start);
        rec->active = false;
    }
}

static bool exec_sync_cache_range_less(
    const litenpu_sync_cache_range_t *a,
    const litenpu_sync_cache_range_t *b)
{
    if (a->slot != b->slot) {
        return a->slot < b->slot;
    }
    if (a->dir != b->dir) {
        return a->dir < b->dir;
    }
    if (a->offset_bytes != b->offset_bytes) {
        return a->offset_bytes < b->offset_bytes;
    }
    if (a->size_bytes != b->size_bytes) {
        return a->size_bytes < b->size_bytes;
    }
    return false;
}

/*
 * Coalesce captured cache ranges in place (same slot + direction: overlapping
 * or adjacent). Raw access lists can contain dozens of repeated range entries
 * for one output slot; storing the merged set keeps the bounded sync-range
 * cache reusable across all batch/async slots while replay reproduces the exact
 * same coalesced BO_SYNC bytes/calls. `range_count_before` preserves the
 * pre-coalesce accepted range count in replay metrics.
 */
static uint32_t exec_sync_cache_coalesce_ranges(
    litenpu_rt_sync_state_t *sync,
    uint32_t                 range_start,
    uint32_t                 count)
{
    const litenpu_sync_cache_range_t *ranges;
    uint32_t                          i;
    uint32_t                          out;

    if (count <= 1u) {
        return count;
    }
    ranges = litenpu_rt_sync_state_ranges_const(sync);
    if (ranges == NULL) {
        return count;
    }
    for (i = 1u; i < count; ++i) {
        litenpu_sync_cache_range_t key = ranges[range_start + i];
        uint32_t                    j = i;
        while (j > 0u &&
               exec_sync_cache_range_less(&key,
                                          &ranges[range_start + j - 1u])) {
            litenpu_sync_cache_range_t prev = ranges[range_start + j - 1u];
            litenpu_rt_sync_state_range_store(sync, range_start + j, &prev);
            --j;
        }
        litenpu_rt_sync_state_range_store(sync, range_start + j, &key);
    }
    out = 1u;
    for (i = 1u; i < count; ++i) {
        litenpu_sync_cache_range_t cur = ranges[range_start + i];
        litenpu_sync_cache_range_t prev = ranges[range_start + out - 1u];
        if (prev.slot == cur.slot && prev.dir == cur.dir) {
            uint64_t prev_end = prev.offset_bytes + prev.size_bytes;
            uint64_t cur_end  = cur.offset_bytes + cur.size_bytes;
            if (prev_end >= prev.offset_bytes &&
                cur.offset_bytes <= prev_end) {
                if (cur_end > prev_end) {
                    prev.size_bytes = cur_end - prev.offset_bytes;
                    litenpu_rt_sync_state_range_store(
                        sync, range_start + out - 1u, &prev);
                }
                continue;
            }
        }
        litenpu_rt_sync_state_range_store(sync, range_start + out, &cur);
        out += 1u;
    }
    return out;
}

static void exec_sync_cache_store(
    exec_sync_recorder_t *rec,
    const litenpu_rt_model_t *model,
    uint64_t override_sig,
    uint32_t step_begin,
    uint32_t step_end,
    uint32_t dir_flags,
    uint32_t skip_slot_mask)
{
    litenpu_rt_sync_state_t    *sync;
    litenpu_sync_cache_entry_t  entry;
    const lp_loaded_package_t  *loaded;

    if (rec == NULL || !rec->active || rec->sync == NULL) {
        return;
    }
    sync = rec->sync;
    if (rec->overflow) {
        litenpu_rt_sync_state_set_range_used(sync, rec->range_start);
        rec->active = false;
        return;
    }
    litenpu_drv_memzero(&entry, sizeof(entry));
    if (rec->range_added > 0u) {
        rec->range_added = exec_sync_cache_coalesce_ranges(
            sync, rec->range_start, rec->range_added);
    }
    loaded = (model != NULL) ? litenpu_rt_model_get_loaded(model) : NULL;
    entry.model             = model;
    entry.pkg               = (const void *)((loaded != NULL) ? loaded->pkg : NULL);
    entry.bind_version      = litenpu_rt_sync_state_bind_version(sync);
    entry.skip_sync_mask    = skip_slot_mask;
    entry.step_begin        = step_begin;
    entry.step_end          = step_end;
    entry.dir_flags         = dir_flags;
    entry.override_sig      = override_sig;
    entry.range_off         = rec->range_start;
    entry.range_count       = rec->range_added;
    entry.range_count_before = rec->range_count_before;
    entry.skipped_immutable = rec->skipped_immutable;
    entry.skipped_onchip    = rec->skipped_onchip;
    entry.skipped_zero      = rec->skipped_zero;
    entry.skipped_unused    = rec->skipped_unused;
    entry.valid             = 1u;
    litenpu_rt_sync_state_cache_entry_store(sync, rec->entry_idx, &entry);
    litenpu_rt_sync_state_set_range_used(
        sync, rec->range_start + rec->range_added);
    rec->active = false;
}

static bool exec_sync_pure_hw_precheck(
    const litenpu_rt_model_t     *model,
    const litenpu_rt_workspace_t *ws,
    uint32_t                      step_begin,
    uint32_t                      step_end,
    uint32_t                      dir,
    bool                          input_pre_synced)
{
    const lp_loaded_package_t *loaded = litenpu_rt_model_get_loaded(model);
    uint32_t                   slot_count;
    uint32_t                   j;

    if (loaded == NULL || loaded->plan_cache == NULL ||
        !loaded->plan_cache->plan_info.pure_hw_single_seg) {
        return false;
    }
    slot_count = litenpu_rt_model_slot_count(model);
    if (slot_count > (uint32_t)LITENPU_RT_MAX_SLOTS) {
        return false;
    }
    for (j = 0u; j < loaded->step_count; ++j) {
        const lp_step_t *step;
        lp_step_t        step_scratch;
        uint32_t         a;
        int              rc;

        rc = exec_model_step_ref(model, j, &step, &step_scratch);
        if (rc != LITENPU_OK) {
            return false;
        }
        if (step->kind != (uint8_t)LP_STEP_COMPUTE_HW ||
            step->access_count == 0u) {
            return false;
        }
        for (a = 0u; a < step->access_count; ++a) {
            const lp_access_t       *access;
            lp_access_t              access_scratch;
            const litenpu_rt_slot_t *ms;
            uint32_t                 slot;
            litenpu_bo_t            *bo;

            rc = exec_model_access_ref(model, step->access_offset + a,
                                       &access, &access_scratch);
            if (rc != LITENPU_OK) {
                return false;
            }
            slot = (uint32_t)access->buffer_slot;
            if (slot >= slot_count) {
                return false;
            }
            ms = litenpu_rt_model_get_slot(model, slot);
            if (ms == NULL) {
                return false;
            }
            if (litenpu_rt_owner_is_model_owned(ms->owner_class) ||
                ms->space_id == (uint8_t)LITENPU_SPACE_ONCHIP) {
                continue;
            }
            if (j < step_begin || j >= step_end) {
                continue;
            }
            bo = litenpu_rt_workspace_slot_bo_checked(ws, slot);
            if (bo == NULL || exec_bo_is_onchip(bo) ||
                access->byte_len == 0u ||
                (uint64_t)access->byte_offset > bo->size_bytes ||
                (uint64_t)access->byte_len >
                    (bo->size_bytes - (uint64_t)access->byte_offset)) {
                return false;
            }
            if ((dir & (uint32_t)LITENPU_SYNC_TO_DEV) != 0u &&
                !input_pre_synced &&
                ms->owner_class == (uint8_t)LP_BUF_OWNER_INPUT &&
                (access->mode == (uint8_t)LP_ACCESS_READ ||
                 access->mode == (uint8_t)LP_ACCESS_RW)) {
                uint32_t j2;

                for (j2 = 0u; j2 < j; ++j2) {
                    const lp_step_t *prev;
                    lp_step_t        prev_scratch;
                    uint32_t         a2;

                    rc = exec_model_step_ref(model, j2, &prev, &prev_scratch);
                    if (rc != LITENPU_OK) {
                        return false;
                    }
                    for (a2 = 0u; a2 < prev->access_count; ++a2) {
                        const lp_access_t *prev_acc;
                        lp_access_t        prev_acc_scratch;

                        rc = exec_model_access_ref(
                            model, prev->access_offset + a2,
                            &prev_acc, &prev_acc_scratch);
                        if (rc != LITENPU_OK) {
                            return false;
                        }
                        if ((uint32_t)prev_acc->buffer_slot == slot &&
                            exec_ranges_overlap(
                                (uint64_t)prev_acc->byte_offset,
                                (uint64_t)prev_acc->byte_len,
                                (uint64_t)access->byte_offset,
                                (uint64_t)access->byte_len)) {
                            return false;
                        }
                    }
                }
            }
        }
    }
    return true;
}

static int exec_sync_pure_hw_run(
    litenpu_range_sync_plan_t          *plan,
    const litenpu_rt_model_t           *model,
    const litenpu_rt_workspace_t       *ws,
    const litenpu_rt_slot_overrides_t  *overrides,
    bool                                ws_ok,
    uint32_t                            step_begin,
    uint32_t                            step_end,
    uint32_t                            dir,
    bool                                input_pre_synced,
    litenpu_range_sync_metrics_t       *acc,
    bool                                collect_metrics,
    exec_sync_recorder_t               *rec)
{
    uint32_t slot_count = litenpu_rt_model_slot_count(model);
    uint32_t i;

    for (i = step_begin; i < step_end; ++i) {
        const lp_step_t *step;
        lp_step_t        step_scratch;
        uint32_t         a;
        int              rc;

        rc = exec_model_step_ref(model, i, &step, &step_scratch);
        if (rc != LITENPU_OK) {
            return rc;
        }
        if (step->kind != (uint8_t)LP_STEP_COMPUTE_HW) {
            continue;
        }
        for (a = 0u; a < step->access_count; ++a) {
            const lp_access_t       *access;
            lp_access_t              access_scratch;
            const litenpu_rt_slot_t *ms;
            litenpu_bo_t            *bo;
            uint32_t                 slot;

            rc = exec_model_access_ref(model, step->access_offset + a,
                                       &access, &access_scratch);
            if (rc != LITENPU_OK) {
                return rc;
            }
            slot = (uint32_t)access->buffer_slot;
            if (slot >= slot_count) {
                return LITENPU_ERR_BOUNDS;
            }
            ms = litenpu_rt_model_get_slot(model, slot);
            if (ms == NULL) {
                return LITENPU_ERR_BOUNDS;
            }
            if (litenpu_rt_owner_is_model_owned(ms->owner_class) ||
                ms->space_id == (uint8_t)LITENPU_SPACE_ONCHIP) {
                continue;
            }
            bo = litenpu_rt_slot_bo_ex_checked(model, ws, slot, overrides,
                                               ws_ok);
            if (bo == NULL) {
                return LITENPU_ERR_INVALID_ARG;
            }
            if ((dir & (uint32_t)LITENPU_SYNC_TO_DEV) != 0u &&
                (access->mode == (uint8_t)LP_ACCESS_READ ||
                 access->mode == (uint8_t)LP_ACCESS_RW) &&
                ms->owner_class == (uint8_t)LP_BUF_OWNER_INPUT &&
                !input_pre_synced) {
                uint64_t base_off = litenpu_rt_slot_override_offset(overrides,
                                                                     slot);
                uint64_t bo_off = (uint64_t)access->byte_offset;
                uint64_t bo_rel;

                if (bo_off < base_off) {
                    return LITENPU_ERR_BOUNDS;
                }
                bo_rel = bo_off - base_off;
                if (bo_rel > bo->size_bytes ||
                    (uint64_t)access->byte_len >
                        (bo->size_bytes - bo_rel)) {
                    return LITENPU_ERR_BOUNDS;
                }
                rc = exec_sync_plan_add_slot(
                    plan, slot, bo_rel,
                    (uint64_t)access->byte_len,
                    (uint32_t)LITENPU_SYNC_TO_DEV,
                    ws_ok, acc, collect_metrics, rec);
                if (rc != LITENPU_OK) {
                    return rc;
                }
            }
            if ((dir & (uint32_t)LITENPU_SYNC_FROM_DEV) != 0u &&
                (access->mode == (uint8_t)LP_ACCESS_WRITE ||
                 access->mode == (uint8_t)LP_ACCESS_RW) &&
                ms->owner_class == (uint8_t)LP_BUF_OWNER_OUTPUT) {
                uint64_t base_off = litenpu_rt_slot_override_offset(overrides,
                                                                     slot);
                uint64_t bo_off = (uint64_t)access->byte_offset;
                uint64_t bo_rel;

                if (bo_off < base_off) {
                    return LITENPU_ERR_BOUNDS;
                }
                bo_rel = bo_off - base_off;
                if (bo_rel > bo->size_bytes ||
                    (uint64_t)access->byte_len >
                        (bo->size_bytes - bo_rel)) {
                    return LITENPU_ERR_BOUNDS;
                }
                rc = exec_sync_plan_add_slot(
                    plan, slot, bo_rel, (uint64_t)access->byte_len,
                    (uint32_t)LITENPU_SYNC_FROM_DEV,
                    ws_ok, acc, collect_metrics, rec);
                if (rc != LITENPU_OK) {
                    return rc;
                }
            }
        }
    }
    return LITENPU_OK;
}

static int exec_sync_workspace_steps_impl(
    const litenpu_rt_model_t             *model,
    const litenpu_rt_workspace_t         *ws,
    litenpu_rt_sync_state_t              *sync_state,
    uint32_t                              step_begin,
    uint32_t                              step_end,
    uint32_t                              dir,
    bool                                  input_pre_synced,
    const litenpu_rt_slot_overrides_t    *slot_overrides,
    bool                                  ws_ok,
    const litenpu_rt_hot_view_t      *view,
    const litenpu_rt_sync_cache_view_t *cache_view,
    litenpu_range_sync_metrics_t         *metrics_out)
{
    litenpu_range_sync_plan_t       plan;
    litenpu_range_sync_metrics_t    acc;
    exec_sync_recorder_t            rec;
    litenpu_rt_hot_view_t       local_view = {0};
    const litenpu_sync_cache_entry_t *cache_entry = NULL;
    const litenpu_sync_cache_range_t *ranges = NULL;
    const lp_loaded_package_t      *loaded;
    litenpu_device_t               *dev;
    bool                            collect_metrics = (metrics_out != NULL);
    bool                            cache_eligible;
    bool                            cache_build = false;
    bool                            use_fast_pure_hw = false;
    uint64_t                        override_sig;
    uint32_t                        skip_slot_mask = 0u;
    uint32_t                        dir_flags;
    uint32_t                        model_slot_count;
    uint32_t                        ws_slot_count;
    uint32_t                        i;
    int                             rc;

    LITENPU_TEST_EXEC_SYNC_INC(litenpu_test_exec_sync_workspace_steps_calls);
    if (metrics_out != NULL) {
        litenpu_drv_memzero(metrics_out, sizeof(*metrics_out));
    }
    if (model == NULL || ws == NULL) {
        return exec_sync_error(metrics_out, LITENPU_ERR_NULL_PTR);
    }
    if (view == NULL) {
        litenpu_rt_hot_view_get(model, ws, &local_view);
        view = &local_view;
    }
    loaded = view->loaded;
    dev    = view->device;
    if (dev == NULL || !view->model_initialized ||
        loaded == NULL || !view->workspace_initialized ||
        view->workspace_model != model) {
        return exec_sync_error(metrics_out, LITENPU_ERR_INVALID_ARG);
    }
    if (dir == 0u || (dir & ~EXEC_SYNC_DIR_MASK) != 0u) {
        return exec_sync_error(metrics_out, LITENPU_ERR_INVALID_ARG);
    }
    if (step_begin > step_end || step_end > loaded->step_count) {
        return exec_sync_error(metrics_out, LITENPU_ERR_INVALID_ARG);
    }

    if (collect_metrics) {
        litenpu_drv_memzero(&acc, sizeof(acc));
    }
    litenpu_drv_memzero(&rec, sizeof(rec));
    if (slot_overrides != NULL) {
        skip_slot_mask = slot_overrides->skip_sync_mask;
    }
    dir_flags = dir |
        (input_pre_synced ? (uint32_t)EXEC_SYNC_CACHE_DIR_PRESYNCED : 0u);
    model_slot_count = view->model_slot_count;
    ws_slot_count    = view->workspace_slot_count;
    override_sig = exec_sync_override_signature(slot_overrides,
                                                model_slot_count);
    cache_eligible = ws_ok &&
        ws_slot_count <= (uint32_t)LITENPU_RT_MAX_SLOTS &&
        model_slot_count <= (uint32_t)LITENPU_RT_MAX_SLOTS;

    if (cache_eligible) {
        litenpu_rt_sync_cache_view_t local_cache_view;

        if (cache_view == NULL) {
            litenpu_rt_sync_state_cache_view(sync_state, &local_cache_view);
            cache_view = &local_cache_view;
        }
        cache_entry = exec_sync_cache_lookup(sync_state, model, ws,
                                             slot_overrides, ws_ok,
                                             override_sig, step_begin, step_end,
                                             dir_flags, skip_slot_mask,
                                             loaded, cache_view, &ranges);
        if (cache_entry != NULL) {
            uint32_t ri;

            LITENPU_TEST_EXEC_SYNC_INC(litenpu_test_exec_sync_cache_hits);
            litenpu_range_sync_plan_init_ex(&plan, dev, model, ws,
                                            slot_overrides, skip_slot_mask);
            plan.skipped_immutable = cache_entry->skipped_immutable;
            plan.skipped_onchip    = cache_entry->skipped_onchip;
            plan.skipped_zero      = cache_entry->skipped_zero;
            plan.skipped_unused    = cache_entry->skipped_unused;
            if (ranges == NULL) {
                return exec_sync_finish(metrics_out, &acc,
                                        LITENPU_ERR_INVALID_ARG);
            }
            for (ri = 0u; ri < cache_entry->range_count; ++ri) {
                const litenpu_sync_cache_range_t *r =
                    &ranges[cache_entry->range_off + ri];
                litenpu_bo_t *bo = exec_sync_slot_override_bo(
                    model, ws, r->slot, slot_overrides, ws_ok);

                if (bo == NULL || bo->in_use == 0u) {
                    return exec_sync_finish(metrics_out, &acc,
                                            LITENPU_ERR_INVALID_ARG);
                }
                rc = litenpu_range_sync_plan_add_resolved_prevalidated(
                    &plan, bo, r->slot, r->offset_bytes, r->size_bytes,
                    r->dir);
                if (rc == LITENPU_ERR_POOL_EXHAUSTED) {
                    rc = exec_sync_plan_flush(&plan,
                                              collect_metrics ? &acc : NULL,
                                              collect_metrics, NULL);
                    if (rc != LITENPU_OK) {
                        return exec_sync_finish(metrics_out, &acc, rc);
                    }
                    rc = litenpu_range_sync_plan_add_resolved_prevalidated(
                        &plan, bo, r->slot, r->offset_bytes, r->size_bytes,
                        r->dir);
                }
                if (rc != LITENPU_OK) {
                    return exec_sync_finish(metrics_out, &acc, rc);
                }
            }
            plan.range_count_before = cache_entry->range_count_before;
            rc = exec_sync_plan_flush(&plan, collect_metrics ? &acc : NULL,
                                      collect_metrics, NULL);
            return exec_sync_finish(metrics_out, &acc, rc);
        }
        LITENPU_TEST_EXEC_SYNC_INC(litenpu_test_exec_sync_cache_misses);
        cache_build = true;
        exec_sync_cache_reserve(sync_state, &rec);
    }
    litenpu_range_sync_plan_init_ex(&plan, dev, model, ws,
                                    slot_overrides, skip_slot_mask);

    /* First validation/skip-accounting pass: required for metrics or once when
     * building the static schedule cache; skipped on warm cache hits. */
    if (collect_metrics || cache_build) {
        LITENPU_TEST_EXEC_SYNC_INC(
            litenpu_test_exec_sync_first_validation_calls);
        for (i = step_begin; i < step_end; ++i) {
            const lp_step_t *step;
            lp_step_t        step_scratch;
            uint32_t         a;

            rc = exec_model_step_ref(model, i, &step, &step_scratch);
            if (rc != LITENPU_OK) {
                if (cache_build) {
                    exec_sync_cache_abort(&rec);
                }
                return exec_sync_finish(metrics_out, &acc, rc);
            }
            if (step->kind != (uint8_t)LP_STEP_COMPUTE_HW ||
                step->access_count == 0u) {
                continue;
            }
            for (a = 0u; a < step->access_count; ++a) {
                const lp_access_t       *access;
                lp_access_t              access_scratch;
                const litenpu_rt_slot_t *ms;
                bool                     legacy_needed;
                uint32_t                 slot;

                rc = exec_model_access_ref(model, step->access_offset + a,
                                           &access, &access_scratch);
                if (rc != LITENPU_OK) {
                    if (cache_build) {
                        exec_sync_cache_abort(&rec);
                    }
                    return exec_sync_finish(metrics_out, &acc, rc);
                }
                switch (access->mode) {
                case (uint8_t)LP_ACCESS_READ:
                    legacy_needed = ((dir & (uint32_t)LITENPU_SYNC_TO_DEV) != 0u);
                    break;
                case (uint8_t)LP_ACCESS_WRITE:
                case (uint8_t)LP_ACCESS_RW:
                    legacy_needed = ((dir & EXEC_SYNC_DIR_MASK) != 0u);
                    break;
                default:
                    if (cache_build) {
                        exec_sync_cache_abort(&rec);
                    }
                    return exec_sync_finish(metrics_out, &acc,
                                            LITENPU_ERR_BAD_PLAN);
                }
                slot = (uint32_t)access->buffer_slot;
                if (slot >= model_slot_count) {
                    if (cache_build) {
                        exec_sync_cache_abort(&rec);
                    }
                    return exec_sync_finish(metrics_out, &acc,
                                            LITENPU_ERR_BOUNDS);
                }
                ms = litenpu_rt_model_get_slot(model, slot);
                if (ms == NULL) {
                    if (cache_build) {
                        exec_sync_cache_abort(&rec);
                    }
                    return exec_sync_finish(metrics_out, &acc,
                                            LITENPU_ERR_BOUNDS);
                }
                if (litenpu_rt_owner_is_model_owned(ms->owner_class) ||
                    ms->space_id == (uint8_t)LITENPU_SPACE_ONCHIP) {
                    if (legacy_needed) {
                        rc = exec_sync_plan_add_slot(
                            &plan, slot, (uint64_t)access->byte_offset,
                            (uint64_t)access->byte_len, dir, ws_ok,
                            collect_metrics ? &acc : NULL, collect_metrics,
                            &rec);
                        if (rc != LITENPU_OK) {
                            if (cache_build) {
                                exec_sync_cache_abort(&rec);
                            }
                            return exec_sync_finish(metrics_out, &acc, rc);
                        }
                    }
                }
            }
        }
    }

    if (cache_build) {
        use_fast_pure_hw = exec_sync_pure_hw_precheck(
            model, ws, step_begin, step_end, dir, input_pre_synced);
    }

    if (use_fast_pure_hw) {
        rc = exec_sync_pure_hw_run(&plan, model, ws, slot_overrides, ws_ok,
                                   step_begin, step_end, dir, input_pre_synced,
                                   collect_metrics ? &acc : NULL,
                                   collect_metrics, &rec);
        if (rc != LITENPU_OK) {
            exec_sync_cache_abort(&rec);
            return exec_sync_finish(metrics_out, &acc, rc);
        }
    } else {
        for (i = step_begin; i < step_end; ++i) {
            const lp_step_t *step;
            lp_step_t        step_scratch;
            uint32_t         a;

            rc = exec_model_step_ref(model, i, &step, &step_scratch);
            if (rc != LITENPU_OK) {
                if (cache_build) {
                    exec_sync_cache_abort(&rec);
                }
                return exec_sync_finish(metrics_out, &acc, rc);
            }
            if (step->kind != (uint8_t)LP_STEP_COMPUTE_HW) {
                continue;
            }
            if (step->access_count == 0u) {
                if ((dir & (uint32_t)LITENPU_SYNC_TO_DEV) != 0u) {
                    if (!input_pre_synced) {
                        rc = exec_fallback_input_to_dev(
                            model, ws, slot_overrides, ws_ok, i, &plan,
                            collect_metrics ? &acc : NULL, collect_metrics,
                            &rec);
                        if (rc != LITENPU_OK) {
                            if (cache_build) {
                                exec_sync_cache_abort(&rec);
                            }
                            return exec_sync_finish(metrics_out, &acc, rc);
                        }
                    }
                    rc = exec_fallback_cpu_writes_to_dev(
                        model, ws, slot_overrides, ws_ok, i, &plan,
                        collect_metrics ? &acc : NULL, collect_metrics, &rec);
                    if (rc != LITENPU_OK) {
                        if (cache_build) {
                            exec_sync_cache_abort(&rec);
                        }
                        return exec_sync_finish(metrics_out, &acc, rc);
                    }
                }
                if ((dir & (uint32_t)LITENPU_SYNC_FROM_DEV) != 0u) {
                    rc = exec_fallback_slots_for_owner(
                        model, ws, slot_overrides, ws_ok,
                        (uint8_t)LP_BUF_OWNER_OUTPUT,
                        (uint32_t)LITENPU_SYNC_FROM_DEV, &plan,
                        collect_metrics ? &acc : NULL, collect_metrics, &rec);
                    if (rc != LITENPU_OK) {
                        if (cache_build) {
                            exec_sync_cache_abort(&rec);
                        }
                        return exec_sync_finish(metrics_out, &acc, rc);
                    }
                    rc = exec_cpu_boundary_add_spans(
                        model, i, false, (uint32_t)LITENPU_SYNC_FROM_DEV,
                        ws_ok, &plan, collect_metrics ? &acc : NULL,
                        collect_metrics, &rec);
                    if (rc != LITENPU_OK) {
                        if (cache_build) {
                            exec_sync_cache_abort(&rec);
                        }
                        return exec_sync_finish(metrics_out, &acc, rc);
                    }
                }
                continue;
            }
            for (a = 0u; a < step->access_count; ++a) {
                const lp_access_t       *access;
                lp_access_t              access_scratch;
                const litenpu_rt_slot_t *ms;
                litenpu_bo_t            *bo;
                uint32_t                 slot;
                bool                     need_to = false;
                bool                     need_from = false;
                uint32_t                 eff_dir;

                rc = exec_model_access_ref(model, step->access_offset + a,
                                           &access, &access_scratch);
                if (rc != LITENPU_OK) {
                    if (cache_build) {
                        exec_sync_cache_abort(&rec);
                    }
                    return exec_sync_finish(metrics_out, &acc, rc);
                }
                slot = (uint32_t)access->buffer_slot;
                if (slot >= model_slot_count) {
                    if (cache_build) {
                        exec_sync_cache_abort(&rec);
                    }
                    return exec_sync_finish(metrics_out, &acc,
                                            LITENPU_ERR_BOUNDS);
                }
                ms = litenpu_rt_model_get_slot(model, slot);
                if (ms == NULL) {
                    if (cache_build) {
                        exec_sync_cache_abort(&rec);
                    }
                    return exec_sync_finish(metrics_out, &acc,
                                            LITENPU_ERR_BOUNDS);
                }
                if (litenpu_rt_owner_is_model_owned(ms->owner_class) ||
                    ms->space_id == (uint8_t)LITENPU_SPACE_ONCHIP) {
                    continue;
                }
                bo = litenpu_rt_slot_bo_ex_checked(model, ws, slot,
                                                   slot_overrides, ws_ok);
                if (bo == NULL || exec_bo_is_onchip(bo)) {
                    if ((dir & (uint32_t)LITENPU_SYNC_TO_DEV) != 0u &&
                        (access->mode == (uint8_t)LP_ACCESS_READ ||
                         access->mode == (uint8_t)LP_ACCESS_RW)) {
                        if (ms->owner_class == (uint8_t)LP_BUF_OWNER_INPUT &&
                            !input_pre_synced) {
                            need_to = true;
                        } else {
                            bool overlap = false;
                            rc = exec_cpu_boundary_overlap(
                                model, i, true, slot,
                                (uint64_t)access->byte_offset,
                                (uint64_t)access->byte_len, &overlap);
                            if (rc != LITENPU_OK) {
                                if (cache_build) {
                                    exec_sync_cache_abort(&rec);
                                }
                                return exec_sync_finish(metrics_out, &acc, rc);
                            }
                            need_to = overlap;
                        }
                    }
                    if ((dir & (uint32_t)LITENPU_SYNC_FROM_DEV) != 0u &&
                        (access->mode == (uint8_t)LP_ACCESS_WRITE ||
                         access->mode == (uint8_t)LP_ACCESS_RW)) {
                        if (ms->owner_class == (uint8_t)LP_BUF_OWNER_OUTPUT) {
                            need_from = true;
                        } else {
                            bool overlap = false;
                            rc = exec_cpu_boundary_overlap(
                                model, i, false, slot,
                                (uint64_t)access->byte_offset,
                                (uint64_t)access->byte_len, &overlap);
                            if (rc != LITENPU_OK) {
                                if (cache_build) {
                                    exec_sync_cache_abort(&rec);
                                }
                                return exec_sync_finish(metrics_out, &acc, rc);
                            }
                            need_from = overlap;
                        }
                    }
                    eff_dir = (need_to ? (uint32_t)LITENPU_SYNC_TO_DEV : 0u) |
                              (need_from ? (uint32_t)LITENPU_SYNC_FROM_DEV : 0u);
                    if (eff_dir != 0u) {
                        rc = exec_sync_plan_add_slot(
                            &plan, slot, (uint64_t)access->byte_offset,
                            (uint64_t)access->byte_len, eff_dir, ws_ok,
                            collect_metrics ? &acc : NULL, collect_metrics,
                            &rec);
                        if (rc != LITENPU_OK) {
                            if (cache_build) {
                                exec_sync_cache_abort(&rec);
                            }
                            return exec_sync_finish(metrics_out, &acc, rc);
                        }
                    }
                    continue;
                }
                if (access->byte_len == 0u) {
                    if ((dir & (uint32_t)LITENPU_SYNC_TO_DEV) != 0u &&
                        (access->mode == (uint8_t)LP_ACCESS_READ ||
                         access->mode == (uint8_t)LP_ACCESS_RW) &&
                        ms->owner_class == (uint8_t)LP_BUF_OWNER_INPUT &&
                        !input_pre_synced) {
                        need_to = true;
                    }
                    if ((dir & (uint32_t)LITENPU_SYNC_FROM_DEV) != 0u &&
                        (access->mode == (uint8_t)LP_ACCESS_WRITE ||
                         access->mode == (uint8_t)LP_ACCESS_RW) &&
                        ms->owner_class == (uint8_t)LP_BUF_OWNER_OUTPUT) {
                        need_from = true;
                    }
                    eff_dir = (need_to ? (uint32_t)LITENPU_SYNC_TO_DEV : 0u) |
                              (need_from ? (uint32_t)LITENPU_SYNC_FROM_DEV : 0u);
                    if (eff_dir != 0u) {
                        uint64_t base_off = litenpu_rt_slot_override_offset(
                            slot_overrides, slot);
                        uint64_t bo_off = (uint64_t)access->byte_offset;
                        if (bo_off < base_off) {
                            if (cache_build) {
                                exec_sync_cache_abort(&rec);
                            }
                            return exec_sync_finish(metrics_out, &acc,
                                                    LITENPU_ERR_BOUNDS);
                        }
                        rc = exec_sync_plan_add_slot(
                            &plan, slot, bo_off - base_off,
                            0ULL, eff_dir, ws_ok,
                            collect_metrics ? &acc : NULL, collect_metrics,
                            &rec);
                        if (rc != LITENPU_OK) {
                            if (cache_build) {
                                exec_sync_cache_abort(&rec);
                            }
                            return exec_sync_finish(metrics_out, &acc, rc);
                        }
                    }
                    continue;
                }
                {
                    exec_trk_acc_t info;

                    rc = exec_trk_resolve_access(model, ws, slot_overrides,
                                                 ws_ok, access, &info);
                    if (rc != LITENPU_OK) {
                        if (cache_build) {
                            exec_sync_cache_abort(&rec);
                        }
                        return exec_sync_finish(metrics_out, &acc, rc);
                    }
                    if (!info.trackable) {
                        continue;
                    }
                    if ((dir & (uint32_t)LITENPU_SYNC_TO_DEV) != 0u &&
                        (access->mode == (uint8_t)LP_ACCESS_READ ||
                         access->mode == (uint8_t)LP_ACCESS_RW)) {
                        bool initial_host =
                            (ms->owner_class == (uint8_t)LP_BUF_OWNER_INPUT &&
                             !input_pre_synced);
                        rc = exec_trk_compute_to_range(
                            model, ws, slot_overrides, ws_ok, info.root, i,
                            slot, info.slot_base, initial_host,
                            info.root_start, info.root_end, &plan,
                            collect_metrics ? &acc : NULL, collect_metrics,
                            &rec);
                        if (rc != LITENPU_OK) {
                            if (cache_build) {
                                exec_sync_cache_abort(&rec);
                            }
                            return exec_sync_finish(metrics_out, &acc, rc);
                        }
                    }
                    if ((dir & (uint32_t)LITENPU_SYNC_FROM_DEV) != 0u &&
                        (access->mode == (uint8_t)LP_ACCESS_WRITE ||
                         access->mode == (uint8_t)LP_ACCESS_RW)) {
                        if (ms->owner_class == (uint8_t)LP_BUF_OWNER_OUTPUT) {
                            uint64_t base_off = litenpu_rt_slot_override_offset(
                                slot_overrides, slot);
                            uint64_t bo_off = (uint64_t)access->byte_offset;
                            uint64_t bo_rel;
                            if (bo_off < base_off) {
                                if (cache_build) {
                                    exec_sync_cache_abort(&rec);
                                }
                                return exec_sync_finish(metrics_out, &acc,
                                                        LITENPU_ERR_BOUNDS);
                            }
                            bo_rel = bo_off - base_off;
                            if (bo_rel > bo->size_bytes ||
                                (uint64_t)access->byte_len >
                                    (bo->size_bytes - bo_rel)) {
                                if (cache_build) {
                                    exec_sync_cache_abort(&rec);
                                }
                                return exec_sync_finish(metrics_out, &acc,
                                                        LITENPU_ERR_BOUNDS);
                            }
                            rc = exec_sync_plan_add_slot(
                                &plan, slot, bo_rel,
                                (uint64_t)access->byte_len,
                                (uint32_t)LITENPU_SYNC_FROM_DEV, ws_ok,
                                collect_metrics ? &acc : NULL,
                                collect_metrics, &rec);
                        } else {
                            rc = exec_trk_compute_from_range(
                                model, ws, slot_overrides, ws_ok, info.root, i,
                                slot, info.slot_base, info.root_start,
                                info.root_end, &plan,
                                collect_metrics ? &acc : NULL,
                                collect_metrics, &rec);
                        }
                        if (rc != LITENPU_OK) {
                            if (cache_build) {
                                exec_sync_cache_abort(&rec);
                            }
                            return exec_sync_finish(metrics_out, &acc, rc);
                        }
                    }
                }
            }
        }
    }

    rc = exec_sync_plan_flush(&plan, collect_metrics ? &acc : NULL,
                              collect_metrics, &rec);
    if (cache_build) {
        if (rc == LITENPU_OK) {
            exec_sync_cache_store(&rec, model, override_sig, step_begin, step_end,
                                  dir_flags, skip_slot_mask);
        } else {
            exec_sync_cache_abort(&rec);
        }
    }
    return exec_sync_finish(metrics_out, &acc, rc);
}

static bool exec_sync_sidecar_mismatch(
    const litenpu_rt_model_t     *model,
    const litenpu_rt_workspace_t *ws,
    const litenpu_rt_sync_state_t *sync_state,
    const litenpu_rt_hot_view_t  *view)
{
    if (model == NULL || ws == NULL || view->device == NULL ||
        !view->model_initialized || !view->workspace_initialized ||
        view->workspace_model != model) {
        return false;
    }
    return (sync_state == NULL ||
            view->sync != (const litenpu_rt_sync_state_t *)sync_state);
}

static int exec_sync_steps_entry(
    const litenpu_rt_model_t             *model,
    const litenpu_rt_workspace_t         *ws,
    litenpu_rt_sync_state_t              *sync_state,
    uint32_t                              step_begin,
    uint32_t                              step_end,
    uint32_t                              dir,
    const litenpu_rt_slot_overrides_t    *slot_overrides,
    litenpu_range_sync_metrics_t         *metrics_out,
    const litenpu_rt_hot_view_t          *view)
{
    litenpu_rt_hot_view_t local_view;
    bool ws_ok;

    if (view == NULL) {
        litenpu_rt_hot_view_get(model, ws, &local_view);
        view = &local_view;
    }
    ws_ok = (model != NULL && ws != NULL &&
             view->model_initialized && view->workspace_initialized &&
             view->workspace_model == model)
        ? litenpu_rt_workspace_sync_begin(ws)
        : false;
    if (exec_sync_sidecar_mismatch(model, ws, sync_state, view)) {
        return exec_sync_error(metrics_out, LITENPU_ERR_INVALID_ARG);
    }
    return exec_sync_workspace_steps_impl(model, ws, sync_state, step_begin,
                                          step_end, dir, false, slot_overrides,
                                          ws_ok, view, NULL, metrics_out);
}

int litenpu_exec_sync_workspace_steps_ex(
    const litenpu_rt_model_t             *model,
    const litenpu_rt_workspace_t         *ws,
    litenpu_rt_sync_state_t              *sync_state,
    uint32_t                              step_begin,
    uint32_t                              step_end,
    uint32_t                              dir,
    const litenpu_rt_slot_overrides_t    *slot_overrides,
    litenpu_range_sync_metrics_t         *metrics_out)
{
    return exec_sync_steps_entry(model, ws, sync_state, step_begin, step_end,
                                 dir, slot_overrides, metrics_out, NULL);
}

int litenpu_exec_sync_workspace_steps(
    const litenpu_rt_model_t     *model,
    const litenpu_rt_workspace_t *ws,
    litenpu_rt_sync_state_t      *sync_state,
    uint32_t                      step_begin,
    uint32_t                      step_end,
    uint32_t                      dir,
    litenpu_range_sync_metrics_t *metrics_out)
{
    return exec_sync_steps_entry(model, ws, sync_state, step_begin, step_end,
                                 dir, NULL, metrics_out, NULL);
}

int litenpu_exec_sync_workspace_ex(
    const litenpu_rt_model_t             *model,
    const litenpu_rt_workspace_t         *ws,
    litenpu_rt_sync_state_t              *sync_state,
    uint32_t                              dir,
    const litenpu_rt_slot_overrides_t    *slot_overrides)
{
    litenpu_rt_hot_view_t view;
    uint32_t step_end = 0u;

    litenpu_rt_hot_view_get(model, ws, &view);
    if (view.model_initialized && view.loaded != NULL) {
        step_end = view.loaded->step_count;
    }
    return exec_sync_steps_entry(model, ws, sync_state, 0u, step_end, dir,
                                 slot_overrides, NULL, &view);
}

/* Segment Graph Build & Cache Helpers ---------------------------------------------------------- */

static bool exec_device_is_kernel_backend(const litenpu_device_t *dev)
{
    return litenpu_sched_is_kernel_backend(dev);
}

#define EXEC_PLAN_KERNEL_RELOC_MASK \
    ((uint32_t)LITENPU_PLAN_CACHE_FLAG_WIDTH64_RELOC | \
     (uint32_t)LITENPU_PLAN_CACHE_FLAG_OP_SET_BASE)

static uint32_t exec_loaded_kernel_reloc_flags_slow(
    const lp_loaded_package_t *loaded)
{
    uint32_t flags = 0u;
    uint32_t i;

    if (loaded == NULL) {
        return 0u;
    }
    for (i = 0u; i < loaded->reloc_count; ++i) {
        lp_reloc_t rel;
        litenpu_drv_memzero(&rel, sizeof(rel));
        if (lp_load_read_reloc(loaded, i, &rel) == LITENPU_OK &&
            rel.width == (uint8_t)LP_RELOC_WIDTH_64) {
            flags |= (uint32_t)LITENPU_PLAN_CACHE_FLAG_WIDTH64_RELOC;
            return flags;
        }
    }
    if (loaded->templates_raw != NULL &&
        (loaded->templates_bytes % (uint32_t)LP_HWD_BYTES) == 0u) {
        uint32_t count = loaded->templates_bytes / (uint32_t)LP_HWD_BYTES;
        for (i = 0u; i < count; ++i) {
            const uint8_t *desc = loaded->templates_raw +
                (size_t)i * (size_t)LP_HWD_BYTES;
            uint32_t w15 = lp_hwd_load_le32(
                desc + (size_t)LP_HWD_FIELD_ADDR_SPACE_CFG_OFFSET);
            if (lp_hwd_get_addr_space_cfg_opcode(w15) ==
                (uint32_t)LP_HWD_DESC_OPCODE_OP_SET_BASE) {
                flags |= (uint32_t)LITENPU_PLAN_CACHE_FLAG_OP_SET_BASE;
                break;
            }
        }
    }
    return flags;
}

static inline uint32_t exec_loaded_kernel_reloc_flags(
    const lp_loaded_package_t *loaded)
{
    if (loaded != NULL && loaded->plan_cache != NULL) {
        return loaded->plan_cache->flags & EXEC_PLAN_KERNEL_RELOC_MASK;
    }
    return exec_loaded_kernel_reloc_flags_slow(loaded);
}

static void exec_desc_strip_set_base_payload(uint8_t *desc)
{
    uint32_t words[LP_HWD_FIELD_COUNT];

    lp_hwd_desc_unpack(desc, words);
    if (lp_hwd_get_field_word(words, (uint32_t)LP_HWD_FIELD_IN_BASE_WORD) != 0u ||
        lp_hwd_get_field_word(words, (uint32_t)LP_HWD_FIELD_WEIGHT_BASE_WORD) != 0u) {
        lp_hwd_set_field_word(words, (uint32_t)LP_HWD_FIELD_IN_BASE_WORD, 0u);
        lp_hwd_set_field_word(words, (uint32_t)LP_HWD_FIELD_WEIGHT_BASE_WORD, 0u);
        lp_hwd_desc_pack(words, desc);
    }
}

int litenpu_exec_canonicalize_kernel_templates(
    const litenpu_rt_model_t *model,
    uint8_t                  *templates,
    uint32_t                  templates_len)
{
    const lp_loaded_package_t *loaded;
    uint32_t                   num_descs;
    uint32_t                   i;

    if (model == NULL || templates == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    loaded = litenpu_rt_model_get_loaded(model);
    if (loaded == NULL) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (!exec_device_is_kernel_backend(litenpu_rt_model_get_device(model))) {
        return LITENPU_OK;
    }
    if (templates_len != loaded->templates_bytes) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if ((templates_len % (uint32_t)LP_HWD_BYTES) != 0u) {
        return LITENPU_ERR_BAD_PLAN;
    }
    num_descs = templates_len / (uint32_t)LP_HWD_BYTES;
    for (i = 0u; i < num_descs; ++i) {
        uint8_t *desc = templates + (size_t)i * (size_t)LP_HWD_BYTES;
        uint32_t raw_w15 = lp_hwd_load_le32(
            desc + (size_t)LP_HWD_FIELD_ADDR_SPACE_CFG_OFFSET);
        if (lp_hwd_get_addr_space_cfg_opcode(raw_w15) ==
            (uint32_t)LP_HWD_DESC_OPCODE_OP_SET_BASE) {
            exec_desc_strip_set_base_payload(desc);
        }
    }
    return LITENPU_OK;
}

static bool exec_reloc_buf_find_entry(
    lp_reloc_binding_reloc_t *relocs,
    uint32_t                  count,
    uint32_t                  template_index,
    uint32_t                 *slot_out)
{
    uint32_t lo = 0u;
    uint32_t hi = count;

    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        uint32_t idx = relocs[mid].template_index;
        if (idx == template_index) {
            *slot_out = mid;
            return true;
        }
        if (idx < template_index) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    return false;
}

/*
 * Populate the canonical raw UAPI graph reloc table for a kernel-mode
 * segment. Runtime-relocated width32 TILE fields are already binding-relative
 * and are NOT re-emitted (no double translation). Every OP_SET_BASE template
 * carries one canonical width64 reloc; the compiler template's address payload
 * is stripped to address-free zero (the kernel resolves the base from the
 * submit binding + optional BASE_PLUS_OFFSET window delta). Plan width64 reloc
 * kind/offset semantics are preserved for ABS_BASE / BASE_PLUS_OFFSET.
 */
static int exec_prepare_kernel_uapi_relocs(
    const lp_loaded_package_t     *loaded,
    const uint8_t                 *relocated_templates,
    uint32_t                       seg_off,
    uint32_t                       seg_len,
    lp_reloc_binding_reloc_t      *reloc_buf,
    uint32_t                       reloc_cap,
    uint32_t                      *reloc_count_out)
{
    uint32_t num_descs;
    uint32_t set_base_count = 0u;
    uint32_t slot = 0u;
    uint32_t i;
    int      rc;

    if (reloc_count_out != NULL) {
        *reloc_count_out = 0u;
    }
    if (loaded == NULL || relocated_templates == NULL ||
        (seg_off % (uint32_t)LP_HWD_BYTES) != 0u ||
        (seg_len % (uint32_t)LP_HWD_BYTES) != 0u) {
        return LITENPU_ERR_BAD_PLAN;
    }
    num_descs = seg_len / (uint32_t)LP_HWD_BYTES;
    if (num_descs == 0u) {
        return LITENPU_OK;
    }
    /* Pass 1: cheap w15 scan/count of OP_SET_BASE descriptors (no mutation). */
    for (i = 0u; i < num_descs; ++i) {
        const uint8_t *desc = relocated_templates +
            (size_t)(seg_off + i * (uint32_t)LP_HWD_BYTES);
        uint32_t w15 = lp_hwd_load_le32(
            desc + (size_t)LP_HWD_FIELD_ADDR_SPACE_CFG_OFFSET);
        uint32_t opcode = lp_hwd_get_addr_space_cfg_opcode(w15);

        if (opcode == (uint32_t)LP_HWD_DESC_OPCODE_OP_SET_BASE) {
            uint32_t space = lp_hwd_get_addr_space_cfg_op_space_id(w15);
            if (!lp_reloc_binding_space_bindable(space)) {
                return LITENPU_ERR_BAD_PLAN;
            }
            if (set_base_count == 0xFFFFFFFFu) {
                return LITENPU_ERR_BAD_PLAN;
            }
            set_base_count++;
        }
    }
    if (set_base_count == 0u) {
        return LITENPU_OK;
    }
    if (reloc_buf == NULL || set_base_count > reloc_cap) {
        return LITENPU_ERR_NO_MEM;
    }
    /* Pass 2: descriptor-order canonical placeholders + strip address payload. */
    slot = 0u;
    for (i = 0u; i < num_descs; ++i) {
        uint8_t *desc = (uint8_t *)(uintptr_t)(
            relocated_templates + (size_t)(seg_off + i * (uint32_t)LP_HWD_BYTES));
        uint32_t raw_w15 = lp_hwd_load_le32(
            desc + (size_t)LP_HWD_FIELD_ADDR_SPACE_CFG_OFFSET);
        uint32_t opcode = lp_hwd_get_addr_space_cfg_opcode(raw_w15);
        uint32_t words[LP_HWD_FIELD_COUNT];
        uint32_t w15;
        uint32_t space;

        if (opcode != (uint32_t)LP_HWD_DESC_OPCODE_OP_SET_BASE) {
            continue;
        }
        lp_hwd_desc_unpack(desc, words);
        w15 = lp_hwd_get_field_word(words, (uint32_t)LP_HWD_FIELD_ADDR_SPACE_CFG_WORD);
        space = lp_hwd_get_addr_space_cfg_op_space_id(w15);
        litenpu_drv_memzero(&reloc_buf[slot], sizeof(reloc_buf[slot]));
        reloc_buf[slot].template_index = i;
        reloc_buf[slot].field_offset =
            (uint32_t)LP_HW_TILE_DESC_RELOC64_SET_BASE_OFFSET;
        reloc_buf[slot].offset = 0ULL;
        reloc_buf[slot].width = (uint8_t)LP_RELOC_WIDTH_64;
        reloc_buf[slot].kind = (uint8_t)LP_RELOC_KIND_ABS_BASE;
        reloc_buf[slot].space_id = (uint8_t)space;
        reloc_buf[slot].flags = 0u;
        reloc_buf[slot].reserved = 0u;
        slot++;
        if (lp_hwd_get_field_word(words, (uint32_t)LP_HWD_FIELD_IN_BASE_WORD) != 0u ||
            lp_hwd_get_field_word(words, (uint32_t)LP_HWD_FIELD_WEIGHT_BASE_WORD) != 0u) {
            lp_hwd_set_field_word(words, (uint32_t)LP_HWD_FIELD_IN_BASE_WORD, 0u);
            lp_hwd_set_field_word(words, (uint32_t)LP_HWD_FIELD_WEIGHT_BASE_WORD, 0u);
            lp_hwd_desc_pack(words, desc);
        }
    }
    /* Pass 3: apply plan width64 relocation kind / BASE_PLUS_OFFSET delta. */
    for (i = 0u; i < loaded->reloc_count; ++i) {
        lp_reloc_t rel;
        uint64_t   rel_off;

        litenpu_drv_memzero(&rel, sizeof(rel));
        rc = lp_load_read_reloc(loaded, i, &rel);
        if (rc != LITENPU_OK) {
            return rc;
        }
        if (rel.width != (uint8_t)LP_RELOC_WIDTH_64) {
            continue;
        }
        rel_off = (uint64_t)rel.template_byte_offset;
        if (rel_off < (uint64_t)seg_off ||
            rel_off >= (uint64_t)seg_off + (uint64_t)seg_len) {
            continue;
        }
        {
            uint64_t seg_rel = rel_off - (uint64_t)seg_off;
            uint32_t desc_index = (uint32_t)(seg_rel / (uint64_t)LP_HWD_BYTES);
            uint32_t field_offset = (uint32_t)(seg_rel % (uint64_t)LP_HWD_BYTES);
            if (desc_index >= num_descs ||
                field_offset != (uint32_t)LP_HW_TILE_DESC_RELOC64_SET_BASE_OFFSET ||
                !lp_reloc_binding_kind_valid(rel.kind) ||
                rel.flags != 0u ||
                !exec_reloc_buf_find_entry(reloc_buf, set_base_count,
                                           desc_index, &slot)) {
                return LITENPU_ERR_BAD_PLAN;
            }
            reloc_buf[slot].kind = (uint8_t)rel.kind;
            reloc_buf[slot].offset =
                (rel.kind == (uint8_t)LP_RELOC_KIND_BASE_PLUS_OFFSET)
                    ? (uint64_t)rel.bo_byte_offset : 0ULL;
        }
    }
    if (reloc_count_out != NULL) {
        *reloc_count_out = set_base_count;
    }
    return LITENPU_OK;
}

static int exec_build_segment_graph(
    const lp_loaded_package_t     *loaded,
    const uint8_t                 *relocated_templates,
    uint32_t                       seg_off,
    uint32_t                       seg_len,
    const litenpu_binding_table_t *bindings,
    bool                           kernel_backend,
    lp_reloc_binding_reloc_t      *uapi_reloc_buf,
    uint32_t                       uapi_reloc_cap,
    litenpu_cmd_graph_t           *graph_out)
{
    uint32_t reloc_count = 0u;
    int      rc;

    litenpu_drv_memzero(graph_out, sizeof(*graph_out));
    graph_out->descs = (litenpu_hw_tile_desc_t *)(const void *)(
        relocated_templates + seg_off);
    graph_out->desc_bo              = NULL;
    graph_out->num_descs           = seg_len / (uint32_t)LP_HW_TILE_DESC_BYTES;
    graph_out->max_descs           = graph_out->num_descs;
    graph_out->relocs              = NULL;
    graph_out->num_relocs          = 0u;
    graph_out->max_relocs          = 0u;
    graph_out->required_features   =
        loaded->header.required_features;
    graph_out->used_space_mask     = (uint32_t)bindings->valid_mask;
    graph_out->finalized           = true;
    if (!kernel_backend) {
        return LITENPU_OK;
    }
    rc = exec_prepare_kernel_uapi_relocs(loaded, relocated_templates,
                                         seg_off, seg_len,
                                         uapi_reloc_buf, uapi_reloc_cap,
                                         &reloc_count);
    if (rc != LITENPU_OK) {
        return rc;
    }
    if (reloc_count > 0u) {
        graph_out->uapi_relocs = uapi_reloc_buf;
        graph_out->num_uapi_relocs = reloc_count;
    }
    return LITENPU_OK;
}

/* Pure-HW Single-Segment Graph Build ----------------------------------------------------------- */

int litenpu_exec_build_hw_graph_cached(
    const litenpu_rt_model_t      *model,
    const uint8_t                 *relocated_templates,
    uint32_t                       templates_len,
    const litenpu_binding_table_t *bindings,
    lp_reloc_binding_reloc_t      *uapi_reloc_buf,
    uint32_t                       uapi_reloc_cap,
    litenpu_cmd_graph_t           *graph_out)
{
    litenpu_exec_plan_info_t info;
    const lp_loaded_package_t *loaded;
    litenpu_device_t         *dev;
    uint32_t                 tbytes;
    uint64_t                 seg_end;
    bool                     kernel_backend;
    int                      rc;

    if (model == NULL || bindings == NULL || graph_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    litenpu_drv_memzero(graph_out, sizeof(*graph_out));
    loaded = litenpu_rt_model_get_loaded(model);
    if (loaded == NULL) {
        return LITENPU_ERR_INVALID_ARG;
    }
    tbytes = loaded->templates_bytes;
    if (templates_len != tbytes || (tbytes > 0u && relocated_templates == NULL)) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if (loaded->plan_cache != NULL) {
        info = loaded->plan_cache->plan_info;
    } else {
        rc = litenpu_exec_inspect_plan(model, &info);
        if (rc != LITENPU_OK) {
            return rc;
        }
    }
    if (!info.pure_hw_single_seg || info.first_segment_bytes == 0u) {
        return LITENPU_ERR_UNSUPPORTED_OP;
    }
    seg_end = (uint64_t)info.first_segment_offset_bytes +
              (uint64_t)info.first_segment_bytes;
    if (seg_end > (uint64_t)templates_len ||
        (info.first_segment_offset_bytes % (uint32_t)LP_HW_TILE_DESC_BYTES) != 0u ||
        (info.first_segment_bytes % (uint32_t)LP_HW_TILE_DESC_BYTES) != 0u) {
        return LITENPU_ERR_BAD_PLAN;
    }
    kernel_backend = false;
    {
        uint32_t reloc_flags = exec_loaded_kernel_reloc_flags(loaded);
        if ((reloc_flags & EXEC_PLAN_KERNEL_RELOC_MASK) != 0u) {
            dev = litenpu_rt_model_get_device(model);
            kernel_backend = exec_device_is_kernel_backend(dev);
            if (kernel_backend &&
                (reloc_flags & (uint32_t)LITENPU_PLAN_CACHE_FLAG_WIDTH64_RELOC) != 0u &&
                templates_len > 0u) {
                rc = litenpu_exec_canonicalize_kernel_templates(
                    model, (uint8_t *)(uintptr_t)relocated_templates,
                    templates_len);
                if (rc != LITENPU_OK) {
                    return rc;
                }
            }
        }
    }
    rc = exec_build_segment_graph(loaded, relocated_templates,
                                  info.first_segment_offset_bytes,
                                  info.first_segment_bytes,
                                  bindings, kernel_backend,
                                  uapi_reloc_buf, uapi_reloc_cap,
                                  graph_out);
    return rc;
}

/* Serial Execution ----------------------------------------------------------------------------- */

int litenpu_exec_run_sync_cached_view(
    litenpu_rt_model_t                    *model,
    litenpu_rt_workspace_t                *ws,
    litenpu_rt_sync_state_t               *sync_state,
    const uint8_t                         *relocated_templates,
    uint32_t                               templates_len,
    const litenpu_binding_table_t         *bindings,
    uint32_t                               preferred_core,
    uint32_t                               flags,
    uint32_t                               timeout_ms,
    const litenpu_rt_slot_overrides_t     *slot_overrides,
    litenpu_runner_t                      *graph_cache_owner,
    const litenpu_template_key_cache_t    *template_cache,
    const litenpu_rt_hot_view_t           *view_hint,
    lp_reloc_binding_reloc_t              *uapi_reloc_buf,
    uint32_t                               uapi_reloc_cap,
    litenpu_run_stats_t                   *stats_out)
{
    litenpu_device_t         *dev;
    const lp_loaded_package_t *loaded;
    litenpu_exec_plan_info_t  info;
    uint32_t                  tbytes;
    uint32_t                  eff_timeout_ms;
    uint64_t                  t0;
    uint64_t                  t1;
    uint64_t                  hw_cyc = 0ULL;
    uint64_t                  stl_cyc = 0ULL;
    uint64_t                  g100;
    bool                      force_cpu;
    bool                      input_pre_synced;
    bool                      kernel_backend = false;
    bool                      ws_ok;
    uint32_t                  nslots;
    uint32_t                  i;
    uint32_t                  seg_cache_idx = 0u;
    litenpu_rt_hot_view_t local_view;
    const litenpu_rt_hot_view_t *view_ptr;
    litenpu_rt_sync_cache_view_t cache_view;
    bool                      cache_view_ready;
    int                       rc;

    if (stats_out != NULL) {
        litenpu_drv_memzero(stats_out, sizeof(*stats_out));
    }
    if (model == NULL || ws == NULL || sync_state == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if ((flags & ~((uint32_t)LITENPU_EXEC_FLAG_FORCE_CPU |
                   (uint32_t)LITENPU_EXEC_FLAG_INPUT_PRE_SYNCED)) != 0u) {
        return LITENPU_ERR_INVALID_ARG;
    }
    force_cpu = ((flags & (uint32_t)LITENPU_EXEC_FLAG_FORCE_CPU) != 0u);
    input_pre_synced =
        !force_cpu &&
        ((flags & (uint32_t)LITENPU_EXEC_FLAG_INPUT_PRE_SYNCED) != 0u);
    if (view_hint != NULL) {
        view_ptr = view_hint;
    } else {
        litenpu_rt_hot_view_get(model, ws, &local_view);
        view_ptr = &local_view;
    }
    loaded = view_ptr->loaded;
    dev    = view_ptr->device;
    if (dev == NULL || !view_ptr->model_initialized ||
        loaded == NULL || !view_ptr->workspace_initialized ||
        view_ptr->workspace_model != model) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (view_ptr->sync != (const litenpu_rt_sync_state_t *)sync_state) {
        return LITENPU_ERR_INVALID_ARG;
    }
    nslots = view_ptr->model_slot_count;
    tbytes = loaded->templates_bytes;
    if (loaded->plan_cache != NULL) {
        info = loaded->plan_cache->plan_info;
    } else {
        rc = litenpu_exec_inspect_plan(model, &info);
        if (rc != LITENPU_OK) {
            return rc;
        }
    }
    if (!force_cpu && info.hw_layers > 0u) {
        if (bindings == NULL) {
            return LITENPU_ERR_NULL_PTR;
        }
        if (templates_len != tbytes) {
            return LITENPU_ERR_BAD_PLAN;
        }
        if (tbytes > 0u && relocated_templates == NULL) {
            return LITENPU_ERR_NULL_PTR;
        }
    } else {
        if (relocated_templates != NULL && templates_len != tbytes) {
            return LITENPU_ERR_BAD_PLAN;
        }
        if (templates_len != 0u && templates_len != tbytes) {
            return LITENPU_ERR_BAD_PLAN;
        }
    }
    if (!force_cpu && info.hw_layers > 0u && tbytes > 0u) {
        uint32_t reloc_flags = exec_loaded_kernel_reloc_flags(loaded);
        if ((reloc_flags & EXEC_PLAN_KERNEL_RELOC_MASK) != 0u) {
            kernel_backend = exec_device_is_kernel_backend(dev);
            if (kernel_backend &&
                (reloc_flags & (uint32_t)LITENPU_PLAN_CACHE_FLAG_WIDTH64_RELOC) != 0u) {
                /* Canonicalize before any kernel graph-key CRC computation so warm
                 * caller-static/non-cacheable descriptor buffers produce a stable key. */
                rc = litenpu_exec_canonicalize_kernel_templates(
                    model, (uint8_t *)(uintptr_t)relocated_templates, templates_len);
                if (rc != LITENPU_OK) {
                    return rc;
                }
            }
        }
    }
    cache_view_ready =
        view_ptr->workspace_slot_count <= (uint32_t)LITENPU_RT_MAX_SLOTS &&
        view_ptr->model_slot_count <= (uint32_t)LITENPU_RT_MAX_SLOTS;
    ws_ok = litenpu_rt_workspace_sync_begin_cache_view(
        ws, cache_view_ready ? sync_state : NULL,
        cache_view_ready ? &cache_view : NULL);
    cache_view_ready = ws_ok && cache_view_ready;
    eff_timeout_ms = (timeout_ms != 0u)
        ? timeout_ms
        : ((dev->default_timeout_ms != 0u)
               ? dev->default_timeout_ms
               : (uint32_t)EXEC_DEFAULT_TIMEOUT_MS);
    t0 = (dev->ops != NULL && dev->ops->now_us != NULL)
        ? dev->ops->now_us(dev->bctx)
        : 0ULL;

    i = 0u;
    while (i < loaded->step_count) {
        const lp_step_t *step;
        lp_step_t        step_scratch;

        rc = exec_model_step_ref_loaded(model, loaded, i, &step, &step_scratch);
        if (rc != LITENPU_OK) {
            return rc;
        }
        if (step->kind == (uint8_t)LP_STEP_COMPUTE_HW && !force_cpu) {
            uint32_t             seg_off = step->template_offset;
            uint32_t             seg_len = step->template_size;
            uint32_t             j = i + 1u;
            const lp_op_record_t *first_rec = NULL;
            lp_op_record_t       first_rec_scratch = {0};
            bool                 first_needs_prepass = false;
            litenpu_cmd_graph_t  graph;
            litenpu_submit_opts_t opts;
            litenpu_fence_t      fence;
            uint64_t             seg_hw = 0ULL;
            uint64_t             seg_stl = 0ULL;
            uint32_t             cache_ordinal = seg_cache_idx;

            if (info.pure_hw_single_seg) {
                /* Single contiguous pure-HW segment with no prepasses is
                 * precomputed by plan inspection; avoid re-scanning every step
                 * and op record on each inference. */
                if (seg_off != info.first_segment_offset_bytes) {
                    return LITENPU_ERR_BAD_PLAN;
                }
                seg_len = info.first_segment_bytes;
                j = loaded->step_count;
                first_needs_prepass = false;
            } else {
                rc = exec_model_op_record_ref(model, i, &first_rec,
                                              &first_rec_scratch);
                if (rc != LITENPU_OK) {
                    return rc;
                }
                rc = litenpu_exec_hw_prepass_needed(first_rec,
                                                    &first_needs_prepass);
                if (rc != LITENPU_OK) {
                    return rc;
                }
                while (j < loaded->step_count) {
                    const lp_step_t *next;
                    lp_step_t        next_scratch;
                    const lp_op_record_t *next_rec;
                    lp_op_record_t   next_rec_scratch;
                    bool             next_needs_prepass = false;
                    rc = exec_model_step_ref(model, j, &next, &next_scratch);
                    if (rc != LITENPU_OK) {
                        return rc;
                    }
                    if (next->kind != (uint8_t)LP_STEP_COMPUTE_HW) {
                        break;
                    }
                    if (next->template_offset != seg_off + seg_len) {
                        break;
                    }
                    rc = exec_model_op_record_ref(model, j, &next_rec,
                                                  &next_rec_scratch);
                    if (rc != LITENPU_OK) {
                        return rc;
                    }
                    rc = litenpu_exec_hw_prepass_needed(next_rec,
                                                        &next_needs_prepass);
                    if (rc != LITENPU_OK) {
                        return rc;
                    }
                    /* Split before a next step that requires a CPU prepass. */
                    if (next_needs_prepass) {
                        break;
                    }
                    seg_len += next->template_size;
                    j++;
                }
            }
            if ((seg_off % (uint32_t)LP_HW_TILE_DESC_BYTES) != 0u ||
                (seg_len % (uint32_t)LP_HW_TILE_DESC_BYTES) != 0u ||
                (uint64_t)seg_off + (uint64_t)seg_len > (uint64_t)templates_len) {
                return LITENPU_ERR_BAD_PLAN;
            }
            if (first_needs_prepass) {
                rc = exec_hw_prepass_materialize(model, ws, slot_overrides,
                                                 ws_ok, i, step, first_rec);
                if (rc != LITENPU_OK) {
                    return rc;
                }
            }
            rc = exec_sync_workspace_steps_impl(model, ws, sync_state, i, j,
                                                LITENPU_SYNC_TO_DEV,
                                                input_pre_synced,
                                                slot_overrides, ws_ok, view_ptr,
                                                cache_view_ready
                                                    ? &cache_view : NULL,
                                                NULL);
            if (rc != LITENPU_OK) {
                return rc;
            }
            seg_cache_idx += 1u;
            rc = exec_build_segment_graph(
                loaded, relocated_templates, seg_off, seg_len, bindings,
                kernel_backend,
                uapi_reloc_buf, uapi_reloc_cap, &graph);
            if (rc != LITENPU_OK) {
                return rc;
            }
            {
                bool cache_entry_present = false;
                bool handle_reused = false;
                rc = litenpu_runner_kernel_graph_cache_prepare(
                    dev, graph_cache_owner, cache_ordinal,
                    relocated_templates, templates_len, seg_off, seg_len,
                    bindings, template_cache, loaded,
                    &cache_entry_present, &handle_reused, &graph);
                if (rc != LITENPU_OK) {
                    return rc;
                }
                litenpu_submit_opts_init_default(&opts);
                opts.preferred_core = (preferred_core == LITENPU_CORE_ANY)
                    ? view_ptr->workspace_core_id
                    : preferred_core;
                opts.flags          = (uint32_t)LITENPU_SUBMIT_FLAG_KEEP_BASES;
                litenpu_drv_memzero(&fence, sizeof(fence));
                rc = litenpu_submit_graph(dev, &graph, bindings, &opts, &fence);
                if (rc != LITENPU_OK) {
                    litenpu_runner_kernel_graph_cache_commit(
                        dev, graph_cache_owner, cache_ordinal, &graph, rc);
                    return rc;
                }
                if (cache_entry_present && !handle_reused) {
                    litenpu_runner_kernel_graph_cache_commit(
                        dev, graph_cache_owner, cache_ordinal, &graph, rc);
                }
                rc = litenpu_wait_with_stats(dev, fence, eff_timeout_ms,
                                             &seg_hw, &seg_stl);
                if (!cache_entry_present) {
                    litenpu_runner_kernel_graph_cache_release_uncached(
                        dev, graph_cache_owner, cache_ordinal, &graph);
                }
                if (rc != LITENPU_OK) {
                    return rc;
                }
            }
            hw_cyc  += seg_hw;
            stl_cyc += seg_stl;
            rc = exec_sync_workspace_steps_impl(model, ws, sync_state, i, j,
                                                LITENPU_SYNC_FROM_DEV,
                                                false, slot_overrides, ws_ok,
                                                view_ptr,
                                                cache_view_ready
                                                    ? &cache_view : NULL,
                                                NULL);
            if (rc != LITENPU_OK) {
                return rc;
            }
            i = j;
            continue;
        }

        if (step->kind == (uint8_t)LP_STEP_SYNC_RANGE) {
            i++;
            continue;
        }
        if (step->kind == (uint8_t)LP_STEP_COMPACT_ROWS) {
            return LITENPU_ERR_UNSUPPORTED_OP;
        }
        {
            const lp_op_record_t      *oprec;
            lp_op_record_t             oprec_scratch;
            const uint8_t             *slot_ptrs[EXEC_MAX_CPU_SLOTS];
            litenpu_cpu_step_ctx_t     ctx;
            uint32_t                   k;

            rc = exec_model_op_record_ref(model, i, &oprec, &oprec_scratch);
            if (rc != LITENPU_OK) {
                return rc;
            }
            litenpu_drv_memzero(slot_ptrs, sizeof(slot_ptrs));
            for (k = 0u; k < nslots && k < EXEC_MAX_CPU_SLOTS; ++k) {
                litenpu_bo_t *bo = litenpu_rt_slot_bo_ex_checked(
                    model, ws, k, slot_overrides, ws_ok);
                if (bo != NULL &&
                    (litenpu_bo_is_device_only(bo) ||
                     litenpu_bo_memory_kind(bo) == LITENPU_MEM_KIND_IMPORTED_DMABUF)) {
                    return LITENPU_ERR_UNSUPPORTED_OP;
                }
                const uint8_t *host_base =
                    (bo != NULL && !exec_bo_skip_host_sync(bo))
                        ? (const uint8_t *)bo->host_ptr
                        : NULL;
                if (host_base != NULL && slot_overrides != NULL) {
                    uint64_t off = litenpu_rt_slot_override_offset(
                        slot_overrides, k);
                    if (off != 0ULL) {
                        if ((uintptr_t)host_base < (uintptr_t)off) {
                            host_base = NULL;
                        } else {
                            host_base = (const uint8_t *)(
                                (uintptr_t)host_base - (uintptr_t)off);
                        }
                    }
                }
                slot_ptrs[k] = host_base;
            }
            ctx.slot_ptrs  = slot_ptrs;
            ctx.slot_count = nslots;
            ctx.caps       = litenpu_rt_workspace_get_caps(ws);
            ctx.loaded     = loaded;
            ctx.step       = step;
            rc = litenpu_cpu_step_exec(oprec, &ctx);
            if (rc != LITENPU_OK) {
                return rc;
            }
        }
        i++;
    }

    t1 = (dev->ops != NULL && dev->ops->now_us != NULL)
        ? dev->ops->now_us(dev->bctx)
        : t0;
    if (stats_out != NULL) {
        stats_out->elapsed_us          = (t1 >= t0) ? (t1 - t0) : 0ULL;
        stats_out->hw_cycles           = hw_cyc;
        stats_out->stall_cycles        = stl_cyc;
        stats_out->logical_ops         = info.logical_ops;
        stats_out->padded_ops          = info.padded_ops;
        stats_out->total_layers        = info.total_layers;
        stats_out->hw_layers           = info.hw_layers;
        stats_out->cpu_fallback_layers = info.cpu_fallback_layers;
        if (stats_out->elapsed_us > 0ULL &&
            info.logical_ops > 0ULL &&
            stats_out->elapsed_us <= LITENPU_U64_DIV10_LIMIT) {
            g100 = exec_udiv64(info.logical_ops, stats_out->elapsed_us * 10ULL);
            stats_out->gops_x100 = (g100 > (uint64_t)EXEC_GOPS_X100_MAX)
                ? EXEC_GOPS_X100_MAX
                : (uint32_t)g100;
        }
    }
    return LITENPU_OK;
}

int litenpu_exec_run_sync_cached_ex(
    litenpu_rt_model_t                    *model,
    litenpu_rt_workspace_t                *ws,
    litenpu_rt_sync_state_t               *sync_state,
    const uint8_t                         *relocated_templates,
    uint32_t                               templates_len,
    const litenpu_binding_table_t         *bindings,
    uint32_t                               preferred_core,
    uint32_t                               flags,
    uint32_t                               timeout_ms,
    const litenpu_rt_slot_overrides_t     *slot_overrides,
    litenpu_runner_t                      *graph_cache_owner,
    const litenpu_template_key_cache_t    *template_cache,
    litenpu_run_stats_t                   *stats_out)
{
    return litenpu_exec_run_sync_cached_view(model, ws, sync_state,
                                             relocated_templates,
                                             templates_len, bindings,
                                             preferred_core, flags, timeout_ms,
                                             slot_overrides, graph_cache_owner,
                                             template_cache, NULL,
                                             NULL, 0u, stats_out);
}

int litenpu_exec_run_sync_cached(
    litenpu_rt_model_t                    *model,
    litenpu_rt_workspace_t                *ws,
    litenpu_rt_sync_state_t               *sync_state,
    const uint8_t                         *relocated_templates,
    uint32_t                               templates_len,
    const litenpu_binding_table_t         *bindings,
    uint32_t                               preferred_core,
    uint32_t                               flags,
    uint32_t                               timeout_ms,
    const litenpu_rt_slot_overrides_t     *slot_overrides,
    litenpu_runner_t                      *graph_cache_owner,
    litenpu_run_stats_t                   *stats_out)
{
    return litenpu_exec_run_sync_cached_ex(model, ws, sync_state,
                                            relocated_templates,
                                            templates_len, bindings,
                                            preferred_core, flags, timeout_ms,
                                            slot_overrides, graph_cache_owner,
                                            NULL, stats_out);
}

int litenpu_exec_run_sync(
    litenpu_rt_model_t               *model,
    litenpu_rt_workspace_t           *ws,
    litenpu_rt_sync_state_t          *sync_state,
    const uint8_t                    *relocated_templates,
    uint32_t                          templates_len,
    const litenpu_binding_table_t    *bindings,
    uint32_t                          preferred_core,
    uint32_t                          flags,
    uint32_t                          timeout_ms,
    litenpu_run_stats_t              *stats_out)
{
    return litenpu_exec_run_sync_ex(model, ws, sync_state,
                                    relocated_templates,
                                    templates_len, bindings, preferred_core,
                                    flags, timeout_ms, NULL, stats_out);
}

int litenpu_exec_run_sync_ex(
    litenpu_rt_model_t                    *model,
    litenpu_rt_workspace_t                *ws,
    litenpu_rt_sync_state_t               *sync_state,
    const uint8_t                         *relocated_templates,
    uint32_t                               templates_len,
    const litenpu_binding_table_t         *bindings,
    uint32_t                               preferred_core,
    uint32_t                               flags,
    uint32_t                               timeout_ms,
    const litenpu_rt_slot_overrides_t     *slot_overrides,
    litenpu_run_stats_t                   *stats_out)
{
    return litenpu_exec_run_sync_cached(model, ws, sync_state,
                                        relocated_templates,
                                        templates_len, bindings, preferred_core,
                                        flags, timeout_ms, slot_overrides,
                                        NULL, stats_out);
}
