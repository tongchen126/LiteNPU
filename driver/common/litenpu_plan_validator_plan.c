/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Freestanding C99 ExecutionPlan static dependency/conflict, tile-loop, raw
 * waits/access validation, source/name reference, and deterministic static
 * dispatch-order helpers (`litenpu_plan_validator_plan.c`).
 *
 * Zero allocation, zero libc/POSIX/OS dependencies, zero mutable global state.
 * Numeric constants and wire offsets come solely from the generated contract
 * headers `litenpu_plan_contract_gen.h` and `litenpu_hw_desc_contract_gen.h`
 * (source: `spec/plan_contract.json`).
 */

#include "litenpu_types.h"
#include "litenpu_plan.h"

#include "litenpu_plan_loader_internal.h"
#include "litenpu_plan_validator_internal.h"
/* Prior-Step Ancestor Closure Bitset Width --------------------------------------------------- */

#define LP_PV_CLOSURE_WORDS ((LP_MAX_STEPS + 31u) / 32u)

/* Array-Based Waits / Effective Dependencies / Conflict Helpers -------------------------------- */

static int lp_pv_step_effective_deps_array(
    const lp_step_t *step,
    uint32_t         step_index,
    const uint32_t  *waits_pool,
    uint32_t         waits_pool_count,
    uint32_t        *deps_out,
    uint32_t        *deps_count_out)
{
    uint32_t i;
    uint32_t base;
    uint32_t count;

    if (step == NULL || deps_count_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (step->waits_count > (uint32_t)LP_MAX_WAITS_PER_STEP) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if (step->waits_count > 0u) {
        if (waits_pool == NULL) {
            return LITENPU_ERR_NULL_PTR;
        }
        if ((uint64_t)step->waits_offset + (uint64_t)step->waits_count >
            (uint64_t)waits_pool_count) {
            return LITENPU_ERR_BAD_PLAN;
        }
    } else if (step->waits_offset > waits_pool_count) {
        return LITENPU_ERR_BAD_PLAN;
    }
    base = step->waits_offset;
    count = step->waits_count;
    if ((step->flags & LP_STEP_FLAG_EXPLICIT_DEPS) != 0u) {
        /* Authoritative waits list (empty means no dependencies). */
    } else if (count == 0u && step_index > 0u) {
        if (deps_out != NULL) {
            deps_out[0] = step_index - 1u;
        }
        *deps_count_out = 1u;
        return LITENPU_OK;
    }
    if (deps_out != NULL) {
        for (i = 0u; i < count; ++i) {
            deps_out[i] = waits_pool[base + i];
        }
    }
    *deps_count_out = count;
    return LITENPU_OK;
}

static int lp_pv_compute_closure_array(
    const lp_step_t *steps,
    uint32_t         step_count,
    const uint32_t  *waits_pool,
    uint32_t         waits_count,
    uint32_t         target,
    uint32_t        *bits)
{
    uint32_t deps[LP_MAX_WAITS_PER_STEP];
    uint32_t ndeps;
    uint32_t k;
    uint32_t words = (step_count + 31u) / 32u;
    int      rc;

    lp_ldi_bits_clear(bits, words);
    rc = lp_pv_step_effective_deps_array(&steps[target], target, waits_pool,
                                         waits_count, deps, &ndeps);
    if (rc != LITENPU_OK) {
        return rc;
    }
    for (k = 0u; k < ndeps; ++k) {
        if (deps[k] < target) {
            lp_ldi_bits_set(bits, deps[k]);
        }
    }
    if (target > 0u) {
        k = target;
        while (k > 0u) {
            uint32_t idx = k - 1u;
            if (lp_ldi_bits_test(bits, idx) != 0) {
                rc = lp_pv_step_effective_deps_array(&steps[idx], idx,
                                                     waits_pool, waits_count,
                                                     deps, &ndeps);
                if (rc != LITENPU_OK) {
                    return rc;
                }
                {
                    uint32_t d;
                    for (d = 0u; d < ndeps; ++d) {
                        if (deps[d] < idx) {
                            lp_ldi_bits_set(bits, deps[d]);
                        }
                    }
                }
            }
            k -= 1u;
        }
    }
    return LITENPU_OK;
}
int lp_plan_validate_waits(
    const lp_step_t *steps,
    uint32_t         step_count,
    const uint32_t  *waits_pool,
    uint32_t         waits_count)
{
    uint32_t idx;

    if (steps == NULL && step_count > 0u) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (waits_pool == NULL && waits_count > 0u) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (step_count > LP_MAX_STEPS) {
        return LITENPU_ERR_BAD_PACKAGE;
    }
    for (idx = 0u; idx < step_count; ++idx) {
        const lp_step_t *step = &steps[idx];
        uint32_t         w;
        if ((step->flags & LP_STEP_FLAGS_RESERVED_MASK) != 0u) {
            return LITENPU_ERR_BAD_PLAN;
        }
        if (step->waits_count > (uint32_t)LP_MAX_WAITS_PER_STEP) {
            return LITENPU_ERR_BAD_PLAN;
        }
        if ((uint64_t)step->waits_offset + (uint64_t)step->waits_count >
            (uint64_t)waits_count) {
            return LITENPU_ERR_BAD_PLAN;
        }
        for (w = 0u; w < step->waits_count; ++w) {
            uint32_t target = waits_pool[step->waits_offset + w];
            if (target >= step_count) {
                return LITENPU_ERR_BAD_PLAN;
            }
            if (target >= idx) {
                return LITENPU_ERR_BAD_PLAN;
            }
        }
    }
    return LITENPU_OK;
}

int lp_plan_step_effective_deps(
    const lp_step_t *steps,
    uint32_t         step_count,
    const uint32_t  *waits_pool,
    uint32_t         waits_count,
    uint32_t         step_index,
    uint32_t        *deps_out,
    uint32_t         deps_capacity,
    uint32_t        *deps_count_out)
{
    uint32_t deps[LP_MAX_WAITS_PER_STEP];
    uint32_t ndeps = 0u;
    uint32_t i;
    int      rc;

    if (deps_count_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *deps_count_out = 0u;
    if (steps == NULL && step_count > 0u) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (waits_pool == NULL && waits_count > 0u) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (step_index >= step_count) {
        return LITENPU_ERR_INVALID_ARG;
    }
    rc = lp_plan_validate_waits(steps, step_count, waits_pool, waits_count);
    if (rc != LITENPU_OK) {
        return rc;
    }
    rc = lp_pv_step_effective_deps_array(&steps[step_index], step_index,
                                         waits_pool, waits_count,
                                         deps, &ndeps);
    if (rc != LITENPU_OK) {
        return rc;
    }
    *deps_count_out = ndeps;
    if (ndeps > deps_capacity) {
        return LITENPU_ERR_BOUNDS;
    }
    if (ndeps > 0u) {
        if (deps_out == NULL) {
            return LITENPU_ERR_NULL_PTR;
        }
        for (i = 0u; i < ndeps; ++i) {
            deps_out[i] = deps[i];
        }
    }
    return LITENPU_OK;
}

static int lp_pv_validate_access_entry(
    const lp_access_t      *access,
    const lp_buffer_slot_t *buffers,
    uint32_t                buffer_count,
    int                     is_stage)
{
    uint64_t start;
    uint64_t end;
    uint32_t copy_index = 0u;

    if (access == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (access->mode > (uint8_t)LP_ACCESS_RW) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if (access->reserved != 0u) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if ((access->flags & (uint8_t)LP_ACCESS_FLAGS_RESERVED_MASK) != 0u) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if (is_stage == 0) {
        if (access->flags != 0u) {
            return LITENPU_ERR_BAD_PLAN;
        }
    } else {
        copy_index = lp_ldi_access_copy_index(access);
    }
    if (buffers != NULL) {
        if ((uint32_t)access->buffer_slot >= buffer_count) {
            return LITENPU_ERR_BAD_PLAN;
        }
        if (is_stage != 0) {
            uint32_t copies = (uint32_t)buffers[access->buffer_slot].copies;
            if (copies < 1u || copy_index >= copies) {
                return LITENPU_ERR_BAD_PLAN;
            }
        }
        start = (uint64_t)access->byte_offset;
        end   = start + (uint64_t)access->byte_len;
        if (end > (uint64_t)buffers[access->buffer_slot].size) {
            return LITENPU_ERR_BAD_PLAN;
        }
    }
    return LITENPU_OK;
}

int lp_plan_validate_access_conflicts(
    const lp_step_t        *steps,
    uint32_t                step_count,
    const uint32_t         *waits_pool,
    uint32_t                waits_count,
    const lp_access_t      *access_pool,
    uint32_t                access_count,
    const lp_buffer_slot_t *buffers,
    uint32_t                buffer_count)
{
    uint32_t idx;
    uint32_t j;
    uint32_t bits[LP_PV_CLOSURE_WORDS];
    int      rc;

    if (steps == NULL && step_count > 0u) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (access_pool == NULL && access_count > 0u) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (step_count > LP_MAX_STEPS) {
        return LITENPU_ERR_BAD_PACKAGE;
    }
    rc = lp_plan_validate_waits(steps, step_count, waits_pool, waits_count);
    if (rc != LITENPU_OK) {
        return rc;
    }
    for (idx = 0u; idx < step_count; ++idx) {
        const lp_step_t *step = &steps[idx];
        uint32_t         a;
        if (step->access_count > (uint32_t)LP_MAX_ACCESS_PER_STEP) {
            return LITENPU_ERR_BAD_PLAN;
        }
        if ((uint64_t)step->access_offset + (uint64_t)step->access_count >
            (uint64_t)access_count) {
            return LITENPU_ERR_BAD_PLAN;
        }
        for (a = 0u; a < step->access_count; ++a) {
            const lp_access_t *acc = &access_pool[step->access_offset + a];
            rc = lp_pv_validate_access_entry(acc, buffers, buffer_count, 0);
            if (rc != LITENPU_OK) {
                return rc;
            }
        }
    }
    for (j = 0u; j < step_count; ++j) {
        uint32_t i;
        if (j == 0u) {
            continue;
        }
        rc = lp_pv_compute_closure_array(steps, step_count, waits_pool,
                                         waits_count, j, bits);
        if (rc != LITENPU_OK) {
            return rc;
        }
        for (i = 0u; i < j; ++i) {
            uint32_t ai;
            uint32_t aj;
            const lp_step_t *si = &steps[i];
            const lp_step_t *sj = &steps[j];
            if (lp_ldi_bits_test(bits, i) != 0) {
                continue;
            }
            for (ai = 0u; ai < si->access_count; ++ai) {
                const lp_access_t *a = &access_pool[si->access_offset + ai];
                for (aj = 0u; aj < sj->access_count; ++aj) {
                    const lp_access_t *b = &access_pool[sj->access_offset + aj];
                    if (lp_ldi_access_conflict(a, b, NULL, NULL) != 0) {
                        return LITENPU_ERR_BAD_PLAN;
                    }
                }
            }
        }
    }
    return LITENPU_OK;
}

/* Tile Loop Validation (Array API) ------------------------------------------------------------- */

static int lp_pv_stage_windows_overlap(uint32_t lag_a, uint32_t lag_b, uint32_t tile_count)
{
    uint32_t diff = (lag_a > lag_b) ? (lag_a - lag_b) : (lag_b - lag_a);
    return (diff < tile_count) ? 1 : 0;
}

static int lp_pv_validate_tile_loop_array_schema(
    const lp_step_t        *step,
    const lp_tile_stage_t  *stage_pool,
    uint32_t                stage_count,
    const lp_access_t      *access_pool,
    uint32_t                access_count,
    const lp_buffer_slot_t *buffers,
    uint32_t                buffer_count)
{
    uint32_t tile_count;
    uint32_t pipe_depth;
    uint32_t stage_offset;
    uint32_t nstages;
    uint32_t prev_lag = 0u;
    int      have_prev = 0;
    int      has_tile_lag0 = 0;
    uint32_t written[(LP_MAX_BUFFERS + 31u) / 32u];
    uint32_t idx;
    uint32_t i;

    if (step == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    tile_count   = step->tile_loop.tile_count;
    pipe_depth   = (uint32_t)step->tile_loop.pipe_depth;
    stage_offset = (uint32_t)step->tile_loop.stage_offset;
    nstages      = (uint32_t)step->tile_loop.stage_count;
    if (tile_count == 0u && pipe_depth == 0u && nstages == 0u) {
        return LITENPU_OK;
    }
    if (step->kind != (uint8_t)LP_STEP_COMPUTE_HW) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if (step->tile_loop.reserved0 != 0u || step->tile_loop.reserved1 != 0u) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if (tile_count < 1u) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if (pipe_depth > (uint32_t)LP_MAX_PIPE_DEPTH) {
        return LITENPU_ERR_BAD_PLAN;
    }
    /*
     * An active COMPUTE_HW tile_loop requires at least one stage and a TILE
     * lag-0 stage binding tile i to template/descriptor i. Non-TILE stages
     * remain future/simulator-only schema constructs.
     */
    if (nstages == 0u) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if (nstages > (uint32_t)LP_MAX_TILE_STAGES) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if ((uint64_t)stage_offset + (uint64_t)nstages > (uint64_t)stage_count) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if (nstages > 0u && stage_pool == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    for (i = 0u; i < (uint32_t)((LP_MAX_BUFFERS + 31u) / 32u); ++i) {
        written[i] = 0u;
    }
    for (idx = 0u; idx < nstages; ++idx) {
        const lp_tile_stage_t *st = &stage_pool[stage_offset + idx];
        uint32_t               lag = (uint32_t)st->lag;
        uint32_t               a;
        if (st->engine_id > (uint8_t)LP_ENGINE_SYNC) {
            return LITENPU_ERR_BAD_PLAN;
        }
        if (st->reserved0 != 0u || st->reserved1 != 0u) {
            return LITENPU_ERR_BAD_PLAN;
        }
        if (have_prev != 0 && lag < prev_lag) {
            return LITENPU_ERR_BAD_PLAN;
        }
        if (pipe_depth == 0u && lag != 0u) {
            return LITENPU_ERR_BAD_PLAN;
        }
        if (lag > pipe_depth) {
            return LITENPU_ERR_BAD_PLAN;
        }
        if (st->engine_id == (uint8_t)LP_ENGINE_ID_TILE && lag == 0u) {
            has_tile_lag0 = 1;
        }
        prev_lag = lag;
        have_prev = 1;
        if (st->access_count > (uint32_t)LP_MAX_STAGE_ACCESS) {
            return LITENPU_ERR_BAD_PLAN;
        }
        if ((uint64_t)st->access_offset + (uint64_t)st->access_count >
            (uint64_t)access_count) {
            return LITENPU_ERR_BAD_PLAN;
        }
        if (st->access_count > 0u && access_pool == NULL) {
            return LITENPU_ERR_NULL_PTR;
        }
        for (a = 0u; a < st->access_count; ++a) {
            const lp_access_t *acc = &access_pool[st->access_offset + a];
            int rc = lp_pv_validate_access_entry(acc, buffers, buffer_count, 1);
            if (rc != LITENPU_OK) {
                return rc;
            }
            if (acc->mode == (uint8_t)LP_ACCESS_WRITE ||
                acc->mode == (uint8_t)LP_ACCESS_RW) {
                if ((uint32_t)acc->buffer_slot < (uint32_t)LP_MAX_BUFFERS) {
                    lp_ldi_bits_set(written, (uint32_t)acc->buffer_slot);
                }
            }
        }
    }
    if (has_tile_lag0 == 0) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if (pipe_depth > 0u && buffers != NULL) {
        uint32_t slot;
        for (slot = 0u; slot < buffer_count && slot < (uint32_t)LP_MAX_BUFFERS; ++slot) {
            if (lp_ldi_bits_test(written, slot) != 0) {
                if ((uint32_t)buffers[slot].copies < pipe_depth) {
                    return LITENPU_ERR_BAD_PLAN;
                }
            }
        }
    }
    /* Conservative deterministic stage-to-stage resource/access hazard rules. */
    for (i = 0u; i < nstages; ++i) {
        const lp_tile_stage_t *si = &stage_pool[stage_offset + i];
        uint32_t               lag_i = (uint32_t)si->lag;
        uint32_t               j;
        for (j = i + 1u; j < nstages; ++j) {
            const lp_tile_stage_t *sj = &stage_pool[stage_offset + j];
            uint32_t               lag_j = (uint32_t)sj->lag;
            uint32_t               ai;
            uint32_t               aj;
            if (lp_pv_stage_windows_overlap(lag_i, lag_j, tile_count) == 0) {
                continue;
            }
            if (si->engine_id == sj->engine_id) {
                return LITENPU_ERR_BAD_PLAN;
            }
            for (ai = 0u; ai < si->access_count; ++ai) {
                const lp_access_t *a = &access_pool[si->access_offset + ai];
                uint32_t           copy_a = lp_ldi_access_copy_index(a);
                for (aj = 0u; aj < sj->access_count; ++aj) {
                    const lp_access_t *b = &access_pool[sj->access_offset + aj];
                    uint32_t           copy_b = lp_ldi_access_copy_index(b);
                    if (copy_a != copy_b) {
                        continue;
                    }
                    if (lp_ldi_access_conflict(a, b, NULL, NULL) != 0) {
                        return LITENPU_ERR_BAD_PLAN;
                    }
                }
            }
        }
    }
    return LITENPU_OK;
}

int lp_plan_validate_tile_loop(
    const lp_step_t        *step,
    const lp_tile_stage_t  *stage_pool,
    uint32_t                stage_count,
    const lp_access_t      *access_pool,
    uint32_t                access_count,
    const lp_buffer_slot_t *buffers,
    uint32_t                buffer_count)
{
    int rc;

    if (step == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    rc = lp_pv_validate_tile_loop_array_schema(step, stage_pool, stage_count,
                                               access_pool, access_count,
                                               buffers, buffer_count);
    if (rc != LITENPU_OK) {
        return rc;
    }
    if (step->tile_loop.pipe_depth > 0u) {
        return LITENPU_ERR_UNSUPPORTED_OP;
    }
    return LITENPU_OK;
}

/* Deterministic Static Dispatch Order ---------------------------------------------------------- */

int lp_plan_build_dispatch_order(
    const lp_step_t *steps,
    uint32_t         step_count,
    const uint32_t  *waits_pool,
    uint32_t         waits_count,
    uint32_t        *order_out,
    uint32_t         order_capacity,
    uint32_t        *order_count_out)
{
    uint32_t i;
    int      rc;

    if (order_count_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *order_count_out = 0u;
    if (steps == NULL && step_count > 0u) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (waits_pool == NULL && waits_count > 0u) {
        return LITENPU_ERR_NULL_PTR;
    }
    rc = lp_plan_validate_waits(steps, step_count, waits_pool, waits_count);
    if (rc != LITENPU_OK) {
        return rc;
    }
    for (i = 0u; i < step_count; ++i) {
        if (steps[i].engine_id > (uint8_t)LP_ENGINE_SYNC) {
            return LITENPU_ERR_BAD_PLAN;
        }
    }
    *order_count_out = step_count;
    if (step_count > order_capacity) {
        return LITENPU_ERR_BOUNDS;
    }
    if (step_count > 0u && order_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    /*
     * Every validated waits entry references a strictly earlier step index,
     * so submission order is the deterministic smallest-ready-index topological
     * linear extension honoring all explicit/implicit dependencies. Engine
     * exclusivity is trivially respected by a linear dispatch order.
     */
    for (i = 0u; i < step_count; ++i) {
        order_out[i] = i;
    }
    return LITENPU_OK;
}

/* Raw v6 Wire Unpack Helpers ------------------------------------------------------------------- */

/* Raw Waits / Conflict / Tile Loop / Reloc Validation Helpers ---------------------------------- */

int lp_pv_validate_waits_raw(
    const uint8_t  *steps_raw,
    uint32_t        step_count,
    const uint8_t  *waits_raw,
    uint32_t        waits_count,
    uint32_t        steps_off,
    lp_load_diag_t *diag)
{
    uint32_t idx;
    for (idx = 0u; idx < step_count; ++idx) {
        lp_step_t step;
        uint32_t  w;
        uint32_t  pos = steps_off + idx * LP_STEP_BYTES;
        lp_ldi_unpack_step(steps_raw + (size_t)idx * LP_STEP_BYTES, &step);
        if ((step.flags & LP_STEP_FLAGS_RESERVED_MASK) != 0u) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                               idx, LP_LOAD_INDEX_NONE,
                               pos + LP_STEP_OFFSET_FLAGS,
                               (uint64_t)LP_STEP_FLAGS_MASK, step.flags);
        }
        if (step.waits_count > (uint32_t)LP_MAX_WAITS_PER_STEP) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                               idx, LP_LOAD_INDEX_NONE,
                               pos + LP_STEP_OFFSET_WAITS_COUNT,
                               (uint64_t)LP_MAX_WAITS_PER_STEP, step.waits_count);
        }
        if ((uint64_t)step.waits_offset + (uint64_t)step.waits_count >
            (uint64_t)waits_count) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                               idx, LP_LOAD_INDEX_NONE,
                               pos + LP_STEP_OFFSET_WAITS_OFFSET,
                               waits_count,
                               (uint64_t)step.waits_offset + step.waits_count);
        }
        for (w = 0u; w < step.waits_count; ++w) {
            uint32_t target = lp_ldi_rd32(waits_raw +
                                         (size_t)(step.waits_offset + w) * 4u);
            if (target >= step_count || target >= idx) {
                return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                                   idx, LP_LOAD_INDEX_NONE,
                                   steps_off +
                                       (uint32_t)(step_count * LP_STEP_BYTES) +
                                       (step.waits_offset + w) * 4u,
                                   idx, target);
            }
        }
    }
    return LITENPU_OK;
}

int lp_pv_validate_access_conflicts_raw(
    const uint8_t  *steps_raw,
    uint32_t        step_count,
    const uint8_t  *waits_raw,
    uint32_t        waits_count,
    const uint8_t  *access_raw,
    uint32_t        access_count,
    const uint8_t  *buffers_raw,
    uint32_t        buffer_count,
    uint32_t        steps_off,
    lp_load_diag_t *diag)
{
    uint32_t bits[LP_PV_CLOSURE_WORDS];
    uint32_t words = (step_count + 31u) / 32u;
    uint32_t j;

    for (j = 0u; j < step_count; ++j) {
        lp_step_t sj;
        uint32_t  deps[LP_MAX_WAITS_PER_STEP];
        uint32_t  ndeps = 0u;
        uint32_t  k;
        int       rc;
        lp_ldi_unpack_step(steps_raw + (size_t)j * LP_STEP_BYTES, &sj);
        lp_ldi_bits_clear(bits, words);
        rc = lp_ldi_step_effective_deps_raw(&sj, j, waits_raw, waits_count, deps, &ndeps);
        if (rc != LITENPU_OK) {
            return lp_ldi_fail(diag, rc, LP_SECTION_ID_STEPS, j,
                               LP_LOAD_INDEX_NONE, steps_off, 0u, 0u);
        }
        for (k = 0u; k < ndeps; ++k) {
            if (deps[k] < j) {
                lp_ldi_bits_set(bits, deps[k]);
            }
        }
        if (j > 0u) {
            k = j;
            while (k > 0u) {
                uint32_t idx = k - 1u;
                if (lp_ldi_bits_test(bits, idx) != 0) {
                    lp_step_t sk;
                    uint32_t  dk_deps[LP_MAX_WAITS_PER_STEP];
                    uint32_t  dk_n = 0u;
                    lp_ldi_unpack_step(steps_raw + (size_t)idx * LP_STEP_BYTES, &sk);
                    rc = lp_ldi_step_effective_deps_raw(&sk, idx, waits_raw, waits_count,
                                                        dk_deps, &dk_n);
                    if (rc != LITENPU_OK) {
                        return lp_ldi_fail(diag, rc, LP_SECTION_ID_STEPS, idx,
                                           LP_LOAD_INDEX_NONE, steps_off, 0u, 0u);
                    }
                    {
                        uint32_t d;
                        for (d = 0u; d < dk_n; ++d) {
                            if (dk_deps[d] < idx) {
                                lp_ldi_bits_set(bits, dk_deps[d]);
                            }
                        }
                    }
                }
                k -= 1u;
            }
        }
        for (k = 0u; k < j; ++k) {
            lp_step_t si;
            uint32_t  ai;
            uint32_t  aj;
            if (lp_ldi_bits_test(bits, k) != 0) {
                continue;
            }
            lp_ldi_unpack_step(steps_raw + (size_t)k * LP_STEP_BYTES, &si);
            for (ai = 0u; ai < si.access_count; ++ai) {
                lp_access_t a;
                if ((uint64_t)si.access_offset + ai >= (uint64_t)access_count) {
                    return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                                       j, LP_LOAD_INDEX_NONE, steps_off, 0u, 0u);
                }
                lp_ldi_unpack_access(access_raw +
                    (size_t)(si.access_offset + ai) * LP_ACCESS_BYTES, &a);
                for (aj = 0u; aj < sj.access_count; ++aj) {
                    lp_access_t b;
                    if ((uint64_t)sj.access_offset + aj >= (uint64_t)access_count) {
                        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN,
                                           LP_SECTION_ID_STEPS, j,
                                           LP_LOAD_INDEX_NONE, steps_off, 0u, 0u);
                    }
                    lp_ldi_unpack_access(access_raw +
                        (size_t)(sj.access_offset + aj) * LP_ACCESS_BYTES, &b);
                    if (lp_ldi_access_conflict(&a, &b, NULL, NULL) != 0) {
                        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN,
                                           LP_SECTION_ID_STEPS, j,
                                           LP_LOAD_INDEX_NONE,
                                           steps_off + j * LP_STEP_BYTES, k, j);
                    }
                }
            }
        }
    }
    (void)buffers_raw;
    (void)buffer_count;
    return LITENPU_OK;
}

int lp_pv_validate_tile_loop_raw(
    const lp_step_t *step,
    uint32_t         step_index,
    const uint8_t   *stage_raw,
    uint32_t         total_stages,
    const uint8_t   *access_raw,
    uint32_t         total_access,
    const uint8_t   *buffers_raw,
    uint32_t         buffer_count,
    int              have_buffers,
    uint32_t         steps_off,
    lp_load_diag_t  *diag)
{
    uint32_t tile_count = step->tile_loop.tile_count;
    uint32_t pipe_depth = (uint32_t)step->tile_loop.pipe_depth;
    uint32_t stage_offset = (uint32_t)step->tile_loop.stage_offset;
    uint32_t nstages = (uint32_t)step->tile_loop.stage_count;
    uint32_t prev_lag = 0u;
    int      have_prev = 0;
    int      has_tile_lag0 = 0;
    uint32_t written[(LP_MAX_BUFFERS + 31u) / 32u];
    uint32_t i;
    uint32_t step_field = steps_off + step_index * LP_STEP_BYTES +
                          LP_STEP_OFFSET_TILE_LOOP;

    if (tile_count == 0u && pipe_depth == 0u && nstages == 0u) {
        return LITENPU_OK;
    }
    if (step->kind != (uint8_t)LP_STEP_COMPUTE_HW) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                           step_index, LP_LOAD_INDEX_NONE, step_field,
                           (uint64_t)LP_STEP_COMPUTE_HW, step->kind);
    }
    if (step->tile_loop.reserved0 != 0u || step->tile_loop.reserved1 != 0u) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                           step_index, LP_LOAD_INDEX_NONE,
                           step_field + LP_TILE_LOOP_OFFSET_RESERVED0, 0u,
                           (uint64_t)step->tile_loop.reserved0);
    }
    if (tile_count < 1u) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                           step_index, LP_LOAD_INDEX_NONE,
                           step_field + LP_TILE_LOOP_OFFSET_TILE_COUNT, 1u,
                           tile_count);
    }
    if (pipe_depth > (uint32_t)LP_MAX_PIPE_DEPTH) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                           step_index, LP_LOAD_INDEX_NONE,
                           step_field + LP_TILE_LOOP_OFFSET_PIPE_DEPTH,
                           (uint64_t)LP_MAX_PIPE_DEPTH, pipe_depth);
    }
    /*
     * An active COMPUTE_HW tile_loop requires at least one stage and a TILE
     * lag-0 stage binding tile i to template/descriptor i. Non-TILE stages
     * remain future/simulator-only schema constructs.
     */
    if (nstages == 0u) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                           step_index, LP_LOAD_INDEX_NONE,
                           step_field + LP_TILE_LOOP_OFFSET_STAGE_COUNT, 1u, 0u);
    }
    if (nstages > (uint32_t)LP_MAX_TILE_STAGES) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                           step_index, LP_LOAD_INDEX_NONE,
                           step_field + LP_TILE_LOOP_OFFSET_STAGE_COUNT,
                           (uint64_t)LP_MAX_TILE_STAGES, nstages);
    }
    if ((uint64_t)stage_offset + (uint64_t)nstages > (uint64_t)total_stages) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                           step_index, LP_LOAD_INDEX_NONE,
                           step_field + LP_TILE_LOOP_OFFSET_STAGE_OFFSET,
                           (uint64_t)total_stages,
                           (uint64_t)stage_offset + nstages);
    }
    for (i = 0u; i < (uint32_t)((LP_MAX_BUFFERS + 31u) / 32u); ++i) {
        written[i] = 0u;
    }
    for (i = 0u; i < nstages; ++i) {
        lp_tile_stage_t st;
        uint32_t        lag;
        uint32_t        a;
        lp_ldi_unpack_stage(stage_raw + (size_t)(stage_offset + i) * LP_TILE_STAGE_BYTES, &st);
        lag = (uint32_t)st.lag;
        if (st.engine_id > (uint8_t)LP_ENGINE_SYNC) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                               step_index, LP_LOAD_INDEX_NONE, step_field,
                               (uint64_t)LP_ENGINE_SYNC, st.engine_id);
        }
        if (st.reserved0 != 0u || st.reserved1 != 0u) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                               step_index, LP_LOAD_INDEX_NONE, step_field, 0u,
                               (uint64_t)(st.reserved0 != 0u ?
                                              st.reserved0 : st.reserved1));
        }
        if (have_prev != 0 && lag < prev_lag) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                               step_index, LP_LOAD_INDEX_NONE, step_field,
                               prev_lag, lag);
        }
        if (pipe_depth == 0u && lag != 0u) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                               step_index, LP_LOAD_INDEX_NONE, step_field,
                               0u, lag);
        }
        if (lag > pipe_depth) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                               step_index, LP_LOAD_INDEX_NONE, step_field,
                               pipe_depth, lag);
        }
        if (st.engine_id == (uint8_t)LP_ENGINE_ID_TILE && lag == 0u) {
            has_tile_lag0 = 1;
        }
        prev_lag = lag;
        have_prev = 1;
        if (st.access_count > (uint32_t)LP_MAX_STAGE_ACCESS) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                               step_index, LP_LOAD_INDEX_NONE, step_field,
                               (uint64_t)LP_MAX_STAGE_ACCESS, st.access_count);
        }
        if ((uint64_t)st.access_offset + (uint64_t)st.access_count >
            (uint64_t)total_access) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                               step_index, LP_LOAD_INDEX_NONE, step_field,
                               (uint64_t)total_access,
                               (uint64_t)st.access_offset + st.access_count);
        }
        for (a = 0u; a < st.access_count; ++a) {
            lp_access_t acc;
            lp_ldi_unpack_access(access_raw +
                (size_t)(st.access_offset + a) * LP_ACCESS_BYTES, &acc);
            if (acc.mode > (uint8_t)LP_ACCESS_RW) {
                return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                                   step_index, LP_LOAD_INDEX_NONE, step_field,
                                   (uint64_t)LP_ACCESS_RW, acc.mode);
            }
            if (acc.reserved != 0u) {
                return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                                   step_index, LP_LOAD_INDEX_NONE, step_field,
                                   0u, acc.reserved);
            }
            if ((acc.flags & (uint8_t)LP_ACCESS_FLAGS_RESERVED_MASK) != 0u) {
                return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                                   step_index, LP_LOAD_INDEX_NONE, step_field,
                                   (uint64_t)LP_ACCESS_FLAGS_RESERVED_MASK,
                                   acc.flags);
            }
            if (have_buffers != 0) {
                uint64_t end;
                uint32_t copies;
                uint32_t copy_index;
                if ((uint32_t)acc.buffer_slot >= buffer_count) {
                    return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN,
                                       LP_SECTION_ID_STEPS, step_index,
                                       LP_LOAD_INDEX_NONE, step_field,
                                       (uint64_t)buffer_count, acc.buffer_slot);
                }
                copies = (uint32_t)buffers_raw[
                    (size_t)acc.buffer_slot * LP_BUFFER_SLOT_BYTES +
                    LP_BUFFER_SLOT_OFFSET_COPIES];
                copy_index = lp_ldi_access_copy_index(&acc);
                if (copies < 1u || copy_index >= copies) {
                    return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN,
                                       LP_SECTION_ID_STEPS, step_index,
                                       LP_LOAD_INDEX_NONE, step_field,
                                       (uint64_t)copies, copy_index);
                }
                end = (uint64_t)acc.byte_offset + (uint64_t)acc.byte_len;
                if (end > lp_ldi_buffer_size(buffers_raw, (uint32_t)acc.buffer_slot)) {
                    return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN,
                                       LP_SECTION_ID_STEPS, step_index,
                                       LP_LOAD_INDEX_NONE, step_field,
                                       lp_ldi_buffer_size(buffers_raw,
                                                          (uint32_t)acc.buffer_slot),
                                       end);
                }
            }
            if (acc.mode == (uint8_t)LP_ACCESS_WRITE ||
                acc.mode == (uint8_t)LP_ACCESS_RW) {
                if ((uint32_t)acc.buffer_slot < (uint32_t)LP_MAX_BUFFERS) {
                    lp_ldi_bits_set(written, (uint32_t)acc.buffer_slot);
                }
            }
        }
    }
    if (has_tile_lag0 == 0) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                           step_index, LP_LOAD_INDEX_NONE, step_field,
                           (uint64_t)LP_ENGINE_ID_TILE, (uint64_t)LP_ENGINE_SYNC);
    }
    if (pipe_depth > 0u && have_buffers != 0) {
        uint32_t slot;
        for (slot = 0u; slot < buffer_count && slot < (uint32_t)LP_MAX_BUFFERS; ++slot) {
            if (lp_ldi_bits_test(written, slot) != 0) {
                const uint8_t *bp = buffers_raw +
                    (size_t)slot * LP_BUFFER_SLOT_BYTES;
                uint32_t copies = (uint32_t)bp[LP_BUFFER_SLOT_OFFSET_COPIES];
                if (copies < pipe_depth) {
                    return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN,
                                       LP_SECTION_ID_STEPS, step_index,
                                       LP_LOAD_INDEX_NONE, step_field,
                                       (uint64_t)pipe_depth, copies);
                }
            }
        }
    }
    /* Conservative deterministic stage-to-stage resource/access hazard rules. */
    for (i = 0u; i < nstages; ++i) {
        lp_tile_stage_t si;
        uint32_t        lag_i;
        uint32_t        j;
        lp_ldi_unpack_stage(stage_raw + (size_t)(stage_offset + i) * LP_TILE_STAGE_BYTES, &si);
        lag_i = (uint32_t)si.lag;
        for (j = i + 1u; j < nstages; ++j) {
            lp_tile_stage_t sj;
            uint32_t        lag_j;
            uint32_t        ai;
            uint32_t        aj;
            lp_ldi_unpack_stage(stage_raw + (size_t)(stage_offset + j) * LP_TILE_STAGE_BYTES, &sj);
            lag_j = (uint32_t)sj.lag;
            if (lp_pv_stage_windows_overlap(lag_i, lag_j, tile_count) == 0) {
                continue;
            }
            if (si.engine_id == sj.engine_id) {
                return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                                   step_index, LP_LOAD_INDEX_NONE, step_field,
                                   (uint64_t)si.engine_id, (uint64_t)sj.engine_id);
            }
            for (ai = 0u; ai < si.access_count; ++ai) {
                lp_access_t a;
                uint32_t    copy_a;
                lp_ldi_unpack_access(access_raw +
                    (size_t)(si.access_offset + ai) * LP_ACCESS_BYTES, &a);
                copy_a = lp_ldi_access_copy_index(&a);
                for (aj = 0u; aj < sj.access_count; ++aj) {
                    lp_access_t b;
                    uint32_t    copy_b;
                    lp_ldi_unpack_access(access_raw +
                        (size_t)(sj.access_offset + aj) * LP_ACCESS_BYTES, &b);
                    copy_b = lp_ldi_access_copy_index(&b);
                    if (copy_a != copy_b) {
                        continue;
                    }
                    if (lp_ldi_access_conflict(&a, &b, NULL, NULL) != 0) {
                        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN,
                                           LP_SECTION_ID_STEPS, step_index,
                                           LP_LOAD_INDEX_NONE, step_field,
                                           0u, a.buffer_slot);
                    }
                }
            }
        }
    }
    return LITENPU_OK;
}

int lp_pv_validate_source_op(uint32_t value, uint32_t source_op_count)
{
    if (value == (uint32_t)LP_SOURCE_OP_INDEX_NONE) {
        return LITENPU_OK;
    }
    if (value > (uint32_t)LP_MAX_SOURCE_OPS) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if (source_op_count > 0u && value >= source_op_count) {
        return LITENPU_ERR_BAD_PLAN;
    }
    return LITENPU_OK;
}

int lp_pv_validate_name_ref(uint32_t value, uint32_t name_count)
{
    if (value == (uint32_t)LP_NAME_REF_NONE) {
        return LITENPU_OK;
    }
    if (value >= name_count) {
        return LITENPU_ERR_BAD_PLAN;
    }
    return LITENPU_OK;
}
