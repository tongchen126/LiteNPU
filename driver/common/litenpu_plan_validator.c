/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Freestanding C99 ExecutionPlan validator, static dependency/conflict helpers,
 * hardware geometry fingerprint validation, relocation validation/application,
 * and basic v6 package validation.
 *
 * Zero allocation, zero libc/POSIX/OS dependencies, zero mutable global state.
 * Numeric constants and wire offsets come solely from the generated contract
 * headers `litenpu_plan_contract_gen.h` and `litenpu_hw_desc_contract_gen.h`
 * (source: `spec/plan_contract.json`).
 */

#include "litenpu_types.h"

#include "litenpu_package.h"
#include "litenpu_plan.h"
#include "litenpu_reloc.h"
#include "litenpu_hw_desc_contract_gen.h"
#include "litenpu_hw_regs.h"
#include "litenpu_plan_loader_internal.h"
#include "litenpu_plan_decode.h"
#include "litenpu_cpu_step.h"

/* Real HWTileDesc layout/relocation field offsets must match the generated contract constants. */
LITENPU_STATIC_ASSERT(sizeof(litenpu_hw_tile_desc_t) == LP_HWD_BYTES,
                      lp_hw_tile_desc_bytes);
LITENPU_STATIC_ASSERT(offsetof(litenpu_hw_tile_desc_t, in_base) ==
                      LP_HWD_FIELD_IN_BASE_OFFSET, lp_hw_tile_in_base_off);
LITENPU_STATIC_ASSERT(offsetof(litenpu_hw_tile_desc_t, weight_base) ==
                      LP_HWD_FIELD_WEIGHT_BASE_OFFSET, lp_hw_tile_weight_base_off);
LITENPU_STATIC_ASSERT(offsetof(litenpu_hw_tile_desc_t, epi_base) ==
                      LP_HWD_FIELD_EPI_BASE_OFFSET, lp_hw_tile_epi_base_off);
LITENPU_STATIC_ASSERT(offsetof(litenpu_hw_tile_desc_t, out_base) ==
                      LP_HWD_FIELD_OUT_BASE_OFFSET, lp_hw_tile_out_base_off);
LITENPU_STATIC_ASSERT(offsetof(litenpu_hw_tile_desc_t, in2_base) ==
                      LP_HWD_FIELD_IN2_BASE_OFFSET, lp_hw_tile_in2_base_off);
LITENPU_STATIC_ASSERT(offsetof(litenpu_hw_tile_desc_t, in2_stride) ==
                      LP_HWD_FIELD_IN2_STRIDE_OFFSET, lp_hw_tile_in2_stride_off);
LITENPU_STATIC_ASSERT(offsetof(litenpu_hw_tile_desc_t, addr_space_cfg) ==
                      LP_HWD_FIELD_ADDR_SPACE_CFG_OFFSET, lp_hw_tile_w15_off);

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

int lp_plan_validate_cardinality(uint32_t exec_plan_section_count)
{
    return (exec_plan_section_count == 1u) ? LITENPU_OK : LITENPU_ERR_PLAN_COUNT;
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

/* Hardware Geometry Validation ----------------------------------------------------------------- */

int lp_hw_geometry_validate(
    const lp_hw_geometry_t *actual,
    const lp_hw_geometry_t *expected)
{
    uint64_t computed;

    if (actual == NULL || expected == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (actual->reserved != 0u) {
        return LITENPU_ERR_BAD_PACKAGE;
    }
    computed = lp_hw_geometry_compute_hash(actual);
    if (actual->hash != computed) {
        return LITENPU_ERR_BAD_PACKAGE;
    }
    if (actual->tile_m != expected->tile_m ||
        actual->tile_n != expected->tile_n ||
        actual->tile_k != expected->tile_k ||
        actual->simd_k != expected->simd_k ||
        actual->lanes_n != expected->lanes_n ||
        actual->dma_bus_width != expected->dma_bus_width ||
        actual->onchip_arena_bytes != expected->onchip_arena_bytes) {
        return LITENPU_ERR_HW_CAPS_MISMATCH;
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

/* Relocation Validation and Application -------------------------------------------------------- */

static int lp_pv_reloc32_field_allowed(uint32_t intra)
{
    return (intra == LP_HWD_FIELD_IN_BASE_OFFSET ||
            intra == LP_HWD_FIELD_WEIGHT_BASE_OFFSET ||
            intra == LP_HWD_FIELD_EPI_BASE_OFFSET ||
            intra == LP_HWD_FIELD_OUT_BASE_OFFSET ||
            intra == LP_HWD_FIELD_IN2_BASE_OFFSET ||
            intra == LP_HWD_FIELD_IN2_STRIDE_OFFSET) ? 1 : 0;
}

static int lp_pv_reloc_validate_template_target(
    const lp_reloc_t *r,
    const uint8_t    *templates,
    uint32_t          templates_bytes)
{
    uint32_t nbytes;
    uint64_t start;
    uint64_t end;
    uint64_t desc_start;
    uint32_t intra;
    uint32_t w15;
    uint32_t opcode;

    if (r == NULL || templates == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (r->width != (uint8_t)LP_RELOC_WIDTH_32 &&
        r->width != (uint8_t)LP_RELOC_WIDTH_64) {
        return LITENPU_ERR_BAD_PACKAGE;
    }
    nbytes = (uint32_t)r->width / 8u;
    start  = (uint64_t)r->template_byte_offset;
    end    = start + (uint64_t)nbytes;
    if (end > (uint64_t)templates_bytes) {
        return LITENPU_ERR_BAD_PACKAGE;
    }
    desc_start = (start / (uint64_t)LP_HWD_BYTES) *
                 (uint64_t)LP_HWD_BYTES;
    if (desc_start + (uint64_t)LP_HWD_BYTES > (uint64_t)templates_bytes) {
        return LITENPU_ERR_BAD_PACKAGE;
    }
    if (end > desc_start + (uint64_t)LP_HWD_BYTES) {
        return LITENPU_ERR_BAD_PACKAGE;
    }
    intra = (uint32_t)(start - desc_start);
    w15 = lp_hwd_load_le32(templates + (size_t)desc_start +
                           LP_HWD_FIELD_ADDR_SPACE_CFG_OFFSET);
    opcode = lp_hwd_get_addr_space_cfg_opcode(w15);
    if (r->width == (uint8_t)LP_RELOC_WIDTH_32) {
        if ((intra % 4u) != 0u || lp_pv_reloc32_field_allowed(intra) == 0) {
            return LITENPU_ERR_BAD_PACKAGE;
        }
        if (opcode != (uint32_t)LP_HWD_DESC_OPCODE_TILE) {
            return LITENPU_ERR_BAD_PACKAGE;
        }
    } else {
        uint32_t space_id;
        if (intra != (uint32_t)LP_HWD_FIELD_IN_BASE_OFFSET) {
            return LITENPU_ERR_BAD_PACKAGE;
        }
        if (opcode != (uint32_t)LP_HWD_DESC_OPCODE_OP_SET_BASE) {
            return LITENPU_ERR_BAD_PACKAGE;
        }
        space_id = lp_hwd_get_addr_space_cfg_op_space_id(w15);
        if (space_id > (uint32_t)LP_HWD_MAX_SET_BASE_SPACE_ID) {
            return LITENPU_ERR_BAD_PACKAGE;
        }
    }
    return LITENPU_OK;
}

static int lp_pv_reloc_validate_core(
    const lp_reloc_t *relocs,
    uint32_t          reloc_count,
    uint32_t          buffer_slot_count,
    const lp_step_t  *steps,
    uint32_t          step_count,
    const uint8_t    *templates,
    uint32_t          templates_bytes,
    int               check_padding)
{
    uint32_t i;
    uint32_t j;

    if (relocs == NULL && reloc_count > 0u) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (reloc_count > LP_MAX_RELOCS) {
        return LITENPU_ERR_BAD_PACKAGE;
    }
    if (steps != NULL) {
        int any_template = 0;
        for (i = 0u; i < step_count; ++i) {
            if (steps[i].template_size > 0u) {
                any_template = 1;
                break;
            }
        }
        if (any_template == 0 && reloc_count > 0u) {
            return LITENPU_ERR_BAD_PACKAGE;
        }
    }
    for (i = 0u; i < reloc_count; ++i) {
        const lp_reloc_t *r = &relocs[i];
        uint32_t          nbytes;
        uint64_t          start;
        uint64_t          end;
        if (check_padding != 0) {
            const uint8_t *raw = (const uint8_t *)r;
            if (raw[LP_RELOC_OFFSET_BO_BYTE_OFFSET - 2u] != 0u ||
                raw[LP_RELOC_OFFSET_BO_BYTE_OFFSET - 1u] != 0u) {
                return LITENPU_ERR_BAD_PACKAGE;
            }
        }
        if (r->width != (uint8_t)LP_RELOC_WIDTH_32 &&
            r->width != (uint8_t)LP_RELOC_WIDTH_64) {
            return LITENPU_ERR_BAD_PACKAGE;
        }
        if (r->kind != (uint8_t)LP_RELOC_KIND_ABS_BASE &&
            r->kind != (uint8_t)LP_RELOC_KIND_BASE_PLUS_OFFSET) {
            return LITENPU_ERR_BAD_PACKAGE;
        }
        if (r->flags != 0u) {
            return LITENPU_ERR_BAD_PACKAGE;
        }
        if ((uint32_t)r->bo_slot >= buffer_slot_count) {
            return LITENPU_ERR_BAD_PACKAGE;
        }
        nbytes = (uint32_t)r->width / 8u;
        start  = (uint64_t)r->template_byte_offset;
        end    = start + (uint64_t)nbytes;
        if (end > (uint64_t)templates_bytes) {
            return LITENPU_ERR_BAD_PACKAGE;
        }
        if (steps != NULL) {
            int owned = 0;
            for (j = 0u; j < step_count; ++j) {
                if (steps[j].template_size > 0u) {
                    uint64_t lo = (uint64_t)steps[j].template_offset;
                    uint64_t hi = lo + (uint64_t)steps[j].template_size;
                    if (lo <= start && end <= hi) {
                        owned = 1;
                        break;
                    }
                }
            }
            if (owned == 0) {
                return LITENPU_ERR_BAD_PACKAGE;
            }
        }
        if (templates != NULL) {
            int trc = lp_pv_reloc_validate_template_target(r, templates, templates_bytes);
            if (trc != LITENPU_OK) {
                return trc;
            }
        }
    }
    for (i = 0u; i < reloc_count; ++i) {
        uint64_t start_i = (uint64_t)relocs[i].template_byte_offset;
        uint64_t end_i   = start_i + (uint64_t)((uint32_t)relocs[i].width / 8u);
        for (j = i + 1u; j < reloc_count; ++j) {
            uint64_t start_j = (uint64_t)relocs[j].template_byte_offset;
            uint64_t end_j   = start_j + (uint64_t)((uint32_t)relocs[j].width / 8u);
            if (start_i < end_j && start_j < end_i) {
                return LITENPU_ERR_BAD_PACKAGE;
            }
        }
    }
    return LITENPU_OK;
}

int lp_reloc_validate(
    const lp_reloc_t *relocs,
    uint32_t          reloc_count,
    uint32_t          buffer_slot_count,
    const lp_step_t  *steps,
    uint32_t          step_count,
    const uint8_t    *templates,
    uint32_t          templates_bytes)
{
    if (steps == NULL && step_count > 0u) {
        return LITENPU_ERR_NULL_PTR;
    }
    return lp_pv_reloc_validate_core(relocs, reloc_count, buffer_slot_count,
                                     steps, step_count, templates, templates_bytes, 1);
}

int lp_reloc_apply(
    uint8_t          *template_copy,
    uint32_t          template_size,
    const lp_reloc_t *relocs,
    uint32_t          reloc_count,
    const uint64_t   *bo_bases,
    uint32_t          bo_base_count)
{
    uint32_t i;
    int      rc;

    if (relocs == NULL && reloc_count > 0u) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (bo_bases == NULL && bo_base_count > 0u) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (template_copy == NULL && template_size > 0u) {
        return LITENPU_ERR_NULL_PTR;
    }
    rc = lp_pv_reloc_validate_core(relocs, reloc_count, bo_base_count,
                                   NULL, 0u, NULL, template_size, 1);
    if (rc != LITENPU_OK) {
        return rc;
    }
    for (i = 0u; i < reloc_count; ++i) {
        const lp_reloc_t *r = &relocs[i];
        uint64_t          value;
        uint32_t          slot = (uint32_t)r->bo_slot;
        uint32_t          nbytes = (uint32_t)r->width / 8u;
        if (slot >= bo_base_count || bo_bases == NULL) {
            return LITENPU_ERR_BAD_PACKAGE;
        }
        if (r->kind == (uint8_t)LP_RELOC_KIND_ABS_BASE) {
            value = bo_bases[slot];
        } else if (r->kind == (uint8_t)LP_RELOC_KIND_BASE_PLUS_OFFSET) {
            if (bo_bases[slot] > (UINT64_MAX - (uint64_t)r->bo_byte_offset)) {
                return LITENPU_ERR_BAD_PACKAGE;
            }
            value = bo_bases[slot] + (uint64_t)r->bo_byte_offset;
        } else {
            return LITENPU_ERR_BAD_PACKAGE;
        }
        if (r->width == (uint8_t)LP_RELOC_WIDTH_32) {
            if (value > 0xFFFFFFFFULL) {
                return LITENPU_ERR_BAD_PACKAGE;
            }
            lp_hwd_store_le32(template_copy + r->template_byte_offset,
                              (uint32_t)value);
        } else if (r->width == (uint8_t)LP_RELOC_WIDTH_64) {
            lp_ldi_wr64(template_copy + r->template_byte_offset, value);
        } else {
            return LITENPU_ERR_BAD_PACKAGE;
        }
        (void)nbytes;
    }
    return LITENPU_OK;
}

/* Raw v6 Wire Unpack Helpers ------------------------------------------------------------------- */

/* Raw Waits / Conflict / Tile Loop / Reloc Validation Helpers ---------------------------------- */

static int lp_pv_validate_waits_raw(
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

static int lp_pv_validate_access_conflicts_raw(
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

static int lp_pv_validate_tile_loop_raw(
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

static int lp_pv_validate_source_op(uint32_t value, uint32_t source_op_count)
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

static int lp_pv_validate_name_ref(uint32_t value, uint32_t name_count)
{
    if (value == (uint32_t)LP_NAME_REF_NONE) {
        return LITENPU_OK;
    }
    if (value >= name_count) {
        return LITENPU_ERR_BAD_PLAN;
    }
    return LITENPU_OK;
}

static int lp_pv_reloc_zone_for_intra(uint32_t intra)
{
    if (intra == (uint32_t)LP_HWD_FIELD_IN_BASE_OFFSET) {
        return 0;
    }
    if (intra == (uint32_t)LP_HWD_FIELD_WEIGHT_BASE_OFFSET) {
        return 1;
    }
    if (intra == (uint32_t)LP_HWD_FIELD_EPI_BASE_OFFSET) {
        return 2;
    }
    if (intra == (uint32_t)LP_HWD_FIELD_OUT_BASE_OFFSET) {
        return 3;
    }
    if (intra == (uint32_t)LP_HWD_FIELD_IN2_BASE_OFFSET) {
        return 4;
    }
    if (intra == (uint32_t)LP_HWD_FIELD_IN2_STRIDE_OFFSET) {
        return 5;
    }
    return -1;
}

static int lp_pv_reloc_covers_zone(
    const uint8_t *reloc_raw,
    uint32_t       zone,
    uint32_t      *desc_out)
{
    uint64_t start = (uint64_t)lp_ldi_rd32(
        reloc_raw + LP_RELOC_OFFSET_TEMPLATE_BYTE_OFFSET);
    uint8_t width = reloc_raw[LP_RELOC_OFFSET_WIDTH];
    uint32_t desc_index = (uint32_t)(start / (uint64_t)LP_HWD_BYTES);
    uint32_t intra = (uint32_t)(start % (uint64_t)LP_HWD_BYTES);

    if (width == (uint8_t)LP_RELOC_WIDTH_32) {
        int z = lp_pv_reloc_zone_for_intra(intra);
        if (z < 0 || (uint32_t)z != zone) {
            return 0;
        }
    } else if (width == (uint8_t)LP_RELOC_WIDTH_64) {
        if (zone > 1u) {
            return 0;
        }
    } else {
        return 0;
    }
    *desc_out = desc_index;
    return 1;
}

static uint32_t lp_pv_reloc_owner_step(
    const uint8_t *steps_raw,
    uint32_t       step_count,
    uint32_t       start,
    uint64_t       end)
{
    uint32_t j;
    for (j = 0u; j < step_count; ++j) {
        lp_step_t s;
        lp_ldi_unpack_step(steps_raw + (size_t)j * LP_STEP_BYTES, &s);
        if (s.template_size > 0u) {
            uint64_t lo = (uint64_t)s.template_offset;
            uint64_t hi = lo + (uint64_t)s.template_size;
            if (lo <= (uint64_t)start && end <= hi) {
                return j;
            }
        }
    }
    return LP_LOAD_INDEX_NONE;
}

static int lp_pv_validate_relocs_raw(
    const uint8_t  *relocs_raw,
    uint32_t        reloc_count,
    const uint8_t  *steps_raw,
    uint32_t        step_count,
    uint32_t        buffer_count,
    const uint8_t  *templates_raw,
    uint32_t        templates_size,
    uint32_t        steps_off,
    uint32_t        relocs_off,
    lp_load_diag_t *diag)
{
    uint32_t i;
    uint32_t j;
    int      any_template = 0;

    (void)steps_off;
    for (i = 0u; i < step_count; ++i) {
        lp_step_t s;
        lp_ldi_unpack_step(steps_raw + (size_t)i * LP_STEP_BYTES, &s);
        if (s.template_size > 0u) {
            any_template = 1;
            break;
        }
    }
    if (any_template == 0 && reloc_count > 0u) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_RELOCS,
                           LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE, relocs_off,
                           0u, reloc_count);
    }
    {
        int32_t  owner_hint = -1;
        uint32_t owner_hint_step = LP_LOAD_INDEX_NONE;
        uint64_t hint_lo = 0ULL;
        uint64_t hint_hi = 0ULL;
        for (i = 0u; i < reloc_count; ++i) {
            const uint8_t *p = relocs_raw + (size_t)i * LP_RELOC_BYTES;
            uint32_t       pos = relocs_off + i * LP_RELOC_BYTES;
            uint32_t       start;
            uint32_t       slot;
            uint8_t        width;
            uint8_t        kind;
            uint16_t       flags;
            uint32_t       nbytes;
            uint64_t       end;
            int            owned = 0;
            uint32_t       owner_step = LP_LOAD_INDEX_NONE;
            uint32_t       tile_index;
            uint64_t       desc_start;
            uint32_t       intra;
            uint32_t       w15;
            uint32_t       opcode;

            if (p[LP_RELOC_OFFSET_BO_BYTE_OFFSET - 2u] != 0u ||
                p[LP_RELOC_OFFSET_BO_BYTE_OFFSET - 1u] != 0u) {
                return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                                   LP_SECTION_ID_RELOCS, LP_LOAD_INDEX_NONE,
                                   LP_LOAD_INDEX_NONE,
                                   pos + LP_RELOC_OFFSET_BO_SLOT, 0u, 1u);
            }
            width = p[LP_RELOC_OFFSET_WIDTH];
            kind  = p[LP_RELOC_OFFSET_KIND];
            if (width != (uint8_t)LP_RELOC_WIDTH_32 &&
                width != (uint8_t)LP_RELOC_WIDTH_64) {
                return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                                   LP_SECTION_ID_RELOCS, LP_LOAD_INDEX_NONE,
                                   LP_LOAD_INDEX_NONE,
                                   pos + LP_RELOC_OFFSET_WIDTH,
                                   (uint64_t)LP_RELOC_WIDTH_32, width);
            }
            if (kind != (uint8_t)LP_RELOC_KIND_ABS_BASE &&
                kind != (uint8_t)LP_RELOC_KIND_BASE_PLUS_OFFSET) {
                return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                                   LP_SECTION_ID_RELOCS, LP_LOAD_INDEX_NONE,
                                   LP_LOAD_INDEX_NONE,
                                   pos + LP_RELOC_OFFSET_KIND,
                                   (uint64_t)LP_RELOC_KIND_ABS_BASE, kind);
            }
            flags = lp_ldi_rd16(p + LP_RELOC_OFFSET_FLAGS);
            if (flags != 0u) {
                return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                                   LP_SECTION_ID_RELOCS, LP_LOAD_INDEX_NONE,
                                   LP_LOAD_INDEX_NONE,
                                   pos + LP_RELOC_OFFSET_FLAGS, 0u, flags);
            }
            start = lp_ldi_rd32(p + LP_RELOC_OFFSET_TEMPLATE_BYTE_OFFSET);
            slot  = (uint32_t)lp_ldi_rd16(p + LP_RELOC_OFFSET_BO_SLOT);
            if (slot >= buffer_count) {
                return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                                   LP_SECTION_ID_RELOCS, LP_LOAD_INDEX_NONE,
                                   LP_LOAD_INDEX_NONE,
                                   pos + LP_RELOC_OFFSET_BO_SLOT,
                                   (uint64_t)buffer_count, slot);
            }
            nbytes = (uint32_t)width / 8u;
            end = (uint64_t)start + (uint64_t)nbytes;
            if (end > (uint64_t)templates_size) {
                return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                                   LP_SECTION_ID_RELOCS, LP_LOAD_INDEX_NONE,
                                   start / (uint32_t)LP_HWD_BYTES,
                                   pos + LP_RELOC_OFFSET_TEMPLATE_BYTE_OFFSET,
                                   templates_size, end);
            }
            if (owner_hint >= 0 && hint_hi > hint_lo &&
                hint_lo <= (uint64_t)start && end <= hint_hi) {
                owned = 1;
                owner_step = owner_hint_step;
            }
            if (owned == 0) {
                for (j = 0u; j < step_count; ++j) {
                    lp_step_t s;
                    lp_ldi_unpack_step(steps_raw + (size_t)j * LP_STEP_BYTES, &s);
                    if (s.template_size > 0u) {
                        uint64_t lo = (uint64_t)s.template_offset;
                        uint64_t hi = lo + (uint64_t)s.template_size;
                        if (lo <= (uint64_t)start && end <= hi) {
                            owned = 1;
                            owner_hint = (int32_t)j;
                            owner_hint_step = j;
                            owner_step = j;
                            hint_lo = lo;
                            hint_hi = hi;
                            break;
                        }
                    }
                }
            }
            if (owned == 0) {
                return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                                   LP_SECTION_ID_RELOCS, LP_LOAD_INDEX_NONE,
                                   start / (uint32_t)LP_HWD_BYTES,
                                   pos + LP_RELOC_OFFSET_TEMPLATE_BYTE_OFFSET,
                                   0u, start);
            }
            if (templates_raw == NULL) {
                return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                                   LP_SECTION_ID_RELOCS, owner_step,
                                   start / (uint32_t)LP_HWD_BYTES,
                                   pos, 0u, 0u);
            }
            tile_index = start / (uint32_t)LP_HWD_BYTES;
            desc_start = (uint64_t)tile_index * (uint64_t)LP_HWD_BYTES;
            if (end > desc_start + (uint64_t)LP_HWD_BYTES) {
                return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                                   LP_SECTION_ID_RELOCS, owner_step,
                                   tile_index,
                                   pos + LP_RELOC_OFFSET_TEMPLATE_BYTE_OFFSET,
                                   desc_start + LP_HWD_BYTES, end);
            }
            intra = (uint32_t)((uint64_t)start - desc_start);
            w15 = lp_hwd_load_le32(templates_raw + (size_t)desc_start +
                                   LP_HWD_FIELD_ADDR_SPACE_CFG_OFFSET);
            opcode = lp_hwd_get_addr_space_cfg_opcode(w15);
            if (width == (uint8_t)LP_RELOC_WIDTH_32) {
                int allowed = (intra == LP_HWD_FIELD_IN_BASE_OFFSET ||
                               intra == LP_HWD_FIELD_WEIGHT_BASE_OFFSET ||
                               intra == LP_HWD_FIELD_EPI_BASE_OFFSET ||
                               intra == LP_HWD_FIELD_OUT_BASE_OFFSET ||
                               intra == LP_HWD_FIELD_IN2_BASE_OFFSET ||
                               intra == LP_HWD_FIELD_IN2_STRIDE_OFFSET);
                if ((intra % 4u) != 0u || allowed == 0) {
                    return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                                       LP_SECTION_ID_RELOCS, owner_step,
                                       tile_index,
                                       pos + LP_RELOC_OFFSET_TEMPLATE_BYTE_OFFSET,
                                       0u, intra);
                }
                if (opcode != (uint32_t)LP_HWD_DESC_OPCODE_TILE) {
                    return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                                       LP_SECTION_ID_RELOCS, owner_step,
                                       tile_index,
                                       pos + LP_RELOC_OFFSET_TEMPLATE_BYTE_OFFSET,
                                       (uint64_t)LP_HWD_DESC_OPCODE_TILE,
                                       opcode);
                }
            } else {
                uint32_t space_id;
                if (intra != (uint32_t)LP_HWD_FIELD_IN_BASE_OFFSET) {
                    return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                                       LP_SECTION_ID_RELOCS, owner_step,
                                       tile_index,
                                       pos + LP_RELOC_OFFSET_TEMPLATE_BYTE_OFFSET,
                                       (uint64_t)LP_HWD_FIELD_IN_BASE_OFFSET,
                                       intra);
                }
                if (opcode != (uint32_t)LP_HWD_DESC_OPCODE_OP_SET_BASE) {
                    return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                                       LP_SECTION_ID_RELOCS, owner_step,
                                       tile_index,
                                       pos + LP_RELOC_OFFSET_TEMPLATE_BYTE_OFFSET,
                                       (uint64_t)LP_HWD_DESC_OPCODE_OP_SET_BASE,
                                       opcode);
                }
                space_id = lp_hwd_get_addr_space_cfg_op_space_id(w15);
                if (space_id > (uint32_t)LP_HWD_MAX_SET_BASE_SPACE_ID) {
                    return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                                       LP_SECTION_ID_RELOCS, owner_step,
                                       tile_index,
                                       pos + LP_RELOC_OFFSET_TEMPLATE_BYTE_OFFSET,
                                       (uint64_t)LP_HWD_MAX_SET_BASE_SPACE_ID,
                                       space_id);
                }
            }
        }
        /*
         * Duplicate/overlap validation preserves the legacy diagnostic pair
         * ordering (earliest earlier reloc i, then earliest later reloc j).
         * Valid packages run O(6 * reloc_count) zone scans with one bounded
         * template bitset; a match then localizes the earliest overlapping
         * later reloc with one extra O(reloc_count) scan per zone.
         */
        {
            uint32_t template_count = templates_size / (uint32_t)LP_HWD_BYTES;
            uint32_t zone_words = (template_count + 31u) / 32u;
            uint32_t zone_bits[(LP_MAX_TEMPLATES + 31u) / 32u];
            uint32_t z;
            uint32_t best_h = LP_LOAD_INDEX_NONE;
            uint32_t best_j = LP_LOAD_INDEX_NONE;
            if (template_count > (uint32_t)LP_MAX_TEMPLATES) {
                return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                                   LP_SECTION_ID_RELOCS, LP_LOAD_INDEX_NONE,
                                   LP_LOAD_INDEX_NONE, relocs_off,
                                   (uint64_t)LP_MAX_TEMPLATES, template_count);
            }
            for (z = 0u; z < 6u; ++z) {
                uint32_t idx;
                uint32_t cand_h = LP_LOAD_INDEX_NONE;
                uint32_t desc_h = 0u;
                uint32_t w;
                for (w = 0u; w < zone_words; ++w) {
                    zone_bits[w] = 0u;
                }
                for (idx = reloc_count; idx > 0u; --idx) {
                    uint32_t desc_index = 0u;
                    if (lp_pv_reloc_covers_zone(
                            relocs_raw + (size_t)(idx - 1u) * LP_RELOC_BYTES,
                            z, &desc_index) == 0) {
                        continue;
                    }
                    if (desc_index >= template_count) {
                        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                                           LP_SECTION_ID_RELOCS,
                                           LP_LOAD_INDEX_NONE, desc_index,
                                           relocs_off +
                                               (idx - 1u) * LP_RELOC_BYTES,
                                           (uint64_t)template_count,
                                           desc_index);
                    }
                    if (lp_ldi_bits_test(zone_bits, desc_index) != 0) {
                        cand_h = idx - 1u;
                        desc_h = desc_index;
                    } else {
                        lp_ldi_bits_set(zone_bits, desc_index);
                    }
                }
                if (cand_h != LP_LOAD_INDEX_NONE) {
                    uint32_t cand_j = LP_LOAD_INDEX_NONE;
                    for (j = cand_h + 1u; j < reloc_count; ++j) {
                        uint32_t desc_j = 0u;
                        if (lp_pv_reloc_covers_zone(
                                relocs_raw + (size_t)j * LP_RELOC_BYTES,
                                z, &desc_j) != 0 &&
                            desc_j == desc_h) {
                            cand_j = j;
                            break;
                        }
                    }
                    if (cand_j != LP_LOAD_INDEX_NONE &&
                        (best_h == LP_LOAD_INDEX_NONE ||
                         cand_h < best_h ||
                         (cand_h == best_h && cand_j < best_j))) {
                        best_h = cand_h;
                        best_j = cand_j;
                    }
                }
            }
            if (best_h != LP_LOAD_INDEX_NONE) {
                const uint8_t *ph = relocs_raw +
                                    (size_t)best_h * LP_RELOC_BYTES;
                const uint8_t *pj = relocs_raw +
                                    (size_t)best_j * LP_RELOC_BYTES;
                uint32_t start_h = lp_ldi_rd32(
                    ph + LP_RELOC_OFFSET_TEMPLATE_BYTE_OFFSET);
                uint8_t width_h = ph[LP_RELOC_OFFSET_WIDTH];
                uint64_t end_h = (uint64_t)start_h +
                                 (uint64_t)((uint32_t)width_h / 8u);
                uint32_t start_j = lp_ldi_rd32(
                    pj + LP_RELOC_OFFSET_TEMPLATE_BYTE_OFFSET);
                uint32_t owner = lp_pv_reloc_owner_step(steps_raw, step_count,
                                                       start_h, end_h);
                return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                                   LP_SECTION_ID_RELOCS, owner,
                                   start_h / (uint32_t)LP_HWD_BYTES,
                                   relocs_off + best_j * LP_RELOC_BYTES,
                                   end_h, start_j);
            }
        }
    }
    return LITENPU_OK;
}

static uint32_t lp_pv_owner_step_for_template(
    const uint8_t *steps_raw,
    uint32_t       step_count,
    uint32_t       template_off)
{
    uint32_t i;
    if (steps_raw == NULL) {
        return LP_LOAD_INDEX_NONE;
    }
    for (i = 0u; i < step_count; ++i) {
        lp_step_t step;
        uint64_t  lo;
        uint64_t  hi;
        lp_ldi_unpack_step(steps_raw + (size_t)i * LP_STEP_BYTES, &step);
        if (step.template_size == 0u) {
            continue;
        }
        lo = (uint64_t)step.template_offset;
        hi = lo + (uint64_t)step.template_size;
        if (lo <= (uint64_t)template_off &&
            (uint64_t)template_off + (uint64_t)LP_HWD_BYTES <= hi) {
            return i;
        }
    }
    return LP_LOAD_INDEX_NONE;
}

/*
 * Load-time view hardening moved from the loader's former second validation pass.
 * Runs only after the base/quant/step/reloc/template/descriptor/geometry/feature
 * gates succeed, preserving the previous validator-then-loader rejection order
 * and exact diagnostic fields for non-duplicate buffer accounting and tensor
 * dimensions/tails/strides checks (base duplicate checks stayed in the single
 * validator pass and were removed from the loader).
 */

static int lp_pv_validate_tensor_view_hardening(
    const lp_tensor_desc_t *t,
    uint32_t                tp_off,
    lp_load_diag_t         *diag)
{
    uint32_t bits;
    uint32_t elem_bytes;
    int      packed4;
    uint32_t i;
    uint32_t ndim = (uint32_t)t->ndim;
    uint64_t count;
    uint64_t trailing;
    uint64_t row_logical;
    int      rc;

    rc = lp_ldi_dtype_info(t->dtype, &bits, &elem_bytes, &packed4);
    (void)bits;
    if (rc != LITENPU_OK) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                           LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                           tp_off + LP_TENSOR_DESC_OFFSET_DTYPE,
                           (uint64_t)LP_LD_DTYPE_INT8, t->dtype);
    }
    for (i = ndim; i < (uint32_t)LP_MAX_DIMS; ++i) {
        if (t->dims[i] != 0u) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN,
                               LP_SECTION_ID_TENSORS, LP_LOAD_INDEX_NONE,
                               LP_LOAD_INDEX_NONE,
                               tp_off + LP_TENSOR_DESC_OFFSET_DIMS + i * 4u,
                               0u, t->dims[i]);
        }
        if (t->elem_strides[i] != 0u) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN,
                               LP_SECTION_ID_TENSORS, LP_LOAD_INDEX_NONE,
                               LP_LOAD_INDEX_NONE,
                               tp_off + LP_TENSOR_DESC_OFFSET_ELEM_STRIDES +
                                   i * 4u,
                               0u, t->elem_strides[i]);
        }
        if (t->byte_strides[i] != 0u) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN,
                               LP_SECTION_ID_TENSORS, LP_LOAD_INDEX_NONE,
                               LP_LOAD_INDEX_NONE,
                               tp_off + LP_TENSOR_DESC_OFFSET_BYTE_STRIDES +
                                   i * 4u,
                               0u, t->byte_strides[i]);
        }
    }
    count = 1ULL;
    for (i = 0u; i < ndim; ++i) {
        if (t->dims[i] != 0u &&
            count > (UINT64_MAX / (uint64_t)t->dims[i])) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN,
                               LP_SECTION_ID_TENSORS, LP_LOAD_INDEX_NONE,
                               LP_LOAD_INDEX_NONE,
                               tp_off + LP_TENSOR_DESC_OFFSET_DIMS + i * 4u,
                               UINT64_MAX, count);
        }
        count *= (uint64_t)t->dims[i];
    }
    if (ndim >= 1u && t->valid_m != 0u && t->valid_m > t->dims[0]) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                           LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                           tp_off + LP_TENSOR_DESC_OFFSET_VALID_M,
                           (uint64_t)t->dims[0], (uint64_t)t->valid_m);
    }
    if (ndim >= 2u) {
        if (t->valid_n != 0u) {
            if (t->valid_n > t->dims[1]) {
                return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN,
                                   LP_SECTION_ID_TENSORS, LP_LOAD_INDEX_NONE,
                                   LP_LOAD_INDEX_NONE,
                                   tp_off + LP_TENSOR_DESC_OFFSET_VALID_N,
                                   (uint64_t)t->dims[1],
                                   (uint64_t)t->valid_n);
            }
        } else if (ndim == 2u && t->valid_k != 0u &&
                   t->valid_k > t->dims[1]) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN,
                               LP_SECTION_ID_TENSORS, LP_LOAD_INDEX_NONE,
                               LP_LOAD_INDEX_NONE,
                               tp_off + LP_TENSOR_DESC_OFFSET_VALID_K,
                               (uint64_t)t->dims[1], (uint64_t)t->valid_k);
        }
    } else if (ndim == 1u) {
        if (t->valid_n != 0u || t->valid_k != 0u) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN,
                               LP_SECTION_ID_TENSORS, LP_LOAD_INDEX_NONE,
                               LP_LOAD_INDEX_NONE,
                               tp_off + LP_TENSOR_DESC_OFFSET_VALID_N, 0u,
                               (uint64_t)(t->valid_n != 0u ?
                                              t->valid_n : t->valid_k));
        }
    }
    if (ndim >= 3u && t->valid_k != 0u && t->valid_k > t->dims[2]) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                           LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                           tp_off + LP_TENSOR_DESC_OFFSET_VALID_K,
                           (uint64_t)t->dims[2], (uint64_t)t->valid_k);
    }
    trailing = 1ULL;
    if (ndim >= 2u) {
        for (i = 1u; i < ndim; ++i) {
            if (t->dims[i] != 0u &&
                trailing > (UINT64_MAX / (uint64_t)t->dims[i])) {
                return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN,
                                   LP_SECTION_ID_TENSORS, LP_LOAD_INDEX_NONE,
                                   LP_LOAD_INDEX_NONE,
                                   tp_off + LP_TENSOR_DESC_OFFSET_DIMS +
                                       i * 4u,
                                   UINT64_MAX, trailing);
            }
            trailing *= (uint64_t)t->dims[i];
        }
    }
    if (packed4 != 0) {
        if (trailing > (UINT64_MAX - 1ULL)) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN,
                               LP_SECTION_ID_TENSORS, LP_LOAD_INDEX_NONE,
                               LP_LOAD_INDEX_NONE,
                               tp_off + LP_TENSOR_DESC_OFFSET_DIMS,
                               UINT64_MAX, trailing);
        }
        row_logical = (trailing + 1ULL) / 2ULL;
    } else {
        if (trailing > (UINT64_MAX / (uint64_t)elem_bytes)) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN,
                               LP_SECTION_ID_TENSORS, LP_LOAD_INDEX_NONE,
                               LP_LOAD_INDEX_NONE,
                               tp_off + LP_TENSOR_DESC_OFFSET_DIMS,
                               UINT64_MAX, trailing);
        }
        row_logical = trailing * (uint64_t)elem_bytes;
    }
    if (t->layout_kind != (uint8_t)LP_LAYOUT_TILED_BLOCKED && ndim >= 2u) {
        if (row_logical > 0xFFFFFFFFULL) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN,
                               LP_SECTION_ID_TENSORS, LP_LOAD_INDEX_NONE,
                               LP_LOAD_INDEX_NONE,
                               tp_off + LP_TENSOR_DESC_OFFSET_ROW_STRIDE_BYTES,
                               0xFFFFFFFFULL, row_logical);
        }
        if (t->row_stride_bytes != 0u &&
            (uint64_t)t->row_stride_bytes < row_logical) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN,
                               LP_SECTION_ID_TENSORS, LP_LOAD_INDEX_NONE,
                               LP_LOAD_INDEX_NONE,
                               tp_off + LP_TENSOR_DESC_OFFSET_ROW_STRIDE_BYTES,
                               row_logical, (uint64_t)t->row_stride_bytes);
        }
        if (t->row_stride_bytes != 0u && t->byte_strides[0] != 0u &&
            t->byte_strides[0] != t->row_stride_bytes) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN,
                               LP_SECTION_ID_TENSORS, LP_LOAD_INDEX_NONE,
                               LP_LOAD_INDEX_NONE,
                               tp_off + LP_TENSOR_DESC_OFFSET_BYTE_STRIDES,
                               (uint64_t)t->row_stride_bytes,
                               (uint64_t)t->byte_strides[0]);
        }
    }
    if (t->layout_kind != (uint8_t)LP_LAYOUT_TILED_BLOCKED && packed4 == 0) {
        uint64_t dense_elem = 1ULL;
        for (i = ndim; i > 0u; --i) {
            uint32_t idx = i - 1u;
            if (t->elem_strides[idx] != 0u &&
                (uint64_t)t->elem_strides[idx] != dense_elem) {
                return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN,
                                   LP_SECTION_ID_TENSORS,
                                   LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                                   tp_off + LP_TENSOR_DESC_OFFSET_ELEM_STRIDES +
                                       idx * 4u,
                                   dense_elem,
                                   (uint64_t)t->elem_strides[idx]);
            }
            dense_elem *= (uint64_t)t->dims[idx];
        }
        for (i = 0u; i < ndim; ++i) {
            if (t->elem_strides[i] != 0u) {
                uint64_t bs = (uint64_t)t->elem_strides[i] *
                              (uint64_t)elem_bytes;
                if (bs > 0xFFFFFFFFULL) {
                    return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN,
                                       LP_SECTION_ID_TENSORS,
                                       LP_LOAD_INDEX_NONE,
                                       LP_LOAD_INDEX_NONE,
                                       tp_off +
                                           LP_TENSOR_DESC_OFFSET_ELEM_STRIDES +
                                           i * 4u,
                                       0xFFFFFFFFULL, bs);
                }
                if (t->byte_strides[i] != 0u &&
                    (uint64_t)t->byte_strides[i] < bs) {
                    return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN,
                                       LP_SECTION_ID_TENSORS,
                                       LP_LOAD_INDEX_NONE,
                                       LP_LOAD_INDEX_NONE,
                                       tp_off +
                                           LP_TENSOR_DESC_OFFSET_BYTE_STRIDES +
                                           i * 4u,
                                       bs, (uint64_t)t->byte_strides[i]);
                } else if (i > 0u && t->byte_strides[i] != 0u &&
                           (uint64_t)t->byte_strides[i] != bs) {
                    return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN,
                                       LP_SECTION_ID_TENSORS,
                                       LP_LOAD_INDEX_NONE,
                                       LP_LOAD_INDEX_NONE,
                                       tp_off +
                                           LP_TENSOR_DESC_OFFSET_BYTE_STRIDES +
                                           i * 4u,
                                       bs, (uint64_t)t->byte_strides[i]);
                }
            }
        }
    }
    return LITENPU_OK;
}

static int lp_pv_validate_load_hardening(
    const uint8_t *buffers_raw,
    uint32_t       buffer_count,
    uint32_t       buffers_off,
    uint32_t       templates_size,
    uint32_t       reloc_count,
    const uint8_t *tensors_raw,
    uint32_t       tensor_count,
    uint32_t       tensors_off,
    lp_load_diag_t *diag)
{
    uint32_t i;
    uint64_t model_bytes = 0ULL;
    uint64_t workspace_bytes = 0ULL;

    for (i = 0u; i < buffer_count; ++i) {
        lp_buffer_slot_t b;
        uint64_t slot_bytes;
        uint32_t pos = buffers_off + i * LP_BUFFER_SLOT_BYTES;
        lp_ldi_unpack_buffer(buffers_raw + (size_t)i * LP_BUFFER_SLOT_BYTES,
                             &b);
        if (b.size > UINT64_MAX / (uint64_t)b.copies) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN,
                               LP_SECTION_ID_BUFFERS, LP_LOAD_INDEX_NONE,
                               LP_LOAD_INDEX_NONE,
                               pos + LP_BUFFER_SLOT_OFFSET_SIZE,
                               UINT64_MAX, b.size);
        }
        slot_bytes = b.size * (uint64_t)b.copies;
        if (b.owner_class == (uint8_t)LP_BUF_OWNER_WEIGHTS ||
            b.owner_class == (uint8_t)LP_BUF_OWNER_CONSTANT) {
            if (model_bytes > UINT64_MAX - slot_bytes) {
                return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN,
                                   LP_SECTION_ID_BUFFERS, LP_LOAD_INDEX_NONE,
                                   LP_LOAD_INDEX_NONE, pos,
                                   UINT64_MAX, model_bytes);
            }
            model_bytes += slot_bytes;
        } else {
            if (workspace_bytes > UINT64_MAX - slot_bytes) {
                return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN,
                                   LP_SECTION_ID_BUFFERS, LP_LOAD_INDEX_NONE,
                                   LP_LOAD_INDEX_NONE, pos,
                                   UINT64_MAX, workspace_bytes);
            }
            workspace_bytes += slot_bytes;
        }
    }
    if (model_bytes > UINT64_MAX - (uint64_t)templates_size) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                           LP_SECTION_ID_TEMPLATES, LP_LOAD_INDEX_NONE,
                           LP_LOAD_INDEX_NONE, 0u,
                           UINT64_MAX, model_bytes);
    }
    model_bytes += (uint64_t)templates_size;
    if (model_bytes > UINT64_MAX - (uint64_t)reloc_count * (uint64_t)LP_RELOC_BYTES) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                           LP_SECTION_ID_RELOCS, LP_LOAD_INDEX_NONE,
                           LP_LOAD_INDEX_NONE, 0u,
                           UINT64_MAX, model_bytes);
    }
    for (i = 0u; i < tensor_count; ++i) {
        const uint8_t *tp = tensors_raw + (size_t)i * LP_TENSOR_DESC_BYTES;
        lp_tensor_desc_t t;
        int rc;
        lp_ldi_unpack_tensor(tp, &t);
        rc = lp_pv_validate_tensor_view_hardening(
            &t, tensors_off + i * LP_TENSOR_DESC_BYTES, diag);
        if (rc != LITENPU_OK) {
            return rc;
        }
    }
    return LITENPU_OK;
}


/*
 * Load-time LCP2 CONSTANTS/OpRecord/ComputePayload/GemmParams/V6IoRecord
 * validation moved from runtime decoders and lazy execution paths. Runs in the
 * single validator pass after all legacy schema/dependency/descriptor/geometry
 * gates so previous rejection order and diagnostics remain unchanged.
 */

static int lp_pv_op_type_known(uint8_t op_type)
{
    switch (op_type) {
    case 0x00u: case 0x01u: case 0x02u: case 0x03u: case 0x04u: case 0x05u:
    case 0x10u: case 0x11u: case 0x12u: case 0x13u: case 0x14u: case 0x15u:
    case 0x16u: case 0x17u: case 0x18u: case 0x19u: case 0x1Au: case 0x1Bu:
    case 0x1Cu: case 0x1Du: case 0x1Eu: case 0x1Fu: case 0x20u: case 0x21u:
    case 0x22u: case 0x23u: case 0x24u: case 0x25u: case 0x26u: case 0x27u:
    case 0x28u: case 0x29u:
        return 1;
    default:
        return 0;
    }
}

static int lp_pv_op_dtype_valid(uint8_t dt)
{
    return (dt == (uint8_t)LITENPU_DTYPE_INT8 ||
            dt == (uint8_t)LITENPU_DTYPE_UINT8 ||
            dt == (uint8_t)LITENPU_DTYPE_INT4 ||
            dt == (uint8_t)LITENPU_DTYPE_UINT4 ||
            dt == (uint8_t)LITENPU_DTYPE_INT32) ? 1 : 0;
}

static int lp_pv_act_dtype_valid(uint8_t dt)
{
    return (dt == (uint8_t)LITENPU_DTYPE_INT8 ||
            dt == (uint8_t)LITENPU_DTYPE_UINT8) ? 1 : 0;
}

static int lp_pv_w_dtype_valid(uint8_t dt)
{
    return (dt == (uint8_t)LITENPU_DTYPE_INT8 ||
            dt == (uint8_t)LITENPU_DTYPE_UINT8 ||
            dt == (uint8_t)LITENPU_DTYPE_INT4 ||
            dt == (uint8_t)LITENPU_DTYPE_UINT4) ? 1 : 0;
}

static int lp_pv_constants_fail(
    lp_load_diag_t *diag,
    int             code,
    uint32_t        field_off,
    uint64_t        expected,
    uint64_t        actual)
{
    return lp_ldi_fail(diag, code, LP_SECTION_ID_CONSTANTS,
                       LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                       field_off, expected, actual);
}

static int lp_pv_validate_step_kind_template(
    const lp_step_t *step,
    uint32_t         step_index,
    uint32_t         step_pos,
    uint32_t         templates_size,
    lp_load_diag_t  *diag)
{
    if (step->kind == (uint8_t)LP_STEP_COMPACT_ROWS) {
        return lp_ldi_fail(diag, LITENPU_ERR_UNSUPPORTED_OP,
            LP_SECTION_ID_STEPS, step_index, LP_LOAD_INDEX_NONE,
            step_pos + LP_STEP_OFFSET_KIND, 0u, step->kind);
    }
    if (step->kind == (uint8_t)LP_STEP_COMPUTE_HW) {
        if (step->template_size == 0u ||
            (step->template_size % (uint32_t)LP_HWD_BYTES) != 0u ||
            (step->template_offset % (uint32_t)LP_HWD_BYTES) != 0u ||
            (uint64_t)step->template_offset + (uint64_t)step->template_size >
                (uint64_t)templates_size) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN,
                LP_SECTION_ID_STEPS, step_index, LP_LOAD_INDEX_NONE,
                step_pos + LP_STEP_OFFSET_TEMPLATE_SIZE,
                (uint64_t)LP_HWD_BYTES, step->template_size);
        }
    }
    return LITENPU_OK;
}

static int lp_pv_validate_gemm_record(
    const lp_gemm_params_t *gp,
    uint32_t                constants_size,
    uint32_t                params_abs_off,
    lp_load_diag_t         *diag)
{
    uint32_t min_row_stride;
    uint64_t epi_bytes;
    uint64_t weight_rows;

    if (gp->version != LP_DEC_GEMM_PARAMS_VERSION) {
        return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PLAN,
            params_abs_off + (uint32_t)offsetof(lp_gemm_params_t, version),
            (uint64_t)LP_DEC_GEMM_PARAMS_VERSION, gp->version);
    }
    if (gp->m == 0u || gp->n == 0u || gp->k == 0u ||
        gp->m_padded == 0u || gp->n_padded == 0u || gp->k_padded == 0u ||
        gp->m_tiles == 0u || gp->n_tiles == 0u || gp->k_tiles == 0u ||
        gp->tile_count == 0u ||
        gp->tile_m == 0u || gp->tile_n == 0u || gp->tile_k == 0u ||
        gp->simd_k == 0u) {
        return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PLAN,
            params_abs_off + (uint32_t)offsetof(lp_gemm_params_t, m),
            1u, (uint64_t)gp->m);
    }
    if ((uint64_t)gp->m_tiles * (uint64_t)gp->tile_m != (uint64_t)gp->m_padded ||
        (uint64_t)gp->n_tiles * (uint64_t)gp->tile_n != (uint64_t)gp->n_padded ||
        (uint64_t)gp->k_tiles * (uint64_t)gp->tile_k != (uint64_t)gp->k_padded ||
        (uint64_t)gp->m_tiles * (uint64_t)gp->n_tiles != (uint64_t)gp->tile_count) {
        return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PLAN,
            params_abs_off + (uint32_t)offsetof(lp_gemm_params_t, m_padded),
            (uint64_t)gp->m_tiles * (uint64_t)gp->tile_m, gp->m_padded);
    }
    if (gp->m_padded < gp->m || gp->n_padded < gp->n || gp->k_padded < gp->k) {
        return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PLAN,
            params_abs_off + (uint32_t)offsetof(lp_gemm_params_t, m_padded),
            gp->m, gp->m_padded);
    }
    if ((gp->flags & (uint16_t)(~LP_DEC_GEMM_FLAG_ALL_MASK)) != 0u) {
        return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PLAN,
            params_abs_off + (uint32_t)offsetof(lp_gemm_params_t, flags),
            (uint64_t)LP_DEC_GEMM_FLAG_ALL_MASK, gp->flags);
    }
    if ((gp->flags & LP_DEC_GEMM_FLAG_PER_CHANNEL) == 0u ||
        (gp->flags & LP_DEC_GEMM_FLAG_CANONICAL_ROW_MAJOR) == 0u) {
        return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PLAN,
            params_abs_off + (uint32_t)offsetof(lp_gemm_params_t, flags),
            (uint64_t)(LP_DEC_GEMM_FLAG_PER_CHANNEL |
                       LP_DEC_GEMM_FLAG_CANONICAL_ROW_MAJOR), gp->flags);
    }
    if (gp->reserved_u16 != 0u || gp->reserved_u8_0 != 0u ||
        gp->reserved_u8_1 != 0u || gp->reserved_u8_2 != 0u ||
        gp->reserved_u8_3 != 0u) {
        return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PLAN,
            params_abs_off + (uint32_t)offsetof(lp_gemm_params_t, reserved_u16),
            0u, (uint64_t)gp->reserved_u16);
    }
    if (lp_pv_act_dtype_valid(gp->in_dtype) == 0 ||
        lp_pv_act_dtype_valid(gp->out_dtype) == 0 ||
        lp_pv_w_dtype_valid(gp->w_dtype) == 0 ||
        gp->act_type > (uint8_t)LITENPU_ACT_CLAMP) {
        return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PLAN,
            params_abs_off + (uint32_t)offsetof(lp_gemm_params_t, in_dtype),
            1u, gp->in_dtype);
    }
    if (gp->epilogue_record_bytes != LP_DEC_EPILOGUE_RECORD_BYTES) {
        return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PLAN,
            params_abs_off + (uint32_t)offsetof(lp_gemm_params_t, epilogue_record_bytes),
            (uint64_t)LP_DEC_EPILOGUE_RECORD_BYTES, gp->epilogue_record_bytes);
    }
    if (gp->epilogue_count < gp->n) {
        return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PLAN,
            params_abs_off + (uint32_t)offsetof(lp_gemm_params_t, epilogue_count),
            gp->n, gp->epilogue_count);
    }
    if (gp->w_dtype == (uint8_t)LITENPU_DTYPE_INT4 ||
        gp->w_dtype == (uint8_t)LITENPU_DTYPE_UINT4) {
        min_row_stride = (gp->k >> 1) + (gp->k & 1u);
    } else {
        min_row_stride = gp->k;
    }
    if (gp->weight_row_stride_bytes < min_row_stride) {
        return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PLAN,
            params_abs_off + (uint32_t)offsetof(lp_gemm_params_t, weight_row_stride_bytes),
            min_row_stride, gp->weight_row_stride_bytes);
    }
    weight_rows = (uint64_t)gp->n * (uint64_t)gp->weight_row_stride_bytes;
    if ((uint64_t)gp->weight_bytes < weight_rows) {
        return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PLAN,
            params_abs_off + (uint32_t)offsetof(lp_gemm_params_t, weight_bytes),
            weight_rows, gp->weight_bytes);
    }
    if ((uint64_t)gp->weight_offset + (uint64_t)gp->weight_bytes >
        (uint64_t)constants_size) {
        return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PLAN,
            params_abs_off + (uint32_t)offsetof(lp_gemm_params_t, weight_offset),
            constants_size,
            (uint64_t)gp->weight_offset + gp->weight_bytes);
    }
    epi_bytes = (uint64_t)gp->epilogue_count *
                (uint64_t)LP_DEC_EPILOGUE_RECORD_BYTES;
    if ((uint64_t)gp->epilogue_offset + epi_bytes >
        (uint64_t)constants_size) {
        return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PLAN,
            params_abs_off + (uint32_t)offsetof(lp_gemm_params_t, epilogue_offset),
            constants_size,
            (uint64_t)gp->epilogue_offset + epi_bytes);
    }
    if (gp->weight_scale_count > 0u &&
        (uint64_t)gp->weight_scale_ref +
            ((uint64_t)gp->weight_scale_count << 2) >
            (uint64_t)constants_size) {
        return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PLAN,
            params_abs_off + (uint32_t)offsetof(lp_gemm_params_t, weight_scale_ref),
            constants_size,
            (uint64_t)gp->weight_scale_ref +
                ((uint64_t)gp->weight_scale_count << 2));
    }
    if (gp->weight_zp_count > 0u &&
        (uint64_t)gp->weight_zp_ref + (uint64_t)gp->weight_zp_count >
            (uint64_t)constants_size) {
        return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PLAN,
            params_abs_off + (uint32_t)offsetof(lp_gemm_params_t, weight_zp_ref),
            constants_size,
            (uint64_t)gp->weight_zp_ref + gp->weight_zp_count);
    }
    if (gp->in_scale_ref != 0u &&
        (uint64_t)gp->in_scale_ref + 4ULL > (uint64_t)constants_size) {
        return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PLAN,
            params_abs_off + (uint32_t)offsetof(lp_gemm_params_t, in_scale_ref),
            constants_size, (uint64_t)gp->in_scale_ref + 4ULL);
    }
    if (gp->out_scale_ref != 0u &&
        (uint64_t)gp->out_scale_ref + 4ULL > (uint64_t)constants_size) {
        return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PLAN,
            params_abs_off + (uint32_t)offsetof(lp_gemm_params_t, out_scale_ref),
            constants_size, (uint64_t)gp->out_scale_ref + 4ULL);
    }
    return LITENPU_OK;
}

static int lp_pv_io_prepack_invalid(
    uint32_t        ndim,
    const uint32_t *shape,
    uint8_t         dtype,
    uint8_t         layout,
    uint32_t        row_stride_bytes,
    uint32_t        byte_size,
    uint32_t       *rows_out,
    uint32_t       *ch_out)
{
    uint32_t ch = 0u;
    uint64_t rows = 1ULL;
    uint64_t need;
    uint32_t i;

    if (rows_out != NULL) {
        *rows_out = 0u;
    }
    if (ch_out != NULL) {
        *ch_out = 0u;
    }
    if (dtype != (uint8_t)LITENPU_DTYPE_INT8 &&
        dtype != (uint8_t)LITENPU_DTYPE_UINT8) {
        return 1;
    }
    if ((layout == (uint8_t)LITENPU_IO_LAYOUT_NCHW ||
         layout == (uint8_t)LITENPU_IO_LAYOUT_NCL) && ndim >= 2u) {
        ch = shape[1];
    } else {
        ch = shape[ndim - 1u];
    }
    if (layout == (uint8_t)LITENPU_IO_LAYOUT_NCHW && ndim >= 4u) {
        rows = (uint64_t)shape[0] * (uint64_t)shape[2] * (uint64_t)shape[3];
    } else if (layout == (uint8_t)LITENPU_IO_LAYOUT_NCHW && ndim == 3u) {
        rows = (uint64_t)shape[0] * (uint64_t)shape[2];
    } else if (layout == (uint8_t)LITENPU_IO_LAYOUT_NCL && ndim >= 3u) {
        rows = (uint64_t)shape[0] * (uint64_t)shape[2];
    } else {
        for (i = 0u; i + 1u < ndim; ++i) {
            if (shape[i] != 0u && rows > UINT64_MAX / (uint64_t)shape[i]) {
                return 1;
            }
            rows *= (uint64_t)shape[i];
        }
    }
    if (rows == 0ULL || rows > 0xFFFFFFFFULL || ch == 0u) {
        return 1;
    }
    if (row_stride_bytes < ch) {
        return 1;
    }
    if ((uint64_t)rows * (uint64_t)ch != (uint64_t)byte_size) {
        return 1;
    }
    need = rows * (uint64_t)row_stride_bytes;
    if (need > 0xFFFFFFFFULL) {
        return 1;
    }
    if (rows_out != NULL) {
        *rows_out = (uint32_t)rows;
    }
    if (ch_out != NULL) {
        *ch_out = ch;
    }
    return 0;
}

static int lp_pv_validate_constants_payload(
    const uint8_t       *constants_raw,
    uint32_t             constants_size,
    uint32_t             constants_off,
    const lp_plan_header_t *ph,
    const uint8_t       *steps_raw,
    uint32_t             step_count,
    uint32_t             steps_off,
    const uint8_t       *buffers_raw,
    uint32_t             buffer_count,
    uint32_t             templates_size,
    lp_load_diag_t      *diag)
{
    lp_constants_header_t ch;
    uint32_t roff[6];
    uint32_t rsize[6];
    uint32_t i;
    uint32_t j;
    uint32_t io_count;
    uint32_t seen_in = 0u;
    uint32_t seen_out = 0u;

    if (constants_size == 0u) {
        if (ph->num_io != 0u) {
            return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                constants_off, 0u, (uint64_t)ph->num_io);
        }
        if (ph->num_inputs != 0u || ph->num_outputs != 0u) {
            return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                constants_off, 0u,
                (uint64_t)ph->num_inputs + (uint64_t)ph->num_outputs);
        }
        /* Zero-CONSTANTS structural packages still carry steps/templates:
         * enforce the step-kind/template contract unconditionally. */
        for (i = 0u; i < step_count; ++i) {
            lp_step_t step;
            uint32_t  step_pos = steps_off + i * LP_STEP_BYTES;
            int       src;

            lp_ldi_unpack_step(steps_raw + (size_t)i * LP_STEP_BYTES, &step);
            src = lp_pv_validate_step_kind_template(
                &step, i, step_pos, templates_size, diag);
            if (src != LITENPU_OK) {
                return src;
            }
        }
        return LITENPU_OK;
    }
    if (constants_raw == NULL ||
        constants_size < LP_DEC_CONSTANTS_HEADER_BYTES) {
        return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PACKAGE,
            constants_off, (uint64_t)LP_DEC_CONSTANTS_HEADER_BYTES,
            constants_size);
    }
    lp_dec_unpack_constants_header(constants_raw, &ch);
    if (ch.magic != LP_DEC_CONSTANTS_MAGIC) {
        return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PACKAGE,
            constants_off + 0u, (uint64_t)LP_DEC_CONSTANTS_MAGIC, ch.magic);
    }
    if (ch.version != LP_DEC_CONSTANTS_VERSION) {
        return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PACKAGE,
            constants_off + 4u, (uint64_t)LP_DEC_CONSTANTS_VERSION, ch.version);
    }
    if (ch.total_size != constants_size ||
        ch.total_size < LP_DEC_CONSTANTS_HEADER_BYTES ||
        (ch.total_size & (LP_DEC_CONSTANTS_ALIGNMENT - 1u)) != 0u) {
        return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PACKAGE,
            constants_off + 60u, constants_size, ch.total_size);
    }
    roff[0]  = ch.weights_offset;    rsize[0] = ch.weights_size;
    roff[1]  = ch.epilogue_offset;   rsize[1] = ch.epilogue_size;
    roff[2]  = ch.params_offset;     rsize[2] = ch.params_size;
    roff[3]  = ch.aux_offset;        rsize[3] = ch.aux_size;
    roff[4]  = ch.op_records_offset; rsize[4] = ch.op_records_size;
    roff[5]  = ch.io_records_offset; rsize[5] = ch.io_records_size;
    for (i = 0u; i < 6u; ++i) {
        uint32_t foff = constants_off + 12u + i * 8u;
        if (roff[i] < LP_DEC_CONSTANTS_HEADER_BYTES ||
            (roff[i] & (LP_DEC_CONSTANTS_ALIGNMENT - 1u)) != 0u) {
            return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                foff, (uint64_t)LP_DEC_CONSTANTS_HEADER_BYTES, roff[i]);
        }
        if ((rsize[i] & (LP_DEC_CONSTANTS_ALIGNMENT - 1u)) != 0u) {
            return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                foff + 4u, 0u,
                rsize[i] & (LP_DEC_CONSTANTS_ALIGNMENT - 1u));
        }
        if ((uint64_t)roff[i] + (uint64_t)rsize[i] >
            (uint64_t)ch.total_size) {
            return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                foff + 4u, ch.total_size,
                (uint64_t)roff[i] + (uint64_t)rsize[i]);
        }
    }
    for (i = 0u; i < 6u; ++i) {
        uint64_t si;
        uint64_t ei;
        if (rsize[i] == 0u) {
            continue;
        }
        si = (uint64_t)roff[i];
        ei = si + (uint64_t)rsize[i];
        for (j = i + 1u; j < 6u; ++j) {
            uint64_t sj;
            uint64_t ej;
            if (rsize[j] == 0u) {
                continue;
            }
            sj = (uint64_t)roff[j];
            ej = sj + (uint64_t)rsize[j];
            if (si < ej && sj < ei) {
                return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                    constants_off + 12u + i * 8u, ei, sj);
            }
        }
    }
    if (((uint64_t)ch.record_count << 7) != (uint64_t)ch.op_records_size) {
        return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PACKAGE,
            constants_off + 48u, (uint64_t)ch.record_count << 7,
            ch.op_records_size);
    }
    if (ch.record_count != step_count) {
        return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PACKAGE,
            constants_off + 8u, step_count, ch.record_count);
    }
    if ((ch.io_records_size & 63u) != 0u) {
        return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PACKAGE,
            constants_off + 56u, 0u, ch.io_records_size & 63u);
    }
    io_count = ch.io_records_size >> 6;
    if (io_count != ph->num_io) {
        return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PACKAGE,
            constants_off + 56u, (uint64_t)ph->num_io << 6,
            ch.io_records_size);
    }

    /* OpRecord table + per-step payload contract + GEMM params/GemmParams. */
    for (i = 0u; i < step_count; ++i) {
        const uint8_t *rec_raw = constants_raw +
            (size_t)ch.op_records_offset + (size_t)i * LP_DEC_OP_RECORD_BYTES;
        uint32_t rec_abs = constants_off + ch.op_records_offset +
            i * LP_DEC_OP_RECORD_BYTES;
        lp_op_record_t rec;
        lp_step_t      step;
        uint32_t       step_pos = steps_off + i * LP_STEP_BYTES;
        uint32_t       k;

        for (k = 0u; k < (uint32_t)LP_DEC_OP_RECORD_TAIL_BYTES; ++k) {
            if (rec_raw[LP_DEC_OP_RECORD_USED_BYTES + k] != 0u) {
                return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                    rec_abs + LP_DEC_OP_RECORD_USED_BYTES + k, 0u,
                    rec_raw[LP_DEC_OP_RECORD_USED_BYTES + k]);
            }
        }
        lp_dec_unpack_op_record(rec_raw, &rec);
        if (rec.magic != LP_DEC_OP_RECORD_MAGIC) {
            return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                rec_abs + (uint32_t)offsetof(lp_op_record_t, magic),
                (uint64_t)LP_DEC_OP_RECORD_MAGIC, rec.magic);
        }
        if (rec.version != LP_DEC_OP_RECORD_VERSION) {
            return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                rec_abs + (uint32_t)offsetof(lp_op_record_t, version),
                (uint64_t)LP_DEC_OP_RECORD_VERSION, rec.version);
        }
        if (lp_pv_op_type_known(rec.op_type) == 0) {
            return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                rec_abs + (uint32_t)offsetof(lp_op_record_t, op_type),
                0x29u, rec.op_type);
        }
        if (lp_pv_op_dtype_valid(rec.in_dtype) == 0) {
            return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                rec_abs + (uint32_t)offsetof(lp_op_record_t, in_dtype),
                (uint64_t)LITENPU_DTYPE_INT8, rec.in_dtype);
        }
        if (lp_pv_op_dtype_valid(rec.w_dtype) == 0) {
            return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                rec_abs + (uint32_t)offsetof(lp_op_record_t, w_dtype),
                (uint64_t)LITENPU_DTYPE_INT8, rec.w_dtype);
        }
        if (lp_pv_op_dtype_valid((uint8_t)(rec.out_dtype & 0xFFu)) == 0) {
            return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                rec_abs + (uint32_t)offsetof(lp_op_record_t, out_dtype),
                (uint64_t)LITENPU_DTYPE_INT8, rec.out_dtype & 0xFFu);
        }
        if ((rec.out_dtype & 0x1800u) != 0u) {
            return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                rec_abs + (uint32_t)offsetof(lp_op_record_t, out_dtype),
                0u, rec.out_dtype & 0x1800u);
        }
        if (((uint32_t)(rec.out_dtype >> 8) & 0x07u) > 4u) {
            return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                rec_abs + (uint32_t)offsetof(lp_op_record_t, out_dtype),
                4u, (uint32_t)(rec.out_dtype >> 8) & 0x07u);
        }
        if (rec.reserved_u16 != 0u) {
            return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PLAN,
                rec_abs + (uint32_t)offsetof(lp_op_record_t, reserved_u16),
                0u, rec.reserved_u16);
        }
        if (rec.reserved_slot != 0u) {
            return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PLAN,
                rec_abs + (uint32_t)offsetof(lp_op_record_t, reserved_slot),
                0u, rec.reserved_slot);
        }
        if (rec.input_slot > LP_DEC_OP_RECORD_SLOT_MAX) {
            return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PLAN,
                rec_abs + (uint32_t)offsetof(lp_op_record_t, input_slot),
                LP_DEC_OP_RECORD_SLOT_MAX, rec.input_slot);
        }
        if (rec.input2_slot != LP_DEC_OP_RECORD_SLOT_NONE &&
            rec.input2_slot > LP_DEC_OP_RECORD_SLOT_MAX) {
            return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PLAN,
                rec_abs + (uint32_t)offsetof(lp_op_record_t, input2_slot),
                LP_DEC_OP_RECORD_SLOT_MAX, rec.input2_slot);
        }
        if (rec.output_slot > LP_DEC_OP_RECORD_SLOT_MAX) {
            return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PLAN,
                rec_abs + (uint32_t)offsetof(lp_op_record_t, output_slot),
                LP_DEC_OP_RECORD_SLOT_MAX, rec.output_slot);
        }
        if (rec.weight_slot > LP_DEC_OP_RECORD_SLOT_MAX) {
            return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PLAN,
                rec_abs + (uint32_t)offsetof(lp_op_record_t, weight_slot),
                LP_DEC_OP_RECORD_SLOT_MAX, rec.weight_slot);
        }
        if (rec.epilogue_slot > LP_DEC_OP_RECORD_SLOT_MAX) {
            return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PLAN,
                rec_abs + (uint32_t)offsetof(lp_op_record_t, epilogue_slot),
                LP_DEC_OP_RECORD_SLOT_MAX, rec.epilogue_slot);
        }
        if ((uint32_t)rec.input_slot >= buffer_count) {
            return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PLAN,
                rec_abs + (uint32_t)offsetof(lp_op_record_t, input_slot),
                buffer_count, rec.input_slot);
        }
        if (rec.input2_slot != LP_DEC_OP_RECORD_SLOT_NONE &&
            (uint32_t)rec.input2_slot >= buffer_count) {
            return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PLAN,
                rec_abs + (uint32_t)offsetof(lp_op_record_t, input2_slot),
                buffer_count, rec.input2_slot);
        }
        if ((uint32_t)rec.output_slot >= buffer_count) {
            return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PLAN,
                rec_abs + (uint32_t)offsetof(lp_op_record_t, output_slot),
                buffer_count, rec.output_slot);
        }
        if ((uint32_t)rec.weight_slot >= buffer_count) {
            return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PLAN,
                rec_abs + (uint32_t)offsetof(lp_op_record_t, weight_slot),
                buffer_count, rec.weight_slot);
        }
        if ((uint32_t)rec.epilogue_slot >= buffer_count) {
            return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PLAN,
                rec_abs + (uint32_t)offsetof(lp_op_record_t, epilogue_slot),
                buffer_count, rec.epilogue_slot);
        }
        if ((uint64_t)rec.in_arena_off >
            lp_ldi_buffer_size(buffers_raw, (uint32_t)rec.input_slot)) {
            return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PLAN,
                rec_abs + (uint32_t)offsetof(lp_op_record_t, in_arena_off),
                lp_ldi_buffer_size(buffers_raw, (uint32_t)rec.input_slot),
                rec.in_arena_off);
        }
        if (rec.input2_slot != LP_DEC_OP_RECORD_SLOT_NONE &&
            (uint64_t)rec.in2_arena_off >
                lp_ldi_buffer_size(buffers_raw, (uint32_t)rec.input2_slot)) {
            return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PLAN,
                rec_abs + (uint32_t)offsetof(lp_op_record_t, in2_arena_off),
                lp_ldi_buffer_size(buffers_raw, (uint32_t)rec.input2_slot),
                rec.in2_arena_off);
        }
        if ((uint64_t)rec.out_arena_off >
            lp_ldi_buffer_size(buffers_raw, (uint32_t)rec.output_slot)) {
            return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PLAN,
                rec_abs + (uint32_t)offsetof(lp_op_record_t, out_arena_off),
                lp_ldi_buffer_size(buffers_raw, (uint32_t)rec.output_slot),
                rec.out_arena_off);
        }
        if ((uint64_t)rec.weight_pkg_off >
            lp_ldi_buffer_size(buffers_raw, (uint32_t)rec.weight_slot)) {
            return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PLAN,
                rec_abs + (uint32_t)offsetof(lp_op_record_t, weight_pkg_off),
                lp_ldi_buffer_size(buffers_raw, (uint32_t)rec.weight_slot),
                rec.weight_pkg_off);
        }
        if ((uint64_t)rec.epilogue_pkg_off >
            lp_ldi_buffer_size(buffers_raw, (uint32_t)rec.epilogue_slot)) {
            return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PLAN,
                rec_abs + (uint32_t)offsetof(lp_op_record_t, epilogue_pkg_off),
                lp_ldi_buffer_size(buffers_raw, (uint32_t)rec.epilogue_slot),
                rec.epilogue_pkg_off);
        }

        lp_ldi_unpack_step(steps_raw + (size_t)i * LP_STEP_BYTES, &step);
        {
            int src = lp_pv_validate_step_kind_template(
                &step, i, step_pos, templates_size, diag);
            if (src != LITENPU_OK) {
                return src;
            }
        }
        if (step.kind == (uint8_t)LP_STEP_COMPUTE_HW &&
            (rec.layer_flags &
             (uint16_t)LITENPU_LAYER_FLAG_IM2COL_NEEDED) != 0u) {
            if ((rec.op_type != (uint8_t)LITENPU_OP_CONV2D &&
                 rec.op_type != (uint8_t)LITENPU_OP_GEMM) ||
                (rec.layer_flags &
                 (uint16_t)LITENPU_LAYER_FLAG_SPATIAL_IM2COL) != 0u) {
                return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PLAN,
                    rec_abs + (uint32_t)offsetof(lp_op_record_t, layer_flags),
                    (uint64_t)LITENPU_LAYER_FLAG_IM2COL_NEEDED,
                    rec.layer_flags);
            }
        }
        if (step.payload_kind == (uint8_t)LP_PAYLOAD_NONE) {
            uint64_t expected_off = (uint64_t)ch.op_records_offset +
                                    ((uint64_t)i << 7);
            if (step.payload_size != LP_DEC_OP_RECORD_BYTES ||
                (uint64_t)step.payload_offset != expected_off) {
                return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN,
                    LP_SECTION_ID_STEPS, i, LP_LOAD_INDEX_NONE,
                    step_pos + LP_STEP_OFFSET_PAYLOAD_OFFSET,
                    expected_off, step.payload_offset);
            }
        } else if (step.payload_kind == (uint8_t)LP_PAYLOAD_GEMM) {
            lp_compute_payload_t cp;
            lp_gemm_params_t     gp;
            uint32_t             cp_abs = constants_off + step.payload_offset;
            const uint8_t       *cp_raw = constants_raw + step.payload_offset;

            lp_ldi_unpack_compute_payload(cp_raw, &cp);
            if (cp.op_kind != (uint16_t)LP_DEC_PAYLOAD_OP_KIND_GEMM) {
                return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN,
                    LP_SECTION_ID_STEPS, i, LP_LOAD_INDEX_NONE,
                    cp_abs + LP_COMPUTE_PAYLOAD_OFFSET_OP_KIND,
                    LP_DEC_PAYLOAD_OP_KIND_GEMM, cp.op_kind);
            }
            if ((cp.flags & (uint16_t)(~LP_DEC_PAYLOAD_FLAG_ALL_MASK)) != 0u) {
                return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN,
                    LP_SECTION_ID_STEPS, i, LP_LOAD_INDEX_NONE,
                    cp_abs + LP_COMPUTE_PAYLOAD_OFFSET_FLAGS,
                    LP_DEC_PAYLOAD_FLAG_ALL_MASK, cp.flags);
            }
            if (((uint32_t)(cp.flags >> LP_DEC_PAYLOAD_ACT_TYPE_SHIFT) &
                 LP_DEC_PAYLOAD_ACT_TYPE_MASK) >
                (uint32_t)LITENPU_ACT_CLAMP) {
                return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN,
                    LP_SECTION_ID_STEPS, i, LP_LOAD_INDEX_NONE,
                    cp_abs + LP_COMPUTE_PAYLOAD_OFFSET_FLAGS,
                    (uint64_t)LITENPU_ACT_CLAMP,
                    (uint32_t)(cp.flags >> LP_DEC_PAYLOAD_ACT_TYPE_SHIFT) &
                        LP_DEC_PAYLOAD_ACT_TYPE_MASK);
            }
            if (cp.params_size != LP_DEC_GEMM_PARAMS_BYTES) {
                return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN,
                    LP_SECTION_ID_STEPS, i, LP_LOAD_INDEX_NONE,
                    cp_abs + LP_COMPUTE_PAYLOAD_OFFSET_PARAMS_SIZE,
                    (uint64_t)LP_DEC_GEMM_PARAMS_BYTES, cp.params_size);
            }
            if ((uint64_t)cp.params_offset +
                    (uint64_t)cp.params_size >
                (uint64_t)constants_size) {
                return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN,
                    LP_SECTION_ID_STEPS, i, LP_LOAD_INDEX_NONE,
                    cp_abs + LP_COMPUTE_PAYLOAD_OFFSET_PARAMS_OFFSET,
                    constants_size,
                    (uint64_t)cp.params_offset + cp.params_size);
            }
            lp_dec_unpack_gemm_params(
                constants_raw + cp.params_offset, &gp);
            {
                int grc = lp_pv_validate_gemm_record(
                    &gp, constants_size,
                    constants_off + cp.params_offset, diag);
                if (grc != LITENPU_OK) {
                    return grc;
                }
            }
        }
    }

    /* V6IoRecord validation + plan direction cardinality. */
    for (i = 0u; i < io_count; ++i) {
        const uint8_t *raw = constants_raw + (size_t)ch.io_records_offset +
                             (size_t)i * 64u;
        uint32_t rec_abs = constants_off + ch.io_records_offset +
                           i * 64u;
        uint8_t  direction = raw[0];
        uint8_t  dtype = raw[1];
        uint8_t  ndim = raw[3];
        uint32_t arena_offset = lp_ldi_rd32(raw + 4u);
        uint32_t byte_size = lp_ldi_rd32(raw + 8u);
        uint32_t row_stride_bytes = lp_ldi_rd32(raw + 12u);
        uint32_t scale_bits = lp_ldi_rd32(raw + 16u);
        uint32_t shape[4];
        uint32_t name_len = 0u;
        uint32_t d;
        uint8_t  layout = raw[60];
        uint8_t  prepack_kind = raw[61];
        int      seen_nul = 0;
        uint64_t count = 1ULL;
        uint64_t expected_bytes;
        uint64_t row_elems;
        uint64_t row_bytes;
        uint32_t elem_bytes = 1u;
        int      packed4 = 0;

        if (direction > (uint8_t)LITENPU_IO_DIR_STATE_INOUT) {
            return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                rec_abs + 0u, LITENPU_IO_DIR_STATE_INOUT, direction);
        }
        if (dtype < (uint8_t)LITENPU_DTYPE_INT8 ||
            dtype > (uint8_t)LITENPU_DTYPE_FP32) {
            return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                rec_abs + 1u, LITENPU_DTYPE_FP32, dtype);
        }
        if (ndim == 0u || ndim > 4u) {
            return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                rec_abs + 3u, 4u, ndim);
        }
        for (d = 0u; d < 24u; ++d) {
            uint8_t c = raw[36u + d];
            if (seen_nul != 0) {
                if (c != 0u) {
                    return lp_pv_constants_fail(diag,
                        LITENPU_ERR_BAD_PACKAGE,
                        rec_abs + 36u + d, 0u, c);
                }
            } else if (c == 0u) {
                seen_nul = 1;
                name_len = d;
            }
        }
        if (seen_nul == 0) {
            name_len = 24u;
        }
        if (lp_ldi_validate_utf8(raw + 36u, name_len) == 0) {
            return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                rec_abs + 36u, 0u, name_len);
        }
        if (layout > (uint8_t)LITENPU_IO_LAYOUT_LOGICAL) {
            return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                rec_abs + 60u, LITENPU_IO_LAYOUT_LOGICAL, layout);
        }
        if (scale_bits == 0u ||
            (scale_bits & 0x80000000u) != 0u ||
            (scale_bits & 0x7F800000u) == 0x7F800000u) {
            return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                rec_abs + 16u, 1u, scale_bits);
        }
        for (d = 0u; d < 4u; ++d) {
            shape[d] = lp_ldi_rd32(raw + 20u + d * 4u);
        }
        for (d = 0u; d < (uint32_t)ndim; ++d) {
            if (shape[d] == 0u) {
                return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                    rec_abs + 20u + d * 4u, 1u, shape[d]);
            }
            if (count > UINT64_MAX / (uint64_t)shape[d]) {
                return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                    rec_abs + 20u + d * 4u, UINT64_MAX, count);
            }
            count *= (uint64_t)shape[d];
        }
        if (dtype == (uint8_t)LITENPU_DTYPE_INT4 ||
            dtype == (uint8_t)LITENPU_DTYPE_UINT4) {
            packed4 = 1;
            expected_bytes = (count + 1ULL) >> 1;
        } else {
            if (dtype == (uint8_t)LITENPU_DTYPE_INT16 ||
                dtype == (uint8_t)LITENPU_DTYPE_FP16 ||
                dtype == (uint8_t)LITENPU_DTYPE_BF16) {
                elem_bytes = 2u;
            } else if (dtype == (uint8_t)LITENPU_DTYPE_INT32 ||
                       dtype == (uint8_t)LITENPU_DTYPE_FP32) {
                elem_bytes = 4u;
            }
            if (count > UINT64_MAX / (uint64_t)elem_bytes) {
                return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                    rec_abs + 8u, UINT64_MAX, count);
            }
            expected_bytes = count * (uint64_t)elem_bytes;
        }
        if (expected_bytes > 0xFFFFFFFFULL ||
            (uint64_t)byte_size != expected_bytes) {
            return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                rec_abs + 8u, expected_bytes, byte_size);
        }
        if ((layout == (uint8_t)LITENPU_IO_LAYOUT_NCHW ||
             layout == (uint8_t)LITENPU_IO_LAYOUT_NCL) && ndim >= 2u) {
            row_elems = (uint64_t)shape[1];
        } else {
            row_elems = (uint64_t)shape[ndim - 1u];
        }
        if (packed4 == 0) {
            row_bytes = row_elems * (uint64_t)elem_bytes;
            if (row_stride_bytes != 0u &&
                (uint64_t)row_stride_bytes < row_bytes) {
                return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                    rec_abs + 12u, row_bytes, row_stride_bytes);
            }
        }
        if (prepack_kind != (uint8_t)LITENPU_IO_PREPACK_NONE) {
            if (prepack_kind != (uint8_t)LITENPU_IO_PREPACK_CH_PAD_NHWC ||
                lp_pv_io_prepack_invalid(ndim, shape, dtype, layout,
                    row_stride_bytes, byte_size, NULL, NULL) != 0) {
                return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                    rec_abs + 61u,
                    (uint64_t)LITENPU_IO_PREPACK_CH_PAD_NHWC,
                    prepack_kind);
            }
        }
        if ((uint64_t)arena_offset + (uint64_t)byte_size >
            (uint64_t)ph->total_arena_bytes) {
            return lp_pv_constants_fail(diag, LITENPU_ERR_BOUNDS,
                rec_abs + 4u, ph->total_arena_bytes,
                (uint64_t)arena_offset + byte_size);
        }
        if (direction == (uint8_t)LITENPU_IO_DIR_INPUT ||
            direction == (uint8_t)LITENPU_IO_DIR_STATE_INOUT) {
            seen_in += 1u;
        }
        if (direction == (uint8_t)LITENPU_IO_DIR_OUTPUT ||
            direction == (uint8_t)LITENPU_IO_DIR_STATE_INOUT) {
            seen_out += 1u;
        }
    }
    if (seen_in != ph->num_inputs) {
        return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PACKAGE,
            constants_off + 52u, ph->num_inputs, seen_in);
    }
    if (seen_out != ph->num_outputs) {
        return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PACKAGE,
            constants_off + 52u, ph->num_outputs, seen_out);
    }
    return LITENPU_OK;
}

/* Full v6 Package Validation (single pass, optional structured diagnostic) --------------------- */

static int lp_pv_validate_v6_package_ctx_diag(
    const void                        *pkg_data,
    uint32_t                           pkg_bytes,
    const lp_plan_validation_context_t *ctx,
    lp_load_diag_t                    *diag)
{
    const uint8_t  *pkg = (const uint8_t *)pkg_data;
    const lp_hw_geometry_t *expected_hw_geometry;
    uint32_t        available_features;
    lp_ld_section_t sections[LP_MAX_SECTIONS];
    lp_hw_geometry_t geom;
    lp_plan_header_t ph;
    uint32_t        section_count;
    uint32_t        total_size;
    uint32_t        header_size;
    uint32_t        dir_offset;
    uint32_t        entry_size;
    uint32_t        required_features;
    uint64_t        dir_end;
    uint64_t        payload_crc;
    uint32_t        i;
    uint32_t        j;
    int             exec_plan_count = 0;
    uint32_t        seen_mask = 0u;
    const uint8_t  *exec_payload;
    uint32_t        exec_size;
    uint32_t        exec_off = 0u;
    const uint8_t  *tensors_raw;
    uint32_t        tensors_size;
    uint32_t        tensors_off = 0u;
    const uint8_t  *steps_raw;
    uint32_t        steps_size;
    uint32_t        steps_off = 0u;
    const uint8_t  *buffers_raw;
    uint32_t        buffers_size;
    uint32_t        buffers_off = 0u;
    const uint8_t  *templates_raw;
    uint32_t        templates_size;
    uint32_t        templates_off = 0u;
    const uint8_t  *relocs_raw;
    uint32_t        relocs_size;
    uint32_t        relocs_off = 0u;
    const uint8_t  *names_raw;
    uint32_t        names_size;
    uint32_t        names_off = 0u;
    const uint8_t  *constants_raw;
    uint32_t        constants_size;
    uint32_t        constants_off = 0u;
    uint32_t        waits_count;
    uint32_t        access_count;
    uint32_t        stage_count;
    uint32_t        step_count;
    uint32_t        buffer_count;
    uint32_t        tensor_count;
    uint32_t        reloc_count;
    uint32_t        name_count;
    uint64_t        waits_off;
    uint64_t        access_off;
    uint64_t        stage_off;
    uint64_t        expected_steps_size;
    uint32_t        source_op_count;
    int             has_pipelined = 0;
    uint32_t        piped_step = LP_LOAD_INDEX_NONE;
    uint32_t        piped_depth = 0u;
    int             rc;

    lp_ldi_diag_reset(diag);
    if (pkg == NULL || ctx == NULL) {
        return lp_ldi_fail(diag, LITENPU_ERR_NULL_PTR, 0u, LP_LOAD_INDEX_NONE,
                           LP_LOAD_INDEX_NONE, 0u, 0u, 0u);
    }
    if ((ctx->flags & ~(uint32_t)LP_PLAN_VALIDATION_FLAGS_KNOWN) != 0u) {
        return lp_ldi_fail(diag, LITENPU_ERR_INVALID_ARG, 0u, LP_LOAD_INDEX_NONE,
                           LP_LOAD_INDEX_NONE, 0u,
                           (uint64_t)LP_PLAN_VALIDATION_FLAGS_KNOWN,
                           (uint64_t)ctx->flags);
    }
    expected_hw_geometry = ((ctx->flags & LP_PLAN_VALIDATION_FLAG_IGNORE_GEOMETRY_MATCH) != 0u)
                               ? NULL
                               : &ctx->hw_geometry;
    available_features = ctx->available_features;
    if (pkg_bytes < 8u) {
        return lp_ldi_fail(diag, LITENPU_ERR_PKG_TRUNCATED, 0u, LP_LOAD_INDEX_NONE,
                           LP_LOAD_INDEX_NONE, 0u, 8u, pkg_bytes);
    }
    if (lp_ldi_rd32(pkg + LP_PKG_V6_HEADER_OFFSET_MAGIC) != LP_PKG_V6_MAGIC) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_MAGIC, 0u, LP_LOAD_INDEX_NONE,
                           LP_LOAD_INDEX_NONE, LP_PKG_V6_HEADER_OFFSET_MAGIC,
                           (uint64_t)LP_PKG_V6_MAGIC,
                           lp_ldi_rd32(pkg + LP_PKG_V6_HEADER_OFFSET_MAGIC));
    }
    if (lp_ldi_rd32(pkg + LP_PKG_V6_HEADER_OFFSET_ABI_VERSION) != LP_PKG_V6_ABI_VERSION) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_ABI, 0u, LP_LOAD_INDEX_NONE,
                           LP_LOAD_INDEX_NONE, LP_PKG_V6_HEADER_OFFSET_ABI_VERSION,
                           (uint64_t)LP_PKG_V6_ABI_VERSION,
                           lp_ldi_rd32(pkg + LP_PKG_V6_HEADER_OFFSET_ABI_VERSION));
    }
    if (pkg_bytes < (uint32_t)LP_PKG_V6_HEADER_BYTES) {
        return lp_ldi_fail(diag, LITENPU_ERR_PKG_TRUNCATED, 0u, LP_LOAD_INDEX_NONE,
                           LP_LOAD_INDEX_NONE, 0u,
                           (uint64_t)LP_PKG_V6_HEADER_BYTES, pkg_bytes);
    }
    header_size = lp_ldi_rd32(pkg + LP_PKG_V6_HEADER_OFFSET_HEADER_SIZE);
    total_size  = lp_ldi_rd32(pkg + LP_PKG_V6_HEADER_OFFSET_TOTAL_SIZE);
    section_count = lp_ldi_rd32(pkg + LP_PKG_V6_HEADER_OFFSET_SECTION_COUNT);
    required_features = lp_ldi_rd32(pkg + LP_PKG_V6_HEADER_OFFSET_REQUIRED_FEATURES);
    dir_offset  = lp_ldi_rd32(pkg + LP_PKG_V6_HEADER_OFFSET_DIRECTORY_OFFSET);
    entry_size  = lp_ldi_rd32(pkg + LP_PKG_V6_HEADER_OFFSET_DIRECTORY_ENTRY_SIZE);
    if (header_size != (uint32_t)LP_PKG_V6_HEADER_BYTES) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE, 0u, LP_LOAD_INDEX_NONE,
                           LP_LOAD_INDEX_NONE, LP_PKG_V6_HEADER_OFFSET_HEADER_SIZE,
                           (uint64_t)LP_PKG_V6_HEADER_BYTES, header_size);
    }
    if (dir_offset != (uint32_t)LP_PKG_V6_DIRECTORY_OFFSET) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE, 0u, LP_LOAD_INDEX_NONE,
                           LP_LOAD_INDEX_NONE, LP_PKG_V6_HEADER_OFFSET_DIRECTORY_OFFSET,
                           (uint64_t)LP_PKG_V6_DIRECTORY_OFFSET, dir_offset);
    }
    if (entry_size != (uint32_t)LP_SECTION_ENTRY_BYTES) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE, 0u, LP_LOAD_INDEX_NONE,
                           LP_LOAD_INDEX_NONE,
                           LP_PKG_V6_HEADER_OFFSET_DIRECTORY_ENTRY_SIZE,
                           (uint64_t)LP_SECTION_ENTRY_BYTES, entry_size);
    }
    {
        uint32_t hflags = lp_ldi_rd32(pkg + LP_PKG_V6_HEADER_OFFSET_FLAGS);
        if (hflags != 0u) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE, 0u,
                               LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                               LP_PKG_V6_HEADER_OFFSET_FLAGS, 0u, hflags);
        }
    }
    for (i = 0u; i < 12u; ++i) {
        uint32_t r = lp_ldi_rd32(pkg + LP_PKG_V6_HEADER_OFFSET_RESERVED + i * 4u);
        if (r != 0u) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE, 0u,
                               LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                               LP_PKG_V6_HEADER_OFFSET_RESERVED + i * 4u, 0u, r);
        }
    }
    (void)lp_ldi_unpack_geometry(pkg + LP_PKG_V6_HEADER_OFFSET_HW_GEOMETRY, &geom);
    if (geom.reserved != 0u) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE, 0u, LP_LOAD_INDEX_NONE,
                           LP_LOAD_INDEX_NONE,
                           LP_PKG_V6_HEADER_OFFSET_HW_GEOMETRY +
                               LP_HW_GEOMETRY_OFFSET_RESERVED,
                           0u, geom.reserved);
    }
    if (section_count > (uint32_t)LP_MAX_SECTIONS) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE, 0u, LP_LOAD_INDEX_NONE,
                           LP_LOAD_INDEX_NONE, LP_PKG_V6_HEADER_OFFSET_SECTION_COUNT,
                           (uint64_t)LP_MAX_SECTIONS, section_count);
    }
    if (total_size < (uint32_t)LP_PKG_V6_HEADER_BYTES) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE, 0u, LP_LOAD_INDEX_NONE,
                           LP_LOAD_INDEX_NONE, LP_PKG_V6_HEADER_OFFSET_TOTAL_SIZE,
                           (uint64_t)LP_PKG_V6_HEADER_BYTES, total_size);
    }
    if (pkg_bytes < total_size) {
        return lp_ldi_fail(diag, LITENPU_ERR_PKG_TRUNCATED, 0u, LP_LOAD_INDEX_NONE,
                           LP_LOAD_INDEX_NONE, LP_PKG_V6_HEADER_OFFSET_TOTAL_SIZE,
                           (uint64_t)total_size, pkg_bytes);
    }
    if (pkg_bytes != total_size) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE, 0u, LP_LOAD_INDEX_NONE,
                           LP_LOAD_INDEX_NONE, LP_PKG_V6_HEADER_OFFSET_TOTAL_SIZE,
                           (uint64_t)total_size, pkg_bytes);
    }
    dir_end = (uint64_t)dir_offset +
              (uint64_t)section_count * (uint64_t)entry_size;
    if (dir_end > (uint64_t)total_size) {
        return lp_ldi_fail(diag, LITENPU_ERR_BOUNDS, 0u, LP_LOAD_INDEX_NONE,
                           LP_LOAD_INDEX_NONE,
                           LP_PKG_V6_HEADER_OFFSET_DIRECTORY_OFFSET,
                           (uint64_t)total_size, dir_end);
    }
    for (i = 0u; i < section_count; ++i) {
        const uint8_t *ep = pkg + dir_offset + (size_t)i * entry_size;
        lp_ld_section_t *e = &sections[i];
        uint32_t align;
        uint64_t end;
        uint32_t entry_pos = dir_offset + i * entry_size;
        lp_ldi_unpack_section(ep, e);
        if (e->reserved != 0u) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE, e->section_id,
                               LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                               entry_pos + LP_SECTION_ENTRY_OFFSET_RESERVED,
                               0u, e->reserved);
        }
        if ((e->flags & (uint16_t)~LP_SECTION_FLAGS_MASK) != 0u) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE, e->section_id,
                               LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                               entry_pos + LP_SECTION_ENTRY_OFFSET_FLAGS,
                               (uint64_t)LP_SECTION_FLAGS_MASK, e->flags);
        }
        align = e->alignment;
        if (align == 0u || (align & (align - 1u)) != 0u ||
            align > (uint32_t)LP_PKG_ALIGNMENT) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE, e->section_id,
                               LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                               entry_pos + LP_SECTION_ENTRY_OFFSET_ALIGNMENT,
                               (uint64_t)LP_PKG_ALIGNMENT, align);
        }
        if ((uint64_t)e->offset < dir_end) {
            return lp_ldi_fail(diag, LITENPU_ERR_BOUNDS, e->section_id,
                               LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                               entry_pos + LP_SECTION_ENTRY_OFFSET_OFFSET,
                               dir_end, e->offset);
        }
        if ((e->offset % align) != 0u) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE, e->section_id,
                               LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                               entry_pos + LP_SECTION_ENTRY_OFFSET_OFFSET,
                               0u, e->offset % align);
        }
        end = (uint64_t)e->offset + (uint64_t)e->size;
        if (end > (uint64_t)total_size) {
            return lp_ldi_fail(diag, LITENPU_ERR_BOUNDS, e->section_id,
                               LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                               entry_pos + LP_SECTION_ENTRY_OFFSET_SIZE,
                               (uint64_t)total_size, end);
        }
        if (e->section_id < LP_SECTION_ID_EXEC_PLAN ||
            e->section_id > LP_SECTION_ID_CONSTANTS) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE, e->section_id,
                               LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                               entry_pos + LP_SECTION_ENTRY_OFFSET_SECTION_ID,
                               (uint64_t)LP_SECTION_ID_EXEC_PLAN, e->section_id);
        }
        if (e->section_id == LP_SECTION_ID_EXEC_PLAN) {
            exec_plan_count += 1;
        }
    }
    if (exec_plan_count != 1) {
        return lp_ldi_fail(diag, LITENPU_ERR_PLAN_COUNT, LP_SECTION_ID_EXEC_PLAN,
                           LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                           dir_offset, 1u, (uint64_t)exec_plan_count);
    }
    for (i = 0u; i < section_count; ++i) {
        uint32_t bit = (uint32_t)1u << (sections[i].section_id - 1u);
        if ((seen_mask & bit) != 0u) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                               sections[i].section_id, LP_LOAD_INDEX_NONE,
                               LP_LOAD_INDEX_NONE, 0u, 0u,
                               sections[i].section_id);
        }
        seen_mask |= bit;
    }
    {
        uint32_t required_mask = 0u;
        required_mask |= (uint32_t)1u << (LP_SECTION_ID_EXEC_PLAN - 1u);
        required_mask |= (uint32_t)1u << (LP_SECTION_ID_TENSORS - 1u);
        required_mask |= (uint32_t)1u << (LP_SECTION_ID_STEPS - 1u);
        required_mask |= (uint32_t)1u << (LP_SECTION_ID_BUFFERS - 1u);
        required_mask |= (uint32_t)1u << (LP_SECTION_ID_TEMPLATES - 1u);
        required_mask |= (uint32_t)1u << (LP_SECTION_ID_RELOCS - 1u);
        required_mask |= (uint32_t)1u << (LP_SECTION_ID_CONSTANTS - 1u);
        if ((seen_mask & required_mask) != required_mask) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE, 0u,
                               LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE, 0u,
                               (uint64_t)required_mask, (uint64_t)seen_mask);
        }
    }
    for (i = 0u; i < section_count; ++i) {
        if (sections[i].size == 0u) {
            continue;
        }
        for (j = i + 1u; j < section_count; ++j) {
            uint64_t si;
            uint64_t ei;
            uint64_t sj;
            uint64_t ej;
            if (sections[j].size == 0u) {
                continue;
            }
            si = (uint64_t)sections[i].offset;
            ei = si + (uint64_t)sections[i].size;
            sj = (uint64_t)sections[j].offset;
            ej = sj + (uint64_t)sections[j].size;
            if (si < ej && sj < ei) {
                return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                                   sections[j].section_id,
                                   LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                                   sections[j].offset, ei, sj);
            }
        }
    }
    {
        uint32_t sec_crc[LP_MAX_SECTIONS];
        uint64_t sec_hash[LP_MAX_SECTIONS];
        uint32_t order[LP_MAX_SECTIONS];
        uint32_t nonzero = 0u;
        uint32_t pcrc = 0xFFFFFFFFu;
        uint64_t prime = LP_HW_GEOMETRY_HASH_FNV1A64_PRIME;
        size_t   cursor = (size_t)header_size;
        size_t   payload_end = (size_t)total_size;
        uint32_t a;
        uint32_t b;

        for (i = 0u; i < section_count; ++i) {
            sec_crc[i] = 0u;
            sec_hash[i] = LP_HW_GEOMETRY_HASH_FNV1A64_OFFSET_BASIS;
            if (sections[i].size != 0u) {
                order[nonzero++] = i;
            }
        }
        for (a = 1u; a < nonzero; ++a) {
            uint32_t key = order[a];
            uint32_t key_off = sections[key].offset;
            b = a;
            while (b > 0u && sections[order[b - 1u]].offset > key_off) {
                order[b] = order[b - 1u];
                --b;
            }
            order[b] = key;
        }
        for (a = 0u; a < nonzero; ++a) {
            uint32_t si = order[a];
            size_t   s_off = (size_t)sections[si].offset;
            size_t   s_len = (size_t)sections[si].size;
            size_t   k;
            uint32_t scrc = 0xFFFFFFFFu;
            uint64_t sh = LP_HW_GEOMETRY_HASH_FNV1A64_OFFSET_BASIS;

            if (s_off < cursor || s_off > payload_end ||
                s_len > payload_end - s_off) {
                return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE, 0u,
                                   LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                                   sections[si].offset, payload_end, s_off);
            }
            for (k = cursor; k < s_off; ++k) {
                pcrc = lp_ldi_crc32_update(pcrc, pkg[k]);
            }
            for (k = 0u; k < s_len; ++k) {
                uint8_t byte = pkg[s_off + k];
                pcrc = lp_ldi_crc32_update(pcrc, byte);
                scrc = lp_ldi_crc32_update(scrc, byte);
                sh ^= (uint64_t)byte;
                sh *= prime;
            }
            sec_crc[si] = ~scrc;
            sec_hash[si] = sh;
            cursor = s_off + s_len;
        }
        for (; cursor < payload_end; ++cursor) {
            pcrc = lp_ldi_crc32_update(pcrc, pkg[cursor]);
        }
        payload_crc = (total_size > header_size) ? (uint64_t)(~pcrc) : 0ULL;
        if ((uint32_t)payload_crc !=
            lp_ldi_rd32(pkg + LP_PKG_V6_HEADER_OFFSET_PAYLOAD_CRC32)) {
            return lp_ldi_fail(diag, LITENPU_ERR_CRC_MISMATCH, 0u,
                               LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                               LP_PKG_V6_HEADER_OFFSET_PAYLOAD_CRC32,
                               lp_ldi_rd32(pkg + LP_PKG_V6_HEADER_OFFSET_PAYLOAD_CRC32),
                               payload_crc);
        }
        for (i = 0u; i < section_count; ++i) {
            if (sec_crc[i] != sections[i].crc32) {
                return lp_ldi_fail(diag, LITENPU_ERR_CRC_MISMATCH,
                                   sections[i].section_id,
                                   LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                                   dir_offset + i * entry_size +
                                       LP_SECTION_ENTRY_OFFSET_CRC32,
                                   sections[i].crc32, sec_crc[i]);
            }
            if (sec_hash[i] != sections[i].hash) {
                return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                                   sections[i].section_id,
                                   LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                                   dir_offset + i * entry_size +
                                       LP_SECTION_ENTRY_OFFSET_HASH,
                                   sections[i].hash, sec_hash[i]);
            }
        }
    }
    {
        uint64_t computed = lp_hw_geometry_compute_hash(&geom);
        if (geom.hash != computed) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE, 0u,
                               LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                               LP_PKG_V6_HEADER_OFFSET_HW_GEOMETRY +
                                   LP_HW_GEOMETRY_OFFSET_HASH,
                               geom.hash, computed);
        }
    }

    exec_payload = lp_ldi_locate_section(pkg, sections, section_count,
                                         LP_SECTION_ID_EXEC_PLAN, &exec_size,
                                         &exec_off);
    if (exec_payload == NULL || exec_size != (uint32_t)LP_PLAN_HEADER_BYTES) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_EXEC_PLAN,
                           LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE, 0u,
                           (uint64_t)LP_PLAN_HEADER_BYTES, exec_size);
    }
    (void)lp_ldi_unpack_plan_header(exec_payload, &ph);
    if (ph.schema_version != (uint32_t)LP_PLAN_SCHEMA_VERSION) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_EXEC_PLAN,
                           LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                           exec_off + LP_PLAN_HEADER_OFFSET_SCHEMA_VERSION,
                           (uint64_t)LP_PLAN_SCHEMA_VERSION, ph.schema_version);
    }
    if (ph.flags != 0u) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_EXEC_PLAN,
                           LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                           exec_off + LP_PLAN_HEADER_OFFSET_FLAGS,
                           0u, ph.flags);
    }
    if (ph.tensor_section_id != LP_SECTION_ID_TENSORS) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_EXEC_PLAN,
                           LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                           exec_off + LP_PLAN_HEADER_OFFSET_TENSOR_SECTION_ID,
                           LP_SECTION_ID_TENSORS, ph.tensor_section_id);
    }
    if (ph.step_section_id != LP_SECTION_ID_STEPS) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_EXEC_PLAN,
                           LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                           exec_off + LP_PLAN_HEADER_OFFSET_STEP_SECTION_ID,
                           LP_SECTION_ID_STEPS, ph.step_section_id);
    }
    if (ph.buffer_section_id != LP_SECTION_ID_BUFFERS) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_EXEC_PLAN,
                           LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                           exec_off + LP_PLAN_HEADER_OFFSET_BUFFER_SECTION_ID,
                           LP_SECTION_ID_BUFFERS, ph.buffer_section_id);
    }
    if (ph.template_section_id != LP_SECTION_ID_TEMPLATES) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_EXEC_PLAN,
                           LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                           exec_off + LP_PLAN_HEADER_OFFSET_TEMPLATE_SECTION_ID,
                           LP_SECTION_ID_TEMPLATES, ph.template_section_id);
    }
    if (ph.reloc_section_id != LP_SECTION_ID_RELOCS) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_EXEC_PLAN,
                           LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                           exec_off + LP_PLAN_HEADER_OFFSET_RELOC_SECTION_ID,
                           LP_SECTION_ID_RELOCS, ph.reloc_section_id);
    }
    if (ph.name_section_id != LP_SECTION_ID_NAMES) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_EXEC_PLAN,
                           LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                           exec_off + LP_PLAN_HEADER_OFFSET_NAME_SECTION_ID,
                           LP_SECTION_ID_NAMES, ph.name_section_id);
    }
    if (ph.constant_section_id != LP_SECTION_ID_CONSTANTS) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_EXEC_PLAN,
                           LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                           exec_off + LP_PLAN_HEADER_OFFSET_CONSTANT_SECTION_ID,
                           LP_SECTION_ID_CONSTANTS, ph.constant_section_id);
    }
    if (ph.exec_plan_section_id != LP_SECTION_ID_EXEC_PLAN) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_EXEC_PLAN,
                           LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                           exec_off + LP_PLAN_HEADER_OFFSET_EXEC_PLAN_SECTION_ID,
                           LP_SECTION_ID_EXEC_PLAN, ph.exec_plan_section_id);
    }
    if (ph.tensor_count > LP_MAX_TENSORS) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_EXEC_PLAN,
                           LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                           exec_off + LP_PLAN_HEADER_OFFSET_TENSOR_COUNT,
                           (uint64_t)LP_MAX_TENSORS, ph.tensor_count);
    }
    if (ph.step_count > LP_MAX_STEPS) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_EXEC_PLAN,
                           LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                           exec_off + LP_PLAN_HEADER_OFFSET_STEP_COUNT,
                           (uint64_t)LP_MAX_STEPS, ph.step_count);
    }
    if (ph.buffer_count > LP_MAX_BUFFERS) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_EXEC_PLAN,
                           LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                           exec_off + LP_PLAN_HEADER_OFFSET_BUFFER_COUNT,
                           (uint64_t)LP_MAX_BUFFERS, ph.buffer_count);
    }
    if (ph.template_count > LP_MAX_TEMPLATES) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_EXEC_PLAN,
                           LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                           exec_off + LP_PLAN_HEADER_OFFSET_TEMPLATE_COUNT,
                           (uint64_t)LP_MAX_TEMPLATES, ph.template_count);
    }
    if (ph.reloc_count > LP_MAX_RELOCS) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_EXEC_PLAN,
                           LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                           exec_off + LP_PLAN_HEADER_OFFSET_RELOC_COUNT,
                           (uint64_t)LP_MAX_RELOCS, ph.reloc_count);
    }
    if (ph.name_count > LP_MAX_NAME_COUNT) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_EXEC_PLAN,
                           LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                           exec_off + LP_PLAN_HEADER_OFFSET_NAME_COUNT,
                           (uint64_t)LP_MAX_NAME_COUNT, ph.name_count);
    }
    if (ph.waits_count > (uint32_t)LP_MAX_STEPS * LP_MAX_WAITS_PER_STEP) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_EXEC_PLAN,
                           LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                           exec_off + LP_PLAN_HEADER_OFFSET_WAITS_COUNT,
                           (uint64_t)LP_MAX_STEPS * LP_MAX_WAITS_PER_STEP,
                           ph.waits_count);
    }
    if (ph.access_count >
        (uint32_t)LP_MAX_STEPS *
            ((uint32_t)LP_MAX_ACCESS_PER_STEP +
             (uint32_t)LP_MAX_TILE_STAGES * (uint32_t)LP_MAX_STAGE_ACCESS)) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_EXEC_PLAN,
                           LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                           exec_off + LP_PLAN_HEADER_OFFSET_ACCESS_COUNT,
                           0xFFFFFFFFULL, ph.access_count);
    }
    if (ph.stage_count > (uint32_t)LP_MAX_STEPS * LP_MAX_TILE_STAGES) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_EXEC_PLAN,
                           LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                           exec_off + LP_PLAN_HEADER_OFFSET_STAGE_COUNT,
                           (uint64_t)LP_MAX_STEPS * LP_MAX_TILE_STAGES,
                           ph.stage_count);
    }
    tensors_raw = lp_ldi_locate_section(pkg, sections, section_count,
                                        LP_SECTION_ID_TENSORS, &tensors_size,
                                        &tensors_off);
    steps_raw = lp_ldi_locate_section(pkg, sections, section_count,
                                      LP_SECTION_ID_STEPS, &steps_size,
                                      &steps_off);
    buffers_raw = lp_ldi_locate_section(pkg, sections, section_count,
                                        LP_SECTION_ID_BUFFERS, &buffers_size,
                                        &buffers_off);
    templates_raw = lp_ldi_locate_section(pkg, sections, section_count,
                                          LP_SECTION_ID_TEMPLATES,
                                          &templates_size, &templates_off);
    relocs_raw = lp_ldi_locate_section(pkg, sections, section_count,
                                       LP_SECTION_ID_RELOCS, &relocs_size,
                                       &relocs_off);
    names_raw = lp_ldi_locate_section(pkg, sections, section_count,
                                      LP_SECTION_ID_NAMES, &names_size,
                                      &names_off);
    constants_raw = lp_ldi_locate_section(pkg, sections, section_count,
                                          LP_SECTION_ID_CONSTANTS,
                                          &constants_size, &constants_off);
    if (templates_size > LP_MAX_TEMPLATES_BYTES) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_TEMPLATES,
                           LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE, 0u,
                           (uint64_t)LP_MAX_TEMPLATES_BYTES, templates_size);
    }
    if (constants_size > LP_MAX_CONSTANTS_BYTES) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_CONSTANTS,
                           LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE, 0u,
                           (uint64_t)LP_MAX_CONSTANTS_BYTES, constants_size);
    }
    if (names_size > LP_MAX_NAMES_BYTES) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_NAMES,
                           LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE, 0u,
                           (uint64_t)LP_MAX_NAMES_BYTES, names_size);
    }
    tensor_count = ph.tensor_count;
    step_count = ph.step_count;
    buffer_count = ph.buffer_count;
    reloc_count = ph.reloc_count;
    name_count = ph.name_count;
    waits_count = ph.waits_count;
    access_count = ph.access_count;
    stage_count = ph.stage_count;
    if ((uint64_t)tensor_count * (uint64_t)LP_TENSOR_DESC_BYTES !=
        (uint64_t)tensors_size) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_TENSORS,
                           LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE, 0u,
                           (uint64_t)tensor_count * LP_TENSOR_DESC_BYTES,
                           tensors_size);
    }
    if ((uint64_t)buffer_count * (uint64_t)LP_BUFFER_SLOT_BYTES !=
        (uint64_t)buffers_size) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_BUFFERS,
                           LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE, 0u,
                           (uint64_t)buffer_count * LP_BUFFER_SLOT_BYTES,
                           buffers_size);
    }
    if ((uint64_t)reloc_count * (uint64_t)LP_RELOC_BYTES !=
        (uint64_t)relocs_size) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_RELOCS,
                           LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE, 0u,
                           (uint64_t)reloc_count * LP_RELOC_BYTES, relocs_size);
    }
    waits_off = (uint64_t)step_count * LP_STEP_BYTES;
    access_off = waits_off + (uint64_t)waits_count * 4ULL;
    stage_off = access_off + (uint64_t)access_count * LP_ACCESS_BYTES;
    expected_steps_size = stage_off + (uint64_t)stage_count * LP_TILE_STAGE_BYTES;
    if (expected_steps_size != (uint64_t)steps_size) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_STEPS,
                           LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE, 0u,
                           expected_steps_size, steps_size);
    }
    if (ph.constant_bytes != (uint64_t)constants_size) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_CONSTANTS,
                           LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE, 0u,
                           ph.constant_bytes, constants_size);
    }
    if (ph.num_io > LP_MAX_IO) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_EXEC_PLAN,
                           LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                           exec_off + LP_PLAN_HEADER_OFFSET_NUM_IO,
                           (uint64_t)LP_MAX_IO, ph.num_io);
    }
    if ((uint64_t)ph.num_inputs + (uint64_t)ph.num_outputs > LP_MAX_IO) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_EXEC_PLAN,
                           LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                           exec_off + LP_PLAN_HEADER_OFFSET_NUM_INPUTS,
                           (uint64_t)LP_MAX_IO,
                           (uint64_t)ph.num_inputs + (uint64_t)ph.num_outputs);
    }
    if (ph.source_op_count > (uint32_t)LP_MAX_SOURCE_OPS + 1u) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_EXEC_PLAN,
                           LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                           exec_off + LP_PLAN_HEADER_OFFSET_SOURCE_OP_COUNT,
                           (uint64_t)LP_MAX_SOURCE_OPS + 1u, ph.source_op_count);
    }
    if (ph.reserved != 0ULL) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_EXEC_PLAN,
                           LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                           exec_off + LP_PLAN_HEADER_OFFSET_RESERVED,
                           0u, ph.reserved);
    }
    source_op_count = ph.source_op_count;
    if (tensors_raw == NULL || steps_raw == NULL || buffers_raw == NULL ||
        templates_raw == NULL || relocs_raw == NULL || constants_raw == NULL) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE, 0u,
                           LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE, 0u, 0u, 0u);
    }

    /* Names section parse (optional/empty allowed). */
    {
        uint32_t off = 0u;
        for (i = 0u; i < name_count; ++i) {
            uint32_t length;
            if (names_raw == NULL || off > names_size ||
                names_size - off < 4u) {
                return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                                   LP_SECTION_ID_NAMES, LP_LOAD_INDEX_NONE,
                                   LP_LOAD_INDEX_NONE, names_off + off,
                                   (uint64_t)names_size, off);
            }
            length = lp_ldi_rd32(names_raw + off);
            off += 4u;
            if (length > (uint32_t)LP_MAX_NAME_BYTES) {
                return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                                   LP_SECTION_ID_NAMES, LP_LOAD_INDEX_NONE,
                                   LP_LOAD_INDEX_NONE, names_off + off - 4u,
                                   (uint64_t)LP_MAX_NAME_BYTES, length);
            }
            if (length > names_size - off) {
                return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                                   LP_SECTION_ID_NAMES, LP_LOAD_INDEX_NONE,
                                   LP_LOAD_INDEX_NONE, names_off + off,
                                   (uint64_t)(names_size - off), length);
            }
            if (lp_ldi_validate_utf8(names_raw + off, length) == 0) {
                return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                                   LP_SECTION_ID_NAMES, LP_LOAD_INDEX_NONE,
                                   LP_LOAD_INDEX_NONE, names_off + off,
                                   0u, length);
            }
            off += length;
        }
        if (names_raw == NULL) {
            if (name_count != 0u) {
                return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                                   LP_SECTION_ID_NAMES, LP_LOAD_INDEX_NONE,
                                   LP_LOAD_INDEX_NONE, 0u, 0u, name_count);
            }
        } else if (off != names_size) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                               LP_SECTION_ID_NAMES, LP_LOAD_INDEX_NONE,
                               LP_LOAD_INDEX_NONE, names_off + off,
                               names_size, off);
        }
    }

    /* Buffers validation. */
    for (i = 0u; i < buffer_count; ++i) {
        lp_buffer_slot_t b;
        uint32_t         pos = buffers_off + i * LP_BUFFER_SLOT_BYTES;
        lp_ldi_unpack_buffer(buffers_raw + (size_t)i * LP_BUFFER_SLOT_BYTES, &b);
        if (b.flags != 0u) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_BUFFERS,
                               LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                               pos + LP_BUFFER_SLOT_OFFSET_FLAGS, 0u, b.flags);
        }
        if ((uint32_t)b.slot != i) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_BUFFERS,
                               LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                               pos + LP_BUFFER_SLOT_OFFSET_SLOT, i, b.slot);
        }
        if (b.copies < 1u) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_BUFFERS,
                               LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                               pos + LP_BUFFER_SLOT_OFFSET_COPIES, 1u, b.copies);
        }
        if (b.owner_class > (uint8_t)LP_BUF_OWNER_SCRATCH) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_BUFFERS,
                               LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                               pos + LP_BUFFER_SLOT_OFFSET_OWNER_CLASS,
                               (uint64_t)LP_BUF_OWNER_SCRATCH, b.owner_class);
        }
        if (b.alignment != 0u && (b.alignment & (b.alignment - 1u)) != 0u) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_BUFFERS,
                               LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                               pos + LP_BUFFER_SLOT_OFFSET_ALIGNMENT, 0u,
                               b.alignment);
        }
        if (b.reserved0 != 0u || b.reserved1 != 0u) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_BUFFERS,
                               LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                               pos + LP_BUFFER_SLOT_OFFSET_RESERVED0, 0u,
                               (uint64_t)(b.reserved0 != 0u ?
                                              b.reserved0 : b.reserved1));
        }
    }

    /* Tensors validation. */
    for (i = 0u; i < tensor_count; ++i) {
        const uint8_t *tp = tensors_raw + (size_t)i * LP_TENSOR_DESC_BYTES;
        uint32_t pos = tensors_off + i * LP_TENSOR_DESC_BYTES;
        lp_tensor_desc_t t;
        uint32_t s;
        lp_ldi_unpack_tensor(tp, &t);
        if (t.ndim > LP_MAX_DIMS) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                               LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                               pos + LP_TENSOR_DESC_OFFSET_NDIM,
                               (uint64_t)LP_MAX_DIMS, t.ndim);
        }
        if (t.flags != 0u) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                               LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                               pos + LP_TENSOR_DESC_OFFSET_FLAGS, 0u, t.flags);
        }
        if (t.layout_kind > (uint8_t)LP_LAYOUT_ONCHIP) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                               LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                               pos + LP_TENSOR_DESC_OFFSET_LAYOUT_KIND,
                               (uint64_t)LP_LAYOUT_ONCHIP, t.layout_kind);
        }
        if (t.dtype < (uint8_t)LP_LD_DTYPE_INT8 ||
            t.dtype > (uint8_t)LP_LD_DTYPE_FP32) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                               LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                               pos + LP_TENSOR_DESC_OFFSET_DTYPE,
                               (uint64_t)LP_LD_DTYPE_FP32, t.dtype);
        }
        if (t.span_count > LP_MAX_SPANS) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                               LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                               pos + LP_TENSOR_DESC_OFFSET_SPAN_COUNT,
                               (uint64_t)LP_MAX_SPANS, t.span_count);
        }
        for (s = 0u; s < (uint32_t)t.span_count; ++s) {
            const uint8_t *sp = tp + LP_TENSOR_DESC_OFFSET_SPANS +
                                (size_t)s * LP_MEMORY_SPAN_BYTES;
            uint32_t slot = (uint32_t)lp_ldi_rd16(
                sp + LP_MEMORY_SPAN_OFFSET_BUFFER_SLOT);
            uint16_t sflags = lp_ldi_rd16(sp + LP_MEMORY_SPAN_OFFSET_FLAGS);
            uint32_t off = lp_ldi_rd32(sp + LP_MEMORY_SPAN_OFFSET_BYTE_OFFSET);
            uint32_t len = lp_ldi_rd32(sp + LP_MEMORY_SPAN_OFFSET_BYTE_LEN);
            uint32_t res = lp_ldi_rd32(sp + LP_MEMORY_SPAN_OFFSET_RESERVED);
            uint32_t span_pos = pos + LP_TENSOR_DESC_OFFSET_SPANS +
                                s * LP_MEMORY_SPAN_BYTES;
            if (sflags != 0u) {
                return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN,
                                   LP_SECTION_ID_TENSORS, LP_LOAD_INDEX_NONE,
                                   LP_LOAD_INDEX_NONE,
                                   span_pos + LP_MEMORY_SPAN_OFFSET_FLAGS,
                                   0u, sflags);
            }
            if (res != 0u) {
                return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN,
                                   LP_SECTION_ID_TENSORS, LP_LOAD_INDEX_NONE,
                                   LP_LOAD_INDEX_NONE,
                                   span_pos + LP_MEMORY_SPAN_OFFSET_RESERVED,
                                   0u, res);
            }
            if (slot >= buffer_count) {
                return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN,
                                   LP_SECTION_ID_TENSORS, LP_LOAD_INDEX_NONE,
                                   LP_LOAD_INDEX_NONE,
                                   span_pos + LP_MEMORY_SPAN_OFFSET_BUFFER_SLOT,
                                   (uint64_t)buffer_count, slot);
            }
            if ((uint64_t)off + (uint64_t)len >
                lp_ldi_buffer_size(buffers_raw, slot)) {
                return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN,
                                   LP_SECTION_ID_TENSORS, LP_LOAD_INDEX_NONE,
                                   LP_LOAD_INDEX_NONE,
                                   span_pos + LP_MEMORY_SPAN_OFFSET_BYTE_LEN,
                                   lp_ldi_buffer_size(buffers_raw, slot),
                                   (uint64_t)off + (uint64_t)len);
            }
            if ((uint64_t)t.offset_bytes >
                lp_ldi_buffer_size(buffers_raw, slot)) {
                return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN,
                                   LP_SECTION_ID_TENSORS, LP_LOAD_INDEX_NONE,
                                   LP_LOAD_INDEX_NONE,
                                   pos + LP_TENSOR_DESC_OFFSET_OFFSET_BYTES,
                                   lp_ldi_buffer_size(buffers_raw, slot),
                                   (uint64_t)t.offset_bytes);
            }
        }
        if (t.layout_kind == (uint8_t)LP_LAYOUT_ONCHIP && t.span_count == 0u) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                               LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                               pos + LP_TENSOR_DESC_OFFSET_SPAN_COUNT, 1u, 0u);
        }
        if (t.quant.reserved0 != 0u) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                               LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                               pos + LP_TENSOR_DESC_OFFSET_QUANT +
                                   LP_QUANT_DESC_OFFSET_RESERVED0,
                               0u, t.quant.reserved0);
        }
        if (t.quant.mode > (uint8_t)LP_QUANT_GROUP_SYM) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                               LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                               pos + LP_TENSOR_DESC_OFFSET_QUANT +
                                   LP_QUANT_DESC_OFFSET_MODE,
                               (uint64_t)LP_QUANT_GROUP_SYM, t.quant.mode);
        }
        if (t.quant.group_size != 0u &&
            !(t.quant.group_size == 16u || t.quant.group_size == 32u ||
              t.quant.group_size == 64u || t.quant.group_size == 128u)) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                               LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                               pos + LP_TENSOR_DESC_OFFSET_QUANT +
                                   LP_QUANT_DESC_OFFSET_GROUP_SIZE,
                               0u, t.quant.group_size);
        }
        if (t.quant.mode == (uint8_t)LP_QUANT_GROUP_SYM &&
            t.quant.group_size == 0u) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                               LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                               pos + LP_TENSOR_DESC_OFFSET_QUANT +
                                   LP_QUANT_DESC_OFFSET_GROUP_SIZE, 16u, 0u);
        }
        if (t.quant.scale_count > 0u) {
            uint64_t end = (uint64_t)t.quant.scale_ref +
                           4ULL * (uint64_t)t.quant.scale_count;
            if (end > (uint64_t)constants_size) {
                return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN,
                                   LP_SECTION_ID_TENSORS, LP_LOAD_INDEX_NONE,
                                   LP_LOAD_INDEX_NONE,
                                   pos + LP_TENSOR_DESC_OFFSET_QUANT +
                                       LP_QUANT_DESC_OFFSET_SCALE_REF,
                                   constants_size, end);
            }
        } else if (t.quant.scale_ref > constants_size) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN,
                               LP_SECTION_ID_TENSORS, LP_LOAD_INDEX_NONE,
                               LP_LOAD_INDEX_NONE,
                               pos + LP_TENSOR_DESC_OFFSET_QUANT +
                                   LP_QUANT_DESC_OFFSET_SCALE_REF,
                               constants_size, t.quant.scale_ref);
        }
        if (t.quant.group_scale_ref > constants_size ||
            t.quant.zp_ref > constants_size) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                               LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                               pos + LP_TENSOR_DESC_OFFSET_QUANT +
                                   LP_QUANT_DESC_OFFSET_ZP_REF,
                               constants_size,
                               t.quant.zp_ref > constants_size ?
                                   t.quant.zp_ref : t.quant.group_scale_ref);
        }
        rc = lp_ldi_check_tensor_quant(&t, pos, constants_size, diag);
        if (rc != LITENPU_OK) {
            return rc;
        }
        rc = lp_pv_validate_source_op((uint32_t)t.source_op_index, source_op_count);
        if (rc != LITENPU_OK) {
            return lp_ldi_fail(diag, rc, LP_SECTION_ID_TENSORS,
                               LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                               pos + LP_TENSOR_DESC_OFFSET_SOURCE_OP_INDEX,
                               source_op_count, t.source_op_index);
        }
        rc = lp_pv_validate_name_ref((uint32_t)t.name_ref, name_count);
        if (rc != LITENPU_OK) {
            return lp_ldi_fail(diag, rc, LP_SECTION_ID_TENSORS,
                               LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                               pos + LP_TENSOR_DESC_OFFSET_NAME_REF,
                               name_count, t.name_ref);
        }
    }

    /* Steps validation. */
    for (i = 0u; i < step_count; ++i) {
        lp_step_t step;
        uint32_t  pos = steps_off + i * LP_STEP_BYTES;
        uint32_t  a;
        lp_ldi_unpack_step(steps_raw + (size_t)i * LP_STEP_BYTES, &step);
        if (step.kind > (uint8_t)LP_STEP_SYNC_RANGE) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                               i, LP_LOAD_INDEX_NONE,
                               pos + LP_STEP_OFFSET_KIND,
                               (uint64_t)LP_STEP_SYNC_RANGE, step.kind);
        }
        if (step.engine_id > (uint8_t)LP_ENGINE_SYNC) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                               i, LP_LOAD_INDEX_NONE,
                               pos + LP_STEP_OFFSET_ENGINE_ID,
                               (uint64_t)LP_ENGINE_SYNC, step.engine_id);
        }
        if (step.payload_kind > (uint8_t)LP_PAYLOAD_GEMM) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                               i, LP_LOAD_INDEX_NONE,
                               pos + LP_STEP_OFFSET_PAYLOAD_KIND,
                               (uint64_t)LP_PAYLOAD_GEMM, step.payload_kind);
        }
        if (step.kind != (uint8_t)LP_STEP_COMPUTE_HW &&
            (step.template_size != 0u || step.template_offset != 0u)) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                               i, LP_LOAD_INDEX_NONE,
                               pos + LP_STEP_OFFSET_TEMPLATE_SIZE,
                               0u, step.template_size);
        }
        if (step.kind != (uint8_t)LP_STEP_COMPUTE_HW &&
            step.payload_kind == (uint8_t)LP_PAYLOAD_GEMM) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                               i, LP_LOAD_INDEX_NONE,
                               pos + LP_STEP_OFFSET_PAYLOAD_KIND,
                               (uint64_t)LP_PAYLOAD_NONE, step.payload_kind);
        }
        if ((step.flags & LP_STEP_FLAGS_RESERVED_MASK) != 0u) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                               i, LP_LOAD_INDEX_NONE,
                               pos + LP_STEP_OFFSET_FLAGS,
                               (uint64_t)LP_STEP_FLAGS_MASK, step.flags);
        }
        if (step.reserved != 0u) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                               i, LP_LOAD_INDEX_NONE,
                               pos + LP_STEP_OFFSET_RESERVED,
                               0u, step.reserved);
        }
        rc = lp_pv_validate_source_op((uint32_t)step.source_op_index,
                                      source_op_count);
        if (rc != LITENPU_OK) {
            return lp_ldi_fail(diag, rc, LP_SECTION_ID_STEPS, i,
                               LP_LOAD_INDEX_NONE,
                               pos + LP_STEP_OFFSET_SOURCE_OP_INDEX,
                               source_op_count, step.source_op_index);
        }
        rc = lp_pv_validate_name_ref((uint32_t)step.name_ref, name_count);
        if (rc != LITENPU_OK) {
            return lp_ldi_fail(diag, rc, LP_SECTION_ID_STEPS, i,
                               LP_LOAD_INDEX_NONE,
                               pos + LP_STEP_OFFSET_NAME_REF,
                               name_count, step.name_ref);
        }
        if (step.waits_count > (uint32_t)LP_MAX_WAITS_PER_STEP) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                               i, LP_LOAD_INDEX_NONE,
                               pos + LP_STEP_OFFSET_WAITS_COUNT,
                               (uint64_t)LP_MAX_WAITS_PER_STEP, step.waits_count);
        }
        if (step.access_count > (uint32_t)LP_MAX_ACCESS_PER_STEP) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                               i, LP_LOAD_INDEX_NONE,
                               pos + LP_STEP_OFFSET_ACCESS_COUNT,
                               (uint64_t)LP_MAX_ACCESS_PER_STEP, step.access_count);
        }
        if ((uint64_t)step.waits_offset + (uint64_t)step.waits_count >
                (uint64_t)waits_count ||
            (uint64_t)step.access_offset + (uint64_t)step.access_count >
                (uint64_t)access_count ||
            (uint64_t)step.tile_loop.stage_offset +
                    (uint64_t)step.tile_loop.stage_count >
                (uint64_t)stage_count) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                               i, LP_LOAD_INDEX_NONE,
                               pos + LP_STEP_OFFSET_WAITS_OFFSET, 0u, 0u);
        }
        for (a = 0u; a < step.access_count; ++a) {
            lp_access_t acc;
            uint32_t    field_off = steps_off + (uint32_t)access_off +
                                    (step.access_offset + a) * LP_ACCESS_BYTES;
            lp_ldi_unpack_access(steps_raw + access_off +
                                 (size_t)(step.access_offset + a) * LP_ACCESS_BYTES,
                                 &acc);
            if (acc.mode > (uint8_t)LP_ACCESS_RW) {
                return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN,
                                   LP_SECTION_ID_STEPS, i, LP_LOAD_INDEX_NONE,
                                   field_off + LP_ACCESS_OFFSET_MODE,
                                   (uint64_t)LP_ACCESS_RW, acc.mode);
            }
            if (acc.reserved != 0u) {
                return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN,
                                   LP_SECTION_ID_STEPS, i, LP_LOAD_INDEX_NONE,
                                   field_off + LP_ACCESS_OFFSET_RESERVED,
                                   0u, acc.reserved);
            }
            if (acc.flags != 0u) {
                return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN,
                                   LP_SECTION_ID_STEPS, i, LP_LOAD_INDEX_NONE,
                                   field_off + LP_ACCESS_OFFSET_FLAGS,
                                   0u, acc.flags);
            }
            if ((uint32_t)acc.buffer_slot >= buffer_count) {
                return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN,
                                   LP_SECTION_ID_STEPS, i, LP_LOAD_INDEX_NONE,
                                   field_off + LP_ACCESS_OFFSET_BUFFER_SLOT,
                                   (uint64_t)buffer_count, acc.buffer_slot);
            }
            if ((uint64_t)acc.byte_offset + (uint64_t)acc.byte_len >
                lp_ldi_buffer_size(buffers_raw, (uint32_t)acc.buffer_slot)) {
                return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN,
                                   LP_SECTION_ID_STEPS, i, LP_LOAD_INDEX_NONE,
                                   field_off + LP_ACCESS_OFFSET_BYTE_LEN,
                                   lp_ldi_buffer_size(buffers_raw,
                                                      (uint32_t)acc.buffer_slot),
                                   (uint64_t)acc.byte_offset +
                                       (uint64_t)acc.byte_len);
            }
        }
        if (step.payload_size > 0u) {
            if ((uint64_t)step.payload_offset + (uint64_t)step.payload_size >
                (uint64_t)constants_size) {
                return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN,
                                   LP_SECTION_ID_STEPS, i, LP_LOAD_INDEX_NONE,
                                   pos + LP_STEP_OFFSET_PAYLOAD_OFFSET,
                                   constants_size,
                                   (uint64_t)step.payload_offset +
                                       step.payload_size);
            }
        } else if (step.payload_offset > constants_size) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                               i, LP_LOAD_INDEX_NONE,
                               pos + LP_STEP_OFFSET_PAYLOAD_OFFSET,
                               constants_size, step.payload_offset);
        }
        if (step.payload_kind == (uint8_t)LP_PAYLOAD_GEMM) {
            const uint8_t *cp;
            lp_compute_payload_t pl;
            uint16_t refs[6];
            uint32_t r;
            if (step.payload_size != (uint32_t)LP_COMPUTE_PAYLOAD_BYTES) {
                return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN,
                                   LP_SECTION_ID_STEPS, i, LP_LOAD_INDEX_NONE,
                                   pos + LP_STEP_OFFSET_PAYLOAD_SIZE,
                                   (uint64_t)LP_COMPUTE_PAYLOAD_BYTES,
                                   step.payload_size);
            }
            cp = constants_raw + step.payload_offset;
            (void)lp_ldi_unpack_compute_payload(cp, &pl);
            refs[0] = pl.input_tensor;
            refs[1] = pl.input2_tensor;
            refs[2] = pl.weight_tensor;
            refs[3] = pl.output_tensor;
            refs[4] = pl.epilogue_tensor;
            refs[5] = pl.lut_tensor;
            for (r = 0u; r < 6u; ++r) {
                if (refs[r] != (uint16_t)LP_GEMM_TENSOR_REF_NONE &&
                    (uint32_t)refs[r] >= tensor_count) {
                    return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN,
                                       LP_SECTION_ID_STEPS, i,
                                       LP_LOAD_INDEX_NONE,
                                       constants_off + step.payload_offset +
                                           (4u + r * 2u),
                                       tensor_count, refs[r]);
                }
            }
            if (pl.params_size > 0u &&
                (uint64_t)pl.params_offset + (uint64_t)pl.params_size >
                    (uint64_t)constants_size) {
                return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN,
                                   LP_SECTION_ID_STEPS, i, LP_LOAD_INDEX_NONE,
                                   pos + LP_STEP_OFFSET_PAYLOAD_OFFSET,
                                   constants_size,
                                   (uint64_t)pl.params_offset + pl.params_size);
            }
            if (pl.reserved0 != 0u || pl.reserved1 != 0u) {
                return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN,
                                   LP_SECTION_ID_STEPS, i, LP_LOAD_INDEX_NONE,
                                   constants_off + step.payload_offset,
                                   0u,
                                   pl.reserved0 != 0u ?
                                       pl.reserved0 : pl.reserved1);
            }
        }
        if (step.template_size > LP_MAX_TEMPLATE_BYTES) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                               i, LP_LOAD_INDEX_NONE,
                               pos + LP_STEP_OFFSET_TEMPLATE_SIZE,
                               (uint64_t)LP_MAX_TEMPLATE_BYTES,
                               step.template_size);
        }
        if (step.template_size > 0u) {
            if ((uint64_t)step.template_offset + (uint64_t)step.template_size >
                (uint64_t)templates_size) {
                return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN,
                                   LP_SECTION_ID_STEPS, i, LP_LOAD_INDEX_NONE,
                                   pos + LP_STEP_OFFSET_TEMPLATE_OFFSET,
                                   templates_size,
                                   (uint64_t)step.template_offset +
                                       step.template_size);
            }
            if ((step.template_size % (uint32_t)LP_HWD_BYTES) != 0u ||
                (step.template_offset % (uint32_t)LP_HWD_BYTES) != 0u) {
                int size_misaligned =
                    (step.template_size % (uint32_t)LP_HWD_BYTES) != 0u;
                return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN,
                                   LP_SECTION_ID_STEPS, i, LP_LOAD_INDEX_NONE,
                                   pos + (size_misaligned ?
                                       LP_STEP_OFFSET_TEMPLATE_SIZE :
                                       LP_STEP_OFFSET_TEMPLATE_OFFSET),
                                   (uint64_t)LP_HWD_BYTES,
                                   size_misaligned ? step.template_size :
                                                     step.template_offset);
            }
            {
                uint64_t lo_i = (uint64_t)step.template_offset;
                uint64_t hi_i = lo_i + (uint64_t)step.template_size;
                for (j = 0u; j < i; ++j) {
                    lp_step_t other;
                    uint64_t  lo_j;
                    uint64_t  hi_j;
                    lp_ldi_unpack_step(steps_raw + (size_t)j * LP_STEP_BYTES,
                                       &other);
                    if (other.template_size == 0u) {
                        continue;
                    }
                    lo_j = (uint64_t)other.template_offset;
                    hi_j = lo_j + (uint64_t)other.template_size;
                    if (lo_i < hi_j && lo_j < hi_i) {
                        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN,
                                           LP_SECTION_ID_STEPS, i,
                                           LP_LOAD_INDEX_NONE,
                                           pos + LP_STEP_OFFSET_TEMPLATE_OFFSET,
                                           lo_j, lo_i);
                    }
                }
            }
        } else if (step.template_offset > templates_size) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                               i, LP_LOAD_INDEX_NONE,
                               pos + LP_STEP_OFFSET_TEMPLATE_OFFSET,
                               templates_size, step.template_offset);
        }
        if (step.tile_loop.reserved0 != 0u || step.tile_loop.reserved1 != 0u) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                               i, LP_LOAD_INDEX_NONE,
                               pos + LP_STEP_OFFSET_TILE_LOOP +
                                   LP_TILE_LOOP_OFFSET_RESERVED0,
                               0u,
                               step.tile_loop.reserved0 != 0u ?
                                   step.tile_loop.reserved0 :
                                   step.tile_loop.reserved1);
        }
        rc = lp_pv_validate_tile_loop_raw(
            &step, i, steps_raw + stage_off, stage_count,
            steps_raw + access_off, access_count,
            buffers_raw, buffer_count, 1, steps_off, diag);
        if (rc != LITENPU_OK) {
            return rc;
        }
        if (step.tile_loop.tile_count != 0u ||
            step.tile_loop.pipe_depth != 0u ||
            step.tile_loop.stage_count != 0u) {
            if (step.kind == (uint8_t)LP_STEP_COMPUTE_HW &&
                (uint64_t)step.template_size !=
                    (uint64_t)step.tile_loop.tile_count *
                        (uint64_t)LP_HWD_BYTES) {
                return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN,
                                   LP_SECTION_ID_STEPS, i, LP_LOAD_INDEX_NONE,
                                   pos + LP_STEP_OFFSET_TEMPLATE_SIZE,
                                   (uint64_t)step.tile_loop.tile_count *
                                       LP_HWD_BYTES,
                                   step.template_size);
            }
            if (step.tile_loop.pipe_depth > 0u) {
                has_pipelined = 1;
                if (piped_step == LP_LOAD_INDEX_NONE) {
                    piped_step = i;
                    piped_depth = (uint32_t)step.tile_loop.pipe_depth;
                }
            }
        }
    }
    if ((templates_size % (uint32_t)LP_HWD_BYTES) != 0u ||
        ph.template_count != templates_size / (uint32_t)LP_HWD_BYTES) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TEMPLATES,
                           LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                           templates_off, (uint64_t)ph.template_count,
                           templates_size / (uint32_t)LP_HWD_BYTES);
    }
    rc = lp_pv_validate_waits_raw(steps_raw, step_count,
                                  steps_raw + waits_off, waits_count,
                                  steps_off, diag);
    if (rc != LITENPU_OK) {
        return rc;
    }
    rc = lp_pv_validate_access_conflicts_raw(
        steps_raw, step_count,
        steps_raw + waits_off, waits_count,
        steps_raw + access_off, access_count,
        buffers_raw, buffer_count, steps_off, diag);
    if (rc != LITENPU_OK) {
        return rc;
    }
    rc = lp_pv_validate_relocs_raw(relocs_raw, reloc_count,
                                   steps_raw, step_count,
                                   buffer_count,
                                   templates_raw, templates_size,
                                   steps_off, relocs_off, diag);
    if (rc != LITENPU_OK) {
        return rc;
    }
    for (i = 0u; i < templates_size / (uint32_t)LP_HWD_BYTES; ++i) {
        const uint8_t *desc = templates_raw + (size_t)i * LP_HWD_BYTES;
        uint32_t w15 = lp_hwd_load_le32(desc +
                                        LP_HWD_FIELD_ADDR_SPACE_CFG_OFFSET);
        uint32_t opcode = lp_hwd_get_addr_space_cfg_opcode(w15);
        if (opcode > (uint32_t)LP_HWD_DESC_OPCODE_OP_NOP_FENCE) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                               LP_SECTION_ID_TEMPLATES, LP_LOAD_INDEX_NONE, i,
                               templates_off + (i * LP_HWD_BYTES) +
                                   LP_HWD_FIELD_ADDR_SPACE_CFG_OFFSET,
                               (uint64_t)LP_HWD_DESC_OPCODE_OP_NOP_FENCE,
                               opcode);
        }
        if (opcode == (uint32_t)LP_HWD_DESC_OPCODE_OP_SET_BASE) {
            uint32_t space_id = lp_hwd_get_addr_space_cfg_op_space_id(w15);
            if (space_id > (uint32_t)LP_HWD_MAX_SET_BASE_SPACE_ID) {
                return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                                   LP_SECTION_ID_TEMPLATES,
                                   LP_LOAD_INDEX_NONE, i,
                                   templates_off + (i * LP_HWD_BYTES) +
                                       LP_HWD_FIELD_ADDR_SPACE_CFG_OFFSET,
                                   (uint64_t)LP_HWD_MAX_SET_BASE_SPACE_ID,
                                   space_id);
            }
        }
    }
    if ((ctx->flags & LP_PLAN_VALIDATION_FLAG_CHECK_DESC_CONFIG) != 0u) {
        const uint32_t dedup_cap = 256u;
        uint32_t dedup_idx[256];
        uint32_t template_count = templates_size / (uint32_t)LP_HWD_BYTES;
        uint32_t d;

        for (d = 0u; d < dedup_cap; ++d) {
            dedup_idx[d] = 0xFFFFFFFFu;
        }
        for (i = 0u; i < template_count; ++i) {
            const uint8_t *desc = templates_raw + (size_t)i * LP_HWD_BYTES;
            uint32_t h = 2166136261u;
            uint32_t slot;
            uint32_t k;
            int duplicate = 0;
            int inserted = 0;
            int desc_rc;
            lp_hwd_eval_result_t eres;
            int eval_rc = LP_HWD_RULE_ERR_EINVAL;

            for (k = 0u; k < 16u; ++k) {
                h ^= lp_ldi_rd32(desc + (size_t)k * 4u);
                h *= 16777619u;
            }
            slot = h & (dedup_cap - 1u);
            for (k = 0u; k < dedup_cap; ++k) {
                uint32_t cand = dedup_idx[slot];
                if (cand == 0xFFFFFFFFu) {
                    dedup_idx[slot] = i;
                    inserted = 1;
                    break;
                }
                {
                    const uint8_t *cd = templates_raw +
                                        (size_t)cand * LP_HWD_BYTES;
                    uint32_t b;
                    int equal = 1;
                    for (b = 0u; b < 64u; ++b) {
                        if (cd[b] != desc[b]) {
                            equal = 0;
                            break;
                        }
                    }
                    if (equal != 0) {
                        duplicate = 1;
                        break;
                    }
                }
                slot = (slot + 1u) & (dedup_cap - 1u);
            }
            if (duplicate != 0) {
                continue;
            }
            desc_rc = lp_ld_eval_desc_full_ctx(desc, ctx, &eres, &eval_rc);
            if (desc_rc != LITENPU_OK) {
                uint32_t owner = lp_pv_owner_step_for_template(
                    steps_raw, step_count, i * (uint32_t)LP_HWD_BYTES);
                uint64_t exp_val = 0ULL;
                uint64_t act_val = (uint64_t)eval_rc;
                if (desc_rc == LITENPU_ERR_HW_CAPS_MISMATCH) {
                    exp_val = (uint64_t)eres.required_features;
                    act_val = (uint64_t)ctx->available_features;
                }
                return lp_ldi_fail(diag, desc_rc, LP_SECTION_ID_TEMPLATES,
                                   owner, i,
                                   templates_off + (i * (uint32_t)LP_HWD_BYTES),
                                   exp_val, act_val);
            }
            (void)inserted;
        }
    }
    if (has_pipelined != 0) {
        return lp_ldi_fail(diag, LITENPU_ERR_UNSUPPORTED_OP, LP_SECTION_ID_STEPS,
                           piped_step, LP_LOAD_INDEX_NONE,
                           steps_off + piped_step * LP_STEP_BYTES +
                               LP_STEP_OFFSET_TILE_LOOP +
                               LP_TILE_LOOP_OFFSET_PIPE_DEPTH,
                           0u, piped_depth);
    }
    if (expected_hw_geometry != NULL) {
        uint32_t field_off = 0u;
        uint64_t exp_val = 0ULL;
        uint64_t act_val = 0ULL;
        int mismatch = 0;
        if (expected_hw_geometry->tile_m != geom.tile_m) {
            field_off = LP_HW_GEOMETRY_OFFSET_TILE_M;
            exp_val = expected_hw_geometry->tile_m;
            act_val = geom.tile_m;
            mismatch = 1;
        } else if (expected_hw_geometry->tile_n != geom.tile_n) {
            field_off = LP_HW_GEOMETRY_OFFSET_TILE_N;
            exp_val = expected_hw_geometry->tile_n;
            act_val = geom.tile_n;
            mismatch = 1;
        } else if (expected_hw_geometry->tile_k != geom.tile_k) {
            field_off = LP_HW_GEOMETRY_OFFSET_TILE_K;
            exp_val = expected_hw_geometry->tile_k;
            act_val = geom.tile_k;
            mismatch = 1;
        } else if (expected_hw_geometry->simd_k != geom.simd_k) {
            field_off = LP_HW_GEOMETRY_OFFSET_SIMD_K;
            exp_val = expected_hw_geometry->simd_k;
            act_val = geom.simd_k;
            mismatch = 1;
        } else if (expected_hw_geometry->lanes_n != geom.lanes_n) {
            field_off = LP_HW_GEOMETRY_OFFSET_LANES_N;
            exp_val = expected_hw_geometry->lanes_n;
            act_val = geom.lanes_n;
            mismatch = 1;
        } else if (expected_hw_geometry->dma_bus_width != geom.dma_bus_width) {
            field_off = LP_HW_GEOMETRY_OFFSET_DMA_BUS_WIDTH;
            exp_val = expected_hw_geometry->dma_bus_width;
            act_val = geom.dma_bus_width;
            mismatch = 1;
        } else if (expected_hw_geometry->onchip_arena_bytes !=
                   geom.onchip_arena_bytes) {
            field_off = LP_HW_GEOMETRY_OFFSET_ONCHIP_ARENA_BYTES;
            exp_val = expected_hw_geometry->onchip_arena_bytes;
            act_val = geom.onchip_arena_bytes;
            mismatch = 1;
        }
        if (mismatch != 0) {
            return lp_ldi_fail(diag, LITENPU_ERR_HW_CAPS_MISMATCH, 0u,
                               LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                               LP_PKG_V6_HEADER_OFFSET_HW_GEOMETRY + field_off,
                               exp_val, act_val);
        }
    }
    if ((required_features & ~available_features) != 0u) {
        return lp_ldi_fail(diag, LITENPU_ERR_HW_CAPS_MISMATCH, 0u,
                           LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                           LP_PKG_V6_HEADER_OFFSET_REQUIRED_FEATURES,
                           required_features, available_features);
    }
    rc = lp_pv_validate_load_hardening(
        buffers_raw, buffer_count, buffers_off, templates_size, reloc_count,
        tensors_raw, tensor_count, tensors_off, diag);
    if (rc != LITENPU_OK) {
        return rc;
    }
    rc = lp_pv_validate_constants_payload(
        constants_raw, constants_size, constants_off, &ph,
        steps_raw, step_count, steps_off, buffers_raw, buffer_count,
        templates_size, diag);
    if (rc != LITENPU_OK) {
        return rc;
    }
    return LITENPU_OK;
}

int lp_ld_eval_desc_full_ctx(
    const uint8_t                      *desc,
    const lp_plan_validation_context_t *ctx,
    lp_hwd_eval_result_t               *res_out,
    int                                *eval_rc_out)
{
    uint32_t                words[LP_HWD_FIELD_COUNT];
    lp_hwd_eval_inputs_t    in;
    lp_hwd_eval_result_t    local_res;
    lp_hwd_eval_result_t   *res = (res_out != NULL) ? res_out : &local_res;
    int                     rc;

    lp_hwd_desc_unpack(desc, words);
    in.tile_m       = ctx->hw_geometry.tile_m;
    in.tile_n       = ctx->hw_geometry.tile_n;
    in.tile_k       = ctx->hw_geometry.tile_k;
    in.simd_k       = ctx->hw_geometry.simd_k;
    in.lanes_n      = ctx->hw_geometry.lanes_n;
    in.dma_bytes    = ctx->hw_geometry.dma_bus_width / 8u;
    in.feature_mask = ctx->available_features;
    in.dtype_mask   = ctx->dtype_mask;
    in.onchip_bytes = ctx->onchip_bytes;
    rc = lp_hwd_eval_desc_ex(words, &in, res, LP_HWD_EVAL_FLAG_CHECK_CONFIG);
    if (eval_rc_out != NULL) {
        *eval_rc_out = rc;
    }
    return lp_ld_map_hwd_eval_failure(rc, res->required_features,
                                      ctx->available_features);
}

int lp_plan_validate_v6_package_ctx(
    const void                        *pkg_data,
    uint32_t                           pkg_bytes,
    const lp_plan_validation_context_t *ctx)
{
    return lp_pv_validate_v6_package_ctx_diag(pkg_data, pkg_bytes, ctx, NULL);
}

int lp_plan_validate_v6_package_ctx_diag(
    const void                        *pkg_data,
    uint32_t                           pkg_bytes,
    const lp_plan_validation_context_t *ctx,
    lp_load_diag_t                    *diag)
{
    return lp_pv_validate_v6_package_ctx_diag(pkg_data, pkg_bytes, ctx, diag);
}
