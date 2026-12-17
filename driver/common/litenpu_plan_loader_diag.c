/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Phase 4 zero-allocation v6 package loader diagnostic pass (mirrors frozen
 * Phase 3A validator rejection order for structured load diagnostics).
 *
 * Freestanding C99: no allocation, no libc/POSIX I/O, no mutable global state,
 * no dynamic hooks or function pointers. All wire bytes are decoded through
 * unaligned little-endian helpers (never via struct casts).
 */

#include "litenpu_types.h"

#include "litenpu_hw_desc_contract_gen.h"
#include "litenpu_plan.h"
#include "litenpu_reloc.h"
#include "litenpu_plan_loader.h"
#include "litenpu_plan_loader_internal.h"

/* Diagnostic Pass Mirroring Frozen Phase 3A Validator Order ------------------------------------ */

static int lp_ld_step_effective_deps_raw(
    const lp_step_t *step,
    uint32_t         step_index,
    const uint8_t   *waits_raw,
    uint32_t         waits_count,
    uint32_t        *deps,
    uint32_t        *ndeps)
{
    uint32_t i;

    if (step->waits_count > 0u) {
        if ((uint64_t)step->waits_offset + (uint64_t)step->waits_count >
            (uint64_t)waits_count) {
            return LITENPU_ERR_BAD_PLAN;
        }
    } else if (step->waits_offset > waits_count) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if ((step->flags & LP_STEP_FLAG_EXPLICIT_DEPS) != 0u ||
        step->waits_count > 0u) {
        *ndeps = step->waits_count;
        for (i = 0u; i < step->waits_count; ++i) {
            deps[i] = lp_ld_rd32(waits_raw +
                                 (size_t)(step->waits_offset + i) * 4u);
        }
    } else if (step_index > 0u) {
        deps[0] = step_index - 1u;
        *ndeps = 1u;
    } else {
        *ndeps = 0u;
    }
    return LITENPU_OK;
}

static void lp_ld_bits_clear(uint32_t *bits, uint32_t words)
{
    uint32_t i;

    for (i = 0u; i < words; ++i) {
        bits[i] = 0u;
    }
}

static void lp_ld_bits_set(uint32_t *bits, uint32_t idx)
{
    bits[idx >> 5] |= (uint32_t)(1u << (idx & 31u));
}

static int lp_ld_bits_test(const uint32_t *bits, uint32_t idx)
{
    return ((bits[idx >> 5] >> (idx & 31u)) & 1u) != 0u;
}

static int lp_ld_access_conflict(
    const lp_access_t *a,
    const lp_access_t *b)
{
    int      a_write;
    int      b_write;
    uint64_t a_start;
    uint64_t a_end;
    uint64_t b_start;
    uint64_t b_end;
    uint64_t start;
    uint64_t end;

    if (a->buffer_slot != b->buffer_slot) {
        return 0;
    }
    a_write = (a->mode == (uint8_t)LP_ACCESS_WRITE ||
               a->mode == (uint8_t)LP_ACCESS_RW);
    b_write = (b->mode == (uint8_t)LP_ACCESS_WRITE ||
               b->mode == (uint8_t)LP_ACCESS_RW);
    if (a_write == 0 && b_write == 0) {
        return 0;
    }
    a_start = (uint64_t)a->byte_offset;
    a_end   = a_start + (uint64_t)a->byte_len;
    b_start = (uint64_t)b->byte_offset;
    b_end   = b_start + (uint64_t)b->byte_len;
    start = (a_start > b_start) ? a_start : b_start;
    end   = (a_end < b_end) ? a_end : b_end;
    return (start < end) ? 1 : 0;
}

static int lp_ld_validate_tile_loop_raw(
    const lp_step_t *step,
    uint32_t         step_index,
    const uint8_t   *stage_raw,
    uint32_t         total_stages,
    const uint8_t   *access_raw,
    uint32_t         total_access,
    const uint8_t   *buffers_raw,
    uint32_t         buffer_count,
    uint32_t         steps_off,
    lp_load_diag_t  *d)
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
        return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                          step_index, LP_LOAD_INDEX_NONE, step_field,
                          (uint64_t)LP_STEP_COMPUTE_HW, step->kind);
    }
    if (step->tile_loop.reserved0 != 0u || step->tile_loop.reserved1 != 0u) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                          step_index, LP_LOAD_INDEX_NONE,
                          step_field + LP_TILE_LOOP_OFFSET_RESERVED0, 0u,
                          (uint64_t)step->tile_loop.reserved0);
    }
    if (tile_count < 1u) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                          step_index, LP_LOAD_INDEX_NONE,
                          step_field + LP_TILE_LOOP_OFFSET_TILE_COUNT, 1u,
                          tile_count);
    }
    if (pipe_depth > (uint32_t)LP_MAX_PIPE_DEPTH) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                          step_index, LP_LOAD_INDEX_NONE,
                          step_field + LP_TILE_LOOP_OFFSET_PIPE_DEPTH,
                          (uint64_t)LP_MAX_PIPE_DEPTH, pipe_depth);
    }
    if (nstages == 0u) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                          step_index, LP_LOAD_INDEX_NONE,
                          step_field + LP_TILE_LOOP_OFFSET_STAGE_COUNT, 1u, 0u);
    }
    if (nstages > (uint32_t)LP_MAX_TILE_STAGES) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                          step_index, LP_LOAD_INDEX_NONE,
                          step_field + LP_TILE_LOOP_OFFSET_STAGE_COUNT,
                          (uint64_t)LP_MAX_TILE_STAGES, nstages);
    }
    if ((uint64_t)stage_offset + (uint64_t)nstages > (uint64_t)total_stages) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                          step_index, LP_LOAD_INDEX_NONE,
                          step_field + LP_TILE_LOOP_OFFSET_STAGE_OFFSET,
                          (uint64_t)total_stages, (uint64_t)stage_offset + nstages);
    }
    for (i = 0u; i < (uint32_t)((LP_MAX_BUFFERS + 31u) / 32u); ++i) {
        written[i] = 0u;
    }
    for (i = 0u; i < nstages; ++i) {
        lp_tile_stage_t st;
        uint32_t        lag;
        uint32_t        a;
        lp_load_unpack_stage(stage_raw + (size_t)(stage_offset + i) * LP_TILE_STAGE_BYTES,
                             &st);
        lag = (uint32_t)st.lag;
        if (st.engine_id > (uint8_t)LP_ENGINE_SYNC) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                              step_index, LP_LOAD_INDEX_NONE, step_field,
                              (uint64_t)LP_ENGINE_SYNC, st.engine_id);
        }
        if (st.reserved0 != 0u || st.reserved1 != 0u) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                              step_index, LP_LOAD_INDEX_NONE, step_field,
                              0u, (uint64_t)(st.reserved0 != 0u ? st.reserved0 : st.reserved1));
        }
        if (have_prev != 0 && lag < prev_lag) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                              step_index, LP_LOAD_INDEX_NONE, step_field,
                              prev_lag, lag);
        }
        if (pipe_depth == 0u && lag != 0u) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                              step_index, LP_LOAD_INDEX_NONE, step_field, 0u, lag);
        }
        if (lag > pipe_depth) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                              step_index, LP_LOAD_INDEX_NONE, step_field,
                              pipe_depth, lag);
        }
        if (st.engine_id == (uint8_t)LP_ENGINE_ID_TILE && lag == 0u) {
            has_tile_lag0 = 1;
        }
        prev_lag = lag;
        have_prev = 1;
        if (st.access_count > (uint32_t)LP_MAX_STAGE_ACCESS) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                              step_index, LP_LOAD_INDEX_NONE, step_field,
                              (uint64_t)LP_MAX_STAGE_ACCESS, st.access_count);
        }
        if ((uint64_t)st.access_offset + (uint64_t)st.access_count >
            (uint64_t)total_access) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                              step_index, LP_LOAD_INDEX_NONE, step_field,
                              (uint64_t)total_access,
                              (uint64_t)st.access_offset + st.access_count);
        }
        for (a = 0u; a < st.access_count; ++a) {
            lp_access_t acc;
            lp_load_unpack_access(access_raw +
                (size_t)(st.access_offset + a) * LP_ACCESS_BYTES, &acc);
            if (acc.mode > (uint8_t)LP_ACCESS_RW) {
                return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                                  step_index, LP_LOAD_INDEX_NONE, step_field,
                                  (uint64_t)LP_ACCESS_RW, acc.mode);
            }
            if (acc.reserved != 0u) {
                return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                                  step_index, LP_LOAD_INDEX_NONE, step_field,
                                  0u, acc.reserved);
            }
            if ((acc.flags & (uint8_t)LP_ACCESS_FLAGS_RESERVED_MASK) != 0u) {
                return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                                  step_index, LP_LOAD_INDEX_NONE, step_field,
                                  (uint64_t)LP_ACCESS_FLAGS_RESERVED_MASK, acc.flags);
            }
            if (buffers_raw != NULL) {
                uint64_t end;
                uint32_t copies;
                uint32_t copy_index;
                if ((uint32_t)acc.buffer_slot >= buffer_count) {
                    return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                                      step_index, LP_LOAD_INDEX_NONE, step_field,
                                      (uint64_t)buffer_count, acc.buffer_slot);
                }
                copies = (uint32_t)buffers_raw[
                    (size_t)acc.buffer_slot * LP_BUFFER_SLOT_BYTES +
                    LP_BUFFER_SLOT_OFFSET_COPIES];
                copy_index = lp_ld_access_copy_index(&acc);
                if (copies < 1u || copy_index >= copies) {
                    return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                                      step_index, LP_LOAD_INDEX_NONE, step_field,
                                      (uint64_t)copies, copy_index);
                }
                end = (uint64_t)acc.byte_offset + (uint64_t)acc.byte_len;
                if (end > lp_ld_buffer_size(buffers_raw, (uint32_t)acc.buffer_slot)) {
                    return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                                      step_index, LP_LOAD_INDEX_NONE, step_field,
                                      lp_ld_buffer_size(buffers_raw, (uint32_t)acc.buffer_slot),
                                      end);
                }
            }
            if (acc.mode == (uint8_t)LP_ACCESS_WRITE ||
                acc.mode == (uint8_t)LP_ACCESS_RW) {
                if ((uint32_t)acc.buffer_slot < (uint32_t)LP_MAX_BUFFERS) {
                    lp_ld_bits_set(written, (uint32_t)acc.buffer_slot);
                }
            }
        }
    }
    if (has_tile_lag0 == 0) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                          step_index, LP_LOAD_INDEX_NONE, step_field,
                          (uint64_t)LP_ENGINE_ID_TILE, (uint64_t)LP_ENGINE_SYNC);
    }
    if (pipe_depth > 0u && buffers_raw != NULL) {
        uint32_t slot;
        for (slot = 0u; slot < buffer_count && slot < (uint32_t)LP_MAX_BUFFERS; ++slot) {
            if (lp_ld_bits_test(written, slot) != 0) {
                uint32_t copies = (uint32_t)buffers_raw[
                    (size_t)slot * LP_BUFFER_SLOT_BYTES +
                    LP_BUFFER_SLOT_OFFSET_COPIES];
                if (copies < pipe_depth) {
                    return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                                      step_index, LP_LOAD_INDEX_NONE, step_field,
                                      (uint64_t)pipe_depth, copies);
                }
            }
        }
    }
    for (i = 0u; i < nstages; ++i) {
        lp_tile_stage_t si;
        uint32_t        lag_i;
        uint32_t        j;
        lp_load_unpack_stage(stage_raw + (size_t)(stage_offset + i) * LP_TILE_STAGE_BYTES,
                             &si);
        lag_i = (uint32_t)si.lag;
        for (j = i + 1u; j < nstages; ++j) {
            lp_tile_stage_t sj;
            uint32_t        lag_j;
            uint32_t        ai;
            uint32_t        aj;
            uint32_t        diff;
            lp_load_unpack_stage(stage_raw +
                                 (size_t)(stage_offset + j) * LP_TILE_STAGE_BYTES,
                                 &sj);
            lag_j = (uint32_t)sj.lag;
            diff = (lag_i > lag_j) ? (lag_i - lag_j) : (lag_j - lag_i);
            if (diff >= tile_count) {
                continue;
            }
            if (si.engine_id == sj.engine_id) {
                return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                                  step_index, LP_LOAD_INDEX_NONE, step_field,
                                  (uint64_t)si.engine_id, (uint64_t)sj.engine_id);
            }
            for (ai = 0u; ai < si.access_count; ++ai) {
                lp_access_t a;
                uint32_t    copy_a;
                lp_load_unpack_access(access_raw +
                    (size_t)(si.access_offset + ai) * LP_ACCESS_BYTES, &a);
                copy_a = lp_ld_access_copy_index(&a);
                for (aj = 0u; aj < sj.access_count; ++aj) {
                    lp_access_t b;
                    uint32_t    copy_b;
                    lp_load_unpack_access(access_raw +
                        (size_t)(sj.access_offset + aj) * LP_ACCESS_BYTES, &b);
                    copy_b = lp_ld_access_copy_index(&b);
                    if (copy_a != copy_b) {
                        continue;
                    }
                    if (lp_ld_access_conflict(&a, &b) != 0) {
                        return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN,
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

static int lp_ld_diag_step_access(
    const lp_access_t *acc,
    const uint8_t     *buffers_raw,
    uint32_t           buffer_count,
    uint32_t           step_index,
    uint32_t           field_off,
    lp_load_diag_t    *d)
{
    if (acc->mode > (uint8_t)LP_ACCESS_RW) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                          step_index, LP_LOAD_INDEX_NONE,
                          field_off + LP_ACCESS_OFFSET_MODE,
                          (uint64_t)LP_ACCESS_RW, acc->mode);
    }
    if (acc->reserved != 0u) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                          step_index, LP_LOAD_INDEX_NONE,
                          field_off + LP_ACCESS_OFFSET_RESERVED,
                          0u, acc->reserved);
    }
    if (acc->flags != 0u) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                          step_index, LP_LOAD_INDEX_NONE,
                          field_off + LP_ACCESS_OFFSET_FLAGS, 0u, acc->flags);
    }
    if ((uint32_t)acc->buffer_slot >= buffer_count) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                          step_index, LP_LOAD_INDEX_NONE,
                          field_off + LP_ACCESS_OFFSET_BUFFER_SLOT,
                          (uint64_t)buffer_count, acc->buffer_slot);
    }
    if ((uint64_t)acc->byte_offset + (uint64_t)acc->byte_len >
        lp_ld_buffer_size(buffers_raw, (uint32_t)acc->buffer_slot)) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                          step_index, LP_LOAD_INDEX_NONE,
                          field_off + LP_ACCESS_OFFSET_BYTE_LEN,
                          lp_ld_buffer_size(buffers_raw, (uint32_t)acc->buffer_slot),
                          (uint64_t)acc->byte_offset + (uint64_t)acc->byte_len);
    }
    return LITENPU_OK;
}

typedef struct {
    uint32_t step_index;
    int      found;
} lp_ld_owner_step_t;

static lp_ld_owner_step_t lp_ld_owner_step_for_template(
    const uint8_t *steps_raw,
    uint32_t       step_count,
    uint32_t       template_off)
{
    lp_ld_owner_step_t owner;
    uint32_t           i;

    owner.step_index = LP_LOAD_INDEX_NONE;
    owner.found = 0;
    if (steps_raw == NULL) {
        return owner;
    }
    for (i = 0u; i < step_count; ++i) {
        lp_step_t step;
        uint64_t  lo;
        uint64_t  hi;
        lp_load_unpack_step(steps_raw + (size_t)i * LP_STEP_BYTES, &step);
        if (step.template_size == 0u) {
            continue;
        }
        lo = (uint64_t)step.template_offset;
        hi = lo + (uint64_t)step.template_size;
        if (lo <= (uint64_t)template_off &&
            (uint64_t)template_off + (uint64_t)LP_HWD_BYTES <= hi) {
            owner.step_index = i;
            owner.found = 1;
            break;
        }
    }
    return owner;
}

static int lp_ld_diag_pass_ctx_impl(
    const uint8_t                      *pkg,
    uint32_t                            pkg_bytes,
    const lp_plan_validation_context_t *ctx,
    lp_load_diag_t                     *d)
{
    const lp_hw_geometry_t *expected_geometry;
    uint32_t                available_features;
    lp_hw_geometry_t geom;
    lp_plan_header_t ph;
    lp_ld_section_t  sections[LP_MAX_SECTIONS];
    uint32_t         section_count;
    uint32_t         total_size;
    uint32_t         header_size;
    uint32_t         dir_offset;
    uint32_t         entry_size;
    uint32_t         required_features;
    uint64_t         dir_end;
    uint32_t         i;
    int              exec_plan_count = 0;
    uint32_t         seen_mask = 0u;
    const uint8_t   *exec_payload;
    uint32_t         exec_size;
    const uint8_t   *exec_off_ptr = NULL;
    const uint8_t   *tensors_raw;
    uint32_t         tensors_size;
    const uint8_t   *steps_raw;
    uint32_t         steps_size;
    const uint8_t   *buffers_raw;
    uint32_t         buffers_size;
    const uint8_t   *templates_raw;
    uint32_t         templates_size;
    const uint8_t   *relocs_raw;
    uint32_t         relocs_size;
    const uint8_t   *names_raw;
    uint32_t         names_size;
    const uint8_t   *constants_raw;
    uint32_t         constants_size;
    uint32_t         waits_count;
    uint32_t         access_count;
    uint32_t         stage_count;
    uint32_t         step_count;
    uint32_t         buffer_count;
    uint32_t         tensor_count;
    uint32_t         reloc_count;
    uint32_t         name_count;
    uint64_t         waits_off;
    uint64_t         access_off;
    uint64_t         stage_off;
    uint64_t         expected_steps_size;
    uint32_t         source_op_count;
    int              has_pipelined = 0;
    uint32_t         piped_step = LP_LOAD_INDEX_NONE;
    uint32_t         piped_depth = 0u;
    uint32_t         templates_off = 0u;
    uint32_t         relocs_off = 0u;
    uint32_t         buffers_off = 0u;
    uint32_t         tensors_off = 0u;
    uint32_t         steps_off = 0u;
    uint32_t         names_off = 0u;
    uint32_t         constants_off = 0u;
    int              rc;

    if (pkg == NULL || ctx == NULL) {
        return lp_ld_fail(d, LITENPU_ERR_NULL_PTR, 0u, LP_LOAD_INDEX_NONE,
                          LP_LOAD_INDEX_NONE, 0u, 0u, 0u);
    }
    if ((ctx->flags & ~(uint32_t)LP_PLAN_VALIDATION_FLAGS_KNOWN) != 0u) {
        return lp_ld_fail(d, LITENPU_ERR_INVALID_ARG, 0u, LP_LOAD_INDEX_NONE,
                          LP_LOAD_INDEX_NONE, 0u,
                          (uint64_t)LP_PLAN_VALIDATION_FLAGS_KNOWN,
                          (uint64_t)ctx->flags);
    }
    expected_geometry = ((ctx->flags & LP_PLAN_VALIDATION_FLAG_IGNORE_GEOMETRY_MATCH) != 0u)
                            ? NULL
                            : &ctx->hw_geometry;
    available_features = ctx->available_features;
    if (pkg_bytes < 8u) {
        return lp_ld_fail(d, LITENPU_ERR_PKG_TRUNCATED, 0u, LP_LOAD_INDEX_NONE,
                          LP_LOAD_INDEX_NONE, 0u, 8u, pkg_bytes);
    }
    if (lp_ld_rd32(pkg + LP_PKG_V6_HEADER_OFFSET_MAGIC) != LP_PKG_V6_MAGIC) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_MAGIC, 0u, LP_LOAD_INDEX_NONE,
                          LP_LOAD_INDEX_NONE, LP_PKG_V6_HEADER_OFFSET_MAGIC,
                          (uint64_t)LP_PKG_V6_MAGIC,
                          lp_ld_rd32(pkg + LP_PKG_V6_HEADER_OFFSET_MAGIC));
    }
    if (lp_ld_rd32(pkg + LP_PKG_V6_HEADER_OFFSET_ABI_VERSION) != LP_PKG_V6_ABI_VERSION) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_ABI, 0u, LP_LOAD_INDEX_NONE,
                          LP_LOAD_INDEX_NONE, LP_PKG_V6_HEADER_OFFSET_ABI_VERSION,
                          (uint64_t)LP_PKG_V6_ABI_VERSION,
                          lp_ld_rd32(pkg + LP_PKG_V6_HEADER_OFFSET_ABI_VERSION));
    }
    if (pkg_bytes < (uint32_t)LP_PKG_V6_HEADER_BYTES) {
        return lp_ld_fail(d, LITENPU_ERR_PKG_TRUNCATED, 0u, LP_LOAD_INDEX_NONE,
                          LP_LOAD_INDEX_NONE, 0u,
                          (uint64_t)LP_PKG_V6_HEADER_BYTES, pkg_bytes);
    }
    header_size = lp_ld_rd32(pkg + LP_PKG_V6_HEADER_OFFSET_HEADER_SIZE);
    total_size = lp_ld_rd32(pkg + LP_PKG_V6_HEADER_OFFSET_TOTAL_SIZE);
    section_count = lp_ld_rd32(pkg + LP_PKG_V6_HEADER_OFFSET_SECTION_COUNT);
    required_features = lp_ld_rd32(pkg + LP_PKG_V6_HEADER_OFFSET_REQUIRED_FEATURES);
    dir_offset = lp_ld_rd32(pkg + LP_PKG_V6_HEADER_OFFSET_DIRECTORY_OFFSET);
    entry_size = lp_ld_rd32(pkg + LP_PKG_V6_HEADER_OFFSET_DIRECTORY_ENTRY_SIZE);
    if (header_size != (uint32_t)LP_PKG_V6_HEADER_BYTES) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, 0u, LP_LOAD_INDEX_NONE,
                          LP_LOAD_INDEX_NONE, LP_PKG_V6_HEADER_OFFSET_HEADER_SIZE,
                          (uint64_t)LP_PKG_V6_HEADER_BYTES, header_size);
    }
    if (dir_offset != (uint32_t)LP_PKG_V6_DIRECTORY_OFFSET) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, 0u, LP_LOAD_INDEX_NONE,
                          LP_LOAD_INDEX_NONE, LP_PKG_V6_HEADER_OFFSET_DIRECTORY_OFFSET,
                          (uint64_t)LP_PKG_V6_DIRECTORY_OFFSET, dir_offset);
    }
    if (entry_size != (uint32_t)LP_SECTION_ENTRY_BYTES) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, 0u, LP_LOAD_INDEX_NONE,
                          LP_LOAD_INDEX_NONE,
                          LP_PKG_V6_HEADER_OFFSET_DIRECTORY_ENTRY_SIZE,
                          (uint64_t)LP_SECTION_ENTRY_BYTES, entry_size);
    }
    {
        uint32_t hflags = lp_ld_rd32(pkg + LP_PKG_V6_HEADER_OFFSET_FLAGS);
        if (hflags != 0u) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, 0u, LP_LOAD_INDEX_NONE,
                              LP_LOAD_INDEX_NONE, LP_PKG_V6_HEADER_OFFSET_FLAGS,
                              0u, hflags);
        }
    }
    for (i = 0u; i < 12u; ++i) {
        uint32_t r = lp_ld_rd32(pkg + LP_PKG_V6_HEADER_OFFSET_RESERVED + i * 4u);
        if (r != 0u) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, 0u, LP_LOAD_INDEX_NONE,
                              LP_LOAD_INDEX_NONE,
                              LP_PKG_V6_HEADER_OFFSET_RESERVED + i * 4u,
                              0u, r);
        }
    }
    lp_load_unpack_geometry(pkg + LP_PKG_V6_HEADER_OFFSET_HW_GEOMETRY, &geom);
    if (geom.reserved != 0u) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, 0u, LP_LOAD_INDEX_NONE,
                          LP_LOAD_INDEX_NONE,
                          LP_PKG_V6_HEADER_OFFSET_HW_GEOMETRY +
                              LP_HW_GEOMETRY_OFFSET_RESERVED,
                          0u, geom.reserved);
    }
    if (section_count > (uint32_t)LP_MAX_SECTIONS) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, 0u, LP_LOAD_INDEX_NONE,
                          LP_LOAD_INDEX_NONE, LP_PKG_V6_HEADER_OFFSET_SECTION_COUNT,
                          (uint64_t)LP_MAX_SECTIONS, section_count);
    }
    if (total_size < (uint32_t)LP_PKG_V6_HEADER_BYTES) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, 0u, LP_LOAD_INDEX_NONE,
                          LP_LOAD_INDEX_NONE, LP_PKG_V6_HEADER_OFFSET_TOTAL_SIZE,
                          (uint64_t)LP_PKG_V6_HEADER_BYTES, total_size);
    }
    if (pkg_bytes < total_size) {
        return lp_ld_fail(d, LITENPU_ERR_PKG_TRUNCATED, 0u, LP_LOAD_INDEX_NONE,
                          LP_LOAD_INDEX_NONE, LP_PKG_V6_HEADER_OFFSET_TOTAL_SIZE,
                          (uint64_t)total_size, pkg_bytes);
    }
    if (pkg_bytes != total_size) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, 0u, LP_LOAD_INDEX_NONE,
                          LP_LOAD_INDEX_NONE, LP_PKG_V6_HEADER_OFFSET_TOTAL_SIZE,
                          (uint64_t)total_size, pkg_bytes);
    }
    dir_end = (uint64_t)dir_offset +
              (uint64_t)section_count * (uint64_t)entry_size;
    if (dir_end > (uint64_t)total_size) {
        return lp_ld_fail(d, LITENPU_ERR_BOUNDS, 0u, LP_LOAD_INDEX_NONE,
                          LP_LOAD_INDEX_NONE, LP_PKG_V6_HEADER_OFFSET_DIRECTORY_OFFSET,
                          (uint64_t)total_size, dir_end);
    }
    for (i = 0u; i < section_count; ++i) {
        const uint8_t  *ep = pkg + dir_offset + (size_t)i * entry_size;
        lp_ld_section_t *e = &sections[i];
        uint32_t        align;
        uint64_t        end;
        uint32_t        entry_pos = dir_offset + i * entry_size;
        lp_ld_unpack_section(ep, e);
        if (e->reserved != 0u) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, e->section_id,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              entry_pos + LP_SECTION_ENTRY_OFFSET_RESERVED,
                              0u, e->reserved);
        }
        if ((e->flags & (uint16_t)~LP_SECTION_FLAGS_MASK) != 0u) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, e->section_id,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              entry_pos + LP_SECTION_ENTRY_OFFSET_FLAGS,
                              (uint64_t)LP_SECTION_FLAGS_MASK, e->flags);
        }
        align = e->alignment;
        if (align == 0u || (align & (align - 1u)) != 0u ||
            align > (uint32_t)LP_PKG_ALIGNMENT) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, e->section_id,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              entry_pos + LP_SECTION_ENTRY_OFFSET_ALIGNMENT,
                              (uint64_t)LP_PKG_ALIGNMENT, align);
        }
        if ((uint64_t)e->offset < dir_end) {
            return lp_ld_fail(d, LITENPU_ERR_BOUNDS, e->section_id,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              entry_pos + LP_SECTION_ENTRY_OFFSET_OFFSET,
                              dir_end, e->offset);
        }
        if ((e->offset % align) != 0u) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, e->section_id,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              entry_pos + LP_SECTION_ENTRY_OFFSET_OFFSET,
                              0u, e->offset % align);
        }
        end = (uint64_t)e->offset + (uint64_t)e->size;
        if (end > (uint64_t)total_size) {
            return lp_ld_fail(d, LITENPU_ERR_BOUNDS, e->section_id,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              entry_pos + LP_SECTION_ENTRY_OFFSET_SIZE,
                              (uint64_t)total_size, end);
        }
        if (e->section_id < LP_SECTION_ID_EXEC_PLAN ||
            e->section_id > LP_SECTION_ID_CONSTANTS) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, e->section_id,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              entry_pos + LP_SECTION_ENTRY_OFFSET_SECTION_ID,
                              (uint64_t)LP_SECTION_ID_EXEC_PLAN, e->section_id);
        }
        if (e->section_id == LP_SECTION_ID_EXEC_PLAN) {
            exec_plan_count += 1;
        }
    }
    if (exec_plan_count != 1) {
        return lp_ld_fail(d, LITENPU_ERR_PLAN_COUNT, LP_SECTION_ID_EXEC_PLAN,
                          LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                          dir_offset, 1u, (uint64_t)exec_plan_count);
    }
    for (i = 0u; i < section_count; ++i) {
        uint32_t bit = (uint32_t)1u << (sections[i].section_id - 1u);
        if ((seen_mask & bit) != 0u) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, sections[i].section_id,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE, 0u, 0u,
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
            return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, 0u, LP_LOAD_INDEX_NONE,
                              LP_LOAD_INDEX_NONE, 0u,
                              (uint64_t)required_mask, (uint64_t)seen_mask);
        }
    }
    for (i = 0u; i < section_count; ++i) {
        uint32_t j;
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
                return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, sections[j].section_id,
                                  LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                                  sections[j].offset, ei, sj);
            }
        }
    }
    {
        uint32_t stored = lp_ld_rd32(pkg + LP_PKG_V6_HEADER_OFFSET_PAYLOAD_CRC32);
        uint32_t computed = lp_ld_crc32(pkg + header_size,
                                        (size_t)(total_size - header_size));
        if (computed != stored) {
            return lp_ld_fail(d, LITENPU_ERR_CRC_MISMATCH, 0u,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              LP_PKG_V6_HEADER_OFFSET_PAYLOAD_CRC32,
                              stored, computed);
        }
    }
    for (i = 0u; i < section_count; ++i) {
        const uint8_t *payload = pkg + sections[i].offset;
        uint32_t       computed_crc = lp_ld_crc32(payload, (size_t)sections[i].size);
        uint64_t       computed_hash = lp_ld_fnv1a64(payload, (size_t)sections[i].size);
        if (computed_crc != sections[i].crc32) {
            return lp_ld_fail(d, LITENPU_ERR_CRC_MISMATCH, sections[i].section_id,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              dir_offset + i * entry_size +
                                  LP_SECTION_ENTRY_OFFSET_CRC32,
                              sections[i].crc32, computed_crc);
        }
        if (computed_hash != sections[i].hash) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, sections[i].section_id,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              dir_offset + i * entry_size +
                                  LP_SECTION_ENTRY_OFFSET_HASH,
                              sections[i].hash, computed_hash);
        }
    }
    {
        uint64_t computed = lp_hw_geometry_compute_hash(&geom);
        if (geom.hash != computed) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, 0u,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              LP_PKG_V6_HEADER_OFFSET_HW_GEOMETRY +
                                  LP_HW_GEOMETRY_OFFSET_HASH,
                              geom.hash, computed);
        }
    }
    exec_off_ptr = lp_ld_locate_section(pkg, sections, section_count,
                                        LP_SECTION_ID_EXEC_PLAN, &exec_size, NULL);
    if (exec_off_ptr == NULL || exec_size != (uint32_t)LP_PLAN_HEADER_BYTES) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_EXEC_PLAN,
                          LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE, 0u,
                          (uint64_t)LP_PLAN_HEADER_BYTES, exec_size);
    }
    exec_payload = exec_off_ptr;
    {
        uint32_t exec_pos = (uint32_t)(exec_payload - pkg);
        lp_load_unpack_plan_header(exec_payload, &ph);
        if (ph.schema_version != (uint32_t)LP_PLAN_SCHEMA_VERSION) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_EXEC_PLAN,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              exec_pos + LP_PLAN_HEADER_OFFSET_SCHEMA_VERSION,
                              (uint64_t)LP_PLAN_SCHEMA_VERSION, ph.schema_version);
        }
        if (ph.flags != 0u) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_EXEC_PLAN,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              exec_pos + LP_PLAN_HEADER_OFFSET_FLAGS,
                              0u, ph.flags);
        }
        if (ph.tensor_section_id != LP_SECTION_ID_TENSORS) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_EXEC_PLAN,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              exec_pos + LP_PLAN_HEADER_OFFSET_TENSOR_SECTION_ID,
                              LP_SECTION_ID_TENSORS, ph.tensor_section_id);
        }
        if (ph.step_section_id != LP_SECTION_ID_STEPS) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_EXEC_PLAN,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              exec_pos + LP_PLAN_HEADER_OFFSET_STEP_SECTION_ID,
                              LP_SECTION_ID_STEPS, ph.step_section_id);
        }
        if (ph.buffer_section_id != LP_SECTION_ID_BUFFERS) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_EXEC_PLAN,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              exec_pos + LP_PLAN_HEADER_OFFSET_BUFFER_SECTION_ID,
                              LP_SECTION_ID_BUFFERS, ph.buffer_section_id);
        }
        if (ph.template_section_id != LP_SECTION_ID_TEMPLATES) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_EXEC_PLAN,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              exec_pos + LP_PLAN_HEADER_OFFSET_TEMPLATE_SECTION_ID,
                              LP_SECTION_ID_TEMPLATES, ph.template_section_id);
        }
        if (ph.reloc_section_id != LP_SECTION_ID_RELOCS) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_EXEC_PLAN,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              exec_pos + LP_PLAN_HEADER_OFFSET_RELOC_SECTION_ID,
                              LP_SECTION_ID_RELOCS, ph.reloc_section_id);
        }
        if (ph.name_section_id != LP_SECTION_ID_NAMES) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_EXEC_PLAN,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              exec_pos + LP_PLAN_HEADER_OFFSET_NAME_SECTION_ID,
                              LP_SECTION_ID_NAMES, ph.name_section_id);
        }
        if (ph.constant_section_id != LP_SECTION_ID_CONSTANTS) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_EXEC_PLAN,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              exec_pos + LP_PLAN_HEADER_OFFSET_CONSTANT_SECTION_ID,
                              LP_SECTION_ID_CONSTANTS, ph.constant_section_id);
        }
        if (ph.exec_plan_section_id != LP_SECTION_ID_EXEC_PLAN) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_EXEC_PLAN,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              exec_pos + LP_PLAN_HEADER_OFFSET_EXEC_PLAN_SECTION_ID,
                              LP_SECTION_ID_EXEC_PLAN, ph.exec_plan_section_id);
        }
    }
    if (ph.tensor_count > LP_MAX_TENSORS) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_EXEC_PLAN,
                          LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                          (uint32_t)(exec_payload - pkg) +
                              LP_PLAN_HEADER_OFFSET_TENSOR_COUNT,
                          (uint64_t)LP_MAX_TENSORS, ph.tensor_count);
    }
    if (ph.step_count > LP_MAX_STEPS) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_EXEC_PLAN,
                          LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                          (uint32_t)(exec_payload - pkg) +
                              LP_PLAN_HEADER_OFFSET_STEP_COUNT,
                          (uint64_t)LP_MAX_STEPS, ph.step_count);
    }
    if (ph.buffer_count > LP_MAX_BUFFERS) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_EXEC_PLAN,
                          LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                          (uint32_t)(exec_payload - pkg) +
                              LP_PLAN_HEADER_OFFSET_BUFFER_COUNT,
                          (uint64_t)LP_MAX_BUFFERS, ph.buffer_count);
    }
    if (ph.template_count > LP_MAX_TEMPLATES) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_EXEC_PLAN,
                          LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                          (uint32_t)(exec_payload - pkg) +
                              LP_PLAN_HEADER_OFFSET_TEMPLATE_COUNT,
                          (uint64_t)LP_MAX_TEMPLATES, ph.template_count);
    }
    if (ph.reloc_count > LP_MAX_RELOCS) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_EXEC_PLAN,
                          LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                          (uint32_t)(exec_payload - pkg) +
                              LP_PLAN_HEADER_OFFSET_RELOC_COUNT,
                          (uint64_t)LP_MAX_RELOCS, ph.reloc_count);
    }
    if (ph.name_count > LP_MAX_NAME_COUNT) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_EXEC_PLAN,
                          LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                          (uint32_t)(exec_payload - pkg) +
                              LP_PLAN_HEADER_OFFSET_NAME_COUNT,
                          (uint64_t)LP_MAX_NAME_COUNT, ph.name_count);
    }
    if (ph.waits_count > (uint32_t)LP_MAX_STEPS * LP_MAX_WAITS_PER_STEP) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_EXEC_PLAN,
                          LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                          (uint32_t)(exec_payload - pkg) +
                              LP_PLAN_HEADER_OFFSET_WAITS_COUNT,
                          (uint64_t)LP_MAX_STEPS * LP_MAX_WAITS_PER_STEP,
                          ph.waits_count);
    }
    if (ph.access_count >
        (uint32_t)LP_MAX_STEPS *
            ((uint32_t)LP_MAX_ACCESS_PER_STEP +
             (uint32_t)LP_MAX_TILE_STAGES * (uint32_t)LP_MAX_STAGE_ACCESS)) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_EXEC_PLAN,
                          LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                          (uint32_t)(exec_payload - pkg) +
                              LP_PLAN_HEADER_OFFSET_ACCESS_COUNT,
                          0xFFFFFFFFULL, ph.access_count);
    }
    if (ph.stage_count > (uint32_t)LP_MAX_STEPS * LP_MAX_TILE_STAGES) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_EXEC_PLAN,
                          LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                          (uint32_t)(exec_payload - pkg) +
                              LP_PLAN_HEADER_OFFSET_STAGE_COUNT,
                          (uint64_t)LP_MAX_STEPS * LP_MAX_TILE_STAGES,
                          ph.stage_count);
    }
    tensors_raw = lp_ld_locate_section(pkg, sections, section_count,
                                       LP_SECTION_ID_TENSORS, &tensors_size,
                                       &tensors_off);
    steps_raw = lp_ld_locate_section(pkg, sections, section_count,
                                     LP_SECTION_ID_STEPS, &steps_size, &steps_off);
    buffers_raw = lp_ld_locate_section(pkg, sections, section_count,
                                       LP_SECTION_ID_BUFFERS, &buffers_size,
                                       &buffers_off);
    templates_raw = lp_ld_locate_section(pkg, sections, section_count,
                                         LP_SECTION_ID_TEMPLATES,
                                         &templates_size, &templates_off);
    relocs_raw = lp_ld_locate_section(pkg, sections, section_count,
                                      LP_SECTION_ID_RELOCS, &relocs_size,
                                      &relocs_off);
    names_raw = lp_ld_locate_section(pkg, sections, section_count,
                                     LP_SECTION_ID_NAMES, &names_size,
                                     &names_off);
    constants_raw = lp_ld_locate_section(pkg, sections, section_count,
                                         LP_SECTION_ID_CONSTANTS,
                                         &constants_size, &constants_off);
    if (templates_size > LP_MAX_TEMPLATES_BYTES) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_TEMPLATES,
                          LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE, 0u,
                          (uint64_t)LP_MAX_TEMPLATES_BYTES, templates_size);
    }
    if (constants_size > LP_MAX_CONSTANTS_BYTES) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_CONSTANTS,
                          LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE, 0u,
                          (uint64_t)LP_MAX_CONSTANTS_BYTES, constants_size);
    }
    if (names_size > LP_MAX_NAMES_BYTES) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_NAMES,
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
    if ((uint64_t)tensor_count * LP_TENSOR_DESC_BYTES != (uint64_t)tensors_size) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_TENSORS,
                          LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE, 0u,
                          (uint64_t)tensor_count * LP_TENSOR_DESC_BYTES,
                          tensors_size);
    }
    if ((uint64_t)buffer_count * LP_BUFFER_SLOT_BYTES != (uint64_t)buffers_size) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_BUFFERS,
                          LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE, 0u,
                          (uint64_t)buffer_count * LP_BUFFER_SLOT_BYTES,
                          buffers_size);
    }
    if ((uint64_t)reloc_count * LP_RELOC_BYTES != (uint64_t)relocs_size) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_RELOCS,
                          LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE, 0u,
                          (uint64_t)reloc_count * LP_RELOC_BYTES, relocs_size);
    }
    waits_off = (uint64_t)step_count * LP_STEP_BYTES;
    access_off = waits_off + (uint64_t)waits_count * 4ULL;
    stage_off = access_off + (uint64_t)access_count * LP_ACCESS_BYTES;
    expected_steps_size = stage_off + (uint64_t)stage_count * LP_TILE_STAGE_BYTES;
    if (expected_steps_size != (uint64_t)steps_size) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_STEPS,
                          LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE, 0u,
                          expected_steps_size, steps_size);
    }
    if (ph.constant_bytes != (uint64_t)constants_size) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_CONSTANTS,
                          LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE, 0u,
                          ph.constant_bytes, constants_size);
    }
    if (ph.num_io > LP_MAX_IO) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_EXEC_PLAN,
                          LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                          (uint32_t)(exec_payload - pkg) +
                              LP_PLAN_HEADER_OFFSET_NUM_IO,
                          (uint64_t)LP_MAX_IO, ph.num_io);
    }
    if ((uint64_t)ph.num_inputs + (uint64_t)ph.num_outputs > LP_MAX_IO) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_EXEC_PLAN,
                          LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                          (uint32_t)(exec_payload - pkg) +
                              LP_PLAN_HEADER_OFFSET_NUM_INPUTS,
                          (uint64_t)LP_MAX_IO,
                          (uint64_t)ph.num_inputs + (uint64_t)ph.num_outputs);
    }
    if (ph.source_op_count > (uint32_t)LP_MAX_SOURCE_OPS + 1u) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_EXEC_PLAN,
                          LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                          (uint32_t)(exec_payload - pkg) +
                              LP_PLAN_HEADER_OFFSET_SOURCE_OP_COUNT,
                          (uint64_t)LP_MAX_SOURCE_OPS + 1u, ph.source_op_count);
    }
    if (ph.reserved != 0ULL) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_EXEC_PLAN,
                          LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                          (uint32_t)(exec_payload - pkg) +
                              LP_PLAN_HEADER_OFFSET_RESERVED,
                          0u, ph.reserved);
    }
    source_op_count = ph.source_op_count;
    if (tensors_raw == NULL || steps_raw == NULL || buffers_raw == NULL ||
        templates_raw == NULL || relocs_raw == NULL || constants_raw == NULL) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, 0u, LP_LOAD_INDEX_NONE,
                          LP_LOAD_INDEX_NONE, 0u, 0u, 0u);
    }
    /* Names section parse. */
    {
        uint32_t off = 0u;
        for (i = 0u; i < name_count; ++i) {
            uint32_t length;
            if (names_raw == NULL || off > names_size ||
                names_size - off < 4u) {
                return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_NAMES,
                                  LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                                  names_off + off, (uint64_t)names_size, off);
            }
            length = lp_ld_rd32(names_raw + off);
            off += 4u;
            if (length > (uint32_t)LP_MAX_NAME_BYTES) {
                return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_NAMES,
                                  LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                                  names_off + off - 4u,
                                  (uint64_t)LP_MAX_NAME_BYTES, length);
            }
            if (length > names_size - off) {
                return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_NAMES,
                                  LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                                  names_off + off, (uint64_t)(names_size - off), length);
            }
            if (lp_ld_validate_utf8(names_raw + off, length) == 0) {
                return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_NAMES,
                                  LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                                  names_off + off, 0u, length);
            }
            off += length;
        }
        if (names_raw == NULL) {
            if (name_count != 0u) {
                return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_NAMES,
                                  LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE, 0u,
                                  0u, name_count);
            }
        } else if (off != names_size) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_NAMES,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              names_off + off, names_size, off);
        }
    }
    /* Buffers validation. */
    for (i = 0u; i < buffer_count; ++i) {
        lp_buffer_slot_t b;
        uint32_t         pos = buffers_off + i * LP_BUFFER_SLOT_BYTES;
        lp_load_unpack_buffer(buffers_raw + (size_t)i * LP_BUFFER_SLOT_BYTES, &b);
        if (b.flags != 0u) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_BUFFERS,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              pos + LP_BUFFER_SLOT_OFFSET_FLAGS, 0u, b.flags);
        }
        if ((uint32_t)b.slot != i) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_BUFFERS,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              pos + LP_BUFFER_SLOT_OFFSET_SLOT, i, b.slot);
        }
        if (b.copies < 1u) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_BUFFERS,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              pos + LP_BUFFER_SLOT_OFFSET_COPIES, 1u, b.copies);
        }
        if (b.owner_class > (uint8_t)LP_BUF_OWNER_SCRATCH) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_BUFFERS,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              pos + LP_BUFFER_SLOT_OFFSET_OWNER_CLASS,
                              (uint64_t)LP_BUF_OWNER_SCRATCH, b.owner_class);
        }
        if (b.alignment != 0u && (b.alignment & (b.alignment - 1u)) != 0u) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_BUFFERS,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              pos + LP_BUFFER_SLOT_OFFSET_ALIGNMENT, 0u, b.alignment);
        }
        if (b.reserved0 != 0u || b.reserved1 != 0u) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_BUFFERS,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              pos + LP_BUFFER_SLOT_OFFSET_RESERVED0, 0u,
                              (uint64_t)(b.reserved0 != 0u ? b.reserved0 : b.reserved1));
        }
    }
    /* Tensors validation (base schema subset). */
    for (i = 0u; i < tensor_count; ++i) {
        const uint8_t *tp = tensors_raw + (size_t)i * LP_TENSOR_DESC_BYTES;
        uint32_t pos = tensors_off + i * LP_TENSOR_DESC_BYTES;
        lp_tensor_desc_t t;
        uint32_t s;
        lp_load_unpack_tensor(tp, &t);
        if (t.ndim > LP_MAX_DIMS) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              pos + LP_TENSOR_DESC_OFFSET_NDIM,
                              (uint64_t)LP_MAX_DIMS, t.ndim);
        }
        if (t.flags != 0u) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              pos + LP_TENSOR_DESC_OFFSET_FLAGS, 0u, t.flags);
        }
        if (t.layout_kind > (uint8_t)LP_LAYOUT_ONCHIP) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              pos + LP_TENSOR_DESC_OFFSET_LAYOUT_KIND,
                              (uint64_t)LP_LAYOUT_ONCHIP, t.layout_kind);
        }
        if (t.dtype < (uint8_t)LP_LD_DTYPE_INT8 ||
            t.dtype > (uint8_t)LP_LD_DTYPE_FP32) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              pos + LP_TENSOR_DESC_OFFSET_DTYPE,
                              (uint64_t)LP_LD_DTYPE_FP32, t.dtype);
        }
        if (t.span_count > LP_MAX_SPANS) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              pos + LP_TENSOR_DESC_OFFSET_SPAN_COUNT,
                              (uint64_t)LP_MAX_SPANS, t.span_count);
        }
        for (s = 0u; s < (uint32_t)t.span_count; ++s) {
            const uint8_t *sp = tp + LP_TENSOR_DESC_OFFSET_SPANS +
                                (size_t)s * LP_MEMORY_SPAN_BYTES;
            uint32_t slot = (uint32_t)lp_ld_rd16(sp + LP_MEMORY_SPAN_OFFSET_BUFFER_SLOT);
            uint16_t sflags = lp_ld_rd16(sp + LP_MEMORY_SPAN_OFFSET_FLAGS);
            uint32_t off = lp_ld_rd32(sp + LP_MEMORY_SPAN_OFFSET_BYTE_OFFSET);
            uint32_t len = lp_ld_rd32(sp + LP_MEMORY_SPAN_OFFSET_BYTE_LEN);
            uint32_t res = lp_ld_rd32(sp + LP_MEMORY_SPAN_OFFSET_RESERVED);
            uint32_t span_pos = pos + LP_TENSOR_DESC_OFFSET_SPANS +
                                s * LP_MEMORY_SPAN_BYTES;
            if (sflags != 0u) {
                return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                                  LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                                  span_pos + LP_MEMORY_SPAN_OFFSET_FLAGS,
                                  0u, sflags);
            }
            if (res != 0u) {
                return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                                  LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                                  span_pos + LP_MEMORY_SPAN_OFFSET_RESERVED, 0u, res);
            }
            if (slot >= buffer_count) {
                return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                                  LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                                  span_pos + LP_MEMORY_SPAN_OFFSET_BUFFER_SLOT,
                                  (uint64_t)buffer_count, slot);
            }
            if ((uint64_t)off + (uint64_t)len >
                lp_ld_buffer_size(buffers_raw, slot)) {
                return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                                  LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                                  span_pos + LP_MEMORY_SPAN_OFFSET_BYTE_LEN,
                                  lp_ld_buffer_size(buffers_raw, slot),
                                  (uint64_t)off + (uint64_t)len);
            }
            if ((uint64_t)t.offset_bytes >
                lp_ld_buffer_size(buffers_raw, slot)) {
                return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                                  LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                                  pos + LP_TENSOR_DESC_OFFSET_OFFSET_BYTES,
                                  lp_ld_buffer_size(buffers_raw, slot),
                                  (uint64_t)t.offset_bytes);
            }
        }
        if (t.layout_kind == (uint8_t)LP_LAYOUT_ONCHIP && t.span_count == 0u) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              pos + LP_TENSOR_DESC_OFFSET_SPAN_COUNT, 1u, 0u);
        }
        if (t.quant.reserved0 != 0u) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              pos + LP_TENSOR_DESC_OFFSET_QUANT +
                                  LP_QUANT_DESC_OFFSET_RESERVED0,
                              0u, t.quant.reserved0);
        }
        if (t.quant.mode > (uint8_t)LP_QUANT_GROUP_SYM) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              pos + LP_TENSOR_DESC_OFFSET_QUANT +
                                  LP_QUANT_DESC_OFFSET_MODE,
                              (uint64_t)LP_QUANT_GROUP_SYM, t.quant.mode);
        }
        if (t.quant.group_size != 0u &&
            !(t.quant.group_size == 16u || t.quant.group_size == 32u ||
              t.quant.group_size == 64u || t.quant.group_size == 128u)) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              pos + LP_TENSOR_DESC_OFFSET_QUANT +
                                  LP_QUANT_DESC_OFFSET_GROUP_SIZE,
                              0u, t.quant.group_size);
        }
        if (t.quant.mode == (uint8_t)LP_QUANT_GROUP_SYM &&
            t.quant.group_size == 0u) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              pos + LP_TENSOR_DESC_OFFSET_QUANT +
                                  LP_QUANT_DESC_OFFSET_GROUP_SIZE, 16u, 0u);
        }
        if (t.quant.scale_count > 0u) {
            uint64_t end = (uint64_t)t.quant.scale_ref +
                           4ULL * (uint64_t)t.quant.scale_count;
            if (end > (uint64_t)constants_size) {
                return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                                  LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                                  pos + LP_TENSOR_DESC_OFFSET_QUANT +
                                      LP_QUANT_DESC_OFFSET_SCALE_REF,
                                  constants_size, end);
            }
        } else if (t.quant.scale_ref > constants_size) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              pos + LP_TENSOR_DESC_OFFSET_QUANT +
                                  LP_QUANT_DESC_OFFSET_SCALE_REF,
                              constants_size, t.quant.scale_ref);
        }
        if (t.quant.group_scale_ref > constants_size ||
            t.quant.zp_ref > constants_size) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              pos + LP_TENSOR_DESC_OFFSET_QUANT +
                                  LP_QUANT_DESC_OFFSET_ZP_REF,
                              constants_size,
                              t.quant.zp_ref > constants_size ?
                                  t.quant.zp_ref : t.quant.group_scale_ref);
        }
        rc = lp_ld_check_tensor_quant(&t, pos, constants_size, d);
        if (rc != LITENPU_OK) {
            return rc;
        }
        if (t.source_op_index != (uint16_t)LP_SOURCE_OP_INDEX_NONE) {
            if ((uint32_t)t.source_op_index > (uint32_t)LP_MAX_SOURCE_OPS ||
                (source_op_count > 0u &&
                 (uint32_t)t.source_op_index >= source_op_count)) {
                return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                                  LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                                  pos + LP_TENSOR_DESC_OFFSET_SOURCE_OP_INDEX,
                                  source_op_count, t.source_op_index);
            }
        }
        if (t.name_ref != (uint16_t)LP_NAME_REF_NONE && t.name_ref >= name_count) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              pos + LP_TENSOR_DESC_OFFSET_NAME_REF,
                              name_count, t.name_ref);
        }
        (void)constants_off;
    }
    /* Steps validation. */
    for (i = 0u; i < step_count; ++i) {
        lp_step_t step;
        uint32_t  pos = steps_off + i * LP_STEP_BYTES;
        uint32_t  a;
        lp_load_unpack_step(steps_raw + (size_t)i * LP_STEP_BYTES, &step);
        if (step.kind > (uint8_t)LP_STEP_SYNC_RANGE) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                              i, LP_LOAD_INDEX_NONE, pos + LP_STEP_OFFSET_KIND,
                              (uint64_t)LP_STEP_SYNC_RANGE, step.kind);
        }
        if (step.engine_id > (uint8_t)LP_ENGINE_SYNC) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                              i, LP_LOAD_INDEX_NONE,
                              pos + LP_STEP_OFFSET_ENGINE_ID,
                              (uint64_t)LP_ENGINE_SYNC, step.engine_id);
        }
        if (step.payload_kind > (uint8_t)LP_PAYLOAD_GEMM) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                              i, LP_LOAD_INDEX_NONE,
                              pos + LP_STEP_OFFSET_PAYLOAD_KIND,
                              (uint64_t)LP_PAYLOAD_GEMM, step.payload_kind);
        }
        if (step.kind != (uint8_t)LP_STEP_COMPUTE_HW &&
            (step.template_size != 0u || step.template_offset != 0u)) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                              i, LP_LOAD_INDEX_NONE,
                              pos + LP_STEP_OFFSET_TEMPLATE_SIZE,
                              0u, step.template_size);
        }
        if (step.kind != (uint8_t)LP_STEP_COMPUTE_HW &&
            step.payload_kind == (uint8_t)LP_PAYLOAD_GEMM) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                              i, LP_LOAD_INDEX_NONE,
                              pos + LP_STEP_OFFSET_PAYLOAD_KIND,
                              (uint64_t)LP_PAYLOAD_NONE, step.payload_kind);
        }
        if ((step.flags & LP_STEP_FLAGS_RESERVED_MASK) != 0u) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                              i, LP_LOAD_INDEX_NONE, pos + LP_STEP_OFFSET_FLAGS,
                              (uint64_t)LP_STEP_FLAGS_MASK, step.flags);
        }
        if (step.reserved != 0u) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                              i, LP_LOAD_INDEX_NONE, pos + LP_STEP_OFFSET_RESERVED,
                              0u, step.reserved);
        }
        if (step.source_op_index != (uint16_t)LP_SOURCE_OP_INDEX_NONE) {
            if ((uint32_t)step.source_op_index > (uint32_t)LP_MAX_SOURCE_OPS ||
                (source_op_count > 0u &&
                 (uint32_t)step.source_op_index >= source_op_count)) {
                return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                                  i, LP_LOAD_INDEX_NONE,
                                  pos + LP_STEP_OFFSET_SOURCE_OP_INDEX,
                                  source_op_count, step.source_op_index);
            }
        }
        if (step.name_ref != (uint16_t)LP_NAME_REF_NONE &&
            step.name_ref >= name_count) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                              i, LP_LOAD_INDEX_NONE,
                              pos + LP_STEP_OFFSET_NAME_REF,
                              name_count, step.name_ref);
        }
        if (step.waits_count > (uint32_t)LP_MAX_WAITS_PER_STEP) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                              i, LP_LOAD_INDEX_NONE,
                              pos + LP_STEP_OFFSET_WAITS_COUNT,
                              (uint64_t)LP_MAX_WAITS_PER_STEP, step.waits_count);
        }
        if (step.access_count > (uint32_t)LP_MAX_ACCESS_PER_STEP) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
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
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                              i, LP_LOAD_INDEX_NONE,
                              pos + LP_STEP_OFFSET_WAITS_OFFSET, 0u, 0u);
        }
        for (a = 0u; a < step.access_count; ++a) {
            lp_access_t acc;
            lp_load_unpack_access(steps_raw + access_off +
                                  (size_t)(step.access_offset + a) * LP_ACCESS_BYTES,
                                  &acc);
            rc = lp_ld_diag_step_access(
                &acc, buffers_raw, buffer_count, i,
                steps_off + (uint32_t)access_off +
                    (step.access_offset + a) * LP_ACCESS_BYTES, d);
            if (rc != LITENPU_OK) {
                return rc;
            }
        }
        if (step.payload_size > 0u) {
            if ((uint64_t)step.payload_offset + (uint64_t)step.payload_size >
                (uint64_t)constants_size) {
                return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                                  i, LP_LOAD_INDEX_NONE,
                                  pos + LP_STEP_OFFSET_PAYLOAD_OFFSET,
                                  constants_size,
                                  (uint64_t)step.payload_offset + step.payload_size);
            }
        } else if (step.payload_offset > constants_size) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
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
                return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                                  i, LP_LOAD_INDEX_NONE,
                                  pos + LP_STEP_OFFSET_PAYLOAD_SIZE,
                                  (uint64_t)LP_COMPUTE_PAYLOAD_BYTES,
                                  step.payload_size);
            }
            cp = constants_raw + step.payload_offset;
            lp_load_unpack_compute_payload(cp, &pl);
            refs[0] = pl.input_tensor;
            refs[1] = pl.input2_tensor;
            refs[2] = pl.weight_tensor;
            refs[3] = pl.output_tensor;
            refs[4] = pl.epilogue_tensor;
            refs[5] = pl.lut_tensor;
            for (r = 0u; r < 6u; ++r) {
                if (refs[r] != (uint16_t)LP_GEMM_TENSOR_REF_NONE &&
                    (uint32_t)refs[r] >= tensor_count) {
                    return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                                      i, LP_LOAD_INDEX_NONE,
                                      constants_off + step.payload_offset +
                                          (r < 6u ? 4u + r * 2u : 0u),
                                      tensor_count, refs[r]);
                }
            }
            if (pl.params_size > 0u &&
                (uint64_t)pl.params_offset + (uint64_t)pl.params_size >
                    (uint64_t)constants_size) {
                return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                                  i, LP_LOAD_INDEX_NONE,
                                  pos + LP_STEP_OFFSET_PAYLOAD_OFFSET,
                                  constants_size,
                                  (uint64_t)pl.params_offset + pl.params_size);
            }
            if (pl.reserved0 != 0u || pl.reserved1 != 0u) {
                return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                                  i, LP_LOAD_INDEX_NONE,
                                  constants_off + step.payload_offset,
                                  0u,
                                  pl.reserved0 != 0u ? pl.reserved0 : pl.reserved1);
            }
        }
        if (step.template_size > LP_MAX_TEMPLATE_BYTES) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                              i, LP_LOAD_INDEX_NONE,
                              pos + LP_STEP_OFFSET_TEMPLATE_SIZE,
                              (uint64_t)LP_MAX_TEMPLATE_BYTES, step.template_size);
        }
        if (step.template_size > 0u) {
            if ((uint64_t)step.template_offset + (uint64_t)step.template_size >
                (uint64_t)templates_size) {
                return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                                  i, LP_LOAD_INDEX_NONE,
                                  pos + LP_STEP_OFFSET_TEMPLATE_OFFSET,
                                  templates_size,
                                  (uint64_t)step.template_offset + step.template_size);
            }
            if ((step.template_offset % (uint32_t)LP_HWD_BYTES) != 0u ||
                (step.template_size % (uint32_t)LP_HWD_BYTES) != 0u) {
                return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                                  i, LP_LOAD_INDEX_NONE,
                                  pos + LP_STEP_OFFSET_TEMPLATE_OFFSET,
                                  (uint64_t)LP_HWD_BYTES,
                                  step.template_offset);
            }
            {
                uint64_t lo_i = (uint64_t)step.template_offset;
                uint64_t hi_i = lo_i + (uint64_t)step.template_size;
                uint32_t j;
                for (j = 0u; j < i; ++j) {
                    lp_step_t other;
                    uint64_t  lo_j;
                    uint64_t  hi_j;
                    lp_load_unpack_step(steps_raw + (size_t)j * LP_STEP_BYTES,
                                        &other);
                    if (other.template_size == 0u) {
                        continue;
                    }
                    lo_j = (uint64_t)other.template_offset;
                    hi_j = lo_j + (uint64_t)other.template_size;
                    if (lo_i < hi_j && lo_j < hi_i) {
                        return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN,
                                          LP_SECTION_ID_STEPS, i,
                                          LP_LOAD_INDEX_NONE,
                                          pos + LP_STEP_OFFSET_TEMPLATE_OFFSET,
                                          lo_j, lo_i);
                    }
                }
            }
        } else if (step.template_offset > templates_size) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                              i, LP_LOAD_INDEX_NONE,
                              pos + LP_STEP_OFFSET_TEMPLATE_OFFSET,
                              templates_size, step.template_offset);
        }
        if (step.tile_loop.reserved0 != 0u || step.tile_loop.reserved1 != 0u) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                              i, LP_LOAD_INDEX_NONE,
                              pos + LP_STEP_OFFSET_TILE_LOOP +
                                  LP_TILE_LOOP_OFFSET_RESERVED0,
                              0u,
                              step.tile_loop.reserved0 != 0u ?
                                  step.tile_loop.reserved0 : step.tile_loop.reserved1);
        }
        rc = lp_ld_validate_tile_loop_raw(
            &step, i, steps_raw + stage_off, stage_count,
            steps_raw + access_off, access_count,
            buffers_raw, buffer_count, steps_off, d);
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
                return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                                  i, LP_LOAD_INDEX_NONE,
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
        return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TEMPLATES,
                          LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE, templates_off,
                          (uint64_t)ph.template_count,
                          templates_size / (uint32_t)LP_HWD_BYTES);
    }
    /* Waits validation. */
    for (i = 0u; i < step_count; ++i) {
        lp_step_t step;
        uint32_t  w;
        lp_load_unpack_step(steps_raw + (size_t)i * LP_STEP_BYTES, &step);
        if ((step.flags & LP_STEP_FLAGS_RESERVED_MASK) != 0u) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                              i, LP_LOAD_INDEX_NONE,
                              steps_off + i * LP_STEP_BYTES + LP_STEP_OFFSET_FLAGS,
                              (uint64_t)LP_STEP_FLAGS_MASK, step.flags);
        }
        if (step.waits_count > (uint32_t)LP_MAX_WAITS_PER_STEP) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                              i, LP_LOAD_INDEX_NONE,
                              steps_off + i * LP_STEP_BYTES +
                                  LP_STEP_OFFSET_WAITS_COUNT,
                              (uint64_t)LP_MAX_WAITS_PER_STEP, step.waits_count);
        }
        if ((uint64_t)step.waits_offset + (uint64_t)step.waits_count >
            (uint64_t)waits_count) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                              i, LP_LOAD_INDEX_NONE,
                              steps_off + i * LP_STEP_BYTES +
                                  LP_STEP_OFFSET_WAITS_OFFSET,
                              waits_count,
                              (uint64_t)step.waits_offset + step.waits_count);
        }
        for (w = 0u; w < step.waits_count; ++w) {
            uint32_t target = lp_ld_rd32(
                steps_raw + waits_off +
                (size_t)(step.waits_offset + w) * 4u);
            if (target >= step_count || target >= i) {
                return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                                  i, LP_LOAD_INDEX_NONE,
                                  steps_off + (uint32_t)waits_off +
                                      (step.waits_offset + w) * 4u,
                                  i, target);
            }
        }
    }
    /* Access conflict closure validation. */
    {
        uint32_t bits[(LP_MAX_STEPS + 31u) / 32u];
        uint32_t words = (step_count + 31u) / 32u;
        uint32_t j;
        for (j = 0u; j < step_count; ++j) {
            lp_step_t sj;
            uint32_t  deps[LP_MAX_WAITS_PER_STEP];
            uint32_t  ndeps = 0u;
            uint32_t  k;
            lp_load_unpack_step(steps_raw + (size_t)j * LP_STEP_BYTES, &sj);
            lp_ld_bits_clear(bits, words);
            rc = lp_ld_step_effective_deps_raw(
                &sj, j, steps_raw + waits_off, waits_count, deps, &ndeps);
            if (rc != LITENPU_OK) {
                return lp_ld_fail(d, rc, LP_SECTION_ID_STEPS, j,
                                  LP_LOAD_INDEX_NONE, steps_off, 0u, 0u);
            }
            for (k = 0u; k < ndeps; ++k) {
                if (deps[k] < j) {
                    lp_ld_bits_set(bits, deps[k]);
                }
            }
            if (j > 0u) {
                k = j;
                while (k > 0u) {
                    uint32_t idx = k - 1u;
                    if (lp_ld_bits_test(bits, idx) != 0) {
                        lp_step_t sk;
                        uint32_t  dk_deps[LP_MAX_WAITS_PER_STEP];
                        uint32_t  dk_n = 0u;
                        uint32_t  dd;
                        lp_load_unpack_step(
                            steps_raw + (size_t)idx * LP_STEP_BYTES, &sk);
                        rc = lp_ld_step_effective_deps_raw(
                            &sk, idx, steps_raw + waits_off, waits_count,
                            dk_deps, &dk_n);
                        if (rc != LITENPU_OK) {
                            return lp_ld_fail(d, rc, LP_SECTION_ID_STEPS, idx,
                                              LP_LOAD_INDEX_NONE, steps_off,
                                              0u, 0u);
                        }
                        for (dd = 0u; dd < dk_n; ++dd) {
                            if (dk_deps[dd] < idx) {
                                lp_ld_bits_set(bits, dk_deps[dd]);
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
                if (lp_ld_bits_test(bits, k) != 0) {
                    continue;
                }
                lp_load_unpack_step(steps_raw + (size_t)k * LP_STEP_BYTES, &si);
                for (ai = 0u; ai < si.access_count; ++ai) {
                    lp_access_t a;
                    lp_load_unpack_access(
                        steps_raw + access_off +
                            (size_t)(si.access_offset + ai) * LP_ACCESS_BYTES,
                        &a);
                    for (aj = 0u; aj < sj.access_count; ++aj) {
                        lp_access_t b;
                        lp_load_unpack_access(
                            steps_raw + access_off +
                                (size_t)(sj.access_offset + aj) * LP_ACCESS_BYTES,
                            &b);
                        if (lp_ld_access_conflict(&a, &b) != 0) {
                            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN,
                                              LP_SECTION_ID_STEPS, j,
                                              LP_LOAD_INDEX_NONE,
                                              steps_off + j * LP_STEP_BYTES,
                                              k, j);
                        }
                    }
                }
            }
        }
    }
    /* Relocation table validation. */
    {
        int any_template = 0;
        for (i = 0u; i < step_count; ++i) {
            lp_step_t step;
            lp_load_unpack_step(steps_raw + (size_t)i * LP_STEP_BYTES, &step);
            if (step.template_size > 0u) {
                any_template = 1;
                break;
            }
        }
        if (any_template == 0 && reloc_count > 0u) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_RELOCS,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE, relocs_off,
                              0u, reloc_count);
        }
        for (i = 0u; i < reloc_count; ++i) {
            const uint8_t *p = relocs_raw + (size_t)i * LP_RELOC_BYTES;
            uint32_t pos = relocs_off + i * LP_RELOC_BYTES;
            lp_reloc_t rel;
            uint32_t start;
            uint32_t slot;
            uint32_t nbytes;
            uint64_t end;
            int owned = 0;
            uint32_t j;
            uint32_t owner_step = LP_LOAD_INDEX_NONE;
            uint32_t tile_index;
            if (p[LP_RELOC_OFFSET_BO_BYTE_OFFSET - 2u] != 0u ||
                p[LP_RELOC_OFFSET_BO_BYTE_OFFSET - 1u] != 0u) {
                return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_RELOCS,
                                  LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                                  pos + LP_RELOC_OFFSET_BO_SLOT, 0u, 1u);
            }
            lp_load_unpack_reloc(p, &rel);
            if (rel.width != (uint8_t)LP_RELOC_WIDTH_32 &&
                rel.width != (uint8_t)LP_RELOC_WIDTH_64) {
                return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_RELOCS,
                                  LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                                  pos + LP_RELOC_OFFSET_WIDTH,
                                  (uint64_t)LP_RELOC_WIDTH_32, rel.width);
            }
            if (rel.kind != (uint8_t)LP_RELOC_KIND_ABS_BASE &&
                rel.kind != (uint8_t)LP_RELOC_KIND_BASE_PLUS_OFFSET) {
                return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_RELOCS,
                                  LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                                  pos + LP_RELOC_OFFSET_KIND,
                                  (uint64_t)LP_RELOC_KIND_ABS_BASE, rel.kind);
            }
            if (rel.flags != 0u) {
                return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_RELOCS,
                                  LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                                  pos + LP_RELOC_OFFSET_FLAGS, 0u, rel.flags);
            }
            slot = (uint32_t)rel.bo_slot;
            if (slot >= buffer_count) {
                return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_RELOCS,
                                  LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                                  pos + LP_RELOC_OFFSET_BO_SLOT,
                                  (uint64_t)buffer_count, slot);
            }
            nbytes = (uint32_t)rel.width / 8u;
            start = rel.template_byte_offset;
            end = (uint64_t)start + (uint64_t)nbytes;
            if (end > (uint64_t)templates_size) {
                return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_RELOCS,
                                  LP_LOAD_INDEX_NONE,
                                  start / (uint32_t)LP_HWD_BYTES,
                                  pos + LP_RELOC_OFFSET_TEMPLATE_BYTE_OFFSET,
                                  templates_size, end);
            }
            for (j = 0u; j < step_count; ++j) {
                lp_step_t s2;
                lp_load_unpack_step(steps_raw + (size_t)j * LP_STEP_BYTES, &s2);
                if (s2.template_size > 0u) {
                    uint64_t lo = (uint64_t)s2.template_offset;
                    uint64_t hi = lo + (uint64_t)s2.template_size;
                    if (lo <= (uint64_t)start && end <= hi) {
                        owned = 1;
                        owner_step = j;
                        break;
                    }
                }
            }
            if (owned == 0) {
                return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_RELOCS,
                                  LP_LOAD_INDEX_NONE,
                                  start / (uint32_t)LP_HWD_BYTES,
                                  pos + LP_RELOC_OFFSET_TEMPLATE_BYTE_OFFSET,
                                  0u, start);
            }
            if (templates_raw == NULL) {
                return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_RELOCS,
                                  owner_step,
                                  start / (uint32_t)LP_HWD_BYTES,
                                  pos, 0u, 0u);
            }
            tile_index = start / (uint32_t)LP_HWD_BYTES;
            {
                uint64_t desc_start = (uint64_t)tile_index *
                                      (uint64_t)LP_HWD_BYTES;
                uint32_t intra;
                uint32_t w15;
                uint32_t opcode;
                if (end > desc_start + (uint64_t)LP_HWD_BYTES) {
                    return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE,
                                      LP_SECTION_ID_RELOCS, owner_step,
                                      tile_index,
                                      pos + LP_RELOC_OFFSET_TEMPLATE_BYTE_OFFSET,
                                      desc_start + LP_HWD_BYTES, end);
                }
                intra = (uint32_t)((uint64_t)start - desc_start);
                w15 = lp_hwd_load_le32(templates_raw + (size_t)desc_start +
                                       LP_HWD_FIELD_ADDR_SPACE_CFG_OFFSET);
                opcode = lp_hwd_get_addr_space_cfg_opcode(w15);
                if (rel.width == (uint8_t)LP_RELOC_WIDTH_32) {
                    int allowed = (intra == LP_HWD_FIELD_IN_BASE_OFFSET ||
                                   intra == LP_HWD_FIELD_WEIGHT_BASE_OFFSET ||
                                   intra == LP_HWD_FIELD_EPI_BASE_OFFSET ||
                                   intra == LP_HWD_FIELD_OUT_BASE_OFFSET ||
                                   intra == LP_HWD_FIELD_IN2_BASE_OFFSET ||
                                   intra == LP_HWD_FIELD_IN2_STRIDE_OFFSET);
                    if ((intra % 4u) != 0u || allowed == 0) {
                        return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE,
                                          LP_SECTION_ID_RELOCS, owner_step,
                                          tile_index,
                                          pos + LP_RELOC_OFFSET_TEMPLATE_BYTE_OFFSET,
                                          0u, intra);
                    }
                    if (opcode != (uint32_t)LP_HWD_DESC_OPCODE_TILE) {
                        return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE,
                                          LP_SECTION_ID_RELOCS, owner_step,
                                          tile_index,
                                          pos + LP_RELOC_OFFSET_TEMPLATE_BYTE_OFFSET,
                                          (uint64_t)LP_HWD_DESC_OPCODE_TILE,
                                          opcode);
                    }
                } else {
                    uint32_t space_id;
                    if (intra != (uint32_t)LP_HWD_FIELD_IN_BASE_OFFSET) {
                        return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE,
                                          LP_SECTION_ID_RELOCS, owner_step,
                                          tile_index,
                                          pos + LP_RELOC_OFFSET_TEMPLATE_BYTE_OFFSET,
                                          (uint64_t)LP_HWD_FIELD_IN_BASE_OFFSET,
                                          intra);
                    }
                    if (opcode != (uint32_t)LP_HWD_DESC_OPCODE_OP_SET_BASE) {
                        return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE,
                                          LP_SECTION_ID_RELOCS, owner_step,
                                          tile_index,
                                          pos + LP_RELOC_OFFSET_TEMPLATE_BYTE_OFFSET,
                                          (uint64_t)LP_HWD_DESC_OPCODE_OP_SET_BASE,
                                          opcode);
                    }
                    space_id = lp_hwd_get_addr_space_cfg_op_space_id(w15);
                    if (space_id > (uint32_t)LP_HWD_MAX_SET_BASE_SPACE_ID) {
                        return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE,
                                          LP_SECTION_ID_RELOCS, owner_step,
                                          tile_index,
                                          pos + LP_RELOC_OFFSET_TEMPLATE_BYTE_OFFSET,
                                          (uint64_t)LP_HWD_MAX_SET_BASE_SPACE_ID,
                                          space_id);
                    }
                }
            }
            for (j = i + 1u; j < reloc_count; ++j) {
                const uint8_t *pj = relocs_raw + (size_t)j * LP_RELOC_BYTES;
                uint64_t sj = (uint64_t)lp_ld_rd32(
                    pj + LP_RELOC_OFFSET_TEMPLATE_BYTE_OFFSET);
                uint64_t ej = sj + (uint64_t)(
                    (uint32_t)pj[LP_RELOC_OFFSET_WIDTH] / 8u);
                if ((uint64_t)start < ej && sj < end) {
                    return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE,
                                      LP_SECTION_ID_RELOCS, owner_step,
                                      (uint32_t)(sj / LP_HWD_BYTES),
                                      relocs_off + j * LP_RELOC_BYTES,
                                      end, sj);
                }
            }
            continue;
        }
    }
    if (templates_raw != NULL &&
        (templates_size % (uint32_t)LP_HWD_BYTES) == 0u &&
        ph.template_count == templates_size / (uint32_t)LP_HWD_BYTES) {
        for (i = 0u; i < templates_size / (uint32_t)LP_HWD_BYTES; ++i) {
            const uint8_t *desc = templates_raw + (size_t)i * LP_HWD_BYTES;
            uint32_t w15 = lp_hwd_load_le32(desc +
                                            LP_HWD_FIELD_ADDR_SPACE_CFG_OFFSET);
            uint32_t opcode = lp_hwd_get_addr_space_cfg_opcode(w15);
            if (opcode > (uint32_t)LP_HWD_DESC_OPCODE_OP_NOP_FENCE) {
                return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE,
                                  LP_SECTION_ID_TEMPLATES,
                                  LP_LOAD_INDEX_NONE, i,
                                  templates_off +
                                      (i * LP_HWD_BYTES) +
                                      LP_HWD_FIELD_ADDR_SPACE_CFG_OFFSET,
                                  (uint64_t)LP_HWD_DESC_OPCODE_OP_NOP_FENCE,
                                  opcode);
            }
            if (opcode == (uint32_t)LP_HWD_DESC_OPCODE_OP_SET_BASE) {
                uint32_t space_id = lp_hwd_get_addr_space_cfg_op_space_id(w15);
                if (space_id > (uint32_t)LP_HWD_MAX_SET_BASE_SPACE_ID) {
                    return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE,
                                      LP_SECTION_ID_TEMPLATES,
                                      LP_LOAD_INDEX_NONE, i,
                                      templates_off +
                                          (i * LP_HWD_BYTES) +
                                          LP_HWD_FIELD_ADDR_SPACE_CFG_OFFSET,
                                      (uint64_t)LP_HWD_MAX_SET_BASE_SPACE_ID,
                                      space_id);
                }
            }
        }
        if ((ctx->flags & LP_PLAN_VALIDATION_FLAG_CHECK_DESC_CONFIG) != 0u) {
            for (i = 0u; i < templates_size / (uint32_t)LP_HWD_BYTES; ++i) {
                const uint8_t *desc = templates_raw + (size_t)i * LP_HWD_BYTES;
                lp_hwd_eval_result_t eres;
                int eval_rc = LP_HWD_RULE_ERR_EINVAL;
                int mapped = lp_ld_eval_desc_full_ctx(desc, ctx, &eres, &eval_rc);
                if (mapped != LITENPU_OK) {
                    lp_ld_owner_step_t owner =
                        lp_ld_owner_step_for_template(steps_raw, step_count,
                                                      i * (uint32_t)LP_HWD_BYTES);
                    uint64_t exp_val = 0ULL;
                    uint64_t act_val = (uint64_t)eval_rc;
                    if (mapped == LITENPU_ERR_HW_CAPS_MISMATCH) {
                        exp_val = (uint64_t)eres.required_features;
                        act_val = (uint64_t)ctx->available_features;
                    }
                    return lp_ld_fail(d, mapped, LP_SECTION_ID_TEMPLATES,
                                      owner.found != 0 ? owner.step_index
                                                       : LP_LOAD_INDEX_NONE,
                                      i,
                                      templates_off + (i * (uint32_t)LP_HWD_BYTES),
                                      exp_val, act_val);
                }
            }
        }
    }
    if (has_pipelined != 0) {
        return lp_ld_fail(d, LITENPU_ERR_UNSUPPORTED_OP, LP_SECTION_ID_STEPS,
                          piped_step, LP_LOAD_INDEX_NONE,
                          steps_off + piped_step * LP_STEP_BYTES +
                              LP_STEP_OFFSET_TILE_LOOP +
                              LP_TILE_LOOP_OFFSET_PIPE_DEPTH,
                          0u, piped_depth);
    }
    if (expected_geometry != NULL) {
        uint32_t field_off = 0u;
        uint64_t exp_val = 0ULL;
        uint64_t act_val = 0ULL;
        int mismatch = 0;
        if (expected_geometry->tile_m != geom.tile_m) {
            field_off = LP_HW_GEOMETRY_OFFSET_TILE_M;
            exp_val = expected_geometry->tile_m;
            act_val = geom.tile_m;
            mismatch = 1;
        } else if (expected_geometry->tile_n != geom.tile_n) {
            field_off = LP_HW_GEOMETRY_OFFSET_TILE_N;
            exp_val = expected_geometry->tile_n;
            act_val = geom.tile_n;
            mismatch = 1;
        } else if (expected_geometry->tile_k != geom.tile_k) {
            field_off = LP_HW_GEOMETRY_OFFSET_TILE_K;
            exp_val = expected_geometry->tile_k;
            act_val = geom.tile_k;
            mismatch = 1;
        } else if (expected_geometry->simd_k != geom.simd_k) {
            field_off = LP_HW_GEOMETRY_OFFSET_SIMD_K;
            exp_val = expected_geometry->simd_k;
            act_val = geom.simd_k;
            mismatch = 1;
        } else if (expected_geometry->lanes_n != geom.lanes_n) {
            field_off = LP_HW_GEOMETRY_OFFSET_LANES_N;
            exp_val = expected_geometry->lanes_n;
            act_val = geom.lanes_n;
            mismatch = 1;
        } else if (expected_geometry->dma_bus_width != geom.dma_bus_width) {
            field_off = LP_HW_GEOMETRY_OFFSET_DMA_BUS_WIDTH;
            exp_val = expected_geometry->dma_bus_width;
            act_val = geom.dma_bus_width;
            mismatch = 1;
        } else if (expected_geometry->onchip_arena_bytes != geom.onchip_arena_bytes) {
            field_off = LP_HW_GEOMETRY_OFFSET_ONCHIP_ARENA_BYTES;
            exp_val = expected_geometry->onchip_arena_bytes;
            act_val = geom.onchip_arena_bytes;
            mismatch = 1;
        }
        if (mismatch != 0) {
            return lp_ld_fail(d, LITENPU_ERR_HW_CAPS_MISMATCH, 0u,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              LP_PKG_V6_HEADER_OFFSET_HW_GEOMETRY + field_off,
                              exp_val, act_val);
        }
    }
    if ((required_features & ~available_features) != 0u) {
        return lp_ld_fail(d, LITENPU_ERR_HW_CAPS_MISMATCH, 0u,
                          LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                          LP_PKG_V6_HEADER_OFFSET_REQUIRED_FEATURES,
                          required_features, available_features);
    }
    return LITENPU_OK;
}

int lp_ld_diag_pass_ctx(
    const uint8_t                      *pkg,
    uint32_t                            pkg_bytes,
    const lp_plan_validation_context_t *ctx,
    lp_load_diag_t                     *d)
{
    return lp_ld_diag_pass_ctx_impl(pkg, pkg_bytes, ctx, d);
}

int lp_ld_diag_pass(
    const uint8_t          *pkg,
    uint32_t                pkg_bytes,
    const lp_hw_geometry_t *expected_geometry,
    uint32_t                available_features,
    lp_load_diag_t         *d)
{
    lp_plan_validation_context_t ctx;
    uint8_t *p = (uint8_t *)&ctx;
    size_t   n;

    for (n = 0u; n < sizeof(ctx); ++n) {
        p[n] = 0u;
    }
    ctx.available_features = available_features;
    if (expected_geometry != NULL) {
        ctx.hw_geometry = *expected_geometry;
    } else {
        ctx.flags |= LP_PLAN_VALIDATION_FLAG_IGNORE_GEOMETRY_MATCH;
    }
    return lp_ld_diag_pass_ctx_impl(pkg, pkg_bytes, &ctx, d);
}
