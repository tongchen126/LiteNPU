/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Phase 5 freestanding C99 runtime model/workspace/BO foundation.
 *
 * Owns validated v6 runtime models, model-owned immutable shared BOs for the
 * canonical compiler slots (weights / epilogue / full CONSTANTS), per-context
 * mutable workspace BOs, slot binding extraction, scheduler binding-table
 * construction, and relocated template copies.
 *
 * Zero OS/POSIX/libc headers, zero dynamic allocation outside injected host
 * hooks, no mutable global state, and no 64-bit `/` or `%`.
 */

#include "litenpu_runtime.h"
#include "litenpu_plan_cache.h"
#include "litenpu_cpu_step.h"

#ifdef LITENPU_TEST_EXEC_SYNC_COUNTERS
uint32_t litenpu_test_runtime_workspace_sync_begin_calls = 0u;
uint32_t litenpu_test_runtime_stale_full_scans = 0u;
uint32_t litenpu_test_runtime_slot_bo_ex_calls = 0u;
#endif
#include "litenpu_hw_desc_contract_gen.h"
#include "litenpu_reloc_binding.h"
#include "litenpu_plan_decode.h"

/* Small Freestanding Helpers ------------------------------------------------------------------- */

static uint32_t rt_clamp_u32(uint64_t v)
{
    return (v > 0xFFFFFFFFULL) ? 0xFFFFFFFFu : (uint32_t)v;
}

static bool rt_add_u64_safe(uint64_t a, uint64_t b, uint64_t *out)
{
    if (out == NULL) {
        return false;
    }
    if (a > (UINT64_MAX - b)) {
        return false;
    }
    *out = a + b;
    return true;
}

/* Overflow-safe multiplication without 64-bit `/` or `%`. */
static bool rt_mul_u64_safe(uint64_t a, uint64_t b, uint64_t *out)
{
    uint64_t res = 0ULL;

    if (out == NULL) {
        return false;
    }
    while (b != 0ULL) {
        if ((b & 1ULL) != 0ULL) {
            if (res > (UINT64_MAX - a)) {
                return false;
            }
            res += a;
        }
        b >>= 1;
        if (b != 0ULL) {
            if (a > (UINT64_MAX >> 1)) {
                return false;
            }
            a <<= 1;
        }
    }
    *out = res;
    return true;
}

static bool rt_pad64_safe(uint64_t bytes, uint64_t *out)
{
    uint64_t padded;

    if (out == NULL) {
        return false;
    }
    if (bytes > (UINT64_MAX - ((uint64_t)LITENPU_ALIGN_BYTES - 1ULL))) {
        return false;
    }
    padded = LITENPU_PAD64(bytes);
    if (padded < bytes) {
        return false;
    }
    *out = padded;
    return true;
}

static int rt_size_from_u64(uint64_t v, size_t *out)
{
    if (out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (sizeof(size_t) < 8u && v > (uint64_t)(~(size_t)0u)) {
        return LITENPU_ERR_BOUNDS;
    }
    *out = (size_t)v;
    return LITENPU_OK;
}

static void rt_diag_reset(lp_load_diag_t *diag)
{
    if (diag != NULL) {
        litenpu_drv_memzero(diag, sizeof(*diag));
    }
}

static void rt_diag_admission_fail(
    lp_load_diag_t *diag,
    int             rc,
    uint64_t        required,
    uint64_t        available)
{
    if (diag == NULL) {
        return;
    }
    rt_diag_reset(diag);
    diag->code            = rc;
    diag->section_id      = LP_SECTION_ID_BUFFERS;
    diag->expected        = required;
    diag->actual          = available;
    diag->required_bytes  = required;
    diag->available_bytes = available;
}

static void rt_diag_onchip_fail(
    lp_load_diag_t *diag,
    int             rc,
    uint64_t        required,
    uint64_t        available)
{
    if (diag == NULL) {
        return;
    }
    rt_diag_reset(diag);
    diag->code                    = rc;
    diag->section_id              = LP_SECTION_ID_EXEC_PLAN;
    diag->expected                = required;
    diag->actual                  = available;
    diag->required_bytes          = required;
    diag->available_bytes         = available;
    diag->required_onchip_bytes   = rt_clamp_u32(required);
    diag->available_onchip_bytes  = rt_clamp_u32(available);
}

/* Canonical Compiler Slot Convention ------------------------------------------------------------ */

uint8_t litenpu_rt_slot_space_id(uint32_t slot, uint8_t owner_class)
{
    static const uint8_t canonical[6] = {
        (uint8_t)LP_HWD_SPACE_INPUT,
        (uint8_t)LP_HWD_SPACE_WEIGHTS,
        (uint8_t)LP_HWD_SPACE_LUT,
        (uint8_t)LP_HWD_SPACE_AUX_KV,
        (uint8_t)LP_HWD_SPACE_ARENA,
        (uint8_t)LP_HWD_SPACE_OUTPUT
    };

    if (slot < 6u) {
        return canonical[slot];
    }
    switch ((lp_buffer_owner_t)owner_class) {
    case LP_BUF_OWNER_WEIGHTS:
        return (uint8_t)LP_HWD_SPACE_WEIGHTS;
    case LP_BUF_OWNER_ARENA:
        return (uint8_t)LP_HWD_SPACE_ARENA;
    case LP_BUF_OWNER_INPUT:
        return (uint8_t)LP_HWD_SPACE_INPUT;
    case LP_BUF_OWNER_OUTPUT:
        return (uint8_t)LP_HWD_SPACE_OUTPUT;
    case LP_BUF_OWNER_CONSTANT:
        return (uint8_t)LP_HWD_SPACE_AUX_KV;
    case LP_BUF_OWNER_SCRATCH:
    case LP_BUF_OWNER_UNSPECIFIED:
    default:
        return (uint8_t)LP_HWD_SPACE_RAW;
    }
}

uint8_t litenpu_rt_slot_effective_space_id(
    uint32_t slot,
    uint8_t  owner_class,
    bool     layout_onchip)
{
    if (layout_onchip) {
        return (uint8_t)LP_HWD_SPACE_ONCHIP;
    }
    return litenpu_rt_slot_space_id(slot, owner_class);
}

/*
 * Resolve plan tensor `layout_kind` ONCHIP membership per buffer slot.
 * A slot mapped to ONCHIP must be exclusively used by ONCHIP tensors (one shared per-core BRAM
 * arena); mixed ONCHIP + DDR-layout spans in one slot or multiple ONCHIP slots cannot be
 * represented by the runtime's single space-7 binding and are rejected deterministically.
 * Slots touched by CPU/layout steps cannot use the host-pointer-less ONCHIP BO and are kept in
 * their canonical DDR arena space.
 */
static int rt_model_map_layout_slots(
    litenpu_rt_model_t *rt,
    litenpu_rt_slot_t  *slots,
    uint64_t           *onchip_span_end_out,
    lp_load_diag_t     *diag)
{
    uint32_t i;
    uint32_t onchip_slots = 0u;
    uint64_t onchip_span_end = 0ULL;

    for (i = 0u; i < rt->loaded.tensor_count; ++i) {
        lp_tensor_desc_t t;
        bool             is_onchip;
        uint32_t         sp;
        int              rc;

        litenpu_drv_memzero(&t, sizeof(t));
        rc = lp_load_read_tensor(&rt->loaded, i, &t);
        if (rc != LITENPU_OK) {
            rt_diag_reset(diag);
            diag->code = rc;
            return rc;
        }
        if (t.layout_kind == (uint8_t)LP_LAYOUT_TILED_BLOCKED) {
            rt_diag_reset(diag);
            diag->code       = LITENPU_ERR_UNSUPPORTED_OP;
            diag->section_id = LP_SECTION_ID_TENSORS;
            diag->expected   = (uint64_t)LP_LAYOUT_RAW;
            diag->actual     = (uint64_t)t.layout_kind;
            return LITENPU_ERR_UNSUPPORTED_OP;
        }
        if (t.layout_kind > (uint8_t)LP_LAYOUT_ONCHIP) {
            rt_diag_reset(diag);
            diag->code = LITENPU_ERR_BAD_PLAN;
            diag->section_id = LP_SECTION_ID_TENSORS;
            return LITENPU_ERR_BAD_PLAN;
        }
        is_onchip = (t.layout_kind == (uint8_t)LP_LAYOUT_ONCHIP);
        for (sp = 0u; sp < (uint32_t)t.span_count; ++sp) {
            uint32_t slot_idx = (uint32_t)t.spans[sp].buffer_slot;
            if (slot_idx >= rt->slot_count) {
                rt_diag_reset(diag);
                diag->code = LITENPU_ERR_BAD_PLAN;
                diag->section_id = LP_SECTION_ID_TENSORS;
                return LITENPU_ERR_BAD_PLAN;
            }
            if (is_onchip) {
                uint64_t end = (uint64_t)t.spans[sp].byte_offset +
                               (uint64_t)t.spans[sp].byte_len;
                slots[slot_idx].layout_onchip = 1u;
                if (end > onchip_span_end) {
                    onchip_span_end = end;
                }
            } else {
                slots[slot_idx].reserved1 = 1u;
            }
        }
    }

    for (i = 0u; i < rt->slot_count; ++i) {
        if (slots[i].layout_onchip != 0u && slots[i].reserved1 != 0u) {
            rt_diag_reset(diag);
            diag->code       = LITENPU_ERR_UNSUPPORTED_OP;
            diag->section_id = LP_SECTION_ID_EXEC_PLAN;
            diag->expected   = (uint64_t)i;
            diag->actual     = (uint64_t)LP_LAYOUT_ONCHIP;
            return LITENPU_ERR_UNSUPPORTED_OP;
        }
        if (slots[i].layout_onchip != 0u) {
            onchip_slots += 1u;
        }
    }
    if (onchip_slots > 1u) {
        rt_diag_reset(diag);
        diag->code       = LITENPU_ERR_UNSUPPORTED_OP;
        diag->section_id = LP_SECTION_ID_EXEC_PLAN;
        diag->expected   = 1ULL;
        diag->actual     = (uint64_t)onchip_slots;
        return LITENPU_ERR_UNSUPPORTED_OP;
    }
    {
        uint32_t ddr_arena_slots = 0u;
        for (i = 0u; i < rt->slot_count; ++i) {
            if (slots[i].owner_class == (uint8_t)LP_BUF_OWNER_ARENA &&
                slots[i].layout_onchip == 0u) {
                ddr_arena_slots += 1u;
            }
        }
        if (ddr_arena_slots > 1u) {
            rt_diag_reset(diag);
            diag->code       = LITENPU_ERR_UNSUPPORTED_OP;
            diag->section_id = LP_SECTION_ID_EXEC_PLAN;
            diag->expected   = 1ULL;
            diag->actual     = (uint64_t)ddr_arena_slots;
            return LITENPU_ERR_UNSUPPORTED_OP;
        }
    }
    /* ONCHIP layouts are valid only in canonical slot 4; the optional DDR arena
     * sibling slot 6 must be an ARENA slot paired with an ONCHIP slot 4. */
    for (i = 0u; i < rt->slot_count; ++i) {
        if (slots[i].layout_onchip != 0u && i != 4u) {
            rt_diag_reset(diag);
            diag->code       = LITENPU_ERR_UNSUPPORTED_OP;
            diag->section_id = LP_SECTION_ID_EXEC_PLAN;
            diag->expected   = 4ULL;
            diag->actual     = (uint64_t)i;
            return LITENPU_ERR_UNSUPPORTED_OP;
        }
    }
    if (rt->slot_count > 6u) {
        if (slots[6u].owner_class != (uint8_t)LP_BUF_OWNER_ARENA) {
            rt_diag_reset(diag);
            diag->code       = LITENPU_ERR_UNSUPPORTED_OP;
            diag->section_id = LP_SECTION_ID_EXEC_PLAN;
            diag->expected   = (uint64_t)LP_BUF_OWNER_ARENA;
            diag->actual     = (uint64_t)slots[6u].owner_class;
            return LITENPU_ERR_UNSUPPORTED_OP;
        }
        if (slots[4u].layout_onchip == 0u) {
            rt_diag_reset(diag);
            diag->code       = LITENPU_ERR_UNSUPPORTED_OP;
            diag->section_id = LP_SECTION_ID_EXEC_PLAN;
            diag->expected   = (uint64_t)LP_LAYOUT_ONCHIP;
            diag->actual     = (uint64_t)slots[4u].layout_onchip;
            return LITENPU_ERR_UNSUPPORTED_OP;
        }
    }

    /*
     * ONCHIP workspace BOs are device-local (space 7) and have no host pointer,
     * while every non-COMPUTE_HW step executes on the host CPU through slot
     * host pointers. In-place FLATTEN_RESHAPE alias steps are pure view changes
     * and are skipped by the CPU executor, so they do not conflict with ONCHIP.
     *
     * When a plan explicitly commits slot 4 to ONCHIP (hardware descriptors
     * encode SPACE_ONCHIP, OpRecords set LAYER_SPACE_*_ONCHIP, or a 7-slot
     * mixed layout pairs slot 4 ONCHIP with slot 6 DDR arena), any non-pure-HW
     * CPU step touching slot 4 is rejected deterministically (0 HW jobs).
     * Legacy 6-slot plans whose templates still encode SPACE_ARENA retain
     * host-access demotion to canonical DDR arena.
     */
    {
        bool slot4_explicit_onchip_desc = false;

        if (rt->loaded.templates_raw != NULL &&
            (rt->loaded.templates_bytes % (uint32_t)LP_HWD_BYTES) == 0u) {
            uint32_t tcnt = rt->loaded.templates_bytes / (uint32_t)LP_HWD_BYTES;
            uint32_t r;

            for (r = 0u; r < rt->loaded.reloc_count; ++r) {
                lp_reloc_t rel;
                litenpu_drv_memzero(&rel, sizeof(rel));
                if (lp_load_read_reloc(&rt->loaded, r, &rel) != LITENPU_OK) {
                    break;
                }
                if (rel.width == (uint8_t)LP_RELOC_WIDTH_32 &&
                    rel.bo_slot == 4u) {
                    uint32_t di = rel.template_byte_offset / (uint32_t)LP_HWD_BYTES;
                    uint32_t intra = rel.template_byte_offset % (uint32_t)LP_HWD_BYTES;
                    if (di < tcnt) {
                        uint32_t w15 = lp_hwd_load_le32(
                            rt->loaded.templates_raw +
                            ((size_t)di * (size_t)LP_HWD_BYTES) +
                            LP_HWD_FIELD_ADDR_SPACE_CFG_OFFSET);
                        uint8_t sp = 0u;
                        if (lp_reloc_binding_reloc32_space_get(w15, intra, &sp) ==
                                LP_RELOC_BINDING_OK &&
                            sp == (uint8_t)LP_HWD_SPACE_ONCHIP) {
                            slot4_explicit_onchip_desc = true;
                            break;
                        }
                    }
                }
            }
        }

        for (i = 0u; i < rt->loaded.step_count; ++i) {
            lp_step_t      step;
            lp_op_record_t rec;
            bool           has_rec = false;
            bool           step_explicit_onchip = false;
            uint32_t       a;
            int            rc;

            litenpu_drv_memzero(&step, sizeof(step));
            rc = lp_load_read_step(&rt->loaded, i, &step);
            if (rc != LITENPU_OK) {
                rt_diag_reset(diag);
                diag->code = rc;
                return rc;
            }
            if (step.kind == (uint8_t)LP_STEP_COMPUTE_HW ||
                step.kind == (uint8_t)LP_STEP_SYNC_RANGE ||
                step.kind == (uint8_t)LP_STEP_COMPACT_ROWS) {
                continue;
            }
            litenpu_drv_memzero(&rec, sizeof(rec));
            if (lp_decode_step_op_record(&rt->loaded, i, &rec) == LITENPU_OK) {
                has_rec = true;
                if (litenpu_cpu_step_flatten_in_place_identity(
                        &rec, &rt->loaded, &step) != 0) {
                    continue;
                }
                step_explicit_onchip =
                    ((rec.out_dtype &
                      (uint16_t)(LP_LAYER_SPACE_IN_ONCHIP |
                                 LP_LAYER_SPACE_IN2_ONCHIP |
                                 LP_LAYER_SPACE_OUT_ONCHIP)) != 0u);
            }
            (void)has_rec;
            for (a = 0u; a < step.access_count; ++a) {
                lp_access_t acc;
                uint32_t    slot_idx;

                litenpu_drv_memzero(&acc, sizeof(acc));
                rc = lp_load_read_access(&rt->loaded, step.access_offset + a, &acc);
                if (rc != LITENPU_OK) {
                    rt_diag_reset(diag);
                    diag->code = rc;
                    return rc;
                }
                slot_idx = (uint32_t)acc.buffer_slot;
                if (slot_idx >= rt->slot_count) {
                    rt_diag_reset(diag);
                    diag->code       = LITENPU_ERR_BOUNDS;
                    diag->section_id = LP_SECTION_ID_EXEC_PLAN;
                    return LITENPU_ERR_BOUNDS;
                }
                if (slots[slot_idx].owner_class == (uint8_t)LP_BUF_OWNER_WEIGHTS ||
                    slots[slot_idx].owner_class == (uint8_t)LP_BUF_OWNER_CONSTANT) {
                    continue;
                }
                if (slots[slot_idx].layout_onchip != 0u) {
                    if (slot4_explicit_onchip_desc || rt->slot_count > 6u ||
                        step_explicit_onchip) {
                        rt_diag_reset(diag);
                        diag->code       = LITENPU_ERR_UNSUPPORTED_OP;
                        diag->section_id = LP_SECTION_ID_STEPS;
                        diag->step_index = i;
                        diag->expected   = (uint64_t)LP_STEP_COMPUTE_HW;
                        diag->actual     = (uint64_t)step.kind;
                        return LITENPU_ERR_UNSUPPORTED_OP;
                    }
                    slots[slot_idx].layout_onchip = 0u;
                }
            }
        }
    }

    /* Recompute the remaining ONCHIP span after any host-access demotion. */
    onchip_span_end = 0ULL;
    for (i = 0u; i < rt->loaded.tensor_count; ++i) {
        lp_tensor_desc_t t;
        uint32_t         sp;
        int              rc;

        litenpu_drv_memzero(&t, sizeof(t));
        rc = lp_load_read_tensor(&rt->loaded, i, &t);
        if (rc != LITENPU_OK) {
            rt_diag_reset(diag);
            diag->code = rc;
            return rc;
        }
        if (t.layout_kind != (uint8_t)LP_LAYOUT_ONCHIP) {
            continue;
        }
        for (sp = 0u; sp < (uint32_t)t.span_count; ++sp) {
            uint32_t slot_idx = (uint32_t)t.spans[sp].buffer_slot;
            uint64_t end;

            if (slot_idx >= rt->slot_count ||
                slots[slot_idx].layout_onchip == 0u) {
                continue;
            }
            end = (uint64_t)t.spans[sp].byte_offset +
                  (uint64_t)t.spans[sp].byte_len;
            if (end > onchip_span_end) {
                onchip_span_end = end;
            }
        }
    }

    for (i = 0u; i < rt->slot_count; ++i) {
        bool onchip = (slots[i].layout_onchip != 0u);
        slots[i].space_id      = litenpu_rt_slot_effective_space_id(i, slots[i].owner_class, onchip);
        slots[i].layout_onchip = onchip ? 1u : 0u;
        slots[i].reserved1     = 0u;
    }
    if (onchip_span_end_out != NULL) {
        *onchip_span_end_out = onchip_span_end;
    }
    return LITENPU_OK;
}

static bool rt_copy2d_span_bytes(
    const uint8_t *desc,
    uint32_t       tile_m,
    bool           is_in,
    uint64_t      *span_out)
{
    uint32_t sp_cfg = lp_hwd_load_le32(desc + LP_HWD_FIELD_SPATIAL_CFG_OFFSET);
    uint32_t sp_lo  = lp_hwd_get_spatial_cfg_lo16(sp_cfg);
    uint32_t rows   = (sp_lo == 0u) ? ((tile_m == 0u) ? 16u : tile_m) : sp_lo;
    uint32_t k_len  = lp_hwd_load_le32(desc + LP_HWD_FIELD_K_LEN_OFFSET);
    uint32_t stride = lp_hwd_load_le32(
        desc + (is_in ? LP_HWD_FIELD_IN_ROW_STRIDE_OFFSET
                      : LP_HWD_FIELD_OUT_ROW_STRIDE_OFFSET));
    uint64_t row_span = 0ULL;
    uint64_t total = 0ULL;

    if (span_out == NULL || rows == 0u || k_len == 0u) {
        return false;
    }
    if (rows == 1u) {
        *span_out = (uint64_t)k_len;
        return true;
    }
    if (stride == 0u) {
        stride = k_len;
    }
    if (!rt_mul_u64_safe((uint64_t)(rows - 1u), (uint64_t)stride, &row_span) ||
        !rt_add_u64_safe(row_span, (uint64_t)k_len, &total)) {
        return false;
    }
    *span_out = total;
    return true;
}

/*
 * Enforce ADR-0026 / PF1.R runtime ONCHIP & standalone COPY_2D staging
 * contracts at model load time (0 BO allocations / 0 HW jobs on rejection):
 *   - external host IO slots (INPUT/OUTPUT) never bind ONCHIP or tile-blocked;
 *   - slot 4 ONCHIP / slot 6 DDR sibling flags stay strictly single-space;
 *   - standalone pure-HW COPY_2D staging steps have strictly 1 contiguous
 *     row-major descriptor, require HWFeature.POINTWISE, and never touch
 *     STATE_INOUT external ranges;
 *   - templates never emit OP_SET_BASE/width64 on ONCHIP slots, never bind
 *     tile_blocked_in on external INPUT space, and all COPY_2D ONCHIP spans
 *     fit within device `onchip_bytes`.
 */
static int rt_model_validate_onchip_and_copy2d(
    litenpu_rt_model_t       *rt,
    const litenpu_rt_slot_t  *slots,
    lp_load_diag_t           *diag)
{
    bool     slot4_is_onchip = (rt->slot_count > 4u && slots[4u].layout_onchip != 0u);
    uint64_t onchip_cap = rt->caps.onchip_bytes;
    uint32_t tile_m = (rt->caps.tile_m == 0u) ? 16u : (uint32_t)rt->caps.tile_m;
    bool     has_state_inout = false;
    uint64_t state_lo = 0ULL;
    uint64_t state_hi = 0ULL;
    uint32_t tcnt = 0u;
    uint32_t i;

    for (i = 0u; i < rt->num_inputs; ++i) {
        if (rt->inputs[i].direction == (uint8_t)LITENPU_IO_DIR_STATE_INOUT) {
            has_state_inout = true;
            state_lo = (uint64_t)rt->inputs[i].arena_offset;
            state_hi = state_lo + (uint64_t)rt->inputs[i].byte_size;
            break;
        }
    }
    if (!has_state_inout) {
        for (i = 0u; i < rt->num_outputs; ++i) {
            if (rt->outputs[i].direction == (uint8_t)LITENPU_IO_DIR_STATE_INOUT) {
                has_state_inout = true;
                state_lo = (uint64_t)rt->outputs[i].arena_offset;
                state_hi = state_lo + (uint64_t)rt->outputs[i].byte_size;
                break;
            }
        }
    }

    if (rt->loaded.templates_raw != NULL &&
        (rt->loaded.templates_bytes % (uint32_t)LP_HWD_BYTES) == 0u) {
        tcnt = rt->loaded.templates_bytes / (uint32_t)LP_HWD_BYTES;
    }

    /* 1. Per-step OpRecord external IO, single-space slot 4, and standalone COPY_2D checks. */
    for (i = 0u; i < rt->loaded.step_count; ++i) {
        lp_step_t      step;
        lp_op_record_t rec;
        bool           in_oc;
        bool           in2_oc;
        bool           out_oc;
        bool           in_is_ext;
        bool           in2_is_ext;
        bool           out_is_ext;
        bool           im2col_nd;
        bool           is_staging_candidate;
        int            rc;

        litenpu_drv_memzero(&step, sizeof(step));
        rc = lp_load_read_step(&rt->loaded, i, &step);
        if (rc != LITENPU_OK) {
            rt_diag_reset(diag);
            diag->code = rc;
            return rc;
        }
        litenpu_drv_memzero(&rec, sizeof(rec));
        if (lp_decode_step_op_record(&rt->loaded, i, &rec) != LITENPU_OK ||
            rec.op_type == (uint8_t)LP_OP_TYPE_NOP) {
            continue;
        }

        in_oc  = ((rec.out_dtype & (uint16_t)LP_LAYER_SPACE_IN_ONCHIP) != 0u);
        in2_oc = ((rec.out_dtype & (uint16_t)LP_LAYER_SPACE_IN2_ONCHIP) != 0u);
        out_oc = ((rec.out_dtype & (uint16_t)LP_LAYER_SPACE_OUT_ONCHIP) != 0u);
        im2col_nd = ((rec.layer_flags & (uint16_t)LP_LAYER_FLAG_IM2COL_NEEDED) != 0u);

        in_is_ext = ((uint32_t)rec.input_slot < rt->slot_count &&
                     slots[rec.input_slot].owner_class == (uint8_t)LP_BUF_OWNER_INPUT);
        in2_is_ext = (rec.input2_slot != (uint16_t)LP_OP_RECORD_SLOT_NONE &&
                      (uint32_t)rec.input2_slot < rt->slot_count &&
                      slots[rec.input2_slot].owner_class == (uint8_t)LP_BUF_OWNER_INPUT);
        out_is_ext = ((uint32_t)rec.output_slot < rt->slot_count &&
                      slots[rec.output_slot].owner_class == (uint8_t)LP_BUF_OWNER_OUTPUT);

        if (in_is_ext &&
            (in_oc || (rec.layer_flags & (uint16_t)LP_LAYER_FLAG_TILE_BLOCKED_IN) != 0u)) {
            rt_diag_reset(diag);
            diag->code       = LITENPU_ERR_BAD_PLAN;
            diag->section_id = LP_SECTION_ID_STEPS;
            diag->step_index = i;
            return LITENPU_ERR_BAD_PLAN;
        }
        if (in2_is_ext && in2_oc) {
            rt_diag_reset(diag);
            diag->code       = LITENPU_ERR_BAD_PLAN;
            diag->section_id = LP_SECTION_ID_STEPS;
            diag->step_index = i;
            return LITENPU_ERR_BAD_PLAN;
        }
        if (out_is_ext &&
            (out_oc || (rec.layer_flags & (uint16_t)LP_LAYER_FLAG_TILE_BLOCKED_OUT) != 0u)) {
            rt_diag_reset(diag);
            diag->code       = LITENPU_ERR_BAD_PLAN;
            diag->section_id = LP_SECTION_ID_STEPS;
            diag->step_index = i;
            return LITENPU_ERR_BAD_PLAN;
        }

        if ((in_oc && rec.input_slot != 4u) ||
            (in2_oc && rec.input2_slot != (uint16_t)LP_OP_RECORD_SLOT_NONE &&
             rec.input2_slot != 4u) ||
            (out_oc && rec.output_slot != 4u)) {
            rt_diag_reset(diag);
            diag->code       = LITENPU_ERR_BAD_PLAN;
            diag->section_id = LP_SECTION_ID_STEPS;
            diag->step_index = i;
            return LITENPU_ERR_BAD_PLAN;
        }
        if ((in_oc || in2_oc || out_oc) && !slot4_is_onchip) {
            if (onchip_cap == 0ULL) {
                rt_diag_onchip_fail(diag, LITENPU_ERR_ARENA_TOO_SMALL,
                                    (rt->onchip_required_bytes > 0ULL)
                                        ? rt->onchip_required_bytes : 1ULL,
                                    0ULL);
                return LITENPU_ERR_ARENA_TOO_SMALL;
            }
            rt_diag_reset(diag);
            diag->code       = LITENPU_ERR_BAD_PLAN;
            diag->section_id = LP_SECTION_ID_STEPS;
            diag->step_index = i;
            return LITENPU_ERR_BAD_PLAN;
        }
        if (slot4_is_onchip) {
            if ((rec.input_slot == 4u && !in_oc && !im2col_nd) ||
                (rec.input2_slot == 4u && !in2_oc && !im2col_nd) ||
                (rec.output_slot == 4u && !out_oc)) {
                rt_diag_reset(diag);
                diag->code       = LITENPU_ERR_BAD_PLAN;
                diag->section_id = LP_SECTION_ID_STEPS;
                diag->step_index = i;
                return LITENPU_ERR_BAD_PLAN;
            }
        }

        is_staging_candidate =
            (step.kind == (uint8_t)LP_STEP_COMPUTE_HW &&
             step.engine_id == (uint8_t)LP_ENGINE_DMA2D &&
             (rec.op_type == (uint8_t)LP_OP_TYPE_SLICE ||
              rec.op_type == (uint8_t)LP_OP_TYPE_CONCAT) &&
             (rec.layer_flags & (uint16_t)LP_LAYER_FLAG_HW_ACCELERATED) != 0u &&
             (rec.layer_flags & (uint16_t)LP_LAYER_FLAG_FUSED_LUT) == 0u &&
             (in_oc != out_oc) &&
             ((rec.input_slot == 0u && rec.output_slot == 4u) ||
              (rec.input_slot == 4u && rec.output_slot == 5u)) &&
             ((uint64_t)rec.in_h * (uint64_t)rec.in_w ==
              (uint64_t)rec.out_h * (uint64_t)rec.out_w) &&
             rec.in_c == rec.out_c &&
             rec.pads_packed == 0u &&
             rec.param3 == 0u && rec.param4 == 0u);

        if (is_staging_candidate) {
            const uint8_t *desc;
            uint32_t w0, w5, w6, w7, w11, w12, w15;
            uint32_t opcode, op_mode, submode, in_sp, out_sp;
            uint32_t exp_in_sp, exp_out_sp;
            uint32_t sp_lo, rows;
            uint64_t total_bytes = 0ULL;
            bool     is_copy_in = (out_oc && !in_oc);

            if (step.template_size != (uint32_t)LP_HWD_BYTES ||
                rt->loaded.templates_raw == NULL ||
                step.template_offset > rt->loaded.templates_bytes ||
                step.template_size > (rt->loaded.templates_bytes - step.template_offset)) {
                rt_diag_reset(diag);
                diag->code       = LITENPU_ERR_BAD_PLAN;
                diag->section_id = LP_SECTION_ID_STEPS;
                diag->step_index = i;
                diag->expected   = (uint64_t)LP_HWD_BYTES;
                diag->actual     = (uint64_t)step.template_size;
                return LITENPU_ERR_BAD_PLAN;
            }
            desc   = rt->loaded.templates_raw + step.template_offset;
            w0     = lp_hwd_load_le32(desc + LP_HWD_FIELD_FLAGS_OFFSET);
            w5     = lp_hwd_load_le32(desc + LP_HWD_FIELD_IN_ROW_STRIDE_OFFSET);
            w6     = lp_hwd_load_le32(desc + LP_HWD_FIELD_OUT_ROW_STRIDE_OFFSET);
            w7     = lp_hwd_load_le32(desc + LP_HWD_FIELD_K_LEN_OFFSET);
            w11    = lp_hwd_load_le32(desc + LP_HWD_FIELD_SPATIAL_CFG_OFFSET);
            w12    = lp_hwd_load_le32(desc + LP_HWD_FIELD_WINDOW_CFG_OFFSET);
            w15    = lp_hwd_load_le32(desc + LP_HWD_FIELD_ADDR_SPACE_CFG_OFFSET);
            opcode = lp_hwd_get_addr_space_cfg_opcode(w15);
            op_mode = lp_hwd_get_flags_op_mode(w0);
            submode = lp_hwd_get_window_cfg_aux(w12) & 0xFFu;
            in_sp   = lp_hwd_get_addr_space_cfg_in_space(w15);
            out_sp  = lp_hwd_get_addr_space_cfg_out_space(w15);
            exp_in_sp  = is_copy_in ? (uint32_t)LP_HWD_SPACE_INPUT
                                    : (uint32_t)LP_HWD_SPACE_ONCHIP;
            exp_out_sp = is_copy_in ? (uint32_t)LP_HWD_SPACE_ONCHIP
                                    : (uint32_t)LP_HWD_SPACE_OUTPUT;
            if (opcode != (uint32_t)LP_HWD_DESC_OPCODE_TILE ||
                op_mode != (uint32_t)LP_HWD_OP_MODE_DMA_2D_OP ||
                submode != (uint32_t)LP_HWD_DMA_SUBMODE_COPY_2D ||
                in_sp != exp_in_sp || out_sp != exp_out_sp) {
                rt_diag_reset(diag);
                diag->code       = LITENPU_ERR_BAD_PLAN;
                diag->section_id = LP_SECTION_ID_TEMPLATES;
                diag->step_index = i;
                return LITENPU_ERR_BAD_PLAN;
            }
            sp_lo = lp_hwd_get_spatial_cfg_lo16(w11);
            rows  = (sp_lo == 0u) ? tile_m : sp_lo;
            if (rows == 0u || w7 == 0u || w5 != w7 || w6 != w7 ||
                !rt_mul_u64_safe((uint64_t)rows, (uint64_t)w7, &total_bytes)) {
                rt_diag_reset(diag);
                diag->code       = LITENPU_ERR_BAD_PLAN;
                diag->section_id = LP_SECTION_ID_TEMPLATES;
                diag->step_index = i;
                return LITENPU_ERR_BAD_PLAN;
            }
            if ((rt->caps.feature_mask & (uint32_t)LP_HWD_FEAT_POINTWISE) == 0u) {
                rt_diag_reset(diag);
                diag->code       = LITENPU_ERR_HW_CAPS_MISMATCH;
                diag->section_id = LP_SECTION_ID_STEPS;
                diag->step_index = i;
                diag->expected   = (uint64_t)LP_HWD_FEAT_POINTWISE;
                diag->actual     = (uint64_t)rt->caps.feature_mask;
                return LITENPU_ERR_HW_CAPS_MISMATCH;
            }
            if (has_state_inout) {
                uint64_t ext_off = is_copy_in ? (uint64_t)rec.in_arena_off
                                              : (uint64_t)rec.out_arena_off;
                uint64_t ext_end = 0ULL;
                if (!rt_add_u64_safe(ext_off, total_bytes, &ext_end) ||
                    !(ext_end <= state_lo || ext_off >= state_hi)) {
                    rt_diag_reset(diag);
                    diag->code       = LITENPU_ERR_BAD_PLAN;
                    diag->section_id = LP_SECTION_ID_STEPS;
                    diag->step_index = i;
                    return LITENPU_ERR_BAD_PLAN;
                }
            }
        }
    }

    /* 2. Per-descriptor template invariant checks (external INPUT tile-blocked, OP_SET_BASE, ONCHIP cap). */
    for (i = 0u; i < tcnt; ++i) {
        const uint8_t *desc = rt->loaded.templates_raw + ((size_t)i * (size_t)LP_HWD_BYTES);
        uint32_t w15 = lp_hwd_load_le32(desc + LP_HWD_FIELD_ADDR_SPACE_CFG_OFFSET);
        uint32_t opcode = lp_hwd_get_addr_space_cfg_opcode(w15);

        if (opcode == (uint32_t)LP_HWD_DESC_OPCODE_OP_SET_BASE) {
            if (lp_hwd_get_addr_space_cfg_op_space_id(w15) == (uint32_t)LP_HWD_SPACE_ONCHIP) {
                rt_diag_reset(diag);
                diag->code       = LITENPU_ERR_BAD_PACKAGE;
                diag->section_id = LP_SECTION_ID_TEMPLATES;
                diag->tile_index = i;
                return LITENPU_ERR_BAD_PACKAGE;
            }
        } else if (opcode == (uint32_t)LP_HWD_DESC_OPCODE_TILE) {
            uint32_t w8 = lp_hwd_load_le32(desc + LP_HWD_FIELD_QUANT_CFG_OFFSET);
            uint32_t in_sp  = lp_hwd_get_addr_space_cfg_in_space(w15);
            uint32_t out_sp = lp_hwd_get_addr_space_cfg_out_space(w15);
            uint32_t in2_sp = lp_hwd_get_addr_space_cfg_in2_space(w15);

            if (in_sp == (uint32_t)LP_HWD_SPACE_INPUT &&
                lp_hwd_get_quant_cfg_tile_blocked_in(w8) != 0u) {
                rt_diag_reset(diag);
                diag->code       = LITENPU_ERR_BAD_PLAN;
                diag->section_id = LP_SECTION_ID_TEMPLATES;
                diag->tile_index = i;
                return LITENPU_ERR_BAD_PLAN;
            }
            if (in_sp == (uint32_t)LP_HWD_SPACE_ONCHIP ||
                out_sp == (uint32_t)LP_HWD_SPACE_ONCHIP ||
                in2_sp == (uint32_t)LP_HWD_SPACE_ONCHIP) {
                if (onchip_cap == 0ULL) {
                    rt_diag_onchip_fail(diag, LITENPU_ERR_ARENA_TOO_SMALL,
                                        (rt->onchip_required_bytes > 0ULL)
                                            ? rt->onchip_required_bytes : 1ULL,
                                        0ULL);
                    return LITENPU_ERR_ARENA_TOO_SMALL;
                }
                if (!slot4_is_onchip) {
                    rt_diag_reset(diag);
                    diag->code       = LITENPU_ERR_BAD_PLAN;
                    diag->section_id = LP_SECTION_ID_TEMPLATES;
                    diag->tile_index = i;
                    return LITENPU_ERR_BAD_PLAN;
                }
            }
        }
    }

    /* 3. Per-relocation ONCHIP slot/space consistency & COPY_2D ONCHIP bounds. */
    for (i = 0u; i < rt->loaded.reloc_count; ++i) {
        lp_reloc_t rel;
        uint32_t   di;
        uint32_t   intra;
        const uint8_t *desc;
        uint32_t   w15;
        uint8_t    sp = 0u;
        int        rc;

        litenpu_drv_memzero(&rel, sizeof(rel));
        rc = lp_load_read_reloc(&rt->loaded, i, &rel);
        if (rc != LITENPU_OK) {
            rt_diag_reset(diag);
            diag->code = rc;
            return rc;
        }
        if (rel.width != (uint8_t)LP_RELOC_WIDTH_32) {
            if ((uint32_t)rel.bo_slot < rt->slot_count &&
                slots[rel.bo_slot].layout_onchip != 0u) {
                rt_diag_reset(diag);
                diag->code       = LITENPU_ERR_BAD_PACKAGE;
                diag->section_id = LP_SECTION_ID_RELOCS;
                diag->expected   = (uint64_t)LP_RELOC_WIDTH_32;
                diag->actual     = (uint64_t)rel.width;
                return LITENPU_ERR_BAD_PACKAGE;
            }
            continue;
        }
        if (tcnt == 0u) {
            continue;
        }
        di = rel.template_byte_offset / (uint32_t)LP_HWD_BYTES;
        intra = rel.template_byte_offset % (uint32_t)LP_HWD_BYTES;
        if (di >= tcnt) {
            continue;
        }
        desc = rt->loaded.templates_raw + ((size_t)di * (size_t)LP_HWD_BYTES);
        w15  = lp_hwd_load_le32(desc + LP_HWD_FIELD_ADDR_SPACE_CFG_OFFSET);
        if (lp_reloc_binding_reloc32_space_get(w15, intra, &sp) != LP_RELOC_BINDING_OK) {
            continue;
        }
        if (sp == (uint8_t)LP_HWD_SPACE_ONCHIP) {
            uint32_t w0;
            uint32_t w12;
            if (onchip_cap == 0ULL) {
                rt_diag_onchip_fail(diag, LITENPU_ERR_ARENA_TOO_SMALL,
                                    (rt->onchip_required_bytes > 0ULL)
                                        ? rt->onchip_required_bytes : 1ULL,
                                    0ULL);
                return LITENPU_ERR_ARENA_TOO_SMALL;
            }
            if (rel.bo_slot != 4u || !slot4_is_onchip) {
                rt_diag_reset(diag);
                diag->code       = LITENPU_ERR_BAD_PLAN;
                diag->section_id = LP_SECTION_ID_RELOCS;
                diag->tile_index = di;
                diag->expected   = 4ULL;
                diag->actual     = (uint64_t)rel.bo_slot;
                return LITENPU_ERR_BAD_PLAN;
            }
            w0  = lp_hwd_load_le32(desc + LP_HWD_FIELD_FLAGS_OFFSET);
            w12 = lp_hwd_load_le32(desc + LP_HWD_FIELD_WINDOW_CFG_OFFSET);
            if (lp_hwd_get_flags_op_mode(w0) == (uint32_t)LP_HWD_OP_MODE_DMA_2D_OP &&
                (lp_hwd_get_window_cfg_aux(w12) & 0xFFu) == (uint32_t)LP_HWD_DMA_SUBMODE_COPY_2D &&
                (intra == (uint32_t)LP_HWD_FIELD_IN_BASE_OFFSET ||
                 intra == (uint32_t)LP_HWD_FIELD_OUT_BASE_OFFSET)) {
                uint64_t span = 0ULL;
                uint64_t oc_end = 0ULL;
                bool is_in = (intra == (uint32_t)LP_HWD_FIELD_IN_BASE_OFFSET);
                if (!rt_copy2d_span_bytes(desc, tile_m, is_in, &span) ||
                    !rt_add_u64_safe((uint64_t)rel.bo_byte_offset, span, &oc_end)) {
                    rt_diag_reset(diag);
                    diag->code       = LITENPU_ERR_BAD_PLAN;
                    diag->section_id = LP_SECTION_ID_RELOCS;
                    diag->tile_index = di;
                    return LITENPU_ERR_BAD_PLAN;
                }
                if (oc_end > onchip_cap) {
                    rt_diag_onchip_fail(diag, LITENPU_ERR_ARENA_TOO_SMALL,
                                        oc_end, onchip_cap);
                    return LITENPU_ERR_ARENA_TOO_SMALL;
                }
                if (oc_end > rt->onchip_required_bytes) {
                    rt->onchip_required_bytes = oc_end;
                }
            }
        } else if (slot4_is_onchip && rel.bo_slot == 4u &&
                   sp != (uint8_t)LP_HWD_SPACE_ARENA) {
            rt_diag_reset(diag);
            diag->code       = LITENPU_ERR_BAD_PLAN;
            diag->section_id = LP_SECTION_ID_RELOCS;
            diag->tile_index = di;
            diag->expected   = (uint64_t)LP_HWD_SPACE_ONCHIP;
            diag->actual     = (uint64_t)sp;
            return LITENPU_ERR_BAD_PLAN;
        }
    }
    return LITENPU_OK;
}

bool litenpu_rt_owner_is_model_owned(uint8_t owner_class)
{
    return (owner_class == (uint8_t)LP_BUF_OWNER_WEIGHTS ||
            owner_class == (uint8_t)LP_BUF_OWNER_CONSTANT);
}

static litenpu_rt_slot_t *rt_model_slots_mut(litenpu_rt_model_t *rt)
{
    return (rt->slots_dyn != NULL) ? rt->slots_dyn : rt->slots_static;
}

static const litenpu_rt_slot_t *rt_model_slots_const(const litenpu_rt_model_t *rt)
{
    return (rt->slots_dyn != NULL) ? rt->slots_dyn : rt->slots_static;
}

static litenpu_rt_slot_t *rt_ws_slots_mut(litenpu_rt_workspace_t *ws)
{
    return (ws->slots_dyn != NULL) ? ws->slots_dyn : ws->slots_static;
}

static const litenpu_rt_slot_t *rt_ws_slots_const(const litenpu_rt_workspace_t *ws)
{
    return (ws->slots_dyn != NULL) ? ws->slots_dyn : ws->slots_static;
}

/*
 * BO incarnation validation: `litenpu_bo_t.generation` survives metadata zeroing/free/reset
 * and is incremented on every metadata-slot allocation. Workspace-owned slots capture the
 * generation at admission so a reset-reclaimed (and possibly reused) BO can never satisfy
 * a stale workspace lookup/binding/free. Model-owned BOs are immutable for model lifetime.
 */
static bool rt_bo_generation_matches(const litenpu_bo_t *bo, uint32_t expected_gen)
{
    return (bo != NULL && bo->in_use != 0u && expected_gen != 0u &&
            bo->generation == expected_gen);
}

static litenpu_bo_t *rt_ws_slot_bo_live(const litenpu_rt_slot_t *slot)
{
    litenpu_bo_t *bo;

    if (slot == NULL) {
        return NULL;
    }
    bo = slot->bo;
    if (!rt_bo_generation_matches(bo, slot->bo_generation)) {
        return NULL;
    }
    if (bo->space_id != slot->space_id) {
        return NULL;
    }
    return bo;
}

static int rt_workspace_recover_attempt(litenpu_rt_workspace_t *ws);

/*
 * Validate all workspace-owned BOs (slot BOs, mixed-fallback subview parent
 * links and optional extra ONCHIP reservation) without mutating anything.
 * Model-owned BOs are immutable for model lifetime and skipped here.
 */
static bool rt_workspace_owned_bos_valid(const litenpu_rt_workspace_t *ws)
{
    const litenpu_rt_slot_t *slots = rt_ws_slots_const(ws);
    uint32_t                 i;

    if (slots != NULL) {
        for (i = 0u; i < ws->slot_count; ++i) {
            const litenpu_rt_slot_t *slot = &slots[i];
            bool                     expected;
            litenpu_bo_t            *bo;

            if (litenpu_rt_owner_is_model_owned(slot->owner_class)) {
                continue;
            }
            expected = (slot->bo_size_bytes != 0ULL || slot->alloc_bytes != 0ULL);
            if (slot->bo == NULL) {
                if (expected) {
                    return false;
                }
                continue;
            }
            bo = rt_ws_slot_bo_live(slot);
            if (bo == NULL) {
                return false;
            }
            if (bo->size_bytes < slot->bo_size_bytes) {
                return false;
            }
            if (slot->reserved1 != 0u && bo->is_subview != 0u) {
                uint32_t j;
                bool     parent_live = false;

                if (bo->parent == NULL) {
                    return false;
                }
                for (j = 0u; j < ws->slot_count; ++j) {
                    if (j == i ||
                        litenpu_rt_owner_is_model_owned(slots[j].owner_class)) {
                        continue;
                    }
                    if (slots[j].bo == bo->parent &&
                        slots[j].bo->is_subview == 0u &&
                        rt_ws_slot_bo_live(&slots[j]) != NULL) {
                        parent_live = true;
                        break;
                    }
                }
                if (!parent_live) {
                    return false;
                }
            }
        }
    }
    if (ws->onchip_extra_bo != NULL) {
        if (!rt_bo_generation_matches(ws->onchip_extra_bo,
                                      ws->onchip_extra_generation) ||
            ws->onchip_extra_bo->space_id != (uint8_t)LP_HWD_SPACE_ONCHIP) {
            return false;
        }
    }
    return true;
}

static int rt_workspace_stale_error(const litenpu_rt_workspace_t *ws)
{
    if (ws != NULL && ws->diag.code != LITENPU_OK) {
        return ws->diag.code;
    }
    return LITENPU_ERR_INVALID_ARG;
}

static bool rt_workspace_is_stale(const litenpu_rt_workspace_t *ws)
{
    litenpu_rt_workspace_t *mws;
    uint32_t                epoch_before = 0u;

    if (ws == NULL) {
        return false;
    }
    mws = (litenpu_rt_workspace_t *)(uintptr_t)ws;
    if (mws->lifecycle_state == (uint8_t)LITENPU_RT_WS_STATE_INVALIDATED) {
        /* Recoverable state: retry transactional recovery on every use. */
        if (rt_workspace_recover_attempt(mws) == LITENPU_OK) {
            return false;
        }
        mws->lifecycle_state = (uint8_t)LITENPU_RT_WS_STATE_INVALIDATED;
        return true;
    }
    if (mws->dev != NULL) {
        epoch_before = litenpu_dev_bo_epoch_load(mws->dev);
        if (mws->bo_epoch_valid && epoch_before == mws->bo_epoch_seen) {
            return false;
        }
    }
    LITENPU_TEST_RUNTIME_SYNC_INC(litenpu_test_runtime_stale_full_scans);
    if (!rt_workspace_owned_bos_valid(ws)) {
        int rc;
        mws->lifecycle_state = (uint8_t)LITENPU_RT_WS_STATE_INVALIDATED;
        rc = rt_workspace_recover_attempt(mws);
        if (rc == LITENPU_OK) {
            return false;
        }
        mws->lifecycle_state = (uint8_t)LITENPU_RT_WS_STATE_INVALIDATED;
        return true;
    }
    LITENPU_TEST_BO_EPOCH_SNAPSHOT_HOOK(mws->dev, 1u);
    if (mws->dev != NULL) {
        /* Publish the pre-scan snapshot: a bump during the scan forces a rescan next call. */
        mws->bo_epoch_seen = epoch_before;
        mws->bo_epoch_valid = true;
    }
    mws->lifecycle_state = (uint8_t)LITENPU_RT_WS_STATE_READY;
    return false;
}

static litenpu_rt_sync_state_t *rt_ws_sync_mut(const litenpu_rt_workspace_t *ws)
{
    return (ws != NULL) ? ws->sync_state : NULL;
}

static const litenpu_rt_sync_state_t *rt_ws_sync_const(
    const litenpu_rt_workspace_t *ws)
{
    return (ws != NULL) ? ws->sync_state : NULL;
}

static void rt_ws_sync_bump_bind_version(litenpu_rt_sync_state_t *sync)
{
    if (sync == NULL) {
        return;
    }
    sync->bind_version += 1u;
    if (sync->bind_version == 0u) {
        sync->bind_version = 1u;
    }
}

static void rt_ws_sync_bump_mutation_generation(litenpu_rt_sync_state_t *sync)
{
    if (sync == NULL) {
        return;
    }
    sync->mutation_generation += 1u;
    if (sync->mutation_generation == 0u) {
        sync->mutation_generation = 1u;
    }
}

litenpu_rt_sync_state_t *litenpu_rt_workspace_sync_state(
    litenpu_rt_workspace_t *ws)
{
    return rt_ws_sync_mut(ws);
}

const litenpu_rt_sync_state_t *litenpu_rt_workspace_sync_state_const(
    const litenpu_rt_workspace_t *ws)
{
    return rt_ws_sync_const(ws);
}

uint32_t litenpu_rt_workspace_sync_bind_version(
    const litenpu_rt_workspace_t *ws)
{
    const litenpu_rt_sync_state_t *sync = rt_ws_sync_const(ws);
    return (sync != NULL) ? sync->bind_version : 0u;
}

/* Narrow Sync Sidecar Accessors / Mutators (P6.S2 ownership API) ------------------------------- */

uint32_t litenpu_rt_sync_state_bind_version(
    const litenpu_rt_sync_state_t *sync)
{
    return (sync != NULL) ? sync->bind_version : 0u;
}

uint32_t litenpu_rt_sync_state_mutation_generation(
    const litenpu_rt_sync_state_t *sync)
{
    return (sync != NULL) ? sync->mutation_generation : 0u;
}

uint32_t litenpu_rt_sync_state_cache_bind_version(
    const litenpu_rt_sync_state_t *sync)
{
    return (sync != NULL) ? sync->cache_bind_version : 0u;
}

uint32_t litenpu_rt_sync_state_range_used(
    const litenpu_rt_sync_state_t *sync)
{
    return (sync != NULL) ? sync->range_used : 0u;
}

uint32_t litenpu_rt_sync_state_bind_slot_count(
    const litenpu_rt_sync_state_t *sync)
{
    return (sync != NULL) ? sync->bind_slot_count : 0u;
}

bool litenpu_rt_sync_state_bind_valid(
    const litenpu_rt_sync_state_t *sync)
{
    return (sync != NULL) ? sync->bind_valid : false;
}

uint32_t litenpu_rt_sync_state_bind_epoch_seen(
    const litenpu_rt_sync_state_t *sync)
{
    return (sync != NULL) ? sync->bind_epoch_seen : 0u;
}

bool litenpu_rt_sync_state_bind_epoch_valid(
    const litenpu_rt_sync_state_t *sync)
{
    return (sync != NULL) ? sync->bind_epoch_valid : false;
}

const litenpu_bo_t *litenpu_rt_sync_state_slot_bo(
    const litenpu_rt_sync_state_t *sync,
    uint32_t                       slot)
{
    if (sync == NULL || slot >= (uint32_t)LITENPU_RT_MAX_SLOTS) {
        return NULL;
    }
    return sync->slot_bo[slot];
}

uint32_t litenpu_rt_sync_state_slot_generation(
    const litenpu_rt_sync_state_t *sync,
    uint32_t                       slot)
{
    if (sync == NULL || slot >= (uint32_t)LITENPU_RT_MAX_SLOTS) {
        return 0u;
    }
    return sync->slot_generation[slot];
}

const litenpu_sync_cache_entry_t *litenpu_rt_sync_state_cache_entries_const(
    const litenpu_rt_sync_state_t *sync)
{
    return (sync != NULL) ? sync->cache : NULL;
}

const litenpu_sync_cache_range_t *litenpu_rt_sync_state_ranges_const(
    const litenpu_rt_sync_state_t *sync)
{
    return (sync != NULL) ? sync->ranges : NULL;
}

void litenpu_rt_sync_state_cache_prepare(litenpu_rt_sync_state_t *sync)
{
    if (sync == NULL) {
        return;
    }
    if (sync->cache_bind_version != sync->bind_version) {
        litenpu_drv_memzero(sync->cache, sizeof(sync->cache));
        sync->range_used = 0u;
        sync->cache_bind_version = sync->bind_version;
    }
}

bool litenpu_rt_sync_state_cache_reserve(
    litenpu_rt_sync_state_t *sync,
    uint32_t                *entry_index_out,
    uint32_t                *range_start_out)
{
    uint32_t i;
    uint32_t use = 0u;
    bool     found = false;

    if (sync == NULL || entry_index_out == NULL || range_start_out == NULL) {
        return false;
    }
    litenpu_rt_sync_state_cache_prepare(sync);
    for (i = 0u; i < (uint32_t)LITENPU_SYNC_CACHE_ENTRIES; ++i) {
        if (sync->cache[i].valid == 0u) {
            use = i;
            found = true;
            break;
        }
    }
    if (!found) {
        litenpu_drv_memzero(sync->cache, sizeof(sync->cache));
        sync->range_used = 0u;
        use = 0u;
    }
    litenpu_drv_memzero(&sync->cache[use], sizeof(sync->cache[use]));
    *entry_index_out = use;
    *range_start_out = sync->range_used;
    return true;
}

void litenpu_rt_sync_state_cache_entry_store(
    litenpu_rt_sync_state_t          *sync,
    uint32_t                          entry_index,
    const litenpu_sync_cache_entry_t *entry)
{
    if (sync == NULL || entry == NULL ||
        entry_index >= (uint32_t)LITENPU_SYNC_CACHE_ENTRIES) {
        return;
    }
    litenpu_drv_memcpy(&sync->cache[entry_index], entry, sizeof(*entry));
}

void litenpu_rt_sync_state_cache_entry_invalidate(
    litenpu_rt_sync_state_t *sync,
    uint32_t                 entry_index)
{
    if (sync == NULL || entry_index >= (uint32_t)LITENPU_SYNC_CACHE_ENTRIES) {
        return;
    }
    sync->cache[entry_index].valid = 0u;
}

void litenpu_rt_sync_state_range_store(
    litenpu_rt_sync_state_t          *sync,
    uint32_t                          range_index,
    const litenpu_sync_cache_range_t *range)
{
    if (sync == NULL || range == NULL ||
        range_index >= (uint32_t)LITENPU_SYNC_CACHE_RANGES) {
        return;
    }
    litenpu_drv_memcpy(&sync->ranges[range_index], range, sizeof(*range));
}

void litenpu_rt_sync_state_set_range_used(
    litenpu_rt_sync_state_t *sync,
    uint32_t                 range_used)
{
    if (sync == NULL) {
        return;
    }
    sync->range_used = range_used;
}

void litenpu_rt_sync_state_set_bind_valid(
    litenpu_rt_sync_state_t *sync,
    bool                     bind_valid)
{
    if (sync == NULL) {
        return;
    }
    sync->bind_valid = bind_valid;
}

static inline __attribute__((always_inline))
bool rt_workspace_sync_begin_impl(const litenpu_rt_workspace_t *ws)
{
    litenpu_rt_workspace_t  *mws;
    litenpu_rt_sync_state_t *sync;
    const litenpu_rt_slot_t *slots;
    uint32_t                 epoch_before = 0u;
    uint32_t                 i;
    bool                     changed = false;

    LITENPU_TEST_RUNTIME_SYNC_INC(litenpu_test_runtime_workspace_sync_begin_calls);
    if (ws == NULL || !ws->initialized) {
        return false;
    }
    sync = rt_ws_sync_mut(ws);
    if (sync == NULL) {
        return false;
    }
    mws = (litenpu_rt_workspace_t *)(uintptr_t)ws;
    if (rt_workspace_is_stale(ws)) {
        if (sync->bind_valid) {
            sync->bind_valid = false;
            rt_ws_sync_bump_bind_version(sync);
        }
        sync->bind_epoch_valid = false;
        return false;
    }
    if (ws->dev != NULL) {
        epoch_before = litenpu_dev_bo_epoch_load(ws->dev);
    }
    if (sync->bind_valid && sync->bind_epoch_valid &&
        sync->bind_slot_count == ws->slot_count &&
        ws->slot_count <= (uint32_t)LITENPU_RT_MAX_SLOTS &&
        ws->dev != NULL &&
        sync->bind_epoch_seen == epoch_before) {
        return true;
    }
    if (!sync->bind_valid ||
        sync->bind_slot_count != ws->slot_count) {
        changed = true;
    }
    if (ws->slot_count > (uint32_t)LITENPU_RT_MAX_SLOTS) {
        /* Dynamic >16-slot workspace: disable schedule-cache reuse safely. */
        changed = true;
    }
    slots = rt_ws_slots_const(ws);
    for (i = 0u; i < (uint32_t)LITENPU_RT_MAX_SLOTS; ++i) {
        litenpu_bo_t *bo = NULL;
        uint32_t      gen = 0u;

        if (i < ws->slot_count && slots != NULL && ws->model != NULL) {
            const litenpu_rt_slot_t *ms = litenpu_rt_model_get_slot(ws->model, i);
            if (ms != NULL &&
                !litenpu_rt_owner_is_model_owned(ms->owner_class)) {
                const litenpu_rt_slot_t *wss = &slots[i];
                if (wss->bo != NULL) {
                    bo = rt_ws_slot_bo_live(wss);
                    if (bo == NULL) {
                        mws->lifecycle_state =
                            (uint8_t)LITENPU_RT_WS_STATE_INVALIDATED;
                        sync->bind_valid = false;
                        sync->bind_epoch_valid = false;
                        rt_ws_sync_bump_bind_version(sync);
                        return false;
                    }
                    gen = bo->generation;
                }
            }
        }
        if (sync->slot_bo[i] != bo ||
            sync->slot_generation[i] != gen) {
            changed = true;
        }
        sync->slot_bo[i] = bo;
        sync->slot_generation[i] = gen;
    }
    if (changed) {
        rt_ws_sync_bump_bind_version(sync);
    }
    LITENPU_TEST_BO_EPOCH_SNAPSHOT_HOOK(ws->dev, 2u);
    sync->bind_valid = true;
    sync->bind_slot_count = ws->slot_count;
    /* Publish the pre-scan snapshot: a bump during rebuild forces a rebuild next call. */
    sync->bind_epoch_seen = epoch_before;
    sync->bind_epoch_valid = (ws->dev != NULL);
    return true;
}

bool litenpu_rt_workspace_sync_begin(const litenpu_rt_workspace_t *ws)
{
    return rt_workspace_sync_begin_impl(ws);
}

bool litenpu_rt_workspace_sync_begin_cache_view(
    const litenpu_rt_workspace_t *ws,
    litenpu_rt_sync_state_t      *sync_state,
    litenpu_rt_sync_cache_view_t *out)
{
    bool ws_ok = rt_workspace_sync_begin_impl(ws);

    if (out == NULL) {
        return ws_ok;
    }
    if (sync_state == NULL) {
        out->entries = NULL;
        out->ranges = NULL;
        out->bind_version = 0u;
        return ws_ok;
    }
    if (sync_state->cache_bind_version != sync_state->bind_version) {
        litenpu_drv_memzero(sync_state->cache, sizeof(sync_state->cache));
        sync_state->range_used = 0u;
        sync_state->cache_bind_version = sync_state->bind_version;
    }
    out->entries = sync_state->cache;
    out->ranges = sync_state->ranges;
    out->bind_version = sync_state->bind_version;
    return ws_ok;
}

litenpu_bo_t *litenpu_rt_workspace_slot_bo_checked(
    const litenpu_rt_workspace_t *ws,
    uint32_t                      slot)
{
    const litenpu_rt_slot_t *slots;

    if (ws == NULL || !ws->initialized || ws->model == NULL ||
        slot >= ws->slot_count) {
        return NULL;
    }
    slots = rt_ws_slots_const(ws);
    if (slots == NULL) {
        return NULL;
    }
    return rt_ws_slot_bo_live(&slots[slot]);
}

/* IO Record Conversion -------------------------------------------------------------------------- */

static void rt_io_info_from_v6(
    const litenpu_v6_io_record_t *rec,
    litenpu_io_info_t            *out)
{
    uint32_t i;

    litenpu_drv_memzero(out, sizeof(*out));
    out->direction        = rec->direction;
    out->dtype            = rec->dtype;
    out->zp               = rec->zp;
    out->ndim             = rec->ndim;
    out->arena_offset     = rec->arena_offset;
    out->byte_size        = rec->byte_size;
    out->row_stride_bytes = rec->row_stride_bytes;
    out->scale            = rec->scale;
    for (i = 0u; i < 4u; ++i) {
        out->shape[i] = rec->shape[i];
    }
    for (i = 0u; i < 24u && rec->name[i] != '\0'; ++i) {
        out->name[i] = rec->name[i];
    }
    out->name[24]          = '\0';
    out->layout            = rec->layout;
    out->prepack_kind      = rec->prepack_kind;
    out->prepack_pad_value = rec->prepack_pad_value;
}

/*
 * Resolve the input-side (slot 0) or output-side (slot 5) tensor name for a
 * `LP_IO_DIR_STATE_INOUT` record via the ADR-0018 §2 shared-offset `IN=OUT`
 * mapping rule so `rt->inputs[]` and `rt->outputs[]` carry their distinct
 * ONNX tensor names (e.g. `state_in` vs `state_out`) for named context IO
 * binding while falling back to `rec->name` when no distinct plan name exists.
 */
static void rt_resolve_state_io_tensor_name(
    const lp_loaded_package_t    *loaded,
    const litenpu_v6_io_record_t *rec,
    bool                          is_output,
    char                         *name_buf,
    size_t                        name_cap)
{
    uint16_t want_slot;
    uint8_t  want_owner;
    uint32_t i;
    uint32_t matches = 0u;
    uint32_t matched_name_ref = (uint32_t)LP_NAME_REF_NONE;
    uint32_t off = 0u;

    if (loaded == NULL || rec == NULL || name_buf == NULL || name_cap < 2u ||
        loaded->tensors_raw == NULL || loaded->names_raw == NULL ||
        loaded->plan.name_count == 0u) {
        return;
    }
    want_slot  = is_output ? 5u : 0u;
    want_owner = is_output ? (uint8_t)LP_BUF_OWNER_OUTPUT
                           : (uint8_t)LP_BUF_OWNER_INPUT;
    for (i = 0u; i < loaded->tensor_count; ++i) {
        lp_tensor_desc_t td;
        lp_buffer_slot_t buf;

        litenpu_drv_memzero(&td, sizeof(td));
        if (lp_load_read_tensor(loaded, i, &td) != LITENPU_OK) {
            return;
        }
        if (td.dtype != rec->dtype || td.span_count != 1u) {
            continue;
        }
        if (td.spans[0].buffer_slot != want_slot ||
            td.spans[0].byte_offset != rec->arena_offset ||
            td.spans[0].byte_len != rec->byte_size) {
            continue;
        }
        litenpu_drv_memzero(&buf, sizeof(buf));
        if ((uint32_t)td.spans[0].buffer_slot >= loaded->buffer_count ||
            lp_load_read_buffer(loaded, (uint32_t)td.spans[0].buffer_slot,
                                &buf) != LITENPU_OK ||
            buf.owner_class != want_owner) {
            continue;
        }
        matches += 1u;
        matched_name_ref = (uint32_t)td.name_ref;
    }
    if (matches != 1u ||
        matched_name_ref == (uint32_t)LP_NAME_REF_NONE ||
        matched_name_ref >= loaded->plan.name_count) {
        return;
    }
    for (i = 0u; i <= matched_name_ref; ++i) {
        uint32_t len;

        if (off > loaded->names_bytes ||
            (loaded->names_bytes - off) < 4u) {
            return;
        }
        len = (uint32_t)loaded->names_raw[off] |
              ((uint32_t)loaded->names_raw[off + 1u] << 8) |
              ((uint32_t)loaded->names_raw[off + 2u] << 16) |
              ((uint32_t)loaded->names_raw[off + 3u] << 24);
        off += 4u;
        if (len > (loaded->names_bytes - off)) {
            return;
        }
        if (i == matched_name_ref) {
            if (len > 0u) {
                size_t copy_len = ((size_t)len < (name_cap - 1u))
                    ? (size_t)len
                    : (name_cap - 1u);
                litenpu_drv_memzero(name_buf, name_cap);
                litenpu_drv_memcpy(name_buf, loaded->names_raw + off, copy_len);
                name_buf[copy_len] = '\0';
            }
            return;
        }
        off += len;
    }
}

/* Runtime Model Lifecycle ----------------------------------------------------------------------- */

void litenpu_rt_model_cfg_init_default(litenpu_rt_model_cfg_t *cfg)
{
    if (cfg == NULL) {
        return;
    }
    litenpu_drv_memzero(cfg, sizeof(*cfg));
    cfg->preferred_core = LITENPU_CORE_ANY;
    cfg->copy_pkg_blob  = false;
}

static void rt_model_release_resources(litenpu_rt_model_t *rt)
{
    litenpu_device_t *dev = rt->dev;
    litenpu_rt_slot_t *slots;
    uint32_t i;

    litenpu_plan_cache_release(rt);
    if (rt->shared_templates_pool_slot >= 0 && dev != NULL &&
        dev->pool != NULL) {
        litenpu_pool_release(dev->pool, LITENPU_POOL_MODEL_TEMPLATES,
                             rt->shared_templates_pool_slot);
    }
    rt->shared_templates = NULL;
    rt->shared_templates_bytes = 0u;
    rt->shared_templates_pool_slot = -1;
    slots = rt_model_slots_mut(rt);
    if (dev != NULL && slots != NULL && rt->slot_count > 0u) {
        for (i = 0u; i < rt->slot_count; ++i) {
            if (slots[i].bo != NULL) {
                if ((slots[i].reserved2 & LITENPU_RT_SLOT_FLAG_BORROWED_BO) == 0u) {
                    (void)litenpu_bo_free(dev, slots[i].bo);
                }
                slots[i].bo = NULL;
                slots[i].reserved2 &= (uint16_t)(~LITENPU_RT_SLOT_FLAG_BORROWED_BO);
            }
        }
    }
    if (dev != NULL && dev->hooks.host_free != NULL) {
        if (rt->io_heap_allocated) {
            if (rt->inputs != NULL) {
                dev->hooks.host_free(dev->hooks.user_ctx, rt->inputs);
            }
            if (rt->outputs != NULL) {
                dev->hooks.host_free(dev->hooks.user_ctx, rt->outputs);
            }
        }
        if (rt->slots_heap_allocated && rt->slots_dyn != NULL) {
            dev->hooks.host_free(dev->hooks.user_ctx, rt->slots_dyn);
        }
        if (rt->owned_blob != NULL) {
            dev->hooks.host_free(dev->hooks.user_ctx, rt->owned_blob);
        }
    }
}

static void rt_model_cleanup(litenpu_rt_model_t *rt, bool keep_diag)
{
    lp_load_diag_t saved_diag;

    litenpu_drv_memzero(&saved_diag, sizeof(saved_diag));
    if (rt == NULL) {
        return;
    }
    if (keep_diag) {
        saved_diag = rt->load_diag;
    }
    rt_model_release_resources(rt);
    litenpu_drv_memzero(rt, sizeof(*rt));
    if (keep_diag) {
        rt->load_diag = saved_diag;
    }
}

static void rt_model_free_slot_bos(litenpu_rt_model_t *rt, litenpu_rt_slot_t *slots)
{
    uint32_t i;

    for (i = 0u; i < rt->slot_count; ++i) {
        if (slots[i].bo != NULL) {
            if ((slots[i].reserved2 & LITENPU_RT_SLOT_FLAG_BORROWED_BO) == 0u) {
                (void)litenpu_bo_free(rt->dev, slots[i].bo);
            }
            slots[i].bo = NULL;
            slots[i].reserved2 &= (uint16_t)(~LITENPU_RT_SLOT_FLAG_BORROWED_BO);
        }
    }
}

static bool rt_bytes_equal(const uint8_t *a, const uint8_t *b, uint64_t len)
{
    uint64_t i;
    if (len == 0ULL) {
        return true;
    }
    if (a == NULL || b == NULL) {
        return false;
    }
    for (i = 0ULL; i < len; ++i) {
        if (a[i] != b[i]) {
            return false;
        }
    }
    return true;
}

static bool rt_model_plan_is_pure_hw_no_params_reloc(
    const lp_loaded_package_t *pkg)
{
    uint32_t i;

    if (pkg == NULL || pkg->step_count == 0u) {
        return false;
    }
    for (i = 0u; i < pkg->step_count; ++i) {
        lp_step_t step;
        litenpu_drv_memzero(&step, sizeof(step));
        if (lp_load_read_step(pkg, i, &step) != LITENPU_OK ||
            step.kind != (uint8_t)LP_STEP_COMPUTE_HW) {
            return false;
        }
    }
    for (i = 0u; i < pkg->reloc_count; ++i) {
        lp_reloc_t rel;
        litenpu_drv_memzero(&rel, sizeof(rel));
        if (lp_load_read_reloc(pkg, i, &rel) != LITENPU_OK ||
            rel.bo_slot == 3u) {
            return false;
        }
    }
    return true;
}

static bool rt_model_can_borrow_slot(
    const litenpu_rt_model_t *rt,
    const litenpu_rt_model_t *donor,
    uint32_t                  slot_idx,
    uint64_t                  bo_size_bytes,
    litenpu_bo_t            **bo_out)
{
    const litenpu_rt_slot_t *donor_slot;
    uint64_t rt_off = 0ULL;
    uint64_t rt_len = 0ULL;
    uint64_t donor_off = 0ULL;
    uint64_t donor_len = 0ULL;

    if (rt == NULL || donor == NULL || bo_out == NULL ||
        !donor->initialized || donor->dev != rt->dev ||
        (slot_idx != 1u && slot_idx != 2u) || bo_size_bytes == 0ULL) {
        return false;
    }
    donor_slot = litenpu_rt_model_get_slot(donor, slot_idx);
    if (donor_slot == NULL || donor_slot->bo == NULL ||
        donor_slot->bo_size_bytes != bo_size_bytes ||
        donor_slot->space_id !=
            litenpu_rt_slot_space_id(slot_idx, donor_slot->owner_class)) {
        return false;
    }
    if (slot_idx == 1u) {
        rt_off    = (uint64_t)rt->constants_meta.weights_offset;
        rt_len    = (uint64_t)rt->constants_meta.weights_size;
        donor_off = (uint64_t)donor->constants_meta.weights_offset;
        donor_len = (uint64_t)donor->constants_meta.weights_size;
    } else {
        rt_off    = (uint64_t)rt->constants_meta.epilogue_offset;
        rt_len    = (uint64_t)rt->constants_meta.epilogue_size;
        donor_off = (uint64_t)donor->constants_meta.epilogue_offset;
        donor_len = (uint64_t)donor->constants_meta.epilogue_size;
    }
    if (rt_len != donor_len) {
        return false;
    }
    if (rt_len > 0ULL) {
        if (rt->loaded.constants_raw == NULL ||
            donor->loaded.constants_raw == NULL ||
            rt_off > (uint64_t)rt->loaded.constants_bytes ||
            rt_len > ((uint64_t)rt->loaded.constants_bytes - rt_off) ||
            donor_off > (uint64_t)donor->loaded.constants_bytes ||
            donor_len > ((uint64_t)donor->loaded.constants_bytes - donor_off)) {
            return false;
        }
        if (!rt_bytes_equal(rt->loaded.constants_raw + (uint32_t)rt_off,
                            donor->loaded.constants_raw + (uint32_t)donor_off,
                            rt_len)) {
            return false;
        }
    }
    *bo_out = donor_slot->bo;
    return true;
}

static int rt_model_setup_slots(
    litenpu_rt_model_t           *rt,
    const litenpu_rt_model_cfg_t *eff_cfg)
{
    lp_load_diag_t diag;
    litenpu_device_info_t dinfo;
    litenpu_rt_slot_t *slots;
    lp_buffer_slot_t b;
    uint64_t required = 0ULL;
    uint32_t count;
    uint32_t i;
    bool omit_slot3;
    bool any_omitted_or_borrowed = false;
    const litenpu_rt_model_t *donor;
    int rc;

    omit_slot3 = (eff_cfg != NULL && eff_cfg->omit_device_params_bo &&
                  rt_model_plan_is_pure_hw_no_params_reloc(&rt->loaded));
    donor = (eff_cfg != NULL) ? eff_cfg->shared_weights_donor : NULL;

    diag = rt->load_diag;
    count = rt->loaded.buffer_count;
    if (count > (uint32_t)LP_MAX_BUFFERS) {
        rt_diag_admission_fail(&diag, LITENPU_ERR_BAD_PLAN,
                               (uint64_t)LP_MAX_BUFFERS, (uint64_t)count);
        rt->load_diag = diag;
        return LITENPU_ERR_BAD_PLAN;
    }
    if (count <= LITENPU_RT_MAX_SLOTS) {
        slots = rt->slots_static;
        litenpu_drv_memzero(slots, (size_t)LITENPU_RT_MAX_SLOTS * sizeof(*slots));
    } else if (rt->dev->hooks.host_alloc != NULL &&
               rt->dev->hooks.host_free != NULL) {
        uint64_t bytes64 = 0ULL;
        size_t bytes;
        void *mem;
        if (!rt_mul_u64_safe((uint64_t)count, (uint64_t)sizeof(*slots), &bytes64)) {
            rt_diag_admission_fail(&diag, LITENPU_ERR_NO_MEM, bytes64, 0ULL);
            rt->load_diag = diag;
            return LITENPU_ERR_NO_MEM;
        }
        rc = rt_size_from_u64(bytes64, &bytes);
        if (rc != LITENPU_OK) {
            rt_diag_admission_fail(&diag, rc, bytes64, 0ULL);
            rt->load_diag = diag;
            return rc;
        }
        mem = rt->dev->hooks.host_alloc(rt->dev->hooks.user_ctx, bytes, 64u);
        if (mem == NULL) {
            rt_diag_admission_fail(&diag, LITENPU_ERR_NO_MEM, bytes64, 0ULL);
            rt->load_diag = diag;
            return LITENPU_ERR_NO_MEM;
        }
        rt->slots_dyn = (litenpu_rt_slot_t *)mem;
        rt->slots_heap_allocated = true;
        slots = rt->slots_dyn;
        litenpu_drv_memzero(slots, bytes);
    } else {
        rt_diag_reset(&diag);
        diag.code     = LITENPU_ERR_POOL_EXHAUSTED;
        diag.section_id = LP_SECTION_ID_BUFFERS;
        diag.expected = (uint64_t)LITENPU_RT_MAX_SLOTS;
        diag.actual   = (uint64_t)count;
        rt->load_diag = diag;
        return LITENPU_ERR_POOL_EXHAUSTED;
    }
    rt->slot_count = count;

    for (i = 0u; i < count; ++i) {
        litenpu_rt_slot_t *slot = &slots[i];
        uint64_t per_copy;
        uint64_t total;
        uint64_t aligned;

        litenpu_drv_memzero(&b, sizeof(b));
        rc = lp_load_read_buffer(&rt->loaded, i, &b);
        if (rc != LITENPU_OK) {
            rt_diag_reset(&diag);
            diag.code = rc;
            rt->load_diag = diag;
            return rc;
        }
        slot->slot            = (uint16_t)i;
        slot->owner_class     = b.owner_class;
        slot->space_id        = litenpu_rt_slot_space_id(i, b.owner_class);
        slot->layout_onchip   = 0u;
        slot->reserved1       = 0u;
        slot->reserved2       = 0u;
        slot->copies          = b.copies;
        slot->plan_size_bytes = b.size;
        slot->size_bytes      = b.size;
        slot->bo_size_bytes   = 0ULL;
        slot->alloc_bytes     = 0ULL;
        slot->bo              = NULL;

        if (!litenpu_rt_owner_is_model_owned(b.owner_class)) {
            continue;
        }
        if (i == 3u && omit_slot3) {
            slot->size_bytes = 0ULL;
            any_omitted_or_borrowed = true;
            continue;
        }
        per_copy = b.size;
        if (i == 1u && (uint64_t)rt->constants_meta.weights_size > per_copy) {
            per_copy = (uint64_t)rt->constants_meta.weights_size;
        }
        if (i == 2u && (uint64_t)rt->constants_meta.epilogue_size > per_copy) {
            per_copy = (uint64_t)rt->constants_meta.epilogue_size;
        }
        if (i == 3u && (uint64_t)rt->loaded.constants_bytes > per_copy) {
            per_copy = (uint64_t)rt->loaded.constants_bytes;
        }
        slot->size_bytes = per_copy;
        if (per_copy == 0ULL) {
            continue;
        }
        if (!rt_mul_u64_safe(per_copy, (uint64_t)b.copies, &total)) {
            rt_diag_reset(&diag);
            diag.code = LITENPU_ERR_NO_MEM;
            diag.section_id = LP_SECTION_ID_BUFFERS;
            diag.expected = UINT64_MAX;
            diag.actual = per_copy;
            rt->load_diag = diag;
            return LITENPU_ERR_NO_MEM;
        }
        if (!rt_pad64_safe(total, &aligned)) {
            rt_diag_reset(&diag);
            diag.code = LITENPU_ERR_NO_MEM;
            diag.section_id = LP_SECTION_ID_BUFFERS;
            diag.required_bytes = total;
            rt->load_diag = diag;
            return LITENPU_ERR_NO_MEM;
        }
        if (donor != NULL && (i == 1u || i == 2u)) {
            litenpu_bo_t *borrowed_bo = NULL;
            if (rt_model_can_borrow_slot(rt, donor, i, total, &borrowed_bo)) {
                slot->bo_size_bytes = total;
                slot->alloc_bytes   = 0ULL;
                slot->bo            = borrowed_bo;
                slot->reserved2    |= LITENPU_RT_SLOT_FLAG_BORROWED_BO;
                any_omitted_or_borrowed = true;
                continue;
            }
        }
        slot->bo_size_bytes = total;
        slot->alloc_bytes   = aligned;
        if (!rt_add_u64_safe(required, aligned, &required)) {
            rt_diag_admission_fail(&diag, LITENPU_ERR_NO_MEM, UINT64_MAX, 0ULL);
            rt->load_diag = diag;
            return LITENPU_ERR_NO_MEM;
        }
    }
    {
        uint64_t onchip_span_end = 0ULL;
        rc = rt_model_map_layout_slots(rt, slots, &onchip_span_end, &diag);
        if (rc != LITENPU_OK) {
            rt->load_diag = diag;
            return rc;
        }
        if (onchip_span_end > rt->onchip_required_bytes) {
            rt->onchip_required_bytes = onchip_span_end;
        }
        rc = rt_model_validate_onchip_and_copy2d(rt, slots, &diag);
        if (rc != LITENPU_OK) {
            rt->load_diag = diag;
            return rc;
        }
        for (i = 0u; i < count; ++i) {
            if (litenpu_rt_owner_is_model_owned(slots[i].owner_class) &&
                slots[i].layout_onchip != 0u && slots[i].bo_size_bytes > 0ULL) {
                rt_diag_reset(&diag);
                diag.code       = LITENPU_ERR_UNSUPPORTED_OP;
                diag.section_id = LP_SECTION_ID_BUFFERS;
                diag.field_offset = i;
                rt->load_diag = diag;
                return LITENPU_ERR_UNSUPPORTED_OP;
            }
        }
    }
    rt->model_bo_required_bytes = required;
    rt->load_diag = diag;

    /*
     * Serialize the complete device-memory transaction: admission check, all
     * model-owned BO allocations/copies/syncs, and rollback on failure. Host
     * allocations above happen before acquiring the admission lock and host
     * cleanup happens after it is released.
     */
    litenpu_dev_admission_lock(rt->dev);
    litenpu_drv_memzero(&dinfo, sizeof(dinfo));
    rc = litenpu_get_device_info(rt->dev, &dinfo);
    if (rc != LITENPU_OK) {
        rt_diag_reset(&diag);
        diag.code = rc;
        rt->load_diag = diag;
        litenpu_dev_admission_unlock(rt->dev);
        return rc;
    }
    rt->load_available_bytes = dinfo.mem_free_bytes;
    /*
     * Admission contract: `lp_pkg_check_admission()` checks the raw un-omitted,
     * un-borrowed `pkg->model_resident_bytes` sum. When `omit_device_params_bo`
     * or `shared_weights_donor` reduced the actual new device allocation
     * (`any_omitted_or_borrowed`), skip that raw sum and enforce the exact
     * effective checks (`onchip_required_bytes`, `required <= mem_total_bytes`,
     * and `required <= mem_free_bytes`) immediately below.
     */
    if (!any_omitted_or_borrowed) {
        rc = lp_pkg_check_admission(&rt->loaded,
                                    dinfo.mem_total_bytes,
                                    dinfo.mem_free_bytes,
                                    rt->caps.onchip_bytes,
                                    &diag);
        if (rc != LITENPU_OK) {
            rt->load_diag = diag;
            litenpu_dev_admission_unlock(rt->dev);
            return rc;
        }
    }
    if (rt->onchip_required_bytes > rt->caps.onchip_bytes) {
        rt_diag_onchip_fail(&diag, LITENPU_ERR_ARENA_TOO_SMALL,
                            rt->onchip_required_bytes, rt->caps.onchip_bytes);
        rt->load_diag = diag;
        litenpu_dev_admission_unlock(rt->dev);
        return LITENPU_ERR_ARENA_TOO_SMALL;
    }
    if (required == 0ULL) {
        rt->load_diag = diag;
        litenpu_dev_admission_unlock(rt->dev);
        return LITENPU_OK;
    }
    if (required > dinfo.mem_total_bytes) {
        rt_diag_admission_fail(&diag, LITENPU_ERR_NO_MEM, required, dinfo.mem_total_bytes);
        rt->load_diag = diag;
        litenpu_dev_admission_unlock(rt->dev);
        return LITENPU_ERR_NO_MEM;
    }
    if (required > dinfo.mem_free_bytes) {
        rt_diag_admission_fail(&diag, LITENPU_ERR_NO_MEM, required, dinfo.mem_free_bytes);
        rt->load_diag = diag;
        litenpu_dev_admission_unlock(rt->dev);
        return LITENPU_ERR_NO_MEM;
    }

    for (i = 0u; i < count; ++i) {
        litenpu_rt_slot_t *slot = &slots[i];
        uint64_t data_off = 0ULL;
        uint64_t data_len = 0ULL;
        size_t bo_size;
        uint8_t *host;

        if (!litenpu_rt_owner_is_model_owned(slot->owner_class) ||
            slot->bo_size_bytes == 0ULL ||
            (slot->reserved2 & LITENPU_RT_SLOT_FLAG_BORROWED_BO) != 0u) {
            continue;
        }
        rc = litenpu_bo_alloc(rt->dev,
                              (litenpu_bo_partition_t)slot->space_id,
                              slot->bo_size_bytes,
                              &slot->bo);
        if (rc != LITENPU_OK) {
            litenpu_drv_memzero(&dinfo, sizeof(dinfo));
            rt_diag_admission_fail(&diag, rc, required,
                                   (litenpu_get_device_info(rt->dev, &dinfo) == LITENPU_OK)
                                       ? dinfo.mem_free_bytes
                                       : 0ULL);
            goto fail_slots;
        }
        host = (uint8_t *)slot->bo->host_ptr;
        if (host == NULL) {
            rt_diag_reset(&diag);
            diag.code = LITENPU_ERR_BACKEND;
            diag.section_id = LP_SECTION_ID_BUFFERS;
            diag.field_offset = i;
            rc = LITENPU_ERR_BACKEND;
            goto fail_slots;
        }
        rc = rt_size_from_u64(slot->bo_size_bytes, &bo_size);
        if (rc != LITENPU_OK) {
            rt_diag_reset(&diag);
            diag.code = rc;
            goto fail_slots;
        }
        litenpu_drv_memzero(host, bo_size);

        if (i == 1u) {
            data_off = (uint64_t)rt->constants_meta.weights_offset;
            data_len = (uint64_t)rt->constants_meta.weights_size;
        } else if (i == 2u) {
            data_off = (uint64_t)rt->constants_meta.epilogue_offset;
            data_len = (uint64_t)rt->constants_meta.epilogue_size;
        } else if (i == 3u) {
            data_off = 0ULL;
            data_len = (uint64_t)rt->loaded.constants_bytes;
        }
        if (data_len > 0ULL) {
            size_t copy_bytes;
            if (rt->loaded.constants_raw == NULL ||
                data_off > (uint64_t)rt->loaded.constants_bytes ||
                data_len > ((uint64_t)rt->loaded.constants_bytes - data_off)) {
                rt_diag_reset(&diag);
                diag.code = LITENPU_ERR_BAD_PACKAGE;
                diag.section_id = LP_SECTION_ID_CONSTANTS;
                rc = LITENPU_ERR_BAD_PACKAGE;
                goto fail_slots;
            }
            if (data_len > slot->bo_size_bytes) {
                data_len = slot->bo_size_bytes;
            }
            rc = rt_size_from_u64(data_len, &copy_bytes);
            if (rc != LITENPU_OK) {
                rt_diag_reset(&diag);
                diag.code = rc;
                goto fail_slots;
            }
            litenpu_drv_memcpy(host,
                               rt->loaded.constants_raw + (uint32_t)data_off,
                               copy_bytes);
        }
        rc = litenpu_bo_sync(rt->dev, slot->bo, LITENPU_SYNC_TO_DEV);
        if (rc != LITENPU_OK) {
            rt_diag_reset(&diag);
            diag.code = rc;
            diag.section_id = LP_SECTION_ID_BUFFERS;
            diag.field_offset = i;
            goto fail_slots;
        }
    }
    rt->load_diag = diag;
    litenpu_dev_admission_unlock(rt->dev);
    return LITENPU_OK;

fail_slots:
    rt_model_free_slot_bos(rt, slots);
    rt->load_diag = diag;
    litenpu_dev_admission_unlock(rt->dev);
    return rc;
}

int litenpu_rt_model_init(
    litenpu_rt_model_t           *rt,
    litenpu_device_t             *dev,
    const void                   *pkg_blob,
    size_t                        pkg_bytes,
    const litenpu_rt_model_cfg_t *cfg)
{
    litenpu_rt_model_cfg_t eff_cfg;
    lp_loaded_package_t loaded;
    litenpu_v6_constants_header_t cmeta;
    lp_load_diag_t diag;
    litenpu_core_caps_t caps;
    litenpu_v6_io_record_t rec;
    uint32_t core_id = 0u;
    uint32_t io_cnt;
    uint32_t n_in = 0u;
    uint32_t n_out = 0u;
    uint32_t i;
    int rc;

    if (rt == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    litenpu_drv_memzero(rt, sizeof(*rt));
    rt->plan_cache_pool_slot = -1;
    rt->shared_templates_pool_slot = -1;
    if (dev == NULL || pkg_blob == NULL) {
        rt->load_diag.code = LITENPU_ERR_NULL_PTR;
        return LITENPU_ERR_NULL_PTR;
    }
    rt->dev = dev;
    rt->load_diag.code = LITENPU_OK;

#if defined(__SIZEOF_SIZE_T__) && (__SIZEOF_SIZE_T__ > 4)
    if (pkg_bytes > (size_t)0xFFFFFFFFu) {
        rt->load_diag.code = LITENPU_ERR_BOUNDS;
        return LITENPU_ERR_BOUNDS;
    }
#endif
    rt_diag_reset(&diag);
    litenpu_drv_memzero(&loaded, sizeof(loaded));
    litenpu_drv_memzero(&cmeta, sizeof(cmeta));
    litenpu_drv_memzero(&caps, sizeof(caps));

    if (cfg != NULL) {
        litenpu_drv_memcpy(&eff_cfg, cfg, sizeof(eff_cfg));
    } else {
        litenpu_rt_model_cfg_init_default(&eff_cfg);
        eff_cfg.copy_pkg_blob = (dev->hooks.host_alloc != NULL);
    }
    rt->preferred_core = eff_cfg.preferred_core;

    rc = litenpu_drv_v6_validate_for_device(
        dev, pkg_blob, pkg_bytes, eff_cfg.preferred_core,
        &loaded, &caps, &core_id, &diag);
    if (rc != LITENPU_OK) {
        if (diag.code == LITENPU_OK) {
            diag.code = rc;
        }
        rt->load_diag = diag;
        return rc;
    }
    if (eff_cfg.copy_pkg_blob &&
        (dev->hooks.host_alloc == NULL || dev->hooks.host_free == NULL)) {
        rt_diag_reset(&diag);
        diag.code = LITENPU_ERR_NO_MEM;
        diag.required_bytes = (uint64_t)pkg_bytes;
        rt->load_diag = diag;
        return LITENPU_ERR_NO_MEM;
    }

    rc = litenpu_v6_parse_constants_header(&loaded, &cmeta);
    if (rc != LITENPU_OK) {
        rt_diag_reset(&diag);
        diag.code = rc;
        rt->load_diag = diag;
        goto fail_cleanup;
    }
    io_cnt = cmeta.io_records_size / LITENPU_V6_IO_RECORD_BYTES;
    /* Size the IO arrays from the validator-checked plan counts, then unpack
     * every V6IoRecord exactly once while filling them. */
    n_in  = loaded.plan.num_inputs;
    n_out = loaded.plan.num_outputs;

    if (eff_cfg.copy_pkg_blob) {
        void *copy = dev->hooks.host_alloc(dev->hooks.user_ctx,
                                           pkg_bytes,
                                           (size_t)LITENPU_ALIGN_BYTES);
        if (copy == NULL) {
            rt_diag_reset(&diag);
            diag.code = LITENPU_ERR_NO_MEM;
            diag.required_bytes = (uint64_t)pkg_bytes;
            rc = LITENPU_ERR_NO_MEM;
            rt->load_diag = diag;
            goto fail_cleanup;
        }
        litenpu_drv_memcpy(copy, pkg_blob, pkg_bytes);
        rt->owned_blob = (uint8_t *)copy;
        litenpu_v6_rebase_views(&loaded, rt->owned_blob);
        rt->pkg_blob = rt->owned_blob;
    } else {
        rt->pkg_blob = (const uint8_t *)pkg_blob;
    }
    rt->pkg_bytes = (size_t)loaded.pkg_bytes;
    rt->loaded = loaded;
    rt->constants_meta = cmeta;
    rt->caps = caps;
    rt->core_id = core_id;
    rt->onchip_required_bytes = loaded.onchip_required_bytes;
    rt->num_inputs = n_in;
    rt->num_outputs = n_out;
    rt->load_diag = diag;

    if (n_in <= LITENPU_RT_MAX_STATIC_IO &&
        n_out <= LITENPU_RT_MAX_STATIC_IO) {
        rt->inputs = rt->static_inputs;
        rt->outputs = rt->static_outputs;
        rt->io_heap_allocated = false;
    } else if (dev->hooks.host_alloc != NULL && dev->hooks.host_free != NULL) {
        uint64_t in_cap = (n_in > 0u) ? (uint64_t)n_in : 1ULL;
        uint64_t out_cap = (n_out > 0u) ? (uint64_t)n_out : 1ULL;
        uint64_t in_bytes64;
        uint64_t out_bytes64;
        size_t in_bytes;
        size_t out_bytes;
        void *in_mem = NULL;
        void *out_mem = NULL;

        if (!rt_mul_u64_safe(in_cap, (uint64_t)sizeof(litenpu_io_info_t), &in_bytes64) ||
            !rt_mul_u64_safe(out_cap, (uint64_t)sizeof(litenpu_io_info_t), &out_bytes64) ||
            rt_size_from_u64(in_bytes64, &in_bytes) != LITENPU_OK ||
            rt_size_from_u64(out_bytes64, &out_bytes) != LITENPU_OK) {
            rt_diag_reset(&diag);
            diag.code = LITENPU_ERR_NO_MEM;
            rc = LITENPU_ERR_NO_MEM;
            rt->load_diag = diag;
            goto fail_cleanup;
        }
        in_mem = dev->hooks.host_alloc(dev->hooks.user_ctx, in_bytes, 16u);
        out_mem = dev->hooks.host_alloc(dev->hooks.user_ctx, out_bytes, 16u);
        rt->inputs = (litenpu_io_info_t *)in_mem;
        rt->outputs = (litenpu_io_info_t *)out_mem;
        rt->io_heap_allocated = true;
        if (rt->inputs == NULL || rt->outputs == NULL) {
            rt_diag_reset(&diag);
            diag.code = LITENPU_ERR_NO_MEM;
            diag.required_bytes = in_bytes64 + out_bytes64;
            rc = LITENPU_ERR_NO_MEM;
            rt->load_diag = diag;
            goto fail_cleanup;
        }
    } else {
        rt_diag_reset(&diag);
        diag.code = LITENPU_ERR_POOL_EXHAUSTED;
        diag.expected = (uint64_t)LITENPU_RT_MAX_STATIC_IO;
        diag.actual = (uint64_t)((n_in > n_out) ? n_in : n_out);
        rc = LITENPU_ERR_POOL_EXHAUSTED;
        rt->load_diag = diag;
        goto fail_cleanup;
    }

    if (io_cnt > 0u) {
        uint32_t in_idx = 0u;
        uint32_t out_idx = 0u;
        for (i = 0u; i < io_cnt; ++i) {
            litenpu_drv_memzero(&rec, sizeof(rec));
            rc = litenpu_v6_read_io_record(&rt->loaded, &rt->constants_meta, i, &rec);
            if (rc != LITENPU_OK) {
                rt_diag_reset(&diag);
                diag.code = rc;
                rt->load_diag = diag;
                goto fail_cleanup;
            }
            if (rec.direction == (uint8_t)LITENPU_IO_DIR_INPUT) {
                rt_io_info_from_v6(&rec, &rt->inputs[in_idx++]);
            } else if (rec.direction == (uint8_t)LITENPU_IO_DIR_OUTPUT) {
                rt_io_info_from_v6(&rec, &rt->outputs[out_idx++]);
            } else {
                rt_io_info_from_v6(&rec, &rt->inputs[in_idx]);
                rt_io_info_from_v6(&rec, &rt->outputs[out_idx]);
                rt_resolve_state_io_tensor_name(&rt->loaded, &rec, false,
                                                rt->inputs[in_idx].name,
                                                sizeof(rt->inputs[in_idx].name));
                rt_resolve_state_io_tensor_name(&rt->loaded, &rec, true,
                                                rt->outputs[out_idx].name,
                                                sizeof(rt->outputs[out_idx].name));
                in_idx++;
                out_idx++;
            }
        }
    }

    /* Optional immutable decoded plan cache: attach before slot/layout mapping so
     * load-time slot mapping and later inspect/warm paths reuse decoded records.
     * On allocation failure the model still loads and inspect/warm paths use the
     * pure wire-decoder fallback. */
    (void)litenpu_plan_cache_attach(rt);
    rc = rt_model_setup_slots(rt, &eff_cfg);
    if (rc != LITENPU_OK) {
        goto fail_cleanup;
    }
    rt->initialized = true;
    return LITENPU_OK;

fail_cleanup:
    rt_model_cleanup(rt, true);
    return rc;
}

int litenpu_rt_model_attach_shared_templates(litenpu_rt_model_t *rt)
{
    lp_slot_binding_t bindings[LITENPU_RT_MAX_SLOTS];
    lp_loaded_package_t pkg_view;
    lp_load_diag_t diag;
    litenpu_device_t *dev;
    void *mem = NULL;
    int32_t pool_slot = -1;
    uint32_t tbytes;
    uint32_t i;
    int rc;

    if (rt == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (!rt->initialized || rt->dev == NULL || rt->shared_templates != NULL) {
        return LITENPU_OK;
    }
    dev = rt->dev;
    /* Shared model-owned template storage is targeted at the static no-host profile. */
    if (dev->hooks.host_alloc != NULL || dev->hooks.host_free != NULL ||
        dev->pool == NULL) {
        return LITENPU_OK;
    }
    tbytes = rt->loaded.templates_bytes;
    if (tbytes == 0u || rt->loaded.templates_raw == NULL ||
        tbytes > (uint32_t)LITENPU_MODEL_TEMPLATE_SLOT_BYTES ||
        rt->slot_count == 0u || rt->slot_count > (uint32_t)LITENPU_RT_MAX_SLOTS) {
        return LITENPU_OK;
    }
    /* Only width-32 relocations without ONCHIP addresses are context-independent. */
    for (i = 0u; i < rt->slot_count; ++i) {
        const litenpu_rt_slot_t *ms = litenpu_rt_model_get_slot(rt, i);
        if (ms == NULL) {
            return LITENPU_OK;
        }
        if (ms->space_id == (uint8_t)LP_HWD_SPACE_ONCHIP ||
            ms->layout_onchip != 0u) {
            return LITENPU_OK;
        }
    }
    for (i = 0u; i < rt->loaded.reloc_count; ++i) {
        lp_reloc_t rel;
        litenpu_drv_memzero(&rel, sizeof(rel));
        rc = lp_load_read_reloc(&rt->loaded, i, &rel);
        if (rc != LITENPU_OK ||
            rel.width != (uint8_t)LP_RELOC_WIDTH_32) {
            return LITENPU_OK;
        }
    }
    litenpu_drv_memzero(bindings, sizeof(bindings));
    for (i = 0u; i < rt->slot_count; ++i) {
        const litenpu_rt_slot_t *ms = litenpu_rt_model_get_slot(rt, i);
        if (ms == NULL) {
            return LITENPU_OK;
        }
        bindings[i].space_id = ms->space_id;
        if (litenpu_rt_owner_is_model_owned(ms->owner_class)) {
            bindings[i].valid = (ms->bo != NULL) ? 1u : 0u;
        } else {
            bindings[i].valid =
                (ms->plan_size_bytes > 0ULL && ms->copies > 0u) ? 1u : 0u;
        }
    }
    rc = litenpu_pool_claim(dev->pool, LITENPU_POOL_MODEL_TEMPLATES,
                            (size_t)tbytes, &mem, &pool_slot);
    if (rc != LITENPU_OK || mem == NULL) {
        /* Eligible model could not claim shared storage: report the failure and
         * record it so callers/tests do not mistake it for a successful attach;
         * runners retain their per-runner descriptor fallback. */
        rt->shared_templates_state = LITENPU_RT_SHARED_TEMPLATES_POOL_FAILED;
        return (rc != LITENPU_OK) ? rc : LITENPU_ERR_POOL_EXHAUSTED;
    }
    litenpu_drv_memcpy(mem, rt->loaded.templates_raw, (size_t)tbytes);
    pkg_view = rt->loaded;
    pkg_view.templates_raw = (const uint8_t *)mem;
    rt_diag_reset(&diag);
    rc = lp_binding_apply_relocs((uint8_t *)mem, tbytes, &pkg_view,
                                 bindings, rt->slot_count, &diag);
    if (rc != LITENPU_OK) {
        litenpu_pool_release(dev->pool, LITENPU_POOL_MODEL_TEMPLATES, pool_slot);
        rt->shared_templates_state = LITENPU_RT_SHARED_TEMPLATES_RELOC_FAILED;
        return rc;
    }
    rt->shared_templates = (const uint8_t *)mem;
    rt->shared_templates_bytes = tbytes;
    rt->shared_templates_pool_slot = pool_slot;
    rt->shared_templates_state = LITENPU_RT_SHARED_TEMPLATES_ATTACHED;
    return LITENPU_OK;
}

void litenpu_rt_model_fini(litenpu_rt_model_t *rt)
{
    if (rt == NULL) {
        return;
    }
    rt_model_cleanup(rt, false);
}

const lp_load_diag_t *litenpu_rt_model_get_diag(const litenpu_rt_model_t *rt)
{
    return (rt != NULL) ? &rt->load_diag : NULL;
}

const lp_loaded_package_t *litenpu_rt_model_get_loaded(const litenpu_rt_model_t *rt)
{
    return (rt != NULL) ? &rt->loaded : NULL;
}

int litenpu_rt_model_get_header(
    const litenpu_rt_model_t *rt,
    lp_pkg_v6_header_t       *hdr_out)
{
    if (rt == NULL || hdr_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    litenpu_drv_memcpy(hdr_out, &rt->loaded.header, sizeof(*hdr_out));
    return LITENPU_OK;
}

uint32_t litenpu_rt_model_num_inputs(const litenpu_rt_model_t *rt)
{
    return (rt != NULL) ? rt->num_inputs : 0u;
}

uint32_t litenpu_rt_model_num_outputs(const litenpu_rt_model_t *rt)
{
    return (rt != NULL) ? rt->num_outputs : 0u;
}

int litenpu_rt_model_get_input_info(
    const litenpu_rt_model_t *rt,
    uint32_t                  idx,
    litenpu_io_info_t        *info_out)
{
    if (rt == NULL || info_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (idx >= rt->num_inputs) {
        return LITENPU_ERR_BOUNDS;
    }
    litenpu_drv_memcpy(info_out, &rt->inputs[idx], sizeof(*info_out));
    return LITENPU_OK;
}

int litenpu_rt_model_get_output_info(
    const litenpu_rt_model_t *rt,
    uint32_t                  idx,
    litenpu_io_info_t        *info_out)
{
    if (rt == NULL || info_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (idx >= rt->num_outputs) {
        return LITENPU_ERR_BOUNDS;
    }
    litenpu_drv_memcpy(info_out, &rt->outputs[idx], sizeof(*info_out));
    return LITENPU_OK;
}

int litenpu_rt_model_get_info(
    const litenpu_rt_model_t *rt,
    litenpu_rt_model_info_t  *info_out)
{
    if (rt == NULL || info_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    litenpu_drv_memzero(info_out, sizeof(*info_out));
    info_out->num_layers         = rt->loaded.plan.step_count;
    info_out->required_features  = rt->loaded.header.required_features;
    info_out->total_arena_bytes  = rt->loaded.plan.total_arena_bytes;
    info_out->onchip_arena_bytes = rt->loaded.plan.total_onchip_bytes;
    info_out->num_inputs         = rt->num_inputs;
    info_out->num_outputs        = rt->num_outputs;
    return LITENPU_OK;
}

/* Narrow Model Accessors / Mutators (P6.S2 ownership API) --------------------------------------- */

bool litenpu_rt_model_is_initialized(const litenpu_rt_model_t *rt)
{
    return (rt != NULL) ? rt->initialized : false;
}

litenpu_device_t *litenpu_rt_model_get_device(const litenpu_rt_model_t *rt)
{
    return (rt != NULL) ? rt->dev : NULL;
}

const litenpu_v6_constants_header_t *litenpu_rt_model_get_constants_meta(
    const litenpu_rt_model_t *rt)
{
    return (rt != NULL) ? &rt->constants_meta : NULL;
}

const uint8_t *litenpu_rt_model_get_pkg_blob(const litenpu_rt_model_t *rt)
{
    return (rt != NULL) ? rt->pkg_blob : NULL;
}

size_t litenpu_rt_model_get_pkg_bytes(const litenpu_rt_model_t *rt)
{
    return (rt != NULL) ? rt->pkg_bytes : (size_t)0u;
}

const litenpu_core_caps_t *litenpu_rt_model_get_caps(
    const litenpu_rt_model_t *rt)
{
    return (rt != NULL) ? &rt->caps : NULL;
}

uint32_t litenpu_rt_model_get_core_id(const litenpu_rt_model_t *rt)
{
    return (rt != NULL) ? rt->core_id : 0u;
}

uint32_t litenpu_rt_model_get_preferred_core(const litenpu_rt_model_t *rt)
{
    return (rt != NULL) ? rt->preferred_core : 0u;
}

const litenpu_io_info_t *litenpu_rt_model_get_inputs(
    const litenpu_rt_model_t *rt)
{
    return (rt != NULL) ? rt->inputs : NULL;
}

const litenpu_io_info_t *litenpu_rt_model_get_outputs(
    const litenpu_rt_model_t *rt)
{
    return (rt != NULL) ? rt->outputs : NULL;
}

uint64_t litenpu_rt_model_get_onchip_required_bytes(
    const litenpu_rt_model_t *rt)
{
    return (rt != NULL) ? rt->onchip_required_bytes : 0ULL;
}

uint64_t litenpu_rt_model_get_model_bo_required_bytes(
    const litenpu_rt_model_t *rt)
{
    return (rt != NULL) ? rt->model_bo_required_bytes : 0ULL;
}

bool litenpu_rt_model_has_borrowed_bos(
    const litenpu_rt_model_t *rt)
{
    uint32_t i;

    if (rt == NULL || !rt->initialized) {
        return false;
    }
    for (i = 0u; i < rt->slot_count; ++i) {
        const litenpu_rt_slot_t *s = litenpu_rt_model_get_slot(rt, i);
        if (s != NULL &&
            (s->reserved2 & LITENPU_RT_SLOT_FLAG_BORROWED_BO) != 0u) {
            return true;
        }
    }
    return false;
}

uint64_t litenpu_rt_model_get_load_available_bytes(
    const litenpu_rt_model_t *rt)
{
    return (rt != NULL) ? rt->load_available_bytes : 0ULL;
}

const uint8_t *litenpu_rt_model_get_shared_templates(
    const litenpu_rt_model_t *rt)
{
    return (rt != NULL) ? rt->shared_templates : NULL;
}

uint32_t litenpu_rt_model_get_shared_templates_bytes(
    const litenpu_rt_model_t *rt)
{
    return (rt != NULL) ? rt->shared_templates_bytes : 0u;
}

int32_t litenpu_rt_model_get_shared_templates_pool_slot(
    const litenpu_rt_model_t *rt)
{
    return (rt != NULL) ? rt->shared_templates_pool_slot : -1;
}

uint8_t litenpu_rt_model_get_shared_templates_state(
    const litenpu_rt_model_t *rt)
{
    if (rt == NULL) {
        return (uint8_t)LITENPU_RT_SHARED_TEMPLATES_NONE;
    }
    return rt->shared_templates_state;
}

const struct litenpu_plan_cache *litenpu_rt_model_get_plan_cache(
    const litenpu_rt_model_t *rt)
{
    return (rt != NULL) ? rt->loaded.plan_cache : NULL;
}

int32_t litenpu_rt_model_get_plan_cache_pool_slot(
    const litenpu_rt_model_t *rt)
{
    return (rt != NULL) ? rt->plan_cache_pool_slot : -1;
}

bool litenpu_rt_model_get_plan_cache_heap_allocated(
    const litenpu_rt_model_t *rt)
{
    return (rt != NULL) ? rt->plan_cache_heap_allocated : false;
}

void litenpu_rt_model_set_plan_cache(
    litenpu_rt_model_t              *rt,
    const struct litenpu_plan_cache *cache,
    int32_t                          pool_slot,
    bool                             heap_allocated)
{
    if (rt == NULL) {
        return;
    }
    rt->loaded.plan_cache = cache;
    rt->plan_cache_pool_slot = pool_slot;
    rt->plan_cache_heap_allocated = heap_allocated;
}

uint32_t litenpu_rt_model_slot_count(const litenpu_rt_model_t *rt)
{
    return (rt != NULL) ? rt->slot_count : 0u;
}

const litenpu_rt_slot_t *litenpu_rt_model_get_slot(
    const litenpu_rt_model_t *rt,
    uint32_t                  slot)
{
    const litenpu_rt_slot_t *slots;
    if (rt == NULL || slot >= rt->slot_count) {
        return NULL;
    }
    slots = rt_model_slots_const(rt);
    return (slots != NULL) ? &slots[slot] : NULL;
}

/* Runtime Workspace ----------------------------------------------------------------------------- */

void litenpu_rt_workspace_cfg_init_default(litenpu_rt_workspace_cfg_t *cfg)
{
    if (cfg == NULL) {
        return;
    }
    litenpu_drv_memzero(cfg, sizeof(*cfg));
    cfg->preferred_core   = LITENPU_CORE_ANY;
    cfg->scratch_bytes    = 0ULL;
    cfg->static_scratch_buf = NULL;
    cfg->static_scratch_bytes = 0u;
    cfg->sync_state       = NULL;
    cfg->diag_out         = NULL;
}

static int rt_workspace_free_slot_bo(litenpu_device_t      *dev,
                                     litenpu_rt_slot_t     *slot)
{
    int rc;

    if (slot == NULL) {
        return LITENPU_OK;
    }
    if (slot->bo == NULL) {
        slot->bo_generation = 0u;
        return LITENPU_OK;
    }
    if (dev == NULL) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (rt_ws_slot_bo_live(slot) == NULL) {
        slot->bo = NULL;
        slot->bo_generation = 0u;
        return LITENPU_OK;
    }
    rc = litenpu_bo_free(dev, slot->bo);
    if (rc == LITENPU_OK) {
        slot->bo = NULL;
        slot->bo_generation = 0u;
    }
    return rc;
}

/*
 * Free all subview BOs before their parent roots regardless of slot order.
 * A root still holding a subview reference returns BUSY from `litenpu_bo_free`;
 * retaining the failed handle and reporting the error prevents silently
 * leaking metadata slots / device memory.
 */
static int rt_workspace_free_slot_bos_ordered(litenpu_device_t *dev,
                                              litenpu_rt_slot_t *slots,
                                              uint32_t           count)
{
    uint32_t round;
    uint32_t i;
    int      first_err = LITENPU_OK;

    if (slots == NULL || count == 0u) {
        return LITENPU_OK;
    }
    if (dev == NULL) {
        return LITENPU_ERR_INVALID_ARG;
    }
    /* Precheck pins and unexpected external root references so a pinned
     * workspace fails atomically (BUSY) without partially freeing siblings. */
    for (i = 0u; i < count; ++i) {
        litenpu_rt_slot_t *slot = &slots[i];
        litenpu_bo_t      *bo;

        if (slot->bo == NULL || rt_ws_slot_bo_live(slot) == NULL) {
            continue;
        }
        bo = slot->bo;
        if (bo->pin_count > 0u) {
            return LITENPU_ERR_BUSY;
        }
        if (bo->is_subview != 0u && bo->parent != NULL &&
            bo->parent->pin_count > 0u) {
            return LITENPU_ERR_BUSY;
        }
    }
    for (i = 0u; i < count; ++i) {
        litenpu_rt_slot_t *slot = &slots[i];
        litenpu_bo_t      *root;
        uint32_t           subviews = 0u;
        uint32_t           j;

        if (slot->bo == NULL || rt_ws_slot_bo_live(slot) == NULL ||
            slot->bo->is_subview != 0u) {
            continue;
        }
        root = slot->bo;
        for (j = 0u; j < count; ++j) {
            litenpu_bo_t *sb = slots[j].bo;
            if (sb != NULL && sb != root && sb->is_subview != 0u &&
                sb->parent == root) {
                subviews += 1u;
            }
        }
        if (root->ref_count > (1u + subviews)) {
            return LITENPU_ERR_BUSY;
        }
    }
    for (round = 0u; round < 2u; ++round) {
        bool want_subview = (round == 0u);
        for (i = 0u; i < count; ++i) {
            litenpu_rt_slot_t *slot = &slots[i];
            bool               is_subview;
            int                rc;

            if (slot->bo == NULL) {
                continue;
            }
            if (rt_ws_slot_bo_live(slot) == NULL) {
                slot->bo = NULL;
                slot->bo_generation = 0u;
                continue;
            }
            is_subview = (slot->bo->is_subview != 0u);
            if (is_subview != want_subview) {
                continue;
            }
            rc = rt_workspace_free_slot_bo(dev, slot);
            if (rc != LITENPU_OK && first_err == LITENPU_OK) {
                first_err = rc;
            }
        }
    }
    /* Retry any failed free once after all dependency BOs are gone. */
    if (first_err == LITENPU_ERR_BUSY) {
        for (i = 0u; i < count; ++i) {
            if (slots[i].bo != NULL && rt_ws_slot_bo_live(&slots[i]) != NULL) {
                int rc = rt_workspace_free_slot_bo(dev, &slots[i]);
                if (rc != LITENPU_OK) {
                    first_err = rc;
                    break;
                }
            }
        }
    }
    return first_err;
}

static int rt_workspace_free_extra_bo(litenpu_rt_workspace_t *ws)
{
    int rc = LITENPU_OK;

    if (ws == NULL) {
        return LITENPU_OK;
    }
    if (ws->dev != NULL && ws->onchip_extra_bo != NULL &&
        rt_bo_generation_matches(ws->onchip_extra_bo,
                                 ws->onchip_extra_generation) &&
        ws->onchip_extra_bo->space_id == (uint8_t)LP_HWD_SPACE_ONCHIP) {
        rc = litenpu_bo_free(ws->dev, ws->onchip_extra_bo);
        if (rc == LITENPU_OK) {
            ws->onchip_extra_bo = NULL;
            ws->onchip_extra_generation = 0u;
        }
        return rc;
    }
    ws->onchip_extra_bo = NULL;
    ws->onchip_extra_generation = 0u;
    return LITENPU_OK;
}

static bool rt_workspace_extra_bo_pinned(const litenpu_rt_workspace_t *ws)
{
    return (ws != NULL && ws->onchip_extra_bo != NULL &&
            rt_bo_generation_matches(ws->onchip_extra_bo,
                                     ws->onchip_extra_generation) &&
            ws->onchip_extra_bo->space_id == (uint8_t)LP_HWD_SPACE_ONCHIP &&
            ws->onchip_extra_bo->pin_count > 0u);
}

static int rt_workspace_release_resources(litenpu_rt_workspace_t *ws)
{
    litenpu_device_t *dev = ws->dev;
    litenpu_rt_slot_t *slots;
    int               rc = LITENPU_OK;
    int               erc;

    if (rt_workspace_extra_bo_pinned(ws)) {
        rc = LITENPU_ERR_BUSY;
    }
    slots = rt_ws_slots_mut(ws);
    if (rc == LITENPU_OK && slots != NULL && ws->slot_count > 0u) {
        rc = rt_workspace_free_slot_bos_ordered(dev, slots, ws->slot_count);
    }
    erc = (rc == LITENPU_OK) ? rt_workspace_free_extra_bo(ws) : LITENPU_OK;
    if (rc == LITENPU_OK) {
        rc = erc;
    }
    /* Keep host metadata/handles intact when a device BO free fails so the
     * caller can diagnose/retry instead of leaking orphaned device handles. */
    if (rc == LITENPU_OK && dev != NULL && dev->hooks.host_free != NULL) {
        if (ws->scratch_heap_allocated && ws->scratch != NULL) {
            dev->hooks.host_free(dev->hooks.user_ctx, ws->scratch);
            ws->scratch = NULL;
            ws->scratch_heap_allocated = false;
        }
        if (ws->slots_heap_allocated && ws->slots_dyn != NULL) {
            dev->hooks.host_free(dev->hooks.user_ctx, ws->slots_dyn);
            ws->slots_dyn = NULL;
            ws->slots_heap_allocated = false;
        }
    }
    return rc;
}

static void rt_workspace_cleanup(litenpu_rt_workspace_t *ws, bool keep_diag)
{
    lp_load_diag_t saved_diag;
    int            rc;

    litenpu_drv_memzero(&saved_diag, sizeof(saved_diag));
    if (ws == NULL) {
        return;
    }
    if (keep_diag) {
        saved_diag = ws->diag;
    }
    rc = rt_workspace_release_resources(ws);
    if (rc != LITENPU_OK) {
        /* Keep remaining handles/diagnostics visible instead of dropping them. */
        rt_diag_reset(&saved_diag);
        saved_diag.code = rc;
        saved_diag.section_id = LP_SECTION_ID_BUFFERS;
        ws->diag = saved_diag;
        return;
    }
    if (ws->sync_state != NULL) {
        litenpu_drv_memzero(ws->sync_state, sizeof(*ws->sync_state));
    }
    litenpu_drv_memzero(ws, sizeof(*ws));
    if (keep_diag) {
        ws->diag = saved_diag;
    }
}

static int rt_workspace_free_slot_bos(litenpu_rt_workspace_t *ws,
                                      litenpu_rt_slot_t        *slots)
{
    int rc;
    int erc;

    rc = rt_workspace_extra_bo_pinned(ws)
        ? LITENPU_ERR_BUSY
        : rt_workspace_free_slot_bos_ordered(ws->dev, slots, ws->slot_count);
    erc = (rc == LITENPU_OK) ? rt_workspace_free_extra_bo(ws) : LITENPU_OK;
    return (rc != LITENPU_OK) ? rc : erc;
}

/* Workspace BO Lifecycle Recovery ------------------------------------------------------------------ */

static bool rt_workspace_slot_expected(const litenpu_rt_slot_t *slot)
{
    return (slot != NULL &&
            (slot->bo_size_bytes != 0ULL || slot->alloc_bytes != 0ULL));
}

static bool rt_workspace_onchip_detached(const litenpu_rt_workspace_t *ws,
                                         const litenpu_rt_slot_t      *slot,
                                         const litenpu_bo_t           *bo)
{
    if (ws == NULL || slot == NULL || bo == NULL ||
        slot->space_id != (uint8_t)LP_HWD_SPACE_ONCHIP) {
        return false;
    }
    return (bo->onchip_owner != (uint8_t)LITENPU_ONCHIP_OWNER_WORKSPACE ||
            bo->onchip_state != (uint8_t)LITENPU_ONCHIP_STATE_ACTIVE ||
            bo->onchip_owner_id != ws->onchip_owner_id ||
            bo->onchip_owner_epoch != ws->onchip_owner_epoch);
}

static bool rt_workspace_slot_keep(const litenpu_rt_workspace_t *ws,
                                   const litenpu_rt_slot_t      *slot)
{
    litenpu_bo_t *bo;

    if (ws == NULL || slot == NULL || !rt_workspace_slot_expected(slot)) {
        return false;
    }
    bo = rt_ws_slot_bo_live(slot);
    if (bo == NULL || bo->size_bytes < slot->bo_size_bytes) {
        return false;
    }
    if (rt_workspace_onchip_detached(ws, slot, bo)) {
        return false;
    }
    if (slot->reserved1 != 0u && bo->is_subview != 0u) {
        /* Mixed fallback subview slots are maintained with their root pair. */
        return false;
    }
    return true;
}

/*
 * Locate the optional mixed ONCHIP-fallback subview pair (`fb` reserved
 * fallback slot + `sib` shared ARENA sibling root).  Live parent linkage takes
 * precedence; when both BOs are invalid/missing the deterministic init/grow
 * metadata mapping (reserved fallback slot + first non-reserved ARENA
 * workspace slot) reconstructs the pair.
 */
static void rt_workspace_locate_mixed_pair(const litenpu_rt_workspace_t *ws,
                                           const litenpu_rt_slot_t      *slots,
                                           int32_t                      *fb_out,
                                           int32_t                      *sib_out)
{
    int32_t  fb = -1;
    int32_t  sib = -1;
    uint32_t i;
    uint32_t j;

    *fb_out = -1;
    *sib_out = -1;
    if (ws == NULL || slots == NULL) {
        return;
    }
    for (i = 0u; i < ws->slot_count; ++i) {
        litenpu_bo_t *bo;
        if (litenpu_rt_owner_is_model_owned(slots[i].owner_class)) {
            continue;
        }
        if (slots[i].reserved1 != 0u && slots[i].bo != NULL &&
            rt_ws_slot_bo_live(&slots[i]) != NULL &&
            slots[i].bo->is_subview != 0u && slots[i].bo->parent != NULL) {
            fb = (int32_t)i;
            for (j = 0u; j < ws->slot_count; ++j) {
                if (j == i ||
                    litenpu_rt_owner_is_model_owned(slots[j].owner_class)) {
                    continue;
                }
                bo = rt_ws_slot_bo_live(&slots[j]);
                if (bo != NULL && slots[j].bo == slots[i].bo->parent &&
                    bo->is_subview == 0u) {
                    sib = (int32_t)j;
                    break;
                }
            }
            break;
        }
    }
    if (fb < 0) {
        for (i = 0u; i < ws->slot_count; ++i) {
            if (litenpu_rt_owner_is_model_owned(slots[i].owner_class)) {
                continue;
            }
            if (slots[i].reserved1 != 0u &&
                rt_workspace_slot_expected(&slots[i])) {
                fb = (int32_t)i;
                break;
            }
        }
    }
    if (fb >= 0 && sib < 0) {
        litenpu_bo_t *fb_bo = rt_ws_slot_bo_live(&slots[fb]);
        if (fb_bo != NULL && fb_bo->is_subview == 0u) {
            /* Standalone ONCHIP->DDR fallback root (no shared sibling). */
            sib = -1;
        } else {
            for (i = 0u; i < ws->slot_count; ++i) {
                if ((int32_t)i == fb ||
                    litenpu_rt_owner_is_model_owned(slots[i].owner_class)) {
                    continue;
                }
                if (slots[i].reserved1 == 0u &&
                    slots[i].space_id == (uint8_t)LP_HWD_SPACE_ARENA &&
                    rt_workspace_slot_expected(&slots[i])) {
                    sib = (int32_t)i;
                    break;
                }
            }
        }
    }
    *fb_out = fb;
    *sib_out = sib;
}

static int rt_workspace_pair_geometry(const litenpu_rt_workspace_t *ws,
                                      const litenpu_rt_slot_t      *slots,
                                      uint32_t                      fb,
                                      uint32_t                      sib,
                                      uint64_t                     *root_size_out,
                                      uint64_t                     *sub_off_out,
                                      uint64_t                     *sub_size_out)
{
    const litenpu_rt_model_t *model = ws->model;
    const litenpu_rt_slot_t  *ms_s;
    uint64_t                  base_s;
    uint64_t                  pad_s;
    uint64_t                  root_size;
    uint64_t                  sub_size;

    if (model == NULL || slots == NULL || fb >= ws->slot_count ||
        sib >= ws->slot_count) {
        return LITENPU_ERR_BAD_PLAN;
    }
    ms_s = litenpu_rt_model_get_slot(model, sib);
    if (ms_s == NULL || ms_s->plan_size_bytes == 0ULL || ms_s->copies == 0u ||
        ms_s->plan_size_bytes > (UINT64_MAX / (uint64_t)ms_s->copies)) {
        return LITENPU_ERR_BAD_PLAN;
    }
    base_s = ms_s->plan_size_bytes * (uint64_t)ms_s->copies;
    if (!rt_pad64_safe(base_s, &pad_s) || pad_s == 0ULL) {
        return LITENPU_ERR_NO_MEM;
    }
    sub_size = ws->onchip_fallback_slot_bytes;
    if (sub_size == 0ULL) {
        sub_size = slots[fb].bo_size_bytes;
    }
    if (sub_size == 0ULL) {
        sub_size = slots[fb].alloc_bytes;
    }
    if (sub_size == 0ULL) {
        return LITENPU_ERR_BAD_PLAN;
    }
    root_size = slots[sib].bo_size_bytes;
    if (root_size == 0ULL) {
        root_size = slots[sib].alloc_bytes;
    }
    if (root_size < pad_s || sub_size > (root_size - pad_s)) {
        return LITENPU_ERR_BOUNDS;
    }
    if (root_size_out != NULL) {
        *root_size_out = root_size;
    }
    if (sub_off_out != NULL) {
        *sub_off_out = pad_s;
    }
    if (sub_size_out != NULL) {
        *sub_size_out = sub_size;
    }
    return LITENPU_OK;
}

static int rt_workspace_fail_diag(litenpu_rt_workspace_t *ws,
                                  lp_load_diag_t         *diag,
                                  int                     rc)
{
    if (diag->code == LITENPU_OK) {
        rt_diag_reset(diag);
        diag->code = rc;
        diag->section_id = LP_SECTION_ID_BUFFERS;
    }
    ws->diag = *diag;
    ws->lifecycle_state = (uint8_t)LITENPU_RT_WS_STATE_INVALIDATED;
    return rc;
}

static bool rt_workspace_live_slot_freeable(const litenpu_rt_workspace_t *ws,
                                            const litenpu_rt_slot_t      *slot,
                                            const litenpu_bo_t           *bo,
                                            lp_load_diag_t               *diag)
{
    if (bo == NULL || bo->pin_count > 0u) {
        return false;
    }
    if (bo->is_subview != 0u) {
        const litenpu_bo_t *root = bo->parent;
        if (root != NULL && root->in_use != 0u && root->pin_count > 0u &&
            bo->reserved != (uint8_t)LITENPU_BO_TAG_SESSION_SUBVIEW) {
            return false;
        }
        return true;
    }
    if (bo->ref_count > 1u) {
        return false;
    }
    (void)ws;
    (void)slot;
    (void)diag;
    return true;
}

static void rt_workspace_rollback_pending_locked(litenpu_rt_workspace_t *ws,
                                                 litenpu_bo_t           *extra_pending)
{
    litenpu_device_t *dev = ws->dev;
    litenpu_rt_slot_t *slots = rt_ws_slots_mut(ws);
    uint32_t round;
    uint32_t i;

    if (slots != NULL) {
        for (round = 0u; round < 2u; ++round) {
            bool want_subview = (round == 0u);
            for (i = 0u; i < ws->slot_count; ++i) {
                litenpu_bo_t *bo;
                bool          is_subview;
                if (litenpu_rt_owner_is_model_owned(slots[i].owner_class) ||
                    slots[i].bo == NULL ||
                    slots[i].bo_generation != 0u) {
                    continue;
                }
                bo = slots[i].bo;
                is_subview = (bo->is_subview != 0u);
                if (is_subview != want_subview) {
                    continue;
                }
                (void)litenpu_bo_free(dev, bo);
                slots[i].bo = NULL;
            }
        }
    }
    if (extra_pending != NULL) {
        (void)litenpu_bo_free(dev, extra_pending);
    }
}

static int rt_workspace_recover_locked(litenpu_rt_workspace_t *ws)
{
    litenpu_device_t         *dev;
    const litenpu_rt_model_t *model;
    litenpu_rt_slot_t        *slots;
    lp_load_diag_t            diag;
    int32_t                   fb = -1;
    int32_t                   sib = -1;
    bool                      pair_mode = false;
    bool                      pair_work = false;
    bool                      sib_live = false;
    bool                      fb_live = false;
    bool                      sib_root_live = false;
    bool                      fb_our_live = false;
    uint64_t                  pair_root_size = 0ULL;
    uint64_t                  pair_sub_off = 0ULL;
    uint64_t                  pair_sub_size = 0ULL;
    bool                      extra_live = false;
    bool                      extra_replace = false;
    bool                      extra_need = false;
    bool                      need_any = false;
    bool                      need_onchip = false;
    bool                      have_live_owner = false;
    bool                      owner_from_live = false;
    bool                      owner_claimed = false;
    uint32_t                  owner_id = 0u;
    uint16_t                  owner_epoch = 0u;
    litenpu_bo_t             *new_extra = NULL;
    uint32_t                  i;
    int                       rc;

    if (ws == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    rt_diag_reset(&diag);
    dev = ws->dev;
    model = ws->model;
    if (!ws->initialized || dev == NULL || model == NULL) {
        diag.code = LITENPU_ERR_INVALID_ARG;
        diag.section_id = LP_SECTION_ID_BUFFERS;
        ws->diag = diag;
        return LITENPU_ERR_INVALID_ARG;
    }
    slots = rt_ws_slots_mut(ws);
    if (slots == NULL) {
        diag.code = LITENPU_ERR_BAD_PLAN;
        ws->diag = diag;
        return LITENPU_ERR_BAD_PLAN;
    }

    rt_workspace_locate_mixed_pair(ws, slots, &fb, &sib);
    pair_mode = (fb >= 0 && sib >= 0);
    if (pair_mode) {
        rc = rt_workspace_pair_geometry(ws, slots, (uint32_t)fb, (uint32_t)sib,
                                        &pair_root_size, &pair_sub_off,
                                        &pair_sub_size);
        if (rc != LITENPU_OK) {
            diag.code = rc;
            diag.section_id = LP_SECTION_ID_BUFFERS;
            ws->diag = diag;
            ws->lifecycle_state =
                (uint8_t)LITENPU_RT_WS_STATE_INVALIDATED;
            return rc;
        }
        sib_root_live = (slots[sib].bo != NULL &&
                         rt_ws_slot_bo_live(&slots[sib]) != NULL);
        sib_live = (sib_root_live && slots[sib].bo->is_subview == 0u &&
                    slots[sib].bo->size_bytes >= slots[sib].bo_size_bytes);
        fb_our_live = (slots[fb].bo != NULL &&
                       rt_ws_slot_bo_live(&slots[fb]) != NULL);
        fb_live = (fb_our_live && sib_live &&
                   slots[fb].bo->is_subview != 0u &&
                   slots[fb].bo->parent == slots[sib].bo &&
                   slots[fb].bo->size_bytes >= pair_sub_size);
        pair_work = !(sib_live && fb_live);
    }

    /* Pass A: precheck all live replacements/pair reuses before mutation. */
    for (i = 0u; i < ws->slot_count; ++i) {
        const litenpu_rt_slot_t *slot = &slots[i];
        litenpu_bo_t            *our;
        bool                     expected;

        if (litenpu_rt_owner_is_model_owned(slot->owner_class)) {
            continue;
        }
        if (pair_mode && ((int32_t)i == fb || (int32_t)i == sib)) {
            continue;
        }
        expected = rt_workspace_slot_expected(slot);
        if (rt_workspace_slot_keep(ws, slot)) {
            continue;
        }
        our = (slot->bo != NULL) ? rt_ws_slot_bo_live(slot) : NULL;
        if (our != NULL) {
            if (!rt_workspace_live_slot_freeable(ws, slot, our, &diag)) {
                rt_diag_reset(&diag);
                diag.code = LITENPU_ERR_BUSY;
                diag.section_id = LP_SECTION_ID_BUFFERS;
                return rt_workspace_fail_diag(ws, &diag,
                                              LITENPU_ERR_BUSY);
            }
            need_any = true;
        } else if (slot->bo != NULL || expected) {
            need_any = true;
        }
    }
    if (pair_mode && pair_work) {
        litenpu_bo_t *root = slots[sib].bo;
        litenpu_bo_t *fbbo = slots[fb].bo;

        if (sib_live) {
            /* Keep the live shared root; rebuild only the fallback subview. */
            if (root->pin_count > 0u) {
                rt_diag_reset(&diag);
                diag.code = LITENPU_ERR_BUSY;
                diag.section_id = LP_SECTION_ID_BUFFERS;
                return rt_workspace_fail_diag(ws, &diag,
                                              LITENPU_ERR_BUSY);
            }
            if (fb_our_live) {
                if (fbbo->is_subview == 0u || fbbo->parent != root ||
                    !rt_workspace_live_slot_freeable(ws, &slots[fb], fbbo,
                                                     &diag)) {
                    rt_diag_reset(&diag);
                    diag.code = LITENPU_ERR_BUSY;
                    diag.section_id = LP_SECTION_ID_BUFFERS;
                    return rt_workspace_fail_diag(ws, &diag,
                                                  LITENPU_ERR_BUSY);
                }
            }
        } else {
            uint32_t owned_subs = 0u;
            uint32_t j;

            if (fb_our_live) {
                if (fbbo->is_subview == 0u ||
                    !rt_workspace_live_slot_freeable(ws, &slots[fb], fbbo,
                                                     &diag)) {
                    rt_diag_reset(&diag);
                    diag.code = LITENPU_ERR_BUSY;
                    diag.section_id = LP_SECTION_ID_BUFFERS;
                    return rt_workspace_fail_diag(ws, &diag,
                                                  LITENPU_ERR_BUSY);
                }
                if (fbbo->parent != NULL &&
                    fbbo->parent->in_use != 0u &&
                    (root == NULL || fbbo->parent != root)) {
                    /* Parent metadata was reused by an unrelated live BO. */
                    rt_diag_reset(&diag);
                    diag.code = LITENPU_ERR_INVALID_ARG;
                    diag.section_id = LP_SECTION_ID_BUFFERS;
                    return rt_workspace_fail_diag(ws, &diag,
                                                  LITENPU_ERR_INVALID_ARG);
                }
            }
            if (sib_root_live) {
                if (root->is_subview != 0u || root->pin_count > 0u) {
                    rt_diag_reset(&diag);
                    diag.code = LITENPU_ERR_BUSY;
                    diag.section_id = LP_SECTION_ID_BUFFERS;
                    return rt_workspace_fail_diag(ws, &diag,
                                                  LITENPU_ERR_BUSY);
                }
                for (j = 0u; j < ws->slot_count; ++j) {
                    litenpu_bo_t *other;
                    if (litenpu_rt_owner_is_model_owned(slots[j].owner_class) ||
                        slots[j].bo == NULL) {
                        continue;
                    }
                    other = rt_ws_slot_bo_live(&slots[j]);
                    if (other != NULL && other != root &&
                        other->is_subview != 0u &&
                        other->parent == root) {
                        owned_subs += 1u;
                    }
                }
                if (root->ref_count > (1u + owned_subs)) {
                    rt_diag_reset(&diag);
                    diag.code = LITENPU_ERR_BUSY;
                    diag.section_id = LP_SECTION_ID_BUFFERS;
                    return rt_workspace_fail_diag(ws, &diag,
                                                  LITENPU_ERR_BUSY);
                }
            }
        }
        need_any = true;
    }
    if (ws->onchip_extra_bo != NULL) {
        extra_live = (rt_bo_generation_matches(ws->onchip_extra_bo,
                                               ws->onchip_extra_generation) &&
                      ws->onchip_extra_bo->space_id ==
                          (uint8_t)LP_HWD_SPACE_ONCHIP);
        extra_replace = (extra_live &&
                         (ws->onchip_extra_bo->onchip_owner !=
                              (uint8_t)LITENPU_ONCHIP_OWNER_WORKSPACE ||
                          ws->onchip_extra_bo->onchip_state !=
                              (uint8_t)LITENPU_ONCHIP_STATE_ACTIVE ||
                          ws->onchip_extra_bo->onchip_owner_id !=
                              ws->onchip_owner_id ||
                          ws->onchip_extra_bo->onchip_owner_epoch !=
                              ws->onchip_owner_epoch));
        if (!extra_live) {
            extra_need = true;
            need_any = true;
        } else if (extra_replace) {
            if (ws->onchip_extra_bo->pin_count > 0u ||
                ws->onchip_extra_bo->ref_count > 1u) {
                rt_diag_reset(&diag);
                diag.code = LITENPU_ERR_BUSY;
                diag.section_id = LP_SECTION_ID_BUFFERS;
                return rt_workspace_fail_diag(ws, &diag,
                                              LITENPU_ERR_BUSY);
            }
            extra_need = true;
            need_any = true;
        }
    }

    if (!need_any) {
        rt_diag_reset(&diag);
        ws->diag = diag;
        ws->lifecycle_state = (uint8_t)LITENPU_RT_WS_STATE_READY;
        if (dev != NULL) {
            ws->bo_epoch_seen = litenpu_dev_bo_epoch_load(dev);
            ws->bo_epoch_valid = true;
        }
        return LITENPU_OK;
    }

    /* Pass B: release invalid/detached live BOs and clear dead handles. */
    for (i = 0u; i < ws->slot_count; ++i) {
        litenpu_rt_slot_t *slot = &slots[i];
        litenpu_bo_t      *our;
        bool               expected;

        if (litenpu_rt_owner_is_model_owned(slot->owner_class)) {
            continue;
        }
        if (pair_mode && ((int32_t)i == fb || (int32_t)i == sib)) {
            continue;
        }
        expected = rt_workspace_slot_expected(slot);
        if (rt_workspace_slot_keep(ws, slot)) {
            continue;
        }
        our = (slot->bo != NULL) ? rt_ws_slot_bo_live(slot) : NULL;
        if (slot->bo != NULL) {
            if (our != NULL) {
                rc = litenpu_bo_free(dev, slot->bo);
                if (rc != LITENPU_OK) {
                    rt_diag_reset(&diag);
                    diag.code = rc;
                    diag.section_id = LP_SECTION_ID_BUFFERS;
                    return rt_workspace_fail_diag(ws, &diag, rc);
                }
            }
            slot->bo = NULL;
            slot->bo_generation = 0u;
        } else if (expected) {
            slot->bo_generation = 0u;
        }
    }
    if (pair_mode && pair_work) {
        litenpu_rt_slot_t *fb_slot = &slots[fb];
        litenpu_rt_slot_t *sib_slot = &slots[sib];

        if (fb_our_live) {
            rc = litenpu_bo_free(dev, fb_slot->bo);
            if (rc != LITENPU_OK) {
                rt_diag_reset(&diag);
                diag.code = rc;
                diag.section_id = LP_SECTION_ID_BUFFERS;
                return rt_workspace_fail_diag(ws, &diag, rc);
            }
        }
        fb_slot->bo = NULL;
        fb_slot->bo_generation = 0u;
        if (!sib_live) {
            if (sib_root_live) {
                rc = litenpu_bo_free(dev, sib_slot->bo);
                if (rc != LITENPU_OK) {
                    rt_diag_reset(&diag);
                    diag.code = rc;
                    diag.section_id = LP_SECTION_ID_BUFFERS;
                    return rt_workspace_fail_diag(ws, &diag, rc);
                }
            }
            sib_slot->bo = NULL;
            sib_slot->bo_generation = 0u;
        }
    }
    if (extra_need) {
        if (extra_live && ws->onchip_extra_bo != NULL) {
            rc = litenpu_bo_free(dev, ws->onchip_extra_bo);
            if (rc != LITENPU_OK) {
                rt_diag_reset(&diag);
                diag.code = rc;
                diag.section_id = LP_SECTION_ID_BUFFERS;
                return rt_workspace_fail_diag(ws, &diag, rc);
            }
        }
        ws->onchip_extra_bo = NULL;
        ws->onchip_extra_generation = 0u;
    }

    /* Determine whether any ONCHIP owner incarnation must be allocated. */
    for (i = 0u; i < ws->slot_count; ++i) {
        const litenpu_rt_slot_t *slot = &slots[i];
        if (litenpu_rt_owner_is_model_owned(slot->owner_class) ||
            !rt_workspace_slot_expected(slot)) {
            continue;
        }
        if (slot->space_id == (uint8_t)LP_HWD_SPACE_ONCHIP &&
            slot->bo == NULL) {
            need_onchip = true;
        }
    }
    if (extra_need) {
        need_onchip = true;
    }
    if (need_onchip) {
        for (i = 0u; i < ws->slot_count && !have_live_owner; ++i) {
            litenpu_bo_t *live_bo;
            if (litenpu_rt_owner_is_model_owned(slots[i].owner_class) ||
                slots[i].bo == NULL) {
                continue;
            }
            live_bo = rt_ws_slot_bo_live(&slots[i]);
            if (live_bo != NULL &&
                slots[i].space_id == (uint8_t)LP_HWD_SPACE_ONCHIP &&
                live_bo->onchip_owner ==
                    (uint8_t)LITENPU_ONCHIP_OWNER_WORKSPACE &&
                live_bo->onchip_owner_id != 0u &&
                live_bo->onchip_owner_epoch != 0u) {
                have_live_owner = true;
                owner_id = live_bo->onchip_owner_id;
                owner_epoch = live_bo->onchip_owner_epoch;
            }
        }
        if (!have_live_owner && ws->onchip_extra_bo != NULL) {
            litenpu_bo_t *live_bo = ws->onchip_extra_bo;
            if (rt_bo_generation_matches(live_bo,
                                         ws->onchip_extra_generation) &&
                live_bo->space_id == (uint8_t)LP_HWD_SPACE_ONCHIP &&
                live_bo->onchip_owner ==
                    (uint8_t)LITENPU_ONCHIP_OWNER_WORKSPACE &&
                live_bo->onchip_owner_id != 0u &&
                live_bo->onchip_owner_epoch != 0u) {
                have_live_owner = true;
                owner_id = live_bo->onchip_owner_id;
                owner_epoch = live_bo->onchip_owner_epoch;
            }
        }
        if (have_live_owner) {
            owner_from_live = true;
        } else {
            rc = litenpu_onchip_owner_claim(dev, &owner_id, &owner_epoch);
            if (rc != LITENPU_OK) {
                rt_diag_reset(&diag);
                diag.code = rc;
                diag.section_id = LP_SECTION_ID_BUFFERS;
                return rt_workspace_fail_diag(ws, &diag, rc);
            }
            owner_claimed = true;
        }
    }

    /* Pass C: allocate missing/dead slots transactionally (gen=0 marks pending). */
    for (i = 0u; i < ws->slot_count; ++i) {
        litenpu_rt_slot_t *slot = &slots[i];
        litenpu_bo_t      *new_bo = NULL;

        if (litenpu_rt_owner_is_model_owned(slot->owner_class)) {
            continue;
        }
        if (pair_mode && ((int32_t)i == fb || (int32_t)i == sib)) {
            continue;
        }
        if (!rt_workspace_slot_expected(slot) || slot->bo != NULL) {
            continue;
        }
        if (slot->bo_size_bytes == 0ULL) {
            continue;
        }
        if (slot->space_id == (uint8_t)LP_HWD_SPACE_ONCHIP) {
            uint64_t avail_cur = litenpu_onchip_avail_bytes(dev, ws->core_id);
            uint64_t want = (ws->onchip_required_bytes != 0ULL)
                ? ws->onchip_required_bytes : slot->bo_size_bytes;
            rc = litenpu_onchip_alloc_owned(dev, ws->core_id,
                                            slot->bo_size_bytes,
                                            owner_id, owner_epoch, &new_bo);
            if (rc != LITENPU_OK || new_bo == NULL) {
                if (rc == LITENPU_OK) {
                    rc = LITENPU_ERR_NO_MEM;
                }
                rt_workspace_rollback_pending_locked(ws, new_extra);
                if (rc == LITENPU_ERR_NO_MEM) {
                    rt_diag_onchip_fail(&diag, LITENPU_ERR_ARENA_TOO_SMALL,
                                        want, avail_cur);
                    return rt_workspace_fail_diag(
                        ws, &diag, LITENPU_ERR_ARENA_TOO_SMALL);
                }
                rt_diag_reset(&diag);
                diag.code = rc;
                diag.section_id = LP_SECTION_ID_BUFFERS;
                diag.required_bytes = slot->bo_size_bytes;
                diag.available_bytes = avail_cur;
                return rt_workspace_fail_diag(ws, &diag, rc);
            }
            slot->bo = new_bo;
            slot->bo_generation = 0u;
        } else {
            litenpu_device_info_t dinfo;
            rc = litenpu_bo_alloc(dev,
                                  (litenpu_bo_partition_t)slot->space_id,
                                  slot->bo_size_bytes, &new_bo);
            if (rc != LITENPU_OK || new_bo == NULL) {
                if (rc == LITENPU_OK) {
                    rc = LITENPU_ERR_NO_MEM;
                }
                rt_workspace_rollback_pending_locked(ws, new_extra);
                litenpu_drv_memzero(&dinfo, sizeof(dinfo));
                if (litenpu_get_device_info(dev, &dinfo) != LITENPU_OK) {
                    dinfo.mem_free_bytes = 0ULL;
                }
                rt_diag_admission_fail(&diag, rc,
                                       ws->device_required_bytes,
                                       dinfo.mem_free_bytes);
                return rt_workspace_fail_diag(ws, &diag, rc);
            }
            slot->bo = new_bo;
            slot->bo_generation = 0u;
        }
    }
    if (pair_mode && pair_work) {
        litenpu_rt_slot_t *fb_slot = &slots[fb];
        litenpu_rt_slot_t *sib_slot = &slots[sib];
        litenpu_bo_t      *root;
        litenpu_bo_t      *sub = NULL;

        if (!sib_live) {
            litenpu_device_info_t dinfo;
            if (pair_root_size == 0ULL) {
                rt_workspace_rollback_pending_locked(ws, new_extra);
                rt_diag_reset(&diag);
                diag.code = LITENPU_ERR_BAD_PLAN;
                diag.section_id = LP_SECTION_ID_BUFFERS;
                return rt_workspace_fail_diag(ws, &diag,
                                              LITENPU_ERR_BAD_PLAN);
            }
            rc = litenpu_bo_alloc(dev, LITENPU_BO_ARENA,
                                  pair_root_size, &root);
            if (rc != LITENPU_OK || root == NULL) {
                if (rc == LITENPU_OK) {
                    rc = LITENPU_ERR_NO_MEM;
                }
                rt_workspace_rollback_pending_locked(ws, new_extra);
                litenpu_drv_memzero(&dinfo, sizeof(dinfo));
                if (litenpu_get_device_info(dev, &dinfo) != LITENPU_OK) {
                    dinfo.mem_free_bytes = 0ULL;
                }
                rt_diag_admission_fail(&diag, rc,
                                       ws->device_required_bytes,
                                       dinfo.mem_free_bytes);
                return rt_workspace_fail_diag(ws, &diag, rc);
            }
            sib_slot->bo = root;
            sib_slot->bo_generation = 0u;
        }
        rc = litenpu_bo_subview(dev, sib_slot->bo, pair_sub_off,
                                pair_sub_size, &sub);
        if (rc != LITENPU_OK || sub == NULL) {
            if (rc == LITENPU_OK) {
                rc = LITENPU_ERR_NO_MEM;
            }
            rt_workspace_rollback_pending_locked(ws, new_extra);
            {
                litenpu_device_info_t dinfo;
                litenpu_drv_memzero(&dinfo, sizeof(dinfo));
                if (litenpu_get_device_info(dev, &dinfo) != LITENPU_OK) {
                    dinfo.mem_free_bytes = 0ULL;
                }
                rt_diag_admission_fail(&diag, rc,
                                       ws->device_required_bytes,
                                       dinfo.mem_free_bytes);
            }
            return rt_workspace_fail_diag(ws, &diag, rc);
        }
        fb_slot->bo = sub;
        fb_slot->bo_generation = 0u;
    }
    if (extra_need) {
        uint64_t want = ws->onchip_required_bytes;
        uint64_t avail_cur;
        if (want == 0ULL) {
            rt_workspace_rollback_pending_locked(ws, new_extra);
            rt_diag_reset(&diag);
            diag.code = LITENPU_ERR_BAD_PLAN;
            diag.section_id = LP_SECTION_ID_BUFFERS;
            return rt_workspace_fail_diag(ws, &diag,
                                          LITENPU_ERR_BAD_PLAN);
        }
        avail_cur = litenpu_onchip_avail_bytes(dev, ws->core_id);
        rc = litenpu_onchip_alloc_owned(dev, ws->core_id, want,
                                        owner_id, owner_epoch, &new_extra);
        if (rc != LITENPU_OK || new_extra == NULL) {
            if (rc == LITENPU_OK) {
                rc = LITENPU_ERR_NO_MEM;
            }
            rt_workspace_rollback_pending_locked(ws, new_extra);
            new_extra = NULL;
            if (rc == LITENPU_ERR_NO_MEM) {
                rt_diag_onchip_fail(&diag, LITENPU_ERR_ARENA_TOO_SMALL,
                                    want, avail_cur);
                return rt_workspace_fail_diag(
                    ws, &diag, LITENPU_ERR_ARENA_TOO_SMALL);
            }
            rt_diag_reset(&diag);
            diag.code = rc;
            diag.section_id = LP_SECTION_ID_BUFFERS;
            diag.required_bytes = want;
            diag.available_bytes = avail_cur;
            return rt_workspace_fail_diag(ws, &diag, rc);
        }
    }

    /* Commit: publish pending generations, owner token, extra BO and accounting. */
    for (i = 0u; i < ws->slot_count; ++i) {
        litenpu_rt_slot_t *slot = &slots[i];
        if (litenpu_rt_owner_is_model_owned(slot->owner_class) ||
            slot->bo == NULL || slot->bo_generation != 0u) {
            continue;
        }
        slot->bo_generation = slot->bo->generation;
    }
    if (new_extra != NULL) {
        ws->onchip_extra_bo = new_extra;
        ws->onchip_extra_generation = new_extra->generation;
        new_extra = NULL;
    }
    if (owner_claimed || owner_from_live) {
        ws->onchip_owner_id = owner_id;
        ws->onchip_owner_epoch = owner_epoch;
    }
    {
        uint64_t reserved = 0ULL;
        for (i = 0u; i < ws->slot_count; ++i) {
            litenpu_bo_t *bo;
            if (litenpu_rt_owner_is_model_owned(slots[i].owner_class) ||
                slots[i].space_id != (uint8_t)LP_HWD_SPACE_ONCHIP) {
                continue;
            }
            bo = rt_ws_slot_bo_live(&slots[i]);
            if (bo != NULL) {
                if (!rt_add_u64_safe(reserved, bo->alloc_bytes, &reserved)) {
                    reserved = UINT64_MAX;
                }
            }
        }
        if (ws->onchip_extra_bo != NULL &&
            rt_bo_generation_matches(ws->onchip_extra_bo,
                                     ws->onchip_extra_generation) &&
            ws->onchip_extra_bo->space_id ==
                (uint8_t)LP_HWD_SPACE_ONCHIP) {
            if (!rt_add_u64_safe(reserved, ws->onchip_extra_bo->alloc_bytes,
                                 &reserved)) {
                reserved = UINT64_MAX;
            }
        }
        ws->onchip_reserved_bytes = reserved;
        ws->onchip_remaining_bytes =
            litenpu_onchip_avail_bytes(dev, ws->core_id);
    }
    rt_diag_reset(&diag);
    ws->diag = diag;
    ws->lifecycle_state = (uint8_t)LITENPU_RT_WS_STATE_READY;
    if (ws->sync_state != NULL) {
        ws->sync_state->bind_valid = false;
        ws->sync_state->bind_epoch_valid = false;
        ws->sync_state->bind_slot_count = 0u;
        rt_ws_sync_bump_bind_version(ws->sync_state);
        rt_ws_sync_bump_mutation_generation(ws->sync_state);
    }
    ws->bo_epoch_seen = litenpu_dev_bo_epoch_load(dev);
    ws->bo_epoch_valid = true;
    return LITENPU_OK;
}

static int rt_workspace_recover_attempt(litenpu_rt_workspace_t *ws)
{
    litenpu_device_t *dev;
    int               rc;

    if (ws == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (!ws->initialized || ws->dev == NULL || ws->model == NULL) {
        return LITENPU_ERR_INVALID_ARG;
    }
    dev = ws->dev;
    litenpu_dev_admission_lock(dev);
    rc = rt_workspace_recover_locked(ws);
    litenpu_dev_admission_unlock(dev);
    return rc;
}

static bool rt_geometry_matches(const lp_hw_geometry_t *model_geom,
                                const lp_hw_geometry_t *core_geom)
{
    return (model_geom->tile_m == core_geom->tile_m &&
            model_geom->tile_n == core_geom->tile_n &&
            model_geom->tile_k == core_geom->tile_k &&
            model_geom->simd_k == core_geom->simd_k &&
            model_geom->lanes_n == core_geom->lanes_n &&
            model_geom->dma_bus_width == core_geom->dma_bus_width &&
            model_geom->onchip_arena_bytes == core_geom->onchip_arena_bytes);
}

static int rt_workspace_eval_core(
    litenpu_device_t         *dev,
    const litenpu_rt_model_t *model,
    const litenpu_device_info_t *dinfo,
    uint32_t                  core,
    litenpu_core_caps_t      *caps,
    lp_hw_geometry_t         *geom,
    uint64_t                 *avail_onchip,
    lp_load_diag_t           *diag)
{
    uint64_t avail_features;
    int      rc;

    litenpu_drv_memzero(caps, sizeof(*caps));
    rc = litenpu_get_core_caps(dev, core, caps);
    if (rc != LITENPU_OK) {
        rt_diag_reset(diag);
        diag->code = rc;
        return rc;
    }
    litenpu_drv_memzero(geom, sizeof(*geom));
    rc = litenpu_v6_geometry_from_caps(caps, geom);
    if (rc != LITENPU_OK) {
        rt_diag_reset(diag);
        diag->code = rc;
        return rc;
    }
    avail_features = (uint64_t)(caps->feature_mask & dinfo->feature_mask);
    if (((uint64_t)model->loaded.header.required_features & ~avail_features) != 0ULL) {
        rt_diag_reset(diag);
        diag->code = LITENPU_ERR_HW_CAPS_MISMATCH;
        diag->expected = (uint64_t)model->loaded.header.required_features;
        diag->actual = avail_features;
        return LITENPU_ERR_HW_CAPS_MISMATCH;
    }
    if (!rt_geometry_matches(&model->loaded.header.hw_geometry, geom)) {
        rt_diag_reset(diag);
        diag->code = LITENPU_ERR_HW_CAPS_MISMATCH;
        diag->expected = model->loaded.header.hw_geometry.hash;
        diag->actual = geom->hash;
        return LITENPU_ERR_HW_CAPS_MISMATCH;
    }
    if (avail_onchip != NULL) {
        *avail_onchip = litenpu_onchip_avail_bytes(dev, core);
    }
    return LITENPU_OK;
}

/*
 * Deterministic core affinity selection:
 *   - explicit context `preferred_core` is a hard affinity (no migration/fallback);
 *   - `CORE_ANY` uses model preference/chosen core as start; for ONCHIP plans it scans all
 *     compatible cores deterministically (start, start+1, ... wrap) and picks the first with
 *     enough per-core ONCHIP capacity; explicit-core capacity exhaustion fails with
 *     deterministic `ARENA_TOO_SMALL` required/available bytes.
 */
static int rt_workspace_select_core(
    litenpu_device_t            *dev,
    const litenpu_rt_model_t    *model,
    const litenpu_device_info_t *dinfo,
    uint32_t                     preferred_core,
    uint64_t                     want_onchip,
    uint32_t                    *core_out,
    litenpu_core_caps_t         *caps_out,
    uint64_t                    *avail_out,
    lp_load_diag_t              *diag)
{
    litenpu_core_caps_t caps;
    lp_hw_geometry_t    geom;
    uint64_t            avail = 0ULL;
    uint32_t            num_cores = litenpu_get_num_cores(dev);
    uint32_t            start;
    bool                explicit_core = (preferred_core != LITENPU_CORE_ANY);
    int                 rc;

    if (num_cores == 0u) {
        rt_diag_reset(diag);
        diag->code = LITENPU_ERR_INVALID_ARG;
        return LITENPU_ERR_INVALID_ARG;
    }
    if (explicit_core) {
        start = preferred_core;
    } else if (model->preferred_core != LITENPU_CORE_ANY) {
        start = model->preferred_core;
    } else {
        start = model->core_id;
    }
    if (start >= num_cores) {
        rt_diag_reset(diag);
        diag->code = LITENPU_ERR_INVALID_ARG;
        return LITENPU_ERR_INVALID_ARG;
    }

    if (explicit_core || want_onchip == 0ULL) {
        lp_load_diag_t local_diag;
        rt_diag_reset(&local_diag);
        rc = rt_workspace_eval_core(dev, model, dinfo, start, &caps, &geom,
                                    &avail, &local_diag);
        if (rc != LITENPU_OK) {
            if (diag != NULL) {
                *diag = local_diag;
            }
            return rc;
        }
        if (want_onchip > avail) {
            rt_diag_onchip_fail(diag, LITENPU_ERR_ARENA_TOO_SMALL,
                                want_onchip, avail);
            return LITENPU_ERR_ARENA_TOO_SMALL;
        }
        if (core_out != NULL) {
            *core_out = start;
        }
        if (caps_out != NULL) {
            *caps_out = caps;
        }
        if (avail_out != NULL) {
            *avail_out = avail;
        }
        return LITENPU_OK;
    }

    {
        bool          compatible = false;
        bool          have_first_err = false;
        int           first_rc = LITENPU_ERR_HW_CAPS_MISMATCH;
        lp_load_diag_t first_diag;
        uint64_t      max_avail = 0ULL;
        uint32_t      offset;

        rt_diag_reset(&first_diag);
        for (offset = 0u; offset < num_cores; ++offset) {
            uint32_t core = start + offset;
            lp_load_diag_t local_diag;
            if (core >= num_cores) {
                core -= num_cores;
            }
            rt_diag_reset(&local_diag);
            rc = rt_workspace_eval_core(dev, model, dinfo, core, &caps, &geom,
                                        &avail, &local_diag);
            if (rc != LITENPU_OK) {
                if (!have_first_err) {
                    first_rc = rc;
                    first_diag = local_diag;
                    have_first_err = true;
                }
                continue;
            }
            compatible = true;
            if (avail > max_avail) {
                max_avail = avail;
            }
            if (avail >= want_onchip) {
                if (core_out != NULL) {
                    *core_out = core;
                }
                if (caps_out != NULL) {
                    *caps_out = caps;
                }
                if (avail_out != NULL) {
                    *avail_out = avail;
                }
                return LITENPU_OK;
            }
        }
        if (compatible) {
            rt_diag_onchip_fail(diag, LITENPU_ERR_ARENA_TOO_SMALL,
                                want_onchip, max_avail);
            return LITENPU_ERR_ARENA_TOO_SMALL;
        }
        if (diag != NULL) {
            *diag = first_diag;
        }
        return have_first_err ? first_rc : LITENPU_ERR_HW_CAPS_MISMATCH;
    }
}

/*
 * Return true when any compatible core can still host the requested ONCHIP
 * reservation. Used to preserve explicit-core hard-affinity semantics: an
 * explicit core that is full while another compatible core still has enough
 * ONCHIP capacity fails deterministically with ARENA_TOO_SMALL instead of
 * silently migrating or falling back.
 */
static bool rt_workspace_other_core_fits_onchip(
    litenpu_device_t            *dev,
    const litenpu_rt_model_t    *model,
    const litenpu_device_info_t *dinfo,
    uint64_t                     want_onchip)
{
    uint32_t num_cores = litenpu_get_num_cores(dev);
    uint32_t core;

    for (core = 0u; core < num_cores; ++core) {
        litenpu_core_caps_t caps;
        lp_hw_geometry_t    geom;
        uint64_t            avail = 0ULL;
        lp_load_diag_t      local_diag;
        litenpu_drv_memzero(&caps, sizeof(caps));
        litenpu_drv_memzero(&geom, sizeof(geom));
        rt_diag_reset(&local_diag);
        if (rt_workspace_eval_core(dev, model, dinfo, core, &caps, &geom,
                                    &avail, &local_diag) != LITENPU_OK) {
            continue;
        }
        if (avail >= want_onchip) {
            return true;
        }
    }
    return false;
}

/*
 * Deterministic fallback core selection when ONCHIP capacity is exhausted but the
 * workspace may transparently fall back to a DDR ARENA BO. Explicit core affinity is
 * still hard; `CORE_ANY` scans compatible cores from the model preference/selection
 * and picks the compatible core with the most remaining ONCHIP space (ties keep the
 * earliest core in scan order). Compatibility failures still return their exact
 * validation diagnostics.
 */
static int rt_workspace_select_core_fallback(
    litenpu_device_t            *dev,
    const litenpu_rt_model_t    *model,
    const litenpu_device_info_t *dinfo,
    uint32_t                     preferred_core,
    uint32_t                    *core_out,
    litenpu_core_caps_t         *caps_out,
    uint64_t                    *avail_out,
    lp_load_diag_t              *diag)
{
    litenpu_core_caps_t caps;
    lp_hw_geometry_t    geom;
    uint64_t            avail = 0ULL;
    uint32_t            num_cores = litenpu_get_num_cores(dev);
    uint32_t            start;
    uint32_t            best_core = 0u;
    litenpu_core_caps_t best_caps;
    uint64_t            best_avail = 0ULL;
    bool                have_best = false;
    bool                have_first_err = false;
    int                 first_rc = LITENPU_ERR_HW_CAPS_MISMATCH;
    lp_load_diag_t      first_diag;
    int                 rc;

    if (diag != NULL) {
        rt_diag_reset(diag);
    }
    if (num_cores == 0u) {
        rt_diag_reset(diag);
        if (diag != NULL) {
            diag->code = LITENPU_ERR_INVALID_ARG;
        }
        return LITENPU_ERR_INVALID_ARG;
    }
    if (preferred_core != LITENPU_CORE_ANY) {
        start = preferred_core;
    } else if (model->preferred_core != LITENPU_CORE_ANY) {
        start = model->preferred_core;
    } else {
        start = model->core_id;
    }
    if (start >= num_cores) {
        rt_diag_reset(diag);
        if (diag != NULL) {
            diag->code = LITENPU_ERR_INVALID_ARG;
        }
        return LITENPU_ERR_INVALID_ARG;
    }
    litenpu_drv_memzero(&best_caps, sizeof(best_caps));
    if (preferred_core != LITENPU_CORE_ANY) {
        rc = rt_workspace_eval_core(dev, model, dinfo, start, &caps, &geom,
                                    &avail, diag);
        if (rc != LITENPU_OK) {
            return rc;
        }
        if (core_out != NULL) {
            *core_out = start;
        }
        if (caps_out != NULL) {
            *caps_out = caps;
        }
        if (avail_out != NULL) {
            *avail_out = avail;
        }
        return LITENPU_OK;
    }
    rt_diag_reset(&first_diag);
    {
        uint32_t offset;
        for (offset = 0u; offset < num_cores; ++offset) {
            uint32_t        core = start + offset;
            lp_load_diag_t  local_diag;
            if (core >= num_cores) {
                core -= num_cores;
            }
            rt_diag_reset(&local_diag);
            rc = rt_workspace_eval_core(dev, model, dinfo, core, &caps, &geom,
                                        &avail, &local_diag);
            if (rc != LITENPU_OK) {
                if (!have_first_err) {
                    first_rc = rc;
                    first_diag = local_diag;
                    have_first_err = true;
                }
                continue;
            }
            if (!have_best || avail > best_avail) {
                have_best = true;
                best_core = core;
                best_caps = caps;
                best_avail = avail;
            }
        }
    }
    if (!have_best) {
        if (diag != NULL) {
            *diag = first_diag;
        }
        return have_first_err ? first_rc : LITENPU_ERR_HW_CAPS_MISMATCH;
    }
    if (core_out != NULL) {
        *core_out = best_core;
    }
    if (caps_out != NULL) {
        *caps_out = best_caps;
    }
    if (avail_out != NULL) {
        *avail_out = best_avail;
    }
    return LITENPU_OK;
}

int litenpu_rt_workspace_init(
    litenpu_rt_workspace_t           *ws,
    litenpu_device_t                 *dev,
    litenpu_rt_model_t               *model,
    const litenpu_rt_workspace_cfg_t *cfg)
{
    litenpu_rt_workspace_cfg_t eff_cfg;
    lp_load_diag_t diag;
    litenpu_device_info_t dinfo;
    litenpu_core_caps_t caps;
    litenpu_rt_slot_t *slots;
    uint64_t required = 0ULL;
    uint64_t device_required = 0ULL;
    uint64_t available_snapshot = 0ULL;
    uint64_t want_onchip = 0ULL;
    uint64_t onchip_slot_total = 0ULL;
    uint64_t onchip_reserved = 0ULL;
    uint64_t onchip_fallback_bytes = 0ULL;
    uint64_t onchip_fallback_slot_bytes = 0ULL;
    uint64_t avail_before = 0ULL;
    uint64_t avail_after = 0ULL;
    uint32_t onchip_fallback_mask = 0u;
    bool     onchip_fallback_seen = false;
    uint32_t chosen_core = 0u;
    uint32_t count;
    uint32_t i;
    int32_t fallback_slot = -1;
    int32_t merge_sibling = -1;
    uint64_t merge_sibling_alloc = 0ULL;
    uint64_t merge_fallback_alloc = 0ULL;
    bool have_onchip_slot = false;
    bool need_onchip_extra = false;
    bool fallback_active = false;
    bool extra_skipped = false;
    size_t scratch_need = 0u;
    int rc;

    if (ws == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    litenpu_drv_memzero(ws, sizeof(*ws));
    rt_diag_reset(&diag);
    if (dev == NULL || model == NULL) {
        rt_diag_reset(&diag);
        diag.code = LITENPU_ERR_NULL_PTR;
        ws->diag = diag;
        return LITENPU_ERR_NULL_PTR;
    }
    ws->dev = dev;
    ws->model = model;
    if (cfg != NULL) {
        litenpu_drv_memcpy(&eff_cfg, cfg, sizeof(eff_cfg));
    } else {
        litenpu_rt_workspace_cfg_init_default(&eff_cfg);
    }
    ws->sync_state = eff_cfg.sync_state;
    if (ws->sync_state == NULL) {
        rt_diag_reset(&diag);
        diag.code = LITENPU_ERR_NULL_PTR;
        ws->diag = diag;
        goto fail_cleanup;
    }
    litenpu_drv_memzero(ws->sync_state, sizeof(*ws->sync_state));
    if (!model->initialized || model->dev != dev || model->loaded.pkg == NULL) {
        rt_diag_reset(&diag);
        diag.code = LITENPU_ERR_INVALID_ARG;
        ws->diag = diag;
        goto fail_cleanup;
    }
    count = model->slot_count;
    if (count <= LITENPU_RT_MAX_SLOTS) {
        slots = ws->slots_static;
        litenpu_drv_memzero(slots, (size_t)LITENPU_RT_MAX_SLOTS * sizeof(*slots));
    } else if (dev->hooks.host_alloc != NULL && dev->hooks.host_free != NULL) {
        uint64_t bytes64 = 0ULL;
        size_t bytes;
        void *mem;
        if (!rt_mul_u64_safe((uint64_t)count, (uint64_t)sizeof(*slots), &bytes64)) {
            rt_diag_admission_fail(&diag, LITENPU_ERR_NO_MEM, bytes64, 0ULL);
            ws->diag = diag;
            goto fail_cleanup;
        }
        rc = rt_size_from_u64(bytes64, &bytes);
        if (rc != LITENPU_OK) {
            rt_diag_admission_fail(&diag, rc, bytes64, 0ULL);
            ws->diag = diag;
            goto fail_cleanup;
        }
        mem = dev->hooks.host_alloc(dev->hooks.user_ctx, bytes, 64u);
        if (mem == NULL) {
            rt_diag_admission_fail(&diag, LITENPU_ERR_NO_MEM, bytes64, 0ULL);
            ws->diag = diag;
            goto fail_cleanup;
        }
        ws->slots_dyn = (litenpu_rt_slot_t *)mem;
        ws->slots_heap_allocated = true;
        slots = ws->slots_dyn;
        litenpu_drv_memzero(slots, bytes);
    } else {
        rt_diag_reset(&diag);
        diag.code = LITENPU_ERR_POOL_EXHAUSTED;
        diag.section_id = LP_SECTION_ID_BUFFERS;
        diag.expected = (uint64_t)LITENPU_RT_MAX_SLOTS;
        diag.actual = (uint64_t)count;
        ws->diag = diag;
        goto fail_cleanup;
    }
    ws->slot_count = count;

    for (i = 0u; i < count; ++i) {
        const litenpu_rt_slot_t *ms = litenpu_rt_model_get_slot(model, i);
        litenpu_rt_slot_t *slot = &slots[i];
        uint64_t total = 0ULL;
        uint64_t aligned = 0ULL;

        if (ms == NULL) {
            rt_diag_reset(&diag);
            diag.code = LITENPU_ERR_BAD_PACKAGE;
            ws->diag = diag;
            goto fail_cleanup;
        }
        slot->slot            = ms->slot;
        slot->owner_class     = ms->owner_class;
        slot->space_id        = ms->space_id;
        slot->layout_onchip   = ms->layout_onchip;
        slot->reserved1       = 0u;
        slot->copies          = ms->copies;
        slot->bo_generation   = 0u;
        slot->plan_size_bytes = ms->plan_size_bytes;
        slot->size_bytes      = ms->plan_size_bytes;
        slot->bo_size_bytes   = 0ULL;
        slot->alloc_bytes     = 0ULL;
        slot->reserved1 = 0u;
        slot->bo              = NULL;

        if (litenpu_rt_owner_is_model_owned(ms->owner_class)) {
            continue;
        }
        if (!rt_mul_u64_safe(ms->plan_size_bytes, (uint64_t)ms->copies, &total)) {
            rt_diag_reset(&diag);
            diag.code = LITENPU_ERR_NO_MEM;
            diag.section_id = LP_SECTION_ID_BUFFERS;
            diag.expected = UINT64_MAX;
            diag.actual = ms->plan_size_bytes;
            ws->diag = diag;
            goto fail_cleanup;
        }
        if (total == 0ULL) {
            continue;
        }
        if (!rt_pad64_safe(total, &aligned)) {
            rt_diag_admission_fail(&diag, LITENPU_ERR_NO_MEM, total, 0ULL);
            ws->diag = diag;
            goto fail_cleanup;
        }
        slot->bo_size_bytes = total;
        slot->alloc_bytes   = aligned;
        if (slot->space_id == (uint8_t)LP_HWD_SPACE_ONCHIP) {
            have_onchip_slot = true;
            if (!rt_add_u64_safe(onchip_slot_total, aligned, &onchip_slot_total)) {
                rt_diag_admission_fail(&diag, LITENPU_ERR_NO_MEM, UINT64_MAX, 0ULL);
                ws->diag = diag;
                goto fail_cleanup;
            }
        } else {
            if (!rt_add_u64_safe(device_required, aligned, &device_required)) {
                rt_diag_admission_fail(&diag, LITENPU_ERR_NO_MEM, UINT64_MAX, 0ULL);
                ws->diag = diag;
                goto fail_cleanup;
            }
        }
    }

    want_onchip = model->onchip_required_bytes;
    if (have_onchip_slot) {
        if (onchip_slot_total > want_onchip) {
            want_onchip = onchip_slot_total;
        }
        if (want_onchip > onchip_slot_total) {
            /* Single ONCHIP slot BO must cover the full plan-declared per-core reservation. */
            for (i = 0u; i < count; ++i) {
                if (litenpu_rt_owner_is_model_owned(slots[i].owner_class) ||
                    slots[i].space_id != (uint8_t)LP_HWD_SPACE_ONCHIP ||
                    slots[i].bo_size_bytes == 0ULL) {
                    continue;
                }
                slots[i].bo_size_bytes = want_onchip;
                if (!rt_pad64_safe(want_onchip, &slots[i].alloc_bytes)) {
                    rt_diag_admission_fail(&diag, LITENPU_ERR_NO_MEM, want_onchip, 0ULL);
                    ws->diag = diag;
                    goto fail_cleanup;
                }
                break;
            }
            onchip_slot_total = 0ULL;
            for (i = 0u; i < count; ++i) {
                if (!litenpu_rt_owner_is_model_owned(slots[i].owner_class) &&
                    slots[i].space_id == (uint8_t)LP_HWD_SPACE_ONCHIP) {
                    if (!rt_add_u64_safe(onchip_slot_total, slots[i].alloc_bytes,
                                         &onchip_slot_total)) {
                        rt_diag_admission_fail(&diag, LITENPU_ERR_NO_MEM, UINT64_MAX, 0ULL);
                        ws->diag = diag;
                        goto fail_cleanup;
                    }
                }
            }
            if (onchip_slot_total > want_onchip) {
                want_onchip = onchip_slot_total;
            }
        }
        required = device_required;
        if (!rt_add_u64_safe(required, onchip_slot_total, &required)) {
            rt_diag_admission_fail(&diag, LITENPU_ERR_NO_MEM, UINT64_MAX, 0ULL);
            ws->diag = diag;
            goto fail_cleanup;
        }
    } else {
        uint64_t extra_alloc = 0ULL;
        need_onchip_extra = (want_onchip > 0ULL);
        required = device_required;
        if (need_onchip_extra) {
            if (!rt_pad64_safe(want_onchip, &extra_alloc)) {
                rt_diag_admission_fail(&diag, LITENPU_ERR_NO_MEM, want_onchip, 0ULL);
                ws->diag = diag;
                goto fail_cleanup;
            }
            if (!rt_add_u64_safe(required, extra_alloc, &required)) {
                rt_diag_admission_fail(&diag, LITENPU_ERR_NO_MEM, UINT64_MAX, 0ULL);
                ws->diag = diag;
                goto fail_cleanup;
            }
        }
    }

    {
        uint64_t scratch_need64 = eff_cfg.scratch_bytes;
        if (scratch_need64 == 0ULL) {
            scratch_need64 = (uint64_t)model->loaded.templates_bytes;
        }
        rc = rt_size_from_u64(scratch_need64, &scratch_need);
        if (rc != LITENPU_OK) {
            rt_diag_reset(&diag);
            diag.code = rc;
            diag.required_bytes = scratch_need64;
            ws->diag = diag;
            goto fail_cleanup;
        }
        if (eff_cfg.static_scratch_buf != NULL) {
            if (eff_cfg.static_scratch_bytes < scratch_need) {
                rt_diag_reset(&diag);
                diag.code = LITENPU_ERR_ARENA_TOO_SMALL;
                diag.required_bytes = (uint64_t)scratch_need;
                diag.available_bytes = (uint64_t)eff_cfg.static_scratch_bytes;
                ws->diag = diag;
                goto fail_cleanup;
            }
            ws->scratch = (uint8_t *)eff_cfg.static_scratch_buf;
            ws->scratch_bytes = eff_cfg.static_scratch_bytes;
            ws->scratch_required_bytes = scratch_need;
            ws->scratch_heap_allocated = false;
        } else if (scratch_need > 0u) {
            if (dev->hooks.host_alloc == NULL || dev->hooks.host_free == NULL) {
                rt_diag_reset(&diag);
                diag.code = LITENPU_ERR_NO_MEM;
                diag.required_bytes = (uint64_t)scratch_need;
                ws->diag = diag;
                goto fail_cleanup;
            }
            ws->scratch = (uint8_t *)dev->hooks.host_alloc(
                dev->hooks.user_ctx, scratch_need, 64u);
            if (ws->scratch == NULL) {
                rt_diag_reset(&diag);
                diag.code = LITENPU_ERR_NO_MEM;
                diag.required_bytes = (uint64_t)scratch_need;
                ws->diag = diag;
                goto fail_cleanup;
            }
            ws->scratch_bytes = scratch_need;
            ws->scratch_required_bytes = scratch_need;
            ws->scratch_heap_allocated = true;
        }
    }

    /*
     * Serialize the complete device-memory transaction: current-capacity
     * admission check, all workspace BO allocations, and rollback on failure.
     * Host scratch/slots allocations above happen before acquiring the lock;
     * host cleanup runs in `fail_cleanup` after the lock is released.
     */
    litenpu_dev_admission_lock(dev);
    litenpu_drv_memzero(&dinfo, sizeof(dinfo));
    rc = litenpu_get_device_info(dev, &dinfo);
    if (rc != LITENPU_OK) {
        rt_diag_reset(&diag);
        diag.code = rc;
        litenpu_dev_admission_unlock(dev);
        goto fail_cleanup;
    }
    litenpu_drv_memzero(&caps, sizeof(caps));
    if (eff_cfg.force_ddr_workspace) {
        /* Host CPU / FORCE_CPU executes every step through host pointers, so
         * planned ONCHIP workspace slots are admitted directly as DDR ARENA
         * fallback without requiring per-core ONCHIP capacity. */
        fallback_active = true;
    }
    rc = rt_workspace_select_core(dev, model, &dinfo, eff_cfg.preferred_core,
                                  eff_cfg.force_ddr_workspace ? 0ULL : want_onchip,
                                  &chosen_core, &caps, &avail_before, &diag);
    if (rc != LITENPU_OK) {
        if (!eff_cfg.force_ddr_workspace &&
            rc == LITENPU_ERR_ARENA_TOO_SMALL && want_onchip > 0ULL &&
            eff_cfg.allow_onchip_ddr_fallback &&
            !rt_workspace_other_core_fits_onchip(dev, model, &dinfo, want_onchip)) {
            litenpu_drv_memzero(&caps, sizeof(caps));
            rc = rt_workspace_select_core_fallback(
                dev, model, &dinfo, eff_cfg.preferred_core,
                &chosen_core, &caps, &avail_before, &diag);
            if (rc == LITENPU_OK) {
                fallback_active = true;
            }
        }
        if (rc != LITENPU_OK) {
            litenpu_dev_admission_unlock(dev);
            goto fail_cleanup;
        }
    }
    if (fallback_active) {
        if (have_onchip_slot) {
            for (i = 0u; i < count; ++i) {
                litenpu_rt_slot_t *slot = &slots[i];
                if (litenpu_rt_owner_is_model_owned(slot->owner_class) ||
                    slot->bo_size_bytes == 0ULL ||
                    slot->space_id != (uint8_t)LP_HWD_SPACE_ONCHIP) {
                    continue;
                }
                if (!rt_add_u64_safe(device_required, slot->alloc_bytes,
                                     &device_required) ||
                    !rt_add_u64_safe(onchip_fallback_bytes, slot->alloc_bytes,
                                     &onchip_fallback_bytes)) {
                    rt_diag_admission_fail(&diag, LITENPU_ERR_NO_MEM,
                                           UINT64_MAX, 0ULL);
                    litenpu_dev_admission_unlock(dev);
                    goto fail_cleanup;
                }
                slot->space_id            = (uint8_t)LP_HWD_SPACE_ARENA;
                slot->layout_onchip       = 0u;
                slot->reserved1 = 1u;
                if (i < 32u) {
                    onchip_fallback_mask = (uint32_t)(onchip_fallback_mask |
                                                       (1u << i));
                }
                if (slot->bo_size_bytes > onchip_fallback_slot_bytes) {
                    onchip_fallback_slot_bytes = slot->bo_size_bytes;
                }
                onchip_fallback_seen = true;
            }
            need_onchip_extra = false;
        } else if (need_onchip_extra) {
            /* No mapped ONCHIP slot needs the extra reservation; skip it on DDR fallback. */
            need_onchip_extra = false;
            extra_skipped = true;
        }
    }
    if ((have_onchip_slot && !fallback_active) || need_onchip_extra) {
        /* Claim one explicit owner incarnation for all ONCHIP BOs of this workspace. */
        rc = litenpu_onchip_owner_claim(dev, &ws->onchip_owner_id,
                                        &ws->onchip_owner_epoch);
        if (rc != LITENPU_OK) {
            litenpu_dev_admission_unlock(dev);
            goto fail_cleanup;
        }
    }
    ws->preferred_core = eff_cfg.preferred_core;
    ws->core_id = chosen_core;
    ws->caps = caps;
    ws->onchip_required_bytes = want_onchip;
    ws->onchip_available_bytes = (want_onchip > 0ULL) ? avail_before : caps.onchip_bytes;
    ws->onchip_reserved_bytes = 0ULL;
    ws->onchip_remaining_bytes = avail_before;
    ws->onchip_fallback_bytes = onchip_fallback_bytes;
    ws->onchip_fallback_slot_bytes = onchip_fallback_slot_bytes;
    ws->onchip_fallback_mask  = onchip_fallback_mask;
    ws->onchip_ddr_fallback   = (onchip_fallback_seen || extra_skipped) ? 1u : 0u;
    ws->onchip_extra_skipped  = extra_skipped ? 1u : 0u;
    ws->allow_onchip_ddr_fallback = eff_cfg.allow_onchip_ddr_fallback ? 1u : 0u;

    if (onchip_fallback_seen) {
        for (i = 0u; i < count; ++i) {
            if (slots[i].reserved1 != 0u &&
                slots[i].bo_size_bytes > 0ULL) {
                fallback_slot = (int32_t)i;
                break;
            }
        }
    }
    if (fallback_slot >= 0) {
        for (i = 0u; i < count; ++i) {
            if ((int32_t)i == fallback_slot ||
                litenpu_rt_owner_is_model_owned(slots[i].owner_class) ||
                slots[i].bo_size_bytes == 0ULL ||
                slots[i].reserved1 != 0u ||
                slots[i].space_id != (uint8_t)LP_HWD_SPACE_ARENA) {
                continue;
            }
            merge_sibling = (int32_t)i;
            break;
        }
        if (merge_sibling >= 0) {
            merge_sibling_alloc = slots[merge_sibling].alloc_bytes;
            merge_fallback_alloc = slots[fallback_slot].alloc_bytes;
            if (!rt_add_u64_safe(merge_sibling_alloc, merge_fallback_alloc,
                                 &slots[merge_sibling].alloc_bytes)) {
                rt_diag_admission_fail(&diag, LITENPU_ERR_NO_MEM,
                                       UINT64_MAX, 0ULL);
                litenpu_dev_admission_unlock(dev);
                goto fail_cleanup;
            }
            slots[merge_sibling].bo_size_bytes = slots[merge_sibling].alloc_bytes;
        }
    }

    if (device_required > dinfo.mem_total_bytes) {
        rt_diag_admission_fail(&diag, LITENPU_ERR_NO_MEM, device_required, dinfo.mem_total_bytes);
        litenpu_dev_admission_unlock(dev);
        goto fail_cleanup;
    }
    if (device_required > dinfo.mem_free_bytes) {
        rt_diag_admission_fail(&diag, LITENPU_ERR_NO_MEM, device_required, dinfo.mem_free_bytes);
        litenpu_dev_admission_unlock(dev);
        goto fail_cleanup;
    }
    available_snapshot = dinfo.mem_free_bytes;

    for (i = 0u; i < count; ++i) {
        litenpu_rt_slot_t *slot = &slots[i];
        if (litenpu_rt_owner_is_model_owned(slot->owner_class) ||
            slot->bo_size_bytes == 0ULL) {
            continue;
        }
        if (slot->reserved1 != 0u && merge_sibling >= 0) {
            /* Created as a subview of the DDR ARENA sibling root below. */
            continue;
        }
        if (slot->space_id == (uint8_t)LP_HWD_SPACE_ONCHIP) {
            uint64_t avail_cur = litenpu_onchip_avail_bytes(dev, chosen_core);
            rc = litenpu_onchip_alloc_owned(dev, chosen_core, slot->bo_size_bytes,
                                            ws->onchip_owner_id,
                                            ws->onchip_owner_epoch,
                                            &slot->bo);
            if (rc != LITENPU_OK) {
                if (rc == LITENPU_ERR_NO_MEM) {
                    rt_diag_onchip_fail(&diag, LITENPU_ERR_ARENA_TOO_SMALL,
                                        want_onchip, avail_cur);
                } else {
                    rt_diag_reset(&diag);
                    diag.code = rc;
                    diag.section_id = LP_SECTION_ID_EXEC_PLAN;
                    diag.expected = slot->bo_size_bytes;
                    diag.actual = avail_cur;
                    diag.required_bytes = slot->bo_size_bytes;
                    diag.available_bytes = avail_cur;
                    diag.required_onchip_bytes = rt_clamp_u32(slot->bo_size_bytes);
                    diag.available_onchip_bytes = rt_clamp_u32(avail_cur);
                }
                rt_workspace_free_slot_bos(ws, slots);
                litenpu_dev_admission_unlock(dev);
                goto fail_cleanup;
            }
            if (slot->bo == NULL || slot->bo->host_ptr != NULL) {
                rt_diag_reset(&diag);
                diag.code = LITENPU_ERR_INVALID_ARG;
                rt_workspace_free_slot_bos(ws, slots);
                litenpu_dev_admission_unlock(dev);
                goto fail_cleanup;
            }
            slot->bo_generation = slot->bo->generation;
            onchip_reserved += slot->bo->alloc_bytes;
        } else {
            rc = litenpu_bo_alloc(dev,
                                  (litenpu_bo_partition_t)slot->space_id,
                                  slot->bo_size_bytes,
                                  &slot->bo);
            if (rc != LITENPU_OK) {
                litenpu_drv_memzero(&dinfo, sizeof(dinfo));
                rt_diag_admission_fail(&diag, rc, device_required,
                                       (litenpu_get_device_info(dev, &dinfo) == LITENPU_OK)
                                           ? dinfo.mem_free_bytes
                                           : 0ULL);
                rt_workspace_free_slot_bos(ws, slots);
                litenpu_dev_admission_unlock(dev);
                goto fail_cleanup;
            }
            slot->bo_generation = slot->bo->generation;
            if (merge_sibling >= 0 && (int32_t)i == merge_sibling) {
                litenpu_rt_slot_t *fb = &slots[fallback_slot];
                rc = litenpu_bo_subview(dev, slot->bo, merge_sibling_alloc,
                                        fb->bo_size_bytes, &fb->bo);
                if (rc != LITENPU_OK || fb->bo == NULL) {
                    if (rc == LITENPU_OK) {
                        rc = LITENPU_ERR_NO_MEM;
                    }
                    litenpu_drv_memzero(&dinfo, sizeof(dinfo));
                    rt_diag_admission_fail(&diag, rc, device_required,
                                           (litenpu_get_device_info(dev, &dinfo) == LITENPU_OK)
                                               ? dinfo.mem_free_bytes
                                               : 0ULL);
                    rt_workspace_free_slot_bos(ws, slots);
                    litenpu_dev_admission_unlock(dev);
                    goto fail_cleanup;
                }
                fb->bo_generation = fb->bo->generation;
            }
        }
    }
    if (need_onchip_extra) {
        uint64_t avail_cur = litenpu_onchip_avail_bytes(dev, chosen_core);
        rc = litenpu_onchip_alloc_owned(dev, chosen_core, want_onchip,
                                        ws->onchip_owner_id,
                                        ws->onchip_owner_epoch,
                                        &ws->onchip_extra_bo);
        if (rc != LITENPU_OK) {
            if (rc == LITENPU_ERR_NO_MEM) {
                rt_diag_onchip_fail(&diag, LITENPU_ERR_ARENA_TOO_SMALL,
                                    want_onchip, avail_cur);
            } else {
                rt_diag_reset(&diag);
                diag.code = rc;
                diag.section_id = LP_SECTION_ID_EXEC_PLAN;
                diag.expected = want_onchip;
                diag.actual = avail_cur;
                diag.required_bytes = want_onchip;
                diag.available_bytes = avail_cur;
                diag.required_onchip_bytes = rt_clamp_u32(want_onchip);
                diag.available_onchip_bytes = rt_clamp_u32(avail_cur);
            }
            rt_workspace_free_slot_bos(ws, slots);
            litenpu_dev_admission_unlock(dev);
            goto fail_cleanup;
        }
        ws->onchip_extra_generation = ws->onchip_extra_bo->generation;
        onchip_reserved += ws->onchip_extra_bo->alloc_bytes;
    }
    avail_after = litenpu_onchip_avail_bytes(dev, chosen_core);
    litenpu_dev_admission_unlock(dev);
    ws->required_bytes = device_required;
    ws->device_required_bytes = device_required;
    ws->available_bytes = available_snapshot;
    ws->onchip_reserved_bytes = onchip_reserved;
    ws->onchip_remaining_bytes = avail_after;
    rt_diag_reset(&diag);
    ws->diag = diag;
    ws->lifecycle_state = (uint8_t)LITENPU_RT_WS_STATE_READY;
    ws->sync_state->mutation_generation = 1u;
    ws->initialized = true;
    if (eff_cfg.diag_out != NULL) {
        *eff_cfg.diag_out = diag;
    }
    return LITENPU_OK;
fail_cleanup:
    ws->diag = diag;
    ws->required_bytes = device_required;
    rt_workspace_cleanup(ws, true);
    if (eff_cfg.diag_out != NULL) {
        *eff_cfg.diag_out = diag;
    }
    return (diag.code != LITENPU_OK) ? diag.code : LITENPU_ERR_NO_MEM;
}

typedef struct {
    uint32_t      slot;
    bool          demote_onchip;
    uint64_t      base_bytes;
    uint64_t      stride_bytes;
    uint64_t      target_size;
    uint64_t      target_alloc;
    litenpu_bo_t *new_bo;
    litenpu_bo_t *old_bo;
} rt_grow_normal_t;

static int rt_grow_geometry(
    uint64_t base,
    uint32_t slices,
    uint64_t *stride_out,
    uint64_t *target_out,
    uint64_t *alloc_out)
{
    uint64_t stride;
    uint64_t target;
    uint64_t alloc;

    if (base == 0ULL) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if (!rt_pad64_safe(base, &stride) || stride == 0ULL) {
        return LITENPU_ERR_NO_MEM;
    }
    if ((uint64_t)(slices - 1u) > ((UINT64_MAX - base) / stride)) {
        return LITENPU_ERR_NO_MEM;
    }
    target = (uint64_t)(slices - 1u) * stride + base;
    if (!rt_pad64_safe(target, &alloc)) {
        return LITENPU_ERR_NO_MEM;
    }
    *stride_out = stride;
    *target_out = target;
    *alloc_out  = alloc;
    return LITENPU_OK;
}

int litenpu_rt_workspace_grow_slices(litenpu_rt_workspace_t *ws, uint32_t slices)
{
    litenpu_device_t      *dev;
    litenpu_rt_model_t    *model;
    litenpu_rt_slot_t     *slots;
    rt_grow_normal_t       normal[LITENPU_RT_MAX_SLOTS];
    uint32_t               normal_count = 0u;
    int32_t                mix_fb = -1;
    int32_t                mix_sib = -1;
    int32_t                onchip_slot = -1;
    bool                   has_pair = false;
    bool                   pair_grow = false;
    bool                   pair_from_onchip = false;
    uint64_t               pair_base_s = 0ULL;
    uint64_t               pair_base_f = 0ULL;
    uint64_t               pair_pad_s = 0ULL;
    uint64_t               pair_pad_f = 0ULL;
    uint64_t               pair_stride = 0ULL;
    uint64_t               pair_target = 0ULL;
    uint64_t               pair_alloc = 0ULL;
    litenpu_bo_t          *mix_new_root = NULL;
    litenpu_bo_t          *mix_new_fb = NULL;
    uint64_t               peak_need = 0ULL;
    uint64_t               device_delta = 0ULL;
    uint64_t               device_shrink = 0ULL;
    uint64_t               released_onchip = 0ULL;
    litenpu_device_info_t  dinfo;
    lp_load_diag_t         diag;
    uint32_t               i;
    uint32_t               k;
    int                    rc;

    if (ws == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (!ws->initialized || ws->model == NULL || ws->dev == NULL) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (slices == 0u) {
        return LITENPU_ERR_INVALID_ARG;
    }
    /* Grow is a recovery-capable lifecycle operation: recover lost BOs first. */
    if (rt_workspace_is_stale(ws)) {
        return rt_workspace_stale_error(ws);
    }
    rt_diag_reset(&diag);
    ws->diag = diag;
    if (slices == 1u) {
        return LITENPU_OK;
    }
    dev   = ws->dev;
    model = ws->model;
    if (model->slot_count > (uint32_t)LITENPU_RT_MAX_SLOTS) {
        rt_diag_reset(&diag);
        diag.code = LITENPU_ERR_UNSUPPORTED_OP;
        diag.section_id = LP_SECTION_ID_BUFFERS;
        diag.expected = (uint64_t)LITENPU_RT_MAX_SLOTS;
        diag.actual = (uint64_t)model->slot_count;
        ws->diag = diag;
        return LITENPU_ERR_UNSUPPORTED_OP;
    }
    slots = rt_ws_slots_mut(ws);
    if (slots == NULL) {
        return LITENPU_ERR_BAD_PLAN;
    }

    /* Locate an already merged mixed ONCHIP-fallback subview pair. */
    for (i = 0u; i < model->slot_count; ++i) {
        const litenpu_rt_slot_t *ms = litenpu_rt_model_get_slot(model, i);
        litenpu_rt_slot_t       *wss = &slots[i];
        uint32_t                 j;

        if (ms == NULL) {
            return LITENPU_ERR_BAD_PACKAGE;
        }
        if (litenpu_rt_owner_is_model_owned(ms->owner_class)) {
            continue;
        }
        if (wss->bo != NULL && rt_ws_slot_bo_live(wss) != NULL &&
            wss->reserved1 != 0u && wss->bo->is_subview != 0u &&
            wss->bo->parent != NULL) {
            mix_fb = (int32_t)i;
            for (j = 0u; j < model->slot_count; ++j) {
                if (slots[j].bo == wss->bo->parent) {
                    mix_sib = (int32_t)j;
                    break;
                }
            }
            break;
        }
    }

    /* Locate a still-on-CHIP workspace slot (demoted to DDR fallback on grow). */
    for (i = 0u; i < model->slot_count; ++i) {
        const litenpu_rt_slot_t *ms = litenpu_rt_model_get_slot(model, i);
        litenpu_rt_slot_t       *wss = &slots[i];

        if (ms == NULL) {
            return LITENPU_ERR_BAD_PACKAGE;
        }
        if (litenpu_rt_owner_is_model_owned(ms->owner_class)) {
            continue;
        }
        if (wss->space_id == (uint8_t)LP_HWD_SPACE_ONCHIP &&
            wss->bo != NULL && rt_ws_slot_bo_live(wss) != NULL) {
            if (onchip_slot >= 0) {
                rt_diag_reset(&diag);
                diag.code = LITENPU_ERR_UNSUPPORTED_OP;
                diag.section_id = LP_SECTION_ID_BUFFERS;
                ws->diag = diag;
                return LITENPU_ERR_UNSUPPORTED_OP;
            }
            onchip_slot = (int32_t)i;
        }
    }
    if (onchip_slot >= 0 && ws->allow_onchip_ddr_fallback == 0u) {
        rt_diag_reset(&diag);
        diag.code = LITENPU_ERR_UNSUPPORTED_OP;
        diag.section_id = LP_SECTION_ID_BUFFERS;
        ws->diag = diag;
        return LITENPU_ERR_UNSUPPORTED_OP;
    }
    /* An actual ONCHIP slot sharing canonical ARENA space with another
     * workspace slot must merge into that ARENA root like init fallback does. */
    if (mix_fb < 0 && onchip_slot >= 0) {
        for (i = 0u; i < model->slot_count; ++i) {
            const litenpu_rt_slot_t *ms = litenpu_rt_model_get_slot(model, i);
            litenpu_rt_slot_t       *wss = &slots[i];

            if (ms == NULL) {
                return LITENPU_ERR_BAD_PACKAGE;
            }
            if ((int32_t)i == onchip_slot ||
                litenpu_rt_owner_is_model_owned(ms->owner_class)) {
                continue;
            }
            if (wss->reserved1 != 0u || wss->space_id != (uint8_t)LP_HWD_SPACE_ARENA ||
                wss->bo == NULL || rt_ws_slot_bo_live(wss) == NULL ||
                wss->bo_size_bytes == 0ULL) {
                continue;
            }
            mix_fb = onchip_slot;
            mix_sib = (int32_t)i;
            pair_from_onchip = true;
            break;
        }
    }

    if (mix_fb >= 0 && mix_sib >= 0) {
        const litenpu_rt_slot_t *ms_s =
            litenpu_rt_model_get_slot(model, (uint32_t)mix_sib);
        litenpu_rt_slot_t       *sib = &slots[mix_sib];
        litenpu_rt_slot_t       *fb = &slots[mix_fb];

        if (ms_s == NULL || ms_s->plan_size_bytes == 0ULL ||
            ms_s->copies == 0u ||
            ms_s->plan_size_bytes > (UINT64_MAX / (uint64_t)ms_s->copies)) {
            return LITENPU_ERR_BAD_PLAN;
        }
        has_pair = true;
        pair_base_s = ms_s->plan_size_bytes * (uint64_t)ms_s->copies;
        if (pair_from_onchip) {
            pair_base_f = fb->bo_size_bytes;
        } else {
            pair_base_f = ws->onchip_fallback_slot_bytes;
            if (pair_base_f == 0ULL) {
                pair_base_f = fb->bo_size_bytes;
            }
            if (pair_base_f == 0ULL && fb->bo != NULL) {
                pair_base_f = fb->bo->size_bytes;
            }
        }
        if (pair_base_s == 0ULL || pair_base_f == 0ULL) {
            return LITENPU_ERR_BAD_PLAN;
        }
        if (!rt_pad64_safe(pair_base_s, &pair_pad_s) ||
            !rt_pad64_safe(pair_base_f, &pair_pad_f)) {
            return LITENPU_ERR_NO_MEM;
        }
        if (!rt_add_u64_safe(pair_pad_s, pair_pad_f, &pair_stride) ||
            pair_stride == 0ULL ||
            (uint64_t)slices > (UINT64_MAX / pair_stride)) {
            return LITENPU_ERR_NO_MEM;
        }
        pair_target = (uint64_t)slices * pair_stride;
        if (!rt_pad64_safe(pair_target, &pair_alloc)) {
            return LITENPU_ERR_NO_MEM;
        }
        if (pair_from_onchip) {
            pair_grow = true;
        } else {
            if (sib->bo == NULL || sib->bo->in_use == 0u ||
                fb->bo == NULL || fb->bo->is_subview == 0u ||
                fb->bo->parent != sib->bo) {
                return LITENPU_ERR_BAD_PLAN;
            }
            if (sib->bo->size_bytes < pair_target ||
                sib->bo_size_bytes < pair_target ||
                sib->alloc_bytes < pair_alloc) {
                pair_grow = true;
            }
        }
    }

    for (i = 0u; i < model->slot_count; ++i) {
        const litenpu_rt_slot_t *ms = litenpu_rt_model_get_slot(model, i);
        litenpu_rt_slot_t       *slot = &slots[i];
        uint64_t                 base;
        uint64_t                 stride;
        uint64_t                 target;
        uint64_t                 target_alloc;
        bool                     demote = false;

        if (ms == NULL) {
            return LITENPU_ERR_BAD_PACKAGE;
        }
        if (litenpu_rt_owner_is_model_owned(ms->owner_class)) {
            continue;
        }
        if (has_pair && ((int32_t)i == mix_fb || (int32_t)i == mix_sib)) {
            continue;
        }
        if (slot->bo == NULL || rt_ws_slot_bo_live(slot) == NULL) {
            continue;
        }
        if (slot->space_id == (uint8_t)LP_HWD_SPACE_ONCHIP) {
            demote = true;
            base = slot->bo_size_bytes;
            if (base == 0ULL) {
                if (ms->plan_size_bytes == 0ULL || ms->copies == 0u ||
                    ms->plan_size_bytes > (UINT64_MAX / (uint64_t)ms->copies)) {
                    continue;
                }
                base = ms->plan_size_bytes * (uint64_t)ms->copies;
            }
        } else if (slot->reserved1 != 0u &&
                   ws->onchip_fallback_slot_bytes != 0ULL) {
            base = ws->onchip_fallback_slot_bytes;
        } else {
            if (ms->plan_size_bytes == 0ULL || ms->copies == 0u) {
                continue;
            }
            if (ms->plan_size_bytes > (UINT64_MAX / (uint64_t)ms->copies)) {
                return LITENPU_ERR_NO_MEM;
            }
            base = ms->plan_size_bytes * (uint64_t)ms->copies;
        }
        if (base == 0ULL) {
            continue;
        }
        rc = rt_grow_geometry(base, slices, &stride, &target, &target_alloc);
        if (rc != LITENPU_OK) {
            return rc;
        }
        if (!demote && slot->bo_size_bytes >= target &&
            slot->alloc_bytes >= target_alloc &&
            slot->bo->size_bytes >= target) {
            continue;
        }
        if (normal_count >= (uint32_t)LITENPU_RT_MAX_SLOTS) {
            return LITENPU_ERR_BOUNDS;
        }
        normal[normal_count].slot          = i;
        normal[normal_count].demote_onchip = demote;
        normal[normal_count].base_bytes    = base;
        normal[normal_count].stride_bytes  = stride;
        normal[normal_count].target_size   = target;
        normal[normal_count].target_alloc  = target_alloc;
        normal[normal_count].new_bo        = NULL;
        normal[normal_count].old_bo        = NULL;
        normal_count += 1u;
    }
    if (normal_count == 0u && !pair_grow) {
        ws->diag = diag;
        return LITENPU_OK;
    }

    /* Precheck pinned/referenced BOs and compute admission deltas. */
    for (k = 0u; k < normal_count; ++k) {
        litenpu_rt_slot_t *slot = &slots[normal[k].slot];
        if (slot->bo->pin_count > 0u || slot->bo->ref_count > 1u) {
            return LITENPU_ERR_BUSY;
        }
    }
    if (pair_grow) {
        litenpu_rt_slot_t *sib = &slots[mix_sib];
        litenpu_rt_slot_t *fb = &slots[mix_fb];
        if (sib->bo->pin_count > 0u || fb->bo->pin_count > 0u) {
            return LITENPU_ERR_BUSY;
        }
        if (pair_from_onchip) {
            if (sib->bo->ref_count > 1u || fb->bo->ref_count > 1u) {
                return LITENPU_ERR_BUSY;
            }
        } else if (sib->bo->ref_count > 2u || fb->bo->ref_count > 1u) {
            return LITENPU_ERR_BUSY;
        }
    }
    for (k = 0u; k < normal_count; ++k) {
        litenpu_rt_slot_t *slot = &slots[normal[k].slot];
        uint64_t           old_alloc = slot->alloc_bytes;
        uint64_t           new_alloc = normal[k].target_alloc;

        if (!rt_add_u64_safe(peak_need, new_alloc, &peak_need)) {
            return LITENPU_ERR_NO_MEM;
        }
        if (normal[k].demote_onchip) {
            /* Old ONCHIP allocation was not charged to device bytes. */
            if (!rt_add_u64_safe(released_onchip, old_alloc, &released_onchip) ||
                !rt_add_u64_safe(device_delta, new_alloc, &device_delta)) {
                return LITENPU_ERR_NO_MEM;
            }
        } else if (new_alloc >= old_alloc) {
            if (!rt_add_u64_safe(device_delta, new_alloc - old_alloc,
                                 &device_delta)) {
                return LITENPU_ERR_NO_MEM;
            }
        } else if (!rt_add_u64_safe(device_shrink, old_alloc - new_alloc,
                                    &device_shrink)) {
            return LITENPU_ERR_NO_MEM;
        }
    }
    if (pair_grow) {
        uint64_t old_dev_alloc = slots[mix_sib].bo->alloc_bytes;

        if (!rt_add_u64_safe(peak_need, pair_alloc, &peak_need)) {
            return LITENPU_ERR_NO_MEM;
        }
        if (pair_from_onchip) {
            if (!rt_add_u64_safe(released_onchip, slots[mix_fb].alloc_bytes,
                                 &released_onchip)) {
                return LITENPU_ERR_NO_MEM;
            }
        }
        if (pair_alloc >= old_dev_alloc) {
            if (!rt_add_u64_safe(device_delta, pair_alloc - old_dev_alloc,
                                 &device_delta)) {
                return LITENPU_ERR_NO_MEM;
            }
        } else if (!rt_add_u64_safe(device_shrink, old_dev_alloc - pair_alloc,
                                    &device_shrink)) {
            return LITENPU_ERR_NO_MEM;
        }
    }

    litenpu_dev_admission_lock(dev);
    litenpu_drv_memzero(&dinfo, sizeof(dinfo));
    rc = litenpu_get_device_info(dev, &dinfo);
    if (rc != LITENPU_OK) {
        litenpu_dev_admission_unlock(dev);
        return rc;
    }
    if (peak_need > dinfo.mem_free_bytes) {
        rt_diag_reset(&diag);
        diag.code = LITENPU_ERR_NO_MEM;
        diag.section_id = LP_SECTION_ID_BUFFERS;
        diag.required_bytes = peak_need;
        diag.available_bytes = dinfo.mem_free_bytes;
        ws->diag = diag;
        litenpu_dev_admission_unlock(dev);
        return LITENPU_ERR_NO_MEM;
    }

    for (k = 0u; k < normal_count; ++k) {
        litenpu_rt_slot_t *slot = &slots[normal[k].slot];
        litenpu_bo_t      *new_bo = NULL;
        litenpu_bo_partition_t part = normal[k].demote_onchip
            ? LITENPU_BO_ARENA
            : (litenpu_bo_partition_t)slot->bo->partition;

        rc = litenpu_bo_alloc(dev, part, normal[k].target_size, &new_bo);
        if (rc != LITENPU_OK || new_bo == NULL) {
            uint32_t q;
            for (q = 0u; q < k; ++q) {
                if (normal[q].new_bo != NULL) {
                    (void)litenpu_bo_free(dev, normal[q].new_bo);
                }
            }
            if (rc == LITENPU_OK) {
                rc = LITENPU_ERR_NO_MEM;
            }
            rt_diag_reset(&diag);
            diag.code = rc;
            diag.section_id = LP_SECTION_ID_BUFFERS;
            diag.required_bytes = peak_need;
            diag.available_bytes = dinfo.mem_free_bytes;
            ws->diag = diag;
            litenpu_dev_admission_unlock(dev);
            return rc;
        }
        normal[k].new_bo = new_bo;
    }
    if (pair_grow) {
        rc = litenpu_bo_alloc(dev, LITENPU_BO_ARENA, pair_target, &mix_new_root);
        if (rc == LITENPU_OK && mix_new_root == NULL) {
            rc = LITENPU_ERR_NO_MEM;
        }
        if (rc == LITENPU_OK) {
            rc = litenpu_bo_subview(dev, mix_new_root, pair_pad_s,
                                    pair_base_f, &mix_new_fb);
            if (rc == LITENPU_OK && mix_new_fb == NULL) {
                rc = LITENPU_ERR_NO_MEM;
            }
        }
        if (rc != LITENPU_OK) {
            uint32_t q;
            if (mix_new_fb != NULL) {
                (void)litenpu_bo_free(dev, mix_new_fb);
                mix_new_fb = NULL;
            }
            if (mix_new_root != NULL) {
                (void)litenpu_bo_free(dev, mix_new_root);
                mix_new_root = NULL;
            }
            for (q = 0u; q < normal_count; ++q) {
                if (normal[q].new_bo != NULL) {
                    (void)litenpu_bo_free(dev, normal[q].new_bo);
                }
            }
            rt_diag_reset(&diag);
            diag.code = rc;
            diag.section_id = LP_SECTION_ID_BUFFERS;
            diag.required_bytes = peak_need;
            diag.available_bytes = dinfo.mem_free_bytes;
            ws->diag = diag;
            litenpu_dev_admission_unlock(dev);
            return rc;
        }
    }

    /* Commit swaps; capture old BOs and release them in dependency order. */
    for (k = 0u; k < normal_count; ++k) {
        litenpu_rt_slot_t *slot = &slots[normal[k].slot];
        normal[k].old_bo = slot->bo;
        slot->bo            = normal[k].new_bo;
        slot->bo_generation = normal[k].new_bo->generation;
        slot->bo_size_bytes = normal[k].target_size;
        slot->alloc_bytes   = normal[k].target_alloc;
        if (normal[k].demote_onchip) {
            slot->space_id      = (uint8_t)LP_HWD_SPACE_ARENA;
            slot->layout_onchip = 0u;
            slot->reserved1     = 1u;
            if (ws->onchip_fallback_slot_bytes == 0ULL) {
                ws->onchip_fallback_slot_bytes = normal[k].base_bytes;
            }
            if (slot->slot < 32u) {
                ws->onchip_fallback_mask |=
                    (1u << (uint32_t)slot->slot);
            }
            ws->onchip_ddr_fallback = 1u;
        }
        normal[k].new_bo = NULL;
    }
    if (pair_grow) {
        litenpu_bo_t *old_fb = slots[mix_fb].bo;
        litenpu_bo_t *old_root = slots[mix_sib].bo;

        slots[mix_sib].bo            = mix_new_root;
        slots[mix_sib].bo_generation = mix_new_root->generation;
        slots[mix_sib].bo_size_bytes = pair_target;
        slots[mix_sib].alloc_bytes   = pair_alloc;
        slots[mix_fb].bo            = mix_new_fb;
        slots[mix_fb].bo_generation = mix_new_fb->generation;
        slots[mix_fb].bo_size_bytes = pair_base_f;
        slots[mix_fb].alloc_bytes   = pair_pad_f;
        slots[mix_fb].space_id      = (uint8_t)LP_HWD_SPACE_ARENA;
        slots[mix_fb].layout_onchip = 0u;
        slots[mix_fb].reserved1     = 1u;
        if (slots[mix_fb].slot < 32u) {
            ws->onchip_fallback_mask |=
                (1u << (uint32_t)slots[mix_fb].slot);
        }
        if (ws->onchip_fallback_slot_bytes == 0ULL) {
            ws->onchip_fallback_slot_bytes = pair_base_f;
        }
        ws->onchip_ddr_fallback = 1u;
        mix_new_root = NULL;
        mix_new_fb = NULL;
        /* Subview must be freed before its merged parent root. */
        if (old_fb != NULL) {
            int frc = litenpu_bo_free(dev, old_fb);
            if (frc != LITENPU_OK) {
                rt_diag_reset(&diag);
                diag.code = frc;
                diag.section_id = LP_SECTION_ID_BUFFERS;
                ws->diag = diag;
            }
        }
        if (old_root != NULL) {
            int frc = litenpu_bo_free(dev, old_root);
            if (frc != LITENPU_OK && ws->diag.code == LITENPU_OK) {
                rt_diag_reset(&diag);
                diag.code = frc;
                diag.section_id = LP_SECTION_ID_BUFFERS;
                ws->diag = diag;
            }
        }
    }
    for (k = 0u; k < normal_count; ++k) {
        if (normal[k].old_bo != NULL) {
            int frc = litenpu_bo_free(dev, normal[k].old_bo);
            if (frc != LITENPU_OK) {
                rt_diag_reset(&diag);
                diag.code = frc;
                diag.section_id = LP_SECTION_ID_BUFFERS;
                ws->diag = diag;
            }
            normal[k].old_bo = NULL;
        }
    }
    if (released_onchip > 0ULL) {
        ws->onchip_fallback_bytes += released_onchip;
        if (ws->onchip_reserved_bytes >= released_onchip) {
            ws->onchip_reserved_bytes -= released_onchip;
        } else {
            ws->onchip_reserved_bytes = 0ULL;
        }
        ws->onchip_remaining_bytes = litenpu_onchip_avail_bytes(dev, ws->core_id);
    }
    if (device_delta >= device_shrink) {
        uint64_t d = device_delta - device_shrink;
        if (!rt_add_u64_safe(ws->device_required_bytes, d,
                             &ws->device_required_bytes)) {
            ws->device_required_bytes = UINT64_MAX;
        }
    } else {
        uint64_t d = device_shrink - device_delta;
        ws->device_required_bytes =
            (ws->device_required_bytes >= d)
                ? (ws->device_required_bytes - d) : 0ULL;
    }
    /* `required_bytes` is the device workspace charge mirror of
     * `device_required_bytes` (ONCHIP reservations tracked separately). */
    ws->required_bytes = ws->device_required_bytes;
    if (ws->sync_state != NULL) {
        ws->sync_state->bind_valid = false;
        ws->sync_state->bind_epoch_valid = false;
        rt_ws_sync_bump_mutation_generation(ws->sync_state);
    }
    if (ws->diag.code != LITENPU_OK) {
        /* Preserve the first post-commit release diagnostic if any. */
    } else {
        rt_diag_reset(&diag);
        ws->diag = diag;
    }
    litenpu_dev_admission_unlock(dev);
    return LITENPU_OK;
}

int litenpu_rt_workspace_create_ex(
    litenpu_device_t                 *dev,
    litenpu_rt_model_t               *model,
    const litenpu_rt_workspace_cfg_t *cfg,
    litenpu_rt_workspace_t          **ws_out,
    lp_load_diag_t                   *diag_out)
{
    litenpu_rt_workspace_t *ws;
    lp_load_diag_t local_diag;
    int rc;

    if (ws_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *ws_out = NULL;
    rt_diag_reset(&local_diag);
    if (diag_out != NULL) {
        *diag_out = local_diag;
    }
    if (dev == NULL || model == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (dev->hooks.host_alloc == NULL || dev->hooks.host_free == NULL) {
        local_diag.code = LITENPU_ERR_NO_MEM;
        if (diag_out != NULL) {
            *diag_out = local_diag;
        }
        return LITENPU_ERR_NO_MEM;
    }
    {
        size_t ws_bytes = sizeof(*ws);
        size_t sync_off = (ws_bytes + (size_t)63u) & ~(size_t)63u;
        size_t alloc_bytes = sync_off + sizeof(litenpu_rt_sync_state_t);
        uint8_t *mem;
        litenpu_rt_workspace_cfg_t eff_cfg;

        mem = (uint8_t *)dev->hooks.host_alloc(
            dev->hooks.user_ctx, alloc_bytes, 64u);
        if (mem == NULL) {
            local_diag.code = LITENPU_ERR_NO_MEM;
            if (diag_out != NULL) {
                *diag_out = local_diag;
            }
            return LITENPU_ERR_NO_MEM;
        }
        litenpu_drv_memzero(mem, alloc_bytes);
        ws = (litenpu_rt_workspace_t *)(void *)mem;
        if (cfg != NULL) {
            litenpu_drv_memcpy(&eff_cfg, cfg, sizeof(eff_cfg));
        } else {
            litenpu_rt_workspace_cfg_init_default(&eff_cfg);
        }
        eff_cfg.sync_state =
            (litenpu_rt_sync_state_t *)(void *)(mem + sync_off);
        rc = litenpu_rt_workspace_init(ws, dev, model, &eff_cfg);
        if (rc != LITENPU_OK) {
            local_diag = ws->diag;
            if (diag_out != NULL) {
                *diag_out = local_diag;
            }
            dev->hooks.host_free(dev->hooks.user_ctx, mem);
            return rc;
        }
    }
    if (diag_out != NULL) {
        *diag_out = ws->diag;
    }
    *ws_out = ws;
    return LITENPU_OK;
}

int litenpu_rt_workspace_create(
    litenpu_device_t                 *dev,
    litenpu_rt_model_t               *model,
    const litenpu_rt_workspace_cfg_t *cfg,
    litenpu_rt_workspace_t          **ws_out)
{
    return litenpu_rt_workspace_create_ex(dev, model, cfg, ws_out, NULL);
}

void litenpu_rt_workspace_fini(litenpu_rt_workspace_t *ws)
{
    if (ws == NULL) {
        return;
    }
    rt_workspace_cleanup(ws, false);
}

void litenpu_rt_workspace_destroy(litenpu_rt_workspace_t *ws)
{
    litenpu_device_t *dev;

    if (ws == NULL) {
        return;
    }
    dev = ws->dev;
    rt_workspace_cleanup(ws, false);
    /*
     * If cleanup failed (for example BUSY on a pinned BO), keep the host
     * workspace object and handles intact so the caller can retire in-flight
     * work and retry instead of leaking device BOs or creating a UAF.
     */
    if (ws->dev != NULL || ws->model != NULL || ws->initialized) {
        return;
    }
    if (dev != NULL && dev->hooks.host_free != NULL) {
        dev->hooks.host_free(dev->hooks.user_ctx, ws);
    }
}

litenpu_rt_workspace_state_t litenpu_rt_workspace_state(
    const litenpu_rt_workspace_t *ws)
{
    if (ws == NULL || !ws->initialized) {
        return LITENPU_RT_WS_STATE_UNINITIALIZED;
    }
    if (ws->lifecycle_state == (uint8_t)LITENPU_RT_WS_STATE_INVALIDATED) {
        return LITENPU_RT_WS_STATE_INVALIDATED;
    }
    return LITENPU_RT_WS_STATE_READY;
}

int litenpu_rt_workspace_recover(litenpu_rt_workspace_t *ws)
{
    if (ws == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (!ws->initialized || ws->dev == NULL || ws->model == NULL) {
        return LITENPU_ERR_INVALID_ARG;
    }
    return rt_workspace_recover_attempt(ws);
}

int litenpu_rt_workspace_reinit(
    litenpu_rt_workspace_t           *ws,
    litenpu_device_t                 *dev,
    litenpu_rt_model_t               *model,
    const litenpu_rt_workspace_cfg_t *cfg)
{
    litenpu_rt_workspace_cfg_t eff_cfg;
    litenpu_rt_sync_state_t   *linked_sync;
    int rc;

    if (ws == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (dev == NULL || model == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    linked_sync = ws->sync_state;
    if (cfg != NULL) {
        litenpu_drv_memcpy(&eff_cfg, cfg, sizeof(eff_cfg));
    } else {
        litenpu_rt_workspace_cfg_init_default(&eff_cfg);
    }
    if (eff_cfg.sync_state == NULL) {
        eff_cfg.sync_state = linked_sync;
    }
    if (ws->initialized) {
        lp_load_diag_t diag;
        rc = rt_workspace_release_resources(ws);
        if (rc != LITENPU_OK) {
            rt_diag_reset(&diag);
            diag.code = rc;
            diag.section_id = LP_SECTION_ID_BUFFERS;
            ws->diag = diag;
            return rc;
        }
    }
    litenpu_drv_memzero(ws, sizeof(*ws));
    return litenpu_rt_workspace_init(ws, dev, model, &eff_cfg);
}

const lp_load_diag_t *litenpu_rt_workspace_get_diag(const litenpu_rt_workspace_t *ws)
{
    return (ws != NULL) ? &ws->diag : NULL;
}

uint32_t litenpu_rt_workspace_mutation_generation(
    const litenpu_rt_workspace_t *ws)
{
    const litenpu_rt_sync_state_t *sync = rt_ws_sync_const(ws);
    return (sync != NULL) ? sync->mutation_generation : 0u;
}

uint64_t litenpu_rt_workspace_required_bytes(const litenpu_rt_workspace_t *ws)
{
    return (ws != NULL) ? ws->required_bytes : 0ULL;
}

const litenpu_rt_slot_t *litenpu_rt_workspace_get_slot(
    const litenpu_rt_workspace_t *ws,
    uint32_t                      slot)
{
    const litenpu_rt_slot_t *slots;

    if (ws == NULL || slot >= ws->slot_count) {
        return NULL;
    }
    slots = rt_ws_slots_const(ws);
    return (slots != NULL) ? &slots[slot] : NULL;
}

/* Narrow Workspace Accessors (P6.S2 ownership API) --------------------------------------------- */

bool litenpu_rt_workspace_is_initialized(const litenpu_rt_workspace_t *ws)
{
    return (ws != NULL) ? ws->initialized : false;
}

uint8_t litenpu_rt_workspace_get_lifecycle_state(
    const litenpu_rt_workspace_t *ws)
{
    return (ws != NULL) ? ws->lifecycle_state : 0u;
}

litenpu_device_t *litenpu_rt_workspace_get_device(
    const litenpu_rt_workspace_t *ws)
{
    return (ws != NULL) ? ws->dev : NULL;
}

litenpu_rt_model_t *litenpu_rt_workspace_get_model(
    const litenpu_rt_workspace_t *ws)
{
    return (ws != NULL) ? ws->model : NULL;
}

uint32_t litenpu_rt_workspace_get_preferred_core(
    const litenpu_rt_workspace_t *ws)
{
    return (ws != NULL) ? ws->preferred_core : 0u;
}

uint32_t litenpu_rt_workspace_get_core_id(
    const litenpu_rt_workspace_t *ws)
{
    return (ws != NULL) ? ws->core_id : 0u;
}

const litenpu_core_caps_t *litenpu_rt_workspace_get_caps(
    const litenpu_rt_workspace_t *ws)
{
    return (ws != NULL) ? &ws->caps : NULL;
}

uint32_t litenpu_rt_workspace_get_slot_count(
    const litenpu_rt_workspace_t *ws)
{
    return (ws != NULL) ? ws->slot_count : 0u;
}

uint64_t litenpu_rt_workspace_get_available_bytes(
    const litenpu_rt_workspace_t *ws)
{
    return (ws != NULL) ? ws->available_bytes : 0ULL;
}

uint64_t litenpu_rt_workspace_get_onchip_required_bytes(
    const litenpu_rt_workspace_t *ws)
{
    return (ws != NULL) ? ws->onchip_required_bytes : 0ULL;
}

uint64_t litenpu_rt_workspace_get_onchip_available_bytes(
    const litenpu_rt_workspace_t *ws)
{
    return (ws != NULL) ? ws->onchip_available_bytes : 0ULL;
}

uint64_t litenpu_rt_workspace_get_device_required_bytes(
    const litenpu_rt_workspace_t *ws)
{
    return (ws != NULL) ? ws->device_required_bytes : 0ULL;
}

uint64_t litenpu_rt_workspace_get_onchip_reserved_bytes(
    const litenpu_rt_workspace_t *ws)
{
    return (ws != NULL) ? ws->onchip_reserved_bytes : 0ULL;
}

uint64_t litenpu_rt_workspace_get_onchip_remaining_bytes(
    const litenpu_rt_workspace_t *ws)
{
    return (ws != NULL) ? ws->onchip_remaining_bytes : 0ULL;
}

uint64_t litenpu_rt_workspace_get_onchip_fallback_bytes(
    const litenpu_rt_workspace_t *ws)
{
    return (ws != NULL) ? ws->onchip_fallback_bytes : 0ULL;
}

uint64_t litenpu_rt_workspace_get_onchip_fallback_slot_bytes(
    const litenpu_rt_workspace_t *ws)
{
    return (ws != NULL) ? ws->onchip_fallback_slot_bytes : 0ULL;
}

uint32_t litenpu_rt_workspace_get_onchip_fallback_mask(
    const litenpu_rt_workspace_t *ws)
{
    return (ws != NULL) ? ws->onchip_fallback_mask : 0u;
}

uint8_t litenpu_rt_workspace_get_onchip_ddr_fallback(
    const litenpu_rt_workspace_t *ws)
{
    return (ws != NULL) ? ws->onchip_ddr_fallback : 0u;
}

uint8_t litenpu_rt_workspace_get_onchip_extra_skipped(
    const litenpu_rt_workspace_t *ws)
{
    return (ws != NULL) ? ws->onchip_extra_skipped : 0u;
}

uint8_t litenpu_rt_workspace_get_allow_onchip_ddr_fallback(
    const litenpu_rt_workspace_t *ws)
{
    return (ws != NULL) ? ws->allow_onchip_ddr_fallback : 0u;
}

const litenpu_bo_t *litenpu_rt_workspace_get_onchip_extra_bo(
    const litenpu_rt_workspace_t *ws)
{
    return (ws != NULL) ? ws->onchip_extra_bo : NULL;
}

uint32_t litenpu_rt_workspace_get_onchip_extra_generation(
    const litenpu_rt_workspace_t *ws)
{
    return (ws != NULL) ? ws->onchip_extra_generation : 0u;
}

uint8_t *litenpu_rt_workspace_get_scratch(
    const litenpu_rt_workspace_t *ws)
{
    return (ws != NULL) ? ws->scratch : NULL;
}

size_t litenpu_rt_workspace_get_scratch_bytes(
    const litenpu_rt_workspace_t *ws)
{
    return (ws != NULL) ? ws->scratch_bytes : (size_t)0u;
}

size_t litenpu_rt_workspace_get_scratch_required_bytes(
    const litenpu_rt_workspace_t *ws)
{
    return (ws != NULL) ? ws->scratch_required_bytes : (size_t)0u;
}

bool litenpu_rt_workspace_get_scratch_heap_allocated(
    const litenpu_rt_workspace_t *ws)
{
    return (ws != NULL) ? ws->scratch_heap_allocated : false;
}

uint32_t litenpu_rt_workspace_get_bo_epoch_seen(
    const litenpu_rt_workspace_t *ws)
{
    return (ws != NULL) ? ws->bo_epoch_seen : 0u;
}

bool litenpu_rt_workspace_get_bo_epoch_valid(
    const litenpu_rt_workspace_t *ws)
{
    return (ws != NULL) ? ws->bo_epoch_valid : false;
}

uint32_t litenpu_rt_workspace_get_onchip_owner_id(
    const litenpu_rt_workspace_t *ws)
{
    return (ws != NULL) ? ws->onchip_owner_id : 0u;
}

uint16_t litenpu_rt_workspace_get_onchip_owner_epoch(
    const litenpu_rt_workspace_t *ws)
{
    return (ws != NULL) ? ws->onchip_owner_epoch : (uint16_t)0u;
}

/* Slot Lookup, Bindings, Binding Table & Template Preparation ----------------------------------- */

litenpu_bo_t *litenpu_rt_slot_bo(
    const litenpu_rt_model_t     *model,
    const litenpu_rt_workspace_t *ws,
    uint32_t                      slot)
{
    const litenpu_rt_slot_t *ms;
    const litenpu_rt_slot_t *wss;

    if (model == NULL || slot >= model->slot_count) {
        return NULL;
    }
    ms = litenpu_rt_model_get_slot(model, slot);
    if (ms == NULL) {
        return NULL;
    }
    if (litenpu_rt_owner_is_model_owned(ms->owner_class)) {
        return ms->bo;
    }
    if (ws == NULL || ws->model != model || slot >= ws->slot_count) {
        return NULL;
    }
    if (rt_workspace_is_stale(ws)) {
        return NULL;
    }
    wss = litenpu_rt_workspace_get_slot(ws, slot);
    return (wss != NULL) ? rt_ws_slot_bo_live(wss) : NULL;
}

void litenpu_rt_slot_overrides_init(litenpu_rt_slot_overrides_t *overrides)
{
    if (overrides != NULL) {
        litenpu_drv_memzero(overrides, sizeof(*overrides));
    }
}

bool litenpu_rt_slot_overrides_any(const litenpu_rt_slot_overrides_t *overrides)
{
    uint32_t i;

    if (overrides == NULL) {
        return false;
    }
    for (i = 0u; i < (uint32_t)LITENPU_RT_MAX_SLOTS; ++i) {
        if (overrides->slot_bos[i] != NULL) {
            return true;
        }
    }
    return false;
}

uint64_t litenpu_rt_slot_override_offset(
    const litenpu_rt_slot_overrides_t *overrides,
    uint32_t                           slot)
{
    if (overrides == NULL || slot >= (uint32_t)LITENPU_RT_MAX_SLOTS ||
        overrides->slot_bos[slot] == NULL) {
        return 0ULL;
    }
    return overrides->slot_offsets[slot];
}

litenpu_bo_t *litenpu_rt_slot_bo_ex(
    const litenpu_rt_model_t          *model,
    const litenpu_rt_workspace_t      *ws,
    uint32_t                           slot,
    const litenpu_rt_slot_overrides_t *overrides)
{
    const litenpu_rt_slot_t *ms;
    litenpu_bo_t            *bo;

    LITENPU_TEST_RUNTIME_SYNC_INC(litenpu_test_runtime_slot_bo_ex_calls);
    if (overrides == NULL || slot >= (uint32_t)LITENPU_RT_MAX_SLOTS ||
        overrides->slot_bos[slot] == NULL) {
        return litenpu_rt_slot_bo(model, ws, slot);
    }
    if (model == NULL || slot >= model->slot_count) {
        return NULL;
    }
    ms = litenpu_rt_model_get_slot(model, slot);
    if (ms == NULL || litenpu_rt_owner_is_model_owned(ms->owner_class)) {
        return NULL;
    }
    if (ws == NULL || ws->model != model || slot >= ws->slot_count ||
        rt_workspace_is_stale(ws)) {
        return NULL;
    }
    bo = overrides->slot_bos[slot];
    if (bo->in_use == 0u || bo->space_id == (uint8_t)LITENPU_SPACE_ONCHIP) {
        return NULL;
    }
    return bo;
}

litenpu_bo_t *litenpu_rt_slot_bo_ex_checked(
    const litenpu_rt_model_t          *model,
    const litenpu_rt_workspace_t      *ws,
    uint32_t                           slot,
    const litenpu_rt_slot_overrides_t *overrides,
    bool                               ws_ok)
{
    const litenpu_rt_slot_t *ms;
    litenpu_bo_t            *bo;

    if (overrides != NULL && slot < (uint32_t)LITENPU_RT_MAX_SLOTS &&
        overrides->slot_bos[slot] != NULL) {
        if (model == NULL || slot >= model->slot_count) {
            return NULL;
        }
        ms = litenpu_rt_model_get_slot(model, slot);
        if (ms == NULL ||
            litenpu_rt_owner_is_model_owned(ms->owner_class) ||
            ws == NULL || !ws_ok || ws->model != model ||
            slot >= ws->slot_count) {
            return NULL;
        }
        bo = overrides->slot_bos[slot];
        if (bo->in_use == 0u ||
            bo->space_id == (uint8_t)LITENPU_SPACE_ONCHIP) {
            return NULL;
        }
        return bo;
    }
    if (model == NULL || slot >= model->slot_count) {
        return NULL;
    }
    ms = litenpu_rt_model_get_slot(model, slot);
    if (ms == NULL) {
        return NULL;
    }
    if (litenpu_rt_owner_is_model_owned(ms->owner_class)) {
        return ms->bo;
    }
    if (ws == NULL || !ws_ok || ws->model != model ||
        slot >= ws->slot_count) {
        return NULL;
    }
    return litenpu_rt_workspace_slot_bo_checked(ws, slot);
}

static int rt_workspace_binding_from_bo(
    uint32_t                           slot,
    const litenpu_rt_slot_overrides_t *overrides,
    const litenpu_rt_slot_t           *ms,
    const litenpu_rt_slot_t           *wss,
    litenpu_bo_t                      *bo,
    lp_slot_binding_t                 *out)
{
    uint8_t space;

    space = (wss != NULL) ? wss->space_id : ms->space_id;
    out->valid         = (bo != NULL) ? 1u : 0u;
    out->space_id      = space;
    out->reserved      = 0u;
    out->base_addr64   = 0ULL;
    out->window_offset = 0ULL;
    out->reloc_bias    = 0;
    if (bo != NULL) {
        uint64_t base = bo->dev_addr;
        bool override_slot = (overrides != NULL &&
                              slot < (uint32_t)LITENPU_RT_MAX_SLOTS &&
                              overrides->slot_bos[slot] != NULL);
        if (override_slot) {
            if (bo->reserved == (uint8_t)LITENPU_RUNNER_BO_TAG_SLICE &&
                bo->is_subview != 0u && bo->parent != NULL) {
                /* Shared-space batch/async slice view: keep the parent root
                 * as the hardware base and encode the per-item/per-slot
                 * window offset for descriptor relocation. */
                base = bo->parent->dev_addr;
                if (bo->dev_addr < base) {
                    return LITENPU_ERR_BOUNDS;
                }
                out->window_offset = bo->dev_addr - base;
            } else {
                uint64_t off = overrides->slot_offsets[slot];
                /* Rebase width-32 TILE descriptor offsets instead of
                 * subtracting from the BO address: `bo->dev_addr` may be an
                 * encoded backend token whose handle/offset fields must stay
                 * intact, and OP_SET_BASE bases must stay unshifted so the
                 * rebase is applied exactly once (base + TILE offset). */
                if (off > 0x7FFFFFFFFFFFFFFFULL) {
                    return LITENPU_ERR_BOUNDS;
                }
                out->reloc_bias = -(int64_t)off;
            }
        } else if (wss != NULL && wss->reserved1 != 0u &&
                   bo->is_subview != 0u && bo->parent != NULL) {
            /* Mixed plan DDR fallback: workspace slot is a subview of the shared ARENA BO. */
            base = bo->parent->dev_addr;
            if (bo->dev_addr < base) {
                return LITENPU_ERR_BOUNDS;
            }
            out->window_offset = bo->dev_addr - base;
        }
        out->base_addr64 = base;
        /* ONCHIP uses raw space-7 offsets (no BASE_REG/OP_SET_BASE) and forbids host pointers. */
        if (space == (uint8_t)LP_HWD_SPACE_ONCHIP ||
            bo->space_id == (uint8_t)LP_HWD_SPACE_ONCHIP) {
            if (space != (uint8_t)LP_HWD_SPACE_ONCHIP ||
                bo->space_id != (uint8_t)LP_HWD_SPACE_ONCHIP ||
                bo->partition != (uint8_t)LITENPU_BO_ONCHIP ||
                bo->host_ptr != NULL || override_slot) {
                return LITENPU_ERR_INVALID_ARG;
            }
            out->window_offset = bo->dev_addr;
        }
    }
    return LITENPU_OK;
}

static int rt_workspace_get_slot_binding_ex_impl(
    const litenpu_rt_model_t          *model,
    const litenpu_rt_workspace_t      *ws,
    uint32_t                           slot,
    const litenpu_rt_slot_overrides_t *overrides,
    bool                               ws_ok,
    lp_slot_binding_t                 *out)
{
    const litenpu_rt_slot_t *ms;
    const litenpu_rt_slot_t *wss = NULL;
    litenpu_bo_t *bo;

    if (model == NULL || out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    litenpu_drv_memzero(out, sizeof(*out));
    if (slot >= model->slot_count) {
        return LITENPU_ERR_BOUNDS;
    }
    ms = litenpu_rt_model_get_slot(model, slot);
    if (ms == NULL) {
        return LITENPU_ERR_BOUNDS;
    }
    if (ws != NULL && ws->model == model && !litenpu_rt_owner_is_model_owned(ms->owner_class)) {
        wss = litenpu_rt_workspace_get_slot(ws, slot);
    }
    bo = ws_ok
        ? litenpu_rt_slot_bo_ex_checked(model, ws, slot, overrides, true)
        : litenpu_rt_slot_bo_ex(model, ws, slot, overrides);
    return rt_workspace_binding_from_bo(slot, overrides, ms, wss, bo, out);
}

int litenpu_rt_workspace_get_slot_binding_ex(
    const litenpu_rt_model_t          *model,
    const litenpu_rt_workspace_t      *ws,
    uint32_t                           slot,
    const litenpu_rt_slot_overrides_t *overrides,
    lp_slot_binding_t                 *out)
{
    if (model == NULL || out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (ws != NULL && ws->model == model && rt_workspace_is_stale(ws)) {
        return rt_workspace_stale_error(ws);
    }
    return rt_workspace_get_slot_binding_ex_impl(model, ws, slot, overrides,
                                                  false, out);
}

int litenpu_rt_workspace_get_slot_binding_ex_checked(
    const litenpu_rt_model_t          *model,
    const litenpu_rt_workspace_t      *ws,
    uint32_t                           slot,
    const litenpu_rt_slot_overrides_t *overrides,
    bool                               ws_ok,
    lp_slot_binding_t                 *out)
{
    if (model == NULL || out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (!ws_ok) {
        litenpu_drv_memzero(out, sizeof(*out));
        return LITENPU_OK;
    }
    return rt_workspace_get_slot_binding_ex_impl(model, ws, slot, overrides,
                                                  true, out);
}

int litenpu_rt_workspace_get_slot_binding(
    const litenpu_rt_model_t     *model,
    const litenpu_rt_workspace_t *ws,
    uint32_t                      slot,
    lp_slot_binding_t            *out)
{
    return litenpu_rt_workspace_get_slot_binding_ex(model, ws, slot, NULL, out);
}

int litenpu_rt_workspace_get_slot_bindings_ex(
    const litenpu_rt_model_t          *model,
    const litenpu_rt_workspace_t      *ws,
    const litenpu_rt_slot_overrides_t *overrides,
    lp_slot_binding_t                 *out_bindings,
    uint32_t                           binding_capacity,
    uint32_t                          *binding_count_out)
{
    uint32_t i;
    int rc;

    if (model == NULL || out_bindings == NULL || binding_count_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (binding_capacity < model->slot_count) {
        *binding_count_out = model->slot_count;
        return LITENPU_ERR_BOUNDS;
    }
    for (i = 0u; i < model->slot_count; ++i) {
        rc = litenpu_rt_workspace_get_slot_binding_ex(model, ws, i,
                                                      overrides, &out_bindings[i]);
        if (rc != LITENPU_OK) {
            *binding_count_out = 0u;
            return rc;
        }
    }
    *binding_count_out = model->slot_count;
    return LITENPU_OK;
}

int litenpu_rt_workspace_build_binding_table_ex(
    const litenpu_rt_model_t          *model,
    const litenpu_rt_workspace_t      *ws,
    const litenpu_rt_slot_overrides_t *overrides,
    litenpu_binding_table_t           *bt_out)
{
    uint32_t i;
    int rc;

    if (model == NULL || bt_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (ws != NULL && ws->model == model && rt_workspace_is_stale(ws)) {
        return rt_workspace_stale_error(ws);
    }
    litenpu_binding_init(bt_out);
    for (i = 0u; i < model->slot_count; ++i) {
        const litenpu_rt_slot_t *ms = litenpu_rt_model_get_slot(model, i);
        const litenpu_rt_slot_t *wss = NULL;
        litenpu_bo_t *bo;
        lp_slot_binding_t sb;
        uint64_t      base_addr;
        uint8_t       space;
        uint8_t       mask;

        if (ms == NULL) {
            return LITENPU_ERR_BAD_PACKAGE;
        }
        if (ws != NULL && ws->model == model &&
            !litenpu_rt_owner_is_model_owned(ms->owner_class)) {
            wss = litenpu_rt_workspace_get_slot(ws, i);
        }
        bo = litenpu_rt_slot_bo_ex_checked(model, ws, i, overrides, true);
        if (bo == NULL) {
            continue;
        }
        litenpu_drv_memzero(&sb, sizeof(sb));
        rc = rt_workspace_binding_from_bo(i, overrides, ms, wss, bo, &sb);
        if (rc != LITENPU_OK) {
            return rc;
        }
        if (sb.valid == 0u) {
            continue;
        }
        base_addr = sb.base_addr64;
        space = sb.space_id;
        if (space >= (uint8_t)LITENPU_NUM_BINDABLE_SPACES) {
            return LITENPU_ERR_INVALID_ARG;
        }
        if (space == (uint8_t)LP_HWD_SPACE_ONCHIP &&
            (bo->space_id != (uint8_t)LP_HWD_SPACE_ONCHIP ||
             bo->partition != (uint8_t)LITENPU_BO_ONCHIP ||
             bo->host_ptr != NULL)) {
            return LITENPU_ERR_INVALID_ARG;
        }
        if (space != (uint8_t)LP_HWD_SPACE_ONCHIP &&
            bo->space_id == (uint8_t)LP_HWD_SPACE_ONCHIP) {
            return LITENPU_ERR_INVALID_ARG;
        }
        mask = (uint8_t)(1u << space);
        if ((bt_out->valid_mask & mask) != 0u) {
            if (space == (uint8_t)LP_HWD_SPACE_ONCHIP) {
                if (bt_out->bo_refs[space] != bo) {
                    return LITENPU_ERR_INVALID_ARG;
                }
                continue;
            }
            if (bt_out->base_addrs[space] != base_addr) {
                return LITENPU_ERR_INVALID_ARG;
            }
            continue;
        }
        if (space == (uint8_t)LP_HWD_SPACE_ONCHIP) {
            rc = litenpu_binding_set_bo(bt_out, space, bo);
        } else {
            bool no_pin = (overrides != NULL &&
                           i < 32u &&
                           (overrides->no_pin_mask & (1u << i)) != 0u);
            rc = litenpu_binding_set_addr(bt_out, space, base_addr);
            if (rc == LITENPU_OK && !no_pin) {
                bt_out->bo_refs[space] = bo;
            }
        }
        if (rc != LITENPU_OK) {
            return rc;
        }
    }
    return LITENPU_OK;
}

int litenpu_rt_workspace_build_binding_table(
    const litenpu_rt_model_t     *model,
    const litenpu_rt_workspace_t *ws,
    litenpu_binding_table_t      *bt_out)
{
    return litenpu_rt_workspace_build_binding_table_ex(model, ws, NULL, bt_out);
}

/*
 * Binding-resolution mapping for compiler `layout_kind == ONCHIP` slots:
 *   - Legacy plans leave `HWTileDesc.addr_space_cfg` operand space fields at
 *     the canonical slot space (ARENA/2); rewrite them to `SPACE_ONCHIP (7)`
 *     when bound to an active ONCHIP workspace BO.
 *   - L2.2b ONCHIP-staged plans directly emit `SPACE_ONCHIP (7)` in `w15`; keep
 *     `SPACE_ONCHIP (7)` when bound to ONCHIP, or rewrite `SPACE_ONCHIP (7)` ->
 *     `SPACE_ARENA (2)` when an ONCHIP model slot falls back/demotes to DDR
 *     ARENA (e.g., `allow_onchip_ddr_fallback`, `FORCE_CPU`, `grow_slices`, or
 *     mixed slot 4/6 subview fallback).
 * The subsequent `lp_binding_apply_relocs()` validates every relocated field
 * against its exact binding (`space_id`, `window_offset`). `OP_SET_BASE`/width64
 * relocations on ONCHIP slots are always rejected deterministically.
 */
static int rt_rewrite_onchip_template_spaces(
    const litenpu_rt_model_t *model,
    uint8_t                  *template_copy,
    uint32_t                  template_size,
    const lp_slot_binding_t  *bindings,
    uint32_t                  binding_count,
    lp_load_diag_t           *diag)
{
    uint32_t template_count = template_size / LP_HWD_BYTES;
    uint32_t r;
    int      rc;

    for (r = 0u; r < model->loaded.reloc_count; ++r) {
        lp_reloc_t rel;
        uint32_t   slot_idx;
        uint32_t   desc_index;
        uint32_t   intra;
        uint32_t   w15;
        uint32_t   new_w15;
        uint8_t    cur_space;
        uint8_t    legacy_space;
        uint8_t    target_space;
        bool       is_onchip_target;
        bool       is_onchip_fallback;
        const litenpu_rt_slot_t *ms;
        uint8_t   *w15_ptr;

        litenpu_drv_memzero(&rel, sizeof(rel));
        rc = lp_load_read_reloc(&model->loaded, r, &rel);
        if (rc != LITENPU_OK) {
            if (diag != NULL) {
                rt_diag_reset(diag);
                diag->code = rc;
                diag->section_id = LP_SECTION_ID_RELOCS;
            }
            return rc;
        }
        slot_idx = (uint32_t)rel.bo_slot;
        if (bindings == NULL || slot_idx >= binding_count ||
            bindings[slot_idx].valid == 0u) {
            continue;
        }
        ms = litenpu_rt_model_get_slot(model, slot_idx);
        target_space = bindings[slot_idx].space_id;
        is_onchip_target = (target_space == (uint8_t)LP_HWD_SPACE_ONCHIP);
        is_onchip_fallback = (!is_onchip_target && ms != NULL &&
                              ms->layout_onchip != 0u);
        if (!is_onchip_target && !is_onchip_fallback) {
            continue;
        }
        if (rel.width != (uint8_t)LP_RELOC_WIDTH_32) {
            if (diag != NULL) {
                rt_diag_reset(diag);
                diag->code = LITENPU_ERR_BAD_PACKAGE;
                diag->section_id = LP_SECTION_ID_RELOCS;
                diag->expected = (uint64_t)LP_RELOC_WIDTH_32;
                diag->actual = (uint64_t)rel.width;
            }
            return LITENPU_ERR_BAD_PACKAGE;
        }
        if (template_size == 0u || (template_size % LP_HWD_BYTES) != 0u) {
            return LITENPU_ERR_BAD_PACKAGE;
        }
        desc_index = rel.template_byte_offset / LP_HWD_BYTES;
        intra = rel.template_byte_offset % LP_HWD_BYTES;
        if (desc_index >= template_count || ms == NULL) {
            return LITENPU_ERR_BAD_PACKAGE;
        }
        legacy_space = litenpu_rt_slot_space_id(slot_idx, ms->owner_class);
        if (is_onchip_fallback && target_space != legacy_space) {
            if (diag != NULL) {
                rt_diag_reset(diag);
                diag->code = LITENPU_ERR_BAD_PACKAGE;
                diag->section_id = LP_SECTION_ID_RELOCS;
                diag->expected = (uint64_t)legacy_space;
                diag->actual = (uint64_t)target_space;
            }
            return LITENPU_ERR_BAD_PACKAGE;
        }
        w15_ptr = template_copy + ((size_t)desc_index * (size_t)LP_HWD_BYTES) +
                  LP_HWD_FIELD_ADDR_SPACE_CFG_OFFSET;
        w15 = lp_hwd_load_le32(w15_ptr);
        if (lp_reloc_binding_reloc32_space_get(w15, intra, &cur_space) !=
            LP_RELOC_BINDING_OK) {
            if (diag != NULL) {
                rt_diag_reset(diag);
                diag->code = LITENPU_ERR_BAD_PACKAGE;
                diag->section_id = LP_SECTION_ID_RELOCS;
            }
            return LITENPU_ERR_BAD_PACKAGE;
        }
        if (cur_space != (uint8_t)LP_HWD_SPACE_ONCHIP &&
            cur_space != legacy_space) {
            if (diag != NULL) {
                rt_diag_reset(diag);
                diag->code = LITENPU_ERR_BAD_PACKAGE;
                diag->section_id = LP_SECTION_ID_RELOCS;
                diag->expected = (uint64_t)legacy_space;
                diag->actual = (uint64_t)cur_space;
            }
            return LITENPU_ERR_BAD_PACKAGE;
        }
        if (cur_space != target_space) {
            if (lp_reloc_binding_reloc32_space_set(
                    w15, intra, target_space, &new_w15) !=
                LP_RELOC_BINDING_OK) {
                if (diag != NULL) {
                    rt_diag_reset(diag);
                    diag->code = LITENPU_ERR_BAD_PACKAGE;
                    diag->section_id = LP_SECTION_ID_RELOCS;
                }
                return LITENPU_ERR_BAD_PACKAGE;
            }
            lp_hwd_store_le32(w15_ptr, new_w15);
        }
    }
    return LITENPU_OK;
}

int litenpu_rt_workspace_prepare_templates_ex(
    const litenpu_rt_model_t          *model,
    litenpu_rt_workspace_t            *ws,
    const litenpu_rt_slot_overrides_t *overrides,
    uint8_t                           *out_bytes,
    uint32_t                          *out_len)
{
    lp_slot_binding_t local_bindings[LITENPU_RT_MAX_SLOTS];
    lp_slot_binding_t *bindings = local_bindings;
    bool bindings_heap = false;
    lp_load_diag_t diag;
    uint32_t tsize;
    uint32_t count = 0u;
    int rc;

    if (model == NULL || ws == NULL || ws->model != model) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (rt_workspace_is_stale(ws)) {
        return rt_workspace_stale_error(ws);
    }
    if (out_bytes != NULL && out_len == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    tsize = model->loaded.templates_bytes;
    if (out_len != NULL && out_bytes != NULL &&
        *out_len != 0u && *out_len < tsize) {
        *out_len = tsize;
        return LITENPU_ERR_BOUNDS;
    }
    if (tsize == 0u) {
        if (out_len != NULL) {
            *out_len = 0u;
        }
        return LITENPU_OK;
    }
    if (model->loaded.templates_raw == NULL) {
        return LITENPU_ERR_BAD_PACKAGE;
    }
    if (out_bytes == NULL) {
        if (ws->scratch == NULL ||
            ws->scratch_bytes < (size_t)tsize ||
            rt_size_from_u64((uint64_t)tsize, &ws->scratch_required_bytes) != LITENPU_OK) {
            return LITENPU_ERR_ARENA_TOO_SMALL;
        }
        out_bytes = ws->scratch;
    }

    if (model->slot_count > LITENPU_RT_MAX_SLOTS) {
        uint64_t bytes64 = 0ULL;
        size_t bytes;
        void *mem;
        if (model->dev == NULL ||
            model->dev->hooks.host_alloc == NULL ||
            model->dev->hooks.host_free == NULL) {
            return LITENPU_ERR_POOL_EXHAUSTED;
        }
        if (!rt_mul_u64_safe((uint64_t)model->slot_count,
                             (uint64_t)sizeof(lp_slot_binding_t), &bytes64) ||
            rt_size_from_u64(bytes64, &bytes) != LITENPU_OK) {
            return LITENPU_ERR_NO_MEM;
        }
        mem = model->dev->hooks.host_alloc(model->dev->hooks.user_ctx, bytes, 16u);
        if (mem == NULL) {
            return LITENPU_ERR_NO_MEM;
        }
        bindings = (lp_slot_binding_t *)mem;
        bindings_heap = true;
    }
    rc = litenpu_rt_workspace_get_slot_bindings_ex(
        model, ws, overrides, bindings, model->slot_count, &count);
    if (rc != LITENPU_OK) {
        if (bindings_heap) {
            model->dev->hooks.host_free(model->dev->hooks.user_ctx, bindings);
        }
        return rc;
    }

    litenpu_drv_memcpy(out_bytes, model->loaded.templates_raw, (size_t)tsize);
    rt_diag_reset(&diag);
    rc = rt_rewrite_onchip_template_spaces(
        model, out_bytes, tsize, bindings, count, &diag);
    if (rc == LITENPU_OK) {
        lp_loaded_package_t pkg_view = model->loaded;
        pkg_view.templates_raw = out_bytes;
        rc = lp_binding_apply_relocs(
            out_bytes, tsize, &pkg_view, bindings, count, &diag);
    }
    if (bindings_heap) {
        model->dev->hooks.host_free(model->dev->hooks.user_ctx, bindings);
    }
    if (rc != LITENPU_OK) {
        if (diag.code == LITENPU_OK) {
            diag.code = rc;
        }
        ws->diag = diag;
        return rc;
    }
    if (out_len != NULL) {
        *out_len = tsize;
    }
    return LITENPU_OK;
}

int litenpu_rt_workspace_prepare_templates(
    const litenpu_rt_model_t     *model,
    litenpu_rt_workspace_t       *ws,
    uint8_t                      *out_bytes,
    uint32_t                     *out_len)
{
    return litenpu_rt_workspace_prepare_templates_ex(model, ws, NULL,
                                                     out_bytes, out_len);
}

/* Coalesced Hot-Path Read-Only Snapshot Accessors ---------------------------------------------- */

void litenpu_rt_hot_view_get(
    const litenpu_rt_model_t     *model,
    const litenpu_rt_workspace_t *ws,
    litenpu_rt_hot_view_t        *out)
{
    if (out == NULL) {
        return;
    }
    if (model != NULL) {
        out->loaded             = &model->loaded;
        out->device             = model->dev;
        out->model_slot_count   = model->slot_count;
        out->model_initialized  = model->initialized ? 1u : 0u;
    } else {
        out->loaded             = NULL;
        out->device             = NULL;
        out->model_slot_count   = 0u;
        out->model_initialized  = 0u;
    }
    if (ws != NULL) {
        out->workspace_model       = ws->model;
        out->workspace_slot_count  = ws->slot_count;
        out->workspace_core_id     = ws->core_id;
        out->workspace_initialized = ws->initialized ? 1u : 0u;
        out->sync                  = ws->sync_state;
        out->sync_mutation_generation =
            (ws->sync_state != NULL)
                ? ws->sync_state->mutation_generation : 0u;
        out->sync_bind_version =
            (ws->sync_state != NULL) ? ws->sync_state->bind_version : 0u;
    } else {
        out->workspace_model       = NULL;
        out->workspace_slot_count  = 0u;
        out->workspace_core_id     = 0u;
        out->workspace_initialized = 0u;
        out->sync                  = NULL;
        out->sync_mutation_generation = 0u;
        out->sync_bind_version = 0u;
    }
}

void litenpu_rt_workspace_batch_view_get(
    const litenpu_rt_model_t     *model,
    const litenpu_rt_workspace_t *ws,
    litenpu_rt_batch_view_t      *out)
{
    const litenpu_rt_sync_state_t *sync = NULL;
    size_t size_slot_bytes = 0u;

    if (out == NULL) {
        return;
    }
    out->workspace_model = (ws != NULL) ? ws->model : NULL;
    out->slot_count = (model != NULL) ? model->slot_count : 0u;
    out->workspace_slot_count = (ws != NULL) ? ws->slot_count : 0u;
    out->mutation_generation = 0u;
    out->onchip_fallback_mask = 0u;
    out->onchip_fallback_slot_bytes = 0ULL;
    out->onchip_fallback_bytes = 0ULL;
    out->workspace_initialized =
        (ws != NULL && ws->initialized) ? 1u : 0u;
    out->onchip_ddr_fallback = 0u;
    out->allow_onchip_ddr_fallback = 0u;
    if (ws == NULL) {
        return;
    }
    sync = ws->sync_state;
    if (sync != NULL) {
        out->mutation_generation = sync->mutation_generation;
    }
    out->onchip_fallback_mask = ws->onchip_fallback_mask;
    size_slot_bytes = (size_t)ws->onchip_fallback_slot_bytes;
    out->onchip_fallback_slot_bytes = (uint64_t)size_slot_bytes;
    out->onchip_fallback_bytes = ws->onchip_fallback_bytes;
    out->onchip_ddr_fallback = ws->onchip_ddr_fallback;
    out->allow_onchip_ddr_fallback = ws->allow_onchip_ddr_fallback;
}

bool litenpu_rt_workspace_get_scratch_view(
    const litenpu_rt_workspace_t *ws,
    uint8_t                     **scratch_out,
    size_t                       *scratch_bytes_out)
{
    if (scratch_out == NULL || scratch_bytes_out == NULL) {
        return false;
    }
    *scratch_out = NULL;
    *scratch_bytes_out = 0u;
    if (ws == NULL || !ws->initialized || ws->scratch == NULL) {
        return false;
    }
    *scratch_out = ws->scratch;
    *scratch_bytes_out = ws->scratch_bytes;
    return true;
}

void litenpu_rt_cache_ws_view_get(
    const litenpu_rt_model_t     *model,
    const litenpu_rt_workspace_t *ws,
    litenpu_rt_cache_ws_view_t   *out)
{
    const litenpu_rt_sync_state_t *sync = NULL;

    if (out == NULL) {
        return;
    }
    out->workspace_model = NULL;
    out->workspace_slot_count = 0u;
    out->model_slot_count = (model != NULL) ? model->slot_count : 0u;
    out->sync_mutation_generation = 0u;
    out->workspace_initialized = 0u;
    if (ws == NULL) {
        return;
    }
    sync = ws->sync_state;
    out->workspace_model = ws->model;
    out->workspace_slot_count = ws->slot_count;
    out->workspace_initialized = ws->initialized ? 1u : 0u;
    if (sync != NULL) {
        out->sync_mutation_generation = sync->mutation_generation;
    }
}

bool litenpu_rt_hot_view_get_bindings(
    const litenpu_rt_model_t     *model,
    const litenpu_rt_workspace_t *ws,
    bool                          cache_valid,
    uint32_t                      cached_mutation,
    uint32_t                      cached_version,
    uint32_t                      cached_bo_epoch,
    litenpu_rt_hot_view_t        *out)
{
    const litenpu_rt_sync_state_t *sync;
    litenpu_device_t              *dev;
    uint32_t                       epoch;
    uint32_t                       slot_count;

    litenpu_rt_hot_view_get(model, ws, out);
    if (!cache_valid || model == NULL || ws == NULL || !ws->initialized ||
        ws->dev == NULL ||
        ws->lifecycle_state != (uint8_t)LITENPU_RT_WS_STATE_READY) {
        return false;
    }
    sync = ws->sync_state;
    if (sync == NULL ||
        sync->mutation_generation != cached_mutation ||
        sync->bind_version != cached_version) {
        return false;
    }
    if (!ws->bo_epoch_valid || !sync->bind_epoch_valid || !sync->bind_valid) {
        return false;
    }
    slot_count = ws->slot_count;
    if (sync->bind_slot_count != slot_count ||
        slot_count > (uint32_t)LITENPU_RT_MAX_SLOTS) {
        return false;
    }
    dev = ws->dev;
    epoch = litenpu_dev_bo_epoch_load(dev);
    return (ws->bo_epoch_seen == epoch &&
            sync->bind_epoch_seen == epoch &&
            cached_bo_epoch == epoch);
}

bool litenpu_rt_workspace_bindings_cached_valid(
    const litenpu_rt_workspace_t *ws,
    uint32_t                      cached_mutation,
    uint32_t                      cached_version,
    uint32_t                      cached_bo_epoch)
{
    const litenpu_rt_sync_state_t *sync;
    litenpu_device_t              *dev;
    uint32_t                       epoch;
    uint32_t                       slot_count;

    if (ws == NULL || !ws->initialized || ws->dev == NULL ||
        ws->lifecycle_state != (uint8_t)LITENPU_RT_WS_STATE_READY) {
        return false;
    }
    sync = ws->sync_state;
    if (sync == NULL ||
        sync->mutation_generation != cached_mutation ||
        sync->bind_version != cached_version) {
        return false;
    }
    if (!ws->bo_epoch_valid || !sync->bind_epoch_valid || !sync->bind_valid) {
        return false;
    }
    slot_count = ws->slot_count;
    if (sync->bind_slot_count != slot_count ||
        slot_count > (uint32_t)LITENPU_RT_MAX_SLOTS) {
        return false;
    }
    dev = ws->dev;
    epoch = litenpu_dev_bo_epoch_load(dev);
    if (ws->bo_epoch_seen != epoch ||
        sync->bind_epoch_seen != epoch ||
        cached_bo_epoch != epoch) {
        return false;
    }
    return true;
}

void litenpu_rt_sync_state_cache_view(
    litenpu_rt_sync_state_t      *sync,
    litenpu_rt_sync_cache_view_t *out)
{
    if (out == NULL) {
        return;
    }
    if (sync == NULL) {
        out->entries = NULL;
        out->ranges = NULL;
        out->bind_version = 0u;
        return;
    }
    if (sync->cache_bind_version != sync->bind_version) {
        litenpu_drv_memzero(sync->cache, sizeof(sync->cache));
        sync->range_used = 0u;
        sync->cache_bind_version = sync->bind_version;
    }
    out->entries      = sync->cache;
    out->ranges       = sync->ranges;
    out->bind_version = sync->bind_version;
}
