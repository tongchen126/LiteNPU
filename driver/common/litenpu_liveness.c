/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Phase 5 MF-15 pure def-use/liveness analyzer over the validated v6
 * ExecutionPlan.
 *
 * The analyzer is intentionally read-only and deterministic. It never mutates
 * the plan, never allocates, carries no global mutable state, and performs no
 * I/O. It reasons over tensor descriptors/spans, buffer slots, ordered
 * step/access intervals, and V6IoRecord metadata using bounded fixed-capacity
 * interval sets; overflow of the conservative interval bound rejects the query
 * with LITENPU_LIVENESS_REASON_COMPLEX_LIVENESS instead of over-claiming.
 */

#include "litenpu_liveness.h"
#include "litenpu_layout.h"
#include "litenpu_plan_decode.h"
#include "litenpu_op_registry_gen.h"

/* Named Local Constants ------------------------------------------------------------------------ */

#define LV_MAX_INTERVALS      LITENPU_LIVENESS_MAX_INTERVALS
#define LV_ALIGN_MASK(align)  ((align) - 1ULL)
#define LV_SLOT_INPUT         0u
#define LV_SLOT_OUTPUT        5u
#define LV_XFORM_NONE         0u

/* Bounded Interval Set ------------------------------------------------------------------------- */

typedef struct {
    uint64_t lo;
    uint64_t hi;
} lv_seg_t;

typedef struct {
    lv_seg_t seg[LV_MAX_INTERVALS];
    uint32_t count;
} lv_set_t;

static void lv_set_clear(lv_set_t *s)
{
    uint32_t i;
    s->count = 0u;
    for (i = 0u; i < LV_MAX_INTERVALS; ++i) {
        s->seg[i].lo = 0ULL;
        s->seg[i].hi = 0ULL;
    }
}

static bool lv_set_add(lv_set_t *s, uint64_t lo, uint64_t hi)
{
    lv_seg_t tmp[LV_MAX_INTERVALS + 1u];
    uint32_t out = 0u;
    uint32_t i;
    uint64_t nlo = lo;
    uint64_t nhi = hi;
    bool     inserted = false;

    if (lo >= hi) {
        return true;
    }
    for (i = 0u; i < s->count; ++i) {
        lv_seg_t seg = s->seg[i];
        if (seg.hi < nlo) {
            if (out >= (LV_MAX_INTERVALS + 1u)) {
                return false;
            }
            tmp[out] = seg;
            out += 1u;
            continue;
        }
        if (!inserted && seg.lo > nhi) {
            if (out >= (LV_MAX_INTERVALS + 1u)) {
                return false;
            }
            tmp[out].lo = nlo;
            tmp[out].hi = nhi;
            out += 1u;
            inserted = true;
            if (out >= (LV_MAX_INTERVALS + 1u)) {
                return false;
            }
            tmp[out] = seg;
            out += 1u;
            continue;
        }
        /* Half-open intervals [lo, hi): overlap or exactly adjacent merge. */
        if (seg.lo < nlo) {
            nlo = seg.lo;
        }
        if (seg.hi > nhi) {
            nhi = seg.hi;
        }
    }
    if (!inserted) {
        if (out >= (LV_MAX_INTERVALS + 1u)) {
            return false;
        }
        tmp[out].lo = nlo;
        tmp[out].hi = nhi;
        out += 1u;
    }
    if (out > LV_MAX_INTERVALS) {
        return false;
    }
    for (i = 0u; i < out; ++i) {
        s->seg[i] = tmp[i];
    }
    s->count = out;
    return true;
}

static bool lv_set_subtract(lv_set_t *s, uint64_t lo, uint64_t hi)
{
    lv_seg_t tmp[LV_MAX_INTERVALS + 1u];
    uint32_t out = 0u;
    uint32_t i;

    if (lo >= hi) {
        return true;
    }
    for (i = 0u; i < s->count; ++i) {
        lv_seg_t seg = s->seg[i];
        if (seg.hi <= lo || seg.lo >= hi) {
            if (out >= (LV_MAX_INTERVALS + 1u)) {
                return false;
            }
            tmp[out] = seg;
            out += 1u;
            continue;
        }
        if (seg.lo < lo) {
            if (out >= (LV_MAX_INTERVALS + 1u)) {
                return false;
            }
            tmp[out].lo = seg.lo;
            tmp[out].hi = lo;
            out += 1u;
        }
        if (seg.hi > hi) {
            if (out >= (LV_MAX_INTERVALS + 1u)) {
                return false;
            }
            tmp[out].lo = hi;
            tmp[out].hi = seg.hi;
            out += 1u;
        }
    }
    if (out > LV_MAX_INTERVALS) {
        return false;
    }
    for (i = 0u; i < out; ++i) {
        s->seg[i] = tmp[i];
    }
    s->count = out;
    return true;
}

static bool lv_set_contains(const lv_set_t *s, uint64_t lo, uint64_t hi)
{
    uint32_t i;
    if (lo >= hi) {
        return true;
    }
    for (i = 0u; i < s->count; ++i) {
        if (s->seg[i].lo <= lo && s->seg[i].hi >= hi) {
            return true;
        }
        if (s->seg[i].lo > lo) {
            return false;
        }
    }
    return false;
}

/* Primitive Helpers ---------------------------------------------------------------------------- */

static bool lv_add_u64(uint64_t a, uint64_t b, uint64_t *out)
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

static bool lv_clip_u64(
    uint64_t a0,
    uint64_t a1,
    uint64_t b0,
    uint64_t b1,
    uint64_t *o0,
    uint64_t *o1)
{
    uint64_t lo = (a0 > b0) ? a0 : b0;
    uint64_t hi = (a1 < b1) ? a1 : b1;
    if (lo >= hi) {
        return false;
    }
    *o0 = lo;
    *o1 = hi;
    return true;
}

static bool lv_interval_overlap(
    uint64_t a0,
    uint64_t a1,
    uint64_t b0,
    uint64_t b1)
{
    return (a0 < b1) && (b0 < a1);
}

static bool lv_is_power_of_two_u64(uint64_t v)
{
    return (v != 0ULL) && ((v & (v - 1ULL)) == 0ULL);
}

static bool lv_align_mask_valid(uint64_t align)
{
    return lv_is_power_of_two_u64(align);
}

/* Reason / Family Diagnostic Strings ----------------------------------------------------------- */

const char *litenpu_liveness_reason_str(int reason_code)
{
    switch ((litenpu_liveness_reason_t)reason_code) {
    case LITENPU_LIVENESS_REASON_OK:
        return "direct-IO eligible";
    case LITENPU_LIVENESS_REASON_OK_ZERO_BYTES:
        return "direct-IO eligible (zero logical bytes)";
    case LITENPU_LIVENESS_REASON_OK_PADDED_CANONICALIZED:
        return "direct-IO eligible (padded row/tail layout canonicalized by runtime copy)";
    case LITENPU_LIVENESS_REASON_NULL_ARG:
        return "liveness NULL argument";
    case LITENPU_LIVENESS_REASON_INVALID_ARG:
        return "liveness invalid argument";
    case LITENPU_LIVENESS_REASON_IO_INDEX_BOUNDS:
        return "IO index out of range";
    case LITENPU_LIVENESS_REASON_IO_RECORD_READ_FAILED:
        return "IO record read/validation failed";
    case LITENPU_LIVENESS_REASON_IO_TENSOR_MISSING:
        return "IO tensor/span not found in plan";
    case LITENPU_LIVENESS_REASON_IO_TENSOR_AMBIGUOUS:
        return "IO tensor/span match is ambiguous";
    case LITENPU_LIVENESS_REASON_MULTI_SPAN_IO:
        return "multi-span IO tensor unsupported for direct IO";
    case LITENPU_LIVENESS_REASON_BUFFER_SLOT_INVALID:
        return "IO span buffer slot invalid";
    case LITENPU_LIVENESS_REASON_SPAN_BOUNDS:
        return "IO tensor span exceeds buffer slot bounds";
    case LITENPU_LIVENESS_REASON_SPAN_CONTAINS_LOGICAL_FAILED:
        return "IO logical range not contained in tensor span";
    case LITENPU_LIVENESS_REASON_LAYOUT_TILED_BLOCKED:
        return "IO tensor layout TILED_BLOCKED unsupported for direct IO";
    case LITENPU_LIVENESS_REASON_LAYOUT_ONCHIP:
        return "IO tensor layout ONCHIP unsupported for direct IO";
    case LITENPU_LIVENESS_REASON_LAYOUT_UNKNOWN:
        return "IO tensor layout kind unknown";
    case LITENPU_LIVENESS_REASON_LAYOUT_ROW_STRIDE:
        return "IO tensor row stride smaller than logical row bytes";
    case LITENPU_LIVENESS_REASON_ACCESS_MODE:
        return "plan access mode invalid";
    case LITENPU_LIVENESS_REASON_ACCESS_BOUNDS:
        return "plan access interval out of bounds/overflow";
    case LITENPU_LIVENESS_REASON_STEP_KIND:
        return "plan step kind invalid";
    case LITENPU_LIVENESS_REASON_STEP_ENGINE:
        return "plan step engine invalid";
    case LITENPU_LIVENESS_REASON_OP_FAMILY_UNSUPPORTED:
        return "plan op family unsupported for direct IO";
    case LITENPU_LIVENESS_REASON_FIRST_OP_UNSUPPORTED:
        return "first accessing op family unsupported for direct IO";
    case LITENPU_LIVENESS_REASON_LAST_OP_UNSUPPORTED:
        return "last producer op family unsupported for direct IO";
    case LITENPU_LIVENESS_REASON_OUTPUT_NEVER_WRITTEN:
        return "output logical range never written by its tensor";
    case LITENPU_LIVENESS_REASON_OUTPUT_PARTIAL_WRITE:
        return "output logical range only partially written";
    case LITENPU_LIVENESS_REASON_OUTPUT_FOREIGN_WRITE:
        return "output logical range final bytes overwritten by foreign tensor";
    case LITENPU_LIVENESS_REASON_OUTPUT_READ_BEFORE_WRITE:
        return "output logical range read before defined";
    case LITENPU_LIVENESS_REASON_INPUT_OVERLAP_CONFLICT:
        return "input IO span overlaps another input IO span";
    case LITENPU_LIVENESS_REASON_OUTPUT_OVERLAP_CONFLICT:
        return "output IO span overlaps another output IO span";
    case LITENPU_LIVENESS_REASON_IO_IN_OUT_ALIAS:
        return "input and output IO spans alias";
    case LITENPU_LIVENESS_REASON_IO_PARTIAL_OVERLAP:
        return "IO span partially overlaps another IO span";
    case LITENPU_LIVENESS_REASON_IO_ALIAS_CONFLICT:
        return "IO span aliases another IO span";
    case LITENPU_LIVENESS_REASON_STATE_INOUT_UNSUPPORTED:
        return "STATE_INOUT direct IO unsupported (requires explicit in-place view)";
    case LITENPU_LIVENESS_REASON_COMPLEX_LIVENESS:
        return "liveness interval capacity exceeded (conservative reject)";
    case LITENPU_LIVENESS_REASON_VIEW_MISSING:
        return "tensor view/info missing";
    case LITENPU_LIVENESS_REASON_VIEW_DTYPE_MISMATCH:
        return "tensor view dtype mismatch";
    case LITENPU_LIVENESS_REASON_VIEW_NEEDS_QUANT:
        return "tensor view requires FP32 quantize/dequantize staging";
    case LITENPU_LIVENESS_REASON_VIEW_LAYOUT_XFORM:
        return "tensor view requires layout transform staging";
    case LITENPU_LIVENESS_REASON_VIEW_NOT_CONTIGUOUS:
        return "tensor view is strided and requires staging pack/unpack";
    case LITENPU_LIVENESS_REASON_VIEW_PREPACK_REQUIRES_STAGING:
        return "input tensor view requires prepack staging";
    case LITENPU_LIVENESS_REASON_VIEW_PACKED4_UNSUPPORTED:
        return "packed INT4/UINT4 tensor view unsupported for direct IO";
    case LITENPU_LIVENESS_REASON_VIEW_PHYS_ADDR_MISSING:
        return "external zero-copy view phys_addr is invalid";
    case LITENPU_LIVENESS_REASON_VIEW_ALIGNMENT:
        return "tensor view physical address/offset not 64B aligned";
    case LITENPU_LIVENESS_REASON_VIEW_SIZE_ALIGNMENT:
        return "external output zero-copy logical byte size not 64B aligned";
    case LITENPU_LIVENESS_REASON_VIEW_BYTE_SIZE:
        return "tensor view logical byte size mismatch";
    case LITENPU_LIVENESS_REASON_VIEW_PADDED_REQUIRES_CANONICALIZE:
        return "padded row/tail layout requires runtime canonicalization (strict exact-layout direct IO rejected)";
    case LITENPU_LIVENESS_REASON_VIEW_UNSUPPORTED:
        return "tensor view unsupported for direct IO";
    case LITENPU_LIVENESS_REASON_STATE_ROLE_REQUIRED:
        return "STATE_INOUT requires explicit input or output role";
    case LITENPU_LIVENESS_REASON_ROLE_MISMATCH:
        return "caller liveness role mismatches IO record direction";
    case LITENPU_LIVENESS_REASON_STATE_MULTI:
        return "multiple STATE_INOUT records unsupported in v0";
    case LITENPU_LIVENESS_REASON_STATE_CPU_FALLBACK:
        return "STATE_INOUT requires pure-HW plan without CPU fallback layers";
    case LITENPU_LIVENESS_REASON_STATE_QUANT_STEP:
        return "STATE_INOUT unsupported with plan quantize/dequantize steps";
    case LITENPU_LIVENESS_REASON_STATE_LAYOUT_STEP:
        return "STATE_INOUT requires pure-HW single-segment plan without layout/prepass steps";
    case LITENPU_LIVENESS_REASON_STATE_PREPACK:
        return "STATE_INOUT unsupported with input prepack staging";
    case LITENPU_LIVENESS_REASON_STATE_NON_RAW:
        return "STATE_INOUT requires native contiguous RAW layout";
    case LITENPU_LIVENESS_REASON_STATE_NOT_CONTIGUOUS:
        return "STATE_INOUT requires exact contiguous layout without row or tail padding";
    case LITENPU_LIVENESS_REASON_STATE_ALIGNMENT:
        return "STATE_INOUT offset and byte size must be 64B aligned and non-zero";
    case LITENPU_LIVENESS_REASON_STATE_SLOT_INVALID:
        return "STATE_INOUT role tensor must map to canonical input/output buffer slot";
    case LITENPU_LIVENESS_REASON_STATE_PAIR_MISMATCH:
        return "STATE_INOUT input and output tensors must match in dtype, shape, size, and RAW layout";
    case LITENPU_LIVENESS_REASON_STATE_ACCESS_INVALID:
        return "STATE_INOUT input-role slot must be read and never overwritten in-place";
    default:
        return "unknown liveness reason";
    }
}

int litenpu_liveness_reason_rc(int reason_code)
{
    switch ((litenpu_liveness_reason_t)reason_code) {
    case LITENPU_LIVENESS_REASON_OK:
    case LITENPU_LIVENESS_REASON_OK_ZERO_BYTES:
    case LITENPU_LIVENESS_REASON_OK_PADDED_CANONICALIZED:
        return LITENPU_OK;
    case LITENPU_LIVENESS_REASON_NULL_ARG:
        return LITENPU_ERR_NULL_PTR;
    case LITENPU_LIVENESS_REASON_IO_INDEX_BOUNDS:
    case LITENPU_LIVENESS_REASON_SPAN_BOUNDS:
    case LITENPU_LIVENESS_REASON_SPAN_CONTAINS_LOGICAL_FAILED:
    case LITENPU_LIVENESS_REASON_ACCESS_BOUNDS:
    case LITENPU_LIVENESS_REASON_VIEW_BYTE_SIZE:
        return LITENPU_ERR_BOUNDS;
    case LITENPU_LIVENESS_REASON_VIEW_ALIGNMENT:
    case LITENPU_LIVENESS_REASON_VIEW_SIZE_ALIGNMENT:
    case LITENPU_LIVENESS_REASON_STATE_ALIGNMENT:
        return LITENPU_ERR_ALIGNMENT;
    case LITENPU_LIVENESS_REASON_VIEW_DTYPE_MISMATCH:
    case LITENPU_LIVENESS_REASON_VIEW_PACKED4_UNSUPPORTED:
        return LITENPU_ERR_UNSUPPORTED_DTYPE;
    case LITENPU_LIVENESS_REASON_LAYOUT_TILED_BLOCKED:
    case LITENPU_LIVENESS_REASON_LAYOUT_ONCHIP:
    case LITENPU_LIVENESS_REASON_OP_FAMILY_UNSUPPORTED:
    case LITENPU_LIVENESS_REASON_FIRST_OP_UNSUPPORTED:
    case LITENPU_LIVENESS_REASON_LAST_OP_UNSUPPORTED:
    case LITENPU_LIVENESS_REASON_STATE_INOUT_UNSUPPORTED:
    case LITENPU_LIVENESS_REASON_STATE_MULTI:
    case LITENPU_LIVENESS_REASON_STATE_CPU_FALLBACK:
    case LITENPU_LIVENESS_REASON_STATE_QUANT_STEP:
    case LITENPU_LIVENESS_REASON_STATE_LAYOUT_STEP:
    case LITENPU_LIVENESS_REASON_STATE_PREPACK:
    case LITENPU_LIVENESS_REASON_STATE_NON_RAW:
    case LITENPU_LIVENESS_REASON_STATE_NOT_CONTIGUOUS:
    case LITENPU_LIVENESS_REASON_VIEW_NEEDS_QUANT:
    case LITENPU_LIVENESS_REASON_VIEW_LAYOUT_XFORM:
    case LITENPU_LIVENESS_REASON_VIEW_NOT_CONTIGUOUS:
    case LITENPU_LIVENESS_REASON_VIEW_PREPACK_REQUIRES_STAGING:
    case LITENPU_LIVENESS_REASON_VIEW_PADDED_REQUIRES_CANONICALIZE:
    case LITENPU_LIVENESS_REASON_VIEW_UNSUPPORTED:
        return LITENPU_ERR_UNSUPPORTED_OP;
    case LITENPU_LIVENESS_REASON_IO_TENSOR_MISSING:
    case LITENPU_LIVENESS_REASON_IO_TENSOR_AMBIGUOUS:
    case LITENPU_LIVENESS_REASON_MULTI_SPAN_IO:
    case LITENPU_LIVENESS_REASON_BUFFER_SLOT_INVALID:
    case LITENPU_LIVENESS_REASON_LAYOUT_UNKNOWN:
    case LITENPU_LIVENESS_REASON_LAYOUT_ROW_STRIDE:
    case LITENPU_LIVENESS_REASON_ACCESS_MODE:
    case LITENPU_LIVENESS_REASON_STEP_KIND:
    case LITENPU_LIVENESS_REASON_STEP_ENGINE:
    case LITENPU_LIVENESS_REASON_OUTPUT_NEVER_WRITTEN:
    case LITENPU_LIVENESS_REASON_OUTPUT_PARTIAL_WRITE:
    case LITENPU_LIVENESS_REASON_OUTPUT_FOREIGN_WRITE:
    case LITENPU_LIVENESS_REASON_OUTPUT_READ_BEFORE_WRITE:
    case LITENPU_LIVENESS_REASON_INPUT_OVERLAP_CONFLICT:
    case LITENPU_LIVENESS_REASON_OUTPUT_OVERLAP_CONFLICT:
    case LITENPU_LIVENESS_REASON_IO_IN_OUT_ALIAS:
    case LITENPU_LIVENESS_REASON_IO_PARTIAL_OVERLAP:
    case LITENPU_LIVENESS_REASON_IO_ALIAS_CONFLICT:
    case LITENPU_LIVENESS_REASON_COMPLEX_LIVENESS:
    case LITENPU_LIVENESS_REASON_IO_RECORD_READ_FAILED:
    case LITENPU_LIVENESS_REASON_STATE_SLOT_INVALID:
    case LITENPU_LIVENESS_REASON_STATE_PAIR_MISMATCH:
    case LITENPU_LIVENESS_REASON_STATE_ACCESS_INVALID:
        return LITENPU_ERR_BAD_PLAN;
    case LITENPU_LIVENESS_REASON_STATE_ROLE_REQUIRED:
    case LITENPU_LIVENESS_REASON_ROLE_MISMATCH:
    case LITENPU_LIVENESS_REASON_INVALID_ARG:
    case LITENPU_LIVENESS_REASON_VIEW_MISSING:
    case LITENPU_LIVENESS_REASON_VIEW_PHYS_ADDR_MISSING:
    default:
        return LITENPU_ERR_INVALID_ARG;
    }
}

static bool lv_family_supported(uint8_t family)
{
    switch ((litenpu_liveness_family_t)family) {
    case LITENPU_LIVENESS_FAMILY_GEMM_CONV:
    case LITENPU_LIVENESS_FAMILY_NORM:
    case LITENPU_LIVENESS_FAMILY_POINTWISE:
    case LITENPU_LIVENESS_FAMILY_TRANSPOSE:
    case LITENPU_LIVENESS_FAMILY_GATHER:
    case LITENPU_LIVENESS_FAMILY_DATA_MOVE:
    case LITENPU_LIVENESS_FAMILY_CPU_FALLBACK:
    case LITENPU_LIVENESS_FAMILY_LAYOUT:
        return true;
    case LITENPU_LIVENESS_FAMILY_NONE:
    case LITENPU_LIVENESS_FAMILY_SYNC:
    case LITENPU_LIVENESS_FAMILY_UNKNOWN:
    default:
        return false;
    }
}

/* Validate Result Helper ----------------------------------------------------------------------- */

static void lv_result_clear(litenpu_liveness_result_t *r)
{
    litenpu_drv_memzero(r, sizeof(*r));
    r->first_access_step = (uint32_t)LITENPU_LIVENESS_NO_STEP;
    r->last_access_step  = (uint32_t)LITENPU_LIVENESS_NO_STEP;
    r->first_read_step   = (uint32_t)LITENPU_LIVENESS_NO_STEP;
    r->last_read_step    = (uint32_t)LITENPU_LIVENESS_NO_STEP;
    r->first_write_step  = (uint32_t)LITENPU_LIVENESS_NO_STEP;
    r->last_write_step   = (uint32_t)LITENPU_LIVENESS_NO_STEP;
    r->producer_step     = (uint32_t)LITENPU_LIVENESS_NO_STEP;
    r->input_index       = (uint32_t)LITENPU_LIVENESS_NO_STEP;
    r->output_index      = (uint32_t)LITENPU_LIVENESS_NO_STEP;
    r->tensor_index      = (uint32_t)LITENPU_LIVENESS_NO_STEP;
    r->io_record_index   = (uint32_t)LITENPU_LIVENESS_NO_STEP;
    r->span_index        = (uint16_t)0xFFFFu;
    r->buffer_slot       = (uint16_t)0xFFFFu;
    r->required_align_bytes = (uint64_t)LITENPU_ALIGN_BYTES;
    r->reason_code       = (int)LITENPU_LIVENESS_REASON_OK;
    r->reason            = litenpu_liveness_reason_str(r->reason_code);
}

static void lv_result_set_reason(
    litenpu_liveness_result_t *r,
    litenpu_liveness_reason_t  reason)
{
    r->reason_code = (int)reason;
    r->reason = litenpu_liveness_reason_str((int)reason);
}

static void lv_result_set_fail(
    litenpu_liveness_result_t *r,
    litenpu_liveness_reason_t  reason)
{
    r->plan_eligible = false;
    r->eligible = false;
    r->view_eligible = false;
    r->flags &= ~(LITENPU_LIVENESS_FLAG_ELIGIBLE |
                  LITENPU_LIVENESS_FLAG_PLAN_ELIGIBLE |
                  LITENPU_LIVENESS_FLAG_VIEW_ELIGIBLE);
    r->reason_code = (int)reason;
    r->reason = litenpu_liveness_reason_str((int)reason);
}

/* IO Record Selection & Tensor Mapping --------------------------------------------------------- */

typedef struct {
    uint32_t                 record_index;
    uint32_t                 input_index;
    uint32_t                 output_index;
    litenpu_v6_io_record_t   rec;
} lv_io_sel_t;

static int lv_select_io_record(
    const lp_loaded_package_t           *loaded,
    const litenpu_v6_constants_header_t *cmeta,
    uint8_t                              is_output,
    uint32_t                             io_idx,
    lv_io_sel_t                         *sel)
{
    uint32_t io_count;
    uint32_t seen_in = 0u;
    uint32_t seen_out = 0u;
    uint32_t i;
    bool     found = false;
    int      rc;

    io_count = cmeta->io_records_size >> (uint32_t)LITENPU_LIVENESS_IO_RECORD_SHIFT;
    for (i = 0u; i < io_count; ++i) {
        litenpu_v6_io_record_t rec;
        bool is_in;
        bool is_out;
        uint32_t in_ord = (uint32_t)LITENPU_LIVENESS_NO_STEP;
        uint32_t out_ord = (uint32_t)LITENPU_LIVENESS_NO_STEP;

        rc = litenpu_v6_read_io_record(loaded, cmeta, i, &rec);
        if (rc != LITENPU_OK) {
            return rc;
        }
        is_in = (rec.direction == (uint8_t)LITENPU_IO_DIR_INPUT ||
                 rec.direction == (uint8_t)LITENPU_IO_DIR_STATE_INOUT);
        is_out = (rec.direction == (uint8_t)LITENPU_IO_DIR_OUTPUT ||
                  rec.direction == (uint8_t)LITENPU_IO_DIR_STATE_INOUT);
        if (is_in) {
            in_ord = seen_in;
            seen_in += 1u;
        }
        if (is_out) {
            out_ord = seen_out;
            seen_out += 1u;
        }
        if (!found) {
            if (is_output != 0u) {
                if (is_out && out_ord == io_idx) {
                    sel->record_index = i;
                    sel->input_index = in_ord;
                    sel->output_index = out_ord;
                    sel->rec = rec;
                    found = true;
                }
            } else {
                if (is_in && in_ord == io_idx) {
                    sel->record_index = i;
                    sel->input_index = in_ord;
                    sel->output_index = out_ord;
                    sel->rec = rec;
                    found = true;
                }
            }
        }
    }
    if (!found) {
        return LITENPU_ERR_BOUNDS;
    }
    return LITENPU_OK;
}

static int lv_select_io_record_by_index(
    const lp_loaded_package_t           *loaded,
    const litenpu_v6_constants_header_t *cmeta,
    uint32_t                             record_index,
    lv_io_sel_t                         *sel)
{
    uint32_t io_count;
    uint32_t seen_in = 0u;
    uint32_t seen_out = 0u;
    uint32_t i;
    int      rc;

    io_count = cmeta->io_records_size >> (uint32_t)LITENPU_LIVENESS_IO_RECORD_SHIFT;
    if (record_index >= io_count) {
        return LITENPU_ERR_BOUNDS;
    }
    for (i = 0u; i <= record_index; ++i) {
        litenpu_v6_io_record_t rec;
        bool is_in;
        bool is_out;

        rc = litenpu_v6_read_io_record(loaded, cmeta, i, &rec);
        if (rc != LITENPU_OK) {
            return rc;
        }
        is_in = (rec.direction == (uint8_t)LITENPU_IO_DIR_INPUT ||
                 rec.direction == (uint8_t)LITENPU_IO_DIR_STATE_INOUT);
        is_out = (rec.direction == (uint8_t)LITENPU_IO_DIR_OUTPUT ||
                  rec.direction == (uint8_t)LITENPU_IO_DIR_STATE_INOUT);
        if (i == record_index) {
            sel->record_index = i;
            sel->input_index  = is_in ? seen_in : (uint32_t)LITENPU_LIVENESS_NO_STEP;
            sel->output_index = is_out ? seen_out : (uint32_t)LITENPU_LIVENESS_NO_STEP;
            sel->rec          = rec;
            return LITENPU_OK;
        }
        if (is_in) {
            seen_in += 1u;
        }
        if (is_out) {
            seen_out += 1u;
        }
    }
    return LITENPU_ERR_BOUNDS;
}

typedef struct {
    bool                   found;
    bool                   ambiguous;
    uint32_t               score;
    uint32_t               tensor_index;
    uint32_t               span_index;
    lp_tensor_desc_t       td;
    lp_memory_span_t       span;
} lv_tensor_match_t;

static int lv_find_io_tensor(
    const lp_loaded_package_t *loaded,
    const litenpu_v6_io_record_t *rec,
    bool is_output,
    lv_tensor_match_t *out)
{
    uint32_t i;
    uint32_t s;
    int      rc;

    litenpu_drv_memzero(out, sizeof(*out));
    if (loaded->tensors_raw == NULL || loaded->tensor_count == 0u) {
        return LITENPU_OK;
    }
    for (i = 0u; i < loaded->tensor_count; ++i) {
        lp_tensor_desc_t td;
        rc = lp_load_read_tensor(loaded, i, &td);
        if (rc != LITENPU_OK) {
            return rc;
        }
        if (td.dtype != rec->dtype || td.span_count == 0u) {
            continue;
        }
        for (s = 0u; s < (uint32_t)td.span_count; ++s) {
            const lp_memory_span_t *sp = &td.spans[s];
            lp_buffer_slot_t        buf;
            uint32_t                score = 0u;
            uint16_t                want_slot;
            uint8_t                 want_owner;

            if ((uint32_t)sp->buffer_slot >= loaded->buffer_count) {
                continue;
            }
            if (sp->byte_offset != rec->arena_offset ||
                sp->byte_len < rec->byte_size) {
                continue;
            }
            rc = lp_load_read_buffer(loaded, (uint32_t)sp->buffer_slot, &buf);
            if (rc != LITENPU_OK) {
                return rc;
            }
            want_slot  = is_output ? (uint16_t)LV_SLOT_OUTPUT : (uint16_t)LV_SLOT_INPUT;
            want_owner = is_output ? (uint8_t)LP_BUF_OWNER_OUTPUT : (uint8_t)LP_BUF_OWNER_INPUT;
            if (buf.owner_class == want_owner) {
                score += 8u;
            }
            if (sp->buffer_slot == want_slot) {
                score += 4u;
            }
            if (sp->byte_len == rec->byte_size) {
                score += 2u;
            }
            if (td.row_stride_bytes == rec->row_stride_bytes) {
                score += 1u;
            }
            if (!out->found || score > out->score) {
                out->found = true;
                out->ambiguous = false;
                out->score = score;
                out->tensor_index = i;
                out->span_index = s;
                out->td = td;
                out->span = *sp;
            } else if (score == out->score &&
                       (out->tensor_index != i || out->span_index != s)) {
                out->ambiguous = true;
            }
            break;
        }
    }
    return LITENPU_OK;
}

/* Access Iterator (step.access[] plus tile-loop stage accesses) -------------------------------- */

typedef struct {
    uint32_t phase;          /* 0: direct access pool, 1: stage pool */
    uint32_t index;
    uint32_t end;
    uint32_t stage_index;
    uint32_t stage_end;
    uint32_t stage_offset;
    uint32_t stage_count;
    uint32_t stage_base;
    bool     stage_active;
} lv_access_iter_t;

static int lv_access_iter_init(
    const lp_loaded_package_t *loaded,
    const lp_step_t           *step,
    lv_access_iter_t          *it)
{
    uint64_t aend;
    uint64_t send;

    litenpu_drv_memzero(it, sizeof(*it));
    if ((uint64_t)step->access_offset + (uint64_t)step->access_count >
        (uint64_t)loaded->access_count) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if ((uint64_t)step->tile_loop.stage_offset +
            (uint64_t)step->tile_loop.stage_count >
        (uint64_t)loaded->stage_count) {
        return LITENPU_ERR_BAD_PLAN;
    }
    aend = (uint64_t)step->access_offset + (uint64_t)step->access_count;
    send = (uint64_t)step->tile_loop.stage_offset +
           (uint64_t)step->tile_loop.stage_count;
    if (aend > 0xFFFFFFFFULL || send > 0xFFFFFFFFULL) {
        return LITENPU_ERR_BAD_PLAN;
    }
    it->phase = 0u;
    it->index = step->access_offset;
    it->end = (uint32_t)aend;
    it->stage_index = step->tile_loop.stage_offset;
    it->stage_end = (uint32_t)send;
    it->stage_base = 0u;
    it->stage_offset = 0u;
    it->stage_count = 0u;
    it->stage_active = false;
    return LITENPU_OK;
}

/* Returns 1 when an access was produced, 0 when iteration is complete, negative on error. */
static int lv_access_iter_next(
    const lp_loaded_package_t *loaded,
    lv_access_iter_t          *it,
    lp_access_t               *out)
{
    int rc;

    if (it->phase == 0u) {
        if (it->index < it->end) {
            rc = lp_load_read_access(loaded, it->index, out);
            if (rc != LITENPU_OK) {
                return rc;
            }
            it->index += 1u;
            return 1;
        }
        it->phase = 1u;
    }
    for (;;) {
        if (!it->stage_active) {
            lp_tile_stage_t stage;
            if (it->stage_index >= it->stage_end) {
                return 0;
            }
            rc = lp_load_read_stage(loaded, it->stage_index, &stage);
            if (rc != LITENPU_OK) {
                return rc;
            }
            it->stage_index += 1u;
            if ((uint64_t)stage.access_offset + (uint64_t)stage.access_count >
                (uint64_t)loaded->access_count) {
                return LITENPU_ERR_BAD_PLAN;
            }
            if (stage.access_count == 0u) {
                continue;
            }
            it->stage_base = stage.access_offset;
            it->stage_offset = 0u;
            it->stage_count = stage.access_count;
            it->stage_active = true;
        }
        if (it->stage_offset < it->stage_count) {
            rc = lp_load_read_access(loaded,
                                     it->stage_base + it->stage_offset, out);
            if (rc != LITENPU_OK) {
                return rc;
            }
            it->stage_offset += 1u;
            return 1;
        }
        it->stage_active = false;
    }
}

/* Step / Op Family Classification -------------------------------------------------------------- */

static uint8_t lv_step_family(
    const lp_loaded_package_t *loaded,
    uint32_t                   step_index,
    const lp_step_t           *step,
    uint8_t                   *op_type_out)
{
    lp_op_record_t rec;
    int            rc;

    *op_type_out = (uint8_t)LITENPU_OP_NOP;
    if (step->kind == (uint8_t)LP_STEP_TRANSPOSE) {
        *op_type_out = (uint8_t)LITENPU_OP_TRANSPOSE_2D;
        return (uint8_t)LITENPU_LIVENESS_FAMILY_TRANSPOSE;
    }
    if (step->kind != (uint8_t)LP_STEP_COMPUTE_HW &&
        step->kind != (uint8_t)LP_STEP_COMPUTE_CPU) {
        if (step->kind == (uint8_t)LP_STEP_SYNC_RANGE) {
            return (uint8_t)LITENPU_LIVENESS_FAMILY_SYNC;
        }
        return (uint8_t)LITENPU_LIVENESS_FAMILY_LAYOUT;
    }
    rc = lp_decode_step_op_record(loaded, step_index, &rec);
    if (rc != LITENPU_OK) {
        return (uint8_t)LITENPU_LIVENESS_FAMILY_UNKNOWN;
    }
    *op_type_out = rec.op_type;
    if (step->kind == (uint8_t)LP_STEP_COMPUTE_CPU &&
        rec.op_type == (uint8_t)LITENPU_OP_NOP) {
        return (uint8_t)LITENPU_LIVENESS_FAMILY_CPU_FALLBACK;
    }
    return lp_op_registry_liveness_family(rec.op_type);
}

/* Tensor Row Layout Validation ----------------------------------------------------------------- */

typedef struct {
    bool     row_padded;
    bool     tail_padded;
    bool     requires_canonicalize;
    uint64_t row_bytes;
    uint64_t row_stride;
} lv_row_layout_t;

static int lv_validate_row_layout(
    const lp_tensor_desc_t *td,
    const lp_memory_span_t *sp,
    const litenpu_v6_io_record_t *rec,
    lv_row_layout_t        *out)
{
    lp_layout_row_geom_t geom;
    int                  rc;

    if (out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    litenpu_drv_memzero(out, sizeof(*out));
    if (sp == NULL || rec == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    rc = lp_layout_row_geom_from_desc(td, (uint64_t)sp->byte_len,
                                      (uint64_t)rec->byte_size, &geom);
    if (rc != LITENPU_OK) {
        return rc;
    }
    out->row_bytes = geom.row_bytes;
    out->row_stride = geom.row_stride;
    out->row_padded = (geom.row_padded != 0);
    out->tail_padded = (geom.tail_padded != 0);
    out->requires_canonicalize = (geom.requires_canonicalize != 0);
    return LITENPU_OK;
}

/* Alias / Overlap Check Across IO Records ------------------------------------------------------ */

static bool lv_lookup_other_span(
    const lp_loaded_package_t *loaded,
    const litenpu_v6_io_record_t *rec,
    bool other_is_output,
    uint16_t *slot_out,
    uint64_t *start_out,
    uint64_t *end_out)
{
    lv_tensor_match_t m;
    int rc;
    uint64_t end;

    rc = lv_find_io_tensor(loaded, rec, other_is_output, &m);
    if (rc != LITENPU_OK || !m.found || m.ambiguous) {
        return false;
    }
    if (!lv_add_u64((uint64_t)m.span.byte_offset, (uint64_t)m.span.byte_len, &end)) {
        return false;
    }
    *slot_out = m.span.buffer_slot;
    *start_out = (uint64_t)m.span.byte_offset;
    *end_out = end;
    return true;
}

static void lv_check_io_alias_against_span(
    const litenpu_v6_io_record_t *other_rec,
    bool                          target_is_output,
    uint16_t                      target_slot,
    uint64_t                      target_start,
    uint64_t                      target_end,
    uint16_t                      oslot,
    uint64_t                      ostart,
    uint64_t                      oend,
    litenpu_liveness_result_t    *res)
{
    if (oslot != target_slot) {
        return;
    }
    if (!lv_interval_overlap(target_start, target_end, ostart, oend)) {
        return;
    }
    res->alias_overlap = true;
    res->alias_io_count = (uint16_t)(res->alias_io_count + 1u);
    res->alias_conflict_count += 1u;
    res->flags |= LITENPU_LIVENESS_FLAG_ALIAS_OVERLAP;
    if (res->plan_eligible) {
        bool exact = (ostart == target_start && oend == target_end);
        bool other_has_in = (other_rec->direction == (uint8_t)LITENPU_IO_DIR_INPUT ||
                             other_rec->direction == (uint8_t)LITENPU_IO_DIR_STATE_INOUT);
        bool other_has_out = (other_rec->direction == (uint8_t)LITENPU_IO_DIR_OUTPUT ||
                              other_rec->direction == (uint8_t)LITENPU_IO_DIR_STATE_INOUT);
        if (exact) {
            res->flags |= LITENPU_LIVENESS_FLAG_ALIAS_IDENTICAL;
            if ((target_is_output && other_has_out) ||
                (!target_is_output && other_has_in)) {
                lv_result_set_fail(res,
                    target_is_output ? LITENPU_LIVENESS_REASON_OUTPUT_OVERLAP_CONFLICT
                                     : LITENPU_LIVENESS_REASON_INPUT_OVERLAP_CONFLICT);
            } else {
                lv_result_set_fail(res, LITENPU_LIVENESS_REASON_IO_IN_OUT_ALIAS);
            }
        } else {
            lv_result_set_fail(res, LITENPU_LIVENESS_REASON_IO_PARTIAL_OVERLAP);
        }
    }
}

static void lv_check_io_aliases(
    const lp_loaded_package_t           *loaded,
    const litenpu_v6_constants_header_t *cmeta,
    uint32_t                             target_record,
    bool                                 target_is_output,
    uint16_t                             target_slot,
    uint64_t                             target_start,
    uint64_t                             target_end,
    litenpu_liveness_result_t           *res)
{
    uint32_t io_count;
    uint32_t i;
    int      rc;

    io_count = cmeta->io_records_size >> (uint32_t)LITENPU_LIVENESS_IO_RECORD_SHIFT;
    for (i = 0u; i < io_count; ++i) {
        litenpu_v6_io_record_t rec;

        if (i == target_record) {
            continue;
        }
        rc = litenpu_v6_read_io_record(loaded, cmeta, i, &rec);
        if (rc != LITENPU_OK) {
            continue;
        }
        if (rec.direction == (uint8_t)LITENPU_IO_DIR_STATE_INOUT) {
            uint16_t in_slot = 0u;
            uint64_t in_start = 0ULL;
            uint64_t in_end = 0ULL;
            uint16_t out_slot = 0u;
            uint64_t out_start = 0ULL;
            uint64_t out_end = 0ULL;
            bool     have_in;
            bool     have_out;

            have_in = lv_lookup_other_span(loaded, &rec, false,
                                           &in_slot, &in_start, &in_end);
            have_out = lv_lookup_other_span(loaded, &rec, true,
                                            &out_slot, &out_start, &out_end);
            if (have_in) {
                lv_check_io_alias_against_span(&rec, target_is_output,
                                               target_slot, target_start,
                                               target_end, in_slot, in_start,
                                               in_end, res);
            }
            if (have_out &&
                (!have_in || out_slot != in_slot ||
                 out_start != in_start || out_end != in_end)) {
                lv_check_io_alias_against_span(&rec, target_is_output,
                                               target_slot, target_start,
                                               target_end, out_slot, out_start,
                                               out_end, res);
            }
        } else {
            uint16_t oslot = 0u;
            uint64_t ostart = 0ULL;
            uint64_t oend = 0ULL;
            bool     other_is_output =
                (rec.direction == (uint8_t)LITENPU_IO_DIR_OUTPUT);
            if (!lv_lookup_other_span(loaded, &rec, other_is_output,
                                      &oslot, &ostart, &oend)) {
                continue;
            }
            lv_check_io_alias_against_span(&rec, target_is_output,
                                           target_slot, target_start,
                                           target_end, oslot, ostart,
                                           oend, res);
        }
    }
}

/* Access Interval Extraction & Validation ------------------------------------------------------ */

static int lv_access_interval(
    const lp_access_t *access,
    uint32_t           target_slot,
    uint64_t           target_buffer_size,
    uint64_t          *a0_out,
    uint64_t          *a1_out,
    bool              *is_target_slot)
{
    uint64_t a0;
    uint64_t a1;

    a0 = (uint64_t)access->byte_offset;
    if (!lv_add_u64(a0, (uint64_t)access->byte_len, &a1)) {
        return LITENPU_ERR_BAD_PLAN;
    }
    *is_target_slot = ((uint32_t)access->buffer_slot == target_slot);
    if (*is_target_slot && a1 > target_buffer_size) {
        return LITENPU_ERR_BAD_PLAN;
    }
    *a0_out = a0;
    *a1_out = a1;
    return LITENPU_OK;
}

/* Shared Per-Step Family Bookkeeping ----------------------------------------------------------- */

typedef struct {
    uint8_t first_family;
    uint8_t first_op_type;
    uint8_t last_family;
    uint8_t last_op_type;
    bool    first_seen;
    bool    last_seen;
    bool    first_supported;
    bool    last_supported;
} lv_family_acc_t;

static void lv_family_acc_clear(lv_family_acc_t *fa)
{
    litenpu_drv_memzero(fa, sizeof(*fa));
    fa->first_family = (uint8_t)LITENPU_LIVENESS_FAMILY_NONE;
    fa->last_family  = (uint8_t)LITENPU_LIVENESS_FAMILY_NONE;
    fa->first_supported = true;
    fa->last_supported = true;
}

static void lv_family_acc_note(
    lv_family_acc_t           *fa,
    const lp_loaded_package_t *loaded,
    uint32_t                   step_index,
    const lp_step_t           *step,
    bool                       is_first,
    bool                       is_last)
{
    uint8_t op_type = (uint8_t)LITENPU_OP_NOP;
    uint8_t family;

    if (!is_first && !is_last) {
        return;
    }
    family = lv_step_family(loaded, step_index, step, &op_type);
    if (is_first && !fa->first_seen) {
        fa->first_seen = true;
        fa->first_family = family;
        fa->first_op_type = op_type;
        fa->first_supported = lv_family_supported(family);
    }
    if (is_last) {
        fa->last_seen = true;
        fa->last_family = family;
        fa->last_op_type = op_type;
        fa->last_supported = lv_family_supported(family);
    }
}

/* Input Liveness Analysis ---------------------------------------------------------------------- */

static void lv_analyze_input(
    const lp_loaded_package_t *loaded,
    uint64_t                   buffer_size,
    uint32_t                   target_slot,
    uint64_t                   span_start,
    uint64_t                   span_end,
    uint64_t                   logical_start,
    uint64_t                   logical_end,
    lv_row_layout_t           *layout,
    litenpu_liveness_result_t *res)
{
    lv_set_t        written;
    lv_family_acc_t fam;
    uint32_t        step_index;
    bool            has_initial_read = false;
    bool            has_writes = false;
    bool            has_padded_access = false;
    uint32_t        initial_last_read_step = (uint32_t)LITENPU_LIVENESS_NO_STEP;
    int             rc;
    int             plan_reason = (int)LITENPU_LIVENESS_REASON_OK;

    lv_set_clear(&written);
    lv_family_acc_clear(&fam);

    for (step_index = 0u; step_index < loaded->step_count; ++step_index) {
        lp_step_t        step;
        lv_access_iter_t it;
        lp_access_t      access;
        bool             step_read = false;
        bool             step_write = false;
        bool             step_initial_read = false;
        int              got;

        rc = lp_load_read_step(loaded, step_index, &step);
        if (rc != LITENPU_OK) {
            plan_reason = (int)LITENPU_LIVENESS_REASON_IO_RECORD_READ_FAILED;
            break;
        }

        /* Pass 1: reads consume the current value and observe prior writes. */
        rc = lv_access_iter_init(loaded, &step, &it);
        if (rc != LITENPU_OK) {
            plan_reason = (int)LITENPU_LIVENESS_REASON_ACCESS_BOUNDS;
            break;
        }
        while ((got = lv_access_iter_next(loaded, &it, &access)) > 0) {
            uint64_t a0, a1, c0, c1;
            bool     is_target_slot;
            bool     is_read;

            if (access.mode > (uint8_t)LP_ACCESS_RW) {
                plan_reason = (int)LITENPU_LIVENESS_REASON_ACCESS_MODE;
                break;
            }
            is_read = (access.mode == (uint8_t)LP_ACCESS_READ ||
                       access.mode == (uint8_t)LP_ACCESS_RW);
            rc = lv_access_interval(&access, target_slot, buffer_size,
                                    &a0, &a1, &is_target_slot);
            if (rc != LITENPU_OK) {
                plan_reason = (int)LITENPU_LIVENESS_REASON_ACCESS_BOUNDS;
                break;
            }
            if (!is_target_slot) {
                continue;
            }
            if (lv_interval_overlap(a0, a1, span_start, span_end) &&
                (a0 < logical_start || a1 > logical_end)) {
                has_padded_access = true;
            }
            if (!is_read) {
                continue;
            }
            if (lv_clip_u64(a0, a1, logical_start, logical_end, &c0, &c1)) {
                step_read = true;
                if (res->first_read_step == (uint32_t)LITENPU_LIVENESS_NO_STEP) {
                    res->first_read_step = step_index;
                }
                res->last_read_step = step_index;
                if (!lv_set_contains(&written, c0, c1)) {
                    has_initial_read = true;
                    step_initial_read = true;
                    initial_last_read_step = step_index;
                    res->input_initial_read = true;
                    res->flags |= LITENPU_LIVENESS_FLAG_INPUT_READ;
                }
            }
        }
        if (got < 0 && plan_reason == (int)LITENPU_LIVENESS_REASON_OK) {
            plan_reason = (int)LITENPU_LIVENESS_REASON_ACCESS_BOUNDS;
        }
        if (plan_reason != (int)LITENPU_LIVENESS_REASON_OK) {
            break;
        }
        if (step_read) {
            res->reader_steps += 1u;
            res->overlap_read_steps += 1u;
            res->flags |= LITENPU_LIVENESS_FLAG_HAS_READS;
            if (res->first_access_step == (uint32_t)LITENPU_LIVENESS_NO_STEP) {
                res->first_access_step = step_index;
            }
            res->last_access_step = step_index;
        }

        /* Pass 2: writes update the overwritten (reused) byte set. */
        rc = lv_access_iter_init(loaded, &step, &it);
        if (rc != LITENPU_OK) {
            plan_reason = (int)LITENPU_LIVENESS_REASON_ACCESS_BOUNDS;
            break;
        }
        while ((got = lv_access_iter_next(loaded, &it, &access)) > 0) {
            uint64_t a0, a1, c0, c1;
            bool     is_target_slot;
            bool     is_write = (access.mode == (uint8_t)LP_ACCESS_WRITE ||
                                 access.mode == (uint8_t)LP_ACCESS_RW);
            rc = lv_access_interval(&access, target_slot, buffer_size,
                                    &a0, &a1, &is_target_slot);
            if (rc != LITENPU_OK) {
                plan_reason = (int)LITENPU_LIVENESS_REASON_ACCESS_BOUNDS;
                break;
            }
            if (!is_target_slot) {
                continue;
            }
            if (lv_interval_overlap(a0, a1, span_start, span_end) &&
                (a0 < logical_start || a1 > logical_end)) {
                has_padded_access = true;
            }
            if (!is_write) {
                continue;
            }
            if (lv_clip_u64(a0, a1, logical_start, logical_end, &c0, &c1)) {
                step_write = true;
                has_writes = true;
                if (res->first_write_step == (uint32_t)LITENPU_LIVENESS_NO_STEP) {
                    res->first_write_step = step_index;
                }
                res->last_write_step = step_index;
                if (!lv_set_add(&written, c0, c1)) {
                    plan_reason = (int)LITENPU_LIVENESS_REASON_COMPLEX_LIVENESS;
                    break;
                }
            }
        }
        if (got < 0 && plan_reason == (int)LITENPU_LIVENESS_REASON_OK) {
            plan_reason = (int)LITENPU_LIVENESS_REASON_ACCESS_BOUNDS;
        }
        if (plan_reason != (int)LITENPU_LIVENESS_REASON_OK) {
            break;
        }
        if (step_write) {
            res->writer_steps += 1u;
            res->overlap_write_steps += 1u;
            res->flags |= LITENPU_LIVENESS_FLAG_HAS_WRITES;
            if (res->first_access_step == (uint32_t)LITENPU_LIVENESS_NO_STEP) {
                res->first_access_step = step_index;
            }
            res->last_access_step = step_index;
        }
        lv_family_acc_note(&fam, loaded, step_index, &step,
                           step_read || step_write, step_initial_read);
    }

    res->first_op_family = fam.first_family;
    res->last_op_family = fam.last_family;
    res->first_op_type = fam.first_op_type;
    res->last_op_type = fam.last_op_type;
    res->first_op_supported = fam.first_supported;
    res->last_op_supported = fam.last_supported;

    if (plan_reason != (int)LITENPU_LIVENESS_REASON_OK) {
        lv_result_set_fail(res, (litenpu_liveness_reason_t)plan_reason);
        return;
    }
    if (res->alias_conflict_count > 0u) {
        /* Reason already set by lv_check_io_aliases. */
        return;
    }
    if (fam.first_seen && !fam.first_supported) {
        lv_result_set_fail(res, LITENPU_LIVENESS_REASON_FIRST_OP_UNSUPPORTED);
        return;
    }
    if (fam.last_seen && !fam.last_supported) {
        lv_result_set_fail(res, LITENPU_LIVENESS_REASON_LAST_OP_UNSUPPORTED);
        return;
    }
    if (has_writes &&
        (!has_initial_read || initial_last_read_step < res->first_write_step)) {
        res->arena_reuse_disjoint = true;
        res->flags |= LITENPU_LIVENESS_FLAG_ARENA_REUSE_DISJOINT;
    } else if (has_writes && has_initial_read &&
               res->first_write_step <= initial_last_read_step) {
        res->flags |= LITENPU_LIVENESS_FLAG_WRITE_BEFORE_READ;
    }
    if (!has_initial_read) {
        res->flags |= LITENPU_LIVENESS_FLAG_INPUT_NEVER_READ;
    }
    if (has_padded_access || layout->requires_canonicalize) {
        res->flags |= LITENPU_LIVENESS_FLAG_RUNTIME_CANONICALIZE;
        if (layout->row_padded) {
            res->flags |= LITENPU_LIVENESS_FLAG_PADDED_ROW_LAYOUT;
        }
    }
    res->plan_eligible = true;
    res->flags |= LITENPU_LIVENESS_FLAG_PLAN_ELIGIBLE;
    if (layout->requires_canonicalize || has_padded_access) {
        lv_result_set_reason(res, LITENPU_LIVENESS_REASON_OK_PADDED_CANONICALIZED);
    } else {
        lv_result_set_reason(res, LITENPU_LIVENESS_REASON_OK);
    }
}

/* Output Liveness Analysis --------------------------------------------------------------------- */

static void lv_analyze_output(
    const lp_loaded_package_t *loaded,
    uint64_t                   buffer_size,
    uint32_t                   target_slot,
    uint64_t                   span_start,
    uint64_t                   span_end,
    uint64_t                   logical_start,
    uint64_t                   logical_end,
    lv_row_layout_t           *layout,
    litenpu_liveness_result_t *res)
{
    lv_set_t        target_set;
    lv_set_t        defined_set;
    lv_family_acc_t fam;
    uint32_t        step_index;
    bool            has_padded_access = false;
    bool            read_before_write = false;
    bool            any_foreign_write = false;
    uint32_t        target_writer_steps = 0u;
    uint32_t        foreign_writer_steps = 0u;
    int             rc;
    int             plan_reason = (int)LITENPU_LIVENESS_REASON_OK;

    lv_set_clear(&target_set);
    lv_set_clear(&defined_set);
    lv_family_acc_clear(&fam);

    for (step_index = 0u; step_index < loaded->step_count; ++step_index) {
        lp_step_t        step;
        lv_access_iter_t it;
        lp_access_t      access;
        bool             step_read = false;
        bool             step_write = false;
        bool             step_target_write = false;
        int              got;

        rc = lp_load_read_step(loaded, step_index, &step);
        if (rc != LITENPU_OK) {
            plan_reason = (int)LITENPU_LIVENESS_REASON_IO_RECORD_READ_FAILED;
            break;
        }

        /* Pass 1: reads must observe a defined value (no read-before-write). */
        rc = lv_access_iter_init(loaded, &step, &it);
        if (rc != LITENPU_OK) {
            plan_reason = (int)LITENPU_LIVENESS_REASON_ACCESS_BOUNDS;
            break;
        }
        while ((got = lv_access_iter_next(loaded, &it, &access)) > 0) {
            uint64_t a0, a1, c0, c1;
            bool     is_target_slot;
            bool     is_read;

            if (access.mode > (uint8_t)LP_ACCESS_RW) {
                plan_reason = (int)LITENPU_LIVENESS_REASON_ACCESS_MODE;
                break;
            }
            is_read = (access.mode == (uint8_t)LP_ACCESS_READ ||
                       access.mode == (uint8_t)LP_ACCESS_RW);
            rc = lv_access_interval(&access, target_slot, buffer_size,
                                    &a0, &a1, &is_target_slot);
            if (rc != LITENPU_OK) {
                plan_reason = (int)LITENPU_LIVENESS_REASON_ACCESS_BOUNDS;
                break;
            }
            if (!is_target_slot) {
                continue;
            }
            if (lv_interval_overlap(a0, a1, span_start, span_end) &&
                (a0 < logical_start || a1 > logical_end)) {
                has_padded_access = true;
            }
            if (!is_read) {
                continue;
            }
            if (lv_clip_u64(a0, a1, logical_start, logical_end, &c0, &c1)) {
                step_read = true;
                if (res->first_read_step == (uint32_t)LITENPU_LIVENESS_NO_STEP) {
                    res->first_read_step = step_index;
                }
                res->last_read_step = step_index;
                if (!lv_set_contains(&defined_set, c0, c1)) {
                    read_before_write = true;
                }
            }
        }
        if (got < 0 && plan_reason == (int)LITENPU_LIVENESS_REASON_OK) {
            plan_reason = (int)LITENPU_LIVENESS_REASON_ACCESS_BOUNDS;
        }
        if (plan_reason != (int)LITENPU_LIVENESS_REASON_OK) {
            break;
        }
        if (step_read) {
            res->reader_steps += 1u;
            res->overlap_read_steps += 1u;
            res->flags |= LITENPU_LIVENESS_FLAG_HAS_READS;
            if (res->first_access_step == (uint32_t)LITENPU_LIVENESS_NO_STEP) {
                res->first_access_step = step_index;
            }
            res->last_access_step = step_index;
        }

        /* Pass 2: writes update final target-defined/foreign-overwrite sets. */
        rc = lv_access_iter_init(loaded, &step, &it);
        if (rc != LITENPU_OK) {
            plan_reason = (int)LITENPU_LIVENESS_REASON_ACCESS_BOUNDS;
            break;
        }
        while ((got = lv_access_iter_next(loaded, &it, &access)) > 0) {
            uint64_t a0, a1, c0, c1;
            bool     is_target_slot;
            bool     is_write = (access.mode == (uint8_t)LP_ACCESS_WRITE ||
                                 access.mode == (uint8_t)LP_ACCESS_RW);
            rc = lv_access_interval(&access, target_slot, buffer_size,
                                    &a0, &a1, &is_target_slot);
            if (rc != LITENPU_OK) {
                plan_reason = (int)LITENPU_LIVENESS_REASON_ACCESS_BOUNDS;
                break;
            }
            if (!is_target_slot) {
                continue;
            }
            if (lv_interval_overlap(a0, a1, span_start, span_end) &&
                (a0 < logical_start || a1 > logical_end)) {
                has_padded_access = true;
            }
            if (!is_write) {
                continue;
            }
            if (!lv_clip_u64(a0, a1, logical_start, logical_end, &c0, &c1)) {
                continue;
            }
            step_write = true;
            if (res->first_write_step == (uint32_t)LITENPU_LIVENESS_NO_STEP) {
                res->first_write_step = step_index;
            }
            res->last_write_step = step_index;
            if (!lv_set_add(&defined_set, c0, c1)) {
                plan_reason = (int)LITENPU_LIVENESS_REASON_COMPLEX_LIVENESS;
                break;
            }
            if (a0 == span_start && a1 == span_end) {
                step_target_write = true;
                if (!lv_set_add(&target_set, c0, c1)) {
                    plan_reason = (int)LITENPU_LIVENESS_REASON_COMPLEX_LIVENESS;
                    break;
                }
                res->producer_step = step_index;
            } else {
                any_foreign_write = true;
                if (!lv_set_subtract(&target_set, c0, c1)) {
                    plan_reason = (int)LITENPU_LIVENESS_REASON_COMPLEX_LIVENESS;
                    break;
                }
            }
        }
        if (got < 0 && plan_reason == (int)LITENPU_LIVENESS_REASON_OK) {
            plan_reason = (int)LITENPU_LIVENESS_REASON_ACCESS_BOUNDS;
        }
        if (plan_reason != (int)LITENPU_LIVENESS_REASON_OK) {
            break;
        }
        if (step_write) {
            res->writer_steps += 1u;
            res->overlap_write_steps += 1u;
            res->flags |= LITENPU_LIVENESS_FLAG_HAS_WRITES;
            if (res->first_access_step == (uint32_t)LITENPU_LIVENESS_NO_STEP) {
                res->first_access_step = step_index;
            }
            res->last_access_step = step_index;
            if (step_target_write) {
                target_writer_steps += 1u;
                res->target_writer_steps += 1u;
            } else {
                foreign_writer_steps += 1u;
                res->foreign_writer_steps += 1u;
            }
        }
        lv_family_acc_note(&fam, loaded, step_index, &step,
                           step_read || step_write,
                           step_target_write);
    }

    res->first_op_family = fam.first_family;
    res->last_op_family = fam.last_family;
    res->first_op_type = fam.first_op_type;
    res->last_op_type = fam.last_op_type;
    res->first_op_supported = fam.first_supported;
    res->last_op_supported = fam.last_supported;

    if (plan_reason != (int)LITENPU_LIVENESS_REASON_OK) {
        lv_result_set_fail(res, (litenpu_liveness_reason_t)plan_reason);
        return;
    }
    if (res->alias_conflict_count > 0u) {
        /* Reason already set by lv_check_io_aliases. */
        return;
    }
    if (!lv_set_contains(&target_set, logical_start, logical_end)) {
        if (target_writer_steps == 0u) {
            lv_result_set_fail(res, LITENPU_LIVENESS_REASON_OUTPUT_NEVER_WRITTEN);
        } else if (foreign_writer_steps > 0u && any_foreign_write) {
            lv_result_set_fail(res, LITENPU_LIVENESS_REASON_OUTPUT_FOREIGN_WRITE);
        } else {
            lv_result_set_fail(res, LITENPU_LIVENESS_REASON_OUTPUT_PARTIAL_WRITE);
        }
        return;
    }
    if (read_before_write) {
        lv_result_set_fail(res, LITENPU_LIVENESS_REASON_OUTPUT_READ_BEFORE_WRITE);
        return;
    }
    if (!fam.last_seen || !fam.last_supported) {
        lv_result_set_fail(res, LITENPU_LIVENESS_REASON_LAST_OP_UNSUPPORTED);
        return;
    }
    if (fam.first_seen && !fam.first_supported) {
        lv_result_set_fail(res, LITENPU_LIVENESS_REASON_FIRST_OP_UNSUPPORTED);
        return;
    }
    res->output_fully_defined = true;
    res->flags |= LITENPU_LIVENESS_FLAG_OUTPUT_DEFINED;
    if (any_foreign_write || foreign_writer_steps > 0u) {
        res->arena_reuse_disjoint = true;
        res->flags |= LITENPU_LIVENESS_FLAG_ARENA_REUSE_DISJOINT;
    }
    if (has_padded_access || layout->requires_canonicalize) {
        res->flags |= LITENPU_LIVENESS_FLAG_RUNTIME_CANONICALIZE;
        if (layout->row_padded) {
            res->flags |= LITENPU_LIVENESS_FLAG_PADDED_ROW_LAYOUT;
        }
    }
    res->plan_eligible = true;
    res->flags |= LITENPU_LIVENESS_FLAG_PLAN_ELIGIBLE;
    if (layout->requires_canonicalize || has_padded_access) {
        lv_result_set_reason(res, LITENPU_LIVENESS_REASON_OK_PADDED_CANONICALIZED);
    } else {
        lv_result_set_reason(res, LITENPU_LIVENESS_REASON_OK);
    }
}

/* View Constraint Evaluation ------------------------------------------------------------------- */

static bool lv_evaluate_view(
    const litenpu_liveness_view_req_t *req,
    const litenpu_liveness_result_t   *plan_res,
    litenpu_liveness_reason_t         *reason_out)
{
    const litenpu_session_view_info_t *vi;
    uint64_t                           align;
    uint64_t                           mask;
    bool                               requires_canonicalize;

    if (req == NULL) {
        return true;
    }
    if (!req->has_view_info) {
        *reason_out = LITENPU_LIVENESS_REASON_VIEW_MISSING;
        return false;
    }
    vi = &req->view_info;
    if ((uint64_t)vi->model_byte_size != plan_res->logical_bytes) {
        *reason_out = LITENPU_LIVENESS_REASON_VIEW_BYTE_SIZE;
        return false;
    }
    if (!vi->dtype_matches_info) {
        if (vi->fp32_boundary_quant) {
            *reason_out = LITENPU_LIVENESS_REASON_VIEW_NEEDS_QUANT;
            return false;
        }
        *reason_out = LITENPU_LIVENESS_REASON_VIEW_DTYPE_MISMATCH;
        return false;
    }
    if (vi->packed4) {
        *reason_out = LITENPU_LIVENESS_REASON_VIEW_PACKED4_UNSUPPORTED;
        return false;
    }
    if (vi->needs_quant) {
        *reason_out = LITENPU_LIVENESS_REASON_VIEW_NEEDS_QUANT;
        return false;
    }
    if (vi->layout_xform != (uint8_t)LV_XFORM_NONE) {
        *reason_out = LITENPU_LIVENESS_REASON_VIEW_LAYOUT_XFORM;
        return false;
    }
    if ((plan_res->flags & LITENPU_LIVENESS_FLAG_STATE_INOUT) != 0u &&
        (vi->info_layout != (uint8_t)LITENPU_IO_LAYOUT_RAW ||
         vi->view_layout != (uint8_t)LITENPU_IO_LAYOUT_RAW)) {
        *reason_out = LITENPU_LIVENESS_REASON_STATE_NON_RAW;
        return false;
    }
    if (!vi->is_contiguous) {
        *reason_out = LITENPU_LIVENESS_REASON_VIEW_NOT_CONTIGUOUS;
        return false;
    }
    if ((plan_res->flags & LITENPU_LIVENESS_FLAG_PREPACK_REQUIRED) != 0u) {
        *reason_out = LITENPU_LIVENESS_REASON_VIEW_PREPACK_REQUIRES_STAGING;
        return false;
    }
    align = (req->required_align_bytes != 0u)
        ? (uint64_t)req->required_align_bytes
        : (uint64_t)LITENPU_ALIGN_BYTES;
    if (!lv_align_mask_valid(align)) {
        *reason_out = LITENPU_LIVENESS_REASON_VIEW_UNSUPPORTED;
        return false;
    }
    mask = LV_ALIGN_MASK(align);
    if (req->require_ext_phys) {
        if (!vi->phys_addr_valid) {
            *reason_out = LITENPU_LIVENESS_REASON_VIEW_PHYS_ADDR_MISSING;
            return false;
        }
        if ((vi->phys_addr & mask) != 0ULL) {
            *reason_out = LITENPU_LIVENESS_REASON_VIEW_ALIGNMENT;
            return false;
        }
    }
    if (vi->has_bo && (vi->bo_offset & mask) != 0ULL) {
        *reason_out = LITENPU_LIVENESS_REASON_VIEW_ALIGNMENT;
        return false;
    }
    if (req->require_ext_phys &&
        (plan_res->direction == (uint8_t)LITENPU_IO_DIR_OUTPUT ||
         plan_res->evaluated_role == (uint8_t)LITENPU_LIVENESS_ROLE_OUTPUT) &&
        ((plan_res->logical_bytes & mask) != 0ULL)) {
        *reason_out = LITENPU_LIVENESS_REASON_VIEW_SIZE_ALIGNMENT;
        return false;
    }
    requires_canonicalize =
        ((plan_res->flags & LITENPU_LIVENESS_FLAG_RUNTIME_CANONICALIZE) != 0u);
    if (requires_canonicalize && !req->allow_padded_canonicalize) {
        *reason_out = LITENPU_LIVENESS_REASON_VIEW_PADDED_REQUIRES_CANONICALIZE;
        return false;
    }
    *reason_out = LITENPU_LIVENESS_REASON_OK;
    return true;
}

/* Role Resolution & `STATE_INOUT` v0 Static Plan Validation Helpers ---------------------------- */

static bool lv_resolve_role(
    uint8_t                    direction,
    litenpu_liveness_role_t    requested_role,
    bool                      *is_output_out,
    litenpu_liveness_role_t   *resolved_role_out,
    litenpu_liveness_reason_t *fail_reason_out)
{
    if ((uint32_t)requested_role > (uint32_t)LITENPU_LIVENESS_ROLE_OUTPUT) {
        *fail_reason_out = LITENPU_LIVENESS_REASON_INVALID_ARG;
        return false;
    }
    if (direction == (uint8_t)LITENPU_IO_DIR_INPUT) {
        if (requested_role == LITENPU_LIVENESS_ROLE_OUTPUT) {
            *fail_reason_out = LITENPU_LIVENESS_REASON_ROLE_MISMATCH;
            return false;
        }
        *is_output_out = false;
        *resolved_role_out = LITENPU_LIVENESS_ROLE_INPUT;
        return true;
    }
    if (direction == (uint8_t)LITENPU_IO_DIR_OUTPUT) {
        if (requested_role == LITENPU_LIVENESS_ROLE_INPUT) {
            *fail_reason_out = LITENPU_LIVENESS_REASON_ROLE_MISMATCH;
            return false;
        }
        *is_output_out = true;
        *resolved_role_out = LITENPU_LIVENESS_ROLE_OUTPUT;
        return true;
    }
    if (direction == (uint8_t)LITENPU_IO_DIR_STATE_INOUT) {
        if (requested_role == LITENPU_LIVENESS_ROLE_AUTO) {
            *fail_reason_out = LITENPU_LIVENESS_REASON_STATE_ROLE_REQUIRED;
            return false;
        }
        *is_output_out = (requested_role == LITENPU_LIVENESS_ROLE_OUTPUT);
        *resolved_role_out = requested_role;
        return true;
    }
    *fail_reason_out = LITENPU_LIVENESS_REASON_IO_RECORD_READ_FAILED;
    return false;
}

static bool lv_count_state_inout_records(
    const lp_loaded_package_t           *loaded,
    const litenpu_v6_constants_header_t *cmeta,
    uint32_t                            *state_count_out)
{
    uint32_t io_count;
    uint32_t i;
    uint32_t count = 0u;

    io_count = cmeta->io_records_size >> (uint32_t)LITENPU_LIVENESS_IO_RECORD_SHIFT;
    for (i = 0u; i < io_count; ++i) {
        litenpu_v6_io_record_t r;
        if (litenpu_v6_read_io_record(loaded, cmeta, i, &r) != LITENPU_OK) {
            return false;
        }
        if (r.direction == (uint8_t)LITENPU_IO_DIR_STATE_INOUT) {
            count += 1u;
        }
    }
    *state_count_out = count;
    return true;
}

static bool lv_validate_state_plan_steps(
    const lp_loaded_package_t *loaded,
    litenpu_liveness_reason_t *fail_reason_out)
{
    uint32_t step_index;
    uint32_t hw_layers = 0u;
    uint32_t segments = 0u;
    uint64_t cur_end = 0ULL;

    for (step_index = 0u; step_index < loaded->step_count; ++step_index) {
        lp_step_t      step;
        lp_op_record_t oprec;
        uint8_t        fam;
        uint8_t        op_tmp = (uint8_t)LITENPU_OP_NOP;
        uint64_t       seg_end;
        int            rc;

        rc = lp_load_read_step(loaded, step_index, &step);
        if (rc != LITENPU_OK) {
            *fail_reason_out = LITENPU_LIVENESS_REASON_IO_RECORD_READ_FAILED;
            return false;
        }
        if (step.kind == (uint8_t)LP_STEP_COMPUTE_CPU) {
            *fail_reason_out = LITENPU_LIVENESS_REASON_STATE_CPU_FALLBACK;
            return false;
        }
        if (step.kind == (uint8_t)LP_STEP_QUANTIZE ||
            step.kind == (uint8_t)LP_STEP_DEQUANTIZE) {
            *fail_reason_out = LITENPU_LIVENESS_REASON_STATE_QUANT_STEP;
            return false;
        }
        if (step.kind == (uint8_t)LP_STEP_COPY_STRIDED ||
            step.kind == (uint8_t)LP_STEP_PAD_TAIL ||
            step.kind == (uint8_t)LP_STEP_TRANSPOSE ||
            step.kind == (uint8_t)LP_STEP_COMPACT_ROWS ||
            step.kind == (uint8_t)LP_STEP_SYNC_RANGE) {
            *fail_reason_out = LITENPU_LIVENESS_REASON_STATE_LAYOUT_STEP;
            return false;
        }
        if (step.kind != (uint8_t)LP_STEP_COMPUTE_HW) {
            *fail_reason_out = LITENPU_LIVENESS_REASON_STEP_KIND;
            return false;
        }
        if (step.engine_id == (uint8_t)LP_ENGINE_CPU) {
            *fail_reason_out = LITENPU_LIVENESS_REASON_STATE_CPU_FALLBACK;
            return false;
        }
        if (step.engine_id == (uint8_t)LP_ENGINE_SYNC) {
            *fail_reason_out = LITENPU_LIVENESS_REASON_STATE_LAYOUT_STEP;
            return false;
        }
        if (step.engine_id > (uint8_t)LP_ENGINE_SYNC) {
            *fail_reason_out = LITENPU_LIVENESS_REASON_STEP_ENGINE;
            return false;
        }
        rc = lp_decode_step_op_record(loaded, step_index, &oprec);
        if (rc != LITENPU_OK) {
            *fail_reason_out = LITENPU_LIVENESS_REASON_OP_FAMILY_UNSUPPORTED;
            return false;
        }
        if ((oprec.layer_flags & (uint16_t)LP_LAYER_FLAG_IM2COL_NEEDED) != 0u) {
            *fail_reason_out = LITENPU_LIVENESS_REASON_STATE_LAYOUT_STEP;
            return false;
        }
        fam = lv_step_family(loaded, step_index, &step, &op_tmp);
        if (fam == (uint8_t)LITENPU_LIVENESS_FAMILY_CPU_FALLBACK) {
            *fail_reason_out = LITENPU_LIVENESS_REASON_STATE_CPU_FALLBACK;
            return false;
        }
        if (fam == (uint8_t)LITENPU_LIVENESS_FAMILY_LAYOUT ||
            fam == (uint8_t)LITENPU_LIVENESS_FAMILY_SYNC) {
            *fail_reason_out = LITENPU_LIVENESS_REASON_STATE_LAYOUT_STEP;
            return false;
        }
        if (!lv_family_supported(fam)) {
            *fail_reason_out = LITENPU_LIVENESS_REASON_OP_FAMILY_UNSUPPORTED;
            return false;
        }
        if (!lv_add_u64((uint64_t)step.template_offset,
                        (uint64_t)step.template_size, &seg_end)) {
            *fail_reason_out = LITENPU_LIVENESS_REASON_ACCESS_BOUNDS;
            return false;
        }
        if (hw_layers == 0u) {
            segments = 1u;
            cur_end = seg_end;
        } else if ((uint64_t)step.template_offset != cur_end) {
            segments += 1u;
            cur_end = seg_end;
        } else {
            cur_end = seg_end;
        }
        hw_layers += 1u;
    }
    if (hw_layers == 0u || segments != 1u) {
        *fail_reason_out = LITENPU_LIVENESS_REASON_STATE_LAYOUT_STEP;
        return false;
    }
    return true;
}

static bool lv_state_desc_contiguous(
    const lp_tensor_desc_t       *td,
    const lp_memory_span_t       *sp,
    const litenpu_v6_io_record_t *rec,
    const lv_row_layout_t        *layout)
{
    if (td->layout_kind != (uint8_t)LP_LAYOUT_RAW) {
        return false;
    }
    if (layout->row_padded || layout->tail_padded ||
        layout->requires_canonicalize) {
        return false;
    }
    if (sp->byte_len != rec->byte_size) {
        return false;
    }
    if (td->ndim >= 1u && td->dims[0] > 0u &&
        td->valid_m > 0u && td->valid_m < td->dims[0]) {
        return false;
    }
    if (td->ndim >= 2u && td->dims[1] > 0u &&
        td->valid_n > 0u && td->valid_n < td->dims[1]) {
        return false;
    }
    if (td->ndim >= 2u && td->byte_strides[0] != 0u &&
        layout->row_bytes > 0ULL &&
        (uint64_t)td->byte_strides[0] != layout->row_bytes) {
        return false;
    }
    if (td->ndim >= 2u && td->elem_strides[1] != 0u &&
        td->elem_strides[1] != 1u) {
        return false;
    }
    if (td->ndim >= 2u && td->elem_strides[0] != 0u &&
        td->dims[1] > 0u && td->elem_strides[0] != td->dims[1]) {
        return false;
    }
    return true;
}

static bool lv_validate_state_peer_tensor(
    const lp_loaded_package_t    *loaded,
    const litenpu_v6_io_record_t *rec,
    bool                          is_output,
    const lv_tensor_match_t      *primary,
    litenpu_liveness_reason_t    *fail_reason_out)
{
    lv_tensor_match_t peer;
    lp_buffer_slot_t  peer_buf;
    uint16_t          peer_slot;
    uint8_t           peer_owner;
    uint64_t          peer_end;
    uint32_t          d;
    int               rc;

    peer_slot  = is_output ? (uint16_t)LV_SLOT_INPUT : (uint16_t)LV_SLOT_OUTPUT;
    peer_owner = is_output ? (uint8_t)LP_BUF_OWNER_INPUT : (uint8_t)LP_BUF_OWNER_OUTPUT;

    rc = lv_find_io_tensor(loaded, rec, !is_output, &peer);
    if (rc != LITENPU_OK) {
        *fail_reason_out = LITENPU_LIVENESS_REASON_IO_RECORD_READ_FAILED;
        return false;
    }
    if (!peer.found || peer.ambiguous || peer.td.span_count != 1u) {
        *fail_reason_out = LITENPU_LIVENESS_REASON_STATE_PAIR_MISMATCH;
        return false;
    }
    if ((uint32_t)peer.span.buffer_slot >= loaded->buffer_count ||
        peer.span.buffer_slot != peer_slot) {
        *fail_reason_out = LITENPU_LIVENESS_REASON_STATE_PAIR_MISMATCH;
        return false;
    }
    rc = lp_load_read_buffer(loaded, (uint32_t)peer.span.buffer_slot, &peer_buf);
    if (rc != LITENPU_OK || peer_buf.owner_class != peer_owner) {
        *fail_reason_out = LITENPU_LIVENESS_REASON_STATE_PAIR_MISMATCH;
        return false;
    }
    if (!lv_add_u64((uint64_t)peer.span.byte_offset, (uint64_t)peer.span.byte_len,
                    &peer_end) ||
        peer_end > (uint64_t)peer_buf.size) {
        *fail_reason_out = LITENPU_LIVENESS_REASON_SPAN_BOUNDS;
        return false;
    }
    if (peer.td.dtype != primary->td.dtype ||
        peer.td.layout_kind != (uint8_t)LP_LAYOUT_RAW ||
        peer.td.ndim != primary->td.ndim ||
        peer.td.valid_m != primary->td.valid_m ||
        peer.td.valid_n != primary->td.valid_n ||
        peer.td.row_stride_bytes != primary->td.row_stride_bytes ||
        peer.span.byte_offset != primary->span.byte_offset ||
        peer.span.byte_len != primary->span.byte_len) {
        *fail_reason_out = LITENPU_LIVENESS_REASON_STATE_PAIR_MISMATCH;
        return false;
    }
    for (d = 0u; d < (uint32_t)primary->td.ndim && d < (uint32_t)LP_MAX_DIMS; ++d) {
        if (peer.td.dims[d] != primary->td.dims[d] ||
            peer.td.byte_strides[d] != primary->td.byte_strides[d] ||
            peer.td.elem_strides[d] != primary->td.elem_strides[d]) {
            *fail_reason_out = LITENPU_LIVENESS_REASON_STATE_PAIR_MISMATCH;
            return false;
        }
    }
    return true;
}

/* Per-Record Plan Analysis --------------------------------------------------------------------- */

static int lv_eval_record_plan(
    const lp_loaded_package_t           *loaded,
    const litenpu_v6_constants_header_t *cmeta,
    uint32_t                             record_index,
    uint32_t                             input_index,
    uint32_t                             output_index,
    const litenpu_v6_io_record_t        *rec,
    litenpu_liveness_role_t              role,
    litenpu_liveness_result_t           *res)
{
    bool                      is_output = false;
    bool                      is_state_inout;
    litenpu_liveness_role_t   resolved_role = LITENPU_LIVENESS_ROLE_AUTO;
    litenpu_liveness_reason_t fail_reason = LITENPU_LIVENESS_REASON_OK;
    lv_tensor_match_t         match;
    lp_buffer_slot_t          buf;
    lv_row_layout_t           layout;
    uint64_t                  logical_end;
    uint64_t                  span_start;
    uint64_t                  span_end;
    int                       rc;

    lv_result_clear(res);
    res->io_record_index = record_index;
    res->input_index = input_index;
    res->output_index = output_index;
    res->direction = rec->direction;
    res->logical_offset = (uint64_t)rec->arena_offset;
    res->logical_bytes = (uint64_t)rec->byte_size;
    res->row_stride_bytes = (uint64_t)rec->row_stride_bytes;
    res->buffer_count = loaded->buffer_count;
    res->step_count = loaded->step_count;
    res->required_align_bytes = (uint64_t)LITENPU_ALIGN_BYTES;
    if (rec->prepack_kind != (uint8_t)LITENPU_IO_PREPACK_NONE) {
        res->flags |= LITENPU_LIVENESS_FLAG_PREPACK_REQUIRED;
    }
    is_state_inout = (rec->direction == (uint8_t)LITENPU_IO_DIR_STATE_INOUT);
    if (is_state_inout) {
        res->flags |= LITENPU_LIVENESS_FLAG_STATE_INOUT;
    }

    if (!lv_resolve_role(rec->direction, role, &is_output,
                         &resolved_role, &fail_reason)) {
        res->evaluated_role = (uint8_t)LITENPU_LIVENESS_ROLE_AUTO;
        lv_result_set_fail(res, fail_reason);
        return LITENPU_OK;
    }
    res->evaluated_role = (uint8_t)resolved_role;

    if (!is_state_inout && rec->byte_size == 0u) {
        res->plan_eligible = true;
        res->flags |= LITENPU_LIVENESS_FLAG_PLAN_ELIGIBLE;
        return LITENPU_OK;
    }

    if (is_state_inout) {
        uint32_t state_count = 0u;

        if (!lv_count_state_inout_records(loaded, cmeta, &state_count)) {
            lv_result_set_fail(res, LITENPU_LIVENESS_REASON_IO_RECORD_READ_FAILED);
            return LITENPU_OK;
        }
        if (state_count != 1u) {
            lv_result_set_fail(res, LITENPU_LIVENESS_REASON_STATE_MULTI);
            return LITENPU_OK;
        }
        if (!lv_validate_state_plan_steps(loaded, &fail_reason)) {
            lv_result_set_fail(res, fail_reason);
            return LITENPU_OK;
        }
        if (rec->prepack_kind != (uint8_t)LITENPU_IO_PREPACK_NONE) {
            lv_result_set_fail(res, LITENPU_LIVENESS_REASON_STATE_PREPACK);
            return LITENPU_OK;
        }
        if (rec->layout != (uint8_t)LITENPU_IO_LAYOUT_RAW ||
            rec->dtype == (uint8_t)LITENPU_DTYPE_INT4 ||
            rec->dtype == (uint8_t)LITENPU_DTYPE_UINT4) {
            lv_result_set_fail(res, LITENPU_LIVENESS_REASON_STATE_NON_RAW);
            return LITENPU_OK;
        }
        if (rec->byte_size == 0u) {
            lv_result_set_fail(res, LITENPU_LIVENESS_REASON_STATE_ALIGNMENT);
            return LITENPU_OK;
        }
    }

    rc = lv_find_io_tensor(loaded, rec, is_output, &match);
    if (rc != LITENPU_OK) {
        lv_result_set_fail(res, LITENPU_LIVENESS_REASON_IO_RECORD_READ_FAILED);
        return LITENPU_OK;
    }
    if (!match.found) {
        lv_result_set_fail(res, LITENPU_LIVENESS_REASON_IO_TENSOR_MISSING);
        return LITENPU_OK;
    }
    if (match.ambiguous) {
        lv_result_set_fail(res, LITENPU_LIVENESS_REASON_IO_TENSOR_AMBIGUOUS);
        return LITENPU_OK;
    }
    if (match.td.span_count != 1u) {
        lv_result_set_fail(res, LITENPU_LIVENESS_REASON_MULTI_SPAN_IO);
        return LITENPU_OK;
    }
    if ((uint32_t)match.span.buffer_slot >= loaded->buffer_count) {
        lv_result_set_fail(res, LITENPU_LIVENESS_REASON_BUFFER_SLOT_INVALID);
        return LITENPU_OK;
    }
    rc = lp_load_read_buffer(loaded, (uint32_t)match.span.buffer_slot, &buf);
    if (rc != LITENPU_OK) {
        lv_result_set_fail(res, LITENPU_LIVENESS_REASON_BUFFER_SLOT_INVALID);
        return LITENPU_OK;
    }
    if (is_state_inout) {
        uint16_t want_slot = is_output ? (uint16_t)LV_SLOT_OUTPUT
                                       : (uint16_t)LV_SLOT_INPUT;
        uint8_t  want_owner = is_output ? (uint8_t)LP_BUF_OWNER_OUTPUT
                                        : (uint8_t)LP_BUF_OWNER_INPUT;
        if (match.span.buffer_slot != want_slot ||
            buf.owner_class != want_owner) {
            lv_result_set_fail(res, LITENPU_LIVENESS_REASON_STATE_SLOT_INVALID);
            return LITENPU_OK;
        }
    }
    span_start = (uint64_t)match.span.byte_offset;
    if (!lv_add_u64(span_start, (uint64_t)match.span.byte_len, &span_end) ||
        span_end > (uint64_t)buf.size) {
        lv_result_set_fail(res, LITENPU_LIVENESS_REASON_SPAN_BOUNDS);
        return LITENPU_OK;
    }
    if (!lv_add_u64((uint64_t)rec->arena_offset, (uint64_t)rec->byte_size,
                    &logical_end)) {
        lv_result_set_fail(res, LITENPU_LIVENESS_REASON_SPAN_BOUNDS);
        return LITENPU_OK;
    }
    if ((uint64_t)rec->arena_offset < span_start || logical_end > span_end) {
        lv_result_set_fail(res, LITENPU_LIVENESS_REASON_SPAN_CONTAINS_LOGICAL_FAILED);
        return LITENPU_OK;
    }

    res->tensor_index = match.tensor_index;
    res->span_index = (uint16_t)match.span_index;
    res->buffer_slot = match.span.buffer_slot;
    res->tensor_layout_kind = match.td.layout_kind;
    res->span_offset = span_start;
    res->span_len = (uint64_t)match.span.byte_len;

    rc = lv_validate_row_layout(&match.td, &match.span, rec, &layout);
    if (rc == LITENPU_ERR_UNSUPPORTED_OP) {
        lv_result_set_fail(res, match.td.layout_kind == (uint8_t)LP_LAYOUT_ONCHIP
            ? LITENPU_LIVENESS_REASON_LAYOUT_ONCHIP
            : LITENPU_LIVENESS_REASON_LAYOUT_TILED_BLOCKED);
        return LITENPU_OK;
    }
    if (rc != LITENPU_OK) {
        lv_result_set_fail(res,
            rc == LITENPU_ERR_BAD_PLAN ? LITENPU_LIVENESS_REASON_LAYOUT_ROW_STRIDE
                                       : LITENPU_LIVENESS_REASON_LAYOUT_UNKNOWN);
        return LITENPU_OK;
    }
    res->row_bytes = layout.row_bytes;
    res->row_stride_bytes = layout.row_stride;
    if (layout.row_padded) {
        res->flags |= LITENPU_LIVENESS_FLAG_PADDED_ROW_LAYOUT;
    }

    if (is_state_inout) {
        uint64_t align_mask = LV_ALIGN_MASK((uint64_t)LITENPU_ALIGN_BYTES);

        if (!lv_state_desc_contiguous(&match.td, &match.span, rec, &layout)) {
            lv_result_set_fail(res, LITENPU_LIVENESS_REASON_STATE_NOT_CONTIGUOUS);
            return LITENPU_OK;
        }
        if (((uint64_t)rec->arena_offset & align_mask) != 0ULL ||
            (span_start & align_mask) != 0ULL ||
            ((uint64_t)rec->byte_size & align_mask) != 0ULL ||
            (res->span_len & align_mask) != 0ULL) {
            lv_result_set_fail(res, LITENPU_LIVENESS_REASON_STATE_ALIGNMENT);
            return LITENPU_OK;
        }
        if (!lv_validate_state_peer_tensor(loaded, rec, is_output,
                                           &match, &fail_reason)) {
            lv_result_set_fail(res, fail_reason);
            return LITENPU_OK;
        }
        if (layout.row_bytes > 0ULL &&
            rec->row_stride_bytes != 0u &&
            (uint64_t)rec->row_stride_bytes != layout.row_bytes) {
            lv_result_set_fail(res, LITENPU_LIVENESS_REASON_STATE_NOT_CONTIGUOUS);
            return LITENPU_OK;
        }
    }

    /* Mark plan eligible tentatively so alias checker can record its reason. */
    res->plan_eligible = true;
    res->flags |= LITENPU_LIVENESS_FLAG_PLAN_ELIGIBLE;
    lv_check_io_aliases(loaded, cmeta, record_index, is_output,
                        match.span.buffer_slot, span_start, span_end, res);
    if (res->alias_conflict_count > 0u && !res->plan_eligible) {
        return LITENPU_OK;
    }

    if (is_output) {
        lv_analyze_output(loaded, (uint64_t)buf.size,
                          (uint32_t)match.span.buffer_slot,
                          span_start, span_end,
                          (uint64_t)rec->arena_offset, logical_end,
                          &layout, res);
        if (is_state_inout && res->plan_eligible &&
            (res->flags & LITENPU_LIVENESS_FLAG_RUNTIME_CANONICALIZE) != 0u) {
            lv_result_set_fail(res, LITENPU_LIVENESS_REASON_STATE_NOT_CONTIGUOUS);
            return LITENPU_OK;
        }
    } else {
        lv_analyze_input(loaded, (uint64_t)buf.size,
                         (uint32_t)match.span.buffer_slot,
                         span_start, span_end,
                         (uint64_t)rec->arena_offset, logical_end,
                         &layout, res);
        if (is_state_inout && res->plan_eligible) {
            if ((res->flags & LITENPU_LIVENESS_FLAG_RUNTIME_CANONICALIZE) != 0u) {
                lv_result_set_fail(res, LITENPU_LIVENESS_REASON_STATE_NOT_CONTIGUOUS);
                return LITENPU_OK;
            }
            if (res->writer_steps > 0u ||
                !res->input_initial_read ||
                res->reader_steps == 0u) {
                lv_result_set_fail(res, LITENPU_LIVENESS_REASON_STATE_ACCESS_INVALID);
                return LITENPU_OK;
            }
        }
    }
    return LITENPU_OK;
}

/* Apply Caller View Constraints to a Plan Result ----------------------------------------------- */

static void lv_apply_view_req_internal(
    const litenpu_liveness_view_req_t *view_req,
    litenpu_liveness_result_t         *res)
{
    litenpu_liveness_reason_t view_reason;
    bool                      view_ok;

    if (!res->plan_eligible) {
        return;
    }
    if (res->logical_bytes == 0ULL) {
        view_ok = lv_evaluate_view(view_req, res, &view_reason);
        res->view_eligible = view_ok;
        if (view_ok) {
            res->flags |= LITENPU_LIVENESS_FLAG_VIEW_ELIGIBLE;
            res->eligible = true;
            res->flags |= LITENPU_LIVENESS_FLAG_ELIGIBLE;
            lv_result_set_reason(res, LITENPU_LIVENESS_REASON_OK_ZERO_BYTES);
        } else {
            res->eligible = false;
            res->reason_code = (int)view_reason;
            res->reason = litenpu_liveness_reason_str((int)view_reason);
        }
        return;
    }
    if ((res->flags & LITENPU_LIVENESS_FLAG_PREPACK_REQUIRED) != 0x0u &&
        view_req == NULL) {
        /* Prepack metadata is a model IO-record constraint: direct exact
         * logical layout is unsupported even for plan-only queries. */
        res->view_eligible = false;
        res->eligible = false;
        res->flags &= ~(LITENPU_LIVENESS_FLAG_ELIGIBLE |
                        LITENPU_LIVENESS_FLAG_VIEW_ELIGIBLE);
        lv_result_set_reason(res, LITENPU_LIVENESS_REASON_VIEW_PREPACK_REQUIRES_STAGING);
        return;
    }
    view_ok = lv_evaluate_view(view_req, res, &view_reason);
    res->view_eligible = view_ok;
    if (!view_ok) {
        res->eligible = false;
        res->reason_code = (int)view_reason;
        res->reason = litenpu_liveness_reason_str((int)view_reason);
        return;
    }
    res->flags |= LITENPU_LIVENESS_FLAG_VIEW_ELIGIBLE;
    res->eligible = true;
    res->flags |= LITENPU_LIVENESS_FLAG_ELIGIBLE;
    if (res->reason_code == (int)LITENPU_LIVENESS_REASON_OK_PADDED_CANONICALIZED &&
        view_req != NULL && view_req->allow_padded_canonicalize) {
        lv_result_set_reason(res, LITENPU_LIVENESS_REASON_OK_PADDED_CANONICALIZED);
    } else if (res->reason_code == (int)LITENPU_LIVENESS_REASON_OK ||
               res->reason_code == (int)LITENPU_LIVENESS_REASON_OK_PADDED_CANONICALIZED) {
        /* Keep plan reason; it distinguishes padded canonicalization honestly. */
    }
}

/* Per-Record Core Analysis --------------------------------------------------------------------- */

static int lv_eval_record(
    const lp_loaded_package_t           *loaded,
    const litenpu_v6_constants_header_t *cmeta,
    uint32_t                             record_index,
    uint32_t                             input_index,
    uint32_t                             output_index,
    const litenpu_v6_io_record_t        *rec,
    litenpu_liveness_role_t              role,
    const litenpu_liveness_view_req_t   *view_req,
    litenpu_liveness_result_t           *res)
{
    int rc;

    rc = lv_eval_record_plan(loaded, cmeta, record_index, input_index,
                             output_index, rec, role, res);
    if (rc != LITENPU_OK) {
        return rc;
    }
    lv_apply_view_req_internal(view_req, res);
    return LITENPU_OK;
}

/* Public API ----------------------------------------------------------------------------------- */

int litenpu_liveness_eval_record_role(
    const lp_loaded_package_t           *loaded,
    const litenpu_v6_constants_header_t *cmeta,
    uint32_t                             record_index,
    litenpu_liveness_role_t              role,
    const litenpu_liveness_view_req_t   *view_req,
    litenpu_liveness_result_t           *out)
{
    lv_io_sel_t sel;
    int         rc;

    if (loaded == NULL || cmeta == NULL || out == NULL) {
        if (out != NULL) {
            lv_result_clear(out);
            lv_result_set_fail(out, LITENPU_LIVENESS_REASON_NULL_ARG);
        }
        return LITENPU_ERR_NULL_PTR;
    }
    if ((uint32_t)role > (uint32_t)LITENPU_LIVENESS_ROLE_OUTPUT) {
        lv_result_clear(out);
        lv_result_set_fail(out, LITENPU_LIVENESS_REASON_INVALID_ARG);
        return LITENPU_ERR_INVALID_ARG;
    }
    litenpu_drv_memzero(&sel, sizeof(sel));
    rc = lv_select_io_record_by_index(loaded, cmeta, record_index, &sel);
    if (rc != LITENPU_OK) {
        lv_result_clear(out);
        lv_result_set_fail(out, LITENPU_LIVENESS_REASON_IO_INDEX_BOUNDS);
        return rc;
    }
    return lv_eval_record(loaded, cmeta, sel.record_index,
                          sel.input_index, sel.output_index, &sel.rec,
                          role, view_req, out);
}

int litenpu_liveness_eval_io_role(
    const lp_loaded_package_t           *loaded,
    const litenpu_v6_constants_header_t *cmeta,
    litenpu_liveness_role_t              role,
    uint32_t                             io_idx,
    const litenpu_liveness_view_req_t   *view_req,
    litenpu_liveness_result_t           *out)
{
    lv_io_sel_t sel;
    int         rc;

    if (loaded == NULL || cmeta == NULL || out == NULL) {
        if (out != NULL) {
            lv_result_clear(out);
            lv_result_set_fail(out, LITENPU_LIVENESS_REASON_NULL_ARG);
        }
        return LITENPU_ERR_NULL_PTR;
    }
    if ((uint32_t)role > (uint32_t)LITENPU_LIVENESS_ROLE_OUTPUT) {
        lv_result_clear(out);
        lv_result_set_fail(out, LITENPU_LIVENESS_REASON_INVALID_ARG);
        return LITENPU_ERR_INVALID_ARG;
    }
    litenpu_drv_memzero(&sel, sizeof(sel));
    if (role == LITENPU_LIVENESS_ROLE_AUTO) {
        rc = lv_select_io_record_by_index(loaded, cmeta, io_idx, &sel);
    } else {
        uint8_t is_output = (role == LITENPU_LIVENESS_ROLE_OUTPUT) ? 1u : 0u;
        rc = lv_select_io_record(loaded, cmeta, is_output, io_idx, &sel);
    }
    if (rc != LITENPU_OK) {
        lv_result_clear(out);
        lv_result_set_fail(out, LITENPU_LIVENESS_REASON_IO_INDEX_BOUNDS);
        return rc;
    }
    return lv_eval_record(loaded, cmeta, sel.record_index,
                          sel.input_index, sel.output_index, &sel.rec,
                          role, view_req, out);
}

int litenpu_liveness_eval_model_io_role(
    const litenpu_rt_model_t           *model,
    litenpu_liveness_role_t             role,
    uint32_t                            io_idx,
    const litenpu_liveness_view_req_t  *view_req,
    litenpu_liveness_result_t          *out)
{
    if (model == NULL || out == NULL) {
        if (out != NULL) {
            lv_result_clear(out);
            lv_result_set_fail(out, LITENPU_LIVENESS_REASON_NULL_ARG);
        }
        return LITENPU_ERR_NULL_PTR;
    }
    if (!litenpu_rt_model_is_initialized(model)) {
        lv_result_clear(out);
        lv_result_set_fail(out, LITENPU_LIVENESS_REASON_INVALID_ARG);
        return LITENPU_ERR_INVALID_ARG;
    }
    return litenpu_liveness_eval_io_role(
        litenpu_rt_model_get_loaded(model),
        litenpu_rt_model_get_constants_meta(model),
        role, io_idx, view_req, out);
}

int litenpu_liveness_eval_model_io_plan_role(
    const litenpu_rt_model_t           *model,
    litenpu_liveness_role_t             role,
    uint32_t                            io_idx,
    litenpu_liveness_result_t          *out)
{
    lv_io_sel_t sel;
    int         rc;

    if (model == NULL || out == NULL) {
        if (out != NULL) {
            lv_result_clear(out);
            lv_result_set_fail(out, LITENPU_LIVENESS_REASON_NULL_ARG);
        }
        return LITENPU_ERR_NULL_PTR;
    }
    if (!litenpu_rt_model_is_initialized(model)) {
        lv_result_clear(out);
        lv_result_set_fail(out, LITENPU_LIVENESS_REASON_INVALID_ARG);
        return LITENPU_ERR_INVALID_ARG;
    }
    if ((uint32_t)role > (uint32_t)LITENPU_LIVENESS_ROLE_OUTPUT) {
        lv_result_clear(out);
        lv_result_set_fail(out, LITENPU_LIVENESS_REASON_INVALID_ARG);
        return LITENPU_ERR_INVALID_ARG;
    }
    litenpu_drv_memzero(&sel, sizeof(sel));
    if (role == LITENPU_LIVENESS_ROLE_AUTO) {
        rc = lv_select_io_record_by_index(
            litenpu_rt_model_get_loaded(model),
            litenpu_rt_model_get_constants_meta(model),
            io_idx, &sel);
    } else {
        uint8_t is_output = (role == LITENPU_LIVENESS_ROLE_OUTPUT) ? 1u : 0u;
        rc = lv_select_io_record(
            litenpu_rt_model_get_loaded(model),
            litenpu_rt_model_get_constants_meta(model),
            is_output, io_idx, &sel);
    }
    if (rc != LITENPU_OK) {
        lv_result_clear(out);
        lv_result_set_fail(out, LITENPU_LIVENESS_REASON_IO_INDEX_BOUNDS);
        return rc;
    }
    return lv_eval_record_plan(litenpu_rt_model_get_loaded(model),
                               litenpu_rt_model_get_constants_meta(model),
                               sel.record_index, sel.input_index,
                               sel.output_index, &sel.rec, role, out);
}

int litenpu_liveness_eval_io(
    const lp_loaded_package_t           *loaded,
    const litenpu_v6_constants_header_t *cmeta,
    uint8_t                              is_output,
    uint32_t                             io_idx,
    const litenpu_liveness_view_req_t   *view_req,
    litenpu_liveness_result_t           *out)
{
    litenpu_liveness_role_t role;

    if (loaded == NULL || cmeta == NULL || out == NULL) {
        if (out != NULL) {
            lv_result_clear(out);
            lv_result_set_fail(out, LITENPU_LIVENESS_REASON_NULL_ARG);
        }
        return LITENPU_ERR_NULL_PTR;
    }
    if (is_output > 1u) {
        lv_result_clear(out);
        lv_result_set_fail(out, LITENPU_LIVENESS_REASON_INVALID_ARG);
        return LITENPU_ERR_INVALID_ARG;
    }
    role = (is_output != 0u) ? LITENPU_LIVENESS_ROLE_OUTPUT
                             : LITENPU_LIVENESS_ROLE_INPUT;
    return litenpu_liveness_eval_io_role(loaded, cmeta, role, io_idx,
                                         view_req, out);
}

int litenpu_liveness_eval_model_io(
    const litenpu_rt_model_t           *model,
    uint8_t                             is_output,
    uint32_t                            io_idx,
    const litenpu_liveness_view_req_t  *view_req,
    litenpu_liveness_result_t          *out)
{
    litenpu_liveness_role_t role;

    if (model == NULL || out == NULL) {
        if (out != NULL) {
            lv_result_clear(out);
            lv_result_set_fail(out, LITENPU_LIVENESS_REASON_NULL_ARG);
        }
        return LITENPU_ERR_NULL_PTR;
    }
    if (!litenpu_rt_model_is_initialized(model) || is_output > 1u) {
        lv_result_clear(out);
        lv_result_set_fail(out, LITENPU_LIVENESS_REASON_INVALID_ARG);
        return LITENPU_ERR_INVALID_ARG;
    }
    role = (is_output != 0u) ? LITENPU_LIVENESS_ROLE_OUTPUT
                             : LITENPU_LIVENESS_ROLE_INPUT;
    return litenpu_liveness_eval_model_io_role(model, role, io_idx,
                                               view_req, out);
}

int litenpu_liveness_eval_model_io_plan(
    const litenpu_rt_model_t           *model,
    uint8_t                             is_output,
    uint32_t                            io_idx,
    litenpu_liveness_result_t          *out)
{
    litenpu_liveness_role_t role;

    if (model == NULL || out == NULL) {
        if (out != NULL) {
            lv_result_clear(out);
            lv_result_set_fail(out, LITENPU_LIVENESS_REASON_NULL_ARG);
        }
        return LITENPU_ERR_NULL_PTR;
    }
    if (!litenpu_rt_model_is_initialized(model) || is_output > 1u) {
        lv_result_clear(out);
        lv_result_set_fail(out, LITENPU_LIVENESS_REASON_INVALID_ARG);
        return LITENPU_ERR_INVALID_ARG;
    }
    role = (is_output != 0u) ? LITENPU_LIVENESS_ROLE_OUTPUT
                             : LITENPU_LIVENESS_ROLE_INPUT;
    return litenpu_liveness_eval_model_io_plan_role(model, role, io_idx, out);
}

int litenpu_liveness_apply_view_req(
    const litenpu_liveness_result_t     *plan_res,
    const litenpu_liveness_view_req_t   *view_req,
    litenpu_liveness_result_t           *out)
{
    if (plan_res == NULL || out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (out != plan_res) {
        litenpu_drv_memcpy(out, plan_res, sizeof(*out));
    }
    lv_apply_view_req_internal(view_req, out);
    return LITENPU_OK;
}

int litenpu_liveness_analyze_plan(
    const lp_loaded_package_t           *loaded,
    const litenpu_v6_constants_header_t *cmeta,
    const litenpu_liveness_view_req_t   *view_req,
    litenpu_liveness_result_t           *results,
    uint32_t                             capacity,
    uint32_t                            *count_out)
{
    uint32_t io_count;
    uint32_t i;
    uint32_t filled = 0u;
    int      first_rc = LITENPU_OK;

    if (count_out != NULL) {
        *count_out = 0u;
    }
    if (loaded == NULL || cmeta == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    io_count = cmeta->io_records_size >> (uint32_t)LITENPU_LIVENESS_IO_RECORD_SHIFT;
    if (count_out != NULL) {
        *count_out = io_count;
    }
    for (i = 0u; i < io_count; ++i) {
        lv_io_sel_t sel;
        int         rc;

        litenpu_drv_memzero(&sel, sizeof(sel));
        rc = lv_select_io_record_by_index(loaded, cmeta, i, &sel);
        if (rc != LITENPU_OK) {
            if (first_rc == LITENPU_OK) {
                first_rc = rc;
            }
            continue;
        }
        if (results != NULL && filled < capacity) {
            litenpu_liveness_result_t tmp;
            rc = lv_eval_record(loaded, cmeta, sel.record_index,
                                sel.input_index, sel.output_index, &sel.rec,
                                LITENPU_LIVENESS_ROLE_AUTO, view_req, &tmp);
            if (rc != LITENPU_OK) {
                if (first_rc == LITENPU_OK) {
                    first_rc = rc;
                }
            } else {
                results[filled] = tmp;
                filled += 1u;
            }
        }
    }
    return first_rc;
}
