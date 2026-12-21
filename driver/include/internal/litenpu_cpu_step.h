/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Phase 5 mechanical OpRecord -> `litenpu_cpu_op_desc_t` mapper and CPU step
 * executor. Maps frozen operator semantics from the decoded OpRecord and
 * resolves every operand's slot, row stride and layout mechanically from the
 * validated v6 plan tensor descriptors and frozen step accesses (no heuristic
 * candidate ranking and no flag-derived stride reconstruction); missing or
 * inconsistent frozen descriptors fail deterministically with BAD_PLAN.
 * Dispatches to the freestanding `litenpu_cpu_exec_op` operator math and to pure
 * `lp_layout_*` primitives for FLATTEN_RESHAPE/SLICE/QUANTIZE/DEQUANTIZE layout
 * mechanics.
 *
 * Freestanding C99: no allocation, no POSIX/libc I/O, no mutable global state,
 * no dynamic hooks/callbacks, and no 64-bit `/` or `%` operations.
 */

#ifndef LITENPU_DRV_CPU_STEP_H
#define LITENPU_DRV_CPU_STEP_H

#include "litenpu_types.h"
#include "litenpu_cmd_builder.h"
#include "litenpu_plan_contract_gen.h"
#include "litenpu_plan_decode.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Frozen OpRecord layer flag / sub-flag constants (matching `common.py`; guarded). */

#ifndef LITENPU_LAYER_FLAG_HW_ACCEL
#define LITENPU_LAYER_FLAG_HW_ACCEL        LP_LAYER_FLAG_HW_ACCELERATED
#define LITENPU_LAYER_FLAG_PER_CHANNEL_REQ LP_LAYER_FLAG_PER_CHANNEL_REQ
#define LITENPU_LAYER_FLAG_IM2COL_NEEDED   LP_LAYER_FLAG_IM2COL_NEEDED
#define LITENPU_LAYER_FLAG_IN_PLACE_ALIAS  LP_LAYER_FLAG_IN_PLACE_ALIAS
#define LITENPU_LAYER_FLAG_FUSED_LUT       LP_LAYER_FLAG_FUSED_LUT
#define LITENPU_LAYER_FLAG_BROADCAST_IN2   LP_LAYER_FLAG_BROADCAST_IN2
#define LITENPU_LAYER_FLAG_ASYM_WEIGHT_ZP  LP_LAYER_FLAG_ASYM_WEIGHT_ZP
#define LITENPU_LAYER_FLAG_GROUP_QUANT     LP_LAYER_FLAG_GROUP_QUANT
#define LITENPU_LAYER_FLAG_TRANSPOSE_B     LP_LAYER_FLAG_TRANSPOSE_B
#define LITENPU_LAYER_FLAG_SPATIAL_IM2COL  LP_LAYER_FLAG_SPATIAL_IM2COL
#define LITENPU_LAYER_FLAG_TILE_BLOCKED_IN  LP_LAYER_FLAG_TILE_BLOCKED_IN
#define LITENPU_LAYER_FLAG_TILE_BLOCKED_OUT LP_LAYER_FLAG_TILE_BLOCKED_OUT
#endif

#ifndef LITENPU_LAYER_SPACE_IN_ONCHIP
#define LITENPU_LAYER_SPACE_IN_ONCHIP      LP_LAYER_SPACE_IN_ONCHIP
#define LITENPU_LAYER_SPACE_IN2_ONCHIP     LP_LAYER_SPACE_IN2_ONCHIP
#define LITENPU_LAYER_SPACE_OUT_ONCHIP     LP_LAYER_SPACE_OUT_ONCHIP
#endif

#ifndef LITENPU_SUBFLAG_IN2_UINT8
#define LITENPU_SUBFLAG_IN2_UINT8          LP_SUBFLAG_IN2_UINT8
#define LITENPU_SUBFLAG_PRE_LUT_UINT8      LP_SUBFLAG_PRE_LUT_UINT8
#define LITENPU_SUBFLAG_POOL_EXCLUDE_PAD   LP_SUBFLAG_POOL_EXCLUDE_PAD
#define LITENPU_SUBFLAG_AXIS_H             LP_SUBFLAG_AXIS_H
#define LITENPU_SUBFLAG_AXIS_W             LP_SUBFLAG_AXIS_W
#define LITENPU_SUBFLAG_FLAT_STREAM        LP_SUBFLAG_FLAT_STREAM
#define LITENPU_SUBFLAG_DECONV_INTERLEAVE  LP_SUBFLAG_DECONV_INTERLEAVE
#endif

#ifndef LITENPU_SOFTMAX_R0_CAUSAL_MASK
#define LITENPU_SOFTMAX_R0_CAUSAL_MASK     LP_SOFTMAX_R0_CAUSAL_MASK
#endif
#ifndef LITENPU_GATHER_R0_WEIGHT_TABLE
#define LITENPU_GATHER_R0_WEIGHT_TABLE     LP_GATHER_R0_WEIGHT_TABLE
#define LITENPU_GATHER_R0_CONST_INDICES    LP_GATHER_R0_CONST_INDICES
#endif
#ifndef LITENPU_TRANSPOSE_SUBOP_MAT2D
#define LITENPU_TRANSPOSE_SUBOP_MAT2D      LP_TRANSPOSE_SUBOP_MAT2D
#define LITENPU_TRANSPOSE_SUBOP_SWAP_MID   LP_TRANSPOSE_SUBOP_SWAP_MID
#endif

/* CPU Step Context ----------------------------------------------------------------------------- */

/*
 * Mechanical execution context for one decoded OpRecord.
 *   slot_ptrs  : host pointers per plan buffer slot (NULL if unallocated);
 *                read-only slots (weight/epilogue/constant) are addressed through
 *                the OpRecord weight_slot/epilogue_slot fields.
 *   slot_count : number of entries in `slot_ptrs`.
 *   caps       : optional core caps (tile_m/n/k, simd_k, lanes_n, dma_bytes);
 *                NULL/zero fields use the frozen CPU defaults (16/16/16/8/8/16).
 *   loaded     : validated v6 package view used for frozen buffer-slot bounds and
 *                mechanical operand layout resolution from tensor descriptors.
 *   step       : optional frozen plan step (when executing a plan) used to verify
 *                that each resolved operand span is present in the frozen access
 *                list with the required access mode; when NULL (pure mapping
 *                inspection), descriptor/access consistency is validated from
 *                `loaded` alone.
 */
typedef struct {
    const uint8_t *const      *slot_ptrs;
    uint32_t                   slot_count;
    const litenpu_core_caps_t *caps;
    const lp_loaded_package_t *loaded;
    const lp_step_t           *step;
} litenpu_cpu_step_ctx_t;

/*
 * Build the mechanical `litenpu_cpu_op_desc_t` for one decoded OpRecord.
 * Resolves `in1`/`in2`/`out` pointers and row strides plus `where_y` strictly
 * from validated frozen plan tensor descriptors/accesses; missing, ambiguous
 * or inconsistent frozen descriptor data returns `LITENPU_ERR_BAD_PLAN`.
 */
int litenpu_cpu_step_build_desc(
    const lp_op_record_t             *rec,
    const litenpu_cpu_step_ctx_t     *ctx,
    litenpu_cpu_op_desc_t            *out_desc);

/*
 * Execute one decoded OpRecord mechanically over the package buffer slots.
 * Validates record fields, slot pointers, offsets and operand spans before
 * dispatching to `litenpu_cpu_exec_op` (or the pure-layout QUANTIZE/DEQUANTIZE,
 * FLATTEN_RESHAPE, and full-width SLICE paths). Returns LITENPU_OK or a
 * deterministic negative LITENPU_ERR_*; never dereferences a NULL/unallocated
 * slot or an out-of-bounds plan span.
 */
int litenpu_cpu_step_exec(
    const lp_op_record_t         *rec,
    const litenpu_cpu_step_ctx_t *ctx);

/*
 * Resolve `rec` against `loaded` (and optional frozen `step` access metadata) and
 * return 1 iff it is a byte-identical in-place FLATTEN_RESHAPE no-op, else 0.
 * Used by runtime ONCHIP slot demotion so real padded-row/stride compaction steps
 * force host-accessible storage while genuine view aliases keep ONCHIP placement.
 */
int litenpu_cpu_step_flatten_in_place_identity(
    const lp_op_record_t       *rec,
    const lp_loaded_package_t  *loaded,
    const lp_step_t            *step);

#ifdef __cplusplus
}
#endif

#endif /* LITENPU_DRV_CPU_STEP_H */
