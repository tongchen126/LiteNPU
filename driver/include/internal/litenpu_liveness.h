/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Phase 5 MF-15 pure def-use/liveness analyzer over the validated v6
 * ExecutionPlan (tensor descriptors/spans, steps/accesses, buffer slots, IO
 * records, and V6IoRecord metadata).
 *
 * Freestanding C99 discipline: zero heap allocation, zero hidden mutable
 * globals, no dynamic hooks/callbacks, no OS/POSIX/libc I/O, and no 64-bit
 * `/` or `%`. Every result carries deterministic reason codes/strings and
 * conservative eligibility: unsafe overlap/alias, undefined output bytes,
 * unsupported layouts, or exact-layout/alignment constraints are rejected
 * with an explicit reason instead of being reported as direct-IO eligible.
 */

#ifndef LITENPU_DRV_LIVENESS_H
#define LITENPU_DRV_LIVENESS_H

#include "litenpu_types.h"

#include "litenpu_runtime.h"
#include "litenpu_session.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Fixed-Capacity Liveness Constants ------------------------------------------------------------ */

#ifndef LITENPU_LIVENESS_MAX_INTERVALS
#define LITENPU_LIVENESS_MAX_INTERVALS 32u
#endif

#ifndef LITENPU_LIVENESS_MAX_IO
#define LITENPU_LIVENESS_MAX_IO LP_MAX_IO
#endif

#define LITENPU_LIVENESS_REQUIRED_ALIGN_BYTES LITENPU_ALIGN_BYTES
#define LITENPU_LIVENESS_IO_RECORD_SHIFT      6u
#define LITENPU_LIVENESS_NO_STEP              0xFFFFFFFFu

/* Result Bit Flags (`litenpu_liveness_result_t.flags`) ---------------------------------------- */

#define LITENPU_LIVENESS_FLAG_ELIGIBLE              (1u << 0)
#define LITENPU_LIVENESS_FLAG_PLAN_ELIGIBLE         (1u << 1)
#define LITENPU_LIVENESS_FLAG_VIEW_ELIGIBLE         (1u << 2)
#define LITENPU_LIVENESS_FLAG_ARENA_REUSE_DISJOINT  (1u << 3)
#define LITENPU_LIVENESS_FLAG_INPUT_READ            (1u << 4)
#define LITENPU_LIVENESS_FLAG_INPUT_NEVER_READ      (1u << 5)
#define LITENPU_LIVENESS_FLAG_OUTPUT_DEFINED        (1u << 6)
#define LITENPU_LIVENESS_FLAG_PADDED_ROW_LAYOUT     (1u << 7)
#define LITENPU_LIVENESS_FLAG_RUNTIME_CANONICALIZE  (1u << 8)
#define LITENPU_LIVENESS_FLAG_PREPACK_REQUIRED      (1u << 9)
#define LITENPU_LIVENESS_FLAG_ALIAS_OVERLAP         (1u << 10)
#define LITENPU_LIVENESS_FLAG_ALIAS_IDENTICAL       (1u << 11)
#define LITENPU_LIVENESS_FLAG_MULTI_OUTPUT          (1u << 12)
#define LITENPU_LIVENESS_FLAG_REQUIRES_64B_ALIGN    (1u << 13)
#define LITENPU_LIVENESS_FLAG_WRITE_BEFORE_READ     (1u << 14)
#define LITENPU_LIVENESS_FLAG_HAS_WRITES            (1u << 15)
#define LITENPU_LIVENESS_FLAG_HAS_READS             (1u << 16)
#define LITENPU_LIVENESS_FLAG_STATE_INOUT           (1u << 17)

/* Closed Deterministic Reason Codes ------------------------------------------------------------ */

typedef enum {
    LITENPU_LIVENESS_REASON_OK = 0,
    LITENPU_LIVENESS_REASON_OK_ZERO_BYTES,
    LITENPU_LIVENESS_REASON_OK_PADDED_CANONICALIZED,
    LITENPU_LIVENESS_REASON_NULL_ARG,
    LITENPU_LIVENESS_REASON_INVALID_ARG,
    LITENPU_LIVENESS_REASON_IO_INDEX_BOUNDS,
    LITENPU_LIVENESS_REASON_IO_RECORD_READ_FAILED,
    LITENPU_LIVENESS_REASON_IO_TENSOR_MISSING,
    LITENPU_LIVENESS_REASON_IO_TENSOR_AMBIGUOUS,
    LITENPU_LIVENESS_REASON_MULTI_SPAN_IO,
    LITENPU_LIVENESS_REASON_BUFFER_SLOT_INVALID,
    LITENPU_LIVENESS_REASON_SPAN_BOUNDS,
    LITENPU_LIVENESS_REASON_SPAN_CONTAINS_LOGICAL_FAILED,
    LITENPU_LIVENESS_REASON_LAYOUT_TILED_BLOCKED,
    LITENPU_LIVENESS_REASON_LAYOUT_ONCHIP,
    LITENPU_LIVENESS_REASON_LAYOUT_UNKNOWN,
    LITENPU_LIVENESS_REASON_LAYOUT_ROW_STRIDE,
    LITENPU_LIVENESS_REASON_ACCESS_MODE,
    LITENPU_LIVENESS_REASON_ACCESS_BOUNDS,
    LITENPU_LIVENESS_REASON_STEP_KIND,
    LITENPU_LIVENESS_REASON_STEP_ENGINE,
    LITENPU_LIVENESS_REASON_OP_FAMILY_UNSUPPORTED,
    LITENPU_LIVENESS_REASON_FIRST_OP_UNSUPPORTED,
    LITENPU_LIVENESS_REASON_LAST_OP_UNSUPPORTED,
    LITENPU_LIVENESS_REASON_OUTPUT_NEVER_WRITTEN,
    LITENPU_LIVENESS_REASON_OUTPUT_PARTIAL_WRITE,
    LITENPU_LIVENESS_REASON_OUTPUT_FOREIGN_WRITE,
    LITENPU_LIVENESS_REASON_OUTPUT_READ_BEFORE_WRITE,
    LITENPU_LIVENESS_REASON_INPUT_OVERLAP_CONFLICT,
    LITENPU_LIVENESS_REASON_OUTPUT_OVERLAP_CONFLICT,
    LITENPU_LIVENESS_REASON_IO_IN_OUT_ALIAS,
    LITENPU_LIVENESS_REASON_IO_PARTIAL_OVERLAP,
    LITENPU_LIVENESS_REASON_IO_ALIAS_CONFLICT,
    LITENPU_LIVENESS_REASON_STATE_INOUT_UNSUPPORTED,
    LITENPU_LIVENESS_REASON_COMPLEX_LIVENESS,
    LITENPU_LIVENESS_REASON_VIEW_MISSING,
    LITENPU_LIVENESS_REASON_VIEW_DTYPE_MISMATCH,
    LITENPU_LIVENESS_REASON_VIEW_NEEDS_QUANT,
    LITENPU_LIVENESS_REASON_VIEW_LAYOUT_XFORM,
    LITENPU_LIVENESS_REASON_VIEW_NOT_CONTIGUOUS,
    LITENPU_LIVENESS_REASON_VIEW_PREPACK_REQUIRES_STAGING,
    LITENPU_LIVENESS_REASON_VIEW_PACKED4_UNSUPPORTED,
    LITENPU_LIVENESS_REASON_VIEW_PHYS_ADDR_MISSING,
    LITENPU_LIVENESS_REASON_VIEW_ALIGNMENT,
    LITENPU_LIVENESS_REASON_VIEW_SIZE_ALIGNMENT,
    LITENPU_LIVENESS_REASON_VIEW_BYTE_SIZE,
    LITENPU_LIVENESS_REASON_VIEW_PADDED_REQUIRES_CANONICALIZE,
    LITENPU_LIVENESS_REASON_VIEW_UNSUPPORTED,
    LITENPU_LIVENESS_REASON_STATE_ROLE_REQUIRED,
    LITENPU_LIVENESS_REASON_ROLE_MISMATCH,
    LITENPU_LIVENESS_REASON_STATE_MULTI,
    LITENPU_LIVENESS_REASON_STATE_CPU_FALLBACK,
    LITENPU_LIVENESS_REASON_STATE_QUANT_STEP,
    LITENPU_LIVENESS_REASON_STATE_LAYOUT_STEP,
    LITENPU_LIVENESS_REASON_STATE_PREPACK,
    LITENPU_LIVENESS_REASON_STATE_NON_RAW,
    LITENPU_LIVENESS_REASON_STATE_NOT_CONTIGUOUS,
    LITENPU_LIVENESS_REASON_STATE_ALIGNMENT,
    LITENPU_LIVENESS_REASON_STATE_SLOT_INVALID,
    LITENPU_LIVENESS_REASON_STATE_PAIR_MISMATCH,
    LITENPU_LIVENESS_REASON_STATE_ACCESS_INVALID
} litenpu_liveness_reason_t;

/* Explicit Caller Role Selection (Role-Aware Evaluation for `STATE_INOUT` & Standard IO) ------- */

typedef enum {
    LITENPU_LIVENESS_ROLE_AUTO   = 0,
    LITENPU_LIVENESS_ROLE_INPUT  = 1,
    LITENPU_LIVENESS_ROLE_OUTPUT = 2
} litenpu_liveness_role_t;

/* Closed First/Last Op Family Classification --------------------------------------------------- */

typedef enum {
    LITENPU_LIVENESS_FAMILY_NONE = 0,
    LITENPU_LIVENESS_FAMILY_GEMM_CONV,
    LITENPU_LIVENESS_FAMILY_NORM,
    LITENPU_LIVENESS_FAMILY_POINTWISE,
    LITENPU_LIVENESS_FAMILY_TRANSPOSE,
    LITENPU_LIVENESS_FAMILY_GATHER,
    LITENPU_LIVENESS_FAMILY_DATA_MOVE,
    LITENPU_LIVENESS_FAMILY_CPU_FALLBACK,
    LITENPU_LIVENESS_FAMILY_LAYOUT,
    LITENPU_LIVENESS_FAMILY_SYNC,
    LITENPU_LIVENESS_FAMILY_UNKNOWN
} litenpu_liveness_family_t;

/* Caller-Owned Normalized View/Layout Constraints ---------------------------------------------- */

typedef struct {
    litenpu_session_view_info_t view_info; /* normalized metadata from execution core user-tensor boundary */
    bool                        has_view_info;
    bool                        require_ext_phys;
    bool                        allow_padded_canonicalize;
    uint32_t                    required_align_bytes; /* 0 -> LITENPU_ALIGN_BYTES */
} litenpu_liveness_view_req_t;

/* Deterministic Per-IO Analysis Result --------------------------------------------------------- */

typedef struct {
    bool     eligible;
    bool     plan_eligible;
    bool     view_eligible;
    bool     output_fully_defined;
    bool     input_initial_read;
    bool     arena_reuse_disjoint;
    bool     alias_overlap;
    bool     first_op_supported;
    bool     last_op_supported;

    uint8_t  direction;
    uint8_t  tensor_layout_kind;
    uint8_t  first_op_family;
    uint8_t  last_op_family;
    uint8_t  first_op_type;
    uint8_t  last_op_type;
    uint8_t  view_layout_xform;
    uint8_t  evaluated_role;

    uint16_t buffer_slot;
    uint16_t span_index;
    uint16_t alias_io_count;
    uint16_t reserved1;

    uint32_t io_record_index;
    uint32_t input_index;
    uint32_t output_index;
    uint32_t tensor_index;
    uint32_t buffer_count;
    uint32_t step_count;
    uint32_t first_access_step;
    uint32_t last_access_step;
    uint32_t first_read_step;
    uint32_t last_read_step;
    uint32_t first_write_step;
    uint32_t last_write_step;
    uint32_t producer_step;
    uint32_t reader_steps;
    uint32_t writer_steps;
    uint32_t overlap_read_steps;
    uint32_t overlap_write_steps;
    uint32_t alias_conflict_count;
    uint32_t target_writer_steps;
    uint32_t foreign_writer_steps;

    uint64_t span_offset;
    uint64_t span_len;
    uint64_t logical_offset;
    uint64_t logical_bytes;
    uint64_t row_stride_bytes;
    uint64_t row_bytes;
    uint64_t required_align_bytes;

    uint32_t flags;
    int      reason_code;
    const char *reason;
} litenpu_liveness_result_t;

/* Pure Analyzer API ---------------------------------------------------------------------------- */

const char *litenpu_liveness_reason_str(int reason_code);
int         litenpu_liveness_reason_rc(int reason_code);

/*
 * Analyze one IO record (selected by runtime input/output ordinal
 * `io_idx` and `is_output`) against the validated plan. `view_req` is optional:
 * NULL performs plan-only def-use/liveness analysis; non-NULL additionally
 * evaluates exact view layout, prepack, dtype/quant/xform, and 64B alignment
 * constraints. Returns LITENPU_OK with result populated for valid arguments and
 * IO index; structural plan/safety rejections are reported via
 * `result.reason_code`/`eligible=false` rather than as API errors.
 */
int litenpu_liveness_eval_io(
    const lp_loaded_package_t           *loaded,
    const litenpu_v6_constants_header_t *cmeta,
    uint8_t                              is_output,
    uint32_t                             io_idx,
    const litenpu_liveness_view_req_t   *view_req,
    litenpu_liveness_result_t           *out);

/* Convenience wrapper over a validated runtime model (`model->loaded` / constants metadata). */
int litenpu_liveness_eval_model_io(
    const litenpu_rt_model_t           *model,
    uint8_t                             is_output,
    uint32_t                            io_idx,
    const litenpu_liveness_view_req_t  *view_req,
    litenpu_liveness_result_t          *out);

/*
 * Plan-only split evaluation over a validated runtime model: computes the
 * immutable plan-level def-use/alias/layout result for one IO record without
 * applying caller-view checks. Combine with `litenpu_liveness_apply_view_req()`
 * (same result as `litenpu_liveness_eval_model_io()` with the same view request)
 * so callers can cache the plan scan across views.
 */
int litenpu_liveness_eval_model_io_plan(
    const litenpu_rt_model_t           *model,
    uint8_t                             is_output,
    uint32_t                            io_idx,
    litenpu_liveness_result_t          *out);

/*
 * Role-aware static liveness evaluation (ADR-0018 / D2A.1).
 *
 * `role` explicitly selects the caller binding side:
 *   - `LITENPU_LIVENESS_ROLE_INPUT`: selects the `io_idx`-th input ordinal
 *     (counting `INPUT` and `STATE_INOUT`) and evaluates input-side slot/read
 *     liveness.
 *   - `LITENPU_LIVENESS_ROLE_OUTPUT`: selects the `io_idx`-th output ordinal
 *     (counting `OUTPUT` and `STATE_INOUT`) and evaluates output-side
 *     slot/write liveness.
 *   - `LITENPU_LIVENESS_ROLE_AUTO`: selects `V6IoRecord` index `io_idx` and
 *     derives the role from `rec.direction` for `INPUT`/`OUTPUT`; rejects
 *     `STATE_INOUT` deterministically with `LITENPU_LIVENESS_REASON_STATE_ROLE_REQUIRED`.
 *
 * Responsibility split: performs ONLY static plan/package, layout, step, slot,
 * alias, and single-view validation. Never compares caller BO range overlap
 * (runtime admission in `D2A.2` is the sole authority for ping-pong BO pairs).
 */
int litenpu_liveness_eval_io_role(
    const lp_loaded_package_t           *loaded,
    const litenpu_v6_constants_header_t *cmeta,
    litenpu_liveness_role_t              role,
    uint32_t                             io_idx,
    const litenpu_liveness_view_req_t   *view_req,
    litenpu_liveness_result_t           *out);

/*
 * Role-aware static evaluation by direct `V6IoRecord` package index (`0..num_io-1`).
 * Rejects mismatched explicit roles (`INPUT`+`ROLE_OUTPUT` or `OUTPUT`+`ROLE_INPUT`)
 * with `LITENPU_LIVENESS_REASON_ROLE_MISMATCH`, and `STATE_INOUT`+`ROLE_AUTO`
 * with `LITENPU_LIVENESS_REASON_STATE_ROLE_REQUIRED`.
 */
int litenpu_liveness_eval_record_role(
    const lp_loaded_package_t           *loaded,
    const litenpu_v6_constants_header_t *cmeta,
    uint32_t                             record_index,
    litenpu_liveness_role_t              role,
    const litenpu_liveness_view_req_t   *view_req,
    litenpu_liveness_result_t           *out);

/* Role-aware convenience wrappers over a validated runtime model. */
int litenpu_liveness_eval_model_io_role(
    const litenpu_rt_model_t           *model,
    litenpu_liveness_role_t             role,
    uint32_t                            io_idx,
    const litenpu_liveness_view_req_t  *view_req,
    litenpu_liveness_result_t          *out);

int litenpu_liveness_eval_model_io_plan_role(
    const litenpu_rt_model_t           *model,
    litenpu_liveness_role_t             role,
    uint32_t                            io_idx,
    litenpu_liveness_result_t          *out);

/* Apply caller-view constraints to a plan-only result into `out` (may alias plan_res). */
int litenpu_liveness_apply_view_req(
    const litenpu_liveness_result_t     *plan_res,
    const litenpu_liveness_view_req_t   *view_req,
    litenpu_liveness_result_t           *out);

/*
 * Analyze all V6IoRecord entries in package order. Fills up to `capacity`
 * results (`min(capacity, total)`), stores the total record count in
 * `*count_out` when non-NULL, and returns LITENPU_OK. Callers can inspect
 * `*count_out` and re-call with a larger buffer when needed. `view_req`
 * applies the same optional view constraints to every IO (NULL for plan-only
 * enumeration).
 */
int litenpu_liveness_analyze_plan(
    const lp_loaded_package_t           *loaded,
    const litenpu_v6_constants_header_t *cmeta,
    const litenpu_liveness_view_req_t   *view_req,
    litenpu_liveness_result_t           *results,
    uint32_t                             capacity,
    uint32_t                            *count_out);

#ifdef __cplusplus
}
#endif

#endif /* LITENPU_DRV_LIVENESS_H */
