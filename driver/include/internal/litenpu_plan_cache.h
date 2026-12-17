/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Immutable decoded v6 plan cache shared by a model's contexts/runners.
 *
 * The cache is built once at model load/validation time and attached to the
 * immutable `lp_loaded_package_t` owned by `litenpu_rt_model_t`. It stores:
 *   - the validated `litenpu_exec_plan_info_t` summary,
 *   - the decoded LCP2 CONSTANTS header,
 *   - decoded `lp_step_t[step_count]`, `lp_access_t[access_count]`, and
 *     `lp_op_record_t[step_count]` arrays.
 *
 * Warm execution reads immutable cached records directly instead of repeatedly
 * unpacking wire bytes, decoding constants headers, or re-validating steps.
 * Malformed packages (cache build validation failure) and allocation pressure
 * leave the cache detached; all existing wire decoders/validators remain the
 * deterministic fallback.
 *
 * Freestanding C99: no allocation, no POSIX/libc I/O, no mutable global state
 * (the model owns either a host-hook allocation or a static pool slot), and no
 * 64-bit `/` or `%` operations.
 */

#ifndef LITENPU_DRV_PLAN_CACHE_H
#define LITENPU_DRV_PLAN_CACHE_H

#include "litenpu_types.h"
#include "litenpu_plan.h"
#include "litenpu_plan_decode.h"
#include "litenpu_plan_loader.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Deterministic Frozen-Plan Summary ------------------------------------------------------------ */

/*
 * Structural/semantic summary derived mechanically from the frozen v6 plan.
 * `logical_ops`/`padded_ops` are deterministic operation-count estimates derived
 * from decoded OpRecord logical/padded dimensions (for example 2*M*N*K for
 * GEMM/CONV2D, M*N for elementwise/pooling, 3/4*rows*C for norms/softmax); they
 * are plan statistics, not hardware overlap or throughput claims.
 */
typedef struct {
    uint32_t total_layers;
    uint32_t hw_layers;
    /* Genuine operator CPU fallback: only `LP_STEP_COMPUTE_CPU` steps. */
    uint32_t cpu_fallback_layers;
    /* Layout/transform/sync-only mechanics carried by the frozen plan (COPY_STRIDED,
     * PAD_TAIL, TRANSPOSE, QUANTIZE, DEQUANTIZE, SYNC_RANGE). These execute via the
     * host CPU path in declared order but are not CPU operator fallback layers; they do
     * not trigger `LITENPU_FALLBACK_DISABLED` gating and still prevent pure-HW async. */
    uint32_t layout_layers;
    uint32_t hw_segments;
    uint64_t logical_ops;
    uint64_t padded_ops;
    bool     pure_hw_single_seg;
    uint32_t first_segment_offset_bytes;
    uint32_t first_segment_bytes;
} litenpu_exec_plan_info_t;

/* Decoded Plan Cache Block --------------------------------------------------------------------- */

/*
 * One model-owned cache allocation. Array pointers point inside the same block;
 * the block is immutable after `litenpu_plan_cache_attach()` returns.
 *
 * Static no-host profile placement: one `LITENPU_POOL_MODEL_PLAN_CACHE` slot
 * per model, default `LITENPU_POOL_MODEL_PLAN_CACHE_SLOT_BYTES` = 16384 B
 * (default pool backing = 2 x 16 KiB on bare-metal profile, 4 x 16 KiB on the
 * hosted default profile). Arrays are 8-byte aligned in one block: header
 * (~160 B) + `step_count * 56` + `access_count * 16` + `step_count * 128`
 * bytes; a 46-step/433-access transformer plan needs ~15.2 KiB and fits.
 * Hosted builds allocate the exact required block via `host_alloc` (typically
 * 1-16 KiB for small/medium plans). Plans larger than the static slot simply
 * fall back to wire decoding without failing model load.
 */
#define LITENPU_PLAN_CACHE_FLAG_WIDTH64_RELOC 0x1u

typedef struct litenpu_plan_cache {
    litenpu_exec_plan_info_t plan_info;
    lp_constants_header_t    constants_header;
    uint32_t                 step_count;
    uint32_t                 access_count;
    uint32_t                 cache_bytes;
    uint32_t                 flags;          /* LITENPU_PLAN_CACHE_FLAG_* */
    lp_step_t               *steps;
    lp_access_t             *accesses;
    lp_op_record_t          *op_records;
} litenpu_plan_cache_t;

/* Model-Owned Cache Lifecycle ------------------------------------------------------------------ */

struct litenpu_rt_model;

/*
 * Build and attach the immutable plan cache to `rt->loaded.plan_cache`.
 * Runs full step/OpRecord/GEMM validation once and copies decoded arrays.
 * Allocation is via `dev->hooks.host_alloc` when configured, otherwise via
 * the device's explicit static pool (`LITENPU_POOL_MODEL_PLAN_CACHE`).
 * Returns LITENPU_OK when the cache is attached, or a negative validation /
 * allocation status when it remains detached (callers keep the wire fallback
 * and do not fail model load because of optional cache results).
 */
int  litenpu_plan_cache_attach(struct litenpu_rt_model *rt);
void litenpu_plan_cache_release(struct litenpu_rt_model *rt);

/* Shared Full-Validation / Plan-Statistics Helpers --------------------------------------------- */

/*
 * Validate one decoded step + its OpRecord/GEMM payload (the canonical plan
 * validation used by both cache build and `litenpu_exec_inspect_plan` fallback).
 * `hdr` may carry an already-decoded LCP2 header to avoid re-decoding it per
 * step; NULL uses the standard decoder.
 */
int  litenpu_plan_validate_step_impl(
    const lp_loaded_package_t  *loaded,
    uint32_t                    step_index,
    const lp_step_t            *step,
    uint32_t                    templates_len,
    const lp_constants_header_t *hdr,
    lp_op_record_t             *op_record_out,
    bool                       *have_op_record_out);

/* Accumulate deterministic logical/padded operation statistics from one OpRecord. */
void litenpu_plan_accum_ops(
    const lp_op_record_t *rec,
    uint64_t             *logical_ops,
    uint64_t             *padded_ops);

/* Validate IM2COL prepass flag combination and report whether host prepass is needed. */
int  litenpu_exec_hw_prepass_needed(
    const lp_op_record_t *rec,
    bool                 *needed_out);

/* Optional test-only instrumentation counters (compiled out in production) --------------------- */

#ifdef LITENPU_TEST_PLAN_CACHE_COUNTERS
extern uint32_t litenpu_test_plan_wire_unpack_step_calls;
extern uint32_t litenpu_test_plan_wire_unpack_access_calls;
extern uint32_t litenpu_test_plan_decode_constants_calls;
extern uint32_t litenpu_test_plan_decode_op_record_calls;
extern uint32_t litenpu_test_plan_inspect_plan_calls;
#define LITENPU_TEST_PLAN_CACHE_INC(counter) \
    do { (counter) += 1u; } while (0)
#else
#define LITENPU_TEST_PLAN_CACHE_INC(counter) ((void)0)
#endif

#ifdef __cplusplus
}
#endif

#endif /* LITENPU_DRV_PLAN_CACHE_H */
