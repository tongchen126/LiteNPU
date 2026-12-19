/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Private cross-file helpers shared between `driver/common/litenpu_runner.c`
 * and its row-layout sibling module `driver/common/litenpu_runner_rows.c`.
 * Not part of the public driver API.
 */

#ifndef LITENPU_DRV_RUNNER_INTERNAL_H
#define LITENPU_DRV_RUNNER_INTERNAL_H

#include "litenpu_types.h"

#include "litenpu_plan.h"
#include "litenpu_runner.h"
#include "litenpu_runtime.h"
#include "litenpu_liveness.h"

#ifdef __cplusplus
extern "C" {
#endif

#define LITENPU_RUNNER_U32_MAX            ((uint32_t)UINT32_MAX)

typedef struct {
    uint32_t rows;
    uint32_t row_bytes;
    uint32_t row_stride_bytes;
    uint32_t span_bytes;
    uint8_t  layout_kind;
    uint8_t  dtype;
    bool     found;
    bool     resolved; /* Cached resolution completed (layout valid, including zero-size IO). */
} ltr_row_layout_t;

/*
 * Per-runner, model-immutable IO metadata cache entry. An input is either a
 * v6 channel-prepack input (using `prepack` geometry) or a row-layout input
 * (using `layout`); outputs always use `layout`. The union keeps the per-IO
 * cache footprint at 20 bytes.
 */
typedef union {
    ltr_row_layout_t layout;
    struct {
        uint32_t storage_bytes;
        uint32_t rows;
        uint32_t channels;
    } prepack;
} ltr_io_cache_t;

uint64_t ltr_udiv64(uint64_t num, uint64_t den);

/*
 * Per-runner cached session liveness/view evaluation. Builds the same result
 * as `litenpu_liveness_eval_model_io()` for the normalized `req`, but caches
 * plan and view results in the runner's per-context scratch-tail cache keyed
 * by model/templates, IO identity, view/info fields, BO incarnation and flags.
 */
bool litenpu_runner_liveness_cached(
    const litenpu_runner_t             *runner,
    uint8_t                             is_output,
    uint32_t                            io_idx,
    const litenpu_tensor_view_t        *view,
    const litenpu_io_info_t            *info,
    const litenpu_liveness_view_req_t  *req,
    litenpu_liveness_result_t          *lv_out);

/* Exact frozen-descriptor row-layout resolution for one runner IO binding. */
int ltr_resolve_row_layout(
    const litenpu_rt_model_t *rt,
    const litenpu_io_info_t  *info,
    uint8_t                   owner_class,
    ltr_row_layout_t         *out);

/* Cached resolver: fills `cache` on first valid use; warm hits avoid the full
 * sequential tensor-descriptor scan. Model/plan metadata is immutable for the
 * runner/model lifetime, so entries are never invalidated after fill. */
int ltr_resolve_row_layout_cached(
    const litenpu_rt_model_t *rt,
    const litenpu_io_info_t  *info,
    uint8_t                   owner_class,
    ltr_io_cache_t           *cache,
    ltr_row_layout_t         *out);

/* Cached v6 input prepack metadata (requires/prepack_kind, storage bytes,
 * logical rows/channels). Returns 0 on success, -1 on invalid package metadata
 * (matching the `litenpu_io_*` wrapper convention). */
int ltr_prepack_meta_cached(
    const litenpu_io_info_t *info,
    ltr_io_cache_t          *cache,
    bool                    *requires_out,
    uint32_t                *storage_bytes_out,
    uint32_t                *rows_out,
    uint32_t                *channels_out);

/*
 * Unified per-runner workspace scratch layout (single source of truth for the
 * runner cache / async header / async slots / slice BO / IO descriptor regions
 * and their alignment/bounds). Implemented in `litenpu_runner.c` and used by
 * the runner/context scratch sizing and layout checks.
 *
 * Offsets are relative to the supplied scratch base. For any supplied base
 * (including unaligned caller buffers), `base + cache_off`, `base + async_off`,
 * and the async subregions `base + {slots_off,slice_off,desc_off}` are all
 * 64-byte aligned in absolute memory; with an aligned base (or NULL sizing)
 * `cache_off == 0` and `async_off = align_up(cache_bytes, 64)`. `required_bytes`
 * is base-independent (cache + async + slack) and covers the maximum unaligned
 * leading alignment as well. `async_slot_cap == 0` computes the
 * cache-only/header-offset view; larger capacities require the full async
 * regions to fit the supplied capacity.
 */
typedef struct {
    size_t   scratch_bytes;      /* Input scratch capacity */
    size_t   total_bytes;        /* Bytes used from scratch base through descriptor end */
    size_t   required_bytes;     /* Canonical sizing request: cache + async + slack */
    size_t   cache_off;          /* Offset of `runner_io_cache_t` (base+cache_off 64B-aligned) */
    size_t   cache_bytes;        /* Capacity of cache region */
    size_t   async_off;          /* Offset of async header (base+async_off absolute-64B-aligned) */
    size_t   async_bytes;        /* Total bytes of async header+slot+slice+IO descriptor regions */
    size_t   header_bytes;       /* Capacity of async header region (64B-aligned) */
    size_t   slots_off;          /* Offset of async slot-state array (absolute-64B-aligned) */
    size_t   slots_bytes;        /* Capacity of async slot-state array */
    size_t   slot_stride;        /* Stride between async slot states (64B-aligned) */
    uint32_t slot_cap;           /* Number of async slots laid out */
    size_t   slice_off;          /* Offset of slice BO-view array (absolute-64B-aligned) */
    size_t   slice_bytes;        /* Capacity of slice BO-view array */
    size_t   desc_off;           /* Offset of async IO descriptor area (absolute-64B-aligned) */
    size_t   desc_bytes;         /* Capacity of async IO descriptor area */
    size_t   in_stride;          /* Aligned per-slot input descriptor stride */
    size_t   out_stride;         /* Aligned per-slot output descriptor stride */
} litenpu_runner_scratch_layout_t;

int litenpu_runner_scratch_layout_calc(
    const void                       *scratch_base,
    size_t                            scratch_bytes,
    uint32_t                          num_inputs,
    uint32_t                          num_outputs,
    uint32_t                          slot_count,
    uint32_t                          async_slot_cap,
    litenpu_runner_scratch_layout_t  *out);

/* Internal immutable metadata / cached prepack accessors used by session IO. */
const litenpu_io_info_t *ltr_runner_input_info(
    const litenpu_runner_t *runner,
    uint32_t                idx);

const litenpu_io_info_t *ltr_runner_output_info(
    const litenpu_runner_t *runner,
    uint32_t                idx);

int ltr_runner_input_prepack_meta(
    litenpu_runner_t *runner,
    uint32_t          idx,
    bool             *requires_out,
    uint32_t         *storage_bytes_out,
    uint32_t         *rows_out,
    uint32_t         *channels_out);

/* Byte span of the resolved rows (full physical row-padded span when requested). */
int ltr_row_span_bytes(
    const ltr_row_layout_t *layout,
    bool                    full_physical,
    uint64_t               *span_out);

int ltr_copy_input_rows(
    const ltr_row_layout_t *layout,
    const uint8_t          *src,
    uint8_t                *dst,
    uint8_t                 pad_byte,
    uint64_t               *written_bytes_out);

int ltr_copy_output_logical(
    const ltr_row_layout_t *layout,
    const uint8_t          *src,
    uint8_t                *dst);

/* Fused session input prepack: apply the logical view descriptor directly
 * into the runner workspace destination using approved layout primitives. */
int ltr_prepack_input_apply(
    const litenpu_runner_prepack_binding_t *binding,
    const litenpu_io_info_t                *info,
    uint32_t                                rows,
    uint32_t                                channels,
    const uint8_t                          *src_base,
    uint8_t                                *dst);

#ifdef __cplusplus
}
#endif

#endif /* LITENPU_DRV_RUNNER_INTERNAL_H */
