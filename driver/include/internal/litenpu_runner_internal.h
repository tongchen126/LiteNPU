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
} ltr_row_layout_t;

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

#ifdef __cplusplus
}
#endif

#endif /* LITENPU_DRV_RUNNER_INTERNAL_H */
