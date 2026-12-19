/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Owner-private IO staging/bound-IO layout/state for `driver/common/litenpu_exec_io.c`.
 * Included only by the IO owner translation unit.
 */

#ifndef LITENPU_DRV_EXEC_IO_INTERNAL_H
#define LITENPU_DRV_EXEC_IO_INTERNAL_H

#include "litenpu_types.h"
#include "litenpu_session.h"
#include "litenpu_context.h"

struct sess_shape_cache_entry;

#ifndef LITENPU_SESSION_MAX_STATIC_IO
#define LITENPU_SESSION_MAX_STATIC_IO 16u
#endif
#define LITENPU_SESSION_PREPACK_FUSE_MAX_IO 32u
#define LITENPU_SESSION_DYN_IO_ALIGN   16u
#ifndef LITENPU_CONTEXT_MAX_STATIC_IO
#define LITENPU_CONTEXT_MAX_STATIC_IO 16u
#endif
#define LITENPU_CTX_IO_ALLOC_ALIGN      16u

struct sess_io_res {
    litenpu_tensor_view_t     view;
    struct sess_shape_cache_entry *cache_entry;
    void                     *staging_host;
    size_t                    staging_bytes;
    bool                      staging_owned;
    bool                      staging_reuse;
    litenpu_bo_t             *ext_bo;
    bool                      ext_bo_owned;
    litenpu_bo_t             *subview_bo;
    bool                      is_contiguous;
    bool                      needs_quant;
    uint8_t                   layout_xform;
    uint32_t                  elem_count;
    uint32_t                  elem_bytes;
    uint64_t                  view_span_bytes;
};

/* Per-async-slot IO tracking lists are owned here; async slots only refer to
 * them by slot index through narrow IO APIs. */
typedef struct {
    sess_io_res_t *ins;
    sess_io_res_t *outs;
    uint32_t       num_in;
    uint32_t       num_out;
    sess_io_res_t  static_ins[LITENPU_SESSION_MAX_STATIC_IO];
    sess_io_res_t  static_outs[LITENPU_SESSION_MAX_STATIC_IO];
} litenpu_exec_io_slot_tracking_t;

/* Context bound-IO storage (lives in the context block trailing storage). */
typedef struct {
    litenpu_tensor_view_t *in_views;
    litenpu_tensor_view_t *out_views;
    uint8_t               *in_bound;
    uint8_t               *out_bound;
    uint32_t               in_bound_count;
    uint32_t               out_bound_count;
    litenpu_tensor_view_t  static_in_views[LITENPU_CONTEXT_MAX_STATIC_IO];
    litenpu_tensor_view_t  static_out_views[LITENPU_CONTEXT_MAX_STATIC_IO];
    uint8_t                static_in_bound[LITENPU_CONTEXT_MAX_STATIC_IO];
    uint8_t                static_out_bound[LITENPU_CONTEXT_MAX_STATIC_IO];
} litenpu_exec_io_ctx_state_t;

struct litenpu_exec_io_state {
    litenpu_runner_in_t             *dyn_run_ins;
    litenpu_runner_out_t            *dyn_run_outs;
    uint32_t                         dyn_io_cap;
    uint32_t                         reserved0;
    void                            *reusable_staging;
    size_t                           reusable_staging_bytes;
    litenpu_exec_io_slot_tracking_t *async_tracking;
    uint32_t                         async_tracking_cap;
    uint32_t                         reserved1;
    litenpu_exec_io_ctx_state_t     *ctx_io;
};

#endif /* LITENPU_DRV_EXEC_IO_INTERNAL_H */
