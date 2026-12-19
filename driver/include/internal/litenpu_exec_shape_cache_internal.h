/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Owner-private shape-cache layout/state for `driver/common/litenpu_exec_shape_cache.c`.
 * Included only by the shape-cache owner translation unit.
 */

#ifndef LITENPU_DRV_EXEC_SHAPE_CACHE_INTERNAL_H
#define LITENPU_DRV_EXEC_SHAPE_CACHE_INTERNAL_H

#include "litenpu_types.h"
#include "litenpu_bo.h"
#include "litenpu_session.h"

struct sess_shape_cache_entry {
    bool                 valid;
    uint8_t              is_output;
    uint8_t              io_idx;
    uint8_t              dtype;
    uint8_t              layout;
    uint8_t              layout_xform;
    uint8_t              info_dtype;
    uint8_t              info_layout;
    uint8_t              prepack_kind;
    uint32_t             ndim;
    int64_t              shape[LITENPU_TENSOR_MAX_DIMS];
    int64_t              byte_strides[LITENPU_TENSOR_MAX_DIMS];
    bool                 is_contiguous;
    bool                 needs_quant;
    bool                 prepack_storage; /* Native prepacked-storage RAW BO view. */
    uint32_t             elem_count;
    uint32_t             elem_bytes;
    uint32_t             model_bytes;
    uint64_t             view_span_bytes;
    void                *staging_host;
    size_t               staging_bytes;
    bool                 staging_is_static;
    litenpu_bo_t        *ext_bo;
    litenpu_dev_addr_t   ext_bo_phys;
    void                *ext_bo_host;
    uint32_t             pin_count;
    uint64_t             last_used_seq;
};

struct litenpu_exec_shape_cache_state {
    struct sess_shape_cache_entry entries[LITENPU_SESSION_SHAPE_CACHE];
    uint64_t cache_use_seq;
};

#endif /* LITENPU_DRV_EXEC_SHAPE_CACHE_INTERNAL_H */
