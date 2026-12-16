/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Freestanding C99 L3 v6 package Runner metadata/introspection surface.
 *
 * Phase 4 loads/validates v6-only packages through the RT1 loader
 * (`lp_pkg_load_and_validate` + `lp_pkg_check_admission`) and exposes v6-derived
 * model/IO metadata. Production v6 plan execution/context/BO ownership/scheduling
 * belongs to Phase 5; execution entry points return `LITENPU_ERR_UNSUPPORTED_OP`
 * deterministically until then.
 */

#ifndef LITENPU_DRV_RUNNER_H
#define LITENPU_DRV_RUNNER_H

#include "litenpu_types.h"

#include "litenpu_cmd_builder.h"
#include "litenpu_driver.h"
#include "litenpu_hw_regs.h"
#include "litenpu_scheduler.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Runner Fallback Policy, Configuration, I/O Metadata & Stats Types ---------------------------- */

typedef enum {
    LITENPU_FALLBACK_AUTO_CPU  = 0, /* Baremetal default: dynamically fall back to CPU per layer */
    LITENPU_FALLBACK_DISABLED  = 1, /* Linux EP/Delegate default: reject any non-HW layer at init */
    LITENPU_FALLBACK_FORCE_CPU = 2  /* Diagnostic: execute every layer on CPU */
} litenpu_fallback_policy_t;

typedef struct {
    litenpu_fallback_policy_t fallback_policy;
    uint32_t                  preferred_core;     /* LITENPU_CORE_ANY or 0..num_cores-1 */
    uint32_t                  timeout_ms;         /* Default 5000 */
    bool                      enable_hw_baking;   /* Default true: emit reusable HW CommandGraphs */
    void                     *static_arena_buf;   /* Optional static host/DDR scratch */
    size_t                    static_arena_bytes;
    litenpu_hw_tile_desc_t   *static_desc_buf;    /* Optional static desc buffer for CmdBuilder */
    uint32_t                  static_desc_cap;
} litenpu_runner_cfg_t;

typedef struct {
    uint8_t  direction;         /* LITENPU_IO_DIR_INPUT / OUTPUT / STATE_INOUT */
    uint8_t  dtype;
    int8_t   zp;
    uint8_t  ndim;
    uint32_t arena_offset;
    uint32_t byte_size;
    uint32_t row_stride_bytes;
    float    scale;
    uint32_t shape[4];
    char     name[25];
    uint8_t  layout;            /* LITENPU_IO_LAYOUT_RAW / NCHW / NCL */
    uint8_t  prepack_kind;      /* LITENPU_IO_PREPACK_* (v6 V6IoRecord prepack metadata) */
    uint8_t  prepack_pad_value; /* Raw trailing-channel fill byte */
} litenpu_io_info_t;

LITENPU_STATIC_ASSERT(sizeof(litenpu_io_info_t) == 64u, io_info_must_be_64_bytes);

/* IO Info Prepack / Storage Geometry Helpers --------------------------------------------------- */

static inline bool litenpu_io_requires_prepack(const litenpu_io_info_t *info)
{
    return (info != 0) && (info->prepack_kind != (uint8_t)LITENPU_IO_PREPACK_NONE);
}

static inline uint32_t litenpu_io_logical_channels(const litenpu_io_info_t *info)
{
    if (info == 0 || info->ndim == 0u || info->ndim > 4u) {
        return 0u;
    }
    if ((info->layout == (uint8_t)LITENPU_IO_LAYOUT_NCHW ||
         info->layout == (uint8_t)LITENPU_IO_LAYOUT_NCL) && info->ndim >= 2u) {
        return info->shape[1];
    }
    return info->shape[(uint32_t)info->ndim - 1u];
}

static inline int litenpu_io_logical_rows(const litenpu_io_info_t *info, uint32_t *rows_out)
{
    uint64_t rows = 1ULL;
    uint32_t i;
    if (info == 0 || rows_out == 0 || info->ndim == 0u || info->ndim > 4u) {
        return -1;
    }
    if (info->layout == (uint8_t)LITENPU_IO_LAYOUT_NCHW && info->ndim >= 4u) {
        rows = (uint64_t)info->shape[0] * (uint64_t)info->shape[2] * (uint64_t)info->shape[3];
    } else if (info->layout == (uint8_t)LITENPU_IO_LAYOUT_NCHW && info->ndim == 3u) {
        rows = (uint64_t)info->shape[0] * (uint64_t)info->shape[2];
    } else if (info->layout == (uint8_t)LITENPU_IO_LAYOUT_NCL && info->ndim >= 3u) {
        rows = (uint64_t)info->shape[0] * (uint64_t)info->shape[2];
    } else {
        uint32_t ch = litenpu_io_logical_channels(info);
        if (ch == 0u) {
            return -1;
        }
        for (i = 0u; i < (uint32_t)info->ndim; ++i) {
            rows *= (uint64_t)info->shape[i];
        }
        if ((rows % (uint64_t)ch) != 0ULL) {
            return -1;
        }
        rows /= (uint64_t)ch;
    }
    if (rows == 0ULL || rows > 0xFFFFFFFFULL) {
        return -1;
    }
    *rows_out = (uint32_t)rows;
    return 0;
}

/* Return 0 on success and write internal storage bytes to `out_bytes`. */
static inline int litenpu_io_storage_bytes(const litenpu_io_info_t *info, uint32_t *out_bytes)
{
    uint32_t rows = 0u;
    uint32_t ch;
    uint32_t elem;
    uint64_t storage;
    uint64_t logical;
    if (info == 0 || out_bytes == 0) {
        return -1;
    }
    if (!litenpu_io_requires_prepack(info)) {
        *out_bytes = info->byte_size;
        return 0;
    }
    if (info->prepack_kind != (uint8_t)LITENPU_IO_PREPACK_CH_PAD_NHWC) {
        return -1;
    }
    if (info->dtype != (uint8_t)LITENPU_DTYPE_INT8 &&
        info->dtype != (uint8_t)LITENPU_DTYPE_UINT8) {
        return -1;
    }
    elem = litenpu_io_dtype_bytes(info->dtype);
    if (elem != 1u) {
        return -1;
    }
    if (litenpu_io_logical_rows(info, &rows) != 0) {
        return -1;
    }
    ch = litenpu_io_logical_channels(info);
    if (ch == 0u || info->row_stride_bytes < (ch * elem) || rows == 0u) {
        return -1;
    }
    logical = (uint64_t)rows * (uint64_t)ch * (uint64_t)elem;
    if ((uint64_t)info->byte_size != logical) {
        return -1;
    }
    storage = (uint64_t)rows * (uint64_t)info->row_stride_bytes;
    if (storage > 0xFFFFFFFFULL) {
        return -1;
    }
    *out_bytes = (uint32_t)storage;
    return 0;
}

typedef struct {
    const void   *data;
    /* v6 V6IoRecord prepack input bindings accept either the logical external byte_size or the
     * internal storage_bytes (caller already prepacked rows). Phase 5 production execution
     * implements the prepack/zero-copy path; Phase 4 returns UNSUPPORTED_OP on execution. */
    uint32_t      byte_size;
    litenpu_bo_t *bo_opt; /* Optional zero-copy BO; if non-NULL & aligned, used directly */
} litenpu_runner_in_t;

typedef struct {
    void         *data;
    uint32_t      byte_size;
    litenpu_bo_t *bo_opt;
} litenpu_runner_out_t;

typedef struct {
    uint64_t elapsed_us;
    uint64_t hw_cycles;
    uint64_t stall_cycles;
    uint64_t logical_ops;
    uint64_t padded_ops;
    uint32_t total_layers;
    uint32_t hw_layers;
    uint32_t cpu_fallback_layers;
    uint32_t gops_x100;
} litenpu_run_stats_t;

#ifndef LITENPU_RUNNER_T_DEFINED
#define LITENPU_RUNNER_T_DEFINED
typedef struct litenpu_runner litenpu_runner_t;
#endif

typedef litenpu_op_t litenpu_op_type_t;

#define LITENPU_RUNNER_MAX_ARENA_SLOTS      8u
#define LITENPU_RUNNER_FLAG_DMA_COHERENT_IO (1u << 0)
#define LITENPU_BATCH_FLAG_DMA_COHERENT_IO  LITENPU_RUNNER_FLAG_DMA_COHERENT_IO
#define LITENPU_BATCH_FLAG_SPREAD           (1u << 1)
#define LITENPU_BATCH_FLAG_GROUP_WAIT       (1u << 2)

typedef struct {
    uint32_t        slot_idx;
    uint32_t        core_id;
    uint64_t        t0_us;
    litenpu_fence_t fence;
    bool            active;
    bool            sync_direct_out;
    litenpu_bo_t   *direct_out_bo;
    void           *direct_out_data;
    uint32_t        direct_out_bytes;
    uint32_t        out_copy_mask;
    litenpu_cmd_graph_t    *prepared_graph;
    litenpu_binding_table_t prepared_bindings;
} litenpu_runner_async_t;

/* Runner Lifecycle, Introspection, Execution & Hardware Feasibility APIs ----------------------- */

void     litenpu_runner_cfg_init_default(litenpu_runner_cfg_t *cfg);
size_t   litenpu_runner_struct_size(void);
uint32_t litenpu_runner_crc32(const uint8_t *data, size_t len);

int      litenpu_runner_create(
    litenpu_device_t           *dev,
    const void                 *pkg_blob,
    size_t                      pkg_bytes,
    const litenpu_runner_cfg_t *cfg,
    litenpu_runner_t          **runner_out);

void     litenpu_runner_destroy(litenpu_runner_t *runner);

uint32_t litenpu_runner_num_inputs(const litenpu_runner_t *runner);
uint32_t litenpu_runner_num_outputs(const litenpu_runner_t *runner);

int      litenpu_runner_get_input_info(
    const litenpu_runner_t *runner,
    uint32_t                idx,
    litenpu_io_info_t      *out);

int      litenpu_runner_get_output_info(
    const litenpu_runner_t *runner,
    uint32_t                idx,
    litenpu_io_info_t      *out);

int      litenpu_runner_get_pkg_summary(
    const litenpu_runner_t *runner,
    uint32_t               *num_layers_out,
    uint32_t               *hw_layers_out,
    uint32_t               *cpu_layers_out,
    uint32_t               *arena_bytes_out);

int      litenpu_runner_run_multi(
    litenpu_runner_t          *runner,
    const litenpu_runner_in_t *inputs,
    uint32_t                   num_inputs,
    litenpu_runner_out_t      *outputs,
    uint32_t                   num_outputs,
    litenpu_run_stats_t       *stats_out);

int      litenpu_runner_run(
    litenpu_runner_t    *runner,
    const void          *in_data,
    size_t               in_bytes,
    void                *out_data,
    size_t               out_bytes,
    litenpu_run_stats_t *stats_out);

uint32_t litenpu_runner_num_arena_slots(const litenpu_runner_t *runner);
bool     litenpu_runner_is_pure_hw_single_seg(const litenpu_runner_t *runner);

/* v6 V6IoRecord input-prepack row copy helper (`rows` logical rows -> padded `row_stride` rows). */
void     litenpu_drv_prepack_rows_u8(
    const uint8_t *src,
    uint8_t       *dst,
    uint32_t       rows,
    uint32_t       logical_ch,
    uint32_t       row_stride,
    uint8_t        pad_value);

int      litenpu_runner_prepare_async(
    litenpu_runner_t          *runner,
    uint32_t                   slot_idx,
    const litenpu_runner_in_t *inputs,
    uint32_t                   num_inputs,
    litenpu_runner_out_t      *outputs,
    uint32_t                   num_outputs,
    uint32_t                   flags,
    litenpu_runner_async_t    *req_out);

int      litenpu_runner_finish_async(
    litenpu_runner_t       *runner,
    litenpu_runner_async_t *req,
    uint64_t                hw_cyc,
    uint64_t                stl_cyc,
    litenpu_run_stats_t    *stats_out);

int      litenpu_runner_submit_async(
    litenpu_runner_t          *runner,
    uint32_t                   slot_idx,
    const litenpu_runner_in_t *inputs,
    uint32_t                   num_inputs,
    litenpu_runner_out_t      *outputs,
    uint32_t                   num_outputs,
    uint32_t                   flags,
    litenpu_runner_async_t    *req_out);

int      litenpu_runner_poll_async(
    litenpu_runner_t       *runner,
    litenpu_runner_async_t *req);

int      litenpu_runner_wait_async(
    litenpu_runner_t       *runner,
    litenpu_runner_async_t *req,
    litenpu_run_stats_t    *stats_out);

int      litenpu_runner_run_batch_bo(
    litenpu_runner_t    *runner,
    litenpu_bo_t        *in_bo,
    uint32_t             in_frame_stride,
    litenpu_bo_t        *out_bo,
    uint32_t             out_frame_stride,
    uint32_t             batch_size,
    uint32_t             flags,
    litenpu_run_stats_t *stats_out);

bool     litenpu_can_accel_op(
    litenpu_device_t *dev,
    litenpu_op_type_t op_type,
    uint8_t           in_dtype,
    uint8_t           w_dtype,
    uint8_t           out_dtype,
    bool              asym_w_zp,
    bool              fused_lut,
    uint32_t          in_c,
    uint32_t          kh,
    uint32_t          kw,
    uint32_t          sh,
    uint32_t          sw);

#ifdef __cplusplus
}
#endif

#endif /* LITENPU_DRV_RUNNER_H */
