/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * L4 Baremetal / Linux Session, Immutable Model, Framework Tensor View Binding,
 * Shape-Keyed Cache, and 3-Function ExecuTorch/Runtime Delegate C API.
 */

#ifndef LITENPU_DRV_SESSION_H
#define LITENPU_DRV_SESSION_H

#include "litenpu_types.h"

#include "litenpu_driver.h"
#include "litenpu_hw_regs.h"
#include "litenpu_plan.h"
#include "litenpu_runner.h"
#include "litenpu_context.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Constants & Limits --------------------------------------------------------------------------- */

#define LITENPU_TENSOR_MAX_DIMS      6u
#define LITENPU_SESSION_SHAPE_CACHE  8u
#define LITENPU_SESSION_ERR_CAP      256u

/* Immutable Model Handle (`litenpu_model_t`) & Configuration ----------------------------------- */

#ifndef LITENPU_MODEL_T_DEFINED
#define LITENPU_MODEL_T_DEFINED
typedef struct litenpu_model litenpu_model_t;
#endif

typedef struct {
    litenpu_fallback_policy_t fallback_policy;
    uint32_t                  preferred_core;
    uint32_t                  timeout_ms;
    bool                      enable_hw_baking;
    bool                      copy_pkg_blob;
} litenpu_model_cfg_t;

typedef struct {
    uint32_t num_layers;
    uint32_t required_features;
    uint64_t total_arena_bytes;
    uint64_t onchip_arena_bytes;
    uint32_t num_inputs;
    uint32_t num_outputs;
} litenpu_model_info_t;

LITENPU_API void        litenpu_load_diag_init(litenpu_load_diag_t *diag);
LITENPU_API const char *litenpu_load_diag_cause_name(litenpu_load_diag_cause_t cause);
LITENPU_API void litenpu_model_cfg_init_default(litenpu_model_cfg_t *cfg);

LITENPU_API int  litenpu_model_load_buffer(
    litenpu_device_t          *dev,
    const void                *pkg_blob,
    size_t                     pkg_bytes,
    const litenpu_model_cfg_t *cfg,
    litenpu_model_t          **model_out);

LITENPU_API int  litenpu_model_load_buffer_ex(
    litenpu_device_t          *dev,
    const void                *pkg_blob,
    size_t                     pkg_bytes,
    const litenpu_model_cfg_t *cfg,
    litenpu_model_t          **model_out,
    litenpu_load_diag_t       *diag_out);

LITENPU_API int  litenpu_model_load_buffer_shared(
    litenpu_device_t          *dev,
    const void                *pkg_blob,
    size_t                     pkg_bytes,
    const litenpu_model_cfg_t *cfg,
    const litenpu_model_t     *shared_weights_donor,
    litenpu_model_t          **model_out,
    litenpu_load_diag_t       *diag_out);

#ifndef LITENPU_FREESTANDING
LITENPU_API int  litenpu_model_load_file(
    litenpu_device_t          *dev,
    const char                *path,
    const litenpu_model_cfg_t *cfg,
    litenpu_model_t          **model_out);
#endif

LITENPU_API void litenpu_model_destroy(litenpu_model_t *model);

LITENPU_API uint32_t litenpu_model_num_inputs(const litenpu_model_t *model);
LITENPU_API uint32_t litenpu_model_num_outputs(const litenpu_model_t *model);

LITENPU_API int  litenpu_model_get_input_info(
    const litenpu_model_t *model,
    uint32_t               idx,
    litenpu_io_info_t     *info_out);

LITENPU_API int  litenpu_model_get_output_info(
    const litenpu_model_t *model,
    uint32_t               idx,
    litenpu_io_info_t     *info_out);

LITENPU_API int  litenpu_model_get_info(
    const litenpu_model_t *model,
    litenpu_model_info_t  *info_out);

LITENPU_API int  litenpu_model_get_load_diag(
    const litenpu_model_t *model,
    litenpu_load_diag_t   *diag_out);

litenpu_device_t *litenpu_model_get_device(const litenpu_model_t *model);
int  litenpu_model_get_cfg(
    const litenpu_model_t *model,
    litenpu_model_cfg_t   *cfg_out);
int  litenpu_model_attach_child(litenpu_model_t *model);
void litenpu_model_release_child(litenpu_model_t *model);

/* Per-Thread Execution Session (`litenpu_session_t`) & Configuration ----------------------------- */

struct litenpu_exec_core;
#ifndef LITENPU_EXEC_CORE_T_DEFINED
#define LITENPU_EXEC_CORE_T_DEFINED
typedef struct litenpu_exec_core litenpu_exec_core_t;
#endif

#ifndef LITENPU_SESSION_T_DEFINED
#define LITENPU_SESSION_T_DEFINED
typedef struct litenpu_session litenpu_session_t;
#endif

/* Session public handle: shared execution core ownership + allocation bookkeeping only. */
struct litenpu_session {
    litenpu_exec_core_t *core;
    bool                 owns_heap_struct;
    int32_t              static_slot;
};

typedef struct {
    bool                      override_runner_cfg;
    litenpu_fallback_policy_t fallback_policy;
    uint32_t                  preferred_core;
    uint32_t                  timeout_ms;
    bool                      enable_hw_baking;
    bool                      thread_safe;
    bool                      enable_shape_cache;
    void                     *static_arena_buf;
    size_t                    static_arena_bytes;
    litenpu_hw_tile_desc_t   *static_desc_buf;
    uint32_t                  static_desc_cap;
    void                     *static_staging_buf;
    size_t                    static_staging_bytes;
} litenpu_session_cfg_t;

LITENPU_API void litenpu_session_cfg_init_default(litenpu_session_cfg_t *cfg);

LITENPU_API int  litenpu_session_create(
    const litenpu_model_t       *model,
    const litenpu_session_cfg_t *cfg,
    litenpu_session_t          **sess_out);

LITENPU_API void litenpu_session_destroy(litenpu_session_t *sess);

LITENPU_API const char *litenpu_session_last_error(const litenpu_session_t *sess);

/* Framework Tensor Binding (`litenpu_tensor_view_t`) --------------------------------------------- */

typedef struct {
    void              *data;
    litenpu_dev_addr_t phys_addr;       /* `LITENPU_DEV_ADDR_INVALID` if unknown */
    litenpu_bo_t      *bo;              /* Optional Device Buffer Object (`NULL` if unused) */
    uint64_t           bo_offset;       /* Byte offset inside `bo` (must be 64B-aligned) */
    uint8_t            dtype;           /* `litenpu_dtype_t` */
    uint8_t            layout;          /* `LITENPU_IO_LAYOUT_*` (default `LITENPU_IO_LAYOUT_RAW`) */
    uint32_t           ndim;            /* `1 .. LITENPU_TENSOR_MAX_DIMS` */
    int64_t            shape[6];
    int64_t            byte_strides[6]; /* All zeros = dense C-contiguous */
    float              scale;           /* `<= 0.0f` = inherit model IO binding scale */
    int32_t            zero_point;      /* Used with `scale > 0.0f` for boundary FP32 quant/dequant */
} litenpu_tensor_view_t;

/*
 * Normalized user-view analysis metadata produced by the execution core user
 * tensor boundary (`litenpu_exec_io.c`, the sole user tensor <-> canonical
 * descriptor boundary). Consumers such as the liveness analyzer and context
 * validation use this normalized record instead of inspecting raw
 * `litenpu_tensor_view_t` layout/dtype/stride fields.
 */
typedef struct {
    uint8_t  view_dtype;
    uint8_t  info_dtype;
    uint8_t  view_layout;
    uint8_t  info_layout;
    uint8_t  layout_xform;
    bool     dtype_matches_info;
    bool     fp32_boundary_quant;
    bool     needs_quant;
    bool     packed4;
    bool     is_contiguous;
    bool     phys_addr_valid;
    bool     has_bo;
    uint32_t elem_count;
    uint32_t elem_bytes;
    uint32_t model_byte_size;
    uint64_t bo_offset;
    uint64_t phys_addr;
    uint64_t view_span_bytes;
} litenpu_session_view_info_t;

static inline void litenpu_tensor_view_init(litenpu_tensor_view_t *view)
{
    uint32_t i;
    if (view == NULL) {
        return;
    }
    view->data       = NULL;
    view->phys_addr  = LITENPU_DEV_ADDR_INVALID;
    view->bo         = NULL;
    view->bo_offset  = 0ULL;
    view->dtype      = (uint8_t)LITENPU_DTYPE_INT8;
    view->layout     = (uint8_t)LITENPU_IO_LAYOUT_RAW;
    view->ndim       = 0u;
    view->scale      = 0.0f;
    view->zero_point = 0;
    for (i = 0u; i < LITENPU_TENSOR_MAX_DIMS; ++i) {
        view->shape[i]        = 0;
        view->byte_strides[i] = 0;
    }
}

typedef struct {
    uint64_t handle_id;
    uint64_t reserved[3];
} litenpu_async_handle_t;

typedef struct {
    const litenpu_tensor_view_t *inputs;
    uint32_t                     num_in;
    litenpu_tensor_view_t       *outputs;
    uint32_t                     num_out;
} litenpu_batch_item_t;

#ifndef LITENPU_BATCH_ITEM_EXT_T_DEFINED
#define LITENPU_BATCH_ITEM_EXT_T_DEFINED
typedef enum {
    LITENPU_BATCH_EXT_FLAG_OVERRIDE_CONST = (1u << 0),
    LITENPU_BATCH_EXT_FLAG_OVERRIDE_EPI   = (1u << 1)
} litenpu_batch_item_ext_flag_t;

typedef struct {
    litenpu_batch_item_t  base;            /* Standard per-item IO bindings (in/out) */
    litenpu_bo_t         *const_bo;        /* Optional override WEIGHTS/CONST BO (NULL = model default) */
    uint64_t              const_bo_offset; /* Byte offset inside const_bo (must be 64B aligned) */
    litenpu_bo_t         *epi_bo;          /* Optional override EPILOGUE BO (NULL = model default) */
    uint64_t              epi_bo_offset;   /* Byte offset inside epi_bo (must be 64B aligned) */
    uint32_t              flags;           /* Bitmask of litenpu_batch_item_ext_flag_t */
    uint32_t              reserved0;
} litenpu_batch_item_ext_t;
#endif

#ifndef LITENPU_PARALLEL_ITEM_T_DEFINED
#define LITENPU_PARALLEL_ITEM_T_DEFINED
typedef struct {
    litenpu_context_t           *ctx;
    const litenpu_tensor_view_t *inputs;
    uint32_t                     num_in;
    litenpu_tensor_view_t       *outputs;
    uint32_t                     num_out;
} litenpu_parallel_item_t;
#endif

LITENPU_API int litenpu_session_run(
    litenpu_session_t           *sess,
    const litenpu_tensor_view_t *inputs,
    uint32_t                     num_in,
    litenpu_tensor_view_t       *outputs,
    uint32_t                     num_out,
    litenpu_run_stats_t         *stats_out);

LITENPU_API int litenpu_session_run_async(
    litenpu_session_t           *sess,
    const litenpu_tensor_view_t *inputs,
    uint32_t                     num_in,
    litenpu_tensor_view_t       *outputs,
    uint32_t                     num_out,
    litenpu_async_handle_t      *handle_out);

LITENPU_API int litenpu_session_poll(
    litenpu_session_t      *sess,
    litenpu_async_handle_t  handle);

LITENPU_API int litenpu_session_wait(
    litenpu_session_t      *sess,
    litenpu_async_handle_t  handle,
    uint32_t                timeout_ms,
    litenpu_run_stats_t    *stats_out);

LITENPU_API int litenpu_session_run_batch(
    litenpu_session_t          *sess,
    const litenpu_batch_item_t *items,
    uint32_t                    num_items,
    uint32_t                    flags,
    litenpu_run_stats_t        *stats_out);

/* Internal User-View Boundary Helpers (implemented in `litenpu_exec_io.c`) ----------------------- */

void litenpu_session_describe_io_view(
    const litenpu_io_info_t     *info,
    const litenpu_tensor_view_t *view,
    litenpu_session_view_info_t *info_out);
int  litenpu_session_analyze_io_view(
    const litenpu_io_info_t     *info,
    const litenpu_tensor_view_t *view,
    litenpu_session_view_info_t *analysis_out,
    const char                 **err_msg_out);
int  litenpu_session_validate_io_view(
    const litenpu_io_info_t     *info,
    const litenpu_tensor_view_t *view,
    const char                 **err_msg_out);
int  litenpu_session_cancel_async(
    litenpu_session_t      *sess,
    litenpu_async_handle_t  handle);

/* Execution Context API Internal Declarations -------------------------------------------------- */

LITENPU_API int litenpu_context_bind_io(
    litenpu_context_t           *ctx,
    const char                  *name,
    const litenpu_tensor_view_t *view);
LITENPU_API int litenpu_context_run(
    litenpu_context_t           *ctx,
    const litenpu_tensor_view_t *inputs,
    uint32_t                     num_in,
    litenpu_tensor_view_t       *outputs,
    uint32_t                     num_out,
    litenpu_run_stats_t         *stats_out);
LITENPU_API int litenpu_context_run_async(
    litenpu_context_t           *ctx,
    const litenpu_tensor_view_t *inputs,
    uint32_t                     num_in,
    litenpu_tensor_view_t       *outputs,
    uint32_t                     num_out,
    litenpu_async_handle_t      *handle_out);
LITENPU_API int litenpu_context_poll(
    litenpu_context_t     *ctx,
    litenpu_async_handle_t handle);
LITENPU_API int litenpu_context_wait(
    litenpu_context_t     *ctx,
    litenpu_async_handle_t handle,
    uint32_t               timeout_ms,
    litenpu_run_stats_t   *stats_out);
LITENPU_API int litenpu_context_cancel(
    litenpu_context_t     *ctx,
    litenpu_async_handle_t handle);
LITENPU_API int litenpu_context_run_batch(
    litenpu_context_t          *ctx,
    const litenpu_batch_item_t *items,
    uint32_t                    num_items,
    uint32_t                    flags,
    litenpu_run_stats_t        *stats_out);
LITENPU_API void litenpu_batch_item_ext_init_default(
    litenpu_batch_item_ext_t   *item);
LITENPU_API int litenpu_context_run_batch_ext(
    litenpu_context_t              *ctx,
    const litenpu_batch_item_ext_t *items,
    uint32_t                        num_items,
    litenpu_run_stats_t            *stats_out);
LITENPU_API int litenpu_run_parallel_group(
    const litenpu_parallel_item_t *items,
    uint32_t                       num_items,
    uint32_t                       flags,
    litenpu_run_stats_t           *stats_out);
LITENPU_API const char *litenpu_context_last_error(const litenpu_context_t *ctx);

/* Baremetal Batch Convenience API -------------------------------------------------------------- */

int litenpu_bm_model_run_batch(
    litenpu_session_t   *sess,
    const void          *batch_in,
    uint32_t             batch_size,
    uint32_t             sample_in_bytes,
    void                *batch_out,
    uint32_t             sample_out_bytes,
    litenpu_run_stats_t *stats_out);

/* ExecuTorch-Ready 3-Function C Delegate API (`litenpu_delegate_t`) ---------------------------- */

typedef struct litenpu_delegate litenpu_delegate_t;

LITENPU_API int  litenpu_delegate_init(
    const char                *device_uri,
    const void                *blob,
    size_t                     blob_bytes,
    const litenpu_model_cfg_t *cfg,
    litenpu_delegate_t       **out);

LITENPU_API int  litenpu_delegate_execute(
    litenpu_delegate_t          *dlg,
    const litenpu_tensor_view_t *inputs,
    uint32_t                     num_in,
    litenpu_tensor_view_t       *outputs,
    uint32_t                     num_out,
    litenpu_run_stats_t         *stats_out);

LITENPU_API void litenpu_delegate_destroy(litenpu_delegate_t *dlg);

LITENPU_API const char *litenpu_delegate_last_error(const litenpu_delegate_t *dlg);
LITENPU_API uint32_t    litenpu_delegate_num_inputs(const litenpu_delegate_t *dlg);
LITENPU_API uint32_t    litenpu_delegate_num_outputs(const litenpu_delegate_t *dlg);

#ifdef __cplusplus
}
#endif

#endif /* LITENPU_DRV_SESSION_H */
