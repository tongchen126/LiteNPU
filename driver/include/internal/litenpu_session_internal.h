/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Private cross-file definitions and helpers shared between
 * `driver/common/litenpu_session.c` and its session sibling modules.
 * Not part of the public driver API.
 */

#ifndef LITENPU_DRV_SESSION_INTERNAL_H
#define LITENPU_DRV_SESSION_INTERNAL_H

#include "litenpu_types.h"

#include "litenpu_internal.h"
#include "litenpu_layout.h"
#include "litenpu_liveness.h"
#include "litenpu_session.h"
#include "litenpu_runtime.h"

/* Capacities; profile overrides are defined centrally by
 * `litenpu_runtime_config.h` (included through `litenpu_internal.h`). */
#ifndef LITENPU_SESSION_MAX_STATIC_IO
#define LITENPU_SESSION_MAX_STATIC_IO 16u
#endif
#ifndef LITENPU_SESSION_MAX_ASYNC_SLOTS
#define LITENPU_SESSION_MAX_ASYNC_SLOTS LITENPU_RUNNER_MAX_ARENA_SLOTS
#endif
/* Stack prepack-binding side-channel cap; larger arities keep the legacy
 * staging prepack path (preserves >32-IO fallback behavior). */
#define LITENPU_SESSION_PREPACK_FUSE_MAX_IO 32u

#ifdef __cplusplus
extern "C" {
#endif

enum {
    SESS_LAYOUT_XFORM_NONE      = (int)LP_LAYOUT_XFORM_NONE,
    SESS_LAYOUT_XFORM_NCHW_NHWC = (int)LP_LAYOUT_XFORM_NCHW_NHWC,
    SESS_LAYOUT_XFORM_NCL_NLC   = (int)LP_LAYOUT_XFORM_NCL_NLC
};

typedef struct {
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
} sess_shape_cache_entry_t;

struct litenpu_model {
    litenpu_device_t              *dev;
    litenpu_model_cfg_t            cfg;
    const uint8_t                 *pkg_blob;
    size_t                         pkg_bytes;
    litenpu_rt_model_t             rt;
    uint32_t                       num_inputs;
    uint32_t                       num_outputs;
    uint32_t                       child_spin;
    uint32_t                       active_children;
    bool                           destroy_pending;
    bool                           owns_heap_struct;
    int32_t                        static_slot;
};

typedef struct {
    litenpu_tensor_view_t     view;
    sess_shape_cache_entry_t *cache_entry;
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
} sess_io_res_t;

typedef struct {
    bool                   in_use;
    bool                   waiting;
    bool                   is_sync_fallback;
    bool                   failed_cleanup;
    bool                   poll_completed;
    bool                   has_arena_slot;
    uint32_t               arena_slot_idx;
    uint64_t               handle_id;
    litenpu_runner_async_t runner_req;
    int                    saved_rc;
    litenpu_run_stats_t    saved_stats;
    uint32_t               num_in;
    uint32_t               num_out;
    sess_io_res_t         *ins;
    sess_io_res_t          static_ins[LITENPU_SESSION_MAX_STATIC_IO];
    sess_io_res_t         *outs;
    sess_io_res_t          static_outs[LITENPU_SESSION_MAX_STATIC_IO];
} sess_async_slot_t;

/*
 * Kernel-batch I/O staging runtime (hosted kernel sessions only; stored in the
 * tail of the session `async_slots` host allocation so `struct litenpu_session`
 * remains within its fixed static pool slot budget). One bounded staging block
 * holds per-batch-item input/output staging arenas and is allocated lazily once
 * on first staged batch use, then reused (warm heap allocations = 0).
 */
typedef struct {
    uint32_t stage_active;
    uint32_t active_slot;
    uint32_t stage_caps_ready;
    uint32_t reserved;
    size_t   in_used;
    size_t   out_used;
    size_t   in_arena_cap;
    size_t   out_arena_cap;
    size_t   in_slot_stride;
    size_t   out_slot_stride;
    size_t   stage_block_bytes;
    uint8_t *stage_block;
    uint8_t *in_base;
    uint8_t *out_base;
} sess_batch_runtime_t;

struct litenpu_session {
    const litenpu_model_t    *model;
    litenpu_device_t         *dev;
    litenpu_session_cfg_t     cfg;
    litenpu_runner_t         *runner;
    litenpu_core_caps_t       core_caps;
    void                     *os_mtx;
    uint32_t                  spin;
    bool                      has_os_mtx;
    uint64_t                  cache_use_seq;
    uint64_t                  next_async_id;
    uint32_t                  async_rr_cursor;
    sess_shape_cache_entry_t  shape_cache[LITENPU_SESSION_SHAPE_CACHE];
    sess_async_slot_t        *async_slots;
    uint32_t                  async_slot_cap;
    bool                      async_slots_heap;
    sess_async_slot_t         static_async_slots[LITENPU_SESSION_STATIC_ASYNC_SLOTS];
    litenpu_runner_in_t      *dyn_run_ins;
    litenpu_runner_out_t     *dyn_run_outs;
    uint32_t                  dyn_io_cap;
    litenpu_runner_in_t       static_run_ins[LITENPU_SESSION_MAX_STATIC_IO];
    litenpu_runner_out_t      static_run_outs[LITENPU_SESSION_MAX_STATIC_IO];
    char                      last_error[LITENPU_SESSION_ERR_CAP];
    bool                      model_attached;
    bool                      owns_heap_struct;
    int32_t                   static_slot;
    void                     *reusable_staging;
    size_t                    reusable_staging_bytes;
};

LITENPU_STATIC_ASSERT(sizeof(struct litenpu_session) <= LITENPU_POOL_SESSION_SLOT_BYTES,
                      session_fits_pool_slot);
LITENPU_STATIC_ASSERT(sizeof(struct litenpu_model) <= LITENPU_POOL_MODEL_SLOT_BYTES,
                      model_fits_pool_slot);

/* Cross-file session internals (defined in `litenpu_session.c`) ------------------------------ */

int      sess_run_async_single_flight(
    litenpu_session_t           *sess,
    const litenpu_tensor_view_t *inputs,
    uint32_t                     num_in,
    litenpu_tensor_view_t       *outputs,
    uint32_t                     num_out,
    litenpu_async_handle_t      *handle_out);
void     sess_set_error(litenpu_session_t *sess, const char *msg, int32_t rc);
uint64_t sess_udiv64(uint64_t num, uint64_t den);
size_t   sess_align_up_size(size_t val, size_t align);
uint32_t sess_dtype_bytes(uint8_t dtype);
void    *sess_view_host_ptr(const litenpu_tensor_view_t *view);
void     sess_lock_session(litenpu_session_t *sess);
void     sess_unlock_session(litenpu_session_t *sess);
void     sess_clear_cache_entry(
    litenpu_device_t         *dev,
    sess_shape_cache_entry_t *e);
void     sess_release_io_res_list(
    litenpu_device_t *dev,
    sess_io_res_t    *list,
    uint32_t          count);
int      sess_alloc_static_staging_slice_locked(
    litenpu_session_t *sess,
    size_t            *bump_off_io,
    size_t             need_bytes,
    void             **ptr_out);
sess_batch_runtime_t *sess_batch_runtime_get(litenpu_session_t *sess);
int      sess_batch_stage_alloc(
    litenpu_session_t *sess,
    bool               is_output,
    size_t             need_bytes,
    void             **ptr_out);
int      sess_open_delegate_device(
    const char         *device_uri,
    litenpu_device_t  **dev_out);

/* Cross-file model/lifetime internals (defined in `litenpu_session_model.c`) ----------------- */

void sess_model_finalize(litenpu_model_t *model);
int  sess_model_attach_child(litenpu_model_t *model);
bool sess_model_detach_child(litenpu_model_t *model);

/* Cross-file IO/cache/prepack internals (defined in `litenpu_session_io.c`) ------------------- */

int  sess_acquire_io_spec(
    litenpu_session_t           *sess,
    uint8_t                      is_output,
    uint8_t                      io_idx,
    const litenpu_tensor_view_t *view,
    const litenpu_io_info_t     *info,
    bool                         for_async_out,
    bool                         share_reusable_staging,
    bool                         skip_prepack_staging,
    size_t                      *static_bump_off_io,
    sess_io_res_t               *res_out);
int  sess_prepack_input_view(
    const litenpu_tensor_view_t *view,
    const litenpu_io_info_t     *info,
    bool                         is_contig,
    bool                         needs_quant,
    uint8_t                      layout_xform,
    float                        eff_scale,
    int32_t                      eff_zp,
    void                        *dst_void);
int  sess_resolve_quant_params(
    const litenpu_tensor_view_t *view,
    const litenpu_io_info_t     *info,
    float                       *scale_out,
    int32_t                     *zp_out);
int  sess_import_or_reuse_ext_bo(
    litenpu_session_t *sess,
    sess_io_res_t     *io_res,
    litenpu_bo_partition_t part,
    const void        *host_ptr,
    litenpu_dev_addr_t phys_addr,
    uint32_t           byte_size,
    litenpu_bo_t     **bo_out);
bool sess_eval_direct_liveness(
    const litenpu_session_t           *sess,
    uint8_t                            is_output,
    uint32_t                           io_idx,
    const litenpu_tensor_view_t       *view,
    const litenpu_io_info_t           *info,
    const sess_io_res_t               *io_res,
    bool                               require_ext_phys,
    bool                               allow_padded_canonicalize,
    litenpu_liveness_result_t         *lv_out);
bool sess_is_zero_copy_eligible(
    const litenpu_session_t           *sess,
    uint8_t                            is_output,
    uint32_t                           io_idx,
    const litenpu_tensor_view_t       *view,
    const litenpu_io_info_t           *info,
    bool                               is_contiguous,
    bool                               needs_quant,
    uint8_t                            layout_xform,
    litenpu_liveness_result_t         *lv_out);
int  sess_prepare_input_binding(
    litenpu_session_t                  *sess,
    uint32_t                            io_idx,
    const litenpu_tensor_view_t        *in_view,
    bool                                share_reusable_staging,
    size_t                             *static_bump_off_io,
    litenpu_runner_in_t                *run_in_out,
    sess_io_res_t                      *io_res,
    litenpu_runner_prepack_binding_t   *prepack_out,
    bool                                allow_fuse);
int  sess_prepare_output_binding(
    litenpu_session_t     *sess,
    uint32_t               io_idx,
    litenpu_tensor_view_t *out_view,
    bool                   for_async_out,
    bool                   share_reusable_staging,
    size_t                *static_bump_off_io,
    litenpu_runner_out_t  *run_out_out,
    sess_io_res_t         *io_res);
int  sess_unpack_output_view(
    litenpu_session_t     *sess,
    uint32_t               io_idx,
    litenpu_tensor_view_t *out_view,
    const void            *staging_host,
    uint64_t               staging_bytes,
    uint64_t               dst_span_bytes,
    bool                   is_contig,
    bool                   needs_quant,
    uint8_t                layout_xform,
    uint32_t               elem_count,
    uint32_t               elem_bytes);

#ifdef __cplusplus
}
#endif

#endif /* LITENPU_DRV_SESSION_INTERNAL_H */
