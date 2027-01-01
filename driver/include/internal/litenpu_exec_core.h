/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Shared execution core internal entry / read-only diagnostics API.
 *
 * This header exposes only the opaque `litenpu_exec_core_t` handle, the
 * session/context entry bindings implemented by `driver/common/litenpu_exec_core.c`,
 * and narrow read-only statistics/test accessors used by host probes. The core
 * state layout remains private to the core implementation.
 */

#ifndef LITENPU_DRV_EXEC_CORE_H
#define LITENPU_DRV_EXEC_CORE_H

#include "litenpu_types.h"

#include "litenpu_plan_loader.h"
#include "litenpu_bo.h"
#include "litenpu_session.h"
#include "litenpu_context.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Opaque execution core handle (complete layout private to core implementation). */
struct litenpu_exec_core;
#ifndef LITENPU_EXEC_CORE_T_DEFINED
#define LITENPU_EXEC_CORE_T_DEFINED
typedef struct litenpu_exec_core litenpu_exec_core_t;
#endif

/* Layout transform identifiers surfaced through read-only cache snapshots. */
enum {
    LITENPU_EXEC_LAYOUT_XFORM_NONE      = 0,
    LITENPU_EXEC_LAYOUT_XFORM_NCHW_NHWC = 1,
    LITENPU_EXEC_LAYOUT_XFORM_NCL_NLC   = 2
};

/* Read-only shape-cache snapshot (test/diagnostic inspection only). */
typedef struct {
    bool               valid;
    uint8_t            is_output;
    uint8_t            io_idx;
    uint8_t            dtype;
    uint8_t            layout;
    uint8_t            layout_xform;
    uint8_t            info_dtype;
    uint8_t            info_layout;
    uint8_t            prepack_kind;
    bool               is_contiguous;
    bool               needs_quant;
    bool               prepack_storage;
    uint32_t           elem_count;
    uint32_t           elem_bytes;
    uint32_t           model_bytes;
    uint64_t           view_span_bytes;
    bool               has_staging;
    uint64_t           staging_id;       /* opaque identity token; never dereference */
    size_t             staging_bytes;
    bool               staging_is_static;
    bool               has_ext_bo;
    uint32_t           pin_count;
    uint64_t           last_used_seq;
} litenpu_exec_core_shape_cache_view_t;

/* Result snapshot for the mutable test-only legacy non-fused input prepare hook.
 * Pointer-free: `staging_id` is an opaque identity token for comparisons only, and
 * any staging payload bytes are copied into the caller buffer while still pinned. */
typedef struct {
    bool     has_staging;
    uint64_t staging_id;       /* opaque identity token; never dereference */
    size_t   staging_bytes;
    size_t   copied_bytes;
    bool     copy_truncated;
    bool     run_uses_staging;
    uint32_t run_byte_size;
    uint32_t prepack_flags;
} litenpu_exec_core_test_legacy_prepare_result_t;

/* Read-Only Core / Session / Context Accessors -------------------------------------------------- */

const litenpu_exec_core_t *litenpu_exec_session_core(const litenpu_session_t *sess);
litenpu_runner_t *litenpu_exec_core_runner(const litenpu_exec_core_t *core);
uint64_t litenpu_exec_core_cache_use_seq(const litenpu_exec_core_t *core);
uint32_t litenpu_exec_core_shape_cache_valid_count(const litenpu_exec_core_t *core);
bool     litenpu_exec_core_shape_cache_all_unpinned(const litenpu_exec_core_t *core);
bool     litenpu_exec_core_shape_cache_peek(
    const litenpu_exec_core_t             *core,
    uint32_t                               index,
    litenpu_exec_core_shape_cache_view_t  *view_out);
size_t   litenpu_exec_core_io_res_size(void);

/* Mutable test-only hook (NOT a read-only accessor): run the legacy non-fused
 * input prepare path on a live session, copy up to `staging_copy_cap` bytes of
 * the produced staging payload into `staging_copy_out` while the pin is held,
 * then release the pin and return pointer-free metadata in `result_out`. */
int      litenpu_exec_core_test_prepare_legacy_input(
    litenpu_session_t                                  *sess,
    uint32_t                                            io_idx,
    const litenpu_tensor_view_t                        *view,
    uint8_t                                            *staging_copy_out,
    size_t                                              staging_copy_cap,
    litenpu_exec_core_test_legacy_prepare_result_t     *result_out);

/* Session Entry API ----------------------------------------------------------------------------- */

int       litenpu_exec_core_session_create(
    const litenpu_model_t       *model,
    const litenpu_session_cfg_t *cfg,
    litenpu_session_t          **sess_out);
void      litenpu_exec_core_session_destroy(litenpu_session_t *sess);
const char *litenpu_exec_core_session_last_error(const litenpu_session_t *sess);
uint64_t  litenpu_exec_core_workspace_available_bytes(const litenpu_exec_core_t *core);

int  litenpu_exec_core_run(
    litenpu_exec_core_t         *core,
    const litenpu_tensor_view_t *inputs,
    uint32_t                     num_in,
    litenpu_tensor_view_t       *outputs,
    uint32_t                     num_out,
    litenpu_run_stats_t         *stats_out);
int  litenpu_exec_core_run_async(
    litenpu_exec_core_t         *core,
    const litenpu_tensor_view_t *inputs,
    uint32_t                     num_in,
    litenpu_tensor_view_t       *outputs,
    uint32_t                     num_out,
    litenpu_async_handle_t      *handle_out);
int  litenpu_exec_core_poll(
    litenpu_exec_core_t    *core,
    litenpu_async_handle_t  handle);
int  litenpu_exec_core_wait(
    litenpu_exec_core_t    *core,
    litenpu_async_handle_t  handle,
    uint32_t                timeout_ms,
    litenpu_run_stats_t    *stats_out);
int  litenpu_exec_core_cancel_async(
    litenpu_exec_core_t    *core,
    litenpu_async_handle_t  handle);
int  litenpu_exec_core_run_batch(
    litenpu_exec_core_t        *core,
    const litenpu_batch_item_t *items,
    uint32_t                    num_items,
    uint32_t                    flags,
    litenpu_run_stats_t        *stats_out);
int  litenpu_exec_core_bm_model_run_batch(
    litenpu_session_t   *sess,
    const void          *batch_in,
    uint32_t             batch_size,
    uint32_t             sample_in_bytes,
    void                *batch_out,
    uint32_t             sample_out_bytes,
    litenpu_run_stats_t *stats_out);

/* Context Entry API ----------------------------------------------------------------------------- */

int  litenpu_exec_core_context_create_ex(
    const litenpu_model_t       *model,
    const litenpu_context_cfg_t *cfg,
    litenpu_context_t          **ctx_out,
    litenpu_load_diag_t         *diag_out);
void litenpu_exec_core_context_destroy(litenpu_context_t *ctx);
const char *litenpu_exec_core_context_last_error(const litenpu_context_t *ctx);
int  litenpu_exec_core_context_bind_io(
    litenpu_exec_core_t         *core,
    const char                  *name,
    const litenpu_tensor_view_t *view);
int  litenpu_exec_core_context_run(
    litenpu_exec_core_t         *core,
    const litenpu_tensor_view_t *inputs,
    uint32_t                     num_in,
    litenpu_tensor_view_t       *outputs,
    uint32_t                     num_out,
    litenpu_run_stats_t         *stats_out);
int  litenpu_exec_core_context_run_async(
    litenpu_exec_core_t         *core,
    const litenpu_tensor_view_t *inputs,
    uint32_t                     num_in,
    litenpu_tensor_view_t       *outputs,
    uint32_t                     num_out,
    litenpu_async_handle_t      *handle_out);
int  litenpu_exec_core_context_poll(
    litenpu_exec_core_t    *core,
    litenpu_async_handle_t  handle);
int  litenpu_exec_core_context_wait(
    litenpu_exec_core_t    *core,
    litenpu_async_handle_t  handle,
    uint32_t                timeout_ms,
    litenpu_run_stats_t    *stats_out);
int  litenpu_exec_core_context_cancel(
    litenpu_exec_core_t    *core,
    litenpu_async_handle_t  handle);
int  litenpu_exec_core_context_run_batch(
    litenpu_exec_core_t        *core,
    const litenpu_batch_item_t *items,
    uint32_t                    num_items,
    uint32_t                    flags,
    litenpu_run_stats_t        *stats_out);
int  litenpu_exec_core_context_run_batch_ext(
    litenpu_exec_core_t            *core,
    const litenpu_batch_item_ext_t *items,
    uint32_t                        num_items,
    litenpu_run_stats_t            *stats_out);
int  litenpu_exec_core_run_parallel_group(
    const litenpu_parallel_item_t *items,
    uint32_t                       num_items,
    uint32_t                       flags,
    litenpu_run_stats_t           *stats_out);

/* Error/Diagnostic Owner Conversion Helper (implemented by litenpu_exec_error.c) ---------------- */

/*
 * Single pure conversion from internal admission diagnostics/rc into a caller-provided
 * public `litenpu_load_diag_t`. Never stores state; `cause_override != NONE` selects an
 * explicit classification, otherwise the cause is derived from `rc`/fields/device.
 */
void litenpu_exec_error_load_diag_convert(
    litenpu_load_diag_t       *out,
    const lp_load_diag_t      *in,
    int32_t                    rc,
    litenpu_load_diag_cause_t  cause_override,
    litenpu_device_t          *dev);

#ifdef __cplusplus
}
#endif

#endif /* LITENPU_DRV_EXEC_CORE_H */
