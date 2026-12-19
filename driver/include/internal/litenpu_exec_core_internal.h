/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Shared execution core cross-owner declarations (declaration-only header).
 *
 * Included only by the five execution-core owner translation units
 * (`driver/common/litenpu_exec_core.c`, `litenpu_exec_io.c`,
 * `litenpu_exec_shape_cache.c`, `litenpu_exec_async.c`,
 * `litenpu_exec_error.c`). Contains only opaque forward typedefs and narrow
 * cross-owner declarations; no struct definitions, static inline bodies, or
 * mutable globals.
 */

#ifndef LITENPU_DRV_EXEC_CORE_INTERNAL_H
#define LITENPU_DRV_EXEC_CORE_INTERNAL_H

#include "litenpu_types.h"

#include "litenpu_internal.h"
#include "litenpu_session.h"
#include "litenpu_context.h"
#include "litenpu_runner.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Opaque cross-owner handle and owner-state forward typedefs. */
struct litenpu_exec_core;
#ifndef LITENPU_EXEC_CORE_T_DEFINED
#define LITENPU_EXEC_CORE_T_DEFINED
typedef struct litenpu_exec_core litenpu_exec_core_t;
#endif

typedef struct litenpu_exec_io_state litenpu_exec_io_state_t;
typedef struct litenpu_exec_shape_cache_state litenpu_exec_shape_cache_state_t;
typedef struct litenpu_exec_async_state litenpu_exec_async_state_t;
typedef struct litenpu_exec_error_state litenpu_exec_error_state_t;
typedef struct sess_shape_cache_entry sess_shape_cache_entry_t;
typedef struct sess_io_res sess_io_res_t;
typedef struct litenpu_exec_async_slot litenpu_exec_async_slot_t;

/* Core-Owned State Accessors (implemented by litenpu_exec_core.c) ------------------------------- */

litenpu_device_t *litenpu_exec_core_dev(const litenpu_exec_core_t *core);
const litenpu_model_t *litenpu_exec_core_model(const litenpu_exec_core_t *core);
litenpu_runner_t *litenpu_exec_core_get_runner(const litenpu_exec_core_t *core);
const litenpu_session_cfg_t *litenpu_exec_core_get_cfg(const litenpu_exec_core_t *core);
const litenpu_core_caps_t *litenpu_exec_core_get_caps(const litenpu_exec_core_t *core);
uint32_t litenpu_exec_core_get_num_inputs(const litenpu_exec_core_t *core);
uint32_t litenpu_exec_core_get_num_outputs(const litenpu_exec_core_t *core);
void litenpu_exec_core_lock(litenpu_exec_core_t *core);
void litenpu_exec_core_unlock(litenpu_exec_core_t *core);
litenpu_exec_io_state_t *litenpu_exec_core_state_io(const litenpu_exec_core_t *core);
litenpu_exec_shape_cache_state_t *litenpu_exec_core_state_shape_cache(
    const litenpu_exec_core_t *core);
litenpu_exec_async_state_t *litenpu_exec_core_state_async(const litenpu_exec_core_t *core);
litenpu_exec_error_state_t *litenpu_exec_core_state_error(const litenpu_exec_core_t *core);

/* Error Owner (litenpu_exec_error.c) ------------------------------------------------------------ */

size_t litenpu_exec_error_state_size(void);
litenpu_exec_error_state_t *litenpu_exec_error_state_init(void *storage);
litenpu_exec_error_state_t *litenpu_exec_error_state_init_zeroed(void *storage);
void litenpu_exec_error_session_set(
    litenpu_exec_core_t *core, const char *msg, int32_t rc);
void litenpu_exec_error_session_clear(litenpu_exec_core_t *core);
const char *litenpu_exec_error_session_get(const litenpu_exec_core_t *core);
bool litenpu_exec_error_session_is_empty(const litenpu_exec_core_t *core);
void litenpu_exec_error_context_set(
    litenpu_exec_core_t *core, const char *msg, int32_t rc);
void litenpu_exec_error_context_clear(litenpu_exec_core_t *core);
void litenpu_exec_error_context_from_session(
    litenpu_exec_core_t *core, const char *fallback_msg, int32_t rc);
const char *litenpu_exec_error_context_get(const litenpu_exec_core_t *core);

/* Shape Cache Owner (litenpu_exec_shape_cache.c) ------------------------------------------------ */

size_t litenpu_exec_shape_cache_state_size(void);
litenpu_exec_shape_cache_state_t *litenpu_exec_shape_cache_state_init(void *storage);
litenpu_exec_shape_cache_state_t *litenpu_exec_shape_cache_state_init_zeroed(
    void *storage);
void litenpu_exec_shape_cache_fini(litenpu_exec_core_t *core);
int litenpu_exec_shape_cache_try_lookup(
    litenpu_exec_core_t *core,
    uint8_t is_output,
    uint8_t io_idx,
    const litenpu_tensor_view_t *view,
    const litenpu_io_info_t *info,
    bool want_native,
    sess_shape_cache_entry_t **entry_out,
    litenpu_exec_core_shape_cache_view_t *snapshot_out,
    bool *hit_out,
    const char **err_msg_out);
sess_shape_cache_entry_t *litenpu_exec_shape_cache_store(
    litenpu_exec_core_t *core,
    uint8_t is_output,
    uint8_t io_idx,
    const litenpu_tensor_view_t *view,
    const litenpu_io_info_t *info,
    bool want_native,
    uint8_t layout_xform,
    bool is_contig,
    bool needs_quant,
    uint32_t elem_count,
    uint32_t elem_bytes,
    uint64_t view_span_bytes);
void litenpu_exec_shape_cache_entry_snapshot(
    const sess_shape_cache_entry_t *e,
    litenpu_exec_core_shape_cache_view_t *view_out);
void litenpu_exec_shape_cache_staging_get(
    const sess_shape_cache_entry_t *e,
    void **host_out,
    size_t *bytes_out,
    bool *is_static_out);
void litenpu_exec_shape_cache_staging_set(
    sess_shape_cache_entry_t *e,
    void *host,
    size_t bytes,
    bool is_static);
uint32_t litenpu_exec_shape_cache_pin_count(const sess_shape_cache_entry_t *e);
void litenpu_exec_shape_cache_pin_release(sess_shape_cache_entry_t *e);
bool litenpu_exec_shape_cache_ext_bo_get(
    const sess_shape_cache_entry_t *e,
    litenpu_bo_t **bo_out,
    litenpu_dev_addr_t *phys_out,
    void **host_out);
bool litenpu_exec_shape_cache_ext_bo_can_replace(const sess_shape_cache_entry_t *e);
void litenpu_exec_shape_cache_ext_bo_clear(
    litenpu_device_t *dev, sess_shape_cache_entry_t *e);
void litenpu_exec_shape_cache_ext_bo_set(
    sess_shape_cache_entry_t *e,
    litenpu_bo_t *bo,
    litenpu_dev_addr_t phys,
    void *host);

/* IO Owner (litenpu_exec_io.c) ------------------------------------------------------------------ */

size_t litenpu_exec_io_state_size(void);
litenpu_exec_io_state_t *litenpu_exec_io_state_init(void *storage);
litenpu_exec_io_state_t *litenpu_exec_io_state_init_zeroed(void *storage);
size_t litenpu_exec_io_ctx_state_size(void);
int litenpu_exec_io_ctx_state_init(
    void *storage,
    litenpu_device_t *dev,
    uint32_t num_inputs,
    uint32_t num_outputs);
int litenpu_exec_io_ctx_state_init_zeroed(
    void *storage,
    litenpu_device_t *dev,
    uint32_t num_inputs,
    uint32_t num_outputs);
void litenpu_exec_io_ctx_state_fini(void *storage, litenpu_device_t *dev);
void litenpu_exec_io_attach_ctx(litenpu_exec_core_t *core, void *storage);
size_t litenpu_exec_io_async_tracking_bytes(uint32_t slot_cap);
void litenpu_exec_io_set_async_tracking(
    litenpu_exec_core_t *core, void *storage, uint32_t slot_cap);
void litenpu_exec_io_clear_async_tracking(litenpu_exec_core_t *core);
int litenpu_exec_io_init_dyn(
    litenpu_exec_core_t *core, uint32_t num_inputs, uint32_t num_outputs);
void litenpu_exec_io_fini(litenpu_exec_core_t *core);
litenpu_runner_in_t *litenpu_exec_io_dyn_run_ins(const litenpu_exec_core_t *core);
litenpu_runner_out_t *litenpu_exec_io_dyn_run_outs(const litenpu_exec_core_t *core);
int litenpu_exec_io_slot_begin(
    litenpu_exec_core_t *core, uint32_t slot_idx, uint32_t num_in, uint32_t num_out);
int litenpu_exec_io_slot_prepare_input(
    litenpu_exec_core_t *core,
    uint32_t slot_idx,
    uint32_t io_idx,
    const litenpu_tensor_view_t *in_view,
    bool share_reusable_staging,
    bool batch_mode,
    size_t *static_bump_off_io,
    litenpu_runner_in_t *run_in_out,
    litenpu_runner_prepack_binding_t *prepack_out,
    bool allow_fuse);
int litenpu_exec_io_slot_prepare_output(
    litenpu_exec_core_t *core,
    uint32_t slot_idx,
    uint32_t io_idx,
    litenpu_tensor_view_t *out_view,
    bool share_reusable_staging,
    bool batch_mode,
    size_t *static_bump_off_io,
    litenpu_runner_out_t *run_out_out);
int litenpu_exec_io_slot_unpack_outputs(
    litenpu_exec_core_t *core, uint32_t slot_idx, uint32_t num_out);
void litenpu_exec_io_slot_clear(
    litenpu_exec_core_t *core,
    uint32_t slot_idx,
    uint32_t num_in,
    uint32_t num_out,
    bool free_tracking_lists);
int litenpu_exec_io_context_resolve_inputs(
    litenpu_exec_core_t *core,
    const litenpu_tensor_view_t *inputs,
    uint32_t num_in,
    const litenpu_tensor_view_t **views_out,
    uint32_t *num_out);
int litenpu_exec_io_context_resolve_outputs(
    litenpu_exec_core_t *core,
    litenpu_tensor_view_t *outputs,
    uint32_t num_out,
    litenpu_tensor_view_t **views_out,
    uint32_t *out_num);
int litenpu_exec_io_test_prepare_legacy_input(
    litenpu_exec_core_t *core,
    uint32_t io_idx,
    const litenpu_tensor_view_t *view,
    uint8_t *staging_copy_out,
    size_t staging_copy_cap,
    litenpu_exec_core_test_legacy_prepare_result_t *result_out);
int sess_run_locked(
    litenpu_exec_core_t *core,
    const litenpu_tensor_view_t *inputs,
    uint32_t num_in,
    litenpu_tensor_view_t *outputs,
    uint32_t num_out,
    uint32_t flags,
    litenpu_run_stats_t *stats_out);
uint32_t sess_dtype_bytes(uint8_t dtype);
int sess_view_native_prepack_check(
    const litenpu_tensor_view_t *view,
    const litenpu_io_info_t *info,
    uint32_t *storage_out);
uint8_t sess_detect_layout_xform(
    const litenpu_tensor_view_t *view,
    const litenpu_io_info_t *info,
    bool needs_quant);
void *sess_view_host_ptr(const litenpu_tensor_view_t *view);

/* Async Owner (litenpu_exec_async.c) ------------------------------------------------------------ */

size_t litenpu_exec_async_state_size(void);
litenpu_exec_async_state_t *litenpu_exec_async_state_init(void *storage);
litenpu_exec_async_state_t *litenpu_exec_async_state_init_zeroed(void *storage);
size_t litenpu_exec_async_slots_bytes(uint32_t slot_cap);
void litenpu_exec_async_set_host_slots(
    litenpu_exec_core_t *core,
    void *slots,
    uint32_t slot_cap,
    void *heap_block);
uint32_t litenpu_exec_async_slot_cap(const litenpu_exec_core_t *core);
bool litenpu_exec_async_has_inflight(const litenpu_exec_core_t *core);
bool litenpu_exec_async_slot_active(const litenpu_exec_core_t *core, uint32_t index);
litenpu_exec_async_slot_t *litenpu_exec_async_find_slot(
    litenpu_exec_core_t *core, uint64_t handle_id);
void litenpu_exec_async_clear_slot(
    litenpu_exec_core_t *core, litenpu_exec_async_slot_t *slot);
void litenpu_exec_async_retire(litenpu_exec_core_t *core);
void litenpu_exec_async_fini(litenpu_exec_core_t *core);
void litenpu_exec_async_ctx_fini(litenpu_exec_core_t *core);
int sess_batch_stage_alloc(
    litenpu_exec_core_t *core, bool is_output, size_t need_bytes, void **ptr_out);
int sess_run_async_locked(
    litenpu_exec_core_t *core,
    const litenpu_tensor_view_t *inputs,
    uint32_t num_in,
    litenpu_tensor_view_t *outputs,
    uint32_t num_out,
    uint32_t flags,
    bool prepare_only,
    bool batch_mode,
    bool share_reusable_staging,
    bool allow_grow,
    uint32_t batch_idx,
    litenpu_async_handle_t *handle_out,
    litenpu_exec_async_slot_t **slot_out);
int sess_run_async_impl(
    litenpu_exec_core_t *core,
    const litenpu_tensor_view_t *inputs,
    uint32_t num_in,
    litenpu_tensor_view_t *outputs,
    uint32_t num_out,
    uint32_t flags,
    bool prepare_only,
    bool share_reusable_staging,
    bool allow_grow,
    litenpu_async_handle_t *handle_out,
    litenpu_exec_async_slot_t **slot_out);
int sess_run_async_single_flight(
    litenpu_exec_core_t *core,
    const litenpu_tensor_view_t *inputs,
    uint32_t num_in,
    litenpu_tensor_view_t *outputs,
    uint32_t num_out,
    litenpu_async_handle_t *handle_out);
bool litenpu_exec_async_slot_is_sync_fallback(const litenpu_exec_async_slot_t *slot);
bool litenpu_exec_async_slot_failed_cleanup(const litenpu_exec_async_slot_t *slot);
bool litenpu_exec_async_slot_poll_completed(const litenpu_exec_async_slot_t *slot);
bool litenpu_exec_async_slot_waiting(const litenpu_exec_async_slot_t *slot);
int litenpu_exec_async_slot_saved_rc(const litenpu_exec_async_slot_t *slot);
const litenpu_run_stats_t *litenpu_exec_async_slot_saved_stats(
    const litenpu_exec_async_slot_t *slot);
litenpu_runner_async_t *litenpu_exec_async_slot_req(litenpu_exec_async_slot_t *slot);
void litenpu_exec_async_slot_set_waiting(
    litenpu_exec_async_slot_t *slot, bool waiting);
void litenpu_exec_async_slot_set_failed(
    litenpu_exec_async_slot_t *slot, int rc);
void litenpu_exec_async_slot_mark_poll_done(
    litenpu_exec_async_slot_t *slot, int rc, const litenpu_run_stats_t *st);
void litenpu_exec_async_slot_set_req(
    litenpu_exec_async_slot_t *slot, const litenpu_runner_async_t *req);
int litenpu_exec_async_slot_unpack_outputs(
    litenpu_exec_core_t *core, litenpu_exec_async_slot_t *slot);
int litenpu_exec_async_ctx_batch_reserve(
    litenpu_exec_core_t *core, uint32_t num_items, litenpu_batch_item_t **items_out);

#ifdef __cplusplus
}
#endif

#endif /* LITENPU_DRV_EXEC_CORE_INTERNAL_H */
