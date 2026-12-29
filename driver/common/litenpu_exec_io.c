/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Freestanding C99 execution-core IO owner: user-tensor boundary, view
 * analysis/validation, shape-cache integration, staging/prepack, bound BO
 * views, per-async-slot IO tracking lists, context bound-IO storage, and
 * synchronous IO preparation/unpack orchestration.
 *
 * Zero OS/libc headers, zero direct malloc/free, and zero 64-bit `/` or `%`.
 */

#include "litenpu_types.h"

#include "litenpu_internal.h"
#include "litenpu_runtime.h"
#include "litenpu_runner_internal.h"
#include "litenpu_layout.h"
#include "litenpu_liveness.h"
#include "litenpu_range_sync.h"
#include "litenpu_exec_core.h"
#include "litenpu_exec_core_internal.h"
#include "litenpu_exec_io_internal.h"

LITENPU_STATIC_ASSERT(sizeof(litenpu_exec_io_state_t) <= LITENPU_POOL_SESSION_SLOT_BYTES,
                      exec_io_state_fits_session_slot);
LITENPU_STATIC_ASSERT(sizeof(litenpu_exec_io_ctx_state_t) <= LITENPU_POOL_CONTEXT_SLOT_BYTES,
                      exec_io_ctx_state_fits_context_slot);
LITENPU_STATIC_ASSERT(
    sizeof(litenpu_exec_io_slot_tracking_t) * LITENPU_SESSION_STATIC_ASYNC_SLOTS <=
        LITENPU_POOL_SESSION_SLOT_BYTES,
    exec_io_tracking_fits_session_slot);

static size_t sess_align_up_size(size_t val, size_t align)
{
    return (val + (align - 1u)) & ~(align - 1u);
}

/* Explicit BO memory_kind classification helpers (ADR-0016 §3 / D1.6a). */
static bool sess_mem_kind_has_host_access(litenpu_mem_kind_t kind)
{
    switch (kind) {
    case LITENPU_MEM_KIND_HOST_VISIBLE:
    case LITENPU_MEM_KIND_IMPORTED_USERPTR:
        return true;
    case LITENPU_MEM_KIND_ONCHIP:
    case LITENPU_MEM_KIND_DEVICE_ONLY:
    case LITENPU_MEM_KIND_IMPORTED_DMABUF:
    case LITENPU_MEM_KIND_MODEL_OWNED:
    default:
        return false;
    }
}

static bool sess_mem_kind_is_device_resident(litenpu_mem_kind_t kind)
{
    return (kind == LITENPU_MEM_KIND_DEVICE_ONLY) ||
           (kind == LITENPU_MEM_KIND_IMPORTED_DMABUF);
}

static int sess_check_device_resident_plan(
    litenpu_exec_core_t     *core,
    const litenpu_runner_t  *runner,
    const litenpu_io_info_t *info,
    litenpu_mem_kind_t       bo_kind,
    bool                     is_output)
{
    uint32_t cpu_layers = 0u;

    if (info != NULL &&
        info->direction == (uint8_t)LITENPU_IO_DIR_STATE_INOUT) {
        litenpu_exec_error_session_set(
            core,
            "STATE_INOUT binding requires host-visible BO (device-resident BO unsupported)",
            LITENPU_ERR_UNSUPPORTED_OP);
        return LITENPU_ERR_UNSUPPORTED_OP;
    }
    if (runner == NULL) {
        litenpu_exec_error_session_set(
            core,
            "Device-resident BO requires initialized runner",
            LITENPU_ERR_INVALID_ARG);
        return LITENPU_ERR_INVALID_ARG;
    }
    if (bo_kind == LITENPU_MEM_KIND_IMPORTED_DMABUF) {
        litenpu_device_t *dev = litenpu_exec_core_dev(core);
        const litenpu_backend_mem_ext_ops_t *ext =
            (dev != NULL) ? litenpu_backend_mem_ext_lookup(dev->ops) : NULL;
        if (dev == NULL ||
            (dev->num_cores > 0u && dev->cores[0].caps.mem_is_device_local != 0u) ||
            ext == NULL || ext->mem_import_dmabuf == NULL) {
            litenpu_exec_error_session_set(
                core,
                "IMPORTED_DMABUF BO requires shared-memory backend with DMA-BUF support",
                LITENPU_ERR_UNSUPPORTED_OP);
            return LITENPU_ERR_UNSUPPORTED_OP;
        }
    }
    (void)litenpu_runner_get_pkg_summary(runner, NULL, NULL, &cpu_layers, NULL);
    if (litenpu_runner_forces_cpu(runner) || cpu_layers > 0u) {
        litenpu_exec_error_session_set(
            core,
            is_output
                ? "Device-resident output BO unsupported on CPU fallback or FORCE_CPU model"
                : "Device-resident input BO unsupported on CPU fallback or FORCE_CPU model",
            LITENPU_ERR_UNSUPPORTED_OP);
        return LITENPU_ERR_UNSUPPORTED_OP;
    }
    if (!litenpu_runner_is_pure_hw_single_seg(runner)) {
        litenpu_exec_error_session_set(
            core,
            is_output
                ? "Device-resident output BO requires pure-HW single-segment plan (host staging/layout unsupported)"
                : "Device-resident input BO requires pure-HW single-segment plan (host staging/layout unsupported)",
            LITENPU_ERR_UNSUPPORTED_OP);
        return LITENPU_ERR_UNSUPPORTED_OP;
    }
    return LITENPU_OK;
}

static int sess_check_state_inout_plan(
    litenpu_exec_core_t    *core,
    const litenpu_runner_t *runner)
{
    uint32_t cpu_layers = 0u;

    if (runner == NULL) {
        litenpu_exec_error_session_set(
            core,
            "STATE_INOUT binding requires initialized runner",
            LITENPU_ERR_INVALID_ARG);
        return LITENPU_ERR_INVALID_ARG;
    }
    (void)litenpu_runner_get_pkg_summary(runner, NULL, NULL, &cpu_layers, NULL);
    if (litenpu_runner_forces_cpu(runner) || cpu_layers > 0u) {
        litenpu_exec_error_session_set(
            core,
            "STATE_INOUT v0 unsupported on CPU fallback or FORCE_CPU model",
            LITENPU_ERR_UNSUPPORTED_OP);
        return LITENPU_ERR_UNSUPPORTED_OP;
    }
    if (!litenpu_runner_is_pure_hw_single_seg(runner)) {
        litenpu_exec_error_session_set(
            core,
            "STATE_INOUT v0 requires pure-HW single-segment plan (no CPU fallback or layout stages)",
            LITENPU_ERR_UNSUPPORTED_OP);
        return LITENPU_ERR_UNSUPPORTED_OP;
    }
    return LITENPU_OK;
}

static int sess_admit_state_inout_pair(
    litenpu_exec_core_t         *core,
    const litenpu_runner_t      *runner,
    const litenpu_runner_in_t   *run_ins,
    uint32_t                     num_in,
    const litenpu_runner_out_t  *run_outs,
    uint32_t                     num_out)
{
    uint32_t state_in_count = 0u;
    uint32_t state_out_count = 0u;
    uint32_t state_in_idx = 0u;
    uint32_t state_out_idx = 0u;
    const litenpu_io_info_t *in_info;
    const litenpu_io_info_t *out_info;
    const litenpu_bo_t      *in_bo;
    const litenpu_bo_t      *out_bo;
    uint32_t i;

    for (i = 0u; i < num_in; ++i) {
        const litenpu_io_info_t *info = ltr_runner_input_info(runner, i);
        if (info != NULL && info->direction == (uint8_t)LITENPU_IO_DIR_STATE_INOUT) {
            if (state_in_count == 0u) {
                state_in_idx = i;
            }
            state_in_count += 1u;
        }
    }
    for (i = 0u; i < num_out; ++i) {
        const litenpu_io_info_t *info = ltr_runner_output_info(runner, i);
        if (info != NULL && info->direction == (uint8_t)LITENPU_IO_DIR_STATE_INOUT) {
            if (state_out_count == 0u) {
                state_out_idx = i;
            }
            state_out_count += 1u;
        }
    }
    if (state_in_count == 0u && state_out_count == 0u) {
        return LITENPU_OK;
    }
    if (state_in_count != 1u || state_out_count != 1u) {
        litenpu_exec_error_session_set(
            core,
            "STATE_INOUT v0 supports exactly one state pair",
            LITENPU_ERR_UNSUPPORTED_OP);
        return LITENPU_ERR_UNSUPPORTED_OP;
    }
    in_info  = ltr_runner_input_info(runner, state_in_idx);
    out_info = ltr_runner_output_info(runner, state_out_idx);
    in_bo    = run_ins[state_in_idx].bo_opt;
    out_bo   = run_outs[state_out_idx].bo_opt;
    if (in_info == NULL || out_info == NULL || in_bo == NULL || out_bo == NULL) {
        litenpu_exec_error_session_set(
            core,
            "STATE_INOUT v0 requires HOST_VISIBLE BOs for both state_in and state_out",
            LITENPU_ERR_UNSUPPORTED_OP);
        return LITENPU_ERR_UNSUPPORTED_OP;
    }
    if (litenpu_bo_memory_kind(in_bo) != LITENPU_MEM_KIND_HOST_VISIBLE ||
        litenpu_bo_memory_kind(out_bo) != LITENPU_MEM_KIND_HOST_VISIBLE ||
        litenpu_bo_is_imported(in_bo) ||
        litenpu_bo_is_imported(out_bo) ||
        in_bo->host_ptr == NULL ||
        out_bo->host_ptr == NULL) {
        litenpu_exec_error_session_set(
            core,
            "STATE_INOUT v0 requires non-imported HOST_VISIBLE BOs with non-NULL host_ptr",
            LITENPU_ERR_UNSUPPORTED_OP);
        return LITENPU_ERR_UNSUPPORTED_OP;
    }
    if (runner_bo_ranges_overlap(in_bo, (uint64_t)in_info->byte_size,
                                 out_bo, (uint64_t)out_info->byte_size)) {
        litenpu_exec_error_session_set(
            core,
            "STATE_INOUT state_in and state_out BO ranges overlap (in-place overlap forbidden in v0)",
            LITENPU_ERR_INVALID_ARG);
        return LITENPU_ERR_INVALID_ARG;
    }
    for (i = 0u; i < num_in; ++i) {
        if (i == state_in_idx || run_ins[i].bo_opt == NULL) {
            continue;
        }
        if (runner_bo_ranges_overlap(run_ins[i].bo_opt,
                                     (uint64_t)run_ins[i].byte_size,
                                     out_bo, (uint64_t)out_info->byte_size)) {
            litenpu_exec_error_session_set(
                core,
                "STATE_INOUT state_out BO range overlaps another input BO",
                LITENPU_ERR_INVALID_ARG);
            return LITENPU_ERR_INVALID_ARG;
        }
    }
    for (i = 0u; i < num_out; ++i) {
        const litenpu_io_info_t *oinfo;
        if (i == state_out_idx || run_outs[i].bo_opt == NULL) {
            continue;
        }
        oinfo = ltr_runner_output_info(runner, i);
        if (oinfo != NULL &&
            (runner_bo_ranges_overlap(run_outs[i].bo_opt,
                                      (uint64_t)oinfo->byte_size,
                                      in_bo, (uint64_t)in_info->byte_size) ||
             runner_bo_ranges_overlap(run_outs[i].bo_opt,
                                      (uint64_t)oinfo->byte_size,
                                      out_bo, (uint64_t)out_info->byte_size))) {
            litenpu_exec_error_session_set(
                core,
                "STATE_INOUT BO range overlaps another output BO",
                LITENPU_ERR_INVALID_ARG);
            return LITENPU_ERR_INVALID_ARG;
        }
    }
    return LITENPU_OK;
}

/* Cross-helper forward declarations within the IO owner. */
static size_t sess_dyn_io_res_offset(size_t io_count, size_t desc_bytes);
static void sess_release_io_res_list(
    litenpu_device_t *dev, sess_io_res_t *list, uint32_t count);
static int sess_batch_rebind_input_staging(
    litenpu_exec_core_t *core, sess_io_res_t *res, litenpu_runner_in_t *run_in);
static int sess_batch_rebind_output_staging(
    litenpu_exec_core_t *core, sess_io_res_t *res, litenpu_runner_out_t *run_out);
static void sess_batch_release_cache_pin(sess_io_res_t *res);
static int sess_acquire_io_spec(
    litenpu_exec_core_t *core, litenpu_device_t *dev,
    litenpu_exec_io_state_t *io, litenpu_runner_t *runner,
    uint8_t is_output, uint8_t io_idx,
    const litenpu_tensor_view_t *view, const litenpu_io_info_t *info,
    bool for_async_out, bool share_reusable_staging, bool skip_prepack_staging,
    size_t *static_bump_off_io, sess_io_res_t *res_out,
    bool *prepack_req_out, uint32_t *storage_b_out,
    uint32_t *prepack_rows_out, uint32_t *prepack_ch_out);
static int sess_prepack_input_view_meta(
    const litenpu_tensor_view_t *view, const litenpu_io_info_t *info,
    bool is_contig, bool needs_quant, uint8_t layout_xform,
    float eff_scale, int32_t eff_zp, uint32_t rows, uint32_t ch, void *dst_void);
int sess_prepack_input_view(
    const litenpu_tensor_view_t *view,
    const litenpu_io_info_t     *info,
    bool                         is_contig,
    bool                         needs_quant,
    uint8_t                      layout_xform,
    float                        eff_scale,
    int32_t                      eff_zp,
    void                        *dst_void);
static uint8_t sess_explicit_layout_shape_mismatch(
    const litenpu_tensor_view_t *view, const litenpu_io_info_t *info);
static bool sess_view_shape_matches_info(
    const litenpu_io_info_t *info, const litenpu_tensor_view_t *view);

static int sess_prepare_input_binding(
    litenpu_exec_core_t *core, litenpu_device_t *dev,
    litenpu_exec_io_state_t *io, litenpu_runner_t *runner,
    uint32_t io_idx, const litenpu_tensor_view_t *in_view,
    bool share_reusable_staging, size_t *static_bump_off_io,
    litenpu_runner_in_t *run_in_out, sess_io_res_t *io_res,
    litenpu_runner_prepack_binding_t *prepack_out, bool allow_fuse);
static int sess_prepare_output_binding(
    litenpu_exec_core_t *core, litenpu_device_t *dev,
    litenpu_exec_io_state_t *io, litenpu_runner_t *runner,
    uint32_t io_idx, litenpu_tensor_view_t *out_view,
    bool for_async_out, bool share_reusable_staging, size_t *static_bump_off_io,
    litenpu_runner_out_t *run_out_out, sess_io_res_t *io_res);
static int sess_unpack_output_view(
    litenpu_exec_core_t *core, uint32_t io_idx, litenpu_tensor_view_t *out_view,
    const void *staging_host, uint64_t staging_bytes, uint64_t dst_span_bytes,
    bool is_contig, bool needs_quant, uint8_t layout_xform,
    uint32_t elem_count, uint32_t elem_bytes);
static int sess_analyze_view(
    const litenpu_tensor_view_t *view, const litenpu_io_info_t *info,
    bool strict_bound_shape, bool *is_contig_out, bool *needs_quant_out,
    uint8_t *layout_xform_out, uint32_t *elem_count_out,
    uint32_t *elem_bytes_out, uint64_t *view_span_bytes_out,
    const char **err_msg_out);
static bool sess_staging_in_active_async(
    const litenpu_exec_core_t *core, const void *ptr);
void *sess_view_host_ptr(const litenpu_tensor_view_t *view);
static int sess_resolve_quant_params(
    const litenpu_tensor_view_t *view, const litenpu_io_info_t *info,
    float *scale_out, int32_t *zp_out);
static int sess_import_or_reuse_ext_bo(
    litenpu_exec_core_t *core, sess_io_res_t *io_res, litenpu_bo_partition_t part,
    const void *host_ptr, litenpu_dev_addr_t phys_addr, uint32_t byte_size,
    litenpu_bo_t **bo_out);
static bool sess_eval_direct_liveness(
    const litenpu_exec_core_t *core, uint8_t is_output, uint32_t io_idx,
    const litenpu_tensor_view_t *view, const litenpu_io_info_t *info,
    const sess_io_res_t *io_res, bool require_ext_phys,
    bool allow_padded_canonicalize, litenpu_liveness_result_t *lv_out);
static bool sess_is_zero_copy_eligible(
    const litenpu_exec_core_t *core, uint8_t is_output, uint32_t io_idx,
    const litenpu_tensor_view_t *view, const litenpu_io_info_t *info,
    bool is_contiguous, bool needs_quant, uint8_t layout_xform,
    litenpu_liveness_result_t *lv_out);
static int sess_alloc_static_staging_slice_locked(
    litenpu_exec_core_t *core, size_t *bump_off_io, size_t need_bytes, void **ptr_out);






/* IO State Owner API --------------------------------------------------------------------------- */

size_t litenpu_exec_io_state_size(void)
{
    return sizeof(struct litenpu_exec_io_state);
}

/* Caller-zeroed core arena init (avoids re-zeroing storage already cleared by
 * the core block allocation path). */
litenpu_exec_io_state_t *litenpu_exec_io_state_init_zeroed(void *storage)
{
    return (litenpu_exec_io_state_t *)storage;
}

size_t litenpu_exec_io_ctx_state_size(void)
{
    return sizeof(litenpu_exec_io_ctx_state_t);
}

void litenpu_exec_io_attach_ctx(litenpu_exec_core_t *core, void *storage)
{
    litenpu_exec_io_state_t *io;

    if (core == NULL) {
        return;
    }
    io = litenpu_exec_core_state_io(core);
    if (io != NULL) {
        io->ctx_io = (litenpu_exec_io_ctx_state_t *)storage;
    }
}

size_t litenpu_exec_io_async_tracking_bytes(uint32_t slot_cap)
{
    return (size_t)slot_cap * sizeof(litenpu_exec_io_slot_tracking_t);
}

void litenpu_exec_io_set_async_tracking(
    litenpu_exec_core_t *core, void *storage, uint32_t slot_cap)
{
    litenpu_exec_io_state_t *io;

    if (core == NULL) {
        return;
    }
    io = litenpu_exec_core_state_io(core);
    if (io == NULL) {
        return;
    }
    io->async_tracking = (litenpu_exec_io_slot_tracking_t *)storage;
    io->async_tracking_cap = slot_cap;
}

void litenpu_exec_io_clear_async_tracking(litenpu_exec_core_t *core)
{
    litenpu_exec_io_state_t *io;

    if (core == NULL) {
        return;
    }
    io = litenpu_exec_core_state_io(core);
    if (io != NULL) {
        io->async_tracking = NULL;
        io->async_tracking_cap = 0u;
    }
}

int litenpu_exec_io_init_dyn(
    litenpu_exec_core_t *core, uint32_t num_inputs, uint32_t num_outputs)
{
    litenpu_exec_io_state_t *io;
    litenpu_device_t *dev;

    if (core == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    io = litenpu_exec_core_state_io(core);
    dev = litenpu_exec_core_dev(core);
    if (io == NULL || dev == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (num_inputs > LITENPU_SESSION_MAX_STATIC_IO ||
        num_outputs > LITENPU_SESSION_MAX_STATIC_IO) {
        uint32_t max_io = (num_inputs > num_outputs) ? num_inputs : num_outputs;
        size_t in_desc_off;
        size_t out_desc_off;
        size_t in_block_bytes;
        size_t out_block_bytes;
        if (dev->hooks.host_alloc == NULL) {
            return LITENPU_ERR_POOL_EXHAUSTED;
        }
        in_desc_off = sess_dyn_io_res_offset((size_t)num_inputs,
                                             sizeof(litenpu_runner_in_t));
        out_desc_off = sess_dyn_io_res_offset((size_t)num_outputs,
                                              sizeof(litenpu_runner_out_t));
        in_block_bytes = in_desc_off +
            (size_t)num_inputs * sizeof(sess_io_res_t);
        out_block_bytes = out_desc_off +
            (size_t)num_outputs * sizeof(sess_io_res_t);
        io->dyn_run_ins = (litenpu_runner_in_t *)dev->hooks.host_alloc(
            dev->hooks.user_ctx,
            in_block_bytes,
            (size_t)LITENPU_SESSION_DYN_IO_ALIGN
        );
        io->dyn_run_outs = (litenpu_runner_out_t *)dev->hooks.host_alloc(
            dev->hooks.user_ctx,
            out_block_bytes,
            (size_t)LITENPU_SESSION_DYN_IO_ALIGN
        );
        if (io->dyn_run_ins == NULL || io->dyn_run_outs == NULL) {
            return LITENPU_ERR_NO_MEM;
        }
        io->dyn_io_cap = max_io;
    }
    return LITENPU_OK;
}

void litenpu_exec_io_fini(litenpu_exec_core_t *core)
{
    litenpu_exec_io_state_t *io;
    litenpu_device_t *dev;

    if (core == NULL) {
        return;
    }
    io = litenpu_exec_core_state_io(core);
    if (io == NULL) {
        return;
    }
    if (io->dyn_run_ins == NULL && io->dyn_run_outs == NULL &&
        io->reusable_staging == NULL) {
        return;
    }
    dev = litenpu_exec_core_dev(core);
    if (dev != NULL && dev->hooks.host_free != NULL) {
        if (io->dyn_run_ins != NULL) {
            dev->hooks.host_free(dev->hooks.user_ctx, io->dyn_run_ins);
            io->dyn_run_ins = NULL;
        }
        if (io->dyn_run_outs != NULL) {
            dev->hooks.host_free(dev->hooks.user_ctx, io->dyn_run_outs);
            io->dyn_run_outs = NULL;
        }
        if (io->reusable_staging != NULL) {
            dev->hooks.host_free(dev->hooks.user_ctx, io->reusable_staging);
            io->reusable_staging = NULL;
            io->reusable_staging_bytes = 0u;
        }
    }
}

litenpu_runner_in_t *litenpu_exec_io_dyn_run_ins(const litenpu_exec_core_t *core)
{
    const litenpu_exec_io_state_t *io;

    if (core == NULL) {
        return NULL;
    }
    io = litenpu_exec_core_state_io(core);
    return (io != NULL) ? io->dyn_run_ins : NULL;
}

litenpu_runner_out_t *litenpu_exec_io_dyn_run_outs(const litenpu_exec_core_t *core)
{
    const litenpu_exec_io_state_t *io;

    if (core == NULL) {
        return NULL;
    }
    io = litenpu_exec_core_state_io(core);
    return (io != NULL) ? io->dyn_run_outs : NULL;
}

static int io_ctx_state_init_common(
    void *storage,
    litenpu_device_t *dev,
    uint32_t num_inputs,
    uint32_t num_outputs,
    bool prezeroed)
{
    litenpu_exec_io_ctx_state_t *io = (litenpu_exec_io_ctx_state_t *)storage;
    uint32_t max_io;

    if (io == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (!prezeroed) {
        litenpu_drv_memzero(io, sizeof(*io));
    }
    io->in_views      = io->static_in_views;
    io->out_views     = io->static_out_views;
    io->in_bound      = io->static_in_bound;
    io->out_bound     = io->static_out_bound;
    io->in_bound_count  = 0u;
    io->out_bound_count = 0u;

    max_io = (num_inputs > num_outputs) ? num_inputs : num_outputs;
    if (max_io > (uint32_t)LITENPU_CONTEXT_MAX_STATIC_IO) {
        if (dev == NULL || dev->hooks.host_alloc == NULL || dev->hooks.host_free == NULL) {
            return LITENPU_ERR_POOL_EXHAUSTED;
        }
        if (num_inputs > (uint32_t)LITENPU_CONTEXT_MAX_STATIC_IO) {
            io->in_views = (litenpu_tensor_view_t *)dev->hooks.host_alloc(
                dev->hooks.user_ctx,
                (size_t)num_inputs * sizeof(litenpu_tensor_view_t),
                (size_t)LITENPU_CTX_IO_ALLOC_ALIGN);
            io->in_bound = (uint8_t *)dev->hooks.host_alloc(
                dev->hooks.user_ctx,
                (size_t)num_inputs * sizeof(uint8_t),
                (size_t)LITENPU_CTX_IO_ALLOC_ALIGN);
            if (io->in_views == NULL || io->in_bound == NULL) {
                litenpu_exec_io_ctx_state_fini(storage, dev);
                return LITENPU_ERR_NO_MEM;
            }
            litenpu_drv_memzero(io->in_views,
                                (size_t)num_inputs * sizeof(litenpu_tensor_view_t));
            litenpu_drv_memzero(io->in_bound,
                                (size_t)num_inputs * sizeof(uint8_t));
        }
        if (num_outputs > (uint32_t)LITENPU_CONTEXT_MAX_STATIC_IO) {
            io->out_views = (litenpu_tensor_view_t *)dev->hooks.host_alloc(
                dev->hooks.user_ctx,
                (size_t)num_outputs * sizeof(litenpu_tensor_view_t),
                (size_t)LITENPU_CTX_IO_ALLOC_ALIGN);
            io->out_bound = (uint8_t *)dev->hooks.host_alloc(
                dev->hooks.user_ctx,
                (size_t)num_outputs * sizeof(uint8_t),
                (size_t)LITENPU_CTX_IO_ALLOC_ALIGN);
            if (io->out_views == NULL || io->out_bound == NULL) {
                litenpu_exec_io_ctx_state_fini(storage, dev);
                return LITENPU_ERR_NO_MEM;
            }
            litenpu_drv_memzero(io->out_views,
                                (size_t)num_outputs * sizeof(litenpu_tensor_view_t));
            litenpu_drv_memzero(io->out_bound,
                                (size_t)num_outputs * sizeof(uint8_t));
        }
    }
    return LITENPU_OK;
}

int litenpu_exec_io_ctx_state_init_zeroed(
    void *storage,
    litenpu_device_t *dev,
    uint32_t num_inputs,
    uint32_t num_outputs)
{
    return io_ctx_state_init_common(storage, dev, num_inputs, num_outputs, true);
}

void litenpu_exec_io_ctx_state_fini(void *storage, litenpu_device_t *dev)
{
    litenpu_exec_io_ctx_state_t *io = (litenpu_exec_io_ctx_state_t *)storage;

    if (io == NULL) {
        return;
    }
    if (dev != NULL && dev->hooks.host_free != NULL) {
        if (io->in_views != NULL && io->in_views != io->static_in_views) {
            dev->hooks.host_free(dev->hooks.user_ctx, io->in_views);
        }
        if (io->out_views != NULL && io->out_views != io->static_out_views) {
            dev->hooks.host_free(dev->hooks.user_ctx, io->out_views);
        }
        if (io->in_bound != NULL && io->in_bound != io->static_in_bound) {
            dev->hooks.host_free(dev->hooks.user_ctx, io->in_bound);
        }
        if (io->out_bound != NULL && io->out_bound != io->static_out_bound) {
            dev->hooks.host_free(dev->hooks.user_ctx, io->out_bound);
        }
    }
    io->in_views       = NULL;
    io->out_views      = NULL;
    io->in_bound       = NULL;
    io->out_bound      = NULL;
    io->in_bound_count = 0u;
    io->out_bound_count = 0u;
}

int litenpu_exec_io_slot_begin(
    litenpu_exec_core_t *core, uint32_t slot_idx, uint32_t num_in, uint32_t num_out)
{
    litenpu_exec_io_state_t *io;
    litenpu_exec_io_slot_tracking_t *tr;
    litenpu_device_t *dev;

    if (core == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    io = litenpu_exec_core_state_io(core);
    dev = litenpu_exec_core_dev(core);
    if (io == NULL || dev == NULL || io->async_tracking == NULL ||
        slot_idx >= io->async_tracking_cap) {
        return LITENPU_ERR_NULL_PTR;
    }
    tr = &io->async_tracking[slot_idx];

    if (num_in <= LITENPU_SESSION_MAX_STATIC_IO) {
        if (tr->ins != NULL && tr->ins != tr->static_ins &&
            dev->hooks.host_free != NULL) {
            dev->hooks.host_free(dev->hooks.user_ctx, tr->ins);
        }
        tr->ins = tr->static_ins;
    } else if (dev->hooks.host_alloc != NULL) {
        if (tr->ins == NULL) {
            tr->ins = (sess_io_res_t *)dev->hooks.host_alloc(
                dev->hooks.user_ctx,
                (size_t)num_in * sizeof(sess_io_res_t),
                (size_t)LITENPU_SESSION_DYN_IO_ALIGN
            );
            if (tr->ins == NULL) {
                litenpu_exec_error_session_set(core,
                    "Failed to allocate async input tracking list", LITENPU_ERR_NO_MEM);
                return LITENPU_ERR_NO_MEM;
            }
        }
        litenpu_drv_memzero(tr->ins, (size_t)num_in * sizeof(sess_io_res_t));
    } else {
        litenpu_exec_error_session_set(core,
            "Too many async inputs without host_alloc", LITENPU_ERR_POOL_EXHAUSTED);
        return LITENPU_ERR_POOL_EXHAUSTED;
    }

    if (num_out <= LITENPU_SESSION_MAX_STATIC_IO) {
        if (tr->outs != NULL && tr->outs != tr->static_outs &&
            dev->hooks.host_free != NULL) {
            dev->hooks.host_free(dev->hooks.user_ctx, tr->outs);
        }
        tr->outs = tr->static_outs;
    } else if (dev->hooks.host_alloc != NULL) {
        if (tr->outs == NULL) {
            tr->outs = (sess_io_res_t *)dev->hooks.host_alloc(
                dev->hooks.user_ctx,
                (size_t)num_out * sizeof(sess_io_res_t),
                (size_t)LITENPU_SESSION_DYN_IO_ALIGN
            );
            if (tr->outs == NULL) {
                litenpu_exec_error_session_set(core,
                    "Failed to allocate async output tracking list", LITENPU_ERR_NO_MEM);
                return LITENPU_ERR_NO_MEM;
            }
        }
        litenpu_drv_memzero(tr->outs, (size_t)num_out * sizeof(sess_io_res_t));
    } else {
        litenpu_exec_error_session_set(core,
            "Too many async outputs without host_alloc", LITENPU_ERR_POOL_EXHAUSTED);
        return LITENPU_ERR_POOL_EXHAUSTED;
    }
    tr->num_in = num_in;
    tr->num_out = num_out;
    return LITENPU_OK;
}

void litenpu_exec_io_slot_clear(
    litenpu_exec_core_t *core,
    uint32_t slot_idx,
    uint32_t num_in,
    uint32_t num_out,
    bool free_tracking_lists)
{
    litenpu_exec_io_state_t *io;
    litenpu_exec_io_slot_tracking_t *tr;
    litenpu_device_t *dev;
    sess_io_res_t *keep_ins = NULL;
    sess_io_res_t *keep_outs = NULL;

    if (core == NULL) {
        return;
    }
    io = litenpu_exec_core_state_io(core);
    if (io == NULL || io->async_tracking == NULL ||
        slot_idx >= io->async_tracking_cap) {
        return;
    }
    tr = &io->async_tracking[slot_idx];
    if (tr->ins == NULL && tr->outs == NULL &&
        tr->num_in == 0u && tr->num_out == 0u) {
        return;
    }
    dev = litenpu_exec_core_dev(core);
    if (tr->ins != NULL) {
        sess_release_io_res_list(dev, tr->ins, num_in);
        if (tr->ins != tr->static_ins) {
            if (free_tracking_lists) {
                if (dev != NULL && dev->hooks.host_free != NULL) {
                    dev->hooks.host_free(dev->hooks.user_ctx, tr->ins);
                }
            } else {
                keep_ins = tr->ins;
            }
        }
    }
    if (tr->outs != NULL) {
        sess_release_io_res_list(dev, tr->outs, num_out);
        if (tr->outs != tr->static_outs) {
            if (free_tracking_lists) {
                if (dev != NULL && dev->hooks.host_free != NULL) {
                    dev->hooks.host_free(dev->hooks.user_ctx, tr->outs);
                }
            } else {
                keep_outs = tr->outs;
            }
        }
    }
    /* The prepared entries are re-zeroed by sess_prepare_*_binding on next
     * use; only reset the list header state here. */
    tr->ins     = free_tracking_lists ? NULL : keep_ins;
    tr->outs    = free_tracking_lists ? NULL : keep_outs;
    tr->num_in  = 0u;
    tr->num_out = 0u;
}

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
    bool allow_fuse)
{
    litenpu_exec_io_state_t *io;
    litenpu_exec_io_slot_tracking_t *tr;
    litenpu_device_t *dev;
    litenpu_runner_t *runner;
    int rc;

    if (core == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    io = litenpu_exec_core_state_io(core);
    if (io == NULL || io->async_tracking == NULL ||
        slot_idx >= io->async_tracking_cap) {
        return LITENPU_ERR_NULL_PTR;
    }
    dev = litenpu_exec_core_dev(core);
    runner = litenpu_exec_core_runner(core);
    tr = &io->async_tracking[slot_idx];
    rc = sess_prepare_input_binding(
        core, dev, io, runner, io_idx, in_view, share_reusable_staging,
        static_bump_off_io, run_in_out, &tr->ins[io_idx],
        prepack_out, allow_fuse);
    if (rc == LITENPU_OK && batch_mode &&
        !(allow_fuse && prepack_out != NULL &&
          (prepack_out->flags &
           (LITENPU_RUNNER_PREPACK_VIEW |
            LITENPU_RUNNER_PREPACK_STORAGE)) != 0u)) {
        rc = sess_batch_rebind_input_staging(core, &tr->ins[io_idx], run_in_out);
        if (rc == LITENPU_OK) {
            sess_batch_release_cache_pin(&tr->ins[io_idx]);
        }
    }
    return rc;
}

int litenpu_exec_io_slot_prepare_output(
    litenpu_exec_core_t *core,
    uint32_t slot_idx,
    uint32_t io_idx,
    litenpu_tensor_view_t *out_view,
    bool share_reusable_staging,
    bool batch_mode,
    size_t *static_bump_off_io,
    litenpu_runner_out_t *run_out_out)
{
    litenpu_exec_io_state_t *io;
    litenpu_exec_io_slot_tracking_t *tr;
    litenpu_device_t *dev;
    litenpu_runner_t *runner;
    int rc;

    if (core == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    io = litenpu_exec_core_state_io(core);
    if (io == NULL || io->async_tracking == NULL ||
        slot_idx >= io->async_tracking_cap) {
        return LITENPU_ERR_NULL_PTR;
    }
    dev = litenpu_exec_core_dev(core);
    runner = litenpu_exec_core_runner(core);
    tr = &io->async_tracking[slot_idx];
    rc = sess_prepare_output_binding(
        core, dev, io, runner, io_idx, out_view, true, share_reusable_staging,
        static_bump_off_io, run_out_out, &tr->outs[io_idx]);
    if (rc == LITENPU_OK && batch_mode) {
        rc = sess_batch_rebind_output_staging(core, &tr->outs[io_idx], run_out_out);
        if (rc == LITENPU_OK) {
            sess_batch_release_cache_pin(&tr->outs[io_idx]);
        }
    }
    return rc;
}

int litenpu_exec_io_slot_unpack_outputs(
    litenpu_exec_core_t *core, uint32_t slot_idx, uint32_t num_out)
{
    litenpu_exec_io_state_t *io;
    litenpu_exec_io_slot_tracking_t *tr;
    uint32_t i;
    int rc;

    if (core == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    io = litenpu_exec_core_state_io(core);
    if (io == NULL || io->async_tracking == NULL ||
        slot_idx >= io->async_tracking_cap) {
        return LITENPU_ERR_NULL_PTR;
    }
    tr = &io->async_tracking[slot_idx];
    for (i = 0u; i < num_out; ++i) {
        rc = sess_unpack_output_view(
            core, i, &tr->outs[i].view, tr->outs[i].staging_host,
            (uint64_t)tr->outs[i].staging_bytes,
            tr->outs[i].view_span_bytes,
            tr->outs[i].is_contiguous, tr->outs[i].needs_quant,
            tr->outs[i].layout_xform, tr->outs[i].elem_count,
            tr->outs[i].elem_bytes);
        if (rc != LITENPU_OK) {
            return rc;
        }
    }
    {
        uint64_t h2c_bytes = 0ULL;
        uint64_t c2h_bytes = 0ULL;
        uint32_t k;

        if (tr->ins != NULL) {
            for (k = 0u; k < tr->num_in; ++k) {
                if (tr->ins[k].staging_host != NULL) {
                    h2c_bytes += (uint64_t)tr->ins[k].staging_bytes;
                } else if (tr->ins[k].view.bo == NULL) {
                    h2c_bytes += tr->ins[k].view_span_bytes;
                }
            }
        }
        if (tr->outs != NULL) {
            for (k = 0u; k < num_out; ++k) {
                if (tr->outs[k].staging_host != NULL) {
                    c2h_bytes += (uint64_t)tr->outs[k].staging_bytes;
                } else if (tr->outs[k].view.bo == NULL) {
                    c2h_bytes += tr->outs[k].view_span_bytes;
                }
            }
        }
        litenpu_sync_inst_record_io_run(
            litenpu_exec_core_dev(core), h2c_bytes, c2h_bytes);
    }
    return LITENPU_OK;
}

static size_t sess_dyn_io_res_offset(size_t io_count, size_t desc_bytes)
{
    return sess_align_up_size(io_count * desc_bytes,
                              (size_t)LITENPU_SESSION_DYN_IO_ALIGN);
}


static sess_io_res_t *sess_dyn_in_res(litenpu_exec_core_t *core)
{
    size_t off;

    if (core == NULL || litenpu_exec_core_model(core) == NULL || litenpu_exec_io_dyn_run_ins(core) == NULL) {
        return NULL;
    }
    off = sess_dyn_io_res_offset((size_t)litenpu_model_num_inputs(litenpu_exec_core_model(core)),
                                 sizeof(litenpu_runner_in_t));
    return (sess_io_res_t *)(void *)((uint8_t *)litenpu_exec_io_dyn_run_ins(core) + off);
}


static sess_io_res_t *sess_dyn_out_res(litenpu_exec_core_t *core)
{
    size_t off;

    if (core == NULL || litenpu_exec_core_model(core) == NULL || litenpu_exec_io_dyn_run_outs(core) == NULL) {
        return NULL;
    }
    off = sess_dyn_io_res_offset((size_t)litenpu_model_num_outputs(litenpu_exec_core_model(core)),
                                 sizeof(litenpu_runner_out_t));
    return (sess_io_res_t *)(void *)((uint8_t *)litenpu_exec_io_dyn_run_outs(core) + off);
}


uint32_t sess_dtype_bytes(uint8_t dtype)
{
    switch ((litenpu_dtype_t)dtype) {
    case LITENPU_DTYPE_INT8:
    case LITENPU_DTYPE_UINT8:
        return 1u;
    case LITENPU_DTYPE_INT16:
    case LITENPU_DTYPE_FP16:
    case LITENPU_DTYPE_BF16:
        return 2u;
    case LITENPU_DTYPE_INT32:
    case LITENPU_DTYPE_FP32:
        return 4u;
    default:
        return 0u;
    }
}


static void sess_release_io_res_list(
    litenpu_device_t *dev,
    sess_io_res_t    *list,
    uint32_t          count)
{
    uint32_t i;
    if (list == NULL) {
        return;
    }
    for (i = 0u; i < count; ++i) {
        sess_io_res_t *r = &list[i];
        if (r->subview_bo != NULL && dev != NULL) {
            (void)litenpu_bo_free(dev, r->subview_bo);
            r->subview_bo = NULL;
        }
        if (r->ext_bo != NULL && r->ext_bo_owned && dev != NULL) {
            (void)litenpu_bo_free(dev, r->ext_bo);
            r->ext_bo = NULL;
        }
        if (r->staging_host != NULL && r->staging_owned &&
            dev != NULL && dev->hooks.host_free != NULL) {
            dev->hooks.host_free(dev->hooks.user_ctx, r->staging_host);
            r->staging_host = NULL;
        }
        if (r->staging_reuse) {
            r->staging_host  = NULL;
            r->staging_bytes = 0u;
            r->staging_reuse = false;
        }
        if (r->cache_entry != NULL) {
            litenpu_exec_shape_cache_pin_release(r->cache_entry);
            r->cache_entry = NULL;
        }
    }
}


static int sess_batch_rebind_input_staging(
    litenpu_exec_core_t    *core,
    sess_io_res_t        *res,
    litenpu_runner_in_t  *run_in)
{
    void  *tmp;
    void  *bank = NULL;
    size_t copy_bytes;
    int    rc;

    if (res == NULL || run_in == NULL || res->staging_host == NULL) {
        return LITENPU_OK;
    }
    tmp = res->staging_host;
    copy_bytes = (size_t)run_in->byte_size;
    if (copy_bytes == 0u) {
        copy_bytes = res->staging_bytes;
    }
    rc = sess_batch_stage_alloc(core, false,
                                (copy_bytes > 0u) ? copy_bytes : 1u, &bank);
    if (rc != LITENPU_OK) {
        return rc;
    }
    if (copy_bytes > 0u) {
        litenpu_drv_memcpy(bank, tmp, copy_bytes);
    }
    if (res->staging_owned && litenpu_exec_core_dev(core) != NULL &&
        litenpu_exec_core_dev(core)->hooks.host_free != NULL) {
        litenpu_exec_core_dev(core)->hooks.host_free(litenpu_exec_core_dev(core)->hooks.user_ctx, tmp);
    }
    res->staging_host  = bank;
    res->staging_bytes = copy_bytes;
    res->staging_owned = false;
    res->staging_reuse = false;
    run_in->data       = bank;
    return LITENPU_OK;
}


static int sess_batch_rebind_output_staging(
    litenpu_exec_core_t     *core,
    sess_io_res_t         *res,
    litenpu_runner_out_t  *run_out)
{
    void  *tmp;
    void  *bank = NULL;
    size_t need_bytes;
    int    rc;

    if (res == NULL || run_out == NULL || res->staging_host == NULL) {
        return LITENPU_OK;
    }
    tmp = res->staging_host;
    need_bytes = (size_t)run_out->byte_size;
    if (need_bytes == 0u) {
        need_bytes = res->staging_bytes;
    }
    need_bytes = sess_align_up_size(need_bytes, (size_t)LITENPU_ALIGN_BYTES);
    if (need_bytes == 0u) {
        need_bytes = (size_t)LITENPU_ALIGN_BYTES;
    }
    rc = sess_batch_stage_alloc(core, true, need_bytes, &bank);
    if (rc != LITENPU_OK) {
        return rc;
    }
    if (res->staging_owned && litenpu_exec_core_dev(core) != NULL &&
        litenpu_exec_core_dev(core)->hooks.host_free != NULL) {
        litenpu_exec_core_dev(core)->hooks.host_free(litenpu_exec_core_dev(core)->hooks.user_ctx, tmp);
    }
    res->staging_host  = bank;
    res->staging_bytes = need_bytes;
    res->staging_owned = false;
    res->staging_reuse = false;
    run_out->data      = bank;
    return LITENPU_OK;
}


static void sess_batch_release_cache_pin(sess_io_res_t *res)
{
    if (res == NULL || res->cache_entry == NULL) {
        return;
    }
    litenpu_exec_shape_cache_pin_release(res->cache_entry);
    res->cache_entry = NULL;
}


static int sess_alloc_static_staging_slice_locked(
    litenpu_exec_core_t *core,
    size_t            *bump_off_io,
    size_t             need_bytes,
    void             **ptr_out)
{
    uintptr_t base;
    size_t    total;
    size_t    cand_off;
    bool      moved;

    const litenpu_session_cfg_t *cfg = litenpu_exec_core_get_cfg(core);
    litenpu_exec_io_state_t *io = litenpu_exec_core_state_io(core);
    uint32_t async_cap;

    *ptr_out = NULL;
    if (cfg == NULL || cfg->static_staging_buf == NULL ||
        cfg->static_staging_bytes < need_bytes) {
        return LITENPU_ERR_NO_MEM;
    }
    base  = (uintptr_t)cfg->static_staging_buf;
    total = cfg->static_staging_bytes;
    {
        uintptr_t base_mis = base & ((uintptr_t)LITENPU_ALIGN_BYTES - 1u);
        size_t    init_pad = (base_mis == 0u) ? 0u : ((size_t)LITENPU_ALIGN_BYTES - (size_t)base_mis);
        if (*bump_off_io == 0u) {
            cand_off = init_pad;
        } else {
            uintptr_t cur = base + *bump_off_io;
            size_t    mis = (size_t)(cur & ((uintptr_t)LITENPU_ALIGN_BYTES - 1u));
            cand_off      = *bump_off_io + ((mis == 0u) ? 0u : ((size_t)LITENPU_ALIGN_BYTES - mis));
        }
    }

    do {
        uint32_t s;
        moved = false;
        if (cand_off > total || need_bytes > (total - cand_off)) {
            return LITENPU_ERR_NO_MEM;
        }
        async_cap = litenpu_exec_async_slot_cap(core);
        if (io == NULL || io->async_tracking == NULL || async_cap == 0u) {
            break;
        }
        for (s = 0u; s < async_cap && !moved; ++s) {
            const litenpu_exec_io_slot_tracking_t *tr;
            const sess_io_res_t     *lists[2];
            uint32_t                 cnts[2];
            uint32_t                 li;
            if (!litenpu_exec_async_slot_active(core, s)) {
                continue;
            }
            tr = &io->async_tracking[s];
            lists[0] = tr->ins;
            cnts[0]  = tr->num_in;
            lists[1] = tr->outs;
            cnts[1]  = tr->num_out;
            for (li = 0u; li < 2u && !moved; ++li) {
                uint32_t j;
                if (lists[li] == NULL) {
                    continue;
                }
                for (j = 0u; j < cnts[li]; ++j) {
                    uintptr_t p = (uintptr_t)lists[li][j].staging_host;
                    size_t    b = lists[li][j].staging_bytes;
                    if (p >= base && p < (base + total) && b > 0u) {
                        size_t s_off = (size_t)(p - base);
                        size_t s_end = (b <= (total - s_off)) ? (s_off + b) : total;
                        if (cand_off < s_end && s_off < (cand_off + need_bytes)) {
                            uintptr_t end_p = base + s_end;
                            size_t    mis   = (size_t)(end_p & ((uintptr_t)LITENPU_ALIGN_BYTES - 1u));
                            size_t    next  = s_end + ((mis == 0u) ? 0u : ((size_t)LITENPU_ALIGN_BYTES - mis));
                            if (next <= cand_off) {
                                return LITENPU_ERR_NO_MEM;
                            }
                            cand_off = next;
                            moved    = true;
                            break;
                        }
                    }
                }
            }
        }
    } while (moved);

    if (cand_off > total || need_bytes > (total - cand_off)) {
        return LITENPU_ERR_NO_MEM;
    }
    *ptr_out     = (void *)(base + cand_off);
    *bump_off_io = cand_off + need_bytes;
    return LITENPU_OK;
}


void *sess_view_host_ptr(const litenpu_tensor_view_t *view)
{
    if (view == NULL) {
        return NULL;
    }
    if (view->bo != NULL) {
        litenpu_mem_kind_t kind = litenpu_bo_memory_kind(view->bo);
        void *bo_host;

        if (!sess_mem_kind_has_host_access(kind)) {
            return NULL;
        }
        if (view->data != NULL) {
            return view->data;
        }
        bo_host = litenpu_bo_host_ptr(view->bo);
        if (bo_host != NULL &&
            (sizeof(size_t) >= 8u || view->bo_offset <= (uint64_t)(~(size_t)0u))) {
            return (void *)((uint8_t *)bo_host + (size_t)view->bo_offset);
        }
        return NULL;
    }
    return view->data;
}


static void sess_pack_strided(
    const litenpu_tensor_view_t *view,
    void                        *dst_contig,
    uint32_t                     elem_count,
    uint32_t                     elem_bytes)
{
    int64_t idx[LITENPU_TENSOR_MAX_DIMS];
    const uint8_t *src_base = (const uint8_t *)sess_view_host_ptr(view);
    uint8_t *dst = (uint8_t *)dst_contig;
    uint32_t ndim = view->ndim;
    uint32_t flat;
    uint32_t d;

    for (d = 0u; d < ndim; ++d) {
        idx[d] = 0;
    }

    for (flat = 0u; flat < elem_count; ++flat) {
        int64_t off = 0;
        for (d = 0u; d < ndim; ++d) {
            off += idx[d] * view->byte_strides[d];
        }
        {
            const uint8_t *s = src_base + (size_t)off;
            if (elem_bytes == 1u) {
                dst[0] = s[0];
            } else {
                litenpu_drv_memcpy(dst, s, (size_t)elem_bytes);
            }
        }
        dst += elem_bytes;

        for (d = ndim; d > 0u; --d) {
            uint32_t ax = d - 1u;
            idx[ax] += 1;
            if (idx[ax] < view->shape[ax]) {
                break;
            }
            idx[ax] = 0;
        }
    }
}


static void sess_unpack_strided(
    const void            *src_contig,
    litenpu_tensor_view_t *view,
    uint32_t               elem_count,
    uint32_t               elem_bytes)
{
    int64_t idx[LITENPU_TENSOR_MAX_DIMS];
    const uint8_t *src = (const uint8_t *)src_contig;
    uint8_t *dst_base = (uint8_t *)sess_view_host_ptr(view);
    uint32_t ndim = view->ndim;
    uint32_t flat;
    uint32_t d;

    for (d = 0u; d < ndim; ++d) {
        idx[d] = 0;
    }

    for (flat = 0u; flat < elem_count; ++flat) {
        int64_t off = 0;
        for (d = 0u; d < ndim; ++d) {
            off += idx[d] * view->byte_strides[d];
        }
        {
            uint8_t *dp = dst_base + (size_t)off;
            if (elem_bytes == 1u) {
                dp[0] = src[0];
            } else {
                litenpu_drv_memcpy(dp, src, (size_t)elem_bytes);
            }
        }
        src += elem_bytes;

        for (d = ndim; d > 0u; --d) {
            uint32_t ax = d - 1u;
            idx[ax] += 1;
            if (idx[ax] < view->shape[ax]) {
                break;
            }
            idx[ax] = 0;
        }
    }
}


static void sess_pack_layout_to_nhwc(
    const litenpu_tensor_view_t *view,
    void                        *dst_contig,
    uint32_t                     elem_bytes,
    uint8_t                      layout_xform)
{
    const uint8_t *src_base = (const uint8_t *)sess_view_host_ptr(view);
    uint8_t       *dst      = (uint8_t *)dst_contig;

    if (layout_xform == (uint8_t)LITENPU_EXEC_LAYOUT_XFORM_NCHW_NHWC) {
        bool   all_zero = (view->byte_strides[0] == 0 && view->byte_strides[1] == 0 &&
                           view->byte_strides[2] == 0 && view->byte_strides[3] == 0);
        size_t N  = (size_t)view->shape[0];
        size_t C  = (size_t)view->shape[1];
        size_t H  = (size_t)view->shape[2];
        size_t W  = (size_t)view->shape[3];
        size_t s3 = all_zero ? (size_t)elem_bytes : (size_t)view->byte_strides[3];
        size_t s2 = all_zero ? (W * s3)           : (size_t)view->byte_strides[2];
        size_t s1 = all_zero ? (H * s2)           : (size_t)view->byte_strides[1];
        size_t s0 = all_zero ? (C * s1)           : (size_t)view->byte_strides[0];
        size_t n, h, w, c;

        for (n = 0u; n < N; ++n) {
            size_t off_n = n * s0;
            for (h = 0u; h < H; ++h) {
                size_t off_nh = off_n + (h * s2);
                for (w = 0u; w < W; ++w) {
                    size_t off_nhw = off_nh + (w * s3);
                    for (c = 0u; c < C; ++c) {
                        const uint8_t *sp = src_base + off_nhw + (c * s1);
                        if (elem_bytes == 1u) {
                            dst[0] = sp[0];
                            dst += 1u;
                        } else {
                            litenpu_drv_memcpy(dst, sp, (size_t)elem_bytes);
                            dst += (size_t)elem_bytes;
                        }
                    }
                }
            }
        }
    } else if (layout_xform == (uint8_t)LITENPU_EXEC_LAYOUT_XFORM_NCL_NLC) {
        bool   all_zero = (view->byte_strides[0] == 0 && view->byte_strides[1] == 0 &&
                           view->byte_strides[2] == 0);
        size_t N  = (size_t)view->shape[0];
        size_t C  = (size_t)view->shape[1];
        size_t L  = (size_t)view->shape[2];
        size_t s2 = all_zero ? (size_t)elem_bytes : (size_t)view->byte_strides[2];
        size_t s1 = all_zero ? (L * s2)           : (size_t)view->byte_strides[1];
        size_t s0 = all_zero ? (C * s1)           : (size_t)view->byte_strides[0];
        size_t n, l, c;

        for (n = 0u; n < N; ++n) {
            size_t off_n = n * s0;
            for (l = 0u; l < L; ++l) {
                size_t off_nl = off_n + (l * s2);
                for (c = 0u; c < C; ++c) {
                    const uint8_t *sp = src_base + off_nl + (c * s1);
                    if (elem_bytes == 1u) {
                        dst[0] = sp[0];
                        dst += 1u;
                    } else {
                        litenpu_drv_memcpy(dst, sp, (size_t)elem_bytes);
                        dst += (size_t)elem_bytes;
                    }
                }
            }
        }
    }
}


static void sess_unpack_nhwc_to_layout(
    const void            *src_contig,
    litenpu_tensor_view_t *view,
    uint32_t               elem_bytes,
    uint8_t                layout_xform)
{
    const uint8_t *src      = (const uint8_t *)src_contig;
    uint8_t       *dst_base = (uint8_t *)sess_view_host_ptr(view);

    if (layout_xform == (uint8_t)LITENPU_EXEC_LAYOUT_XFORM_NCHW_NHWC) {
        bool   all_zero = (view->byte_strides[0] == 0 && view->byte_strides[1] == 0 &&
                           view->byte_strides[2] == 0 && view->byte_strides[3] == 0);
        size_t N  = (size_t)view->shape[0];
        size_t C  = (size_t)view->shape[1];
        size_t H  = (size_t)view->shape[2];
        size_t W  = (size_t)view->shape[3];
        size_t s3 = all_zero ? (size_t)elem_bytes : (size_t)view->byte_strides[3];
        size_t s2 = all_zero ? (W * s3)           : (size_t)view->byte_strides[2];
        size_t s1 = all_zero ? (H * s2)           : (size_t)view->byte_strides[1];
        size_t s0 = all_zero ? (C * s1)           : (size_t)view->byte_strides[0];
        size_t n, h, w, c;

        for (n = 0u; n < N; ++n) {
            size_t off_n = n * s0;
            for (h = 0u; h < H; ++h) {
                size_t off_nh = off_n + (h * s2);
                for (w = 0u; w < W; ++w) {
                    size_t off_nhw = off_nh + (w * s3);
                    for (c = 0u; c < C; ++c) {
                        uint8_t *dp = dst_base + off_nhw + (c * s1);
                        if (elem_bytes == 1u) {
                            dp[0] = src[0];
                            src += 1u;
                        } else {
                            litenpu_drv_memcpy(dp, src, (size_t)elem_bytes);
                            src += (size_t)elem_bytes;
                        }
                    }
                }
            }
        }
    } else if (layout_xform == (uint8_t)LITENPU_EXEC_LAYOUT_XFORM_NCL_NLC) {
        bool   all_zero = (view->byte_strides[0] == 0 && view->byte_strides[1] == 0 &&
                           view->byte_strides[2] == 0);
        size_t N  = (size_t)view->shape[0];
        size_t C  = (size_t)view->shape[1];
        size_t L  = (size_t)view->shape[2];
        size_t s2 = all_zero ? (size_t)elem_bytes : (size_t)view->byte_strides[2];
        size_t s1 = all_zero ? (L * s2)           : (size_t)view->byte_strides[1];
        size_t s0 = all_zero ? (C * s1)           : (size_t)view->byte_strides[0];
        size_t n, l, c;

        for (n = 0u; n < N; ++n) {
            size_t off_n = n * s0;
            for (l = 0u; l < L; ++l) {
                size_t off_nl = off_n + (l * s2);
                for (c = 0u; c < C; ++c) {
                    uint8_t *dp = dst_base + off_nl + (c * s1);
                    if (elem_bytes == 1u) {
                        dp[0] = src[0];
                        src += 1u;
                    } else {
                        litenpu_drv_memcpy(dp, src, (size_t)elem_bytes);
                        src += (size_t)elem_bytes;
                    }
                }
            }
        }
    }
}


static int sess_prepare_input_binding(
    litenpu_exec_core_t                 *core,
    litenpu_device_t                    *dev,
    litenpu_exec_io_state_t             *io,
    litenpu_runner_t                    *runner,
    uint32_t                           io_idx,
    const litenpu_tensor_view_t       *in_view,
    bool                               share_reusable_staging,
    size_t                            *static_bump_off_io,
    litenpu_runner_in_t               *run_in_out,
    sess_io_res_t                     *io_res,
    litenpu_runner_prepack_binding_t  *prepack_out,
    bool                               allow_fuse)
{
    const litenpu_io_info_t *info;
    void *host_p;
    int rc;

    litenpu_drv_memzero(io_res, sizeof(*io_res));
    if (prepack_out != NULL) {
        litenpu_drv_memzero(prepack_out, sizeof(*prepack_out));
    }
    info = ltr_runner_input_info(runner, io_idx);
    if (info == NULL) {
        rc = LITENPU_ERR_BOUNDS;
        litenpu_exec_error_session_set(core, "Failed to query runner input info", rc);
        return rc;
    }
    {
        bool     prepack = false;
        uint32_t storage_b = info->byte_size;
        uint32_t prepack_rows = 0u;
        uint32_t prepack_ch = 0u;
        rc = sess_acquire_io_spec(
            core, dev, io, runner, 0u, (uint8_t)io_idx, in_view, info, false,
            share_reusable_staging, allow_fuse && prepack_out != NULL,
            static_bump_off_io, io_res,
            &prepack, &storage_b, &prepack_rows, &prepack_ch);
        if (rc != LITENPU_OK) {
            return rc;
        }

        host_p = sess_view_host_ptr(in_view);
        if (prepack) {
            float        eff_scale = 0.0f;
            int32_t      eff_zp    = 0;
            uint32_t     native_storage = 0u;
            int          native = sess_view_native_prepack_check(
                in_view, info, &native_storage);

            if (native > 0 && native_storage == storage_b) {
                /* Caller BO already holds legal padded/permuted storage bytes;
                 * skip prepack and bind/copy the storage image directly. */
                if (io_res->needs_quant ||
                    io_res->layout_xform != (uint8_t)LITENPU_EXEC_LAYOUT_XFORM_NONE ||
                    !io_res->is_contiguous) {
                    litenpu_exec_error_session_set(core, "Native prepacked storage view metadata mismatch",
                                   LITENPU_ERR_BAD_ABI);
                    return LITENPU_ERR_BAD_ABI;
                }
                if (in_view->bo != NULL &&
                    sess_mem_kind_is_device_resident(litenpu_bo_memory_kind(in_view->bo))) {
                    litenpu_exec_error_session_set(
                        core,
                        "DEVICE_ONLY BO does not support host prepack or prepacked storage staging",
                        LITENPU_ERR_UNSUPPORTED_OP);
                    return LITENPU_ERR_UNSUPPORTED_OP;
                }
                if (host_p == NULL) {
                    litenpu_exec_error_session_set(core, "Native prepacked storage BO has no host pointer",
                                   LITENPU_ERR_NULL_PTR);
                    return LITENPU_ERR_NULL_PTR;
                }
                run_in_out->data      = host_p;
                run_in_out->byte_size = storage_b;
                run_in_out->bo_opt    = NULL;
                if (allow_fuse && prepack_out != NULL) {
                    if (in_view->bo_offset == 0ULL) {
                        run_in_out->bo_opt = in_view->bo;
                    } else {
                        rc = litenpu_bo_subview(
                            dev,
                            in_view->bo,
                            in_view->bo_offset,
                            (uint64_t)storage_b,
                            &io_res->subview_bo);
                        if (rc != LITENPU_OK) {
                            litenpu_exec_error_session_set(core, "Failed to create prepacked input BO subview", rc);
                            return rc;
                        }
                        io_res->subview_bo->reserved = (uint8_t)LITENPU_BO_TAG_SESSION_SUBVIEW;
                        run_in_out->bo_opt = io_res->subview_bo;
                    }
                    prepack_out->view           = NULL;
                    prepack_out->src            = (const uint8_t *)host_p;
                    prepack_out->storage_bytes  = storage_b;
                    prepack_out->flags          = LITENPU_RUNNER_PREPACK_STORAGE;
                    prepack_out->src_elem_bytes = 1u;
                    prepack_out->scale          = 0.0f;
                    prepack_out->zero_point     = 0;
                }
                return LITENPU_OK;
            }

            if (io_res->needs_quant) {
                rc = sess_resolve_quant_params(in_view, info, &eff_scale, &eff_zp);
                if (rc != LITENPU_OK) {
                    litenpu_exec_error_session_set(core, "Invalid quantization scale <= 0 for FP32 input", rc);
                    return rc;
                }
            }
            if (allow_fuse && prepack_out != NULL) {
                /* Stage the prepack directly into runner workspace: runner
                 * applies the approved layout primitive on the validated view
                 * descriptor with no intermediate staging write/copy. */
                if (in_view->bo != NULL &&
                    sess_mem_kind_is_device_resident(litenpu_bo_memory_kind(in_view->bo))) {
                    litenpu_exec_error_session_set(
                        core,
                        "DEVICE_ONLY BO does not support host input prepack",
                        LITENPU_ERR_UNSUPPORTED_OP);
                    return LITENPU_ERR_UNSUPPORTED_OP;
                }
                if (host_p == NULL) {
                    litenpu_exec_error_session_set(core, "Staged/quantized/prepack tensor view requires host data pointer",
                                   LITENPU_ERR_NULL_PTR);
                    return LITENPU_ERR_NULL_PTR;
                }
                prepack_out->view = &io_res->view;
                prepack_out->src = (const uint8_t *)host_p;
                prepack_out->storage_bytes = storage_b;
                prepack_out->flags = LITENPU_RUNNER_PREPACK_VIEW |
                    (io_res->needs_quant ? LITENPU_RUNNER_PREPACK_NEEDS_QUANT : 0u) |
                    (io_res->is_contiguous ? LITENPU_RUNNER_PREPACK_CONTIG : 0u) |
                    (((uint32_t)io_res->layout_xform & 3u) << LITENPU_RUNNER_PREPACK_XFORM_SHIFT);
                prepack_out->src_elem_bytes = io_res->elem_bytes;
                prepack_out->scale = eff_scale;
                prepack_out->zero_point = eff_zp;
                run_in_out->data      = host_p;
                run_in_out->byte_size = info->byte_size;
                run_in_out->bo_opt    = NULL;
                return LITENPU_OK;
            }
            if (io_res->staging_host == NULL || io_res->staging_bytes < (size_t)storage_b) {
                litenpu_exec_error_session_set(core, "Prepack staging buffer unavailable or too small", LITENPU_ERR_NO_MEM);
                return LITENPU_ERR_NO_MEM;
            }
            rc = sess_prepack_input_view_meta(
                in_view, info, io_res->is_contiguous, io_res->needs_quant,
                io_res->layout_xform, eff_scale, eff_zp,
                prepack_rows, prepack_ch, io_res->staging_host);
            if (rc != LITENPU_OK) {
                litenpu_exec_error_session_set(core, "Input channel-prepack/layout conversion failed", rc);
                return rc;
            }
            run_in_out->data      = io_res->staging_host;
            run_in_out->byte_size = storage_b;
            run_in_out->bo_opt    = NULL;
            return LITENPU_OK;
        }
    }
    if (in_view->bo != NULL && io_res->is_contiguous && !io_res->needs_quant &&
        io_res->layout_xform == (uint8_t)LITENPU_EXEC_LAYOUT_XFORM_NONE) {
        litenpu_mem_kind_t        bo_kind = litenpu_bo_memory_kind(in_view->bo);
        bool                      is_dev_res = sess_mem_kind_is_device_resident(bo_kind);
        bool                      is_state_inout =
            (info->direction == (uint8_t)LITENPU_IO_DIR_STATE_INOUT);
        litenpu_liveness_result_t lv;
        litenpu_bo_t             *eff_bo;

        if (is_dev_res) {
            rc = sess_check_device_resident_plan(core, runner, info, bo_kind, false);
            if (rc != LITENPU_OK) {
                return rc;
            }
        }
        if (bo_kind == LITENPU_MEM_KIND_IMPORTED_USERPTR &&
            dev != NULL && dev->num_cores > 0u &&
            dev->cores[0].caps.mem_is_device_local != 0u) {
            litenpu_exec_error_session_set(
                core,
                "IMPORTED_USERPTR input BO unsupported on device-local VRAM backend",
                LITENPU_ERR_UNSUPPORTED_OP);
            return LITENPU_ERR_UNSUPPORTED_OP;
        }
        if (is_state_inout) {
            rc = sess_check_state_inout_plan(core, runner);
            if (rc != LITENPU_OK) {
                return rc;
            }
        }
        if (!sess_eval_direct_liveness(core, 0u, io_idx, in_view, info, io_res,
                                       false, !(is_dev_res || is_state_inout), &lv)) {
            int lrc = litenpu_liveness_reason_rc(lv.reason_code);
            if ((is_dev_res || is_state_inout) &&
                (lrc == LITENPU_OK || lrc == LITENPU_ERR_BAD_PLAN)) {
                lrc = LITENPU_ERR_UNSUPPORTED_OP;
            }
            litenpu_exec_error_session_set(core, lv.reason != NULL ? lv.reason
                                                   : "Direct input BO rejected by liveness",
                           lrc != LITENPU_OK ? lrc : LITENPU_ERR_UNSUPPORTED_OP);
            return (lrc != LITENPU_OK) ? lrc : LITENPU_ERR_UNSUPPORTED_OP;
        }
        if (is_state_inout &&
            ((lv.flags & (uint32_t)LITENPU_LIVENESS_FLAG_STATE_INOUT) == 0u ||
             lv.reason_code != (int)LITENPU_LIVENESS_REASON_OK)) {
            litenpu_exec_error_session_set(
                core,
                lv.reason != NULL ? lv.reason
                                  : "STATE_INOUT input binding failed static liveness admission",
                LITENPU_ERR_UNSUPPORTED_OP);
            return LITENPU_ERR_UNSUPPORTED_OP;
        }
        if (is_dev_res &&
            (litenpu_runner_num_inputs(runner) != 1u || io_idx != 0u)) {
            litenpu_exec_error_session_set(
                core,
                "DEVICE_ONLY input BO requires host staging on multi-input model (unsupported)",
                LITENPU_ERR_UNSUPPORTED_OP);
            return LITENPU_ERR_UNSUPPORTED_OP;
        }
        if (in_view->bo_offset == 0ULL &&
            (!is_state_inout ||
             litenpu_bo_size(in_view->bo) == (uint64_t)info->byte_size)) {
            eff_bo = in_view->bo;
        } else {
            rc = litenpu_bo_subview(
                dev,
                in_view->bo,
                in_view->bo_offset,
                (uint64_t)info->byte_size,
                &io_res->subview_bo
            );
            if (rc != LITENPU_OK) {
                litenpu_exec_error_session_set(core, "Failed to create input BO subview", rc);
                return rc;
            }
            io_res->subview_bo->reserved = (uint8_t)LITENPU_BO_TAG_SESSION_SUBVIEW;
            eff_bo = io_res->subview_bo;
        }
        if (is_dev_res &&
            !runner_direct_io_eligible(runner, false, false, io_idx, info,
                                       eff_bo, NULL, NULL)) {
            litenpu_exec_error_session_set(
                core,
                "DEVICE_ONLY input BO requires host staging (direct-IO path unavailable)",
                LITENPU_ERR_UNSUPPORTED_OP);
            return LITENPU_ERR_UNSUPPORTED_OP;
        }
        if (is_state_inout &&
            litenpu_runner_num_inputs(runner) == 1u &&
            litenpu_runner_num_outputs(runner) == 1u &&
            !runner_direct_io_eligible(runner, false, false, io_idx, info,
                                       eff_bo, host_p, NULL)) {
            litenpu_exec_error_session_set(
                core,
                "STATE_INOUT input BO ineligible for direct-IO (host staging forbidden)",
                LITENPU_ERR_UNSUPPORTED_OP);
            return LITENPU_ERR_UNSUPPORTED_OP;
        }
        run_in_out->bo_opt    = eff_bo;
        run_in_out->data      = host_p;
        run_in_out->byte_size = info->byte_size;
        return LITENPU_OK;
    }

    if (info->direction == (uint8_t)LITENPU_IO_DIR_STATE_INOUT) {
        litenpu_exec_error_session_set(
            core,
            "STATE_INOUT input binding requires native contiguous HOST_VISIBLE BO (host staging unsupported)",
            LITENPU_ERR_UNSUPPORTED_OP);
        return LITENPU_ERR_UNSUPPORTED_OP;
    }

    if (in_view->bo != NULL &&
        !sess_mem_kind_has_host_access(litenpu_bo_memory_kind(in_view->bo))) {
        litenpu_exec_error_session_set(
            core,
            "DEVICE_ONLY input BO does not support host staging, quantization, or layout transform",
            LITENPU_ERR_UNSUPPORTED_OP);
        return LITENPU_ERR_UNSUPPORTED_OP;
    }

    if (in_view->bo == NULL &&
        sess_is_zero_copy_eligible(core, 0u, io_idx, in_view, info,
                                   io_res->is_contiguous, io_res->needs_quant,
                                   io_res->layout_xform, NULL)) {
        litenpu_bo_t *ext_bo = NULL;
        rc = sess_import_or_reuse_ext_bo(
            core,
            io_res,
            LITENPU_BO_INPUT,
            in_view->data,
            in_view->phys_addr,
            info->byte_size,
            &ext_bo
        );
        if (rc != LITENPU_OK) {
            litenpu_exec_error_session_set(core, "Zero-copy input BO import failed", rc);
            return rc;
        }
        run_in_out->data      = in_view->data;
        run_in_out->byte_size = info->byte_size;
        run_in_out->bo_opt    = ext_bo;
        return LITENPU_OK;
    }

    if (io_res->is_contiguous && !io_res->needs_quant &&
        io_res->layout_xform == (uint8_t)LITENPU_EXEC_LAYOUT_XFORM_NONE) {
        run_in_out->data      = host_p;
        run_in_out->byte_size = info->byte_size;
        run_in_out->bo_opt    = NULL;
        return LITENPU_OK;
    }

    if (io_res->needs_quant) {
        float eff_scale = 0.0f;
        int32_t eff_zp = 0;

        rc = sess_resolve_quant_params(in_view, info, &eff_scale, &eff_zp);
        if (rc != LITENPU_OK) {
            litenpu_exec_error_session_set(core, "Invalid quantization scale <= 0 for FP32 input", rc);
            return rc;
        }
        if (io_res->is_contiguous && io_res->layout_xform == (uint8_t)LITENPU_EXEC_LAYOUT_XFORM_NONE) {
            rc = litenpu_cpu_quantize_f32(
                (const float *)host_p,
                io_res->staging_host,
                (size_t)io_res->elem_count,
                eff_scale,
                eff_zp,
                (litenpu_dtype_t)info->dtype
            );
        } else {
            uint32_t dims[LP_MAX_DIMS];
            uint64_t strides[LP_MAX_DIMS];
            uint32_t d;

            if (host_p == NULL || io_res->staging_host == NULL) {
                litenpu_exec_error_session_set(core, "Input FP32 quantization failed", LITENPU_ERR_NULL_PTR);
                return LITENPU_ERR_NULL_PTR;
            }
            if (in_view->ndim == 0u || in_view->ndim > LP_MAX_DIMS) {
                litenpu_exec_error_session_set(core, "Input FP32 quantization failed", LITENPU_ERR_INVALID_ARG);
                return LITENPU_ERR_INVALID_ARG;
            }
            for (d = 0u; d < in_view->ndim; ++d) {
                dims[d]    = (uint32_t)in_view->shape[d];
                strides[d] = (uint64_t)in_view->byte_strides[d];
            }
            rc = lp_layout_quantize_f32_strided(
                (const uint8_t *)host_p,
                in_view->ndim,
                dims,
                strides,
                (lp_layout_xform_t)io_res->layout_xform,
                (uint8_t *)io_res->staging_host,
                (uint64_t)io_res->staging_bytes,
                info->dtype,
                eff_scale,
                eff_zp
            );
        }
        if (rc != LITENPU_OK) {
            litenpu_exec_error_session_set(core, "Input FP32 quantization failed", rc);
            return rc;
        }
    } else if (io_res->layout_xform != (uint8_t)LITENPU_EXEC_LAYOUT_XFORM_NONE) {
        sess_pack_layout_to_nhwc(in_view, io_res->staging_host, io_res->elem_bytes, io_res->layout_xform);
    } else {
        sess_pack_strided(in_view, io_res->staging_host, io_res->elem_count, io_res->elem_bytes);
    }

    run_in_out->data      = io_res->staging_host;
    run_in_out->byte_size = info->byte_size;
    run_in_out->bo_opt    = NULL;
    return LITENPU_OK;
}


static int sess_unpack_output_view(
    litenpu_exec_core_t     *core,
    uint32_t               io_idx,
    litenpu_tensor_view_t *out_view,
    const void            *staging_host,
    uint64_t               staging_bytes,
    uint64_t               dst_span_bytes,
    bool                   is_contig,
    bool                   needs_quant,
    uint8_t                layout_xform,
    uint32_t               elem_count,
    uint32_t               elem_bytes)
{
    int rc;
    if (is_contig && !needs_quant && layout_xform == (uint8_t)LITENPU_EXEC_LAYOUT_XFORM_NONE) {
        return LITENPU_OK;
    }
    if (out_view != NULL && out_view->bo != NULL &&
        !sess_mem_kind_has_host_access(litenpu_bo_memory_kind(out_view->bo))) {
        litenpu_exec_error_session_set(
            core,
            "DEVICE_ONLY output BO does not support host unpack, dequantization, or layout transform",
            LITENPU_ERR_UNSUPPORTED_OP);
        return LITENPU_ERR_UNSUPPORTED_OP;
    }
    if (needs_quant) {
        const litenpu_io_info_t *info;
        float eff_scale = 0.0f;
        int32_t eff_zp = 0;

        info = ltr_runner_output_info(litenpu_exec_core_runner(core), io_idx);
        if (info == NULL) {
            rc = LITENPU_ERR_BOUNDS;
            litenpu_exec_error_session_set(core, "Failed to query output info for dequantize", rc);
            return rc;
        }
        rc = sess_resolve_quant_params(out_view, info, &eff_scale, &eff_zp);
        if (rc != LITENPU_OK) {
            litenpu_exec_error_session_set(core, "Invalid quantization scale <= 0 for FP32 output", rc);
            return rc;
        }
        if (is_contig && layout_xform == (uint8_t)LITENPU_EXEC_LAYOUT_XFORM_NONE) {
            float *f32_dst = (float *)sess_view_host_ptr(out_view);
            rc = litenpu_cpu_dequantize_f32(
                staging_host,
                f32_dst,
                (size_t)elem_count,
                eff_scale,
                eff_zp,
                (litenpu_dtype_t)info->dtype
            );
        } else {
            uint32_t dims[LP_MAX_DIMS];
            uint64_t strides[LP_MAX_DIMS];
            uint32_t d;

            if (out_view == NULL || out_view->ndim == 0u ||
                out_view->ndim > (uint32_t)LP_MAX_DIMS) {
                litenpu_exec_error_session_set(core, "Output FP32 dequantization failed",
                               LITENPU_ERR_INVALID_ARG);
                return LITENPU_ERR_INVALID_ARG;
            }
            for (d = 0u; d < out_view->ndim; ++d) {
                dims[d]    = (uint32_t)out_view->shape[d];
                strides[d] = (uint64_t)out_view->byte_strides[d];
            }
            rc = lp_layout_dequantize_f32_strided(
                (const uint8_t *)staging_host,
                staging_bytes,
                out_view->ndim,
                dims,
                strides,
                (lp_layout_xform_t)layout_xform,
                (uint8_t *)sess_view_host_ptr(out_view),
                dst_span_bytes,
                info->dtype,
                eff_scale,
                eff_zp
            );
        }
        if (rc != LITENPU_OK) {
            litenpu_exec_error_session_set(core, "Output FP32 dequantization failed", rc);
            return rc;
        }
    } else if (layout_xform != (uint8_t)LITENPU_EXEC_LAYOUT_XFORM_NONE) {
        sess_unpack_nhwc_to_layout(staging_host, out_view, elem_bytes, layout_xform);
    } else {
        sess_unpack_strided(staging_host, out_view, elem_count, elem_bytes);
    }
    return LITENPU_OK;
}


static bool sess_mul_u64(uint64_t a, uint64_t b, uint64_t *out)
{
    uint64_t a_lo = a & 0xFFFFFFFFULL;
    uint64_t a_hi = a >> 32;
    uint64_t b_lo = b & 0xFFFFFFFFULL;
    uint64_t b_hi = b >> 32;
    uint64_t p0, p1, p2, mid;
    if (a_hi != 0ULL && b_hi != 0ULL) {
        return false;
    }
    p0  = a_lo * b_lo;
    p1  = a_hi * b_lo;
    p2  = a_lo * b_hi;
    mid = p1 + p2;
    if (mid < p1 || mid > 0xFFFFFFFFULL) {
        return false;
    }
    mid <<= 32;
    if (p0 + mid < p0) {
        return false;
    }
    *out = p0 + mid;
    return true;
}


int sess_view_native_prepack_check(
    const litenpu_tensor_view_t *view,
    const litenpu_io_info_t     *info,
    uint32_t                    *storage_out)
{
    uint32_t storage = 0u;
    uint64_t count = 1ULL;
    bool     all_zero = true;
    uint32_t d;

    if (storage_out != NULL) {
        *storage_out = 0u;
    }
    if (view == NULL || info == NULL || view->bo == NULL ||
        view->layout != (uint8_t)LITENPU_IO_LAYOUT_RAW ||
        view->dtype != info->dtype ||
        info->prepack_kind == (uint8_t)LITENPU_IO_PREPACK_NONE ||
        (info->dtype != (uint8_t)LITENPU_DTYPE_INT8 &&
         info->dtype != (uint8_t)LITENPU_DTYPE_UINT8)) {
        return 0;
    }
    if (lp_layout_io_storage_bytes(
            info->prepack_kind, info->dtype, info->ndim, info->shape,
            info->layout, info->row_stride_bytes, info->byte_size,
            &storage) != LITENPU_OK || storage == 0u) {
        return 0;
    }
    if (view->ndim == 0u || view->ndim > LITENPU_TENSOR_MAX_DIMS) {
        return 0;
    }
    for (d = 0u; d < view->ndim; ++d) {
        if (view->shape[d] <= 0 || view->shape[d] > 0x7FFFFFFFLL) {
            return 0;
        }
        if (!sess_mul_u64(count, (uint64_t)view->shape[d], &count) ||
            count > 0xFFFFFFFFULL) {
            return 0;
        }
        if (view->byte_strides[d] != 0) {
            all_zero = false;
        }
    }
    if (count != (uint64_t)storage) {
        return 0;
    }
    if (!all_zero) {
        int64_t expected = 1;
        for (d = view->ndim; d > 0u; --d) {
            uint32_t ax = d - 1u;
            if (view->byte_strides[ax] < 0) {
                return -1;
            }
            if (view->shape[ax] > 1 &&
                view->byte_strides[ax] != expected) {
                return -1;
            }
            if (view->shape[ax] > 1) {
                uint64_t next_exp = 0ULL;
                if (!sess_mul_u64((uint64_t)expected,
                                  (uint64_t)view->shape[ax], &next_exp) ||
                    next_exp > 0x7FFFFFFFFFFFFFFFULL) {
                    return -1;
                }
                expected = (int64_t)next_exp;
            }
        }
    }
    if (storage_out != NULL) {
        *storage_out = storage;
    }
    return 1;
}


static uint8_t sess_explicit_layout_shape_mismatch(
    const litenpu_tensor_view_t *view,
    const litenpu_io_info_t     *info)
{
    uint32_t d;
    bool     explicit_nchw;
    bool     explicit_ncl;

    explicit_nchw = (view->layout == (uint8_t)LITENPU_IO_LAYOUT_NCHW) ||
                    (view->layout == (uint8_t)LITENPU_IO_LAYOUT_LOGICAL);
    explicit_ncl  = (view->layout == (uint8_t)LITENPU_IO_LAYOUT_NCL) ||
                    (view->layout == (uint8_t)LITENPU_IO_LAYOUT_LOGICAL);

    if (info->layout == (uint8_t)LITENPU_IO_LAYOUT_NCHW && explicit_nchw &&
        info->shape[1] > 1u &&
        ((uint64_t)info->shape[2] * (uint64_t)info->shape[3]) > 1ULL) {
        bool match = (view->ndim == 4u);
        for (d = 0u; match && d < 4u; ++d) {
            match = (view->shape[d] == (int64_t)info->shape[d]);
        }
        if (!match) {
            return (uint8_t)LITENPU_IO_LAYOUT_NCHW;
        }
    }
    if (info->layout == (uint8_t)LITENPU_IO_LAYOUT_NCL && explicit_ncl &&
        info->shape[1] > 1u && info->shape[2] > 1u) {
        bool match = (view->ndim == 3u);
        for (d = 0u; match && d < 3u; ++d) {
            match = (view->shape[d] == (int64_t)info->shape[d]);
        }
        if (!match) {
            return (uint8_t)LITENPU_IO_LAYOUT_NCL;
        }
    }
    return (uint8_t)LITENPU_IO_LAYOUT_RAW;
}


uint8_t sess_detect_layout_xform(
    const litenpu_tensor_view_t *view,
    const litenpu_io_info_t     *info,
    bool                         needs_quant)
{
    bool want_logical;
    if (view == NULL || info == NULL) {
        return (uint8_t)LITENPU_EXEC_LAYOUT_XFORM_NONE;
    }
    if (view->layout == (uint8_t)LITENPU_IO_LAYOUT_NHWC) {
        return (uint8_t)LITENPU_EXEC_LAYOUT_XFORM_NONE;
    }
    want_logical = (view->layout == (uint8_t)LITENPU_IO_LAYOUT_LOGICAL) ||
                   (view->layout == (uint8_t)LITENPU_IO_LAYOUT_RAW && needs_quant);
    if (info->layout == (uint8_t)LITENPU_IO_LAYOUT_NCHW &&
        (view->layout == (uint8_t)LITENPU_IO_LAYOUT_NCHW || want_logical) &&
        view->ndim == 4u &&
        view->shape[0] == (int64_t)info->shape[0] &&
        view->shape[1] == (int64_t)info->shape[1] &&
        view->shape[2] == (int64_t)info->shape[2] &&
        view->shape[3] == (int64_t)info->shape[3] &&
        info->shape[1] > 1u &&
        ((uint64_t)info->shape[2] * (uint64_t)info->shape[3]) > 1ULL) {
        return (uint8_t)LITENPU_EXEC_LAYOUT_XFORM_NCHW_NHWC;
    }
    if (info->layout == (uint8_t)LITENPU_IO_LAYOUT_NCL &&
        (view->layout == (uint8_t)LITENPU_IO_LAYOUT_NCL || want_logical) &&
        view->ndim == 3u &&
        view->shape[0] == (int64_t)info->shape[0] &&
        view->shape[1] == (int64_t)info->shape[1] &&
        view->shape[2] == (int64_t)info->shape[2] &&
        info->shape[1] > 1u &&
        info->shape[2] > 1u) {
        return (uint8_t)LITENPU_EXEC_LAYOUT_XFORM_NCL_NLC;
    }
    return (uint8_t)LITENPU_EXEC_LAYOUT_XFORM_NONE;
}


static bool sess_view_shape_matches_info(
    const litenpu_io_info_t     *info,
    const litenpu_tensor_view_t *view)
{
    uint32_t d;
    bool exact;

    if (info->ndim == 0u || info->ndim > 4u) {
        return false;
    }
    exact = (view->ndim == (uint32_t)info->ndim);
    for (d = 0u; exact && d < (uint32_t)info->ndim; ++d) {
        exact = (view->shape[d] == (int64_t)info->shape[d]);
    }
    if (exact) {
        return true;
    }
    if (view->layout != (uint8_t)LITENPU_IO_LAYOUT_RAW &&
        view->layout != (uint8_t)LITENPU_IO_LAYOUT_NHWC) {
        return false;
    }
    if (info->layout == (uint8_t)LITENPU_IO_LAYOUT_NCHW &&
        info->ndim == 4u && view->ndim == 4u) {
        return (view->shape[0] == (int64_t)info->shape[0] &&
                view->shape[1] == (int64_t)info->shape[2] &&
                view->shape[2] == (int64_t)info->shape[3] &&
                view->shape[3] == (int64_t)info->shape[1]);
    }
    if (info->layout == (uint8_t)LITENPU_IO_LAYOUT_NCL &&
        info->ndim == 3u && view->ndim == 3u) {
        return (view->shape[0] == (int64_t)info->shape[0] &&
                view->shape[1] == (int64_t)info->shape[2] &&
                view->shape[2] == (int64_t)info->shape[1]);
    }
    return false;
}


static int sess_analyze_view(
    const litenpu_tensor_view_t *view,
    const litenpu_io_info_t     *info,
    bool                         strict_bound_shape,
    bool                        *is_contig_out,
    bool                        *needs_quant_out,
    uint8_t                     *layout_xform_out,
    uint32_t                    *elem_count_out,
    uint32_t                    *elem_bytes_out,
    uint64_t                    *view_span_bytes_out,
    const char                 **err_msg_out)
{
    uint32_t elem_bytes;
    uint32_t model_elem_bytes;
    uint64_t count = 1ULL;
    bool all_zero_strides = true;
    bool contig = true;
    int64_t expected_stride;
    uint8_t layout_xform;
    uint32_t d;
    litenpu_mem_kind_t bo_kind = LITENPU_MEM_KIND_HOST_VISIBLE;
    bool bo_is_device_resident = false;
    bool is_state_inout = false;

    if (view == NULL || info == NULL) {
        *err_msg_out = "NULL tensor view or IO info";
        return LITENPU_ERR_NULL_PTR;
    }
    is_state_inout = (info->direction == (uint8_t)LITENPU_IO_DIR_STATE_INOUT);
    if (view_span_bytes_out != NULL) {
        *view_span_bytes_out = 0ULL;
    }
    if (view->layout > (uint8_t)LITENPU_IO_LAYOUT_LOGICAL) {
        *err_msg_out = "Unsupported tensor view layout";
        return LITENPU_ERR_INVALID_ARG;
    }
    if (strict_bound_shape) {
        if (view->layout == (uint8_t)LITENPU_IO_LAYOUT_NCHW &&
            info->layout != (uint8_t)LITENPU_IO_LAYOUT_NCHW) {
            *err_msg_out = "NCHW view layout incompatible with model IO layout";
            return LITENPU_ERR_INVALID_ARG;
        }
        if (view->layout == (uint8_t)LITENPU_IO_LAYOUT_NCL &&
            info->layout != (uint8_t)LITENPU_IO_LAYOUT_NCL) {
            *err_msg_out = "NCL view layout incompatible with model IO layout";
            return LITENPU_ERR_INVALID_ARG;
        }
    }
    *layout_xform_out = (uint8_t)LITENPU_EXEC_LAYOUT_XFORM_NONE;
    if (view->bo != NULL) {
        bo_kind = litenpu_bo_memory_kind(view->bo);
        bo_is_device_resident = sess_mem_kind_is_device_resident(bo_kind);
        if (view->bo->in_use == 0u ||
            view->bo->space_id == (uint8_t)LITENPU_SPACE_ONCHIP ||
            bo_kind == LITENPU_MEM_KIND_ONCHIP ||
            bo_kind == LITENPU_MEM_KIND_MODEL_OWNED) {
            *err_msg_out = "Tensor view BO is invalid, ONCHIP, or MODEL_OWNED";
            return LITENPU_ERR_INVALID_ARG;
        }
        if ((view->bo_offset & ((uint64_t)LITENPU_ALIGN_BYTES - 1ULL)) != 0ULL) {
            *err_msg_out = "Tensor view bo_offset must be 64-byte aligned";
            return LITENPU_ERR_ALIGNMENT;
        }
        if (is_state_inout) {
            if (bo_kind != LITENPU_MEM_KIND_HOST_VISIBLE) {
                if (bo_kind == LITENPU_MEM_KIND_DEVICE_ONLY) {
                    *err_msg_out = "STATE_INOUT binding requires HOST_VISIBLE BO (DEVICE_ONLY unsupported)";
                } else if (bo_kind == LITENPU_MEM_KIND_IMPORTED_USERPTR) {
                    *err_msg_out = "STATE_INOUT binding requires HOST_VISIBLE BO (IMPORTED_USERPTR unsupported)";
                } else if (bo_kind == LITENPU_MEM_KIND_IMPORTED_DMABUF) {
                    *err_msg_out = "STATE_INOUT binding requires HOST_VISIBLE BO (IMPORTED_DMABUF unsupported)";
                } else {
                    *err_msg_out = "STATE_INOUT binding requires HOST_VISIBLE BO";
                }
                return LITENPU_ERR_UNSUPPORTED_OP;
            }
            if (litenpu_bo_is_imported(view->bo)) {
                *err_msg_out = "STATE_INOUT binding requires non-imported HOST_VISIBLE BO";
                return LITENPU_ERR_UNSUPPORTED_OP;
            }
            if (view->bo->host_ptr == NULL) {
                *err_msg_out = "STATE_INOUT binding requires HOST_VISIBLE BO with non-NULL host_ptr";
                return LITENPU_ERR_UNSUPPORTED_OP;
            }
            if (view->bo->dev_addr == LITENPU_DEV_ADDR_INVALID ||
                (view->bo->dev_addr & ((uint64_t)LITENPU_ALIGN_BYTES - 1ULL)) != 0ULL ||
                (view->bo->sub_offset & ((uint64_t)LITENPU_ALIGN_BYTES - 1ULL)) != 0ULL) {
                *err_msg_out = "STATE_INOUT BO dev_addr and sub_offset must be valid and 64-byte aligned";
                return LITENPU_ERR_ALIGNMENT;
            }
            if (view->bo->is_subview != 0u) {
                const litenpu_bo_t *parent = view->bo->parent;
                if (parent == NULL || parent->in_use == 0u) {
                    *err_msg_out = "STATE_INOUT BO subview has invalid parent";
                    return LITENPU_ERR_INVALID_ARG;
                }
                if (litenpu_bo_memory_kind(parent) != LITENPU_MEM_KIND_HOST_VISIBLE ||
                    litenpu_bo_is_imported(parent) ||
                    parent->host_ptr == NULL) {
                    *err_msg_out = "STATE_INOUT BO subview parent must be non-imported HOST_VISIBLE with non-NULL host_ptr";
                    return LITENPU_ERR_UNSUPPORTED_OP;
                }
                if (view->bo->sub_offset > parent->size_bytes ||
                    view->bo->size_bytes > (parent->size_bytes - view->bo->sub_offset) ||
                    view->bo->dev_addr != (parent->dev_addr + view->bo->sub_offset)) {
                    *err_msg_out = "STATE_INOUT BO subview exceeds parent BO bounds";
                    return LITENPU_ERR_BOUNDS;
                }
            }
            if (view->data != NULL) {
                uint64_t bo_sz = litenpu_bo_size(view->bo);
                if (view->bo_offset > bo_sz ||
                    (sizeof(size_t) < 8u && view->bo_offset > (uint64_t)(~(size_t)0u))) {
                    *err_msg_out = "STATE_INOUT tensor view bo_offset exceeds BO size";
                    return LITENPU_ERR_BOUNDS;
                }
                if (view->data != (void *)((uint8_t *)view->bo->host_ptr + (size_t)view->bo_offset)) {
                    *err_msg_out = "STATE_INOUT tensor view data pointer does not match BO host_ptr + bo_offset";
                    return LITENPU_ERR_INVALID_ARG;
                }
            }
        } else {
            if (bo_is_device_resident && view->data != NULL) {
                *err_msg_out = "Device-resident BO tensor view must not set host data pointer";
                return LITENPU_ERR_INVALID_ARG;
            }
            if (bo_is_device_resident &&
                (view->bo->dev_addr == LITENPU_DEV_ADDR_INVALID ||
                 (view->bo->dev_addr & ((uint64_t)LITENPU_ALIGN_BYTES - 1ULL)) != 0ULL ||
                 (view->bo->sub_offset & ((uint64_t)LITENPU_ALIGN_BYTES - 1ULL)) != 0ULL)) {
                *err_msg_out = "Device-resident BO dev_addr and sub_offset must be valid and 64-byte aligned";
                return LITENPU_ERR_ALIGNMENT;
            }
            if (bo_is_device_resident && view->bo->host_ptr != NULL) {
                *err_msg_out = "Device-resident BO must not expose a host pointer";
                return LITENPU_ERR_INVALID_ARG;
            }
            if (bo_is_device_resident && view->bo->is_subview != 0u) {
                const litenpu_bo_t *parent = view->bo->parent;
                if (parent == NULL || parent->in_use == 0u ||
                    litenpu_bo_memory_kind(parent) != bo_kind ||
                    parent->host_ptr != NULL) {
                    *err_msg_out = "Device-resident BO subview has invalid parent";
                    return LITENPU_ERR_INVALID_ARG;
                }
                if (view->bo->sub_offset > parent->size_bytes ||
                    view->bo->size_bytes > (parent->size_bytes - view->bo->sub_offset) ||
                    view->bo->dev_addr != (parent->dev_addr + view->bo->sub_offset)) {
                    *err_msg_out = "Device-resident BO subview exceeds parent BO bounds";
                    return LITENPU_ERR_BOUNDS;
                }
            }
            if (bo_kind == LITENPU_MEM_KIND_IMPORTED_USERPTR &&
                info->direction == (uint8_t)LITENPU_IO_DIR_OUTPUT &&
                (litenpu_bo_alloc_flags(view->bo) & (uint32_t)LITENPU_BO_IMPORT_FLAG_WRITE) == 0u) {
                *err_msg_out = "Read-only IMPORTED_USERPTR BO cannot be bound as output";
                return LITENPU_ERR_UNSUPPORTED_OP;
            }
        }
    } else if (is_state_inout) {
        *err_msg_out = "STATE_INOUT binding requires a HOST_VISIBLE BO (host staging unsupported)";
        return LITENPU_ERR_UNSUPPORTED_OP;
    } else if (view->data == NULL) {
        *err_msg_out = "Tensor view data pointer is NULL";
        return LITENPU_ERR_NULL_PTR;
    }

    if (view->dtype == info->dtype) {
        *needs_quant_out = false;
    } else if (view->dtype == (uint8_t)LITENPU_DTYPE_FP32 &&
               (info->dtype == (uint8_t)LITENPU_DTYPE_INT8 ||
                info->dtype == (uint8_t)LITENPU_DTYPE_UINT8)) {
        *needs_quant_out = true;
    } else {
        *err_msg_out = "Incompatible tensor view dtype for model IO";
        return LITENPU_ERR_UNSUPPORTED_DTYPE;
    }

    elem_bytes = sess_dtype_bytes(view->dtype);
    if (elem_bytes == 0u) {
        if ((view->dtype == (uint8_t)LITENPU_DTYPE_INT4 ||
             view->dtype == (uint8_t)LITENPU_DTYPE_UINT4) &&
            view->dtype == info->dtype) {
            /* Packed 4-bit nibble stream: require contiguous byte view matching info->byte_size */
            if (view->ndim == 0u || view->ndim > LITENPU_TENSOR_MAX_DIMS) {
                *err_msg_out = "Invalid tensor ndim";
                return LITENPU_ERR_INVALID_ARG;
            }
            for (d = 0u; d < view->ndim; ++d) {
                if (view->shape[d] <= 0 || view->shape[d] > 0x7FFFFFFFLL) {
                    *err_msg_out = "Invalid tensor shape dimension";
                    return LITENPU_ERR_INVALID_ARG;
                }
                if (!sess_mul_u64(count, (uint64_t)view->shape[d], &count) ||
                    count > 0xFFFFFFFFULL) {
                    *err_msg_out = "Tensor element count overflow";
                    return LITENPU_ERR_BOUNDS;
                }
                if (view->byte_strides[d] != 0) {
                    all_zero_strides = false;
                }
            }
            if (!all_zero_strides) {
                *err_msg_out = "Packed INT4/UINT4 views must use contiguous zero byte_strides";
                return LITENPU_ERR_INVALID_ARG;
            }
            if (strict_bound_shape && !sess_view_shape_matches_info(info, view)) {
                *err_msg_out = "Tensor ndim/shape does not match model IO metadata";
                return LITENPU_ERR_INVALID_ARG;
            }
            if (((count + 1ULL) >> 1) != (uint64_t)info->byte_size) {
                *err_msg_out = strict_bound_shape
                    ? "Packed tensor byte size does not match model IO"
                    : "Packed INT4/UINT4 tensor byte count mismatch";
                return LITENPU_ERR_BOUNDS;
            }
            if (view->bo != NULL) {
                uint64_t bo_sz = litenpu_bo_size(view->bo);
                if (view->bo_offset > bo_sz || (uint64_t)info->byte_size > (bo_sz - view->bo_offset)) {
                    *err_msg_out = "Tensor view bo_offset + byte_size exceeds BO size";
                    return LITENPU_ERR_BOUNDS;
                }
                if (bo_is_device_resident) {
                    *err_msg_out = "DEVICE_ONLY BO does not support packed INT4/UINT4 views";
                    return LITENPU_ERR_UNSUPPORTED_OP;
                }
                if (is_state_inout) {
                    *err_msg_out = "STATE_INOUT v0 does not support packed INT4/UINT4 views";
                    return LITENPU_ERR_UNSUPPORTED_OP;
                }
            }
            *is_contig_out    = true;
            *layout_xform_out = (uint8_t)LITENPU_EXEC_LAYOUT_XFORM_NONE;
            *elem_count_out   = (uint32_t)count;
            *elem_bytes_out   = 1u;
            if (view_span_bytes_out != NULL) {
                *view_span_bytes_out = (uint64_t)info->byte_size;
            }
            return LITENPU_OK;
        }
        *err_msg_out = "Unsupported tensor view dtype";
        return LITENPU_ERR_UNSUPPORTED_DTYPE;
    }

    model_elem_bytes = sess_dtype_bytes(info->dtype);
    if (model_elem_bytes == 0u) {
        *err_msg_out = "Unsupported model IO dtype";
        return LITENPU_ERR_UNSUPPORTED_DTYPE;
    }

    if (view->ndim == 0u || view->ndim > LITENPU_TENSOR_MAX_DIMS) {
        *err_msg_out = "Tensor ndim must be in 1..6";
        return LITENPU_ERR_INVALID_ARG;
    }

    for (d = 0u; d < view->ndim; ++d) {
        if (view->shape[d] <= 0 || view->shape[d] > 0x7FFFFFFFLL) {
            *err_msg_out = strict_bound_shape ? "Invalid tensor shape dimension"
                                              : "Tensor shape dimension must be > 0";
            return LITENPU_ERR_INVALID_ARG;
        }
        if (!sess_mul_u64(count, (uint64_t)view->shape[d], &count) ||
            count > 0xFFFFFFFFULL) {
            *err_msg_out = strict_bound_shape ? "Tensor element count overflow"
                                              : "Tensor element count exceeds uint32";
            return LITENPU_ERR_BOUNDS;
        }
        if (view->byte_strides[d] != 0) {
            all_zero_strides = false;
        }
    }

    {
        uint32_t native_storage = 0u;
        int      native = sess_view_native_prepack_check(view, info, &native_storage);
        if (native < 0) {
            *err_msg_out = "Native prepacked storage view requires contiguous byte_strides";
            return LITENPU_ERR_INVALID_ARG;
        }
        if (native > 0) {
            uint64_t bo_sz;
            if (view->bo == NULL ||
                (uint64_t)native_storage < (uint64_t)info->byte_size) {
                *err_msg_out = "Invalid native prepacked storage metadata";
                return LITENPU_ERR_BAD_ABI;
            }
            bo_sz = litenpu_bo_size(view->bo);
            if (view->bo_offset > bo_sz ||
                (uint64_t)native_storage > (bo_sz - view->bo_offset)) {
                *err_msg_out = "Native prepacked tensor view bo_offset + storage_bytes exceeds BO size";
                return LITENPU_ERR_BOUNDS;
            }
            if (bo_is_device_resident) {
                *err_msg_out = "DEVICE_ONLY BO does not support host prepack or prepacked storage staging";
                return LITENPU_ERR_UNSUPPORTED_OP;
            }
            if (is_state_inout) {
                *err_msg_out = "STATE_INOUT v0 does not support prepacked storage views";
                return LITENPU_ERR_UNSUPPORTED_OP;
            }
            if (sess_view_host_ptr(view) == NULL) {
                *err_msg_out = "Native prepacked tensor view requires host data pointer";
                return LITENPU_ERR_NULL_PTR;
            }
            *is_contig_out    = true;
            *needs_quant_out  = false;
            *layout_xform_out = (uint8_t)LITENPU_EXEC_LAYOUT_XFORM_NONE;
            *elem_count_out   = (uint32_t)count;
            *elem_bytes_out   = 1u;
            if (view_span_bytes_out != NULL) {
                *view_span_bytes_out = (uint64_t)native_storage;
            }
            return LITENPU_OK;
        }
    }

    if ((strict_bound_shape || is_state_inout) && !sess_view_shape_matches_info(info, view)) {
        *err_msg_out = is_state_inout
            ? "STATE_INOUT tensor ndim/shape does not match model IO metadata"
            : "Tensor ndim/shape does not match model IO metadata";
        return LITENPU_ERR_INVALID_ARG;
    }
    if ((count * (uint64_t)model_elem_bytes) != (uint64_t)info->byte_size) {
        *err_msg_out = strict_bound_shape
            ? "Tensor byte size does not match model IO"
            : "Tensor element count does not match model IO byte_size";
        return LITENPU_ERR_BOUNDS;
    }

    switch (sess_explicit_layout_shape_mismatch(view, info)) {
    case (uint8_t)LITENPU_IO_LAYOUT_NCHW:
        *err_msg_out = "Explicit NCHW/LOGICAL view shape does not match model IO shape";
        return LITENPU_ERR_INVALID_ARG;
    case (uint8_t)LITENPU_IO_LAYOUT_NCL:
        *err_msg_out = "Explicit NCL/LOGICAL view shape does not match model IO shape";
        return LITENPU_ERR_INVALID_ARG;
    default:
        break;
    }

    layout_xform = sess_detect_layout_xform(view, info, *needs_quant_out);

    uint64_t max_strided_span = 0ULL;
    if (!all_zero_strides) {
        uint64_t max_off = 0ULL;
        expected_stride = (int64_t)elem_bytes;
        for (d = view->ndim; d > 0u; --d) {
            uint32_t ax = d - 1u;
            uint64_t ax_off = 0ULL;
            if (view->byte_strides[ax] < 0) {
                *err_msg_out = "Negative tensor byte_strides are not supported";
                return LITENPU_ERR_INVALID_ARG;
            }
            if (view->shape[ax] > 1 && view->byte_strides[ax] != expected_stride) {
                contig = false;
            }
            if (view->shape[ax] > 1) {
                if (!sess_mul_u64((uint64_t)(view->shape[ax] - 1),
                                  (uint64_t)view->byte_strides[ax], &ax_off) ||
                    max_off + ax_off < max_off) {
                    *err_msg_out = "Tensor strided byte offset overflow";
                    return LITENPU_ERR_BOUNDS;
                }
                max_off += ax_off;
            }
            if (contig && view->shape[ax] > 1) {
                uint64_t next_exp = 0ULL;
                if (!sess_mul_u64((uint64_t)expected_stride, (uint64_t)view->shape[ax], &next_exp) ||
                    next_exp > 0x7FFFFFFFFFFFFFFFULL) {
                    contig = false;
                } else {
                    expected_stride = (int64_t)next_exp;
                }
            }
        }
        if (max_off + (uint64_t)elem_bytes < max_off) {
            *err_msg_out = "Tensor strided byte span overflow";
            return LITENPU_ERR_BOUNDS;
        }
        max_strided_span = max_off + (uint64_t)elem_bytes;
    } else {
        if (!sess_mul_u64(count, (uint64_t)elem_bytes, &max_strided_span)) {
            *err_msg_out = "Tensor byte span overflow";
            return LITENPU_ERR_BOUNDS;
        }
    }

    if (view->bo != NULL) {
        uint64_t bo_sz = litenpu_bo_size(view->bo);
        uint64_t req_b = (uint64_t)info->byte_size;
        if (view->data == NULL && max_strided_span > req_b) {
            req_b = max_strided_span;
        }
        if (view->bo_offset > bo_sz ||
            (uint64_t)info->byte_size > (bo_sz - view->bo_offset) ||
            req_b > (bo_sz - view->bo_offset)) {
            *err_msg_out = "Tensor view bo_offset + strided span exceeds BO size";
            return LITENPU_ERR_BOUNDS;
        }
    }
    if (is_state_inout) {
        if (*needs_quant_out) {
            *err_msg_out = "STATE_INOUT v0 does not support host quantization/dequantization";
            return LITENPU_ERR_UNSUPPORTED_OP;
        }
        if (layout_xform != (uint8_t)LITENPU_EXEC_LAYOUT_XFORM_NONE) {
            *err_msg_out = "STATE_INOUT v0 does not support host layout transform";
            return LITENPU_ERR_UNSUPPORTED_OP;
        }
        if (!contig) {
            *err_msg_out = "STATE_INOUT v0 requires contiguous view (strided views unsupported)";
            return LITENPU_ERR_UNSUPPORTED_OP;
        }
        if (litenpu_io_requires_prepack(info)) {
            *err_msg_out = "STATE_INOUT v0 does not support prepacked IO";
            return LITENPU_ERR_UNSUPPORTED_OP;
        }
        if (view->layout != (uint8_t)LITENPU_IO_LAYOUT_RAW ||
            info->layout != (uint8_t)LITENPU_IO_LAYOUT_RAW) {
            *err_msg_out = "STATE_INOUT v0 requires native contiguous RAW layout";
            return LITENPU_ERR_UNSUPPORTED_OP;
        }
        if (info->byte_size == 0u ||
            (info->byte_size & ((uint32_t)LITENPU_ALIGN_BYTES - 1u)) != 0u) {
            *err_msg_out = "STATE_INOUT v0 byte_size must be non-zero and 64-byte aligned";
            return LITENPU_ERR_ALIGNMENT;
        }
    } else if (bo_is_device_resident) {
        if (*needs_quant_out) {
            *err_msg_out = "DEVICE_ONLY BO does not support host quantization/dequantization";
            return LITENPU_ERR_UNSUPPORTED_OP;
        }
        if (layout_xform != (uint8_t)LITENPU_EXEC_LAYOUT_XFORM_NONE) {
            *err_msg_out = "DEVICE_ONLY BO does not support host layout transform";
            return LITENPU_ERR_UNSUPPORTED_OP;
        }
        if (!contig) {
            *err_msg_out = "DEVICE_ONLY BO does not support strided host staging/pack/unpack";
            return LITENPU_ERR_UNSUPPORTED_OP;
        }
        if (litenpu_io_requires_prepack(info)) {
            *err_msg_out = "DEVICE_ONLY BO does not support host input prepack";
            return LITENPU_ERR_UNSUPPORTED_OP;
        }
        if (view->layout != (uint8_t)LITENPU_IO_LAYOUT_RAW) {
            *err_msg_out = "DEVICE_ONLY BO requires native contiguous RAW view layout";
            return LITENPU_ERR_UNSUPPORTED_OP;
        }
    } else if ((!contig || *needs_quant_out || layout_xform != (uint8_t)LITENPU_EXEC_LAYOUT_XFORM_NONE ||
                litenpu_io_requires_prepack(info)) &&
               sess_view_host_ptr(view) == NULL) {
        *err_msg_out = "Staged/quantized/prepack tensor view requires host data pointer";
        return LITENPU_ERR_NULL_PTR;
    }

    *is_contig_out    = contig;
    *layout_xform_out = layout_xform;
    *elem_count_out   = (uint32_t)count;
    *elem_bytes_out   = elem_bytes;
    if (view_span_bytes_out != NULL) {
        *view_span_bytes_out = max_strided_span;
    }
    return LITENPU_OK;
}


void litenpu_session_describe_io_view(
    const litenpu_io_info_t     *info,
    const litenpu_tensor_view_t *view,
    litenpu_session_view_info_t *info_out)
{
    uint32_t elem_bytes;
    uint32_t d;
    uint64_t count = 1ULL;
    bool all_zero_strides = true;
    bool contig = true;
    bool shape_ok = true;

    if (info_out == NULL) {
        return;
    }
    litenpu_drv_memzero(info_out, sizeof(*info_out));
    if (info != NULL) {
        info_out->info_dtype      = info->dtype;
        info_out->info_layout     = info->layout;
        info_out->model_byte_size = info->byte_size;
    }
    if (view == NULL) {
        return;
    }
    info_out->view_dtype       = view->dtype;
    info_out->view_layout      = view->layout;
    info_out->layout_xform     = (uint8_t)LITENPU_EXEC_LAYOUT_XFORM_NONE;
    info_out->phys_addr        = view->phys_addr;
    info_out->phys_addr_valid  = (view->phys_addr != LITENPU_DEV_ADDR_INVALID);
    info_out->has_bo           = (view->bo != NULL);
    info_out->bo_offset        = view->bo_offset;
    if (info != NULL) {
        info_out->dtype_matches_info = (view->dtype == info->dtype);
        info_out->fp32_boundary_quant =
            (view->dtype == (uint8_t)LITENPU_DTYPE_FP32 &&
             (info->dtype == (uint8_t)LITENPU_DTYPE_INT8 ||
              info->dtype == (uint8_t)LITENPU_DTYPE_UINT8)) ? true : false;
    }
    info_out->needs_quant = info_out->fp32_boundary_quant;
    info_out->packed4 =
        (view->dtype == (uint8_t)LITENPU_DTYPE_INT4 ||
         view->dtype == (uint8_t)LITENPU_DTYPE_UINT4) ? true : false;
    elem_bytes = sess_dtype_bytes(view->dtype);
    info_out->elem_bytes = elem_bytes;

    if (view->ndim == 0u || view->ndim > LITENPU_TENSOR_MAX_DIMS) {
        info_out->is_contiguous = false;
    } else {
        for (d = 0u; d < view->ndim; ++d) {
            if (view->shape[d] <= 0 || view->shape[d] > 0x7FFFFFFFLL) {
                shape_ok = false;
            } else if (shape_ok) {
                if (count > (0xFFFFFFFFFFFFFFFFULL / (uint64_t)view->shape[d])) {
                    shape_ok = false;
                } else {
                    count *= (uint64_t)view->shape[d];
                }
            }
            if (view->byte_strides[d] != 0) {
                all_zero_strides = false;
            }
        }
        if (shape_ok && count <= 0xFFFFFFFFULL) {
            info_out->elem_count = (uint32_t)count;
        }
        if (elem_bytes == 0u) {
            info_out->is_contiguous = (all_zero_strides && shape_ok);
        } else if (!shape_ok) {
            info_out->is_contiguous = false;
        } else if (all_zero_strides) {
            info_out->is_contiguous = true;
        } else {
            int64_t expected_stride = (int64_t)elem_bytes;
            contig = true;
            for (d = view->ndim; d > 0u; --d) {
                uint32_t ax = d - 1u;
                if (view->byte_strides[ax] < 0) {
                    contig = false;
                    break;
                }
                if (view->shape[ax] > 1 &&
                    view->byte_strides[ax] != expected_stride) {
                    contig = false;
                }
                if (contig && view->shape[ax] > 1) {
                    int64_t next_exp;
                    if (expected_stride > 0x7FFFFFFFFFFFFFFFLL / view->shape[ax]) {
                        contig = false;
                        break;
                    }
                    next_exp = expected_stride * view->shape[ax];
                    expected_stride = next_exp;
                }
            }
            info_out->is_contiguous = contig;
        }
    }
    if (info != NULL) {
        info_out->layout_xform = sess_detect_layout_xform(
            view, info, info_out->needs_quant);
    }
}


int litenpu_session_analyze_io_view(
    const litenpu_io_info_t     *info,
    const litenpu_tensor_view_t *view,
    litenpu_session_view_info_t *analysis_out,
    const char                 **err_msg_out)
{
    bool is_contig = true;
    bool needs_quant = false;
    uint8_t layout_xform = (uint8_t)LITENPU_EXEC_LAYOUT_XFORM_NONE;
    uint32_t elem_count = 0u;
    uint32_t elem_bytes = 0u;
    uint64_t view_span_bytes = 0ULL;
    const char *err_msg = NULL;
    int rc;

    if (analysis_out != NULL) {
        litenpu_session_describe_io_view(info, view, analysis_out);
    }
    rc = sess_analyze_view(
        view, info, false, &is_contig, &needs_quant, &layout_xform,
        &elem_count, &elem_bytes, &view_span_bytes, &err_msg
    );
    if (err_msg_out != NULL) {
        *err_msg_out = err_msg;
    }
    if (rc == LITENPU_OK && analysis_out != NULL) {
        analysis_out->is_contiguous   = is_contig;
        analysis_out->needs_quant     = needs_quant;
        analysis_out->layout_xform    = layout_xform;
        analysis_out->elem_count      = elem_count;
        analysis_out->elem_bytes      = elem_bytes;
        analysis_out->view_span_bytes = view_span_bytes;
    }
    return rc;
}


int litenpu_session_validate_io_view(
    const litenpu_io_info_t     *info,
    const litenpu_tensor_view_t *view,
    const char                 **err_msg_out)
{
    bool is_contig = true;
    bool needs_quant = false;
    uint8_t layout_xform = (uint8_t)LITENPU_EXEC_LAYOUT_XFORM_NONE;
    uint32_t elem_count = 0u;
    uint32_t elem_bytes = 0u;
    uint64_t view_span_bytes = 0ULL;
    const char *err_msg = NULL;
    int rc;

    rc = sess_analyze_view(
        view, info, true, &is_contig, &needs_quant, &layout_xform,
        &elem_count, &elem_bytes, &view_span_bytes, &err_msg
    );
    if (err_msg_out != NULL) {
        *err_msg_out = err_msg;
    }
    return rc;
}


static bool sess_staging_in_active_async(
    const litenpu_exec_core_t *core,
    const void              *ptr)
{
    litenpu_exec_io_state_t *io;
    uint32_t async_cap;
    uint32_t s;

    if (core == NULL || ptr == NULL) {
        return false;
    }
    io = litenpu_exec_core_state_io(core);
    async_cap = litenpu_exec_async_slot_cap(core);
    if (io == NULL || io->async_tracking == NULL || async_cap == 0u) {
        return false;
    }
    for (s = 0u; s < async_cap; ++s) {
        const litenpu_exec_io_slot_tracking_t *tr;
        const sess_io_res_t     *lists[2];
        uint32_t                 cnts[2];
        uint32_t                 li;

        if (!litenpu_exec_async_slot_active(core, s)) {
            continue;
        }
        tr = &io->async_tracking[s];
        lists[0] = tr->ins;
        cnts[0]  = tr->num_in;
        lists[1] = tr->outs;
        cnts[1]  = tr->num_out;
        for (li = 0u; li < 2u; ++li) {
            uint32_t j;
            if (lists[li] == NULL) {
                continue;
            }
            for (j = 0u; j < cnts[li]; ++j) {
                if (lists[li][j].staging_host == ptr) {
                    return true;
                }
            }
        }
    }
    return false;
}


static int sess_acquire_io_spec(
    litenpu_exec_core_t           *core,
    litenpu_device_t             *dev,
    litenpu_exec_io_state_t      *io,
    litenpu_runner_t             *runner,
    uint8_t                      is_output,
    uint8_t                      io_idx,
    const litenpu_tensor_view_t *view,
    const litenpu_io_info_t     *info,
    bool                         for_async_out,
    bool                         share_reusable_staging,
    bool                         skip_prepack_staging,
    size_t                      *static_bump_off_io,
    sess_io_res_t               *res_out,
    bool                        *prepack_req_out,
    uint32_t                    *storage_b_out,
    uint32_t                    *prepack_rows_out,
    uint32_t                    *prepack_ch_out)
{
    bool     is_contig    = true;
    bool     needs_quant  = false;
    uint8_t  layout_xform = (uint8_t)LITENPU_EXEC_LAYOUT_XFORM_NONE;
    uint32_t elem_count   = 0u;
    uint32_t elem_bytes   = 0u;
    uint64_t view_span_bytes = 0ULL;
    const char *err_msg   = NULL;
    size_t   need_staging = 0u;
    sess_shape_cache_entry_t *e = NULL;
    bool     cached_hit   = false;
    bool     want_native  = false;
    litenpu_exec_core_shape_cache_view_t snap;
    bool     cache_hit = false;
    int rc;

    if (prepack_req_out != NULL) {
        *prepack_req_out = false;
    }
    if (storage_b_out != NULL) {
        *storage_b_out = info->byte_size;
    }
    if (prepack_rows_out != NULL) {
        *prepack_rows_out = 0u;
    }
    if (prepack_ch_out != NULL) {
        *prepack_ch_out = 0u;
    }
    res_out->view = *view;
    if (!is_output && view != NULL && info != NULL &&
        info->prepack_kind != (uint8_t)LITENPU_IO_PREPACK_NONE) {
        want_native = (sess_view_native_prepack_check(view, info, NULL) > 0);
    }

    {
        bool use_shape_cache =
            (info == NULL ||
             info->direction != (uint8_t)LITENPU_IO_DIR_STATE_INOUT) &&
            (view == NULL || view->bo == NULL ||
             sess_mem_kind_has_host_access(litenpu_bo_memory_kind(view->bo)));

        if (use_shape_cache) {
            rc = litenpu_exec_shape_cache_try_lookup(
                core, is_output, io_idx, view, info, want_native,
                &e, &snap, &cache_hit, &err_msg);
            if (rc != LITENPU_OK) {
                litenpu_exec_error_session_set(core, err_msg, rc);
                return rc;
            }
            if (cache_hit) {
                is_contig        = snap.is_contiguous;
                needs_quant      = snap.needs_quant;
                layout_xform     = snap.layout_xform;
                elem_count       = snap.elem_count;
                elem_bytes       = snap.elem_bytes;
                view_span_bytes  = snap.view_span_bytes;
                cached_hit       = true;
            }
        }

        if (!cached_hit) {
            rc = sess_analyze_view(
                view, info, false, &is_contig, &needs_quant, &layout_xform, &elem_count, &elem_bytes,
                &view_span_bytes, &err_msg
            );
            if (rc != LITENPU_OK) {
                litenpu_exec_error_session_set(core, err_msg, rc);
                return rc;
            }
            if (use_shape_cache) {
                e = litenpu_exec_shape_cache_store(
                    core, is_output, io_idx, view, info, want_native,
                    layout_xform, is_contig, needs_quant, elem_count, elem_bytes,
                    view_span_bytes);
            }
        }
    }

    res_out->is_contiguous  = is_contig;
    res_out->needs_quant    = needs_quant;
    res_out->layout_xform   = layout_xform;
    res_out->elem_count     = elem_count;
    res_out->elem_bytes     = elem_bytes;
    res_out->view_span_bytes = view_span_bytes;
    res_out->cache_entry = e;

    {
        bool prepack_req = false;
        bool native_prepack = false;
        uint32_t storage_b = info->byte_size;
        uint32_t prepack_rows = 0u;
        uint32_t prepack_ch = 0u;
        if (!is_output) {
            if (ltr_runner_input_prepack_meta(runner, (uint32_t)io_idx,
                                              &prepack_req, &storage_b,
                                              &prepack_rows,
                                              &prepack_ch) != LITENPU_OK) {
                sess_release_io_res_list(dev, res_out, 1u);
                litenpu_exec_error_session_set(core, "Invalid package input prepack metadata", LITENPU_ERR_BAD_ABI);
                return LITENPU_ERR_BAD_ABI;
            }
            if (prepack_req_out != NULL) {
                *prepack_req_out = prepack_req;
            }
            if (storage_b_out != NULL) {
                *storage_b_out = storage_b;
            }
            if (prepack_rows_out != NULL) {
                *prepack_rows_out = prepack_rows;
            }
            if (prepack_ch_out != NULL) {
                *prepack_ch_out = prepack_ch;
            }
            if (prepack_req) {
                uint32_t native_storage = 0u;
                if (sess_view_native_prepack_check(view, info,
                                                   &native_storage) > 0 &&
                    native_storage == storage_b) {
                    native_prepack = true;
                }
            }
        }
    if (!(!is_output && skip_prepack_staging && prepack_req && !native_prepack) &&
        ((prepack_req && !native_prepack) || !is_contig || needs_quant ||
         layout_xform != (uint8_t)LITENPU_EXEC_LAYOUT_XFORM_NONE)) {
        if (prepack_req && !native_prepack) {
            need_staging = sess_align_up_size((size_t)storage_b, (size_t)LITENPU_ALIGN_BYTES);
        } else {
            /* Both input FP32->INT8/UINT8 quantization (`lp_layout_quantize_f32_strided`)
             * and output INT8/UINT8->FP32 dequantization (direct contiguous
             * `litenpu_cpu_dequantize_f32` or fused layout/strided
             * `lp_layout_dequantize_f32_strided`) stage only quantized bytes in
             * `staging_host`; no trailing FP32 temporary buffer is required. */
            need_staging = sess_align_up_size((size_t)info->byte_size, (size_t)LITENPU_ALIGN_BYTES);
        }
        if (need_staging > 0u) {
            void  *e_stage  = NULL;
            size_t e_bytes  = 0u;
            bool   e_static = false;
            uint32_t e_pins = 0u;

            if (e != NULL) {
                litenpu_exec_shape_cache_staging_get(e, &e_stage, &e_bytes, &e_static);
                e_pins = litenpu_exec_shape_cache_pin_count(e);
            }
            if (e != NULL && e_stage != NULL && !e_static &&
                (e_pins == 1u || share_reusable_staging)) {
                res_out->staging_host  = e_stage;
                res_out->staging_bytes = e_bytes;
                res_out->staging_owned = false;
            } else if (dev->hooks.host_alloc != NULL) {
                if (e != NULL && e_stage == NULL && !e_static &&
                    (e_pins == 1u || share_reusable_staging)) {
                    void *buf = dev->hooks.host_alloc(
                        dev->hooks.user_ctx,
                        need_staging,
                        (size_t)LITENPU_ALIGN_BYTES
                    );
                    if (buf == NULL) {
                        sess_release_io_res_list(dev, res_out, 1u);
                        litenpu_exec_error_session_set(core, "Failed to allocate aligned staging buffer",
                                       LITENPU_ERR_NO_MEM);
                        return LITENPU_ERR_NO_MEM;
                    }
                    litenpu_exec_shape_cache_staging_set(e, buf, need_staging, false);
                    res_out->staging_host  = buf;
                    res_out->staging_bytes = need_staging;
                    res_out->staging_owned = false;
                } else {
                    bool staging_active = sess_staging_in_active_async(
                        core, io->reusable_staging);
                    bool reuse_busy = staging_active && !share_reusable_staging;
                    bool can_reuse = for_async_out && io->reusable_staging != NULL &&
                                     io->reusable_staging_bytes >= need_staging && !reuse_busy;
                    bool can_grow = for_async_out &&
                                    (io->reusable_staging == NULL ||
                                     (!staging_active &&
                                      io->reusable_staging_bytes < need_staging));
                    if (can_reuse) {
                        res_out->staging_host  = io->reusable_staging;
                        res_out->staging_bytes = io->reusable_staging_bytes;
                        res_out->staging_owned = false;
                        res_out->staging_reuse = true;
                    } else {
                        void *buf = dev->hooks.host_alloc(
                            dev->hooks.user_ctx,
                            need_staging,
                            (size_t)LITENPU_ALIGN_BYTES
                        );
                        if (buf == NULL) {
                            sess_release_io_res_list(dev, res_out, 1u);
                            litenpu_exec_error_session_set(core, "Failed to allocate aligned staging buffer",
                                           LITENPU_ERR_NO_MEM);
                            return LITENPU_ERR_NO_MEM;
                        }
                        if (can_grow) {
                            if (io->reusable_staging != NULL &&
                                dev->hooks.host_free != NULL) {
                                dev->hooks.host_free(
                                    dev->hooks.user_ctx,
                                    io->reusable_staging);
                            }
                            io->reusable_staging       = buf;
                            io->reusable_staging_bytes = need_staging;
                            res_out->staging_host  = buf;
                            res_out->staging_bytes = need_staging;
                            res_out->staging_owned = false;
                            res_out->staging_reuse = true;
                        } else {
                            res_out->staging_host  = buf;
                            res_out->staging_bytes = need_staging;
                            res_out->staging_owned = true;
                        }
                    }
                }
            } else {
                rc = sess_alloc_static_staging_slice_locked(
                    core, static_bump_off_io, need_staging, &res_out->staging_host);
                if (rc != LITENPU_OK) {
                    sess_release_io_res_list(dev, res_out, 1u);
                    litenpu_exec_error_session_set(core, "Staging buffer unavailable without host_alloc", rc);
                    return rc;
                }
                res_out->staging_bytes = need_staging;
                res_out->staging_owned = false;
            }
        }
    }
    }

    return LITENPU_OK;
}


static int sess_prepack_input_view_meta(
    const litenpu_tensor_view_t *view,
    const litenpu_io_info_t     *info,
    bool                         is_contig,
    bool                         needs_quant,
    uint8_t                      layout_xform,
    float                        eff_scale,
    int32_t                      eff_zp,
    uint32_t                     rows,
    uint32_t                     ch,
    void                        *dst_void)
{
    const uint8_t *src_base = (const uint8_t *)sess_view_host_ptr(view);
    lp_prepack_view_t pv;
    uint64_t       need;
    int            rc;

    if (view == NULL || info == NULL || src_base == NULL || dst_void == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    need = (uint64_t)rows * (uint64_t)info->row_stride_bytes;
    if (need > (uint64_t)(~(size_t)0)) {
        return LITENPU_ERR_BOUNDS;
    }
    litenpu_drv_memzero(&pv, sizeof(pv));
    pv.shape            = view->shape;
    pv.byte_strides     = view->byte_strides;
    pv.rows             = rows;
    pv.channels         = ch;
    pv.row_stride_bytes = info->row_stride_bytes;
    pv.src_elem_bytes   = sess_dtype_bytes(view->dtype);
    pv.ndim             = view->ndim;
    pv.prepack_kind     = info->prepack_kind;
    pv.dst_dtype        = info->dtype;
    pv.pad_value        = info->prepack_pad_value;
    pv.layout_xform     = layout_xform;
    pv.needs_quant      = needs_quant ? 1u : 0u;
    pv.is_contiguous    = is_contig ? 1u : 0u;
    pv.scale            = eff_scale;
    pv.zero_point       = eff_zp;
    rc = lp_layout_prepack_view_u8(&pv, src_base, (uint8_t *)dst_void, need);
    return rc;
}


int sess_prepack_input_view(
    const litenpu_tensor_view_t *view,
    const litenpu_io_info_t     *info,
    bool                         is_contig,
    bool                         needs_quant,
    uint8_t                      layout_xform,
    float                        eff_scale,
    int32_t                      eff_zp,
    void                        *dst_void)
{
    uint32_t rows = 0u;
    uint32_t ch = litenpu_io_logical_channels(info);

    if (litenpu_io_logical_rows(info, &rows) != 0) {
        rows = 0u;
    }
    return sess_prepack_input_view_meta(view, info, is_contig, needs_quant,
                                        layout_xform, eff_scale, eff_zp,
                                        rows, ch, dst_void);
}


static int sess_resolve_quant_params(
    const litenpu_tensor_view_t *view,
    const litenpu_io_info_t     *info,
    float                       *scale_out,
    int32_t                     *zp_out)
{
    if (view->scale > 0.0f) {
        *scale_out = view->scale;
        *zp_out    = view->zero_point;
    } else {
        *scale_out = info->scale;
        *zp_out    = (info->dtype == (uint8_t)LITENPU_DTYPE_UINT8)
                         ? (int32_t)((uint8_t)info->zp)
                         : (int32_t)info->zp;
    }
    if (!(*scale_out > 0.0f)) {
        return LITENPU_ERR_INVALID_ARG;
    }
    return LITENPU_OK;
}


static int sess_import_or_reuse_ext_bo(
    litenpu_exec_core_t *core,
    sess_io_res_t     *io_res,
    litenpu_bo_partition_t part,
    const void        *host_ptr,
    litenpu_dev_addr_t phys_addr,
    uint32_t           byte_size,
    litenpu_bo_t     **bo_out)
{
    sess_shape_cache_entry_t *e = io_res->cache_entry;
    litenpu_device_t *dev = litenpu_exec_core_dev(core);
    int rc;

    *bo_out = NULL;
    if (e != NULL) {
        litenpu_bo_t *cached_bo = NULL;
        litenpu_dev_addr_t cached_phys = LITENPU_DEV_ADDR_INVALID;
        void *cached_host = NULL;

        (void)litenpu_exec_shape_cache_ext_bo_get(
            e, &cached_bo, &cached_phys, &cached_host);
        if (cached_bo != NULL && cached_phys == phys_addr &&
            cached_host == host_ptr) {
            io_res->ext_bo       = cached_bo;
            io_res->ext_bo_owned = false;
            *bo_out              = cached_bo;
            return LITENPU_OK;
        }
        if (litenpu_exec_shape_cache_ext_bo_can_replace(e)) {
            litenpu_bo_t *new_bo = NULL;
            if (cached_bo != NULL) {
                litenpu_exec_shape_cache_ext_bo_clear(dev, e);
            }
            rc = litenpu_bo_import_external(
                dev,
                part,
                phys_addr,
                (void *)(uintptr_t)host_ptr,
                (uint64_t)byte_size,
                &new_bo
            );
            if (rc != LITENPU_OK) {
                return rc;
            }
            litenpu_exec_shape_cache_ext_bo_set(
                e, new_bo, phys_addr, (void *)(uintptr_t)host_ptr);
            io_res->ext_bo       = new_bo;
            io_res->ext_bo_owned = false;
            *bo_out              = new_bo;
            return LITENPU_OK;
        }
    }

    rc = litenpu_bo_import_external(
        dev,
        part,
        phys_addr,
        (void *)(uintptr_t)host_ptr,
        (uint64_t)byte_size,
        &io_res->ext_bo
    );
    if (rc != LITENPU_OK) {
        return rc;
    }
    io_res->ext_bo_owned = true;
    *bo_out              = io_res->ext_bo;
    return LITENPU_OK;
}


static bool sess_eval_direct_liveness(
    const litenpu_exec_core_t           *core,
    uint8_t                            is_output,
    uint32_t                           io_idx,
    const litenpu_tensor_view_t       *view,
    const litenpu_io_info_t           *info,
    const sess_io_res_t               *io_res,
    bool                               require_ext_phys,
    bool                               allow_padded_canonicalize,
    litenpu_liveness_result_t         *lv_out)
{
    litenpu_liveness_result_t   local;
    litenpu_liveness_view_req_t req;

    if (lv_out == NULL) {
        lv_out = &local;
    }
    litenpu_drv_memzero(lv_out, sizeof(*lv_out));
    if (core == NULL || litenpu_exec_core_model(core) == NULL || litenpu_exec_core_runner(core) == NULL ||
        view == NULL || info == NULL || io_res == NULL) {
        return false;
    }
    litenpu_drv_memzero(&req, sizeof(req));
    litenpu_session_describe_io_view(info, view, &req.view_info);
    req.has_view_info = true;
    req.view_info.is_contiguous = io_res->is_contiguous;
    req.view_info.needs_quant = io_res->needs_quant;
    req.view_info.layout_xform = io_res->layout_xform;
    req.require_ext_phys = require_ext_phys;
    req.allow_padded_canonicalize = allow_padded_canonicalize;
    req.required_align_bytes = (uint32_t)LITENPU_ALIGN_BYTES;
    return litenpu_runner_liveness_cached(litenpu_exec_core_runner(core), is_output, io_idx,
                                          view, info, &req, lv_out);
}


static bool sess_is_zero_copy_eligible(
    const litenpu_exec_core_t           *core,
    uint8_t                            is_output,
    uint32_t                           io_idx,
    const litenpu_tensor_view_t       *view,
    const litenpu_io_info_t           *info,
    bool                               is_contiguous,
    bool                               needs_quant,
    uint8_t                            layout_xform,
    litenpu_liveness_result_t         *lv_out)
{
    litenpu_device_t       *dev;
    sess_io_res_t           tmp;
    litenpu_liveness_result_t lv;

    if (core == NULL || view == NULL || info == NULL) {
        return false;
    }
    if (info->direction == (uint8_t)LITENPU_IO_DIR_STATE_INOUT) {
        if (lv_out != NULL) {
            litenpu_drv_memzero(lv_out, sizeof(*lv_out));
        }
        return false;
    }
    if (view->phys_addr == LITENPU_DEV_ADDR_INVALID ||
        (view->phys_addr & ((uint64_t)LITENPU_ALIGN_BYTES - 1ULL)) != 0ULL ||
        !is_contiguous ||
        needs_quant ||
        layout_xform != (uint8_t)LITENPU_EXEC_LAYOUT_XFORM_NONE ||
        view->dtype != info->dtype) {
        if (lv_out != NULL) {
            litenpu_drv_memzero(lv_out, sizeof(*lv_out));
        }
        return false;
    }
    dev = litenpu_exec_core_dev(core);
    if (dev == NULL ||
        litenpu_sched_is_kernel_backend(dev) ||
        (*litenpu_exec_core_get_caps(core)).mem_is_device_local != 0u) {
        if (lv_out != NULL) {
            litenpu_drv_memzero(lv_out, sizeof(*lv_out));
        }
        return false;
    }
    litenpu_drv_memzero(&tmp, sizeof(tmp));
    tmp.is_contiguous = is_contiguous;
    tmp.needs_quant = needs_quant;
    tmp.layout_xform = layout_xform;
    if (!sess_eval_direct_liveness(core, is_output, io_idx, view, info, &tmp,
                                   true, true, &lv)) {
        if (lv_out != NULL) {
            *lv_out = lv;
        }
        return false;
    }
    if (lv_out != NULL) {
        *lv_out = lv;
    }
    return true;
}


static int sess_prepare_output_binding(
    litenpu_exec_core_t     *core,
    litenpu_device_t        *dev,
    litenpu_exec_io_state_t *io,
    litenpu_runner_t        *runner,
    uint32_t               io_idx,
    litenpu_tensor_view_t *out_view,
    bool                   for_async_out,
    bool                   share_reusable_staging,
    size_t                *static_bump_off_io,
    litenpu_runner_out_t  *run_out_out,
    sess_io_res_t         *io_res)
{
    const litenpu_io_info_t *info;
    void *host_p;
    int rc;

    litenpu_drv_memzero(io_res, sizeof(*io_res));
    info = ltr_runner_output_info(runner, io_idx);
    if (info == NULL) {
        rc = LITENPU_ERR_BOUNDS;
        litenpu_exec_error_session_set(core, "Failed to query runner output info", rc);
        return rc;
    }
    rc = sess_acquire_io_spec(
        core, dev, io, runner, 1u, (uint8_t)io_idx, out_view, info, for_async_out,
        share_reusable_staging, false, static_bump_off_io, io_res,
        NULL, NULL, NULL, NULL);
    if (rc != LITENPU_OK) {
        return rc;
    }

    host_p = sess_view_host_ptr(out_view);
    if (out_view->bo != NULL && io_res->is_contiguous && !io_res->needs_quant &&
        io_res->layout_xform == (uint8_t)LITENPU_EXEC_LAYOUT_XFORM_NONE) {
        litenpu_mem_kind_t        bo_kind = litenpu_bo_memory_kind(out_view->bo);
        bool                      is_dev_res = sess_mem_kind_is_device_resident(bo_kind);
        bool                      is_state_inout =
            (info->direction == (uint8_t)LITENPU_IO_DIR_STATE_INOUT);
        litenpu_liveness_result_t lv;
        litenpu_bo_t             *eff_bo;

        if (is_dev_res) {
            rc = sess_check_device_resident_plan(core, runner, info, bo_kind, true);
            if (rc != LITENPU_OK) {
                return rc;
            }
        }
        if (bo_kind == LITENPU_MEM_KIND_IMPORTED_USERPTR) {
            if (dev != NULL && dev->num_cores > 0u &&
                dev->cores[0].caps.mem_is_device_local != 0u) {
                litenpu_exec_error_session_set(
                    core,
                    "IMPORTED_USERPTR output BO unsupported on device-local VRAM backend",
                    LITENPU_ERR_UNSUPPORTED_OP);
                return LITENPU_ERR_UNSUPPORTED_OP;
            }
            if ((litenpu_bo_alloc_flags(out_view->bo) &
                 (uint32_t)LITENPU_BO_IMPORT_FLAG_WRITE) == 0u) {
                litenpu_exec_error_session_set(
                    core,
                    "Read-only IMPORTED_USERPTR BO cannot be bound as output",
                    LITENPU_ERR_UNSUPPORTED_OP);
                return LITENPU_ERR_UNSUPPORTED_OP;
            }
        }
        if (is_state_inout) {
            rc = sess_check_state_inout_plan(core, runner);
            if (rc != LITENPU_OK) {
                return rc;
            }
        }
        if (!sess_eval_direct_liveness(core, 1u, io_idx, out_view, info, io_res,
                                       false, !(is_dev_res || is_state_inout), &lv)) {
            int lrc = litenpu_liveness_reason_rc(lv.reason_code);
            if ((is_dev_res || is_state_inout) &&
                (lrc == LITENPU_OK || lrc == LITENPU_ERR_BAD_PLAN)) {
                lrc = LITENPU_ERR_UNSUPPORTED_OP;
            }
            litenpu_exec_error_session_set(core, lv.reason != NULL ? lv.reason
                                                   : "Direct output BO rejected by liveness",
                           lrc != LITENPU_OK ? lrc : LITENPU_ERR_UNSUPPORTED_OP);
            return (lrc != LITENPU_OK) ? lrc : LITENPU_ERR_UNSUPPORTED_OP;
        }
        if (is_state_inout &&
            ((lv.flags & (uint32_t)LITENPU_LIVENESS_FLAG_STATE_INOUT) == 0u ||
             lv.reason_code != (int)LITENPU_LIVENESS_REASON_OK)) {
            litenpu_exec_error_session_set(
                core,
                lv.reason != NULL ? lv.reason
                                  : "STATE_INOUT output binding failed static liveness admission",
                LITENPU_ERR_UNSUPPORTED_OP);
            return LITENPU_ERR_UNSUPPORTED_OP;
        }
        if (is_dev_res &&
            (litenpu_runner_num_outputs(runner) != 1u || io_idx != 0u)) {
            litenpu_exec_error_session_set(
                core,
                "DEVICE_ONLY output BO requires host staging on multi-output model (unsupported)",
                LITENPU_ERR_UNSUPPORTED_OP);
            return LITENPU_ERR_UNSUPPORTED_OP;
        }
        if (out_view->bo_offset == 0ULL &&
            (!is_state_inout ||
             litenpu_bo_size(out_view->bo) == (uint64_t)info->byte_size)) {
            eff_bo = out_view->bo;
        } else {
            rc = litenpu_bo_subview(
                dev,
                out_view->bo,
                out_view->bo_offset,
                (uint64_t)info->byte_size,
                &io_res->subview_bo
            );
            if (rc != LITENPU_OK) {
                litenpu_exec_error_session_set(core, "Failed to create output BO subview", rc);
                return rc;
            }
            io_res->subview_bo->reserved = (uint8_t)LITENPU_BO_TAG_SESSION_SUBVIEW;
            eff_bo = io_res->subview_bo;
        }
        if (is_dev_res &&
            !runner_direct_io_eligible(runner, true, false, io_idx, info,
                                       eff_bo, NULL, NULL)) {
            litenpu_exec_error_session_set(
                core,
                "DEVICE_ONLY output BO requires host staging (direct-IO path unavailable)",
                LITENPU_ERR_UNSUPPORTED_OP);
            return LITENPU_ERR_UNSUPPORTED_OP;
        }
        if (is_state_inout &&
            litenpu_runner_num_inputs(runner) == 1u &&
            litenpu_runner_num_outputs(runner) == 1u &&
            !runner_direct_io_eligible(runner, true, false, io_idx, info,
                                       eff_bo, host_p, NULL)) {
            litenpu_exec_error_session_set(
                core,
                "STATE_INOUT output BO ineligible for direct-IO (host staging forbidden)",
                LITENPU_ERR_UNSUPPORTED_OP);
            return LITENPU_ERR_UNSUPPORTED_OP;
        }
        run_out_out->bo_opt    = eff_bo;
        run_out_out->data      = host_p;
        run_out_out->byte_size = info->byte_size;
        return LITENPU_OK;
    }

    if (info->direction == (uint8_t)LITENPU_IO_DIR_STATE_INOUT) {
        litenpu_exec_error_session_set(
            core,
            "STATE_INOUT output binding requires native contiguous HOST_VISIBLE BO (host staging unsupported)",
            LITENPU_ERR_UNSUPPORTED_OP);
        return LITENPU_ERR_UNSUPPORTED_OP;
    }

    if (out_view->bo != NULL &&
        !sess_mem_kind_has_host_access(litenpu_bo_memory_kind(out_view->bo))) {
        litenpu_exec_error_session_set(
            core,
            "DEVICE_ONLY output BO does not support host staging, dequantization, or layout transform",
            LITENPU_ERR_UNSUPPORTED_OP);
        return LITENPU_ERR_UNSUPPORTED_OP;
    }

    if (out_view->bo == NULL &&
        sess_is_zero_copy_eligible(core, 1u, io_idx, out_view, info,
                                   io_res->is_contiguous, io_res->needs_quant,
                                   io_res->layout_xform, NULL)) {
        litenpu_bo_t *ext_bo = NULL;
        rc = sess_import_or_reuse_ext_bo(
            core,
            io_res,
            LITENPU_BO_OUTPUT,
            out_view->data,
            out_view->phys_addr,
            info->byte_size,
            &ext_bo
        );
        if (rc != LITENPU_OK) {
            litenpu_exec_error_session_set(core, "Zero-copy output BO import failed", rc);
            return rc;
        }
        run_out_out->data      = out_view->data;
        run_out_out->byte_size = info->byte_size;
        run_out_out->bo_opt    = ext_bo;
        return LITENPU_OK;
    }

    if (io_res->is_contiguous && !io_res->needs_quant &&
        io_res->layout_xform == (uint8_t)LITENPU_EXEC_LAYOUT_XFORM_NONE) {
        run_out_out->data      = host_p;
        run_out_out->byte_size = info->byte_size;
        run_out_out->bo_opt    = NULL;
    } else {
        run_out_out->data      = io_res->staging_host;
        run_out_out->byte_size = info->byte_size;
        run_out_out->bo_opt    = NULL;
    }
    return LITENPU_OK;
}


int sess_run_locked(
    litenpu_exec_core_t           *core,
    const litenpu_tensor_view_t *inputs,
    uint32_t                     num_in,
    litenpu_tensor_view_t       *outputs,
    uint32_t                     num_out,
    uint32_t                     flags,
    litenpu_run_stats_t         *stats_out)
{
    litenpu_runner_in_t *run_ins;
    litenpu_runner_out_t *run_outs;
    litenpu_runner_in_t static_run_ins[LITENPU_SESSION_MAX_STATIC_IO];
    litenpu_runner_out_t static_run_outs[LITENPU_SESSION_MAX_STATIC_IO];
    litenpu_runner_prepack_binding_t
        prepack_bindings[LITENPU_SESSION_PREPACK_FUSE_MAX_IO];
    bool allow_fuse = (num_in <= (uint32_t)LITENPU_SESSION_PREPACK_FUSE_MAX_IO);
    sess_io_res_t in_res_static[LITENPU_SESSION_MAX_STATIC_IO];
    sess_io_res_t out_res_static[LITENPU_SESSION_MAX_STATIC_IO];
    sess_io_res_t *in_res  = in_res_static;
    sess_io_res_t *out_res = out_res_static;
    size_t static_bump_off = 0u;
    uint32_t i;
    uint32_t prepared_in = 0u;
    uint32_t prepared_out = 0u;
    const litenpu_model_t *model;
    litenpu_device_t *dev;
    litenpu_exec_io_state_t *io;
    litenpu_runner_t *runner;
    int rc = LITENPU_OK;

    model = litenpu_exec_core_model(core);
    dev = litenpu_exec_core_dev(core);
    io = litenpu_exec_core_state_io(core);
    runner = litenpu_exec_core_runner(core);
    if (num_in != litenpu_model_num_inputs(model) ||
        num_out != litenpu_model_num_outputs(model)) {
        litenpu_exec_error_session_set(core, "Input/output tensor count mismatch", LITENPU_ERR_INVALID_ARG);
        return LITENPU_ERR_INVALID_ARG;
    }

    run_ins  = (io != NULL && io->dyn_run_ins != NULL)  ? io->dyn_run_ins  : static_run_ins;
    run_outs = (io != NULL && io->dyn_run_outs != NULL) ? io->dyn_run_outs : static_run_outs;

    if (num_in > LITENPU_SESSION_MAX_STATIC_IO) {
        if (dev == NULL || dev->hooks.host_alloc == NULL) {
            litenpu_exec_error_session_set(core, "Too many inputs without host_alloc", LITENPU_ERR_POOL_EXHAUSTED);
            return LITENPU_ERR_POOL_EXHAUSTED;
        }
        in_res = sess_dyn_in_res(core);
        if (in_res == NULL) {
            litenpu_exec_error_session_set(core, "Input tracking storage unavailable", LITENPU_ERR_NO_MEM);
            return LITENPU_ERR_NO_MEM;
        }
        litenpu_drv_memzero(in_res, (size_t)num_in * sizeof(sess_io_res_t));
    }

    if (num_out > LITENPU_SESSION_MAX_STATIC_IO) {
        if (dev == NULL || dev->hooks.host_alloc == NULL) {
            litenpu_exec_error_session_set(core, "Too many outputs without host_alloc", LITENPU_ERR_POOL_EXHAUSTED);
            return LITENPU_ERR_POOL_EXHAUSTED;
        }
        out_res = sess_dyn_out_res(core);
        if (out_res == NULL) {
            litenpu_exec_error_session_set(core, "Output tracking storage unavailable", LITENPU_ERR_NO_MEM);
            return LITENPU_ERR_NO_MEM;
        }
        litenpu_drv_memzero(out_res, (size_t)num_out * sizeof(sess_io_res_t));
    }

    if (allow_fuse && num_in == 0u) {
        litenpu_drv_memzero(prepack_bindings, sizeof(prepack_bindings[0]));
    }
    for (i = 0u; i < num_in; ++i) {
        rc = sess_prepare_input_binding(
            core, dev, io, runner, i, &inputs[i], false, &static_bump_off, &run_ins[i],
            &in_res[i], allow_fuse ? &prepack_bindings[i] : NULL, allow_fuse);
        prepared_in = i + 1u;
        if (rc != LITENPU_OK) {
            goto done;
        }
    }

    for (i = 0u; i < num_out; ++i) {
        rc = sess_prepare_output_binding(
            core, dev, io, runner, i, &outputs[i], false, false, &static_bump_off, &run_outs[i], &out_res[i]);
        prepared_out = i + 1u;
        if (rc != LITENPU_OK) {
            goto done;
        }
    }

    if (num_in == 1u && num_out == 1u &&
        run_ins[0].bo_opt != NULL && run_outs[0].bo_opt != NULL &&
        (sess_mem_kind_is_device_resident(litenpu_bo_memory_kind(run_ins[0].bo_opt)) ||
         sess_mem_kind_is_device_resident(litenpu_bo_memory_kind(run_outs[0].bo_opt))) &&
        runner_bo_ranges_overlap(run_ins[0].bo_opt, (uint64_t)run_ins[0].byte_size,
                                 run_outs[0].bo_opt, (uint64_t)run_outs[0].byte_size)) {
        rc = LITENPU_ERR_UNSUPPORTED_OP;
        litenpu_exec_error_session_set(
            core,
            "Overlapping DEVICE_ONLY input/output BOs require host staging (unsupported)",
            rc);
        goto done;
    }

    rc = sess_admit_state_inout_pair(core, runner, run_ins, num_in,
                                     run_outs, num_out);
    if (rc != LITENPU_OK) {
        goto done;
    }

    rc = ltr_runner_run_multi_flags_ex(
        runner, run_ins, allow_fuse ? prepack_bindings : NULL, num_in,
        run_outs, num_out, flags, stats_out);
    if (rc != LITENPU_OK) {
        litenpu_exec_error_session_set(core, "litenpu_runner_run_multi failed", rc);
        goto done;
    }

    for (i = 0u; i < num_out; ++i) {
        const sess_io_res_t *r = &out_res[i];
        rc = sess_unpack_output_view(
            core, i, &outputs[i], r->staging_host,
            (uint64_t)r->staging_bytes, r->view_span_bytes,
            r->is_contiguous, r->needs_quant, r->layout_xform,
            r->elem_count, r->elem_bytes
        );
        if (rc != LITENPU_OK) {
            goto done;
        }
    }
    {
        uint64_t h2c_bytes = 0ULL;
        uint64_t c2h_bytes = 0ULL;

        for (i = 0u; i < num_in; ++i) {
            if (in_res[i].staging_host != NULL) {
                h2c_bytes += (uint64_t)run_ins[i].byte_size;
            } else if (run_ins[i].bo_opt == NULL) {
                h2c_bytes += (uint64_t)run_ins[i].byte_size;
            }
        }
        for (i = 0u; i < num_out; ++i) {
            if (out_res[i].staging_host != NULL) {
                c2h_bytes += (uint64_t)out_res[i].staging_bytes;
            } else if (run_outs[i].bo_opt == NULL) {
                c2h_bytes += out_res[i].view_span_bytes;
            }
        }
        litenpu_sync_inst_record_io_run(dev, h2c_bytes, c2h_bytes);
    }

    litenpu_exec_error_session_clear(core);

done:
    sess_release_io_res_list(dev, in_res, prepared_in);
    sess_release_io_res_list(dev, out_res, prepared_out);
    return rc;
}


size_t litenpu_exec_core_io_res_size(void)
{
    return sizeof(sess_io_res_t);
}


int litenpu_exec_io_test_prepare_legacy_input(
    litenpu_exec_core_t *core,
    uint32_t io_idx,
    const litenpu_tensor_view_t *view,
    uint8_t *staging_copy_out,
    size_t staging_copy_cap,
    litenpu_exec_core_test_legacy_prepare_result_t *result_out)
{
    litenpu_runner_in_t rin;
    litenpu_runner_prepack_binding_t pb;
    sess_io_res_t res;
    litenpu_device_t *dev;
    litenpu_exec_io_state_t *io;
    litenpu_runner_t *runner;
    size_t bump = 0u;
    size_t copy_avail = 0u;
    size_t copy_n = 0u;
    int rc;

    if (result_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    litenpu_drv_memzero(result_out, sizeof(*result_out));
    if (core == NULL || view == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    dev = litenpu_exec_core_dev(core);
    io = litenpu_exec_core_state_io(core);
    runner = litenpu_exec_core_runner(core);
    litenpu_drv_memzero(&rin, sizeof(rin));
    litenpu_drv_memzero(&pb, sizeof(pb));
    litenpu_drv_memzero(&res, sizeof(res));
    rc = sess_prepare_input_binding(core, dev, io, runner, io_idx, view, false, &bump,
                                    &rin, &res, &pb, false);
    if (rc == LITENPU_OK) {
        result_out->has_staging  = (res.staging_host != NULL);
        result_out->staging_id   = (res.staging_host != NULL)
            ? (uint64_t)(uintptr_t)res.staging_host : 0ULL;
        result_out->staging_bytes = res.staging_bytes;
        result_out->run_uses_staging =
            (res.staging_host != NULL &&
             (uintptr_t)rin.data == (uintptr_t)res.staging_host);
        result_out->run_byte_size = rin.byte_size;
        result_out->prepack_flags = pb.flags;
        if (res.staging_host != NULL) {
            if (result_out->run_uses_staging &&
                (size_t)rin.byte_size <= res.staging_bytes) {
                copy_avail = (size_t)rin.byte_size;
            } else {
                copy_avail = res.staging_bytes;
            }
            if (staging_copy_out != NULL && staging_copy_cap > 0u) {
                copy_n = (copy_avail < staging_copy_cap)
                    ? copy_avail : staging_copy_cap;
                litenpu_drv_memcpy(staging_copy_out, res.staging_host, copy_n);
                result_out->copied_bytes = copy_n;
            }
            result_out->copy_truncated = (copy_avail > copy_n);
        }
    }
    sess_release_io_res_list(dev, &res, 1u);
    return rc;
}


static bool ctx_io_name_eq(const char *a, const char *b)
{
    size_t i = 0u;
    if (a == NULL || b == NULL) {
        return false;
    }
    while (a[i] != '\0' && b[i] != '\0') {
        if (a[i] != b[i]) {
            return false;
        }
        ++i;
    }
    return a[i] == b[i];
}


int litenpu_exec_io_context_resolve_inputs(
    litenpu_exec_core_t            *core,
    const litenpu_tensor_view_t  *inputs,
    uint32_t                      num_in,
    const litenpu_tensor_view_t **views_out,
    uint32_t                     *num_out)
{
    if (inputs == NULL && num_in == 0u) {
        if (litenpu_exec_core_state_io(core)->ctx_io->in_bound_count != litenpu_exec_core_get_num_inputs(core)) {
            litenpu_exec_error_context_set(core, "Bound input views are incomplete", LITENPU_ERR_INVALID_ARG);
            return LITENPU_ERR_INVALID_ARG;
        }
        *views_out = litenpu_exec_core_state_io(core)->ctx_io->in_views;
        *num_out   = litenpu_exec_core_get_num_inputs(core);
        return LITENPU_OK;
    }
    if (inputs == NULL) {
        litenpu_exec_error_context_set(core, "NULL inputs array", LITENPU_ERR_NULL_PTR);
        return LITENPU_ERR_NULL_PTR;
    }
    if (num_in != litenpu_exec_core_get_num_inputs(core)) {
        litenpu_exec_error_context_set(core, "Input tensor count mismatch", LITENPU_ERR_INVALID_ARG);
        return LITENPU_ERR_INVALID_ARG;
    }
    *views_out = inputs;
    *num_out   = num_in;
    return LITENPU_OK;
}


int litenpu_exec_io_context_resolve_outputs(
    litenpu_exec_core_t      *core,
    litenpu_tensor_view_t  *outputs,
    uint32_t                num_out,
    litenpu_tensor_view_t **views_out,
    uint32_t               *out_num)
{
    if (outputs == NULL && num_out == 0u) {
        if (litenpu_exec_core_state_io(core)->ctx_io->out_bound_count != litenpu_exec_core_get_num_outputs(core)) {
            litenpu_exec_error_context_set(core, "Bound output views are incomplete", LITENPU_ERR_INVALID_ARG);
            return LITENPU_ERR_INVALID_ARG;
        }
        *views_out = litenpu_exec_core_state_io(core)->ctx_io->out_views;
        *out_num   = litenpu_exec_core_get_num_outputs(core);
        return LITENPU_OK;
    }
    if (outputs == NULL) {
        litenpu_exec_error_context_set(core, "NULL outputs array", LITENPU_ERR_NULL_PTR);
        return LITENPU_ERR_NULL_PTR;
    }
    if (num_out != litenpu_exec_core_get_num_outputs(core)) {
        litenpu_exec_error_context_set(core, "Output tensor count mismatch", LITENPU_ERR_INVALID_ARG);
        return LITENPU_ERR_INVALID_ARG;
    }
    *views_out = outputs;
    *out_num   = num_out;
    return LITENPU_OK;
}


int litenpu_exec_core_context_bind_io(
    litenpu_exec_core_t           *core,
    const char                  *name,
    const litenpu_tensor_view_t *view)
{
    litenpu_io_info_t in_info;
    litenpu_io_info_t out_info;
    int32_t in_idx = -1;
    int32_t out_idx = -1;
    uint32_t i;
    const char *err_msg = NULL;
    int rc;

    litenpu_exec_io_state_t *io_state = (core != NULL) ? litenpu_exec_core_state_io(core) : NULL;
    litenpu_exec_io_ctx_state_t *ctx_io = (io_state != NULL) ? io_state->ctx_io : NULL;

    if (core == NULL || name == NULL || view == NULL) {
        if (core != NULL) {
            litenpu_exec_error_context_set(core, "NULL argument in litenpu_context_bind_io", LITENPU_ERR_NULL_PTR);
        }
        return LITENPU_ERR_NULL_PTR;
    }
    if (name[0] == '\0') {
        litenpu_exec_error_context_set(core, "Empty IO binding name", LITENPU_ERR_INVALID_ARG);
        return LITENPU_ERR_INVALID_ARG;
    }
    litenpu_drv_memzero(&in_info, sizeof(in_info));
    litenpu_drv_memzero(&out_info, sizeof(out_info));

    for (i = 0u; i < litenpu_exec_core_get_num_inputs(core); ++i) {
        litenpu_io_info_t probe;
        litenpu_drv_memzero(&probe, sizeof(probe));
        rc = litenpu_model_get_input_info(litenpu_exec_core_model(core), i, &probe);
        if (rc != LITENPU_OK) {
            litenpu_exec_error_context_set(core, "Failed to query model input info", rc);
            return rc;
        }
        if (ctx_io_name_eq(probe.name, name)) {
            in_idx = (int32_t)i;
            in_info = probe;
            break;
        }
    }
    for (i = 0u; i < litenpu_exec_core_get_num_outputs(core); ++i) {
        litenpu_io_info_t probe;
        litenpu_drv_memzero(&probe, sizeof(probe));
        rc = litenpu_model_get_output_info(litenpu_exec_core_model(core), i, &probe);
        if (rc != LITENPU_OK) {
            litenpu_exec_error_context_set(core, "Failed to query model output info", rc);
            return rc;
        }
        if (ctx_io_name_eq(probe.name, name)) {
            out_idx = (int32_t)i;
            out_info = probe;
            break;
        }
    }
    if (in_idx < 0 && out_idx < 0) {
        litenpu_exec_error_context_set(core, "Unknown model IO binding name", LITENPU_ERR_INVALID_ARG);
        return LITENPU_ERR_INVALID_ARG;
    }
    if (in_idx >= 0) {
        rc = litenpu_session_validate_io_view(&in_info, view, &err_msg);
        if (rc != LITENPU_OK) {
            litenpu_exec_error_context_set(core, err_msg != NULL ? err_msg : "Invalid input binding view", rc);
            return rc;
        }
    }
    if (out_idx >= 0) {
        rc = litenpu_session_validate_io_view(&out_info, view, &err_msg);
        if (rc != LITENPU_OK) {
            litenpu_exec_error_context_set(core, err_msg != NULL ? err_msg : "Invalid output binding view", rc);
            return rc;
        }
    }
    if (in_idx >= 0) {
        uint32_t idx = (uint32_t)in_idx;
        ctx_io->in_views[idx] = *view;
        if (ctx_io->in_bound[idx] == 0u) {
            ctx_io->in_bound[idx] = 1u;
            ctx_io->in_bound_count += 1u;
        }
    }
    if (out_idx >= 0) {
        uint32_t idx = (uint32_t)out_idx;
        ctx_io->out_views[idx] = *view;
        if (ctx_io->out_bound[idx] == 0u) {
            ctx_io->out_bound[idx] = 1u;
            ctx_io->out_bound_count += 1u;
        }
    }
    litenpu_exec_error_context_clear(core);
    return LITENPU_OK;
}
