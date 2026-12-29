/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Strictly Freestanding C99 L3 v6-only Model Runner - IO/prepack wrappers,
 * metadata/cache/direct-IO planning, pinning, workspace input/output copy and
 * hot IO stats/workspace-sync helpers split from `litenpu_runner.c`.
 *
 * Zero OS/POSIX/libc headers, zero direct allocator calls, and zero 64-bit `/` or `%`.
 */

#include "litenpu_types.h"

#include "litenpu_internal.h"
#include "litenpu_runner.h"
#include "litenpu_runner_internal.h"
#include "litenpu_runner_private.h"
#include "litenpu_runtime.h"
#include "litenpu_executor.h"
#include "litenpu_layout.h"
#include "litenpu_liveness.h"
#include "litenpu_range_sync.h"

/* IO Info Prepack / Storage Geometry Wrappers (approved `lp_layout_io_*` primitives) --------- */

bool litenpu_io_requires_prepack(const litenpu_io_info_t *info)
{
    return (info != NULL) &&
           (info->prepack_kind != (uint8_t)LITENPU_IO_PREPACK_NONE);
}

uint32_t litenpu_io_logical_channels(const litenpu_io_info_t *info)
{
    uint32_t ch = 0u;

    if (info == NULL ||
        lp_layout_io_logical_channels(info->ndim, info->shape,
                                       info->layout, &ch) != LITENPU_OK) {
        return 0u;
    }
    return ch;
}

int litenpu_io_logical_rows(const litenpu_io_info_t *info, uint32_t *rows_out)
{
    if (info == NULL || rows_out == NULL) {
        return -1;
    }
    if (lp_layout_io_logical_rows(info->ndim, info->shape, info->layout,
                                   rows_out) != LITENPU_OK) {
        return -1;
    }
    return 0;
}

int litenpu_io_storage_bytes(const litenpu_io_info_t *info, uint32_t *out_bytes)
{
    uint32_t storage = 0u;

    if (info == NULL || out_bytes == NULL) {
        return -1;
    }
    if (lp_layout_io_storage_bytes(info->prepack_kind, info->dtype,
                                    info->ndim, info->shape, info->layout,
                                    info->row_stride_bytes, info->byte_size,
                                    &storage) != LITENPU_OK) {
        return -1;
    }
    *out_bytes = storage;
    return 0;
}

/* Coalesced Exact-Range Sync Helpers ----------------------------------------------------------- */

int runner_range_sync_flush(litenpu_range_sync_plan_t *plan)
{
    int rc;

    rc = litenpu_range_sync_plan_execute(plan, NULL);
    if (rc != LITENPU_OK) {
        return rc;
    }
    litenpu_range_sync_plan_reset(plan);
    return LITENPU_OK;
}

static int runner_range_sync_add_slot(
    litenpu_range_sync_plan_t *plan,
    uint32_t                   slot,
    uint64_t                   offset_bytes,
    uint64_t                   size_bytes,
    uint32_t                   dir,
    bool                       ws_validated)
{
    int rc;

    rc = ws_validated
        ? litenpu_range_sync_plan_add_slot_prevalidated(
              plan, slot, offset_bytes, size_bytes, dir, true)
        : litenpu_range_sync_plan_add_slot_checked(
              plan, slot, offset_bytes, size_bytes, dir, false);
    if (rc == LITENPU_ERR_POOL_EXHAUSTED) {
        rc = runner_range_sync_flush(plan);
        if (rc != LITENPU_OK) {
            return rc;
        }
        rc = ws_validated
            ? litenpu_range_sync_plan_add_slot_prevalidated(
                  plan, slot, offset_bytes, size_bytes, dir, true)
            : litenpu_range_sync_plan_add_slot_checked(
                  plan, slot, offset_bytes, size_bytes, dir, false);
    }
    return rc;
}

int runner_range_sync_add_bo(
    litenpu_range_sync_plan_t *plan,
    litenpu_bo_t              *bo,
    uint64_t                   offset_bytes,
    uint64_t                   size_bytes,
    uint32_t                   dir)
{
    int rc;

    rc = litenpu_range_sync_plan_add_bo(plan, bo, offset_bytes,
                                        size_bytes, dir);
    if (rc == LITENPU_ERR_POOL_EXHAUSTED) {
        rc = runner_range_sync_flush(plan);
        if (rc != LITENPU_OK) {
            return rc;
        }
        rc = litenpu_range_sync_plan_add_bo(plan, bo, offset_bytes,
                                            size_bytes, dir);
    }
    return rc;
}

/* Range / Flags / IO Validation Helpers -------------------------------------------------------- */

static bool runner_range_ok(uint64_t off, uint64_t len, uint64_t cap)
{
    if (off > cap) {
        return false;
    }
    return len <= (cap - off);
}



static ltr_io_cache_t *runner_io_cache_in(litenpu_runner_t *runner, uint32_t idx)
{
    if (runner == NULL || idx >= (uint32_t)LITENPU_RUNNER_STATIC_MAX_IO) {
        return NULL;
    }
    return &runner->io_cache_ins[idx];
}

static ltr_io_cache_t *runner_io_cache_out(litenpu_runner_t *runner, uint32_t idx)
{
    if (runner == NULL || idx >= (uint32_t)LITENPU_RUNNER_STATIC_MAX_IO) {
        return NULL;
    }
    return &runner->io_cache_outs[idx];
}

/* Explicit BO memory_kind classification helpers (ADR-0016 §3 / D1.6a). */
static bool runner_mem_kind_has_host_access(litenpu_mem_kind_t kind)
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

static bool runner_mem_kind_is_device_resident(litenpu_mem_kind_t kind)
{
    return (kind == LITENPU_MEM_KIND_DEVICE_ONLY) ||
           (kind == LITENPU_MEM_KIND_IMPORTED_DMABUF);
}

static bool runner_mem_kind_needs_host_sync(litenpu_mem_kind_t kind)
{
    switch (kind) {
    case LITENPU_MEM_KIND_HOST_VISIBLE:
    case LITENPU_MEM_KIND_IMPORTED_USERPTR:
    case LITENPU_MEM_KIND_IMPORTED_DMABUF:
        return true;
    case LITENPU_MEM_KIND_ONCHIP:
    case LITENPU_MEM_KIND_DEVICE_ONLY:
    case LITENPU_MEM_KIND_MODEL_OWNED:
    default:
        return false;
    }
}

static uint8_t runner_cache_bo_kind_tag(const litenpu_bo_t *bo)
{
    const litenpu_bo_t *root;
    uint8_t tag;

    if (bo == NULL) {
        return 0u;
    }
    root = litenpu_bo_root_const(bo);
    tag = (uint8_t)((uint32_t)litenpu_bo_memory_kind(bo) & 0x0Fu);
    if (litenpu_bo_is_imported(bo)) {
        tag |= 0x80u;
    }
    if ((litenpu_bo_alloc_flags(bo) & (uint32_t)LITENPU_BO_IMPORT_FLAG_WRITE) != 0u) {
        tag |= 0x40u;
    }
    if (root != NULL && root->mem_ext_owned != 0u) {
        tag |= 0x20u;
    }
    return tag;
}

static int runner_validate_device_resident_bo_admission(
    litenpu_runner_t                       *runner,
    bool                                    is_output,
    uint32_t                                io_idx,
    const litenpu_io_info_t                *info,
    litenpu_bo_t                           *bo,
    const void                             *host_data,
    bool                                    prepack,
    const litenpu_runner_prepack_binding_t *pb,
    uint32_t                                num_inputs,
    uint32_t                                num_outputs)
{
    litenpu_mem_kind_t bo_kind;

    if (host_data != NULL) {
        return LITENPU_ERR_INVALID_ARG;
    }
    bo_kind = litenpu_bo_memory_kind(bo);
    if (bo_kind != LITENPU_MEM_KIND_DEVICE_ONLY &&
        bo_kind != LITENPU_MEM_KIND_IMPORTED_DMABUF) {
        return LITENPU_ERR_UNSUPPORTED_OP;
    }
    if (bo_kind == LITENPU_MEM_KIND_IMPORTED_DMABUF &&
        runner->caps.mem_is_device_local != 0u) {
        return LITENPU_ERR_UNSUPPORTED_OP;
    }
    if (info->direction == (uint8_t)LITENPU_IO_DIR_STATE_INOUT) {
        return LITENPU_ERR_UNSUPPORTED_OP;
    }
    if (litenpu_runner_forces_cpu(runner) ||
        runner->plan_info.cpu_fallback_layers > 0u ||
        runner->plan_info.layout_layers > 0u ||
        !runner->plan_info.pure_hw_single_seg) {
        return LITENPU_ERR_UNSUPPORTED_OP;
    }
    if (!is_output) {
        if (prepack || (pb != NULL && pb->flags != 0u)) {
            return LITENPU_ERR_UNSUPPORTED_OP;
        }
        if (runner->num_inputs != 1u || num_inputs != 1u || io_idx != 0u) {
            return LITENPU_ERR_UNSUPPORTED_OP;
        }
    } else {
        if (runner->num_outputs != 1u || num_outputs != 1u || io_idx != 0u) {
            return LITENPU_ERR_UNSUPPORTED_OP;
        }
    }
    if (!runner_direct_io_eligible(runner, is_output, false, io_idx,
                                   info, bo, host_data, NULL)) {
        return LITENPU_ERR_UNSUPPORTED_OP;
    }
    return LITENPU_OK;
}

static int runner_validate_state_bo_common(
    const litenpu_runner_t  *runner,
    const litenpu_io_info_t *info,
    const litenpu_bo_t      *bo,
    const void              *host_data)
{
    litenpu_mem_kind_t bo_kind;

    if (bo == NULL) {
        return LITENPU_ERR_UNSUPPORTED_OP;
    }
    if (bo->in_use == 0u) {
        return LITENPU_ERR_INVALID_ARG;
    }
    bo_kind = litenpu_bo_memory_kind(bo);
    if (bo_kind == LITENPU_MEM_KIND_ONCHIP ||
        bo_kind == LITENPU_MEM_KIND_MODEL_OWNED) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (bo_kind != LITENPU_MEM_KIND_HOST_VISIBLE ||
        litenpu_bo_is_imported(bo)) {
        return LITENPU_ERR_UNSUPPORTED_OP;
    }
    if (bo->host_ptr == NULL) {
        return LITENPU_ERR_UNSUPPORTED_OP;
    }
    if (host_data != NULL && host_data != (const void *)bo->host_ptr) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (bo->dev_addr == LITENPU_DEV_ADDR_INVALID ||
        (bo->dev_addr & ((uint64_t)LITENPU_ALIGN_BYTES - 1ULL)) != 0ULL ||
        (bo->sub_offset & ((uint64_t)LITENPU_ALIGN_BYTES - 1ULL)) != 0ULL) {
        return LITENPU_ERR_ALIGNMENT;
    }
    if (bo->size_bytes < (uint64_t)info->byte_size ||
        bo->dev_addr < (uint64_t)info->arena_offset ||
        (uintptr_t)bo->host_ptr < (uintptr_t)info->arena_offset) {
        return LITENPU_ERR_BOUNDS;
    }
    if (runner->dev != NULL &&
        bo->owner_dev != NULL && bo->owner_dev != runner->dev) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (bo->is_subview != 0u) {
        const litenpu_bo_t *parent = bo->parent;
        if (parent == NULL || parent->in_use == 0u) {
            return LITENPU_ERR_INVALID_ARG;
        }
        if (litenpu_bo_memory_kind(parent) != LITENPU_MEM_KIND_HOST_VISIBLE ||
            litenpu_bo_is_imported(parent) ||
            parent->host_ptr == NULL) {
            return LITENPU_ERR_UNSUPPORTED_OP;
        }
        if (runner->dev != NULL &&
            parent->owner_dev != NULL && parent->owner_dev != runner->dev) {
            return LITENPU_ERR_INVALID_ARG;
        }
        if (bo->sub_offset > parent->size_bytes ||
            bo->size_bytes > (parent->size_bytes - bo->sub_offset) ||
            bo->dev_addr != (parent->dev_addr + bo->sub_offset)) {
            return LITENPU_ERR_BOUNDS;
        }
    }
    if (runner_bo_aliases_slot_pool(runner, bo)) {
        return LITENPU_ERR_INVALID_ARG;
    }
    return LITENPU_OK;
}

/*
 * Sole runtime admission authority for `STATE_INOUT` v0 bindings (ADR-0018).
 * Enforces single state pair, pure-HW no-fallback plan, HOST_VISIBLE-only BOs
 * (`host_ptr != NULL`, non-imported), role-aware static liveness acceptance for
 * both input and output roles, and strict pairwise BO non-overlap (never
 * silently falling back to host staging on any violation).
 */
static int runner_validate_state_inout_admission(
    litenpu_runner_t                         *runner,
    const litenpu_runner_in_t                *inputs,
    const litenpu_runner_prepack_binding_t   *prepack_bindings,
    uint32_t                                  num_inputs,
    const litenpu_runner_out_t               *outputs,
    uint32_t                                  num_outputs)
{
    uint32_t state_in_count = 0u;
    uint32_t state_out_count = 0u;
    uint32_t state_in_idx = 0u;
    uint32_t state_out_idx = 0u;
    const litenpu_io_info_t *in_info;
    const litenpu_io_info_t *out_info;
    const litenpu_bo_t      *in_bo;
    const litenpu_bo_t      *out_bo;
    litenpu_liveness_view_req_t req;
    litenpu_liveness_result_t   lv_in;
    litenpu_liveness_result_t   lv_out;
    uint32_t i;
    int      rc;

    for (i = 0u; i < num_inputs; ++i) {
        if (runner->inputs[i].direction == (uint8_t)LITENPU_IO_DIR_STATE_INOUT) {
            if (state_in_count == 0u) {
                state_in_idx = i;
            }
            state_in_count += 1u;
        }
    }
    for (i = 0u; i < num_outputs; ++i) {
        if (runner->outputs[i].direction == (uint8_t)LITENPU_IO_DIR_STATE_INOUT) {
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
        return LITENPU_ERR_UNSUPPORTED_OP;
    }
    if (runner->rt_model == NULL || runner->ws == NULL) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (litenpu_runner_forces_cpu(runner) ||
        runner->plan_info.cpu_fallback_layers > 0u ||
        runner->plan_info.layout_layers > 0u ||
        !runner->plan_info.pure_hw_single_seg) {
        return LITENPU_ERR_UNSUPPORTED_OP;
    }

    in_info  = &runner->inputs[state_in_idx];
    out_info = &runner->outputs[state_out_idx];
    if (in_info->dtype != out_info->dtype ||
        in_info->ndim != out_info->ndim ||
        in_info->ndim == 0u || in_info->ndim > 4u ||
        in_info->byte_size == 0u ||
        in_info->byte_size != out_info->byte_size ||
        in_info->arena_offset != out_info->arena_offset ||
        in_info->row_stride_bytes != out_info->row_stride_bytes ||
        in_info->layout != (uint8_t)LITENPU_IO_LAYOUT_RAW ||
        out_info->layout != (uint8_t)LITENPU_IO_LAYOUT_RAW ||
        in_info->prepack_kind != (uint8_t)LITENPU_IO_PREPACK_NONE ||
        out_info->prepack_kind != (uint8_t)LITENPU_IO_PREPACK_NONE ||
        in_info->dtype == (uint8_t)LITENPU_DTYPE_INT4 ||
        in_info->dtype == (uint8_t)LITENPU_DTYPE_UINT4) {
        return LITENPU_ERR_UNSUPPORTED_OP;
    }
    for (i = 0u; i < (uint32_t)in_info->ndim; ++i) {
        if (in_info->shape[i] != out_info->shape[i]) {
            return LITENPU_ERR_UNSUPPORTED_OP;
        }
    }
    if ((in_info->arena_offset & ((uint32_t)LITENPU_ALIGN_BYTES - 1u)) != 0u ||
        (in_info->byte_size & ((uint32_t)LITENPU_ALIGN_BYTES - 1u)) != 0u) {
        return LITENPU_ERR_ALIGNMENT;
    }
    if (prepack_bindings != NULL && prepack_bindings[state_in_idx].flags != 0u) {
        return LITENPU_ERR_UNSUPPORTED_OP;
    }
    if (inputs[state_in_idx].byte_size != in_info->byte_size) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (outputs[state_out_idx].byte_size < out_info->byte_size) {
        return LITENPU_ERR_BOUNDS;
    }

    in_bo  = inputs[state_in_idx].bo_opt;
    out_bo = outputs[state_out_idx].bo_opt;
    rc = runner_validate_state_bo_common(runner, in_info, in_bo,
                                         inputs[state_in_idx].data);
    if (rc != LITENPU_OK) {
        return rc;
    }
    rc = runner_validate_state_bo_common(runner, out_info, out_bo,
                                         outputs[state_out_idx].data);
    if (rc != LITENPU_OK) {
        return rc;
    }

    /* Pairwise non-overlap: distinct BOs or strictly disjoint subviews of one
     * root HOST_VISIBLE BO. Overlapping / same-range updates fail explicitly. */
    if (runner_bo_ranges_overlap(in_bo, (uint64_t)in_info->byte_size,
                                 out_bo, (uint64_t)out_info->byte_size)) {
        return LITENPU_ERR_INVALID_ARG;
    }
    for (i = 0u; i < num_inputs; ++i) {
        if (i == state_in_idx || inputs[i].bo_opt == NULL) {
            continue;
        }
        if (runner_bo_ranges_overlap(inputs[i].bo_opt,
                                     (uint64_t)inputs[i].byte_size,
                                     out_bo, (uint64_t)out_info->byte_size)) {
            return LITENPU_ERR_INVALID_ARG;
        }
    }
    for (i = 0u; i < num_outputs; ++i) {
        if (i == state_out_idx || outputs[i].bo_opt == NULL) {
            continue;
        }
        if (runner_bo_ranges_overlap(outputs[i].bo_opt,
                                     (uint64_t)runner->outputs[i].byte_size,
                                     in_bo, (uint64_t)in_info->byte_size) ||
            runner_bo_ranges_overlap(outputs[i].bo_opt,
                                     (uint64_t)runner->outputs[i].byte_size,
                                     out_bo, (uint64_t)out_info->byte_size)) {
            return LITENPU_ERR_INVALID_ARG;
        }
    }

    /* Explicit D2A.1 role-aware static liveness check for both roles. */
    litenpu_drv_memzero(&req, sizeof(req));
    req.has_view_info             = true;
    req.require_ext_phys          = true;
    req.allow_padded_canonicalize = false;
    req.required_align_bytes      = (uint32_t)LITENPU_ALIGN_BYTES;
    req.view_info.view_dtype      = in_info->dtype;
    req.view_info.info_dtype      = in_info->dtype;
    req.view_info.view_layout     = (uint8_t)LITENPU_IO_LAYOUT_RAW;
    req.view_info.info_layout     = in_info->layout;
    req.view_info.layout_xform    = 0u;
    req.view_info.dtype_matches_info = true;
    req.view_info.fp32_boundary_quant = false;
    req.view_info.needs_quant     = false;
    req.view_info.packed4         = false;
    req.view_info.is_contiguous   = true;
    req.view_info.phys_addr_valid = true;
    req.view_info.has_bo          = true;
    req.view_info.elem_count      = 0u;
    req.view_info.elem_bytes      = 1u;
    req.view_info.model_byte_size = in_info->byte_size;
    req.view_info.bo_offset       = in_bo->sub_offset;
    req.view_info.phys_addr       = in_bo->dev_addr;
    req.view_info.view_span_bytes = (uint64_t)in_info->byte_size;

    litenpu_drv_memzero(&lv_in, sizeof(lv_in));
    rc = litenpu_liveness_eval_model_io_role(
        runner->rt_model, LITENPU_LIVENESS_ROLE_INPUT,
        state_in_idx, &req, &lv_in);
    if (rc != LITENPU_OK) {
        return rc;
    }
    if (!lv_in.eligible || !lv_in.plan_eligible || !lv_in.view_eligible ||
        lv_in.reason_code != (int)LITENPU_LIVENESS_REASON_OK ||
        (lv_in.flags & (uint32_t)LITENPU_LIVENESS_FLAG_STATE_INOUT) == 0u ||
        lv_in.evaluated_role != (uint8_t)LITENPU_LIVENESS_ROLE_INPUT ||
        (uint32_t)lv_in.buffer_slot != (uint32_t)LITENPU_RUNNER_SLOT_INPUT ||
        (lv_in.flags & ((uint32_t)LITENPU_LIVENESS_FLAG_RUNTIME_CANONICALIZE |
                        (uint32_t)LITENPU_LIVENESS_FLAG_PADDED_ROW_LAYOUT |
                        (uint32_t)LITENPU_LIVENESS_FLAG_PREPACK_REQUIRED |
                        (uint32_t)LITENPU_LIVENESS_FLAG_ALIAS_OVERLAP)) != 0u) {
        int lrc = litenpu_liveness_reason_rc(lv_in.reason_code);
        return (lrc != LITENPU_OK) ? lrc : LITENPU_ERR_UNSUPPORTED_OP;
    }

    req.view_info.bo_offset = out_bo->sub_offset;
    req.view_info.phys_addr = out_bo->dev_addr;
    litenpu_drv_memzero(&lv_out, sizeof(lv_out));
    rc = litenpu_liveness_eval_model_io_role(
        runner->rt_model, LITENPU_LIVENESS_ROLE_OUTPUT,
        state_out_idx, &req, &lv_out);
    if (rc != LITENPU_OK) {
        return rc;
    }
    if (!lv_out.eligible || !lv_out.plan_eligible || !lv_out.view_eligible ||
        lv_out.reason_code != (int)LITENPU_LIVENESS_REASON_OK ||
        (lv_out.flags & (uint32_t)LITENPU_LIVENESS_FLAG_STATE_INOUT) == 0u ||
        lv_out.evaluated_role != (uint8_t)LITENPU_LIVENESS_ROLE_OUTPUT ||
        (uint32_t)lv_out.buffer_slot != (uint32_t)LITENPU_RUNNER_SLOT_OUTPUT ||
        (lv_out.flags & ((uint32_t)LITENPU_LIVENESS_FLAG_RUNTIME_CANONICALIZE |
                         (uint32_t)LITENPU_LIVENESS_FLAG_PADDED_ROW_LAYOUT |
                         (uint32_t)LITENPU_LIVENESS_FLAG_PREPACK_REQUIRED |
                         (uint32_t)LITENPU_LIVENESS_FLAG_ALIAS_OVERLAP)) != 0u) {
        int lrc = litenpu_liveness_reason_rc(lv_out.reason_code);
        return (lrc != LITENPU_OK) ? lrc : LITENPU_ERR_UNSUPPORTED_OP;
    }
    return LITENPU_OK;
}

int runner_validate_io(
    litenpu_runner_t                         *runner,
    const litenpu_runner_in_t                *inputs,
    const litenpu_runner_prepack_binding_t   *prepack_bindings,
    uint32_t                                  num_inputs,
    const litenpu_runner_out_t               *outputs,
    uint32_t                                  num_outputs)
{
    uint32_t i;

    if (runner == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (num_inputs != runner->num_inputs || num_outputs != runner->num_outputs) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if ((num_inputs > 0u && inputs == NULL) ||
        (num_outputs > 0u && outputs == NULL)) {
        return LITENPU_ERR_NULL_PTR;
    }

    for (i = 0u; i < num_inputs; ++i) {
        const litenpu_io_info_t *info = &runner->inputs[i];
        const litenpu_runner_prepack_binding_t *pb =
            (prepack_bindings != NULL && prepack_bindings[i].flags != 0u)
                ? &prepack_bindings[i]
                : NULL;
        uint32_t logical_b = info->byte_size;
        uint32_t storage_b = logical_b;
        bool     prepack = false;

        if (info->prepack_kind != (uint8_t)LITENPU_IO_PREPACK_NONE) {
            if (ltr_prepack_meta_cached(info, runner_io_cache_in(runner, i),
                                        &prepack, &storage_b, NULL, NULL) != 0) {
                return LITENPU_ERR_BAD_PACKAGE;
            }
        }
        if (inputs[i].byte_size != logical_b &&
            !(prepack && inputs[i].byte_size == storage_b)) {
            return LITENPU_ERR_INVALID_ARG;
        }
        if (pb != NULL) {
            if ((pb->flags & ~LITENPU_RUNNER_PREPACK_KNOWN_MASK) != 0u ||
                ((pb->flags & LITENPU_RUNNER_PREPACK_VIEW) != 0u &&
                 (pb->flags & LITENPU_RUNNER_PREPACK_STORAGE) != 0u) ||
                ((pb->flags & (LITENPU_RUNNER_PREPACK_VIEW |
                               LITENPU_RUNNER_PREPACK_STORAGE)) == 0u) ||
                !prepack || pb->storage_bytes != storage_b) {
                return LITENPU_ERR_INVALID_ARG;
            }
        }
        if (inputs[i].bo_opt != NULL) {
            litenpu_bo_t      *bo = inputs[i].bo_opt;
            litenpu_mem_kind_t bo_kind;
            if (bo->in_use == 0u) {
                return LITENPU_ERR_INVALID_ARG;
            }
            if ((bo->dev_addr & ((uint64_t)LITENPU_ALIGN_BYTES - 1ULL)) != 0ULL) {
                return LITENPU_ERR_ALIGNMENT;
            }
            bo_kind = litenpu_bo_memory_kind(bo);
            if (bo_kind == LITENPU_MEM_KIND_ONCHIP ||
                bo_kind == LITENPU_MEM_KIND_MODEL_OWNED) {
                return LITENPU_ERR_INVALID_ARG;
            }
            if (bo->size_bytes < (uint64_t)inputs[i].byte_size) {
                return LITENPU_ERR_BOUNDS;
            }
            if (runner_mem_kind_is_device_resident(bo_kind)) {
                int adm_rc = runner_validate_device_resident_bo_admission(
                    runner, false, i, info, bo, inputs[i].data,
                    prepack, pb, num_inputs, num_outputs);
                if (adm_rc != LITENPU_OK) {
                    return adm_rc;
                }
            } else if (bo_kind == LITENPU_MEM_KIND_IMPORTED_USERPTR &&
                       runner->caps.mem_is_device_local != 0u) {
                return LITENPU_ERR_UNSUPPORTED_OP;
            }
        } else if (inputs[i].data == NULL && logical_b > 0u) {
            return (info->direction == (uint8_t)LITENPU_IO_DIR_STATE_INOUT)
                ? LITENPU_ERR_UNSUPPORTED_OP : LITENPU_ERR_NULL_PTR;
        }
        if (pb != NULL) {
            if ((pb->flags & LITENPU_RUNNER_PREPACK_VIEW) != 0u) {
                if (pb->view == NULL || pb->src == NULL ||
                    inputs[i].bo_opt != NULL ||
                    inputs[i].byte_size != logical_b) {
                    return LITENPU_ERR_INVALID_ARG;
                }
            } else {
                if (pb->src == NULL || inputs[i].byte_size != storage_b) {
                    return LITENPU_ERR_INVALID_ARG;
                }
            }
        }
    }

    for (i = 0u; i < num_outputs; ++i) {
        const litenpu_io_info_t *info = &runner->outputs[i];
        uint32_t logical_b = info->byte_size;

        if (outputs[i].byte_size < logical_b) {
            return LITENPU_ERR_BOUNDS;
        }
        if (outputs[i].bo_opt != NULL) {
            litenpu_bo_t      *bo = outputs[i].bo_opt;
            litenpu_mem_kind_t bo_kind;
            if (bo->in_use == 0u) {
                return LITENPU_ERR_INVALID_ARG;
            }
            if ((bo->dev_addr & ((uint64_t)LITENPU_ALIGN_BYTES - 1ULL)) != 0ULL) {
                return LITENPU_ERR_ALIGNMENT;
            }
            bo_kind = litenpu_bo_memory_kind(bo);
            if (bo_kind == LITENPU_MEM_KIND_ONCHIP ||
                bo_kind == LITENPU_MEM_KIND_MODEL_OWNED) {
                return LITENPU_ERR_INVALID_ARG;
            }
            if (bo->size_bytes < (uint64_t)logical_b) {
                return LITENPU_ERR_BOUNDS;
            }
            if (runner_mem_kind_is_device_resident(bo_kind)) {
                int adm_rc = runner_validate_device_resident_bo_admission(
                    runner, true, i, info, bo, outputs[i].data,
                    false, NULL, num_inputs, num_outputs);
                if (adm_rc != LITENPU_OK) {
                    return adm_rc;
                }
            } else if (bo_kind == LITENPU_MEM_KIND_IMPORTED_USERPTR) {
                if (runner->caps.mem_is_device_local != 0u ||
                    (litenpu_bo_alloc_flags(bo) &
                     (uint32_t)LITENPU_BO_IMPORT_FLAG_WRITE) == 0u) {
                    return LITENPU_ERR_UNSUPPORTED_OP;
                }
            }
        } else if (outputs[i].data == NULL && logical_b > 0u) {
            return (info->direction == (uint8_t)LITENPU_IO_DIR_STATE_INOUT)
                ? LITENPU_ERR_UNSUPPORTED_OP : LITENPU_ERR_NULL_PTR;
        }
    }

    {
        int state_rc = runner_validate_state_inout_admission(
            runner, inputs, prepack_bindings, num_inputs, outputs, num_outputs);
        if (state_rc != LITENPU_OK) {
            return state_rc;
        }
    }

    if (num_inputs == 1u && num_outputs == 1u &&
        inputs[0].bo_opt != NULL && outputs[0].bo_opt != NULL &&
        (runner_mem_kind_is_device_resident(litenpu_bo_memory_kind(inputs[0].bo_opt)) ||
         runner_mem_kind_is_device_resident(litenpu_bo_memory_kind(outputs[0].bo_opt))) &&
        runner_bo_ranges_overlap(inputs[0].bo_opt, (uint64_t)inputs[0].byte_size,
                                 outputs[0].bo_opt, (uint64_t)runner->outputs[0].byte_size)) {
        return LITENPU_ERR_UNSUPPORTED_OP;
    }
    return LITENPU_OK;
}

static int runner_ws_slot_view_ex(
    const litenpu_runner_t             *runner,
    uint32_t                            slot,
    const litenpu_rt_slot_overrides_t  *overrides,
    uint8_t                           **host_out,
    uint64_t                           *size_out,
    litenpu_bo_t                      **bo_out)
{
    const litenpu_rt_slot_t *ms;
    litenpu_bo_t            *bo;
    litenpu_mem_kind_t       bo_kind;

    if (host_out == NULL || size_out == NULL || bo_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *host_out = NULL;
    *size_out = 0ULL;
    *bo_out   = NULL;
    if (runner == NULL || runner->rt_model == NULL || runner->ws == NULL) {
        return LITENPU_ERR_INVALID_ARG;
    }
    ms = litenpu_rt_model_get_slot(runner->rt_model, slot);
    if (ms == NULL) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if (!litenpu_rt_workspace_sync_begin(runner->ws)) {
        return LITENPU_ERR_BAD_PLAN;
    }
    bo = litenpu_rt_slot_bo_ex_checked(runner->rt_model, runner->ws, slot,
                                       overrides, true);
    if (bo == NULL) {
        return LITENPU_ERR_BAD_PLAN;
    }
    bo_kind = litenpu_bo_memory_kind(bo);
    if (bo->space_id == (uint8_t)LITENPU_SPACE_ONCHIP ||
        bo_kind == LITENPU_MEM_KIND_ONCHIP) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if (runner_mem_kind_is_device_resident(bo_kind)) {
        return LITENPU_ERR_UNSUPPORTED_OP;
    }
    if (bo->host_ptr == NULL) {
        return LITENPU_ERR_BAD_PLAN;
    }
    *host_out = (uint8_t *)bo->host_ptr;
    *size_out = bo->size_bytes;
    *bo_out   = bo;
    return LITENPU_OK;
}

/* Direct-IO Eligibility & Override Planning Helpers -------------------------------------------- */

static void runner_cache_bo_key_build(
    const litenpu_bo_t      *bo,
    runner_cache_bo_key_t   *out)
{
    const litenpu_bo_t *root;

    litenpu_drv_memzero(out, sizeof(*out));
    if (bo == NULL) {
        return;
    }
    out->bo           = bo;
    out->parent       = bo->parent;
    out->dev_addr     = bo->dev_addr;
    out->size_bytes   = bo->size_bytes;
    out->sub_offset   = bo->sub_offset;
    out->host_ptr     = (uintptr_t)bo->host_ptr;
    out->generation   = bo->generation;
    out->slot_index   = (uint32_t)bo->slot_index;
    out->in_use       = bo->in_use;
    out->space_id     = bo->space_id;
    out->partition    = bo->partition;
    out->is_subview   = bo->is_subview;
    out->is_imported  = runner_cache_bo_kind_tag(bo);
    root = litenpu_bo_root_const(bo);
    out->root = root;
    if (root != NULL) {
        out->root_dev_addr    = root->dev_addr;
        out->root_size_bytes  = root->size_bytes;
        out->root_sub_offset  = root->sub_offset;
        out->root_host_ptr    = (uintptr_t)root->host_ptr;
        out->root_generation  = root->generation;
        out->root_slot_index  = (uint32_t)root->slot_index;
        out->root_in_use      = root->in_use;
        out->root_space_id    = root->space_id;
        out->root_is_imported = runner_cache_bo_kind_tag(root);
    }
}

static bool runner_cache_bo_key_matches(
    const runner_cache_bo_key_t *key,
    const litenpu_bo_t          *bo)
{
    const litenpu_bo_t *root;

    if (key == NULL || key->bo != bo) {
        return false;
    }
    if (bo == NULL) {
        return (key->root == NULL && key->parent == NULL &&
                key->dev_addr == 0ULL && key->size_bytes == 0ULL &&
                key->generation == 0u && key->in_use == 0u);
    }
    root = litenpu_bo_root_const(bo);
    if (key->parent != bo->parent ||
        key->dev_addr != bo->dev_addr ||
        key->size_bytes != bo->size_bytes ||
        key->sub_offset != bo->sub_offset ||
        key->host_ptr != (uintptr_t)bo->host_ptr ||
        key->generation != bo->generation ||
        key->slot_index != (uint32_t)bo->slot_index ||
        key->in_use != bo->in_use ||
        key->space_id != bo->space_id ||
        key->partition != bo->partition ||
        key->is_subview != bo->is_subview ||
        key->is_imported != runner_cache_bo_kind_tag(bo) ||
        key->root != root) {
        return false;
    }
    if (root == NULL) {
        return true;
    }
    return (key->root_dev_addr == root->dev_addr &&
            key->root_size_bytes == root->size_bytes &&
            key->root_sub_offset == root->sub_offset &&
            key->root_host_ptr == (uintptr_t)root->host_ptr &&
            key->root_generation == root->generation &&
            key->root_slot_index == (uint32_t)root->slot_index &&
            key->root_in_use == root->in_use &&
            key->root_space_id == root->space_id &&
            key->root_is_imported == runner_cache_bo_kind_tag(root));
}

static bool runner_cache_view_matches(
    const litenpu_tensor_view_t  *view,
    const runner_cache_view_key_t *key)
{
    uint32_t i;

    if (view == NULL || key == NULL) {
        return false;
    }
    if (key->data != view->data || key->bo != view->bo ||
        key->phys_addr != view->phys_addr ||
        key->bo_offset != view->bo_offset ||
        key->scale != view->scale ||
        key->zero_point != view->zero_point ||
        key->dtype != view->dtype || key->layout != view->layout ||
        key->ndim != view->ndim) {
        return false;
    }
    for (i = 0u; i < (uint32_t)LITENPU_TENSOR_MAX_DIMS; ++i) {
        if (key->shape[i] != view->shape[i] ||
            key->byte_strides[i] != view->byte_strides[i]) {
            return false;
        }
    }
    return true;
}

static bool runner_cache_req_matches(
    const litenpu_liveness_view_req_t *req,
    const runner_cache_req_key_t      *key)
{
    return (key->view_dtype == req->view_info.view_dtype &&
            key->info_dtype == req->view_info.info_dtype &&
            key->view_layout == req->view_info.view_layout &&
            key->info_layout == req->view_info.info_layout &&
            key->layout_xform == req->view_info.layout_xform &&
            key->dtype_matches_info == (req->view_info.dtype_matches_info ? 1u : 0u) &&
            key->fp32_boundary_quant == (req->view_info.fp32_boundary_quant ? 1u : 0u) &&
            key->needs_quant == (req->view_info.needs_quant ? 1u : 0u) &&
            key->packed4 == (req->view_info.packed4 ? 1u : 0u) &&
            key->is_contiguous == (req->view_info.is_contiguous ? 1u : 0u) &&
            key->phys_addr_valid == (req->view_info.phys_addr_valid ? 1u : 0u) &&
            key->has_bo == (req->view_info.has_bo ? 1u : 0u) &&
            key->elem_count == req->view_info.elem_count &&
            key->elem_bytes == req->view_info.elem_bytes &&
            key->model_byte_size == req->view_info.model_byte_size &&
            key->bo_offset == req->view_info.bo_offset &&
            key->phys_addr == req->view_info.phys_addr &&
            key->view_span_bytes == req->view_info.view_span_bytes &&
            key->required_align_bytes == req->required_align_bytes &&
            key->has_view_info == (req->has_view_info ? 1u : 0u) &&
            key->require_ext_phys == (req->require_ext_phys ? 1u : 0u) &&
            key->allow_padded_canonicalize ==
                (req->allow_padded_canonicalize ? 1u : 0u));
}

static void runner_cache_view_key_build(
    const litenpu_tensor_view_t *view,
    runner_cache_view_key_t     *out)
{
    uint32_t i;

    litenpu_drv_memzero(out, sizeof(*out));
    if (view == NULL) {
        return;
    }
    out->data       = view->data;
    out->bo         = view->bo;
    out->phys_addr  = view->phys_addr;
    out->bo_offset  = view->bo_offset;
    out->scale      = view->scale;
    out->zero_point = view->zero_point;
    out->dtype      = view->dtype;
    out->layout     = view->layout;
    out->ndim       = view->ndim;
    for (i = 0u; i < (uint32_t)LITENPU_TENSOR_MAX_DIMS; ++i) {
        out->shape[i]        = view->shape[i];
        out->byte_strides[i] = view->byte_strides[i];
    }
}

static void runner_cache_req_key_build(
    const litenpu_liveness_view_req_t *req,
    runner_cache_req_key_t            *out)
{
    litenpu_drv_memzero(out, sizeof(*out));
    if (req == NULL) {
        return;
    }
    out->view_dtype        = req->view_info.view_dtype;
    out->info_dtype        = req->view_info.info_dtype;
    out->view_layout       = req->view_info.view_layout;
    out->info_layout       = req->view_info.info_layout;
    out->layout_xform      = req->view_info.layout_xform;
    out->dtype_matches_info = req->view_info.dtype_matches_info ? 1u : 0u;
    out->fp32_boundary_quant = req->view_info.fp32_boundary_quant ? 1u : 0u;
    out->needs_quant       = req->view_info.needs_quant ? 1u : 0u;
    out->packed4           = req->view_info.packed4 ? 1u : 0u;
    out->is_contiguous     = req->view_info.is_contiguous ? 1u : 0u;
    out->phys_addr_valid   = req->view_info.phys_addr_valid ? 1u : 0u;
    out->has_bo            = req->view_info.has_bo ? 1u : 0u;
    out->elem_count        = req->view_info.elem_count;
    out->elem_bytes        = req->view_info.elem_bytes;
    out->model_byte_size   = req->view_info.model_byte_size;
    out->bo_offset         = req->view_info.bo_offset;
    out->phys_addr         = req->view_info.phys_addr;
    out->view_span_bytes   = req->view_info.view_span_bytes;
    out->required_align_bytes = req->required_align_bytes;
    out->has_view_info     = req->has_view_info ? 1u : 0u;
    out->require_ext_phys  = req->require_ext_phys ? 1u : 0u;
    out->allow_padded_canonicalize = req->allow_padded_canonicalize ? 1u : 0u;
}

static bool runner_cache_info_eq(
    const litenpu_io_info_t *a,
    const litenpu_io_info_t *b)
{
    uint32_t i;

    if (a == NULL || b == NULL) {
        return false;
    }
    if (a->direction != b->direction || a->dtype != b->dtype ||
        a->zp != b->zp || a->ndim != b->ndim ||
        a->arena_offset != b->arena_offset ||
        a->byte_size != b->byte_size ||
        a->row_stride_bytes != b->row_stride_bytes ||
        a->scale != b->scale || a->layout != b->layout ||
        a->prepack_kind != b->prepack_kind ||
        a->prepack_pad_value != b->prepack_pad_value) {
        return false;
    }
    for (i = 0u; i < 4u; ++i) {
        if (a->shape[i] != b->shape[i]) {
            return false;
        }
    }
    for (i = 0u; i < 25u; ++i) {
        if (a->name[i] != b->name[i]) {
            return false;
        }
    }
    return true;
}

static void runner_cache_model_key_build(
    const litenpu_rt_model_t    *model,
    runner_cache_model_key_t    *out)
{
    const lp_loaded_package_t *loaded;
    const litenpu_v6_constants_header_t *cmeta;

    litenpu_drv_memzero(out, sizeof(*out));
    if (model == NULL) {
        return;
    }
    loaded = litenpu_rt_model_get_loaded(model);
    cmeta  = litenpu_rt_model_get_constants_meta(model);
    if (loaded == NULL || cmeta == NULL) {
        return;
    }
    out->model             = model;
    out->pkg               = loaded->pkg;
    out->pkg_bytes         = loaded->pkg_bytes;
    out->templates_raw     = loaded->templates_raw;
    out->templates_bytes   = loaded->templates_bytes;
    out->relocs_raw        = loaded->relocs_raw;
    out->reloc_count       = loaded->reloc_count;
    out->steps_raw         = loaded->steps_raw;
    out->step_count        = loaded->step_count;
    out->access_raw        = loaded->access_raw;
    out->access_count      = loaded->access_count;
    out->tensors_raw       = loaded->tensors_raw;
    out->tensor_count      = loaded->tensor_count;
    out->buffers_raw       = loaded->buffers_raw;
    out->buffer_count      = loaded->buffer_count;
    out->stage_raw         = loaded->stage_raw;
    out->stage_count       = loaded->stage_count;
    out->constants_raw     = loaded->constants_raw;
    out->constants_bytes   = loaded->constants_bytes;
    out->io_records_size   = cmeta->io_records_size;
    out->io_records_offset = cmeta->io_records_offset;
}

runner_io_cache_t *runner_cache_ptr(const litenpu_runner_t *runner)
{
    const litenpu_rt_workspace_t *ws;
    litenpu_runner_scratch_layout_t layout;
    uint8_t *scratch;
    size_t   scratch_bytes;

    if (runner == NULL || runner->rt_model == NULL || runner->ws == NULL) {
        return NULL;
    }
    if (runner->cache_fast != NULL) {
        return (runner_io_cache_t *)runner->cache_fast;
    }
    ws = runner->ws;
    if (!litenpu_rt_workspace_get_scratch_view(ws, &scratch, &scratch_bytes)) {
        return NULL;
    }
    /*
     * Runner scratch stores only mutable per-runner metadata/cache and
     * multi-slot async state; relocated templates live in descriptor buffers
     * (model-shared or runner-owned) and are no longer staged at scratch[0].
     * The single layout helper owns alignment/bounds for every region.
     */
    if (litenpu_runner_scratch_layout_calc(
            scratch, scratch_bytes, runner->num_inputs,
            runner->num_outputs,
            litenpu_rt_model_slot_count(runner->rt_model), 0u,
            &layout) != LITENPU_OK) {
        return NULL;
    }
    return (runner_io_cache_t *)(void *)(scratch + layout.cache_off);
}

void runner_cache_init(litenpu_runner_t *runner)
{
    runner_io_cache_t *c = runner_cache_ptr(runner);

    if (c == NULL) {
        return;
    }
    litenpu_drv_memzero(c, sizeof(*c));
    c->magic   = (uint32_t)LITENPU_RUNNER_CACHE_MAGIC;
    c->version = (uint32_t)LITENPU_RUNNER_CACHE_VERSION;
    runner_cache_model_key_build(runner->rt_model, &c->model_key);
    c->model_key_valid = 1u;
    runner->cache_fast = (void *)c;
}

static bool runner_bo_is_synthetic(const litenpu_bo_t *bo)
{
    return (bo != NULL &&
            (bo->reserved == (uint8_t)LITENPU_RUNNER_BO_TAG_SLICE ||
             bo->reserved == (uint8_t)LITENPU_RUNNER_BO_TAG_DIRECT_IN ||
             bo->reserved == (uint8_t)LITENPU_RUNNER_BO_TAG_DIRECT_OUT));
}

runner_io_cache_t *runner_cache_prepare(const litenpu_runner_t *runner)
{
    runner_io_cache_t       *c = runner_cache_ptr(runner);
    runner_cache_model_key_t mk;

    if (c == NULL) {
        return NULL;
    }
    /* The runner cache is bound to one immutable runtime model for its
     * lifetime; pointer-identity plus magic/version are sufficient once
     * initialized (no per-call full key rebuild). */
    if (c->magic == (uint32_t)LITENPU_RUNNER_CACHE_MAGIC &&
        c->version == (uint32_t)LITENPU_RUNNER_CACHE_VERSION &&
        c->model_key_valid != 0u &&
        c->model_key.model == runner->rt_model) {
        return c;
    }
    runner_cache_model_key_build(runner->rt_model, &mk);
    litenpu_drv_memzero(c, sizeof(*c));
    c->magic   = (uint32_t)LITENPU_RUNNER_CACHE_MAGIC;
    c->version = (uint32_t)LITENPU_RUNNER_CACHE_VERSION;
    c->model_key = mk;
    c->model_key_valid = 1u;
    return c;
}

#define RUNNER_CACHE_SET(dst, val) \
    do { \
        if ((dst) != (val)) { \
            (dst) = (val); \
            changed = true; \
        } \
    } while (0)

bool runner_cache_ws_sync(
    const litenpu_runner_t      *runner,
    runner_io_cache_t           *c,
    const litenpu_rt_hot_view_t *view_hint)
{
    const litenpu_rt_model_t     *model;
    const litenpu_rt_workspace_t *ws;
    const litenpu_device_t       *dev;
    litenpu_rt_cache_ws_view_t    view;
    const litenpu_rt_model_t     *ws_model;
    uint32_t                      ws_slot_count;
    uint32_t                      ws_mutation_generation;
    bool                          ws_initialized;
    bool                          changed = false;
    bool                          stale   = false;
    bool                          usable;
    uint32_t                      bo_epoch = 0u;
    uint32_t                      num_cores = 0u;
    uint32_t                      i;

    if (runner == NULL || c == NULL || runner->rt_model == NULL ||
        runner->ws == NULL) {
        return false;
    }
    model = runner->rt_model;
    ws    = runner->ws;
    dev   = runner->dev;
    if (view_hint != NULL) {
        ws_model = view_hint->workspace_model;
        ws_slot_count = view_hint->workspace_slot_count;
        ws_initialized = (view_hint->workspace_initialized != 0u);
        ws_mutation_generation = view_hint->sync_mutation_generation;
    } else {
        litenpu_rt_cache_ws_view_get(model, ws, &view);
        ws_model = view.workspace_model;
        ws_slot_count = view.workspace_slot_count;
        ws_initialized = (view.workspace_initialized != 0u);
        ws_mutation_generation = view.sync_mutation_generation;
    }
    changed = (c->ws_key_valid == 0u);
    usable = (ws_model == model && ws_initialized &&
              ws_slot_count <= (uint32_t)LITENPU_RT_MAX_SLOTS &&
              ws_slot_count <= ((view_hint != NULL)
                  ? view_hint->model_slot_count : view.model_slot_count));
    if (dev != NULL) {
        num_cores = dev->num_cores;
        if (num_cores > (uint32_t)LITENPU_MAX_CORES) {
            usable = false;
            num_cores = (uint32_t)LITENPU_MAX_CORES;
        }
    } else {
        usable = false;
    }
    if (!usable) {
        runner_cache_invalidate_ws_dependent(c);
        c->ws_usable = 0u;
        return false;
    }
    bo_epoch = litenpu_dev_bo_epoch_load(dev);
    if (c->ws_key_valid != 0u && c->ws_usable != 0u &&
        c->ws_key.model == model && c->ws_key.ws == ws &&
        c->ws_key.dev == dev &&
        c->ws_key.slot_count == ws_slot_count &&
        c->ws_key.num_cores == num_cores &&
        c->ws_key.initialized == (uint8_t)(ws_initialized ? 1u : 0u) &&
        c->ws_key.ws_mutation_generation == ws_mutation_generation &&
        c->ws_key.dev_bo_epoch == bo_epoch) {
        return true;
    }

    RUNNER_CACHE_SET(c->ws_key.model, model);
    RUNNER_CACHE_SET(c->ws_key.ws, ws);
    RUNNER_CACHE_SET(c->ws_key.dev, dev);
    RUNNER_CACHE_SET(c->ws_key.slot_count, ws_slot_count);
    RUNNER_CACHE_SET(c->ws_key.num_cores, num_cores);
    RUNNER_CACHE_SET(c->ws_key.ws_mutation_generation,
                     ws_mutation_generation);
    RUNNER_CACHE_SET(c->ws_key.dev_bo_epoch, bo_epoch);
    RUNNER_CACHE_SET(c->ws_key.initialized, (uint8_t)(ws_initialized ? 1u : 0u));
    RUNNER_CACHE_SET(c->ws_key.reserved[0], 0u);
    RUNNER_CACHE_SET(c->ws_key.reserved[1], 0u);
    RUNNER_CACHE_SET(c->ws_key.reserved[2], 0u);

    for (i = 0u; i < (uint32_t)LITENPU_RT_MAX_SLOTS; ++i) {
        const litenpu_rt_slot_t *ms = NULL;
        const litenpu_rt_slot_t *wss = NULL;
        const litenpu_bo_t      *bo = NULL;
        uint8_t                  live = 0u;
        uint8_t                  owner = 0u;
        uint8_t                  ms_space = 0u;
        uint8_t                  onchip = 0u;
        uint64_t                 dev_addr = 0ULL;
        uint64_t                 size_bytes = 0ULL;
        uint32_t                 gen = 0u;
        uint8_t                  space_id = 0u;

        if (i < ws_slot_count) {
            ms = litenpu_rt_model_get_slot(model, i);
            if (ms == NULL) {
                stale = true;
            } else {
                owner    = ms->owner_class;
                ms_space = ms->space_id;
                onchip   = ms->layout_onchip;
                if (litenpu_rt_owner_is_model_owned(ms->owner_class)) {
                    bo = ms->bo;
                    live = (bo == NULL || bo->in_use != 0u) ? 1u : 0u;
                } else {
                    wss = litenpu_rt_workspace_get_slot(ws, i);
                    if (wss == NULL) {
                        stale = true;
                    } else {
                        bo = wss->bo;
                        if (bo == NULL) {
                            live = 1u;
                        } else {
                            live = (bo->in_use != 0u &&
                                    wss->bo_generation != 0u &&
                                    bo->generation == wss->bo_generation &&
                                    bo->space_id == wss->space_id) ? 1u : 0u;
                            if (live == 0u) {
                                stale = true;
                            }
                        }
                    }
                }
            }
            if (bo != NULL) {
                dev_addr   = bo->dev_addr;
                size_bytes = bo->size_bytes;
                gen        = bo->generation;
                space_id   = bo->space_id;
            }
        }
        RUNNER_CACHE_SET(c->ws_key.slot_bo[i], bo);
        RUNNER_CACHE_SET(c->ws_key.slot_dev_addr[i], dev_addr);
        RUNNER_CACHE_SET(c->ws_key.slot_size_bytes[i], size_bytes);
        RUNNER_CACHE_SET(c->ws_key.slot_generation[i], gen);
        RUNNER_CACHE_SET(c->ws_key.slot_space_id[i], space_id);
        RUNNER_CACHE_SET(c->ws_key.slot_live[i], live);
        RUNNER_CACHE_SET(c->ws_key.slot_ms_owner[i], owner);
        RUNNER_CACHE_SET(c->ws_key.slot_ms_space[i], ms_space);
        RUNNER_CACHE_SET(c->ws_key.slot_ms_onchip[i], onchip);
    }

    {
        const litenpu_bo_t *ebo =
            litenpu_rt_workspace_get_onchip_extra_bo(ws);
        uint32_t            extra_gen =
            litenpu_rt_workspace_get_onchip_extra_generation(ws);
        uint8_t             elive = 1u;
        uint64_t            edev = 0ULL;
        uint64_t            esize = 0ULL;
        uint32_t            egen = 0u;
        uint8_t             espace = 0u;

        if (ebo != NULL) {
            elive = (ebo->in_use != 0u &&
                     extra_gen != 0u &&
                     ebo->generation == extra_gen &&
                     ebo->space_id == (uint8_t)LP_HWD_SPACE_ONCHIP) ? 1u : 0u;
            edev   = ebo->dev_addr;
            esize  = ebo->size_bytes;
            egen   = ebo->generation;
            espace = ebo->space_id;
            if (elive == 0u) {
                stale = true;
            }
        }
        RUNNER_CACHE_SET(c->ws_key.extra_bo, ebo);
        RUNNER_CACHE_SET(c->ws_key.extra_dev_addr, edev);
        RUNNER_CACHE_SET(c->ws_key.extra_size_bytes, esize);
        RUNNER_CACHE_SET(c->ws_key.extra_generation, egen);
        RUNNER_CACHE_SET(c->ws_key.extra_space_id, espace);
        RUNNER_CACHE_SET(c->ws_key.extra_live, elive);
        RUNNER_CACHE_SET(c->ws_key.extra_reserved[0], 0u);
        RUNNER_CACHE_SET(c->ws_key.extra_reserved[1], 0u);
    }

    for (i = 0u; i < (uint32_t)LITENPU_MAX_CORES; ++i) {
        uint64_t raddr = 0ULL;
        uint64_t rbytes = 0ULL;
        if (dev != NULL && i < dev->num_cores) {
            raddr  = dev->cores[i].ring_dev_addr;
            rbytes = dev->cores[i].ring_alloc_bytes;
        }
        RUNNER_CACHE_SET(c->ws_key.ring_dev_addr[i], raddr);
        RUNNER_CACHE_SET(c->ws_key.ring_alloc_bytes[i], rbytes);
    }
    /* The key already holds the pre-scan epoch snapshot; a bump during this scan
     * leaves it stale and forces the next caller to rebuild. */
    LITENPU_TEST_BO_EPOCH_SNAPSHOT_HOOK(dev, 3u);

    if (changed) {
        runner_cache_invalidate_ws_dependent(c);
        c->ws_key_valid = 1u;
    }
    c->ws_usable = (usable && !stale) ? 1u : 0u;
    return (c->ws_usable != 0u);
}

#undef RUNNER_CACHE_SET

static int runner_liveness_plan_cached(
    const litenpu_runner_t    *runner,
    uint8_t                    is_output,
    uint32_t                   io_idx,
    litenpu_liveness_result_t *out)
{
    runner_io_cache_t *c = NULL;
    uint32_t           i;
    uint32_t           use = 0u;
    bool               have_free = false;
    int                rc;

    if (runner == NULL || runner->rt_model == NULL || out == NULL) {
        if (out != NULL) {
            litenpu_drv_memzero(out, sizeof(*out));
        }
        return LITENPU_ERR_NULL_PTR;
    }
    c = runner_cache_prepare(runner);
    if (c != NULL) {
        for (i = 0u; i < (uint32_t)LITENPU_RUNNER_PLAN_CACHE_SLOTS; ++i) {
            const runner_cache_plan_entry_t *e = &c->plan_cache[i];
            if (e->valid != 0u && e->is_output == is_output &&
                e->io_idx == io_idx) {
                *out = e->plan;
                return e->rc;
            }
        }
    }
    rc = litenpu_liveness_eval_model_io_plan_role(
        runner->rt_model,
        (is_output != 0u) ? LITENPU_LIVENESS_ROLE_OUTPUT
                          : LITENPU_LIVENESS_ROLE_INPUT,
        io_idx, out);
    if (c != NULL) {
        for (i = 0u; i < (uint32_t)LITENPU_RUNNER_PLAN_CACHE_SLOTS; ++i) {
            if (c->plan_cache[i].valid == 0u) {
                use = i;
                have_free = true;
                break;
            }
        }
        if (!have_free) {
            use = c->plan_rr &
                  ((uint32_t)LITENPU_RUNNER_PLAN_CACHE_SLOTS - 1u);
            c->plan_rr = (use + 1u) &
                         ((uint32_t)LITENPU_RUNNER_PLAN_CACHE_SLOTS - 1u);
        }
        {
            runner_cache_plan_entry_t *e = &c->plan_cache[use];
            e->valid     = 1u;
            e->is_output = is_output;
            e->io_idx    = io_idx;
            e->rc        = rc;
            e->plan      = *out;
        }
    }
    return rc;
}

static bool runner_cache_live_key_matches(
    const runner_cache_live_entry_t     *e,
    uint8_t                              is_output,
    uint32_t                             io_idx,
    const litenpu_tensor_view_t         *view,
    const litenpu_io_info_t             *info,
    const litenpu_liveness_view_req_t   *req)
{
    if (e->valid == 0u || e->key.is_output != is_output ||
        e->key.io_idx != io_idx) {
        return false;
    }
    if (e->key.info_ptr != info &&
        !runner_cache_info_eq(&e->key.info, info)) {
        return false;
    }
    if (e->key.view.bo != view->bo || e->key.view.data != view->data ||
        e->key.bo.bo != view->bo) {
        return false;
    }
    if (!runner_cache_view_matches(view, &e->key.view)) {
        return false;
    }
    if (!runner_cache_req_matches(req, &e->key.req)) {
        return false;
    }
    return runner_cache_bo_key_matches(&e->key.bo, view->bo);
}

static void runner_cache_live_store(
    runner_io_cache_t                 *c,
    uint8_t                            is_output,
    uint32_t                           io_idx,
    const litenpu_tensor_view_t       *view,
    const litenpu_io_info_t           *info,
    const litenpu_liveness_view_req_t *req,
    bool                               ok,
    const litenpu_liveness_result_t   *lv)
{
    uint32_t i;
    uint32_t use = 0u;
    bool     have_free = false;
    runner_cache_live_entry_t *e;

    if (c == NULL) {
        return;
    }
    for (i = 0u; i < (uint32_t)LITENPU_RUNNER_LIVE_CACHE_SLOTS; ++i) {
        if (c->live_cache[i].valid == 0u) {
            use = i;
            have_free = true;
            break;
        }
    }
    if (!have_free) {
        use = c->live_rr & ((uint32_t)LITENPU_RUNNER_LIVE_CACHE_SLOTS - 1u);
        c->live_rr = (use + 1u) &
                     ((uint32_t)LITENPU_RUNNER_LIVE_CACHE_SLOTS - 1u);
    }
    e = &c->live_cache[use];
    litenpu_drv_memzero(e, sizeof(*e));
    e->valid          = 1u;
    e->ok             = ok ? 1u : 0u;
    e->key.is_output  = is_output;
    e->key.io_idx     = io_idx;
    e->key.info       = *info;
    e->key.info_ptr   = info;
    runner_cache_view_key_build(view, &e->key.view);
    runner_cache_req_key_build(req, &e->key.req);
    runner_cache_bo_key_build(view->bo, &e->key.bo);
    e->lv = *lv;
}

bool litenpu_runner_liveness_cached(
    const litenpu_runner_t            *runner,
    uint8_t                            is_output,
    uint32_t                           io_idx,
    const litenpu_tensor_view_t       *view,
    const litenpu_io_info_t           *info,
    const litenpu_liveness_view_req_t *req,
    litenpu_liveness_result_t         *lv_out)
{
    litenpu_liveness_result_t local;
    litenpu_liveness_result_t plan;
    runner_io_cache_t        *c = NULL;
    uint32_t                  i;
    bool                      ok;
    int                       rc;

    if (lv_out == NULL) {
        lv_out = &local;
    }
    litenpu_drv_memzero(lv_out, sizeof(*lv_out));
    if (runner == NULL || runner->rt_model == NULL || view == NULL ||
        info == NULL || req == NULL) {
        return false;
    }
    c = runner_cache_prepare(runner);
    if (c != NULL) {
        for (i = 0u; i < (uint32_t)LITENPU_RUNNER_LIVE_CACHE_SLOTS; ++i) {
            const runner_cache_live_entry_t *e = &c->live_cache[i];
            if (runner_cache_live_key_matches(e, is_output, io_idx,
                                              view, info, req)) {
                *lv_out = e->lv;
                return (e->ok != 0u);
            }
        }
    }
    rc = runner_liveness_plan_cached(runner, is_output, io_idx, &plan);
    if (rc != LITENPU_OK) {
        *lv_out = plan;
        return false;
    }
    litenpu_liveness_apply_view_req(&plan, req, lv_out);
    ok = (lv_out->eligible != false);
    if (c != NULL) {
        runner_cache_live_store(c, is_output, io_idx, view, info, req,
                                ok, lv_out);
    }
    return ok;
}

static bool runner_cache_direct_key_matches(
    const runner_cache_direct_entry_t *e,
    uint8_t                            is_output,
    uint8_t                            native_prepack,
    uint32_t                           io_idx,
    const litenpu_io_info_t           *info,
    const litenpu_bo_t                *bo,
    const void                        *desc_data)
{
    if (e->valid == 0u || e->key.is_output != is_output ||
        e->key.native_prepack != native_prepack ||
        e->key.io_idx != io_idx || e->key.desc_data != desc_data) {
        return false;
    }
    if (e->key.bo.bo != bo) {
        return false;
    }
    if (e->key.info_ptr != info &&
        !runner_cache_info_eq(&e->key.info, info)) {
        return false;
    }
    return runner_cache_bo_key_matches(&e->key.bo, bo);
}

static void runner_cache_direct_store(
    runner_io_cache_t                 *c,
    uint8_t                            is_output,
    uint8_t                            native_prepack,
    uint32_t                           io_idx,
    const litenpu_io_info_t           *info,
    const litenpu_bo_t                *bo,
    const void                        *desc_data,
    bool                               eligible)
{
    uint32_t i;
    uint32_t use = 0u;
    bool     have_free = false;
    runner_cache_direct_entry_t *e;

    if (c == NULL) {
        return;
    }
    for (i = 0u; i < (uint32_t)LITENPU_RUNNER_DIRECT_CACHE_SLOTS; ++i) {
        if (c->direct_cache[i].valid == 0u) {
            use = i;
            have_free = true;
            break;
        }
    }
    if (!have_free) {
        use = c->direct_rr &
              ((uint32_t)LITENPU_RUNNER_DIRECT_CACHE_SLOTS - 1u);
        c->direct_rr = (use + 1u) &
                       ((uint32_t)LITENPU_RUNNER_DIRECT_CACHE_SLOTS - 1u);
    }
    e = &c->direct_cache[use];
    litenpu_drv_memzero(e, sizeof(*e));
    e->valid           = 1u;
    e->eligible        = eligible ? 1u : 0u;
    e->key.is_output   = is_output;
    e->key.native_prepack = native_prepack;
    e->key.io_idx      = io_idx;
    e->key.desc_data   = desc_data;
    e->key.info_ptr    = info;
    e->key.info        = *info;
    runner_cache_bo_key_build(bo, &e->key.bo);
}

static bool runner_cache_override_lookup(
    const runner_io_cache_t            *c,
    const litenpu_runner_in_t          *in,
    uint32_t                            in_flags,
    const litenpu_runner_out_t         *out,
    bool                               *direct_in_out,
    bool                               *direct_out_out)
{
    if (c == NULL || c->override_cache.valid == 0u || in == NULL ||
        out == NULL) {
        return false;
    }
    if (c->override_cache.input_desc != (const void *)in->data ||
        c->override_cache.output_desc != (const void *)out->data ||
        c->override_cache.input_flags != in_flags) {
        return false;
    }
    if (!runner_cache_bo_key_matches(&c->override_cache.input_bo,
                                     in->bo_opt)) {
        return false;
    }
    if (!runner_cache_bo_key_matches(&c->override_cache.output_bo,
                                     out->bo_opt)) {
        return false;
    }
    if (direct_in_out != NULL) {
        *direct_in_out = (c->override_cache.direct_in != 0u);
    }
    if (direct_out_out != NULL) {
        *direct_out_out = (c->override_cache.direct_out != 0u);
    }
    return true;
}

static void runner_cache_override_store(
    runner_io_cache_t          *c,
    const litenpu_runner_in_t  *in,
    uint32_t                    in_flags,
    const litenpu_runner_out_t *out,
    bool                        direct_in,
    bool                        direct_out)
{
    if (c == NULL || in == NULL || out == NULL) {
        return;
    }
    litenpu_drv_memzero(&c->override_cache, sizeof(c->override_cache));
    c->override_cache.valid       = 1u;
    c->override_cache.direct_in   = direct_in ? 1u : 0u;
    c->override_cache.direct_out  = direct_out ? 1u : 0u;
    c->override_cache.input_flags = in_flags;
    c->override_cache.input_desc  = (const void *)in->data;
    c->override_cache.output_desc = (const void *)out->data;
    runner_cache_bo_key_build(in->bo_opt, &c->override_cache.input_bo);
    runner_cache_bo_key_build(out->bo_opt, &c->override_cache.output_bo);
}

/*
 * Imported caller output BOs may not have a backend DMA slab mapping until a
 * sync operation primes them (mock/shared external registration); prime the
 * exact output range TO_DEV before hardware writes directly into the BO. This
 * is a sync (not a runner staging copy) and leaves caller guard bytes untouched.
 */
int runner_prime_direct_output_bo(
    litenpu_runner_t *runner,
    litenpu_bo_t     *bo,
    uint32_t          bytes)
{
    const litenpu_bo_t *root;
    litenpu_mem_kind_t bo_kind;

    if (runner == NULL || runner->dev == NULL || bo == NULL || bytes == 0u) {
        return LITENPU_OK;
    }
    bo_kind = litenpu_bo_memory_kind(bo);
    if (!runner_mem_kind_needs_host_sync(bo_kind)) {
        return LITENPU_OK;
    }
    /*
     * Only legacy `litenpu_bo_import_external()` BOs (`mem_ext_owned == 0`)
     * need TO_DEV priming to lazily register their slab on mock/shared backends.
     * `IMPORTED_USERPTR` and `IMPORTED_DMABUF` (`mem_ext_owned == 1`) already
     * own backend handles at import time and receive their normal FROM_DEV
     * cache sync on completion (unless coherent_io).
     */
    root = litenpu_bo_root_const(bo);
    if (root == NULL || root->is_imported == 0u || root->mem_ext_owned != 0u) {
        return LITENPU_OK;
    }
    return litenpu_bo_sync_range(runner->dev, bo, 0ULL, (uint64_t)bytes,
                                 (uint32_t)LITENPU_SYNC_TO_DEV);
}

/*
 * Unified coherent direct-input sync decision shared by sync/async-single/
 * async-multi/batch paths: a coherent shared direct input BO is already
 * device-visible (non-device-local coherent IO), so its external TO_DEV
 * boundary sync is redundant. Non-coherent and device-local direct inputs
 * still sync the validated effective storage byte span.
 */
bool runner_direct_input_coherent_skip(
    const litenpu_runner_t *runner,
    bool                    coherent_io)
{
    return (runner != NULL && coherent_io &&
            runner->caps.mem_is_device_local == 0u);
}

int runner_sync_direct_input(
    litenpu_runner_t                  *r,
    const litenpu_rt_slot_overrides_t *overrides,
    const litenpu_runner_in_t         *ins,
    uint32_t                           num_in,
    bool                               coherent_io)
{
    litenpu_bo_t *bo;
    uint64_t      sync_len;

    if (runner_direct_input_coherent_skip(r, coherent_io)) {
        return LITENPU_OK;
    }
    if (r == NULL || r->rt_model == NULL || r->ws == NULL) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (ins != NULL && overrides != NULL && num_in == 1u &&
        overrides->slot_bos[LITENPU_RUNNER_SLOT_INPUT] != NULL &&
        r->inputs != NULL && r->plan_info.pure_hw_single_seg &&
        r->plan_info.cpu_fallback_layers == 0u) {
        litenpu_mem_kind_t bo_kind;

        sync_len = (uint64_t)ins[0].byte_size;
        if (sync_len == 0ULL) {
            sync_len = (uint64_t)r->inputs[0].byte_size;
        }
        bo = overrides->slot_bos[LITENPU_RUNNER_SLOT_INPUT];
        bo_kind = litenpu_bo_memory_kind(bo);
        if (bo->in_use == 0u ||
            bo_kind == LITENPU_MEM_KIND_ONCHIP ||
            bo_kind == LITENPU_MEM_KIND_MODEL_OWNED) {
            return LITENPU_ERR_INVALID_ARG;
        }
        if (sync_len > bo->size_bytes) {
            return LITENPU_ERR_BOUNDS;
        }
        if (sync_len == 0ULL || !runner_mem_kind_needs_host_sync(bo_kind)) {
            return LITENPU_OK;
        }
        return litenpu_bo_sync_range(r->dev, bo, 0ULL, sync_len,
                                     (uint32_t)LITENPU_SYNC_TO_DEV);
    }
    return litenpu_exec_sync_workspace_ex(
        r->rt_model, r->ws, litenpu_rt_workspace_sync_state(r->ws),
        LITENPU_SYNC_TO_DEV, overrides);
}

bool runner_bo_aliases_slot_pool(
    const litenpu_runner_t *runner,
    const litenpu_bo_t     *bo)
{
    const litenpu_bo_t *root;
    uint64_t            a0;
    uint64_t            a1;
    uint32_t            i;

    if (runner == NULL || runner->rt_model == NULL || runner->ws == NULL ||
        bo == NULL) {
        return true;
    }
    root = litenpu_bo_root_const(bo);
    if (bo->dev_addr > (UINT64_MAX - bo->size_bytes)) {
        return true;
    }
    a0 = bo->dev_addr;
    a1 = a0 + bo->size_bytes;
    uint32_t slot_count = litenpu_rt_model_slot_count(runner->rt_model);
    for (i = 0u; i < slot_count; ++i) {
        litenpu_bo_t *slot_bo = litenpu_rt_slot_bo(runner->rt_model, runner->ws, i);
        uint64_t      b0;
        uint64_t      b1;
        if (slot_bo == NULL) {
            continue;
        }
        if (litenpu_bo_root_const(slot_bo) == root) {
            return true;
        }
        if (litenpu_bo_memory_kind(slot_bo) == LITENPU_MEM_KIND_ONCHIP) {
            continue;
        }
        if (slot_bo->dev_addr > (UINT64_MAX - slot_bo->size_bytes)) {
            return true;
        }
        b0 = slot_bo->dev_addr;
        b1 = b0 + slot_bo->size_bytes;
        if (a0 < b1 && b0 < a1) {
            return true;
        }
    }
    if (runner->dev != NULL) {
        uint32_t c;
        for (c = 0u; c < runner->dev->num_cores; ++c) {
            const litenpu_core_state_t *core = &runner->dev->cores[c];
            uint64_t                    b0;
            uint64_t                    b1;
            if (core->ring_alloc_bytes == 0ULL) {
                continue;
            }
            b0 = core->ring_dev_addr;
            if (b0 > (UINT64_MAX - core->ring_alloc_bytes)) {
                return true;
            }
            b1 = b0 + core->ring_alloc_bytes;
            if (a0 < b1 && b0 < a1) {
                return true;
            }
        }
    }
    return false;
}

static bool runner_direct_scan_access_list(
    const litenpu_rt_model_t *rt,
    uint32_t                  slot,
    uint32_t                  access_offset,
    uint32_t                  access_count,
    uint64_t                  a0,
    uint64_t                  a1,
    bool                      is_output,
    bool                     *seen_out)
{
    const lp_loaded_package_t *loaded;
    uint32_t                   i;

    if (access_count == 0u) {
        return true;
    }
    loaded = litenpu_rt_model_get_loaded(rt);
    if (loaded == NULL) {
        return false;
    }
    if (access_offset > loaded->access_count ||
        access_count > (loaded->access_count - access_offset)) {
        return false;
    }
    for (i = 0u; i < access_count; ++i) {
        lp_access_t access;
        uint64_t    start;
        uint64_t    end;
        int         rc;

        litenpu_drv_memzero(&access, sizeof(access));
        rc = lp_load_read_access(loaded, access_offset + i, &access);
        if (rc != LITENPU_OK || access.mode > (uint8_t)LP_ACCESS_RW) {
            return false;
        }
        if ((uint32_t)access.buffer_slot != slot) {
            continue;
        }
        if (!is_output &&
            (access.mode == (uint8_t)LP_ACCESS_WRITE ||
             access.mode == (uint8_t)LP_ACCESS_RW)) {
            return false;
        }
        start = (uint64_t)access.byte_offset;
        end = start + (uint64_t)access.byte_len;
        if (end < start || start < a0 || end > a1) {
            return false;
        }
        if (seen_out != NULL) {
            *seen_out = true;
        }
    }
    return true;
}

static bool runner_direct_slot_accesses_safe(
    const litenpu_rt_model_t *rt,
    const litenpu_io_info_t  *info,
    uint32_t                  span_bytes,
    uint32_t                  slot,
    bool                      is_output)
{
    uint64_t a0;
    uint64_t a1;
    bool                       seen = false;
    uint32_t                   i;
    const lp_loaded_package_t *loaded;

    if (rt == NULL || info == NULL) {
        return false;
    }
    loaded = litenpu_rt_model_get_loaded(rt);
    if (loaded == NULL) {
        return false;
    }
    a0 = (uint64_t)info->arena_offset;
    a1 = a0 + (uint64_t)span_bytes;
    if (a1 < a0) {
        return false;
    }
    for (i = 0u; i < loaded->step_count; ++i) {
        lp_step_t step;
        uint32_t  s;
        int       rc;

        litenpu_drv_memzero(&step, sizeof(step));
        rc = lp_load_read_step(loaded, i, &step);
        if (rc != LITENPU_OK) {
            return false;
        }
        if (!runner_direct_scan_access_list(rt, slot, step.access_offset,
                                            step.access_count, a0, a1,
                                            is_output, &seen)) {
            return false;
        }
        if (step.tile_loop.stage_count == 0u) {
            continue;
        }
        if (step.tile_loop.stage_offset > loaded->stage_count ||
            (uint32_t)step.tile_loop.stage_count >
                (loaded->stage_count - (uint32_t)step.tile_loop.stage_offset)) {
            return false;
        }
        for (s = 0u; s < (uint32_t)step.tile_loop.stage_count; ++s) {
            lp_tile_stage_t stage;
            litenpu_drv_memzero(&stage, sizeof(stage));
            rc = lp_load_read_stage(loaded,
                                    (uint32_t)step.tile_loop.stage_offset + s,
                                    &stage);
            if (rc != LITENPU_OK) {
                return false;
            }
            if (!runner_direct_scan_access_list(rt, slot, stage.access_offset,
                                                stage.access_count, a0, a1,
                                                is_output, &seen)) {
                return false;
            }
        }
    }
    return seen;
}

static bool runner_direct_io_eligible_uncached(
    litenpu_runner_t        *runner,
    bool                     is_output,
    bool                     native_prepack,
    uint32_t                 io_idx,
    const litenpu_io_info_t *info,
    litenpu_bo_t            *bo,
    const void              *desc_data,
    litenpu_liveness_result_t *lv_out)
{
    litenpu_liveness_view_req_t req;
    litenpu_liveness_result_t   lv;
    litenpu_liveness_result_t   plan;
    const litenpu_rt_slot_t    *ms;
    uint32_t                    expected_slot;
    uint32_t                    eff_bytes;
    uint32_t                    storage_b = 0u;
    bool                        is_state_inout;
    uint8_t                     expected_owner;
    int                         rc;

    if (lv_out != NULL) {
        litenpu_drv_memzero(lv_out, sizeof(*lv_out));
    }
    if (runner == NULL || runner->rt_model == NULL || runner->ws == NULL ||
        info == NULL || bo == NULL || info->byte_size == 0u) {
        return false;
    }
    is_state_inout = (info->direction == (uint8_t)LITENPU_IO_DIR_STATE_INOUT);
    if (native_prepack) {
        bool prepack_req = false;

        if (is_output || is_state_inout ||
            info->direction != (uint8_t)LITENPU_IO_DIR_INPUT ||
            info->prepack_kind == (uint8_t)LITENPU_IO_PREPACK_NONE ||
            ltr_prepack_meta_cached(info,
                                    runner_io_cache_in(runner, io_idx),
                                    &prepack_req, &storage_b,
                                    NULL, NULL) != 0 ||
            !prepack_req || storage_b == 0u) {
            return false;
        }
        eff_bytes = storage_b;
    } else {
        eff_bytes = info->byte_size;
    }
    expected_slot  = is_output ? (uint32_t)LITENPU_RUNNER_SLOT_OUTPUT
                               : (uint32_t)LITENPU_RUNNER_SLOT_INPUT;
    expected_owner = (uint8_t)(is_output ? LP_BUF_OWNER_OUTPUT
                                         : LP_BUF_OWNER_INPUT);
    if (expected_slot >= (uint32_t)LITENPU_RT_MAX_SLOTS) {
        return false;
    }
    if ((info->arena_offset & ((uint32_t)LITENPU_ALIGN_BYTES - 1u)) != 0u) {
        return false;
    }
    if (is_output) {
        if (info->direction != (uint8_t)LITENPU_IO_DIR_OUTPUT &&
            !is_state_inout) {
            return false;
        }
        if (desc_data != NULL && desc_data != (const void *)bo->host_ptr) {
            return false;
        }
    } else {
        if (info->direction != (uint8_t)LITENPU_IO_DIR_INPUT &&
            !is_state_inout) {
            return false;
        }
        if (is_state_inout && desc_data != NULL &&
            desc_data != (const void *)bo->host_ptr) {
            return false;
        }
    }
    if (bo->in_use == 0u || bo->dev_addr == LITENPU_DEV_ADDR_INVALID) {
        return false;
    }
    {
        litenpu_mem_kind_t bo_kind = litenpu_bo_memory_kind(bo);
        if (bo_kind == LITENPU_MEM_KIND_ONCHIP ||
            bo_kind == LITENPU_MEM_KIND_MODEL_OWNED) {
            return false;
        }
        if ((bo->dev_addr & ((uint64_t)LITENPU_ALIGN_BYTES - 1ULL)) != 0ULL ||
            bo->size_bytes < (uint64_t)eff_bytes ||
            bo->dev_addr < (uint64_t)info->arena_offset) {
            return false;
        }
        if (is_state_inout) {
            if (bo_kind != LITENPU_MEM_KIND_HOST_VISIBLE ||
                litenpu_bo_is_imported(bo) ||
                bo->host_ptr == NULL ||
                (uintptr_t)bo->host_ptr < (uintptr_t)info->arena_offset) {
                return false;
            }
            if (litenpu_runner_forces_cpu(runner) ||
                runner->plan_info.cpu_fallback_layers > 0u ||
                runner->plan_info.layout_layers > 0u ||
                !runner->plan_info.pure_hw_single_seg) {
                return false;
            }
            if (info->layout != (uint8_t)LITENPU_IO_LAYOUT_RAW ||
                info->prepack_kind != (uint8_t)LITENPU_IO_PREPACK_NONE ||
                (eff_bytes & ((uint32_t)LITENPU_ALIGN_BYTES - 1u)) != 0u ||
                (bo->sub_offset & ((uint64_t)LITENPU_ALIGN_BYTES - 1ULL)) != 0ULL) {
                return false;
            }
            if (runner->dev != NULL &&
                bo->owner_dev != NULL && bo->owner_dev != runner->dev) {
                return false;
            }
            if (bo->is_subview != 0u) {
                const litenpu_bo_t *parent = bo->parent;
                if (parent == NULL || parent->in_use == 0u ||
                    litenpu_bo_memory_kind(parent) != LITENPU_MEM_KIND_HOST_VISIBLE ||
                    litenpu_bo_is_imported(parent) ||
                    parent->host_ptr == NULL ||
                    (runner->dev != NULL && parent->owner_dev != NULL &&
                     parent->owner_dev != runner->dev) ||
                    bo->sub_offset > parent->size_bytes ||
                    bo->size_bytes > (parent->size_bytes - bo->sub_offset) ||
                    bo->dev_addr != (parent->dev_addr + bo->sub_offset)) {
                    return false;
                }
            }
        } else if (runner_mem_kind_is_device_resident(bo_kind)) {
            /*
             * D1.7 + D2B.5c (ADR-0016 §3 / ADR-0019): direct-IO fastpath for
             * `DEVICE_ONLY` (zero host staging, zero host sync) and shared-memory
             * `IMPORTED_DMABUF` (zero host staging, physical cache sync preserved
             * unless coherent_io).
             */
            if (bo_kind != LITENPU_MEM_KIND_DEVICE_ONLY &&
                bo_kind != LITENPU_MEM_KIND_IMPORTED_DMABUF) {
                return false;
            }
            if (litenpu_runner_forces_cpu(runner) ||
                runner->plan_info.cpu_fallback_layers > 0u ||
                runner->plan_info.layout_layers > 0u ||
                !runner->plan_info.pure_hw_single_seg) {
                return false;
            }
            if (native_prepack ||
                info->prepack_kind != (uint8_t)LITENPU_IO_PREPACK_NONE ||
                desc_data != NULL ||
                bo->host_ptr != NULL) {
                return false;
            }
            if (runner->dev == NULL ||
                (bo->owner_dev != NULL && bo->owner_dev != runner->dev)) {
                return false;
            }
            if ((bo->sub_offset & ((uint64_t)LITENPU_ALIGN_BYTES - 1ULL)) != 0ULL) {
                return false;
            }
            if (bo->is_subview != 0u) {
                const litenpu_bo_t *parent = bo->parent;
                if (parent == NULL || parent->in_use == 0u ||
                    litenpu_bo_memory_kind(parent) != bo_kind ||
                    parent->host_ptr != NULL ||
                    (parent->owner_dev != NULL && parent->owner_dev != runner->dev) ||
                    bo->sub_offset > parent->size_bytes ||
                    bo->size_bytes > (parent->size_bytes - bo->sub_offset) ||
                    bo->dev_addr != (parent->dev_addr + bo->sub_offset)) {
                    return false;
                }
            }
            if (bo_kind == LITENPU_MEM_KIND_DEVICE_ONLY) {
                litenpu_bo_alloc_caps_t bo_caps;
                litenpu_drv_memzero(&bo_caps, sizeof(bo_caps));
                if (litenpu_bo_alloc_caps(runner->dev, &bo_caps) != LITENPU_OK ||
                    (bo_caps.caps & (uint32_t)LITENPU_BO_CAP_DEVICE_ONLY_DIRECT_IO) == 0u) {
                    return false;
                }
            } else {
                const litenpu_backend_mem_ext_ops_t *ext =
                    litenpu_backend_mem_ext_lookup(runner->dev->ops);
                if (runner->caps.mem_is_device_local != 0u ||
                    ext == NULL || ext->mem_import_dmabuf == NULL) {
                    return false;
                }
            }
        } else {
            if (bo_kind == LITENPU_MEM_KIND_IMPORTED_USERPTR) {
                if (runner->caps.mem_is_device_local != 0u) {
                    return false;
                }
                if (is_output &&
                    (litenpu_bo_alloc_flags(bo) &
                     (uint32_t)LITENPU_BO_IMPORT_FLAG_WRITE) == 0u) {
                    return false;
                }
            }
            if (bo->host_ptr == NULL ||
                (uintptr_t)bo->host_ptr < (uintptr_t)info->arena_offset) {
                return false;
            }
        }
    }
    if (runner_bo_aliases_slot_pool(runner, bo)) {
        return false;
    }
    if (litenpu_bo_is_imported(bo) &&
        litenpu_bo_root_const(bo)->mem_ext_owned == 0u &&
        (eff_bytes < (uint32_t)LITENPU_ALIGN_BYTES ||
         (eff_bytes & ((uint32_t)LITENPU_ALIGN_BYTES - 1u)) != 0u)) {
        return false;
    }
    ms = litenpu_rt_model_get_slot(runner->rt_model, expected_slot);
    if (ms == NULL || ms->owner_class != expected_owner ||
        litenpu_rt_owner_is_model_owned(ms->owner_class) ||
        ms->space_id == (uint8_t)LITENPU_SPACE_ONCHIP ||
        ms->layout_onchip != 0u) {
        return false;
    }
    if (!runner_direct_slot_accesses_safe(runner->rt_model, info, eff_bytes,
                                          expected_slot, is_output)) {
        return false;
    }

    if (native_prepack) {
        uint32_t allowed = (uint32_t)LITENPU_LIVENESS_FLAG_PLAN_ELIGIBLE |
                           (uint32_t)LITENPU_LIVENESS_FLAG_INPUT_READ |
                           (uint32_t)LITENPU_LIVENESS_FLAG_HAS_READS |
                           (uint32_t)LITENPU_LIVENESS_FLAG_PADDED_ROW_LAYOUT |
                           (uint32_t)LITENPU_LIVENESS_FLAG_RUNTIME_CANONICALIZE |
                           (uint32_t)LITENPU_LIVENESS_FLAG_PREPACK_REQUIRED |
                           (uint32_t)LITENPU_LIVENESS_FLAG_ARENA_REUSE_DISJOINT;

        litenpu_drv_memzero(&lv, sizeof(lv));
        litenpu_drv_memzero(&plan, sizeof(plan));
        rc = runner_liveness_plan_cached(runner, 0u, io_idx, &plan);
        if (rc != LITENPU_OK) {
            return false;
        }
        if (!plan.plan_eligible || plan.alias_conflict_count != 0u ||
            plan.direction != (uint8_t)LITENPU_IO_DIR_INPUT ||
            (uint32_t)plan.buffer_slot != expected_slot ||
            plan.logical_offset != (uint64_t)info->arena_offset ||
            plan.logical_bytes != (uint64_t)info->byte_size ||
            (plan.reason_code != (int)LITENPU_LIVENESS_REASON_OK &&
             plan.reason_code != (int)LITENPU_LIVENESS_REASON_OK_PADDED_CANONICALIZED) ||
            (plan.flags & ~allowed) != 0u ||
            (plan.flags & (uint32_t)LITENPU_LIVENESS_FLAG_PREPACK_REQUIRED) == 0u ||
            (plan.flags & (uint32_t)LITENPU_LIVENESS_FLAG_INPUT_READ) == 0u) {
            return false;
        }
        lv = plan;
        lv.plan_eligible = true;
        lv.view_eligible = true;
        lv.eligible = true;
        lv.flags |= (uint32_t)LITENPU_LIVENESS_FLAG_PLAN_ELIGIBLE |
                    (uint32_t)LITENPU_LIVENESS_FLAG_VIEW_ELIGIBLE |
                    (uint32_t)LITENPU_LIVENESS_FLAG_ELIGIBLE;
        lv.reason_code = (int)LITENPU_LIVENESS_REASON_OK;
        lv.reason = litenpu_liveness_reason_str((int)LITENPU_LIVENESS_REASON_OK);
        if (lv_out != NULL) {
            *lv_out = lv;
        }
        return true;
    }

    litenpu_drv_memzero(&req, sizeof(req));
    req.has_view_info             = true;
    req.require_ext_phys          = true;
    req.allow_padded_canonicalize = false;
    req.required_align_bytes      = (uint32_t)LITENPU_ALIGN_BYTES;
    req.view_info.view_dtype      = info->dtype;
    req.view_info.info_dtype      = info->dtype;
    req.view_info.view_layout     = info->layout;
    req.view_info.info_layout     = info->layout;
    req.view_info.layout_xform    = 0u;
    req.view_info.dtype_matches_info = true;
    req.view_info.fp32_boundary_quant = false;
    req.view_info.needs_quant     = false;
    req.view_info.packed4         =
        (info->dtype == (uint8_t)LITENPU_DTYPE_INT4 ||
         info->dtype == (uint8_t)LITENPU_DTYPE_UINT4);
    req.view_info.is_contiguous   = true;
    req.view_info.phys_addr_valid = true;
    req.view_info.has_bo          = true;
    req.view_info.elem_count      = 0u;
    req.view_info.elem_bytes      = 1u;
    req.view_info.model_byte_size = info->byte_size;
    req.view_info.bo_offset       = 0ULL;
    req.view_info.phys_addr       = bo->dev_addr;
    req.view_info.view_span_bytes = (uint64_t)info->byte_size;

    litenpu_drv_memzero(&lv, sizeof(lv));
    litenpu_drv_memzero(&plan, sizeof(plan));
    rc = runner_liveness_plan_cached(runner,
                                     (uint8_t)(is_output ? 1u : 0u),
                                     io_idx, &plan);
    if (rc != LITENPU_OK) {
        return false;
    }
    litenpu_liveness_apply_view_req(&plan, &req, &lv);
    if (!lv.eligible || !lv.plan_eligible || !lv.view_eligible) {
        return false;
    }
    if (lv.reason_code != (int)LITENPU_LIVENESS_REASON_OK) {
        return false;
    }
    if ((lv.flags & ((uint32_t)LITENPU_LIVENESS_FLAG_RUNTIME_CANONICALIZE |
                     (uint32_t)LITENPU_LIVENESS_FLAG_PADDED_ROW_LAYOUT |
                     (uint32_t)LITENPU_LIVENESS_FLAG_PREPACK_REQUIRED |
                     (uint32_t)LITENPU_LIVENESS_FLAG_ALIAS_OVERLAP)) != 0u) {
        return false;
    }
    if (is_state_inout) {
        if ((lv.flags & (uint32_t)LITENPU_LIVENESS_FLAG_STATE_INOUT) == 0u ||
            lv.evaluated_role !=
                (uint8_t)(is_output ? LITENPU_LIVENESS_ROLE_OUTPUT
                                    : LITENPU_LIVENESS_ROLE_INPUT)) {
            return false;
        }
    } else if ((lv.flags & (uint32_t)LITENPU_LIVENESS_FLAG_STATE_INOUT) != 0u) {
        return false;
    }
    if ((uint32_t)lv.buffer_slot != expected_slot ||
        lv.logical_bytes != (uint64_t)info->byte_size ||
        lv.row_stride_bytes != lv.row_bytes ||
        lv.logical_offset != (uint64_t)info->arena_offset) {
        return false;
    }
    if (lv_out != NULL) {
        *lv_out = lv;
    }
    return true;
}

bool runner_direct_io_eligible(
    litenpu_runner_t        *runner,
    bool                     is_output,
    bool                     native_prepack,
    uint32_t                 io_idx,
    const litenpu_io_info_t *info,
    litenpu_bo_t            *bo,
    const void              *desc_data,
    litenpu_liveness_result_t *lv_out)
{
    runner_io_cache_t         *c = NULL;
    litenpu_liveness_result_t  lv;
    bool                       cache_usable = false;
    bool                       eligible;
    uint32_t                   i;
    uint8_t                    native_flag = native_prepack ? 1u : 0u;

    if (lv_out != NULL) {
        litenpu_drv_memzero(lv_out, sizeof(*lv_out));
    }
    if (runner == NULL || runner->rt_model == NULL || runner->ws == NULL ||
        info == NULL || bo == NULL || info->byte_size == 0u) {
        return false;
    }
    litenpu_drv_memzero(&lv, sizeof(lv));
    if (lv_out == NULL) {
        c = runner_cache_prepare(runner);
    }
    if (c != NULL) {
        cache_usable = runner_cache_ws_sync(runner, c, NULL);
        if (cache_usable) {
            for (i = 0u; i < (uint32_t)LITENPU_RUNNER_DIRECT_CACHE_SLOTS; ++i) {
                const runner_cache_direct_entry_t *e = &c->direct_cache[i];
                if (runner_cache_direct_key_matches(
                        e, (uint8_t)(is_output ? 1u : 0u), native_flag, io_idx,
                        info, bo, desc_data)) {
                    return (e->eligible != 0u);
                }
            }
        }
    }
    eligible = runner_direct_io_eligible_uncached(runner, is_output,
                                                  native_prepack, io_idx,
                                                  info, bo, desc_data, &lv);
    if (c != NULL && cache_usable) {
        runner_cache_direct_store(c, (uint8_t)(is_output ? 1u : 0u),
                                  native_flag, io_idx,
                                  info, bo, desc_data, eligible);
    }
    if (eligible && lv_out != NULL) {
        *lv_out = lv;
    }
    return eligible;
}

bool runner_bo_ranges_overlap(
    const litenpu_bo_t *a,
    uint64_t            a_bytes,
    const litenpu_bo_t *b,
    uint64_t            b_bytes)
{
    const litenpu_bo_t *root_a;
    const litenpu_bo_t *root_b;
    uint64_t            a0;
    uint64_t            a1;
    uint64_t            b0;
    uint64_t            b1;

    if (a == NULL || b == NULL || a_bytes == 0ULL || b_bytes == 0ULL) {
        return false;
    }
    root_a = litenpu_bo_root_const(a);
    root_b = litenpu_bo_root_const(b);
    if (root_a != NULL && root_a == root_b) {
        uint64_t sa0 = a->sub_offset;
        uint64_t sb0 = b->sub_offset;
        if (sa0 > (UINT64_MAX - a_bytes) || sb0 > (UINT64_MAX - b_bytes)) {
            return true;
        }
        if ((sa0 < (sb0 + b_bytes)) && (sb0 < (sa0 + a_bytes))) {
            return true;
        }
    }
    a0 = a->dev_addr;
    b0 = b->dev_addr;
    if (a0 > (UINT64_MAX - a_bytes) || b0 > (UINT64_MAX - b_bytes)) {
        return true;
    }
    a1 = a0 + a_bytes;
    b1 = b0 + b_bytes;
    if ((a0 < b1) && (b0 < a1)) {
        return true;
    }
    if (a->host_ptr != NULL && b->host_ptr != NULL) {
        uint64_t ha0 = (uint64_t)(uintptr_t)a->host_ptr;
        uint64_t hb0 = (uint64_t)(uintptr_t)b->host_ptr;
        if (ha0 > (UINT64_MAX - a_bytes) || hb0 > (UINT64_MAX - b_bytes)) {
            return true;
        }
        if ((ha0 < (hb0 + b_bytes)) && (hb0 < (ha0 + a_bytes))) {
            return true;
        }
    }
    return false;
}

void runner_plan_direct_overrides(
    litenpu_runner_t                         *runner,
    const litenpu_runner_in_t                *inputs,
    const litenpu_runner_prepack_binding_t   *prepack_bindings,
    uint32_t                                  num_inputs,
    const litenpu_runner_out_t               *outputs,
    uint32_t                                  num_outputs,
    bool                                      coherent_io,
    litenpu_rt_slot_overrides_t              *overrides,
    bool                                     *direct_in_out,
    bool                                     *direct_out_out,
    const litenpu_rt_hot_view_t            *view_hint)
{
    bool     direct_in  = false;
    bool     direct_out = false;
    uint32_t in_flags = 0u;
    bool     native_prepack = false;

    if (direct_in_out != NULL) {
        *direct_in_out = false;
    }
    if (direct_out_out != NULL) {
        *direct_out_out = false;
    }
    if (overrides == NULL) {
        return;
    }
    litenpu_rt_slot_overrides_init(overrides);
    if (runner == NULL || runner->rt_model == NULL || runner->ws == NULL) {
        return;
    }
    if (prepack_bindings != NULL && num_inputs == 1u) {
        in_flags = prepack_bindings[0].flags;
        native_prepack =
            ((in_flags & LITENPU_RUNNER_PREPACK_STORAGE) != 0u &&
             (in_flags & LITENPU_RUNNER_PREPACK_VIEW) == 0u);
    }
    {
        bool tagged_in =
            (runner->num_inputs == 1u && num_inputs == 1u && inputs != NULL &&
             inputs[0].bo_opt != NULL &&
             inputs[0].bo_opt->reserved == (uint8_t)LITENPU_RUNNER_BO_TAG_DIRECT_IN);
        bool tagged_out =
            (runner->num_outputs == 1u && num_outputs == 1u && outputs != NULL &&
             outputs[0].bo_opt != NULL &&
             outputs[0].bo_opt->reserved == (uint8_t)LITENPU_RUNNER_BO_TAG_DIRECT_OUT);
        if (tagged_in || tagged_out) {
            uint64_t in_overlap_bytes = (runner->inputs != NULL)
                ? (uint64_t)runner->inputs[0].byte_size : 0ULL;

            if (native_prepack && prepack_bindings != NULL &&
                (uint64_t)prepack_bindings[0].storage_bytes > in_overlap_bytes) {
                in_overlap_bytes = (uint64_t)prepack_bindings[0].storage_bytes;
            }
            if (tagged_in) {
                overrides->slot_bos[LITENPU_RUNNER_SLOT_INPUT] = inputs[0].bo_opt;
                overrides->slot_offsets[LITENPU_RUNNER_SLOT_INPUT] =
                    (uint64_t)runner->inputs[0].arena_offset;
                overrides->no_pin_mask |=
                    (1u << (uint32_t)LITENPU_RUNNER_SLOT_INPUT);
                direct_in = true;
            } else if (runner->num_inputs == 1u && num_inputs == 1u &&
                       inputs != NULL && runner->inputs != NULL &&
                       inputs[0].bo_opt != NULL) {
                if (runner_direct_io_eligible(runner, false, native_prepack, 0u,
                                              &runner->inputs[0],
                                              inputs[0].bo_opt,
                                              inputs[0].data, NULL)) {
                    overrides->slot_bos[LITENPU_RUNNER_SLOT_INPUT] =
                        inputs[0].bo_opt;
                    overrides->slot_offsets[LITENPU_RUNNER_SLOT_INPUT] =
                        (uint64_t)runner->inputs[0].arena_offset;
                    if (runner_bo_is_synthetic(inputs[0].bo_opt)) {
                        overrides->no_pin_mask |=
                            (1u << (uint32_t)LITENPU_RUNNER_SLOT_INPUT);
                    }
                    direct_in = true;
                }
            }
            if (tagged_out) {
                overrides->slot_bos[LITENPU_RUNNER_SLOT_OUTPUT] = outputs[0].bo_opt;
                overrides->slot_offsets[LITENPU_RUNNER_SLOT_OUTPUT] =
                    (uint64_t)runner->outputs[0].arena_offset;
                overrides->no_pin_mask |=
                    (1u << (uint32_t)LITENPU_RUNNER_SLOT_OUTPUT);
                direct_out = true;
            } else if (runner->num_outputs == 1u && num_outputs == 1u &&
                       outputs != NULL && runner->outputs != NULL &&
                       outputs[0].bo_opt != NULL) {
                if (runner_direct_io_eligible(runner, true, false, 0u,
                                              &runner->outputs[0],
                                              outputs[0].bo_opt,
                                              outputs[0].data, NULL)) {
                    overrides->slot_bos[LITENPU_RUNNER_SLOT_OUTPUT] =
                        outputs[0].bo_opt;
                    overrides->slot_offsets[LITENPU_RUNNER_SLOT_OUTPUT] =
                        (uint64_t)runner->outputs[0].arena_offset;
                    if (runner_bo_is_synthetic(outputs[0].bo_opt)) {
                        overrides->no_pin_mask |=
                            (1u << (uint32_t)LITENPU_RUNNER_SLOT_OUTPUT);
                    }
                    direct_out = true;
                }
            }
            if (direct_in && direct_out &&
                runner_bo_ranges_overlap(overrides->slot_bos[LITENPU_RUNNER_SLOT_INPUT],
                                         in_overlap_bytes,
                                         overrides->slot_bos[LITENPU_RUNNER_SLOT_OUTPUT],
                                         (uint64_t)runner->outputs[0].byte_size)) {
                overrides->slot_bos[LITENPU_RUNNER_SLOT_INPUT]  = NULL;
                overrides->slot_bos[LITENPU_RUNNER_SLOT_OUTPUT] = NULL;
                overrides->slot_offsets[LITENPU_RUNNER_SLOT_INPUT]  = 0ULL;
                overrides->slot_offsets[LITENPU_RUNNER_SLOT_OUTPUT] = 0ULL;
                overrides->no_pin_mask &= ~((1u << (uint32_t)LITENPU_RUNNER_SLOT_INPUT) |
                                            (1u << (uint32_t)LITENPU_RUNNER_SLOT_OUTPUT));
                direct_in  = false;
                direct_out = false;
            }
            if (direct_in &&
                litenpu_bo_is_device_only(
                    overrides->slot_bos[LITENPU_RUNNER_SLOT_INPUT])) {
                overrides->skip_sync_mask |=
                    (1u << (uint32_t)LITENPU_RUNNER_SLOT_INPUT);
            }
            if (direct_out &&
                ((coherent_io && runner->caps.mem_is_device_local == 0u) ||
                 litenpu_bo_is_device_only(
                     overrides->slot_bos[LITENPU_RUNNER_SLOT_OUTPUT]))) {
                overrides->skip_sync_mask |=
                    (1u << (uint32_t)LITENPU_RUNNER_SLOT_OUTPUT);
            }
            if (direct_in_out != NULL) {
                *direct_in_out = direct_in;
            }
            if (direct_out_out != NULL) {
                *direct_out_out = direct_out;
            }
            return;
        }
        runner_io_cache_t *c = NULL;
        bool               cache_usable = false;
        bool               can_cache =
            (runner->num_inputs == 1u && runner->num_outputs == 1u &&
             num_inputs == 1u && num_outputs == 1u &&
             inputs != NULL && outputs != NULL &&
             runner->inputs != NULL && runner->outputs != NULL);
        if (can_cache) {
            c = runner_cache_prepare(runner);
            if (c != NULL) {
                cache_usable = runner_cache_ws_sync(runner, c, view_hint);
                if (cache_usable &&
                    runner_cache_override_lookup(c, &inputs[0], in_flags,
                                                 &outputs[0],
                                                 &direct_in, &direct_out)) {
                    if (direct_in) {
                        overrides->slot_bos[LITENPU_RUNNER_SLOT_INPUT] =
                            inputs[0].bo_opt;
                        overrides->slot_offsets[LITENPU_RUNNER_SLOT_INPUT] =
                            (uint64_t)runner->inputs[0].arena_offset;
                    }
                    if (direct_out) {
                        overrides->slot_bos[LITENPU_RUNNER_SLOT_OUTPUT] =
                            outputs[0].bo_opt;
                        overrides->slot_offsets[LITENPU_RUNNER_SLOT_OUTPUT] =
                            (uint64_t)runner->outputs[0].arena_offset;
                    }
                    if (direct_in &&
                        litenpu_bo_is_device_only(
                            overrides->slot_bos[LITENPU_RUNNER_SLOT_INPUT])) {
                        overrides->skip_sync_mask |=
                            (1u << (uint32_t)LITENPU_RUNNER_SLOT_INPUT);
                    }
                    if (direct_out &&
                        ((coherent_io && runner->caps.mem_is_device_local == 0u) ||
                         litenpu_bo_is_device_only(
                             overrides->slot_bos[LITENPU_RUNNER_SLOT_OUTPUT]))) {
                        overrides->skip_sync_mask |=
                            (1u << (uint32_t)LITENPU_RUNNER_SLOT_OUTPUT);
                    }
                    if (direct_in_out != NULL) {
                        *direct_in_out = direct_in;
                    }
                    if (direct_out_out != NULL) {
                        *direct_out_out = direct_out;
                    }
                    return;
                }
            }
        }
        if (runner->num_inputs == 1u && num_inputs == 1u && inputs != NULL &&
            runner->inputs != NULL && inputs[0].bo_opt != NULL) {
            if (runner_direct_io_eligible(runner, false, native_prepack, 0u,
                                          &runner->inputs[0],
                                          inputs[0].bo_opt, inputs[0].data, NULL)) {
                overrides->slot_bos[LITENPU_RUNNER_SLOT_INPUT] = inputs[0].bo_opt;
                overrides->slot_offsets[LITENPU_RUNNER_SLOT_INPUT] =
                    (uint64_t)runner->inputs[0].arena_offset;
                direct_in = true;
            }
        }
        if (runner->num_outputs == 1u && num_outputs == 1u && outputs != NULL &&
            runner->outputs != NULL && outputs[0].bo_opt != NULL) {
            if (runner_direct_io_eligible(runner, true, false, 0u,
                                          &runner->outputs[0],
                                          outputs[0].bo_opt, outputs[0].data, NULL)) {
                overrides->slot_bos[LITENPU_RUNNER_SLOT_OUTPUT] = outputs[0].bo_opt;
                overrides->slot_offsets[LITENPU_RUNNER_SLOT_OUTPUT] =
                    (uint64_t)runner->outputs[0].arena_offset;
                direct_out = true;
            }
        }
        if (direct_in && direct_out &&
            runner_bo_ranges_overlap(overrides->slot_bos[LITENPU_RUNNER_SLOT_INPUT],
                                     ((native_prepack && prepack_bindings != NULL &&
                                       prepack_bindings[0].storage_bytes >
                                           runner->inputs[0].byte_size)
                                          ? (uint64_t)prepack_bindings[0].storage_bytes
                                          : (uint64_t)runner->inputs[0].byte_size),
                                     overrides->slot_bos[LITENPU_RUNNER_SLOT_OUTPUT],
                                     (uint64_t)runner->outputs[0].byte_size)) {
            overrides->slot_bos[LITENPU_RUNNER_SLOT_INPUT]  = NULL;
            overrides->slot_bos[LITENPU_RUNNER_SLOT_OUTPUT] = NULL;
            overrides->slot_offsets[LITENPU_RUNNER_SLOT_INPUT]  = 0ULL;
            overrides->slot_offsets[LITENPU_RUNNER_SLOT_OUTPUT] = 0ULL;
            direct_in  = false;
            direct_out = false;
        }
        if (direct_in &&
            litenpu_bo_is_device_only(
                overrides->slot_bos[LITENPU_RUNNER_SLOT_INPUT])) {
            overrides->skip_sync_mask |= (1u << (uint32_t)LITENPU_RUNNER_SLOT_INPUT);
        }
        if (direct_out &&
            ((coherent_io && runner->caps.mem_is_device_local == 0u) ||
             litenpu_bo_is_device_only(
                 overrides->slot_bos[LITENPU_RUNNER_SLOT_OUTPUT]))) {
            overrides->skip_sync_mask |= (1u << (uint32_t)LITENPU_RUNNER_SLOT_OUTPUT);
        }
        if (can_cache && cache_usable && c != NULL) {
            runner_cache_override_store(c, &inputs[0], in_flags, &outputs[0],
                                        direct_in, direct_out);
        }
    }
    if (direct_in_out != NULL) {
        *direct_in_out = direct_in;
    }
    if (direct_out_out != NULL) {
        *direct_out_out = direct_out;
    }
}

/* BO Pin Helpers ------------------------------------------------------------------------------- */

int runner_pin_inputs(
    litenpu_runner_t          *runner,
    const litenpu_runner_in_t *inputs,
    uint32_t                   count,
    uint32_t                  *done_out)
{
    uint32_t i;
    int      rc;

    if (done_out != NULL) {
        *done_out = 0u;
    }
    if (inputs == NULL) {
        return (count == 0u) ? LITENPU_OK : LITENPU_ERR_NULL_PTR;
    }
    for (i = 0u; i < count; ++i) {
        if (inputs[i].bo_opt != NULL &&
            !runner_bo_is_synthetic(inputs[i].bo_opt)) {
            rc = litenpu_bo_pin(runner->dev, inputs[i].bo_opt);
            if (rc != LITENPU_OK) {
                if (done_out != NULL) {
                    *done_out = i;
                }
                return rc;
            }
        }
        if (done_out != NULL) {
            *done_out = i + 1u;
        }
    }
    return LITENPU_OK;
}

void runner_unpin_inputs(
    litenpu_runner_t          *runner,
    const litenpu_runner_in_t *inputs,
    uint32_t                   count)
{
    uint32_t i;

    if (runner == NULL || runner->dev == NULL || inputs == NULL) {
        return;
    }
    for (i = 0u; i < count; ++i) {
        if (inputs[i].bo_opt != NULL &&
            !runner_bo_is_synthetic(inputs[i].bo_opt)) {
            (void)litenpu_bo_unpin(runner->dev, inputs[i].bo_opt);
        }
    }
}

int runner_pin_outputs(
    litenpu_runner_t           *runner,
    const litenpu_runner_out_t *outputs,
    uint32_t                    count,
    uint32_t                   *done_out)
{
    uint32_t i;
    int      rc;

    if (done_out != NULL) {
        *done_out = 0u;
    }
    if (outputs == NULL) {
        return (count == 0u) ? LITENPU_OK : LITENPU_ERR_NULL_PTR;
    }
    for (i = 0u; i < count; ++i) {
        if (outputs[i].bo_opt != NULL &&
            !runner_bo_is_synthetic(outputs[i].bo_opt)) {
            rc = litenpu_bo_pin(runner->dev, outputs[i].bo_opt);
            if (rc != LITENPU_OK) {
                if (done_out != NULL) {
                    *done_out = i;
                }
                return rc;
            }
        }
        if (done_out != NULL) {
            *done_out = i + 1u;
        }
    }
    return LITENPU_OK;
}

void runner_unpin_outputs(
    litenpu_runner_t           *runner,
    const litenpu_runner_out_t *outputs,
    uint32_t                    count)
{
    uint32_t i;

    if (runner == NULL || runner->dev == NULL || outputs == NULL) {
        return;
    }
    for (i = 0u; i < count; ++i) {
        if (outputs[i].bo_opt != NULL &&
            !runner_bo_is_synthetic(outputs[i].bo_opt)) {
            (void)litenpu_bo_unpin(runner->dev, outputs[i].bo_opt);
        }
    }
}

/* Workspace Input / Output Copy Helpers -------------------------------------------------------- */

int runner_copy_inputs_to_workspace(
    litenpu_runner_t                         *runner,
    const litenpu_runner_in_t                *inputs,
    const litenpu_runner_prepack_binding_t   *prepack_bindings,
    uint32_t                                  num_inputs,
    bool                                      sync_to_dev,
    bool                                      skip_direct_input,
    const litenpu_rt_slot_overrides_t        *overrides,
    bool                                     *input_pre_synced_out)
{
    uint8_t      *base = NULL;
    uint64_t      cap = 0ULL;
    litenpu_bo_t *slot_bo = NULL;
    litenpu_range_sync_plan_t sync_plan;
    bool          all_synced = (num_inputs > 0u);
    bool          ws_ok = false;
    uint32_t      i;
    int           rc;

    if (input_pre_synced_out != NULL) {
        *input_pre_synced_out = false;
    }
    if (num_inputs == 0u) {
        return LITENPU_OK;
    }
    if (skip_direct_input && num_inputs == 1u) {
        return LITENPU_OK;
    }
    rc = runner_ws_slot_view_ex(runner, LITENPU_RUNNER_SLOT_INPUT,
                                overrides, &base, &cap, &slot_bo);
    if (rc != LITENPU_OK) {
        return rc;
    }
    (void)slot_bo;
    ws_ok = litenpu_rt_workspace_sync_begin(runner->ws);
    if (!ws_ok) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if (sync_to_dev) {
        if (overrides != NULL) {
            litenpu_range_sync_plan_init_ex(&sync_plan, runner->dev,
                                            runner->rt_model, runner->ws,
                                            overrides,
                                            overrides->skip_sync_mask);
        } else {
            litenpu_range_sync_plan_init(&sync_plan, runner->dev,
                                         runner->rt_model, runner->ws);
        }
    }

    for (i = 0u; i < num_inputs; ++i) {
        const litenpu_io_info_t *info = &runner->inputs[i];
        uint32_t logical_b = info->byte_size;
        uint32_t storage_b = logical_b;
        uint32_t prepack_rows = 0u;
        uint32_t prepack_ch = 0u;
        uint32_t in_b = inputs[i].byte_size;
        bool     prepack = false;
        const uint8_t *src = NULL;
        uint64_t off;
        uint64_t written_bytes = 0ULL;
        uint8_t *dst;

        if (ltr_prepack_meta_cached(info, runner_io_cache_in(runner, i),
                                    &prepack, &storage_b,
                                    &prepack_rows, &prepack_ch) != 0) {
            return LITENPU_ERR_BAD_PACKAGE;
        }
        if (inputs[i].bo_opt != NULL) {
            litenpu_mem_kind_t bo_kind = litenpu_bo_memory_kind(inputs[i].bo_opt);
            if (bo_kind == LITENPU_MEM_KIND_ONCHIP ||
                bo_kind == LITENPU_MEM_KIND_MODEL_OWNED) {
                return LITENPU_ERR_INVALID_ARG;
            }
            if (!runner_mem_kind_has_host_access(bo_kind)) {
                return LITENPU_ERR_UNSUPPORTED_OP;
            }
            if (inputs[i].bo_opt->host_ptr != NULL) {
                src = (const uint8_t *)inputs[i].bo_opt->host_ptr;
            } else if (inputs[i].data != NULL) {
                src = (const uint8_t *)inputs[i].data;
            }
        } else if (inputs[i].data != NULL) {
            src = (const uint8_t *)inputs[i].data;
        }
        if (logical_b == 0u) {
            continue;
        }
        if (src == NULL) {
            return LITENPU_ERR_NULL_PTR;
        }

        off = (uint64_t)info->arena_offset;
        dst = base + (size_t)off;
        if (prepack) {
            const litenpu_runner_prepack_binding_t *pb = NULL;
            bool prepack_view = false;

            if (prepack_bindings != NULL && prepack_bindings[i].flags != 0u) {
                pb = &prepack_bindings[i];
                prepack_view = ((pb->flags & LITENPU_RUNNER_PREPACK_VIEW) != 0u);
            }
            if (!runner_range_ok(off, (uint64_t)storage_b, cap)) {
                return LITENPU_ERR_BOUNDS;
            }
            if (prepack_view) {
                const uint8_t *psrc = (pb != NULL) ? pb->src : NULL;
                if (prepack_rows == 0u || prepack_ch == 0u ||
                    pb == NULL || psrc == NULL) {
                    return LITENPU_ERR_BAD_PACKAGE;
                }
                rc = ltr_prepack_input_apply(pb, info, prepack_rows,
                                             prepack_ch, psrc, dst);
                if (rc != LITENPU_OK) {
                    return rc;
                }
            } else if (in_b == storage_b) {
                if (src != dst) {
                    litenpu_drv_memcpy(dst, src, (size_t)storage_b);
                }
            } else {
                if (prepack_rows == 0u || prepack_ch == 0u) {
                    return LITENPU_ERR_BAD_PACKAGE;
                }
                litenpu_drv_prepack_rows_u8(src, dst, prepack_rows, prepack_ch,
                                            info->row_stride_bytes,
                                            info->prepack_pad_value);
            }
            written_bytes = (uint64_t)storage_b;
        } else {
            ltr_row_layout_t layout;
            uint64_t         span = 0ULL;
            rc = ltr_resolve_row_layout_cached(
                runner->rt_model,
                info,
                (uint8_t)LP_BUF_OWNER_INPUT,
                runner_io_cache_in(runner, i),
                &layout
            );
            if (rc != LITENPU_OK) {
                return rc;
            }
            rc = ltr_row_span_bytes(
                &layout,
                layout.row_stride_bytes > layout.row_bytes,
                &span
            );
            if (rc != LITENPU_OK) {
                return rc;
            }
            if (!runner_range_ok(off, span, cap)) {
                return LITENPU_ERR_BOUNDS;
            }
            rc = ltr_copy_input_rows(
                &layout,
                src,
                dst,
                (uint8_t)LITENPU_RUNNER_ROW_PAD_BYTE,
                &written_bytes
            );
            if (rc != LITENPU_OK) {
                return rc;
            }
        }
        if (runner != NULL) {
            runner->io_stats.input_copy_pass_count =
                runner_add_sat_u64(runner->io_stats.input_copy_pass_count, 1ULL);
            runner->io_stats.input_copy_bytes =
                runner_add_sat_u64(runner->io_stats.input_copy_bytes,
                                   (written_bytes > 0ULL)
                                       ? written_bytes
                                       : (uint64_t)logical_b);
        }
        if (written_bytes > 0ULL) {
            if (sync_to_dev) {
                rc = runner_range_sync_add_slot(&sync_plan,
                                                LITENPU_RUNNER_SLOT_INPUT,
                                                off, written_bytes,
                                                LITENPU_SYNC_TO_DEV, ws_ok);
                if (rc != LITENPU_OK) {
                    return rc;
                }
            }
        } else {
            all_synced = false;
        }
    }

    if (sync_to_dev) {
        rc = runner_range_sync_flush(&sync_plan);
        if (rc != LITENPU_OK) {
            return rc;
        }
    }
    if (input_pre_synced_out != NULL) {
        *input_pre_synced_out = (sync_to_dev && all_synced);
    }
    return LITENPU_OK;
}

int runner_copy_outputs_from_workspace(
    litenpu_runner_t                   *runner,
    litenpu_runner_out_t               *outputs,
    uint32_t                            num_outputs,
    bool                                sync_output_bo,
    bool                                skip_direct_output,
    const litenpu_rt_slot_overrides_t  *overrides)
{
    uint8_t      *base = NULL;
    uint64_t      cap = 0ULL;
    litenpu_bo_t *slot_bo = NULL;
    litenpu_range_sync_plan_t sync_plan;
    uint32_t      i;
    int           rc;

    if (num_outputs == 0u) {
        return LITENPU_OK;
    }
    if (skip_direct_output && num_outputs == 1u) {
        return LITENPU_OK;
    }
    rc = runner_ws_slot_view_ex(runner, LITENPU_RUNNER_SLOT_OUTPUT,
                                overrides, &base, &cap, &slot_bo);
    if (rc != LITENPU_OK) {
        return rc;
    }
    (void)slot_bo;
    if (overrides != NULL) {
        litenpu_range_sync_plan_init_ex(&sync_plan, runner->dev,
                                        runner->rt_model, runner->ws,
                                        overrides,
                                        overrides->skip_sync_mask);
    } else {
        litenpu_range_sync_plan_init(&sync_plan, runner->dev,
                                     runner->rt_model, runner->ws);
    }

    for (i = 0u; i < num_outputs; ++i) {
        const litenpu_io_info_t *info = &runner->outputs[i];
        uint32_t bytes = info->byte_size;
        const uint8_t *src;
        ltr_row_layout_t layout;
        litenpu_runner_out_t *out = &outputs[i];

        if (bytes == 0u) {
            continue;
        }
        rc = ltr_resolve_row_layout_cached(
            runner->rt_model,
            info,
            (uint8_t)LP_BUF_OWNER_OUTPUT,
            runner_io_cache_out(runner, i),
            &layout
        );
        if (rc != LITENPU_OK) {
            return rc;
        }
        /* Output extraction is uniformly descriptor-driven for HW and CPU-step
         * execution: the validated plan tensor layout determines whether final
         * rows are compact (dense memcpy) or row-padded (row compaction). Never
         * override FORCE_CPU output rows to dense; mechanical CPU OpRecord
         * execution writes the same canonical descriptor physical stride. */
        {
            uint64_t need = 0ULL;
            rc = ltr_row_span_bytes(&layout, false, &need);
            if (rc != LITENPU_OK) {
                return rc;
            }
            if (!runner_range_ok((uint64_t)info->arena_offset, need, cap)) {
                return LITENPU_ERR_BOUNDS;
            }
        }
        src = base + (size_t)info->arena_offset;
        if (out->bo_opt != NULL) {
            litenpu_bo_t      *bo = out->bo_opt;
            litenpu_mem_kind_t bo_kind = litenpu_bo_memory_kind(bo);
            uint8_t           *dst_bo;

            if (bo_kind == LITENPU_MEM_KIND_ONCHIP ||
                bo_kind == LITENPU_MEM_KIND_MODEL_OWNED) {
                return LITENPU_ERR_INVALID_ARG;
            }
            if (!runner_mem_kind_has_host_access(bo_kind)) {
                return LITENPU_ERR_UNSUPPORTED_OP;
            }
            dst_bo = (uint8_t *)bo->host_ptr;
            if (dst_bo != NULL) {
                rc = ltr_copy_output_logical(&layout, src, dst_bo);
                if (rc != LITENPU_OK) {
                    return rc;
                }
                if (out->data != NULL && (uint8_t *)out->data != dst_bo) {
                    rc = ltr_copy_output_logical(
                        &layout, src, (uint8_t *)out->data);
                    if (rc != LITENPU_OK) {
                        return rc;
                    }
                }
                if (sync_output_bo && runner_mem_kind_needs_host_sync(bo_kind)) {
                    rc = runner_range_sync_add_bo(&sync_plan, bo, 0ULL,
                                                  (uint64_t)bytes,
                                                  LITENPU_SYNC_TO_DEV);
                    if (rc != LITENPU_OK) {
                        return rc;
                    }
                }
            } else if (out->data != NULL) {
                rc = ltr_copy_output_logical(
                    &layout, src, (uint8_t *)out->data);
                if (rc != LITENPU_OK) {
                    return rc;
                }
            } else {
                return LITENPU_ERR_NULL_PTR;
            }
        } else if (out->data != NULL) {
            rc = ltr_copy_output_logical(
                &layout, src, (uint8_t *)out->data);
            if (rc != LITENPU_OK) {
                return rc;
            }
        } else {
            return LITENPU_ERR_NULL_PTR;
        }
        if (runner != NULL) {
            runner->io_stats.output_copy_pass_count =
                runner_add_sat_u64(runner->io_stats.output_copy_pass_count, 1ULL);
            runner->io_stats.output_copy_bytes =
                runner_add_sat_u64(runner->io_stats.output_copy_bytes,
                                   (uint64_t)bytes);
        }
    }
    return runner_range_sync_flush(&sync_plan);
}

/* Internal Immutable IO Metadata & Cached Prepack Accessors ---------------------------------- */

const litenpu_io_info_t *ltr_runner_input_info(
    const litenpu_runner_t *runner,
    uint32_t                idx)
{
    if (runner == NULL || idx >= runner->num_inputs || runner->inputs == NULL) {
        return NULL;
    }
    return &runner->inputs[idx];
}

const litenpu_io_info_t *ltr_runner_output_info(
    const litenpu_runner_t *runner,
    uint32_t                idx)
{
    if (runner == NULL || idx >= runner->num_outputs || runner->outputs == NULL) {
        return NULL;
    }
    return &runner->outputs[idx];
}

int ltr_runner_input_prepack_meta(
    litenpu_runner_t *runner,
    uint32_t          idx,
    bool             *requires_out,
    uint32_t         *storage_bytes_out,
    uint32_t         *rows_out,
    uint32_t         *channels_out)
{
    const litenpu_io_info_t *info;

    if (runner == NULL || idx >= runner->num_inputs || runner->inputs == NULL) {
        return LITENPU_ERR_BOUNDS;
    }
    info = &runner->inputs[idx];
    if (ltr_prepack_meta_cached(info, runner_io_cache_in(runner, idx),
                                requires_out, storage_bytes_out,
                                rows_out, channels_out) != 0) {
        return LITENPU_ERR_BAD_PACKAGE;
    }
    return LITENPU_OK;
}

/* Hot IO Stats / Workspace Sync Helpers (co-located with IO copy/cache paths) ------------------ */

uint64_t runner_add_sat_u64(uint64_t a, uint64_t b)
{
    if (a > (UINT64_MAX - b)) {
        return UINT64_MAX;
    }
    return a + b;
}
