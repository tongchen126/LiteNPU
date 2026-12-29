/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Freestanding C99 execution-core async owner: async slot metadata/handles,
 * batch slot runtime/batch staging allocation, async submit/fallback paths,
 * and context batch-item storage.
 *
 * Zero OS/libc headers, zero direct malloc/free, and zero 64-bit `/` or `%`.
 */

#include "litenpu_types.h"

#include "litenpu_internal.h"
#include "litenpu_runtime.h"
#include "litenpu_runner_internal.h"
#include "litenpu_exec_core.h"
#include "litenpu_exec_core_internal.h"
#include "litenpu_exec_async_internal.h"

LITENPU_STATIC_ASSERT(sizeof(litenpu_exec_async_state_t) <= LITENPU_POOL_SESSION_SLOT_BYTES,
                      exec_async_state_fits_session_slot);

#ifndef LITENPU_SESSION_MAX_STATIC_IO
#define LITENPU_SESSION_MAX_STATIC_IO 16u
#endif
#define LITENPU_SESSION_PREPACK_FUSE_MAX_IO 32u
#define LITENPU_SESSION_DYN_IO_ALIGN   16u
#define LITENPU_CTX_IO_ALLOC_ALIGN      16u

static size_t sess_align_up_size(size_t val, size_t align)
{
    return (val + (align - 1u)) & ~(align - 1u);
}

static bool sess_async_mem_kind_is_device_resident(litenpu_mem_kind_t kind)
{
    return (kind == LITENPU_MEM_KIND_DEVICE_ONLY) ||
           (kind == LITENPU_MEM_KIND_IMPORTED_DMABUF);
}

static bool sess_async_model_has_state_inout(const litenpu_runner_t *runner)
{
    uint32_t i;
    uint32_t n_in;
    uint32_t n_out;

    if (runner == NULL) {
        return false;
    }
    n_in = litenpu_runner_num_inputs(runner);
    for (i = 0u; i < n_in; ++i) {
        const litenpu_io_info_t *info = ltr_runner_input_info(runner, i);
        if (info != NULL && info->direction == (uint8_t)LITENPU_IO_DIR_STATE_INOUT) {
            return true;
        }
    }
    n_out = litenpu_runner_num_outputs(runner);
    for (i = 0u; i < n_out; ++i) {
        const litenpu_io_info_t *info = ltr_runner_output_info(runner, i);
        if (info != NULL && info->direction == (uint8_t)LITENPU_IO_DIR_STATE_INOUT) {
            return true;
        }
    }
    return false;
}

static bool sess_async_views_have_device_resident(
    const litenpu_tensor_view_t *inputs,
    uint32_t                     num_in,
    const litenpu_tensor_view_t *outputs,
    uint32_t                     num_out)
{
    uint32_t i;

    if (inputs != NULL) {
        for (i = 0u; i < num_in; ++i) {
            if (inputs[i].bo != NULL &&
                sess_async_mem_kind_is_device_resident(
                    litenpu_bo_memory_kind(inputs[i].bo))) {
                return true;
            }
        }
    }
    if (outputs != NULL) {
        for (i = 0u; i < num_out; ++i) {
            if (outputs[i].bo != NULL &&
                sess_async_mem_kind_is_device_resident(
                    litenpu_bo_memory_kind(outputs[i].bo))) {
                return true;
            }
        }
    }
    return false;
}

static sess_batch_runtime_t *sess_batch_runtime_get(litenpu_exec_core_t *core)
{
    litenpu_exec_async_state_t *st;
    litenpu_device_t *dev;

    if (core == NULL) {
        return NULL;
    }
    st = litenpu_exec_core_state_async(core);
    dev = litenpu_exec_core_dev(core);
    if (st == NULL || st->async_slots == NULL || !st->async_slots_heap ||
        dev == NULL || dev->ops == NULL ||
        !litenpu_sched_is_kernel_backend(dev)) {
        return NULL;
    }
    return &st->batch_runtime;
}

static int sess_batch_stage_compute_caps(litenpu_exec_core_t    *core,
                                         sess_batch_runtime_t *arena)
{
    uint32_t i;
    uint64_t in_total = 0ULL;
    uint64_t out_total = 0ULL;

    for (i = 0u; i < litenpu_model_num_inputs(litenpu_exec_core_model(core)); ++i) {
        litenpu_io_info_t info;
        uint32_t           bytes;
        uint64_t           need;
        int rc;

        litenpu_drv_memzero(&info, sizeof(info));
        rc = litenpu_runner_get_input_info(litenpu_exec_core_runner(core), i, &info);
        if (rc != LITENPU_OK) {
            return rc;
        }
        bytes = info.byte_size;
        if (litenpu_io_requires_prepack(&info)) {
            uint32_t storage_b = 0u;
            if (litenpu_io_storage_bytes(&info, &storage_b) == 0 &&
                storage_b > bytes) {
                bytes = storage_b;
            }
        }
        need = sess_align_up_size((size_t)bytes, (size_t)LITENPU_ALIGN_BYTES);
        if (need > (uint64_t)(~(size_t)0u) ||
            in_total > (UINT64_MAX - (uint64_t)need)) {
            return LITENPU_ERR_NO_MEM;
        }
        in_total += (uint64_t)need;
    }
    for (i = 0u; i < litenpu_model_num_outputs(litenpu_exec_core_model(core)); ++i) {
        litenpu_io_info_t info;
        uint64_t           need;
        int rc;

        litenpu_drv_memzero(&info, sizeof(info));
        rc = litenpu_runner_get_output_info(litenpu_exec_core_runner(core), i, &info);
        if (rc != LITENPU_OK) {
            return rc;
        }
        need = sess_align_up_size((size_t)info.byte_size,
                                  (size_t)LITENPU_ALIGN_BYTES);
        if (need > (uint64_t)(~(size_t)0u) ||
            out_total > (UINT64_MAX - (uint64_t)need)) {
            return LITENPU_ERR_NO_MEM;
        }
        out_total += (uint64_t)need;
    }
    if (in_total > (uint64_t)(~(size_t)0u) ||
        out_total > (uint64_t)(~(size_t)0u)) {
        return LITENPU_ERR_NO_MEM;
    }
    arena->in_arena_cap  = (size_t)in_total;
    arena->out_arena_cap = (size_t)out_total;
    arena->in_slot_stride  = sess_align_up_size(arena->in_arena_cap,
                                                (size_t)LITENPU_ALIGN_BYTES);
    arena->out_slot_stride = sess_align_up_size(arena->out_arena_cap,
                                                (size_t)LITENPU_ALIGN_BYTES);
    return LITENPU_OK;
}

int sess_batch_stage_alloc(
    litenpu_exec_core_t *core,
    bool               is_output,
    size_t             need_bytes,
    void             **ptr_out)
{
    sess_batch_runtime_t *br;
    uint8_t              *base;
    size_t               *used;
    size_t                cap;
    size_t                need_aligned;
    uint32_t              slot;

    if (ptr_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *ptr_out = NULL;
    if (core == NULL || need_bytes == 0u) {
        return LITENPU_ERR_INVALID_ARG;
    }
    br = sess_batch_runtime_get(core);
    if (br == NULL || br->stage_active == 0u) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (br->stage_block == NULL) {
        uint64_t total64;
        size_t   total;
        int      rc;

        if (br->stage_caps_ready == 0u) {
            rc = sess_batch_stage_compute_caps(core, br);
            if (rc != LITENPU_OK) {
                return rc;
            }
            br->stage_caps_ready = 1u;
        }
        if (br->in_slot_stride > (SIZE_MAX - br->out_slot_stride) ||
            (br->in_slot_stride + br->out_slot_stride) >
                (SIZE_MAX / (size_t)LITENPU_RUNNER_BATCH_MAX_ITEMS)) {
            return LITENPU_ERR_NO_MEM;
        }
        total64 = (uint64_t)(br->in_slot_stride + br->out_slot_stride) *
                  (uint64_t)LITENPU_RUNNER_BATCH_MAX_ITEMS;
        if (total64 == 0ULL || total64 > (uint64_t)(~(size_t)0u)) {
            return LITENPU_ERR_NO_MEM;
        }
        total = (size_t)total64;
        if (litenpu_exec_core_dev(core) == NULL || litenpu_exec_core_dev(core)->hooks.host_alloc == NULL) {
            return LITENPU_ERR_NO_MEM;
        }
        br->stage_block = (uint8_t *)litenpu_exec_core_dev(core)->hooks.host_alloc(
            litenpu_exec_core_dev(core)->hooks.user_ctx, total, 64u);
        if (br->stage_block == NULL) {
            return LITENPU_ERR_NO_MEM;
        }
        br->stage_block_bytes = total;
        br->in_base  = br->stage_block;
        br->out_base = br->stage_block +
            (br->in_slot_stride * (size_t)LITENPU_RUNNER_BATCH_MAX_ITEMS);
    }
    slot = br->active_slot;
    if (slot >= (uint32_t)LITENPU_RUNNER_BATCH_MAX_ITEMS) {
        return LITENPU_ERR_BUSY;
    }
    if (sess_align_up_size(need_bytes, (size_t)LITENPU_ALIGN_BYTES) < need_bytes) {
        return LITENPU_ERR_BOUNDS;
    }
    need_aligned = sess_align_up_size(need_bytes, (size_t)LITENPU_ALIGN_BYTES);
    if (is_output) {
        base = br->out_base + ((size_t)slot * br->out_slot_stride);
        used = &br->out_used;
        cap  = br->out_arena_cap;
    } else {
        base = br->in_base + ((size_t)slot * br->in_slot_stride);
        used = &br->in_used;
        cap  = br->in_arena_cap;
    }
    if (*used > cap || need_aligned > (cap - *used)) {
        return LITENPU_ERR_NO_MEM;
    }
    *ptr_out = (void *)(base + *used);
    *used += need_aligned;
    return LITENPU_OK;
}


/* Async State Owner API ------------------------------------------------------------------------ */

size_t litenpu_exec_async_state_size(void)
{
    return sizeof(struct litenpu_exec_async_state);
}

/* Caller-zeroed core arena init (avoids re-zeroing storage already cleared by
 * the core block allocation path). */
litenpu_exec_async_state_t *litenpu_exec_async_state_init_zeroed(void *storage)
{
    litenpu_exec_async_state_t *st = (litenpu_exec_async_state_t *)storage;

    if (st == NULL) {
        return NULL;
    }
    st->async_slots      = st->static_async_slots;
    st->async_slot_cap   = (uint32_t)LITENPU_SESSION_STATIC_ASYNC_SLOTS;
    st->async_slots_heap = false;
    st->next_async_id    = 1ULL;
    return st;
}

size_t litenpu_exec_async_slots_bytes(uint32_t slot_cap)
{
    return (size_t)slot_cap * sizeof(struct litenpu_exec_async_slot);
}

void litenpu_exec_async_set_host_slots(
    litenpu_exec_core_t *core,
    void *slots,
    uint32_t slot_cap,
    void *heap_block)
{
    litenpu_exec_async_state_t *st;

    if (core == NULL) {
        return;
    }
    st = litenpu_exec_core_state_async(core);
    if (st == NULL) {
        return;
    }
    st->async_slots      = (litenpu_exec_async_slot_t *)slots;
    st->async_slot_cap   = slot_cap;
    st->async_slots_heap = true;
    st->async_heap_block = heap_block;
}

uint32_t litenpu_exec_async_slot_cap(const litenpu_exec_core_t *core)
{
    litenpu_exec_async_state_t *st;

    if (core == NULL) {
        return 0u;
    }
    st = litenpu_exec_core_state_async(core);
    if (st == NULL || st->async_slots == NULL) {
        return 0u;
    }
    return st->async_slot_cap;
}

bool litenpu_exec_async_has_inflight(const litenpu_exec_core_t *core)
{
    litenpu_exec_async_state_t *st;
    uint32_t i;

    if (core == NULL) {
        return false;
    }
    st = litenpu_exec_core_state_async(core);
    if (st == NULL || st->async_slots == NULL) {
        return false;
    }
    for (i = 0u; i < st->async_slot_cap; ++i) {
        const litenpu_exec_async_slot_t *as = &st->async_slots[i];
        if (as->in_use && !as->is_sync_fallback && !as->failed_cleanup &&
            as->runner_req.active) {
            return true;
        }
    }
    return false;
}

bool litenpu_exec_async_slot_active(const litenpu_exec_core_t *core, uint32_t index)
{
    litenpu_exec_async_state_t *st;

    if (core == NULL) {
        return false;
    }
    st = litenpu_exec_core_state_async(core);
    if (st == NULL || st->async_slots == NULL || index >= st->async_slot_cap) {
        return false;
    }
    return st->async_slots[index].in_use;
}

litenpu_exec_async_slot_t *litenpu_exec_async_find_slot(
    litenpu_exec_core_t *core, uint64_t handle_id)
{
    litenpu_exec_async_state_t *st;
    uint32_t i;

    if (core == NULL) {
        return NULL;
    }
    st = litenpu_exec_core_state_async(core);
    if (st == NULL || st->async_slots == NULL || handle_id == 0ULL) {
        return NULL;
    }
    for (i = 0u; i < st->async_slot_cap; ++i) {
        if (st->async_slots[i].in_use && st->async_slots[i].handle_id == handle_id) {
            return &st->async_slots[i];
        }
    }
    return NULL;
}

static void sess_clear_async_slot_ex(
    litenpu_exec_core_t *core,
    litenpu_exec_async_slot_t *slot,
    bool free_tracking_lists)
{
    litenpu_exec_async_state_t *st;
    uint32_t slot_index;

    if (core == NULL || slot == NULL) {
        return;
    }
    st = litenpu_exec_core_state_async(core);
    if (st == NULL || st->async_slots == NULL) {
        return;
    }
    slot_index = (uint32_t)(slot - st->async_slots);
    litenpu_exec_io_slot_clear(core, slot_index, slot->num_in, slot->num_out,
                               free_tracking_lists);
    litenpu_drv_memzero(slot, sizeof(*slot));
}

void litenpu_exec_async_clear_slot(
    litenpu_exec_core_t *core, litenpu_exec_async_slot_t *slot)
{
    sess_clear_async_slot_ex(core, slot, false);
}

void litenpu_exec_async_retire(litenpu_exec_core_t *core)
{
    litenpu_exec_async_state_t *st;
    litenpu_device_t *dev = NULL;
    litenpu_runner_t *runner = NULL;
    bool fetched = false;
    uint32_t i;

    if (core == NULL) {
        return;
    }
    st = litenpu_exec_core_state_async(core);
    if (st == NULL || st->async_slots == NULL) {
        return;
    }
    /* First retire/wait any active runner async request before tearing down
     * runner/workspace or slot-owned staging buffers. */
    for (i = 0u; i < st->async_slot_cap; ++i) {
        litenpu_exec_async_slot_t *as = &st->async_slots[i];
        if (!as->in_use || as->is_sync_fallback || as->failed_cleanup ||
            as->poll_completed || !as->runner_req.active) {
            continue;
        }
        if (!fetched) {
            dev = litenpu_exec_core_dev(core);
            runner = litenpu_exec_core_runner(core);
            fetched = true;
        }
        if (runner == NULL) {
            continue;
        }
        if (as->runner_req.fence.job_id != 0ULL) {
            int crc = litenpu_sched_cancel(dev, as->runner_req.fence);
            if (crc == LITENPU_OK) {
                (void)litenpu_runner_poll_async(runner, &as->runner_req);
                continue;
            }
        }
        {
            int wrc = litenpu_runner_wait_async(runner, &as->runner_req, NULL);
            if (wrc == LITENPU_ERR_HAL_TIMEOUT) {
                int prc = litenpu_runner_poll_async(runner, &as->runner_req);
                if (prc == LITENPU_POLL_PENDING) {
                    (void)litenpu_runner_wait_async(runner, &as->runner_req, NULL);
                }
            } else if (wrc != LITENPU_OK) {
                (void)litenpu_runner_poll_async(runner, &as->runner_req);
            }
        }
    }
}

void litenpu_exec_async_fini(litenpu_exec_core_t *core)
{
    litenpu_exec_async_state_t *st;
    litenpu_device_t *dev;
    uint32_t i;

    if (core == NULL) {
        return;
    }
    st = litenpu_exec_core_state_async(core);
    if (st == NULL) {
        return;
    }
    dev = litenpu_exec_core_dev(core);
    if (st->async_slots != NULL) {
        for (i = 0u; i < st->async_slot_cap; ++i) {
            sess_clear_async_slot_ex(core, &st->async_slots[i], true);
        }
        if (st->async_slots_heap && dev != NULL && dev->hooks.host_free != NULL) {
            sess_batch_runtime_t *br = &st->batch_runtime;
            if (br->stage_block != NULL) {
                dev->hooks.host_free(dev->hooks.user_ctx, br->stage_block);
                br->stage_block = NULL;
                br->stage_block_bytes = 0u;
            }
            dev->hooks.host_free(dev->hooks.user_ctx, st->async_heap_block);
        }
        st->async_slots = NULL;
        st->async_heap_block = NULL;
    }
    litenpu_exec_io_clear_async_tracking(core);
}

void litenpu_exec_async_ctx_fini(litenpu_exec_core_t *core)
{
    litenpu_exec_async_state_t *st;
    litenpu_device_t *dev;

    if (core == NULL) {
        return;
    }
    st = litenpu_exec_core_state_async(core);
    if (st == NULL) {
        return;
    }
    if (st->ctx_batch_items == NULL && st->ctx_batch_items_cap == 0u) {
        return;
    }
    dev = litenpu_exec_core_dev(core);
    if (dev != NULL && dev->hooks.host_free != NULL) {
        if (st->ctx_batch_items != NULL) {
            dev->hooks.host_free(dev->hooks.user_ctx, st->ctx_batch_items);
        }
    }
    st->ctx_batch_items = NULL;
    st->ctx_batch_items_cap = 0u;
}

int litenpu_exec_async_ctx_batch_reserve(
    litenpu_exec_core_t *core, uint32_t num_items, litenpu_batch_item_t **items_out)
{
    litenpu_exec_async_state_t *st;
    litenpu_device_t *dev;

    if (items_out != NULL) {
        *items_out = NULL;
    }
    if (core == NULL || items_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    st = litenpu_exec_core_state_async(core);
    dev = litenpu_exec_core_dev(core);
    if (st == NULL || dev == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (st->ctx_batch_items == NULL || st->ctx_batch_items_cap < num_items) {
        litenpu_batch_item_t *new_items;
        if (dev->hooks.host_alloc == NULL || dev->hooks.host_free == NULL) {
            return LITENPU_ERR_POOL_EXHAUSTED;
        }
        new_items = (litenpu_batch_item_t *)dev->hooks.host_alloc(
            dev->hooks.user_ctx,
            (size_t)num_items * sizeof(litenpu_batch_item_t),
            (size_t)LITENPU_CTX_IO_ALLOC_ALIGN);
        if (new_items == NULL) {
            return LITENPU_ERR_NO_MEM;
        }
        if (st->ctx_batch_items != NULL) {
            dev->hooks.host_free(dev->hooks.user_ctx, st->ctx_batch_items);
        }
        st->ctx_batch_items     = new_items;
        st->ctx_batch_items_cap = num_items;
    }
    *items_out = st->ctx_batch_items;
    return LITENPU_OK;
}

bool litenpu_exec_async_slot_is_sync_fallback(const litenpu_exec_async_slot_t *slot)
{
    return (slot != NULL) ? slot->is_sync_fallback : false;
}

bool litenpu_exec_async_slot_failed_cleanup(const litenpu_exec_async_slot_t *slot)
{
    return (slot != NULL) ? slot->failed_cleanup : false;
}

bool litenpu_exec_async_slot_poll_completed(const litenpu_exec_async_slot_t *slot)
{
    return (slot != NULL) ? slot->poll_completed : false;
}

bool litenpu_exec_async_slot_waiting(const litenpu_exec_async_slot_t *slot)
{
    return (slot != NULL) ? slot->waiting : false;
}

int litenpu_exec_async_slot_saved_rc(const litenpu_exec_async_slot_t *slot)
{
    return (slot != NULL) ? slot->saved_rc : LITENPU_ERR_NULL_PTR;
}

const litenpu_run_stats_t *litenpu_exec_async_slot_saved_stats(
    const litenpu_exec_async_slot_t *slot)
{
    return (slot != NULL) ? &slot->saved_stats : NULL;
}

litenpu_runner_async_t *litenpu_exec_async_slot_req(litenpu_exec_async_slot_t *slot)
{
    return (slot != NULL) ? &slot->runner_req : NULL;
}

void litenpu_exec_async_slot_set_waiting(
    litenpu_exec_async_slot_t *slot, bool waiting)
{
    if (slot != NULL) {
        slot->waiting = waiting;
    }
}

void litenpu_exec_async_slot_set_failed(
    litenpu_exec_async_slot_t *slot, int rc)
{
    if (slot != NULL) {
        slot->failed_cleanup = true;
        slot->saved_rc = rc;
    }
}

void litenpu_exec_async_slot_mark_poll_done(
    litenpu_exec_async_slot_t *slot, int rc, const litenpu_run_stats_t *st)
{
    if (slot == NULL) {
        return;
    }
    slot->poll_completed = true;
    slot->saved_rc = rc;
    if (st != NULL) {
        slot->saved_stats = *st;
    }
}

void litenpu_exec_async_slot_set_req(
    litenpu_exec_async_slot_t *slot, const litenpu_runner_async_t *req)
{
    if (slot != NULL && req != NULL) {
        slot->runner_req = *req;
    }
}

int litenpu_exec_async_slot_unpack_outputs(
    litenpu_exec_core_t *core, litenpu_exec_async_slot_t *slot)
{
    litenpu_exec_async_state_t *st;
    uint32_t slot_index;

    if (core == NULL || slot == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    st = litenpu_exec_core_state_async(core);
    if (st == NULL || st->async_slots == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    slot_index = (uint32_t)(slot - st->async_slots);
    return litenpu_exec_io_slot_unpack_outputs(core, slot_index, slot->num_out);
}

int sess_run_async_locked(
    litenpu_exec_core_t           *core,
    const litenpu_tensor_view_t *inputs,
    uint32_t                     num_in,
    litenpu_tensor_view_t       *outputs,
    uint32_t                     num_out,
    uint32_t                     flags,
    bool                         prepare_only,
    bool                         batch_mode,
    bool                         share_reusable_staging,
    bool                         allow_grow,
    uint32_t                     batch_idx,
    litenpu_async_handle_t      *handle_out,
    litenpu_exec_async_slot_t  **slot_out)
{
    litenpu_exec_async_slot_t *slot = NULL;
    litenpu_exec_async_state_t *st;
    litenpu_runner_t *runner;
    const litenpu_model_t *model;
    uint32_t slot_index;
    sess_batch_runtime_t *br = NULL;
    litenpu_runner_in_t *run_ins;
    litenpu_runner_out_t *run_outs;
    litenpu_runner_in_t static_run_ins[LITENPU_SESSION_MAX_STATIC_IO];
    litenpu_runner_out_t static_run_outs[LITENPU_SESSION_MAX_STATIC_IO];
    litenpu_runner_prepack_binding_t
        prepack_bindings[LITENPU_SESSION_PREPACK_FUSE_MAX_IO];
    bool allow_fuse = (num_in <= (uint32_t)LITENPU_SESSION_PREPACK_FUSE_MAX_IO);
    size_t static_bump_off = 0u;
    uint32_t nslots;
    uint32_t probe;
    uint32_t i;
    uint32_t slot_idx = 0u;
    bool found_arena = false;
    int rc;

    litenpu_drv_memzero(handle_out, sizeof(*handle_out));
    if (slot_out != NULL) {
        *slot_out = NULL;
    }
    st = litenpu_exec_core_state_async(core);
    runner = litenpu_exec_core_runner(core);
    model = litenpu_exec_core_model(core);

    if (num_in != litenpu_model_num_inputs(model) || num_out != litenpu_model_num_outputs(model)) {
        litenpu_exec_error_session_set(core, "Input/output tensor count mismatch", LITENPU_ERR_INVALID_ARG);
        return LITENPU_ERR_INVALID_ARG;
    }
    if (sess_async_model_has_state_inout(runner)) {
        litenpu_exec_error_session_set(
            core,
            batch_mode
                ? "STATE_INOUT v0 does not support batch execution (synchronous run only)"
                : "STATE_INOUT v0 does not support async or batch execution (synchronous run only)",
            LITENPU_ERR_UNSUPPORTED_OP);
        return LITENPU_ERR_UNSUPPORTED_OP;
    }

    for (i = 0u; i < st->async_slot_cap; ++i) {
        if (!st->async_slots[i].in_use) {
            slot = &st->async_slots[i];
            break;
        }
    }
    if (slot == NULL) {
        litenpu_exec_error_session_set(core, "Session async slot limit reached", LITENPU_ERR_BUSY);
        return LITENPU_ERR_BUSY;
    }
    slot_index = (uint32_t)(slot - st->async_slots);

    litenpu_drv_memzero(slot, sizeof(*slot));
    slot->in_use    = true;
    slot->handle_id = st->next_async_id++;
    if (st->next_async_id == 0ULL) {
        st->next_async_id = 1ULL;
    }

    if (!litenpu_runner_is_pure_hw_single_seg(runner) ||
        litenpu_runner_forces_cpu(runner)) {
        if (sess_async_views_have_device_resident(inputs, num_in,
                                                  outputs, num_out)) {
            litenpu_exec_async_clear_slot(core, slot);
            litenpu_exec_error_session_set(
                core,
                "DEVICE_ONLY BO unsupported on CPU fallback or non-pure-HW async model",
                LITENPU_ERR_UNSUPPORTED_OP);
            return LITENPU_ERR_UNSUPPORTED_OP;
        }
        slot->is_sync_fallback = true;
        slot->saved_rc = sess_run_locked(
            core, inputs, num_in, outputs, num_out,
            flags & (uint32_t)LITENPU_RUNNER_FLAG_DMA_COHERENT_IO,
            &slot->saved_stats);
        handle_out->handle_id = slot->handle_id;
        if (slot_out != NULL) {
            *slot_out = slot;
        }
        return LITENPU_OK;
    }

    if (batch_mode) {
        if (batch_idx >= (uint32_t)LITENPU_RUNNER_BATCH_MAX_ITEMS) {
            litenpu_exec_async_clear_slot(core, slot);
            litenpu_exec_error_session_set(core, "Kernel batch slot index out of range", LITENPU_ERR_BUSY);
            return LITENPU_ERR_BUSY;
        }
        br = sess_batch_runtime_get(core);
        if (br == NULL) {
            litenpu_exec_async_clear_slot(core, slot);
            litenpu_exec_error_session_set(core, "Kernel batch runtime unavailable", LITENPU_ERR_UNSUPPORTED_OP);
            return LITENPU_ERR_UNSUPPORTED_OP;
        }
        slot_idx              = batch_idx;
        slot->arena_slot_idx  = batch_idx;
        slot->has_arena_slot  = true;
        found_arena           = true;
    } else {
        if (allow_grow) {
            uint32_t want = st->async_slot_cap;
            if (want > (uint32_t)LITENPU_RUNNER_MAX_ARENA_SLOTS) {
                want = (uint32_t)LITENPU_RUNNER_MAX_ARENA_SLOTS;
            }
            if (want > 1u) {
                (void)litenpu_runner_ensure_arena_slots(runner, want);
            }
        }
        nslots = litenpu_runner_num_arena_slots(runner);
        if (nslots == 0u) {
            nslots = 1u;
        }
        for (probe = 0u; probe < nslots; ++probe) {
            uint32_t cand = (st->async_rr_cursor + probe) % nslots;
            bool busy = false;
            uint32_t s;
            for (s = 0u; s < st->async_slot_cap; ++s) {
                const litenpu_exec_async_slot_t *as = &st->async_slots[s];
                if (as != slot && as->in_use && !as->is_sync_fallback &&
                    as->has_arena_slot && as->arena_slot_idx == cand) {
                    busy = true;
                    break;
                }
            }
            if (!busy) {
                slot_idx              = cand;
                slot->arena_slot_idx  = cand;
                slot->has_arena_slot  = true;
                st->async_rr_cursor = (cand + 1u) % nslots;
                found_arena           = true;
                break;
            }
        }
    }
    if (!found_arena) {
        litenpu_exec_async_clear_slot(core, slot);
        litenpu_exec_error_session_set(core, "All async arena slots are busy", LITENPU_ERR_BUSY);
        return LITENPU_ERR_BUSY;
    }

    rc = litenpu_exec_io_slot_begin(core, slot_index, num_in, num_out);
    if (rc != LITENPU_OK) {
        litenpu_exec_async_clear_slot(core, slot);
        return rc;
    }
    slot->num_in = num_in;
    slot->num_out = num_out;

    run_ins  = litenpu_exec_io_dyn_run_ins(core);
    if (run_ins == NULL) {
        run_ins = static_run_ins;
    }
    run_outs = litenpu_exec_io_dyn_run_outs(core);
    if (run_outs == NULL) {
        run_outs = static_run_outs;
    }

    if (batch_mode) {
        if (batch_idx >= (uint32_t)LITENPU_RUNNER_BATCH_MAX_ITEMS) {
            litenpu_exec_async_clear_slot(core, slot);
            litenpu_exec_error_session_set(core, "Kernel batch staging slot index out of range", LITENPU_ERR_BUSY);
            return LITENPU_ERR_BUSY;
        }
        br->stage_active = 1u;
        br->active_slot  = batch_idx;
        br->in_used      = 0u;
        br->out_used     = 0u;
    }

    if (allow_fuse) {
        litenpu_drv_memzero(prepack_bindings, sizeof(prepack_bindings));
    }
    for (i = 0u; i < num_in; ++i) {
        rc = litenpu_exec_io_slot_prepare_input(
            core, slot_index, i, &inputs[i], share_reusable_staging,
            batch_mode, &static_bump_off, &run_ins[i],
            allow_fuse ? &prepack_bindings[i] : NULL, allow_fuse);
        if (rc != LITENPU_OK) {
            if (br != NULL) {
                br->stage_active = 0u;
            }
            litenpu_exec_async_clear_slot(core, slot);
            return rc;
        }
    }

    for (i = 0u; i < num_out; ++i) {
        rc = litenpu_exec_io_slot_prepare_output(
            core, slot_index, i, &outputs[i], share_reusable_staging,
            batch_mode, &static_bump_off, &run_outs[i]);
        if (rc != LITENPU_OK) {
            if (br != NULL) {
                br->stage_active = 0u;
            }
            litenpu_exec_async_clear_slot(core, slot);
            return rc;
        }
    }
    if (br != NULL) {
        br->stage_active = 0u;
    }

    if (num_in == 1u && num_out == 1u &&
        run_ins[0].bo_opt != NULL && run_outs[0].bo_opt != NULL &&
        (sess_async_mem_kind_is_device_resident(
             litenpu_bo_memory_kind(run_ins[0].bo_opt)) ||
         sess_async_mem_kind_is_device_resident(
             litenpu_bo_memory_kind(run_outs[0].bo_opt))) &&
        runner_bo_ranges_overlap(run_ins[0].bo_opt, (uint64_t)run_ins[0].byte_size,
                                 run_outs[0].bo_opt, (uint64_t)run_outs[0].byte_size)) {
        litenpu_exec_async_clear_slot(core, slot);
        litenpu_exec_error_session_set(
            core,
            "Overlapping DEVICE_ONLY input/output BOs require host staging (unsupported)",
            LITENPU_ERR_UNSUPPORTED_OP);
        return LITENPU_ERR_UNSUPPORTED_OP;
    }

    if (batch_mode) {
        rc = ltr_runner_prepare_batch_item_ex(
            runner,
            slot_idx,
            run_ins,
            allow_fuse ? prepack_bindings : NULL,
            num_in,
            run_outs,
            num_out,
            flags,
            &slot->runner_req
        );
    } else if (prepare_only) {
        rc = ltr_runner_prepare_async_ex(
            runner,
            slot_idx,
            run_ins,
            allow_fuse ? prepack_bindings : NULL,
            num_in,
            run_outs,
            num_out,
            flags,
            &slot->runner_req
        );
    } else {
        rc = ltr_runner_submit_async_ex(
            runner,
            slot_idx,
            run_ins,
            allow_fuse ? prepack_bindings : NULL,
            num_in,
            run_outs,
            num_out,
            flags,
            &slot->runner_req
        );
    }
    if (rc != LITENPU_OK) {
        litenpu_exec_async_clear_slot(core, slot);
        litenpu_exec_error_session_set(core, batch_mode ? "litenpu_runner_prepare_batch_item failed"
                                      : (prepare_only ? "litenpu_runner_prepare_async failed"
                                                      : "litenpu_runner_submit_async failed"), rc);
        return rc;
    }

    litenpu_exec_error_session_clear(core);
    handle_out->handle_id = slot->handle_id;
    if (slot_out != NULL) {
        *slot_out = slot;
    }
    return LITENPU_OK;
}

int sess_run_async_impl(
    litenpu_exec_core_t           *core,
    const litenpu_tensor_view_t *inputs,
    uint32_t                     num_in,
    litenpu_tensor_view_t       *outputs,
    uint32_t                     num_out,
    uint32_t                     flags,
    bool                         prepare_only,
    bool                         share_reusable_staging,
    bool                         allow_grow,
    litenpu_async_handle_t      *handle_out,
    litenpu_exec_async_slot_t  **slot_out)
{
    int rc;

    if (core == NULL || handle_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    litenpu_drv_memzero(handle_out, sizeof(*handle_out));

    litenpu_exec_core_lock(core);
    if ((num_in > 0u && inputs == NULL) || (num_out > 0u && outputs == NULL)) {
        litenpu_exec_error_session_set(core, "NULL inputs/outputs array", LITENPU_ERR_NULL_PTR);
        litenpu_exec_core_unlock(core);
        return LITENPU_ERR_NULL_PTR;
    }

    rc = sess_run_async_locked(
        core, inputs, num_in, outputs, num_out, flags, prepare_only,
        false, share_reusable_staging, allow_grow, 0u, handle_out, slot_out);
    litenpu_exec_core_unlock(core);
    return rc;
}
